# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FileSystemTierManager: pure-Python filesystem tier for KV cache offloading.

Store path:
    Data is written to a temp file (<dest_path.tmp>) via os.write,
    then os.replace'd to the final path (without .tmp).

Load path:
    Data is read from the block file directly via os.readv into the
    provided memoryview slice.

File naming:  <base_path>_r<rank>/<hhh>/<hh>_g<group_idx>/<hash_hex>.bin
              (hash-based subdirectories to limit directory fan-out)
"""

import concurrent.futures
import json
import mmap
import os
import threading
from collections.abc import Iterable
from contextlib import contextmanager
from typing import TYPE_CHECKING, ClassVar

from typing_extensions import override

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    Locality,
    LookupResult,
    Medium,
    OffloadingEvent,
    OffloadKey,
    ReqContext,
)
from vllm.v1.kv_offload.config import OffloadAccessMode
from vllm.v1.kv_offload.file_mapper import FileMapper, ShardedFileMapper
from vllm.v1.kv_offload.fs.lookup import FsAsyncLookupManager
from vllm.v1.kv_offload.tiering.backpressure import BackpressureDetector
from vllm.v1.kv_offload.tiering.base import (
    JobId,
    JobResult,
    ParentContext,
    ScheduleEndContext,
    SecondaryTierManager,
    TransferJob,
)
from vllm.v1.kv_offload.tiering.fs.io import (
    batch_load_block,
    batch_store_block,
    probe_o_direct,
)
from vllm.v1.kv_offload.tiering.fs.thread_pool import DualQueueThreadPool

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import OffloadingSpec

logger = init_logger(__name__)

# How long a load worker waits on the manager lock between drain checks.
_MANAGER_LOCK_POLL_S: float = 0.5


class FileSystemTierManager(SecondaryTierManager):
    """Pure-Python disk-backed secondary tier.

    Read-priority threads service load jobs preferentially; write-priority
    threads service store jobs preferentially.  Both groups can drain either
    queue, so neither starves.

    submit_store / submit_load are non-blocking: they enqueue tasks and return.
    get_finished_jobs() polls job completion and returns completed JobResults.

    Cross-process sharing:
        KV cache sharing between multiple vLLM instances using the same
        `root_dir` (e.g., via a shared PVC) works by default: `NONE_HASH`
        (the chain-hash seed for block content hashes) is derived from a fixed
        default seed, so identical token content produces identical block
        filenames across instances. Setting the `PYTHONHASHSEED` environment
        variable to the same value on all instances overrides the default seed,
        and is required to share a cache when using a non-cryptographic
        prefix-caching hash algorithm, which seeds `NONE_HASH` randomly.
    """

    allows_deferred_primary: ClassVar[bool] = True
    medium: ClassVar[Medium] = Medium.STORAGE

    def __init__(
        self,
        offloading_spec: "OffloadingSpec",
        parent_ctx: "ParentContext",
        tier_type: str,
        root_dir: str,
        n_read_threads: int = 16,
        n_write_threads: int = 16,
        enable_kv_events: bool = False,
        locality: str | None = None,
        backpressure_detector: BackpressureDetector | None = None,
        access_mode: OffloadAccessMode | str = OffloadAccessMode.READWRITE,
        path_sharding: str | None = None,
    ):
        """Args:
        offloading_spec: Contains normalized offloading configuration and
            blocks_per_chunk.
        parent_ctx: Handles into the composing tiering manager.
        tier_type: Tier type identifier, set by SecondaryTierFactory.
        root_dir: Root directory for block files, or comma-separated roots.
        n_read_threads: Number of read-priority I/O threads.
        n_write_threads: Number of write-priority I/O threads.
        enable_kv_events: Emit BlockStored KV events for blocks
            successfully stored to this tier. Effective only when KV
            cache events are enabled globally (kv_events_config).
        locality: Whether this tier's storage is LOCAL or REMOTE relative
            to the publishing vLLM instance.
        backpressure_detector: Optional backpressure detector.
        access_mode: `read` serves loads but never writes blocks, `write`
            writes blocks but never serves loads, and `readwrite` (default)
            does both.
        path_sharding: Set to ``"by_block_hash"`` to shard blocks across
            multiple storage roots.

        """
        super().__init__(
            offloading_spec,
            parent_ctx,
            tier_type,
            backpressure_detector,
            access_mode=access_mode,
        )
        self.locality = Locality(locality) if locality is not None else None

        self.events: list[OffloadingEvent] | None = None
        if enable_kv_events:
            if offloading_spec.kv_events_config.enable_kv_cache_events:
                self.events = []
            else:
                logger.warning(
                    "enable_kv_events is set on secondary tier '%s' but KV "
                    "cache events are disabled globally; the tier will not "
                    "emit events.",
                    tier_type,
                )
        # Track in-flight store jobs for lookup invalidation and KV events.
        self._store_jobs: dict[JobId, TransferJob] = {}
        # Keys of in-flight load (promotion) jobs, so a failed load can mark
        # its own cached lookup verdicts False (see get_finished_jobs).
        self._load_job_keys: dict[JobId, list[OffloadKey]] = {}
        # Fatal errors recorded by FS worker threads.
        self._job_errors: dict[JobId, Exception] = {}
        # Per load job: how many blocks loaded before a failure (partial keep).
        # Written by the pool worker inside the load task before it raises (so
        # before task_done publishes the job); read on the scheduler thread in
        # get_finished_jobs only for job ids the finished queue returned. Under
        # the GIL that read cannot observe the finished job without the prior
        # write, so no extra lock is needed (get_finished is itself lock-free).
        self._load_progress: dict[JobId, int] = {}
        # Block count per in-flight job, used to report transfer_bytes. Loads
        # count their keys; stores count the blocks actually written (set by
        # the pool worker, same ordering as _load_progress).
        self._job_block_counts: dict[JobId, int] = {}
        # Per load job: whether each key loaded successfully before a failure.
        self._load_success: dict[JobId, list[bool]] = {}
        # Protect multi-threaded updates to job progress/counts
        self._counts_lock = threading.Lock()

        self._block_size: int = self.block_size_bytes

        if path_sharding not in (None, "by_block_hash"):
            raise ValueError(
                "path_sharding must be omitted or set to 'by_block_hash', got "
                f"{path_sharding!r}"
            )
        if "," in root_dir and path_sharding != "by_block_hash":
            raise ValueError(
                "multiple root_dir paths require path_sharding='by_block_hash'"
            )

        if path_sharding == "by_block_hash" or "," in root_dir:
            self.file_mapper: FileMapper = ShardedFileMapper.from_offloading_spec(
                root_dir=root_dir,
                offloading_spec=offloading_spec,
                blocks_per_file=offloading_spec.blocks_per_chunk,
                parallel_agnostic=True,
                path_sharding="by_block_hash",
            )
        else:
            self.file_mapper = FileMapper.from_offloading_spec(
                root_dir=root_dir,
                offloading_spec=offloading_spec,
                blocks_per_file=offloading_spec.blocks_per_chunk,
                parallel_agnostic=True,
            )

        # Write config file(s). A read-only tier must not write anything, and may
        # be backed by a read-only mount (where even mkdir fails), so only a
        # writable tier touches the directory or creates the file.
        config_paths = self.file_mapper.get_config_file_paths()
        if self.access_mode.can_write:
            for config_path in config_paths:
                os.makedirs(os.path.dirname(config_path), exist_ok=True)
                if not os.path.exists(config_path):
                    with open(config_path, "w") as f:
                        json.dump(
                            self.file_mapper.get_run_config(),
                            f,
                            indent=2,
                            sort_keys=True,
                        )

        # Prefer O_DIRECT to bypass the page cache, but fall back to buffered
        # I/O on filesystems that reject it (e.g. overlayfs, some NFS mounts)
        # or when block size is not aligned to the system page size.
        # This can result in a write as part of the probe even if we are in
        # read only mode.
        o_direct_supported = all(
            probe_o_direct(os.path.dirname(cp)) for cp in config_paths
        )
        is_aligned = self._block_size % mmap.PAGESIZE == 0
        self._use_o_direct = o_direct_supported and is_aligned
        if not self._use_o_direct:
            if not o_direct_supported:
                logger.warning(
                    "O_DIRECT is not supported at '%s'; falling back to buffered "
                    "I/O for the '%s' KV offload tier.",
                    root_dir,
                    tier_type,
                )
            elif not is_aligned:
                logger.warning(
                    "KV block size (%d bytes) is not aligned to system page size "
                    "(%d bytes) for '%s'; falling back to buffered I/O.",
                    self._block_size,
                    mmap.PAGESIZE,
                    root_dir,
                )

        self._pool = DualQueueThreadPool(
            n_read_threads,
            n_write_threads,
            thread_name_prefix="vllm_kv_py_fs",
        )

        self._shard_pool: concurrent.futures.ThreadPoolExecutor | None = None
        if (
            isinstance(self.file_mapper, ShardedFileMapper)
            and self.file_mapper.num_shards > 1
        ):
            self._shard_pool = concurrent.futures.ThreadPoolExecutor(
                max_workers=min(self.file_mapper.num_shards, n_read_threads),
                thread_name_prefix=f"fs-tier-shard-read-{tier_type}",
            )

        self._lookup_manager = FsAsyncLookupManager(self.file_mapper, self.tier_type)
        # Set while drain_jobs() / shutdown waits on the pool
        self._draining = False

    @override
    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        result = self._lookup_manager.lookup(key, req_context)
        if result is None:
            return LookupResult.RETRY
        return LookupResult.HIT if result else LookupResult.MISS

    @override
    def submit_store(self, job_metadata: TransferJob) -> None:
        job_id = job_metadata.job_id
        keys = list(job_metadata.keys)
        self._store_jobs[job_id] = job_metadata
        self._job_block_counts[job_id] = 0
        shards = self.file_mapper.group_by_shard(
            keys, job_metadata.chunk_ids, self._block_size
        )
        tasks = []
        for paths, offsets, _ in shards:

            def store_task(paths=paths, offsets=offsets) -> None:
                written = batch_store_block(
                    paths,
                    self._primary_kv_view,
                    offsets,
                    self._block_size,
                    self._use_o_direct,
                )
                if written is None:
                    written = len(paths)
                with self._counts_lock:
                    self._job_block_counts[job_id] += written

            tasks.append(store_task)

        self._pool.enqueue_store(job_id, len(tasks), tasks)

    @override
    def submit_load(self, job_metadata: TransferJob) -> None:
        job_id = job_metadata.job_id

        def load_task() -> None:
            try:
                materialized = self._materialize_under_lock(job_metadata)
            except Exception as exc:
                # Allocation raised an error that must be propagated
                # to the scheduler thread.
                self._job_errors[job_id] = exc
                raise
            if not materialized:
                # Job materialization failed / could not acquire lock;
                # Setup state for safe job reaping.
                self._job_block_counts[job_id] = 0
                self._load_job_keys[job_id] = []
                return

            keys = list(job_metadata.keys)
            self._job_block_counts[job_id] = len(keys)
            self._load_job_keys[job_id] = list(keys)
            self._load_success[job_id] = [False] * len(keys)

            shards = self.file_mapper.group_by_shard(
                keys, job_metadata.chunk_ids, self._block_size
            )

            if self._shard_pool is not None and len(shards) > 1:

                def run_shard(
                    paths: list[str], offsets: list[int], indices: list[int]
                ) -> OSError | None:
                    try:
                        batch_load_block(
                            paths,
                            self._primary_kv_view,
                            offsets,
                            self._block_size,
                            self._use_o_direct,
                        )
                    except OSError as exc:
                        num_succeeded = getattr(exc, "num_succeeded", 0)
                        for idx in indices[:num_succeeded]:
                            self._load_success[job_id][idx] = True
                        logger.debug(
                            "Load of %d blocks for job %s failed at block %d: %s",
                            len(paths),
                            job_id,
                            num_succeeded,
                            exc,
                        )
                        return exc
                    else:
                        for idx in indices:
                            self._load_success[job_id][idx] = True
                        return None

                futures = [
                    self._shard_pool.submit(run_shard, paths, offsets, indices)
                    for paths, offsets, indices in shards
                ]
                first_exc = None
                for fut in futures:
                    exc = fut.result()
                    if exc is not None and first_exc is None:
                        first_exc = exc
                if first_exc is not None:
                    raise first_exc
            else:
                first_exc = None
                for paths, offsets, indices in shards:
                    try:
                        batch_load_block(
                            paths,
                            self._primary_kv_view,
                            offsets,
                            self._block_size,
                            self._use_o_direct,
                        )
                    except OSError as exc:
                        num_succeeded = getattr(exc, "num_succeeded", 0)
                        for idx in indices[:num_succeeded]:
                            self._load_success[job_id][idx] = True
                        logger.debug(
                            "Load of %d blocks for job %s failed at block %d: %s",
                            len(paths),
                            job_id,
                            num_succeeded,
                            exc,
                        )
                        if first_exc is None:
                            first_exc = exc
                    else:
                        for idx in indices:
                            self._load_success[job_id][idx] = True
                if first_exc is not None:
                    raise first_exc

        self._pool.enqueue_load(job_id, 1, [load_task])

    @override
    def get_finished_jobs(self) -> Iterable[JobResult]:
        """Collect finished jobs; a failed promotion marks only its failed keys
        as a miss here (scheduler thread)."""
        if self._job_errors:
            # Raise allocation errors in scheduler thread.
            raise next(iter(self._job_errors.values()))
        results = []
        for finished in self._pool.get_finished():
            block_count = self._job_block_counts.pop(finished.job_id, None)
            transfer_bytes = (
                block_count * self._block_size if block_count is not None else None
            )
            job = self._store_jobs.pop(finished.job_id, None)
            if job is not None and finished.success:
                # Successful store makes previously absent keys known-present.
                self._lookup_manager.mark_present(job.keys)
                if self.events is not None and job.keys:
                    keys = list(job.keys)
                    self.events.append(
                        OffloadingEvent(
                            keys=keys,
                            medium=self.medium,
                            removed=False,
                            locality=self.locality,
                            req_id=job.req_context.req_id,
                            positions=[
                                job.req_context.get_offload_key_position(k)
                                for k in keys
                            ],
                        )
                    )
            load_keys = self._load_job_keys.pop(finished.job_id, None)
            load_success = self._load_success.pop(finished.job_id, None)
            if load_keys is not None and not finished.success:
                if load_success is not None:
                    successful = [
                        key for key, loaded in zip(load_keys, load_success) if loaded
                    ]
                    failed = [
                        key
                        for key, loaded in zip(load_keys, load_success)
                        if not loaded
                    ]
                else:
                    num_succeeded = self._load_progress.pop(finished.job_id, 0)
                    successful = load_keys[:num_succeeded]
                    failed = load_keys[num_succeeded:]
                self._lookup_manager.mark_miss(failed)
                results.append(
                    JobResult(
                        job_id=finished.job_id,
                        success=False,
                        successful_keys=tuple(successful) if successful else None,
                        transfer_time=finished.transfer_time,
                        transfer_bytes=transfer_bytes,
                        finished_at=finished.finished_at,
                    )
                )
                continue
            results.append(
                JobResult(
                    job_id=finished.job_id,
                    success=finished.success,
                    transfer_time=finished.transfer_time,
                    transfer_bytes=transfer_bytes,
                    finished_at=finished.finished_at,
                )
            )
        return results

    @override
    def take_events(self) -> Iterable[OffloadingEvent]:
        if self.events is not None:
            yield from self.events
            self.events.clear()

    @contextmanager
    def _drain_scope(self):
        """Mark the tier as draining when the block runs"""
        self._draining = True
        try:
            yield
        finally:
            self._draining = False

    def _materialize_under_lock(self, transfer_job: TransferJob) -> bool:
        """Determine if the manager_lock can be acquired and materialize
        job under the lock.
        Returns True, if lock acquired and materialization successful.
        Returns False, if lock can't be acquired or materialization failed.
        Raise if materialize() raises.
        """
        while True:
            if self._draining:
                return False
            if self.manager_lock.acquire(timeout=_MANAGER_LOCK_POLL_S):
                try:
                    return transfer_job.materialize()
                finally:
                    self.manager_lock.release()

    @override
    def drain_jobs(self) -> None:
        """Block until all in-flight transfers in the threadpool finish."""
        with self._drain_scope():
            self._pool.wait_idle()

    def on_request_finished(self, req_context: ReqContext) -> None:
        self._lookup_manager.cleanup(req_context.req_id)

    @override
    def on_schedule_end(self, context: ScheduleEndContext) -> None:
        self._lookup_manager.flush()

    @override
    def shutdown(self) -> None:
        """Release resources held by this tier.

        Shuts down the lookup manager and the thread pool,
        clearing pending tasks and waiting for active threads to complete.
        """
        self._lookup_manager.shutdown()
        with self._drain_scope():
            self._pool.shutdown(wait=True)
        if self._shard_pool is not None:
            self._shard_pool.shutdown(wait=True)
