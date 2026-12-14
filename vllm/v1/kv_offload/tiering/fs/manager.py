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

import json
import os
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
from vllm.v1.kv_offload.file_mapper import FileMapper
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
from vllm.v1.kv_offload.tiering.store_pacer import StorePacer, StoreSlice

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
        store_pacing: bool = False,
    ):
        """Args:
        offloading_spec: Contains normalized offloading configuration and
            blocks_per_chunk.
        parent_ctx: Handles into the composing tiering manager.
        tier_type: Tier type identifier, set by SecondaryTierFactory.
        root_dir: Root directory for block files.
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
        store_pacing: Hold stores while loads or lookups wait on this tier,
            and send them in slices (see StorePacer). Cannot be combined with
            backpressure_detector.

        """
        if store_pacing and backpressure_detector is not None:
            raise ValueError(
                f"{tier_type!r} tier: store_pacing and backpressure cannot both "
                "be enabled; configure backpressure per tier for the others"
            )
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
        self._job_block_counts: dict[JobId | StoreSlice, int] = {}

        self._block_size: int = self.block_size_bytes

        # Opt in; FileMapper enables it only for a parallelism-invariant block.
        self.file_mapper = FileMapper.from_offloading_spec(
            root_dir=root_dir,
            offloading_spec=offloading_spec,
            blocks_per_file=offloading_spec.blocks_per_chunk,
            parallel_agnostic=True,
        )

        config_path = self.file_mapper.get_config_file_path()

        # Write config file. A read-only tier must not write anything, and may
        # be backed by a read-only mount (where even mkdir fails), so only a
        # writable tier touches the directory or creates the file.
        if self.access_mode.can_write:
            os.makedirs(os.path.dirname(config_path), exist_ok=True)
            if not os.path.exists(config_path):
                with open(config_path, "w") as f:
                    json.dump(
                        self.file_mapper.get_run_config(), f, indent=2, sort_keys=True
                    )

        # Prefer O_DIRECT to bypass the page cache, but fall back to buffered
        # I/O on filesystems that reject it (e.g. overlayfs, some NFS mounts)
        # rather than failing every block.
        # This can result in a write as part of the probe even if we are in
        # read only mode.
        self._use_o_direct = probe_o_direct(os.path.dirname(config_path))
        if not self._use_o_direct:
            logger.warning(
                "O_DIRECT is not supported at '%s'; falling back to buffered "
                "I/O for the '%s' KV offload tier.",
                root_dir,
                tier_type,
            )

        self._pool: DualQueueThreadPool[JobId | StoreSlice] = DualQueueThreadPool(
            n_read_threads,
            n_write_threads,
            thread_name_prefix="vllm_kv_py_fs",
        )
        self._store_pacer = (
            StorePacer(
                self._submit_store_slice, len(self._primary_kv_view), self._block_size
            )
            if store_pacing
            else None
        )

        self._lookup_manager = FsAsyncLookupManager(self.file_mapper, self.tier_type)
        # Set while drain_jobs() / shutdown waits on the pool
        self._draining = False

    @override
    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        result = self._lookup_manager.lookup(key, req_context)
        if result is None:
            if self._store_pacer is not None:
                self._store_pacer.on_lookup_retry()
            return LookupResult.RETRY
        return LookupResult.HIT if result else LookupResult.MISS

    @override
    def submit_store(self, job_metadata: TransferJob) -> None:
        self._store_jobs[job_metadata.job_id] = job_metadata
        if self._store_pacer is not None:
            self._store_pacer.submit_store(job_metadata)
            return
        self._enqueue_store(
            job_metadata.job_id, job_metadata.keys, job_metadata.chunk_ids
        )

    def _submit_store_slice(self, store_slice: StoreSlice) -> None:
        self._enqueue_store(store_slice, store_slice.keys, store_slice.chunk_ids)

    def _enqueue_store(
        self,
        token: JobId | StoreSlice,
        keys: Iterable[OffloadKey],
        chunk_ids: Iterable[int],
    ) -> None:
        paths = [self.file_mapper.get_file_name(key) for key in keys]
        offsets = [int(cid) * self._block_size for cid in chunk_ids]

        def store_task() -> None:
            self._job_block_counts[token] = batch_store_block(
                paths,
                self._primary_kv_view,
                offsets,
                self._block_size,
                self._use_o_direct,
            )

        self._pool.enqueue_store(token, 1, [store_task])

    @override
    def submit_load(self, job_metadata: TransferJob) -> None:
        job_id = job_metadata.job_id
        if self._store_pacer is not None:
            self._store_pacer.on_load_submitted(job_id)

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
            # TODO (varun): Path generation is expensive. Consider doing in
            # Scheduler thread.
            paths = [self.file_mapper.get_file_name(k) for k in keys]
            offsets = [int(cid) * self._block_size for cid in job_metadata.chunk_ids]
            assert len(paths) == len(offsets)

            try:
                batch_load_block(
                    paths,
                    self._primary_kv_view,
                    offsets,
                    self._block_size,
                    self._use_o_direct,
                )
            except OSError as exc:
                # Runs on the pool worker thread. Record how many blocks loaded
                # before the failure so get_finished_jobs can keep them; this
                # write precedes task_done, so the scheduler reads it safely
                # under the GIL once the finished queue hands back this job.
                num_succeeded = getattr(exc, "num_succeeded", 0)
                self._load_progress[job_id] = num_succeeded
                # Surfaces errno (e.g. EMFILE "Too many open files") for both
                # the C and Python load paths.
                logger.debug(
                    "Load of %d blocks for job %s failed at block %d: %s",
                    len(paths),
                    job_id,
                    num_succeeded,
                    exc,
                )
                raise

        self._pool.enqueue_load(job_id, 1, [load_task])

    @override
    def get_finished_jobs(self) -> Iterable[JobResult]:
        """Collect finished jobs; a failed promotion marks only its failed keys
        as a miss here (scheduler thread)."""
        if self._job_errors:
            # Raise allocation errors in scheduler thread.
            raise next(iter(self._job_errors.values()))
        results = []
        for done in self._pool.get_finished():
            token = done.job_id
            block_count = self._job_block_counts.pop(token, None)
            transfer_bytes = (
                block_count * self._block_size if block_count is not None else None
            )
            if isinstance(token, StoreSlice):
                assert self._store_pacer is not None
                self._store_pacer.on_slice_finished(
                    token,
                    done.success,
                    done.transfer_time,
                    transfer_bytes,
                    done.finished_at,
                )
                continue
            results.append(
                JobResult(
                    job_id=token,
                    success=done.success,
                    transfer_time=done.transfer_time,
                    transfer_bytes=transfer_bytes,
                    finished_at=done.finished_at,
                )
            )
        if self._store_pacer is not None:
            for result in results:
                self._store_pacer.on_load_finished(result.job_id)
            results.extend(self._store_pacer.take_finished())

        for result in results:
            job_id, success = result.job_id, result.success
            job = self._store_jobs.pop(job_id, None)
            if job is not None and success:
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
            load_keys = self._load_job_keys.pop(job_id, None)
            num_succeeded = self._load_progress.pop(job_id, 0)
            if load_keys is not None and not success:
                # A batched load stops at the first bad block and reports how
                # many loaded before it. Those earlier blocks are kept in the
                # primary tier (reported via successful_keys); only this block
                # and the ones after it are marked a miss and recomputed.
                successful = load_keys[:num_succeeded]
                failed = load_keys[num_succeeded:]
                self._lookup_manager.mark_miss(failed)
                result.successful_keys = tuple(successful) if successful else None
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
        """Fail queued stores, then block until all in-flight transfers in the
        threadpool finish."""
        if self._store_pacer is not None:
            self._store_pacer.cancel_queued()
        with self._drain_scope():
            self._pool.wait_idle()

    def on_request_finished(self, req_context: ReqContext) -> None:
        self._lookup_manager.cleanup(req_context.req_id)

    @override
    def on_schedule_end(self, context: ScheduleEndContext) -> None:
        self._lookup_manager.flush()
        if self._store_pacer is not None:
            self._store_pacer.release_stores()

    @override
    def shutdown(self) -> None:
        """Release resources held by this tier.

        Shuts down the lookup manager and the thread pool,
        clearing pending tasks and waiting for active threads to complete.
        """
        self._lookup_manager.shutdown()
        with self._drain_scope():
            self._pool.shutdown(wait=True)
