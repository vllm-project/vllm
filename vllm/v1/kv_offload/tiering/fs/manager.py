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

import itertools
import json
import os
from collections.abc import Iterable
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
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
from vllm.v1.kv_offload.tiering.fs.thread_pool import BatchingDualQueueThreadPool

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import OffloadingSpec

logger = init_logger(__name__)

# How long a load worker waits on the manager lock between drain checks.
_MANAGER_LOCK_POLL_S: float = 0.5


@dataclass
class _BatchResult:
    # Blocks actually read or written; Used for reporting transfer_bytes
    transferred_blocks: int
    successful_keys: list[OffloadKey] | None = None


@dataclass
class _JobRecord:
    """Per-job state shared by the submit path and get_finished_jobs."""

    job: TransferJob
    batch_results: dict[int, _BatchResult | None] = field(default_factory=dict)

    def transferred_blocks(self) -> int | None:
        results = [r for r in self.batch_results.values() if r is not None]
        if not results:
            return None
        return sum(r.transferred_blocks for r in results)

    def successful_keys(self) -> list[OffloadKey] | None:
        keys = [
            r.successful_keys
            for r in self.batch_results.values()
            if (r is not None and r.successful_keys is not None)
        ]
        if not keys:
            return None
        return list(itertools.chain.from_iterable(keys))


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
        # Record job execution information.
        self._job_records: dict[JobId, _JobRecord] = {}
        # Fatal errors recorded by FS worker threads.
        self._job_errors: dict[JobId, Exception] = {}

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

        self._pool = BatchingDualQueueThreadPool(
            n_read_threads,
            n_write_threads,
            self._prepare_blocks,
            thread_name_prefix="vllm_kv_py_fs",
        )

        self._lookup_manager = FsAsyncLookupManager(self.file_mapper, self.tier_type)
        # Set while drain_jobs() / shutdown waits on the pool
        self._draining = False

    def _store_task(
        self,
        job_id: JobId,
        batch_id: int,
        paths: list[str],
        offsets: list[int],
        keys: list[OffloadKey],
    ) -> None:
        num_transferred = batch_store_block(
            paths,
            self._primary_kv_view,
            offsets,
            self._block_size,
            self._use_o_direct,
        )
        assert num_transferred is not None
        self._job_records[job_id].batch_results[batch_id] = _BatchResult(
            transferred_blocks=num_transferred,
            successful_keys=keys,
        )

    def _load_task(
        self,
        job_id: int,
        batch_id: int,
        paths: list[str],
        offsets: list[int],
        keys: list[OffloadKey],
    ) -> None:
        num_succeeded = 0
        try:
            batch_load_block(
                paths,
                self._primary_kv_view,
                offsets,
                self._block_size,
                self._use_o_direct,
            )
            num_succeeded = len(keys)
        except Exception as exc:
            num_succeeded = getattr(exc, "num_succeeded", 0)
            logger.debug(
                "Load of %d blocks for job %s failed at block %d: %s",
                len(keys),
                job_id,
                num_succeeded,
                exc,
            )
            raise
        finally:
            self._job_records[job_id].batch_results[batch_id] = _BatchResult(
                transferred_blocks=num_succeeded,
                successful_keys=keys[:num_succeeded],
            )

    def _make_batches(
        self, job: TransferJob, n_batches: int
    ) -> list[BatchingDualQueueThreadPool.BatchFn]:
        assert len(job.keys) != 0
        record = self._job_records[job.job_id]
        keys = list(job.keys)
        paths = [self.file_mapper.get_file_name(key) for key in keys]
        offsets = [int(cid) * self._block_size for cid in job.chunk_ids]

        n_keys = len(keys)
        n_batches = min(n_batches, n_keys)
        assert n_batches > 0
        batch_size, remainder = divmod(n_keys, n_batches)
        task = self._load_task if job.is_promotion else self._store_task

        batch_fns = []
        start = 0
        for batch_id in range(n_batches):
            end = start + batch_size + (1 if batch_id < remainder else 0)
            # Keep results in batch order even when tasks finish out of order.
            record.batch_results[batch_id] = None
            batch_fns.append(
                partial(
                    task,
                    job.job_id,
                    batch_id,
                    paths[start:end],
                    offsets[start:end],
                    keys[start:end],
                )
            )
            start = end
        return batch_fns

    def _prepare_blocks(
        self, job: TransferJob, n_batches: int
    ) -> list[BatchingDualQueueThreadPool.BatchFn] | None:
        if job.is_promotion:
            try:
                if not self._materialize_under_lock(job):
                    return []
            except Exception as exc:
                self._job_errors[job.job_id] = exc
                logger.debug("Failed to materialize job %s: %s", job.job_id, exc)
                return None

        if len(job.keys) == 0:
            return []
        return self._make_batches(job, n_batches)

    @override
    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        result = self._lookup_manager.lookup(key, req_context)
        if result is None:
            return LookupResult.RETRY
        return LookupResult.HIT if result else LookupResult.MISS

    @override
    def submit_store(self, job_metadata: TransferJob) -> None:
        record = _JobRecord(job_metadata)
        self._job_records[job_metadata.job_id] = record
        self._pool.enqueue(job_metadata)

    @override
    def submit_load(self, job_metadata: TransferJob) -> None:
        record = _JobRecord(job_metadata)
        self._job_records[job_metadata.job_id] = record
        self._pool.enqueue(job_metadata)

    @override
    def get_finished_jobs(self) -> Iterable[JobResult]:
        """Collect finished jobs; a failed promotion marks only its failed keys
        as a miss here (scheduler thread)."""
        if self._job_errors:
            raise next(iter(self._job_errors.values()))
        results = []
        for finished in self._pool.get_finished():
            job_id = finished.job_id

            if (exc := self._job_errors.get(job_id)) is not None:
                raise exc

            record = self._job_records.pop(job_id)
            block_count = record.transferred_blocks()
            transfer_bytes = (
                block_count * self._block_size if block_count is not None else None
            )

            if (not record.job.is_promotion) and (
                success_keys := record.successful_keys()
            ) is not None:
                self._lookup_manager.mark_present(success_keys)
                if self.events is not None:
                    req_ctx = record.job.req_context
                    self.events.append(
                        OffloadingEvent(
                            keys=list(success_keys),
                            medium=self.medium,
                            removed=False,
                            locality=self.locality,
                            req_id=req_ctx.req_id,
                            positions=[
                                req_ctx.get_offload_key_position(k)
                                for k in success_keys
                            ],
                        )
                    )

            successful_keys = None
            if (
                record.job.is_promotion
                and not finished.success
                and (success_keys := record.successful_keys()) is not None
            ):
                # failed load job
                fail_keys = set(record.job.keys) - set(success_keys)
                self._lookup_manager.mark_miss(fail_keys)
                successful_keys = tuple(success_keys) if success_keys else None

            results.append(
                JobResult(
                    job_id=finished.job_id,
                    success=finished.success,
                    successful_keys=successful_keys,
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
