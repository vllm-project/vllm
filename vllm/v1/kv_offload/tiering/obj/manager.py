# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Object store secondary tier implementation."""

import ctypes
import time
from collections.abc import Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, NamedTuple

import numpy as np

from vllm.distributed.nixl_utils import NixlWrapper as nixl_agent
from vllm.distributed.nixl_utils import nixl_agent_config
from vllm.logger import init_logger
from vllm.v1.kv_offload.async_lookup import AsyncLookupManager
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
from vllm.v1.kv_offload.tiering.backpressure import BackpressureDetector
from vllm.v1.kv_offload.tiering.base import (
    JobId,
    JobResult,
    ParentContext,
    ScheduleEndContext,
    TransferJob,
)
from vllm.v1.kv_offload.tiering.deferred_setup import DeferredPrimaryRegionSetup
from vllm.v1.kv_offload.tiering.obj.config import (
    AzureBlobStoreConfig,
    InfiniaStoreConfig,
    ObjStoreConfig,
)

if TYPE_CHECKING:
    from nixl._api import nixl_prepped_dlist_handle, nixl_xfer_handle

    from vllm.v1.kv_offload.base import OffloadingSpec

logger = init_logger(__name__)

NIXL_WRITE = "WRITE"
NIXL_READ = "READ"
NIXL_PROC = "PROC"
NIXL_DONE = "DONE"

# Device ID for CPU DRAM descriptors. DRAM is not a multi-device resource so
# the device ID is always 0.
NIXL_DEV_ID: int = 0

# Fields for NIXL OBJ descriptors: (addr, len, dev_id, obj_key).
# For existence probes addr and len are placeholders — no data is read.
# dev_id=0 is reserved for probes; transfers start from 1.
_PROBE_ADDR: int = 0
_PROBE_LEN: int = 1
_PROBE_DEV_ID: int = 0
_CUOBJ_MAX_MEMORY_REG_SIZE_BYTES = 4 * 1024 * 1024 * 1024 - 64 * 1024

# Object store client -> store_config schema.
_CLIENTS: dict[
    str, type[ObjStoreConfig] | type[AzureBlobStoreConfig] | type[InfiniaStoreConfig]
] = {
    "nixl-obj": ObjStoreConfig,
    "nixl-azure-blob": AzureBlobStoreConfig,
    "nixl-infinia": InfiniaStoreConfig,
}


class TransferEntry(NamedTuple):
    xfer_handle: "nixl_xfer_handle"
    files_desc: object
    obj_handle: "nixl_prepped_dlist_handle"
    staging: "StagedRows | None" = None


@dataclass
class StagedRows:
    """A job's rows copied back to back. An object is written whole, so a row
    split into pieces is gathered here before a store and scattered from here
    after a load; a job that has such rows stages all of its rows."""

    job: TransferJob
    op: str
    buffer: np.ndarray
    reg: object = None
    dlist: "nixl_prepped_dlist_handle | None" = None
    # The gather (store) or scatter (load) running off the scheduler thread.
    copy: "Future[None] | None" = None
    transfer_time: float | None = None


def _build_primary_dram_descriptors(
    base_addr: int,
    num_blocks: int,
    stride: int,
    max_registration_bytes: int = _CUOBJ_MAX_MEMORY_REG_SIZE_BYTES,
) -> list[tuple[int, int, int, str]]:
    if stride > max_registration_bytes:
        raise ValueError(
            "Object store RDMA cannot register a primary-tier block larger "
            f"than {max_registration_bytes} bytes: block size is {stride} bytes"
        )
    blocks_per_registration = max_registration_bytes // stride
    descriptors = []
    for start_block in range(0, num_blocks, blocks_per_registration):
        block_count = min(blocks_per_registration, num_blocks - start_block)
        descriptors.append(
            (
                base_addr + start_block * stride,
                block_count * stride,
                NIXL_DEV_ID,
                "",
            )
        )
    return descriptors


class ObjAsyncLookupManager(AsyncLookupManager):
    """Async lookup manager for ObjectStoreSecondaryTierManager.

    Batches existence probes into a single query_memory() call so the
    background thread issues one round-trip per step instead of one per key.
    """

    def __init__(
        self,
        tier: "ObjectStoreSecondaryTierManager",
        tier_type: str,
    ) -> None:
        super().__init__(tier_type=tier_type)
        self._tier = tier

    def batch_lookup(
        self, keys: list[OffloadKey], req_context: ReqContext
    ) -> Iterable[bool]:
        descriptors = [
            (
                _PROBE_ADDR,
                _PROBE_LEN,
                _PROBE_DEV_ID,
                self._tier._file_mapper.get_file_name(k),
            )
            for k in keys
        ]
        results = self._tier._agent.query_memory(
            descriptors, self._tier._backend, "OBJ"
        )
        return (r is not None for r in results)


class ObjectStoreSecondaryTierManager(DeferredPrimaryRegionSetup):
    """Secondary tier for S3-compatible, Azure Blob, or Infinia storage.

    Handles CPU DRAM <-> object storage transfers. GPU <-> CPU is managed by the
    primary tier. Object keys are formed as `{prefix}/{hash_shard}/{hash}.bin`.
    """

    medium: ClassVar[Medium] = Medium.STORAGE
    supports_kv_regions: ClassVar[bool] = True

    def __init__(
        self,
        offloading_spec: "OffloadingSpec",
        parent_ctx: "ParentContext",
        tier_type: str,
        store_config: dict,
        prefix: str = "",
        io_threads: int = 4,
        enable_kv_events: bool = False,
        locality: str | None = None,
        backpressure_detector: BackpressureDetector | None = None,
        access_mode: OffloadAccessMode | str = OffloadAccessMode.READWRITE,
        client: str = "nixl-obj",
    ):
        """Args:
        offloading_spec: Offloading configuration.
        parent_ctx: Handles into the composing tiering manager.
        tier_type: Tier type identifier, set by SecondaryTierFactory.
        store_config: Connection parameters for the selected client.
        prefix: Key prefix prepended to all object keys.
        io_threads: Number of NIXL I/O threads.
        enable_kv_events: Emit BlockStored KV events for blocks
            successfully stored to this tier. Effective only when KV
            cache events are enabled globally (kv_events_config).
        locality: Whether this tier's storage is LOCAL or REMOTE relative
            to the publishing vLLM instance.
        backpressure_detector: Optional backpressure detector.
        access_mode: `read` serves loads but never writes blocks, `write`
            writes blocks but never serves loads, and `readwrite` (default)
            does both.
        client: Object store client: nixl-obj, nixl-azure-blob, or
            nixl-infinia.

        """
        super().__init__(
            offloading_spec,
            parent_ctx,
            tier_type,
            backpressure_detector,
            access_mode=access_mode,
        )
        self.locality = Locality(locality) if locality is not None else None
        if client not in _CLIENTS:
            raise ValueError(
                f"Unsupported object store client {client!r}; "
                f"expected one of {sorted(_CLIENTS)}"
            )
        config_cls = _CLIENTS[client]
        self._backend = config_cls.nixl_backend
        self._connectivity_hint = config_cls.connectivity_hint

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
        # Keys of in-flight load (promotion) jobs, so a failed download can
        # mark its own cached lookup verdicts False (see get_finished_jobs).
        self._load_job_keys: dict[JobId, list[OffloadKey]] = {}

        agent_config = nixl_agent_config(backends=[], capture_telemetry=True)
        self._agent = nixl_agent("ObjAgent", agent_config)
        obj_config = config_cls(**store_config)
        params = {**obj_config.to_nixl_params(), "num_threads": str(io_threads)}
        self._agent.create_backend(self._backend, params)
        self._transfers: dict[int, TransferEntry] = {}
        # Buffered results awaiting the next get_finished_jobs() call:
        # submission-time failures + poll-time completions accumulated
        # during drain_jobs().
        self._pending_results: list[JobResult] = []
        self._primary_reg = None
        root_dir = f"{prefix}/" if prefix else ""
        # Opt in; FileMapper enables it only for a parallelism-invariant block.
        self._file_mapper = FileMapper.from_offloading_spec(
            root_dir,
            offloading_spec,
            blocks_per_file=offloading_spec.blocks_per_chunk,
            parallel_agnostic=True,
        )
        self._next_obj_dev_id: int = 1  # dev_id=0 is reserved for _exists() probes

        self._dram_prepped_handle: nixl_prepped_dlist_handle | None = None
        self._staged: dict[JobId, StagedRows] = {}
        self._copy_pool: ThreadPoolExecutor | None = None
        if offloading_spec.extra_kv_regions:
            self._copy_pool = ThreadPoolExecutor(
                max_workers=io_threads, thread_name_prefix="vllm_kv_obj_stage"
            )
        self._init_region(self._register_primary_region)

    def _register_primary_region(self) -> None:
        self._probe_connectivity()
        base_addr = ctypes.addressof(ctypes.c_char.from_buffer(self._primary_kv_view))
        stride = self.block_size_bytes
        dram_descriptors = _build_primary_dram_descriptors(
            base_addr, len(self._primary_kv_view), stride
        )
        all_blocks = [
            (base_addr + i * stride, stride, NIXL_DEV_ID)
            for i in range(len(self._primary_kv_view))
        ]
        # NIXL_INIT_AGENT marks this as the local side; make_prepped_xfer requires
        # local_xfer_side tagged with NIXL_INIT_AGENT and remote_xfer_side tagged
        # with the peer agent name ("ObjAgent").
        self._primary_reg = self._agent.register_memory(dram_descriptors, "DRAM")
        try:
            self._dram_prepped_handle = self._agent.prep_xfer_dlist(
                "NIXL_INIT_AGENT", all_blocks, "DRAM"
            )
            self._lookup_manager = ObjAsyncLookupManager(
                tier=self, tier_type=self.tier_type
            )
        except Exception:
            if self._dram_prepped_handle is not None:
                self._agent.release_dlist_handle(self._dram_prepped_handle)
                self._dram_prepped_handle = None
            self._agent.deregister_memory(self._primary_reg)
            self._primary_reg = None
            raise

    def _probe_connectivity(self) -> None:
        """Verify object store connectivity at startup via a NIXL lookup probe.

        Performs a single exists() check against a synthetic key that will
        never exist. A True/False result confirms the bucket is reachable;
        an exception indicates misconfigured obj store params and raises RuntimeError.
        """
        probe_key = "__nixl_probe__/connectivity_test"
        try:
            self._exists(probe_key)
            logger.info("Object store tier connectivity probe succeeded")
        except Exception as e:
            raise RuntimeError(
                f"Object store tier connectivity probe failed — "
                f"{self._connectivity_hint} Error: {e}"
            ) from e

    def _exists(self, obj_key: str) -> bool:
        results = self._agent.query_memory(
            [(_PROBE_ADDR, _PROBE_LEN, _PROBE_DEV_ID, obj_key)],
            self._backend,
            "OBJ",
        )
        return results[0] is not None

    def _submit_transfer(
        self, job: TransferJob, op: str, staging: "StagedRows | None" = None
    ) -> None:
        """Submit an async transfer. op is 'WRITE' (store) or 'READ' (load).

        Moves the job's primary-tier rows in place, or ``staging``'s rows if
        given.
        """
        job_id = job.job_id
        # The OBJ backend maps devId -> obj_key. All descriptors must have
        # unique devIds or later registrations overwrite earlier ones.
        nixl_files = [
            (0, nbytes, dev_id, self._file_mapper.get_file_name(key))
            for dev_id, (key, nbytes) in enumerate(
                zip(job.keys, self._rows_nbytes(job.chunk_ids)), self._next_obj_dev_id
            )
        ]
        self._next_obj_dev_id += len(nixl_files)

        files_desc = None
        obj_handle = None
        xfer_handle = None
        try:
            if staging is None:
                local_dlist = self._dram_prepped_handle
                # NIXL takes indices as int32; a wider dtype costs a conversion.
                local_indices = np.asarray(job.chunk_ids, dtype=np.int32)
            else:
                self._register_staging(staging)
                local_dlist = staging.dlist
                local_indices = np.arange(len(nixl_files), dtype=np.int32)

            files_desc = self._agent.register_memory(nixl_files, "OBJ")
            if files_desc is None:
                raise RuntimeError("register_memory (OBJ) returned no descriptors")

            obj_handle = self._agent.prep_xfer_dlist("ObjAgent", files_desc.trim())
            if not obj_handle:
                raise RuntimeError("prep_xfer_dlist (OBJ) returned no handle")

            xfer_handle = self._agent.make_prepped_xfer(
                op,
                local_dlist,
                local_indices,
                obj_handle,
                np.arange(len(nixl_files), dtype=np.int32),
            )
            if not xfer_handle:
                raise RuntimeError("make_prepped_xfer returned no handle")

            state = self._agent.transfer(xfer_handle)
            if state == "ERR":
                raise RuntimeError("transfer returned ERR")
        except Exception as exc:
            logger.warning("NIXL %s submission failed for job %d: %s", op, job_id, exc)
            for method, handle in (
                ("release_xfer_handle", xfer_handle),
                ("release_dlist_handle", obj_handle),
                ("deregister_memory", files_desc),
            ):
                if handle:
                    try:
                        getattr(self._agent, method)(handle)
                    except Exception as cleanup_exc:
                        logger.warning(
                            "%s failed for job %d: %s", method, job_id, cleanup_exc
                        )
            self._release_staging(job_id, staging)
            self._pending_results.append(JobResult(job_id=job_id, success=False))
            return

        self._transfers[job_id] = TransferEntry(
            xfer_handle=xfer_handle,
            files_desc=files_desc,
            obj_handle=obj_handle,
            staging=staging,
        )

    def _rows_nbytes(self, rows: np.ndarray) -> list[int]:
        # An out-of-range row fails the transfer rather than the submit call.
        kv_rows = self.kv_rows
        if len(kv_rows.regions) == 1:
            return [self.block_size_bytes] * len(rows)
        nbytes = np.full(len(rows), self.block_size_bytes)
        valid = (rows >= 0) & (rows < kv_rows.num_rows)
        nbytes[valid] = kv_rows.row_nbytes_of(rows[valid])
        return nbytes.tolist()

    def _register_staging(self, staging: StagedRows) -> None:
        base = staging.buffer.ctypes.data
        staging.reg = self._agent.register_memory(
            [(base, staging.buffer.nbytes, NIXL_DEV_ID, "")], "DRAM"
        )
        if staging.reg is None:
            raise RuntimeError("register_memory (staging) returned no descriptors")
        chunk_ids = staging.job.chunk_ids
        kv_rows = self.kv_rows
        row_nbytes = kv_rows.row_nbytes_of(chunk_ids)
        offsets = base + np.cumsum(row_nbytes) - row_nbytes
        descs = [
            (offset, nbytes, NIXL_DEV_ID)
            for offset, nbytes in zip(offsets.tolist(), row_nbytes.tolist())
        ]
        staging.dlist = self._agent.prep_xfer_dlist("NIXL_INIT_AGENT", descs, "DRAM")
        if not staging.dlist:
            raise RuntimeError("prep_xfer_dlist (staging) returned no handle")

    def _release_staging(self, job_id: JobId, staging: StagedRows | None) -> None:
        if staging is None:
            return
        try:
            if staging.dlist:
                self._agent.release_dlist_handle(staging.dlist)
            if staging.reg is not None:
                self._agent.deregister_memory(staging.reg)
        except Exception as exc:
            logger.warning("staging release failed for job %d: %s", job_id, exc)
        staging.dlist = None
        staging.reg = None

    def _submit(self, job: TransferJob, op: str) -> None:
        chunk_ids = job.chunk_ids
        if not len(chunk_ids) or chunk_ids.max() < len(self._primary_kv_view):
            self._submit_transfer(job, op)
            return
        assert self._copy_pool is not None
        kv_rows = self.kv_rows
        if chunk_ids.min() < 0 or chunk_ids.max() >= kv_rows.num_rows:
            logger.warning("job %d names a row outside the KV regions", job.job_id)
            self._pending_results.append(JobResult(job_id=job.job_id, success=False))
            return
        rows = chunk_ids.tolist()
        nbytes = kv_rows.rows_nbytes(chunk_ids)
        staging = StagedRows(job=job, op=op, buffer=np.empty(nbytes, np.uint8))
        if op == NIXL_WRITE:
            staging.copy = self._copy_pool.submit(kv_rows.gather, rows, staging.buffer)
            self._staged[job.job_id] = staging
        else:
            self._submit_transfer(job, op, staging)

    def _scatter_staged(self, staging: StagedRows, transfer_time: float | None) -> None:
        assert self._copy_pool is not None
        staging.transfer_time = transfer_time
        staging.copy = self._copy_pool.submit(
            self.kv_rows.scatter, staging.job.chunk_ids.tolist(), staging.buffer
        )
        self._staged[staging.job.job_id] = staging

    def _poll_staged(self) -> None:
        """Advance staged jobs whose gather or scatter has finished: a
        gathered store starts its upload; a scattered load completes."""
        for job_id, staging in list(self._staged.items()):
            assert staging.copy is not None
            if not staging.copy.done():
                continue
            del self._staged[job_id]
            error = staging.copy.exception()
            if error is not None:
                logger.warning("staging copy failed for job %d: %s", job_id, error)
            if staging.op == NIXL_READ or error is not None:
                self._pending_results.append(
                    JobResult(
                        job_id=job_id,
                        success=error is None,
                        transfer_time=staging.transfer_time,
                    )
                )
            else:
                self._submit_transfer(staging.job, NIXL_WRITE, staging)

    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        if not self._request_is_ready(req_context):
            return LookupResult.MISS
        result = self._lookup_manager.lookup(key, req_context)
        if result is None:
            return LookupResult.RETRY
        return LookupResult.HIT if result else LookupResult.MISS

    def submit_store(self, job_metadata: TransferJob) -> None:
        if not self._request_is_ready(job_metadata.req_context):
            self._pending_results.append(
                JobResult(job_id=job_metadata.job_id, success=False)
            )
            return
        self._store_jobs[job_metadata.job_id] = job_metadata
        self._submit(job_metadata, NIXL_WRITE)

    def submit_load(self, job_metadata: TransferJob) -> None:
        if not self._request_is_ready(job_metadata.req_context):
            self._pending_results.append(
                JobResult(job_id=job_metadata.job_id, success=False)
            )
            return
        if not job_metadata.materialize() or not job_metadata.keys:
            self._pending_results.append(
                JobResult(job_id=job_metadata.job_id, success=True)
            )
            return
        self._load_job_keys[job_metadata.job_id] = list(job_metadata.keys)
        self._submit(job_metadata, NIXL_READ)

    def on_request_finished(self, req_context: ReqContext) -> None:
        if self._finish_request(req_context):
            self._lookup_manager.cleanup(req_context.req_id)

    def on_schedule_end(self, context: ScheduleEndContext) -> None:
        if self.is_ready():
            self._lookup_manager.flush()

    def _poll_active_transfers(self) -> None:
        """Poll all in-flight transfers once; move newly-completed (success or
        failure) into `_pending_results` and release their NIXL handles."""
        for job_id, entry in list(self._transfers.items()):
            try:
                state = self._agent.check_xfer_state(entry.xfer_handle)
            except Exception as exc:
                success = False
                logger.warning("check_xfer_state raised for job %d: %s", job_id, exc)
            else:
                if state == NIXL_PROC:
                    continue
                if state == NIXL_DONE:
                    success = True
                else:
                    success = False
                    logger.warning("transfer failed job=%d state=%s", job_id, state)

            transfer_time = None
            if success:
                # Telemetry is optional: some NIXL builds are compiled without
                # it and raise here. A metrics failure must not fail a transfer
                # that already completed.
                try:
                    telemetry = self._agent.get_xfer_telemetry(entry.xfer_handle)
                except Exception:
                    logger.warning_once(
                        "NIXL transfer telemetry is unavailable; offload "
                        "transfer timings will be omitted."
                    )
                else:
                    transfer_time = telemetry.xferDuration / 1e6

            try:
                self._agent.release_xfer_handle(entry.xfer_handle)
            except Exception as exc:
                # Keep the entry until NIXL confirms that the transfer handle
                # can be released. The transfer may still access primary-tier
                # memory, so publishing its result would allow unsafe reuse.
                logger.warning("release_xfer_handle failed for job %d: %s", job_id, exc)
                continue

            # Once the transfer handle is released, these remaining cleanup
            # failures must not suppress the job completion. They can leak
            # NIXL metadata, but cannot leave an active data transfer behind.
            try:
                self._agent.release_dlist_handle(entry.obj_handle)
            except Exception as exc:
                logger.warning(
                    "release_dlist_handle failed for job %d: %s", job_id, exc
                )
            try:
                self._agent.deregister_memory(entry.files_desc)
            except Exception as exc:
                logger.warning("deregister_memory failed for job %d: %s", job_id, exc)

            del self._transfers[job_id]
            staging = entry.staging
            self._release_staging(job_id, staging)
            if staging is not None and staging.op == NIXL_READ and success:
                self._scatter_staged(staging, transfer_time)
                continue
            self._pending_results.append(
                JobResult(
                    job_id=job_id,
                    success=success,
                    transfer_time=transfer_time,
                )
            )

    def get_finished_jobs(self) -> Iterable[JobResult]:
        """Poll transfers; a failed promotion marks its cached verdicts False
        here (scheduler thread)."""
        self._poll_active_transfers()
        self._poll_staged()
        results = self._pending_results
        self._pending_results = []
        for result in results:
            job = self._store_jobs.pop(result.job_id, None)
            if result.success and job is not None:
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
            # Mark only the keys that did not load as a miss; the request
            # recomputes them. The miss is per-request (cleared when the request
            # finishes), so other requests still HIT the blocks that loaded
            # fine. nixl reports the batch as a whole (successful_keys is None),
            # so today this marks all keys; the subtraction keeps it correct if
            # partial results are ever reported.
            load_keys = self._load_job_keys.pop(result.job_id, None)
            if load_keys is not None and not result.success:
                successful = set(result.successful_keys or ())
                failed = [k for k in load_keys if k not in successful]
                self._lookup_manager.mark_miss(failed)
        return results

    def take_events(self) -> Iterable[OffloadingEvent]:
        if self.events is not None:
            yield from self.events
            self.events.clear()

    def drain_jobs(self) -> None:
        """Block until every submitted transfer has completed or failed.

        nixl exposes only `check_xfer_state` (poll-based), so this loops
        until `_transfers` is empty. Results accumulate in
        `_pending_results` and are surfaced by the next
        `get_finished_jobs()` call.
        """
        start = time.monotonic()
        warned = False
        while self._transfers or self._staged:
            self._poll_active_transfers()
            self._poll_staged()
            if not (self._transfers or self._staged):
                break
            if not warned and time.monotonic() - start > 5.0:
                logger.warning(
                    "ObjectStoreSecondaryTierManager.drain_jobs: still "
                    "draining after 5s (%d transfers in flight); a stuck "
                    "transfer will block the engine.",
                    len(self._transfers) + len(self._staged),
                )
                warned = True
            time.sleep(0.001)

    def shutdown(self) -> None:
        super().shutdown()
        if self._copy_pool is not None:
            self._copy_pool.shutdown(wait=True)
            self._copy_pool = None
        self._staged.clear()
        if not self.is_ready():
            return
        self._lookup_manager.shutdown()
        for job_id, entry in self._transfers.items():
            try:
                self._agent.release_xfer_handle(entry.xfer_handle)
            except Exception as exc:
                logger.warning("release_xfer_handle failed for job %d: %s", job_id, exc)
            try:
                self._agent.release_dlist_handle(entry.obj_handle)
            except Exception as exc:
                logger.warning(
                    "release_dlist_handle failed for job %d: %s", job_id, exc
                )
            try:
                self._agent.deregister_memory(entry.files_desc)
            except Exception as exc:
                logger.warning("deregister_memory failed for job %d: %s", job_id, exc)
            self._release_staging(job_id, entry.staging)
        self._transfers.clear()
        if self._dram_prepped_handle is not None:
            try:
                self._agent.release_dlist_handle(self._dram_prepped_handle)
            except Exception as exc:
                logger.warning("failed to release DRAM prepped handle: %s", exc)
            self._dram_prepped_handle = None
        if self._primary_reg is not None:
            try:
                self._agent.deregister_memory(self._primary_reg)
            except Exception as exc:
                logger.warning("failed to deregister primary buffer: %s", exc)
            self._primary_reg = None
