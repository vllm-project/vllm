# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vLLM secondary-tier adapter for KVCR."""

import ctypes
import mmap
import socket
import threading
import time
import uuid
from collections.abc import Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, cast

from kvcr import (
    DURATION_METRIC,
    KVCR,
    ROUTER_HINT_CAPABILITIES,
    STATE_METRIC,
    TRANSFER_BLOCKS_METRIC,
    TRANSFER_BYTES_METRIC,
    KVCRBindings,
    ZmqPeerControlChannel,
)
from kvcr.config import (
    G3Options,
    KeyAdapter,
    KVCRBackendConfigs,
    KVCRConfig,
    KVCRGuardConfig,
    LocalDramOptions,
    RemoteFWDramOptions,
)
from kvcr.policy import (
    FIFOPolicy,
    G3FIFOPolicy,
    G3LRUPolicy,
    KVCachePolicy,
    LRUPolicy,
)
from kvcr.types import (
    BlockKey,
    CacheTier,
    InventoryEvent,
    KVCRStartupError,
    MemoryRef,
    OpHandle,
    PinRequestId,
    PinResult,
    QueryStatus,
    RegionDescriptor,
    TransferError,
)
from typing_extensions import override

from vllm.logger import init_logger
from vllm.utils.host_memory import exclude_from_core_dump
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    maybe_convert_block_hash,
)
from vllm.v1.kv_offload.base import (
    LookupResult,
    Medium,
    OffloadingCounterMetadata,
    OffloadingEvent,
    OffloadingGaugeMetadata,
    OffloadingHistogramMetadata,
    OffloadingMetricMetadata,
    OffloadKey,
    ReqContext,
    ScheduleEndContext,
    get_offload_block_hash,
)
from vllm.v1.kv_offload.config import (
    OffloadAccessMode,
    check_bool_option,
    get_bool_option,
)
from vllm.v1.kv_offload.stats import OffloadingStats
from vllm.v1.kv_offload.tiering.base import (
    JobResult,
    ParentContext,
    ParentManager,
    SecondaryTierManager,
    SecondaryTierRequestContext,
    TransferJob,
)

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import OffloadingSpec
    from vllm.v1.kv_offload.tiering.backpressure import BackpressureDetector


_REQUIRED_ROUTER_CAPABILITIES = ROUTER_HINT_CAPABILITIES

logger = init_logger(__name__)

_BUILTIN_POLICIES: dict[str, type[KVCachePolicy]] = {
    "fifo": FIFOPolicy,
    "lru": LRUPolicy,
    "g3_fifo": G3FIFOPolicy,
    "g3_lru": G3LRUPolicy,
}


def _resolve_policy(name: str | None) -> KVCachePolicy | None:
    if name is None:
        return None
    policy_type = _BUILTIN_POLICIES.get(name)
    if policy_type is None:
        if "." not in name:
            raise ValueError(
                f"Unknown KVCR policy: {name!r}. "
                f"Supported: {list(_BUILTIN_POLICIES)}; external policies "
                "must use a fully qualified module.Class path."
            )
        policy_type = resolve_obj_by_qualname(name)
        if not isinstance(policy_type, type) or not issubclass(
            policy_type, KVCachePolicy
        ):
            raise TypeError(f"{name} is not a KVCachePolicy")
    return policy_type()


def _vllm_metric_name(name: str) -> str:
    return f"vllm:{name}"


def _kvcr_metric_definitions() -> dict[str, OffloadingMetricMetadata]:
    return {
        _vllm_metric_name(DURATION_METRIC): OffloadingHistogramMetadata(
            documentation="KVCR operation and stage duration in seconds.",
            labelnames=("scope", "result"),
        ),
        _vllm_metric_name(TRANSFER_BYTES_METRIC): OffloadingCounterMetadata(
            documentation="Bytes transferred by KVCR operations.",
            labelnames=("operation",),
        ),
        _vllm_metric_name(TRANSFER_BLOCKS_METRIC): OffloadingCounterMetadata(
            documentation="KV blocks transferred by successful KVCR operations.",
            labelnames=("operation",),
        ),
        # Literal name: kvcr 0.2.0 does not export UNSERVED_BLOCKS_METRIC.
        _vllm_metric_name("kvcr_unserved_blocks"): OffloadingCounterMetadata(
            documentation="KV blocks a KVCR remote operation could not serve.",
            labelnames=("scope", "reason"),
        ),
        _vllm_metric_name(STATE_METRIC): OffloadingGaugeMetadata(
            documentation="Current KVCR metadata and operation counts.",
            labelnames=("resource",),
        ),
    }


class _ResilienceHazard(NamedTuple):
    """A framework-memory access that KVCR has not yet reported quiesced."""

    op_handle: OpHandle
    source_keys: tuple[OffloadKey, ...] | None
    destination_regions: tuple[MemoryRef, ...]


def _resilience_hazards(error: TransferError) -> list[_ResilienceHazard]:
    hazards: list[_ResilienceHazard] = []
    if error.source_owners:
        keys = tuple(
            sorted(
                OffloadKey(bytes(key))
                for key, owner in error.source_owners.items()
                if owner == "framework"
            )
        )
        if keys:
            hazards.append(_ResilienceHazard(error.op_handle, keys, ()))
    if error.destination_owner == "framework":
        hazards.append(
            _ResilienceHazard(
                error.op_handle, None, tuple(error.destination_regions or ())
            )
        )
    return hazards


class _FrameworkPinAdapter:
    """Adapt KVCR framework pin callbacks to primary-tier store jobs."""

    def __init__(self, tier: "KVCRSecondaryTierManager") -> None:
        self._tier = tier
        self._next_request_id = 0
        self._next_pin_request_id = 0
        self._lock = threading.Lock()
        self._pending_pins: dict[PinRequestId, tuple[BlockKey, ...]] = {}
        self._completed_pins: list[tuple[PinRequestId, PinResult]] = []
        self._pin_jobs: dict[str, int] = {}
        self._pin_keys: dict[str, frozenset[OffloadKey]] = {}
        self._pin_job_results: list[JobResult] = []

    def request_pin(self, keys: Collection[BlockKey]) -> PinRequestId:
        # The parent callback is valid only from serve_external_requests().
        with self._lock:
            request = PinRequestId(self._next_pin_request_id)
            self._next_pin_request_id += 1
            self._pending_pins[request] = tuple(keys)
            return request

    def process_pending(self, parent: ParentManager) -> None:
        with self._lock:
            pending = self._pending_pins
            self._pending_pins = {}
        completed = [
            (request, self._resolve_pin(parent, keys))
            for request, keys in pending.items()
        ]
        with self._lock:
            self._completed_pins.extend(completed)

    def poll_pin_results(self) -> list[tuple[PinRequestId, PinResult]]:
        with self._lock:
            completed = self._completed_pins
            self._completed_pins = []
            return completed

    def cancel_pin_request(self, request: PinRequestId) -> None:
        with self._lock:
            self._pending_pins.pop(request, None)

    def _resolve_pin(
        self, parent: ParentManager, keys: Collection[BlockKey]
    ) -> tuple[str, dict[BlockKey, list[MemoryRef] | None]] | None:
        offload_keys = tuple(OffloadKey(bytes(key)) for key in keys)
        request_id = f"kvcr-source:{self._next_request_id}"
        self._next_request_id += 1
        req_context = ReqContext(req_id=request_id)
        started = False
        job: TransferJob | None = None
        pin_handle: str | None = None
        try:
            parent.on_new_request(req_context)
            started = True
            # KVCR can only use a chunk that is already readable, so it never
            # promotes; the claim reports secondary-only keys as missing.
            claim = parent.claim_hits(offload_keys, req_context, promote=False)
            job = claim.job
            if job is None:
                return None

            job_keys = tuple(job.keys)
            job_key_set = set(job_keys)
            if len(job_keys) != len(job.chunk_ids) or not job_key_set.issubset(
                offload_keys
            ):
                return None

            descriptors: dict[BlockKey, list[MemoryRef] | None] = dict.fromkeys(
                cast(tuple[BlockKey, ...], offload_keys)
            )
            make_descriptor = self._tier._make_descriptor
            for key, chunk_id in zip(job_keys, job.chunk_ids.tolist()):
                descriptors[BlockKey(key)] = [make_descriptor(chunk_id)]
            pin_handle = f"kvcr-job-{job.job_id}"
            with self._lock:
                self._pin_jobs[pin_handle] = job.job_id
                self._pin_keys[pin_handle] = frozenset(job_keys)
            # A pin request is the demand; the read itself happens remotely.
            parent.on_demand(job_keys, time.monotonic())
            return pin_handle, descriptors
        except Exception:
            logger.warning("KVCR source acquisition failed", exc_info=True)
            return None
        finally:
            if started:
                try:
                    parent.on_request_finished(req_context)
                except Exception:
                    logger.warning("KVCR source request cleanup failed", exc_info=True)
            if job is not None and pin_handle is None:
                with self._lock:
                    self._pin_job_results.append(
                        JobResult(job_id=job.job_id, success=False)
                    )

    def release_pin(self, pin_handle: str) -> bool:
        with self._lock:
            job_id = self._pin_jobs.pop(pin_handle, None)
            keys = self._pin_keys.pop(pin_handle, None)
        if job_id is None:
            return True
        deferred_release = self._tier._defer_key_hazards(keys) if keys else None
        with self._lock:
            self._pin_job_results.append(
                JobResult(
                    job_id=job_id,
                    success=deferred_release is None,
                    deferred_release=deferred_release,
                )
            )
        return True

    def has_active_pins(self) -> bool:
        with self._lock:
            return bool(self._pin_jobs)

    def take_pin_job_results(self) -> list[JobResult]:
        with self._lock:
            results = self._pin_job_results
            self._pin_job_results = []
            return results


class _VllmKeyAdapter:
    """Convert between KVCR keys and vLLM key representations."""

    def encode_to_framework(self, key: BlockKey) -> object:
        raise NotImplementedError("Not used")

    def decode_from_framework(self, framework_key: object) -> BlockKey:
        if not isinstance(framework_key, bytes):
            raise TypeError("vLLM offload keys must be bytes")
        return BlockKey(framework_key)

    def encode_to_router(self, key: BlockKey) -> int | bytes:
        block_hash = BlockHash(get_offload_block_hash(OffloadKey(key)))
        return maybe_convert_block_hash(block_hash)

    def decode_from_router(self, router_key: int | bytes) -> BlockKey:
        raise NotImplementedError("Not used")


class _JobState(NamedTuple):
    job: TransferJob
    remaining_blocks: int
    # Whether every block completed so far succeeded.
    success: bool
    # Keys loaded so far; None for a store.
    successful_keys: set[OffloadKey] | None
    # The request's key positions, held here because a job can outlive its request.
    request_positions: dict[OffloadKey, int]


# Held for the process lifetime after a startup failure that could not stop
# native work: an export blocks close() and keeps the mapping alive against GC,
# so nothing can unmap memory NIXL may still be writing into.
_RETAINED_NATIVE_BUFFERS: list[object] = []


class KVCRSecondaryTierManager(SecondaryTierManager):
    """Secondary tier wrapper around the KVCR KV P2P API."""

    # Serves framework pin requests from serve_external_requests(), but only
    # once per step for now: opting in would also poll the KVCR library from
    # the tiering manager's polling thread, which it is not yet verified to
    # tolerate.
    tolerates_off_thread_polling: ClassVar[bool] = False

    @classmethod
    @override
    def build_metric_definitions(
        cls, extra_config: dict[str, Any]
    ) -> dict[str, OffloadingMetricMetadata]:
        if not get_bool_option(extra_config, "enable_telemetry", False):
            return {}
        return _kvcr_metric_definitions()

    def __init__(
        self,
        offloading_spec: "OffloadingSpec",
        parent_ctx: "ParentContext",
        tier_type: str,
        router_capabilities: Iterable[str] | None = None,
        control_host: str = "0.0.0.0",
        control_ports: list[int] | None = None,
        control_advertise_host: str | None = None,
        eager_ctrl_connect: bool = True,
        opportunistic_query: bool = True,
        enable_telemetry: bool = False,
        operation_timeout_ms: int = 1000,
        abandon_timeout_ms: int = 5000,
        metadata_retry_interval_ms: int = 100,
        secondary_g2_slots: int = 0,
        kvcr_service_socket_path: str | None = None,
        compatibility_digest: str | None = None,
        policy: str | None = None,
        g3: dict[str, Any] | None = None,
        local_dram_backend: str = "UCX",
        remote_fw_dram_backend: str = "UCX",
        backpressure_detector: "BackpressureDetector | None" = None,
        access_mode: OffloadAccessMode | str = OffloadAccessMode.READWRITE,
    ) -> None:
        super().__init__(
            offloading_spec,
            parent_ctx,
            tier_type,
            backpressure_detector,
            access_mode=access_mode,
        )
        primary_kv_view = parent_ctx.kv_view
        selected_policy = _resolve_policy(policy)
        check_bool_option("enable_telemetry", enable_telemetry)
        if (kvcr_service_socket_path is None) != (compatibility_digest is None):
            raise ValueError(
                "kvcr_service_socket_path and compatibility_digest must be "
                "configured together"
            )
        missing = _REQUIRED_ROUTER_CAPABILITIES - set(router_capabilities or ())
        if missing:
            raise ValueError(
                f"KVCR secondary tier requires router capabilities: {sorted(missing)}"
            )
        events_enabled = offloading_spec.kv_events_config.enable_kv_cache_events
        self_describing_events = (
            offloading_spec.kv_events_config.self_describing_kv_events
        )
        if (
            events_enabled
            and (
                secondary_g2_slots > 0
                or kvcr_service_socket_path is not None
                or g3 is not None
            )
            and not self_describing_events
        ):
            raise ValueError(
                "KVCR local G2/G3 inventory requires self_describing_kv_events"
            )
        self._key_adapter: KeyAdapter = _VllmKeyAdapter()
        advertise_host = control_advertise_host or socket.gethostname()
        dp_local_rank = offloading_spec.config.parallel.data_parallel_rank_local
        if dp_local_rank is None:
            if control_ports is None or len(control_ports) != 1:
                raise ValueError(
                    "control_ports must contain exactly one port when "
                    "data_parallel_rank_local is unset"
                )
            dp_local_rank = 0
        if control_ports is None or not 0 <= dp_local_rank < len(control_ports):
            raise ValueError(
                "control_ports must contain a port for "
                f"local data-parallel rank {dp_local_rank}"
            )
        if any(not 1 <= port <= 65535 for port in control_ports):
            raise ValueError("control_ports must be between 1 and 65535")
        control = ZmqPeerControlChannel(
            control_host,
            control_ports[dp_local_rank],
            advertise_host,
        )
        # Give colocated workers distinct transport listen ports.
        with socket.socket() as _s:
            _s.bind(("", 0))
            _nixl_listen_port = _s.getsockname()[1]
        if secondary_g2_slots < 0:
            raise ValueError("secondary_g2_slots must be non-negative")
        if (
            secondary_g2_slots or kvcr_service_socket_path is not None
        ) and not events_enabled:
            logger.warning(
                "KVCR local DRAM is enabled, but KV cache events are disabled; "
                "local DRAM inventory will not be published"
            )
        local_mapping: mmap.mmap | None = None
        local_dram: LocalDramOptions | None = None
        if secondary_g2_slots:
            if kvcr_service_socket_path is not None:
                logger.warning(
                    "secondary_g2_slots is ignored when "
                    "kvcr_service_socket_path is configured"
                )
            else:
                local_mapping = mmap.mmap(
                    -1, secondary_g2_slots * self.block_size_bytes
                )
                exclude_from_core_dump(local_mapping)
                local_dram = LocalDramOptions(
                    pools=[
                        (
                            "",
                            ctypes.addressof(ctypes.c_char.from_buffer(local_mapping)),
                            len(local_mapping),
                        )
                    ],
                    backend=local_dram_backend,
                )
        guard_config = (
            KVCRGuardConfig(
                kvcr_service_socket_path=kvcr_service_socket_path,
                guard_index=dp_local_rank,
                compatibility_digest=compatibility_digest,
            )
            if kvcr_service_socket_path is not None and compatibility_digest is not None
            else None
        )
        g3_config = None
        if g3 is not None:
            g3_values = dict(g3)
            g3_values["paths"] = tuple(Path(path) for path in g3_values["paths"])
            g3_config = G3Options(**g3_values)
        nixl_agent_name = f"KVCR-{uuid.uuid4()}"
        self._framework_pin_adapter = _FrameworkPinAdapter(self)
        self._inventory_events: list[OffloadingEvent] = []
        self._resilience_lock = threading.RLock()
        self._resilience_hazards: set[_ResilienceHazard] = set()
        self._resilience_op_hazards: dict[OpHandle, set[_ResilienceHazard]] = {}
        self._resilience_region_hazards: dict[MemoryRef, set[_ResilienceHazard]] = {}
        self._resilience_key_hazards: dict[OffloadKey, set[_ResilienceHazard]] = {}
        self._resilience_waiters: list[
            tuple[threading.Event, set[_ResilienceHazard]]
        ] = []

        try:
            self._kvcr = KVCR(
                KVCRConfig(
                    pool_layouts=[("", self.block_size_bytes)],
                    enable_telemetry=enable_telemetry,
                    operation_timeout_ms=operation_timeout_ms,
                    abandon_timeout_ms=abandon_timeout_ms,
                    nixl_agent_name=nixl_agent_name,
                    nixl_listen_port=_nixl_listen_port,
                ),
                KVCRBindings(
                    request_pin=self._framework_pin_adapter.request_pin,
                    poll_pin_results=self._framework_pin_adapter.poll_pin_results,
                    release_pin=self._framework_pin_adapter.release_pin,
                    cancel_pin_request=(self._framework_pin_adapter.cancel_pin_request),
                    framework_control=control,
                    key_adapter=self._key_adapter,
                    inventory_sink=(self._record_inventory if events_enabled else None),
                    stats_factory=(OffloadingStats if enable_telemetry else None),
                    policy=selected_policy,
                    on_resilience_event=self._on_resilience_event,
                ),
                KVCRBackendConfigs(
                    framework_regions=[
                        RegionDescriptor(
                            addr=ctypes.addressof(
                                ctypes.c_char.from_buffer(primary_kv_view)
                            ),
                            size=self.block_size_bytes,
                            count=len(primary_kv_view),
                        )
                    ],
                    local_dram=local_dram,
                    g3=g3_config,
                    remote_fw_dram=RemoteFWDramOptions(
                        eager_ctrl_connect=eager_ctrl_connect,
                        opportunistic_query=opportunistic_query,
                        metadata_retry_interval_ms=metadata_retry_interval_ms,
                        backend=remote_fw_dram_backend,
                    ),
                ),
                guard_config,
            )
        except BaseException as exc:
            if not isinstance(exc, Exception) or isinstance(exc, KVCRStartupError):
                # Native work may still touch these.
                _RETAINED_NATIVE_BUFFERS.append(
                    ctypes.c_char.from_buffer(primary_kv_view)
                )
                if local_mapping is not None:
                    _RETAINED_NATIVE_BUFFERS.append(
                        ctypes.c_char.from_buffer(local_mapping)
                    )
                raise
            control.close()
            if local_mapping is not None:
                local_mapping.close()
            raise
        self._nixl_agent_name = self._kvcr.config.nixl_agent_name
        self._local_dram_mmap = local_mapping
        self._native_buffers_retained = False
        self._finished_jobs: list[JobResult] = []
        self._jobs_by_op: dict[OpHandle, _JobState] = {}
        # End-token positions of each active request's keys, by req_id.
        self._request_positions: dict[str, dict[OffloadKey, int]] = {}
        self._failed_load_req_ids: set[str] = set()

    @override
    def lookup(
        self,
        keys: Sequence[OffloadKey],
        req_context: ReqContext,
    ) -> Sequence[LookupResult]:
        if req_context.req_id in self._failed_load_req_ids:
            return [LookupResult.MISS] * len(keys)
        if not keys:
            return []
        block_keys = tuple(self._key_adapter.decode_from_framework(key) for key in keys)
        results: list[LookupResult] = []
        for status, _ in self._kvcr.query(block_keys, req_context.req_id):
            if status is QueryStatus.FETCHING:
                results.append(LookupResult.RETRY)
            elif status in (QueryStatus.HIT, QueryStatus.FETCHABLE):
                results.append(LookupResult.HIT)
            else:
                results.append(LookupResult.MISS)
        return results

    @override
    def submit_load(self, job_metadata: TransferJob) -> None:
        if not job_metadata.materialize():
            # Materialization / Allocation failed.
            self._finished_jobs.append(
                JobResult(job_id=job_metadata.job_id, success=True)
            )
            return
        blocks = {
            self._key_adapter.decode_from_framework(key): [
                self._make_descriptor(chunk_id)
            ]
            for key, chunk_id in zip(
                job_metadata.keys, job_metadata.chunk_ids.tolist(), strict=True
            )
        }
        if not blocks:
            self._finished_jobs.append(
                JobResult(job_id=job_metadata.job_id, success=True)
            )
            return

        try:
            op_handle = self._kvcr.deliver(
                blocks, request_id=job_metadata.req_context.req_id
            )
        except Exception:
            logger.warning(
                "KVCR deliver submission failed for job %d (request %s)",
                job_metadata.job_id,
                job_metadata.req_context.req_id,
                exc_info=True,
            )
            self._failed_load_req_ids.add(job_metadata.req_context.req_id)
            self._finished_jobs.append(
                JobResult(job_id=job_metadata.job_id, success=False)
            )
            return
        self._jobs_by_op[op_handle] = _JobState(
            job_metadata,
            len(blocks),
            success=True,
            successful_keys=set(),
            request_positions=self._positions_of(job_metadata.req_context),
        )

    @override
    def submit_store(self, job_metadata: TransferJob) -> None:
        blocks = {
            self._key_adapter.decode_from_framework(key): [
                self._make_descriptor(chunk_id)
            ]
            for key, chunk_id in zip(
                job_metadata.keys, job_metadata.chunk_ids.tolist(), strict=True
            )
        }
        if not blocks:
            self._finished_jobs.append(
                JobResult(job_id=job_metadata.job_id, success=True)
            )
            return
        try:
            op_handle = self._kvcr.deposit(blocks)
        except Exception:
            logger.warning(
                "KVCR deposit submission failed for job %d",
                job_metadata.job_id,
                exc_info=True,
            )
            self._finished_jobs.append(
                JobResult(job_id=job_metadata.job_id, success=False)
            )
            return
        self._jobs_by_op[op_handle] = _JobState(
            job_metadata,
            len(blocks),
            success=True,
            successful_keys=None,
            request_positions=self._positions_of(job_metadata.req_context),
        )

    @override
    def get_finished_jobs(self) -> Iterable[JobResult]:
        results = self._finished_jobs
        self._finished_jobs = []
        results.extend(self._poll_finished_jobs())
        return results

    @override
    def get_stats(self) -> OffloadingStats | None:
        stats = cast(OffloadingStats | None, self._kvcr.get_stats())
        if stats is not None:
            # Add the framework namespace only at the vLLM boundary.
            for metrics in stats.metric_sections():
                for name in tuple(metrics):
                    metrics[_vllm_metric_name(name)] = metrics.pop(name)
        return stats

    @override
    def serve_external_requests(self, parent: ParentManager) -> None:
        self._framework_pin_adapter.process_pending(parent)

    def _on_resilience_event(self, error: Exception) -> None:
        if not isinstance(error, TransferError):
            logger.warning("KVCR resilience event: %s", error)
            return
        hazards = _resilience_hazards(error)
        if not hazards:
            return
        with self._resilience_lock:
            if error.state == "uncertain":
                for hazard in hazards:
                    self._add_hazard(hazard)
            elif error.state == "quiesced":
                for hazard in hazards:
                    self._release_hazard(hazard)
            else:
                logger.warning(
                    "KVCR resilience event has unknown state %r", error.state
                )

    def _add_hazard(self, hazard: _ResilienceHazard) -> None:
        if hazard in self._resilience_hazards:
            return
        self._resilience_hazards.add(hazard)
        if hazard.source_keys is not None:
            for key in hazard.source_keys:
                self._resilience_key_hazards.setdefault(key, set()).add(hazard)
        else:
            self._resilience_op_hazards.setdefault(hazard.op_handle, set()).add(hazard)
            for region in hazard.destination_regions:
                self._resilience_region_hazards.setdefault(region, set()).add(hazard)

    def _release_hazard(self, hazard: _ResilienceHazard) -> None:
        if hazard not in self._resilience_hazards:
            return
        self._resilience_hazards.remove(hazard)
        if hazard.source_keys is not None:
            for key in hazard.source_keys:
                pending = self._resilience_key_hazards[key]
                pending.remove(hazard)
                if not pending:
                    del self._resilience_key_hazards[key]
        else:
            pending = self._resilience_op_hazards[hazard.op_handle]
            pending.remove(hazard)
            if not pending:
                del self._resilience_op_hazards[hazard.op_handle]
            for region in hazard.destination_regions:
                region_pending = self._resilience_region_hazards[region]
                region_pending.remove(hazard)
                if not region_pending:
                    del self._resilience_region_hazards[region]
        waiters: list[tuple[threading.Event, set[_ResilienceHazard]]] = []
        for event, hazards in self._resilience_waiters:
            hazards.discard(hazard)
            if hazards:
                waiters.append((event, hazards))
            else:
                event.set()
        self._resilience_waiters = waiters

    def _deferred_hazard_event(
        self, hazards: Iterable[_ResilienceHazard]
    ) -> threading.Event | None:
        pending = set(hazards)
        if not pending:
            return None
        event = threading.Event()
        self._resilience_waiters.append((event, pending))
        return event

    def _defer_promotion_hazards(
        self, op_handle: OpHandle, job: TransferJob
    ) -> threading.Event | None:
        with self._resilience_lock:
            hazards = set(self._resilience_op_hazards.get(op_handle, ()))
            for chunk_id in job.chunk_ids.tolist():
                hazards.update(
                    self._resilience_region_hazards.get(
                        self._make_descriptor(chunk_id), ()
                    )
                )
            return self._deferred_hazard_event(hazards)

    def _defer_key_hazards(
        self, keys: Collection[OffloadKey]
    ) -> threading.Event | None:
        with self._resilience_lock:
            hazards: set[_ResilienceHazard] = set()
            for key in keys:
                hazards.update(self._resilience_key_hazards.get(key, ()))
            return self._deferred_hazard_event(hazards)

    def _poll_finished_jobs(self) -> list[JobResult]:
        results: list[JobResult] = []
        completed_prefixes: list[tuple[dict[OffloadKey, int], int]] = []
        for op_handle, entries in self._kvcr.poll_completed():
            job_state = self._jobs_by_op.get(op_handle)
            if job_state is None:
                continue
            job, remaining, success, successful_keys, positions = job_state
            remaining -= len(entries)
            success = success and all(entry.success for entry in entries.values())
            if successful_keys is not None and (remaining > 0 or not success):
                successful_keys.update(
                    OffloadKey(bytes(key))
                    for key, entry in entries.items()
                    if entry.success
                )
            if remaining > 0:
                self._jobs_by_op[op_handle] = job_state._replace(
                    remaining_blocks=remaining, success=success
                )
                continue
            self._jobs_by_op.pop(op_handle, None)
            end_token = max(
                (
                    pos
                    for key in job.keys
                    if (pos := job.positions.get(key)) is not None
                ),
                default=-1,
            )
            # Preserve ordering across requests, which may share prefix keys.
            if completed_prefixes and completed_prefixes[-1][0] is positions:
                end_token = max(end_token, completed_prefixes.pop()[1])
            completed_prefixes.append((positions, end_token))
            deferred_release = None
            # KVCR delivers resilience callbacks before returning the
            # completions from the same poll.
            if job.is_promotion:
                deferred_release = self._defer_promotion_hazards(op_handle, job)
            else:
                deferred_release = self._defer_key_hazards(job.keys)
            if deferred_release is not None:
                success = False
                successful_keys = None
            results.append(
                JobResult(
                    job_id=job.job_id,
                    success=success,
                    successful_keys=successful_keys if not success else None,
                    deferred_release=deferred_release,
                )
            )
        for positions, end_token in completed_prefixes:
            # Include earlier keys, even when only the tail transferred.
            self._align_prefix(positions, end_token)
        results.extend(self._framework_pin_adapter.take_pin_job_results())
        return results

    @override
    def has_pending_work(self) -> bool:
        # Keep scheduler polling: control messages may arrive without a load job.
        return True

    @override
    def take_events(self) -> Iterable[OffloadingEvent]:
        events = self._inventory_events
        self._inventory_events = []
        return events

    @override
    def on_new_request(self, req_context: ReqContext) -> SecondaryTierRequestContext:
        if (hint := req_context.kv_hints) is not None:
            self._kvcr.submit_hint(
                request_id=req_context.req_id,
                hints=hint,
            )
        return SecondaryTierRequestContext()

    def _positions_of(self, req_context: ReqContext) -> dict[OffloadKey, int]:
        return self._request_positions.setdefault(req_context.req_id, {})

    @override
    def on_request_keys(
        self,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
        req_context: ReqContext,
    ) -> None:
        self._positions_of(req_context).update(zip(keys, positions, strict=True))

    def _align_prefix(
        self,
        positions: Mapping[OffloadKey, int],
        end_token: int | None,
        use_current_time: bool = False,
    ) -> None:
        """Align the keys that end at or before `end_token`, or all of them if it
        is None, in token order."""
        keys = sorted(
            (
                key
                for key, position in positions.items()
                if end_token is None or position <= end_token
            ),
            key=positions.__getitem__,
        )
        if not keys:
            return
        self._kvcr.align_sequence(
            [self._key_adapter.decode_from_framework(key) for key in keys],
            use_current_time=use_current_time,
        )

    @override
    def on_request_finished(self, req_context: ReqContext) -> None:
        self._failed_load_req_ids.discard(req_context.req_id)
        # The scheduler finalizes request recency instead of issuing touches.
        computed_tokens = req_context.num_computed_tokens
        in_flight = req_context.num_in_flight_tokens
        prompt_tokens = req_context.num_prompt_tokens
        num_tokens = req_context.num_tokens
        processed_tokens = None
        if (
            computed_tokens is not None
            and in_flight is not None
            and prompt_tokens is not None
            and num_tokens is not None
        ):
            # Exclude in-flight work and the uncommitted final sampled token.
            processed_tokens = min(
                max(0, computed_tokens - in_flight),
                max(prompt_tokens, num_tokens - 1),
            )
        self._align_prefix(
            self._request_positions.pop(req_context.req_id, {}),
            processed_tokens,
            use_current_time=True,
        )
        self._kvcr.discard_hint(req_context.req_id)

    @override
    def on_schedule_end(self, context: ScheduleEndContext) -> None:
        self._failed_load_req_ids.difference_update(context.preempted_req_ids)

    @override
    def drain_jobs(self) -> None:
        while self._jobs_by_op or self._framework_pin_adapter.has_active_pins():
            drained = self._poll_finished_jobs()
            if drained:
                self._finished_jobs.extend(drained)
            else:
                time.sleep(0.001)
        self._failed_load_req_ids.clear()

    @override
    def shutdown(self) -> None:
        drain_error: BaseException | None = None
        try:
            self.drain_jobs()
        except BaseException as exc:
            drain_error = exc

        close_error: BaseException | None = None
        try:
            self._kvcr.close()
        except BaseException as exc:
            close_error = exc
            self._retain_registered_buffers()
        else:
            if self._local_dram_mmap is not None and not self._native_buffers_retained:
                self._local_dram_mmap.close()
                self._local_dram_mmap = None

        if close_error is not None:
            if drain_error is not None and close_error is not drain_error:
                logger.error(
                    "KVCR shutdown failed during drain (%s) and close (%s); "
                    "retaining registered buffers",
                    drain_error,
                    close_error,
                )
            else:
                logger.error(
                    "KVCR close failed during shutdown; retaining registered "
                    "buffers: %s",
                    close_error,
                )

        if drain_error is not None:
            raise drain_error
        if close_error is not None:
            raise close_error

    def _retain_registered_buffers(self) -> None:
        if self._native_buffers_retained:
            return
        self._native_buffers_retained = True
        _RETAINED_NATIVE_BUFFERS.append(
            ctypes.c_char.from_buffer(self._primary_kv_view)
        )
        if self._local_dram_mmap is not None:
            _RETAINED_NATIVE_BUFFERS.append(
                ctypes.c_char.from_buffer(self._local_dram_mmap)
            )

    def _record_inventory(self, event: InventoryEvent) -> None:
        if event.tier is CacheTier.LOCAL_G2:
            medium = Medium.CPU
        elif event.tier is CacheTier.G3:
            medium = Medium.STORAGE
        else:
            raise ValueError(f"unsupported KVCR inventory tier: {event.tier}")
        self._inventory_events.append(
            OffloadingEvent(
                keys=[OffloadKey(bytes(key)) for key in event.keys],
                medium=medium,
                removed=event.removed,
                ownership="kvcr",
                removal_expected=True,
            )
        )

    def _make_descriptor(self, chunk_id: int) -> MemoryRef:
        return MemoryRef(
            end_point_name=self._nixl_agent_name,
            element_index=chunk_id,
        )
