# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RD2H: remote device-to-host KV transfer for MooncakeConnector.

Stage 1 pulls missing full blocks from a prefiller GPU straight into the host
DRAM pool managed by `vllm.v1.kv_offload` (`CPUOffloadingSpec`). Stage 2 loads
those blocks asynchronously from host DRAM into decode GPU blocks via H2D DMA.
Completed blocks stay warm in host DRAM for prefix reuse and preemption reloads
with zero extra GPU-to-host copy.
"""

import math
import secrets
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.utils import (
    byte_view,
    serialize_layer_meta_tensors,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer.backend import (
    MemoryRegion,
    TransferBackend,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    build_offloading_config,
    get_offloading_group_ids,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    build_canonical_kv_caches,
)
from vllm.logger import init_logger
from vllm.utils.math_utils import round_down
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SinkFullAttentionManager,
)
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheViews
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    CompletedTransfer,
    GPULoadStoreSpec,
    LoadStoreSpec,
    LookupResult,
    OffloadKey,
    ReqContext,
    ScheduleEndContext,
    StepEndContext,
    StoreTrigger,
    make_offload_key,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.manager import CPUOffloadingManager
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.cpu.worker import CPUOffloadingWorker
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

if TYPE_CHECKING:
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.protocol import (
        TransferRegion,
    )
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request

logger = init_logger(__name__)

_FULL_RETENTION_MANAGERS = (FullAttentionManager, SinkFullAttentionManager)


@dataclass(frozen=True, slots=True)
class DestinationLayout:
    """Registered KV destination layout (GPU or Host) sent on Mooncake pulls."""

    layout_id: int
    regions: "list[TransferRegion]"
    rd2h_block_sizes: list[int] = field(default_factory=list)


def build_rd2h_spec(
    vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
) -> CPUOffloadingSpec | None:
    """Validate RD2H config and build its host pool spec, or None when off."""
    kv_transfer_config = vllm_config.kv_transfer_config
    if kv_transfer_config is None or kv_transfer_config.kv_role not in (
        "kv_consumer",
        "kv_both",
    ):
        return None
    extra_config = kv_transfer_config.kv_connector_extra_config
    raw = extra_config.get("rd2h")
    if raw is None or raw is False:
        return None
    if not isinstance(raw, dict):
        raise ValueError(
            "Mooncake RD2H expects 'rd2h' in kv_connector_extra_config to be a "
            "dict with at least 'cpu_bytes_to_use'."
        )

    cpu_bytes = raw.get("cpu_bytes_to_use")
    if cpu_bytes is None or isinstance(cpu_bytes, bool) or int(cpu_bytes) <= 0:
        raise ValueError(
            "Mooncake RD2H requires a positive 'cpu_bytes_to_use' in 'rd2h'."
        )
    bpc = raw.get("blocks_per_chunk", extra_config.get("blocks_per_chunk", 1))
    if int(bpc) != 1:
        raise ValueError(f"Mooncake RD2H supports blocks_per_chunk=1 only, got {bpc}.")

    parallel = vllm_config.parallel_config
    if (
        parallel.decode_context_parallel_size > 1
        or parallel.prefill_context_parallel_size > 1
    ):
        raise ValueError(
            "Mooncake RD2H does not support decode or prefill context parallelism "
            f"(dcp={parallel.decode_context_parallel_size}, "
            f"pcp={parallel.prefill_context_parallel_size})."
        )
    if extra_config.get("transfer_mode") == "layerwise":
        raise ValueError("Mooncake RD2H does not support transfer_mode='layerwise'.")
    if extra_config.get("canonical_layout") is True:
        raise ValueError("Mooncake RD2H does not support canonical_layout=True.")
    if kv_cache_config.hisparse_host_num_blocks is not None:
        raise ValueError("Mooncake RD2H does not support HiSparse host pools.")
    # Stage-1 pulls fail while requests are still in WAITING (before
    # WAITING_FOR_REMOTE_KVS), so without scheduler changes they can only
    # recover by local recompute.
    if kv_transfer_config.kv_load_failure_policy != "recompute":
        raise ValueError(
            "Mooncake RD2H requires kv_load_failure_policy='recompute'; a failed "
            "stage-1 RD2H pull cannot fail a request without scheduler changes."
        )
    if tuple(get_offloading_group_ids(kv_cache_config)) != tuple(
        kv_cache_config.transfer_group_ids
    ):
        raise ValueError(
            "Mooncake RD2H requires every KV transfer group to be prefix "
            f"cacheable; found transfer groups {kv_cache_config.transfer_group_ids}."
        )
    if not all(
        g.manager_cls in _FULL_RETENTION_MANAGERS
        for g in kv_cache_config.transfer_groups
    ):
        raise ValueError(
            "Mooncake RD2H requires full-retention transfer groups that do not "
            "skip or window blocks."
        )

    base = build_offloading_config(vllm_config, kv_cache_config)
    if base.cache.blocks_per_chunk != 1:
        raise ValueError(
            "Mooncake RD2H requires blocks_per_chunk=1; remove 'block_size' "
            "from kv_connector_extra_config."
        )
    spec = CPUOffloadingSpec(
        replace(
            base,
            # Namespace /dev/shm regions so RD2H never aliases an OffloadingConnector
            # sharing the same engine_id under MultiConnector.
            engine_id=f"{base.engine_id}_rd2h",
            enable_kv_cache_events=False,
            canonical_layout=False,
            extra_config={
                **base.extra_config,
                "spec_name": "CPUOffloadingSpec",
                "cpu_bytes_to_use": int(cpu_bytes),
                "eviction_policy": str(raw.get("eviction_policy", "lru")),
                "store_threshold": 0,
                "blocks_per_chunk": 1,
                "async_init": False,
            },
        )
    )
    if spec.num_chunks <= 0:
        raise ValueError(
            f"Mooncake RD2H cpu_bytes_to_use={int(cpu_bytes)} is too small to "
            f"allocate a single host chunk ({spec.kv_bytes_per_chunk} B)."
        )
    return spec


@dataclass(slots=True)
class RD2HLoadJob:
    """One stage-2 async load: host pool -> this instance's GPU cache."""

    job_id: int
    req_id: str
    src_spec: LoadStoreSpec
    dst_spec: GPULoadStoreSpec


@dataclass(slots=True)
class MooncakeRD2HMetadata:
    """Scheduler -> worker RD2H work for one engine step."""

    pulls: dict[str, dict[str, Any]] = field(default_factory=dict)
    h2d_jobs: dict[int, RD2HLoadJob] = field(default_factory=dict)
    failed_load_reqs: set[str] = field(default_factory=set)

    def is_empty(self) -> bool:
        return not (self.pulls or self.h2d_jobs or self.failed_load_reqs)


@dataclass(slots=True)
class MooncakeRD2HWorkerMetadata(KVConnectorWorkerMetadata):
    """Worker -> scheduler RD2H (stage-1 & stage-2) job completions."""

    completed_jobs: list[tuple[int, bool]] = field(default_factory=list)

    def is_empty(self) -> bool:
        return not self.completed_jobs

    def aggregate(
        self, other: KVConnectorWorkerMetadata
    ) -> "MooncakeRD2HWorkerMetadata":
        assert isinstance(other, MooncakeRD2HWorkerMetadata)
        return MooncakeRD2HWorkerMetadata(self.completed_jobs + other.completed_jobs)


class _GroupInfo(NamedTuple):
    group_id: int
    tokens_per_block: int
    hashes_per_block: int


@dataclass(slots=True)
class _Job:
    job_id: int
    req_id: str
    is_rd2h: bool
    keys: tuple[OffloadKey, ...]
    positions: tuple[int, ...]
    warm_pins: tuple[OffloadKey, ...]
    req_context: ReqContext
    pending_workers: int
    all_ok: bool = True


@dataclass(slots=True)
class _ReqState:
    req: "Request"
    req_context: ReqContext
    positions: dict[OffloadKey, int]
    active_job: _Job | None = None
    held_pins: tuple[OffloadKey, ...] = ()
    planned_keys: tuple[OffloadKey, ...] = ()
    planned_counts: tuple[int, ...] = ()
    planned_hit_tokens: int = 0
    planned_start_tokens: int = 0
    load_failed: bool = False
    finished: bool = False

    def clear_plan(self) -> None:
        self.planned_keys = ()
        self.planned_counts = ()
        self.planned_hit_tokens = 0


class MooncakeRD2HScheduler:
    """Scheduler-side RD2H state machine: pull to host, then load to GPU."""

    def __init__(
        self,
        spec: CPUOffloadingSpec,
        vllm_config: VllmConfig,
        *,
        get_remote_prefill_token_count: Callable[["Request"], int],
        release_remote_kv: Callable[["Request"], None],
        drop_kv_lease: Callable[[str], None],
        make_pull: Callable[["Request", int, list[list[int]], list[list[int]]], Any],
    ):
        self.spec = spec
        manager = spec.get_manager(None)
        assert isinstance(manager, CPUOffloadingManager)
        self.manager = manager
        self.world_size = vllm_config.parallel_config.world_size
        self._get_remote_prefill_token_count = get_remote_prefill_token_count
        self._release_remote_kv = release_remote_kv
        self._drop_kv_lease = drop_kv_lease
        self._make_pull = make_pull

        self._groups = tuple(
            _GroupInfo(
                g.group_id,
                g.tokens_per_block,
                g.tokens_per_block // spec.tokens_per_hash,
            )
            for g in spec.config.groups
        )
        self._tokens_per_aligned_block = math.lcm(
            *(g.tokens_per_block for g in self._groups)
        )
        self._states: dict[str, _ReqState] = {}
        self._jobs: dict[int, _Job] = {}
        self._pending_pulls: dict[str, Any] = {}
        self._pending_h2d: dict[int, RD2HLoadJob] = {}
        self._pending_failed_loads: set[str] = set()
        self._job_counter = 0

    @staticmethod
    def _positions_for(state: _ReqState, keys: Sequence[OffloadKey]) -> tuple[int, ...]:
        return tuple(state.positions[key] for key in keys)

    def _next_job_id(self) -> int:
        job_id = self._job_counter
        self._job_counter += 1
        return job_id

    def _chunk_key(
        self, state: _ReqState, group: _GroupInfo, block_idx: int
    ) -> OffloadKey:
        hash_idx = (block_idx + 1) * group.hashes_per_block - 1
        key = make_offload_key(state.req.block_hashes[hash_idx], group.group_id)
        state.positions[key] = (block_idx + 1) * group.tokens_per_block
        return key

    def _get_or_create_state(self, request: "Request") -> _ReqState | None:
        state = self._states.get(request.request_id)
        if state is not None:
            return state
        if not (request.kv_transfer_params or {}).get("do_remote_prefill"):
            return None
        positions: dict[OffloadKey, int] = {}
        req_context = ReqContext(
            req_id=request.request_id,
            kv_transfer_params=request.kv_transfer_params,
            kv_hints=request.kv_hints,
            session_id=request.session_id,
        )
        self.manager.on_new_request(req_context)
        state = _ReqState(req=request, req_context=req_context, positions=positions)
        self._states[request.request_id] = state
        return state

    def _reset_plan(self, state: _ReqState) -> None:
        if state.held_pins:
            self.manager.complete_load(state.held_pins, state.req_context)
            state.held_pins = ()
        state.clear_plan()

    def _drop_for_d2d(self, state: _ReqState) -> None:
        """Abandon RD2H ownership cleanly so Mooncake D2D handles the request."""
        self._reset_plan(state)
        self.manager.on_request_finished(state.req_context)
        self._states.pop(state.req.request_id, None)

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int | None, bool] | None:
        """Return None to fall through to Mooncake's direct D2D pull path."""
        with self.manager.lock:
            state = self._get_or_create_state(request)
            if state is None:
                return None
            if state.active_job is not None:
                return None, False

            params = request.kv_transfer_params or {}
            do_remote_prefill = bool(params.get("do_remote_prefill"))
            skip_external = getattr(request, "skip_reading_external_kv", False)
            misaligned = num_computed_tokens % self._tokens_per_aligned_block != 0
            if (
                skip_external
                or state.load_failed
                or (misaligned and not do_remote_prefill)
            ):
                self._reset_plan(state)
                if do_remote_prefill:
                    self._release_remote_kv(request)
                return 0, False
            if misaligned and do_remote_prefill:
                self._drop_for_d2d(state)
                return None

            if do_remote_prefill:
                stage1 = self._plan_stage1(state, num_computed_tokens)
                if stage1 is not True:
                    return stage1
            return self._plan_stage2(state, num_computed_tokens, do_remote_prefill)

    def _plan_stage1(
        self, state: _ReqState, num_computed_tokens: int
    ) -> tuple[int | None, bool] | None | Literal[True]:
        """Scan [start, remote_end) without stopping at MISS; pull exact holes."""
        request = state.req
        params = request.kv_transfer_params or {}
        if not all(
            params.get(p)
            for p in ("remote_engine_id", "remote_bootstrap_addr", "transfer_id")
        ):
            self._drop_for_d2d(state)
            return None

        remote_tokens = self._get_remote_prefill_token_count(request)
        remote_full_tokens = round_down(
            min(
                min(
                    remote_tokens // g.tokens_per_block,
                    len(request.block_hashes) // g.hashes_per_block,
                )
                * g.tokens_per_block
                for g in self._groups
            ),
            self._tokens_per_aligned_block,
        )

        # Requests larger than the host pool can never fit even after shared
        # pending pulls settle; fall back to D2D before waiting on HIT_PENDING.
        total_chunks = sum(
            max(
                0,
                remote_full_tokens // g.tokens_per_block
                - num_computed_tokens // g.tokens_per_block,
            )
            for g in self._groups
        )
        if total_chunks > self.spec.num_chunks:
            self._drop_for_d2d(state)
            return None

        warm_hits: list[OffloadKey] = []
        missing_by_group: list[list[OffloadKey]] = []
        src_indices_by_group: list[list[int]] = []
        has_pending = False

        for group in self._groups:
            start = num_computed_tokens // group.tokens_per_block
            remote_end = remote_full_tokens // group.tokens_per_block
            group_missing: list[OffloadKey] = []
            group_src_indices: list[int] = []
            for idx in range(start, remote_end):
                key = self._chunk_key(state, group, idx)
                result = self.manager.lookup(key, state.req_context)
                if result is LookupResult.HIT:
                    warm_hits.append(key)
                elif result is LookupResult.HIT_PENDING:
                    has_pending = True
                else:
                    group_missing.append(key)
                    group_src_indices.append(idx)
            missing_by_group.append(group_missing)
            src_indices_by_group.append(group_src_indices)

        # Wait for another request's in-flight pull of shared chunks without
        # releasing P, so this request can still pull if the peer fails.
        if has_pending:
            return None, False

        missing = [k for group_keys in missing_by_group for k in group_keys]
        if not missing:
            return True

        # Pin warm hits BEFORE prepare_store so LRU/ARC cannot evict this
        # request's own warm chunks while allocating or pulling the holes.
        if warm_hits:
            self.manager.prepare_load(
                warm_hits, self._positions_for(state, warm_hits), state.req_context
            )
        prep = (
            self.manager.prepare_store(
                missing,
                self._positions_for(state, missing),
                state.req_context,
                trigger=StoreTrigger.ON_COMPUTE,
            )
            if len(missing) <= self.manager.get_num_available_chunks()
            else None
        )
        if (
            prep is None
            or prep.keys_to_retry
            or len(prep.keys_to_store) != len(missing)
        ):
            if prep is not None and prep.keys_to_store:
                self.manager.complete_store(
                    prep.keys_to_store,
                    self._positions_for(state, prep.keys_to_store),
                    state.req_context,
                    trigger=StoreTrigger.ON_COMPUTE,
                    success=False,
                )
            if warm_hits:
                self.manager.complete_load(warm_hits, state.req_context)
            self._drop_for_d2d(state)
            return None

        assert isinstance(prep.store_spec, CPULoadStoreSpec)
        chunk_ids = [int(cid) for cid in prep.store_spec.block_ids]
        host_block_ids: list[list[int]] = []
        offset = 0
        for group_keys in missing_by_group:
            host_block_ids.append(chunk_ids[offset : offset + len(group_keys)])
            offset += len(group_keys)

        job_id = self._next_job_id()
        job = _Job(
            job_id=job_id,
            req_id=request.request_id,
            is_rd2h=True,
            keys=tuple(missing),
            positions=self._positions_for(state, missing),
            warm_pins=tuple(warm_hits),
            req_context=state.req_context,
            pending_workers=self.world_size,
        )
        self._jobs[job_id] = job
        state.active_job = job
        params["do_remote_prefill"] = False
        self._pending_pulls[request.request_id] = self._make_pull(
            request, job_id, host_block_ids, src_indices_by_group
        )
        return None, False

    def _plan_stage2(
        self,
        state: _ReqState,
        num_computed_tokens: int,
        release_remote_after_pin: bool,
    ) -> tuple[int, bool]:
        """Plan an async host->GPU prefix load and pin the planned chunks."""
        request = state.req
        hit_keys_by_group: list[list[OffloadKey]] = []
        for group in self._groups:
            start = num_computed_tokens // group.tokens_per_block
            limit = min(
                len(request.block_hashes) // group.hashes_per_block,
                request.num_tokens // group.tokens_per_block,
            )
            group_hits: list[OffloadKey] = []
            for idx in range(start, limit):
                key = self._chunk_key(state, group, idx)
                if self.manager.lookup(key, state.req_context) is LookupResult.HIT:
                    group_hits.append(key)
                else:
                    break
            hit_keys_by_group.append(group_hits)

        hit_tokens = round_down(
            min(
                len(hits) * g.tokens_per_block
                for hits, g in zip(hit_keys_by_group, self._groups)
            ),
            self._tokens_per_aligned_block,
        )
        planned_keys: list[OffloadKey] = []
        planned_counts: list[int] = []
        for hits, group in zip(hit_keys_by_group, self._groups):
            count = hit_tokens // group.tokens_per_block
            planned_keys.extend(hits[:count])
            planned_counts.append(count)

        # Acquire new pins before releasing old ones so chunks stay continuously
        # pinned across repeated scheduling attempts (e.g. GPU congestion).
        old_pins = state.held_pins
        if planned_keys:
            self.manager.prepare_load(
                planned_keys,
                self._positions_for(state, planned_keys),
                state.req_context,
            )
            state.held_pins = tuple(planned_keys)
        else:
            state.held_pins = ()
        if old_pins:
            self.manager.complete_load(old_pins, state.req_context)

        if release_remote_after_pin:
            self._release_remote_kv(request)

        if hit_tokens == 0:
            state.clear_plan()
            return 0, False

        state.planned_keys = tuple(planned_keys)
        state.planned_counts = tuple(planned_counts)
        state.planned_hit_tokens = hit_tokens
        state.planned_start_tokens = num_computed_tokens
        return hit_tokens, True

    def update_state_after_alloc(
        self, request: "Request", blocks: Any, num_external_tokens: int
    ) -> bool:
        """Return True when RD2H exclusively owns this allocation."""
        state = self._states.get(request.request_id)
        if state is None:
            return False
        owns_exclusively = not bool(
            (request.kv_transfer_params or {}).get("do_remote_decode")
        )

        with self.manager.lock:
            if not state.planned_keys or num_external_tokens <= 0:
                self._reset_plan(state)
                return owns_exclusively

            planned_keys = list(state.planned_keys)
            planned_counts = list(state.planned_counts)
            if num_external_tokens < state.planned_hit_tokens:
                if num_external_tokens % self._tokens_per_aligned_block != 0:
                    self._fail_alloc_locked(
                        state,
                        f"trimmed num_external_tokens={num_external_tokens} is not "
                        "aligned to offload chunks",
                    )
                    return owns_exclusively
                trimmed_keys: list[OffloadKey] = []
                trimmed_counts: list[int] = []
                offset = 0
                for orig_count, group in zip(planned_counts, self._groups):
                    keep = min(
                        orig_count, num_external_tokens // group.tokens_per_block
                    )
                    trimmed_keys.extend(planned_keys[offset : offset + keep])
                    trimmed_counts.append(keep)
                    offset += orig_count
                planned_keys = trimmed_keys
                planned_counts = trimmed_counts
                if not planned_keys:
                    self._fail_alloc_locked(
                        state, "no complete chunks remain after trimming"
                    )
                    return owns_exclusively

            if any(
                self.manager.lookup(k, state.req_context) is not LookupResult.HIT
                for k in planned_keys
            ):
                self._fail_alloc_locked(state, "planned chunk is no longer resident")
                return owns_exclusively

            # Transfer holding pin to the stage-2 H2D job (atomically dropping
            # any excess pins from a partial trim).
            src_spec = self.manager.prepare_load(
                planned_keys,
                self._positions_for(state, planned_keys),
                state.req_context,
            )
            self._reset_plan(state)

        group_block_ids = blocks.get_block_ids(
            group_ids=[g.group_id for g in self._groups]
        )
        dst_block_ids: list[int] = []
        block_indices: list[int] = []
        for group_pos, group in enumerate(self._groups):
            start = state.planned_start_tokens // group.tokens_per_block
            count = planned_counts[group_pos]
            dst_block_ids.extend(group_block_ids[group_pos][start : start + count])
            block_indices.append(start)
        dst_spec = GPULoadStoreSpec(dst_block_ids, planned_counts, block_indices)

        job_id = self._next_job_id()
        job = _Job(
            job_id=job_id,
            req_id=request.request_id,
            is_rd2h=False,
            keys=tuple(planned_keys),
            positions=self._positions_for(state, planned_keys),
            warm_pins=(),
            req_context=state.req_context,
            pending_workers=self.world_size,
        )
        self._jobs[job_id] = job
        state.active_job = job
        self._pending_h2d[job_id] = RD2HLoadJob(
            job_id=job_id,
            req_id=request.request_id,
            src_spec=src_spec,
            dst_spec=dst_spec,
        )
        return owns_exclusively

    def _fail_alloc_locked(self, state: _ReqState, reason: str) -> None:
        self._reset_plan(state)
        state.load_failed = True
        logger.warning(
            "Mooncake RD2H allocation failed for request %s (%s); "
            "falling back to local recompute.",
            state.req.request_id,
            reason,
        )
        self._pending_failed_loads.add(state.req.request_id)

    def request_finished(self, request: "Request") -> bool:
        """Return True when RD2H exclusively owns teardown."""
        state = self._states.get(request.request_id)
        if state is None:
            return False
        params = request.kv_transfer_params or {}
        with self.manager.lock:
            self._reset_plan(state)
            if state.active_job is None and params.get("do_remote_prefill"):
                self._release_remote_kv(request)
            state.finished = True
            self._finalize_locked(state)
        return not bool(params.get("do_remote_decode"))

    def _finalize_locked(self, state: _ReqState) -> None:
        if not state.finished or state.active_job is not None:
            return
        self._reset_plan(state)
        self.manager.on_request_finished(state.req_context)
        self._states.pop(state.req.request_id, None)

    def update_connector_output(self, connector_output: "KVConnectorOutput") -> None:
        meta = connector_output.kv_connector_worker_meta
        if not isinstance(meta, MooncakeRD2HWorkerMetadata):
            return
        transfers: list[CompletedTransfer] = []
        settled: list[tuple[_Job, _ReqState | None]] = []
        with self.manager.lock:
            for job_id, ok in meta.completed_jobs:
                job = self._jobs.get(job_id)
                if job is None:
                    continue
                job.pending_workers -= 1
                job.all_ok &= ok
                if job.pending_workers > 0:
                    continue
                del self._jobs[job_id]
                transfers.append(
                    CompletedTransfer(
                        keys=job.keys,
                        req_context=job.req_context,
                        trigger=StoreTrigger.ON_COMPUTE if job.is_rd2h else None,
                        success=job.all_ok,
                        positions=job.positions,
                    )
                )
                settled.append((job, self._states.get(job.req_id)))
            if transfers:
                self.manager.on_step_end(StepEndContext(transfers=transfers))
            for job, state in settled:
                self._finish_settled_locked(job, state)

    def _finish_settled_locked(self, job: _Job, state: _ReqState | None) -> None:
        if state is None:
            if job.warm_pins:
                self.manager.complete_load(job.warm_pins, job.req_context)
            return
        state.active_job = None
        if job.is_rd2h:
            self._drop_kv_lease(job.req_id)
            if job.all_ok:
                if not state.finished:
                    # Only re-pin keys that survived on_step_end (a chunk
                    # invalidated while write-pending is removed on completion).
                    ready = tuple(
                        k
                        for k in job.keys
                        if self.manager.lookup(k, state.req_context) is LookupResult.HIT
                    )
                    if ready:
                        self.manager.prepare_load(
                            ready,
                            self._positions_for(state, ready),
                            state.req_context,
                        )
                    state.held_pins = job.warm_pins + ready
                elif job.warm_pins:
                    self.manager.complete_load(job.warm_pins, state.req_context)
            else:
                if job.warm_pins:
                    self.manager.complete_load(job.warm_pins, state.req_context)
                logger.warning_once(
                    "Mooncake RD2H stage-1 pull failed for request %s; "
                    "recomputing locally. Ensure prefillers support RD2H "
                    "(protocol_version=2) and use matching block_size.",
                    job.req_id,
                )
        elif not job.all_ok:
            state.load_failed = True
        self._finalize_locked(state)

    def build_metadata(self, meta: MooncakeRD2HMetadata) -> None:
        for req_id, pull in self._pending_pulls.items():
            meta.pulls.setdefault(pull.remote_engine_id, {})[req_id] = pull
        self._pending_pulls.clear()
        meta.h2d_jobs.update(self._pending_h2d)
        self._pending_h2d.clear()
        if self._pending_failed_loads:
            meta.failed_load_reqs.update(self._pending_failed_loads)
            self._pending_failed_loads.clear()
        with self.manager.lock:
            self.manager.on_schedule_end(
                ScheduleEndContext(
                    new_req_ids=(), preempted_req_ids=(), live_plan_req_ids=()
                )
            )

    def has_pending_push_work(self) -> bool:
        return bool(
            self._jobs
            or self._pending_pulls
            or self._pending_h2d
            or self._pending_failed_loads
        )

    def reset_cache(self) -> bool:
        if self.has_pending_push_work():
            return False
        with self.manager.lock:
            for state in self._states.values():
                state.held_pins = ()
                state.clear_plan()
            self.manager.reset_cache()
        return True


class MooncakeRD2HWorker:
    """Worker-side RD2H data plane: host registration, pulls, and async H2D."""

    def __init__(
        self,
        spec: CPUOffloadingSpec,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        transfer_backend: TransferBackend,
    ):
        self.spec = spec
        self._vllm_config = vllm_config
        self._kv_cache_config = kv_cache_config
        self._transfer_backend = transfer_backend
        self._offload_worker: CPUOffloadingWorker | None = None
        self._kv_caches: CanonicalKVCaches | None = None
        self._registered_host_regions: list[MemoryRegion] = []
        self._is_host_writer = True
        self.host_layout: DestinationLayout | None = None
        self.acked_layout_peers: set[str] = set()

        self._meta_lock = threading.Lock()
        self._meta = MooncakeRD2HWorkerMetadata()
        self._async_h2d_reqs: dict[int, str] = {}
        self._finished_h2d_reqs: set[str] = set()
        self._failed_h2d_reqs: set[str] = set()

    @property
    def is_host_writer(self) -> bool:
        return self._is_host_writer

    def register_kv_caches(
        self,
        kv_caches: KVCacheViews,
        *,
        physical_blocks_per_logical_kv_block: Sequence[int] | int,
        gpu_regions: "Mapping[str, TransferRegion] | None" = None,
    ) -> None:
        from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.protocol import (
            TransferRegion,
        )

        ratios = (
            (physical_blocks_per_logical_kv_block,)
            if isinstance(physical_blocks_per_logical_kv_block, int)
            else tuple(physical_blocks_per_logical_kv_block)
        )
        if any(ratio != 1 for ratio in ratios):
            raise ValueError(
                "Mooncake RD2H does not support logical blocks split into "
                "multiple kernel blocks "
                f"(ratios={list(ratios)})."
            )
        canonical_kv_caches, ref_infos = build_canonical_kv_caches(
            self._vllm_config, self._kv_cache_config, kv_caches
        )
        self._kv_caches = canonical_kv_caches
        offload_worker = self.spec.get_worker(canonical_kv_caches)
        assert isinstance(offload_worker, CPUOffloadingWorker)
        self._offload_worker = offload_worker

        rows = offload_worker.cpu_rows
        transfer_group_ids = tuple(self._kv_cache_config.transfer_group_ids)
        expected_layers = sum(
            len(self._kv_cache_config.kv_cache_groups[gid].layer_names)
            for gid in transfer_group_ids
        )
        if len(ref_infos) < expected_layers:
            raise ValueError(
                "Mooncake RD2H does not support packed KV layouts that collapse "
                "multiple layers into a single offload region."
            )

        layer_specs = (
            {
                name: spec
                for group in self._kv_cache_config.transfer_groups
                for name, spec in group.kv_cache_specs.items()
            }
            if gpu_regions is None
            else None
        )
        seen_layers: set[str] = set()
        host_regions: list[TransferRegion] = []
        for info in ref_infos:
            layer_name = info.layer_name
            if layer_name in seen_layers:
                raise ValueError(
                    "Mooncake RD2H requires a single contiguous span per layer "
                    f"({layer_name})."
                )
            seen_layers.add(layer_name)
            row = rows[info.tensor_idx]
            if gpu_regions is not None:
                gpu_region = gpu_regions.get(layer_name)
                if gpu_region is None:
                    raise ValueError(
                        f"Mooncake RD2H missing registered GPU region for {layer_name}."
                    )
                if not gpu_region.contiguous:
                    raise ValueError(
                        "Mooncake RD2H requires a single contiguous span per layer "
                        f"({layer_name})."
                    )
                if row.size != gpu_region.page_size:
                    raise ValueError(
                        f"Mooncake RD2H host row size ({row.size}) does not match "
                        f"GPU page size ({gpu_region.page_size}) for {layer_name}."
                    )
                views = gpu_region.views
            else:
                page_spans = kv_caches.memory.layer_spans[layer_name]
                if len(page_spans) != 1:
                    raise ValueError(
                        "Mooncake RD2H requires a single contiguous span per layer "
                        f"({layer_name})."
                    )
                assert layer_specs is not None
                block = byte_view(kv_caches[layer_name][:1])
                raw_views = layer_specs[layer_name].slice_for_tp_transfer(block)
                views = serialize_layer_meta_tensors(raw_views)
                for name, (offset, shape, strides) in views.items():
                    strides = tuple(0 if n == 1 else s for n, s in zip(shape, strides))
                    views[name] = offset, shape, strides

            # row_offset=0 keeps each host layer in its own row bucket so
            # coalescing never merges across layers or promotes partial rows.
            region = TransferRegion(
                layer_name=layer_name,
                base_addr=row.base,
                block_stride=row.stride,
                page_size=row.size,
                group_index=transfer_group_ids.index(info.group_id),
                row_offset=0,
                span_offsets=(),
                views=views,
            )
            region.validate_views()
            host_regions.append(region)

        self.acked_layout_peers.clear()
        self.host_layout = DestinationLayout(
            layout_id=secrets.randbits(63) | 1,
            regions=host_regions,
            rd2h_block_sizes=[
                g.block_size for g in self._kv_cache_config.transfer_groups
            ],
        )

        parallel = self.spec.config.parallel
        self._is_host_writer = not (
            self.spec.replicated_layout
            and parallel.rank % parallel.local_world_size != 0
        )
        if self._is_host_writer:
            regions = [
                MemoryRegion(base_addr=r.base_addr, length=r.nbytes)
                for r in offload_worker.host_buffer_regions()
            ]
            self._transfer_backend.register_regions(regions)
            self._registered_host_regions = regions

    def on_pull_settled(self, job_id: int, ok: bool) -> None:
        with self._meta_lock:
            self._meta.completed_jobs.append((job_id, ok))

    def start_h2d_and_failures(self, meta: MooncakeRD2HMetadata) -> None:
        if meta.failed_load_reqs:
            self._finished_h2d_reqs.update(meta.failed_load_reqs)
            self._failed_h2d_reqs.update(meta.failed_load_reqs)
        if not meta.h2d_jobs:
            return
        assert self._offload_worker is not None and self._kv_caches is not None
        for job_id, job in meta.h2d_jobs.items():
            device_ptrs = resolve_device_pointers(job.dst_spec, self._kv_caches)
            self._async_h2d_reqs[job_id] = job.req_id
            self._offload_worker.submit_load(job_id, job.src_spec, device_ptrs)

    def take_h2d_results(self) -> tuple[set[str], set[str]]:
        """Drain newly finished async H2D requests."""
        if self._offload_worker is not None:
            results = self._offload_worker.get_finished()
            if results:
                with self._meta_lock:
                    for result in results:
                        self._meta.completed_jobs.append(
                            (result.job_id, result.success)
                        )
                        req_id = self._async_h2d_reqs.pop(result.job_id, None)
                        if req_id is None:
                            continue
                        self._finished_h2d_reqs.add(req_id)
                        if not result.success:
                            self._failed_h2d_reqs.add(req_id)
        finished, self._finished_h2d_reqs = self._finished_h2d_reqs, set()
        failed, self._failed_h2d_reqs = self._failed_h2d_reqs, set()
        return finished, failed

    def build_connector_worker_meta(self) -> MooncakeRD2HWorkerMetadata | None:
        with self._meta_lock:
            if self._meta.is_empty():
                return None
            meta, self._meta = self._meta, MooncakeRD2HWorkerMetadata()
            return meta

    def shutdown(self) -> None:
        if self._registered_host_regions:
            # Unregister before the host pool is unmapped.
            self._transfer_backend.unregister_regions(self._registered_host_regions)
            self._registered_host_regions = []
        if self._offload_worker is not None:
            self._offload_worker.shutdown()
            self._offload_worker = None


__all__ = [
    "DestinationLayout",
    "MooncakeRD2HMetadata",
    "MooncakeRD2HScheduler",
    "MooncakeRD2HWorker",
    "MooncakeRD2HWorkerMetadata",
    "RD2HLoadJob",
    "build_rd2h_spec",
]
