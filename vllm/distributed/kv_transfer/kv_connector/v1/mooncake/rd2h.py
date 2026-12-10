# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RD2H: remote device-to-host KV transfer for MooncakeConnector.

A decode instance pulls a prefiller's KV straight into the host memory pool of
`vllm.v1.kv_offload` and only then loads it into its own GPU cache, instead of
pulling into GPU blocks it may not have room for. Stage 1 is an RDMA pull from
the prefiller into host DRAM; stage 2 is the ordinary CPU->GPU offloading load.
"""

import asyncio
import secrets
import threading
import time
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    build_offloading_config,
    get_offloading_group_ids,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.state import (
    RequestOffloadState,
    SchedulerOffloadConfig,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
    CanonicalKVCacheRefInfo,
    build_canonical_kv_caches,
)
from vllm.logger import init_logger
from vllm.model_executor.models.utils import extract_layer_index
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SingleTypeKVCacheManager,
)
from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    GPULoadStoreSpec,
    LoadStoreSpec,
    LookupResult,
    OffloadKey,
    ReqContext,
    ScheduleEndContext,
    StoreTrigger,
)
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.cpu.worker import CPUOffloadingWorker
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

if TYPE_CHECKING:
    import torch

    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (  # noqa: E501
        mooncake_connector,
    )
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request

    MooncakeConnectorScheduler = mooncake_connector.MooncakeConnectorScheduler
    MooncakeConnectorWorker = mooncake_connector.MooncakeConnectorWorker
    PullReqMeta = mooncake_connector.PullReqMeta

logger = init_logger(__name__)

_DEFAULT_HOST_MR_CHUNK_BYTES = 64 * 1024**3
_MIN_HOST_MR_CHUNK_BYTES = 1024 * 1024


def _keeps_all_blocks(group: KVCacheGroup) -> bool:
    """Return True when a group retains every logical block without skipping."""
    cls = group.manager_cls
    return (
        issubclass(cls, FullAttentionManager)
        and cls.remove_skipped_blocks is SingleTypeKVCacheManager.remove_skipped_blocks
        and cls.get_num_skipped_tokens is FullAttentionManager.get_num_skipped_tokens
    )


@dataclass(frozen=True, slots=True)
class RD2HConfig:
    """Validated RD2H settings, or None when RD2H is inert on this instance."""

    cpu_bytes_to_use: int
    eviction_policy: str = "lru"
    blocks_per_chunk: int = 1
    sync_load_budget_bytes: int = 0
    defer_timeout_s: float = 30.0
    fallback_to_d2d: bool = True
    host_mr_chunk_bytes: int = _DEFAULT_HOST_MR_CHUNK_BYTES


def build_rd2h_config(
    vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
) -> RD2HConfig | None:
    """Return the RD2H settings of this instance, or None when RD2H is off."""
    kv_transfer_config = vllm_config.kv_transfer_config
    if kv_transfer_config is None:
        return None
    if kv_transfer_config.kv_role not in ("kv_consumer", "kv_both"):
        return None
    extra_config = kv_transfer_config.kv_connector_extra_config
    if extra_config.get("rd2h") is False:
        return None
    rd2h_config = extra_config.get("rd2h_config")
    if extra_config.get("rd2h") is not True and not (
        isinstance(rd2h_config, dict) and rd2h_config
    ):
        return None
    params: dict[str, Any] = dict(rd2h_config) if isinstance(rd2h_config, dict) else {}

    cpu_bytes_to_use = params.get(
        "cpu_bytes_to_use", extra_config.get("cpu_bytes_to_use")
    )
    if not cpu_bytes_to_use or int(cpu_bytes_to_use) <= 0:
        raise ValueError(
            "Mooncake RD2H requires a positive 'cpu_bytes_to_use' in "
            "rd2h_config or kv_connector_extra_config."
        )
    blocks_per_chunk = int(
        params.get("blocks_per_chunk", extra_config.get("blocks_per_chunk", 1))
    )
    if blocks_per_chunk != 1:
        raise ValueError(
            f"Mooncake RD2H supports blocks_per_chunk=1 only, got {blocks_per_chunk}."
        )
    defer_timeout_s = float(params.get("defer_timeout_s", 30.0))
    if defer_timeout_s <= 0:
        raise ValueError(
            f"Mooncake RD2H defer_timeout_s must be positive, got {defer_timeout_s}."
        )
    host_mr_chunk_bytes = int(
        params.get("host_mr_chunk_bytes", _DEFAULT_HOST_MR_CHUNK_BYTES)
    )
    if (
        host_mr_chunk_bytes < _MIN_HOST_MR_CHUNK_BYTES
        or host_mr_chunk_bytes % SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT != 0
    ):
        raise ValueError(
            "Mooncake RD2H host_mr_chunk_bytes must be at least "
            f"{_MIN_HOST_MR_CHUNK_BYTES} and aligned to "
            f"{SharedOffloadRegion.BLOCK_SIZE_ALIGNMENT}, got {host_mr_chunk_bytes}."
        )

    parallel_config = vllm_config.parallel_config
    if (
        parallel_config.decode_context_parallel_size > 1
        or parallel_config.prefill_context_parallel_size > 1
    ):
        raise ValueError(
            "Mooncake RD2H does not support decode or prefill context parallelism "
            f"(dcp={parallel_config.decode_context_parallel_size}, "
            f"pcp={parallel_config.prefill_context_parallel_size})."
        )

    # RD2H fails before a request reaches WAITING_FOR_REMOTE_KVS, so it cannot
    # report a load failure through the scheduler's error path.
    if kv_transfer_config.kv_load_failure_policy != "recompute":
        raise ValueError(
            "Mooncake RD2H requires kv_load_failure_policy='recompute'; a failed "
            "RD2H pull cannot be reported without changing the scheduler."
        )
    if tuple(get_offloading_group_ids(kv_cache_config)) != tuple(
        kv_cache_config.transfer_group_ids
    ):
        raise ValueError(
            "Mooncake RD2H requires every KV transfer group to be prefix "
            "cacheable; found transfer groups "
            f"{tuple(kv_cache_config.transfer_group_ids)}."
        )
    if not all(_keeps_all_blocks(group) for group in kv_cache_config.transfer_groups):
        raise ValueError(
            "Mooncake RD2H requires full-retention transfer groups that do not "
            "skip or window blocks."
        )

    return RD2HConfig(
        cpu_bytes_to_use=int(cpu_bytes_to_use),
        eviction_policy=str(params.get("eviction_policy", "lru")),
        blocks_per_chunk=blocks_per_chunk,
        sync_load_budget_bytes=int(params.get("sync_load_budget_bytes", 0)),
        defer_timeout_s=defer_timeout_s,
        fallback_to_d2d=bool(params.get("fallback_to_d2d", True)),
        host_mr_chunk_bytes=host_mr_chunk_bytes,
    )


def build_rd2h_spec(
    config: RD2HConfig, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig
) -> CPUOffloadingSpec:
    """The host pool RD2H pulls into: one chunk per block, no store threshold."""
    base = build_offloading_config(vllm_config, kv_cache_config)
    if base.cache.blocks_per_chunk != 1:
        raise ValueError(
            "Mooncake RD2H needs one KV block per offload chunk; remove "
            "'block_size' from kv_connector_extra_config."
        )
    return CPUOffloadingSpec(
        replace(
            base,
            enable_kv_cache_events=False,
            extra_config={
                **base.extra_config,
                "spec_name": "CPUOffloadingSpec",
                "cpu_bytes_to_use": config.cpu_bytes_to_use,
                "eviction_policy": config.eviction_policy,
                "store_threshold": 0,
                "blocks_per_chunk": 1,
                "sync_load_budget_bytes": config.sync_load_budget_bytes,
            },
            cache=replace(base.cache, blocks_per_chunk=1),
            canonical_layout=False,
        )
    )


@dataclass(slots=True)
class RD2HPullMeta:
    """One stage-1 pull: prefiller GPU -> this instance's host pool."""

    req_id: str
    job_id: int
    transfer_id: str
    remote_engine_id: str
    remote_bootstrap_addr: str
    # Host chunk ids per transfer group, and the logical source block indices
    # on the prefiller they pair with.
    host_block_ids: list[list[int]]
    src_block_indices: list[list[int]]


@dataclass(slots=True)
class RD2HH2DLoadJob:
    """One stage-2 load: host pool -> this instance's GPU cache."""

    job_id: int
    req_id: str
    src_spec: LoadStoreSpec
    dst_spec: GPULoadStoreSpec
    sync: bool


@dataclass(slots=True)
class MooncakeRD2HMetadata:
    """Scheduler -> worker RD2H work for one engine step."""

    pulls: dict[str, dict[str, RD2HPullMeta]] = field(default_factory=dict)
    h2d_jobs: dict[int, RD2HH2DLoadJob] = field(default_factory=dict)
    failed_load_reqs: set[str] = field(default_factory=set)


@dataclass(slots=True)
class MooncakeRD2HWorkerMetadata(KVConnectorWorkerMetadata):
    """Worker -> scheduler RD2H job completions.

    RD2H jobs are reported here only: they never reach finished_recving,
    failed_recving or invalid_block_ids.
    """

    completed_rd2h_jobs: dict[int, tuple[int, bool]] = field(default_factory=dict)
    completed_h2d_jobs: dict[int, tuple[int, bool]] = field(default_factory=dict)

    def is_empty(self) -> bool:
        return not (self.completed_rd2h_jobs or self.completed_h2d_jobs)

    def aggregate(
        self, other: "MooncakeRD2HWorkerMetadata"
    ) -> "MooncakeRD2HWorkerMetadata":
        assert isinstance(other, MooncakeRD2HWorkerMetadata)

        def merge(
            left: dict[int, tuple[int, bool]], right: dict[int, tuple[int, bool]]
        ) -> dict[int, tuple[int, bool]]:
            merged = dict(left)
            for job_id, (count, ok) in right.items():
                prev_count, prev_ok = merged.get(job_id, (0, True))
                merged[job_id] = (prev_count + count, prev_ok and ok)
            return merged

        return MooncakeRD2HWorkerMetadata(
            completed_rd2h_jobs=merge(
                self.completed_rd2h_jobs, other.completed_rd2h_jobs
            ),
            completed_h2d_jobs=merge(self.completed_h2d_jobs, other.completed_h2d_jobs),
        )


@dataclass(slots=True)
class _JobState:
    job_id: int
    req_id: str
    keys: list[OffloadKey]
    req_context: ReqContext
    pending_workers: int
    all_ok: bool = True
    aborted: bool = False


@dataclass(slots=True)
class _RD2HRequestState:
    req: "Request"
    req_context: ReqContext
    offload_state: RequestOffloadState
    fallback_d2d: bool = False
    rd2h_failed: bool = False
    rd2h_job: _JobState | None = None
    h2d_job: _JobState | None = None
    planned_keys: tuple[OffloadKey, ...] = ()
    planned_group_counts: tuple[int, ...] = ()
    planned_hit_tokens: int = 0
    planned_num_computed: int = 0
    planned_sync: bool = False
    alloc_done: bool = False
    finished: bool = False
    defer_start: float | None = None
    deferred_gen: int | None = None


class MooncakeRD2HScheduler:
    """Scheduler-side RD2H state machine: pull to host, then load to GPU."""

    def __init__(
        self,
        config: RD2HConfig,
        spec: CPUOffloadingSpec,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        parent: "MooncakeConnectorScheduler",
    ):
        self.config = config
        self.spec = spec
        self.manager = spec.get_manager()
        self.offload_config = SchedulerOffloadConfig.from_spec(
            spec, vllm_config, kv_cache_config
        )
        self.world_size = vllm_config.parallel_config.world_size
        self._parent = parent
        self._states: dict[str, _RD2HRequestState] = {}
        self._rd2h_jobs: dict[int, _JobState] = {}
        self._h2d_jobs: dict[int, _JobState] = {}
        self._pending_pulls: dict[str, RD2HPullMeta] = {}
        self._pending_h2d: dict[int, RD2HH2DLoadJob] = {}
        self._pending_failed_loads: set[str] = set()
        self._job_counter = 0
        self._cache_gen = 0

    # -- helpers --

    def _next_job_id(self) -> int:
        job_id = self._job_counter
        self._job_counter += 1
        return job_id

    def _chunk_key(
        self, state: _RD2HRequestState, group_pos: int, chunk_idx: int
    ) -> OffloadKey:
        key = state.offload_state.group_states[group_pos].offload_keys[chunk_idx]
        group_config = self.offload_config.kv_group_configs[group_pos]
        state.req_context.set_offload_key_position(
            key, (chunk_idx + 1) * group_config.tokens_per_chunk
        )
        return key

    def _state_for(self, request: "Request") -> _RD2HRequestState | None:
        state = self._states.get(request.request_id)
        if state is not None:
            return state
        if not (request.kv_transfer_params or {}).get("do_remote_prefill"):
            return None
        req_context = ReqContext(
            req_id=request.request_id,
            kv_transfer_params=request.kv_transfer_params,
        )
        with self.manager.lock:
            offloading_context = self.manager.on_new_request(req_context)
        state = _RD2HRequestState(
            req=request,
            req_context=req_context,
            offload_state=RequestOffloadState(
                config=self.offload_config,
                req=request,
                req_context=req_context,
                offloading_context=offloading_context,
            ),
        )
        self._states[request.request_id] = state
        return state

    # -- scheduler hooks --

    def get_num_new_matched_tokens(
        self, request: "Request", num_computed_tokens: int
    ) -> tuple[int, bool] | None:
        """Return None to let the D2D path handle this request."""
        state = self._state_for(request)
        if state is None or state.fallback_d2d:
            return None
        if state.rd2h_job is not None or state.h2d_job is not None:
            return None, False
        # Skip repeated O(prompt_blocks) walks while the host cache has not
        # changed since this request was deferred.
        if (
            state.defer_start is not None
            and state.deferred_gen == self._cache_gen
            and not state.rd2h_failed
        ):
            params = request.kv_transfer_params or {}
            return self._defer(state, bool(params.get("do_remote_prefill")))
        # Re-entering lookup (initial admission or post-preemption) starts a
        # fresh planning pass; a preempted request can reload from host cache.
        state.alloc_done = False
        state.planned_keys = ()
        state.planned_group_counts = ()
        state.planned_hit_tokens = 0
        with self.manager.lock:
            return self._plan(state, num_computed_tokens)

    def _plan(
        self, state: _RD2HRequestState, num_computed_tokens: int
    ) -> tuple[int, bool] | None:
        request = state.req
        params = request.kv_transfer_params or {}
        do_remote_prefill = bool(params.get("do_remote_prefill"))
        if state.rd2h_failed:
            return 0, False

        groups = self.offload_config.kv_group_configs
        for group_config in groups:
            if num_computed_tokens % group_config.tokens_per_chunk:
                return self._decline(
                    state,
                    do_remote_prefill,
                    "the local prefix is not aligned to an offload chunk",
                )

        remote_full_tokens = 0
        if do_remote_prefill:
            remote_tokens = self._parent.get_remote_prefill_token_count(request)
            remote_full_tokens = min(
                (remote_tokens // gc.tokens_per_chunk) * gc.tokens_per_chunk
                for gc in groups
            )

        hit_keys_by_group: list[list[OffloadKey]] = []
        missing_by_group: list[list[OffloadKey]] = []
        src_indices_by_group: list[list[int]] = []
        pending = False
        for group_pos, group_config in enumerate(groups):
            tokens_per_chunk = group_config.tokens_per_chunk
            start = num_computed_tokens // tokens_per_chunk
            limit = min(
                len(state.offload_state.group_states[group_pos].offload_keys),
                request.num_tokens // tokens_per_chunk,
            )
            remote_end = (
                remote_full_tokens // tokens_per_chunk if do_remote_prefill else start
            )
            group_hits: list[OffloadKey] = []
            while start + len(group_hits) < limit:
                key = self._chunk_key(state, group_pos, start + len(group_hits))
                result = self.manager.lookup(key, state.req_context)
                if result is LookupResult.HIT:
                    group_hits.append(key)
                    continue
                if (
                    result is LookupResult.HIT_PENDING
                    and start + len(group_hits) < remote_end
                ):
                    pending = True
                break
            hit_keys_by_group.append(group_hits)
            miss_start = start + len(group_hits)
            window = group_config.load_window_size_in_chunks(request.num_tokens)
            if window is not None:
                miss_start = max(miss_start, remote_end - window)
            if do_remote_prefill and miss_start < remote_end:
                missing_by_group.append(
                    [
                        self._chunk_key(state, group_pos, idx)
                        for idx in range(miss_start, remote_end)
                    ]
                )
                src_indices_by_group.append(list(range(miss_start, remote_end)))
            else:
                missing_by_group.append([])
                src_indices_by_group.append([])

        hit_tokens = min(
            len(group_hits) * group_config.tokens_per_chunk
            for group_hits, group_config in zip(hit_keys_by_group, groups)
        )
        if pending:
            return self._defer(state, do_remote_prefill)
        if do_remote_prefill and any(missing_by_group):
            return self._dispatch_rd2h(state, missing_by_group, src_indices_by_group)
        if do_remote_prefill:
            # GPU and host already cover every full block P holds.
            self._release_remote(state)
        trimmed_hit_keys: list[OffloadKey] = []
        trimmed_hit_counts: list[int] = []
        for group_hits, group_config in zip(hit_keys_by_group, groups):
            count = hit_tokens // group_config.tokens_per_chunk
            trimmed_hit_keys.extend(group_hits[:count])
            trimmed_hit_counts.append(count)
        return self._plan_h2d(
            state, num_computed_tokens, hit_tokens, trimmed_hit_keys, trimmed_hit_counts
        )

    def _dispatch_rd2h(
        self,
        state: _RD2HRequestState,
        missing_by_group: list[list[OffloadKey]],
        src_indices_by_group: list[list[int]],
    ) -> tuple[int, bool] | None:
        params = state.req.kv_transfer_params or {}
        if not all(
            params.get(p)
            for p in ("remote_engine_id", "remote_bootstrap_addr", "transfer_id")
        ):
            return self._decline(state, True, "incomplete kv_transfer_params")
        missing = [key for group in missing_by_group for key in group]
        if len(missing) > self.spec.num_chunks:
            return self._decline(
                state, True, f"{len(missing)} chunks exceed the host pool"
            )
        if len(missing) > self.manager.get_num_available_chunks():
            return self._defer(state, True)

        prep = self.manager.prepare_store(
            missing, state.req_context, trigger=StoreTrigger.ON_COMPUTE
        )
        if (
            prep is None
            or prep.keys_to_retry
            or len(prep.keys_to_store) != len(missing)
        ):
            # Roll back at once so no chunk stays write-pending.
            if prep is not None and prep.keys_to_store:
                self.manager.complete_store(
                    prep.keys_to_store,
                    state.req_context,
                    trigger=StoreTrigger.ON_COMPUTE,
                    success=False,
                )
            return self._defer(state, True)

        state.defer_start = None
        state.deferred_gen = None
        chunk_ids = [int(chunk_id) for chunk_id in prep.store_spec.block_ids]
        host_block_ids: list[list[int]] = []
        offset = 0
        for group in missing_by_group:
            host_block_ids.append(chunk_ids[offset : offset + len(group)])
            offset += len(group)

        job_id = self._next_job_id()
        job = _JobState(
            job_id=job_id,
            req_id=state.req.request_id,
            keys=missing,
            req_context=state.req_context,
            pending_workers=self.world_size,
        )
        self._rd2h_jobs[job_id] = job
        state.rd2h_job = job
        params["do_remote_prefill"] = False
        self._pending_pulls[state.req.request_id] = RD2HPullMeta(
            req_id=state.req.request_id,
            job_id=job_id,
            transfer_id=params["transfer_id"],
            remote_engine_id=params["remote_engine_id"],
            remote_bootstrap_addr=params["remote_bootstrap_addr"],
            host_block_ids=host_block_ids,
            src_block_indices=src_indices_by_group,
        )
        return None, False

    def _plan_h2d(
        self,
        state: _RD2HRequestState,
        num_computed_tokens: int,
        hit_tokens: int,
        hit_keys: list[OffloadKey],
        hit_counts: list[int],
    ) -> tuple[int, bool]:
        state.defer_start = None
        state.deferred_gen = None
        if hit_tokens == 0:
            return 0, False
        sync = (
            self.config.sync_load_budget_bytes > 0
            and hit_tokens * self.offload_config.kv_bytes_per_token
            <= self.config.sync_load_budget_bytes
            and num_computed_tokens + hit_tokens < state.req.num_tokens
        )
        state.planned_keys = tuple(hit_keys)
        state.planned_group_counts = tuple(hit_counts)
        state.planned_hit_tokens = hit_tokens
        state.planned_num_computed = num_computed_tokens
        state.planned_sync = sync
        return hit_tokens, not sync

    def _defer(
        self, state: _RD2HRequestState, do_remote_prefill: bool
    ) -> tuple[int, bool] | None:
        now = time.monotonic()
        if state.defer_start is None:
            state.defer_start = now
        if now - state.defer_start < self.config.defer_timeout_s:
            state.deferred_gen = self._cache_gen
            return None, False
        state.defer_start = None
        state.deferred_gen = None
        return self._decline(state, do_remote_prefill, "the defer timeout expired")

    def _decline(
        self, state: _RD2HRequestState, do_remote_prefill: bool, reason: str
    ) -> tuple[int, bool] | None:
        state.defer_start = None
        state.deferred_gen = None
        if not do_remote_prefill:
            return 0, False
        logger.warning(
            "Mooncake RD2H cannot serve request %s (%s); %s",
            state.req.request_id,
            reason,
            "falling back to a direct device-to-device pull"
            if self.config.fallback_to_d2d
            else "recomputing it locally",
        )
        if self.config.fallback_to_d2d:
            state.fallback_d2d = True
            return None
        self._release_remote(state)
        return 0, False

    def _release_remote(self, state: _RD2HRequestState) -> None:
        params = state.req.kv_transfer_params or {}
        self._parent.release_remote_kv(state.req)
        params["do_remote_prefill"] = False

    def update_state_after_alloc(
        self, request: "Request", blocks: Any, num_external_tokens: int
    ) -> bool:
        """Return True when RD2H owns this request's allocation."""
        state = self._states.get(request.request_id)
        if state is None or state.fallback_d2d:
            return False
        if state.alloc_done:
            return True
        state.alloc_done = True
        if not state.planned_keys or num_external_tokens <= 0:
            state.planned_keys = ()
            state.planned_group_counts = ()
            state.planned_hit_tokens = 0
            return True

        groups = self.offload_config.kv_group_configs
        planned_keys = list(state.planned_keys)
        planned_counts = list(state.planned_group_counts)
        if num_external_tokens < state.planned_hit_tokens:
            trimmed_keys: list[OffloadKey] = []
            trimmed_counts: list[int] = []
            offset = 0
            for group_pos, group_config in enumerate(groups):
                orig_count = planned_counts[group_pos]
                keep = min(
                    orig_count, num_external_tokens // group_config.tokens_per_chunk
                )
                trimmed_keys.extend(planned_keys[offset : offset + keep])
                trimmed_counts.append(keep)
                offset += orig_count
            planned_keys = trimmed_keys
            planned_counts = trimmed_counts
            if not planned_keys:
                return True

        with self.manager.lock:
            if any(
                self.manager.lookup(key, state.req_context) is not LookupResult.HIT
                for key in planned_keys
            ):
                state.planned_keys = ()
                state.planned_group_counts = ()
                state.planned_hit_tokens = 0
                if state.planned_sync:
                    raise RuntimeError(
                        f"Mooncake RD2H chunk for request {request.request_id} "
                        "was evicted before synchronous H2D allocation."
                    )
                logger.warning(
                    "Mooncake RD2H chunk for request %s was evicted before "
                    "allocation; falling back to local recompute.",
                    request.request_id,
                )
                self._pending_failed_loads.add(request.request_id)
                return True
            src_spec = self.manager.prepare_load(planned_keys, state.req_context)

        group_block_ids = blocks.get_block_ids(
            group_ids=[gc.group_idx for gc in groups]
        )
        dst_block_ids: list[int] = []
        block_indices: list[int] = []
        for group_pos, group_config in enumerate(groups):
            start = state.planned_num_computed // group_config.tokens_per_chunk
            count = planned_counts[group_pos]
            dst_block_ids.extend(group_block_ids[group_pos][start : start + count])
            block_indices.append(start)
        dst_spec = GPULoadStoreSpec(dst_block_ids, planned_counts, block_indices)

        job_id = self._next_job_id()
        job = _JobState(
            job_id=job_id,
            req_id=request.request_id,
            keys=planned_keys,
            req_context=state.req_context,
            pending_workers=self.world_size,
        )
        self._h2d_jobs[job_id] = job
        state.h2d_job = job
        self._pending_h2d[job_id] = RD2HH2DLoadJob(
            job_id=job_id,
            req_id=request.request_id,
            src_spec=src_spec,
            dst_spec=dst_spec,
            sync=state.planned_sync,
        )
        return True

    def request_finished(self, request: "Request") -> bool:
        """Return True when RD2H owns this request's teardown."""
        state = self._states.get(request.request_id)
        if state is None:
            return False
        if state.fallback_d2d:
            state.finished = True
            self._finalize(state)
            return False
        params = request.kv_transfer_params or {}
        if state.rd2h_job is not None:
            # Host chunks stay pinned until every worker reports; the pull
            # itself already frees the prefiller's blocks.
            state.rd2h_job.aborted = True
        elif state.h2d_job is not None:
            state.h2d_job.aborted = True
        elif params.get("do_remote_prefill"):
            self._release_remote(state)
        state.finished = True
        self._finalize(state)
        return True

    def _finalize(self, state: _RD2HRequestState) -> None:
        if (
            not state.finished
            or state.rd2h_job is not None
            or state.h2d_job is not None
        ):
            return
        with self.manager.lock:
            self.manager.on_request_finished(state.req_context)
        self._states.pop(state.req.request_id, None)

    def update_connector_output(self, connector_output: "KVConnectorOutput") -> None:
        meta = connector_output.kv_connector_worker_meta
        if not isinstance(meta, MooncakeRD2HWorkerMetadata):
            return
        with self.manager.lock:
            for job_id, (count, ok) in meta.completed_rd2h_jobs.items():
                self._settle(self._rd2h_jobs, job_id, count, ok, is_store=True)
            for job_id, (count, ok) in meta.completed_h2d_jobs.items():
                self._settle(self._h2d_jobs, job_id, count, ok, is_store=False)

    def _settle(
        self,
        jobs: dict[int, _JobState],
        job_id: int,
        worker_count: int,
        ok: bool,
        *,
        is_store: bool,
    ) -> None:
        job = jobs.get(job_id)
        if job is None:
            return
        job.pending_workers -= worker_count
        job.all_ok &= ok
        if job.pending_workers > 0:
            return
        del jobs[job_id]
        if is_store:
            self.manager.complete_store(
                job.keys,
                job.req_context,
                trigger=StoreTrigger.ON_COMPUTE,
                success=job.all_ok,
            )
            self._cache_gen += 1
        else:
            self.manager.complete_load(job.keys, job.req_context)
            self._cache_gen += 1
        state = self._states.get(job.req_id)
        if state is None:
            return
        if is_store:
            state.rd2h_job = None
            # The prefiller has finished (or failed) serving this transfer;
            # stop sending lease heartbeats regardless of outcome.
            self._parent.drop_kv_lease(job.req_id)
            if not job.all_ok:
                # The prefiller has already freed its blocks, so the only
                # correct recovery is a local recompute.
                state.rd2h_failed = True
        else:
            state.h2d_job = None
        self._finalize(state)

    def build_metadata(self, meta: MooncakeRD2HMetadata) -> None:
        for pull in self._pending_pulls.values():
            meta.pulls.setdefault(pull.remote_engine_id, {})[pull.req_id] = pull
        self._pending_pulls.clear()
        meta.h2d_jobs.update(self._pending_h2d)
        self._pending_h2d.clear()
        if self._pending_failed_loads:
            meta.failed_load_reqs.update(self._pending_failed_loads)
            self._pending_failed_loads.clear()
        with self.manager.lock:
            self.manager.on_schedule_end(
                ScheduleEndContext(
                    new_req_ids=(),
                    preempted_req_ids=(),
                    live_plan_req_ids=(),
                )
            )

    def has_pending_push_work(self) -> bool:
        return bool(
            self._rd2h_jobs
            or self._h2d_jobs
            or self._pending_pulls
            or self._pending_h2d
            or self._pending_failed_loads
        )

    def reset_cache(self) -> bool:
        if self.has_pending_push_work():
            return False
        with self.manager.lock:
            self.manager.reset_cache()
        self._cache_gen += 1
        return True


class MooncakeRD2HWorker:
    """Worker-side RD2H data plane: host registration, pulls and H2D loads."""

    def __init__(
        self,
        config: RD2HConfig,
        spec: CPUOffloadingSpec,
        worker: "MooncakeConnectorWorker",
    ):
        self.config = config
        self.spec = spec
        self._worker = worker
        self._offload_worker: CPUOffloadingWorker | None = None
        self._kv_caches: CanonicalKVCaches | None = None
        self._registered_host_regions: list[Any] = []
        self._is_host_writer = True
        self._host_kv_layout_id = 0
        self.acked_layout_peers: set[str] = set()
        self._meta_lock = threading.Lock()
        self._meta = MooncakeRD2HWorkerMetadata()
        # job_id -> req_id, for the asynchronous H2D loads that must report
        # finished_recving once their GPU copy lands.
        self._async_h2d_reqs: dict[int, str] = {}
        self._finished_h2d_reqs: set[str] = set()
        self._failed_h2d_reqs: set[str] = set()
        self.host_base_addrs: list[int] = []
        self.host_block_lens: list[int] = []
        self.host_kv_block_lens: list[int] = []
        self.host_layer_names: list[str] = []
        self.host_layer_indices: list[int] = []
        self.host_group_indices: list[int] = []
        self.host_shared_group_ids: list[list[int]] = []
        self.host_row_offsets: list[int] = []

    def register_kv_caches(self, kv_caches: dict[str, "torch.Tensor"]) -> None:
        worker = self._worker
        canonical_kv_caches, ref_infos = build_canonical_kv_caches(
            worker.vllm_config, worker.kv_cache_config, kv_caches
        )
        self._kv_caches = canonical_kv_caches
        offload_worker = self.spec.get_worker(canonical_kv_caches)
        assert isinstance(offload_worker, CPUOffloadingWorker)
        self._offload_worker = offload_worker

        rows = offload_worker.cpu_tensor_rows()
        transfer_group_ids = tuple(worker.kv_cache_config.transfer_group_ids)
        self.host_base_addrs.clear()
        self.host_block_lens.clear()
        self.host_kv_block_lens.clear()
        self.host_layer_names.clear()
        self.host_layer_indices.clear()
        self.host_group_indices.clear()
        self.host_shared_group_ids.clear()
        self.host_row_offsets.clear()
        for info in ref_infos:
            row = rows[info.tensor_idx]
            self.host_base_addrs.append(row.base)
            self.host_block_lens.append(row.stride)
            self.host_kv_block_lens.append(row.size)
            self.host_layer_names.append(info.layer_name)
            self.host_layer_indices.append(extract_layer_index(info.layer_name))
            self.host_group_indices.append(transfer_group_ids.index(info.group_id))
            self.host_shared_group_ids.append([])
            # Never promotable: a host row is addressed whole, so a promoted
            # run could read past the chunk's own bytes.
            self.host_row_offsets.append(-1)

        parallel = self.spec.config.parallel
        self._is_host_writer = not (
            self.spec.replicated_layout
            and parallel.rank % parallel.local_world_size != 0
        )
        if self._is_host_writer:
            self._register_host_memory()

        # Distinct from the GPU layout id, so an ack for one never satisfies
        # a pull that carries the other.
        self.acked_layout_peers.clear()
        self._host_kv_layout_id = secrets.randbits(63) | 1
        while self._host_kv_layout_id == worker.kv_layout_id:
            self._host_kv_layout_id = secrets.randbits(63) | 1

    @property
    def host_kv_layout_id(self) -> int:
        return self._host_kv_layout_id

    def _register_host_memory(self) -> None:
        from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.transfer import (  # noqa: E501
            backend,
        )

        MemoryRegion = backend.MemoryRegion
        assert self._offload_worker is not None
        regions = []
        chunk_bytes = self.config.host_mr_chunk_bytes
        for region in self._offload_worker.host_buffer_regions():
            for offset in range(0, region.nbytes, chunk_bytes):
                regions.append(
                    MemoryRegion(
                        base_addr=region.base_addr + offset,
                        length=min(chunk_bytes, region.nbytes - offset),
                    )
                )
        self._worker.transfer_backend.register_regions(regions)
        self._registered_host_regions = regions

    def host_layout_fields(self) -> dict[str, Any]:
        """`MooncakeXferMetadata` layout kwargs for a pull into host memory."""
        return {
            "kv_caches_base_addr": self.host_base_addrs,
            "block_lens": self.host_block_lens,
            "kv_block_lens": self.host_kv_block_lens,
            "registered_layer_names": self.host_layer_names,
            "registered_layer_indices": self.host_layer_indices,
            "registered_group_indices": self.host_group_indices,
            "registered_shared_group_ids": self.host_shared_group_ids,
            "registered_row_offsets": self.host_row_offsets,
        }

    def to_pull_req_meta(self, pull: RD2HPullMeta) -> "PullReqMeta":
        from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import (  # noqa: E501
            mooncake_connector,
        )

        PullReqMeta = mooncake_connector.PullReqMeta
        return PullReqMeta(
            d_req_id=pull.req_id,
            transfer_id=pull.transfer_id,
            # Only the node's host writer receives the bytes; non-writers send
            # matching empty block/index lists so P's pair validation succeeds.
            local_block_ids=(
                pull.host_block_ids
                if self._is_host_writer
                else [[] for _ in pull.host_block_ids]
            ),
            remote_engine_id=pull.remote_engine_id,
            remote_bootstrap_addr=pull.remote_bootstrap_addr,
            rd2h_job_id=pull.job_id,
            src_block_indices=(
                pull.src_block_indices
                if self._is_host_writer
                else [[] for _ in pull.src_block_indices]
            ),
        )

    def on_pull_task_settled(self, pull_meta: "PullReqMeta") -> None:
        job_id = pull_meta.rd2h_job_id
        assert job_id is not None
        ok = not pull_meta.failed
        with self._meta_lock:
            prev_count, prev_ok = self._meta.completed_rd2h_jobs.get(job_id, (0, True))
            self._meta.completed_rd2h_jobs[job_id] = (prev_count + 1, prev_ok and ok)

    def start_load_kv(self, meta: MooncakeRD2HMetadata) -> None:
        if meta.failed_load_reqs:
            self._finished_h2d_reqs.update(meta.failed_load_reqs)
            self._failed_h2d_reqs.update(meta.failed_load_reqs)
        if meta.pulls:
            pulls_by_engine = {
                remote_engine_id: {
                    req_id: self.to_pull_req_meta(pull)
                    for req_id, pull in pulls.items()
                }
                for remote_engine_id, pulls in meta.pulls.items()
            }
            asyncio.run_coroutine_threadsafe(
                self._worker.start_rd2h_pulls(pulls_by_engine),
                self._worker.receiver_loop,
            )
        if meta.h2d_jobs:
            self._submit_h2d(meta.h2d_jobs)

    def _submit_h2d(self, jobs: dict[int, RD2HH2DLoadJob]) -> None:
        assert self._offload_worker is not None and self._kv_caches is not None
        sync_job_ids: set[int] = set()
        for job_id, job in jobs.items():
            device_ptrs = resolve_device_pointers(job.dst_spec, self._kv_caches)
            if job.sync:
                sync_job_ids.add(job_id)
                self._offload_worker.submit_load(
                    job_id, job.src_spec, device_ptrs, expedited=True
                )
            else:
                self._async_h2d_reqs[job_id] = job.req_id
                self._offload_worker.submit_load(job_id, job.src_spec, device_ptrs)
        if sync_job_ids:
            self._offload_worker.wait(sync_job_ids)
            # Buffer any async completions drained here so take_h2d_results()
            # still reports them to the scheduler.
            failed_job_ids = self._poll_h2d()
            if failed_job_ids & sync_job_ids:
                raise RuntimeError(
                    f"Mooncake RD2H synchronous host-to-device load failed: "
                    f"{sorted(failed_job_ids & sync_job_ids)}"
                )

    def _poll_h2d(self) -> set[int]:
        if self._offload_worker is None:
            return set()
        failed_job_ids: set[int] = set()
        completed_h2d: dict[int, tuple[int, bool]] = {}
        for result in self._offload_worker.get_finished():
            prev_count, prev_ok = completed_h2d.get(result.job_id, (0, True))
            completed_h2d[result.job_id] = (
                prev_count + 1,
                prev_ok and result.success,
            )
            if not result.success:
                failed_job_ids.add(result.job_id)
            req_id = self._async_h2d_reqs.pop(result.job_id, None)
            if req_id is None:
                continue
            self._finished_h2d_reqs.add(req_id)
            if not result.success:
                self._failed_h2d_reqs.add(req_id)
        if completed_h2d:
            with self._meta_lock:
                for job_id, (count, ok) in completed_h2d.items():
                    prev_count, prev_ok = self._meta.completed_h2d_jobs.get(
                        job_id, (0, True)
                    )
                    self._meta.completed_h2d_jobs[job_id] = (
                        prev_count + count,
                        prev_ok and ok,
                    )
        return failed_job_ids

    def take_h2d_results(self) -> tuple[set[str], set[str]]:
        """Drain buffered and newly finished async H2D requests."""
        self._poll_h2d()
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
            self._worker.transfer_backend.unregister_regions(
                self._registered_host_regions
            )
            self._registered_host_regions = []
        if self._offload_worker is not None:
            self._offload_worker.shutdown()
            self._offload_worker = None


__all__ = [
    "CanonicalKVCacheRefInfo",
    "MooncakeRD2HMetadata",
    "MooncakeRD2HScheduler",
    "MooncakeRD2HWorker",
    "MooncakeRD2HWorkerMetadata",
    "RD2HConfig",
    "RD2HH2DLoadJob",
    "RD2HPullMeta",
    "build_rd2h_config",
    "build_rd2h_spec",
]
