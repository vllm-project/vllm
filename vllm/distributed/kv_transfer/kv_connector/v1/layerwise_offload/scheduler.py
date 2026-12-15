# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler manager for LayerwiseOffloadConnector."""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import (
    HybridKVCacheCoordinator,
    KVCacheCoordinator,
    KVCacheCoordinatorNoPrefixCache,
    UnitaryKVCacheCoordinator,
)
from vllm.v1.core.kv_cache_utils import (
    BlockHashWithGroupId,
    KVCacheBlock,
    make_block_hash_with_group_id,
    resolve_block_hashes,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import KVCacheConfig, prefix_lookup_groups

from .config import LayerwiseOffloadConfig, OffloadGroupRole
from .ddr_arena import (
    DDRSizingPlan,
    OffloadGroupLayout,
    compute_ddr_sizing,
    group_required_ddr_blocks,
)
from .metadata import (
    GroupLoadPlan,
    GroupSavePlan,
    LayerwiseOffloadMetadata,
    LayerwiseOffloadWorkerMetadata,
    RequestLoadSpan,
)
from .route_selector import RouteSelector

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request


def _live_in_flight_tokens(request: Any) -> int:
    raw_if = max(0, int(getattr(request, "num_in_flight_tokens", 0) or 0))
    stale_if = max(0, int(getattr(request, "num_stale_output_tokens", 0) or 0))
    placeholders = max(0, int(getattr(request, "num_output_placeholders", 0) or 0))
    return max(max(0, raw_if - stale_if), placeholders)


def compute_confirmed_kv_frontier(
    request: Any, *, base_tokens: int | None = None
) -> int:
    """Return confirmed computed token count excluding live in-flight tokens."""
    computed = (
        max(0, int(getattr(request, "num_computed_tokens", 0) or 0))
        if base_tokens is None
        else max(0, int(base_tokens))
    )
    return max(0, computed - _live_in_flight_tokens(request))


@dataclass(slots=True)
class _BlockSlotEntry:
    cpu_block: KVCacheBlock
    generation: int
    valid_tokens: int


@dataclass(slots=True)
class _PendingCommitItem:
    req_id: str
    cpu_group_idx: int
    logical_blk_idx: int
    cpu_block: KVCacheBlock
    generation: int
    is_full: bool
    publish_hash: BlockHashWithGroupId | None


@dataclass(slots=True)
class _ReqOffloadState:
    request: Request
    blocks_by_cpu_group: dict[int, dict[int, _BlockSlotEntry]] = field(
        default_factory=dict
    )
    gpu_blocks_by_group: list[list[int]] = field(default_factory=list)
    pending_ext_start_tokens: int = 0
    pending_ext_end_tokens: int = 0
    sparse_ext_ranges: dict[int, tuple[int, int]] = field(default_factory=dict)
    frontier_snapshots: dict[int, tuple[int, dict[int, list[KVCacheBlock | None]]]] = (
        field(default_factory=dict)
    )
    frontier_cow_pins: dict[int, list[KVCacheBlock]] = field(default_factory=dict)
    pending_commits: dict[int, tuple[int, int]] = field(default_factory=dict)
    last_export_synced_tokens: int = 0
    tracked_tokens: int = 0


class LayerwiseOffloadScheduler:
    """Scheduler-side Host DDR pool coordinator & per-step DMA planner."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        config: LayerwiseOffloadConfig,
    ) -> None:
        self.vllm_config = vllm_config
        self.gpu_kv_cache_config = kv_cache_config
        self.config = config

        self.sizing: DDRSizingPlan = compute_ddr_sizing(
            vllm_config, kv_cache_config, config
        )
        self.num_ddr_blocks: int = self.sizing.num_ddr_blocks
        self.offload_groups: tuple[OffloadGroupLayout, ...] = self.sizing.groups
        self.by_gpu_group: dict[int, OffloadGroupLayout] = {
            g.gpu_group_idx: g for g in self.offload_groups
        }
        if self.offload_groups and self.num_ddr_blocks < len(self.offload_groups):
            raise ValueError(
                f"num_ddr_blocks={self.num_ddr_blocks} < "
                f"{len(self.offload_groups)} groups."
            )

        global_groups = tuple(
            kv_cache_config.global_kv_cache_groups or kv_cache_config.kv_cache_groups
        )
        cpu_groups = [global_groups[g.gpu_group_idx] for g in self.offload_groups]
        self._cpu_groups = cpu_groups

        _, resolved_hash_bs = resolve_kv_cache_block_sizes(kv_cache_config, vllm_config)
        self.hash_block_size: int = kv_cache_config.hash_block_size or resolved_hash_bs
        self.enable_prefix_caching: bool = bool(
            vllm_config.cache_config.enable_prefix_caching and cpu_groups
        )
        self.cpu_sched_block_size: int = (
            math.lcm(self.hash_block_size, *(g.block_size for g in cpu_groups))
            if cpu_groups
            else self.hash_block_size
        )

        self.cpu_kv_cache_config = KVCacheConfig(
            num_blocks=self.num_ddr_blocks + 1,
            kv_cache_tensors=[],
            kv_cache_groups=cpu_groups,
            prefix_cache_retention_interval=(
                kv_cache_config.prefix_cache_retention_interval
            ),
        )
        self._has_prefix_lookup = bool(
            self.enable_prefix_caching
            and all(
                g.prefix_cacheable and g.prefix_replay_tokens == 0 for g in cpu_groups
            )
            and prefix_lookup_groups(cpu_groups)
        )
        self._has_windowed_lookup = any(
            issubclass(
                g.manager_cls, SlidingWindowManager | ChunkedLocalAttentionManager
            )
            for g in cpu_groups
        )
        chunk_sizes = [
            int(g.manager_config.params.attention_chunk_size)
            for g in cpu_groups
            if isinstance(g.manager_config.params, ChunkedLocalAttentionManager.Params)
            and int(g.manager_config.params.attention_chunk_size) > 0
        ]
        self._chunked_local_alignment = math.lcm(*chunk_sizes) if chunk_sizes else None
        self.cpu_coordinator = self._build_cpu_coordinator(cpu_groups)
        self.cpu_block_pool: BlockPool = self.cpu_coordinator.block_pool

        self._kv_cache_manager: KVCacheManager | None = None
        self._wrapped_kv_managers: set[int] = set()
        self._step_reserved_ddr_blocks: int = 0
        self._step_req_reserved_ddr: dict[str, int] = {}
        self._ddr_blocked_on_pending_commits: bool = False
        self._nixl_dram_export_bound: bool = bool(config.has_nixl_dram_export_sibling)

        self._block_generation: dict[int, int] = {}
        self._inflight_commit_pin_counts: dict[tuple[int, int], int] = {}
        self._export_block_pin_counts: dict[int, int] = {}
        self._active_export_leases: dict[str, list[KVCacheBlock]] = {}
        self._max_supported_kv_tokens = (
            self._compute_max_supported_kv_tokens() if self.offload_groups else None
        )

        self._pending_hits: dict[
            str, tuple[tuple[list[KVCacheBlock], ...], int, int]
        ] = {}
        self._req_states: dict[str, _ReqOffloadState] = {}

        self._step_seq: int = 0
        self._next_commit_id: int = 1
        self._inflight_commits: dict[int, list[_PendingCommitItem]] = {}
        self._inflight_commit_req_ids: dict[int, tuple[str, ...]] = {}
        self._commit_worker_counts: dict[int, int] = {}
        self._expected_worker_count: int = max(
            1, int(getattr(vllm_config.parallel_config, "world_size", 1) or 1)
        )
        if config.has_nixl_dram_export_sibling:
            self.validate_nixl_dram_export()
        hf_cfg = getattr(
            vllm_config.model_config,
            "hf_text_config",
            getattr(vllm_config.model_config, "hf_config", None),
        )
        raw_topk = getattr(hf_cfg, "index_topk", None)
        index_topk = int(raw_topk) if isinstance(raw_topk, int) else None
        self.route_selector = RouteSelector(config, index_topk=index_topk)
        has_idx = any(g.role == OffloadGroupRole.INDEXER for g in self.offload_groups)
        has_prod = bool(has_idx or index_topk is not None)
        self._sparse_capable_gpu_groups: set[int] = {
            g.gpu_group_idx
            for g in self.offload_groups
            if config.enable_sparse_load
            and g.role == OffloadGroupRole.MAIN
            and (
                has_prod
                or any(lname in config.sparse_producer_map for lname in g.layer_specs)
            )
        }

    def _build_cpu_coordinator(self, cpu_groups: list[Any]) -> KVCacheCoordinator:
        max_len = int(self.vllm_config.model_config.max_model_len)
        max_if = int(
            getattr(self.vllm_config, "max_in_flight_tokens", max_len) or max_len
        )
        dcp = int(
            getattr(self.vllm_config.parallel_config, "decode_context_parallel_size", 1)
            or 1
        )
        lookahead = int(getattr(self.vllm_config, "num_hash_lookahead_tokens", 0) or 0)
        kw: dict[str, Any] = dict(
            max_model_len=max_len,
            max_in_flight_tokens=max_if,
            enable_kv_cache_events=False,
            dcp_world_size=dcp,
            scheduler_block_size=self.cpu_sched_block_size,
            hash_block_size=self.hash_block_size,
            num_hash_lookahead_tokens=lookahead,
        )
        if not self._has_prefix_lookup:
            return KVCacheCoordinatorNoPrefixCache(self.cpu_kv_cache_config, **kw)
        if len(cpu_groups) == 1 and cpu_groups[0].block_size == self.hash_block_size:
            return UnitaryKVCacheCoordinator(
                self.cpu_kv_cache_config, enable_caching=True, **kw
            )
        return HybridKVCacheCoordinator(
            self.cpu_kv_cache_config,
            enable_caching=True,
            allow_partial_hash_hits=False,
            **kw,
        )

    @property
    def num_export_blocks(self) -> int:
        return self.num_ddr_blocks + (1 if self._nixl_dram_export_bound else 0)

    def should_disable_gpu_caching(self) -> bool:
        return bool(
            self.config.any_layerwise_reuse
            or self.config.enable_sparse_load
            or self.config.has_nixl_dram_export_sibling
            or self._nixl_dram_export_bound
        )

    @staticmethod
    def _apply_disable_gpu_caching(kv_cache_manager: KVCacheManager) -> None:
        kv_cache_manager.enable_caching = False
        if hasattr(kv_cache_manager, "mamba_shared_prefix_checkpoint"):
            kv_cache_manager.mamba_shared_prefix_checkpoint = False
        coord = getattr(kv_cache_manager, "coordinator", None)
        if coord is not None:
            if hasattr(coord, "enable_caching"):
                coord.enable_caching = False
            if hasattr(coord, "enable_partial_hash_hits"):
                coord.enable_partial_hash_hits = False
            for mgr in getattr(coord, "single_type_managers", ()):
                mgr.enable_caching = False
                if hasattr(mgr, "has_prefill_checkpoint_blocks"):
                    mgr.has_prefill_checkpoint_blocks = False
                if hasattr(mgr, "keep_decode_resume_state"):
                    mgr.keep_decode_resume_state = False

    def _compute_max_supported_kv_tokens(self) -> int:
        max_len = int(getattr(self.vllm_config.model_config, "max_model_len", 0) or 0)
        sched_cfg = getattr(self.vllm_config, "scheduler_config", None)
        max_if = int(
            getattr(self.vllm_config, "max_in_flight_tokens", 0)
            or getattr(sched_cfg, "max_num_batched_tokens", 0)
            or max_len
            or 1
        )
        lo = 1
        hi = max(
            max_len,
            self.num_ddr_blocks * max(g.block_size for g in self.offload_groups),
        )
        best = 0
        while lo <= hi:
            mid = (lo + hi) // 2
            if (
                sum(
                    group_required_ddr_blocks(
                        self._cpu_groups[g.cpu_group_idx], mid, max_if
                    )
                    for g in self.offload_groups
                )
                <= self.num_ddr_blocks
            ):
                best, lo = mid, mid + 1
            else:
                hi = mid - 1
        return best

    def _enforce_request_ddr_bounds(self, request: Request) -> None:
        if not (
            self.config.strict_admission_backpressure
            and self.offload_groups
            and self._max_supported_kv_tokens is not None
        ):
            return
        max_kv = self._max_supported_kv_tokens
        base_toks = max(
            int(getattr(request, "num_tokens", 0) or 0),
            int(getattr(request, "num_prompt_tokens", 0) or 0),
        )
        if base_toks > max_kv:
            raise ValueError(
                f"Request {request.request_id!r} needs {base_toks} KV tokens "
                f"(> DDR limit {max_kv}, num_ddr_blocks={self.num_ddr_blocks})."
            )
        model_cfg = getattr(self.vllm_config, "model_config", None)
        if getattr(model_cfg, "runner_type", "generate") == "generate":
            cap = max(1, max_kv + 1 - base_toks)
            cur_max = getattr(request, "max_tokens", None)
            if isinstance(cur_max, int) and cur_max > cap:
                request.max_tokens = cap
            sp = getattr(request, "sampling_params", None)
            if sp is not None and int(getattr(sp, "min_tokens", 0) or 0) > cap:
                sp_copy = copy.copy(sp)
                sp_copy.min_tokens = cap
                request.sampling_params = sp_copy

    def _estimate_step_ddr_blocks(
        self,
        request: Request,
        num_new_tokens: int,
        num_new_computed: int = 0,
        num_ext_computed: int = 0,
    ) -> int:
        q_toks = int(num_new_tokens)
        if q_toks <= 0 or not self.offload_groups:
            return 0
        h_toks = (
            int(getattr(request, "num_computed_tokens", 0) or 0)
            + int(num_new_computed)
            + int(num_ext_computed)
        )
        state = self._req_states.get(request.request_id)
        if state is not None:
            if h_toks < state.tracked_tokens:
                self._trim_rewound_blocks(state, h_toks)
            self._prune_confirmed_frontier_snapshots(state, h_toks)
        in_flight = max(0, int(getattr(request, "num_in_flight_tokens", 0) or 0))
        max_len = int(
            getattr(self.vllm_config.model_config, "max_model_len", 0) or h_toks
        )
        evict_toks = max(0, min(h_toks, max_len) - in_flight)
        needed = 0
        for grp in self.offload_groups:
            c_id = grp.cpu_group_idx
            slot_map = state.blocks_by_cpu_group.get(c_id, {}) if state else {}
            cpu_grp = self._cpu_groups[c_id]
            params = cpu_grp.manager_config.params
            if isinstance(params, SlidingWindowManager.Params):
                keep_b0 = (
                    max(0, evict_toks - cpu_grp.sliding_window_reach) // grp.block_size
                )
            elif (
                isinstance(params, ChunkedLocalAttentionManager.Params)
                and (cs := int(params.attention_chunk_size)) > 0
            ):
                keep_b0 = (evict_toks // cs * cs) // grp.block_size
            else:
                keep_b0 = 0
            recyclable = sum(
                1
                for b_i, ent in slot_map.items()
                if b_i < keep_b0
                and ent.cpu_block.ref_cnt == 1
                and ent.cpu_block.block_id not in self._export_block_pin_counts
                and not self._is_slot_in_frontier_snapshot(
                    state, c_id, b_i, ent.cpu_block
                )
            )
            grp_need = 0
            for b_i in range(
                h_toks // grp.block_size, cdiv(h_toks + q_toks, grp.block_size)
            ):
                ent = slot_map.get(b_i)
                if ent is None or not self._can_extend_slot_in_place(
                    ent, grp.block_size, state, c_id, b_i
                ):
                    grp_need += 1
            needed += max(0, grp_need - recyclable)
        return needed

    def bind_kv_cache_manager(self, kv_cache_manager: KVCacheManager) -> None:
        self._kv_cache_manager = kv_cache_manager
        if self.should_disable_gpu_caching():
            kv_cache_manager.block_pool.enable_caching = False
            self._apply_disable_gpu_caching(kv_cache_manager)
        if id(kv_cache_manager) in self._wrapped_kv_managers:
            return
        self._wrapped_kv_managers.add(id(kv_cache_manager))

        orig_alloc = getattr(kv_cache_manager, "allocate_slots", None)
        if callable(orig_alloc):

            def _wrapped_allocate_slots(
                request: Request,
                num_new_tokens: int,
                num_new_computed_tokens: int = 0,
                new_computed_blocks: Any = None,
                num_lookahead_tokens: int = 0,
                num_external_computed_tokens: int = 0,
                *args: Any,
                **kwargs: Any,
            ) -> Any:
                self._ddr_blocked_on_pending_commits = False
                if not self._reconcile_pending_hit_for_alloc(
                    request, int(num_external_computed_tokens)
                ):
                    return None
                needed_ddr = 0
                prev_res = self._step_req_reserved_ddr.get(request.request_id, 0)
                if self.config.strict_admission_backpressure and self.offload_groups:
                    end_est = (
                        int(getattr(request, "num_computed_tokens", 0) or 0)
                        + int(num_new_computed_tokens)
                        + int(num_external_computed_tokens)
                        + max(0, int(num_new_tokens))
                    )
                    if bool(getattr(request, "abort_immediately", False)) or (
                        self._max_supported_kv_tokens is not None
                        and end_est > self._max_supported_kv_tokens
                    ):
                        self._release_pending_hit(request.request_id)
                        return None
                    needed_ddr = self._estimate_step_ddr_blocks(
                        request,
                        num_new_tokens,
                        num_new_computed_tokens,
                        num_external_computed_tokens,
                    )
                    if (
                        self._step_reserved_ddr_blocks - prev_res + needed_ddr
                        > self.cpu_block_pool.get_num_free_blocks()
                    ):
                        self._ddr_blocked_on_pending_commits = bool(
                            self._inflight_commits or self._active_export_leases
                        )
                        self._release_pending_hit(request.request_id)
                        return None
                res = orig_alloc(
                    request,
                    num_new_tokens,
                    num_new_computed_tokens,
                    new_computed_blocks,
                    num_lookahead_tokens,
                    num_external_computed_tokens,
                    *args,
                    **kwargs,
                )
                if res is None:
                    self._release_pending_hit(request.request_id)
                    return None
                if self.config.strict_admission_backpressure:
                    self._step_reserved_ddr_blocks += needed_ddr - prev_res
                    self._step_req_reserved_ddr[request.request_id] = needed_ddr
                return res

            kv_cache_manager.allocate_slots = _wrapped_allocate_slots  # type: ignore[method-assign]

        def _on_released(request: Request) -> None:
            if prev := self._step_req_reserved_ddr.pop(request.request_id, 0):
                self._step_reserved_ddr_blocks = max(
                    0, self._step_reserved_ddr_blocks - prev
                )
            is_fin = getattr(request, "is_finished", None)
            if not (callable(is_fin) and bool(is_fin())):
                self._release_pending_hit(request.request_id)
                if (st := self._req_states.get(request.request_id)) is not None:
                    self._trim_rewound_blocks(st, 0)
                    st.gpu_blocks_by_group.clear()
                    st.sparse_ext_ranges.clear()
                    st.pending_ext_start_tokens = st.pending_ext_end_tokens = 0

        for attr in ("free", "pop_blocks_for_free"):
            orig_fn = getattr(kv_cache_manager, attr, None)
            if callable(orig_fn):

                def _make_wrap(fn: Any) -> Any:
                    def _wrap(request: Request) -> Any:
                        out = fn(request)
                        _on_released(request)
                        return out

                    return _wrap

                setattr(kv_cache_manager, attr, _make_wrap(orig_fn))

    def _advance_block_generation(self, block_id: int) -> int:
        gen = self._block_generation.get(block_id, 0) + 1
        self._block_generation[block_id] = gen
        return gen

    def _alloc_fresh_cpu_block(self) -> tuple[KVCacheBlock, int]:
        blk = self.cpu_block_pool.get_new_blocks(1)[0]
        assert not blk.is_null and blk.block_id >= 1
        return blk, self._advance_block_generation(blk.block_id)

    def _release_pending_hit(self, req_id: str) -> None:
        if (pending := self._pending_hits.pop(req_id, None)) is not None:
            to_free = [b for g_blks in pending[0] for b in g_blks if not b.is_null]
            if to_free:
                self.cpu_block_pool.free_blocks(to_free)

    def _lookup_and_pin_hit(
        self,
        request: Request,
        local_computed: int,
        max_hit_len: int,
        avail_evictable: int | None,
    ) -> int:
        rem_hashes = request.block_hashes[local_computed // self.hash_block_size :]
        if not rem_hashes or max_hit_len < self.cpu_sched_block_size:
            return 0
        hit_blocks, hit_len, _ = self.cpu_coordinator.find_longest_cache_hit(
            rem_hashes, max_hit_len, num_request_tokens=request.num_tokens
        )
        if hit_len <= 0:
            return 0
        hit_lists = tuple(
            list(hit_blocks[g.cpu_group_idx])[: hit_len // g.block_size]
            if g.cpu_group_idx < len(hit_blocks)
            else []
            for g in self.offload_groups
        )
        if avail_evictable is not None:
            if avail_evictable < 0:
                return 0
            evict_ids = {
                b.block_id
                for g_blks in hit_lists
                for b in g_blks
                if not b.is_null and b.ref_cnt == 0
            }
            if len(evict_ids) > avail_evictable:
                if avail_evictable == 0:
                    return 0
                seen: set[int] = set()
                clipped = 0
                step_sz = self.cpu_sched_block_size
                for end_len in range(step_sz, hit_len + 1, step_sz):
                    prev_len = end_len - step_sz
                    step_ids = {
                        b.block_id
                        for g, g_blks in zip(self.offload_groups, hit_lists)
                        for b in g_blks[
                            prev_len // g.block_size : end_len // g.block_size
                        ]
                        if not b.is_null and b.ref_cnt == 0 and b.block_id not in seen
                    }
                    if len(seen) + len(step_ids) > avail_evictable:
                        break
                    seen.update(step_ids)
                    clipped = end_len
                if clipped < step_sz:
                    return 0
                if self._has_windowed_lookup:
                    return self._lookup_and_pin_hit(
                        request, local_computed, clipped, avail_evictable
                    )
                hit_len = clipped
                hit_lists = tuple(
                    g_blks[: hit_len // g.block_size]
                    for g, g_blks in zip(self.offload_groups, hit_lists)
                )

        pin_list = [b for g_blks in hit_lists for b in g_blks if not b.is_null]
        if not pin_list:
            return 0
        self.cpu_block_pool.touch(pin_list)
        self._pending_hits[request.request_id] = (hit_lists, hit_len, local_computed)
        return hit_len

    def _reconcile_pending_hit_for_alloc(
        self, request: Request, accepted_ext_tokens: int
    ) -> bool:
        req_id = request.request_id
        pending = self._pending_hits.get(req_id)
        if pending is None:
            return True
        if accepted_ext_tokens <= 0:
            self._release_pending_hit(req_id)
            return True
        hit_blocks_full, hit_len, local_computed = pending
        if accepted_ext_tokens >= hit_len:
            return True
        if (
            accepted_ext_tokens < self.cpu_sched_block_size
            or accepted_ext_tokens % self.cpu_sched_block_size != 0
        ):
            self._release_pending_hit(req_id)
            return False
        if self._has_windowed_lookup:
            self._release_pending_hit(req_id)
            avail = (
                self.cpu_block_pool.get_num_free_blocks()
                - self._step_reserved_ddr_blocks
                + self._step_req_reserved_ddr.get(req_id, 0)
                if self.config.strict_admission_backpressure
                else None
            )
            return (
                self._lookup_and_pin_hit(
                    request, local_computed, accepted_ext_tokens, avail
                )
                >= accepted_ext_tokens
            )

        trimmed: list[list[KVCacheBlock]] = []
        to_unpin: list[KVCacheBlock] = []
        has_kept = False
        for grp in self.offload_groups:
            c_idx = grp.cpu_group_idx
            grp_hits = (
                list(hit_blocks_full[c_idx]) if c_idx < len(hit_blocks_full) else []
            )
            keep_n = min(len(grp_hits), accepted_ext_tokens // grp.block_size)
            kept = grp_hits[:keep_n]
            has_kept = has_kept or any(not b.is_null for b in kept)
            to_unpin.extend(b for b in grp_hits[keep_n:] if not b.is_null)
            trimmed.append(kept)
        if to_unpin:
            self.cpu_block_pool.free_blocks(to_unpin)
        if has_kept:
            self._pending_hits[req_id] = (
                tuple(trimmed),
                accepted_ext_tokens,
                local_computed,
            )
            return True
        self._pending_hits.pop(req_id, None)
        return False

    def _request_wants_dram_export(self, request: Request) -> bool:
        if not self._nixl_dram_export_bound:
            return False
        params = getattr(request, "kv_transfer_params", None)
        return bool(isinstance(params, Mapping) and params.get("do_remote_decode"))

    def on_new_request(self, request: Request) -> None:
        self._enforce_request_ddr_bounds(request)
        if (state := self._req_states.get(request.request_id)) is None:
            self._req_states[request.request_id] = _ReqOffloadState(request=request)
        else:
            state.request = request

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int, bool]:
        self._release_pending_hit(request.request_id)
        if (
            bool(getattr(request, "skip_reading_external_kv", False))
            or self.sizing.has_unoffloaded_mamba
            or not self._has_prefix_lookup
            or num_computed_tokens % self.cpu_sched_block_size != 0
            or (
                num_computed_tokens > 0
                and self._chunked_local_alignment is not None
                and num_computed_tokens % self._chunked_local_alignment != 0
            )
        ):
            return 0, False
        avail = (
            self.cpu_block_pool.get_num_free_blocks() - self._step_reserved_ddr_blocks
            if self.config.strict_admission_backpressure
            else None
        )
        hit_len = self._lookup_and_pin_hit(
            request,
            num_computed_tokens,
            request.num_tokens - 1 - num_computed_tokens,
            avail,
        )
        return hit_len, False

    def update_state_after_alloc(
        self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int
    ) -> None:
        req_id = request.request_id
        if not self._reconcile_pending_hit_for_alloc(request, int(num_external_tokens)):
            raise RuntimeError(f"Unbacked windowed external KV hit for {req_id}.")
        pending = self._pending_hits.pop(req_id, None)
        state = self._req_states.setdefault(req_id, _ReqOffloadState(request=request))
        state.request = request
        state.gpu_blocks_by_group = [list(g) for g in blocks.get_block_ids()]

        eff_local = (
            pending[2] if pending is not None else int(request.num_computed_tokens)
        )
        if eff_local < state.tracked_tokens:
            self._trim_rewound_blocks(state, eff_local)
        if pending is None:
            return

        hit_blocks_full, _, local_computed = pending
        try:
            if num_external_tokens <= 0:
                return
            total_ext_end = local_computed + num_external_tokens
            for grp in self.offload_groups:
                c_idx, g_bs = grp.cpu_group_idx, grp.block_size
                grp_hits = (
                    hit_blocks_full[c_idx] if c_idx < len(hit_blocks_full) else []
                )
                needed = min(len(grp_hits), num_external_tokens // g_bs)
                base_logical = local_computed // g_bs
                if active := [b for b in grp_hits[:needed] if not b.is_null]:
                    self.cpu_block_pool.touch(active)
                slot_map = state.blocks_by_cpu_group.setdefault(c_idx, {})
                for off_i, cb in enumerate(grp_hits[:needed]):
                    if cb.is_null:
                        continue
                    l_idx = base_logical + off_i
                    if (old := slot_map.pop(l_idx, None)) and not old.cpu_block.is_null:
                        self._pin_or_free_displaced_slot(
                            state, c_idx, l_idx, old.cpu_block
                        )
                    slot_map[l_idx] = _BlockSlotEntry(
                        cb, self._block_generation.get(cb.block_id, 0), g_bs
                    )
                if (
                    not self.config.reload_chunk_history
                    and grp.gpu_group_idx in self._sparse_capable_gpu_groups
                    and needed > 0
                ):
                    state.sparse_ext_ranges[grp.gpu_group_idx] = (
                        base_logical,
                        base_logical + needed,
                    )
            state.pending_ext_start_tokens = local_computed
            state.pending_ext_end_tokens = total_ext_end
            state.tracked_tokens = max(state.tracked_tokens, total_ext_end)
            if self._request_wants_dram_export(state.request):
                self._record_frontier_snapshot(
                    state, total_ext_end, start_tokens=local_computed
                )
        finally:
            if unpin := [
                b for g_blks in hit_blocks_full for b in g_blks if not b.is_null
            ]:
                self.cpu_block_pool.free_blocks(unpin)

    def _sync_scheduled_gpu_blocks(
        self,
        req_id: str,
        state: _ReqOffloadState,
        fallback_blocks: Sequence[Sequence[int]] | None,
        *,
        append_only: bool = False,
    ) -> list[list[int]]:
        if self._kv_cache_manager is not None:
            mgr_blks = self._kv_cache_manager.get_block_ids(req_id)
            if any(mgr_blks):
                state.gpu_blocks_by_group = [list(g) for g in mgr_blks]
                return state.gpu_blocks_by_group
        if fallback_blocks is not None:
            if not append_only or not state.gpu_blocks_by_group:
                state.gpu_blocks_by_group = [list(g) for g in fallback_blocks]
            else:
                for g_i, extra in enumerate(fallback_blocks):
                    while len(state.gpu_blocks_by_group) <= g_i:
                        state.gpu_blocks_by_group.append([])
                    if extra:
                        state.gpu_blocks_by_group[g_i].extend(extra)
        return state.gpu_blocks_by_group

    def _rehome_or_free_cow_pins(
        self, state: _ReqOffloadState, pins: Sequence[KVCacheBlock]
    ) -> None:
        if not pins:
            return
        if not state.frontier_snapshots:
            self.cpu_block_pool.free_blocks(reversed(pins))
            return
        still_used = {
            id(b): f_surv
            for f_surv, (_, sm) in state.frontier_snapshots.items()
            for blks in sm.values()
            for b in blks
            if b is not None
        }
        to_free: list[KVCacheBlock] = []
        for b in pins:
            if (f_surv := still_used.get(id(b))) is not None:
                state.frontier_cow_pins.setdefault(f_surv, []).append(b)
            else:
                to_free.append(b)
        if to_free:
            self.cpu_block_pool.free_blocks(reversed(to_free))

    def _pin_or_free_displaced_slot(
        self, state: _ReqOffloadState, c_id: int, b_i: int, old_cb: KVCacheBlock
    ) -> None:
        if self._nixl_dram_export_bound and state.frontier_snapshots:
            for f_end, (_, s_map) in reversed(list(state.frontier_snapshots.items())):
                grp_snap = s_map.get(c_id, ())
                if b_i < len(grp_snap) and grp_snap[b_i] is old_cb:
                    state.frontier_cow_pins.setdefault(f_end, []).append(old_cb)
                    return
        self.cpu_block_pool.free_blocks([old_cb])

    def _record_frontier_snapshot(
        self,
        state: _ReqOffloadState,
        frontier_tokens: int,
        *,
        start_tokens: int | None = None,
    ) -> None:
        if frontier_tokens <= 0:
            return
        eff_start = (
            max(0, min(int(start_tokens), frontier_tokens))
            if start_tokens is not None
            else frontier_tokens
        )
        snap_by_grp: dict[int, list[KVCacheBlock | None]] = {}
        for grp in self.offload_groups:
            c_id = grp.cpu_group_idx
            slot_map = state.blocks_by_cpu_group.get(c_id, {})
            snap_by_grp[c_id] = [
                ent.cpu_block
                if (ent := slot_map.get(b_i)) is not None and not ent.cpu_block.is_null
                else None
                for b_i in range(cdiv(frontier_tokens, grp.block_size))
            ]
        state.frontier_snapshots.pop(frontier_tokens, None)
        state.frontier_snapshots[frontier_tokens] = (eff_start, snap_by_grp)
        p_cfg = getattr(self.vllm_config, "parallel_config", None)
        pp_sz = int(getattr(p_cfg, "pipeline_parallel_size", 1) or 1)
        max_conc = int(getattr(self.vllm_config, "max_concurrent_batches", 1) or 1)
        max_snaps = max(8, max_conc + 4, pp_sz + 4)
        while len(state.frontier_snapshots) > max_snaps:
            oldest_f = next(iter(state.frontier_snapshots))
            del state.frontier_snapshots[oldest_f]
            if pins := state.frontier_cow_pins.pop(oldest_f, None):
                self._rehome_or_free_cow_pins(state, pins)

    @staticmethod
    def _resolve_frontier_snapshot(
        state: _ReqOffloadState | None, confirmed_tokens: int
    ) -> dict[int, list[KVCacheBlock | None]] | None:
        if state is None or confirmed_tokens <= 0 or not state.frontier_snapshots:
            return None
        if (exact := state.frontier_snapshots.get(confirmed_tokens)) is not None:
            return exact[1]
        for end_toks in sorted(state.frontier_snapshots):
            if end_toks >= confirmed_tokens:
                start_toks, snap_by_grp = state.frontier_snapshots[end_toks]
                if start_toks <= confirmed_tokens <= end_toks:
                    return snap_by_grp
        return None

    def _release_frontier_snapshots(
        self, state: _ReqOffloadState, *, above_tokens: int = -1
    ) -> None:
        if above_tokens <= 0:
            state.frontier_snapshots.clear()
            all_pins = [b for pins in state.frontier_cow_pins.values() for b in pins]
            state.frontier_cow_pins.clear()
            if all_pins:
                self.cpu_block_pool.free_blocks(reversed(all_pins))
            return

        orphaned_pins: list[KVCacheBlock] = []
        rekeyed: list[
            tuple[int, dict[int, list[KVCacheBlock | None]], list[KVCacheBlock]]
        ] = []
        for f_end in [k for k in list(state.frontier_snapshots) if k > above_tokens]:
            start_t, snap_map = state.frontier_snapshots.pop(f_end)
            pins = state.frontier_cow_pins.pop(f_end, [])
            if start_t < above_tokens < f_end:
                trimmed = {
                    grp.cpu_group_idx: list(
                        snap_map.get(grp.cpu_group_idx, ())[
                            : cdiv(above_tokens, grp.block_size)
                        ]
                    )
                    for grp in self.offload_groups
                }
                rekeyed.append((start_t, trimmed, pins))
            else:
                orphaned_pins.extend(pins)
        for start_t, trimmed, pins in rekeyed:
            if above_tokens not in state.frontier_snapshots:
                state.frontier_snapshots[above_tokens] = (start_t, trimmed)
            orphaned_pins.extend(pins)
        if orphaned_pins:
            self._rehome_or_free_cow_pins(state, orphaned_pins)

    def _prune_confirmed_frontier_snapshots(
        self, state: _ReqOffloadState | None, h_toks: int
    ) -> None:
        if (
            state is None
            or not self._nixl_dram_export_bound
            or (not state.frontier_snapshots and not state.frontier_cow_pins)
        ):
            return
        cpu_confirmed = compute_confirmed_kv_frontier(state.request, base_tokens=h_toks)
        prune_upto = (
            min(cpu_confirmed, min(st for st, _ in state.pending_commits.values()))
            if state.pending_commits
            else cpu_confirmed
        )
        if prune_upto <= 0:
            return
        orphaned: list[KVCacheBlock] = []
        for f_toks in [k for k in list(state.frontier_snapshots) if k <= prune_upto]:
            del state.frontier_snapshots[f_toks]
            orphaned.extend(state.frontier_cow_pins.pop(f_toks, ()))
        for f_toks in [k for k in list(state.frontier_cow_pins) if k <= prune_upto]:
            orphaned.extend(state.frontier_cow_pins.pop(f_toks, ()))
        if orphaned:
            self._rehome_or_free_cow_pins(state, orphaned)

    def _trim_rewound_blocks(self, state: _ReqOffloadState, h_toks: int) -> None:
        if h_toks <= 0:
            state.pending_commits.clear()
        else:
            for cid in [
                k for k, (_, end_t) in state.pending_commits.items() if end_t > h_toks
            ]:
                del state.pending_commits[cid]
        self._release_frontier_snapshots(
            state, above_tokens=(-1 if h_toks <= 0 else h_toks)
        )
        state.last_export_synced_tokens = min(
            state.last_export_synced_tokens, max(0, h_toks)
        )
        for grp in self.offload_groups:
            slot_map = state.blocks_by_cpu_group.get(grp.cpu_group_idx)
            if not slot_map:
                continue
            g_bs = grp.block_size
            keep_full, rem = h_toks // g_bs, h_toks % g_bs
            to_drop: list[KVCacheBlock] = []
            for b_idx in list(slot_map.keys()):
                ent = slot_map[b_idx]
                if b_idx > keep_full or (b_idx == keep_full and rem == 0):
                    if ent.cpu_block.block_hash is None:
                        self._advance_block_generation(ent.cpu_block.block_id)
                    to_drop.append(ent.cpu_block)
                    del slot_map[b_idx]
                elif b_idx == keep_full and rem < ent.valid_tokens:
                    ent.valid_tokens = rem
                    if ent.cpu_block.block_hash is None:
                        ent.generation = self._advance_block_generation(
                            ent.cpu_block.block_id
                        )
            if to_drop:
                self.cpu_block_pool.free_blocks(to_drop)
            if grp.gpu_group_idx in state.sparse_ext_ranges:
                sp0, sp1 = state.sparse_ext_ranges[grp.gpu_group_idx]
                if keep_full <= sp0:
                    state.sparse_ext_ranges.pop(grp.gpu_group_idx, None)
                elif keep_full < sp1:
                    state.sparse_ext_ranges[grp.gpu_group_idx] = (sp0, keep_full)
        state.tracked_tokens = h_toks

    def _resolve_slot_hash(
        self, request: Request, grp: OffloadGroupLayout, b_i: int
    ) -> BlockHashWithGroupId | None:
        if not (self._has_prefix_lookup and grp.prefix_cacheable):
            return None
        req_hashes = getattr(request, "block_hashes", None)
        if not req_hashes:
            return None
        resolved = resolve_block_hashes(
            req_hashes, self.hash_block_size, grp.block_size
        )
        if b_i >= len(resolved):
            return None
        return make_block_hash_with_group_id(resolved[b_i], grp.cpu_group_idx)

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> LayerwiseOffloadMetadata:
        for stale_req_id in list(self._pending_hits):
            self._release_pending_hit(stale_req_id)
        self._step_reserved_ddr_blocks = 0
        self._step_req_reserved_ddr.clear()
        self._ddr_blocked_on_pending_commits = False
        if any(
            bool(toks)
            for toks in (scheduler_output.scheduled_spec_decode_tokens or {}).values()
        ):
            raise ValueError("Speculative decoding / MTP is unsupported.")
        self._step_seq += 1
        meta = LayerwiseOffloadMetadata(step_seq=self._step_seq)
        if not self.offload_groups:
            return meta

        num_sched = scheduler_output.num_scheduled_tokens
        scheduled: list[tuple[str, _ReqOffloadState, int, int]] = []

        for new_req in scheduler_output.scheduled_new_reqs:
            q_toks = int(num_sched.get(new_req.req_id, 0))
            state = self._req_states.get(new_req.req_id)
            if q_toks > 0 and state is not None:
                h_toks = int(new_req.num_computed_tokens)
                self._sync_scheduled_gpu_blocks(
                    new_req.req_id, state, new_req.block_ids, append_only=False
                )
                if h_toks < state.tracked_tokens:
                    self._trim_rewound_blocks(state, h_toks)
                self._prune_confirmed_frontier_snapshots(state, h_toks)
                scheduled.append((new_req.req_id, state, h_toks, q_toks))

        cached = scheduler_output.scheduled_cached_reqs
        for idx, req_id in enumerate(cached.req_ids):
            q_toks = int(num_sched.get(req_id, 0))
            state = self._req_states.get(req_id)
            if q_toks <= 0 or state is None:
                continue
            h_toks = int(cached.num_computed_tokens[idx])
            new_blks = (
                cached.new_block_ids[idx] if idx < len(cached.new_block_ids) else None
            )
            self._sync_scheduled_gpu_blocks(req_id, state, new_blks, append_only=True)
            if h_toks < state.tracked_tokens:
                self._trim_rewound_blocks(state, h_toks)
            self._prune_confirmed_frontier_snapshots(state, h_toks)
            scheduled.append((req_id, state, h_toks, q_toks))

        if not scheduled:
            return meta

        commit_items: list[_PendingCommitItem] = []
        req_commit_spans: list[tuple[str, _ReqOffloadState, int, int]] = []

        for req_id, state, h_toks, q_toks in scheduled:
            before_commits = len(commit_items)
            meta.scheduled_req_tokens[req_id] = (h_toks, q_toks)
            has_ext = state.pending_ext_end_tokens > state.pending_ext_start_tokens
            end_toks = h_toks + q_toks

            total_needed = 0
            for grp in self.offload_groups:
                g_id, c_id, g_bs = grp.gpu_group_idx, grp.cpu_group_idx, grp.block_size
                g_blks = (
                    state.gpu_blocks_by_group[g_id]
                    if g_id < len(state.gpu_blocks_by_group)
                    else []
                )
                slot_map = state.blocks_by_cpu_group.get(c_id)
                write_b0 = h_toks // g_bs
                if slot_map:
                    for b_i in list(slot_map):
                        if b_i < write_b0 and b_i < len(g_blks) and g_blks[b_i] == 0:
                            self._pin_or_free_displaced_slot(
                                state, c_id, b_i, slot_map.pop(b_i).cpu_block
                            )
                else:
                    slot_map = {}
                for b_i in range(write_b0, min(cdiv(end_toks, g_bs), len(g_blks))):
                    if g_blks[b_i] != 0 and (
                        (ent := slot_map.get(b_i)) is None
                        or not self._can_extend_slot_in_place(
                            ent, g_bs, state, c_id, b_i
                        )
                    ):
                        total_needed += 1

            can_save_req = True
            if total_needed > self.cpu_block_pool.get_num_free_blocks():
                if self.config.strict_admission_backpressure:
                    raise RuntimeError(
                        f"Host DDR pool exhausted for {req_id!r} (need {total_needed})."
                    )
                can_save_req = False

            for grp in self.offload_groups:
                g_id, c_id, g_bs = grp.gpu_group_idx, grp.cpu_group_idx, grp.block_size
                gpu_blocks = (
                    state.gpu_blocks_by_group[g_id]
                    if g_id < len(state.gpu_blocks_by_group)
                    else []
                )
                if not gpu_blocks:
                    continue
                slot_map = state.blocks_by_cpu_group.setdefault(c_id, {})

                load_plan = meta.group_loads.setdefault(g_id, GroupLoadPlan(g_id))
                span_start = len(load_plan.src_ddr_blocks)
                span_first_blk: int | None = None
                expected_pages = 0
                if self.config.reload_chunk_history and h_toks > 0:
                    full_blks = min(h_toks // g_bs, len(gpu_blocks))
                    span_first_blk, expected_pages = 0, full_blks
                    for b_i in range(full_blks):
                        g_blk, ent = gpu_blocks[b_i], slot_map.get(b_i)
                        if g_blk != 0 and ent is not None and ent.valid_tokens >= g_bs:
                            load_plan.src_ddr_blocks.append(ent.cpu_block.block_id - 1)
                            load_plan.dst_gpu_blocks.append(g_blk)
                    rem_toks = h_toks % g_bs
                    if rem_toks > 0 and full_blks < len(gpu_blocks):
                        g_tail, ent_tail = (
                            gpu_blocks[full_blks],
                            slot_map.get(full_blks),
                        )
                        if (
                            g_tail != 0
                            and ent_tail is not None
                            and ent_tail.valid_tokens >= rem_toks
                        ):
                            load_plan.partial_h2d_token_ranges.append(
                                (ent_tail.cpu_block.block_id - 1, g_tail, 0, rem_toks)
                            )
                elif has_ext:
                    b0 = state.pending_ext_start_tokens // g_bs
                    b1 = min(state.pending_ext_end_tokens // g_bs, len(gpu_blocks))
                    span_first_blk, expected_pages = b0, max(0, b1 - b0)
                    for b_i in range(b0, b1):
                        g_blk, ent = gpu_blocks[b_i], slot_map.get(b_i)
                        if g_blk != 0 and ent is not None:
                            load_plan.src_ddr_blocks.append(ent.cpu_block.block_id - 1)
                            load_plan.dst_gpu_blocks.append(g_blk)
                elif g_id in state.sparse_ext_ranges and h_toks > 0:
                    sp0, sp1 = state.sparse_ext_ranges[g_id]
                    b1 = min(sp1, h_toks // g_bs, len(gpu_blocks))
                    span_first_blk, expected_pages = sp0, max(0, b1 - sp0)
                    for b_i in range(sp0, b1):
                        g_blk, ent = gpu_blocks[b_i], slot_map.get(b_i)
                        if g_blk != 0 and ent is not None:
                            load_plan.src_ddr_blocks.append(ent.cpu_block.block_id - 1)
                            load_plan.dst_gpu_blocks.append(g_blk)

                added_pages = len(load_plan.src_ddr_blocks) - span_start
                if added_pages > 0 and span_first_blk is not None:
                    raw_prompt = getattr(state.request, "num_prompt_tokens", None)
                    mat_decode = bool(
                        not self.config.reload_chunk_history
                        and g_id in state.sparse_ext_ranges
                        and isinstance(raw_prompt, int)
                        and raw_prompt > 0
                        and h_toks >= raw_prompt
                    )
                    force_full = self.route_selector.should_force_full(
                        grp,
                        history_tokens=h_toks,
                        query_tokens=q_toks,
                        added_pages=added_pages,
                        expected_pages=expected_pages,
                        is_sparse_group=(g_id in self._sparse_capable_gpu_groups),
                        materialize_for_decode=mat_decode,
                    )
                    if (
                        force_full
                        and g_id in state.sparse_ext_ranges
                        and added_pages
                        == state.sparse_ext_ranges[g_id][1]
                        - state.sparse_ext_ranges[g_id][0]
                    ):
                        state.sparse_ext_ranges.pop(g_id, None)
                    load_plan.request_spans.append(
                        RequestLoadSpan(
                            req_id=req_id,
                            start_page=span_start,
                            end_page=span_start + added_pages,
                            history_tokens=h_toks,
                            query_tokens=q_toks,
                            force_full=force_full,
                            first_logical_block=span_first_blk,
                        )
                    )

                write_b0, write_b1 = (
                    h_toks // g_bs,
                    min(cdiv(end_toks, g_bs), len(gpu_blocks)),
                )
                if not can_save_req:
                    stale = [
                        stale_ent.cpu_block
                        for b_i in range(write_b0, write_b1)
                        if (stale_ent := slot_map.pop(b_i, None)) is not None
                    ]
                    if stale:
                        self.cpu_block_pool.free_blocks(reversed(stale))
                    continue
                if write_b1 <= write_b0:
                    continue

                save_plan = meta.group_saves.setdefault(g_id, GroupSavePlan(g_id))
                for b_i in range(write_b0, write_b1):
                    g_blk = gpu_blocks[b_i]
                    if g_blk == 0:
                        continue
                    new_valid = min(g_bs, end_toks - b_i * g_bs)
                    ent = slot_map.get(b_i)
                    prev_valid = 0
                    if ent is None:
                        cb, gen = self._alloc_fresh_cpu_block()
                        ent = slot_map[b_i] = _BlockSlotEntry(cb, gen, new_valid)
                    elif not self._can_extend_slot_in_place(
                        ent, g_bs, state, c_id, b_i
                    ):
                        old_cb = ent.cpu_block
                        cb, gen = self._alloc_fresh_cpu_block()
                        self._pin_or_free_displaced_slot(state, c_id, b_i, old_cb)
                        ent = slot_map[b_i] = _BlockSlotEntry(cb, gen, new_valid)
                    else:
                        prev_valid = min(ent.valid_tokens, max(0, h_toks - b_i * g_bs))
                        ent.valid_tokens = new_valid

                    ddr_slot = ent.cpu_block.block_id - 1
                    is_full = new_valid == g_bs
                    pub_hash: BlockHashWithGroupId | None = None
                    if is_full:
                        pub_hash = self._resolve_slot_hash(state.request, grp, b_i)
                    if prev_valid > 0 and all(
                        prev_valid % s.tokens_per_state == 0
                        for s in grp.layer_specs.values()
                    ):
                        if new_valid > prev_valid:
                            save_plan.partial_d2h_token_ranges.append(
                                (g_blk, ddr_slot, prev_valid, new_valid)
                            )
                    elif is_full:
                        save_plan.src_gpu_blocks.append(g_blk)
                        save_plan.dst_ddr_blocks.append(ddr_slot)
                    else:
                        save_plan.partial_d2h_token_ranges.append(
                            (g_blk, ddr_slot, 0, new_valid)
                        )

                    self.cpu_block_pool.touch([ent.cpu_block])
                    pin_key = (ent.cpu_block.block_id, ent.generation)
                    self._inflight_commit_pin_counts[pin_key] = (
                        self._inflight_commit_pin_counts.get(pin_key, 0) + 1
                    )
                    commit_items.append(
                        _PendingCommitItem(
                            req_id,
                            c_id,
                            b_i,
                            ent.cpu_block,
                            ent.generation,
                            is_full,
                            pub_hash,
                        )
                    )

            if len(commit_items) > before_commits:
                req_commit_spans.append((req_id, state, h_toks, end_toks))
            state.pending_ext_start_tokens = state.pending_ext_end_tokens = 0
            state.tracked_tokens = max(state.tracked_tokens, end_toks)
            if self._request_wants_dram_export(state.request):
                prompt_len = int(getattr(state.request, "num_prompt_tokens", 0) or 0)
                if prompt_len <= 0 or end_toks >= prompt_len:
                    if self.config.sync_d2h_on_dram_export:
                        meta.require_step_d2h_sync = True
                        state.last_export_synced_tokens = max(
                            state.last_export_synced_tokens, end_toks
                        )
                    if can_save_req:
                        snap_start = 0 if not state.frontier_snapshots else h_toks
                        self._record_frontier_snapshot(
                            state, end_toks, start_tokens=snap_start
                        )
            elif self.config.sync_d2h_on_step_end:
                state.last_export_synced_tokens = max(
                    state.last_export_synced_tokens, end_toks
                )

        meta.group_loads = {
            gid: p for gid, p in meta.group_loads.items() if not p.is_empty
        }
        meta.group_saves = {
            gid: p for gid, p in meta.group_saves.items() if not p.is_empty
        }

        if commit_items and meta.group_saves:
            cid = self._next_commit_id
            self._next_commit_id += 1
            for sp in meta.group_saves.values():
                sp.commit_id = cid
            self._inflight_commits[cid] = commit_items
            if req_commit_spans:
                self._inflight_commit_req_ids[cid] = tuple(
                    r_id for r_id, _, _, _ in req_commit_spans
                )
                for _, r_st, r_s, r_e in req_commit_spans:
                    r_st.pending_commits[cid] = (r_s, r_e)
        elif commit_items:
            self._unpin_commit_items(commit_items)

        return meta

    def validate_nixl_dram_export(self) -> None:
        self._nixl_dram_export_bound = True
        if not self.config.sync_d2h_on_dram_export:
            raise ValueError("DRAM export requires sync_d2h_on_dram_export=True.")
        if not self.config.strict_admission_backpressure:
            raise ValueError("DRAM export requires strict_admission_backpressure=True.")
        from vllm.distributed.kv_transfer.kv_checksum.checksum import (
            kv_checksum_enabled,
        )

        parent_ktc = getattr(self.vllm_config, "_parent_kv_transfer_config", None)
        if kv_checksum_enabled(self.vllm_config) or bool(
            getattr(parent_ktc, "enable_kv_checksum", False)
        ):
            raise ValueError("DRAM export is incompatible with VLLM_KV_CHECKSUM.")
        if self._kv_cache_manager is not None:
            self._kv_cache_manager.block_pool.enable_caching = False
            self._apply_disable_gpu_caching(self._kv_cache_manager)
        if self.sizing.has_unoffloaded_mamba:
            raise ValueError("DRAM export does not support unoffloaded Mamba state.")
        if missing := [
            gid
            for gid in self.gpu_kv_cache_config.transfer_group_ids
            if gid not in self.by_gpu_group
        ]:
            raise ValueError(
                f"DRAM export missing Host DDR backing for transfer groups {missing}."
            )

    def prepare_dram_export_blocks(
        self,
        request: Request,
        gpu_block_ids: tuple[list[int], ...],
    ) -> tuple[list[int], ...] | None:
        from vllm.v1.request import RequestStatus

        params = request.kv_transfer_params
        if (
            not params
            or not params.get("do_remote_decode")
            or request.status
            not in (
                RequestStatus.FINISHED_LENGTH_CAPPED,
                RequestStatus.FINISHED_STOPPED,
            )
        ):
            return None

        req_id = request.request_id
        self.release_dram_export_lease(req_id)
        state = self._req_states.get(req_id)
        confirmed = compute_confirmed_kv_frontier(request)
        live_if = _live_in_flight_tokens(request)
        has_non_null = any(any(b != 0 for b in grp) for grp in gpu_block_ids)
        if state is None and has_non_null and confirmed > 0:
            raise RuntimeError(
                f"Missing Host DDR state for exported request {req_id!r}."
            )
        if (
            state is not None
            and confirmed > 0
            and not self.config.sync_d2h_on_step_end
            and state.last_export_synced_tokens < confirmed
            and any(st < confirmed for st, _ in state.pending_commits.values())
        ):
            raise RuntimeError(
                f"Cannot export Host DDR blocks for {req_id!r} while D2H commits "
                "remain unsynchronized."
            )
        matched_snap = self._resolve_frontier_snapshot(state, confirmed)
        if live_if > 0 and state is not None and confirmed > 0 and matched_snap is None:
            raise RuntimeError(
                f"Cannot export {req_id!r} with {live_if} in-flight tokens without "
                f"a completed snapshot at frontier {confirmed}."
            )

        ddr_groups: list[list[int]] = []
        pinned: list[KVCacheBlock] = []
        for g_idx, g_blks in enumerate(gpu_block_ids):
            grp = self.by_gpu_group.get(g_idx)
            if grp is None:
                if g_idx in self.gpu_kv_cache_config.transfer_group_ids:
                    raise RuntimeError(
                        f"Transfer group {g_idx} missing in Host DDR arena."
                    )
                ddr_groups.append([])
                continue
            max_blks = cdiv(confirmed, grp.block_size) if confirmed > 0 else 0
            eff_blks = (
                g_blks[:max_blks]
                if (live_if > 0 or (confirmed > 0 and len(g_blks) > max_blks))
                else g_blks
            )
            snap_list = matched_snap.get(grp.cpu_group_idx) if matched_snap else None
            slot_map = (
                state.blocks_by_cpu_group.get(grp.cpu_group_idx, {})
                if state is not None
                else {}
            )
            translated: list[int] = []
            for b_idx, g_blk in enumerate(eff_blks):
                if g_blk == 0:
                    translated.append(0)
                    continue
                cb_opt = (
                    (snap_list[b_idx] if b_idx < len(snap_list) else None)
                    if snap_list is not None
                    else (
                        ent.cpu_block
                        if (ent := slot_map.get(b_idx)) is not None
                        else None
                    )
                )
                if cb_opt is None or cb_opt.is_null:
                    raise RuntimeError(
                        f"Missing Host DDR block for {req_id!r} group {g_idx} "
                        f"block {b_idx}."
                    )
                translated.append(cb_opt.block_id)
                pinned.append(cb_opt)
            ddr_groups.append(translated)

        if pinned:
            self.cpu_block_pool.touch(pinned)
            for cb in pinned:
                self._export_block_pin_counts[cb.block_id] = (
                    self._export_block_pin_counts.get(cb.block_id, 0) + 1
                )
            self._active_export_leases[req_id] = pinned
        return tuple(ddr_groups)

    def release_dram_export_lease(self, req_id: str) -> None:
        if not (pinned := self._active_export_leases.pop(req_id, None)):
            return
        for cb in pinned:
            rem = self._export_block_pin_counts.get(cb.block_id, 0) - 1
            if rem <= 0:
                self._export_block_pin_counts.pop(cb.block_id, None)
            else:
                self._export_block_pin_counts[cb.block_id] = rem
        self.cpu_block_pool.free_blocks(reversed(pinned))

    def _is_slot_in_frontier_snapshot(
        self,
        state: _ReqOffloadState | None,
        cpu_group_idx: int,
        b_i: int,
        cb: KVCacheBlock,
    ) -> bool:
        if (
            state is None
            or not self._nixl_dram_export_bound
            or not state.frontier_snapshots
        ):
            return False
        return any(
            b_i < len(grp_snap := s_map.get(cpu_group_idx, ())) and grp_snap[b_i] is cb
            for _, s_map in state.frontier_snapshots.values()
        )

    def _can_extend_slot_in_place(
        self,
        ent: _BlockSlotEntry,
        block_size: int,
        state: _ReqOffloadState | None = None,
        cpu_group_idx: int = 0,
        b_i: int = 0,
    ) -> bool:
        cb = ent.cpu_block
        if (
            cb.block_hash is not None
            or ent.valid_tokens >= block_size
            or cb.block_id in self._export_block_pin_counts
            or self._is_slot_in_frontier_snapshot(state, cpu_group_idx, b_i, cb)
        ):
            return False
        if cb.ref_cnt <= 1:
            return True
        own_pins = self._inflight_commit_pin_counts.get(
            (cb.block_id, ent.generation), 0
        )
        return own_pins > 0 and cb.ref_cnt == 1 + own_pins

    def _unpin_commit_items(self, items: Sequence[_PendingCommitItem]) -> None:
        to_unpin: list[KVCacheBlock] = []
        for item in items:
            pin_key = (item.cpu_block.block_id, item.generation)
            rem = self._inflight_commit_pin_counts.get(pin_key, 0) - 1
            if rem <= 0:
                self._inflight_commit_pin_counts.pop(pin_key, None)
            else:
                self._inflight_commit_pin_counts[pin_key] = rem
            to_unpin.append(item.cpu_block)
        if to_unpin:
            self.cpu_block_pool.free_blocks(to_unpin)

    def _backfill_inflight_hashes_for_req(self, req_id: str, request: Request) -> None:
        if not self._has_prefix_lookup or not self._inflight_commits:
            return
        for items in self._inflight_commits.values():
            for item in items:
                if (
                    item.req_id == req_id
                    and item.is_full
                    and item.publish_hash is None
                    and self._block_generation.get(item.cpu_block.block_id, -1)
                    == item.generation
                ):
                    item.publish_hash = self._resolve_slot_hash(
                        request,
                        self.offload_groups[item.cpu_group_idx],
                        item.logical_blk_idx,
                    )

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        self._ddr_blocked_on_pending_commits = False
        for req_id in connector_output.finished_sending or ():
            self.release_dram_export_lease(req_id)
        wmeta = connector_output.kv_connector_worker_meta
        if not isinstance(wmeta, LayerwiseOffloadWorkerMetadata):
            return
        for cid, count in wmeta.completed_commits.items():
            total = self._commit_worker_counts.get(cid, 0) + count
            if total >= self._expected_worker_count:
                self._commit_worker_counts.pop(cid, None)
                self._finalize_commit(cid)
            else:
                self._commit_worker_counts[cid] = total

    def _finalize_commit(self, commit_id: int) -> None:
        for r_id in self._inflight_commit_req_ids.pop(commit_id, ()):
            if (r_state := self._req_states.get(r_id)) is not None:
                r_state.pending_commits.pop(commit_id, None)
        items = self._inflight_commits.pop(commit_id, None)
        if not items:
            return
        for item in items:
            cb = item.cpu_block
            if (
                item.is_full
                and cb.block_hash is None
                and self._block_generation.get(cb.block_id, -1) == item.generation
            ):
                pub_hash = item.publish_hash
                if pub_hash is None and (st := self._req_states.get(item.req_id)):
                    pub_hash = self._resolve_slot_hash(
                        st.request,
                        self.offload_groups[item.cpu_group_idx],
                        item.logical_blk_idx,
                    )
                if pub_hash is not None:
                    self.cpu_block_pool._insert_block_hash(
                        pub_hash, cb, num_tokens=None
                    )
        self._unpin_commit_items(items)

    def request_finished(self, request: Request) -> tuple[bool, dict[str, Any] | None]:
        req_id = request.request_id
        if prev := self._step_req_reserved_ddr.pop(req_id, 0):
            self._step_reserved_ddr_blocks = max(
                0, self._step_reserved_ddr_blocks - prev
            )
        self._release_pending_hit(req_id)
        if (state := self._req_states.pop(req_id, None)) is not None:
            confirmed = compute_confirmed_kv_frontier(state.request)
            if confirmed < state.tracked_tokens:
                self._trim_rewound_blocks(state, confirmed)
            self._backfill_inflight_hashes_for_req(req_id, state.request)
            self._release_frontier_snapshots(state, above_tokens=-1)
            to_free = [
                ent.cpu_block
                for slot_map in state.blocks_by_cpu_group.values()
                for ent in slot_map.values()
            ]
            if to_free:
                self.cpu_block_pool.free_blocks(reversed(to_free))
        return False, None

    def has_pending_block_frees(self) -> bool:
        return bool(
            self._ddr_blocked_on_pending_commits
            and (self._inflight_commits or self._active_export_leases)
        )

    def has_pending_push_work(self) -> bool:
        return bool(self._inflight_commits)

    def reset_cache(self) -> bool:
        has_live = any(
            any(bool(m) for m in st.blocks_by_cpu_group.values())
            or bool(st.frontier_snapshots)
            or bool(st.frontier_cow_pins)
            for st in self._req_states.values()
        )
        if (
            self._export_block_pin_counts
            or self._active_export_leases
            or self._inflight_commits
            or self._pending_hits
            or has_live
        ):
            return False
        for st in self._req_states.values():
            st.tracked_tokens = 0
        return self.cpu_block_pool.reset_prefix_cache()
