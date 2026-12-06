# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared foundation scheduler planner for PrefillOffloadConnector."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.kv_cache_utils import resolve_kv_cache_block_sizes
from vllm.v1.kv_cache_interface import get_reusable_prefix_length
from vllm.v1.request import RequestStatus

from .base_config import BasePrefillOffloadConfig
from .ddr_pool import (
    DDRBlockPoolIndex,
    OffloadGroupRole,
    OffloadGroupSpec,
    inspect_offload_groups,
    resolve_num_ddr_blocks,
)
from .metadata import (
    GroupLoadPlan,
    GroupSavePlan,
    PrefillOffloadMetadata,
    PrefillOffloadWorkerMetadata,
    ReqGroupLoadSpan,
    ReqStepMeta,
)
from .pd_ddr_bridge import GroupDDRExport, RequestDDRExport, SchedulerDDRBridge

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks, KVCacheManager
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.outputs import KVConnectorOutput
    from vllm.v1.request import Request

logger = init_logger(__name__)


@dataclass(slots=True)
class _ReqTrackState:
    """In-flight scheduler tracking state for one request."""

    req_id: str
    request: Request | None = None
    gpu_block_ids_by_group: dict[int, list[int]] = field(default_factory=dict)
    # group_id -> {logical_block_idx: pinned_ddr_block_id}
    ddr_blocks_by_group: dict[int, dict[int, int]] = field(default_factory=dict)
    # group_id -> (logical_block_idx, pinned_scratch_ddr_block_id)
    partial_ddr_block_by_group: dict[int, tuple[int, int]] = field(default_factory=dict)
    # Tokens to load from external DDR prefix cache on the request's first step.
    pending_external_tokens: int = 0
    # Highest token boundary already scheduled for save/load per group.
    saved_tokens_by_group: dict[int, int] = field(default_factory=dict)
    # Optional module-extension per-request range state.
    ext_ranges_by_group: dict[int, tuple[int, int]] = field(default_factory=dict)
    # Per-group `(cache_sig, block_hashes)` cache.
    cached_group_hashes: dict[
        int, tuple[tuple[int, int, int, bytes | None], list[bytes]]
    ] = field(default_factory=dict)
    # Guards newly re-admitted requests in `update_state_after_alloc` against
    # same-step `preempted_req_ids` / `finished_req_ids` cleanup in
    # `build_connector_meta`.
    admitted_in_current_step: bool = False


@dataclass(slots=True)
class _LightweightTokenHolder:
    """Minimal Request stand-in when SchedulerOutput is built without Request."""

    request_id: str
    all_token_ids: list[int]
    cache_salt: str | None = None
    block_hashes: list[bytes] = field(default_factory=list)


class BasePrefillOffloadScheduler:
    """Shared foundation scheduler for DDR prefix caching, chunked offload & PD
    bridge.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        config: BasePrefillOffloadConfig,
    ) -> None:
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.config = config
        self.enable_prefix_caching = bool(config.enable_ddr_prefix_caching)
        self.num_hash_lookahead_tokens = int(
            getattr(vllm_config, "num_hash_lookahead_tokens", 0) or 0
        )

        shared_kv = config.resolve_kv_sharing_map(vllm_config)
        self.offload_groups, self.has_unoffloaded_stateful_groups = (
            inspect_offload_groups(kv_cache_config, shared_kv_layers=shared_kv)
        )
        self.groups_by_id: dict[int, OffloadGroupSpec] = {
            g.group_id: g for g in self.offload_groups
        }

        scheduler_bs, hash_bs = resolve_kv_cache_block_sizes(
            kv_cache_config, vllm_config
        )
        self.scheduler_block_size = scheduler_bs
        self.hash_block_size = hash_bs
        if self.offload_groups:
            group_lcm = math.lcm(*(g.block_size for g in self.offload_groups))
            self.alignment_tokens = math.lcm(self.scheduler_block_size, group_lcm)
        else:
            self.alignment_tokens = self.scheduler_block_size

        self.num_ddr_blocks = resolve_num_ddr_blocks(config, self.offload_groups)  # type: ignore[arg-type]
        self.ddr_index = DDRBlockPoolIndex(self.offload_groups, self.num_ddr_blocks)
        engine_id = getattr(vllm_config.kv_transfer_config, "engine_id", None) or "0"
        self.pd_bridge = SchedulerDDRBridge(
            self.ddr_index,
            engine_id=str(engine_id),
            max_held_requests=config.pd_bridge_max_held_requests,
        )
        self._gpu_block_pool: BlockPool | None = None
        self._tp_size = max(
            1, int(getattr(vllm_config.parallel_config, "tensor_parallel_size", 1))
        )
        self._pp_size = max(
            1, int(getattr(vllm_config.parallel_config, "pipeline_parallel_size", 1))
        )
        self._num_local_workers = self._tp_size * self._pp_size
        self._deferred_unpin_blocks: list[tuple[int, int]] = []
        self._reqs: dict[str, _ReqTrackState] = {}

        self._init_scheduler_extensions()

        logger.info(
            "PrefillOffloadScheduler initialized: groups=%d, num_ddr_blocks=%d, "
            "alignment_tokens=%d, reload_chunk_history=%s, strict_backpressure=%s",
            len(self.offload_groups),
            self.num_ddr_blocks,
            self.alignment_tokens,
            self.config.reload_chunk_history,
            self.config.strict_admission_backpressure,
        )

    # ---- Extension hooks overridden by feature module mixins ----

    def _init_scheduler_extensions(self) -> None:
        pass

    def _should_disable_gpu_caching(self) -> bool:
        return bool(self.config.enable_pd_ddr_bridge)

    def _should_include_max_tokens_in_reservation(self) -> bool:
        return bool(self.config.enable_pd_ddr_bridge)

    def _should_retain_tail_blocks(self) -> bool:
        return bool(
            self.config.reload_chunk_history or self.config.keep_tail_for_pd_handoff
        )

    def _should_save_every_step_tail(self, is_unfinished_chunk: bool) -> bool:
        return bool(
            (self.config.reload_chunk_history and is_unfinished_chunk)
            or self.config.keep_tail_for_pd_handoff
        )

    def _must_not_drop_on_exhaustion(self, is_unfinished_chunk: bool) -> bool:
        return bool(
            (self.config.reload_chunk_history and is_unfinished_chunk)
            or self.config.enable_pd_ddr_bridge
        )

    def _is_group_rotated(self, group_id: int) -> bool:
        del group_id
        return False

    def _must_never_drop_even_if_bypassed(
        self, group_id: int, is_unfinished_chunk: bool
    ) -> bool:
        return bool(
            (self.config.reload_chunk_history and is_unfinished_chunk)
            or self._is_group_rotated(group_id)
        )

    def _select_req_step_route_tag(self, h_toks: int, q_toks: int) -> str:
        del q_toks
        return "none" if h_toks <= 0 else "full_early"

    def _plan_extension_chunk_load(
        self,
        state: _ReqTrackState,
        group: OffloadGroupSpec,
        h_toks: int,
        gpu_blocks: list[int],
        req_ddr: dict[int, int],
        load_plan: GroupLoadPlan,
    ) -> tuple[int, int, int] | None:
        del state, group, h_toks, gpu_blocks, req_ddr, load_plan
        return None

    def _resolve_span_force_full(
        self,
        state: _ReqTrackState,
        group: OffloadGroupSpec,
        h_toks: int,
        q_toks: int,
        span_first_blk: int,
        added_pages: int,
        expected_span_pages: int,
    ) -> bool:
        del (
            state,
            group,
            h_toks,
            q_toks,
            span_first_blk,
            added_pages,
            expected_span_pages,
        )
        return True

    # ---- Core scheduler implementation ----

    def bind_gpu_block_pool(self, gpu_block_pool: BlockPool) -> None:
        self._gpu_block_pool = gpu_block_pool
        if self._should_disable_gpu_caching():
            gpu_block_pool.enable_caching = False

    def bind_kv_cache_manager(self, kv_cache_manager: KVCacheManager) -> None:
        """Bind `KVCacheManager` and disable GPU-local prefix caching when DDR owns
        dense state.
        """
        self.bind_gpu_block_pool(kv_cache_manager.block_pool)
        if self._should_disable_gpu_caching():
            kv_cache_manager.enable_caching = False
            if hasattr(kv_cache_manager, "mamba_shared_prefix_checkpoint"):
                kv_cache_manager.mamba_shared_prefix_checkpoint = False
            coordinator = getattr(kv_cache_manager, "coordinator", None)
            if coordinator is not None:
                if hasattr(coordinator, "enable_caching"):
                    coordinator.enable_caching = False
                if hasattr(coordinator, "enable_partial_hash_hits"):
                    coordinator.enable_partial_hash_hits = False
                for mgr in getattr(coordinator, "single_type_managers", ()):
                    mgr.enable_caching = False
                    if hasattr(mgr, "shared_prefix_checkpoint"):
                        mgr.shared_prefix_checkpoint = False
                    if hasattr(mgr, "keep_decode_resume_state"):
                        mgr.keep_decode_resume_state = False

    def _expected_request_tokens(self, request: Request) -> int:
        """Upper-bound total tokens `request` can hold in KV cache across its
        lifetime.
        """
        cur_toks = len(request.all_token_ids)
        if not self._should_include_max_tokens_in_reservation():
            return cur_toks
        max_tokens = getattr(request, "max_tokens", None)
        if max_tokens is None:
            sp = getattr(request, "sampling_params", None)
            max_tokens = getattr(sp, "max_tokens", None) if sp is not None else None
        num_prompt = getattr(request, "num_prompt_tokens", None)
        if num_prompt is None:
            prompt_ids = getattr(request, "prompt_token_ids", None)
            num_prompt = len(prompt_ids) if prompt_ids is not None else cur_toks
        if isinstance(max_tokens, int) and max_tokens > 1:
            return max(cur_toks, int(num_prompt) + int(max_tokens) - 1)
        return cur_toks

    def _drain_deferred_unpins(self) -> None:
        if not self._deferred_unpin_blocks:
            return
        for g_id, blk in self._deferred_unpin_blocks:
            self.ddr_index.get_allocator(g_id).invalidate_and_unpin(blk)
        self._deferred_unpin_blocks.clear()

    def get_loaded_kv_cache_group_ids(self) -> tuple[int, ...]:
        """Return prefix-cacheable offloaded group IDs restored by external hits."""
        return tuple(g.group_id for g in self.offload_groups if g.prefix_cacheable)

    def _compute_group_block_hashes(
        self,
        request: Request,
        group: OffloadGroupSpec,
        state: _ReqTrackState | None = None,
    ) -> list[bytes]:
        if not group.prefix_cacheable:
            return []

        g_bs = group.block_size
        tokens = request.all_token_ids
        total_tokens = len(tokens)
        hashable_tokens = max(0, total_tokens - self.num_hash_lookahead_tokens)
        num_full_blocks = hashable_tokens // g_bs
        if num_full_blocks <= 0:
            return []

        first_tok = int(tokens[0]) if total_tokens > 0 else -1
        last_tok = int(tokens[num_full_blocks * g_bs - 1])
        req_hashes = getattr(request, "block_hashes", None)
        has_engine_hasher = getattr(request, "_block_hasher", None) is not None
        aligned_ratio = (
            g_bs // self.hash_block_size if g_bs % self.hash_block_size == 0 else 0
        )
        req_hashes_len = len(req_hashes) if req_hashes is not None else 0
        tail_req_hash = (
            bytes(req_hashes[num_full_blocks * aligned_ratio - 1])  # type: ignore[index]
            if aligned_ratio > 0 and req_hashes_len >= num_full_blocks * aligned_ratio
            else None
        )
        cache_sig = (num_full_blocks, first_tok, last_tok, tail_req_hash)
        if state is not None:
            cached = state.cached_group_hashes.get(group.group_id)
            if cached is not None and cached[0] == cache_sig:
                return cached[1]

        if aligned_ratio > 0 and (
            has_engine_hasher or req_hashes_len >= num_full_blocks * aligned_ratio
        ):
            avail = min(num_full_blocks, req_hashes_len // aligned_ratio)
            out = [
                bytes(req_hashes[(blk_idx + 1) * aligned_ratio - 1])  # type: ignore[index]
                for blk_idx in range(avail)
            ]
            if state is not None and len(out) == num_full_blocks:
                state.cached_group_hashes[group.group_id] = (cache_sig, out)
            return out

        unit = self.hash_block_size if g_bs % self.hash_block_size == 0 else g_bs
        ratio = g_bs // unit
        salt = (getattr(request, "cache_salt", None) or "").encode("utf-8")
        lora_req = getattr(request, "lora_request", None)
        lora_id = (
            getattr(lora_req, "lora_int_id", None) if lora_req is not None else None
        )
        mm_feats = getattr(request, "mm_features", None) or ()
        mm_tag = "|".join(
            f"{getattr(f, 'identifier', '')}:"
            f"{getattr(getattr(f, 'mm_position', None), 'offset', '')}"
            for f in mm_feats
        ).encode("utf-8")
        seed_hdr = (
            b"prefill_offload_seed:"
            + salt
            + b"|lora:"
            + str(lora_id).encode("utf-8")
            + b"|mm:"
            + mm_tag
        )
        prev_digest = hashlib.sha256(seed_hdr).digest()
        out = []
        for unit_idx in range(num_full_blocks * ratio):
            start = unit_idx * unit
            end = start + unit
            h = hashlib.sha256(prev_digest)
            chunk_bytes = b",".join(
                int(tokens[pos]).to_bytes(8, "little", signed=True)
                for pos in range(start, end)
            )
            h.update(chunk_bytes)
            prev_digest = h.digest()
            if (unit_idx + 1) % ratio == 0:
                out.append(prev_digest)
        if state is not None and len(out) == num_full_blocks:
            state.cached_group_hashes[group.group_id] = (cache_sig, out)
        return out

    @staticmethod
    def _count_needed_unpinned_blocks(
        alloc: Any,
        block_indices: Any,
        hashes: list[bytes],
        claimed_unpinned_hashes: set[bytes],
        *,
        pinned_map: dict[int, int] | None = None,
        skip_block: int = -1,
    ) -> int:
        slots = 0
        for b in block_indices:
            if b == skip_block or (pinned_map is not None and b in pinned_map):
                continue
            if b < len(hashes):
                bh = hashes[b]
                existing = alloc.lookup_hash(bh)
                if existing is not None:
                    if alloc.pin_counts[existing] > 0 or bh in claimed_unpinned_hashes:
                        continue
                    claimed_unpinned_hashes.add(bh)
            slots += 1
        return slots

    def _estimate_swa_unpinned_slots(
        self,
        request: Request | None,
        group: OffloadGroupSpec,
        pinned_map: dict[int, int],
        has_partial_pin: bool,
        claimed_unpinned_hashes: set[bytes],
        *,
        state: _ReqTrackState | None = None,
        precomputed_hashes: list[bytes] | None = None,
    ) -> int:
        if request is None:
            return 0
        g_bs = group.block_size
        win = group.sliding_window or g_bs
        toks = self._expected_request_tokens(request)
        if toks <= 0:
            return 0
        alloc = self.ddr_index.get_allocator(group.group_id)
        if precomputed_hashes is not None:
            hashes = precomputed_hashes
        elif self.enable_prefix_caching and group.prefix_cacheable:
            hashes = self._compute_group_block_hashes(request, group, state=state)
        else:
            hashes = []
        retain_tail = self._should_retain_tail_blocks()

        candidate_blks: set[int] = set()
        if self.enable_prefix_caching and group.prefix_cacheable:
            for cp in range(self.alignment_tokens, toks + 1, self.alignment_tokens):
                candidate_blks.update(range(max(0, cp - win) // g_bs, cp // g_bs))
        live_floor = max(0, toks - win) // g_bs
        live_end = cdiv(toks, g_bs) if retain_tail else (toks // g_bs)
        candidate_blks.update(range(live_floor, live_end))

        return self._count_needed_unpinned_blocks(
            alloc,
            sorted(candidate_blks),
            hashes,
            claimed_unpinned_hashes,
            pinned_map=pinned_map,
            skip_block=(toks // g_bs) if has_partial_pin else -1,
        )

    def _check_admission_capacity(
        self,
        request: Request,
        local_gpu_tokens: int,
        *,
        candidate_hashes_by_group: dict[int, list[bytes]] | None = None,
    ) -> bool:
        if not self.config.strict_admission_backpressure:
            return True

        if self.config.enable_pd_ddr_bridge:
            in_flight_other = sum(
                1 for st in self._reqs.values() if st.req_id != request.request_id
            )
            if (
                self.pd_bridge.num_held_requests + in_flight_other + 1
                > self.pd_bridge.max_held_requests
            ):
                return False

        retain_tail = self._should_retain_tail_blocks()

        for group in self.offload_groups:
            if not group.prefix_cacheable and not retain_tail:
                continue
            g_id = group.group_id
            g_bs = group.block_size
            alloc = self.ddr_index.get_allocator(g_id)
            claimed_unpinned_hashes: set[bytes] = set()
            cand_pre = (
                candidate_hashes_by_group.get(g_id)
                if candidate_hashes_by_group is not None
                else None
            )

            if group.is_circular:
                needed_slots = 0
                if retain_tail:
                    for state in self._reqs.values():
                        if state.req_id == request.request_id:
                            continue
                        if 0 not in state.ddr_blocks_by_group.get(g_id, {}):
                            needed_slots += 1
                    needed_slots += 1
                if not alloc.can_allocate(needed_slots):
                    return False
                continue

            if group.role == OffloadGroupRole.SLIDING_WINDOW:
                needed_slots = 0
                for state in self._reqs.values():
                    if state.req_id == request.request_id:
                        continue
                    needed_slots += self._estimate_swa_unpinned_slots(
                        state.request,
                        group,
                        state.ddr_blocks_by_group.get(g_id, {}),
                        g_id in state.partial_ddr_block_by_group,
                        claimed_unpinned_hashes,
                        state=state,
                    )
                needed_slots += self._estimate_swa_unpinned_slots(
                    request,
                    group,
                    {},
                    False,
                    claimed_unpinned_hashes,
                    precomputed_hashes=cand_pre,
                )
                if not alloc.can_allocate(needed_slots):
                    return False
                continue

            needed_slots = 0
            for state in self._reqs.values():
                if state.req_id == request.request_id or state.request is None:
                    continue
                s_toks = self._expected_request_tokens(state.request)
                s_total_blks = cdiv(s_toks, g_bs) if retain_tail else (s_toks // g_bs)
                s_hashes = (
                    self._compute_group_block_hashes(state.request, group, state=state)
                    if self.enable_prefix_caching
                    else []
                )
                partial_entry = state.partial_ddr_block_by_group.get(g_id)
                needed_slots += self._count_needed_unpinned_blocks(
                    alloc,
                    range(s_total_blks),
                    s_hashes,
                    claimed_unpinned_hashes,
                    pinned_map=state.ddr_blocks_by_group.get(g_id, {}),
                    skip_block=partial_entry[0] if partial_entry is not None else -1,
                )

            r_toks = self._expected_request_tokens(request)
            r_total_blks = cdiv(r_toks, g_bs) if retain_tail else (r_toks // g_bs)
            if cand_pre is not None:
                r_hashes = cand_pre
            elif self.enable_prefix_caching:
                r_hashes = self._compute_group_block_hashes(request, group)
            else:
                r_hashes = []
            cand_start_blk = (
                0 if self.config.reload_chunk_history else (local_gpu_tokens // g_bs)
            )
            needed_slots += self._count_needed_unpinned_blocks(
                alloc,
                range(cand_start_blk, r_total_blks),
                r_hashes,
                claimed_unpinned_hashes,
            )

            if not alloc.can_allocate(needed_slots):
                return False

        return True

    def get_num_new_matched_tokens(
        self,
        request: Request,
        num_computed_tokens: int,
    ) -> tuple[int | None, bool]:
        """Pure, side-effect-free lookup of block-aligned external DDR prefix hits."""
        if not self.offload_groups:
            return 0, False

        if (
            num_computed_tokens % self.alignment_tokens != 0
            or self.has_unoffloaded_stateful_groups
            or not self.enable_prefix_caching
        ):
            if not self._check_admission_capacity(request, num_computed_tokens):
                return None, False
            return 0, False

        cacheable_groups = [g for g in self.offload_groups if g.prefix_cacheable]
        if not cacheable_groups:
            if not self._check_admission_capacity(request, num_computed_tokens):
                return None, False
            return 0, False

        reusable_limit = get_reusable_prefix_length(
            len(request.all_token_ids),
            self.num_hash_lookahead_tokens,
            alignment_tokens=self.alignment_tokens,
        )
        if reusable_limit <= num_computed_tokens:
            if not self._check_admission_capacity(request, num_computed_tokens):
                return None, False
            return 0, False

        hashes_by_group = {
            g.group_id: self._compute_group_block_hashes(request, g)
            for g in cacheable_groups
        }

        candidate_end = reusable_limit
        for group in cacheable_groups:
            if group.role == OffloadGroupRole.SLIDING_WINDOW:
                continue
            g_bs = group.block_size
            hashes = hashes_by_group[group.group_id]
            alloc = self.ddr_index.get_allocator(group.group_id)
            start_blk = num_computed_tokens // g_bs
            limit_blk = min(len(hashes), candidate_end // g_bs)
            matched_blk = start_blk
            while matched_blk < limit_blk:
                if alloc.lookup_hash(hashes[matched_blk]) is None:
                    break
                matched_blk += 1
            aligned_tokens = (
                (matched_blk * g_bs) // self.alignment_tokens
            ) * self.alignment_tokens
            candidate_end = min(candidate_end, aligned_tokens)
            if candidate_end <= num_computed_tokens:
                break

        swa_groups = [
            g for g in cacheable_groups if g.role == OffloadGroupRole.SLIDING_WINDOW
        ]
        while candidate_end > num_computed_tokens and swa_groups:
            all_swa_ok = True
            for group in swa_groups:
                g_bs = group.block_size
                win = group.sliding_window or g_bs
                hashes = hashes_by_group[group.group_id]
                alloc = self.ddr_index.get_allocator(group.group_id)
                tail_start_tok = max(num_computed_tokens, candidate_end - win)
                start_blk = tail_start_tok // g_bs
                end_blk = candidate_end // g_bs
                if end_blk > len(hashes) or any(
                    alloc.lookup_hash(hashes[b]) is None
                    for b in range(start_blk, end_blk)
                ):
                    all_swa_ok = False
                    break
            if all_swa_ok:
                break
            candidate_end -= self.alignment_tokens

        matched_ext = max(0, candidate_end - num_computed_tokens)
        if not self._check_admission_capacity(
            request,
            num_computed_tokens,
            candidate_hashes_by_group=hashes_by_group,
        ):
            return None, False
        return matched_ext, False

    def _get_or_create_req_state(
        self, req_id: str, request: Request | None = None
    ) -> _ReqTrackState:
        state = self._reqs.get(req_id)
        if state is None:
            state = _ReqTrackState(req_id=req_id, request=request)
            self._reqs[req_id] = state
        elif request is not None:
            state.request = request
        return state

    def update_state_after_alloc(
        self,
        request: Request,
        blocks: KVCacheBlocks,
        num_external_tokens: int,
    ) -> None:
        """Pin matched DDR blocks and register in-flight request reservation."""
        req_id = request.request_id
        if req_id in self._reqs:
            self._release_request_state(req_id)

        state = self._get_or_create_req_state(req_id, request)
        state.admitted_in_current_step = True

        raw_block_ids = blocks.get_block_ids()
        for group in self.offload_groups:
            if group.group_id < len(raw_block_ids):
                state.gpu_block_ids_by_group[group.group_id] = list(
                    raw_block_ids[group.group_id]
                )

        if num_external_tokens <= 0:
            state.pending_external_tokens = 0
            return

        state.pending_external_tokens = num_external_tokens
        reusable_limit = get_reusable_prefix_length(
            len(request.all_token_ids),
            self.num_hash_lookahead_tokens,
            alignment_tokens=1,
        )

        for group in self.offload_groups:
            if not group.prefix_cacheable:
                continue
            g_id = group.group_id
            g_bs = group.block_size
            hashes = self._compute_group_block_hashes(request, group, state=state)
            alloc = self.ddr_index.get_allocator(g_id)
            req_ddr = state.ddr_blocks_by_group.setdefault(g_id, {})
            limit_blk = min(len(hashes), reusable_limit // g_bs)

            for blk_idx in range(limit_blk):
                ddr_blk = alloc.lookup_hash(hashes[blk_idx])
                if ddr_blk is not None and blk_idx not in req_ddr:
                    alloc.pin_existing(ddr_blk)
                    req_ddr[blk_idx] = ddr_blk

    def _release_request_state(self, req_id: str) -> None:
        state = self._reqs.pop(req_id, None)
        if state is None:
            return
        for g_id, blk_map in state.ddr_blocks_by_group.items():
            alloc = self.ddr_index.get_allocator(g_id)
            for ddr_blk in blk_map.values():
                alloc.unpin(ddr_blk)
        state.ddr_blocks_by_group.clear()

        for g_id, (_, scratch_blk) in state.partial_ddr_block_by_group.items():
            alloc = self.ddr_index.get_allocator(g_id)
            alloc.invalidate_and_unpin(scratch_blk)
        state.partial_ddr_block_by_group.clear()
        state.ext_ranges_by_group.clear()
        state.cached_group_hashes.clear()

    def _retire_expired_swa_pins(
        self,
        state: _ReqTrackState,
        group: OffloadGroupSpec,
        window_floor_blk: int,
        keep_blks: set[int] | None = None,
    ) -> None:
        if group.role != OffloadGroupRole.SLIDING_WINDOW:
            return
        g_id = group.group_id
        alloc = self.ddr_index.get_allocator(g_id)
        req_ddr = state.ddr_blocks_by_group.get(g_id)
        if req_ddr:
            expired_keys = [
                b
                for b in req_ddr
                if b < window_floor_blk and (keep_blks is None or b not in keep_blks)
            ]
            for b in expired_keys:
                alloc.unpin(req_ddr.pop(b))
        partial_entry = state.partial_ddr_block_by_group.get(g_id)
        if (
            partial_entry is not None
            and partial_entry[0] < window_floor_blk
            and (keep_blks is None or partial_entry[0] not in keep_blks)
        ):
            alloc.invalidate_and_unpin(partial_entry[1])
            state.partial_ddr_block_by_group.pop(g_id, None)

    def _trim_tentative_external_pins(
        self,
        state: _ReqTrackState,
        group: OffloadGroupSpec,
        ext_start: int,
        ext_end: int,
    ) -> None:
        req_ddr = state.ddr_blocks_by_group.get(group.group_id)
        if not req_ddr:
            return
        g_bs = group.block_size
        alloc = self.ddr_index.get_allocator(group.group_id)

        if group.role == OffloadGroupRole.SLIDING_WINDOW:
            win = group.sliding_window or g_bs
            keep_start = max(ext_start, max(0, ext_end - win)) // g_bs
        elif self.config.reload_chunk_history:
            keep_start = 0
        else:
            keep_start = ext_start // g_bs
        keep_end = ext_end // g_bs

        drop_keys = [b for b in req_ddr if b < keep_start or b >= keep_end]
        for b in drop_keys:
            alloc.unpin(req_ddr.pop(b))

    def build_connector_meta(
        self, scheduler_output: SchedulerOutput
    ) -> PrefillOffloadMetadata:
        """Build per-step load and save plans across all offloaded groups."""
        self._drain_deferred_unpins()
        for req_id in scheduler_output.finished_req_ids:
            st = self._reqs.get(req_id)
            if st is not None and not st.admitted_in_current_step:
                self._release_request_state(req_id)
        if scheduler_output.preempted_req_ids:
            for req_id in scheduler_output.preempted_req_ids:
                st = self._reqs.get(req_id)
                if st is not None and not st.admitted_in_current_step:
                    self._release_request_state(req_id)

        meta = PrefillOffloadMetadata()
        if not self.offload_groups or not scheduler_output.num_scheduled_tokens:
            for st in self._reqs.values():
                st.admitted_in_current_step = False
            return meta

        block_state = scheduler_output.kv_connector_block_state
        scheduled_reqs: list[tuple[str, int, int]] = []

        for new_req in scheduler_output.scheduled_new_reqs:
            req_id = new_req.req_id
            q_toks = scheduler_output.num_scheduled_tokens.get(req_id, 0)
            if q_toks <= 0:
                continue
            state = self._get_or_create_req_state(req_id)
            resolved = (
                block_state.get_block_ids(req_id) if block_state is not None else None
            )
            src_blocks = resolved if resolved is not None else new_req.block_ids
            for group in self.offload_groups:
                if group.group_id < len(src_blocks):
                    state.gpu_block_ids_by_group[group.group_id] = list(
                        src_blocks[group.group_id]
                    )
            if state.request is None and new_req.prompt_token_ids is not None:
                state.request = _LightweightTokenHolder(
                    request_id=req_id,
                    all_token_ids=list(new_req.prompt_token_ids),
                )  # type: ignore[assignment]
            scheduled_reqs.append((req_id, new_req.num_computed_tokens, q_toks))

        cached = scheduler_output.scheduled_cached_reqs
        for idx, req_id in enumerate(cached.req_ids):
            q_toks = scheduler_output.num_scheduled_tokens.get(req_id, 0)
            if q_toks <= 0:
                continue
            state = self._get_or_create_req_state(req_id)
            resolved = (
                block_state.get_block_ids(req_id) if block_state is not None else None
            )
            if resolved is not None:
                for group in self.offload_groups:
                    if group.group_id < len(resolved):
                        state.gpu_block_ids_by_group[group.group_id] = list(
                            resolved[group.group_id]
                        )
            elif (
                idx < len(cached.new_block_ids)
                and cached.new_block_ids[idx] is not None
            ):
                appended = cached.new_block_ids[idx]
                assert appended is not None
                for group in self.offload_groups:
                    if group.group_id < len(appended):
                        cur = state.gpu_block_ids_by_group.setdefault(
                            group.group_id, []
                        )
                        cur.extend(appended[group.group_id])
            scheduled_reqs.append((req_id, cached.num_computed_tokens[idx], q_toks))

        for group in self.offload_groups:
            meta.group_loads[group.group_id] = GroupLoadPlan(group_id=group.group_id)
            meta.group_saves[group.group_id] = GroupSavePlan(group_id=group.group_id)

        for req_id, h_toks, q_toks in scheduled_reqs:
            state = self._reqs[req_id]
            is_ext_hit = state.pending_external_tokens > 0
            meta.reqs.append(
                ReqStepMeta(
                    req_id=req_id,
                    history_tokens=h_toks,
                    query_tokens=q_toks,
                    is_external_hit=is_ext_hit,
                    route_kind=self._select_req_step_route_tag(h_toks, q_toks),
                )
            )
            self._plan_request_transfers(state, h_toks, q_toks, meta)
            state.pending_external_tokens = 0
            state.admitted_in_current_step = False

        for st in self._reqs.values():
            st.admitted_in_current_step = False

        meta.group_loads = {
            gid: plan for gid, plan in meta.group_loads.items() if not plan.is_empty
        }
        meta.group_saves = {
            gid: plan for gid, plan in meta.group_saves.items() if not plan.is_empty
        }

        if meta.has_loads:
            scheduler_output.has_sync_kv_loads = True

        return meta

    def _handle_ddr_exhaustion(
        self,
        state: _ReqTrackState,
        group_id: int,
        detail: str,
        *,
        is_unfinished_chunk: bool,
    ) -> None:
        bypassed_admission = bool(
            state.request is not None
            and getattr(state.request, "skip_reading_external_kv", False)
        )
        never_drop = self._must_never_drop_even_if_bypassed(
            group_id, is_unfinished_chunk
        )
        must_not_drop = never_drop or (
            self._must_not_drop_on_exhaustion(is_unfinished_chunk)
            and not bypassed_admission
        )
        if never_drop or (self.config.strict_admission_backpressure and must_not_drop):
            raise RuntimeError(
                f"DDR pool exhausted under strict_admission_backpressure / "
                f"layerwise room reuse for req={state.req_id}, group={group_id} "
                f"({detail})."
            )
        logger.warning(
            "DDR pool full (all blocks pinned); skipping cache save for "
            "req=%s group=%d (%s)",
            state.req_id,
            group_id,
            detail,
        )

    def _plan_request_transfers(
        self,
        state: _ReqTrackState,
        h_toks: int,
        q_toks: int,
        meta: PrefillOffloadMetadata,
    ) -> None:
        new_total = h_toks + q_toks
        total_req_tokens = (
            len(state.request.all_token_ids) if state.request is not None else new_total
        )
        is_unfinished_chunk = new_total < total_req_tokens
        retain_tail = self._should_retain_tail_blocks()
        save_every_tail = self._should_save_every_step_tail(is_unfinished_chunk)
        use_tp_shared_cow = self._tp_size > 1 and self.config.share_tp_replicated_ddr

        for group in self.offload_groups:
            if not group.prefix_cacheable and not retain_tail:
                continue

            g_id = group.group_id
            g_bs = group.block_size
            load_plan = meta.group_loads[g_id]
            gpu_blocks = state.gpu_block_ids_by_group.get(g_id, [])
            if not gpu_blocks:
                load_plan.req_spans.append(
                    ReqGroupLoadSpan(
                        req_id=state.req_id,
                        query_tokens=q_toks,
                        history_tokens=0,
                        first_logical_block=0,
                        page_offset=len(load_plan.src_ddr_blocks),
                        num_pages=0,
                        force_full_load=False,
                    )
                )
                continue

            save_plan = meta.group_saves[g_id]
            alloc = self.ddr_index.get_allocator(g_id)
            req_ddr = state.ddr_blocks_by_group.setdefault(g_id, {})

            if group.is_circular:
                page_start_idx = len(load_plan.src_ddr_blocks)
                gpu_blk = gpu_blocks[0]
                if (
                    self.config.reload_chunk_history
                    and h_toks > 0
                    and state.pending_external_tokens == 0
                    and gpu_blk != 0
                ):
                    if 0 in req_ddr:
                        load_plan.src_ddr_blocks.append(req_ddr[0])
                        load_plan.dst_gpu_blocks.append(gpu_blk)
                    elif self._is_group_rotated(g_id):
                        raise RuntimeError(
                            "Missing circular DDR backing block for rotated "
                            f"group={g_id}, "
                            f"req={state.req_id}; refusing to compute over overwritten "
                            "HBM."
                        )
                added_pages = len(load_plan.src_ddr_blocks) - page_start_idx
                load_plan.req_spans.append(
                    ReqGroupLoadSpan(
                        req_id=state.req_id,
                        query_tokens=q_toks,
                        history_tokens=h_toks if added_pages > 0 else 0,
                        first_logical_block=0,
                        page_offset=page_start_idx,
                        num_pages=added_pages,
                        force_full_load=True,
                    )
                )
                if save_every_tail and gpu_blk != 0:
                    ddr_blk = req_ddr.get(0)
                    if (
                        ddr_blk is not None
                        and use_tp_shared_cow
                        and group.tp_replicated
                        and ddr_blk in load_plan.src_ddr_blocks
                    ):
                        cow_blk = alloc.acquire_scratch()
                        if cow_blk is not None:
                            self._deferred_unpin_blocks.append((g_id, ddr_blk))
                            ddr_blk = cow_blk
                            req_ddr[0] = cow_blk
                    if ddr_blk is None:
                        ddr_blk = alloc.acquire_scratch()
                        if ddr_blk is None:
                            self._handle_ddr_exhaustion(
                                state,
                                g_id,
                                "circular_ring_block=0",
                                is_unfinished_chunk=is_unfinished_chunk,
                            )
                        else:
                            req_ddr[0] = ddr_blk
                    if ddr_blk is not None:
                        save_plan.src_gpu_blocks.append(gpu_blk)
                        save_plan.dst_ddr_blocks.append(ddr_blk)
                state.saved_tokens_by_group[g_id] = new_total
                continue

            # ---- 1. Plan H2D Loads ----
            page_start_idx = len(load_plan.src_ddr_blocks)
            span_first_blk = 0
            expected_span_pages = 0
            span_hist_tokens = h_toks

            if state.pending_external_tokens > 0 and group.prefix_cacheable:
                ext_start = max(0, h_toks - state.pending_external_tokens)
                ext_end = h_toks
                self._trim_tentative_external_pins(state, group, ext_start, ext_end)
                if group.role == OffloadGroupRole.SLIDING_WINDOW:
                    win = group.sliding_window or g_bs
                    load_start_blk = max(ext_start, max(0, ext_end - win)) // g_bs
                else:
                    load_start_blk = ext_start // g_bs
                load_end_blk = min(ext_end // g_bs, len(gpu_blocks))
                span_first_blk = load_start_blk
                expected_span_pages = max(0, load_end_blk - load_start_blk)

                for b in range(load_start_blk, load_end_blk):
                    gpu_blk = gpu_blocks[b]
                    ddr_blk = req_ddr.get(b)
                    if gpu_blk != 0 and ddr_blk is not None:
                        load_plan.src_ddr_blocks.append(ddr_blk)
                        load_plan.dst_gpu_blocks.append(gpu_blk)
            elif self.config.reload_chunk_history and h_toks > 0:
                full_hist_blocks = h_toks // g_bs
                rem_hist_tokens = h_toks % g_bs
                if group.role == OffloadGroupRole.SLIDING_WINDOW:
                    win = group.sliding_window or g_bs
                    load_start_blk = max(0, h_toks - win) // g_bs
                else:
                    load_start_blk = 0
                eff_end_blk = min(full_hist_blocks, len(gpu_blocks))
                span_first_blk = load_start_blk
                expected_span_pages = max(0, eff_end_blk - load_start_blk)

                for b in range(load_start_blk, eff_end_blk):
                    gpu_blk = gpu_blocks[b]
                    ddr_blk = req_ddr.get(b)
                    if gpu_blk != 0 and ddr_blk is not None:
                        load_plan.src_ddr_blocks.append(ddr_blk)
                        load_plan.dst_gpu_blocks.append(gpu_blk)
                    elif gpu_blk != 0 and self._is_group_rotated(g_id):
                        raise RuntimeError(
                            f"Missing DDR backing block {b} for rotated group={g_id}, "
                            f"req={state.req_id}; refusing to compute over overwritten "
                            "HBM."
                        )

                if rem_hist_tokens > 0 and full_hist_blocks < len(gpu_blocks):
                    gpu_blk = gpu_blocks[full_hist_blocks]
                    partial_entry = state.partial_ddr_block_by_group.get(g_id)
                    partial_ddr_blk: int | None = None
                    if (
                        partial_entry is not None
                        and partial_entry[0] == full_hist_blocks
                    ):
                        partial_ddr_blk = partial_entry[1]
                    elif full_hist_blocks in req_ddr:
                        partial_ddr_blk = req_ddr[full_hist_blocks]

                    if gpu_blk != 0 and partial_ddr_blk is not None:
                        load_plan.partial_src_ddr_blocks.append(partial_ddr_blk)
                        load_plan.partial_dst_gpu_blocks.append(gpu_blk)
                        load_plan.partial_valid_tokens.append(rem_hist_tokens)
                    elif gpu_blk != 0 and self._is_group_rotated(g_id):
                        raise RuntimeError(
                            f"Missing partial DDR backing block {full_hist_blocks} for "
                            "rotated "
                            f"group={g_id}, req={state.req_id}; refusing to compute "
                            "over overwritten HBM."
                        )
            elif h_toks > 0:
                ext_res = self._plan_extension_chunk_load(
                    state, group, h_toks, gpu_blocks, req_ddr, load_plan
                )
                if ext_res is not None:
                    span_first_blk, expected_span_pages, span_hist_tokens = ext_res

            added_pages = len(load_plan.src_ddr_blocks) - page_start_idx
            force_full = self._resolve_span_force_full(
                state,
                group,
                h_toks,
                q_toks,
                span_first_blk,
                added_pages,
                expected_span_pages,
            )

            load_plan.req_spans.append(
                ReqGroupLoadSpan(
                    req_id=state.req_id,
                    query_tokens=q_toks,
                    history_tokens=span_hist_tokens if added_pages > 0 else 0,
                    first_logical_block=span_first_blk,
                    page_offset=page_start_idx,
                    num_pages=added_pages,
                    force_full_load=force_full,
                )
            )

            # ---- 2. Plan D2H Saves ----
            hashes = (
                self._compute_group_block_hashes(state.request, group, state=state)
                if (state.request is not None and group.prefix_cacheable)
                else []
            )
            default_prev_toks = 0 if self.config.reload_chunk_history else h_toks
            if (
                state.pending_external_tokens > 0
                and not self.config.reload_chunk_history
            ):
                default_prev_toks = h_toks
            elif (
                self.config.enable_pd_ddr_bridge
                and state.pending_external_tokens == 0
                and not self.config.reload_chunk_history
            ):
                default_prev_toks = 0
            prev_saved_toks = state.saved_tokens_by_group.get(g_id, default_prev_toks)
            save_start_blk = prev_saved_toks // g_bs
            new_full_blocks = new_total // g_bs
            tail_tokens = new_total % g_bs

            if group.role == OffloadGroupRole.SLIDING_WINDOW:
                win = group.sliding_window or g_bs
                live_floor_blk = max(0, new_total - win) // g_bs
                swa_blk_set: set[int] = set()
                if self.enable_prefix_caching and group.prefix_cacheable:
                    first_cp = (
                        (prev_saved_toks // self.alignment_tokens) + 1
                    ) * self.alignment_tokens
                    for cp in range(first_cp, new_total + 1, self.alignment_tokens):
                        cp_start = max(0, cp - win) // g_bs
                        cp_end = min(cp // g_bs, len(gpu_blocks))
                        swa_blk_set.update(range(cp_start, cp_end))
                if is_unfinished_chunk or save_every_tail:
                    swa_blk_set.update(
                        range(
                            max(save_start_blk, live_floor_blk),
                            min(new_full_blocks, len(gpu_blocks)),
                        )
                    )
                self._retire_expired_swa_pins(
                    state, group, live_floor_blk, keep_blks=swa_blk_set
                )
                blocks_to_save = sorted(swa_blk_set)
            else:
                blocks_to_save = list(
                    range(save_start_blk, min(new_full_blocks, len(gpu_blocks)))
                )

            loaded_partial_ddr = set(load_plan.partial_src_ddr_blocks)

            for b in blocks_to_save:
                gpu_blk = gpu_blocks[b]
                if gpu_blk == 0 or b in req_ddr:
                    continue

                partial_entry = state.partial_ddr_block_by_group.get(g_id)
                if partial_entry is not None and partial_entry[0] == b:
                    _, scratch_blk = state.partial_ddr_block_by_group.pop(g_id)
                    if (
                        use_tp_shared_cow
                        and group.tp_replicated
                        and scratch_blk in loaded_partial_ddr
                    ):
                        cow_blk = alloc.acquire_scratch()
                        if cow_blk is not None:
                            self._deferred_unpin_blocks.append((g_id, scratch_blk))
                            scratch_blk = cow_blk
                    if (
                        b < len(hashes)
                        and self.enable_prefix_caching
                        and group.prefix_cacheable
                    ):
                        alloc.promote_scratch_to_hashed(scratch_blk, hashes[b])
                    req_ddr[b] = scratch_blk
                    save_plan.src_gpu_blocks.append(gpu_blk)
                    save_plan.dst_ddr_blocks.append(scratch_blk)
                    save_plan.merged_boundary_count += 1
                    continue

                if (
                    b < len(hashes)
                    and self.enable_prefix_caching
                    and group.prefix_cacheable
                ):
                    ddr_blk, already_cached = alloc.acquire_hashed(hashes[b])
                else:
                    ddr_blk = alloc.acquire_scratch()
                    already_cached = False

                if ddr_blk is None:
                    self._handle_ddr_exhaustion(
                        state,
                        g_id,
                        f"block={b}",
                        is_unfinished_chunk=is_unfinished_chunk,
                    )
                    break

                req_ddr[b] = ddr_blk
                if not already_cached:
                    save_plan.src_gpu_blocks.append(gpu_blk)
                    save_plan.dst_ddr_blocks.append(ddr_blk)

            save_partial_tail = tail_tokens > 0 and save_every_tail
            if save_partial_tail and new_full_blocks < len(gpu_blocks):
                gpu_blk = gpu_blocks[new_full_blocks]
                if gpu_blk != 0:
                    partial_entry = state.partial_ddr_block_by_group.get(g_id)
                    if (
                        partial_entry is not None
                        and partial_entry[0] == new_full_blocks
                    ):
                        scratch_blk = partial_entry[1]
                        if (
                            use_tp_shared_cow
                            and group.tp_replicated
                            and scratch_blk in loaded_partial_ddr
                        ):
                            cow_blk = alloc.acquire_scratch()
                            if cow_blk is not None:
                                self._deferred_unpin_blocks.append((g_id, scratch_blk))
                                scratch_blk = cow_blk
                                state.partial_ddr_block_by_group[g_id] = (
                                    new_full_blocks,
                                    scratch_blk,
                                )
                    else:
                        if partial_entry is not None:
                            alloc.invalidate_and_unpin(partial_entry[1])
                            state.partial_ddr_block_by_group.pop(g_id, None)
                        scratch_blk_opt = alloc.acquire_scratch()
                        if scratch_blk_opt is None:
                            self._handle_ddr_exhaustion(
                                state,
                                g_id,
                                f"partial_block={new_full_blocks}",
                                is_unfinished_chunk=is_unfinished_chunk,
                            )
                            scratch_blk = -1
                        else:
                            scratch_blk = scratch_blk_opt
                            state.partial_ddr_block_by_group[g_id] = (
                                new_full_blocks,
                                scratch_blk,
                            )

                    if scratch_blk >= 0:
                        save_plan.partial_src_gpu_blocks.append(gpu_blk)
                        save_plan.partial_dst_ddr_blocks.append(scratch_blk)
                        save_plan.partial_valid_tokens.append(tail_tokens)

            state.saved_tokens_by_group[g_id] = max(prev_saved_toks, new_total)

    @staticmethod
    def _should_export_request_for_pd(request: Request) -> bool:
        status = getattr(request, "status", None)
        if status in (
            RequestStatus.FINISHED_ABORTED,
            RequestStatus.FINISHED_ERROR,
            RequestStatus.FINISHED_IGNORED,
        ):
            return False
        req_xfer = getattr(request, "kv_transfer_params", None)
        return not (
            isinstance(req_xfer, dict) and req_xfer.get("do_remote_decode") is False
        )

    def _export_and_hold_request_for_pd(
        self, request: Request
    ) -> dict[str, Any] | None:
        """Transfer pin ownership of `request`'s DDR blocks into
        `SchedulerDDRBridge`.
        """
        req_id = request.request_id
        state = self._reqs.get(req_id)
        if state is None:
            existing = self.pd_bridge.get_held_export(req_id)
            return existing.to_kv_transfer_params() if existing is not None else None

        saved_vals = list(state.saved_tokens_by_group.values())
        num_comp = getattr(request, "num_computed_tokens", None)
        fallback_toks = (
            min(len(request.all_token_ids), int(num_comp))
            if isinstance(num_comp, int) and num_comp > 0
            else len(request.all_token_ids)
        )
        total_saved = max(saved_vals) if saved_vals else fallback_toks
        if total_saved <= 0:
            self._release_request_state(req_id)
            return None

        for group in self.offload_groups:
            if group.is_circular or group.role == OffloadGroupRole.SLIDING_WINDOW:
                continue
            gid = group.group_id
            g_saved = state.saved_tokens_by_group.get(gid, total_saved)
            blk_map = state.ddr_blocks_by_group.get(gid, {})
            partial_entry = state.partial_ddr_block_by_group.get(gid)
            need_full = g_saved // group.block_size
            need_rem = g_saved % group.block_size
            missing_full = any(b not in blk_map for b in range(need_full))
            missing_tail = need_rem > 0 and (
                partial_entry is None or partial_entry[0] != need_full
            )
            if missing_full or missing_tail:
                logger.warning(
                    "Refusing incomplete PD DDR export for req=%s group=%d "
                    "(g_saved=%d, full_blocks=%d/%d, has_tail=%s).",
                    req_id,
                    gid,
                    g_saved,
                    len(blk_map),
                    need_full,
                    not missing_tail,
                )
                self._release_request_state(req_id)
                return None

        for group in self.offload_groups:
            if group.role == OffloadGroupRole.SLIDING_WINDOW and not group.is_circular:
                g_saved = state.saved_tokens_by_group.get(group.group_id, total_saved)
                win = group.sliding_window or group.block_size
                live_floor_blk = max(0, g_saved - win) // group.block_size
                self._retire_expired_swa_pins(state, group, live_floor_blk)

        self._reqs.pop(req_id, None)
        groups_export: dict[int, GroupDDRExport] = {}
        pinned_by_group: dict[int, list[int]] = {}
        scratch_by_group: dict[int, list[int]] = {}

        for group in self.offload_groups:
            gid = group.group_id
            g_saved = state.saved_tokens_by_group.get(gid, total_saved)
            blk_map = state.ddr_blocks_by_group.get(gid, {})
            partial_entry = state.partial_ddr_block_by_group.get(gid)
            if not blk_map and partial_entry is None:
                continue

            ordered_pairs = tuple(sorted(blk_map.items()))
            if ordered_pairs:
                pinned_by_group[gid] = [db for _, db in ordered_pairs]

            p_lb: int | None = None
            p_db: int | None = None
            p_toks = 0
            if partial_entry is not None:
                p_lb, p_db = partial_entry
                p_toks = max(
                    0, min(group.block_size, g_saved - p_lb * group.block_size)
                )
                scratch_by_group[gid] = [p_db]

            groups_export[gid] = GroupDDRExport(
                group_id=gid,
                role=group.role.value,
                block_size=group.block_size,
                is_circular=group.is_circular,
                sliding_window=group.sliding_window,
                logical_to_ddr_blocks=ordered_pairs,
                partial_logical_block=p_lb,
                partial_ddr_block=p_db,
                partial_valid_tokens=p_toks,
            )

        state.ddr_blocks_by_group.clear()
        state.partial_ddr_block_by_group.clear()
        state.ext_ranges_by_group.clear()
        state.cached_group_hashes.clear()

        if not groups_export:
            return None

        export = RequestDDRExport(
            engine_id=self.pd_bridge.engine_id,
            req_id=req_id,
            total_tokens=total_saved,
            groups=groups_export,
        )
        self.pd_bridge.hold_request_export(
            export,
            pinned_blocks_by_group=pinned_by_group,
            scratch_blocks_by_group=scratch_by_group,
        )
        return export.to_kv_transfer_params()

    def complete_pd_transfer(self, req_id: str) -> bool:
        """Release P-DDR blocks held for `req_id` once D-node pull finishes."""
        return self.pd_bridge.release_request(req_id)

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        worker_meta = getattr(connector_output, "kv_connector_worker_meta", None)
        if isinstance(worker_meta, PrefillOffloadWorkerMetadata):
            self.pd_bridge.record_worker_send_completions(
                worker_meta.completed_pd_sends_by_worker,
                expected_workers=self._num_local_workers,
            )
        finished_sending = getattr(connector_output, "finished_sending", None)
        if finished_sending:
            self.pd_bridge.release_many(finished_sending)

    def _finish_request_common(
        self, request: Request
    ) -> tuple[bool, dict[str, Any] | None]:
        self._drain_deferred_unpins()
        if self.config.enable_pd_ddr_bridge and self._should_export_request_for_pd(
            request
        ):
            return False, self._export_and_hold_request_for_pd(request)
        self._release_request_state(request.request_id)
        return False, None

    def request_finished(
        self,
        request: Request,
        block_ids: list[int],
    ) -> tuple[bool, dict[str, Any] | None]:
        del block_ids
        return self._finish_request_common(request)

    def request_finished_all_groups(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        del block_ids
        return self._finish_request_common(request)

    def reset_cache(self) -> bool:
        """Reset unpinned DDR prefix cache, releasing non-running preempted states
        first.
        """
        self._drain_deferred_unpins()
        for req_id, state in list(self._reqs.items()):
            req_obj = state.request
            status = getattr(req_obj, "status", None) if req_obj is not None else None
            status_name = getattr(status, "name", None)
            if status_name is not None and status_name != "RUNNING":
                self._release_request_state(req_id)
        return self.ddr_index.reset_cache()
