# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Startup 2D probe planning and profiling orchestration for adaptive verification."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import vllm.envs as envs
from vllm.distributed.parallel_state import get_dp_group
from vllm.distributed.utils import all_reduce_int
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import KVCacheGroup
from vllm.v1.worker.gpu.dp_utils import should_skip_dp_coordination
from vllm.v1.worker.gpu.spec_decode.cost_surface import extract_ctx_windows
from vllm.v1.worker.gpu.spec_decode.probe_kv_utils import (
    _is_attn_kv_group,
    build_dummy_state_slot_plan,
    collect_touched_pool0_blocks,
    find_max_feasible_ctx,
    prepare_mamba_probe_state,
    resolve_pool0_attn_caps,
    visible_kv_pages,
)
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

_PROFILE_REPLAYS = 5
_PROFILE_2D_REPLAYS = 3


_CapEntry = tuple[int, int, int, int, int]
_CapResolver = Callable[[int, int], tuple[_CapEntry, ...]]


def _normalize_kv_caps(
    committed_kv_blocks: int,
    kv_block_size: int,
    kv_group_capacities: Sequence[tuple[int, ...]] | None,
    *,
    has_kv_attn: bool = True,
) -> tuple[_CapEntry, ...]:
    if not has_kv_attn:
        return ()
    if kv_group_capacities is not None:
        return tuple(
            (
                int(c[0]),
                max(1, int(c[1])),
                int(c[2]) if len(c) >= 3 else 0,
                max(1, int(c[3])) if len(c) >= 4 else 1,
                max(0, int(c[4])) if len(c) >= 5 else 0,
            )
            for c in kv_group_capacities
        )
    if committed_kv_blocks > 0:
        return ((committed_kv_blocks, max(1, kv_block_size), 0, 1, 0),)
    return ()


@dataclass(slots=True)
class _ProbeBounds:
    max_num_tokens: int
    max_num_reqs: int
    decode_width: int
    max_model_len: int
    capture_sizes: tuple[int, ...]
    caps: tuple[_CapEntry, ...]
    cap_resolver: _CapResolver | None = None
    skip_cap_resolver: _CapResolver | None = None
    _cap_cache: dict[tuple[int, int, bool], tuple[_CapEntry, ...]] = field(
        default_factory=dict, repr=False
    )

    def caps_for(
        self, ctx_len: int, query_len: int, *, skip_drafts: bool = False
    ) -> tuple[_CapEntry, ...]:
        resolver = self.skip_cap_resolver if skip_drafts else self.cap_resolver
        if resolver is None and not (skip_drafts and self.cap_resolver is not None):
            if skip_drafts:
                return tuple((b, bs, w, dcp, 0) for b, bs, w, dcp, _ in self.caps)
            return self.caps
        key = (max(0, int(ctx_len)), max(1, int(query_len)), bool(skip_drafts))
        cached = self._cap_cache.get(key)
        if cached is None:
            if resolver is not None:
                cached = resolver(key[0], key[1])
            else:
                assert self.cap_resolver is not None
                cached = tuple(
                    (b, bs, w, dcp, 0)
                    for b, bs, w, dcp, _ in self.cap_resolver(key[0], key[1])
                )
            self._cap_cache[key] = cached
        return cached

    def _query_fits(
        self,
        num_reqs: int,
        ctx_len: int,
        query_len: int,
        *,
        skip_drafts: bool = False,
    ) -> bool:
        if num_reqs <= 0 or query_len <= 0:
            return False
        if self.max_model_len > 0 and ctx_len + query_len > self.max_model_len:
            return False
        for grp_blocks, grp_bs, grp_win, grp_dcp, extra_q in self.caps_for(
            ctx_len, query_len, skip_drafts=skip_drafts
        ):
            eff_extra = 0 if skip_drafts else extra_q
            if self.max_model_len > 0:
                eff_extra = min(
                    eff_extra, max(0, self.max_model_len - ctx_len - query_len)
                )
            pages = visible_kv_pages(
                ctx_len, query_len + eff_extra, grp_bs, grp_win, dcp_size=grp_dcp
            )
            if num_reqs * pages > grp_blocks:
                return False
        return True

    def max_query_len(
        self,
        num_reqs: int,
        ctx_len: int,
        *,
        cap_to_decode: bool,
        skip_drafts: bool = False,
    ) -> int:
        if num_reqs <= 0:
            return 0
        q_hi = self.decode_width if cap_to_decode else self.max_num_tokens
        if self.max_model_len > 0:
            q_hi = min(q_hi, self.max_model_len - ctx_len)
        if q_hi < 1:
            return 0
        if self._query_fits(num_reqs, ctx_len, q_hi, skip_drafts=skip_drafts):
            return q_hi
        if not self._query_fits(num_reqs, ctx_len, 1, skip_drafts=skip_drafts):
            return 0
        lo, hi = 1, q_hi
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self._query_fits(num_reqs, ctx_len, mid, skip_drafts=skip_drafts):
                lo = mid
            else:
                hi = mid - 1
        return lo

    def max_reqs_for_ctx(self, ctx_len: int) -> int:
        cap = self.max_num_reqs
        for grp_blocks, grp_bs, grp_win, grp_dcp, extra_q in self.caps_for(
            ctx_len, self.decode_width
        ):
            eff_extra = (
                min(extra_q, max(0, self.max_model_len - ctx_len - self.decode_width))
                if self.max_model_len > 0
                else extra_q
            )
            pages = visible_kv_pages(
                ctx_len,
                self.decode_width + eff_extra,
                grp_bs,
                grp_win,
                dcp_size=grp_dcp,
            )
            cap = min(cap, grp_blocks // pages)
        return cap

    def largest_feasible_reqs(
        self,
        num_tokens: int,
        ctx_len: int,
        *,
        cap_to_decode: bool,
        skip_drafts: bool = False,
    ) -> int:
        b = min(num_tokens, self.max_num_reqs)
        while b >= 1:
            q_staged = self.decode_width if cap_to_decode else cdiv(num_tokens, b)
            if (
                not cap_to_decode or num_tokens <= b * self.decode_width
            ) and self._query_fits(b, ctx_len, q_staged, skip_drafts=skip_drafts):
                return b
            b -= 1
        return 0

    def is_candidate_feasible(
        self,
        num_reqs: int,
        num_tokens: int,
        ctx_len: int,
        *,
        skip_drafts: bool = False,
    ) -> bool:
        if num_reqs < 1 or num_tokens < num_reqs or num_tokens > self.max_num_tokens:
            return False
        cg_limit = self.capture_sizes[-1] if self.capture_sizes else 0
        is_full = (
            cg_limit > 0
            and num_tokens <= cg_limit
            and num_tokens <= num_reqs * self.decode_width
        )
        q_staged = self.decode_width if is_full else cdiv(num_tokens, num_reqs)
        return self._query_fits(num_reqs, ctx_len, q_staged, skip_drafts=skip_drafts)

    def legal_graph_intervals(
        self, ctx_len: int
    ) -> list[tuple[int, list[tuple[int, int, int]]]]:
        """Legal `(B, lo_T, hi_T)` FULL intervals per capture bucket."""
        out: list[tuple[int, list[tuple[int, int, int]]]] = []
        prev = 0
        for cap in self.capture_sizes:
            if prev >= self.max_num_tokens:
                break
            b_start = (prev + self.decode_width) // self.decode_width
            b_end = min(cap, self.max_num_reqs)
            rows: list[tuple[int, int, int]] = []
            for b in range(b_start, b_end + 1):
                q = self.max_query_len(b, ctx_len, cap_to_decode=True)
                if q < 1:
                    break
                lo = max(b, prev + 1)
                hi = min(cap, b * q, self.max_num_tokens)
                if lo <= hi:
                    rows.append((b, lo, hi))
            if rows:
                out.append((cap, rows))
            prev = cap
        return out


def _tail_eager_sizes(bounds: _ProbeBounds) -> list[int]:
    cg_limit = bounds.capture_sizes[-1] if bounds.capture_sizes else 0
    if not cg_limit:
        return []
    max_decode = min(bounds.max_num_tokens, bounds.max_num_reqs * bounds.decode_width)
    tail_limit = (
        min(bounds.max_num_tokens, bounds.max_num_reqs * bounds.max_model_len)
        if bounds.max_model_len > 0
        else bounds.max_num_tokens
    )
    tail_sizes: set[int] = set()
    size = cg_limit
    if size + 1 <= tail_limit:
        tail_sizes.add(size + 1)
    if size < max_decode:
        tail_sizes.add(min(size + size // 2, max_decode))
    while size < tail_limit:
        nxt = min(size * 2, tail_limit)
        if nxt < tail_limit and tail_limit - nxt < size // 2:
            nxt = tail_limit
        size = nxt
        tail_sizes.add(size)
    return sorted(tail_sizes - set(bounds.capture_sizes))


def _skip_draft_l0_probes(
    bounds: _ProbeBounds, l0: int
) -> Iterator[tuple[int, int, int, int, bool]]:
    if not bounds.capture_sizes:
        return
    skip_tokens = sorted(
        {
            t
            for t in bounds.capture_sizes
            if t <= bounds.max_num_reqs
            and (t == bounds.max_num_reqs or (t & (t - 1)) == 0)
            and bounds.max_query_len(t, l0, cap_to_decode=True, skip_drafts=True) >= 1
        }
        or {bounds.capture_sizes[0]}
    )
    for num_tokens in skip_tokens:
        b_skip = bounds.largest_feasible_reqs(
            num_tokens, l0, cap_to_decode=True, skip_drafts=True
        )
        if b_skip >= 1:
            yield num_tokens, b_skip, l0, _PROFILE_2D_REPLAYS, True


def _short_context_probes(
    bounds: _ProbeBounds, l0: int, *, enable_skip_probes: bool
) -> Iterator[tuple[int, int, int, int, bool]]:
    for _cap, rows in bounds.legal_graph_intervals(l0):
        widest = max(rows, key=lambda r: r[2] - r[1])
        picked = {rows[0], rows[-1], widest}
        if rows[-1][0] - rows[0][0] >= 4:
            b_mid = math.isqrt(rows[0][0] * rows[-1][0])
            picked.add(min(rows, key=lambda r: abs(r[0] - b_mid)))
        replays = _PROFILE_2D_REPLAYS if len(picked) > 1 else _PROFILE_REPLAYS
        for b, lo, hi in sorted(picked):
            yield hi, b, l0, replays, False
            if lo < hi and b == widest[0]:
                yield lo, b, l0, replays, False

    cg_limit = bounds.capture_sizes[-1] if bounds.capture_sizes else 0
    b_over = min(bounds.max_num_reqs, (cg_limit - 1) // bounds.decode_width)
    for b in (1, b_over) if b_over > 1 else (1,):
        if 1 <= b <= bounds.max_num_reqs and b * bounds.decode_width < cg_limit:
            for t in sorted({b * bounds.decode_width + 1, cg_limit, cg_limit + 1}):
                eff_ctx = (
                    min(l0, max(0, bounds.max_model_len - cdiv(t, b)))
                    if bounds.max_model_len > 0
                    else l0
                )
                yield t, b, eff_ctx, _PROFILE_2D_REPLAYS, False

    if cg_limit > 2 * bounds.decode_width:
        t_mix = max(32, 2 * bounds.decode_width + 1)
        while t_mix < cg_limit:
            b_mix = min(
                bounds.max_num_reqs, max(1, (t_mix - 1) // (2 * bounds.decode_width))
            )
            eff_ctx = (
                min(l0, max(0, bounds.max_model_len - cdiv(t_mix, b_mix)))
                if bounds.max_model_len > 0
                else l0
            )
            yield t_mix, b_mix, eff_ctx, _PROFILE_2D_REPLAYS, False
            t_mix *= 2

    max_decode = min(bounds.max_num_tokens, bounds.max_num_reqs * bounds.decode_width)
    for num_tokens in _tail_eager_sizes(bounds):
        eff_ctx_hi = (
            min(
                l0, max(0, bounds.max_model_len - cdiv(num_tokens, bounds.max_num_reqs))
            )
            if bounds.max_model_len > 0
            else l0
        )
        b_hi = bounds.largest_feasible_reqs(num_tokens, eff_ctx_hi, cap_to_decode=False)
        if b_hi >= 1:
            b_lo = min(b_hi, max(1, cdiv(num_tokens, bounds.decode_width)))
            reqs = [b_lo, b_hi] if num_tokens <= max_decode and b_lo < b_hi else [b_hi]
            for b in reqs:
                eff_ctx = (
                    min(l0, max(0, bounds.max_model_len - cdiv(num_tokens, b)))
                    if bounds.max_model_len > 0
                    else l0
                )
                yield num_tokens, b, eff_ctx, _PROFILE_2D_REPLAYS, False

    if enable_skip_probes:
        yield from _skip_draft_l0_probes(bounds, l0)


def _step_down_l1(bounds: _ProbeBounds, l0: int, l1: int) -> int:
    lo = max(4 * l0, 512)
    if lo > l1:
        return l1
    swa_specs = [
        (grp_bs * grp_dcp, grp_win, bounds.decode_width + extra_q)
        for _, grp_bs, grp_win, grp_dcp, extra_q in bounds.caps_for(
            l1, bounds.decode_width
        )
        if grp_win > 0
    ]
    found = find_max_feasible_ctx(
        lo, l1, lambda ctx: bounds.max_reqs_for_ctx(ctx) >= 1, swa_specs=swa_specs
    )
    return found if found is not None else l1


def _resolve_long_context_anchors(
    bounds: _ProbeBounds,
    l0: int,
    l1: int,
    *,
    max_swa_window: int,
    has_full_attn: bool,
) -> tuple[int, int, int] | None:
    if l1 <= l0 or not bounds.capture_sizes:
        return None
    if bounds.max_reqs_for_ctx(l1) < 1 and (
        bounds.caps or bounds.cap_resolver is not None
    ):
        l1 = _step_down_l1(bounds, l0, l1)
    if bounds.max_reqs_for_ctx(l1) < 1:
        return None

    max_ctx_lim = bounds.max_model_len - bounds.decode_width - 1
    min_post_span = max(256, (max_swa_window - l0) // 2)
    if has_full_attn and max_swa_window > l0 and l1 < 2 * max_swa_window:
        stretched = min(2 * max_swa_window, max_ctx_lim)
        if (
            stretched > l1
            and stretched - max_swa_window >= min_post_span
            and bounds.max_reqs_for_ctx(stretched) >= 2
        ):
            l1 = stretched

    use_mid = (
        has_full_attn
        and max_swa_window > l0
        and l1 - max_swa_window >= min_post_span
        and bounds.max_reqs_for_ctx(max_swa_window) >= 1
    )
    l_mid = max_swa_window if use_mid else l0
    cand_serial = min(4 * l1, 32768, max_ctx_lim)
    use_serial = cand_serial > l1 and bounds.max_reqs_for_ctx(cand_serial) >= 1
    return l_mid, l1, (cand_serial if use_serial else l1)


def _select_long_context_caps(
    l1_graphs: Sequence[tuple[int, list[tuple[int, int, int]]]],
    decode_width: int,
) -> set[int]:
    if len(l1_graphs) <= 8:
        return {c for c, _ in l1_graphs}
    first_ge_d = next((c for c, _ in l1_graphs if c >= decode_width), 0)
    selected = {
        c for c, _ in l1_graphs if c <= 4 or c == first_ge_d or (c & (c - 1)) == 0
    }
    above = [c for c, _ in l1_graphs if c > max(4, first_ge_d)]
    if above:
        selected.update((above[0], above[-1]))
        last = above[0]
        for c in above[1:-1]:
            if c in selected:
                last = c
            elif c >= (last * 3) // 2:
                selected.add(c)
                last = c
    return selected


def _long_context_probes(
    bounds: _ProbeBounds,
    l0: int,
    l_mid: int,
    l1: int,
    l1_serial: int,
) -> Iterator[tuple[int, int, int, int, bool]]:
    l1_graphs = bounds.legal_graph_intervals(l1)
    if not l1_graphs:
        return
    l1_serial_by_cap = (
        {
            c: rows[0]
            for c, rows in bounds.legal_graph_intervals(l1_serial)
            if rows[0][0] == 1
        }
        if l1_serial > l1
        else {}
    )
    selected_caps = _select_long_context_caps(l1_graphs, bounds.decode_width)
    emitted_mid: set[tuple[int, int]] = set()
    for cap, rows in l1_graphs:
        if cap not in selected_caps:
            continue
        for b, _lo, hi in sorted({rows[0], rows[-1]}):
            if b == 1 and cap in l1_serial_by_cap:
                tok_hi, ctx_hi = l1_serial_by_cap[cap][2], l1_serial
            else:
                tok_hi, ctx_hi = hi, l1
            yield tok_hi, b, l0, _PROFILE_2D_REPLAYS, False
            if l_mid > l0:
                emitted_mid.add((b, tok_hi))
                yield tok_hi, b, l_mid, _PROFILE_2D_REPLAYS, False
            yield tok_hi, b, ctx_hi, _PROFILE_2D_REPLAYS, False
    if l_mid > l0:
        mid_graphs = bounds.legal_graph_intervals(l_mid)
        if mid_graphs:
            _, mid_rows = mid_graphs[-1]
            mid_b, _mlo, mid_hi = mid_rows[-1]
            if (mid_b, mid_hi) not in emitted_mid:
                yield mid_hi, mid_b, l0, _PROFILE_2D_REPLAYS, False
                yield mid_hi, mid_b, l_mid, _PROFILE_2D_REPLAYS, False


def plan_2d_profile_batches(
    req_states: Any,
    num_speculative_steps: int,
    num_bonus_tokens: int,
    capture_sizes: Sequence[int],
    *,
    max_probe_reqs: int | None = None,
    enable_skip_probes: bool = True,
    committed_kv_blocks: int = 0,
    kv_block_size: int = 16,
    kv_group_capacities: Sequence[tuple[int, ...]] | None = None,
    kv_cap_resolver: _CapResolver | None = None,
    kv_skip_cap_resolver: _CapResolver | None = None,
    has_kv_attn: bool = True,
    max_model_len: int | None = None,
    max_swa_window: int = 0,
    has_full_attn: bool = True,
) -> Iterator[dict[str, int | bool]]:
    """Generate deduplicated `(num_tokens, num_reqs, context_len)` startup probes."""
    max_num_reqs = int(req_states.max_num_reqs)
    if max_probe_reqs is not None:
        max_num_reqs = min(max_num_reqs, max(1, int(max_probe_reqs)))
    decode_width = num_speculative_steps + num_bonus_tokens
    eff_max_len = int(
        max_model_len if max_model_len is not None else req_states.max_model_len
    )
    if eff_max_len > 0:
        decode_width = max(1, min(decode_width, eff_max_len))
    bounds = _ProbeBounds(
        max_num_tokens=int(req_states.max_num_batched_tokens),
        max_num_reqs=max_num_reqs,
        decode_width=decode_width,
        max_model_len=eff_max_len,
        capture_sizes=tuple(capture_sizes),
        caps=_normalize_kv_caps(
            committed_kv_blocks,
            kv_block_size,
            kv_group_capacities,
            has_kv_attn=has_kv_attn,
        ),
        cap_resolver=kv_cap_resolver if has_kv_attn else None,
        skip_cap_resolver=kv_skip_cap_resolver if has_kv_attn else None,
    )
    env_l1 = envs.VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN
    l1 = max(0, min(env_l1, eff_max_len - decode_width - 1))
    l0 = min(64, l1)

    anchors = (
        _resolve_long_context_anchors(
            bounds, l0, l1, max_swa_window=max_swa_window, has_full_attn=has_full_attn
        )
        if has_kv_attn
        else None
    )
    candidates = _short_context_probes(
        bounds, l0, enable_skip_probes=enable_skip_probes
    )
    if anchors is not None:
        candidates = itertools.chain(
            candidates, _long_context_probes(bounds, l0, *anchors)
        )

    emitted: set[tuple[int, int, int, bool]] = set()
    for num_tokens, num_reqs, ctx_len, replays, skip in candidates:
        key = (num_tokens, num_reqs, ctx_len, skip)
        if key in emitted or not bounds.is_candidate_feasible(
            num_reqs, num_tokens, ctx_len, skip_drafts=skip
        ):
            continue
        emitted.add(key)
        batch: dict[str, int | bool] = {
            "num_tokens": num_tokens,
            "num_reqs": num_reqs,
            "context_len": ctx_len,
        }
        if skip:
            batch["allow_skip_drafts"] = True
        for _ in range(replays):
            yield dict(batch)


def _pool0_attn_capacities(
    kv_groups: Sequence[KVCacheGroup],
    committed_blocks: int,
    *,
    reserved_blocks: int,
    min_seq_len: int,
    max_seq_len: int,
    dcp_size: int = 1,
    draft_layer_names: set[str] | frozenset[str] | None = None,
    draft_extra_query: int = 0,
) -> list[tuple[int, int, int]]:
    """Conservative per-group `(blocks, block_size, swa_window)` in pool 0."""
    lo_caps = resolve_pool0_attn_caps(
        kv_groups,
        committed_blocks,
        reserved_blocks=reserved_blocks,
        ctx_len=max(0, min_seq_len - 1),
        query_len=1,
        dcp_size=dcp_size,
        draft_layer_names=draft_layer_names,
        draft_extra_query=draft_extra_query,
    )
    hi_caps = resolve_pool0_attn_caps(
        kv_groups,
        committed_blocks,
        reserved_blocks=reserved_blocks,
        ctx_len=max(0, max_seq_len - 1),
        query_len=1,
        dcp_size=dcp_size,
        draft_layer_names=draft_layer_names,
        draft_extra_query=draft_extra_query,
    )
    return [
        (max(1, min(lo[0], hi[0])), lo[1], lo[2])
        for lo, hi in zip(lo_caps, hi_caps, strict=True)
    ]


def run_adaptive_verification_profiling(runner: GPUModelRunner) -> None:
    """Seed adaptive verification's cost curves from timed dummy runs."""
    assert runner.adaptive_verification is not None
    assert runner.cudagraph_manager is not None
    local_blocks = committed_blocks = runner._num_committed_kv_blocks()
    probe_max_model_len = int(runner.max_model_len)
    sync_dp = runner.dp_size > 1 and not should_skip_dp_coordination()
    if sync_dp:
        dp_cpu_group = get_dp_group().cpu_group
        committed_blocks = all_reduce_int(dp_cpu_group, committed_blocks)
        probe_max_model_len = all_reduce_int(dp_cpu_group, probe_max_model_len)

    av = runner.adaptive_verification
    kv_groups = runner.kv_cache_config.kv_cache_groups
    max_probe_reqs = runner._max_spec_dummy_reqs()
    pc = getattr(getattr(runner, "vllm_config", None), "parallel_config", None)
    max_dcp_size = getattr(pc, "max_dcp_size", 1) if pc is not None else 1
    decode_width = av.num_speculative_steps + av.num_bonus_tokens
    env_l1 = envs.VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN
    ref_l0 = min(64, max(0, min(env_l1, probe_max_model_len - decode_width - 1)))
    state_plan = build_dummy_state_slot_plan(
        kv_groups,
        committed_blocks,
        max_probe_reqs,
        dcp_size=max_dcp_size,
        ref_context_len=ref_l0,
        decode_width=decode_width,
    )
    if state_plan is not None:
        max_probe_reqs = state_plan.max_num_reqs
    reserved_pool0 = state_plan.reserved_pool0_blocks if state_plan else 1

    draft_layer_names = (
        runner.speculator.draft_attn_layer_names
        if isinstance(runner.speculator, DraftModelSpeculator)
        else None
    )
    ctx_windows, draft_ctx_windows = extract_ctx_windows(
        kv_groups,
        runner.compilation_config.static_forward_context,
        draft_layer_names=draft_layer_names,
    )
    has_attn_groups = any(
        not g.host_resident and _is_attn_kv_group(g) for g in kv_groups
    )
    max_swa_window = max(
        (w for _, w in ctx_windows if w is not None and w > 0), default=0
    )
    has_full_attn = has_attn_groups and (
        (not ctx_windows) or any(w is None for _, w in ctx_windows)
    )
    spec_q_per_req = getattr(runner.speculator, "num_query_per_req", 0)
    # Dummy probes have num_rejected=0, so the drafter appends its full query
    # lookahead past the target's last position.
    draft_extra_query = (
        int(spec_q_per_req)
        if isinstance(spec_q_per_req, int) and spec_q_per_req > 0
        else 0
    )

    def _cap_resolver(ctx_len: int, query_len: int) -> tuple[_CapEntry, ...]:
        return resolve_pool0_attn_caps(
            kv_groups,
            committed_blocks,
            reserved_blocks=reserved_pool0,
            ctx_len=ctx_len,
            query_len=query_len,
            dcp_size=max_dcp_size,
            draft_layer_names=draft_layer_names,
            draft_extra_query=draft_extra_query,
            max_model_len=probe_max_model_len,
        )

    def _skip_cap_resolver(ctx_len: int, query_len: int) -> tuple[_CapEntry, ...]:
        return resolve_pool0_attn_caps(
            kv_groups,
            committed_blocks,
            reserved_blocks=reserved_pool0,
            ctx_len=ctx_len,
            query_len=query_len,
            dcp_size=max_dcp_size,
            draft_layer_names=draft_layer_names,
            draft_extra_query=0,
            max_model_len=probe_max_model_len,
        )

    has_mamba, mamba_tensors = prepare_mamba_probe_state(
        kv_groups, runner.compilation_config.static_forward_context, state_plan
    )
    runner._probe_kv_touched_ranges = touched_ranges = {}
    runner._probe_state_plan = state_plan
    try:
        with runner.step_timing.collect() as timings:
            if not (has_mamba and state_plan is None):
                for batch in av.batches_to_profile(
                    runner.cudagraph_manager.captured_token_counts(),
                    max_probe_reqs=max_probe_reqs,
                    enable_skip_probes=runner.dp_size == 1 and av.supports_skip_drafts,
                    committed_kv_blocks=committed_blocks,
                    kv_cap_resolver=_cap_resolver if has_attn_groups else None,
                    kv_skip_cap_resolver=_skip_cap_resolver
                    if has_attn_groups
                    else None,
                    has_kv_attn=has_attn_groups,
                    max_model_len=probe_max_model_len,
                    max_swa_window=max_swa_window,
                    has_full_attn=has_full_attn,
                ):
                    runner._dummy_run(
                        **batch,
                        skip_eplb=True,
                        valid_dummy_state_slots=state_plan is not None,
                        randomize_inputs=True,
                        dummy_is_padding=False,
                    )
    finally:
        runner._probe_kv_touched_ranges = None
        runner._probe_state_plan = None
        if state_plan is not None:
            runner.block_tables.get_dummy_block_tables(state_plan.max_num_reqs)
        if has_mamba:
            clear_hi = state_plan.reserved_pool0_blocks if state_plan else 1
            for tensor in mamba_tensors:
                if (hi := min(clear_hi, tensor.shape[0])) > 0:
                    tensor[:hi].zero_()
        if block_ids := collect_touched_pool0_blocks(
            touched_ranges, state_plan, local_blocks
        ):
            has_draft_attn = isinstance(
                runner.speculator, DraftModelSpeculator
            ) and bool(runner.speculator.attn_groups)
            zeroer = (
                runner._build_kv_block_zeroer(include_draft=True)
                if has_draft_attn
                else (runner.kv_block_zeroer or runner._build_kv_block_zeroer())
            )
            zeroer.zero_block_ids(block_ids)
    av.set_initial_cost_curves(
        timings,
        ctx_windows=ctx_windows,
        draft_ctx_windows=draft_ctx_windows,
        has_kv_attn=has_attn_groups,
    )
    if sync_dp:
        av.cost_tables, av._cost_surface = get_dp_group().broadcast_object(
            (av.cost_tables, av._cost_surface), src=0
        )
