# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure-CPU mode scoring, chain probe planning, and async confidence ring."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from typing import Any, NotRequired, TypedDict

import numpy as np
import torch

from vllm.utils.math_utils import cdiv
from vllm.v1.utils import CpuGpuBuffer
from vllm.v1.worker.gpu.async_utils import stream
from vllm.v1.worker.gpu.spec_decode.probe_kv_utils import (
    find_max_feasible_ctx,
    visible_kv_pages,
)
from vllm.v1.worker.gpu.spec_decode.verification_plan import ProposalMode

_RATE_EPS = 1e-6
_CF_PROB_EPS = 1e-4
_CF_LOGIT_CLAMP = 20.0
_CF_ENV_CLAMP = 0.95
_CF_D0_PRIOR = 8.0
_CF_PRIOR_DEN = 0.05


class AVProbeBatch(TypedDict):
    """Typed startup profiling batch emitted by AdaptiveVerificationManager."""

    num_tokens: int
    num_reqs: int
    context_len: int
    allow_skip_drafts: NotRequired[bool]
    probe_tree_verify: NotRequired[bool]
    probe_proposal_mode: NotRequired[ProposalMode]


def fill_undrafted(
    confidences: np.ndarray, num_drafted: np.ndarray, estimates: np.ndarray
) -> np.ndarray:
    """`confidences` with each row's positions at or past its draft count replaced
    by `estimates`."""
    undrafted = np.arange(confidences.shape[1]) >= num_drafted[:, None]
    return np.where(undrafted, estimates, confidences)


def sanitize_probabilities(arr: np.ndarray) -> np.ndarray:
    """Replace non-finite entries with 0 and clamp probabilities into `[0, 1]`."""
    clean = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    np.clip(clean, 0.0, 1.0, out=clean)
    return clean


def fill_unobserved_survival(
    survival: np.ndarray,
    obs_mask: np.ndarray | None,
    ema: np.ndarray | None,
    cold_prior: np.ndarray,
    *,
    valid_cols: np.ndarray | None = None,
    monotone: bool = False,
) -> tuple[np.ndarray, int]:
    """Replace unobserved rows using observed column means, mode EMA, or prior.

    Keeps stale pre-prefill or unlanded ring entries from distorting total draft
    budgets or mode forecasts without mutating observation masks or estimator
    statistics.
    """
    num_rows, width = survival.shape
    if num_rows <= 0 or width <= 0:
        return survival, 0
    if obs_mask is None:
        return survival, num_rows
    num_obs = int(np.count_nonzero(obs_mask))
    if num_obs >= num_rows:
        return survival, num_obs
    filled = survival.copy()
    prior_fb = (
        np.minimum.accumulate(ema[:width]) if ema is not None else cold_prior[:width]
    )
    if num_obs > 0:
        # Precision-weighted shrinkage toward `prior_fb` (1 pseudo-observation)
        # prevents a few stale straggler slots from overriding an entire fresh
        # batch while converging to the observed mean as coverage grows.
        if valid_cols is not None:
            obs_valid = obs_mask[:, None] & valid_cols
            col_counts = obs_valid.sum(axis=0).astype(np.float64)
            col_sums = np.where(obs_valid, filled, 0.0).sum(axis=0, dtype=np.float64)
            fallback = ((col_sums + prior_fb) / (col_counts + 1.0)).astype(
                np.float32, copy=False
            )
        else:
            fallback = (
                (filled[obs_mask].sum(axis=0, dtype=np.float64) + prior_fb)
                / (float(num_obs) + 1.0)
            ).astype(np.float32, copy=False)
        if monotone:
            fallback = np.minimum.accumulate(fallback)
    else:
        fallback = prior_fb
    filled[~obs_mask] = fallback
    return filled, num_obs


def estimate_counterfactual_survival(
    obs_surv: np.ndarray,
    target_width: int,
    *,
    to_tree: bool,
    d0: float,
    beta: np.ndarray,
    overlap_width: int | None = None,
) -> np.ndarray:
    """Estimate inactive-mode survival from live active-mode rows (`B >= 1`).

    Strictly monotone in `obs_surv` with exact analytic round-trip on
    root-normalized overlap columns `q_j = S[j] / S[0] in [0, 1]` and bounded
    root-scaled tail columns:
      - col `0`: `logit(S_T[0]) = logit(S_C[0]) - d0`
      - overlap `1 <= j < k_ov`: `q_T[j] = q_C[j] + u_j * (1 - q_C[j])`
        (`u_j >= 0`), `q_C[j] * (1 + u_j)` (`u_j < 0`), `S_T[j] = S_T[0] * q_T[j]`
      - tail `j >= k_ov` (`to_tree=True`): `S_T[j] = S_T[0] * r_j`, `r_j in [0, 1]`
    """
    num_rows = obs_surv.shape[0]
    if num_rows <= 0 or target_width <= 0:
        return np.zeros((num_rows, max(0, target_width)), dtype=np.float32)
    if obs_surv.shape[1] == 0:
        return np.zeros((num_rows, target_width), dtype=np.float32)

    src0 = obs_surv[:, 0].astype(np.float64, copy=False)
    pos0 = src0 > 0.0
    p0_clip = np.clip(src0, _CF_PROB_EPS, 1.0 - _CF_PROB_EPS)
    logit0 = np.log(p0_clip / (1.0 - p0_clip))
    shifted0 = logit0 - float(d0) if to_tree else logit0 + float(d0)
    shifted0 = np.clip(shifted0, -_CF_LOGIT_CLAMP, _CF_LOGIT_CLAMP)
    dst0 = np.where(pos0, 1.0 / (1.0 + np.exp(-shifted0)), 0.0)

    out = np.zeros((num_rows, target_width), dtype=np.float64)
    out[:, 0] = dst0
    if target_width > 1:
        b_len = min(len(beta), target_width)
        ov_cap = (
            obs_surv.shape[1]
            if overlap_width is None
            else min(obs_surv.shape[1], max(1, int(overlap_width)))
        )
        ov_end = min(target_width, ov_cap)
        src0_safe = np.maximum(src0, _CF_PROB_EPS)
        if ov_end > 1:
            u_slice = np.zeros(ov_end - 1, dtype=np.float64)
            u_end = min(b_len, ov_end)
            if u_end > 1:
                u_slice[: u_end - 1] = np.clip(
                    beta[1:u_end], -_CF_ENV_CLAMP, _CF_ENV_CLAMP
                )
            q_ov = np.clip(
                obs_surv[:, 1:ov_end].astype(np.float64, copy=False)
                / src0_safe[:, None],
                0.0,
                1.0,
            )
            if to_tree:
                q_vals = np.where(
                    u_slice[None, :] >= 0.0,
                    q_ov + u_slice[None, :] * (1.0 - q_ov),
                    q_ov * (1.0 + u_slice[None, :]),
                )
            else:
                q_vals = np.where(
                    u_slice[None, :] >= 0.0,
                    (q_ov - u_slice[None, :])
                    / np.maximum(1.0 - u_slice[None, :], _CF_PROB_EPS),
                    q_ov / np.maximum(1.0 + u_slice[None, :], _CF_PROB_EPS),
                )
            out[:, 1:ov_end] = dst0[:, None] * np.clip(q_vals, 0.0, 1.0)
        if to_tree and target_width > ov_end:
            tail_start = (
                ov_end if overlap_width is None else max(ov_end, int(overlap_width))
            )
            if tail_start < b_len:
                r_slice = np.clip(beta[tail_start:b_len], 0.0, 1.0)
                out[:, tail_start:b_len] = dst0[:, None] * r_slice[None, :]
            if ov_end < tail_start and ov_end < b_len:
                mid_end = min(tail_start, b_len)
                u_mid = np.clip(beta[ov_end:mid_end], 0.0, _CF_ENV_CLAMP)
                out[:, ov_end:mid_end] = dst0[:, None] * u_mid[None, :]
    np.clip(out, 0.0, 1.0, out=out)
    out = np.minimum.accumulate(out, axis=1)
    return out.astype(np.float32, copy=False)


def score_budget_curve(
    survival: np.ndarray,
    num_sampling_reqs: int,
    max_budget: int,
    verify_ms: np.ndarray,
    draft_ms: float,
    commit_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    *,
    compute_rate_ub: bool = False,
) -> tuple[float, float, float]:
    """Return `(best_y, best_w, max_rate_ub)` over budgets `g = 0..max_budget`."""
    y0 = float(num_sampling_reqs)
    w0 = max(float(verify_ms[0]) + draft_ms, _RATE_EPS)
    best_y, best_w = y0, w0
    best_rate = y0 / w0
    rate_ub = best_rate if compute_rate_ub else 0.0
    if max_budget > 0:
        scores = (
            survival[0, :max_budget]
            if survival.shape[0] == 1
            else np.sort(survival.ravel())[::-1][:max_budget]
        )
        expected = y0 + np.cumsum(scores, dtype=np.float64)
        commit_ms: np.ndarray | float = (
            commit_fn(expected) if commit_fn is not None else 0.0
        )
        costs = np.maximum(verify_ms[1:] + commit_ms + draft_ms, _RATE_EPS)
        rates = expected / costs
        best_idx = int(np.argmax(rates))
        if float(rates[best_idx]) > best_rate:
            best_y = float(expected[best_idx])
            best_w = float(costs[best_idx])
        if compute_rate_ub and len(costs) > 0:
            g_vals = np.arange(1, len(costs) + 1, dtype=np.float64)
            rate_ub = max(rate_ub, float(np.max((y0 + g_vals) / costs)))
    return best_y, best_w, rate_ub


_CapEntry = tuple[int, ...]
_CapResolver = Callable[[int, int], Sequence[_CapEntry]]


def _unpack_cap(
    cap: _CapEntry, *, skip_drafts: bool = False
) -> tuple[int, int, int, int, int]:
    return (
        int(cap[0]),
        max(1, int(cap[1])),
        int(cap[2]) if len(cap) >= 3 else 0,
        max(1, int(cap[3])) if len(cap) >= 4 else 1,
        0 if skip_drafts else (max(0, int(cap[4])) if len(cap) >= 5 else 0),
    )


def _clamp_extra(
    extra_q: int, ctx_len: int, q_len: int, eff_max_model_len: int | None
) -> int:
    if extra_q <= 0:
        return 0
    if eff_max_model_len is not None and eff_max_model_len > 0:
        return min(extra_q, max(0, eff_max_model_len - ctx_len - q_len))
    return extra_q


def max_probe_query_len(
    num_reqs: int,
    ctx_len: int,
    *,
    cap_to_decode: bool,
    width: int,
    max_num_tokens: int,
    eff_max_model_len: int | None,
    caps: Sequence[_CapEntry],
    kv_cap_resolver: _CapResolver | None = None,
    skip_drafts: bool = False,
) -> int:
    """Maximum per-request query length feasible under model and KV page caps."""
    if num_reqs <= 0:
        return 0
    q_hi = width if cap_to_decode else max_num_tokens
    if eff_max_model_len is not None and eff_max_model_len > 0:
        q_hi = min(q_hi, eff_max_model_len - ctx_len)
    if q_hi <= 0:
        return 0
    if not caps and kv_cap_resolver is None:
        return q_hi

    def _fits(q_cand: int) -> bool:
        eff_caps = kv_cap_resolver(ctx_len, q_cand) if kv_cap_resolver else caps
        for cap in eff_caps:
            grp_blocks, grp_page_sz, grp_win, grp_dcp, extra_q = _unpack_cap(
                cap, skip_drafts=skip_drafts
            )
            eff_extra = _clamp_extra(extra_q, ctx_len, q_cand, eff_max_model_len)
            needed = visible_kv_pages(
                ctx_len, q_cand + eff_extra, grp_page_sz, grp_win, dcp_size=grp_dcp
            )
            if num_reqs * needed > grp_blocks:
                return False
        return True

    if _fits(q_hi):
        return q_hi
    lo_q, hi_q = 0, q_hi - 1
    while lo_q < hi_q:
        mid_q = (lo_q + hi_q + 1) // 2
        if _fits(mid_q):
            lo_q = mid_q
        else:
            hi_q = mid_q - 1
    return lo_q


def max_probe_ctx_for_query(
    num_reqs: int,
    q_req: int,
    max_ctx: int,
    *,
    eff_max_model_len: int | None,
    caps: Sequence[_CapEntry],
    kv_cap_resolver: _CapResolver | None = None,
) -> int:
    """Maximum context length feasible for `num_reqs` with query width `q_req`."""
    if num_reqs <= 0 or q_req <= 0:
        return 0
    lim = max_ctx
    if eff_max_model_len is not None and eff_max_model_len > 0:
        lim = min(lim, eff_max_model_len - q_req)
    if lim <= 0:
        return 0
    if not caps and kv_cap_resolver is None:
        return lim

    def _fits(ctx_cand: int) -> bool:
        eff_caps = kv_cap_resolver(ctx_cand, q_req) if kv_cap_resolver else caps
        for cap in eff_caps:
            grp_blocks, grp_page_sz, grp_win, grp_dcp, extra_q = _unpack_cap(cap)
            eff_extra = _clamp_extra(extra_q, ctx_cand, q_req, eff_max_model_len)
            needed = visible_kv_pages(
                ctx_cand, q_req + eff_extra, grp_page_sz, grp_win, dcp_size=grp_dcp
            )
            if num_reqs * needed > grp_blocks:
                return False
        return True

    ref_caps = kv_cap_resolver(lim, q_req) if kv_cap_resolver else caps
    swa_specs = [
        (grp_page_sz * grp_dcp, grp_win, q_req + extra_q)
        for cap in ref_caps
        for _, grp_page_sz, grp_win, grp_dcp, extra_q in (_unpack_cap(cap),)
        if grp_win > 0
    ]
    found = find_max_feasible_ctx(0, lim, _fits, swa_specs=swa_specs)
    return found if found is not None else 0


def resolve_long_profile_context(
    *,
    width: int,
    base_l1: int,
    anchor_l0: int,
    max_num_reqs: int,
    max_num_tokens: int,
    eff_max_model_len: int | None,
    caps: Sequence[_CapEntry],
    max_swa_window: int,
    has_full_attn: bool,
    require_full_width: bool,
    kv_cap_resolver: _CapResolver | None = None,
) -> tuple[int, int, int] | None:
    """Resolve feasible `(l1, l_mid, l1_serial)` long-context profiling anchors."""

    def _feasible_reqs(ctx_len: int) -> int:
        if require_full_width:
            cap_reqs = max_num_reqs
            eff_caps = kv_cap_resolver(ctx_len, width) if kv_cap_resolver else caps
            for cap in eff_caps:
                grp_blocks, grp_page_sz, grp_win, grp_dcp, extra_q = _unpack_cap(cap)
                eff_extra = _clamp_extra(extra_q, ctx_len, width, eff_max_model_len)
                blocks_per_req = visible_kv_pages(
                    ctx_len, width + eff_extra, grp_page_sz, grp_win, dcp_size=grp_dcp
                )
                cap_reqs = min(cap_reqs, grp_blocks // blocks_per_req)
            return cap_reqs
        if (
            max_probe_query_len(
                1,
                ctx_len,
                cap_to_decode=True,
                width=width,
                max_num_tokens=max_num_tokens,
                eff_max_model_len=eff_max_model_len,
                caps=caps,
                kv_cap_resolver=kv_cap_resolver,
            )
            < 2
        ):
            return 0
        if (
            max_num_reqs >= 2
            and max_probe_query_len(
                2,
                ctx_len,
                cap_to_decode=True,
                width=width,
                max_num_tokens=max_num_tokens,
                eff_max_model_len=eff_max_model_len,
                caps=caps,
                kv_cap_resolver=kv_cap_resolver,
            )
            >= 2
        ):
            return 2
        return 1

    eff_l1 = base_l1
    if eff_max_model_len is not None:
        eff_l1 = max(0, min(eff_l1, eff_max_model_len - width - 1))
    if eff_l1 <= anchor_l0:
        return None
    max_reqs = _feasible_reqs(eff_l1)
    if max_reqs < 1 and (caps or kv_cap_resolver is not None):
        min_step = max(4 * anchor_l0, 512)
        ref_caps = kv_cap_resolver(eff_l1, width) if kv_cap_resolver else caps
        swa_specs = [
            (grp_page_sz * grp_dcp, grp_win, width + extra_q)
            for cap in ref_caps
            for _, grp_page_sz, grp_win, grp_dcp, extra_q in (_unpack_cap(cap),)
            if grp_win > 0
        ]
        found = find_max_feasible_ctx(
            min_step,
            eff_l1,
            lambda ctx: _feasible_reqs(ctx) >= 1,
            swa_specs=swa_specs,
        )
        if found is not None and found >= min_step:
            eff_l1 = found
            max_reqs = _feasible_reqs(eff_l1)
    if max_reqs < 1:
        return None
    min_post_span = max(256, (max_swa_window - anchor_l0) // 2)
    if has_full_attn and max_swa_window > anchor_l0 and eff_l1 < 2 * max_swa_window:
        stretched = 2 * max_swa_window
        if eff_max_model_len is not None:
            stretched = min(stretched, eff_max_model_len - width - 1)
        if (
            stretched > eff_l1
            and stretched - max_swa_window >= min_post_span
            and _feasible_reqs(stretched) >= 2
        ):
            eff_l1 = stretched
    eff_l_mid = (
        max_swa_window
        if (
            has_full_attn
            and max_swa_window > anchor_l0
            and eff_l1 - max_swa_window >= min_post_span
            and _feasible_reqs(max_swa_window) >= 1
        )
        else anchor_l0
    )
    eff_l1_serial = eff_l1
    cand_serial = min(4 * eff_l1, 32768)
    if eff_max_model_len is not None:
        cand_serial = min(cand_serial, eff_max_model_len - width - 1)
    if cand_serial > eff_l1 and _feasible_reqs(cand_serial) >= 1:
        eff_l1_serial = cand_serial
    return eff_l1, eff_l_mid, eff_l1_serial


def select_l1_probe_buckets(
    l1_graphs: Sequence[tuple[int, Sequence[Any]]],
    decode_width: int,
) -> set[int]:
    """Select bounded representative FULL capture buckets for L1 context probes."""
    if len(l1_graphs) <= 8:
        return {c for c, _ in l1_graphs}
    first_ge_d = next((c for c, _ in l1_graphs if c >= decode_width), 0)
    selected_caps = {
        c for c, _ in l1_graphs if c <= 4 or c == first_ge_d or (c & (c - 1)) == 0
    }
    above_caps = [c for c, _ in l1_graphs if c > max(4, first_ge_d)]
    if above_caps:
        selected_caps.add(above_caps[0])
        selected_caps.add(above_caps[-1])
        last = above_caps[0]
        for c in above_caps[1:-1]:
            if c in selected_caps:
                last = c
            elif c >= (last * 3) // 2:
                selected_caps.add(c)
                last = c
    return selected_caps


def emit_chain_l0_probes(
    *,
    max_num_reqs: int,
    max_num_tokens: int,
    chain_width: int,
    l0: int,
    cg_limit: int,
    capture_sizes: Sequence[int],
    replays: int,
    max_query_len_fn: Callable[[int, int], int],
    emit_once: Callable[..., Iterator[AVProbeBatch]],
) -> Iterator[AVProbeBatch]:
    """Emit factorized L0 ordinary-chain verify + chain draft probes.

    Covers:
    1. Every reachable FULL capture bucket's legal `(B_lo, B_hi, widest)`
       endpoints plus one within-bucket `(lo, hi)` pair at the widest row so
       each bucket identifies `(a_C(B), d_C)` without unmeasured gaps.
    2. Power-of-2 request counts (`1, 2, 4, ..., max_num_reqs`) for clean 1D
       CHAIN draft curve support and cross-boundary `(cg_limit, cg_limit+1, ...)`
       continuity.
    3. Reachable non-FULL (eager/piecewise) decode tail anchors (`cg_limit+1`,
       `cg_limit + cg_limit // 2`, geometric doubling up to
       `min(max_num_tokens, max_num_reqs * chain_width)`) at legal `[B_lo, B_hi]`
       plus cross-boundary large-`B` pairs so the 2D eager chain grid is
       directly identified across `B` and `T`.
    """
    sorted_caps = sorted(int(c) for c in capture_sizes) if capture_sizes else []
    max_chain_decode_tokens = min(max_num_tokens, max_num_reqs * max(1, chain_width))
    emitted_pairs: set[tuple[int, int]] = set()

    def _emit_chain(t_val: int, b_val: int) -> Iterator[AVProbeBatch]:
        if (b_val, t_val) in emitted_pairs or b_val < 1 or t_val < b_val:
            return
        emitted_pairs.add((b_val, t_val))
        yield from emit_once(
            t_val,
            b_val,
            l0,
            replays,
            probe_tree_verify=False,
            probe_proposal_mode=ProposalMode.CHAIN,
        )

    # 1. Legal FULL capture bucket endpoints + widest within-bucket pair.
    if sorted_caps and chain_width >= 2:
        prev = 0
        for cap in sorted_caps:
            if prev >= max_num_tokens or (cg_limit > 0 and cap > cg_limit):
                break
            b_start = max(1, cdiv(prev + 1, chain_width))
            b_end = min(cap, max_num_reqs)
            rows: list[tuple[int, int, int]] = []
            for b in range(b_start, b_end + 1):
                q_lim = min(chain_width, max_query_len_fn(b, l0))
                if q_lim < 1:
                    break
                lo = max(b, prev + 1)
                hi = min(cap, b * q_lim, max_num_tokens)
                if lo <= hi:
                    rows.append((b, lo, hi))
            if rows:
                widest = max(rows, key=lambda r: r[2] - r[1])
                picked = {rows[0], rows[-1], widest}
                for b, lo, hi in sorted(picked):
                    yield from _emit_chain(hi, b)
                    if lo < hi and b == widest[0]:
                        yield from _emit_chain(lo, b)
            prev = cap

    # 2. Power-of-2 request grid for 1D CHAIN draft curve + max-width anchors.
    chain_bs: set[int] = {1, max_num_reqs}
    b_pow = 2
    while b_pow < max_num_reqs:
        chain_bs.add(b_pow)
        b_pow *= 2
    cross_bs: list[int] = []
    for b in sorted(chain_bs):
        q_lim = min(chain_width, max_query_len_fn(b, l0))
        if q_lim < 2:
            continue
        t_full = min(b * q_lim, max_num_tokens)
        if cg_limit > 0 and b < cg_limit < t_full:
            yield from _emit_chain(cg_limit, b)
            yield from _emit_chain(t_full, b)
            cross_bs.append(b)
        else:
            yield from _emit_chain(t_full, b)

    # 3. Non-FULL (eager) decode tail anchors across legal [B_lo, B_hi] and
    #    cross-boundary large-B rows.
    if cg_limit > 0 and cg_limit < max_chain_decode_tokens and chain_width >= 2:
        tail_ts: set[int] = set()
        t_first = cg_limit + 1
        if t_first <= max_chain_decode_tokens:
            tail_ts.add(t_first)
        t_half = min(cg_limit + cg_limit // 2, max_chain_decode_tokens)
        if t_half > cg_limit:
            tail_ts.add(t_half)
        size = cg_limit
        while size < max_chain_decode_tokens:
            nxt = min(size * 2, max_chain_decode_tokens)
            if (
                nxt < max_chain_decode_tokens
                and max_chain_decode_tokens - nxt < size // 2
            ):
                nxt = max_chain_decode_tokens
            size = nxt
            if size > cg_limit:
                tail_ts.add(size)
        near_ts = sorted(t for t in (t_first, t_half) if t in tail_ts)
        for t_val in sorted(tail_ts):
            b_hi = min(t_val, max_num_reqs)
            while b_hi >= 1 and t_val > b_hi * min(
                chain_width, max_query_len_fn(b_hi, l0)
            ):
                b_hi -= 1
            if b_hi < 1:
                continue
            b_lo = min(b_hi, max(1, cdiv(t_val, chain_width)))
            cand_bs = {b_lo, b_hi}
            if t_val in near_ts:
                for b in cross_bs:
                    if b <= b_hi and t_val <= b * min(
                        chain_width, max_query_len_fn(b, l0)
                    ):
                        cand_bs.add(b)
            for b in sorted(cand_bs):
                yield from _emit_chain(t_val, b)


def emit_chain_l1_probes(
    *,
    max_num_reqs: int,
    max_num_tokens: int,
    chain_width: int,
    l0: int,
    l_mid: int,
    l1: int,
    l1_serial: int,
    capture_sizes: Sequence[int],
    replays: int,
    max_query_len_fn: Callable[[int, int], int],
    emit_once: Callable[..., Iterator[AVProbeBatch]],
    cg_limit: int = 0,
    max_ctx_len_fn: Callable[[int, int], int] | None = None,
) -> Iterator[AVProbeBatch]:
    """Emit bounded per-cap FULL + matched non-FULL (eager) CHAIN L1 probes."""
    if not capture_sizes or chain_width < 2 or l1 <= l0:
        return
    sorted_caps = sorted(int(c) for c in capture_sizes)

    def _cap_rows(ctx_len: int) -> list[tuple[int, list[tuple[int, int]]]]:
        out: list[tuple[int, list[tuple[int, int]]]] = []
        prev = 0
        for cap in sorted_caps:
            rows: list[tuple[int, int]] = []
            for b in range(1, max_num_reqs + 1):
                q_lim = min(chain_width, max_query_len_fn(b, ctx_len))
                if q_lim < 2:
                    break
                lo = max(prev + 1, b + 1)
                hi = min(cap, max_num_tokens, b * q_lim)
                if lo <= hi:
                    rows.append((b, hi))
            if rows:
                out.append((cap, rows))
            prev = cap
        return out

    l1_caps = _cap_rows(l1)
    if l1_caps:
        l1_serial_b1: dict[int, int] = {}
        if l1_serial > l1:
            for cap, rows in _cap_rows(l1_serial):
                if rows[0][0] == 1:
                    l1_serial_b1[cap] = rows[0][1]

        selected = select_l1_probe_buckets(l1_caps, chain_width)
        b1_caps = [cap for cap, rows in l1_caps if rows[0][0] == 1]
        if b1_caps:
            selected.add(b1_caps[-1])

        emitted: set[tuple[int, int]] = set()
        for cap, rows in l1_caps:
            if cap not in selected:
                continue
            for b, hi in (rows[0], rows[-1]):
                if (b, hi) in emitted:
                    continue
                emitted.add((b, hi))
                ctx_hi = (
                    l1_serial
                    if (b == 1 and cap in l1_serial_b1 and l1_serial_b1[cap] == hi)
                    else l1
                )
                yield from emit_once(
                    hi,
                    b,
                    l0,
                    replays,
                    probe_tree_verify=False,
                    probe_proposal_mode=ProposalMode.CHAIN,
                )
                if l_mid > l0:
                    yield from emit_once(
                        hi,
                        b,
                        l_mid,
                        replays,
                        probe_tree_verify=False,
                        probe_proposal_mode=ProposalMode.CHAIN,
                    )
                yield from emit_once(
                    hi,
                    b,
                    ctx_hi,
                    replays,
                    probe_tree_verify=False,
                    probe_proposal_mode=ProposalMode.CHAIN,
                )

    # Matched non-FULL (eager) long-context pairs at the first reachable
    # beyond-graph decode anchor `(B_lo, cg_limit + 1)` and `(B_hi, cg_limit + 1)`.
    eff_cg_limit = cg_limit if cg_limit > 0 else sorted_caps[-1]
    max_chain_decode_tokens = min(max_num_tokens, max_num_reqs * chain_width)
    t_eager = eff_cg_limit + 1
    if eff_cg_limit > 0 and t_eager <= max_chain_decode_tokens:
        b_hi = min(t_eager, max_num_reqs)
        while b_hi >= 1 and t_eager > b_hi * min(
            chain_width, max_query_len_fn(b_hi, l0)
        ):
            b_hi -= 1
        if b_hi >= 1:
            b_lo = min(b_hi, max(1, cdiv(t_eager, chain_width)))
            for b in sorted({b_lo, b_hi}):
                q_req = cdiv(t_eager, b)
                if max_ctx_len_fn is not None:
                    ctx_hi = min(l1, int(max_ctx_len_fn(b, q_req)))
                elif max_query_len_fn(b, l1) >= q_req:
                    ctx_hi = l1
                else:
                    ctx_hi = l0
                min_ctx_hi = min(l1, max(l0 + 512, l1 // 4))
                if ctx_hi < min_ctx_hi:
                    continue
                yield from emit_once(
                    t_eager,
                    b,
                    l0,
                    replays,
                    probe_tree_verify=False,
                    probe_proposal_mode=ProposalMode.CHAIN,
                )
                if l_mid > l0 and l_mid < ctx_hi:
                    yield from emit_once(
                        t_eager,
                        b,
                        l_mid,
                        replays,
                        probe_tree_verify=False,
                        probe_proposal_mode=ProposalMode.CHAIN,
                    )
                yield from emit_once(
                    t_eager,
                    b,
                    ctx_hi,
                    replays,
                    probe_tree_verify=False,
                    probe_proposal_mode=ProposalMode.CHAIN,
                )


class AsyncChainConfidenceRing:
    """Non-blocking D2H ring buffer for dual-mode CHAIN survival snapshots."""

    def __init__(
        self,
        max_num_reqs: int,
        width: int,
        num_slots: int,
        device: torch.device,
        cold_prior: np.ndarray | None,
    ) -> None:
        assert num_slots >= 1
        self.cold_prior = cold_prior
        self.stale_confidences = [
            CpuGpuBuffer(max_num_reqs, width, dtype=torch.float32, device=device)
            for _ in range(num_slots)
        ]
        self.copy_events = [
            torch.Event(blocking=True, device=device) for _ in range(num_slots)
        ]
        self.pending_resets: list[set[int]] = [set() for _ in range(num_slots)]
        self.stale_synced = [True] * num_slots
        self.stale_write_seq = [0] * num_slots
        self.stale_seq_counter = 0
        self.gpu_observed = np.zeros(max_num_reqs, dtype=np.bool_)
        self.stale_observed = [
            np.zeros(max_num_reqs, dtype=np.bool_) for _ in range(num_slots)
        ]
        self.gpu_obs_round = np.full(max_num_reqs, -1, dtype=np.int64)
        self.stale_obs_round = [
            np.full(max_num_reqs, -1, dtype=np.int64) for _ in range(num_slots)
        ]
        self.stale_idx = 0
        self.last_completed_seq = 0
        self.last_completed_conf: np.ndarray | None = None
        self.last_completed_obs: np.ndarray | None = None
        self.last_completed_obs_round: np.ndarray | None = None
        cold = cold_prior if cold_prior is not None else 1.0
        for slot in self.stale_confidences:
            slot.np[:] = cold

    def _finalize_slot(self, slot_idx: int) -> None:
        resets = self.pending_resets[slot_idx]
        if resets:
            reset_ids = list(resets)
            cold = self.cold_prior if self.cold_prior is not None else 1.0
            self.stale_confidences[slot_idx].np[reset_ids] = cold
            self.stale_observed[slot_idx][reset_ids] = False
            self.stale_obs_round[slot_idx][reset_ids] = -1
            resets.clear()
        self.stale_synced[slot_idx] = True
        if self.stale_write_seq[slot_idx] > self.last_completed_seq:
            self.last_completed_seq = self.stale_write_seq[slot_idx]
            self.last_completed_conf = self.stale_confidences[slot_idx].np.copy()
            self.last_completed_obs = self.stale_observed[slot_idx].copy()
            self.last_completed_obs_round = self.stale_obs_round[slot_idx].copy()

    def _drain_ready_slots(self) -> None:
        """Finalize all completed D2H ring slots without ever blocking the host."""
        for idx in range(len(self.stale_confidences)):
            if not self.stale_synced[idx] and self.copy_events[idx].query():
                self._finalize_slot(idx)

    def _latest_ready_slot(self) -> int | None:
        if self.stale_seq_counter == 0:
            return self.stale_idx
        self._drain_ready_slots()
        best_idx = -1
        best_seq = 0
        for idx, seq in enumerate(self.stale_write_seq):
            if seq > best_seq and self.stale_synced[idx]:
                best_idx = idx
                best_seq = seq
        return best_idx if best_idx >= 0 else None

    def read_snapshot_with_round(
        self, slots: np.ndarray, width: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        """Non-blocking read of `(chain_conf[B, width], obs[B], obs_round[B], seq)`."""
        read_idx = self._latest_ready_slot()
        read_seq = self.stale_write_seq[read_idx] if read_idx is not None else 0
        if self.last_completed_conf is not None and self.last_completed_seq > read_seq:
            assert self.last_completed_obs is not None
            obs_rnd = (
                self.last_completed_obs_round[slots]
                if self.last_completed_obs_round is not None
                else np.full(len(slots), -1, dtype=np.int64)
            )
            return (
                self.last_completed_conf[slots, :width],
                self.last_completed_obs[slots],
                obs_rnd,
                self.last_completed_seq,
            )
        if read_idx is not None:
            return (
                self.stale_confidences[read_idx].np[slots, :width],
                self.stale_observed[read_idx][slots],
                self.stale_obs_round[read_idx][slots],
                read_seq,
            )
        if self.last_completed_conf is not None:
            assert self.last_completed_obs is not None
            obs_rnd = (
                self.last_completed_obs_round[slots]
                if self.last_completed_obs_round is not None
                else np.full(len(slots), -1, dtype=np.int64)
            )
            return (
                self.last_completed_conf[slots, :width],
                self.last_completed_obs[slots],
                obs_rnd,
                self.last_completed_seq,
            )
        if self.cold_prior is not None:
            conf = np.broadcast_to(
                self.cold_prior[None, :width], (len(slots), width)
            ).copy()
        else:
            conf = np.zeros((len(slots), width), dtype=np.float32)
        return (
            conf,
            np.zeros(len(slots), dtype=np.bool_),
            np.full(len(slots), -1, dtype=np.int64),
            0,
        )

    def clear_obs_rounds(self) -> None:
        """Clear all observation flags and round stamps (e.g. DP resize)."""
        self.gpu_observed.fill(False)
        self.gpu_obs_round.fill(-1)
        for obs_arr in self.stale_observed:
            obs_arr.fill(False)
        for arr in self.stale_obs_round:
            arr.fill(-1)
        for i in range(len(self.stale_write_seq)):
            self.stale_write_seq[i] = 0
        self.stale_seq_counter = 0
        self.last_completed_seq = 0
        if self.last_completed_obs is not None:
            self.last_completed_obs.fill(False)
        if self.last_completed_obs_round is not None:
            self.last_completed_obs_round.fill(-1)

    def reset_slot(self, req_idx: int) -> None:
        self.gpu_observed[req_idx] = False
        self.gpu_obs_round[req_idx] = -1
        cold = self.cold_prior if self.cold_prior is not None else 1.0
        for i, buf in enumerate(self.stale_confidences):
            if self.stale_synced[i]:
                buf.np[req_idx] = cold
                self.stale_observed[i][req_idx] = False
                self.stale_obs_round[i][req_idx] = -1
            else:
                self.pending_resets[i].add(req_idx)
        if self.last_completed_conf is not None:
            assert self.last_completed_obs is not None
            self.last_completed_conf[req_idx] = cold
            self.last_completed_obs[req_idx] = False
            if self.last_completed_obs_round is not None:
                self.last_completed_obs_round[req_idx] = -1

    def record(
        self,
        gpu_probs: torch.Tensor,
        obs_idx: np.ndarray | None,
        copy_stream: torch.Stream,
        device: torch.device,
        *,
        serving_round: int = -1,
    ) -> None:
        num_slots = len(self.stale_confidences)
        write_idx = -1
        for off in range(num_slots):
            cand = (self.stale_idx + off) % num_slots
            if self.stale_synced[cand]:
                write_idx = cand
                break
            if self.copy_events[cand].query():
                self._finalize_slot(cand)
                write_idx = cand
                break
        if write_idx < 0:
            # All ring slots are still in flight on the copy stream; skip this
            # advisory CPU snapshot rather than stalling the GPU producer, and
            # leave `gpu_observed` unchanged until a copy is actually scheduled.
            # Keep `gpu_obs_round` accurate for already-observed rows whose GPU
            # buffer was just overwritten so a later copy never carries stale
            # round stamps.
            if obs_idx is not None and serving_round >= 0 and len(obs_idx) > 0:
                already_obs = obs_idx[self.gpu_observed[obs_idx]]
                if len(already_obs) > 0:
                    self.gpu_obs_round[already_obs] = int(serving_round)
            return
        if obs_idx is not None:
            self.gpu_observed[obs_idx] = True
            if serving_round >= 0:
                self.gpu_obs_round[obs_idx] = int(serving_round)
        self.stale_idx = (write_idx + 1) % num_slots
        write_slot = self.stale_confidences[write_idx]
        write_slot.gpu.copy_(gpu_probs)
        self.stale_observed[write_idx][:] = self.gpu_observed
        self.stale_obs_round[write_idx][:] = self.gpu_obs_round
        current_stream = torch.accelerator.current_stream(device)
        copy_stream.wait_stream(current_stream)
        with stream(copy_stream, current_stream):
            write_slot.copy_to_cpu()
            self.copy_events[write_idx].record()
        self.stale_synced[write_idx] = False
        self.stale_seq_counter += 1
        self.stale_write_seq[write_idx] = self.stale_seq_counter
