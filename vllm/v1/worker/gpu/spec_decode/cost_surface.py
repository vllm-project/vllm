# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure numerical 2D cost surface and online EMA helpers for adaptive verification."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.async_utils import StepTimingSample

_LIVE_EMA_ALPHA = 0.08
_LIVE_EMA_NOISE_FLOOR_MS = 0.005
_LIVE_MAX_LOG_DELTA = math.log(4.0)
_LIVE_KAPPA_MIN = 0.25
_LIVE_KAPPA_MAX = 6.0

CtxWindows = tuple[tuple[float, int | None], ...]


def isotonic_nondecreasing(ys: np.ndarray) -> np.ndarray:
    """L2-optimal monotonic non-decreasing projection via unweighted PAVA."""
    n = len(ys)
    if n <= 1:
        return ys.astype(np.float64, copy=True)
    sums: list[float] = []
    cnts: list[int] = []
    for y in ys:
        sums.append(float(y))
        cnts.append(1)
        while len(sums) >= 2 and (sums[-2] / cnts[-2]) > (sums[-1] / cnts[-1]):
            s_last = sums.pop()
            c_last = cnts.pop()
            sums[-1] += s_last
            cnts[-1] += c_last
    out = np.empty(n, dtype=np.float64)
    pos = 0
    for s, c in zip(sums, cnts, strict=True):
        out[pos : pos + c] = s / c
        pos += c
    return out


def _project_2d_monotone(grid: np.ndarray) -> np.ndarray:
    """Enforce joint non-decreasing monotonicity in B and T via row+col PAVA."""
    proj = grid.astype(np.float64, copy=True)
    for r in range(proj.shape[0]):
        proj[r, :] = isotonic_nondecreasing(proj[r, :])
    for c in range(proj.shape[1]):
        proj[:, c] = isotonic_nondecreasing(proj[:, c])
    return proj


def _effective_ctx_delta(
    ctx: float | np.ndarray,
    ref_ctx: float,
    ctx_windows: CtxWindows = (),
) -> float:
    """Layer-weighted KV context growth above `ref_ctx` (summed for arrays)."""
    lens = np.atleast_1d(np.asarray(ctx, dtype=np.float64))
    if lens.size == 0:
        return 0.0
    if not ctx_windows:
        return float(np.maximum(0.0, lens - ref_ctx).sum())
    total = 0.0
    for weight, window in ctx_windows:
        if window is None:
            total += weight * float(np.maximum(0.0, lens - ref_ctx).sum())
        elif window > 0:
            win = float(window)
            total += weight * float(
                np.maximum(0.0, np.minimum(lens, win) - min(ref_ctx, win)).sum()
            )
    return total


def select_ref_context_len(samples: list[StepTimingSample]) -> int:
    """Pick the short-context anchor from active FULL-graph probes when present."""
    full_active = [s.context_len for s in samples if s.full_cudagraph]
    if full_active:
        return min(full_active)
    return min((s.context_len for s in samples), default=0)


def median_curve(points: Iterable[tuple[int, float]]) -> list[tuple[int, float]]:
    """Aggregate `(x, y)` probe points into sorted `(x, median(y))` pairs."""
    grouped: defaultdict[int, list[float]] = defaultdict(list)
    for k, v in points:
        grouped[k].append(v)
    return [(k, float(np.median(v))) for k, v in sorted(grouped.items())]


def _eval_1d_curve(
    xs: np.ndarray,
    ys: np.ndarray,
    queries: np.ndarray,
    *,
    cudagraph_limit: int = 0,
    step_below_limit: bool = True,
    tail_slope: float = 0.0,
) -> np.ndarray:
    """Evaluate a 1D cost curve: step-padded below capture limit, linear above."""
    if step_below_limit:
        idx = np.searchsorted(xs, queries, side="left")
        out = ys[np.minimum(idx, len(xs) - 1)].copy()
        if cudagraph_limit:
            smooth = queries > cudagraph_limit
            above = xs > cudagraph_limit
            if smooth.any() and above.any():
                out[smooth] = np.interp(queries[smooth], xs[above], ys[above])
    else:
        out = np.interp(queries, xs, ys)
    if len(xs) > 1:
        after = queries > xs[-1]
        if after.any():
            slope = (
                tail_slope
                if tail_slope > 0.0
                else max(0.0, (ys[-1] - ys[-2]) / max(xs[-1] - xs[-2], 1.0))
            )
            out[after] = ys[-1] + slope * (queries[after] - xs[-1])
    return out


def _update_kappa_ema(kappa: float, actual_ms: float, pred_ms: float) -> float:
    """Winsorized log-scale multiplicative EMA relative to calibrated pred."""
    if pred_ms <= 0.0 or actual_ms <= 0.0:
        return kappa
    cal_pred = max(kappa * pred_ms, 1e-6)
    rel = (actual_ms + _LIVE_EMA_NOISE_FLOOR_MS) / (cal_pred + _LIVE_EMA_NOISE_FLOOR_MS)
    log_delta = max(
        -_LIVE_MAX_LOG_DELTA, min(_LIVE_MAX_LOG_DELTA, math.log(max(rel, 1e-6)))
    )
    return max(
        _LIVE_KAPPA_MIN,
        min(_LIVE_KAPPA_MAX, kappa * math.exp(_LIVE_EMA_ALPHA * log_delta)),
    )


def _layer_sliding_window(layer_obj: Any, group_reach: int) -> int | None:
    impl = getattr(layer_obj, "impl", None)
    sw = getattr(impl, "sliding_window", None)
    if isinstance(sw, tuple) and sw:
        if sw[0] is not None and int(sw[0]) > 0:
            return int(sw[0])
    elif isinstance(sw, int) and sw > 0:
        return sw
    return group_reach if group_reach > 0 else None


def extract_ctx_windows(
    kv_cache_groups: Sequence[Any] | None,
    static_forward_context: Mapping[str, Any] | None = None,
    draft_layer_names: set[str] | frozenset[str] | None = None,
) -> tuple[CtxWindows, CtxWindows]:
    """Compute unpadded per-token KV traffic weights split by target vs draft layers."""
    if not kv_cache_groups:
        return (), ()
    ctx_map = static_forward_context or {}
    draft_names = draft_layer_names or frozenset()
    target_by_win: defaultdict[int | None, float] = defaultdict(float)
    draft_by_win: defaultdict[int | None, float] = defaultdict(float)

    for grp in kv_cache_groups:
        if not getattr(grp, "uses_slot_mapping", True) or getattr(
            grp, "host_resident", False
        ):
            continue
        group_reach = int(getattr(grp, "sliding_window_reach", 0))
        for layer_name, spec in (getattr(grp, "kv_cache_specs", None) or {}).items():
            if type(spec).__name__ == "MambaSpec" or not getattr(
                spec, "uses_slot_mapping", True
            ):
                continue
            unpadded = int(
                getattr(
                    spec,
                    "unpadded_page_size_bytes",
                    getattr(spec, "page_size_bytes", 1),
                )
            )
            block_sz = max(1, int(getattr(spec, "block_size", grp.block_size)))
            win = _layer_sliding_window(ctx_map.get(layer_name), group_reach)
            bucket = draft_by_win if layer_name in draft_names else target_by_win
            bucket[win] += float(max(1, unpadded)) / float(block_sz)

    def _normalize(by_win: Mapping[int | None, float]) -> CtxWindows:
        total = sum(by_win.values())
        if total <= 0.0 or not any(win is not None for win in by_win):
            return ()
        return tuple(
            (w / total, win)
            for win, w in sorted(
                by_win.items(), key=lambda kv: (kv[0] is None, kv[0] or 0)
            )
        )

    return _normalize(target_by_win), _normalize(draft_by_win)


@dataclass
class CostSurface2D:
    """Context-aware 2D (B, T) + two-anchor context slope cost model."""

    req_grid: np.ndarray  # [R] sorted active request counts
    token_grid: np.ndarray  # [C] sorted profiled target token counts
    base_grid_ms: np.ndarray  # [R, C] PAVA-monotone verify latency at ref_context_len
    ref_context_len: float
    ctx_slope_per_req_tok_ms: float  # >= 0 extra ms per (active_req * context_tok)
    draft_active_ms: np.ndarray  # [max_num_reqs + 1]
    draft_skip_ms: np.ndarray  # [max_num_reqs + 1]
    cudagraph_limit: int
    tail_slope_ms_per_tok: float = 0.0
    draft_ctx_slope_per_req_tok_ms: float = 0.0
    ordinary_verify_ms: np.ndarray | None = None  # [max_num_reqs + 1] G=0 verify
    commit_base_ms: float = 0.0
    commit_per_req_ms: float = 0.0
    commit_per_tok_ms: float = 0.0
    ctx_windows: CtxWindows = ()
    draft_ctx_windows: CtxWindows = ()

    def _ctx_delta_ms(
        self,
        slope: float,
        windows: CtxWindows,
        num_reqs: int,
        mean_context_len: float,
        context_lens: np.ndarray | None,
    ) -> float:
        if slope <= 0.0 or num_reqs <= 0:
            return 0.0
        if context_lens is not None and len(context_lens) > 0:
            eff = _effective_ctx_delta(context_lens, self.ref_context_len, windows)
            if num_reqs > len(context_lens):
                eff *= float(num_reqs) / float(len(context_lens))
        else:
            eff = float(num_reqs) * _effective_ctx_delta(
                mean_context_len, self.ref_context_len, windows
            )
        return slope * eff

    def estimate_commit_ms(
        self,
        num_decode_reqs: int,
        committed_tokens: float | np.ndarray,
        kappa_commit: float = 1.0,
    ) -> float | np.ndarray:
        """Predict deferred tree KV commit + compaction latency for `(B, A)`."""
        base = self.commit_base_ms + self.commit_per_req_ms * float(num_decode_reqs)
        if isinstance(committed_tokens, np.ndarray):
            raw = base + self.commit_per_tok_ms * committed_tokens.astype(
                np.float64, copy=False
            )
            return np.maximum(raw * kappa_commit, 0.0)
        return max(
            (base + self.commit_per_tok_ms * float(committed_tokens)) * kappa_commit,
            0.0,
        )

    def estimate_verify_ms(
        self,
        num_reqs: int,
        num_non_draft_tokens: int,
        max_draft_budget: int,
        mean_context_len: float,
        kappa_verify: float = 1.0,
        *,
        context_lens: np.ndarray | None = None,
        use_ordinary_zero: bool | None = None,
    ) -> np.ndarray:
        """Predict target verification latency for G = 0..max_draft_budget."""
        ts = np.arange(
            num_non_draft_tokens,
            num_non_draft_tokens + max_draft_budget + 1,
            dtype=np.float64,
        )
        rg = self.req_grid
        if len(rg) == 1 or num_reqs <= rg[0]:
            row = self.base_grid_ms[0]
        elif num_reqs >= rg[-1]:
            row = self.base_grid_ms[-1]
        else:
            hi = int(np.searchsorted(rg, num_reqs, side="left"))
            frac = (num_reqs - rg[hi - 1]) / max(rg[hi] - rg[hi - 1], 1.0)
            row = (1.0 - frac) * self.base_grid_ms[hi - 1] + frac * self.base_grid_ms[
                hi
            ]

        base_ms = _eval_1d_curve(
            self.token_grid,
            row,
            ts,
            cudagraph_limit=self.cudagraph_limit,
            tail_slope=self.tail_slope_ms_per_tok,
        )
        if self.ordinary_verify_ms is not None and (
            use_ordinary_zero
            if use_ordinary_zero is not None
            else (num_non_draft_tokens == num_reqs)
        ):
            ord_idx = min(max(0, num_reqs), len(self.ordinary_verify_ms) - 1)
            base_ms[0] = float(self.ordinary_verify_ms[ord_idx])
        ctx_delta = self._ctx_delta_ms(
            self.ctx_slope_per_req_tok_ms,
            self.ctx_windows,
            num_reqs,
            mean_context_len,
            context_lens,
        )
        return np.maximum((base_ms + ctx_delta) * kappa_verify, 1e-6)

    def estimate_draft_ms(
        self,
        num_reqs: int,
        mean_context_len: float,
        kappa_draft: float = 1.0,
        *,
        context_lens: np.ndarray | None = None,
    ) -> tuple[float, float]:
        """Predict `(draft_active_ms, draft_skip_ms)` at `(num_reqs, ctx)`."""
        req_idx = min(num_reqs, len(self.draft_active_ms) - 1)
        draft_ctx_delta = self._ctx_delta_ms(
            self.draft_ctx_slope_per_req_tok_ms,
            self.draft_ctx_windows,
            num_reqs,
            mean_context_len,
            context_lens,
        )
        draft_active = (
            float(self.draft_active_ms[req_idx]) + draft_ctx_delta
        ) * kappa_draft
        return draft_active, float(self.draft_skip_ms[req_idx]) * kappa_draft


def _build_1d_cost_table(
    limit: int,
    curve: list[tuple[int, float]],
    *,
    cudagraph_limit: int = 0,
    floor: float = 0.0,
) -> np.ndarray:
    xs, ys = np.asarray(curve, dtype=np.float64).T
    return np.maximum(
        _eval_1d_curve(
            xs,
            isotonic_nondecreasing(ys),
            np.arange(limit + 1, dtype=np.float64),
            cudagraph_limit=cudagraph_limit,
        ),
        floor,
    )


def build_cost_tables_from_curves(
    draft_curve: list[tuple[int, float]],
    verify_curve: list[tuple[int, float]],
    max_num_reqs: int,
    max_batch_tokens: int,
    cudagraph_limit: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build 1D cost tables: graph-padded below the capture limit, smooth above."""
    return (
        _build_1d_cost_table(
            max_num_reqs, draft_curve, cudagraph_limit=cudagraph_limit, floor=0.0
        ),
        _build_1d_cost_table(
            max_batch_tokens, verify_curve, cudagraph_limit=cudagraph_limit, floor=1e-6
        ),
    )


def _interp_interior(axis: np.ndarray, vec: np.ndarray) -> None:
    known = ~np.isnan(vec)
    if np.count_nonzero(known) >= 2:
        kx = axis[known]
        interior = (~known) & (axis >= kx[0]) & (axis <= kx[-1])
        if interior.any():
            vec[interior] = np.interp(axis[interior], kx, vec[known])


def _fit_ctx_slope(
    by_key_ctx: Mapping[tuple[Any, ...], Mapping[int, list[float]]],
    ref_ctx: int,
    ctx_windows: CtxWindows,
) -> float:
    num_ms = 0.0
    den_toks = 0.0
    for key, ctx_map in by_key_ctx.items():
        b = key[0]
        vals_lo = ctx_map.get(ref_ctx)
        if not vals_lo or b <= 0:
            continue
        med_lo = float(np.median(vals_lo))
        for ctx_hi, vals_hi in ctx_map.items():
            if ctx_hi <= ref_ctx or not vals_hi:
                continue
            d_ctx = _effective_ctx_delta(float(ctx_hi), float(ref_ctx), ctx_windows)
            if d_ctx > 0.0:
                num_ms += float(np.median(vals_hi)) - med_lo
                den_toks += float(b) * d_ctx
    return max(0.0, num_ms / den_toks) if den_toks > 0.0 else 0.0


def _fit_nonnegative_commit_model(
    samples: list[StepTimingSample],
) -> tuple[float, float, float]:
    """Fit non-negative `(c0, c_b, c_a)` for `commit_ms ~= c0 + c_b*B + c_a*A`."""
    grouped: defaultdict[tuple[int, int], list[float]] = defaultdict(list)
    for s in samples:
        if s.tree_verify and s.commit_ms > 0.0 and s.committed_tokens > 0:
            grouped[(s.num_reqs, s.committed_tokens)].append(s.commit_ms)
    if not grouped:
        return 0.0, 0.0, 0.0
    pts = [(b, a, float(np.median(v))) for (b, a), v in sorted(grouped.items())]
    ys = np.array([y for _, _, y in pts], dtype=np.float64)
    X = np.array([[1.0, float(b), float(a)] for b, a, _ in pts], dtype=np.float64)
    best_rss = float("inf")
    best_coef = np.array([max(0.0, float(np.median(ys))), 0.0, 0.0], dtype=np.float64)
    for mask in range(1, 8):
        cols = [j for j in range(3) if (mask >> j) & 1]
        if len(cols) > len(pts):
            continue
        sol, _, _, _ = np.linalg.lstsq(X[:, cols], ys, rcond=None)
        if np.any(sol < -1e-12):
            continue
        coef = np.zeros(3, dtype=np.float64)
        coef[cols] = np.maximum(sol, 0.0)
        resid = ys - X @ coef
        rss = float(np.dot(resid, resid))
        if rss < best_rss:
            best_rss = rss
            best_coef = coef
    return float(best_coef[0]), float(best_coef[1]), float(best_coef[2])


def build_cost_surface_2d(
    samples: list[StepTimingSample],
    draft_active_table: np.ndarray,
    max_num_reqs: int,
    cudagraph_limit: int,
    *,
    ctx_windows: CtxWindows = (),
    draft_ctx_windows: CtxWindows = (),
) -> CostSurface2D | None:
    """Fit a PAVA-monotone 2D (B, T) + two-anchor context surface from probes."""
    if not samples:
        return None
    verify_samples = [s for s in samples if not s.skip_drafts] or samples
    ctx_lens = {s.context_len for s in verify_samples}
    ref_ctx = select_ref_context_len(verify_samples)

    bt_groups: defaultdict[tuple[int, int], list[float]] = defaultdict(list)
    by_token_ref: defaultdict[int, list[float]] = defaultdict(list)
    verify_by_ctx: defaultdict[
        tuple[int, int, bool, bool], defaultdict[int, list[float]]
    ] = defaultdict(lambda: defaultdict(list))
    draft_by_ctx: defaultdict[tuple[int, int, bool], defaultdict[int, list[float]]] = (
        defaultdict(lambda: defaultdict(list))
    )
    skip_draft_groups: defaultdict[int, list[float]] = defaultdict(list)
    ordinary_groups: defaultdict[int, list[float]] = defaultdict(list)

    for s in samples:
        if s.full_cudagraph and s.skip_drafts:
            skip_draft_groups[s.num_reqs].append(s.drafter_ms)
        if (
            not s.tree_verify
            and s.context_len == ref_ctx
            and s.num_target_tokens == s.num_reqs
        ):
            ordinary_groups[s.num_reqs].append(s.forward_ms)

    has_tree_ref = any(
        s.tree_verify and s.context_len == ref_ctx for s in verify_samples
    )
    separate_ordinary = bool(has_tree_ref and ordinary_groups)

    for s in verify_samples:
        full_cg = bool(s.full_cudagraph)
        tree_v = bool(s.tree_verify)
        verify_by_ctx[(s.num_reqs, s.num_target_tokens, full_cg, tree_v)][
            s.context_len
        ].append(s.forward_ms)
        if full_cg:
            draft_by_ctx[(s.num_reqs, s.num_target_tokens, tree_v)][
                s.context_len
            ].append(s.drafter_ms)
        if (
            s.context_len == ref_ctx or (not full_cg and s.context_len <= ref_ctx)
        ) and (not separate_ordinary or tree_v or not full_cg):
            bt_groups[(s.num_reqs, s.num_target_tokens)].append(s.forward_ms)
            by_token_ref[s.num_target_tokens].append(s.forward_ms)

    if not bt_groups:
        return None

    req_vals = sorted({b for b, _ in bt_groups})
    tok_vals = sorted({t for _, t in bt_groups})
    if len(req_vals) < 2 and len(ctx_lens) < 2 and not skip_draft_groups:
        return None

    req_grid = np.asarray(req_vals, dtype=np.float64)
    tok_grid = np.asarray(tok_vals, dtype=np.float64)
    grid = np.full((len(req_vals), len(tok_vals)), np.nan, dtype=np.float64)
    req_to_i = {b: i for i, b in enumerate(req_vals)}
    tok_to_j = {t: j for j, t in enumerate(tok_vals)}
    for (b, t), vals in bt_groups.items():
        grid[req_to_i[b], tok_to_j[t]] = float(np.median(vals))

    tok_base = isotonic_nondecreasing(
        np.array(
            [float(np.median(by_token_ref[t])) for t in tok_vals], dtype=np.float64
        )
    )
    num_r, num_c = grid.shape
    for r in range(num_r):
        _interp_interior(tok_grid, grid[r])
    for c in range(num_c):
        _interp_interior(req_grid, grid[:, c])
        known = ~np.isnan(grid[:, c])
        if known.any():
            first_r = int(np.flatnonzero(known)[0])
            if first_r > 0:
                grid[:first_r, c] = grid[first_r, c]

    for r in range(num_r):
        if np.isnan(grid[r]).all():
            grid[r, :] = tok_base
            continue
        for c in range(1, num_c):
            if np.isnan(grid[r, c]) and not np.isnan(grid[r, c - 1]):
                grid[r, c] = grid[r, c - 1] + max(0.0, tok_base[c] - tok_base[c - 1])
    for c in range(num_c - 2, -1, -1):
        for r in range(num_r):
            if np.isnan(grid[r, c]) and not np.isnan(grid[r, c + 1]):
                hi = float(grid[r, c + 1])
                est = max(1e-6, hi - max(0.0, tok_base[c + 1] - tok_base[c]))
                if r > 0 and not np.isnan(grid[r - 1, c]):
                    lo = float(grid[r - 1, c])
                    est = min(hi, max(lo, est)) if lo <= hi else hi
                grid[r, c] = est

    base_grid_ms = np.maximum(_project_2d_monotone(grid), 1e-6)
    ctx_slope = _fit_ctx_slope(verify_by_ctx, ref_ctx, ctx_windows)
    draft_ctx_slope = _fit_ctx_slope(draft_by_ctx, ref_ctx, draft_ctx_windows)

    if skip_draft_groups:
        xs, ys = np.asarray(
            [(k, float(np.median(v))) for k, v in sorted(skip_draft_groups.items())],
            dtype=np.float64,
        ).T
        draft_skip_ms = np.clip(
            _eval_1d_curve(
                xs,
                isotonic_nondecreasing(ys),
                np.arange(max_num_reqs + 1, dtype=np.float64),
                step_below_limit=False,
            ),
            0.0,
            draft_active_table,
        )
    else:
        draft_skip_ms = np.zeros(max_num_reqs + 1, dtype=np.float64)

    tail_slope = 0.0
    if len(tok_grid) >= 2:
        above = (
            np.flatnonzero(tok_grid > cudagraph_limit)
            if cudagraph_limit
            else np.empty(0, dtype=np.intp)
        )
        i0, i1 = (
            (int(above[-2]), int(above[-1]))
            if len(above) >= 2
            else (len(tok_grid) - 2, len(tok_grid) - 1)
        )
        tail_slope = max(
            0.0,
            float(
                (tok_base[i1] - tok_base[i0]) / max(tok_grid[i1] - tok_grid[i0], 1.0)
            ),
        )

    ordinary_verify_ms = (
        _build_1d_cost_table(
            max_num_reqs,
            [(b, float(np.median(v))) for b, v in sorted(ordinary_groups.items())],
            cudagraph_limit=cudagraph_limit,
            floor=1e-6,
        )
        if separate_ordinary
        else None
    )

    commit_base_ms, commit_per_req_ms, commit_per_tok_ms = (
        _fit_nonnegative_commit_model(samples)
    )

    return CostSurface2D(
        req_grid=req_grid,
        token_grid=tok_grid,
        base_grid_ms=base_grid_ms,
        ref_context_len=float(ref_ctx),
        ctx_slope_per_req_tok_ms=ctx_slope,
        draft_active_ms=draft_active_table.astype(np.float64, copy=True),
        draft_skip_ms=draft_skip_ms,
        cudagraph_limit=cudagraph_limit,
        tail_slope_ms_per_tok=tail_slope,
        draft_ctx_slope_per_req_tok_ms=draft_ctx_slope,
        ordinary_verify_ms=ordinary_verify_ms,
        commit_base_ms=commit_base_ms,
        commit_per_req_ms=commit_per_req_ms,
        commit_per_tok_ms=commit_per_tok_ms,
        ctx_windows=ctx_windows,
        draft_ctx_windows=draft_ctx_windows,
    )
