# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure numerical 2D cost surface and online EMA helpers for adaptive verification."""

from __future__ import annotations

import bisect
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, overload

import numpy as np

from vllm.v1.worker.gpu.spec_decode.verification_plan import (
    ProposalMode,
    VerifyLayout,
)

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.async_utils import StepTimingSample

_LIVE_EMA_ALPHA = 0.08
_LIVE_EMA_NOISE_FLOOR_MS = 0.005
_LIVE_MAX_LOG_DELTA = math.log(4.0)
_LIVE_KAPPA_MIN = 0.25
_LIVE_KAPPA_MAX = 6.0
_MIN_LATENCY_MS = 1e-6

CtxWindows = tuple[tuple[float, int | None], ...]
FullGraphLine = tuple[np.ndarray, np.ndarray, float]
BaseGrid2D = tuple[np.ndarray, np.ndarray, np.ndarray, float]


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


def _effective_ctx_deltas(
    ctx: float | np.ndarray,
    ref_ctx: float,
    ctx_windows: CtxWindows = (),
) -> np.ndarray:
    """Per-request layer-weighted KV context growth above `ref_ctx`."""
    lens = np.atleast_1d(np.asarray(ctx, dtype=np.float64))
    if lens.size == 0:
        return np.zeros(0, dtype=np.float64)
    if not ctx_windows:
        return np.maximum(0.0, lens - ref_ctx)
    total = np.zeros_like(lens, dtype=np.float64)
    for weight, window in ctx_windows:
        if window is None:
            total += weight * np.maximum(0.0, lens - ref_ctx)
        elif window > 0:
            win = float(window)
            total += weight * np.maximum(0.0, np.minimum(lens, win) - min(ref_ctx, win))
    return total


def _effective_ctx_delta(
    ctx: float | np.ndarray,
    ref_ctx: float,
    ctx_windows: CtxWindows = (),
) -> float:
    """Layer-weighted KV context growth above `ref_ctx` (summed for arrays)."""
    return float(_effective_ctx_deltas(ctx, ref_ctx, ctx_windows).sum())


def _prefill_attn_pairs(
    q: float | np.ndarray,
    c: float | np.ndarray,
    ctx_windows: CtxWindows = (),
) -> np.ndarray:
    """Layer-weighted causal attention pairs for prefill chunks of length `q`
    starting at prior context `c`, respecting finite sliding windows."""
    qv = np.maximum(0.0, np.atleast_1d(np.asarray(q, dtype=np.float64)))
    cv = np.maximum(0.0, np.atleast_1d(np.asarray(c, dtype=np.float64)))
    if qv.size == 0:
        return np.zeros(0, dtype=np.float64)
    if not ctx_windows:
        return qv * (cv + 0.5 * qv)
    total = np.zeros_like(qv, dtype=np.float64)
    for weight, window in ctx_windows:
        if window is None:
            total += weight * (qv * (cv + 0.5 * qv))
        elif window > 0:
            win = float(window)
            c_lo = np.minimum(cv, win)
            c_hi = np.minimum(cv + qv, win)
            span1 = np.maximum(0.0, c_hi - c_lo)
            span2 = np.maximum(0.0, qv - span1)
            total += weight * (span1 * (c_lo + 0.5 * span1) + span2 * win)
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
    pad_cost_ratio: float = 1.0,
    tail_slope: float = 0.0,
) -> np.ndarray:
    """Evaluate 1D cost curve: blended pad/linear below capture limit, linear above."""
    if step_below_limit:
        idx = np.searchsorted(xs, queries, side="left")
        y_step = ys[np.minimum(idx, len(xs) - 1)]
        if pad_cost_ratio < 1.0:
            y_lin = np.interp(queries, xs, ys)
            out = (1.0 - pad_cost_ratio) * y_lin + pad_cost_ratio * y_step
        else:
            out = y_step.copy()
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


def _normalized_finite_windows(ctx_windows: CtxWindows) -> CtxWindows:
    """Return finite sliding windows normalized so their weights sum to 1."""
    fin = [(w, win) for w, win in ctx_windows if win is not None and win > 0]
    w_sum = sum(w for w, _ in fin)
    return tuple((w / w_sum, win) for w, win in fin) if w_sum > 0.0 else ()


def update_kappa_ema(kappa: float, actual_ms: float, pred_ms: float) -> float:
    """Winsorized log-scale multiplicative EMA relative to calibrated pred."""
    if pred_ms <= 0.0 or actual_ms <= 0.0:
        return kappa
    new_k, _ = update_kappa_pair_ema(kappa, 1.0, actual_ms, pred_ms, 0.0)
    return new_k


def update_kappa_pair_ema(
    kappa_base: float,
    kappa_ctx: float,
    actual_ms: float,
    pred_base_ms: float,
    pred_ctx_ms: float,
) -> tuple[float, float]:
    """Responsibility-weighted log-EMA decoupling token compute vs context KV."""
    raw_base = max(0.0, pred_base_ms)
    raw_ctx = max(0.0, pred_ctx_ms)
    raw_tot = raw_base + raw_ctx
    if actual_ms <= 0.0 or raw_tot <= 0.0:
        return kappa_base, kappa_ctx
    p_tot = max(kappa_base * raw_base + kappa_ctx * raw_ctx, 1e-6)
    rel = (actual_ms + _LIVE_EMA_NOISE_FLOOR_MS) / (p_tot + _LIVE_EMA_NOISE_FLOOR_MS)
    log_delta = max(
        -_LIVE_MAX_LOG_DELTA, min(_LIVE_MAX_LOG_DELTA, math.log(max(rel, 1e-6)))
    )
    # Fixed per-shape direction from unscaled components prevents symmetric
    # timing noise from ratcheting kappa_base vs kappa_ctx on a single shape.
    w_base = raw_base / raw_tot
    w_ctx = raw_ctx / raw_tot
    new_base = max(
        _LIVE_KAPPA_MIN,
        min(
            _LIVE_KAPPA_MAX,
            kappa_base * math.exp(_LIVE_EMA_ALPHA * w_base * log_delta),
        ),
    )
    new_ctx = max(
        _LIVE_KAPPA_MIN,
        min(
            _LIVE_KAPPA_MAX,
            kappa_ctx * math.exp(_LIVE_EMA_ALPHA * w_ctx * log_delta),
        ),
    )
    return new_base, new_ctx


def _layer_sliding_window(layer_obj: Any, group_reach: int) -> int | None:
    sw = layer_obj.impl.sliding_window if layer_obj is not None else None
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
        if not grp.uses_slot_mapping or grp.host_resident:
            continue
        group_reach = int(grp.sliding_window_reach)
        for layer_name, spec in grp.kv_cache_specs.items():
            if type(spec).__name__ == "MambaSpec" or not spec.uses_slot_mapping:
                continue
            unpadded = int(spec.unpadded_page_size_bytes)
            block_sz = max(1, int(spec.block_size))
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
class ChainVerifySurface:
    """Factorized ordinary-chain (`tree_verify=False`) verification surface."""

    full_graph_lines: dict[int, FullGraphLine] | None = None
    identified_caps: frozenset[int] = frozenset()
    base_grid: BaseGrid2D | None = None
    eager_grid: BaseGrid2D | None = None
    ref_context_len: float | None = None
    ctx_slope_per_req_tok_ms: float | None = None
    swa_ctx_slope_ms: float = 0.0
    swa_split_fitted: bool = False
    ctx_serial_tokens: np.ndarray | None = None
    ctx_serial_slopes: np.ndarray | None = None
    eager_ctx_slope_per_req_tok_ms: float | None = None
    eager_swa_ctx_slope_ms: float = 0.0
    eager_swa_split_fitted: bool = False
    _full_caps: tuple[int, ...] = field(default=(), init=False, repr=False)

    def __post_init__(self) -> None:
        if self.swa_ctx_slope_ms > 0.0:
            self.swa_split_fitted = True
        if self.eager_swa_ctx_slope_ms > 0.0:
            self.eager_swa_split_fitted = True
        self._full_caps = (
            tuple(sorted(self.full_graph_lines)) if self.full_graph_lines else ()
        )


@dataclass
class CostSurface2D:
    """Mode-separated 2D (B, T) + work-span context cost model."""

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
    draft_ctx_serial_reqs: np.ndarray | None = None
    draft_ctx_serial_slopes: np.ndarray | None = None
    ordinary_verify_ms: np.ndarray | None = None  # [max_num_reqs + 1] G=0 verify
    commit_base_ms: float = 0.0
    commit_per_req_ms: float = 0.0
    commit_per_tok_ms: float = 0.0
    ctx_windows: CtxWindows = ()
    draft_ctx_windows: CtxWindows = ()
    swa_ctx_slope_ms: float = 0.0
    swa_split_fitted: bool = False
    ctx_serial_tokens: np.ndarray | None = None
    ctx_serial_slopes: np.ndarray | None = None
    eager_ctx_slope_per_req_tok_ms: float | None = None
    eager_swa_ctx_slope_ms: float = 0.0
    eager_swa_split_fitted: bool = False
    pad_cost_ratio: float = 1.0
    capture_sizes: np.ndarray | None = None
    # Mode-separated base pricing (populated when capture_sizes is supplied):
    #   full_graph_lines[C] = (bs_C, a_C, d_C) -> interp(B, bs_C, a_C) + d_C * T
    #   eager_base_grid = (req_grid, tok_grid, base_grid_ms, tail_slope)
    full_graph_lines: dict[int, FullGraphLine] | None = None
    eager_base_grid: BaseGrid2D | None = None
    eager_ordinary_grid: BaseGrid2D | None = None
    # Factorized ordinary-chain verify and per-proposal-mode draft surfaces.
    chain_verify: ChainVerifySurface | None = None
    draft_chain_ms: np.ndarray | None = None
    draft_tok_slope_ms: float = 0.0
    prefill_tree_excess_per_pair_ms: float = 0.0
    has_skip_draft_probes: bool = True
    _full_caps: tuple[int, ...] = field(default=(), init=False, repr=False)
    _main_lut: tuple[np.ndarray, np.ndarray, np.ndarray] | None = field(
        default=None, init=False, repr=False
    )
    _chain_lut: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = field(
        default=None, init=False, repr=False
    )

    def __post_init__(self) -> None:
        if self.swa_ctx_slope_ms > 0.0:
            self.swa_split_fitted = True
        self._full_caps = (
            tuple(sorted(self.full_graph_lines)) if self.full_graph_lines else ()
        )
        self._build_static_luts()

    def _build_static_luts(self) -> None:
        """Precompute O(1) `(B, T) -> (a_C(B), d_C)` lookup tables for FULL graphs."""
        max_b = max(1, len(self.draft_active_ms) - 1)
        if max_b > 4096:
            return
        b_grid = np.arange(max_b + 1, dtype=np.float64)
        if self.full_graph_lines and self._full_caps:
            full_cap_max = (
                min(self.cudagraph_limit, self._full_caps[-1])
                if self.cudagraph_limit > 0
                else self._full_caps[-1]
            )
            if 0 < full_cap_max <= 4096:
                caps_arr = np.asarray(self._full_caps, dtype=np.float64)
                t_lut = np.searchsorted(
                    caps_arr, np.arange(full_cap_max + 1, dtype=np.float64), side="left"
                ).astype(np.int32)
                num_c = len(self._full_caps)
                a_tab = np.empty((max_b + 1, num_c), dtype=np.float64)
                d_arr = np.empty(num_c, dtype=np.float64)
                for idx, cap in enumerate(self._full_caps):
                    bs_c, a_c, d_c = self.full_graph_lines[cap]
                    a_tab[:, idx] = np.interp(b_grid, bs_c, a_c)
                    d_arr[idx] = d_c
                self._main_lut = (t_lut, a_tab, d_arr)

        cv = self.chain_verify
        if cv is not None and cv.full_graph_lines:
            caps_all = (
                self.capture_sizes
                if self.capture_sizes is not None and len(self.capture_sizes) > 0
                else None
            )
            full_cap_max = (
                min(self.cudagraph_limit, int(caps_all[-1]))
                if self.cudagraph_limit > 0 and caps_all is not None
                else (
                    int(caps_all[-1])
                    if caps_all is not None
                    else (cv._full_caps[-1] if cv._full_caps else self.cudagraph_limit)
                )
            )
            if 0 < full_cap_max <= 4096 and caps_all is not None:
                t_vals = np.arange(full_cap_max + 1, dtype=np.float64)
                snapped_idx = np.minimum(
                    np.searchsorted(caps_all, t_vals, side="left"),
                    len(caps_all) - 1,
                ).astype(np.int32)
                num_c = len(caps_all)
                a_tab = np.zeros((max_b + 1, num_c), dtype=np.float64)
                d_arr = np.zeros(num_c, dtype=np.float64)
                has_b = np.zeros((max_b + 1, num_c), dtype=bool)
                for idx, cap_f in enumerate(caps_all):
                    line = cv.full_graph_lines.get(int(cap_f))
                    if line is None:
                        continue
                    bs_c, a_c, d_c = line
                    a_tab[:, idx] = np.interp(b_grid, bs_c, a_c)
                    d_arr[idx] = d_c
                    has_b[:, idx] = (b_grid >= float(bs_c[0])) & (
                        b_grid <= float(bs_c[-1])
                    )
                self._chain_lut = (snapped_idx, a_tab, d_arr, has_b)

    @property
    def has_chain_surface(self) -> bool:
        return self.chain_verify is not None

    def _snap_full_graph(self, num_tokens: float) -> int | None:
        caps = self._full_caps
        if not caps:
            return None
        idx = bisect.bisect_left(caps, num_tokens)
        return caps[idx] if idx < len(caps) else None

    def _snap_cap(self, num_tokens: float) -> int:
        caps_all = (
            self.capture_sizes
            if self.capture_sizes is not None and len(self.capture_sizes) > 0
            else None
        )
        if caps_all is None:
            return int(num_tokens)
        idx = min(
            int(np.searchsorted(caps_all, float(num_tokens), side="left")),
            len(caps_all) - 1,
        )
        return int(caps_all[idx])

    def has_active_token_cost_in_graph(
        self,
        graph_tokens: int,
        *,
        verify_layout: VerifyLayout = VerifyLayout.TREE,
    ) -> bool:
        """Whether latency inside `graph_tokens` FULL graph varies with active T."""
        cv = self.chain_verify
        if (
            verify_layout == VerifyLayout.ORDINARY_CHAIN
            and cv is not None
            and cv.full_graph_lines is not None
        ):
            cap = self._snap_cap(float(graph_tokens))
            line = cv.full_graph_lines.get(cap)
            # Treat an unmeasured or single-point (unidentified slope) chain
            # bucket conservatively as non-flat so DP refill evaluates the
            # objective rather than assuming zero active-token cost.
            if line is None or cap not in cv.identified_caps:
                return True
            return line[2] > 0.0
        if self.full_graph_lines is not None:
            full_cap = self._snap_full_graph(float(graph_tokens))
            return full_cap is not None and self.full_graph_lines[full_cap][2] > 0.0
        return self.pad_cost_ratio < 1.0

    @staticmethod
    def _eval_2d_grid(
        req_grid: np.ndarray,
        tok_grid: np.ndarray,
        base_grid_ms: np.ndarray,
        num_reqs: int,
        ts: np.ndarray,
        *,
        cudagraph_limit: int,
        step_below_limit: bool,
        pad_cost_ratio: float,
        tail_slope: float,
        extrapolate_below: bool = False,
    ) -> np.ndarray:
        if len(req_grid) == 1 or num_reqs <= req_grid[0]:
            row = base_grid_ms[0]
        elif num_reqs >= req_grid[-1]:
            row = base_grid_ms[-1]
        else:
            hi = int(np.searchsorted(req_grid, num_reqs, side="left"))
            frac = (num_reqs - req_grid[hi - 1]) / max(
                req_grid[hi] - req_grid[hi - 1], 1.0
            )
            row = (1.0 - frac) * base_grid_ms[hi - 1] + frac * base_grid_ms[hi]
        out = _eval_1d_curve(
            tok_grid,
            row,
            ts,
            cudagraph_limit=cudagraph_limit,
            step_below_limit=step_below_limit,
            pad_cost_ratio=pad_cost_ratio,
            tail_slope=tail_slope,
        )
        if extrapolate_below and len(tok_grid) >= 2:
            before = ts < tok_grid[0]
            if before.any():
                lo_slope = max(
                    0.0, float((row[1] - row[0]) / max(tok_grid[1] - tok_grid[0], 1.0))
                )
                out[before] = np.maximum(
                    1e-6, row[0] - lo_slope * (tok_grid[0] - ts[before])
                )
        return out

    def _eval_eager_base(self, num_reqs: int, ts_eager: np.ndarray) -> np.ndarray:
        """Evaluate eager verify base latency, keeping tree eager >= ordinary
        eager and continuous across both support boundaries `[t_lo, t_hi]`."""
        if self.eager_base_grid is None:
            return self._eval_2d_grid(
                self.req_grid,
                self.token_grid,
                self.base_grid_ms,
                num_reqs,
                ts_eager,
                cudagraph_limit=self.cudagraph_limit,
                step_below_limit=False,
                pad_cost_ratio=self.pad_cost_ratio,
                tail_slope=self.tail_slope_ms_per_tok,
            )
        e_req, e_tok, e_grid, e_slope = self.eager_base_grid
        if (
            self.eager_ordinary_grid is None
            or self.eager_base_grid is self.eager_ordinary_grid
            or len(e_tok) == 0
            or len(e_req) == 0
        ):
            return self._eval_2d_grid(
                e_req,
                e_tok,
                e_grid,
                num_reqs,
                ts_eager,
                cudagraph_limit=0,
                step_below_limit=False,
                pad_cost_ratio=0.0,
                tail_slope=e_slope,
                extrapolate_below=True,
            )
        eo_req, eo_tok, eo_grid, eo_slope = self.eager_ordinary_grid
        ord_vals = self._eval_2d_grid(
            eo_req,
            eo_tok,
            eo_grid,
            num_reqs,
            ts_eager,
            cudagraph_limit=0,
            step_below_limit=False,
            pad_cost_ratio=0.0,
            tail_slope=eo_slope,
            extrapolate_below=True,
        )
        t_lo = float(e_tok[0])
        t_hi = float(e_tok[-1])
        b_anchor = int(np.clip(num_reqs, int(e_req[0]), int(e_req[-1])))
        bounds = np.array([t_lo, t_hi], dtype=np.float64)
        tree_bounds = self._eval_2d_grid(
            e_req,
            e_tok,
            e_grid,
            b_anchor,
            bounds,
            cudagraph_limit=0,
            step_below_limit=False,
            pad_cost_ratio=0.0,
            tail_slope=e_slope,
        )
        ord_bounds = self._eval_2d_grid(
            eo_req,
            eo_tok,
            eo_grid,
            b_anchor,
            bounds,
            cudagraph_limit=0,
            step_below_limit=False,
            pad_cost_ratio=0.0,
            tail_slope=eo_slope,
            extrapolate_below=True,
        )
        delta_lo = max(0.0, float(tree_bounds[0] - ord_bounds[0]))
        delta_hi = max(0.0, float(tree_bounds[1] - ord_bounds[1]))
        if float(num_reqs) < float(e_req[0]) or float(num_reqs) > float(e_req[-1]):
            return ord_vals + delta_lo
        out = np.empty_like(ts_eager, dtype=np.float64)
        below = ts_eager < t_lo
        above = ts_eager > t_hi
        mid = ~(below | above)
        if below.any():
            out[below] = ord_vals[below] + delta_lo
        if mid.any():
            tree_mid = self._eval_2d_grid(
                e_req,
                e_tok,
                e_grid,
                num_reqs,
                ts_eager[mid],
                cudagraph_limit=0,
                step_below_limit=False,
                pad_cost_ratio=0.0,
                tail_slope=e_slope,
            )
            out[mid] = np.maximum(ord_vals[mid], tree_mid)
        if above.any():
            out[above] = ord_vals[above] + delta_hi
        return out

    def _eval_base_ms(
        self, num_reqs: int, ts: np.ndarray, use_cudagraph: bool
    ) -> np.ndarray:
        if self.full_graph_lines is None or not self._full_caps:
            if not use_cudagraph and self.eager_base_grid is not None:
                return self._eval_eager_base(num_reqs, ts)
            if (
                use_cudagraph
                and self.cudagraph_limit > 0
                and self.eager_base_grid is not None
                and (ts > self.cudagraph_limit).any()
            ):
                out = np.empty_like(ts, dtype=np.float64)
                in_cg = ts <= self.cudagraph_limit
                if in_cg.any():
                    out[in_cg] = self._eval_2d_grid(
                        self.req_grid,
                        self.token_grid,
                        self.base_grid_ms,
                        num_reqs,
                        ts[in_cg],
                        cudagraph_limit=self.cudagraph_limit,
                        step_below_limit=True,
                        pad_cost_ratio=self.pad_cost_ratio,
                        tail_slope=self.tail_slope_ms_per_tok,
                    )
                out[~in_cg] = self._eval_eager_base(num_reqs, ts[~in_cg])
                return out
            return self._eval_2d_grid(
                self.req_grid,
                self.token_grid,
                self.base_grid_ms,
                num_reqs,
                ts,
                cudagraph_limit=self.cudagraph_limit,
                step_below_limit=use_cudagraph,
                pad_cost_ratio=self.pad_cost_ratio,
                tail_slope=self.tail_slope_ms_per_tok,
            )

        out = np.empty_like(ts, dtype=np.float64)
        full_cap_max = (
            min(self.cudagraph_limit, self._full_caps[-1])
            if self.cudagraph_limit > 0
            else self._full_caps[-1]
        )
        full_mask = (
            ts <= full_cap_max if use_cudagraph else np.zeros(len(ts), dtype=bool)
        )
        if full_mask.any():
            ts_full = ts[full_mask]
            lut = self._main_lut
            if (
                lut is not None
                and 0 <= num_reqs < lut[1].shape[0]
                and float(ts_full.min()) >= 0.0
                and float(ts_full.max()) < float(len(lut[0]))
                and np.all(ts_full == np.floor(ts_full))
            ):
                t_lut, a_tab, d_arr = lut
                c_idx = t_lut[ts_full.astype(np.intp)]
                out[full_mask] = np.maximum(
                    a_tab[num_reqs, c_idx] + d_arr[c_idx] * ts_full, 1e-6
                )
            else:
                caps_arr = np.asarray(self._full_caps, dtype=np.float64)
                cap_idxs = np.searchsorted(caps_arr, ts_full, side="left")
                full_vals = np.empty_like(ts_full, dtype=np.float64)
                for idx in np.unique(cap_idxs):
                    cap = self._full_caps[int(idx)]
                    bs_c, a_c, d_c = self.full_graph_lines[cap]
                    sel = cap_idxs == idx
                    base_b = float(np.interp(float(num_reqs), bs_c, a_c))
                    full_vals[sel] = np.maximum(base_b + d_c * ts_full[sel], 1e-6)
                out[full_mask] = full_vals

        eager_mask = ~full_mask
        if eager_mask.any():
            out[eager_mask] = self._eval_eager_base(num_reqs, ts[eager_mask])
        return out

    def _eval_chain_base_ms(
        self, num_reqs: int, ts: np.ndarray, use_cudagraph: bool
    ) -> np.ndarray:
        """Evaluate ordinary-chain verification latency `(tree_verify=False)`."""
        cv = self.chain_verify
        if cv is None:
            return self._eval_base_ms(num_reqs, ts, use_cudagraph)

        out = np.empty_like(ts, dtype=np.float64)
        caps_all = (
            self.capture_sizes
            if self.capture_sizes is not None and len(self.capture_sizes) > 0
            else None
        )
        full_cap_max = (
            min(self.cudagraph_limit, int(caps_all[-1]))
            if self.cudagraph_limit > 0 and caps_all is not None
            else (
                int(caps_all[-1])
                if caps_all is not None
                else (cv._full_caps[-1] if cv._full_caps else self.cudagraph_limit)
            )
        )
        full_mask = (
            (ts <= full_cap_max if full_cap_max > 0 else np.ones(len(ts), dtype=bool))
            if use_cudagraph
            else np.zeros(len(ts), dtype=bool)
        )
        if full_mask.any():
            ts_full = ts[full_mask]
            c_lut = self._chain_lut
            if (
                c_lut is not None
                and 0 <= num_reqs < c_lut[1].shape[0]
                and float(ts_full.min()) >= 0.0
                and float(ts_full.max()) < float(len(c_lut[0]))
                and np.all(ts_full == np.floor(ts_full))
            ):
                t_lut, a_tab, d_arr, has_b = c_lut
                c_idx = t_lut[ts_full.astype(np.intp)]
                handled = has_b[num_reqs, c_idx]
                full_vals = np.maximum(
                    a_tab[num_reqs, c_idx] + d_arr[c_idx] * ts_full, _MIN_LATENCY_MS
                )
                rem = ~handled
                if rem.any():
                    if cv.base_grid is not None:
                        c_req, c_tok, c_grid, c_slope = cv.base_grid
                        assert caps_all is not None
                        query_ts = caps_all[c_idx[rem]]
                        full_vals[rem] = self._eval_2d_grid(
                            c_req,
                            c_tok,
                            c_grid,
                            num_reqs,
                            query_ts,
                            cudagraph_limit=0,
                            step_below_limit=False,
                            pad_cost_ratio=0.0,
                            tail_slope=c_slope,
                            extrapolate_below=True,
                        )
                    else:
                        full_vals[rem] = self._eval_base_ms(
                            num_reqs, ts_full[rem], True
                        )
                out[full_mask] = full_vals
            else:
                if caps_all is not None:
                    snapped_idx = np.minimum(
                        np.searchsorted(caps_all, ts_full, side="left"),
                        len(caps_all) - 1,
                    )
                    snapped_caps = caps_all[snapped_idx].astype(np.int64)
                else:
                    snapped_caps = ts_full.astype(np.int64)
                full_vals = np.empty_like(ts_full, dtype=np.float64)
                handled = np.zeros(len(ts_full), dtype=bool)
                if cv.full_graph_lines:
                    for cap_val in np.unique(snapped_caps):
                        cap_i = int(cap_val)
                        if cap_i in cv.full_graph_lines:
                            bs_c, a_c, d_c = cv.full_graph_lines[cap_i]
                            # Guard against extrapolating outside a sparse line's
                            # measured request-count support (falls back to the
                            # joint 2D monotone grid which carries large-B anchors).
                            if float(bs_c[0]) <= float(num_reqs) <= float(bs_c[-1]):
                                sel = snapped_caps == cap_val
                                base_b = float(np.interp(float(num_reqs), bs_c, a_c))
                                full_vals[sel] = np.maximum(
                                    base_b + d_c * ts_full[sel], _MIN_LATENCY_MS
                                )
                                handled[sel] = True
                rem = ~handled
                if rem.any():
                    if cv.base_grid is not None:
                        c_req, c_tok, c_grid, c_slope = cv.base_grid
                        query_ts = (
                            snapped_caps[rem].astype(np.float64)
                            if caps_all is not None
                            else ts_full[rem]
                        )
                        full_vals[rem] = self._eval_2d_grid(
                            c_req,
                            c_tok,
                            c_grid,
                            num_reqs,
                            query_ts,
                            cudagraph_limit=0,
                            step_below_limit=False,
                            pad_cost_ratio=0.0,
                            tail_slope=c_slope,
                            extrapolate_below=True,
                        )
                    else:
                        full_vals[rem] = self._eval_base_ms(
                            num_reqs, ts_full[rem], True
                        )
                out[full_mask] = full_vals

        eager_mask = ~full_mask
        if eager_mask.any():
            eager_grid = (
                cv.eager_grid if cv.eager_grid is not None else self.eager_ordinary_grid
            )
            if eager_grid is not None:
                e_req, e_tok, e_grid, e_slope = eager_grid
                out[eager_mask] = self._eval_2d_grid(
                    e_req,
                    e_tok,
                    e_grid,
                    num_reqs,
                    ts[eager_mask],
                    cudagraph_limit=0,
                    step_below_limit=False,
                    pad_cost_ratio=0.0,
                    tail_slope=e_slope,
                    extrapolate_below=True,
                )
            else:
                out[eager_mask] = self._eval_eager_base(num_reqs, ts[eager_mask])
        return out

    @overload
    def estimate_commit_ms(
        self,
        num_decode_reqs: int,
        committed_tokens: float,
        kappa_commit: float = 1.0,
    ) -> float: ...

    @overload
    def estimate_commit_ms(
        self,
        num_decode_reqs: int,
        committed_tokens: np.ndarray,
        kappa_commit: float = 1.0,
    ) -> np.ndarray: ...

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

    def estimate_prefill_tree_excess_ms(
        self,
        non_draft_tokens: np.ndarray,
        context_lens: np.ndarray,
    ) -> float:
        """Measured Triton-vs-native excess latency for multi-token prefill rows."""
        rate = self.prefill_tree_excess_per_pair_ms
        if rate <= 0.0 or len(non_draft_tokens) == 0:
            return 0.0
        q = np.asarray(non_draft_tokens, dtype=np.float64)
        pref = q > 1.0
        if not np.any(pref):
            return 0.0
        qp = q[pref]
        cp = np.maximum(0.0, np.asarray(context_lens, dtype=np.float64)[pref])
        return rate * float(_prefill_attn_pairs(qp, cp, self.ctx_windows).sum())

    def _eval_serial_slope(
        self,
        ts: np.ndarray,
        *,
        serial_tokens: np.ndarray | None = None,
        serial_slopes: np.ndarray | None = None,
    ) -> np.ndarray:
        """Step-evaluated per-CUDA-graph single-request serial slope gamma(T_cg)."""
        toks = self.ctx_serial_tokens if serial_tokens is None else serial_tokens
        slopes = self.ctx_serial_slopes if serial_slopes is None else serial_slopes
        if toks is None or slopes is None or len(toks) == 0:
            return np.zeros_like(ts, dtype=np.float64)
        caps = self.capture_sizes
        if caps is not None and len(caps) > 0:
            # Snap each token count to its executing CUDA graph bucket first,
            # then carry forward from the last measured bucket <= T_cg so a
            # jump measured at a larger bucket never smears backward onto an
            # earlier distinct graph bucket (e.g. dense T=3 before T=4).
            cg_idx = np.minimum(np.searchsorted(caps, ts, side="left"), len(caps) - 1)
            cg_ts = caps[cg_idx]
            idx = np.maximum(0, np.searchsorted(toks, cg_ts, side="right") - 1)
        else:
            idx = np.minimum(np.searchsorted(toks, ts, side="left"), len(slopes) - 1)
        out = slopes[idx].astype(np.float64, copy=True)
        if self.cudagraph_limit > 0:
            # Eager mode above cudagraph_limit re-enables dynamic FA split-KV.
            out[ts > self.cudagraph_limit] = 0.0
        return out

    def _full_cg_limit_for_layout(self, verify_layout: VerifyLayout) -> int:
        """Maximum token count eligible for FULL CUDA graphs under `verify_layout`."""
        cv = self.chain_verify
        if verify_layout != VerifyLayout.TREE and cv is not None:
            caps_all = (
                self.capture_sizes
                if self.capture_sizes is not None and len(self.capture_sizes) > 0
                else None
            )
            if self.cudagraph_limit > 0 and caps_all is not None:
                return min(self.cudagraph_limit, int(caps_all[-1]))
            if caps_all is not None:
                return int(caps_all[-1])
            return cv._full_caps[-1] if cv._full_caps else self.cudagraph_limit
        if self._full_caps:
            return (
                min(self.cudagraph_limit, self._full_caps[-1])
                if self.cudagraph_limit > 0
                else self._full_caps[-1]
            )
        return self.cudagraph_limit

    def _eval_verify_ctx_ms(
        self,
        num_reqs: int,
        ts: np.ndarray,
        mean_context_len: float,
        *,
        context_lens: np.ndarray | None = None,
        use_cudagraph: bool = True,
        use_chain_ctx: bool = False,
    ) -> np.ndarray:
        """Compute context KV read latency vector without recomputing base_ms."""
        cv = self.chain_verify
        ref_ctx = (
            float(cv.ref_context_len)
            if (use_chain_ctx and cv is not None and cv.ref_context_len is not None)
            else self.ref_context_len
        )
        if use_chain_ctx and cv is not None and cv.ctx_slope_per_req_tok_ms is not None:
            ctx_slope = float(cv.ctx_slope_per_req_tok_ms)
            swa_slope = cv.swa_ctx_slope_ms
            swa_fitted = cv.swa_split_fitted
            serial_tokens = cv.ctx_serial_tokens
            serial_slopes = cv.ctx_serial_slopes
        else:
            ctx_slope = self.ctx_slope_per_req_tok_ms
            swa_slope = self.swa_ctx_slope_ms
            swa_fitted = self.swa_split_fitted
            serial_tokens = self.ctx_serial_tokens
            serial_slopes = self.ctx_serial_slopes

        if use_chain_ctx and cv is not None:
            eager_ctx_slope = cv.eager_ctx_slope_per_req_tok_ms
            eager_swa_slope = cv.eager_swa_ctx_slope_ms
            eager_swa_fitted = cv.eager_swa_split_fitted
        elif self.eager_ctx_slope_per_req_tok_ms is not None:
            eager_ctx_slope = self.eager_ctx_slope_per_req_tok_ms
            eager_swa_slope = self.eager_swa_ctx_slope_ms
            eager_swa_fitted = self.eager_swa_split_fitted
        elif cv is not None and cv.eager_ctx_slope_per_req_tok_ms is not None:
            # Symmetric fallback when eager tree ctx probes were absent:
            # inherit eager ctx slope rather than freezing TREE at FULL slope.
            eager_ctx_slope = cv.eager_ctx_slope_per_req_tok_ms
            eager_swa_slope = cv.eager_swa_ctx_slope_ms
            eager_swa_fitted = cv.eager_swa_split_fitted
        else:
            eager_ctx_slope = None
            eager_swa_slope = 0.0
            eager_swa_fitted = False
        full_cap_max = self._full_cg_limit_for_layout(
            VerifyLayout.ORDINARY_CHAIN if use_chain_ctx else VerifyLayout.TREE
        )
        eager_only = (
            full_cap_max <= 0 and not self._full_caps and self.cudagraph_limit <= 0
        )
        full_mask = (
            (
                ts <= full_cap_max
                if full_cap_max > 0
                else (
                    np.zeros(len(ts), dtype=bool)
                    if eager_only
                    else np.ones(len(ts), dtype=bool)
                )
            )
            if use_cudagraph
            else np.zeros(len(ts), dtype=bool)
        )
        use_eager_override = eager_ctx_slope is not None and bool((~full_mask).any())
        split_swa = swa_fitted and bool(self.ctx_windows)
        use_two_regime = (
            (use_cudagraph and serial_tokens is not None)
            or split_swa
            or use_eager_override
        )
        if num_reqs <= 0:
            return np.zeros_like(ts, dtype=np.float64)
        if not use_two_regime:
            if context_lens is not None and len(context_lens) > 0:
                eff = _effective_ctx_delta(context_lens, ref_ctx, self.ctx_windows)
                if num_reqs > len(context_lens):
                    eff *= float(num_reqs) / float(len(context_lens))
            else:
                eff = float(num_reqs) * _effective_ctx_delta(
                    mean_context_len, ref_ctx, self.ctx_windows
                )
            return np.full_like(ts, max(0.0, ctx_slope) * eff, dtype=np.float64)

        if context_lens is not None and len(context_lens) > 0:
            lens = np.asarray(context_lens, dtype=np.float64)
            scale_b = (
                float(num_reqs) / float(len(lens)) if num_reqs > len(lens) else 1.0
            )
        else:
            lens = np.array([float(mean_context_len)], dtype=np.float64)
            scale_b = float(num_reqs)

        norm_fin = _normalized_finite_windows(self.ctx_windows)
        has_full = (not self.ctx_windows) or any(
            win is None for _, win in self.ctx_windows
        )

        def _regime_ctx(
            sub_ts: np.ndarray,
            slope_bw: float,
            slope_swa: float,
            is_swa_split: bool,
            allow_serial: bool,
        ) -> np.ndarray:
            swa_ms = 0.0
            if is_swa_split and slope_swa > 0.0 and norm_fin:
                swa_ms = (
                    slope_swa * _effective_ctx_delta(lens, ref_ctx, norm_fin) * scale_b
                )
            if has_full:
                eff_deltas = (
                    np.maximum(0.0, lens - ref_ctx)
                    if is_swa_split
                    else _effective_ctx_deltas(lens, ref_ctx, self.ctx_windows)
                )
                sum_full = float(eff_deltas.sum()) * scale_b
                max_full = float(eff_deltas.max()) if eff_deltas.size > 0 else 0.0
                bw_ms = np.full_like(sub_ts, slope_bw * sum_full, dtype=np.float64)
                if allow_serial and serial_tokens is not None and max_full > 0.0:
                    serial_ms = (
                        self._eval_serial_slope(
                            sub_ts,
                            serial_tokens=serial_tokens,
                            serial_slopes=serial_slopes,
                        )
                        * max_full
                    )
                    full_ms = np.maximum(bw_ms, serial_ms)
                else:
                    full_ms = bw_ms
            else:
                full_ms = np.zeros_like(sub_ts, dtype=np.float64)
            return swa_ms + full_ms

        if not use_eager_override:
            return _regime_ctx(ts, ctx_slope, swa_slope, split_swa, use_cudagraph)

        assert eager_ctx_slope is not None
        out = np.empty_like(ts, dtype=np.float64)
        if full_mask.any():
            out[full_mask] = _regime_ctx(
                ts[full_mask], ctx_slope, swa_slope, split_swa, True
            )
        eager_mask = ~full_mask
        if eager_mask.any():
            out[eager_mask] = _regime_ctx(
                ts[eager_mask],
                float(eager_ctx_slope),
                eager_swa_slope,
                eager_swa_fitted and bool(self.ctx_windows),
                False,
            )
        return out

    def estimate_verify_components(
        self,
        num_reqs: int,
        num_non_draft_tokens: int,
        max_draft_budget: int,
        mean_context_len: float,
        *,
        context_lens: np.ndarray | None = None,
        use_cudagraph: bool = True,
        use_ordinary_zero: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(base_ms, ctx_ms)` vectors for G = 0..max_draft_budget."""
        ts = np.arange(
            num_non_draft_tokens,
            num_non_draft_tokens + max_draft_budget + 1,
            dtype=np.float64,
        )
        base_ms = self._eval_base_ms(num_reqs, ts, use_cudagraph)
        replaced_zero_ordinary = False
        if use_ordinary_zero is not False:
            full_cap_max = (
                min(self.cudagraph_limit, self._full_caps[-1])
                if self.cudagraph_limit > 0 and self._full_caps
                else (self._full_caps[-1] if self._full_caps else self.cudagraph_limit)
            )
            zero_is_eager = (not use_cudagraph) or (
                full_cap_max > 0 and num_non_draft_tokens > full_cap_max
            )
            if zero_is_eager and self.eager_ordinary_grid is not None:
                eo_req, eo_tok, eo_grid, eo_slope = self.eager_ordinary_grid
                base_ms = base_ms.copy()
                base_ms[0] = float(
                    self._eval_2d_grid(
                        eo_req,
                        eo_tok,
                        eo_grid,
                        num_reqs,
                        np.array([float(num_non_draft_tokens)], dtype=np.float64),
                        cudagraph_limit=0,
                        step_below_limit=False,
                        pad_cost_ratio=0.0,
                        tail_slope=eo_slope,
                        extrapolate_below=True,
                    )[0]
                )
                replaced_zero_ordinary = True
            elif self.ordinary_verify_ms is not None and (
                num_non_draft_tokens == num_reqs
            ):
                ord_idx = min(max(0, num_reqs), len(self.ordinary_verify_ms) - 1)
                base_ms = base_ms.copy()
                base_ms[0] = float(self.ordinary_verify_ms[ord_idx])
                replaced_zero_ordinary = True
        ctx_ms = self._eval_verify_ctx_ms(
            num_reqs,
            ts,
            mean_context_len,
            context_lens=context_lens,
            use_cudagraph=use_cudagraph,
        )
        if replaced_zero_ordinary and self.has_chain_surface and len(ctx_ms) > 0:
            ctx_ms = ctx_ms.copy()
            ctx_ms[0] = float(
                self._eval_verify_ctx_ms(
                    num_reqs,
                    ts[:1],
                    mean_context_len,
                    context_lens=context_lens,
                    use_cudagraph=use_cudagraph,
                    use_chain_ctx=True,
                )[0]
            )
        return base_ms, ctx_ms

    def estimate_verify_components_for_layout(
        self,
        num_reqs: int,
        num_non_draft_tokens: int,
        max_draft_budget: int,
        mean_context_len: float,
        *,
        verify_layout: VerifyLayout,
        context_lens: np.ndarray | None = None,
        use_cudagraph: bool = True,
        use_ordinary_zero: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(base_ms, ctx_ms)` for the specified physical `VerifyLayout`."""
        if verify_layout == VerifyLayout.TREE or not self.has_chain_surface:
            return self.estimate_verify_components(
                num_reqs,
                num_non_draft_tokens,
                max_draft_budget,
                mean_context_len,
                context_lens=context_lens,
                use_cudagraph=use_cudagraph,
                use_ordinary_zero=use_ordinary_zero,
            )
        ts = np.arange(
            num_non_draft_tokens,
            num_non_draft_tokens + max_draft_budget + 1,
            dtype=np.float64,
        )
        ctx_ms = self._eval_verify_ctx_ms(
            num_reqs,
            ts,
            mean_context_len,
            context_lens=context_lens,
            use_cudagraph=use_cudagraph,
            use_chain_ctx=True,
        )
        base_ms = self._eval_chain_base_ms(num_reqs, ts, use_cudagraph)
        if (
            self.ordinary_verify_ms is not None
            and use_ordinary_zero is not False
            and use_cudagraph
            and num_non_draft_tokens == num_reqs
            and (
                self.cudagraph_limit <= 0
                or num_non_draft_tokens <= self.cudagraph_limit
            )
        ):
            ord_idx = min(max(0, num_reqs), len(self.ordinary_verify_ms) - 1)
            base_ms[0] = float(self.ordinary_verify_ms[ord_idx])
        return base_ms, ctx_ms

    def estimate_verify_ms_for_layout(
        self,
        num_reqs: int,
        num_non_draft_tokens: int,
        max_draft_budget: int,
        mean_context_len: float,
        *,
        verify_layout: VerifyLayout,
        kappa_verify: float = 1.0,
        kappa_ctx: float | None = None,
        kappa_verify_eager: float | None = None,
        kappa_ctx_eager: float | None = None,
        context_lens: np.ndarray | None = None,
        use_cudagraph: bool = True,
        use_ordinary_zero: bool | None = None,
    ) -> np.ndarray:
        """Predict verify latency for `verify_layout` over G=0..max_draft_budget."""
        base_ms, ctx_ms = self.estimate_verify_components_for_layout(
            num_reqs,
            num_non_draft_tokens,
            max_draft_budget,
            mean_context_len,
            verify_layout=verify_layout,
            context_lens=context_lens,
            use_cudagraph=use_cudagraph,
            use_ordinary_zero=use_ordinary_zero,
        )
        k_ctx = kappa_verify if kappa_ctx is None else kappa_ctx
        k_v_eager = kappa_verify if kappa_verify_eager is None else kappa_verify_eager
        k_c_eager = k_ctx if kappa_ctx_eager is None else kappa_ctx_eager
        if k_v_eager == kappa_verify and k_c_eager == k_ctx:
            return np.maximum(base_ms * kappa_verify + ctx_ms * k_ctx, _MIN_LATENCY_MS)
        full_cap_max = self._full_cg_limit_for_layout(verify_layout)
        ts = np.arange(
            num_non_draft_tokens,
            num_non_draft_tokens + max_draft_budget + 1,
            dtype=np.float64,
        )
        eager_only = (
            full_cap_max <= 0 and not self._full_caps and self.cudagraph_limit <= 0
        )
        full_mask = (
            (
                ts <= full_cap_max
                if full_cap_max > 0
                else (
                    np.zeros(len(ts), dtype=bool)
                    if eager_only
                    else np.ones(len(ts), dtype=bool)
                )
            )
            if use_cudagraph
            else np.zeros(len(ts), dtype=bool)
        )
        k_v_vec = np.where(full_mask, kappa_verify, k_v_eager)
        k_c_vec = np.where(full_mask, k_ctx, k_c_eager)
        return np.maximum(base_ms * k_v_vec + ctx_ms * k_c_vec, _MIN_LATENCY_MS)

    def _eval_draft_serial_slope(self, num_reqs: int) -> float:
        if (
            self.draft_ctx_serial_reqs is None
            or self.draft_ctx_serial_slopes is None
            or len(self.draft_ctx_serial_reqs) == 0
        ):
            return 0.0
        idx = int(
            np.searchsorted(self.draft_ctx_serial_reqs, float(num_reqs), side="left")
        )
        idx = min(idx, len(self.draft_ctx_serial_slopes) - 1)
        return float(self.draft_ctx_serial_slopes[idx])

    def _eval_draft_ctx_delta(
        self,
        num_reqs: int,
        mean_context_len: float,
        context_lens: np.ndarray | None,
    ) -> float:
        if num_reqs <= 0:
            return 0.0
        if context_lens is not None and len(context_lens) > 0:
            lens = np.asarray(context_lens, dtype=np.float64)
            scale_b = (
                float(num_reqs) / float(len(lens)) if num_reqs > len(lens) else 1.0
            )
        else:
            lens = np.array([float(mean_context_len)], dtype=np.float64)
            scale_b = float(num_reqs)
        eff_deltas = _effective_ctx_deltas(
            lens, self.ref_context_len, self.draft_ctx_windows
        )
        sum_eff = float(eff_deltas.sum()) * scale_b
        max_eff = float(eff_deltas.max()) if eff_deltas.size > 0 else 0.0
        bw_ms = self.draft_ctx_slope_per_req_tok_ms * sum_eff
        serial_ms = (
            self._eval_draft_serial_slope(num_reqs) * max_eff if max_eff > 0.0 else 0.0
        )
        return max(bw_ms, serial_ms)

    def draft_overflow_tokens(
        self, num_target_tokens: float | np.ndarray
    ) -> float | np.ndarray:
        """Target tokens exceeding the captured draft graph context cap."""
        if self.cudagraph_limit > 0:
            return np.maximum(0.0, num_target_tokens - float(self.cudagraph_limit))
        return np.maximum(0.0, num_target_tokens)

    def estimate_draft_components_for_mode(
        self,
        num_reqs: int,
        mean_context_len: float,
        *,
        proposal_mode: ProposalMode,
        context_lens: np.ndarray | None = None,
        num_target_tokens: int | float | None = None,
    ) -> tuple[float, float]:
        """Predict uncalibrated `(draft_base_ms, draft_ctx_ms)` for `ProposalMode`."""
        req_idx = min(max(0, int(num_reqs)), len(self.draft_active_ms) - 1)
        if proposal_mode == ProposalMode.SKIP:
            return float(self.draft_skip_ms[req_idx]), 0.0
        draft_ctx_delta = self._eval_draft_ctx_delta(
            num_reqs, mean_context_len, context_lens
        )
        if proposal_mode == ProposalMode.CHAIN and self.draft_chain_ms is not None:
            base = float(self.draft_chain_ms[req_idx])
        else:
            base = float(self.draft_active_ms[req_idx])
        if num_target_tokens is not None and self.draft_tok_slope_ms > 0.0:
            base += self.draft_tok_slope_ms * float(
                self.draft_overflow_tokens(float(num_target_tokens))
            )
        return base, draft_ctx_delta

    def estimate_draft_ms_for_mode(
        self,
        num_reqs: int,
        mean_context_len: float,
        *,
        proposal_mode: ProposalMode,
        kappa_draft: float = 1.0,
        kappa_draft_ctx: float | None = None,
        context_lens: np.ndarray | None = None,
        num_target_tokens: int | float | None = None,
    ) -> float:
        """Predict drafter latency for `ProposalMode` (`SKIP`, `CHAIN`, or `TREE`)."""
        base, draft_ctx_delta = self.estimate_draft_components_for_mode(
            num_reqs,
            mean_context_len,
            proposal_mode=proposal_mode,
            context_lens=context_lens,
            num_target_tokens=num_target_tokens,
        )
        k_ctx = kappa_draft if kappa_draft_ctx is None else kappa_draft_ctx
        return base * kappa_draft + draft_ctx_delta * k_ctx

    def estimate_verify_ms(
        self,
        num_reqs: int,
        num_non_draft_tokens: int,
        max_draft_budget: int,
        mean_context_len: float,
        kappa_verify: float = 1.0,
        *,
        kappa_ctx: float | None = None,
        context_lens: np.ndarray | None = None,
        use_cudagraph: bool = True,
        use_ordinary_zero: bool | None = None,
    ) -> np.ndarray:
        """Predict target verification latency for G = 0..max_draft_budget."""
        return self.estimate_verify_ms_for_layout(
            num_reqs,
            num_non_draft_tokens,
            max_draft_budget,
            mean_context_len,
            verify_layout=VerifyLayout.TREE,
            kappa_verify=kappa_verify,
            kappa_ctx=kappa_ctx,
            context_lens=context_lens,
            use_cudagraph=use_cudagraph,
            use_ordinary_zero=use_ordinary_zero,
        )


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


def _median_se(vals: Sequence[float]) -> float:
    """Robust standard error of the median via MAD (0 when noiseless/single)."""
    if len(vals) < 2:
        return 0.0
    arr = np.asarray(vals, dtype=np.float64)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med)))
    return 1.4826 * mad / math.sqrt(len(arr))


def _solve_work_span_dp(
    rows: list[tuple[int, int, float]],
    noise_rss: float = 0.0,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Exact jump-count grid DP for `s_i ~ max(B_i * alpha, gamma[C_i])`.

    Minimizes `sum_i (max(B_i * a, g[C_i]) / s_i - 1)^2` over `a >= 0` and
    non-decreasing `0 <= g[1] <= ... <= g[m]` stratified by the number of
    strict positive jumps `k in 0..min(m, max(0, n - 1 - int(m > 1)))` from
    `g[0] = 0`.
    Selects among strictly RSS-improving alternatives using the replay-
    regularized extended BIC difference:
        Δ_k = n * log((R_k + F) / (R_0 + F)) + k * log(n) + 2 * log(C(m, k))
    and shrinks smoothly toward the pure-bandwidth null `a0` by
    `w = 1 / (1 + exp(Δ* / 2))`.
    """
    b, c, y = np.asarray(rows, dtype=np.float64).T
    n = len(y)
    caps, graph_idx = np.unique(c, return_inverse=True)
    m = len(caps)
    x = b / y
    a0 = float(x.sum() / (x @ x))
    rss0 = float(np.sum(np.square(a0 * x - 1.0)))
    tol = n * np.finfo(np.float64).eps
    # Effective parameter count: 1 (alpha) + k (plateau heights) + 1
    # (capture-bucket changepoint selection when m > 1); require <= n.
    # For m == 1, C(1, 1) = 1 has no bucket-selection freedom, so n >= 2
    # distinct-B samples identify (alpha, gamma_0).
    max_k = min(m, max(0, n - 1 - int(m > 1)))
    if max_k == 0:
        return a0, caps, np.zeros(m, dtype=np.float64)

    a = np.unique(np.r_[a0, y / b])[::-1, None]  # largest alpha on ties
    g = np.unique(np.r_[0.0, y])[None, :]  # smallest gamma on ties
    n_a, n_g = a.shape[0], g.shape[1]

    cap_loss: list[np.ndarray] = []
    for j in range(m):
        loss = np.zeros((n_a, n_g), dtype=np.float64)
        for i in np.flatnonzero(graph_idx == j):
            loss += np.square(np.maximum(b[i] * a, g) / y[i] - 1.0)
        cap_loss.append(loss)

    inf = float("inf")
    dp = np.full((max_k + 1, n_a, n_g), inf, dtype=np.float64)
    dp[0, :, 0] = 0.0
    prev_g_all: list[np.ndarray] = []
    jumped_all: list[np.ndarray] = []
    g_indices = np.arange(n_g, dtype=np.int32)[None, :]

    for j in range(m):
        loss = cap_loss[j]
        new_dp = np.full((max_k + 1, n_a, n_g), inf, dtype=np.float64)
        pg = np.zeros((max_k + 1, n_a, n_g), dtype=np.int32)
        jm = np.zeros((max_k + 1, n_a, n_g), dtype=np.bool_)

        new_dp[0, :, 0] = dp[0, :, 0] + loss[:, 0]

        for k in range(1, max_k + 1):
            stay = dp[k]
            prev_layer = dp[k - 1]
            pref_min = np.full((n_a, n_g), inf, dtype=np.float64)
            pref_arg = np.zeros((n_a, n_g), dtype=np.int32)
            if n_g > 1:
                run_min = np.minimum.accumulate(prev_layer[:, :-1], axis=1)
                improved = np.empty_like(run_min, dtype=np.bool_)
                improved[:, 0] = np.isfinite(run_min[:, 0])
                if n_g > 2:
                    improved[:, 1:] = run_min[:, 1:] < run_min[:, :-1]
                arg_inc = np.maximum.accumulate(
                    np.where(improved, np.arange(n_g - 1, dtype=np.int32), 0),
                    axis=1,
                )
                pref_min[:, 1:] = run_min
                pref_arg[:, 1:] = arg_inc

            take_jump = pref_min < stay
            new_dp[k] = np.where(take_jump, pref_min, stay) + loss
            pg[k] = np.where(take_jump, pref_arg, g_indices)
            jm[k] = take_jump

        dp = new_dp
        prev_g_all.append(pg)
        jumped_all.append(jm)

    floor = max(float(noise_rss), tol)
    best_delta = inf
    best_k = 0
    best_a_idx = 0
    best_g_idx = 0
    best_prev_rss = rss0

    for k in range(1, max_k + 1):
        layer = dp[k]
        rss_k = float(layer.min())
        if not np.isfinite(rss_k) or rss_k >= best_prev_rss - tol:
            continue
        best_prev_rss = rss_k
        a_idx = int(np.flatnonzero(layer.min(axis=1) <= rss_k + tol)[0])
        g_idx = int(np.flatnonzero(layer[a_idx] <= rss_k + tol)[0])
        delta_k = (
            n * math.log((rss_k + floor) / (rss0 + floor))
            + k * math.log(n)
            + 2.0 * math.log(math.comb(m, k))
        )
        if delta_k < best_delta:
            best_delta = delta_k
            best_k = k
            best_a_idx = a_idx
            best_g_idx = g_idx

    if best_k == 0:
        return a0, caps, np.zeros(m, dtype=np.float64)

    gamma_rev: list[float] = []
    cur_k = best_k
    cur_g = best_g_idx
    for j in range(m - 1, -1, -1):
        gamma_rev.append(float(g[0, cur_g]))
        did_jump = bool(jumped_all[j][cur_k, best_a_idx, cur_g])
        cur_g = int(prev_g_all[j][cur_k, best_a_idx, cur_g])
        if did_jump:
            cur_k -= 1
    a_raw = float(a[best_a_idx, 0])
    gamma_raw = np.asarray(gamma_rev[::-1], dtype=np.float64)
    w = float(np.exp(-np.logaddexp(0.0, 0.5 * best_delta)))
    alpha = a0 + (a_raw - a0) * w
    gamma = gamma_raw * w
    return alpha, caps, gamma


def _fit_two_regime_ctx_params(
    verify_by_ctx: Mapping[tuple[Any, ...], Mapping[int, list[float]]],
    ref_ctx: int,
    ctx_windows: CtxWindows,
    capture_sizes: Sequence[int] | None = None,
) -> tuple[float, float, bool, np.ndarray | None, np.ndarray | None]:
    """Fit `(alpha_bw, alpha_swa, swa_split_fitted, serial_tokens, serial_slopes)`."""
    caps_arr = (
        np.asarray(sorted(capture_sizes), dtype=np.int64)
        if capture_sizes
        else np.empty(0, dtype=np.int64)
    )
    fin_wins = [win for _, win in ctx_windows if win is not None and win > 0]
    max_fin_win = max(fin_wins, default=0)
    norm_fin = _normalized_finite_windows(ctx_windows)
    has_full = (not ctx_windows) or any(win is None for _, win in ctx_windows)
    pure_swa = bool(fin_wins) and not has_full

    def _z(ctx_len: int) -> float:
        return (
            _effective_ctx_delta(float(ctx_len), float(ref_ctx), norm_fin)
            if norm_fin
            else 0.0
        )

    deltas: list[tuple[int, int, float, float, float, float, float]] = []
    beta_cands: list[float] = []
    for key, cmap in sorted(verify_by_ctx.items()):
        b, t, full_cg = int(key[0]), int(key[1]), bool(key[2])
        if not full_cg or ref_ctx not in cmap or b <= 0:
            continue
        h = max(cmap)
        if h <= ref_ctx:
            continue
        # Only split bounded SWA from full-attn when an intermediate anchor lies
        # at or above the largest finite window AND leaves a non-degenerate
        # post-window lever (preventing 1-token secants from amplifying jitter).
        m = min(
            (
                ctx
                for ctx in cmap
                if max_fin_win > 0
                and ctx >= max_fin_win
                and ref_ctx < ctx < h
                and (h - ctx) >= max(256, (ctx - ref_ctx) // 2)
            ),
            default=ref_ctx,
        )
        y0 = float(np.median(cmap[ref_ctx]))
        ym = float(np.median(cmap[m]))
        yh = float(np.median(cmap[h]))
        if pure_swa:
            zh = _z(h)
            if zh > 0.0:
                beta_cands.append((yh - y0) / (float(b) * zh))
            continue
        if m > ref_ctx:
            zm = _z(m)
            if zm > 0.0:
                beta_cands.append(
                    ((ym - y0) - (yh - ym) * float(m - ref_ctx) / float(h - m))
                    / (float(b) * zm)
                )
        idx = int(caps_arr.searchsorted(t))
        cg_tok = int(caps_arr[idx]) if idx < len(caps_arr) else t
        se_diff = math.hypot(_median_se(cmap[m]), _median_se(cmap[h]))
        dl_eff = _effective_ctx_delta(float(h), float(ref_ctx), ctx_windows)
        deltas.append(
            (b, cg_tok, yh - ym, float(h - m), _z(h) - _z(m), dl_eff, se_diff)
        )

    swa_slope = max(0.0, float(np.median(beta_cands))) if beta_cands else 0.0
    if pure_swa:
        if beta_cands:
            return 0.0, swa_slope, True, None, None
        return (
            _fit_ctx_slope(verify_by_ctx, ref_ctx, ctx_windows),
            0.0,
            False,
            None,
            None,
        )

    if not deltas:
        return (
            _fit_ctx_slope(verify_by_ctx, ref_ctx, ctx_windows),
            0.0,
            False,
            None,
            None,
        )

    swa_split = bool(beta_cands)
    rows: list[tuple[int, int, float]] = []
    noise_rss = 0.0
    for b, cg_tok, dy, dl, dz, dl_eff, se_diff in deltas:
        if swa_split:
            num = dy - float(b) * swa_slope * dz
            den = dl
        else:
            num = dy
            den = dl_eff
        if den > 0.0 and num > 0.0:
            rows.append((b, cg_tok, num / den))
            if se_diff > 0.0:
                noise_rss += (se_diff / num) ** 2

    if not rows:
        return 0.0, swa_slope, swa_split, None, None
    alpha, caps, gamma = _solve_work_span_dp(rows, noise_rss=noise_rss)
    return alpha, swa_slope, swa_split, caps, gamma


def _fit_two_regime_draft_ctx_params(
    draft_by_ctx: Mapping[tuple[Any, ...], Mapping[int, list[float]]],
    ref_ctx: int,
    draft_ctx_windows: CtxWindows,
) -> tuple[float, np.ndarray | None, np.ndarray | None]:
    """Fit 2-regime work-span `(alpha_bw, serial_reqs, serial_slopes)` for drafting."""
    agg_slope = _fit_ctx_slope(draft_by_ctx, ref_ctx, draft_ctx_windows)
    if agg_slope <= 0.0:
        return 0.0, None, None
    rows: list[tuple[int, int, float]] = []
    noise_rss = 0.0
    for key, cmap in sorted(draft_by_ctx.items()):
        b = int(key[0])
        if ref_ctx not in cmap or b <= 0:
            continue
        h = max(cmap)
        if h <= ref_ctx:
            continue
        y0 = float(np.median(cmap[ref_ctx]))
        yh = float(np.median(cmap[h]))
        dy = yh - y0
        dl_eff = _effective_ctx_delta(float(h), float(ref_ctx), draft_ctx_windows)
        if dl_eff > 0.0 and dy > 0.0:
            rows.append((b, b, dy / dl_eff))
            se_diff = math.hypot(_median_se(cmap[ref_ctx]), _median_se(cmap[h]))
            if se_diff > 0.0:
                noise_rss += (se_diff / dy) ** 2
    if not rows:
        return agg_slope, None, None
    alpha, req_caps, gamma = _solve_work_span_dp(rows, noise_rss=noise_rss)
    return alpha, req_caps, gamma


# Prior weight in centered token-variance units sum((t - t_bar)^2) [tokens^2]:
# gives 50% shrinkage toward the pooled slope at an 8-token span ([t0, t0+8]
# has dt_den = 32), while wide buckets (dt_den >> 32) follow their own slope.
_FULL_SLOPE_PRIOR_WEIGHT = 32.0


def _fit_full_graph_lines(
    full_obs: Mapping[tuple[int, int], list[float]],
    capture_sizes: Sequence[int],
    *,
    obs_b_bounds: dict[int, tuple[float, float]] | None = None,
) -> tuple[dict[int, FullGraphLine], set[int]]:
    """Fit per-FULL-graph `V_C(B, T) = interp(B, bs_C, a_C) + d_C * T`.

    Applies Empirical-Bayes shrinkage of narrow-bucket slopes toward a
    leverage-capped pooled within-bucket slope, enforces non-negative intercepts
    `a_C >= 0`, and enforces cross-bucket monotonicity by flattening overly
    steep slopes against the cross-bucket secant before lifting intercepts.
    """
    sorted_caps = sorted(capture_sizes)
    by_cap: defaultdict[int, list[tuple[int, int, float]]] = defaultdict(list)
    for (b, t), vals in full_obs.items():
        cap = next((c for c in sorted_caps if c >= t), t)
        by_cap[cap].append((b, t, float(np.median(vals))))

    cap_stats: dict[
        int, tuple[np.ndarray, np.ndarray, np.ndarray, float, float, bool]
    ] = {}
    pool_w_sum = 0.0
    pool_slope_sum = 0.0
    for cap, pts in sorted(by_cap.items()):
        arr = np.asarray(pts, dtype=np.float64)
        b_col, t_col, y_col = arr[:, 0], arr[:, 1], arr[:, 2]
        dt_num = 0.0
        dt_den = 0.0
        for b_val in np.unique(b_col):
            sel = b_col == b_val
            if np.count_nonzero(sel) >= 2:
                tc = t_col[sel] - float(np.mean(t_col[sel]))
                yc = y_col[sel] - float(np.mean(y_col[sel]))
                dt_num += float(tc @ yc)
                dt_den += float(tc @ tc)
        if dt_den > 1e-9:
            raw_s = max(0.0, dt_num / dt_den)
            w = min(dt_den, _FULL_SLOPE_PRIOR_WEIGHT)
            pool_slope_sum += w * raw_s
            pool_w_sum += w
            cap_stats[cap] = (b_col, t_col, y_col, dt_num, dt_den, True)
        elif len(pts) >= 3:
            design = np.stack([np.ones_like(b_col), b_col], axis=1)
            resid = t_col - design @ np.linalg.lstsq(design, t_col, rcond=None)[0]
            r_norm_sq = float(resid @ resid)
            if r_norm_sq > 1e-12:
                r_num = float(resid @ y_col)
                raw_s = max(0.0, r_num / r_norm_sq)
                w = min(r_norm_sq, _FULL_SLOPE_PRIOR_WEIGHT)
                pool_slope_sum += w * raw_s
                pool_w_sum += w
                cap_stats[cap] = (b_col, t_col, y_col, r_num, r_norm_sq, True)
            else:
                cap_stats[cap] = (b_col, t_col, y_col, 0.0, 0.0, False)
        else:
            cap_stats[cap] = (b_col, t_col, y_col, 0.0, 0.0, False)

    d_pool = pool_slope_sum / pool_w_sum if pool_w_sum > 1e-9 else 0.0

    lines: dict[int, FullGraphLine] = {}
    identified_caps: set[int] = set()
    prev_cap: int | None = None
    for cap, (b_col, t_col, y_col, dt_num, dt_den, is_id) in sorted(cap_stats.items()):
        if is_id and dt_den > 1e-9:
            identified_caps.add(cap)
            slope = max(
                0.0,
                (dt_num + _FULL_SLOPE_PRIOR_WEIGHT * d_pool)
                / (dt_den + _FULL_SLOPE_PRIOR_WEIGHT),
            )
        else:
            slope = 0.0
        max_phys_slope = float(np.min(y_col / np.maximum(t_col, 1.0)))
        slope = min(slope, max(0.0, max_phys_slope))
        if slope < 1e-10:
            slope = 0.0
        bs = np.unique(b_col)
        if obs_b_bounds is not None:
            obs_b_bounds[cap] = (float(bs[0]), float(bs[-1]))
        intercepts = isotonic_nondecreasing(
            np.asarray(
                [
                    max(0.0, float(np.median((y_col - slope * t_col)[b_col == x])))
                    for x in bs
                ],
                dtype=np.float64,
            )
        )
        # Cross-bucket monotonicity: V(B, prev_cap + 1) >= V(B, prev_cap) at
        # every B. Two piecewise-linear functions satisfy this everywhere iff
        # it holds on the union of their knots, so augment `bs` with feasible
        # knots from `prev_cap` before projecting.
        if prev_cap is not None:
            bs_prev, a_prev, d_prev = lines[prev_cap]
            t_edge = float(prev_cap + 1)
            prev_vals = np.interp(bs, bs_prev, a_prev) + d_prev * float(prev_cap)
            in_b = bs >= float(bs_prev[0])
            if np.any(in_b):
                secant_cap = slope
                for b_val, pv in zip(bs[in_b], prev_vals[in_b]):
                    sel = b_col == b_val
                    t_bar = float(np.median(t_col[sel]))
                    y_bar = float(np.median(y_col[sel]))
                    if t_bar > t_edge:
                        secant_cap = min(
                            secant_cap,
                            max(0.0, (y_bar - float(pv)) / (t_bar - t_edge)),
                        )
                if secant_cap < slope:
                    slope = 0.0 if secant_cap < 1e-10 else secant_cap
                    intercepts = isotonic_nondecreasing(
                        np.asarray(
                            [
                                max(
                                    0.0,
                                    float(
                                        np.median((y_col - slope * t_col)[b_col == x])
                                    ),
                                )
                                for x in bs
                            ],
                            dtype=np.float64,
                        )
                    )
            bs_union = np.union1d(bs, bs_prev[bs_prev <= float(cap)])
            a_union = np.interp(bs_union, bs, intercepts)
            prev_vals_union = np.interp(bs_union, bs_prev, a_prev) + d_prev * float(
                prev_cap
            )
            min_a = np.maximum(0.0, prev_vals_union - slope * t_edge)
            bs = bs_union
            intercepts = isotonic_nondecreasing(np.maximum(a_union, min_a))
        lines[cap] = (bs, intercepts, slope)
        prev_cap = cap
    return lines, identified_caps


def _summarize_pad_cost_ratio(
    full_lines: Mapping[int, FullGraphLine],
    identified_caps: set[int],
    obs_b_bounds: Mapping[int, tuple[float, float]] | None = None,
) -> float:
    """Diagnostic ratio in [0, 1]: 1 = flat padded graphs, 0 = linear active-T."""
    caps = sorted(full_lines)
    if len(caps) < 2:
        return float(not any(d > 0.0 for _, _, d in full_lines.values()))
    num = 0.0
    den = 0.0
    for c_lo, c_hi in zip(caps, caps[1:]):
        if c_hi not in identified_caps:
            continue
        bs_lo, a_lo, d_lo = full_lines[c_lo]
        bs_hi, a_hi, d_hi = full_lines[c_hi]
        b_lo, b_hi = 0.0, -1.0
        if obs_b_bounds is not None and c_lo in obs_b_bounds and c_hi in obs_b_bounds:
            obs_lo, obs_hi = obs_b_bounds[c_lo], obs_b_bounds[c_hi]
            b_lo, b_hi = max(obs_lo[0], obs_hi[0]), min(obs_lo[1], obs_hi[1])
        if b_lo > b_hi:
            b_lo = max(float(bs_lo[0]), float(bs_hi[0]))
            b_hi = min(float(bs_lo[-1]), float(bs_hi[-1]))
        if b_lo > b_hi:
            continue
        b_ref = 0.5 * (b_lo + b_hi)
        v_lo = float(np.interp(b_ref, bs_lo, a_lo)) + d_lo * c_lo
        v_hi = float(np.interp(b_ref, bs_hi, a_hi)) + d_hi * c_hi
        chord = max(0.0, (v_hi - v_lo) / max(float(c_hi - c_lo), 1.0))
        if chord > 1e-6:
            num += max(0.0, chord - d_hi) * chord
            den += chord * chord
    if den <= 1e-12:
        return float(not any(d > 0.0 for _, _, d in full_lines.values()))
    return float(np.clip(num / den, 0.0, 1.0))


def _build_2d_base_grid(
    obs: Mapping[tuple[int, int], list[float]],
    *,
    cudagraph_limit: int = 0,
) -> BaseGrid2D:
    """Build a Col->Row->Col PAVA-monotone 2D (B, T) base latency grid."""
    req_vals = sorted({b for b, _ in obs})
    tok_vals = sorted({t for _, t in obs})
    req_grid = np.asarray(req_vals, dtype=np.float64)
    tok_grid = np.asarray(tok_vals, dtype=np.float64)
    grid = np.full((len(req_vals), len(tok_vals)), np.nan, dtype=np.float64)
    req_to_i = {b: i for i, b in enumerate(req_vals)}
    tok_to_j = {t: j for j, t in enumerate(tok_vals)}
    by_tok: defaultdict[int, list[float]] = defaultdict(list)
    for (b, t), vals in obs.items():
        grid[req_to_i[b], tok_to_j[t]] = float(np.median(vals))
        by_tok[t].extend(vals)

    tok_base = isotonic_nondecreasing(
        np.asarray([float(np.median(by_tok[t])) for t in tok_vals], dtype=np.float64)
    )
    num_r, num_c = grid.shape
    for c in range(num_c):
        _interp_interior(req_grid, grid[:, c])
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
    return req_grid, tok_grid, base_grid_ms, tail_slope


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


@dataclass(slots=True)
class _PartitionedSamples:
    full_obs: defaultdict[tuple[int, int], list[float]]
    eager_obs: defaultdict[tuple[int, int], list[float]]
    eager_tree_obs: defaultdict[tuple[int, int], list[float]]
    eager_ordinary_obs: defaultdict[tuple[int, int], list[float]]
    chain_full_obs: defaultdict[tuple[int, int], list[float]]
    chain_eager_obs: defaultdict[tuple[int, int], list[float]]
    verify_by_ctx: defaultdict[
        tuple[int, int, bool, bool], defaultdict[int, list[float]]
    ]
    eager_verify_by_ctx: defaultdict[
        tuple[int, int, bool, bool], defaultdict[int, list[float]]
    ]
    chain_verify_by_ctx: defaultdict[
        tuple[int, int, bool, bool], defaultdict[int, list[float]]
    ]
    chain_eager_verify_by_ctx: defaultdict[
        tuple[int, int, bool, bool], defaultdict[int, list[float]]
    ]
    draft_by_ctx: defaultdict[
        tuple[int, int, bool, bool, bool], defaultdict[int, list[float]]
    ]
    skip_draft_groups: defaultdict[int, list[float]]
    chain_draft_groups: defaultdict[int, list[float]]
    chain_draft_eager_groups: defaultdict[int, list[float]]
    tree_draft_groups: defaultdict[int, list[float]]
    tree_draft_eager_groups: defaultdict[int, list[float]]
    draft_bt_groups: defaultdict[tuple[int, bool, int], defaultdict[int, list[float]]]
    ordinary_groups: defaultdict[int, list[float]]
    has_chain_verify_probes: bool
    separate_ordinary: bool
    chain_ref_ctx: int
    prefill_tree_excess_per_pair_ms: float


def _partition_profile_samples(
    samples: list[StepTimingSample],
    verify_samples: list[StepTimingSample],
    ref_ctx: int,
    *,
    cudagraph_limit: int = 0,
    ctx_windows: CtxWindows = (),
) -> _PartitionedSamples:
    """Group raw profiling samples by verify layout, proposal mode, and context."""
    prefill_tree_by_t: defaultdict[int, list[float]] = defaultdict(list)
    prefill_ord_by_t: defaultdict[int, list[float]] = defaultdict(list)
    if cudagraph_limit > 0:
        for s in verify_samples:
            if (
                not s.full_cudagraph
                and not s.skip_drafts
                and s.proposal_mode != ProposalMode.CHAIN
                and s.num_reqs == 1
                and s.num_target_tokens > cudagraph_limit
                and s.context_len == ref_ctx
            ):
                (prefill_tree_by_t if s.tree_verify else prefill_ord_by_t)[
                    s.num_target_tokens
                ].append(s.forward_ms)
    matched_prefill_ts = {t for t in prefill_tree_by_t if t in prefill_ord_by_t}
    prefill_excess_rates: list[float] = []
    for t in sorted(matched_prefill_ts):
        work = float(_prefill_attn_pairs(float(t), float(ref_ctx), ctx_windows).sum())
        if work > 0.0:
            delta = float(np.median(prefill_tree_by_t[t])) - float(
                np.median(prefill_ord_by_t[t])
            )
            prefill_excess_rates.append(max(0.0, delta / work))
    prefill_tree_excess_per_pair_ms = (
        float(np.median(prefill_excess_rates)) if prefill_excess_rates else 0.0
    )

    def _is_matched_prefill_probe(s: StepTimingSample) -> bool:
        return (
            bool(matched_prefill_ts)
            and not s.full_cudagraph
            and not s.skip_drafts
            and s.proposal_mode != ProposalMode.CHAIN
            and s.num_reqs == 1
            and s.context_len == ref_ctx
            and s.num_target_tokens in matched_prefill_ts
        )

    full_obs: defaultdict[tuple[int, int], list[float]] = defaultdict(list)
    eager_obs: defaultdict[tuple[int, int], list[float]] = defaultdict(list)
    eager_tree_obs: defaultdict[tuple[int, int], list[float]] = defaultdict(list)
    eager_ordinary_obs: defaultdict[tuple[int, int], list[float]] = defaultdict(list)
    chain_full_obs: defaultdict[tuple[int, int], list[float]] = defaultdict(list)
    chain_eager_obs: defaultdict[tuple[int, int], list[float]] = defaultdict(list)
    verify_by_ctx: defaultdict[
        tuple[int, int, bool, bool], defaultdict[int, list[float]]
    ] = defaultdict(lambda: defaultdict(list))
    eager_verify_by_ctx: defaultdict[
        tuple[int, int, bool, bool], defaultdict[int, list[float]]
    ] = defaultdict(lambda: defaultdict(list))
    chain_verify_by_ctx: defaultdict[
        tuple[int, int, bool, bool], defaultdict[int, list[float]]
    ] = defaultdict(lambda: defaultdict(list))
    chain_eager_verify_by_ctx: defaultdict[
        tuple[int, int, bool, bool], defaultdict[int, list[float]]
    ] = defaultdict(lambda: defaultdict(list))
    draft_by_ctx: defaultdict[
        tuple[int, int, bool, bool, bool], defaultdict[int, list[float]]
    ] = defaultdict(lambda: defaultdict(list))
    skip_draft_groups: defaultdict[int, list[float]] = defaultdict(list)
    chain_draft_groups: defaultdict[int, list[float]] = defaultdict(list)
    chain_draft_eager_groups: defaultdict[int, list[float]] = defaultdict(list)
    tree_draft_groups: defaultdict[int, list[float]] = defaultdict(list)
    tree_draft_eager_groups: defaultdict[int, list[float]] = defaultdict(list)
    draft_bt_groups: defaultdict[
        tuple[int, bool, int], defaultdict[int, list[float]]
    ] = defaultdict(lambda: defaultdict(list))
    ordinary_groups: defaultdict[int, list[float]] = defaultdict(list)

    chain_full_ctxs = [
        s.context_len
        for s in samples
        if not s.tree_verify
        and s.full_cudagraph
        and s.proposal_mode == ProposalMode.CHAIN
    ]
    chain_any_ctxs = [
        s.context_len
        for s in samples
        if not s.tree_verify and s.proposal_mode == ProposalMode.CHAIN
    ]
    chain_ref_ctx = (
        min(chain_full_ctxs)
        if chain_full_ctxs
        else (min(chain_any_ctxs) if chain_any_ctxs else ref_ctx)
    )
    ord_ref_ctx = (
        chain_ref_ctx
        if any(
            not s.tree_verify
            and s.num_target_tokens == s.num_reqs
            and s.context_len == chain_ref_ctx
            for s in samples
        )
        else ref_ctx
    )
    max_short_ctx = max(ref_ctx, chain_ref_ctx)

    for s in samples:
        if _is_matched_prefill_probe(s):
            continue
        is_skip_mode = s.skip_drafts or s.proposal_mode == ProposalMode.SKIP
        is_chain_mode = not is_skip_mode and s.proposal_mode == ProposalMode.CHAIN
        is_tree_mode_sample = not is_skip_mode and s.proposal_mode == ProposalMode.TREE
        if s.context_len <= (chain_ref_ctx if is_chain_mode else max_short_ctx):
            if is_skip_mode and s.context_len <= ord_ref_ctx:
                skip_draft_groups[s.num_reqs].append(s.drafter_ms)
            elif is_chain_mode:
                target_grp = (
                    chain_draft_groups
                    if s.draft_full_cudagraph
                    else chain_draft_eager_groups
                )
                target_grp[s.num_reqs].append(s.drafter_ms)
                draft_bt_groups[(1, bool(s.draft_full_cudagraph), s.num_reqs)][
                    s.num_target_tokens
                ].append(s.drafter_ms)
            elif is_tree_mode_sample and s.context_len <= ref_ctx:
                target_grp = (
                    tree_draft_groups
                    if s.draft_full_cudagraph
                    else tree_draft_eager_groups
                )
                target_grp[s.num_reqs].append(s.drafter_ms)
                draft_bt_groups[(0, bool(s.draft_full_cudagraph), s.num_reqs)][
                    s.num_target_tokens
                ].append(s.drafter_ms)
            elif not is_skip_mode and s.context_len <= ref_ctx:
                draft_bt_groups[(0, bool(s.draft_full_cudagraph), s.num_reqs)][
                    s.num_target_tokens
                ].append(s.drafter_ms)
        if (
            not s.tree_verify
            and s.context_len == ord_ref_ctx
            and s.num_target_tokens == s.num_reqs
        ):
            ordinary_groups[s.num_reqs].append(s.forward_ms)

    has_tree_ref = any(
        s.tree_verify and s.context_len == ref_ctx for s in verify_samples
    )
    has_chain_verify_probes = any(
        not s.tree_verify
        and s.context_len <= chain_ref_ctx
        and s.num_target_tokens > s.num_reqs
        and s.proposal_mode == ProposalMode.CHAIN
        for s in samples
    )
    separate_ordinary = bool(
        has_tree_ref and (ordinary_groups or has_chain_verify_probes)
    )

    for s in verify_samples:
        if _is_matched_prefill_probe(s):
            continue
        if (
            not s.tree_verify
            and has_chain_verify_probes
            and s.proposal_mode == ProposalMode.CHAIN
        ):
            if s.full_cudagraph and s.context_len == chain_ref_ctx:
                chain_full_obs[(s.num_reqs, s.num_target_tokens)].append(s.forward_ms)
            elif not s.full_cudagraph and s.context_len <= chain_ref_ctx:
                chain_eager_obs[(s.num_reqs, s.num_target_tokens)].append(s.forward_ms)

    for s in verify_samples:
        if _is_matched_prefill_probe(s):
            continue
        full_cg = bool(s.full_cudagraph)
        tree_v = bool(s.tree_verify)
        is_chain_probe = s.proposal_mode == ProposalMode.CHAIN
        if separate_ordinary and not tree_v and is_chain_probe:
            target_ctx_map = (
                chain_verify_by_ctx if full_cg else chain_eager_verify_by_ctx
            )
            target_ctx_map[(s.num_reqs, s.num_target_tokens, full_cg, tree_v)][
                s.context_len
            ].append(s.forward_ms)
        elif not (separate_ordinary and is_chain_probe):
            target_ctx_map = verify_by_ctx if full_cg else eager_verify_by_ctx
            target_ctx_map[(s.num_reqs, s.num_target_tokens, full_cg, tree_v)][
                s.context_len
            ].append(s.forward_ms)
        if not (separate_ordinary and is_chain_probe):
            draft_by_ctx[
                (
                    s.num_reqs,
                    s.num_target_tokens,
                    full_cg,
                    bool(s.draft_full_cudagraph),
                    tree_v,
                )
            ][s.context_len].append(s.drafter_ms)
        if full_cg:
            if s.context_len == ref_ctx and (not separate_ordinary or tree_v):
                full_obs[(s.num_reqs, s.num_target_tokens)].append(s.forward_ms)
        elif s.context_len <= (chain_ref_ctx if not tree_v else ref_ctx):
            if not separate_ordinary or tree_v:
                eager_obs[(s.num_reqs, s.num_target_tokens)].append(s.forward_ms)
            if separate_ordinary:
                (eager_tree_obs if tree_v else eager_ordinary_obs)[
                    (s.num_reqs, s.num_target_tokens)
                ].append(s.forward_ms)

    return _PartitionedSamples(
        full_obs=full_obs,
        eager_obs=eager_obs,
        eager_tree_obs=eager_tree_obs,
        eager_ordinary_obs=eager_ordinary_obs,
        chain_full_obs=chain_full_obs,
        chain_eager_obs=chain_eager_obs,
        verify_by_ctx=verify_by_ctx,
        eager_verify_by_ctx=eager_verify_by_ctx,
        chain_verify_by_ctx=chain_verify_by_ctx,
        chain_eager_verify_by_ctx=chain_eager_verify_by_ctx,
        draft_by_ctx=draft_by_ctx,
        skip_draft_groups=skip_draft_groups,
        chain_draft_groups=chain_draft_groups,
        chain_draft_eager_groups=chain_draft_eager_groups,
        tree_draft_groups=tree_draft_groups,
        tree_draft_eager_groups=tree_draft_eager_groups,
        draft_bt_groups=draft_bt_groups,
        ordinary_groups=ordinary_groups,
        has_chain_verify_probes=has_chain_verify_probes,
        separate_ordinary=separate_ordinary,
        chain_ref_ctx=chain_ref_ctx,
        prefill_tree_excess_per_pair_ms=prefill_tree_excess_per_pair_ms,
    )


def _fit_draft_curves_1d(
    part: _PartitionedSamples,
    draft_active_table: np.ndarray,
    max_num_reqs: int,
    cudagraph_limit: int = 0,
) -> tuple[
    np.ndarray,
    np.ndarray | None,
    np.ndarray,
    bool,
    float,
]:
    """Fit monotone draft latency curves and overflow target-token spill slope."""

    def _merge(
        primary: Mapping[int, list[float]], fallback: Mapping[int, list[float]]
    ) -> dict[int, list[float]]:
        merged = {k: list(v) for k, v in primary.items()}
        for k, v in fallback.items():
            if k not in merged:
                merged[k] = list(v)
        return merged

    def _fit_1d(groups: Mapping[int, list[float]]) -> np.ndarray | None:
        if not groups:
            return None
        xs, ys = np.asarray(
            [(k, float(np.median(v))) for k, v in sorted(groups.items())],
            dtype=np.float64,
        ).T
        return np.maximum(
            _eval_1d_curve(
                xs,
                isotonic_nondecreasing(ys),
                np.arange(max_num_reqs + 1, dtype=np.float64),
                step_below_limit=False,
            ),
            0.0,
        )

    def _excess(t_val: float) -> float:
        return (
            max(0.0, t_val - float(cudagraph_limit))
            if cudagraph_limit > 0
            else max(0.0, t_val)
        )

    # Fit shared non-negative within-(mode, draft_cg, B) overflow slope on
    # `excess = max(0, T - cudagraph_limit)` (zero inside captured FULL graphs,
    # linear above the graph context cap where eager context-KV spill runs).
    dt_num = 0.0
    dt_den = 0.0
    max_phys_slope = float("inf")
    for tmap in part.draft_bt_groups.values():
        by_excess: defaultdict[float, list[float]] = defaultdict(list)
        for t_val, vals in tmap.items():
            ex = _excess(float(t_val))
            y_med = float(np.median(vals))
            by_excess[ex].append(y_med)
            if ex > 0.0:
                max_phys_slope = min(max_phys_slope, max(0.0, y_med / ex))
        if len(by_excess) < 2:
            continue
        pts = [(ex, float(np.median(ys))) for ex, ys in sorted(by_excess.items())]
        ts = np.asarray([p[0] for p in pts], dtype=np.float64)
        ys = np.asarray([p[1] for p in pts], dtype=np.float64)
        tc = ts - float(np.mean(ts))
        yc = ys - float(np.mean(ys))
        dt_num += float(tc @ yc)
        dt_den += float(tc @ tc)
    draft_tok_slope = max(0.0, dt_num / dt_den) if dt_den > 1e-9 else 0.0
    if max_phys_slope < float("inf"):
        draft_tok_slope = min(draft_tok_slope, max_phys_slope)
    if draft_tok_slope < 1e-10:
        draft_tok_slope = 0.0

    if draft_tok_slope > 0.0:
        tree_p: defaultdict[int, list[float]] = defaultdict(list)
        tree_e: defaultdict[int, list[float]] = defaultdict(list)
        chain_p: defaultdict[int, list[float]] = defaultdict(list)
        chain_e: defaultdict[int, list[float]] = defaultdict(list)
        for (mode_id, is_full_cg, b), tmap in part.draft_bt_groups.items():
            dst = (
                (chain_p if is_full_cg else chain_e)
                if mode_id == 1
                else (tree_p if is_full_cg else tree_e)
            )
            for t_val, vals in tmap.items():
                ex = _excess(float(t_val))
                dst[b].append(max(0.0, float(np.median(vals)) - draft_tok_slope * ex))
        fit_tree = _fit_1d(_merge(tree_p, tree_e))
        draft_chain_ms = _fit_1d(_merge(chain_p, chain_e))
    else:
        fit_tree = _fit_1d(_merge(part.tree_draft_groups, part.tree_draft_eager_groups))
        draft_chain_ms = _fit_1d(
            _merge(part.chain_draft_groups, part.chain_draft_eager_groups)
        )

    effective_draft_active = (
        fit_tree
        if fit_tree is not None
        else draft_active_table.astype(np.float64, copy=True)
    )
    has_skip_draft_probes = bool(part.skip_draft_groups)
    fit_skip = _fit_1d(part.skip_draft_groups)
    draft_skip_ms = (
        np.clip(fit_skip, 0.0, effective_draft_active)
        if fit_skip is not None
        else np.zeros(max_num_reqs + 1, dtype=np.float64)
    )
    return (
        effective_draft_active,
        draft_chain_ms,
        draft_skip_ms,
        has_skip_draft_probes,
        draft_tok_slope,
    )


def _fit_eager_ctx_params(
    eager_by_ctx: Mapping[tuple[Any, ...], Mapping[int, list[float]]],
    ref_ctx: int,
    ctx_windows: CtxWindows,
) -> tuple[float | None, float, bool]:
    """Fit `(alpha_bw_eager, alpha_swa_eager, swa_split_fitted)` on non-FULL pairs."""
    has_pairs = any(
        ref_ctx in cmap and any(ctx > ref_ctx for ctx in cmap)
        for cmap in eager_by_ctx.values()
    )
    if not has_pairs:
        return None, 0.0, False
    fin_wins = [win for _, win in ctx_windows if win is not None and win > 0]
    max_fin_win = max(fin_wins, default=0)
    norm_fin = _normalized_finite_windows(ctx_windows)
    has_full = (not ctx_windows) or any(win is None for _, win in ctx_windows)
    pure_swa = bool(fin_wins) and not has_full

    def _z(ctx_len: int) -> float:
        return (
            _effective_ctx_delta(float(ctx_len), float(ref_ctx), norm_fin)
            if norm_fin
            else 0.0
        )

    beta_cands: list[float] = []
    post_pairs: list[tuple[int, float, float, float]] = []
    for key, cmap in sorted(eager_by_ctx.items()):
        b = int(key[0])
        if b <= 0 or ref_ctx not in cmap:
            continue
        h = max(cmap)
        if h <= ref_ctx:
            continue
        m = min(
            (
                ctx
                for ctx in cmap
                if max_fin_win > 0
                and ctx >= max_fin_win
                and ref_ctx < ctx < h
                and (h - ctx) >= max(256, (ctx - ref_ctx) // 2)
            ),
            default=ref_ctx,
        )
        y0 = float(np.median(cmap[ref_ctx]))
        ym = float(np.median(cmap[m]))
        yh = float(np.median(cmap[h]))
        if pure_swa:
            zh = _z(h)
            if zh > 0.0:
                beta_cands.append((yh - y0) / (float(b) * zh))
            continue
        if m > ref_ctx:
            zm = _z(m)
            if zm > 0.0:
                beta_cands.append(
                    ((ym - y0) - (yh - ym) * float(m - ref_ctx) / float(h - m))
                    / (float(b) * zm)
                )
            post_pairs.append((b, yh - ym, float(h - m), _z(h) - _z(m)))
    swa_slope = max(0.0, float(np.median(beta_cands))) if beta_cands else 0.0
    if pure_swa:
        if beta_cands:
            return 0.0, swa_slope, True
        return _fit_ctx_slope(eager_by_ctx, ref_ctx, ctx_windows), 0.0, False
    if beta_cands and post_pairs:
        num = sum(dy - float(b) * swa_slope * dz for b, dy, _, dz in post_pairs)
        den = sum(float(b) * dl for b, _, dl, _ in post_pairs)
        alpha = max(0.0, num / den) if den > 0.0 else 0.0
        return alpha, swa_slope, True
    return _fit_ctx_slope(eager_by_ctx, ref_ctx, ctx_windows), 0.0, False


def _build_chain_verify_surface(
    part: _PartitionedSamples,
    ref_ctx: int,
    ctx_windows: CtxWindows,
    capture_sizes: Sequence[int] | None,
) -> ChainVerifySurface | None:
    """Build the ordinary-chain verification sub-surface when chain probes exist."""
    if not (
        part.has_chain_verify_probes and (part.chain_full_obs or part.chain_eager_obs)
    ):
        return None
    chain_ref_ctx = part.chain_ref_ctx
    has_chain_ctx_pairs = any(
        len(by_len) >= 2 and chain_ref_ctx in by_len
        for by_len in part.chain_verify_by_ctx.values()
    )
    if has_chain_ctx_pairs:
        (
            chain_ctx_slope_val,
            chain_swa_ctx_slope,
            chain_swa_split_fitted,
            chain_ctx_serial_tokens,
            chain_ctx_serial_slopes,
        ) = _fit_two_regime_ctx_params(
            part.chain_verify_by_ctx,
            chain_ref_ctx,
            ctx_windows,
            capture_sizes=capture_sizes,
        )
        chain_ctx_slope: float | None = float(chain_ctx_slope_val)
    else:
        chain_ctx_slope = None
        chain_swa_ctx_slope = 0.0
        chain_swa_split_fitted = False
        chain_ctx_serial_tokens = None
        chain_ctx_serial_slopes = None

    eager_ctx_slope, eager_swa_slope, eager_swa_split = _fit_eager_ctx_params(
        part.chain_eager_verify_by_ctx,
        chain_ref_ctx,
        ctx_windows,
    )

    chain_full_graph_lines: dict[int, FullGraphLine] | None = None
    chain_identified_caps: frozenset[int] = frozenset()
    if capture_sizes and part.chain_full_obs:
        chain_full_graph_lines, chain_id_set = _fit_full_graph_lines(
            part.chain_full_obs, capture_sizes
        )
        chain_identified_caps = frozenset(chain_id_set)
    return ChainVerifySurface(
        full_graph_lines=chain_full_graph_lines,
        identified_caps=chain_identified_caps,
        base_grid=(
            _build_2d_base_grid(part.chain_full_obs) if part.chain_full_obs else None
        ),
        eager_grid=(
            _build_2d_base_grid(part.chain_eager_obs) if part.chain_eager_obs else None
        ),
        ref_context_len=float(chain_ref_ctx),
        ctx_slope_per_req_tok_ms=chain_ctx_slope,
        swa_ctx_slope_ms=chain_swa_ctx_slope,
        swa_split_fitted=chain_swa_split_fitted,
        ctx_serial_tokens=chain_ctx_serial_tokens,
        ctx_serial_slopes=chain_ctx_serial_slopes,
        eager_ctx_slope_per_req_tok_ms=eager_ctx_slope,
        eager_swa_ctx_slope_ms=eager_swa_slope,
        eager_swa_split_fitted=eager_swa_split,
    )


def build_cost_surface_2d(
    samples: list[StepTimingSample],
    draft_active_table: np.ndarray,
    max_num_reqs: int,
    cudagraph_limit: int,
    *,
    ctx_windows: CtxWindows = (),
    draft_ctx_windows: CtxWindows = (),
    capture_sizes: Sequence[int] | None = None,
) -> CostSurface2D | None:
    """Fit a mode-separated 2D (B, T) + work-span context surface from probes."""
    if not samples:
        return None
    verify_samples = [s for s in samples if not s.skip_drafts] or samples
    ctx_lens = {s.context_len for s in verify_samples}
    # Anchor the primary surface reference on TREE verification samples when
    # present so large KV page sizes (where TREE L0 > CHAIN L0) never misclassify
    # TREE anchors as long-context probes and substitute CHAIN timings.
    tree_verify_samples = [s for s in verify_samples if s.tree_verify]
    ref_ctx = select_ref_context_len(tree_verify_samples or verify_samples)
    part = _partition_profile_samples(
        samples,
        verify_samples,
        ref_ctx,
        cudagraph_limit=cudagraph_limit,
        ctx_windows=ctx_windows,
    )

    if not part.full_obs and not part.eager_obs:
        return None
    all_reqs = {b for b, _ in part.full_obs} | {b for b, _ in part.eager_obs}
    if len(all_reqs) < 2 and len(ctx_lens) < 2 and not part.skip_draft_groups:
        return None

    full_graph_lines: dict[int, FullGraphLine] | None = None
    eager_ordinary_grid: BaseGrid2D | None = (
        _build_2d_base_grid(part.eager_ordinary_obs)
        if part.separate_ordinary and part.eager_ordinary_obs
        else None
    )
    if part.separate_ordinary and part.eager_tree_obs:
        eager_base_grid: BaseGrid2D | None = _build_2d_base_grid(part.eager_tree_obs)
    elif eager_ordinary_grid is not None:
        # No eager tree probes (e.g. cg_limit >= max_decode_tokens): reuse the
        # ordinary eager surface rather than fabricating unmeasured tree delta.
        eager_base_grid = eager_ordinary_grid
    elif capture_sizes and part.full_obs and part.eager_obs:
        eager_base_grid = _build_2d_base_grid(part.eager_obs)
    else:
        eager_base_grid = None

    pad_cost_ratio = 1.0
    if capture_sizes and part.full_obs:
        obs_b_bounds: dict[int, tuple[float, float]] = {}
        full_graph_lines, identified_caps = _fit_full_graph_lines(
            part.full_obs, capture_sizes, obs_b_bounds=obs_b_bounds
        )
        pad_cost_ratio = _summarize_pad_cost_ratio(
            full_graph_lines, identified_caps, obs_b_bounds
        )

    # Fallback / legacy combined 2D grid (keeping eager tail separated above
    # cudagraph_limit when FULL observations exist).
    combined_obs: defaultdict[tuple[int, int], list[float]] = defaultdict(list)
    for key, vals in part.full_obs.items():
        combined_obs[key].extend(vals)
    eager_combined = (
        part.eager_tree_obs
        if (part.separate_ordinary and part.eager_tree_obs)
        else part.eager_obs
    )
    for (b, t), vals in eager_combined.items():
        if not part.full_obs or cudagraph_limit <= 0 or t > cudagraph_limit:
            combined_obs[(b, t)].extend(vals)
    req_grid, tok_grid, base_grid_ms, tail_slope = _build_2d_base_grid(
        combined_obs or part.eager_obs, cudagraph_limit=cudagraph_limit
    )
    if eager_base_grid is not None and eager_base_grid[3] > 0.0:
        tail_slope = eager_base_grid[3]

    (
        draft_ctx_slope,
        draft_ctx_serial_reqs,
        draft_ctx_serial_slopes,
    ) = _fit_two_regime_draft_ctx_params(part.draft_by_ctx, ref_ctx, draft_ctx_windows)
    (
        ctx_slope,
        swa_ctx_slope,
        swa_split_fitted,
        ctx_serial_tokens,
        ctx_serial_slopes,
    ) = _fit_two_regime_ctx_params(
        part.verify_by_ctx,
        ref_ctx,
        ctx_windows,
        capture_sizes=capture_sizes,
    )
    eager_ctx_slope, eager_swa_slope, eager_swa_split = _fit_eager_ctx_params(
        part.eager_verify_by_ctx,
        ref_ctx,
        ctx_windows,
    )
    if not part.verify_by_ctx and eager_ctx_slope is not None:
        # Eager-only runs (--enforce-eager, capture_sizes=[]) have no FULL
        # samples: promote the eager context slope into the primary field.
        ctx_slope = eager_ctx_slope
        swa_ctx_slope = eager_swa_slope
        swa_split_fitted = eager_swa_split
    (
        effective_draft_active,
        draft_chain_ms,
        draft_skip_ms,
        has_skip_draft_probes,
        draft_tok_slope_ms,
    ) = _fit_draft_curves_1d(part, draft_active_table, max_num_reqs, cudagraph_limit)
    chain_verify = _build_chain_verify_surface(
        part, ref_ctx, ctx_windows, capture_sizes
    )
    ordinary_verify_ms = (
        _build_1d_cost_table(
            max_num_reqs,
            [(b, float(np.median(v))) for b, v in sorted(part.ordinary_groups.items())],
            cudagraph_limit=cudagraph_limit,
            floor=_MIN_LATENCY_MS,
        )
        if (part.separate_ordinary and part.ordinary_groups)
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
        draft_active_ms=effective_draft_active,
        draft_skip_ms=draft_skip_ms,
        cudagraph_limit=cudagraph_limit,
        tail_slope_ms_per_tok=tail_slope,
        draft_ctx_slope_per_req_tok_ms=draft_ctx_slope,
        draft_ctx_serial_reqs=draft_ctx_serial_reqs,
        draft_ctx_serial_slopes=draft_ctx_serial_slopes,
        ordinary_verify_ms=ordinary_verify_ms,
        commit_base_ms=commit_base_ms,
        commit_per_req_ms=commit_per_req_ms,
        commit_per_tok_ms=commit_per_tok_ms,
        ctx_windows=ctx_windows,
        draft_ctx_windows=draft_ctx_windows,
        swa_ctx_slope_ms=swa_ctx_slope,
        swa_split_fitted=swa_split_fitted,
        ctx_serial_tokens=ctx_serial_tokens,
        ctx_serial_slopes=ctx_serial_slopes,
        eager_ctx_slope_per_req_tok_ms=eager_ctx_slope,
        eager_swa_ctx_slope_ms=eager_swa_slope,
        eager_swa_split_fitted=eager_swa_split,
        pad_cost_ratio=pad_cost_ratio,
        capture_sizes=(
            np.asarray(sorted(capture_sizes), dtype=np.float64)
            if capture_sizes
            else None
        ),
        full_graph_lines=full_graph_lines,
        eager_base_grid=eager_base_grid,
        eager_ordinary_grid=eager_ordinary_grid,
        chain_verify=chain_verify,
        draft_chain_ms=draft_chain_ms,
        draft_tok_slope_ms=draft_tok_slope_ms,
        prefill_tree_excess_per_pair_ms=part.prefill_tree_excess_per_pair_ms,
        has_skip_draft_probes=has_skip_draft_probes,
    )
