# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step times from the step-cost table timed at startup: decode by batch size
and context, prefill by tokens, requests and CUDA graph regime. A step with
both costs their sum; its total tokens decide the graph regime."""

import bisect
import math
from collections.abc import Callable, Iterable, Sequence
from typing import Any

GRAPH_MODES = ("FULL", "PIECEWISE")


def interp(xs: Sequence[float], ys: Sequence[float], x: float) -> float:
    """Piecewise-linear interpolation, extending the end segments linearly."""
    if len(xs) == 1:
        return ys[0]
    i = min(max(bisect.bisect_right(xs, x) - 1, 0), len(xs) - 2)
    x0, x1 = xs[i], xs[i + 1]
    return ys[i] + (ys[i + 1] - ys[i]) * (x - x0) / (x1 - x0)


def interp_clamped(xs: Sequence[float], ys: Sequence[float], x: float) -> float:
    """Piecewise-linear interpolation, flat beyond the ends."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    return interp(xs, ys, x)


def median(values: Iterable[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _row_ms(row: dict[str, Any]) -> float:
    return row["forward_ms"] + row.get("drafter_ms", 0.0)


def _curve(points: dict[int, list[float]]) -> tuple[list[int], list[float]]:
    xs = sorted(points)
    return xs, [median(points[x]) for x in xs]


class StepCostModel:
    """`decode_ms`: a decode-only step of n requests at a mean context.
    `prefill_ms`: what `tokens` new tokens across `num_prefills` requests add
    to a step with `num_decodes` decodes."""

    def __init__(
        self, steps: Sequence[dict[str, Any]], meta: dict[str, Any] | None = None
    ) -> None:
        meta = meta or {}
        decode_rows = [
            r
            for r in steps
            if r["kind"] == "decode" and r.get("context_mix", "uniform") == "uniform"
        ]
        if not decode_rows:
            raise ValueError("Step-cost profile has no uniform decode steps")
        self.decode_query_len = int(
            meta.get("decode_query_len") or decode_rows[0].get("decode_query_len") or 1
        )
        by_ctx: dict[int, dict[int, list[float]]] = {}
        by_n: dict[int, list[float]] = {}
        for r in decode_rows:
            n, ctx = r["num_decodes"], r["decode_context_len"]
            by_ctx.setdefault(ctx, {}).setdefault(n, []).append(_row_ms(r))
            by_n.setdefault(n, []).append(_row_ms(r))
        self._dec_ctx = sorted(by_ctx)
        self._dec_curves = [_curve(by_ctx[c]) for c in self._dec_ctx]
        self._dec_any = _curve(by_n)

        prefill_rows = [r for r in steps if r["kind"] == "prefill"]
        if not prefill_rows:
            raise ValueError("Step-cost profile has no prefill steps")
        base_ctx = min(r.get("chunk_context_len", 0) for r in prefill_rows)
        single: dict[bool, dict[int, list[float]]] = {}
        multi: dict[bool, dict[int, dict[int, list[float]]]] = {}
        graph_tokens: list[int] = []
        for r in prefill_rows:
            if r.get("chunk_context_len", 0) != base_ctx:
                continue
            tokens = r.get("prefill_tokens") or r["chunk"]
            graphed = r.get("cudagraph_mode", "") in GRAPH_MODES
            if graphed:
                graph_tokens.append(tokens)
            num_prefills = r.get("num_prefills", 1)
            if num_prefills == 1:
                single.setdefault(graphed, {}).setdefault(tokens, []).append(_row_ms(r))
            else:
                multi.setdefault(graphed, {}).setdefault(num_prefills, {}).setdefault(
                    tokens, []
                ).append(_row_ms(r))
        self._pre = {g: _curve(points) for g, points in single.items()}
        # Per regime and request count: cost relative to one request.
        self._packing: dict[bool, dict[int, tuple[list[int], list[float]]]] = {}
        for g, by_r in multi.items():
            if g not in self._pre:
                continue
            ts1, ms1 = self._pre[g]
            for r_count, points in by_r.items():
                ts, mss = _curve(points)
                ratios = [m / interp_clamped(ts1, ms1, t) for t, m in zip(ts, mss)]
                self._packing.setdefault(g, {})[r_count] = (ts, ratios)
        self.token_graph_max = (
            int(meta.get("token_graph_max") or max(graph_tokens)) if graph_tokens else 0
        )
        self.chunk_sizes = sorted({t for points in single.values() for t in points})

    @classmethod
    def from_file(cls, path: str) -> "StepCostModel":
        import json

        with open(path) as f:
            table = json.load(f)
        return cls(table["steps"], table.get("meta"))

    def decode_ms(self, num_decodes: float, context: float | None = None) -> float:
        """Decode-only step; without a context, the median over contexts."""
        if num_decodes <= 0:
            return 0.0
        if context is None or len(self._dec_ctx) == 1:
            return interp(*self._dec_any, num_decodes)
        ctxs = self._dec_ctx
        if context <= ctxs[0]:
            return interp(*self._dec_curves[0], num_decodes)
        if context >= ctxs[-1]:
            return interp(*self._dec_curves[-1], num_decodes)
        i = bisect.bisect_right(ctxs, context) - 1
        lo = interp(*self._dec_curves[i], num_decodes)
        hi = interp(*self._dec_curves[i + 1], num_decodes)
        return lo + (hi - lo) * (context - ctxs[i]) / (ctxs[i + 1] - ctxs[i])

    def graphed(self, num_decodes: int, tokens: int) -> bool:
        """Whether a step of these decodes and prefill tokens fits a
        token-keyed CUDA graph."""
        return (
            True in self._pre
            and num_decodes * self.decode_query_len + tokens <= self.token_graph_max
        )

    def _regime(self, num_decodes: int, tokens: int) -> bool:
        graphed = self.graphed(num_decodes, tokens)
        return graphed if graphed in self._pre else not graphed

    def prefill_ms(
        self, tokens: float, num_decodes: int = 0, num_prefills: int = 1
    ) -> float:
        if tokens <= 0:
            return 0.0
        regime = self._regime(num_decodes, int(tokens))
        ts, mss = self._pre[regime]
        # A few tokens still pay the step's fixed cost: flat below the grid.
        ms = mss[0] if tokens <= ts[0] else interp(ts, mss, tokens)
        if num_prefills > 1:
            ms *= self._packing_ratio(regime, num_prefills, tokens)
        return ms

    def extra_ms(self, num_decodes: int, chunk: float) -> float:
        """What a prefill chunk of one request adds to a step of decodes."""
        return self.prefill_ms(chunk, num_decodes)

    def _packing_ratio(self, regime: bool, num_prefills: int, tokens: float) -> float:
        table = self._packing.get(regime)
        if not table:
            return 1.0
        counts = [1, *sorted(table)]
        ratios = [1.0] + [interp_clamped(*table[r], tokens) for r in counts[1:]]
        return interp_clamped(counts, ratios, num_prefills)

    def max_packed(self, tokens: int, limit: float = 1.1) -> int | None:
        """Most requests one prefill of `tokens` can hold at no more than
        `limit` times the cost of one; None without multi-request rows."""
        regime = self._regime(0, tokens)
        table = self._packing.get(regime)
        if not table:
            return None
        best = 1
        for r in sorted(table):
            if interp_clamped(*table[r], tokens) > limit:
                break
            best = r
        return best

    def chunk_candidates(self, num_decodes: int, max_tokens: int) -> list[int]:
        """Profiled prefill sizes, plus the largest that keeps the step on a
        token-keyed CUDA graph next to `num_decodes` decodes."""
        sizes = {c for c in self.chunk_sizes if c <= max_tokens}
        fit = self.token_graph_max - num_decodes * self.decode_query_len
        if 0 < fit <= max_tokens:
            sizes.add(fit)
        return sorted(sizes)


def best_prefill_rate(
    decode_ms: float,
    step_ms: float,
    chunk_ms: Callable[[int], float],
    chunks: Iterable[int],
    max_stall_ms: float = float("inf"),
) -> tuple[float, int, float]:
    """(tokens/ms, chunk, stall ms) of the best chunk at a mean step of `step_ms`.
    A chunk adding p ms runs every K = ceil(p / (step_ms - decode_ms)) steps;
    chunks adding more than `max_stall_ms` are skipped."""
    headroom = step_ms - decode_ms
    best = (0.0, 0, 0.0)
    if headroom <= 0:
        return best
    for chunk in chunks:
        stall = chunk_ms(chunk)
        if chunk <= 0 or stall <= 0 or stall > max_stall_ms:
            continue
        steps = max(math.ceil(stall / headroom), 1)
        rate = chunk / (steps * decode_ms + stall)
        if rate > best[0]:
            best = (rate, chunk, stall)
    return best
