# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Dispatch the two projections and their optional conversion/reduction passes."""

from collections.abc import Callable
from contextlib import nullcontext
from functools import partial
from typing import NamedTuple

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.compiler.kernel_function import CompilationContext

from vllm.model_executor.warmup.jit_warmup import VllmJitKernel

from .common import DOWN, MAX_TOKENS, WAVE, Geometry
from .config import Direct, GroupedSplitKConfig
from .kernels.decode_dot import launch_decode_dot
from .kernels.expert_routing import launch_expert_routing
from .kernels.fp8_quant import launch_fp8_quant, launch_fp8_quant_with_metadata
from .kernels.grouped_split_k import launch_grouped_split_k
from .kernels.grouped_wmma import launch_grouped_wmma
from .kernels.topk_reduce import launch_topk_reduce
from .selector import select
from .workspace import views, workspace_size

# Calling a FlyDSL JIT launcher directly retraces it even on an artifact
# cache hit. Keep compiled functions alive for the lifetime of captured graphs.
_executables: dict[tuple, Callable] = {}


def _run(launcher: Callable, args: tuple) -> None:
    # Torch tensors have dynamic dimensions and strides except the first
    # unit stride. Everything between tensor arguments and stream is constexpr.
    signature = tuple(
        (arg.dtype, arg.ndim, arg.stride().index(1))
        if isinstance(arg, torch.Tensor)
        else arg
        for arg in args[:-1]
    )
    device = args[0].device
    if args[0].is_meta:
        device = torch.device("cuda", torch.accelerator.current_device_index())
    key = (launcher, device, signature)
    compiled = _executables.get(key)
    if compiled is None:
        compiled = flyc.compile(launcher, *args, compile_only=True)
        _executables[key] = compiled
    if not args[0].is_meta:
        compiled(*args)


def _chunk(
    x, w1, w2, s1, s2, g1, g2, topk_weights, topk_ids, out, scratch, act, stream
):
    tokens, h = x.shape
    i, experts, top = w2.shape[2] * 2, w1.shape[0], topk_ids.shape[1]
    geometry = (h, i, experts, top)
    plan = select(tokens, geometry)
    ws = views(scratch, tokens, geometry)
    mid = ws["mid"]
    ids, weights = topk_ids.view(-1), topk_weights.view(-1)
    if isinstance(plan, Direct):
        _run(
            launch_decode_dot,
            (
                x,
                w1,
                s1,
                g1,
                ids,
                weights,
                mid,
                i,
                h,
                top,
                act,
                plan.gate.kernel_args,
                stream,
            ),
        )
        _run(
            launch_decode_dot,
            (
                mid,
                w2,
                s2,
                g2,
                ids,
                weights,
                out,
                h,
                i,
                top,
                DOWN,
                plan.down.kernel_args,
                stream,
            ),
        )
        return

    # Route IDs index the flattened [token, slot] array. The worklist and
    # its counters are rebuilt on device on every replay, including empty
    # experts. Use a bounded scan so nearby token counts share a binary.
    gate, down = plan.gate, plan.down
    order, total = ws["order"], ws["total"]
    gate_tiles = ws["gate"]
    down_tiles = ws.get("down", gate_tiles)
    parts = ws["parts"]
    if down.stripe:
        parts = parts.view(-1, down.stripe)
    capacity = (1 << (tokens - 1).bit_length()) * top
    _run(
        launch_expert_routing,
        (
            x,
            ws["x8"],
            ws["sx"],
            ids,
            order,
            gate_tiles,
            down_tiles,
            total,
            ws.get("ordinals", ids),
            ws.get("gate_done", total),
            ws.get("down_done", total),
            parts,
            out,
            plan.encode is None,
            h // down.bn if plan.reduce is None else 0,
            top,
            plan.route.scan_config(capacity, experts, gate.bm, down.bm),
            experts,
            gate.bm,
            down.bm,
            h,
            plan.route.style,
            plan.route.threads,
            down.sorted_rows,
            stream,
        ),
    )

    def project(layout, a, sa, w, s, g, tiles, dst, n, k, activation):
        if isinstance(layout, GroupedSplitKConfig):
            _run(
                launch_grouped_split_k,
                (
                    a,
                    sa,
                    w,
                    s,
                    g,
                    order,
                    tiles,
                    total,
                    dst,
                    n,
                    k,
                    top,
                    activation,
                    layout.kernel_args,
                    stream,
                ),
            )
            return

        # The last producer of an entire intermediate row can quantize
        # it immediately. For down it can instead reduce all top-k slots.
        # Unused operands are compiled out of ordinary panels.
        fused = plan.reduce is None if activation == DOWN else plan.encode is None
        if fused:
            arrivals = ws["down_done" if activation == DOWN else "gate_done"]
            result = out if activation == DOWN else ws["mid8"]
            dynamic, route_ids = ws["sm"], ids
        else:
            arrivals, result, dynamic, route_ids = total, dst, sa, order
        hints = (
            CompilationContext.compile_hints({"waves_per_eu": layout.min_waves})
            if layout.min_waves and not fused
            else nullcontext()
        )
        with hints:
            _run(
                launch_grouped_wmma,
                (
                    a,
                    sa,
                    w,
                    s,
                    g,
                    order,
                    tiles,
                    total,
                    weights,
                    dst,
                    arrivals,
                    result,
                    dynamic,
                    route_ids,
                    n,
                    k,
                    top,
                    activation,
                    fused,
                    layout.kernel_args,
                    stream,
                ),
            )

    project(gate, ws["x8"], ws["sx"], w1, s1, g1, gate_tiles, mid, i, h, act)
    b, sb = ws["mid8"], ws["sm"]
    encode = plan.encode
    if encode is not None:
        if down.fold:
            assert encode.rows == 1
            _run(
                launch_fp8_quant_with_metadata,
                (
                    mid,
                    b,
                    sb,
                    order,
                    weights,
                    total,
                    ids,
                    g2,
                    i,
                    encode.kernel_args,
                    down.fold,
                    stream,
                ),
            )
        else:
            assert top % encode.rows == 0
            assert encode.rows == 1 or encode.threads == WAVE
            _run(
                launch_fp8_quant,
                (mid, b, sb, i, encode.kernel_args, down.slab_width, stream),
            )

    # A window limits the scratch used for the partial top-k outputs.
    span = h // down.windows
    for start in range(0, h, span):
        window = slice(start, start + span)
        project(
            down,
            b,
            sb,
            w2[:, window],
            s2[:, window],
            g2,
            down_tiles,
            parts,
            span,
            i,
            DOWN,
        )
        if plan.reduce is not None:
            _run(
                launch_topk_reduce,
                (
                    parts,
                    ws.get("ordinals", ids),
                    total,
                    out[:, window],
                    g2,
                    span,
                    top,
                    plan.reduce.kernel_args,
                    down.sorted_rows,
                    stream,
                ),
            )


def moe_nvfp4(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    s1: torch.Tensor,
    s2: torch.Tensor,
    g1: torch.Tensor,
    g2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    out: torch.Tensor,
    scratch: torch.Tensor,
    activation: tuple[str, float, float],
) -> None:
    """Consume packed E2M1 weights with one E4M3 scale per K16 group."""
    with torch.accelerator.device_index(x.device.index):
        stream = fx.Stream(torch.cuda.current_stream())
        s1, s2 = s1.view(torch.uint8), s2.view(torch.uint8)
        for start in range(0, x.shape[0], MAX_TOKENS):
            rows = slice(start, start + MAX_TOKENS)
            _chunk(
                x[rows],
                w1,
                w2,
                s1,
                s2,
                g1,
                g2,
                topk_weights[rows],
                topk_ids[rows],
                out[rows],
                scratch,
                activation,
                stream,
            )


class _WarmupKey(NamedTuple):
    geometry: Geometry
    activation: tuple[str, float, float]
    device_id: int
    tokens: int


class _Rdna4Nvfp4Warmup(VllmJitKernel[_WarmupKey]):
    """Trace each specialization once with meta tensors, without launching."""

    def get_warmup_keys(
        self,
        geometry: Geometry,
        activation: tuple[str, float, float],
        device_id: int,
        max_tokens: int,
    ) -> list[_WarmupKey]:
        # Selection changes at the log midpoint of each bucket, while the
        # routing scan capacity changes immediately after each power of two.
        # One representative on either side covers both kinds of change.
        limit = min(max_tokens, MAX_TOKENS)
        if limit <= 0:
            return []
        sizes = {limit}
        for power in range(limit.bit_length()):
            size = 1 << power
            sizes.add(size)
            if size < limit:
                sizes.add(size + 1)
        return [_WarmupKey(geometry, activation, device_id, m) for m in sorted(sizes)]

    def compile(self, compile_key: _WarmupKey) -> None:
        geometry, act, device_id, m = compile_key
        h, i, e, top_k = geometry
        empty = partial(torch.empty, device="meta")
        with torch.accelerator.device_index(device_id):
            _chunk(
                empty(m, h, dtype=torch.bfloat16),
                empty(e, 2 * i, h // 2, dtype=torch.uint8),
                empty(e, h, i // 2, dtype=torch.uint8),
                empty(e, 2 * i, h // 16, dtype=torch.uint8),
                empty(e, h, i // 16, dtype=torch.uint8),
                empty(e, dtype=torch.float32),
                empty(e, dtype=torch.float32),
                empty(m, top_k, dtype=torch.float32),
                empty(m, top_k, dtype=torch.int32),
                empty(m, h, dtype=torch.bfloat16),
                empty(workspace_size(m, geometry), dtype=torch.bfloat16),
                act,
                fx.Stream(None),
            )


warmup = _Rdna4Nvfp4Warmup()
