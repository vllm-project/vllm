# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Dispatch RDNA 4 activation conversion and fused projections."""

from collections.abc import Callable

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch

from .activation_quant import launch_activation_quant
from .config import (
    NvFp4GemmConfig,
    overlap_tile,
    pair_partials,
    prefetch_dot,
    small_wmma_rows,
    stream_activation,
)
from .fused_dot import launch_fused_dot
from .overlap_prefill import launch_overlap
from .short_wmma import launch_short_wmma
from .wmma import _tile_params, packed_wmma

_compiled: dict[tuple[object, ...], Callable[..., None]] = {}


def quantize_or_dot(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    factor: torch.Tensor,
    out: torch.Tensor,
    width: int,
    columns: int,
    counters: torch.Tensor | None = None,
    *,
    workspace: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Write a fused projection directly or return packed inputs for WMMA."""
    m, k = x.shape
    if columns:
        n = out.shape[1]
        use_wmma = columns >= 16 and width > 16
        packed_scales = use_wmma and (k != 2048 or columns >= 32)
        args = (
            x,
            out.flatten(),
            weight.view(torch.int32).flatten(),
            scales.view(torch.int32 if packed_scales else torch.uint8).flatten(),
            factor,
        )
        if use_wmma:
            launch = launch_short_wmma
            params = (
                n,
                k,
                width,
                columns,
                pair_partials(m, columns),
                small_wmma_rows(m, n, k),
            )
        else:
            launch = launch_fused_dot
            params = (n, k, width, columns, prefetch_dot(m, n, k, columns))
        result = None
    else:
        if workspace is None:
            a = torch.empty_like(x, dtype=torch.float8_e4m3fn)
            tokens = torch.empty(m, device=x.device, dtype=torch.float32)
        else:
            a, tokens = workspace
        args = (x, a.view(torch.int32).flatten(), tokens, counters)
        launch = launch_activation_quant
        stream_input = stream_activation(
            m, out.shape[1], k, chunk=workspace is not None
        )
        params = (k, width, stream_input, counters is not None)
        result = a, tokens
    stream = fx.Stream(torch.cuda.current_stream(x.device))
    key = (x.device, launch, *params)
    compiled = _compiled.get(key)
    if compiled is None:
        tensors = [
            fx.Empty()
            if v is None
            else flyc.from_torch_tensor(v, use_32bit_stride=True).mark_shape_dynamic(0)
            for v in args
        ]
        _compiled[key] = flyc.compile(launch, *tensors, *params, stream)
    else:
        compiled(*args, *params, stream)
    return result


_overlap_cache: dict[tuple[torch.device, NvFp4GemmConfig], Callable[..., None]] = {}


def overlap_prefill(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    factor: torch.Tensor,
    out: torch.Tensor,
    config: NvFp4GemmConfig,
    rows: tuple[int, ...],
) -> None:
    """Project each prepared chunk while converting the next chunk."""
    mixed = overlap_tile(x.shape[0]) or config
    assert sum(rows) == x.shape[0]
    assert all(r % mixed.group_tile_m == 0 for r in rows[:-1])
    first = rows[0]
    # Only adjacent chunks are live. Reuse each buffer two launches later.
    buffers = [
        (
            x.new_empty((max(chunk_sizes), x.shape[1]), dtype=torch.float8_e4m3fn),
            x.new_empty(max(chunk_sizes), dtype=torch.float32),
        )
        for chunk_sizes in (rows[::2], rows[1::2])
    ]
    a, tokens = buffers[0]
    a, tokens = a[:first], tokens[:first]
    quantize_or_dot(
        x[:first], weight, scales, factor, out[:first], 16, 0, workspace=(a, tokens)
    )
    params = _tile_params(mixed)
    stream = fx.Stream(torch.cuda.current_stream(x.device))
    key = (x.device, mixed)
    compiled = _overlap_cache.get(key)
    start = 0
    for i, size in enumerate(rows[1:], 1):
        end = start + rows[i - 1]
        packed, next_tokens = buffers[i % 2]
        packed = packed[:size]
        next_tokens = next_tokens[:size]
        args = (
            a,
            weight,
            scales,
            factor,
            tokens,
            out[start:end],
            x[end : end + size],
            packed.view(torch.int32).flatten(),
            next_tokens,
        )
        if compiled is None:
            assert mixed.group_tile_n == 64 and mixed.group_threads in (128, 256)
            assert mixed.wave_groups_m == mixed.wave_groups_n == 1
            assert mixed.workgroup_split_k == mixed.split_k == 1
            tensors = [
                flyc.from_torch_tensor(v, use_32bit_stride=True).mark_shape_dynamic(0)
                for v in args
            ]
            compiled = flyc.compile(launch_overlap, *tensors, params, stream)
            _overlap_cache[key] = compiled
        else:
            compiled(*args, params, stream)
        a, tokens = packed, next_tokens
        start = end
    packed_wmma(a, weight, scales, factor, tokens, out[start:], config)
