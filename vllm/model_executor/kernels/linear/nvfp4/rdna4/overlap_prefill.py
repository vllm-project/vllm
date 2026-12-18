# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Project a prepared chunk while converting the next chunk to FP8."""

from collections.abc import Callable

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir

from .activation_quant import _pack, _row_scale, quantize_activation
from .config_selector import overlap_tile
from .types import NvFp4GemmConfig
from .wmma import _tile_params, _wmma_tile, packed_wmma


@flyc.kernel
def _project_and_convert(
    a: fx.Tensor,
    weights: fx.Tensor,
    scales: fx.Tensor,
    factor: fx.Tensor,
    tokens: fx.Tensor,
    out: fx.Tensor,
    x: fx.Tensor,
    packed_out: fx.Tensor,
    next_tokens: fx.Tensor,
    params: fx.Constexpr,
):
    # Queue the projection tiles first. The remaining groups prepare
    # disjoint rows for the next launch.
    shared = fx.SharedAllocator()

    tile = NvFp4GemmConfig(*params)
    threads = tile.group_threads

    def project(index):
        _wmma_tile(
            a,
            weights,
            scales,
            factor,
            tokens,
            out,
            fx.Empty(),
            fx.Empty(),
            576,
            7168,
            params,
            index,
            shared,
        )

    def convert(row):
        # Short grids traverse a column at a time with K4 copies.
        # Otherwise use K8 copies and finish any remaining K4 vector.
        width = 7168 // threads
        short = threads == 256 and tile.traversal_group_m > 1
        vectors = 0 if short else width // 8
        singles = width // 4 - vectors * 2
        waves = threads // 32
        lane = fx.thread_idx.x
        lds = ir.ArrayAttr.get([ir.Attribute.parse("#gpu.address_space<workgroup>")])
        scratch = (
            shared.allocate(fx.Array[fx.Float32, waves, 16])
            .peek()
            .view(fx.make_layout(waves, 1))
        )
        values = fx.make_rmem_tensor(width, fx.BFloat16)
        src = fx.get_iter(fx.rocdl.make_buffer_tensor(x, max_size=False))
        load = fx.make_copy_atom(fx.rocdl.BufferCopy128b(3), fx.BFloat16)
        for j in fx.range_constexpr(vectors):
            offset = row * 7168 + (lane + j * threads) * 8
            vec = fx.make_view(src + offset, fx.make_layout(8, 1))
            part = fx.make_fragment_like(vec)
            fx.copy(load, vec, part)
            for i in fx.range_constexpr(8):
                values[j * 8 + i] = part[i]
        for j in fx.range_constexpr(singles):
            offset = row * 7168 + ((vectors * 2 + j) * threads + lane) * 4
            vec = fx.make_view(src + offset, fx.make_layout(4, 1))
            part = fx.make_fragment_like(vec)
            small = fx.make_copy_atom(fx.rocdl.BufferCopy64b(3), fx.BFloat16)
            fx.copy(small, vec, part)
            for i in fx.range_constexpr(4):
                values[vectors * 8 + j * 4 + i] = part[i]
        scale = _row_scale(values, waves, scratch, lds, width, 1, 1, False, False)
        packed = _pack(values, scale, width)
        for j in fx.range_constexpr(vectors):
            offset = row * (7168 // 4) + (lane + j * threads) * 2
            dst = fx.make_view(fx.get_iter(packed_out) + offset, fx.make_layout(2, 1))
            pair = fx.make_rmem_tensor(2, fx.Int32)
            pair[0] = fx.Int32(packed[j * 2])
            pair[1] = fx.Int32(packed[j * 2 + 1])
            dst.store(pair.load())
        for j in fx.range_constexpr(singles):
            offset = row * (7168 // 4) + (vectors * 2 + j) * threads + lane
            packed_out[offset] = fx.Int32(packed[vectors * 2 + j])
        token_dst = next_tokens
        if lane == 0:
            token_dst[row] = scale

    index = fx.block_idx.x
    tiles = fx.get_scalar(a.shape[0]) // tile.group_tile_m * 9
    if index < tiles:
        project(index)
    else:
        convert(index - tiles)


@flyc.jit
def _launch_overlap(
    a: fx.Tensor,
    weights: fx.Tensor,
    scales: fx.Tensor,
    factor: fx.Tensor,
    tokens: fx.Tensor,
    out: fx.Tensor,
    x: fx.Tensor,
    packed: fx.Tensor,
    next_tokens: fx.Tensor,
    params: fx.Constexpr,
    stream: fx.Stream,
):
    tile = NvFp4GemmConfig(*params)
    blocks = fx.get_scalar(a.shape[0]) // tile.group_tile_m * 9 + fx.get_scalar(
        x.shape[0]
    )
    _project_and_convert(
        a, weights, scales, factor, tokens, out, x, packed, next_tokens, params
    ).launch(grid=(blocks, 1, 1), block=(tile.group_threads, 1, 1), stream=stream)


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
    quantize_activation(x[:first], out.shape[1], 16, workspace=(a, tokens))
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
            compiled = flyc.compile(_launch_overlap, *tensors, params, stream)
            _overlap_cache[key] = compiled
        else:
            compiled(*args, params, stream)
        a, tokens = packed, next_tokens
        start = end
    packed_wmma(a, weight, scales, factor, tokens, out[start:], config)
