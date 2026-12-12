# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Packed NVFP4 matrix-vector product for single-token BF16 inputs."""

import torch

from vllm.triton_utils import tl, triton

from .config import NvFp4GemvConfig


@triton.jit
def _permute_bytes(high, low, selector):
    return tl.inline_asm_elementwise(
        "v_perm_b32 $0, $1, $2, $3",
        constraints="=v,v,v,v",
        args=[high, low, selector],
        dtype=tl.uint32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _dot_bf16_pair(left, right, acc):
    return tl.inline_asm_elementwise(
        "v_dot2_f32_bf16 $0, $1, $2, $3",
        constraints="=v,v,v,v",
        args=[left, right, acc],
        dtype=tl.float32,
        is_pure=True,
        pack=1,
    )


@triton.jit
def _nvfp4_gemv(
    x,
    packed,
    scales,
    table,
    output,
    n: tl.constexpr,
    k_tiles: tl.constexpr,
    block_n: tl.constexpr,
    block_k_tiles: tl.constexpr,
):
    n_index = tl.program_id(0) * block_n + tl.arange(0, block_n)
    scale_slot = tl.arange(0, 4)
    acc = tl.full((block_k_tiles, block_n, 4), 0, tl.float32)
    for stage in range(tl.cdiv(k_tiles, block_k_tiles)):
        k_tile = stage * block_k_tiles + tl.arange(0, block_k_tiles)
        k_valid = k_tile[:, None, None] < k_tiles
        valid = k_valid & (n_index[None, :, None] < n)
        # Match the physical K64 tile order before reducing each output column.
        k_group = k_tile[:, None, None] * 4 + scale_slot[None, None, :]
        group = (
            (n_index[None, :, None] // 64 * k_tiles + k_tile[:, None, None]) * 64
            + n_index[None, :, None] % 64
        ) * 4 + scale_slot[None, None, :]
        scale = tl.load(scales + group, valid, other=0).to(tl.int32)
        lo0 = tl.load(table + scale * 4, valid, other=0)
        lo1 = tl.load(table + scale * 4 + 1, valid, other=0)
        hi0 = tl.load(table + scale * 4 + 2, valid, other=0)
        hi1 = tl.load(table + scale * 4 + 3, valid, other=0)
        for word_index in tl.static_range(2):
            word = tl.load(packed + group * 2 + word_index, valid, other=0)
            even = word & 0x07070707
            odd = (word >> 4) & 0x07070707
            even_lo = _permute_bytes(lo1, lo0, even)
            even_hi = _permute_bytes(hi1, hi0, even) ^ ((word << 4) & 0x80808080)
            odd_lo = _permute_bytes(lo1, lo0, odd)
            odd_hi = _permute_bytes(hi1, hi0, odd) ^ (word & 0x80808080)
            for pair in tl.static_range(2):
                interleave = 0x05010400 + 0x02020202 * pair
                w0 = _permute_bytes(even_hi, even_lo, interleave)
                w1 = _permute_bytes(odd_hi, odd_lo, interleave)
                x_pair = k_group * 8 + word_index * 4 + pair
                x0 = tl.load(x + x_pair, k_valid, other=0)
                x1 = tl.load(x + x_pair + 2, k_valid, other=0)
                acc = _dot_bf16_pair(x0, w0, acc)
                acc = _dot_bf16_pair(x1, w1, acc)
    result = tl.sum(tl.sum(acc, 2), 0)
    tl.store(output + n_index, result, n_index < n)


@triton.jit
def _dot_packed_word(
    word, lo0, lo1, hi0, hi1, x0, x1, x2, x3, acc0, acc1, ILP: tl.constexpr
):
    even = word & 0x07070707
    odd = (word >> 4) & 0x07070707
    e_lo = _permute_bytes(lo1, lo0, even)
    e_hi = _permute_bytes(hi1, hi0, even) ^ ((word << 4) & 0x80808080)
    o_lo = _permute_bytes(lo1, lo0, odd)
    o_hi = _permute_bytes(hi1, hi0, odd) ^ (word & 0x80808080)
    w0 = _permute_bytes(e_hi, e_lo, 0x05010400)
    w1 = _permute_bytes(o_hi, o_lo, 0x05010400)
    w2 = _permute_bytes(e_hi, e_lo, 0x07030602)
    w3 = _permute_bytes(o_hi, o_lo, 0x07030602)
    acc0 = _dot_bf16_pair(x0, w0, acc0)
    if ILP:
        acc1 = _dot_bf16_pair(x2, w1, acc1)
        acc0 = _dot_bf16_pair(x1, w2, acc0)
        acc1 = _dot_bf16_pair(x3, w3, acc1)
    else:
        acc0 = _dot_bf16_pair(x2, w1, acc0)
        acc0 = _dot_bf16_pair(x1, w2, acc0)
        acc0 = _dot_bf16_pair(x3, w3, acc0)
    return acc0, acc1


@triton.jit
def _nvfp4_vector_gemv(
    X,
    W,
    S,
    T,
    Y,
    N: tl.constexpr,
    KT: tl.constexpr,
    BN: tl.constexpr,
    BKT: tl.constexpr,
    ILP: tl.constexpr,
    STAGES: tl.constexpr,
):
    col = tl.program_id(0) * BN + tl.arange(0, BN)
    slot = tl.arange(0, 4)
    acc0 = tl.full((BKT, BN, 4), 0, tl.float32)
    acc1 = tl.full((BKT, BN, 4), 0, tl.float32)
    for step in tl.range(tl.cdiv(KT, BKT), num_stages=STAGES):
        tile = step * BKT + tl.arange(0, BKT)
        k_valid = tile[:, None, None] < KT
        valid = k_valid & (col[None, :, None] < N)
        kg = tile[:, None, None] * 4 + slot[None, None, :]
        group = (
            (col[None, :, None] // 64 * KT + tile[:, None, None]) * 64
            + col[None, :, None] % 64
        ) * 4 + slot[None, None, :]
        w = tl.load(W + group, valid, other=0)
        scale = tl.load(S + group, valid, other=0).to(tl.int32)
        lo = tl.load(T + 2 * scale, valid, other=0)
        hi = tl.load(T + 2 * scale + 1, valid, other=0)
        lo0, lo1 = lo.to(tl.uint32), (lo >> 32).to(tl.uint32)
        hi0, hi1 = hi.to(tl.uint32), (hi >> 32).to(tl.uint32)
        for part in tl.static_range(2):
            word = (w >> (part * 32)).to(tl.uint32)
            x_lo = tl.load(X + kg * 4 + part * 2, k_valid, other=0)
            x_hi = tl.load(X + kg * 4 + part * 2 + 1, k_valid, other=0)
            x0, x1 = x_lo.to(tl.uint32), (x_lo >> 32).to(tl.uint32)
            x2, x3 = x_hi.to(tl.uint32), (x_hi >> 32).to(tl.uint32)
            acc0, acc1 = _dot_packed_word(
                word, lo0, lo1, hi0, hi1, x0, x1, x2, x3, acc0, acc1, ILP
            )
    value = tl.sum(tl.sum(acc0 + acc1, 2), 0)
    tl.store(Y + col, value, col < N)


def packed_bf16_gemv(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    table: torch.Tensor,
    out: torch.Tensor,
    block_n: int,
    vector_config: NvFp4GemvConfig | None = None,
) -> None:
    n = out.size(1)
    k_tiles = x.size(1) // 64
    if vector_config is not None:
        _nvfp4_vector_gemv[(triton.cdiv(n, vector_config.columns),)](
            x.flatten().view(torch.uint64),
            weight.view(torch.uint64),
            scales,
            table.view(torch.uint64),
            out,
            n,
            k_tiles,
            vector_config.columns,
            vector_config.k_tiles,
            vector_config.independent_accumulators,
            vector_config.stages,
            num_warps=vector_config.warps,
        )
        return
    block_k_tiles = triton.next_power_of_2(k_tiles) if block_n == 2 else 16
    _nvfp4_gemv[(triton.cdiv(n, block_n),)](
        x.flatten().view(torch.uint32),
        weight.view(torch.uint32),
        scales,
        table.view(torch.uint32),
        out,
        n,
        k_tiles,
        block_n,
        block_k_tiles,
        num_warps=4,
    )
