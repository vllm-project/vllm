# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv


@triton.jit
def _dequantize_nvfp4_tiles(
    weight,
    scales,
    table,
    output,
    N: tl.constexpr,
    K: tl.constexpr,
    K_TILES: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    n = (tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    k = tl.program_id(1) * BLOCK_K + tl.arange(0, BLOCK_K)
    # Prepared layout is [ceil(N/64), ceil(K/64), 64, 4 K16 groups].
    group = (
        (n[:, None] // 64 * K_TILES + k[None, :] // 64) * 64 + n[:, None] % 64
    ) * 4 + k[None, :] % 64 // 16
    mask = (n[:, None] < N) & (k[None, :] < K)
    weight_byte = group * 8 + k[None, :] % 16 // 8 * 4 + k[None, :] % 4
    packed = tl.load(weight + weight_byte, mask, other=0)
    code = (packed >> (k[None, :] % 8 // 4 * 4)) & 15
    scale = tl.load(scales + group, mask, other=0).to(tl.int32)

    offset = scale * 16 + (code & 7)
    low = tl.load(table + offset).to(tl.uint16)
    high = tl.load(table + offset + 8).to(tl.uint16) ^ ((code & 8) << 4)
    bits = (low | (high << 8)).to(tl.uint16)
    tl.store(
        output + n[:, None] * K + k[None, :],
        bits.to(output.dtype.element_ty, bitcast=True),
        mask,
    )


def matmul_decoded(
    x: torch.Tensor,
    weight: torch.Tensor,
    scales: torch.Tensor,
    table: torch.Tensor,
    n: int,
    *,
    chunk_rows: int = 0,
    batched: bool = False,
) -> torch.Tensor:
    k = x.size(-1)
    decoded = x.new_empty((n, k))
    block_n, block_k = 4, 512
    _dequantize_nvfp4_tiles[(cdiv(n, block_n), cdiv(k, block_k))](
        weight,
        scales,
        table.view(torch.uint8),
        decoded,
        n,
        k,
        cdiv(k, 64),
        block_n,
        block_k,
        num_warps=4,
    )
    rhs = decoded.t()
    if not chunk_rows:
        return torch.matmul(x, rhs)
    if batched:
        rows = x.reshape(-1, chunk_rows, k)
        return torch.bmm(rows, rhs.expand(rows.size(0), -1, -1)).view(-1, n)

    out = x.new_empty((x.size(0), n))
    for rows, destination in zip(
        x.split(chunk_rows), out.split(chunk_rows), strict=True
    ):
        torch.mm(rows, rhs, out=destination)
    return out
