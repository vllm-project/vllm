# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch.nn.functional as F

GROUP_SIZE = 256
_ACT_MIN_SCALE = 2.0**-24
# Bounds the reference's scratch memory: elements of one [groups, M, N] tile.
_REF_TILE = 1 << 23
_REF_ROWS = 4096


def unpack_uint4(packed: torch.Tensor) -> torch.Tensor:
    """[N, K / 2] bytes -> [N, K] codes. The low nibble is the even column."""
    return torch.stack((packed & 0x0F, packed >> 4), dim=-1).flatten(-2)


def dequantize(
    packed: torch.Tensor, scale: torch.Tensor, offset: torch.Tensor
) -> torch.Tensor:
    """The BF16 weights the checkpoint was trained with."""
    q = unpack_uint4(packed).unflatten(-1, (scale.shape[-1], -1)).float()
    weight = (q + offset.float().unsqueeze(-1)) * scale.float().unsqueeze(-1)
    return weight.flatten(-2).to(torch.bfloat16)


def act_quant(
    x: torch.Tensor, group_size: int = GROUP_SIZE, *, peak: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Symmetric INT8 per token: x [M, K] -> codes [M, K] int8, scales [M]
    float32 (each an FP16 value), code sums per group [M, K / group] int32."""
    x = x.float()
    if peak is None:
        peak = x.abs().amax(-1, keepdim=True)
    scale = (peak / 127.0).clamp(min=_ACT_MIN_SCALE)
    scale = scale.to(torch.float16).float()
    codes = torch.round(x / scale).clamp(-127, 127).to(torch.int8)
    sums = codes.unflatten(-1, (-1, group_size)).sum(-1, dtype=torch.int32)
    return codes, scale.squeeze(-1), sums


def w4a8(
    qx: torch.Tensor,
    xs: torch.Tensor,
    sx: torch.Tensor,
    qw: torch.Tensor,
    ws: torch.Tensor,
    off: torch.Tensor,
) -> torch.Tensor:
    """The product `xs * sum_g ws * (sum_k qx * qw + off * sx)`, [M, N] in BF16.

    The dot product of a group is an integer below 2**19, so FP32 holds it and
    every partial sum exactly. Only the sum over groups rounds, in FP64.
    """
    m, (n, groups) = qx.shape[0], ws.shape
    y = torch.empty((m, n), dtype=torch.bfloat16, device=qx.device)
    step_m = max(1, _REF_TILE // (groups * min(n, _REF_ROWS)))
    for j in range(0, n, _REF_ROWS):
        rows = slice(j, j + _REF_ROWS)
        # [G, group, N]
        w = unpack_uint4(qw[rows]).unflatten(-1, (groups, -1)).permute(1, 2, 0)
        w = w.float()
        scale = ws[rows].t().double().unsqueeze(1)
        offset = off[rows].t().double().unsqueeze(1)
        for i in range(0, m, step_m):
            toks = slice(i, i + step_m)
            x = qx[toks].unflatten(-1, (groups, -1)).transpose(0, 1).float()
            dot = torch.bmm(x, w).double()
            acc = (dot + offset * sx[toks].t().unsqueeze(-1)) * scale
            y[toks, rows] = (acc.sum(0) * xs[toks].double().unsqueeze(-1)).to(y.dtype)
    return y


def w4a16(
    x: torch.Tensor, qw: torch.Tensor, ws: torch.Tensor, off: torch.Tensor
) -> torch.Tensor:
    """Multiply x by the dequantized weight: [M, N] in BF16, accumulated in FP32."""
    x = x.float()
    chunks = [
        F.linear(x, dequantize(q, s, o).float()).to(torch.bfloat16)
        for q, s, o in zip(
            qw.split(_REF_ROWS), ws.split(_REF_ROWS), off.split(_REF_ROWS), strict=True
        )
    ]
    return torch.cat(chunks, dim=-1)
