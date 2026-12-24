# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Weight packers for the attention kernels: pure functions of the checkpoint tensors.

Each packer returns a new contiguous tensor (a derived copy); the input is not
modified. Shapes are those of one tensor-parallel rank (8 attention heads).
"""

import torch

HEADS = 8
LATENT = 512  # kv_lora_rank
NOPE = 192  # qk_nope_head_dim
VALUE_DIM = 256  # v_head_dim
KV_B_ROWS_PER_HEAD = NOPE + VALUE_DIM
Q_HEAD = NOPE + 64  # q_b rows per head: nope 192 | rope 64


def _pack_rows_k(w: torch.Tensor) -> torch.Tensor:
    """`[N, K]` BF16 -> 1 KiB blocks per (16-row tile, 32-wide k-step) in `mma.sync`
    lane order: rows
    `16 tile + 8 half + g`, elements `32 step + 8 t + e` at
    `[tile][step][half][g][t][e]`."""
    n, k = w.shape
    if n % 16 or k % 32 or w.dtype != torch.bfloat16:
        raise ValueError(f"expected bf16 [16 i, 32 j], got {w.dtype} {tuple(w.shape)}")
    v = w.contiguous().view(n // 16, 2, 8, k // 32, 4, 8)
    return v.permute(0, 3, 1, 2, 4, 5).contiguous().view(-1)


def pack_q_b(w_qb: torch.Tensor) -> torch.Tensor:
    """q_b tiles for `attn.mla_prologue`: `q_b_proj.weight` of one rank, `[8 * 256,
    2048]` BF16."""
    if tuple(w_qb.shape) != (HEADS * Q_HEAD, 2048):
        raise ValueError(
            f"q_b_proj weight must be [{HEADS * Q_HEAD}, 2048], got {tuple(w_qb.shape)}"
        )
    return _pack_rows_k(w_qb)


def pack_w_uk_t(kv_b_weight: torch.Tensor) -> torch.Tensor:
    """W_UK^T tiles for `attn.mla_prologue`: from `kv_b_proj.weight` of one rank
    (`[8 * 448, 512]` BF16, the
    first 192 rows of each head are W_UK), per head `[512 (latent), 192 (nope)]`
    packed, heads concatenated."""
    if kv_b_weight.dtype != torch.bfloat16 or tuple(kv_b_weight.shape) != (
        HEADS * KV_B_ROWS_PER_HEAD,
        LATENT,
    ):
        raise ValueError(
            f"kv_b_proj weight must be bf16 [{HEADS * KV_B_ROWS_PER_HEAD}, {LATENT}]"
        )
    wt = (
        kv_b_weight.view(HEADS, KV_B_ROWS_PER_HEAD, LATENT)[:, :NOPE, :]
        .transpose(1, 2)
        .contiguous()
    )
    return torch.cat([_pack_rows_k(wt[h]) for h in range(HEADS)])


# ------------------------------------------------------------------ FP8 weights
MX_BLOCK = 32


def mx_requant(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """`w` [N, K] (BF16) as E4M3 codes (uint8 [N, K]) and UE8M0 exponents (uint8
    [N, K / 32]) with `code x 2^(exponent - 127) == w` exactly, or None when a
    32-wide block of `w` has no such form.

    Each block takes the smallest power of two that brings its amax to 448 or below:
    a weight dequantized from MXFP8 (or from any power-of-two block scale over 32-wide
    k-blocks) comes back as exactly its codes when that is its own scale, and as codes
    shifted by a power of two otherwise (normal E4M3 values stay exact)."""
    n, k = w.shape
    if k % MX_BLOCK:
        return None
    wf = w.float().view(n, k // MX_BLOCK, MX_BLOCK)
    amax = wf.abs().amax(-1)
    _, e = torch.frexp(amax)  # amax = m 2^e, m in [0.5, 1)
    s = e - 9  # amax / 2^s in [256, 512)
    s = torch.where(amax > torch.ldexp(torch.full_like(amax, 448.0), s), s + 1, s)
    s = torch.where(amax == 0, torch.zeros_like(s), s)
    if bool(((s < -126) | (s > 127)).any()):
        return None
    codes = torch.ldexp(wf, -s[..., None]).to(torch.float8_e4m3fn)
    back = torch.ldexp(codes.float(), s[..., None])
    if not torch.equal(back.view(torch.int32), wf.view(torch.int32)):
        return None
    return codes.view(torch.uint8).view(n, k), (s + 127).to(torch.uint8)


def pack_q_b_fp8(w_qb: torch.Tensor) -> torch.Tensor | None:
    """FP8 q_b for `attn.mla_prologue(fp8_weights=True)`: `q_b_proj.weight` of one
    rank (`[8 * 256, 2048]`, BF16 dequantized exactly, re-expressed by
    `mx_requant`), or None when it has no exact E4M3 x per-32 power-of-two form.

    Result: flat uint8, one 66 KiB block per head CTA (head h, rank r: rows [256 h +
    32 r, + 32)) of 8 per-warp slices (warp w: k-steps [8 w, 8 w + 8)): codes `[tile
    2][k-step 8][g 8][t 4][half 2][8]` (row `16 tile + 8 half + g`, latent `32 (8 w
    + k-step) + 8 t + e`: a lane's 16 bytes are its two A rows), then the exponents
    `[tile][k-step][g][half]`."""
    if tuple(w_qb.shape) != (HEADS * Q_HEAD, 2048):
        raise ValueError(
            f"q_b_proj weight must be [{HEADS * Q_HEAD}, 2048], got {tuple(w_qb.shape)}"
        )
    q = mx_requant(w_qb)
    if q is None:
        return None
    codes, exps = q
    ctas = HEADS * Q_HEAD // 32
    # [cta][tile][half][g][warp][k-step][t][e]
    c = codes.view(ctas, 2, 2, 8, 8, 8, 4, 8).permute(0, 4, 1, 5, 3, 6, 2, 7)
    e = exps.view(ctas, 2, 2, 8, 8, 8).permute(0, 4, 1, 5, 3, 2)
    return (
        torch.cat([c.reshape(ctas, 8, -1), e.reshape(ctas, 8, -1)], 2)
        .contiguous()
        .view(-1)
    )
