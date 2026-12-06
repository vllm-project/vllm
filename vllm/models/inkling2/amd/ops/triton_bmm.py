# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton MX batched expert GEMMs (`tl.dot_scaled`) for the Inkling2 MoE:
MXFP8 weights (gfx942 and gfx950) or MXFP4 weights (gfx950).

The GEMMs read expert-sorted activation rows whose expert segments are padded
to the token tile, with block scales in the R8c4 (tile < 128) or R128c4 layout
(`mxfp8`), and the expert weights and their block scales row-major, as stored
in the checkpoint (MXFP8) or requantized in place at load (`mxfp4`).
Outputs are bf16.
"""

import functools
from dataclasses import dataclass

import torch

from vllm.platforms.rocm import on_gfx950
from vllm.triton_utils import tl, triton

from .mxfp8 import _scale_offsets

# Token tile by batch size (tokens up to the first entry); the smallest is one
# 16-row MFMA tile.
_TILES = ((128, 16), (384, 32), (768, 64), (4096, 128), (1 << 31, 256))


@dataclass(frozen=True)
class ExpertPlan:
    """Token tile and launched tiles (an upper bound) for a batch.

    `max_ctas` varies with the batch, so kernels take it at runtime: as a
    constexpr, every new token count would compile new kernels (about a
    second per prefill). `ctas_pow2` bounds it with a power of two that
    depends only on the tile (the largest batch the tile serves)."""

    tile: int
    max_ctas: int
    ctas_pow2: int = 0

    @property
    def rows(self) -> int:
        return self.tile * self.max_ctas


@functools.cache
def expert_plan(
    tokens: int, topk: int, num_experts: int, tile: int | None = None
) -> ExpertPlan:
    """Plan for `tokens` routed to `topk` of all experts, `num_experts`
    of them local."""
    if tile is None:
        tile = next(t for max_tokens, t in _TILES if tokens <= max_tokens)
    max_ctas = _max_ctas(tokens * topk, num_experts, tile)
    bound = max_ctas
    max_tokens = next((m for m, t in _TILES if t == tile), None)
    if max_tokens is not None and max_tokens < 1 << 31:
        bound = max(bound, _max_ctas(max_tokens * topk, num_experts, tile))
    return ExpertPlan(tile, max_ctas, triton.next_power_of_2(bound))


def _max_ctas(rows: int, num_experts: int, tile: int) -> int:
    # Tiles if the local rows fill as many experts as possible, then pile up.
    return min(num_experts, rows) + (rows - min(num_experts, rows)) // tile


@triton.jit(do_not_specialize=["max_ctas"])
def _mxfp8_bmm_kernel(
    A,
    AScale,
    W,
    WScale,
    Out,
    Tiles,
    max_ctas,
    N: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    W_FMT: tl.constexpr = "e4m3",
    A_FMT: tl.constexpr = "e4m3",
):
    # W_FMT "e2m1": MXFP4 weights packed two per byte along K (A8W4).
    WPACK: tl.constexpr = 2 if W_FMT == "e2m1" else 1
    # A_FMT "e2m1": MXFP4 activations, packed the same way (A4W4).
    APACK: tl.constexpr = 2 if A_FMT == "e2m1" else 1
    # Program (n, m) computes BM rows of token tile m // SUB: a part of it, or
    # (for tiles below BM rows) the whole tile. Only routed rows are read and
    # written: past them are the next tile's.
    SUB: tl.constexpr = TILE // BM if TILE >= BM else 1
    pid_m = tl.program_id(1)
    tile = pid_m // SUB
    if tile >= tl.load(Tiles + 2 * max_ctas):
        return
    row_end = tl.load(Tiles + max_ctas + tile)
    row0 = tile * TILE + (pid_m % SUB) * BM
    if row0 >= row_end:
        return
    expert = tl.load(Tiles + tile).to(tl.int64)
    rows = row0 + tl.arange(0, BM)
    row_mask = (rows < row_end)[:, None]
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    ks = tl.arange(0, BK // APACK)
    groups = tl.arange(0, BK // 32)
    a_ptrs = A + rows[:, None].to(tl.int64) * (K // APACK) + ks[None, :]
    wks = tl.arange(0, BK // WPACK)
    w_ptrs = W + (expert * N + cols[:, None]) * (K // WPACK) + wks[None, :]
    ws_ptrs = WScale + (expert * N + cols[:, None]) * (K // 32) + groups[None, :]
    acc = tl.zeros((BM, BN), tl.float32)
    for k in range(0, K, BK):
        scale_cols = k // 32 + groups[None, :]
        a_scale_ptrs = AScale + _scale_offsets(rows[:, None], scale_cols, K // 32, TILE)
        a = tl.load(a_ptrs + k // APACK, row_mask, other=0.0)
        a_scale = tl.load(a_scale_ptrs, row_mask, other=0)
        w = tl.load(w_ptrs + k // WPACK)
        w_scale = tl.load(ws_ptrs + k // 32)
        acc = tl.dot_scaled(a, a_scale, A_FMT, tl.trans(w), w_scale, W_FMT, acc)
    out_ptrs = Out + rows[:, None].to(tl.int64) * N + cols[None, :]
    tl.store(out_ptrs, acc.to(tl.bfloat16), row_mask)


def bmm(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    tiles: torch.Tensor,
    plan: ExpertPlan,
) -> torch.Tensor:
    """bf16 `[plan.rows, N]` expert GEMM of the tile-padded MXFP8 `act` rows
    with their swizzled block scales `act_scale`, by each tile's expert
    (`tiles`: the `moe.route` metadata). `act` may be MXFP4 (uint8, two per
    byte) when the weights are. Rows past each tile's routed rows
    are left uninitialized."""
    # uint8 weights are MXFP4 (e2m1) packed two per byte along K.
    fp4 = weight.dtype == torch.uint8
    a4 = act.dtype == torch.uint8
    num_experts, n, k_w = weight.shape
    k = act.shape[1] * (2 if a4 else 1)
    # The kernel addresses every operand as packed rows.
    assert act.shape[0] == plan.rows and (fp4 or not a4)
    assert a4 or act.dtype == torch.float8_e4m3fn
    assert act_scale.shape == (plan.rows, k // 32) and act_scale.dtype == torch.uint8
    assert weight.dtype == torch.float8_e4m3fn or fp4
    assert k_w == (k // 2 if fp4 else k)
    assert weight_scale.shape == (num_experts, n, k // 32)
    assert act.is_contiguous() and act_scale.is_contiguous()
    assert weight.is_contiguous() and weight_scale.is_contiguous()
    out = torch.empty((plan.rows, n), dtype=torch.bfloat16, device=act.device)
    tile = plan.tile
    bm = min(max(tile, 16), 128)
    gfx950 = on_gfx950()
    bn = 64 if n % 128 else 128
    bk = 256 if k % 256 == 0 and bm >= 64 else 128
    # A4W4 runs its 128 x 128 x 256 tiles on 4 warps.
    warps = 8 if bm == 128 and bk == 256 and not a4 else 4
    # Two stages of the 128 x 128 x 256 block need 66,560 B of LDS: gfx950 has
    # 160 KB, gfx942 64 KB. gfx942's smaller blocks fit two stages, but they
    # slowed decode by 4-13% from 16 requests up on MI300X.
    stages = 2 if gfx950 else 1
    if gfx950 and tile <= 16 and n % 64 == 0:
        # Decode tiles: each CTA is latency-bound on its serial K loop over
        # cold weights, so narrower CTAs, chosen by K and weight format.
        if k % 256:
            bn, stages = 64, 1
        elif fp4:
            bn, bk, warps, stages = 32, 512 if k % 512 == 0 else 256, 2, 3
        elif k % 512 == 0:
            bn, bk, stages = 32, 512, 2
        else:
            bn, bk, warps, stages = 16, 256, 2, 2
    assert n % bn == 0 and k % bk == 0
    sub = tile // bm if tile >= bm else 1
    _mxfp8_bmm_kernel[(n // bn, plan.max_ctas * sub)](
        act,
        act_scale,
        weight,
        weight_scale,
        out,
        tiles,
        plan.max_ctas,
        N=n,
        K=k,
        TILE=tile,
        BM=bm,
        BN=bn,
        BK=bk,
        W_FMT="e2m1" if fp4 else "e4m3",
        A_FMT="e2m1" if a4 else "e4m3",
        num_warps=warps,
        num_stages=stages,
    )
    return out
