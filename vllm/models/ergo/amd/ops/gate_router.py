# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's gate GEMM, sigmoid + bias top-8, renormalize and routed scaling in
two Triton launches, for the steps of 289..512 rows: above `ROUTER_MAX_ROWS`,
which the `moe_router` route declines, and up to the size where the stock gate
linear + router is as fast.

`_gate_gemm` writes each program's fp32 partial of one K slice to a slab;
`_gate_top8` sums the slices in slice order (the result does not depend on the
launch schedule), applies sigmoid and the correction bias, and selects the top
8 with AITER's tie order.
"""

import torch

from vllm.triton_utils import tl, triton

NUM_EXPERTS = 256
HIDDEN_SIZE = 8192
TOP_K = 8
MIN_ROWS = 289
# Above 512 rows the stock gate linear + router is as fast or faster on MI355X.
MAX_ROWS = 512
# Slab rows: static, so one compiled variant serves every step size.
_SLAB_ROWS = MAX_ROWS + 64
_MAX_SPLITS = 16

# Rows upper bound -> (BM, BN, BK, K splits, num_warps), measured on MI355X.
_CONFIGS = ((512, (64, 128, 64, 16, 4)),)

_slabs: dict[torch.device, torch.Tensor] = {}


@triton.jit
def _gate_gemm(
    X,
    W,
    Slab,
    M,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    KS: tl.constexpr,
    K: tl.constexpr,
    NE: tl.constexpr,
    MP: tl.constexpr,
):
    mt = tl.program_id(0)
    nt = tl.program_id(1)
    ks = tl.program_id(2)
    rows = mt * BM + tl.arange(0, BM)
    cols = nt * BN + tl.arange(0, BN)
    rmask = rows < M
    KCH: tl.constexpr = K // KS
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, KCH, BK):
        kk = ks * KCH + k0 + tl.arange(0, BK)
        a = tl.load(X + rows[:, None] * K + kk[None, :], mask=rmask[:, None], other=0.0)
        b = tl.load(W + cols[:, None] * K + kk[None, :], cache_modifier=".cg")
        acc = tl.dot(a, tl.trans(b), acc)
    tl.store(
        Slab + ks * MP * NE + rows[:, None] * NE + cols[None, :],
        acc,
        mask=rmask[:, None],
    )


@triton.jit
def _gate_top8(
    Slab,
    Bias,
    OutW,
    OutI,
    scaling,
    KS: tl.constexpr,
    NE: tl.constexpr,
    MP: tl.constexpr,
    TOPK: tl.constexpr,
):
    row = tl.program_id(0)
    ecol = tl.arange(0, NE)
    logits = tl.load(Slab + row * NE + ecol)
    for s in tl.static_range(1, KS):
        logits += tl.load(Slab + s * MP * NE + row * NE + ecol)
    scores = 1.0 / (1.0 + tl.exp2(logits * -1.4426950408889634))
    scores = tl.where(scores == scores, scores, 0.0)
    biased = scores + tl.load(Bias + ecol)
    # AITER's wave64 tie order: among equal scores the lowest key wins.
    lane = ecol >> 2
    low2 = (lane & 3) ^ tl.where((lane & 4) != 0, 3, 0)
    bit2 = (((lane >> 2) ^ (lane >> 3)) & 1) << 2
    lane_priority = ((~lane) & 0x38) | bit2 | low2
    expert_key = (lane_priority << 10) | ((ecol & 3) << 8) | ecol
    slots = tl.arange(0, TOPK)
    sel = tl.full((TOPK,), 0, tl.int32)
    for p in tl.static_range(TOPK):
        best = tl.max(biased, axis=0)
        key = tl.min(tl.where(biased == best, expert_key, 1 << 16), axis=0)
        ex = key & (NE - 1)
        sel = tl.where(slots == p, ex, sel)
        biased = tl.where(ecol == ex, float("-inf"), biased)
    w = tl.gather(scores, sel, axis=0)
    w = w / tl.maximum(tl.sum(w, axis=0), 1.0e-20)
    tl.store(OutW + row * TOPK + slots, w * scaling)
    tl.store(OutI + row * TOPK + slots, sel)


def serves(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        MIN_ROWS <= x.shape[0] <= MAX_ROWS
        and x.dtype == weight.dtype == torch.bfloat16
        and tuple(x.shape[1:]) == (HIDDEN_SIZE,)
        and tuple(weight.shape) == (NUM_EXPERTS, HIDDEN_SIZE)
    )


def gate_router(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, scaling: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """(top-k weights fp32 [M, 8], top-k expert ids int32 [M, 8]) of `x`
    bf16 [M, 8192], gate `weight` bf16 [256, 8192] and fp32 correction `bias`."""
    m = x.shape[0]
    assert 1 <= m <= MAX_ROWS
    bm, bn, bk, ks, num_warps = next(c for bound, c in _CONFIGS if m <= bound)
    slab = _slabs.get(x.device)
    if slab is None:
        slab = _slabs[x.device] = torch.empty(
            _MAX_SPLITS * _SLAB_ROWS * NUM_EXPERTS, dtype=torch.float32, device=x.device
        )
    x = x.contiguous()
    topk_weights = torch.empty((m, TOP_K), dtype=torch.float32, device=x.device)
    topk_ids = torch.empty((m, TOP_K), dtype=torch.int32, device=x.device)
    _gate_gemm[(triton.cdiv(m, bm), NUM_EXPERTS // bn, ks)](
        x,
        weight,
        slab,
        m,
        BM=bm,
        BN=bn,
        BK=bk,
        KS=ks,
        K=HIDDEN_SIZE,
        NE=NUM_EXPERTS,
        MP=_SLAB_ROWS,
        num_warps=num_warps,
        num_stages=2,
        matrix_instr_nonkdim=16,
    )
    _gate_top8[(m,)](
        slab,
        bias,
        topk_weights,
        topk_ids,
        scaling,
        KS=ks,
        NE=NUM_EXPERTS,
        MP=_SLAB_ROWS,
        TOPK=TOP_K,
        num_warps=1,
    )
    return topk_weights, topk_ids


def warm_up(weight: torch.Tensor, bias: torch.Tensor, scaling: float) -> None:
    """Compile each config before graph capture."""
    if tuple(weight.shape) != (NUM_EXPERTS, HIDDEN_SIZE) or weight.dtype != torch.bfloat16:
        return
    x = torch.zeros((MAX_ROWS, HIDDEN_SIZE), dtype=torch.bfloat16, device=weight.device)
    for bound, _ in _CONFIGS:
        gate_router(x[:bound], weight, bias, scaling)
