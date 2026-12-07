# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM120/121 expert GEMMs with native NVFP4 MMA and dequantized MXFP8.

Weights remain row-major, while activations retain Inkling2's tile-padded
R8c4/R128c4 layout and its four-or-six quantization and outer row scales.
"""

from collections.abc import Iterator
from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    DispatchSpec,
    TritonWarmupTensor,
    triton_kernel_dispatcher_with_warmup,
)
from vllm.triton_utils import tl, triton

from . import eager_token_counts
from .block_scales import _scale_offsets
from .trtllm_bmm import ExpertPlan, expert_plan


@triton.jit
def _expert_gemm(
    Act,
    ActScale,
    RowScale,
    Weight,
    WeightScale,
    ExpertScale,
    Out,
    Tiles,
    MAX_CTAS: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    tile = tl.program_id(0)
    if tile >= tl.load(Tiles + 2 * MAX_CTAS):
        return
    expert = tl.load(Tiles + tile).to(tl.int64)
    row_end = tl.load(Tiles + MAX_CTAS + tile)
    rows = tile * TILE + tl.program_id(1) * BM + tl.arange(0, BM)
    valid = rows < tl.minimum(row_end, (tile + 1) * TILE)
    cols = tl.program_id(2) * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for k in range(tl.cdiv(K, BK)):
        packed = k * (BK // 2) + tl.arange(0, BK // 2)
        groups = k * (BK // 16) + tl.arange(0, BK // 16)
        a = tl.load(
            Act + rows[:, None].to(tl.int64) * (K // 2) + packed[None, :],
            valid[:, None] & (packed[None, :] < K // 2),
            other=0,
        )
        a_scale = tl.load(
            ActScale + _scale_offsets(rows[:, None], groups[None, :], K // 16, TILE),
            valid[:, None] & (groups[None, :] < K // 16),
            other=0.0,
        )
        w = tl.load(
            Weight + (expert * N + cols[None, :]) * (K // 2) + packed[:, None],
            (cols[None, :] < N) & (packed[:, None] < K // 2),
            other=0,
        )
        w_scale = tl.load(
            WeightScale + (expert * N + cols[:, None]) * (K // 16) + groups[None, :],
            (cols[:, None] < N) & (groups[None, :] < K // 16),
            other=0.0,
        )
        acc = tl.dot_scaled(a, a_scale, "e2m1", w, w_scale, "e2m1", acc)
    acc *= tl.load(ExpertScale + expert)
    acc *= tl.load(RowScale + rows, valid, other=0)[:, None]
    tl.store(
        Out + rows[:, None].to(tl.int64) * N + cols[None, :],
        acc,
        valid[:, None] & (cols[None, :] < N),
    )


@triton.jit
def _dequant_e4m3(values, exponents):
    exponents = exponents.to(tl.uint32)
    scales = tl.where(exponents == 0, 0x00400000, exponents << 23)
    scales = scales.to(tl.float32, bitcast=True)
    return (values.to(tl.float32) * scales).to(tl.bfloat16)


@triton.jit
def _expand_scales(scales):
    rows: tl.constexpr = scales.shape[0]
    groups: tl.constexpr = scales.shape[1]
    scales = tl.broadcast_to(scales[:, :, None], (rows, groups, 32))
    return tl.reshape(scales, (rows, groups * 32))


@triton.jit
def _mxfp8_gemm(
    Act,
    ActScale,
    Weight,
    WeightScale,
    ExpertScale,
    Out,
    Tiles,
    MAX_CTAS: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    TILE: tl.constexpr,
    BN: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
):
    T_BLOCKS: tl.constexpr = tl.cdiv(TILE, BT)
    tl.extra.cuda.gdc_wait()
    pid_t = tl.program_id(1)
    tile = pid_t // T_BLOCKS
    if tile >= tl.load(Tiles + 2 * MAX_CTAS):
        return
    expert = tl.load(Tiles + tile).to(tl.int64)
    row_end = tl.load(Tiles + MAX_CTAS + tile)
    rows = tile * TILE + (pid_t % T_BLOCKS) * BT + tl.arange(0, BT)
    row_mask = rows < tl.minimum(row_end, (tile + 1) * TILE)
    cols = tl.program_id(0) * BN + tl.arange(0, BN)
    col_mask = cols < N
    weight = Weight + expert * N * K
    weight_scale = WeightScale + expert * N * (K // 32)
    acc = tl.zeros((BN, BT), tl.float32)
    for k in range(0, K, BK):
        kp = k + tl.arange(0, BK)
        kg = k // 32 + tl.arange(0, BK // 32)
        w = tl.load(
            weight + cols[:, None].to(tl.int64) * K + kp[None, :],
            col_mask[:, None],
        )
        w_scale = _expand_scales(
            tl.load(
                weight_scale + cols[:, None] * (K // 32) + kg[None, :],
                col_mask[:, None],
            )
        )
        a = tl.load(
            Act + rows[:, None].to(tl.int64) * K + kp[None, :],
            row_mask[:, None],
        )
        a_scale = _expand_scales(
            tl.load(
                ActScale + _scale_offsets(rows[:, None], kg[None, :], K // 32, TILE),
                row_mask[:, None],
            )
        )
        acc = tl.dot(
            _dequant_e4m3(w, w_scale), tl.trans(_dequant_e4m3(a, a_scale)), acc
        )
    acc = acc * tl.load(ExpertScale + expert)
    tl.store(
        Out + rows[None, :].to(tl.int64) * N + cols[:, None],
        acc.to(tl.bfloat16),
        row_mask[None, :] & col_mask[:, None],
    )


def _bmm_warmup_inputs(
    *,
    vllm_config: VllmConfig,
    num_local: int,
    topk: int,
    nvfp4: bool,
    shapes: tuple[tuple[int, int], tuple[int, int]],
) -> Iterator[dict[str, Any]]:
    """Both projections' GEMMs of the batches the experts run at their exact
    size (the expert plan varies with it)."""
    f32 = TritonWarmupTensor(torch.float32)
    act_dtype, scale_dtype, group = (
        (torch.uint8, torch.float8_e4m3fn, 16)
        if nvfp4
        else (torch.float8_e4m3fn, torch.uint8, 32)
    )
    for tokens in eager_token_counts(vllm_config):
        plan = expert_plan(tokens, topk, num_local, nvfp4, shapes)
        for n, k in shapes:
            inputs = dict(
                act=TritonWarmupTensor(act_dtype),
                act_scale=TritonWarmupTensor(scale_dtype),
                weight=TritonWarmupTensor(
                    act_dtype, shape=(num_local, n, k // 2 if nvfp4 else k)
                ),
                weight_scale=TritonWarmupTensor(
                    scale_dtype, shape=(num_local, n, k // group)
                ),
                ones=f32,
                tiles=TritonWarmupTensor(torch.int32),
                out=TritonWarmupTensor(torch.bfloat16),
                plan=plan,
            )
            if nvfp4:
                inputs["row_scale"] = f32
            yield inputs


@triton_kernel_dispatcher_with_warmup(
    kernel=_mxfp8_gemm, warmup_inputs=_bmm_warmup_inputs
)
def mxfp8_bmm(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    ones: torch.Tensor,
    tiles: torch.Tensor,
    out: torch.Tensor,
    plan: ExpertPlan,
) -> DispatchSpec:
    n, k = weight.shape[1:]
    assert k % 128 == 0
    if plan.tile <= 16:
        block_n, block_t, num_warps = 128, 16, 4
    elif plan.tile <= 64:
        block_n, block_t, num_warps = 128, 64, 4
    else:
        block_n, block_t, num_warps = 256, 128, 8
    grid = (triton.cdiv(n, block_n), plan.max_ctas * triton.cdiv(plan.tile, block_t))
    return grid, dict(
        Act=act,
        ActScale=act_scale,
        Weight=weight,
        WeightScale=weight_scale,
        ExpertScale=ones,
        Out=out,
        Tiles=tiles,
        MAX_CTAS=plan.max_ctas,
        N=n,
        K=k,
        TILE=plan.tile,
        BN=block_n,
        BT=block_t,
        BK=128,
        num_warps=num_warps,
        num_stages=3,
        launch_pdl=True,
    )


@triton_kernel_dispatcher_with_warmup(
    kernel=_expert_gemm, warmup_inputs=_bmm_warmup_inputs
)
def nvfp4_bmm(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    row_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    ones: torch.Tensor,
    tiles: torch.Tensor,
    out: torch.Tensor,
    plan: ExpertPlan,
) -> DispatchSpec:
    n, k = weight.shape[1], weight.shape[2] * 2
    block_m, block_n, num_warps = 32, 64, 4
    if plan.tile >= 128 and n == 2304 and k in (1152, 2304):
        # Mini's prefill tiles reuse each weight load across more routed rows.
        block_m = 128
        block_n = 128 if plan.tile >= 256 else 64
        num_warps = 8
    grid = (plan.max_ctas, triton.cdiv(plan.tile, block_m), triton.cdiv(n, block_n))
    return grid, dict(
        Act=act,
        ActScale=act_scale,
        RowScale=row_scale,
        Weight=weight,
        WeightScale=weight_scale,
        ExpertScale=ones,
        Out=out,
        Tiles=tiles,
        MAX_CTAS=plan.max_ctas,
        N=n,
        K=k,
        TILE=plan.tile,
        BM=block_m,
        BN=block_n,
        BK=512,
        num_warps=num_warps,
        num_stages=2,
    )


def bmm(
    act: torch.Tensor,
    act_scale: torch.Tensor,
    row_scale: torch.Tensor | None,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    ones: torch.Tensor,
    tiles: torch.Tensor,
    plan: ExpertPlan,
    projection: int,
) -> torch.Tensor:
    """Multiply quantized expert rows, returning bf16 `[plan.rows, N]`."""
    del projection
    out = torch.empty(
        (plan.rows, weight.shape[1]), dtype=torch.bfloat16, device=act.device
    )
    if weight.dtype == torch.float8_e4m3fn:
        mxfp8_bmm(act, act_scale, weight, weight_scale, ones, tiles, out, plan)
    else:
        assert weight.dtype == torch.uint8
        nvfp4_bmm(
            act, act_scale, row_scale, weight, weight_scale, ones, tiles, out, plan
        )
    return out
