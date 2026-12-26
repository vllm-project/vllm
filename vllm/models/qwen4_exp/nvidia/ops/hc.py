# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVIDIA HyperConnection kernels for Qwen4Exp."""

from dataclasses import dataclass
from typing import TypeAlias

import torch

import vllm.envs as envs
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import num_compute_units


@dataclass(slots=True)
class GatedSharedMoEOutput:
    """A MoE output whose block output is `routed + sigmoid(shared_gate) * shared`."""

    routed: torch.Tensor  # [M, H]
    shared: torch.Tensor  # [M, H], ungated shared expert
    shared_gate: torch.Tensor  # [M, 1] gate logits


BlockOutput: TypeAlias = torch.Tensor | GatedSharedMoEOutput


@triton.jit
def _grouped_gemma_rmsnorm_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    stride_x,
    stride_y,
    DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    W_SHARED: tl.constexpr,
    EPS: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    GROUP_DIM: tl.constexpr = DIM // NUM_GROUPS
    BLOCK_SIZE: tl.constexpr = triton.next_power_of_2(GROUP_DIM)

    pid = tl.program_id(0)
    group_id = pid % NUM_GROUPS
    row = (pid // NUM_GROUPS).to(tl.int64)

    offs_g = tl.arange(0, BLOCK_SIZE)
    offsets = group_id * GROUP_DIM + offs_g
    mask = offs_g < GROUP_DIM
    # A [GROUP_DIM] affine is shared; a [DIM] affine follows the grouped
    # checkpoint layout.
    w_offs = offs_g if W_SHARED else offsets

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    x = tl.load(x_ptr + row * stride_x + offsets, mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + w_offs, mask, other=0.0)

    rrms = tl.rsqrt(tl.sum(x * x) / GROUP_DIM + EPS)
    # Gemma's (1 + w) affine is written this way to lower to an FMA.
    y = x * rrms
    y += y * w.to(tl.float32)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(y_ptr + row * stride_y + offsets, y, mask)


def grouped_gemma_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float, num_groups: int
) -> torch.Tensor:
    N, DIM = x.shape
    assert x.stride(1) == 1, "grouped Gemma RMSNorm requires unit inner stride"
    assert weight.is_contiguous(), "grouped Gemma RMSNorm weight must be contiguous"
    assert DIM % num_groups == 0
    group_dim = DIM // num_groups
    assert weight.numel() in (group_dim, DIM)

    y = x.new_empty(x.shape)
    _grouped_gemma_rmsnorm_kernel[(N * num_groups,)](
        x,
        weight,
        y,
        x.stride(0),
        y.stride(0),
        DIM,
        num_groups,
        W_SHARED=weight.numel() == group_dim,
        EPS=eps,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )
    return y


@triton.jit
def _hc_silu_kernel(
    x_ptr,
    y_ptr,
    stride_x,
    stride_y,
    DIM: tl.constexpr,
    HC: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    BLOCK_SIZE: tl.constexpr = triton.next_power_of_2(DIM)

    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < DIM

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    x = tl.load(x_ptr + row * stride_x + offs, mask).to(tl.float32) / HC
    y = x * tl.sigmoid(x)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(y_ptr + row * stride_y + offs, y, mask)


def hc_silu(x: torch.Tensor, hc_count: int) -> torch.Tensor:
    num_tokens, DIM = x.shape
    assert x.stride(1) == 1

    output = x.new_empty(x.shape)
    _hc_silu_kernel[(num_tokens,)](
        x,
        output,
        x.stride(0),
        output.stride(0),
        DIM=DIM,
        HC=hc_count,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )
    return output


@triton.jit
def _hc_gate_mix_kernel(
    x_ptr,
    g_ptr,
    y_ptr,
    stride_x,
    stride_g,
    stride_y,
    DIM: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    HC_DIM: tl.constexpr = DIM // HC

    row = tl.program_id(0).to(tl.int64)
    tile_id = tl.program_id(1)
    offs_inner = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs_inner < HC_DIM

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    # The constexpr loop is unrolled and keeps one stream live at a time.
    # Materializing [HC, BLOCK_SIZE] more than doubles latency at large M.
    acc = tl.zeros([BLOCK_SIZE], dtype=tl.float32)
    for stream in tl.static_range(HC):
        offsets = stream * HC_DIM + offs_inner
        g = tl.load(g_ptr + row * stride_g + offsets, mask, other=0.0)
        x = tl.load(x_ptr + row * stride_x + offsets, mask, other=0.0)
        acc += tl.sigmoid(g.to(tl.float32)) * x.to(tl.float32)
    acc /= HC

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(y_ptr + row * stride_y + offs_inner, acc, mask)


def hc_gate_mix(x: torch.Tensor, gate: torch.Tensor, hc_count: int) -> torch.Tensor:
    N, DIM = gate.shape
    assert x.shape == gate.shape
    assert DIM % hc_count == 0
    assert x.stride(1) == 1
    assert gate.stride(1) == 1

    HC_DIM = DIM // hc_count
    out = x.new_empty(N, HC_DIM)
    BLOCK_SIZE = 512
    _hc_gate_mix_kernel[(N, triton.cdiv(HC_DIM, BLOCK_SIZE))](
        x,
        gate,
        out,
        x.stride(0),
        gate.stride(0),
        out.stride(0),
        DIM,
        hc_count,
        BLOCK_SIZE,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )
    return out


# (hidden_size, rank) the SM100 tcgen05 HC kernels are instantiated for (HC=4)
# -> first M for hc_down_silu_sm100. Benchmarked on the full PDL chain (not
# isolated kernels), so the crossover includes the early-trigger overlap.
SM100_DOWN_MIN_M: dict[tuple[int, int], int] = {
    (2560, 320): 9,
    (2048, 256): 20,
}


def hc_down_silu_sm100_supported(
    w_down: torch.Tensor, rank: int, hc_count: int
) -> bool:
    return (
        hasattr(torch.ops._C, "qwen4_exp_hc_down_silu")
        and current_platform.is_device_capability_family(100)
        and hc_count == 4
        and w_down.dtype == torch.bfloat16
        and w_down.ndim == 2
        and (w_down.shape[1] // 4, rank) in SM100_DOWN_MIN_M
        and w_down.shape[1] % 4 == 0
        and w_down.shape[0] >= rank + 4
    )


def hc_down_silu_sm100(
    xn: torch.Tensor, w_down: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused down+inject GEMM + SiLU on SM100 (tcgen05).

    SiLU reads the fp32 accumulator: results differ from the unfused path
    at bf16 noise level. `w_down` must be a static weight: it is loaded
    before the PDL wait, so no in-flight earlier kernel may write it.
    """
    M = xn.shape[0]
    rank = 320 if xn.shape[1] == 4 * 2560 else 256
    lowrank = xn.new_empty(M, rank)
    inj_out = xn.new_empty(M, 4)
    torch.ops._C.qwen4_exp_hc_down_silu(lowrank, inj_out, xn, w_down)
    return lowrank, inj_out


def _hc_down_config(num_tokens: int, n: int, k: int, num_sms: int) -> tuple[int, ...]:
    """(SPLIT_K, BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages).

    Tiles by M bucket (RTX 3080 sweep); SPLIT_K is the smallest power of two
    that gives at least 2 programs per SM, so the weight read uses every SM.
    """
    block_m = min(triton.next_power_of_2(num_tokens), 32)
    block_n, block_k, warps = (16, 128, 2) if num_tokens <= 8 else (32, 64, 4)
    tiles = triton.cdiv(n, block_n) * triton.cdiv(num_tokens, block_m)
    split_k = 1
    while (
        tiles * split_k < 2 * num_sms
        and split_k < 32
        and k % (2 * split_k * block_k) == 0
    ):
        split_k *= 2
    return split_k, block_m, block_n, block_k, warps, 3


@triton.jit(do_not_specialize=["num_tokens"])
def _hc_down_partial_kernel(
    x_ptr,
    w_ptr,
    ws_ptr,
    num_tokens,
    stride_x,
    K: tl.constexpr,
    K_SPLIT: tl.constexpr,
    N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
) -> None:
    offs_m = tl.program_id(2) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    pid_k = tl.program_id(1)
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)
    for k in range(pid_k * K_SPLIT, (pid_k + 1) * K_SPLIT, BLOCK_K):
        a = tl.load(
            x_ptr + offs_m[:, None] * stride_x + (k + offs_k)[None, :],
            mask=offs_m[:, None] < num_tokens,
            other=0.0,
        )
        b = tl.load(
            w_ptr + offs_n[:, None] * K + (k + offs_k)[None, :],
            mask=offs_n[:, None] < N,
            other=0.0,
        )
        acc = tl.dot(a, tl.trans(b), acc)
    ws = ws_ptr + (pid_k * num_tokens + offs_m[:, None]) * N + offs_n[None, :]
    tl.store(ws, acc, mask=(offs_m[:, None] < num_tokens) & (offs_n[None, :] < N))


@triton.jit(do_not_specialize=["num_tokens"])
def _hc_down_silu_epilogue_kernel(
    ws_ptr,
    lowrank_ptr,
    inj_ptr,
    num_tokens,
    N: tl.constexpr,
    RANK: tl.constexpr,
    HC: tl.constexpr,
    SPLIT_K: tl.constexpr,
) -> None:
    row = tl.program_id(0)
    offs = tl.arange(0, triton.next_power_of_2(N))
    acc = tl.zeros(offs.shape, tl.float32)
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(ws_ptr + (s * num_tokens + row) * N + offs, offs < N, 0.0)
    v = acc.to(lowrank_ptr.dtype.element_ty)
    x = v.to(tl.float32) / HC
    tl.store(lowrank_ptr + row * RANK + offs, x * tl.sigmoid(x), offs < RANK)
    tl.store(inj_ptr + row * HC + offs - RANK, v, (offs >= RANK) & (offs < N))


def hc_down_silu_triton(
    xn: torch.Tensor, w_down: torch.Tensor, rank: int, hc_count: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split-K down+inject GEMM + SiLU for small M (the caller caps M per K).

    Same outputs as the Linear module + hc_silu (SiLU of the bf16-rounded
    accumulator) up to fp32 summation order. Pad rows of `w_down` are skipped.
    """
    num_tokens, K = xn.shape
    n = rank + hc_count
    split_k, block_m, block_n, block_k, warps, stages = _hc_down_config(
        num_tokens, n, K, num_compute_units(xn.device.index)
    )
    ws = xn.new_empty(split_k, num_tokens, n, dtype=torch.float32)
    lowrank = xn.new_empty(num_tokens, rank)
    injection = xn.new_empty(num_tokens, hc_count)
    grid = (triton.cdiv(n, block_n), split_k, triton.cdiv(num_tokens, block_m))
    _hc_down_partial_kernel[grid](
        xn,
        w_down,
        ws,
        num_tokens,
        xn.stride(0),
        K=K,
        K_SPLIT=K // split_k,
        N=n,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        num_warps=warps,
        num_stages=stages,
    )
    _hc_down_silu_epilogue_kernel[(num_tokens,)](
        ws,
        lowrank,
        injection,
        num_tokens,
        N=n,
        RANK=rank,
        HC=hc_count,
        SPLIT_K=split_k,
    )
    return lowrank, injection


@triton.jit(do_not_specialize=["num_tokens"])
def _hc_up_gate_mix_triton_kernel(
    lowrank,
    weight,
    weight_scale,
    xn,
    output,
    num_tokens,
    stride_lowrank_m: tl.constexpr,
    stride_lowrank_k: tl.constexpr,
    stride_weight_n: tl.constexpr,
    stride_weight_k: tl.constexpr,
    stride_xn_m: tl.constexpr,
    stride_xn_n: tl.constexpr,
    HIDDEN: tl.constexpr,
    RANK: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_SCALE: tl.constexpr,
):
    # Each output tile needs matching features from all four HC streams.
    GROUP_M: tl.constexpr = 8
    tile = tl.program_id(0)
    num_m = tl.cdiv(num_tokens, BLOCK_M)
    num_h: tl.constexpr = HIDDEN // (BLOCK_N // HC)
    first_m = tile // (GROUP_M * num_h) * GROUP_M
    group_m = tl.minimum(num_m - first_m, GROUP_M)
    in_group = tile % (GROUP_M * num_h)
    tile_m = first_m + in_group % group_m
    tile_h = in_group // group_m

    rows = (tile_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    features = tile_h * (BLOCK_N // HC) + cols % (BLOCK_N // HC)
    gate_cols = cols // (BLOCK_N // HC) * HIDDEN + features
    k = tl.arange(0, BLOCK_K)
    acc = tl.full((BLOCK_M, BLOCK_N), 0, tl.float32)
    for block in range(RANK // BLOCK_K):
        offset = block * BLOCK_K + k
        a = tl.load(
            lowrank
            + rows[:, None] * stride_lowrank_m
            + offset[None, :] * stride_lowrank_k,
            rows[:, None] < num_tokens,
            other=0,
        )
        w = tl.load(
            weight
            + gate_cols[:, None] * stride_weight_n
            + offset[None, :] * stride_weight_k,
        )
        if HAS_SCALE:
            # FP8 weight-only: upcast in registers, scale rows after the GEMM.
            w = w.to(a.dtype)
        acc = tl.dot(a, tl.trans(w), acc)
    if HAS_SCALE:
        acc *= tl.load(weight_scale + gate_cols)[None, :]

    # Match F.linear's rounded output and the original stream accumulation order.
    gate = tl.sigmoid(acc.to(output.dtype.element_ty).to(tl.float32))
    x = tl.load(
        xn + rows[:, None] * stride_xn_m + gate_cols[None, :] * stride_xn_n,
        rows[:, None] < num_tokens,
        other=0,
    ).to(tl.float32)
    gate = tl.permute(tl.reshape(gate, (BLOCK_M, HC, BLOCK_N // HC)), (0, 2, 1))
    x = tl.permute(tl.reshape(x, (BLOCK_M, HC, BLOCK_N // HC)), (0, 2, 1))
    g_even, g_odd = tl.split(tl.reshape(gate, (BLOCK_M, BLOCK_N // HC, 2, 2)))
    x_even, x_odd = tl.split(tl.reshape(x, (BLOCK_M, BLOCK_N // HC, 2, 2)))
    g0, g2 = tl.split(g_even)
    g1, g3 = tl.split(g_odd)
    x0, x2 = tl.split(x_even)
    x1, x3 = tl.split(x_odd)
    mixed = tl.fma(g3, x3, tl.fma(g2, x2, tl.fma(g1, x1, g0 * x0))) / HC
    out_cols = tile_h * (BLOCK_N // HC) + tl.arange(0, BLOCK_N // HC)
    tl.store(
        output + rows[:, None] * HIDDEN + out_cols[None, :],
        mixed,
        rows[:, None] < num_tokens,
    )


def hc_up_gate_mix_small_m_supported(w_up: torch.Tensor, hc_count: int) -> bool:
    """`hc_up_gate_mix_small_m`: warp MMAs over 32-wide K tiles, 16 hidden
    columns per CTA. Kept here so the check does not import CuTe DSL."""
    width, rank = w_up.shape
    return (
        current_platform.has_device_capability(80)
        and hc_count == 4
        and w_up.dtype in (torch.bfloat16, torch.float16)
        and rank % 32 == 0
        and width % 64 == 0
    )


def hc_up_gate_mix_tcgen05_supported(w_up: torch.Tensor, hc_count: int) -> bool:
    return (
        current_platform.is_device_capability_family(100)
        and hasattr(torch.ops._C, "qwen4_exp_hc_up_gate_mix")
        and hc_count == 4
        and w_up.dtype == torch.bfloat16
        and w_up.ndim == 2
        and w_up.shape[0] % 4 == 0
        and (w_up.shape[0] // 4, w_up.shape[1]) in SM100_DOWN_MIN_M
    )


def hc_up_gate_mix_tcgen05(
    lowrank: torch.Tensor, xn: torch.Tensor, w_up: torch.Tensor
) -> torch.Tensor:
    """tcgen05 up projection + gate mix for four streams, (H, R) in
    SM100_DOWN_MIN_M.

    The gate stays in FP32. `w_up` must be a static weight: it is loaded
    before the PDL wait.
    """
    out = xn.new_empty(xn.shape[0], xn.shape[1] // 4)
    torch.ops._C.qwen4_exp_hc_up_gate_mix(out, lowrank, xn, w_up)
    return out


def hc_up_gate_mix_triton_supported(w_up: torch.Tensor, hc_count: int) -> bool:
    """32-wide K tiles and 32 hidden columns per stream per tile."""
    width, rank = w_up.shape
    return (
        hc_count == 4
        and w_up.dtype in (torch.bfloat16, torch.float16)
        and rank % 32 == 0
        and width % 128 == 0
    )


def hc_up_gate_mix_triton(
    lowrank: torch.Tensor, xn: torch.Tensor, w_up: torch.Tensor
) -> torch.Tensor:
    """Triton up projection + gate mix for four streams.

    Rounds the gate to the input dtype before the sigmoid, as F.linear does.
    """
    return _launch_up_gate_mix(lowrank, xn, w_up, None, 64, 128, 32, 4, 4)


def _launch_up_gate_mix(
    lowrank: torch.Tensor,
    xn: torch.Tensor,
    w_up: torch.Tensor,
    w_scale: torch.Tensor | None,
    block_m: int,
    block_n: int,
    block_k: int,
    num_warps: int,
    num_stages: int,
) -> torch.Tensor:
    hidden = xn.shape[1] // 4
    rank = lowrank.shape[1]
    out = xn.new_empty(xn.shape[0], hidden)
    grid = (triton.cdiv(xn.shape[0], block_m) * (xn.shape[1] // block_n),)
    _hc_up_gate_mix_triton_kernel[grid](
        lowrank,
        w_up,
        w_scale,
        xn,
        out,
        xn.shape[0],
        *lowrank.stride(),
        *w_up.stride(),
        *xn.stride(),
        hidden,
        rank,
        4,
        block_m,
        block_n,
        block_k,
        HAS_SCALE=w_scale is not None,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


# ---------------------------------------------------------------------------
# FP8 weight-only HC projections (checkpoints with channel-wise FP8 HC weights)
# ---------------------------------------------------------------------------
# Decode reads every HC weight once per token while M stays tiny, so these
# GEMMs are bandwidth-bound: E4M3 weights with one FP32 scale per output row
# halve the bytes. Activations stay BF16; weights are upcast in registers.


def hc_fp8_weights_supported(
    w_up: torch.Tensor, w_down: torch.Tensor, rank: int, hc_count: int
) -> bool:
    """Shapes and platforms the FP8 HC kernels handle.

    Limited to SM121 (GB10, DGX Spark), the bandwidth-bound GPU where they were
    measured faster than the BF16 HC kernels. On H100 they were slower, so
    elsewhere FP8 HC weights are dequantized to BF16 at load.
    """
    width, up_rank = w_up.shape
    return (
        current_platform.is_cuda()
        and current_platform.is_device_capability((12, 1))
        and hc_count == 4
        and up_rank == rank
        and rank % 64 == 0
        and width % 128 == 0
        and w_down.shape[1] == width
        and w_down.shape[0] >= rank + hc_count
    )


def hc_fp8_warmup_token_counts() -> tuple[int, ...]:
    """One token count per FP8 HC launch config (up and down buckets)."""
    bounds = sorted(
        {m for m, _ in _HC_DOWN_FP8_CONFIGS} | {m for m, _ in _HC_UP_FP8_CONFIGS[:-1]}
    )
    return tuple(bounds) + (bounds[-1] + 1,)


def hc_up_gate_mix_fp8(
    lowrank: torch.Tensor,
    xn: torch.Tensor,
    w_up: torch.Tensor,
    w_scale: torch.Tensor,
) -> torch.Tensor:
    """`hc_up_gate_mix_triton` with an FP8 weight and per-row FP32 scales."""
    cfg = next(cfg for max_m, cfg in _HC_UP_FP8_CONFIGS if xn.shape[0] <= max_m)
    return _launch_up_gate_mix(lowrank, xn, w_up, w_scale, *cfg)


# max M -> (BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages), tuned on GB10
# (SM121) for Qwen4-35B-A3B (N=8192, K=256).
_HC_UP_FP8_CONFIGS: tuple[tuple[int, tuple[int, int, int, int, int]], ...] = (
    (16, (16, 64, 64, 4, 4)),
    (32, (32, 64, 64, 4, 4)),
    (64, (32, 64, 64, 4, 2)),
    (256, (64, 128, 64, 4, 3)),
    (1 << 62, (64, 128, 32, 4, 4)),
)


@triton.jit(do_not_specialize=["num_tokens"])
def _hc_down_fp8_splitk_kernel(
    x,
    weight,
    partial,
    num_tokens,
    stride_x_m: tl.constexpr,
    stride_w_n: tl.constexpr,
    N: tl.constexpr,
    K_PER_SPLIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """One (M tile, N tile, K split) partial of x @ w.T into FP32 `partial`."""
    tile_m = tl.program_id(0)
    tile_n = tl.program_id(1)
    split = tl.program_id(2)
    rows = (tile_m * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    cols = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
    k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(split * K_PER_SPLIT, (split + 1) * K_PER_SPLIT, BLOCK_K):
        a = tl.load(
            x + rows[:, None] * stride_x_m + (k0 + k)[None, :],
            rows[:, None] < num_tokens,
            other=0.0,
        )
        w = tl.load(
            weight + cols[:, None] * stride_w_n + (k0 + k)[None, :],
            cols[:, None] < N,
            other=0.0,
        )
        acc = tl.dot(a, tl.trans(w.to(a.dtype)), acc)
    tl.store(
        partial + (split * num_tokens + rows[:, None]) * N + cols[None, :],
        acc,
        (rows[:, None] < num_tokens) & (cols[None, :] < N),
    )


@triton.jit(do_not_specialize=["num_tokens"])
def _hc_down_fp8_epilogue_kernel(
    partial,
    weight_scale,
    lowrank,
    injection,
    num_tokens,
    N: tl.constexpr,
    RANK: tl.constexpr,
    HC: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Reduce split-K partials, scale, then `silu(bf16(acc) / HC)` for the
    low-rank columns and `bf16(acc)` for the injection logits."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for split in tl.static_range(SPLIT_K):
        acc += tl.load(partial + (split * num_tokens + row) * N + cols, mask, other=0.0)
    acc *= tl.load(weight_scale + cols, mask, other=0.0)
    out = acc.to(lowrank.dtype.element_ty)
    v = out.to(tl.float32) / HC
    tl.store(lowrank + row * RANK + cols, v * tl.sigmoid(v), cols < RANK)
    tl.store(
        injection + row * HC + (cols - RANK),
        out,
        (cols >= RANK) & (cols < RANK + HC),
    )


# max M -> (BLOCK_M, BLOCK_N, BLOCK_K, SPLIT_K, num_warps, num_stages), tuned on
# GB10 (SM121) for Qwen4-35B-A3B (K=8192, N=260). Larger M dequantizes instead.
_HC_DOWN_FP8_CONFIGS: tuple[tuple[int, tuple[int, int, int, int, int, int]], ...] = (
    (16, (16, 32, 128, 8, 4, 4)),
    (64, (64, 32, 64, 16, 4, 4)),
    (512, (64, 128, 64, 8, 4, 3)),
    (1024, (64, 128, 64, 2, 4, 3)),
)
_HC_DOWN_FP8_MAX_M = _HC_DOWN_FP8_CONFIGS[-1][0]


def hc_down_silu_fp8(
    xn: torch.Tensor,
    w_down: torch.Tensor,
    w_scale: torch.Tensor,
    rank: int,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Merged down+inject GEMM with an FP8 weight, then the HC SiLU epilogue.

    Only the first `rank + hc_count` weight rows are read; padding rows are
    skipped. Split-K keeps enough CTAs busy for the narrow (~260-row) output;
    above `_HC_DOWN_FP8_MAX_M` tokens the weight is dequantized for cuBLAS.
    """
    assert xn.stride(1) == 1 and w_down.stride(1) == 1
    num_tokens, k = xn.shape
    n = rank + hc_count
    if num_tokens > _HC_DOWN_FP8_MAX_M:
        # Compute-bound prefill: one dequantized BF16 GEMM beats split-K.
        w = (w_down[:n].float() * w_scale[:n, None]).to(xn.dtype)
        down = torch.nn.functional.linear(xn, w)
        return hc_silu(down[:, :rank], hc_count), down[:, rank:]
    block_m, block_n, block_k, split_k, num_warps, num_stages = next(
        cfg for max_m, cfg in _HC_DOWN_FP8_CONFIGS if num_tokens <= max_m
    )
    while split_k > 1 and k % (split_k * block_k):
        split_k //= 2
    partial = torch.empty(split_k, num_tokens, n, dtype=torch.float32, device=xn.device)
    lowrank = xn.new_empty(num_tokens, rank)
    injection = xn.new_empty(num_tokens, hc_count)
    grid = (triton.cdiv(num_tokens, block_m), triton.cdiv(n, block_n), split_k)
    _hc_down_fp8_splitk_kernel[grid](
        xn,
        w_down,
        partial,
        num_tokens,
        xn.stride(0),
        w_down.stride(0),
        n,
        k // split_k,
        block_m,
        block_n,
        block_k,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    _hc_down_fp8_epilogue_kernel[(num_tokens,)](
        partial,
        w_scale,
        lowrank,
        injection,
        num_tokens,
        n,
        rank,
        hc_count,
        split_k,
        triton.next_power_of_2(n),
    )
    return lowrank, injection


@triton.jit
def _hc_combine_kernel(
    block_ptr,
    res_ptr,
    inj_ptr,
    shared_ptr,
    gate_ptr,
    out_ptr,
    stride_block,
    stride_res,
    stride_inj,
    stride_shared,
    stride_out,
    HC_DIM: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    HC_PAD: tl.constexpr = triton.next_power_of_2(HC)

    row = tl.program_id(0).to(tl.int64)
    tile_id = tl.program_id(1)

    offs_inner = tile_id * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask_inner = offs_inner < HC_DIM
    offs_hc = tl.arange(0, HC_PAD)
    mask_hc = offs_hc < HC
    offs = offs_hc[:, None] * HC_DIM + offs_inner[None, :]
    mask = mask_hc[:, None] & mask_inner[None, :]

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    if inj_ptr is not None:
        inj = tl.load(inj_ptr + row * stride_inj + offs_hc, mask_hc, other=0.0)
    block = tl.load(block_ptr + row * stride_block + offs_inner, mask_inner, other=0.0)
    res = tl.load(res_ptr + row * stride_res + offs, mask, other=0.0)
    if shared_ptr is not None:
        shared = tl.load(
            shared_ptr + row * stride_shared + offs_inner, mask_inner, other=0.0
        )
        gate = tl.sigmoid(tl.load(gate_ptr + row).to(tl.float32))
        # FP32, without the BF16 roundings of the unfused tail.
        block = block.to(tl.float32) + gate * shared.to(tl.float32)

    # Keeping HC as a broadcast dimension is faster here than four separate
    # residual load/store sequences.
    if inj_ptr is not None:
        inj = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)
        block = block.to(tl.float32)[None, :] * inj[:, None]
    out = res.to(tl.float32) + block.to(tl.float32)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(out_ptr + row * stride_out + offs, out, mask=mask)


def _split_block_output(
    block_output: BlockOutput,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, int]:
    if not isinstance(block_output, GatedSharedMoEOutput):
        return block_output, None, None, 0
    routed, shared, gate = (
        block_output.routed,
        block_output.shared,
        block_output.shared_gate,
    )
    assert shared.shape == routed.shape and shared.stride(1) == 1
    assert shared.dtype == routed.dtype
    assert gate.shape == (routed.shape[0], 1) and gate.is_contiguous()
    return routed, shared, gate, shared.stride(0)


def hc_combine(
    residual: torch.Tensor,
    block_output: BlockOutput,
    injection_logits: torch.Tensor | None,
    hc_count: int,
) -> torch.Tensor:
    block_output, shared, shared_gate, stride_shared = _split_block_output(block_output)
    N, DIM = residual.shape
    assert DIM % hc_count == 0
    hc_dim = DIM // hc_count
    assert block_output.shape == (N, hc_dim)
    assert residual.stride(1) == 1
    assert block_output.stride(1) == 1
    if injection_logits is not None:
        assert injection_logits.shape == (N, hc_count)
        assert injection_logits.stride(1) == 1

    stride_injection = injection_logits.stride(0) if injection_logits is not None else 0

    out = residual.new_empty(residual.shape)
    BLOCK_SIZE = 512
    _hc_combine_kernel[(N, triton.cdiv(hc_dim, BLOCK_SIZE))](
        block_output,
        residual,
        injection_logits,
        shared,
        shared_gate,
        out,
        block_output.stride(0),
        residual.stride(0),
        stride_injection,
        stride_shared,
        out.stride(0),
        hc_dim,
        hc_count,
        BLOCK_SIZE,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )
    return out


@triton.jit
def _hc_combine_norm_kernel(
    block_ptr,
    res_ptr,
    inj_ptr,
    shared_ptr,
    gate_ptr,
    w_ptr,
    out_ptr,
    y_ptr,
    stride_block,
    stride_res,
    stride_inj,
    stride_shared,
    stride_out,
    stride_y,
    HC_DIM: tl.constexpr,
    HC: tl.constexpr,
    W_SHARED: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    launch_pdl: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    row = (pid // HC).to(tl.int64)
    stream = pid % HC
    offs_inner = tl.arange(0, BLOCK_SIZE)
    mask_inner = offs_inner < HC_DIM
    offs = stream * HC_DIM + offs_inner
    # Shared norm weights repeat across streams; per-branch weights use the
    # same flattened HC layout as the residual.
    w_offs = offs_inner if W_SHARED else offs

    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        # Early at every M on purpose: neutral at large M, faster at small M.
        tl.extra.cuda.gdc_launch_dependents()

    # Start the uncached residual load first, then issue the other combine
    # loads before consuming any of them.
    res = tl.load(res_ptr + row * stride_res + offs, mask_inner, other=0.0)
    if inj_ptr is not None:
        inj = tl.load(inj_ptr + row * stride_inj + stream)
    block = tl.load(
        block_ptr + row * stride_block + offs_inner,
        mask_inner,
        other=0.0,
    )
    if shared_ptr is not None:
        shared = tl.load(
            shared_ptr + row * stride_shared + offs_inner, mask_inner, other=0.0
        )
        gate = tl.sigmoid(tl.load(gate_ptr + row).to(tl.float32))
        # FP32, without the BF16 roundings of the unfused tail.
        block = block.to(tl.float32) + gate * shared.to(tl.float32)
    if inj_ptr is not None:
        block = block.to(tl.float32) * (2.0 * tl.sigmoid(inj.to(tl.float32) / HC))
    # Round the materialized combine result before normalization. This matches
    # the unfused combine -> RMSNorm boundary.
    out = (res.to(tl.float32) + block.to(tl.float32)).to(out_ptr.dtype.element_ty)
    if inj_ptr is None:
        w = tl.load(w_ptr + w_offs, mask_inner, other=0.0)
    tl.store(out_ptr + row * stride_out + offs, out, mask=mask_inner)

    out = out.to(tl.float32)
    rrms = tl.rsqrt(tl.sum(out * out) / HC_DIM + EPS)

    if inj_ptr is not None:
        # Loading the weight earlier helps decode but keeps the tile live across
        # the reduction and regresses larger batches, so defer it to the norm.
        w = tl.load(w_ptr + w_offs, mask_inner, other=0.0)
    y = out * rrms
    y += y * w.to(tl.float32)
    tl.store(y_ptr + row * stride_y + offs, y, mask_inner)


def hc_combine_norm(
    residual: torch.Tensor,
    block_output: BlockOutput,
    injection_logits: torch.Tensor | None,
    norm_weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    block_output, shared, shared_gate, stride_shared = _split_block_output(block_output)
    N, DIM = residual.shape
    assert DIM % hc_count == 0
    hc_dim = DIM // hc_count
    assert block_output.shape == (N, hc_dim)
    assert residual.stride(1) == 1
    assert block_output.stride(1) == 1
    if injection_logits is not None:
        assert injection_logits.shape == (N, hc_count)
        assert injection_logits.stride(1) == 1
    assert norm_weight.is_contiguous()
    assert norm_weight.numel() in (hc_dim, DIM)

    stride_injection = injection_logits.stride(0) if injection_logits is not None else 0

    out = residual.new_empty(residual.shape)
    y = residual.new_empty(residual.shape)
    BLOCK_SIZE = triton.next_power_of_2(hc_dim)
    # Tuned on GB200 for H=2048/2560. Batch invariance pins num_warps because
    # it changes the RMS reduction order.
    num_warps = 4
    if N <= 128 and not envs.VLLM_BATCH_INVARIANT:
        num_warps = min(max(BLOCK_SIZE // 256, 4), 16 if N <= 64 else 8)
    _hc_combine_norm_kernel[(N * hc_count,)](
        block_output,
        residual,
        injection_logits,
        shared,
        shared_gate,
        norm_weight,
        out,
        y,
        block_output.stride(0),
        residual.stride(0),
        stride_injection,
        stride_shared,
        out.stride(0),
        y.stride(0),
        hc_dim,
        hc_count,
        W_SHARED=norm_weight.numel() == hc_dim,
        EPS=eps,
        BLOCK_SIZE=BLOCK_SIZE,
        launch_pdl=current_platform.is_arch_support_pdl(),
        num_warps=num_warps,
    )
    return out, y


__all__ = [
    "grouped_gemma_rmsnorm",
    "hc_combine",
    "hc_combine_norm",
    "hc_down_silu_sm100",
    "hc_down_silu_sm100_supported",
    "hc_gate_mix",
    "hc_silu",
]
