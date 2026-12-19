# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2024, Tri Dao.
# Adapted from https://github.com/state-spaces/mamba/blob/60dadf2e0ee730ac337035d5533de10bc26e4847/mamba_ssm/ops/triton/layernorm_gated.py

import contextlib

import torch

from vllm.triton_utils import tl, triton

MAX_FUSED_SIZE_BYTES = 65536


@triton.jit
def _rms_norm_gated_fwd_1pass_kernel(
    X,
    Y,
    W,
    Z,
    stride_x_row: tl.int64,
    stride_z_row: tl.int64,
    eps,
    NGROUPS: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    EVEN_N: tl.constexpr,
    CAST_BEFORE_WEIGHT: tl.constexpr,
):
    # 1D grid (M * NGROUPS,) with group fastest-varying for contiguous row
    # locality and to support M > 65535 without hitting gridDim.y limits.
    pid = tl.program_id(0)
    row = pid.to(tl.int64) if NGROUPS == 1 else (pid // NGROUPS).to(tl.int64)
    offset = 0 if NGROUPS == 1 else (pid % NGROUPS) * N

    X += row * stride_x_row + offset
    Y += row * (NGROUPS * N) + offset
    Z += row * stride_z_row + offset
    W += offset

    cols = tl.arange(0, BLOCK_N)
    if EVEN_N:
        x = tl.load(X + cols).to(tl.float32)
        z = tl.load(Z + cols).to(tl.float32)
        w = tl.load(W + cols).to(tl.float32)
    else:
        mask = cols < N
        x = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
        z = tl.load(Z + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)

    x = x * (z * tl.sigmoid(z))
    if not EVEN_N:
        x = tl.where(mask, x, 0.0)
    # Inductor may pass eps as fp64; keep the normalization in fp32.
    mean_sq = tl.sum(x * x, axis=0) * (1.0 / N)
    variance = mean_sq + eps.to(tl.float32)
    # Preserve the legacy single-group rounding. A grouped TP shard can also
    # have one local group, but still needs the grouped native rsqrt path.
    if NGROUPS == 1 and not CAST_BEFORE_WEIGHT:
        rstd = 1 / tl.sqrt(variance)
    else:
        rstd = tl.rsqrt(variance)
    x_hat = x * rstd
    if CAST_BEFORE_WEIGHT:
        # Match Mixer2's native cast before multiplying by the weight.
        x_hat = x_hat.to(Y.dtype.element_ty).to(tl.float32)
    y = x_hat * w
    if EVEN_N:
        tl.store(Y + cols, y)
    else:
        tl.store(Y + cols, y, mask=mask)


@triton.heuristics({"HAS_BIAS": lambda args: args["B"] is not None})
@triton.heuristics({"HAS_Z": lambda args: args["Z"] is not None})
@triton.jit
def _layer_norm_fwd_1pass_kernel(
    X,  # pointer to the input
    Y,  # pointer to the output
    W,  # pointer to the weights
    B,  # pointer to the biases
    Z,  # pointer to the other branch
    Mean,  # pointer to the mean
    Rstd,  # pointer to the 1/std
    stride_x_row: tl.int64,
    stride_y_row: tl.int64,
    stride_z_row: tl.int64,
    M: tl.int64,  # number of rows in X
    N: tl.int64,  # number of columns in X
    eps,  # epsilon to avoid division by zero
    BLOCK_N: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_Z: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
):
    # Map the program id to the row of X and Y it should compute.
    row = tl.program_id(0)
    group = tl.program_id(1)
    X += row * stride_x_row + group * N
    Y += row * stride_y_row + group * N
    if HAS_Z:
        Z += row * stride_z_row + group * N
    if not IS_RMS_NORM:
        Mean += group * M
    Rstd += group * M
    W += group * N
    if HAS_BIAS:
        B += group * N
    # Compute mean and variance
    cols = tl.arange(0, BLOCK_N)
    x = tl.load(X + cols, mask=cols < N, other=0.0).to(tl.float32)
    if HAS_Z and not NORM_BEFORE_GATE:
        z = tl.load(Z + cols, mask=cols < N).to(tl.float32)
        x *= z * tl.sigmoid(z)
    if not IS_RMS_NORM:
        mean = tl.sum(x, axis=0) / N
        tl.store(Mean + row, mean)
        xbar = tl.where(cols < N, x - mean, 0.0)
        var = tl.sum(xbar * xbar, axis=0) / N
    else:
        xbar = tl.where(cols < N, x, 0.0)
        var = tl.sum(xbar * xbar, axis=0) / N
    rstd = 1 / tl.sqrt(var + eps)
    tl.store(Rstd + row, rstd)
    # Normalize and apply linear transformation
    mask = cols < N
    w = tl.load(W + cols, mask=mask).to(tl.float32)
    if HAS_BIAS:
        b = tl.load(B + cols, mask=mask).to(tl.float32)
    x_hat = (x - mean) * rstd if not IS_RMS_NORM else x * rstd
    y = x_hat * w + b if HAS_BIAS else x_hat * w
    if HAS_Z and NORM_BEFORE_GATE:
        z = tl.load(Z + cols, mask=mask).to(tl.float32)
        y *= z * tl.sigmoid(z)
    # Write output
    tl.store(Y + cols, y, mask=mask)


def _layer_norm_fwd(
    x,
    weight,
    bias,
    eps,
    z=None,
    out=None,
    group_size=None,
    norm_before_gate=True,
    is_rms_norm=False,
):
    M, N = x.shape
    if group_size is None:
        group_size = N
    assert N % group_size == 0
    ngroups = N // group_size
    assert x.stride(-1) == 1
    if z is not None:
        assert z.stride(-1) == 1
        assert z.shape == (M, N)
    assert weight.shape == (N,)
    assert weight.stride(-1) == 1
    if bias is not None:
        assert bias.stride(-1) == 1
        assert bias.shape == (N,)
    # allocate output
    if out is not None:
        assert out.shape == x.shape
    else:
        out = torch.empty_like(x)
    assert out.stride(-1) == 1
    mean = (
        torch.empty((ngroups * M,), dtype=torch.float32, device=x.device)
        if not is_rms_norm
        else None
    )
    rstd = torch.empty((ngroups * M,), dtype=torch.float32, device=x.device)
    # Less than 64KB per feature: enqueue fused kernel
    MAX_FUSED_SIZE = MAX_FUSED_SIZE_BYTES // x.element_size()
    BLOCK_N = min(MAX_FUSED_SIZE, triton.next_power_of_2(group_size))
    if group_size > BLOCK_N:
        raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")
    # heuristics for number of warps
    num_warps = min(max(BLOCK_N // 256, 1), 8)
    grid = (M, ngroups)
    with torch.accelerator.device_index(x.device.index):
        _layer_norm_fwd_1pass_kernel[grid](
            x,
            out,
            weight,
            bias,
            z,
            mean,
            rstd,
            x.stride(0),
            out.stride(0),
            z.stride(0) if z is not None else 0,
            M,
            group_size,
            eps,
            BLOCK_N=BLOCK_N,
            NORM_BEFORE_GATE=norm_before_gate,
            IS_RMS_NORM=is_rms_norm,
            num_warps=num_warps,
        )
    return out, mean, rstd


def rms_norm_gated(
    x,
    weight,
    bias,
    z=None,
    eps=1e-6,
    group_size=None,
    norm_before_gate=True,
    *,
    cast_before_weight=False,
):
    x_shape_og = x.shape
    is_2d = x.ndim == 2
    if not is_2d:
        x = x.reshape(-1, x.shape[-1])
    if x.stride(-1) != 1:
        x = x.contiguous()
    if z is not None:
        assert z.shape == x_shape_og
        if not is_2d:
            z = z.reshape(-1, z.shape[-1])
        if z.stride(-1) != 1:
            z = z.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()

    # Fast inference path (no bias, gate-before-norm, no rstd allocation).
    if bias is None and z is not None and not norm_before_gate:
        M, N = x.shape
        gs = N if group_size is None else group_size
        assert N % gs == 0 and weight.shape == (N,)
        # A preserved singleton row stride can change Triton's reduction layout.
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
        if M == 0:
            return out if is_2d else out.reshape(x_shape_og)
        block_n = 1 << (gs - 1).bit_length()
        if block_n > MAX_FUSED_SIZE_BYTES // x.element_size():
            raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")
        ngroups = N // gs
        ctx = (
            contextlib.nullcontext()
            if torch.compiler.is_compiling()
            else torch.accelerator.device_index(x.device.index)
        )
        with ctx:
            _rms_norm_gated_fwd_1pass_kernel[(M * ngroups,)](
                x,
                out,
                weight,
                z,
                x.stride(0),
                z.stride(0),
                eps,
                NGROUPS=ngroups,
                N=gs,
                BLOCK_N=block_n,
                EVEN_N=gs == block_n,
                CAST_BEFORE_WEIGHT=cast_before_weight,
                num_warps=min(max(block_n // 256, 1), 8),
            )
        return out if is_2d else out.reshape(x_shape_og)

    if bias is not None and not bias.is_contiguous():
        bias = bias.contiguous()
    y, _, _ = _layer_norm_fwd(
        x,
        weight,
        bias,
        eps,
        z=z,
        group_size=group_size,
        norm_before_gate=norm_before_gate,
        is_rms_norm=True,
    )
    return y if is_2d else y.reshape(x_shape_og)
