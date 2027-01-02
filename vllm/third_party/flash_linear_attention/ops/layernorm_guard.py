# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Tri Dao
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2024, Tri Dao.

# ruff: noqa: E501
# Based on the Triton LayerNorm tutorial: https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html
# For the backward pass, we keep weight_grad and bias_grad in registers and accumulate.
# This backward pass is faster for dimensions up to 8k, but after that it's much slower due to register spilling.
# The models we train have hidden dim up to 8k anyway (e.g. Llama 70B), so this is fine.

import contextlib
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from vllm import envs
from vllm.model_executor.warmup.jit_warmup import VllmJitKernel
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    TritonPointerInputVariant,
    TritonWarmupTensor,
    triton_scalar_specialization_rep,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv, next_power_of_2
from vllm.utils.platform_utils import num_compute_units

from .utils import input_guard


def rms_norm_ref(
    x,
    weight,
    bias,
    z=None,
    eps=1e-6,
    group_size=None,
    norm_before_gate=True,
    upcast=True,
):
    dtype = x.dtype
    weight = weight.float()
    bias = bias.float() if bias is not None else None
    if upcast:
        x = x.float()
        z = z.float() if z is not None else z
    if z is not None and not norm_before_gate:
        x = x * F.silu(z)
    if group_size is None:
        rstd = 1 / torch.sqrt((x.square()).mean(dim=-1, keepdim=True) + eps)
        out = (x * rstd * weight) + bias if bias is not None else (x * rstd * weight)
    else:
        x_group = rearrange(x, "... (g d) -> ... g d", d=group_size)
        rstd = 1 / torch.sqrt((x_group.square()).mean(dim=-1, keepdim=True) + eps)
        out = rearrange(x_group * rstd, "... g d -> ... (g d)") * weight
        if bias is not None:
            out = out + bias
    if z is not None and norm_before_gate:
        out *= F.silu(z)
    return out.to(dtype)


@triton.heuristics(
    {
        "HAS_BIAS": lambda args: args["B"] is not None,
        "HAS_Z": lambda args: args["Z"] is not None,
    }
)
@triton.jit
def layer_norm_fwd_kernel(
    X,  # pointer to the input
    Y,  # pointer to the output
    W,  # pointer to the weights
    B,  # pointer to the biases
    Z,  # pointer to the other branch
    Mean,  # pointer to the mean
    Rstd,  # pointer to the 1/std
    stride_x_row,  # how much to increase the pointer when moving by 1 row
    stride_y_row,
    stride_z_row,
    stride_w_group,  # 0 when all groups share one weight (and bias)
    M,  # number of rows in X
    N: tl.constexpr,  # number of columns in X
    eps,  # epsilon to avoid division by zero
    BLOCK_N: tl.constexpr,
    ROWS_PER_BLOCK: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    HAS_Z: tl.constexpr,
    NORM_BEFORE_GATE: tl.constexpr,
    IS_RMS_NORM: tl.constexpr,
    ACTIVATION: tl.constexpr,
    LAUNCH_PDL: tl.constexpr = False,
):
    # Map the program id to the starting row of X and Y it should compute.
    row_start = tl.program_id(0).to(tl.int64) * ROWS_PER_BLOCK
    group = tl.program_id(1)

    # Create 2D tile: [ROWS_PER_BLOCK, BLOCK_N]
    rows = row_start + tl.arange(0, ROWS_PER_BLOCK)
    cols = tl.arange(0, BLOCK_N)

    # Compute offsets for 2D tile
    row_offsets = rows[:, None] * stride_x_row
    col_offsets = cols[None, :] + group * N

    # Base pointers
    X_base = X + row_offsets + col_offsets
    Y_base = Y + rows[:, None] * stride_y_row + col_offsets

    # Create mask for valid rows and columns
    row_mask = rows[:, None] < M
    col_mask = cols[None, :] < N
    mask = row_mask & col_mask

    # Static weights/biases do not depend on the preceding kernel: prefetch before gdc_wait.
    w_offsets = cols + group * stride_w_group
    w_mask = cols < N
    w = tl.load(W + w_offsets, mask=w_mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        b = tl.load(B + w_offsets, mask=w_mask, other=0.0).to(tl.float32)

    if LAUNCH_PDL:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    # Load input data with 2D tile
    x = tl.load(X_base, mask=mask, other=0.0).to(tl.float32)

    if HAS_Z and not NORM_BEFORE_GATE:
        Z_base = Z + rows[:, None] * stride_z_row + col_offsets
        z = tl.load(Z_base, mask=mask, other=0.0).to(tl.float32)
        if ACTIVATION == "swish" or ACTIVATION == "silu":
            x *= z * tl.sigmoid(z)
        elif ACTIVATION == "sigmoid":
            x *= tl.sigmoid(z)

    # Compute mean and variance per row (reduce along axis 1)
    if not IS_RMS_NORM:
        mean = tl.sum(x, axis=1) / N  # Shape: [ROWS_PER_BLOCK]
        # Store mean for each row
        mean_offsets = group * M + rows
        mean_mask = rows < M
        tl.store(Mean + mean_offsets, mean, mask=mean_mask)
        # Broadcast mean back to 2D for subtraction
        xbar = tl.where(mask, x - mean[:, None], 0.0)
        var = tl.sum(xbar * xbar, axis=1) / N  # Shape: [ROWS_PER_BLOCK]
    else:
        xbar = tl.where(mask, x, 0.0)
        var = tl.sum(xbar * xbar, axis=1) / N  # Shape: [ROWS_PER_BLOCK]
        mean = 0.0  # Placeholder for RMS norm

    rstd = tl.rsqrt(var + eps)  # Shape: [ROWS_PER_BLOCK]

    # Store rstd for each row
    rstd_offsets = group * M + rows
    rstd_mask = rows < M
    tl.store(Rstd + rstd_offsets, rstd, mask=rstd_mask)

    # Normalize and apply linear transformation
    if not IS_RMS_NORM:
        x_hat = (x - mean[:, None]) * rstd[:, None]
    else:
        x_hat = x * rstd[:, None]

    y = x_hat * w[None, :] + b[None, :] if HAS_BIAS else x_hat * w[None, :]

    if HAS_Z and NORM_BEFORE_GATE:
        Z_base = Z + rows[:, None] * stride_z_row + col_offsets
        z = tl.load(Z_base, mask=mask, other=0.0).to(tl.float32)
        if ACTIVATION == "swish" or ACTIVATION == "silu":
            y *= z * tl.sigmoid(z)
        elif ACTIVATION == "sigmoid":
            y *= tl.sigmoid(z)

    # Write output
    tl.store(Y_base, y, mask=mask)


def calc_rows_per_block(M: int, device: torch.device) -> int:
    if envs.VLLM_BATCH_INVARIANT:
        # The tile shape must not depend on the row count.
        return 1
    sm_count = num_compute_units(device.index)
    rows_per_block = next_power_of_2(cdiv(M, 2 * sm_count))
    rows_per_block = min(rows_per_block, 4)
    return rows_per_block


class LayerNormFwdKernel(VllmJitKernel["LayerNormFwdKernel.CompileKey"]):
    """Own the runtime and compile-only dispatch for FLA layer norm."""

    @dataclass(frozen=True)
    class CompileKey:
        x_dtype: torch.dtype
        y_dtype: torch.dtype
        weight_dtype: torch.dtype
        bias_dtype: torch.dtype | None
        z_dtype: torch.dtype | None
        mean_dtype: torch.dtype | None
        rstd_dtype: torch.dtype
        input_variant: TritonPointerInputVariant
        stride_x_row: int
        stride_y_row: int
        stride_z_row: int
        stride_w_group: int
        M: int
        N: int
        BLOCK_N: int
        ROWS_PER_BLOCK: int
        NORM_BEFORE_GATE: bool
        IS_RMS_NORM: bool
        ACTIVATION: str
        launch_pdl: bool = False

    kernel = staticmethod(layer_norm_fwd_kernel)

    def dispatch(
        self,
        *,
        x_dtype: torch.dtype,
        y_dtype: torch.dtype,
        weight_dtype: torch.dtype,
        bias_dtype: torch.dtype | None,
        z_dtype: torch.dtype | None,
        mean_dtype: torch.dtype | None,
        rstd_dtype: torch.dtype,
        x_aligned: bool,
        y_aligned: bool,
        weight_aligned: bool,
        bias_aligned: bool,
        z_aligned: bool,
        mean_aligned: bool,
        rstd_aligned: bool,
        stride_x_row: int,
        stride_y_row: int,
        stride_z_row: int,
        stride_w_group: int,
        M: int,
        N: int,
        BLOCK_N: int,
        ROWS_PER_BLOCK: int,
        norm_before_gate: bool,
        is_rms_norm: bool,
        activation: str,
        launch_pdl: bool | None = None,
    ) -> CompileKey:
        input_variant = TritonPointerInputVariant.from_alignment(
            x=x_aligned,
            y=y_aligned,
            weight=weight_aligned,
            bias=bias_aligned,
            z=z_aligned,
            mean=mean_aligned,
            rstd=rstd_aligned,
        )
        use_pdl = (
            current_platform.is_arch_support_pdl()
            if launch_pdl is None
            else launch_pdl
        )
        return self.CompileKey(
            x_dtype=x_dtype,
            y_dtype=y_dtype,
            weight_dtype=weight_dtype,
            bias_dtype=bias_dtype,
            z_dtype=z_dtype,
            mean_dtype=mean_dtype,
            rstd_dtype=rstd_dtype,
            input_variant=input_variant,
            stride_x_row=triton_scalar_specialization_rep(stride_x_row),
            stride_y_row=triton_scalar_specialization_rep(stride_y_row),
            stride_z_row=triton_scalar_specialization_rep(stride_z_row),
            stride_w_group=triton_scalar_specialization_rep(stride_w_group),
            M=triton_scalar_specialization_rep(M),
            N=N,
            BLOCK_N=BLOCK_N,
            ROWS_PER_BLOCK=ROWS_PER_BLOCK,
            NORM_BEFORE_GATE=norm_before_gate,
            IS_RMS_NORM=is_rms_norm,
            ACTIVATION=activation,
            launch_pdl=use_pdl,
        )

    def get_warmup_keys(
        self,
        *,
        max_num_tokens: int,
        rows_per_token: int,
        groups_per_row: int,
        group_size: int,
        x_dtype: torch.dtype,
        weight_dtype: torch.dtype,
        device: torch.device,
        norm_before_gate: bool,
        is_rms_norm: bool,
        activation: str,
    ) -> list[CompileKey]:
        if max_num_tokens < 1 or rows_per_token < 1 or groups_per_row < 1:
            return []

        max_fused_size = 65536 // torch.empty((), dtype=x_dtype).element_size()
        block_n = min(max_fused_size, triton.next_power_of_2(group_size))
        if group_size > block_n:
            return []

        # Triton's runtime key only distinguishes three integer specialization
        # classes. Keep one real M for each (M specialization, rows/block) pair.
        m_values: dict[tuple[int, int], int] = {}
        for num_tokens in range(1, max_num_tokens + 1):
            M = num_tokens * rows_per_token
            signature = (
                triton_scalar_specialization_rep(M),
                calc_rows_per_block(M * groups_per_row, device),
            )
            m_values.setdefault(signature, M)

        launch_pdl = current_platform.is_arch_support_pdl()
        keys: dict[LayerNormFwdKernel.CompileKey, None] = {}
        for M in m_values.values():
            key = self.dispatch(
                x_dtype=x_dtype,
                y_dtype=x_dtype,
                weight_dtype=weight_dtype,
                bias_dtype=None,
                z_dtype=x_dtype,
                mean_dtype=None if is_rms_norm else torch.float32,
                rstd_dtype=torch.float32,
                x_aligned=True,
                y_aligned=True,
                weight_aligned=True,
                bias_aligned=True,
                z_aligned=True,
                mean_aligned=True,
                rstd_aligned=True,
                stride_x_row=group_size * groups_per_row,
                stride_y_row=group_size * groups_per_row,
                stride_z_row=group_size * groups_per_row,
                stride_w_group=0 if groups_per_row > 1 else group_size,
                M=M,
                N=group_size,
                BLOCK_N=block_n,
                ROWS_PER_BLOCK=calc_rows_per_block(M * groups_per_row, device),
                norm_before_gate=norm_before_gate,
                is_rms_norm=is_rms_norm,
                activation=activation,
                launch_pdl=launch_pdl,
            )
            keys[key] = None
        return list(keys)

    def compile(self, compile_key: CompileKey) -> None:
        warmup = getattr(self.kernel, "warmup", None)
        assert warmup is not None
        variant = compile_key.input_variant

        def pointer(name: str, dtype: torch.dtype | None) -> TritonWarmupTensor | None:
            return None if dtype is None else variant.pointer(name, dtype)

        pdl_kw = {"launch_pdl": True} if compile_key.launch_pdl else {}
        warmup(
            pointer("x", compile_key.x_dtype),
            pointer("y", compile_key.y_dtype),
            pointer("weight", compile_key.weight_dtype),
            pointer("bias", compile_key.bias_dtype),
            pointer("z", compile_key.z_dtype),
            pointer("mean", compile_key.mean_dtype),
            pointer("rstd", compile_key.rstd_dtype),
            compile_key.stride_x_row,
            compile_key.stride_y_row,
            compile_key.stride_z_row,
            compile_key.stride_w_group,
            compile_key.M,
            compile_key.N,
            1e-5,
            BLOCK_N=compile_key.BLOCK_N,
            ROWS_PER_BLOCK=compile_key.ROWS_PER_BLOCK,
            HAS_BIAS=compile_key.bias_dtype is not None,
            HAS_Z=compile_key.z_dtype is not None,
            NORM_BEFORE_GATE=compile_key.NORM_BEFORE_GATE,
            IS_RMS_NORM=compile_key.IS_RMS_NORM,
            ACTIVATION=compile_key.ACTIVATION,
            LAUNCH_PDL=compile_key.launch_pdl,
            num_warps=min(max(compile_key.BLOCK_N // 256, 1), 8),
            grid=(1, 1),
            **pdl_kw,
        )

    def __call__(
        self,
        x: torch.Tensor,
        out: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        z: torch.Tensor | None,
        mean: torch.Tensor | None,
        rstd: torch.Tensor,
        eps: float,
        group_size: int,
        norm_before_gate: bool,
        is_rms_norm: bool,
        activation: str,
    ) -> None:
        M = x.shape[0]
        max_fused_size = 65536 // x.element_size()
        block_n = min(max_fused_size, triton.next_power_of_2(group_size))
        if group_size > block_n:
            raise RuntimeError("This layer norm doesn't support feature dim >= 64KB.")
        ngroups = x.shape[1] // group_size
        # Tile by (row, group) programs: a row of G groups tiles like G rows.
        rows_per_block = calc_rows_per_block(M * ngroups, x.device)
        grid = (cdiv(M, rows_per_block), ngroups)
        launch_pdl = current_platform.is_arch_support_pdl()
        pdl_kw = {"launch_pdl": True} if launch_pdl else {}
        self.kernel[grid](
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
            weight.stride(0) if weight.dim() == 2 else group_size,
            M,
            group_size,
            eps,
            BLOCK_N=block_n,
            ROWS_PER_BLOCK=rows_per_block,
            HAS_BIAS=bias is not None,
            HAS_Z=z is not None,
            NORM_BEFORE_GATE=norm_before_gate,
            IS_RMS_NORM=is_rms_norm,
            ACTIVATION=activation,
            LAUNCH_PDL=launch_pdl,
            num_warps=min(max(block_n // 256, 1), 8),
            **pdl_kw,
        )


_LAYER_NORM_FWD_KERNEL = LayerNormFwdKernel()


def warmup_layer_norm_fwd(
    *,
    max_num_tokens: int,
    rows_per_token: int,
    groups_per_row: int,
    group_size: int,
    x_dtype: torch.dtype,
    weight_dtype: torch.dtype,
    device: torch.device,
    norm_before_gate: bool,
    is_rms_norm: bool,
    activation: str,
) -> None:
    _LAYER_NORM_FWD_KERNEL.warmup(
        max_num_tokens=max_num_tokens,
        rows_per_token=rows_per_token,
        groups_per_row=groups_per_row,
        group_size=group_size,
        x_dtype=x_dtype,
        weight_dtype=weight_dtype,
        device=device,
        norm_before_gate=norm_before_gate,
        is_rms_norm=is_rms_norm,
        activation=activation,
    )


def layer_norm_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    z: torch.Tensor = None,
    out: torch.Tensor = None,
    group_size: int = None,
    norm_before_gate: bool = True,
    is_rms_norm: bool = False,
    activation: str = "swish",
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
    # [ngroups, group_size] may be a stride-0 `expand` of one shared weight.
    assert weight.shape in ((N,), (ngroups, group_size))
    assert weight.stride(-1) == 1
    if bias is not None:
        assert bias.shape == weight.shape and bias.stride() == weight.stride()
    # allocate output
    if out is not None:
        assert out.shape == x.shape
    else:
        out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    assert out.stride(-1) == 1
    mean = (
        torch.empty((ngroups * M,), dtype=torch.float32, device=x.device)
        if not is_rms_norm
        else None
    )
    rstd = torch.empty((ngroups * M,), dtype=torch.float32, device=x.device)
    _LAYER_NORM_FWD_KERNEL(
        x,
        out,
        weight,
        bias,
        z,
        mean,
        rstd,
        eps,
        group_size,
        norm_before_gate,
        is_rms_norm,
        activation,
    )
    return out, mean, rstd


def rms_norm_gated_per_head(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    norm_before_gate: bool,
    activation: str,
    bias: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-head gated RMSNorm over `[T, H, V]`: a row per token, a group per head."""
    num_tokens, num_heads, head_dim = x.shape
    assert z.shape == x.shape
    if out is not None:
        assert out.shape == x.shape
    cols = num_heads * head_dim
    with torch.accelerator.device_index(x.device.index):
        y, _, _ = layer_norm_fwd(
            x.view(num_tokens, cols),
            weight.expand(num_heads, head_dim),
            None if bias is None else bias.expand(num_heads, head_dim),
            eps,
            z=z.flatten(-2),
            out=None if out is None else out.view(num_tokens, cols),
            group_size=head_dim,
            norm_before_gate=norm_before_gate,
            is_rms_norm=True,
            activation=activation,
        )
    return y.view_as(x)


def _layer_norm_fn_impl(
    x,
    weight,
    bias,
    z=None,
    eps=1e-6,
    group_size=None,
    norm_before_gate=True,
    is_rms_norm=False,
    activation: str = "swish",
):
    """Triton layer/RMS norm with optional gating.

    If z is not None, computes norm(x) * silu(z) when norm_before_gate,
    else norm(x * silu(z)).

    This calls the triton kernel directly. The original code wrapped this
    in a torch.autograd.Function (LayerNormFn) to save tensors for a
    backward pass, but vLLM is inference-only so there is no backward pass.
    The autograd wrapper also prevented torch.compile/dynamo from tracing
    through the function due to its @staticmethod forward.
    """
    ctx = (
        torch.accelerator.device_index(x.device.index)
        if x.device.index is not None
        else contextlib.nullcontext()
    )
    with ctx:
        x_shape_og = x.shape
        x = x.reshape(-1, x.shape[-1])
        if x.stride(-1) != 1:
            x = x.contiguous()
        if z is not None:
            assert z.shape == x_shape_og
            z = z.reshape(-1, z.shape[-1])
            if z.stride(-1) != 1:
                z = z.contiguous()
        weight = weight.contiguous()
        if bias is not None:
            bias = bias.contiguous()
        y, _, _ = layer_norm_fwd(
            x,
            weight,
            bias,
            eps,
            z=z,
            group_size=group_size,
            norm_before_gate=norm_before_gate,
            is_rms_norm=is_rms_norm,
            activation=activation,
        )
        return y.reshape(x_shape_og)


def layernorm_fn(
    x,
    weight,
    bias,
    z=None,
    eps=1e-6,
    group_size=None,
    norm_before_gate=True,
    is_rms_norm=False,
    activation: str = "swish",
):
    return _layer_norm_fn_impl(
        x, weight, bias, z, eps, group_size, norm_before_gate, is_rms_norm, activation
    )


def rmsnorm_fn(
    x,
    weight,
    bias,
    z=None,
    eps=1e-6,
    group_size=None,
    norm_before_gate=True,
    activation: str = "swish",
):
    return _layer_norm_fn_impl(
        x, weight, bias, z, eps, group_size, norm_before_gate, True, activation
    )


class RMSNormGated(nn.Module):
    def __init__(
        self,
        hidden_size,
        eps: float = 1e-5,
        group_size: int | None = None,
        norm_before_gate: bool = False,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
        activation: str = "swish",
    ):
        """If group_size is not None, we do GroupNorm with each group having group_size elements.
        group_size=None is equivalent to group_size=hidden_size (i.e. there's only 1 group).
        """
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.eps = eps
        self.activation = activation
        self.weight = nn.Parameter(torch.empty(hidden_size, **factory_kwargs))
        self.register_parameter("bias", None)
        self.group_size = group_size
        self.norm_before_gate = norm_before_gate
        self.reset_parameters()

    def reset_parameters(self):
        torch.nn.init.ones_(self.weight)

    def forward(self, x, z=None):
        """If z is not None, we do norm(x) * silu(z) if norm_before_gate, else norm(x * silu(z))"""
        return rmsnorm_fn(
            x,
            self.weight,
            self.bias,
            z=z,
            eps=self.eps,
            group_size=self.group_size,
            norm_before_gate=self.norm_before_gate,
            activation=self.activation,
        )
