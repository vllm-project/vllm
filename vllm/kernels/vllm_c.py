# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math

import torch
from torch import Tensor

from vllm import ir
from vllm.platforms import current_platform

current_platform.import_kernels()

CUDA_ALIKE = current_platform.is_cuda_alike()
"""Most kernels in this file are supported on all CUDA-alike platforms."""
IS_ROCM = current_platform.is_rocm()
"""ROCm needs shape normalization before calling some vLLM C kernels."""
GPGPU_DEVICE = CUDA_ALIKE or current_platform.is_xpu()

rms_no_var_size = lambda x, weight, epsilon, variance_size=None: (
    variance_size is None and (weight is None or weight.dtype == x.dtype)
)
"""vLLM kernel requires no variance_size override and matching input/weight dtype."""


@ir.ops.rms_norm.register_impl(
    "vllm_c", supports_args=rms_no_var_size, supported=GPGPU_DEVICE
)
def rms_norm(
    x: Tensor, weight: Tensor | None, epsilon: float, variance_size: int | None = None
) -> Tensor:
    assert variance_size is None
    # ROCm's vLLM C RMSNorm kernel operates on contiguous 2D tensors.
    # Higher-rank callers still normalize over the last dimension, so flatten
    # all leading dims. reshape handles strided views from q/k/v splits.
    if IS_ROCM and (x.dim() > 2 or not x.is_contiguous()):
        original_shape = x.shape
        x = x.reshape(-1, original_shape[-1])
        # empty_like preserves the strides of transposed inputs, but the
        # libtorch-stable kernel requires a contiguous output tensor.
        output = torch.empty(x.shape, device=x.device, dtype=x.dtype)
        torch.ops._C.rms_norm(output, x, weight, epsilon)
        return output.reshape(original_shape)

    output = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    torch.ops._C.rms_norm(output, x, weight, epsilon)
    return output


rms_add_no_var_size = lambda x, x_residual, weight, epsilon, variance_size=None: (
    variance_size is None and (weight is None or weight.dtype == x.dtype)
)
"""vLLM Kernel does not support variance_size parameter and requires
matching input/weight dtype."""


@ir.ops.fused_add_rms_norm.register_impl(
    "vllm_c",
    supports_args=rms_add_no_var_size,
    supported=GPGPU_DEVICE,
    inplace=True,
)
def fused_add_rms_norm(
    x: Tensor,
    x_residual: Tensor,
    weight: Tensor | None,
    epsilon: float,
    variance_size: int | None = None,
) -> tuple[Tensor, Tensor]:
    assert variance_size is None
    if IS_ROCM and (not x.is_contiguous() or not x_residual.is_contiguous()):
        output, residual = ir.ops.fused_add_rms_norm.impls["native"].impl_fn(
            x, x_residual, weight, epsilon
        )
        x.copy_(output)
        x_residual.copy_(residual)
        return x, x_residual

    # ROCm's vLLM C RMSNorm kernel operates on contiguous 2D tensors.
    # Higher-rank callers still normalize over the last dimension, so flatten
    # all leading dims.
    if IS_ROCM and x.dim() > 2:
        original_shape = x.shape
        x = x.view(-1, original_shape[-1])
        x_residual = x_residual.view(-1, original_shape[-1])
        torch.ops._C.fused_add_rms_norm(x, x_residual, weight, epsilon)
        return x.view(original_shape), x_residual.view(original_shape)

    torch.ops._C.fused_add_rms_norm(x, x_residual, weight, epsilon)
    return x, x_residual


def rope_supported_args(
    positions: Tensor,
    query: Tensor,
    key: Tensor | None,
    head_size: int,
    cos_sin_cache: Tensor,
    is_neox: bool,
) -> bool:
    # The C++ kernels need a [max_position, rot_dim] cache (FoPE uses 3D). They
    # read it in its own dtype, so it need not match the query's.
    return (
        query.is_cuda
        and cos_sin_cache.dim() == 2
        and (key is None or key.dtype == query.dtype)
    )


def rotary_embedding_functional(
    positions: Tensor,
    query: Tensor,
    key: Tensor,
    head_size: int,
    cos_sin_cache: Tensor,
    is_neox: bool,
) -> tuple[Tensor, Tensor]:
    from vllm import _custom_ops as ops

    positions_ndim = positions.dim()
    num_tokens = positions.numel()
    num_heads = math.prod(query.shape[positions_ndim:]) // head_size
    num_kv_heads = math.prod(key.shape[positions_ndim:]) // head_size
    q = query.reshape(num_tokens, num_heads, head_size)
    k = key.reshape(num_tokens, num_kv_heads, head_size)
    query_out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    key_out = torch.empty(k.shape, dtype=k.dtype, device=k.device)
    ops.rotary_embedding_out(
        positions.flatten(), q, k, query_out, key_out, head_size, cos_sin_cache, is_neox
    )
    return query_out.view(query.shape), key_out.view(key.shape)


@ir.ops.rotary_embedding.register_impl(
    "vllm_c",
    supports_args=rope_supported_args,
    supported=CUDA_ALIKE,
    inplace=True,
    functional_impl=rotary_embedding_functional,
)
def rotary_embedding(
    positions: Tensor,
    query: Tensor,
    key: Tensor,
    head_size: int,
    cos_sin_cache: Tensor,
    is_neox: bool,
) -> tuple[Tensor, Tensor]:
    from vllm import _custom_ops as ops

    ops.rotary_embedding(positions, query, key, head_size, cos_sin_cache, is_neox)
    return query, key


def rope_query_only_supported_args(
    positions: Tensor,
    query: Tensor,
    head_size: int,
    cos_sin_cache: Tensor,
    is_neox: bool,
) -> bool:
    return rope_supported_args(
        positions, query, None, head_size, cos_sin_cache, is_neox
    )


def rotary_embedding_query_only_functional(
    positions: Tensor,
    query: Tensor,
    head_size: int,
    cos_sin_cache: Tensor,
    is_neox: bool,
) -> Tensor:
    from vllm import _custom_ops as ops

    num_heads = math.prod(query.shape[positions.dim() :]) // head_size
    q = query.reshape(positions.numel(), num_heads, head_size)
    query_out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    ops.rotary_embedding_out(
        positions.flatten(), q, None, query_out, None, head_size, cos_sin_cache, is_neox
    )
    return query_out.view(query.shape)


@ir.ops.rotary_embedding_query_only.register_impl(
    "vllm_c",
    supports_args=rope_query_only_supported_args,
    supported=CUDA_ALIKE,
    inplace=True,
    functional_impl=rotary_embedding_query_only_functional,
)
def rotary_embedding_query_only(
    positions: Tensor,
    query: Tensor,
    head_size: int,
    cos_sin_cache: Tensor,
    is_neox: bool,
) -> Tensor:
    from vllm import _custom_ops as ops

    ops.rotary_embedding(positions, query, None, head_size, cos_sin_cache, is_neox)
    return query
