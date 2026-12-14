# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Producer side of the QuantizedActivation contract for activation layers.

Given an activation module and the downstream linear it feeds, fuse the
activation with that linear's input quantization into a single kernel when the
linear advertises a consumable input quantization key (see quant_activation.py).
Falls back to the plain activation when nothing matches, so a model forward can
always call maybe_fused_act_quant unconditionally.

This is the manual-fusion counterpart to ActivationQuantFusionPass: when fusion
fires here, the activation and quantization are already consumed, so a compiler
pass cannot fuse the same boundary again.
"""

from collections.abc import Callable
from functools import partial
from types import FunctionType, MethodType

import torch

from vllm.model_executor.layers.activation import (
    GELU,
    GeluAndMul,
    ReLUSquaredActivation,
    SiluAndMul,
)
from vllm.model_executor.layers.fusion.act_nvfp4_quant import (
    _act_nvfp4_max_rows,
    act_nvfp4_quant,
    act_nvfp4_quant_dual,
)
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
    needs_unquantized_rows,
)
from vllm.model_executor.layers.fusion.relu2_fp8_quant import (
    relu_squared_static_fp8_quant,
)
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kFp8Dynamic128Sym,
    kFp8DynamicTokenSym,
    kFp8StaticTensorSym,
    kNvfp4Dynamic,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up

FP8_DTYPE = current_platform.fp8_dtype()
FP4_DTYPE = torch.uint8


def _silu_and_mul_fp8_static(
    x: torch.Tensor, linear: LinearBase
) -> QuantizedActivation:
    """SiluAndMul + FP8 static per-tensor quantization."""
    d = x.shape[-1] // 2
    out_shape = x.shape[:-1] + (d,)
    result = torch.empty(out_shape, dtype=FP8_DTYPE, device=x.device)
    # TODO(mgoin): read the consumer scale via the contract instead of reaching
    # into the kernel-specific input_scale attribute.
    scale = linear.input_scale
    torch.ops._C.silu_and_mul_quant(result, x, scale)
    return QuantizedActivation(
        data=result,
        scale=scale,
        orig_dtype=x.dtype,
        orig_shape=out_shape,
        quant_key=kFp8StaticTensorSym,
    )


def _silu_and_mul_fp8_dynamic_block(
    x: torch.Tensor, linear: LinearBase, group_size: int, quant_key: QuantKey
) -> QuantizedActivation:
    """SiluAndMul + FP8 dynamic per-block quantization."""
    assert x.ndim in (2, 3), f"Input must be 2D or 3D, got {x.shape}"
    d = x.shape[-1] // 2
    out_shape = x.shape[:-1] + (d,)
    x = x.reshape(-1, x.shape[-1])
    num_tokens = x.shape[0]
    num_groups = d // group_size

    result = torch.empty((num_tokens, d), dtype=FP8_DTYPE, device=x.device)
    # Column-major scales, the layout the CUTLASS block-FP8 consumer reads.
    scales = torch.empty(
        (num_groups, num_tokens), dtype=torch.float32, device=x.device
    ).t()

    torch.ops._C.silu_and_mul_per_block_quant(
        out=result,
        input=x,
        scales=scales,
        group_size=group_size,
        scale_ub=None,
        is_scale_transposed=True,
    )

    return QuantizedActivation(
        data=result.view(out_shape),
        scale=scales.view(out_shape[:-1] + (num_groups,)),
        orig_dtype=x.dtype,
        orig_shape=out_shape,
        quant_key=quant_key,
    )


def _silu_and_mul_fp8_dynamic_128(
    x: torch.Tensor, linear: LinearBase
) -> QuantizedActivation:
    """SiluAndMul + FP8 dynamic per-group (group=128) quantization."""
    return _silu_and_mul_fp8_dynamic_block(x, linear, 128, kFp8Dynamic128Sym)


def _silu_and_mul_nvfp4_dynamic(
    x: torch.Tensor, linear: LinearBase
) -> QuantizedActivation:
    """SiluAndMul + NVFP4 dynamic quantization."""
    assert x.ndim in (2, 3), f"Input must be 2D or 3D, got {x.shape}"
    d = x.shape[-1] // 2
    out_shape = x.shape[:-1] + (d,)
    x = x.reshape(-1, x.shape[-1])
    num_tokens = x.shape[0]

    # NVFP4 packs 2 values into 1 byte
    result = torch.empty((num_tokens, d // 2), dtype=FP4_DTYPE, device=x.device)

    # Block scale output: swizzled tensor-core layout
    # [num_m_tiles, num_k_tiles, 32, 4, 4] of int32-packed FP8 scales, so the
    # row/col extents must be padded to the 128x4 tile like
    # scaled_fp4_quant's allocator (create_fp4_scale_tensor). Each group of 16
    # elements shares one FP8 scale.
    rounded_m = round_up(num_tokens, 128)
    rounded_n = round_up(d // 16, 4)
    block_scale = torch.empty(
        (rounded_m, rounded_n // 4), dtype=torch.int32, device=x.device
    ).view(FP8_DTYPE)

    # The kernel folds the global scale into the block scales, and the
    # consumer GEMM's alpha (= input_global_scale * weight_global_scale)
    # divides it back out, so quantize with the reciprocal like the unfused
    # scaled_fp4_quant path does.
    input_global_scale_inv = getattr(linear, "input_global_scale_inv", None)
    assert input_global_scale_inv is not None, (
        "input_global_scale_inv is required for NVFP4 quantization"
    )

    torch.ops._C.silu_and_mul_nvfp4_quant(
        result, block_scale, x, input_global_scale_inv
    )

    return QuantizedActivation(
        data=result.view(out_shape[:-1] + (d // 2,)),
        scale=block_scale,
        orig_dtype=x.dtype,
        orig_shape=out_shape,
        quant_key=kNvfp4Dynamic,
    )


# Producers that also fill QuantizedActivation.unquantized (all rows), for
# consumers with needs_unquantized_rows. Same keys as _FUSED_ACT_QUANT; called
# as producer(act_fn, x, linear), since the 16-bit rows follow the dispatch.
_FUSED_ACT_QUANT_DUAL: dict[tuple[type, QuantKey], Callable] = {}

# (activation module type, consumer input quantization key) -> fused producer.
# Add a row for each supported manual producer.
_FUSED_ACT_QUANT: dict[tuple[type, QuantKey], Callable] = {
    (SiluAndMul, kFp8StaticTensorSym): _silu_and_mul_fp8_static,
}


def _relu_squared_static_fp8_quant_supported(
    act_fn: torch.nn.Module,
    x: torch.Tensor,
    linear: LinearBase,
) -> bool:
    """Return whether the ReLU2 static-FP8 producer can consume this input."""
    scale = getattr(linear, "input_scale", None)
    return (
        isinstance(act_fn, ReLUSquaredActivation)
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and isinstance(scale, torch.Tensor)
        and scale.dtype == torch.float32
        and scale.device == x.device
        and scale.numel() == 1
    )


def _uses_native_relu_squared(act_fn: torch.nn.Module) -> bool:
    if not isinstance(act_fn, ReLUSquaredActivation):
        return False
    return _bound_forward_is(act_fn, ReLUSquaredActivation.forward_native)


def _bound_forward_is(act_fn: torch.nn.Module, method: Callable) -> bool:
    """Return whether the CustomOp act_fn dispatches to `method`."""
    forward = act_fn._forward_method
    if type(forward) is FunctionType:
        try:
            # Dynamo handles this direct attribute access when unwrapping a
            # compiled bound method; getattr(..., default) loses that handling.
            forward = forward._torchdynamo_inline  # type: ignore[attr-defined]
        except AttributeError:
            return False
    return type(forward) is MethodType and forward.__func__ is method


def _act_nvfp4_quant_supported(
    act_fn: torch.nn.Module,
    x: torch.Tensor,
    linear: LinearBase,
) -> bool:
    """Return whether the Triton act + NVFP4 producer can consume this input."""
    scale = getattr(linear, "input_global_scale_inv", None)
    return (
        x.is_cuda
        and x.dtype in (torch.float16, torch.bfloat16)
        and x.ndim == 2
        and x.shape[-1] > 0
        and x.shape[-1] % 16 == 0
        and x.shape[0] <= _act_nvfp4_max_rows(x.shape[-1])
        and x.is_contiguous()
        and isinstance(scale, torch.Tensor)
        and scale.dtype == torch.float32
        and scale.device == x.device
        and scale.numel() == 1
    )


def _relu_squared_nvfp4_quant_supported(
    act_fn: torch.nn.Module,
    x: torch.Tensor,
    linear: LinearBase,
) -> bool:
    return (
        # CUDA ReLU2 suppresses NaNs; this producer matches native semantics.
        _uses_native_relu_squared(act_fn)
        and _act_nvfp4_quant_supported(act_fn, x, linear)
    )


def _relu_squared_nvfp4_dual_supported(
    act_fn: torch.nn.Module,
    x: torch.Tensor,
    linear: LinearBase,
) -> bool:
    """The dual ReLU2 producer reproduces both the native and the CUDA op."""
    return (
        _uses_native_relu_squared(act_fn)
        or _bound_forward_is(act_fn, ReLUSquaredActivation.forward_cuda)
    ) and _act_nvfp4_quant_supported(act_fn, x, linear)


def _relu_squared_nvfp4_dual(
    act_fn: torch.nn.Module, x: torch.Tensor, linear: LinearBase
) -> QuantizedActivation:
    act = "relu2" if _uses_native_relu_squared(act_fn) else "relu2_cuda"
    return act_nvfp4_quant_dual(x, linear, act=act)


def _silu_and_mul_nvfp4_dual_supported(
    act_fn: torch.nn.Module,
    x: torch.Tensor,
    linear: LinearBase,
) -> bool:
    """Return whether the Triton dual SiLU-mul + NVFP4 producer can take x.

    Its unquantized output reproduces the CUDA silu_and_mul bit for bit, so
    it serves only a SiluAndMul that dispatches to that op.
    """
    scale = getattr(linear, "input_global_scale_inv", None)
    return (
        _bound_forward_is(act_fn, SiluAndMul.forward_cuda)
        and x.is_cuda
        and x.dtype in (torch.float16, torch.bfloat16)
        and x.ndim == 2
        and x.shape[-1] > 0
        and x.shape[-1] % 32 == 0
        and x.shape[0] <= _act_nvfp4_max_rows(x.shape[-1] // 2)
        and x.is_contiguous()
        and isinstance(scale, torch.Tensor)
        and scale.dtype == torch.float32
        and scale.device == x.device
        and scale.numel() == 1
    )


# Optional per-entry predicates preserve the unconditional fallback contract
# for producers whose supported inputs are narrower than their registry key.
_FUSED_ACT_QUANT_SUPPORT: dict[
    tuple[type, QuantKey], Callable[[torch.nn.Module, torch.Tensor, LinearBase], bool]
] = {}
# The same for _FUSED_ACT_QUANT_DUAL, whose producers differ from the
# single-output ones under the same key.
_FUSED_ACT_QUANT_DUAL_SUPPORT: dict[
    tuple[type, QuantKey], Callable[[torch.nn.Module, torch.Tensor, LinearBase], bool]
] = {}

# This path is validated on SM90 and newer CUDA devices.
if current_platform.is_cuda() and current_platform.has_device_capability(90):
    _RELU2_STATIC_FP8_KEY = (ReLUSquaredActivation, kFp8StaticTensorSym)
    _FUSED_ACT_QUANT[_RELU2_STATIC_FP8_KEY] = relu_squared_static_fp8_quant
    _FUSED_ACT_QUANT_SUPPORT[_RELU2_STATIC_FP8_KEY] = (
        _relu_squared_static_fp8_quant_supported
    )


def _gelu_tanh_mul_fp8_per_token_supported(
    act_fn: torch.nn.Module,
    x: torch.Tensor,
    linear: LinearBase,
) -> bool:
    d = x.shape[-1] // 2
    return (
        getattr(act_fn, "approximate", None) == "tanh"
        and getattr(act_fn._forward_method, "__func__", None)
        is type(act_fn).forward_hip
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and x.shape[-1] == 2 * d
        and d % 16 == 0
        and 0 < d <= 16384
    )


if current_platform.is_rocm():
    from vllm.model_executor.layers.fusion.gelu_tanh_mul_fp8_quant import (
        gelu_tanh_mul_fp8_per_token_quant,
    )

    _GELU_TOKEN_FP8_KEY = (GeluAndMul, kFp8DynamicTokenSym)
    _FUSED_ACT_QUANT[_GELU_TOKEN_FP8_KEY] = gelu_tanh_mul_fp8_per_token_quant
    _FUSED_ACT_QUANT_SUPPORT[_GELU_TOKEN_FP8_KEY] = (
        _gelu_tanh_mul_fp8_per_token_supported
    )

# Add CUDA-specific entries for dynamic block quantization
if current_platform.is_cuda_alike():
    _FUSED_ACT_QUANT[(SiluAndMul, kFp8Dynamic128Sym)] = _silu_and_mul_fp8_dynamic_128

# Add NVFP4 if supported (requires SM100+)
if current_platform.is_cuda() and hasattr(torch.ops._C, "silu_and_mul_nvfp4_quant"):
    _FUSED_ACT_QUANT[(SiluAndMul, kNvfp4Dynamic)] = _silu_and_mul_nvfp4_dynamic

# The Triton act + NVFP4 producer uses Blackwell FP4/FP8 conversion PTX.
if current_platform.is_cuda() and current_platform.has_device_capability(100):
    _RELU2_NVFP4_KEY = (ReLUSquaredActivation, kNvfp4Dynamic)
    _FUSED_ACT_QUANT[_RELU2_NVFP4_KEY] = partial(act_nvfp4_quant, act="relu2")
    _FUSED_ACT_QUANT_SUPPORT[_RELU2_NVFP4_KEY] = _relu_squared_nvfp4_quant_supported
    _GELU_NVFP4_KEY = (GELU, kNvfp4Dynamic)
    _FUSED_ACT_QUANT[_GELU_NVFP4_KEY] = partial(act_nvfp4_quant, act="gelu")
    _FUSED_ACT_QUANT_SUPPORT[_GELU_NVFP4_KEY] = _act_nvfp4_quant_supported
    # Dual producers: the same NVFP4 bits plus the 16-bit activation.
    _FUSED_ACT_QUANT_DUAL[_RELU2_NVFP4_KEY] = _relu_squared_nvfp4_dual
    _FUSED_ACT_QUANT_DUAL_SUPPORT[_RELU2_NVFP4_KEY] = _relu_squared_nvfp4_dual_supported
    _SILU_NVFP4_KEY = (SiluAndMul, kNvfp4Dynamic)
    _FUSED_ACT_QUANT_DUAL[_SILU_NVFP4_KEY] = lambda act_fn, x, linear: (
        act_nvfp4_quant_dual(x, linear, act="silu_mul")
    )
    _FUSED_ACT_QUANT_DUAL_SUPPORT[_SILU_NVFP4_KEY] = _silu_and_mul_nvfp4_dual_supported


def maybe_fused_act_quant(
    act_fn: torch.nn.Module,
    x: torch.Tensor,
    linear: LinearBase,
) -> "torch.Tensor | QuantizedActivation":
    """Apply act_fn, fusing the downstream linear's input quant when possible.

    Returns a QuantizedActivation when a fused kernel matches the activation and
    the consumer's effective input quantization key, else the plain activation.
    """
    key = get_input_quant_key(linear)
    if key is not None:
        registry_key = (type(act_fn), key)
        # A consumer that runs some rows unquantized needs a producer that also
        # writes the unquantized rows; without one it gets the plain activation.
        dual = needs_unquantized_rows(linear)
        registry = _FUSED_ACT_QUANT_DUAL if dual else _FUSED_ACT_QUANT
        supports = _FUSED_ACT_QUANT_DUAL_SUPPORT if dual else _FUSED_ACT_QUANT_SUPPORT
        producer = registry.get(registry_key)
        support = supports.get(registry_key)
        if producer is not None and (support is None or support(act_fn, x, linear)):
            return producer(act_fn, x, linear) if dual else producer(x, linear)
    return act_fn(x)
