# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dual RMSNorm + NVFP4 producer for consumers with needs_unquantized_rows.

One kernel writes the normed activation in the input dtype and its NVFP4
quantization (block 16, swizzled 128x4 scales) for a consumer that runs decode
rows on the 16-bit activation and prefill rows on the NVFP4 one (PRQ). Other
consumers keep the plain RMSNorm. The kernel is the Qwen3.5 norm-quant kernel
in its vLLM RMSNorm mode.
"""

import torch

import vllm.envs as envs
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
    needs_unquantized_rows,
)
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.quantization.utils.quant_utils import kNvfp4Dynamic
from vllm.platforms import current_platform
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import direct_register_custom_op


def _rms_norm_nvfp4_dual_fake(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor,
    eps: float,
    global_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.shape
    q = torch.empty((m, k // 2), dtype=torch.uint8, device=x.device)
    block_scale = torch.empty(
        (round_up(m, 128), round_up(k // 16, 4) // 4),
        dtype=torch.int32,
        device=x.device,
    ).view(torch.float8_e4m3fn)
    return q, block_scale, torch.empty_like(x)


def _rms_norm_nvfp4_dual(
    x: torch.Tensor,
    residual: torch.Tensor | None,
    weight: torch.Tensor,
    eps: float,
    global_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from vllm.models.qwen3_5.nvidia.ops.fused_norm_quant import (
        gemma_add_rms_norm_quant,
    )

    q, block_scale, y = gemma_add_rms_norm_quant(
        x, residual, weight, eps, global_scale, kNvfp4Dynamic, True, gemma=False
    )
    assert y is not None
    return q, block_scale, y


# Shapes come from x alone; keep the kernel launch out of Dynamo.
direct_register_custom_op(
    op_name="rms_norm_nvfp4_dual",
    op_func=_rms_norm_nvfp4_dual,
    mutates_args=["residual"],
    fake_impl=_rms_norm_nvfp4_dual_fake,
)


# Known at import: Dynamo cannot trace the device query in a model forward.
# Batch-invariant runs keep the batch-invariant norm.
_BATCH_INVARIANT = envs.VLLM_BATCH_INVARIANT
_SUPPORTED_PLATFORM = (
    current_platform.is_cuda() and current_platform.has_device_capability(100)
)


def _dual_consumer(linears) -> torch.nn.Module | None:
    for linear in linears:
        if (
            linear is not None
            and needs_unquantized_rows(linear)
            and get_input_quant_key(linear) == kNvfp4Dynamic
        ):
            return linear
    return None


def _consumer_supported(x: torch.Tensor, weight, linear) -> bool:
    """Shared checks of the dual norm producers: a 2-D CUDA activation with
    K = the consumer's whole input (no K padding) and a single global scale."""
    scale = getattr(linear, "input_global_scale_inv", None)
    return (
        not _BATCH_INVARIANT
        and _SUPPORTED_PLATFORM
        and x.is_cuda
        and x.ndim == 2
        and x.is_contiguous()
        and x.dtype in (torch.float16, torch.bfloat16)
        and isinstance(weight, torch.Tensor)
        and weight.dtype == x.dtype
        and x.shape[-1] % 64 == 0
        and getattr(linear, "input_size_per_partition", None) == x.shape[-1]
        and linear.weight.shape[-1] * 2 == x.shape[-1]
        and isinstance(scale, torch.Tensor)
        and scale.dtype == torch.float32
        and scale.numel() == 1
    )


def _supported(norm: torch.nn.Module, x: torch.Tensor, residual, linear) -> bool:
    return (
        # The kernel rounds as the native vllm.ir norm, which is the provider
        # under Inductor; eager runs keep their provider (e.g. vllm_c).
        torch.compiler.is_compiling()
        and type(norm) is RMSNorm
        and norm.has_weight
        and norm.variance_size_override is None
        and (
            residual is None or (residual.shape == x.shape and residual.is_contiguous())
        )
        and _consumer_supported(x, getattr(norm, "weight", None), linear)
    )


def maybe_rms_norm_nvfp4_dual(
    norm: torch.nn.Module,
    x: torch.Tensor,
    residual: torch.Tensor | None,
    linears,
) -> tuple["torch.Tensor | QuantizedActivation", torch.Tensor]:
    """`norm(x)` or `norm(x, residual)` as `(output, residual)`.

    Under torch.compile, when one of `linears` (the norm's consumers) needs
    the unquantized rows and takes NVFP4, the output is a QuantizedActivation
    for it that also carries the normed activation as `unquantized`. Other
    consumers of the same output read `unquantized`. With a residual, it is
    updated in place.
    """
    linear = _dual_consumer(linears)
    if linear is None or not _supported(norm, x, residual, linear):
        if residual is None:
            return norm(x), x
        return norm(x, residual)
    q, block_scale, y = torch.ops.vllm.rms_norm_nvfp4_dual(
        x, residual, norm.weight, norm.variance_epsilon, linear.input_global_scale_inv
    )
    qa = QuantizedActivation(
        data=q,
        scale=block_scale,
        orig_dtype=x.dtype,
        orig_shape=x.shape,
        quant_key=kNvfp4Dynamic,
        unquantized=y,
    )
    return qa, x if residual is None else residual


def _gated_rms_norm_nvfp4_dual_fake(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    head_dim: int,
    global_scale: torch.Tensor,
    norm_before_gate: bool,
    weight_per_head: bool,
    round_normed: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _rms_norm_nvfp4_dual_fake(x, None, weight, eps, global_scale)


def _gated_rms_norm_nvfp4_dual(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    head_dim: int,
    global_scale: torch.Tensor,
    norm_before_gate: bool,
    weight_per_head: bool,
    round_normed: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from vllm.models.qwen3_5.common.fused_gdn_gated_norm import (
        gated_rms_norm_nvfp4_dual,
    )

    return gated_rms_norm_nvfp4_dual(
        x,
        z,
        weight,
        eps,
        x.shape[-1] // head_dim,
        head_dim,
        global_scale,
        norm_before_gate=norm_before_gate,
        weight_per_head=weight_per_head,
        round_normed=round_normed,
    )


# The launch geometry depends on M; keep it out of Dynamo.
direct_register_custom_op(
    op_name="gated_rms_norm_nvfp4_dual",
    op_func=_gated_rms_norm_nvfp4_dual,
    fake_impl=_gated_rms_norm_nvfp4_dual_fake,
)


def gated_rms_norm_nvfp4_dual_for(
    x: torch.Tensor,
    z: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    head_dim: int,
    linear: torch.nn.Module,
    *,
    norm_before_gate: bool = False,
    weight_per_head: bool = False,
    round_normed: bool = False,
) -> "QuantizedActivation | None":
    """A gated RMS norm (SiLU gate, per `head_dim` columns) quantized for
    `linear` with the unquantized rows, when `linear` needs them and takes
    NVFP4 now; None otherwise (the caller runs its plain norm)."""
    if (
        _dual_consumer([linear]) is None
        or not _consumer_supported(x, weight, linear)
        or z.shape != x.shape
        or z.stride(-1) != 1
        or head_dim % 16
        or head_dim & (head_dim - 1)
        or weight.numel() != (x.shape[-1] if weight_per_head else head_dim)
    ):
        return None
    q, block_scale, y = torch.ops.vllm.gated_rms_norm_nvfp4_dual(
        x,
        z,
        weight,
        eps,
        head_dim,
        linear.input_global_scale_inv,
        norm_before_gate,
        weight_per_head,
        round_normed,
    )
    return QuantizedActivation(
        data=q,
        scale=block_scale,
        orig_dtype=x.dtype,
        orig_shape=x.shape,
        quant_key=kNvfp4Dynamic,
        unquantized=y,
    )


def unquantized(x: "torch.Tensor | QuantizedActivation") -> torch.Tensor:
    """The 16-bit activation of a dual producer output, or x itself."""
    if isinstance(x, QuantizedActivation):
        assert x.unquantized is not None
        return x.unquantized
    return x


def for_consumer(
    x: "torch.Tensor | QuantizedActivation", linear: torch.nn.Module
) -> "torch.Tensor | QuantizedActivation":
    """What `linear` reads from a dual producer output: the NVFP4 input when it
    needs the unquantized rows and takes NVFP4 now, else the 16-bit rows."""
    if isinstance(x, QuantizedActivation) and _dual_consumer([linear]) is None:
        return unquantized(x)
    return x
