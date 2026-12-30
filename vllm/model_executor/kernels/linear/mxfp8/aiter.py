# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    as_quantized_activation,
)
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    MXFP8_BLOCK_SIZE,
    MXFP8_SCALE_DTYPE,
    mxfp8_e4m3_quantize,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp8Dynamic,
    kMxfp8Static,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform

from .emulation import EmulationMxfp8LinearKernel
from .Mxfp8LinearKernel import Mxfp8LinearKernel, Mxfp8LinearLayerConfig

logger = init_logger(__name__)


class AiterFlyDSLMxfp8LinearKernel(Mxfp8LinearKernel):
    """MXFP8 linear on AITER's tuned FlyDSL GEMM (gfx950).

    Weights are (16, 16)-preshuffled once at load; activation and weight
    scales stay row-major E8M0, [M, K / 32] and [N, K / 32]. Activations are
    MXFP8-quantized here, or arrive pre-quantized as a `QuantizedActivation`
    with the same row-major scales.
    """

    backend = "aiter"

    supports_pre_processed_weights = True

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_rocm():
            return False, "AITER is only supported on ROCm"
        if not current_platform.supports_mx():
            return False, "native MX requires CDNA4 (gfx95x)"
        if envs.VLLM_BATCH_INVARIANT:
            return False, "tuned buckets use split K; not batch invariant"
        if not rocm_aiter_ops.is_linear_enabled():
            return False, "AITER linear is disabled or not supported"
        return True, None

    @classmethod
    def can_implement(cls, config: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        N, K = config.weight_shape
        if config.bmm_batch_size is not None:
            return False, "batched MXFP8 GEMM is not supported"
        # The FlyDSL GEMM writes bf16 only.
        if torch.get_default_dtype() != torch.bfloat16:
            return False, "requires a bf16 model"
        if not rocm_aiter_ops.is_mxfp8_bpreshuffle_gemm_tuned(N, K):
            return False, f"AITER has no tuned MXFP8 config for N={N}, K={K}"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = layer.weight.data
        N, K = weight.shape
        weight_scale = layer.weight_scale.data[:N, : K // MXFP8_BLOCK_SIZE]
        replace_parameter(
            layer, "weight", rocm_aiter_ops.shuffle_weight(weight.contiguous())
        )
        replace_parameter(
            layer,
            "weight_scale",
            weight_scale.contiguous().view(torch.float8_e8m0fnu),
        )

    def input_quant_key(self) -> QuantKey:
        # Row-major [M, K // 32] E8M0 scales, as RocmDotScaledMxfp8LinearKernel
        # reads them (FlashInfer's are swizzled under the same key).
        return kMxfp8Dynamic

    @staticmethod
    def supports_quantized_input(layer: torch.nn.Module) -> bool:
        """Whether `apply_weights` reads a `QuantizedActivation` for `layer`
        as is; always, since the weight stays fp8."""
        return True

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | QuantizedActivation,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        qa = as_quantized_activation(x, self.input_quant_key())
        if qa is not None:
            out_dtype, in_shape = qa.orig_dtype, qa.orig_shape
            x_q, x_scale = qa.data.reshape(-1, in_shape[-1]), qa.scale
        else:
            assert isinstance(x, torch.Tensor)
            out_dtype, in_shape = x.dtype, x.shape
            x_q, x_scale = mxfp8_e4m3_quantize(x.reshape(-1, in_shape[-1]))
        # AITER only takes its MXFP8 path for [M, K / 32] E8M0 scales.
        assert x_scale.shape == (x_q.shape[0], x_q.shape[1] // MXFP8_BLOCK_SIZE), (
            f"MXFP8 activation scale {tuple(x_scale.shape)} for {tuple(x_q.shape)}"
        )
        out = rocm_aiter_ops.gemm_a8w8_blockscale_bpreshuffle(
            x_q,
            layer.weight,
            x_scale.view(torch.float8_e8m0fnu),
            layer.weight_scale,
            out_dtype,
        )
        out = out.reshape(*in_shape[:-1], layer.weight.shape[0])
        if bias is not None:
            out = out + bias
        return out


def row_major_weight(layer: torch.nn.Module) -> torch.Tensor:
    """`layer`'s fp8 weight as row-major [N, K], for code that reads MXFP8
    linear weights directly: a copy without the (16, 16) shuffle when
    `AiterFlyDSLMxfp8LinearKernel` runs the layer, else the weight itself."""
    # Quark keeps the kernel on the layer's scheme, ModelOpt on the method.
    kernel = getattr(getattr(layer, "scheme", None), "ocp_mx_linear", None)
    if kernel is None:
        kernel = getattr(getattr(layer, "quant_method", None), "kernel", None)
    w = layer.weight.data
    if not isinstance(kernel, AiterFlyDSLMxfp8LinearKernel):
        return w
    # Inverse of aiter's shuffle_weight(layout=(16, 16)) on 1-byte elements:
    # [N/16, 16, K/32, 2, 16] was stored as [N/16, K/32, 2, 16, 16].
    n, k = w.shape
    return w.view(n // 16, k // 32, 2, 16, 16).permute(0, 3, 1, 2, 4).reshape(n, k)


def _aiter_backend_forced() -> bool:
    """Whether `--linear-backend` explicitly requests AITER for MXFP8."""
    from vllm.model_executor.kernels.linear import _get_linear_backend

    return _get_linear_backend(quantization="mxfp8") == "aiter"


def _monokernel_enabled() -> bool:
    """Whether `--monokernel` is on; DSV4.1's reads 32x32 block scales."""
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    return config is not None and config.kernel_config.monokernel


def _sharded_experts() -> bool:
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    if config is None:
        return False
    parallel = config.parallel_config
    ranks = parallel.data_parallel_size * parallel.prefill_context_parallel_size
    return ranks * parallel.tensor_parallel_size > 1


class AiterAsmMxfp8LinearKernel(Mxfp8LinearKernel):
    """MXFP8 weights times BF16 activations on aiter's precompiled `gemm_w8a16`
    (gfx942), for the shapes it has. The weight stays MXFP8 in memory. A weight the
    kernels cannot hold is dequantized at load, as by the emulation kernel.
    """

    backend = "aiter"

    def __init__(self, config: Mxfp8LinearLayerConfig) -> None:
        super().__init__(config)
        self.fallback = EmulationMxfp8LinearKernel(config)

    @classmethod
    def executed_activation_key(
        cls, activation_quant_key: QuantKey | None
    ) -> QuantKey | None:
        return None

    @classmethod
    def _supports_quant_scheme(
        cls, weight_key: QuantKey | None, activation_key: QuantKey | None
    ) -> bool:
        return weight_key == kMxfp8Static and activation_key in (None, kMxfp8Dynamic)

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_rocm():
            return False, "AITER is only supported on ROCm"
        if envs.VLLM_BATCH_INVARIANT:
            return False, "the order of the sums depends on the batch"
        if not rocm_aiter_ops.is_linear_enabled():
            return False, "AITER linear is disabled or not supported"
        return True, None

    @classmethod
    def can_implement(cls, config: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        if config.bmm_batch_size is not None:
            return False, "batched MXFP8 GEMM is not supported"
        if _monokernel_enabled():
            return False, "--monokernel makes its own copies of the weights"
        try:
            from aiter.ops.asm.gemm_w8a16 import gemm_w8a16_supports
        except ImportError:
            return False, "installed aiter has no gemm_w8a16 kernels"
        N, K = config.weight_shape
        if not gemm_w8a16_supports(N, K):
            return False, f"AITER has no gemm_w8a16 kernels for N={N}, K={K}"
        from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import _is_mi300x

        if not _aiter_backend_forced() and (not _is_mi300x() or _sharded_experts()):
            return False, "measured on MI300X with unsharded experts only"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = layer.weight.data.contiguous()
        N, K = weight.shape
        scale = layer.weight_scale.data[:N, : K // MXFP8_BLOCK_SIZE].contiguous()
        blocks = scale.view(torch.uint8).view(-1, MXFP8_BLOCK_SIZE, scale.shape[1])
        fits = (blocks == blocks[:, :1]) & (blocks >= 16) & (blocks <= 134)
        nan = (weight.view(torch.uint8) & 127) == 127
        if nan.any() or not fits.all():
            logger.warning_once(
                "MXFP8 weights are out of range for aiter's gemm_w8a16; "
                "dequantizing these layers."
            )
            return self.fallback.process_weights_after_loading(layer)
        replace_parameter(layer, "weight", weight)
        replace_parameter(layer, "weight_scale", scale)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if layer.weight.element_size() != 1 or x.dtype != torch.bfloat16:
            return self.fallback.apply_weights(layer, x, bias)
        from aiter.ops.asm.gemm_w8a16 import gemm_w8a16

        rows = x.reshape(-1, x.shape[-1]).contiguous()
        out = gemm_w8a16(rows, layer.weight, layer.weight_scale)
        out = out.view(*x.shape[:-1], out.shape[-1])
        return out if bias is None else out + bias


class AiterTritonMxfp8LinearKernel(Mxfp8LinearKernel):
    """AITER Triton MXFP8 GEMM on ROCm."""

    backend = "aiter"

    supports_pre_processed_weights = True

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_rocm():
            return False, "AITER is only supported on ROCm"

        if not current_platform.supports_mx():
            return False, "requires platform with MX support"

        if envs.VLLM_BATCH_INVARIANT:
            return False, "tuned buckets use split K; not batch invariant"

        if rocm_aiter_ops.is_linear_enabled():
            return True, None
        return False, "AITER not found or not supported on the current platform"

    @classmethod
    def can_implement(cls, config: Mxfp8LinearLayerConfig) -> tuple[bool, str | None]:
        N, K = config.weight_shape
        if config.bmm_batch_size is not None:
            return False, "batched MXFP8 GEMM is not supported"
        if K % MXFP8_BLOCK_SIZE != 0:
            return False, f"K={K} is not a multiple of {MXFP8_BLOCK_SIZE}"
        if _monokernel_enabled():
            return False, "--monokernel reads the 32x32 block scales"
        if rocm_aiter_ops.is_triton_gemm_afp8wfp8_tuned(N, K):
            return True, None
        # Untuned shapes are slower than native, so take them only when forced.
        if not _aiter_backend_forced():
            return False, f"AITER has no tuned MXFP8 config for N={N}, K={K}"
        logger.info_once(
            "--linear-backend=aiter: MXFP8 shapes without a tuned AITER config "
            "use AITER's default tile, which is slower than the native kernel."
        )
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = layer.weight.data
        N, K = weight.shape
        scale_k = K // MXFP8_BLOCK_SIZE
        weight_scale = layer.weight_scale.data[:N, :scale_k]

        replace_parameter(layer, "weight", weight.contiguous())
        replace_parameter(layer, "weight_scale", weight_scale.contiguous())

    def input_quant_key(self) -> QuantKey:
        # Row-major [M, K // 32] E8M0 scales, as RocmDotScaledMxfp8LinearKernel
        # reads them (FlashInfer's are swizzled under the same key).
        return kMxfp8Dynamic

    @staticmethod
    def supports_quantized_input(layer: torch.nn.Module) -> bool:
        """Whether `apply_weights` reads a `QuantizedActivation` for `layer`
        as is; always, since the weight stays fp8."""
        return True

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | QuantizedActivation,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if layer.weight_scale.dtype != MXFP8_SCALE_DTYPE:
            raise ValueError(
                f"Expected {MXFP8_SCALE_DTYPE} weight_scale, got "
                f"{layer.weight_scale.dtype}."
            )
        qa = as_quantized_activation(x, self.input_quant_key())
        if qa is not None:
            out_dtype, in_shape = qa.orig_dtype, qa.orig_shape
            x_q, x_scale = qa.data.reshape(-1, in_shape[-1]), qa.scale
        else:
            assert isinstance(x, torch.Tensor)
            out_dtype, in_shape = x.dtype, x.shape
            x_q, x_scale = mxfp8_e4m3_quantize(x.reshape(-1, in_shape[-1]))
        out = rocm_aiter_ops.triton_mxfp8_gemm(
            x_q, x_scale, layer.weight, layer.weight_scale, out_dtype
        )
        out = out.reshape(*in_shape[:-1], layer.weight.shape[0])
        if bias is not None:
            out = out + bias
        return out
