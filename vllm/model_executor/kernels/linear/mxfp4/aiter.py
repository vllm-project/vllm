# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

import vllm.envs as envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import (
    quant_dequant_mxfp4,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kMxfp4Dynamic,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_quark
from vllm.utils.torch_utils import direct_register_custom_op

from .base import MxFp4LinearKernel, MxFp4LinearLayerConfig

logger = init_logger(__name__)


_ASM_FP4_SCALE_ROW_MULTIPLE = 32
_ASM_FP4_SCALE_COL_MULTIPLE = 8


def _asm_fp4_scale_swizzle_supported(weight_scale: torch.Tensor) -> bool:
    # The ASM swizzle reshapes weight_scale into a fixed tile layout, requiring
    # scale rows divisible by 32 and scale columns divisible by 8
    if weight_scale.ndim != 2:
        return False
    sm, sn = weight_scale.shape
    return (
        sm % _ASM_FP4_SCALE_ROW_MULTIPLE == 0 and sn % _ASM_FP4_SCALE_COL_MULTIPLE == 0
    )


class AiterMxfp4LinearKernel(MxFp4LinearKernel):
    """AITER-based native MXFP4 GEMM kernel for ROCm."""

    backend = "aiter"

    def __init__(self, config: MxFp4LinearLayerConfig) -> None:
        super().__init__(config)
        self.asm_gemm_supported = rocm_aiter_ops.is_asm_fp4_gemm_supported()
        self.use_asm_gemm = False
        self.is_hadamard_fused = False
        self.out_dtype = torch.get_default_dtype()

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.supports_mx():
            return False, "current platform does not support native MXFP4 computation"

        from vllm._aiter_ops import is_aiter_found_and_supported
        from vllm.model_executor.kernels.linear import _get_linear_backend

        linear_backend = _get_linear_backend(quantization="mxfp4")

        if (
            current_platform.is_rocm()
            and current_platform.supports_mx()
            and "AiterMxfp4LinearKernel" not in envs.VLLM_DISABLED_KERNELS
            and linear_backend == "auto"
            and not is_aiter_found_and_supported()
        ):
            logger.warning_once(
                "This platform supports native MXFP4 W4A4 MOE "
                "computation via AITER MOE backend, but AITER is not "
                "found or not supported. Consider installing AITER: "
                "https://github.com/ROCm/aiter."
            )

        if is_aiter_found_and_supported():
            return True, None
        return False, "AITER not found or not supported on the current platform"

    @classmethod
    def can_implement(cls, config: MxFp4LinearLayerConfig) -> tuple[bool, str | None]:
        if config.activation_quant_key != kMxfp4Dynamic:
            return False, "only supports MXFP4 dynamic activation"
        return True, None

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Use preshuffled ASM (P) and Triton (D) GEMM when tuned in aiter.
        # gemm_a4w4 picks its kernel by M (ROCm/aiter#8901), so batch
        # invariance stays on the Triton GEMM until it can be told not to.
        if self.asm_gemm_supported and not envs.VLLM_BATCH_INVARIANT:
            n, k_bytes = layer.weight.shape
            self.use_asm_gemm = rocm_aiter_ops.is_asm_fp4_gemm_tuned(
                n, k_bytes
            ) and rocm_aiter_ops.is_triton_gemm_afp4wfp4_presh_ws_tuned(n, k_bytes)

        if self.use_asm_gemm and not _asm_fp4_scale_swizzle_supported(
            layer.weight_scale.data
        ):
            logger.warning_once(
                "AITER ASM FP4 GEMM requires weight_scale dims divisible by "
                "(%d, %d), but this layer has weight_scale shape %s. Falling "
                "back to the AITER Triton FP4 GEMM for this layer.",
                _ASM_FP4_SCALE_ROW_MULTIPLE,
                _ASM_FP4_SCALE_COL_MULTIPLE,
                tuple(layer.weight_scale.data.shape),
            )
            self.use_asm_gemm = False

        if self.use_asm_gemm:
            from aiter.ops.shuffle import shuffle_weight

            weight_scale = layer.weight_scale.data
            sm, sn = weight_scale.shape
            weight_scale = weight_scale.view(sm // 32, 2, 16, sn // 8, 2, 4, 1)
            weight_scale = weight_scale.permute(0, 3, 5, 2, 4, 1, 6).contiguous()
            weight_scale = weight_scale.view(sm, sn)
            replace_parameter(layer, "weight_scale", weight_scale)

            replace_parameter(
                layer, "weight", shuffle_weight(layer.weight.data, layout=(16, 16))
            )
        else:
            replace_parameter(
                layer, "weight_scale", layer.weight_scale.data.T.contiguous()
            )

    def fuse_input_hadamard(self, size: int) -> bool:
        # Only the HIP activation quant of the ASM path rotates, in 32-blocks.
        self.is_hadamard_fused = self.use_asm_gemm and size == 32
        return self.is_hadamard_fused

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        y = rocm_aiter_ops.mxfp4_gemm_dynamic_quant(
            x,
            layer.weight,
            layer.weight_scale,
            self.use_asm_gemm,
            self.out_dtype,
            hadamard_rotate=self.is_hadamard_fused,
        )
        if bias is not None:
            y = y + bias
        return y


def _aiter_mxfp4_w4a16(
    x: torch.Tensor,
    packed: torch.Tensor,
    scales: torch.Tensor,
) -> torch.Tensor:
    from aiter.ops.flydsl import PreparedMXFP4Weight, flydsl_gemm_mxfp4_w4a16

    weight = PreparedMXFP4Weight.from_packed(packed, scales)
    return flydsl_gemm_mxfp4_w4a16(x, weight)


def _aiter_mxfp4_w4a16_fake(
    x: torch.Tensor,
    packed: torch.Tensor,
    scales: torch.Tensor,
) -> torch.Tensor:
    return x.new_empty((x.shape[0], scales.shape[1]))


direct_register_custom_op(
    op_name="aiter_mxfp4_w4a16",
    op_func=_aiter_mxfp4_w4a16,
    fake_impl=_aiter_mxfp4_w4a16_fake,
)


class AiterW4A16MxFp4LinearKernel(MxFp4LinearKernel):
    """Fuse MXFP4 weight dequantization with BF16 GEMM on gfx1151."""

    backend = "aiter"

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_rocm():
            return False, "requires ROCm"
        from vllm.config import get_current_vllm_config_or_none
        from vllm.model_executor.kernels.linear import _get_linear_backend
        from vllm.platforms.rocm import on_gfx1151

        if not on_gfx1151():
            return False, "requires gfx1151"
        if not rocm_aiter_ops.is_rdna_linear_enabled() and (
            _get_linear_backend(quantization="mxfp4") != "aiter"
        ):
            return False, "AITER linear is disabled"
        config = get_current_vllm_config_or_none()
        model_config = config.model_config if config is not None else None
        if model_config is not None and model_config.dtype != torch.bfloat16:
            return False, "requires BF16 model dtype"

        try:
            from aiter.ops.flydsl import PreparedMXFP4Weight
        except ImportError as error:
            return False, f"AITER FlyDSL MXFP4 W4A16 unavailable: {error}"

        if not hasattr(PreparedMXFP4Weight, "from_packed"):
            return False, "requires AITER PreparedMXFP4Weight.from_packed"
        return True, None

    @classmethod
    def can_implement(cls, config: MxFp4LinearLayerConfig) -> tuple[bool, str | None]:
        if config.activation_quant_key not in (None, kMxfp4Dynamic):
            return False, "requires unquantized or dynamic MXFP4 activations"
        if config.activation_quant_key == kMxfp4Dynamic and not has_quark():
            return False, "amd-quark is required for MXFP4 activation QDQ"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from aiter.ops.flydsl import prepare_gemm_mxfp4_w4a16_weight

        prepared = prepare_gemm_mxfp4_w4a16_weight(
            layer.weight.data, layer.weight_scale.data
        )
        replace_parameter(layer, "weight", prepared.packed)
        replace_parameter(layer, "weight_scale", prepared.scales)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_2d = x.reshape(-1, x.shape[-1]).contiguous()
        if self.config.activation_quant_key == kMxfp4Dynamic:
            x_2d = quant_dequant_mxfp4(x_2d)
        out = torch.ops.vllm.aiter_mxfp4_w4a16(x_2d, layer.weight, layer.weight_scale)
        if bias is not None:
            out = out + bias
        return out.reshape(*x.shape[:-1], out.shape[-1])
