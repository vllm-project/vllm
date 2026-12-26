# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp4Dynamic
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.utils.import_utils import has_quark
from vllm.utils.torch_utils import direct_register_custom_op

from .base import MxFp4LinearKernel, MxFp4LinearLayerConfig
from .emulation import EmulationMxfp4LinearKernel

logger = init_logger(__name__)


def _gfx942_mxfp4_linear_impl(
    x: torch.Tensor, weight: torch.Tensor, out_features: int
) -> torch.Tensor:
    from aiter.ops.asm.gemm_a16w4_mxfp4 import gemm_a16w4_mxfp4

    return gemm_a16w4_mxfp4(x, weight, out_features)


def _gfx942_mxfp4_linear_fake(
    x: torch.Tensor, weight: torch.Tensor, out_features: int
) -> torch.Tensor:
    return torch.empty((x.shape[0], out_features), dtype=x.dtype, device=x.device)


direct_register_custom_op(
    op_name="gfx942_mxfp4_linear",
    op_func=_gfx942_mxfp4_linear_impl,
    mutates_args=[],
    fake_impl=_gfx942_mxfp4_linear_fake,
)


class AiterGfx942Mxfp4LinearKernel(MxFp4LinearKernel):
    backend = "aiter"

    def __init__(self, config: MxFp4LinearLayerConfig) -> None:
        super().__init__(config)
        self.fallback = EmulationMxfp4LinearKernel(config)
        self.packed_out_features = 0

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_rocm():
            return False, "only targets ROCm"
        from vllm._aiter_ops import is_aiter_found_and_supported
        from vllm.platforms.rocm import on_gfx942

        if not on_gfx942():
            return False, "requires gfx942"
        if not is_aiter_found_and_supported():
            return False, "AITER not found or not supported on the current platform"
        try:
            import aiter.ops.asm.gemm_a16w4_mxfp4  # noqa: F401
        except ImportError:
            return False, "this AITER has no gemm_a16w4_mxfp4"
        return True, None

    @classmethod
    def can_implement(cls, config: MxFp4LinearLayerConfig) -> tuple[bool, str | None]:
        if config.activation_quant_key != kMxfp4Dynamic:
            return False, "only supports MXFP4 dynamic activation"
        if not has_quark():
            return False, "amd-quark package not available (needed for other shapes)"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        from aiter.ops.asm.gemm_a16w4_mxfp4 import (
            gemm_a16w4_mxfp4_pack,
            gemm_a16w4_mxfp4_supports,
        )

        weight, scale = layer.weight.data, layer.weight_scale.data
        n, k = weight.shape[0], weight.shape[1] * 2
        self.packed_out_features = n if gemm_a16w4_mxfp4_supports(n, k) else 0
        if not self.packed_out_features:
            logger.warning_once(
                "No native MXFP4 kernel for a weight of shape (%d, %d) on this "
                "gfx942 device; using EmulationMxfp4LinearKernel for it.",
                n,
                k,
            )
            self.fallback.process_weights_after_loading(layer)
            return
        replace_parameter(layer, "weight", gemm_a16w4_mxfp4_pack(weight, scale))
        replace_parameter(layer, "weight_scale", scale.new_empty(0))

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self.packed_out_features:
            return self.fallback.apply_weights(layer, x, bias)
        if x.dtype != torch.bfloat16:
            raise ValueError(f"expected a bfloat16 activation, got {x.dtype}")
        y = torch.ops.vllm.gfx942_mxfp4_linear(
            x.reshape(-1, x.shape[-1]), layer.weight, self.packed_out_features
        )
        y = y.view(*x.shape[:-1], y.shape[-1])
        return y if bias is None else y + bias
