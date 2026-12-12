# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Zentorch dynamic-symmetric W8A8 int8 linear kernel for AMD Zen CPUs.

Selected by `choose_scaled_mm_linear_kernel` ahead of the generic
oneDNN-backed `CPUInt8LinearKernel`. When `is_supported` or
`can_implement` rejects a layer, the selector falls through to the next
kernel in `_POSSIBLE_INT8_KERNELS[PlatformEnum.CPU]`.

The int8 weight is prepacked into ZenDNN's blocked layout at load time, so the
matmul does not reorder it on every call. `VLLM_ZENTORCH_WEIGHT_PREPACK=0`
keeps the plain `[N, K]` weight.
"""

import torch

from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.zentorch_utils import (
    has_zentorch_op,
    zentorch_layer_is_reloading,
    zentorch_weight_prepack_enabled,
)
from vllm.model_executor.layers.quantization.utils import replace_parameter
from vllm.platforms import current_platform

from .base import (
    Int8LinearKernel,
    Int8LinearLayerConfig,
)

logger = init_logger(__name__)


class ZentorchInt8LinearKernel(Int8LinearKernel):
    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_cpu():
            return False, "requires CPU."
        if not current_platform.is_zen_cpu():
            return False, "requires AMD Zen CPU."
        if not has_zentorch_op(["zentorch_dynamic_qlinear"]):
            return (
                False,
                "torch.ops.zentorch.zentorch_dynamic_qlinear is not registered.",
            )
        return True, None

    @classmethod
    def can_implement(cls, c: Int8LinearLayerConfig) -> tuple[bool, str | None]:
        if c.is_static_input_scheme:
            return False, "requires dynamic activation quantization."
        if not c.input_symmetric:
            return False, "requires symmetric activation quantization."
        if not c.is_channelwise:
            return False, "requires per-channel weight quantization."
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        """Prepare weights for `zentorch_dynamic_qlinear`.

        Keeps weight in [N, K] layout (int8, contiguous) and the per-channel
        weight scale as fp32 with shape `(N,)`. The weight is then prepacked
        into ZenDNN's blocked layout unless `VLLM_ZENTORCH_WEIGHT_PREPACK=0`.
        """
        if getattr(layer, "_zentorch_weight_prepacked", False) and (
            zentorch_layer_is_reloading(layer)
        ):
            raise RuntimeError(
                "Layerwise reload is not supported for a zentorch-prepacked "
                "W8A8 weight. Set VLLM_ZENTORCH_WEIGHT_PREPACK=0 before "
                "loading the model to reload its weights."
            )
        w_q_name, w_s_name, _, _, _ = self.layer_param_names
        weight = getattr(layer, w_q_name)
        n = weight.shape[0]
        replace_parameter(
            layer,
            w_q_name,
            torch.nn.Parameter(weight.data.contiguous(), requires_grad=False),
        )

        weight_scale = getattr(layer, w_s_name)
        ws = weight_scale.data
        if ws.dim() == 2 and ws.shape[-1] == 1:
            ws = ws.squeeze(-1)
        # Native dynamic quant emits f32 activation scales. An f32 weight
        # scale keeps them; bf16 forces a narrowing cast on every call.
        ws = ws.to(torch.float32).contiguous()
        assert ws.shape == (n,), (
            f"[zen_cpu] expected weight scale shape ({n},), got {tuple(ws.shape)}"
        )

        replace_parameter(
            layer,
            w_s_name,
            torch.nn.Parameter(ws, requires_grad=False),
        )

        prepacked = zentorch_weight_prepack_enabled(
            ["zentorch_weight_prepack_for_dynamic_qlinear"]
        )
        if prepacked:
            weight = getattr(layer, w_q_name)
            prepack = torch.ops.zentorch.zentorch_weight_prepack_for_dynamic_qlinear
            # Rebind `.data`: the blocked result is larger than its [N, K]
            # view, and `replace_parameter` would copy only that view.
            weight.data = prepack(
                weight.data,
                input_zero_points_defined=False,
                per_token_src_scale=True,
            )
        layer._zentorch_weight_prepacked = prepacked
        logger.info_once(
            "[zen_cpu] Using zentorch_dynamic_qlinear for W8A8 "
            "(dynamic-symmetric, weight_prepacked=%s)",
            prepacked,
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w_q_name, w_s_name, _, _, _ = self.layer_param_names
        extra = (
            {"is_weight_prepacked": True}
            if getattr(layer, "_zentorch_weight_prepacked", False)
            else {}
        )
        return torch.ops.zentorch.zentorch_dynamic_qlinear(
            # The op rejects a non-contiguous input.
            x.contiguous(),
            getattr(layer, w_q_name),
            getattr(layer, w_s_name),
            bias,
            zentorch_op_name="zentorch::zentorch_dynamic_qlinear",
            **extra,
        )
