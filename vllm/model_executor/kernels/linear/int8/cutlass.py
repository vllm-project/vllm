# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    as_quantized_activation,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kInt8DynamicTokenSym,
)
from vllm.model_executor.layers.quantization.utils.w8a8_utils import (
    prepare_int8_scaled_mm_weights,
)
from vllm.platforms import current_platform

from .base import (
    Int8LinearKernel,
    Int8LinearLayerConfig,
)


class CutlassInt8LinearKernel(Int8LinearKernel):
    backend = "cutlass"

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_cuda():
            return False, "requires CUDA."
        # CUTLASS int8 w8a8 is only wired for SM < 100; the SM100/SM120
        # dispatchers pass a nullptr int8 func and the C++ hard-errors
        # ("Int8 not supported on SM<n>"). Decline so kernel selection can fall
        # back to the Triton int8 kernel on Blackwell. See #54311.
        if compute_capability is not None and compute_capability >= 100:
            return (
                False,
                (
                    "CUTLASS int8 w8a8 is not supported on SM100+ (Blackwell); "
                    "use the Triton int8 kernel."
                ),
            )
        return True, None

    @classmethod
    def can_implement(cls, c: Int8LinearLayerConfig) -> tuple[bool, str | None]:
        return True, None

    def input_quant_key(self) -> QuantKey | None:
        """Dynamic symmetric per-token INT8 activations can be quantized
        outside the kernel: cutlass_scaled_mm takes `(M, 1)` token scales
        directly without padding."""
        if not self.config.is_static_input_scheme and self.config.input_symmetric:
            return kInt8DynamicTokenSym
        return None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        prepare_int8_scaled_mm_weights(layer, self.config, self.layer_param_names)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | QuantizedActivation,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        w_q, w_s, i_s, i_zp, azp_adj = self._get_layer_params(layer)

        qa = as_quantized_activation(x, self.input_quant_key())
        if qa is None:
            assert isinstance(x, torch.Tensor)
            # ops.scaled_int8_quant supports both dynamic and static quant:
            # * dynamic, i_s is None and x_s computed from x.
            # * static, i_s is scalar and x_s is i_s.
            symmetric = azp_adj is None
            x_q, x_s, x_zp = ops.scaled_int8_quant(
                x.contiguous(), i_s, i_zp, symmetric=symmetric
            )
            out_dtype = x.dtype
            orig_shape = x.shape
        else:
            orig_shape = qa.orig_shape
            flat_qa = qa.flatten()
            x_q, x_s, x_zp = flat_qa.data, flat_qa.scale, None
            out_dtype = qa.orig_dtype

        if x_zp is not None:
            # Currently, static is always per-tensor and dynamic is per-token
            static = i_zp is not None
            azp = None if static else x_zp
            return ops.cutlass_scaled_mm_azp(
                x_q,
                w_q,
                scale_a=x_s,
                scale_b=w_s,
                out_dtype=out_dtype,
                azp_adj=azp_adj,
                azp=azp,
                bias=bias,
            )
        out = ops.cutlass_scaled_mm(
            x_q, w_q, scale_a=x_s, scale_b=w_s, out_dtype=out_dtype, bias=bias
        )
        return out.view(*orig_shape[:-1], out.shape[-1])
