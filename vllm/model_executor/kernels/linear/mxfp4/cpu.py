# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
import torch.nn.functional as F

from vllm import _cpu_ops as ops
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    QuantKey,
    kMxfp4Dynamic,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.platforms.interface import CpuArchEnum

from .base import MxFp4LinearKernel, MxFp4LinearLayerConfig

# AMX kernel tiles N in blocks of 32.
_BLOCK_N = 32


class CPUMxFp4LinearKernel(MxFp4LinearKernel):
    """MXFP4 W4A16 GEMM via AMX BRGEMM on CPU."""

    @classmethod
    def is_supported(
        cls, compute_capability: int | None = None
    ) -> tuple[bool, str | None]:
        if not current_platform.is_cpu():
            return False, "requires CPU platform."
        if current_platform.get_cpu_architecture() != CpuArchEnum.X86:
            return False, "requires x86 CPU."
        if not torch.cpu._is_amx_tile_supported():
            return False, "requires AMX tile support (Sapphire Rapids or newer)."
        if not ops._supports_cpu_mxfp4_w4a16:
            return False, "mxfp4_scaled_mm_cpu op not available."
        return True, None

    @classmethod
    def executed_activation_key(
        cls, activation_quant_key: QuantKey | None
    ) -> QuantKey | None:
        return None

    @classmethod
    def can_implement(cls, config: MxFp4LinearLayerConfig) -> tuple[bool, str | None]:
        if config.activation_quant_key not in (None, kMxfp4Dynamic):
            return False, "only supports MXFP4 dynamic or unquantized activations"
        return True, None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # mxfp4_scaled_mm_cpu takes bf16/fp16 input only.
        params_dtype = getattr(layer, "params_dtype", None)
        if params_dtype is not None and params_dtype not in (
            torch.bfloat16,
            torch.float16,
        ):
            raise ValueError(
                "CPU MXFP4 linear requires bfloat16/float16 activations, "
                f"got {params_dtype}."
            )
        # weight: [N, K // 2] packed fp4; weight_scale: [N, K // 32] E8M0.
        # Zero-pad N to the kernel tile; apply_weights slices the output back.
        pad = (0, 0, 0, -layer.weight.shape[0] % _BLOCK_N)
        weight = F.pad(layer.weight.data, pad)
        replace_parameter(layer, "weight", torch.ops._C.convert_weight_packed(weight))
        weight_scale = F.pad(layer.weight_scale.data.view(torch.uint8), pad)
        replace_parameter(
            layer, "weight_scale", torch.ops._C.convert_scale_packed(weight_scale)
        )
        # The kernel reads the bias as fp32. Layers with `skip_bias_add` return
        # the bias to the model instead, so keep their dtype.
        if getattr(layer, "bias", None) is not None and not getattr(
            layer, "skip_bias_add", False
        ):
            replace_parameter(layer, "bias", F.pad(layer.bias.data.float(), pad[2:]))

    def apply_weights(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x_2d = x.reshape(-1, x.shape[-1])
        out = torch.ops._C.mxfp4_scaled_mm_cpu(
            x_2d, layer.weight, layer.weight_scale, bias, True
        )
        out = out[:, : layer.output_size_per_partition].contiguous()
        return out.reshape(*x.shape[:-1], out.size(-1))
