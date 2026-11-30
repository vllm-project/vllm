# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from compressed_tensors.quantization import (
    QuantizationArgs,
    QuantizationStrategy,
)

from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.oracle.fp8 import (
    make_fp8_moe_quant_config,
    select_fp8_moe_backend,
)
from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe import (  # noqa E501
    CompressedTensorsMoEMethod,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Static128BlockSym,
)

from .compressed_tensors_moe_w8a8_fp8 import CompressedTensorsW8A8Fp8MoEMethod


class CompressedTensorsW8A16Fp8MoEMethod(CompressedTensorsW8A8Fp8MoEMethod):
    """Weight-only FP8 MoE (no input activation quantization).

    Only 128x128 block-quantized weights are supported.
    """

    def __init__(
        self,
        weight_quant: QuantizationArgs,
        moe: FusedMoEConfig,
    ):
        CompressedTensorsMoEMethod.__init__(self, moe)
        if weight_quant.strategy != QuantizationStrategy.BLOCK:
            raise ValueError(
                "Weight-only FP8 MoE only supports block-quantized weights, "
                f"got strategy={weight_quant.strategy}."
            )
        self.weight_quant = weight_quant
        self.input_quant = None
        self.weight_block_size = weight_quant.block_structure
        self.block_quant = True
        self.static_input_scales = False
        self.weight_quant_key = kFp8Static128BlockSym

        self.fp8_backend, self.experts_cls = select_fp8_moe_backend(
            config=self.moe,
            weight_key=self.weight_quant_key,
            activation_key=None,
        )

    def get_fused_moe_quant_config(self, layer: torch.nn.Module) -> FusedMoEQuantConfig:
        return make_fp8_moe_quant_config(
            fp8_backend=self.fp8_backend,
            w1_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            a1_scale=None,
            a2_scale=None,
            block_shape=self.weight_block_size,
            gemm1_alpha=getattr(layer, "swiglu_alpha", None),
            gemm1_beta=getattr(layer, "swiglu_beta", None),
            swiglu_limit=getattr(layer, "swiglu_limit", None),
            layer=layer,
        )
