# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.config.kernel import FLASHINFER_MOE_EP_BACKENDS
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.quantization.mxfp4 import PackedMxfp4MoEMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp4Dynamic


class INCMxfp4MoEMethod(PackedMxfp4MoEMethod):
    """Packed MXFP4 MoE for AutoRound checkpoints."""

    def __init__(self, moe: FusedMoEConfig, *, act_bits: int):
        if moe.moe_backend in FLASHINFER_MOE_EP_BACKENDS:
            raise ValueError(
                f"moe_backend={moe.moe_backend!r} is not supported "
                "for AutoRound (INC) MXFP4 MoE checkpoints"
            )
        if act_bits != 4 and act_bits < 16:
            raise ValueError(
                "AutoRound MXFP4 MoE supports act_bits=4 (MXFP4) or >=16 "
                f"(unquantized), got act_bits={act_bits}"
            )
        activation_key = kMxfp4Dynamic if act_bits == 4 else None
        super().__init__(moe, activation_key=activation_key)
