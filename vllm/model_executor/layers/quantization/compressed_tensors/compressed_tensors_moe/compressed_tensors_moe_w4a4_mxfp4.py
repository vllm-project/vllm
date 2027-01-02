# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm import envs
from vllm.model_executor.layers.fused_moe.oracle.base import moe_activation_override
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    select_mxfp4_moe_backend,
)
from vllm.model_executor.layers.quantization.mxfp4 import PackedMxfp4MoEMethod
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    kFp8Dynamic128Sym,
    kMxfp4Dynamic,
)


class CompressedTensorsW4A4Mxfp4MoEMethod(PackedMxfp4MoEMethod):
    """Packed MXFP4 checkpoints with optional MXFP4 activations."""

    def _select_backend(
        self,
    ) -> tuple[Mxfp4MoeBackend, type[mk.FusedMoEExperts] | None]:
        if (
            self.moe.moe_backend == "deep_gemm"
            and self.activation_key == kMxfp4Dynamic
            and not envs.VLLM_STRICT_QUANT_SCHEME
            and not moe_activation_override()[1]
        ):
            # An explicit DeepGEMM choice used its native block FP8 on main.
            return select_mxfp4_moe_backend(self.moe, activation_key=kFp8Dynamic128Sym)
        return super()._select_backend()
