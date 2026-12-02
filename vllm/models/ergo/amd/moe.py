# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
    AiterMxfp4Experts,
)
from vllm.model_executor.layers.fused_moe.modular_kernel import FusedMoEExperts

from ..nvidia.moe import ErgoMoE as _ErgoMoE


class ErgoMoE(_ErgoMoE):
    def _supports_experts(self, experts: FusedMoEExperts) -> bool:
        if isinstance(experts, AiterMxfp4Experts):
            if self.tp_experts:
                raise NotImplementedError(
                    "Ergo's AITER MXFP4 experts must use expert parallelism "
                    "when serving on multiple ranks."
                )
            return True
        return super()._supports_experts(experts)

    @property
    def _expert_slot_map(self) -> torch.Tensor | None:
        # AITER's kernel consumes a mask. The norm takes rank-local slot IDs.
        return self.experts.routed_experts._expert_map
