# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gemma 4 slot-readout model with a PrefixLM mask on its full-attention layers."""

from vllm.config import VllmConfig
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

from .gemma4 import Gemma4Attention
from .gemma4_mm import Gemma4ForConditionalGeneration
from .prefix_lm_utils import PrefixLMMixin


class Gemma4SlotDecisionModelState(PrefixLMMixin, DefaultModelState):
    def get_additional_cg_support(self) -> tuple[AttentionCGSupport, str | None]:
        # A FULL graph applies no ranges, so only one-token decodes may run in one.
        return AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE, type(self).__name__


class Gemma4ForSlotDecision(Gemma4ForConditionalGeneration):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        for module in self.modules():
            if isinstance(module, Gemma4Attention) and not module.is_sliding:
                module.attn.doc_range_segments = True

    @staticmethod
    def get_model_state_cls() -> type[Gemma4SlotDecisionModelState]:
        return Gemma4SlotDecisionModelState

    def _clear_mm_prefix_for_full_attn_layers(self) -> None:
        """No-op: the model state never gives full-attention groups image ranges."""
