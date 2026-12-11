# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3.5 slot-readout model with a prefix/question PrefixLM mask."""

from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

from .prefix_lm_utils import PrefixLMMixin
from .qwen3_5 import Qwen3_5ForConditionalGeneration


class Qwen3_5SlotDecisionModelState(PrefixLMMixin, MambaHybridModelState): ...


class Qwen3_5ForSlotDecision(Qwen3_5ForConditionalGeneration):
    @staticmethod
    def get_model_state_cls() -> type[Qwen3_5SlotDecisionModelState]:
        return Qwen3_5SlotDecisionModelState
