# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3.5 slot-readout model with a prefix/question PrefixLM mask."""

from vllm.v1.worker.gpu.model_states.prefix_lm import PrefixLMModelState

from .qwen3_5 import Qwen3_5ForConditionalGeneration


class Qwen3_5SlotDecisionModelState(PrefixLMModelState):
    pass


class Qwen3_5ForSlotDecision(Qwen3_5ForConditionalGeneration):
    @staticmethod
    def get_model_state_cls() -> type[Qwen3_5SlotDecisionModelState]:
        return Qwen3_5SlotDecisionModelState
