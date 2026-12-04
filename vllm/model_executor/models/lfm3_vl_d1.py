# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LiquidAI d1 decision models on the LFM3-VL backbone."""

from vllm.v1.worker.gpu.model_states.prefix_lm import PrefixLMModelState

from .lfm3_vl import Lfm3VlForConditionalGeneration


class Lfm3VlD1ModelState(PrefixLMModelState):
    ranges_with_media = True
    question_sets = True


class Lfm3VlForD1Decision(Lfm3VlForConditionalGeneration):
    @staticmethod
    def get_model_state_cls() -> type[Lfm3VlD1ModelState]:
        return Lfm3VlD1ModelState
