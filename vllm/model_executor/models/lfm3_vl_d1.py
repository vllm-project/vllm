# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LiquidAI d1 decision models on the LFM3-VL backbone."""

from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

from .lfm3_vl import Lfm3VlForConditionalGeneration
from .prefix_lm_utils import PrefixLMMixin


class Lfm3VlD1ModelState(PrefixLMMixin, MambaHybridModelState):
    ranges_with_media = True
    question_sets = True


class Lfm3VlForD1Decision(Lfm3VlForConditionalGeneration):
    @staticmethod
    def get_model_state_cls() -> type[Lfm3VlD1ModelState]:
        return Lfm3VlD1ModelState
