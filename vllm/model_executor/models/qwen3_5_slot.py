# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen3.5 slot-readout model with a prefix/question PrefixLM mask."""

from .prefix_lm_utils import PrefixLMMixin
from .qwen3_5 import Qwen3_5ForConditionalGeneration


class Qwen3_5ForSlotDecision(PrefixLMMixin, Qwen3_5ForConditionalGeneration): ...
