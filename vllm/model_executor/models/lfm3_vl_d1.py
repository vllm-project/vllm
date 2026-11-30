# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""LiquidAI d1 decision models on the LFM3-VL backbone."""

from .lfm3_vl import Lfm3VlForConditionalGeneration


class Lfm3VlForD1Decision(Lfm3VlForConditionalGeneration):
    pass
