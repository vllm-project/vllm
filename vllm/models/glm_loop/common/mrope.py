# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared MRoPE helper for text-only GLM-5.4 entry points."""

from typing import TYPE_CHECKING

import torch

from vllm.model_executor.models.interfaces import SupportsMRoPE

if TYPE_CHECKING:
    from vllm.multimodal.inputs import MultiModalFeatureSpec


class GlmLoopTextMRoPE(SupportsMRoPE):
    """Text-only GLM-5.4: all three MRoPE axes are the token index."""

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list["MultiModalFeatureSpec"],
    ) -> tuple[torch.Tensor, int]:
        assert not mm_features, "GLM Loop text models do not encode images"
        positions = torch.arange(len(input_tokens), dtype=torch.long)
        return positions.repeat(3, 1), 0
