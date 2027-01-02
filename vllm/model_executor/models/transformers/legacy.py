# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

# Copyright 2024 The vLLM team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Transformers modeling backend mixin for legacy models."""

from typing import TYPE_CHECKING

from torch import nn

from vllm.model_executor.models.utils import WeightsMapper

from .base import Base

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class LegacyMixin(Base):
    def __init__(self, *, vllm_config: "VllmConfig", prefix: str = ""):
        super().__init__(vllm_config=vllm_config, prefix=prefix)

        self.hf_to_vllm_mapper |= WeightsMapper(
            # Drop unsupported/unwanted output embeddings layers.
            orig_to_new_prefix={
                "model.lm_head.": None,
                "model.predictions.": None,
                "model.qa_outputs.": None,
                "model.embeddings_project.": None,
                "model.discriminator_predictions.": None,
            },
            orig_to_new_substr={
                # Some encoder models have the position_ids buffer in the checkpoint.
                # vLLM always passes position_ids as an argument, so drop the buffer.
                "position_ids": None,
                # Some encoder models have the bias of the final classifier layer in
                # the checkpoint. vLLM does not use this bias, so drop it.
                "score.bias": None,
            },
        )

        # RoBERTa-like models reserve the positions up to `padding_idx` for padding,
        # so they index their position embeddings from `padding_idx + 1`.
        # Vocab embeddings were replaced, and an embedding with fewer rows than
        # positions holds something else, such as segments.
        num_positions = getattr(self.text_config, "max_position_embeddings", 0)
        for module in self.model.modules():
            if (
                type(module) is nn.Embedding
                and module.padding_idx is not None
                and module.num_embeddings >= num_positions
            ):
                # Offset inside the compiled model so that its input stays the runner's
                # buffer, as CUDA graphs replay their capture-time input addresses
                module.register_forward_pre_hook(
                    lambda module, args: args[0] + module.padding_idx + 1
                )
