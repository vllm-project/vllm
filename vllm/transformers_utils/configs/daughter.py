# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from huggingface_hub.dataclasses import strict
from transformers.configuration_utils import PreTrainedConfig


@strict
class DaughterConfig(PreTrainedConfig):
    model_type = "daughter"

    vocab_size: int = 384
    hidden_size: int = 128
    num_hidden_layers: int = 2
    num_attention_heads: int = 2
    head_dim: int = 128
    max_position_embeddings: int = 128
    tie_word_embeddings: bool = False
