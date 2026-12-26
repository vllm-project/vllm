# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Config for Param2-Embedding (`model_type: param2_embedding`).

The encoder takes the Llama fields; `latent_pooler` holds the pooling-head
settings and `matryoshka_dimensions` the supported embedding sizes.
Registered here so the model loads without `trust_remote_code`.
"""

from transformers import LlamaConfig


class Param2EmbeddingConfig(LlamaConfig):
    model_type = "param2_embedding"

    def __init__(
        self,
        latent_pooler: dict | None = None,
        matryoshka_dimensions: list[int] | None = None,
        embedding_attention: str = "bidirectional",
        is_causal: bool = False,
        **kwargs,
    ) -> None:
        self.latent_pooler = latent_pooler or {
            "num_latents": 512,
            "num_heads": 8,
            "ff_mult": 4,
        }
        # Embeddings can be cut to these sizes (first N values, re-normalised).
        self.matryoshka_dimensions = matryoshka_dimensions or [256, 512, 1024, 2048]
        self.embedding_attention = embedding_attention
        self.is_causal = is_causal
        super().__init__(**kwargs)
