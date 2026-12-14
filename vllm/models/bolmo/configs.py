# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HuggingFace PreTrainedConfig for Bolmo byte-level models."""

from typing import Any

from transformers import PreTrainedConfig


class BolmoConfig(PreTrainedConfig):
    """Configuration for Bolmo-1B, Bolmo-7B, and Bwen-8B checkpoints."""

    model_type = "bolmo"

    def __init__(
        self,
        vocab_size: int = 520,
        hidden_size: int = 2048,
        intermediate_size: int = 8192,
        local_intermediate_size: int = 2816,
        num_hidden_layers: int = 16,
        num_local_encoder_layers: int = 1,
        num_local_decoder_layers: int = 4,
        num_attention_heads: int = 16,
        num_key_value_heads: int | None = None,
        num_local_heads: int = 16,
        head_dim: int | None = 128,
        hidden_act: str = "silu",
        max_position_embeddings: int = 32768,
        rms_norm_eps: float = 1e-6,
        local_rms_norm_eps: float = 1e-5,
        rope_theta: float = 500000.0,
        attention_bias: bool = False,
        block_type: str = "reordered_norm",
        norm_type: str = "rms",
        use_qk_norm: bool = True,
        use_head_qk_norm: bool = False,
        add_expanded_embeddings: bool = True,
        subword_vocab_size: int = 100278,
        boundary_predictor_lookahead: int = 1,
        tokenizer_config: dict[str, Any] | None = None,
        layer_types: list[str] | None = None,
        sliding_window: int | None = None,
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 1,
        tie_word_embeddings: bool = False,
        **kwargs: Any,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.local_intermediate_size = int(local_intermediate_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_local_encoder_layers = int(num_local_encoder_layers)
        self.num_local_decoder_layers = int(num_local_decoder_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads or num_attention_heads)
        self.num_local_heads = int(num_local_heads)
        self.head_dim = int(head_dim or (self.hidden_size // self.num_attention_heads))
        self.hidden_act = hidden_act
        self.max_position_embeddings = int(max_position_embeddings)
        self.rms_norm_eps = float(rms_norm_eps)
        self.local_rms_norm_eps = float(local_rms_norm_eps)
        self.rope_theta = float(rope_theta)
        self.attention_bias = bool(attention_bias)
        self.block_type = str(block_type)
        self.norm_type = str(norm_type)
        self.use_qk_norm = bool(use_qk_norm)
        self.use_head_qk_norm = bool(use_head_qk_norm)
        self.add_expanded_embeddings = bool(add_expanded_embeddings)
        self.subword_vocab_size = int(subword_vocab_size)
        self.boundary_predictor_lookahead = int(boundary_predictor_lookahead)
        self.tokenizer_config = tokenizer_config or {
            "bos_token_id": 1,
            "bpe_token_end_id": 3,
            "eos_token_id": 1,
            "original_identifier": "allenai/dolma2-tokenizer",
            "pad_token_id": 0,
            "special_tokens": ["<pad>", "<bos>", "<eos>", "<bpe_token_end>"],
            "special_tokens_first": True,
            "vocab_size": 520,
        }
        self.layer_types = layer_types or ["full_attention"] * self.num_hidden_layers
        self.sliding_window = sliding_window
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
