# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Config for Basil uniform-state block-diffusion LMs.

The checkpoint's `config.json` uses Basil's own field names and lists no
architecture. This keeps those names, derives the ones vLLM reads, and
exposes the diffusion block as `canvas_length`, which marks the model as a
diffusion model (`ModelConfig.is_diffusion`).
"""

from typing import Any

from transformers import PreTrainedConfig


class BasilConfig(PreTrainedConfig):
    model_type = "basil_duodit"

    def __init__(
        self,
        vocab_size: int = 65536,
        dim: int = 2048,
        n_layers: int = 14,
        n_heads: int = 32,
        cond_dim: int = 128,
        mlp_ratio: int = 4,
        rotary_base: float = 500000.0,
        max_seq_len: int = 16384,
        block_size: int = 32,
        noise_eps: float = 1e-3,
        loop_layers: list[int] | None = None,
        loop_inference_loops: int = 1,
        loop_input_injection: str | None = None,
        loop_state_init: str = "input",
        loophole: bool = False,
        **kwargs: Any,
    ) -> None:
        self.dim = dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.mlp_ratio = mlp_ratio
        self.rotary_base = rotary_base
        self.max_seq_len = max_seq_len
        self.cond_dim = cond_dim
        self.block_size = block_size
        self.noise_eps = noise_eps
        self.loop_layers = list(loop_layers or [])
        self.loop_inference_loops = loop_inference_loops
        self.loop_input_injection = loop_input_injection
        self.loop_state_init = loop_state_init
        self.loophole = loophole

        self.vocab_size = vocab_size
        self.hidden_size = dim
        self.num_hidden_layers = n_layers
        self.num_attention_heads = n_heads
        self.num_key_value_heads = n_heads
        self.head_dim = dim // n_heads
        self.intermediate_size = mlp_ratio * dim
        self.max_position_embeddings = max_seq_len
        self.rope_parameters = {"rope_type": "default", "rope_theta": rotary_base}
        self.rope_theta = rotary_base

        kwargs.setdefault("architectures", ["BasilForBlockDiffusion"])
        # Chat turns end with <|im_end|> (3), not the tokenizer's eos (0).
        kwargs.setdefault("eos_token_id", 3)
        kwargs.setdefault("pad_token_id", 1)
        kwargs["tie_word_embeddings"] = False
        super().__init__(**kwargs)

    @property
    def canvas_length(self) -> int:
        return self.block_size
