# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import Any

from transformers.configuration_utils import PreTrainedConfig


class ErgoConfig(PreTrainedConfig):
    """Ergo MoE text models.

    Every `global_attention_every_n_layers`-th layer (1-indexed) is full causal
    without positions; the others are RoPE with a `local_attention_window`-token
    window. The first `num_dense_blocks` layers are dense ReLU² and the rest are
    MoE.
    """

    model_type = "ergo"

    def __init__(
        self,
        vocab_size: int = 262144,
        hidden_size: int = 2048,
        num_hidden_layers: int = 16,
        num_attention_heads: int = 16,
        num_key_value_heads: int = 16,
        head_dim: int = 128,
        max_position_embeddings: int = 16384,
        rope_theta: float = 1_000_000.0,
        rms_norm_eps: float = 1e-12,
        global_attention_every_n_layers: int = 4,
        local_attention_window: int = 512,
        global_attention_scale: float | None = None,
        num_experts: int = 0,
        num_experts_per_tok: int = 8,
        num_dense_blocks: int = 1,
        first_dense_intermediate_size: int | None = None,
        moe_intermediate_size: int | None = None,
        shared_intermediate_size: int | None = None,
        moe_routed_scaling_factor: float | None = None,
        moe_expert_output_rms_norm: bool = True,
        gathered_down_max_tokens: int = 0,
        tie_word_embeddings: bool = False,
        **kwargs: Any,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.rms_norm_eps = rms_norm_eps
        self.global_attention_every_n_layers = global_attention_every_n_layers
        self.local_attention_window = local_attention_window
        self.global_attention_scale = global_attention_scale
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.num_dense_blocks = num_dense_blocks
        self.first_dense_intermediate_size = first_dense_intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.shared_intermediate_size = shared_intermediate_size
        self.moe_routed_scaling_factor = moe_routed_scaling_factor
        self.moe_expert_output_rms_norm = moe_expert_output_rms_norm
        # Decode batches of up to this many tokens run the routed down
        # projection activation-sparse: gathered-K on Hopper, the TRT-LLM
        # GEMM2 hook on Blackwell; 0 disables it.
        self.gathered_down_max_tokens = gathered_down_max_tokens
        # The reference serves logits from a bf16 x bf16 GEMM accumulated into fp32.
        kwargs.setdefault("head_dtype", "float32")
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

    def is_local_layer(self, layer_id: int) -> bool:
        return (layer_id + 1) % self.global_attention_every_n_layers != 0

    def is_moe_layer(self, layer_id: int) -> bool:
        return self.num_experts > 0 and layer_id >= self.num_dense_blocks
