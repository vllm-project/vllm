# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""River-1 model configuration."""

from typing import Any

from transformers.configuration_utils import PreTrainedConfig

# Architecture switches that the released checkpoints all set to these values,
# the only ones the model implements.
_FIXED_OPTIONS: dict[str, Any] = {
    "dense_layers": 0,
    "gated_norm_sites": ["embedding", "attention", "mlp", "readout"],
    "global_mla_projected": True,
    "global_ssmax": True,
    "global_ssmax_clipped": True,
    "mhc_pre_simplex": True,
    "mhc_pre_softcap": None,
    "rope_on_global_layers": False,
    "rotary_pairs": "adjacent",
}


class River1Config(PreTrainedConfig):
    """Configuration for the River-1 decoder-only latent MoE.

    Every `global_every`-th layer (and the last one) is a NoPE projected-MLA
    layer with SSMax query scaling; the others are sliding-window GQA layers
    with partial RoPE. `engram_config` places the n-gram memory layers, whose
    hash parameters are in the checkpoint's `engram_file`.
    """

    model_type = "river_1"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 128256,
        hidden_size: int = 8192,
        num_hidden_layers: int = 62,
        num_attention_heads: int = 64,
        head_dim: int = 128,
        local_kv_heads: int = 16,
        sliding_window: int = 2048,
        global_every: int = 4,
        final_layer_global: bool = True,
        global_mla_latent_dim: int = 512,
        global_mla_kv_heads: int = 32,
        global_mla_head_dim: int = 128,
        rope_theta: float = 10000.0,
        rotary_dim: int = 64,
        qk_norm_eps: float = 1e-6,
        qk_mult: float = 1.3,
        exclusive_self_attention_eps: float = 1e-6,
        short_conv_kernel: int = 4,
        layer_norm_eps: float = 1e-5,
        gated_norm_rank: int = 128,
        mhc_streams: int = 4,
        mhc_sinkhorn_iters: int = 20,
        mhc_eps: float = 1e-6,
        mhc_post_softcap: float = 3.0,
        num_experts: int = 1536,
        num_experts_per_token: int = 16,
        expert_intermediate_size: int = 2048,
        latent_dim: int = 4096,
        num_shared_experts: int = 2,
        shared_expert_intermediate_size: int = 4096,
        router_fp32_first_layers: int = 1,
        router_combine_sum: float = 2.5,
        router_combine_eps: float = 1e-9,
        max_position_embeddings: int = 1048576,
        engram_config: dict[str, Any] | None = None,
        engram_file: str = "engram.json",
        head_dtype: str = "float32",
        **kwargs: Any,
    ) -> None:
        for name, value in _FIXED_OPTIONS.items():
            if kwargs.setdefault(name, value) != value:
                raise ValueError(
                    f"River-1 supports only {name}={value!r}, got {kwargs[name]!r}"
                )
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.head_dim = head_dim
        self.local_kv_heads = local_kv_heads
        self.sliding_window = sliding_window
        self.layer_types = [
            "full_attention"
            if layer % global_every == 0
            or (final_layer_global and layer == num_hidden_layers)
            else "sliding_attention"
            for layer in range(1, num_hidden_layers + 1)
        ]
        self.global_mla_latent_dim = global_mla_latent_dim
        self.global_mla_kv_heads = global_mla_kv_heads
        self.global_mla_head_dim = global_mla_head_dim
        self.rope_theta = rope_theta
        self.rotary_dim = rotary_dim
        self.qk_norm_eps = qk_norm_eps
        self.qk_mult = qk_mult
        self.exclusive_self_attention_eps = exclusive_self_attention_eps
        self.short_conv_kernel = short_conv_kernel
        self.layer_norm_eps = layer_norm_eps
        self.gated_norm_rank = gated_norm_rank
        self.mhc_streams = mhc_streams
        self.mhc_sinkhorn_iters = mhc_sinkhorn_iters
        self.mhc_eps = mhc_eps
        self.mhc_post_softcap = mhc_post_softcap
        self.num_experts = num_experts
        self.num_experts_per_token = num_experts_per_token
        self.expert_intermediate_size = expert_intermediate_size
        self.latent_dim = latent_dim
        self.num_shared_experts = num_shared_experts
        self.shared_expert_intermediate_size = shared_expert_intermediate_size
        self.router_fp32_first_layers = router_fp32_first_layers
        self.router_combine_sum = router_combine_sum
        self.router_combine_eps = router_combine_eps
        self.max_position_embeddings = max_position_embeddings
        self.engram_config = engram_config
        self.engram_file = engram_file
        # The checkpoint's logits are defined in fp32.
        self.head_dtype = head_dtype

        # The checkpoint's own value is a duplicate of `local_kv_heads`.
        kwargs["num_key_value_heads"] = local_kv_heads
        kwargs.setdefault("architectures", ["River1ForCausalLM"])
        super().__init__(**kwargs)

    @property
    def engram_layers(self) -> tuple[int, ...]:
        return tuple(self.engram_config["layers"]) if self.engram_config else ()


__all__ = ["River1Config"]
