# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native configuration for EKA-1 (`model_type="eka_v1"`).

The published checkpoint also includes a 1-layer MTP head (`mtp.*`), which
vLLM currently skips during weight loading.
"""

from typing import Any

from transformers import PreTrainedConfig

_DEFAULT_HYBRID_PATTERN = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"


class EkaV1Config(PreTrainedConfig):
    model_type = "eka_v1"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size: int = 256000,
        hidden_size: int = 2688,
        num_hidden_layers: int = 52,
        num_attention_heads: int = 32,
        max_position_embeddings: int = 65536,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 10000.0,
        rope_parameters: dict[str, Any] | None = None,
        q_lora_rank: int | None = 512,
        kv_lora_rank: int = 256,
        qk_nope_head_dim: int = 128,
        qk_rope_head_dim: int = 64,
        v_head_dim: int = 128,
        n_routed_experts: int = 128,
        n_shared_experts: int = 2,
        num_experts_per_tok: int = 6,
        moe_intermediate_size: int = 1856,
        moe_latent_size: int = 1344,
        scoring_func: str = "sigmoid",
        norm_topk_prob: bool = True,
        routed_scaling_factor: float = 2.5,
        topk_method: str = "noaux_tc",
        topk_group: int = 1,
        n_group: int = 1,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        pad_token_id: int | None = None,
        tie_word_embeddings: bool = False,
        hybrid_override_pattern: str = _DEFAULT_HYBRID_PATTERN,
        mamba_state_dim: int = 128,
        mamba_head_dim: int = 64,
        mamba_num_groups: int = 8,
        mamba_num_heads: int = 64,
        mamba_chunk_size: int = 128,
        rotary_interleaved: bool = False,
        value_residual_subtraction: bool = False,
        **kwargs: Any,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        supplied_rope = dict(
            rope_parameters
            if rope_parameters is not None
            else {
                "rope_type": "yarn",
                "rope_theta": rope_theta,
                "factor": 16,
                "original_max_position_embeddings": 4096,
                "beta_fast": 32,
                "beta_slow": 1,
                "mscale": 1.0,
                "mscale_all_dim": 1.0,
            }
        )
        supplied_rope.setdefault("rope_theta", rope_theta)
        self.rope_parameters = supplied_rope

        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim

        self.n_routed_experts = n_routed_experts
        self.n_shared_experts = n_shared_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_intermediate_size = moe_intermediate_size
        self.moe_latent_size = moe_latent_size
        self.scoring_func = scoring_func
        self.norm_topk_prob = norm_topk_prob
        self.routed_scaling_factor = routed_scaling_factor
        self.topk_method = topk_method
        self.topk_group = topk_group
        self.n_group = n_group

        self.hybrid_override_pattern = hybrid_override_pattern
        self.mamba_state_dim = mamba_state_dim
        self.mamba_head_dim = mamba_head_dim
        self.mamba_num_groups = mamba_num_groups
        self.mamba_num_heads = mamba_num_heads
        self.mamba_chunk_size = mamba_chunk_size
        self.rotary_interleaved = rotary_interleaved
        self.value_residual_subtraction = value_residual_subtraction

        kwargs.setdefault("architectures", ["EkaV1ForCausalLM"])
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        if rope_parameters is not None and self.rope_parameters is not supplied_rope:
            self.rope_parameters = supplied_rope
            self.convert_rope_params_to_dict()
        self.rope_parameters = dict(self.rope_parameters)
        if (legacy_type := self.rope_parameters.pop("type", None)) is not None:
            self.rope_parameters.setdefault("rope_type", legacy_type)
        self.rope_theta = self.rope_parameters.setdefault("rope_theta", rope_theta)
