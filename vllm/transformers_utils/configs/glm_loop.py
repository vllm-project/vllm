# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The HuggingFace Team
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""GLM-5.4 configs adapted from the companion Transformers implementation."""

from huggingface_hub.dataclasses import strict
from transformers import PreTrainedConfig


@strict
class GlmLoopTextConfig(PreTrainedConfig):
    """Physical GLM-5.4 decoder configuration."""

    model_type = "glm_loop_text"
    keys_to_ignore_at_inference = ["past_key_values"]
    base_model_tp_plan = {
        "layers.*.self_attn.q_b_proj": "colwise",
        "layers.*.self_attn.kv_a_proj_with_mqa": "mla_kv_a_proj",
        "layers.*.self_attn.kv_b_proj": "colwise",
        "layers.*.self_attn.o_proj": "rowwise",
        "layers.*.mlp.experts.gate_up_proj": "packed_colwise",
        "layers.*.mlp.experts.down_proj": "rowwise",
        "layers.*.mlp.experts": "moe_tp_experts",
        "layers.*.mlp.shared_experts.gate_proj": "colwise",
        "layers.*.mlp.shared_experts.up_proj": "colwise",
        "layers.*.mlp.shared_experts.down_proj": "rowwise",
        "layers.*.mlp.gate_proj": "colwise",
        "layers.*.mlp.up_proj": "colwise",
        "layers.*.mlp.down_proj": "rowwise",
    }
    base_model_pp_plan = {
        "embed_tokens": (["input_ids"], ["inputs_embeds"]),
        "layers": (["hidden_states", "attention_mask"], ["hidden_states"]),
        "norm": (["hidden_states"], ["hidden_states"]),
    }
    base_model_ep_plan = {
        "layers.*.mlp.experts.gate_up_proj": "grouped_gemm",
        "layers.*.mlp.experts.down_proj": "grouped_gemm",
        "layers.*.mlp.experts": "ep_dispatch_experts",
    }
    attribute_map = {"num_local_experts": "n_routed_experts"}
    vocab_size: int = 154880
    hidden_size: int = 6144
    intermediate_size: int = 12288
    moe_intermediate_size: int = 2048
    num_hidden_layers: int = 78
    num_attention_heads: int = 64
    num_key_value_heads: int = 64
    n_shared_experts: int = 1
    n_routed_experts: int = 256
    output_router_logits: bool = False
    routed_scaling_factor: float = 2.5
    kv_lora_rank: int = 512
    q_lora_rank: int = 2048
    qk_rope_head_dim: int = 64
    v_head_dim: int = 256
    qk_nope_head_dim: int = 192
    n_group: int = 1
    topk_group: int = 1
    num_experts_per_tok: int = 8
    norm_topk_prob: bool = True
    hidden_act: str = "silu"
    max_position_embeddings: int = 202752
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-05
    use_cache: bool = True
    pad_token_id: int | None = None
    bos_token_id: int | None = 0
    eos_token_id: int | list[int] | None = 1
    tie_word_embeddings: bool = False
    rope_parameters: dict | None = None
    mlp_layer_types: list[str] | None = None
    attention_bias: bool = False
    attention_dropout: float | int = 0.0
    index_topk: int = 2048
    index_head_dim: int = 128
    index_n_heads: int = 32
    head_dim: int = 64
    first_k_dense_replace: int = 3
    layer_types: list[str] | None = None
    indexer_types: list[str] | None = None
    loop_prelude_layers: int = 26
    loop_layers: int = 28
    loop_cycles: int = 2
    loop_coda_layers: int = 24
    loop_swa_window: int = 128
    num_nextn_predict_layers: int = 1
    position_embedding_type: str = "mrope-interleave"
    rope_interleave: bool = True
    indexer_rope_interleave: bool = True
    ignore_keys_at_rope_validation = {"mrope_section"}

    def __post_init__(self, **kwargs):
        kwargs.pop("swiglu_limit", None)
        kwargs.setdefault("scoring_func", "sigmoid")
        kwargs.setdefault("topk_method", "noaux_tc")
        kwargs.setdefault("moe_router_dtype", "float32")
        if self.rope_parameters is None:
            self.rope_parameters = {
                "rope_type": "default",
                "rope_theta": 1000000,
                "mrope_section": [8, 12, 12],
            }
        if self.mlp_layer_types is None:
            n_dense = min(self.first_k_dense_replace, self.num_hidden_layers)
            self.mlp_layer_types = ["dense"] * n_dense + ["sparse"] * (
                self.num_hidden_layers - n_dense
            )
        self.first_k_dense_replace = next(
            (i for i, kind in enumerate(self.mlp_layer_types) if kind == "sparse"),
            len(self.mlp_layer_types),
        )
        if self.indexer_types is None:
            self.indexer_types = ["full"] * self.num_hidden_layers
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.head_dim = self.qk_rope_head_dim
        self.layer_types = ["indexed_attention"] * self.num_hidden_layers
        super().__post_init__(**kwargs)

    def validate_architecture(self):
        if self.qk_rope_head_dim <= 0 or self.qk_rope_head_dim % 2:
            raise ValueError("GlmLoop requires a positive, even qk_rope_head_dim.")
        if self.q_lora_rank is None:
            raise ValueError("GlmLoop DSA attention requires q_lora_rank.")
        if (
            min(self.loop_prelude_layers, self.loop_coda_layers) < 0
            or self.loop_layers < 1
            or self.loop_cycles < 2
        ):
            raise ValueError(
                "Loop regions require nonnegative lengths, "
                "at least one shared layer and two cycles."
            )
        if (
            self.loop_prelude_layers + self.loop_layers + self.loop_coda_layers
            != self.num_hidden_layers
        ):
            raise ValueError(
                "Loop regions must add up to num_hidden_layers (physical layers)."
            )
        for name, choices in (
            ("mlp_layer_types", {"dense", "sparse"}),
            ("indexer_types", {"full", "shared"}),
        ):
            values = getattr(self, name)
            if len(values) != self.num_hidden_layers or any(
                value not in choices for value in values
            ):
                raise ValueError(
                    f"{name} must contain one supported entry per physical layer."
                )
        assert self.indexer_types is not None
        if self.indexer_types[0] != "full":
            raise ValueError("The first Loop attention layer requires a full indexer.")
        if self.mlp_layer_types != ["dense"] * self.first_k_dense_replace + [
            "sparse"
        ] * (self.num_hidden_layers - self.first_k_dense_replace):
            raise ValueError("GlmLoop requires a dense prefix followed by MoE layers.")
        if self.first_k_dense_replace > self.loop_prelude_layers:
            raise ValueError("The shared Loop region must follow the dense prefix.")
        if self.loop_swa_window <= 0:
            raise ValueError("Loop cycles require a positive loop_swa_window.")
        if self.n_group != 1 or self.topk_group != 1 or (not self.norm_topk_prob):
            raise ValueError(
                "GlmLoop requires a single expert group with normalized Top-K weights."
            )
        if self.position_embedding_type != "mrope-interleave" or not (
            self.rope_interleave and self.indexer_rope_interleave
        ):
            raise ValueError(
                "GlmLoop requires interleaved MRoPE for attention and indexers."
            )
        assert self.rope_parameters is not None
        if (
            self.rope_parameters["rope_type"] != "default"
            or self.rope_parameters.get("partial_rotary_factor", 1.0) != 1.0
        ):
            raise ValueError(
                "GlmLoop requires default RoPE over the full qk_rope_head_dim."
            )
        sections = self.rope_parameters.get("mrope_section")
        if (
            sections is None
            or len(sections) != 3
            or any(section <= 0 for section in sections)
            or (sum(sections) * 2 != self.qk_rope_head_dim)
        ):
            raise ValueError(
                "mrope_section must contain three positive sections "
                "totaling qk_rope_head_dim / 2."
            )


@strict
class GlmLoopVisionConfig(PreTrainedConfig):
    """GLM-5.4 vision configuration without SwiGLU clamping."""

    model_type = "glm_loop_vision"
    base_config_key = "vision_config"
    default_rope_type = "axial"
    attribute_map = {"num_attention_heads": "num_heads"}
    depth: int = 24
    hidden_size: int = 1024
    hidden_act: str = "silu"
    attention_bias: bool = True
    attention_dropout: float | int = 0.0
    num_heads: int = 16
    in_channels: int = 3
    image_size: int | list[int] | tuple[int, int] = 336
    patch_size: int | list[int] | tuple[int, int] = 14
    rms_norm_eps: float = 1e-05
    spatial_merge_size: int = 2
    temporal_patch_size: int | list[int] | tuple[int, int] = 2
    out_hidden_size: int = 1536
    intermediate_size: int = 4096
    initializer_range: float = 0.02
    rope_parameters: dict | None = None
    projection_intermediate_size: int = 10240

    def __post_init__(self, **kwargs):
        kwargs.pop("swiglu_limit", None)
        kwargs.pop("model_type", None)
        super().__post_init__(**kwargs)


@strict
class GlmLoopConfig(PreTrainedConfig):
    """Nested GLM-5.4 text and vision configuration."""

    model_type = "glm_loop"
    sub_configs_defaults = {
        "text_config": GlmLoopTextConfig,
        "vision_config": GlmLoopVisionConfig,
    }
    keys_to_ignore_at_inference = ["past_key_values"]
    text_config: dict | PreTrainedConfig | None = None
    vision_config: dict | PreTrainedConfig | None = None
    image_token_id: int = 154854
    video_token_id: int = 154855
    image_start_token_id: int = 154830
    image_end_token_id: int = 154831
    video_start_token_id: int = 154832
    video_end_token_id: int = 154833
    tie_word_embeddings: bool = False

    def __post_init__(self, **kwargs):
        if isinstance(self.vision_config, PreTrainedConfig):
            self.vision_config = self.vision_config.to_dict()
        super().__post_init__(**kwargs)
