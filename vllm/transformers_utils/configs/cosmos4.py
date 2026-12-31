# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cosmos4 configurations.

`Cosmos4TextConfig` configures the text backbone (`model_type` `cosmos4_text`).
`Cosmos4Config` configures the multimodal checkpoint (`model_type` `cosmos4`),
including the text backbone, the Qwen3-VL vision tower without DeepStack and
the optional `cosmos_audio` section of an audio export.
"""

from typing import Any

from transformers.configuration_utils import PreTrainedConfig
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig

DEFAULT_MROPE_SECTION = (24, 20, 20)


class Cosmos4TextConfig(PreTrainedConfig):
    model_type = "cosmos4_text"
    head_dtype = "float32"
    ignore_keys_at_rope_validation = {"mrope_section"}

    def __init__(
        self,
        vocab_size: int = 151936,
        hidden_size: int = 2048,
        intermediate_size: int = 6912,
        num_hidden_layers: int = 48,
        loop_enabled: bool = False,
        loop_core_start: int = 12,
        loop_core_end: int = 36,
        loop_num_passes: int = 2,
        loop_gate_rank: int = 64,
        loop_gate_seed: int = 0,
        num_attention_heads: int = 32,
        num_key_value_heads: int = 4,
        head_dim: int = 128,
        hidden_act: str = "silu",
        max_position_embeddings: int = 32768,
        rms_norm_eps: float = 1e-6,
        tie_word_embeddings: bool = False,
        attention_bias: bool = False,
        use_qk_norm: bool = True,
        sliding_window: int = 512,
        full_attention_interval: int = 6,
        layer_types: list[str] | None = None,
        rope_theta: float = 10000.0,
        rope_parameters: dict[str, Any] | None = None,
        full_attention_rope: bool = False,
        use_attention_sinks: bool = True,
        mlp_only_layers: list[int] | None = None,
        moe_intermediate_size: int = 768,
        moe_latent_size: int = 1024,
        use_latent_norm: bool = True,
        num_experts: int = 512,
        num_experts_per_tok: int = 16,
        num_shared_experts: int = 1,
        shared_expert_intermediate_size: int = 768,
        scoring_func: str = "sigmoid",
        norm_topk_prob: bool = True,
        routed_scaling_factor: float = 2.5,
        router_bias_for_selection_only: bool = True,
        bos_token_id: int | None = 151643,
        eos_token_id: int | list[int] | None = 151643,
        pad_token_id: int | None = None,
        **kwargs: Any,
    ) -> None:
        if layer_types is None:
            layer_types = [
                "full_attention"
                if (index + 1) % full_attention_interval == 0
                else "sliding_attention"
                for index in range(num_hidden_layers)
            ]
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.loop_enabled = loop_enabled
        self.loop_core_start = loop_core_start
        self.loop_core_end = loop_core_end
        self.loop_num_passes = loop_num_passes
        self.loop_gate_rank = loop_gate_rank
        self.loop_gate_seed = loop_gate_seed
        if loop_enabled and (
            loop_num_passes not in (2, 3)
            or not 0 < loop_core_start < loop_core_end < num_hidden_layers
        ):
            raise ValueError(
                "Loop serving requires a nonempty middle core and two or three passes"
            )
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.rms_norm_eps = rms_norm_eps
        self.attention_bias = attention_bias
        self.use_qk_norm = use_qk_norm
        self.sliding_window = sliding_window
        self.full_attention_interval = full_attention_interval
        self.layer_types = list(layer_types)
        self.rope_theta = rope_theta
        self.rope_parameters = dict(rope_parameters or {})
        self.full_attention_rope = full_attention_rope
        self.use_attention_sinks = use_attention_sinks
        self.mlp_only_layers = [0] if mlp_only_layers is None else list(mlp_only_layers)
        self.moe_intermediate_size = moe_intermediate_size
        self.moe_latent_size = moe_latent_size
        self.use_latent_norm = use_latent_norm
        self.num_experts = num_experts
        self.num_experts_per_tok = num_experts_per_tok
        self.num_shared_experts = num_shared_experts
        self.shared_expert_intermediate_size = shared_expert_intermediate_size
        self.scoring_func = scoring_func
        self.norm_topk_prob = norm_topk_prob
        self.routed_scaling_factor = routed_scaling_factor
        self.router_bias_for_selection_only = router_bias_for_selection_only
        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


class Cosmos4VisionConfig(Qwen3VLVisionConfig):
    model_type = "cosmos4_vision"


class Cosmos4Config(PreTrainedConfig):
    model_type = "cosmos4"
    head_dtype = "float32"
    sub_configs = {
        "vision_config": Cosmos4VisionConfig,
        "text_config": Cosmos4TextConfig,
    }

    def __init__(
        self,
        text_config: dict[str, Any] | Cosmos4TextConfig | None = None,
        vision_config: dict[str, Any] | Cosmos4VisionConfig | None = None,
        image_token_id: int = 151655,
        video_token_id: int = 151656,
        vision_start_token_id: int = 151652,
        vision_end_token_id: int = 151653,
        cosmos_audio: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        self.text_config = (
            text_config
            if isinstance(text_config, Cosmos4TextConfig)
            else Cosmos4TextConfig(**(text_config or {}))
        )
        self.vision_config = (
            vision_config
            if isinstance(vision_config, Cosmos4VisionConfig)
            else Cosmos4VisionConfig(**(vision_config or {}))
        )
        self.image_token_id = image_token_id
        self.video_token_id = video_token_id
        self.vision_start_token_id = vision_start_token_id
        self.vision_end_token_id = vision_end_token_id
        # Qwen3-Omni audio config, start/pad/end token IDs, sample rate and layout.
        self.cosmos_audio = cosmos_audio
        # vLLM supplies 3-row positions when the config names an `mrope_section`.
        kwargs.pop("mrope_section", None)
        self.mrope_section = list(
            self.text_config.rope_parameters.get("mrope_section", DEFAULT_MROPE_SECTION)
        )
        super().__init__(**kwargs)
