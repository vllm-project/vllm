# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration classes for Molmo3."""

from __future__ import annotations

from typing import Any

from transformers.configuration_utils import PreTrainedConfig


class Molmo3VisionConfig(PreTrainedConfig):
    """SigLIP2 vision encoder configuration for Molmo3."""

    model_type = "molmo3_vision"
    base_config_key = "vision_config"

    def __init__(
        self,
        hidden_size: int = 1152,
        intermediate_size: int = 4304,
        num_hidden_layers: int = 25,
        num_attention_heads: int = 16,
        num_key_value_heads: int | None = None,
        head_dim: int = 72,
        hidden_act: str = "gelu_pytorch_tanh",
        layer_norm_eps: float = 1e-6,
        image_size: int | list[int] | tuple[int, int] = (378, 378),
        patch_size: int = 14,
        num_channels: int = 3,
        num_position_embeddings: int | None = None,
        attention_bias: bool = True,
        attention_dropout: float = 0.0,
        initializer_range: float = 0.02,
        **kwargs: Any,
    ) -> None:
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads or num_attention_heads
        self.head_dim = head_dim
        self.hidden_act = hidden_act
        self.layer_norm_eps = layer_norm_eps
        self.image_size = (
            [image_size, image_size]
            if isinstance(image_size, int)
            else list(image_size)
        )
        self.patch_size = patch_size
        self.num_channels = num_channels
        self.num_position_embeddings = num_position_embeddings or self.grid_size**2
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.initializer_range = initializer_range
        super().__init__(**kwargs)

    @property
    def grid_size(self) -> int:
        return self.image_size[0] // self.patch_size

    @property
    def image_num_patch(self) -> tuple[int, int]:
        return (
            self.image_size[0] // self.patch_size,
            self.image_size[1] // self.patch_size,
        )


Molmo3VitConfig = Molmo3VisionConfig


class Molmo3AdapterConfig(PreTrainedConfig):
    """Attention-pooling and MLP connector configuration for Molmo3."""

    model_type = "molmo3_adapter"
    base_config_key = "adapter_config"

    def __init__(
        self,
        vision_feature_layer: list[int] | tuple[int, ...] = (24, 18),
        hidden_size: int | None = None,
        num_attention_heads: int = 16,
        num_key_value_heads: int | None = None,
        head_dim: int = 72,
        intermediate_size: int = 9728,
        hidden_act: str = "silu",
        num_pooling_positions: int = 9,
        text_hidden_size: int = 2560,
        attention_bias: bool = True,
        mlp_bias: bool = False,
        attention_dropout: float = 0.0,
        initializer_range: float = 0.02,
        pooling_attention_mask: bool = True,
        **kwargs: Any,
    ) -> None:
        vision_feature_layer = kwargs.pop("vit_layers", vision_feature_layer)
        num_pooling_positions = kwargs.pop("max_pooling_size", num_pooling_positions)
        self.vision_feature_layer = list(vision_feature_layer)
        self.hidden_size = hidden_size or num_attention_heads * head_dim
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads or num_attention_heads
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.num_pooling_positions = num_pooling_positions
        self.text_hidden_size = text_hidden_size
        self.attention_bias = attention_bias
        self.mlp_bias = mlp_bias
        self.attention_dropout = attention_dropout
        self.initializer_range = initializer_range
        self.pooling_attention_mask = pooling_attention_mask
        super().__init__(**kwargs)


class Molmo3TextConfig(PreTrainedConfig):
    """Qwen3-based language decoder configuration for Molmo3."""

    model_type = "molmo3_text"
    base_config_key = "text_config"
    keys_to_ignore_at_inference = ["past_key_values"]
    default_theta = 5_000_000.0

    def __init__(
        self,
        hidden_size: int = 2560,
        num_attention_heads: int = 32,
        num_key_value_heads: int = 8,
        head_dim: int = 128,
        vocab_size: int = 152064,
        additional_vocab_size: int = 128,
        num_hidden_layers: int = 36,
        intermediate_size: int = 9728,
        hidden_act: str = "silu",
        max_position_embeddings: int = 16384,
        rope_parameters: dict[str, Any] | None = None,
        rms_norm_eps: float = 1e-6,
        qk_norm_type: str = "qwen3",
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        initializer_range: float = 0.02,
        use_cache: bool = True,
        pad_token_id: int | None = 151643,
        eos_token_id: int | list[int] | None = 151645,
        tie_word_embeddings: bool = False,
        **kwargs: Any,
    ) -> None:
        rms_norm_eps = kwargs.pop("layer_norm_eps", rms_norm_eps)
        legacy_theta = kwargs.pop("rope_theta", None)
        if rope_parameters is None:
            rope_parameters = {
                "rope_theta": legacy_theta or self.default_theta,
                "rope_type": "default",
            }
        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = head_dim
        self.vocab_size = vocab_size
        self.additional_vocab_size = additional_vocab_size
        self.num_hidden_layers = num_hidden_layers
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.max_position_embeddings = max_position_embeddings
        self.rope_parameters = dict(rope_parameters)
        self.rms_norm_eps = rms_norm_eps
        self.qk_norm_type = qk_norm_type
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout
        self.initializer_range = initializer_range
        self.use_cache = use_cache
        super().__init__(
            pad_token_id=pad_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

    @property
    def base_vocab_size(self) -> int:
        return self.vocab_size - self.additional_vocab_size


class Molmo3Config(PreTrainedConfig):
    """Combined multimodal configuration for Molmo3."""

    model_type = "molmo3"
    sub_configs = {
        "text_config": Molmo3TextConfig,
        "vision_config": Molmo3VisionConfig,
        "adapter_config": Molmo3AdapterConfig,
    }

    def __init__(
        self,
        vision_config: dict[str, Any] | Molmo3VisionConfig | None = None,
        adapter_config: dict[str, Any] | Molmo3AdapterConfig | None = None,
        text_config: dict[str, Any] | Molmo3TextConfig | None = None,
        image_patch_id: int | None = 151938,
        image_low_res_id: int | None = 151942,
        image_col_id: int | None = 151939,
        image_start_token_id: int | None = 151936,
        low_res_image_start_token_id: int | None = 151940,
        image_end_token_id: int | None = 151937,
        frame_start_token_id: int | None = 151943,
        frame_end_token_id: int | None = 151944,
        point_patch_id: int | None = 151950,
        point_subpatch_id: int | None = 151951,
        point_loc_id: int | None = 151952,
        seg_mask_id: int | None = 151953,
        center_patch_id: int | None = 151954,
        corresponding_patch_id: int | None = 151955,
        point_query_dims: list[int] | tuple[int, ...] = (512, 512, 32),
        subpatch_location_size: int = 4,
        subpatch_hidden_size: int = 512,
        subpatch_conv_kernel: int = 3,
        patch_position_embedding_size: int = 512,
        mask_diffusion_steps: int = 2,
        pointer_rope_theta: float = 50000.0,
        presence_threshold: float = 0.5,
        initializer_range: float = 0.02,
        tie_word_embeddings: bool = False,
        **kwargs: Any,
    ) -> None:
        legacy_vision = kwargs.pop("vit_config", None)
        if vision_config is None:
            vision_config = legacy_vision
        subpatch_location_size = kwargs.pop("patch_location", subpatch_location_size)
        subpatch_hidden_size = kwargs.pop("subpatch_hidden", subpatch_hidden_size)

        if vision_config is None:
            vision_config = Molmo3VisionConfig()
        elif isinstance(vision_config, dict):
            vision_config = Molmo3VisionConfig(**vision_config)
        self.vision_config: Molmo3VisionConfig = vision_config

        if adapter_config is None:
            adapter_config = Molmo3AdapterConfig()
        elif isinstance(adapter_config, dict):
            adapter_config = Molmo3AdapterConfig(**adapter_config)
        self.adapter_config: Molmo3AdapterConfig = adapter_config

        if text_config is None:
            text_config = Molmo3TextConfig()
        elif isinstance(text_config, dict):
            text_config = Molmo3TextConfig(**text_config)
        self.text_config: Molmo3TextConfig = text_config

        self.adapter_config.text_hidden_size = self.text_config.hidden_size

        self.image_patch_id = image_patch_id
        self.image_low_res_id = image_low_res_id
        self.image_col_id = image_col_id
        self.image_start_token_id = image_start_token_id
        self.low_res_image_start_token_id = low_res_image_start_token_id
        self.image_end_token_id = image_end_token_id
        self.frame_start_token_id = frame_start_token_id
        self.frame_end_token_id = frame_end_token_id

        self.point_patch_id = point_patch_id
        self.point_subpatch_id = point_subpatch_id
        self.point_loc_id = point_loc_id
        self.seg_mask_id = seg_mask_id
        self.center_patch_id = center_patch_id
        self.corresponding_patch_id = corresponding_patch_id

        self.point_query_dims = list(point_query_dims)
        self.subpatch_location_size = subpatch_location_size
        self.subpatch_hidden_size = subpatch_hidden_size
        self.subpatch_conv_kernel = subpatch_conv_kernel
        self.patch_position_embedding_size = patch_position_embedding_size
        self.mask_diffusion_steps = mask_diffusion_steps
        self.pointer_rope_theta = pointer_rope_theta
        self.presence_threshold = presence_threshold
        self.initializer_range = initializer_range
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)

    @property
    def vision_token_ids(self) -> list[int | None]:
        return [
            self.image_patch_id,
            self.image_low_res_id,
            self.image_col_id,
            self.image_start_token_id,
            self.low_res_image_start_token_id,
            self.image_end_token_id,
            self.frame_start_token_id,
            self.frame_end_token_id,
        ]

    @property
    def grounding_token_ids(self) -> list[int | None]:
        return [
            self.point_patch_id,
            self.point_subpatch_id,
            self.point_loc_id,
            self.seg_mask_id,
            self.center_patch_id,
        ]

    @property
    def vit_feature_dim(self) -> int:
        return self.vision_config.hidden_size * len(
            self.adapter_config.vision_feature_layer
        )

    def get_text_config(self, decoder: bool = False) -> Molmo3TextConfig:
        return self.text_config


__all__ = [
    "Molmo3AdapterConfig",
    "Molmo3Config",
    "Molmo3TextConfig",
    "Molmo3VisionConfig",
    "Molmo3VitConfig",
]
