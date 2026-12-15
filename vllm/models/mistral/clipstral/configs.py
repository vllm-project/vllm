# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration classes for Mistral Contrastive (Clipstral) models."""

from typing import Any

from transformers.configuration_utils import PreTrainedConfig


class MistralContrastiveTextConfig(PreTrainedConfig):
    """Text-tower sub-configuration exposed via `get_text_config()` for vLLM."""

    model_type = "mistral_contrastive_text"

    def __init__(
        self,
        vocab_size: int = 131072,
        hidden_size: int = 1792,
        num_hidden_layers: int = 14,
        num_attention_heads: int = 14,
        num_key_value_heads: int | None = None,
        head_dim: int = 128,
        intermediate_size: int = 4864,
        rms_norm_eps: float = 1e-5,
        rope_theta: float = 1_000_000.0,
        max_position_embeddings: int = 32768,
        hidden_act: str = "silu",
        **kwargs: Any,
    ):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = (
            num_attention_heads if num_key_value_heads is None else num_key_value_heads
        )
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.max_position_embeddings = max_position_embeddings
        self.hidden_act = hidden_act
        if "rope_parameters" not in kwargs or kwargs["rope_parameters"] is None:
            kwargs["rope_parameters"] = {
                "rope_type": "default",
                "rope_theta": rope_theta,
            }
        super().__init__(**kwargs)


class MistralContrastiveConfig(PreTrainedConfig):
    """Configuration for Mistral Contrastive (Clipstral) multimodal embedding models."""

    model_type = "mistral_contrastive"
    architectures = ["MistralContrastiveModel"]

    def __init__(
        self,
        # Shared contrastive space
        projection_dim: int = 1024,
        logit_scale_init: float = 2.6592,
        # Vision encoder
        num_channels: int = 3,
        image_size: int = 448,
        patch_size: int = 14,
        spatial_merge_size: int = 2,
        ln_pre: bool = True,
        vision_dim: int = 1024,
        vision_num_hidden_layers: int = 24,
        vision_num_attention_heads: int = 8,
        vision_head_dim: int = 128,
        vision_intermediate_size: int = 4096,
        vision_rope_theta: float = 10000.0,
        vision_norm_eps: float = 1e-5,
        # Text encoder
        text_vocab_size: int = 131072,
        text_dim: int = 1792,
        text_num_hidden_layers: int = 14,
        text_num_attention_heads: int = 14,
        text_head_dim: int = 128,
        text_intermediate_size: int = 4864,
        text_rope_theta: float = 1_000_000.0,
        text_norm_eps: float = 1e-5,
        # Temporal encoder (video; 0 for image+text-only checkpoints)
        temporal_num_hidden_layers: int = 0,
        temporal_num_attention_heads: int = 8,
        temporal_mlp_ratio: int = 4,
        temporal_rope_theta: float = 10000.0,
        # Sequence length default when omitted by HF checkpoint
        max_position_embeddings: int = 32768,
        **kwargs: Any,
    ):
        self.projection_dim = projection_dim
        self.logit_scale_init = logit_scale_init

        self.num_channels = num_channels
        self.image_size = image_size
        self.patch_size = patch_size
        self.spatial_merge_size = spatial_merge_size
        self.ln_pre = ln_pre
        self.vision_dim = vision_dim
        self.vision_num_hidden_layers = vision_num_hidden_layers
        self.vision_num_attention_heads = vision_num_attention_heads
        self.vision_head_dim = vision_head_dim
        self.vision_intermediate_size = vision_intermediate_size
        self.vision_rope_theta = vision_rope_theta
        self.vision_norm_eps = vision_norm_eps

        self.text_vocab_size = text_vocab_size
        self.text_dim = text_dim
        self.text_num_hidden_layers = text_num_hidden_layers
        self.text_num_attention_heads = text_num_attention_heads
        self.text_head_dim = text_head_dim
        self.text_intermediate_size = text_intermediate_size
        self.text_rope_theta = text_rope_theta
        self.text_norm_eps = text_norm_eps

        self.temporal_num_hidden_layers = temporal_num_hidden_layers
        self.temporal_num_attention_heads = temporal_num_attention_heads
        self.temporal_mlp_ratio = temporal_mlp_ratio
        self.temporal_rope_theta = temporal_rope_theta
        self.max_position_embeddings = max_position_embeddings

        if kwargs.get("architectures") is None:
            kwargs["architectures"] = list(type(self).architectures)
        super().__init__(**kwargs)

    def get_text_config(self, decoder: bool = False) -> MistralContrastiveTextConfig:
        """Return a standard text config view for vLLM's ModelConfig inspection.

        When `projection_dim > text_dim`, `word_embed_proj_dim` is set to
        `projection_dim` so vLLM's `inputs_embeds` buffer is wide enough to
        hold both text token embeddings and projected multimodal embeddings.
        """
        extra: dict[str, Any] = {}
        if self.projection_dim > self.text_dim:
            extra["word_embed_proj_dim"] = self.projection_dim
        return MistralContrastiveTextConfig(
            vocab_size=self.text_vocab_size,
            hidden_size=self.text_dim,
            num_hidden_layers=self.text_num_hidden_layers,
            num_attention_heads=self.text_num_attention_heads,
            num_key_value_heads=self.text_num_attention_heads,
            head_dim=self.text_head_dim,
            intermediate_size=self.text_intermediate_size,
            rms_norm_eps=self.text_norm_eps,
            rope_theta=self.text_rope_theta,
            max_position_embeddings=self.max_position_embeddings,
            **extra,
        )
