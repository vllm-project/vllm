# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from transformers import PreTrainedConfig


class MistralContrastiveConfig(PreTrainedConfig):
    """Config of `mistralai/Mistral-Multimodal-Embed-1B`.

    The checkpoint prefixes the text tower fields with `text_`; they are also
    exposed under the standard names, which vLLM reads to size the KV cache.
    The checkpoint sets no maximum length (the reference never truncates).
    """

    model_type = "mistral_contrastive"

    def __init__(
        self,
        projection_dim: int = 1024,
        text_vocab_size: int = 131072,
        text_dim: int = 1792,
        text_intermediate_size: int = 4864,
        text_num_hidden_layers: int = 14,
        text_num_attention_heads: int = 14,
        text_head_dim: int = 128,
        text_norm_eps: float = 1e-5,
        text_rope_theta: float = 1_000_000.0,
        vision_dim: int = 1024,
        vision_intermediate_size: int = 4096,
        vision_num_hidden_layers: int = 24,
        vision_num_attention_heads: int = 8,
        vision_head_dim: int = 128,
        vision_norm_eps: float = 1e-5,
        vision_rope_theta: float = 10_000.0,
        num_channels: int = 3,
        patch_size: int = 14,
        spatial_merge_size: int = 2,
        ln_pre: bool = True,
        **kwargs,
    ):
        if not ln_pre:
            raise ValueError("Checkpoints without `ln_pre` are not supported.")
        if vision_norm_eps != 1e-5:
            # The vision tower reuses Pixtral's ViT, which hardcodes this eps
            raise ValueError(
                f"Only vision_norm_eps=1e-5 is supported, got {vision_norm_eps}."
            )
        if vision_dim != vision_num_attention_heads * vision_head_dim:
            raise ValueError(
                f"{vision_dim=} must equal "
                f"{vision_num_attention_heads=} * {vision_head_dim=}."
            )

        self.projection_dim = projection_dim
        self.text_vocab_size = text_vocab_size
        self.text_dim = text_dim
        self.text_intermediate_size = text_intermediate_size
        self.text_num_hidden_layers = text_num_hidden_layers
        self.text_num_attention_heads = text_num_attention_heads
        self.text_head_dim = text_head_dim
        self.text_norm_eps = text_norm_eps
        self.text_rope_theta = text_rope_theta
        self.vision_dim = vision_dim
        self.vision_intermediate_size = vision_intermediate_size
        self.vision_num_hidden_layers = vision_num_hidden_layers
        self.vision_num_attention_heads = vision_num_attention_heads
        self.vision_head_dim = vision_head_dim
        self.vision_norm_eps = vision_norm_eps
        self.vision_rope_theta = vision_rope_theta
        self.num_channels = num_channels
        self.patch_size = patch_size
        self.spatial_merge_size = spatial_merge_size
        self.ln_pre = ln_pre

        # Text tower under the standard (Llama) names
        self.vocab_size = text_vocab_size
        self.hidden_size = text_dim
        self.intermediate_size = text_intermediate_size
        self.num_hidden_layers = text_num_hidden_layers
        self.num_attention_heads = text_num_attention_heads
        self.num_key_value_heads = text_num_attention_heads
        self.head_dim = text_head_dim
        self.hidden_act = "silu"
        self.rms_norm_eps = text_norm_eps
        self.rope_parameters = {"rope_type": "default", "rope_theta": text_rope_theta}

        kwargs.setdefault("architectures", ["MistralContrastiveModel"])
        super().__init__(**kwargs)
