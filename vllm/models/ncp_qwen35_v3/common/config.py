# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HuggingFace model configurations for NCP Qwen3.5 v3 text and vision-language.

Purpose and Design
------------------
Defines ``NCPQwen35V3Config`` for the three-tower NCP language model (encoder,
predictor, decoder) and ``NCPQwen35V3VLConfig`` for its vision-language wrapper
combining a Qwen3.5 vision transformer with input-layer token fusion and 1D
positional embeddings. ``shift_tokens`` is mandatory and determines
``concept_stride = shift_tokens + 1``. MLA rotary parameters are constructed
explicitly from ``rotary_base`` and ``mla_rotary_percent`` so MLA rotates its
full positional sub-head while GDN layers retain their partial rotary factor.

Public Classes
--------------
- ``NCPQwen35V3Config(PretrainedConfig)``:
  Configuration carrying tower depths, GDN and absorbed MLA dimensions,
  codebook parameters, MUDD block sizes, and derived ``concept_stride``,
  ``qk_head_dim``, and ``mla_rope_parameters``.
- ``NCPQwen35V3VLConfig(PretrainedConfig)``:
  Composite configuration holding ``text_config`` (``NCPQwen35V3Config``),
  ``vision_config`` (``Qwen3VLVisionConfig``), optional ``projector_config``,
  and multimodal special token IDs. Exposes ``get_text_config()`` and
  ``concept_stride`` for engine scheduling and hybrid cache sizing.

Usage
-----
::

    config = NCPQwen35V3Config.from_pretrained(checkpoint_dir)
    vl_config = NCPQwen35V3VLConfig.from_pretrained(vl_checkpoint_dir)
    stride = vl_config.concept_stride
"""

from typing import Any

from transformers import PretrainedConfig
from transformers.models.qwen3_vl.configuration_qwen3_vl import (
    Qwen3VLVisionConfig,
)


class NCPQwen35V3Config(PretrainedConfig):
    model_type = "ncp_qwen35_v3"

    def __init__(
        self,
        shift_tokens: int | None = None,
        head_dim: int = 256,
        hidden_size: int = 4096,
        intermediate_size: int = 12288,
        vocab_size: int = 248320,
        encoder_layers: int = 8,
        predictor_layers: int = 16,
        decoder_layers: int = 8,
        mla_period: int = 4,
        num_attention_heads: int = 24,
        q_lora_rank: int = 1536,
        kv_lora_rank: int = 512,
        qk_pos_emb_head_dim: int = 64,
        v_head_dim: int = 256,
        linear_num_key_heads: int = 16,
        linear_num_value_heads: int = 32,
        linear_key_head_dim: int = 128,
        linear_value_head_dim: int = 128,
        linear_conv_kernel_dim: int = 4,
        num_codebooks: int = 32,
        codebook_size: int = 128,
        layernorm_epsilon: float = 1.0e-6,
        mudd_epsilon: float = 1.0e-6,
        cross_mudd_epsilon: float = 1.0e-6,
        concept_route_epsilon: float = 1.0e-5,
        rotary_base: float = 10_000_000.0,
        rotary_percent: float = 0.25,
        mla_rotary_percent: float = 1.0,
        hidden_act: str = "silu",
        max_position_embeddings: int = 8192,
        original_max_position_embeddings: int | None = None,
        rope_parameters: dict | None = None,
        self_mudd_block_size: int = 4,
        cross_mudd_block_size: int = 4,
        encoder_cross_num_sources: int | None = None,
        predictor_cross_num_sources: int | None = None,
        **kwargs,
    ) -> None:
        if shift_tokens is None:
            raise ValueError(
                "shift_tokens must be specified in the checkpoint configuration"
            )
        kwargs.setdefault("architectures", ["NCPQwen35V3ForCausalLM"])
        kwargs.setdefault("tie_word_embeddings", False)
        # PretrainedConfig.__init__ standardizes rope_parameters using these attributes.
        rope_scaling = kwargs.pop("rope_scaling", None)
        if rope_parameters is None and rope_scaling is not None:
            rope_parameters = rope_scaling
        if rope_parameters is not None:
            rope_parameters = dict(rope_parameters)
        if (
            original_max_position_embeddings is None
            and isinstance(rope_parameters, dict)
            and rope_parameters.get("original_max_position_embeddings")
            is not None
        ):
            original_max_position_embeddings = int(
                rope_parameters["original_max_position_embeddings"]
            )
        self.max_position_embeddings = int(max_position_embeddings)
        if original_max_position_embeddings is not None:
            self.original_max_position_embeddings = int(
                original_max_position_embeddings
            )
        effective_theta = float(
            kwargs["rope_theta"]
            if kwargs.get("rope_theta") is not None
            else rotary_base
        )
        self.rotary_base = effective_theta
        kwargs["rope_theta"] = effective_theta
        self.rope_parameters = rope_parameters
        super().__init__(**kwargs)

        self.shift_tokens = int(shift_tokens)
        self.concept_stride = self.shift_tokens + 1
        self.head_dim = int(head_dim)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.vocab_size = int(vocab_size)
        self.encoder_layers = int(encoder_layers)
        self.predictor_layers = int(predictor_layers)
        self.decoder_layers = int(decoder_layers)
        self.mla_period = int(mla_period)
        self.num_attention_heads = int(num_attention_heads)
        self.q_lora_rank = int(q_lora_rank)
        self.kv_lora_rank = int(kv_lora_rank)
        self.qk_pos_emb_head_dim = int(qk_pos_emb_head_dim)
        self.qk_head_dim = self.head_dim - self.qk_pos_emb_head_dim
        self.v_head_dim = int(v_head_dim)
        self.linear_num_key_heads = int(linear_num_key_heads)
        self.linear_num_value_heads = int(linear_num_value_heads)
        self.linear_key_head_dim = int(linear_key_head_dim)
        self.linear_value_head_dim = int(linear_value_head_dim)
        self.linear_conv_kernel_dim = int(linear_conv_kernel_dim)
        self.num_codebooks = int(num_codebooks)
        self.codebook_size = int(codebook_size)
        self.layernorm_epsilon = float(layernorm_epsilon)
        self.mudd_epsilon = float(mudd_epsilon)
        self.cross_mudd_epsilon = float(cross_mudd_epsilon)
        self.concept_route_epsilon = float(concept_route_epsilon)
        self.rotary_percent = float(rotary_percent)
        self.mla_rotary_percent = float(mla_rotary_percent)
        self.hidden_act = str(hidden_act)
        self.mla_rope_parameters = dict(self.rope_parameters or {})
        self.mla_rope_parameters.setdefault("rope_theta", self.rotary_base)
        self.mla_rope_parameters["partial_rotary_factor"] = float(
            mla_rotary_percent
        )
        self.self_mudd_block_size = int(self_mudd_block_size)
        self.cross_mudd_block_size = int(cross_mudd_block_size)
        self.encoder_cross_num_sources = encoder_cross_num_sources
        self.predictor_cross_num_sources = predictor_cross_num_sources

        if self.qk_head_dim <= 0:
            raise ValueError(
                f"head_dim {self.head_dim} must exceed qk_pos_emb_head_dim "
                f"{self.qk_pos_emb_head_dim}"
            )
        if self.hidden_size % self.num_codebooks:
            raise ValueError(
                f"hidden_size {self.hidden_size} must be divisible by "
                f"num_codebooks {self.num_codebooks}"
            )


class SageNCPConfig(NCPQwen35V3Config):
    """Configuration alias for Sage-NCP checkpoints."""

    model_type = "sage_ncp"

    def __init__(self, **kwargs) -> None:
        kwargs.setdefault("architectures", ["SageNCPForCausalLM"])
        super().__init__(**kwargs)


class NCPQwen35V3VLConfig(PretrainedConfig):
    model_type = "ncp_qwen35_v3_vl"
    sub_configs = {
        "text_config": NCPQwen35V3Config,
        "vision_config": Qwen3VLVisionConfig,
    }

    def __init__(
        self,
        text_config: NCPQwen35V3Config | dict[str, Any] | None = None,
        vision_config: Qwen3VLVisionConfig | dict[str, Any] | None = None,
        projector_config: dict[str, Any] | None = None,
        image_token_id: int = 248056,
        video_token_id: int = 248057,
        vision_start_token_id: int = 248053,
        vision_end_token_id: int = 248054,
        **kwargs: Any,
    ) -> None:
        if text_config is None:
            text_config = NCPQwen35V3Config(shift_tokens=3)
        elif isinstance(text_config, dict):
            text_config = NCPQwen35V3Config(**text_config)
        if vision_config is None:
            vision_config = Qwen3VLVisionConfig(
                out_hidden_size=text_config.hidden_size,
                deepstack_visual_indexes=[],
            )
        elif isinstance(vision_config, dict):
            vision_dict = dict(vision_config)
            if vision_dict.get("deepstack_visual_indexes") is None:
                vision_dict["deepstack_visual_indexes"] = []
            vision_config = Qwen3VLVisionConfig(**vision_dict)

        self.text_config = text_config
        self.vision_config = vision_config
        self.projector_config = (
            dict(projector_config) if projector_config is not None else None
        )
        self.image_token_id = int(image_token_id)
        self.video_token_id = int(video_token_id)
        self.vision_start_token_id = int(vision_start_token_id)
        self.vision_end_token_id = int(vision_end_token_id)

        kwargs.setdefault(
            "architectures", ["NCPQwen35V3VLForConditionalGeneration"]
        )
        kwargs.setdefault("tie_word_embeddings", False)
        super().__init__(**kwargs)

        self._validate()

    def _validate(self) -> None:
        text = self.text_config
        vision = self.vision_config
        if vision.out_hidden_size != text.hidden_size:
            raise ValueError(
                f"vision_config.out_hidden_size ({vision.out_hidden_size}) "
                f"must match text_config.hidden_size ({text.hidden_size})"
            )
        if vision.spatial_merge_size <= 0:
            raise ValueError(
                "vision_config.spatial_merge_size must be positive, "
                f"got {vision.spatial_merge_size}"
            )
        if getattr(vision, "deepstack_visual_indexes", None):
            raise ValueError(
                "NCP-VL uses input-layer fusion and requires "
                "deepstack_visual_indexes to be empty"
            )
        if self.projector_config is not None:
            proj = self.projector_config
            if (
                proj.get("vision_hidden_size", vision.hidden_size)
                != vision.hidden_size
                or proj.get("text_hidden_size", text.hidden_size)
                != text.hidden_size
                or proj.get("spatial_merge_size", vision.spatial_merge_size)
                != vision.spatial_merge_size
            ):
                raise ValueError(
                    "projector_config dimensions must match vision_config "
                    "and text_config"
                )
            if proj.get("deepstack_visual_indexes"):
                raise ValueError(
                    "NCP-VL uses input-layer fusion and requires "
                    "projector_config.deepstack_visual_indexes to be empty"
                )
        if not 0 <= self.image_token_id < text.vocab_size or (
            self.image_token_id
            in (
                getattr(text, "pad_token_id", None),
                getattr(text, "eos_token_id", None),
            )
        ):
            raise ValueError(
                f"invalid image_token_id {self.image_token_id} for "
                f"vocab_size {text.vocab_size}"
            )

    def get_text_config(self, decoder: bool = False) -> NCPQwen35V3Config:
        del decoder
        return self.text_config

    @property
    def concept_stride(self) -> int:
        return self.text_config.concept_stride
