# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral Multimodal Embed, a text/image dual encoder.

- Text tower: Mistral-style causal decoder with interleaved 1D RoPE; the
  embedding is the projected hidden state of the EOS token, which the
  tokenizer appends, so `LAST` pooling picks it.
- Vision tower: Pixtral-style ViT (2D RoPE, native aspect ratio), 2x2 patch
  merger, max-pool over the merged tokens, then a projection.

As for CLIP, a request is either text-only or image-only, and an image request
becomes a single placeholder token that receives the image embedding.

The text hidden size is larger than `projection_dim`, the size of the runner's
`inputs_embeds` buffer, so the text tower embeds its own tokens from the raw
`input_ids` and the buffer only carries image embeddings.

Differences from the reference implementation:

- The reference pools the first EOS and rejects a sequence without one; vLLM
  pools the last token. Results match when the prompt ends with its only EOS,
  which holds for text prompts, but not when the text contains a literal
  `</s>` or a token prompt does not end with EOS.
- Images with an alpha channel are composited onto white and EXIF orientation
  is applied by vLLM's media loader; the reference drops alpha and ignores
  EXIF.
- Video inputs (the temporal encoder) are not supported.
"""

import dataclasses
from collections.abc import Iterable, Mapping, Sequence
from functools import cached_property
from typing import cast

import cv2
import numpy as np
import regex as re
import torch
import torch.nn as nn
from PIL import Image
from transformers import BatchFeature

from vllm.config import ModelConfig, VllmConfig, get_current_vllm_config
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.inputs import MultiModalDataDict, MultiModalInput
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.pooler import DispatchPooler
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.models.clip import (
    dual_encoder_has_text_tokens,
    merge_dual_encoder_text_and_vision,
)
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsMultiModal,
    SupportsQuant,
)
from vllm.model_executor.models.interfaces_base import default_pooling_type
from vllm.model_executor.models.llama import LlamaAttention, LlamaDecoderLayer
from vllm.model_executor.models.pixtral import (
    PatchMerger,
    VisionEncoderArgs,
    VisionTransformer,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import MultiModalDataItems
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    ProcessorInputs,
    PromptIndexTargets,
    PromptReplacement,
    PromptUpdate,
    TimingContext,
)
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.configs.mistral_contrastive import (
    MistralContrastiveConfig,
)

IMAGE_MEAN = (0.48145466, 0.4578275, 0.40821073)
IMAGE_STD = (0.26862954, 0.26130258, 0.27577711)
IMAGE_TRANSFORMS = ("keep_ratio", "squash", "center_crop")

# Bounds the peak memory of the ViT: each image is a single placeholder token
# for the scheduler, so one step can bring up to `max_num_seqs` images.
MAX_PATCHES_PER_VIT_CALL = 16384


def get_image_options(
    model_config: ModelConfig, request_kwargs: Mapping[str, object]
) -> tuple[str, int]:
    """The `(transform, size)` of the image preprocessing.

    Defaults come from `preprocessor_config.json`, overridden by the
    `mm_processor_kwargs` of the engine and then of the request.
    """
    mm_config = model_config.get_multimodal_config()
    options = {
        "transform": "keep_ratio",
        "size": 448,
        "use_cv2_resize": True,
        **model_config.hf_image_processor_config,
        **mm_config.merge_mm_processor_kwargs(request_kwargs),
    }
    transform, size = options["transform"], options["size"]
    grid_unit = _get_grid_unit(model_config.hf_config)

    if transform not in IMAGE_TRANSFORMS:
        raise ValueError(
            f"Unknown image transform {transform!r}; expected one of "
            f"{IMAGE_TRANSFORMS}."
        )
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise ValueError(f"Image size must be a positive integer, got {size!r}.")
    if transform != "keep_ratio" and size % grid_unit:
        raise ValueError(
            f"The {transform!r} transform needs a size that is a multiple of "
            f"{grid_unit}, got {size}."
        )
    if not options["use_cv2_resize"]:
        raise ValueError("Only the cv2 resize (`use_cv2_resize=True`) is supported.")

    return transform, size


def _get_grid_unit(config: MistralContrastiveConfig) -> int:
    return config.patch_size * config.spatial_merge_size


def _get_max_image_side(model_config: ModelConfig) -> int:
    _, size = get_image_options(model_config, {})
    grid_unit = _get_grid_unit(model_config.hf_config)
    return -(-size // grid_unit) * grid_unit


def preprocess_image(
    image: Image.Image, transform: str, size: int, grid_unit: int
) -> torch.Tensor:
    """Image -> normalized `(3, H, W)` float32 tensor, as in the reference."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
    height, width = arr.shape[:2]

    if transform == "squash":
        new_h = new_w = size
    elif transform == "center_crop":
        scale = size / min(height, width)
        new_h, new_w = round(height * scale), round(width * scale)
    else:
        # Longest side to `size`, then round each side up to the grid unit
        scale = size / max(height, width)
        new_h = -(-max(round(height * scale), 1) // grid_unit) * grid_unit
        new_w = -(-max(round(width * scale), 1) // grid_unit) * grid_unit

    arr = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    if transform == "center_crop":
        top, left = int(round((new_h - size) / 2)), int(round((new_w - size) / 2))
        arr = arr[top : top + size, left : left + size]

    arr = (arr - np.asarray(IMAGE_MEAN, np.float32)) / np.asarray(IMAGE_STD, np.float32)
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


class MistralContrastiveProcessingInfo(BaseProcessingInfo):
    def get_hf_config(self) -> MistralContrastiveConfig:
        return self.ctx.get_hf_config(MistralContrastiveConfig)

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"image": 1}

    def get_num_image_tokens(self, *, image_width: int, image_height: int) -> int:
        # The whole image is pooled into one embedding
        return 1

    def get_max_image_tokens(self) -> int:
        return 1


class MistralContrastiveDummyInputsBuilder(
    BaseDummyInputsBuilder[MistralContrastiveProcessingInfo]
):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return ""

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> MultiModalDataDict:
        side = _get_max_image_side(self.info.ctx.model_config)
        return {
            "image": self._get_dummy_images(
                width=side,
                height=side,
                num_images=mm_counts.get("image", 0),
                overrides=mm_options.get("image"),
            )
        }


class MistralContrastiveMultiModalProcessor(
    BaseMultiModalProcessor[MistralContrastiveProcessingInfo]
):
    @cached_property
    def image_token_id(self) -> int:
        # Any non-special id works: its embedding is replaced by the image one
        special_ids = set(self.info.get_tokenizer().all_special_ids)
        return next(i for i in range(len(special_ids) + 1) if i not in special_ids)

    def apply(
        self, inputs: ProcessorInputs, timing_ctx: TimingContext
    ) -> MultiModalInput:
        if inputs.mm_data_items:
            special_tokens = self.info.get_tokenizer().all_special_ids
            if all(tok in special_tokens for tok in inputs.prompt):
                inputs = dataclasses.replace(inputs, prompt=[])
            else:
                raise ValueError(
                    "Mistral Multimodal Embed accepts text-only or image-only "
                    "inputs, not both. Pass an image with an empty prompt."
                )
        return super().apply(inputs, timing_ctx)

    def _call_hf_processor(
        self,
        hf_data: Mapping[str, object],
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        # The checkpoint's image processor is remote code, so it is
        # reimplemented here
        model_config = self.info.ctx.model_config
        transform, size = get_image_options(model_config, hf_kwargs)
        max_side = _get_max_image_side(model_config)
        if size > max_side:
            raise ValueError(
                f"Image size {size} exceeds the maximum of {max_side} set at "
                "startup; raise it with `--mm-processor-kwargs`."
            )

        grid_unit = _get_grid_unit(self.info.get_hf_config())
        pixel_values = [
            preprocess_image(
                img
                if isinstance(img, Image.Image)
                else Image.fromarray(np.asarray(img)),
                transform,
                size,
                grid_unit,
            )
            for img in cast(Iterable[object], hf_data["images"])
        ]
        return BatchFeature({"pixel_values": pixel_values}, tensor_type=None)

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        return dict(pixel_values=MultiModalFieldConfig.batched("image"))

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        return [
            PromptReplacement(
                modality="image",
                target=PromptIndexTargets.start(),
                replacement=[self.image_token_id],
            )
        ]


class MistralContrastiveTextAttention(LlamaAttention):
    def _init_rotary_emb(
        self,
        config: MistralContrastiveConfig,
        quant_config: QuantizationConfig | None,
    ) -> None:
        # The checkpoint sets no maximum length, so size the RoPE cache to
        # `max_model_len`; the reference rotates interleaved pairs (GPT-J style)
        self.rotary_emb = get_rope(
            self.head_dim,
            max_position=get_current_vllm_config().model_config.max_model_len,
            rope_parameters=config.rope_parameters,
            is_neox_style=False,
        )


class MistralContrastiveTextModel(nn.Module):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: MistralContrastiveConfig = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=f"{prefix}.embed_tokens",
        )
        self.layers = nn.ModuleList(
            LlamaDecoderLayer(
                vllm_config=vllm_config,
                prefix=f"{prefix}.layers.{i}",
                attn_layer_type=MistralContrastiveTextAttention,
            )
            for i in range(config.num_hidden_layers)
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # Applied to every token; the pooler keeps the last one
        self.text_projection = ReplicatedLinear(
            config.hidden_size,
            config.projection_dim,
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.text_projection",
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        hidden_states = self.embed_input_ids(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states, _ = self.norm(hidden_states, residual)
        return self.text_projection(hidden_states)


class MistralContrastiveVisionModel(VisionTransformer):
    def __init__(
        self,
        config: MistralContrastiveConfig,
        max_image_side: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        args = VisionEncoderArgs(
            hidden_size=config.vision_dim,
            num_channels=config.num_channels,
            image_size=max_image_side,  # Sizes the 2D RoPE table
            patch_size=config.patch_size,
            intermediate_size=config.vision_intermediate_size,
            num_hidden_layers=config.vision_num_hidden_layers,
            num_attention_heads=config.vision_num_attention_heads,
            rope_theta=config.vision_rope_theta,
            image_token_id=-1,  # Unused
            spatial_merge_size=config.spatial_merge_size,
        )
        super().__init__(args, quant_config=quant_config, prefix=prefix)

        dim, eps = config.vision_dim, config.vision_norm_eps
        self.pre_mm_projector_norm = RMSNorm(dim, eps=eps)
        self.patch_merger = PatchMerger(dim, config.spatial_merge_size)
        self.contrastive_pre_norm = RMSNorm(dim, eps=eps)
        self.visual_projection = ReplicatedLinear(
            dim,
            config.projection_dim,
            bias=False,
            quant_config=quant_config,
            return_bias=False,
            prefix=f"{prefix}.visual_projection",
        )

    def get_image_features(self, images: list[torch.Tensor]) -> torch.Tensor:
        """`(3, H, W)` images -> `(num_images, projection_dim)` embeddings."""
        grid_sizes = [
            (img.shape[-2] // self.patch_size, img.shape[-1] // self.patch_size)
            for img in images
        ]
        feats = self.pre_mm_projector_norm(torch.cat(self(images)))
        merged = self.contrastive_pre_norm(self.patch_merger(feats, grid_sizes))
        merge = self.args.spatial_merge_size
        counts = [(h // merge) * (w // merge) for h, w in grid_sizes]
        pooled = torch.stack([x.amax(dim=0) for x in merged.split(counts)])
        return self.visual_projection(pooled)


@default_pooling_type(seq_pooling_type="LAST")
@MULTIMODAL_REGISTRY.register_processor(
    MistralContrastiveMultiModalProcessor,
    info=MistralContrastiveProcessingInfo,
    dummy_inputs=MistralContrastiveDummyInputsBuilder,
)
class MistralContrastiveModel(nn.Module, SupportsMultiModal, SupportsQuant):
    is_pooling_model = True
    # The text tower embeds its own tokens: its hidden size does not fit the
    # `projection_dim`-sized `inputs_embeds` buffer
    requires_raw_input_tokens = True

    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_regex={
            re.compile(rf"^vision_model\.layers\.(\d+)\.{old}\."): (
                rf"vision_model.transformer.layers.\1.{new}."
            )
            for old, new in (
                ("self_attn", "attention"),
                ("mlp", "feed_forward"),
                ("input_layernorm", "attention_norm"),
                ("post_attention_layernorm", "ffn_norm"),
            )
        },
        orig_to_new_stacked={
            ".q_proj": (".qkv_proj", "q"),
            ".k_proj": (".qkv_proj", "k"),
            ".v_proj": (".qkv_proj", "v"),
            ".gate_proj": (".gate_up_proj", 0),
            ".up_proj": (".gate_up_proj", 1),
        },
    )

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("image"):
            return None

        raise ValueError("Only image modality is supported")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        model_config = vllm_config.model_config
        config: MistralContrastiveConfig = model_config.hf_config
        self.config = config

        with self._mark_language_model(vllm_config):
            self.text_model = MistralContrastiveTextModel(
                vllm_config=vllm_config, prefix=maybe_prefix(prefix, "text_model")
            )

        with self._mark_tower_model(vllm_config, "image"):
            self.vision_model = MistralContrastiveVisionModel(
                config,
                _get_max_image_side(model_config),
                quant_config=vllm_config.quant_config,
                prefix=maybe_prefix(prefix, "vision_model"),
            )

        pooler_config = model_config.pooler_config
        assert pooler_config is not None
        self.pooler = DispatchPooler.for_embedding(pooler_config)

        # Set in embed_input_ids; consumed by forward
        self._has_text_tokens = True
        self._mm_token_mask: torch.Tensor | None = None

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        pixel_values = kwargs.pop("pixel_values", None)
        if pixel_values is None:
            return []

        # Encode in chunks of at most MAX_PATCHES_PER_VIT_CALL patches
        chunks: list[list[torch.Tensor]] = [[]]
        num_patches = 0
        for image in cast(Iterable[torch.Tensor], pixel_values):
            n = image.shape[-2] * image.shape[-1] // self.vision_model.patch_size**2
            if chunks[-1] and num_patches + n > MAX_PATCHES_PER_VIT_CALL:
                chunks.append([])
                num_patches = 0
            chunks[-1].append(image)
            num_patches += n

        embeds = torch.cat([self.vision_model.get_image_features(c) for c in chunks])
        return list(embeds.unsqueeze(1))  # One token per image

    def _embed_text_input_ids(self, input_ids, embed_input_ids, *, is_multimodal):
        # Never read: text tokens are embedded by the text tower in forward
        return torch.empty(
            input_ids.shape[0],
            self.config.projection_dim,
            dtype=self.vision_model.dtype,
            device=input_ids.device,
        )

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        has_mm_embeddings = (
            multimodal_embeddings is not None and len(multimodal_embeddings) > 0
        )
        self._mm_token_mask = is_multimodal
        self._has_text_tokens = dual_encoder_has_text_tokens(
            has_mm_embeddings, is_multimodal
        )

        # This is to satisfy the type checker for each overload
        if multimodal_embeddings is None or is_multimodal is None:
            return super().embed_input_ids(input_ids)

        return super().embed_input_ids(
            input_ids,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        if intermediate_tensors is not None:
            raise RuntimeError("PP is not supported for this model")

        has_text_tokens, mm_token_mask = self._has_text_tokens, self._mm_token_mask
        self._has_text_tokens, self._mm_token_mask = True, None

        if inputs_embeds is not None and not has_text_tokens:
            return inputs_embeds

        assert input_ids is not None
        text_features = self.text_model(input_ids, positions)
        if inputs_embeds is None:
            return text_features

        return merge_dual_encoder_text_and_vision(
            text_features, inputs_embeds, mm_token_mask
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        # The temporal encoder only serves video inputs, which are not supported
        loader = AutoWeightsLoader(
            self, ignore_unexpected_prefixes=["temporal_encoder.", "logit_scale"]
        )
        return loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
