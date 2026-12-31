# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniCPM-o 5.5 multimodal understanding with a Qwen3.5 MoE backbone."""

from collections.abc import Iterable, Mapping
from functools import cached_property

import torch
from transformers import MiniCPMV4_6ImageProcessor

from vllm.config import VllmConfig
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import MultiModalFieldConfig

from .interfaces import MultiModalEmbeddings
from .minicpmo import (
    MiniCPMOAudioMixin,
    MiniCPMODummyInputsBuilder,
    MiniCPMOMultiModalProcessor,
    MiniCPMOProcessingInfo,
    _minicpmo_field_config,
)
from .minicpmv import _image_kwargs_from_video
from .minicpmv4_7 import (
    MiniCPMV4_7ForConditionalGeneration,
    MiniCPMV4_7MultiModalProcessor,
    MiniCPMV4_7ProcessingInfo,
)
from .module_mapping import MultiModelKeys
from .qwen3_5 import Qwen3_5_MoeMixtureOfExperts
from .utils import WeightsMapper, maybe_prefix


class MiniCPMO5_5ImageProcessor(MiniCPMV4_6ImageProcessor):
    def find_best_resize(self, image_size, scale_resolution, patch_size, **kwargs):
        # MiniCPM-o 5.5 aligns both dimensions to four patches. The requested
        # downsampling changes the token count, not the input pixel grid.
        if "downsample_mode" in kwargs:
            kwargs["downsample_mode"] = "16x"
        return super().find_best_resize(
            image_size, scale_resolution, patch_size, **kwargs
        )


class MiniCPMO5_5ProcessingInfo(MiniCPMOProcessingInfo, MiniCPMV4_7ProcessingInfo):
    def _get_checkpoint_image_processor(self, **kwargs: object):
        return self.get_image_processor(**kwargs)

    def get_supported_mm_processor_kwargs(self) -> dict[str, set[str]]:
        # Video frames go through the same image processor as still images.
        vision = set(self.get_image_processor().valid_kwargs.__annotations__)
        return {
            "images_kwargs": vision,
            "videos_kwargs": vision,
            "text_kwargs": set(),
            "audio_kwargs": {"chunk_input"},
        }

    def get_mm_max_tokens_per_item(
        self, seq_len: int, mm_counts: Mapping[str, int]
    ) -> Mapping[str, int]:
        return {
            **super().get_mm_max_tokens_per_item(seq_len, mm_counts),
            "audio": self.get_max_audio_tokens_per_chunk()
            * self.get_max_audio_chunks_with_most_features(),
        }

    @cached_property
    def _image_processor(self) -> MiniCPMV4_6ImageProcessor:
        # The vision path expects fused NaViT patches and target_sizes, while
        # the checkpoint's omni processor returns a nested per-image list.
        config = self.get_hf_config()
        return MiniCPMO5_5ImageProcessor(
            patch_size=config.vision_config.patch_size,
            scale_resolution=config.slice_config.scale_resolution,
            max_slice_nums=self.get_image_max_slice_num(),
            downsample_mode=config.downsample_mode,
        )

    def get_image_processor(self, **kwargs: object):
        return self._image_processor


class MiniCPMO5_5MultiModalProcessor(
    MiniCPMOMultiModalProcessor, MiniCPMV4_7MultiModalProcessor[MiniCPMOProcessingInfo]
):
    def _get_mm_fields_config(
        self, hf_inputs, hf_processor_mm_kwargs: Mapping[str, object]
    ) -> Mapping[str, MultiModalFieldConfig]:
        fields = _minicpmo_field_config(hf_inputs)
        fields.update(
            MiniCPMV4_7MultiModalProcessor[
                MiniCPMOProcessingInfo
            ]._get_mm_fields_config(self, hf_inputs, hf_processor_mm_kwargs)
        )
        return fields


@MULTIMODAL_REGISTRY.register_processor(
    MiniCPMO5_5MultiModalProcessor,
    info=MiniCPMO5_5ProcessingInfo,
    dummy_inputs=MiniCPMODummyInputsBuilder,
)
class MiniCPMO5_5(
    MiniCPMOAudioMixin,
    MiniCPMV4_7ForConditionalGeneration,
    Qwen3_5_MoeMixtureOfExperts,
):
    # The omni processor uses norm_mean/norm_std, which the device path ignores.
    supports_mm_device_do_normalize = False
    packed_modules_mapping = MiniCPMV4_7ForConditionalGeneration.packed_modules_mapping
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "llm.": "language_model.",
            "vpm.vit_merger.": "vit_merger.",
            # The official AWQ and GPTQ checkpoints keep the legacy merger names
            # and store two window merger modules that the model does not use.
            "resampler.mlp.0.mlp.0.": "merger.mlp.0.linear_1.",
            "resampler.mlp.0.mlp.2.": "merger.mlp.0.linear_2.",
            "vit_merger.layer_norm2.": None,
            "vit_merger.mlp.": None,
            "resampler.": "merger.",
            "tts.": None,
        }
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        self.embed_dim = vllm_config.model_config.hf_text_config.hidden_size
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        with self._mark_tower_model(vllm_config, "audio"):
            self.apm = self.init_audio_module(
                vllm_config=vllm_config, prefix=maybe_prefix(prefix, "apm")
            )
        self.set_moe_parameters()

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("audio"):
            return MiniCPMO5_5ProcessingInfo.audio_pattern
        return MiniCPMV4_7ForConditionalGeneration.get_placeholder_str(modality, i)

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        embeddings: list[torch.Tensor] = []
        for key, value in kwargs.items():
            if value is None:
                continue
            if key in ("audio_features", "audio_embeds"):
                audio = self._parse_and_validate_audio_input(**kwargs)
                assert audio is not None
                embeddings.extend(self._process_audio_input(audio))
            elif key in ("pixel_values", "image_embeds"):
                image = self._parse_and_validate_vision_input(**kwargs)
                assert image is not None
                embeddings.extend(
                    self._process_vision_input(image, kwargs.get("use_vit_merger"))
                )
            elif key in ("video_pixel_values", "video_embeds"):
                video = self._parse_and_validate_vision_input(
                    **_image_kwargs_from_video(kwargs)
                )
                assert video is not None
                embeddings.extend(
                    self._process_vision_input(
                        video, kwargs.get("video_use_vit_merger")
                    )
                )
        return embeddings

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return MiniCPMV4_7ForConditionalGeneration.load_weights(self, weights)

    def get_mm_mapping(self) -> MultiModelKeys:
        return MultiModelKeys.from_string_field(
            language_model="language_model",
            connector=["vit_merger", "merger", "audio_projection_layer"],
            tower_model=["vpm", "apm"],
        )
