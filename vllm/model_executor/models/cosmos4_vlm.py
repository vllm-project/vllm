# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cosmos4 vision-language model with optional audio.

`Cosmos4ForConditionalGeneration` uses the `cosmos4` model type.

Composition:

* language model: `Cosmos4ForCausalLM` of this package, fed merged embeddings and
  3-row positions.
* vision: stock `Qwen3_VisionTransformer` built from `cosmos4_vision`
  (no DeepStack).
* audio: stock `Qwen3OmniMoeAudioEncoder` read before its own output projection
  (the checkpoint's `pre_projection` mode), then the Cosmos projector
  `LayerNorm -> Linear -> GELU -> Linear`.

Prompt layout and positions follow training. An image is `<|vision_start|>` pads
`<|vision_end|>`. A video uses `<t seconds><|vision_start|>` pads
`<|vision_end|>` per temporal patch, with no outer markers. An audio clip is
`<audio_start>` pads `<audio_end>` with 13 pads per second. The audio track of a
video (`use_audio_in_video`) is laid out as a separate audio clip directly after
its video (`cosmos4_audio_in_video.py`). Vision pads get grid positions on the
height and width rows. Every other token, audio included, advances all three rows
by one.

Each image or video uses the checkpoint's per-item processor settings.
The server or request can override them through mm_processor_kwargs.
Load the whole clip for checkpoint frame sampling. With sampling disabled,
a scalar fps sets the timeline for a single complete clip. Multiple videos
keep their individual rates.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import torch
from torch import nn
from transformers import BatchFeature, WhisperFeatureExtractor
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoderConfig,
)

from vllm import envs
from vllm.config import VllmConfig
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.exceptions import VLLMValidationError
from vllm.inputs import MultiModalDataDict, MultiModalHashes
from vllm.logger import init_logger
from vllm.model_executor.models import cosmos4_media_policy as media_policy
from vllm.model_executor.models.cosmos4 import Cosmos4ForCausalLM
from vllm.model_executor.models.cosmos4_audio_in_video import add_video_audio_blocks
from vllm.model_executor.models.cosmos4_positions import mrope_positions
from vllm.model_executor.models.cosmos4_weight_map import CHECKPOINT_PREFIXES
from vllm.model_executor.models.interfaces import MultiModalEmbeddings
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.qwen2_audio import audio_lengths, audio_prompt_update
from vllm.model_executor.models.qwen3_omni_moe_thinker import Qwen3OmniMoeAudioEncoder
from vllm.model_executor.models.qwen3_vl import (
    Qwen3VLBase,
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalDataParser,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)
from vllm.model_executor.models.utils import WeightsMapper, maybe_prefix
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.cache import BaseMultiModalProcessorCache
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldConfig,
    MultiModalKwargsItems,
)
from vllm.multimodal.parse import AudioProcessorItems, MultiModalDataItems
from vllm.multimodal.processing import (
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
    TimingContext,
)
from vllm.multimodal.processing.inputs import ProcessorInputs
from vllm.multimodal.processing.processor import (
    HFMultiModalInputs,
    MultiModalIsCached,
    MultiModalProcessingResult,
    PlaceholderFeaturesInfo,
)
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.configs.cosmos4 import Cosmos4Config

logger = init_logger(__name__)

AUDIO_PLACEHOLDER = "<audio_start><audio_pad><audio_end>"


class Cosmos4ProcessingInfo(Qwen3VLProcessingInfo):
    def get_hf_config(self) -> Cosmos4Config:
        return self.ctx.get_hf_config(Cosmos4Config)

    def has_audio(self) -> bool:
        return self.get_hf_config().cosmos_audio is not None

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        limits = dict(super().get_supported_mm_limits())
        if self.has_audio():
            limits["audio"] = None
        return limits

    def get_data_parser(self) -> Qwen3VLMultiModalDataParser:
        return Qwen3VLMultiModalDataParser(
            self.get_hf_config().vision_config.spatial_merge_size,
            target_sr=media_policy.AUDIO_SAMPLING_RATE,
            target_channels=1,
            video_needs_metadata=True,
            expected_hidden_size=self._get_expected_hidden_size(),
            allow_missing_mm_embeddings=self.allow_missing_mm_embeddings,
        )

    def get_mm_max_tokens_per_item(
        self, seq_len: int, mm_counts: Mapping[str, int]
    ) -> Mapping[str, int]:
        tokens = dict(super().get_mm_max_tokens_per_item(seq_len, mm_counts))
        if self.has_audio():
            seconds = envs.VLLM_MAX_AUDIO_DECODE_DURATION_S
            tokens["audio"] = (
                min(seq_len, media_policy.audio_token_ceiling(seconds))
                if seconds > 0
                else seq_len
            )
        return tokens

    def get_audio_feature_extractor(self) -> WhisperFeatureExtractor:
        """Mel frontend of training: no padding to a fixed window, no truncation."""
        return WhisperFeatureExtractor(
            feature_size=media_policy.AUDIO_MEL_BINS,
            sampling_rate=media_policy.AUDIO_SAMPLING_RATE,
            hop_length=media_policy.AUDIO_HOP_LENGTH,
            chunk_length=media_policy.AUDIO_CHUNK_SECONDS,
            n_fft=media_policy.AUDIO_FFT_SIZE,
            padding_value=0.0,
            dither=0.0,
        )


class Cosmos4DummyInputsBuilder(Qwen3VLDummyInputsBuilder):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return super().get_dummy_text(mm_counts) + AUDIO_PLACEHOLDER * mm_counts.get(
            "audio", 0
        )

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> MultiModalDataDict:
        data = dict(super().get_dummy_mm_data(seq_len, mm_counts, mm_options))
        samples = media_policy.AUDIO_SAMPLING_RATE * media_policy.AUDIO_CHUNK_SECONDS
        data["audio"] = [
            np.zeros(samples, dtype=np.float32)
            for _ in range(mm_counts.get("audio", 0))
        ]
        return data


class Cosmos4MultiModalProcessor(Qwen3VLMultiModalProcessor):
    info: Cosmos4ProcessingInfo

    # Training replaced the whole placeholder
    # ``<|vision_start|><|video_pad|><|vision_end|>`` with per-patch blocks.
    # Keeping the outer markers would add two tokens per video.
    _expands_only_video_token: bool = False

    def _cached_apply_hf_processor(
        self, inputs: ProcessorInputs, timing_ctx: TimingContext
    ) -> MultiModalProcessingResult:
        # Resolve before hashing. On a partial cache hit, just one clip may
        # reach the processor. Keep its encoded timeline distinct from a
        # single-video override for the same UUID.
        if inputs.mm_data_items.get_count("video", strict=False) > 1:
            kwargs = inputs.hf_processor_mm_kwargs
            options = self.info._merge_and_resolve_mm_processor_kwargs(kwargs).get(
                "videos_kwargs", {}
            )
            if options.get("do_sample_frames") is False and isinstance(
                options.get("fps"), (int, float)
            ):
                inputs = replace(
                    inputs,
                    hf_processor_mm_kwargs={
                        **kwargs,
                        "videos_kwargs": {**options, "fps": None},
                    },
                )
        return super()._cached_apply_hf_processor(inputs, timing_ctx)

    def _get_cache_missing_items(
        self,
        cache: BaseMultiModalProcessorCache,
        mm_data_items: MultiModalDataItems,
        mm_hashes: MultiModalHashes,
    ) -> tuple[MultiModalIsCached, MultiModalDataItems]:
        # Count the whole prompt before the cache removes hits, including UUIDs.
        audio = mm_data_items.get("audio")
        if isinstance(audio, AudioProcessorItems):
            media_policy.validate_audio_budget(
                audio_lengths(audio.get_all(), cache, mm_hashes["audio"])
            )
        return super()._get_cache_missing_items(cache, mm_data_items, mm_hashes)

    def _get_hf_mm_inputs(
        self, mm_items: MultiModalDataItems, hf_kwargs: Mapping[str, object]
    ) -> HFMultiModalInputs:
        inputs = super()._get_hf_mm_inputs(mm_items, hf_kwargs)
        videos = inputs.hf_data.get("videos")
        if not isinstance(videos, list) or len(videos) != 1:
            return inputs

        # Qwen3-VL reads timestamps from loader metadata when sampling is disabled.
        # Resolve scoped and flat overrides consistently.
        options = self.info._merge_and_resolve_mm_processor_kwargs(
            inputs.hf_kwargs
        ).get("videos_kwargs", {})
        fps = options.get("fps")
        if options.get("do_sample_frames") is False and isinstance(fps, (int, float)):
            frames, metadata = videos[0]
            inputs.hf_data["videos"] = [
                (frames, media_policy.preselected_metadata(metadata, len(frames), fps))
            ]
        return inputs

    def _apply_hf_processor_main(
        self, mm_items: MultiModalDataItems, hf_kwargs: Mapping[str, object]
    ) -> BatchFeature:
        vision_items = MultiModalDataItems(
            {key: value for key, value in mm_items.items() if key != "audio"}
        )
        result = super()._apply_hf_processor_main(vision_items, hf_kwargs)
        if mm_items.get_count("audio", strict=False):
            audios = mm_items.get_items("audio", AudioProcessorItems).get_all()
            samples = audio_lengths(audios)
            media_policy.validate_audio_budget(samples)
            if min(samples) <= media_policy.AUDIO_FFT_SIZE // 2:
                raise VLLMValidationError(
                    "Audio clip too short for Whisper reflection padding.",
                    parameter="audio",
                )
            # Batch padding changes the final frames of shorter clips.
            extractor = self.info.get_audio_feature_extractor()
            features = []
            for audio in audios:
                extracted = extractor(
                    np.asarray(audio),
                    sampling_rate=media_policy.AUDIO_SAMPLING_RATE,
                    return_tensors="pt",
                    padding="do_not_pad",
                    truncation=False,
                )
                features.append(extracted["input_features"][0].T.contiguous())
            lengths = torch.tensor([len(clip) for clip in features], device="cpu")
            result["audio_features"] = features
            result["audio_feature_lengths"] = lengths
            result["audio_token_lengths"] = media_policy.audio_token_length(lengths)
        return result

    def _get_mm_fields_config(
        self, hf_inputs: BatchFeature, hf_processor_mm_kwargs: Mapping[str, object]
    ) -> Mapping[str, MultiModalFieldConfig]:
        return {
            **super()._get_mm_fields_config(hf_inputs, hf_processor_mm_kwargs),
            "audio_features": MultiModalFieldConfig.batched("audio"),
            "audio_feature_lengths": MultiModalFieldConfig.batched(
                "audio", keep_on_cpu=True
            ),
            "audio_token_lengths": MultiModalFieldConfig.batched(
                "audio", keep_on_cpu=True
            ),
        }

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, Any],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        updates = list(
            super()._get_prompt_updates(mm_items, hf_processor_mm_kwargs, out_mm_kwargs)
        )
        audio = self.info.get_hf_config().cosmos_audio
        if audio is not None:
            audio_pad = int(audio["token_ids"][1])

            def audio_replacement(item_idx: int) -> PromptUpdateDetails:
                length = out_mm_kwargs["audio"][item_idx]["audio_token_lengths"].data
                assert isinstance(length, torch.Tensor)
                return audio_prompt_update(
                    mm_items, item_idx, [audio_pad] * int(length)
                )

            updates.append(
                PromptReplacement(
                    modality="audio", target=[audio_pad], replacement=audio_replacement
                )
            )
        return updates

    def _maybe_apply_prompt_updates(
        self, mm_items: MultiModalDataItems, mm_res: MultiModalProcessingResult
    ) -> tuple[list[int], Mapping[str, list[PlaceholderFeaturesInfo]]]:
        # ``use_audio_in_video`` adds each video's audio track as an item. The chat
        # template only writes blocks for audio content parts. Add missing blocks
        # directly after their videos before expanding the placeholders.
        config = self.info.get_hf_config()
        audio_count = mm_items.get_count("audio", strict=False)
        if config.cosmos_audio is not None and audio_count:
            audio_start, audio_pad, audio_end = (
                int(token) for token in config.cosmos_audio["token_ids"]
            )
            prompt_ids = add_video_audio_blocks(
                mm_res.prompt_ids,
                video_placeholder=[
                    config.vision_start_token_id,
                    config.video_token_id,
                    config.vision_end_token_id,
                ],
                audio_block=[audio_start, audio_pad, audio_end],
                audio_pad_id=audio_pad,
                audio_count=audio_count,
            )
            mm_res = mm_res._replace(prompt_ids=prompt_ids)
        return super()._maybe_apply_prompt_updates(mm_items, mm_res)


class Cosmos4AudioEncoder(Qwen3OmniMoeAudioEncoder):
    """Load both Qwen projections but feed the normalized states to Cosmos4."""

    def project_output(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states


class Cosmos4AudioProjector(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(input_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(input_size, hidden_size)
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(hidden_size, output_size)

    def forward(
        self, hidden_states: torch.Tensor
    ) -> torch.Tensor:  # [N,input] -> [N,output]
        return self.linear_fc2(self.act_fn(self.linear_fc1(self.norm(hidden_states))))


@MULTIMODAL_REGISTRY.register_processor(
    Cosmos4MultiModalProcessor,
    info=Cosmos4ProcessingInfo,
    dummy_inputs=Cosmos4DummyInputsBuilder,
)
class Cosmos4ForConditionalGeneration(Qwen3VLBase):
    hf_to_vllm_mapper: WeightsMapper = WeightsMapper(
        orig_to_new_prefix=dict(CHECKPOINT_PREFIXES)
    )

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("audio"):
            return AUDIO_PLACEHOLDER
        return super().get_placeholder_str(modality, i)

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        super().__init__()
        config: Cosmos4Config = vllm_config.model_config.hf_config
        if config.vision_config.deepstack_visual_indexes:
            raise ValueError(
                "Cosmos4 has no DeepStack; deepstack_visual_indexes must be empty"
            )
        self._init_vision(vllm_config, prefix)
        self.audio_token_id: int | None = None
        if config.cosmos_audio is not None:
            audio = config.cosmos_audio["config"]
            if audio.get("encoder_output_mode") != "pre_projection":
                raise ValueError(
                    "Cosmos4 audio is served only in the pre_projection encoder mode"
                )
            encoder_config = Qwen3OmniMoeAudioEncoderConfig(**audio["encoder_config"])
            self.audio_token_id = int(config.cosmos_audio["token_ids"][1])
            with self._mark_tower_model(vllm_config, "audio"):
                self.audio_tower = Cosmos4AudioEncoder(
                    encoder_config, prefix=maybe_prefix(prefix, "audio_tower")
                )
                self.audio_projector = Cosmos4AudioProjector(
                    encoder_config.d_model,
                    int(audio["projection_hidden_size"]),
                    int(audio["out_hidden_size"]),
                )
        with self._mark_language_model(vllm_config):
            self.language_model = Cosmos4ForCausalLM(
                vllm_config=vllm_config.with_hf_config(
                    config.text_config, architectures=["Cosmos4ForCausalLM"]
                ),
                prefix=maybe_prefix(prefix, "language_model"),
            )

    def get_mrope_input_positions(
        self, input_tokens: list[int], mm_features: list[MultiModalFeatureSpec]
    ) -> tuple[torch.Tensor, int]:  # [3,N], decode-step offset
        merge_size = self.config.vision_config.spatial_merge_size
        grids: list[tuple[int, int]] = []
        spans: list[
            tuple[int, int]
        ] = []  # placeholder range of the media item of each grid
        for feature in sorted(mm_features, key=lambda item: item.mm_position.offset):
            if (
                feature.modality == "audio" or feature.data is None
            ):  # audio tokens are positioned like text
                continue
            grid = feature.data[f"{feature.modality}_grid_thw"].data
            assert isinstance(grid, torch.Tensor)
            frames, height, width = grid.tolist()
            grids.extend([(height // merge_size, width // merge_size)] * frames)
            offset = int(feature.mm_position.offset)
            spans.extend([(offset, offset + int(feature.mm_position.length))] * frames)
        pad_ids = (self.config.image_token_id, self.config.video_token_id)
        # Request text can spell pad tokens outside all media placeholders.
        # Give those tokens text positions (see ``mrope_positions``).
        stray = sum(token in pad_ids for token in input_tokens) - sum(
            height * width for height, width in grids
        )
        if stray > 0:
            logger.warning(
                "%d vision pad ids of the prompt are outside its media; "
                "positioned as text",
                stray,
            )
        positions, delta = mrope_positions(input_tokens, grids, pad_ids, spans)
        return torch.from_numpy(positions), delta

    def _embed_audio(
        self,
        audio_features: torch.Tensor | Sequence[torch.Tensor],
        audio_feature_lengths: torch.Tensor | Sequence[torch.Tensor],
        audio_token_lengths: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        tower = self.audio_tower
        if not isinstance(audio_feature_lengths, torch.Tensor):
            audio_feature_lengths = torch.stack(tuple(audio_feature_lengths))
        if audio_token_lengths is None:
            audio_token_lengths = media_policy.audio_token_length(audio_feature_lengths)
        clips = [
            clip[:length]
            for clip, length in zip(
                audio_features, audio_feature_lengths.tolist(), strict=True
            )
        ]
        packed = torch.cat(clips).T.to(device=tower.device, dtype=tower.dtype)
        hidden = tower(packed, audio_feature_lengths, audio_token_lengths)
        projected = self.audio_projector(
            hidden.to(self.audio_projector.linear_fc1.weight.dtype)
        )
        return projected.split(audio_token_lengths.tolist())

    def embed_multimodal(self, **kwargs: Any) -> MultiModalEmbeddings | None:
        if "audio_features" in kwargs:
            return self._embed_audio(
                kwargs["audio_features"],
                kwargs["audio_feature_lengths"],
                kwargs.get("audio_token_lengths"),
            )
        return super().embed_multimodal(**kwargs)

    def forward(
        self,
        input_ids: torch.Tensor | None,  # [N]
        positions: torch.Tensor,  # [3,N]
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,  # [N,D]
        **kwargs: object,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:  # [N,D] per state
        del kwargs
        return self.language_model(
            input_ids=input_ids,
            positions=positions,
            inputs_embeds=inputs_embeds,
            intermediate_tensors=intermediate_tensors,
        )

    def get_mm_mapping(self) -> MultiModelKeys:
        return MultiModelKeys.from_string_field(
            language_model="language_model",
            connector=["visual.merger", "audio_projector"],
            tower_model=["visual.", "audio_tower."],
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        if isinstance(self.language_model, Cosmos4ForCausalLM):
            # AutoWeightsLoader calls the language model once per contiguous group.
            with self.language_model.track_expert_weights():
                return super().load_weights(weights)
        return super().load_weights(weights)
