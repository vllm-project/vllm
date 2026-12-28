# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cosmos4 VLM with audio for vLLM v0.34.0.

``Cosmos4ForConditionalGeneration`` uses the ``cosmos4`` model type.

Composition:

* language model: ``Cosmos4ForCausalLM`` of this package, fed merged embeddings and
  3-row positions.
* vision: stock ``Qwen3_VisionTransformer`` built from ``cosmos4_vision``
  (no DeepStack).
* audio: stock ``Qwen3OmniMoeAudioEncoder`` read before its own output projection
  (the checkpoint's ``pre_projection`` mode), then the Cosmos projector
  ``LayerNorm -> Linear -> GELU -> Linear``.

Prompt layout and positions follow training. An image is ``<|vision_start|>`` pads
``<|vision_end|>``. A video uses ``<t seconds><|vision_start|>`` pads
``<|vision_end|>`` per temporal patch, with no outer markers. An audio clip is
``<audio_start>`` pads ``<audio_end>`` with 13 pads per second. The audio track of a
video (``use_audio_in_video``) is laid out as a separate audio clip directly after
its video (``cosmos4_audio_in_video.py``). Vision pads get grid positions on the
height and width rows. Every other token, audio included, advances all three rows
by one.

Each image or video uses the checkpoint's per-item processor settings.
The server or request can override them through mm_processor_kwargs.
Load the whole clip for checkpoint frame sampling. With sampling disabled,
a scalar fps sets the timeline for a single complete clip. Multiple videos
keep their individual rates.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import torch
from torch import nn
from transformers import BatchFeature, ProcessorMixin, WhisperFeatureExtractor
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import (
    Qwen3OmniMoeAudioEncoderConfig,
)

from vllm import envs
from vllm.config import VllmConfig
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.inputs import MultiModalDataDict
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.models import cosmos4_media_policy as media_policy
from vllm.model_executor.models.cosmos4 import Cosmos4ForCausalLM
from vllm.model_executor.models.cosmos4_audio_in_video import add_video_audio_blocks
from vllm.model_executor.models.cosmos4_positions import mrope_positions
from vllm.model_executor.models.cosmos4_weight_map import CHECKPOINT_PREFIXES
from vllm.model_executor.models.interfaces import MultiModalEmbeddings
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.qwen3_omni_moe_thinker import Qwen3OmniMoeAudioEncoder
from vllm.model_executor.models.qwen3_vl import (
    Qwen3_VisionTransformer,
    Qwen3VLDummyInputsBuilder,
    Qwen3VLForConditionalGeneration,
    Qwen3VLMultiModalDataParser,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)
from vllm.model_executor.models.utils import WeightsMapper, maybe_prefix
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldConfig,
    MultiModalKwargsItems,
)
from vllm.multimodal.parse import AudioProcessorItems, MultiModalDataItems
from vllm.multimodal.processing import PromptReplacement, PromptUpdate, TimingContext
from vllm.multimodal.processing.inputs import ProcessorInputs
from vllm.multimodal.processing.processor import (
    HFMultiModalInputs,
    MultiModalProcessingResult,
    PlaceholderFeaturesInfo,
)
from vllm.sequence import IntermediateTensors
from vllm.tokenizers import cached_tokenizer_from_config
from vllm.transformers_utils.configs.cosmos4 import Cosmos4Config

logger = init_logger(__name__)

AUDIO_PLACEHOLDER = "<audio_start><audio_pad><audio_end>"
_AUDIO_FIELDS = ("audio_features", "audio_feature_lengths", "audio_token_lengths")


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
            # The longest clip the server decodes. Items over the budget get a 400.
            tokens["audio"] = min(
                seq_len,
                media_policy.audio_token_ceiling(envs.VLLM_MAX_AUDIO_DECODE_DURATION_S),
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
            return_attention_mask=True,
            padding_side="right",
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

    @staticmethod
    def _expands_only_video_token(hf_processor: ProcessorMixin) -> bool:
        # Training replaced the whole placeholder
        # ``<|vision_start|><|video_pad|><|vision_end|>`` with per-patch blocks.
        # Keeping the outer markers would add two tokens per video.
        del hf_processor
        return False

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
            audios = mm_items.get_items(
                "audio", AudioProcessorItems
            ).get_all()  # mono 16 kHz waveforms
            extracted = self.info.get_audio_feature_extractor()(
                audios,
                sampling_rate=media_policy.AUDIO_SAMPLING_RATE,
                return_tensors="pt",
                return_attention_mask=True,
                padding=True,
                truncation=False,
            )
            features = extracted["input_features"].to(torch.float32)  # [A,128,T]
            lengths = extracted["attention_mask"].sum(dim=1, dtype=torch.long)  # [A]
            result["audio_features"] = [
                clip[:, : int(length)].transpose(0, 1).contiguous()  # [T,128]
                for clip, length in zip(features, lengths, strict=True)
            ]
            result["audio_feature_lengths"] = lengths
            result["audio_token_lengths"] = torch.tensor(
                [media_policy.audio_token_length(int(length)) for length in lengths],
                dtype=torch.long,
            )  # [A]
        return result

    def _get_mm_fields_config(
        self, hf_inputs: BatchFeature, hf_processor_mm_kwargs: Mapping[str, object]
    ) -> Mapping[str, MultiModalFieldConfig]:
        return {
            **super()._get_mm_fields_config(hf_inputs, hf_processor_mm_kwargs),
            **{name: MultiModalFieldConfig.batched("audio") for name in _AUDIO_FIELDS},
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

            def audio_replacement(item_idx: int) -> list[int]:
                length = out_mm_kwargs["audio"][item_idx]["audio_token_lengths"].data
                assert isinstance(length, torch.Tensor)
                return [audio_pad] * int(length)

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
    """Qwen3-Omni audio encoder that returns the ``ln_post`` output.

    The checkpoint carries ``proj1`` and ``proj2``, so keep both and discard their
    output.
    """

    def forward(
        self,
        input_features: torch.Tensor,  # [128,T_total]
        feature_lens: torch.Tensor,  # [A]
        aftercnn_lens: torch.Tensor,  # [A]
    ) -> torch.Tensor:  # [tokens_total,d_model]
        captured: list[torch.Tensor] = []

        def capture(module: nn.Module, args: tuple[torch.Tensor, ...]) -> None:
            del module
            captured.append(args[0])

        handle = self.proj1.register_forward_pre_hook(capture)
        try:
            super().forward(input_features, feature_lens, aftercnn_lens)
        finally:
            handle.remove()
        return captured[0]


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
class Cosmos4ForConditionalGeneration(Qwen3VLForConditionalGeneration):
    hf_to_vllm_mapper: WeightsMapper = WeightsMapper(
        orig_to_new_prefix=dict(CHECKPOINT_PREFIXES)
    )

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("audio"):
            return AUDIO_PLACEHOLDER
        return super().get_placeholder_str(modality, i)

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        nn.Module.__init__(self)
        self.model_config = vllm_config.model_config
        config: Cosmos4Config = self.model_config.hf_config
        self.config = config
        self.multimodal_config = self.model_config.get_multimodal_config()
        self._tokenizer = cached_tokenizer_from_config(self.model_config)
        self.use_data_parallel = self.multimodal_config.mm_encoder_tp_mode == "data"
        self._init_video_pruning(self.multimodal_config)
        if config.vision_config.deepstack_visual_indexes:
            raise ValueError(
                "Cosmos4 has no DeepStack; deepstack_visual_indexes must be empty"
            )
        self.use_deepstack = False
        self.deepstack_num_level = 0
        self.visual_dim = config.vision_config.out_hidden_size
        self.multiscale_dim = 0

        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = Qwen3_VisionTransformer(
                config.vision_config,
                norm_eps=getattr(config, "rms_norm_eps", 1e-6),
                quant_config=vllm_config.quant_config,
                input_norm=build_mm_input_norm(self.model_config),
                prefix=maybe_prefix(prefix, "visual"),
            )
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
        audio_features: torch.Tensor | Sequence[torch.Tensor],  # A clips of [T,128]
        audio_feature_lengths: torch.Tensor | Sequence[torch.Tensor],  # [A]
    ) -> tuple[torch.Tensor, ...]:  # A tensors of [tokens,D]
        tower = self.audio_tower
        lengths = torch.as_tensor(
            [int(length) for length in audio_feature_lengths], dtype=torch.long
        )  # [A]
        clips = [
            clip[: int(length)]
            for clip, length in zip(audio_features, lengths, strict=True)
        ]
        packed = (
            torch.cat(clips, dim=0)
            .transpose(0, 1)
            .to(device=tower.device, dtype=tower.dtype)
        )  # [128,T_total]
        token_lengths = torch.tensor(
            [media_policy.audio_token_length(int(length)) for length in lengths]
        )  # [A]
        hidden = tower(
            packed,
            feature_lens=lengths.to(tower.device),
            aftercnn_lens=token_lengths.to(tower.device),
        )  # [tokens_total,d_model]
        projected = self.audio_projector(
            hidden.to(self.audio_projector.linear_fc1.weight.dtype)
        )
        return projected.split(token_lengths.tolist())

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings | None:
        if "audio_features" in kwargs:
            return self._embed_audio(
                kwargs["audio_features"], kwargs["audio_feature_lengths"]
            )  # type: ignore[arg-type]
        return super().embed_multimodal(**kwargs)

    def forward(
        self,
        input_ids: torch.Tensor | None,  # [N]
        positions: torch.Tensor,  # [3,N]
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,  # [N,D]
        **kwargs: object,
    ) -> torch.Tensor | tuple[torch.Tensor, list[torch.Tensor]]:  # [N,D] per state
        del intermediate_tensors, kwargs
        return self.language_model(
            input_ids=input_ids, positions=positions, inputs_embeds=inputs_embeds
        )

    def get_mm_mapping(self) -> MultiModelKeys:
        return MultiModelKeys.from_string_field(
            language_model="language_model",
            connector=["visual.merger", "audio_projector"],
            tower_model=["visual.", "audio_tower."],
        )
