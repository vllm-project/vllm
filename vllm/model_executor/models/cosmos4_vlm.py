# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Cosmos4 VLM with audio for vLLM v0.34.0 (``Cosmos4ForConditionalGeneration``, ``model_type`` ``cosmos4``).

Composition:

* language model: ``Cosmos4ForCausalLM`` of this package, fed merged embeddings and 3-row positions;
* vision: stock ``Qwen3_VisionTransformer`` built from ``cosmos4_vision`` (no DeepStack);
* audio: stock ``Qwen3OmniMoeAudioEncoder`` read before its own output projection (the checkpoint's
  ``pre_projection`` mode), then the Cosmos projector ``LayerNorm -> Linear -> GELU -> Linear``.

Prompt layout and positions are those of training: an image is ``<|vision_start|>`` pads
``<|vision_end|>``; a video is, per temporal patch, ``<t seconds><|vision_start|>`` pads
``<|vision_end|>`` with no outer markers; an audio clip is ``<audio_start>`` pads ``<audio_end>`` with
13 pads per second. The audio track of a video (``use_audio_in_video``) is laid out as a separate audio
clip directly after its video (``cosmos4_audio_in_video.py``). Vision pads get grid positions on the height and width rows; every other token,
audio included, advances all three rows by one.

Media sizes follow the training budgets (``cosmos4_media_policy.py``) unless the request or the server sets
its own image size or video sampling through ``mm_processor_kwargs``. The video rule needs the frames
of the whole clip, i.e. ``--media-io-kwargs '{"video":{"num_frames":-1,"fps":-1}}'``, and the processor
cache must stay off (``--mm-processor-cache-gb 0``) because an item's size depends on the other items
of its request. For the same reason an item's cache identity carries its share of the budget
(``_get_mm_hashes``): the engine's encoder cache is keyed by that identity, and the same image sent
with a different number of other images has a different size.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from vllm.model_executor.models import cosmos4_media_policy as media_policy
from vllm.model_executor.models.cosmos4_audio_in_video import add_video_audio_blocks
from vllm.transformers_utils.configs.cosmos4 import Cosmos4Config
from vllm.model_executor.models.cosmos4 import Cosmos4ForCausalLM
from vllm.model_executor.models.cosmos4_positions import mrope_positions
from vllm.model_executor.models.cosmos4_weight_map import CHECKPOINT_PREFIXES
from torch import nn
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import resize
from transformers import BatchFeature, ProcessorMixin, WhisperFeatureExtractor
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeAudioEncoderConfig
from vllm import envs
from vllm.config import VllmConfig
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.inputs import MultiModalDataDict, MultiModalHashes
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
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
from vllm.multimodal.inputs import MultiModalFeatureSpec, MultiModalFieldConfig, MultiModalKwargsItems
from vllm.multimodal.parse import AudioProcessorItems, MultiModalDataItems, VideoProcessorItems
from vllm.multimodal.processing import PromptReplacement, PromptUpdate
from vllm.multimodal.processing.inputs import ProcessorInputs
from vllm.multimodal.processing.processor import (
    HFMultiModalInputs,
    MultiModalProcessingResult,
    PlaceholderFeaturesInfo,
)
from vllm.sequence import IntermediateTensors
from vllm.tokenizers import cached_tokenizer_from_config

logger = init_logger(__name__)

AUDIO_PLACEHOLDER = "<audio_start><audio_pad><audio_end>"
_AUDIO_FIELDS = ("audio_features", "audio_feature_lengths", "audio_token_lengths")
# Request or server settings that replace the training media budgets.
_IMAGE_SIZE_KEYS = frozenset({"size", "min_pixels", "max_pixels"})
_VIDEO_SAMPLING_KEYS = frozenset(
    {"size", "min_pixels", "max_pixels", "fps", "num_frames", "do_sample_frames", "do_resize"}
)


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

    def get_mm_max_tokens_per_item(self, seq_len: int, mm_counts: Mapping[str, int]) -> Mapping[str, int]:
        tokens = dict(super().get_mm_max_tokens_per_item(seq_len, mm_counts))
        if self.has_audio():
            # The longest clip the server decodes; vLLM answers 400 to an item above its encoder budget.
            tokens["audio"] = min(seq_len, media_policy.audio_token_ceiling(envs.VLLM_MAX_AUDIO_DECODE_DURATION_S))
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
        return super().get_dummy_text(mm_counts) + AUDIO_PLACEHOLDER * mm_counts.get("audio", 0)

    def get_dummy_mm_data(
        self, seq_len: int, mm_counts: Mapping[str, int], mm_options: MultiModalDummyOptions
    ) -> MultiModalDataDict:
        data = super().get_dummy_mm_data(seq_len, mm_counts, mm_options)
        samples = media_policy.AUDIO_SAMPLING_RATE * media_policy.AUDIO_CHUNK_SECONDS
        data["audio"] = [np.zeros(samples, dtype=np.float32) for _ in range(mm_counts.get("audio", 0))]
        return data


class Cosmos4MultiModalProcessor(Qwen3VLMultiModalProcessor):
    @staticmethod
    def _expands_only_video_token(hf_processor: ProcessorMixin) -> bool:
        # Training replaced the whole ``<|vision_start|><|video_pad|><|vision_end|>`` placeholder by the
        # per-patch blocks; keeping the outer markers would add two tokens per video.
        del hf_processor
        return False

    def _configured(self, hf_kwargs: Mapping[str, object], scope: str, keys: frozenset[str]) -> bool:
        """Whether the request or the server sets any of ``keys``, flat or inside ``scope``."""
        server = self.info.ctx.model_config.get_multimodal_config().mm_processor_kwargs or {}
        for source in (hf_kwargs, server):
            scoped = source.get(scope)
            if keys & source.keys() or (isinstance(scoped, Mapping) and keys & scoped.keys()):
                return True
        return False

    def _get_mm_hashes(self, inputs: ProcessorInputs) -> MultiModalHashes:
        # Under the training budgets the size of an image or a video depends on the other items of its
        # request (``_get_hf_mm_inputs``), which the stock identity (content + request kwargs) does not
        # see. The engine's encoder cache would then meet the same identity with a different number of
        # embeddings and fail the request, or reuse embeddings of another size.
        hashes = dict(super()._get_mm_hashes(inputs))
        mm_items, hf_kwargs = inputs.mm_data_items, inputs.hf_processor_mm_kwargs
        vision_config = self.info.get_hf_config().vision_config
        images = mm_items.get_count("image", strict=False)
        if images and "image" in hashes and not self._configured(hf_kwargs, "images_kwargs", _IMAGE_SIZE_KEYS):
            share = media_policy.image_max_pixels(images, vision_config.patch_size, vision_config.spatial_merge_size)
            hashes["image"] = [media_policy.budget_scoped_id(item, share) for item in hashes["image"]]
        videos = mm_items.get("video")
        if (
            isinstance(videos, VideoProcessorItems)
            and "video" in hashes
            and not self._configured(hf_kwargs, "videos_kwargs", _VIDEO_SAMPLING_KEYS)
        ):
            durations = [
                float(item[1].get("duration") or 0.0) if isinstance(item, tuple) and item[1] else 0.0
                for item in videos.get_all()
            ]
            budgets = media_policy.video_token_budgets(durations)
            hashes["video"] = [
                media_policy.budget_scoped_id(item, budget)
                for item, budget in zip(hashes["video"], budgets, strict=True)
            ]
        return hashes

    def _get_hf_mm_inputs(
        self, mm_items: MultiModalDataItems, hf_processor_mm_kwargs: Mapping[str, object]
    ) -> HFMultiModalInputs:
        hf_data, hf_kwargs, passthrough_data = super()._get_hf_mm_inputs(mm_items, hf_processor_mm_kwargs)
        hf_kwargs = dict(hf_kwargs)
        vision_config = self.info.get_hf_config().vision_config
        patch_size, merge_size = vision_config.patch_size, vision_config.spatial_merge_size

        images = hf_data.get("images")
        if images and not self._configured(hf_kwargs, "images_kwargs", _IMAGE_SIZE_KEYS):
            hf_kwargs["images_kwargs"] = {
                **dict(hf_kwargs.get("images_kwargs") or {}),  # type: ignore[call-overload]
                "max_pixels": media_policy.image_max_pixels(len(images), patch_size, merge_size),
                "min_pixels": self.info.get_image_processor().size["shortest_edge"],
            }

        videos = hf_data.get("videos")
        if videos and not self._configured(hf_kwargs, "videos_kwargs", _VIDEO_SAMPLING_KEYS):
            min_side = int(np.sqrt(self.info.get_image_processor().size["shortest_edge"]))
            budgets = media_policy.video_token_budgets([float(meta.get("duration") or 0.0) for _, meta in videos])
            hf_data = {
                **hf_data,
                "videos": [
                    _size_video_as_in_training(
                        frames,
                        metadata,
                        token_budget=budget,
                        patch_size=patch_size,
                        merge_size=merge_size,
                        temporal_patch_size=vision_config.temporal_patch_size,
                        min_height_width=min_side,
                    )
                    for (frames, metadata), budget in zip(videos, budgets, strict=True)
                ],
            }
            hf_kwargs["videos_kwargs"] = {
                **dict(hf_kwargs.get("videos_kwargs") or {}),  # type: ignore[call-overload]
                "do_sample_frames": False,
                "do_resize": False,
            }
        return HFMultiModalInputs(hf_data, hf_kwargs, passthrough_data)

    def _apply_hf_processor_main(self, mm_items: MultiModalDataItems, hf_kwargs: Mapping[str, object]) -> BatchFeature:
        vision_items = MultiModalDataItems({key: value for key, value in mm_items.items() if key != "audio"})
        result = super()._apply_hf_processor_main(vision_items, hf_kwargs)
        if mm_items.get_count("audio", strict=False):
            audios = mm_items.get_items("audio", AudioProcessorItems).get_all()  # mono 16 kHz waveforms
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
                [media_policy.audio_token_length(int(length)) for length in lengths], dtype=torch.long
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
        updates = list(super()._get_prompt_updates(mm_items, hf_processor_mm_kwargs, out_mm_kwargs))
        audio = self.info.get_hf_config().cosmos_audio
        if audio is not None:
            audio_pad = int(audio["token_ids"][1])

            def audio_replacement(item_idx: int) -> list[int]:
                return [audio_pad] * int(out_mm_kwargs["audio"][item_idx]["audio_token_lengths"].data)

            updates.append(PromptReplacement(modality="audio", target=[audio_pad], replacement=audio_replacement))
        return updates

    def _maybe_apply_prompt_updates(
        self, mm_items: MultiModalDataItems, mm_res: MultiModalProcessingResult
    ) -> tuple[list[int], Mapping[str, list[PlaceholderFeaturesInfo]]]:
        # ``use_audio_in_video`` adds the audio track of each video as an audio item, but the chat template
        # writes an audio block only for an audio content part. Write the missing blocks after their videos
        # (the layout of a separate audio part following its video) before the placeholders are expanded.
        config = self.info.get_hf_config()
        audio_count = mm_items.get_count("audio", strict=False)
        if config.cosmos_audio is not None and audio_count:
            audio_start, audio_pad, audio_end = (int(token) for token in config.cosmos_audio["token_ids"])
            prompt_ids = add_video_audio_blocks(
                mm_res.prompt_ids,
                video_placeholder=[config.vision_start_token_id, config.video_token_id, config.vision_end_token_id],
                audio_block=[audio_start, audio_pad, audio_end],
                audio_pad_id=audio_pad,
                audio_count=audio_count,
            )
            mm_res = mm_res._replace(prompt_ids=prompt_ids)
        return super()._maybe_apply_prompt_updates(mm_items, mm_res)


def _size_video_as_in_training(
    frames: np.ndarray,
    metadata: Mapping[str, Any],
    *,
    token_budget: int,
    patch_size: int,
    merge_size: int,
    temporal_patch_size: int,
    min_height_width: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Sample and resize the loaded frames of one video with the training decoder's rule.

    Args:
        frames: Loaded frames, ``[T,H,W,3]`` uint8.
        metadata: vLLM video metadata: source ``fps``, ``total_num_frames``, ``duration`` and the
            source ``frames_indices`` of the loaded frames.
        token_budget: Vision tokens this video may use.
        patch_size: Vision patch size.
        merge_size: Spatial merge size.
        temporal_patch_size: Frames per temporal patch.
        min_height_width: Side of the smallest image the processor accepts.

    Returns:
        The kept frames ``[T',H',W',3]`` uint8 and the metadata naming their source indices.
    """
    frames = np.asarray(frames)
    loaded = frames.shape[0]
    source_indices = list(metadata.get("frames_indices") or range(loaded))
    if loaded < temporal_patch_size:
        repeat = [0] * temporal_patch_size
        frames, source_indices, loaded = frames[repeat], [source_indices[0]] * temporal_patch_size, temporal_patch_size
    source_fps = float(metadata.get("fps") or 0.0)
    duration = float(metadata.get("duration") or 0.0)
    # Frames loaded sparsely have their own rate; with the whole clip loaded this is the source rate.
    loaded_fps = source_fps if loaded == metadata.get("total_num_frames") or duration <= 0 else loaded / duration
    if loaded_fps <= 0:
        raise ValueError("video metadata has no frame rate; pass fps or num_frames in mm_processor_kwargs")
    plan = media_policy.plan_video(
        loaded,
        loaded_fps,
        int(frames.shape[1]),
        int(frames.shape[2]),
        patch_size=patch_size,
        merge_size=merge_size,
        temporal_patch_size=temporal_patch_size,
        min_height_width=min_height_width,
        token_budget=token_budget,
    )
    kept = torch.from_numpy(frames[plan.frame_positions]).permute(0, 3, 1, 2)  # [T',3,H,W] uint8
    if (plan.height, plan.width) != tuple(kept.shape[2:]):
        kept = resize(kept, [plan.height, plan.width], interpolation=InterpolationMode.BICUBIC, antialias=True)
    sized_metadata = {
        **metadata,
        "frames_indices": [source_indices[position] for position in plan.frame_positions],
        "do_sample_frames": False,
    }
    return kept.permute(0, 2, 3, 1).contiguous().numpy(), sized_metadata  # [T',H',W',3]


class Cosmos4AudioEncoder(Qwen3OmniMoeAudioEncoder):
    """Qwen3-Omni audio encoder returning the ``ln_post`` output instead of its own projection.

    ``proj1`` and ``proj2`` stay because the checkpoint carries them; their output is discarded.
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

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:  # [N,input] -> [N,output]
        return self.linear_fc2(self.act_fn(self.linear_fc1(self.norm(hidden_states))))


@MULTIMODAL_REGISTRY.register_processor(
    Cosmos4MultiModalProcessor, info=Cosmos4ProcessingInfo, dummy_inputs=Cosmos4DummyInputsBuilder
)
class Cosmos4ForConditionalGeneration(Qwen3VLForConditionalGeneration):
    hf_to_vllm_mapper: WeightsMapper = WeightsMapper(orig_to_new_prefix=dict(CHECKPOINT_PREFIXES))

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
            raise ValueError("Cosmos4 has no DeepStack; deepstack_visual_indexes must be empty")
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
                raise ValueError("Cosmos4 audio is served only in the pre_projection encoder mode")
            encoder_config = Qwen3OmniMoeAudioEncoderConfig(**audio["encoder_config"])
            self.audio_token_id = int(config.cosmos_audio["token_ids"][1])
            with self._mark_tower_model(vllm_config, "audio"):
                self.audio_tower = Cosmos4AudioEncoder(encoder_config, prefix=maybe_prefix(prefix, "audio_tower"))
                self.audio_projector = Cosmos4AudioProjector(
                    encoder_config.d_model, int(audio["projection_hidden_size"]), int(audio["out_hidden_size"])
                )
        with self._mark_language_model(vllm_config):
            self.language_model = Cosmos4ForCausalLM(
                vllm_config=vllm_config.with_hf_config(config.text_config, architectures=["Cosmos4ForCausalLM"]),
                prefix=maybe_prefix(prefix, "language_model"),
            )

    def get_mrope_input_positions(
        self, input_tokens: list[int], mm_features: list[MultiModalFeatureSpec]
    ) -> tuple[torch.Tensor, int]:  # [3,N], decode-step offset
        merge_size = self.config.vision_config.spatial_merge_size
        grids: list[tuple[int, int]] = []
        spans: list[tuple[int, int]] = []  # placeholder range of the media item of each grid
        for feature in sorted(mm_features, key=lambda item: item.mm_position.offset):
            if feature.modality == "audio" or feature.data is None:  # audio tokens are positioned like text
                continue
            frames, height, width = feature.data[f"{feature.modality}_grid_thw"].data.tolist()
            grids.extend([(height // merge_size, width // merge_size)] * frames)
            offset = int(feature.mm_position.offset)
            spans.extend([(offset, offset + int(feature.mm_position.length))] * frames)
        pad_ids = (self.config.image_token_id, self.config.video_token_id)
        # Pad ids outside every media placeholder come from request text that spells a pad token; they
        # are positioned as text instead of failing the engine step (see ``mrope_positions``).
        stray = sum(token in pad_ids for token in input_tokens) - sum(height * width for height, width in grids)
        if stray > 0:
            logger.warning("%d vision pad ids of the prompt are outside its media; positioned as text", stray)
        positions, delta = mrope_positions(input_tokens, grids, pad_ids, spans)
        return torch.from_numpy(positions), delta

    def _embed_audio(
        self,
        audio_features: torch.Tensor | Sequence[torch.Tensor],  # A clips of [T,128]
        audio_feature_lengths: torch.Tensor | Sequence[torch.Tensor],  # [A]
    ) -> tuple[torch.Tensor, ...]:  # A tensors of [tokens,D]
        tower = self.audio_tower
        lengths = torch.as_tensor([int(length) for length in audio_feature_lengths], dtype=torch.long)  # [A]
        clips = [clip[: int(length)] for clip, length in zip(audio_features, lengths, strict=True)]
        packed = torch.cat(clips, dim=0).transpose(0, 1).to(device=tower.device, dtype=tower.dtype)  # [128,T_total]
        token_lengths = torch.tensor([media_policy.audio_token_length(int(length)) for length in lengths])  # [A]
        hidden = tower(
            packed, feature_lens=lengths.to(tower.device), aftercnn_lens=token_lengths.to(tower.device)
        )  # [tokens_total,d_model]
        projected = self.audio_projector(hidden.to(self.audio_projector.linear_fc1.weight.dtype))
        return projected.split(token_lengths.tolist())

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings | None:
        if "audio_features" in kwargs:
            return self._embed_audio(kwargs["audio_features"], kwargs["audio_feature_lengths"])  # type: ignore[arg-type]
        return super().embed_multimodal(**kwargs)

    def forward(
        self,
        input_ids: torch.Tensor | None,  # [N]
        positions: torch.Tensor,  # [3,N]
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,  # [N,D]
        **kwargs: object,
    ) -> torch.Tensor:  # [N,D]
        del intermediate_tensors, kwargs
        return self.language_model(input_ids=input_ids, positions=positions, inputs_embeds=inputs_embeds)

    def get_mm_mapping(self) -> MultiModelKeys:
        return MultiModelKeys.from_string_field(
            language_model="language_model",
            connector=["visual.merger", "audio_projector"],
            tower_model=["visual.", "audio_tower."],
        )
