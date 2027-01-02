# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only WeMM-Video: images, videos and audio in, text out.

WeMM-Video (https://huggingface.co/tencent/WeMM-Video-9B) is Qwen3.5 (dense or
MoE) with its stock vision tower plus an audio tower: a Whisper-large-v3
encoder whose output is cut into 0.1 s windows, each read by one learned query
of a two-layer BERT Q-Former and projected to the LLM width, so every 30 s
segment gives 300 audio tokens.

Prompts follow the reference processor. A clip is wrapped in
`<|audio_start|>`/`<|audio_end|>` with a `<t seconds>` stamp every second. A
video is a series of timestamped frame groups as in Qwen3-VL; with
`use_audio_in_video` each video takes the first clip after it as its
soundtrack, and each frame group carries its share of the soundtrack's tokens
right after its video tokens, inside the same `<|vision_start|>` span.
"""

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, cast

import numpy as np
import torch
from torch import nn
from transformers import (
    BatchFeature,
    Blip2QFormerConfig,
    Qwen3_5Config,
    Qwen3_5MoeConfig,
    WhisperConfig,
    WhisperFeatureExtractor,
)
from transformers.models.qwen3_vl import Qwen3VLProcessor

from vllm.config import VllmConfig
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.inputs import MultiModalDataDict
from vllm.models.qwen3_5 import (
    Qwen3_5ForConditionalGeneration,
    Qwen3_5MoeForConditionalGeneration,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldConfig,
    MultiModalKwargsItems,
)
from vllm.multimodal.parse import (
    AudioProcessorItems,
    MultiModalDataItems,
    VideoProcessorItems,
)
from vllm.multimodal.processing import (
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
)
from vllm.multimodal.processing.processor import (
    MultiModalProcessingResult,
    PlaceholderFeaturesInfo,
    ResolvedPromptUpdate,
)

from .blip2 import Blip2QFormerModel
from .interfaces import MultiModalEmbeddings
from .module_mapping import MultiModelKeys
from .qwen2_5_omni_thinker import (
    get_omni_modality_masks,
    may_interleave_audio_video,
    merge_interleaved_embeddings,
)
from .qwen3_vl import (
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalDataParser,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)
from .ultravox import _WHISPER_ENCODER_MAPPER
from .utils import AutoWeightsLoader, WeightsMapper, maybe_prefix
from .whisper import WhisperEncoder, _create_fake_bias_for_k_proj

# Defaults of the reference processor (`wemm_defaults` in processor_config.json).
_VIDEO_FPS = 2.0
_VIDEO_MIN_FRAMES = 4
_VIDEO_MAX_FRAMES = 128
_VIDEO_TOTAL_PIXELS = 24 * 1024 * 1024
_VIDEO_MIN_PIXELS = 4096
_VIDEO_MAX_TOKENS_PER_FRAME = 768
_TIMESTAMP_INTERVAL_SEC = 1.0

# Audio front end of the reference processor: 16 kHz mono, at least 1 s,
# cut into 30 s segments, each a 128 x 3000 log-mel spectrogram.
_SAMPLING_RATE = 16000
_SEGMENT_SECONDS = 30
_MIN_AUDIO_SAMPLES = _SAMPLING_RATE
# Clip length (10 min) that profiling reserves encoder cache for.
_MAX_AUDIO_SEGMENTS = 20

# Request options of the reference processor that the Qwen3-VL processor
# does not take.
_WEMM_ONLY_KWARGS = ("use_audio_in_video", "load_audio_from_video")


def _get(config: Any, key: str, default: Any = None) -> Any:
    if isinstance(config, Mapping):
        return config.get(key, default)
    return getattr(config, key, default)


def _item_value(value: object) -> float:
    assert isinstance(value, torch.Tensor)
    return value.item()


def _timestamp_ids(tokenizer: Any, seconds: float) -> list[int]:
    # Each stamp is encoded on its own, as the reference processor does.
    return tokenizer.encode(f"<{seconds:.1f} seconds>", add_special_tokens=False)


def audio_timestamp_groups(
    num_tokens: int,
    window: float,
    duration: float,
    interval: float = _TIMESTAMP_INTERVAL_SEC,
) -> tuple[list[int], list[float]]:
    """Split a clip's tokens into one group per timestamp, as in training.

    The real duration sets the number of stamps and of tokens that carry
    audio; the tokens of the silence padding the last segment go to the
    last group."""
    duration = min(duration, num_tokens * window)
    effective = max(1, min(num_tokens, math.ceil(duration / window - 1e-9)))
    num_groups = max(1, math.ceil(duration / interval - 1e-9))
    base, remainder = divmod(effective, num_groups)
    sizes = [base] * num_groups
    if remainder:
        step = num_groups / remainder
        for i in range(1, remainder + 1):
            sizes[min(num_groups - 1, math.floor(i * step) - 1)] += 1
    sizes[-1] += num_tokens - effective
    return sizes, [i * interval for i in range(num_groups)]


def soundtrack_group_sizes(
    num_tokens: int,
    num_groups: int,
    num_frames: int,
    duration: float,
    temporal_patch_size: int,
    window: float,
) -> list[int]:
    """Split a soundtrack's tokens over a video's frame groups, as in training:
    the frames are taken as spread evenly over the soundtrack."""
    sampled_fps = num_frames / duration if duration > 0 else 1.0
    tokens_per_group = temporal_patch_size / sampled_fps / window
    bounds = torch.floor(
        torch.arange(1, num_groups, dtype=torch.float32) * tokens_per_group
    ).long()
    bounds = torch.clamp(bounds, min=0, max=num_tokens).tolist()
    bounds = [0, *bounds, num_tokens]
    return [bounds[i + 1] - bounds[i] for i in range(num_groups)]


class WeMMVideoProcessingInfo(Qwen3VLProcessingInfo):
    def get_hf_config(self):
        return self.ctx.get_hf_config((Qwen3_5Config, Qwen3_5MoeConfig))

    def get_audio_config(self) -> Any:
        return self.get_hf_config().audio_config

    def get_audio_window(self) -> float:
        """Seconds of audio per audio token."""
        return float(_get(self.get_audio_config(), "second_per_window", 0.1))

    def get_audio_tokens_per_segment(self) -> int:
        audio_config = self.get_audio_config()
        positions = int(_get(audio_config, "max_source_positions", 1500))
        kernel = round(positions * self.get_audio_window() / _SEGMENT_SECONDS)
        stride = round(
            positions
            * float(_get(audio_config, "second_stride", self.get_audio_window()))
            / _SEGMENT_SECONDS
        )
        query_length = int(_get(_get(audio_config, "qformer_config"), "query_length"))
        return ((positions - kernel) // stride + 1) * query_length

    def get_feature_extractor(self) -> WhisperFeatureExtractor:
        extractor = getattr(self, "_feature_extractor", None)
        if extractor is None:
            extractor = WhisperFeatureExtractor(
                feature_size=int(_get(self.get_audio_config(), "num_mel_bins", 128)),
                sampling_rate=_SAMPLING_RATE,
                hop_length=160,
                chunk_length=_SEGMENT_SECONDS,
            )
            self._feature_extractor = extractor
        return extractor

    def get_hf_processor(self, **kwargs: object) -> Qwen3VLProcessor:
        # The reference processor caps the pixels of each frame at
        # `max(min(768 tokens, 2 * total_pixels / frames), 1.05 * min_pixels)`,
        # which is what the Qwen3-VL processor does with `cap_pixels_per_frame`
        # and twice the total as `longest_edge`.
        video_processor = self.ctx.get_hf_processor(
            Qwen3VLProcessor, **kwargs
        ).video_processor
        if not getattr(video_processor, "_wemm_defaults", False):
            video_processor.size = {
                "longest_edge": 2 * _VIDEO_TOTAL_PIXELS,
                "shortest_edge": _VIDEO_MIN_PIXELS,
            }
            video_processor.cap_pixels_per_frame = True
            video_processor.max_video_tokens = _VIDEO_MAX_TOKENS_PER_FRAME
            video_processor.fps = _VIDEO_FPS
            video_processor.min_frames = _VIDEO_MIN_FRAMES
            video_processor.max_frames = _VIDEO_MAX_FRAMES
            video_processor._wemm_defaults = True
        return super().get_hf_processor(**kwargs)

    def get_video_frame_limits(self) -> dict[str, Any]:
        # Sample frames with the reference policy unless the request picks a
        # video backend itself.
        return {**super().get_video_frame_limits(), "video_backend": "wemm"}

    def get_data_parser(self):
        return Qwen3VLMultiModalDataParser(
            self.get_hf_config().vision_config.spatial_merge_size,
            video_needs_metadata=True,
            target_sr=_SAMPLING_RATE,
            target_channels=1,
            expected_hidden_size=self._get_expected_hidden_size(),
            allow_missing_mm_embeddings=self.allow_missing_mm_embeddings,
        )

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        return {"image": None, "video": None, "audio": None}

    def get_mm_max_tokens_per_item(
        self, seq_len: int, mm_counts: Mapping[str, int] | None = None
    ) -> Mapping[str, int]:
        return {
            **super().get_mm_max_tokens_per_item(seq_len, mm_counts or {}),
            "audio": _MAX_AUDIO_SEGMENTS * self.get_audio_tokens_per_segment(),
        }


class WeMMVideoDummyInputsBuilder(Qwen3VLDummyInputsBuilder):
    info: WeMMVideoProcessingInfo

    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        audio = "<|audio_start|><|audio_pad|><|audio_end|>"
        return super().get_dummy_text(mm_counts) + audio * mm_counts.get("audio", 0)

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> MultiModalDataDict:
        return {
            **super().get_dummy_mm_data(seq_len, mm_counts, mm_options),
            "audio": self._get_dummy_audios(
                length=_MAX_AUDIO_SEGMENTS * _SEGMENT_SECONDS * _SAMPLING_RATE,
                num_audios=mm_counts.get("audio", 0),
                overrides=mm_options.get("audio"),
            ),
        }


@dataclass
class _VideoGroups(PromptUpdateDetails):
    """A video placeholder that takes a soundtrack, kept as frame groups until
    the prompt shows which clip that is."""

    timestamp_ids: list[list[int]] = field(default_factory=list)
    tokens_per_group: int = 0
    num_frames: int = 0


@dataclass
class _AudioDetails(PromptUpdateDetails):
    """A clip's placeholder, with what a video taking it as its soundtrack
    needs: the cached items keep their prompt updates but not their data."""

    num_tokens: int = 0
    duration: float = 0.0


class WeMMVideoMultiModalProcessor(Qwen3VLMultiModalProcessor):
    info: WeMMVideoProcessingInfo

    def _token_id(self, token: str) -> int:
        return self.info.get_tokenizer().convert_tokens_to_ids(token)

    def _apply_hf_processor_main(
        self,
        mm_items: MultiModalDataItems,
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        hf_kwargs = {k: v for k, v in hf_kwargs.items() if k not in _WEMM_ONLY_KWARGS}
        audios = mm_items.get("audio")
        if audios is not None and not isinstance(audios, AudioProcessorItems):
            raise ValueError("WeMM-Video does not take audio embeddings as input")
        visual_items = MultiModalDataItems(
            {m: items for m, items in mm_items.items() if m != "audio"}
        )
        processed = super()._apply_hf_processor_main(visual_items, hf_kwargs)

        if "video_grid_thw" in processed:
            processed["video_num_frames"] = self._get_video_num_frames(
                visual_items.get("video"), processed["video_grid_thw"]
            )
        if audios:
            features, durations = zip(
                *(self._get_audio_features(audio) for audio in audios.get_all())
            )
            processed["audio_features"] = list(features)
            processed["audio_duration"] = torch.tensor(durations, dtype=torch.float64)
        return processed

    def _get_video_num_frames(
        self, videos: object, grid_thw: torch.Tensor
    ) -> torch.Tensor:
        """The number of frames each video was sampled to, before padding to
        whole temporal patches; the soundtrack's split depends on it."""
        temporal_patch_size = self.info.get_video_processor().temporal_patch_size
        num_frames = (grid_thw[:, 0] * temporal_patch_size).tolist()
        if isinstance(videos, VideoProcessorItems):
            for i in range(videos.get_count()):
                video = videos.get(i)
                metadata = video[1] if isinstance(video, tuple) else {}
                indices = metadata.get("frames_indices")
                if indices is not None and not metadata.get("do_sample_frames"):
                    num_frames[i] = len(indices)
        return torch.tensor(num_frames)

    def _get_audio_features(self, audio: object) -> tuple[torch.Tensor, float]:
        audio = np.asarray(audio, dtype=np.float32)
        duration = len(audio) / _SAMPLING_RATE
        if len(audio) < _MIN_AUDIO_SAMPLES:
            audio = np.pad(audio, (0, _MIN_AUDIO_SAMPLES - len(audio)))
        extractor = self.info.get_feature_extractor()
        segment = _SEGMENT_SECONDS * _SAMPLING_RATE
        features = [
            extractor(
                audio[start : start + segment],
                sampling_rate=_SAMPLING_RATE,
                return_tensors="pt",
            )["input_features"][0]
            for start in range(0, len(audio), segment)
        ]
        return torch.stack(features), duration

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        return {
            **super()._get_mm_fields_config(hf_inputs, hf_processor_mm_kwargs),
            "video_num_frames": MultiModalFieldConfig.batched(
                "video", keep_on_cpu=True
            ),
            "audio_features": MultiModalFieldConfig.batched("audio"),
            "audio_duration": MultiModalFieldConfig.batched("audio", keep_on_cpu=True),
        }

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, Any],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        hf_config = self.info.get_hf_config()
        tokenizer = self.info.get_tokenizer()
        merge_length = hf_config.vision_config.spatial_merge_size**2
        tokens_per_segment = self.info.get_audio_tokens_per_segment()
        window = self.info.get_audio_window()
        audio_token_id = hf_config.audio_token_id
        audio_start_id = self._token_id("<|audio_start|>")
        audio_end_id = self._token_id("<|audio_end|>")
        use_audio_in_video = bool(
            hf_processor_mm_kwargs.get("use_audio_in_video")
            or hf_processor_mm_kwargs.get("load_audio_from_video")
        )
        if self.info.ctx.get_mm_config().get_video_pruning_spec() is not None:
            raise ValueError("WeMM-Video does not support video pruning")

        image_and_video = super()._get_prompt_updates(
            mm_items, hf_processor_mm_kwargs, out_mm_kwargs
        )

        def audio_replacement(item_idx: int) -> PromptUpdateDetails:
            item = out_mm_kwargs["audio"][item_idx]
            features = item["audio_features"].data
            assert isinstance(features, torch.Tensor)
            num_tokens = len(features) * tokens_per_segment
            sizes, stamps = audio_timestamp_groups(
                num_tokens, window, _item_value(item["audio_duration"].data)
            )
            tokens = [audio_start_id]
            for size, stamp in zip(sizes, stamps):
                tokens += _timestamp_ids(tokenizer, stamp) + [audio_token_id] * size
            tokens.append(audio_end_id)
            details = PromptUpdateDetails.select_token_id(tokens, audio_token_id)
            return _AudioDetails(
                full=details.full,
                is_embed=details.is_embed,
                num_tokens=num_tokens,
                duration=_item_value(item["audio_duration"].data),
            )

        def video_replacement(item_idx: int) -> PromptUpdateDetails:
            item = out_mm_kwargs["video"][item_idx]
            grid_thw = item["video_grid_thw"].data
            assert isinstance(grid_thw, torch.Tensor)
            timestamps = cast(list[float] | torch.Tensor, item["timestamps"].data)
            tokens_per_group = int(grid_thw[1:].prod()) // merge_length
            details = self.get_video_repl(
                tokens_per_frame=[tokens_per_group] * len(timestamps),
                timestamps=timestamps,
                tokenizer=tokenizer,
                vision_start_token_id=hf_config.vision_start_token_id,
                vision_end_token_id=hf_config.vision_end_token_id,
                video_token_id=hf_config.video_token_id,
                select_token_id=True,
            )
            if not use_audio_in_video:
                return details
            return _VideoGroups(
                full=details.full,
                is_embed=details.is_embed,
                timestamp_ids=[
                    _timestamp_ids(tokenizer, float(stamp)) for stamp in timestamps
                ],
                tokens_per_group=tokens_per_group,
                num_frames=int(_item_value(item["video_num_frames"].data)),
            )

        audio_wrapper = [audio_start_id, audio_token_id, audio_end_id]
        return [
            *(
                replace(update, replacement=video_replacement)
                if update.modality == "video"
                else update
                for update in image_and_video
            ),
            # Tried first, the bare token remains for prompts without the wrapper
            PromptReplacement("audio", audio_wrapper, audio_replacement),
            PromptReplacement("audio", [audio_token_id], audio_replacement),
        ]

    def _with_soundtrack(
        self, video: _VideoGroups, audio: _AudioDetails
    ) -> PromptUpdateDetails:
        hf_config = self.info.get_hf_config()
        sizes = soundtrack_group_sizes(
            audio.num_tokens,
            len(video.timestamp_ids),
            video.num_frames,
            audio.duration,
            hf_config.vision_config.temporal_patch_size,
            self.info.get_audio_window(),
        )
        tokens: list[int] = []
        for stamp_ids, size in zip(video.timestamp_ids, sizes):
            tokens += [
                *stamp_ids,
                hf_config.vision_start_token_id,
                *[hf_config.video_token_id] * video.tokens_per_group,
                *[hf_config.audio_token_id] * size,
                hf_config.vision_end_token_id,
            ]
        return PromptUpdateDetails.select_token_id(tokens, hf_config.video_token_id)

    def _with_soundtrack_placeholders(
        self, prompt: list[int], num_audios: int
    ) -> list[int]:
        """The chat parser adds each video's decoded soundtrack as the audio
        item right after it; the openai content format puts no placeholder for
        it in the prompt. When the audio items outnumber the placeholders by
        exactly one per video, put a wrapped placeholder right after every
        video; otherwise the prompt is kept."""
        hf_config = self.info.get_hf_config()
        video_token_id = hf_config.video_token_id
        audio_token_id = hf_config.audio_token_id
        num_videos = prompt.count(video_token_id)
        if num_audios != prompt.count(audio_token_id) + num_videos:
            return prompt
        with_tracks = list(prompt)
        for index in reversed(range(len(prompt))):
            if prompt[index] != video_token_id:
                continue
            after = index + 1
            if after < len(prompt) and prompt[after] == hf_config.vision_end_token_id:
                after += 1
            with_tracks[after:after] = [
                self._token_id("<|audio_start|>"),
                audio_token_id,
                self._token_id("<|audio_end|>"),
            ]
        return with_tracks

    def _soundtracks(self, prompt: list[int]) -> dict[int, int]:
        """The audio item each video takes as its soundtrack: the first clip
        after the video that no earlier video took."""
        hf_config = self.info.get_hf_config()
        audio_start_id = self._token_id("<|audio_start|>")
        # A clip starts at its wrapper, or at its token when it has none.
        clips = [
            i
            for i, token in enumerate(prompt)
            if token == audio_start_id
            or (
                token == hf_config.audio_token_id
                and (i == 0 or prompt[i - 1] != audio_start_id)
            )
        ]
        taken: list[int] = []
        videos = (
            i for i, token in enumerate(prompt) if token == hf_config.video_token_id
        )
        for video in videos:
            clip_idx = next(
                (i for i, clip in enumerate(clips) if clip > video and i not in taken),
                None,
            )
            if clip_idx is None:
                raise ValueError(
                    "`use_audio_in_video` needs an audio clip after each video"
                )
            taken.append(clip_idx)
        return dict(enumerate(taken))

    def _maybe_apply_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        mm_res: MultiModalProcessingResult,
    ) -> tuple[list[int], Mapping[str, list[PlaceholderFeaturesInfo]]]:
        if not any(
            isinstance(update.content, _VideoGroups)
            for item in mm_res.prompt_updates.get("video", [])
            for update in item
        ):
            return super()._maybe_apply_prompt_updates(mm_items, mm_res)

        mm_item_counts = mm_items.get_all_counts()
        self._validate_mm_kwargs(mm_res.kwargs, mm_item_counts)
        self._validate_mm_updates(mm_res.prompt_updates, mm_item_counts)
        prompt = self._with_soundtrack_placeholders(
            mm_res.prompt_ids, mm_item_counts.get("audio", 0)
        )

        # A soundtrack's own placeholder expands to nothing; its tokens are
        # spread over its video's frame groups instead.
        soundtracks = self._soundtracks(prompt)
        updates: dict[str, list[list[ResolvedPromptUpdate]]] = {
            modality: [list(item) for item in items]
            for modality, items in mm_res.prompt_updates.items()
        }
        audio_token_id = self.info.get_hf_config().audio_token_id
        for video_idx, audio_idx in soundtracks.items():
            video_updates = updates["video"][video_idx]
            video_content = video_updates[0].content
            audio_content = updates["audio"][audio_idx][0].content
            assert isinstance(video_content, _VideoGroups)
            assert isinstance(audio_content, _AudioDetails)
            content = self._with_soundtrack(video_content, audio_content)
            updates["video"][video_idx] = [
                replace(update, content=content) for update in video_updates
            ]
            updates["audio"][audio_idx] = [
                replace(update, content=PromptUpdateDetails.from_seq([]))
                for update in updates["audio"][audio_idx]
            ]

        prompt_ids, placeholders = self._apply_prompt_updates(prompt, updates)
        audio_placeholders = list(placeholders.get("audio", []))
        for video_placeholder in placeholders["video"]:
            audio_idx = soundtracks[video_placeholder.item_idx]
            audio_placeholders.append(
                replace(
                    video_placeholder,
                    modality="audio",
                    item_idx=audio_idx,
                    is_embed=torch.tensor(video_placeholder.tokens) == audio_token_id,
                )
            )
        placeholders = {
            **placeholders,
            "audio": sorted(audio_placeholders, key=lambda info: info.item_idx),
        }
        self._validate_mm_placeholders(placeholders, mm_item_counts)
        return prompt_ids, placeholders


def _qformer_config(audio_config: Any) -> Blip2QFormerConfig:
    qformer = _get(audio_config, "qformer_config")
    return Blip2QFormerConfig(
        hidden_size=_get(qformer, "hidden_size"),
        num_hidden_layers=_get(qformer, "num_hidden_layers"),
        num_attention_heads=_get(qformer, "num_attention_heads"),
        intermediate_size=_get(qformer, "intermediate_size"),
        hidden_act=_get(qformer, "hidden_act", "gelu"),
        layer_norm_eps=_get(qformer, "layer_norm_eps", 1e-12),
        cross_attention_frequency=_get(qformer, "cross_attention_freq", 1),
        encoder_hidden_size=_get(
            qformer, "encoder_width", _get(audio_config, "d_model")
        ),
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
    )


def _whisper_config(audio_config: Any) -> WhisperConfig:
    if isinstance(audio_config, Mapping):
        values = dict(audio_config)
    else:
        values = audio_config.to_dict()
    values.pop("qformer_config", None)
    values.pop("model_type", None)
    return WhisperConfig(**values)


# The reference Q-Former is the BERT encoder of a LAVIS BLIP-2 Q-Former.
_QFORMER_MAPPER = WeightsMapper(
    orig_to_new_prefix={
        "qformer.bert.embeddings.LayerNorm.": "qformer.layernorm.",
        "qformer.bert.embeddings.": None,
        "qformer.bert.": "qformer.",
    },
    orig_to_new_substr={
        ".attention.self.": ".attention.attention.",
        ".crossattention.self.": ".crossattention.attention.",
    },
)


class WeMMVideoAudioEncoder(WhisperEncoder):
    """The Whisper encoder, cut into windows that a Q-Former reads with one
    learned query each, projected to the LLM width."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        audio_config: Any,
        out_hidden_size: int,
        prefix: str = "",
    ):
        super().__init__(vllm_config=vllm_config, prefix=prefix, enable_pp=False)
        positions = int(_get(audio_config, "max_source_positions", 1500))
        window = float(_get(audio_config, "second_per_window", 0.1))
        stride = float(_get(audio_config, "second_stride", window))
        self.kernel = round(positions * window / _SEGMENT_SECONDS)
        self.stride = round(positions * stride / _SEGMENT_SECONDS)

        qformer_config = _qformer_config(audio_config)
        query_length = int(_get(_get(audio_config, "qformer_config"), "query_length"))
        self.qformer = Blip2QFormerModel(
            qformer_config,
            quant_config=None,
            cache_config=None,
            prefix=maybe_prefix(prefix, "qformer"),
        )
        self.q_tokens = nn.Parameter(
            torch.zeros(1, query_length, qformer_config.hidden_size)
        )
        self.audio_proj = nn.Linear(qformer_config.hidden_size, out_hidden_size)

    @property
    def dtype(self) -> torch.dtype:
        return self.conv1.weight.dtype

    def forward(
        self, input_features: torch.Tensor | list[torch.Tensor]
    ) -> torch.Tensor:
        """Maps `(segments, mel bins, 3000)` features to
        `(segments * windows * queries, hidden)` embeddings."""
        if isinstance(input_features, list):
            input_features = torch.cat(input_features)
        hidden_states = super().forward(input_features.to(self.dtype))
        segments, _, width = hidden_states.shape
        windows = hidden_states.unfold(1, self.kernel, self.stride)
        windows = windows.permute(0, 1, 3, 2).reshape(-1, self.kernel, width)
        queries = self.q_tokens.expand(windows.shape[0], -1, -1)
        query_output = self.qformer(queries, encoder_hidden_states=windows)
        return self.audio_proj(query_output).reshape(-1, self.audio_proj.out_features)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        weights = (
            (name.removesuffix(".gamma") + ".weight", tensor)
            if name.endswith(".gamma")
            else (name.removesuffix(".beta") + ".bias", tensor)
            if name.endswith(".beta")
            else (name, tensor)
            for name, tensor in weights
        )
        weights = _create_fake_bias_for_k_proj(weights, ".self_attn.k_proj.weight")
        loader = AutoWeightsLoader(self)
        return loader.load_weights(
            weights, mapper=_QFORMER_MAPPER | _WHISPER_ENCODER_MAPPER
        )


def get_wemm_mrope_input_positions(
    input_tokens: list[int],
    mm_features: list[MultiModalFeatureSpec],
    config: Any,
) -> tuple[torch.Tensor, int]:
    """Qwen3-VL positions: each image and each video frame group is a grid
    starting at its first vision token, and the text after it starts at the
    grid's start plus its larger side. Audio tokens, inside a video's frame
    groups too, take text positions."""
    merge_size = config.vision_config.spatial_merge_size
    grids: list[tuple[int, int, int]] = []
    for feature in sorted(mm_features, key=lambda f: f.mm_position.offset):
        data = feature.data
        offset = feature.mm_position.offset
        if feature.modality == "image":
            assert data is not None
            grid = data["image_grid_thw"].data
            assert isinstance(grid, torch.Tensor)
            _, h, w = grid.tolist()
            grids.append((offset, h // merge_size, w // merge_size))
        elif feature.modality == "video":
            assert data is not None
            grid = data["video_grid_thw"].data
            assert isinstance(grid, torch.Tensor)
            t, h, w = grid.tolist()
            for _ in range(t):
                offset = input_tokens.index(config.video_token_id, offset)
                grids.append((offset, h // merge_size, w // merge_size))
                offset += (h // merge_size) * (w // merge_size)

    positions: list[np.ndarray] = []
    text_start = 0
    next_index = 0
    for offset, h, w in grids:
        text_len = offset - text_start
        positions.append(
            np.broadcast_to(np.arange(text_len), (3, text_len)) + next_index
        )
        next_index += text_len
        positions.append(np.indices((1, h, w)).reshape(3, -1) + next_index)
        next_index += max(h, w)
        text_start = offset + h * w
    text_len = len(input_tokens) - text_start
    positions.append(np.broadcast_to(np.arange(text_len), (3, text_len)) + next_index)

    llm_positions = np.concatenate(positions, axis=1)
    delta = int(llm_positions.max()) + 1 - len(input_tokens)
    return torch.from_numpy(llm_positions), delta


@MULTIMODAL_REGISTRY.register_processor(
    WeMMVideoMultiModalProcessor,
    info=WeMMVideoProcessingInfo,
    dummy_inputs=WeMMVideoDummyInputsBuilder,
)
class WeMMVideoForConditionalGeneration(Qwen3_5ForConditionalGeneration):
    """Qwen3.5 with the audio tower, and the audio-in-video embedding merge."""

    hf_to_vllm_mapper = Qwen3_5ForConditionalGeneration.hf_to_vllm_mapper | (
        WeightsMapper(orig_to_new_prefix={"model.audio.": "audio_tower."})
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model"):
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        self._init_audio_tower(vllm_config, prefix)

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("audio"):
            return "<|audio_start|><|audio_pad|><|audio_end|>"
        return super().get_placeholder_str(modality, i)

    def _init_audio_tower(self, vllm_config: VllmConfig, prefix: str) -> None:
        if self.is_multimodal_pruning_enabled:
            raise ValueError("WeMM-Video does not support video pruning")
        config = vllm_config.model_config.hf_config
        whisper_config = _whisper_config(config.audio_config)
        with self._mark_tower_model(vllm_config, "audio"):
            self.audio_tower = WeMMVideoAudioEncoder(
                vllm_config=vllm_config.with_hf_config(
                    whisper_config, architectures=["WhisperForConditionalGeneration"]
                ),
                audio_config=config.audio_config,
                out_hidden_size=config.text_config.hidden_size,
                prefix=maybe_prefix(prefix, "audio_tower"),
            )

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings | None:
        audio_features = kwargs.pop("audio_features", None)
        if audio_features is None:
            return super().embed_multimodal(**kwargs)
        if isinstance(audio_features, torch.Tensor):
            audio_features = list(audio_features)
        assert isinstance(audio_features, list)
        num_segments = [len(features) for features in audio_features]
        embeddings = self.audio_tower(torch.cat(audio_features))
        return embeddings.split(
            [n * len(embeddings) // sum(num_segments) for n in num_segments]
        )

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            isinstance(multimodal_embeddings, (list, tuple))
            and multimodal_embeddings
            and is_multimodal is not None
            and may_interleave_audio_video(multimodal_embeddings)
        ):
            masks = get_omni_modality_masks(
                input_ids,
                multimodal_embeddings,
                is_multimodal,
                {
                    "video": self.config.video_token_id,
                    "audio": self.config.audio_token_id,
                },
            )
            is_video, is_audio = masks["video"], masks["audio"]
            if is_video.any() and is_audio.any():
                # A soundtrack's tokens sit inside its video's frame groups, so
                # the embeddings are not in position order: scatter each
                # modality over its own tokens.
                inputs_embeds = self._embed_text_input_ids(
                    input_ids,
                    self.language_model.embed_input_ids,
                    is_multimodal=is_multimodal,
                )
                return merge_interleaved_embeddings(
                    inputs_embeds,
                    multimodal_embeddings,
                    is_video,
                    is_audio,
                    is_multimodal,
                )
        return super().embed_input_ids(
            input_ids, multimodal_embeddings, is_multimodal=is_multimodal
        )

    def get_mrope_input_positions(
        self,
        input_tokens: list[int],
        mm_features: list[MultiModalFeatureSpec],
    ) -> tuple[torch.Tensor, int]:
        return get_wemm_mrope_input_positions(input_tokens, mm_features, self.config)

    def get_mm_mapping(self) -> MultiModelKeys:
        return MultiModelKeys.from_string_field(
            language_model="language_model",
            connector=["visual.merger", "audio_tower.audio_proj"],
            tower_model=["visual.", "audio_tower."],
        )


@MULTIMODAL_REGISTRY.register_processor(
    WeMMVideoMultiModalProcessor,
    info=WeMMVideoProcessingInfo,
    dummy_inputs=WeMMVideoDummyInputsBuilder,
)
class WeMMVideoMoeForConditionalGeneration(
    WeMMVideoForConditionalGeneration, Qwen3_5MoeForConditionalGeneration
):
    """The MoE variant: `super().__init__` in the dense class builds the
    Qwen3.5-MoE model before the audio tower."""
