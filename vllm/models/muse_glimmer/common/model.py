# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only MuseGlimmer multimodal model for vLLM.

Native port of the MuseGlimmer text decoder (`MuseGlimmerForCausalLM`). The text
stack is a Gemma2 derivative with the
following MuseGlimmer-specific deltas, each of which is handled explicitly here:

  * SiLU-gated MLP (`hidden_activation="silu"`), not Gemma's gelu-tanh.
  * Scaleless RMSNorm on the token embeddings (no sqrt(hidden) scaling).
  * Per-layer sandwich RMSNorms with a baked `+1` weight offset
    (`x * (1 + w)`), matching Gemma, but with distinct eps for the
    pre/post norms (`rms_norm_eps` vs `post_norm_eps`).
  * QK-norm (weightless, fp32) applied *before* RoPE, followed by a query
    pre-scale of `qk_scale_factor / sqrt(head_dim)`.
  * A per-head sigmoid attention output gate.
  * iRoPE layout: NoPE layers use full attention, RoPE layers use sliding
    window attention. RoPE is applied NEOX-style (`is_neox_style=True`):
    the HF converter (`convert_muse_glimmer_weights_to_hf.py`, 20260806+) permutes
    q/k into the half-split (NEOX) layout via `_permute_for_rope` so they
    pair with `rotate_half` — matching the reference's interleaved rotation
    on the *native* (unpermuted) weights. Serving the permuted HF weights with
    `is_neox_style=False` scrambles q/k and causes token-repetition collapse.
  * Final logits are pre-scaled by `output_multiplier` and then tanh
    soft-capped at `final_logit_softcapping`.
  * Untied lm_head.

The vision path supports variable-resolution images and temporally patched
videos. It mirrors the checkpoint's native vision encoder, including sparse
block attention, 2-D RoPE, pixel-shuffle downsampling, and the two-layer
adapter/projection stack.
"""

import bisect
import itertools
import math
from collections.abc import Hashable, Iterable, Mapping, Sequence
from functools import cached_property
from itertools import islice
from typing import Annotated, Any, Literal

import numpy as np
import regex as re
import torch
import torch.nn.functional as F
from PIL import Image as PILImage
from torch import nn
from transformers import BatchFeature, MuseGlimmerConfig, MuseGlimmerProcessor

from vllm.config import CacheConfig, VllmConfig
from vllm.config.multimodal import (
    ImageDummyOptions,
    MultiModalDummyOptions,
    VideoDummyOptions,
)
from vllm.distributed import (
    divide,
    get_pp_group,
    get_tensor_model_parallel_world_size,
)
from vllm.inputs import ModalityData, MultiModalDataDict
from vllm.model_executor.layers.activation import SiluAndMul
from vllm.model_executor.layers.attention import Attention, MMEncoderAttention
from vllm.model_executor.layers.fusion.fused_act_quant import maybe_fused_act_quant
from vllm.model_executor.layers.fusion.mm_input_norm import (
    IdentityInputNorm,
    build_mm_input_norm,
)
from vllm.model_executor.layers.layernorm import GemmaRMSNorm, RMSNorm
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import RotaryEmbedding, get_rope
from vllm.model_executor.layers.rotary_embedding.common import ApplyRotaryEmb
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    MultiModalEmbeddings,
    SupportsEagle3,
    SupportsEncoderCudaGraph,
    SupportsLoRA,
    SupportsMultiModal,
    SupportsPP,
)
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.qwen2_vl import Qwen2VLMultiModalDataParser
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
    extract_layer_index,
    make_empty_intermediate_tensors_factory,
    make_layers,
    maybe_prefix,
)
from vllm.model_executor.models.vision import (
    get_fp8_padded_hidden_size,
    is_vit_use_data_parallel,
)
from vllm.models.muse_glimmer.common.kernels import (
    apply_packed_gate,
    fused_sandwich_norm,
    fused_weightless_qk_norm_rope,
    scale_and_soft_cap,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    MultiModalFieldConfig,
    MultiModalKwargsItems,
    VideoItem,
)
from vllm.multimodal.parse import (
    DictEmbeddingItems,
    ImageSize,
    ModalityDataItems,
    MultiModalDataItems,
    VideoProcessorItems,
)
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    BaseProcessingInfo,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
)
from vllm.multimodal.processing.processor import HFMultiModalInputs
from vllm.platforms import current_platform
from vllm.renderers import TokenizeParams
from vllm.sequence import IntermediateTensors
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.tensor_schema import TensorSchema, TensorShape
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.worker.encoder_cudagraph_defs import (
    EncoderCudaGraphCaptureInputs,
    EncoderCudaGraphConfig,
    EncoderCudaGraphReplayBuffers,
    EncoderItemSpec,
)


def _text_config(config):
    """MuseGlimmer checkpoints may nest the text config under `text_config`
    (multimodal `MuseGlimmerConfig`) or expose it directly
    (`MuseGlimmerTextConfig`)."""
    return getattr(config, "text_config", config)


def _muse_glimmer_has_vision(config) -> bool:
    return hasattr(config, "vision_config")


def _has_size_hint(overrides: ImageDummyOptions | VideoDummyOptions | None) -> bool:
    return overrides is not None and bool(overrides.width or overrides.height)


def _get_canvas_with_most_tokens(
    max_tokens: int,
    factor: int,
    overrides: ImageDummyOptions | VideoDummyOptions | None = None,
    hint_max_tokens: int | None = None,
) -> ImageSize:
    if overrides is not None and (overrides.width or overrides.height):
        side = math.isqrt(hint_max_tokens or max_tokens)
        width = min(cdiv(overrides.width, factor), side) if overrides.width else side
        height = min(cdiv(overrides.height, factor), side) if overrides.height else side
        if width * height > max_tokens:
            if not overrides.height and width <= max_tokens:
                height = max_tokens // width
            elif not overrides.width and height <= max_tokens:
                width = max_tokens // height
            else:
                width = height = math.isqrt(max_tokens)
        return ImageSize(width=factor * width, height=factor * height)
    height = next(
        h for h in range(math.isqrt(max_tokens), 0, -1) if max_tokens % h == 0
    )
    return ImageSize(width=factor * (max_tokens // height), height=factor * height)


IMAGE_TOKEN = "<|patch|>"
VIDEO_TOKEN = "<|video|>"
_VISION_MAX_PATCHES_PER_CHUNK = 16384


def _video_timestamp_text(group_idx: int, temporal_patch_size: int, fps: float) -> str:
    return f"Time: {group_idx * temporal_patch_size / fps:.1f}s"


def _validate_video_compression_ratio(ratio: int) -> tuple[int, int]:
    ratio = int(ratio)
    pool_factor = math.isqrt(ratio) if ratio >= 1 else 0
    if ratio < 1 or pool_factor * pool_factor != ratio:
        raise ValueError(
            f"MuseGlimmer video_compression_ratio must be a positive perfect square "
            f"(e.g. 1, 4, 16), got {ratio}."
        )
    return ratio, pool_factor


def _smart_resize(
    height: int, width: int, patch_size: int, max_tokens: int
) -> tuple[int, int]:
    ideal_h = height / patch_size
    ideal_w = width / patch_size
    ratio = ideal_w / ideal_h if ideal_h > 0 else 1.0
    if ideal_h * ideal_w > max_tokens:
        ideal_h = (max_tokens / ratio) ** 0.5
        ideal_w = ideal_h * ratio
    candidates = [
        (ph, pw)
        for ph, pw in set(
            itertools.product(
                (math.floor(ideal_h), math.ceil(ideal_h)),
                (math.floor(ideal_w), math.ceil(ideal_w)),
            )
        )
        if ph >= 1 and pw >= 1 and ph * pw <= max_tokens
    ]
    if not candidates:
        candidates = [(max(1, round(ideal_h)), max(1, round(ideal_w)))]
    best_h, best_w = min(candidates, key=lambda g: abs(g[0] / g[1] - height / width))
    return best_h * patch_size, best_w * patch_size


def _sample_video_indices(
    total_frames: int,
    avg_fps: float,
    sampling_fps: float,
    max_frames: int,
    temporal_patch_size: int,
) -> list[int]:
    n = int(total_frames * sampling_fps / avg_fps)
    n = min(max(temporal_patch_size, n), max_frames, total_frames)
    n = max(temporal_patch_size, (n // temporal_patch_size) * temporal_patch_size)
    return torch.linspace(0, total_frames - 1, n, dtype=torch.float64).long().tolist()


def _resize_video_frames(
    frames: Any, target_h: int, target_w: int
) -> np.ndarray | torch.Tensor:
    if isinstance(frames, torch.Tensor):
        if (
            frames.ndim == 4
            and frames.shape[1] in (1, 3, 4)
            and frames.shape[-1] not in (1, 3, 4)
        ):
            # TCHW -> THWC
            frames_hwc = frames.permute(0, 2, 3, 1)
        else:
            frames_hwc = frames
        if frames_hwc.is_cuda:
            tchw = frames_hwc.permute(0, 3, 1, 2).float()
            resized = F.interpolate(
                tchw,
                size=(target_h, target_w),
                mode="bicubic",
                align_corners=False,
                antialias=True,
            ).clamp(0, 255)
            return resized.to(frames.dtype).permute(0, 2, 3, 1)
        frames_np = frames_hwc.cpu().numpy()
    elif isinstance(frames, np.ndarray):
        if (
            frames.ndim == 4
            and frames.shape[1] in (1, 3, 4)
            and frames.shape[-1] not in (1, 3, 4)
        ):
            frames_np = np.transpose(frames, (0, 2, 3, 1))
        else:
            frames_np = frames
    else:
        frames_np = np.stack([np.asarray(f) for f in frames], axis=0)

    if frames_np.shape[1] == target_h and frames_np.shape[2] == target_w:
        return frames_np
    out = np.empty(
        (len(frames_np), target_h, target_w, frames_np.shape[-1]), dtype=np.uint8
    )
    for i, f in enumerate(frames_np):
        pil = PILImage.fromarray(f.astype(np.uint8, copy=False))
        out[i] = np.asarray(
            pil.resize((target_w, target_h), PILImage.Resampling.LANCZOS)
        )
    return out


class MuseGlimmerImagePixelInputs(TensorSchema):
    """Dimensions:
    - np: Total number of patches over all images
    - cps: Temporal patch size * channels * patch size * patch size
    - ni: Number of images
    """

    type: Literal["pixel_values"]
    pixel_values: Annotated[torch.Tensor, TensorShape("np", "cps")]
    image_grid_thw: Annotated[torch.Tensor, TensorShape("ni", 3)]


class MuseGlimmerVideoPixelInputs(TensorSchema):
    """Dimensions:
    - np: Total number of patches over all videos
    - ctps: Temporal patch size * channels * patch size * patch size
    - nv: Number of videos
    """

    type: Literal["pixel_values_videos"]
    pixel_values_videos: Annotated[torch.Tensor, TensorShape("np", "ctps")]
    video_grid_thw: Annotated[torch.Tensor, TensorShape("nv", 3)]


def _video_metadata_fields(
    data: Mapping[str, torch.Tensor],
) -> dict[str, MultiModalFieldConfig]:
    grid = data.get("video_grid_thw", torch.empty((0, 3)))
    return {
        "video_grid_thw": MultiModalFieldConfig.batched("video", keep_on_cpu=True),
        "video_group_timestamps": MultiModalFieldConfig.flat_from_sizes(
            "video", grid[:, 0], keep_on_cpu=True
        ),
    }


class MuseGlimmerMultiModalDataParser(Qwen2VLMultiModalDataParser):
    embedding_fields = {
        "image": {"image_grid_thw": "metadata"},
        "video": {
            "video_grid_thw": "metadata",
            "video_group_timestamps": "metadata",
        },
    }

    def _parse_video_data(
        self,
        data: dict[str, torch.Tensor] | ModalityData[VideoItem],
    ) -> ModalityDataItems[Any, Any] | None:
        if isinstance(data, dict):
            return DictEmbeddingItems(
                data,
                modality="video",
                required_fields=self.placeholder_metadata_fields("video"),
                fields_factory=_video_metadata_fields,
            )
        return super()._parse_video_data(data)

    def parse_mm_data(self, mm_data: MultiModalDataDict) -> MultiModalDataItems:
        mm_items = super().parse_mm_data(mm_data)
        for modality, items in mm_items.items():
            data = items.get_passthrough_data()
            if not data:
                continue

            fields = self.placeholder_metadata_fields(modality)
            if not self.allow_missing_mm_embeddings or data.keys() != fields:
                raise ValueError(
                    f"Muse Glimmer expects only {sorted(fields)} on the EC consumer"
                )
        return mm_items


class MuseGlimmerProcessingInfo(BaseProcessingInfo):
    def get_data_parser(self):
        config = self.get_hf_config()
        if not _muse_glimmer_has_vision(config):
            return super().get_data_parser()
        return MuseGlimmerMultiModalDataParser(
            config.vision_config.merge_size,
            expected_hidden_size=self._get_expected_hidden_size(),
            allow_missing_mm_embeddings=self.allow_missing_mm_embeddings,
        )

    def get_supported_mm_limits(self) -> Mapping[str, int | None]:
        if not _muse_glimmer_has_vision(self.get_hf_config()):
            return {}
        return {"image": None, "video": None}

    def get_default_tok_params(self) -> TokenizeParams:
        return super().get_default_tok_params().with_kwargs(add_special_tokens=False)

    def get_hf_processor(self, **kwargs: object) -> MuseGlimmerProcessor:
        return self.ctx.get_hf_processor(MuseGlimmerProcessor, **kwargs)

    def get_video_frame_limits(self) -> dict[str, Any]:
        if "video" not in self.supported_mm_limits:
            return {}
        # The processor caps frames with num_frames and fps, not max_frames.
        video_processor = self.get_hf_processor().video_processor
        return {"num_frames": video_processor.num_frames, "fps": video_processor.fps}

    def get_video_compression_ratio(self) -> tuple[int, int]:
        hf_config = self.get_hf_config()
        vision_config = getattr(hf_config, "vision_config", None)
        ratio = getattr(vision_config, "video_compression_ratio", None)
        if ratio is None:
            video_processor = self.get_hf_processor().video_processor
            ratio = getattr(video_processor, "video_compression_ratio", 1)
        return _validate_video_compression_ratio(ratio or 1)

    def get_mm_max_tokens_per_item(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
    ) -> Mapping[str, int]:
        mm_kwargs = self._get_effective_mm_processor_kwargs({})
        video_kwargs = mm_kwargs["videos_kwargs"]
        num_videos = mm_counts.get("video", 0)
        num_groups, tokens_per_group = self._get_video_groups(
            seq_len, num_videos, video_kwargs
        )
        budget, _, text_tokens = self._get_video_limits(
            seq_len, num_videos, video_kwargs
        )
        max_group_tokens = int(video_kwargs["max_video_frame_tokens"])
        processor_groups = int(
            self.get_hf_processor().video_processor.num_frames
        ) // int(video_kwargs["temporal_patch_size"])
        whole_groups = max(1, min(processor_groups, budget // max_group_tokens))
        return {
            "image": int(mm_kwargs["images_kwargs"]["max_image_tokens"]),
            "video": max(
                num_groups * tokens_per_group,
                min(whole_groups * max_group_tokens, budget - text_tokens[1]),
            ),
        }

    def get_image_size_with_most_features(self) -> ImageSize:
        image_kwargs = self._get_effective_mm_processor_kwargs({})["images_kwargs"]
        return _get_canvas_with_most_tokens(
            int(image_kwargs["max_image_tokens"]),
            int(image_kwargs["patch_size"]) * int(image_kwargs["merge_size"]),
        )

    def get_num_frames_with_most_features(self, seq_len: int, num_videos: int) -> int:
        video_kwargs = self._get_effective_mm_processor_kwargs({})["videos_kwargs"]
        num_groups, _ = self._get_video_groups(seq_len, num_videos, video_kwargs)
        return num_groups * int(video_kwargs["temporal_patch_size"])

    def get_dummy_seq_len(
        self,
        seq_len: int,
        max_encoder_tokens: int | None = None,
    ) -> int:
        max_tokens = self.get_mm_max_tokens_per_item(seq_len, {"video": 1})["video"]
        if max_encoder_tokens is None or max_encoder_tokens >= max_tokens:
            return seq_len
        video_kwargs = self._get_effective_mm_processor_kwargs({})["videos_kwargs"]
        _, _, text_tokens = self._get_video_limits(seq_len, 1, video_kwargs)
        max_group_tokens = int(video_kwargs["max_video_frame_tokens"])
        overrides = self.ctx.get_mm_config().limit_per_prompt.get("video")
        num_groups = -(-max_encoder_tokens // max_group_tokens)
        if not (video_kwargs["do_resize"] or _has_size_hint(overrides)):
            num_groups = 1
        if num_groups >= len(text_tokens):
            return seq_len
        num_text_tokens = text_tokens[num_groups]
        return min(seq_len, max_encoder_tokens + num_text_tokens)

    @cached_property
    def _video_text_tokens(self) -> list[int]:
        return [1]

    def _get_video_limits(
        self,
        seq_len: int,
        num_videos: int,
        video_kwargs: Mapping[str, Any],
    ) -> tuple[int, int, list[int]]:
        video_processor = self.get_hf_processor().video_processor
        temporal_patch_size = int(video_kwargs["temporal_patch_size"])
        max_group_tokens = int(video_kwargs["max_video_frame_tokens"])
        budget = seq_len // max(num_videos, 1)
        max_groups = budget
        media_io_kwargs = self.ctx.get_mm_config().media_io_kwargs
        loader_frames = int(media_io_kwargs.get("video", {}).get("num_frames") or 0)
        if loader_frames >= 0:
            frames = max(int(video_processor.num_frames), loader_frames)
            max_groups = round_up(frames, temporal_patch_size) // temporal_patch_size
        tokenizer = self.get_tokenizer()
        fps = float(video_processor.fps)
        text_tokens = self._video_text_tokens
        while len(text_tokens) < 2 or (
            len(text_tokens) <= max_groups * max_group_tokens
            and text_tokens[-1] + len(text_tokens) <= budget
        ):
            timestamp = _video_timestamp_text(
                len(text_tokens) - 1, temporal_patch_size, fps
            )
            text_tokens.append(
                text_tokens[-1]
                + len(tokenizer.encode(timestamp, add_special_tokens=False))
                + 1
            )
        return budget, max_groups, text_tokens

    @staticmethod
    def _get_fitting_groups(budget: int, text_tokens: list[int], tokens: int) -> int:
        fits = bisect.bisect_right(
            range(len(text_tokens)),
            budget,
            key=lambda groups: text_tokens[groups] + groups * tokens,
        )
        return fits - 1

    def _get_video_groups(
        self,
        seq_len: int,
        num_videos: int,
        video_kwargs: Mapping[str, Any],
        overrides: VideoDummyOptions | None = None,
    ) -> tuple[int, int]:
        temporal_patch_size = int(video_kwargs["temporal_patch_size"])
        max_group_tokens = int(video_kwargs["max_video_frame_tokens"])
        budget, max_groups, text_tokens = self._get_video_limits(
            seq_len, num_videos, video_kwargs
        )
        if budget <= text_tokens[1]:
            return 1, max_group_tokens
        max_tokens = max_groups * max_group_tokens
        max_frames = getattr(overrides, "num_frames", None)
        frame_groups = (
            max_tokens if max_frames is None else -(-max_frames // temporal_patch_size)
        )
        layouts = [
            (
                min(
                    frame_groups,
                    max_tokens // tokens,
                    self._get_fitting_groups(budget, text_tokens, tokens),
                ),
                tokens,
            )
            for tokens in range(max_group_tokens, 0, -1)
        ]
        if not (video_kwargs["do_resize"] or _has_size_hint(overrides)):
            layouts.append((1, min(max_tokens, budget - text_tokens[1])))
        return max(layouts, key=math.prod)


class MuseGlimmerDummyInputsBuilder(BaseDummyInputsBuilder[MuseGlimmerProcessingInfo]):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return IMAGE_TOKEN * mm_counts.get("image", 0) + VIDEO_TOKEN * mm_counts.get(
            "video", 0
        )

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> MultiModalDataDict:
        mm_kwargs = self.info._get_effective_mm_processor_kwargs({})
        image_kwargs = mm_kwargs["images_kwargs"]
        video_kwargs = mm_kwargs["videos_kwargs"]
        image_size = _get_canvas_with_most_tokens(
            int(image_kwargs["max_image_tokens"]),
            int(image_kwargs["patch_size"]) * int(image_kwargs["merge_size"]),
            mm_options.get("image"),
        )
        video_options = mm_options.get("video")
        num_groups, tokens_per_group = self.info._get_video_groups(
            seq_len,
            mm_counts.get("video", 0),
            video_kwargs,
            video_options,
        )
        _, video_pool_factor = self.info.get_video_compression_ratio()
        video_size = _get_canvas_with_most_tokens(
            tokens_per_group,
            int(video_kwargs["patch_size"])
            * int(video_kwargs["merge_size"])
            * video_pool_factor,
            video_options,
            int(video_kwargs["max_video_frame_tokens"]),
        )
        return {
            "image": self._get_dummy_images(
                width=image_size.width,
                height=image_size.height,
                num_images=mm_counts.get("image", 0),
                overrides=mm_options.get("image"),
            ),
            "video": self._get_dummy_videos(
                width=video_size.width,
                height=video_size.height,
                num_frames=num_groups * int(video_kwargs["temporal_patch_size"]),
                num_videos=mm_counts.get("video", 0),
                overrides=video_options,
            ),
        }


class MuseGlimmerMultiModalProcessor(
    BaseMultiModalProcessor[MuseGlimmerProcessingInfo]
):
    def _get_hf_mm_inputs(
        self,
        mm_items: MultiModalDataItems,
        hf_kwargs: Mapping[str, object],
    ) -> HFMultiModalInputs:
        inputs = super()._get_hf_mm_inputs(mm_items, hf_kwargs)
        videos = inputs.hf_data.get("videos")
        if isinstance(videos, list):
            # The parser keeps optional source FPS and frame indices separately.
            metadata = mm_items.get_items("video", VideoProcessorItems).metadata
            assert isinstance(metadata, list)
            inputs.hf_data["videos"] = [
                (frames, meta) if meta is not None else frames
                for frames, meta in zip(videos, metadata, strict=True)
            ]
        return inputs

    def _call_hf_processor(
        self,
        hf_data: Mapping[str, object],
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        hf_data = dict[str, Any](hf_data)
        hf_kwargs = dict[str, Any](hf_kwargs, do_sample_frames=False)
        videos = hf_data.get("videos")
        group_timestamps: list[float] | None = None
        if videos:
            processor = self.info.get_hf_processor(**hf_kwargs)
            video_processor = processor.video_processor
            _, pool_factor = self.info.get_video_compression_ratio()
            patch_size = int(hf_kwargs.get("patch_size", video_processor.patch_size))
            merge_size = int(hf_kwargs.get("merge_size", video_processor.merge_size))
            temporal_patch_size = int(
                hf_kwargs.get(
                    "temporal_patch_size", video_processor.temporal_patch_size
                )
            )
            max_tokens = int(
                hf_kwargs.get(
                    "max_video_frame_tokens", video_processor.max_video_frame_tokens
                )
            )
            sampling_fps = float(hf_kwargs.get("fps", video_processor.fps))
            max_frames = int(hf_kwargs.get("num_frames", video_processor.num_frames))
            do_resize = bool(hf_kwargs.get("do_resize", video_processor.do_resize))

            processed_videos = []
            group_timestamps = []
            for item in videos:
                if (
                    isinstance(item, tuple)
                    and len(item) == 2
                    and isinstance(item[1], Mapping)
                ):
                    frames, meta = item
                else:
                    frames, meta = item, {}

                n_frames = len(frames)
                orig_fps = float(meta.get("fps") or 0.0)
                frame_indices = meta.get("frames_indices")
                if frame_indices is not None and len(frame_indices) == n_frames:
                    frame_indices = [int(i) for i in frame_indices]
                else:
                    frame_indices = None

                # If the video loader returned all unsampled frames, apply 1.5 sampling.
                if (
                    meta.get("do_sample_frames")
                    and orig_fps > 0
                    and sampling_fps > 0
                    and n_frames > temporal_patch_size
                ):
                    sel = _sample_video_indices(
                        n_frames,
                        orig_fps,
                        sampling_fps,
                        max_frames,
                        temporal_patch_size,
                    )
                    if isinstance(frames, (np.ndarray, torch.Tensor)):
                        frames = frames[sel]
                    else:
                        frames = [frames[i] for i in sel]
                    if frame_indices is not None:
                        frame_indices = [frame_indices[i] for i in sel]
                    else:
                        frame_indices = sel
                    n_frames = len(frames)

                # Pad to a multiple of temporal_patch_size (repeating last frame).
                rem = n_frames % temporal_patch_size
                if rem != 0:
                    pad = temporal_patch_size - rem
                    if isinstance(frames, torch.Tensor):
                        frames = torch.cat(
                            [frames, frames[-1:].repeat(pad, 1, 1, 1)], dim=0
                        )
                    elif isinstance(frames, np.ndarray):
                        frames = np.concatenate(
                            [frames, np.repeat(frames[-1:], pad, axis=0)], axis=0
                        )
                    else:
                        frames = list(frames) + [frames[-1]] * pad
                    if frame_indices is not None:
                        frame_indices = frame_indices + [frame_indices[-1]] * pad
                    n_frames = len(frames)

                num_groups = n_frames // temporal_patch_size
                if frame_indices is not None and orig_fps > 0:
                    for g in range(num_groups):
                        group_timestamps.append(
                            float(frame_indices[g * temporal_patch_size]) / orig_fps
                        )
                else:
                    fps_fallback = sampling_fps if sampling_fps > 0 else 2.0
                    for g in range(num_groups):
                        group_timestamps.append(
                            float(g * temporal_patch_size) / fps_fallback
                        )

                if do_resize and pool_factor > 1:
                    if isinstance(frames, (np.ndarray, torch.Tensor)):
                        if (
                            frames.ndim == 4
                            and frames.shape[1] in (1, 3, 4)
                            and frames.shape[-1] not in (1, 3, 4)
                        ):
                            h, w = int(frames.shape[2]), int(frames.shape[3])
                        else:
                            h, w = int(frames.shape[1]), int(frames.shape[2])
                    else:
                        w, h = frames[0].size
                    target_h, target_w = _smart_resize(
                        h, w, patch_size * merge_size * pool_factor, max_tokens
                    )
                    frames = _resize_video_frames(frames, target_h, target_w)
                processed_videos.append(frames)

            hf_data["videos"] = processed_videos
            if do_resize and pool_factor > 1:
                if "images" not in hf_data:
                    hf_kwargs["do_resize"] = False
                else:
                    hf_kwargs["videos_kwargs"] = {
                        **dict(hf_kwargs.get("videos_kwargs") or {}),
                        "do_resize": False,
                    }

        out = super()._call_hf_processor(hf_data, hf_kwargs)
        if group_timestamps is not None and "video_grid_thw" in out:
            out["video_group_timestamps"] = torch.tensor(
                group_timestamps, dtype=torch.float32
            )
        return out

    def _get_mm_fields_config(
        self,
        hf_inputs: BatchFeature,
        hf_processor_mm_kwargs: Mapping[str, object],
    ) -> Mapping[str, MultiModalFieldConfig]:
        image_grid_thw = hf_inputs.get("image_grid_thw", torch.empty((0, 3)))
        video_grid_thw = hf_inputs.get("video_grid_thw", torch.empty((0, 3)))
        return dict(
            pixel_values=MultiModalFieldConfig.flat_from_sizes(
                "image", image_grid_thw.prod(-1)
            ),
            image_grid_thw=MultiModalFieldConfig.batched("image", keep_on_cpu=True),
            pixel_values_videos=MultiModalFieldConfig.flat_from_sizes(
                "video", video_grid_thw.prod(-1)
            ),
            **_video_metadata_fields(hf_inputs),
        )

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, object],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        processor = self.info.get_hf_processor(**hf_processor_mm_kwargs)
        config = self.info.get_hf_config()
        merge_length = config.vision_config.merge_size**2
        video_compression_ratio, _ = self.info.get_video_compression_ratio()
        video_merge_length = merge_length * video_compression_ratio
        tokenizer = self.info.get_tokenizer()
        vocab = tokenizer.get_vocab()

        placeholder = {
            "image": vocab[IMAGE_TOKEN],
            "video": vocab[VIDEO_TOKEN],
        }
        image_start_id = vocab["<|image_start|>"]
        image_end_id = vocab["<|image_end|>"]
        video_start_id = vocab["<|vid_start|>"]
        video_end_id = vocab["<|vid_end|>"]
        video_separator_id = vocab["<|vid_frame_separator|>"]

        def image_replacement(item_idx: int) -> PromptUpdateDetails:
            grid_thw = out_mm_kwargs["image"][item_idx]["image_grid_thw"].data
            assert isinstance(grid_thw, torch.Tensor)
            num_tokens = int(grid_thw.prod()) // merge_length
            replacement = (
                [image_start_id] + [config.image_token_id] * num_tokens + [image_end_id]
            )
            return PromptUpdateDetails.select_token_id(
                replacement, config.image_token_id
            )

        def video_replacement(item_idx: int) -> PromptUpdateDetails:
            out_item = out_mm_kwargs["video"][item_idx]
            grid_thw = out_item["video_grid_thw"].data
            assert isinstance(grid_thw, torch.Tensor)
            num_groups = int(grid_thw[0])
            tokens_per_group = int(grid_thw[1:].prod()) // video_merge_length

            ts_field = out_item.get("video_group_timestamps")
            group_ts = (
                ts_field.data.tolist()
                if ts_field is not None and isinstance(ts_field.data, torch.Tensor)
                else None
            )

            video_processor = processor.video_processor
            temporal_patch_size = int(video_processor.temporal_patch_size)
            sampling_fps = float(video_processor.fps)
            if sampling_fps <= 0:
                raise ValueError("MuseGlimmer video fps must be positive")

            replacement = [video_start_id]
            for group_idx in range(num_groups):
                if group_ts is not None and group_idx < len(group_ts):
                    timestamp = f"Time: {float(group_ts[group_idx]):.1f}s"
                else:
                    timestamp = _video_timestamp_text(
                        group_idx, temporal_patch_size, sampling_fps
                    )
                replacement.extend(
                    tokenizer.encode(timestamp, add_special_tokens=False)
                )
                replacement.extend([config.video_token_id] * tokens_per_group)
                replacement.append(
                    video_separator_id if group_idx < num_groups - 1 else video_end_id
                )
            return PromptUpdateDetails.select_token_id(
                replacement, config.video_token_id
            )

        return [
            PromptReplacement(
                modality="image",
                target=[placeholder["image"]],
                replacement=image_replacement,
            ),
            PromptReplacement(
                modality="video",
                target=[placeholder["video"]],
                replacement=video_replacement,
            ),
        ]


class MuseGlimmerVisionAttention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if hidden_size % num_heads:
            raise ValueError("MuseGlimmer vision hidden size must divide num heads")

        self.total_num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.use_data_parallel = is_vit_use_data_parallel(num_heads)
        self.tp_size = (
            1 if self.use_data_parallel else get_tensor_model_parallel_world_size()
        )
        self.num_heads = divide(num_heads, self.tp_size)

        self.qkv_proj = QKVParallelLinear(
            hidden_size=hidden_size,
            head_size=self.head_dim,
            total_num_heads=num_heads,
            total_num_kv_heads=num_heads,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
            disable_tp=self.use_data_parallel,
        )
        self.o_proj = RowParallelLinear(
            input_size=hidden_size,
            output_size=hidden_size,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
            disable_tp=self.use_data_parallel,
        )
        self.attn = MMEncoderAttention(
            num_heads=self.num_heads,
            head_size=self.head_dim,
            scale=self.head_dim**-0.5,
            prefix=f"{prefix}.attn",
        )
        self.apply_rotary_emb = ApplyRotaryEmb(
            enforce_enable=True,
            is_neox_style=True,
            enable_fp32_compute=True,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_pos_emb_cos: torch.Tensor,
        rotary_pos_emb_sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor,
        sequence_lengths: torch.Tensor | None,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        qkv = qkv.view(
            hidden_states.shape[0],
            3,
            self.num_heads,
            self.head_dim,
        )
        query, key, value = qkv.unbind(1)
        query, key = self.apply_rotary_emb(
            torch.stack([query, key]).contiguous(),
            rotary_pos_emb_cos,
            rotary_pos_emb_sin,
        ).unbind(0)
        query = query.unsqueeze(0)
        key = key.unsqueeze(0)
        value = value.unsqueeze(0)

        output = self.attn(
            query=query,
            key=key,
            value=value,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            sequence_lengths=sequence_lengths,
        )
        output = output.reshape(hidden_states.shape[0], -1)
        output, _ = self.o_proj(output)
        return output


class MuseGlimmerVisionMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        disable_tp: bool = False,
    ) -> None:
        super().__init__()
        self.c_fc = ColumnParallelLinear(
            hidden_size,
            intermediate_size,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.c_fc",
            disable_tp=disable_tp,
        )
        self.c_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=True,
            quant_config=quant_config,
            prefix=f"{prefix}.c_proj",
            disable_tp=disable_tp,
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states, _ = self.c_fc(hidden_states)
        hidden_states, _ = self.c_proj(F.gelu(hidden_states))
        return hidden_states


class MuseGlimmerVisionBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        intermediate_size: int,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(hidden_size)
        self.attn = MuseGlimmerVisionAttention(
            hidden_size,
            num_heads,
            quant_config=quant_config,
            prefix=f"{prefix}.attn",
        )
        self.ln_2 = nn.LayerNorm(hidden_size)
        self.mlp = MuseGlimmerVisionMLP(
            hidden_size,
            intermediate_size,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
            disable_tp=self.attn.use_data_parallel,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_pos_emb_cos: torch.Tensor,
        rotary_pos_emb_sin: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: torch.Tensor,
        sequence_lengths: torch.Tensor | None,
    ) -> torch.Tensor:
        batch_size, seq_len, hidden_size = hidden_states.shape
        flattened = hidden_states.view(batch_size * seq_len, hidden_size)
        flattened = flattened + self.attn(
            self.ln_1(flattened),
            rotary_pos_emb_cos,
            rotary_pos_emb_sin,
            cu_seqlens,
            max_seqlen,
            sequence_lengths,
        )
        flattened = flattened + self.mlp(self.ln_2(flattened))
        return flattened.view(batch_size, seq_len, hidden_size)


class MuseGlimmerVisionEncoder(nn.Module):
    def __init__(
        self,
        config: MuseGlimmerConfig,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        input_norm: nn.Module | None = None,
    ) -> None:
        super().__init__()
        out_hidden_size = config.out_hidden_size
        config = config.vision_config
        hidden_size = config.hidden_size
        patch_dim = config.patch_temporal * 3 * config.patch_size**2
        self.hidden_size = hidden_size
        self.patch_size = config.patch_size
        self.patch_temporal = config.patch_temporal
        self.merge_size = config.merge_size
        self.pos_emb_height = config.pos_emb_height
        self.pos_emb_width = config.pos_emb_width
        self.use_ij_pos_encoding = bool(getattr(config, "use_ij_pos_encoding", False))
        self.video_compression_ratio, self.video_pool_factor = (
            _validate_video_compression_ratio(
                getattr(config, "video_compression_ratio", 1)
            )
        )
        self.head_dim = hidden_size // config.num_attention_heads
        self.layer_types = list(config.layer_types)
        if len(self.layer_types) != config.num_hidden_layers:
            raise ValueError(
                "MuseGlimmer vision layer_types must match num_hidden_layers"
            )
        if self.head_dim % 4:
            raise ValueError("MuseGlimmer vision head dimension must be divisible by 4")

        self.input_norm = input_norm if input_norm is not None else IdentityInputNorm()
        self.conv1_linear = nn.Linear(patch_dim, hidden_size, bias=False)
        self.positional_embedding_vlm = nn.Parameter(
            torch.zeros(config.pos_emb_height * config.pos_emb_width, hidden_size)
        )
        self.ln_pre = nn.LayerNorm(hidden_size)
        self.transformer = nn.ModuleList(
            [
                MuseGlimmerVisionBlock(
                    hidden_size,
                    config.num_attention_heads,
                    config.intermediate_size,
                    quant_config=quant_config,
                    prefix=f"{prefix}.transformer.{layer_idx}",
                )
                for layer_idx in range(config.num_hidden_layers)
            ]
        )
        vision_attention = self.transformer[0].attn
        self.tp_size = vision_attention.tp_size
        self.attn_backend = vision_attention.attn.attn_backend
        self.fp8_padded_hidden_size = get_fp8_padded_hidden_size(
            config.num_attention_heads, self.head_dim
        )
        self.has_sparse_layers = any(
            layer_type != "full_attention" for layer_type in self.layer_types
        )
        self.ln_post = nn.LayerNorm(hidden_size)

        expected_output = hidden_size * self.merge_size**2
        if out_hidden_size != expected_output:
            raise ValueError(
                f"MuseGlimmer out_hidden_size={out_hidden_size} does not match "
                f"pixel-shuffle output {expected_output}"
            )

    def _make_2d_rope(
        self, height: torch.Tensor, width: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        spatial_dim = self.head_dim // 2
        inv_freq = 1.0 / (
            10000.0
            ** (
                torch.arange(
                    0, spatial_dim, 2, dtype=torch.float32, device=height.device
                )
                / spatial_dim
            )
        )
        freq_w = torch.outer(width, inv_freq)
        freq_h = torch.outer(height, inv_freq)
        freqs = torch.cat([freq_w, freq_h], dim=-1)
        return torch.cos(freqs), torch.sin(freqs)

    def _get_pos_emb_layout(
        self, grid_height: int, grid_width: int
    ) -> tuple[np.ndarray, np.ndarray]:
        # 1.0 samples the position grid with `meshgrid(pos_h, pos_w, indexing="xy")`
        # (swapping height and width); 1.5+ (`use_ij_pos_encoding=True`) uses
        # `indexing="ij"`.
        if not self.use_ij_pos_encoding:
            grid_height, grid_width = grid_width, grid_height
        h_grid = (np.arange(grid_height, dtype=np.float32) + np.float32(0.5)) * (
            np.float32(self.pos_emb_height / grid_height)
        ) - np.float32(0.5)
        w_grid = (np.arange(grid_width, dtype=np.float32) + np.float32(0.5)) * (
            np.float32(self.pos_emb_width / grid_width)
        ) - np.float32(0.5)
        h_floor = np.floor(h_grid).astype(np.int64)
        w_floor = np.floor(w_grid).astype(np.int64)
        h_ceil = h_floor + 1
        w_ceil = w_floor + 1
        h_frac = h_grid - h_floor.astype(np.float32)
        w_frac = w_grid - w_floor.astype(np.float32)

        h_floor_valid = (h_floor >= 0) & (h_floor < self.pos_emb_height)
        h_ceil_valid = (h_ceil >= 0) & (h_ceil < self.pos_emb_height)
        w_floor_valid = (w_floor >= 0) & (w_floor < self.pos_emb_width)
        w_ceil_valid = (w_ceil >= 0) & (w_ceil < self.pos_emb_width)
        h_floor = h_floor.clip(0, self.pos_emb_height - 1)
        h_ceil = h_ceil.clip(0, self.pos_emb_height - 1)
        w_floor = w_floor.clip(0, self.pos_emb_width - 1)
        w_ceil = w_ceil.clip(0, self.pos_emb_width - 1)

        h_floor_offset = h_floor * self.pos_emb_width
        h_ceil_offset = h_ceil * self.pos_emb_width
        indices = np.stack(
            [
                (h_floor_offset[:, None] + w_floor[None, :]).reshape(-1),
                (h_floor_offset[:, None] + w_ceil[None, :]).reshape(-1),
                (h_ceil_offset[:, None] + w_floor[None, :]).reshape(-1),
                (h_ceil_offset[:, None] + w_ceil[None, :]).reshape(-1),
            ]
        )
        weights = np.stack(
            [
                (
                    (1 - h_frac)[:, None]
                    * (1 - w_frac)[None, :]
                    * (h_floor_valid[:, None] & w_floor_valid[None, :])
                ).reshape(-1),
                (
                    (1 - h_frac)[:, None]
                    * w_frac[None, :]
                    * (h_floor_valid[:, None] & w_ceil_valid[None, :])
                ).reshape(-1),
                (
                    h_frac[:, None]
                    * (1 - w_frac)[None, :]
                    * (h_ceil_valid[:, None] & w_floor_valid[None, :])
                ).reshape(-1),
                (
                    h_frac[:, None]
                    * w_frac[None, :]
                    * (h_ceil_valid[:, None] & w_ceil_valid[None, :])
                ).reshape(-1),
            ]
        )
        return indices, weights

    def _get_pos_emb(
        self, grid_height: int, grid_width: int, device: torch.device
    ) -> torch.Tensor:
        indices, weights = self._get_pos_emb_layout(grid_height, grid_width)
        return (
            self.positional_embedding_vlm[async_tensor_h2d(indices, device=device)]
            * async_tensor_h2d(weights, device=device)[..., None]
        ).sum(0)

    def _get_pixel_shuffle_order(self, grid_height: int, grid_width: int) -> np.ndarray:
        factor = self.merge_size
        order = np.arange(grid_height * grid_width).reshape(
            grid_height // factor, factor, grid_width // factor, factor
        )
        return order.transpose(0, 2, 1, 3).reshape(-1)

    def _pixel_shuffle_downsample(
        self, hidden_states: torch.Tensor, order: torch.Tensor
    ) -> torch.Tensor:
        factor_sq = self.merge_size**2
        return (
            hidden_states[order]
            .view(-1, factor_sq, self.hidden_size)
            .permute(0, 2, 1)
            .contiguous()
            .view(-1, self.hidden_size * factor_sq)
        )

    def _get_sparse_permutation(
        self, grid_height: int, grid_width: int
    ) -> tuple[np.ndarray, list[int]]:
        block_height = self.pos_emb_height
        block_width = self.pos_emb_width
        padded_height = math.ceil(grid_height / block_height) * block_height
        padded_width = math.ceil(grid_width / block_width) * block_width
        indices = np.arange(grid_height * grid_width).reshape(grid_height, grid_width)
        indices = np.pad(
            indices,
            ((0, padded_height - grid_height), (0, padded_width - grid_width)),
            constant_values=-1,
        )
        indices = indices.reshape(
            padded_height // block_height,
            block_height,
            padded_width // block_width,
            block_width,
        )
        indices = indices.transpose(0, 2, 1, 3).reshape(-1)
        valid = (indices != -1).reshape(-1, block_height * block_width)
        return indices[indices != -1], valid.sum(axis=1).tolist()

    def _get_attention_metadata(
        self,
        seq_lens: Sequence[int],
        device: torch.device,
        *,
        pad_to_seqs: int | None = None,
        max_seqlen_override: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        cu_seqlens_np = np.concatenate(
            [
                np.zeros(1, dtype=np.int32),
                np.asarray(seq_lens, dtype=np.int32).cumsum(dtype=np.int32),
            ]
        )
        if (
            pad_to_seqs is not None
            and (num_seqs := len(cu_seqlens_np) - 1) < pad_to_seqs
        ):
            cu_seqlens_np = np.pad(
                cu_seqlens_np, (0, pad_to_seqs - num_seqs), mode="edge"
            )
        sequence_lengths = MMEncoderAttention.maybe_compute_seq_lens(
            self.attn_backend,
            cu_seqlens_np,
            device,
        )
        max_seqlen = torch.tensor(
            MMEncoderAttention.compute_max_seqlen(
                self.attn_backend,
                cu_seqlens_np
                if max_seqlen_override is None
                else np.array([0, max_seqlen_override], dtype=np.int32),
            ),
            dtype=torch.int32,
        )
        cu_seqlens = MMEncoderAttention.maybe_recompute_cu_seqlens(
            self.attn_backend,
            cu_seqlens_np,
            self.hidden_size,
            self.tp_size,
            device,
            fp8_padded_hidden_size=self.fp8_padded_hidden_size,
        )
        return cu_seqlens, max_seqlen, sequence_lengths

    def _get_max_window_seqs(self, total_patches: int, max_groups: int) -> int:
        bound = (
            cdiv(total_patches, self.pos_emb_height * self.pos_emb_width)
            + cdiv(total_patches, self.merge_size * self.pos_emb_height)
            + cdiv(total_patches, self.merge_size * self.pos_emb_width)
            + max_groups
        )
        return min(total_patches, bound)

    def _pool_video_features(
        self,
        hidden_states: torch.Tensor,
        grids: Sequence[tuple[int, int]],
        pool_factor: int,
    ) -> tuple[torch.Tensor, list[tuple[int, int]]]:
        """Average `pool_factor x pool_factor` patch blocks before pixel shuffle."""
        dim = hidden_states.shape[-1]
        pooled_chunks: list[torch.Tensor] = []
        pooled_grids: list[tuple[int, int]] = []
        offset = 0
        for grid_height, grid_width in grids:
            if grid_height % pool_factor or grid_width % pool_factor:
                raise ValueError(
                    f"MuseGlimmer video patch grid ({grid_height}, {grid_width}) "
                    f"must be divisible by pool_factor={pool_factor}"
                )
            n = grid_height * grid_width
            ph = grid_height // pool_factor
            pw = grid_width // pool_factor
            chunk = (
                hidden_states[offset : offset + n]
                .view(ph, pool_factor, pw, pool_factor, dim)
                .float()
                .mean(dim=(1, 3))
                .to(hidden_states.dtype)
                .reshape(-1, dim)
            )
            pooled_chunks.append(chunk)
            pooled_grids.append((ph, pw))
            offset += n
        return torch.cat(pooled_chunks, dim=0), pooled_grids

    def _normalize_pixel_values(
        self, pixel_values: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        return self.input_norm(
            pixel_values.reshape(-1, pixel_values.shape[-1] // self.patch_temporal),
            dtype,
        ).view(pixel_values.shape)

    def prepare_encoder_metadata(
        self,
        grids: Sequence[tuple[int, int]],
        *,
        pool_factor: int = 1,
        max_batch_size: int | None = None,
        max_window_seqs: int | None = None,
        max_seqlen_override: int | None = None,
        max_seqlen_window_override: int | None = None,
    ) -> dict[str, torch.Tensor]:
        device = self.conv1_linear.weight.device
        dtype = self.conv1_linear.weight.dtype
        global_seq_lens = [
            grid_height * grid_width for grid_height, grid_width in grids
        ]
        layouts: dict[
            tuple[int, int],
            tuple[np.ndarray, np.ndarray, tuple[np.ndarray, list[int]] | None],
        ] = {}
        heights: list[np.ndarray] = []
        widths: list[np.ndarray] = []
        window_orders: list[np.ndarray] = []
        sparse_seq_lens: list[int] = []
        offset = 0
        min_div = self.merge_size * pool_factor
        for grid in grids:
            grid_height, grid_width = grid
            if grid_height % min_div or grid_width % min_div:
                raise ValueError(
                    f"MuseGlimmer vision grid ({grid_height}, {grid_width}) must be "
                    f"divisible by merge_size * pool_factor ({min_div})"
                )
            if grid not in layouts:
                rows, cols = np.divmod(np.arange(grid_height * grid_width), grid_width)
                layouts[grid] = (
                    rows + 1,
                    cols + 1,
                    self._get_sparse_permutation(grid_height, grid_width)
                    if self.has_sparse_layers
                    else None,
                )
            height, width, sparse_layout = layouts[grid]
            heights.append(height)
            widths.append(width)
            if sparse_layout is not None:
                window_order, seq_lens = sparse_layout
                window_orders.append(offset + window_order)
                sparse_seq_lens.extend(seq_lens)
            offset += grid_height * grid_width

        pos_embs = {
            grid: self._get_pos_emb(*grid, device).to(dtype) for grid in layouts
        }
        pos_emb = torch.cat([pos_embs[grid] for grid in grids])
        rotary_pos_emb_cos, rotary_pos_emb_sin = self._make_2d_rope(
            async_tensor_h2d(np.concatenate(heights).astype(np.float32), device=device),
            async_tensor_h2d(np.concatenate(widths).astype(np.float32), device=device),
        )

        cu_seqlens, max_seqlen, sequence_lengths = self._get_attention_metadata(
            global_seq_lens,
            device,
            pad_to_seqs=max_batch_size,
            max_seqlen_override=max_seqlen_override,
        )
        metadata: dict[str, torch.Tensor] = {
            "pos_emb": pos_emb,
            "cu_seqlens": cu_seqlens,
            "max_seqlen": max_seqlen,
        }
        if sequence_lengths is not None:
            metadata["sequence_lengths"] = sequence_lengths

        if self.has_sparse_layers:
            window_order = np.concatenate(window_orders)
            permutation = async_tensor_h2d(window_order, device=device)
            inverse_order = np.empty_like(window_order)
            inverse_order[window_order] = np.arange(len(window_order))
            inverse = async_tensor_h2d(inverse_order, device=device)
            rotary_pos_emb_cos = rotary_pos_emb_cos[permutation]
            rotary_pos_emb_sin = rotary_pos_emb_sin[permutation]
            (
                cu_window_seqlens,
                max_seqlen_window,
                sequence_lengths_window,
            ) = self._get_attention_metadata(
                sparse_seq_lens,
                device,
                pad_to_seqs=max_window_seqs,
                max_seqlen_override=max_seqlen_window_override,
            )
            metadata["permutation"] = permutation
            metadata["inverse"] = inverse
            metadata["cu_window_seqlens"] = cu_window_seqlens
            metadata["max_seqlen_window"] = max_seqlen_window
            if sequence_lengths_window is not None:
                metadata["sequence_lengths_window"] = sequence_lengths_window

        metadata["rotary_pos_emb_cos"] = rotary_pos_emb_cos
        metadata["rotary_pos_emb_sin"] = rotary_pos_emb_sin

        post_grids = (
            [(gh // pool_factor, gw // pool_factor) for gh, gw in grids]
            if pool_factor > 1
            else grids
        )
        shuffle_cache: dict[tuple[int, int], np.ndarray] = {}
        shuffle_orders: list[np.ndarray] = []
        post_offset = 0
        for grid_height, grid_width in post_grids:
            order = shuffle_cache.get((grid_height, grid_width))
            if order is None:
                order = self._get_pixel_shuffle_order(grid_height, grid_width)
                shuffle_cache[(grid_height, grid_width)] = order
            shuffle_orders.append(post_offset + order)
            post_offset += grid_height * grid_width
        metadata["shuffle_order"] = async_tensor_h2d(
            np.concatenate(shuffle_orders), device=device
        )
        return metadata

    def _forward_chunk(
        self,
        pixel_values: torch.Tensor,
        grids: Sequence[tuple[int, int]] | None,
        pool_factor: int = 1,
        *,
        encoder_metadata: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        device = self.conv1_linear.weight.device
        dtype = self.conv1_linear.weight.dtype
        if encoder_metadata is None:
            assert grids is not None
            encoder_metadata = self.prepare_encoder_metadata(
                grids, pool_factor=pool_factor
            )

        pixel_values = self._normalize_pixel_values(pixel_values.to(device), dtype)
        if grids is not None:
            # Per group: one matmul over all groups is not bit-identical on all GPUs.
            split_sizes = [
                grid_height * grid_width for grid_height, grid_width in grids
            ]
            hidden_states = torch.cat(
                [
                    self.conv1_linear(patches)
                    for patches in pixel_values.split(split_sizes)
                ]
            )
        else:
            hidden_states = self.conv1_linear(pixel_values)

        hidden_states = self.ln_pre(hidden_states + encoder_metadata["pos_emb"])
        if self.has_sparse_layers:
            hidden_states = hidden_states[encoder_metadata["permutation"]]

        hidden_states = hidden_states.unsqueeze(0)
        rotary_pos_emb_cos = encoder_metadata["rotary_pos_emb_cos"]
        rotary_pos_emb_sin = encoder_metadata["rotary_pos_emb_sin"]
        global_attention_metadata = (
            encoder_metadata["cu_seqlens"],
            encoder_metadata["max_seqlen"],
            encoder_metadata.get("sequence_lengths"),
        )
        sparse_attention_metadata = (
            (
                encoder_metadata["cu_window_seqlens"],
                encoder_metadata["max_seqlen_window"],
                encoder_metadata.get("sequence_lengths_window"),
            )
            if self.has_sparse_layers
            else None
        )
        for layer_type, block in zip(self.layer_types, self.transformer):
            attention_metadata = (
                global_attention_metadata
                if layer_type == "full_attention"
                else sparse_attention_metadata
            )
            assert attention_metadata is not None
            hidden_states = block(
                hidden_states,
                rotary_pos_emb_cos,
                rotary_pos_emb_sin,
                *attention_metadata,
            )

        hidden_states = hidden_states.squeeze(0)
        if self.has_sparse_layers:
            hidden_states = hidden_states[encoder_metadata["inverse"]]
        hidden_states = self.ln_post(hidden_states)

        if pool_factor > 1:
            assert grids is not None
            hidden_states, _ = self._pool_video_features(
                hidden_states, grids, pool_factor
            )

        return self._pixel_shuffle_downsample(
            hidden_states,
            encoder_metadata["shuffle_order"],
        )

    def forward(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor | None,
        pool_factor: int = 1,
        *,
        encoder_metadata: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if encoder_metadata is not None:
            return self._forward_chunk(
                pixel_values, None, encoder_metadata=encoder_metadata
            )
        assert grid_thw is not None

        # Each temporal group of an image or video is encoded independently;
        # chunk long videos along temporal-group boundaries to bound peak VRAM
        # and kernel launch sizes without changing attention math.
        grids = [
            (int(grid_height), int(grid_width))
            for num_groups, grid_height, grid_width in grid_thw.tolist()
            for _ in range(int(num_groups))
        ]
        outputs: list[torch.Tensor] = []
        chunk_grids: list[tuple[int, int]] = []
        chunk_patches = 0
        patch_offset = 0
        for grid in grids:
            g_patches = grid[0] * grid[1]
            if (
                chunk_grids
                and chunk_patches + g_patches > _VISION_MAX_PATCHES_PER_CHUNK
            ):
                outputs.append(
                    self._forward_chunk(
                        pixel_values[patch_offset : patch_offset + chunk_patches],
                        chunk_grids,
                        pool_factor,
                    )
                )
                patch_offset += chunk_patches
                chunk_grids = []
                chunk_patches = 0
            chunk_grids.append(grid)
            chunk_patches += g_patches
        if chunk_grids:
            outputs.append(
                self._forward_chunk(
                    pixel_values[patch_offset : patch_offset + chunk_patches],
                    chunk_grids,
                    pool_factor,
                )
            )
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)


class MuseGlimmerVisionAdapter(nn.Module):
    def __init__(self, config: MuseGlimmerConfig) -> None:
        super().__init__()
        self.c_fc = nn.Linear(
            config.out_hidden_size, config.projector_hidden_size, bias=False
        )
        self.c_proj = nn.Linear(
            config.projector_hidden_size, config.projector_hidden_size, bias=False
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return F.gelu(self.c_proj(F.gelu(self.c_fc(hidden_states))))


class MuseGlimmerMLP(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_activation: str,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.gate_up_proj",
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.down_proj",
        )
        if hidden_activation != "silu":
            raise ValueError(
                f"MuseGlimmer uses `silu` as the hidden activation; "
                f"got `{hidden_activation}`."
            )
        self.act_fn = SiluAndMul()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_up, _ = self.gate_up_proj(x)
        x = maybe_fused_act_quant(self.act_fn, gate_up, self.down_proj)
        x, _ = self.down_proj(x)
        return x


_QKVG_PROJS = ("q_proj", "k_proj", "v_proj", "output_gate_proj")
_QKVG_MAPPER = WeightsMapper(
    orig_to_new_stacked={
        f".self_attn.{name}.": (".self_attn.qkv_proj.", idx)
        for idx, name in enumerate(_QKVG_PROJS)
    }
)


def _can_pack_output_gate(vllm_config: VllmConfig, prefix: str) -> bool:
    if current_platform.is_rocm():
        from vllm.platforms.rocm import on_gfx950

        if not on_gfx950():
            return False
    elif not current_platform.is_cuda():
        return False

    # MergedColumnParallelLinear doesn't replicate KV heads or implement
    # QKVParallelLinear's LoRA sharding.
    if (
        vllm_config.parallel_config.tensor_parallel_size != 1
        or vllm_config.lora_config is not None
        or vllm_config.model_config.dtype != torch.bfloat16
    ):
        return False

    quant = vllm_config.quant_config
    if quant is None:
        return True
    if quant.get_name() != "modelopt_mixed":
        return False

    # Only fuse the weight-only recipe. Never change the gate's activation
    # precision or silently quantize a projection that was excluded.
    config = _text_config(vllm_config.model_config.hf_config)
    return all(
        quant.get_linear_format(f"{prefix}.layers.{i}.self_attn.{name}")
        == (("group_size", "16"), ("quant_algo", "W4A16_NVFP4"))
        for i in range(config.num_hidden_layers)
        for name in _QKVG_PROJS
    )


class MuseGlimmerAttention(nn.Module):
    def __init__(
        self,
        config,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        pack_output_gate: bool = False,
    ) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = extract_layer_index(prefix)

        tp_size = get_tensor_model_parallel_world_size()
        self.hidden_size = config.hidden_size
        self.total_num_heads = config.num_attention_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = config.num_key_value_heads
        if self.total_num_kv_heads >= tp_size:
            assert self.total_num_kv_heads % tp_size == 0
        else:
            assert tp_size % self.total_num_kv_heads == 0
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        # MuseGlimmer overrides Gemma2's query_pre_attn_scalar scaling with the
        # standard 1/sqrt(head_dim). The query is *additionally* pre-scaled by
        # scale_query_by after QK-norm (see forward).
        self.scaling = self.head_dim**-0.5

        # iRoPE: layers with a zero RoPE theta are NoPE
        self.use_rope = bool(config.layer_rope_theta[self.layer_idx])

        # Weightless, computed in fp32, applied per head over head_dim.
        self.qk_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, has_weight=False)
        self.scale_query_by = config.qk_scale_factor

        if pack_output_gate:
            self.qkv_proj = MergedColumnParallelLinear(
                self.hidden_size,
                [self.q_size, self.kv_size, self.kv_size, self.q_size],
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.qkv_proj",
            )
            self.qkv_proj.requires_shared_weight_global_scale = True
            self.output_gate_proj = None
        else:
            self.qkv_proj = QKVParallelLinear(
                self.hidden_size,
                self.head_dim,
                self.total_num_heads,
                self.total_num_kv_heads,
                bias=False,
                quant_config=quant_config,
                prefix=f"{prefix}.qkv_proj",
            )
            self.output_gate_proj = ColumnParallelLinear(
                self.hidden_size,
                self.total_num_heads * self.head_dim,
                bias=False,
                gather_output=False,
                quant_config=quant_config,
                prefix=f"{prefix}.output_gate_proj",
            )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )

        self.rotary_emb = (
            get_rope(
                self.head_dim,
                max_position=config.max_position_embeddings,
                rope_parameters=config.rope_parameters,
                # HF converter permutes q/k to NEOX (half-split)
                # layout via _permute_for_rope
                is_neox_style=True,
            )
            if self.use_rope
            else None
        )

        self.use_fused_qk = (
            current_platform.is_cuda_alike()
            and self.head_dim == 128
            and (
                self.rotary_emb is None
                or (
                    type(self.rotary_emb) is RotaryEmbedding
                    and self.rotary_emb.rotary_dim == self.head_dim
                )
            )
        )

        is_sliding = config.layer_types[self.layer_idx] == "sliding_attention"
        sliding_window = config.sliding_window if is_sliding else None
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            num_kv_heads=self.num_kv_heads,
            cache_config=cache_config,
            quant_config=quant_config,
            logits_soft_cap=None,  # MuseGlimmer sets attn_logit_softcapping = None
            per_layer_sliding_window=sliding_window,
            prefix=f"{prefix}.attn",
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        gate = None
        if self.output_gate_proj is None:
            qkv, gate = qkv.split([self.q_size + 2 * self.kv_size, self.q_size], dim=-1)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

        if self.use_fused_qk and qkv.dtype == torch.bfloat16 and positions.ndim == 1:
            q, k = fused_weightless_qk_norm_rope(
                qkv,
                positions,
                self.rotary_emb.cos_sin_cache if self.rotary_emb is not None else None,
                self.num_heads,
                self.num_kv_heads,
                self.qk_norm.variance_epsilon,
                self.scale_query_by,
            )
        else:
            # QK-norm over head_dim, fp32, applied BEFORE RoPE; then pre-scale q.
            q = q.reshape(-1, self.head_dim)
            q = self.qk_norm(q).reshape(-1, self.q_size) * self.scale_query_by
            k = k.reshape(-1, self.head_dim)
            k = self.qk_norm(k).reshape(-1, self.kv_size)
            q = q.to(v.dtype)
            k = k.to(v.dtype)

            if self.rotary_emb is not None:
                q, k = self.rotary_emb(positions, q, k)

        attn_output = self.attn(q, k, v)

        if gate is None:
            assert self.output_gate_proj is not None
            gate, _ = self.output_gate_proj(hidden_states)
            attn_output = torch.sigmoid(gate) * attn_output
        else:
            attn_output = apply_packed_gate(attn_output, gate)

        output, _ = self.o_proj(attn_output)
        return output


class MuseGlimmerDecoderLayer(nn.Module):
    def __init__(
        self,
        config,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        pack_output_gate: bool = False,
    ) -> None:
        super().__init__()
        self.self_attn = MuseGlimmerAttention(
            config=config,
            cache_config=cache_config,
            quant_config=quant_config,
            pack_output_gate=pack_output_gate,
            prefix=f"{prefix}.self_attn",
        )
        self.mlp = MuseGlimmerMLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_activation=config.hidden_activation,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        # Sandwich norms with baked +1 offset. Pre-norms use rms_norm_eps; the
        # post-norms use the (typically smaller) post_norm_eps.
        self.input_layernorm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = GemmaRMSNorm(
            config.hidden_size, eps=config.post_norm_eps
        )
        self.pre_feedforward_layernorm = GemmaRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.post_feedforward_layernorm = GemmaRMSNorm(
            config.hidden_size, eps=config.post_norm_eps
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
        *,
        normalized_input: torch.Tensor | None = None,
        next_input_norm: GemmaRMSNorm | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # The decoder provides a normalized input or the next layer's norm
        # when fusing across layers. Standalone layers use the ordinary norms.
        fuse = normalized_input is not None or next_input_norm is not None
        residual = hidden_states
        if normalized_input is None:
            normalized_input = self.input_layernorm(hidden_states)
        x = self.self_attn(positions=positions, hidden_states=normalized_input)
        post = self.post_attention_layernorm
        pre = self.pre_feedforward_layernorm
        if fuse:
            x, residual = fused_sandwich_norm(
                x,
                residual,
                post.weight,
                pre.weight,
                post.variance_epsilon,
                pre.variance_epsilon,
            )
        else:
            residual = residual + post(x)
            x = pre(residual)

        x = self.mlp(x)
        post = self.post_feedforward_layernorm
        if next_input_norm is not None:
            normalized, hidden_states = fused_sandwich_norm(
                x,
                residual,
                post.weight,
                next_input_norm.weight,
                post.variance_epsilon,
                next_input_norm.variance_epsilon,
            )
            # The draft taps the unnormalized state at this boundary.
            return hidden_states, normalized
        return residual + post(x), residual


class MuseGlimmerModel(nn.Module, EagleModelMixin):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = _text_config(vllm_config.model_config.hf_config)
        cache_config = vllm_config.cache_config
        quant_config = vllm_config.quant_config
        self.config = config
        self.quant_config = quant_config

        self.embed_tokens = VocabParallelEmbedding(
            config.vocab_size,
            config.hidden_size,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "embed_tokens"),
        )
        # MuseGlimmer normalizes token embeddings with a weightless RMSNorm instead of
        # Gemma's sqrt(hidden_size) multiplier.
        self.embed_norm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, has_weight=False
        )

        self.fuse_across_layers = (
            current_platform.is_cuda_alike()
            and vllm_config.model_config.dtype == torch.bfloat16
            and config.hidden_size <= 8192
        )
        self.pack_output_gate = _can_pack_output_gate(vllm_config, prefix)
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: MuseGlimmerDecoderLayer(
                config,
                cache_config,
                quant_config,
                prefix=prefix,
                pack_output_gate=self.pack_output_gate,
            ),
            prefix=f"{prefix}.layers",
        )
        # Final norm: weight-as-scale, no offset.
        self.norm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps, dtype=torch.float32
        )
        self.make_empty_intermediate_tensors = make_empty_intermediate_tensors_factory(
            ["hidden_states", "residual"], config.hidden_size
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_norm(self.embed_tokens(input_ids))

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors:
        if get_pp_group().is_first_rank:
            if inputs_embeds is not None:
                hidden_states = inputs_embeds
            else:
                hidden_states = self.embed_input_ids(input_ids)
            residual = None
        else:
            assert intermediate_tensors is not None
            hidden_states = intermediate_tensors["hidden_states"]
            residual = intermediate_tensors["residual"]
        aux_hidden_states = self._maybe_add_hidden_state(
            [], self.start_layer, hidden_states, None
        )
        fuse = self.fuse_across_layers and hidden_states.dtype == torch.bfloat16
        normalized = None
        for layer_idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer),
            start=self.start_layer,
        ):
            next_input_norm = None
            if fuse and layer_idx + 1 < self.end_layer:
                next_input_norm = self.layers[layer_idx + 1].input_layernorm
            hidden_states, residual = layer(
                positions,
                hidden_states,
                residual,
                normalized_input=normalized,
                next_input_norm=next_input_norm,
            )
            normalized = residual if next_input_norm is not None else None
            self._maybe_add_hidden_state(
                aux_hidden_states, layer_idx + 1, hidden_states, None
            )
        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )
        hidden_states = self.norm(hidden_states)
        if len(aux_hidden_states) > 0:
            return hidden_states, aux_hidden_states
        return hidden_states


@MULTIMODAL_REGISTRY.register_processor(
    MuseGlimmerMultiModalProcessor,
    info=MuseGlimmerProcessingInfo,
    dummy_inputs=MuseGlimmerDummyInputsBuilder,
)
class MuseGlimmerForCausalLM(
    nn.Module,
    SupportsLoRA,
    SupportsMultiModal,
    SupportsPP,
    SupportsEagle3,
    SupportsEncoderCudaGraph,
):
    supports_mm_device_do_normalize = True

    # Weight-name normalization. Two checkpoint conventions are supported:
    #
    #   * HF MuseGlimmer export (``convert_muse_glimmer_weights_to_hf.py``): the
    #     multimodal ``MuseGlimmerConfig`` prefixes the language model with
    #     ``model.language_model.``; the per-layer sandwich norms are already
    #     named ``input_layernorm`` / ``post_attention_layernorm`` /
    #     ``pre_feedforward_layernorm`` / ``post_feedforward_layernorm``.
    #
    #   * Legacy HF export (an earlier checkpoint convention): uses ``model.``
    #     and a different sandwich-norm naming where ``post_attn_norm`` is the
    #     true post-attention norm and ``post_attention_layernorm`` is actually
    #     the pre-feedforward norm. We remap those to MuseGlimmer's names.
    #
    # CONVENTION DISAMBIGUATION (critical): the two checkpoint families use
    # DIFFERENT sandwich-norm names, and they must not be conflated:
    #
    #   * Canonical MuseGlimmer export (current
    #     ``convert_muse_glimmer_weights_to_hf.py`` — what partners ship):
    #     keys are ``model.language_model.layers.N.*`` and
    #     the norms are ALREADY named ``input_layernorm`` /
    #     ``post_attention_layernorm`` / ``pre_feedforward_layernorm`` /
    #     ``post_feedforward_layernorm``. No norm rename needed — pass through.
    #
    #   * Legacy HF export (an earlier checkpoint convention): keys are
    #     ``model.layers.N.*`` and the sandwich norms are
    #     named ``input_layernorm`` / ``post_attention_layernorm`` (this one is
    #     actually the PRE-feedforward norm) / ``post_attn_norm`` (the true
    #     post-attention norm) / ``post_ffn_norm``. These must be remapped.
    #
    # The unambiguous discriminator is the PREFIX: legacy keys start with
    # ``model.layers.`` while canonical keys start with
    # ``model.language_model.layers.``. ``orig_to_new_regex`` runs BEFORE the
    # prefix strip (see WeightsMapper._map_name_with_shard), so we anchor the
    # legacy renames on ``^model\.layers\.`` — they fire ONLY on legacy keys and
    # leave canonical/partner checkpoints untouched. Rule order within the regex
    # dict matters: the ``post_attention_layernorm`` -> ``pre_feedforward_...``
    # rule must precede the ``post_attn_norm`` -> ``post_attention_layernorm``
    # rule so the latter's output is not re-captured by the former (regex rules
    # apply as a single forward pass).
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_regex={
            re.compile(r"\.attn\.proj(?=\.|$)"): ".attn.o_proj",
            re.compile(r"\.mlp\.fc1(?=\.|$)"): ".mlp.c_fc",
            re.compile(r"\.mlp\.fc2(?=\.|$)"): ".mlp.c_proj",
            re.compile(r"^(model\.vision_tower\..+)\.weight_scale_inv$"): (
                r"\1.weight_scale"
            ),
        },
        orig_to_new_substr={
            "model.vision_tower.patch_embedder.position_embedding_table.weight": (
                "model.vision_tower.positional_embedding_vlm"
            ),
            "model.vision_tower.layers.": "model.vision_tower.transformer.",
            ".norm1.": ".ln_1.",
            ".norm2.": ".ln_2.",
            ".self_attn.gate_proj": ".self_attn.output_gate_proj",
        },
        orig_to_new_prefix={
            "model.rotary_emb.": None,
            "model.language_model.": "model.",
            "language_model.": "model.",
            "model.vision_tower.patch_embedder.patch_embedding.": (
                "model.vision_tower.conv1_linear."
            ),
            "model.vision_tower.": "vision_encoder.",
            "vision_tower.": "vision_encoder.",
            "model.vision_encoder.": "vision_encoder.",
            "model.vision_adapter.fc1.": "model.vision_adapter.c_fc.",
            "model.vision_adapter.fc2.": "model.vision_adapter.c_proj.",
            "model.vision_adapter.": "vision_adapter.",
            "model.vision_projection.": "vision_projection.",
        },
        orig_to_new_stacked={
            ".q_proj": (".qkv_proj", "q"),
            ".k_proj": (".qkv_proj", "k"),
            ".v_proj": (".qkv_proj", "v"),
            ".gate_proj": (".gate_up_proj", 0),
            ".up_proj": (".gate_up_proj", 1),
        },
    )

    packed_modules_mapping = {
        "qkv_proj": ["q_proj", "k_proj", "v_proj"],
        "gate_up_proj": ["gate_proj", "up_proj"],
    }

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        if modality.startswith("image"):
            return IMAGE_TOKEN
        if modality.startswith("video"):
            return VIDEO_TOKEN
        raise ValueError(f"Unsupported MuseGlimmer modality: {modality}")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        config = vllm_config.model_config.hf_config
        text_config = _text_config(config)
        if current_platform.is_rocm() and vllm_config.quant_config is not None:
            from vllm.models.muse_glimmer.amd.nvfp4 import (
                with_glimmer_nvfp4,
            )

            vllm_config = with_glimmer_nvfp4(vllm_config)
        quant_config = vllm_config.quant_config
        self.config = config
        self.text_config = text_config
        self.quant_config = quant_config
        self.has_vision = _muse_glimmer_has_vision(config)

        with self._mark_language_model(vllm_config):
            self.model = MuseGlimmerModel(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "model"),
            )

        self.vision_encoder: MuseGlimmerVisionEncoder | None
        self.vision_adapter: MuseGlimmerVisionAdapter | None
        if self.has_vision:
            with self._mark_tower_model(vllm_config, {"image", "video"}):
                self.vision_encoder = MuseGlimmerVisionEncoder(
                    config,
                    quant_config=quant_config,
                    prefix=maybe_prefix(prefix, "vision_encoder"),
                    input_norm=build_mm_input_norm(vllm_config.model_config),
                )
                self.vision_adapter = MuseGlimmerVisionAdapter(config)
                self.vision_projection = nn.Linear(
                    config.projector_hidden_size,
                    text_config.hidden_size,
                    bias=False,
                )
        else:
            self.vision_encoder = None
            self.vision_adapter = None
            self.vision_projection = None

        self.lm_head = ParallelLMHead(
            text_config.vocab_size,
            text_config.hidden_size,
            quant_config=quant_config,
            prefix=maybe_prefix(prefix, "lm_head"),
        )
        self.output_multiplier = text_config.output_multiplier
        self.final_logit_softcapping = text_config.final_logit_softcapping
        self.logits_processor = LogitsProcessor(text_config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )
        self.configure_mm_token_handling(
            text_config.vocab_size,
            [
                getattr(config, "image_token_id", 200092),
                getattr(config, "video_token_id", 200091),
            ],
        )

    def _parse_and_validate_image_input(
        self,
        **kwargs: object,
    ) -> MuseGlimmerImagePixelInputs | None:
        pixel_values = kwargs.pop("pixel_values", None)
        if pixel_values is None:
            return None
        return MuseGlimmerImagePixelInputs(
            type="pixel_values",
            pixel_values=pixel_values,
            image_grid_thw=kwargs.pop("image_grid_thw", None),
        )

    def _parse_and_validate_video_input(
        self,
        **kwargs: object,
    ) -> MuseGlimmerVideoPixelInputs | None:
        kwargs.pop("video_group_timestamps", None)
        pixel_values_videos = kwargs.pop("pixel_values_videos", None)
        if pixel_values_videos is None:
            return None
        return MuseGlimmerVideoPixelInputs(
            type="pixel_values_videos",
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=kwargs.pop("video_grid_thw", None),
        )

    def _project_vision_features(self, features: torch.Tensor) -> torch.Tensor:
        assert self.vision_adapter is not None and self.vision_projection is not None
        features = self.vision_adapter(features)
        features = self.vision_projection(features)
        # Weightless RMSNorm via F.rms_norm so eager vision encoding uses
        # PyTorch's fused kernel instead of unfused native IR under Inductor.
        return F.rms_norm(
            features,
            (features.shape[-1],),
            eps=self.text_config.rms_norm_eps,
        )

    def _encode_pixel_values(
        self,
        pixel_values: torch.Tensor,
        grid_thw: torch.Tensor,
        pool_factor: int = 1,
    ) -> tuple[torch.Tensor, ...]:
        if (
            self.vision_encoder is None
            or self.vision_adapter is None
            or self.vision_projection is None
        ):
            raise ValueError("This MuseGlimmer checkpoint has no vision tower")
        features = self.vision_encoder(pixel_values, grid_thw, pool_factor=pool_factor)
        features = self._project_vision_features(features)
        merge_length = (self.vision_encoder.merge_size * pool_factor) ** 2
        return features.split((grid_thw.prod(-1) // merge_length).tolist())

    def get_encoder_cudagraph_config(self) -> EncoderCudaGraphConfig:
        assert self.vision_encoder is not None
        attn_backend = self.vision_encoder.attn_backend
        graph_safe = attn_backend != AttentionBackendEnum.TORCH_SDPA and not any(
            b.attn.attn._fp8_dynamic_scale for b in self.vision_encoder.transformer
        )
        cu_keys = (
            ("cu_seqlens", "cu_window_seqlens")
            if self.vision_encoder.has_sparse_layers
            else ("cu_seqlens",)
        )
        buffer_keys = [
            "pixel_values",
            "pos_emb",
            "rotary_pos_emb_cos",
            "rotary_pos_emb_sin",
            "cu_seqlens",
            "max_seqlen",
            "sequence_lengths",
            "shuffle_order",
        ]
        if self.vision_encoder.has_sparse_layers:
            buffer_keys.extend(
                [
                    "permutation",
                    "inverse",
                    "cu_window_seqlens",
                    "max_seqlen_window",
                    "sequence_lengths_window",
                ]
            )
        return EncoderCudaGraphConfig(
            modalities=["image"] if graph_safe else [],
            buffer_keys=buffer_keys,
            out_hidden_size=self.text_config.hidden_size,
            padding_logics=MMEncoderAttention.get_cu_seqlens_padding_logics(
                attn_backend, *cu_keys
            ),
        )

    def get_encoder_cudagraph_item_specs(
        self,
        mm_kwargs: dict[str, Any],
    ) -> list[EncoderItemSpec]:
        assert self.vision_encoder is not None
        merge_sq = self.vision_encoder.merge_size**2
        return [
            EncoderItemSpec(
                input_size=patches,
                output_tokens=patches // merge_sq,
            )
            for patches in mm_kwargs["image_grid_thw"].prod(-1).tolist()
        ]

    def select_encoder_cudagraph_items(
        self,
        mm_kwargs: dict[str, Any],
        indices: list[int],
    ) -> dict[str, Any]:
        grid_thw = mm_kwargs["image_grid_thw"]
        pixel_values = mm_kwargs["pixel_values"]
        cum_patches = [0, *grid_thw.prod(-1).cumsum(0).tolist()]
        selected_pv = torch.cat(
            [pixel_values[cum_patches[i] : cum_patches[i + 1]] for i in indices]
        )
        return {
            "pixel_values": selected_pv,
            "image_grid_thw": grid_thw[indices],
        }

    def prepare_encoder_cudagraph_capture_inputs(
        self,
        token_budget: int,
        max_batch_size: int,
        max_frames_per_batch: int,
        device: torch.device,
        dtype: torch.dtype,
        path: str = "default",
        axis_keys: tuple[Hashable, ...] | None = None,
    ) -> EncoderCudaGraphCaptureInputs:
        assert self.vision_encoder is not None
        encoder = self.vision_encoder
        m = encoder.merge_size
        grids = [(m, token_budget * m)]
        total_patches = token_budget * m * m
        dummy_pixel_values = torch.zeros(
            total_patches,
            encoder.conv1_linear.in_features,
            device=device,
            dtype=encoder.input_norm.input_dtype or dtype,
        )
        max_window_seqs = encoder._get_max_window_seqs(total_patches, max_batch_size)
        max_window_len = min(
            total_patches, encoder.pos_emb_height * encoder.pos_emb_width
        )
        metadata = encoder.prepare_encoder_metadata(
            grids,
            max_batch_size=max_batch_size,
            max_window_seqs=max_window_seqs,
            max_seqlen_override=total_patches,
            max_seqlen_window_override=max_window_len,
        )
        return EncoderCudaGraphCaptureInputs(
            values={"pixel_values": dummy_pixel_values, **metadata}
        )

    def prepare_encoder_cudagraph_replay_buffers(
        self,
        mm_kwargs: dict[str, Any],
        max_batch_size: int,
        max_frames_per_batch: int,
        path: str = "default",
    ) -> EncoderCudaGraphReplayBuffers:
        assert self.vision_encoder is not None
        grids = [
            (int(h), int(w))
            for t, h, w in mm_kwargs["image_grid_thw"].tolist()
            for _ in range(int(t))
        ]
        metadata = self.vision_encoder.prepare_encoder_metadata(grids)
        return EncoderCudaGraphReplayBuffers(
            values={"pixel_values": mm_kwargs["pixel_values"], **metadata}
        )

    def encoder_cudagraph_forward(
        self,
        values: dict[str, torch.Tensor],
        path: str = "default",
    ) -> torch.Tensor:
        assert self.vision_encoder is not None
        features = self.vision_encoder(
            values["pixel_values"], None, encoder_metadata=values
        )
        return self._project_vision_features(features)

    def encoder_eager_forward(
        self,
        mm_kwargs: dict[str, Any],
        path: str = "default",
    ) -> torch.Tensor:
        assert self.vision_encoder is not None
        features = self.vision_encoder(
            mm_kwargs["pixel_values"], mm_kwargs["image_grid_thw"]
        )
        return self._project_vision_features(features)

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        image_input = self._parse_and_validate_image_input(**kwargs)
        video_input = self._parse_and_validate_video_input(**kwargs)

        embeddings: list[torch.Tensor] = []
        for key in kwargs:
            if key == "pixel_values" and image_input is not None:
                embeddings.extend(
                    self._encode_pixel_values(
                        image_input["pixel_values"], image_input["image_grid_thw"]
                    )
                )
            elif key == "pixel_values_videos" and video_input is not None:
                pool_factor = (
                    self.vision_encoder.video_pool_factor
                    if self.vision_encoder is not None
                    else 1
                )
                embeddings.extend(
                    self._encode_pixel_values(
                        video_input["pixel_values_videos"],
                        video_input["video_grid_thw"],
                        pool_factor=pool_factor,
                    )
                )
        return embeddings

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        logits = self.logits_processor(self.lm_head, hidden_states)
        if logits is None:
            return None
        return scale_and_soft_cap(
            logits, self.output_multiplier, self.final_logit_softcapping
        )

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(self)
        mapper = self.hf_to_vllm_mapper
        if self.model.pack_output_gate:
            # Route the text attention shards before generic QKV / MLP rules.
            mapper = _QKVG_MAPPER | mapper
        return loader.load_weights(weights, mapper=mapper)

    def get_mm_mapping(self) -> MultiModelKeys:
        """Get the module prefix in multimodal models"""
        return MultiModelKeys.from_string_field(
            language_model="model",
            connector=["vision_adapter.", "vision_projection."],
            tower_model="vision_encoder.",
        )
