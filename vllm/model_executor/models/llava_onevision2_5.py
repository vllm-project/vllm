# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inference-only LLaVA-OneVision-2.5 model for vLLM.

* Reuses the OV2 vision tower. The released 4B checkpoint merges 3x3 patches
  into one visual token.
* Computes M-RoPE positions from source patch coordinates and preserves the
  text position cursor used during training.
* Encodes sampled frames and codec canvases through the same vision tower.
  The checkpoint processor supplies point or range timestamps for codec canvases.
"""

import hashlib
import math
import os
import stat
from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import cached_property, lru_cache
from importlib import import_module
from itertools import chain
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import resize
from transformers import BatchFeature, Qwen2VLImageProcessor
from transformers.dynamic_module_utils import (
    get_class_from_dynamic_module,
    resolve_trust_remote_code,
)

from vllm.config import ModelConfig
from vllm.config.multimodal import VideoDummyOptions
from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.model_executor.models.interfaces import (
    HasInnerState,
    IsHybrid,
    SupportsMRoPE,
)
from vllm.model_executor.models.llava_onevision2 import (
    _CODEC_VIDEO_MARKER,
    LlavaOnevision2ForConditionalGeneration,
    LlavaOnevision2MultiModalDataParser,
    LlavaOnevision2ProcessingInfo,
    _create_field_factory,
    _validate_video_source,
)
from vllm.model_executor.models.qwen3_5 import Qwen3_5ForCausalLM
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalFieldConfig,
    MultiModalKwargsItems,
    VideoItem,
)
from vllm.multimodal.media import MediaWithBytes
from vllm.multimodal.parse import ImageEmbeddingItems, ImageSize, MultiModalDataItems
from vllm.multimodal.processing import (
    BaseDummyInputsBuilder,
    BaseMultiModalProcessor,
    PromptReplacement,
    PromptUpdate,
    PromptUpdateDetails,
    cached_encode,
)
from vllm.multimodal.processing.context import (
    estimate_video_pixel_element_size,
    validate_video_preprocessing_budget,
)
from vllm.multimodal.processing.processor import (
    MultiModalPromptUpdates,
    PlaceholderFeaturesInfo,
    iter_token_matches,
)
from vllm.multimodal.video import (
    VIDEO_LOADER_REGISTRY,
    DecodedFrames,
    VideoBackend,
    VideoSourceMetadata,
    VideoTargetMetadata,
)
from vllm.tokenizers import TokenizerLike
from vllm.transformers_utils.repo_utils import (
    get_hf_file_to_dict,
    get_non_weight_snapshot_path,
)

logger = init_logger(__name__)

_IMAGE = "<|vision_start|><|image_pad|><|vision_end|>"
_VIDEO = "<|vision_start|><|video_pad|><|vision_end|>"
_CODEC_VERSION = "ov25_codec_version"
_MAX_FRAMES_PER_VIDEO = 384
_MAX_ASPECT_RATIO = 200


def _codec_file_version(path: str) -> str:
    info = Path(path).stat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"OV2.5 codec input must be a regular file: {path}")
    identity = (
        path,
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )
    return hashlib.blake2b(repr(identity).encode(), digest_size=24).hexdigest()


class LlavaOnevision2_5MultiModalDataParser(LlavaOnevision2MultiModalDataParser):
    def __init__(
        self, model_config: ModelConfig, *, allow_missing_mm_embeddings: bool
    ) -> None:
        super().__init__(
            model_config.hf_config.vision_config.spatial_merge_size,
            video_needs_metadata=True,
            allow_missing_mm_embeddings=allow_missing_mm_embeddings,
        )
        self.model_config = model_config

    def _parse_image_data(self, data):
        # Disaggregated consumers may receive only the metadata of an image.
        if (
            self.allow_missing_mm_embeddings
            and isinstance(data, dict)
            and data.keys() == {"image_grid_thw"}
        ):
            grid, merge = data["image_grid_thw"], self._spatial_merge_size
            max_patches = self.model_config.max_model_len * merge**2
            if (
                not isinstance(grid, torch.Tensor)
                or grid.dtype not in (torch.int32, torch.int64)
                or grid.ndim != 2
                or grid.shape[1] != 3
                or not torch.all(grid > 0)
                or torch.any(grid[:, 1:] % merge)
                # Exact sizes, since a tensor product can overflow to a valid one.
                or any(math.prod(row) > max_patches for row in grid.tolist())
            ):
                raise VLLMValidationError(
                    "image_grid_thw must contain positive integer [t, h, w] rows that "
                    f"fit the model length, with h and w divisible by {merge}.",
                    parameter="image_grid_thw",
                )
            return super()._parse_image_data(data)
        if not isinstance(data, dict):
            items = super()._parse_image_data(data)
            if not isinstance(items, ImageEmbeddingItems):
                return items
        raise VLLMValidationError(
            "OV2.5 does not support precomputed image embeddings.",
            parameter="image_embeds",
        )

    def _get_video_with_metadata(
        self, video: VideoItem
    ) -> tuple[DecodedFrames | MediaWithBytes[DecodedFrames], dict[str, Any] | None]:
        frames, metadata = super()._get_video_with_metadata(video)
        if metadata is None or _CODEC_VIDEO_MARKER not in metadata:
            return frames, metadata

        path = _validate_video_source(metadata[_CODEC_VIDEO_MARKER], self.model_config)
        return frames, {
            _CODEC_VIDEO_MARKER: path,
            _CODEC_VERSION: _codec_file_version(path),
        }


@VIDEO_LOADER_REGISTRY.register(
    "llava_onevision2_5", video_processor="LlavaOnevision2_5VideoProcessor"
)
class LlavaOnevision2_5VideoBackend(VideoBackend):
    _sampling_suffix = "_llava_onevision2_5"

    @classmethod
    def compute_frames_index_to_sample(
        cls, source: VideoSourceMetadata, target: VideoTargetMetadata, **kwargs
    ) -> list[int]:
        count = source.total_frames_num
        if count <= 0:
            raise ValueError("OV2.5 requires at least one video frame")
        duration = (
            count / source.original_fps if source.original_fps > 0 else source.duration
        )
        if target.num_frames > 0:
            limit = target.num_frames
        elif target.fps > 0:
            limit = _MAX_FRAMES_PER_VIDEO
        elif duration < 10:
            limit = 8
        elif duration < 30:
            limit = 16
        else:
            limit = _MAX_FRAMES_PER_VIDEO
        if target.fps > 0:
            limit = min(limit, max(1, int(duration * target.fps)))
        return torch.linspace(0, count - 1, min(count, limit)).round().long().tolist()


@lru_cache
def _load_processor(
    model: str,
    revision: str | None,
    code_revision: str | None,
    trust_remote_code: bool,
    tokenizer: TokenizerLike | None,
    processor_ref: str,
    video_processor_ref: str,
    min_pixels: int | None,
    max_pixels: int | None,
):
    # Like _load_ov2_processor, avoid dropping trust_remote_code during loading.
    # OV2.5 reuses the engine tokenizer and resolves auto_map at code_revision.
    resolve_trust_remote_code(
        trust_remote_code, model, has_local_code=False, has_remote_code=True
    )
    path = get_non_weight_snapshot_path(model, revision=revision)
    code_path = model if code_revision is not None else path

    def load(ref):
        return get_class_from_dynamic_module(
            ref, code_path, revision=revision, code_revision=code_revision
        )

    processor_cls = load(processor_ref)
    video_processor_cls = load(video_processor_ref)
    video_resize = import_module(video_processor_cls.__module__).smart_resize
    image_processor = Qwen2VLImageProcessor.from_pretrained(
        path, revision=revision, min_pixels=min_pixels, max_pixels=max_pixels
    )
    preprocessor_config = get_hf_file_to_dict(
        "preprocessor_config.json", path, revision
    )
    processor = processor_cls(
        image_processor=image_processor,
        tokenizer=tokenizer,
        codec_config=(preprocessor_config or {}).get("codec"),
        video_processor=video_processor_cls(
            image_processor=image_processor,
            min_pixels=getattr(image_processor, "min_pixels", 256 * 28 * 28),
            max_pixels=getattr(image_processor, "max_pixels", 1605632),
            patch_size=image_processor.patch_size,
            spatial_merge_size=image_processor.merge_size,
        ),
    )
    return processor, video_resize


def _get_video_frame_size(
    height: int, width: int, video_processor, video_resize, kwargs: Mapping[str, Any]
) -> tuple[int, int]:
    if not video_processor.resize_frames:
        return height, width
    return video_resize(
        height,
        width,
        min_pixels=kwargs.get("min_pixels", video_processor.min_pixels),
        max_pixels=kwargs.get("max_pixels", video_processor.max_pixels),
        align_patch_size=2 * video_processor.patch_size,
    )


class LlavaOnevision2_5ProcessingInfo(LlavaOnevision2ProcessingInfo):
    def get_data_parser(self) -> LlavaOnevision2_5MultiModalDataParser:
        return LlavaOnevision2_5MultiModalDataParser(
            self.ctx.model_config,
            allow_missing_mm_embeddings=self.allow_missing_mm_embeddings,
        )

    def get_hf_processor(self, **kwargs: object):
        processor, _ = self._get_processor_and_video_resize(**kwargs)
        return processor

    def _get_processor_and_video_resize(self, **kwargs: object):
        config = self.ctx.model_config
        merged = self.ctx.get_merged_mm_kwargs(kwargs)
        auto_map = self.get_hf_config().auto_map
        return _load_processor(
            config.model,
            config.revision,
            config.code_revision,
            config.trust_remote_code,
            self.ctx.tokenizer,
            auto_map["AutoProcessor"],
            auto_map["AutoVideoProcessor"],
            merged.get("min_pixels"),
            merged.get("max_pixels"),
        )

    def get_video_frame_limits(self) -> dict[str, int]:
        # Let the registered sampler choose a frame count by duration.
        return {"num_frames": -1}

    def get_max_video_tokens(self, seq_len, mm_counts):
        # Smaller frames can use the space left over by whole profile frames.
        _, tokens_per_frame = self.video_profile
        return min(seq_len, _MAX_FRAMES_PER_VIDEO * tokens_per_frame)

    def get_image_size_with_most_features(self):
        image = self.get_image_processor()
        max_pixels = getattr(image, "max_pixels", image.size["longest_edge"])
        unit = image.patch_size * image.merge_size
        # Factorize the budget: a square can underprofile rectangular grids.
        for tokens in range(max_pixels // (unit * unit), 0, -1):
            height = math.isqrt(tokens)
            while tokens % height:
                height -= 1
            width = tokens // height
            if width <= _MAX_ASPECT_RATIO * height:
                return ImageSize(width=unit * width, height=unit * height)
        raise ValueError("Pixel budget must fit at least one merged patch")

    @cached_property
    def max_video_pixels(self) -> int:
        kwargs = self.ctx.get_merged_mm_kwargs({})
        return kwargs.get(
            "max_pixels", self.get_hf_processor().video_processor.max_pixels
        )

    @cached_property
    def video_profile(self) -> tuple[ImageSize, int]:
        processor, video_resize = self._get_processor_and_video_resize()
        video_processor = processor.video_processor
        kwargs = self.ctx.get_merged_mm_kwargs({})
        image_size = self.get_image_size_with_most_features()
        if not video_processor.resize_frames:
            return image_size, self.get_max_image_tokens()

        factor = 2 * video_processor.patch_size
        min_pixels = kwargs.get("min_pixels", video_processor.min_pixels)
        max_pixels = self.max_video_pixels

        image = processor.image_processor
        unit = image.patch_size * image.merge_size
        image_min = getattr(image, "min_pixels", image.size["shortest_edge"])
        image_max = getattr(image, "max_pixels", image.size["longest_edge"])

        def candidate_widths(height: int):
            start = max(height, math.ceil(min_pixels / (height * factor)) * factor)
            limit = min(max_pixels // height, _MAX_ASPECT_RATIO * height)
            widths = range(start, limit + 1, factor)

            def rounded_area(width: int) -> int:
                return round(height / unit) * round(width / unit) * unit**2

            # Within the image limits, tokens grow with width. Only the widest
            # such frame and frames that trigger another resize can win.
            lo = bisect_left(widths, image_min, key=rounded_area)
            hi = bisect_right(widths, image_max, key=rounded_area)
            return chain(widths[:lo], widths[max(lo, hi - 1) :])

        def frame_tokens(size: ImageSize) -> tuple[int, int]:
            height, width = _get_video_frame_size(
                size.height, size.width, video_processor, video_resize, kwargs
            )
            tokens = self.get_num_image_tokens(
                image_width=width, image_height=height, image_processor=image
            )
            return tokens, size.height

        candidates = (
            ImageSize(width=width, height=height)
            for height in range(factor, math.isqrt(max_pixels) + 1, factor)
            for width in candidate_widths(height)
        )
        size = max(chain((image_size,), candidates), key=frame_tokens)
        return size, frame_tokens(size)[0]

    def get_dummy_video_profile(
        self, overrides: VideoDummyOptions | None
    ) -> tuple[ImageSize, int]:
        if not overrides or not (side := overrides.width or overrides.height):
            return self.video_profile

        other = min(self.max_video_pixels // side, _MAX_ASPECT_RATIO * side)
        width = overrides.width or other
        height = overrides.height or other

        def valid_ratio(w: int, h: int) -> bool:
            return max(w, h) <= _MAX_ASPECT_RATIO * min(w, h)

        if width * height <= self.max_video_pixels and valid_ratio(width, height):
            processor, video_resize = self._get_processor_and_video_resize()
            h, w = _get_video_frame_size(
                height,
                width,
                processor.video_processor,
                video_resize,
                self.ctx.get_merged_mm_kwargs({}),
            )
            # Video alignment can push a narrow frame past the image resize limit.
            if valid_ratio(w, h):
                tokens = self.get_num_image_tokens(
                    image_width=w,
                    image_height=h,
                    image_processor=processor.image_processor,
                )
                return ImageSize(width=width, height=height), tokens

        profile, tokens = self.video_profile
        logger.warning_once(
            "Video dimensions %dx%d exceed the profiling limits. Using %dx%d instead.",
            width,
            height,
            *profile,
        )
        return profile, tokens


class LlavaOnevision2_5DummyInputsBuilder(
    BaseDummyInputsBuilder[LlavaOnevision2_5ProcessingInfo]
):
    def get_dummy_text(self, mm_counts: Mapping[str, int]) -> str:
        return _IMAGE * mm_counts.get("image", 0) + _VIDEO * mm_counts.get("video", 0)

    def get_dummy_mm_data(self, seq_len, mm_counts, mm_options=None):
        data = {}
        mm_options = mm_options or {}
        if count := mm_counts.get("image", 0):
            width, height = self.info.get_image_size_with_most_features()
            data["image"] = self._get_dummy_images(
                width=width,
                height=height,
                num_images=count,
                overrides=mm_options.get("image"),
            )
        if count := mm_counts.get("video", 0):
            data["video"] = self._get_dummy_video_items(
                num_videos=count,
                seq_len=seq_len,
                overrides=mm_options.get("video"),
            )
        return data

    def _get_dummy_video_items(
        self, *, num_videos: int, seq_len: int, overrides: VideoDummyOptions | None
    ):
        (width, height), tokens_per_frame = self.info.get_dummy_video_profile(overrides)
        frames = seq_len // (tokens_per_frame * num_videos)
        num_frames = max(1, min(frames, _MAX_FRAMES_PER_VIDEO))
        if overrides and overrides.num_frames:
            num_frames = min(num_frames, overrides.num_frames)
        videos = self._get_dummy_videos(
            width=width, height=height, num_frames=1, num_videos=num_videos
        )
        return [
            (
                torch.from_numpy(video).expand(num_frames, -1, -1, -1).numpy(),
                {
                    "fps": 1.0,
                    "frames_indices": list(range(num_frames)),
                    "total_num_frames": num_frames,
                    "do_sample_frames": False,
                },
            )
            for video in videos
        ]


class LlavaOnevision2_5MultiModalProcessor(
    BaseMultiModalProcessor[LlavaOnevision2_5ProcessingInfo]
):
    def _get_hf_mm_text(self, mm_counts: Mapping[str, int]) -> str:
        return self.dummy_inputs.get_dummy_text(mm_counts)

    def _apply_hf_processor_main(
        self, mm_items: MultiModalDataItems, hf_kwargs: Mapping[str, object]
    ) -> BatchFeature:
        hf_data, hf_kwargs, passthrough = self._get_hf_mm_inputs(mm_items, hf_kwargs)
        images = cast(Sequence[object] | None, hf_data.get("images"))
        videos = cast(
            Sequence[tuple[np.ndarray | torch.Tensor, Mapping[str, Any]]] | None,
            hf_data.get("videos"),
        )
        if not images and not videos:
            return self._finalize_hf_mm_data(hf_data, hf_kwargs, passthrough)
        processor, video_resize = self.info._get_processor_and_video_resize(**hf_kwargs)
        data = {}

        def process(text, **inputs):
            return self.info.ctx.call_hf_processor(
                processor, dict(text=text, **inputs), hf_kwargs
            )

        if images:
            output = process(_IMAGE * len(images), images=images)
            for key in ("pixel_values", "image_grid_thw", "patch_positions"):
                data[key] = output[key]

        if videos:
            video_kwargs = self.info.ctx.get_merged_mm_kwargs(hf_kwargs)
            video_processor = processor.video_processor
            image_processor = processor.image_processor
            pixels, grids, positions, counts = [], [], [], []
            timestamps, codec_prompts = [], []
            video_tensor_bytes = 0
            for frames, metadata in videos:
                if (path := metadata.get(_CODEC_VIDEO_MARKER)) is not None:
                    version = metadata[_CODEC_VERSION]
                    codec_config = dict(video_kwargs.get("codec_config") or {})
                    cache_root = (
                        codec_config.get("cache_root")
                        or processor._codec_config_defaults.get("cache_root")
                        or os.environ.get("CVP_CODEC_CACHE_ROOT")
                        or Path.home() / ".cache" / "codec_video_prep" / "canvases"
                    )
                    # Keep checkpoint-side canvases scoped to the same file version.
                    codec_config["cache_root"] = str(Path(cache_root) / version)
                    output = self.info.ctx.call_hf_processor(
                        processor,
                        dict(text=_VIDEO, videos=path),
                        {
                            **hf_kwargs,
                            "video_backend": "codec",
                            "codec_config": codec_config,
                        },
                    )
                    if _codec_file_version(path) != version:
                        raise ValueError(
                            f"Codec video changed during preprocessing: {path}"
                        )
                    timestamps.append(torch.empty(0, dtype=torch.float64))
                    codec_prompts.append(output["input_ids"][0])
                else:
                    if video_kwargs.get("video_backend") == "codec":
                        raise ValueError(
                            "Pass codec videos using prepare_codec_video_input."
                        )
                    codec_prompts.append(torch.empty(0, dtype=torch.long))
                    frames = torch.as_tensor(frames).permute(0, 3, 1, 2)
                    height, width = frames.shape[-2:]
                    size = _get_video_frame_size(
                        height, width, video_processor, video_resize, video_kwargs
                    )
                    processed_size, _ = self.info._get_vision_info(
                        image_height=size[0],
                        image_width=size[1],
                        do_resize=image_processor.do_resize,
                        image_processor=image_processor,
                    )
                    element_size = estimate_video_pixel_element_size(
                        frames, image_processor, {}
                    )
                    estimated_bytes = (
                        len(frames)
                        * frames.shape[1]
                        * max(
                            size[0] * size[1] * frames.element_size(),
                            processed_size.height * processed_size.width * element_size,
                        )
                    )
                    validate_video_preprocessing_budget(
                        video_tensor_bytes + estimated_bytes
                    )
                    if size != (height, width):
                        frames = resize(frames, list(size), InterpolationMode.BICUBIC)
                    indices = metadata.get("frames_indices", range(len(frames)))
                    fps = float(metadata.get("fps") or 1.0)
                    output = process(_IMAGE * len(frames), images=list(frames.unbind()))
                    patch_positions = output["patch_positions"]
                    patch_positions[:, 0] = torch.as_tensor(
                        indices, device=patch_positions.device
                    ).repeat_interleave(output["image_grid_thw"].prod(-1))
                    timestamps.append(
                        torch.tensor([i / fps for i in indices], dtype=torch.float64)
                    )
                grid = output["image_grid_thw"]
                video_pixels = output["pixel_values"]
                video_tensor_bytes += video_pixels.untyped_storage().nbytes()
                validate_video_preprocessing_budget(video_tensor_bytes)
                pixels.append(video_pixels)
                grids.append(grid)
                positions.append(output["patch_positions"])
                counts.append(len(grid))
            data.update(
                pixel_values_videos=torch.cat(pixels),
                video_grid_thw=torch.cat(grids),
                patch_positions_videos=torch.cat(positions),
                video_num_frames=torch.tensor(counts),
                frame_timestamps=timestamps,
                codec_prompt_ids=codec_prompts,
            )
        return self._finalize_hf_mm_data(
            hf_data, hf_kwargs, passthrough, BatchFeature(data)
        )

    def _get_mm_fields_config(
        self, hf_inputs: BatchFeature, hf_processor_mm_kwargs: Mapping[str, object]
    ) -> Mapping[str, MultiModalFieldConfig]:
        merge_size = self.info.get_hf_config().vision_config.spatial_merge_size
        fields = dict(_create_field_factory(merge_size)(hf_inputs))
        # M-RoPE still needs patch positions when the prefix cache covers the media.
        for key in ("patch_positions", "patch_positions_videos"):
            config = fields[key]
            fields[key] = replace(config, field=replace(config.field, keep_on_cpu=True))
        fields["codec_prompt_ids"] = MultiModalFieldConfig.batched(
            "video", keep_on_cpu=True
        )
        return fields

    def _get_prompt_updates(
        self,
        mm_items: MultiModalDataItems,
        hf_processor_mm_kwargs: Mapping[str, Any],
        out_mm_kwargs: MultiModalKwargsItems,
    ) -> Sequence[PromptUpdate]:
        tokenizer = self.info.get_tokenizer()
        vocab = tokenizer.get_vocab()
        image_pad_id = vocab["<|image_pad|>"]
        video_pad_id = vocab["<|video_pad|>"]
        vision_start_id = vocab["<|vision_start|>"]
        vision_end_id = vocab["<|vision_end|>"]
        merge_area = (
            self.info.get_image_processor(**hf_processor_mm_kwargs).merge_size ** 2
        )

        def get_image_replacement(item_idx: int) -> list[int]:
            grid = cast(
                torch.Tensor, out_mm_kwargs["image"][item_idx]["image_grid_thw"].data
            )
            return [image_pad_id] * (int(grid.prod(-1).sum()) // merge_area)

        def get_video_replacement(item_idx: int) -> PromptUpdateDetails:
            item = out_mm_kwargs["video"][item_idx]
            codec_prompt = cast(torch.Tensor, item["codec_prompt_ids"].data)
            if codec_prompt.numel():
                tokens = codec_prompt.tolist()
            else:
                timestamps = cast(torch.Tensor, item["frame_timestamps"].data)
                grid = cast(torch.Tensor, item["video_grid_thw"].data)
                patch_counts = grid.prod(-1).tolist()
                tokens = []
                for seconds, patch_count in zip(
                    timestamps.tolist(), patch_counts, strict=True
                ):
                    tag = f"<{seconds:.1f} seconds>"
                    tokens.extend(
                        cached_encode(tokenizer, tag, add_special_tokens=False)
                    )
                    tokens.append(vision_start_id)
                    tokens.extend([image_pad_id] * (patch_count // merge_area))
                    tokens.append(vision_end_id)
            return PromptUpdateDetails.select_token_id(tokens, image_pad_id)

        return [
            PromptReplacement("image", [image_pad_id], get_image_replacement),
            PromptReplacement(
                "video",
                [vision_start_id, video_pad_id, vision_end_id],
                get_video_replacement,
            ),
        ]

    def _apply_prompt_updates(
        self, token_ids: list[int], mm_prompt_updates: MultiModalPromptUpdates
    ) -> tuple[list[int], Mapping[str, list[PlaceholderFeaturesInfo]]]:
        video_updates = mm_prompt_updates.get("video", ())
        if video_updates:
            tokenizer = self.info.get_tokenizer()
            newline = tokenizer.encode("\n", add_special_tokens=False)
            special_ids = set(tokenizer.all_special_ids)
            target = cast(list[int], video_updates[0][0].target)
            updates = list(video_updates)
            for idx, match in enumerate(iter_token_matches(token_ids, target)):
                if idx >= len(updates):
                    break
                update = updates[idx][0]
                full = update.content.full
                # Codec rewrites consume an existing newline after the wrapper.
                if (
                    full[-len(newline) :] == newline
                    and match.end_idx < len(token_ids)
                    and tokenizer.decode(
                        token_ids[match.end_idx : match.end_idx + 1]
                    ).startswith("\n")
                ):
                    full = full[: -len(newline)]

                # The checkpoint inserts the timestamp before tokenizing the text.
                start = match.start_idx
                while start and token_ids[start - 1] not in special_ids:
                    start -= 1
                prefix = token_ids[start : match.start_idx]
                if prefix:
                    boundary = full.index(target[0])
                    leading = cached_encode(
                        tokenizer,
                        tokenizer.decode(prefix + full[:boundary]),
                        add_special_tokens=False,
                    )
                    shared = next(
                        (i for i, (a, b) in enumerate(zip(prefix, leading)) if a != b),
                        min(len(prefix), len(leading)),
                    )
                    full = leading[shared:] + full[boundary:]
                    start += shared

                updates[idx] = [
                    replace(
                        update,
                        target=token_ids[start : match.end_idx],
                        content=replace(update.content, full=full),
                    )
                ]
            mm_prompt_updates = {**mm_prompt_updates, "video": updates}
        return super()._apply_prompt_updates(token_ids, mm_prompt_updates)


def get_mrope_positions(
    input_tokens: list[int], features: list[MultiModalFeatureSpec], merge: int
) -> tuple[torch.Tensor, int]:
    """Preserve OV2.5's training cursor and sparse visual coordinates."""
    if not features:
        return torch.arange(len(input_tokens)).expand(3, -1), 0

    visual = {}
    for feature in features:
        assert feature.data is not None
        key = (
            "patch_positions_videos"
            if feature.modality == "video"
            else "patch_positions"
        )
        if key in feature.data:
            patches = cast(torch.Tensor, feature.data[key].data)
            blocks = patches.long().reshape(-1, merge * merge, 3).clone()
            blocks[:, :, 1:] //= merge
            if not torch.all(blocks == blocks[:, :1]):
                raise ValueError("A merge block must belong to one source spatial cell")
            cells = blocks[:, 0]
        else:
            # A metadata-only image has just its grid, which it covers completely.
            grid = cast(torch.Tensor, feature.data["image_grid_thw"].data)
            t, h, w = grid.tolist()
            cells = torch.cartesian_prod(
                torch.arange(t), torch.arange(h // merge), torch.arange(w // merge)
            )
        location = feature.mm_position
        indices = (
            torch.arange(location.length)
            if location.is_embed is None
            else location.is_embed.nonzero().flatten()
        ) + location.offset
        visual.update(zip(indices.tolist(), cells.tolist(), strict=True))
    positions = []
    cursor, base, first_time, maximum = 0, None, None, 0
    ranks: dict[int, int] = {}
    for index in range(len(input_tokens)):
        if index not in visual:
            positions.append((cursor, cursor, cursor))
            cursor += 1
            continue
        time, height, width = visual[index]
        if base is None or (height == width == 0 and time <= first_time):
            if base is not None:
                cursor = max(cursor, base + maximum + 1)
            base, first_time, maximum, ranks = cursor, time, 0, {}
        rank = ranks.setdefault(time, len(ranks))
        positions.append((base + rank, base + height, base + width))
        maximum = max(maximum, rank, height, width)
    return (
        torch.tensor(positions, dtype=torch.long).reshape(-1, 3).T.contiguous(),
        cursor - len(input_tokens),
    )


@MULTIMODAL_REGISTRY.register_processor(
    LlavaOnevision2_5MultiModalProcessor,
    info=LlavaOnevision2_5ProcessingInfo,
    dummy_inputs=LlavaOnevision2_5DummyInputsBuilder,
)
class LlavaOnevision2_5ForConditionalGeneration(
    LlavaOnevision2ForConditionalGeneration, HasInnerState, IsHybrid, SupportsMRoPE
):
    # The checkpoint processor already normalizes frames and codec canvases.
    supports_mm_device_do_normalize = False
    language_model_architectures = ["Qwen3_5ForCausalLM"]
    packed_modules_mapping = Qwen3_5ForCausalLM.packed_modules_mapping

    @classmethod
    def get_mamba_state_dtype_from_config(cls, vllm_config):
        return Qwen3_5ForCausalLM.get_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_shape_from_config(cls, vllm_config):
        return Qwen3_5ForCausalLM.get_mamba_state_shape_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_func(cls):
        return Qwen3_5ForCausalLM.get_mamba_state_copy_func()

    def get_mrope_input_positions(self, input_tokens, mm_features):
        return get_mrope_positions(
            input_tokens, mm_features, self.config.vision_config.spatial_merge_size
        )


__all__ = ["LlavaOnevision2_5ForConditionalGeneration"]
