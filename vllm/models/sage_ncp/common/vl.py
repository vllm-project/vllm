# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Vision-language wrapper and multimodal processor for Sage-NCP.

Purpose and Design
------------------
Attaches the Qwen3.5 Vision Transformer (`Qwen3_VisionTransformer` with
DeepStack disabled) to `SageNCPForCausalLM` using input-layer token
embedding replacement and 1D positional embeddings (no M-RoPE). Visual features
produced by `embed_multimodal` replace `image_token_id` and
`video_token_id` embeddings inside `embed_input_ids` before entering the
three-tower dual-clock language backbone, so KV caching, prefix caching,
chunked prefill, and FULL decode CUDA graphs operate identically to text-only
execution.

`SageNCPVLMultiModalProcessor` supports both standard `Qwen3VLProcessor`
image/video preprocessing and optional NCP-VL Route 1 right-bottom-pad
preprocessing declared via `ncp_vl_image_prep` / `ncp_vl_video_prep` in the
checkpoint's preprocessor JSON files.

Public Classes
--------------
- `SageNCPVLProcessingInfo(Qwen3VLProcessingInfo)`:
  Binds `SageNCPVLConfig`, resolves optional Route 1 image/video configs,
  and computes vision token budgets matching the active preprocessing geometry.
- `SageNCPVLDummyInputsBuilder(Qwen3VLDummyInputsBuilder)`:
  Generates dummy image/video inputs for memory profiling and warmup.
- `SageNCPVLMultiModalProcessor(Qwen3VLMultiModalProcessor)`:
  Dispatches standard Qwen3-VL or Route 1 right-bottom-pad preprocessing and
  expands image/video placeholders in `input_ids`.
- `SageNCPVLForConditionalGeneration(nn.Module, SupportsMultiModal, IsHybrid)`:
  Top-level multimodal model registered under architecture
  `SageNCPVLForConditionalGeneration` (`model_type="sage_ncp_vl"`).

Usage
-----
::

    from vllm import LLM

    llm = LLM(model=vl_checkpoint_dir, dtype="bfloat16")
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Any, Literal

import numpy as np
import torch
from torch import nn
from transformers import BatchFeature
from transformers.models.qwen2_vl import Qwen2VLImageProcessor
from transformers.models.qwen3_vl import Qwen3VLVideoProcessor
from transformers.video_utils import VideoMetadata

from vllm.config import VllmConfig
from vllm.config.multimodal import MultiModalDummyOptions
from vllm.inputs import MultiModalDataDict
from vllm.model_executor.layers.fusion.mm_input_norm import build_mm_input_norm
from vllm.model_executor.models.interfaces import (
    IsHybrid,
    MultiModalEmbeddings,
    SupportsMultiModal,
    _require_is_multimodal,
)
from vllm.model_executor.models.qwen2_5_vl import (
    Qwen2_5_VLImageEmbeddingInputs,
    Qwen2_5_VLImageInputs,
    Qwen2_5_VLImagePixelInputs,
    Qwen2_5_VLVideoEmbeddingInputs,
    Qwen2_5_VLVideoInputs,
    Qwen2_5_VLVideoPixelInputs,
)
from vllm.model_executor.models.qwen3_vl import (
    Qwen3_VisionTransformer,
    Qwen3VLDummyInputsBuilder,
    Qwen3VLMultiModalProcessor,
    Qwen3VLProcessingInfo,
)
from vllm.model_executor.models.utils import (
    _merge_multimodal_embeddings,
    maybe_prefix,
)
from vllm.model_executor.models.vision import run_dp_sharded_mrope_vision_model
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.multimodal.parse import ImageSize, MultiModalDataItems
from vllm.sequence import IntermediateTensors
from vllm.utils.collection_utils import is_list_of
from vllm.utils.math_utils import cdiv, round_up

from .config import SageNCPVLConfig
from .image_prep import (
    Route1ImagePrepConfig,
    Route1VideoPrepConfig,
    compute_route1_geometry,
    get_route1_image_config,
    get_route1_video_config,
    preprocess_route1_images,
    preprocess_route1_videos,
    resolve_route1_max_pixels,
)
from .model import SageNCPForCausalLM


def _replace_single_token_placeholders(
    prompt_ids: list[int],
    token_id: int,
    replacements: Sequence[Sequence[int]],
) -> list[int]:
    result: list[int] = []
    repl_idx = 0
    for tok in prompt_ids:
        if tok == token_id:
            if repl_idx >= len(replacements):
                raise ValueError(
                    f"Found more placeholders for token {token_id} than "
                    f"media items ({len(replacements)})"
                )
            result.extend(replacements[repl_idx])
            repl_idx += 1
        else:
            result.append(tok)
    if repl_idx != len(replacements):
        raise ValueError(
            f"Found {repl_idx} placeholders for token {token_id}, "
            f"expected {len(replacements)}"
        )
    return result


def _replace_video_token_placeholders(
    prompt_ids: list[int],
    target: Sequence[int],
    replacements: Sequence[Sequence[int]],
) -> list[int]:
    target_list = list(target)
    target_len = len(target_list)
    if target_len == 0:
        raise ValueError("Video placeholder target sequence must be non-empty")
    result: list[int] = []
    repl_idx = 0
    i = 0
    n = len(prompt_ids)
    while i < n:
        if prompt_ids[i : i + target_len] == target_list:
            if repl_idx >= len(replacements):
                raise ValueError(
                    f"Found more placeholders for video target {target_list} "
                    f"than video items ({len(replacements)})"
                )
            result.extend(replacements[repl_idx])
            repl_idx += 1
            i += target_len
        else:
            result.append(prompt_ids[i])
            i += 1
    if repl_idx != len(replacements):
        raise ValueError(
            f"Found {repl_idx} placeholders for video target {target_list}, "
            f"expected {len(replacements)}"
        )
    return result


def _extract_route1_image_max_pixels(
    images_kwargs: Mapping[str, object],
) -> int | None:
    if "max_pixels" in images_kwargs and images_kwargs["max_pixels"] is not None:
        return int(images_kwargs["max_pixels"])  # type: ignore[arg-type]  # ty: ignore[invalid-argument-type]
    size = images_kwargs.get("size")
    if isinstance(size, Mapping) and size.get("longest_edge") is not None:
        return int(size["longest_edge"])  # type: ignore[arg-type]
    return None


class SageNCPVLProcessingInfo(Qwen3VLProcessingInfo):
    def get_hf_config(self) -> SageNCPVLConfig:
        return self.ctx.get_hf_config(SageNCPVLConfig)

    def get_route1_image_config(self) -> Route1ImagePrepConfig | None:
        if not hasattr(self, "_route1_image_cfg_cache"):
            self._route1_image_cfg_cache = get_route1_image_config(
                self.get_image_processor(), self.ctx.model_config.model
            )
        return self._route1_image_cfg_cache

    def get_route1_video_config(self) -> Route1VideoPrepConfig | None:
        if not hasattr(self, "_route1_video_cfg_cache"):
            self._route1_video_cfg_cache = get_route1_video_config(
                self.get_video_processor(), self.ctx.model_config.model
            )
        return self._route1_video_cfg_cache

    def get_supported_mm_processor_kwargs(self) -> dict[str, set[str]]:
        supported = super().get_supported_mm_processor_kwargs()
        supported["videos_kwargs"].update({"total_max_pixels", "per_frame_max_pixels"})
        return supported

    def get_image_size_with_most_features(
        self, max_pixels: int | None = None
    ) -> ImageSize:
        if max_pixels is None:
            route1_img = self.get_route1_image_config()
            if route1_img is not None:
                max_pixels = route1_img.max_pixels
        return super().get_image_size_with_most_features(max_pixels=max_pixels)

    def _get_vision_info(
        self,
        *,
        image_width: int,
        image_height: int,
        num_frames: int = 2,
        do_resize: bool = True,
        image_processor: Qwen2VLImageProcessor | Qwen3VLVideoProcessor,
        mm_kwargs: Mapping[str, object],
        modality: Literal["image", "video"] | None = None,
    ) -> tuple[ImageSize, int]:
        is_video = isinstance(image_processor, Qwen3VLVideoProcessor)
        if modality is None:
            modality = "video" if is_video else "image"

        route1_img = self.get_route1_image_config() if modality == "image" else None
        route1_vid = self.get_route1_video_config() if modality == "video" else None
        if not do_resize or (route1_img is None and route1_vid is None):
            return super()._get_vision_info(
                image_width=image_width,
                image_height=image_height,
                num_frames=num_frames,
                do_resize=do_resize,
                image_processor=image_processor,
                mm_kwargs=mm_kwargs,
                modality=modality,
            )

        vision = self.get_hf_config().vision_config
        patch_size = vision.patch_size
        merge_size = vision.spatial_merge_size
        temporal_patch_size = vision.temporal_patch_size
        merged = self._merge_and_resolve_mm_processor_kwargs(mm_kwargs)

        if route1_img is not None:
            override = _extract_route1_image_max_pixels(merged.get("images_kwargs", {}))
            max_pixels = resolve_route1_max_pixels(
                image_processor, route1_img, override
            )
            _, _, pw, ph, _ = compute_route1_geometry(
                image_width,
                image_height,
                max_pixels,
                factor=route1_img.pad_to_factor,
                patch_size=patch_size,
                max_aspect_ratio=route1_img.max_aspect_ratio,
            )
            padded_frames = temporal_patch_size
        else:
            assert route1_vid is not None
            vid_kwargs = merged.get("videos_kwargs", {})
            cfg = replace(
                route1_vid,
                total_max_pixels=int(
                    vid_kwargs.get("total_max_pixels", route1_vid.total_max_pixels)
                ),
                per_frame_max_pixels=int(
                    vid_kwargs.get(
                        "per_frame_max_pixels", route1_vid.per_frame_max_pixels
                    )
                ),
            )
            _, _, pw, ph, _ = compute_route1_geometry(
                image_width,
                image_height,
                cfg.frame_budget(num_frames),
                factor=cfg.pad_to_factor,
                patch_size=patch_size,
            )
            padded_frames = round_up(num_frames, temporal_patch_size)

        grid_t = max(padded_frames // temporal_patch_size, 1)
        grid_h = ph // patch_size
        grid_w = pw // patch_size
        num_tokens = (grid_t * grid_h * grid_w) // (merge_size**2)
        return ImageSize(width=pw, height=ph), num_tokens

    def _route1_dummy_video_spec(self) -> tuple[int, int, int] | None:
        route1_vid = self.get_route1_video_config()
        if route1_vid is None:
            return None
        video_processor = self.get_video_processor()
        temporal_patch_size = int(getattr(video_processor, "temporal_patch_size", 2))
        max_frames = int(getattr(video_processor, "max_frames", 768))
        num_frames = round_up(
            max(
                temporal_patch_size,
                min(
                    max_frames,
                    cdiv(
                        route1_vid.total_max_pixels,
                        route1_vid.per_frame_max_pixels,
                    ),
                ),
            ),
            temporal_patch_size,
        )
        budget = route1_vid.frame_budget(num_frames)
        target_w, target_h = self.get_image_size_with_most_features(max_pixels=budget)
        size, _ = self._get_vision_info(
            image_width=target_w,
            image_height=target_h,
            num_frames=num_frames,
            image_processor=video_processor,
            mm_kwargs={},
        )
        return size.width, size.height, num_frames

    def get_max_video_tokens(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
    ) -> int:
        spec = self._route1_dummy_video_spec()
        if spec is None:
            return super().get_max_video_tokens(seq_len, mm_counts)
        width, height, num_frames = spec
        return self.get_num_video_tokens(
            image_width=width,
            image_height=height,
            num_frames=num_frames,
            image_processor=self.get_video_processor(),
            mm_kwargs={},
        )


class SageNCPVLDummyInputsBuilder(Qwen3VLDummyInputsBuilder):
    info: SageNCPVLProcessingInfo

    def get_dummy_mm_data(
        self,
        seq_len: int,
        mm_counts: Mapping[str, int],
        mm_options: MultiModalDummyOptions,
    ) -> MultiModalDataDict:
        spec = self.info._route1_dummy_video_spec()
        if spec is None or mm_counts.get("video", 0) == 0:
            return super().get_dummy_mm_data(seq_len, mm_counts, mm_options)
        target_image_width, target_image_height = (
            self.info.get_image_size_with_most_features()
        )
        video_width, video_height, video_frames = spec
        video_overrides = mm_options.get("video")
        if video_overrides:
            if video_overrides.num_frames:
                video_frames = max(2, min(video_frames, video_overrides.num_frames))
            if video_overrides.width:
                video_width = min(video_width, video_overrides.width)
            if video_overrides.height:
                video_height = min(video_height, video_overrides.height)
        return {
            "image": self._get_dummy_images(
                width=target_image_width,
                height=target_image_height,
                num_images=mm_counts.get("image", 0),
                overrides=mm_options.get("image"),
            ),
            "video": self._get_dummy_videos(
                width=video_width,
                height=video_height,
                num_frames=video_frames,
                num_videos=mm_counts.get("video", 0),
            ),
        }


class SageNCPVLMultiModalProcessor(Qwen3VLMultiModalProcessor):
    info: SageNCPVLProcessingInfo

    def _apply_hf_processor_main(
        self,
        mm_items: MultiModalDataItems,
        hf_kwargs: Mapping[str, object],
    ) -> BatchFeature:
        route1_img = self.info.get_route1_image_config()
        route1_vid = self.info.get_route1_video_config()
        if route1_img is None and route1_vid is None:
            return super()._apply_hf_processor_main(mm_items, hf_kwargs)

        hf_data, hf_kwargs, passthrough_data = self._get_hf_mm_inputs(
            mm_items, hf_kwargs
        )
        if not hf_data:
            return self._finalize_hf_mm_data(hf_data, hf_kwargs, passthrough_data)

        merged = self.info._merge_and_resolve_mm_processor_kwargs(hf_kwargs)
        if route1_img is None and "images_kwargs" in merged:
            image_scoped = dict(merged["images_kwargs"])
            if image_scoped.keys() & {"size", "min_pixels", "max_pixels"}:
                image_scoped["size"] = self.info._get_vision_size(
                    image_scoped,
                    default_size=self.info.get_image_processor().size,
                )
            merged["images_kwargs"] = image_scoped
        if route1_vid is None and "videos_kwargs" in merged:
            video_scoped = dict(merged["videos_kwargs"])
            if video_scoped.keys() & {"size", "min_pixels", "max_pixels"}:
                video_scoped["size"] = self.info._get_vision_size(
                    video_scoped,
                    default_size=self.info.get_video_processor().size,
                )
            video_scoped.pop("min_pixels", None)
            video_scoped.pop("max_pixels", None)
            merged["videos_kwargs"] = video_scoped
        hf_config = self.info.get_hf_config()
        tokenizer = self.info.get_tokenizer()
        device_do_normalize = bool(self.info.ctx.get_mm_config().mm_device_do_normalize)
        merge_size = hf_config.vision_config.spatial_merge_size
        merge_length = merge_size**2

        image_outputs: dict[str, Any] = {}
        image_repl_lst: list[list[int]] = []
        if route1_img is not None and "images" in hf_data:
            images = hf_data.pop("images")
            override = _extract_route1_image_max_pixels(merged.get("images_kwargs", {}))
            image_outputs = preprocess_route1_images(
                images,  # ty: ignore[invalid-argument-type]
                self.info.get_image_processor(),
                route1_cfg=route1_img,
                max_pixels_override=override,
                device_do_normalize=device_do_normalize,
            )
            for grid in image_outputs["image_grid_thw"]:
                num_tokens = int(grid.prod().item()) // merge_length
                image_repl_lst.append([hf_config.image_token_id] * num_tokens)

        video_outputs: dict[str, Any] = {}
        video_repl_lst: list[list[int]] = []
        if videos := hf_data.pop("videos", []):
            assert isinstance(videos, list)
            self._get_per_video_lists(hf_kwargs, len(videos))
            video_grid_thw_lst: list[torch.Tensor] = []
            pixel_values_videos_lst: list[torch.Tensor] = []
            timestamps_per_video: list[list[float]] = []
            video_processor = self.info.get_video_processor()

            for item_idx, item in enumerate(videos):
                video_array, metadata_dict = item
                vid_kwargs = dict(merged.get("videos_kwargs", {}))
                sampled_fps = vid_kwargs.get("fps")
                if is_list_of(sampled_fps, float):
                    vid_kwargs["fps"] = sampled_fps[item_idx]
                sampled_num_frames = vid_kwargs.get("num_frames")
                if is_list_of(sampled_num_frames, int):
                    vid_kwargs["num_frames"] = sampled_num_frames[item_idx]
                if "do_sample_frames" not in vid_kwargs:
                    vid_kwargs["do_sample_frames"] = metadata_dict.get(
                        "do_sample_frames", False
                    )
                metadata = VideoMetadata(
                    **{
                        k: metadata_dict[k]
                        for k in metadata_dict
                        if k != "do_sample_frames"
                    }
                )
                timestamps = self.info._get_video_second_idx(
                    metadata=metadata,
                    do_sample_frames=bool(vid_kwargs["do_sample_frames"]),
                    sampled_fps=vid_kwargs.get("fps"),
                    sampled_num_frames=vid_kwargs.get("num_frames"),
                )
                timestamps_per_video.append(timestamps)  # ty: ignore[invalid-argument-type]

                if route1_vid is not None:
                    clip_frames = video_array
                    if bool(vid_kwargs["do_sample_frames"]):
                        total_frames = int(metadata_dict["total_num_frames"])
                        if vid_kwargs.get("num_frames") is not None:
                            target_frames = int(vid_kwargs["num_frames"])
                        else:
                            fps = vid_kwargs.get("fps") or video_processor.fps
                            src_fps = metadata_dict.get("fps")
                            if not src_fps or src_fps <= 0:
                                raise ValueError(
                                    f"do_sample_frames requires positive video "
                                    f"metadata fps, got {src_fps!r}"
                                )
                            target_frames = int(total_frames / src_fps * fps)
                        target_frames = min(
                            min(
                                max(target_frames, video_processor.min_frames),
                                video_processor.max_frames,
                            ),
                            total_frames,
                        )
                        sample_indices = (
                            np.linspace(0, total_frames - 1, target_frames)
                            .round()
                            .astype(int)
                            .tolist()
                        )
                        clip_frames = [video_array[i] for i in sample_indices]
                    cfg = replace(
                        route1_vid,
                        total_max_pixels=int(
                            vid_kwargs.get(
                                "total_max_pixels", route1_vid.total_max_pixels
                            )
                        ),
                        per_frame_max_pixels=int(
                            vid_kwargs.get(
                                "per_frame_max_pixels",
                                route1_vid.per_frame_max_pixels,
                            )
                        ),
                    )
                    out = preprocess_route1_videos(
                        [clip_frames],
                        video_processor,
                        cfg,
                        device_do_normalize=device_do_normalize,
                    )
                else:
                    vid_mm_kwargs = dict(merged)
                    scoped = dict(vid_kwargs)
                    scoped.pop("total_max_pixels", None)
                    scoped.pop("per_frame_max_pixels", None)
                    scoped.pop("min_pixels", None)
                    scoped.pop("max_pixels", None)
                    if "num_frames" in scoped and "fps" not in scoped:
                        scoped["fps"] = None
                    vid_mm_kwargs["videos_kwargs"] = scoped
                    out = self.info.ctx.call_hf_processor(
                        self.info.get_hf_processor(**vid_mm_kwargs),
                        dict(
                            text="<|vision_start|><|video_pad|><|vision_end|>",
                            videos=[[video_array]],
                            video_metadata=[[metadata]],
                        ),
                        vid_mm_kwargs,
                    )
                    out.pop("input_ids", None)

                grid_thw = out["video_grid_thw"]
                num_frames = int(grid_thw[0, 0])
                tokens_per_frame = [
                    int(grid_thw[0, 1:].prod()) // merge_length
                ] * num_frames
                video_repl = Qwen3VLMultiModalProcessor.get_video_repl(
                    tokens_per_frame=tokens_per_frame,
                    timestamps=timestamps,
                    tokenizer=tokenizer,
                    vision_start_token_id=hf_config.vision_start_token_id,
                    vision_end_token_id=hf_config.vision_end_token_id,
                    video_token_id=hf_config.video_token_id,
                    select_token_id=True,
                )
                video_repl_lst.append(list(video_repl.full))
                video_grid_thw_lst.append(grid_thw)
                pixel_values_videos_lst.append(out["pixel_values_videos"])

            video_outputs = dict(
                pixel_values_videos=torch.cat(pixel_values_videos_lst),
                video_grid_thw=torch.cat(video_grid_thw_lst),
                timestamps=timestamps_per_video,
            )

        if set(hf_data.keys()) == {"text"}:
            prompt_ids: list[int] = []
            for img_repl in image_repl_lst:
                prompt_ids.append(hf_config.vision_start_token_id)
                prompt_ids.extend(img_repl)
                prompt_ids.append(hf_config.vision_end_token_id)
            if video_repl_lst:
                wrap_video = self._expands_only_video_token
                for vid_repl in video_repl_lst:
                    if wrap_video:
                        prompt_ids.append(hf_config.vision_start_token_id)
                    prompt_ids.extend(vid_repl)
                    if wrap_video:
                        prompt_ids.append(hf_config.vision_end_token_id)
            processed_data = BatchFeature({"input_ids": [prompt_ids]})
        else:
            non_media_kwargs = dict(merged)
            if "videos_kwargs" in non_media_kwargs:
                v_scoped = dict(non_media_kwargs["videos_kwargs"])
                for key in (
                    "fps",
                    "num_frames",
                    "total_max_pixels",
                    "per_frame_max_pixels",
                    "min_pixels",
                    "max_pixels",
                ):
                    v_scoped.pop(key, None)
                for key in self.per_video_kwargs:
                    v_scoped[key] = None
                non_media_kwargs["videos_kwargs"] = v_scoped
            if route1_img is not None and "images_kwargs" in non_media_kwargs:
                i_scoped = dict(non_media_kwargs["images_kwargs"])
                i_scoped.pop("max_pixels", None)
                i_scoped.pop("min_pixels", None)
                non_media_kwargs["images_kwargs"] = i_scoped

            processed_data = self.info.ctx.call_hf_processor(
                self.info.get_hf_processor(**non_media_kwargs),
                hf_data,
                non_media_kwargs,
            )

            if image_repl_lst or video_repl_lst:
                input_ids = processed_data.pop("input_ids")
                if not isinstance(input_ids, list):
                    input_ids = input_ids.tolist()
                (prompt_ids,) = input_ids
                if image_repl_lst:
                    prompt_ids = _replace_single_token_placeholders(
                        prompt_ids, hf_config.image_token_id, image_repl_lst
                    )
                if video_repl_lst:
                    if self._expands_only_video_token:
                        video_target = [hf_config.video_token_id]
                    else:
                        video_target = [
                            hf_config.vision_start_token_id,
                            hf_config.video_token_id,
                            hf_config.vision_end_token_id,
                        ]
                    prompt_ids = _replace_video_token_placeholders(
                        prompt_ids, video_target, video_repl_lst
                    )
                processed_data["input_ids"] = [prompt_ids]

        processed_data.update(image_outputs)
        processed_data.update(video_outputs)
        return self._finalize_hf_mm_data(
            hf_data, hf_kwargs, passthrough_data, processed_data
        )


@MULTIMODAL_REGISTRY.register_processor(
    SageNCPVLMultiModalProcessor,
    info=SageNCPVLProcessingInfo,
    dummy_inputs=SageNCPVLDummyInputsBuilder,
)
class SageNCPVLForConditionalGeneration(nn.Module, SupportsMultiModal, IsHybrid):
    supports_encoder_tp_data = True
    supports_mm_device_do_normalize = True

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        del i
        if modality.startswith("image"):
            return "<|vision_start|><|image_pad|><|vision_end|>"
        if modality.startswith("video"):
            return "<|vision_start|><|video_pad|><|vision_end|>"
        raise ValueError(f"Unsupported modality: {modality}")

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        super().__init__()
        config: SageNCPVLConfig = vllm_config.model_config.hf_config
        self.config = config
        self.model_config = vllm_config.model_config
        self.multimodal_config = vllm_config.model_config.get_multimodal_config()
        self.use_data_parallel = self.multimodal_config.mm_encoder_tp_mode == "data"
        self.concept_stride = config.concept_stride

        with self._mark_tower_model(vllm_config, {"image", "video"}):
            self.visual = Qwen3_VisionTransformer(
                config.vision_config,
                norm_eps=getattr(config.text_config, "layernorm_epsilon", 1e-6),
                quant_config=vllm_config.quant_config,
                input_norm=build_mm_input_norm(self.model_config),
                prefix=maybe_prefix(prefix, "visual"),
            )

        with self._mark_language_model(vllm_config):
            self.language_model = SageNCPForCausalLM(
                vllm_config=vllm_config,
                prefix=maybe_prefix(prefix, "language_model"),
            )

    def get_language_model(self) -> SageNCPForCausalLM:
        return self.language_model

    @classmethod
    def get_mamba_state_dtype_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[torch.dtype, ...]:
        return SageNCPForCausalLM.get_mamba_state_dtype_from_config(vllm_config)

    @classmethod
    def get_mamba_state_copy_funcs(cls, mamba_types):
        return SageNCPForCausalLM.get_mamba_state_copy_funcs(mamba_types)

    @classmethod
    def get_mamba_state_shape_from_config(
        cls, vllm_config: VllmConfig
    ) -> tuple[tuple[int, ...], ...]:
        return SageNCPForCausalLM.get_mamba_state_shape_from_config(vllm_config)

    def _parse_image_input(self, **kwargs: object) -> Qwen2_5_VLImageInputs | None:
        pixel_values = kwargs.pop("pixel_values", None)
        image_embeds = kwargs.pop("image_embeds", None)
        image_grid_thw = kwargs.pop("image_grid_thw", None)
        if pixel_values is None and image_embeds is None:
            return None
        if pixel_values is not None:
            return Qwen2_5_VLImagePixelInputs(
                type="pixel_values",
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
            )
        return Qwen2_5_VLImageEmbeddingInputs(
            type="image_embeds",
            image_embeds=image_embeds,
            image_grid_thw=image_grid_thw,
        )

    def _parse_video_input(self, **kwargs: object) -> Qwen2_5_VLVideoInputs | None:
        pixel_values_videos = kwargs.pop("pixel_values_videos", None)
        video_embeds = kwargs.pop("video_embeds", None)
        video_grid_thw = kwargs.pop("video_grid_thw", None)
        second_per_grid_ts = kwargs.pop("second_per_grid_ts", None)
        timestamps = kwargs.pop("timestamps", None)
        if pixel_values_videos is None and video_embeds is None:
            return None
        if pixel_values_videos is not None:
            return Qwen2_5_VLVideoPixelInputs(
                type="pixel_values_videos",
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                second_per_grid_ts=second_per_grid_ts,
                timestamps=timestamps,
            )
        return Qwen2_5_VLVideoEmbeddingInputs(
            type="video_embeds",
            video_embeds=video_embeds,
            video_grid_thw=video_grid_thw,
            timestamps=timestamps,
        )

    def _encode_visual(
        self, pixel_values: torch.Tensor, grid_thw: torch.Tensor
    ) -> tuple[torch.Tensor, ...]:
        assert grid_thw.ndim == 2
        if self.use_data_parallel:
            return run_dp_sharded_mrope_vision_model(
                self.visual,
                pixel_values,
                grid_thw.tolist(),
                rope_type="rope_3d",
            )
        embeds = self.visual(pixel_values, grid_thw=grid_thw)
        merge_size = self.visual.spatial_merge_size
        sizes = (grid_thw.prod(-1) // (merge_size**2)).tolist()
        return embeds.split(sizes)

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings | None:
        mm_by_modality: dict[
            str, Qwen2_5_VLImageInputs | Qwen2_5_VLVideoInputs | None
        ] = {}
        for key in kwargs:
            if (
                key in ("pixel_values", "image_embeds")
                and "image" not in mm_by_modality
            ):
                mm_by_modality["image"] = self._parse_image_input(**kwargs)
            if (
                key in ("pixel_values_videos", "video_embeds")
                and "video" not in mm_by_modality
            ):
                mm_by_modality["video"] = self._parse_video_input(**kwargs)
        if not mm_by_modality:
            return None

        merge_size = self.visual.spatial_merge_size
        embeddings: list[torch.Tensor] = []
        for modality, mm_input in mm_by_modality.items():
            if mm_input is None:
                continue
            if modality == "image":
                grid_thw = mm_input["image_grid_thw"]
                if mm_input["type"] == "image_embeds":
                    sizes = (grid_thw.prod(-1) // (merge_size**2)).tolist()
                    embeddings.extend(
                        mm_input["image_embeds"].type(self.visual.dtype).split(sizes)
                    )
                else:
                    embeddings.extend(
                        self._encode_visual(mm_input["pixel_values"], grid_thw)
                    )
            elif modality == "video":
                grid_thw = mm_input["video_grid_thw"]
                if mm_input["type"] == "video_embeds":
                    sizes = (grid_thw.prod(-1) // (merge_size**2)).tolist()
                    embeddings.extend(
                        mm_input["video_embeds"].type(self.visual.dtype).split(sizes)
                    )
                else:
                    embeddings.extend(
                        self._encode_visual(mm_input["pixel_values_videos"], grid_thw)
                    )
        return tuple(embeddings)

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs_embeds = self._embed_text_input_ids(
            input_ids,
            self.language_model.embed_input_ids,
            is_multimodal=is_multimodal,
        )
        if multimodal_embeddings is None or len(multimodal_embeddings) == 0:
            return inputs_embeds
        is_multimodal = _require_is_multimodal(is_multimodal)
        return _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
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
    ) -> torch.Tensor | IntermediateTensors:
        del kwargs
        if intermediate_tensors is not None:
            inputs_embeds = None
        return self.language_model(
            input_ids=input_ids,
            positions=positions,
            intermediate_tensors=intermediate_tensors,
            inputs_embeds=inputs_embeds,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.language_model.compute_logits(hidden_states)

    def is_unused_checkpoint_weight(self, name: str) -> bool:
        return self.language_model.is_unused_checkpoint_weight(name)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        visual_weights: list[tuple[str, torch.Tensor]] = []

        def _text_weights() -> Iterable[tuple[str, torch.Tensor]]:
            for name, weight in weights:
                if name.startswith("model.visual."):
                    visual_weights.append((name.removeprefix("model.visual."), weight))
                elif name.startswith("visual."):
                    visual_weights.append((name.removeprefix("visual."), weight))
                elif name.startswith("model.language_model."):
                    yield (
                        "model." + name.removeprefix("model.language_model."),
                        weight,
                    )
                else:
                    yield name, weight

        text_loaded = self.language_model.load_weights(_text_weights())
        visual_loaded = (
            self.visual.load_weights(visual_weights) if visual_weights else set()
        )
        return {f"language_model.{k}" for k in text_loaded} | {
            f"visual.{k}" for k in visual_loaded
        }
