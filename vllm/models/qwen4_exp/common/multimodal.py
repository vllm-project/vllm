# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared multimodal helpers for Qwen4Exp."""

from collections.abc import Collection

import torch
from transformers import Qwen4ExpConfig

from vllm.model_executor.models.qwen3_vl import (
    Qwen3VLProcessingInfo,
    _get_max_video_tokens_per_frame,
)
from vllm.multimodal.inputs import MultiModalKwargsItem


class Qwen4ExpProcessingInfo(Qwen3VLProcessingInfo):
    def get_hf_config(self) -> Qwen4ExpConfig:
        return self.ctx.get_hf_config(Qwen4ExpConfig)

    def get_extra_profiled_modalities(
        self, modalities: Collection[str]
    ) -> Collection[str]:
        extra = super().get_extra_profiled_modalities(modalities)
        mm_config = self.ctx.get_mm_config()
        if (
            mm_config.mm_encoder_max_patches_per_chunk is not None
            and not mm_config.is_multimodal_pruning_enabled()
            and "video" in modalities
            and "video" not in extra
        ):
            return (*extra, "video")
        return extra

    def get_mm_max_tokens_per_chunk(
        self, modality: str, max_patches_per_chunk: int
    ) -> int | None:
        mm_config = self.ctx.get_mm_config()
        if modality != "video" or mm_config.is_multimodal_pruning_enabled():
            return None
        merge_unit = self.get_hf_config().vision_config.spatial_merge_size ** 2
        video_processor = self.get_video_processor()
        video_kwargs = self._merge_and_resolve_mm_processor_kwargs({}).get(
            "videos_kwargs", {}
        )
        max_frame_tokens = _get_max_video_tokens_per_frame(
            video_processor, video_kwargs
        )
        if max_frame_tokens is None:
            video_limit = mm_config.limit_per_prompt.get("video")
            if not (video_limit and video_limit.width and video_limit.height):
                return None
            _, max_frame_tokens = self._get_vision_info(
                image_width=video_limit.width,
                image_height=video_limit.height,
                num_frames=video_kwargs.get(
                    "temporal_patch_size", video_processor.temporal_patch_size
                ),
                do_resize=bool(
                    video_kwargs.get("do_resize", video_processor.do_resize)
                ),
                image_processor=video_processor,
                mm_kwargs={},
                modality="video",
            )
        return max(max_frame_tokens, max_patches_per_chunk // merge_unit)


def get_qwen4_mm_item_num_patches(
    modality: str, mm_item: MultiModalKwargsItem
) -> int | None:
    elem = mm_item.get(f"{modality}_grid_thw")
    if elem is None or not isinstance(elem.data, torch.Tensor):
        return None
    return int(elem.data.prod(-1).sum().item())
