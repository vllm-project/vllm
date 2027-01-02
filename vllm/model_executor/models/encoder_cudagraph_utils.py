# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reusable implementations of the `SupportsEncoderCudaGraph` protocol."""

from collections.abc import Hashable
from typing import TYPE_CHECKING, Any

import torch

from vllm.model_executor.models.interfaces import SupportsEncoderCudaGraph
from vllm.utils.math_utils import cdiv
from vllm.v1.worker.encoder_cudagraph_defs import (
    EncoderCudaGraphCaptureInputs,
    EncoderCudaGraphReplayBuffers,
    EncoderItemSpec,
)


def get_capture_grid_thw(
    token_budget: int, max_batch_size: int, merge_size: int, max_width: int
) -> list[list[int]]:
    """Split `token_budget` exactly into `(t, h, w)` items one merged row high.

    A replay runs every captured patch, so rounding the budget up slows down
    every request. `max_width` is the widest row, in patches, that the vision
    tower supports, usually the size of its rotary table.
    """
    num_rows = max(max_batch_size, cdiv(token_budget, max_width // merge_size))
    tokens, extra = divmod(token_budget, num_rows)
    return [
        [1, merge_size, (tokens + (i < extra)) * merge_size] for i in range(num_rows)
    ]


class Qwen2VLEncoderCudaGraphMixin(SupportsEncoderCudaGraph):
    """Encoder CUDA graph support for Qwen2-VL-style vision towers.

    Inputs are concatenated patches (`pixel_values` or
    `pixel_values_videos`) with one `(t, h, w)` row per item in
    `image_grid_thw` or `video_grid_thw`. `self.visual` must provide
    `spatial_merge_size`, `prepare_encoder_metadata()` and accept
    `encoder_metadata` in its forward; the capture inputs also read
    `patch_embed`, `input_norm` and `rotary_pos_emb`, and rely on the metadata
    padding `cu_seqlens` to `max_frames_per_batch` for video replays. Hosts
    still implement `get_encoder_cudagraph_config()`.

    This class holds only the glue to the encoder CUDA graph manager;
    model-specific metadata belongs in the vision tower. Do not add
    per-model branches here: a model that differs overrides the protocol
    method itself.
    """

    if TYPE_CHECKING:
        # Model constructors may assign the tower or expose an alias to it.
        @property
        def visual(self) -> Any: ...
    else:
        visual: Any

    def get_input_modality(self, mm_kwargs: dict[str, Any]) -> str:
        if "image_grid_thw" in mm_kwargs:
            return "image"
        elif "video_grid_thw" in mm_kwargs:
            return "video"
        raise AssertionError("This line should be unreachable.")

    def _get_pixel_values_by_modality(self, mm_kwargs: dict[str, Any]) -> torch.Tensor:
        if self.get_input_modality(mm_kwargs) == "image":
            return mm_kwargs["pixel_values"]
        return mm_kwargs["pixel_values_videos"]

    def _get_grid_thw_by_modality(self, mm_kwargs: dict[str, Any]) -> list[list[int]]:
        grid_thw = mm_kwargs[f"{self.get_input_modality(mm_kwargs)}_grid_thw"]
        if not isinstance(grid_thw, list):
            grid_thw = grid_thw.tolist()
        return grid_thw

    def get_encoder_cudagraph_item_specs(
        self,
        mm_kwargs: dict[str, Any],
    ) -> list[EncoderItemSpec]:
        m = self.visual.spatial_merge_size
        return [
            EncoderItemSpec(
                input_size=t * h * w,
                output_tokens=t * (h // m) * (w // m),
            )
            for t, h, w in self._get_grid_thw_by_modality(mm_kwargs)
        ]

    def select_encoder_cudagraph_items(
        self,
        mm_kwargs: dict[str, Any],
        indices: list[int],
    ) -> dict[str, Any]:
        grid_thw = self._get_grid_thw_by_modality(mm_kwargs)
        pixel_values = self._get_pixel_values_by_modality(mm_kwargs)
        modality = self.get_input_modality(mm_kwargs)
        pixel_values_key = (
            "pixel_values" if modality == "image" else "pixel_values_videos"
        )
        grid_thw_key = f"{modality}_grid_thw"

        if len(indices) == 0:
            return {pixel_values_key: pixel_values[:0], grid_thw_key: []}

        cum_patches = [0]
        for t, h, w in grid_thw:
            cum_patches.append(cum_patches[-1] + t * h * w)

        selected_pv = torch.cat(
            [pixel_values[cum_patches[i] : cum_patches[i + 1]] for i in indices]
        )
        return {
            pixel_values_key: selected_pv,
            grid_thw_key: [grid_thw[i] for i in indices],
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
        m = self.visual.spatial_merge_size
        grid_config = get_capture_grid_thw(
            token_budget,
            max_batch_size,
            m,
            self.visual.rotary_pos_emb.max_position_embeddings,
        )

        # Overwritten on replay; uint8 when normalization is fused on-device.
        patch_embed = self.visual.patch_embed
        dummy_pixel_values = torch.zeros(
            sum(t * h * w for t, h, w in grid_config),
            patch_embed.proj.in_channels
            * patch_embed.temporal_patch_size
            * patch_embed.patch_size
            * patch_embed.patch_size,
            device=device,
            dtype=self.visual.input_norm.input_dtype or dtype,
        )
        # max_seqlen is baked into the graph at capture, so it must cover one
        # item consuming the full budget.
        metadata = self.visual.prepare_encoder_metadata(
            grid_config,
            max_batch_size=max_batch_size,
            max_frames_per_batch=max_frames_per_batch,
            max_seqlen_override=token_budget * m**2,
            device=device,
        )
        # Image and video pixel_values share the [num_patches, C*T*P*P] layout,
        # so one capture buffer serves both modalities.
        return EncoderCudaGraphCaptureInputs(
            values=metadata | {"pixel_values": dummy_pixel_values}
        )

    def prepare_encoder_cudagraph_replay_buffers(
        self,
        mm_kwargs: dict[str, Any],
        max_batch_size: int,
        max_frames_per_batch: int,
        path: str = "default",
    ) -> EncoderCudaGraphReplayBuffers:
        grid_thw_list = self._get_grid_thw_by_modality(mm_kwargs)
        if self.get_input_modality(mm_kwargs) == "image":
            metadata = self.visual.prepare_encoder_metadata(
                grid_thw_list,
                max_batch_size=max_batch_size,
            )
        else:
            metadata = self.visual.prepare_encoder_metadata(
                grid_thw_list,
                max_frames_per_batch=max_frames_per_batch,
            )
        return EncoderCudaGraphReplayBuffers(
            values=metadata
            | {"pixel_values": self._get_pixel_values_by_modality(mm_kwargs)}
        )

    def encoder_cudagraph_forward(
        self,
        values: dict[str, torch.Tensor],
        path: str = "default",
    ) -> torch.Tensor:
        pixel_values = values.pop("pixel_values")
        return self.visual(pixel_values, None, encoder_metadata=values)

    def encoder_eager_forward(
        self,
        mm_kwargs: dict[str, Any],
        path: str = "default",
    ) -> torch.Tensor:
        pixel_values = self._get_pixel_values_by_modality(mm_kwargs)
        grid_thw = self._get_grid_thw_by_modality(mm_kwargs)
        return self.visual(pixel_values, grid_thw)
