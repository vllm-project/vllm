# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch
from transformers import BatchFeature, CLIPVisionConfig, SiglipVisionConfig

PatchConfig = CLIPVisionConfig | SiglipVisionConfig


def patchify_pixels(
    pixels: torch.Tensor, patch_size: int, *, image_size: int | None = None
) -> torch.Tensor:
    """Pack images or tiles into channel-first patches, preserving batch axes."""
    if pixels.ndim == 3:
        return pixels
    if image_size is not None and pixels.shape[-2:] != (image_size, image_size):
        raise ValueError(f"Expected {image_size}x{image_size}, got {pixels.shape[-2:]}")
    p = patch_size
    # Like a stride-p Conv2d without padding, unfold drops partial edge patches.
    patches = pixels.unfold(-2, p, p).unfold(-2, p, p)
    # (..., C, grid_h, grid_w, p, p) -> (..., grid_h, grid_w, C, p, p)
    return patches.movedim(-5, -3).contiguous().flatten(-3).flatten(-3, -2)


def patchify_inputs(
    data: BatchFeature, config: PatchConfig, *, image_size: int | None = None
) -> BatchFeature:
    size = image_size or config.image_size

    for key in ("pixel_values", "pixel_values_flat", "pixel_values_videos"):
        pixels = data.get(key)
        if key == "pixel_values_videos" and pixels is not None:
            # Render requests may override resizing. Keep one layout per batch.
            videos = pixels if isinstance(pixels, list) else [pixels]
            if any(video.shape[-2:] != (size, size) for video in videos):
                continue
        if isinstance(pixels, list):
            data[key] = [
                patchify_pixels(item, config.patch_size, image_size=size)
                for item in pixels
            ]
        elif isinstance(pixels, torch.Tensor):
            data[key] = patchify_pixels(pixels, config.patch_size, image_size=size)
    return data


def patch_shape(config: PatchConfig, image_size: int | None = None) -> tuple[int, int]:
    size = image_size or config.image_size
    p = config.patch_size
    return (size // p) ** 2, config.num_channels * p**2
