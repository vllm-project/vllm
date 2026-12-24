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

    def pack(item: torch.Tensor) -> torch.Tensor:
        # Render can override resizing. Each cached item must keep its own layout.
        if item.shape[-2:] != (size, size):
            return item
        return patchify_pixels(item, config.patch_size)

    for key in ("pixel_values", "pixel_values_flat", "pixel_values_videos"):
        pixels = data.get(key)
        if isinstance(pixels, list):
            data[key] = [pack(item) for item in pixels]
        elif isinstance(pixels, torch.Tensor):
            data[key] = pack(pixels)
    return data


def patch_shape(config: PatchConfig, image_size: int | None = None) -> tuple[int, int]:
    size = image_size or config.image_size
    p = config.patch_size
    return (size // p) ** 2, config.num_channels * p**2
