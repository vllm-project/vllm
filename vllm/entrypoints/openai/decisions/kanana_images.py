# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Image sizing of Kanana-2-v-decide, as its checkpoint's processor does."""

import math

import numpy as np
import torch
from PIL import Image


def kanana_smart_resize(
    height: int, width: int, min_pixels: int, max_pixels: int, factor: int = 32
) -> tuple[int, int]:
    """The nearest size with both sides divisible by `factor` and the pixel
    count within the bounds."""
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = max(factor, math.ceil(height * beta / factor) * factor)
        w_bar = max(factor, math.ceil(width * beta / factor) * factor)
    return h_bar, w_bar


def kanana_fit_image(image: Image.Image) -> Image.Image:
    """The image as RGB in the size range the model was trained with: PIL
    bicubic to 4,096-1,638,400 pixels, then torchvision bicubic with
    antialiasing to at least 65,536 pixels, both sides divisible by 32."""
    if image.mode == "RGBA":
        canvas = Image.new("RGB", image.size, (255, 255, 255))
        canvas.paste(image, mask=image.split()[3])
        image = canvas
    else:
        image = image.convert("RGB")
    h1, w1 = kanana_smart_resize(image.height, image.width, 4 * 32**2, 1638400)
    image = image.resize((w1, h1), resample=Image.Resampling.BICUBIC)
    h2, w2 = kanana_smart_resize(h1, w1, 65536, 16777216)
    if (h2, w2) != (h1, w1):
        from torchvision.transforms.v2 import functional as tvF

        pixels = torch.from_numpy(np.asarray(image, dtype=np.uint8).copy())
        pixels = tvF.resize(
            pixels.permute(2, 0, 1).contiguous(),
            [h2, w2],
            interpolation=tvF.InterpolationMode.BICUBIC,
            antialias=True,
        )
        image = Image.fromarray(pixels.permute(1, 2, 0).numpy())
    return image
