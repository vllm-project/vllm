# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Route 1 right-bottom-pad image and video preprocessing for Sage-NCP VL.

Purpose and Design
------------------
Implements the optional Route 1 preprocessing contract declared via
``ncp_vl_image_prep`` in ``preprocessor_config.json`` and ``ncp_vl_video_prep``
in ``video_preprocessor_config.json``. Unlike ``smart_resize``, Route 1
preserves native 1:1 pixel coordinates whenever ``width * height <= max_pixels``,
proportionally downscales larger inputs with bicubic resampling, and pads on
the right and bottom to multiples of ``pad_to_factor`` (``patch_size *
merge_size``) using ``pad_raw_value`` before channel normalization and Qwen3.5
spatiotemporal patch flattening.

Public Components
-----------------
- ``Route1ImagePrepConfig``: Validated configuration dataclass for still images.
- ``Route1VideoPrepConfig``: Validated configuration dataclass for video clips,
  with ``frame_budget(count) -> int``.
- ``get_route1_image_config(image_processor, model_path=None) -> Route1ImagePrepConfig | None``:
  Resolves optional Route 1 image settings from the processor or checkpoint dir.
- ``get_route1_video_config(video_processor, model_path=None) -> Route1VideoPrepConfig | None``:
  Resolves optional Route 1 video settings from the processor or checkpoint dir.
- ``compute_route1_geometry(width, height, max_pixels, ...) -> tuple[int, int, int, int, list[int]]``:
  Computes scaled dimensions, right-bottom-padded dimensions, and ``[1, gh, gw]``.
- ``resolve_route1_max_pixels(image_processor, route1_cfg, max_pixels_override=None) -> int``:
  Resolves the effective pixel budget across request overrides, processor size,
  and Route 1 configuration.
- ``preprocess_route1_images(images, image_processor, ...) -> dict[str, torch.Tensor]``:
  Produces ``pixel_values`` and ``image_grid_thw`` matching the ViT input layout.
- ``preprocess_route1_videos(videos, video_processor, route1_cfg) -> dict[str, torch.Tensor]``:
  Produces ``pixel_values_videos`` and ``video_grid_thw`` for sampled RGB clips.

Usage
-----
::

    cfg = get_route1_image_config(image_processor, model_path)
    if cfg is not None:
        batch = preprocess_route1_images(images, image_processor, route1_cfg=cfg)
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

_ALLOWED_IMAGE_KEYS = frozenset(
    {
        "mode",
        "max_pixels",
        "ignore_min_pixels",
        "pad_to_factor",
        "pad_raw_value",
        "max_aspect_ratio",
    }
)


def _is_valid_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_valid_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


@dataclass(frozen=True)
class Route1ImagePrepConfig:
    """Configuration for Route 1 right-bottom-pad still-image preprocessing."""

    mode: str = "right_bottom_pad"
    max_pixels: int = 4194304
    ignore_min_pixels: bool = True
    pad_to_factor: int = 32
    pad_raw_value: float = -1.0 / 255.0
    max_aspect_ratio: float = 200.0

    def __post_init__(self) -> None:
        if not isinstance(self.mode, str) or self.mode != "right_bottom_pad":
            raise ValueError(
                f"Unsupported ncp_vl_image_prep.mode {self.mode!r}; "
                "expected 'right_bottom_pad'"
            )
        if not _is_valid_int(self.max_pixels) or self.max_pixels <= 0:
            raise ValueError(
                f"ncp_vl_image_prep.max_pixels must be a positive integer, "
                f"got {self.max_pixels!r}"
            )
        if not isinstance(self.ignore_min_pixels, bool):
            raise ValueError(
                f"ncp_vl_image_prep.ignore_min_pixels must be a bool, "
                f"got {self.ignore_min_pixels!r}"
            )
        if not _is_valid_int(self.pad_to_factor) or self.pad_to_factor <= 0:
            raise ValueError(
                f"ncp_vl_image_prep.pad_to_factor must be a positive integer, "
                f"got {self.pad_to_factor!r}"
            )
        if not _is_valid_number(self.pad_raw_value):
            raise ValueError(
                f"ncp_vl_image_prep.pad_raw_value must be finite, "
                f"got {self.pad_raw_value!r}"
            )
        if (
            not _is_valid_number(self.max_aspect_ratio)
            or float(self.max_aspect_ratio) <= 1.0
        ):
            raise ValueError(
                f"ncp_vl_image_prep.max_aspect_ratio must be > 1, "
                f"got {self.max_aspect_ratio!r}"
            )
        object.__setattr__(self, "pad_raw_value", float(self.pad_raw_value))
        object.__setattr__(
            self, "max_aspect_ratio", float(self.max_aspect_ratio)
        )


@dataclass(frozen=True)
class Route1VideoPrepConfig:
    """Spatial budget and right-bottom-pad contract for Route 1 video clips."""

    mode: str = "right_bottom_pad"
    total_max_pixels: int = 25165824
    per_frame_max_pixels: int = 1048576
    ignore_min_pixels: bool = True
    pad_to_factor: int = 32
    pad_raw_value: float = -1.0 / 255.0

    def __post_init__(self) -> None:
        if any(
            not _is_valid_int(n) or n <= 0
            for n in (self.total_max_pixels, self.per_frame_max_pixels)
        ):
            raise ValueError("Route 1 video budgets must be positive integers")
        if not isinstance(self.ignore_min_pixels, bool):
            raise ValueError(
                f"ncp_vl_video_prep.ignore_min_pixels must be a bool, "
                f"got {self.ignore_min_pixels!r}"
            )
        if (self.mode, self.pad_to_factor, float(self.pad_raw_value)) != (
            "right_bottom_pad",
            32,
            -1.0 / 255.0,
        ):
            raise ValueError("Unsupported Route 1 video padding configuration")
        object.__setattr__(self, "pad_raw_value", float(self.pad_raw_value))

    def frame_budget(self, count: int) -> int:
        if count < 1 or count > self.total_max_pixels:
            raise ValueError(
                f"Invalid frame count {count} for Route 1 video budget "
                f"{self.total_max_pixels}"
            )
        return min(self.per_frame_max_pixels, self.total_max_pixels // count)


def get_route1_image_config(
    image_processor: Any,
    model_path: str | Path | None = None,
) -> Route1ImagePrepConfig | None:
    """Resolve and validate optional Route 1 image preprocessing settings."""
    raw = getattr(image_processor, "ncp_vl_image_prep", None)
    if raw is None and model_path is not None:
        cfg_file = Path(model_path) / "preprocessor_config.json"
        if cfg_file.is_file():
            data = json.loads(cfg_file.read_text(encoding="utf-8"))
            if not isinstance(data, Mapping):
                raise ValueError(
                    f"Expected JSON object in {cfg_file}, "
                    f"got {type(data).__name__}"
                )
            raw = data.get("ncp_vl_image_prep")
    if raw is None:
        return None
    if isinstance(raw, Route1ImagePrepConfig):
        cfg = raw
    elif isinstance(raw, Mapping):
        unknown = set(raw.keys()) - _ALLOWED_IMAGE_KEYS
        if unknown:
            raise ValueError(f"Unknown ncp_vl_image_prep fields: {sorted(unknown)}")
        cfg = Route1ImagePrepConfig(
            mode=raw.get("mode", "right_bottom_pad"),
            max_pixels=raw.get("max_pixels", 4194304),
            ignore_min_pixels=raw.get("ignore_min_pixels", True),
            pad_to_factor=raw.get("pad_to_factor", 32),
            pad_raw_value=raw.get("pad_raw_value", -1.0 / 255.0),
            max_aspect_ratio=raw.get("max_aspect_ratio", 200.0),
        )
    else:
        raise ValueError(
            "ncp_vl_image_prep must be a mapping or Route1ImagePrepConfig, "
            f"got {type(raw).__name__}"
        )

    if image_processor is not None:
        patch_size = getattr(image_processor, "patch_size", None)
        merge_size = getattr(image_processor, "merge_size", None)
        if patch_size is not None and merge_size is not None:
            expected = int(patch_size) * int(merge_size)
            if cfg.pad_to_factor != expected:
                raise ValueError(
                    f"ncp_vl_image_prep.pad_to_factor ({cfg.pad_to_factor}) "
                    f"must equal patch_size * merge_size ({expected})"
                )
    return cfg


def get_route1_video_config(
    video_processor: Any,
    model_path: str | Path | None = None,
) -> Route1VideoPrepConfig | None:
    """Resolve and validate optional Route 1 video preprocessing settings."""
    raw = getattr(video_processor, "ncp_vl_video_prep", None)
    if raw is None and model_path is not None:
        cfg_file = Path(model_path) / "video_preprocessor_config.json"
        if cfg_file.is_file():
            data = json.loads(cfg_file.read_text(encoding="utf-8"))
            if not isinstance(data, Mapping):
                raise ValueError(
                    f"Expected JSON object in {cfg_file}, "
                    f"got {type(data).__name__}"
                )
            raw = data.get("ncp_vl_video_prep")
    if raw is None:
        return None
    if isinstance(raw, Route1VideoPrepConfig):
        return raw
    if not isinstance(raw, Mapping):
        raise ValueError(
            "ncp_vl_video_prep must be a mapping or Route1VideoPrepConfig, "
            f"got {type(raw).__name__}"
        )
    return Route1VideoPrepConfig(**raw)


def compute_route1_geometry(
    width: int,
    height: int,
    max_pixels: int,
    factor: int = 32,
    patch_size: int = 16,
    max_aspect_ratio: float = 200.0,
) -> tuple[int, int, int, int, list[int]]:
    """Compute scaled and right-bottom-padded dimensions and ``[1, gh, gw]``."""
    for name, value in (
        ("width", width),
        ("height", height),
        ("max_pixels", max_pixels),
        ("factor", factor),
        ("patch_size", patch_size),
    ):
        if not _is_valid_int(value) or value <= 0:
            raise ValueError(f"{name} must be a positive integer, got {value!r}")
    if factor % patch_size != 0:
        raise ValueError(
            f"factor ({factor}) must be divisible by patch_size ({patch_size})"
        )
    if not _is_valid_number(max_aspect_ratio) or float(max_aspect_ratio) <= 1.0:
        raise ValueError(
            f"max_aspect_ratio must be > 1, got {max_aspect_ratio!r}"
        )
    aspect_ratio = max(width, height) / min(width, height)
    if aspect_ratio > float(max_aspect_ratio):
        raise ValueError(
            f"Image aspect ratio {aspect_ratio:.2f} exceeds max_aspect_ratio "
            f"{float(max_aspect_ratio):.2f} for size {width}x{height}"
        )
    if width * height <= max_pixels:
        scaled_w, scaled_h = width, height
    else:
        scale = math.sqrt(max_pixels / (width * height))
        scaled_w = max(1, math.floor(width * scale))
        scaled_h = max(1, math.floor(height * scale))
    padded_w = math.ceil(scaled_w / factor) * factor
    padded_h = math.ceil(scaled_h / factor) * factor
    return scaled_w, scaled_h, padded_w, padded_h, [
        1,
        padded_h // patch_size,
        padded_w // patch_size,
    ]


def resolve_route1_max_pixels(
    image_processor: Any,
    route1_cfg: Route1ImagePrepConfig,
    max_pixels_override: int | None = None,
) -> int:
    if max_pixels_override is not None:
        if not _is_valid_int(max_pixels_override) or max_pixels_override <= 0:
            raise ValueError(
                "max_pixels_override must be a positive integer, "
                f"got {max_pixels_override!r}"
            )
        return max_pixels_override
    size = getattr(image_processor, "size", None)
    longest_edge = size.get("longest_edge") if isinstance(size, Mapping) else None
    if _is_valid_int(longest_edge) and longest_edge > 0:
        return min(longest_edge, route1_cfg.max_pixels)
    return route1_cfg.max_pixels


def _image_to_rgb_hwc(
    image: Any, scaled_w: int, scaled_h: int
) -> np.ndarray:
    if isinstance(image, np.ndarray):
        if image.ndim == 3 and image.shape[2] == 1:
            image = image[:, :, 0]
        if (
            image.ndim == 3
            and image.shape[2] == 3
            and image.dtype == np.uint8
            and (image.shape[1], image.shape[0]) == (scaled_w, scaled_h)
        ):
            return np.ascontiguousarray(image)
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        pil = Image.fromarray(image)
    elif isinstance(image, Image.Image):
        pil = image
    else:
        raise TypeError(f"Unsupported image type: {type(image).__name__}")
    if pil.mode != "RGB":
        pil = pil.convert("RGB")
    if (scaled_w, scaled_h) != (pil.width, pil.height):
        pil = pil.resize((scaled_w, scaled_h), resample=Image.Resampling.BICUBIC)
    return np.ascontiguousarray(np.array(pil, dtype=np.uint8))


def _image_dimensions(image: Any) -> tuple[int, int]:
    if isinstance(image, np.ndarray):
        if image.ndim < 2:
            raise ValueError(f"Expected 2D/3D image array, got shape {image.shape}")
        return int(image.shape[1]), int(image.shape[0])
    if isinstance(image, Image.Image):
        return image.width, image.height
    raise TypeError(f"Unsupported image type: {type(image).__name__}")


def _resolve_device_pad(
    pad_raw_value: float, rescale_factor: float
) -> tuple[torch.dtype, int | float]:
    raw_pad = float(pad_raw_value) / float(rescale_factor)
    nearest = round(raw_pad)
    if math.isclose(raw_pad, nearest, abs_tol=1e-6) and -32768 <= nearest <= 32767:
        return torch.int16, int(nearest)
    return torch.float32, raw_pad


def _prepare_hwc_tensor(
    hwc_uint8: np.ndarray,
    padded_w: int,
    padded_h: int,
    *,
    device_do_normalize: bool,
    raw_dtype: torch.dtype,
    raw_pad_val: int | float,
    scale: torch.Tensor,
    shift: torch.Tensor,
    pad_norm: torch.Tensor,
) -> torch.Tensor:
    h, w = hwc_uint8.shape[-3], hwc_uint8.shape[-2]
    if device_do_normalize:
        tensor = torch.from_numpy(hwc_uint8).to(dtype=raw_dtype)
        if w != padded_w or h != padded_h:
            tensor = F.pad(
                tensor,
                (0, 0, 0, padded_w - w, 0, padded_h - h),
                mode="constant",
                value=raw_pad_val,
            )
        return tensor

    tensor = torch.from_numpy(hwc_uint8).to(dtype=torch.float32)
    tensor.mul_(scale).add_(shift)
    if w != padded_w or h != padded_h:
        if hwc_uint8.ndim == 3:
            canvas = pad_norm.expand(padded_h, padded_w, 3).clone()
            canvas[:h, :w, :] = tensor
        else:
            canvas = pad_norm.expand(hwc_uint8.shape[0], padded_h, padded_w, 3).clone()
            canvas[:, :h, :w, :] = tensor
        return canvas
    return tensor


def _flatten_single_frame_hwc(
    frame: torch.Tensor,
    grid_h: int,
    grid_w: int,
    temporal_patch_size: int,
    patch_size: int,
    merge_size: int,
) -> torch.Tensor:
    return (
        frame.reshape(
            grid_h // merge_size,
            merge_size,
            patch_size,
            grid_w // merge_size,
            merge_size,
            patch_size,
            3,
        )
        .permute(0, 3, 1, 4, 6, 2, 5)
        .unsqueeze(5)
        .expand(-1, -1, -1, -1, -1, temporal_patch_size, -1, -1)
        .reshape(
            grid_h * grid_w,
            3 * temporal_patch_size * patch_size * patch_size,
        )
    )


def _flatten_clip_hwc(
    frames: torch.Tensor,
    grid: list[int],
    temporal_patch_size: int,
    patch_size: int,
    merge_size: int,
) -> torch.Tensor:
    grid_t, grid_h, grid_w = grid
    return (
        frames.reshape(
            grid_t,
            temporal_patch_size,
            grid_h // merge_size,
            merge_size,
            patch_size,
            grid_w // merge_size,
            merge_size,
            patch_size,
            3,
        )
        .permute(0, 2, 5, 3, 6, 8, 1, 4, 7)
        .reshape(
            grid_t * grid_h * grid_w,
            3 * temporal_patch_size * patch_size * patch_size,
        )
    )


def preprocess_route1_images(
    images: Sequence[Any],
    image_processor: Any,
    route1_cfg: Route1ImagePrepConfig | None = None,
    max_pixels_override: int | None = None,
    device_do_normalize: bool = False,
) -> dict[str, torch.Tensor]:
    """Preprocess RGB images using Route 1 1:1 scaling and right-bottom padding."""
    if not images:
        raise ValueError("images must not be empty")
    if route1_cfg is None:
        route1_cfg = (
            get_route1_image_config(image_processor) or Route1ImagePrepConfig()
        )
    patch_size = int(image_processor.patch_size)
    merge_size = int(image_processor.merge_size)
    temporal_patch_size = int(getattr(image_processor, "temporal_patch_size", 2))
    if patch_size * merge_size != route1_cfg.pad_to_factor:
        raise ValueError(
            f"patch_size * merge_size ({patch_size * merge_size}) must equal "
            f"pad_to_factor ({route1_cfg.pad_to_factor})"
        )
    effective_max = resolve_route1_max_pixels(
        image_processor, route1_cfg, max_pixels_override
    )
    rescale = float(getattr(image_processor, "rescale_factor", 1.0 / 255.0))
    mean = torch.tensor(image_processor.image_mean, dtype=torch.float32)
    std = torch.tensor(image_processor.image_std, dtype=torch.float32)
    if torch.any(std <= 0):
        raise ValueError(
            f"image_std values must be positive, got {image_processor.image_std!r}"
        )
    scale = rescale / std
    shift = -mean / std
    pad_norm = (float(route1_cfg.pad_raw_value) - mean) / std
    raw_dtype, raw_pad_val = _resolve_device_pad(route1_cfg.pad_raw_value, rescale)

    patches_list: list[torch.Tensor] = []
    grids: list[list[int]] = []
    for image in images:
        width, height = _image_dimensions(image)
        sw, sh, pw, ph, grid = compute_route1_geometry(
            width,
            height,
            effective_max,
            factor=route1_cfg.pad_to_factor,
            patch_size=patch_size,
            max_aspect_ratio=route1_cfg.max_aspect_ratio,
        )
        hwc = _image_to_rgb_hwc(image, sw, sh)
        frame = _prepare_hwc_tensor(
            hwc,
            pw,
            ph,
            device_do_normalize=device_do_normalize,
            raw_dtype=raw_dtype,
            raw_pad_val=raw_pad_val,
            scale=scale,
            shift=shift,
            pad_norm=pad_norm,
        )
        patches_list.append(
            _flatten_single_frame_hwc(
                frame,
                grid[1],
                grid[2],
                temporal_patch_size,
                patch_size,
                merge_size,
            )
        )
        grids.append(grid)
    pixel_values = (
        torch.cat(patches_list, dim=0)
        if len(patches_list) > 1
        else patches_list[0].contiguous()
    )
    return {
        "pixel_values": pixel_values,
        "image_grid_thw": torch.tensor(grids, dtype=torch.long),
    }


def preprocess_route1_videos(
    videos: Sequence[Sequence[Any] | np.ndarray],
    video_processor: Any,
    route1_cfg: Route1VideoPrepConfig,
    device_do_normalize: bool = False,
) -> dict[str, torch.Tensor]:
    """Pack sampled RGB video clips with Route 1 right-bottom padding."""
    if not videos:
        raise ValueError("videos must not be empty")
    patch_size = int(video_processor.patch_size)
    merge_size = int(video_processor.merge_size)
    temporal_patch_size = int(
        getattr(video_processor, "temporal_patch_size", 2)
    )
    if (patch_size, merge_size, temporal_patch_size) != (16, 2, 2):
        raise ValueError(
            "Route 1 video requires 16x2 spatial and 2-frame temporal patching"
        )
    rescale = float(getattr(video_processor, "rescale_factor", 1.0 / 255.0))
    mean = torch.tensor(video_processor.image_mean, dtype=torch.float32)
    std = torch.tensor(video_processor.image_std, dtype=torch.float32)
    if torch.any(std <= 0):
        raise ValueError("image_std values must be positive")
    scale = rescale / std
    shift = -mean / std
    pad_norm = (float(route1_cfg.pad_raw_value) - mean) / std
    raw_dtype, raw_pad_val = _resolve_device_pad(route1_cfg.pad_raw_value, rescale)

    patches_list: list[torch.Tensor] = []
    grids: list[list[int]] = []
    for clip in videos:
        num_frames = len(clip)
        if num_frames == 0:
            raise ValueError("Video clip must contain at least one frame")
        if (
            isinstance(clip, np.ndarray)
            and clip.ndim == 4
            and clip.shape[3] == 3
            and clip.dtype == np.uint8
        ):
            width, height = int(clip.shape[2]), int(clip.shape[1])
            budget = route1_cfg.frame_budget(num_frames)
            sw, sh, pw, ph, grid = compute_route1_geometry(
                width,
                height,
                budget,
                factor=route1_cfg.pad_to_factor,
                patch_size=patch_size,
            )
            if (sw, sh) == (width, height):
                clip_hwc = np.ascontiguousarray(clip)
            else:
                clip_hwc = np.stack(
                    [_image_to_rgb_hwc(frame, sw, sh) for frame in clip], axis=0
                )
        else:
            dims = [_image_dimensions(frame) for frame in clip]
            width, height = dims[0]
            if any(d != (width, height) for d in dims):
                raise ValueError(
                    "All frames in a clip must share the same spatial dimensions"
                )
            budget = route1_cfg.frame_budget(num_frames)
            sw, sh, pw, ph, grid = compute_route1_geometry(
                width,
                height,
                budget,
                factor=route1_cfg.pad_to_factor,
                patch_size=patch_size,
            )
            clip_hwc = np.stack(
                [_image_to_rgb_hwc(frame, sw, sh) for frame in clip], axis=0
            )

        grid[0] = math.ceil(num_frames / temporal_patch_size)
        frames_t = _prepare_hwc_tensor(
            clip_hwc,
            pw,
            ph,
            device_do_normalize=device_do_normalize,
            raw_dtype=raw_dtype,
            raw_pad_val=raw_pad_val,
            scale=scale,
            shift=shift,
            pad_norm=pad_norm,
        )
        pad_t = -num_frames % temporal_patch_size
        if pad_t:
            frames_t = torch.cat(
                [frames_t, frames_t[-1:].expand(pad_t, -1, -1, -1)], dim=0
            )
        patches_list.append(
            _flatten_clip_hwc(
                frames_t,
                grid,
                temporal_patch_size,
                patch_size,
                merge_size,
            )
        )
        grids.append(grid)
    pixel_values = (
        torch.cat(patches_list, dim=0)
        if len(patches_list) > 1
        else patches_list[0].contiguous()
    )
    return {
        "pixel_values_videos": pixel_values,
        "video_grid_thw": torch.tensor(grids, dtype=torch.long),
    }
