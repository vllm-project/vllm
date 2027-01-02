# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optimized CPU image processor for Kimi-K2.5/K2.6 vision chunks."""

import io
import json
import math
from typing import Any

import numpy as np
import pybase64 as base64
import torch
from PIL import Image
from transformers.image_processing_utils import BaseImageProcessor, BatchFeature
from transformers.utils import TensorType

from vllm.multimodal.image import open_image
from vllm.utils.import_utils import is_numba_available
from vllm.utils.jit_monitor import numba_workqueue_threading_layer

_IDENTITY_LUT = np.tile(np.arange(256, dtype=np.uint8)[:, None], (1, 3))
_SOLID_BG_VALUES = {"white": 255, "black": 0, "gray": 128}

if is_numba_available():
    from numba import njit, prange

    @njit(parallel=True, cache=True)
    def _write_fused_patches(
        frames: np.ndarray,
        out: np.ndarray,
        out_offset: int,
        new_h: int,
        new_w: int,
        padded_h: int,
        padded_w: int,
        patch_size: int,
        normalize_lut: np.ndarray,
    ) -> None:
        # frames: [T, new_h, new_w, 3] uint8, without padding.
        # out: [total_patches, 3, patch_size, patch_size] float32.
        t_size = frames.shape[0]
        patch_h = padded_h // patch_size
        patch_w = padded_w // patch_size
        total = t_size * padded_h * padded_w * 3
        hwc = padded_h * padded_w * 3
        wc = padded_w * 3

        for linear in prange(total):
            t = linear // hwc
            rem = linear - t * hwc
            y = rem // wc
            rem = rem - y * wc
            x = rem // 3
            c = rem - x * 3

            value = frames[t, y, x, c] if y < new_h and x < new_w else 0

            patch_idx = (
                out_offset
                + t * patch_h * patch_w
                + (y // patch_size) * patch_w
                + (x // patch_size)
            )
            out[patch_idx, c, y % patch_size, x % patch_size] = normalize_lut[value, c]

else:

    def _write_fused_patches(*args: Any, **kwargs: Any) -> None:
        raise RuntimeError("numba is required for fused Kimi image preprocessing")


def navit_resize_image(
    width: int,
    height: int,
    patch_size: int,
    merge_kernel_size: int,
    in_patch_limit: int,
    patch_limit_on_one_side: int,
    fixed_output_tokens: int | None,
) -> dict[str, int]:
    s1 = math.sqrt(
        in_patch_limit
        / (max(1.0, width // patch_size) * max(1.0, height // patch_size))
    )
    s2 = patch_limit_on_one_side * patch_size / width
    s3 = patch_limit_on_one_side * patch_size / height
    scale = min(1.0, s1, s2, s3)
    new_w = min(max(1, int(width * scale)), patch_limit_on_one_side * patch_size)
    new_h = min(max(1, int(height * scale)), patch_limit_on_one_side * patch_size)

    factor = merge_kernel_size * patch_size
    pad_height = (factor - new_h % factor) % factor
    pad_width = (factor - new_w % factor) % factor

    if fixed_output_tokens is not None:
        num_tokens = fixed_output_tokens
    else:
        token_height = (new_h + pad_height) // factor
        token_width = (new_w + pad_width) // factor
        num_tokens = token_height * token_width

    return {
        "num_tokens": num_tokens,
        "new_width": new_w,
        "new_height": new_h,
        "pad_width": pad_width,
        "pad_height": pad_height,
        "sampled_nframes": 1,
    }


def navit_resize_video(
    width: int,
    height: int,
    nframes: int,
    avg_fps: float,
    sample_fps: float,
    patch_size: int,
    merge_kernel_size: int,
    in_patch_limit_each_frame: int,
    patch_limit_on_one_side: int,
    in_patch_limit_total: int | None,
    max_num_frames_each_video: int | None,
    fixed_output_tokens_each_frame: int | None,
) -> dict[str, int]:
    sample_fps = min(sample_fps, avg_fps)
    sampled_nframes = max(round(nframes * sample_fps / avg_fps), 1)
    if max_num_frames_each_video is not None:
        sampled_nframes = min(sampled_nframes, max_num_frames_each_video)

    if in_patch_limit_total is not None:
        in_patch_limit_each_frame = min(
            round(in_patch_limit_total / sampled_nframes),
            in_patch_limit_each_frame,
        )

    ret = navit_resize_image(
        width,
        height,
        patch_size,
        merge_kernel_size,
        in_patch_limit_each_frame,
        patch_limit_on_one_side,
        fixed_output_tokens_each_frame,
    )
    ret["sampled_nframes"] = sampled_nframes
    return ret


def _fill_transparent_bg(
    image: Image.Image, bg_config: dict[str, Any] | None
) -> Image.Image:
    """Convert to RGB, compositing alpha over the checkpoint's background.

    Mirrors `fill_transparent_bg_with` of the checkpoint's `media_utils.py`.
    """
    if image.mode == "RGB":
        return image
    has_alpha = "A" in image.getbands() or "transparency" in image.info
    if bg_config is None or not has_alpha:
        return image.convert("RGB")

    rgba = np.asarray(image.convert("RGBA"))
    height, width = rgba.shape[:2]
    pattern = bg_config.get("pattern", "black")
    if pattern == "chessboard":
        square = bg_config.get("chessboard_square_size", 16)
        rows = (np.arange(height) // square)[:, None]
        cols = (np.arange(width) // square)[None, :]
        gray_parity = 1 if bg_config.get("chessboard_square_on_top_left", True) else 0
        bg = np.where(
            (rows + cols) % 2 == gray_parity,
            bg_config.get("chessboard_gray_value", 200),
            bg_config.get("chessboard_white_value", 255),
        ).astype(np.uint8)
    elif pattern in _SOLID_BG_VALUES:
        bg = np.full((height, width), _SOLID_BG_VALUES[pattern], dtype=np.uint8)
    else:
        raise ValueError(f"Invalid background pattern: {pattern}")

    alpha = rgba[:, :, 3:].astype(np.float32) / 255.0
    blended = alpha * rgba[:, :, :3] + (1 - alpha) * bg[:, :, None]
    return Image.fromarray(blended.astype(np.uint8))


def _to_pil(
    data: Any, bg_config: dict[str, Any] | None = None, to_rgb: bool = True
) -> Image.Image:
    if hasattr(data, "media") and hasattr(data, "original_bytes"):
        data = data.media
    if isinstance(data, Image.Image):
        image = data
    elif isinstance(data, str):
        if data.startswith("data:"):
            raw_base64 = data.split(",", 1)[1]
            image = open_image(io.BytesIO(base64.b64decode(raw_base64)))
        else:
            # Keep decoded pixels available after closing the file.
            with open_image(data) as image:
                image.load()
    elif isinstance(data, bytes):
        image = open_image(io.BytesIO(data))
    else:
        raise ValueError(f"Unsupported data type: {type(data)}")
    return _fill_transparent_bg(image, bg_config) if to_rgb else image


class KimiK25FusedVisionProcessor(BaseImageProcessor):
    model_type = "kimi_k25"

    def __init__(self, media_proc_cfg: dict[str, Any], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        media_proc_cfg = dict(media_proc_cfg)
        merge_kernel_size = media_proc_cfg["merge_kernel_size"]
        if isinstance(merge_kernel_size, (list, tuple)):
            media_proc_cfg["merge_kernel_size"] = int(merge_kernel_size[0])
        self.media_proc_cfg = media_proc_cfg
        self.num_frames_per_chunk = media_proc_cfg["temporal_merge_kernel_size"]
        values = np.arange(256, dtype=np.float32)[:, None]
        image_mean = np.asarray(media_proc_cfg["image_mean"], dtype=np.float32)
        image_std_inv = 1.0 / np.asarray(media_proc_cfg["image_std"], dtype=np.float32)
        self.normalize_lut = (values / 255.0 - image_mean[None, :]) * image_std_inv[
            None, :
        ]
        # Kimi-K3 composites transparent images over a background, by default
        # after resizing them in their original mode; Kimi-K2.5 sets neither.
        self.transparent_bg_config = media_proc_cfg.get("transparent_bg_config")
        self.fill_bg_before_resize = (
            media_proc_cfg.get("transparent_bg_fill_stage", "before_resize")
            == "before_resize"
        )

    def _ensure_media_type(self, media: dict[str, Any]) -> dict[str, Any]:
        def to_pil(data: Any) -> Image.Image:
            return _to_pil(
                data, self.transparent_bg_config, to_rgb=self.fill_bg_before_resize
            )

        if media["type"] == "image":
            media["image"] = to_pil(media["image"])
            return media
        if media["type"] == "video_chunk":
            media["video_chunk"] = [to_pil(frame) for frame in media["video_chunk"]]
            return media
        raise ValueError(f"Unsupported media type: {media['type']}")

    def media_tokens_calculator(self, media: dict[str, Any]) -> int:
        media = self._ensure_media_type(media)
        ret = self.get_resize_config(media)
        return ret["num_tokens"]

    def get_resize_config(self, media_input: dict[str, Any]) -> dict[str, int]:
        if media_input["type"] == "image":
            width, height = media_input["image"].size
            return navit_resize_image(
                width,
                height,
                self.media_proc_cfg["patch_size"],
                self.media_proc_cfg["merge_kernel_size"],
                self.media_proc_cfg["in_patch_limit"],
                self.media_proc_cfg["patch_limit_on_one_side"],
                self.media_proc_cfg["fixed_output_tokens"],
            )

        if media_input["type"] == "video_chunk":
            frame = media_input["video_chunk"][0]
            width, height = frame.size
            num_frames = len(media_input["video_chunk"])
            in_patch_limit_each_frame = self.media_proc_cfg["in_patch_limit_each_frame"]
            if in_patch_limit_each_frame is None:
                in_patch_limit_each_frame = self.media_proc_cfg["in_patch_limit"]

            return navit_resize_video(
                width,
                height,
                num_frames,
                1.0,
                math.inf,
                self.media_proc_cfg["patch_size"],
                self.media_proc_cfg["merge_kernel_size"],
                in_patch_limit_each_frame,
                self.media_proc_cfg["patch_limit_on_one_side"],
                self.media_proc_cfg["in_patch_limit_video"],
                None,
                self.media_proc_cfg["fixed_output_tokens"],
            )

        raise ValueError(f"Unsupported type: {media_input['type']}")

    def resize_image(
        self, image: Image.Image, new_width: int, new_height: int
    ) -> np.ndarray:
        image = image.resize((new_width, new_height), resample=Image.Resampling.BICUBIC)
        return np.asarray(_fill_transparent_bg(image, self.transparent_bg_config))

    def preprocess(
        self,
        medias: list[dict[str, Any]],
        return_tensors: str | TensorType | None = None,
        do_rescale: bool = True,
        do_normalize: bool = True,
    ) -> BatchFeature:
        assert do_rescale == do_normalize
        device_normalize = not do_normalize

        if not isinstance(medias, list):
            medias = [medias]
        if not medias:
            return BatchFeature(data={}, tensor_type=return_tensors)

        if njit is None:
            raise RuntimeError("numba is required for fused Kimi image preprocessing")

        patch_size = int(self.media_proc_cfg["patch_size"])
        prepared = []
        grid_thws_np = np.empty((len(medias), 3), dtype=np.int64)
        total_patches = 0

        for idx, item in enumerate(medias):
            item = self._ensure_media_type(item)
            resize_config = self.get_resize_config(item)
            new_width = resize_config["new_width"]
            new_height = resize_config["new_height"]
            pad_width = resize_config["pad_width"]
            pad_height = resize_config["pad_height"]
            padded_width = new_width + pad_width
            padded_height = new_height + pad_height

            t_size = 1 if item["type"] == "image" else len(item["video_chunk"])
            grid_h = padded_height // patch_size
            grid_w = padded_width // patch_size
            grid_thws_np[idx, 0] = t_size
            grid_thws_np[idx, 1] = grid_h
            grid_thws_np[idx, 2] = grid_w

            num_patches = t_size * grid_h * grid_w
            prepared.append(
                (
                    item,
                    new_height,
                    new_width,
                    padded_height,
                    padded_width,
                    num_patches,
                )
            )
            total_patches += num_patches

        lut = _IDENTITY_LUT if device_normalize else self.normalize_lut
        pixel_values_np = np.empty(
            (total_patches, 3, patch_size, patch_size), dtype=lut.dtype
        )
        out_offset = 0
        for (
            item,
            new_height,
            new_width,
            padded_height,
            padded_width,
            num_patches,
        ) in prepared:
            if item["type"] == "image":
                frames = self.resize_image(item["image"], new_width, new_height)[
                    np.newaxis, ...
                ]
            else:
                video = item["video_chunk"]
                frames = np.empty(
                    (len(video), new_height, new_width, 3), dtype=np.uint8
                )
                for frame_index, frame in enumerate(video):
                    frames[frame_index] = self.resize_image(
                        frame, new_width, new_height
                    )

            with numba_workqueue_threading_layer():
                _write_fused_patches(
                    frames,
                    pixel_values_np,
                    out_offset,
                    new_height,
                    new_width,
                    padded_height,
                    padded_width,
                    patch_size,
                    lut,
                )
            out_offset += num_patches
            # Release this item's resized pixels before preparing the next one.
            del frames

        data = {
            "pixel_values": torch.from_numpy(pixel_values_np),
            "grid_thws": torch.from_numpy(grid_thws_np),
        }
        return BatchFeature(data=data, tensor_type=return_tensors)

    def __repr__(self):
        return f"KimiK25FusedVisionProcessor(media_proc_cfg={self.media_proc_cfg})"

    def to_dict(self) -> dict[str, Any]:
        output = super().to_dict()
        output["media_proc_cfg"] = self.media_proc_cfg
        if "media_processor" in output:
            del output["media_processor"]
        return output

    @classmethod
    def from_dict(cls, config_dict: dict[str, Any], **kwargs):
        config = config_dict.copy()
        media_proc_cfg = config.pop("media_proc_cfg", {})
        return cls(media_proc_cfg=media_proc_cfg, **config, **kwargs)

    def to_json_string(self):
        dictionary = self.to_dict()
        for key, value in dictionary.items():
            if hasattr(value, "tolist"):
                dictionary[key] = value.tolist()
        return json.dumps(dictionary, indent=2, sort_keys=True) + "\n"
