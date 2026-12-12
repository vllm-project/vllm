# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""HuggingFace-compatible Molmo3 processor, image processor, and video processor."""

import json
import math
from typing import Any

import numpy as np
import torch
from torchvision.transforms import InterpolationMode
from transformers import AutoTokenizer, BatchFeature
from transformers.image_processing_backends import TorchvisionBackend
from transformers.image_utils import PILImageResampling, SizeDict
from transformers.processing_utils import (
    ImagesKwargs,
    ProcessingKwargs,
    ProcessorMixin,
    Unpack,
    VideosKwargs,
)
from transformers.utils import TensorType, cached_file
from transformers.video_processing_utils import BaseVideoProcessor
from transformers.video_utils import VideoMetadata

IMAGE_PROMPT = "<|image|>"
VIDEO_PROMPT = "<|video|>"
IMAGE_PATCH_TOKEN = "<im_patch>"
IMAGE_LOW_RES_TOKEN = "<im_low>"
IMAGE_START_TOKEN = "<im_start>"
LOW_RES_IMAGE_START_TOKEN = "<low_res_im_start>"
IMAGE_END_TOKEN = "<im_end>"
IMAGE_COL_TOKEN = "<im_col>"
FRAME_START_TOKEN = "<frame_start>"
FRAME_END_TOKEN = "<frame_end>"


def _select_tiling(
    height: float, width: float, tile_size: int, max_crops: int
) -> tuple[int, int]:
    tilings = sorted(
        (
            (i, j)
            for i in range(1, max_crops + 1)
            for j in range(1, max_crops + 1)
            if i * j <= max_crops
        ),
        key=lambda x: (x[0] * x[1], x[0]),
    )
    tilings_arr = np.array(tilings, dtype=np.int32)
    with np.errstate(divide="ignore"):
        scale = np.min(
            (tilings_arr * tile_size).astype(np.float32)
            / np.array([height, width], dtype=np.float32),
            axis=-1,
        )
    if np.all(scale < 1.0):
        chosen = tilings_arr[np.argmax(scale)]
    else:
        chosen = tilings_arr[np.argmin(np.where(scale < 1.0, 1e10, scale))]
    return int(chosen[0]), int(chosen[1])


def _pool_windows(idx: np.ndarray, pool_h: int, pool_w: int) -> np.ndarray:
    h_pad = -idx.shape[0] % pool_h
    w_pad = -idx.shape[1] % pool_w
    idx = np.pad(
        idx,
        [[h_pad // 2, (h_pad + 1) // 2], [w_pad // 2, (w_pad + 1) // 2]],
        constant_values=-1,
    )
    h, w = idx.shape[0] // pool_h, idx.shape[1] // pool_w
    return (
        idx.reshape(h, pool_h, w, pool_w)
        .transpose(0, 2, 1, 3)
        .reshape(h * w, pool_h * pool_w)
    )


def _patchify(crops: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Convert `[N, C, H, W]` crops into `[N, n_patches, patch_size**2 * C]`."""
    n, c, h, w = crops.shape
    gh, gw = h // patch_size, w // patch_size
    x = crops.permute(0, 2, 3, 1).contiguous()
    x = x.view(n, gh, patch_size, gw, patch_size, c)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(n, gh * gw, patch_size * patch_size * c)


def _resize_and_normalize(
    backend: Any,
    tensor: torch.Tensor,
    height: int,
    width: int,
    *,
    do_resize: bool,
    resample: PILImageResampling | InterpolationMode | int | None,
    do_rescale: bool,
    rescale_factor: float,
    do_normalize: bool,
    image_mean: float | list[float] | None,
    image_std: float | list[float] | None,
    uint8_resize: bool,
) -> torch.Tensor:
    if do_resize:
        if not uint8_resize and not tensor.dtype.is_floating_point:
            tensor = tensor.float()
        tensor = backend.resize(
            tensor,
            size=SizeDict(height=height, width=width),
            resample=resample,
            antialias=False,
        )
    return backend.rescale_and_normalize(
        tensor,
        do_rescale,
        rescale_factor,
        do_normalize,
        image_mean,
        image_std,
    )


def _compute_image_layout(
    height: int,
    width: int,
    *,
    crop_h: int,
    crop_w: int,
    patch_size: int,
    overlap_margins: tuple[int, int] | list[int],
    pooling_size: tuple[int, int] | list[int],
    max_crops: int,
) -> dict[str, Any]:
    grid_h, grid_w = crop_h // patch_size, crop_w // patch_size
    n_patches = grid_h * grid_w
    left, right = int(overlap_margins[0]), int(overlap_margins[1])
    pool_h, pool_w = int(pooling_size[0]), int(pooling_size[1])

    margin_px = patch_size * (left + right)
    window_h = (grid_h - left - right) * patch_size
    window_w = (grid_w - left - right) * patch_size
    tiling = _select_tiling(height - margin_px, width - margin_px, window_h, max_crops)

    crops: list[np.ndarray] = []
    for i in range(tiling[0]):
        for j in range(tiling[1]):
            idx = np.arange(n_patches).reshape(grid_h, grid_w) + len(crops) * n_patches
            if i != 0 and left:
                idx[:left, :] = -1
            if j != 0 and left:
                idx[:, :left] = -1
            if i != tiling[0] - 1 and right:
                idx[-right:, :] = -1
            if j != tiling[1] - 1 and right:
                idx[:, -right:] = -1
            crops.append(idx)

    resized_h = tiling[0] * window_h + margin_px
    resized_w = tiling[1] * window_w + margin_px
    mapping = (
        np.stack(crops)
        .reshape(tiling[0], tiling[1], grid_h, grid_w)
        .transpose(0, 2, 1, 3)
        .reshape(-1)
    )
    mapping = mapping[mapping >= 0].reshape(
        resized_h // patch_size, resized_w // patch_size
    )
    mapping = mapping + n_patches

    global_pooling = _pool_windows(
        np.arange(n_patches).reshape(grid_h, grid_w), pool_h, pool_w
    )
    high_pooling = _pool_windows(mapping, pool_h, pool_w)
    token_pooling = np.concatenate([global_pooling, high_pooling], axis=0)

    low_h = math.ceil(grid_h / pool_h)
    low_w = math.ceil(grid_w / pool_w)
    high_h = math.ceil(mapping.shape[0] / pool_h)
    high_w = math.ceil(mapping.shape[1] / pool_w)

    n_crops = 1 + len(crops)
    pos = np.zeros((n_crops, n_patches, 3), dtype=np.int64)
    pos[0, :, 1], pos[0, :, 2] = np.divmod(np.arange(n_patches), grid_w)
    hh, ww = np.indices(mapping.shape)
    flat = mapping.reshape(-1)
    pos[flat // n_patches, flat % n_patches] = np.stack(
        [np.ones_like(flat), hh.reshape(-1), ww.reshape(-1)], axis=-1
    )

    return {
        "tiling": tiling,
        "resized_hw": (resized_h, resized_w),
        "window_hw": (window_h, window_w),
        "token_pooling": token_pooling,
        "position_ids": pos,
        "grid": [low_h, low_w, high_h, high_w],
        "num_crops": n_crops,
    }


def _sample_times(duration: float, max_frames: int, max_fps: float) -> np.ndarray:
    if max_frames / max_fps >= duration:
        times = np.arange(0.0, duration, 1.0 / max_fps)
    else:
        times = np.linspace(
            0.0, duration, num=max_frames, endpoint=False, dtype=np.float64
        )
    return times if len(times) else np.zeros(1, dtype=np.float64)


class Molmo2ImageProcessorKwargs(ImagesKwargs, total=False):  # type: ignore[call-arg]
    max_crops: int
    overlap_margins: list[int] | tuple[int, int]
    patch_size: int
    pooling_size: list[int] | tuple[int, int]
    uint8_resize: bool


class Molmo2ImageProcessor(TorchvisionBackend):
    do_resize = True
    size = {"height": 378, "width": 378}
    resample = PILImageResampling.BILINEAR
    do_rescale = True
    rescale_factor = 1 / 255
    do_normalize = True
    image_mean = [0.5, 0.5, 0.5]
    image_std = [0.5, 0.5, 0.5]
    do_convert_rgb = True
    max_crops = 8
    overlap_margins = [4, 4]
    patch_size = 14
    pooling_size = [2, 2]
    uint8_resize = False
    valid_kwargs = Molmo2ImageProcessorKwargs
    model_input_names = [
        "pixel_values",
        "image_token_pooling",
        "image_position_ids",
        "image_grids",
        "image_num_crops",
    ]

    def __init__(self, **kwargs: Unpack[Molmo2ImageProcessorKwargs]):
        super().__init__(**kwargs)

    def get_image_grid_and_crops(
        self,
        height: int,
        width: int,
        images_kwargs: dict[str, Any] | None = None,
    ) -> tuple[list[int], int]:
        images_kwargs = images_kwargs or {}
        max_crops = images_kwargs.get("max_crops", self.max_crops)
        overlap_margins = images_kwargs.get("overlap_margins", self.overlap_margins)
        patch_size = images_kwargs.get("patch_size", self.patch_size)
        pooling_size = images_kwargs.get("pooling_size", self.pooling_size)
        size = images_kwargs.get("size", self.size)
        crop_h = size.height if isinstance(size, SizeDict) else size["height"]
        crop_w = size.width if isinstance(size, SizeDict) else size["width"]
        layout = _compute_image_layout(
            height,
            width,
            crop_h=crop_h,
            crop_w=crop_w,
            patch_size=patch_size,
            overlap_margins=overlap_margins,
            pooling_size=pooling_size,
            max_crops=max_crops,
        )
        return layout["grid"], layout["num_crops"]

    def preprocess(
        self, images, **kwargs: Unpack[Molmo2ImageProcessorKwargs]
    ) -> BatchFeature:
        return super().preprocess(images, **kwargs)

    def _preprocess(
        self,
        images: list[torch.Tensor],
        do_resize: bool,
        size: SizeDict,
        resample: PILImageResampling | InterpolationMode | int | None,
        do_rescale: bool,
        rescale_factor: float,
        do_normalize: bool,
        image_mean: float | list[float] | None,
        image_std: float | list[float] | None,
        max_crops: int,
        overlap_margins: list[int] | tuple[int, int],
        patch_size: int,
        pooling_size: list[int] | tuple[int, int],
        uint8_resize: bool,
        return_tensors: str | TensorType | None,
        **kwargs,
    ) -> BatchFeature:
        crop_h, crop_w = size.height, size.width
        all_pixels: list[torch.Tensor] = []
        all_pooling: list[np.ndarray] = []
        all_positions: list[np.ndarray] = []
        all_grids: list[list[int]] = []
        all_num_crops: list[int] = []

        for img in images:
            height, width = img.shape[-2:]
            layout = _compute_image_layout(
                height,
                width,
                crop_h=crop_h,
                crop_w=crop_w,
                patch_size=patch_size,
                overlap_margins=overlap_margins,
                pooling_size=pooling_size,
                max_crops=max_crops,
            )
            global_crop = _resize_and_normalize(
                self,
                img,
                crop_h,
                crop_w,
                do_resize=do_resize,
                resample=resample,
                do_rescale=do_rescale,
                rescale_factor=rescale_factor,
                do_normalize=do_normalize,
                image_mean=image_mean,
                image_std=image_std,
                uint8_resize=uint8_resize,
            )
            resized_h, resized_w = layout["resized_hw"]
            src = _resize_and_normalize(
                self,
                img,
                resized_h,
                resized_w,
                do_resize=do_resize,
                resample=resample,
                do_rescale=do_rescale,
                rescale_factor=rescale_factor,
                do_normalize=do_normalize,
                image_mean=image_mean,
                image_std=image_std,
                uint8_resize=uint8_resize,
            )
            window_h, window_w = layout["window_hw"]
            tiling_h, tiling_w = layout["tiling"]
            crops = [global_crop]
            for i in range(tiling_h):
                y0 = i * window_h
                for j in range(tiling_w):
                    x0 = j * window_w
                    crops.append(src[:, y0 : y0 + crop_h, x0 : x0 + crop_w])

            all_pixels.append(_patchify(torch.stack(crops, dim=0), patch_size))
            all_pooling.append(layout["token_pooling"])
            all_positions.append(layout["position_ids"])
            all_grids.append(layout["grid"])
            all_num_crops.append(layout["num_crops"])

        data = {
            "pixel_values": torch.cat(all_pixels, dim=0),
            "image_token_pooling": torch.from_numpy(
                np.concatenate(all_pooling, axis=0)
            ),
            "image_position_ids": torch.from_numpy(
                np.concatenate(all_positions, axis=0)
            ),
            "image_grids": torch.tensor(all_grids, dtype=torch.long),
            "image_num_crops": torch.tensor(all_num_crops, dtype=torch.long),
        }
        return BatchFeature(data=data, tensor_type=return_tensors)


class Molmo3VideoProcessorKwargs(VideosKwargs, total=False):  # type: ignore[call-arg]
    max_fps: float
    max_frames: int
    patch_size: int
    pooling_size: list[int] | tuple[int, int]
    uint8_resize: bool


class Molmo3VideoProcessor(BaseVideoProcessor):
    do_resize = True
    size = {"height": 378, "width": 378}
    resample = PILImageResampling.BILINEAR
    do_rescale = True
    rescale_factor = 1 / 255
    do_normalize = True
    image_mean = [0.5, 0.5, 0.5]
    image_std = [0.5, 0.5, 0.5]
    do_convert_rgb = True
    do_sample_frames = True
    num_frames = 128
    max_fps = 2.0
    patch_size = 14
    pooling_size = [3, 3]
    return_metadata = False
    uint8_resize = False
    valid_kwargs = Molmo3VideoProcessorKwargs
    model_input_names = [
        "pixel_values",
        "image_token_pooling",
        "image_position_ids",
        "image_grids",
        "image_num_crops",
    ]

    def __init__(self, **kwargs: Unpack[Molmo3VideoProcessorKwargs]):
        super().__init__(**kwargs)

    def sample_frames(
        self,
        metadata: VideoMetadata,
        num_frames: int | None = None,
        fps: int | float | None = None,
        max_fps: float | None = None,
        max_frames: int | None = None,
        **kwargs,
    ) -> np.ndarray:
        target_frames = (
            max_frames
            if max_frames is not None
            else (num_frames if num_frames is not None else self.num_frames)
        )
        target_fps = (
            max_fps
            if max_fps is not None
            else (float(fps) if fps is not None else self.max_fps)
        )
        total_frames = int(metadata.total_num_frames)
        video_fps = float(metadata.fps) if metadata.fps else 1.0
        duration = (
            float(metadata.duration)
            if metadata.duration is not None
            else total_frames / video_fps
        )
        times = _sample_times(duration, int(target_frames), float(target_fps))
        return np.minimum(np.round(times * video_fps).astype(int), total_frames - 1)

    def _preprocess(
        self,
        videos: list[torch.Tensor],
        do_resize: bool,
        size: SizeDict,
        resample: PILImageResampling | InterpolationMode | int | None,
        do_rescale: bool,
        rescale_factor: float,
        do_normalize: bool,
        image_mean: float | list[float] | None,
        image_std: float | list[float] | None,
        patch_size: int,
        pooling_size: list[int] | tuple[int, int],
        uint8_resize: bool,
        return_tensors: str | TensorType | None,
        **kwargs,
    ) -> BatchFeature:
        crop_h, crop_w = size.height, size.width
        grid_h, grid_w = crop_h // patch_size, crop_w // patch_size
        n_patches = grid_h * grid_w
        pool_h, pool_w = int(pooling_size[0]), int(pooling_size[1])
        pooled_h = math.ceil(grid_h / pool_h)
        pooled_w = math.ceil(grid_w / pool_w)
        base_pooling = _pool_windows(
            np.arange(n_patches).reshape(grid_h, grid_w), pool_h, pool_w
        )

        all_pixels: list[torch.Tensor] = []
        all_pooling: list[np.ndarray] = []
        all_positions: list[np.ndarray] = []
        all_grids: list[list[int]] = []
        all_num_crops: list[int] = []

        for video in videos:
            num_frames = video.shape[0]
            frames = _resize_and_normalize(
                self,
                video,
                crop_h,
                crop_w,
                do_resize=do_resize,
                resample=resample,
                do_rescale=do_rescale,
                rescale_factor=rescale_factor,
                do_normalize=do_normalize,
                image_mean=image_mean,
                image_std=image_std,
                uint8_resize=uint8_resize,
            )
            all_pixels.append(_patchify(frames, patch_size))
            frame_poolings = [
                np.where(base_pooling >= 0, base_pooling + i * n_patches, -1)
                for i in range(num_frames)
            ]
            all_pooling.append(np.concatenate(frame_poolings, axis=0))
            pos = np.stack(np.indices((num_frames, grid_h, grid_w)), axis=-1).reshape(
                num_frames, n_patches, 3
            )
            all_positions.append(pos.astype(np.int64, copy=False))
            all_grids.append([num_frames * pooled_h, pooled_w, 0, 0])
            all_num_crops.append(num_frames)

        data = {
            "pixel_values": torch.cat(all_pixels, dim=0),
            "image_token_pooling": torch.from_numpy(
                np.concatenate(all_pooling, axis=0)
            ),
            "image_position_ids": torch.from_numpy(
                np.concatenate(all_positions, axis=0)
            ),
            "image_grids": torch.tensor(all_grids, dtype=torch.long),
            "image_num_crops": torch.tensor(all_num_crops, dtype=torch.long),
        }
        return BatchFeature(data=data, tensor_type=return_tensors)


class Molmo3ProcessorKwargs(ProcessingKwargs, total=False):  # type: ignore[call-arg]
    images_kwargs: Molmo2ImageProcessorKwargs
    videos_kwargs: Molmo3VideoProcessorKwargs
    _defaults = {
        "text_kwargs": {
            "padding": False,
            "return_token_type_ids": False,
        },
        "videos_kwargs": {
            "return_metadata": False,
        },
    }


class Molmo3Processor(ProcessorMixin):
    attributes = ["image_processor", "tokenizer", "video_processor"]
    image_processor_class = "AutoImageProcessor"
    tokenizer_class = "AutoTokenizer"
    video_processor_class = "AutoVideoProcessor"

    def __init__(
        self,
        image_processor=None,
        tokenizer=None,
        video_processor=None,
        chat_template: str | None = None,
        subpatch_location_size: int = 4,
        **kwargs,
    ):
        self.subpatch_location_size = subpatch_location_size
        self.image_token = getattr(tokenizer, "image_token", None) or IMAGE_PROMPT
        self.video_token = getattr(tokenizer, "video_token", None) or VIDEO_PROMPT
        self.image_patch_token = (
            getattr(tokenizer, "image_patch_token", None) or IMAGE_PATCH_TOKEN
        )
        self.image_low_res_token = (
            getattr(tokenizer, "image_low_res_token", None) or IMAGE_LOW_RES_TOKEN
        )
        self.image_start_token = (
            getattr(tokenizer, "image_start_token", None) or IMAGE_START_TOKEN
        )
        self.low_res_image_start_token = (
            getattr(tokenizer, "low_res_image_start_token", None)
            or LOW_RES_IMAGE_START_TOKEN
        )
        self.image_end_token = (
            getattr(tokenizer, "image_end_token", None) or IMAGE_END_TOKEN
        )
        self.image_col_token = (
            getattr(tokenizer, "image_col_token", None) or IMAGE_COL_TOKEN
        )
        self.frame_start_token = (
            getattr(tokenizer, "frame_start_token", None) or FRAME_START_TOKEN
        )
        self.frame_end_token = (
            getattr(tokenizer, "frame_end_token", None) or FRAME_END_TOKEN
        )
        if tokenizer is not None:
            self.image_token_id = tokenizer.convert_tokens_to_ids(self.image_token)
            self.video_token_id = tokenizer.convert_tokens_to_ids(self.video_token)
        super().__init__(
            image_processor, tokenizer, video_processor, chat_template=chat_template
        )

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        tokenizer = kwargs.pop("tokenizer", None)
        hub_keys = (
            "cache_dir",
            "force_download",
            "local_files_only",
            "token",
            "revision",
            "subfolder",
        )
        hub_kwargs = {k: kwargs.pop(k) for k in hub_keys if k in kwargs}

        proc_cfg: dict[str, Any] = {}
        config_path = cached_file(
            pretrained_model_name_or_path,
            "processor_config.json",
            _raise_exceptions_for_missing_entries=False,
            **hub_kwargs,
        )
        if config_path is not None:
            with open(config_path, encoding="utf-8") as f:
                proc_cfg = json.load(f)

        chat_template = kwargs.pop("chat_template", None)
        if chat_template is None:
            template_path = cached_file(
                pretrained_model_name_or_path,
                "chat_template.jinja",
                _raise_exceptions_for_missing_entries=False,
                **hub_kwargs,
            )
            if template_path is not None:
                with open(template_path, encoding="utf-8") as f:
                    chat_template = f.read()

        image_cfg = dict(proc_cfg.get("image_processor", {}))
        image_cfg.pop("image_processor_type", None)
        video_cfg = dict(proc_cfg.get("video_processor", {}))
        video_cfg.pop("video_processor_type", None)

        if "max_crops" in kwargs:
            image_cfg["max_crops"] = kwargs.pop("max_crops")
        if "max_frames" in kwargs:
            video_cfg["num_frames"] = kwargs.pop("max_frames")
        if "num_frames" in kwargs:
            video_cfg["num_frames"] = kwargs.pop("num_frames")
        if "max_fps" in kwargs:
            video_cfg["max_fps"] = kwargs.pop("max_fps")
        if "uint8_resize" in kwargs:
            val = kwargs.pop("uint8_resize")
            image_cfg["uint8_resize"] = val
            video_cfg["uint8_resize"] = val

        subpatch_location_size = kwargs.pop(
            "subpatch_location_size", proc_cfg.get("subpatch_location_size", 4)
        )

        image_processor = Molmo2ImageProcessor(**image_cfg)
        video_processor = Molmo3VideoProcessor(**video_cfg)

        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(
                pretrained_model_name_or_path, **hub_kwargs, **kwargs
            )
        if chat_template is None:
            chat_template = getattr(tokenizer, "chat_template", None)

        return cls(
            image_processor=image_processor,
            tokenizer=tokenizer,
            video_processor=video_processor,
            chat_template=chat_template,
            subpatch_location_size=subpatch_location_size,
        )

    def _expand_image_tokens(self, grid: list[int]) -> str:
        low_h, low_w, high_h, high_w = grid
        return (
            self.low_res_image_start_token
            + self.image_low_res_token * (low_h * low_w)
            + self.image_end_token
            + self.image_start_token
            + (self.image_patch_token * high_w + self.image_col_token) * high_h
            + self.image_end_token
        )

    def _expand_video_tokens(
        self, timestamps: list[float], tokens_per_frame: int
    ) -> str:
        per_frame = self.image_patch_token * tokens_per_frame
        frames_str = "".join(
            f"{' ' if i else ''}{t:.1f} " + per_frame for i, t in enumerate(timestamps)
        )
        return self.frame_start_token + frames_str + self.frame_end_token

    def __call__(
        self,
        images=None,
        text=None,
        videos=None,
        **kwargs: Unpack[Molmo3ProcessorKwargs],
    ) -> BatchFeature:
        if isinstance(images, list) and len(images) == 0:
            images = None
        if isinstance(videos, list) and len(videos) == 0:
            videos = None
        if images is not None and videos is not None:
            raise ValueError(
                "Molmo3Processor does not support both images and videos "
                "in the same request."
            )

        output_kwargs = self._merge_kwargs(
            Molmo3ProcessorKwargs,
            tokenizer_init_kwargs=self.tokenizer.init_kwargs,
            **kwargs,
        )
        text_kwargs = output_kwargs["text_kwargs"]
        return_tensors = text_kwargs.pop("return_tensors", None)

        texts: list[str] | None
        if text is None:
            texts = None
        elif isinstance(text, str):
            texts = [text]
        else:
            texts = list(text)

        visual_inputs: dict[str, Any] = {}
        if images is not None:
            images_kwargs = dict(output_kwargs["images_kwargs"])
            images_kwargs["return_tensors"] = "pt"
            image_inputs = self.image_processor(images=images, **images_kwargs)
            image_grids = image_inputs["image_grids"]
            image_num_crops = image_inputs["image_num_crops"]
            image_position_ids = image_inputs["image_position_ids"]

            if texts is not None:
                img_idx = 0
                crop_cursor = 0
                for p_idx, prompt in enumerate(texts):
                    img_in_prompt = 0
                    while self.image_token in prompt:
                        if img_idx >= len(image_grids):
                            raise ValueError(
                                "More image placeholders in text than images provided."
                            )
                        n_crops = int(image_num_crops[img_idx])
                        if img_in_prompt > 0:
                            image_position_ids[
                                crop_cursor : crop_cursor + n_crops, :, 0
                            ] += 2 * img_in_prompt
                        replacement = self._expand_image_tokens(
                            image_grids[img_idx].tolist()
                        )
                        prompt = prompt.replace(self.image_token, replacement, 1)
                        crop_cursor += n_crops
                        img_idx += 1
                        img_in_prompt += 1
                    texts[p_idx] = prompt
            visual_inputs = dict(image_inputs)

        if videos is not None:
            videos_kwargs = dict(output_kwargs["videos_kwargs"])
            want_metadata = bool(videos_kwargs.get("return_metadata", False))
            videos_kwargs["return_metadata"] = True
            videos_kwargs["return_tensors"] = "pt"
            video_inputs = self.video_processor(videos=videos, **videos_kwargs)
            video_metadata = video_inputs.pop("video_metadata", None)
            if want_metadata and video_metadata is not None:
                video_inputs["video_metadata"] = video_metadata

            video_grids = video_inputs["image_grids"]
            video_num_crops = video_inputs["image_num_crops"]
            if texts is not None:
                vid_idx = 0
                for p_idx, prompt in enumerate(texts):
                    while self.video_token in prompt:
                        if vid_idx >= len(video_grids):
                            raise ValueError(
                                "More video placeholders in text than videos provided."
                            )
                        n_frames = int(video_num_crops[vid_idx])
                        rows, cols = video_grids[vid_idx, :2].tolist()
                        tokens_per_frame = (rows // n_frames) * cols
                        meta = (
                            video_metadata[vid_idx]
                            if video_metadata is not None
                            and vid_idx < len(video_metadata)
                            else None
                        )
                        if (
                            meta is not None
                            and meta.frames_indices is not None
                            and meta.fps
                        ):
                            timestamps = [
                                float(idx) / float(meta.fps)
                                for idx in meta.frames_indices
                            ]
                        else:
                            timestamps = [float(i) for i in range(n_frames)]
                        replacement = self._expand_video_tokens(
                            timestamps, tokens_per_frame
                        )
                        prompt = prompt.replace(self.video_token, replacement, 1)
                        vid_idx += 1
                    texts[p_idx] = prompt
            visual_inputs = dict(video_inputs)

        data: dict[str, Any] = {}
        if texts is not None:
            text_inputs = self.tokenizer(texts, **text_kwargs)
            data.update(text_inputs)
        data.update(visual_inputs)
        return BatchFeature(data=data, tensor_type=return_tensors)


__all__ = [
    "Molmo2ImageProcessor",
    "Molmo2ImageProcessorKwargs",
    "Molmo3Processor",
    "Molmo3ProcessorKwargs",
    "Molmo3VideoProcessor",
    "Molmo3VideoProcessorKwargs",
]
