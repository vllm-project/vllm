# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright 2024 The Qwen team, Alibaba Group and the HuggingFace Inc. team.
# All rights reserved.

"""Native BailingMM2 image processor and processor for Ling VL checkpoints."""

import math
from typing import Any, Unpack

import numpy as np
import regex as re
import torch
from PIL import Image
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F
from transformers import AutoTokenizer, BatchFeature
from transformers.image_processing_utils import BaseImageProcessor
from transformers.image_transforms import (
    convert_to_rgb,
    resize,
    to_channel_dimension_format,
)
from transformers.image_utils import (
    OPENAI_CLIP_MEAN,
    OPENAI_CLIP_STD,
    ChannelDimension,
    ImageInput,
    PILImageResampling,
    get_image_size,
    infer_channel_dimension_format,
    is_scaled_image,
    is_valid_image,
    make_flat_list_of_images,
    to_numpy_array,
    valid_images,
    validate_preprocess_arguments,
)
from transformers.processing_utils import (
    ImagesKwargs,
    ProcessingKwargs,
    ProcessorMixin,
)
from transformers.tokenization_utils_base import PreTokenizedInput, TextInput
from transformers.utils import TensorType, logging

logger = logging.get_logger(__name__)

IMAGE_TOKEN = "<|image_pad|>"
VISION_START_TOKEN = "<|vision_start|>"
VISION_END_TOKEN = "<|vision_end|>"
VIDEO_TOKEN = "<|video_pad|>"
VIDEO_START_TOKEN = "<|video_start|>"
VIDEO_END_TOKEN = "<|video_end|>"


def _make_batched_videos_torch(videos, device="cpu") -> list[torch.Tensor]:
    if (
        isinstance(videos, (list, tuple))
        and isinstance(videos[0], (list, tuple))
        and is_valid_image(videos[0][0])
    ):
        return [
            torch.stack([torch.as_tensor(t, device=device) for t in ts])
            for ts in videos
        ]
    if isinstance(videos, (list, tuple)) and is_valid_image(videos[0]):
        if isinstance(videos[0], Image.Image):
            return torch.as_tensor([videos], device=device)
        if len(videos[0].shape) == 4:
            return [torch.as_tensor(video, device=device) for video in videos]
    elif is_valid_image(videos) and len(videos.shape) == 4:
        return [torch.as_tensor(videos, device=device)]
    raise ValueError(f"Could not make batched video from {videos}")


def _resize_torchvision(image: torch.Tensor, size, resample) -> torch.Tensor:
    interpolation = {
        PILImageResampling.NEAREST: InterpolationMode.NEAREST,
        PILImageResampling.BILINEAR: InterpolationMode.BILINEAR,
        PILImageResampling.BICUBIC: InterpolationMode.BICUBIC,
    }.get(resample, InterpolationMode.BICUBIC)
    return F.resize(image, size=size, interpolation=interpolation)


def _rescale_torchvision(
    image: torch.Tensor, scale: float, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    return (image * scale).to(dtype)


def _normalize_torchvision(image: torch.Tensor, mean, std) -> torch.Tensor:
    return F.normalize(image, mean=mean, std=std)


class BailingMM2ImageProcessorKwargs(ImagesKwargs, total=False):
    min_pixels: int
    max_pixels: int
    patch_size: int
    temporal_patch_size: int
    merge_size: int


def smart_resize(
    height: int,
    width: int,
    factor: int = 32,
    min_pixels: int = 64 * 64,
    max_pixels: int = 16 * 16 * 4 * 1280,
) -> tuple[int, int]:
    if max(height, width) / min(height, width) > 200:
        raise ValueError(
            "absolute aspect ratio must be smaller than 200, got "
            f"{max(height, width) / min(height, width)}"
        )
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


class BailingMM2ImageProcessor(BaseImageProcessor):
    """Image and video processor used by BailingMM2 checkpoints."""

    model_input_names = [
        "pixel_values",
        "image_grid_thw",
        "pixel_values_videos",
        "video_grid_thw",
    ]
    valid_kwargs = BailingMM2ImageProcessorKwargs

    def __init__(
        self,
        do_resize: bool = True,
        size: dict[str, int] | None = None,
        resample: PILImageResampling = PILImageResampling.BICUBIC,
        do_rescale: bool = True,
        rescale_factor: int | float = 1 / 255,
        do_normalize: bool = True,
        image_mean: float | list[float] | None = None,
        image_std: float | list[float] | None = None,
        do_convert_rgb: bool = True,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        patch_size: int = 16,
        temporal_patch_size: int = 2,
        merge_size: int = 2,
        use_interleaved_frame_timestamp: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        if size is None:
            size = {"shortest_edge": 64 * 64, "longest_edge": 32 * 32 * 1280}
        elif "shortest_edge" not in size or "longest_edge" not in size:
            raise ValueError(
                "size must contain 'shortest_edge' and 'longest_edge' keys."
            )
        else:
            size = dict(size)
        if min_pixels is not None:
            size["shortest_edge"] = min_pixels
        if max_pixels is not None:
            size["longest_edge"] = max_pixels
        self.min_pixels = size["shortest_edge"]
        self.max_pixels = size["longest_edge"]
        self.size = size

        self.do_resize = do_resize
        self.resample = resample
        self.do_rescale = do_rescale
        self.rescale_factor = rescale_factor
        self.do_normalize = do_normalize
        self.image_mean = image_mean if image_mean is not None else OPENAI_CLIP_MEAN
        self.image_std = image_std if image_std is not None else OPENAI_CLIP_STD
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.merge_size = merge_size
        self.do_convert_rgb = do_convert_rgb
        self.use_interleaved_frame_timestamp = bool(use_interleaved_frame_timestamp)

    def _preprocess_torch(
        self,
        images: torch.Tensor,
        do_resize: bool | None = None,
        size: dict[str, int] | None = None,
        resample: PILImageResampling | None = None,
        do_rescale: bool | None = None,
        rescale_factor: float | None = None,
        do_normalize: bool | None = None,
        image_mean: float | list[float] | None = None,
        image_std: float | list[float] | None = None,
        patch_size: int | None = None,
        temporal_patch_size: int | None = None,
        merge_size: int | None = None,
        do_convert_rgb: bool | None = None,
        data_format: ChannelDimension | str | None = ChannelDimension.FIRST,
        input_data_format: ChannelDimension | str | None = None,
    ):
        if input_data_format is None:
            input_data_format = infer_channel_dimension_format(images[0])
        height, width = get_image_size(images[0], channel_dim=input_data_format)
        resized_height, resized_width = height, width

        if input_data_format == ChannelDimension.LAST:
            images = images.permute(0, 3, 1, 2)
        if do_resize:
            resized_height, resized_width = smart_resize(
                height,
                width,
                factor=patch_size * merge_size,
                min_pixels=size["shortest_edge"],
                max_pixels=size["longest_edge"],
            )
            images = _resize_torchvision(
                images,
                size=(resized_height, resized_width),
                resample=resample,
            )
        if do_rescale:
            images = _rescale_torchvision(images, scale=rescale_factor)
        if do_normalize:
            images = _normalize_torchvision(images, mean=image_mean, std=image_std)
        if images.shape[0] == 1:
            images = torch.tile(images, (self.temporal_patch_size, 1, 1, 1))
        patches = images
        channel = patches.shape[1]
        grid_t = patches.shape[0] // self.temporal_patch_size
        grid_h, grid_w = resized_height // patch_size, resized_width // patch_size
        patches = patches.reshape(
            grid_t,
            temporal_patch_size,
            channel,
            grid_h // merge_size,
            merge_size,
            patch_size,
            grid_w // merge_size,
            merge_size,
            patch_size,
        )
        patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        flatten_patches = patches.reshape(
            grid_t * grid_h * grid_w,
            channel * temporal_patch_size * patch_size * patch_size,
        )
        return flatten_patches, (grid_t, grid_h, grid_w)

    def _preprocess(
        self,
        images: ImageInput,
        do_resize: bool | None = None,
        size: dict[str, int] | None = None,
        resample: PILImageResampling | None = None,
        do_rescale: bool | None = None,
        rescale_factor: float | None = None,
        do_normalize: bool | None = None,
        image_mean: float | list[float] | None = None,
        image_std: float | list[float] | None = None,
        patch_size: int | None = None,
        temporal_patch_size: int | None = None,
        merge_size: int | None = None,
        do_convert_rgb: bool | None = None,
        data_format: ChannelDimension | str | None = ChannelDimension.FIRST,
        input_data_format: ChannelDimension | str | None = None,
    ):
        images = make_flat_list_of_images(images)
        if do_convert_rgb:
            images = [convert_to_rgb(image) for image in images]
        images = [to_numpy_array(image) for image in images]

        if do_rescale and is_scaled_image(images[0]):
            logger.warning_once(
                "It looks like you are trying to rescale already rescaled images. "
                "If the input images have pixel values between 0 and 1, set "
                "`do_rescale=False` to avoid rescaling them again."
            )
        if input_data_format is None:
            input_data_format = infer_channel_dimension_format(images[0])

        height, width = get_image_size(images[0], channel_dim=input_data_format)
        resized_height, resized_width = height, width
        processed_images = []
        for image in images:
            if do_resize:
                resized_height, resized_width = smart_resize(
                    height,
                    width,
                    factor=patch_size * merge_size,
                    min_pixels=size["shortest_edge"],
                    max_pixels=size["longest_edge"],
                )
                image = resize(
                    image,
                    size=(resized_height, resized_width),
                    resample=resample,
                    input_data_format=input_data_format,
                )
            if do_rescale:
                image = self.rescale(
                    image, scale=rescale_factor, input_data_format=input_data_format
                )
            if do_normalize:
                image = self.normalize(
                    image=image,
                    mean=image_mean,
                    std=image_std,
                    input_data_format=input_data_format,
                )
            image = to_channel_dimension_format(
                image, data_format, input_channel_dim=input_data_format
            )
            processed_images.append(image)

        patches = np.array(processed_images)
        if data_format == ChannelDimension.LAST:
            patches = patches.transpose(0, 3, 1, 2)
        if patches.shape[0] % temporal_patch_size != 0:
            repeats = np.repeat(
                patches[-1][np.newaxis],
                temporal_patch_size - (patches.shape[0] % temporal_patch_size),
                axis=0,
            )
            patches = np.concatenate([patches, repeats], axis=0)
        channel = patches.shape[1]
        grid_t = patches.shape[0] // temporal_patch_size
        grid_h, grid_w = resized_height // patch_size, resized_width // patch_size
        patches = patches.reshape(
            grid_t,
            temporal_patch_size,
            channel,
            grid_h // merge_size,
            merge_size,
            patch_size,
            grid_w // merge_size,
            merge_size,
            patch_size,
        )
        patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
        flatten_patches = patches.reshape(
            grid_t * grid_h * grid_w,
            channel * temporal_patch_size * patch_size * patch_size,
        )
        return flatten_patches, (grid_t, grid_h, grid_w)

    def preprocess(
        self,
        images: ImageInput | None,
        videos: Any = None,
        do_resize: bool | None = None,
        size: dict[str, int] | None = None,
        min_pixels: int | None = None,
        max_pixels: int | None = None,
        resample: PILImageResampling | None = None,
        do_rescale: bool | None = None,
        rescale_factor: float | None = None,
        do_normalize: bool | None = None,
        image_mean: float | list[float] | None = None,
        image_std: float | list[float] | None = None,
        patch_size: int | None = None,
        temporal_patch_size: int | None = None,
        merge_size: int | None = None,
        do_convert_rgb: bool | None = None,
        return_tensors: str | TensorType | None = "pt",
        data_format: ChannelDimension | str | None = ChannelDimension.FIRST,
        input_data_format: ChannelDimension | str | None = None,
        videos_timestamps_seconds: list[list[float]] | None = None,
        device: str = "cpu",
    ) -> BatchFeature:
        min_pixels = min_pixels if min_pixels is not None else self.min_pixels
        max_pixels = max_pixels if max_pixels is not None else self.max_pixels

        if size is not None:
            if "shortest_edge" not in size or "longest_edge" not in size:
                raise ValueError(
                    "size must contain 'shortest_edge' and 'longest_edge' keys."
                )
            min_pixels = size["shortest_edge"]
        elif min_pixels is not None and max_pixels is not None:
            size = {"shortest_edge": min_pixels, "longest_edge": max_pixels}
        else:
            size = {**self.size}

        do_resize = do_resize if do_resize is not None else self.do_resize
        resample = resample if resample is not None else self.resample
        do_rescale = do_rescale if do_rescale is not None else self.do_rescale
        rescale_factor = (
            rescale_factor if rescale_factor is not None else self.rescale_factor
        )
        do_normalize = do_normalize if do_normalize is not None else self.do_normalize
        image_mean = image_mean if image_mean is not None else self.image_mean
        image_std = image_std if image_std is not None else self.image_std
        patch_size = patch_size if patch_size is not None else self.patch_size
        temporal_patch_size = (
            temporal_patch_size
            if temporal_patch_size is not None
            else self.temporal_patch_size
        )
        merge_size = merge_size if merge_size is not None else self.merge_size
        do_convert_rgb = (
            do_convert_rgb if do_convert_rgb is not None else self.do_convert_rgb
        )

        if images is not None:
            images = self.fetch_images(images)
            images = make_flat_list_of_images(images)
        if images is not None and not valid_images(images):
            raise ValueError(
                "Invalid image type. Must be of type PIL.Image.Image, "
                "numpy.ndarray, or torch.Tensor"
            )

        validate_preprocess_arguments(
            rescale_factor=rescale_factor,
            do_normalize=do_normalize,
            image_mean=image_mean,
            image_std=image_std,
            do_resize=do_resize,
            size=size,
            resample=resample,
        )

        data = {}
        if images is not None:
            pixel_values, vision_grid_thws = [], []
            for image in images:
                patches, image_grid_thw = self._preprocess(
                    image,
                    do_resize=do_resize,
                    size=size,
                    resample=resample,
                    do_rescale=do_rescale,
                    rescale_factor=rescale_factor,
                    do_normalize=do_normalize,
                    image_mean=image_mean,
                    image_std=image_std,
                    patch_size=patch_size,
                    temporal_patch_size=temporal_patch_size,
                    merge_size=merge_size,
                    data_format=data_format,
                    do_convert_rgb=do_convert_rgb,
                    input_data_format=input_data_format,
                )
                pixel_values.extend(patches)
                vision_grid_thws.append(image_grid_thw)
            data.update(
                {
                    "pixel_values": np.array(pixel_values),
                    "image_grid_thw": np.array(vision_grid_thws),
                }
            )

        video_timestamps_seconds = []
        if videos is not None:
            videos = _make_batched_videos_torch(videos, device=device)
            pixel_values_videos, vision_grid_thws_videos = [], []
            for video_idx, frames in enumerate(videos):
                patches, video_grid_thw = self._preprocess_torch(
                    frames,
                    do_resize=do_resize,
                    size=size,
                    resample=resample,
                    do_rescale=do_rescale,
                    rescale_factor=rescale_factor,
                    do_normalize=do_normalize,
                    image_mean=image_mean,
                    image_std=image_std,
                    patch_size=patch_size,
                    temporal_patch_size=temporal_patch_size,
                    merge_size=merge_size,
                    data_format=data_format,
                    do_convert_rgb=do_convert_rgb,
                    input_data_format=input_data_format,
                )
                pixel_values_videos.append(patches)
                vision_grid_thws_videos.append(video_grid_thw)

                if videos_timestamps_seconds is not None:
                    cur_video_timestamp_seconds = videos_timestamps_seconds[video_idx]
                    aligned_timestamps_seconds = [
                        (
                            cur_video_timestamp_seconds[itx]
                            + cur_video_timestamp_seconds[
                                itx + self.temporal_patch_size - 1
                            ]
                        )
                        / 2.0
                        for itx in range(
                            0,
                            len(cur_video_timestamp_seconds),
                            self.temporal_patch_size,
                        )
                    ]
                    assert len(aligned_timestamps_seconds) == video_grid_thw[0]
                    video_timestamps_seconds.append(aligned_timestamps_seconds)
            pixel_values_videos = torch.cat(pixel_values_videos, dim=0)
            if device == "cpu":
                pixel_values_videos = pixel_values_videos.cpu().numpy()
            data.update(
                {
                    "pixel_values_videos": pixel_values_videos,
                    "video_grid_thw": np.array(vision_grid_thws_videos),
                }
            )

        batch_feature = BatchFeature(data=data, tensor_type=return_tensors)
        if (
            videos is not None
            and pixel_values_videos is not None
            and video_timestamps_seconds
        ):
            batch_feature["video_timestamps_seconds"] = video_timestamps_seconds
        return batch_feature

    def get_number_of_image_patches(
        self, height: int, width: int, images_kwargs: dict[str, Any] | None = None
    ) -> int:
        images_kwargs = images_kwargs or {}
        min_pixels = images_kwargs.get("min_pixels", self.size["shortest_edge"])
        max_pixels = images_kwargs.get("max_pixels", self.size["longest_edge"])
        patch_size = images_kwargs.get("patch_size", self.patch_size)
        merge_size = images_kwargs.get("merge_size", self.merge_size)
        resized_height, resized_width = smart_resize(
            height,
            width,
            patch_size * merge_size,
            min_pixels=min_pixels,
            max_pixels=max_pixels,
        )
        grid_h, grid_w = resized_height // patch_size, resized_width // patch_size
        return grid_h * grid_w


class BailingMM2ProcessorKwargs(ProcessingKwargs, total=False):
    images_kwargs: BailingMM2ImageProcessorKwargs
    videos_kwargs: BailingMM2ImageProcessorKwargs
    _defaults = {
        "text_kwargs": {"padding": True, "padding_side": "right"},
    }


class BailingMM2Processor(ProcessorMixin):
    attributes = ["image_processor", "tokenizer"]
    valid_processor_kwargs = BailingMM2ProcessorKwargs

    def __init__(
        self,
        image_processor=None,
        tokenizer=None,
        chat_template=None,
        image_token=None,
        video_token=None,
        **kwargs: Unpack[BailingMM2ProcessorKwargs],
    ):
        self.image_token = image_token or self._get_token(
            tokenizer, "image_token", IMAGE_TOKEN
        )
        self.video_token = video_token or self._get_token(
            tokenizer, "video_token", VIDEO_TOKEN
        )
        self.vision_start_token = self._get_token(
            tokenizer, "vision_bos_token", VISION_START_TOKEN
        )
        self.vision_end_token = self._get_token(
            tokenizer, "vision_eos_token", VISION_END_TOKEN
        )
        self.video_start_token = self._get_token(
            tokenizer, "video_bos_token", VIDEO_START_TOKEN
        )
        self.video_end_token = self._get_token(
            tokenizer, "video_eos_token", VIDEO_END_TOKEN
        )
        self.image_token_id = self._get_token_id(
            tokenizer, "image_token_id", self.image_token
        )
        self.video_token_id = self._get_token_id(
            tokenizer, "video_token_id", self.video_token
        )
        if chat_template is None:
            chat_template = getattr(tokenizer, "chat_template", None)
        super().__init__(
            image_processor=image_processor,
            tokenizer=tokenizer,
            chat_template=chat_template,
        )

    @staticmethod
    def _get_token(
        tokenizer, name: str, fallback: str, aliases: tuple[str, ...] = ()
    ) -> str:
        for key in (name, *aliases):
            token = getattr(tokenizer, key, None)
            if isinstance(token, str):
                return token
        extra_special_tokens = getattr(tokenizer, "init_kwargs", {}).get(
            "extra_special_tokens"
        )
        if isinstance(extra_special_tokens, dict):
            for key in (name, *aliases):
                token = extra_special_tokens.get(key)
                if isinstance(token, str):
                    return token
        special_tokens_map = getattr(tokenizer, "special_tokens_map", {})
        if isinstance(special_tokens_map, dict):
            for key in (name, *aliases):
                token = special_tokens_map.get(key)
                if isinstance(token, str):
                    return token
        return fallback

    @staticmethod
    def _get_token_id(
        tokenizer, name: str, token: str, aliases: tuple[str, ...] = ()
    ) -> int:
        for key in (name, *aliases):
            token_id = getattr(tokenizer, key, None)
            if isinstance(token_id, int):
                return token_id
        return tokenizer.convert_tokens_to_ids(token)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        tokenizer = kwargs.pop("tokenizer", None)
        load_kwargs = {
            key: kwargs.pop(key)
            for key in ("revision", "cache_dir", "local_files_only", "token")
            if key in kwargs
        }
        kwargs.pop("trust_remote_code", None)
        kwargs.pop("use_fast", None)
        kwargs.pop("backend", None)
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(
                pretrained_model_name_or_path, trust_remote_code=False, **load_kwargs
            )
        processor_dict, _ = BailingMM2ImageProcessor.get_image_processor_dict(
            pretrained_model_name_or_path, **load_kwargs
        )
        image_kwargs = {
            key: value
            for key, value in processor_dict.items()
            if key not in ("auto_map", "processor_class")
        }
        image_kwargs.update(kwargs.pop("images_kwargs", {}))
        for key, value in kwargs.items():
            if key in BailingMM2ImageProcessorKwargs.__annotations__:
                image_kwargs[key] = value
        return cls(
            image_processor=BailingMM2ImageProcessor(**image_kwargs),
            tokenizer=tokenizer,
            chat_template=getattr(tokenizer, "chat_template", None),
        )

    def __call__(
        self,
        images: ImageInput | None = None,
        videos: Any = None,
        text: TextInput | PreTokenizedInput | list[TextInput] | None = None,
        **kwargs: Unpack[BailingMM2ProcessorKwargs],
    ) -> BatchFeature:
        output_kwargs = self._merge_kwargs(
            BailingMM2ProcessorKwargs,
            tokenizer_init_kwargs=self.tokenizer.init_kwargs,
            **kwargs,
        )
        if isinstance(text, str):
            text = [text]
        elif text is not None and not isinstance(text, list):
            raise ValueError("Invalid input text. Please provide a string or a list")

        wrappers = (
            self.vision_start_token + self.image_token + self.vision_end_token,
            self.video_start_token + self.video_token + self.video_end_token,
            self.vision_start_token + self.video_token + self.vision_end_token,
        )
        pattern = "(" + "|".join(re.escape(token) for token in wrappers) + ")"
        text = [
            "".join(
                part if i % 2 else self.escape_multimodal_tokens(part)
                for i, part in enumerate(re.split(pattern, sample))
            )
            for sample in text
        ]

        image_inputs = {}
        video_inputs = {}
        if images is not None:
            image_inputs = self.image_processor(
                images=images,
                videos=None,
                **output_kwargs["images_kwargs"],
            )
            text = self._expand_image_tokens(text, image_inputs["image_grid_thw"])

        if videos is not None:
            video_metas = [item[1] for item in videos]
            video_contents = [item[0] for item in videos]
            videos_timestamps_seconds = [meta["resmp_ts"] for meta in video_metas]
            video_inputs = self.image_processor(
                images=None,
                videos=video_contents,
                do_resize=False,
                videos_timestamps_seconds=videos_timestamps_seconds,
                **output_kwargs["videos_kwargs"],
            )
            text = self._expand_video_tokens(text, video_inputs)

        output_kwargs["text_kwargs"].pop("padding_side", None)
        text_inputs = self.tokenizer(text, **output_kwargs["text_kwargs"])

        if images is not None or videos is not None:
            input_ids = text_inputs["input_ids"]
            if torch.is_tensor(input_ids):
                mm_token_type_ids = torch.zeros_like(input_ids)
                mm_token_type_ids[input_ids == self.image_token_id] = 1
                mm_token_type_ids[input_ids == self.video_token_id] = 2
            else:
                mm_token_type_ids = [
                    [
                        1
                        if token == self.image_token_id
                        else 2
                        if token == self.video_token_id
                        else 0
                        for token in input_ids_sample
                    ]
                    for input_ids_sample in input_ids
                ]
            text_inputs["mm_token_type_ids"] = mm_token_type_ids

        return BatchFeature(data={**text_inputs, **image_inputs, **video_inputs})

    def escape_multimodal_tokens(self, value):
        if isinstance(value, str):
            tokens = {
                self.image_token,
                self.video_token,
                self.vision_start_token,
                self.vision_end_token,
                self.video_start_token,
                self.video_end_token,
                "<|placeholder|>",
            }
            for token in sorted(tokens, key=len, reverse=True):
                value = value.replace(token, token[:1] + "\\" + token[1:])
            return value
        if isinstance(value, dict):
            media_fields = {
                "image": {"image", "source"},
                "image_url": {"image_url"},
                "video": {"video", "source"},
                "video_url": {"video_url"},
            }.get(
                value.get("type") if isinstance(value.get("type"), str) else None,
                set(),
            )
            return {
                key: item
                if key in media_fields
                else self.escape_multimodal_tokens(item)
                for key, item in value.items()
            }
        if isinstance(value, (list, tuple)):
            return type(value)(self.escape_multimodal_tokens(item) for item in value)
        return value

    def _expand_image_tokens(
        self,
        text: list[TextInput],
        image_grid_thw,
        special_token: str | None = None,
    ):
        special_token = special_token or self.image_token
        placeholder_token = "<|placeholder|>"
        prompt_strings = []
        image_index = 0
        num_query_token = torch.prod(image_grid_thw, dim=1) // 4
        wrapped_special_token = (
            self.vision_start_token + special_token + self.vision_end_token
        )
        for sample in text:
            num_images = sample.count(special_token)
            if num_images > 0:
                for i in range(image_index, num_images + image_index):
                    image_text = int(num_query_token[i].item()) * placeholder_token
                    replacement = (
                        self.vision_start_token
                        + image_text
                        + self.vision_end_token
                        + "\n"
                    )
                    if wrapped_special_token in sample:
                        sample = sample.replace(wrapped_special_token, replacement, 1)
                    else:
                        sample = sample.replace(special_token, replacement, 1)
                sample = sample.replace(placeholder_token, special_token)
            image_index += num_images
            prompt_strings.append(sample)
        return prompt_strings

    def _expand_video_tokens(
        self,
        text: list[TextInput],
        video_inputs: dict,
        special_token: str | None = None,
    ):
        special_token = special_token or self.video_token
        placeholder_token = "<|placeholder|>"
        prompt_strings = []
        video_index = 0
        video_grid_thw = video_inputs["video_grid_thw"]
        video_timestamps_seconds = video_inputs.pop("video_timestamps_seconds")
        use_interleaved_frame_timestamp = self.image_processor.__dict__.get(
            "use_interleaved_frame_timestamp", False
        )
        for sample in text:
            num_video_placeholder = sample.count(special_token)
            if num_video_placeholder > 0:
                for i in range(video_index, num_video_placeholder + video_index):
                    if not use_interleaved_frame_timestamp:
                        num_query_token = torch.prod(video_grid_thw[i]) // 4
                        video_text = int(num_query_token.item()) * placeholder_token
                    else:
                        video_t, video_h, video_w = video_grid_thw[i].tolist()
                        video_text = ""
                        for tix in range(video_t):
                            video_text += (
                                f"<{video_timestamps_seconds[i][tix]:.1f} seconds>"
                                + self.vision_start_token
                                + int(video_h * video_w // 4) * placeholder_token
                                + self.vision_end_token
                            )
                    video_wrapped_special_token = (
                        self.video_start_token + special_token + self.video_end_token
                    )
                    vision_wrapped_special_token = (
                        self.vision_start_token + special_token + self.vision_end_token
                    )
                    if video_wrapped_special_token in sample:
                        replacement = (
                            self.video_start_token + video_text + self.video_end_token
                        )
                        if not use_interleaved_frame_timestamp:
                            replacement += "\n"
                        sample = sample.replace(
                            video_wrapped_special_token, replacement, 1
                        )
                    elif vision_wrapped_special_token in sample:
                        if use_interleaved_frame_timestamp:
                            sample = sample.replace(
                                vision_wrapped_special_token, video_text, 1
                            )
                        else:
                            replacement = (
                                self.vision_start_token
                                + video_text
                                + self.vision_end_token
                                + "\n"
                            )
                            sample = sample.replace(
                                vision_wrapped_special_token, replacement, 1
                            )
                    elif special_token != self.video_token:
                        sample = sample.replace(
                            special_token,
                            self.video_start_token
                            + video_text
                            + self.video_end_token
                            + "\n",
                            1,
                        )
                    else:
                        sample = sample.replace(special_token, video_text, 1)
                sample = sample.replace(placeholder_token, self.video_token)
            video_index += num_video_placeholder
            prompt_strings.append(sample)
        if use_interleaved_frame_timestamp:
            video_grid_thw = torch.repeat_interleave(
                video_grid_thw, video_grid_thw[:, 0], dim=0
            )
            video_grid_thw[:, 0] = 1
            video_inputs["video_grid_thw"] = video_grid_thw
        return prompt_strings

    def batch_decode(self, *args, **kwargs):
        return self.tokenizer.batch_decode(*args, **kwargs)

    def decode(self, *args, **kwargs):
        return self.tokenizer.decode(*args, **kwargs)

    @property
    def model_input_names(self):
        tokenizer_input_names = self.tokenizer.model_input_names
        image_processor_input_names = self.image_processor.model_input_names
        return list(dict.fromkeys(tokenizer_input_names + image_processor_input_names))
