# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native image, video, and combined processors for Mistral Contrastive (Clipstral)."""

from collections.abc import Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoTokenizer
from transformers.feature_extraction_utils import BatchFeature
from transformers.image_processing_utils import BaseImageProcessor
from transformers.image_utils import PILImageResampling  # noqa: F401
from transformers.processing_utils import (
    ImagesKwargs,
    ProcessingKwargs,
    ProcessorMixin,
    VideosKwargs,
)
from transformers.video_processing_utils import BaseVideoProcessor

from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

IMAGE_MEAN: tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073)
IMAGE_STD: tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711)
DEVICE_NORM_SCALE = 128

DEFAULT_PATCH_SIZE = 14
DEFAULT_SPATIAL_MERGE_SIZE = 2
GRID_UNIT = DEFAULT_PATCH_SIZE * DEFAULT_SPATIAL_MERGE_SIZE  # 28

VALID_TRANSFORMS = ("squash", "center_crop", "keep_ratio")
_FIXED_SIZE_TRANSFORMS = frozenset({"squash", "center_crop"})


def compute_keep_ratio_size(
    height: int,
    width: int,
    max_size: int,
    grid_unit: int = GRID_UNIT,
) -> tuple[int, int]:
    """Compute `keep_ratio` target `(new_h, new_w)` matching HF Clipstral.

    Scales the longest side to `max_size`, rounds to nearest integer (>= 1),
    then rounds each side UP to a multiple of `grid_unit`.
    """
    scale = max_size / max(height, width)
    new_h = max(round(height * scale), 1)
    new_w = max(round(width * scale), 1)
    new_h = ((new_h - 1) // grid_unit + 1) * grid_unit
    new_w = ((new_w - 1) // grid_unit + 1) * grid_unit
    return new_h, new_w


def _to_chw_tensor(
    image: Image.Image | np.ndarray | torch.Tensor,
) -> torch.Tensor:
    """Convert image input to `(3, H, W)`, either uint8 or float32 in [0, 1]."""
    if isinstance(image, Image.Image):
        arr = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
        return torch.from_numpy(arr).permute(2, 0, 1)
    if isinstance(image, np.ndarray):
        arr = (
            np.array(image, copy=True)
            if not image.flags.writeable
            else np.ascontiguousarray(image)
        )
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D image array, got shape {arr.shape}")
        if arr.shape[0] == 3 and arr.shape[-1] != 3:
            t = torch.from_numpy(arr)
        elif arr.shape[-1] == 3:
            t = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        elif arr.shape[-1] == 4:
            t = torch.from_numpy(arr[..., :3]).permute(2, 0, 1).contiguous()
        else:
            raise ValueError(
                f"Expected 3-channel RGB image array, got shape {arr.shape}"
            )
        return t if t.dtype == torch.uint8 else t.to(dtype=torch.float32)
    if isinstance(image, torch.Tensor):
        if image.ndim != 3:
            raise ValueError(
                f"Expected 3D image tensor, got shape {tuple(image.shape)}"
            )
        if image.shape[0] == 3:
            t = image
        elif image.shape[-1] == 3:
            t = image.permute(2, 0, 1).contiguous()
        elif image.shape[-1] == 4:
            t = image[..., :3].permute(2, 0, 1).contiguous()
        else:
            raise ValueError(
                f"Expected 3-channel RGB tensor, got shape {tuple(image.shape)}"
            )
        return t if t.dtype == torch.uint8 else t.to(dtype=torch.float32)
    raise TypeError(f"Unsupported image type: {type(image)!r}")


def _resize_chw_tensor(
    img: torch.Tensor,
    new_h: int,
    new_w: int,
    use_cv2_resize: bool,
) -> torch.Tensor:
    """Resize a `(3, H, W)` tensor using cv2 INTER_AREA or bicubic."""
    if use_cv2_resize:
        import cv2

        np_img = img.permute(1, 2, 0).numpy()
        np_img = cv2.resize(np_img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        return torch.from_numpy(np_img).permute(2, 0, 1).contiguous()
    out = F.interpolate(
        img.unsqueeze(0).float(),
        size=(new_h, new_w),
        mode="bicubic",
        align_corners=False,
        antialias=True,
    ).squeeze(0)
    if img.dtype == torch.uint8:
        out = out.round_().clamp_(0, 255).to(torch.uint8)
    return out.contiguous()


def _center_crop_chw(img: torch.Tensor, crop_h: int, crop_w: int) -> torch.Tensor:
    """Center-crop a `(3, H, W)` tensor to `(3, crop_h, crop_w)`."""
    _, h, w = img.shape
    top = int(round((h - crop_h) / 2.0))
    left = int(round((w - crop_w) / 2.0))
    top = max(0, min(top, h - crop_h))
    left = max(0, min(left, w - crop_w))
    return img[:, top : top + crop_h, left : left + crop_w].contiguous()


def transform_image(
    image: Image.Image | np.ndarray | torch.Tensor,
    *,
    transform: str = "keep_ratio",
    size: int = 448,
    use_cv2_resize: bool = True,
    grid_unit: int = GRID_UNIT,
    do_rescale: bool = True,
    do_normalize: bool = True,
) -> torch.Tensor:
    """Apply Clipstral resize + normalization to a `(3, H, W)` image.

    With `do_rescale=False`, resizing happens in float32. If normalization is
    also disabled, pixels are returned as int16 fixed-point values scaled by
    `DEVICE_NORM_SCALE`.
    """
    img = _to_chw_tensor(image)
    if do_rescale and img.dtype == torch.uint8:
        img = img.float().div_(255.0)
    elif not do_rescale and img.dtype != torch.uint8:
        img = img.mul(255.0).round_().clamp_(0, 255)
    elif not do_rescale:
        img = img.float()
    _, h, w = img.shape

    if transform == "keep_ratio":
        new_h, new_w = compute_keep_ratio_size(h, w, size, grid_unit=grid_unit)
        img = _resize_chw_tensor(img, new_h, new_w, use_cv2_resize)
    elif transform == "squash":
        img = _resize_chw_tensor(img, size, size, use_cv2_resize)
    elif transform == "center_crop":
        scale = size / min(h, w)
        img = _resize_chw_tensor(
            img, round(h * scale), round(w * scale), use_cv2_resize
        )
        img = _center_crop_chw(img, size, size)
    else:
        raise ValueError(
            f"Unknown transform {transform!r}; expected one of {VALID_TRANSFORMS}"
        )

    if not do_normalize:
        if not do_rescale:
            return (
                img.mul_(DEVICE_NORM_SCALE)
                .round_()
                .clamp_(0, 255 * DEVICE_NORM_SCALE)
                .to(torch.int16)
            )
        return img
    mean = torch.tensor(IMAGE_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGE_STD).view(3, 1, 1)
    return (img - mean) / std


def _extract_size_int(size: int | Mapping[str, int] | None, default: int) -> int:
    if size is None:
        return default
    if isinstance(size, int):
        return size
    if isinstance(size, Mapping):
        for key in ("longest_edge", "height", "width", "shortest_edge"):
            if key in size and size[key] is not None:
                return int(size[key])
    return default


class MistralContrastiveImageProcessorKwargs(ImagesKwargs, total=False):  # type: ignore[call-arg]
    transform: str
    use_cv2_resize: bool  # unref: ignore[unused-attribute]


class MistralContrastiveImageProcessor(BaseImageProcessor):
    """Image processor matching HF `MistralContrastiveImageProcessor`."""

    model_input_names: ClassVar[list[str]] = ["pixel_values"]
    valid_kwargs = MistralContrastiveImageProcessorKwargs
    do_rescale = True
    do_normalize = True

    def __init__(
        self,
        transform: str = "keep_ratio",
        size: int = 448,
        use_cv2_resize: bool = True,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        size_int = _extract_size_int(size, default=448)
        if transform not in VALID_TRANSFORMS:
            raise ValueError(
                f"Unknown transform {transform!r}; expected one of {VALID_TRANSFORMS}"
            )
        if transform in _FIXED_SIZE_TRANSFORMS and size_int % GRID_UNIT != 0:
            raise ValueError(
                f"{transform} emits {size_int}x{size_int}, which must be a multiple "
                f"of {GRID_UNIT} (patch_size * spatial_merge_size); got size={size_int}"
            )
        self.transform = transform
        self.size = size_int
        self.use_cv2_resize = use_cv2_resize

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        revision = kwargs.get("revision")
        cfg = (
            get_hf_file_to_dict(
                "preprocessor_config.json",
                str(pretrained_model_name_or_path),
                revision=revision,
            )
            or {}
        )
        return cls(
            transform=kwargs.get("transform", cfg.get("transform", "keep_ratio")),
            size=kwargs.get("size", cfg.get("size", 448)),
            use_cv2_resize=kwargs.get(
                "use_cv2_resize", cfg.get("use_cv2_resize", True)
            ),
        )

    def preprocess(
        self,
        images: (
            Image.Image
            | np.ndarray
            | torch.Tensor
            | Sequence[Image.Image | np.ndarray | torch.Tensor]
        ),
        return_tensors: str | None = None,
        transform: str | None = None,
        size: int | Mapping[str, int] | None = None,
        use_cv2_resize: bool | None = None,
        do_rescale: bool | None = None,
        do_normalize: bool | None = None,
        **kwargs: Any,
    ) -> BatchFeature:
        if isinstance(images, Image.Image | np.ndarray):
            if isinstance(images, np.ndarray) and images.ndim == 4:
                image_list: list[Any] = list(images)
            else:
                image_list = [images]
        elif isinstance(images, torch.Tensor):
            if images.ndim == 3:
                image_list = [images]
            elif images.ndim == 4:
                image_list = list(images)
            else:
                raise ValueError(
                    f"Expected 3D or 4D image tensor, got shape {tuple(images.shape)}"
                )
        else:
            image_list = list(images)

        active_transform = self.transform if transform is None else transform
        active_size = _extract_size_int(size, default=self.size)
        active_cv2 = self.use_cv2_resize if use_cv2_resize is None else use_cv2_resize

        pixel_values = [
            transform_image(
                img,
                transform=active_transform,
                size=active_size,
                use_cv2_resize=active_cv2,
                do_rescale=self.do_rescale if do_rescale is None else do_rescale,
                do_normalize=(
                    self.do_normalize if do_normalize is None else do_normalize
                ),
            )
            for img in image_list
        ]

        if active_transform == "keep_ratio" or return_tensors is None:
            return BatchFeature(data={"pixel_values": pixel_values}, tensor_type=None)
        stacked = torch.stack(pixel_values)
        return BatchFeature(data={"pixel_values": stacked}, tensor_type=return_tensors)


class MistralContrastiveVideoProcessorKwargs(VideosKwargs, total=False):  # type: ignore[call-arg]
    transform: str
    use_cv2_resize: bool  # unref: ignore[unused-attribute]


def _normalize_video_frames(video: Any) -> list[Any]:
    """Convert a single video (4D ndarray/tensor or list of frames) to a frame list."""
    if isinstance(video, np.ndarray | torch.Tensor):
        if video.ndim != 4:
            raise ValueError(
                f"Expected 4D video array/tensor, got shape {tuple(video.shape)}"
            )
        return [video[i] for i in range(video.shape[0])]
    if isinstance(video, Sequence):
        return list(video)
    raise TypeError(f"Unsupported video type: {type(video)!r}")


def _normalize_videos_batch(videos: Any) -> list[list[Any]]:
    """Normalize a single video or batch of videos into `list[list[frame]]`."""
    if isinstance(videos, np.ndarray | torch.Tensor):
        if videos.ndim == 4:
            return [_normalize_video_frames(videos)]
        if videos.ndim == 5:
            return [_normalize_video_frames(videos[i]) for i in range(videos.shape[0])]
        raise ValueError(
            f"Expected 4D or 5D video array/tensor, got shape {tuple(videos.shape)}"
        )
    if isinstance(videos, Sequence):
        if len(videos) == 0:
            return []
        first = videos[0]
        if isinstance(first, Image.Image) or (
            isinstance(first, np.ndarray | torch.Tensor) and first.ndim == 3
        ):
            return [list(videos)]
        return [_normalize_video_frames(v) for v in videos]
    raise TypeError(f"Unsupported videos batch type: {type(videos)!r}")


class MistralContrastiveVideoProcessor(BaseVideoProcessor):
    """Video processor matching HF `MistralContrastiveVideoProcessor`."""

    model_input_names = ["videos"]
    valid_kwargs = MistralContrastiveVideoProcessorKwargs
    size = {"longest_edge": 224}
    transform = "keep_ratio"
    use_cv2_resize = True
    do_rescale = True
    do_normalize = True
    do_sample_frames = True
    num_frames = 16
    min_frames = 1
    max_frames = 16

    def __init__(
        self,
        size: int | Mapping[str, int] | None = None,
        transform: str = "keep_ratio",
        use_cv2_resize: bool = True,
        do_sample_frames: bool = True,
        num_frames: int = 16,
        min_frames: int = 1,
        max_frames: int | None = None,
        **kwargs: Any,
    ) -> None:
        size_val = _extract_size_int(size, default=224)
        self.size = {"longest_edge": size_val}
        self.transform = transform
        self.use_cv2_resize = use_cv2_resize
        self.do_sample_frames = do_sample_frames
        self.num_frames = num_frames
        self.min_frames = min_frames
        self.max_frames = num_frames if max_frames is None else max_frames

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        revision = kwargs.get("revision")
        proc_cfg = (
            get_hf_file_to_dict(
                "processor_config.json",
                str(pretrained_model_name_or_path),
                revision=revision,
            )
            or {}
        )
        vp_cfg = proc_cfg.get("video_processor") or {}
        if not vp_cfg:
            vp_cfg = (
                get_hf_file_to_dict(
                    "video_preprocessor_config.json",
                    str(pretrained_model_name_or_path),
                    revision=revision,
                )
                or {}
            )
        num_frames = kwargs.get("num_frames", vp_cfg.get("num_frames", 16))
        return cls(
            size=kwargs.get("size", vp_cfg.get("size", {"longest_edge": 224})),
            transform=kwargs.get("transform", vp_cfg.get("transform", "keep_ratio")),
            use_cv2_resize=kwargs.get(
                "use_cv2_resize", vp_cfg.get("use_cv2_resize", True)
            ),
            do_sample_frames=kwargs.get(
                "do_sample_frames", vp_cfg.get("do_sample_frames", True)
            ),
            num_frames=num_frames,
            min_frames=kwargs.get("min_frames", vp_cfg.get("min_frames", 1)),
            max_frames=kwargs.get("max_frames", vp_cfg.get("max_frames", num_frames)),
        )

    def sample_frame_indices(
        self,
        total_num_frames: int,
        num_frames: int | None = None,
        fps: float | None = None,
        source_fps: float | None = None,
    ) -> np.ndarray:
        """Compute rounded uniform frame indices matching HF Clipstral."""
        if total_num_frames < 1:
            raise ValueError("Video sampling requires at least one frame.")
        if fps is not None and source_fps is not None and source_fps > 0:
            count = max(1, int(round(total_num_frames / source_fps * fps)))
        else:
            count = self.num_frames if num_frames is None else num_frames
        if count < 1:
            raise ValueError("Video sampling requires at least one frame.")
        return np.linspace(0, total_num_frames - 1, count).round().astype(int)

    def __call__(
        self,
        videos: Any,
        *,
        video_metadata: Sequence[Mapping[str, Any] | None]
        | Mapping[str, Any]
        | None = None,
        do_sample_frames: bool | None = None,
        num_frames: int | None = None,
        fps: float | None = None,
        size: int | Mapping[str, int] | None = None,
        transform: str | None = None,
        use_cv2_resize: bool | None = None,
        do_rescale: bool | None = None,
        do_normalize: bool | None = None,
        return_tensors: str | None = None,
        **kwargs: Any,
    ) -> BatchFeature:
        video_list = _normalize_videos_batch(videos)

        if video_metadata is None:
            meta_list: list[Mapping[str, Any] | None] = [None] * len(video_list)
        elif isinstance(video_metadata, Mapping):
            meta_list = [video_metadata]
        else:
            meta_list = list(video_metadata)
            if len(meta_list) < len(video_list):
                meta_list.extend([None] * (len(video_list) - len(meta_list)))

        active_size = _extract_size_int(size, default=_extract_size_int(self.size, 224))
        active_transform = self.transform if transform is None else transform
        active_cv2 = self.use_cv2_resize if use_cv2_resize is None else use_cv2_resize
        active_rescale = self.do_rescale if do_rescale is None else do_rescale
        active_normalize = self.do_normalize if do_normalize is None else do_normalize

        clips: list[torch.Tensor] = []
        for frames, meta in zip(video_list, meta_list):
            if do_sample_frames is not None:
                should_sample = do_sample_frames
            elif meta is not None and "do_sample_frames" in meta:
                should_sample = bool(meta["do_sample_frames"])
            else:
                should_sample = self.do_sample_frames

            if should_sample:
                source_fps = (
                    float(meta["fps"])
                    if meta is not None and meta.get("fps") is not None
                    else None
                )
                indices = self.sample_frame_indices(
                    len(frames),
                    num_frames=num_frames,
                    fps=fps,
                    source_fps=source_fps,
                )
                frames = [frames[int(i)] for i in indices]

            processed_frames = [
                transform_image(
                    frame,
                    transform=active_transform,
                    size=active_size,
                    use_cv2_resize=active_cv2,
                    do_rescale=active_rescale,
                    do_normalize=active_normalize,
                )
                for frame in frames
            ]
            clips.append(torch.stack(processed_frames))

        return BatchFeature(data={"videos": clips}, tensor_type=None)


class MistralContrastiveProcessorKwargs(ProcessingKwargs, total=False):  # type: ignore[call-arg]
    images_kwargs: (  # unref: ignore[unused-attribute]
        MistralContrastiveImageProcessorKwargs
    )
    videos_kwargs: (  # unref: ignore[unused-attribute]
        MistralContrastiveVideoProcessorKwargs
    )


class MistralContrastiveProcessor(ProcessorMixin):
    """Combined text/image/video processor for Mistral Contrastive."""

    attributes = ["image_processor", "tokenizer", "video_processor"]
    image_processor_class = "AutoImageProcessor"
    tokenizer_class = "AutoTokenizer"
    video_processor_class = "AutoVideoProcessor"
    valid_kwargs = MistralContrastiveProcessorKwargs

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        # Bypass ProcessorMixin's dynamic module lookup so this native processor
        # loads cleanly without trust_remote_code across transformers v4 and v5.
        tokenizer = kwargs.pop("tokenizer", None)
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(
                pretrained_model_name_or_path, **kwargs
            )
        image_processor = MistralContrastiveImageProcessor.from_pretrained(
            pretrained_model_name_or_path, **kwargs
        )
        video_processor = MistralContrastiveVideoProcessor.from_pretrained(
            pretrained_model_name_or_path, **kwargs
        )
        return cls(
            image_processor=image_processor,
            tokenizer=tokenizer,
            video_processor=video_processor,
        )

    def __init__(
        self,
        image_processor: MistralContrastiveImageProcessor,
        tokenizer: Any,
        video_processor: MistralContrastiveVideoProcessor,
    ) -> None:
        self.image_processor = image_processor
        self.tokenizer = tokenizer
        self.video_processor = video_processor

    def __call__(
        self,
        text: str | list[str] | None = None,
        images: Any = None,
        videos: Any = None,
        *,
        video_metadata: Any = None,
        return_tensors: str | None = None,
        **kwargs: Any,
    ) -> BatchFeature:
        if text is None and images is None and videos is None:
            raise ValueError("Provide text, images, or videos to encode.")

        inputs = BatchFeature()
        if text is not None:
            text_kwargs = {
                k: v
                for k, v in kwargs.items()
                if k
                in {
                    "padding",
                    "truncation",
                    "max_length",
                    "add_special_tokens",
                    "return_attention_mask",
                }
            }
            if return_tensors is not None:
                text_kwargs["return_tensors"] = return_tensors
            inputs.update(self.tokenizer(text, **text_kwargs))

        if images is not None:
            img_kwargs = {
                k: v
                for k, v in kwargs.items()
                if k
                in {"transform", "size", "use_cv2_resize", "do_rescale", "do_normalize"}
            }
            inputs.update(
                self.image_processor(
                    images, return_tensors=return_tensors, **img_kwargs
                )
            )

        if videos is not None:
            vid_kwargs = {
                k: v
                for k, v in kwargs.items()
                if k
                in {
                    "do_sample_frames",
                    "num_frames",
                    "fps",
                    "transform",
                    "size",
                    "use_cv2_resize",
                    "do_rescale",
                    "do_normalize",
                }
            }
            inputs.update(
                self.video_processor(
                    videos,
                    video_metadata=video_metadata,
                    return_tensors=return_tensors,
                    **vid_kwargs,
                )
            )
            if text is not None and "videos" in inputs:
                inputs["video_pixel_values"] = inputs.pop("videos")

        return inputs
