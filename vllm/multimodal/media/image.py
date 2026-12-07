# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pybase64
import torch
from PIL import Image

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.utils.import_utils import has_torchcodec_image_decoding
from vllm.utils.serial_utils import numpy2tensor, tensor2base64
from vllm.utils.sparse_utils import (
    check_sparse_tensor_invariants_threadsafe,
    load_torch_payload,
    safe_to_dense,
)

from ..gpu_ipc_memory import get_mm_gpu_ipc_pool
from ..image import (
    NVJPEG_CUDA_CONTEXT_BYTES,
    NVJPEG_GPU_MEMORY_PER_API_SERVER_BYTES,
    can_decode_with_torchcodec,
    convert_image_mode,
    decode_image_torchcodec,
    decode_jpeg_nvjpeg,
    gpu_image_decoding_available,
    jpeg_header_matches,
    jpeg_is_complete,
    normalize_image,
    open_image,
)
from .base import MediaDecodedBudget, MediaIO, MediaWithBytes

logger = init_logger(__name__)

MAGIC_NUMPY_PREFIX = b"\x93NUMPY"  # https://numpy.org/devdocs/reference/generated/numpy.lib.format.html#format-version-1-0

# Image decoding backends selectable via
# `--media-io-kwargs '{"image": {"image_backend": ...}}'`.
IMAGE_BACKENDS = ("pil", "torchcodec")

# GPU memory each media-loading thread may hold for the largest image it decodes
# with nvJPEG, as a multiple of the decoded image's size: the image and nvJPEG's
# working buffers for it, which the thread's decoder keeps afterwards (measured
# on H200).
_NVJPEG_LEASE_MULTIPLIER = 3


def _gpu_decoding_limit_pixels() -> int:
    """The largest number of pixels an image may have to be decoded on the GPU:
    every loading thread may hold `_NVJPEG_LEASE_MULTIPLIER` times the size of
    its largest image at once, within the memory reserved for image decoding
    and the frontend GPU memory budget."""
    reserved = NVJPEG_GPU_MEMORY_PER_API_SERVER_BYTES - NVJPEG_CUDA_CONTEXT_BYTES
    pool = get_mm_gpu_ipc_pool()
    if pool is not None:
        reserved += pool.total_bytes
    return reserved // (
        _NVJPEG_LEASE_MULTIPLIER * 3 * envs.VLLM_MEDIA_LOADING_THREAD_COUNT
    )


class ImageMediaIO(MediaIO[Image.Image | torch.Tensor]):
    """Configuration values can be user-provided either by --media-io-kwargs or
    by the runtime API field "media_io_kwargs". Ensure proper validation and
    error handling.

    Use --media-io-kwargs '{"image": {"image_backend": "torchcodec",
    "device": "cuda"}}' to decode JPEGs with nvJPEG and copy them back to the
    host, where the multi-modal processor runs.
    """

    @classmethod
    def merge_kwargs(
        cls,
        default_kwargs: dict[str, Any] | None,
        runtime_kwargs: dict[str, Any] | None,
    ) -> dict[str, Any]:
        merged = super().merge_kwargs(default_kwargs, runtime_kwargs)
        # The decode device decides whether GPU memory is used, which is
        # reserved when the engine starts, so it is startup-only. It also means
        # nothing to a backend other than torchcodec.
        if (
            "device" in (runtime_kwargs or {})
            or merged.get("image_backend") != "torchcodec"
        ):
            merged.pop("device", None)
        return merged

    def __init__(
        self,
        image_mode: str | None = "RGB",
        *,
        decoded_budget: MediaDecodedBudget | None = None,
        max_filesize_mb: int | float | None = 256,
        **kwargs,
    ) -> None:
        super().__init__(max_filesize_mb=max_filesize_mb)

        # Target mode for loaded images; `None` keeps the original mode
        # (i.e. no conversion, alpha channel is preserved as-is).
        self.image_mode = image_mode
        self.decoded_budget = decoded_budget

        # The torchcodec backend returns CHW uint8 tensors instead of PIL
        # images, for the images it supports.
        backend = kwargs.pop("image_backend", "pil")
        device = kwargs.pop("device", None)
        if backend not in IMAGE_BACKENDS:
            raise ValueError(
                f"Unknown image_backend {backend!r}. "
                f"Available backends: {list(IMAGE_BACKENDS)}"
            )
        device_type = None
        if device is not None:
            if backend != "torchcodec":
                raise ValueError(
                    f"Cannot decode images on {device!r}: only the "
                    "'torchcodec' image backend decodes on the GPU."
                )
            try:
                device_type = torch.device(device).type
            except (RuntimeError, TypeError) as e:
                raise ValueError(f"Invalid image decoding device {device!r}.") from e
            if device_type not in ("cpu", "cuda"):
                raise ValueError(
                    "torchcodec image decoding only supports 'cpu' and 'cuda' "
                    f"devices, got {device!r}."
                )
        if backend == "torchcodec" and not has_torchcodec_image_decoding():
            logger.warning_once(
                "image_backend='torchcodec' requires torchcodec >= 0.16; "
                "falling back to Pillow."
            )
            backend = "pil"
        self.image_backend = backend

        # A CUDA device decodes JPEGs with nvJPEG; other formats always decode
        # on the host.
        self.device = None
        if device_type == "cuda" and backend == "torchcodec":
            if gpu_image_decoding_available():
                self.device = device
            else:
                logger.warning_once(
                    "Images are decoded on the host although 'device' is %s: "
                    "torchcodec cannot decode JPEGs on this GPU, or nvJPEG's "
                    "hardware decoder is available. That decoder returns the "
                    "contents of reused memory for the part of a truncated image "
                    "it cannot decode, so vLLM only decodes images on the GPU "
                    "when it cannot be used. It needs the driver's "
                    "libnvcuvid.so.1, which a container has with the 'video' "
                    "NVIDIA driver capability.",
                    device,
                )

        # `kwargs` contains custom arguments from
        # --media-io-kwargs for this modality, merged with
        # per-request runtime media_io_kwargs via merge_kwargs().
        # They can be passed to the underlying
        # media loaders (e.g. custom implementations)
        # for flexible control.
        self.kwargs = kwargs

        # Extract RGBA background color from kwargs if provided
        # Default to white background for backward compatibility
        rgba_bg = kwargs.get("rgba_background_color", (255, 255, 255))
        # Convert list to tuple for consistency
        if isinstance(rgba_bg, list):
            rgba_bg = tuple(rgba_bg)

        # Validate rgba_background_color format
        if not (
            isinstance(rgba_bg, tuple)
            and len(rgba_bg) == 3
            and all(isinstance(c, int) and 0 <= c <= 255 for c in rgba_bg)
        ):
            raise ValueError(
                "rgba_background_color must be a list or tuple of 3 integers "
                "in the range [0, 255]."
            )
        self.rgba_background_color = rgba_bg

    def _convert_image_mode(
        self, image: Image.Image | MediaWithBytes[Image.Image]
    ) -> Image.Image:
        """Convert image mode with custom background color."""
        if isinstance(image, MediaWithBytes):
            image = image.media
        if self.image_mode is None:
            return image
        return convert_image_mode(image, self.image_mode, self.rgba_background_color)

    def _io_config(self, mode_converted: bool) -> dict[str, Any] | None:
        if not mode_converted:
            return None
        return {
            "image_mode": self.image_mode,
            "rgba_background_color": self.rgba_background_color,
        }

    def _decode_torchcodec(
        self, image: Image.Image, data: bytes
    ) -> torch.Tensor | None:
        """Decode with torchcodec: JPEGs on the GPU when a device is set and
        nothing rules the image out, and everything else on the host."""
        if self.device is None or image.format != "JPEG":
            return decode_image_torchcodec(data)
        if not jpeg_is_complete(data):
            # Leave a truncated image to the host path, which rejects it like
            # Pillow instead of decoding the part that is there.
            return decode_image_torchcodec(data)
        if not jpeg_header_matches(data, image.size):
            return decode_image_torchcodec(data)
        width, height = image.size
        pool = get_mm_gpu_ipc_pool()
        lease_bytes = _NVJPEG_LEASE_MULTIPLIER * width * height * 3
        if width * height > _gpu_decoding_limit_pixels() or (
            pool is not None and lease_bytes > pool.total_bytes
        ):
            # It would not fit in the memory reserved for it, or its lease would
            # exceed the whole frontend budget.
            logger.warning_once(
                "Decoding images larger than %d megapixels on the host: they do "
                "not fit in the GPU memory reserved for image decoding with %d "
                "media-loading threads and a frontend GPU memory budget of %d "
                "bytes. Raise --mm-ipc-gpu-memory-gb to decode them on the GPU.",
                _gpu_decoding_limit_pixels() // 10**6,
                envs.VLLM_MEDIA_LOADING_THREAD_COUNT,
                pool.total_bytes if pool is not None else 0,
            )
            return decode_image_torchcodec(data)
        lease = nullcontext() if pool is None else pool.acquire(lease_bytes)
        with lease:
            return decode_jpeg_nvjpeg(data, self.device, image.size)

    def load_bytes(self, data: bytes) -> MediaWithBytes[Image.Image | torch.Tensor]:
        self._validate_encoded_size(len(data))
        try:
            # Opening only parses the header, so the limits below are checked
            # before any pixel data is decoded.
            image = open_image(BytesIO(data))
            w, h = image.size
            max_pixels = envs.VLLM_MAX_IMAGE_PIXELS
            if max_pixels > 0 and w * h > max_pixels:
                raise ValueError(
                    f"Image dimensions {w}x{h} ({w * h} pixels) exceed "
                    f"the maximum of {max_pixels} pixels. Set "
                    f"VLLM_MAX_IMAGE_PIXELS to increase this limit."
                )
            if self.decoded_budget is not None:
                self.decoded_budget.charge(w * h * 4)
            if (
                self.image_backend == "torchcodec"
                and self.image_mode == "RGB"
                and can_decode_with_torchcodec(image, data)
                and (tensor := self._decode_torchcodec(image, data)) is not None
            ):
                io_config = self._io_config(image.mode != self.image_mode)
                return MediaWithBytes(tensor, data, io_config)
            image = normalize_image(image)
            image.load()
            converted = self._convert_image_mode(image)
        # Pillow raises SyntaxError (not OSError) for broken PNG chunks and
        # RuntimeError for undecodable data, e.g. from the AVIF decoder.
        # RuntimeError also covers NotImplementedError (e.g. BLPFormatError)
        # and RecursionError, which here are caused by the input image too.
        except (
            OSError,
            Image.UnidentifiedImageError,
            SyntaxError,
            RuntimeError,
            Image.DecompressionBombError,
        ) as e:
            raise ValueError(f"Failed to load image: {e}") from e

        return MediaWithBytes(converted, data, self._io_config(converted is not image))

    def load_base64(
        self, media_type: str, data: str
    ) -> MediaWithBytes[Image.Image | torch.Tensor]:
        self._validate_base64_size(data)
        return self.load_bytes(pybase64.b64decode(data, validate=True))

    def load_file(self, filepath: Path) -> MediaWithBytes[Image.Image | torch.Tensor]:
        self._validate_encoded_size(filepath.stat().st_size)
        return self.load_bytes(filepath.read_bytes())

    def encode_base64(
        self,
        media: Image.Image,
        *,
        image_format: str = "PNG",
    ) -> str:
        image = media

        with BytesIO() as buffer:
            image = self._convert_image_mode(image)
            image.save(buffer, image_format)
            data = buffer.getvalue()

        return pybase64.b64encode(data).decode("utf-8")


class ImageEmbeddingMediaIO(MediaIO[torch.Tensor]):
    """Image embedding MediaIO implementation.

    Configuration values can be user-provided either by --media-io-kwargs or
    by the runtime API field "media_io_kwargs". Ensure proper validation and
    error handling.
    """

    def __init__(self) -> None:
        super().__init__()

    def _load_pickled_torch(self, data: bytes) -> torch.Tensor:
        return load_torch_payload(data, parameter="image_embeds")

    def _load_numpy(self, data: bytes) -> torch.Tensor:
        with BytesIO(data) as buffer:
            return numpy2tensor(np.load(buffer))

    def load_bytes(self, data: bytes) -> torch.Tensor:
        if data[:6] == MAGIC_NUMPY_PREFIX:
            return self._load_numpy(data)

        return self._load_pickled_torch(data)

    def load_base64(self, media_type: str, data: str) -> torch.Tensor:
        return self.load_bytes(pybase64.b64decode(data, validate=True))

    def load_file(self, filepath: Path) -> torch.Tensor:
        if filepath.suffix == ".npy":
            return numpy2tensor(np.load(filepath))

        with check_sparse_tensor_invariants_threadsafe():
            tensor = torch.load(filepath, weights_only=True)
            return safe_to_dense(tensor, parameter="image_embeds")

    def encode_base64(self, media: torch.Tensor) -> str:
        return tensor2base64(media)
