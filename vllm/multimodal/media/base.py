# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import threading
from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Generic, TypeVar, cast

import numpy as np
from PIL import Image

import vllm.envs as envs
from vllm.exceptions import VLLMValidationError
from vllm.utils.math_utils import is_non_negative_number
from vllm.utils.mem_constants import MiB_bytes

_T = TypeVar("_T")


class MediaDecodedBudget:
    """Thread-safe decoded-media byte accumulator for one request."""

    def __init__(self) -> None:
        self.used = 0
        self._reserved = 0
        self._condition = threading.Condition()

    def reserve(self, max_bytes: int) -> int:
        """Reserve decoder capacity, waiting for in-flight decodes if needed."""
        limit = envs.VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES
        if limit <= 0:
            return max_bytes
        max_bytes = max(0, max_bytes)
        with self._condition:
            while True:
                available = limit - self.used - self._reserved
                if available >= max_bytes or self._reserved == 0:
                    if available <= 0:
                        raise ValueError(
                            "Request decoded media exceeds "
                            "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES."
                        )
                    reserved = min(max_bytes, available)
                    self._reserved += reserved
                    return reserved
                self._condition.wait()

    def settle(self, reserved: int, decoded_bytes: int) -> None:
        """Replace a decoder reservation with its actual decoded size."""
        limit = envs.VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES
        if limit <= 0:
            return
        with self._condition:
            self._reserved -= reserved
            try:
                used = self.used + decoded_bytes
                if decoded_bytes > reserved or used > limit:
                    raise ValueError(
                        "Request decoded media exceeds "
                        f"VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES={limit} "
                        f"({used} bytes)."
                    )
                self.used = used
            finally:
                self._condition.notify_all()

    def charge(self, decoded_bytes: int) -> None:
        limit = envs.VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES
        if limit <= 0 or decoded_bytes <= 0:
            return
        with self._condition:
            while (
                self.used + self._reserved + decoded_bytes > limit
                and self._reserved > 0
                and self.used + decoded_bytes <= limit
            ):
                self._condition.wait()
            used = self.used + decoded_bytes
            if used > limit:
                raise ValueError(
                    "Request decoded media exceeds "
                    f"VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES={limit} "
                    f"({used} bytes)."
                )
            self.used = used


def image_channels_first(
    shape: tuple[int, ...], strides: tuple[int, ...], unit: int
) -> bool:
    # A permuted interleaved image has adjacent channels on axis zero.
    return shape[-1] not in (1, 2, 3, 4) or (
        shape[0] in (1, 2, 3, 4) and strides[0] == unit and strides[2] != unit
    )


def get_image_palette(image: Image.Image) -> tuple[str, bytes] | None:
    mode = image.palette.mode if image.palette is not None else None
    if image.mode == "P" and (mode == "RGBA" or "transparency" in image.info):
        # Pillow can retain alpha even beyond the declared palette length.
        swatch = image.crop((0, 0, 256, 1))
        swatch.putdata(range(256))
        swatch.info.pop("transparency", None)
        rgba = swatch.convert("RGBA").tobytes()
        if min(rgba[3::4]) < 255:
            return "RGBA", rgba
    if mode is None:
        return None
    palette = image.getpalette("RGB" if mode == "RGB" else None)
    return (mode, bytes(palette)) if palette else None


@dataclass
class MediaWithBytes(Generic[_T]):
    """Wrapper that couples a media object with its original encoded bytes.

    This ensures the raw bytes and media object remain synchronized,
    preventing cache corruption from in-place modifications.

    The wrapper delegates attribute access to the underlying media object,
    making it behave transparently like the wrapped type (e.g., PIL.Image).

    NOTE: Currently, this wrapper is used only for the image and video
    modalities.
    """

    media: _T
    original_bytes: bytes = field(repr=False)
    io_config: dict[str, Any] | None = None
    """Decode settings that altered the media relative to `original_bytes`
    (e.g. `image_mode` conversion), so they participate in cache hashing."""
    channels_first: bool | None = field(default=None, kw_only=True)
    """Image layout, if known. This does not change the decoded pixel values."""

    def __array__(self, *args, **kwargs) -> np.ndarray:
        """Allow np.array(obj) to return np.array(obj.media)."""
        return np.array(self.media, *args, **kwargs)

    def __iter__(self) -> Iterator[Any]:
        """Allow unpacking obj to unpack obj.media (e.g. video tuples)."""
        return iter(cast(Iterable[Any], self.media))

    def __getitem__(self, index: Any) -> Any:
        """Allow obj[i] to index obj.media (e.g. video tuples)."""
        return cast(Any, self.media)[index]

    def __copy__(self):
        # A shallow copy shares the image and must not restore its palette.
        result = type(self).__new__(type(self))
        result.__dict__.update(self.__dict__)
        return result

    def __getstate__(self):
        state = self.__dict__.copy()
        image = self.media
        if isinstance(image, Image.Image) and image.mode == "P":
            # Pillow serializes only the RGB entries of a palette.
            palette = get_image_palette(image)
            if palette and palette[0] != "RGB":
                state["_native_palette"] = palette
        elif (
            isinstance(image, np.ndarray)
            and image.ndim == 3
            and self.channels_first is None
        ):
            # NumPy may serialize a transposed view as a contiguous array.
            state["channels_first"] = image_channels_first(
                image.shape, image.strides, image.itemsize
            )
        return state

    def __setstate__(self, state: dict[str, Any]):
        palette = state.pop("_native_palette", None)
        self.__dict__.update(state)
        if palette is not None and isinstance(self.media, Image.Image):
            self.media.putpalette(palette[1], rawmode=palette[0])

    def __getattr__(self, name: str):
        """Delegate attribute access to the underlying media object."""
        return getattr(self.media, name)


class MediaIO(ABC, Generic[_T]):
    """Configuration values can be user-provided either by --media-io-kwargs or
    by the runtime API field "media_io_kwargs". Ensure proper validation and
    error handling.
    """

    max_filesize_mb: int | float | None = None

    def __init__(self, *, max_filesize_mb: int | float | None = None) -> None:
        if max_filesize_mb is not None and not is_non_negative_number(max_filesize_mb):
            raise ValueError(
                "max_filesize_mb must be a non-negative number, "
                f"got {max_filesize_mb!r}"
            )
        self.max_filesize_mb = max_filesize_mb

    @classmethod
    def merge_kwargs(
        cls,
        default_kwargs: dict[str, Any] | None,
        runtime_kwargs: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Merge config-level kwargs and request-level kwargs.

        By default this performs a shallow merge where runtime kwargs override
        keys in default kwargs. Subclasses may override to apply modality-
        specific behavior.
        """
        merged = dict(default_kwargs or {})
        if runtime_kwargs:
            merged.update(runtime_kwargs)
        return merged

    def get_max_bytes(self) -> int | None:
        """Return the maximum encoded payload size accepted by this media IO."""
        if self.max_filesize_mb is not None and self.max_filesize_mb > 0:
            return int(self.max_filesize_mb * MiB_bytes)
        return None

    def _validate_encoded_size(self, size: int) -> None:
        max_bytes = self.get_max_bytes()
        if max_bytes is not None and size > max_bytes:
            raise VLLMValidationError(
                "Maximum file size exceeded: "
                f"max_filesize_mb={max_bytes / MiB_bytes:g}",
                parameter="max_filesize_mb",
                value=size / MiB_bytes,
            )

    def _validate_base64_size(self, data: str) -> None:
        if self.get_max_bytes() is None:
            return
        encoded_size = (len(data) * 3) // 4 - data.endswith("=") - data.endswith("==")
        self._validate_encoded_size(encoded_size)

    @abstractmethod
    def load_bytes(self, data: bytes) -> _T:
        raise NotImplementedError

    @abstractmethod
    def load_base64(self, media_type: str, data: str) -> _T:
        """List of media types:
        https://www.iana.org/assignments/media-types/media-types.xhtml
        """
        raise NotImplementedError

    @abstractmethod
    def load_file(self, filepath: Path) -> _T:
        raise NotImplementedError
