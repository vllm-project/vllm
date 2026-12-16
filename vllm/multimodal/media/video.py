# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math
from functools import partial
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pybase64
import torch
from PIL import Image

from vllm import envs
from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.utils.serial_utils import numpy2tensor, tensor2base64
from vllm.utils.sparse_utils import (
    check_sparse_tensor_invariants_threadsafe,
    load_torch_payload,
    safe_to_dense,
)

from ..video import VIDEO_LOADER_REGISTRY, DecodedFrames
from ..video_decoders import (
    SampledFramesCharge,
    charging_sampled_frames,
    incompatible_backend_options,
)
from .base import MediaIO, MediaWithBytes
from .image import MAGIC_NUMPY_PREFIX, ImageMediaIO

logger = init_logger(__name__)


def _frame_to_hwc(frame: MediaWithBytes[Image.Image | torch.Tensor]) -> npt.NDArray:
    """Convert a frame loaded by `ImageMediaIO` to an HWC array."""
    if isinstance(frame.media, torch.Tensor):
        return frame.media.permute(1, 2, 0).numpy()
    return np.asarray(frame)


class VideoMediaIO(MediaIO[MediaWithBytes[tuple[DecodedFrames, dict[str, Any]]]]):
    """Configuration values can be user-provided either by --media-io-kwargs or
    by the runtime API field "media_io_kwargs". Ensure proper validation and
    error handling.

    Use --media-io-kwargs '{"video": {"backend": "torchcodec",
    "device": "cuda"}}' to decode with NVDEC and keep frames on the GPU,
    which pairs with a device-side multi-modal processor
    (--mm-processor-device, EPD encode-only instances).
    """

    @classmethod
    def merge_kwargs(
        cls,
        default_kwargs: dict[str, Any] | None,
        runtime_kwargs: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if runtime_kwargs:
            # Decoder GPU memory is reserved from the startup value.
            runtime_kwargs = dict(runtime_kwargs)
            runtime_kwargs.pop("hw_decoders", None)
            runtime_kwargs.pop("max_width", None)
            runtime_kwargs.pop("max_height", None)
            runtime_kwargs.pop("pool_size", None)
            # Server-side ceilings are startup-only: a request cannot raise them,
            # and a request asking for more than they allow is rejected rather
            # than silently served with fewer frames than it asked for.
            runtime_kwargs.pop("max_num_frames", None)
            runtime_kwargs.pop("max_fps", None)
            cls._reject_above_ceilings(default_kwargs or {}, runtime_kwargs)
            # The decode device determines which device the decoded frames
            # (and thus the processor pipeline) live on; startup-only.
            runtime_kwargs.pop("device", None)

            # Block request-level selection of GPU video backends that
            # were not configured (and VRAM-reserved) at startup.
            for key in ("video_backend", "backend"):
                requested = runtime_kwargs.get(key)
                if requested and VIDEO_LOADER_REGISTRY.backend_requires_gpu(requested):
                    static_val = (default_kwargs or {}).get(key)
                    if static_val != requested:
                        logger.warning_once(
                            "Stripping request-level %s=%r: GPU video "
                            "backend not configured at startup.",
                            key,
                            requested,
                        )
                        runtime_kwargs = {
                            k: v for k, v in runtime_kwargs.items() if k != key
                        }

        merged = super().merge_kwargs(default_kwargs, runtime_kwargs)
        # fps and num_frames interact with each other, so if either is
        # overridden at request time, wipe the other from defaults to
        # avoid unintuitive cross-field interactions.
        if runtime_kwargs:
            if "num_frames" in runtime_kwargs and "fps" not in runtime_kwargs:
                merged.pop("fps", None)
            elif "fps" in runtime_kwargs and "num_frames" not in runtime_kwargs:
                merged.pop("num_frames", None)

            requested_backend = runtime_kwargs.get("backend")
            static_backend = (default_kwargs or {}).get("backend")
            if requested_backend and requested_backend != static_backend:
                for name in incompatible_backend_options(
                    static_backend, requested_backend
                ):
                    merged.pop(name, None)
        return merged

    @staticmethod
    def _reject_above_ceilings(
        default_kwargs: dict[str, Any], runtime_kwargs: dict[str, Any]
    ) -> None:
        """Reject request-level num_frames / fps above the server's ceilings."""
        max_num_frames = default_kwargs.get("max_num_frames")
        num_frames = runtime_kwargs.get("num_frames")
        if (
            max_num_frames is not None
            and num_frames is not None
            and not 0 < num_frames <= max_num_frames
        ):
            raise VLLMValidationError(
                f"Requested video num_frames={num_frames} exceeds the maximum "
                f"of {max_num_frames} frames this server supports "
                "(num_frames <= 0, all frames, is not allowed either).",
                parameter="media_io_kwargs",
            )
        max_fps = default_kwargs.get("max_fps")
        fps = runtime_kwargs.get("fps")
        if max_fps is not None and fps is not None and not 0 < fps <= max_fps:
            raise VLLMValidationError(
                f"Requested video fps={fps} exceeds the maximum of {max_fps} fps "
                "this server supports.",
                parameter="media_io_kwargs",
            )

    def __init__(
        self,
        image_io: ImageMediaIO,
        num_frames: int = 32,
        **kwargs,
    ) -> None:
        super().__init__()

        self.image_io = image_io
        # Server-side ceilings (--media-io-kwargs '{"video": {"max_num_frames":
        # 128, "max_fps": 2}}') are checked against request values in
        # merge_kwargs(); the server's own defaults must respect them too.
        max_num_frames = kwargs.pop("max_num_frames", None)
        max_fps = kwargs.pop("max_fps", None)
        if max_num_frames is not None and not 0 < num_frames <= max_num_frames:
            raise ValueError(
                f"Video num_frames={num_frames} exceeds max_num_frames="
                f"{max_num_frames} in --media-io-kwargs."
            )
        fps = kwargs.get("fps")
        if max_fps is not None and fps is not None and not 0 < fps <= max_fps:
            raise ValueError(
                f"Video fps={fps} exceeds max_fps={max_fps} in --media-io-kwargs."
            )
        self.num_frames = num_frames
        # `kwargs` contains custom arguments from
        # --media-io-kwargs for this modality, merged with
        # per-request runtime media_io_kwargs via merge_kwargs().
        # They can be passed to the underlying
        # media loaders (e.g. custom implementations)
        # for flexible control.

        # Allow per-request override of video backend via kwargs.
        # This enables users to specify a different backend than the
        # global VLLM_VIDEO_LOADER_BACKEND env var, e.g.:
        #   --media-io-kwargs '{"video": {"video_backend": "torchcodec"}}'
        video_loader_backend = (
            kwargs.pop("video_backend", None) or envs.VLLM_VIDEO_LOADER_BACKEND
        )
        self.kwargs = kwargs
        self.video_loader_backend = video_loader_backend
        self.video_loader = VIDEO_LOADER_REGISTRY.load(video_loader_backend)

    def _io_config(
        self, image_io_config: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Decode settings that altered the result relative to the source bytes."""
        config: dict[str, Any] = {
            "video_backend": self.video_loader_backend,
            "num_frames": self.num_frames,
        }
        if self.kwargs:
            config["video_kwargs"] = dict(self.kwargs)
        if image_io_config is not None:
            config["image_io"] = image_io_config
        return config

    def load_bytes(
        self, data: bytes
    ) -> MediaWithBytes[tuple[DecodedFrames, dict[str, Any]]]:
        budget = getattr(self.image_io, "decoded_budget", None)
        # Decoders charge the sampled frames before decoding them, so an
        # oversized sample is rejected before its frames are allocated.
        frames_charge = None if budget is None else SampledFramesCharge(budget.charge)
        with charging_sampled_frames(frames_charge):
            video = self.video_loader.load_bytes(
                data, num_frames=self.num_frames, **self.kwargs
            )
        frames = video[0] if isinstance(video, tuple) else video
        shape = getattr(frames, "shape", None)
        if frames_charge is not None and shape is not None and len(shape) >= 3:
            decoded_bytes = (
                frames.numel() * frames.element_size()
                if isinstance(frames, torch.Tensor)
                else frames.nbytes
            )
            # Charge what the decoder did not charge up front, e.g. a custom
            # loader or frames a loader duplicated after decoding.
            frames_charge(max(0, decoded_bytes - frames_charge.charged_bytes))
        return MediaWithBytes(video, data, self._io_config())

    def load_base64(
        self, media_type: str, data: str
    ) -> MediaWithBytes[tuple[DecodedFrames, dict[str, Any]]]:
        if media_type.lower() == "video/jpeg":
            load_frame = partial(
                self.image_io.load_base64,
                "image/jpeg",
            )

            if self.num_frames > 0:
                frame_parts = data.split(",", self.num_frames)[: self.num_frames]
            elif self.num_frames == 0:
                raise ValueError("num_frames must be greater than 0 or -1")
            else:
                frame_parts = data.split(",")

            hwc_frames = [
                _frame_to_hwc(load_frame(frame_data)) for frame_data in frame_parts
            ]
            budget = getattr(self.image_io, "decoded_budget", None)
            if budget is not None and hwc_frames:
                # np.stack allocates a second copy of every frame while the
                # per-frame arrays are still live. Charge it before that
                # allocation so an oversized sequence is refused first.
                budget.charge(sum(f.nbytes for f in hwc_frames))
            frames = np.stack(hwc_frames)
            total = int(frames.shape[0])
            fps = float(self.kwargs.get("fps", 1))
            if not math.isfinite(fps):
                raise ValueError(f"fps must be a finite number, got {fps}")
            if fps <= 0:
                # Treat fps <= 0 as unset, like a request without fps.
                fps = 1.0

            # validate and extract frames_indices
            frames_indices = self.kwargs.get("frames_indices")
            if frames_indices is not None:
                if not (
                    isinstance(frames_indices, list)
                    and all(isinstance(i, int) for i in frames_indices)
                ):
                    raise ValueError("frames_indices must be a list of integers")
                if len(frames_indices) != total:
                    raise ValueError(
                        f"frames_indices length ({len(frames_indices)}) must "
                        f"match number of frames sent ({total})"
                    )
            else:
                frames_indices = list(range(total))

            # validate and extract total_num_frames
            total_num_frames = self.kwargs.get("total_num_frames", total)
            if not isinstance(total_num_frames, int) or total_num_frames < 1:
                raise ValueError("total_num_frames must be a positive integer")
            if total_num_frames < total:
                raise ValueError(
                    f"total_num_frames ({total_num_frames}) must be >= "
                    f"number of frames sent ({total})"
                )

            # validate and extract duration
            duration = self.kwargs.get("duration")
            if duration is not None:
                if not isinstance(duration, (int, float)) or duration < 0:
                    raise ValueError("duration must be a non-negative number")
            else:
                duration = total_num_frames / fps

            metadata = {
                "total_num_frames": total_num_frames,
                "fps": fps,
                "duration": duration,
                "video_backend": "jpeg_sequence",
                "frames_indices": frames_indices,
                "do_sample_frames": self.kwargs.get("do_sample_frames", False),
            }
            image_io = self.image_io
            return MediaWithBytes(
                (frames, metadata),
                data.encode(),
                self._io_config(
                    {
                        "image_mode": getattr(image_io, "image_mode", None),
                        "image_backend": getattr(image_io, "image_backend", None),
                        "rgba_background_color": getattr(
                            image_io, "rgba_background_color", None
                        ),
                    }
                ),
            )

        return self.load_bytes(pybase64.b64decode(data, validate=True))

    def load_file(
        self, filepath: Path
    ) -> MediaWithBytes[tuple[DecodedFrames, dict[str, Any]]]:
        with filepath.open("rb") as f:
            data = f.read()

        return self.load_bytes(data)

    def encode_base64(
        self,
        media: npt.NDArray,
        *,
        video_format: str = "JPEG",
    ) -> str:
        video = media

        if video_format == "JPEG":
            encode_frame = partial(
                self.image_io.encode_base64,
                image_format=video_format,
            )

            return ",".join(encode_frame(Image.fromarray(frame)) for frame in video)

        msg = "Only JPEG format is supported for now."
        raise NotImplementedError(msg)


class VideoEmbeddingMediaIO(MediaIO[torch.Tensor]):
    """Video embedding MediaIO implementation.

    Configuration values can be user-provided either by --media-io-kwargs or
    by the runtime API field "media_io_kwargs". Ensure proper validation and
    error handling.
    """

    def __init__(self) -> None:
        super().__init__()

    def _load_pickled_torch(self, data: bytes) -> torch.Tensor:
        return load_torch_payload(data, parameter="video_embeds")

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
            return safe_to_dense(tensor, parameter="video_embeds")

    def encode_base64(self, media: torch.Tensor) -> str:
        return tensor2base64(media)
