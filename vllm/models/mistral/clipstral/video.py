# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Video loader backend for Clipstral (Mistral Contrastive) models."""

from typing import Any, ClassVar

import numpy as np
import torch

from vllm.multimodal.video import (
    VIDEO_LOADER_REGISTRY,
    DecodedFrames,
    VideoBackend,
    _frame_nbytes,
)
from vllm.multimodal.video_decoders import (
    VideoDecoderBackend,
    VideoSourceMetadata,
    VideoTargetMetadata,
    charge_frame_copies,
    resolve_video_backend_kwargs,
)


@VIDEO_LOADER_REGISTRY.register(
    "mistral_contrastive",
    video_processor=(
        "MistralContrastiveProcessor",
        "MistralContrastiveVideoProcessor",
    ),
)
class MistralContrastiveVideoBackend(VideoBackend):
    """Samples frames with rounded uniform indices matching Clipstral."""

    _DEFAULT_NUM_FRAMES: ClassVar[int] = 16

    @classmethod
    def _get_default_num_frames(cls, **kwargs: Any) -> int:
        proc = kwargs.get("video_processor") or kwargs.get("processor")
        if proc is not None:
            vp = getattr(proc, "video_processor", proc)
            nf = getattr(vp, "num_frames", None)
            if nf is not None:
                return int(nf)
        return cls._DEFAULT_NUM_FRAMES

    @classmethod
    def compute_frames_index_to_sample(
        cls,
        source: VideoSourceMetadata,
        target: VideoTargetMetadata,
        **kwargs: Any,
    ) -> list[int]:
        total_frames = source.total_frames_num
        if total_frames < 1:
            raise ValueError("Video sampling requires at least one frame.")

        min_frames = kwargs.get("min_frames")
        max_frames = kwargs.get("max_frames")
        fps = kwargs.get("fps")
        if fps is None and target.fps > 0:
            fps = target.fps
        if fps is not None and source.original_fps > 0:
            count = max(1, int(round(total_frames / source.original_fps * float(fps))))
            if min_frames is not None:
                count = max(count, int(min_frames))
            if max_frames is not None:
                count = min(count, int(max_frames))
        else:
            num_frames = kwargs.get("num_frames")
            if num_frames is None:
                if target.num_frames > 0:
                    num_frames = target.num_frames
                elif max_frames is not None:
                    num_frames = max_frames
                else:
                    num_frames = cls._get_default_num_frames(**kwargs)
            count = int(num_frames)
            if min_frames is not None:
                count = max(count, int(min_frames))
            if max_frames is not None:
                count = min(count, int(max_frames))
            if count < 1:
                raise ValueError("Video sampling requires at least one frame.")

        return np.linspace(0, total_frames - 1, count).round().astype(int).tolist()

    @classmethod
    def load_bytes(
        cls,
        data: bytes,
        num_frames: int = -1,
        fps: int = -1,
        max_duration: int = 300,
        frame_recovery: bool = False,
        *,
        backend: VideoDecoderBackend = "opencv",
        **kwargs: Any,
    ) -> tuple[DecodedFrames, dict[str, Any]]:
        # VideoMediaIO always passes default num_frames=32. Ignore it so
        # compute_frames_index_to_sample drives sampling from max_frames
        # (forwarded via get_video_frame_limits() from
        # MistralContrastiveVideoProcessor) or fps, matching HF Clipstral's
        # rounded uniform sampling for videos of any length.
        kwargs.pop("num_frames", None)
        frames, metadata = super().load_bytes(
            data,
            num_frames=-1,
            fps=fps,
            max_duration=max_duration,
            frame_recovery=frame_recovery,
            backend=backend,
            **kwargs,
        )

        source = VideoSourceMetadata(
            total_frames_num=metadata["total_num_frames"],
            original_fps=metadata["fps"],
            duration=metadata["duration"],
        )
        target = VideoTargetMetadata(num_frames=-1, fps=fps, max_duration=max_duration)
        sampling_kwargs, _ = resolve_video_backend_kwargs(backend, kwargs)
        requested_indices = cls.compute_frames_index_to_sample(
            source, target, **sampling_kwargs
        )

        valid_frame_indices = metadata.get("frames_indices")
        if valid_frame_indices is not None and requested_indices != valid_frame_indices:
            idx_to_pos = {idx: pos for pos, idx in enumerate(valid_frame_indices)}
            if all(idx in idx_to_pos for idx in requested_indices):
                positions = [idx_to_pos[idx] for idx in requested_indices]
                if len(positions) > len(frames):
                    charge_frame_copies(
                        len(positions) - len(frames), _frame_nbytes(frames)
                    )
                if isinstance(frames, np.ndarray):
                    frames = frames[positions]
                else:
                    frames = frames[torch.tensor(positions, device=frames.device)]
                metadata["frames_indices"] = list(requested_indices)

        return frames, metadata

    @classmethod
    def create_hf_metadata(
        cls,
        source: VideoSourceMetadata,
        valid_frame_indices: list[int],
        video_backend: str,
    ) -> dict[str, Any]:
        meta = super().create_hf_metadata(
            source=source,
            valid_frame_indices=valid_frame_indices,
            video_backend=video_backend,
        )
        meta["do_sample_frames"] = False
        return meta
