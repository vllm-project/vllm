# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import atexit
import multiprocessing
import threading
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from io import BytesIO
from multiprocessing.connection import Connection

import numpy as np
import numpy.typing as npt

from vllm import envs
from vllm.logger import init_logger
from vllm.utils.import_utils import PlaceholderModule

from .base import (
    SampledFramesCharge,
    VideoSourceMetadata,
    VideoTargetMetadata,
    charge_sampled_frames,
    charging_sampled_frames,
    check_frame_pixel_limit,
)

try:
    import cv2
    import cv2.videoio_registry as vr
except ImportError:
    cv2 = PlaceholderModule("cv2")
    vr = PlaceholderModule("cv2").placeholder_attr("videoio_registry")

logger = init_logger(__name__)

_DECODE_POOL: ProcessPoolExecutor | None = None
_DECODE_POOL_LOCK = threading.Lock()


def _get_decode_pool() -> ProcessPoolExecutor:
    """Lazy spawn-context pool for OpenCV decode isolation."""
    global _DECODE_POOL
    with _DECODE_POOL_LOCK:
        if _DECODE_POOL is None:
            ctx = multiprocessing.get_context("spawn")
            _DECODE_POOL = ProcessPoolExecutor(
                max_workers=max(1, envs.VLLM_MEDIA_LOADING_THREAD_COUNT),
                mp_context=ctx,
            )
        return _DECODE_POOL


def _reset_decode_pool() -> None:
    global _DECODE_POOL
    with _DECODE_POOL_LOCK:
        if _DECODE_POOL is not None:
            _DECODE_POOL.shutdown(wait=False, cancel_futures=True)
            _DECODE_POOL = None


atexit.register(_reset_decode_pool)


def _decode_with_budget(conn: Connection, fn, /, *args, **kwargs):
    def charge(num_bytes: int) -> None:
        conn.send_bytes(str(num_bytes).encode())
        conn.recv_bytes()  # Wait for the request's budget before allocating frames.

    with conn, charging_sampled_frames(SampledFramesCharge(charge)):
        return fn(*args, **kwargs)


def _run_in_opencv_decode_process(fn, /, *args, **kwargs):
    """Run `fn` in the OpenCV decode process pool.

    A native fault in the child (for example SIGSEGV inside OpenCV/FFmpeg)
    breaks the pool instead of the API server process. Map that to a
    `ValueError` so the request fails closed.
    """
    try:
        pool = _get_decode_pool()
        charge = SampledFramesCharge.current()
        if charge is None:
            return pool.submit(fn, *args, **kwargs).result()

        parent, worker = multiprocessing.Pipe()
        with parent, worker:
            future = pool.submit(_decode_with_budget, worker, fn, *args, **kwargs)
            # Opening the video can fail before the worker requests a charge.
            while not future.done():
                if parent.poll(0.1):
                    charge(int(parent.recv_bytes()))
                    parent.send_bytes(b"")
                    break
        return future.result()
    except BrokenProcessPool as exc:
        _reset_decode_pool()
        raise ValueError(
            "OpenCV video decoder terminated unexpectedly while decoding "
            "the input. The request was rejected to keep the API server "
            "process alive."
        ) from exc


def _decode_opencv_worker(
    loader_cls,
    data: bytes,
    target: VideoTargetMetadata,
    sampling_kwargs: dict,
    *,
    frame_recovery: bool = False,
) -> tuple[npt.NDArray, VideoSourceMetadata, list[int], list[int]]:
    cap = OpenCVVideoBackendMixin.open_video_capture(data)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    check_frame_pixel_limit(width, height)
    cap_at_start = True

    charged_count = 0

    def charge(num_frames: int) -> None:
        nonlocal charged_count
        extra = num_frames - charged_count
        if extra > 0:
            charge_sampled_frames(extra, width, height)
            charged_count = num_frames

    # End-of-stream metadata probes decode the tail again. When sampling reaches
    # the header's last frame, validate with the read instead and only probe on
    # ambiguous timestamps.
    header_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    header_fps = cap.get(cv2.CAP_PROP_FPS)
    if (
        not frame_recovery
        and header_total > 1
        and header_fps > 0
        and _uses_sequential_reader(loader_cls)
    ):
        header_source = loader_cls._prepare_source(
            VideoSourceMetadata(
                header_total,
                header_fps,
                header_total / header_fps,
            )
        )
        frame_idx = loader_cls.compute_frames_index_to_sample(
            source=header_source, target=target, **sampling_kwargs
        )
        if frame_idx and min(frame_idx) >= 0 and max(frame_idx) == header_total - 1:
            try:
                charge(len(set(frame_idx)))
            except ValueError:
                # Header count can overstate visible frames; let metadata decide.
                can_fast_read = False
            else:
                can_fast_read = True
            if can_fast_read:
                cap_at_start = False
                read_result = _read_frames_without_end_seek(
                    cap, frame_idx, header_total, width, height
                )
                if read_result is not None:
                    frames, valid, timestamps = read_result
                    if _frames_on_average_fps_grid(timestamps, header_fps):
                        return frames, header_source, frame_idx, valid

                    checked_source = loader_cls._prepare_source(
                        OpenCVVideoBackendMixin.get_video_metadata(data, cap=cap)
                    )
                    if checked_source.total_frames_num < header_source.total_frames_num:
                        if not cap.set(cv2.CAP_PROP_POS_FRAMES, 0):
                            cap = OpenCVVideoBackendMixin.open_video_capture(data)
                        frame_idx = loader_cls.compute_frames_index_to_sample(
                            source=checked_source, target=target, **sampling_kwargs
                        )
                        charge(len(set(frame_idx)))
                        frames, valid = loader_cls.read_frames(
                            cap,
                            frame_idx,
                            total_frames_num=checked_source.total_frames_num,
                            frame_recovery=False,
                        )
                        return frames, checked_source, frame_idx, valid
                    if checked_source == header_source:
                        return frames, header_source, frame_idx, valid

    return _decode_with_metadata(
        loader_cls,
        data,
        target,
        sampling_kwargs,
        frame_recovery,
        charge,
        cap=cap if cap_at_start else None,
    )


def _uses_sequential_reader(loader_cls) -> bool:
    from vllm.multimodal.video import VideoLoader

    read_frames = getattr(loader_cls.read_frames, "__func__", None)
    return read_frames is VideoLoader.read_frames.__func__


def _frames_on_average_fps_grid(timestamps: Sequence[float], fps: float) -> bool:
    frame_ms = 1000.0 / fps
    tolerance = min(1.0, 0.05 * frame_ms)
    return all(
        abs(timestamp - idx * frame_ms) <= tolerance
        for idx, timestamp in enumerate(timestamps)
    )


def _read_frames_without_end_seek(
    cap: cv2.VideoCapture,
    frame_idx: Sequence[int],
    total_frames: int,
    width: int,
    height: int,
) -> tuple[npt.NDArray, list[int], list[float]] | None:
    frame_idx_set = set(frame_idx)
    frames = np.empty((len(frame_idx_set), height, width, 3), dtype=np.uint8)
    valid_frame_indices: list[int] = []
    timestamps: list[float] = []

    for idx in range(total_frames):
        if not cap.grab():
            return None
        timestamps.append(cap.get(cv2.CAP_PROP_POS_MSEC))
        if idx not in frame_idx_set:
            continue
        ret, frame = cap.retrieve()
        if not ret or frame is None:
            return None
        frames[len(valid_frame_indices)] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        valid_frame_indices.append(idx)

    return frames, valid_frame_indices, timestamps


def _decode_with_metadata(
    loader_cls,
    data: bytes,
    target: VideoTargetMetadata,
    sampling_kwargs: dict,
    frame_recovery: bool,
    charge: Callable[[int], None],
    *,
    cap: cv2.VideoCapture | None = None,
) -> tuple[npt.NDArray, VideoSourceMetadata, list[int], list[int]]:
    if cap is None:
        cap = OpenCVVideoBackendMixin.open_video_capture(data)
    source = loader_cls._prepare_source(
        OpenCVVideoBackendMixin.get_video_metadata(data, cap=cap)
    )
    frame_idx = loader_cls.compute_frames_index_to_sample(
        source=source, target=target, **sampling_kwargs
    )
    charge(len(set(frame_idx)))
    frames, valid = loader_cls.read_frames(
        cap,
        frame_idx,
        total_frames_num=source.total_frames_num,
        frame_recovery=frame_recovery,
    )
    return frames, source, frame_idx, valid


def decode_opencv(
    loader_cls,
    data: bytes,
    target: VideoTargetMetadata,
    sampling_kwargs: dict,
    *,
    frame_recovery: bool = False,
) -> tuple[npt.NDArray, VideoSourceMetadata, list[int], list[int]]:
    """Decode video bytes with OpenCV in an isolated child process.

    OpenCV's FFmpeg IO path can native-fault on malformed containers. Running
    the decode out of process keeps those faults from terminating the API
    server listener.
    """
    return _run_in_opencv_decode_process(
        _decode_opencv_worker,
        loader_cls,
        data,
        target,
        sampling_kwargs,
        frame_recovery=frame_recovery,
    )


class OpenCVVideoBackendMixin:
    @staticmethod
    def get_cv2_video_api():
        api_pref = None
        for backend in vr.getStreamBufferedBackends():
            if not vr.hasBackend(backend):
                continue
            if not vr.isBackendBuiltIn(backend):
                _, abi, api = vr.getStreamBufferedBackendPluginVersion(backend)
                if abi < 1 or (abi == 1 and api < 2):
                    continue
            api_pref = backend
            break
        return api_pref

    @classmethod
    def open_video_capture(cls, data: bytes) -> cv2.VideoCapture:
        backend = cls.get_cv2_video_api()
        cap = cv2.VideoCapture(BytesIO(data), backend, [])
        if not cap.isOpened():
            raise ValueError("Could not open video stream")
        return cap

    @classmethod
    def demux_count_frames(cls, data: bytes) -> int:
        """Count frames with OpenCV's demuxer-only mode."""
        # NOTE: buf must stay referenced until after release().
        # OpenCV's Python stream binding does not safely own the stream object
        buf = BytesIO(data)
        demux_cap = cv2.VideoCapture(
            buf, cls.get_cv2_video_api(), [cv2.CAP_PROP_FORMAT, -1]
        )
        count = 0
        while demux_cap.grab():
            count += 1
        demux_cap.release()
        if count == 0:
            raise ValueError("Could not determine the number of video frames")
        return count

    @staticmethod
    def get_video_metadata(
        data: bytes, *, cap: cv2.VideoCapture | None = None
    ) -> VideoSourceMetadata:
        if cap is None:
            cap = OpenCVVideoBackendMixin.open_video_capture(data)
        total_frames_num = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        if total_frames_num <= 0:
            # Streamed WebM/MKV and raw H.264 miss frame count in headers;
            # We need to use demux frames count for retrieval
            total_frames_num = OpenCVVideoBackendMixin.demux_count_frames(data)
            duration = total_frames_num / original_fps if original_fps > 0 else 0
            return VideoSourceMetadata(total_frames_num, original_fps, duration)
        # CAP_PROP_FRAME_COUNT counts every physical sample in the container,
        # overstating the presentable frames when an mp4 edit list hides the
        # decode lead-in (e.g. a lossless `ffmpeg -ss ... -c copy` trim).
        # Cross-check with an end-of-stream seek: the FFMPEG backend reports
        # the resulting position against the edit-list-aware timeline, which
        # exposes the true frame count without decoding anything. The seek
        # may land mid-stream on corrupt files, so only trust it when the
        # stream really ends there. A one-frame tolerance keeps mere header
        # miscounts from being "corrected".
        if total_frames_num > 1 and cap.set(cv2.CAP_PROP_POS_AVI_RATIO, 1.0):
            visible_frames = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
            at_stream_end = not cap.grab()
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            if at_stream_end and 0 < visible_frames < total_frames_num - 1:
                logger.warning(
                    "Video header claims %d frames but only %d are "
                    "presentable; sampling over the true frame count.",
                    total_frames_num,
                    visible_frames,
                )
                total_frames_num = visible_frames
        duration = total_frames_num / original_fps if original_fps > 0 else 0
        return VideoSourceMetadata(
            total_frames_num=total_frames_num,
            original_fps=original_fps,
            duration=duration,
        )

    @classmethod
    def _can_use_for_recovery(
        cls,
        idx: int,
        failed_frames: list[int],
        next_target_map: dict[int, int],
        total_frames: int,
    ) -> bool:
        """Check if current frame can recover the oldest failed frame."""
        if not failed_frames:
            return False
        oldest_failed = failed_frames[0]
        limit = next_target_map.get(oldest_failed, total_frames)
        return idx < limit

    @classmethod
    def _read_frames_with_recovery(
        cls,
        cap: cv2.VideoCapture,
        frame_indices: list[int],
        total_frames: int,
    ) -> tuple[npt.NDArray, list[int], dict[int, int]]:
        """Read frames with dynamic window forward-scan recovery.

        When a target frame fails to load, the next successfully grabbed
        frame (before the next target frame) will be used to recover it.

        Args:
            cap: OpenCV VideoCapture object
            frame_indices: Sorted list of target frame indices to load
            total_frames: Total number of frames in the video

        Returns:
            Tuple of (frames_array, valid_frame_indices, recovered_map)
            - frames_array: Array of loaded frames
            - valid_frame_indices: List of frame indices that were loaded
            - recovered_map: Dict mapping recovered_idx -> source_idx

        """
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        assert width > 0 and height > 0, (
            f"Invalid video frame size: width={width}, height={height}"
        )

        frame_idx_set = set(frame_indices)
        max_frame_idx = frame_indices[-1] if frame_indices else 0

        # Build map: target_idx -> next_target_idx (for recovery window)
        next_target_map: dict[int, int] = {}
        for k in range(len(frame_indices) - 1):
            next_target_map[frame_indices[k]] = frame_indices[k + 1]
        next_target_map[frame_indices[-1]] = total_frames

        frames_list: list[npt.NDArray] = []
        valid_frame_indices: list[int] = []
        failed_frames_idx: list[int] = []
        recovered_map: dict[int, int] = {}

        i = 0
        for idx in range(max_frame_idx + 1):
            is_target_frame = idx in frame_idx_set

            # Attempt to grab the current frame
            ok = cap.grab()

            if not ok:
                if is_target_frame:
                    logger.debug(
                        "Failed to grab frame %d during video loading.",
                        idx,
                    )
                    failed_frames_idx.append(idx)
                continue

            # Check if we should retrieve: target frame OR can recover a failed one
            can_recover = cls._can_use_for_recovery(
                idx, failed_frames_idx, next_target_map, total_frames
            )

            if is_target_frame or can_recover:
                ret, frame = cap.retrieve()

                if ret and frame is not None and frame.size > 0:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frames_list.append(rgb_frame)
                    valid_frame_indices.append(idx)
                    i += 1

                    if can_recover:
                        recovered_idx = failed_frames_idx.pop(0)
                        recovered_map[recovered_idx] = idx
                        logger.info(
                            "Recovered frame %d using frame %d (delay: %d)",
                            recovered_idx,
                            idx,
                            idx - recovered_idx,
                        )
                elif is_target_frame:
                    logger.debug(
                        "Failed to retrieve frame %d during video loading.",
                        idx,
                    )
                    failed_frames_idx.append(idx)

        # Log any remaining failed frames
        for failed_idx in failed_frames_idx:
            logger.debug(
                "Frame %d could not be recovered (end of video).",
                failed_idx,
            )

        # Stack frames
        if frames_list:
            frames = np.stack(frames_list)
        else:
            frames = np.empty((0, height, width, 3), dtype=np.uint8)

        return frames, valid_frame_indices, recovered_map

    @classmethod
    def _read_frames_no_recovery(
        cls,
        cap,
        frame_indices: set[int],
        max_frame_idx: int,
    ) -> tuple[npt.NDArray, list[int]]:
        num_expected_frames = len(frame_indices)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames = np.empty((num_expected_frames, height, width, 3), dtype=np.uint8)

        i = 0
        valid_frame_indices = []
        for idx in range(max_frame_idx + 1):
            ok = cap.grab()
            if not ok:
                # Frame is broken/unreadable, skip it
                if idx in frame_indices:
                    logger.debug(
                        "Failed to grab frame %d during video loading. "
                        "This frame will be skipped.",
                        idx,
                    )
                continue
            if idx in frame_indices:
                ret, frame = cap.retrieve()
                if ret:
                    frames[i] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    valid_frame_indices.append(idx)
                    i += 1
                else:
                    # retrieve() failed even though grab() succeeded
                    logger.debug(
                        "Failed to retrieve frame %d during video loading. "
                        "This frame will be skipped.",
                        idx,
                    )

        valid_num_frames = len(valid_frame_indices)
        if valid_num_frames < num_expected_frames:
            logger.warning(
                "Video loading completed with %d broken/unreadable frames. "
                "Expected %d frames but only loaded %d frames.",
                num_expected_frames - valid_num_frames,
                num_expected_frames,
                valid_num_frames,
            )

        return frames[:valid_num_frames], valid_frame_indices

    @classmethod
    def read_frames(
        cls,
        cap: cv2.VideoCapture,
        frame_idx: list[int],
        total_frames_num: int,
        *,
        frame_recovery: bool = False,
    ) -> tuple[npt.NDArray, list[int]]:
        if frame_recovery:
            num_frames_to_sample = len(frame_idx)
            frames, valid_frame_indices, recovered_map = cls._read_frames_with_recovery(
                cap, frame_idx, total_frames_num
            )

            if recovered_map:
                logger.info(
                    "Frame recovery: %d frames recovered using forward scan.",
                    len(recovered_map),
                )
        else:
            frame_idx_set = set(frame_idx)
            num_frames_to_sample = len(frame_idx_set)
            frames, valid_frame_indices = cls._read_frames_no_recovery(
                cap, frame_idx_set, max(frame_idx)
            )
        valid_num_frames = len(valid_frame_indices)
        if valid_num_frames < num_frames_to_sample:
            logger.warning(
                "Video loading completed with %d broken/unreadable frames. "
                "Expected to sample %d frames but only loaded %d frames.",
                num_frames_to_sample - valid_num_frames,
                num_frames_to_sample,
                valid_num_frames,
            )
        return frames, valid_frame_indices
