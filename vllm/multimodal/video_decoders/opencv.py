# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import atexit
import math
import mmap
import multiprocessing
import os
import sys
import threading
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack
from io import BytesIO
from multiprocessing.connection import Connection
from typing import NamedTuple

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


# Keep small outputs on the existing process pool result queue.
_MIN_SHARED_FRAME_BYTES = 32 * 1024 * 1024


class _FrameLayout(NamedTuple):
    shape: tuple[int, ...]


def _open_frame_fd(size: int) -> int | None:
    if size < _MIN_SHARED_FRAME_BYTES or not hasattr(os, "MFD_ALLOW_SEALING"):
        return None
    try:
        return os.memfd_create("vllm-video", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    except OSError:
        return None


def _seal_frames(fd: int) -> None:
    import fcntl

    # Some standalone CPython builds omit the Linux fcntl constants.
    fcntl.fcntl(
        fd,
        getattr(fcntl, "F_ADD_SEALS", 1033),
        getattr(fcntl, "F_SEAL_WRITE", 8)
        | getattr(fcntl, "F_SEAL_GROW", 4)
        | getattr(fcntl, "F_SEAL_SHRINK", 2),
    )


def _map_frames(fd: int, layout: _FrameLayout, budget: int) -> npt.NDArray:
    shape = layout.shape
    if (
        len(shape) != 4
        or shape[-1] != 3
        or min(shape) <= 0
        or math.prod(shape) != budget
    ):
        raise ValueError("Invalid shared video frame layout")
    if os.fstat(fd).st_size != budget:
        raise ValueError("Incomplete shared video frames")
    # ndarray retains the mapping after the descriptor is closed. Consumers
    # can still modify pixels without writing back to the sealed file.
    if sys.version_info >= (3, 13):
        buf = mmap.mmap(fd, budget, access=mmap.ACCESS_COPY, trackfd=False)
    else:
        buf = mmap.mmap(fd, budget, access=mmap.ACCESS_COPY)
    return np.ndarray(shape, dtype=np.uint8, buffer=buf)


def _decode_with_budget(conn: Connection, fn, /, *args, **kwargs):
    fd = None
    size = 0

    def charge(num_bytes: int) -> None:
        nonlocal fd, size
        size = num_bytes
        conn.send_bytes(str(num_bytes).encode())
        if conn.recv_bytes() == b"fd":
            from multiprocessing.reduction import recv_handle

            fd = recv_handle(conn)
            stack.callback(os.close, fd)

    with (
        conn,
        ExitStack() as stack,
        charging_sampled_frames(SampledFramesCharge(charge)),
    ):
        result = fn(*args, **kwargs)
        if fd is None:
            return result
        frames, *metadata = result
        if (
            frames.dtype == np.uint8
            and frames.flags.c_contiguous
            and frames.ndim == 4
            and frames.shape[-1] == 3
            and frames.nbytes == size
        ):
            try:
                if os.write(fd, memoryview(frames).cast("B")) == frames.nbytes:
                    _seal_frames(fd)
                    return (_FrameLayout(frames.shape), *metadata)
            except OSError:
                pass
        return result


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
        fd = None
        size = 0
        with ExitStack() as stack, parent, worker:
            future = pool.submit(_decode_with_budget, worker, fn, *args, **kwargs)
            # Opening the video can fail before the worker requests a charge.
            while not future.done():
                if parent.poll(0.1):
                    size = int(parent.recv_bytes())
                    charge(size)
                    fd = _open_frame_fd(size)
                    if fd is None:
                        parent.send_bytes(b"")
                    else:
                        from multiprocessing.reduction import send_handle

                        stack.callback(os.close, fd)
                        # The worker has received its endpoint. Release our copy
                        # before send_handle temporarily duplicates the socket.
                        worker.close()
                        parent.send_bytes(b"fd")
                        send_handle(parent, fd, 0)
                    break
            result = future.result()
            if fd is not None and isinstance(result[0], _FrameLayout):
                return (_map_frames(fd, result[0], size), *result[1:])
            return result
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
    source = loader_cls._prepare_source(
        OpenCVVideoBackendMixin.get_video_metadata(data, cap=cap)
    )
    frame_idx = loader_cls.compute_frames_index_to_sample(
        source=source, target=target, **sampling_kwargs
    )
    # OpenCV reads each distinct index once.
    charge_sampled_frames(len(set(frame_idx)), width, height)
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
