# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import io
import threading
import warnings
from contextlib import contextmanager, suppress
from functools import lru_cache
from typing import Any, ClassVar, NamedTuple

import numpy as np
import numpy.typing as npt

from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.utils.mem_constants import MiB_bytes

from .base import (
    VideoSourceMetadata,
    VideoTargetMetadata,
    charge_sampled_frames,
    check_frame_pixel_limit,
)

logger = init_logger(__name__)

# SimpleDecoder warns about every source buffer over 8 MiB that it copies into
# native memory; decoding from that copy is intended here.
warnings.filterwarnings(
    "ignore", message="SimpleDecoder: in-memory buffer", category=UserWarning
)


def decode_pynvvideocodec(
    loader_cls,
    data: bytes,
    target: VideoTargetMetadata,
    sampling_kwargs: dict,
    *,
    hw_decoders: int | None = None,
    max_width: int | None = None,
    max_height: int | None = None,
    keyframe_sampling: str | None = None,
) -> tuple[npt.NDArray, VideoSourceMetadata, list[int], list[int]]:
    max_width, max_height = validate_pynvvideocodec_max_dimensions(
        max_width, max_height
    )
    if keyframe_sampling not in (None, "nearest"):
        raise ValueError("keyframe_sampling must be None or 'nearest'")
    PyNvVideoCodecVideoBackendMixin._configure_decoder_slots(hw_decoders)
    return PyNvVideoCodecVideoBackendMixin.decode_frames_pynvvideocodec(
        loader_cls,
        data,
        target,
        max_width=max_width,
        max_height=max_height,
        keyframe_sampling=keyframe_sampling,
        **sampling_kwargs,
    )


class PyNvVideoCodecSourceMetadata(NamedTuple):
    """Metadata needed before GPU video decode."""

    source: VideoSourceMetadata
    width: int
    height: int
    key_frame_indices: tuple[int, ...] = ()


# Per-decoder GPU memory besides its frame surfaces and batches.
PYNVVIDEOCODEC_DECODER_GPU_MEMORY_BYTES = 128 * MiB_bytes
PYNVVIDEOCODEC_DECODER_CACHE_SIZE = 2
# Worst-case NV12 decode and output surfaces allocated by each decoder.
PYNVVIDEOCODEC_DECODE_SURFACES = 22
# Bound native frame surfaces retained by each batch decode call.
PYNVVIDEOCODEC_DECODE_BATCH_SIZE = 16
# Default largest video accepted, in either orientation.
PYNVVIDEOCODEC_DEFAULT_MAX_WIDTH = 1920
PYNVVIDEOCODEC_DEFAULT_MAX_HEIGHT = 1080
# Per-API-server CUDA context and driver allocation, measured with
# PyNvVideoCodec 2.0.4 on H100.
PYNVVIDEOCODEC_CUDA_CONTEXT_BYTES = int(1.8 * 1024 * MiB_bytes)
# Peak GPU memory multiplier for the pool lease during PyNvVideoCodec decode.
# Inside _decode_to_pinned_host, up to three batch-sized GPU allocations are
# simultaneously live: (1) native decoded frames held via DLPack wrappers,
# (2) the torch.stack result, and (3) the contiguous NHWC tensor produced by
# permute().contiguous() when the decoder outputs NCHW. Accounting for only
# one batch allows requests to pass admission while real transient usage
# exceeds the pool budget.
_PYNVVC_LEASE_MULTIPLIER = 3


def validate_pynvvideocodec_hw_decoders(hw_decoders: object) -> int:
    if (
        isinstance(hw_decoders, bool)
        or not isinstance(hw_decoders, int)
        or hw_decoders < 1
    ):
        raise ValueError("hw_decoders must be a positive integer")
    return hw_decoders


def get_pynvvideocodec_hw_decoders(hw_decoders: object, api_process_count: int) -> int:
    """Hardware decoders for each API process: `hw_decoders` when set, otherwise
    the current GPU's NVDEC engines divided among the API processes."""
    if hw_decoders is not None:
        return validate_pynvvideocodec_hw_decoders(hw_decoders)
    import PyNvVideoCodec as nvc
    import torch

    device_index = torch.accelerator.current_device_index()
    engines = nvc.GetDecoderCaps(device_index)["num_decoder_engines"]
    hw_decoders = max(1, cdiv(engines, api_process_count))
    logger.info_once(
        "PyNvVideoCodec: %d NVDEC engines, %d hardware decoders in each of %d API "
        "process(es).",
        engines,
        hw_decoders,
        api_process_count,
    )
    return hw_decoders


def validate_pynvvideocodec_max_dimensions(
    max_width: object,
    max_height: object,
) -> tuple[int, int]:
    if max_width is None and max_height is None:
        return PYNVVIDEOCODEC_DEFAULT_MAX_WIDTH, PYNVVIDEOCODEC_DEFAULT_MAX_HEIGHT
    if max_width is None or max_height is None:
        raise ValueError("max_width and max_height must be set together")
    if isinstance(max_width, bool) or not isinstance(max_width, int) or max_width < 1:
        raise ValueError("max_width must be a positive integer")
    if (
        isinstance(max_height, bool)
        or not isinstance(max_height, int)
        or max_height < 1
    ):
        raise ValueError("max_height must be a positive integer")
    return max_width, max_height


def get_pynvvideocodec_decoder_gpu_memory_bytes(
    max_width: object,
    max_height: object,
) -> int:
    """GPU memory one hardware decoder can hold: its NV12 surfaces, the RGB batch
    it retains, and the stacked copy of that batch."""
    max_width, max_height = validate_pynvvideocodec_max_dimensions(
        max_width, max_height
    )
    return PYNVVIDEOCODEC_DECODER_GPU_MEMORY_BYTES + max_width * max_height * (
        3 * PYNVVIDEOCODEC_DECODE_SURFACES // 2 + 6 * PYNVVIDEOCODEC_DECODE_BATCH_SIZE
    )


# Distinct (device, codec, chroma format, bit depth) combinations; real deployments
# see a handful, so this bound only guards against unbounded growth.
PYNVVIDEOCODEC_DECODER_CAPS_CACHE_SIZE = 64


@lru_cache(maxsize=PYNVVIDEOCODEC_DECODER_CAPS_CACHE_SIZE)
def _get_decoder_caps(
    nvc, device_index: int, codec, chroma_format, bit_depth: int
) -> dict[str, Any]:
    """`nvc.GetDecoderCaps`, cached per device and stream format.

    Each call takes ~180 ms and holds the GIL, which stalls every other request in
    the API process; the result only depends on these arguments. Callers must not
    mutate the returned dict.
    """
    return nvc.GetDecoderCaps(device_index, codec, chroma_format, bit_depth)


def _sample_nearest_keyframes(
    uniform_indices: list[int],
    key_frame_indices: tuple[int, ...],
    total_frames: int,
) -> list[int]:
    """Snap uniform sample indices to the nearest keyframes.

    Keyframes decode without walking their GOP. The result stays distinct and
    chronological; the uniform indices are returned unchanged when there are
    fewer usable keyframes than targets.
    """
    keyframes = sorted(
        {index for index in key_frame_indices if 0 <= index < total_frames}
    )
    count = len(uniform_indices)
    if count == 0 or len(keyframes) < count:
        return uniform_indices

    costs: list[float] = [
        (keyframe - uniform_indices[0]) ** 2 for keyframe in keyframes
    ]
    predecessors: list[list[int]] = []
    for target in uniform_indices[1:]:
        next_costs = [float("inf")] * len(keyframes)
        previous = [-1] * len(keyframes)
        best_cost = float("inf")
        best_index = -1
        for index, keyframe in enumerate(keyframes):
            if index and costs[index - 1] < best_cost:
                best_cost = costs[index - 1]
                best_index = index - 1
            if best_index >= 0:
                next_costs[index] = best_cost + (keyframe - target) ** 2
                previous[index] = best_index
        costs = next_costs
        predecessors.append(previous)

    final_index = min(range(len(keyframes)), key=lambda index: costs[index])
    sampled = [keyframes[final_index]]
    for previous in reversed(predecessors):
        final_index = previous[final_index]
        sampled.append(keyframes[final_index])
    sampled.reverse()
    return sampled


def _pynvvideocodec_exception_types(nvc) -> tuple[type[Exception], ...]:
    return tuple(
        exception_type
        for name in dir(nvc)
        if name.startswith("PyNvVCException")
        and isinstance((exception_type := getattr(nvc, name)), type)
        and issubclass(exception_type, Exception)
    )


def _pynvvc_frames_to_nhwc(frames):
    """Return a stacked PyNvVideoCodec frame batch as contiguous NHWC."""
    if frames.shape[-1] != 3 and frames.shape[-3] == 3:
        frames = frames.permute(0, 2, 3, 1)
    return frames.contiguous()


class PyNvVideoCodecDecoderSlot:
    """A retained PyNv decoder slot and its CUDA stream.

    The decoder is reused across requests: `reconfigure_decoder` repoints the
    existing decoder at each new source instead of paying a fresh
    `SimpleDecoder` construction per request. Construction (CUVID parser +
    decoder + surface-pool allocation) is the dominant per-request cost, so
    reconfiguring is far cheaper. Decoder dimensions are bounded at construction
    so resolution changes do not replace its native frame pool. A single decoder
    serves both metadata (`len`/`get_stream_metadata`) and frame decode -- no
    separate metadata decoder.
    """

    def __init__(self, stream) -> None:
        self.stream = stream
        self.decoder = None
        self.source: bytes | None = None
        self.max_width = 0
        self.max_height = 0

    def invalidate(self) -> None:
        decoder = self.decoder
        self.decoder = None
        self.source = None
        self.max_width = 0
        self.max_height = 0
        if decoder is not None:
            with suppress(Exception):
                decoder.stop()

    def reset(self) -> None:
        """Rebuild this slot after draining only its CUDA stream."""
        with suppress(Exception):
            self.stream.synchronize()
        self.invalidate()

    def recover(self) -> None:
        """Release decoder resources and drain work after a failed request."""
        self.reset()

        with suppress(Exception):
            import torch

            with torch.accelerator.device_index(self.stream.device.index):
                torch.accelerator.synchronize()
                torch.accelerator.empty_cache()

    def _construct(
        self,
        source: bytes,
        nvc,
        device_index: int,
        max_width: int,
        max_height: int,
    ) -> None:
        decoder = nvc.SimpleDecoder(
            source,
            output_color_type=nvc.OutputColorType.RGB,
            use_device_memory=True,
            need_scanned_stream_metadata=True,
            gpu_id=device_index,
            cuda_stream=self.stream.cuda_stream,
            decoder_cache_size=PYNVVIDEOCODEC_DECODER_CACHE_SIZE,
            max_width=max_width,
            max_height=max_height,
        )
        self.decoder = decoder
        self.source = source
        self.max_width = max_width
        self.max_height = max_height

    def get_decoder(
        self,
        source: bytes,
        nvc,
        device_index: int,
        max_width: int,
        max_height: int,
    ):
        if self.decoder is None:
            self._construct(source, nvc, device_index, max_width, max_height)
        elif self.source != source:
            if max_width > self.max_width or max_height > self.max_height:
                self.reset()
                self._construct(source, nvc, device_index, max_width, max_height)
            else:
                try:
                    self.decoder.reconfigure_decoder(source)
                    self.source = source
                except Exception:
                    # reconfigure unsupported/unsafe for this source -> rebuild.
                    self.reset()
                    self._construct(source, nvc, device_index, max_width, max_height)
        return self.decoder


class _PyNvDecoderPool:
    """Process-wide singleton managing PyNvVideoCodec decoder slot state.

    Prevents subclass counter shadowing (GHSA-j682-9xp5-rrf3) by storing
    all mutable pool state in a single module-level instance rather than
    in ClassVar attributes that get shadowed by Python's augmented
    assignment semantics on subclasses.
    """

    def __init__(self) -> None:
        self.slots: list[PyNvVideoCodecDecoderSlot] = []
        self.active: int = 0
        self.cond: threading.Condition = threading.Condition()
        self.max_slots: int | None = None
        self.api_process_count = 1

    def configure(self, hw_decoders: int | None) -> None:
        with self.cond:
            if self.max_slots is None:
                self.max_slots = get_pynvvideocodec_hw_decoders(
                    hw_decoders, self.api_process_count
                )
            elif hw_decoders is not None and self.max_slots != hw_decoders:
                raise RuntimeError(
                    "PyNvVideoCodec decoder count is already configured as "
                    f"{self.max_slots}, got {hw_decoders}"
                )


_pynv_decoder_pool = _PyNvDecoderPool()


def set_pynvvideocodec_api_process_count(api_process_count: int) -> None:
    """Record how many API processes share the GPU's decoders."""
    _pynv_decoder_pool.api_process_count = api_process_count


class PyNvVideoCodecVideoBackendMixin:
    """PyNvVideoCodec utilities for GPU-backed frame decode."""

    _DEVICE_INDEX: ClassVar[int] = 0

    @classmethod
    def _create_decoder_slot(cls) -> PyNvVideoCodecDecoderSlot:
        import torch

        return PyNvVideoCodecDecoderSlot(torch.cuda.Stream(device=cls._DEVICE_INDEX))

    @classmethod
    def _configure_decoder_slots(cls, hw_decoders: object) -> None:
        if hw_decoders is not None:
            hw_decoders = validate_pynvvideocodec_hw_decoders(hw_decoders)
        _pynv_decoder_pool.configure(hw_decoders)

    @staticmethod
    @contextmanager
    def _torch_stream_context(stream):
        import torch

        torch.accelerator.set_device_index(stream.device.index)
        previous_stream = torch.accelerator.current_stream()
        torch.accelerator.set_stream(stream)
        try:
            yield
        finally:
            torch.accelerator.set_stream(previous_stream)

    @classmethod
    @contextmanager
    def _borrow_decoder_slot(cls):
        pool = _pynv_decoder_pool
        create_slot = False
        with pool.cond:
            if pool.max_slots is None:
                raise RuntimeError("PyNvVideoCodec decoder slots are not configured")
            while True:
                if pool.slots:
                    slot = pool.slots.pop()
                    break
                if pool.active < pool.max_slots:
                    pool.active += 1
                    create_slot = True
                    break
                pool.cond.wait()

        if create_slot:
            try:
                slot = cls._create_decoder_slot()
            except Exception:
                with pool.cond:
                    pool.active -= 1
                    pool.cond.notify()
                raise

        borrow_succeeded = False
        try:
            yield slot
            borrow_succeeded = True
        finally:
            if not borrow_succeeded:
                slot.recover()
            with pool.cond:
                if borrow_succeeded:
                    pool.slots.append(slot)
                else:
                    pool.active -= 1
                pool.cond.notify()

    @staticmethod
    def _metadata_value(metadata, *names: str, default=None):
        for name in names:
            value = getattr(metadata, name, None)
            if value is not None:
                return value
        return default

    @classmethod
    def _validate_decoder_caps(
        cls,
        data: bytes,
        nvc,
        max_width: int = PYNVVIDEOCODEC_DEFAULT_MAX_WIDTH,
        max_height: int = PYNVVIDEOCODEC_DEFAULT_MAX_HEIGHT,
    ) -> tuple[int, int]:
        demuxer = nvc.CreateDemuxer(io.BytesIO(data).readinto)
        width = demuxer.Width()
        height = demuxer.Height()
        caps = _get_decoder_caps(
            nvc,
            cls._DEVICE_INDEX,
            demuxer.GetNvCodecId(),
            demuxer.ChromaFormat(),
            demuxer.BitDepth(),
        )
        width_min = int(caps["width_min"])
        width_max = int(caps["width_max"])
        height_min = int(caps["height_min"])
        height_max = int(caps["height_max"])
        mb_num_max = int(caps["mb_num_max"])
        macroblock_count = ((width + 15) // 16) * ((height + 15) // 16)
        if (
            not caps["supported"]
            or width < width_min
            or width > width_max
            or height < height_min
            or height > height_max
            or macroblock_count > mb_num_max
        ):
            raise ValueError("Invalid or unsupported video file.")

        # The bounds hold in either orientation: match the video's.
        if (width < height) != (max_width < max_height):
            max_width, max_height = max_height, max_width
        decoder_max_width = min(max_width, width_max)
        decoder_max_height = min(max_height, height_max)
        decoder_mb_count = ((decoder_max_width + 15) // 16) * (
            (decoder_max_height + 15) // 16
        )
        if decoder_mb_count > mb_num_max:
            decoder_max_width = width
            decoder_max_height = height
        if width > decoder_max_width or height > decoder_max_height:
            raise ValueError(
                f"Video is {width}x{height}, larger than the {max_width}x"
                f"{max_height} limit; raise max_width and max_height."
            )
        return decoder_max_width, decoder_max_height

    @classmethod
    def _read_source_metadata(
        cls,
        data: bytes,
        nvc,
        max_width: int,
        max_height: int,
        *,
        include_keyframes: bool = False,
    ) -> PyNvVideoCodecSourceMetadata:
        with cls._borrow_decoder_slot() as decoder_slot:
            with cls._torch_stream_context(decoder_slot.stream):
                decoder = decoder_slot.get_decoder(
                    data,
                    nvc,
                    device_index=cls._DEVICE_INDEX,
                    max_width=max_width,
                    max_height=max_height,
                )
                key_frame_indices: tuple[int, ...] = ()
                try:
                    metadata = decoder.get_stream_metadata()
                    total_frames_num = len(decoder)
                    # Only scan the entire stream if finding keyframes.
                    if include_keyframes:
                        scanned = decoder.get_scanned_stream_metadata()
                        key_frame_indices = tuple(
                            int(index)
                            for index in cls._metadata_value(
                                scanned, "key_frame_indices", default=()
                            )
                        )
                finally:
                    del decoder
            width = int(cls._metadata_value(metadata, "width", default=0))
            height = int(cls._metadata_value(metadata, "height", default=0))
            original_fps = float(
                cls._metadata_value(
                    metadata,
                    "average_fps",
                    "avg_frame_rate",
                    "frame_rate",
                    "frameRate",
                    default=0.0,
                )
            )
            duration = float(
                cls._metadata_value(metadata, "duration", default=0.0)
                or (total_frames_num / original_fps if original_fps > 0 else 0.0)
            )
            if total_frames_num <= 0:
                raise ValueError("Could not determine video frame count")
            if width <= 0 or height <= 0:
                raise ValueError("Could not determine video dimensions")
            return PyNvVideoCodecSourceMetadata(
                source=VideoSourceMetadata(total_frames_num, original_fps, duration),
                width=width,
                height=height,
                key_frame_indices=key_frame_indices,
            )

    @classmethod
    def _decode_to_pinned_host(
        cls,
        data: bytes,
        frame_idx: list[int],
        nvc,
        max_width: int,
        max_height: int,
    ) -> npt.NDArray:
        import torch

        if not frame_idx:
            return np.empty((0,), dtype=np.uint8)

        with cls._borrow_decoder_slot() as decoder_slot:
            stream = decoder_slot.stream
            with cls._torch_stream_context(stream):
                decoder = decoder_slot.get_decoder(
                    data,
                    nvc,
                    device_index=cls._DEVICE_INDEX,
                    max_width=max_width,
                    max_height=max_height,
                )
                host_frames = None
                decoded_count = 0
                for start in range(0, len(frame_idx), PYNVVIDEOCODEC_DECODE_BATCH_SIZE):
                    chunk_indices = frame_idx[
                        start : start + PYNVVIDEOCODEC_DECODE_BATCH_SIZE
                    ]
                    invalid_video = False
                    # A failed decode sets `decoder = None` but always raises
                    # below, so it is never None at the top of an iteration.
                    assert decoder is not None
                    try:
                        decoded_frames = decoder.get_batch_frames_by_index(
                            chunk_indices
                        )
                    except Exception as exc:
                        decoder = None
                        if not isinstance(
                            exc,
                            _pynvvideocodec_exception_types(nvc) + (IndexError,),
                        ):
                            raise
                        invalid_video = True
                    if invalid_video:
                        raise ValueError("Invalid or unsupported video file.")

                    torch_frames = [
                        torch.from_dlpack(frame) for frame in decoded_frames
                    ]
                    if not torch_frames:
                        stream.synchronize()
                        break
                    device_frames = _pynvvc_frames_to_nhwc(torch.stack(torch_frames))
                    if device_frames.ndim != 4:
                        raise ValueError(
                            "PyNvVideoCodec returned frames with unexpected shape "
                            f"{tuple(device_frames.shape)}"
                        )
                    if host_frames is None:
                        host_frames = torch.empty(
                            (len(frame_idx), *device_frames.shape[1:]),
                            dtype=device_frames.dtype,
                            device="cpu",
                            pin_memory=True,
                        )
                    elif tuple(device_frames.shape[1:]) != tuple(host_frames.shape[1:]):
                        raise ValueError(
                            "PyNvVideoCodec returned frames with inconsistent shapes"
                        )

                    next_count = decoded_count + len(device_frames)
                    host_frames[decoded_count:next_count].copy_(
                        device_frames, non_blocking=True
                    )
                    stream.synchronize()
                    decoded_count = next_count
                    del decoded_frames, torch_frames, device_frames

                    if decoded_count < start + len(chunk_indices):
                        break

                if decoded_count < len(frame_idx):
                    logger.warning(
                        "pynvvideocodec video loading: expected %d frames but got %d.",
                        len(frame_idx),
                        decoded_count,
                    )
                if host_frames is None:
                    return np.empty((0,), dtype=np.uint8)
                return host_frames[:decoded_count].numpy()

    @classmethod
    def decode_frames_pynvvideocodec(
        cls,
        loader_cls,
        data: bytes,
        target: VideoTargetMetadata,
        max_width: int = PYNVVIDEOCODEC_DEFAULT_MAX_WIDTH,
        max_height: int = PYNVVIDEOCODEC_DEFAULT_MAX_HEIGHT,
        *,
        keyframe_sampling: str | None = None,
        **kwargs,
    ) -> tuple[npt.NDArray, VideoSourceMetadata, list[int], list[int]]:
        import PyNvVideoCodec as nvc

        from vllm.multimodal.gpu_ipc_memory import get_mm_gpu_ipc_pool

        invalid_video = False
        try:
            decoder_max_width, decoder_max_height = cls._validate_decoder_caps(
                data,
                nvc,
                max_width=max_width,
                max_height=max_height,
            )
            gpu_source = cls._read_source_metadata(
                data,
                nvc,
                decoder_max_width,
                decoder_max_height,
                include_keyframes=keyframe_sampling is not None,
            )
        except Exception as exc:
            if not isinstance(exc, _pynvvideocodec_exception_types(nvc)):
                raise
            invalid_video = True
        if invalid_video:
            raise ValueError("Invalid or unsupported video file.")
        check_frame_pixel_limit(gpu_source.width, gpu_source.height)
        source = loader_cls._prepare_source(gpu_source.source)
        frame_idx = loader_cls.compute_frames_index_to_sample(
            source=source, target=target, **kwargs
        )
        if keyframe_sampling is not None:
            frame_idx = _sample_nearest_keyframes(
                frame_idx,
                gpu_source.key_frame_indices,
                source.total_frames_num,
            )
        charge_sampled_frames(len(frame_idx), gpu_source.width, gpu_source.height)
        raw_frame_bytes = len(frame_idx) * gpu_source.height * gpu_source.width * 3
        pool = get_mm_gpu_ipc_pool()
        if pool is None or raw_frame_bytes == 0:
            frames = cls._decode_to_pinned_host(
                data,
                frame_idx,
                nvc,
                decoder_max_width,
                decoder_max_height,
            )
        else:
            lease_bytes = raw_frame_bytes * _PYNVVC_LEASE_MULTIPLIER
            with pool.acquire(lease_bytes):
                frames = cls._decode_to_pinned_host(
                    data,
                    frame_idx,
                    nvc,
                    decoder_max_width,
                    decoder_max_height,
                )

        valid_frame_indices = frame_idx[: int(frames.shape[0])]
        return frames, source, frame_idx, valid_frame_indices
