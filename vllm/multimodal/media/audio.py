# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import math
from collections.abc import Callable
from io import BytesIO
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pybase64
import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.multimodal.audio import resample_audio_pyav
from vllm.utils.import_utils import PlaceholderModule
from vllm.utils.math_utils import cdiv
from vllm.utils.mem_constants import MiB_bytes
from vllm.utils.serial_utils import tensor2base64
from vllm.utils.sparse_utils import load_torch_payload

from .base import MediaDecodedBudget, MediaIO

logger = init_logger(__name__)

try:
    import av
except ImportError:
    av = PlaceholderModule("av")  # type: ignore[assignment]

try:
    import soundfile
except ImportError:
    soundfile = PlaceholderModule("soundfile")  # type: ignore[assignment]

try:
    from torchcodec.decoders import AudioDecoder
except (ImportError, RuntimeError, OSError) as exc:
    # torchcodec may fail to import when it is not installed (ImportError),
    # the system ffmpeg is missing (RuntimeError), or its native library
    # cannot be loaded (OSError).
    AudioDecoder = None  # type: ignore[assignment]
    _torchcodec_import_exc: BaseException | None = exc
else:
    _torchcodec_import_exc = None


# Public libsndfile error codes exposed via `soundfile.LibsndfileError.code`,
# soundfile being the main audio loading backend. Used to validate if an audio
# loading error is due to a server error vs a client error (invalid audio file).
# 0 = sf_error(NULL) race condition: when multiple threads fail sf_open_virtual
#     concurrently, one thread may clear the global error before another reads it,
#     producing code=0 ("Garbled error message from libsndfile" in soundfile).
#     See: https://github.com/bastibe/python-soundfile/issues/479
# 1 = unrecognised format      (file is not a supported audio container)
# 3 = malformed file           (corrupt or structurally invalid audio)
# 4 = unsupported encoding     (codec not supported by this libsndfile build)
_BAD_SF_CODES = {0, 1, 3, 4}

# Audio decoding backends selectable via `load_audio(backend=...)` or
# `--media-io-kwargs '{"audio": {"audio_backend": ...}}'`.
# "auto" tries torchcodec, then soundfile, then PyAV.
AUDIO_BACKENDS = ("auto", "soundfile", "pyav", "torchcodec")

# Raised as ImportError when the torchcodec backend cannot be used, so
# `load_audio(backend="auto")` falls back to the soundfile → PyAV chain.
_TORCHCODEC_UNAVAILABLE_MSG = (
    "torchcodec audio backend is unavailable (requires the torchcodec "
    "package and a system ffmpeg installation)"
)

# Slack on the torchcodec decode window when enforcing `max_duration_s`, so an
# over-long stream is rejected rather than truncated to the limit.
_DURATION_GUARD_MARGIN_S = 1.0

# Largest Vorbis block size in native-rate samples
_VORBIS_MAX_BLOCK_SAMPLES = 8192

_CORRUPT_AUDIO_MSG = (
    "Invalid or corrupted audio data. Ensure the input is a valid "
    "audio or video file (e.g. a complete WAV, MP3, or MP4)."
)


class _CorruptAudioError(ValueError):
    """torchcodec could not open or decode the input.

    Kept distinct from the duration/memory guard ValueErrors so that
    `load_audio(backend="auto")` can retry with soundfile, whose decoders
    (e.g. mpg123 for MP3) resync past bad frames that FFmpeg aborts on.
    """


def _normalize_decode_limits(
    max_duration_s: float | None,
    max_decode_bytes: int | None,
) -> tuple[float | None, int | None]:
    """Treat documented zero-valued audio decode limits as disabled."""
    if max_duration_s == 0:
        max_duration_s = None
    if max_decode_bytes == 0:
        max_decode_bytes = None
    return max_duration_s, max_decode_bytes


def load_audio_pyav(
    path: BytesIO | Path | str,
    *,
    sr: float | None = 22050,
    mono: bool = True,
    max_duration_s: float | None = None,
    max_decode_bytes: int | None = None,
) -> tuple[npt.NDArray, float]:
    """Load an audio file using PyAV (FFmpeg), returning float32 mono waveform.

    Decodes the audio stream at its native sample rate. Channel reduction to
    mono is performed by averaging across channels.  Resampling to a
    model-specific rate is left to the downstream `AudioResampler`.

    Args:
        path: A `BytesIO` buffer, a filesystem
            `Path`, or a string path.
        sr: Target sample rate, or None to keep the native rate.
        mono: Whether to average the channels down to mono.
        max_decode_bytes: If set, abort decoding once this many bytes have
            been read from the source.
        max_duration_s: If set, abort decoding once the accumulated
            sample count exceeds this many seconds of audio.  Prevents
            decompression-bomb attacks where a small compressed file
            expands into gigabytes of PCM.

    Returns:
        `(waveform, sample_rate)` where *waveform* is a 1-D float32
        NumPy array and *sample_rate* is the native sample rate in Hz.

    """
    max_duration_s, max_decode_bytes = _normalize_decode_limits(
        max_duration_s, max_decode_bytes
    )

    try:
        container = av.open(path)
    except av.error.FFmpegError as e:
        raise ValueError(
            "Invalid or corrupted audio data. Ensure the input is a valid "
            "audio or video file (e.g. a complete WAV, MP3, or MP4)."
        ) from e

    with container:
        if not container.streams.audio:
            raise ValueError("No audio stream found.")
        stream = container.streams.audio[0]
        stream.thread_type = "AUTO"
        native_sr = stream.rate
        sr = sr or native_sr

        # Early rejection from container/stream metadata to avoid
        # wasting resources on decoding decompression bombs.
        if max_duration_s is not None:
            metadata_duration_s = None
            if stream.duration and stream.time_base:
                metadata_duration_s = float(stream.duration * stream.time_base)
            elif container.duration:
                metadata_duration_s = container.duration / 1_000_000
            if metadata_duration_s is not None and metadata_duration_s > max_duration_s:
                raise ValueError(
                    f"Audio exceeds maximum allowed duration of "
                    f"{max_duration_s}s (metadata reports "
                    f"{metadata_duration_s:.1f}s). Set "
                    f"VLLM_MAX_AUDIO_DECODE_DURATION_S to "
                    f"increase this limit."
                )

        max_samples = int(sr * max_duration_s) if max_duration_s is not None else None
        total_samples = 0
        total_decode_bytes = 0

        chunks: list[npt.NDArray] = []
        needs_resampling = not math.isclose(
            float(sr),
            float(native_sr),
            rel_tol=0.0,
            abs_tol=1e-6,
        )
        resampler = (
            av.AudioResampler(format="fltp", layout="mono", rate=sr)
            if needs_resampling
            else None
        )
        try:
            for frame in container.decode(stream):
                if needs_resampling:
                    assert resampler is not None
                    for out_frame in resampler.resample(frame):
                        arr = out_frame.to_ndarray()
                        total_samples += arr.shape[-1]
                        total_decode_bytes += arr.nbytes
                        chunks.append(arr)
                else:
                    arr = frame.to_ndarray()
                    if not frame.format.is_planar:
                        # Packed frames are (1, samples * channels) with
                        # interleaved channels; deinterleave to (channels, samples).
                        arr = arr.reshape(-1, frame.layout.nb_channels).T
                    total_samples += arr.shape[-1]
                    total_decode_bytes += arr.nbytes
                    chunks.append(arr)

                if max_samples is not None and total_samples > max_samples:
                    raise ValueError(
                        f"Audio exceeds maximum allowed duration of "
                        f"{max_duration_s}s (decoded {total_samples} "
                        f"samples at {sr}Hz). Set "
                        f"VLLM_MAX_AUDIO_DECODE_DURATION_S to "
                        f"increase this limit."
                    )
                if (
                    max_decode_bytes is not None
                    and total_decode_bytes > max_decode_bytes
                ):
                    raise ValueError(
                        f"Audio decode exceeded "
                        f"{max_decode_bytes / MiB_bytes:.0f} MiB memory "
                        f"limit ({total_decode_bytes / MiB_bytes:.0f} MiB "
                        f"decoded so far). Set "
                        f"VLLM_MAX_AUDIO_DECODE_BYTES to increase this "
                        f"limit."
                    )
        except av.error.FFmpegError as e:
            raise ValueError(
                "Invalid or corrupted audio data. Ensure the input is a valid "
                "audio or video file (e.g. a complete WAV, MP3, or MP4)."
            ) from e

    if not chunks:
        raise ValueError("No audio found in the input.")

    audio = np.concatenate(chunks, axis=-1).astype(np.float32)
    if mono and audio.ndim > 1:
        audio = np.mean(audio, axis=0)

    return audio, sr


def load_audio_soundfile(
    path: BytesIO | Path | str,
    *,
    sr: float | None = 22050,
    mono: bool = True,
    max_duration_s: float | None = None,
    max_decode_bytes: int | None = None,
) -> tuple[np.ndarray, int]:
    """Load audio via soundfile."""
    max_duration_s, max_decode_bytes = _normalize_decode_limits(
        max_duration_s, max_decode_bytes
    )

    with soundfile.SoundFile(path) as f:
        native_sr = f.samplerate
        if max_duration_s is not None:
            file_duration_s = f.frames / native_sr
            if file_duration_s > max_duration_s:
                raise ValueError(
                    f"Audio exceeds maximum allowed duration of "
                    f"{max_duration_s}s (file contains "
                    f"{file_duration_s:.1f}s at {native_sr}Hz). Set "
                    f"VLLM_MAX_AUDIO_DECODE_DURATION_S to "
                    f"increase this limit."
                )
        if max_decode_bytes is not None:
            estimated_bytes = f.frames * f.channels * np.dtype(np.float32).itemsize
            if estimated_bytes > max_decode_bytes:
                raise ValueError(
                    f"Audio would allocate {estimated_bytes / MiB_bytes:.0f} "
                    f"MiB of PCM ({f.frames} frames x {f.channels} channels"
                    f" x 4B), exceeding the "
                    f"{max_decode_bytes / MiB_bytes:.0f} MiB limit. Set "
                    f"VLLM_MAX_AUDIO_DECODE_BYTES to increase this limit."
                )
        y = f.read(dtype="float32", always_2d=False).T

    if mono and y.ndim > 1:
        y = np.mean(y, axis=tuple(range(y.ndim - 1)))

    if sr is not None and sr != native_sr:
        y = resample_audio_pyav(y, orig_sr=native_sr, target_sr=sr)
        return y, int(sr)
    return y, native_sr


def load_audio_torchcodec(
    path: BytesIO | Path | str,
    *,
    sr: float | None = 22050,
    mono: bool = True,
    max_duration_s: float | None = None,
    max_decode_bytes: int | None = None,
) -> tuple[npt.NDArray, float]:
    """Load an audio file using torchcodec, returning a float32 waveform.

    When a byte limit is enabled, check native frames before the final decode
    and bound any subsequent PyAV resampling of the decoded PCM.

    Args:
        path: A `BytesIO` buffer, a filesystem
            `Path`, or a string path.
        sr: Output sample rate; `None` keeps the native rate. Must be an
            integer when set.
        mono: Average channels down to a single channel.
        max_duration_s: Reject audio longer than this many seconds.
            Prevents decompression-bomb attacks where a small compressed
            file expands into gigabytes of PCM.
        max_decode_bytes: Reject audio whose decoded PCM exceeds this many
            bytes.

    Returns:
        `(waveform, sample_rate)` where *waveform* is a float32 NumPy
        array (1-D when `mono=True`) and *sample_rate* is the output
        sample rate in Hz.

    """
    max_duration_s, max_decode_bytes = _normalize_decode_limits(
        max_duration_s, max_decode_bytes
    )

    if AudioDecoder is None:
        # Unify "torchcodec not installed" and "system ffmpeg missing" into
        # ImportError so `load_audio(backend="auto")` falls back cleanly.
        raise ImportError(_TORCHCODEC_UNAVAILABLE_MSG) from _torchcodec_import_exc
    if sr is not None and sr != int(sr):
        raise ValueError(f"torchcodec requires an integer sample rate, got {sr}")
    sample_rate = int(sr) if sr is not None else None
    if max_decode_bytes is not None and sample_rate is not None and sample_rate <= 0:
        raise ValueError("torchcodec requires a positive sample rate")

    # Opening the source and reading container metadata both touch untrusted
    # input; torchcodec signals corrupt/unsupported data with RuntimeError.
    try:
        decoder = AudioDecoder(
            path, sample_rate=None if max_decode_bytes is not None else sample_rate
        )
        metadata = decoder.metadata
    except RuntimeError as e:
        # torchcodec loads its ffmpeg-backed core lazily at construction, so
        # an ffmpeg-less (or ABI-incompatible) install can fail here rather
        # than at import. Treat that as backend-unavailable, not bad input.
        if "Could not load libtorchcodec" in str(e):
            raise ImportError(_TORCHCODEC_UNAVAILABLE_MSG) from e
        raise _CorruptAudioError(_CORRUPT_AUDIO_MSG) from e

    # Pre-check the memory budget from container metadata so an obviously
    # oversized stream is rejected before allocating the PCM buffer. Metadata
    # is attacker-controlled, so this may only reject, never admit; the
    # post-decode check below is authoritative.
    if max_decode_bytes is not None:
        est_duration_s = metadata.duration_seconds
        # Estimate the requested output size; the frame pass also bounds the
        # native PCM independently of metadata.
        est_sample_rate = sr if sr is not None else metadata.sample_rate
        est_num_channels = metadata.num_channels
        if (
            est_duration_s is not None
            and est_sample_rate is not None
            and est_num_channels is not None
        ):
            estimated_bytes = (
                int(est_duration_s * est_sample_rate)
                * est_num_channels
                * np.dtype(np.float32).itemsize
            )
            if estimated_bytes > max_decode_bytes:
                raise ValueError(
                    f"Audio would allocate "
                    f"{estimated_bytes / MiB_bytes:.0f} MiB of PCM "
                    f"(~{est_duration_s:.1f}s at {est_sample_rate}Hz x "
                    f"{est_num_channels}ch), exceeding the "
                    f"{max_decode_bytes / MiB_bytes:.0f} MiB limit. Set "
                    f"VLLM_MAX_AUDIO_DECODE_BYTES to increase this limit."
                )

    # Duration pre-check, same attacker-controlled → reject-only semantics.
    if max_duration_s is not None:
        duration_s = metadata.duration_seconds
        if duration_s is not None and duration_s > max_duration_s:
            raise ValueError(
                f"Audio exceeds maximum allowed duration of "
                f"{max_duration_s}s (metadata reports "
                f"{duration_s:.1f}s). Set "
                f"VLLM_MAX_AUDIO_DECODE_DURATION_S to "
                f"increase this limit."
            )

    # Decode the stream. RuntimeError here covers a corrupt stream or a
    # container that lies about its length.
    try:
        if max_decode_bytes is not None:
            # The public range API accumulates frames using untrusted timestamps.
            # The core iterator (torchcodec >= 0.14) lets us check
            # each frame without retaining PCM or allocating a resampled frame.
            from torchcodec._core import get_next_frame

            native_sr = metadata.sample_rate or 0
            if (sample_rate is not None or max_duration_s is not None) and (
                native_sr <= 0
            ):
                raise ValueError(
                    "Cannot enforce audio decode limits without a valid "
                    "native audio sample rate."
                )
            native_max_samples = (
                int(native_sr * max_duration_s) if max_duration_s is not None else None
            )
            decoded_bytes = 0
            decoded_samples = 0
            while True:
                try:
                    frame, _, _ = get_next_frame(decoder._decoder)
                except IndexError:
                    break
                decoded_bytes += frame.nbytes
                decoded_samples += frame.shape[-1]
                del frame
                if (
                    native_max_samples is not None
                    and decoded_samples > native_max_samples
                ):
                    raise ValueError(
                        f"Audio exceeds maximum allowed duration of "
                        f"{max_duration_s}s. Set VLLM_MAX_AUDIO_DECODE_DURATION_S "
                        "to increase this limit."
                    )
                if decoded_bytes > max_decode_bytes:
                    raise ValueError(
                        "Audio decode exceeded the memory limit. "
                        "Set VLLM_MAX_AUDIO_DECODE_BYTES to increase this limit."
                    )

            # Reopen: formats with missing seek metadata may not rewind at EOF.
            # Keep this decode native: frame rates can differ from metadata.
            if isinstance(path, BytesIO):
                path.seek(0)
            decoder = AudioDecoder(path, sample_rate=None)
        if max_duration_s is None:
            samples = decoder.get_all_samples()
        else:
            samples = decoder.get_samples_played_in_range(
                0.0, max_duration_s + _DURATION_GUARD_MARGIN_S
            )
    except RuntimeError as e:
        raise _CorruptAudioError(_CORRUPT_AUDIO_MSG) from e

    # Authoritative post-decode checks: the metadata estimates above can be
    # bypassed by a container that lies about its duration or size.
    if max_decode_bytes is not None and samples.data.nbytes > max_decode_bytes:
        raise ValueError(
            f"Audio decode exceeded "
            f"{max_decode_bytes / MiB_bytes:.0f} MiB memory "
            f"limit ({samples.data.nbytes / MiB_bytes:.0f} MiB decoded). "
            f"Set VLLM_MAX_AUDIO_DECODE_BYTES to increase this limit."
        )

    out_sr = samples.sample_rate
    audio = samples.data.numpy()  # (num_channels, num_samples), float32
    if audio.size == 0:
        raise ValueError("No audio found in the input.")

    if (
        max_decode_bytes is not None
        and sample_rate is not None
        and sample_rate != out_sr
    ):
        if out_sr <= 0:
            raise ValueError("Cannot resample audio without a positive sample rate.")
        # resample_audio_pyav pads short inputs to 1024 samples before converting.
        resampled_samples = cdiv(max(audio.shape[-1], 1024) * sample_rate, out_sr)
        resampled_bytes = resampled_samples * audio.shape[0] * audio.itemsize
        if resampled_bytes > max_decode_bytes:
            raise ValueError(
                "Audio resampling would exceed the memory limit. "
                "Set VLLM_MAX_AUDIO_DECODE_BYTES to increase this limit."
            )
        audio = resample_audio_pyav(audio, orig_sr=out_sr, target_sr=sample_rate)
        out_sr = sample_rate

    # FFmpeg < 5.0 misses Ogg end_trimming, leaving up to one Vorbis block of
    # padding at the tail; trim at the final rate for a consistent audio length.
    if metadata.codec == "vorbis" and metadata.duration_seconds is not None:
        expected_samples = round(metadata.duration_seconds * out_sr)
        padding = audio.shape[-1] - expected_samples
        native_sr = metadata.sample_rate or out_sr
        max_padding = cdiv(_VORBIS_MAX_BLOCK_SAMPLES * out_sr, native_sr)
        if 0 < padding <= max_padding:
            audio = audio[..., :expected_samples]

    if audio.size == 0:
        raise ValueError("No audio found in the input.")

    if max_duration_s is not None:
        # Match load_audio_pyav's integer sample-count comparison.
        max_samples = int(out_sr * max_duration_s)
        if audio.shape[-1] > max_samples:
            raise ValueError(
                f"Audio exceeds maximum allowed duration of "
                f"{max_duration_s}s (decoded {audio.shape[-1]} "
                f"samples at {out_sr}Hz). Set "
                f"VLLM_MAX_AUDIO_DECODE_DURATION_S to increase this limit."
            )
    if max_decode_bytes is not None and audio.nbytes > max_decode_bytes:
        raise ValueError(
            "Audio decode exceeded the memory limit. "
            "Set VLLM_MAX_AUDIO_DECODE_BYTES to increase this limit."
        )

    if mono and audio.ndim > 1:
        # Same reduction as load_audio_pyav, so both backends agree at the
        # native sample rate, which is what AudioMediaIO requests. The mean
        # over a single channel is that channel, so skip the pass over it.
        audio = audio[0] if audio.shape[0] == 1 else np.mean(audio, axis=0)

    return audio, out_sr


_AUDIO_LOADERS: dict[str, Callable[..., tuple[npt.NDArray, float]]] = {
    "torchcodec": load_audio_torchcodec,
    "pyav": load_audio_pyav,
    "soundfile": load_audio_soundfile,
}


def load_audio(
    path: BytesIO | Path | str,
    *,
    sr: float | None = 22050,
    mono: bool = True,
    max_duration_s: float | None = None,
    max_decode_bytes: int | None = None,
    backend: str | None = None,
):
    """Load audio using the selected decoding backend.

    Args:
        path: Audio file path or in-memory buffer.
        sr: Target sample rate, or None to keep the native rate.
        mono: Whether to downmix to a single channel.
        max_duration_s: Reject audio longer than this many seconds.
        max_decode_bytes: Reject audio that would decode to more than this
            many bytes.
        backend: One of `AUDIO_BACKENDS`. `None` (default) selects
            `"auto"`, which tries torchcodec, then falls back to the
            soundfile → PyAV chain (only to soundfile if torchcodec fails
            to decode the input); the other values select a single
            backend with no fallback.

    """
    backend = backend or "auto"
    if backend not in AUDIO_BACKENDS:
        raise ValueError(
            f"Unknown audio backend {backend!r}. "
            f"Available backends: {list(AUDIO_BACKENDS)}"
        )

    if backend != "auto":
        return _AUDIO_LOADERS[backend](
            path,
            sr=sr,
            mono=mono,
            max_duration_s=max_duration_s,
            max_decode_bytes=max_decode_bytes,
        )

    # "auto": torchcodec → soundfile → PyAV, each called by its bare name so
    # monkeypatched tests take effect. ImportError (or, for soundfile, an
    # unsupported-format error) defers to the next backend, and a torchcodec
    # decode failure defers to soundfile only; anything else raises.
    if isinstance(path, BytesIO):
        path.seek(0)
    torchcodec_error: _CorruptAudioError | None = None
    try:
        return load_audio_torchcodec(
            path,
            sr=sr,
            mono=mono,
            max_duration_s=max_duration_s,
            max_decode_bytes=max_decode_bytes,
        )
    except ImportError as exc:
        logger.warning(
            "torchcodec unavailable (%r); falling back to soundfile/PyAV.", exc
        )
    except _CorruptAudioError as exc:
        # libsndfile does not use FFmpeg, so it may still decode this input;
        # FFmpeg-based PyAV would fail the same way and is skipped below.
        torchcodec_error = exc

    if isinstance(path, BytesIO):
        path.seek(0)
    try:
        return load_audio_soundfile(
            path,
            sr=sr,
            mono=mono,
            max_duration_s=max_duration_s,
            max_decode_bytes=max_decode_bytes,
        )
    except ImportError as exc:
        # Reach the LibsndfileError clause below only if exc is not an
        # ImportError — i.e. soundfile is a real module — so evaluating
        # ``soundfile.LibsndfileError`` here is safe even when soundfile is a
        # PlaceholderModule (which would make that attribute access raise).
        if torchcodec_error is not None:
            raise torchcodec_error from torchcodec_error.__cause__
        logger.error("Failed to load audio via soundfile: %r", exc)
    except soundfile.LibsndfileError as exc:
        if torchcodec_error is not None:
            raise torchcodec_error from torchcodec_error.__cause__
        # libsndfile covers fewer containers than FFmpeg, so defer only on a
        # format-detection failure; re-raise anything else (e.g. corrupt but
        # recognised) since PyAV would hit the same corruption.
        if exc.code not in _BAD_SF_CODES:
            raise

    # PyAV is terminal: nothing left to fall back to. Normalize an FFmpeg
    # failure to ValueError; let a missing soundfile/PyAV surface its
    # "install vllm[audio]" ImportError.
    if isinstance(path, BytesIO):
        path.seek(0)
    try:
        return load_audio_pyav(
            path,
            sr=sr,
            mono=mono,
            max_duration_s=max_duration_s,
            max_decode_bytes=max_decode_bytes,
        )
    except ImportError:
        raise
    except av.error.FFmpegError as exc:
        raise ValueError("Invalid or unsupported audio file.") from exc


class AudioMediaIO(MediaIO[tuple[npt.NDArray, float]]):
    """Configuration values can be user-provided either by --media-io-kwargs or
    by the runtime API field "media_io_kwargs". Ensure proper validation and
    error handling.
    """

    def __init__(
        self,
        *,
        decoded_budget: MediaDecodedBudget | None = None,
        max_filesize_mb: int | float | None = None,
        **kwargs,
    ) -> None:
        super().__init__(
            max_filesize_mb=(
                envs.VLLM_MAX_AUDIO_CLIP_FILESIZE_MB
                if max_filesize_mb is None
                else max_filesize_mb
            )
        )
        self.decoded_budget = decoded_budget

        # Allow per-server override of the audio decoding backend, e.g.:
        #   --media-io-kwargs '{"audio": {"audio_backend": "torchcodec"}}'
        # Validate eagerly so a misconfigured deployment fails at startup
        # rather than per request.
        backend = kwargs.pop("audio_backend", None)
        if backend is not None and backend not in AUDIO_BACKENDS:
            raise ValueError(
                f"Unknown audio_backend {backend!r}. "
                f"Available backends: {list(AUDIO_BACKENDS)}"
            )
        self.audio_backend = backend

        # `kwargs` contains custom arguments from
        # --media-io-kwargs for this modality, merged with
        # per-request runtime media_io_kwargs via merge_kwargs().
        # They can be passed to the underlying
        # media loaders (e.g. custom implementations)
        # for flexible control.
        self.kwargs = kwargs

    def load_bytes(self, data: bytes) -> tuple[npt.NDArray, float]:
        self._validate_encoded_size(len(data))
        return self._load_with_budget(BytesIO(data))

    def _load_with_budget(self, source: BytesIO | Path) -> tuple[npt.NDArray, float]:
        budget = self.decoded_budget
        if budget is None:
            return load_audio(
                source,
                sr=None,
                max_duration_s=envs.VLLM_MAX_AUDIO_DECODE_DURATION_S,
                max_decode_bytes=envs.VLLM_MAX_AUDIO_DECODE_BYTES,
                backend=self.audio_backend,
            )

        max_audio_decode_bytes: int | None = envs.VLLM_MAX_AUDIO_DECODE_BYTES
        if max_audio_decode_bytes == 0:
            max_audio_decode_bytes = None

        max_decode_bytes = max_audio_decode_bytes
        if max_decode_bytes is None:
            request_decode_limit = envs.VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES
            if request_decode_limit > 0:
                # With the per-audio cap disabled, keep the request-level
                # budget as the decoder's bound.
                max_decode_bytes = request_decode_limit

        if max_decode_bytes is None:
            return load_audio(
                source,
                sr=None,
                max_duration_s=envs.VLLM_MAX_AUDIO_DECODE_DURATION_S,
                max_decode_bytes=None,
                backend=self.audio_backend,
            )

        reserved = budget.reserve(max_decode_bytes)
        decoded_bytes = 0
        try:
            try:
                audio = load_audio(
                    source,
                    sr=None,
                    mono=False,
                    max_duration_s=envs.VLLM_MAX_AUDIO_DECODE_DURATION_S,
                    max_decode_bytes=reserved,
                    backend=self.audio_backend,
                )
            except ValueError as exc:
                if (
                    max_audio_decode_bytes is None or reserved < max_audio_decode_bytes
                ) and "VLLM_MAX_AUDIO_DECODE_BYTES" in str(exc):
                    raise ValueError(
                        "Request decoded media exceeds "
                        "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES."
                    ) from exc
                raise
            # Count the PCM the decoder allocated, before reducing channels:
            # a multi-channel clip peaks at the channel count times the mono
            # waveform the caller receives.
            decoded_bytes = audio[0].nbytes
            waveform, sample_rate = audio
            if waveform.ndim > 1:
                waveform = np.mean(waveform, axis=tuple(range(waveform.ndim - 1)))
            return waveform, sample_rate
        finally:
            budget.settle(reserved, decoded_bytes)

    def load_base64(
        self,
        media_type: str,
        data: str,
    ) -> tuple[npt.NDArray, float]:
        self._validate_base64_size(data)
        return self.load_bytes(pybase64.b64decode(data, validate=True))

    def load_file(self, filepath: Path) -> tuple[npt.NDArray, float]:
        self._validate_encoded_size(filepath.stat().st_size)
        return self._load_with_budget(filepath)

    def encode_base64(
        self,
        media: tuple[npt.NDArray, int],
        *,
        audio_format: str = "WAV",
    ) -> str:
        audio, sr = media

        with BytesIO() as buffer:
            soundfile.write(buffer, audio, sr, format=audio_format)
            data = buffer.getvalue()

        return pybase64.b64encode(data).decode("utf-8")


class AudioEmbeddingMediaIO(MediaIO[torch.Tensor]):
    """Configuration values can be user-provided either by --media-io-kwargs or
    by the runtime API field "media_io_kwargs". Ensure proper validation and
    error handling.
    """

    def __init__(self) -> None:
        super().__init__()

    def load_bytes(self, data: bytes) -> torch.Tensor:
        return load_torch_payload(data, parameter="audio_embeds")

    def load_base64(self, media_type: str, data: str) -> torch.Tensor:
        return self.load_bytes(pybase64.b64decode(data, validate=True))

    def load_file(self, filepath: Path) -> torch.Tensor:
        return self.load_bytes(filepath.read_bytes())

    def encode_base64(self, media: torch.Tensor) -> str:
        return tensor2base64(media)
