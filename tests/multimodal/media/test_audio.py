# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import threading
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pybase64 as base64
import pytest
import soundfile as sf

import vllm.envs as envs
from vllm.multimodal.media import AudioMediaIO
from vllm.multimodal.media import audio as audio_module
from vllm.multimodal.media.audio import (
    load_audio,
    load_audio_pyav,
    load_audio_soundfile,
    load_audio_torchcodec,
)
from vllm.multimodal.media.base import MediaDecodedBudget

from ...conftest import AudioTestAssets

pytestmark = pytest.mark.cpu_test

ASSETS_DIR = Path(__file__).parent.parent / "assets"
assert ASSETS_DIR.exists()


@pytest.fixture
def dummy_audio():
    return np.array([0.0, 0.1, 0.2, 0.3, 0.4], dtype=float)


@pytest.fixture
def dummy_audio_bytes(audio_assets: AudioTestAssets):
    with open(audio_assets[0].get_local_path(), "rb") as f:
        return f.read()


def test_audio_media_io_load_bytes(dummy_audio_bytes):
    audio_io = AudioMediaIO()
    out = audio_io.load_bytes(dummy_audio_bytes)
    assert isinstance(out[0], np.ndarray)
    assert out[1] == 16000


def _pcm_wav(num_channels: int, *, seconds: float = 0.1) -> bytes:
    sample_rate = 16000
    frames = int(sample_rate * seconds)
    data = np.full((frames, num_channels), 0.1, dtype=np.float32)
    buffer = BytesIO()
    sf.write(buffer, data, sample_rate, format="WAV", subtype="FLOAT")
    return buffer.getvalue()


@pytest.mark.parametrize("num_channels", [2, 8])
def test_decoded_budget_counts_the_multichannel_decode(num_channels):
    """The request budget must cover the PCM the decoder allocated, not the
    mono waveform the caller receives."""
    budget = MediaDecodedBudget()
    audio, _ = AudioMediaIO(decoded_budget=budget).load_bytes(_pcm_wav(num_channels))

    assert audio.ndim == 1
    assert budget.used == audio.nbytes * num_channels


def test_decoded_budget_aggregates_each_item_peak():
    budget = MediaDecodedBudget()
    audio_io = AudioMediaIO(decoded_budget=budget)

    first, _ = audio_io.load_bytes(_pcm_wav(2))
    after_first = budget.used
    second, _ = audio_io.load_bytes(_pcm_wav(2))

    assert after_first == first.nbytes * 2
    assert budget.used == first.nbytes * 2 + second.nbytes * 2


def test_audio_media_io_load_base64(dummy_audio_bytes):
    audio_io = AudioMediaIO()
    encoded = base64.b64encode(dummy_audio_bytes).decode("utf-8")
    out = audio_io.load_base64("audio/wav", encoded)
    assert isinstance(out[0], np.ndarray)
    assert out[1] == 16000


def test_audio_media_io_load_base64_rejects_malformed(dummy_audio_bytes):
    """Malformed base64 must surface as a ValueError so the server answers 400.
    Without strict decoding the bad characters are dropped, the garbage reaches
    libsndfile, and the client gets a 500 instead."""
    encoded = base64.b64encode(dummy_audio_bytes).decode("utf-8")
    malformed = encoded[:8] + "!!!@@@###" + encoded[8:]

    audio_io = AudioMediaIO()
    with pytest.raises(ValueError):
        audio_io.load_base64("audio/wav", malformed)


def test_audio_media_io_load_file(audio_assets: AudioTestAssets):
    audio_io = AudioMediaIO()
    path = audio_assets[0].get_local_path()
    out = audio_io.load_file(path)
    assert isinstance(out[0], np.ndarray)
    assert out[1] == 16000


def test_audio_media_io_encode_base64(dummy_audio):
    audio_io = AudioMediaIO()
    media = (dummy_audio, 16000)
    with patch("soundfile.write") as mock_write:

        def write_to_buffer(buffer, *_args, **_kwargs):
            buffer.write(b"dummy_wav_data")

        mock_write.side_effect = write_to_buffer

        out = audio_io.encode_base64(media)
        decoded = base64.b64decode(out)
        assert decoded == b"dummy_wav_data"
        mock_write.assert_called_once()


def test_load_audio_max_duration_respected(dummy_audio_bytes):
    """Valid audio within the duration limit should load successfully."""
    y, sr = load_audio(BytesIO(dummy_audio_bytes), sr=None, max_duration_s=3600)
    assert isinstance(y, np.ndarray)
    assert len(y) > 0


def test_load_audio_max_duration_rejected(dummy_audio_bytes):
    """Audio exceeding the duration limit must be rejected during decode."""
    with pytest.raises(ValueError, match="exceeds maximum allowed duration"):
        load_audio(BytesIO(dummy_audio_bytes), sr=None, max_duration_s=0.0001)


@pytest.mark.parametrize("backend", ["soundfile", "pyav", "torchcodec"])
@pytest.mark.parametrize(
    "duration_limit,decode_limit",
    [(0, 256 * 1024 * 1024), (600, 0), (0, 0)],
    ids=["duration", "decoded-bytes", "both"],
)
def test_load_audio_zero_decode_limits_are_disabled(
    backend, duration_limit, decode_limit, dummy_audio_bytes, monkeypatch
):
    """Zero decode limits are disabled consistently across backends."""
    if backend == "torchcodec":

        class FakeSamples:
            sample_rate = 16000

            def __init__(self):
                self.data = audio_module.torch.zeros(
                    (1, 1600), dtype=audio_module.torch.float32
                )

        class FakeMetadata:
            duration_seconds = 0.1
            sample_rate = 16000
            num_channels = 1
            codec = "pcm_s16le"

        class FakeDecoder:
            metadata = FakeMetadata()

            def __init__(self, _path, sample_rate=None):
                assert sample_rate is None

            @staticmethod
            def get_all_samples():
                return FakeSamples()

            @staticmethod
            def get_samples_played_in_range(_start, _end):
                return FakeSamples()

        monkeypatch.setattr(audio_module, "AudioDecoder", FakeDecoder)

    audio, sample_rate = load_audio(
        BytesIO(dummy_audio_bytes),
        sr=None,
        max_duration_s=duration_limit,
        max_decode_bytes=decode_limit,
        backend=backend,
    )

    assert audio.size > 0
    assert sample_rate == 16000


def test_audio_media_io_from_video(video_assets):
    audio_io = AudioMediaIO()
    video_path = video_assets[0].video_path
    with open(video_path, "rb") as f:
        audio, sr = audio_io.load_bytes(f.read())
    audio_ref, sr_ref = load_audio(video_path, sr=None)
    assert sr == sr_ref
    np.testing.assert_allclose(audio_ref, audio, atol=1e-4)


def _make_flac_bytes(frames: int, channels: int, samplerate: int) -> bytes:
    """Create a minimal FLAC file in memory for testing."""
    data = np.zeros((frames, channels), dtype=np.int16)
    buf = BytesIO()
    sf.write(buf, data, samplerate, format="FLAC")
    return buf.getvalue()


@pytest.mark.skip_global_cleanup
def test_request_budget_remains_enforced_when_audio_decode_limit_disabled(
    monkeypatch,
):
    monkeypatch.setattr(envs, "VLLM_MAX_AUDIO_DECODE_DURATION_S", 0)
    monkeypatch.setattr(envs, "VLLM_MAX_AUDIO_DECODE_BYTES", 0)
    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", 384)
    clip = _make_flac_bytes(frames=64, channels=1, samplerate=16000)
    audio_io = AudioMediaIO(
        audio_backend="soundfile", decoded_budget=MediaDecodedBudget()
    )

    audio, sample_rate = audio_io.load_bytes(clip)
    assert sample_rate == 16000
    assert audio.nbytes == 256

    with pytest.raises(ValueError, match="VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES"):
        audio_io.load_bytes(clip)


@pytest.mark.skip_global_cleanup
def test_request_budget_allows_parallel_audio_decodes(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", 512)
    monkeypatch.setattr(envs, "VLLM_MAX_AUDIO_DECODE_BYTES", 256)
    budget = MediaDecodedBudget()
    audio_io = AudioMediaIO(decoded_budget=budget)
    decoding = threading.Barrier(2)

    def decode(*args, **kwargs):
        assert kwargs["max_decode_bytes"] == 256
        decoding.wait(timeout=5)
        return np.zeros(32, dtype=np.float32), 16000

    with (
        patch.object(audio_module, "load_audio", side_effect=decode),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        results = list(pool.map(audio_io.load_bytes, [b"a", b"b"]))

    assert len(results) == 2
    assert budget.used == 256


@pytest.mark.skip_global_cleanup
def test_request_budget_waits_for_inflight_audio_decode(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", 256)
    monkeypatch.setattr(envs, "VLLM_MAX_AUDIO_DECODE_BYTES", 256)
    budget = MediaDecodedBudget()
    audio_io = AudioMediaIO(decoded_budget=budget)
    decoding = threading.Event()
    finish_decoding = threading.Event()
    second_reservation = threading.Event()
    reserve = budget.reserve
    decode_calls = 0

    def track_reservation(max_bytes):
        if decoding.is_set():
            second_reservation.set()
        return reserve(max_bytes)

    def decode(*args, **kwargs):
        nonlocal decode_calls
        decode_calls += 1
        decoding.set()
        assert finish_decoding.wait(timeout=5)
        return np.zeros(64, dtype=np.float32), 16000

    with (
        patch.object(budget, "reserve", side_effect=track_reservation),
        patch.object(audio_module, "load_audio", side_effect=decode),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        first = pool.submit(audio_io.load_bytes, b"a")
        assert decoding.wait(timeout=5)
        second = pool.submit(audio_io.load_bytes, b"b")
        try:
            assert second_reservation.wait(timeout=5)
        finally:
            finish_decoding.set()
        first.result(timeout=5)
        with pytest.raises(ValueError, match="VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES"):
            second.result(timeout=5)

    assert decode_calls == 1
    assert budget.used == 256


@pytest.mark.skip_global_cleanup
def test_request_budget_releases_failed_audio_reservation(monkeypatch):
    monkeypatch.setattr(envs, "VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES", 256)
    monkeypatch.setattr(envs, "VLLM_MAX_AUDIO_DECODE_BYTES", 256)
    budget = MediaDecodedBudget()
    audio_io = AudioMediaIO(decoded_budget=budget)
    audio = (np.zeros(64, dtype=np.float32), 16000)

    with patch.object(
        audio_module, "load_audio", side_effect=[ValueError("invalid audio"), audio]
    ):
        with pytest.raises(ValueError, match="invalid audio"):
            audio_io.load_bytes(b"a")
        assert audio_io.load_bytes(b"b")[0].nbytes == 256

    assert budget.used == 256


def test_small_file_passes_memory_guard():
    """A small valid file should pass both duration and memory guards."""
    payload = _make_flac_bytes(frames=16000, channels=1, samplerate=16000)
    y, sr = load_audio_soundfile(
        BytesIO(payload),
        sr=None,
        max_duration_s=600,
        max_decode_bytes=256 * 1024 * 1024,
    )
    assert isinstance(y, np.ndarray)
    assert len(y) == 16000


def test_memory_guard_rejects_large_allocation():
    """A file whose frames*channels*4 exceeds the byte limit must be
    rejected before allocating the buffer."""
    # 100_000 frames * 8 channels * 4 bytes = 3.2 MB
    payload = _make_flac_bytes(frames=100_000, channels=8, samplerate=48000)
    # Set limit to 1 MiB — should reject
    with pytest.raises(ValueError, match="VLLM_MAX_AUDIO_DECODE_BYTES"):
        load_audio_soundfile(
            BytesIO(payload),
            sr=None,
            max_duration_s=600,
            max_decode_bytes=1 * 1024 * 1024,
        )


def test_forged_samplerate_rejected_by_memory_guard():
    """The PoC scenario: high sample rate fools the duration guard but
    the memory guard catches the large frame*channel allocation."""
    # Forged high sample rate: 655350 Hz, 8 channels, 1M frames
    # Duration guard sees: 1_000_000 / 655_350 = 1.5s → passes
    # Memory: 1_000_000 * 8 * 4 = 32 MB
    payload = _make_flac_bytes(frames=1_000_000, channels=8, samplerate=655350)
    # Set memory limit to 16 MiB — below the 32 MB allocation
    with pytest.raises(ValueError, match="VLLM_MAX_AUDIO_DECODE_BYTES"):
        load_audio_soundfile(
            BytesIO(payload),
            sr=None,
            max_duration_s=600,
            max_decode_bytes=16 * 1024 * 1024,
        )


def test_load_audio_threads_max_decode_bytes():
    """Verify load_audio passes max_decode_bytes through to backend."""
    # 50_000 frames * 4 channels * 4 bytes = 800 KB
    payload = _make_flac_bytes(frames=50_000, channels=4, samplerate=44100)
    # Limit of 512 KB should reject
    with pytest.raises(ValueError, match="VLLM_MAX_AUDIO_DECODE_BYTES"):
        load_audio(
            BytesIO(payload),
            sr=None,
            max_duration_s=600,
            max_decode_bytes=512 * 1024,
        )


@pytest.mark.parametrize("backend", ["soundfile", "pyav", "torchcodec"])
def test_load_audio_backend_matches_default(backend, dummy_audio_bytes):
    """Every explicit backend must decode to the same samples as `auto`."""
    if backend == "torchcodec":
        pytest.importorskip("torchcodec")
    ref_audio, ref_sr = load_audio(BytesIO(dummy_audio_bytes), sr=None)
    audio, sr = load_audio(BytesIO(dummy_audio_bytes), sr=None, backend=backend)
    assert sr == ref_sr
    if backend == "torchcodec":
        # Vorbis encoder padding is trimmed, so torchcodec must match the
        # soundfile reference exactly, including the waveform length.
        assert audio.shape == ref_audio.shape
        np.testing.assert_allclose(ref_audio, audio, atol=1e-4)
        return
    # Decoders disagree only on codec encoder-delay/padding, so PyAV may
    # emit a few extra trailing samples (e.g. ~192 for Ogg Vorbis). Compare
    # the overlapping region, which must agree to float32 precision.
    n = min(ref_audio.shape[-1], audio.shape[-1])
    assert n > 0
    np.testing.assert_allclose(ref_audio[:n], audio[:n], atol=1e-4)


def test_load_audio_pyav_deinterleaves_packed_stereo():
    """Packed frames are (1, samples * channels); decode stereo correctly."""
    frames = 1600
    stereo = np.tile(np.array([0.25, -0.25], dtype=np.float32), (frames, 1))
    buffer = BytesIO()
    sf.write(buffer, stereo, 16000, format="WAV", subtype="FLOAT")

    audio, sr = load_audio_pyav(BytesIO(buffer.getvalue()), sr=None)
    assert sr == 16000
    assert audio.shape == (frames,)
    np.testing.assert_allclose(audio, 0.0, atol=1e-4)

    channels, _ = load_audio_pyav(BytesIO(buffer.getvalue()), sr=None, mono=False)
    assert channels.shape == (2, frames)
    np.testing.assert_allclose(channels[0], 0.25, atol=1e-4)
    np.testing.assert_allclose(channels[1], -0.25, atol=1e-4)


@pytest.mark.parametrize(
    "subtype,sr,mono",
    [
        ("PCM_16", None, True),
        ("PCM_16", None, False),
        ("PCM_16", 16000, True),
        ("PCM_U8", None, True),
        ("PCM_U8", 16000, False),
    ],
)
def test_load_audio_pyav_normalizes_native_pcm(subtype, sr, mono):
    """Native-rate integer PCM must be normalized to float32 before averaging."""
    samples = np.array(
        [[-0.5, 0.25], [0.0, -0.5], [0.5, 0.0], [0.25, 0.5]],
        dtype=np.float32,
    )
    buf = BytesIO()
    sf.write(buf, samples, 16000, format="WAV", subtype=subtype)
    buf.seek(0)

    audio, sample_rate = load_audio(buf, sr=sr, mono=mono, backend="pyav")

    expected = samples.mean(axis=1) if mono else samples.T
    assert sample_rate == 16000
    assert audio.dtype == np.float32
    assert audio.shape == expected.shape
    np.testing.assert_allclose(audio, expected, atol=1e-7)


def test_audio_media_io_pyav_normalizes_unsigned_pcm():
    """AudioMediaIO(audio_backend='pyav') must preserve unsigned PCM silence."""
    samples = np.array([-0.5, 0.0, 0.5], dtype=np.float32)
    buf = BytesIO()
    sf.write(buf, samples, 16000, format="WAV", subtype="PCM_U8")

    audio, sample_rate = AudioMediaIO(audio_backend="pyav").load_bytes(buf.getvalue())

    assert sample_rate == 16000
    assert audio.dtype == np.float32
    assert audio.shape == samples.shape
    np.testing.assert_allclose(audio, samples, atol=1e-7)


def test_load_audio_pyav_normalizes_8ch_pcm16():
    """Packed 8-channel PCM16 must preserve per-channel amplitudes and mono mean."""
    frames = 64
    channel_levels = np.array(
        [-0.75, -0.5, -0.25, -0.125, 0.125, 0.25, 0.5, 0.625],
        dtype=np.float32,
    )
    ramp = np.linspace(0.5, 1.0, frames, dtype=np.float32)[:, None]
    samples = ramp * channel_levels[None, :]
    buf = BytesIO()
    sf.write(buf, samples, 16000, format="WAV", subtype="PCM_16")
    raw = buf.getvalue()

    ref_multi, ref_sr = load_audio_soundfile(BytesIO(raw), sr=None, mono=False)
    av_multi, av_sr = load_audio_pyav(BytesIO(raw), sr=None, mono=False)
    assert av_sr == ref_sr == 16000
    assert av_multi.dtype == np.float32
    assert av_multi.shape == (8, frames)
    np.testing.assert_allclose(av_multi, ref_multi, atol=1e-6)

    ref_mono, _ = load_audio_soundfile(BytesIO(raw), sr=None, mono=True)
    av_mono, _ = load_audio_pyav(BytesIO(raw), sr=None, mono=True)
    assert av_mono.dtype == np.float32
    assert av_mono.shape == (frames,)
    np.testing.assert_allclose(av_mono, ref_mono, atol=1e-6)


@pytest.mark.parametrize(
    "fmt,subtype",
    [
        ("WAV", "PCM_24"),
        ("WAV", "PCM_32"),
        ("WAV", "FLOAT"),
        ("WAV", "DOUBLE"),
        ("FLAC", "PCM_16"),
        ("FLAC", "PCM_24"),
    ],
)
def test_load_audio_pyav_matches_soundfile_across_pcm_formats(fmt, subtype):
    """PyAV native-rate decoding must match soundfile across PCM and float formats."""
    samples = np.array(
        [[-0.75, 0.25], [-0.25, -0.5], [0.0, 0.125], [0.5, 0.75]],
        dtype=np.float32,
    )
    buf = BytesIO()
    sf.write(buf, samples, 16000, format=fmt, subtype=subtype)
    raw = buf.getvalue()

    ref_multi, ref_sr = load_audio_soundfile(BytesIO(raw), sr=None, mono=False)
    av_multi, av_sr = load_audio_pyav(BytesIO(raw), sr=None, mono=False)
    assert av_sr == ref_sr == 16000
    assert av_multi.dtype == np.float32
    assert av_multi.shape == ref_multi.shape
    np.testing.assert_allclose(av_multi, ref_multi, atol=1e-6)

    ref_mono, _ = load_audio_soundfile(BytesIO(raw), sr=None, mono=True)
    av_mono, _ = load_audio_pyav(BytesIO(raw), sr=None, mono=True)
    assert av_mono.dtype == np.float32
    assert av_mono.shape == ref_mono.shape
    np.testing.assert_allclose(av_mono, ref_mono, atol=1e-6)


@pytest.mark.parametrize("sample_fmt", ["s16p", "s32p"])
def test_load_audio_pyav_normalizes_planar_pcm(sample_fmt):
    """Planar integer frames (e.g. ALAC s16p/s32p) must also be normalized."""
    av = pytest.importorskip("av")
    expected = np.array(
        [[0.5, -0.5, 0.0, 0.25], [-0.25, 0.5, 0.0, -0.5]],
        dtype=np.float32,
    )
    int_samples = (expected * (1 << 15)).astype(np.int16)
    if sample_fmt == "s32p":
        int_samples = int_samples.astype(np.int32) << 16

    buf = BytesIO()
    with av.open(buf, mode="w", format="ipod") as out_container:
        stream = out_container.add_stream("alac", rate=16000)
        stream.codec_context.format = sample_fmt
        stream.codec_context.layout = "stereo"
        frame = av.AudioFrame.from_ndarray(
            int_samples, format=sample_fmt, layout="stereo"
        )
        frame.sample_rate = 16000
        for packet in stream.encode(frame):
            out_container.mux(packet)
        for packet in stream.encode(None):
            out_container.mux(packet)

    audio, sr = load_audio_pyav(BytesIO(buf.getvalue()), sr=None, mono=False)
    assert sr == 16000
    assert audio.dtype == np.float32
    assert audio.shape == expected.shape
    np.testing.assert_allclose(audio, expected, atol=1e-7)


def test_load_audio_pyav_pcm_decode_budget():
    """Decode budget must account for normalized float32 PCM before downmixing."""
    # 64 frames * 2 channels: 256 bytes raw int16, 512 bytes normalized float32.
    samples = np.full((64, 2), 0.25, dtype=np.float32)
    buf = BytesIO()
    sf.write(buf, samples, 16000, format="WAV", subtype="PCM_16")
    raw = buf.getvalue()

    for mono in (False, True):
        with pytest.raises(ValueError, match="VLLM_MAX_AUDIO_DECODE_BYTES"):
            load_audio_pyav(BytesIO(raw), sr=None, mono=mono, max_decode_bytes=511)

        audio, sr = load_audio_pyav(
            BytesIO(raw), sr=None, mono=mono, max_decode_bytes=512
        )
        assert sr == 16000
        assert audio.dtype == np.float32
        np.testing.assert_allclose(audio, 0.25, atol=1e-6)

    audio, _ = load_audio_pyav(BytesIO(raw), sr=None, mono=True, max_decode_bytes=0)
    assert audio.shape == (64,)

    budget = MediaDecodedBudget()
    audio, sr = AudioMediaIO(audio_backend="pyav", decoded_budget=budget).load_bytes(
        raw
    )
    assert sr == 16000
    assert audio.shape == (64,)
    assert budget.used == 512
    np.testing.assert_allclose(audio, 0.25, atol=1e-6)


def test_load_audio_default_preserves_vorbis_length(dummy_audio_bytes):
    """Default decoding must not append Vorbis padding to the speech waveform."""
    expected, expected_sr = load_audio_soundfile(BytesIO(dummy_audio_bytes), sr=None)
    audio, sr = load_audio(BytesIO(dummy_audio_bytes), sr=None)
    assert sr == expected_sr
    assert audio.shape == expected.shape


def test_load_audio_torchcodec_preserves_vorbis_length(dummy_audio_bytes):
    """Torchcodec must trim Vorbis trailing padding even on FFmpeg < 5.0,
    matching the soundfile reference exactly."""
    pytest.importorskip("torchcodec")
    expected, expected_sr = load_audio_soundfile(BytesIO(dummy_audio_bytes), sr=None)
    audio, sr = load_audio_torchcodec(BytesIO(dummy_audio_bytes), sr=None)
    assert sr == expected_sr
    assert audio.shape == expected.shape
    np.testing.assert_allclose(audio, expected, atol=1e-4)


def test_load_audio_unknown_backend_rejected(dummy_audio_bytes):
    """An unknown backend must fail loudly instead of silently degrading."""
    with pytest.raises(ValueError, match="Unknown audio backend"):
        load_audio(BytesIO(dummy_audio_bytes), sr=None, backend="not_a_backend")


def test_load_audio_auto_falls_back_without_torchcodec(dummy_audio_bytes):
    """`auto` must fall back to the soundfile → PyAV chain when torchcodec
    is not importable."""
    ref_audio, ref_sr = load_audio_soundfile(BytesIO(dummy_audio_bytes), sr=None)
    with patch.object(audio_module, "load_audio_torchcodec", side_effect=ImportError):
        audio, sr = load_audio(BytesIO(dummy_audio_bytes), sr=None, backend="auto")
    assert sr == ref_sr
    np.testing.assert_array_equal(ref_audio, audio)


def test_load_audio_auto_falls_back_without_ffmpeg(dummy_audio_bytes):
    """Torchcodec installed but system ffmpeg missing (`AudioDecoder is None`)
    must surface as ImportError so `auto` falls back to soundfile → PyAV."""
    ref_audio, ref_sr = load_audio_soundfile(BytesIO(dummy_audio_bytes), sr=None)
    with patch.object(audio_module, "AudioDecoder", None):
        with pytest.raises(ImportError, match="torchcodec audio backend"):
            load_audio_torchcodec(BytesIO(dummy_audio_bytes), sr=None)
        audio, sr = load_audio(BytesIO(dummy_audio_bytes), sr=None, backend="auto")
    assert sr == ref_sr
    np.testing.assert_array_equal(ref_audio, audio)


def test_load_audio_auto_falls_back_when_libtorchcodec_unloadable(
    dummy_audio_bytes,
):
    """Torchcodec loads its ffmpeg-backed core lazily at decoder construction;
    a "Could not load libtorchcodec" RuntimeError there (no system ffmpeg)
    must also surface as ImportError so `auto` falls back."""

    class _UnloadableDecoder:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("Could not load libtorchcodec. Likely causes: ...")

    ref_audio, ref_sr = load_audio_soundfile(BytesIO(dummy_audio_bytes), sr=None)
    with patch.object(audio_module, "AudioDecoder", _UnloadableDecoder):
        with pytest.raises(ImportError, match="torchcodec audio backend"):
            load_audio_torchcodec(BytesIO(dummy_audio_bytes), sr=None)
        audio, sr = load_audio(BytesIO(dummy_audio_bytes), sr=None, backend="auto")
    assert sr == ref_sr
    np.testing.assert_array_equal(ref_audio, audio)


def test_audio_media_io_audio_backend_kwarg(dummy_audio_bytes):
    """`audio_backend` selects the backend; unknown values fail at init."""
    audio, sr = AudioMediaIO(audio_backend="pyav").load_bytes(dummy_audio_bytes)
    assert isinstance(audio, np.ndarray)
    assert sr == 16000
    with pytest.raises(ValueError, match="Unknown audio_backend"):
        AudioMediaIO(audio_backend="not_a_backend")


def test_torchcodec_max_duration_rejected(dummy_audio_bytes):
    """The decompression-bomb duration guard must hold for torchcodec too."""
    pytest.importorskip("torchcodec")
    with pytest.raises(ValueError, match="exceeds maximum allowed duration"):
        load_audio_torchcodec(
            BytesIO(dummy_audio_bytes), sr=None, max_duration_s=0.0001
        )


def test_torchcodec_max_decode_bytes_rejected(dummy_audio_bytes):
    """The decompression-bomb memory guard must hold for torchcodec too."""
    pytest.importorskip("torchcodec")
    audio, _ = load_audio_torchcodec(BytesIO(dummy_audio_bytes), sr=None)
    with pytest.raises(ValueError, match="VLLM_MAX_AUDIO_DECODE_BYTES"):
        load_audio_torchcodec(
            BytesIO(dummy_audio_bytes),
            sr=None,
            max_decode_bytes=audio.nbytes - 1,
        )
