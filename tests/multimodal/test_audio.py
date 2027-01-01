# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# test_audio.py
import math
from unittest.mock import patch

import numpy as np
import pytest
import torch

from vllm.multimodal.audio import (
    _MAX_TORCHAUDIO_KERNEL_ELEMS,
    MONO_AUDIO_SPEC,
    PASSTHROUGH_AUDIO_SPEC,
    AudioResampler,
    AudioSpec,
    ChannelReduction,
    _bounded_resample_rates,
    _get_torchaudio_resampler,
    _polyphase_kernel_elems,
    normalize_audio,
    reduce_channels_to_mono,
    resample_audio_pyav,
    resample_audio_scipy,
    resample_audio_torchaudio,
    split_audio,
)


@pytest.fixture
def dummy_audio():
    return np.array([0.0, 0.1, 0.2, 0.3, 0.4], dtype=float)


def test_resample_audio_pyav(dummy_audio):
    out_down = resample_audio_pyav(dummy_audio, orig_sr=4, target_sr=2)
    out_up = resample_audio_pyav(dummy_audio, orig_sr=2, target_sr=4)
    out_same = resample_audio_pyav(dummy_audio, orig_sr=4, target_sr=4)

    assert len(out_down) == 3
    assert len(out_up) == 10
    assert np.all(out_same == dummy_audio)


def test_resample_audio_scipy(dummy_audio):
    out_down = resample_audio_scipy(dummy_audio, orig_sr=4, target_sr=2)
    out_up = resample_audio_scipy(dummy_audio, orig_sr=2, target_sr=4)
    out_same = resample_audio_scipy(dummy_audio, orig_sr=4, target_sr=4)

    assert len(out_down) == 3
    assert len(out_up) == 10
    assert np.all(out_same == dummy_audio)


def test_resample_audio_scipy_non_integer_ratio(dummy_audio):
    out = resample_audio_scipy(dummy_audio, orig_sr=5, target_sr=3)

    expected_len = int(round(len(dummy_audio) * 3 / 5))
    assert len(out) == expected_len

    assert isinstance(out, np.ndarray)
    assert np.isfinite(out).all()


def test_resample_audio_scipy_non_divisible_sample_rates():
    audio = np.arange(441, dtype=float)
    out = resample_audio_scipy(audio, orig_sr=44100, target_sr=16000)

    expected_len = math.ceil(len(audio) * 16000 / 44100)
    assert len(out) == expected_len

    assert isinstance(out, np.ndarray)
    assert np.isfinite(out).all()


def test_resample_audio_scipy_resamples_last_axis_for_multichannel():
    audio = np.arange(2 * 441, dtype=float).reshape(2, 441)
    out = resample_audio_scipy(audio, orig_sr=44100, target_sr=16000)

    expected_len = math.ceil(audio.shape[-1] * 16000 / 44100)
    assert out.shape == (2, expected_len)
    assert np.isfinite(out).all()


def test_resample_audio_torchaudio(dummy_audio):
    out_down = resample_audio_torchaudio(dummy_audio, orig_sr=4, target_sr=2)
    out_up = resample_audio_torchaudio(dummy_audio, orig_sr=2, target_sr=4)
    out_same = resample_audio_torchaudio(dummy_audio, orig_sr=4, target_sr=4)

    assert len(out_down) == 3
    assert len(out_up) == 10
    assert np.all(out_same == dummy_audio)


def test_resample_audio_torchaudio_non_divisible_sample_rates():
    audio = np.arange(441, dtype=float)
    out = resample_audio_torchaudio(audio, orig_sr=44100, target_sr=16000)

    expected_len = math.ceil(len(audio) * 16000 / 44100)
    assert len(out) == expected_len

    assert isinstance(out, np.ndarray)
    assert np.isfinite(out).all()


def test_resample_audio_torchaudio_resamples_last_axis_for_multichannel():
    audio = np.arange(2 * 441, dtype=float).reshape(2, 441)
    out = resample_audio_torchaudio(audio, orig_sr=44100, target_sr=16000)

    expected_len = math.ceil(audio.shape[-1] * 16000 / 44100)
    assert out.shape == (2, expected_len)
    assert np.isfinite(out).all()


def test_resample_audio_torchaudio_short_input_needs_no_padding():
    # Unlike the PyAV resampler, torchaudio produces output for inputs
    # shorter than libswresample's minimum frame size.
    audio = np.arange(8, dtype=float)
    out = resample_audio_torchaudio(audio, orig_sr=44100, target_sr=16000)

    assert len(out) == math.ceil(len(audio) * 16000 / 44100)
    assert np.isfinite(out).all()


def test_audio_resampler_pyav_calls_resample(dummy_audio):
    resampler = AudioResampler(target_sr=22050, method="pyav")
    with patch("vllm.multimodal.audio.resample_audio_pyav") as mock_resample:
        mock_resample.return_value = dummy_audio
        out = resampler.resample(dummy_audio, orig_sr=44100)
        mock_resample.assert_called_once_with(
            dummy_audio, orig_sr=44100, target_sr=22050
        )
        assert np.all(out == dummy_audio)


def test_audio_resampler_scipy_calls_resample(dummy_audio):
    resampler = AudioResampler(target_sr=22050, method="scipy")
    with patch("vllm.multimodal.audio.resample_audio_scipy") as mock_resample:
        mock_resample.return_value = dummy_audio
        out = resampler.resample(dummy_audio, orig_sr=44100)
        mock_resample.assert_called_once_with(
            dummy_audio, orig_sr=44100, target_sr=22050
        )
        assert np.all(out == dummy_audio)


def test_audio_resampler_torchaudio(dummy_audio):
    resampler = AudioResampler(target_sr=22050, method="torchaudio")
    out_down = resampler.resample(dummy_audio, orig_sr=44100)

    expected_len = math.ceil(len(dummy_audio) * 22050 / 44100)
    assert len(out_down) == expected_len
    assert np.isfinite(out_down).all()


_STANDARD_CAPTURE_RATES = (
    8000,
    11025,
    16000,
    22050,
    24000,
    32000,
    44100,
    48000,
    88200,
    96000,
    192000,
)


@pytest.mark.parametrize("orig_sr", _STANDARD_CAPTURE_RATES)
@pytest.mark.parametrize("target_sr", (16000, 24000, 44100, 48000))
def test_bounded_resample_rates_keeps_standard_pairs(orig_sr, target_sr):
    assert _bounded_resample_rates(orig_sr, target_sr) == (orig_sr, target_sr)


@pytest.mark.parametrize(
    ("orig_sr", "target_sr"),
    [
        (16001, 16000),
        (44101, 16000),
        (22051, 16000),
        (48001, 16000),
    ],
)
def test_bounded_resample_rates_caps_coprime_kernel(orig_sr, target_sr):
    assert _polyphase_kernel_elems(orig_sr, target_sr) > _MAX_TORCHAUDIO_KERNEL_ELEMS
    bounded_orig, bounded_target = _bounded_resample_rates(orig_sr, target_sr)
    assert (
        _polyphase_kernel_elems(bounded_orig, bounded_target)
        <= _MAX_TORCHAUDIO_KERNEL_ELEMS
    )


def test_bounded_resample_rates_rejects_non_positive():
    with pytest.raises(ValueError, match="positive integers"):
        _bounded_resample_rates(0, 16000)
    with pytest.raises(ValueError, match="positive integers"):
        _bounded_resample_rates(16000, -1)


def test_coprime_header_rate_does_not_build_unbounded_kernel(dummy_audio):
    with patch("vllm.multimodal.audio._get_torchaudio_resampler") as mock_get:
        out = resample_audio_torchaudio(dummy_audio, orig_sr=16001, target_sr=16000)
        mock_get.assert_not_called()
        np.testing.assert_array_equal(out, dummy_audio)


def test_parser_coprime_header_rate_does_not_build_unbounded_kernel():
    from vllm.multimodal.parse import MultiModalDataParser

    audio = np.zeros(1600, dtype=np.float32)
    parser = MultiModalDataParser(target_sr=16000)
    with patch("vllm.multimodal.audio._get_torchaudio_resampler") as mock_get:
        result = parser._parse_audio_data((audio, 16001))
        mock_get.assert_not_called()
        assert result is not None
        np.testing.assert_array_equal(result.get(0), audio)


def test_parser_near_standard_rate_uses_bounded_kernel():
    from vllm.multimodal.parse import MultiModalDataParser

    audio = np.zeros(1600, dtype=np.float32)
    parser = MultiModalDataParser(target_sr=16000)
    with patch("vllm.multimodal.audio._get_torchaudio_resampler") as mock_get:
        mock_get.return_value.return_value.numpy.return_value = audio
        parser._parse_audio_data((audio, 44101))
        mock_get.assert_called_once()
        orig_sr, target_sr = mock_get.call_args[0]
        assert (
            _polyphase_kernel_elems(orig_sr, target_sr) <= _MAX_TORCHAUDIO_KERNEL_ELEMS
        )


def test_resample_audio_torchaudio_caches_kernel():
    # The sinc kernel is rebuilt per (orig_sr, target_sr) pair; repeated
    # requests at the same pair must reuse the cached one.
    _get_torchaudio_resampler.cache_clear()
    audio = np.arange(441, dtype=float)

    resample_audio_torchaudio(audio, orig_sr=44100, target_sr=16000)
    resample_audio_torchaudio(audio, orig_sr=44100, target_sr=16000)
    resample_audio_torchaudio(audio, orig_sr=48000, target_sr=16000)

    info = _get_torchaudio_resampler.cache_info()
    assert info.misses == 2
    assert info.hits == 1


def test_resample_audio_torchaudio_preserves_mkldnn():
    """resample_audio_torchaudio must not toggle the process-global mkldnn flag."""
    if not torch.backends.mkldnn.is_available():
        pytest.skip("oneDNN / mkldnn not available")
    assert torch.backends.mkldnn.enabled

    observed_mkldnn: list[bool] = []
    resampler = _get_torchaudio_resampler(48000, 16000)
    handle = resampler.register_forward_pre_hook(
        lambda _mod, _inp: observed_mkldnn.append(torch.backends.mkldnn.enabled)
    )
    try:
        audio = np.zeros(4800, dtype=np.float32)
        resample_audio_torchaudio(audio, orig_sr=48000, target_sr=16000)
    finally:
        handle.remove()

    assert observed_mkldnn == [True]
    assert torch.backends.mkldnn.enabled


def test_audio_resampler_default_is_torchaudio():
    # Deliberate behavior change: torchaudio is the default resampling backend
    # for both AudioResampler and the data parser that wraps it.
    assert AudioResampler(target_sr=16000).method == "torchaudio"

    from vllm.multimodal.parse import MultiModalDataParser

    parser = MultiModalDataParser(target_sr=16000)
    assert parser.audio_resampler.method == "torchaudio"


def test_audio_resampler_invalid_method(dummy_audio):
    # Validated eagerly so a bad method fails at construction, not on the
    # first audio request.
    with pytest.raises(ValueError, match="Invalid resampling method"):
        AudioResampler(target_sr=22050, method="invalid")


def test_audio_resampler_no_target_sr(dummy_audio):
    resampler = AudioResampler(target_sr=None)
    with pytest.raises(RuntimeError):
        resampler.resample(dummy_audio, orig_sr=44100)


# ============================================================
# Tests for normalize_audio function
# ============================================================


class TestNormalizeAudio:
    """Tests for normalize_audio function with different specs."""

    def test_passthrough_preserves_audio(self):
        """Passthrough spec should not modify audio."""
        stereo = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
        result = normalize_audio(stereo, PASSTHROUGH_AUDIO_SPEC)
        np.testing.assert_array_equal(result, stereo)

    def test_mono_spec_with_numpy_stereo(self):
        """Mono spec should reduce stereo numpy array to 1D."""
        stereo = np.array([[1.0, 2.0], [-1.0, 0.0]], dtype=np.float32)
        result = normalize_audio(stereo, MONO_AUDIO_SPEC)
        assert result.ndim == 1
        np.testing.assert_array_almost_equal(result, [0.0, 1.0])

    def test_mono_spec_with_torch_stereo(self):
        """Mono spec should reduce stereo torch tensor to 1D."""
        stereo = torch.tensor([[1.0, 2.0], [-1.0, 0.0]])
        result = normalize_audio(stereo, MONO_AUDIO_SPEC)
        assert result.ndim == 1
        torch.testing.assert_close(result, torch.tensor([0.0, 1.0]))

    @pytest.mark.parametrize("shape", [(3,), (1, 3), (3, 1), (1, 1)])
    def test_mono_passthrough_for_numpy(self, shape):
        """Mono output is 1D, including audio with an explicit channel axis."""
        mono = np.arange(max(shape), dtype=np.float32)
        result = normalize_audio(mono.reshape(shape), MONO_AUDIO_SPEC)
        assert result.ndim == 1
        np.testing.assert_array_equal(result, mono)

    @pytest.mark.parametrize("shape", [(3,), (1, 3), (3, 1), (1, 1)])
    def test_mono_passthrough_for_torch(self, shape):
        """Mono output is 1D, including audio with an explicit channel axis."""
        mono = torch.arange(max(shape), dtype=torch.float32)
        result = normalize_audio(mono.reshape(shape), MONO_AUDIO_SPEC)
        assert result.ndim == 1
        torch.testing.assert_close(result, mono)

    def test_first_channel_reduction(self):
        """FIRST reduction should take only the first channel."""
        spec = AudioSpec(target_channels=1, channel_reduction=ChannelReduction.FIRST)
        stereo = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        result = normalize_audio(stereo, spec)
        np.testing.assert_array_equal(result, [1.0, 2.0])

    def test_max_channel_reduction(self):
        """MAX reduction should take max across channels."""
        spec = AudioSpec(target_channels=1, channel_reduction=ChannelReduction.MAX)
        stereo = np.array([[1.0, 4.0], [3.0, 2.0]], dtype=np.float32)
        result = normalize_audio(stereo, spec)
        np.testing.assert_array_equal(result, [3.0, 4.0])

    def test_sum_channel_reduction(self):
        """SUM reduction should sum across channels."""
        spec = AudioSpec(target_channels=1, channel_reduction=ChannelReduction.SUM)
        stereo = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        result = normalize_audio(stereo, spec)
        np.testing.assert_array_equal(result, [4.0, 6.0])

    def test_invalid_3d_array_raises(self):
        """3D arrays should raise ValueError."""
        audio_3d = np.random.randn(2, 3, 4).astype(np.float32)
        with pytest.raises(ValueError, match="Unsupported audio"):
            normalize_audio(audio_3d, MONO_AUDIO_SPEC)

    def test_channel_expansion_raises(self):
        """Expanding from mono to stereo should raise ValueError."""
        mono = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        spec = AudioSpec(target_channels=2)
        with pytest.raises(ValueError, match="Cannot expand"):
            normalize_audio(mono, spec)

    def test_time_channels_format_numpy(self):
        """Audio in (time, channels) format should be transposed to (channels, time).

        This handles the case where audio loaders like soundfile return
        (time, channels) format instead of (channels, time) like torchaudio.
        """
        # Create audio in (time, channels) format: 1000 samples, 2 channels
        audio_time_channels = np.array(
            [[1.0, -1.0]] * 1000,  # 1000 time steps, 2 channels
            dtype=np.float32,
        )
        assert audio_time_channels.shape == (1000, 2)  # (time, channels)

        result = normalize_audio(audio_time_channels, MONO_AUDIO_SPEC)

        # Should be reduced to mono 1D
        assert result.ndim == 1
        assert result.shape == (1000,)
        # Mean of [1.0, -1.0] at each time step should be 0.0
        np.testing.assert_array_almost_equal(result, np.zeros(1000))

    def test_time_channels_format_torch(self):
        """Torch tensor in (time, channels) format should be transposed."""
        # Create audio in (time, channels) format: 1000 samples, 2 channels
        audio_time_channels = torch.tensor(
            [[1.0, -1.0]] * 1000,  # 1000 time steps, 2 channels
        )
        assert audio_time_channels.shape == (1000, 2)  # (time, channels)

        result = normalize_audio(audio_time_channels, MONO_AUDIO_SPEC)

        # Should be reduced to mono 1D
        assert result.ndim == 1
        assert result.shape == (1000,)
        # Mean of [1.0, -1.0] at each time step should be 0.0
        torch.testing.assert_close(result, torch.zeros(1000))

    def test_channels_time_format_preserved(self):
        """Audio already in (channels, time) format should work correctly."""
        # Create audio in standard (channels, time) format: 2 channels, 1000 samples
        audio_channels_time = np.array(
            [[1.0] * 1000, [-1.0] * 1000],  # 2 channels, 1000 time steps
            dtype=np.float32,
        )
        assert audio_channels_time.shape == (2, 1000)  # (channels, time)

        result = normalize_audio(audio_channels_time, MONO_AUDIO_SPEC)

        # Should be reduced to mono 1D
        assert result.ndim == 1
        assert result.shape == (1000,)
        # Mean of [1.0, -1.0] at each time step should be 0.0
        np.testing.assert_array_almost_equal(result, np.zeros(1000))

    def test_ambiguous_square_audio_numpy(self):
        """Square audio arrays (N, N) should use shape[0] > shape[1] heuristic.

        For a square array, shape[0] == shape[1], so no transpose happens
        and we assume (channels, time) format.
        """
        # Create square audio: 4 channels, 4 samples
        audio_square = np.array(
            [
                [1.0, 2.0, 3.0, 4.0],
                [5.0, 6.0, 7.0, 8.0],
                [9.0, 10.0, 11.0, 12.0],
                [13.0, 14.0, 15.0, 16.0],
            ],
            dtype=np.float32,
        )
        assert audio_square.shape == (4, 4)

        result = normalize_audio(audio_square, MONO_AUDIO_SPEC)

        # Should be reduced to mono 1D with mean across channels (axis 0)
        assert result.ndim == 1
        assert result.shape == (4,)
        # Mean across 4 channels: [1+5+9+13, 2+6+10+14, ...] / 4
        expected = np.array([7.0, 8.0, 9.0, 10.0])
        np.testing.assert_array_almost_equal(result, expected)


class TestReduceChannelsToMono:
    """`reduce_channels_to_mono` must match the reductions it replaces.

    The function exists to avoid NumPy's reduction machinery on the short
    channel axis, so the contract worth guarding is that the faster path
    returns exactly what the generic reduction returns.
    """

    REFERENCE = {
        ChannelReduction.MEAN: (
            lambda a: np.mean(a, axis=0),
            lambda t: t.mean(dim=0),
        ),
        ChannelReduction.SUM: (
            lambda a: np.sum(a, axis=0),
            lambda t: t.sum(dim=0),
        ),
        ChannelReduction.MAX: (
            lambda a: np.max(a, axis=0),
            lambda t: t.max(dim=0).values,
        ),
        ChannelReduction.FIRST: (lambda a: a[0], lambda t: t[0]),
    }

    @pytest.mark.parametrize("reduction", list(ChannelReduction))
    @pytest.mark.parametrize("num_channels", [1, 2, 3, 6])
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("channels_first", [True, False])
    def test_matches_reference_reduction(
        self, reduction, num_channels, dtype, channels_first
    ):
        """`channels_first=False` is the transposed view soundfile returns."""
        shape = (num_channels, 1000) if channels_first else (1000, num_channels)
        audio = np.random.default_rng(num_channels).standard_normal(shape).astype(dtype)
        if not channels_first:
            audio = audio.T
        numpy_ref, torch_ref = self.REFERENCE[reduction]

        result = reduce_channels_to_mono(audio, reduction)
        np.testing.assert_array_equal(result, numpy_ref(audio))
        assert result.dtype == dtype

        # torch accumulates in blocks above 4 channels, so its reference is
        # only reproducible to a couple of ulp there; mono and stereo, the
        # layouts audio decode actually sees, stay exact.
        tensor = torch.from_numpy(audio)
        tensor_result = reduce_channels_to_mono(tensor, reduction)
        if num_channels <= 2:
            assert torch.equal(tensor_result, torch_ref(tensor))
        else:
            tolerance = 8 * torch.finfo(tensor.dtype).eps
            torch.testing.assert_close(
                tensor_result, torch_ref(tensor), rtol=tolerance, atol=tolerance
            )

    @pytest.mark.parametrize("reduction", [ChannelReduction.MEAN, ChannelReduction.SUM])
    def test_integer_input_promotes_like_reference(self, reduction):
        """Integer PCM must keep the reference dtype promotion, not overflow."""
        audio = np.full((2, 8), 20000, dtype=np.int16)

        result = reduce_channels_to_mono(audio, reduction)
        expected = self.REFERENCE[reduction][0](audio)
        np.testing.assert_array_equal(result, expected)
        assert result.dtype == expected.dtype

    def test_flattens_leading_channel_dims(self):
        audio = np.random.default_rng(1).standard_normal((2, 3, 100)).astype(np.float32)
        result = reduce_channels_to_mono(audio)
        expected = np.mean(audio, axis=tuple(range(audio.ndim - 1)))
        np.testing.assert_array_equal(result, expected)

    def test_unknown_reduction_raises(self):
        stereo = np.zeros((2, 4), dtype=np.float32)
        with pytest.raises(ValueError, match="Unknown reduction method"):
            reduce_channels_to_mono(stereo, "median")

    @pytest.mark.parametrize(
        "reduction",
        [ChannelReduction.MEAN, ChannelReduction.SUM, ChannelReduction.MAX],
    )
    @pytest.mark.parametrize("num_channels", [1, 2])
    def test_result_does_not_alias_input(self, reduction, num_channels):
        """Combining channels must allocate, like the reductions it replaces.

        Single-channel input is the case at risk: returning the first channel
        directly would hand back a view, so a caller writing into the result
        would corrupt the decoded audio it came from.
        """
        audio = np.ones((num_channels, 16), dtype=np.float32)

        result = reduce_channels_to_mono(audio, reduction)
        result += 1.0

        assert not np.shares_memory(result, audio)
        np.testing.assert_array_equal(audio, np.ones((num_channels, 16)))

    def test_mono_audio_passes_through(self):
        mono = np.arange(8, dtype=np.float32)
        assert reduce_channels_to_mono(mono) is mono


# ============================================================
# Tests for MultiModalDataParser integration with target_channels
# ============================================================


class TestMultiModalDataParserChannelNormalization:
    """Tests for MultiModalDataParser.target_channels integration.

    These tests verify that the target_channels parameter is properly used
    in the _parse_audio_data method to normalize audio channels.
    """

    def test_parser_normalizes_stereo_to_mono(self):
        """Parser should normalize stereo to mono when target_channels=1."""
        from vllm.multimodal.parse import MultiModalDataParser

        # Create parser with mono normalization enabled
        parser = MultiModalDataParser(
            target_sr=16000,
            target_channels=1,
        )

        # Create stereo audio (simulating torchaudio output)
        stereo_audio = np.array(
            [[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]],  # 2 channels, 3 samples
            dtype=np.float32,
        )

        # Parse audio data
        result = parser._parse_audio_data((stereo_audio, 16000))

        # Check that result is mono (1D)
        assert result is not None
        audio_item = result.get(0)
        assert audio_item.ndim == 1, f"Expected 1D mono audio, got {audio_item.ndim}D"
        assert audio_item.shape == (3,), f"Expected shape (3,), got {audio_item.shape}"
        # Channel average of [1, 1, 1] and [-1, -1, -1] should be [0, 0, 0]
        np.testing.assert_array_almost_equal(audio_item, np.zeros(3))

    def test_parser_preserves_stereo_when_target_channels_none(self):
        """Parser should preserve stereo when target_channels=None."""
        from vllm.multimodal.parse import MultiModalDataParser

        # Create parser without channel normalization
        parser = MultiModalDataParser(
            target_sr=16000,
            target_channels=None,
        )

        # Create stereo audio
        stereo_audio = np.array(
            [[1.0, 1.0, 1.0], [-1.0, -1.0, -1.0]],
            dtype=np.float32,
        )

        # Parse audio data
        result = parser._parse_audio_data((stereo_audio, 16000))

        # Check that result preserves original shape (after resampling)
        assert result is not None
        audio_item = result.get(0)
        # When target_channels=None, stereo audio should be preserved
        assert audio_item.ndim == 2, f"Expected 2D stereo audio, got {audio_item.ndim}D"

    @pytest.mark.parametrize("shape", [(16000,), (1, 16000), (16000, 1)])
    def test_parser_mono_passthrough_when_target_channels_1(self, shape):
        """Mono layouts must preserve samples and report the waveform length."""
        from vllm.multimodal.parse import MultiModalDataParser

        # Create parser with mono normalization enabled
        parser = MultiModalDataParser(
            target_sr=16000,
            target_channels=1,
        )

        mono_audio = np.linspace(-1.0, 1.0, 16000, dtype=np.float32)

        # Parse audio data
        result = parser.parse_mm_data({"audio": (mono_audio.reshape(shape), 16000)})[
            "audio"
        ]

        # Check that result is still mono (1D)
        assert result is not None
        audio_item = result.get(0)
        assert audio_item.ndim == 1
        assert audio_item.shape == (16000,)
        assert len(audio_item) == 16000
        np.testing.assert_array_equal(audio_item, mono_audio)

    def test_parser_rejects_reduction_to_target_channels_2(self):
        """Reducing 6 channels to 2 must raise instead of silently slicing."""
        from vllm.multimodal.parse import MultiModalDataParser

        # Create parser with stereo target
        parser = MultiModalDataParser(
            target_sr=16000,
            target_channels=2,
        )

        # Create 6-channel audio (5.1 surround)
        surround_audio = np.random.randn(6, 1000).astype(np.float32)

        with pytest.raises(ValueError, match="Cannot reduce 6 channels to 2"):
            parser._parse_audio_data((surround_audio, 16000))


# ============================================================
# End-to-End Audio Pipeline Tests
# ============================================================


class TestAudioPipelineE2E:
    """End-to-end tests for audio normalization in the full pipeline.

    These tests verify the complete flow from raw audio input through
    the MultiModalDataParser, simulating different audio loader formats.
    """

    def test_stereo_audio_normalized_to_mono_e2e(self):
        """Full pipeline: stereo audio (torchaudio format) → mono output."""
        from vllm.multimodal.parse import MultiModalDataParser

        # Simulate torchaudio output: (channels, time) format
        # Stereo audio with left channel = 1.0, right channel = -1.0
        stereo_torchaudio = np.array(
            [[1.0] * 16000, [-1.0] * 16000],  # 2 channels, 1 second at 16kHz
            dtype=np.float32,
        )
        assert stereo_torchaudio.shape == (2, 16000)

        # Create parser with mono normalization (like Whisper models)
        parser = MultiModalDataParser(
            target_sr=16000,
            target_channels=1,
        )

        # Process audio through the parser
        result = parser._parse_audio_data((stereo_torchaudio, 16000))
        assert result is not None
        audio_output = result.get(0)

        # Verify output is mono 1D
        assert audio_output.ndim == 1, f"Expected 1D, got {audio_output.ndim}D"
        assert audio_output.shape == (16000,)

        # Verify channel averaging: mean of [1.0, -1.0] = 0.0
        np.testing.assert_array_almost_equal(audio_output, np.zeros(16000), decimal=5)

    def test_soundfile_format_normalized_to_mono_e2e(self):
        """Full pipeline: soundfile format (time, channels) → mono output."""
        from vllm.multimodal.parse import MultiModalDataParser

        # Simulate soundfile output: (time, channels) format
        # 16000 samples, 2 channels
        stereo_soundfile = np.array(
            [[0.5, -0.5]] * 16000,  # Each row is [left, right]
            dtype=np.float32,
        )
        assert stereo_soundfile.shape == (16000, 2)

        # Create parser with mono normalization
        parser = MultiModalDataParser(
            target_sr=16000,
            target_channels=1,
        )

        # Process audio through the parser
        result = parser._parse_audio_data((stereo_soundfile, 16000))
        assert result is not None
        audio_output = result.get(0)

        # Verify output is mono 1D
        assert audio_output.ndim == 1, f"Expected 1D, got {audio_output.ndim}D"
        assert audio_output.shape == (16000,)

        # Verify channel averaging: mean of [0.5, -0.5] = 0.0
        np.testing.assert_array_almost_equal(audio_output, np.zeros(16000), decimal=5)

    def test_pyav_mono_passthrough_e2e(self):
        """Full pipeline: pyav mono format → preserved as mono."""
        from vllm.multimodal.parse import MultiModalDataParser

        # Simulate pyav output: already mono (time,) format
        mono_pyav = np.random.randn(16000).astype(np.float32)
        assert mono_pyav.shape == (16000,)

        # Create parser with mono normalization
        parser = MultiModalDataParser(
            target_sr=16000,
            target_channels=1,
        )

        # Process audio through the parser
        result = parser._parse_audio_data((mono_pyav, 16000))
        assert result is not None
        audio_output = result.get(0)

        # Verify output is still mono 1D
        assert audio_output.ndim == 1
        assert audio_output.shape == (16000,)

        # Verify audio content is preserved
        np.testing.assert_array_almost_equal(audio_output, mono_pyav)

    def test_multichannel_5_1_surround_to_mono_e2e(self):
        """Full pipeline: 5.1 surround (6 channels) → mono output."""
        from vllm.multimodal.parse import MultiModalDataParser

        # Simulate 5.1 surround audio: 6 channels
        surround_audio = np.array(
            [
                [1.0] * 8000,  # Front Left
                [2.0] * 8000,  # Front Right
                [3.0] * 8000,  # Center
                [4.0] * 8000,  # LFE (subwoofer)
                [5.0] * 8000,  # Rear Left
                [6.0] * 8000,  # Rear Right
            ],
            dtype=np.float32,
        )
        assert surround_audio.shape == (6, 8000)

        # Create parser with mono normalization
        parser = MultiModalDataParser(
            target_sr=16000,
            target_channels=1,
        )

        # Process audio through the parser
        result = parser._parse_audio_data((surround_audio, 16000))
        assert result is not None
        audio_output = result.get(0)

        # Verify output is mono 1D
        assert audio_output.ndim == 1

        # Verify channel averaging: mean of [1,2,3,4,5,6] = 3.5
        expected_value = (1.0 + 2.0 + 3.0 + 4.0 + 5.0 + 6.0) / 6
        np.testing.assert_array_almost_equal(
            audio_output, np.full(8000, expected_value), decimal=5
        )

    def test_torch_tensor_input_e2e(self):
        """Full pipeline: torch.Tensor stereo input → mono numpy output."""
        from vllm.multimodal.parse import MultiModalDataParser

        # Simulate torch tensor input (from torchaudio)
        stereo_torch = torch.tensor(
            [[1.0] * 8000, [-1.0] * 8000],  # 2 channels
            dtype=torch.float32,
        )
        assert stereo_torch.shape == (2, 8000)

        # Create parser with mono normalization
        parser = MultiModalDataParser(
            target_sr=16000,
            target_channels=1,
        )

        # Process audio through the parser
        # Note: Parser expects numpy, so we convert first (simulating real usage)
        result = parser._parse_audio_data((stereo_torch.numpy(), 16000))
        assert result is not None
        audio_output = result.get(0)

        # Verify output is mono 1D numpy array
        assert audio_output.ndim == 1
        assert isinstance(audio_output, np.ndarray)

        # Verify channel averaging
        np.testing.assert_array_almost_equal(audio_output, np.zeros(8000), decimal=5)

    def test_passthrough_preserves_stereo_e2e(self):
        """Full pipeline: stereo with target_channels=None → stereo preserved."""
        from vllm.multimodal.parse import MultiModalDataParser

        # Stereo audio
        stereo_audio = np.array(
            [[1.0] * 8000, [-1.0] * 8000],
            dtype=np.float32,
        )

        # Create parser WITHOUT mono normalization (passthrough)
        parser = MultiModalDataParser(
            target_sr=16000,
            target_channels=None,  # Passthrough - no normalization
        )

        # Process audio through the parser
        result = parser._parse_audio_data((stereo_audio, 16000))
        assert result is not None
        audio_output = result.get(0)

        # Verify output preserves stereo (2D)
        assert audio_output.ndim == 2
        assert audio_output.shape == (2, 8000)

    def test_resampling_with_channel_normalization_e2e(self):
        """Full pipeline: resample + channel normalize in single pass."""
        from vllm.multimodal.parse import MultiModalDataParser

        # Stereo audio at 48kHz (common recording rate)
        stereo_48k = np.array(
            [[1.0] * 48000, [-1.0] * 48000],  # 1 second at 48kHz
            dtype=np.float32,
        )

        # Create parser with both resampling and mono normalization
        parser = MultiModalDataParser(
            target_sr=16000,  # Resample to 16kHz
            target_channels=1,  # Normalize to mono
        )

        # Process audio through the parser
        result = parser._parse_audio_data((stereo_48k, 48000))
        assert result is not None
        audio_output = result.get(0)

        # Verify output is mono 1D at target sample rate
        assert audio_output.ndim == 1
        # After resampling from 48kHz to 16kHz, length should be ~16000
        assert audio_output.shape[0] == 16000

    def test_very_short_audio_e2e(self):
        """Full pipeline: very short audio (< 1 frame) handled correctly."""
        from vllm.multimodal.parse import MultiModalDataParser

        # Very short stereo audio (10 samples)
        short_stereo = np.array(
            [[1.0] * 10, [-1.0] * 10],
            dtype=np.float32,
        )

        parser = MultiModalDataParser(
            target_sr=16000,
            target_channels=1,
        )

        result = parser._parse_audio_data((short_stereo, 16000))
        assert result is not None
        audio_output = result.get(0)

        # Should still produce mono output
        assert audio_output.ndim == 1
        assert audio_output.shape == (10,)
        np.testing.assert_array_almost_equal(audio_output, np.zeros(10))


# ============================================================
# Tests for Audio Chunking Utilities
# ============================================================


class TestAudioChunking:
    """Tests for split_audio and find_split_point utilities in vllm.multimodal.audio."""

    def test_split_audio_short_clip(self):
        """Audio shorter than max_clip_duration_s should not be split."""
        # 10 seconds of audio at 16kHz
        audio = np.linspace(-1.0, 1.0, 160000, dtype=np.float32)

        chunks = split_audio(
            audio_data=audio,
            sample_rate=16000,
            max_clip_duration_s=30.0,
            overlap_duration_s=1.0,
            min_energy_window_size=1600,
        )

        assert len(chunks) == 1
        np.testing.assert_array_equal(chunks[0], audio)

    def test_split_audio_exact_length(self):
        """Audio exactly at max_clip_duration_s should not be split."""
        # Exactly 30 seconds at 16kHz
        audio = np.linspace(-1.0, 1.0, 480000, dtype=np.float32)

        chunks = split_audio(
            audio_data=audio,
            sample_rate=16000,
            max_clip_duration_s=30.0,
            overlap_duration_s=1.0,
            min_energy_window_size=1600,
        )

        assert len(chunks) == 1
        np.testing.assert_array_equal(chunks[0], audio)

    def test_split_audio_long_clip(self):
        """Long audio should be split into multiple chunks."""
        # 65 seconds of audio at 16kHz
        audio = np.linspace(-1.0, 1.0, 1040000, dtype=np.float32)

        chunks = split_audio(
            audio_data=audio,
            sample_rate=16000,
            max_clip_duration_s=30.0,
            overlap_duration_s=1.0,
            min_energy_window_size=1600,
        )

        assert len(chunks) > 1
        # First sample preserved
        assert chunks[0][0] == audio[0]
        # Last sample preserved
        assert chunks[-1][-1] == audio[-1]

    def test_split_audio_chunks_have_correct_length(self):
        """Each chunk (except last) should be approximately max_clip_duration_s."""
        # 65 seconds of audio at 16kHz
        audio = np.linspace(-1.0, 1.0, 1040000, dtype=np.float32)

        chunks = split_audio(
            audio_data=audio,
            sample_rate=16000,
            max_clip_duration_s=30.0,
            overlap_duration_s=1.0,
            min_energy_window_size=1600,
        )

        max_samples = int(30.0 * 16000)
        overlap_samples = int(1.0 * 16000)

        for chunk in chunks[:-1]:
            assert chunk.shape[0] >= max_samples - overlap_samples
            assert chunk.shape[0] <= max_samples

    def test_find_split_point_finds_quiet_region(self):
        """find_split_point should identify low-energy regions."""
        from vllm.multimodal.audio import find_split_point

        # Create audio with a quiet section in the middle
        segment = np.ones(32000, dtype=np.float32)
        # Insert quiet region at sample 16000-17600 (100ms)
        segment[16000:17600] = 0.01

        split_idx = find_split_point(
            wav=segment,
            start_idx=0,
            end_idx=32000,
            min_energy_window=1600,
        )

        # Split should be in or near the quiet region
        assert 16000 <= split_idx <= 17600

    def test_find_split_point_handles_uniform_audio(self):
        """find_split_point should handle uniform energy audio gracefully."""
        from vllm.multimodal.audio import find_split_point

        segment = np.ones(32000, dtype=np.float32) * 0.5

        split_idx = find_split_point(
            wav=segment,
            start_idx=0,
            end_idx=32000,
            min_energy_window=1600,
        )

        assert 0 <= split_idx <= 32000

    def test_find_split_point_silence(self):
        """find_split_point should prefer the quietest scanned window."""
        from vllm.multimodal.audio import find_split_point

        # Deterministic signal: constant energy everywhere except silence.
        segment = np.ones(32000, dtype=np.float32)
        # Complete silence at 20000-21600.
        segment[20000:21600] = 0.0

        split_idx = find_split_point(
            wav=segment,
            start_idx=16000,
            end_idx=28000,
            min_energy_window=1600,
        )

        # Current implementation evaluates non-overlapping 1600-sample windows
        # from start_idx, so the quietest scanned window starts at 19200.
        assert split_idx == 19200

    def test_split_audio_rejects_multi_channel(self):
        """Chunking is mono-only; stereo must fail loudly rather than silently.

        find_split_point searches axis 0, so (channels, time) input would skip
        the energy search entirely and split at fixed boundaries instead.
        """
        stereo = np.ones((2, 16000 * 65), dtype=np.float32)

        with pytest.raises(ValueError, match="expects mono audio"):
            split_audio(
                audio_data=stereo,
                sample_rate=16000,
                max_clip_duration_s=30.0,
                overlap_duration_s=1.0,
                min_energy_window_size=1600,
            )

    def test_split_audio_preserves_boundaries(self):
        """Verify first and last samples are preserved when chunking."""
        audio = np.arange(1120000, dtype=np.float32)  # 70s at 16kHz

        chunks = split_audio(
            audio_data=audio,
            sample_rate=16000,
            max_clip_duration_s=30.0,
            overlap_duration_s=1.0,
            min_energy_window_size=1600,
        )

        assert chunks[0][0] == audio[0]
        assert chunks[-1][-1] == audio[-1]

    def test_find_split_point_nan_input(self):
        """find_split_point must not return 0 for all-NaN input."""
        from vllm.multimodal.audio import find_split_point

        nan_audio = np.full(32000, float("nan"), dtype=np.float32)
        start_idx = 16000
        end_idx = 32000

        split_idx = find_split_point(
            wav=nan_audio,
            start_idx=start_idx,
            end_idx=end_idx,
            min_energy_window=1600,
        )

        # Must return start_idx (the safe fallback), not 0
        assert split_idx == start_idx

    @pytest.mark.parametrize("seed", range(4))
    def test_find_split_point_matches_window_loop(self, seed):
        """find_split_point picks the same window as the per-window loop it
        replaced: the first one with the lowest RMS energy, skipping NaN."""
        from vllm.multimodal.audio import find_split_point

        def loop_find_split_point(wav, start_idx, end_idx, min_energy_window):
            segment = wav[start_idx:end_idx]
            min_energy = math.inf
            quietest_idx = start_idx
            for i in range(0, len(segment) - min_energy_window, min_energy_window):
                window = segment[i : i + min_energy_window]
                energy = (window**2).mean() ** 0.5
                if not math.isnan(energy) and energy < min_energy:
                    quietest_idx = i + start_idx
                    min_energy = energy
            return quietest_idx

        rng = np.random.default_rng(seed)
        wav = rng.standard_normal(96000).astype(np.float32)
        wav *= rng.uniform(0.01, 1.0, size=120).astype(np.float32).repeat(800)
        wav[8000:9600] = wav[24000:25600] = 0.0  # equal quietest windows
        wav[rng.integers(0, wav.size, size=3)] = np.nan
        for start, end, window in [
            (0, wav.size, 1600),
            (100, 80000, 1600),
            (5, 1605, 1600),  # no full window before the end: start_idx
            (5, 1606, 1600),
            (1000, 50000, 160),
        ]:
            assert find_split_point(wav, start, end, window) == (
                loop_find_split_point(wav, start, end, window)
            )

    def test_split_audio_nan_input_terminates(self):
        """split_audio must terminate on all-NaN audio (no infinite loop)."""
        # 31 seconds of NaN at 16kHz — longer than max_clip_duration_s
        nan_audio = np.full(16000 * 31, float("nan"), dtype=np.float32)

        chunks = split_audio(
            audio_data=nan_audio,
            sample_rate=16000,
            max_clip_duration_s=30.0,
            overlap_duration_s=1.0,
            min_energy_window_size=1600,
        )

        # Must produce at least 2 chunks and cover all samples
        assert len(chunks) >= 2
        total_samples = sum(c.shape[-1] for c in chunks)
        assert total_samples == nan_audio.shape[-1]

    def test_split_audio_with_different_sample_rates(self):
        """Test chunking works with different sample rates."""
        # 40 seconds at 8kHz
        audio_8k = np.linspace(-1.0, 1.0, 320000, dtype=np.float32)

        chunks = split_audio(
            audio_data=audio_8k,
            sample_rate=8000,
            max_clip_duration_s=30.0,
            overlap_duration_s=1.0,
            min_energy_window_size=800,
        )

        assert len(chunks) >= 2

        # 40 seconds at 48kHz
        audio_48k = np.linspace(-1.0, 1.0, 1920000, dtype=np.float32)

        chunks_48k = split_audio(
            audio_data=audio_48k,
            sample_rate=48000,
            max_clip_duration_s=30.0,
            overlap_duration_s=1.0,
            min_energy_window_size=4800,
        )

        assert len(chunks_48k) >= 2
