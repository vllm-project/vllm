# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.config import SpeechToTextConfig
from vllm.model_executor.models.cohere_asr import (
    CohereAsrForConditionalGeneration,
    CohereASRModel,
    RelPositionMultiHeadAttention,
)
from vllm.transformers_utils.processors.cohere_asr import (
    CohereASRFeatureExtractor,
    FilterbankFeatures,
)
from vllm.utils.torch_utils import set_default_torch_dtype


class _ReferenceRelPositionMultiHeadAttention(RelPositionMultiHeadAttention):
    """Relative attention implementation before score accumulation is fused."""

    def forward(self, query, key, value, mask, pos_emb=None):
        q, k, v = self.forward_qkv(query, key, value)
        q = q.transpose(1, 2)

        assert pos_emb is not None
        n_batch_pos = pos_emb.size(0)
        p = self.linear_pos(pos_emb).view(n_batch_pos, -1, self.h, self.d_k)
        p = p.transpose(1, 2)

        q_with_bias_u = (q + self.pos_bias_u).transpose(1, 2)
        q_with_bias_v = (q + self.pos_bias_v).transpose(1, 2)

        matrix_bd = torch.matmul(q_with_bias_v, p.transpose(-2, -1))
        matrix_bd = self.rel_shift(matrix_bd)
        matrix_ac = torch.matmul(q_with_bias_u, k.transpose(-2, -1))
        matrix_bd = matrix_bd[:, :, :, : matrix_ac.size(-1)]
        scores = (matrix_ac + matrix_bd) / self.s_d_k
        return self.forward_attention(v, scores, mask)


@pytest.mark.parametrize(("query_len", "key_len"), [(2, 2), (3, 5)])
def test_relative_attention_fuses_score_accumulation(monkeypatch, query_len, key_len):
    torch.manual_seed(7)
    batch, heads, model_dim = 2, 4, 32
    optimized = RelPositionMultiHeadAttention(heads, model_dim, None, None)
    reference = _ReferenceRelPositionMultiHeadAttention(heads, model_dim, None, None)
    reference.load_state_dict(optimized.state_dict())

    query = torch.randn(batch, query_len, model_dim)
    key = torch.randn(batch, key_len, model_dim)
    value = torch.randn(batch, key_len, model_dim)
    pos_emb = torch.randn(1, query_len + key_len - 1, model_dim)
    expected = reference(query, key, value, None, pos_emb)

    original_baddbmm = torch.baddbmm
    calls = 0

    def tracked_baddbmm(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_baddbmm(*args, **kwargs)

    monkeypatch.setattr(torch, "baddbmm", tracked_baddbmm)
    actual = optimized(query, key, value, None, pos_emb)

    torch.testing.assert_close(actual, expected)
    assert calls == 1


@pytest.mark.parametrize(
    ("audio_duration_s", "expected_tokens"),
    # window_stride=0.01s @ 16kHz -> 160-sample hop; subsampling_factor=8.
    # frames = floor(duration * 16000 / 160); tokens = ceil(frames / 8).
    [(1.0, 13), (10.0, 125), (30.0, 375)],
)
def test_get_num_audio_tokens_streaming_estimate(audio_duration_s, expected_tokens):
    """The duration-based estimate must convert `window_stride` (seconds) to a
    sample hop and divide by the encoder subsampling factor. Values are pinned to
    concrete numbers so a rounding regression is actually caught."""
    model_config = SimpleNamespace(
        hf_config=SimpleNamespace(
            preprocessor={"window_stride": 0.01, "sample_rate": 16000},
            encoder={"subsampling_factor": 8},
        )
    )
    stt_config = SpeechToTextConfig(sample_rate=16000)

    got = CohereAsrForConditionalGeneration.get_num_audio_tokens(
        audio_duration_s, stt_config, model_config
    )

    assert got == expected_tokens


class _CohereASRWeightLoadingModel(CohereASRModel):
    def __init__(self) -> None:
        nn.Module.__init__(self)
        self.register_buffer("pos_bias_u", torch.zeros(2, 2))
        self.register_buffer("pos_bias_v", torch.zeros(2, 2))
        self.attention = RelPositionMultiHeadAttention(
            n_head=2,
            n_feat=4,
            pos_bias_u=self.pos_bias_u,
            pos_bias_v=self.pos_bias_v,
        )


@pytest.mark.cpu_test
def test_load_weights_preserves_runtime_bias_dtype() -> None:
    with set_default_torch_dtype(torch.float16):
        model = _CohereASRWeightLoadingModel()

    loaded_weight = torch.ones_like(model.pos_bias_u, dtype=torch.float32)
    model.load_weights([("pos_bias_u", loaded_weight), ("pos_bias_v", loaded_weight)])

    assert model.pos_bias_u.dtype == torch.float16
    assert model.pos_bias_v.dtype == torch.float16
    assert model.attention.pos_bias_u.dtype == torch.float16
    assert model.attention.pos_bias_v.dtype == torch.float16
    torch.testing.assert_close(model.pos_bias_u, loaded_weight.half())

    output = model.attention(
        query=torch.randn(1, 3, 4, dtype=torch.float16),
        key=torch.randn(1, 3, 4, dtype=torch.float16),
        value=torch.randn(1, 3, 4, dtype=torch.float16),
        mask=None,
        pos_emb=torch.randn(1, 5, 4, dtype=torch.float16),
    )

    assert output.dtype == torch.float16
    assert output.shape == (1, 3, 4)


@pytest.mark.cpu_test
def test_filterbank_dither_noise_prefix_invariance():
    """Padding must not change noise, even across RNG and chunk boundaries."""
    fb = FilterbankFeatures(dither=1e-5)

    def noise(length):
        return fb._dither_noise(length, dtype=torch.float32, device=torch.device("cpu"))

    reference = noise(150000)
    assert reference.shape == (1, 150000)
    for length in (0, 17, 16000, 65536, 65537):
        assert torch.equal(noise(length), reference[:, :length])


def _check_dither_batches(extract, silent, pad_value):
    generator = torch.Generator().manual_seed(42)
    short = torch.zeros(16000) if silent else torch.randn(16000, generator=generator)
    long = torch.randn(80000, generator=generator)
    solo = [extract([clip]) for clip in (short, long)]
    repeated, length = extract([short])
    assert torch.equal(length, solo[0][1])
    assert torch.equal(repeated, solo[0][0])

    for order in ((0, 1), (1, 0)):
        features, lengths = extract([(short, long)[i] for i in order])
        for row, index in enumerate(order):
            expected, expected_length = solo[index]
            n = expected_length.item()
            assert lengths[row] == n
            torch.testing.assert_close(
                features[row, :, :n], expected[0, :, :n], rtol=1e-5, atol=1e-5
            )
            assert torch.all(features[row, :, n:] == pad_value)


@pytest.mark.cpu_test
@pytest.mark.parametrize("preemph", [0.97, None])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("silent", [False, True])
def test_filterbank_dither_is_call_order_and_batch_invariant(preemph, compiled, silent):
    """Both serving and compiled extraction must preserve inputs and valid frames."""
    fb = FilterbankFeatures(dither=1e-5, pad_to=16, preemph=preemph)

    def extract(clips):
        x = nn.utils.rnn.pad_sequence(clips, batch_first=True)
        original = x.clone()
        lengths = torch.tensor([len(clip) for clip in clips])
        if compiled:
            result = fb(x, lengths)
        else:
            result = FilterbankFeatures.forward._torchdynamo_orig_callable(
                fb, x, lengths
            )
        assert torch.equal(x, original)
        return result

    _check_dither_batches(extract, silent, fb.pad_value)


@pytest.mark.cpu_test
@pytest.mark.parametrize("dither", [0.0, 1e-5])
def test_filterbank_dither_on_silence(dither):
    """Silence has nonzero spectral energy only when dither is enabled."""
    fb = FilterbankFeatures(dither=dither)
    spectrum, _ = fb(torch.zeros(1, 16000), torch.tensor([16000]), linear_spec=True)
    assert (torch.count_nonzero(spectrum) > 0).item() == (dither > 0)


@pytest.mark.cpu_test
@pytest.mark.parametrize("silent", [False, True])
def test_cohere_asr_feature_extractor_deterministic_across_calls_and_batches(silent):
    """Public NumPy extraction must be independent of other requests."""
    extractor = CohereASRFeatureExtractor(dither=1e-5)

    def extract(clips):
        arrays = [clip.numpy() for clip in clips]
        result = extractor(arrays[0] if len(arrays) == 1 else arrays)
        return result["input_features"], result["length"]

    _check_dither_batches(extract, silent, extractor.filterbank.pad_value)
