# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest

from vllm.transformers_utils.processors.fireredasr2 import FireRedASR2FeatureExtractor


@pytest.mark.parametrize("default_mask", [False, True])
@pytest.mark.parametrize(
    "samples,frames,padded_frames,tokens",
    [(160, 0, 5, 1), (1039, 4, 5, 1), (1040, 5, 5, 1), (16000, 98, 98, 12)],
)
def test_minimum_audio_padding(samples, frames, padded_frames, tokens, default_mask):
    extractor = FireRedASR2FeatureExtractor(
        means=np.zeros(80),
        inverse_std_variences=np.ones(80),
        return_attention_mask=default_mask,
    )
    features = extractor(
        [np.zeros(samples, dtype=np.float32)],
        sampling_rate=16000,
        return_attention_mask=None if default_mask else True,
    )

    assert features.input_features.shape == (1, padded_frames, 80)
    assert features.speech_lengths.tolist() == [frames]
    assert features.attention_mask.sum() == frames
    assert features.fake_token_lengths.tolist() == [tokens]
    np.testing.assert_array_equal(features.input_features[0, frames:], 0)


@pytest.mark.parametrize("padding_side", ["left", "right"])
@pytest.mark.parametrize(
    "padding,max_length,pad_to_multiple_of,num_padding",
    [
        ("longest", 8, None, 2),
        ("max_length", 8, None, 5),
        ("longest", 8, 2, 3),
        ("longest", 4, 8, 5),
        (False, 8, 128, 2),
        ("do_not_pad", 8, 128, 2),
    ],
)
def test_short_audio_preserves_configured_padding(
    padding_side, padding, max_length, pad_to_multiple_of, num_padding
):
    extractor = FireRedASR2FeatureExtractor(
        means=np.zeros(80),
        inverse_std_variences=np.ones(80),
        padding_side=padding_side,
        padding_value=0.25,
    )
    features = extractor(
        [np.zeros(800, dtype=np.float32)],
        sampling_rate=16000,
        padding=padding,
        max_length=max_length,
        pad_to_multiple_of=pad_to_multiple_of,
        return_attention_mask=True,
    )

    mask = [1] * 3 + [0] * num_padding
    if padding_side == "left":
        mask.reverse()
    np.testing.assert_array_equal(features.attention_mask, [mask])
    np.testing.assert_array_equal(
        features.input_features[features.attention_mask == 0], 0.25
    )


@pytest.mark.parametrize("max_length,tokens", [(1, 1), (4, 1), (8, 1), (9, 1), (16, 2)])
def test_truncated_audio_lengths_match_features(max_length, tokens):
    extractor = FireRedASR2FeatureExtractor(
        means=np.zeros(80), inverse_std_variences=np.ones(80)
    )
    features = extractor(
        [np.zeros(16000, dtype=np.float32)],
        sampling_rate=16000,
        max_length=max_length,
        return_attention_mask=True,
    )
    assert features.input_features.shape == (1, max(5, max_length), 80)
    assert features.speech_lengths.tolist() == [max_length]
    assert features.attention_mask.sum() == max_length
    assert features.fake_token_lengths.tolist() == [tokens]
