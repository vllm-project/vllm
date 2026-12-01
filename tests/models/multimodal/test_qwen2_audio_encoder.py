# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the packed-varlen Qwen2-Audio audio encoder.

The encoder packs the valid frames of every item into one sequence; each valid
token has to match what the padded reference encoder produces, and the packing
helpers have to put each item's frames in the right place.
"""

import pytest
import torch
from torch import nn

from vllm.model_executor.models.qwen2_audio import (
    Qwen2AudioEncoder,
    lengths_to_cu_seqlens,
    pack_conv_frames,
    packed_position_ids,
    unpack_hidden_states,
)
from vllm.platforms import current_platform


def test_lengths_to_cu_seqlens():
    cu_seqlens = lengths_to_cu_seqlens([3, 0, 2], torch.device("cpu"))
    assert cu_seqlens.tolist() == [0, 3, 3, 5]
    assert cu_seqlens.dtype == torch.int32

    assert lengths_to_cu_seqlens([], torch.device("cpu")).tolist() == [0]


def test_packed_position_ids_restart_per_item():
    # Item lengths 3, 0, 2 in a time extent of 4.
    ids = packed_position_ids([3, 0, 2], 4, torch.device("cpu"))
    assert ids.tolist() == [0, 1, 2, 0, 1]


def test_pack_conv_frames_matches_padded_conv():
    torch.manual_seed(0)
    lengths = [7, 4, 9]
    mel, hidden = 4, 8
    input_features = torch.randn(len(lengths), mel, 16)
    for index, length in enumerate(lengths):
        input_features[index, :, length:] = 0.0

    frames, frame_mask, keep, token_lengths = pack_conv_frames(
        input_features, lengths, stride=2, halo=1
    )
    conv1 = nn.Conv1d(mel, hidden, kernel_size=3, padding=1)
    conv2 = nn.Conv1d(hidden, hidden, kernel_size=3, stride=2, padding=1)
    with torch.no_grad():
        packed = conv2(nn.functional.gelu(conv1(frames.unsqueeze(0))) * frame_mask)
        packed = packed[0].transpose(0, 1).index_select(0, keep)
        # The reference is the padded batch the encoder sees today: each row is
        # zero-padded, and the valid tokens are the row's prefix.
        padded = conv2(nn.functional.gelu(conv1(input_features)))
        expected = torch.cat(
            [
                padded[index, :, :tokens].transpose(0, 1)
                for index, tokens in enumerate(token_lengths)
            ],
            0,
        )

    assert token_lengths == [(length - 1) // 2 + 1 for length in lengths]
    torch.testing.assert_close(packed, expected)


def test_unpack_hidden_states_zero_pads():
    packed = torch.arange(5 * 2, dtype=torch.float32).reshape(5, 2)
    lengths = [3, 0, 2]
    unpacked = unpack_hidden_states(packed, lengths, time_extent=4)
    assert unpacked.shape == (3, 4, 2)
    torch.testing.assert_close(unpacked[0, :3], packed[:3])
    assert unpacked[1].abs().sum() == 0
    torch.testing.assert_close(unpacked[2, :2], packed[3:])


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="MMEncoderAttention runs through the CUDA custom op",
)
def test_qwen2audio_packed_forward_matches_padded_reference(default_vllm_config):
    from transformers.models.qwen2_audio import (
        Qwen2AudioEncoder as ReferenceEncoder,
    )
    from transformers.models.qwen2_audio import Qwen2AudioEncoderConfig

    config = Qwen2AudioEncoderConfig(
        num_mel_bins=8,
        d_model=32,
        encoder_layers=2,
        encoder_attention_heads=2,
        encoder_ffn_dim=64,
        max_source_positions=16,
        activation_function="gelu",
        dropout=0.0,
        attention_dropout=0.0,
        activation_dropout=0.0,
    )
    torch.manual_seed(0)
    reference = ReferenceEncoder(config).cuda().eval()
    encoder = Qwen2AudioEncoder(config).cuda().eval()
    encoder.load_state_dict(reference.state_dict())

    # The batch keeps its padded width (32 mel frames) while items are shorter,
    # so the packed conv runs over fewer frames than the input. The cases cover
    # an odd longest item and a batch whose items are all far below the padded
    # width. Padding is zero, as the feature extractor produces it.
    mel_frames = 32
    for dtype, atol in ((torch.float32, 1e-6), (torch.bfloat16, 1e-2)):
        reference = reference.to(dtype)
        encoder = encoder.to(dtype)
        for length_list in ((32, 20, 5), (21, 8, 5), (7, 5, 3)):
            lengths = torch.tensor(length_list)
            input_features = torch.randn(3, 8, mel_frames, device="cuda")
            for index, length in enumerate(length_list):
                input_features[index, :, length:] = 0.0

            feat_lengths = (lengths - 1) // 2 + 1
            output_lengths = (feat_lengths - 2) // 2 + 1
            reference_mask = torch.zeros(
                3, 1, 1, (mel_frames - 2) // 2 + 1, device="cuda"
            )
            for index, length in enumerate(feat_lengths.tolist()):
                reference_mask[index, :, :, length:] = float("-inf")

            with torch.no_grad():
                expected = reference(
                    input_features.to(dtype),
                    attention_mask=reference_mask.to(dtype),
                ).last_hidden_state
                packed = encoder(input_features.to(dtype), lengths)

            assert packed.shape == (int(output_lengths.sum()), config.d_model)
            for index, chunk in enumerate(packed.split(output_lengths.tolist())):
                torch.testing.assert_close(
                    chunk.float(),
                    expected[index, : output_lengths[index]].float(),
                    rtol=0,
                    atol=atol,
                )