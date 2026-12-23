# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn.functional as F

from vllm.model_executor.models.qwen_audio_jev import (
    JevAudioEncoder,
    JevTinyAudioEncoder,
)

CONFIG = {
    "input_size": 8,
    "encoder_dim": 32,
    "conv_dim": 24,
    "num_blocks": 2,
    "attention_heads": 4,
    "kv_heads": 2,
    "head_dim": 8,
    "intermediate_size": 48,
    "kernel_size": 5,
    "block_causal_size": 4,
    "rope_theta": 10000.0,
    "rms_norm_eps": 1e-6,
}


@pytest.mark.parametrize("encoder_cls", [JevAudioEncoder, JevTinyAudioEncoder])
@pytest.mark.parametrize("frames", [1, 5, 16, 21, 22, 23])
def test_encoder_ignores_padding(encoder_cls, frames):
    """A clip encodes the same alone and padded to a longer neighbour's length."""
    torch.manual_seed(0)
    encoder = encoder_cls(CONFIG).double().eval()
    clip = torch.randn(1, frames, 8, dtype=torch.double)
    neighbour = torch.randn(1, 40, 8, dtype=torch.double)

    with torch.inference_mode():
        alone, _ = encoder(clip, torch.tensor([frames]))
        batch = torch.cat([F.pad(clip, (0, 0, 0, 40 - frames)), neighbour])
        batched, lengths = encoder(batch, torch.tensor([frames, 40]))

    assert lengths.tolist() == [alone.shape[1], 10]
    # The adaptor stacks frames across the clip's end, so those must be zero.
    expected = F.pad(alone, (0, 0, 0, 10 - alone.shape[1]))
    torch.testing.assert_close(batched[:1], expected, rtol=0, atol=1e-6)
