# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch.nn as nn

from vllm.model_executor.models.qwen_audio_jev import (
    JevAudioAdaptor,
    JevAudioEncoder,
    JevTinyAudioEncoder,
    jev_audio_token_count,
    jev_log_mel,
)
from vllm.platforms import current_platform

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
    "adaptor_downsample_rate": 2,
    "adaptor_num_layers": 2,
    "adaptor_ffn_dim": 64,
    "adaptor_attention_heads": 4,
}


def _init_stacked_linears(module: nn.Module) -> None:
    """Initialize vLLM parallel linear weights (allocated uninitialized)."""
    with torch.no_grad():
        for sub in module.modules():
            if hasattr(sub, "quant_method") and hasattr(sub, "weight"):
                sub.weight.normal_(0.0, sub.input_size**-0.5)
                if getattr(sub, "bias", None) is not None:
                    sub.bias.normal_(0.0, 0.1)
                sub.quant_method.process_weights_after_loading(sub)


@pytest.mark.usefixtures("dist_init")
@pytest.mark.parametrize("encoder_cls", [JevAudioEncoder, JevTinyAudioEncoder])
@pytest.mark.parametrize("frames", [1, 5, 16, 21, 22, 23])
def test_encoder_batch_independence(encoder_cls, frames):
    """A clip encodes the same alone and alongside a longer neighbour."""
    torch.manual_seed(0)
    device = current_platform.device_type
    encoder = encoder_cls(CONFIG).to(device=device, dtype=torch.float32).eval()
    _init_stacked_linears(encoder)
    clip = torch.randn(frames, 8, device=device, dtype=torch.float32)
    neighbour = torch.randn(40, 8, device=device, dtype=torch.float32)

    with torch.inference_mode():
        alone, alone_lens = encoder([clip])
        batched, batched_lens = encoder([clip, neighbour])

    assert batched_lens == [alone_lens[0], 10]
    first, second = batched.split(batched_lens)
    assert second.shape[0] == 10
    torch.testing.assert_close(first, alone, rtol=1e-3, atol=1e-3)


@pytest.mark.usefixtures("dist_init")
def test_adaptor_batch_independence():
    torch.manual_seed(0)
    device = current_platform.device_type
    adaptor = JevAudioAdaptor(CONFIG, hidden_size=32).to(device=device).eval()
    _init_stacked_linears(adaptor)
    x0 = torch.randn(5, CONFIG["encoder_dim"], device=device)
    x1 = torch.randn(10, CONFIG["encoder_dim"], device=device)

    with torch.inference_mode():
        (alone,) = adaptor.adapt(x0, [5])
        out0, out1 = adaptor.adapt(torch.cat([x0, x1]), [5, 10])

    assert out0.shape == (3, 32)
    assert out1.shape == (5, 32)
    torch.testing.assert_close(out0, alone, rtol=1e-3, atol=1e-3)


def test_audio_token_count_follows_windows():
    # 60 s windows of 6000 frames; the tail rounds up.
    assert jev_audio_token_count(6000, 8, 6000) == 750
    assert jev_audio_token_count(6000 * 2 + 1234, 8, 6000) == 1655
    assert jev_audio_token_count(500, 16, 6000) == 32


def test_log_mel_shape_and_floor():
    filters = torch.rand(128, 201)
    mel = jev_log_mel(torch.randn(16000) * 0.1, filters)
    assert mel.shape == (100, 128)
    # The dynamic range is floored 8 decades below the clip's maximum.
    assert (mel.max() - mel.min()) * 4 <= 8.0 + 1e-4
