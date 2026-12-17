# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The native Qwen2.5-Omni audio tower must match the Transformers one."""

import pytest
import torch
from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import (
    Qwen2_5OmniAudioEncoderConfig,
)
from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import (
    Qwen2_5OmniAudioEncoder as HfAudioEncoder,
)

import vllm.utils.gpu_sync_debug as gpu_sync_debug
from vllm.model_executor.models.qwen2_5_omni_thinker import Qwen2_5OmniAudioEncoder
from vllm.model_executor.models.qwen2_audio import _get_feat_extract_output_lengths
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_default_torch_dtype

CONFIG = Qwen2_5OmniAudioEncoderConfig(
    d_model=64,
    encoder_layers=2,
    encoder_attention_heads=4,
    encoder_ffn_dim=128,
    output_dim=48,
)


def build_encoders(
    device: str, dtype: torch.dtype
) -> tuple[HfAudioEncoder, Qwen2_5OmniAudioEncoder]:
    torch.manual_seed(0)
    hf_encoder = HfAudioEncoder._from_config(CONFIG, attn_implementation="sdpa")
    hf_encoder = hf_encoder.to(device, dtype).eval()
    with torch.device(device), set_default_torch_dtype(dtype):
        encoder = Qwen2_5OmniAudioEncoder(CONFIG)
    # The checkpoint has no k_proj bias; loading must still initialize its slice
    # of the fused bias.
    for param in encoder.parameters():
        param.data.fill_(torch.nan)
    loaded = encoder.load_weights(hf_encoder.state_dict().items())
    assert loaded == set(dict(encoder.named_parameters()))
    for module in encoder.modules():
        if quant_method := getattr(module, "quant_method", None):
            quant_method.process_weights_after_loading(module)
    return hf_encoder, encoder


@pytest.mark.parametrize(
    "feature_lens",
    [
        pytest.param([200], id="one_full_chunk"),
        pytest.param([37], id="short_odd"),
        # Padded chunks with an odd frame count, and odd token counts whose tail
        # pooling drops.
        pytest.param([950, 131, 1, 401], id="ragged_batch"),
    ],
)
@torch.inference_mode()
def test_audio_tower_matches_hf(feature_lens, default_vllm_config, dist_init):
    device = "cuda" if current_platform.is_cuda_alike() else "cpu"
    # The flash-family kernels do not support fp32.
    dtype, tol = (torch.bfloat16, 3e-2) if device == "cuda" else (torch.float32, 1e-5)
    hf_encoder, encoder = build_encoders(device, dtype)

    lens = torch.tensor(feature_lens, device="cpu")
    features = torch.randn(CONFIG.num_mel_bins, sum(feature_lens)).to(device, dtype)
    output = encoder(features, lens)

    aftercnn_lens, output_lens = _get_feat_extract_output_lengths(lens)
    assert output.shape == (int(output_lens.sum()), CONFIG.output_dim)
    expected = hf_encoder(
        features, feature_lens=lens.to(device), aftercnn_lens=aftercnn_lens.to(device)
    ).last_hidden_state
    torch.testing.assert_close(output, expected, rtol=tol, atol=tol)


@pytest.mark.skipif(not current_platform.is_cuda_alike(), reason="Requires a GPU")
@torch.inference_mode()
def test_audio_tower_has_no_gpu_sync(monkeypatch, default_vllm_config, dist_init):
    _, encoder = build_encoders("cuda", torch.bfloat16)
    lens = torch.tensor([950, 130], device="cpu")
    features = torch.randn(
        CONFIG.num_mel_bins, int(lens.sum()), device="cuda", dtype=torch.bfloat16
    )

    monkeypatch.setattr(gpu_sync_debug, "_SYNC_CHECK_MODE", "error")
    monkeypatch.setattr(gpu_sync_debug, "_sync_check_enabled", False)
    gpu_sync_debug.enable_gpu_sync_check()
    gpu_sync_debug.with_gpu_sync_check(encoder)(features, lens)
