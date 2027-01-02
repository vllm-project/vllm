# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiMo-V2-Omni vision attention and audio tokenizer loading."""

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from vllm.config.multimodal import MultiModalConfig
from vllm.model_executor.models import mimo_v2_omni
from vllm.model_executor.models.interfaces import (
    supports_multimodal_encoder_tp_data,
)
from vllm.model_executor.models.mimo_audio import (
    MimoAudioEncoder,
    MiMoAudioTokenizer,
    MiMoAudioTokenizerConfig,
)
from vllm.platforms import current_platform

EMBED_DIM = 256
NUM_HEADS = 4
HEAD_DIM = 64
WINDOW = 8
# One sequence shorter than the window, one longer.
SEQ_LENS = [5, 37]

TOKENIZER_CONFIG = {
    "max_audio_seconds": 10,
    "stride_size": 2,
    "avg_pooler": 1,
    "d_model": 8,
    "scale_embedding": True,
    "kernel_size": 3,
    "activation_function": "gelu",
    "encoder_layers": 1,
    "encoder_attn_window_size": [-1, -1],
    "encoder_attention_heads": 2,
    "encoder_ffn_dim": 16,
    "n_mels": 4,
    "sampling_rate": 100,
    "hop_length": 10,
    "num_quantizers": 1,
    "codebook_size": [16],
    "threshold_ema_dead_code": 2,
}
ENCODER_CONFIG = {
    "speech_vocab_size": "16-16",
    "speech_zeroemb_idx": "15-15",
    "group_size": 2,
    "audio_channels": 2,
    "input_local_layers": 1,
    "input_local_dim": 8,
    "input_local_attn_heads": 2,
    "input_local_intermediate_size": 16,
    "out_hidden_size": 8,
    "partial_rotary_factor": 0.5,
    "audio_segment_size": 100,
}


def _write_audio_tokenizer(
    model_path: Path, state_dict: dict[str, torch.Tensor]
) -> None:
    audio_dir = model_path / "audio_tokenizer"
    audio_dir.mkdir(parents=True)
    (audio_dir / "config.json").write_text(json.dumps(TOKENIZER_CONFIG))
    save_file(state_dict, str(audio_dir / "model.safetensors"))


def _tokenizer_state_dict() -> dict[str, torch.Tensor]:
    config = MiMoAudioTokenizerConfig(**TOKENIZER_CONFIG)
    return MiMoAudioTokenizer(config).state_dict()


@pytest.fixture
def vision_attn_env(dist_init):
    default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    yield
    torch.set_default_dtype(default_dtype)


def _reference(q, k, v, cu_seqlens, sinks, scale):
    """Dense windowed softmax with the sink as an extra null logit."""
    groups = q.shape[1] // k.shape[1]
    out = torch.empty_like(q, dtype=torch.float32)
    for start, end in zip(cu_seqlens[:-1].tolist(), cu_seqlens[1:].tolist()):
        qs = q[start:end].float()
        ks = k[start:end].float().repeat_interleave(groups, dim=1)
        vs = v[start:end].float().repeat_interleave(groups, dim=1)
        scores = torch.einsum("qhd,khd->hqk", qs, ks) * scale
        pos = torch.arange(end - start, device=q.device)
        outside = (pos.view(-1, 1) - pos.view(1, -1)).abs() > WINDOW
        scores.masked_fill_(outside, -torch.inf)
        sink = sinks.float().view(-1, 1, 1).expand(-1, end - start, 1)
        probs = torch.cat([scores, sink], dim=-1).softmax(-1)[..., :-1]
        out[start:end] = torch.einsum("hqk,khd->qhd", probs, vs)
    return out


@pytest.mark.skipif(
    not current_platform.is_cuda_alike(), reason="requires CUDA or ROCm"
)
@pytest.mark.parametrize("num_kv_heads", [NUM_HEADS, NUM_HEADS // 2])
def test_window_attention_applies_sinks(vision_attn_env, num_kv_heads):
    from vllm.model_executor.models.mimo_v2_omni import MiMoVisionAttention

    torch.manual_seed(0)
    attn = MiMoVisionAttention(
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        num_kv_heads=num_kv_heads,
        qk_channels=HEAD_DIM,
        kv_channels=HEAD_DIM,
        use_sink=True,
        visual_token_window_size=WINDOW,
    ).cuda()
    attn.sinks.data.normal_()

    total = sum(SEQ_LENS)
    q = torch.randn(total, NUM_HEADS, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(total, num_kv_heads, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(total, num_kv_heads, HEAD_DIM, device="cuda", dtype=torch.bfloat16)
    cu_seqlens = torch.tensor(
        [0, *torch.tensor(SEQ_LENS).cumsum(0).tolist()],
        device="cuda",
        dtype=torch.int32,
    )

    out = attn._forward_window_attn(q, k, v, cu_seqlens, max(SEQ_LENS))
    ref = _reference(q, k, v, cu_seqlens, attn.sinks, attn.scale)

    # bf16 attention lands at ~2e-3 here; dropping the sinks lands at ~1e-1.
    error = ((out.float() - ref).norm() / ref.norm()).item()
    assert error < 1e-2, f"sink-corrected output is off by {error:.2e}"


def _build_attention(num_kv_heads: int):
    from vllm.model_executor.models.mimo_v2_omni import MiMoVisionAttention

    torch.manual_seed(0)
    attn = MiMoVisionAttention(
        embed_dim=EMBED_DIM,
        num_heads=NUM_HEADS,
        num_kv_heads=num_kv_heads,
        qk_channels=HEAD_DIM,
        kv_channels=HEAD_DIM,
        use_sink=True,
        visual_token_window_size=WINDOW,
    ).cuda()
    attn.sinks.data.normal_()
    return attn


def _stub_encoder_parallelism(
    monkeypatch, mode: str, world_size: int, rank: int
) -> None:
    """Set the encoder mode and the rank it sees.

    The mode goes through a real `MultiModalConfig`, so `is_vit_use_data_parallel`
    runs its own logic; only the rank is stubbed, because a single-process test
    cannot be rank 1 of a multi-rank group.
    """
    monkeypatch.setattr(
        "vllm.model_executor.models.vision.get_multimodal_config",
        lambda: MultiModalConfig(mm_encoder_tp_mode=mode),
    )
    monkeypatch.setattr(
        mimo_v2_omni.parallel_state,
        "get_tensor_model_parallel_world_size",
        lambda: world_size,
    )
    monkeypatch.setattr(
        mimo_v2_omni.parallel_state, "get_tensor_model_parallel_rank", lambda: rank
    )


def _attention_inputs(num_heads: int, num_kv_heads: int):
    total = sum(SEQ_LENS)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    q = torch.randn(total, num_heads, HEAD_DIM, **opts)
    k = torch.randn(total, num_kv_heads, HEAD_DIM, **opts)
    v = torch.randn(total, num_kv_heads, HEAD_DIM, **opts)
    cu_seqlens = torch.tensor(
        [0, *torch.tensor(SEQ_LENS).cumsum(0).tolist()],
        device="cuda",
        dtype=torch.int32,
    )
    return q, k, v, cu_seqlens


def _relative_error(attn, q, k, v, cu_seqlens, sinks):
    out = attn._forward_window_attn(q, k, v, cu_seqlens, max(SEQ_LENS))
    ref = _reference(q, k, v, cu_seqlens, sinks, attn.scale)
    # bf16 attention lands at ~2e-3 here; dropping the sinks lands at ~1e-1.
    return ((out.float() - ref).norm() / ref.norm()).item()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
@pytest.mark.parametrize("tp_rank", [1, 3])
def test_window_attention_applies_sinks_under_encoder_data_parallel(
    vision_attn_env, monkeypatch, tp_rank
):
    """Every rank runs the whole encoder, so every rank keeps all sinks."""
    _stub_encoder_parallelism(monkeypatch, "data", world_size=4, rank=tp_rank)
    attn = _build_attention(NUM_HEADS)
    q, k, v, cu_seqlens = _attention_inputs(NUM_HEADS, NUM_HEADS)

    error = _relative_error(attn, q, k, v, cu_seqlens, attn.sinks)
    assert error < 1e-2, (
        f"rank {tp_rank} of the data-parallel encoder is off by {error:.2e}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a GPU")
def test_weights_mode_slices_sinks_per_rank(vision_attn_env, monkeypatch):
    """The collapse is data-parallel only: a sharded encoder keeps its slices."""
    _stub_encoder_parallelism(monkeypatch, "weights", world_size=2, rank=1)
    attn = _build_attention(NUM_HEADS)
    heads = NUM_HEADS // 2
    q, k, v, cu_seqlens = _attention_inputs(heads, heads)

    error = _relative_error(attn, q, k, v, cu_seqlens, attn.sinks[heads:])
    assert error < 1e-2, f"rank 1 of the sharded encoder is off by {error:.2e}"


def test_model_advertises_encoder_tp_data():
    """Without the flag the config rejects the mode and falls back to weights."""
    from vllm.model_executor.models.mimo_v2_omni import MiMoV2OmniForCausalLM

    assert supports_multimodal_encoder_tp_data(MiMoV2OmniForCausalLM)


@pytest.mark.core_model
def test_audio_tokenizer_rejects_missing_weights(tmp_path: Path):
    """A partial checkpoint must fail instead of keeping random weights."""
    state_dict = _tokenizer_state_dict()
    del state_dict["encoder.conv1.weight"]
    _write_audio_tokenizer(tmp_path, state_dict)

    with pytest.raises(RuntimeError) as exc_info:
        MimoAudioEncoder(ENCODER_CONFIG, model_path=str(tmp_path))
    assert "encoder.conv1.weight" in str(exc_info.value)


@pytest.mark.core_model
def test_audio_tokenizer_loads_with_unused_decoder_weights(tmp_path: Path):
    """Real checkpoints carry decoder weights the encoder-only model omits."""
    state_dict = _tokenizer_state_dict()
    state_dict["decoder.example.weight"] = torch.zeros(1)
    _write_audio_tokenizer(tmp_path, state_dict)

    encoder = MimoAudioEncoder(ENCODER_CONFIG, model_path=str(tmp_path))
    assert encoder.audio_tokenizer is not None
    loaded = encoder.audio_tokenizer.encoder.conv1.weight
    expected = state_dict["encoder.conv1.weight"].to(loaded.dtype)
    assert torch.equal(loaded, expected)
