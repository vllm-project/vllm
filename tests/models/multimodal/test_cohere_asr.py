# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from vllm.config import (
    CompilationConfig,
    ModelConfig,
    SchedulerConfig,
    SpeechToTextConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.model_executor.models.cohere_asr import (
    CohereAsrForConditionalGeneration,
    CohereASRModel,
    RelPositionMultiHeadAttention,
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


def _write_v2_checkpoint(path) -> None:
    """A tiny version-2 checkpoint config, without dither."""
    decoder = {
        "hidden_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "intermediate_size": 64,
        "hidden_act": "silu",
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "attention_bias": False,
        "mlp_bias": False,
        "max_position_embeddings": 64,
        "encoder_hidden_size": 64,
    }
    encoder = {
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "intermediate_size": 128,
        "attention_bias": False,
        "mlp_bias": True,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "convolution_bias": True,
        "conv_kernel_size": 3,
        "subsampling_factor": 8,
        "subsampling_conv_channels": 4,
        "num_mel_bins": 128,
        "attention_output_bias": True,
        "feed_forward_residual_scale": 0.5,
        "qk_norm": True,
        "subsampling_act": "silu",
    }
    config = {
        "architectures": ["CohereAsrV2ForConditionalGeneration"],
        "model_type": "cohere_asr_v2",
        "encoder_config": encoder,
        "decoder_config": decoder,
        "vocab_size": 64,
        "tie_word_embeddings": True,
        "is_encoder_decoder": True,
        "pad_token_id": 2,
        "bos_token_id": 4,
        "eos_token_id": 3,
        "decoder_start_token_id": 5,
    }
    processor = {
        "feature_extractor": {
            "feature_size": 128,
            "sampling_rate": 16000,
            "n_fft": 512,
            "win_length": 400,
            "hop_length": 160,
            "preemphasis": 0.97,
            "padding_value": 0.0,
            "dither": 0.0,
            "max_audio_clip_s": 35,
        },
        "prompt_template": ["<|startoftranscript|>"],
        "prompt_slots": {},
    }
    for name, content in (("config", config), ("processor_config", processor)):
        (path / f"{name}.json").write_text(json.dumps(content))


@pytest.fixture
def encoder_graph_options():
    return {"encoder_cudagraph_max_vision_items_per_batch": 4}


@pytest.fixture(params=[1, 2], ids=["v1", "v2"])
def cohere_encoder_graph(request, tmp_path, dist_init, encoder_graph_options):
    from transformers import CohereAsrConfig

    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager

    if request.param == 1:
        CohereAsrConfig(
            encoder_config={
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_mel_bins": 8,
                "subsampling_conv_channels": 4,
                "conv_kernel_size": 3,
            },
            hidden_size=256,
            num_hidden_layers=1,
            num_attention_heads=4,
            intermediate_size=512,
            max_position_embeddings=64,
            vocab_size=64,
            architectures=["CohereAsrForConditionalGeneration"],
        ).save_pretrained(tmp_path)
    else:
        _write_v2_checkpoint(tmp_path)

    def legacy_config(config):
        config.encoder = {
            "feat_in": 8,
            "n_layers": 2,
            "d_model": 32,
            "feat_out": -1,
            "causal_downsampling": False,
            "subsampling": "dw_striding",
            "subsampling_factor": 8,
            "subsampling_conv_channels": 4,
            "ff_expansion_factor": 2,
            "self_attention_model": "rel_pos",
            "n_heads": 4,
            "att_context_size": [-1, -1],
            "xscaling": False,
            "untie_biases": True,
            "pos_emb_max_len": 5000,
            "conv_kernel_size": 3,
            "conv_norm_type": "batch_norm",
            "conv_context_size": None,
        }
        config.transf_decoder = {
            "config_dict": {
                "hidden_size": 256,
                "num_layers": 1,
                "num_attention_heads": 4,
                "inner_size": 512,
                "max_sequence_length": 64,
                "hidden_act": "relu",
            }
        }
        config.head = {"hidden_size": 256, "num_classes": 64}
        config.max_audio_clip_s = 35
        config.preprocessor = {
            "sample_rate": 16000,
            "window_stride": 0.01,
            "features": 8,
            "dither": 0.0,
        }
        return config

    model_config = ModelConfig(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=64,
        hf_overrides=legacy_config if request.param == 1 else {},
    )
    config = VllmConfig(
        model_config=model_config,
        scheduler_config=SchedulerConfig(
            max_model_len=64,
            max_num_seqs=16,
            max_num_batched_tokens=4096,
            is_encoder_decoder=True,
        ),
        compilation_config=CompilationConfig(
            cudagraph_mm_encoder=True, **encoder_graph_options
        ),
    )
    with (
        set_current_vllm_config(config),
        torch.backends.cudnn.flags(allow_tf32=False),
        torch.random.fork_rng(),
    ):
        torch.manual_seed(7)
        with set_default_torch_dtype(torch.bfloat16):
            model = CohereAsrForConditionalGeneration(  # ty: ignore[abstract-class-instantiation]
                vllm_config=config
            )
            # vLLM linear layers start uninitialized.
            for param in model.parameters():
                nn.init.normal_(param, std=0.1)
        model = model.cuda().eval()
        manager = EncoderCudaGraphManager(
            vllm_config=config,
            device=torch.device("cuda"),
            dtype=torch.bfloat16,
            model=model,
        )
        with torch.inference_mode():
            manager.capture(torch.cuda.graph_pool_handle())
            yield model, manager
        manager.clear()


def _cohere_audio(num_samples: list[int], offset: float = 0.0) -> dict:
    generator = torch.Generator().manual_seed(len(num_samples))
    return {
        "audio_pcm": [
            (torch.randn(n, generator=generator) * 0.1 + offset).cuda()
            for n in num_samples
        ],
        "audio_num_samples": torch.tensor(num_samples),
    }


def _unpadded_graph_forward(model, inputs: dict) -> list[torch.Tensor]:
    """The captured computation, run eagerly on the unpadded batch."""
    buffers = model.prepare_encoder_cudagraph_replay_buffers(inputs, 0, 0).values
    specs = model.get_encoder_cudagraph_item_specs(inputs)
    out = model.encoder_cudagraph_forward(buffers)
    return [row[: spec.output_tokens] for row, spec in zip(out, specs)]


@pytest.mark.parametrize("num_items", [3, 9])
def test_encoder_graph_replay_preserves_frames_and_owned_outputs(
    cohere_encoder_graph, num_items
):
    """Replay must equal the captured computation on the unpadded batch and
    update lengths/data without overwriting retained outputs."""
    model, manager = cohere_encoder_graph
    num_samples = ([82_000, 27_600, 14_800] * num_items)[:num_items]
    inputs = _cohere_audio(num_samples)
    with torch.inference_mode():
        reference = _unpadded_graph_forward(model, inputs)
        actual = manager.execute(inputs)
        assert len(actual) == len(reference) == num_items
        for expected, output in zip(reference, actual):
            torch.testing.assert_close(output, expected, rtol=0, atol=0)
        retained = [output.clone() for output in actual]
        inputs = _cohere_audio([n - 400 for n in num_samples], offset=0.01)
        updated = manager.execute(inputs)
        expected = _unpadded_graph_forward(model, inputs)
        assert len(updated) == len(expected) == num_items
        for first, saved, output, target in zip(actual, retained, updated, expected):
            assert torch.equal(first, saved)
            torch.testing.assert_close(output, target, rtol=0, atol=0)
    assert manager.get_cumulative_stats()["graph_hits"] == 2 * num_items


@pytest.mark.parametrize(
    "encoder_graph_options", [{"encoder_cudagraph_max_token_budget": 1024}]
)
def test_encoder_graph_token_budget_cap_limits_batch(cohere_encoder_graph):
    """A token budget cap below the default batch graphs must capture smaller
    batches rather than fail at startup."""
    model, manager = cohere_encoder_graph
    inputs = _cohere_audio([82_000, 27_600, 14_800])
    with torch.inference_mode():
        reference = _unpadded_graph_forward(model, inputs)
        actual = manager.execute(inputs)
    for expected, output in zip(reference, actual, strict=True):
        torch.testing.assert_close(output, expected, rtol=0, atol=0)
    assert manager.get_cumulative_stats()["graph_hits"] == 3


def test_encoder_graph_oversized_axis_uses_original_eager_path(cohere_encoder_graph):
    """An uncaptured time axis must preserve the original encoder result."""
    model, manager = cohere_encoder_graph
    inputs = _cohere_audio([656_000])
    with torch.inference_mode():
        reference = model.embed_multimodal(**inputs)
        actual = manager.execute(inputs)
    torch.testing.assert_close(actual[0], reference[0], rtol=0, atol=0)
    stats = manager.get_cumulative_stats()
    assert stats["graph_hits"] == 0 and stats["graph_misses"] == 1
