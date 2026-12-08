# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for ColQwen3.5 late interaction model for multi-modal retrieval.

ColQwen3.5 is a multi-vector retrieval model based on Qwen3.5 backbone with
ColBERT-style late interaction scoring (MaxSim). It produces per-token
embeddings for both text and image inputs.
"""

from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from vllm import PoolingParams

from ....conftest import VllmRunner

MODELS = [
    "vllm/colqwen3.5-4.5B-v3",
]

EMBED_DIMS = {
    "vllm/colqwen3.5-4.5B-v3": 320,
}

TEXT_QUERIES = [
    "What is the capital of France?",
    "Describe the contents of the document.",
]

TEXT_DOCUMENTS = [
    "The capital of France is Paris.",
    "This document contains important financial data.",
]

DTYPE = "half"


@pytest.fixture(scope="module", params=MODELS)
def colqwen3_5_model(request, vllm_runner):
    model = request.param
    with vllm_runner(
        model,
        runner="pooling",
        dtype=DTYPE,
        max_model_len=4096,
        enforce_eager=True,
    ) as vllm_model:
        yield model, vllm_model


def _run_token_embed_test(
    vllm_model: VllmRunner,
    model: str,
) -> None:
    """Verify per-token embedding shape and L2 normalization."""
    outputs = vllm_model.token_embed([TEXT_QUERIES[0]])

    assert len(outputs) == 1
    emb = torch.tensor(outputs[0])
    # Token embeddings should be 2D: [num_tokens, embed_dim]
    assert emb.dim() == 2
    assert emb.shape[1] == EMBED_DIMS[model]
    assert emb.shape[0] > 1

    # Verify L2 normalization
    norms = torch.norm(emb, p=2, dim=-1)
    torch.testing.assert_close(
        norms,
        torch.ones_like(norms),
        rtol=1e-2,
        atol=1e-2,
    )


def _run_late_interaction_test(
    vllm_model: VllmRunner,
) -> None:
    """Verify MaxSim scoring matches manual computation."""
    from vllm.entrypoints.pooling.scoring.utils import compute_maxsim_score

    q_outputs = vllm_model.token_embed([TEXT_QUERIES[0]])
    d_outputs = vllm_model.token_embed([TEXT_DOCUMENTS[0]])

    q_emb = torch.tensor(q_outputs[0])
    d_emb = torch.tensor(d_outputs[0])

    manual_score = compute_maxsim_score(q_emb, d_emb).item()

    vllm_scores = vllm_model.score(TEXT_QUERIES[0], TEXT_DOCUMENTS[0])

    assert len(vllm_scores) == 1
    assert vllm_scores[0] == pytest.approx(manual_score, rel=0.01)


def _run_relevance_test(
    vllm_model: VllmRunner,
) -> None:
    """Verify that relevant documents score higher than irrelevant ones."""
    query = "What is machine learning?"
    documents = [
        "Machine learning is a subset of artificial intelligence.",
        "The weather forecast shows rain tomorrow.",
        "Deep learning uses neural networks for complex tasks.",
    ]

    scores = vllm_model.score(query, documents)

    assert len(scores) == 3
    assert scores[0] > scores[1], "ML doc should score higher than weather doc"
    assert scores[2] > scores[1], "DL doc should score higher than weather doc"


def test_colqwen3_5_token_embed(colqwen3_5_model) -> None:
    model, vllm_model = colqwen3_5_model
    _run_token_embed_test(vllm_model, model)


def test_colqwen3_5_late_interaction_scoring(colqwen3_5_model) -> None:
    _, vllm_model = colqwen3_5_model
    _run_late_interaction_test(vllm_model)


def test_colqwen3_5_relevance_ordering(colqwen3_5_model) -> None:
    _, vllm_model = colqwen3_5_model
    _run_relevance_test(vllm_model)


@pytest.mark.parametrize(
    ("contract", "expected_is_causal"),
    [("causal", True), ("bidirectional", False)],
)
def test_colqwen3_5_config_applies_declared_attention_contract(
    contract: str,
    expected_is_causal: bool,
) -> None:
    from vllm.model_executor.models.config import (
        MODELS_CONFIG_MAP,
        ColQwen3_5Config,
    )

    assert MODELS_CONFIG_MAP["ColQwen3_5"] is ColQwen3_5Config

    hf_config = SimpleNamespace(retrieval_attention_contract=contract)
    text_config = SimpleNamespace()
    model_config = SimpleNamespace(
        hf_config=hf_config,
        hf_text_config=text_config,
    )
    ColQwen3_5Config.verify_and_update_model_config(model_config)
    assert hf_config.is_causal is expected_is_causal
    assert text_config.is_causal is expected_is_causal


@pytest.mark.parametrize(
    "hf_config",
    [
        SimpleNamespace(),
        SimpleNamespace(retrieval_attention_contract="unsupported"),
        SimpleNamespace(
            retrieval_attention_contract="causal",
            text_config=SimpleNamespace(retrieval_attention_contract="bidirectional"),
        ),
    ],
)
def test_colqwen3_5_config_rejects_invalid_attention_contract(hf_config) -> None:
    from vllm.model_executor.models.config import ColQwen3_5Config

    text_config = getattr(hf_config, "text_config", SimpleNamespace())
    model_config = SimpleNamespace(
        hf_config=hf_config,
        hf_text_config=text_config,
    )
    with pytest.raises(ValueError, match="retrieval_attention_contract"):
        ColQwen3_5Config.verify_and_update_model_config(model_config)


def test_colqwen3_5_bidirectional_contract_builds_encoder_only_attention(
    monkeypatch,
) -> None:
    from vllm.model_executor.models import qwen3_next
    from vllm.model_executor.models.config import ColQwen3_5Config
    from vllm.v1.attention.backend import AttentionType

    hf_config = SimpleNamespace(retrieval_attention_contract="bidirectional")
    text_config = SimpleNamespace(
        hidden_size=256,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        max_position_embeddings=4096,
        rope_parameters={},
        rms_norm_eps=1e-6,
    )
    model_config = SimpleNamespace(
        hf_config=hf_config,
        hf_text_config=text_config,
    )
    ColQwen3_5Config.verify_and_update_model_config(model_config)

    captured = {}

    class FakeAttention(torch.nn.Module):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__()
            captured["attn_type"] = kwargs["attn_type"]

    monkeypatch.setattr(qwen3_next, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(
        qwen3_next, "QKVParallelLinear", lambda *args, **kwargs: torch.nn.Identity()
    )
    monkeypatch.setattr(
        qwen3_next, "RowParallelLinear", lambda *args, **kwargs: torch.nn.Identity()
    )
    monkeypatch.setattr(
        qwen3_next,
        "get_rope",
        lambda *args, **kwargs: SimpleNamespace(is_neox_style=False),
    )
    monkeypatch.setattr(
        qwen3_next, "Qwen3NextRMSNorm", lambda *args, **kwargs: torch.nn.Identity()
    )
    monkeypatch.setattr(qwen3_next, "Attention", FakeAttention)

    qwen3_next.Qwen3NextAttention(text_config)

    assert captured["attn_type"] is AttentionType.ENCODER_ONLY


def test_colqwen3_5_encoder_only_attention_has_no_kv_cache_spec() -> None:
    from vllm.model_executor.layers.attention import Attention
    from vllm.v1.attention.backend import AttentionType

    attention = SimpleNamespace(attn_type=AttentionType.ENCODER_ONLY)
    vllm_config = SimpleNamespace(cache_config=SimpleNamespace(block_size=16))

    assert Attention.get_kv_cache_config(attention, vllm_config) is None


@pytest.fixture(scope="module")
def omnievie_model(vllm_runner):
    with vllm_runner(
        "tencent/OmniEVIE-4B",
        runner="pooling",
        max_model_len=2048,
        max_num_seqs=4,
        enforce_eager=True,
        limit_mm_per_prompt={"image": 1, "video": 1},
    ) as vllm_model:
        yield vllm_model.llm


def test_omnievie_token_embeddings_use_normalized_prefix(omnievie_model) -> None:
    """Text, image, and video embeddings use the same prefix projection."""
    image = Image.new("RGB", (256, 256), "red")
    frames = np.stack([np.asarray(image)] * 4)
    video_metadata = {
        "fps": 1.0,
        "duration": 4.0,
        "total_num_frames": 4,
        "frames_indices": list(range(4)),
        "video_backend": "opencv",
        "do_sample_frames": False,
    }
    prompts = [
        "A red square." + "<|endoftext|>" * 10,
        {
            "prompt": "<|vision_start|><|image_pad|><|vision_end|>",
            "multi_modal_data": {"image": image},
        },
        {
            "prompt": "<|video_pad|>",
            "multi_modal_data": {"video": (frames, video_metadata)},
        },
    ]
    for prompt in prompts:
        # Encode both requests together so the comparison isolates pooling
        # from numerical differences due to different model batch shapes.
        full, prefix = omnievie_model.encode(
            [prompt, prompt],
            pooling_task="token_embed",
            pooling_params=[PoolingParams(), PoolingParams(dimensions=64)],
        )
        assert full.outputs.data.shape == (len(full.prompt_token_ids), 2048)
        norms = full.outputs.data.float().norm(dim=-1)
        torch.testing.assert_close(norms, torch.ones_like(norms))
        torch.testing.assert_close(
            prefix.outputs.data.float(),
            F.normalize(full.outputs.data.float()[:, :64], dim=-1),
            atol=1e-3,
            rtol=1e-3,
        )


def test_omnievie_token_embedding_attends_to_suffix(omnievie_model) -> None:
    outputs = omnievie_model.encode(
        ["The capital is Paris.", "The capital is Tokyo."],
        pooling_task="token_embed",
    )
    first, second = outputs
    assert first.prompt_token_ids[0] == second.prompt_token_ids[0]
    assert not torch.allclose(first.outputs.data[0], second.outputs.data[0])


@pytest.mark.core_model
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_omnievie_vision_matches_reference_in_mixed_batches(dist_init, dtype) -> None:
    """Interpolation and rotary precision must survive mixed image/video batches."""
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

    from vllm.config import ModelConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.models.omnievie import OmniEVIEVisionEncoder
    from vllm.platforms import current_platform
    from vllm.utils.torch_utils import set_default_torch_dtype
    from vllm.v1.attention.backends.registry import AttentionBackendEnum

    torch.manual_seed(0)
    config = Qwen3_5VisionConfig(
        depth=3,
        hidden_size=128,
        intermediate_size=256,
        num_heads=2,
        out_hidden_size=128,
        patch_size=2,
        temporal_patch_size=2,
        spatial_merge_size=2,
        num_position_embeddings=64,
        attn_implementation="sdpa",
    )
    device = current_platform.device_type
    model_config = ModelConfig(
        model="tencent/OmniEVIE-4B", runner="pooling", dtype=dtype, max_model_len=4096
    )
    assert (
        model_config.get_multimodal_config().mm_encoder_attn_backend
        == AttentionBackendEnum.TORCH_SDPA
    )
    with (
        set_current_vllm_config(VllmConfig(model_config=model_config)),
        set_default_torch_dtype(dtype),
    ):
        reference = Qwen3_5VisionModel(config).eval().to(device)
        encoder = OmniEVIEVisionEncoder(config).eval().to(device)
    encoder.load_weights(reference.state_dict().items())
    grids = torch.tensor([[1, 4, 6], [2, 6, 4], [1, 2, 2]])
    sizes = grids.prod(-1).tolist()
    pixels = torch.randn(sum(sizes), 3 * 2 * 2 * 2, device=device, dtype=dtype)
    chunks = pixels.split(sizes)
    stages = (
        "patch_embed.proj",
        "blocks.0.norm1",
        "blocks.0.attn.qkv",
        "blocks.0.attn.proj",
        "blocks.0.norm2",
        "blocks.0.mlp.linear_fc1",
        *(f"blocks.{index}.mlp.linear_fc2" for index in range(config.depth)),
        "merger",
    )
    input_stages = (
        ("blocks.0.norm1", "blocks.0.norm1_input"),
        ("blocks.0.attn.proj", "blocks.0.sdpa_output"),
        ("blocks.0.norm2", "blocks.0.norm2_input"),
        ("blocks.0.mlp.linear_fc2", "blocks.0.mlp.linear_fc2_input"),
    )

    def trace_vision(model, chunk, grid):
        activations: dict[str, torch.Tensor] = {}

        def capture(name, output) -> None:
            if isinstance(output, tuple):
                output = output[0]
            activations[name] = output.flatten().float()

        with ExitStack() as stack:
            for name in stages:
                handle = model.get_submodule(name).register_forward_hook(
                    lambda _module, _args, output, name=name: capture(name, output)
                )
                stack.callback(handle.remove)
            for name, stage in input_stages:
                handle = model.get_submodule(name).register_forward_pre_hook(
                    lambda _module, args, stage=stage: capture(stage, args[0])
                )
                stack.callback(handle.remove)
            output = model(chunk, grid)
        return output, activations

    expected_outputs = []
    single_outputs = []
    for chunk, grid in zip(chunks, grids, strict=True):
        output, hf_trace = trace_vision(reference, chunk, grid[None].to(device))
        single, vllm_trace = trace_vision(encoder, chunk, grid[None])
        expected_outputs.append(output.pooler_output)
        single_outputs.append(single)
        for stage, activation in hf_trace.items():
            error = (vllm_trace[stage] - activation).abs()
            print(
                f"OmniEVIE {dtype} grid={grid.tolist()} {stage}: "
                f"max_abs={error.max().item():.3e} mean_abs={error.mean().item():.3e}"
            )

    actual = encoder(pixels, grids)
    expected = torch.cat(expected_outputs)
    singles = torch.cat(single_outputs)
    print(f"OmniEVIE {dtype} mixed_vs_single_equal={torch.equal(actual, singles)}")
    tolerance = 1e-6 if dtype == torch.float32 else 0.0
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(actual, singles, atol=0, rtol=0)


@pytest.mark.core_model
@pytest.mark.parametrize(
    ("model_options", "error"),
    [
        ({"mm_encoder_attn_backend": "TRITON_ATTN"}, "mm_encoder_attn_backend"),
        ({"mm_encoder_attn_dtype": "fp8"}, "mm_encoder_attn_dtype"),
    ],
)
def test_omnievie_rejects_unsupported_vision_attention_options(
    model_options, error
) -> None:
    from vllm.config import ModelConfig

    with pytest.raises(ValueError, match=error):
        ModelConfig(model="tencent/OmniEVIE-4B", runner="pooling", **model_options)


@pytest.mark.core_model
@pytest.mark.parametrize("option", ["compile_mm_encoder", "cudagraph_mm_encoder"])
def test_omnievie_rejects_vision_compilation(option) -> None:
    from vllm.config import (
        CompilationConfig,
        ModelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.model_executor.models.omnievie import OmniEVIEVisionEncoder

    model_config = ModelConfig(model="tencent/OmniEVIE-4B", runner="pooling")
    config = VllmConfig(
        model_config=model_config,
        compilation_config=CompilationConfig(**{option: True}),
    )
    with (
        set_current_vllm_config(config),
        pytest.raises(ValueError, match=option),
    ):
        OmniEVIEVisionEncoder(model_config.hf_config.vision_config)
