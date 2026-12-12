# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for ColQwen3 late interaction model for multi-modal retrieval.

ColQwen3 is a multi-vector retrieval model based on Qwen3-VL backbone with
ColBERT-style late interaction scoring (MaxSim). It produces per-token
embeddings for both text and image inputs.
"""

from io import BytesIO
from pathlib import Path

import pybase64 as base64
import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from transformers import Qwen2VLImageProcessor, Qwen3VLConfig

from vllm.config import (
    DeviceConfig,
    LoadConfig,
    ModelConfig,
    VllmConfig,
)
from vllm.entrypoints.pooling.scoring.types import ScoreMultiModalParam
from vllm.model_executor.model_loader import get_model
from vllm.renderers.chat_utils import (
    ChatCompletionContentPartImageParam,
    ChatCompletionContentPartTextParam,
)

from ....conftest import VllmRunner

MODELS = [
    "TomoroAI/tomoro-colqwen3-embed-4b",
    "OpenSearch-AI/Ops-Colqwen3-4B",
    "nvidia/nemotron-colembed-vl-4b-v2",
]

EMBED_DIMS = {
    "TomoroAI/tomoro-colqwen3-embed-4b": 320,
    "OpenSearch-AI/Ops-Colqwen3-4B": 2560,
    "nvidia/nemotron-colembed-vl-4b-v2": 2560,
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
# The Tomoro model needs room for its vision encoder and a 4096-token KV cache
# on the 16 GiB devices used by the H200 MIG test lane.
GPU_MEMORY_UTILIZATION = 0.8


@pytest.fixture(scope="module", params=MODELS)
def colqwen3_model(request, vllm_runner):
    model = request.param
    with vllm_runner(
        model,
        runner="pooling",
        dtype=DTYPE,
        max_model_len=4096,
        enforce_eager=True,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
    ) as vllm_model:
        yield model, vllm_model


def _make_base64_image(
    width: int = 64, height: int = 64, color: tuple[int, int, int] = (255, 0, 0)
) -> str:
    """Create a small solid-color PNG image and return its base64 data URI."""
    img = Image.new("RGB", (width, height), color)
    buf = BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode()
    return f"data:image/png;base64,{b64}"


def _make_image_mm_param(
    image_uri: str,
    text: str | None = None,
) -> ScoreMultiModalParam:
    """Build a ScoreMultiModalParam containing an image (and optional text)."""
    content: list = [
        ChatCompletionContentPartImageParam(
            type="image_url",
            image_url={"url": image_uri},
        ),
    ]
    if text is not None:
        content.append(
            ChatCompletionContentPartTextParam(type="text", text=text),
        )
    return ScoreMultiModalParam(content=content)


def _make_text_mm_param(text: str) -> ScoreMultiModalParam:
    """Build a ScoreMultiModalParam containing only text."""
    return ScoreMultiModalParam(
        content=[ChatCompletionContentPartTextParam(type="text", text=text)],
    )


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


def test_colqwen3_token_embed(colqwen3_model) -> None:
    model, vllm_model = colqwen3_model
    _run_token_embed_test(vllm_model, model)


def test_colqwen3_late_interaction_scoring(colqwen3_model) -> None:
    _, vllm_model = colqwen3_model
    _run_late_interaction_test(vllm_model)


def test_colqwen3_relevance_ordering(colqwen3_model) -> None:
    _, vllm_model = colqwen3_model
    _run_relevance_test(vllm_model)


# ── Multimodal scoring tests ────────────────────────────────


def _run_multimodal_text_query_image_docs_test(
    vllm_model: VllmRunner,
) -> None:
    """Score a text query against image documents via the multimodal path.

    Verifies that score_data_to_prompts correctly handles image content
    and produces valid MaxSim scores.
    """
    red_image = _make_base64_image(64, 64, color=(255, 0, 0))
    blue_image = _make_base64_image(64, 64, color=(0, 0, 255))

    query = "Describe the red object"
    image_docs = [
        _make_image_mm_param(red_image),
        _make_image_mm_param(blue_image),
    ]

    scores = vllm_model.llm.score(query, image_docs)

    assert len(scores) == 2
    for s in scores:
        assert isinstance(s.outputs.score, float)


def _run_multimodal_mixed_docs_test(
    vllm_model: VllmRunner,
) -> None:
    """Score a text query against a mix of text and image documents.

    Ensures the late-interaction path handles heterogeneous document
    types (plain strings alongside ScoreMultiModalParam images) in
    a single call.
    """
    red_image = _make_base64_image(64, 64, color=(255, 0, 0))

    query = "What is the capital of France?"
    documents: list = [
        "The capital of France is Paris.",
        _make_image_mm_param(red_image),
    ]

    scores = vllm_model.llm.score(query, documents)

    assert len(scores) == 2
    for s in scores:
        assert isinstance(s.outputs.score, float)
    # Text document about France should score higher than a random image
    assert scores[0].outputs.score > scores[1].outputs.score


def _run_multimodal_image_query_text_docs_test(
    vllm_model: VllmRunner,
) -> None:
    """Score an image query against text documents.

    Verifies the reverse direction: multimodal query with text-only
    documents through the late-interaction scoring path.
    """
    red_image = _make_base64_image(64, 64, color=(255, 0, 0))
    image_query = _make_image_mm_param(red_image, text="red color")

    documents = [
        "A bright red sports car.",
        "The weather forecast shows rain tomorrow.",
    ]

    scores = vllm_model.llm.score(image_query, documents)

    assert len(scores) == 2
    for s in scores:
        assert isinstance(s.outputs.score, float)


def test_colqwen3_multimodal_text_query_image_docs(colqwen3_model) -> None:
    _, vllm_model = colqwen3_model
    _run_multimodal_text_query_image_docs_test(vllm_model)


def test_colqwen3_multimodal_mixed_docs(colqwen3_model) -> None:
    _, vllm_model = colqwen3_model
    _run_multimodal_mixed_docs_test(vllm_model)


def test_colqwen3_multimodal_image_query_text_docs(colqwen3_model) -> None:
    _, vllm_model = colqwen3_model
    _run_multimodal_image_query_text_docs_test(vllm_model)


def _write_colqwen3_checkpoint(
    path: Path,
    *,
    include_proj_bias: bool,
    proj_prefix: str = "custom_text_proj",
    vocab_size: int = 16,
    hidden_size: int = 4,
) -> None:
    Qwen3VLConfig(
        architectures=["ColQwen3"],
        text_config=dict(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            intermediate_size=8,
            num_hidden_layers=1,
            num_attention_heads=1,
            num_key_value_heads=1,
            head_dim=hidden_size,
            layer_types=["full_attention"],
            tie_word_embeddings=False,
        ),
        vision_config=dict(
            depth=1,
            hidden_size=hidden_size,
            intermediate_size=8,
            num_heads=1,
            out_hidden_size=hidden_size,
            num_position_embeddings=4,
            deepstack_visual_indexes=[],
            patch_size=2,
            spatial_merge_size=1,
            temporal_patch_size=1,
            in_channels=3,
        ),
        embed_dim=8,
    ).save_pretrained(path)
    Qwen2VLImageProcessor(
        patch_size=2,
        temporal_patch_size=1,
        merge_size=1,
        size={"shortest_edge": 4, "longest_edge": 64},
    ).save_pretrained(path)

    h = hidden_size
    tensors = {
        "model.language_model.embed_tokens.weight": torch.ones(vocab_size, h),
        "model.language_model.norm.weight": torch.ones(h),
        "model.language_model.layers.0.input_layernorm.weight": torch.ones(h),
        "model.language_model.layers.0.post_attention_layernorm.weight": torch.ones(h),
        "model.language_model.layers.0.self_attn.q_norm.weight": torch.ones(h),
        "model.language_model.layers.0.self_attn.k_norm.weight": torch.ones(h),
        "model.language_model.layers.0.self_attn.o_proj.weight": torch.zeros(h, h),
        "model.language_model.layers.0.mlp.down_proj.weight": torch.zeros(h, 8),
        "model.visual.patch_embed.proj.weight": torch.zeros(h, 3, 1, 2, 2),
        "model.visual.patch_embed.proj.bias": torch.zeros(h),
        "model.visual.pos_embed.weight": torch.zeros(4, h),
        "model.visual.blocks.0.norm1.weight": torch.ones(h),
        "model.visual.blocks.0.norm1.bias": torch.zeros(h),
        "model.visual.blocks.0.norm2.weight": torch.ones(h),
        "model.visual.blocks.0.norm2.bias": torch.zeros(h),
        "model.visual.merger.norm.weight": torch.ones(h),
        "model.visual.merger.norm.bias": torch.zeros(h),
        f"{proj_prefix}.weight": torch.full((8, h), 3.0),
    }
    if include_proj_bias:
        tensors[f"{proj_prefix}.bias"] = torch.full((8,), 5.0)
    save_file(tensors, str(path / "model.safetensors"))


@pytest.mark.cpu_test
@pytest.mark.usefixtures("dist_init")
@pytest.mark.parametrize(
    ("include_proj_bias", "expected_bias"),
    [(True, 5.0), (False, 0.0)],
    ids=["trained-bias", "bias-less"],
)
@pytest.mark.parametrize(
    "proj_prefix",
    ["custom_text_proj", "embedding_proj_layer"],
    ids=["colpali-naming", "tomoroai-naming"],
)
def test_colqwen3_loads_projection_bias(
    tmp_path: Path,
    include_proj_bias: bool,
    expected_bias: float,
    proj_prefix: str,
) -> None:
    """A trained projection bias must be applied, not silently dropped."""
    _write_colqwen3_checkpoint(
        tmp_path, include_proj_bias=include_proj_bias, proj_prefix=proj_prefix
    )
    vllm_config = VllmConfig(
        model_config=ModelConfig(
            model=str(tmp_path),
            skip_tokenizer_init=True,
            dtype="float32",
            runner="pooling",
        ),
        device_config=DeviceConfig(device="cpu"),
        load_config=LoadConfig(),
    )
    model = get_model(vllm_config=vllm_config)

    proj = model.custom_text_proj
    assert proj.bias is not None
    assert torch.all(proj.bias == expected_bias)

    # Assert the projection semantics too: a dropped bias computes `xW` and
    # would miss `expected_bias` on every element.
    x = torch.ones(1, 2, proj.in_features)
    expected = x @ proj.weight.T + expected_bias
    torch.testing.assert_close(proj(x), expected)
