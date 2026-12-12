# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for ColQwen3 late interaction model for multi-modal retrieval.

ColQwen3 is a multi-vector retrieval model based on Qwen3-VL backbone with
ColBERT-style late interaction scoring (MaxSim). It produces per-token
embeddings for both text and image inputs.
"""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import pybase64 as base64
import pytest
import torch
from PIL import Image
from transformers import AutoModel, Qwen2VLImageProcessor, Qwen3VLConfig

from vllm.config import (
    DeviceConfig,
    LoadConfig,
    ModelConfig,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.entrypoints.pooling.scoring.types import ScoreMultiModalParam
from vllm.model_executor.models.colqwen3 import (
    Qwen3VLNemotronEmbedModel,
    _SkipFinalNorm,
)
from vllm.outputs import ScoringRequestOutput
from vllm.renderers.chat_utils import (
    ChatCompletionContentPartImageParam,
    ChatCompletionContentPartTextParam,
)
from vllm.v1.attention.backend import AttentionType

from ....conftest import HfRunner, VllmRunner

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

DTYPE = "float32"
ATOL = 1e-5
# The Tomoro model needs room for its vision encoder and a 4096-token KV cache
# on the 16 GiB devices used by the H200 MIG test lane.
GPU_MEMORY_UTILIZATION = 0.8


def _hf_reference_embeddings(runner: HfRunner) -> torch.Tensor:
    inputs = runner.tokenizer(TEXT_QUERIES[0], return_tensors="pt").to(runner.device)
    with torch.inference_mode():
        output = runner.model(**inputs)
    if hasattr(output, "embeddings"):
        embedding = output.embeddings[0]
    elif torch.is_tensor(output):
        embedding = output[0] if output.dim() == 3 else output
    else:
        embedding = torch.nn.functional.normalize(output.last_hidden_state[0], dim=-1)
    return embedding.float().cpu()


@dataclass
class ColQwen3Results:
    query: torch.Tensor
    document: torch.Tensor
    scores: list[float]
    relevance: list[float]
    image_docs: list[ScoringRequestOutput]
    mixed_docs: list[ScoringRequestOutput]
    image_query: list[ScoringRequestOutput]


@pytest.fixture(scope="class")
def results(model, vllm_runner) -> ColQwen3Results:
    with vllm_runner(
        model,
        runner="pooling",
        dtype=DTYPE,
        max_model_len=4096,
        enforce_eager=True,
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        mm_encoder_attn_backend="TORCH_SDPA",
        attention_config={"backend": "FLEX_ATTENTION"},
    ) as vllm_model:
        (query,) = vllm_model.token_embed([TEXT_QUERIES[0]])
        (document,) = vllm_model.token_embed([TEXT_DOCUMENTS[0]])
        return ColQwen3Results(
            query=torch.as_tensor(query).cpu(),
            document=torch.as_tensor(document).cpu(),
            scores=vllm_model.score(TEXT_QUERIES[0], TEXT_DOCUMENTS[0]),
            relevance=_score_relevance(vllm_model),
            image_docs=_score_text_query_image_docs(vllm_model),
            mixed_docs=_score_mixed_docs(vllm_model),
            image_query=_score_image_query_text_docs(vllm_model),
        )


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
    emb: torch.Tensor,
    model: str,
) -> None:
    """Verify per-token embedding shape and L2 normalization."""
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
    results: ColQwen3Results,
) -> None:
    """Verify MaxSim scoring matches manual computation."""
    from vllm.entrypoints.pooling.scoring.utils import compute_maxsim_score

    q_emb = results.query
    d_emb = results.document

    manual_score = compute_maxsim_score(q_emb, d_emb).item()

    vllm_scores = results.scores

    assert len(vllm_scores) == 1
    assert vllm_scores[0] == pytest.approx(manual_score, rel=0.01)


def _score_relevance(
    vllm_model: VllmRunner,
) -> list[float]:
    """Score relevant and irrelevant documents for the same query."""
    query = "What is machine learning?"
    documents = [
        "Machine learning is a subset of artificial intelligence.",
        "The weather forecast shows rain tomorrow.",
        "Deep learning uses neural networks for complex tasks.",
    ]

    return vllm_model.score(query, documents)


# ── Multimodal scoring tests ────────────────────────────────


def _score_text_query_image_docs(
    vllm_model: VllmRunner,
) -> list[ScoringRequestOutput]:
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

    return vllm_model.llm.score(query, image_docs)


def _score_mixed_docs(
    vllm_model: VllmRunner,
) -> list[ScoringRequestOutput]:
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

    return vllm_model.llm.score(query, documents)


def _score_image_query_text_docs(
    vllm_model: VllmRunner,
) -> list[ScoringRequestOutput]:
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

    return vllm_model.llm.score(image_query, documents)


@pytest.mark.parametrize("model", MODELS, scope="class")
class TestColQwen3:
    def test_colqwen3_token_embed(self, model, results) -> None:
        _run_token_embed_test(results.query, model)

    def test_colqwen3_matches_hf_runtime(self, model, results, hf_runner) -> None:
        with hf_runner(
            model, dtype=DTYPE, auto_cls=AutoModel, trust_remote_code=True
        ) as runner:
            expected = _hf_reference_embeddings(runner)

        embedding = results.query
        assert embedding.shape == expected.shape
        torch.testing.assert_close(embedding, expected, atol=ATOL, rtol=0)

    def test_colqwen3_late_interaction_scoring(self, results) -> None:
        _run_late_interaction_test(results)

    def test_colqwen3_relevance_ordering(self, results) -> None:
        scores = results.relevance
        assert len(scores) == 3
        assert scores[0] > scores[1], "ML doc should score higher than weather doc"
        assert scores[2] > scores[1], "DL doc should score higher than weather doc"

    def test_colqwen3_multimodal_text_query_image_docs(self, results) -> None:
        scores = results.image_docs
        assert len(scores) == 2
        for s in scores:
            assert isinstance(s.outputs.score, float)

    def test_colqwen3_multimodal_mixed_docs(self, results) -> None:
        scores = results.mixed_docs
        assert len(scores) == 2
        for s in scores:
            assert isinstance(s.outputs.score, float)
        # Text document about France should score higher than a random image
        assert scores[0].outputs.score > scores[1].outputs.score

    def test_colqwen3_multimodal_image_query_text_docs(self, results) -> None:
        scores = results.image_query
        assert len(scores) == 2
        for s in scores:
            assert isinstance(s.outputs.score, float)


# ── Nemotron Colembed (Qwen3VLNemotronEmbedModel) unit tests ──


def test_qwen3vl_nemotron_embed_skips_final_norm_weights_and_merges_residual() -> None:
    mapper = Qwen3VLNemotronEmbedModel.hf_to_vllm_mapper
    assert mapper.map_name("model.language_model.norm.weight") is None
    assert mapper.map_name("vlm.model.language_model.norm.weight") is None
    assert (
        mapper.map_name("model.language_model.layers.0.input_layernorm.weight")
        == "language_model.model.layers.0.input_layernorm.weight"
    )

    hidden = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    residual = torch.tensor([[10.0, 20.0], [30.0, 40.0]])
    out, out_residual = _SkipFinalNorm()(hidden, residual)
    torch.testing.assert_close(out, hidden + residual)
    torch.testing.assert_close(out_residual, residual)


@pytest.mark.cpu_test
@pytest.mark.usefixtures("dist_init")
def test_qwen3vl_nemotron_embed_builds_bidirectional_and_skips_norm(
    tmp_path: Path,
) -> None:
    """End-to-end check that the built model uses bidirectional attention."""
    vocab_size = 16
    hidden_size = 4
    Qwen3VLConfig(
        architectures=["Qwen3VLNemotronEmbedModel"],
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
    ).save_pretrained(tmp_path)
    # The processor requires an image processor config to resolve.
    Qwen2VLImageProcessor(
        patch_size=2,
        temporal_patch_size=1,
        merge_size=1,
        size={"shortest_edge": 4, "longest_edge": 64},
    ).save_pretrained(tmp_path)

    model_config = ModelConfig(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        dtype="float32",
        runner="pooling",
    )
    vllm_config = VllmConfig(
        model_config=model_config,
        device_config=DeviceConfig(device="cpu"),
        load_config=LoadConfig(),
    )
    with set_current_vllm_config(vllm_config):
        model = Qwen3VLNemotronEmbedModel(vllm_config=vllm_config)

    assert isinstance(model.language_model.model.norm, _SkipFinalNorm)
    assert model_config.hf_config.is_causal is False
    assert model_config.hf_text_config.is_causal is False
    assert (
        model.language_model.model.layers[0].self_attn.attn.attn_type
        == AttentionType.ENCODER_ONLY
    )
