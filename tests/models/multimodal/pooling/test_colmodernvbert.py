# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for ColModernVBERT multimodal late-interaction model.

ColModernVBERT combines SigLIP vision encoder + ModernBERT text encoder
with a pixel shuffle connector and ColBERT-style 128-dim per-token
embeddings for visual document retrieval.
"""

import pytest
import torch

from vllm.entrypoints.pooling.scoring.utils import compute_maxsim_score

from ...utils import check_embeddings_close

MODEL_NAME = "ModernVBERT/colmodernvbert-merged"
COLBERT_DIM = 128
DTYPE = "half"


@pytest.fixture(scope="module")
def colmodernvbert_model(vllm_runner):
    with vllm_runner(
        MODEL_NAME,
        runner="pooling",
        dtype=DTYPE,
        enforce_eager=True,
    ) as vllm_model:
        yield vllm_model


# -----------------------------------------------------------------------
# Text-only tests
# -----------------------------------------------------------------------


def test_colmodernvbert_text_token_embed(colmodernvbert_model):
    """Text query produces per-token embeddings with shape (seq_len, 128)."""
    outputs = colmodernvbert_model.token_embed(["What is machine learning?"])

    assert len(outputs) == 1
    emb = torch.tensor(outputs[0])
    assert emb.dim() == 2
    assert emb.shape[1] == COLBERT_DIM
    assert emb.shape[0] > 1


def test_colmodernvbert_text_relevance_ordering(colmodernvbert_model):
    """Relevant documents score higher than irrelevant ones."""
    query = "What is machine learning?"
    documents = [
        "Machine learning is a subset of artificial intelligence.",
        "The weather in Paris is mild in spring.",
    ]

    scores = colmodernvbert_model.score(query, documents)

    assert len(scores) == 2
    assert scores[0] > scores[1], "ML doc should score higher than weather doc"


def test_colmodernvbert_text_late_interaction(colmodernvbert_model):
    """MaxSim scoring via vLLM matches manual computation."""
    query = "What is the capital of France?"
    doc = "The capital of France is Paris."

    q_out = colmodernvbert_model.token_embed([query])
    d_out = colmodernvbert_model.token_embed([doc])

    q_emb = torch.tensor(q_out[0])
    d_emb = torch.tensor(d_out[0])
    manual_score = compute_maxsim_score(q_emb, d_emb).item()

    vllm_scores = colmodernvbert_model.score(query, doc)

    assert len(vllm_scores) == 1
    assert vllm_scores[0] == pytest.approx(manual_score, rel=0.01)


# -----------------------------------------------------------------------
# Image tests
# -----------------------------------------------------------------------


def test_colmodernvbert_image_token_embed(colmodernvbert_model, image_assets):
    """Image input produces per-token embeddings including vision tokens."""
    image = image_assets[0].pil_image
    inputs = colmodernvbert_model.get_inputs(
        [""],
        images=[image],
    )
    req_outputs = colmodernvbert_model.llm.encode(
        inputs,
        pooling_task="token_embed",
    )
    outputs = [req_output.outputs.data for req_output in req_outputs]

    assert len(outputs) == 1
    emb = torch.tensor(outputs[0])
    assert emb.dim() == 2
    assert emb.shape[1] == COLBERT_DIM
    # Should have at least the image tokens (64 after pixel shuffle)
    assert emb.shape[0] >= 64


def test_colmodernvbert_device_normalize(
    colmodernvbert_model, vllm_runner, image_assets
):
    """Device-side normalization, on by default, matches the HF processor's."""
    inputs = colmodernvbert_model.get_inputs(
        [""],
        images=[image_assets[0].pil_image],
    )

    def token_embed(vllm_model, mm_device_do_normalize):
        mm_config = vllm_model.llm.llm_engine.model_config.multimodal_config
        assert mm_config.mm_device_do_normalize == mm_device_do_normalize
        return vllm_model.token_embed(inputs)[0].tolist()

    device_outputs = token_embed(colmodernvbert_model, True)
    with vllm_runner(
        MODEL_NAME,
        runner="pooling",
        dtype=DTYPE,
        enforce_eager=True,
        gpu_memory_utilization=0.5,
        mm_device_do_normalize=False,
    ) as cpu_normalize_model:
        cpu_outputs = token_embed(cpu_normalize_model, False)

    check_embeddings_close(
        embeddings_0_lst=cpu_outputs,
        embeddings_1_lst=device_outputs,
        name_0="cpu_normalize",
        name_1="device_normalize",
    )


@pytest.mark.parametrize("flag", [False, True])
def test_colmodernvbert_scoped_normalize_kwargs(
    colmodernvbert_model, image_assets, flag
):
    """Normalization flags in `images_kwargs` must not make the HF processor
    normalize pixels that the vision tower normalizes again."""
    inputs = colmodernvbert_model.get_inputs(
        [""],
        images=[image_assets[0].pil_image],
    )
    images_kwargs = {"do_rescale": flag, "do_normalize": flag}
    scoped_inputs = [
        {**prompt, "mm_processor_kwargs": {"images_kwargs": images_kwargs}}
        for prompt in inputs
    ]

    check_embeddings_close(
        embeddings_0_lst=colmodernvbert_model.token_embed(inputs)[0].tolist(),
        embeddings_1_lst=colmodernvbert_model.token_embed(scoped_inputs)[0].tolist(),
        name_0="default",
        name_1="scoped_kwargs",
    )
