# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
from transformers import Idefics3ImageProcessor

from vllm.entrypoints.pooling.scoring.utils import compute_maxsim_score
from vllm.model_executor.models.colultravbert import get_capped_longest_edge

from ...utils import check_embeddings_close

MODEL_NAME = "vllm/ColUltraVBERT"
DTYPE = "bfloat16"
PAGE_PROMPT = "User:<image>Describe the image.<end_of_utterance>\nAssistant:"
IMAGE_SEQ_LEN = 64
EMBEDDING_DIM = 768
LONGEST_EDGE = 3072
TILE_SIZE = 512
MAX_IMAGE_TILES = 27


def page_grid(width: int, height: int) -> tuple[int, int]:
    edge = get_capped_longest_edge(
        height, width, LONGEST_EDGE, TILE_SIZE, MAX_IMAGE_TILES
    )
    processor = Idefics3ImageProcessor(
        size={"longest_edge": LONGEST_EDGE},
        max_image_size={"longest_edge": TILE_SIZE},
    )
    _, rows, cols = processor.get_number_of_image_patches(
        height, width, {"size": {"longest_edge": edge}}
    )
    return rows, cols


# Grids from the checkpoint's own UltraVBertImageProcessor.
@pytest.mark.parametrize(
    ("width", "height", "grid"),
    [
        (384, 64, (1, 6)),
        (720, 720, (5, 5)),
        (1700, 2200, (5, 4)),
        (2200, 1700, (4, 5)),
        (2000, 2000, (5, 5)),
        (4000, 1000, (2, 6)),
        (1000, 4000, (6, 2)),
        (300, 200, (4, 6)),
        (3000, 2400, (4, 5)),
    ],
)
def test_colultravbert_tile_cap(width, height, grid):
    assert page_grid(width, height) == grid


@pytest.fixture(scope="module")
def colultravbert_model(vllm_runner):
    with vllm_runner(
        MODEL_NAME,
        runner="pooling",
        dtype=DTYPE,
        max_model_len=2048,
        enforce_eager=True,
    ) as vllm_model:
        yield vllm_model


def test_colultravbert_text_token_embed(colultravbert_model):
    outputs = colultravbert_model.token_embed(["What is machine learning?"])

    assert len(outputs) == 1
    emb = torch.tensor(outputs[0])
    assert emb.dim() == 2
    assert emb.shape[1] == EMBEDDING_DIM
    assert emb.shape[0] > 1


def test_colultravbert_text_relevance_ordering(colultravbert_model):
    query = "What is machine learning?"
    documents = [
        "Machine learning is a subset of artificial intelligence.",
        "The weather in Paris is mild in spring.",
    ]

    scores = colultravbert_model.score(query, documents)

    assert len(scores) == 2
    assert scores[0] > scores[1]


def test_colultravbert_text_late_interaction(colultravbert_model):
    query = "What is the capital of France?"
    doc = "The capital of France is Paris."

    q_out = colultravbert_model.token_embed([query])
    d_out = colultravbert_model.token_embed([doc])

    q_emb = torch.tensor(q_out[0])
    d_emb = torch.tensor(d_out[0])
    manual_score = compute_maxsim_score(q_emb, d_emb).item()

    vllm_scores = colultravbert_model.score(query, doc)

    assert len(vllm_scores) == 1
    assert vllm_scores[0] == pytest.approx(manual_score, rel=0.01)


def test_colultravbert_image_token_embed(colultravbert_model, image_assets):
    image = image_assets[0].pil_image
    inputs = colultravbert_model.get_inputs(
        [PAGE_PROMPT],
        images=[image],
    )
    req_outputs = colultravbert_model.llm.encode(
        inputs,
        pooling_task="token_embed",
    )
    outputs = [req_output.outputs.data for req_output in req_outputs]

    assert len(outputs) == 1
    emb = torch.tensor(outputs[0])
    assert emb.dim() == 2
    assert emb.shape[1] == EMBEDDING_DIM

    rows, cols = page_grid(*image.size)
    tokenizer = colultravbert_model.llm.get_tokenizer()
    prompt_ids = req_outputs[0].prompt_token_ids
    image_tokens = prompt_ids.count(tokenizer.convert_tokens_to_ids("<image>"))
    assert image_tokens == (rows * cols + 1) * IMAGE_SEQ_LEN
    assert emb.shape[0] == len(prompt_ids)


def test_colultravbert_device_normalize(colultravbert_model, vllm_runner, image_assets):
    """Device-side normalization, on by default, matches the HF processor's."""
    inputs = colultravbert_model.get_inputs(
        [PAGE_PROMPT],
        images=[image_assets[0].pil_image],
    )

    def token_embed(vllm_model, mm_device_do_normalize):
        mm_config = vllm_model.llm.llm_engine.model_config.multimodal_config
        assert mm_config.mm_device_do_normalize == mm_device_do_normalize
        return vllm_model.token_embed(inputs)[0].tolist()

    device_outputs = token_embed(colultravbert_model, True)
    with vllm_runner(
        MODEL_NAME,
        runner="pooling",
        dtype=DTYPE,
        max_model_len=2048,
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
