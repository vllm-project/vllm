# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import math

import pytest
import torch
from transformers import BertConfig, BertTokenizerFast

from tests.config_utils import create_test_vllm_config
from vllm.config import DeviceConfig, VllmConfig
from vllm.entrypoints.openai.models.protocol import BaseModelPath
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.pooling.classify.protocol import (
    ClassificationCompletionRequest,
    ClassificationResponse,
)
from vllm.entrypoints.pooling.classify.serving import ServingClassification
from vllm.entrypoints.pooling.scoring.protocol import (
    RerankRequest,
    RerankResponse,
    ScoreQueriesDocumentsRequest,
    ScoreResponse,
)
from vllm.entrypoints.pooling.scoring.serving import ServingScores
from vllm.outputs import PoolingOutput, PoolingRequestOutput
from vllm.renderers.chat_utils import ChatTemplateConfig
from vllm.renderers.hf import HfRenderer
from vllm.tokenizers.hf import get_cached_tokenizer
from vllm.v1.engine.input_processor import InputProcessor

# The engine returns the score of each of these words in the prompt.
SCORES = {"low": 0.25, "nan": math.nan, "high": 0.75, "inf": math.inf, "mid": 0.5}


class _CrossEncoderEngine:
    def __init__(self, config: VllmConfig, renderer: HfRenderer):
        self.vllm_config = config
        self.model_config = config.model_config
        self.renderer = renderer
        self.input_processor = InputProcessor(config, renderer)
        tokenizer = renderer.get_tokenizer()
        self.scores = {
            tokenizer.convert_tokens_to_ids(word): score
            for word, score in SCORES.items()
        }

    def encode(self, *, request_id: str, prompt, **_):
        return self._result(request_id, prompt["prompt_token_ids"])

    async def _result(self, request_id: str, token_ids: list[int]):
        scores = [self.scores[i] for i in token_ids if i in self.scores]
        yield PoolingRequestOutput(
            request_id=request_id,
            outputs=PoolingOutput(torch.tensor(scores)),
            prompt_token_ids=token_ids,
            num_cached_tokens=0,
            finished=True,
        )


@pytest.fixture
def cross_encoder_serving(tmp_path):
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text(
        "\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "query", *SCORES])
    )
    config = create_test_vllm_config(
        BertConfig(architectures=["BertForSequenceClassification"], num_labels=1),
        model_config_kwargs=dict(runner="pooling", dtype="float32", max_model_len=32),
        device_config=DeviceConfig(device="cpu"),
    )
    tokenizer = get_cached_tokenizer(BertTokenizerFast(str(vocab_file)))
    renderer = HfRenderer(config, tokenizer)
    try:
        engine = _CrossEncoderEngine(config, renderer)
        models = OpenAIServingModels(engine, [BaseModelPath("model", "model")])
        kwargs = dict(request_logger=None, chat_template_config=ChatTemplateConfig())
        yield (
            ServingScores(engine, models, supported_tasks=("classify",), **kwargs),
            ServingClassification(engine, models, **kwargs),
        )
    finally:
        renderer.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("documents", "top_n", "expected"),
    [
        (
            ["low", "nan", "high", "inf", "mid"],
            0,
            [(2, 0.75), (4, 0.5), (0, 0.25), (1, None), (3, None)],
        ),
        (["low", "nan", "high", "mid"], 1, [(2, 0.75)]),
    ],
)
async def test_rerank_ranks_non_finite_scores_last_as_null(
    cross_encoder_serving, documents, top_n, expected
):
    serving_scores, _ = cross_encoder_serving
    request = RerankRequest(
        model="model", query="query", documents=documents, top_n=top_n
    )

    response = await serving_scores(request)

    assert response.status_code == 200
    results = RerankResponse.model_validate_json(response.body).results
    assert [(r.index, r.relevance_score) for r in results] == expected


@pytest.mark.asyncio
async def test_score_serializes_non_finite_scores_as_null(cross_encoder_serving):
    serving_scores, _ = cross_encoder_serving
    request = ScoreQueriesDocumentsRequest(
        model="model", queries="query", documents=["high", "nan", "inf"]
    )

    response = await serving_scores(request)

    assert response.status_code == 200
    data = ScoreResponse.model_validate_json(response.body).data
    assert [d.score for d in data] == [0.75, None, None]


@pytest.mark.asyncio
async def test_classify_ignores_non_finite_probs_in_label(cross_encoder_serving):
    _, serving_classification = cross_encoder_serving
    hf_config = serving_classification.model_config.hf_config
    hf_config.id2label = {0: "A", 1: "B", 2: "C"}
    request = ClassificationCompletionRequest(
        model="model", input=["low nan high", "high inf low", "nan inf nan"]
    )

    response = await serving_classification(request)

    assert response.status_code == 200
    data = ClassificationResponse.model_validate_json(response.body).data
    assert [(d.label, d.probs) for d in data] == [
        ("C", [0.25, None, 0.75]),
        ("A", [0.75, None, 0.25]),
        (None, [None, None, None]),
    ]
