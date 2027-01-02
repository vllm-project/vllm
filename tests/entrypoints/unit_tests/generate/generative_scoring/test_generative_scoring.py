# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the Generative Scoring API.

Tests cover:
1. Protocol models (request/response construction)
2. Probability computation (softmax normalization)
3. Input validation
4. Score formula: P(token[0]) / (P(token[0]) + P(token[1]))
5. Prompt building and item ordering
"""

import math
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from fastapi import Request

from vllm.config.multimodal import MultiModalConfig
from vllm.entrypoints.generate.generative_scoring.serving import (
    GenerativeScoringItemResult,
    GenerativeScoringRequest,
    GenerativeScoringResponse,
    ServingGenerativeScoring,
)
from vllm.entrypoints.openai.models.protocol import BaseModelPath
from vllm.entrypoints.openai.models.serving import OpenAIServingModels
from vllm.entrypoints.serve.engine.protocol import ErrorResponse
from vllm.exceptions import VLLMValidationError
from vllm.logprobs import Logprob
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.tokenizers import get_tokenizer
from vllm.v1.engine.async_llm import AsyncLLM

MODEL_NAME = "Qwen/Qwen3-0.6B"
BASE_MODEL_PATHS = [BaseModelPath(name=MODEL_NAME, model_path=MODEL_NAME)]


@dataclass(slots=True)
class MockHFConfig:
    model_type: str = "any"


@dataclass(slots=True)
class MockModelConfig:
    task = "generate"
    runner_type = "generate"
    tokenizer = MODEL_NAME
    trust_remote_code = False
    tokenizer_mode = "auto"
    max_model_len = 100
    tokenizer_revision = None
    multimodal_config = MultiModalConfig()
    hf_config = MockHFConfig()
    logits_processors: list[str] | None = None
    diff_sampling_param: dict | None = None
    allowed_local_media_path: str = ""
    allowed_media_domains: list[str] | None = None
    encoder_config = None
    generation_config: str = "auto"
    media_io_kwargs: dict[str, dict[str, Any]] = field(default_factory=dict)
    skip_tokenizer_init: bool = False
    is_encoder_decoder: bool = False
    is_multimodal_model: bool = False
    supports_multimodal_inputs: bool = False
    vocab_size = 151936

    def get_diff_sampling_param(self):
        return self.diff_sampling_param or {}

    def get_vocab_size(self):
        return self.vocab_size


def _create_mock_engine():
    """Create a mock AsyncLLM engine."""
    mock_engine = MagicMock(spec=AsyncLLM)
    mock_engine.get_tokenizer.return_value = get_tokenizer(MODEL_NAME)
    mock_engine.errored = False
    mock_engine.model_config = MockModelConfig()
    mock_engine.input_processor = MagicMock()

    mock_renderer = MagicMock()
    mock_renderer.tokenizer = get_tokenizer(MODEL_NAME)
    mock_engine.renderer = mock_renderer

    return mock_engine


def _create_serving(mock_engine) -> ServingGenerativeScoring:
    """Create an ServingGenerativeScoring instance with mocks."""
    models = OpenAIServingModels(
        engine_client=mock_engine,
        base_model_paths=BASE_MODEL_PATHS,
    )
    return ServingGenerativeScoring(mock_engine, models, request_logger=None)


def _create_mock_request_output(logprobs_dict: dict[int, float]) -> RequestOutput:
    """Create a mock RequestOutput with specified logprobs."""
    logprobs_with_objs = {
        tid: Logprob(logprob=lp, rank=i + 1)
        for i, (tid, lp) in enumerate(logprobs_dict.items())
    }
    completion_output = CompletionOutput(
        index=0,
        text="",
        token_ids=[100],
        cumulative_logprob=-1.0,
        logprobs=[logprobs_with_objs],
        finish_reason="length",
    )
    return RequestOutput(
        request_id="test-request",
        prompt="test prompt",
        prompt_token_ids=[1, 2, 3],
        prompt_logprobs=None,
        outputs=[completion_output],
        finished=True,
    )


class TestProtocolModels:
    """Tests for GenerativeScoringRequest and GenerativeScoringResponse."""

    def test_request_and_response_all_fields(self):
        """Test request construction with all field types and response structure."""
        # Test request with string inputs
        req_str = GenerativeScoringRequest(
            query="Is this the capital?",
            items=["Paris", "London"],
            label_token_ids=[9454, 2753],
        )
        assert req_str.query == "Is this the capital?"
        assert req_str.items == ["Paris", "London"]
        assert req_str.label_token_ids == [9454, 2753]
        assert req_str.apply_softmax is True  # default
        assert req_str.item_first is False  # default
        assert req_str.add_special_tokens is True  # default
        assert req_str.cache_salt is None

        # Test request with pre-tokenized inputs and custom options
        req_tok = GenerativeScoringRequest(
            query=[100, 200, 300],
            items=[[400, 500], [600, 700]],
            label_token_ids=[1234, 5678],
            apply_softmax=False,
            item_first=True,
            add_special_tokens=False,
        )
        assert req_tok.query == [100, 200, 300]
        assert req_tok.items == [[400, 500], [600, 700]]
        assert req_tok.apply_softmax is False
        assert req_tok.item_first is True
        assert req_tok.add_special_tokens is False

        # Test response structure
        response = GenerativeScoringResponse(
            model="test-model",
            data=[
                GenerativeScoringItemResult(index=0, score=0.7),
                GenerativeScoringItemResult(index=1, score=0.4),
            ],
            usage={"prompt_tokens": 10, "total_tokens": 12, "completion_tokens": 2},
        )
        assert response.object == "list"
        assert response.model == "test-model"
        assert len(response.data) == 2
        assert response.data[0].score == 0.7
        assert response.data[0].object == "score"
        assert response.data[1].score == 0.4
        assert response.usage.prompt_tokens == 10


class TestProbabilityComputation:
    """Tests for _compute_probabilities with both softmax modes."""

    @pytest.mark.parametrize(
        "label_logprobs,apply_softmax,should_sum_to_one",
        [
            ({100: -1.0, 200: -2.0}, True, True),
            ({100: -100.0, 200: -100.5}, True, True),  # numerical stability
            ({100: -1.0, 200: -2.0}, False, False),
        ],
        ids=["softmax_basic", "softmax_extreme_values", "true_probs"],
    )
    def test_compute_probabilities(
        self, label_logprobs, apply_softmax, should_sum_to_one
    ):
        """Test probability computation for softmax and true probability modes."""
        serving = ServingGenerativeScoring.__new__(ServingGenerativeScoring)
        probs = serving._compute_probabilities(
            label_logprobs, apply_softmax=apply_softmax
        )

        # Verify sum behavior
        total = sum(probs.values())
        if should_sum_to_one:
            assert abs(total - 1.0) < 1e-6
        else:
            assert total < 1.0

        # Verify math
        if apply_softmax:
            max_lp = max(label_logprobs.values())
            exp_vals = {k: math.exp(v - max_lp) for k, v in label_logprobs.items()}
            sum_exp = sum(exp_vals.values())
            for tid in label_logprobs:
                assert abs(probs[tid] - exp_vals[tid] / sum_exp) < 1e-9
        else:
            for tid, lp in label_logprobs.items():
                assert abs(probs[tid] - math.exp(lp)) < 1e-9

    def test_score_formula(self):
        """Test the score formula: P(token[0]) / (P(token[0]) + P(token[1]))."""
        serving = ServingGenerativeScoring.__new__(ServingGenerativeScoring)

        # With logprobs -0.5 and -2.0, softmax gives higher prob to first token
        logprobs = {9454: -0.5, 2753: -2.0}
        probs = serving._compute_probabilities(logprobs, apply_softmax=True)

        # Score = P(9454) / (P(9454) + P(2753)) = P(9454) since they sum to 1
        score = probs[9454]

        # Manual calculation
        exp_0 = math.exp(-0.5)
        exp_1 = math.exp(-2.0)
        expected_score = exp_0 / (exp_0 + exp_1)

        assert abs(score - expected_score) < 1e-9
        assert score > 0.5  # First token has higher logprob, so higher probability


class TestValidation:
    """Tests for input validation errors."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "request_kwargs,expected_error",
        [
            (
                {"query": "q", "items": ["i"], "label_token_ids": [999999, 999998]},
                "out of vocabulary",
            ),
            (
                {"query": "q", "items": [], "label_token_ids": [100, 200]},
                "at least one item",
            ),
        ],
        ids=["invalid_token_id", "empty_items"],
    )
    async def test_validation_errors(self, request_kwargs, expected_error):
        """Test that invalid inputs return appropriate errors."""
        mock_engine = _create_mock_engine()
        serving = _create_serving(mock_engine)
        request = GenerativeScoringRequest(model=MODEL_NAME, **request_kwargs)
        result = await serving.create_generative_scoring(request, None)

        assert isinstance(result, ErrorResponse)
        assert expected_error in result.error.message.lower()


class TestPromptBuilding:
    """Tests for prompt construction and item ordering."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "item_first,expected",
        [
            (False, [[100, 101, 200, 201], [100, 101, 300, 301]]),  # query + item
            (True, [[200, 201, 100, 101], [300, 301, 100, 101]]),  # item + query
        ],
        ids=["query_first", "item_first"],
    )
    async def test_item_ordering(self, item_first, expected):
        """Test that item_first flag controls prompt concatenation order."""
        mock_engine = _create_mock_engine()
        serving = _create_serving(mock_engine)

        request = GenerativeScoringRequest(
            query=[100, 101],
            items=[[200, 201], [300, 301]],
            label_token_ids=[500, 501],
            item_first=item_first,
        )
        engine_inputs, _ = await serving._build_prompts(
            request, MagicMock(), max_model_len=4096
        )

        for i, exp in enumerate(expected):
            assert engine_inputs[i]["prompt_token_ids"] == exp  # type: ignore[typeddict-item]


class TestGeneration:
    """Tests for the full generation flow with mocked engine."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("cache_salt", [None, "tenant-a"])
    @pytest.mark.parametrize(
        "query,items",
        [
            ("Is this city the capital of France? ", ["Paris", "London"]),
            ([100, 101], [[200, 201], [300, 301]]),
        ],
        ids=["text", "token_ids"],
    )
    async def test_successful_generation(self, cache_salt, query, items):
        """Test scoring succeeds and preserves cache_salt for every item."""
        mock_engine = _create_mock_engine()
        serving = _create_serving(mock_engine)

        mock_logprobs = {1234: -0.5, 5678: -2.0, 100: -3.0}
        mock_output = _create_mock_request_output(mock_logprobs)
        state = SimpleNamespace(sampling_params=None, prompts=[])

        async def mock_generate(*args, **kwargs):
            state.prompts.append(args[0])
            state.sampling_params = args[1]
            yield mock_output

        mock_engine.generate = mock_generate

        request = GenerativeScoringRequest(
            model=MODEL_NAME,
            query=query,
            items=items,
            label_token_ids=[1234, 5678],
            cache_salt=cache_salt,
        )
        result = await serving.create_generative_scoring(request, None)

        assert isinstance(result, GenerativeScoringResponse)
        assert state.sampling_params is not None
        assert state.sampling_params.watermarking is False
        assert len(state.prompts) == len(items)
        for prompt in state.prompts:
            if cache_salt is None:
                assert "cache_salt" not in prompt
            else:
                assert prompt["cache_salt"] == cache_salt
        assert len(result.data) == 2
        for item_result in result.data:
            assert 0.0 <= item_result.score <= 1.0

    @pytest.mark.asyncio
    @pytest.mark.parametrize("header,expected_rank", [(None, None), ("3", 3)])
    async def test_data_parallel_rank_reaches_every_item(self, header, expected_rank):
        """The X-data-parallel-rank header pins every item's read to that rank."""
        mock_engine = _create_mock_engine()
        serving = _create_serving(mock_engine)
        ranks = []

        async def mock_generate(*args, data_parallel_rank=None, **kwargs):
            ranks.append(data_parallel_rank)
            yield _create_mock_request_output({1234: -0.5, 5678: -2.0})

        mock_engine.generate = mock_generate
        request = GenerativeScoringRequest(
            model=MODEL_NAME,
            query=[100, 101],
            items=[[200], [300]],
            label_token_ids=[1234, 5678],
        )
        headers = [] if header is None else [(b"x-data-parallel-rank", header.encode())]
        result = await serving.create_generative_scoring(
            request, Request({"type": "http", "headers": headers})
        )

        assert isinstance(result, GenerativeScoringResponse)
        assert ranks == [expected_rank] * 2

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error,code",
        [
            (None, 500),
            (VLLMValidationError("Token id -1 is out of vocabulary"), 400),
        ],
        ids=["missing_read", "client_error"],
    )
    async def test_expected_errors_return_without_traceback(
        self, monkeypatch, error, code
    ):
        mock_engine = _create_mock_engine()
        serving = _create_serving(mock_engine)

        async def mock_generate(*args, **kwargs):
            if error is not None:
                raise error
            if False:
                yield None

        mock_engine.generate = mock_generate
        log_exception = MagicMock()
        monkeypatch.setattr(
            "vllm.entrypoints.generate.generative_scoring.serving.logger.exception",
            log_exception,
        )
        request = GenerativeScoringRequest(
            model=MODEL_NAME,
            query=[100],
            items=[[200]],
            label_token_ids=[1234, 5678],
        )
        result = await serving.create_generative_scoring(request, None)

        assert isinstance(result, ErrorResponse)
        assert result.error.code == code
        log_exception.assert_not_called()


class TestGenerativeScoringRequestLimits:
    @staticmethod
    def _assert_too_long(excinfo, field):
        errors = excinfo.value.errors()
        assert any(
            e["type"] == "too_long" and field in e["loc"] for e in errors
        ), errors

    def test_items_over_limit_rejected(self):
        from pydantic import ValidationError

        from vllm import envs

        with pytest.raises(ValidationError) as excinfo:
            GenerativeScoringRequest(
                query="q",
                items=["a"] * (envs.VLLM_MAX_COMPLETION_PROMPTS + 1),
                label_token_ids=[1],
            )
        self._assert_too_long(excinfo, "items")

    def test_tokenized_items_over_limit_rejected(self):
        from pydantic import ValidationError

        from vllm import envs

        with pytest.raises(ValidationError) as excinfo:
            GenerativeScoringRequest(
                query=[1],
                items=[[2]] * (envs.VLLM_MAX_COMPLETION_PROMPTS + 1),
                label_token_ids=[1],
            )
        self._assert_too_long(excinfo, "items")

    def test_label_token_ids_over_limit_rejected(self):
        from pydantic import ValidationError

        from vllm.sampling_params import MAX_LOGPROB_TOKEN_IDS

        with pytest.raises(ValidationError) as excinfo:
            GenerativeScoringRequest(
                query="q",
                items=["a"],
                label_token_ids=list(range(MAX_LOGPROB_TOKEN_IDS + 1)),
            )
        self._assert_too_long(excinfo, "label_token_ids")

    def test_items_at_limit_accepted(self):
        from vllm import envs

        request = GenerativeScoringRequest(
            query="q",
            items=["a"] * envs.VLLM_MAX_COMPLETION_PROMPTS,
            label_token_ids=[1],
        )
        assert len(request.items) == envs.VLLM_MAX_COMPLETION_PROMPTS

    def test_label_token_ids_at_limit_accepted(self):
        from vllm.sampling_params import MAX_LOGPROB_TOKEN_IDS

        request = GenerativeScoringRequest(
            query="q",
            items=["a"],
            label_token_ids=list(range(MAX_LOGPROB_TOKEN_IDS)),
        )
        assert len(request.label_token_ids) == MAX_LOGPROB_TOKEN_IDS

    def test_within_limits_accepted(self):
        # Single item so the test stays valid under any
        # VLLM_MAX_COMPLETION_PROMPTS >= 1.
        request = GenerativeScoringRequest(
            query="q",
            items=["a"],
            label_token_ids=[1, 2],
        )
        assert len(request.items) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
