# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests that VLLM_MAX_COMPLETION_PROMPTS is enforced on pooling/scoring routes.

The fan-out bound was originally only applied to /v1/completions
(CVE-2026-73559). These tests verify it is now also enforced on
/score, /rerank, /pooling, /classify, /v1/embeddings, and /v2/embed request
models.
"""

import pytest
from pydantic import TypeAdapter

from vllm import envs
from vllm.entrypoints.pooling.classify.protocol import (
    ClassificationCompletionRequest,
)
from vllm.entrypoints.pooling.embed import protocol as embed_protocol
from vllm.entrypoints.pooling.embed.protocol import (
    CohereEmbedRequest,
    EmbeddingBatchChatInputRequest,
    EmbeddingBatchChatRequest,
    EmbeddingChatRequest,
    EmbeddingCompletionRequest,
    EmbeddingRequest,
)
from vllm.entrypoints.pooling.pooling.protocol import (
    IOProcessorRequest,
    PoolingCompletionRequest,
)
from vllm.entrypoints.pooling.scoring.protocol import (
    RerankRequest,
    ScoreQueriesDocumentsRequest,
    ScoreQueriesItemsRequest,
    ScoreTextRequest,
)
from vllm.exceptions import VLLMValidationError


def _clear_envs_cache():
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()


class TestScoringPromptLimit:
    """Scoring and rerank request models reject oversized lists."""

    def test_score_documents_rejected(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        with pytest.raises(VLLMValidationError, match="documents list length"):
            ScoreQueriesDocumentsRequest(model="m", queries=["q"], documents=["d"] * 10)

    def test_score_documents_within_limit(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        req = ScoreQueriesDocumentsRequest(
            model="m", queries=["q"], documents=["d"] * 5
        )
        assert req.documents == ["d"] * 5

    def test_score_items_rejected(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        with pytest.raises(VLLMValidationError, match="items list length"):
            ScoreQueriesItemsRequest(model="m", queries=["q"], items=["d"] * 10)

    def test_score_text_2_rejected(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        with pytest.raises(VLLMValidationError, match="text_2 list length"):
            ScoreTextRequest(model="m", text_1="q", text_2=["d"] * 10)

    def test_rerank_documents_rejected(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        with pytest.raises(VLLMValidationError, match="documents list length"):
            RerankRequest(model="m", query="q", documents=["d"] * 10)

    def test_rerank_within_limit(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        req = RerankRequest(model="m", query="q", documents=["d"] * 5)
        assert len(req.documents) == 5

    def test_scalar_input_unaffected(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        req = RerankRequest(model="m", query="q", documents="single doc")
        assert req.documents == "single doc"


class TestPoolingPromptLimit:
    """PoolingCompletionRequest rejects oversized input lists."""

    def test_string_list_rejected(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        with pytest.raises(VLLMValidationError, match="input list length"):
            PoolingCompletionRequest(model="m", input=["x"] * 10)

    def test_token_id_lists_rejected(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        with pytest.raises(VLLMValidationError, match="input list length"):
            PoolingCompletionRequest(model="m", input=[[1]] * 10)

    def test_single_token_id_list_unaffected(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        req = PoolingCompletionRequest(model="m", input=[1, 2, 3, 4, 5, 6])
        assert req.input == [1, 2, 3, 4, 5, 6]

    def test_within_limit_accepted(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        req = PoolingCompletionRequest(model="m", input=["x"] * 5)
        assert len(req.input) == 5

    def test_scalar_string_unaffected(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        req = PoolingCompletionRequest(model="m", input="hello world")
        assert req.input == "hello world"


def test_prompt_limit_preserves_plugin_defined_payload(monkeypatch):
    monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
    _clear_envs_cache()
    payload = ["x"] * 10

    request = IOProcessorRequest[list[str]](model="m", data=payload)

    assert request.data == payload


class TestClassifyPromptLimit:
    """ClassificationCompletionRequest rejects oversized input lists."""

    def test_input_list_rejected(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        with pytest.raises(VLLMValidationError, match="input list length"):
            ClassificationCompletionRequest(model="m", input=["x"] * 10)

    def test_within_limit_accepted(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        req = ClassificationCompletionRequest(model="m", input=["x"] * 5)
        assert len(req.input) == 5


_CONVERSATION = [{"role": "user", "content": "hi"}]


class TestEmbedPromptLimit:
    """Batched chat embeddings and Cohere embed reject oversized lists."""

    def test_batch_chat_messages_limit(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        req = EmbeddingBatchChatRequest(model="m", messages=[_CONVERSATION] * 5)
        assert len(req.messages) == 5
        with pytest.raises(VLLMValidationError, match="messages list length 6"):
            EmbeddingBatchChatRequest(model="m", messages=[_CONVERSATION] * 6)

    def test_batch_chat_input_limit(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        req = EmbeddingBatchChatInputRequest.model_validate(
            {"model": "m", "input": [_CONVERSATION] * 5}
        )
        assert len(req.messages) == 5
        with pytest.raises(VLLMValidationError, match="input list length 6"):
            EmbeddingBatchChatInputRequest.model_validate(
                {"model": "m", "input": [_CONVERSATION] * 6}
            )

    @pytest.mark.parametrize("field", ["messages", "input"])
    def test_embedding_request_rejects_batch_chat(self, monkeypatch, field):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()
        adapter = TypeAdapter(EmbeddingRequest)

        req = adapter.validate_python({"model": "m", field: [_CONVERSATION] * 5})
        assert len(req.messages) == 5
        with pytest.raises(VLLMValidationError) as exc_info:
            adapter.validate_python({"model": "m", field: [_CONVERSATION] * 6})
        assert exc_info.value.parameter == field

    def test_single_chat_unaffected(self, monkeypatch):
        """The limit counts conversations, not turns in one conversation."""
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        req = TypeAdapter(EmbeddingRequest).validate_python(
            {"model": "m", "messages": _CONVERSATION * 6}
        )
        assert isinstance(req, EmbeddingChatRequest)
        assert len(req.messages) == 6

    @pytest.mark.parametrize(
        "validate",
        [
            TypeAdapter(EmbeddingRequest).validate_python,
            EmbeddingBatchChatInputRequest.model_validate,
        ],
    )
    def test_batch_chat_rejected_before_inspecting_conversations(
        self, monkeypatch, validate
    ):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "2")
        _clear_envs_cache()
        inspected = []
        is_chat_messages = embed_protocol._is_chat_messages
        monkeypatch.setattr(
            embed_protocol,
            "_is_chat_messages",
            lambda value: inspected.append(value) or is_chat_messages(value),
        )
        conversations = [[{"role": "user", "content": str(i)}] for i in range(3)]

        with pytest.raises(VLLMValidationError) as exc_info:
            validate({"model": "m", "input": conversations})
        assert exc_info.value.parameter == "input"
        assert not any(conv in inspected for conv in conversations)

    def test_token_id_lists_unaffected(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "2")
        _clear_envs_cache()
        adapter = TypeAdapter(EmbeddingRequest)

        req = adapter.validate_python({"model": "m", "input": [[1, 2], [3, 4]]})
        assert isinstance(req, EmbeddingCompletionRequest)
        with pytest.raises(VLLMValidationError, match="input list length 3"):
            adapter.validate_python({"model": "m", "input": [[1, 2], [3, 4], [5, 6]]})

    @pytest.mark.parametrize(
        ("field", "item"),
        [
            ("texts", "x"),
            ("images", "data:image/png;base64,AA=="),
            ("inputs", {"content": [{"type": "text", "text": "x"}]}),
        ],
    )
    def test_cohere_embed_limit(self, monkeypatch, field, item):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        req = CohereEmbedRequest(**{field: [item] * 5})
        assert len(getattr(req, field)) == 5
        with pytest.raises(VLLMValidationError, match=f"{field} list length 6"):
            CohereEmbedRequest(**{field: [item] * 6})
