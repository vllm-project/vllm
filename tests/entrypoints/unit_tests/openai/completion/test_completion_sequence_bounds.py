# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests bounding multi-prompt completion sequence fan-out."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from vllm import envs
from vllm.entrypoints.openai.chat_completion.batch_serving import (
    OpenAIServingChatBatch,
)
from vllm.entrypoints.openai.chat_completion.protocol import (
    BatchChatCompletionRequest,
)
from vllm.entrypoints.openai.completion.protocol import CompletionRequest
from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
from vllm.exceptions import VLLMValidationError


def _set_limits(
    monkeypatch: pytest.MonkeyPatch,
    *,
    max_prompts: int,
    max_n: int,
) -> None:
    monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", str(max_prompts))
    monkeypatch.setenv("VLLM_MAX_N_SEQUENCES", str(max_n))
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()


class TestCompletionSequenceFanoutBounds:
    def test_multi_prompt_text_times_n_rejected(self, monkeypatch):
        _set_limits(monkeypatch, max_prompts=10, max_n=20)
        with pytest.raises(VLLMValidationError, match="Total requested sequences"):
            CompletionRequest(
                model="test-model",
                prompt=["p"] * 10,
                n=10,
                max_tokens=1,
            )

    def test_multi_prompt_token_ids_times_n_rejected(self, monkeypatch):
        _set_limits(monkeypatch, max_prompts=10, max_n=20)
        with pytest.raises(VLLMValidationError, match="Total requested sequences"):
            CompletionRequest(
                model="test-model",
                prompt=[[1, 2]] * 10,
                n=10,
                max_tokens=1,
            )

    def test_multi_prompt_embeds_times_n_rejected(self, monkeypatch):
        _set_limits(monkeypatch, max_prompts=10, max_n=20)
        with pytest.raises(VLLMValidationError, match="Total requested sequences"):
            CompletionRequest(
                model="test-model",
                prompt_embeds=[b"\x00"] * 10,
                n=10,
                max_tokens=1,
            )

    def test_multi_prompt_beam_search_times_n_rejected(self, monkeypatch):
        _set_limits(monkeypatch, max_prompts=10, max_n=20)
        with pytest.raises(VLLMValidationError, match="Total requested sequences"):
            CompletionRequest(
                model="test-model",
                prompt=["p"] * 5,
                n=5,
                use_beam_search=True,
                max_tokens=1,
            )

    def test_combined_prompt_and_prompt_embeds_count_rejected(self, monkeypatch):
        _set_limits(monkeypatch, max_prompts=5, max_n=20)
        with pytest.raises(VLLMValidationError, match="VLLM_MAX_COMPLETION_PROMPTS"):
            CompletionRequest(
                model="test-model",
                prompt=["p"] * 3,
                prompt_embeds=[b"\x00"] * 3,
                n=1,
                max_tokens=1,
            )

    def test_exact_total_sequence_boundary_allowed(self, monkeypatch):
        _set_limits(monkeypatch, max_prompts=10, max_n=20)
        req = CompletionRequest(
            model="test-model",
            prompt=["p"] * 5,
            n=4,
            max_tokens=1,
        )
        assert req.n == 4
        assert len(req.prompt) == 5

    def test_one_over_total_sequence_boundary_rejected(self, monkeypatch):
        _set_limits(monkeypatch, max_prompts=10, max_n=20)
        with pytest.raises(VLLMValidationError, match="Total requested sequences"):
            CompletionRequest(
                model="test-model",
                prompt=["p"] * 7,
                n=3,
                max_tokens=1,
            )

    def test_multi_prompt_with_n_one_allowed_when_max_n_smaller_than_max_prompts(
        self, monkeypatch
    ):
        _set_limits(monkeypatch, max_prompts=10, max_n=2)
        req = CompletionRequest(
            model="test-model",
            prompt=["p"] * 10,
            n=1,
            max_tokens=1,
        )
        assert len(req.prompt) == 10
        assert req.n == 1

    @pytest.mark.parametrize("prompt", ["hello", [1, 2, 3]])
    def test_single_prompt_up_to_max_n_allowed(self, monkeypatch, prompt):
        _set_limits(monkeypatch, max_prompts=2, max_n=10)
        req = CompletionRequest(
            model="test-model",
            prompt=prompt,
            n=10,
            max_tokens=1,
        )
        assert req.n == 10

    @pytest.mark.asyncio
    async def test_render_completion_request_preflight_uses_total_sequences(
        self, monkeypatch
    ):
        _set_limits(monkeypatch, max_prompts=10, max_n=20)
        serving = object.__new__(OpenAIServingCompletion)
        serving._check_model = AsyncMock(return_value=None)
        serving.engine_client = MagicMock(errored=False)
        serving.online_renderer = MagicMock()
        serving.online_renderer.render_completion = AsyncMock(return_value=[])

        req = CompletionRequest(
            model="test-model",
            prompt=["a", "b", "c", "d"],
            n=5,
            max_tokens=1,
        )
        await serving.render_completion_request(req)
        serving.engine_client.check_admission.assert_called_once_with(20)

    @pytest.mark.asyncio
    async def test_create_completion_defense_in_depth_rejects_oversized_rendered_batch(
        self, monkeypatch
    ):
        _set_limits(monkeypatch, max_prompts=4, max_n=8)
        serving = object.__new__(OpenAIServingCompletion)
        serving.model_config = MagicMock(max_model_len=128)
        # Simulate bypassing pydantic validator via construct()
        req = CompletionRequest.model_construct(
            model="test-model",
            prompt=["p"] * 4,
            n=3,
            max_tokens=1,
            stream=False,
            use_beam_search=False,
            request_id="req-1",
            truncate_prompt_tokens=None,
        )
        serving.render_completion_request = AsyncMock(
            return_value=[{"prompt_token_ids": [1]} for _ in range(4)]
        )
        serving.create_error_response = MagicMock(return_value="err-response")

        res = await serving._create_completion(req)
        assert res == "err-response"
        serving.create_error_response.assert_called_once()

    @pytest.mark.asyncio
    async def test_batch_chat_preflight_uses_message_batch_len(self, monkeypatch):
        _set_limits(monkeypatch, max_prompts=10, max_n=10)
        serving = object.__new__(OpenAIServingChatBatch)
        serving._check_model = AsyncMock(return_value=None)
        serving.engine_client = MagicMock(errored=False)
        serving.online_renderer = MagicMock(
            use_harmony=True,
            parser=None,
            chat_template=None,
            chat_template_content_format="auto",
        )
        serving.online_renderer._make_request_with_harmony = MagicMock(
            return_value=([], [{}])
        )
        serving.online_renderer.adjust_harmony_request = MagicMock()
        serving.models = MagicMock()
        serving.enable_auto_tools = False
        serving.tool_server = None

        req = BatchChatCompletionRequest(
            model="test-model",
            messages=[
                [{"role": "user", "content": "one"}],
                [{"role": "user", "content": "two"}],
                [{"role": "user", "content": "three"}],
            ],
        )
        await serving.render_batch_chat_request(req)
        serving.engine_client.check_admission.assert_called_once_with(3)
