# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from openai.types.shared import Reasoning
from transformers import GPT2Config

from tests.entrypoints.unit_tests.openai import test_render_parity as render_parity
from vllm.config import ModelConfig, VllmConfig
from vllm.config.reasoning import ReasoningConfig
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.entrypoints.serve.tokenize.protocol import TokenizeChatRequest
from vllm.exceptions import VLLMValidationError
from vllm.renderers.hf import HfRenderer
from vllm.renderers.params import RawChatParams
from vllm.renderers.types import ChatTemplateConfig


def _make_renderer(model_dir: Path) -> HfRenderer:
    GPT2Config(architectures=["GPT2LMHeadModel"]).save_pretrained(model_dir)
    model_config = ModelConfig(model=str(model_dir), skip_tokenizer_init=True)
    return HfRenderer(VllmConfig(model_config=model_config), tokenizer=None)


@pytest.fixture
def renderer(tmp_path: Path) -> Iterator[HfRenderer]:
    renderer = _make_renderer(tmp_path)
    try:
        yield renderer
    finally:
        renderer.shutdown()


def _call_resolve(
    renderer: HfRenderer,
    *,
    effort: str | None = None,
    kwargs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    params = RawChatParams(reasoning_effort=effort, chat_template_kwargs=kwargs)
    return renderer.resolve_chat_params(params).chat_template_kwargs


# === Request protocols =======================================================


def _make_request(
    endpoint: str,
    effort: Any,
    kwargs: dict[str, Any] | None = None,
) -> ChatCompletionRequest | ResponsesRequest | TokenizeChatRequest:
    if endpoint == "responses":
        return ResponsesRequest(
            model="test-model",
            input=[{"role": "user", "content": "Hello"}],
            reasoning=Reasoning(effort=effort) if effort is not None else None,
            chat_template_kwargs=kwargs,
        )
    request_cls = ChatCompletionRequest if endpoint == "chat" else TokenizeChatRequest
    return request_cls(
        model="test-model",
        messages=[{"role": "user", "content": "Hello"}],
        reasoning_effort=effort,
        chat_template_kwargs=kwargs,
    )


@pytest.mark.parametrize("endpoint", ["chat", "responses", "tokenize"])
class TestRequestProtocols:
    """Each request preserves its effort for the renderer to map and resolve."""

    @pytest.mark.parametrize(
        ("effort", "effort_map", "expected_effort", "expected_thinking"),
        [
            (None, {}, None, None),
            ("none", {}, "none", False),
            ("low", {}, "low", True),
            ("medium", {"medium": "low"}, "low", True),
            ("high", {"medium": "low"}, "high", True),
            ("minimal", {"minimal": "none"}, "none", False),
            ("none", {"none": "low"}, "low", True),
        ],
    )
    def test_request_effort_resolves_template_kwargs(
        self, renderer, endpoint, effort, effort_map, expected_effort, expected_thinking
    ):
        renderer.set_chat_template_config(
            ChatTemplateConfig(reasoning_effort_map=effort_map)
        )
        request = _make_request(endpoint, effort)
        params = request.build_chat_params()
        assert isinstance(params, RawChatParams)
        assert params.reasoning_effort == effort
        kwargs = renderer.resolve_chat_params(params).chat_template_kwargs
        if expected_effort is None:
            assert "reasoning_effort" not in kwargs
            assert "enable_thinking" not in kwargs
        else:
            assert kwargs["reasoning_effort"] == expected_effort
            assert kwargs["enable_thinking"] is expected_thinking

    def test_explicit_false_overrides_enabled_thinking(self, renderer, endpoint):
        request = _make_request(endpoint, "high", {"enable_thinking": False})
        params = renderer.resolve_chat_params(request.build_chat_params())
        assert params.chat_template_kwargs["enable_thinking"] is False


class TestChatRequestValidation:
    """Chat accepts model-specific levels and rejects unknown effort names."""

    def test_max_effort_is_preserved(self):
        request = _make_request("chat", "max")
        assert request.build_chat_params().reasoning_effort == "max"

    def test_unknown_effort_raises_value_error(self):
        with pytest.raises(ValueError, match="Input should be"):
            _make_request("chat", "extra_high")


# === Default behavior =========================================================


class TestDefaults:
    """An omitted request effort inherits defaults without deriving thinking."""

    def test_no_effort_or_defaults_leaves_template_kwargs_empty(self, renderer):
        assert _call_resolve(renderer) == {}

    def test_no_effort_inherits_unmapped_server_defaults(self, renderer):
        defaults = {"reasoning_effort": "low", "enable_thinking": False}
        renderer.set_chat_template_config(
            ChatTemplateConfig(
                default_chat_template_kwargs=defaults,
                reasoning_effort_map={"low": "high"},
            )
        )
        assert _call_resolve(renderer) == defaults

    @pytest.mark.parametrize(("effort", "thinking"), [("none", False), ("low", True)])
    def test_unmapped_request_effort_derives_thinking(self, renderer, effort, thinking):
        assert _call_resolve(renderer, effort=effort) == {
            "reasoning_effort": effort,
            "enable_thinking": thinking,
        }


# === Mapping and precedence ===================================================


class TestMappingPrecedence:
    """Mapped request effort wins over template kwargs and server defaults."""

    def test_mapped_effort_controls_effort_and_thinking(self, renderer):
        renderer.set_chat_template_config(
            ChatTemplateConfig(
                reasoning_effort_map={"low": "none"},
                default_chat_template_kwargs={
                    "reasoning_effort": "high",
                    "enable_thinking": True,
                },
            )
        )
        assert _call_resolve(
            renderer, effort="low", kwargs={"reasoning_effort": "medium"}
        ) == {"reasoning_effort": "none", "enable_thinking": False}

    def test_template_only_effort_bypasses_mapping(self, renderer):
        renderer.set_chat_template_config(
            ChatTemplateConfig(reasoning_effort_map={"low": "none"})
        )
        assert _call_resolve(renderer, kwargs={"reasoning_effort": "low"}) == {
            "reasoning_effort": "low"
        }

    def test_effort_mapped_to_auto_preserves_template_effort(self, renderer):
        renderer.set_chat_template_config(
            ChatTemplateConfig(reasoning_effort_map={"high": "auto"})
        )
        assert _call_resolve(
            renderer, effort="high", kwargs={"reasoning_effort": "medium"}
        ) == {"reasoning_effort": "medium", "enable_thinking": True}


class TestThinkingOverrides:
    """Only a set thinking value suppresses inference from the request effort."""

    @pytest.mark.parametrize(
        ("value", "expected"), [(None, False), ("auto", False), (True, True)]
    )
    def test_supplied_thinking_follows_merge_rules(self, renderer, value, expected):
        renderer.set_chat_template_config(
            ChatTemplateConfig(default_chat_template_kwargs={"enable_thinking": True})
        )
        resolved = _call_resolve(
            renderer, effort="none", kwargs={"enable_thinking": value}
        )
        assert resolved["enable_thinking"] is expected


# === Rendering and response parsing =========================================


model_config = render_parity.model_config
online_renderer = render_parity.online_renderer
serving_responses = render_parity.serving_responses


@pytest.mark.asyncio
class TestReasoningRenderParity:
    """Render and parser entry points apply the same configured effort rules."""

    @pytest.mark.parametrize(
        "effort",
        ["none", "minimal", "low", "medium", "high", "xhigh"],
    )
    async def test_same_reasoning_effort_renders_identically(
        self, online_renderer, serving_responses, effort: str, monkeypatch
    ):
        await render_parity._assert_parity(
            online_renderer,
            serving_responses,
            monkeypatch,
            chat_kwargs={
                "messages": render_parity._USER,
                "reasoning_effort": effort,
                "tool_choice": "none",
            },
            responses_kwargs={
                "input": render_parity._USER,
                "reasoning": Reasoning(effort=effort),
                "tool_choice": "none",
            },
        )

    async def test_none_effort_is_rejected_by_harmony(self, online_renderer):
        """Harmony rejects reasoning_effort="none" as invalid user input."""
        request = ChatCompletionRequest(
            model=render_parity._MODEL,
            messages=render_parity._USER,
            reasoning_effort="none",
        )
        with pytest.raises(
            VLLMValidationError, match="Harmony does not support"
        ) as exc_info:
            online_renderer._make_request_with_harmony(request)
        assert exc_info.value.parameter == "reasoning_effort"

    async def test_effort_map_rewrites_harmony_effort(self, online_renderer):
        """Harmony renders the mapped effort instead of rejecting "none"."""
        online_renderer.chat_template_config.reasoning_effort_map = {"none": "low"}

        def render(effort: str):
            request = ChatCompletionRequest(
                model=render_parity._MODEL,
                messages=render_parity._USER,
                reasoning_effort=effort,
            )
            _, (engine_input,) = online_renderer._make_request_with_harmony(request)
            return engine_input["prompt_token_ids"]

        assert render("none") == render("low") != render("high")

    async def test_responses_render_and_parser_share_effort_map(
        self, online_renderer, serving_responses, monkeypatch
    ):
        online_renderer.chat_template_config.reasoning_effort_map = {"low": "none"}
        request = ResponsesRequest(
            model=render_parity._MODEL,
            input=render_parity._USER,
            reasoning=Reasoning(effort="low"),
        )
        rendered = await render_parity._capture_responses(
            serving_responses, request, monkeypatch
        )
        params = online_renderer.effective_chat_params(request)
        parser_kwargs = online_renderer.parser_kwargs(params)
        for kwargs in (rendered.chat_params.chat_template_kwargs, parser_kwargs):
            assert kwargs["reasoning_effort"] == "none"
            assert kwargs["enable_thinking"] is False

    async def test_explicit_enable_thinking_not_overridden(
        self, online_renderer, serving_responses, monkeypatch
    ):
        await render_parity._assert_parity(
            online_renderer,
            serving_responses,
            monkeypatch,
            chat_kwargs={
                "messages": render_parity._USER,
                "reasoning_effort": "high",
                "chat_template_kwargs": {"enable_thinking": False},
                "tool_choice": "none",
            },
            responses_kwargs={
                "input": render_parity._USER,
                "reasoning": Reasoning(effort="high"),
                "chat_template_kwargs": {"enable_thinking": False},
                "tool_choice": "none",
            },
        )


@pytest.fixture(scope="module")
def qwen35_renderer():
    model = ModelConfig(model="Qwen/Qwen3.5-0.8B", max_model_len=2048)
    config = VllmConfig(
        model_config=model,
        reasoning_config=ReasoningConfig(
            reasoning_parser="qwen3", prefer_reasoning_effort=True
        ),
    )
    renderer = HfRenderer(config, tokenizer=None)
    renderer.set_chat_template_config(
        ChatTemplateConfig(reasoning_effort_map={"minimal": "none"})
    )
    try:
        yield renderer
    finally:
        renderer.shutdown()


@pytest.mark.parametrize("endpoint", ["chat", "responses"])
@pytest.mark.parametrize(
    "effort,budget,explicit,expected",
    [
        ("high", None, False, True),
        ("minimal", None, True, False),
        ("none", None, True, False),
        ("none", 128, True, False),
        (None, 128, False, True),
        (None, None, False, False),
    ],
)
def test_qwen35_prefer_effort(
    qwen35_renderer, endpoint, effort, budget, explicit, expected
):
    request = _make_request(endpoint, effort, {"enable_thinking": explicit})
    request.thinking_token_budget = budget
    # Both OpenAI endpoints now normalize to RawChatParams before entering
    # the shared renderer resolver.
    resolve = qwen35_renderer.resolve_chat_params
    params = resolve(request.build_chat_params())
    assert params.chat_template_kwargs["enable_thinking"] is expected
    params_again = resolve(request.build_chat_params())
    assert params_again.chat_template_kwargs["enable_thinking"] is expected
    assert request.chat_template_kwargs == {"enable_thinking": explicit}
