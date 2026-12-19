# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.exceptions import VLLMValidationError
from vllm.renderers import BaseRenderer
from vllm.renderers.chat_utils import parse_chat_messages
from vllm.renderers.registry import RENDERER_REGISTRY
from vllm.renderers.types import ChatTemplateConfig
from vllm.tokenizers.deepseek_v4 import get_deepseek_v4_tokenizer
from vllm.tokenizers.deepseek_v4_encoding import encode_messages
from vllm.tokenizers.registry import TokenizerRegistry

FIXTURES_DIR = Path(__file__).parent / "fixtures" / "deepseek_v4"


class FakeHfTokenizer:
    vocab_size = 100

    def get_added_vocab(self) -> dict[str, int]:
        return {"</think>": 100}

    def encode(
        self,
        text: str,
        add_special_tokens: bool = False,
        **kwargs,
    ) -> list[int]:
        self.last_encode = (text, add_special_tokens, kwargs)
        return [len(text)]


def _tokenizer():
    return get_deepseek_v4_tokenizer(FakeHfTokenizer())


def _model_config():
    return SimpleNamespace(
        multimodal_config=None,
        allowed_local_media_path="",
        allowed_media_domains=None,
        enable_prompt_embeds=False,
    )


def _load_reference_case(case_id: int):
    data = json.loads((FIXTURES_DIR / f"test_input_{case_id}.json").read_text())
    if isinstance(data, dict):
        return data["messages"], data.get("tools")
    return data, None


def _render_reference_case(case_id: int, **kwargs):
    messages, tools = _load_reference_case(case_id)
    # Preserve content blocks for encoding without fetching fixture media.
    return _tokenizer().apply_chat_template(
        conversation=messages,
        messages=messages,
        tools=tools,
        tokenize=False,
        **kwargs,
    )


def test_deepseek_v4_tokenizer_registered():
    assert TokenizerRegistry.load_tokenizer_cls("deepseek_v4").__name__ == (
        "DeepseekV4Tokenizer"
    )
    assert RENDERER_REGISTRY.load_renderer_cls("deepseek_v4").__name__ == (
        "DeepseekV4Renderer"
    )


def test_deepseek_v4_defaults_to_thinking_with_high_effort():
    prompt = _tokenizer().apply_chat_template(
        [{"role": "user", "content": "Hello"}],
        tokenize=False,
    )

    assert prompt.startswith(
        "<｜begin▁of▁sentence｜>Reasoning Effort: Absolute maximum"
    )
    assert prompt.endswith("<｜Assistant｜><think>")


@pytest.mark.parametrize("kwargs", [{"thinking": True}, {"enable_thinking": True}])
def test_deepseek_v4_enables_thinking_with_compatible_kwargs(kwargs):
    prompt = _tokenizer().apply_chat_template(
        [{"role": "user", "content": "Hello"}],
        tokenize=False,
        **kwargs,
    )

    assert prompt.startswith(
        "<｜begin▁of▁sentence｜>Reasoning Effort: Absolute maximum"
    )
    assert prompt.endswith("<｜Assistant｜><think>")


@pytest.mark.parametrize("kwargs", [{"thinking": False}, {"enable_thinking": False}])
def test_deepseek_v4_explicitly_disables_thinking(kwargs):
    prompt = _tokenizer().apply_chat_template(
        [{"role": "user", "content": "Hello"}],
        tokenize=False,
        **kwargs,
    )

    assert prompt == ("<｜begin▁of▁sentence｜><｜User｜>Hello<｜Assistant｜></think>")


@pytest.mark.parametrize(
    ("enable_thinking", "thinking_token"),
    [(False, "</think>"), (True, "<think>")],
)
def test_deepseek_v4_appends_assistant_transition_after_trailing_system(
    enable_thinking, thinking_token
):
    prompt = _tokenizer().apply_chat_template(
        [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "What is 2+2?"},
            {"role": "system", "content": "Be concise."},
        ],
        tokenize=False,
        enable_thinking=enable_thinking,
        reasoning_effort="low",
    )

    assert prompt == (
        "<｜begin▁of▁sentence｜>You are helpful."
        f"<｜User｜>What is 2+2?Be concise.<｜Assistant｜>{thinking_token}"
    )


def test_deepseek_v4_does_not_transition_after_mid_conversation_system():
    prompt = _tokenizer().apply_chat_template(
        [
            {"role": "user", "content": "What is 3+3?"},
            {"role": "assistant", "content": "6"},
            {"role": "system", "content": "Answer in French."},
            {"role": "user", "content": "What is 5+5?"},
        ],
        tokenize=False,
        enable_thinking=False,
    )

    assert prompt == (
        "<｜begin▁of▁sentence｜><｜User｜>What is 3+3?"
        "<｜Assistant｜></think>6<｜end▁of▁sentence｜>"
        "Answer in French.<｜User｜>What is 5+5?"
        "<｜Assistant｜></think>"
    )


@pytest.mark.parametrize(
    ("enable_thinking", "expected"),
    [
        (
            False,
            (
                "<｜begin▁of▁sentence｜>rules<｜Assistant｜></think>answer"
                "<｜end▁of▁sentence｜>"
            ),
        ),
        (
            True,
            (
                "<｜begin▁of▁sentence｜>rules<｜Assistant｜><think>reason</think>answer"
                "<｜end▁of▁sentence｜>"
            ),
        ),
    ],
)
def test_deepseek_v4_transitions_from_system_to_assistant(enable_thinking, expected):
    prompt = _tokenizer().apply_chat_template(
        [
            {"role": "system", "content": "rules"},
            {
                "role": "assistant",
                "reasoning": "reason",
                "content": "answer",
            },
        ],
        tokenize=False,
        enable_thinking=enable_thinking,
        reasoning_effort="low",
        add_generation_prompt=False,
    )

    assert prompt == expected


def test_deepseek_v4_unknown_role_raises_value_error():
    # Invalid roles are client errors: they must surface as ValueError
    # (mapped to HTTP 400 by the OpenAI serving layer), not
    # NotImplementedError (mapped to HTTP 501).
    with pytest.raises(ValueError, match="Invalid role: SYSTEM"):
        _tokenizer().apply_chat_template(
            [{"role": "SYSTEM", "content": "Hello"}],
            tokenize=False,
        )


def test_deepseek_v4_uses_v4_tool_prompt_from_request_tools():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]

    prompt = _tokenizer().apply_chat_template(
        [{"role": "user", "content": "Weather?"}],
        tools=tools,
        tokenize=False,
    )

    assert "## Tools" in prompt
    assert "<｜DSML｜tool_calls>" in prompt
    assert "</｜DSML｜tool_calls>" in prompt
    assert "function_calls" not in prompt
    assert '"name": "get_weather"' in prompt
    assert prompt.startswith(
        "<｜begin▁of▁sentence｜>Reasoning Effort: Absolute maximum"
    )
    assert prompt.endswith("<｜User｜>Weather?<｜Assistant｜><think>")


def test_deepseek_v4_renders_parsed_history_tool_arguments():
    messages = [
        {"role": "user", "content": "List the repo"},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "str_replace_editor",
                        "arguments": '{"command": "view", "path": "/testbed"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "call_1",
            "content": "file list",
        },
    ]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "str_replace_editor",
                "description": "Edit files",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "path": {"type": "string"},
                    },
                    "required": ["command", "path"],
                },
            },
        }
    ]
    conversation, _, _ = parse_chat_messages(
        messages,
        _model_config(),
        content_format="string",
    )

    prompt = _tokenizer().apply_chat_template(
        conversation=conversation,
        messages=messages,
        tools=tools,
        tokenize=False,
    )

    assert '<｜DSML｜parameter name="command" string="true">view' in prompt
    assert '<｜DSML｜parameter name="path" string="true">/testbed' in prompt
    assert 'parameter name="arguments"' not in prompt


@pytest.mark.parametrize(
    ("reasoning_effort", "expected_prefix"),
    [
        ("low", "<｜begin▁of▁sentence｜><｜User｜>Hello"),
        ("high", "<｜begin▁of▁sentence｜>Reasoning Effort: Absolute maximum"),
        ("max", "<｜begin▁of▁sentence｜>Reasoning Effort: Beyond maximum"),
    ],
)
def test_deepseek_v4_renders_0731_reasoning_effort_prompts(
    reasoning_effort, expected_prefix
):
    prompt = _tokenizer().apply_chat_template(
        [{"role": "user", "content": "Hello"}],
        tokenize=False,
        enable_thinking=True,
        reasoning_effort=reasoning_effort,
    )

    assert prompt.endswith("<｜Assistant｜><think>")
    assert prompt.startswith(expected_prefix)


def test_deepseek_v4_none_reasoning_effort_disables_thinking():
    prompt = _tokenizer().apply_chat_template(
        [{"role": "user", "content": "Hello"}],
        tokenize=False,
        enable_thinking=True,
        reasoning_effort="none",
    )

    assert prompt == ("<｜begin▁of▁sentence｜><｜User｜>Hello<｜Assistant｜></think>")


@pytest.mark.parametrize(
    ("reasoning_effort", "expected_mode", "expected_effort"),
    [
        ("none", "chat", None),
        ("minimal", "thinking", "low"),
        ("low", "thinking", "low"),
        ("medium", "thinking", "low"),
        ("high", "thinking", "high"),
        ("xhigh", "thinking", "high"),
        ("max", "thinking", "max"),
        ("unexpected", "thinking", "high"),
    ],
)
def test_deepseek_v4_maps_compatible_thinking_reasoning_effort_values(
    monkeypatch: pytest.MonkeyPatch,
    reasoning_effort,
    expected_mode,
    expected_effort,
):
    captured_kwargs = []

    def fake_encode_messages(messages, **kwargs):
        captured_kwargs.append(kwargs)
        return "prompt"

    monkeypatch.setattr(
        "vllm.tokenizers.deepseek_v4.encode_messages",
        fake_encode_messages,
    )

    _tokenizer().apply_chat_template(
        [{"role": "user", "content": "Hello"}],
        tokenize=False,
        enable_thinking=True,
        reasoning_effort=reasoning_effort,
    )

    assert captured_kwargs[-1]["thinking_mode"] == expected_mode
    assert captured_kwargs[-1]["reasoning_effort"] == expected_effort


def test_deepseek_v4_renders_0731_max_reasoning_effort():
    prompt = _tokenizer().apply_chat_template(
        [{"role": "user", "content": "Hello"}],
        tokenize=False,
        enable_thinking=True,
        reasoning_effort="max",
    )

    assert prompt.startswith("<｜begin▁of▁sentence｜>Reasoning Effort: Beyond maximum")


def test_deepseek_v4_maps_xhigh_to_high_reasoning_effort():
    prompt = _tokenizer().apply_chat_template(
        [{"role": "user", "content": "Hello"}],
        tokenize=False,
        enable_thinking=True,
        reasoning_effort="xhigh",
    )

    assert prompt.startswith(
        "<｜begin▁of▁sentence｜>Reasoning Effort: Absolute maximum"
    )


@pytest.mark.parametrize(
    ("effort_map", "expected_prefix"),
    [
        (None, "<｜begin▁of▁sentence｜>Reasoning Effort: Absolute maximum"),
        ({"xhigh": "max"}, "<｜begin▁of▁sentence｜>Reasoning Effort: Beyond maximum"),
        ({"xhigh": "low"}, "<｜begin▁of▁sentence｜><｜User｜>Hello"),
    ],
)
def test_deepseek_v4_respects_reasoning_effort_map(effort_map, expected_prefix):
    messages = [{"role": "user", "content": "Hello"}]
    request = ChatCompletionRequest(messages=messages, reasoning_effort="xhigh")
    renderer = MagicMock(
        chat_template_config=ChatTemplateConfig(reasoning_effort_map=effort_map)
    )
    params = BaseRenderer.resolve_chat_params(renderer, request.build_chat_params())

    prompt = _tokenizer().apply_chat_template(
        messages, tokenize=False, **params.get_apply_chat_template_kwargs()
    )

    assert prompt.startswith(expected_prefix)


@pytest.mark.parametrize(
    ("case_id", "kwargs"),
    [
        (1, {"thinking": True, "reasoning_effort": "low"}),
        (2, {"thinking": True, "reasoning_effort": "low"}),
        (3, {"thinking": True, "reasoning_effort": "low"}),
        (4, {"thinking": False}),
        (5, {"thinking": False}),
    ],
)
def test_deepseek_v4_matches_reference_golden_fixtures(case_id, kwargs):
    messages, _ = _load_reference_case(case_id)
    expected = (FIXTURES_DIR / f"test_output_{case_id}.txt").read_text()

    # The reference encodes a conversation that ends with an assistant message as
    # closed history, which is add_generation_prompt=False here.
    final_assistant = messages[-1]["role"] == "assistant"
    prompt = _render_reference_case(
        case_id,
        add_generation_prompt=not final_assistant,
        **kwargs,
    )
    assert prompt == expected
    if final_assistant:
        # By default a new assistant turn follows the final assistant message.
        opener = "<｜Assistant｜>" + (
            "<think>" if kwargs.get("thinking", True) else "</think>"
        )
        assert _render_reference_case(case_id, **kwargs) == expected + opener


def test_deepseek_v4_rejects_empty_developer_content():
    with pytest.raises(ValueError):
        _tokenizer().apply_chat_template(
            [{"role": "developer", "content": ""}],
            tokenize=False,
            enable_thinking=True,
            reasoning_effort="low",
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"thinking_mode": "bogus"},
        {"thinking_mode": "thinking", "reasoning_effort": "turbo"},
    ],
)
def test_deepseek_v4_encode_messages_rejects_invalid_arguments(kwargs):
    from vllm.tokenizers.deepseek_v4_encoding import encode_messages

    with pytest.raises(ValueError):
        encode_messages([{"role": "user", "content": "Hello"}], **kwargs)


def test_deepseek_v4_image_blocks_become_placeholders():
    prompt = _tokenizer().apply_chat_template(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "first:"},
                    {"type": "image_url", "image_url": {"url": "file:///a.png"}},
                    {"type": "text", "text": "second:"},
                    {"type": "image", "source": {"data": "AAAA"}},
                ],
            }
        ],
        tokenize=False,
        thinking=False,
    )

    assert (
        "<｜User｜>first:\n\n<｜deepseek_image｜>\n\n"
        "second:\n\n<｜deepseek_image｜>" in prompt
    )


def test_deepseek_v4_image_sentinel_ids_match_tokenizer():
    """The borrowed sentinel ids must line up with the reserved
    `<|place_holder_mm_span_XXXX|>` tokens in the tokenizer."""
    from vllm.models.deepseek_v4.common.mm_preprocess import (
        IMAGE_SENTINEL_BASE_ID,
        IMAGE_SENTINEL_TOKEN_NAMES,
        image_sentinel_mask,
        validate_image_sentinel_ids,
    )

    class FakeTokenizer:
        def __init__(self, offset: int = 0) -> None:
            self.offset = offset

        def convert_tokens_to_ids(self, token: str) -> int:
            return (
                IMAGE_SENTINEL_BASE_ID
                + self.offset
                + (IMAGE_SENTINEL_TOKEN_NAMES.index(token))
            )

    validate_image_sentinel_ids(FakeTokenizer())  # no raise
    with pytest.raises(ValueError, match="sentinel"):
        validate_image_sentinel_ids(FakeTokenizer(offset=1))

    ids = torch.tensor(
        [
            1,
            IMAGE_SENTINEL_BASE_ID,
            IMAGE_SENTINEL_BASE_ID + 4,
            IMAGE_SENTINEL_BASE_ID + 5,
            129264,
        ]
    )
    assert image_sentinel_mask(ids).tolist() == [False, True, True, False, False]


def _request_tools():
    return [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]


def _encode_reference(messages):
    from vllm.tokenizers.deepseek_v4_encoding import encode_messages

    return encode_messages(messages, thinking_mode="thinking", reasoning_effort="low")


def test_deepseek_v4_attaches_request_tools_to_existing_system_message():
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Weather in Paris?"},
    ]

    prompt = _tokenizer().apply_chat_template(
        messages,
        tools=_request_tools(),
        tokenize=False,
        thinking=True,
        reasoning_effort="low",
    )

    expected = _encode_reference(
        [{**messages[0], "tools": _request_tools()}, messages[1]]
    )
    assert prompt == expected
    assert prompt.startswith("<｜begin▁of▁sentence｜>You are helpful.\n\n## Tools")
    assert prompt.count("## Tools") == 1


def test_deepseek_v4_synthetic_system_only_when_no_system_message():
    """Without a system message, request tools still get a synthetic leading
    system entry."""
    messages = [{"role": "user", "content": "Weather in Paris?"}]

    prompt = _tokenizer().apply_chat_template(
        messages,
        tools=_request_tools(),
        tokenize=False,
        thinking=True,
        reasoning_effort="low",
    )

    expected = _encode_reference(
        [{"role": "system", "tools": _request_tools()}, messages[0]]
    )
    assert prompt == expected
    assert prompt.startswith("<｜begin▁of▁sentence｜>\n\n## Tools")


def test_deepseek_v4_request_tools_override_system_message_tools():
    message_tools = [
        {
            "type": "function",
            "function": {
                "name": "message_level_tool",
                "description": "Should not be rendered",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    system_message = {
        "role": "system",
        "content": "You are helpful.",
        "tools": message_tools,
    }
    user_message = {"role": "user", "content": "Weather in Paris?"}

    prompt = _tokenizer().apply_chat_template(
        [system_message, user_message],
        tools=_request_tools(),
        tokenize=False,
        thinking=True,
        reasoning_effort="low",
    )

    expected = _encode_reference(
        [{**system_message, "tools": _request_tools()}, user_message]
    )
    assert prompt == expected
    assert '"name": "get_weather"' in prompt
    assert "message_level_tool" not in prompt


def test_deepseek_v4_attaches_request_tools_to_first_system_message_only():
    """Only the first system message, at any index, gets the request tools."""
    messages = [
        {"role": "user", "content": "Hi"},
        {"role": "system", "content": "First system."},
        {"role": "system", "content": "Second system."},
        {"role": "user", "content": "Weather in Paris?"},
    ]

    prompt = _tokenizer().apply_chat_template(
        messages,
        tools=_request_tools(),
        tokenize=False,
        thinking=True,
        reasoning_effort="low",
    )

    expected = _encode_reference(
        [
            messages[0],
            {**messages[1], "tools": _request_tools()},
            messages[2],
            messages[3],
        ]
    )
    assert prompt == expected
    assert "First system.\n\n## Tools" in prompt
    assert prompt.count("## Tools") == 1


def test_deepseek_v4_request_tools_do_not_mutate_caller_messages():
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Weather in Paris?"},
    ]
    snapshot = copy.deepcopy(messages)

    _tokenizer().apply_chat_template(messages, tools=_request_tools(), tokenize=False)

    assert messages == snapshot


@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize("final_role", ["user", "developer", "system", "assistant"])
def test_deepseek_v4_generation_prompt_only_controls_final_turn(thinking, final_role):
    messages = [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "second question"},
        {"role": final_role, "content": "final message"},
    ]
    original = copy.deepcopy(messages)
    closed = _tokenizer().apply_chat_template(
        messages,
        tokenize=False,
        thinking=thinking,
        reasoning_effort="low",
        add_generation_prompt=False,
    )
    opened = _tokenizer().apply_chat_template(
        messages,
        tokenize=False,
        thinking=thinking,
        reasoning_effort="low",
        add_generation_prompt=True,
    )
    cue = "<｜Assistant｜>" + ("<think>" if thinking else "</think>")

    assert opened == closed + cue
    assert "first answer<｜end▁of▁sentence｜>" in closed
    assert "<｜User｜>first question<｜Assistant｜>" in closed
    assert messages == original


def test_deepseek_v4_generation_prompt_false_after_merged_tool_result():
    messages = [
        {"role": "user", "content": "question"},
        {"role": "tool", "tool_call_id": "call-1", "content": "result"},
    ]
    prompt = _tokenizer().apply_chat_template(
        messages,
        tokenize=False,
        thinking=True,
        reasoning_effort="low",
        add_generation_prompt=False,
    )

    assert prompt == (
        "<｜begin▁of▁sentence｜><｜User｜>question\n\n<tool_result>result</tool_result>"
    )
    assert "<｜Assistant｜>" not in prompt


@pytest.mark.parametrize("thinking", [False, True])
def test_deepseek_v4_continue_final_message_preserves_historical_eos(thinking):
    messages = [
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "second question"},
        {"role": "assistant", "content": "The answer is "},
    ]
    original = copy.deepcopy(messages)
    closed = _tokenizer().apply_chat_template(
        messages,
        tokenize=False,
        thinking=thinking,
        reasoning_effort="low",
        add_generation_prompt=False,
    )
    continued = _tokenizer().apply_chat_template(
        messages,
        tokenize=False,
        thinking=thinking,
        reasoning_effort="low",
        add_generation_prompt=False,
        continue_final_message=True,
    )
    assert closed == continued + "<｜end▁of▁sentence｜>"
    assert continued.endswith("The answer is ")
    assert "first answer<｜end▁of▁sentence｜>" in continued
    assert messages == original


def test_deepseek_v4_continue_final_message_through_chat_request():
    request = ChatCompletionRequest(
        model="deepseek-ai/DeepSeek-V4-Flash",
        messages=[
            {"role": "user", "content": "Finish this sentence."},
            {"role": "assistant", "content": "The answer is "},
        ],
        continue_final_message=True,
    )
    kwargs = request.build_chat_params().get_apply_chat_template_kwargs()
    prompt = _tokenizer().apply_chat_template(
        request.messages, tokenize=False, **kwargs
    )
    assert prompt.endswith("The answer is ")
    assert not prompt.endswith("<｜end▁of▁sentence｜>")

    with pytest.raises(VLLMValidationError, match="continue_final_message"):
        ChatCompletionRequest(
            model="deepseek-ai/DeepSeek-V4-Flash",
            messages=[
                {"role": "user", "content": "Finish this sentence."},
                {"role": "assistant", "content": "The answer is "},
            ],
            continue_final_message=True,
            add_generation_prompt=True,
        )


def test_deepseek_v4_continue_final_reasoning_keeps_thinking_open():
    messages = [
        {"role": "user", "content": "Explain your answer."},
        {"role": "assistant", "content": None, "reasoning": "Let me consider "},
    ]
    prompt = _tokenizer().apply_chat_template(
        messages,
        tokenize=False,
        reasoning_effort="low",
        continue_final_message=True,
    )
    assert prompt == (
        "<｜begin▁of▁sentence｜><｜User｜>Explain your answer."
        "<｜Assistant｜><think>Let me consider "
    )


def test_deepseek_v4_continue_final_assistant_variants():
    # Reasoning + content closes thinking and omits EOS.
    prompt = _tokenizer().apply_chat_template(
        [
            {"role": "user", "content": "write"},
            {
                "role": "assistant",
                "reasoning": "plan",
                "content": "partial",
            },
        ],
        tokenize=False,
        reasoning_effort="low",
        continue_final_message=True,
    )
    assert prompt == (
        "<｜begin▁of▁sentence｜><｜User｜>write"
        "<｜Assistant｜><think>plan</think>partial"
    )

    # Reasoning + tool_calls without content closes thinking and omits EOS.
    tc = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "search", "arguments": "{}"},
    }
    prompt_tc = _tokenizer().apply_chat_template(
        [
            {"role": "user", "content": "find"},
            {
                "role": "assistant",
                "reasoning": "need search",
                "content": "",
                "tool_calls": [tc],
            },
        ],
        tokenize=False,
        reasoning_effort="low",
        continue_final_message=True,
    )
    assert "<think>need search</think>\n\n<｜DSML｜tool_calls>" in prompt_tc
    assert prompt_tc.endswith("</｜DSML｜tool_calls>")

    # Empty final assistant message in thinking mode closes thinking and omits EOS.
    prompt_empty = _tokenizer().apply_chat_template(
        [
            {"role": "user", "content": "write"},
            {"role": "assistant", "content": ""},
        ],
        tokenize=False,
        reasoning_effort="low",
        continue_final_message=True,
    )
    assert prompt_empty == (
        "<｜begin▁of▁sentence｜><｜User｜>write<｜Assistant｜><think></think>"
    )


@pytest.mark.parametrize("thinking_mode", ["chat", "thinking"])
@pytest.mark.parametrize(
    "final",
    [
        {"content": "The answer is "},
        {"content": "", "reasoning": "Let me consider "},
        {"content": "The answer is ", "reasoning": "Let me consider "},
        {
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "search", "arguments": "{}"},
                }
            ],
        },
    ],
)
def test_deepseek_v4_open_final_message_gets_no_generation_prompt(thinking_mode, final):
    # A final assistant message left open with wo_eos is never followed by a
    # new assistant turn, whatever add_generation_prompt says.
    messages = [
        {"role": "user", "content": "question"},
        {"role": "assistant", "wo_eos": True, **final},
    ]

    def encode(**kwargs):
        return encode_messages(
            copy.deepcopy(messages), thinking_mode=thinking_mode, **kwargs
        )

    closed = encode(add_generation_prompt=False)
    assert not closed.endswith("<｜end▁of▁sentence｜>")
    assert encode() == closed


@pytest.mark.parametrize(
    "messages",
    [
        [],
        [{"role": "user", "content": "hello"}],
        [
            {"role": "user", "content": "hello"},
            {"role": "tool", "tool_call_id": "call_1", "content": "res"},
        ],
        [{"role": "system", "content": "rules"}],
    ],
)
def test_deepseek_v4_continue_final_message_requires_assistant(messages):
    with pytest.raises(ValueError, match="final assistant"):
        _tokenizer().apply_chat_template(
            messages, tokenize=False, continue_final_message=True
        )
