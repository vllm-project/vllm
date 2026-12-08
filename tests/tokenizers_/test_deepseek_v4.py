# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import copy
import functools
import json
import string
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import MagicMock

import pytest
import torch
from tokenizers import AddedToken, Tokenizer, models
from transformers import TokenizersBackend

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.renderers import BaseRenderer
from vllm.renderers.chat_utils import parse_chat_messages
from vllm.renderers.deepseek_v4 import DeepseekV4Renderer
from vllm.renderers.params import ChatParams
from vllm.renderers.registry import RENDERER_REGISTRY
from vllm.renderers.types import ChatTemplateConfig
from vllm.tokenizers import deepseek_v4 as deepseek_v4_mod
from vllm.tokenizers.deepseek_v4 import get_deepseek_v4_tokenizer
from vllm.tokenizers.deepseek_v4_encoding import IMAGE_PLACEHOLDER
from vllm.tokenizers.registry import TokenizerRegistry
from vllm.utils.async_utils import make_async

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
    prompt = _render_reference_case(case_id, **kwargs)

    expected = (FIXTURES_DIR / f"test_output_{case_id}.txt").read_text()
    assert prompt == expected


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


_V4_TINY_CHARS = sorted(
    set(string.ascii_letters + string.digits + " \n\"'`\\(){}[]:,.-_=*#!?/<>|｜▁")
)
_V4_REF = "<｜ref｜>"
_V4_ADDED_TOKENS = [
    IMAGE_PLACEHOLDER,
    "<think>",
    "</think>",
    "<｜User｜>",
    "<｜Assistant｜>",
    "<｜begin▁of▁sentence｜>",
    "<｜end▁of▁sentence｜>",
    "<｜latest_reminder｜>",
    "｜DSML｜",
    _V4_REF,
]


def _v4_tiny_tokenizer(
    with_added: bool = True,
    *,
    added_token_kwargs: dict[str, Any] | None = None,
) -> TokenizersBackend:
    merges = [("a", "<"), (">", "b"), (" ", "<"), ("\n", "<")]
    vocab = {"<unk>": 0, **{c: i + 1 for i, c in enumerate(_V4_TINY_CHARS)}}
    for left, right in merges:
        vocab[left + right] = len(vocab)
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, unk_token="<unk>"))
    if with_added:
        kw = {"special": False, "normalized": False, **(added_token_kwargs or {})}
        tok.add_tokens([AddedToken(t, **kw) for t in _V4_ADDED_TOKENS])
    return TokenizersBackend(tokenizer_object=tok)


_V4_ID = _v4_tiny_tokenizer().get_added_vocab()
_V4_TOK = get_deepseek_v4_tokenizer(_v4_tiny_tokenizer())
_V4_USER = {"role": "user", "content": "go"}


def _v4_tool_call(name: str, arguments: str = "{}") -> dict[str, Any]:
    return {
        "id": name,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _v4_tool_turn(call=None, result="ok", **assistant):
    call = call or _v4_tool_call("f")
    return [
        _V4_USER,
        {"role": "assistant", "content": None, "tool_calls": [call], **assistant},
        {"role": "tool", "tool_call_id": call["id"], "content": result},
    ]


_V4_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "f",
        "description": "d",
        "parameters": {"type": "object", "properties": {}},
    },
}

_V4_FIELDS = {
    "system": lambda v: ([{"role": "system", "content": v}, _V4_USER], None),
    "developer": lambda v: ([_V4_USER, {"role": "developer", "content": v}], None),
    "user": lambda v: ([{"role": "user", "content": v}], None),
    "user_part": lambda v: (
        [{"role": "user", "content": [{"type": "text", "text": v}]}],
        None,
    ),
    "latest_reminder": lambda v: (
        [{"role": "latest_reminder", "content": v}, _V4_USER],
        None,
    ),
    "content_blocks": lambda v: (
        [
            {
                "role": "user",
                "content": v,
                "content_blocks": [{"type": "text", "text": v}],
            }
        ],
        None,
    ),
    "tool_result": lambda v: (_v4_tool_turn(result=v), None),
    "tool_result_part": lambda v: (
        _v4_tool_turn(result=[{"type": "text", "text": v}]),
        None,
    ),
    "assistant": lambda v: (
        [
            _V4_USER,
            {"role": "assistant", "content": v},
            {"role": "user", "content": "x"},
        ],
        None,
    ),
    "reasoning": lambda v: (_v4_tool_turn(reasoning=v), None),
    "reasoning_content": lambda v: (_v4_tool_turn(reasoning_content=v), None),
    "tool_call_name": lambda v: (_v4_tool_turn(_v4_tool_call("f" + v)), None),
    "tool_call_args_val": lambda v: (
        _v4_tool_turn(_v4_tool_call("f", json.dumps({"x": v}))),
        None,
    ),
    "tool_call_args_key": lambda v: (
        _v4_tool_turn(_v4_tool_call("f", json.dumps({v: 1}))),
        None,
    ),
    "tool_call_args_double": lambda v: (
        _v4_tool_turn(_v4_tool_call("f", json.dumps(json.dumps({"x": v})))),
        None,
    ),
    "request_tools": lambda v: (
        [_V4_USER],
        [{**_V4_TOOL, "function": {**_V4_TOOL["function"], "description": v}}],
    ),
    "message_tools": lambda v: (
        [
            _V4_USER,
            {
                "role": "developer",
                "content": "dev",
                "tools": [
                    {
                        **_V4_TOOL,
                        "function": {**_V4_TOOL["function"], "description": v},
                    }
                ],
            },
        ],
        None,
    ),
    "response_format": lambda v: (
        [
            {"role": "system", "content": "s", "response_format": {"description": v}},
            _V4_USER,
        ],
        None,
    ),
}


@pytest.mark.parametrize("field", _V4_FIELDS)
@pytest.mark.parametrize("token", [IMAGE_PLACEHOLDER, "</think>", _V4_REF])
def test_deepseek_v4_reserved_tokens_in_text_are_plain_text(field, token):
    """Reserved tokens in client text are encoded as plain text; only grounding
    tokens in assistant content and reasoning remain special."""
    special = token == _V4_REF and field in (
        "assistant",
        "reasoning",
        "reasoning_content",
    )

    def render(value: str, tokenize: bool):
        messages, tools = _V4_FIELDS[field](value)
        kwargs = {"tools": tools} if tools else {}
        return _V4_TOK.apply_chat_template(
            messages, tokenize=tokenize, drop_thinking=False, **kwargs
        )

    text = f"a {token} b"
    extra = render(text, True).count(_V4_ID[token]) - render("x", True).count(
        _V4_ID[token]
    )
    assert extra == special
    rendered = render(text, False)
    assert text in rendered
    assert "\ue000" not in rendered
    assert "\ue001" not in rendered


def test_deepseek_v4_image_part_keeps_special_token_while_text_is_escaped():
    ids = _V4_TOK.apply_chat_template(
        [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "file:///a.png"}},
                    {"type": "text", "text": f"literal {IMAGE_PLACEHOLDER}"},
                ],
            }
        ],
        tokenize=True,
        thinking=False,
    )
    assert ids.count(_V4_ID[IMAGE_PLACEHOLDER]) == 1


def test_deepseek_v4_anti_injection_does_not_mutate_caller_inputs():
    messages = [
        {"role": "user", "content": "a <think> b"},
        {
            "role": "assistant",
            "reasoning": "r </think>",
            "tool_calls": [_v4_tool_call("c1", json.dumps({"x": "<｜User｜>"}))],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "</think>"},
    ]
    tools = [
        {
            "type": "function",
            "function": {
                "name": "f",
                "description": "<｜User｜>",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]
    expected = copy.deepcopy((messages, tools))
    _V4_TOK.apply_chat_template(messages, tools=tools, tokenize=True)
    assert (messages, tools) == expected


@pytest.mark.parametrize("is_async", [False, True], ids=["sync", "async"])
def test_deepseek_v4_renderer_forces_tokenize_for_rust_tokenizer(is_async):
    renderer = DeepseekV4Renderer.__new__(DeepseekV4Renderer)
    renderer.model_config = _model_config()
    renderer.tokenizer = _V4_TOK
    renderer._apply_chat_template_async = make_async(renderer._apply_chat_template)
    messages = [{"role": "user", "content": "a </think> b"}]
    params = ChatParams(chat_template_kwargs={"tokenize": False, "thinking": False})

    if is_async:
        _, prompt = asyncio.run(renderer.render_messages_async(messages, params))
    else:
        _, prompt = renderer.render_messages(messages, params)

    ids = cast(dict[str, Any], prompt)["prompt_token_ids"]
    expected = _V4_TOK.apply_chat_template(messages, tokenize=True, thinking=False)
    assert ids == expected
    # Only the template's closing </think>, not the injected one.
    assert ids.count(_V4_ID["</think>"]) == 1


class _SpyPlainTokenizer:
    def __init__(self, inner):
        self._inner = inner
        self.batch_calls: list[list[str]] = []
        self.single_calls: list[str] = []

    def encode(self, text: str, add_special_tokens: bool = False):
        self.single_calls.append(text)
        return self._inner.encode(text, add_special_tokens=add_special_tokens)

    def encode_batch_fast(self, texts: list[str], add_special_tokens: bool = False):
        self.batch_calls.append(list(texts))
        return self._inner.encode_batch_fast(
            texts, add_special_tokens=add_special_tokens
        )


def _install_plain_spy(monkeypatch: pytest.MonkeyPatch) -> list[_SpyPlainTokenizer]:
    from vllm.tokenizers import deepseek_v41 as deepseek_v41_mod

    orig_make = deepseek_v4_mod._make_plain_tokenizer_state
    spies: list[_SpyPlainTokenizer] = []

    def spy_make(tok, dialect):
        inner_fn = orig_make(tok, dialect)

        @functools.cache
        def wrapped():
            plain, can_split = inner_fn()
            spy = _SpyPlainTokenizer(plain)
            spies.append(spy)
            return spy, can_split

        return wrapped

    monkeypatch.setattr(deepseek_v4_mod, "_make_plain_tokenizer_state", spy_make)
    monkeypatch.setattr(deepseek_v41_mod, "_make_plain_tokenizer_state", spy_make)
    return spies


def _long_clean_messages() -> list[dict[str, str]]:
    chunk = "alpha beta gamma delta epsilon zeta eta theta " * 12
    return [
        {"role": "system", "content": "System prompt " + chunk},
        {"role": "user", "content": "User turn one " + chunk},
        {
            "role": "assistant",
            "reasoning": "Reason " + chunk,
            "content": "Ans " + chunk,
        },
        {"role": "user", "content": "User turn two " + chunk},
    ]


@pytest.mark.parametrize("side", ["right", "left"])
def test_deepseek_v4_parallel_clean_path_is_bit_exact_and_truncates(monkeypatch, side):
    spies = _install_plain_spy(monkeypatch)
    base = _v4_tiny_tokenizer()
    tok = get_deepseek_v4_tokenizer(base)
    tok.truncation_side = side

    messages = _long_clean_messages()
    prompt_str = tok.apply_chat_template(messages, tokenize=False, drop_thinking=False)
    assert len(prompt_str) >= 1024

    ids = tok.apply_chat_template(messages, tokenize=True, drop_thinking=False)
    expected = base.encode(prompt_str, add_special_tokens=False)
    assert ids == expected
    assert len(spies) == 1
    assert len(spies[0].batch_calls) == 1
    assert len(spies[0].batch_calls[0]) >= 2
    assert all(spies[0].batch_calls[0])

    cut = tok.apply_chat_template(
        messages,
        tokenize=True,
        drop_thinking=False,
        truncation=True,
        max_length=25,
    )
    assert cut == (expected[-25:] if side == "left" else expected[:25])


@pytest.mark.parametrize("flag", ["single_word", "lstrip", "rstrip"])
def test_deepseek_v4_clean_path_falls_back_when_added_token_has_flags(
    monkeypatch, flag
):
    spies = _install_plain_spy(monkeypatch)
    base = _v4_tiny_tokenizer(added_token_kwargs={flag: True})
    tok = get_deepseek_v4_tokenizer(base)
    messages = _long_clean_messages()
    prompt_str = tok.apply_chat_template(messages, tokenize=False, drop_thinking=False)
    ids = tok.apply_chat_template(messages, tokenize=True, drop_thinking=False)
    assert ids == base.encode(prompt_str, add_special_tokens=False)
    assert len(spies) == 1
    assert spies[0].batch_calls == []


def test_deepseek_v4_fake_hf_tokenizer_fallback_for_long_prompt():
    tok = _tokenizer()
    messages = _long_clean_messages()
    ids = tok.apply_chat_template(messages, tokenize=True, drop_thinking=False)
    prompt_str = tok.apply_chat_template(messages, tokenize=False, drop_thinking=False)
    assert len(prompt_str) >= 1024
    assert ids == [len(prompt_str)]
