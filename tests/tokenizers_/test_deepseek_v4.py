# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import TokenizersBackend

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.renderers import BaseRenderer
from vllm.renderers.chat_utils import parse_chat_messages
from vllm.renderers.registry import RENDERER_REGISTRY
from vllm.renderers.types import ChatTemplateConfig
from vllm.tokenizers.deepseek_v4 import get_deepseek_v4_tokenizer
from vllm.tokenizers.deepseek_v41 import get_deepseek_v41_tokenizer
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
    import copy

    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "Weather in Paris?"},
    ]
    snapshot = copy.deepcopy(messages)

    _tokenizer().apply_chat_template(messages, tools=_request_tools(), tokenize=False)

    assert messages == snapshot


@pytest.fixture(params=[get_deepseek_v4_tokenizer, get_deepseek_v41_tokenizer])
def policy_tokenizer(request):
    tokenizer = TokenizersBackend(
        tokenizer_object=Tokenizer(WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    )
    return request.param(tokenizer)


@pytest.mark.parametrize(
    ("tools", "kwargs"),
    [
        (None, {}),
        ([], {}),
        (_request_tools(), {}),
        (None, {"thinking": False}),
        (None, {"drop_thinking": False}),
        (None, {"reasoning_effort": "none"}),
    ],
    ids=["omitted", "empty", "tools", "chat", "keep-thinking", "no-reasoning"],
)
def test_leading_policy_developer_only_converts_when_dropped(
    policy_tokenizer, tools, kwargs
):
    """Repair dropped instructions without changing healthy native prompts."""
    messages = [
        {"role": "developer", "content": "DEVELOPER_POLICY: answer briefly."},
        {"role": "user", "content": "OK."},
    ]
    snapshot = copy.deepcopy(messages)
    prompt = policy_tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, **kwargs
    )
    assert "DEVELOPER_POLICY: answer briefly." in prompt
    drops_history = (
        not tools
        and kwargs.get("thinking", True)
        and kwargs.get("drop_thinking", True)
        and kwargs.get("reasoning_effort") != "none"
    )
    if drops_history:
        expected = policy_tokenizer.apply_chat_template(
            [{**messages[0], "role": "system"}, messages[1]],
            tools=tools,
            tokenize=False,
            **kwargs,
        )
        assert prompt == expected
    else:
        assert "<｜User｜>DEVELOPER_POLICY: answer briefly." in prompt
    assert messages == snapshot


@pytest.mark.parametrize(
    ("policy_tokenizer", "prefix", "separator"),
    [
        (get_deepseek_v4_tokenizer, "<｜begin▁of▁sentence｜>", "\n\n"),
        (
            get_deepseek_v41_tokenizer,
            "<｜begin▁of▁sentence｜><｜System｜>Reasoning Effort: 50 "
            "(range 1-100, the higher the value, the more thorough the reasoning)\n\n",
            "<｜System｜>",
        ),
    ],
    indirect=["policy_tokenizer"],
    ids=["v4", "v41"],
)
@pytest.mark.parametrize(
    ("roles_and_text", "expected_body"),
    [
        (
            [("developer", "P1"), ("developer", "P2"), ("user", "Q")],
            "P1{separator}P2<｜User｜>Q<｜Assistant｜><think>",
        ),
        (
            [("system", "SYS"), ("developer", "P1"), ("developer", "P2")],
            "SYS{separator}P1<｜User｜>P2<｜Assistant｜><think>",
        ),
        (
            [("developer", "P1"), ("system", "SYS"), ("user", "Q")],
            "P1{separator}SYS<｜User｜>Q<｜Assistant｜><think>",
        ),
        (
            [
                ("system", "SYS"),
                ("developer", "P1"),
                ("developer", "P2"),
                ("user", "Q"),
            ],
            "SYS{separator}P1{separator}P2<｜User｜>Q<｜Assistant｜><think>",
        ),
    ],
    ids=["adjacent-developers", "native-tail", "following-system", "system-prefix"],
)
def test_leading_policy_prefix_is_preserved(
    policy_tokenizer, prefix, separator, roles_and_text, expected_body
):
    messages = [{"role": role, "content": text} for role, text in roles_and_text]
    snapshot = copy.deepcopy(messages)
    prompt = policy_tokenizer.apply_chat_template(
        messages, tokenize=False, reasoning_effort="low"
    )
    assert prompt == prefix + expected_body.format(separator=separator)
    assert messages == snapshot


def test_leading_current_developer_turn_keeps_native_format(policy_tokenizer):
    prompt = policy_tokenizer.apply_chat_template(
        [
            {"role": "developer", "content": "Question."},
            {
                "role": "assistant",
                "content": "Answer.",
                "reasoning": "CURRENT_REASONING",
            },
        ],
        tokenize=False,
    )
    assert (
        "<｜User｜>Question.<｜Assistant｜><think>CURRENT_REASONING</think>Answer."
        in prompt
    )


@pytest.mark.parametrize("thinking", [False, True])
@pytest.mark.parametrize(
    "history",
    [
        [],
        [{"role": "user", "content": "Question."}],
        [
            {"role": "user", "content": "Question."},
            {"role": "assistant", "content": "Answer.", "reasoning": "OLD_REASONING"},
        ],
    ],
    ids=["developer-only", "after-user", "after-assistant"],
)
def test_nonleading_or_final_developer_keeps_native_turn(
    policy_tokenizer, history, thinking
):
    messages = [*history, {"role": "developer", "content": "Latest instruction."}]
    snapshot = copy.deepcopy(messages)
    prompt = policy_tokenizer.apply_chat_template(
        messages, tokenize=False, thinking=thinking, reasoning_effort="low"
    )
    thinking_token = "<think>" if thinking else "</think>"
    assert prompt.endswith(
        f"<｜User｜>Latest instruction.<｜Assistant｜>{thinking_token}"
    )
    assert "OLD_REASONING" not in prompt
    if thinking and history and history[-1].get("reasoning"):
        untrimmed = policy_tokenizer.apply_chat_template(
            messages, tokenize=False, thinking=True, drop_thinking=False
        )
        assert "OLD_REASONING" in untrimmed
    assert messages == snapshot


@pytest.mark.parametrize("content", ["", [{"type": "text", "text": ""}]])
def test_leading_empty_developer_keeps_validation(policy_tokenizer, content):
    with pytest.raises((ValueError, AssertionError), match="Invalid message"):
        policy_tokenizer.apply_chat_template(
            [
                {"role": "developer", "content": content},
                {"role": "user", "content": "Q"},
            ],
            tokenize=False,
            thinking=False,
        )


@pytest.mark.parametrize("with_request_tools", [False, True])
def test_policy_and_native_developers_keep_separate_tools(
    policy_tokenizer, with_request_tools
):
    request_tools = _request_tools() if with_request_tools else None
    if request_tools:
        request_tools[0]["function"]["name"] = "request_tool"
    messages = [
        {"role": "developer", "content": "Tool context.", "tools": _request_tools()},
        {"role": "developer", "content": "Policy instructions."},
        {"role": "user", "content": "Weather?"},
    ]
    snapshot = copy.deepcopy(messages)
    prompt = policy_tokenizer.apply_chat_template(
        messages, tools=request_tools, tokenize=False
    )
    assert "<｜User｜>Policy instructions.<｜User｜>Weather?" in prompt
    assert "<｜User｜>Tool context.\n\n## Tools" in prompt
    assert '"name": "get_weather"' in prompt
    if request_tools:
        assert '"name": "request_tool"' in prompt
    assert messages == snapshot
