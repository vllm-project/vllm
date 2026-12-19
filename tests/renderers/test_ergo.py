# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo native chat encoding."""

import pytest

from tests.tokenizers_.test_ergo import ctrl, make_ergo_tokenizer
from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionToolsParam
from vllm.renderers.ergo import DEFAULT_SYSTEM_PROMPT, encode_ergo_messages
from vllm.tokenizers.ergo import ErgoTokenizer

pytestmark = pytest.mark.skip_global_cleanup


@pytest.fixture(scope="module")
def tokenizer(tmp_path_factory) -> ErgoTokenizer:
    return make_ergo_tokenizer(tmp_path_factory.mktemp("ergo"))


def test_reference_conversation_token_sequence(tokenizer):
    """The reference encoder's example: default system prompt, reasoning and
    two calls in history, tool results in call order, an open reasoning block."""
    messages = [
        {"role": "user", "content": "the quick fox"},
        {
            "role": "assistant",
            "reasoning_content": "brown",
            "content": "now",
            "tool_calls": [
                {"id": "a", "function": {"name": "f", "arguments": '{"x": 1}'}},
                {"id": "b", "function": {"name": "g", "arguments": "{}"}},
            ],
        },
        {"role": "tool", "tool_call_id": "b", "content": "sunny"},
        {"role": "tool", "tool_call_id": "a", "content": "21C"},
    ]
    ids = encode_ergo_messages(messages, tokenizer)

    enc = tokenizer.encode
    c0, c1, c2, c3, c4, c100 = (ctrl(tokenizer, n) for n in (0, 1, 2, 3, 4, 100))
    expected = (
        [*enc("System"), c0, *enc(DEFAULT_SYSTEM_PROMPT), c100]
        + [*enc("\n"), *enc("User"), c0, *enc("the quick fox"), c100]
        + [*enc("\n"), *enc("Assistant"), c0, c1, *enc("brown"), c2, *enc("now")]
        + [c3, *enc('{"name":"f","arguments":{"x":1}}'), c4]
        + [c3, *enc('{"name":"g","arguments":{}}'), c4, c100]
        + [*enc("\n"), *enc("CodeExecutor"), c0, *enc("21C"), c100]
        + [*enc("\n"), *enc("CodeExecutor"), c0, *enc("sunny"), c100]
        + [*enc("\nAssistant"), c0, c1]
    )
    assert ids == expected


def test_thinking_off_closes_the_reasoning_block(tokenizer):
    ids = encode_ergo_messages(
        [{"role": "user", "content": "hi"}], tokenizer, thinking=False
    )
    assert tokenizer.decode(ids).endswith("\nAssistant<ctrl0><ctrl1><ctrl2>")


def test_tools_join_the_first_system_turn(tokenizer):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string", "enum": ["a"]}},
                    "required": ["city"],
                },
            },
        }
    ]
    messages = [
        {"role": "system", "content": "be brief"},
        {"role": "system", "content": "second"},
        {"role": "user", "content": "hi"},
    ]
    text = tokenizer.decode(encode_ergo_messages(messages, tokenizer, tools=tools))
    expected_block = (
        '[{"type":"function","function":{"name":"get_weather","description":"",'
        '"parameters":{"type":"object","properties":{"city":{"type":"string",'
        '"enum":["a"]}},"required":["city"]}}}]'
    )
    assert text.startswith(
        "System<ctrl0>be brief\nThe tool definition is:\n\n```json\n"
        f"{expected_block}\n```<ctrl100>\nSystem<ctrl0>second<ctrl100>"
    )


def _tool_payload(tokenizer, tools) -> str:
    messages = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    text = tokenizer.decode(encode_ergo_messages(messages, tokenizer, tools=tools))
    return text.split("```json\n", 1)[1].split("\n```<ctrl100>", 1)[0]


def test_tool_definitions_keep_full_schema_in_client_order(tokenizer):
    """Nested schemas, `$ref`, client key order and Unicode reach the prompt
    as compact JSON; function-level fields such as `strict` do not."""
    schema = {
        "properties": {
            "todos": {"type": "array", "items": {"$ref": "#/$defs/todo"}},
            "status": {"anyOf": [{"enum": ["a"]}, {"const": "b"}]},
        },
        "type": "object",
        "$defs": {"todo": {"type": "string"}},
    }
    tool = ChatCompletionToolsParam.model_validate(
        {
            "type": "function",
            "function": {
                "name": "todowrite",
                "description": "café 列表",
                "parameters": schema,
                "strict": True,
            },
        }
    )
    assert _tool_payload(tokenizer, [tool.model_dump()]) == (
        '[{"type":"function","function":{"name":"todowrite",'
        '"description":"café 列表","parameters":{"properties":{'
        '"todos":{"type":"array","items":{"$ref":"#/$defs/todo"}},'
        '"status":{"anyOf":[{"enum":["a"]},{"const":"b"}]}},'
        '"type":"object","$defs":{"todo":{"type":"string"}}}}}]'
    )


@pytest.mark.parametrize(
    ("params", "expected"),
    [
        (None, '{"type":"object","properties":{}}'),
        ({"required": []}, '{"type":"object","properties":{},"required":[]}'),
        (
            {"required": [], "type": "object"},
            '{"required":[],"type":"object","properties":{}}',
        ),
    ],
)
def test_tool_definitions_add_missing_root_defaults(tokenizer, params, expected):
    tool = {"type": "function", "function": {"name": "f", "parameters": params}}
    assert _tool_payload(tokenizer, [tool]) == (
        '[{"type":"function","function":{"name":"f","description":"",'
        f'"parameters":{expected}}}}}]'
    )


@pytest.mark.parametrize("params", [[], "string"])
def test_tool_parameters_must_be_an_object(tokenizer, params):
    tool = {"type": "function", "function": {"name": "f", "parameters": params}}
    with pytest.raises(ValueError, match="parameters must be a JSON object"):
        encode_ergo_messages(
            [{"role": "user", "content": "hi"}], tokenizer, tools=[tool]
        )


def test_continue_final_message_leaves_the_turn_open(tokenizer):
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "the quick"},
    ]
    text = tokenizer.decode(
        encode_ergo_messages(messages, tokenizer, continue_final_message=True)
    )
    assert text.endswith("\nAssistant<ctrl0><ctrl1><ctrl2>the quick")


def test_text_parts_render_as_text(tokenizer):
    """Chat and Responses API text parts (as litellm agents send them) render
    like plain strings."""
    parts = [
        {"role": "user", "content": [{"type": "input_text", "text": "hi"}]},
        {
            "role": "assistant",
            "content": [
                {"type": "output_text", "text": "the quick"},
                {"type": "refusal", "refusal": " no"},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "brown "},
                {"type": "text", "text": "fox"},
            ],
        },
    ]
    plain = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "the quick no"},
        {"role": "user", "content": "brown fox"},
    ]
    assert encode_ergo_messages(parts, tokenizer) == encode_ergo_messages(
        plain, tokenizer
    )


def test_non_text_parts_are_rejected(tokenizer):
    image = {"type": "input_image", "image_url": "data:image/png;base64,AA=="}
    with pytest.raises(ValueError, match="only text content parts.*'input_image'"):
        encode_ergo_messages([{"role": "user", "content": [image]}], tokenizer)


def _encode_reply(tokenizer, assistant):
    messages = [
        {"role": "user", "content": "Q"},
        {"role": "assistant", **assistant},
        {"role": "user", "content": "Why?"},
    ]
    return encode_ergo_messages(messages, tokenizer)


@pytest.mark.parametrize(
    "reply",
    [
        {"refusal": "No."},
        {"content": None, "refusal": "No."},
        {"content": "", "refusal": "No."},
        {"content": [], "refusal": "No."},
    ],
)
def test_assistant_refusal_renders_when_content_is_empty(tokenizer, reply):
    """A top-level refusal stands in for absent/empty assistant content, as
    in chat-message normalization, instead of rendering an empty turn."""
    assert _encode_reply(tokenizer, reply) == _encode_reply(
        tokenizer, {"content": "No."}
    )


@pytest.mark.parametrize(
    "content",
    [
        "Yes.",
        [{"type": "text", "text": "Yes."}],
    ],
)
def test_assistant_content_takes_precedence_over_refusal(tokenizer, content):
    """Non-empty content wins over a top-level refusal, matching
    chat-message normalization."""
    assert _encode_reply(
        tokenizer, {"content": content, "refusal": "No."}
    ) == _encode_reply(tokenizer, {"content": content})
