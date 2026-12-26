# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from unittest.mock import MagicMock, patch

import pytest
from transformers import AutoTokenizer

from tests.tool_parsers.utils import (
    run_tool_extraction,
    run_tool_extraction_streaming,
)
from vllm.entrypoints.generate.base.protocol import FunctionCall
from vllm.tokenizers import TokenizerLike
from vllm.tool_parsers import ToolParser, ToolParserManager

TOOL_CALL_START = "<|tool_call_start|>"
TOOL_CALL_END = "<|tool_call_end|>"

SIMPLE_FUNCTION_OUTPUT = "get_candidate_status(candidate_id='12345')"
SIMPLE_FUNCTION_CALL = FunctionCall(
    name="get_candidate_status",
    arguments='{"candidate_id": "12345"}',
)
MORE_TYPES_FUNCTION_OUTPUT = (
    "register_user(name='John Doe', "
    "age=37, "
    "address={'city': 'San Francisco', 'state': 'CA'}, "
    "role=None, "
    "passed_test=True, "
    "aliases=['John', 'Johnny'])"
)
MORE_TYPES_FUNCTION_CALL = FunctionCall(
    name="register_user",
    arguments='{"name": "John Doe", '
    '"age": 37, '
    '"address": {"city": "San Francisco", "state": "CA"}, '
    '"role": null, '
    '"passed_test": true, '
    '"aliases": ["John", "Johnny"]}',
)
PARAMETERLESS_FUNCTION_OUTPUT = "get_weather()"
PARAMETERLESS_FUNCTION_CALL = FunctionCall(
    name="get_weather",
    arguments="{}",
)
EMPTY_DICT_FUNCTION_OUTPUT = "do_something_cool(additional_data={})"
EMPTY_DICT_FUNCTION_CALL = FunctionCall(
    name="do_something_cool",
    arguments='{"additional_data": {}}',
)
EMPTY_LIST_FUNCTION_OUTPUT = "do_something_cool(steps=[])"
EMPTY_LIST_FUNCTION_CALL = FunctionCall(
    name="do_something_cool",
    arguments='{"steps": []}',
)
SET_ARG_FUNCTION_OUTPUT = "label(tags={'urgent', 'bug'})"
SET_ARG_FUNCTION_CALL = FunctionCall(
    name="label",
    arguments='{"tags": ["urgent", "bug"]}',
)
LEADING_ZERO_FUNCTION_OUTPUT = "set_date(month=07, day=05)"
LEADING_ZERO_FUNCTION_CALL = FunctionCall(
    name="set_date",
    arguments='{"month": 7, "day": 5}',
)
NESTED_QUOTE_FUNCTION_OUTPUT = (
    "bash(command='sed -n '360,450p' /testbed/sympy/matrices/common.py')"
)
NESTED_QUOTE_FUNCTION_CALL = FunctionCall(
    name="bash",
    arguments=('{"command": "sed -n \'360,450p\' /testbed/sympy/matrices/common.py"}'),
)
NESTED_PYTHON_C_FUNCTION_OUTPUT = (
    "bash(command='cd /testbed && python3 -c \"from sympy import latex\n"
    "print(latex(3*x, mul_symbol='\\,'))\"')"
)
NESTED_PYTHON_C_FUNCTION_CALL = FunctionCall(
    name="bash",
    arguments=(
        '{"command": "cd /testbed && python3 -c \\"from sympy import latex\\n'
        "print(latex(3*x, mul_symbol='\\\\,'))\\\"\"}"
    ),
)
ESCAPED_STRING_FUNCTION_OUTPUT = (
    r"get_weather(city='Martha\'s Vineyard', metric='\"cool units\"')"
)
ESCAPED_STRING_FUNCTION_CALL = FunctionCall(
    name="get_weather",
    arguments='{"city": "Martha\'s Vineyard", "metric": "\\"cool units\\""}',
)
DOTTED_NAME_FUNCTION_OUTPUT = (
    "grocery.orderIngredients("
    "ingredientList=[{'name': 'Lasagna noodles', 'amount': 250, 'unit': 'g'}], "
    "deliveryAddress='845 Willow Lane, Springfield, IL 62704')"
)
DOTTED_NAME_FUNCTION_CALL = FunctionCall(
    name="grocery.orderIngredients",
    arguments=(
        '{"ingredientList": ['
        '{"name": "Lasagna noodles", "amount": 250, "unit": "g"}], '
        '"deliveryAddress": "845 Willow Lane, Springfield, IL 62704"}'
    ),
)
# Agentic shell commands: a bracket inside a string argument must not corrupt
# the streaming bracket tracker.
BRACKET_IN_STRING_FUNCTION_OUTPUT = "exec(command='grep -F \"]\" log.txt')"
BRACKET_IN_STRING_FUNCTION_CALL = FunctionCall(
    name="exec",
    arguments='{"command": "grep -F \\"]\\" log.txt"}',
)
# A raw newline inside a string argument (multi-line shell command) is invalid
# Python; the parser must recover the full value instead of dropping the call.
MULTILINE_FUNCTION_OUTPUT = (
    "exec(command='cat > f.py << EOF\nimport csv\nprint(1)\nEOF')"
)
MULTILINE_FUNCTION_CALL = FunctionCall(
    name="exec",
    arguments='{"command": "cat > f.py << EOF\\nimport csv\\nprint(1)\\nEOF"}',
)
# A NUL byte inside a string argument makes ast.parse raise ValueError (not
# SyntaxError) for the whole source; the escape path must recover the call.
NUL_BYTE_FUNCTION_OUTPUT = "exec(command='printf a\x00b')"
NUL_BYTE_FUNCTION_CALL = FunctionCall(
    name="exec",
    arguments='{"command": "printf a\\u0000b"}',
)
END_MARKER_IN_ARG_FUNCTION_OUTPUT = f'write_file(text="see {TOOL_CALL_END} here")'
END_MARKER_IN_ARG_FUNCTION_CALL = FunctionCall(
    name="write_file",
    arguments=f'{{"text": "see {TOOL_CALL_END} here"}}',
)


@pytest.fixture(scope="module")
def lfm2_tokenizer() -> TokenizerLike:
    return AutoTokenizer.from_pretrained("LiquidAI/LFM2.5-1.2B-Instruct")


def _wrap(tool_text: str, content_after: str = "") -> str:
    """Wrap pythonic tool call in LFM2.5 sentinel tokens."""
    result = f"{TOOL_CALL_START}[{tool_text}]{TOOL_CALL_END}"
    if content_after:
        result += f"\n{content_after}"
    return result


@pytest.mark.parametrize("streaming", [True, False])
def test_no_tool_call(streaming: bool, lfm2_tokenizer: TokenizerLike):
    tool_parser: ToolParser = ToolParserManager.get_tool_parser("lfm2")(lfm2_tokenizer)
    model_output = "How can I help you today?"

    content, tool_calls = run_tool_extraction(
        tool_parser, model_output, streaming=streaming
    )

    assert content == model_output
    assert len(tool_calls) == 0


TEST_CASES = [
    pytest.param(
        True,
        _wrap(SIMPLE_FUNCTION_OUTPUT),
        [SIMPLE_FUNCTION_CALL],
        None,
        id="simple_streaming",
    ),
    pytest.param(
        False,
        _wrap(SIMPLE_FUNCTION_OUTPUT),
        [SIMPLE_FUNCTION_CALL],
        None,
        id="simple_nonstreaming",
    ),
    pytest.param(
        True,
        _wrap(MORE_TYPES_FUNCTION_OUTPUT),
        [MORE_TYPES_FUNCTION_CALL],
        None,
        id="more_types_streaming",
    ),
    pytest.param(
        False,
        _wrap(MORE_TYPES_FUNCTION_OUTPUT),
        [MORE_TYPES_FUNCTION_CALL],
        None,
        id="more_types_nonstreaming",
    ),
    pytest.param(
        True,
        _wrap(PARAMETERLESS_FUNCTION_OUTPUT),
        [PARAMETERLESS_FUNCTION_CALL],
        None,
        id="parameterless_streaming",
    ),
    pytest.param(
        False,
        _wrap(PARAMETERLESS_FUNCTION_OUTPUT),
        [PARAMETERLESS_FUNCTION_CALL],
        None,
        id="parameterless_nonstreaming",
    ),
    pytest.param(
        True,
        _wrap(EMPTY_DICT_FUNCTION_OUTPUT),
        [EMPTY_DICT_FUNCTION_CALL],
        None,
        id="empty_dict_streaming",
    ),
    pytest.param(
        False,
        _wrap(EMPTY_DICT_FUNCTION_OUTPUT),
        [EMPTY_DICT_FUNCTION_CALL],
        None,
        id="empty_dict_nonstreaming",
    ),
    pytest.param(
        True,
        _wrap(EMPTY_LIST_FUNCTION_OUTPUT),
        [EMPTY_LIST_FUNCTION_CALL],
        None,
        id="empty_list_streaming",
    ),
    pytest.param(
        False,
        _wrap(EMPTY_LIST_FUNCTION_OUTPUT),
        [EMPTY_LIST_FUNCTION_CALL],
        None,
        id="empty_list_nonstreaming",
    ),
    pytest.param(
        True,
        _wrap(ESCAPED_STRING_FUNCTION_OUTPUT),
        [ESCAPED_STRING_FUNCTION_CALL],
        None,
        id="escaped_string_streaming",
    ),
    pytest.param(
        False,
        _wrap(ESCAPED_STRING_FUNCTION_OUTPUT),
        [ESCAPED_STRING_FUNCTION_CALL],
        None,
        id="escaped_string_nonstreaming",
    ),
    pytest.param(
        True,
        _wrap(f"{SIMPLE_FUNCTION_OUTPUT}, {MORE_TYPES_FUNCTION_OUTPUT}"),
        [SIMPLE_FUNCTION_CALL, MORE_TYPES_FUNCTION_CALL],
        None,
        id="parallel_calls_streaming",
    ),
    pytest.param(
        False,
        _wrap(f"{SIMPLE_FUNCTION_OUTPUT}, {MORE_TYPES_FUNCTION_OUTPUT}"),
        [SIMPLE_FUNCTION_CALL, MORE_TYPES_FUNCTION_CALL],
        None,
        id="parallel_calls_nonstreaming",
    ),
    # LFM2.5 specific: content AFTER tool call
    pytest.param(
        False,
        _wrap(
            SIMPLE_FUNCTION_OUTPUT,
            content_after="Checking the current status of candidate ID 12345.",
        ),
        [SIMPLE_FUNCTION_CALL],
        "Checking the current status of candidate ID 12345.",
        id="content_after_tool_call_nonstreaming",
    ),
    # Dotted / class-method function names: grocery.orderIngredients(...)
    pytest.param(
        True,
        _wrap(DOTTED_NAME_FUNCTION_OUTPUT),
        [DOTTED_NAME_FUNCTION_CALL],
        None,
        id="dotted_name_streaming",
    ),
    pytest.param(
        False,
        _wrap(DOTTED_NAME_FUNCTION_OUTPUT),
        [DOTTED_NAME_FUNCTION_CALL],
        None,
        id="dotted_name_nonstreaming",
    ),
    # Messy agentic shell commands: literal bracket inside a string argument
    pytest.param(
        True,
        _wrap(BRACKET_IN_STRING_FUNCTION_OUTPUT),
        [BRACKET_IN_STRING_FUNCTION_CALL],
        None,
        id="bracket_in_string_streaming",
    ),
    pytest.param(
        False,
        _wrap(BRACKET_IN_STRING_FUNCTION_OUTPUT),
        [BRACKET_IN_STRING_FUNCTION_CALL],
        None,
        id="bracket_in_string_nonstreaming",
    ),
    # Multi-line string argument (raw newlines in a shell command)
    pytest.param(
        True,
        _wrap(MULTILINE_FUNCTION_OUTPUT),
        [MULTILINE_FUNCTION_CALL],
        None,
        id="multiline_string_arg_streaming",
    ),
    pytest.param(
        False,
        _wrap(MULTILINE_FUNCTION_OUTPUT),
        [MULTILINE_FUNCTION_CALL],
        None,
        id="multiline_string_arg_nonstreaming",
    ),
    # Set argument decoded as a list (JSON has no set type)
    pytest.param(
        True,
        _wrap(SET_ARG_FUNCTION_OUTPUT),
        [SET_ARG_FUNCTION_CALL],
        None,
        id="set_arg_streaming",
    ),
    pytest.param(
        False,
        _wrap(SET_ARG_FUNCTION_OUTPUT),
        [SET_ARG_FUNCTION_CALL],
        None,
        id="set_arg_nonstreaming",
    ),
    # Unescaped same-style quotes nested in a shell command argument
    pytest.param(
        True,
        _wrap(NESTED_QUOTE_FUNCTION_OUTPUT),
        [NESTED_QUOTE_FUNCTION_CALL],
        None,
        id="nested_quote_streaming",
    ),
    pytest.param(
        False,
        _wrap(NESTED_QUOTE_FUNCTION_OUTPUT),
        [NESTED_QUOTE_FUNCTION_CALL],
        None,
        id="nested_quote_nonstreaming",
    ),
    # Doubly nested: multi-line python -c payload with its own inner quotes
    pytest.param(
        True,
        _wrap(NESTED_PYTHON_C_FUNCTION_OUTPUT),
        [NESTED_PYTHON_C_FUNCTION_CALL],
        None,
        id="nested_python_c_streaming",
    ),
    pytest.param(
        False,
        _wrap(NESTED_PYTHON_C_FUNCTION_OUTPUT),
        [NESTED_PYTHON_C_FUNCTION_CALL],
        None,
        id="nested_python_c_nonstreaming",
    ),
    # Zero-padded integer arguments (SyntaxError: leading zeros)
    pytest.param(
        True,
        _wrap(LEADING_ZERO_FUNCTION_OUTPUT),
        [LEADING_ZERO_FUNCTION_CALL],
        None,
        id="leading_zero_int_streaming",
    ),
    pytest.param(
        False,
        _wrap(LEADING_ZERO_FUNCTION_OUTPUT),
        [LEADING_ZERO_FUNCTION_CALL],
        None,
        id="leading_zero_int_nonstreaming",
    ),
    # NUL byte in a string argument (ValueError from ast.parse, not
    # SyntaxError)
    pytest.param(
        True,
        _wrap(NUL_BYTE_FUNCTION_OUTPUT),
        [NUL_BYTE_FUNCTION_CALL],
        None,
        id="nul_byte_string_arg_streaming",
    ),
    pytest.param(
        False,
        _wrap(NUL_BYTE_FUNCTION_OUTPUT),
        [NUL_BYTE_FUNCTION_CALL],
        None,
        id="nul_byte_string_arg_nonstreaming",
    ),
    # <|tool_call_end|> marker inside a quoted string argument (#77918)
    pytest.param(
        True,
        _wrap(END_MARKER_IN_ARG_FUNCTION_OUTPUT),
        [END_MARKER_IN_ARG_FUNCTION_CALL],
        None,
        id="end_marker_in_string_arg_streaming",
    ),
    pytest.param(
        False,
        _wrap(END_MARKER_IN_ARG_FUNCTION_OUTPUT),
        [END_MARKER_IN_ARG_FUNCTION_CALL],
        None,
        id="end_marker_in_string_arg_nonstreaming",
    ),
]


@pytest.mark.parametrize(
    "streaming, model_output, expected_tool_calls, expected_content",
    TEST_CASES,
)
def test_tool_call(
    streaming: bool,
    model_output: str,
    expected_tool_calls: list[FunctionCall],
    expected_content: str | None,
    lfm2_tokenizer: TokenizerLike,
):
    tool_parser: ToolParser = ToolParserManager.get_tool_parser("lfm2")(lfm2_tokenizer)

    content, tool_calls = run_tool_extraction(
        tool_parser, model_output, streaming=streaming
    )

    if expected_content and not streaming:
        assert content == expected_content
    assert len(tool_calls) == len(expected_tool_calls)
    for actual, expected in zip(tool_calls, expected_tool_calls):
        assert actual.type == "function"
        assert actual.function == expected


@pytest.mark.parametrize("body", ["", " "])
def test_empty_tool_call_block(body: str, lfm2_tokenizer: TokenizerLike):
    """An empty block ([] or [ ]) means the model called no tools; it must
    not report tools_called=True with zero tool calls (the invariant
    run_tool_extraction asserts)."""
    cls = ToolParserManager.get_tool_parser("lfm2")
    model_output = f"{TOOL_CALL_START}[{body}]{TOOL_CALL_END}"

    content, tool_calls = run_tool_extraction(
        cls(lfm2_tokenizer), model_output, streaming=False
    )
    assert len(tool_calls) == 0

    reconstructor = run_tool_extraction_streaming(
        cls(lfm2_tokenizer), [model_output], assert_one_tool_per_delta=False
    )
    assert len(reconstructor.tool_calls) == 0


def test_whitespace_after_start_token(lfm2_tokenizer: TokenizerLike):
    """Whitespace between <|tool_call_start|> and the opening bracket must
    not break parsing. The streaming path used to feed the indented text to
    ast.parse verbatim, so every completion candidate raised
    IndentationError and the call was silently dropped (non-streaming
    stripped it and succeeded)."""
    cls = ToolParserManager.get_tool_parser("lfm2")
    model_output = f"{TOOL_CALL_START} [{SIMPLE_FUNCTION_OUTPUT}]{TOOL_CALL_END}"

    content, tool_calls = run_tool_extraction(
        cls(lfm2_tokenizer), model_output, streaming=False
    )
    assert len(tool_calls) == 1
    assert tool_calls[0].function == SIMPLE_FUNCTION_CALL

    reconstructor = run_tool_extraction_streaming(
        cls(lfm2_tokenizer), [model_output], assert_one_tool_per_delta=False
    )
    assert len(reconstructor.tool_calls) == 1
    assert reconstructor.tool_calls[0].function == SIMPLE_FUNCTION_CALL


def test_streaming_tool_call_with_large_steps(lfm2_tokenizer: TokenizerLike):
    tool_parser: ToolParser = ToolParserManager.get_tool_parser("lfm2")(lfm2_tokenizer)
    model_output_deltas = [
        (
            f"{TOOL_CALL_START}[get_candidate_status(candidate_id='12345'), "
            f"{PARAMETERLESS_FUNCTION_OUTPUT}, "
            f"{EMPTY_LIST_FUNCTION_OUTPUT}]{TOOL_CALL_END}"
        ),
    ]

    reconstructor = run_tool_extraction_streaming(
        tool_parser, model_output_deltas, assert_one_tool_per_delta=False
    )

    assert len(reconstructor.tool_calls) == 3
    assert reconstructor.tool_calls[0].function == SIMPLE_FUNCTION_CALL
    assert reconstructor.tool_calls[1].function == PARAMETERLESS_FUNCTION_CALL
    assert reconstructor.tool_calls[2].function == EMPTY_LIST_FUNCTION_CALL


def test_streaming_full_block_and_trailing_in_single_delta(
    lfm2_tokenizer: TokenizerLike,
):
    """The entire <|tool_call_start|>[...]<|tool_call_end|> block plus
    trailing assistant text arrive in one delta. Trailing content must
    still be emitted — not silently dropped."""
    tool_parser: ToolParser = ToolParserManager.get_tool_parser("lfm2")(lfm2_tokenizer)
    full_text = f"{TOOL_CALL_START}[{SIMPLE_FUNCTION_OUTPUT}]{TOOL_CALL_END}\nDone."

    reconstructor = run_tool_extraction_streaming(tool_parser, [full_text])

    assert len(reconstructor.tool_calls) == 1
    assert reconstructor.tool_calls[0].function == SIMPLE_FUNCTION_CALL
    assert "Done." in reconstructor.other_content


def test_streaming_leading_content_and_full_block_in_single_delta(
    lfm2_tokenizer: TokenizerLike,
):
    """Leading assistant text plus the entire tool block arrive in one
    delta. Leading content must be emitted — not silently dropped."""
    tool_parser: ToolParser = ToolParserManager.get_tool_parser("lfm2")(lfm2_tokenizer)
    full_text = (
        f"Let me check. {TOOL_CALL_START}[{SIMPLE_FUNCTION_OUTPUT}]{TOOL_CALL_END}"
    )

    reconstructor = run_tool_extraction_streaming(tool_parser, [full_text])

    assert len(reconstructor.tool_calls) == 1
    assert reconstructor.tool_calls[0].function == SIMPLE_FUNCTION_CALL
    assert "Let me check." in reconstructor.other_content


def test_streaming_leading_block_and_trailing_in_single_delta(
    lfm2_tokenizer: TokenizerLike,
):
    """Leading text + complete tool block + trailing text in one delta.
    Both leading and trailing content must be preserved."""
    tool_parser: ToolParser = ToolParserManager.get_tool_parser("lfm2")(lfm2_tokenizer)
    full_text = (
        "Let me check. "
        f"{TOOL_CALL_START}[{SIMPLE_FUNCTION_OUTPUT}]{TOOL_CALL_END}\nDone."
    )

    reconstructor = run_tool_extraction_streaming(tool_parser, [full_text])

    assert len(reconstructor.tool_calls) == 1
    assert reconstructor.tool_calls[0].function == SIMPLE_FUNCTION_CALL
    assert "Let me check." in reconstructor.other_content
    assert "Done." in reconstructor.other_content


def test_echoed_tool_call_body_not_leaked_to_content(
    lfm2_tokenizer: TokenizerLike,
):
    """LFM2 sometimes emits the tool call body again after the first
    <|tool_call_end|>, capped with a second <|tool_call_end|>. The
    echoed body must not surface as assistant content — neither in
    streaming nor non-streaming paths."""
    tool_parser: ToolParser = ToolParserManager.get_tool_parser("lfm2")(lfm2_tokenizer)
    body = (
        "[grocery.orderIngredients("
        "ingredientList=[{'name': 'apple', 'quantity': '2'}], "
        "deliveryAddress='123 Main St')]"
    )
    model_output = f"{TOOL_CALL_START}{body}{TOOL_CALL_END}{body}{TOOL_CALL_END}"

    # Non-streaming
    content_ns, tool_calls_ns = run_tool_extraction(
        tool_parser, model_output, streaming=False
    )
    assert len(tool_calls_ns) == 1
    assert tool_calls_ns[0].function.name == "grocery.orderIngredients"
    assert content_ns in (None, "")

    # Streaming: re-fetch a fresh parser since state was mutated above.
    tool_parser2: ToolParser = ToolParserManager.get_tool_parser("lfm2")(lfm2_tokenizer)
    content_s, tool_calls_s = run_tool_extraction(
        tool_parser2, model_output, streaming=True
    )
    assert len(tool_calls_s) == 1
    assert tool_calls_s[0].function.name == "grocery.orderIngredients"
    # Echoed body must not leak as content.
    assert content_s in (None, "")
    assert "grocery.orderIngredients" not in (content_s or "")
    assert TOOL_CALL_END not in (content_s or "")


def test_streaming_char_by_char_multi_dict_list(lfm2_tokenizer: TokenizerLike):
    """Stream a tool call containing a list of multiple dicts one
    character at a time. Every prefix lands in some partial-parse state
    (mid-key, mid-value, open quote inside dict, empty dict, etc.). The
    parser must not raise — incomplete prefixes should silently wait for
    more text instead of logging exceptions."""
    tool_parser: ToolParser = ToolParserManager.get_tool_parser("lfm2")(lfm2_tokenizer)
    full_text = (
        f"{TOOL_CALL_START}[grocery.orderIngredients("
        "ingredientList=["
        '{"name": "apple", "quantity": "2"}, '
        '{"name": "bread", "quantity": "1"}'
        f"])]{TOOL_CALL_END}"
    )
    deltas = [c for c in full_text]

    reconstructor = run_tool_extraction_streaming(
        tool_parser, deltas, assert_one_tool_per_delta=False
    )

    assert len(reconstructor.tool_calls) == 1
    assert reconstructor.tool_calls[0].function.name == "grocery.orderIngredients"
    import json

    args = json.loads(reconstructor.tool_calls[0].function.arguments)
    assert args == {
        "ingredientList": [
            {"name": "apple", "quantity": "2"},
            {"name": "bread", "quantity": "1"},
        ]
    }


def test_streaming_dotted_name_in_single_delta(lfm2_tokenizer: TokenizerLike):
    """A pythonic call with a dotted/attribute function name (e.g.
    `domain.method(arg=...)`) must be parsed correctly in streaming mode
    just as in non-streaming mode."""
    tool_parser: ToolParser = ToolParserManager.get_tool_parser("lfm2")(lfm2_tokenizer)
    full_text = f"{TOOL_CALL_START}[{DOTTED_NAME_FUNCTION_OUTPUT}]{TOOL_CALL_END}"

    reconstructor = run_tool_extraction_streaming(tool_parser, [full_text])

    assert len(reconstructor.tool_calls) == 1
    assert reconstructor.tool_calls[0].function == DOTTED_NAME_FUNCTION_CALL


def test_adjust_request_disables_skip_special_tokens(
    lfm2_tokenizer: TokenizerLike,
):
    """When tools are present, the parser must force
    `skip_special_tokens=False` so the engine does not strip the
    <|tool_call_start|>/<|tool_call_end|> sentinels before they reach the
    parser."""
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
    )

    tool_parser: ToolParser = ToolParserManager.get_tool_parser("lfm2")(lfm2_tokenizer)

    request_with_tools = ChatCompletionRequest(
        messages=[],
        model="test-model",
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                    },
                },
            }
        ],
    )
    assert (
        request_with_tools.to_sampling_params(
            1, default_sampling_params={}
        ).skip_special_tokens
        is True
    )
    adjusted = tool_parser.adjust_request(request_with_tools)
    assert adjusted.skip_special_tokens is False

    # No tools → no override; default behaviour preserved.
    request_no_tools = ChatCompletionRequest(messages=[], model="test-model")
    assert (
        request_no_tools.to_sampling_params(
            1, default_sampling_params={}
        ).skip_special_tokens
        is True
    )
    adjusted_no_tools = tool_parser.adjust_request(request_no_tools)
    assert (
        adjusted_no_tools.to_sampling_params(
            1, default_sampling_params={}
        ).skip_special_tokens
        is True
    )


@pytest.mark.parametrize("streaming", [False])
def test_regex_timeout_handling(streaming: bool, lfm2_tokenizer: TokenizerLike):
    """Test regex timeout is handled gracefully."""
    tool_parser: ToolParser = ToolParserManager.get_tool_parser("lfm2")(lfm2_tokenizer)

    fake_input = f"{TOOL_CALL_START}[A(A=" + "\t)A(A=,\t" * 2
    fake_input += f"]{TOOL_CALL_END}"

    mock_regex = MagicMock()
    mock_regex.match.side_effect = TimeoutError("Regex timeout")

    with patch.object(tool_parser, "TOOL_CALL_REGEX", mock_regex):
        content, tool_calls = run_tool_extraction(
            tool_parser, fake_input, streaming=streaming
        )

        assert content == fake_input
        assert len(tool_calls) == 0
        mock_regex.match.assert_called_once()


@pytest.mark.parametrize(
    "body, expected_text",
    [
        (
            f'[write_file(text="see {TOOL_CALL_END} here")]',
            f"see {TOOL_CALL_END} here",
        ),
        (
            f"[write_file(text='It\\'s {TOOL_CALL_END} fine')]",
            f"It's {TOOL_CALL_END} fine",
        ),
        (
            f'[write_file(text="line1\n{TOOL_CALL_END}\nline2")]',
            f"line1\n{TOOL_CALL_END}\nline2",
        ),
    ],
)
def test_end_marker_in_string_arg_special_and_subtoken_streaming(
    body: str,
    expected_text: str,
    lfm2_tokenizer: TokenizerLike,
):
    """<|tool_call_end|> inside a quoted string argument must not truncate the
    call in non-streaming mode, when streamed as a single special-token delta,
    when split across sub-token/char deltas, or when LFM2 echoes the body."""
    import json

    cls = ToolParserManager.get_tool_parser("lfm2")
    full_output = f"{TOOL_CALL_START}{body}{TOOL_CALL_END}\nDone."

    # 1. Non-streaming
    content_ns, calls_ns = run_tool_extraction(
        cls(lfm2_tokenizer), full_output, streaming=False
    )
    assert content_ns == "Done."
    assert len(calls_ns) == 1
    assert json.loads(calls_ns[0].function.arguments) == {"text": expected_text}

    # 2. Streaming where the inner <|tool_call_end|> arrives as a single token
    inner_idx = full_output.index(TOOL_CALL_END)
    single_token_deltas = [
        full_output[:inner_idx],
        TOOL_CALL_END,
        full_output[inner_idx + len(TOOL_CALL_END) : -len(f"{TOOL_CALL_END}\nDone.")],
        TOOL_CALL_END,
        "\nDone.",
    ]
    rec_special = run_tool_extraction_streaming(
        cls(lfm2_tokenizer), single_token_deltas, assert_one_tool_per_delta=False
    )
    assert len(rec_special.tool_calls) == 1
    assert json.loads(rec_special.tool_calls[0].function.arguments) == {
        "text": expected_text
    }
    assert rec_special.other_content.strip() == "Done."

    # 3. Sub-token/char streaming (inner marker split across chunks)
    char_deltas = [TOOL_CALL_START, *list(body), TOOL_CALL_END, *list("\nDone.")]
    rec_chars = run_tool_extraction_streaming(
        cls(lfm2_tokenizer), char_deltas, assert_one_tool_per_delta=False
    )
    assert len(rec_chars.tool_calls) == 1
    assert json.loads(rec_chars.tool_calls[0].function.arguments) == {
        "text": expected_text
    }
    assert rec_chars.other_content.strip() == "Done."

    # 4. Echoed body containing <|tool_call_end|> inside string argument
    echoed_output = f"{TOOL_CALL_START}{body}{TOOL_CALL_END}{body}{TOOL_CALL_END}"
    content_echo_ns, calls_echo_ns = run_tool_extraction(
        cls(lfm2_tokenizer), echoed_output, streaming=False
    )
    assert content_echo_ns in (None, "")
    assert len(calls_echo_ns) == 1
    assert json.loads(calls_echo_ns[0].function.arguments) == {"text": expected_text}

    echo_deltas = [
        TOOL_CALL_START,
        *list(body),
        TOOL_CALL_END,
        *list(body),
        TOOL_CALL_END,
    ]
    rec_echo = run_tool_extraction_streaming(
        cls(lfm2_tokenizer), echo_deltas, assert_one_tool_per_delta=False
    )
    assert len(rec_echo.tool_calls) == 1
    assert json.loads(rec_echo.tool_calls[0].function.arguments) == {
        "text": expected_text
    }
    assert rec_echo.other_content in ("", None)


def test_unescaped_apostrophe_with_echo_and_inner_end_marker(
    lfm2_tokenizer: TokenizerLike,
):
    """Regression test for unescaped inner apostrophes combined with echoed
    call bodies or inner <|tool_call_end|> markers (both non-streaming,
    single-chunk streaming, and multi-chunk streaming)."""
    import json

    cls = ToolParserManager.get_tool_parser("lfm2")

    # 1. Unescaped apostrophe + echoed call body + trailing prose
    echoed_apostrophe = (
        f"{TOOL_CALL_START}[f(a='don't stop')]{TOOL_CALL_END}"
        f"[f(a='don't stop')]{TOOL_CALL_END}Done."
    )
    content_ns, calls_ns = run_tool_extraction(
        cls(lfm2_tokenizer), echoed_apostrophe, streaming=False
    )
    assert content_ns == "Done."
    assert len(calls_ns) == 1
    assert calls_ns[0].function.name == "f"
    assert json.loads(calls_ns[0].function.arguments) == {"a": "don't stop"}

    # Single-chunk streaming
    rec_one = run_tool_extraction_streaming(
        cls(lfm2_tokenizer), [echoed_apostrophe], assert_one_tool_per_delta=False
    )
    assert len(rec_one.tool_calls) == 1
    assert json.loads(rec_one.tool_calls[0].function.arguments) == {"a": "don't stop"}
    assert rec_one.other_content.strip() == "Done."

    # 4-char chunk streaming (after special start token)
    tail_echoed = echoed_apostrophe[len(TOOL_CALL_START) :]
    chunks_4 = [
        TOOL_CALL_START,
        *(tail_echoed[i : i + 4] for i in range(0, len(tail_echoed), 4)),
    ]
    rec_4 = run_tool_extraction_streaming(
        cls(lfm2_tokenizer), chunks_4, assert_one_tool_per_delta=False
    )
    assert len(rec_4.tool_calls) == 1
    assert json.loads(rec_4.tool_calls[0].function.arguments) == {"a": "don't stop"}
    assert rec_4.other_content.strip() == "Done."

    # 2. Unescaped apostrophe + <|tool_call_end|> in the same string value
    unescaped_with_marker = (
        f"{TOOL_CALL_START}[f(a='it's {TOOL_CALL_END} y')]{TOOL_CALL_END}Done."
    )
    content_m, calls_m = run_tool_extraction(
        cls(lfm2_tokenizer), unescaped_with_marker, streaming=False
    )
    assert content_m == "Done."
    assert len(calls_m) == 1
    assert json.loads(calls_m[0].function.arguments) == {"a": f"it's {TOOL_CALL_END} y"}

    tail_m = unescaped_with_marker[len(TOOL_CALL_START) :]
    chunks_m = [
        TOOL_CALL_START,
        *(tail_m[i : i + 3] for i in range(0, len(tail_m), 3)),
    ]
    rec_m = run_tool_extraction_streaming(
        cls(lfm2_tokenizer), chunks_m, assert_one_tool_per_delta=False
    )
    assert len(rec_m.tool_calls) == 1
    assert json.loads(rec_m.tool_calls[0].function.arguments) == {
        "a": f"it's {TOOL_CALL_END} y"
    }
    assert rec_m.other_content.strip() == "Done."

    # 3. Unescaped quotes before `:`, `,`, `]`, `}` (e.g. dict/JSON/list text)
    # both without and with an inner <|tool_call_end|> marker.
    for body_expr, expected_val in [
        ("[write_file(text='{'k': 'v'}')]", "{'k': 'v'}"),
        ('[write_file(text="{"k": "v"}")]', '{"k": "v"}'),
        ("[write_file(text='['x', 'y']')]", "['x', 'y']"),
        (
            f"[write_file(text='{{'k': '{TOOL_CALL_END}'}}')]",
            f"{{'k': '{TOOL_CALL_END}'}}",
        ),
    ]:
        sample = f"{TOOL_CALL_START}{body_expr}{TOOL_CALL_END}Done."
        c_ns, tc_ns = run_tool_extraction(cls(lfm2_tokenizer), sample, streaming=False)
        assert c_ns == "Done."
        assert len(tc_ns) == 1
        assert json.loads(tc_ns[0].function.arguments) == {"text": expected_val}

        tail_s = sample[len(TOOL_CALL_START) :]
        chunks_s = [
            TOOL_CALL_START,
            *(tail_s[i : i + 4] for i in range(0, len(tail_s), 4)),
        ]
        rec_s = run_tool_extraction_streaming(
            cls(lfm2_tokenizer), chunks_s, assert_one_tool_per_delta=False
        )
        assert len(rec_s.tool_calls) == 1
        assert json.loads(rec_s.tool_calls[0].function.arguments) == {
            "text": expected_val
        }
        assert rec_s.other_content.strip() == "Done."

    # 4. Unparseable call body (e.g. missing closing `]`) must still treat
    # <|tool_call_end|> as the call boundary so trailing prose is streamed.
    malformed_missing_bracket = (
        f'{TOOL_CALL_START}[get_weather(location="Paris")'
        f"{TOOL_CALL_END}Trailing explanation."
    )
    c_bad, tc_bad = run_tool_extraction(
        cls(lfm2_tokenizer), malformed_missing_bracket, streaming=False
    )
    assert tc_bad == []
    assert "Trailing explanation." in (c_bad or "")

    tail_bad = malformed_missing_bracket[len(TOOL_CALL_START) :]
    chunks_bad = [
        TOOL_CALL_START,
        *(tail_bad[i : i + 4] for i in range(0, len(tail_bad), 4)),
    ]
    rec_bad = run_tool_extraction_streaming(
        cls(lfm2_tokenizer), chunks_bad, assert_one_tool_per_delta=False
    )
    assert rec_bad.other_content.strip() == "Trailing explanation."
