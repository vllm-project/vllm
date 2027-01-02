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


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    "tool_expr, expected_args, content_after",
    [
        pytest.param(
            f'write_file(text="see {TOOL_CALL_END} here")',
            f'{{"text": "see {TOOL_CALL_END} here"}}',
            "",
            id="double_quoted_marker",
        ),
        pytest.param(
            f"write_file(text='see {TOOL_CALL_END} here')",
            f'{{"text": "see {TOOL_CALL_END} here"}}',
            "",
            id="single_quoted_marker",
        ),
        pytest.param(
            f'write_file(text="""see "{TOOL_CALL_END}" here""")',
            f'{{"text": "see \\"{TOOL_CALL_END}\\" here"}}',
            "",
            id="triple_quoted_marker",
        ),
        pytest.param(
            f'write_file(text="""see " {TOOL_CALL_END} here""")',
            f'{{"text": "see \\" {TOOL_CALL_END} here"}}',
            "",
            id="triple_quoted_odd_inner_quote_marker",
        ),
        pytest.param(
            f'write_file(text="quote \\" {TOOL_CALL_END} \\" path\\\\")',
            f'{{"text": "quote \\" {TOOL_CALL_END} \\" path\\\\"}}',
            "",
            id="escaped_quotes_and_backslash_with_marker",
        ),
        pytest.param(
            f'write_file(text="see {TOOL_CALL_END} here")',
            f'{{"text": "see {TOOL_CALL_END} here"}}',
            "Done writing.",
            id="quoted_marker_with_trailing_content",
        ),
    ],
)
def test_quoted_tool_call_end_marker_in_argument(
    streaming: bool,
    tool_expr: str,
    expected_args: str,
    content_after: str,
    lfm2_tokenizer: TokenizerLike,
):
    """A <|tool_call_end|> marker inside a quoted string argument must not
    prematurely terminate the tool call in non-streaming or streaming mode."""
    tool_parser: ToolParser = ToolParserManager.get_tool_parser("lfm2")(lfm2_tokenizer)
    model_output = _wrap(tool_expr, content_after=content_after)

    content, tool_calls = run_tool_extraction(
        tool_parser, model_output, streaming=streaming
    )

    assert len(tool_calls) == 1
    assert tool_calls[0].function == FunctionCall(
        name="write_file",
        arguments=expected_args,
    )
    if content_after:
        assert content_after in (content or "")
    else:
        assert content in (None, "")


def test_streaming_quoted_end_marker_split_and_special_token_chunks(
    lfm2_tokenizer: TokenizerLike,
):
    """Stream an embedded <|tool_call_end|> both split across ordinary chunks
    and as a single chunk, verifying arguments stay valid JSON and no tail
    leaks into content."""
    cls = ToolParserManager.get_tool_parser("lfm2")
    expected = FunctionCall(
        name="write_file",
        arguments=f'{{"text": "see {TOOL_CALL_END} here"}}',
    )

    # Marker split across ordinary chunks
    split_deltas = [
        f'{TOOL_CALL_START}[write_file(text="see <|',
        "tool_call_end|> here",
        '")]',
        TOOL_CALL_END,
    ]
    rec_split = run_tool_extraction_streaming(cls(lfm2_tokenizer), split_deltas)
    assert len(rec_split.tool_calls) == 1
    assert rec_split.tool_calls[0].function == expected
    assert rec_split.other_content == ""

    # Marker arriving as its own single token chunk
    token_deltas = [
        f'{TOOL_CALL_START}[write_file(text="see ',
        TOOL_CALL_END,
        ' here")]',
        TOOL_CALL_END,
    ]
    rec_tok = run_tool_extraction_streaming(cls(lfm2_tokenizer), token_deltas)
    assert len(rec_tok.tool_calls) == 1
    assert rec_tok.tool_calls[0].function == expected
    assert rec_tok.other_content == ""


@pytest.mark.parametrize("streaming", [False, True])
def test_end_marker_in_leading_content_before_start(
    streaming: bool, lfm2_tokenizer: TokenizerLike
):
    """A <|tool_call_end|> mentioned in leading prose before <|tool_call_start|>
    must not fool the parser into thinking the tool call has already ended."""
    tool_parser: ToolParser = ToolParserManager.get_tool_parser("lfm2")(lfm2_tokenizer)
    model_output = (
        f"Note: end token is {TOOL_CALL_END}. "
        f"{TOOL_CALL_START}[{SIMPLE_FUNCTION_OUTPUT}]{TOOL_CALL_END}"
    )

    content, tool_calls = run_tool_extraction(
        tool_parser, model_output, streaming=streaming
    )

    assert len(tool_calls) == 1
    assert tool_calls[0].function == SIMPLE_FUNCTION_CALL
    assert f"Note: end token is {TOOL_CALL_END}." in (content or "")


@pytest.mark.parametrize("streaming", [False, True])
def test_echoed_tool_call_with_quoted_end_marker_not_leaked(
    streaming: bool, lfm2_tokenizer: TokenizerLike
):
    """An echoed tool-call body whose string argument contains <|tool_call_end|>
    must be suppressed cleanly instead of leaking the echoed tail mid-stream."""
    tool_parser: ToolParser = ToolParserManager.get_tool_parser("lfm2")(lfm2_tokenizer)
    body = f'[write_file(text="see {TOOL_CALL_END} here")]'
    model_output = f"{TOOL_CALL_START}{body}{TOOL_CALL_END}{body}{TOOL_CALL_END}Done."

    content, tool_calls = run_tool_extraction(
        tool_parser, model_output, streaming=streaming
    )

    assert len(tool_calls) == 1
    assert tool_calls[0].function == FunctionCall(
        name="write_file",
        arguments=f'{{"text": "see {TOOL_CALL_END} here"}}',
    )
    assert (content or "").strip() == "Done."


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize(
    "tool_expr, expected_text",
    [
        pytest.param(
            "write_file(text='don't stop')",
            "don't stop",
            id="odd_unescaped_single_quote",
        ),
        pytest.param(
            'write_file(text="a 5" pipe")',
            'a 5" pipe',
            id="odd_unescaped_double_quote",
        ),
        pytest.param(
            f"write_file(text='don't use {TOOL_CALL_END} here')",
            f"don't use {TOOL_CALL_END} here",
            id="odd_unescaped_quote_with_embedded_end_marker",
        ),
        pytest.param(
            f"write_file(text='don't use {TOOL_CALL_START} here')",
            f"don't use {TOOL_CALL_START} here",
            id="odd_unescaped_quote_with_embedded_start_marker",
        ),
        pytest.param(
            f'write_file(text="""Example: [f(x="a")]{TOOL_CALL_END} end""")',
            f'Example: [f(x="a")]{TOOL_CALL_END} end',
            id="triple_quoted_with_call_like_suffix_before_marker",
        ),
    ],
)
def test_unescaped_quote_and_triple_quote_end_marker_edge_cases(
    streaming: bool,
    tool_expr: str,
    expected_text: str,
    lfm2_tokenizer: TokenizerLike,
):
    """Odd unescaped quotes (e.g. apostrophes) must still locate the true
    <|tool_call_end|> in both streaming and non-streaming modes without
    dropping trailing prose, and an unclosed triple-quoted string containing
    a call-like suffix before <|tool_call_end|> must not terminate early."""
    import json

    tool_parser: ToolParser = ToolParserManager.get_tool_parser("lfm2")(lfm2_tokenizer)
    model_output = f"{TOOL_CALL_START}[{tool_expr}]{TOOL_CALL_END}Done."

    content, tool_calls = run_tool_extraction(
        tool_parser, model_output, streaming=streaming
    )

    assert len(tool_calls) == 1
    assert tool_calls[0].function.name == "write_file"
    assert json.loads(tool_calls[0].function.arguments) == {"text": expected_text}
    assert (content or "").strip() == "Done."


@pytest.mark.parametrize("streaming", [False, True])
def test_echoed_tool_call_with_unescaped_apostrophe(
    streaming: bool, lfm2_tokenizer: TokenizerLike
):
    """When LFM2 echoes a call body containing an odd unescaped apostrophe,
    the parser must stop at the first <|tool_call_end|> and strip the echo
    rather than swallowing the echoed call into the string argument."""
    import json

    tool_parser: ToolParser = ToolParserManager.get_tool_parser("lfm2")(lfm2_tokenizer)
    body = "[write_file(text='don't stop')]"
    model_output = f"{TOOL_CALL_START}{body}{TOOL_CALL_END}{body}{TOOL_CALL_END}Done."

    content, tool_calls = run_tool_extraction(
        tool_parser, model_output, streaming=streaming
    )

    assert len(tool_calls) == 1
    assert tool_calls[0].function.name == "write_file"
    assert json.loads(tool_calls[0].function.arguments) == {"text": "don't stop"}
    assert (content or "").strip() == "Done."


def test_streaming_end_marker_search_does_not_rescan_rejected_markers(
    lfm2_tokenizer: TokenizerLike,
):
    """After an embedded <|tool_call_end|> is rejected once during streaming,
    subsequent chunks must not re-validate it on every delta."""
    tool_parser: ToolParser = ToolParserManager.get_tool_parser("lfm2")(lfm2_tokenizer)
    deltas = (
        [f'{TOOL_CALL_START}[write_file(text="see {TOOL_CALL_END} ']
        + ["abcd"] * 200
        + ['")]', TOOL_CALL_END, "Done."]
    )

    with patch.object(
        tool_parser,
        "_parse_tool_call_module",
        wraps=tool_parser._parse_tool_call_module,
    ) as parse_spy:
        reconstructor = run_tool_extraction_streaming(tool_parser, deltas)

    assert len(reconstructor.tool_calls) == 1
    assert reconstructor.other_content == "Done."
    # 1 rejection for the embedded marker + 1 acceptance for the real marker
    # + 1 final parse of the complete block = 3 calls (O(1), not O(N)).
    assert parse_spy.call_count <= 4


@pytest.mark.parametrize(
    "deltas",
    [
        pytest.param(
            [TOOL_CALL_START]
            + list("[write_file(path='don't', text='x')]")
            + [TOOL_CALL_END]
            + list("Done."),
            id="token_and_char_by_char",
        ),
        pytest.param(
            [
                (
                    f"{TOOL_CALL_START}[write_file(path='don't', text='x')]"
                    f"{TOOL_CALL_END}Done."
                )
            ],
            id="single_delta",
        ),
        pytest.param(
            [
                f"{TOOL_CALL_START}[write_file(path='don't', text='x')]",
                TOOL_CALL_END,
                "Done.",
            ],
            id="split_at_end_marker",
        ),
    ],
)
def test_streaming_unrecoverable_nonfinal_apostrophe_preserves_trailing_content(
    deltas: list[str], lfm2_tokenizer: TokenizerLike
):
    """When an unescaped apostrophe in a non-final argument makes the call
    unrecoverable even on main, streaming must still recognize <|tool_call_end|>
    and emit trailing assistant prose instead of dropping it."""
    tool_parser: ToolParser = ToolParserManager.get_tool_parser("lfm2")(lfm2_tokenizer)
    reconstructor = run_tool_extraction_streaming(
        tool_parser, deltas, assert_one_tool_per_delta=False
    )

    assert reconstructor.other_content == "Done."


def test_tokenizer_streaming_unrecoverable_nonfinal_apostrophe(
    lfm2_tokenizer: TokenizerLike,
):
    """Verify the exact tokenizer-chunked streaming path preserves trailing
    prose after an unrecoverable non-final apostrophe call."""
    tool_parser: ToolParser = ToolParserManager.get_tool_parser("lfm2")(lfm2_tokenizer)
    model_output = (
        f"{TOOL_CALL_START}[write_file(path='don't', text='x')]{TOOL_CALL_END}Done."
    )
    content, _ = run_tool_extraction(tool_parser, model_output, streaming=True)
    assert (content or "").strip() == "Done."


@pytest.mark.parametrize("streaming", [False, True])
def test_embedded_closing_bracket_before_marker_inside_string_still_ignored(
    streaming: bool, lfm2_tokenizer: TokenizerLike
):
    """Literal `)]` immediately before an embedded <|tool_call_end|> inside a
    regular or triple-quoted string must not trigger the balanced-bracket
    fallback prematurely."""
    import json

    for tool_expr, expected_text in [
        (
            f'write_file(text="see )]{TOOL_CALL_END} here")',
            f"see )]{TOOL_CALL_END} here",
        ),
        (
            f'write_file(text="""see )]{TOOL_CALL_END} here""")',
            f"see )]{TOOL_CALL_END} here",
        ),
        (
            f"write_file(text='don't write [f()]{TOOL_CALL_END} here')",
            f"don't write [f()]{TOOL_CALL_END} here",
        ),
    ]:
        tool_parser: ToolParser = ToolParserManager.get_tool_parser("lfm2")(
            lfm2_tokenizer
        )
        model_output = f"{TOOL_CALL_START}[{tool_expr}]{TOOL_CALL_END}Done."
        content, tool_calls = run_tool_extraction(
            tool_parser, model_output, streaming=streaming
        )
        assert len(tool_calls) == 1
        assert json.loads(tool_calls[0].function.arguments) == {"text": expected_text}
        assert (content or "").strip() == "Done."
