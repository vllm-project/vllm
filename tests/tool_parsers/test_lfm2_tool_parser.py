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


def test_repeated_tool_call_without_opening_bracket_not_streamed_as_content(
    lfm2_tokenizer: TokenizerLike,
):
    """The repeated call body may omit the leading "[". Its first token is
    the just-parsed function name, so the streaming parser must hold it
    instead of streaming it as assistant content until the second
    <|tool_call_end|> resolves the echo."""
    body = '[write_file(path="docs/tool_calling.md", text="hello")]'
    echoed_body = body[1:]
    model_output = f"{TOOL_CALL_START}{body}{TOOL_CALL_END}{echoed_body}{TOOL_CALL_END}"

    content_ns, calls_ns = run_tool_extraction(
        ToolParserManager.get_tool_parser("lfm2")(lfm2_tokenizer),
        model_output,
        streaming=False,
    )
    assert content_ns in (None, "")
    assert len(calls_ns) == 1
    assert calls_ns[0].function.name == "write_file"

    # Split the echo across deltas so part of it arrives before the second
    # end token (the path that used to leak it as content).
    reconstructor = run_tool_extraction_streaming(
        ToolParserManager.get_tool_parser("lfm2")(lfm2_tokenizer),
        [
            f"{TOOL_CALL_START}{body}{TOOL_CALL_END}",
            echoed_body[:2],
            echoed_body[2:],
            TOOL_CALL_END,
        ],
    )
    assert reconstructor.other_content == ""
    assert len(reconstructor.tool_calls) == 1
    assert reconstructor.tool_calls[0].function.name == "write_file"
    assert reconstructor.tool_calls[0].function.arguments == (
        '{"path": "docs/tool_calling.md", "text": "hello"}'
    )


def test_repeated_tool_call_prefix_in_same_delta_as_first_end(
    lfm2_tokenizer: TokenizerLike,
):
    """A delta can complete the first call, contain its first end token and
    start the repeated body. The echo prefix must be judged against the
    function names parsed from that same delta."""
    body = "[get_candidate_status(candidate_id='12345')]"
    echoed_body = body[1:]

    reconstructor = run_tool_extraction_streaming(
        ToolParserManager.get_tool_parser("lfm2")(lfm2_tokenizer),
        [
            f"{TOOL_CALL_START}{body}{TOOL_CALL_END}{echoed_body[:2]}",
            echoed_body[2:],
            TOOL_CALL_END,
        ],
    )
    assert reconstructor.other_content == ""
    assert len(reconstructor.tool_calls) == 1
    assert reconstructor.tool_calls[0].function == SIMPLE_FUNCTION_CALL


def test_streaming_post_call_content_with_tool_name_prefix(
    lfm2_tokenizer: TokenizerLike,
):
    """Legitimate content after the call may begin with the function name.
    It is held only while it could still be a call, then released once it
    diverges from the call syntax."""
    suffix = "get_candidate_status results: ok."
    reconstructor = run_tool_extraction_streaming(
        ToolParserManager.get_tool_parser("lfm2")(lfm2_tokenizer),
        [
            f"{TOOL_CALL_START}[{SIMPLE_FUNCTION_OUTPUT}]{TOOL_CALL_END}",
            "get_can",
            "didate_status ",
            "results: ok.",
        ],
    )
    assert reconstructor.other_content == suffix
    assert len(reconstructor.tool_calls) == 1
    assert reconstructor.tool_calls[0].function == SIMPLE_FUNCTION_CALL


def test_streaming_content_after_repeated_tool_call_is_emitted(
    lfm2_tokenizer: TokenizerLike,
):
    """Only the echoed call is dropped; genuine content after the second end
    token still reaches the client."""
    body = "[get_candidate_status(candidate_id='12345')]"
    echoed_body = body[1:]
    suffix = "Checked the candidate status."

    reconstructor = run_tool_extraction_streaming(
        ToolParserManager.get_tool_parser("lfm2")(lfm2_tokenizer),
        [
            f"{TOOL_CALL_START}{body}{TOOL_CALL_END}",
            echoed_body,
            f"{TOOL_CALL_END}{suffix}",
        ],
    )
    assert reconstructor.other_content == suffix
    assert len(reconstructor.tool_calls) == 1
    assert reconstructor.tool_calls[0].function == SIMPLE_FUNCTION_CALL


def test_streaming_echo_without_second_end_does_not_leak(
    lfm2_tokenizer: TokenizerLike,
):
    """Malformed output that never closes the repeated call must not leak
    the call name as content, and must not raise."""
    body = "[get_candidate_status(candidate_id='12345')]"
    reconstructor = run_tool_extraction_streaming(
        ToolParserManager.get_tool_parser("lfm2")(lfm2_tokenizer),
        [
            f"{TOOL_CALL_START}{body}{TOOL_CALL_END}",
            body[1:],
        ],
    )
    assert reconstructor.other_content == ""
    assert len(reconstructor.tool_calls) == 1
    assert reconstructor.tool_calls[0].function == SIMPLE_FUNCTION_CALL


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


def test_streaming_post_call_content_with_tool_name_and_parenthesis(
    lfm2_tokenizer: TokenizerLike,
):
    """Prose like "write_file (1 call) finished" is not an echoed call.

    A name and "(" alone is not enough; the held text must also begin an
    argument-name/`=` shape. This is the false positive reported after the
    first echo fix.
    """
    body = '[write_file(path="docs/tool_calling.md", text="hello")]'
    suffix = "write_file (1 call) finished. Next I will read it."

    reconstructor = run_tool_extraction_streaming(
        ToolParserManager.get_tool_parser("lfm2")(lfm2_tokenizer),
        [
            f"{TOOL_CALL_START}{body}{TOOL_CALL_END}",
            "write_file ",
            "(1 call) finished. Next I will read it.",
        ],
    )
    assert reconstructor.other_content == suffix
    assert len(reconstructor.tool_calls) == 1
    assert reconstructor.tool_calls[0].function.name == "write_file"
