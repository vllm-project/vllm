# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unclosed tool-region leak tests for the GLM-4.7 parser.

When generation ends inside an unclosed `<tool_call>` region (length
cap), `validate_tool_names` never accepts the name, the call registers
nothing — and the whole turn used to vanish (empty content AND empty
tool_calls), poisoning the model's own history. The fix leaks the
swallowed region text into content so the turn is never empty."""

import pytest

from tests.parser.engine.conftest import make_mock_tokenizer
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionToolsParam,
)
from vllm.parser.glm47_moe import (
    THINK_END,
    THINK_START,
    TOOL_CALL_END,
    TOOL_CALL_START,
    Glm47MoeParser,
)
from vllm.parser.minimax_m2 import (
    THINK_END as MM_THINK_END,
)
from vllm.parser.minimax_m2 import (
    TOOL_CALL_END as MM_TOOL_CALL_END,
)
from vllm.parser.minimax_m2 import (
    TOOL_CALL_START as MM_TOOL_CALL_START,
)
from vllm.parser.minimax_m2 import (
    MinimaxM2Parser,
)


def make_tools(*names: str):
    return [
        ChatCompletionToolsParam(
            type="function",
            function={
                "name": name,
                "parameters": {"type": "object", "properties": {}},
            },
        )
        for name in names
    ]


WRITE_TOOL = ChatCompletionToolsParam(
    type="function",
    function={
        "name": "Write",
        "parameters": {
            "type": "object",
            "properties": {"file_path": {"type": "string"}},
        },
    },
)
TOOL_S, TOOL_E, USER = 1002, 1003, 1006
VOCAB = {TOOL_CALL_START: TOOL_S, TOOL_CALL_END: TOOL_E, "<|user|>": USER}
ARG = "<arg_key>file_path</arg_key><arg_value>/repo/app.py</arg_value>"
BODY = "def main():\n    print('hi')\n"


@pytest.fixture
def parser():
    return Glm47MoeParser(make_mock_tokenizer(VOCAB))


class TestUnclosedToolRegion:
    def test_truncated_invalid_name_leaks_to_content(self, parser, mock_request):
        mock_request.tools = [WRITE_TOOL]
        text = f"{TOOL_CALL_START}WriteNot\n{ARG}\n{BODY}"
        reasoning, content, tool_calls = parser.parse(text, mock_request)
        assert content is not None
        assert "WriteNot" in content
        assert "def main():" in content
        assert not tool_calls

    def test_truncated_valid_name_registers_call(self, parser, mock_request):
        mock_request.tools = [WRITE_TOOL]
        text = f"{TOOL_CALL_START}Write\n{ARG}"
        reasoning, content, tool_calls = parser.parse(text, mock_request)
        assert tool_calls and tool_calls[0].name == "Write"

    def test_closed_rejected_name_leaks(self, parser, mock_request):
        # call closes cleanly but the name is not a real tool: the turn
        # must leak the region text, not vanish
        mock_request.tools = [WRITE_TOOL]
        text = f"{TOOL_CALL_START}WriteNot\n{ARG}{TOOL_CALL_END}"
        reasoning, content, tool_calls = parser.parse(text, mock_request)
        assert not tool_calls
        assert content is not None
        assert "WriteNot" in content

    def test_mixed_turn_accepted_then_rejected_no_leak(self, parser, mock_request):
        # an accepted call followed by a rejected region: the turn-level
        # guard must not fire; content stays as before (no leaked text)
        mock_request.tools = [WRITE_TOOL]
        text = (
            f"{TOOL_CALL_START}Write\n<arg_key>file_path</arg_key>"
            "<arg_value>/a.py</arg_value>"
            f"{TOOL_CALL_END}{TOOL_CALL_START}Nope\n"
            "<arg_key>file_path</arg_key><arg_value>/b.py</arg_value>"
        )
        reasoning, content, tool_calls = parser.parse(text, mock_request)
        assert tool_calls and tool_calls[0].name == "Write"
        assert not content

    def test_streaming_mixed_turn_no_leak(self, parser, mock_request):
        # accepted call in an earlier chunk must suppress a later leak
        mock_request.tools = [WRITE_TOOL]
        chunks = [
            (
                f"{TOOL_CALL_START}Write\n<arg_key>file_path</arg_key>"
                "<arg_value>/a.py</arg_value>"
            ),
            (
                f"{TOOL_CALL_START}Nope\n"
                "<arg_key>file_path</arg_key><arg_value>/b"
                " unfinished"
            ),
        ]
        contents = []
        for i, chunk in enumerate(chunks):
            delta = parser.parse_delta(
                chunk, [], mock_request, finished=i == len(chunks) - 1
            )
            contents.append((delta and delta.content) or "")
        assert not any(contents)

    def test_rejected_before_accepted_mixed_turn_leaks(self, parser, mock_request):
        # rejected region closes before the accepted call registers:
        # the leak fires (recoverable text instead of a swallowed turn)
        # and the accepted call still registers
        mock_request.tools = [WRITE_TOOL]
        text = (
            f"{TOOL_CALL_START}Nope\n<arg_key>file_path</arg_key>"
            "<arg_value>/b.py</arg_value>"
            f"{TOOL_CALL_END}{TOOL_CALL_START}Write\n"
            "<arg_key>file_path</arg_key><arg_value>/a.py</arg_value>"
            f"{TOOL_CALL_END}"
        )
        reasoning, content, tool_calls = parser.parse(text, mock_request)
        assert tool_calls and tool_calls[0].name == "Write"
        assert content is not None and "Nope" in content

    def test_closed_call_still_extracts(self, parser, mock_request):
        mock_request.tools = [WRITE_TOOL]
        text = f"{TOOL_CALL_START}Write\n{ARG}{TOOL_CALL_END}"
        reasoning, content, tool_calls = parser.parse(text, mock_request)
        assert tool_calls and tool_calls[0].name == "Write"
        assert not content

    def test_reasoning_then_unclosed_region_leaks(self, parser, mock_request):
        """Thinking-model turn: reasoning output never sets the content
        latch, so the unclosed-region leak still fires after reasoning —
        the turn keeps its reasoning AND gains the recoverable markup,
        instead of coming back content-empty."""
        mock_request.tools = [WRITE_TOOL]
        text = (
            f"{THINK_START}I should write the file now.{THINK_END}"
            f"{TOOL_CALL_START}WriteNot\n{ARG}\n{BODY}"
        )
        reasoning, content, tool_calls = parser.parse(text, mock_request)
        assert not tool_calls
        assert "I should write the file now." in reasoning
        assert content is not None
        assert "WriteNot" in content
        assert "def main():" in content

    def test_content_same_batch_leak_suppressed(self, parser, mock_request):
        # bzsuni pin: real prose before the region must beat the leak
        # guard regardless of chunk boundary — same batch returns just OK.
        # THINK_END closes reasoning first: without it "OK." is reasoning,
        # not content, and the leak legitimately fires (no content latch).
        mock_request.tools = [WRITE_TOOL]
        text = f"{THINK_END}OK.{TOOL_CALL_START}Wri"
        reasoning, content, tool_calls = parser.parse(text, mock_request)
        assert not tool_calls
        assert content == "OK."

    def test_content_split_batch_leak_suppressed(self, parser, mock_request):
        # the same stream split after the period returns the same content
        mock_request.tools = [WRITE_TOOL]
        first = parser.parse_delta(f"{THINK_END}OK.", [], mock_request, finished=False)
        assert first and first.content == "OK."
        second = parser.parse_delta(
            f"{TOOL_CALL_START}Wri", [], mock_request, finished=True
        )
        assert not (second and second.tool_calls)
        assert not (second and second.content and "Wri" in second.content)


class TestMinimaxUnclosedToolRegion:
    """The engine-level leak guard is parser-agnostic: minimax_m2 rides
    the same TOOL_CALL_END path. Pins the minimax_m2 coverage claimed in
    the PR description (truncated + invalid name must leak, not vanish)."""

    @pytest.fixture
    def minimax_parser(self):
        return MinimaxM2Parser(
            make_mock_tokenizer(
                {
                    MM_THINK_END: 99,
                    MM_TOOL_CALL_START: 100,
                    MM_TOOL_CALL_END: 101,
                }
            )
        )

    def test_truncated_invalid_name_leaks_to_content(
        self, minimax_parser, mock_request
    ):
        mock_request.tools = make_tools("get_weather")
        text = (
            '<minimax:tool_call><invoke name="img_gen"><parameter name="prompt">a cat'
        )
        reasoning, content, tool_calls = minimax_parser.parse(text, mock_request)
        assert not tool_calls
        assert content is not None
        assert "img_gen" in content
        assert "a cat" in content
