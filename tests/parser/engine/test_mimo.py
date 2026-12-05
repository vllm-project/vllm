# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the engine-based MiMo tool call parser.

MiMo shares the Qwen3 XML grammar but its argument converter must also
accept arguments written as a verbatim JSON object inside
``<function=...>`` (issue 71338): the model's chat template renders
OpenAI-format history that way, and the ``<parameter>``-only converter
silently dropped those arguments as ``"{}"``.
"""

import functools
import json
from dataclasses import replace

import pytest

from tests.parser.engine.conftest import make_mock_tokenizer
from tests.parser.engine.streaming_helpers import (
    collect_function_name,
    collect_tool_arguments,
    simulate_tool_streaming,
)
from vllm.parser.engine.parser_engine import ParserEngine
from vllm.parser.mimo import _mimo_arg_converter
from vllm.parser.qwen3 import (
    CHATML_TURN_BOUNDARIES,
    TOOL_CALL_END,
    TOOL_CALL_START,
    _param_value_extender,
    qwen3_config,
)


@pytest.fixture
def mock_tokenizer():
    return make_mock_tokenizer(
        {
            TOOL_CALL_START: 100,
            TOOL_CALL_END: 101,
        }
    )


@pytest.fixture
def parser(mock_tokenizer):
    # Mirror MiMoParser's config: Qwen3 grammar with the MiMo converter.
    config = replace(
        qwen3_config(
            thinking=False,
            name="mimo",
            turn_boundary_tokens=CHATML_TURN_BOUNDARIES,
        ),
        arg_converter=_mimo_arg_converter,
        arg_value_extender=functools.partial(
            _param_value_extender, trim_newlines=False
        ),
    )
    return ParserEngine(
        mock_tokenizer,
        parser_engine_config=config,
    )


class TestNonStreaming:
    def test_json_object_arguments(self, parser, mock_request):
        """Regression test for issue 71338."""
        text = (
            "<tool_call>\n"
            "<function=interviewer_review_get>"
            '{"name": "Charlie Ji"}'
            "</function>\n"
            "</tool_call>"
        )
        result = parser.extract_tool_calls(text, mock_request)

        assert result.tools_called is True
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].function.name == "interviewer_review_get"
        args = json.loads(result.tool_calls[0].function.arguments)
        assert args == {"name": "Charlie Ji"}

    def test_json_object_arguments_nested_values(self, parser, mock_request):
        text = (
            "<tool_call>\n"
            "<function=search>"
            '{"query": "test", "limit": 5, "tags": ["a", "b"], '
            '"options": {"exact": true}}'
            "</function>\n"
            "</tool_call>"
        )
        result = parser.extract_tool_calls(text, mock_request)

        args = json.loads(result.tool_calls[0].function.arguments)
        assert args == {
            "query": "test",
            "limit": 5,
            "tags": ["a", "b"],
            "options": {"exact": True},
        }

    def test_parameter_arguments_still_work(self, parser, mock_request):
        text = (
            "<tool_call>\n"
            "<function=get_weather>\n"
            "<parameter=city>Tokyo</parameter>\n"
            "</function>\n"
            "</tool_call>"
        )
        result = parser.extract_tool_calls(text, mock_request)

        assert result.tools_called is True
        args = json.loads(result.tool_calls[0].function.arguments)
        assert args == {"city": "Tokyo"}

    def test_empty_arguments(self, parser, mock_request):
        text = (
            "<tool_call>\n"
            "<function=get_weather>"
            "</function>\n"
            "</tool_call>"
        )
        result = parser.extract_tool_calls(text, mock_request)

        assert result.tools_called is True
        args = json.loads(result.tool_calls[0].function.arguments)
        assert args == {}


class TestStreaming:
    def test_streaming_json_object_arguments(self, parser, mock_request):
        """The JSON body is flushed as the final delta at tool end."""
        chunks = [
            "<tool_call>\n",
            "<function=interviewer_review_get>",
            '{"name": "Charlie Ji"}',
            "</function>\n",
            "</tool_call>",
        ]

        results = simulate_tool_streaming(parser, mock_request, chunks)

        name = collect_function_name(results)
        assert name == "interviewer_review_get"

        args_text = collect_tool_arguments(results)
        assert args_text
        parsed = json.loads(args_text)
        assert parsed == {"name": "Charlie Ji"}
