# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import inspect

import pytest

from vllm.tool_parsers.k2_horizon_tool_parser import K2HorizonToolParser
from vllm.tool_parsers.minicpm5xml_tool_parser import MiniCPM5XMLToolParser


@pytest.mark.parametrize(
    "parser_cls",
    [K2HorizonToolParser, MiniCPM5XMLToolParser],
)
def test_engine_based_parser_accepts_model_output_token_ids(parser_cls):
    assert parser_cls.engine_based_streaming is True
    assert (
        "model_output_token_ids"
        in inspect.signature(parser_cls.extract_tool_calls).parameters
    )
