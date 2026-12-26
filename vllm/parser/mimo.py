# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiMo's compact XML parameters contain verbatim string values."""

import functools
import json
from dataclasses import replace

from vllm.parser.qwen3 import (
    CHATML_TURN_BOUNDARIES,
    Qwen3Parser,
    _find_pending_param_end,
    _param_value_extender,
    _qwen3_parse_params,
    qwen3_config,
)


def _mimo_arg_converter(raw_args: str, partial: bool) -> str:
    params, open_param = _qwen3_parse_params(raw_args, partial, trim_newlines=False)
    if open_param is not None and open_param.group(1):
        value = open_param.group(2)
        pending = _find_pending_param_end(value)
        if pending is not None:
            value = value[:pending]
        params[open_param.group(1)] = value
    return json.dumps(params, ensure_ascii=False)


class MiMoParser(Qwen3Parser):
    def __init__(self, tokenizer, tools=None, **kwargs):
        thinking = (kwargs.get("chat_template_kwargs") or {}).get(
            "enable_thinking", True
        )
        kwargs.setdefault(
            "parser_engine_config",
            replace(
                qwen3_config(
                    thinking=thinking,
                    name="mimo",
                    turn_boundary_tokens=CHATML_TURN_BOUNDARIES,
                ),
                arg_converter=_mimo_arg_converter,
                arg_value_extender=functools.partial(
                    _param_value_extender, trim_newlines=False
                ),
            ),
        )
        super().__init__(tokenizer, tools, **kwargs)
