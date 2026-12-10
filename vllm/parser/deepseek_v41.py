# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4.1 reasoning and spaced DSML tool calls."""

import functools
from dataclasses import replace

from vllm.parser.deepseek_v4 import (
    DeepSeekV4Parser,
    _dsml_arg_converter,
    _dsml_arg_value_extender,
    _invoke_prefixes,
    _param_patterns,
    deepseek_v4_config,
)
from vllm.parser.engine.parser_engine_config import ParserEngineConfig

DSML_TOOL_START = "<｜DSML｜ calls>"
# V4's ``tool_calls`` wrapper name with V4.1's spacing (#62051).
DSML_TOOL_START_VARIANTS: tuple[str, ...] = ("<｜DSML｜ tool_calls>",)
DSML_TOOL_END = "</｜DSML｜ calls>"
DSML_INVOKE_PREFIX = '<｜DSML｜ invoke name="'
DSML_INVOKE_END = "</｜DSML｜ invoke>"
DSML_PARAM_START = "<｜DSML｜ parameter"
DSML_PARAM_CLOSE = "</｜DSML｜ parameter>"
# Turn markers, so a prompt-closed reasoning block is only honored in the
# current turn (continue_final_message, or a template that skips thinking).
DEEPSEEK_TURN_BOUNDARY_TOKENS = frozenset({"<｜User｜>", "<｜Assistant｜>"})

_PARAM_RE, _PARTIAL_PARAM_RE = _param_patterns(DSML_PARAM_START, DSML_PARAM_CLOSE)


@functools.cache
def deepseek_v41_config(thinking: bool = False) -> ParserEngineConfig:
    config = deepseek_v4_config(thinking=thinking)
    terminal_overrides = {
        "TOOL_START": DSML_TOOL_START,
        "TOOL_END": DSML_TOOL_END,
        "INVOKE_PREFIX": DSML_INVOKE_PREFIX,
        "INVOKE_END": DSML_INVOKE_END,
        "PARAM_START": DSML_PARAM_START,
        "PARAM_CLOSE": DSML_PARAM_CLOSE,
    }
    return replace(
        config,
        name="deepseek_v41",
        turn_boundary_tokens=DEEPSEEK_TURN_BOUNDARY_TOKENS,
        terminals={
            **config.terminals,
            **terminal_overrides,
            # terminal_overrides keeps a single TOOL_START spelling because
            # token_id_terminals below reuses it; add the variants only here.
            "TOOL_START": (DSML_TOOL_START, *DSML_TOOL_START_VARIANTS),
            "INVOKE_PREFIX": _invoke_prefixes(
                DSML_INVOKE_PREFIX,
                "<｜DSML｜ call>",
                "<｜DSML｜ tool_call>",
                "<｜DSML｜tool_call>",
            ),
        },
        token_id_terminals={
            key: terminal_overrides.get(key, value)
            for key, value in config.token_id_terminals.items()
        },
        arg_converter=functools.partial(
            _dsml_arg_converter,
            param_re=_PARAM_RE,
            partial_param_re=_PARTIAL_PARAM_RE,
            param_start=DSML_PARAM_START,
        ),
        arg_value_extender=functools.partial(
            _dsml_arg_value_extender,
            param_re=_PARAM_RE,
            partial_param_re=_PARTIAL_PARAM_RE,
            param_start=DSML_PARAM_START,
            param_close=DSML_PARAM_CLOSE,
        ),
    )


class DeepSeekV41Parser(DeepSeekV4Parser):
    parser_config = staticmethod(deepseek_v41_config)
