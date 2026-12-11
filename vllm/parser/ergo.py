# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo parser for reasoning and tool calls.

An Ergo assistant turn, after the `<ctrl0><ctrl1>` opening of the prompt::

    ...reasoning...<ctrl2>content<ctrl3>{"name":"f","arguments":{...}}<ctrl4>

Stray CONTROL tokens are dropped, and a `<ctrl1>` in content reopens reasoning.
"""

from __future__ import annotations

import functools
import json
from typing import TYPE_CHECKING

from vllm.parser.engine.events import EventType
from vllm.parser.engine.parser_engine import ParserEngine
from vllm.parser.engine.parser_engine_config import (
    ParserEngineConfig,
    ParserState,
    Transition,
)
from vllm.parser.utils import extract_json_member_object
from vllm.tokenizers.ergo import (
    FUNCTION_END,
    FUNCTION_START,
    INTERACTION_END,
    INTERACTION_START,
    REASONING_END,
    REASONING_START,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vllm.tokenizers import TokenizerLike
    from vllm.tool_parsers.abstract_tool_parser import Tool


def _ergo_arg_converter(raw_args: str, partial: bool) -> str:
    # Arguments are sent once complete, re-serialized like the reference.
    if partial:
        return ""
    args = extract_json_member_object(raw_args, "arguments")
    if args is None:
        return "{}"
    try:
        return json.dumps(json.loads(args), ensure_ascii=False)
    except json.JSONDecodeError:
        return args


def _drop(state: ParserState) -> Transition:
    return Transition(state, ())


@functools.cache
def ergo_config() -> ParserEngineConfig:
    reasoning, content = ParserState.REASONING, ParserState.CONTENT
    return ParserEngineConfig(
        name="ergo",
        initial_state=reasoning,
        turn_boundary_tokens=frozenset((INTERACTION_START, INTERACTION_END)),
        terminals={
            "THINK_START": REASONING_START,
            "THINK_END": REASONING_END,
            "TOOL_START": FUNCTION_START,
            "TOOL_END": FUNCTION_END,
        },
        token_id_terminals={
            "THINK_START": REASONING_START,
            "THINK_END": REASONING_END,
            "TOOL_START": FUNCTION_START,
            "TOOL_END": FUNCTION_END,
        },
        transitions={
            (reasoning, "THINK_END"): Transition(content, (EventType.REASONING_END,)),
            (reasoning, "THINK_START"): _drop(reasoning),
            (reasoning, "TOOL_START"): _drop(reasoning),
            (reasoning, "TOOL_END"): _drop(reasoning),
            (content, "THINK_START"): Transition(reasoning, ()),
            (content, "THINK_END"): _drop(content),
            (content, "TOOL_START"): Transition(
                ParserState.TOOL_ARGS, (EventType.TOOL_CALL_START,)
            ),
            (content, "TOOL_END"): _drop(content),
            (ParserState.TOOL_ARGS, "TOOL_END"): Transition(
                content, (EventType.TOOL_CALL_END,)
            ),
        },
        arg_converter=_ergo_arg_converter,
        stream_arg_deltas=False,
        tool_args_json=True,
        # The reference keeps reasoning and content text as generated.
        strip_trailing_reasoning_whitespace=False,
        drop_whitespace_only_content_before_tools=False,
        strip_content_whitespace_with_tools=False,
    )


class ErgoParser(ParserEngine):
    def __init__(
        self,
        tokenizer: TokenizerLike,
        tools: list[Tool] | None = None,
        **kwargs,
    ) -> None:
        kwargs.setdefault("parser_engine_config", ergo_config())
        super().__init__(tokenizer, tools, **kwargs)

    def adjust_initial_state_from_prompt(self, prompt_token_ids: Sequence[int]) -> None:
        """Start in content when the prompt tail closes reasoning (thinking
        off or a continued final message), as the Rust parser does."""
        self.set_prompt_token_ids(prompt_token_ids)
        self._reset()
        self._streaming_initialized = True
