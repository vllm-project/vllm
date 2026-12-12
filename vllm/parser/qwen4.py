# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4 parser: the Qwen3 grammar with Qwen4's protocol rules.

- Qwen4's native encoder also disables thinking through `thinking=False` and
  `reasoning_effort="off"`, which the Qwen3 parser (keyed on `enable_thinking`)
  would miss and then misread the whole answer as reasoning.
- Like the checkpoint's `parse_assistant_response_ids`, a tool call opens only
  on the `<tool_call>` control token, so ordinary text spelling a call (e.g.
  echoed user content) stays content.
"""

import dataclasses
import functools
from typing import TYPE_CHECKING

from vllm.parser.engine.events import EventType
from vllm.parser.engine.parser_engine_config import (
    ParserEngineConfig,
    ParserState,
    Transition,
)
from vllm.parser.qwen3 import Qwen3Parser, qwen3_config

if TYPE_CHECKING:
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
    )
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.tokenizers import TokenizerLike
    from vllm.tool_parsers.abstract_tool_parser import Tool


@functools.cache
def qwen4_config(thinking: bool) -> ParserEngineConfig:
    config = qwen3_config(
        thinking,
        name=Qwen4Parser.CONFIG_NAME,
        turn_boundary_tokens=Qwen4Parser.TURN_BOUNDARIES,
    )
    # Drop Qwen3's bare `<function=` fallback outside a `<tool_call>` block,
    # and end calls on `</tool_call>` (or the next `<tool_call>`) instead of
    # `</function>` so literal `</function>` inside parameter values stays text.
    transitions = dict(config.transitions)
    del transitions[(ParserState.CONTENT, "FUNC_PREFIX")]
    del transitions[(ParserState.TOOL_ARGS, "FUNC_END")]
    transitions[(ParserState.TOOL_ARGS, "TOOL_END")] = Transition(
        ParserState.CONTENT,
        (EventType.TOOL_CALL_END,),
    )
    transitions[(ParserState.TOOL_ARGS, "TOOL_START")] = Transition(
        ParserState.TOOL_PREAMBLE,
        (EventType.TOOL_CALL_END, EventType.TOOL_CALL_START),
    )
    return dataclasses.replace(config, transitions=transitions)


class Qwen4Parser(Qwen3Parser):
    CONFIG_NAME = "qwen4"

    def __init__(
        self,
        tokenizer: "TokenizerLike",
        tools: "list[Tool] | None" = None,
        **kwargs,
    ) -> None:
        chat_kwargs = dict(kwargs.get("chat_template_kwargs") or {})
        # Same precedence as `Qwen4Renderer`: `thinking` overrides `enable_thinking`.
        toggle = chat_kwargs.get("thinking", chat_kwargs.get("enable_thinking"))
        effort = chat_kwargs.get("reasoning_effort")
        thinking = toggle is not False and effort not in ("off", "none")
        chat_kwargs["enable_thinking"] = thinking
        kwargs["chat_template_kwargs"] = chat_kwargs
        kwargs.setdefault("parser_engine_config", qwen4_config(thinking))
        super().__init__(tokenizer, tools, **kwargs)

    def adjust_request(
        self, request: "ChatCompletionRequest | ResponsesRequest"
    ) -> "ChatCompletionRequest | ResponsesRequest":
        request = super().adjust_request(request)
        # Qwen4's tokenizer is a slow (tiktoken) one, whose detokenizer by default
        # joins special tokens to their neighbors with a space: `</think>391`
        # would surface as content " 391". Keep an explicit caller choice.
        if "spaces_between_special_tokens" not in request.model_fields_set:
            request.spaces_between_special_tokens = False
        return request
