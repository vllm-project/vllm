# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from typing import TYPE_CHECKING

from vllm.entrypoints.generate.base.protocol import DeltaMessage
from vllm.parser.abstract_parser import DelegatingParser
from vllm.reasoning.ernie45_reasoning_parser import Ernie45ReasoningParser
from vllm.tool_parsers.utils import partial_tag_overlap

if TYPE_CHECKING:
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.tokenizers import TokenizerLike
    from vllm.tool_parsers.abstract_tool_parser import Tool


class Ernie45Parser(DelegatingParser):
    """Handle ERNIE's answer wrapper in the streaming content pass-through."""

    def __init__(
        self, tokenizer: TokenizerLike, tools: list[Tool] | None = None, **kwargs
    ):
        super().__init__(tokenizer, tools, **kwargs)
        self._answer_wrapped: bool | None = None
        self._answer_closed = False
        self._answer_pending = ""

    def _stream_answer(
        self, text: str, parser: Ernie45ReasoningParser, *, finished: bool
    ) -> str:
        if self._answer_closed:
            return ""

        text = self._answer_pending + text
        self._answer_pending = ""
        if self._answer_wrapped is None:
            prefix = text.lstrip()
            if prefix.startswith(parser.response_start_token):
                text = prefix.removeprefix(parser.response_start_token)
                self._answer_wrapped = True
            elif not finished and parser.response_start_token.startswith(prefix):
                self._answer_pending = text
                return ""
            else:
                self._answer_wrapped = False

        if self._answer_wrapped:
            text, end, _ = text.partition(parser.response_end_token)
            if end:
                self._answer_closed = True
            elif not finished and (
                overlap := partial_tag_overlap(text, parser.response_end_token)
            ):
                self._answer_pending = text[-overlap:]
                text = text[:-overlap]
        return text

    def parse_delta(
        self,
        delta_text: str,
        delta_token_ids: list[int],
        request: ChatCompletionRequest | ResponsesRequest,
        prompt_token_ids: list[int] | None = None,
        *,
        finished: bool,
    ) -> DeltaMessage | None:
        reasoning_was_ended = self._stream_state.reasoning_ended
        delta = super().parse_delta(
            delta_text, delta_token_ids, request, prompt_token_ids, finished=finished
        )

        parser = self.reasoning_parser
        if (
            not isinstance(parser, Ernie45ReasoningParser)
            or not self._stream_state.reasoning_ended
            or (self.tool_parser is not None and request.tool_choice != "none")
        ):
            return delta

        if not reasoning_was_ended and parser.end_token_id in delta_token_ids:
            # The legacy reasoning parser may have already trimmed this tail.
            _, end, tail = delta_text.partition(parser.end_token)
            delta_text = tail if end else ((delta.content if delta else None) or "")

        content = self._stream_answer(delta_text, parser, finished=finished)
        if delta is None:
            return DeltaMessage(content=content) if content else None
        delta.content = content or None
        return (
            delta if delta.content is not None or delta.reasoning is not None else None
        )
