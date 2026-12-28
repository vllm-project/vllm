# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adapters that expose `ParserEngine` through the legacy
`ReasoningParser` and `ToolParser` interfaces.

This lets parser engines flow through the existing serving-layer code
paths that expect separate reasoning and tool parser instances, without
any changes to the serving layer itself.
"""

from __future__ import annotations

from collections.abc import Generator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING

from vllm.parser.engine.events import EventType
from vllm.parser.engine.parser_engine_config import ParserState
from vllm.reasoning.abs_reasoning_parsers import ReasoningParser
from vllm.tool_parsers.abstract_tool_parser import ToolParser

if TYPE_CHECKING:
    from vllm.entrypoints.generate.base.protocol import (
        DeltaMessage,
        ExtractedToolCallInformation,
    )
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
    )
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
    from vllm.parser.engine.parser_engine import ParserEngine, ReasoningEnd
    from vllm.tokenizers import TokenizerLike
    from vllm.tool_parsers.utils import Tool


class ParserEngineReasoningAdapter(ReasoningParser):
    """Adapts a `ParserEngine` to the `ReasoningParser`
    interface so parser engines can be used as reasoning parsers in the
    existing serving code.

    Subclasses set `_parser_engine_cls` to the concrete
    `ParserEngine` class.
    """

    _parser_engine_cls: type[ParserEngine]
    engine_based_streaming: bool = True

    def __init__(self, tokenizer: TokenizerLike, *args, **kwargs) -> None:
        super().__init__(tokenizer, *args, **kwargs)
        self._parser_engine = self._parser_engine_cls(tokenizer, **kwargs)  # type: ignore[call-arg]
        self._parser_engine_kwargs = kwargs
        self._counting_parser_engine: ParserEngine | None = None
        self._counting_reasoning_reachable: bool | None = None
        # TODO: Remove once Responses finalization reuses accumulated streaming
        # parser results instead of reparsing the complete output.
        self._streaming_count_valid = False

    @contextmanager
    def _skip_tool_parsing(self) -> Generator[None]:
        saved = self._parser_engine.skip_tool_parsing
        self._parser_engine.skip_tool_parsing = True
        try:
            yield
        finally:
            self._parser_engine.skip_tool_parsing = saved

    def is_reasoning_end(self, input_ids: Sequence[int]) -> bool:
        return self._parser_engine.is_reasoning_end(input_ids)

    def find_reasoning_end(self, token_ids: Sequence[int]) -> ReasoningEnd | None:
        return self._parser_engine.find_reasoning_end(token_ids)

    def set_prompt_token_ids(self, prompt_token_ids: Sequence[int]) -> None:
        self._parser_engine.set_prompt_token_ids(prompt_token_ids)
        if self._counting_parser_engine is not None:
            self._counting_parser_engine.set_prompt_token_ids(prompt_token_ids)

    def adjust_initial_state_from_prompt(self, prompt_token_ids: Sequence[int]) -> None:
        self._parser_engine.adjust_initial_state_from_prompt(prompt_token_ids)

    def extract_content_ids(self, input_ids: list[int]) -> list[int]:
        return self._parser_engine.extract_content_ids(input_ids)

    def extract_reasoning(
        self,
        model_output: str,
        request: ChatCompletionRequest | ResponsesRequest,
    ) -> tuple[str | None, str | None]:
        self._streaming_count_valid = False
        with self._skip_tool_parsing():
            return self._parser_engine.extract_reasoning(model_output, request)

    def extract_reasoning_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
    ) -> DeltaMessage | None:
        self._streaming_count_valid = True
        with self._skip_tool_parsing():
            return self._parser_engine.extract_reasoning_streaming(
                previous_text,
                current_text,
                delta_text,
                previous_token_ids,
                current_token_ids,
                delta_token_ids,
            )

    @property
    def reasoning_start_str(self) -> str | None:
        return self._parser_engine.reasoning_start_str

    @property
    def reasoning_end_str(self) -> str | None:
        return self._parser_engine.reasoning_end_str

    @property
    def reasoning_end_token_ids(self) -> frozenset[int]:
        return self._parser_engine.reasoning_end_token_ids

    @property
    def implicit_reasoning_end_token_ids(self) -> frozenset[int]:
        return self._parser_engine.implicit_reasoning_end_token_ids

    def adjust_request(
        self,
        request: ChatCompletionRequest | ResponsesRequest,
    ) -> ChatCompletionRequest | ResponsesRequest:
        return self._parser_engine.adjust_request(request)

    def has_engine_confirmed_reasoning_end(self) -> bool:
        return self._parser_engine.reasoning_ended

    @property
    def opens_reasoning_in_content(self) -> bool:
        """Whether the grammar can open reasoning after content has started."""
        start = self._parser_engine.parser_engine_config.transitions.get(
            (ParserState.CONTENT, "THINK_START")
        )
        return start is not None and start.next_state is ParserState.REASONING

    def finish_streaming(self) -> DeltaMessage | None:
        with self._skip_tool_parsing():
            return self._parser_engine.finish_streaming()

    def get_streaming_fallback_content(
        self,
        text: str,
        request: ChatCompletionRequest | ResponsesRequest,
    ) -> str | None:
        return self._parser_engine.get_streaming_fallback_content(text, request)

    @staticmethod
    def _is_reasoning_reachable(engine: ParserEngine) -> bool:
        """Whether the streaming engine config can reach any state or
        transition emitting ``REASONING_CHUNK``."""
        config = engine.parser_engine_config
        emitting = {
            state
            for state, event in config.content_events.items()
            if event == EventType.REASONING_CHUNK
        }
        seen = {config.initial_state, ParserState.CONTENT}
        if not emitting.isdisjoint(seen):
            return True
        todo = list(seen)
        while todo:
            state = todo.pop()
            for (src, _terminal), transition in config.transitions.items():
                if src != state:
                    continue
                if EventType.REASONING_CHUNK in transition.events:
                    return True
                if transition.next_state not in seen:
                    if transition.next_state in emitting:
                        return True
                    seen.add(transition.next_state)
                    todo.append(transition.next_state)
        return False

    def count_reasoning_tokens(self, token_ids: Sequence[int]) -> int:
        if self._streaming_count_valid:
            return self._parser_engine.count_reasoning_tokens(token_ids)
        if not token_ids:
            return 0
        if self._counting_parser_engine is None:
            self._counting_parser_engine = self._parser_engine_cls(
                self.model_tokenizer, **self._parser_engine_kwargs
            )  # type: ignore[call-arg]
            self._counting_parser_engine._prompt_closes_reasoning = (
                self._parser_engine._prompt_closes_reasoning
            )
            self._counting_reasoning_reachable = None
        engine = self._counting_parser_engine
        from vllm.parser.engine.parser_engine import ParserEngine
        from vllm.parser.engine.streaming_parser_engine import StreamingParserEngine

        if type(engine)._single_pass_parse is not ParserEngine._single_pass_parse:
            engine._single_pass_parse(self.model_tokenizer.decode(token_ids), token_ids)
            return engine.count_reasoning_tokens(token_ids)
        can_short_circuit = (
            type(engine).count_reasoning_tokens is ParserEngine.count_reasoning_tokens
            and type(engine)._streaming_engine_cls is StreamingParserEngine
        )
        if can_short_circuit:
            if self._counting_reasoning_reachable is None:
                self._counting_reasoning_reachable = self._is_reasoning_reachable(
                    engine
                )
            if not self._counting_reasoning_reachable:
                return 0
        text = self.model_tokenizer.decode(token_ids)
        validator = engine._complete_tool_call_validator
        engine._reset()
        if validator is None or validator(text) is not False:
            # Run only reset/feed/finish; discard unused deltas and tool calls.
            engine._feed(text, token_ids)
            engine._engine.finish()
        return engine.count_reasoning_tokens(token_ids)


class ParserEngineToolAdapter(ToolParser):
    """Adapts a `ParserEngine` to the `ToolParser` interface.

    `extract_tool_calls` starts the parser engine in `CONTENT`
    state so it can parse reasoning-stripped content (i.e. the output of
    `ReasoningParser.extract_reasoning`).

    When no reasoning parser is configured at the serving layer, the
    owning `Parser` sets
    `skip_reasoning_parsing` so reasoning markup — plain content
    in that configuration — passes through verbatim instead of being
    consumed or reclassified by the engine. The engine honors the flag
    only for markers that are reasoning-exclusive in its config; a
    grammar like Inkling, whose block closer is shared with text and
    tool blocks, keeps parsing unchanged.

    Subclasses set `_parser_engine_cls` to the concrete
    `ParserEngine` class.
    """

    _parser_engine_cls: type[ParserEngine]
    engine_based_streaming: bool = True

    def __init__(
        self,
        tokenizer: TokenizerLike,
        tools: list[Tool] | None = None,
        **kwargs,
    ) -> None:
        super().__init__(tokenizer, tools)
        self._parser_engine = self._parser_engine_cls(tokenizer, tools, **kwargs)  # type: ignore[call-arg]

    @property
    def skip_reasoning_parsing(self) -> bool:
        return self._parser_engine.skip_reasoning_parsing

    @skip_reasoning_parsing.setter
    def skip_reasoning_parsing(self, value: bool) -> None:
        self._parser_engine.skip_reasoning_parsing = value

    def adjust_request(
        self,
        request: ChatCompletionRequest | ResponsesRequest,
    ) -> ChatCompletionRequest | ResponsesRequest:
        request = super().adjust_request(request)
        return self._parser_engine.adjust_request(request)

    def extract_tool_calls(
        self,
        model_output: str,
        request: ChatCompletionRequest,
    ) -> ExtractedToolCallInformation:
        return self._parser_engine.extract_tool_calls_from_content(
            model_output, request
        )

    def extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        request: ChatCompletionRequest,
    ) -> DeltaMessage | None:
        engine = self._parser_engine
        engine.initialize_streaming(initial_state=ParserState.CONTENT)
        return engine.extract_tool_calls_streaming(
            previous_text,
            current_text,
            delta_text,
            previous_token_ids,
            current_token_ids,
            delta_token_ids,
            request,
        )

    def finish_streaming(self) -> DeltaMessage | None:
        return self._parser_engine.finish_streaming()


def make_adapters(
    parser_engine_cls: type[ParserEngine],
) -> tuple[type[ParserEngineReasoningAdapter], type[ParserEngineToolAdapter]]:
    reasoning_adapter = type(
        f"{parser_engine_cls.__name__}ReasoningAdapter",
        (ParserEngineReasoningAdapter,),
        {"_parser_engine_cls": parser_engine_cls},
    )
    tool_adapter = type(
        f"{parser_engine_cls.__name__}ToolAdapter",
        (ParserEngineToolAdapter,),
        {"_parser_engine_cls": parser_engine_cls},
    )
    # Let the serving layer find the adapters and call adjust_request(),
    # which sets skip_special_tokens=False for the detokenizer.
    parser_engine_cls.reasoning_parser_cls = reasoning_adapter  # type: ignore[attr-defined]
    parser_engine_cls.tool_parser_cls = tool_adapter  # type: ignore[attr-defined]
    return reasoning_adapter, tool_adapter
