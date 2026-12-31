# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING

from vllm.entrypoints.generate.base.protocol import (
    DeltaMessage,
    FunctionCall,
)
from vllm.parser.abstract_parser import DelegatingParser
from vllm.reasoning.kimi_k3_reasoning_parser import (
    _RESPONSE_CLOSE,
    _RESPONSE_OPEN,
    _THINK_CLOSE,
    KimiK3ReasoningParser,
)

if TYPE_CHECKING:
    from vllm.entrypoints.openai.chat_completion.protocol import (
        ChatCompletionRequest,
    )
    from vllm.entrypoints.openai.responses.protocol import ResponsesRequest


class KimiK3Parser(DelegatingParser):
    """Compose the Kimi K3 reasoning and tool parsers for XTML output."""

    @staticmethod
    def _no_tools_declared(
        request: ChatCompletionRequest | ResponsesRequest,
    ) -> bool:
        return not getattr(request, "tools", None)

    def recover_structural_truncation(
        self,
        raw_text: str,
        *,
        include_reasoning: bool = True,
        output_token_ids: Sequence[int] = (),
        prompt_token_ids: Sequence[int] | None = None,
    ) -> DeltaMessage | None:
        """Recover genuine K3 XTML structural markers on length truncation.

        Invoked ONLY when generation ended with finish_reason=="length" and
        normal parsing emitted zero semantic output. Uses the parser's real
        channel state and token-ID exit verification so quoted markers inside
        hidden reasoning never leak into public content, and thinking-disabled
        requests never misclassify `<|open|>` as reasoning.
        """
        if not raw_text:
            return None

        norm = re.sub(r"\s+", "", raw_text)
        if not norm:
            return None

        think_open = "<|open|>think<|sep|>"
        think_close = "<|close|>think<|sep|>"
        empty_resp = "<|open|>response<|sep|><|close|>response<|sep|>"

        rp = self._reasoning_parser
        starts_in_public = (
            not isinstance(rp, KimiK3ReasoningParser)
            or not rp._thinking_enabled
            or (
                bool(prompt_token_ids)
                and rp.is_reasoning_end(list(prompt_token_ids))
            )
        )

        # 1. Request started directly in the public response channel (thinking
        #    disabled, no reasoning parser, or think already closed in prompt).
        if starts_in_public:
            if raw_text.lstrip().startswith("<|") and empty_resp.startswith(norm):
                return DeltaMessage(content=raw_text)
            return None

        # 2. Thinking is active: verify any exit to public content via token IDs
        #    so quoted markers in ordinary reasoning text fail closed.
        assert isinstance(rp, KimiK3ReasoningParser)
        if output_token_ids:
            idx, kind = rp._first_think_exit(output_token_ids)
            m_exit = (
                rp._exit_text_match(raw_text, output_token_ids, idx, kind)
                if kind != -1
                else None
            )
            if m_exit is None:
                # No structural token exited think -> never expose as content.
                if raw_text.lstrip().startswith("<|") and (
                    think_open.startswith(norm) or think_close.startswith(norm)
                ):
                    return (
                        DeltaMessage(reasoning=raw_text)
                        if include_reasoning
                        else None
                    )
                return None

            prefix_norm = re.sub(r"\s+", "", raw_text[: m_exit.start()])
            if kind == _THINK_CLOSE:
                tail = raw_text[m_exit.end() :]
                tail_norm = re.sub(r"\s+", "", tail)
                if not tail_norm:
                    if not prefix_norm or prefix_norm == think_open:
                        return (
                            DeltaMessage(reasoning=raw_text)
                            if include_reasoning
                            else None
                        )
                    return None
                if tail.lstrip().startswith("<|") and empty_resp.startswith(tail_norm):
                    return DeltaMessage(content=tail)
                return None

            if kind in (_RESPONSE_OPEN, _RESPONSE_CLOSE):
                tail = raw_text[m_exit.start() :]
                tail_norm = re.sub(r"\s+", "", tail)
                if (
                    (not prefix_norm or prefix_norm == think_open)
                    and tail.lstrip().startswith("<|")
                    and empty_resp.startswith(tail_norm)
                ):
                    return DeltaMessage(content=tail)
                return None
            return None

        # Fallback when token IDs were not supplied: only recover think markers
        # (fail closed for public content to protect hidden reasoning).
        if raw_text.lstrip().startswith("<|") and (
            think_open.startswith(norm) or think_close.startswith(norm)
        ):
            return DeltaMessage(reasoning=raw_text) if include_reasoning else None
        return None

    # TODO: Switch Kimi K3 to the parser engine once its XTML reasoning/tool
    # path is covered there.
    def parse(
        self,
        model_output: str,
        request: ChatCompletionRequest | ResponsesRequest,
        enable_auto_tools: bool = False,
        model_output_token_ids: Sequence[int] = (),
    ) -> tuple[str | None, str | None, list[FunctionCall] | None]:
        reasoning_parser = self._reasoning_parser
        if not isinstance(reasoning_parser, KimiK3ReasoningParser):
            return super().parse(
                model_output, request, enable_auto_tools, model_output_token_ids
            )
        # Channel markers are structural only as special tokens; pass the ids
        # so reasoning that quotes one as text is not split there.
        self._initialize_history_tool_call_cnt(request)
        reasoning, content = reasoning_parser.extract_reasoning(
            model_output, request, model_output_token_ids
        )
        tool_calls, content = self._extract_tool_calls(
            content, request, enable_auto_tools
        )
        return reasoning, content, tool_calls

    def _extract_tool_calls(
        self,
        content: str | None,
        request: ChatCompletionRequest | ResponsesRequest,
        enable_auto_tools: bool = False,
    ) -> tuple[list[FunctionCall] | None, str | None]:
        if self._tool_parser is None or not enable_auto_tools:
            return super()._extract_tool_calls(content, request, enable_auto_tools)

        if self._no_tools_declared(request):
            # Bypass tool extraction completely when no tools were declared so
            # XTML tool text is preserved in content rather than discarded.
            # Upstream extract_reasoning already ran _strip_content_wrapper with
            # full response-boundary context.
            return [], content

        tool_call_info = self.extract_tool_calls(content or "", request=request)
        if request.tool_choice == "none":
            return [], tool_call_info.content
        if not tool_call_info.tools_called:
            return None, tool_call_info.content

        tool_calls = [
            FunctionCall(
                id=tool_call.id,
                name=tool_call.function.name,
                arguments=tool_call.function.arguments,
            )
            for tool_call in tool_call_info.tool_calls
        ]
        parsed_content = tool_call_info.content
        if parsed_content and parsed_content.strip() == "":
            parsed_content = None
        return tool_calls, parsed_content

    def _extract_tool_calls_streaming(
        self,
        previous_text: str,
        current_text: str,
        delta_text: str,
        previous_token_ids: Sequence[int],
        current_token_ids: Sequence[int],
        delta_token_ids: Sequence[int],
        request: ChatCompletionRequest | ResponsesRequest,
        tool_call_idx: int | None = None,
        tool_call_id_type: str = "random",
        function_name_returned: bool = False,
    ) -> tuple[DeltaMessage | None, bool]:
        if self._no_tools_declared(request):
            # No tools declared: bypass tool extraction and pass reasoning-filtered
            # delta through as content (response/message wrappers are stripped in
            # parse_delta).
            return (DeltaMessage(content=delta_text) if delta_text else None), False

        if request.tool_choice != "none":
            return super()._extract_tool_calls_streaming(
                previous_text,
                current_text,
                delta_text,
                previous_token_ids,
                current_token_ids,
                delta_token_ids,
                request,
                tool_call_idx=tool_call_idx,
                tool_call_id_type=tool_call_id_type,
                function_name_returned=function_name_returned,
            )

        # Tools declared with explicit tool_choice=="none": keep upstream behavior
        # of stripping XTML tool blocks while suppressing tool_calls.
        delta_message = self.extract_tool_calls_streaming(
            previous_text,
            current_text,
            delta_text,
            previous_token_ids,
            current_token_ids,
            delta_token_ids,
            request,
        )
        if delta_message is not None:
            delta_message.tool_calls = []
        return delta_message, False

    def _is_reasoning_end_streaming(
        self, input_ids: list[int], delta_ids: list[int]
    ) -> bool:
        if isinstance(self._reasoning_parser, KimiK3ReasoningParser):
            # Not from the ids: with stop strings they arrive before the text.
            return self._reasoning_parser.content_started
        return super()._is_reasoning_end_streaming(input_ids, delta_ids)

    def parse_delta(
        self,
        delta_text: str,
        delta_token_ids: list[int],
        request: ChatCompletionRequest | ResponsesRequest,
        prompt_token_ids: list[int] | None = None,
        *,
        finished: bool,
    ) -> DeltaMessage | None:
        state = self._stream_state
        previous_content = state.previous_text if state.reasoning_ended else ""
        delta_message = super().parse_delta(
            delta_text,
            delta_token_ids,
            request,
            prompt_token_ids,
            finished=finished,
        )

        # If tools are enabled and stream reached EOF in public (post-reasoning) region,
        # finalize any uncommitted buffered tool syntax or partial tag text.
        if (
            finished
            and self._tool_parser is not None
            and not self._no_tools_declared(request)
            and request.tool_choice != "none"
            and state.reasoning_ended
            and hasattr(self._tool_parser, "finalize_streaming")
        ):
            finalized = self._tool_parser.finalize_streaming(
                current_text=state.previous_text,
                request=request,
            )
            if finalized is not None:
                if delta_message is None:
                    delta_message = finalized
                elif finalized.content:
                    delta_message.content = (
                        (delta_message.content or "") + finalized.content
                    )

        tools_inactive = self._tool_parser is None or self._no_tools_declared(request)
        if (
            not tools_inactive
            or not isinstance(self._reasoning_parser, KimiK3ReasoningParser)
            or not state.reasoning_ended
            or (delta_message is None and not finished)
        ):
            return delta_message

        stripped = self._reasoning_parser.strip_content_streaming(
            previous_text=previous_content,
            current_text=state.previous_text,
            finished=finished,
            preserve_trailing=self._no_tools_declared(request),
        )
        content_out = stripped.content if stripped is not None else None
        if delta_message is None:
            return DeltaMessage(content=content_out) if content_out else None
        delta_message.content = content_out
        if (
            delta_message.role is None
            and delta_message.content is None
            and delta_message.reasoning is None
            and not delta_message.tool_calls
        ):
            return None
        return delta_message
