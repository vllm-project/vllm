# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from collections.abc import Sequence

import regex as re

from vllm.entrypoints.generate.base.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.renderers.chat_utils import make_tool_call_id
from vllm.tokenizers import TokenizerLike
from vllm.tool_parsers.abstract_tool_parser import Tool, ToolParser

REGEX_FUNCTION_CALL = re.compile(
    r"(?:function call<\|role_sep\|>\n|<\|function_call\|>)(.*)",
    re.DOTALL,
)

REGEX_CONTENT_PATTERN = re.compile(
    r"^(.*?)(?:<\|message_sep\|>|<\|function_call\|>)",
    re.DOTALL,
)

NAME_REGEX = re.compile(
    r'"name"\s*:\s*"([^"]*)"',
    re.DOTALL,
)

ARGS_REGEX = re.compile(
    r'"arguments"\s*:\s*(.*)',
    re.DOTALL,
)

_BRACKET_STOP_MARKERS = ("<|message_sep|>", "<|function_call|>")
_FUNCTION_CALL_MARKER = "function call<|role_sep|>\n"
_CONTENT_STOP_MARKERS = (*_BRACKET_STOP_MARKERS, _FUNCTION_CALL_MARKER)
_MIN_INLINE_FUNC_PREFIX_LEN = len("function call")


def _longest_trailing_marker_prefix(text: str, at_start: bool) -> int:
    """Return length of trailing suffix of `text` that could start a stop marker."""
    hold = 0
    for marker in _BRACKET_STOP_MARKERS:
        max_k = min(len(text), len(marker) - 1)
        for k in range(max_k, 0, -1):
            if marker.startswith(text[-k:]):
                hold = max(hold, k)
                break

    min_k = (
        1
        if at_start and _FUNCTION_CALL_MARKER.startswith(text)
        else _MIN_INLINE_FUNC_PREFIX_LEN
    )
    max_k = min(len(text), len(_FUNCTION_CALL_MARKER) - 1)
    for k in range(max_k, min_k - 1, -1):
        if _FUNCTION_CALL_MARKER.startswith(text[-k:]):
            hold = max(hold, k)
            break
    return hold


class GigaChat3ToolParser(ToolParser):
    engine_based_streaming: bool = True

    def __init__(self, tokenizer: TokenizerLike, tools: list[Tool] | None = None):
        super().__init__(tokenizer, tools)
        self.tool_started: bool = False
        self.tool_name_sent: bool = False
        self.tool_id: str | None = None
        self.prev_tool_call_arr: list[dict] = []
        self.end_content: bool = False
        self.content_pos: int = 0
        self._stream_buffer: str = ""
        self.streamed_args_for_tool: list[str] = []

    def _record_streamed_args(self, cur_args: str) -> None:
        self.prev_tool_call_arr[0]["arguments_str"] = cur_args
        try:
            self.prev_tool_call_arr[0]["arguments"] = json.loads(cur_args, strict=False)
        except json.JSONDecodeError:
            self.prev_tool_call_arr[0]["arguments"] = {}
        if not self.streamed_args_for_tool:
            self.streamed_args_for_tool.append("")
        self.streamed_args_for_tool[0] = cur_args

    def adjust_request(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> ChatCompletionRequest | ResponsesRequest:
        request = super().adjust_request(request)
        if request.tools and request.tool_choice != "none":
            request.skip_special_tokens = False
        return request

    def extract_tool_calls(
        self,
        model_output: str,
        request: ChatCompletionRequest,
    ) -> ExtractedToolCallInformation:
        function_call = None
        content = None
        if model_output.rstrip().endswith("</s>"):
            model_output = model_output[: model_output.rfind("</s>")]
        m_func = REGEX_FUNCTION_CALL.search(model_output)
        if m_func:
            try:
                function_call = json.loads(m_func.group(1), strict=False)
                if (
                    isinstance(function_call, dict)
                    and "name" in function_call
                    and "arguments" in function_call
                ):
                    if not isinstance(function_call["arguments"], dict):
                        function_call = None
                else:
                    function_call = None
            except json.JSONDecodeError:
                return ExtractedToolCallInformation(
                    tools_called=False,
                    tool_calls=[],
                    content=model_output,
                )
        m_content = REGEX_CONTENT_PATTERN.search(model_output)
        content = m_content.group(1) if m_content else model_output
        if not function_call:
            return ExtractedToolCallInformation(
                tools_called=False,
                tool_calls=[],
                content=content if content else None,
            )
        name = function_call["name"]
        args = function_call["arguments"]
        if not isinstance(args, str):
            args = json.dumps(function_call["arguments"], ensure_ascii=False)
        return ExtractedToolCallInformation(
            tools_called=True,
            tool_calls=[
                ToolCall(
                    type="function",
                    function=FunctionCall(
                        name=name,
                        arguments=args,
                    ),
                )
            ],
            content=content if content else None,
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
        content: str | None = None
        func_name = None
        cur_args = None

        if delta_text:
            self._stream_buffer += delta_text
        elif len(current_text) > len(self._stream_buffer):
            self._stream_buffer = current_text
        text = self._stream_buffer

        if not self.end_content:
            unemitted = text[self.content_pos :]
            stop_positions = [
                idx
                for marker in _CONTENT_STOP_MARKERS
                if (idx := unemitted.find(marker)) != -1
            ]
            if stop_positions:
                stop_idx = min(stop_positions)
                if stop_idx > 0:
                    content = unemitted[:stop_idx]
                    self.content_pos += stop_idx
                self.end_content = True
            else:
                hold = _longest_trailing_marker_prefix(
                    unemitted, at_start=(self.content_pos == 0)
                )
                emit_len = len(unemitted) - hold
                if emit_len > 0:
                    content = unemitted[:emit_len]
                    self.content_pos += emit_len

        m_func = REGEX_FUNCTION_CALL.search(text)
        if m_func:
            self.tool_started = True
        if not m_func:
            return DeltaMessage(content=content) if content else None

        json_tail = m_func.group(1).strip()
        name_match = NAME_REGEX.search(json_tail)
        if name_match:
            func_name = name_match.group(1)
        args_match = ARGS_REGEX.search(json_tail)
        if args_match:
            cur_args = args_match.group(1).strip()
            if cur_args.endswith("</s>"):
                cur_args = cur_args[: -len("</s>")].rstrip()
            if cur_args.endswith("}"):  # last '}' end of json
                try:
                    candidate = cur_args[:-1].strip()
                    json.loads(candidate, strict=False)
                    cur_args = candidate
                except json.JSONDecodeError:
                    pass
        if not self.prev_tool_call_arr:
            self.prev_tool_call_arr.append({})
        if not self.tool_name_sent:
            if not func_name:
                return DeltaMessage(content=content) if content else None
            self.tool_name_sent = True
            self.tool_id = make_tool_call_id()
            self.prev_tool_call_arr[0]["name"] = func_name
            initial_args: str | None = None
            if cur_args:
                initial_args = cur_args
                self._record_streamed_args(cur_args)
            return DeltaMessage(
                content=content,
                tool_calls=[
                    DeltaToolCall(
                        index=0,
                        id=self.tool_id,
                        type="function",
                        function=DeltaFunctionCall(
                            name=func_name,
                            arguments=initial_args,
                        ).model_dump(exclude_none=True),
                    )
                ],
            )
        if cur_args is None:
            return DeltaMessage(content=content) if content else None
        prev_args = self.prev_tool_call_arr[0].get("arguments_str", "")
        if not prev_args:
            delta_args = cur_args
        elif cur_args.startswith(prev_args):
            delta_args = cur_args[len(prev_args) :]
        else:
            return DeltaMessage(content=content) if content else None
        if not delta_args:
            return DeltaMessage(content=content) if content else None
        self._record_streamed_args(cur_args)
        return DeltaMessage(
            content=content,
            tool_calls=[
                DeltaToolCall(
                    index=0,
                    function=DeltaFunctionCall(
                        arguments=delta_args,
                    ).model_dump(exclude_none=True),
                )
            ],
        )

    def finish_streaming(self) -> DeltaMessage | None:
        if self.end_content or self.content_pos >= len(self._stream_buffer):
            return None
        remaining = self._stream_buffer[self.content_pos :]
        self.content_pos = len(self._stream_buffer)
        self.end_content = True
        return DeltaMessage(content=remaining) if remaining else None
