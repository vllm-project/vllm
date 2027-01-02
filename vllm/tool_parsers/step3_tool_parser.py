# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from collections.abc import Sequence
from typing import Any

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
from vllm.tokenizers import TokenizerLike
from vllm.tool_parsers.abstract_tool_parser import (
    Tool,
    ToolParser,
)
from vllm.tool_parsers.utils import (
    coerce_to_schema_type,
    extract_types_from_schema,
)
from vllm.utils import random_uuid


class Step3ToolParser(ToolParser):
    """Tool parser for a model that uses a specific XML-like format for tool calls.
    This version uses a robust, stateful, cursor-based streaming parser and
    consolidates tool arguments into a single message.
    """

    TOOL_CALLS_BEGIN = "<｜tool_calls_begin｜>"
    TOOL_CALLS_END = "<｜tool_calls_end｜>"
    TOOL_CALL_BEGIN = "<｜tool_call_begin｜>"
    TOOL_CALL_END = "<｜tool_call_end｜>"
    TOOL_SEP = "<｜tool_sep｜>"
    SPECIAL_TOKENS = [TOOL_CALLS_BEGIN, TOOL_CALLS_END, TOOL_CALL_BEGIN, TOOL_CALL_END]
    _INVOKE_OPEN_RE = re.compile(r'<steptml:invoke name="[^"]+">')
    _INVOKE_CLOSE = "</steptml:invoke>"
    _PARAM_OPEN_RE = re.compile(r'<steptml:parameter name="[^"]+">')
    _PARAM_CLOSE = "</steptml:parameter>"

    @classmethod
    def _find_outside_parameter(
        cls, text: str, marker: str, *, final: bool = True
    ) -> int:
        """Return first ``marker`` index outside a closed ``<steptml:parameter>``."""
        idx = 0
        while idx <= len(text):
            marker_pos = text.find(marker, idx)
            if marker_pos == -1:
                return -1
            open_match = cls._PARAM_OPEN_RE.search(text, idx)
            if open_match is None or marker_pos < open_match.start():
                return marker_pos

            param_body = open_match.end()
            close_pos = text.find(cls._PARAM_CLOSE, param_body)
            next_param = cls._PARAM_OPEN_RE.search(text, param_body)
            next_invoke = cls._INVOKE_OPEN_RE.search(text, param_body)
            reopen_pos = -1
            for match in (next_param, next_invoke):
                if match is not None and (
                    reopen_pos == -1 or match.start() < reopen_pos
                ):
                    reopen_pos = match.start()

            # If a sibling parameter or another invoke opens before any
            # </steptml:parameter>, the current parameter forgot its closing tag.
            if reopen_pos != -1 and (close_pos == -1 or reopen_pos < close_pos):
                if marker_pos < reopen_pos:
                    return marker_pos
                idx = reopen_pos
                continue

            if close_pos == -1:
                if final:
                    return marker_pos
                unclosed_span = text[param_body:marker_pos]
                after = text[marker_pos + len(marker) :].lstrip()
                if unclosed_span.rstrip().endswith(cls._INVOKE_CLOSE):
                    if after.startswith(
                        (cls.TOOL_CALL_BEGIN, cls.TOOL_CALLS_END, cls.TOOL_SEP)
                    ):
                        return marker_pos
                elif (
                    cls.TOOL_CALLS_BEGIN not in unclosed_span
                    and cls.TOOL_CALL_BEGIN not in unclosed_span
                ):
                    next_call = after
                    if next_call.startswith(cls.TOOL_SEP):
                        next_call = next_call[len(cls.TOOL_SEP) :].lstrip()
                    if next_call.startswith(cls.TOOL_CALL_BEGIN):
                        after_begin = next_call[len(cls.TOOL_CALL_BEGIN) :].lstrip()
                        if after_begin.startswith(f"function{cls.TOOL_SEP}"):
                            return marker_pos
                return -1

            idx = close_pos + len(cls._PARAM_CLOSE)
        return -1

    @classmethod
    def _split_outside_parameter(cls, text: str, marker: str) -> list[str]:
        """Split ``text`` on ``marker`` outside closed ``<steptml:parameter>``."""
        parts: list[str] = []
        remaining = text
        while True:
            pos = cls._find_outside_parameter(remaining, marker, final=True)
            if pos == -1:
                parts.append(remaining)
                break
            parts.append(remaining[:pos])
            remaining = remaining[pos + len(marker) :]
        return parts

    def __init__(self, tokenizer: TokenizerLike, tools: list[Tool] | None = None):
        super().__init__(tokenizer, tools)
        self.position = 0
        # Explicit state flags for robust streaming
        self.tool_block_started = False
        self.tool_block_finished = False

    def adjust_request(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> ChatCompletionRequest | ResponsesRequest:
        request = super().adjust_request(request)
        if request.tools and request.tool_choice != "none":
            request.skip_special_tokens = False
        return request

    @staticmethod
    def _parse_steptml_invoke(
        action_text: str,
    ) -> tuple[str | None, dict[str, str] | None]:
        func_name_match = re.search(r'<steptml:invoke name="([^"]+)">', action_text)
        if not func_name_match:
            return None, None
        func_name = func_name_match.group(1)

        params: dict[str, str] = {}
        param_matches = re.findall(
            r'<steptml:parameter name="([^"]+)">(.*?)</steptml:parameter>',
            action_text,
            re.DOTALL,
        )
        for name, value in param_matches:
            params[name] = value.strip()
        return func_name, params

    def _cast_arguments(
        self,
        func_name: str,
        params: dict[str, Any],
    ) -> dict[str, Any]:
        for tool in self.tools or []:
            if tool.function.name == func_name:
                schema = tool.function.parameters or {}
                properties = schema.get("properties", {})
                for key, value in params.items():
                    if not isinstance(value, str):
                        continue
                    # Resolve `type` lists and anyOf/oneOf/allOf, so nullable
                    # params such as Optional[int] are coerced like plain ones.
                    params[key] = coerce_to_schema_type(
                        value.strip(),
                        extract_types_from_schema(properties.get(key)),
                    )
                break
        return params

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
        # The main loop processes the stream from the last known position.
        while True:
            if self.position >= len(current_text):
                return None  # We've processed the entire stream.

            unprocessed_text = current_text[self.position :]

            # STATE: After all tools are done, all subsequent text is content.
            if self.tool_block_finished:
                self.position = len(current_text)
                return DeltaMessage(content=unprocessed_text)

            # STATE: Before the tool block has started.
            if not self.tool_block_started:
                if unprocessed_text.startswith(self.TOOL_CALLS_BEGIN):
                    self.position += len(self.TOOL_CALLS_BEGIN)
                    self.tool_block_started = True
                    continue  # Token consumed, re-loop.

                start_pos = unprocessed_text.find(self.TOOL_CALLS_BEGIN)
                if start_pos == -1:
                    if (
                        self.TOOL_CALLS_BEGIN.startswith(unprocessed_text.strip())
                        and unprocessed_text
                    ):
                        return None  # It's a prefix, wait.
                    self.position = len(current_text)
                    return DeltaMessage(content=unprocessed_text)
                else:
                    content = unprocessed_text[:start_pos]
                    self.position += len(content)
                    return DeltaMessage(content=content)

            # STATE: Inside the main tool block.
            offset = len(unprocessed_text) - len(unprocessed_text.lstrip())
            unprocessed_text = unprocessed_text.lstrip()
            self.position += offset

            if unprocessed_text.startswith(self.TOOL_CALLS_END):
                self.position += len(self.TOOL_CALLS_END)
                self.tool_block_finished = True
                self.current_tool_id = -1
                continue

            # Check if we are between tool calls.
            tool_finished = self.current_tool_id != -1 and self.prev_tool_call_arr[
                self.current_tool_id
            ].get("finished")
            if self.current_tool_id == -1 or tool_finished:
                if unprocessed_text.startswith(self.TOOL_CALL_BEGIN):
                    self.position += len(self.TOOL_CALL_BEGIN)
                    if self.current_tool_id == -1:
                        self.current_tool_id = 0
                    else:
                        self.current_tool_id += 1
                    self.current_tool_name_sent = False
                    while len(self.prev_tool_call_arr) <= self.current_tool_id:
                        self.prev_tool_call_arr.append({})
                    while len(self.streamed_args_for_tool) <= self.current_tool_id:
                        self.streamed_args_for_tool.append("")
                    self.streamed_args_for_tool[self.current_tool_id] = ""
                    self.prev_tool_call_arr[self.current_tool_id] = {
                        "finished": False,
                        "arguments": {},
                    }
                    continue

                if self.TOOL_CALL_BEGIN.startswith(unprocessed_text):
                    return None

            # STATE: Parsing an active tool call.
            if self.current_tool_id != -1 and not self.prev_tool_call_arr[
                self.current_tool_id
            ].get("finished", False):
                end_tool_pos = self._find_outside_parameter(
                    unprocessed_text, self.TOOL_CALL_END, final=False
                )
                if end_tool_pos == -1:
                    tool_body = unprocessed_text
                else:
                    tool_body = unprocessed_text[:end_tool_pos]

                if end_tool_pos == -1 and self.TOOL_CALL_END.startswith(tool_body):
                    return None

                function_name, arguments = self._parse_steptml_invoke(tool_body)
                if not function_name:
                    return None

                cast_args = self._cast_arguments(
                    function_name,
                    dict(arguments or {}),
                )
                tool_call_arr = {
                    "name": function_name,
                    "parameters": arguments or {},
                    "arguments": cast_args,
                }

                # Send the function name as soon as it's parsed.
                if not self.current_tool_name_sent:
                    self.current_tool_name_sent = True
                    self.prev_tool_call_arr[self.current_tool_id].update(tool_call_arr)
                    return DeltaMessage(
                        tool_calls=[
                            DeltaToolCall(
                                index=self.current_tool_id,
                                type="function",
                                id=f"chatcmpl-tool-{random_uuid()}",
                                function=DeltaFunctionCall(name=function_name),
                            )
                        ]
                    )

                # Update our internal state with the latest parsed arguments.
                self.prev_tool_call_arr[self.current_tool_id].update(  # noqa: E501
                    tool_call_arr
                )

                # Only send arguments when the tool call is complete.
                if end_tool_pos != -1:
                    self.position += end_tool_pos + len(self.TOOL_CALL_END)
                    self.prev_tool_call_arr[self.current_tool_id]["finished"] = True

                    final_args = tool_call_arr["arguments"]
                    if final_args:
                        final_args_json = json.dumps(final_args, ensure_ascii=False)
                        self.streamed_args_for_tool[self.current_tool_id] = (
                            final_args_json
                        )
                        return DeltaMessage(
                            tool_calls=[
                                DeltaToolCall(
                                    index=self.current_tool_id,
                                    function=DeltaFunctionCall(
                                        arguments=final_args_json
                                    ),
                                )
                            ]
                        )

                # If tool is not finished, return None to wait for more tokens.
                return None

            return None

    def extract_tool_calls(
        self,
        model_output: str,
        request: ChatCompletionRequest,
    ) -> ExtractedToolCallInformation:
        if self.TOOL_CALLS_BEGIN not in model_output:
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )

        pre_text, rest = model_output.split(self.TOOL_CALLS_BEGIN, 1)
        end_calls_pos = self._find_outside_parameter(rest, self.TOOL_CALLS_END)
        if end_calls_pos == -1:
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )

        tool_block = rest[:end_calls_pos]
        post_text = rest[end_calls_pos + len(self.TOOL_CALLS_END) :]
        content = (pre_text + post_text).strip()

        tool_calls: list[ToolCall] = []
        call_parts = self._split_outside_parameter(tool_block, self.TOOL_CALL_BEGIN)

        for part in call_parts:
            end_call_pos = self._find_outside_parameter(part, self.TOOL_CALL_END)
            if not part or end_call_pos == -1:
                continue

            call_content = part[:end_call_pos]
            if self.TOOL_SEP not in call_content:
                continue

            type_part, invoke_part = call_content.split(self.TOOL_SEP, 1)
            if type_part.strip() != "function":
                continue

            function_name, params_dict = self._parse_steptml_invoke(invoke_part)

            if function_name and params_dict is not None:
                params_dict = self._cast_arguments(function_name, params_dict)
                params_str = json.dumps(params_dict, ensure_ascii=False)
                tool_calls.append(
                    ToolCall(
                        function=FunctionCall(name=function_name, arguments=params_str)
                    )
                )
        if tool_calls:
            return ExtractedToolCallInformation(
                tools_called=True,
                tool_calls=tool_calls,
                content=content if content else None,
            )
        return ExtractedToolCallInformation(
            tools_called=False, tool_calls=[], content=model_output
        )
