# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from collections.abc import Sequence
from json import JSONDecoder

import regex as re
from partial_json_parser.core.options import Allow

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
from vllm.logger import init_logger
from vllm.parser.utils import scan_json_object_end
from vllm.renderers.chat_utils import make_tool_call_id
from vllm.tokenizers import TokenizerLike
from vllm.tool_parsers.abstract_tool_parser import (
    Tool,
    ToolParser,
)
from vllm.tool_parsers.utils import find_common_prefix, partial_json_loads

logger = init_logger(__name__)


class Granite20bFCToolParser(ToolParser):
    """Tool call parser for the granite-20b-functioncalling model intended
    for use with the examples/tool_chat_template_granite20b_fc.jinja
    template.

    Used when --enable-auto-tool-choice --tool-call-parser granite-20-fc
    are all set
    """

    engine_based_streaming = True

    def __init__(self, tokenizer: TokenizerLike, tools: list[Tool] | None = None):
        super().__init__(tokenizer, tools)

        self.bot_token = "<function_call>"
        self._buffer = ""
        self.tool_start_token = self.bot_token
        self.tool_call_regex = re.compile(r"<function_call>\s*")

    def extract_tool_calls(
        self, model_output: str, request: ChatCompletionRequest
    ) -> ExtractedToolCallInformation:
        if self.tool_start_token not in model_output:
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )

        dec = JSONDecoder()
        try:
            matches = list(self.tool_call_regex.finditer(model_output))
            logger.debug("Found %d tool call matches", len(matches))

            raw_function_calls = []

            for i, match in enumerate(matches):
                # position after the <function_call> tag
                start_of_json = match.end()
                # end_index == the start of the next function call
                # (if exists)
                next_function_call_start = (
                    matches[i + 1].start() if i + 1 < len(matches) else None
                )

                raw_function_calls.append(
                    dec.raw_decode(
                        model_output[start_of_json:next_function_call_start]
                    )[0]
                )

            logger.debug("Extracted %d tool calls", len(raw_function_calls))
            tool_calls = [
                ToolCall(
                    type="function",
                    function=FunctionCall(
                        name=function_call["name"],
                        # function call args are JSON but as a string
                        arguments=json.dumps(
                            function_call["arguments"], ensure_ascii=False
                        ),
                    ),
                )
                for function_call in raw_function_calls
            ]

            content = model_output[: model_output.find(self.bot_token)]
            return ExtractedToolCallInformation(
                tools_called=True,
                tool_calls=tool_calls,
                content=content if content else None,
            )

        except Exception as e:
            logger.error("Error in extracting tool call from response %s", e)
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )

    def finish_streaming(self) -> DeltaMessage | None:
        remaining, self._buffer = self._buffer, ""
        if remaining and not self.current_tool_name_sent:
            return DeltaMessage(content=remaining)
        return None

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
        if request is not None and request.tool_choice == "none":
            return DeltaMessage(content=delta_text)

        self._buffer += delta_text
        content = ""
        calls = []
        while self._buffer:
            marker = re.search(r"<function_call>\s*(?=\{)", self._buffer, partial=True)
            assert marker is not None
            prefix = self._buffer[: marker.start()]
            if self.current_tool_id < 0 or prefix.strip():
                content += prefix
            self._buffer = self._buffer[marker.start() :]
            if marker.partial:
                break

            start = len(marker.group())
            try:
                obj, end = self._parse_call(start)
            except (ValueError, IndexError, AssertionError, RecursionError):
                end = scan_json_object_end(self._buffer, start)
                if end is None:
                    break
                if not self.current_tool_name_sent:
                    content += self._buffer[:end]
                self.current_tool_name_sent = False
                self._buffer = self._buffer[end:]
                continue

            name = obj.get("name")
            args = obj.get("arguments")
            if not isinstance(name, str) or not name or not isinstance(args, dict):
                if end is None:
                    break
                content += self._buffer[:end]
            elif end is not None or args:
                delta = self._tool_delta(obj, complete=end is not None)
                if delta:
                    calls.append(delta)
            if end is None:
                break
            self._buffer = self._buffer[end:]

        if content or calls:
            return DeltaMessage(content=content or None, tool_calls=calls)
        return None

    def _parse_call(self, start: int) -> tuple[dict, int | None]:
        try:
            return JSONDecoder().raw_decode(self._buffer, start)
        except json.JSONDecodeError:
            pass

        body = self._buffer[start:]
        call, _ = partial_json_loads(body, Allow.ALL)
        if not self.current_tool_name_sent and call.get("arguments"):
            # Never emit a partial name if arguments come first.
            header, _ = partial_json_loads(body, Allow.ALL & ~Allow.STR)
            call["name"] = header.get("name")
        return call, None

    def _tool_delta(self, call: dict, *, complete: bool) -> DeltaToolCall | None:
        first = not self.current_tool_name_sent
        if first:
            self.current_tool_id += 1
            self.prev_tool_call_arr.append(call)
            self.streamed_args_for_tool.append("")

        index = self.current_tool_id
        args = json.dumps(call["arguments"], ensure_ascii=False)
        if not complete:
            previous = self.prev_tool_call_arr[index]["arguments"]
            if previous == call["arguments"]:
                args = ""
            else:
                args = find_common_prefix(
                    json.dumps(previous, ensure_ascii=False), args
                )

        diff = args[len(self.streamed_args_for_tool[index]) :]
        self.prev_tool_call_arr[index] = call
        self.streamed_args_for_tool[index] += diff
        self.current_tool_name_sent = not complete
        if not first and not diff:
            return None
        return DeltaToolCall(
            index=index,
            id=make_tool_call_id() if first else None,
            type="function" if first else None,
            function=DeltaFunctionCall(
                name=call["name"] if first else None, arguments=diff or None
            ),
        )
