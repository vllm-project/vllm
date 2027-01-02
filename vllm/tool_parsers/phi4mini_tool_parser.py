# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from collections.abc import Sequence
from typing import Any

import partial_json_parser
import regex as re
from partial_json_parser.core.options import Allow
from transformers import PreTrainedTokenizerBase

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
from vllm.renderers.chat_utils import make_tool_call_id
from vllm.tool_parsers.abstract_tool_parser import (
    Tool,
    ToolParser,
)
from vllm.tool_parsers.utils import (
    find_common_prefix,
    is_complete_json,
    partial_json_loads,
)

logger = init_logger(__name__)


class Phi4MiniJsonToolParser(ToolParser):
    """Tool call parser for phi-4-mini models intended for use with the
    examples/tool_chat_template_llama.jinja template.

    Used when --enable-auto-tool-choice --tool-call-parser phi4_mini_json
    are all set
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        tools: list[Tool] | None = None,
    ) -> None:
        super().__init__(tokenizer, tools)

        # initialize properties used for state when parsing tool calls in
        # streaming mode
        self.prev_tool_call_arr: list[dict[str, Any]] = []
        self.current_tool_id: int = -1
        self.streamed_args_for_tool: list[
            str
        ] = []  # map what has been streamed for each tool so far to a list
        self.bot_token: str = "functools"
        self.tool_calls_start_token: str = self.bot_token + "["
        # Number of characters of the streamed text already sent as content.
        self._content_sent_len: int = 0
        # Tail of the text that may still turn into the marker.
        self._held_content: str = ""

    def extract_tool_calls(
        self, model_output: str, request: ChatCompletionRequest
    ) -> ExtractedToolCallInformation:
        """Extract the tool calls from a complete model response."""
        logger.debug("Model output: %s", model_output)

        pattern = r"functools\[(.*?)\]"
        matches = re.search(pattern, model_output, re.DOTALL)

        if not matches:
            logger.debug("No function calls found")
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )

        try:
            function_call_arr: list[dict[str, Any]] = []
            try:
                json_content = "[" + matches.group(1) + "]"

                function_call_arr = json.loads(json_content)
                logger.debug(
                    "Successfully extracted %d function calls", len(function_call_arr)
                )
            except json.JSONDecodeError as e:
                logger.error(
                    "Failed to parse function calls from model output. Error: %s",
                    str(e),
                )

            tool_calls: list[ToolCall] = [
                ToolCall(
                    id=make_tool_call_id(),
                    type="function",
                    function=FunctionCall(
                        name=raw_function_call["name"],
                        # function call args are JSON but as a string
                        arguments=json.dumps(
                            raw_function_call["arguments"]
                            if "arguments" in raw_function_call
                            else raw_function_call["parameters"],
                            ensure_ascii=False,
                        ),
                    ),
                )
                for raw_function_call in function_call_arr
            ]

            # get any content before the tool call
            ret = ExtractedToolCallInformation(
                tools_called=True, tool_calls=tool_calls, content=None
            )
            return ret

        except Exception:
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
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
        if not previous_text:
            self._reset_streaming_state()

        start = current_text.find(self.tool_calls_start_token)
        if start == -1:
            content = self._next_content(current_text, hold_partial_marker=True)
            return DeltaMessage(content=content) if content else None

        content = self._next_content(current_text[:start], hold_partial_marker=False)
        tool_calls = self._next_tool_calls(current_text[start + len(self.bot_token) :])
        if not content and not tool_calls:
            return None
        return DeltaMessage(content=content or None, tool_calls=tool_calls)

    def _reset_streaming_state(self) -> None:
        self.prev_tool_call_arr = []
        self.current_tool_id = -1
        self.streamed_args_for_tool = []
        self._content_sent_len = 0
        self._held_content = ""

    def _next_content(self, text: str, *, hold_partial_marker: bool) -> str:
        """Return the text not yet sent as content.

        The marker is several tokens long, so a tail that could still grow into
        the marker is held back until the next delta shows what it is.
        """
        end = len(text)
        if hold_partial_marker:
            marker = self.tool_calls_start_token
            for length in range(min(len(marker) - 1, end), 0, -1):
                if text.endswith(marker[:length]):
                    end -= length
                    break
        content = text[self._content_sent_len : end]
        self._content_sent_len = max(self._content_sent_len, end)
        self._held_content = text[end:] if hold_partial_marker else ""
        return content

    def finish_streaming(self) -> DeltaMessage | None:
        """Send the held-back tail when the stream ends without a tool call."""
        held, self._held_content = self._held_content, ""
        if not held:
            return None
        self._content_sent_len += len(held)
        return DeltaMessage(content=held)

    def _next_tool_calls(self, array_text: str) -> list[DeltaToolCall]:
        """Return the tool call deltas that `array_text` newly allows.

        `array_text` starts at the `[` that follows the marker. Names are only
        sent once complete, and an argument value only up to the text that the
        previous delta and this one agree on, so a half-written value is never
        sent.
        """
        try:
            calls, end = partial_json_loads(array_text, Allow.ALL)
        except (partial_json_parser.core.exceptions.MalformedJSON, ValueError):
            logger.debug("not enough tokens to parse into JSON yet")
            return []
        if not isinstance(calls, list):
            return []
        array_closed = is_complete_json(array_text[:end])

        deltas: list[DeltaToolCall] = []
        previous = self.prev_tool_call_arr
        current: list[dict[str, Any]] = []
        for index, call in enumerate(calls):
            if not isinstance(call, dict):
                break
            started = index < len(self.streamed_args_for_tool)
            name = (
                call.get("name") if started else self._complete_name(array_text, index)
            )
            if not isinstance(name, str) or not name:
                break
            if not started:
                self.streamed_args_for_tool.append("")
                self.current_tool_id = index
                deltas.append(
                    DeltaToolCall(
                        index=index,
                        type="function",
                        id=make_tool_call_id(),
                        function=DeltaFunctionCall(name=name),
                    )
                )

            arguments = call.get("arguments", call.get("parameters"))
            current.append({"name": name, "arguments": arguments or {}})
            sent = self.streamed_args_for_tool[index]
            arguments_json = _dump_arguments(arguments)
            if index < len(calls) - 1 or array_closed:
                sendable = arguments_json
            else:
                sendable = ""
                before = (
                    previous[index].get("arguments") if index < len(previous) else None
                )
                if arguments and before:
                    before_json = json.dumps(before, ensure_ascii=False)
                    # Equal texts only differ by the closers the partial parser
                    # added, so nothing is known to be final yet.
                    if before_json != arguments_json:
                        sendable = find_common_prefix(
                            find_common_prefix(before_json, arguments_json),
                            self._settled_arguments_json(array_text, index),
                        )
            if len(sendable) > len(sent) and sendable.startswith(sent):
                diff = sendable[len(sent) :]
                self.streamed_args_for_tool[index] += diff
                deltas.append(
                    DeltaToolCall(
                        index=index, function=DeltaFunctionCall(arguments=diff)
                    )
                )
        self.prev_tool_call_arr = current
        return deltas

    def _complete_name(self, array_text: str, index: int) -> str | None:
        """Return the name of call `index` once its closing quote has arrived."""
        call = self._partial_call(array_text, index, Allow.ALL & ~Allow.STR)
        return call.get("name") if call else None

    def _settled_arguments_json(self, array_text: str, index: int) -> str:
        """Return the arguments of call `index` without a number that may still grow."""
        call = self._partial_call(array_text, index, Allow.ALL & ~Allow.NUM)
        if not call:
            return ""
        return _dump_arguments(call.get("arguments", call.get("parameters")))

    @staticmethod
    def _partial_call(array_text: str, index: int, flags: Allow) -> dict | None:
        try:
            calls, _ = partial_json_loads(array_text, flags)
        except (partial_json_parser.core.exceptions.MalformedJSON, ValueError):
            return None
        if not isinstance(calls, list) or index >= len(calls):
            return None
        call = calls[index]
        return call if isinstance(call, dict) else None


def _dump_arguments(arguments: Any) -> str:
    return json.dumps({} if arguments is None else arguments, ensure_ascii=False)
