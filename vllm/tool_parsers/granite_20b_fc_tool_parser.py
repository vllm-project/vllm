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
from vllm.parser.utils import extract_json_member_object, scan_json_object_end
from vllm.renderers.chat_utils import make_tool_call_id
from vllm.tokenizers import TokenizerLike
from vllm.tool_parsers.abstract_tool_parser import (
    Tool,
    ToolParser,
)
from vllm.tool_parsers.utils import partial_json_loads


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
        self._code = ""
        self._after_call = False
        self.tool_start_token = self.bot_token

    def extract_tool_calls(
        self, model_output: str, request: ChatCompletionRequest
    ) -> ExtractedToolCallInformation:
        result = ExtractedToolCallInformation(
            tools_called=False, tool_calls=[], content=model_output
        )
        if request.tool_choice == "none" or self.tool_start_token not in model_output:
            return result

        decoder = JSONDecoder()
        content = None
        pos = 0
        calls = []
        try:
            while True:
                marker, _ = self._next_marker(model_output, pos)
                if marker.partial:
                    break
                if not calls:
                    content = model_output[: marker.start()]
                call, pos = decoder.raw_decode(model_output, marker.end())
                calls.append(
                    ToolCall(
                        type="function",
                        function=FunctionCall(
                            name=call["name"],
                            arguments=json.dumps(call["arguments"], ensure_ascii=False),
                        ),
                    )
                )
        except (ValueError, TypeError, KeyError, RecursionError):
            return result

        if calls:
            return ExtractedToolCallInformation(
                tools_called=True, tool_calls=calls, content=content or None
            )
        return result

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
            marker, self._code = self._next_marker(self._buffer, code=self._code)
            prefix = self._buffer[: marker.start()]
            # Only whitespace separating consecutive calls is structural.
            if self._after_call and prefix and not prefix.strip():
                if marker.partial:
                    break
            else:
                content += prefix
                if prefix:
                    self._after_call = False
            self._buffer = self._buffer[marker.start() :]
            if marker.partial:
                break

            start = len(marker.group())
            try:
                obj, end = self._parse_call(start)
                raw_args = extract_json_member_object(
                    self._buffer[start:end], "arguments"
                )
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
            elif end is not None or (raw_args and (args or raw_args.endswith("}"))):
                # An escaped member name is only recognizable after JSON decoding.
                if raw_args is None:
                    raw_args = json.dumps(args, ensure_ascii=False)
                delta = self._tool_delta(name, raw_args, complete=end is not None)
                self._after_call = end is not None
                if delta:
                    calls.append(delta)
            if end is None:
                break
            self._buffer = self._buffer[end:]

        if content or calls:
            return DeltaMessage(content=content or None, tool_calls=calls)
        return None

    _marker = re.compile(
        r"(?P<ticks>`++|~{3,}+)(?=.)|(?P<escape>\\[\\`])|<function_call>\s*(?=\{)",
        re.DOTALL,
    )

    _fence_end = re.compile(r"\n {0,3}(?P<ticks>`+|~+)[ \t]*\r?(?=\n)")

    @classmethod
    def _next_marker(
        cls, text: str, pos: int = 0, code: str = ""
    ) -> tuple[re.Match[str], str]:
        """Skip Markdown examples, retaining partial delimiters across deltas."""
        while True:
            fenced = len(code) >= 3
            pattern = cls._fence_end if fenced else cls._marker
            match = pattern.search(text, pos, partial=True)
            assert match is not None
            if match.partial:
                return match, code
            if ticks := match["ticks"]:
                if not code:
                    code = ticks
                elif ticks == code or (fenced and ticks.startswith(code)):
                    code = ""
            elif not code and not match["escape"]:
                return match, code
            pos = match.end()

    def _parse_call(self, start: int) -> tuple[dict, int | None]:
        try:
            return JSONDecoder().raw_decode(self._buffer, start)
        except json.JSONDecodeError:
            pass

        body = self._buffer[start:]
        call, _ = partial_json_loads(body, Allow.ALL)
        if not self.current_tool_name_sent and "arguments" in call:
            # Never emit a partial name if arguments come first.
            header, _ = partial_json_loads(body, Allow.ALL & ~Allow.STR)
            call["name"] = header.get("name")
        return call, None

    def _tool_delta(
        self, name: str, args: str, *, complete: bool
    ) -> DeltaToolCall | None:
        first = not self.current_tool_name_sent
        if first:
            self.current_tool_id += 1
            self.prev_tool_call_arr.append({})
            self.streamed_args_for_tool.append("")

        # Keep the original spelling. A partial number may gain an exponent.
        index = self.current_tool_id
        diff = args[len(self.streamed_args_for_tool[index]) :]
        self.prev_tool_call_arr[index] = {"name": name, "arguments": args}
        self.streamed_args_for_tool[index] = args
        self.current_tool_name_sent = not complete
        if not first and not diff:
            return None
        return DeltaToolCall(
            index=index,
            id=make_tool_call_id() if first else None,
            type="function" if first else None,
            function=DeltaFunctionCall(
                name=name if first else None, arguments=diff or None
            ),
        )
