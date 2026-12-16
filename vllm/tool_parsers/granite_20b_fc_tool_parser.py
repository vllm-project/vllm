# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from collections.abc import Sequence
from json import JSONDecoder

import regex as re
from markdown_it import MarkdownIt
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
    """Parse calls from examples/tool_chat_template_granite_20b_fc.jinja."""

    engine_based_streaming = True

    def __init__(self, tokenizer: TokenizerLike, tools: list[Tool] | None = None):
        super().__init__(tokenizer, tools)

        self.bot_token = "<function_call>"
        self._buffer = ""
        self._prose: list[str] = []
        self._after_call = False
        self.tool_start_token = self.bot_token

    def extract_tool_calls(
        self, model_output: str, request: ChatCompletionRequest | None
    ) -> ExtractedToolCallInformation:
        result = ExtractedToolCallInformation(
            tools_called=False, tool_calls=[], content=model_output
        )
        if self.tool_start_token not in model_output or (
            request is not None and request.tool_choice == "none"
        ):
            return result

        decoder = JSONDecoder()
        content: list[str] = []
        start = pos = 0
        calls = []
        while True:
            marker = self._next_marker(model_output, pos)
            if marker.partial:
                break
            try:
                call, pos = decoder.raw_decode(model_output, marker.end())
            except (ValueError, RecursionError):
                end = scan_json_object_end(model_output, marker.end())
                if end is None:
                    break
                pos = end
                continue
            name = call.get("name")
            args = call.get("arguments")
            if not isinstance(name, str) or not name or not isinstance(args, dict):
                continue
            prefix = model_output[start : marker.start()]
            if not calls or prefix.strip():
                content.append(prefix)
            start = pos
            calls.append(
                ToolCall(
                    type="function",
                    function=FunctionCall(
                        name=name, arguments=json.dumps(args, ensure_ascii=False)
                    ),
                )
            )

        if calls:
            content.append(model_output[start:])
            return ExtractedToolCallInformation(
                tools_called=True, tool_calls=calls, content="".join(content) or None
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
            marker = self._next_marker(self._buffer, prose=self._prose)
            prefix = self._buffer[: marker.start()]
            # Retain the separator until the next call is confirmed.
            if self._after_call and not prefix.strip():
                start = marker.end()
            else:
                content += prefix
                self._after_call = False
                self._buffer = self._buffer[marker.start() :]
                start = len(marker.group())
            if marker.partial:
                if prefix and not self._after_call:
                    self._prose.append(prefix)
                break
            # Keep a nonblank character before any same-line separator.
            self._prose = ["}"]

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
                self._after_call = False
                self.current_tool_name_sent = False
                self._buffer = self._buffer[end:]
                continue

            name = obj.get("name")
            args = obj.get("arguments")
            if not isinstance(name, str) or not name or not isinstance(args, dict):
                if end is None:
                    break
                content += self._buffer[:end]
                self._after_call = False
            elif end is not None or (raw_args and (args or raw_args.endswith("}"))):
                # An escaped member name is only recognizable after JSON decoding.
                if raw_args is None:
                    raw_args = json.dumps(args, ensure_ascii=False)
                delta = self._tool_delta(name, raw_args, complete=end is not None)
                if end is not None:
                    self._after_call = True
                if delta:
                    calls.append(delta)
            if end is None:
                break
            self._buffer = self._buffer[end:]

        if content or calls:
            return DeltaMessage(content=content or None, tool_calls=calls)
        return None

    _marker = re.compile(r"<function_call>\s*(?=\{)")
    _markdown = MarkdownIt("commonmark", {"html": False}).disable("inline")

    @classmethod
    def _next_marker(
        cls,
        text: str,
        pos: int = 0,
        prose: Sequence[str] = (),
    ) -> re.Match[str]:
        """Check Markdown context only when a candidate marker is complete."""
        # Include the preceding object's closing brace for Markdown indentation.
        start = max(0, pos - 1)
        while True:
            match = cls._marker.search(text, pos, partial=True)
            assert match is not None
            if match.partial or not cls._literal_marker(
                "".join(prose) + text[start : match.start()]
            ):
                return match
            pos = match.end()

    @classmethod
    def _literal_marker(cls, prefix: str) -> bool:
        if (len(prefix) - len(prefix.rstrip("\\"))) % 2:
            return True
        if not re.search(r"[`~\t]| {4}", prefix):
            return False
        # Include the marker so a line of indentation isn't parsed as blank.
        for token in reversed(cls._markdown.parse(prefix + "<function_call>")):
            if token.type in ("fence", "code_block"):
                return True
            if token.type == "inline":
                break
        else:
            return False

        # Backslashes escape opening ticks, but are literal inside code spans.
        delimiter = ""
        escaped = -1
        for run in re.finditer(r"\\+|`+", token.content):
            if run[0].startswith("\\"):
                if len(run[0]) % 2:
                    escaped = run.end()
            elif not delimiter:
                delimiter = run[0][1:] if run.start() == escaped else run[0]
            elif run[0] == delimiter:
                delimiter = ""
        return bool(delimiter)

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
