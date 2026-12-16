# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from collections.abc import Sequence

import regex as re
from markdown_it import MarkdownIt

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
from vllm.parser.utils import scan_json_object_end
from vllm.renderers.chat_utils import make_tool_call_id
from vllm.tokenizers import TokenizerLike
from vllm.tool_parsers.abstract_tool_parser import (
    Tool,
    ToolParser,
)

_TAG = "<function_call>"
_MARKER = re.compile(r"<function_call>\s*(?=\{)")
_MARKDOWN = MarkdownIt("commonmark", {"html": False})


def _reject_constant(value: str) -> None:
    raise ValueError(value)


_DECODER = json.JSONDecoder(parse_constant=_reject_constant)


def _literal_marker(prefix: str, suffix: str) -> bool:
    if (len(prefix) - len(prefix.rstrip("\\"))) % 2:
        return True
    if not re.search(r"[`~\t]| {4}", prefix):
        return False

    # CommonMark inline tokens have no offsets. Keep only this marker distinct.
    source = prefix.replace(_TAG, "<other>") + _TAG + suffix.replace(_TAG, "<other>")
    tokens = _MARKDOWN.parse(source)
    while tokens:
        token = tokens.pop()
        if token.type in ("fence", "code_block", "code_inline") and (
            _TAG in token.content or _TAG in token.info
        ):
            return True
        if token.children:
            tokens.extend(token.children)
    return False


class _CallScanner:
    def __init__(self):
        self.pending = ""
        self.prose: list[str] = []
        self.after_call = False

    def feed(
        self, delta: str, *, final: bool = False
    ) -> tuple[str, list[FunctionCall]]:
        text = self.pending + delta
        content: list[str] = []
        calls: list[FunctionCall] = []
        start = pos = 0
        while True:
            marker = _MARKER.search(text, pos, partial=True)
            assert marker is not None
            if marker.partial or (not final and "}" not in delta):
                break

            prefix = text[start : marker.start()]
            context = "".join(self.prose) + prefix
            # A later backtick may close a multiline code span.
            if not final and "`" in context:
                break
            pos = marker.end()
            if _literal_marker(context, text[marker.start() + len(_TAG) :]):
                continue

            # A streamed tool call cannot be retracted if its wrapper is malformed.
            try:
                obj, end = _DECODER.raw_decode(text, pos)
            except (ValueError, RecursionError):
                end = scan_json_object_end(text, pos)
                if end is not None:
                    pos = end
                elif not final:
                    break
                continue

            pos = end
            name, args = obj.get("name"), obj.get("arguments")
            if not isinstance(name, str) or not name or not isinstance(args, dict):
                continue
            try:
                arguments = json.dumps(args, ensure_ascii=False, allow_nan=False)
            except (ValueError, RecursionError):
                continue
            calls.append(FunctionCall(name=name, arguments=arguments))
            if not self.after_call or prefix.strip():
                content.append(prefix)
            start = end
            self.after_call = True
            # Keep the closing brace for Markdown indentation on the same line.
            self.prose = ["}"]

        cut = len(text) if final else marker.start()
        tail = text[start:cut]
        if tail and (not self.after_call or tail.strip()):
            content.append(tail)
            self.prose.append(tail)
            self.after_call = False
            start = cut
        self.pending = "" if final else text[start:]
        return "".join(content), calls


class Granite20bFCToolParser(ToolParser):
    """Parse calls from examples/tool_chat_template_granite_20b_fc.jinja."""

    engine_based_streaming = True

    def __init__(self, tokenizer: TokenizerLike, tools: list[Tool] | None = None):
        super().__init__(tokenizer, tools)
        self.bot_token = self.tool_start_token = _TAG
        self._scanner = _CallScanner()

    def extract_tool_calls(
        self, model_output: str, request: ChatCompletionRequest | None
    ) -> ExtractedToolCallInformation:
        if _TAG not in model_output or (
            request is not None and request.tool_choice == "none"
        ):
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )
        content, functions = _CallScanner().feed(model_output, final=True)
        return ExtractedToolCallInformation(
            tools_called=bool(functions),
            tool_calls=[ToolCall(function=f) for f in functions],
            content=content or None,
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
        if request is not None and request.tool_choice == "none":
            return DeltaMessage(content=delta_text)
        return self._stream(delta_text)

    def finish_streaming(self) -> DeltaMessage | None:
        return self._stream("", final=True)

    def _stream(self, delta: str, *, final: bool = False) -> DeltaMessage | None:
        content, functions = self._scanner.feed(delta, final=final)
        if not content and not functions:
            return None
        calls = []
        for function in functions:
            self.current_tool_id += 1
            self.prev_tool_call_arr.append(function.model_dump())
            self.streamed_args_for_tool.append(function.arguments)
            calls.append(
                DeltaToolCall(
                    index=self.current_tool_id,
                    id=make_tool_call_id(),
                    type="function",
                    function=DeltaFunctionCall(
                        name=function.name, arguments=function.arguments
                    ),
                )
            )
        return DeltaMessage(content=content or None, tool_calls=calls)
