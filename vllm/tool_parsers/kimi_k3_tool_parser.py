# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tool-call parser for the Kimi K3 (XTML) chat format.

This turns the generated XTML `response` and `tools` channels back into
OpenAI-compatible `content` and `tool_calls`.

K3 assistant tool calls live in a nested `tools` channel::

    <|open|>tools<|sep|>
      <|open|>call tool="python" index="1"<|sep|>
        <|open|>argument key="code" type="string"<|sep|>print(1)<|close|>argument<|sep|>
        <|open|>argument key="opts" type="object"<|sep|>{"a":1}<|close|>argument<|sep|>
      <|close|>call<|sep|>
    <|close|>tools<|sep|>

where `<|open|>`, `<|close|>`, `<|sep|>` are dedicated special tokens. The plain
reply lives in a sibling `response` channel which is unwrapped into content.
`response` always precedes `tools` (see the protocol channel grammar).

Argument decoding mirrors the template's type tagging (inverse encoding):
  * type="string"  -> value is the RAW text, no unescaping (template emits it raw)
  * other types    -> value is JSON-decoded (number/boolean/null/object/array)

Attribute values (`tool=`, `index=`, `key=`, `type=`) ARE escaped on the
encode side (`&` -> `&amp;`, `"` -> `&quot;`), so `_attrs` reverses
them on decode (`&quot;` before `&amp;` -- reverse of encode order).

Known limitation: because string argument and response bodies are emitted raw,
a value that literally contains `<|close|>argument<|sep|>` or
`<|close|>response<|sep|>` is indistinguishable from a real closing marker.
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field

import regex as re
from openai.types.responses import ToolChoiceCustom, ToolChoiceFunction

from vllm.entrypoints.generate.base.protocol import (
    DeltaFunctionCall,
    DeltaMessage,
    DeltaToolCall,
    ExtractedToolCallInformation,
    FunctionCall,
    ToolCall,
)
from vllm.entrypoints.openai.chat_completion.protocol import (
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.renderers.chat_utils import make_tool_call_id
from vllm.tokenizers import TokenizerLike
from vllm.tool_parsers.abstract_tool_parser import Tool, ToolParser

logger = init_logger(__name__)

_O, _C, _S = r"<\|open\|>", r"<\|close\|>", r"<\|sep\|>"
_TEXT_UNTIL_SEP = r"(?:(?!" + _S + r").)*?"


def _partial_tag_overlap(text: str, tag: str) -> int:
    max_len = min(len(text), len(tag) - 1)
    for n in range(max_len, 0, -1):
        if text.endswith(tag[:n]):
            return n
    return 0


# Streams a typed (non-string) argument value as it arrives.
class _JSONStreamNormalizer:
    """Incremental `json.dumps(json.loads(text), ensure_ascii=False)`.

    `feed(text)` returns the normalized text of every complete token in
    `text`. String contents are returned as they arrive, so no piece is
    longer than the text that produced it. A number at the end of the input
    is held back until more text arrives or `close()` says the value is
    complete, because it may still grow (`12` may become `12.5`).

    `close()` finishes a value that was cut short by closing its open arrays
    and objects, which keeps what was streamed valid JSON. When the text is
    not JSON, `error` is set and nothing more is returned. If nothing was
    returned at all, the caller can fall back to decoding the whole value.
    """

    _WS = " \t\n\r"
    _NUM_CHARS = "0123456789-.eE+"
    # json.loads also accepts the last three; json.dumps writes them back the same way.
    _LITERALS = ("true", "false", "null", "NaN", "Infinity", "-Infinity")
    _ESCAPES = {
        '"': '"',
        "\\": "\\",
        "/": "/",
        "b": "\b",
        "f": "\f",
        "n": "\n",
        "r": "\r",
        "t": "\t",
    }
    _HEX = "0123456789abcdefABCDEF"
    _CLOSERS = {"object": "}", "array": "]"}

    def __init__(self) -> None:
        self.error = False
        self.emitted = False
        # One [kind, state] entry per open container, innermost last. Kind is
        # "object", "array" or "top". State is what may come next inside it:
        # "first" (the start of a container: a key, a value or the closer),
        # "key" (a key, after a comma), "colon", "value" (exactly that),
        # "sep" (a comma or the closer) and "done" (top level only: complete).
        self._stack: list[list[str]] = [["top", "value"]]
        self._mode: str | None = None  # None, "string", "number" or "literal"
        self._is_key = False
        self._frag: list[str] = []  # decoded string text not returned yet
        self._esc: str | None = None  # None, "\\" or "u"
        self._hex = ""  # digits read so far of a \u escape
        self._high: int | None = None  # high surrogate waiting for a low one
        self._token = ""  # number or literal being collected

    def feed(self, text: str) -> list[str]:
        pieces: list[str] = []
        if self.error:
            return pieces
        for ch in text:
            if self._mode == "string":
                self._string_char(ch, pieces)
            elif self._mode == "number" and ch in self._NUM_CHARS:
                self._token += ch
            elif self._mode == "literal" and ch.isalnum():
                self._token += ch
                if self._token in self._LITERALS:
                    self._end_scalar(pieces, self._token)
                elif not any(lit.startswith(self._token) for lit in self._LITERALS):
                    self._fail()
            elif self._mode == "number" and self._token == "-" and ch == "I":
                self._mode = "literal"  # -Infinity
                self._token = "-I"
            else:
                if self._mode == "number":
                    self._end_number(pieces)
                elif self._mode == "literal":
                    self._end_literal(pieces)
                if not self.error:
                    self._structural_char(ch, pieces)
            if self.error:
                break
        if self._mode == "string":
            # The text read so far cannot change any more. A pending high
            # surrogate waits for a possible low surrogate.
            # possible low surrogate.
            self._flush_frag(pieces, keep_high=True)
        return pieces

    def close(self) -> list[str]:
        """Finish the value: return the pending token and close what is still open."""
        pieces: list[str] = []
        if self._mode == "number":
            self._end_number(pieces)
        elif self._mode == "literal":
            self._end_literal(pieces)
        elif self._mode == "string":
            # Cut short inside a string: drop a dangling escape, keep the text.
            self._esc = None
            self._hex = ""
            self._flush_frag(pieces)
            self._emit(pieces, '"')
            self._string_end()
            self._mode = None
        if not pieces and not self.emitted:
            return pieces
        state = self._stack[-1][1]
        if state == "value":
            self._emit(pieces, "null")
            self._value_done()
        elif state == "colon":
            self._emit(pieces, ": null")
            self._value_done()
        elif state == "key":
            # After a comma in an object a key is required; an empty one keeps
            # the JSON valid.
            self._emit(pieces, '"": null')
            self._value_done()
        while len(self._stack) > 1:
            self._emit(pieces, self._CLOSERS[self._stack.pop()[0]])
            self._value_done()
        return pieces

    # -- internals ----------------------------------------------------------
    def _emit(self, pieces: list[str], text: str) -> None:
        pieces.append(text)
        self.emitted = True

    def _fail(self) -> None:
        self.error = True

    def _flush_frag(self, pieces: list[str], keep_high: bool = False) -> None:
        if self._high is not None and not keep_high:
            # Nothing can pair with it any more; json.dumps writes it as an escape.
            self._frag.append(chr(self._high))
            self._high = None
        text = "".join(self._frag)
        self._frag.clear()
        if text:
            self._emit(pieces, json.dumps(text, ensure_ascii=False)[1:-1])

    def _value_done(self) -> None:
        frame = self._stack[-1]
        frame[1] = "done" if frame[0] == "top" else "sep"

    def _string_end(self) -> None:
        self._mode = None
        if self._is_key:
            self._stack[-1][1] = "colon"
        else:
            self._value_done()

    def _code_unit(self, unit: int) -> None:
        if self._high is not None:
            if 0xDC00 <= unit <= 0xDFFF:
                combined = 0x10000 + ((self._high - 0xD800) << 10) + (unit - 0xDC00)
                self._high = None
                self._frag.append(chr(combined))
                return
            # A lone high surrogate; json.dumps writes it back as an escape.
            self._frag.append(chr(self._high))
            self._high = None
        if 0xD800 <= unit <= 0xDBFF:
            self._high = unit
        else:
            self._frag.append(chr(unit))

    def _string_char(self, ch: str, pieces: list[str]) -> None:
        if self._esc == "u":
            if ch not in self._HEX:
                self._fail()
                return
            self._hex += ch
            if len(self._hex) == 4:
                unit = int(self._hex, 16)
                self._hex = ""
                self._esc = None
                self._code_unit(unit)
        elif self._esc == "\\":
            if ch in self._ESCAPES:
                if self._high is not None:
                    self._flush_frag(pieces)
                self._frag.append(self._ESCAPES[ch])
                self._esc = None
            elif ch == "u":
                self._esc = "u"
            else:
                self._fail()
        elif ch == '"':
            self._flush_frag(pieces)
            self._emit(pieces, '"')
            self._string_end()
        elif ch == "\\":
            self._esc = "\\"
        elif ch < " ":
            self._fail()
        else:
            if self._high is not None:
                self._flush_frag(pieces)
            self._frag.append(ch)

    def _end_scalar(self, pieces: list[str], text: str) -> None:
        self._mode = None
        self._emit(pieces, text)
        self._value_done()

    def _end_number(self, pieces: list[str]) -> None:
        try:
            value = json.loads(self._token)
        except ValueError:
            self._fail()
            return
        self._end_scalar(pieces, json.dumps(value))

    def _end_literal(self, pieces: list[str]) -> None:
        if self._token in self._LITERALS:
            self._end_scalar(pieces, self._token)
        else:
            self._fail()

    def _start_string(self, is_key: bool) -> None:
        self._mode = "string"
        self._is_key = is_key
        self._frag.clear()
        self._esc = None
        self._hex = ""

    def _structural_char(self, ch: str, pieces: list[str]) -> None:
        if ch in self._WS:
            return
        kind, state = self._stack[-1]
        if state == "sep":
            if ch == ",":
                self._emit(pieces, ", ")
                self._stack[-1][1] = "key" if kind == "object" else "value"
            elif ch == self._CLOSERS.get(kind):
                self._close_container(ch, pieces)
            else:
                self._fail()
            return
        if state == "colon":
            if ch != ":":
                self._fail()
                return
            self._emit(pieces, ": ")
            self._stack[-1][1] = "value"
            return
        if state == "first" and ch == self._CLOSERS.get(kind):
            self._close_container(ch, pieces)
            return
        if state in ("first", "key") and kind == "object":
            # Only a key may open an object entry.
            if ch != '"':
                self._fail()
                return
            self._emit(pieces, '"')
            self._start_string(is_key=True)
            return
        # State "value", or "first" of an array or the top level: any value
        # may start here.
        if ch == "{":
            self._emit(pieces, "{")
            self._stack.append(["object", "first"])
        elif ch == "[":
            self._emit(pieces, "[")
            self._stack.append(["array", "first"])
        elif ch == '"':
            self._emit(pieces, '"')
            self._start_string(is_key=False)
        elif ch.isdigit() or ch == "-":
            self._mode = "number"
            self._token = ch
        elif ch in "tfnNI":
            self._mode = "literal"
            self._token = ch
        else:
            self._fail()

    def _close_container(self, ch: str, pieces: list[str]) -> None:
        self._emit(pieces, ch)
        self._stack.pop()
        self._value_done()


@dataclass
class _StreamingCall:
    index: int | None
    arg_count: int = 0
    arg_type: str | None = None
    arg_prefix: str = ""
    value_start: int = 0
    value_sent: int = 0
    # Normalizer of the typed value being streamed
    arg_stream: "_JSONStreamNormalizer | None" = None
    seen_keys: set[str] = field(default_factory=set)
    skip_arg: bool = False


class KimiK3ToolParser(ToolParser):
    supports_required_and_named = False
    # Enables the vLLM-side XTML structural tag builder
    # (``get_kimi_k3_structural_tag`` in ``structural_tag_registry``). With
    # ``VLLM_ENFORCE_STRICT_TOOL_CALLING`` on (default), ``_apply_structural_tag``
    # constrains generation to K3's ``<|open|>tools<|sep|>`` channel for
    # ``required`` (and ``auto`` when a tool sets ``strict``) instead of the
    # generic JSON guided decoding, which conflicts with the XTML format.
    structural_tag_model = "kimi_k3"

    def __init__(self, tokenizer: TokenizerLike, tools: list[Tool] | None = None):
        super().__init__(tokenizer, tools)

        self.tools_open = "<|open|>tools<|sep|>"
        self.tools_close = "<|close|>tools<|sep|>"
        self.response_open = "<|open|>response<|sep|>"
        self.response_close = "<|close|>response<|sep|>"

        # Regexes operate on detokenized text. The XTML markers reach us as the
        # literal strings <|open|>/<|close|>/<|sep|>. adjust_request keeps them
        # from being stripped and suppresses spacing between adjacent token
        # pieces. As DEFENSE-IN-DEPTH we still tolerate optional whitespace
        # WITHIN a marker (e.g. "<|open|> tools <|sep|>") in case some serving
        # path leaves vLLM's added-token spacing on -- this `\s*` is a no-op on
        # clean input, so the normal byte-exact path is unaffected. We do NOT
        # strip body whitespace, so clean content stays byte-exact.
        # All bodies use non-greedy (.*?) so each block stops at its own first
        # closing marker -- see the module-level KNOWN LIMITATION about
        # literal-marker values.
        self._tools_open_re = re.compile(_O + r"\s*tools\s*" + _S)
        self._tools_close_re = re.compile(_C + r"\s*tools\s*" + _S)
        self._response_open_re = re.compile(_O + r"\s*response\s*" + _S)
        self._response_close_re = re.compile(_C + r"\s*response\s*" + _S)
        self._message_close_re = re.compile(_C + r"\s*message\s*" + _S)
        self._call_re = re.compile(
            _O
            + r"\s*call\s+(?P<attrs>"
            + _TEXT_UNTIL_SEP
            + r")"
            + _S
            + r"(?P<body>.*?)"
            + _C
            + r"\s*call\s*"
            + _S,
            re.DOTALL,
        )
        self._arg_re = re.compile(
            _O
            + r"\s*argument\s+(?P<attrs>"
            + _TEXT_UNTIL_SEP
            + r")"
            + _S
            + r"(?P<val>.*?)"
            + _C
            + r"\s*argument\s*"
            + _S,
            re.DOTALL,
        )
        # attr segment: key="value" (value already escaped on the encode side)
        self._attr_re = re.compile(r'(?P<k>\w+)="(?P<v>[^"]*)"')
        self._response_re = re.compile(
            _O + r"\s*response\s*" + _S + r"(?P<c>.*?)" + _C + r"\s*response\s*" + _S,
            re.DOTALL,
        )
        self._call_close_re = re.compile(_C + r"\s*call\s*" + _S)
        self._call_open_re = re.compile(
            _O + r"\s*call\s+(?P<attrs>" + _TEXT_UNTIL_SEP + r")" + _S,
            re.DOTALL,
        )
        self._arg_open_re = re.compile(
            _O + r"\s*argument\s+(?P<attrs>" + _TEXT_UNTIL_SEP + r")" + _S,
            re.DOTALL,
        )
        self._arg_close_re = re.compile(_C + r"\s*argument\s*" + _S)

        # streaming state
        self._sent_content_idx = 0
        self._sent_tool_call_count = 0
        self._stream_tool_idx = 0
        self._stream_call: _StreamingCall | None = None
        self._stream_tools_closed = False

        if not self.model_tokenizer:
            raise ValueError(
                "The model tokenizer must be passed to the ToolParser "
                "constructor during construction."
            )

    def adjust_request(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> ChatCompletionRequest | ResponsesRequest:
        named = isinstance(
            request.tool_choice,
            (
                ChatCompletionNamedToolChoiceParam,
                ToolChoiceFunction,
                ToolChoiceCustom,
            ),
        )
        structured_outputs = getattr(request, "structured_outputs", None)
        has_structural_tag = (
            structured_outputs is not None
            and structured_outputs.structural_tag is not None
        )
        if named and not has_structural_tag:
            # Without the XTML structural tag there is no way to force the
            # named call (the generic JSON guided-decoding path conflicts
            # with the XTML channel format).
            raise VLLMValidationError(
                "Named tool choice for Kimi K3 requires strict tool calling "
                "(VLLM_ENFORCE_STRICT_TOOL_CALLING) so the XTML structural "
                "tag can force the call. Otherwise use `tool_choice` set to "
                '"auto", "required", or "none".',
                parameter="tool_choice",
                value=request.tool_choice,
            )

        if request.tools and (request.tool_choice == "required" or named):
            # K3 emits tool calls in XTML. When strict tool calling is enabled,
            # DelegatingParser._apply_structural_tag has already attached the K3
            # XTML structural tag (structural_tag_model = "kimi_k3"). We return
            # early to skip the generic parent path, which would otherwise attach
            # JSON guided decoding when strict calling is off -- that JSON
            # constraint conflicts with the <|open|>tools<|sep|> channel.
            request.skip_special_tokens = False
            if hasattr(request, "spaces_between_special_tokens"):
                request.spaces_between_special_tokens = False
            return request

        request = super().adjust_request(request)
        # The XTML markers (<|open|>/<|close|>/<|sep|>,
        # <|open|>response<|sep|> ...) must
        # reach this parser as CONTIGUOUS literal text. Two request flags govern
        # that, and vLLM's detokenizer couples them:
        #   effective_spaces_between =
        #       skip_special_tokens OR spaces_between_special_tokens
        #   (vllm/v1/engine/detokenizer.py).
        # The detokenizer treats these control tokens as separate sub-texts and,
        # when the effective flag is True, joins them with spaces ->
        # "<|open|> response <|sep|>", which the regexes below would NOT match.
        # Forcing BOTH flags off is the only way to suppress that spacing. We
        # set both unconditionally: the response channel is unwrapped from these
        # markers even with no tools.
        request.skip_special_tokens = False
        if hasattr(request, "spaces_between_special_tokens"):
            request.spaces_between_special_tokens = False
        return request

    def _attrs(self, s: str) -> dict[str, str]:
        return {
            m["k"]: m["v"].replace("&quot;", '"').replace("&amp;", "&")
            for m in self._attr_re.finditer(s)
        }

    def _decode_call(self, attrs: str, body: str) -> ToolCall | None:
        """Decode one `call` block into a `ToolCall`.

        `attrs` is the text between `<|open|>call ` and `<|sep|>` (carries
        `tool=` / `index=`); `body` is the sequence of `argument` blocks.
        Each argument is re-typed per its `type=` tag: strings pass through
        raw, everything else is JSON-decoded (falling back to raw text if the
        JSON is malformed, so a partial stream never raises). Returns `None`
        when no tool name is present (an empty/garbage block is dropped).
        """
        call_attrs = self._attrs(attrs)
        tool_name = call_attrs.get("tool", "")
        arguments: dict = {}
        for arg_match in self._arg_re.finditer(body):
            arg_attrs = self._attrs(arg_match["attrs"])
            key = arg_attrs.get("key", "")
            if key in arguments:
                # Streaming cannot retract the first value once emitted.
                continue
            arg_type = arg_attrs.get("type", "string")
            raw_value = arg_match["val"]
            if arg_type == "string":
                arguments[key] = raw_value
            else:
                try:
                    arguments[key] = json.loads(raw_value)
                except json.JSONDecodeError:
                    arguments[key] = raw_value
        if not tool_name:
            return None
        return ToolCall(
            type="function",
            function=FunctionCall(
                name=tool_name,
                arguments=json.dumps(arguments, ensure_ascii=False),
            ),
        )

    def _strip_response_content(self, text: str) -> str | None:
        """Strip XTML response/message markers from generated response text.

        In chat serving, `<|open|>response<|sep|>` is often part of the prompt
        generation prefix, so the model output may only contain the body plus
        `<|close|>response<|sep|>`. Handle both that consumed-prefix shape and a
        complete `<|open|>response<|sep|>... <|close|>response<|sep|>` wrapper.
        """
        m_open = self._response_open_re.search(text)
        if m_open is not None:
            m_close = self._response_close_re.search(text, m_open.end())
            if m_close is not None:
                text = text[m_open.end() : m_close.start()]
            else:
                text = text[m_open.end() :]
        else:
            text = self._response_close_re.sub("", text)
        text = self._message_close_re.sub("", text)
        return text or None

    def _content(self, model_output: str, before: str) -> str | None:
        # prefer the unwrapped response channel; else the text before the tools
        m = self._response_re.search(model_output)
        if m is not None:
            return m["c"] or None
        return self._strip_response_content(before)

    def _extract_response_content(self, current_text: str) -> str | None:
        # Streaming response text is computed from the accumulated text. This is
        # what keeps split markers from leaking:
        #   <|open|> / response / <|sep|>Hi     -> emit only "Hi" after open closes
        #   Hi<|open|> / tools / <|sep|>...     -> emit "Hi", hold the tools marker
        #   Hi<|close|> / response / <|sep|>... -> emit "Hi", hold the close marker
        m_open = self._response_open_re.search(current_text)
        # In the normal chat path, the response-open marker may be consumed as
        # the generation prefix. Then generated text starts directly with the
        # response body or with <|close|>response<|sep|> before a tools channel.
        body_start = m_open.end() if m_open is not None else 0
        m_tools = self._tools_open_re.search(current_text, body_start)
        m_rclose = self._response_close_re.search(current_text, body_start)
        tools_start = m_tools.start() if m_tools else -1
        response_end = m_rclose.start() if m_rclose else -1

        candidates = [i for i in (tools_start, response_end) if i != -1]
        if candidates:
            sendable_idx = min(candidates)
        else:
            overlap = max(
                _partial_tag_overlap(current_text, self.response_open),
                _partial_tag_overlap(current_text, self.response_close),
                _partial_tag_overlap(current_text, self.tools_open),
            )
            sendable_idx = len(current_text) - overlap

        if sendable_idx <= body_start:
            return None
        if self._sent_content_idx < body_start:
            self._sent_content_idx = body_start
        if sendable_idx <= self._sent_content_idx:
            return None

        content = current_text[self._sent_content_idx : sendable_idx]
        self._sent_content_idx = sendable_idx
        return content or None

    @staticmethod
    def _append_arguments(
        deltas: list[DeltaToolCall], index: int | None, arguments: str
    ) -> None:
        if index is None or not arguments:
            return
        if deltas and deltas[-1].index == index and deltas[-1].function is not None:
            function = deltas[-1].function
            function.arguments = (function.arguments or "") + arguments
            return
        deltas.append(
            DeltaToolCall(
                index=index,
                function=DeltaFunctionCall(arguments=arguments).model_dump(
                    exclude_none=True
                ),
            )
        )

    def _stream_typed_value(
        self,
        deltas: list[DeltaToolCall],
        call: _StreamingCall,
        chunk: str,
        *,
        final: bool = False,
    ) -> bool:
        """Stream `chunk` of a typed (non-string) argument value.

        Returns whether any part of the value has been sent, key included.
        With `final`, the value is complete or cut short: what is still open
        gets closed.
        """
        if call.arg_stream is None:
            return False
        pieces = call.arg_stream.close() if final else call.arg_stream.feed(chunk)
        if pieces and call.arg_prefix:
            pieces[0] = call.arg_prefix + pieces[0]
            call.arg_prefix = ""
        for piece in pieces:
            self._append_arguments(deltas, call.index, piece)
        return not call.arg_prefix

    def _stream_tool_calls(self, text: str) -> list[DeltaToolCall]:
        """Stream calls from the tools channel without waiting for call close.

        String values are raw XTML text, so they can be JSON-escaped and sent
        as they arrive. Other values are normalized like the non-streaming
        path, but piece by piece as they arrive (`_JSONStreamNormalizer`).
        A value that is not JSON is sent as a string once its argument closes.
        """
        deltas: list[DeltaToolCall] = []
        pos = self._stream_tool_idx
        if self._stream_tools_closed:
            return deltas
        m_tools_close = self._tools_close_re.search(text, pos, partial=True)
        tools_end = len(text) if m_tools_close is None else m_tools_close.start()
        text = text[:tools_end]
        while True:
            call = self._stream_call
            if call is None:
                m_call = self._call_open_re.search(text, pos, partial=True)
                if m_call is None:
                    pos = len(text)
                    break
                if m_call.partial:
                    pos = m_call.start()
                    break
                name = self._attrs(m_call["attrs"]).get("tool", "")
                index = self._sent_tool_call_count if name else None
                self._stream_call = _StreamingCall(index)
                pos = m_call.end()
                if index is not None:
                    self._sent_tool_call_count += 1
                    deltas.append(
                        DeltaToolCall(
                            index=index,
                            id=make_tool_call_id(),
                            type="function",
                            function=DeltaFunctionCall(
                                name=name, arguments="{"
                            ).model_dump(exclude_none=True),
                        )
                    )
                continue

            if call.arg_type is None:
                m_arg = self._arg_open_re.search(text, pos, partial=True)
                m_close = self._call_close_re.search(text, pos, partial=True)
                complete = [
                    match
                    for match in (m_arg, m_close)
                    if match is not None and not match.partial
                ]
                if not complete:
                    pos = min(
                        (match.start() for match in (m_arg, m_close) if match),
                        default=len(text),
                    )
                    break
                match = min(complete, key=lambda item: item.start())
                pos = match.end()
                if match is m_close:
                    self._append_arguments(deltas, call.index, "}")
                    self._stream_call = None
                    continue
                attrs = self._attrs(match["attrs"])
                key = attrs.get("key", "")
                call.arg_type = attrs.get("type", "string")
                call.value_start = call.value_sent = pos
                call.skip_arg = key in call.seen_keys
                if call.skip_arg:
                    continue
                call.seen_keys.add(key)
                prefix = ", " if call.arg_count else ""
                prefix += json.dumps(key, ensure_ascii=False) + ": "
                if call.arg_type == "string":
                    prefix += '"'
                    self._append_arguments(deltas, call.index, prefix)
                    call.arg_count += 1
                else:
                    call.arg_prefix = prefix
                    call.arg_stream = _JSONStreamNormalizer()
                continue

            m_value_close = self._arg_close_re.search(text, pos, partial=True)
            m_call_close = self._call_close_re.search(text, pos, partial=True)
            value_end = min(
                (
                    match.start()
                    for match in (m_value_close, m_call_close)
                    if match is not None
                ),
                default=len(text),
            )
            string_open = call.arg_type == "string" and not call.skip_arg
            if string_open:
                value = text[call.value_sent : value_end]
                self._append_arguments(
                    deltas, call.index, json.dumps(value, ensure_ascii=False)[1:-1]
                )
                call.value_sent = value_end
            elif call.arg_stream is not None and value_end > call.value_sent:
                # Typed values stream as they arrive
                self._stream_typed_value(
                    deltas, call, text[call.value_sent : value_end]
                )
                call.value_sent = value_end
            if (
                m_call_close is not None
                and not m_call_close.partial
                and m_call_close.start() == value_end
                and (
                    m_value_close is None
                    or m_value_close.partial
                    or m_call_close.start() < m_value_close.start()
                )
            ):
                # The call closed before this argument closed. Typed values have
                # not been emitted yet, so drop them like the non-streaming path.
                # String text was already streamed, so close it as valid JSON.
                if call.arg_stream is not None:
                    # Close what was streamed so it stays valid JSON.
                    self._stream_typed_value(deltas, call, "", final=True)
                suffix = '"}' if string_open else "}"
                self._append_arguments(deltas, call.index, suffix)
                self._stream_call = None
                pos = m_call_close.end()
                continue
            if m_value_close is None or m_value_close.partial:
                pos = value_end
                break
            if string_open:
                self._append_arguments(deltas, call.index, '"')
            elif not call.skip_arg:
                streamed = call.arg_stream is not None and self._stream_typed_value(
                    deltas, call, "", final=True
                )
                if not streamed:
                    # Nothing was streamed (empty or not JSON): decode it whole.
                    raw_value = text[call.value_start : value_end]
                    try:
                        value = json.loads(raw_value)
                    except json.JSONDecodeError:
                        value = raw_value
                    self._append_arguments(
                        deltas,
                        call.index,
                        call.arg_prefix + json.dumps(value, ensure_ascii=False),
                    )
                    call.arg_prefix = ""
                call.arg_count += 1
            call.arg_stream = None
            call.arg_type = None
            pos = m_value_close.end()

        if m_tools_close is not None and not m_tools_close.partial:
            call = self._stream_call
            if call is not None:
                # Tool calls cannot continue after the tools channel closes. Close
                # an already announced call so its streamed arguments stay valid.
                if call.arg_stream is not None:
                    # Close what was streamed so it stays valid JSON.
                    self._stream_typed_value(deltas, call, "", final=True)
                string_open = call.arg_type == "string" and not call.skip_arg
                suffix = '"}' if string_open else "}"
                self._append_arguments(deltas, call.index, suffix)
                self._stream_call = None
            self._stream_tools_closed = True
            pos = m_tools_close.end()
        self._stream_tool_idx = pos
        return deltas

    def extract_tool_calls(
        self, model_output: str, request: ChatCompletionRequest
    ) -> ExtractedToolCallInformation:
        m_open = self._tools_open_re.search(model_output)
        if m_open is None:
            # no tools channel -> content is the response channel (unwrapped)
            return ExtractedToolCallInformation(
                tools_called=False,
                tool_calls=[],
                content=self._content(model_output, model_output),
            )
        try:
            before = model_output[: m_open.start()]
            start = m_open.end()
            m_close = self._tools_close_re.search(model_output, start)
            section = (
                model_output[start:]
                if m_close is None
                else model_output[start : m_close.start()]
            )

            tool_calls = [
                tc
                for m in self._call_re.finditer(section)
                if (tc := self._decode_call(m["attrs"], m["body"])) is not None
            ]
            if not tool_calls:
                return ExtractedToolCallInformation(
                    tools_called=False,
                    tool_calls=[],
                    content=self._content(model_output, before),
                )
            return ExtractedToolCallInformation(
                tools_called=True,
                tool_calls=tool_calls,
                content=self._content(model_output, before),
            )
        except Exception:
            logger.exception("Error extracting K3 tool calls.")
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
        content = self._extract_response_content(current_text)
        m_tools = self._tools_open_re.search(current_text)
        if m_tools is None:
            return DeltaMessage(content=content) if content else None

        self._stream_tool_idx = max(self._stream_tool_idx, m_tools.end())
        deltas = self._stream_tool_calls(current_text)
        if not deltas:
            return DeltaMessage(content=content) if content else None
        return DeltaMessage(content=content, tool_calls=deltas)
