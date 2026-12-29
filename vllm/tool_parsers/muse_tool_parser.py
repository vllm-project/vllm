# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ATEM tool-call parser for Muse (Muse Spark and Muse Glimmer).

Port of the `response_schema` tool-call contract from the HuggingFace Muse
Glimmer export (`convert_muse_glimmer_weights_to_hf.py`:
`MUSE_GLIMMER_RESPONSE_SCHEMA`), which Muse Spark shares.

Muse emits tool calls in an XML-ish ATEM format inside channel-scoped messages:

    <|start|>assistant to=self<|message|>...reasoning...<|eom|>
    <|start|>assistant to=<tool>.<fn><|message|>
        <atem:function_calls>
        <atem:invoke name="tool.fn">
        <atem:parameter name="arg">value</atem:parameter>
        </atem:invoke>
        </atem:function_calls><|eom|>            # non-final call
    <|start|>assistant to=user<|message|>...final answer...<|eot|>

`to=commentary` messages are user-visible updates between tool calls, and
like `to=user` messages they are content; `to=developer` messages are
dropped. Channel scoping is essential: an `<atem:invoke>` echoed inside a
`to=self` reasoning block or a `to=user` final answer must NOT be parsed as
a real tool call.

Rather than *subtracting* reasoning/answer spans with regex substitutions (the
approach the HF `response_schema` uses, which is safe only on a complete,
well-formed turn), this parser *segments* the output into messages and then
*selects* the tool-channel bodies. On a complete turn the two are equivalent;
on a truncated or damaged turn, subtraction can delete a valid tool call
(an unterminated `to=self` block makes the non-greedy strip run to the next
`<|eom|>`, which belongs to the tool-call message) whereas selection cannot.

Usage: `--enable-auto-tool-choice --tool-call-parser muse`
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import regex as re
from openai.types.responses import ToolChoiceCustom, ToolChoiceFunction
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
    ChatCompletionNamedToolChoiceParam,
    ChatCompletionRequest,
)
from vllm.entrypoints.openai.responses.protocol import ResponsesRequest
from vllm.logger import init_logger
from vllm.renderers.chat_utils import make_tool_call_id
from vllm.tool_parsers.abstract_tool_parser import (
    Tool,
    ToolParser,
)
from vllm.tool_parsers.schema_types import (
    ParameterTypes,
    ParameterTypesCache,
    convert_value,
)

logger = init_logger(__name__)


@dataclass
class _StreamInvoke:
    """One invoke re-derived from the cumulative text.

    ``name`` is None for an open tag without a usable name attribute; such
    entries are scanned (so later invokes are found) but never emitted.
    ``args`` is the canonical arguments JSON built so far: it is always a
    prefix of the value the next delta will compute (it only ever grows),
    and ends with the closing brace exactly once the invoke is closed.
    """

    name: str | None
    args: str = ""
    closed: bool = False


class _StreamCallState:
    """Emission cursor for one invoke (parallel to the scan entries)."""

    __slots__ = ("tc_id", "index", "args_emitted", "name")

    def __init__(self, tc_id: str, index: int, name: str) -> None:
        self.tc_id = tc_id
        self.index = index
        self.args_emitted = 0
        self.name = name

# --- Message framing -------------------------------------------------------
# An assistant message header. All three parts are optional except the
# <|message|> terminator:
#   "<|start|>assistant to=get_weather<|message|>"  -- after an <|eom|> boundary
#   " to=self<|message|>"                           -- first message of a turn
#                                                      (the prompt already ended
#                                                      with "<|start|>assistant")
#   "<|message|>"                                   -- bare recipient (CoT,
#                                                      treated as reasoning)
_MSG_HEADER_RE = re.compile(
    r"(?:<\|start\|>\s*assistant)?[^\S\n]*(?:to=(?P<rcpt>[A-Za-z0-9_.\-]+))?<\|message\|>"
)
_MSG_END_RE = re.compile(r"<\|eom\|>|<\|eot\|>")

# Structural markers that must never reach the client. A streamed body is held
# back by up to len(marker)-1 characters so a marker split across two chunks is
# not emitted as content.
_STRUCTURAL_MARKERS = ("<|eom|>", "<|eot|>", "<|start|>", "<|message|>")
_MAX_MARKER_LEN = max(len(m) for m in _STRUCTURAL_MARKERS)
# A trailing " to=NAME" that could still grow into a bare message header (the
# first message of a turn has no <|start|> prefix -- the prompt ends with
# "<|start|>assistant", so the model's first emitted text is " to=self<|message|>").
_OPEN_TAIL_TO_RE = re.compile(r"[^\S\n]+to=[A-Za-z0-9_.\-]*$")

# --- Tool-call extraction (unchanged from MUSE_GLIMMER_RESPONSE_SCHEMA) -------------
_INVOKE_RE = re.compile(r"(<atem:invoke\b.*?</atem:invoke>)", re.DOTALL)
# `[^<>]` stops each attribute scan at the next tag, keeping the match linear.
_NAME_RE = re.compile(r'<atem:invoke\b[^<>]*?\bname="([^"]+)"')
_PARAM_RE = re.compile(
    r'<atem:parameter\b[^<>]*?\bname="(?P<key>[^"]+)"[^<>]*?>(?P<value>.*?)</atem:parameter>',
    re.DOTALL,
)
_FUNCTION_CALLS_OPEN = "<atem:function_calls>"

# --- Streaming scanner (partial-invoke support) ------------------------------
# A COMPLETE open tag: element name, attributes containing no angle brackets,
# and the closing angle. An open tag still being written (no closing angle
# yet) does not match, so it is held back for free.
_INVOKE_OPEN_RE = re.compile(r"<atem:invoke\b[^<>]*>")
_PARAM_OPEN_RE = re.compile(r"<atem:parameter\b[^<>]*>")
_NAME_ATTR_RE = re.compile(r'\bname="([^"]+)"')
_PARAM_CLOSE = "</atem:parameter>"
_INVOKE_CLOSE = "</atem:invoke>"
# A still-open parameter value is terminated ONLY by these two tags, so its
# tail may be held back while it still prefixes one of them; once the final
# angle bracket arrives the same text is a close tag, not value text.
_CLOSE_MARKERS = (_PARAM_CLOSE, _INVOKE_CLOSE)
_MAX_CLOSE_LEN = max(len(m) for m in _CLOSE_MARKERS)


def _trailing_partial_close_len(text: str) -> int:
    """Length of the longest suffix of *text* that prefixes a close tag."""
    max_overlap = min(len(text), _MAX_CLOSE_LEN - 1)
    for overlap in range(max_overlap, 0, -1):
        suffix = text[-overlap:]
        if any(marker.startswith(suffix) for marker in _CLOSE_MARKERS):
            return overlap
    return 0


def _json_unquoted(s: str) -> str:
    """JSON-escape *s* without the surrounding quotes.

    Using the standard encoder (rather than hand-rolled escaping) keeps
    streamed string fragments byte-identical to what the buffered path's
    final ``json.dumps`` would produce.
    """
    return json.dumps(s, ensure_ascii=False)[1:-1]


def _iter_invoke_params(block: str) -> Iterator[tuple[str, str]]:
    """Yield ``(key, raw)`` parameter pairs from one complete invoke block.

    A parameter value normally ends at its own close tag. The model
    sometimes omits the close tag of the FINAL parameter and closes the
    invoke instead; that value is recovered here (dropping the one
    separating newline) so the buffered result keeps a call that would
    otherwise be silently lost. A parameter open tag without a name
    attribute is skipped, matching the previous regex behaviour.
    """
    open_m = _INVOKE_OPEN_RE.match(block)
    if open_m is None:
        return
    close_at = block.rfind(_INVOKE_CLOSE)
    pos = open_m.end()
    while True:
        po = _PARAM_OPEN_RE.search(block, pos)
        if po is None or po.start() >= close_at:
            return
        name_m = _NAME_ATTR_RE.search(po.group(0))
        if name_m is None:
            pos = po.end()
            continue
        key = name_m.group(1)
        value_start = po.end()
        pc = block.find(_PARAM_CLOSE, value_start)
        if pc != -1 and pc < close_at:
            yield key, block[value_start:pc]
            pos = pc + len(_PARAM_CLOSE)
        else:
            raw = block[value_start:close_at]
            if raw.endswith("\n"):
                raw = raw[:-1]
            yield key, raw
            return


def _decode_value(raw: str):
    """JSON-decode a parameter value when possible, else keep the raw string.

    Mirrors the schema's `x-parser: json` with `allow_non_json: True`.
    """
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return raw


def _iter_messages(text: str) -> Iterator[tuple[str | None, str, bool]]:
    """Segment *text* into assistant messages.

    Yields `(recipient, body, closed)` per message, where `recipient` is
    `None` for a bare `<|message|>` header and `closed` is False for a
    message that has not (yet) seen `<|eom|>` / `<|eot|>`.

    A message is also terminated by the start of the NEXT header. Without that,
    a reasoning block whose `<|eom|>` is missing (truncation, or a chunk
    dropped at the reasoning -> tool transition) would absorb the tool-call
    message that follows it and the call would be lost -- the same defect the
    subtractive regexes have.
    """
    pos = 0
    while pos < len(text):
        header = _MSG_HEADER_RE.search(text, pos)
        if header is None:
            return
        body_start = header.end()
        end = _MSG_END_RE.search(text, body_start)
        nxt = _MSG_HEADER_RE.search(text, body_start)
        body_end = end.start() if end is not None else len(text)
        closed = end is not None
        if nxt is not None and nxt.start() < body_end:
            body_end = nxt.start()
            closed = False
            next_pos = nxt.start()
        else:
            next_pos = end.end() if end is not None else len(text)
        body = text[body_start:body_end]
        # A body can never legitimately contain <|start|>. Seeing one means the
        # next header is only partially generated (its <|message|> has not
        # arrived), so the regex above could not recognise it yet. Cut there,
        # otherwise the streamed body would grow to include the next header and
        # then shrink back once it completes.
        start_tok = body.find("<|start|>")
        if start_tok != -1:
            body = body[:start_tok]
            closed = False
        yield header.group("rcpt"), body, closed
        pos = next_pos


def _trailing_partial_marker_len(text: str) -> int:
    """Length of the longest suffix of *text* that prefixes a structural marker."""
    max_overlap = min(len(text), _MAX_MARKER_LEN - 1)
    for overlap in range(max_overlap, 0, -1):
        suffix = text[-overlap:]
        if any(marker.startswith(suffix) for marker in _STRUCTURAL_MARKERS):
            return overlap
    return 0


def _safe_open_body(body: str) -> str:
    """Trim the tail of a still-growing body to what is safe to emit now.

    Holds back anything that could still turn out to be structural, so the
    emitted prefix only ever grows. Chunks under speculative decoding are large
    enough that markers routinely straddle them.
    """
    tail_to = _OPEN_TAIL_TO_RE.search(body)
    if tail_to is not None:
        return body[: tail_to.start()]
    partial = _trailing_partial_marker_len(body)
    return body[: len(body) - partial] if partial else body


class MuseToolParser(ToolParser):
    _preserve_string_parameters = True
    _reasoning_recipients: tuple[str | None, ...] = (None, "self")
    _content_recipients: tuple[str | None, ...] = ("user", "commentary")
    _non_tool_recipients: tuple[str, ...] = ("self", "user", "commentary", "developer")

    # Muse emits ATEM markup around tool-call arguments. The generic
    # named/required tool_choice path in vllm/parser/abstract_parser.py assigns
    # the raw model text straight to FunctionCall.arguments, which leaks that
    # framing and yields invalid JSON; the "required" branch then silently
    # swallows the ValidationError and returns tool_calls=null. Opting out
    # routes named/required through extract_tool_calls /
    # extract_tool_calls_streaming -- the same path "auto" already uses.
    supports_required_and_named = False

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        tools: list[Tool] | None = None,
    ) -> None:
        super().__init__(tokenizer, tools)
        self._parameter_types_cache = ParameterTypesCache()
        # Streaming cursors. vLLM constructs one ToolParser per request, so
        # instance state is per-stream.
        self._streamed_content_len: int = 0
        self._streamed_reasoning_len: int = 0
        self._emitted_tool_calls: int = 0
        # Per-invoke emission state, parallel to the scan entries: entry i
        # holds the call state for the i-th invoke seen (None while it is
        # still skipped/unemitted). Invokes only ever appear at the end of
        # the list, so the alignment is stable across deltas.
        self._stream_state: list[_StreamCallState | None] = []
        # Next OpenAI tool-call index to hand out (one per EMITTED call).
        self._stream_index: int = 0
        # Serialized ``"key": value`` fragments for completed parameters,
        # keyed by (invoke, parameter position, key, raw value, allowed
        # schema types). The scanner re-derives every invoke from the
        # cumulative text on each delta, so without this a completed
        # parameter would be re-decoded and re-serialized on every
        # subsequent delta.
        self._param_part_cache: dict[
            tuple[int, int, str, str, frozenset[str] | None], str
        ] = {}

    def adjust_request(
        self, request: ChatCompletionRequest | ResponsesRequest
    ) -> ChatCompletionRequest | ResponsesRequest:
        """Force special tokens through, and keep JSON guided decoding off.

        `skip_special_tokens` defaults to True on both ChatCompletionRequest
        and ResponsesRequest. Every rule in this parser keys off `<|message|>`
        / `<|eom|>` / `<|eot|>` / `<|start|>`, so with the default the
        channel framing is stripped before we see it: message segmentation
        finds nothing, reasoning-channel invokes are indistinguishable from real
        ones, and the raw ATEM markup falls through to the client as content.
        Set it unconditionally and FIRST -- not only for tools requests, and not
        relying on the reasoning parser to have set it.

        For required/named `tool_choice` the base hook installs a JSON schema
        constraint (ToolParser.adjust_request -> get_json_schema_from_tools).
        Muse emits ATEM XML, so under that constraint it writes JSON *inside*
        the tool channel -- `<atem:function_calls>[{"name": ...`  -- with no
        `<atem:invoke>` for this parser to find. Skip the base hook so those
        choices decode natively, the same as "auto".
        """
        request.skip_special_tokens = False

        tool_choice = getattr(request, "tool_choice", None)
        if request.tools and (
            tool_choice == "required"
            or isinstance(
                tool_choice,
                (
                    ChatCompletionNamedToolChoiceParam,
                    ToolChoiceFunction,
                    ToolChoiceCustom,
                ),
            )
        ):
            return request
        return super().adjust_request(request)

    # ---------------- channel selection ----------------

    @classmethod
    def _tool_channel_text(cls, text: str) -> str:
        """Concatenate the bodies of messages addressed to a tool.

        Falls back to the whole text when no message header is present at all --
        that means the framing never reached us (`skip_special_tokens` was on,
        or the chunk carrying the header was dropped upstream), and scanning
        everything is strictly better than returning nothing.
        """
        bodies = [
            body
            for rcpt, body, _closed in _iter_messages(text)
            if rcpt is not None and rcpt not in cls._non_tool_recipients
        ]
        if bodies:
            return "\n".join(bodies)
        if _MSG_HEADER_RE.search(text) is None and (
            _FUNCTION_CALLS_OPEN in text or "<atem:invoke" in text
        ):
            logger.warning(
                "Muse: ATEM markup with no channel framing; "
                "is skip_special_tokens enabled upstream?"
            )
            return text
        return ""

    @classmethod
    def _visible_channels(cls, text: str) -> tuple[str, str, bool, bool]:
        """Return `(content, reasoning, content_open, reasoning_open)`.

        The `*_open` flags say whether that channel's LAST message is still
        being generated; only then must the caller hold back a partial
        structural marker. Tracking them per channel matters: a closed
        reasoning block whose text happens to end in `<` would otherwise stay
        permanently truncated while a later content message is open.
        """
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        content_open = False
        reasoning_open = False
        for rcpt, body, closed in _iter_messages(text):
            if rcpt in cls._reasoning_recipients:
                reasoning_parts.append(body)
                reasoning_open = not closed
            elif rcpt in cls._content_recipients:
                content_parts.append(body)
                content_open = not closed
        return (
            "".join(content_parts),
            "".join(reasoning_parts),
            content_open,
            reasoning_open,
        )

    # ---------------- tool name binding ----------------

    @staticmethod
    def _registered_names(request: ChatCompletionRequest | None) -> set[str]:
        """Names of the tools the client registered on this request."""
        names: set[str] = set()
        tools = getattr(request, "tools", None) if request is not None else None
        for t in tools or []:
            fn = getattr(t, "function", None) or t
            name = getattr(fn, "name", None)
            if name is None and isinstance(fn, dict):
                name = fn.get("name")
            if name:
                names.add(name)
        return names

    def _parameter_types(
        self, request: ChatCompletionRequest | ResponsesRequest | None
    ) -> dict[str, ParameterTypes]:
        if not self._preserve_string_parameters:
            return {}  # MuseGlimmer keeps legacy decoding, so it never walks.
        return self._parameter_types_cache.for_tools(getattr(request, "tools", None))

    @staticmethod
    def _normalize_name(emitted: str, registered: set[str]) -> str:
        """Map an emitted ATEM invoke name back to a registered tool name.

        When a client registers a BARE name (e.g. `get_weather`) the shipped
        chat template renders the valid recipient as `"get_weather.*"`, and
        the model fills in the `*`: with the name again
        (`get_weather.get_weather`), but also with a parameter, a verb or
        nothing (`get_weather.city`, `get_weather.fetch`, `get_weather.`).
        The doubled form always collapses to the registered head. Any other
        suffix collapses only when no registered name lives under `head.`:
        with `get_weather.temperature` also registered, `get_weather.fetch`
        may mean a missing sibling, not the bare tool.

        Anything else is passed through unchanged. Matching on the trailing
        segment alone is NOT safe -- an emitted `weather.get` against a
        registered `{calendar.get}` has a unique leaf match and would silently
        dispatch the wrong tool.
        """
        if not registered or emitted in registered:
            return emitted
        head, sep, tail = emitted.partition(".")
        if (
            sep
            and head in registered
            and (
                head == tail
                or not any(name.startswith(f"{head}.") for name in registered)
            )
        ):
            logger.debug("Muse: mapped emitted tool name %r to %r.", emitted, head)
            return head
        logger.warning(
            "Muse: emitted tool name %r does not match any registered tool; "
            "passing through unchanged.",
            emitted,
        )
        return emitted

    @classmethod
    def _parse_tool_calls(
        cls,
        text: str,
        registered: set[str] | None = None,
        types: dict[str, ParameterTypes] | None = None,
    ) -> list[ToolCall]:
        registered = registered or set()
        scoped = cls._tool_channel_text(text)
        tool_calls: list[ToolCall] = []
        for invoke in _INVOKE_RE.findall(scoped):
            name_m = _NAME_RE.search(invoke)
            if not name_m:
                continue
            name = cls._normalize_name(name_m.group(1), registered)
            props, extra = (types or {}).get(name, ({}, None))
            args: dict = {}
            for key, raw in _iter_invoke_params(invoke):
                args[key] = convert_value(raw, props.get(key, extra), _decode_value)
            tool_calls.append(
                ToolCall(
                    function=FunctionCall(
                        name=name,
                        arguments=json.dumps(args, ensure_ascii=False),
                    )
                )
            )
        return tool_calls

    @classmethod
    def _extract_content(cls, text: str) -> str | None:
        """Return the user-facing body, or the raw text when unframed."""
        content, reasoning, _c_open, _r_open = cls._visible_channels(text)
        if content:
            return content
        # No framing at all -> the whole thing is plain content.
        if not reasoning and _MSG_HEADER_RE.search(text) is None:
            return text or None
        return None

    # ---------------- streaming scanner ----------------

    @staticmethod
    def _param_part(
        key: str, raw: str, props: dict[str, set[str] | None], extra: set[str] | None
    ) -> str:
        """One finalized ``"key": value`` JSON member for a complete value."""
        value = convert_value(raw, props.get(key, extra), _decode_value)
        return (
            json.dumps(key, ensure_ascii=False)
            + ": "
            + json.dumps(value, ensure_ascii=False)
        )

    def _cached_param_part(
        self,
        invoke_index: int,
        param_index: int,
        key: str,
        raw: str,
        props: dict[str, set[str] | None],
        extra: set[str] | None,
    ) -> str:
        """``_param_part`` for a completed parameter, decoded at most once.

        A completed parameter's raw value is fixed by its close tag, and
        the scan is deterministic left-to-right, so the (invoke, position,
        key, raw, allowed-types) tuple identifies the same fragment on
        every re-scan. The allowed types are part of the key because
        decoding depends on them (a schema-string value keeps its raw
        text); keying on the raw value alone would return a stale
        fragment if the request schema ever changed mid-stream.
        """
        allowed = props.get(key, extra)
        cache_key = (
            invoke_index,
            param_index,
            key,
            raw,
            frozenset(allowed) if allowed is not None else None,
        )
        cached = self._param_part_cache.get(cache_key)
        if cached is None:
            cached = self._param_part(key, raw, props, extra)
            self._param_part_cache[cache_key] = cached
        return cached

    def _scan_stream_invokes(
        self,
        text: str,
        registered: set[str],
        types: dict[str, ParameterTypes],
        stream_types: dict[str, ParameterTypes],
        prev_state: list[_StreamCallState | None],
    ) -> list[_StreamInvoke]:
        """Re-derive every invoke seen so far (open or closed) from *text*.

        Entries only ever appear at the end of the list and an entry's
        ``args`` only ever grows, so the per-entry cursors stay valid across
        deltas. A parameter value ends at its own close tag -- or at the
        invoke close tag, which recovers a final parameter whose close the
        model omitted (dropping the one separating newline, the same rule as
        the buffered path) -- so an invoke open tag written INSIDE a still
        open value (e.g. file content containing ATEM markup) is value text,
        not a new invoke.

        ``prev_state`` supplies the normalized name of already-emitted
        invokes so ``_normalize_name`` (and its warning) runs exactly once,
        when the invoke first appears.
        """
        entries: list[_StreamInvoke] = []
        n = len(text)
        pos = 0
        i = 0
        while True:
            open_m = _INVOKE_OPEN_RE.search(text, pos)
            if open_m is None:
                break
            name_m = _NAME_ATTR_RE.search(open_m.group(0))
            raw_name = name_m.group(1) if name_m else None
            prev = prev_state[i] if i < len(prev_state) else None
            name = prev.name if prev is not None else (
                self._normalize_name(raw_name, registered) if raw_name else None
            )
            # ``types`` is the decode semantics of the buffered path
            # (walked for Muse, legacy/no-schema for Glimmer); ``stream_types``
            # is non-empty only when raw string values may stream incrementally
            # (i.e. string parameters are preserved). For Glimmer, string
            # parameters therefore stay buffered and are decoded exactly as
            # the buffered path decodes them, while the name still streams.
            props, extra = (types or {}).get(name, ({}, None)) if name else ({}, None)
            stream_props, stream_extra = (
                (stream_types or {}).get(name, ({}, None)) if name else ({}, None)
            )

            close_at = text.find(_INVOKE_CLOSE, open_m.end())
            parts: list[str] = []
            open_key: str | None = None
            open_raw = ""
            invoke_closed = False
            param_index = 0
            scan_pos = open_m.end()
            while True:
                po = _PARAM_OPEN_RE.search(text, scan_pos)
                if po is None:
                    # No more parameters: the invoke is closed iff its close
                    # tag has arrived; the rest of the message is free text.
                    invoke_closed = close_at != -1
                    scan_pos = (close_at + len(_INVOKE_CLOSE)) if invoke_closed else n
                    break
                if close_at != -1 and po.start() >= close_at:
                    # The invoke closed before this open tag: it belongs to a
                    # later invoke (or is garbage after a closed invoke).
                    invoke_closed = True
                    scan_pos = close_at + len(_INVOKE_CLOSE)
                    break
                key_m = _NAME_ATTR_RE.search(po.group(0))
                if key_m is None:
                    # Open tag without a name attribute: skip it, matching
                    # the buffered path's regex behaviour.
                    scan_pos = po.end()
                    continue
                key = key_m.group(1)
                value_start = po.end()
                pc = text.find(_PARAM_CLOSE, value_start)
                if pc != -1 and (close_at == -1 or pc < close_at):
                    parts.append(
                        self._cached_param_part(
                            i, param_index, key, text[value_start:pc], props, extra
                        )
                    )
                    param_index += 1
                    scan_pos = pc + len(_PARAM_CLOSE)
                else:
                    if close_at != -1 and (pc == -1 or pc > close_at):
                        # The model omitted this parameter's close tag and
                        # closed the invoke instead: recover the value.
                        raw = text[value_start:close_at]
                        if raw.endswith("\n"):
                            raw = raw[:-1]
                        parts.append(
                            self._cached_param_part(
                                i, param_index, key, raw, props, extra
                            )
                        )
                        param_index += 1
                        invoke_closed = True
                        scan_pos = close_at + len(_INVOKE_CLOSE)
                    else:
                        # The value is still growing (no invoke close yet).
                        raw = text[value_start:n]
                        if stream_props.get(key, stream_extra) == {"string"}:
                            # Hold back a trailing fragment that could still
                            # turn out to be a close tag split across deltas
                            # (the value ends at a close tag, so a partial
                            # close at the tail is not value text yet), then
                            # hold back one trailing newline: if the invoke
                            # close follows, it was a separator and is
                            # dropped; otherwise it is emitted as value text
                            # on the next delta.
                            partial = _trailing_partial_close_len(raw)
                            held = raw[: len(raw) - partial] if partial else raw
                            if held.endswith("\n"):
                                held = held[:-1]
                            open_key = key
                            open_raw = held
                        # Non-string parameters stay buffered until complete.
                        scan_pos = n
                    break

            args = ""
            if parts:
                args += ",".join(parts)
            if open_key is not None:
                if args:
                    args += ","
                args += (
                    json.dumps(open_key, ensure_ascii=False)
                    + ": \""
                    + _json_unquoted(open_raw)
                )
            if invoke_closed:
                args += "}"
            args = "{" + args

            entries.append(_StreamInvoke(name=name, args=args, closed=invoke_closed))
            i += 1
            pos = scan_pos
        return entries

    # ---------------- non-streaming ----------------

    def extract_tool_calls(
        self, model_output: str, request: ChatCompletionRequest
    ) -> ExtractedToolCallInformation:
        if (
            _FUNCTION_CALLS_OPEN not in model_output
            and "<atem:invoke" not in model_output
        ):
            return ExtractedToolCallInformation(
                tools_called=False,
                tool_calls=[],
                content=self._extract_content(model_output),
            )
        try:
            registered = self._registered_names(request)
            tool_calls = self._parse_tool_calls(
                model_output, registered, self._parameter_types(request)
            )
            if not tool_calls:
                # A tool block was opened but no COMPLETE
                # <atem:invoke>...</atem:invoke> parsed -- typically a truncated
                # call (finish_reason='length'/abort). Log it: silently
                # returning "no tool call" here is indistinguishable from the
                # model choosing not to call one, which makes this failure mode
                # invisible in production.
                logger.warning(
                    "Muse: tool channel opened but no complete <atem:invoke> "
                    "parsed (truncated tool call?); returning content only."
                )
                return ExtractedToolCallInformation(
                    tools_called=False,
                    tool_calls=[],
                    content=self._extract_content(model_output),
                )
            return ExtractedToolCallInformation(
                tools_called=True,
                tool_calls=tool_calls,
                content=self._extract_content(model_output),
            )
        except Exception:
            logger.exception("Error extracting Muse ATEM tool calls.")
            return ExtractedToolCallInformation(
                tools_called=False, tool_calls=[], content=model_output
            )

    # ---------------- streaming ----------------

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
        """Incremental ATEM streaming for tool calls AND content.

        This parser owns every delta once reasoning has ended: in
        vllm/parser/abstract_parser.py::parse_delta the "pass through as
        content" fallback is guarded by `not self._in_tool_call_phase(state)`,
        and `_in_tool_call_phase` is simply `tool_parser is not None and
        state.reasoning_ended`. So with a tool parser loaded that fallback is
        dead code, and returning None here DISCARDS the delta. Anything we do
        not emit -- including the `to=user` final answer -- never reaches the
        client. Hence content is emitted here, not left to the reasoning parser.

        Tool calls stream incrementally: the name is emitted once the invoke
        open tag is complete, string-only parameters stream as escaped
        JSON-string fragments as their values arrive, and other parameters
        are flushed once complete (decoded as the buffered path decodes
        them). Everything is re-derived from the cumulative text each delta,
        so the emitted prefix only ever grows and the concatenated fragments
        equal the non-streaming result.
        """
        if not previous_text:
            # First delta of the tool phase (parse_delta resets previous_text
            # to "" when it hands the stream over). Reset the cursors.
            self._streamed_content_len = 0
            self._streamed_reasoning_len = 0
            self._emitted_tool_calls = 0
            self._stream_state = []
            self._stream_index = 0
            self._param_part_cache = {}

        try:
            registered = self._registered_names(request)
            types = self._parameter_types(request)
            # Raw string streaming is only sound when string parameters are
            # preserved verbatim (Muse). Glimmer keeps legacy decoding, so
            # its string parameters are buffered and decoded on completion
            # exactly as the buffered path decodes them.
            stream_types = types if self._preserve_string_parameters else {}
            entries = self._scan_stream_invokes(
                self._tool_channel_text(current_text),
                registered,
                types,
                stream_types,
                self._stream_state,
            )
            content, reasoning, content_open, reasoning_open = self._visible_channels(
                current_text
            )

            # Trim the tail of a channel that is still growing, so the emitted
            # prefix never shrinks between deltas.
            if content_open:
                content = _safe_open_body(content)
            if reasoning_open:
                reasoning = _safe_open_body(reasoning)

            content_delta = content[self._streamed_content_len :]
            reasoning_delta = reasoning[self._streamed_reasoning_len :]

            # Invokes only ever appear at the end of the entry list, and an
            # entry's args only ever grow, so the parallel state list stays
            # aligned; pad it for new entries.
            if len(self._stream_state) < len(entries):
                self._stream_state += [None] * (len(entries) - len(self._stream_state))

            tool_deltas: list[DeltaToolCall] = []
            emitted = 0
            for i, entry in enumerate(entries):
                if entry.name is None:
                    continue  # open tag without a usable name: never emitted
                # A bare "{" (open tag complete, no parameter yet) carries no
                # information: emit it as "no arguments yet", like the Rust
                # frontend's name-only delta.
                eff = entry.args
                if not entry.closed and eff == "{":
                    eff = ""
                st = self._stream_state[i]
                if st is None:
                    st = _StreamCallState(
                        make_tool_call_id(), self._stream_index, entry.name
                    )
                    self._stream_index += 1
                    self._stream_state[i] = st
                    st.args_emitted = len(eff)
                    tool_deltas.append(
                        DeltaToolCall(
                            index=st.index,
                            type="function",
                            id=st.tc_id,
                            function=DeltaFunctionCall(
                                name=entry.name,
                                arguments=eff or None,
                            ).model_dump(exclude_none=True),
                        )
                    )
                    emitted += 1
                else:
                    new_args = eff[st.args_emitted :]
                    if new_args:
                        tool_deltas.append(
                            DeltaToolCall(
                                index=st.index,
                                function=DeltaFunctionCall(
                                    arguments=new_args,
                                ).model_dump(exclude_none=True),
                            )
                        )
                    st.args_emitted = len(eff)
                    emitted += 1

            # A delta may carry both the tail of an active tool call
            # (typically its closing `}`) and the start of the following
            # `to=user` reply. Emit both in one DeltaMessage: Chat clients
            # take content and tool_calls as separate fields, and
            # Responses' split_delta orders a nameless continuation
            # fragment before content. Deferring the content here would
            # lose it if this delta is the last one (there is no flush
            # hook for this parser), so never hold content back.
            if not content_delta and not reasoning_delta and not tool_deltas:
                return None

            self._streamed_content_len = len(content)
            self._streamed_reasoning_len = len(reasoning)
            self._emitted_tool_calls = emitted

            message = DeltaMessage()
            if content_delta:
                message.content = content_delta
            if reasoning_delta:
                message.reasoning = reasoning_delta
            if tool_deltas:
                message.tool_calls = tool_deltas
            return message
        except Exception:
            logger.exception("Error extracting Muse ATEM streaming tool calls.")
            return None
