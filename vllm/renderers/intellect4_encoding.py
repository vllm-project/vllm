# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""INTELLECT-4 chat format: render messages to token ids.

INTELLECT-4 has no Jinja chat template. A conversation alternates environment
blocks and agent turns, and every tag is one special token of the INTELLECT-4
tokenizer::

    <bos><｜environment｜>
      <｜system｜><｜metadata｜>{"depth": 128}</｜metadata｜>
        <｜tool｜><｜name｜>bash</｜name｜>
          <｜content｜>{"description": ..., "parameters": ...}</｜content｜>
        </｜tool｜>
        <｜content｜>You are ...</｜content｜>
      </｜system｜>
      <｜user｜><｜content｜>Fix the bug.</｜content｜></｜user｜>
    </｜environment｜>
    reasoning<｜user｜><｜content｜>On it.</｜content｜></｜user｜>
      <｜tool｜><｜name｜>bash</｜name｜><｜content｜>
        <｜arg｜><｜name｜>command</｜name｜><｜content｜>ls -la</｜content｜></｜arg｜>
      </｜content｜></｜tool｜>
    <｜return｜>
    <｜environment｜>
      <｜tool｜><｜name｜>bash</｜name｜><｜content｜>a.py</｜content｜></｜tool｜>
    </｜environment｜>
    reasoning...

(Line breaks and indentation are for reading only; nothing separates the tags.)

- The first system item opens with a JSON `<｜metadata｜>` object holding the
  reasoning depth budget: a positive number, or low/high/max = 16/32/128.
  `None` leaves the key out.
- The environment holds `system`, `user` and `tool` (output) items.
  Consecutive non-assistant messages share one block. A message's `name`
  becomes its `<｜name｜>`, except a leading system message's, which is
  dropped: that item holds the metadata and tools. A tool output's
  `<｜name｜>` is the name of the tool that produced it.
- The agent turn is implicit, so there is no generation prompt. Untagged text
  is reasoning, `<｜user｜>` carries the user-visible message, `<｜tool｜>` a
  tool call, and `<｜return｜>` yields control to the environment: it is the
  stop token.
- An assistant message renders as its reasoning, then its content as a
  `<｜user｜>` message (none when empty), then its tool calls.
- String arguments render raw and other values as JSON, so a string argument
  never needs escaping. `vllm/parser/intellect4.py` types them back by the
  tool's parameter schema.
- Text is encoded with special-token splitting: a literal `<｜user｜>` in any
  content is plain text, never the tag token.

This is the format of the INTELLECT-4 training renderer (`Intellect4Renderer`);
a served prompt has exactly the token ids the model was trained on.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

BOS = "<｜begin▁of▁sentence｜>"


def open_tag(name: str) -> str:
    return f"<｜{name}｜>"


def close_tag(name: str) -> str:
    return f"</｜{name}｜>"


RETURN = open_tag("return")
ELEMENTS = (
    "environment",
    "system",
    "user",
    "tool",
    "name",
    "content",
    "metadata",
    "arg",
)
TAGS = tuple(tag for name in ELEMENTS for tag in (open_tag(name), close_tag(name))) + (
    RETURN,
)
"""The format's tags, each one special token of the INTELLECT-4 tokenizer."""

ENVIRONMENT_ROLES = {
    "system": "system",
    "developer": "system",
    "user": "user",
    "tool": "tool",
}
DEPTH_ALIASES = {"low": 16, "high": 32, "max": 128}
DEFAULT_DEPTH = "max"


def resolve_depth(depth: object) -> int | float | None:
    """The depth budget for an alias or a positive number; `None` for no depth.

    A whole float returns as an int, as the training renderer writes it.
    """
    if depth is None:
        return None
    if isinstance(depth, str):
        if depth not in DEPTH_ALIASES:
            raise ValueError(
                f"Invalid depth {depth!r}: use one of {sorted(DEPTH_ALIASES)} "
                "or a positive number."
            )
        return DEPTH_ALIASES[depth]
    if (
        isinstance(depth, bool)
        or not isinstance(depth, (int, float))
        or (isinstance(depth, float) and not math.isfinite(depth))
        or depth <= 0
    ):
        raise ValueError(
            f"Invalid depth {depth!r}: use one of {sorted(DEPTH_ALIASES)} "
            "or a positive number."
        )
    if isinstance(depth, int):
        return depth
    return int(depth) if depth.is_integer() else depth


class Intellect4Tokenizer(Protocol):
    """What the format needs from a tokenizer."""

    def encode_text(self, text: str) -> list[int]:
        """Encode `text` with no added tokens, splitting special-token
        spellings into plain text."""
        ...


@dataclass(frozen=True)
class Intellect4SpecialTokens:
    """The ids of the format's special tokens, resolved from a vocabulary."""

    bos: int
    return_: int
    open: Mapping[str, int]
    close: Mapping[str, int]

    @classmethod
    def from_token_lookup(
        cls, token_to_id: Callable[[str], int | None]
    ) -> Intellect4SpecialTokens:
        def lookup(token: str) -> int:
            token_id = token_to_id(token)
            if token_id is None:
                raise ValueError(
                    f"Missing one of the INTELLECT-4 special tokens: {token!r}."
                )
            return token_id

        return cls(
            bos=lookup(BOS),
            return_=lookup(RETURN),
            open={name: lookup(open_tag(name)) for name in ELEMENTS},
            close={name: lookup(close_tag(name)) for name in ELEMENTS},
        )


def _text(message: Mapping[str, Any]) -> str:
    content = message.get("content")
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []
    for part in content:
        # The Responses API sends its text as `input_text`/`output_text`.
        if part.get("type") not in ("text", "input_text", "output_text"):
            raise TypeError(
                f"INTELLECT-4 renders text only, got a {part.get('type')!r} part."
            )
        parts.append(part["text"])
    return "".join(parts)


def _function(spec: Any) -> Mapping[str, Any]:
    if isinstance(spec, Mapping) and isinstance(spec.get("function"), Mapping):
        return spec["function"]
    if not isinstance(spec, Mapping):
        raise TypeError("Tool definitions and tool calls must be mappings.")
    return spec


def _arguments(call: Mapping[str, Any]) -> Mapping[str, Any]:
    arguments = _function(call).get("arguments")
    if arguments is None or arguments == "":
        return {}
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    if not isinstance(arguments, Mapping):
        raise TypeError(
            f"Tool-call arguments must be an object, got {type(arguments).__name__}."
        )
    return arguments


def _argument_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _tool_names(messages: Sequence[Mapping[str, Any]]) -> list[str | None]:
    """Each tool output's tool name, from its `name` or the closest earlier
    assistant turn.

    A `tool_call_id` is matched only against that turn's calls, since some
    clients number call ids per turn. An output without a match takes the call
    at its position.
    """
    calls: list[tuple[str | None, str]] = []
    names: list[str | None] = []
    position = 0
    for message in messages:
        role = message.get("role")
        if role == "assistant":
            calls = [
                (call.get("id"), str(_function(call)["name"]))
                for call in message.get("tool_calls") or []
            ]
            position = 0
        name = None
        if role == "tool":
            name = message.get("name")
            if not name:
                by_id = [
                    n
                    for call_id, n in calls
                    if call_id and call_id == message.get("tool_call_id")
                ]
                if by_id:
                    name = by_id[0]
                elif position < len(calls):
                    name = calls[position][1]
            position += 1
        names.append(name)
    return names


class _Builder:
    def __init__(self, tokens: Intellect4SpecialTokens, tokenizer: Intellect4Tokenizer):
        self.tokens = tokens
        self.tokenizer = tokenizer
        self.ids: list[int] = []

    def special(self, token_id: int) -> None:
        self.ids.append(token_id)

    def text(self, text: str) -> None:
        if text:
            self.ids.extend(self.tokenizer.encode_text(text))

    def field(self, name: str, text: str) -> None:
        self.ids.append(self.tokens.open[name])
        self.text(text)
        self.ids.append(self.tokens.close[name])

    def system(
        self,
        message: Mapping[str, Any],
        tools: Sequence[Any] | None,
        depth: int | float | None,
    ) -> None:
        self.special(self.tokens.open["system"])
        metadata = message.get("metadata")
        if metadata is not None and not isinstance(metadata, Mapping):
            raise TypeError(
                "The first system message's metadata must be an object, "
                "to merge the depth into."
            )
        metadata = {**(metadata or {}), **({} if depth is None else {"depth": depth})}
        if metadata:
            self.field("metadata", json.dumps(metadata, ensure_ascii=False))
        for spec in tools or []:
            function = _function(spec)
            definition = {
                key: value
                for key, value in function.items()
                if key not in ("name", "type")
            }
            self.special(self.tokens.open["tool"])
            self.field("name", str(function["name"]))
            self.field("content", json.dumps(definition, ensure_ascii=False))
            self.special(self.tokens.close["tool"])
        if message:
            self.field("content", _text(message))
        self.special(self.tokens.close["system"])

    def item(self, message: Mapping[str, Any], tool_name: str | None) -> None:
        role = message.get("role")
        element = ENVIRONMENT_ROLES.get(role)  # type: ignore[arg-type]
        if element is None:
            raise ValueError(f"INTELLECT-4 cannot render role {role!r}.")
        name = tool_name if role == "tool" else message.get("name")
        if role == "tool" and not name:
            raise ValueError(
                "A tool output needs the name of its tool: set `name` or a "
                "matching `tool_call_id`."
            )
        self.special(self.tokens.open[element])
        if name:
            self.field("name", str(name))
        metadata = message.get("metadata")
        if metadata is not None:
            self.field("metadata", _argument_text(metadata))
        self.field("content", _text(message))
        self.special(self.tokens.close[element])

    def assistant(self, message: Mapping[str, Any]) -> None:
        self.text(message.get("reasoning_content") or message.get("reasoning") or "")
        content = _text(message)
        if content:
            self.special(self.tokens.open["user"])
            self.field("content", content)
            self.special(self.tokens.close["user"])
        for call in message.get("tool_calls") or []:
            self.special(self.tokens.open["tool"])
            self.field("name", str(_function(call)["name"]))
            self.special(self.tokens.open["content"])
            for key, value in _arguments(call).items():
                self.special(self.tokens.open["arg"])
                self.field("name", str(key))
                self.field("content", _argument_text(value))
                self.special(self.tokens.close["arg"])
            self.special(self.tokens.close["content"])
            self.special(self.tokens.close["tool"])
        self.special(self.tokens.return_)


def render_intellect4_messages(
    messages: Sequence[Mapping[str, Any]],
    tokens: Intellect4SpecialTokens,
    tokenizer: Intellect4Tokenizer,
    *,
    tools: Sequence[Any] | None = None,
    depth: int | float | None = DEPTH_ALIASES[DEFAULT_DEPTH],
) -> list[int]:
    """Render a conversation to prompt token ids; the model continues with
    its turn."""
    if not messages:
        raise ValueError("No messages provided.")
    builder = _Builder(tokens, tokenizer)
    builder.special(tokens.bos)
    tool_names = _tool_names(messages)
    in_environment = False
    if messages[0].get("role") not in ("system", "developer") and (
        tools or depth is not None
    ):
        builder.special(tokens.open["environment"])
        in_environment = True
        builder.system({}, tools, depth)
    for index, message in enumerate(messages):
        role = message.get("role")
        if role == "assistant":
            if in_environment:
                builder.special(tokens.close["environment"])
                in_environment = False
            builder.assistant(message)
            continue
        if not in_environment:
            builder.special(tokens.open["environment"])
            in_environment = True
        if index == 0 and role in ("system", "developer"):
            builder.system(message, tools, depth)
        else:
            builder.item(message, tool_names[index])
    if in_environment:
        builder.special(tokens.close["environment"])
    return builder.ids
