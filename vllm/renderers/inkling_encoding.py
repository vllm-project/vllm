# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling chat-encoding core.

Pure implementation of Inkling chat rendering, kept deliberately free of
vLLM imports: it depends only on the `InklingTextTokenizer` protocol
and speaks OpenAI-style message dicts. If a standalone Inkling
input-processing library becomes available, this module is the unit to
swap out — the swap point is marked in `vllm/renderers/inkling.py`.

Multimodal parts follow the contract of vLLM's Inkling multimodal processor
(`InklingMultiModalProcessor` anchors prompt updates on the bare
content-kind marker and inserts the per-patch placeholder run itself):

* image parts emit only `<|content_image|>` — no seed placeholder id;
* audio parts emit `<|content_audio_input|><|audio_end|>` — no seed
  placeholder id between them.

`reasoning_effort` (a float in [0, 0.99], sourced from
`chat_template_kwargs` only) renders the `Thinking effort level:`
system control block after the tool declarations and initial system messages.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

END_OF_TEXT = "<|endoftext|>"
MESSAGE_USER = "<|message_user|>"
MESSAGE_MODEL = "<|message_model|>"
MESSAGE_SYSTEM = "<|message_system|>"
MESSAGE_TOOL = "<|message_tool|>"
CONTENT_TEXT = "<|content_text|>"
CONTENT_IMAGE = "<|content_image|>"
CONTENT_MODEL_END_SAMPLING = "<|content_model_end_sampling|>"
CONTENT_THINKING = "<|content_thinking|>"
CONTENT_AUDIO_INPUT = "<|content_audio_input|>"
CONTENT_TOOL_ERROR = "<|content_tool_error|>"
CONTENT_XML = "<|content_xml|>"
CONTENT_INVOKE_TOOL_JSON = "<|content_invoke_tool_json|>"
CONTENT_INVOKE_TOOL_TEXT = "<|content_invoke_tool_text|>"
END_MESSAGE = "<|end_message|>"
AUDIO_END = "<|audio_end|>"

ROLE_MESSAGE_TOKENS: dict[str, str] = {
    "user": MESSAGE_USER,
    "assistant": MESSAGE_MODEL,
    "system": MESSAGE_SYSTEM,
    # The developer role folds into the system role on the Inkling wire.
    "developer": MESSAGE_SYSTEM,
    "tool": MESSAGE_TOOL,
}

# Alternate vocab spellings per semantic token. The Inkling HF tokenizer
# exposes some semantic slots as ``<|unused_NNNNNN|>`` tokens (notably
# CONTENT_XML = <|unused_200024|>), so ID resolution must try these
# spellings in order.
SPECIAL_TOKEN_SPELLINGS: dict[str, tuple[str, ...]] = {
    MESSAGE_USER: (MESSAGE_USER,),
    MESSAGE_MODEL: (MESSAGE_MODEL,),
    MESSAGE_SYSTEM: (MESSAGE_SYSTEM,),
    MESSAGE_TOOL: (MESSAGE_TOOL,),
    CONTENT_TEXT: (CONTENT_TEXT,),
    CONTENT_IMAGE: (CONTENT_IMAGE,),
    CONTENT_MODEL_END_SAMPLING: (CONTENT_MODEL_END_SAMPLING,),
    CONTENT_THINKING: (CONTENT_THINKING,),
    CONTENT_AUDIO_INPUT: (CONTENT_AUDIO_INPUT,),
    CONTENT_XML: (CONTENT_XML, "<|unused_200024|>"),
    CONTENT_INVOKE_TOOL_JSON: (CONTENT_INVOKE_TOOL_JSON,),
    CONTENT_TOOL_ERROR: (CONTENT_TOOL_ERROR,),
    END_MESSAGE: (END_MESSAGE,),
    AUDIO_END: (AUDIO_END,),
}

# Tokens only some Inkling vocabularies define (Inkling2 has no audio).
OPTIONAL_SPECIAL_TOKENS = frozenset(
    {CONTENT_AUDIO_INPUT, AUDIO_END, CONTENT_TOOL_ERROR}
)

_CONTENT_KIND_TOKENS: dict[str, str] = {
    "text": CONTENT_TEXT,
    "thinking": CONTENT_THINKING,
    "tool_error": CONTENT_TOOL_ERROR,
    "xml": CONTENT_XML,
    "invoke_tool_json": CONTENT_INVOKE_TOOL_JSON,
}


class InklingTextTokenizer(Protocol):
    """Structural tokenizer contract required by the renderer."""

    def encode_text(self, text: str) -> list[int]: ...

    def encode_special(self, token: str) -> int: ...


# Content-part type spellings that mean image / audio (rendering only
# needs the kind, not the bytes — the bytes are handled by the MM processor).
_IMAGE_PART_TYPES = frozenset({"image", "input_image", "image_url", "image_pil"})
_AUDIO_PART_TYPES = frozenset({"audio", "input_audio", "audio_url"})

DEFAULT_REASONING_EFFORT = 0.9
_MAX_REASONING_EFFORT = 0.99


def render_inkling_messages(
    messages: Sequence[Mapping[str, Any]],
    tokenizer: InklingTextTokenizer,
    *,
    add_generation_prompt: bool = True,
    tools: Sequence[Mapping[str, Any]] | None = None,
    reasoning_effort: float | None = None,
) -> list[int]:
    """Render chat messages to Inkling input ids.

    PURE renderer: emits Inkling framing plus bare media markers; media
    encoding and placeholder expansion happen later in the MM processor.
    `add_generation_prompt` appends the assistant turn opener so the
    model continues into the response.
    """
    input_ids: list[int] = []
    tool_call_id_to_name: dict[str, str] = {}

    all_tools = _collect_tools(messages, tools)
    if all_tools:
        _append_message(
            input_ids,
            tokenizer,
            "system",
            "xml",
            _tool_declare_json(all_tools),
            author_name="tool_declare",
        )

    for message in messages:
        role = _expect_role(message)
        if role not in {"system", "developer"} and reasoning_effort is not None:
            _append_reasoning_effort(input_ids, tokenizer, reasoning_effort)
            reasoning_effort = None

        if role == "tool":
            tool_name = str(
                message.get("name")
                or tool_call_id_to_name.get(str(message.get("tool_call_id") or ""), "")
            )
            # Tool responses may carry media parts (e.g. screenshots). Emit one
            # marker per media item for the MM processor, but coalesce adjacent
            # text parts so text-only results keep the same framing as before.
            tool_parts = list(_iter_render_parts(message.get("content")))
            if not tool_parts:
                # Keep an empty block so the tool call it answers is not left
                # dangling.
                tool_parts = [("text", "")]
            text_parts: list[str] = []
            for kind, text in tool_parts:
                if kind == "thinking":
                    raise ValueError("Inkling thinking parts require role='assistant'")
                if kind == "text":
                    text_parts.append(text)
                    continue
                if text_parts:
                    _append_message(
                        input_ids,
                        tokenizer,
                        "tool",
                        "text",
                        "".join(text_parts),
                        author_name=tool_name,
                    )
                    text_parts.clear()
                _append_message(
                    input_ids,
                    tokenizer,
                    "tool",
                    kind,
                    text,
                    author_name=tool_name,
                )
            if text_parts:
                _append_message(
                    input_ids,
                    tokenizer,
                    "tool",
                    "text",
                    "".join(text_parts),
                    author_name=tool_name,
                )
            continue

        if role == "assistant":
            reasoning_content = message.get("reasoning")
            if reasoning_content is None:
                reasoning_content = message.get("reasoning_content")
            if reasoning_content:
                if not isinstance(reasoning_content, str):
                    raise TypeError(
                        "assistant reasoning_content must be a string for "
                        "Inkling rendering"
                    )
                _append_message(
                    input_ids,
                    tokenizer,
                    "assistant",
                    "thinking",
                    reasoning_content,
                )

        for kind, text in _iter_render_parts(message.get("content")):
            _append_message(input_ids, tokenizer, role, kind, text)

        if role == "assistant":
            for tool_call in message.get("tool_calls") or []:
                name, args = _tool_call_name_and_args(tool_call)
                tool_call_id = _as_mapping(tool_call).get("id")
                if tool_call_id:
                    tool_call_id_to_name[str(tool_call_id)] = name
                _append_message(
                    input_ids,
                    tokenizer,
                    "assistant",
                    "invoke_tool_json",
                    _tool_call_json(name, args),
                    author_name=name,
                )

            input_ids.append(tokenizer.encode_special(CONTENT_MODEL_END_SAMPLING))

    if reasoning_effort is not None:
        _append_reasoning_effort(input_ids, tokenizer, reasoning_effort)

    if add_generation_prompt:
        input_ids.append(tokenizer.encode_special(MESSAGE_MODEL))
    return input_ids


def _collect_tools(
    messages: Sequence[Mapping[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None,
) -> list[Mapping[str, Any]]:
    """Request-level plus per-developer-message tools (Rust renderer
    semantics), declared in a single leading system block."""
    all_tools = list(tools or [])
    for message in messages:
        if message.get("role") == "developer":
            all_tools.extend(message.get("tools") or [])
    return all_tools


def _append_reasoning_effort(
    input_ids: list[int],
    tokenizer: InklingTextTokenizer,
    reasoning_effort: float,
) -> None:
    _append_message(
        input_ids,
        tokenizer,
        "system",
        "text",
        _thinking_effort_text(reasoning_effort),
    )


def _thinking_effort_text(reasoning_effort: Any) -> str:
    if isinstance(reasoning_effort, bool) or not isinstance(
        reasoning_effort, (int, float)
    ):
        raise TypeError(
            "Inkling reasoning_effort must be a number in [0.0, 0.99], "
            f"got {type(reasoning_effort).__name__}"
        )
    value = float(reasoning_effort)
    if not 0.0 <= value <= _MAX_REASONING_EFFORT:
        raise ValueError(
            f"Inkling reasoning_effort must be in [0.0, 0.99], got {value}"
        )

    effort_text = f"{value:.2f}".rstrip("0").rstrip(".")
    if effort_text in {"0", "-0"}:
        effort_text = "0.0"
    return f"Thinking effort level: {effort_text}"


def _append_message(
    input_ids: list[int],
    tokenizer: InklingTextTokenizer,
    role: str,
    kind: str,
    text: str,
    *,
    author_name: str | None = None,
) -> None:
    input_ids.append(tokenizer.encode_special(ROLE_MESSAGE_TOKENS[role]))
    if author_name:
        input_ids.extend(tokenizer.encode_text(author_name))

    if kind == "image":
        # Bare marker only: the MM processor replaces the marker with
        # `marker + placeholder * num_patches` (see mm_preprocess.py).
        input_ids.append(tokenizer.encode_special(CONTENT_IMAGE))
    elif kind == "audio":
        input_ids.append(tokenizer.encode_special(CONTENT_AUDIO_INPUT))
        input_ids.append(tokenizer.encode_special(AUDIO_END))
    elif kind in _CONTENT_KIND_TOKENS:
        input_ids.append(tokenizer.encode_special(_CONTENT_KIND_TOKENS[kind]))
        input_ids.extend(tokenizer.encode_text(text))
    else:
        raise ValueError(f"unsupported Inkling render part kind: {kind!r}")

    input_ids.append(tokenizer.encode_special(END_MESSAGE))


def _iter_render_parts(content: Any) -> Iterator[tuple[str, str]]:
    """Yield (kind, text) per content part: kind in {text, image, audio}."""
    if content is None:
        return
    if isinstance(content, str):
        if content:
            yield ("text", content)
        return
    if not isinstance(content, Sequence) or isinstance(content, (bytes, bytearray)):
        raise TypeError("message content must be a string or a sequence of parts")
    for part in content:
        if isinstance(part, str):
            yield ("text", part)
            continue
        if not isinstance(part, Mapping):
            raise TypeError(f"content part must be mapping, got {type(part).__name__}")
        ptype = part.get("type")
        if ptype in (None, "text", "input_text"):
            text = part.get("text", "")
            yield ("text", text if isinstance(text, str) else "")
        elif ptype in _IMAGE_PART_TYPES:
            yield ("image", "")
        elif ptype in _AUDIO_PART_TYPES:
            yield ("audio", "")
        else:
            raise ValueError(f"unsupported content part type: {ptype!r}")


def _flatten_text_content(content: Any) -> str:
    """Flatten a tool-response content (string or text parts) to text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for kind, text in _iter_render_parts(content):
        if kind != "text":
            raise ValueError(
                "Inkling tool response content must be text, "
                f"got a part of kind {kind!r}"
            )
        parts.append(text)
    return "".join(parts)


def _expect_role(message: Mapping[str, Any]) -> str:
    role = message.get("role")
    if role not in ROLE_MESSAGE_TOKENS:
        raise ValueError(
            f"unsupported Inkling message role {role!r}; "
            f"expected one of {sorted(ROLE_MESSAGE_TOKENS)}"
        )
    return str(role)


def _as_mapping(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if hasattr(value, "model_dump"):
        dumped = value.model_dump()
        if isinstance(dumped, Mapping):
            return dumped
    raise TypeError(f"expected mapping, got {type(value).__name__}")


def _canonical_json(value: Any) -> str:
    return json.dumps(
        _sort_json(value),
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    )


def _sort_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _sort_json(value[key]) for key in sorted(value)}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_sort_json(item) for item in value]
    return value


def _tool_declare_json(tools: Sequence[Mapping[str, Any]]) -> str:
    tool_specs = []
    for tool_value in tools:
        tool = _as_mapping(tool_value)
        function = _as_mapping(tool.get("function", {}))
        tool_specs.append(
            {
                "description": function.get("description") or "",
                "name": function["name"],
                "parameters": function.get("parameters") or {},
                "type": tool.get("type", "function"),
            }
        )
    return _canonical_json(tool_specs)


def _tool_call_name_and_args(tool_call_value: Any) -> tuple[str, Mapping[str, Any]]:
    tool_call = _as_mapping(tool_call_value)
    function = _as_mapping(tool_call.get("function", {}))
    name = function.get("name")
    if not isinstance(name, str):
        raise TypeError("tool call function name must be a string")

    raw_args = function.get("arguments") or {}
    if isinstance(raw_args, str):
        if not raw_args.strip():
            args: Any = {}
        else:
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                # Match _postprocess_messages fallback so malformed tool-call
                # history does not make subsequent turns unrecoverable.
                args = {}
    else:
        args = raw_args
    if not isinstance(args, Mapping):
        args = {}
    return name, args


def _tool_call_json(name: str, args: Mapping[str, Any]) -> str:
    name_json = json.dumps(name, ensure_ascii=False, allow_nan=False)
    return f'{{"name":{name_json},"args":{_canonical_json(args)}}}'


# ── Inkling2 ──────────────────────────────────────────────────────────────
#
# Inkling2 keeps Inkling's block format but its reference renderer differs:
# no generation prefix (the model emits its own ``<|message_model|>``), empty
# string contents kept as empty blocks, effort quantized to integer
# milli-effort, and its own canonical JSON spelling for floats.


def render_inkling2_messages(
    messages: Sequence[Mapping[str, Any]],
    tokenizer: InklingTextTokenizer,
    *,
    tools: Sequence[Mapping[str, Any]] | None = None,
    tool_choice: Any = None,
    parallel_tool_calls: bool = True,
    reasoning_effort: float = DEFAULT_REASONING_EFFORT,
    continue_final_message: bool = False,
) -> list[int]:
    """Render chat messages to Inkling2 input ids.

    With `continue_final_message`, the last text block of a text-only final
    assistant message is left open for generation.
    """
    messages = list(messages)
    assistant_prefix = None
    preceding_text_parts: list[str] = []
    if continue_final_message and messages:
        assistant_prefix = continuation_prefix(messages[-1])
        if assistant_prefix is not None:
            content = messages.pop()["content"]
            if not isinstance(content, str):
                preceding_text_parts = [part["text"] for part in content[:-1]]

    input_ids: list[int] = []
    choice = _inkling2_tool_choice(tool_choice)
    declared_tools = _collect_tools(messages, None if choice == "none" else tools)
    if isinstance(choice, _NamedToolChoice):
        declared_tools = [
            tool
            for tool in declared_tools
            if _as_mapping(_as_mapping(tool).get("function", {})).get("name")
            == choice.name
        ]
    if declared_tools:
        _append_message(
            input_ids,
            tokenizer,
            "system",
            "xml",
            _inkling2_tool_declare_json(declared_tools),
            author_name="tool_declare",
        )

    effort_text: str | None = _inkling2_effort_text(reasoning_effort)
    instruction = (
        _inkling2_tool_choice_instruction(choice, parallel_tool_calls)
        if declared_tools
        else None
    )
    if instruction is not None:
        if messages and messages[0].get("role") in {"system", "developer"}:
            messages[0] = _with_appended_text(messages[0], instruction)
        else:
            effort_text = f"{effort_text}\n\n{instruction}"

    tool_call_id_to_name: dict[str, str] = {}
    for message in messages:
        role = _expect_role(message)
        if effort_text is not None and role not in {"system", "developer"}:
            _append_message(input_ids, tokenizer, "system", "text", effort_text)
            effort_text = None

        author_name = None
        if role == "tool":
            name = message.get("name")
            author_name = (
                str(name)
                if name
                else tool_call_id_to_name.get(str(message.get("tool_call_id") or ""))
            )
        blocks = _inkling2_blocks(message, role, tool_call_id_to_name)
        for kind, text, block_author in blocks:
            _append_message(
                input_ids,
                tokenizer,
                role,
                kind,
                text,
                author_name=block_author or author_name,
            )
        if role == "assistant" and blocks:
            input_ids.append(tokenizer.encode_special(CONTENT_MODEL_END_SAMPLING))

    if effort_text is not None:
        _append_message(input_ids, tokenizer, "system", "text", effort_text)

    if assistant_prefix is not None:
        for text in preceding_text_parts:
            _append_message(input_ids, tokenizer, "assistant", "text", text)
        input_ids.append(tokenizer.encode_special(MESSAGE_MODEL))
        input_ids.append(tokenizer.encode_special(CONTENT_TEXT))
        input_ids.extend(tokenizer.encode_text(assistant_prefix))
    return input_ids


def _assistant_reasoning(message: Mapping[str, Any]) -> Any:
    reasoning = message.get("reasoning")
    return message.get("reasoning_content") if reasoning is None else reasoning


def continuation_prefix(message: Mapping[str, Any]) -> str | None:
    """Return the text an Inkling2 `continue_final_message` request extends.

    A text-only assistant message can be continued. `None` means the message
    renders as a closed turn.
    """
    if (
        message.get("role") != "assistant"
        or message.get("tool_calls")
        or message.get("refusal")
        or _assistant_reasoning(message)
    ):
        return None
    content = message.get("content")
    if isinstance(content, str):
        return content
    if (
        isinstance(content, Sequence)
        and content
        and all(
            isinstance(part, Mapping)
            and part.get("type") == "text"
            and isinstance(part.get("text"), str)
            for part in content
        )
    ):
        return content[-1]["text"]
    return None


def _inkling2_blocks(
    message: Mapping[str, Any],
    role: str,
    tool_call_id_to_name: dict[str, str],
) -> list[tuple[str, str, str | None]]:
    content = message.get("content")
    if role != "assistant":
        return [(kind, text, None) for kind, text in _iter_inkling2_parts(content)]

    reasoning = _assistant_reasoning(message)
    if reasoning is not None and not isinstance(reasoning, str):
        raise TypeError("assistant reasoning_content must be a string")
    refusal = message.get("refusal")
    if refusal is not None and not isinstance(refusal, str):
        raise TypeError("assistant refusal must be a string")
    tool_calls = message.get("tool_calls") or []
    if not content and refusal:
        content = [{"type": "refusal", "refusal": refusal}]
    elif content == "" and (tool_calls or reasoning):
        content = None

    blocks: list[tuple[str, str, str | None]] = (
        [("thinking", reasoning, None)] if reasoning else []
    )
    blocks.extend(
        (kind, text, None)
        for kind, text in _iter_inkling2_parts(content, allow_refusal=True)
    )
    for tool_call in tool_calls:
        name, args = _tool_call_name_and_args(tool_call)
        tool_call_id = _as_mapping(tool_call).get("id")
        if tool_call_id:
            tool_call_id_to_name[str(tool_call_id)] = name
        args = _tml_json_loads(json.dumps(args, allow_nan=False))
        args_json = _tml_json_dumps(
            {key: args[key] for key in sorted(args)}, sort_keys=False
        )
        blocks.append(
            (
                "invoke_tool_json",
                f'{{"name":{_tml_json_dumps(name)},"args":{args_json}}}',
                name,
            )
        )
    return blocks


@dataclass(frozen=True)
class _NamedToolChoice:
    name: str


def _inkling2_tool_choice(tool_choice: Any) -> str | _NamedToolChoice:
    if tool_choice is None:
        return "auto"
    if isinstance(tool_choice, str):
        return tool_choice
    choice = _as_mapping(tool_choice)
    if choice.get("type") != "function":
        raise ValueError(f"unsupported tool_choice: {tool_choice!r}")
    function = choice.get("function")
    return _NamedToolChoice(
        _as_mapping(function)["name"] if function else choice["name"]
    )


def _inkling2_tool_choice_instruction(
    choice: str | _NamedToolChoice, parallel_tool_calls: bool
) -> str | None:
    if isinstance(choice, _NamedToolChoice):
        once = "" if parallel_tool_calls else " exactly once"
        return (
            f"Call the function named {json.dumps(choice.name)}{once} "
            "in your next response."
        )
    if choice == "required":
        quantity = "at least one" if parallel_tool_calls else "exactly one"
        return f"Call {quantity} of the provided functions in your next response."
    if choice == "auto" and not parallel_tool_calls:
        return (
            "If you call a function, call at most one function in your next response."
        )
    return None


def _with_appended_text(message: Mapping[str, Any], text: str) -> dict[str, Any]:
    content = message.get("content")
    if isinstance(content, str) and content:
        content = f"{content}\n\n{text}"
    elif not content:
        content = text
    else:
        content = [*content, {"type": "text", "text": text}]
    return {**message, "content": content}


def _iter_inkling2_parts(
    content: Any, *, allow_refusal: bool = False
) -> Iterator[tuple[str, str]]:
    if content is None:
        return
    if isinstance(content, str):
        yield ("text", content)
        return
    if not isinstance(content, Sequence) or isinstance(content, (bytes, bytearray)):
        raise TypeError("message content must be a string or a sequence of parts")
    for part in content:
        if isinstance(part, str):
            yield ("text", part)
            continue
        if not isinstance(part, Mapping):
            raise TypeError(f"content part must be mapping, got {type(part).__name__}")
        ptype = part.get("type")
        if ptype in (None, "text", "input_text"):
            yield ("text", part.get("text") or "")
        elif ptype == "refusal" and allow_refusal:
            refusal = part.get("refusal")
            if not isinstance(refusal, str):
                raise TypeError("assistant refusal must be a string")
            yield ("text", refusal)
        elif ptype == "thinking":
            yield ("thinking", part.get("thinking") or "")
        elif ptype == "tool_error":
            yield ("tool_error", part.get("text") or "")
        elif ptype in _IMAGE_PART_TYPES:
            yield ("image", "")
        else:
            raise ValueError(f"unsupported Inkling2 content part type: {ptype!r}")


def _inkling2_effort_text(reasoning_effort: float) -> str:
    if not 0.0 <= reasoning_effort <= _MAX_REASONING_EFFORT:
        raise ValueError(
            f"Inkling reasoning_effort must be in [0.0, 0.99], got {reasoning_effort!r}"
        )
    millieffort = round(reasoning_effort * 1000)
    effort = round((millieffort / 1000) * 100) / 100
    return f"Thinking effort level: {effort:g}"


def _inkling2_tool_declare_json(tools: Sequence[Mapping[str, Any]]) -> str:
    tool_specs = []
    for tool_value in tools:
        tool = _as_mapping(tool_value)
        function = {
            key: value
            for key, value in _as_mapping(tool.get("function", {})).items()
            if value is not None
        }
        parameters = function.get("parameters", {})
        if not isinstance(parameters, Mapping):
            raise TypeError("tool parameters must be a JSON object")
        tool_specs.append(
            {
                "description": function.get("description", ""),
                "name": function["name"],
                "parameters": _tml_json_loads(
                    json.dumps(parameters, ensure_ascii=False, allow_nan=False)
                ),
                "type": tool.get("type") or "function",
            }
        )
    return _tml_json_dumps(tool_specs, legacy_floats=False)


def _tml_json_loads(text: str) -> Any:
    """Parse JSON as the Inkling2 reference does (64-bit ints, finite floats)."""

    def invalid_constant(value: str) -> Any:
        raise ValueError(f"Invalid JSON constant: {value}")

    def finite_float(value: str) -> float:
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("JSON number out of range")
        return number

    def bounded_int(value: str) -> int | float:
        number = int(value)
        if value == "-0" or not -(1 << 63) <= number < 1 << 64:
            return finite_float(value)
        return number

    return json.loads(
        text,
        parse_constant=invalid_constant,
        parse_float=finite_float,
        parse_int=bounded_int,
    )


def _tml_json_dumps(
    value: Any, *, legacy_floats: bool = True, sort_keys: bool = True
) -> str:
    """Compact JSON with the Inkling2 reference float spelling."""
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("JSON object keys must be strings")
        return (
            "{"
            + ",".join(
                _tml_json_dumps(key)
                + ":"
                + _tml_json_dumps(
                    value[key], legacy_floats=legacy_floats, sort_keys=sort_keys
                )
                for key in (sorted(value) if sort_keys else value)
            )
            + "}"
        )
    if isinstance(value, (list, tuple)):
        items = (
            _tml_json_dumps(item, legacy_floats=legacy_floats, sort_keys=sort_keys)
            for item in value
        )
        return "[" + ",".join(items) + "]"
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("JSON numbers must be finite")
        result = repr(value)
        if "e" not in result:
            return result
        mantissa, exponent_text = result.split("e")
        exponent = int(exponent_text)
        if -5 <= exponent < 16:
            negative = mantissa.startswith("-")
            digits = mantissa.lstrip("-").replace(".", "")
            decimal = exponent + 1
            if decimal <= 0:
                result = "0." + "0" * -decimal + digits
            elif decimal >= len(digits):
                result = digits + "0" * (decimal - len(digits)) + ".0"
            else:
                result = digits[:decimal] + "." + digits[decimal:]
            return ("-" if negative else "") + result
        sign = "+" if exponent >= 0 and not legacy_floats else ""
        return mantissa + "e" + sign + str(exponent)
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
