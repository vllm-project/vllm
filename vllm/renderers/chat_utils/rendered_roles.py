# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import copy
from collections.abc import Callable, Iterable, Mapping, Sequence
from types import UnionType
from typing import Any, Literal, Union, get_args, get_origin

from typing_extensions import get_type_hints

from vllm.exceptions import VLLMValidationError
from vllm.logger import init_logger
from vllm.renderers.chat_utils.types import OpenAIChatCompletionMessageParam
from vllm.utils import random_uuid

logger = init_logger(__name__)

# Extra conversation renders spent proving a drop. Past this, unresolved
# turns are kept.
_MAX_EXTRA_RENDERS = 8


def _literal_strings(annotation: Any) -> set[str]:
    """String members of a `Literal`, including wrapped annotations."""
    if get_origin(annotation) is Literal:
        return {value for value in get_args(annotation) if isinstance(value, str)}
    found: set[str] = set()
    for arg in get_args(annotation):
        found |= _literal_strings(arg)
    return found


def _roles_from_message_params(annotation: Any) -> frozenset[str]:
    """Literal `role` values on a chat-message union.

    `CustomChatCompletionMessageParam.role` is a free-form string, so
    those stay out of this set and can still be a hard error. Only the
    fixed OpenAI roles are collected. Legacy `function` is one of them.
    """
    roles: set[str] = set()
    pending: list[Any] = [annotation]
    seen: set[int] = set()
    while pending:
        current = pending.pop()
        marker = id(current)
        if marker in seen:
            continue
        seen.add(marker)
        origin = get_origin(current)
        if origin is Union or origin is UnionType:
            pending.extend(get_args(current))
            continue
        if not isinstance(current, type):
            continue
        try:
            hints = get_type_hints(current)
        except Exception:
            logger.warning(
                "Could not read message role literals from %s.",
                getattr(current, "__name__", current),
                exc_info=True,
            )
            continue
        roles |= _literal_strings(hints.get("role"))
    return frozenset(roles)


# Fixed roles on OpenAI's chat message union. A template may ignore these
# on purpose, so they are not probed. A typo or a custom role is outside
# this set and can still be a hard error.
_STANDARD_CHAT_ROLES = _roles_from_message_params(OpenAIChatCompletionMessageParam)

_TEXT_PART_TYPES = frozenset(
    {
        "text",
        "input_text",
        "output_text",
        "refusal",
        "thinking",
    }
)


def _has_nonempty_text(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, dict):
        return _has_nonempty_text(value.get("text"))
    if isinstance(value, list):
        return any(_has_nonempty_text(part) for part in value)
    return False


def message_has_nonempty_payload(message: Mapping[str, Any]) -> bool:
    """Whether a message carries content the template must not drop.

    Empty and whitespace-only text is not a payload. Templates may omit
    those turns, and there is no user-visible content to lose. A tool-call
    id with no arguments or result text is treated the same way. Multimodal
    parts and tool calls are payloads even when they have no text.
    """
    if _has_nonempty_text(message.get("content")):
        return True
    if _has_nonempty_text(message.get("reasoning")):
        return True
    if _has_nonempty_text(message.get("reasoning_content")):
        return True
    return _has_structural_payload(message)


def _has_structural_payload(message: Mapping[str, Any]) -> bool:
    """Whether a message carries tool calls or non-text multimodal parts."""
    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list) and len(tool_calls) > 0:
        return True
    content = message.get("content")
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict):
                part_type = part.get("type")
                if part_type not in _TEXT_PART_TYPES and part_type is not None:
                    return True
    return False


def _strip_structural_payload(message: Mapping[str, Any]) -> dict[str, Any]:
    """Copy `message` without tool calls or multimodal parts.

    Text stays, and the message keeps its index. Removing the whole turn
    would hide a dropped tool call behind echoed text, and would also shift
    later messages in templates that read neighbors by position.
    """
    updated = dict(message)
    tool_calls = updated.get("tool_calls")
    if isinstance(tool_calls, list) and tool_calls:
        updated["tool_calls"] = []
    content = updated.get("content")
    if isinstance(content, list):
        kept: list[Any] = []
        for part in content:
            if isinstance(part, dict):
                part_type = part.get("type")
                if part_type not in _TEXT_PART_TYPES and part_type is not None:
                    continue
            kept.append(part)
        updated["content"] = kept
    return updated


def _is_text_part(part: Mapping[str, Any]) -> bool:
    part_type = part.get("type")
    return part_type in _TEXT_PART_TYPES or (
        part_type is None and isinstance(part.get("text"), str)
    )


def _blank_text_payload(message: Mapping[str, Any]) -> dict[str, Any]:
    """Copy `message` with content text cleared and everything else kept."""
    updated = dict(message)
    content = updated.get("content")
    if isinstance(content, str):
        updated["content"] = ""
        return updated
    if isinstance(content, list):
        parts: list[Any] = []
        for part in content:
            if isinstance(part, str):
                parts.append("")
                continue
            if isinstance(part, dict) and _is_text_part(part):
                blank = dict(part)
                if isinstance(blank.get("text"), str):
                    blank["text"] = ""
                parts.append(blank)
                continue
            parts.append(part)
        updated["content"] = parts
    return updated


def _inject_probe_token(message: dict[str, Any], token: str) -> bool:
    """Append `token` to content text so a render can prove inclusion.

    Reasoning is not probed. Templates often keep it out of the prompt, and
    a missing reasoning string is not a dropped turn.
    """
    injected = False
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        message["content"] = content + token
        injected = True
    elif isinstance(content, list):
        parts: list[Any] = []
        for part in content:
            if isinstance(part, str) and part.strip():
                parts.append(part + token)
                injected = True
            elif isinstance(part, dict):
                updated = dict(part)
                text = updated.get("text")
                if isinstance(text, str) and text.strip():
                    updated["text"] = text + token
                    injected = True
                parts.append(updated)
            else:
                parts.append(part)
        message["content"] = parts
    return injected


def _unrendered_role_error(roles: list[str]) -> VLLMValidationError:
    shown = ", ".join(repr(role) for role in roles)
    noun = "role" if len(roles) == 1 else "roles"
    return VLLMValidationError(
        "Chat template produced no prompt content for non-empty "
        f"message {noun} {shown}. The template did not emit that "
        "content, so the turn would be dropped. Custom roles are "
        "accepted when the template renders their content; check for "
        "a typo in `role`.",
        parameter="messages",
        value=roles[0] if len(roles) == 1 else roles,
    )


def _unique_roles(roles: Iterable[str]) -> list[str]:
    seen: list[str] = []
    for role in roles:
        if role not in seen:
            seen.append(role)
    return seen


def _iter_text_parts(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        text = value.get("text")
        if isinstance(text, str):
            yield text
    elif isinstance(value, list):
        for part in value:
            yield from _iter_text_parts(part)


def _original_text_in_baseline(message: Mapping[str, Any], baseline: str) -> bool:
    """Whether the unprobed text already shows up in the original prompt."""
    return all(
        text in baseline
        for text in _iter_text_parts(message.get("content"))
        if text.strip()
    )


def _role_probe_token(prefix: str, index: int) -> str:
    """Build a probe token that is not a substring of another index's token."""
    return f"{prefix}_{index:06d}_"


class _RenderBudget:
    """At most `_MAX_EXTRA_RENDERS` calls. Further probes are unresolved."""

    def __init__(self) -> None:
        self.remaining = _MAX_EXTRA_RENDERS

    def render(
        self,
        render_text: Callable[[Sequence[Mapping[str, Any]]], str],
        messages: Sequence[Mapping[str, Any]],
    ) -> str | None:
        if self.remaining <= 0:
            return None
        self.remaining -= 1
        try:
            rendered = render_text(messages)
        except Exception:
            return None
        if not isinstance(rendered, str):
            return None
        return rendered


def _replace_messages(
    conversation: Sequence[Mapping[str, Any]],
    indexes: set[int],
    transform: Callable[[Mapping[str, Any]], Mapping[str, Any]],
) -> list[Mapping[str, Any]]:
    return [
        transform(message) if index in indexes else message
        for index, message in enumerate(conversation)
    ]


def _dropped_by_omission(
    conversation: Sequence[Mapping[str, Any]],
    suspects: Sequence[tuple[int, str]],
    baseline: str,
    render_text: Callable[[Sequence[Mapping[str, Any]]], str],
    budget: _RenderBudget,
    transform: Callable[[Mapping[str, Any]], Mapping[str, Any]],
) -> set[int]:
    """Indexes whose transformed copy leaves `baseline` unchanged.

    A group that still changes the prompt is split only while `budget`
    has renders left. When the budget is spent, the rest are kept.
    """

    def dropped_in(subgroup: Sequence[tuple[int, str]]) -> set[int]:
        if not subgroup:
            return set()
        indexes = {index for index, _role in subgroup}
        alternate = budget.render(
            render_text,
            _replace_messages(conversation, indexes, transform),
        )
        if alternate is None:
            return set()
        if alternate == baseline:
            return indexes
        if len(subgroup) == 1:
            return set()
        mid = len(subgroup) // 2
        return dropped_in(subgroup[:mid]) | dropped_in(subgroup[mid:])

    return dropped_in(list(suspects))


def _indexes_missing_text_marker(
    conversation: Sequence[Mapping[str, Any]],
    suspects: Sequence[tuple[int, str]],
    baseline: str,
    render_text: Callable[[Sequence[Mapping[str, Any]]], str],
    budget: _RenderBudget,
) -> set[int]:
    """Suspects whose text is absent, confirmed by clearing that text.

    One render appends a marker to every suspect. A missing marker is not
    enough: the template may keep the original text and clip the suffix.
    A present marker is not enough either. Appending it can flip a
    `content|length` check and emit a turn the original prompt dropped, so
    the marker counts only when that original text is already in
    `baseline`. Indexes still in doubt are dropped only when clearing the
    text leaves the prompt unchanged.
    """
    try:
        probed = copy.deepcopy(list(conversation))
    except Exception:
        logger.warning(
            "Could not copy the conversation to check dropped roles.",
            exc_info=True,
        )
        return _dropped_by_omission(
            conversation,
            suspects,
            baseline,
            render_text,
            budget,
            _blank_text_payload,
        )

    prefix = "vllmprobe" + random_uuid().replace("-", "")[:12]
    tokens: list[tuple[int, str]] = []
    for index, _role in suspects:
        message = probed[index]
        if not isinstance(message, dict):
            continue
        token = _role_probe_token(prefix, index)
        if _inject_probe_token(message, token):
            tokens.append((index, token))
    if not tokens:
        return _dropped_by_omission(
            conversation,
            suspects,
            baseline,
            render_text,
            budget,
            _blank_text_payload,
        )

    rendered = budget.render(render_text, probed)
    if rendered is None:
        return set()
    folded = rendered.lower()
    missing_ids = {
        index
        for index, token in tokens
        if token.lower() not in folded
        or not _original_text_in_baseline(conversation[index], baseline)
    }
    if not missing_ids:
        return set()
    missing = [(index, role) for index, role in suspects if index in missing_ids]
    return _dropped_by_omission(
        conversation,
        missing,
        baseline,
        render_text,
        budget,
        _blank_text_payload,
    )


def assert_chat_template_rendered_messages(
    conversation: Sequence[Mapping[str, Any]],
    chat_template: str,
    render_text: Callable[[Sequence[Mapping[str, Any]]], str],
    rendered: str | None = None,
) -> None:
    """Raise if a non-empty custom role contributed no prompt content.

    Every non-empty role outside the OpenAI message schema (`system`,
    `user`, `assistant`, `tool`, `developer`, and legacy `function`) is
    probed. The template source is not inspected. One extra render appends
    a marker to each suspect, and at most `_MAX_EXTRA_RENDERS` extra
    renders are spent. A marker counts only when the original text is
    already in the prompt; otherwise the text is cleared and the prompt
    must change. Standard roles are not probed, so an ordinary chat does
    not render again. Empty and whitespace-only messages are not an error.

    Args:
        conversation: Messages passed to the template, after rewrites such
            as developer to system.
        chat_template: Resolved Jinja source. Kept so callers can pass the
            template they rendered; the check does not parse it.
        render_text: Renders a conversation to prompt text with the same
            template options as the request.
        rendered: Prompt text already produced for `conversation`, when
            the caller has it. Tokenized calls leave this empty and one
            text baseline is rendered only if a probe is needed.

    Raises:
        VLLMValidationError: A non-empty non-standard message produced no
            prompt content. The error names the role and is returned as
            HTTP 400.

    """
    del chat_template
    hard: list[tuple[int, str]] = []
    for index, message in enumerate(conversation):
        role = message.get("role")
        if not isinstance(role, str) or role in _STANDARD_CHAT_ROLES:
            continue
        if not message_has_nonempty_payload(message):
            continue
        hard.append((index, role))
    if not hard:
        return

    budget = _RenderBudget()
    baseline = (
        rendered
        if isinstance(rendered, str)
        else budget.render(render_text, conversation)
    )
    if baseline is None:
        return

    dropped = _roles_with_no_prompt_contribution(
        conversation, hard, baseline, render_text, budget
    )
    if dropped:
        raise _unrendered_role_error(dropped)


def _roles_with_no_prompt_contribution(
    conversation: Sequence[Mapping[str, Any]],
    suspects: Sequence[tuple[int, str]],
    baseline: str,
    render_text: Callable[[Sequence[Mapping[str, Any]]], str],
    budget: _RenderBudget,
) -> list[str]:
    """Roles that added neither content text nor a structural payload.

    A missing content token is not a drop when the same turn's tool call
    or image still shows up in the prompt. Turns the budget cannot settle
    are kept.
    """
    text_suspects = [
        (index, role)
        for index, role in suspects
        if _has_nonempty_text(conversation[index].get("content"))
    ]
    structural_suspects = [
        (index, role)
        for index, role in suspects
        if _has_structural_payload(conversation[index])
    ]
    if not text_suspects and not structural_suspects:
        return []

    text_missing = (
        _indexes_missing_text_marker(
            conversation, text_suspects, baseline, render_text, budget
        )
        if text_suspects
        else set()
    )
    struct_missing = (
        _dropped_by_omission(
            conversation,
            structural_suspects,
            baseline,
            render_text,
            budget,
            _strip_structural_payload,
        )
        if structural_suspects
        else set()
    )
    struct_ids = {index for index, _role in structural_suspects}
    dropped: list[str] = []
    for index, role in suspects:
        if index in struct_ids and index in struct_missing:
            dropped.append(role)
            continue
        contributed = index in struct_ids and index not in struct_missing
        if index in text_missing and not contributed:
            dropped.append(role)
    return _unique_roles(dropped)
