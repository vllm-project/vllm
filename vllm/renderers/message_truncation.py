# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fit a chat conversation into a token limit without cutting its instructions."""

from bisect import bisect_left
from collections.abc import Awaitable, Callable
from itertools import accumulate
from typing import Any

from vllm.exceptions import VLLMValidationError

_KEPT_ROLES = ("system", "developer")
_CUT_ROLES = ("user", "tool")


def _turn_starts(messages: list[Any]) -> list[int]:
    """A turn runs from a user message up to the next one, so tool calls stay
    with their results. Messages before the first user message form a turn."""
    starts: list[int] = []
    for i, message in enumerate(messages):
        role = message["role"]
        if role not in _KEPT_ROLES and (role == "user" or not starts):
            starts.append(i)
    return starts


def _keep_from(messages: list[Any], start: int) -> list[Any]:
    return [
        message
        for i, message in enumerate(messages)
        if i >= start or message["role"] in _KEPT_ROLES
    ]


def _text_len(message: dict[str, Any]) -> int:
    content = message.get("content")
    if not isinstance(content, list):
        return len(content) if isinstance(content, str) else 0
    return sum(len(p if isinstance(p, str) else p.get("text") or "") for p in content)


def _text_slots(message: dict[str, Any]) -> list[tuple[dict[str, Any], str]]:
    """Copy the text parts of `message` in place and return where they are."""
    content = message.get("content")
    if isinstance(content, str):
        return [(message, "content")]
    if not isinstance(content, list):
        return []
    message["content"] = [dict(part) for part in content]
    return [(p, "text") for p in message["content"] if p.get("type") == "text"]


async def fit_messages(
    messages: list[Any],
    max_tokens: int,
    count_tokens: Callable[[list[Any]], Awaitable[int]],
    cut_head: Callable[[str, int], Awaitable[tuple[str, int]]],
) -> list[Any]:
    """Shorten `messages` to at most `max_tokens` tokens.

    System and developer messages are kept. Whole turns are dropped starting
    from the oldest. If the last turn alone is too long, the start of its user
    and tool texts is cut, longest first. `messages` are not modified. The
    returned messages are the last ones that `count_tokens` found to fit.

    Args:
        messages: The chat messages.
        max_tokens: The token limit of the rendered prompt.
        count_tokens: Returns the number of tokens of the rendered messages.
        cut_head: Removes up to the given number of tokens from the start of a
            text and returns the rest and the number of tokens removed.

    Raises:
        VLLMValidationError: If the kept messages do not fit even without the
            text of the last turn.

    """
    num_tokens = await count_tokens(messages)
    if num_tokens <= max_tokens:
        return messages

    starts = _turn_starts(messages) or [len(messages)]
    last = len(starts) - 1
    kept = _keep_from(messages, starts[last])
    kept_tokens = await count_tokens(kept) if last else num_tokens
    if kept_tokens <= max_tokens:
        # Find the fewest turns to drop: dropping `low` does not fit and `high`
        # does. Each count renders the conversation, so the first probes go
        # where the dropped text would make up the excess tokens.
        sizes = [
            sum(_text_len(m) for m in messages[a:b] if m["role"] not in _KEPT_ROLES)
            for a, b in zip(starts, starts[1:])
        ]
        excess = (num_tokens - max_tokens) * sum(sizes) / (num_tokens - kept_tokens)
        guess = bisect_left(list(accumulate(sizes)), excess) + 1
        low, high, tries = 0, last, 0
        while high - low > 1:
            mid = min(max(guess, low + 1), high - 1) if tries < 3 else (low + high) // 2
            if await count_tokens(_keep_from(messages, starts[mid])) <= max_tokens:
                high, guess = mid, mid - 1
            else:
                low, guess = mid, mid + 1
            tries += 1
        return _keep_from(messages, starts[high])

    kept = [dict(m) if m["role"] in _CUT_ROLES else m for m in kept]
    slots = [
        slot
        for message in kept
        if message["role"] in _CUT_ROLES
        for slot in _text_slots(message)
    ]
    extra = 0
    while kept_tokens > max_tokens:
        if not any(holder[key] for holder, key in slots):
            raise VLLMValidationError(
                f"The system and developer messages, tools and the rest of the "
                f"last turn exceed the limit of {max_tokens} tokens.",
                parameter="truncate_prompt_tokens",
                value=max_tokens,
            )
        # The rest of a text can take as many tokens as before the cut, so each
        # round cuts one token more.
        excess = kept_tokens - max_tokens + extra
        extra += 1
        for holder, key in sorted(slots, key=lambda s: -len(s[0][s[1]])):
            if excess <= 0:
                break
            holder[key], num_cut = await cut_head(holder[key], excess)
            excess -= num_cut
        kept_tokens = await count_tokens(kept)
    return kept
