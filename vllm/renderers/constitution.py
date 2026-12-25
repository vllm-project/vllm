# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Serve-time constitution helpers: loading and message injection."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Literal

from vllm.exceptions import VLLMValidationError

ConstitutionMode = Literal["auto", "prepend"]

_SEP = "\n\n"


def load_constitution(value: str | None) -> str | None:
    """Resolve `--constitution`: read a file if given one, else literal text."""
    if value is None:
        return None
    text = value
    try:
        if "\n" not in value and Path(value).is_file():
            text = Path(value).read_text(encoding="utf-8")
    except (OSError, ValueError):
        pass
    if not text.strip():
        raise VLLMValidationError(
            "The constitution is empty; pass a non-empty file or the text inline.",
            parameter="constitution",
        )
    return text


def constitution_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _merge_into_text(first: dict[str, Any], constitution: str) -> dict[str, Any]:
    content = first.get("content")
    if isinstance(content, str):
        return {**first, "content": f"{constitution}{_SEP}{content}"}
    if isinstance(content, list):
        prefix = {"type": "text", "text": constitution + _SEP}
        return {**first, "content": [prefix, *content]}
    return {**first, "content": constitution}


def apply_constitution(
    messages: list[dict[str, Any]],
    constitution: str | None,
    mode: ConstitutionMode = "auto",
) -> list[dict[str, Any]]:
    """Return `messages` with the constitution applied; inputs are not mutated."""
    if not constitution:
        return list(messages)
    msgs = list(messages)
    if not msgs:
        return [{"role": "system", "content": constitution}]

    def _role(message: Any) -> Any:
        return (
            message.get("role")
            if isinstance(message, dict)
            else getattr(message, "role", None)
        )

    if mode == "auto" and _role(msgs[0]) in ("system", "developer"):
        first = msgs[0]
        if not isinstance(first, dict):
            first = first.model_dump(exclude_none=True)
        return [_merge_into_text(first, constitution), *msgs[1:]]
    return [{"role": "system", "content": constitution}, *msgs]


def merge_with_constitution(constitution: str | None, text: str | None) -> str | None:
    """Prefix `text` with the constitution; used by harmony instruction paths."""
    if not constitution:
        return text
    return f"{constitution}{_SEP}{text}" if text else constitution
