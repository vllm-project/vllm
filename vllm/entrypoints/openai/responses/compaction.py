# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import zlib

import pybase64 as base64
from openai.types.responses import (
    ResponseCompactionItem,
    ResponseOutputItem,
    ResponseOutputMessage,
    ResponseOutputText,
)

from vllm.exceptions import GenerationError, VLLMValidationError
from vllm.utils import random_uuid

COMPACTION_PROMPT = (
    "Summarize the conversation for a model continuing this task. Preserve the "
    "user's goals, constraints, decisions, exact names, tool results and remaining "
    "work. Return only a concise handoff. Do not perform the task or call tools."
)
_PREFIX = "vllm-compaction-v1:"
MAX_SUMMARY_BYTES = 1024 * 1024


def compact_output(output: list[ResponseOutputItem]) -> ResponseCompactionItem:
    summary = "\n\n".join(
        part.text
        for item in output
        if isinstance(item, ResponseOutputMessage)
        for part in item.content
        if isinstance(part, ResponseOutputText)
    ).strip()
    if not summary:
        raise GenerationError("The model did not produce a compaction summary.")
    raw = summary.encode()
    if len(raw) > MAX_SUMMARY_BYTES:
        raise GenerationError("The compaction summary is too large.")
    payload = base64.urlsafe_b64encode(zlib.compress(raw)).decode("ascii")
    return ResponseCompactionItem(
        id=f"cmp_{random_uuid()}",
        type="compaction",
        encrypted_content=_PREFIX + payload,
    )


def decode_compaction(content: str, remaining_bytes: int) -> str:
    # The client supplies this payload. Bound decompression before decoding text.
    try:
        if not content.startswith(_PREFIX) or len(content) > 2 * MAX_SUMMARY_BYTES:
            raise ValueError
        payload = base64.b64decode(
            content[len(_PREFIX) :], altchars=b"-_", validate=True
        )
        decoder = zlib.decompressobj()
        raw = decoder.decompress(payload, remaining_bytes + 1)
        if not decoder.eof or decoder.unused_data or len(raw) > remaining_bytes:
            raise ValueError
        summary = raw.decode()
        if not summary.strip():
            raise ValueError
        return summary
    except (ValueError, zlib.error) as exc:
        raise VLLMValidationError(
            "Invalid or unsupported vLLM compaction item.", parameter="input"
        ) from exc
