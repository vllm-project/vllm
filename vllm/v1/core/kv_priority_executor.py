# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""G1 (GPU KV cache) executors for `vllm.set_priority` and
`vllm.clear_priority`.

A hint becomes a hold of the request's session (`request.session_id`) on
the request's cached full blocks in the GPU block pool. A later hint from the
same session replaces that session's hold on the blocks it names; other
sessions' holds are untouched."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

from vllm.v1.core.priority_eviction_queue import RetainDirective
from vllm.v1.kv_hints.actions import ClearPriority, SetPriority
from vllm.v1.kv_hints.dispatch import KvHintResult
from vllm.v1.kv_hints.fields import Blocks, Location, OutputTokens, TokenRange

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.request import Request

_TTL_SECONDS = {"sec": 1.0, "ms": 1e-3, "us": 1e-6}
_NO_REQUEST = KvHintResult("unsupported", reason="the hint has no request")
_NO_BLOCK_HASHES = KvHintResult(
    "unsupported", reason="block_hashes is not supported by the G1 executor yet"
)
_INCREASING = KvHintResult(
    "rejected",
    reason="priorities must be non-increasing across token positions "
    "(prefix-cache constraint)",
)
_APPLIED = KvHintResult("applied")


def _token_range(blocks: Blocks, request: "Request") -> tuple[int, int | None] | None:
    """The `[start, end)` token range a selector names, or None when the G1
    executor cannot resolve it."""
    if isinstance(blocks, TokenRange):
        return blocks.start, blocks.end
    if isinstance(blocks, OutputTokens):
        return request.num_prompt_tokens, None
    return None


class _G1Executor:
    locations: frozenset[Location] = frozenset({"GPU"})

    def __init__(self, kv_cache_manager: "KVCacheManager") -> None:
        self.kv_cache_manager = kv_cache_manager

    def _apply(self, request: "Request", directives: Sequence[RetainDirective]) -> None:
        if directives:
            self.kv_cache_manager.apply_priority_directives(
                request, directives, request.session_id
            )


class G1PriorityExecutor(_G1Executor):
    """Runs `vllm.set_priority` on the GPU block pool."""

    def apply(
        self, hints: Sequence[SetPriority], request: "Request | None"
    ) -> list[KvHintResult]:
        if request is None:
            return [_NO_REQUEST] * len(hints)
        results: list[KvHintResult] = [_NO_BLOCK_HASHES] * len(hints)
        ranged: list[tuple[int, int, int | None]] = []
        for index, hint in enumerate(hints):
            token_range = _token_range(hint.blocks, request)
            if token_range is not None:
                ranged.append((index, *token_range))
        # A prefix cache can only serve a block whose predecessors survived,
        # so a later range must not ask for more than an earlier one.
        directives: list[RetainDirective] = []
        last_priority: int | None = None
        for index, start, end in sorted(ranged, key=lambda r: (r[1], r[0])):
            hint = hints[index]
            if last_priority is not None and hint.priority > last_priority:
                results[index] = _INCREASING
                continue
            last_priority = hint.priority
            ttl_s = hint.ttl_value * _TTL_SECONDS[hint.ttl_unit]
            directives.append(RetainDirective(hint.priority, start, end, ttl_s))
            results[index] = _APPLIED
        self._apply(request, directives)
        return results


class G1ClearPriorityExecutor(_G1Executor):
    """Runs `vllm.clear_priority` on the GPU block pool: drops the session's
    hold on the named blocks."""

    def apply(
        self, hints: Sequence[ClearPriority], request: "Request | None"
    ) -> list[KvHintResult]:
        if request is None:
            return [_NO_REQUEST] * len(hints)
        results: list[KvHintResult] = []
        directives: list[RetainDirective] = []
        for hint in hints:
            token_range = _token_range(hint.blocks, request)
            if token_range is None:
                results.append(_NO_BLOCK_HASHES)
                continue
            start, end = token_range
            directives.append(RetainDirective(priority=0, start=start, end=end))
            results.append(_APPLIED)
        self._apply(request, directives)
        return results
