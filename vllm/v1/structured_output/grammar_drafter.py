# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Grammar-as-a-Drafter (GaaD) scheduler-side draft-row planner.

Where a structured-output request's grammar admits exactly one continuation
string, the canonical tokens of that continuation are placed into the request's
draft row with flag `DRAFT_FLAG_GRAMMAR`; grammar-valid model drafts at free
positions keep flag `DRAFT_FLAG_MODEL`, and `DRAFT_FLAG_EMPTY` (`0`) is
reserved for empty/padded slots on backends with static-width rows. Planning
runs in `EngineCore` when draft proposals reach `Scheduler.update_draft_token_ids`
under synchronous scheduling, starting from the grammar state committed by the
previous step.

Row merge rules:
* a model draft matching the grammar-forced token is flagged `GRAMMAR`;
* a model draft at a free position accepted by the grammar is flagged `MODEL`;
* a model draft disagreeing with the forced token, or rejected by the grammar,
  ends the model prefix;
* remaining slots up to `width` are filled with grammar-forced tokens.

Short rows (lengths `0..width`) are emitted unpadded so GPU verification and
CPU grammar bitmask filling do not waste work on repeated filler tokens during
free-text spans.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from vllm.v1.structured_output.backend_types import StructuredOutputGrammar

if TYPE_CHECKING:
    from vllm.sampling_params import SamplingParams
    from vllm.tokenizers import TokenizerLike
    from vllm.v1.request import Request
    from vllm.v1.structured_output import StructuredOutputManager

DRAFT_FLAG_EMPTY = 0
DRAFT_FLAG_MODEL = 1
DRAFT_FLAG_GRAMMAR = 2


class GrammarCursor:
    """Walks a `StructuredOutputGrammar` along a draft row;
    `rollback` restores it.
    """

    def __init__(
        self,
        grammar: StructuredOutputGrammar,
        tokenizer: TokenizerLike,
        request_id: str,
    ):
        self._grammar = grammar
        self._tokenizer = tokenizer
        self._request_id = request_id
        self._advanced = 0
        # Remaining tokens in the current forced run, or None before lookup.
        self._run: list[int] | None = None

    def forced_next(self) -> int | None:
        """Return the uniquely forced next token ID, or None if free/terminated."""
        if self._run is None:
            if self._grammar.is_terminated():
                self._run = []
            else:
                self._run = self._grammar.find_jump_forward_tokens(self._tokenizer)
        return self._run[0] if self._run else None

    def advance(self, token: int) -> bool:
        """Advance past `token` if the grammar is active and accepts it."""
        if self._grammar.is_terminated():
            return False
        if not self._grammar.accept_tokens(self._request_id, [token]):
            return False
        self._advanced += 1
        if self._run and self._run[0] == token:
            # Re-query once the current forced run is exhausted.
            self._run = self._run[1:] or None
        else:
            self._run = None
        return True

    def rollback(self) -> None:
        """Restore the grammar to the exact state prior to planning."""
        if self._advanced:
            self._grammar.rollback(self._advanced)
        self._advanced = 0
        self._run = None


def plan_draft_row(
    model_draft: Sequence[int], cursor: GrammarCursor, width: int
) -> tuple[list[int], list[int]]:
    """Merge model draft proposals with grammar-forced tokens up to `width` slots."""
    tokens: list[int] = []
    flags: list[int] = []
    for token in model_draft[:width]:
        if isinstance(token, bool) or not isinstance(token, (int, np.integer)):
            break
        token_id = int(token)
        if token_id < 0:
            break
        forced = cursor.forced_next()
        if (forced is not None and forced != token_id) or not cursor.advance(token_id):
            break
        tokens.append(token_id)
        flags.append(DRAFT_FLAG_GRAMMAR if forced == token_id else DRAFT_FLAG_MODEL)
    while len(tokens) < width:
        forced = cursor.forced_next()
        if forced is None or not cursor.advance(forced):
            break
        tokens.append(forced)
        flags.append(DRAFT_FLAG_GRAMMAR)
    return tokens, flags


def _has_penalties(params: SamplingParams) -> bool:
    return (
        params.presence_penalty != 0.0
        or params.frequency_penalty != 0.0
        or params.repetition_penalty != 1.0
    )


def _is_valid_token_id(token: Any, vocab_size: int | None) -> bool:
    if isinstance(token, bool) or not isinstance(token, (int, np.integer)):
        return False
    token_id = int(token)
    if token_id < 0:
        return False
    return vocab_size is None or token_id < vocab_size


class GrammarDrafter:
    """Scheduler-side GaaD planner and optional fast-mode bitmask forcer."""

    def __init__(
        self,
        num_speculative_tokens: int,
        fast: bool,
        structured_output_manager: StructuredOutputManager,
    ):
        self.num_speculative_tokens = num_speculative_tokens
        self.fast = fast
        self.structured_output_manager = structured_output_manager
        self._masked_token_ids = self._load_masked_token_ids(structured_output_manager)
        # req_id -> (planned tokens, per-slot flags) pending scheduling (mirrors
        # `request.spec_token_ids` lifetime).
        self._rows: dict[str, tuple[list[int], list[int]]] = {}
        # Snapshot of rows scheduled in the most recent `schedule()` call,
        # retained through `force_grammar_slots()`.
        self._scheduled_rows: dict[str, tuple[list[int], list[int]]] = {}

    @staticmethod
    def _load_masked_token_ids(
        structured_output_manager: StructuredOutputManager,
    ) -> frozenset[int]:
        vllm_config = getattr(structured_output_manager, "vllm_config", None)
        model_config = getattr(vllm_config, "model_config", None)
        masked = getattr(model_config, "masked_token_ids", None)
        if not masked:
            return frozenset()
        return frozenset(int(t) for t in masked)

    def begin_round(self) -> None:
        """Discard all pending and scheduled planned rows."""
        self._rows.clear()
        self._scheduled_rows.clear()

    def discard(self, req_id: str) -> None:
        """Invalidate any pending or scheduled planned row for `req_id`."""
        self._rows.pop(req_id, None)
        self._scheduled_rows.pop(req_id, None)

    def _is_sampling_params_eligible(
        self, request: Request, params: SamplingParams | None
    ) -> bool:
        if params is None:
            return False
        if _has_penalties(params):
            return False
        if getattr(params, "allowed_token_ids", None):
            return False
        if getattr(params, "bad_words", None) or getattr(
            params, "bad_words_token_ids", None
        ):
            return False
        if getattr(params, "logits_processors", None):
            return False
        if getattr(params, "thinking_token_budget", None) is not None:
            return False
        min_tokens = getattr(params, "min_tokens", 0) or 0
        if min_tokens > 0 and request.num_output_tokens < min_tokens:
            return False
        if self.fast:
            if getattr(params, "logprobs", None) is not None or getattr(
                params, "logprob_token_ids", None
            ):
                return False
            if getattr(params, "logit_bias", None):
                return False
        return True

    def _get_vocab_size(self, grammar: Any = None) -> int | None:
        vocab_size = getattr(grammar, "vocab_size", None)
        if (
            isinstance(vocab_size, int)
            and not isinstance(vocab_size, bool)
            and vocab_size > 0
        ):
            return vocab_size
        vllm_config = getattr(self.structured_output_manager, "vllm_config", None)
        model_config = getattr(vllm_config, "model_config", None)
        get_vocab_size = getattr(model_config, "get_vocab_size", None)
        if callable(get_vocab_size):
            vocab_size = get_vocab_size()
            if (
                isinstance(vocab_size, int)
                and not isinstance(vocab_size, bool)
                and vocab_size > 0
            ):
                return vocab_size
        return None

    def _cursor(self, request: Request) -> tuple[GrammarCursor, int, int | None] | None:
        """Build a cursor at `request`'s committed grammar state and row width,
        or return None when GaaD should skip the request."""
        if request.is_prefill_chunk or request.num_output_placeholders:
            return None
        structured = request.structured_output_request
        if structured is None:
            return None
        grammar = structured.grammar
        # StructuredOutputRequest.grammar returns None while compiling
        # (_grammar holds the Future) or an Exception on failure.
        if (
            not isinstance(grammar, StructuredOutputGrammar)
            or not grammar.supports_jump_forward()
            or grammar.is_terminated()
        ):
            return None
        manager = self.structured_output_manager
        tokenizer = getattr(manager, "tokenizer", None)
        if tokenizer is None:
            return None
        if manager._get_constraint_bounds(request, ()).constraint_start != 0:
            # Still reasoning: the grammar does not constrain yet.
            return None
        if not self._is_sampling_params_eligible(request, request.sampling_params):
            return None
        if request.max_tokens is None:
            width = self.num_speculative_tokens
        else:
            width = min(
                self.num_speculative_tokens,
                request.max_tokens - request.num_output_tokens - 1,
            )
        if width <= 0:
            return None
        cursor = GrammarCursor(grammar, tokenizer, request.request_id)
        return cursor, width, self._get_vocab_size(grammar)

    def _is_valid_planned_row(
        self,
        tokens: Sequence[int],
        flags: Sequence[int],
        vocab_size: int | None,
        stop_token_ids: Collection[int] | None,
    ) -> bool:
        if len(tokens) != len(flags) or len(tokens) > self.num_speculative_tokens:
            return False
        for token, flag in zip(tokens, flags):
            if not _is_valid_token_id(token, vocab_size):
                return False
            token_id = int(token)
            if flag == DRAFT_FLAG_GRAMMAR:
                if stop_token_ids and token_id in stop_token_ids:
                    return False
                if self.fast and token_id in self._masked_token_ids:
                    return False
        return True

    def plan(self, request: Request) -> bool:
        """Plan and publish `request.spec_token_ids` when eligible.

        Returns True if the request was planned by GaaD. When False is
        returned, `request.spec_token_ids` is left untouched so the caller
        can fall back to standard grammar trimming.
        """
        # Any re-plan supersedes a prior pending row for this request.
        self._rows.pop(request.request_id, None)
        start = self._cursor(request)
        if start is None:
            return False
        cursor, width, vocab_size = start
        try:
            tokens, flags = plan_draft_row(request.spec_token_ids, cursor, width)
        finally:
            cursor.rollback()

        params = request.sampling_params
        stop_token_ids = (
            getattr(params, "all_stop_token_ids", None)
            or getattr(params, "stop_token_ids", None)
            if params is not None
            else None
        )
        if not self._is_valid_planned_row(tokens, flags, vocab_size, stop_token_ids):
            return False

        normalized_tokens = [int(t) for t in tokens]
        request.spec_token_ids = normalized_tokens
        if normalized_tokens:
            self._rows[request.request_id] = (normalized_tokens, flags)
        return True

    @staticmethod
    def _match_row_flags(
        rows: Mapping[str, tuple[list[int], list[int]]],
        req_id: str,
        scheduled: Sequence[int] | None,
    ) -> list[int] | None:
        if not scheduled:
            return None
        planned = rows.get(req_id)
        if planned is None:
            return None
        tokens, flags = planned
        # Scheduler may schedule a prefix of the planned row under a token
        # budget; any mismatch means this row was not planned by GaaD.
        if list(scheduled) != tokens[: len(scheduled)]:
            return None
        return list(flags[: len(scheduled)])

    def get_scheduled_flags(
        self,
        scheduled_spec_decode_tokens: Mapping[str, Sequence[int]],
    ) -> dict[str, list[int]] | None:
        """Return per-slot draft source flags aligned with
        `scheduled_spec_decode_tokens` for pending GaaD-planned requests, or
        `None` when no GaaD-planned rows are present."""
        if not self._rows or not scheduled_spec_decode_tokens:
            return None
        scheduled_flags: dict[str, list[int]] = {}
        for req_id, scheduled in scheduled_spec_decode_tokens.items():
            flags = self._match_row_flags(self._rows, req_id, scheduled)
            if flags is not None:
                scheduled_flags[req_id] = flags
        return scheduled_flags or None

    def consume_scheduled_flags(
        self,
        scheduled_spec_decode_tokens: Mapping[str, Sequence[int]],
        consumed_req_ids: Collection[str],
    ) -> dict[str, list[int]] | None:
        """Consume pending planned rows for requests scheduled in this step.

        Deferred requests not in `consumed_req_ids` keep their pending planned
        rows across rounds. Consumed rows with scheduled draft tokens are
        snapshotted in `_scheduled_rows` until `force_grammar_slots()` or the
        next `consume_scheduled_flags()` call.
        """
        self._scheduled_rows.clear()
        if not self._rows:
            return None
        scheduled_flags: dict[str, list[int]] = {}
        for req_id, scheduled in scheduled_spec_decode_tokens.items():
            flags = self._match_row_flags(self._rows, req_id, scheduled)
            if flags is not None:
                scheduled_flags[req_id] = flags
                self._scheduled_rows[req_id] = (list(scheduled), flags)
        for req_id in consumed_req_ids:
            self._rows.pop(req_id, None)
        return scheduled_flags or None

    def force_grammar_slots(
        self,
        grammar_bitmask: np.ndarray | None,
        structured_output_request_ids: Sequence[str],
        scheduled_spec_decode_tokens: dict[str, list[int]],
        scheduled_spec_decode_flags: Mapping[str, Sequence[int]] | None = None,
    ) -> int:
        """Fast mode: restrict each scheduled `GRAMMAR` slot's bitmask row to
        its drafted token so target verification accepts it unconditionally.

        `StructuredOutputManager.grammar_bitmask` assigns each request a
        block of `num_speculative_tokens + 1` rows; row `base + i` masks
        draft slot `i` and row `base + len(scheduled)` masks the bonus
        token (left untouched). Returns the number of forced slots.
        """
        if not self.fast or grammar_bitmask is None:
            self._scheduled_rows.clear()
            return 0
        if (
            scheduled_spec_decode_flags is None
            and not self._scheduled_rows
            and not self._rows
        ):
            return 0
        words: Any = grammar_bitmask.view(np.uint32)
        stride = self.num_speculative_tokens + 1
        vocab_size = self._get_vocab_size()
        num_forced = 0
        for index, req_id in enumerate(structured_output_request_ids):
            scheduled = scheduled_spec_decode_tokens.get(req_id)
            if not scheduled:
                continue
            flags: Sequence[int] | None
            if scheduled_spec_decode_flags is not None:
                flags = scheduled_spec_decode_flags.get(req_id)
                if flags is None or len(flags) != len(scheduled):
                    continue
            else:
                flags = self._match_row_flags(
                    self._scheduled_rows, req_id, scheduled
                ) or self._match_row_flags(self._rows, req_id, scheduled)
                if flags is None:
                    continue
            base = index * stride
            for slot, (token, flag) in enumerate(zip(scheduled, flags)):
                if flag != DRAFT_FLAG_GRAMMAR:
                    continue
                if not _is_valid_token_id(token, vocab_size):
                    continue
                token_id = int(token)
                row_idx = base + slot
                if row_idx >= words.shape[0]:
                    continue
                row = words[row_idx]
                word_idx = token_id >> 5
                if word_idx >= row.shape[0]:
                    continue
                row[:] = 0
                row[word_idx] = np.uint32(1 << (token_id & 31))
                num_forced += 1
        self._scheduled_rows.clear()
        return num_forced
