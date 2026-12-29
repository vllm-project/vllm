# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.scheduler.state import (  # noqa: E501
    RequestOffloadState,
    SchedulerOffloadConfig,
)
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_offload.base import (
    OffloadKey,
    get_offload_block_hash,
    get_offload_group_idx,
)
from vllm.v1.request import RequestStatus

# Stored chunks to remember. The oldest are forgotten first, and the eviction
# policy alone decides about them.
_MAX_TRACKED_CHUNKS = 64_000


@dataclass(slots=True)
class _Turn:
    """The window chunks, with their positions, that one request leaves behind."""

    # Those it stored for its continuation.
    stored: dict[OffloadKey, int]
    # Those that a retry of the request needs to resume where it did.
    fallback: dict[OffloadKey, int] = field(default_factory=dict)
    # The turn that the fallback comes from.
    previous: "_Turn | None" = None
    num_continuations: int = 0


class PromptEnds:
    """Finds the window chunks that no later turn of a conversation needs.

    A sliding-window or recurrent group is read only right before the position
    where a request resumes. The next turn resumes where the last one ended, so
    the window chunks of older turns only take up room. Those of the last turn
    but one are kept for a retry or an edited message. An end that two requests
    continued is a shared prefix and is left to the eviction policy.
    """

    def __init__(self, config: SchedulerOffloadConfig):
        self._tokens_per_hash = config.tokens_per_hash
        self._window_groups = {
            group.group_idx: group
            for group in config.kv_group_configs
            if group.sliding_window_size_in_chunks is not None
        }
        # Block hash at the end of a stored chunk -> its turn, oldest first.
        self._turns: OrderedDict[bytes, _Turn] = OrderedDict()

    def on_chunks_offered(
        self,
        req_status: RequestOffloadState,
        keys: Sequence[OffloadKey],
        positions: Sequence[int],
    ) -> None:
        """Record the window chunks of a store that the manager accepted."""
        for key, position in zip(keys, positions):
            if get_offload_group_idx(key) in self._window_groups:
                req_status.window_chunks[key] = position

    def on_request_finished(self, req_status: RequestOffloadState) -> list[OffloadKey]:
        """Track what the request stored, and return the chunks it superseded."""
        request = req_status.req
        if request.status not in (
            RequestStatus.FINISHED_STOPPED,
            RequestStatus.FINISHED_LENGTH_CAPPED,
            RequestStatus.FINISHED_REPETITION,
        ):
            return []

        end, previous = self._find_previous(req_status)
        # Other requests resume at the end of a shared prefix, so the chunks up
        # to there are not the request's own.
        start = max(end, request.shared_prefix_boundary)
        stored = {
            key: position
            for key, position in req_status.window_chunks.items()
            if position > start
        }
        if not stored:
            return []

        turn = _Turn(stored)
        superseded: list[OffloadKey] = []
        if previous is not None:
            previous.num_continuations += 1
            kept = previous.stored
            if (
                previous.previous is not None
                and previous.previous.num_continuations == 1
            ):
                kept = previous.fallback | kept
            turn.fallback = self._get_needed(kept, end)
            turn.previous = previous
            if previous.num_continuations == 1:
                superseded = [
                    key
                    for key in kept
                    if key not in turn.fallback and key not in stored
                ]
                previous.previous = None

        for key in stored:
            block_hash = get_offload_block_hash(key)
            self._turns[block_hash] = turn
            self._turns.move_to_end(block_hash)
        while len(self._turns) > _MAX_TRACKED_CHUNKS:
            self._turns.popitem(last=False)
        return superseded

    def _find_previous(
        self, req_status: RequestOffloadState
    ) -> tuple[int, _Turn | None]:
        """The last tracked position up to where the request resumed, and its turn.

        The request can resume later than that: the device cache also holds the
        output of the turn before.
        """
        block_hashes = req_status.req.block_hashes
        num_hashes = (req_status.resumed_at or 0) // self._tokens_per_hash
        for idx in range(num_hashes - 1, -1, -1):
            turn = self._turns.get(block_hashes[idx])
            if turn is not None:
                return (idx + 1) * self._tokens_per_hash, turn
        return 0, None

    def _get_needed(
        self, chunks: dict[OffloadKey, int], end: int
    ) -> dict[OffloadKey, int]:
        """The chunks among these that a request needs to resume at `end`."""
        needed: dict[OffloadKey, int] = {}
        for key, position in chunks.items():
            group = self._window_groups[get_offload_group_idx(key)]
            window = group.load_window_size_in_chunks(end)
            assert window is not None
            first_chunk = cdiv(end, group.tokens_per_chunk) - window
            if position <= end and position > first_chunk * group.tokens_per_chunk:
                needed[key] = position
        return needed
