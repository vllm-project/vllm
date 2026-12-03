# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Decode-side staging for speculative NIXL push prefix restores."""

from collections.abc import Callable, Sequence
from concurrent.futures import Future
from dataclasses import dataclass

import torch

from vllm.logger import init_logger
from vllm.utils.gpu_sync_debug import gpu_sync_allowed

logger = init_logger(__name__)


@dataclass
class StagedPrefix:
    """A complete prefix in private staging memory, ready for a local copy.

    The Store retains the staging memory while the result is referenced.
    copy_to must copy all layers of the group onto the current CUDA stream.
    It receives final destination IDs only after the producer asks to write.
    """

    block_count: int
    copy_to: Callable[[Sequence[int]], None]


# Store integrations may decline a request by returning None. A running read
# owns its staging memory until every Store writer has drained, even on error.
PrefixReader = Callable[
    [str, list[int], int, int, int], Future[StagedPrefix | None] | None
]


@dataclass
class PrefixOffer:
    token: str
    engine_id: str
    blocks: tuple[int, ...]
    expires: float
    read: Future[StagedPrefix | None] | None
    committed: int = 0
    event: torch.cuda.Event | None = None

    def discard(self) -> None:
        if self.event is not None:
            # A receive failure may finish the request during a local commit.
            # Fence before the scheduler can recycle its destination blocks.
            with gpu_sync_allowed():
                self.event.synchronize()
            self.event = None
        if self.read is not None:
            self.read.cancel()
            self.read = None
        self.blocks = ()

    def freeze(self) -> int | None:
        if self.event is None:
            self._start_commit()
        if self.event is not None:
            if not self.event.query():
                return None
            self.event = None
        self.discard()
        return self.committed

    def _start_commit(self) -> None:
        if self.read is None or not self.read.done() or self.read.cancelled():
            return
        try:
            prefix = self.read.result()
            if (
                prefix is None
                or type(prefix.block_count) is not int
                or not 0 < prefix.block_count <= len(self.blocks)
            ):
                return
            stream = torch.cuda.current_stream()
            event = torch.cuda.Event()
        except Exception:
            logger.warning("Could not restore a staged KV prefix", exc_info=True)
            return

        try:
            prefix.copy_to(self.blocks[: prefix.block_count])
        except Exception:
            # A failed copy can already have enqueued destination writes.
            logger.warning("Could not commit a staged KV prefix", exc_info=True)
            count = 0
        else:
            count = prefix.block_count
        try:
            event.record(stream)
        except Exception:
            # If the fence itself fails, propagate the CUDA failure before any
            # reply or release. Overlapping a possibly live copy is unsafe.
            with gpu_sync_allowed():
                stream.synchronize()
            return
        self.event = event
        self.committed = count
