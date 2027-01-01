# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Rank-local handoff from the eager draft KV store to an eager C1 query.

Only the already rejoined SIDEPREP stream can publish. Its last operation
must be the fused context store. The main stream submits at most eight
waiting waves, only after the whole producer has been submitted. Neither
operation is captured. An incomplete match takes SIDECTX's event instead.
"""

import os
from dataclasses import dataclass

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)


@dataclass(eq=False)
class _Mailbox:
    words: torch.Tensor
    main: torch.cuda.Stream
    prep: torch.cuda.Stream
    generation: int = 0


@dataclass(eq=False)
class _Ticket:
    box: _Mailbox
    batch: object
    generation: int
    released: bool = False
    claimed: bool = False

    @property
    def args(self):
        return self.box.words, self.generation


def bf16_context() -> bool:
    return os.getenv("K31_DRAFT_BF16_STACK") == "1"


def enabled() -> bool:
    return (
        os.getenv("K31_QUERY_TICKET") == "1"
        and os.getenv("K31_QUERY_EVENT") == "1"
        and bf16_context()
        and bool(torch.version.hip)
    )


def supported(device):
    props = torch.cuda.get_device_properties(device)
    return getattr(props, "gcnArchName", "").split(":")[0] == "gfx950"


def offer(runner, side, batch, main, prep):
    from . import sideprep

    if (
        not enabled()
        or getattr(side, "pending", None) is not None
        or prep is side.stream
        or getattr(batch, "_sd_head_token", None) is None
        or batch.num_reqs != 1
        or batch.num_tokens != 8
        or batch.num_draft_tokens != 7
        or batch.has_prefill
        or batch.has_structured_output_reqs
        or not sideprep.can_share_query_event(runner, batch, preparing=prep)
    ):
        return None
    box = getattr(side, "mailbox", None)
    if box is None:
        if not supported(main.device):
            return None
        # Allocate on main and order the initial zeroing on BOTH streams.
        # Neither a recycled allocation nor an old ready word can match.
        words = torch.zeros((8, 64), dtype=torch.int32, device=main.device)
        words.record_stream(prep)
        prep.wait_stream(main)
        side.mailbox = box = _Mailbox(words, main, prep)
    if box.main != main or box.prep is not prep or box.generation >= 0x7FFFFFFF:
        return None
    # Never recycle a generation, even after a decline or exception.
    box.generation += 1
    return _Ticket(box, batch, box.generation)


def producer(positions, kv, *, bf16_cache=False):
    """A private, ephemeral positions view carries the offer through DSpark."""
    t = getattr(positions, "_sd_ctx_offer", None)
    if (
        type(t) is _Ticket
        and not t.released
        and t.generation == t.box.generation
        and bf16_cache
        and bf16_context()
        and kv.shape == (8, 5, 2, 2, 64)
        and kv.dtype == torch.bfloat16
        and kv.device == t.box.words.device
        and torch.cuda.current_stream() == t.box.prep
        and not torch.cuda.is_current_stream_capturing()
    ):
        return t
    return None


def claim(runner, batch, states, queries):
    from . import sideprep

    side = getattr(getattr(runner, "speculator", None), "_sd_side", None)
    if side is None:
        return None
    t = getattr(side, "pending", None)
    if (
        type(t) is _Ticket
        and t.released
        and not t.claimed
        and t.batch is batch
        and t.box is side.mailbox
        and t.generation == t.box.generation
        and states >= queries + 8
        and enabled()
        and side.ready_stream is t.box.prep
        and torch.cuda.current_stream() == t.box.main
        and sideprep.can_share_query_event(runner, batch)
    ):
        t.claimed = True
        return t
    return None


def join(side, batch=None, rejected=None, event=None):
    """Consume once. A missing mark or late decline records a fresh event."""
    t = getattr(side, "pending", None)
    main = torch.cuda.current_stream()
    if t is not None:
        if (
            event is not None
            and t.batch is batch
            and t.box is side.mailbox
            and t.generation == t.box.generation
            and t.claimed
            and side.ready_stream is t.box.prep
            and main == t.box.main
            and getattr(rejected, "_sd_ctx_acquired", None) is t
            and not torch.cuda.is_current_stream_capturing()
        ):
            del rejected._sd_ctx_acquired
            side.pending = None
            logger.info_once("K31_QUERY_TICKET joined C1 context in post-verify")
            return
        # The SIDEPREP rejoin has no work queued behind this store until
        # prepare_graph_replay returns. Never wait on a prior event record.
        side.done.record(t.box.prep)
    main.wait_event(side.done)
    if t is not None:
        side.pending = None
