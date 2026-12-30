# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mixed-step branch fork for the GDP mixer.

Between the in_proj split and the gated-norm join, a mixed step's GDP mixer has
two independent branches: the speculative-decode verify (conv update and MTP
recurrence on the decode rows) and the prefill chunk scan (conv and the chunked
prefill kernel on the prefill rows). They read and write disjoint rows of the
inputs and of the output, and disjoint state slots, so they run concurrently:
the prefill branch, the longer chain, on a high-priority side stream that
first waits for the compute stream (fork), so that its blocks dispatch first
and the verify fills the idle SMs; the compute stream waits for the side
stream before anything reads the output (join). The kernels, their arguments
and their arithmetic are unchanged; only the issue order across two streams
changes. The MoE and every merged GEMM and collective stay one call over all
rows, so the prefill rows keep sharing the decode rows' expert-weight pass.
"""

from collections.abc import Callable
from typing import TypeVar

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_DecodeOut = TypeVar("_DecodeOut")
_PrefillOut = TypeVar("_PrefillOut")

# The side stream's priority (lower is higher; the compute stream is at 0).
SIDE_PRIORITY = -1

_streams: dict[torch.device, torch.cuda.Stream] = {}
# device -> (fork, join) events, reused by every call: each record precedes its
# wait within one call, and a wait binds the record made before it (CUDA
# semantics, eager and in stream capture), so reuse only saves the host two
# event creations per call.
_events: dict[torch.device, tuple[torch.cuda.Event, torch.cuda.Event]] = {}


def _side_stream(device: torch.device) -> torch.cuda.Stream:
    stream = _streams.get(device)
    if stream is None:
        stream = torch.cuda.Stream(device=device, priority=SIDE_PRIORITY)
        _streams[device] = stream
        logger.info_once(
            "GDP mixed-step fork: the prefill branch on a side stream (priority %d)",
            stream.priority,
        )
    return stream


def run_pair(
    decode_fn: Callable[[], _DecodeOut],
    prefill_fn: Callable[[], _PrefillOut],
    device: torch.device,
) -> tuple[_DecodeOut, _PrefillOut]:
    """Run the decode and the prefill branch concurrently; return (decode,
    prefill).

    Every tensor either branch reads was made before the fork and stays
    referenced by the caller until after the join, and the side stream does
    nothing that is not behind a fork, so no allocator block changes hands
    between the streams while in use. Works eagerly and inside a CUDA graph
    capture (fork and join become graph edges).
    """
    main = torch.cuda.current_stream(device)
    side = _side_stream(device)
    events = _events.get(device)
    if events is None:
        events = _events[device] = (torch.cuda.Event(), torch.cuda.Event())
    fork, join = events
    fork.record(main)
    side.wait_event(fork)
    with torch.cuda.stream(side):
        prefill_out = prefill_fn()
        join.record(side)
    decode_out = decode_fn()
    main.wait_event(join)
    return decode_out, prefill_out
