# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step fence for KV transfers into or out of a request's blocks.

A finished request's blocks are freed once its last step's output is processed,
but GPU work of that step (the drafter and other post-sample side streams, which
run after the output copy) can still write them. A transfer is not stream-ordered
against that work: a READ or a remote WRITE into reused blocks can land before it
and be overwritten, and a WRITE out of a finishing request's blocks can read them
while they are still being written.

The GPU KV connector records an event before each step's forward. Transfers into
newly allocated blocks, and pushes out of a finished request's blocks, wait for the
event of the step that handed them over. The engine's main thread never waits: the
deferred work is posted by a later poll or by the connector's own thread.

`VLLM_KV_TRANSFER_STEP_FENCE=0` turns the fence off.
"""

import torch

import vllm.envs as envs

_pre_forward_event: torch.cuda.Event | None = None


def enabled() -> bool:
    return envs.VLLM_KV_TRANSFER_STEP_FENCE


def record_pre_forward() -> None:
    """Record the fence event; called before a step's GPU work is enqueued."""
    global _pre_forward_event
    if not enabled() or not torch.cuda.is_available():
        return
    event = torch.cuda.Event()
    event.record()
    _pre_forward_event = event


def current_event() -> torch.cuda.Event | None:
    """An event that completes once the GPU work enqueued before the current
    step's forward is done (without a recorded one, a fresh event on the current
    stream: a superset)."""
    if not enabled() or not torch.cuda.is_available():
        return None
    event = _pre_forward_event
    if event is None:
        event = torch.cuda.Event()
        event.record()
    return event


def done(event: torch.cuda.Event | None) -> bool:
    return event is None or event.query()
