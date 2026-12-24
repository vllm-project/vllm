# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Under the priority policy: `low_priority_prefill_tokens_per_step` caps the
prefill a step gives requests above priority 0 while a request of priority 0 or
less waits or prefills, and `reserved_priority_slots` keeps running slots for
such a request."""

import pytest

from vllm.config import SchedulerConfig
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request

from .test_scheduler import (
    create_requests_with_priority,
    create_scheduler_with_priority,
)

pytestmark = pytest.mark.cpu_test

AGENT, CHAT = 10, 0


def make(
    *,
    prefill_cap: int = 0,
    reserved: int = 0,
    budget: int = 256,
    max_num_seqs: int = 16,
) -> Scheduler:
    """Chunks of at most 128 tokens, `budget` tokens a step."""
    scheduler = create_scheduler_with_priority(
        max_num_seqs=max_num_seqs,
        max_num_batched_tokens=budget,
        long_prefill_token_threshold=128,
        max_model_len=2048,
    )
    scheduler.low_priority_prefill_tokens = prefill_cap
    scheduler.reserved_priority_slots = reserved
    return scheduler


def add(
    scheduler: Scheduler, req_id: str, priority: int, num_tokens: int, arrival: float
) -> Request:
    request = create_requests_with_priority(
        1, [priority], [arrival], num_tokens=num_tokens, req_ids=[req_id]
    )[0]
    scheduler.add_request(request)
    return request


def step(scheduler: Scheduler) -> dict[str, int]:
    """One step; a request whose prompt is done samples a token."""
    output = scheduler.schedule()
    req_ids = list(output.num_scheduled_tokens)
    sampled = [
        [1]
        if scheduler.requests[r].num_computed_tokens >= scheduler.requests[r].num_tokens
        else []
        for r in req_ids
    ]
    scheduler.update_from_output(
        output,
        ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=sampled,
            logprobs=None,
            prompt_logprobs_dict={},
            pooler_output=[],
        ),
    )
    return dict(output.num_scheduled_tokens)


def test_agents_share_a_prefill_cap_while_a_chat_waits():
    """Two agents' chunks fill the step and a chat waits behind them. The cap
    leaves the agents 128 prefill tokens together, so their second chunk does
    not take the step the chat then fills."""
    scheduler = make(prefill_cap=128)
    add(scheduler, "a1", AGENT, 1000, 1.0)
    add(scheduler, "a2", AGENT, 1000, 2.0)
    assert step(scheduler) == {"a1": 128, "a2": 128}
    add(scheduler, "chat", CHAT, 300, 3.0)
    assert step(scheduler) == {"a1": 128, "chat": 128}


def test_a_prefilling_chat_caps_agents_once_the_waiting_queue_drains():
    """A chat that is already running and still prefilling caps the agents,
    not only one that is still waiting."""
    scheduler = make(prefill_cap=128, budget=512)
    add(scheduler, "chat", CHAT, 1000, 1.0)
    add(scheduler, "a1", AGENT, 1000, 2.0)
    add(scheduler, "a2", AGENT, 1000, 3.0)
    assert step(scheduler) == {"chat": 128, "a1": 128}
    assert step(scheduler) == {"chat": 128, "a1": 128}


@pytest.mark.parametrize("reserved", [0, 1])
def test_running_slots_kept_for_chats(reserved: int):
    """Four running slots, one kept for chats: three agents run and a chat
    that arrives later takes the fourth."""
    scheduler = make(reserved=reserved, max_num_seqs=4, budget=1024)
    for i in range(5):
        add(scheduler, f"a{i}", AGENT, 100, float(i))
    step(scheduler)
    assert len(scheduler.running) == 4 - reserved
    add(scheduler, "chat", CHAT, 100, 9.0)
    scheduled = step(scheduler)
    assert ("chat" in scheduled) == bool(reserved)
    assert len(scheduler.running) == 4


def test_every_slot_reserved_is_refused():
    with pytest.raises(ValueError, match="reserved_priority_slots"):
        SchedulerConfig(
            max_num_seqs=4,
            max_num_batched_tokens=2048,
            max_model_len=2048,
            is_encoder_decoder=False,
            reserved_priority_slots=4,
        )
