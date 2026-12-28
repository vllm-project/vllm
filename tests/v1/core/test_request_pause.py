# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Resident decode pauses use a real scheduler and explicitly ordered model outputs."""

import pytest

from tests.config_utils import create_test_model_config
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.core.sched.request_pause import (
    PausableAsyncScheduler,
    PausableScheduler,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import RequestStatus

from .utils import create_requests, create_scheduler

pytestmark = pytest.mark.cpu_test


def make_scheduler(asynchronous=False, **kwargs):
    return create_scheduler(
        model=create_test_model_config().model,
        skip_tokenizer_init=True,
        max_model_len=128,
        max_num_batched_tokens=128,
        enable_prefix_caching=True,
        scheduler_cls=PausableAsyncScheduler if asynchronous else PausableScheduler,
        async_scheduling=asynchronous,
        **kwargs,
    )


def deliver(scheduler, step):
    keys = list(step.num_scheduled_tokens)
    return scheduler.update_from_output(
        step, ModelRunnerOutput(req_ids=keys, sampled_token_ids=[[37] for _ in keys])
    )


@pytest.mark.parametrize("pending", [0, 1, 2])
@pytest.mark.parametrize("n", [21, 32])
def test_only_the_held_request_stops_dispatching(n, pending):
    s = make_scheduler(bool(pending))
    a, b = create_requests(2, num_tokens=n, req_ids=["a", "b"], same_prompt=True)
    s.add_request(a)
    deliver(s, s.schedule())
    outstanding = [s.schedule() for _ in range(pending)]
    assert a.num_in_flight_tokens == pending
    assert a.num_output_placeholders == pending
    ready = s.pause_request("a", "first")
    assert ready.done() == (pending == 0)
    assert not s.has_requests()
    s.add_request(b)
    other = s.schedule()
    assert set(other.num_scheduled_tokens) == {"b"}
    for step in outstanding:
        assert not ready.done()
        deliver(s, step)
    assert ready.result(timeout=0) == 1 + pending
    saved = s.kv_cache_manager.get_block_ids("a")
    assert saved[0][0] == s.kv_cache_manager.get_block_ids("b")[0][0]
    deliver(s, other)
    for _ in range(3):
        step = s.schedule()
        assert step.num_scheduled_tokens == {"b": 1}
        deliver(s, step)
    assert b.num_output_tokens == 4
    assert a.num_output_tokens == 1 + pending
    assert s.kv_cache_manager.get_block_ids("a") == saved
    assert not s.resume_request("a", "stale")
    assert s.resume_request("a", "first")
    resumed = s.schedule()
    assert resumed.num_scheduled_tokens == {"a": 1, "b": 1}
    assert resumed.scheduled_new_reqs == []
    cached = resumed.scheduled_cached_reqs
    assert cached.num_computed_tokens[cached.req_ids.index("a")] == n + pending
    deliver(s, resumed)
    assert a.num_output_tokens == 2 + pending


@pytest.mark.parametrize("abort", [False, True])
def test_cancel_or_finish_during_drain_invalidates_ticket(abort):
    s = make_scheduler(True)
    (a,) = create_requests(1, max_tokens=2, req_ids=["a"])
    s.add_request(a)
    deliver(s, s.schedule())
    last = s.schedule()
    ready = s.pause_request("a", "old")
    assert not ready.done()
    if abort:
        s.finish_requests("a", RequestStatus.FINISHED_ABORTED)
    deliver(s, last)
    assert ready.result(timeout=0) is None
    assert not s.resume_request("a", "old")
    deliver(s, s.schedule())
    assert not s.has_requests()
    (next_a,) = create_requests(1, req_ids=["a"])
    s.add_request(next_a)
    deliver(s, s.schedule())
    assert s.pause_request("a", "new").result(timeout=0) == 1
    assert not s.resume_request("a", "old")
    assert not s.has_requests()
    assert s.resume_request("a", "new")
    assert s.schedule().num_scheduled_tokens == {"a": 1}


def test_cancel_controller_during_drain_does_not_leave_request_pinned():
    s = make_scheduler(True)
    (a,) = create_requests(1, req_ids=["a"])
    s.add_request(a)
    deliver(s, s.schedule())
    step = s.schedule()
    ready = s.pause_request("a", "lease")
    assert not ready.done()
    assert s.resume_request("a", "lease")
    assert ready.result(timeout=0) is None
    deliver(s, step)
    assert s.schedule().num_scheduled_tokens == {"a": 1}


def test_protects_residency_until_explicit_release():
    s = make_scheduler()
    (a,) = create_requests(1, req_ids=["a"])
    s.add_request(a)
    with pytest.raises(ValueError):
        s.pause_request("a", "early")
    deliver(s, s.schedule())
    assert s.pause_request("a", "first").result(timeout=0) == 1
    with pytest.raises(ValueError):
        s.pause_request("a", "second")
    with pytest.raises(RuntimeError):
        s.reset_prefix_cache(reset_running_requests=True)
    for mode in (PauseState.PAUSED_ALL, PauseState.PAUSED_NEW):
        with pytest.raises(RuntimeError):
            s.set_pause_state(mode)
    assert s.pause_state == PauseState.UNPAUSED
    assert s.has_unfinished_requests() and not s.has_requests()
    assert s.resume_request("a", "first")
    s.set_pause_state(PauseState.PAUSED_ALL)
    with pytest.raises(ValueError):
        s.pause_request("a", "late")
    s.set_pause_state(PauseState.UNPAUSED)
    assert s.schedule().num_scheduled_tokens == {"a": 1}


def test_waiting_for_capacity_goes_idle_until_abort_releases_held_pages():
    s = make_scheduler(num_blocks=4)
    a, b = create_requests(2, num_tokens=32, req_ids=["a", "b"])
    s.add_request(a)
    deliver(s, s.schedule())
    s.pause_request("a", "pin").result(timeout=0)
    s.add_request(b)
    assert s.has_requests()
    empty = s.schedule()
    assert not empty.num_scheduled_tokens
    deliver(s, empty)
    assert s.has_unfinished_requests() and not s.has_requests()
    assert s.blocked_by_pause
    s.finish_requests("a", RequestStatus.FINISHED_ABORTED)
    assert not s.blocked_by_pause
    assert s.has_requests()
    assert s.schedule().num_scheduled_tokens == {"b": 32}


def test_shutdown_releases_draining_and_ready_requests_together():
    s = make_scheduler(True)
    a, b = create_requests(2, req_ids=["a", "b"])
    for r in (a, b):
        s.add_request(r)
    deliver(s, s.schedule())
    assert s.pause_request("a", "first").result(timeout=0) == 1
    step = s.schedule()
    assert step.num_scheduled_tokens == {"b": 1}
    draining = s.pause_request("b", "second")
    assert not draining.done()
    assert not s.has_requests()
    s.release_pauses()
    assert draining.result(timeout=0) is None
    deliver(s, step)
    assert not s.resume_request("a", "first")
    assert not s.resume_request("b", "second")
    assert s.schedule().num_scheduled_tokens == {"a": 1, "b": 1}


def test_a_held_decode_cannot_keep_a_prefill_waiting_for_the_next_step():
    s = make_scheduler()
    a, b = create_requests(2, req_ids=["a", "b"])
    s.add_request(a)
    deliver(s, s.schedule())
    s.pause_request("a", "held").result(timeout=0)
    s.add_request(b)
    assert s.schedule(throttle_prefills=True).num_scheduled_tokens == {"b": 10}


def test_slot_limit_blocks_admission_until_held_request_completes():
    s = make_scheduler(max_num_seqs=1)
    a, b = create_requests(2, req_ids=["a", "b"], max_tokens=2)
    s.add_request(a)
    deliver(s, s.schedule())
    s.pause_request("a", "hold").result(timeout=0)
    s.add_request(b)
    assert s.has_unfinished_requests() and not s.should_schedule()
    assert s.resume_request("a", "hold")
    deliver(s, s.schedule())
    assert a.is_finished()
    assert s.should_schedule()
    step = s.schedule()
    assert step.finished_req_ids == {"a"}
    assert step.num_scheduled_tokens == {"b": b.num_prompt_tokens}


def test_default_scheduler_declines_request_pauses():
    s = create_scheduler(
        model=create_test_model_config().model, skip_tokenizer_init=True
    )
    (a,) = create_requests(1, req_ids=["a"])
    s.add_request(a)
    deliver(s, s.schedule())
    with pytest.raises(NotImplementedError):
        s.pause_request("a", "disabled")
    assert s.schedule().num_scheduled_tokens == {"a": 1}
