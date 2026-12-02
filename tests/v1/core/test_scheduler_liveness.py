# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in scheduler liveness guards: the bounded KV connector lookup wait
(`connector_lookup_timeout_s`) and no-progress preemption
(`no_progress_preempt_s`). Both are off by default."""

import time
from types import SimpleNamespace

import pytest

import vllm.v1.core.sched.scheduler as scheduler_module
from vllm.config import SchedulerConfig
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched.interface import PauseState
from vllm.v1.request import RequestStatus

from .utils import create_requests, create_scheduler, mock_kv

pytestmark = pytest.mark.cpu_test


def test_liveness_guards_default_off():
    config = SchedulerConfig.default_factory()
    assert config.connector_lookup_timeout_s is None
    assert config.no_progress_preempt_s is None
    assert config.loaded_kv_admission_reserve == 0.0


# --- Bounded connector lookup wait -------------------------------------------


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(
        scheduler_module,
        "time",
        SimpleNamespace(monotonic=lambda: now[0], time=time.time),
    )
    return now


def _deferring_scheduler(timeout_s):
    scheduler = create_scheduler(
        use_kv_connector=mock_kv(
            matched_tokens=0, is_async=False, num_defers_before_matching=1000
        ),
    )
    scheduler.connector_lookup_timeout_s = timeout_s
    request = create_requests(num_requests=1, num_tokens=32)[0]
    scheduler.add_request(request)
    return scheduler, request


def _admitted(scheduler, request) -> bool:
    output = scheduler.schedule()
    return any(r.req_id == request.request_id for r in output.scheduled_new_reqs)


def test_pending_lookup_waits_forever_by_default(clock):
    scheduler, request = _deferring_scheduler(None)
    for _ in range(5):
        assert not _admitted(scheduler, request)
        clock[0] += 3600.0
    assert scheduler._connector_lookup_pending_since == {}


def test_pending_lookup_is_admitted_without_external_hit_after_timeout(clock):
    scheduler, request = _deferring_scheduler(10.0)
    assert not _admitted(scheduler, request)  # starts the wait clock
    assert request.request_id in scheduler._connector_lookup_pending_since
    clock[0] += 5.0
    assert not _admitted(scheduler, request)
    clock[0] += 5.0
    assert _admitted(scheduler, request)
    assert request.status == RequestStatus.RUNNING
    assert request.request_id in scheduler._connector_lookup_timed_out


def test_freed_request_drops_its_lookup_wait_state(clock):
    scheduler, request = _deferring_scheduler(10.0)
    assert not _admitted(scheduler, request)
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    assert scheduler._connector_lookup_pending_since == {}
    assert scheduler._connector_lookup_timed_out == set()


@pytest.mark.parametrize("reset_ok", [True, False])
def test_connector_reset_restarts_the_lookup_wait_clock(clock, reset_ok):
    """A connector reset can drop kept lookups, so a waiting request's bounded
    wait restarts from its next, fresh lookup."""
    scheduler, request = _deferring_scheduler(10.0)
    assert not _admitted(scheduler, request)
    scheduler._connector_lookup_timed_out.add(request.request_id)
    scheduler.connector.reset_cache = lambda: reset_ok
    assert scheduler.reset_connector_cache() is reset_ok
    assert scheduler._connector_lookup_pending_since == {}
    assert scheduler._connector_lookup_timed_out == set()
    clock[0] += 9.0
    assert not _admitted(scheduler, request)  # a fresh 10 s wait
    clock[0] += 9.0
    assert not _admitted(scheduler, request)
    clock[0] += 2.0
    assert _admitted(scheduler, request)


# --- No-progress preemption --------------------------------------------------


def _partial_prefills(monkeypatch, usage, preempt_s=2.0):
    scheduler = create_scheduler(
        model="facebook/opt-125m", max_num_batched_tokens=256, max_model_len=2048
    )
    scheduler.no_progress_preempt_s = preempt_s
    for request in create_requests(num_requests=2, num_tokens=1024, max_tokens=1):
        scheduler.add_request(request)
    output = scheduler.schedule()
    assert sum(output.num_scheduled_tokens.values()) > 0
    for request in scheduler.running:
        request.num_computed_tokens = 128
    monkeypatch.setattr(KVCacheManager, "usage", property(lambda self: usage))
    return scheduler


def test_no_progress_preempts_newest_partial_prefill(monkeypatch):
    scheduler = _partial_prefills(monkeypatch, 0.95)
    stuck = list(scheduler.running)
    num_running = len(scheduler.running)
    preempted: list = []
    scheduler._no_progress_preempt(100.0, preempted)  # starts the clock
    assert preempted == [] and len(scheduler.running) == num_running
    scheduler._no_progress_preempt(101.0, preempted)
    assert preempted == []
    scheduler._no_progress_preempt(102.1, preempted)
    assert len(preempted) == 1 and preempted[0] is stuck[-1]
    assert preempted[0].status == RequestStatus.PREEMPTED
    assert preempted[0].num_computed_tokens == 0
    assert len(scheduler.running) == num_running - 1
    assert scheduler.num_no_progress_preemptions == 1
    # At most one preemption per interval.
    scheduler._no_progress_preempt(103.0, preempted)
    assert len(preempted) == 1


def test_no_progress_needs_a_full_pool(monkeypatch):
    scheduler = _partial_prefills(monkeypatch, 0.5)
    preempted: list = []
    scheduler._no_progress_preempt(0.0, preempted)
    scheduler._no_progress_preempt(10.0, preempted)
    assert preempted == []
    assert scheduler._no_progress_since is None


def _schedule_nothing(scheduler, clock, steps=3):
    """Run steps that schedule zero tokens (the engine is paused), 2 s apart."""
    scheduler._pause_state = PauseState.PAUSED_ALL
    outputs = []
    for _ in range(steps):
        outputs.append(scheduler.schedule())
        clock[0] += 2.0
    return outputs


def test_no_progress_preemption_off_by_default(monkeypatch, clock):
    scheduler = _partial_prefills(monkeypatch, 0.95, preempt_s=None)

    def guard(*args):
        raise AssertionError("no-progress guard ran while disabled")

    monkeypatch.setattr(scheduler, "_no_progress_preempt", guard)
    for output in _schedule_nothing(scheduler, clock):
        assert not output.preempted_req_ids
    assert scheduler.num_no_progress_preemptions == 0


def test_no_progress_preemption_skips_a_paused_engine(monkeypatch, clock):
    scheduler = _partial_prefills(monkeypatch, 0.95)
    for output in _schedule_nothing(scheduler, clock):
        assert not output.preempted_req_ids
    assert scheduler.num_no_progress_preemptions == 0
