# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Wall-clock floor for the async report deferral liveness bound.

A fast async schedule-ahead loop can execute many update steps per second
while a slow TP rank is still finishing its GET. The step-count bound alone
expired the deferred report and failed the request closed while the attempt
was still in flight; both the step count and the wall-clock floor must pass
before the fail-closed fallback owns the request. The floor is conservative:
it is not an absolute real-time upper bound when no update steps occur.
"""

import time as _time
from types import SimpleNamespace

import pytest

from tests.v1.core.test_scheduler_repair_budget import (
    _structured_report,
    _terminal_attestation,
    admit_async_external_hit,
    make_scheduler,
)
from tests.v1.kv_connector.unit.utils import (
    create_model_runner_output,
    create_request,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


def _deliver(scheduler, out, reqs, reports=(), attestations=()):
    output = create_model_runner_output(reqs=list(reqs), use_eos=False)
    output.kv_connector_output = KVConnectorOutput(
        load_failure_reports=list(reports) or None,
        load_attestations=list(attestations) or None,
    )
    scheduler.update_from_output(out, output)
    return output


def _deferred_attempt():
    scheduler = make_scheduler(kv_load_failure_policy="repair")
    r1 = create_request(num_tokens=3328)
    scheduler.add_request(r1)
    admit_async_external_hit(scheduler, r1, 3072)
    out1 = scheduler.schedule()
    assert r1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    gen = scheduler._req_transfer_generation[r1.request_id]
    report = _structured_report(scheduler, r1)
    attestation = _terminal_attestation(
        r1.request_id, generation=gen, loaded=191, failed=1, certified=191
    )
    _deliver(scheduler, out1, [], reports=[report], attestations=[attestation])
    assert scheduler._req_pending_async_reports.get(r1.request_id) is not None
    return scheduler, r1


def _clock(monkeypatch):
    import vllm.v1.core.sched.scheduler as sched_mod

    clock = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(
        sched_mod,
        "time",
        SimpleNamespace(monotonic=lambda: clock.now, time=_time.time),
    )
    return clock


def test_fast_update_steps_keep_an_in_flight_attempt_until_the_floor(monkeypatch):
    scheduler, r1 = _deferred_attempt()
    clock = _clock(monkeypatch)
    if hasattr(scheduler, "_req_async_report_deferred_since"):
        scheduler._req_async_report_deferred_since[r1.request_id] = clock.now

    # >BOUND advanced steps in <1 s (the TP8 128K/high w00 HR shape): the
    # attempt is still in flight, so the deferred report must not expire.
    clock.now += 0.5
    for _ in range(scheduler.ASYNC_REPORT_MAX_DEFERRAL_STEPS + 100):
        _deliver(scheduler, scheduler.schedule(), [])
    assert scheduler._req_pending_async_reports.get(r1.request_id) is not None
    assert r1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert r1.request_id not in scheduler._untrusted_external_reqs


def test_deferred_attempt_fails_closed_at_the_wall_clock_deadline(monkeypatch):
    scheduler, r1 = _deferred_attempt()
    clock = _clock(monkeypatch)
    if hasattr(scheduler, "_req_async_report_deferred_since"):
        scheduler._req_async_report_deferred_since[r1.request_id] = clock.now

    floor = getattr(scheduler, "ASYNC_REPORT_MAX_DEFERRAL_SECONDS", 0.0)
    clock.now += floor - 0.1
    for _ in range(scheduler.ASYNC_REPORT_MAX_DEFERRAL_STEPS + 1):
        _deliver(scheduler, scheduler.schedule(), [])
    assert scheduler._req_pending_async_reports.get(r1.request_id) is not None
    assert r1.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    clock.now += 0.1  # exactly at the deadline
    _deliver(scheduler, scheduler.schedule(), [])
    assert scheduler._req_pending_async_reports.get(r1.request_id) is None
    if hasattr(scheduler, "_req_async_report_deferred_since"):
        assert scheduler._req_async_report_deferred_since.get(r1.request_id) is None
    assert r1.status == RequestStatus.WAITING
    assert r1.request_id in scheduler._untrusted_external_reqs


def test_wall_clock_alone_does_not_expire_the_deferred_attempt(monkeypatch):
    scheduler, r1 = _deferred_attempt()
    clock = _clock(monkeypatch)
    if hasattr(scheduler, "_req_async_report_deferred_since"):
        scheduler._req_async_report_deferred_since[r1.request_id] = clock.now

    bound = scheduler.ASYNC_REPORT_MAX_DEFERRAL_STEPS
    floor = getattr(scheduler, "ASYNC_REPORT_MAX_DEFERRAL_SECONDS", 0.0)
    clock.now += floor + 50.0
    for _ in range(bound):
        _deliver(scheduler, scheduler.schedule(), [])
    assert scheduler._req_pending_async_reports.get(r1.request_id) is not None
    _deliver(scheduler, scheduler.schedule(), [])
    assert scheduler._req_pending_async_reports.get(r1.request_id) is None
