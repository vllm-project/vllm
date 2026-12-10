# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import queue
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.engine.core import DPEngineCoreProc, EngineCoreProc


def _make_stub_proc() -> EngineCoreProc:
    proc = object.__new__(EngineCoreProc)
    proc.publish_dp_lb_stats = True
    proc.last_counts = (0, 0)
    proc._lb_stats_lock = threading.Lock()
    proc._pending_add_count = 0
    proc._last_sched_counts = (0, 0, 0.0)
    proc.output_queue = queue.Queue()
    proc.scheduler = MagicMock()
    proc.scheduler.get_request_counts.return_value = (0, 0)
    proc.scheduler.get_kv_cache_usage.return_value = 0.0
    return proc


@pytest.mark.cpu_test
def test_post_schedule_stats_published_before_execute():
    proc = _make_stub_proc()
    published_before_exec: list[tuple[int, int, float]] = []

    proc.scheduler.has_requests.return_value = True
    proc.scheduler.schedule.return_value = SimpleNamespace(
        total_num_scheduled_tokens=2048
    )
    proc.scheduler.get_request_counts.return_value = (11, 3)
    proc.scheduler.get_kv_cache_usage.return_value = 0.984
    proc.scheduler.get_grammar_bitmask.return_value = None
    proc.scheduler.update_from_output.return_value = {}
    proc.num_executed_steps = 0
    proc._should_throttle_prefills = lambda: False
    proc._untimed_iteration_details = lambda _: None
    proc._process_aborts_queue = lambda: None
    proc._attach_iteration_details = lambda *_: None
    proc._attach_weight_version = lambda *_: None
    proc._wait_for_output = lambda fut: fut
    proc.log_error_detail = MagicMock()
    proc.log_error_detail.return_value.__enter__ = lambda *_: None
    proc.log_error_detail.return_value.__exit__ = lambda *_: False

    def fake_execute_model(sched_out, non_block=True):
        assert not proc.output_queue.empty(), (
            "Expected post-schedule stats before execute_model"
        )
        _, outputs = proc.output_queue.get_nowait()
        stats = outputs.scheduler_stats
        published_before_exec.append(
            (stats.num_running_reqs, stats.num_waiting_reqs, stats.kv_cache_usage)
        )
        return SimpleNamespace()

    proc.model_executor = SimpleNamespace(execute_model=fake_execute_model)

    _, executed = EngineCoreProc.step(proc)
    assert executed is True
    assert published_before_exec == [(11, 3, 0.984)]


@pytest.mark.cpu_test
def test_unchanged_counts_deduplicated():
    proc = _make_stub_proc()
    proc.scheduler.get_request_counts.return_value = (4, 0)
    proc.scheduler.get_kv_cache_usage.return_value = 0.25
    proc._maybe_publish_request_counts()

    _, out1 = proc.output_queue.get_nowait()
    assert out1.scheduler_stats.num_running_reqs == 4
    assert out1.scheduler_stats.kv_cache_usage == 0.25

    # Same request counts with KV drift -> deduplicated (no extra decode IPC).
    proc.scheduler.get_kv_cache_usage.return_value = 0.75
    proc._maybe_publish_request_counts()
    assert proc.output_queue.empty()

    # Count change -> publishes fresh KV usage alongside updated counts.
    proc.scheduler.get_request_counts.return_value = (4, 1)
    proc._maybe_publish_request_counts()
    _, out2 = proc.output_queue.get_nowait()
    assert out2.scheduler_stats.num_waiting_reqs == 1
    assert out2.scheduler_stats.kv_cache_usage == 0.75


@pytest.mark.cpu_test
def test_pending_add_accounting_accept_and_reject():
    proc = _make_stub_proc()
    proc.scheduler.get_request_counts.return_value = (11, 0)
    proc.scheduler.get_kv_cache_usage.return_value = 0.98
    proc._maybe_publish_request_counts()
    proc.output_queue.get_nowait()

    # Simulate two ADD requests arriving on the input socket thread while the
    # main thread is blocked inside execute_model().
    for expected_waiting in (1, 2):
        with proc._lb_stats_lock:
            proc._pending_add_count += 1
            r, w, kv = proc._last_sched_counts
            proc._publish_lb_stats_locked(r, w + proc._pending_add_count, kv)
        _, out = proc.output_queue.get_nowait()
        assert out.scheduler_stats.num_running_reqs == 11
        assert out.scheduler_stats.num_waiting_reqs == expected_waiting

    # Accept first ADD -> pending count decrements from 2 to 1.
    proc._reject_add_in_shutdown = lambda req: False
    proc._reject_add_while_paused = lambda req: False
    proc.add_request = MagicMock()
    proc._handle_client_request(EngineCoreRequestType.ADD, ("req1", 0))
    assert proc._pending_add_count == 1
    proc.add_request.assert_called_once_with("req1", 0)

    # Reject second ADD -> pending count still decrements from 1 to 0.
    proc._reject_add_while_paused = lambda req: True
    proc._handle_client_request(EngineCoreRequestType.ADD, ("req2", 0))
    assert proc._pending_add_count == 0


@pytest.mark.cpu_test
def test_dp_engine_core_proc_post_schedule_is_noop():
    proc = object.__new__(DPEngineCoreProc)
    proc._maybe_publish_request_counts = MagicMock()
    proc._publish_post_schedule_stats()
    proc._maybe_publish_request_counts.assert_not_called()
