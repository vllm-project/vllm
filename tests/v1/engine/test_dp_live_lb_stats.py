# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import queue
import threading
from collections import deque
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from vllm.v1.engine import EngineCoreRequestType
from vllm.v1.engine.core import DPEngineCoreProc, EngineCoreProc
from vllm.v1.metrics.stats import SchedulerStats


def _make_stub_proc(
    proc: EngineCoreProc | None = None,
) -> tuple[EngineCoreProc, MagicMock]:
    if proc is None:
        proc = object.__new__(EngineCoreProc)
    proc.publish_dp_lb_stats = True
    proc._uses_live_dp_lb_stats = not isinstance(proc, DPEngineCoreProc)
    proc.last_counts = (0, 0)
    proc._lb_stats_lock = threading.Lock()
    proc._pending_add_count = 0
    proc._last_sched_counts = (0, 0, 0.0)
    proc.output_queue = queue.Queue()
    proc.input_queue = queue.Queue()
    proc._deferred_inputs = deque()
    scheduler = MagicMock()
    scheduler.get_request_counts.return_value = (0, 0)
    scheduler.get_kv_cache_usage.return_value = 0.0
    proc.scheduler = scheduler
    return proc, scheduler


def _get_published_stats(proc: EngineCoreProc) -> SchedulerStats:
    output = proc.output_queue.get_nowait()
    assert isinstance(output, tuple)
    client_index, outputs = output
    assert client_index == -1
    assert outputs.scheduler_stats is not None
    return outputs.scheduler_stats


@pytest.mark.cpu_test
def test_post_schedule_stats_published_before_execute():
    proc, scheduler = _make_stub_proc()
    published_before_exec: list[tuple[int, int, float]] = []

    scheduler.has_requests.return_value = True
    scheduler.schedule.return_value = SimpleNamespace(total_num_scheduled_tokens=2048)
    scheduler.get_request_counts.return_value = (11, 3)
    scheduler.get_kv_cache_usage.return_value = 0.984
    scheduler.get_grammar_bitmask.return_value = None
    scheduler.update_from_output.return_value = {}
    proc.num_executed_steps = 0
    proc._should_throttle_prefills = lambda: False
    proc._untimed_iteration_details = MagicMock(return_value=None)
    proc._process_aborts_queue = MagicMock()
    proc._attach_iteration_details = MagicMock()
    proc._attach_weight_version = MagicMock()
    proc._wait_for_output = MagicMock(side_effect=lambda fut: fut)
    proc.log_error_detail = MagicMock(return_value=nullcontext())

    def fake_execute_model(sched_out, non_block=True):
        assert not proc.output_queue.empty(), (
            "Expected post-schedule stats before execute_model"
        )
        stats = _get_published_stats(proc)
        published_before_exec.append(
            (stats.num_running_reqs, stats.num_waiting_reqs, stats.kv_cache_usage)
        )
        return SimpleNamespace()

    model_executor = MagicMock()
    model_executor.execute_model.side_effect = fake_execute_model
    proc.model_executor = model_executor

    _, executed = EngineCoreProc.step(proc)
    assert executed is True
    assert published_before_exec == [(11, 3, 0.984)]


@pytest.mark.cpu_test
def test_unchanged_counts_deduplicated():
    proc, scheduler = _make_stub_proc()
    scheduler.get_request_counts.return_value = (4, 0)
    scheduler.get_kv_cache_usage.return_value = 0.25
    proc._maybe_publish_request_counts()

    stats = _get_published_stats(proc)
    assert (stats.num_running_reqs, stats.kv_cache_usage) == (4, 0.25)

    # Same request counts with KV drift -> deduplicated (no extra decode IPC).
    scheduler.get_kv_cache_usage.return_value = 0.75
    proc._maybe_publish_request_counts()
    assert proc.output_queue.empty()

    scheduler.get_request_counts.return_value = (4, 1)
    proc._maybe_publish_request_counts()
    stats = _get_published_stats(proc)
    assert (stats.num_waiting_reqs, stats.kv_cache_usage) == (1, 0.75)


@pytest.mark.cpu_test
def test_rejected_add_clears_published_waiting_count():
    proc, _ = _make_stub_proc()
    proc._reject_add_in_shutdown = MagicMock(return_value=False)
    proc._reject_add_while_paused = MagicMock(return_value=True)

    proc._enqueue_add_with_lb_stats(("rejected", 0))
    assert _get_published_stats(proc).num_waiting_reqs == 1
    proc._handle_client_request(*proc.input_queue.get_nowait())

    assert _get_published_stats(proc).num_waiting_reqs == 0


@pytest.mark.cpu_test
def test_add_dispatch_keeps_waiting_count_visible_to_next_socket_add():
    proc, scheduler = _make_stub_proc()
    proc._reject_add_in_shutdown = MagicMock(return_value=False)
    proc._reject_add_while_paused = MagicMock(return_value=False)

    def add_request(*_):
        scheduler.get_request_counts.return_value = (0, 1)

    proc.add_request = MagicMock(side_effect=add_request)

    proc._enqueue_add_with_lb_stats(("first", 0))
    assert _get_published_stats(proc).num_waiting_reqs == 1
    proc._handle_client_request(*proc.input_queue.get_nowait())
    assert proc.output_queue.empty()

    proc._enqueue_add_with_lb_stats(("second", 0))
    assert _get_published_stats(proc).num_waiting_reqs == 2


@pytest.mark.cpu_test
def test_dp_engine_core_proc_publishes_at_step_boundary():
    dp_proc = object.__new__(DPEngineCoreProc)
    proc, scheduler = _make_stub_proc(dp_proc)
    dp_proc.step_counter = 9
    dp_proc.current_wave = 3
    proc._reject_add_in_shutdown = MagicMock(return_value=False)
    proc._reject_add_while_paused = MagicMock(return_value=False)

    def add_request(*_):
        scheduler.get_request_counts.return_value = (0, 1)

    proc.add_request = MagicMock(side_effect=add_request)
    proc.input_queue.put_nowait((EngineCoreRequestType.ADD, ("first", 0)))
    future = MagicMock()
    future.poll.side_effect = [False, True]

    proc._publish_post_schedule_stats()
    proc._handle_inputs_while_waiting(future)
    assert proc.output_queue.empty()

    proc._maybe_publish_request_counts()
    stats = _get_published_stats(proc)
    assert (stats.num_waiting_reqs, stats.step_counter, stats.current_wave) == (1, 9, 3)
