# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import queue

import pytest

from tests.v1.core.utils import create_requests, create_scheduler, mock_kv
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.core import DPEngineCoreProc
from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput
from vllm.v1.request import RequestStatus


class _WatchDog:
    def feed(self) -> None:
        pass


class _RecordingExecutor:
    """Minimal executor surface used by the DP busy loop."""

    is_sleeping = False

    def __init__(self) -> None:
        self.dummy_batches = 0

    def execute_dummy_batch(self):
        self.dummy_batches += 1
        return None


def _run_dp_loop_once(
    monkeypatch, scheduler: Scheduler, step_fn
) -> _RecordingExecutor:
    core = object.__new__(DPEngineCoreProc)
    core.scheduler = scheduler
    core.step_fn = step_fn
    core.batch_queue = None
    core.deferred_step = None
    core.output_queue = queue.Queue()
    core.model_executor = _RecordingExecutor()
    core.has_coordinator = True
    core.dp_rank = 0
    core.current_wave = 0
    core.engines_running = True
    core.enable_fault_tolerance = False
    core.pending_pause = False
    core.ignore_start_dp_wave = False
    core.eep_scaling_state = None
    core.check_for_draft_tokens = False
    core.async_scheduling = False

    shutdown_checks = iter([True, False])
    core._handle_shutdown = lambda: next(shutdown_checks)
    core._process_input_queue = lambda: None
    core._maybe_publish_request_counts = lambda: None
    core._has_global_unfinished_reqs = lambda local_unfinished: False
    core._untimed_iteration_details = lambda scheduler_output: None

    monkeypatch.setattr("vllm.v1.engine.core.get_watch_dog", _WatchDog)
    with pytest.raises(SystemExit):
        DPEngineCoreProc.run_busy_loop(core)
    return core.model_executor


def test_ready_remote_kv_request_is_scheduled_before_dummy_batch(monkeypatch):
    """A KV load that lands during a step makes its request schedulable.

    The DP loop must schedule that request instead of spending the iteration
    on a dummy forward that waits one full step of the slowest DP rank.
    """
    scheduler = create_scheduler(use_kv_connector=mock_kv(64, is_async=True))
    [request] = create_requests(num_requests=1, num_tokens=80)
    scheduler.add_request(request)

    scheduled_token_counts: list[int] = []

    def step_fn():
        scheduler_output = scheduler.schedule()
        scheduled_token_counts.append(scheduler_output.total_num_scheduled_tokens)
        if scheduler_output.total_num_scheduled_tokens == 0:
            scheduler.update_from_output(
                scheduler_output,
                ModelRunnerOutput(
                    req_ids=[],
                    kv_connector_output=KVConnectorOutput(
                        finished_recving={request.request_id}
                    ),
                ),
            )
            return None, False
        return None, True

    executor = _run_dp_loop_once(monkeypatch, scheduler, step_fn)

    assert request.status == RequestStatus.RUNNING
    assert scheduled_token_counts == [0, 16]
    assert executor.dummy_batches == 0


def test_waiting_remote_kv_request_still_runs_dummy_batch(monkeypatch):
    """While the KV load is pending, the rank keeps joining EP collectives."""
    scheduler = create_scheduler(use_kv_connector=mock_kv(64, is_async=True))
    [request] = create_requests(num_requests=1, num_tokens=80)
    scheduler.add_request(request)

    def step_fn():
        scheduler_output = scheduler.schedule()
        assert scheduler_output.total_num_scheduled_tokens == 0
        return None, False

    executor = _run_dp_loop_once(monkeypatch, scheduler, step_fn)

    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert executor.dummy_batches == 1
