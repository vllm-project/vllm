# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest

from tests.v1.core.utils import create_requests, create_scheduler
from vllm.v1.engine import coordinator
from vllm.v1.engine.coordinator import DPLoadStats
from vllm.v1.request import RequestStatus


def test_dp_load_stats_refresh_queued_kv_pressure(monkeypatch: pytest.MonkeyPatch):
    now = 0.0
    monkeypatch.setattr(coordinator, "time", SimpleNamespace(monotonic=lambda: now))
    scheduler = create_scheduler(
        max_num_seqs=1, max_num_batched_tokens=32, max_model_len=128, num_blocks=9
    )
    long, queued = create_requests(2, 112, max_tokens=1)
    scheduler.add_request(long)
    scheduler.add_request(queued)
    stats = DPLoadStats()

    scheduler.schedule()  # 32 of 112 tokens, 2 of 8 KV blocks used.
    initial = stats.make_update(scheduler)
    assert initial is not None
    assert (initial.num_running_reqs, initial.num_waiting_reqs) == (1, 1)
    assert initial.kv_cache_usage == 0.25

    now = 0.125
    scheduler.schedule()  # 50% has no effect on the penalty.
    assert stats.make_update(scheduler) is None

    scheduler.schedule()  # Same counts, but now 75% KV usage.
    update = stats.make_update(scheduler, step_counter=3, current_wave=1)
    assert update is not None
    assert (update.num_running_reqs, update.num_waiting_reqs) == (1, 1)
    assert update.kv_cache_usage == 0.75
    assert (update.step_counter, update.current_wave) == (3, 1)

    scheduler.schedule()  # The last chunk brings usage to 87.5%.
    assert stats.make_update(scheduler) is None
    now = 0.25
    update = stats.make_update(scheduler)
    assert update is not None and update.kv_cache_usage == 0.875

    # Count changes publish immediately, including clearing a waiting queue.
    scheduler.finish_requests(queued.request_id, RequestStatus.FINISHED_ABORTED)
    update = stats.make_update(scheduler)
    assert update is not None and update.num_waiting_reqs == 0


def test_dp_load_stats_does_not_refresh_for_kv_growth_without_waiters(
    monkeypatch: pytest.MonkeyPatch,
):
    now = 0.0
    monkeypatch.setattr(coordinator, "time", SimpleNamespace(monotonic=lambda: now))
    scheduler = create_scheduler(
        max_num_batched_tokens=32, max_model_len=128, num_blocks=9
    )
    (request,) = create_requests(1, 112, max_tokens=1)
    scheduler.add_request(request)
    stats = DPLoadStats()

    scheduler.schedule()
    initial = stats.make_update(scheduler)
    assert initial is not None and initial.kv_cache_usage == 0.25

    now = 0.25
    scheduler.schedule()
    scheduler.schedule()
    assert scheduler.get_kv_cache_usage() == 0.75
    assert stats.make_update(scheduler) is None
