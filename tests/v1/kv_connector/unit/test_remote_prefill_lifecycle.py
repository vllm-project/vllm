# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy
from dataclasses import replace
from typing import Any
from unittest.mock import patch

import pytest

from tests.v1.core.utils import uniform_spec
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID
from vllm.v1.core.sched.request_queue import FCFSRequestQueue, TalliedRequestQueue
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import KVCacheGroup
from vllm.v1.metrics.stats import KV_FETCH_STAGES
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    KVConnectorOutput,
    ModelRunnerOutput,
)
from vllm.v1.request import FinishReason, RequestStatus

from .utils import (
    assert_scheduler_empty,
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
    make_kv_cache_config,
    set_mtp_config,
)

pytestmark = pytest.mark.cpu_test


def _replace_group_specs(group: KVCacheGroup, **changes) -> KVCacheGroup:
    """Copy of `group` with `changes` applied to every layer's spec."""
    specs = {
        name: replace(spec, **changes) for name, spec in group.kv_cache_specs.items()
    }
    return replace(
        group,
        kv_cache_specs=specs,
        block_size=changes.get("block_size", group.block_size),
    )


def _num_waiting_requests(scheduler) -> int:
    return len(scheduler.waiting) + len(scheduler.kv_holding_waiting)


def _kv_fetch_stages(scheduler) -> tuple[int, ...]:
    """(waiting_to_start, in_progress, completed_waiting) request counts."""
    return tuple(scheduler._kv_fetch_counts[s] for s in KV_FETCH_STAGES)


@pytest.mark.parametrize(
    "max_num_seqs, max_inflight, expected_loading",
    [
        (16, None, (2, 4, 5)),
        (16, 8, (2, 4, 5)),
        (1, 8, (2, 4, 5)),
        (1, None, (0, 0, 0)),
    ],
)
def test_max_async_kv_loads_per_step(max_num_seqs, max_inflight, expected_loading):
    """Per-step limits pace loads; full batches require an in-flight cap."""
    vllm_config = create_vllm_config(max_num_seqs=max_num_seqs)
    vllm_config.scheduler_config.max_async_kv_loads_per_step = 2
    vllm_config.scheduler_config.max_num_inflight_kv_loads = max_inflight
    scheduler = create_scheduler(vllm_config)
    block_size = vllm_config.cache_config.block_size
    local = create_request(block_size=block_size, num_tokens=block_size)
    scheduler.add_request(local)
    scheduler_output = scheduler.schedule()
    for _ in range(5):
        scheduler.add_request(
            create_request(
                block_size=block_size, num_tokens=block_size * 3, do_remote_prefill=True
            )
        )
    for num_loading in expected_loading:
        scheduler.update_from_output(
            scheduler_output, create_model_runner_output([local])
        )
        scheduler_output = scheduler.schedule()
        assert _kv_fetch_stages(scheduler)[1] == num_loading


def _remote_scheduler(max_num_seqs: int, max_num_inflight_kv_loads: int):
    vllm_config = create_vllm_config(max_num_seqs=max_num_seqs)
    vllm_config.scheduler_config.max_num_inflight_kv_loads = max_num_inflight_kv_loads
    return create_scheduler(vllm_config), vllm_config.cache_config.block_size


def test_inflight_kv_loads_start_while_batch_full():
    """With --max-num-inflight-kv-loads, loads start while the running batch is
    full, up to the cap, and a finished load counts until its request runs."""
    scheduler, block_size = _remote_scheduler(
        max_num_seqs=1, max_num_inflight_kv_loads=2
    )
    local = create_request(block_size=block_size, num_tokens=block_size)
    scheduler.add_request(local)
    scheduler_output = scheduler.schedule()
    assert scheduler.running == [local]

    remote = [
        create_request(
            block_size=block_size, num_tokens=block_size * 3, do_remote_prefill=True
        )
        for _ in range(4)
    ]
    for request in remote:
        scheduler.add_request(request)

    scheduler.update_from_output(scheduler_output, create_model_runner_output([local]))
    scheduler_output = scheduler.schedule()
    assert scheduler.running == [local]
    assert [r.status for r in remote] == [RequestStatus.WAITING_FOR_REMOTE_KVS] * 2 + [
        RequestStatus.WAITING
    ] * 2
    assert list(scheduler.async_kv_waiting) == remote[2:]

    # A finished load holds its blocks until its request runs.
    scheduler.update_from_output(
        scheduler_output,
        create_model_runner_output([local], finished_recving={remote[0].request_id}),
    )
    scheduler_output = scheduler.schedule()
    assert _kv_fetch_stages(scheduler)[1:] == (1, 1)
    assert remote[2].status == RequestStatus.WAITING

    # The freed slot goes to the finished load, which lets the next one start.
    scheduler.update_from_output(scheduler_output, create_model_runner_output([local]))
    scheduler.finish_requests(local.request_id, RequestStatus.FINISHED_ABORTED)
    scheduler.schedule()
    assert scheduler.running == [remote[0]]
    assert remote[2].status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert list(scheduler.async_kv_waiting) == remote[3:]


def test_early_kv_load_does_not_overtake_finished_load():
    """A load started while the batch is full queues behind older loads, so
    a finished load gets the next free slot."""
    scheduler, block_size = _remote_scheduler(
        max_num_seqs=1, max_num_inflight_kv_loads=2
    )
    local = create_request(block_size=block_size, num_tokens=block_size)
    scheduler.add_request(local)
    scheduler_output = scheduler.schedule()
    older, newer = (
        create_request(
            block_size=block_size, num_tokens=block_size * 3, do_remote_prefill=True
        )
        for _ in range(2)
    )
    scheduler.add_request(older)
    scheduler.update_from_output(scheduler_output, create_model_runner_output([local]))
    scheduler_output = scheduler.schedule()
    assert older.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    scheduler.add_request(newer)
    for finished in (older, newer):
        scheduler.update_from_output(
            scheduler_output,
            create_model_runner_output([local], finished_recving={finished.request_id}),
        )
        scheduler_output = scheduler.schedule()
    assert _kv_fetch_stages(scheduler)[1:] == (0, 2)

    scheduler.update_from_output(scheduler_output, create_model_runner_output([local]))
    scheduler.finish_requests(local.request_id, RequestStatus.FINISHED_ABORTED)
    scheduler.schedule()
    assert scheduler.running == [older]


def test_aborted_kv_load_counts_until_transfer_done():
    """An aborted load keeps its place under the cap while its transfer still
    writes its blocks, so cancelling loading requests can't exceed the cap."""
    scheduler, block_size = _remote_scheduler(
        max_num_seqs=1, max_num_inflight_kv_loads=1
    )
    local = create_request(block_size=block_size, num_tokens=block_size)
    scheduler.add_request(local)
    scheduler_output = scheduler.schedule()
    aborted, waiting = (
        create_request(
            block_size=block_size, num_tokens=block_size * 3, do_remote_prefill=True
        )
        for _ in range(2)
    )
    scheduler.add_request(aborted)
    scheduler.update_from_output(scheduler_output, create_model_runner_output([local]))
    scheduler_output = scheduler.schedule()
    assert aborted.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    scheduler.finish_requests(aborted.request_id, RequestStatus.FINISHED_ABORTED)
    scheduler.add_request(waiting)
    scheduler.update_from_output(scheduler_output, create_model_runner_output([local]))
    scheduler_output = scheduler.schedule()
    assert waiting.status == RequestStatus.WAITING

    scheduler.update_from_output(
        scheduler_output,
        create_model_runner_output([local], finished_recving={aborted.request_id}),
    )
    scheduler.schedule()
    assert aborted.request_id not in scheduler.requests
    assert waiting.status == RequestStatus.WAITING_FOR_REMOTE_KVS


@pytest.mark.parametrize("max_inflight, max_per_step", [(1, None), (None, 1), (8, 1)])
def test_async_kv_load_limits_do_not_block_local_requests(max_inflight, max_per_step):
    """Throttled async loads don't hold back local requests."""
    vllm_config = create_vllm_config(max_num_seqs=2)
    vllm_config.scheduler_config.max_num_inflight_kv_loads = max_inflight
    vllm_config.scheduler_config.max_async_kv_loads_per_step = max_per_step
    scheduler = create_scheduler(vllm_config)
    block_size = vllm_config.cache_config.block_size
    remote = [
        create_request(
            block_size=block_size, num_tokens=block_size * 3, do_remote_prefill=True
        )
        for _ in range(2)
    ]
    local = create_request(block_size=block_size, num_tokens=block_size)
    for request in (*remote, local):
        scheduler.add_request(request)

    scheduler.schedule()
    assert remote[0].status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert remote[1].status == RequestStatus.WAITING
    assert scheduler.running == [local]


def test_inflight_kv_loads_follow_connector_may_load_async(monkeypatch):
    """Only requests the connector's may_load_async flags start early loads."""
    scheduler, block_size = _remote_scheduler(
        max_num_seqs=1, max_num_inflight_kv_loads=2
    )
    early, late = (
        create_request(
            block_size=block_size, num_tokens=block_size * 3, do_remote_prefill=True
        )
        for _ in range(2)
    )
    monkeypatch.setattr(
        scheduler.connector, "may_load_async", lambda request: request is early
    )
    local = create_request(block_size=block_size, num_tokens=block_size)
    scheduler.add_request(local)
    scheduler_output = scheduler.schedule()
    for request in (early, late):
        scheduler.add_request(request)
    assert list(scheduler.async_kv_waiting) == [early]
    assert list(scheduler.waiting) == [late]

    scheduler.update_from_output(scheduler_output, create_model_runner_output([local]))
    scheduler.schedule()
    assert scheduler.running == [local]
    assert early.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert late.status == RequestStatus.WAITING


def test_preempted_async_load_request_requeues_to_async_kv_waiting(monkeypatch):
    """A preempted request whose connector still reports may_load_async=True
    returns to async_kv_waiting so throttling it does not starve local waiting
    requests and it can start loading early once an in-flight slot frees up."""
    cfg = create_vllm_config(max_num_seqs=2, max_num_batched_tokens=64, block_size=16)
    cfg.cache_config.enable_prefix_caching = False
    cfg.scheduler_config.max_num_inflight_kv_loads = 1
    sched = create_scheduler(cfg, num_blocks=10)

    remote_preempted = create_request(
        1, num_tokens=32, do_remote_prefill=True, num_remote_blocks=2
    )
    local_running = create_request(2, num_tokens=32)
    remote_inflight = create_request(
        3, num_tokens=32, do_remote_prefill=True, num_remote_blocks=2
    )
    local_waiting = create_request(4, num_tokens=16)

    # Simulate a connector that can still asynchronously load KV for a
    # preempted request (e.g. an external KV cache / offloading connector).
    monkeypatch.setattr(
        sched.connector,
        "may_load_async",
        lambda req: req in (remote_preempted, remote_inflight),
    )

    # Step 1: remote_preempted loads KV and finishes; local_running runs.
    sched.add_request(remote_preempted)
    sched.add_request(local_running)
    out = sched.schedule()
    sched.update_from_output(
        out,
        create_model_runner_output(
            [local_running], finished_recving={remote_preempted.request_id}
        ),
    )

    # Step 2: remote_preempted runs; remote_inflight holds the sole in-flight
    # async KV load slot; local_waiting waits.
    sched.add_request(remote_inflight)
    sched.add_request(local_waiting)
    out = sched.schedule()
    assert sched.running == [local_running, remote_preempted]
    assert remote_inflight.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert local_waiting.status == RequestStatus.WAITING

    # Step 3: deliver Step 2 output, then preempt remote_preempted (keeping
    # do_remote_prefill=True so the next lookup still requests an async load).
    sched.update_from_output(
        out, create_model_runner_output([local_running, remote_preempted])
    )
    remote_preempted.kv_transfer_params["do_remote_prefill"] = True
    sched.running.remove(remote_preempted)
    sched._preempt_request(remote_preempted, timestamp=0.0)
    assert remote_preempted.status == RequestStatus.PREEMPTED
    assert list(sched.async_kv_waiting) == [remote_preempted]
    assert list(sched.waiting) == [local_waiting]

    # Step 4: in-flight cap is held by remote_inflight, so remote_preempted
    # stays throttled in async_kv_waiting while local_waiting is admitted.
    out = sched.schedule()
    assert sched.running == [local_running, local_waiting]
    assert local_waiting.status == RequestStatus.RUNNING
    assert remote_preempted.status == RequestStatus.PREEMPTED
    assert list(sched.async_kv_waiting) == [remote_preempted]

    # Step 5: freeing the in-flight slot lets remote_preempted start its async
    # KV load even while the running batch is full (loads_only).
    sched.update_from_output(
        out,
        create_model_runner_output(
            list(sched.running), finished_recving={remote_inflight.request_id}
        ),
    )
    sched.finish_requests(remote_inflight.request_id, RequestStatus.FINISHED_ABORTED)
    out = sched.schedule()
    assert remote_preempted.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert list(sched.async_kv_waiting) == []

    # Clean up and verify no leaked queue, deferred, or KV block state.
    sched.update_from_output(
        out,
        create_model_runner_output(
            list(sched.running), finished_recving={remote_preempted.request_id}
        ),
    )
    sched.finish_requests(
        [
            local_running.request_id,
            local_waiting.request_id,
            remote_preempted.request_id,
        ],
        RequestStatus.FINISHED_ABORTED,
    )
    sched.schedule()
    assert_scheduler_empty(sched)


@pytest.mark.parametrize("max_inflight, max_per_step", [(1, None), (None, 1)])
def test_throttled_async_load_in_waiting_queue_does_not_starve_local(
    monkeypatch, max_inflight, max_per_step
):
    """Even when a connector's may_load_async returns False so an async-loading
    request sits in `waiting`, hitting an async-load limit defers only that
    request and still admits eligible local requests behind it."""
    vllm_config = create_vllm_config(max_num_seqs=2)
    vllm_config.scheduler_config.max_num_inflight_kv_loads = max_inflight
    vllm_config.scheduler_config.max_async_kv_loads_per_step = max_per_step
    scheduler = create_scheduler(vllm_config)
    block_size = vllm_config.cache_config.block_size

    monkeypatch.setattr(scheduler.connector, "may_load_async", lambda _req: False)

    remote_first = create_request(
        1, block_size=block_size, num_tokens=block_size * 3, do_remote_prefill=True
    )
    remote_throttled = create_request(
        2, block_size=block_size, num_tokens=block_size * 3, do_remote_prefill=True
    )
    local = create_request(3, block_size=block_size, num_tokens=block_size)

    for request in (remote_first, remote_throttled, local):
        scheduler.add_request(request)
    assert list(scheduler.async_kv_waiting) == []
    assert list(scheduler.waiting) == [remote_first, remote_throttled, local]

    out = scheduler.schedule()
    assert remote_first.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert remote_throttled.status == RequestStatus.WAITING
    assert list(scheduler.waiting) == []
    assert list(scheduler.async_kv_waiting) == [remote_throttled]
    assert remote_throttled not in scheduler.deferred_waiting
    assert scheduler.running == [local]

    # Once remote_first finishes and frees the cap, remote_throttled starts
    # loading and runs cleanly without leaving stale deferred state.
    scheduler.update_from_output(
        out,
        create_model_runner_output([local], finished_recving={remote_first.request_id}),
    )
    scheduler.finish_requests(remote_first.request_id, RequestStatus.FINISHED_ABORTED)
    out = scheduler.schedule()
    assert remote_throttled.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    scheduler.update_from_output(
        out,
        create_model_runner_output(
            [local], finished_recving={remote_throttled.request_id}
        ),
    )
    out = scheduler.schedule()
    assert scheduler.running == [local, remote_throttled]

    scheduler.update_from_output(
        out, create_model_runner_output([local, remote_throttled])
    )
    scheduler.finish_requests(
        [local.request_id, remote_throttled.request_id],
        RequestStatus.FINISHED_ABORTED,
    )
    scheduler.schedule()
    assert_scheduler_empty(scheduler)


def test_throttled_waiting_backlog_avoids_repeat_lookups(monkeypatch):
    """When the in-flight cap is full and `waiting` holds many remote requests
    whose connector returned may_load_async=False, the first step classifies
    them into `async_kv_waiting` so subsequent steps stop at its head (O(1)
    lookup) instead of re-probing the entire backlog every step."""
    vllm_config = create_vllm_config(max_num_seqs=4)
    vllm_config.scheduler_config.max_num_inflight_kv_loads = 1
    scheduler = create_scheduler(vllm_config)
    block_size = vllm_config.cache_config.block_size

    monkeypatch.setattr(scheduler.connector, "may_load_async", lambda _req: False)

    holder = create_request(
        1, block_size=block_size, num_tokens=block_size * 3, do_remote_prefill=True
    )
    backlog = [
        create_request(
            i,
            block_size=block_size,
            num_tokens=block_size * 3,
            do_remote_prefill=True,
        )
        for i in range(2, 12)
    ]
    local_1 = create_request(20, block_size=block_size, num_tokens=block_size)

    for request in (holder, *backlog, local_1):
        scheduler.add_request(request)
    assert list(scheduler.async_kv_waiting) == []

    looked_up: list[str] = []
    orig_lookup = scheduler.connector.get_num_new_matched_tokens

    def counting_lookup(req, num_local):
        looked_up.append(req.request_id)
        return orig_lookup(req, num_local)

    monkeypatch.setattr(
        scheduler.connector, "get_num_new_matched_tokens", counting_lookup
    )

    # Step 1: holder fills cap; backlog requests move to async_kv_waiting once
    # in FCFS order, and local_1 behind them is admitted.
    out = scheduler.schedule()
    assert holder.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert scheduler.running == [local_1]
    assert list(scheduler.waiting) == []
    assert list(scheduler.async_kv_waiting) == backlog
    assert len(looked_up) == 1 + len(backlog) + 1

    # Step 2 (cap still full, empty waiting): only the head of async_kv_waiting
    # is probed, matching O(1) steady-state lookup cost.
    looked_up.clear()
    scheduler.update_from_output(out, create_model_runner_output([local_1]))
    out = scheduler.schedule()
    assert looked_up == [backlog[0].request_id]
    assert list(scheduler.async_kv_waiting) == backlog

    # Step 3 (cap still full, new local request arrives): probes only
    # async_kv_waiting's head plus the new local request, and admits local_2.
    local_2 = create_request(21, block_size=block_size, num_tokens=block_size)
    scheduler.add_request(local_2)
    looked_up.clear()
    scheduler.update_from_output(out, create_model_runner_output([local_1]))
    out = scheduler.schedule()
    assert looked_up == [backlog[0].request_id, local_2.request_id]
    assert scheduler.running == [local_1, local_2]
    assert list(scheduler.async_kv_waiting) == backlog

    # Cleanup.
    scheduler.update_from_output(
        out,
        create_model_runner_output(
            [local_1, local_2], finished_recving={holder.request_id}
        ),
    )
    scheduler.finish_requests(
        [
            holder.request_id,
            local_1.request_id,
            local_2.request_id,
            *(req.request_id for req in backlog),
        ],
        RequestStatus.FINISHED_ABORTED,
    )
    scheduler.schedule()
    assert_scheduler_empty(scheduler)


def test_failed_async_kv_load_recompute_avoids_priority_deadlock(monkeypatch):
    """A request whose async KV load failed with 0 valid blocks under
    kv_load_failure_policy='recompute' has skip_reading_external_kv=True and
    must route to `waiting` rather than `async_kv_waiting` even when the
    connector's may_load_async stays True.

    Under PRIORITY + max_num_inflight_kv_loads=1, routing it to
    `async_kv_waiting` behind a higher-priority async request would deadlock:
    the failed request still holds the completed-waiting slot while sitting
    behind the higher-priority request that cannot start until that slot frees.
    """
    cfg = create_vllm_config(max_num_seqs=2, max_num_batched_tokens=64, block_size=16)
    cfg.cache_config.enable_prefix_caching = False
    cfg.scheduler_config.policy = "priority"
    cfg.scheduler_config.max_num_inflight_kv_loads = 1
    cfg.kv_transfer_config.kv_load_failure_policy = "recompute"
    sched = create_scheduler(cfg, num_blocks=10)

    failed_req = create_request(
        1, num_tokens=32, do_remote_prefill=True, num_remote_blocks=2
    )
    failed_req.priority = 10
    higher_prio_async = create_request(
        2, num_tokens=32, do_remote_prefill=True, num_remote_blocks=2
    )
    higher_prio_async.priority = 0

    # Simulate an offloading/external-cache connector whose may_load_async
    # stays True for requests regardless of past load failures.
    monkeypatch.setattr(sched.connector, "may_load_async", lambda _req: True)

    # Step 1: failed_req starts loading and holds the sole in-flight slot;
    # higher_prio_async arrives and waits in async_kv_waiting.
    sched.add_request(failed_req)
    out = sched.schedule()
    assert failed_req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    sched.add_request(higher_prio_async)
    assert list(sched.async_kv_waiting) == [higher_prio_async]

    # Step 2: failed_req finishes receiving with all blocks invalid (0 valid
    # prefix blocks -> recompute with skip_reading_external_kv=True).
    failed_blocks = set(sched.kv_cache_manager.get_block_ids(failed_req.request_id)[0])
    sched.update_from_output(
        out,
        create_model_runner_output(
            [],
            finished_recving={failed_req.request_id},
            invalid_block_ids=failed_blocks,
        ),
    )
    assert failed_req.skip_reading_external_kv

    # Step 3: failed_req must route to `waiting` and be scheduled for local
    # recompute instead of deadlocking behind higher_prio_async in
    # `async_kv_waiting`.
    out = sched.schedule()
    assert sched.running == [failed_req]
    assert failed_req.status == RequestStatus.RUNNING

    # Step 4: scheduling failed_req released the completed-waiting slot, so
    # higher_prio_async now starts loading from `async_kv_waiting`.
    sched.update_from_output(out, create_model_runner_output([failed_req]))
    out = sched.schedule()
    assert higher_prio_async.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert list(sched.async_kv_waiting) == []

    # Cleanup.
    sched.update_from_output(
        out,
        create_model_runner_output(
            [failed_req], finished_recving={higher_prio_async.request_id}
        ),
    )
    sched.finish_requests(
        [failed_req.request_id, higher_prio_async.request_id],
        RequestStatus.FINISHED_ABORTED,
    )
    sched.schedule()
    assert_scheduler_empty(sched)


def test_failed_kv_load_recompute_does_not_hol_block_async_kv_waiting(monkeypatch):
    """Under FCFS + loads_only (running batch full), a preempted request with
    skip_reading_external_kv=True (e.g. after a failed KV load) must return to
    `waiting` rather than the head of `async_kv_waiting`, so healthy async loads
    behind it are not head-of-line blocked."""
    cfg = create_vllm_config(max_num_seqs=2, max_num_batched_tokens=64, block_size=16)
    cfg.cache_config.enable_prefix_caching = False
    cfg.scheduler_config.max_num_inflight_kv_loads = 1
    cfg.kv_transfer_config.kv_load_failure_policy = "recompute"
    sched = create_scheduler(cfg, num_blocks=10)

    local_running = create_request(1, num_tokens=16)
    failed_req = create_request(2, num_tokens=32)
    local_fill = create_request(3, num_tokens=16)
    healthy_async = create_request(
        4, num_tokens=32, do_remote_prefill=True, num_remote_blocks=2
    )

    monkeypatch.setattr(
        sched.connector,
        "may_load_async",
        lambda req: req in (failed_req, healthy_async),
    )

    # Step 1: local_running and failed_req run (filling max_num_seqs=2).
    sched.add_request(local_running)
    sched.add_request(failed_req)
    out = sched.schedule()
    assert sched.running == [local_running, failed_req]
    sched.update_from_output(
        out, create_model_runner_output([local_running, failed_req])
    )

    # Step 2: healthy_async is queued in async_kv_waiting; failed_req suffers a
    # KV load failure and is preempted with skip_reading_external_kv=True,
    # while local_fill fills the freed running slot (so loads_only triggers).
    sched.add_request(healthy_async)
    failed_req.has_failed_kv_load = True
    assert failed_req.skip_reading_external_kv
    sched.running.remove(failed_req)
    sched._preempt_request(failed_req, timestamp=0.0)
    sched.add_request(local_fill)

    assert list(sched.waiting) == [failed_req, local_fill]
    assert list(sched.async_kv_waiting) == [healthy_async]

    # Step 3: failed_req is recomputed from `waiting` (filling max_num_seqs=2),
    # and in loads_only mode healthy_async is NOT head-of-line blocked behind
    # failed_req in `async_kv_waiting` and starts its async KV load immediately.
    out = sched.schedule()
    assert sched.running == [local_running, failed_req]
    assert healthy_async.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert list(sched.async_kv_waiting) == []

    # Cleanup.
    sched.update_from_output(
        out,
        create_model_runner_output(
            [local_running, failed_req], finished_recving={healthy_async.request_id}
        ),
    )
    sched.finish_requests(
        [
            local_running.request_id,
            failed_req.request_id,
            local_fill.request_id,
            healthy_async.request_id,
        ],
        RequestStatus.FINISHED_ABORTED,
    )
    sched.schedule()
    assert_scheduler_empty(sched)


def test_preempted_local_miss_in_async_kv_waiting_moves_to_waiting_under_loads_only(
    monkeypatch,
):
    """A preempted request in async_kv_waiting whose next connector lookup
    misses (load_kv_async=False) needs a running slot. Under loads_only it must
    move back to the front of `waiting` so healthy async loads behind it are
    not head-of-line blocked, and later loads_only steps do not re-probe it."""
    cfg = create_vllm_config(max_num_seqs=2, max_num_batched_tokens=64, block_size=16)
    cfg.cache_config.enable_prefix_caching = False
    cfg.scheduler_config.max_num_inflight_kv_loads = 1
    sched = create_scheduler(cfg, num_blocks=10)

    local_running = create_request(1, num_tokens=16)
    preempted_miss = create_request(2, num_tokens=32)
    local_fill = create_request(3, num_tokens=16)
    local_waiting = create_request(4, num_tokens=16)
    healthy_async = create_request(
        5, num_tokens=32, do_remote_prefill=True, num_remote_blocks=2
    )

    monkeypatch.setattr(
        sched.connector,
        "may_load_async",
        lambda req: req in (preempted_miss, healthy_async),
    )

    lookup_counts: dict[str, int] = {}
    orig_lookup = sched.connector.get_num_new_matched_tokens

    def counting_lookup(req, num_computed_tokens):
        lookup_counts[req.request_id] = lookup_counts.get(req.request_id, 0) + 1
        if req is preempted_miss:
            return 0, False
        return orig_lookup(req, num_computed_tokens)

    monkeypatch.setattr(sched.connector, "get_num_new_matched_tokens", counting_lookup)

    # Step 1: local_running and preempted_miss fill max_num_seqs=2.
    sched.add_request(local_running)
    sched.add_request(preempted_miss)
    out = sched.schedule()
    assert sched.running == [local_running, preempted_miss]
    sched.update_from_output(
        out, create_model_runner_output([local_running, preempted_miss])
    )

    # Step 2: healthy_async waits in async_kv_waiting; preempted_miss is
    # preempted while may_load_async stays True -> prepended to async_kv_waiting.
    # local_fill (earlier arrival_time) will take the freed running slot first,
    # transitioning the same schedule() pass into loads_only with local_waiting
    # still queued in `waiting`.
    sched.add_request(healthy_async)
    sched.running.remove(preempted_miss)
    sched._preempt_request(preempted_miss, timestamp=0.0)
    assert list(sched.async_kv_waiting) == [preempted_miss, healthy_async]

    local_fill.arrival_time = preempted_miss.arrival_time - 1.0
    sched.add_request(local_fill)
    sched.add_request(local_waiting)

    # Step 3: local_fill takes the free slot -> loads_only=True; preempted_miss
    # misses (0, False) and moves to the front of `waiting` (ahead of
    # local_waiting), unblocking healthy_async to start its async KV load.
    lookup_counts.clear()
    out = sched.schedule()
    assert sched.running == [local_running, local_fill]
    assert list(sched.waiting) == [preempted_miss, local_waiting]
    assert list(sched.async_kv_waiting) == []
    assert healthy_async.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert lookup_counts[preempted_miss.request_id] == 1
    assert lookup_counts[healthy_async.request_id] == 1

    # Step 4 (still loads_only=True): preempted_miss is in `waiting` and is
    # not re-probed.
    lookup_counts.clear()
    sched.update_from_output(
        out, create_model_runner_output([local_running, local_fill])
    )
    out = sched.schedule()
    assert lookup_counts.get(preempted_miss.request_id, 0) == 0

    # Cleanup.
    sched.update_from_output(
        out,
        create_model_runner_output(
            [local_running, local_fill], finished_recving={healthy_async.request_id}
        ),
    )
    sched.finish_requests(
        [
            local_running.request_id,
            preempted_miss.request_id,
            local_fill.request_id,
            local_waiting.request_id,
            healthy_async.request_id,
        ],
        RequestStatus.FINISHED_ABORTED,
    )
    sched.schedule()
    assert_scheduler_empty(sched)


def test_fresh_local_miss_in_async_kv_waiting_moves_to_waiting_under_loads_only(
    monkeypatch,
):
    """A fresh request in async_kv_waiting whose connector lookup misses under
    loads_only moves to `waiting` in arrival_time order under FCFS (after
    earlier arrivals and before later ones), unblocking healthy async loads
    behind it."""
    cfg = create_vllm_config(max_num_seqs=1, max_num_batched_tokens=64, block_size=16)
    cfg.cache_config.enable_prefix_caching = False
    cfg.scheduler_config.max_num_inflight_kv_loads = 1
    sched = create_scheduler(cfg, num_blocks=10)

    local_running = create_request(1, num_tokens=16)
    local_earlier = create_request(2, num_tokens=16)
    fresh_miss = create_request(3, num_tokens=32)
    local_later = create_request(4, num_tokens=16)
    healthy_async = create_request(
        5, num_tokens=32, do_remote_prefill=True, num_remote_blocks=2
    )

    monkeypatch.setattr(
        sched.connector,
        "may_load_async",
        lambda req: req in (fresh_miss, healthy_async),
    )

    # Step 1: local_running fills the sole running slot.
    sched.add_request(local_running)
    out = sched.schedule()
    assert sched.running == [local_running]
    sched.update_from_output(out, create_model_runner_output([local_running]))

    # Step 2: arrivals occur in order local_earlier (t=1) < fresh_miss (t=2) <
    # local_later (t=3) < healthy_async (t=4). Under loads_only, fresh_miss
    # misses and must land between local_earlier and local_later in `waiting`,
    # while healthy_async starts immediately.
    local_earlier.arrival_time = 1.0
    fresh_miss.arrival_time = 2.0
    local_later.arrival_time = 3.0
    healthy_async.arrival_time = 4.0
    sched.add_request(local_earlier)
    sched.add_request(fresh_miss)
    sched.add_request(local_later)
    sched.add_request(healthy_async)
    assert list(sched.waiting) == [local_earlier, local_later]
    assert list(sched.async_kv_waiting) == [fresh_miss, healthy_async]

    out = sched.schedule()
    assert list(sched.waiting) == [local_earlier, fresh_miss, local_later]
    assert list(sched.async_kv_waiting) == []
    assert healthy_async.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    # Cleanup.
    sched.update_from_output(
        out,
        create_model_runner_output(
            [local_running], finished_recving={healthy_async.request_id}
        ),
    )
    sched.finish_requests(
        [
            local_running.request_id,
            local_earlier.request_id,
            fresh_miss.request_id,
            local_later.request_id,
            healthy_async.request_id,
        ],
        RequestStatus.FINISHED_ABORTED,
    )
    sched.schedule()
    assert_scheduler_empty(sched)


@pytest.mark.parametrize("enable_tally", [False, True])
def test_fresh_local_miss_tail_append_fast_path_avoids_waiting_scan(
    monkeypatch, enable_tally
):
    """When a fresh local miss demoted under loads_only is the latest arrival,
    _insert_by_arrival_time takes the O(1) tail-append fast path
    without iterating or rebuilding `self.waiting` (for both FCFSRequestQueue
    and TalliedRequestQueue)."""
    cfg = create_vllm_config(max_num_seqs=1, max_num_batched_tokens=64, block_size=16)
    cfg.cache_config.enable_prefix_caching = False
    cfg.scheduler_config.max_num_inflight_kv_loads = 1
    cfg.observability_config.enable_logging_iteration_details = enable_tally
    sched = create_scheduler(cfg, num_blocks=10)
    expected_queue_cls = TalliedRequestQueue if enable_tally else FCFSRequestQueue
    assert isinstance(sched.waiting, expected_queue_cls)

    local_running = create_request(1, num_tokens=16)
    local_1 = create_request(2, num_tokens=16)
    local_2 = create_request(3, num_tokens=16)
    fresh_miss = create_request(4, num_tokens=32)
    healthy_async = create_request(
        5, num_tokens=32, do_remote_prefill=True, num_remote_blocks=2
    )

    monkeypatch.setattr(
        sched.connector,
        "may_load_async",
        lambda req: req in (fresh_miss, healthy_async),
    )

    # Step 1: local_running fills the sole running slot.
    sched.add_request(local_running)
    out = sched.schedule()
    assert sched.running == [local_running]
    sched.update_from_output(out, create_model_runner_output([local_running]))

    # Step 2: fresh_miss arrives after all local requests in `waiting`.
    local_1.arrival_time = 1.0
    local_2.arrival_time = 2.0
    fresh_miss.arrival_time = 3.0
    healthy_async.arrival_time = 4.0
    sched.add_request(local_1)
    sched.add_request(local_2)
    sched.add_request(fresh_miss)
    sched.add_request(healthy_async)

    iter_calls = 0
    remove_calls = 0
    queue_cls = type(sched.waiting)
    orig_iter = queue_cls.__iter__
    orig_remove = queue_cls.remove_requests

    def counting_iter(self):
        nonlocal iter_calls
        if self is sched.waiting:
            iter_calls += 1
        return orig_iter(self)

    def counting_remove(self, requests):
        nonlocal remove_calls
        if self is sched.waiting:
            remove_calls += 1
        return orig_remove(self, requests)

    monkeypatch.setattr(queue_cls, "__iter__", counting_iter)
    monkeypatch.setattr(queue_cls, "remove_requests", counting_remove)

    out = sched.schedule()
    assert iter_calls == 0
    assert remove_calls == 0
    assert healthy_async.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    monkeypatch.setattr(queue_cls, "__iter__", orig_iter)
    monkeypatch.setattr(queue_cls, "remove_requests", orig_remove)
    assert list(sched.waiting) == [local_1, local_2, fresh_miss]
    assert list(sched.async_kv_waiting) == []
    if enable_tally:
        assert sched.queued_workload_tally is not None
        summary = sched.queued_workload_tally.summary()
        assert summary.num_prefill_requests == 3
        assert summary.num_decode_requests == 1

    # Cleanup.
    sched.update_from_output(
        out,
        create_model_runner_output(
            [local_running], finished_recving={healthy_async.request_id}
        ),
    )
    sched.finish_requests(
        [
            local_running.request_id,
            local_1.request_id,
            local_2.request_id,
            fresh_miss.request_id,
            healthy_async.request_id,
        ],
        RequestStatus.FINISHED_ABORTED,
    )
    sched.schedule()
    assert_scheduler_empty(sched)


def test_fresh_local_miss_out_of_order_stays_behind_preempted_in_waiting(monkeypatch):
    """Under FCFS + loads_only, out-of-order fresh misses stay behind any
    preempted request already in `waiting` while merging in arrival_time order
    among fresh requests, and take the O(1) tail fast path when `waiting` holds
    only preempted requests."""
    cfg = create_vllm_config(max_num_seqs=2, max_num_batched_tokens=64, block_size=16)
    cfg.cache_config.enable_prefix_caching = False
    cfg.scheduler_config.max_num_inflight_kv_loads = 1
    sched = create_scheduler(cfg, num_blocks=12)

    local_running = create_request(1, num_tokens=16)
    preempted_in_waiting = create_request(2, num_tokens=16)
    local_fill = create_request(3, num_tokens=16)
    local_earlier = create_request(4, num_tokens=16)
    local_later = create_request(5, num_tokens=16)
    fresh_miss_mid = create_request(6, num_tokens=32)
    fresh_miss_early = create_request(7, num_tokens=32)
    healthy_async = create_request(
        8, num_tokens=32, do_remote_prefill=True, num_remote_blocks=2
    )

    monkeypatch.setattr(
        sched.connector,
        "may_load_async",
        lambda req: req in (fresh_miss_mid, fresh_miss_early, healthy_async),
    )

    # Step 1: local_running and preempted_in_waiting run (filling max_num_seqs=2).
    preempted_in_waiting.arrival_time = 10.0
    sched.add_request(local_running)
    sched.add_request(preempted_in_waiting)
    out = sched.schedule()
    assert sched.running == [local_running, preempted_in_waiting]
    sched.update_from_output(
        out, create_model_runner_output([local_running, preempted_in_waiting])
    )

    # Step 2: preempted_in_waiting (arrival_time=10.0) is preempted to the front
    # of `waiting`; local_fill fills the freed slot in step 2; then under
    # loads_only, fresh_miss_mid (t=3.0) and fresh_miss_early (t=0.5) are both
    # demoted from `async_kv_waiting` while `waiting` has
    # [preempted_in_waiting(t=10.0), local_earlier(t=1.0), local_later(t=5.0)].
    sched.running.remove(preempted_in_waiting)
    sched._preempt_request(preempted_in_waiting, timestamp=0.0)

    local_fill.arrival_time = 0.1
    local_earlier.arrival_time = 1.0
    fresh_miss_early.arrival_time = 0.5
    fresh_miss_mid.arrival_time = 3.0
    local_later.arrival_time = 5.0
    healthy_async.arrival_time = 6.0

    # Fill the second running slot first so step 3 starts in loads_only with
    # preempted_in_waiting still at the front of `waiting`.
    sched.add_request(local_fill)
    sched.waiting.remove_request(local_fill)
    sched.waiting.prepend_request(local_fill)
    out = sched.schedule()
    assert sched.running == [local_running, local_fill]
    assert list(sched.waiting) == [preempted_in_waiting]
    sched.update_from_output(
        out, create_model_runner_output([local_running, local_fill])
    )

    # Sub-check A: `waiting` has ONLY [preempted_in_waiting(t=10.0)]. Demoting
    # fresh_miss_early(t=0.5) takes the O(1) fast path without scanning
    # `waiting` and places it behind preempted_in_waiting.
    sched.add_request(fresh_miss_early)
    iter_calls = 0
    queue_cls = type(sched.waiting)
    orig_iter = queue_cls.__iter__

    def counting_iter(self):
        nonlocal iter_calls
        if self is sched.waiting:
            iter_calls += 1
        return orig_iter(self)

    monkeypatch.setattr(queue_cls, "__iter__", counting_iter)
    out = sched.schedule()
    assert iter_calls == 0
    monkeypatch.setattr(queue_cls, "__iter__", orig_iter)
    assert list(sched.waiting) == [preempted_in_waiting, fresh_miss_early]
    sched.update_from_output(
        out, create_model_runner_output([local_running, local_fill])
    )

    # Move fresh_miss_early back to async_kv_waiting to test multi-miss
    # out-of-order merge with preempted + local_earlier + local_later.
    sched.waiting.remove_request(fresh_miss_early)
    sched.add_request(local_earlier)
    sched.add_request(local_later)
    sched.add_request(fresh_miss_mid)
    sched.async_kv_waiting.add_request(fresh_miss_early)
    sched.add_request(healthy_async)
    assert list(sched.waiting) == [preempted_in_waiting, local_earlier, local_later]
    assert list(sched.async_kv_waiting) == [
        fresh_miss_mid,
        fresh_miss_early,
        healthy_async,
    ]

    # Step 4 (loads_only): both misses demote in one step; preempted_in_waiting
    # stays first, followed by fresh requests in arrival_time order, and
    # healthy_async starts immediately.
    out = sched.schedule()
    assert list(sched.waiting) == [
        preempted_in_waiting,
        fresh_miss_early,
        local_earlier,
        fresh_miss_mid,
        local_later,
    ]
    assert list(sched.async_kv_waiting) == []
    assert healthy_async.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    # Cleanup.
    sched.update_from_output(
        out,
        create_model_runner_output(
            [local_running, local_fill], finished_recving={healthy_async.request_id}
        ),
    )
    sched.finish_requests(
        [
            local_running.request_id,
            preempted_in_waiting.request_id,
            local_fill.request_id,
            local_earlier.request_id,
            local_later.request_id,
            fresh_miss_mid.request_id,
            fresh_miss_early.request_id,
            healthy_async.request_id,
        ],
        RequestStatus.FINISHED_ABORTED,
    )
    sched.schedule()
    assert_scheduler_empty(sched)


def test_fresh_local_miss_with_cache_aware_window(monkeypatch):
    """With cache_aware_window > 0, demoting fresh misses preserves both the
    cache-aware front order and FCFS relative to earlier arrivals behind a
    promoted cached request."""
    cfg = create_vllm_config(max_num_seqs=1, max_num_batched_tokens=64, block_size=16)
    cfg.cache_config.enable_prefix_caching = True
    cfg.scheduler_config.max_num_inflight_kv_loads = 1
    cfg.scheduler_config.cache_aware_admission_window = 4
    cfg.scheduler_config.cache_aware_admission_threshold = 0.0
    sched = create_scheduler(cfg, num_blocks=16)
    assert sched.cache_aware_window == 4

    local_running = create_request(1, num_tokens=16)
    local_old = create_request(2, num_tokens=16)
    local_mid = create_request(3, num_tokens=16)
    local_cached = create_request(4, num_tokens=16)
    local_late = create_request(5, num_tokens=16)
    fresh_miss_latest = create_request(6, num_tokens=32)
    fresh_miss_mid = create_request(7, num_tokens=32)
    healthy_async = create_request(
        8, num_tokens=32, do_remote_prefill=True, num_remote_blocks=2
    )

    monkeypatch.setattr(
        sched.connector,
        "may_load_async",
        lambda req: req in (fresh_miss_latest, fresh_miss_mid, healthy_async),
    )
    monkeypatch.setattr(
        sched.kv_cache_manager,
        "get_num_cached_tokens",
        lambda req: 16 if req is local_cached else 0,
    )

    # Step 1: fill the sole running slot.
    sched.add_request(local_running)
    out = sched.schedule()
    assert sched.running == [local_running]
    sched.update_from_output(out, create_model_runner_output([local_running]))

    local_old.arrival_time = 1.0
    local_mid.arrival_time = 2.0
    local_cached.arrival_time = 10.0
    local_late.arrival_time = 12.0
    fresh_miss_latest.arrival_time = 15.0
    fresh_miss_mid.arrival_time = 5.0
    healthy_async.arrival_time = 16.0

    sched.add_request(local_old)
    sched.add_request(local_mid)
    sched.add_request(local_cached)
    sched.add_request(local_late)
    sched.add_request(fresh_miss_latest)

    # Step 2 (loads_only): _reorder_waiting_by_cached_prefix promotes
    # local_cached to the front of the window, then fresh_miss_latest (t=15.0)
    # appends at the tail without rebuilding `waiting` during insertion.
    out = sched.schedule()
    assert list(sched.waiting) == [
        local_cached,
        local_old,
        local_mid,
        local_late,
        fresh_miss_latest,
    ]
    sched.update_from_output(out, create_model_runner_output([local_running]))

    # Step 3 (loads_only): fresh_miss_mid (t=5.0) must land after local_mid
    # (t=2.0) and before local_late (t=12.0) — NOT ahead of local_cached /
    # local_old / local_mid — while healthy_async starts immediately.
    sched.add_request(fresh_miss_mid)
    sched.add_request(healthy_async)
    out = sched.schedule()
    assert list(sched.waiting) == [
        local_cached,
        local_old,
        local_mid,
        fresh_miss_mid,
        local_late,
        fresh_miss_latest,
    ]
    assert list(sched.async_kv_waiting) == []
    assert healthy_async.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    # Cleanup.
    sched.update_from_output(
        out,
        create_model_runner_output(
            [local_running], finished_recving={healthy_async.request_id}
        ),
    )
    sched.finish_requests(
        [
            local_running.request_id,
            local_old.request_id,
            local_mid.request_id,
            local_cached.request_id,
            local_late.request_id,
            fresh_miss_latest.request_id,
            fresh_miss_mid.request_id,
            healthy_async.request_id,
        ],
        RequestStatus.FINISHED_ABORTED,
    )
    sched.schedule()
    assert_scheduler_empty(sched)


def test_throttled_preempted_waiting_request_keeps_front_position_in_async_kv_waiting(
    monkeypatch,
):
    """When the async KV load cap is full and a preempted request sits in
    `waiting` (may_load_async=False) whose lookup comes back async, moving it
    to `async_kv_waiting` must keep its front-of-queue priority (and FIFO order
    among multiple preempted requests) ahead of existing requests in
    `async_kv_waiting`, while fresh requests merge by arrival_time."""
    cfg = create_vllm_config(max_num_seqs=4, max_num_batched_tokens=128, block_size=16)
    cfg.cache_config.enable_prefix_caching = False
    cfg.scheduler_config.max_num_inflight_kv_loads = 1
    sched = create_scheduler(cfg, num_blocks=32)

    holder = create_request(
        1, num_tokens=32, do_remote_prefill=True, num_remote_blocks=2
    )
    p1 = create_request(2, num_tokens=32, do_remote_prefill=True, num_remote_blocks=2)
    p2 = create_request(3, num_tokens=32, do_remote_prefill=True, num_remote_blocks=2)
    existing_async_early = create_request(
        4, num_tokens=32, do_remote_prefill=True, num_remote_blocks=2
    )
    fresh_from_waiting = create_request(
        5, num_tokens=32, do_remote_prefill=True, num_remote_blocks=2
    )
    existing_async_late = create_request(
        6, num_tokens=32, do_remote_prefill=True, num_remote_blocks=2
    )
    local_req = create_request(7, num_tokens=16)

    monkeypatch.setattr(
        sched.connector,
        "may_load_async",
        lambda req: req in (holder, existing_async_early, existing_async_late),
    )

    orig_lookup = sched.connector.get_num_new_matched_tokens
    allow_p_async = False

    def lookup(req, num_computed_tokens):
        if req in (p1, p2) and not allow_p_async:
            return 0, False
        return orig_lookup(req, num_computed_tokens)

    monkeypatch.setattr(sched.connector, "get_num_new_matched_tokens", lookup)

    # Step 1: p1 and p2 run locally, while holder fills max_num_inflight_kv_loads=1.
    holder.arrival_time = 0.1
    p1.arrival_time = 10.0
    p2.arrival_time = 11.0
    sched.add_request(holder)
    sched.add_request(p1)
    sched.add_request(p2)
    out = sched.schedule()
    assert holder.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert sched.running == [p1, p2]
    sched.update_from_output(out, create_model_runner_output([p1, p2]))

    # Step 2: preempt p2 then p1 -> waiting=[p1, p2] (may_load_async=False).
    # Queue existing_async_early (t=1) and existing_async_late (t=5) in
    # async_kv_waiting, and fresh_from_waiting (t=3, may_load_async=False) +
    # local_req (t=6) behind [p1, p2] in waiting.
    p1.kv_transfer_params["do_remote_prefill"] = True
    p2.kv_transfer_params["do_remote_prefill"] = True
    sched.running.remove(p2)
    sched._preempt_request(p2, timestamp=0.0)
    sched.running.remove(p1)
    sched._preempt_request(p1, timestamp=0.0)

    existing_async_early.arrival_time = 1.0
    fresh_from_waiting.arrival_time = 3.0
    existing_async_late.arrival_time = 5.0
    local_req.arrival_time = 6.0
    sched.add_request(existing_async_early)
    sched.add_request(fresh_from_waiting)
    sched.add_request(existing_async_late)
    sched.add_request(local_req)

    assert list(sched.waiting) == [p1, p2, fresh_from_waiting, local_req]
    assert list(sched.async_kv_waiting) == [existing_async_early, existing_async_late]

    # Now p1 and p2 return async hits while the in-flight cap is still full.
    # Both preempted requests must land at the front of async_kv_waiting in
    # [p1, p2] order, fresh_from_waiting (t=3) must land between
    # existing_async_early (t=1) and existing_async_late (t=5), and local_req
    # must admit without being starved.
    allow_p_async = True
    out = sched.schedule()
    assert sched.running == [local_req]
    assert list(sched.waiting) == []
    assert list(sched.async_kv_waiting) == [
        p1,
        p2,
        existing_async_early,
        fresh_from_waiting,
        existing_async_late,
    ]

    # Step 3: holder finishes its transfer and enters `running`, freeing the
    # in-flight slot -> p1 (preempted) must start its async KV load first,
    # ahead of existing_async_early.
    sched.update_from_output(
        out,
        create_model_runner_output([local_req], finished_recving={holder.request_id}),
    )
    out = sched.schedule()
    assert holder in sched.running
    assert p1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert list(sched.async_kv_waiting) == [
        p2,
        existing_async_early,
        fresh_from_waiting,
        existing_async_late,
    ]

    # Cleanup.
    sched.update_from_output(
        out,
        create_model_runner_output(
            [local_req, holder], finished_recving={p1.request_id}
        ),
    )
    sched.finish_requests(
        [
            holder.request_id,
            p1.request_id,
            p2.request_id,
            existing_async_early.request_id,
            fresh_from_waiting.request_id,
            existing_async_late.request_id,
            local_req.request_id,
        ],
        RequestStatus.FINISHED_ABORTED,
    )
    sched.schedule()
    assert_scheduler_empty(sched)


def test_basic_lifecycle():
    """Test lifecycle of a remote prefill."""
    vllm_config = create_vllm_config()
    scheduler = create_scheduler(vllm_config)

    # 2 Full Blocks and 1 Half Block.
    BLOCK_SIZE = vllm_config.cache_config.block_size
    NUM_EXTERNAL_FULL_BLOCKS = 2
    NUM_TOKENS = int(BLOCK_SIZE * (NUM_EXTERNAL_FULL_BLOCKS + 0.5))
    manager = scheduler.kv_cache_manager
    initial_free = manager.get_num_free_blocks()

    request = create_request(
        request_id=1,
        block_size=BLOCK_SIZE,
        num_tokens=NUM_TOKENS,
        do_remote_prefill=True,
    )

    scheduler.add_request(request)
    request_id = request.request_id
    assert _kv_fetch_stages(scheduler) == (1, 0, 0)

    # STEP (1):
    # (1a): schedule()
    scheduler_output = scheduler.schedule()
    assert _kv_fetch_stages(scheduler) == (0, 1, 0)

    # Nothing running and empty scheduler output.
    assert len(scheduler.running) == 0
    assert len(scheduler_output.scheduled_new_reqs) == 0
    assert scheduler_output.scheduled_cached_reqs.num_reqs == 0
    assert len(scheduler_output.num_scheduled_tokens) == 0
    assert scheduler_output.total_num_scheduled_tokens == 0

    # Req waiting for KVs with no computed/scheduled toks ...
    assert _num_waiting_requests(scheduler) == 1
    assert request in scheduler.kv_holding_waiting
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert request.num_computed_tokens == NUM_TOKENS

    # ... but should have (uncached) blocks allocated to it.
    assert manager.get_num_free_blocks() == initial_free - NUM_EXTERNAL_FULL_BLOCKS - 1
    assert not any(manager.has_cached_block(h, 0) for h in request.block_hashes)
    blocks = manager.get_blocks(request_id)
    assert blocks.get_block_ids()[0]
    assert blocks.get_num_hashed_blocks_per_group() == (0,)

    # (1b): forward()
    model_runner_output = EMPTY_MODEL_RUNNER_OUTPUT

    # (1c): update_from_output()
    engine_core_outputs = scheduler.update_from_output(
        scheduler_output, model_runner_output
    )
    assert not engine_core_outputs or not engine_core_outputs[0].outputs

    # STEP (2):
    # (2a): schedule(): nothing happens!
    scheduler_output = scheduler.schedule()
    assert _num_waiting_requests(scheduler) == 1
    assert len(scheduler.running) == 0

    # (2b): forward(): request finishes recv.
    model_runner_output = copy.deepcopy(EMPTY_MODEL_RUNNER_OUTPUT)
    model_runner_output.kv_connector_output = KVConnectorOutput(
        finished_recving={request_id}
    )

    # (2c): update_from_output():
    engine_core_outputs = scheduler.update_from_output(
        scheduler_output, model_runner_output
    )
    assert _num_waiting_requests(scheduler) == 1
    assert request_id in scheduler.finished_recving_kv_req_ids
    assert _kv_fetch_stages(scheduler) == (0, 0, 1)

    # STEP (3):
    # (3a): schedule(): this should actually schedule.
    scheduler_output = scheduler.schedule()
    assert len(scheduler.running) == 1
    assert _kv_fetch_stages(scheduler) == (0, 0, 0)

    blocks = manager.get_blocks(request_id)
    assert blocks.get_num_hashed_blocks_per_group() == (NUM_EXTERNAL_FULL_BLOCKS,)
    assert all(
        manager.get_block_ref_count(bid) == 1 for bid in blocks.get_block_ids()[0]
    )

    # Confirm the rest of the prompt is scheduled in this step.
    scheduled_req = scheduler_output.scheduled_new_reqs[0]
    num_scheduled_tokens = scheduler_output.num_scheduled_tokens[request_id]
    num_computed_tokens = scheduled_req.num_computed_tokens
    assert scheduled_req.prompt_token_ids is not None
    total_prompt_tokens = len(scheduled_req.prompt_token_ids)
    assert num_scheduled_tokens == total_prompt_tokens - num_computed_tokens

    # (3b): execute_model()
    model_runner_output = create_model_runner_output([request])
    # (3c): update_from_output()
    scheduler.update_from_output(scheduler_output, model_runner_output)

    # Step (4): Hit EOS.
    scheduler_output = scheduler.schedule()
    model_runner_output = create_model_runner_output([request], use_eos=True)
    engine_core_outputs = scheduler.update_from_output(
        scheduler_output, model_runner_output
    )
    scheduler.schedule()

    outputs = engine_core_outputs[0].outputs
    assert len(outputs) == 1
    output = outputs[0]
    assert output.finish_reason == FinishReason.STOP
    assert_scheduler_empty(scheduler)


def test_pending_kv_transfers_until_load_finishes():
    """Workers are told to poll only while an async load is in flight."""
    vllm_config = create_vllm_config()
    scheduler = create_scheduler(vllm_config)
    block_size = vllm_config.cache_config.block_size
    request = create_request(
        block_size=block_size, num_tokens=block_size * 2, do_remote_prefill=True
    )
    scheduler.add_request(request)
    scheduler_output = scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert scheduler_output.has_pending_kv_transfers

    scheduler.update_from_output(
        scheduler_output,
        create_model_runner_output(reqs=[], finished_recving={request.request_id}),
    )
    # The loaded request runs, with no transfer left in flight.
    scheduler_output = scheduler.schedule()
    assert request.status == RequestStatus.RUNNING
    assert not scheduler_output.has_pending_kv_transfers


def test_pending_kv_transfers_while_aborted_load_in_flight():
    """An aborted request's load stays in flight until it reports done."""
    vllm_config = create_vllm_config()
    scheduler = create_scheduler(vllm_config)
    block_size = vllm_config.cache_config.block_size
    request = create_request(
        block_size=block_size, num_tokens=block_size * 2, do_remote_prefill=True
    )
    scheduler.add_request(request)
    scheduler_output = scheduler.schedule()
    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    assert scheduler.schedule().has_pending_kv_transfers

    scheduler.update_from_output(
        scheduler_output,
        create_model_runner_output(reqs=[], finished_recving={request.request_id}),
    )
    assert request.request_id not in scheduler.requests
    assert not scheduler.schedule().has_pending_kv_transfers


def test_interleaved_lifecycle():
    """Test Remote Prefills Work Well With Other Requests."""
    vllm_config = create_vllm_config()
    scheduler = create_scheduler(vllm_config)

    # 2 Full Blocks and 1 Half Block.
    BLOCK_SIZE = vllm_config.cache_config.block_size
    NUM_EXTERNAL_FULL_BLOCKS = 2
    NUM_TOKENS = int(BLOCK_SIZE * (NUM_EXTERNAL_FULL_BLOCKS + 0.5))

    request_remote = create_request(
        request_id=1,
        block_size=BLOCK_SIZE,
        num_tokens=NUM_TOKENS,
        do_remote_prefill=True,
    )
    request_local_a = create_request(
        request_id=2,
        block_size=BLOCK_SIZE,
        num_tokens=NUM_TOKENS,
    )
    request_local_b = create_request(
        request_id=3,
        block_size=BLOCK_SIZE,
        num_tokens=NUM_TOKENS,
    )

    # STEP 1: Regular request is running.
    scheduler.add_request(request_local_a)
    scheduler_output = scheduler.schedule()
    assert len(scheduler.running) == 1

    model_runner_output = create_model_runner_output([request_local_a])
    scheduler.update_from_output(scheduler_output, model_runner_output)

    # STEP 2: Add a local and remote request.
    scheduler.add_request(request_local_b)
    scheduler.add_request(request_remote)
    scheduler_output = scheduler.schedule()
    assert len(scheduler.running) == 2
    assert _num_waiting_requests(scheduler) == 1
    assert len(scheduler_output.scheduled_new_reqs) == 1
    assert scheduler_output.scheduled_cached_reqs.num_reqs == 1

    model_runner_output = create_model_runner_output([request_local_a, request_local_b])
    scheduler.update_from_output(scheduler_output, model_runner_output)

    # STEP 3: continue running, KVs not arrived yet.
    scheduler_output = scheduler.schedule()
    assert len(scheduler.running) == 2
    assert _num_waiting_requests(scheduler) == 1
    assert len(scheduler_output.scheduled_new_reqs) == 0
    assert scheduler_output.scheduled_cached_reqs.num_reqs == 2

    model_runner_output = create_model_runner_output(
        reqs=[request_local_a, request_local_b]
    )
    scheduler.update_from_output(scheduler_output, model_runner_output)
    assert len(scheduler.running) == 2
    assert _num_waiting_requests(scheduler) == 1
    assert len(scheduler_output.scheduled_new_reqs) == 0
    assert scheduler_output.scheduled_cached_reqs.num_reqs == 2

    # STEP 4: KVs arrive.
    scheduler_output = scheduler.schedule()
    assert len(scheduler.running) == 2
    assert _num_waiting_requests(scheduler) == 1
    assert len(scheduler_output.scheduled_new_reqs) == 0
    assert scheduler_output.scheduled_cached_reqs.num_reqs == 2

    model_runner_output = create_model_runner_output(
        [request_local_a, request_local_b], finished_recving={request_remote.request_id}
    )
    scheduler.update_from_output(scheduler_output, model_runner_output)

    # STEP 5: RECVed KVs are sent to ModelRunner.
    scheduler_output = scheduler.schedule()
    assert len(scheduler.running) == 3
    assert _num_waiting_requests(scheduler) == 0
    assert len(scheduler_output.scheduled_new_reqs) == 1
    assert scheduler_output.scheduled_cached_reqs.num_reqs == 2

    model_runner_output = create_model_runner_output(
        [request_local_a, request_local_b, request_remote]
    )
    scheduler.update_from_output(scheduler_output, model_runner_output)

    # STEP 6: Hit EOS and free.
    scheduler_output = scheduler.schedule()
    model_runner_output = create_model_runner_output(
        [request_local_a, request_local_b, request_remote],
        use_eos=True,
    )
    scheduler.update_from_output(scheduler_output, model_runner_output)
    scheduler.schedule()
    assert_scheduler_empty(scheduler)


def test_no_spurious_prefix_caching():
    """With P/D, blocks can be allocated but uncomputed for
    multiple engine steps. This test confirms that we do
    not accidentally have cache hits against uncomputed
    blocks.
    """
    vllm_config = create_vllm_config()
    scheduler = create_scheduler(vllm_config)

    vllm_config = create_vllm_config()
    scheduler = create_scheduler(vllm_config)

    # 2 and a half full external blocks.
    BLOCK_SIZE = vllm_config.cache_config.block_size
    NUM_EXTERNAL_FULL_BLOCKS = 2
    NUM_TOKENS = int(BLOCK_SIZE * (NUM_EXTERNAL_FULL_BLOCKS + 0.5))

    # Both of these requests have prompts like [1,1,1,1,1, ...]
    request_remote = create_request(
        request_id=1,
        block_size=BLOCK_SIZE,
        num_tokens=NUM_TOKENS,
        common_prefix_len=NUM_TOKENS,
        do_remote_prefill=True,
    )

    request_local = create_request(
        request_id=2,
        block_size=BLOCK_SIZE,
        num_tokens=NUM_TOKENS,
        common_prefix_len=NUM_TOKENS,
        do_remote_prefill=False,
    )

    # Schedule the remote prefill request. This should not
    # cause any blocks to be cached.
    scheduler.add_request(request_remote)
    scheduler_output = scheduler.schedule()
    scheduler.update_from_output(scheduler_output, EMPTY_MODEL_RUNNER_OUTPUT)
    assert _num_waiting_requests(scheduler) == 1

    # Schedule the local prefill request. This should
    # cause blocks to be cached, but separately from
    scheduler.add_request(request_local)
    scheduler_output = scheduler.schedule()
    assert len(scheduler.running) == 1
    assert _num_waiting_requests(scheduler) == 1

    manager = scheduler.kv_cache_manager
    local = manager.get_blocks(request_local.request_id)
    remote = manager.get_blocks(request_remote.request_id)
    assert local.get_num_hashed_blocks_per_group()[0] > 0
    assert remote.get_num_hashed_blocks_per_group() == (0,)
    for blocks in (local, remote):
        ids = blocks.get_block_ids()[0]
        assert ids and all(manager.get_block_ref_count(bid) == 1 for bid in ids)


def test_full_block_prompt():
    """Test that we handle a prompt that is the full block size."""
    vllm_config = create_vllm_config()
    scheduler = create_scheduler(vllm_config)

    # 2 Full Blocks and 1 Half Block.
    BLOCK_SIZE = vllm_config.cache_config.block_size
    NUM_EXTERNAL_FULL_BLOCKS = 2
    NUM_TOKENS = int(BLOCK_SIZE * NUM_EXTERNAL_FULL_BLOCKS)

    request = create_request(
        request_id=1,
        block_size=BLOCK_SIZE,
        num_tokens=NUM_TOKENS,
        do_remote_prefill=True,
    )

    scheduler.add_request(request)
    request_id = request.request_id

    # STEP (1): Initialize a recv.
    scheduler_output = scheduler.schedule()
    # All blocks should be allocated.
    num_blocks = len(scheduler.kv_cache_manager.get_block_ids(request_id)[0])
    assert num_blocks == NUM_EXTERNAL_FULL_BLOCKS
    model_runner_output = EMPTY_MODEL_RUNNER_OUTPUT
    scheduler.update_from_output(scheduler_output, model_runner_output)

    # # STEP (2): Recv.
    scheduler_output = scheduler.schedule()
    model_runner_output = copy.deepcopy(EMPTY_MODEL_RUNNER_OUTPUT)
    model_runner_output.kv_connector_output = KVConnectorOutput(
        finished_recving={request_id}
    )
    scheduler.update_from_output(scheduler_output, model_runner_output)
    assert _num_waiting_requests(scheduler) == 1
    assert request_id in scheduler.finished_recving_kv_req_ids

    # # STEP (3): Run as usual.
    scheduler_output = scheduler.schedule()

    # We need to recompute the final token of the prompt to generate
    # the first new token, so we should not have a new block.
    num_blocks = len(scheduler.kv_cache_manager.get_block_ids(request_id)[0])
    assert num_blocks == NUM_EXTERNAL_FULL_BLOCKS
    assert scheduler_output.scheduled_new_reqs[0].num_computed_tokens == NUM_TOKENS - 1
    assert scheduler_output.num_scheduled_tokens[request_id] == 1

    model_runner_output = create_model_runner_output([request])
    scheduler.update_from_output(scheduler_output, model_runner_output)

    # # Step (4): Hit EOS.
    scheduler_output = scheduler.schedule()
    model_runner_output = create_model_runner_output([request], use_eos=True)
    engine_core_outputs = scheduler.update_from_output(
        scheduler_output, model_runner_output
    )
    scheduler.schedule()

    outputs = engine_core_outputs[0].outputs
    assert len(outputs) == 1
    output = outputs[0]
    assert output.finish_reason == FinishReason.STOP
    assert_scheduler_empty(scheduler)


def test_cannot_schedule_after_recv():
    """Test that we can handle no schedule after recv due to not
    enough remaining KV blocks.
    """
    # NOTE: the KVCacheManager will use 1 null block.
    # So there are 5 total working blocks.
    TOTAL_NUM_BLOCKS = 6
    vllm_config = create_vllm_config()
    scheduler = create_scheduler(vllm_config, num_blocks=TOTAL_NUM_BLOCKS)

    # Prime the KVCache.
    NUM_PROMPT_BLOCKS = 2
    BLOCK_SIZE = vllm_config.cache_config.block_size
    # Prompt will use 2 blocks + 1 block after we schedule.
    NUM_TOKENS_LOCAL = int(BLOCK_SIZE * NUM_PROMPT_BLOCKS)
    NUM_TOKENS_REMOTE = int(BLOCK_SIZE * NUM_PROMPT_BLOCKS)

    request_normal = create_request(
        request_id=1, block_size=BLOCK_SIZE, num_tokens=NUM_TOKENS_LOCAL
    )
    request_remote = create_request(
        request_id=2,
        block_size=BLOCK_SIZE,
        num_tokens=NUM_TOKENS_REMOTE,
        do_remote_prefill=True,
    )

    # STEP 1: 3 blocks are in use (2 for prompt, 1 for decode).
    scheduler.add_request(request_normal)
    scheduler_output = scheduler.schedule()
    model_runner_output = create_model_runner_output(reqs=[request_normal])
    scheduler.update_from_output(scheduler_output, model_runner_output)
    assert len(scheduler.running) == 1
    assert _num_waiting_requests(scheduler) == 0

    # Step 2: 5 blocks are in use (2 new for remote blocks).
    scheduler.add_request(request_remote)
    scheduler_output = scheduler.schedule()
    model_runner_output = create_model_runner_output(reqs=[request_normal])
    scheduler.update_from_output(scheduler_output, model_runner_output)
    assert len(scheduler.running) == 1
    assert _num_waiting_requests(scheduler) == 1

    # Step 3: finish recving (5 blocks in use)
    scheduler_output = scheduler.schedule()
    model_runner_output = create_model_runner_output(
        reqs=[request_normal], finished_recving={request_remote.request_id}
    )
    scheduler.update_from_output(scheduler_output, model_runner_output)
    assert len(scheduler.running) == 1
    assert _num_waiting_requests(scheduler) == 1

    # Step 4: try to schedule, remote request is put to running list
    # because the transfer is completed.
    scheduler_output = scheduler.schedule()
    model_runner_output = create_model_runner_output(
        reqs=[request_normal, request_remote]
    )
    scheduler.update_from_output(scheduler_output, model_runner_output)
    assert len(scheduler.running) == 2
    assert _num_waiting_requests(scheduler) == 0

    # Step 5: Remote request will be put back to waiting list
    # because it needs new block to hold generated token.
    scheduler_output = scheduler.schedule()
    model_runner_output = create_model_runner_output(reqs=[request_normal])
    scheduler.update_from_output(scheduler_output, model_runner_output)
    assert len(scheduler.running) == 1
    assert _num_waiting_requests(scheduler) == 1

    # Step 6: finish the request, free it.
    scheduler_output = scheduler.schedule()
    model_runner_output = create_model_runner_output(
        reqs=[request_normal], use_eos=True
    )
    scheduler.update_from_output(scheduler_output, model_runner_output)
    assert len(scheduler.running) == 0
    assert _num_waiting_requests(scheduler) == 1

    # Step 7: now we can schedule (with 2 blocks computed),
    # request is retrieved from preempted list.
    scheduler_output = scheduler.schedule()
    model_runner_output = create_model_runner_output(reqs=[request_remote])
    # A resumed (previously preempted) request is emitted as a NewRequestData
    # rather than a cached request.
    num_computed = scheduler_output.scheduled_new_reqs[0].num_computed_tokens
    assert num_computed == NUM_PROMPT_BLOCKS * BLOCK_SIZE
    scheduler.update_from_output(scheduler_output, model_runner_output)
    assert len(scheduler.running) == 1
    assert _num_waiting_requests(scheduler) == 0

    # Step 8: free everything.
    scheduler_output = scheduler.schedule()
    model_runner_output = create_model_runner_output(
        reqs=[request_remote], use_eos=True
    )
    scheduler.update_from_output(scheduler_output, model_runner_output)
    _ = scheduler.schedule()
    assert_scheduler_empty(scheduler)


def test_cannot_recv():
    """Test that we can handle no schedule KV block transfer due to not
    enough remaining KV blocks.
    """
    # NOTE: the KVCacheManager will use 1 null block.
    # So there are 5 total working blocks.
    TOTAL_NUM_BLOCKS = 6
    vllm_config = create_vllm_config()
    scheduler = create_scheduler(vllm_config, num_blocks=TOTAL_NUM_BLOCKS)

    # Prime the KVCache.
    NUM_PROMPT_BLOCKS = 2
    BLOCK_SIZE = vllm_config.cache_config.block_size
    # Prompt will use 2 blocks + 1 block after we schedule.
    NUM_TOKENS_LOCAL = int(BLOCK_SIZE * NUM_PROMPT_BLOCKS)
    NUM_TOKENS_REMOTE = int(BLOCK_SIZE * (NUM_PROMPT_BLOCKS + 0.5))

    request_normal = create_request(
        request_id=1, block_size=BLOCK_SIZE, num_tokens=NUM_TOKENS_LOCAL
    )
    request_remote = create_request(
        request_id=2,
        block_size=BLOCK_SIZE,
        num_tokens=NUM_TOKENS_REMOTE,
        do_remote_prefill=True,
    )

    # STEP 1: 3 blocks are in use (2 for prompt, 1 for decode).
    scheduler.add_request(request_normal)
    scheduler_output = scheduler.schedule()
    model_runner_output = create_model_runner_output(reqs=[request_normal])
    scheduler.update_from_output(scheduler_output, model_runner_output)
    assert len(scheduler.running) == 1
    assert _num_waiting_requests(scheduler) == 0

    # Step 2: 3 blocks are in use,
    # need 3 new for remote blocks but only 2 are available.
    scheduler.add_request(request_remote)
    scheduler_output = scheduler.schedule()
    model_runner_output = create_model_runner_output(reqs=[request_normal])
    scheduler.update_from_output(scheduler_output, model_runner_output)
    assert len(scheduler.running) == 1
    assert _num_waiting_requests(scheduler) == 1
    # Should not have KV transfer in progress.
    assert request_remote.status != RequestStatus.WAITING_FOR_REMOTE_KVS

    # Step 3: finish the request, free it.
    scheduler_output = scheduler.schedule()
    model_runner_output = create_model_runner_output(
        reqs=[request_normal], use_eos=True
    )
    scheduler.update_from_output(scheduler_output, model_runner_output)
    assert len(scheduler.running) == 0
    assert _num_waiting_requests(scheduler) == 1

    # Step 4: now we can initiate KV transfer (with 2 blocks computed).
    scheduler_output = scheduler.schedule()
    model_runner_output = create_model_runner_output(reqs=[])
    scheduler.update_from_output(scheduler_output, model_runner_output)
    assert len(scheduler.running) == 0
    assert _num_waiting_requests(scheduler) == 1
    assert request_remote.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    # Step 5: finish recving (5 blocks in use)
    scheduler_output = scheduler.schedule()
    model_runner_output = create_model_runner_output(
        reqs=[], finished_recving={request_remote.request_id}
    )
    scheduler.update_from_output(scheduler_output, model_runner_output)
    assert len(scheduler.running) == 0
    assert _num_waiting_requests(scheduler) == 1

    # Step 6: schedule remote request
    scheduler_output = scheduler.schedule()
    model_runner_output = create_model_runner_output(reqs=[request_remote])
    scheduler.update_from_output(scheduler_output, model_runner_output)
    assert len(scheduler.running) == 1
    assert _num_waiting_requests(scheduler) == 0

    # Step 7: free everything.
    scheduler_output = scheduler.schedule()
    model_runner_output = create_model_runner_output(
        reqs=[request_remote], use_eos=True
    )
    scheduler.update_from_output(scheduler_output, model_runner_output)
    _ = scheduler.schedule()
    assert_scheduler_empty(scheduler)


def test_kv_fetch_stages_cleared_on_abort():
    vllm_config = create_vllm_config()
    scheduler = create_scheduler(vllm_config)
    BLOCK_SIZE = vllm_config.cache_config.block_size
    request = create_request(
        request_id=1,
        block_size=BLOCK_SIZE,
        num_tokens=int(BLOCK_SIZE * 2.5),
        do_remote_prefill=True,
    )
    scheduler.add_request(request)
    scheduler.schedule()
    assert _kv_fetch_stages(scheduler) == (0, 1, 0)

    scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
    assert _kv_fetch_stages(scheduler) == (0, 0, 0)


@patch(
    "vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler.current_platform"
)
def test_p_side_chunked_prefill_mamba(mock_platform):
    """P-side integration: Mamba N-1 truncation + chunked prefill completes.

    A 64-token P-side request is truncated to 63 by the N-1 fix, then
    chunked into two prefill steps (32 + 31) and finishes with
    LENGTH_CAPPED because max_tokens is set to 1.
    """
    mock_platform.device_type = "cpu"

    BATCH_SIZE = 32
    NUM_TOKENS = 64
    BLOCK_SIZE = 16

    vllm_config = create_vllm_config(
        max_num_batched_tokens=BATCH_SIZE,
        block_size=BLOCK_SIZE,
    )
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = False
    # Mamba keeps a single running state per request without prefix caching.
    vllm_config.cache_config.enable_prefix_caching = False

    kv_cache_config = make_kv_cache_config(
        block_size=BLOCK_SIZE,
        mamba_enabled=True,
        num_blocks=10000,
    )
    kv_cache_config.hash_block_size = BLOCK_SIZE

    scheduler = create_scheduler(vllm_config, kv_cache_config=kv_cache_config)

    request = create_request(
        num_tokens=NUM_TOKENS,
        do_remote_decode=True,
        block_size=BLOCK_SIZE,
    )
    request.max_tokens = 128
    scheduler.add_request(request)
    request_id = request.request_id

    # ── Step 1: first chunk ──
    scheduler_output = scheduler.schedule()

    assert request.prompt_token_ids is not None
    assert len(request.prompt_token_ids) == NUM_TOKENS - 1
    assert request.max_tokens == 1
    assert scheduler_output.num_scheduled_tokens[request_id] == BATCH_SIZE
    assert request.num_computed_tokens == BATCH_SIZE

    # Model returns no tokens for intermediate prefill chunk
    intermediate_output = ModelRunnerOutput(
        req_ids=[request.request_id],
        sampled_token_ids=[[]],
    )
    scheduler.update_from_output(scheduler_output, intermediate_output)

    # ── Step 2: remaining chunk ──
    scheduler_output = scheduler.schedule()

    remaining = NUM_TOKENS - 1 - BATCH_SIZE  # 31
    assert scheduler_output.num_scheduled_tokens[request_id] == remaining
    assert request.num_computed_tokens == NUM_TOKENS - 1

    # Prefill complete: model generates 1 decode token
    final_output = create_model_runner_output([request])
    engine_core_outputs = scheduler.update_from_output(scheduler_output, final_output)

    # max_tokens=1 → request finishes with LENGTH
    outputs = engine_core_outputs[0].outputs
    assert len(outputs) == 1
    assert outputs[0].finish_reason == FinishReason.LENGTH


def test_async_load_reserves_blocks_for_inflight():
    """A second async KV-connector load is not admitted if its initial
    allocation would consume blocks reserved for an already in-flight sequence.

    req_a gets a 1-block prefix (full sequence = 4 blocks), reserving 3 more.
    req_b would need a 4-block initial allocation, but only
    (free - req_a's 3-block reservation) = 3 blocks are available to it, so it is
    held back in WAITING (holding no blocks) rather than wedging req_a.
    """
    vllm_config = create_vllm_config()
    BLOCK_SIZE = vllm_config.cache_config.block_size
    scheduler = create_scheduler(vllm_config, num_blocks=8)  # usable = 7

    req_a = create_request(
        request_id=1,
        block_size=BLOCK_SIZE,
        num_tokens=BLOCK_SIZE * 4,
        do_remote_prefill=True,
        num_remote_blocks=1,
    )
    req_b = create_request(
        request_id=2,
        block_size=BLOCK_SIZE,
        num_tokens=BLOCK_SIZE * 5,
        do_remote_prefill=True,
        num_remote_blocks=1,
    )
    scheduler.add_request(req_a)
    scheduler.add_request(req_b)

    # Partial external matches: req_a loads 1 block, req_b loads 4 blocks.
    with patch.object(
        scheduler.connector,
        "get_num_new_matched_tokens",
        side_effect=[(BLOCK_SIZE, True), (BLOCK_SIZE * 4, True)],
    ):
        scheduler.schedule()

    assert req_a.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert req_b.status == RequestStatus.WAITING

    manager = scheduler.kv_cache_manager
    (loaded,) = manager.get_block_ids(req_a.request_id)
    assert len(loaded) == 1
    assert not any(manager.get_block_ids(req_b.request_id))
    assert manager.get_num_free_blocks() == 6


def test_async_loads_both_admitted_when_pool_fits():
    """Sanity: with a pool large enough, the reservation gate admits both async
    loads (it is not over-conservative)."""
    vllm_config = create_vllm_config()
    BLOCK_SIZE = vllm_config.cache_config.block_size
    scheduler = create_scheduler(vllm_config, num_blocks=64)

    reqs = [
        create_request(
            request_id=i,
            block_size=BLOCK_SIZE,
            num_tokens=BLOCK_SIZE * 5,
            do_remote_prefill=True,
            num_remote_blocks=1,
        )
        for i in (1, 2)
    ]
    for req in reqs:
        scheduler.add_request(req)

    with patch.object(
        scheduler.connector,
        "get_num_new_matched_tokens",
        side_effect=[(BLOCK_SIZE, True), (BLOCK_SIZE, True)],
    ):
        scheduler.schedule()

    for req in reqs:
        assert req.status == RequestStatus.WAITING_FOR_REMOTE_KVS


@pytest.mark.parametrize(
    ("num_tokens", "num_hit_tokens", "max_model_len", "num_blocks", "num_spec"),
    [(40, 40, 2048, 4, 3), (2047, 2047, 2048, 129, 3), (232, 224, 240, 16, 16)],
    ids=["room-in-last-block", "full-hit-at-limit", "partial-hit-at-limit"],
)
def test_async_load_admitted_when_decode_step_adds_no_block(
    num_tokens, num_hit_tokens, max_model_len, num_blocks, num_spec
):
    """A load is admitted when its sequence and first spec decode step fit,
    including when the step adds no block (room in the last block, or capped
    at max_model_len)."""
    block_size = 16
    vllm_config = create_vllm_config(
        block_size=block_size,
        max_model_len=max_model_len,
        num_speculative_tokens=num_spec,
    )
    vllm_config.model_config.max_model_len = max_model_len
    scheduler = create_scheduler(vllm_config, num_blocks=num_blocks)
    request = create_request(
        request_id=1,
        block_size=block_size,
        num_tokens=num_tokens,
        do_remote_prefill=True,
        max_tokens=1,
    )
    scheduler.add_request(request)

    with patch.object(
        scheduler.connector,
        "get_num_new_matched_tokens",
        return_value=(num_hit_tokens, True),
    ):
        scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    scheduler.update_from_output(
        scheduler.schedule(),
        create_model_runner_output([], finished_recving={request.request_id}),
    )
    scheduler_output = scheduler.schedule()
    assert scheduler_output.num_scheduled_tokens[request.request_id] > 0
    scheduler.update_from_output(
        scheduler_output, create_model_runner_output([request], use_eos=True)
    )
    assert request.is_finished()


def _run_until_finished(scheduler, reqs, max_steps: int) -> int:
    """Step until all `reqs` finish, landing each load one step after it starts.
    Returns the number of steps with nothing scheduled and no load in flight."""
    loaded: set[str] = set()

    def started_loads() -> set[str]:
        started = {
            req.request_id
            for req in reqs
            if req.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        }
        started -= loaded
        loaded.update(started)
        return started

    num_stalled_steps = 0
    loading = started_loads()
    for _ in range(max_steps):
        if all(req.is_finished() for req in reqs):
            break
        scheduler_output = scheduler.schedule()
        req_ids = list(scheduler_output.num_scheduled_tokens)
        started = started_loads()
        if not req_ids and not loading and not started:
            num_stalled_steps += 1
        sampled_token_ids = [
            [0]
            if scheduler.requests[req_id].num_computed_tokens
            >= scheduler.requests[req_id].num_tokens
            else []
            for req_id in req_ids
        ]
        model_runner_output = ModelRunnerOutput(
            req_ids=req_ids,
            sampled_token_ids=sampled_token_ids,
            kv_connector_output=(
                KVConnectorOutput(finished_recving=loading) if loading else None
            ),
        )
        loading = started
        scheduler.update_from_output(scheduler_output, model_runner_output)
    return num_stalled_steps


def test_async_load_reserves_sliding_window_blocks_for_inflight():
    """A parked load's reservation counts the sliding-window blocks it still
    needs, not its null-padded skipped prefix as held, so later loads can't
    take them and stall every request."""
    block_size = 16
    vllm_config = create_vllm_config(
        block_size=block_size, max_num_batched_tokens=block_size * 16
    )
    scheduler = create_scheduler(
        vllm_config,
        num_blocks=160,
        kv_cache_config=make_kv_cache_config(
            block_size, swa_enabled=True, sw_size=block_size * 2, num_blocks=160
        ),
    )
    reqs = [
        create_request(
            request_id=i,
            block_size=block_size,
            num_tokens=block_size * 80,
            do_remote_prefill=True,
            max_tokens=1,
        )
        for i in (1, 2, 3)
    ]
    for req in reqs:
        scheduler.add_request(req)

    with patch.object(
        scheduler.connector,
        "get_num_new_matched_tokens",
        return_value=(block_size * 64, True),
    ):
        scheduler_output = scheduler.schedule()
        # 16 full-attention blocks, plus the sliding-window cap less the 2
        # window blocks held.
        assert scheduler._parked_reservations[reqs[0]] == 32
        assert [req.status for req in reqs] == [
            RequestStatus.WAITING_FOR_REMOTE_KVS,
            RequestStatus.WAITING,
            RequestStatus.WAITING,
        ]
        scheduler.update_from_output(scheduler_output, EMPTY_MODEL_RUNNER_OUTPUT)
        num_stalled_steps = _run_until_finished(scheduler, reqs, max_steps=30)

    assert num_stalled_steps == 0
    assert all(req.is_finished() for req in reqs)
    scheduler.update_from_output(scheduler.schedule(), EMPTY_MODEL_RUNNER_OUTPUT)
    assert_scheduler_empty(scheduler)


def test_parked_reservation_counts_shared_sliding_window_blocks():
    """Sharing blocks a parked load would recycle raises its reservation: the
    sharer's admission counts the growth and the cache is refreshed."""
    block_size = 16
    vllm_config = create_vllm_config(
        block_size=block_size, max_num_batched_tokens=block_size * 4
    )
    scheduler = create_scheduler(
        vllm_config,
        num_blocks=400,
        kv_cache_config=make_kv_cache_config(
            block_size, swa_enabled=True, sw_size=block_size * 2, num_blocks=400
        ),
    )
    prefix = block_size * 2
    warmup = create_request(
        request_id=1,
        block_size=block_size,
        num_tokens=prefix,
        common_prefix_len=prefix,
        max_tokens=1,
    )
    scheduler.add_request(warmup)
    scheduler.update_from_output(
        scheduler.schedule(), create_model_runner_output([warmup], use_eos=True)
    )
    assert warmup.is_finished()

    # A local prefix hit plus one remote block; `req_a`'s remaining prefill
    # exceeds the sliding-window cap.
    remote_tokens = prefix + block_size

    def matched(request, num_computed_tokens, *_args, **_kwargs):
        if not (request.kv_transfer_params or {}).get("do_remote_prefill"):
            return (0, False)
        external = remote_tokens - num_computed_tokens
        return (external, True) if external > 0 else (0, False)

    req_a, req_b = (
        create_request(
            request_id=request_id,
            block_size=block_size,
            num_tokens=num_tokens,
            common_prefix_len=prefix,
            do_remote_prefill=True,
            max_tokens=1,
        )
        for request_id, num_tokens in (
            (2, remote_tokens + block_size * 16),
            (3, prefix + block_size),
        )
    )
    reserved: list[int] = []
    allocate_slots = scheduler.kv_cache_manager.allocate_slots

    def spy_allocate_slots(*args, **kwargs):
        reserved.append(kwargs.get("reserved_blocks", 0))
        return allocate_slots(*args, **kwargs)

    with patch.object(
        scheduler.connector, "get_num_new_matched_tokens", side_effect=matched
    ):
        scheduler.add_request(req_a)
        scheduler.schedule()
        assert req_a.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        before = scheduler._parked_reservations[req_a]

        scheduler.add_request(req_b)
        with patch.object(
            scheduler.kv_cache_manager,
            "allocate_slots",
            side_effect=spy_allocate_slots,
        ):
            scheduler.schedule()

    assert req_b.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    after = scheduler._parked_reservations[req_a]
    assert after > before
    assert reserved == [after]
    assert after == scheduler._request_remaining_blocks(req_a)
    assert scheduler._parked_reserved_blocks == sum(
        scheduler._parked_reservations.values()
    )


@pytest.mark.parametrize(
    ("swa_enabled", "block_size", "num_spec_tokens", "num_blocks"),
    [(False, 16, 3, 8), (True, 16, 3, 17), (True, 64, 31, 40)],
    ids=["single-group", "multiple-groups", "different-block-sizes"],
)
def test_async_load_reserves_blocks_for_promotion_margin(
    swa_enabled, block_size, num_spec_tokens, num_blocks
):
    """Async loads must leave enough blocks for promotion in every cache group.

    Otherwise two loads can fill the pool and prevent the head from being
    promoted, with nothing running to free blocks and break the deadlock.
    """
    vllm_config = create_vllm_config(
        block_size=block_size,
        num_speculative_tokens=num_spec_tokens,
        disable_hybrid_kv_cache_manager=False,
    )
    hash_block_size = 16
    kv_cache_config = make_kv_cache_config(
        hash_block_size, swa_enabled=swa_enabled, sw_size=4096, num_blocks=num_blocks
    )
    groups = kv_cache_config.kv_cache_groups
    groups[0] = _replace_group_specs(groups[0], block_size=block_size)
    if swa_enabled:
        groups[-1] = _replace_group_specs(
            groups[-1], page_size_padded=uniform_spec(groups[0]).page_size_bytes
        )
    scheduler = create_scheduler(
        vllm_config,
        num_blocks=num_blocks,
        kv_cache_config=kv_cache_config,
        hash_block_size=hash_block_size,
    )

    req_a = create_request(
        request_id=1,
        block_size=hash_block_size,
        num_tokens=block_size * 4,
        do_remote_prefill=True,
        max_tokens=1,
    )
    req_b = create_request(
        request_id=2,
        block_size=hash_block_size,
        num_tokens=block_size * 3,
        do_remote_prefill=True,
        max_tokens=1,
    )
    scheduler.add_request(req_a)
    scheduler.add_request(req_b)

    # Both get a full external hit, so each would hold its whole prompt.
    with patch.object(
        scheduler.connector,
        "get_num_new_matched_tokens",
        side_effect=[(block_size * 4, True), (block_size * 3, True)],
    ):
        scheduler.schedule()

    assert req_a.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert req_b.status == RequestStatus.WAITING
    assert not any(scheduler.kv_cache_manager.get_block_ids(req_b.request_id))

    # req_a's load lands: it must be promotable and actually get scheduled.
    scheduler.update_from_output(
        scheduler.schedule(),
        create_model_runner_output([], finished_recving={req_a.request_id}),
    )
    scheduler_output = scheduler.schedule()
    assert req_a.status == RequestStatus.RUNNING
    assert scheduler_output.num_scheduled_tokens[req_a.request_id] > 0


@pytest.mark.parametrize(
    ("enable_prefix_caching", "mamba_block_size", "num_blocks"),
    [(False, 128, 18), (True, 16, 18)],
    ids=["no_prefix_caching", "prefix_caching"],
)
def test_async_load_does_not_double_reserve_mamba_spec_blocks(
    enable_prefix_caching, mamba_block_size, num_blocks
):
    """Two hybrid loads fit when Mamba's speculative states are counted once."""
    block_size = 16
    num_spec_tokens = 3
    vllm_config = create_vllm_config(
        block_size=mamba_block_size,
        max_model_len=128,
        num_speculative_tokens=num_spec_tokens,
        disable_hybrid_kv_cache_manager=False,
    )
    vllm_config.cache_config.enable_prefix_caching = enable_prefix_caching
    kv_cache_config = make_kv_cache_config(
        block_size,
        mamba_enabled=True,
        num_blocks=num_blocks,
        enable_prefix_caching=enable_prefix_caching,
    )
    groups = kv_cache_config.kv_cache_groups
    groups[-1] = replace(
        _replace_group_specs(groups[-1], block_size=mamba_block_size),
        manager_config=groups[-1].manager_config.replace_params(
            num_speculative_blocks=num_spec_tokens
        ),
    )
    scheduler = create_scheduler(
        vllm_config,
        num_blocks=num_blocks,
        kv_cache_config=kv_cache_config,
        hash_block_size=block_size,
    )
    reqs = [
        create_request(
            request_id=i,
            block_size=block_size,
            num_tokens=num_tokens,
            do_remote_prefill=True,
            max_tokens=1,
        )
        for i, num_tokens in enumerate((64, 48), 1)
    ]
    for req in reqs:
        scheduler.add_request(req)

    with patch.object(
        scheduler.connector,
        "get_num_new_matched_tokens",
        side_effect=[(req.num_tokens, True) for req in reqs],
    ):
        scheduler.schedule()

    assert all(req.status == RequestStatus.WAITING_FOR_REMOTE_KVS for req in reqs)
    scheduler.update_from_output(
        scheduler.schedule(),
        create_model_runner_output(
            [], finished_recving={req.request_id for req in reqs}
        ),
    )
    output = scheduler.schedule()
    for req in reqs:
        assert req.status == RequestStatus.RUNNING
        assert output.num_scheduled_tokens[req.request_id] > 0


def test_deferred_lookup_does_not_block_parked_load():
    """A request with a deferred connector lookup must not strand an async
    load queued behind it.

    req_a's lookup is deferred (connector returns None), so it is parked in
    waiting holding no blocks; req_b is then admitted as an async
    load holding most of the pool. Once req_a's lookup resolves it cannot
    allocate, and the waiting scan stops at it every step. The parked load
    must still be promotable: it lives in the KV-holding queue
    that is drained first, so it runs, finishes, and frees its blocks for
    req_a.
    """
    vllm_config = create_vllm_config()
    BLOCK_SIZE = vllm_config.cache_config.block_size
    scheduler = create_scheduler(vllm_config, num_blocks=8)  # usable = 7

    req_a = create_request(
        request_id=1, block_size=BLOCK_SIZE, num_tokens=BLOCK_SIZE * 4, max_tokens=1
    )
    req_b = create_request(
        request_id=2,
        block_size=BLOCK_SIZE,
        num_tokens=BLOCK_SIZE * 5,
        do_remote_prefill=True,
        max_tokens=1,
    )
    scheduler.add_request(req_a)
    scheduler.add_request(req_b)

    deferrals = [(None, False)]

    def lookup(request, num_computed_tokens):
        if request is req_b:
            return BLOCK_SIZE * 5, True
        return deferrals.pop() if deferrals else (0, False)

    with patch.object(
        scheduler.connector, "get_num_new_matched_tokens", side_effect=lookup
    ):
        # Step 1: req_a's lookup is deferred; req_b is admitted as an async
        # load holding 5 of 7 usable blocks.
        scheduler.schedule()
        assert req_a.status == RequestStatus.WAITING
        assert req_b.status == RequestStatus.WAITING_FOR_REMOTE_KVS

        # req_a's lookup resolves (no hit) while req_b's transfer is in
        # flight; req_a needs 4 blocks but only 2 are free, so the waiting
        # scan stops at it. req_b's transfer then finishes.
        scheduler.update_from_output(
            scheduler.schedule(),
            create_model_runner_output([], finished_recving={req_b.request_id}),
        )

        # req_b must still be reached, promoted, and scheduled despite the
        # scan stopping at req_a.
        scheduler_output = scheduler.schedule()
        assert req_b.status == RequestStatus.RUNNING
        assert scheduler_output.num_scheduled_tokens[req_b.request_id] > 0

        # req_b finishes and frees its blocks; now req_a fits and runs.
        scheduler.update_from_output(
            scheduler_output, create_model_runner_output([req_b])
        )
        scheduler_output = scheduler.schedule()
        assert req_a.status == RequestStatus.RUNNING
        assert scheduler_output.num_scheduled_tokens[req_a.request_id] > 0


@pytest.mark.parametrize("kv_connector", ["NixlConnector", "MooncakeConnector"])
def test_load_covers_every_allocated_sliding_window_block(kv_connector):
    """The blocks that multi-module MTP retains below the window must be loaded
    too: they are allocated, and prefix cached once the load finishes."""
    vllm_config = create_vllm_config(
        kv_connector=kv_connector, disable_hybrid_kv_cache_manager=False
    )
    set_mtp_config(vllm_config, 4)
    kv_cache_config = make_kv_cache_config(
        block_size=16, swa_enabled=True, sw_size=64, num_blocks=1000
    )
    swa_group = kv_cache_config.kv_cache_groups[1]
    swa_group.manager_config = swa_group.manager_config.replace_params(
        extra_retained_tokens=vllm_config.num_reprefillable_tokens
    )
    scheduler = create_scheduler(
        vllm_config, num_blocks=1000, kv_cache_config=kv_cache_config
    )
    # Every alignment of the window with the blocks.
    requests = [
        create_request(request_id=i, num_tokens=128 + i, do_remote_prefill=True)
        for i in range(1, 17)
    ]
    for request in requests:
        assert request.kv_transfer_params is not None
        request.kv_transfer_params |= {
            "remote_num_tokens": (
                request.num_prompt_tokens - vllm_config.num_reprefillable_tokens
            ),
            "remote_bootstrap_addr": "http://my-host:1234",
            "transfer_id": request.request_id,
        }
        scheduler.add_request(request)

    meta: Any = scheduler.schedule().kv_connector_metadata
    reqs_to_recv = meta.reqs_to_recv
    if kv_connector == "MooncakeConnector":
        reqs_to_recv = reqs_to_recv["my-engine-id"]
    for request in requests:
        blocks = scheduler.kv_cache_manager.get_blocks(request.request_id)
        assert (
            list(reqs_to_recv[request.request_id].local_block_ids)
            == blocks.get_unhashed_block_ids_all_groups()
        )


_SWA = SlidingWindowManager.config(sliding_window=128)


@pytest.mark.parametrize(
    "kv_connector,local_attention,prompt_len",
    [
        ("NixlConnector", _SWA, 143),
        ("NixlPushConnector", _SWA, 143),
        ("MooncakeConnector", _SWA, 143),
        ("NixlConnector", _SWA.replace_params(bounded_replay=True), 143),
        (
            "NixlConnector",
            ChunkedLocalAttentionManager.config(attention_chunk_size=128),
            128,
        ),
    ],
)
def test_remote_prefill_retains_recomputed_token_window(
    kv_connector, local_attention, prompt_len
):
    """SWA token 142 needs token 15. Chunk-local token 127 needs the entire chunk."""
    config = create_vllm_config(
        kv_connector=kv_connector, block_size=16, disable_hybrid_kv_cache_manager=False
    )
    cache = make_kv_cache_config(block_size=16, swa_enabled=True)
    cache.kv_cache_groups[1].manager_config = local_attention
    scheduler = create_scheduler(config, kv_cache_config=cache)
    req = create_request(num_tokens=prompt_len, block_size=16, do_remote_prefill=True)
    assert req.kv_transfer_params is not None
    req.kv_transfer_params.update(
        remote_bootstrap_addr="http://my-host:1234", transfer_id=req.request_id
    )
    scheduler.add_request(req)
    scheduler.update_from_output(scheduler.schedule(), EMPTY_MODEL_RUNNER_OUTPUT)
    scheduler.update_from_output(
        scheduler.schedule(),
        create_model_runner_output([], finished_recving={req.request_id}),
    )
    (resumed,) = scheduler.schedule().scheduled_new_reqs
    assert resumed.num_computed_tokens == prompt_len - 1
    assert resumed.block_ids[1][0] != NULL_BLOCK_ID
