# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Lifetime of an external KV claim around the async-evidence liveness bound.

An async external load owns its claim until the transport of every TP rank
has returned, which the scheduler learns from the aggregated
``finished_recving``. Under the repair policy a rank that reports a failed
block while a peer is still inside its GET makes the scheduler defer the
report; when the record does not arrive within
``Scheduler.ASYNC_REPORT_MAX_DEFERRAL_STEPS`` updates the request is failed
closed to the local recompute.

These tests drive the real ``Scheduler`` (plain, ``async_scheduling=False``:
the V1 mode), the real block pool and prefix cache and, for the TP cases,
the real ``KVOutputAggregator``; the connector is a ``Mock`` standing in for
the transport. They keep three transitions apart:

* deadline: the request moves on to its local recompute;
* ownership: the expired claim stays out of the allocator until the
  attempt's own terminal record arrives;
* release: the record releases the claim exactly once, whatever became of
  the request, and a duplicate record changes nothing.

The last two tests pin the V1 policies ``recompute`` and ``fail`` on the flat
per-block channel: a request whose load failed on one rank keeps its blocks
until the slow rank's record.
"""

import logging
from unittest.mock import Mock

import pytest

from tests.v1.core.test_scheduler_repair_budget import make_scheduler
from tests.v1.kv_connector.unit.utils import (
    create_model_runner_output,
    create_request,
)
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import KVConnectorOutput, KVLoadAttestation, KVLoadFailureReport
from vllm.v1.request import Request, RequestStatus

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

BS = 16  # the fixture's block_size
PROMPT = 3072  # tokens of the external hit: the whole prompt
BOUND = Scheduler.ASYNC_REPORT_MAX_DEFERRAL_STEPS
FAILED_BLOCK = 96  # the block the early rank reports as failed
TP = 2


def hit_connector(scheduler: Scheduler, hits: list[tuple[Request, int]]) -> None:
    """A connector Mock answering an async external hit for the listed
    requests and no hit for any other."""
    scheduler.connector = Mock()
    scheduler.connector.get_external_cache_hit_sources.return_value = None
    scheduler.connector.get_loaded_kv_cache_group_ids.return_value = ()

    def matched(req, _):
        tokens = next((tokens for hit, tokens in hits if hit is req), 0)
        return tokens, any(hit is req for hit, _ in hits)

    scheduler.connector.get_num_new_matched_tokens.side_effect = matched
    scheduler.connector.request_finished.return_value = (False, None)
    scheduler.connector.take_events.return_value = ()


def admit_loads(scheduler: Scheduler, requests: list[Request]) -> None:
    """Every request gets a full-prompt async external hit and is admitted
    as a load in one step."""
    hit_connector(scheduler, [(request, PROMPT) for request in requests])
    for request in requests:
        scheduler.add_request(request)
    scheduler.schedule()
    for request in requests:
        assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        (blocks,) = scheduler.kv_cache_manager.get_block_ids(request.request_id)
        assert len(blocks) == PROMPT // BS


def free_blocks(scheduler: Scheduler) -> int:
    return scheduler.kv_cache_manager.block_pool.get_num_free_blocks()


def table(scheduler: Scheduler, request: Request) -> set[int]:
    (blocks,) = scheduler.kv_cache_manager.get_block_ids(request.request_id)
    return set(blocks)


def rank_output(**kv) -> object:
    """One TP rank's connector output for a step that ran no request."""
    output = create_model_runner_output([], use_eos=False)
    output.kv_connector_output = KVConnectorOutput(**kv)
    return output


def aggregated(*per_rank: object) -> object:
    """The scheduler-facing output of one step over the real aggregator."""
    return KVOutputAggregator(TP).aggregate(list(per_rank))


def failure_report(request: Request, failed_block_id: int, generation: int):
    return KVLoadFailureReport(
        request_id=request.request_id,
        failed_block_ids=[failed_block_id],
        token_span=(FAILED_BLOCK * BS, (FAILED_BLOCK + 1) * BS),
        rollback_boundary=FAILED_BLOCK * BS,
        observed_failed_layers=[3],
        healthy_above_span=True,
        restored_extent=PROMPT,
        source_rank=0,
        transfer_generation=generation,
    )


def attestation_for(request: Request, generation: int, rank: int, failed: int):
    loaded = PROMPT // BS - failed
    return KVLoadAttestation(
        request_id=request.request_id,
        expected_objects=PROMPT // BS,
        loaded_objects=loaded,
        failed_objects=failed,
        certification="sha256",
        certified_objects=loaded,
        certification_failures=0,
        terminal=True,
        transfer_generation=generation,
        source_rank=rank,
    )


def early_reports(scheduler: Scheduler, *requests: Request) -> None:
    """Rank 0 reports the failed block of each request (with its
    attestation) in one aggregated output while rank 1 is still inside its
    GETs."""
    reports, attestations = [], []
    for request in requests:
        generation = scheduler._req_transfer_generation[request.request_id]
        (blocks,) = scheduler.kv_cache_manager.get_block_ids(request.request_id)
        reports.append(failure_report(request, blocks[FAILED_BLOCK], generation))
        attestations.append(attestation_for(request, generation, 0, failed=1))
    scheduler.update_from_output(
        scheduler.schedule(),
        aggregated(
            rank_output(load_failure_reports=reports, load_attestations=attestations),
            rank_output(),
        ),
    )
    for request in requests:
        assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS


def early_report(scheduler: Scheduler, request: Request) -> None:
    """Rank 0 reports the failed block (with its attestation) while rank 1
    is still inside its GET."""
    early_reports(scheduler, request)


def pass_the_bound(scheduler: Scheduler, *requests: Request) -> None:
    """BOUND + 1 updates without rank 1's record: every request is failed
    closed to the local recompute and none is scheduled meanwhile."""
    quiet = aggregated(rank_output(), rank_output()).kv_connector_output
    for _ in range(BOUND + 1):
        step_output(scheduler, quiet)
    for request in requests:
        assert request.status == RequestStatus.WAITING
        assert request.num_computed_tokens == 0
        assert request.request_id in scheduler._untrusted_external_reqs


def expire(scheduler: Scheduler, request: Request) -> set[int]:
    """The defect-1 shape; returns the block ids of the request's claim."""
    claim = table(scheduler, request)
    early_report(scheduler, request)
    pass_the_bound(scheduler, request)
    return claim


def late_record(scheduler: Scheduler, request: Request) -> None:
    """Rank 1's GET returns: both ranks report the request finished."""
    step_output(
        scheduler,
        aggregated(
            rank_output(finished_recving={request.request_id}),
            rank_output(finished_recving={request.request_id}),
        ).kv_connector_output,
    )


def test_expired_claim_is_parked_until_the_terminal_record():
    scheduler = make_scheduler(kv_load_failure_policy="repair")
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    free0 = free_blocks(scheduler)
    admit_loads(scheduler, [r1])
    claim = expire(scheduler, r1)

    # Deadline, not release: the claim is still owned by the transport.
    assert free_blocks(scheduler) == free0 - PROMPT // BS
    assert table(scheduler, r1) == set()

    # The local recompute owns the request from zero, on a fresh claim.
    retry = scheduler.schedule()
    assert retry.num_scheduled_tokens == {r1.request_id: PROMPT}
    assert table(scheduler, r1).isdisjoint(claim)
    scheduler.update_from_output(retry, create_model_runner_output([r1], use_eos=False))
    assert r1.status == RequestStatus.RUNNING
    recomputed = table(scheduler, r1)
    assert free_blocks(scheduler) == free0 - 2 * (PROMPT // BS)

    # The slow rank's GET returns at last: the next step carries the record.
    late_record(scheduler, r1)

    assert r1.status == RequestStatus.RUNNING
    assert recomputed <= table(scheduler, r1)
    assert table(scheduler, r1).isdisjoint(claim)
    assert r1.request_id not in scheduler.finished_recving_kv_req_ids
    assert free_blocks(scheduler) == free0 - len(table(scheduler, r1))

    # The same record again: nothing left to settle.
    free = free_blocks(scheduler)
    late_record(scheduler, r1)
    assert r1.status == RequestStatus.RUNNING
    assert table(scheduler, r1).isdisjoint(claim)
    assert free_blocks(scheduler) == free


def test_expired_claim_is_never_published_or_shared():
    scheduler = make_scheduler(kv_load_failure_policy="repair")
    r1 = create_request(request_id=1, num_tokens=PROMPT, common_prefix_len=PROMPT)
    admit_loads(scheduler, [r1])
    claim = expire(scheduler, r1)

    retry = scheduler.schedule()
    scheduler.update_from_output(retry, create_model_runner_output([r1], use_eos=False))
    recomputed = table(scheduler, r1)
    assert recomputed.isdisjoint(claim)

    # An independent request with the same prompt matches only what the
    # local recompute published, never a block of the parked claim.
    hit_connector(scheduler, [])
    r9 = create_request(request_id=9, num_tokens=PROMPT, common_prefix_len=PROMPT)
    scheduler.add_request(r9)
    step_output(scheduler)

    shared = table(scheduler, r9)
    assert r9.status == RequestStatus.RUNNING
    # The lookup stops one block short of the prompt's end.
    assert len(shared & recomputed) == PROMPT // BS - 1
    assert shared.isdisjoint(claim)
    pool = scheduler.kv_cache_manager.block_pool
    assert all(pool.blocks[block_id].block_hash is None for block_id in claim)


def test_late_record_after_the_request_finished_releases_the_claim_once():
    scheduler = make_scheduler(kv_load_failure_policy="repair")
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    free0 = free_blocks(scheduler)
    admit_loads(scheduler, [r1])
    expire(scheduler, r1)

    # The request is aborted while the slow rank is still inside its GET.
    scheduler.finish_requests(r1.request_id, RequestStatus.FINISHED_ABORTED)
    assert r1.request_id not in scheduler.requests
    assert free_blocks(scheduler) == free0 - PROMPT // BS

    scheduler.schedule()
    step = scheduler.schedule()
    output = create_model_runner_output([], use_eos=False)
    output.kv_connector_output = KVConnectorOutput(finished_recving={r1.request_id})
    scheduler.update_from_output(step, output)

    assert r1.request_id not in scheduler.requests
    assert free_blocks(scheduler) == free0

    # Duplicate: nothing is freed twice.
    scheduler.update_from_output(scheduler.schedule(), output)
    assert free_blocks(scheduler) == free0


def test_tp_aggregation_parks_and_releases_the_claim():
    """The same through the real aggregator: rank 0's early report rides one
    aggregated output and both ranks' terminal records ride another."""
    scheduler = make_scheduler(kv_load_failure_policy="repair")
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    free0 = free_blocks(scheduler)
    admit_loads(scheduler, [r1])
    expire(scheduler, r1)
    assert free_blocks(scheduler) == free0 - PROMPT // BS

    retry = scheduler.schedule()
    scheduler.update_from_output(retry, create_model_runner_output([r1], use_eos=False))
    recomputed = table(scheduler, r1)

    output = create_model_runner_output([], use_eos=False)
    output.kv_connector_output = aggregated(
        rank_output(finished_recving={r1.request_id}),
        rank_output(finished_recving={r1.request_id}),
    ).kv_connector_output
    assert output.kv_connector_output.finished_recving == {r1.request_id}

    late_record(scheduler, r1)

    assert r1.status == RequestStatus.RUNNING
    assert recomputed <= table(scheduler, r1)
    assert free_blocks(scheduler) == free0 - len(table(scheduler, r1))
    assert not scheduler.recovery_plans


def test_two_expired_claims_settle_independently():
    scheduler = make_scheduler(kv_load_failure_policy="repair")
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    r2 = create_request(request_id=2, num_tokens=PROMPT)
    free0 = free_blocks(scheduler)
    admit_loads(scheduler, [r1, r2])
    assert table(scheduler, r1).isdisjoint(table(scheduler, r2))

    early_reports(scheduler, r1, r2)
    pass_the_bound(scheduler, r1, r2)
    assert free_blocks(scheduler) == free0 - 2 * (PROMPT // BS)

    # Rank 1 returns for r1 only: r1's claim is released while both
    # requests start their local recompute on fresh blocks (r2 as a chunk
    # of the remaining step budget); r2's claim is still parked.
    late_record(scheduler, r1)
    assert r1.status == RequestStatus.RUNNING
    assert r2.status == RequestStatus.RUNNING
    held = len(table(scheduler, r1)) + len(table(scheduler, r2))
    assert free_blocks(scheduler) == free0 - PROMPT // BS - held

    late_record(scheduler, r2)
    assert free_blocks(scheduler) == free0 - len(table(scheduler, r1)) - len(
        table(scheduler, r2)
    )


@pytest.mark.parametrize("policy", ["fail", "recompute", "repair"])
def test_abort_during_the_transport_write_holds_the_blocks(policy):
    """A request aborted while its GET runs keeps its claim until the record,
    in every policy."""
    scheduler = make_scheduler(kv_load_failure_policy=policy)
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    free0 = free_blocks(scheduler)
    admit_loads(scheduler, [r1])

    scheduler.finish_requests(r1.request_id, RequestStatus.FINISHED_ABORTED)
    assert r1.request_id in scheduler._aborted_kv_loads
    assert free_blocks(scheduler) == free0 - PROMPT // BS

    scheduler.schedule()
    step = scheduler.schedule()
    output = create_model_runner_output([], use_eos=False)
    output.kv_connector_output = KVConnectorOutput(finished_recving={r1.request_id})
    scheduler.update_from_output(step, output)

    assert free_blocks(scheduler) == free0
    assert not scheduler._aborted_kv_loads


@pytest.mark.parametrize("policy", ["recompute", "fail"])
def test_flat_channel_failure_waits_for_the_slow_rank(policy):
    """V1 policies on the per-block channel: the failed block is known on
    rank 0 long before rank 1's GET returns; the claim is held throughout."""
    scheduler = make_scheduler(kv_load_failure_policy=policy)
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    free0 = free_blocks(scheduler)
    admit_loads(scheduler, [r1])
    (blocks,) = scheduler.kv_cache_manager.get_block_ids(r1.request_id)

    # Rank 0's GET failed one block; rank 1 is still inside its GET.
    step_output(
        scheduler,
        aggregated(
            rank_output(invalid_block_ids={blocks[FAILED_BLOCK]}), rank_output()
        ).kv_connector_output,
    )

    quiet = aggregated(rank_output(), rank_output()).kv_connector_output
    for _ in range(4 * BOUND):
        step_output(scheduler, quiet)
    if policy == "fail":
        assert r1.status == RequestStatus.FINISHED_ERROR
        assert r1.request_id in scheduler._aborted_kv_loads
    else:
        assert r1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert r1.request_id in scheduler.failed_recving_kv_req_ids
        assert r1.num_computed_tokens == FAILED_BLOCK * BS
    assert free_blocks(scheduler) == free0 - PROMPT // BS

    # Rank 1's GET returns. fail: the request is gone and its claim is
    # released. recompute: the next step promotes the request with its
    # valid prefix; the rest is recomputed on the blocks it still owns.
    late_record(scheduler, r1)
    if policy == "fail":
        assert r1.request_id not in scheduler.requests
        assert free_blocks(scheduler) == free0
    else:
        assert r1.request_id in scheduler.finished_recving_kv_req_ids
        step_output(scheduler)
        assert r1.status == RequestStatus.RUNNING
        assert set(blocks[:FAILED_BLOCK]) <= table(scheduler, r1)
        assert r1.num_computed_tokens == PROMPT
        assert len(table(scheduler, r1)) == PROMPT // BS
        assert free_blocks(scheduler) == free0 - PROMPT // BS


def step_output(scheduler: Scheduler, connector_output=None) -> object:
    """Advance one step: schedule, then answer with an output that covers
    exactly the requests the step scheduled and carries `connector_output`."""
    step = scheduler.schedule()
    ran = [
        scheduler.requests[req_id]
        for req_id in step.num_scheduled_tokens
        if req_id in scheduler.requests
    ]
    output = create_model_runner_output(ran, use_eos=False)
    if connector_output is not None:
        output.kv_connector_output = connector_output
    scheduler.update_from_output(step, output)
    return output


def test_late_evidence_of_a_failed_closed_attempt_is_absorbed(caplog):
    """Rank 1's GET returns long after the bound failed the attempt closed.
    Its report and attestation carry the attempt's generation, but the
    attempt's outcome is already decided: judging them again refused the
    request a second time, over the blocks of its local recompute."""
    scheduler = make_scheduler(kv_load_failure_policy="repair")
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    admit_loads(scheduler, [r1])
    (claim,) = scheduler.kv_cache_manager.get_block_ids(r1.request_id)
    early_reports(scheduler, r1)
    pass_the_bound(scheduler, r1)
    generation = scheduler._req_transfer_generation[r1.request_id]
    late = rank_output(
        finished_recving={r1.request_id},
        load_failure_reports=[failure_report(r1, claim[FAILED_BLOCK], generation)],
        load_attestations=[attestation_for(r1, generation, 1, failed=1)],
    )
    refusals = caplog.text.count("KV repair refused")  # the bound's own

    def deliver():
        output = create_model_runner_output([r1], use_eos=False)
        output.kv_connector_output = aggregated(
            rank_output(finished_recving={r1.request_id}), late
        ).kv_connector_output
        scheduler.update_from_output(scheduler.schedule(), output)

    # The local recompute's first step; the slow rank's record and
    # evidence ride the same step's output.
    with caplog.at_level(logging.INFO, logger="vllm.v1.core.sched.scheduler"):
        deliver()

    assert caplog.text.count("KV repair refused") == refusals
    assert "already failed closed" in caplog.text
    assert r1.status == RequestStatus.RUNNING
    assert r1.num_computed_tokens == PROMPT
    assert not scheduler.recovery_plans
    assert table(scheduler, r1).isdisjoint(claim)
    assert not scheduler._parked_async_claims

    # Re-delivered in a later step: still nothing to judge.
    deliver()

    assert caplog.text.count("KV repair refused") == refusals
    assert r1.status == RequestStatus.RUNNING
    assert r1.num_computed_tokens == PROMPT + 1
    assert not scheduler.recovery_plans


def test_no_new_async_load_starts_while_a_claim_is_parked(caplog):
    """Until the transport's terminal record releases a parked claim, a
    request with a store hit is computed locally instead of being handed a
    new claim: retained memory stops growing at the first parked claim, and
    healthy requests keep running."""
    scheduler = make_scheduler(kv_load_failure_policy="repair")
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    free0 = free_blocks(scheduler)
    admit_loads(scheduler, [r1])
    early_reports(scheduler, r1)
    pass_the_bound(scheduler, r1)

    # A new store hit while r1's claim is parked.
    r2 = create_request(request_id=2, num_tokens=PROMPT)
    hit_connector(scheduler, [(r2, PROMPT)])
    scheduler.add_request(r2)
    with caplog.at_level(logging.ERROR, logger="vllm.v1.core.sched.scheduler"):
        for _ in range(6):
            step_output(scheduler)

    assert r2.status == RequestStatus.RUNNING
    assert r2.request_id not in scheduler._req_transfer_generation
    assert r2.num_computed_tokens > PROMPT
    assert r1.status == RequestStatus.RUNNING
    assert "Holding new async KV loads" in caplog.text
    held = len(table(scheduler, r1)) + len(table(scheduler, r2))
    assert free_blocks(scheduler) == free0 - PROMPT // BS - held

    # The record releases the claim: a new hit is loaded again.
    late_record(scheduler, r1)
    assert not scheduler._parked_async_claims
    r3 = create_request(request_id=3, num_tokens=PROMPT)
    hit_connector(scheduler, [(r3, PROMPT)])
    scheduler.add_request(r3)
    step_output(scheduler)

    assert r3.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert r3.request_id in scheduler._req_transfer_generation
    assert not scheduler._async_loads_held
