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
import time
from unittest.mock import Mock

import pytest

from tests.v1.core.test_scheduler_repair_budget import (
    _terminal_attestation,
    make_scheduler,
)
from tests.v1.kv_connector.unit.utils import (
    create_model_runner_output,
    create_request,
)
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.v1.core.sched.output import SchedulerOutput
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
    recorded = getattr(scheduler, "_test_recorded_generations", None)
    if recorded is None:
        recorded = {}
        scheduler._test_recorded_generations = recorded
    scheduler.connector = Mock()
    scheduler.connector.supports_attempt_terminal_identity = True

    def record_generation(request, generation):
        recorded[request.request_id] = generation

    scheduler.connector.note_transfer_attempt.side_effect = record_generation
    scheduler.connector.get_external_cache_hit_sources.return_value = None
    scheduler.connector.get_loaded_kv_cache_group_ids_for_prefix.return_value = ()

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
    closed to the local recompute and none is scheduled meanwhile. The
    wall-clock floor is moved past its deadline so these fast synthetic
    steps exercise the documented expiry."""
    quiet = aggregated(rank_output(), rank_output()).kv_connector_output
    stale = time.monotonic() - scheduler.ASYNC_REPORT_MAX_DEFERRAL_SECONDS - 1.0
    for request in requests:
        scheduler._req_async_report_deferred_since[request.request_id] = stale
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


def late_record(
    scheduler: Scheduler, request: Request, generation: int | None = None
) -> None:
    """Rank 1's GET returns: both ranks report the request finished.

    The generation is the attempt identity the connector captured at
    dispatch (`note_transfer_attempt`); pass it explicitly to deliver a
    retired attempt's record."""
    if generation is None:
        generation = getattr(scheduler, "_test_recorded_generations", {}).get(
            request.request_id
        )
    kv = {"finished_recving": {request.request_id}}
    if generation is not None:
        kv["finished_recving_generations"] = {request.request_id: generation}
    step_output(
        scheduler,
        aggregated(
            rank_output(**kv),
            rank_output(**kv),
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
    generation = scheduler._req_transfer_generation[r1.request_id]
    expire(scheduler, r1)

    # The request is aborted while the slow rank is still inside its GET.
    scheduler.finish_requests(r1.request_id, RequestStatus.FINISHED_ABORTED)
    assert r1.request_id not in scheduler.requests
    assert free_blocks(scheduler) == free0 - PROMPT // BS

    scheduler.schedule()
    step = scheduler.schedule()
    output = create_model_runner_output([], use_eos=False)
    output.kv_connector_output = KVConnectorOutput(
        finished_recving={r1.request_id},
        finished_recving_generations={r1.request_id: generation},
    )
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
    generation = scheduler._req_transfer_generation[r1.request_id]

    scheduler.finish_requests(r1.request_id, RequestStatus.FINISHED_ABORTED)
    assert r1.request_id in scheduler._aborted_kv_loads
    assert free_blocks(scheduler) == free0 - PROMPT // BS

    scheduler.schedule()
    step = scheduler.schedule()
    output = create_model_runner_output([], use_eos=False)
    output.kv_connector_output = KVConnectorOutput(
        finished_recving={r1.request_id},
        finished_recving_generations={r1.request_id: generation},
    )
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
        finished_recving_generations={r1.request_id: generation},
        load_failure_reports=[failure_report(r1, claim[FAILED_BLOCK], generation)],
        load_attestations=[attestation_for(r1, generation, 1, failed=1)],
    )
    refusals = caplog.text.count("KV repair refused")  # the bound's own

    def deliver():
        output = create_model_runner_output([r1], use_eos=False)
        output.kv_connector_output = aggregated(
            rank_output(
                finished_recving={r1.request_id},
                finished_recving_generations={r1.request_id: generation},
            ),
            late,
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


def non_terminal(request: Request, generation: int, rank: int, failed: int):
    """A rank's statement that its receive failed while it cannot say that
    no read of the attempt is still in flight."""
    loaded = PROMPT // BS - failed
    return KVLoadAttestation(
        request_id=request.request_id,
        expected_objects=PROMPT // BS,
        loaded_objects=loaded,
        failed_objects=failed,
        certification="sha256",
        certified_objects=loaded,
        certification_failures=0,
        terminal=False,
        transfer_generation=generation,
        source_rank=rank,
    )


def healthy(request: Request, generation: int, rank: int):
    return attestation_for(request, generation, rank, failed=0)


def parked_blocks(scheduler: Scheduler) -> set[int]:
    return {
        block.block_id
        for claim in scheduler._parked_async_claims.values()
        for block in claim.blocks
    }


@pytest.mark.parametrize("order", ["same_step", "uncertain_first", "uncertain_last"])
@pytest.mark.parametrize("policy", ["fail", "recompute", "repair"])
def test_non_terminal_receive_quarantines_the_claim_permanently(policy, order, caplog):
    """Rank A's GET failed with its transport writer's state unknown: it
    attests non-terminal and reports no record. Rank B's GET succeeded.
    Whatever the order, the claim is parked for the engine's life, released
    by no later record, and the request gets its policy's disposition on a
    fresh start."""
    scheduler = make_scheduler(kv_load_failure_policy=policy)
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    free0 = free_blocks(scheduler)
    admit_loads(scheduler, [r1])
    (claim,) = scheduler.kv_cache_manager.get_block_ids(r1.request_id)
    generation = scheduler._req_transfer_generation[r1.request_id]
    uncertain = rank_output(
        invalid_block_ids={claim[FAILED_BLOCK]},
        load_attestations=[non_terminal(r1, generation, 0, failed=1)],
    )
    peer = rank_output(
        finished_recving={r1.request_id},
        finished_recving_generations={r1.request_id: generation},
        load_attestations=[healthy(r1, generation, 1)],
    )

    with caplog.at_level(logging.WARNING, logger="vllm.v1.core.sched.scheduler"):
        if order == "same_step":
            scheduler.update_from_output(
                scheduler.schedule(), aggregated(uncertain, peer)
            )
        elif order == "uncertain_first":
            scheduler.update_from_output(
                scheduler.schedule(), aggregated(uncertain, rank_output())
            )
            step_output(scheduler, aggregated(rank_output(), peer).kv_connector_output)
        else:
            step_output(scheduler, aggregated(rank_output(), peer).kv_connector_output)
            # One rank's record is not the terminal record.
            assert r1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
            assert free_blocks(scheduler) == free0 - PROMPT // BS
            scheduler.update_from_output(
                scheduler.schedule(), aggregated(uncertain, rank_output())
            )

    assert len(scheduler._parked_async_claims) == 1, "the claim was not quarantined"
    (parked,) = scheduler._parked_async_claims.values()
    assert parked.permanent
    assert {block.block_id for block in parked.blocks} == set(claim)
    live = len(table(scheduler, r1)) if r1.request_id in scheduler.requests else 0
    assert free_blocks(scheduler) == free0 - PROMPT // BS - live
    assert "divergent" not in caplog.text
    assert "unknown transport writer state" in caplog.text
    assert not scheduler.recovery_plans
    pool = scheduler.kv_cache_manager.block_pool
    assert all(pool.blocks[block_id].block_hash is None for block_id in claim)

    if policy == "fail":
        assert r1.status == RequestStatus.FINISHED_ERROR
        assert r1.request_id not in scheduler.requests
    else:
        step_output(scheduler)
        assert r1.status == RequestStatus.RUNNING
        assert table(scheduler, r1).isdisjoint(claim)
        assert r1.request_id in scheduler._untrusted_external_reqs

    # A later record of the request -- rank A's GET returning is exactly
    # what nobody can promise -- releases nothing.
    held = len(table(scheduler, r1)) if r1.request_id in scheduler.requests else 0
    free = free_blocks(scheduler)
    step_output(scheduler, KVConnectorOutput(finished_recving={r1.request_id}))
    assert parked_blocks(scheduler) == set(claim)
    grown = (
        len(table(scheduler, r1)) - held if r1.request_id in scheduler.requests else 0
    )
    assert free_blocks(scheduler) == free - grown


def test_a_running_request_keeps_its_blocks_and_progress_across_a_quarantine():
    """The request that owns other blocks is untouched by the quarantine of
    a neighbour: same blocks, same hashes, one token per step."""
    scheduler = make_scheduler(kv_load_failure_policy="repair")
    r0 = create_request(request_id=0, num_tokens=PROMPT, max_tokens=64)
    hit_connector(scheduler, [])
    scheduler.add_request(r0)
    step_output(scheduler)  # r0's prefill
    before = table(scheduler, r0)
    pool = scheduler.kv_cache_manager.block_pool
    hashes = {block_id: pool.blocks[block_id].block_hash for block_id in before}

    r1 = create_request(request_id=1, num_tokens=PROMPT)
    hit_connector(scheduler, [(r1, PROMPT)])
    scheduler.add_request(r1)
    step_output(scheduler)  # r1 admitted as a load
    assert r1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    (claim,) = scheduler.kv_cache_manager.get_block_ids(r1.request_id)
    generation = scheduler._req_transfer_generation[r1.request_id]

    expected = r0.num_computed_tokens
    for step_no in range(6):
        kv = rank_output()
        if step_no == 0:
            kv = rank_output(
                invalid_block_ids={claim[FAILED_BLOCK]},
                load_attestations=[non_terminal(r1, generation, 0, failed=1)],
            )
        step_output(scheduler, aggregated(kv, rank_output()).kv_connector_output)
        expected += 1
        assert r0.status == RequestStatus.RUNNING
        assert r0.num_computed_tokens == expected
        assert not (table(scheduler, r0) & set(claim))
    assert before <= table(scheduler, r0)
    assert all(
        pool.blocks[block_id].block_hash == hash_ for block_id, hash_ in hashes.items()
    )


def test_duplicate_or_stale_non_terminal_statements_are_idempotent():
    scheduler = make_scheduler(kv_load_failure_policy="fail")
    r3 = create_request(request_id=3, num_tokens=PROMPT)
    hit_connector(scheduler, [])
    scheduler.add_request(r3)
    step_output(scheduler)  # r3's prefill, no store hit
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    hit_connector(scheduler, [(r1, PROMPT)])
    scheduler.add_request(r1)
    step_output(scheduler)  # r1 admitted as a load
    generation = scheduler._req_transfer_generation[r1.request_id]
    statement = non_terminal(r1, generation, 0, failed=1)
    step_output(
        scheduler,
        aggregated(
            rank_output(load_attestations=[statement]), rank_output()
        ).kv_connector_output,
    )
    assert len(scheduler._parked_async_claims) == 1, "the claim was not quarantined"
    (parked,) = scheduler._parked_async_claims.values()
    free = free_blocks(scheduler)

    def say(*attestations):
        step_output(
            scheduler,
            aggregated(
                rank_output(load_attestations=list(attestations)), rank_output()
            ).kv_connector_output,
        )

    say(statement)  # the same statement again
    say(statement)
    say(non_terminal(r1, generation - 1, 0, failed=1))  # a stale generation
    say(non_terminal(r3, generation, 0, failed=1))  # a request without such an attempt

    assert len(scheduler._parked_async_claims) == 1
    assert scheduler._parked_async_claims[r1.request_id] is parked
    assert free_blocks(scheduler) == free
    assert r3.status == RequestStatus.RUNNING
    assert r3.request_id not in scheduler._parked_async_claims


def test_no_allocation_ever_receives_a_quarantined_block():
    """Drain the whole block pool through the allocator three times after a
    quarantine: every other block is handed out, never a quarantined one."""
    scheduler = make_scheduler(kv_load_failure_policy="fail")
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    admit_loads(scheduler, [r1])
    (claim,) = scheduler.kv_cache_manager.get_block_ids(r1.request_id)
    generation = scheduler._req_transfer_generation[r1.request_id]
    step_output(
        scheduler,
        aggregated(
            rank_output(load_attestations=[non_terminal(r1, generation, 0, failed=1)]),
            rank_output(),
        ).kv_connector_output,
    )
    assert r1.request_id not in scheduler.requests

    seen = set()
    pool = scheduler.kv_cache_manager.block_pool
    for round_no in range(3):
        holders = []
        for i in range(64):
            request = create_request(
                request_id=1000 * round_no + 100 + i, num_tokens=PROMPT, max_tokens=1
            )
            blocks = scheduler.kv_cache_manager.allocate_slots(
                request, request.num_tokens
            )
            if blocks is None:
                break  # the pool is exhausted
            holders.append(request)
            (ids,) = blocks.get_block_ids()
            seen |= set(ids)
        # The pool was drained (the watermark may hold back the last blocks).
        assert len(holders) >= 40
        for request in holders:
            scheduler.kv_cache_manager.free(request)
    assert seen.isdisjoint(claim)
    assert len(seen) >= 0.85 * (pool.num_gpu_blocks - PROMPT // BS)


@pytest.mark.parametrize("policy", ["fail", "recompute", "repair"])
def test_aborted_load_with_an_unknown_writer_is_quarantined_and_forgotten(policy):
    scheduler = make_scheduler(kv_load_failure_policy=policy)
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    free0 = free_blocks(scheduler)
    admit_loads(scheduler, [r1])
    (claim,) = scheduler.kv_cache_manager.get_block_ids(r1.request_id)
    generation = scheduler._req_transfer_generation[r1.request_id]
    scheduler.finish_requests(r1.request_id, RequestStatus.FINISHED_ABORTED)
    assert r1.request_id in scheduler._aborted_kv_loads

    step_output(
        scheduler,
        aggregated(
            rank_output(load_attestations=[non_terminal(r1, generation, 0, failed=1)]),
            rank_output(),
        ).kv_connector_output,
    )

    # The request was waiting for a record that will never come: it is
    # forgotten and its claim stays quarantined.
    assert r1.request_id not in scheduler.requests
    assert not scheduler._aborted_kv_loads
    assert parked_blocks(scheduler) == set(claim)
    assert all(claim_.permanent for claim_ in scheduler._parked_async_claims.values())
    assert free_blocks(scheduler) == free0 - PROMPT // BS
    step_output(scheduler, KVConnectorOutput(finished_recving={r1.request_id}))
    assert free_blocks(scheduler) == free0 - PROMPT // BS
    assert parked_blocks(scheduler) == set(claim)


def test_quarantine_retains_only_the_external_blocks():
    """A local prefix hit is never written by the transport: it goes back to
    the prefix cache at once and stays matchable; only the external blocks
    are quarantined."""
    scheduler = make_scheduler(kv_load_failure_policy="recompute")
    free0 = free_blocks(scheduler)
    r0 = create_request(
        request_id=0, num_tokens=1536, common_prefix_len=1536, max_tokens=1
    )
    hit_connector(scheduler, [])
    scheduler.add_request(r0)
    step_output(scheduler)  # r0's prefill; it finishes and leaves its blocks cached
    assert free_blocks(scheduler) == free0

    r1 = create_request(request_id=1, num_tokens=3088, common_prefix_len=1536)
    hit_connector(scheduler, [(r1, 1536)])
    scheduler.add_request(r1)
    step_output(scheduler)  # 1536 local + 1536 external tokens
    assert r1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    (blocks,) = scheduler.kv_cache_manager.get_block_ids(r1.request_id)
    assert len(blocks) == 192
    generation = scheduler._req_transfer_generation[r1.request_id]

    step_output(
        scheduler,
        aggregated(
            rank_output(load_attestations=[non_terminal(r1, generation, 0, failed=1)]),
            rank_output(),
        ).kv_connector_output,
    )

    assert parked_blocks(scheduler) == set(blocks[96:])
    assert free_blocks(scheduler) == free0 - 96
    hit_connector(scheduler, [])
    r2 = create_request(
        request_id=2, num_tokens=1536, common_prefix_len=1536, max_tokens=8
    )
    scheduler.add_request(r2)
    step_output(scheduler)
    assert set(blocks[:95]) <= table(scheduler, r2)
    assert table(scheduler, r2).isdisjoint(blocks[96:])


def test_new_async_loads_stay_held_after_a_quarantine():
    scheduler = make_scheduler(kv_load_failure_policy="repair")
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    admit_loads(scheduler, [r1])
    generation = scheduler._req_transfer_generation[r1.request_id]
    step_output(
        scheduler,
        aggregated(
            rank_output(load_attestations=[non_terminal(r1, generation, 0, failed=1)]),
            rank_output(),
        ).kv_connector_output,
    )
    step_output(scheduler)  # r1's local recompute

    r2 = create_request(request_id=2, num_tokens=PROMPT)
    hit_connector(scheduler, [(r2, PROMPT)])
    scheduler.add_request(r2)
    step_output(scheduler)  # r1 decodes
    step_output(scheduler)  # r2 admitted, locally

    assert r2.status == RequestStatus.RUNNING
    assert r2.request_id not in scheduler._req_transfer_generation
    step_output(scheduler, KVConnectorOutput(finished_recving={r1.request_id}))
    r3 = create_request(request_id=3, num_tokens=PROMPT)
    hit_connector(scheduler, [(r3, PROMPT)])
    scheduler.add_request(r3)
    step_output(scheduler)
    assert r3.status == RequestStatus.RUNNING
    assert r3.request_id not in scheduler._req_transfer_generation
    assert scheduler._async_loads_held


def test_a_bound_parked_claim_becomes_permanent_on_a_non_terminal_statement():
    scheduler = make_scheduler(kv_load_failure_policy="repair")
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    admit_loads(scheduler, [r1])
    early_reports(scheduler, r1)
    pass_the_bound(scheduler, r1)
    generation = scheduler._req_transfer_generation[r1.request_id]
    assert not scheduler._parked_async_claims[r1.request_id].permanent
    step_output(scheduler)  # r1's local recompute

    step_output(
        scheduler,
        aggregated(
            rank_output(load_attestations=[non_terminal(r1, generation, 0, failed=1)]),
            rank_output(),
        ).kv_connector_output,
    )

    assert scheduler._parked_async_claims[r1.request_id].permanent
    assert r1.status == RequestStatus.RUNNING
    assert r1.num_computed_tokens == PROMPT + 1


def test_quarantine_clears_the_deferral_epoch_timestamp():
    """A non-terminal receive statement quarantines the claim and drops
    the deferred-report epoch state, including the wall-clock timestamp."""
    scheduler = make_scheduler(kv_load_failure_policy="repair")
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    admit_loads(scheduler, [r1])
    early_report(scheduler, r1)
    assert r1.request_id in scheduler._req_async_report_deferred_since
    generation = scheduler._req_transfer_generation[r1.request_id]
    scheduler.update_from_output(
        scheduler.schedule(),
        aggregated(
            rank_output(load_attestations=[non_terminal(r1, generation, 0, failed=1)]),
            rank_output(),
        ),
    )
    assert r1.request_id in scheduler._parked_async_claims
    assert r1.request_id not in scheduler._req_pending_async_reports
    assert r1.request_id not in scheduler._req_async_report_deferrals
    assert r1.request_id not in scheduler._req_async_report_deferred_since


class _ManagerApiOnly:
    """A KVCacheManager facade that fails on the private ``block_pool``.

    The scheduler owns a manager, not the pool behind it. Releasing parked
    async-claim blocks must go through the manager's public API (the same
    interface the Rust-backed manager exposes), not through its internals.
    """

    def __init__(self, manager) -> None:
        self._manager = manager
        self.free_block_calls: list[list[int]] = []

    def free_blocks(self, blocks):
        blocks = list(blocks)
        self.free_block_calls.append([block.block_id for block in blocks])
        return self._manager.free_blocks(blocks)

    def __getattr__(self, name: str):
        if name == "block_pool":
            raise AssertionError(
                "scheduler reached directly into KVCacheManager.block_pool"
            )
        return getattr(self._manager, name)


def test_parked_claim_release_uses_only_the_manager_api():
    scheduler = make_scheduler(kv_load_failure_policy="repair")
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    free0 = scheduler.kv_cache_manager.get_num_free_blocks()
    admit_loads(scheduler, [r1])
    scheduler.kv_cache_manager = _ManagerApiOnly(scheduler.kv_cache_manager)

    claim = expire(scheduler, r1)
    assert scheduler.kv_cache_manager.free_block_calls == []
    assert scheduler.kv_cache_manager.get_num_free_blocks() == free0 - PROMPT // BS
    assert table(scheduler, r1) == set()

    parked = scheduler._parked_async_claims[r1.request_id].blocks
    parked_order = [block.block_id for block in parked]
    retry = scheduler.schedule()
    scheduler.update_from_output(retry, create_model_runner_output([r1], use_eos=False))
    recomputed = table(scheduler, r1)
    assert recomputed.isdisjoint(claim)

    late_record(scheduler, r1)

    assert r1.status == RequestStatus.RUNNING
    assert recomputed <= table(scheduler, r1)
    assert scheduler.kv_cache_manager.get_num_free_blocks() == free0 - len(
        table(scheduler, r1)
    )
    assert scheduler.kv_cache_manager.free_block_calls == [list(reversed(parked_order))]
    assert not scheduler._parked_async_claims


def test_released_partial_claim_uses_only_the_manager_api():
    scheduler = make_scheduler(kv_load_failure_policy="recompute")
    r0 = create_request(
        request_id=0, num_tokens=1536, common_prefix_len=1536, max_tokens=1
    )
    hit_connector(scheduler, [])
    scheduler.add_request(r0)
    step_output(scheduler)  # r0's prefill is published to the prefix cache

    r1 = create_request(request_id=1, num_tokens=3088, common_prefix_len=1536)
    hit_connector(scheduler, [(r1, 1536)])
    scheduler.add_request(r1)
    step_output(scheduler)  # 1536 local + 1536 external tokens
    assert r1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    generation = scheduler._req_transfer_generation[r1.request_id]

    scheduler.kv_cache_manager = _ManagerApiOnly(scheduler.kv_cache_manager)
    step_output(
        scheduler,
        aggregated(
            rank_output(load_attestations=[non_terminal(r1, generation, 0, failed=1)]),
            rank_output(),
        ).kv_connector_output,
    )

    assert len(scheduler._parked_async_claims) == 1
    assert scheduler._parked_async_claims[r1.request_id].permanent


def test_parking_a_re_admitted_request_keeps_the_first_claim():
    scheduler = make_scheduler(kv_load_failure_policy="repair")
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    admit_loads(scheduler, [r1])
    claim = expire(scheduler, r1)
    retry = scheduler.schedule()
    scheduler.update_from_output(retry, create_model_runner_output([r1], use_eos=False))
    recomputed = table(scheduler, r1)
    assert recomputed.isdisjoint(claim)

    scheduler.kv_cache_manager = _ManagerApiOnly(scheduler.kv_cache_manager)
    free_before = scheduler.kv_cache_manager.get_num_free_blocks()
    returned = scheduler._park_async_claim(r1)

    assert {block.block_id for block in returned} == claim
    parked = scheduler._parked_async_claims[r1.request_id].blocks
    assert {block.block_id for block in parked} == claim
    assert scheduler.kv_cache_manager.get_num_free_blocks() == free_before + len(
        recomputed
    )


LOCAL_TOKENS = 1536
MIXED_TOKENS = 3088
MIXED_BLOCKS = 192
EXTERNAL_START = 96


def block_refs(scheduler: Scheduler) -> dict[int, int]:
    pool = scheduler.kv_cache_manager.block_pool
    return {block.block_id: block.ref_cnt for block in pool.blocks}


def deliver_ranks(scheduler: Scheduler, *rank_kwargs: dict) -> None:
    outputs = [rank_output(**kwargs) for kwargs in rank_kwargs]
    step_output(scheduler, aggregated(*outputs).kv_connector_output)


def deliver_terminal(scheduler: Scheduler, req_id: str, generation: int) -> None:
    kv = {
        "finished_recving": {req_id},
        "finished_recving_generations": {req_id: generation},
    }
    deliver_ranks(scheduler, kv, kv)


def mixed_async_hit(
    scheduler: Scheduler,
) -> tuple[Request, list[int], int]:
    r0 = create_request(
        request_id=0,
        num_tokens=LOCAL_TOKENS,
        common_prefix_len=LOCAL_TOKENS,
        max_tokens=1,
    )
    hit_connector(scheduler, [])
    scheduler.add_request(r0)
    step_output(scheduler)
    r1 = create_request(
        request_id=1,
        num_tokens=MIXED_TOKENS,
        common_prefix_len=LOCAL_TOKENS,
    )
    hit_connector(scheduler, [(r1, LOCAL_TOKENS)])
    scheduler.add_request(r1)
    step_output(scheduler)
    assert r1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    (blocks,) = scheduler.kv_cache_manager.get_block_ids(r1.request_id)
    assert len(blocks) == MIXED_BLOCKS
    assert scheduler._req_transfer_claim[r1.request_id] == LOCAL_TOKENS
    assert scheduler._req_transfer_claim_extent[r1.request_id] == 2 * LOCAL_TOKENS
    return r1, list(blocks), scheduler._req_transfer_generation[r1.request_id]


def retired_then_current_attempt(
    scheduler: Scheduler,
) -> tuple[Request, int, int]:
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    admit_loads(scheduler, [r1])
    g1 = scheduler._req_transfer_generation[r1.request_id]
    scheduler.finish_requests(r1.request_id, RequestStatus.FINISHED_ABORTED)
    deliver_terminal(scheduler, r1.request_id, g1)
    assert r1.request_id not in scheduler.requests
    r2 = create_request(request_id=1, num_tokens=PROMPT)
    admit_loads(scheduler, [r2])
    g2 = scheduler._req_transfer_generation[r2.request_id]
    assert g2 > g1
    return r2, g1, g2


@pytest.mark.parametrize("policy", ["fail", "recompute", "repair"])
def test_abort_after_mixed_hit_quarantines_only_the_external_extent(policy):
    scheduler = make_scheduler(kv_load_failure_policy=policy)
    r1, blocks, generation = mixed_async_hit(scheduler)
    free_before = free_blocks(scheduler)
    assert all(block_refs(scheduler)[bid] == 1 for bid in blocks)
    scheduler.finish_requests(r1.request_id, RequestStatus.FINISHED_ABORTED)
    assert r1.status == RequestStatus.FINISHED_ABORTED
    assert r1.request_id in scheduler._aborted_kv_loads
    assert table(scheduler, r1) == set(blocks)
    assert free_blocks(scheduler) == free_before
    deliver_ranks(
        scheduler,
        {"load_attestations": [non_terminal(r1, generation, 0, failed=1)]},
        {},
    )
    parked = scheduler._parked_async_claims[r1.request_id]
    assert parked.permanent
    assert {block.block_id for block in parked.blocks} == set(blocks[EXTERNAL_START:])
    assert parked.generation == generation
    assert r1.request_id not in scheduler.requests
    assert r1.request_id not in scheduler._aborted_kv_loads
    after = block_refs(scheduler)
    assert all(after[bid] == 0 for bid in blocks[:EXTERNAL_START])
    assert all(after[bid] > 0 for bid in blocks[EXTERNAL_START:])
    assert free_blocks(scheduler) == free_before + EXTERNAL_START
    deliver_terminal(scheduler, r1.request_id, generation)
    assert scheduler._parked_async_claims[r1.request_id] is parked
    assert free_blocks(scheduler) == free_before + EXTERNAL_START


def test_matching_terminal_after_abort_releases_the_mixed_claim_once():
    scheduler = make_scheduler(kv_load_failure_policy="recompute")
    r1, blocks, generation = mixed_async_hit(scheduler)
    free_before = free_blocks(scheduler)
    scheduler.finish_requests(r1.request_id, RequestStatus.FINISHED_ABORTED)
    deliver_terminal(scheduler, r1.request_id, generation + 100)
    assert r1.request_id in scheduler._aborted_kv_loads
    assert free_blocks(scheduler) == free_before
    deliver_terminal(scheduler, r1.request_id, generation)
    assert r1.request_id not in scheduler.requests
    assert all(block_refs(scheduler)[bid] == 0 for bid in blocks)
    assert free_blocks(scheduler) == free_before + MIXED_BLOCKS
    deliver_terminal(scheduler, r1.request_id, generation)
    assert free_blocks(scheduler) == free_before + MIXED_BLOCKS


@pytest.mark.parametrize("policy", ["fail", "recompute", "repair"])
def test_stale_nonterminal_after_abort_of_a_newer_attempt_is_ignored(caplog, policy):
    scheduler = make_scheduler(
        kv_load_failure_policy=policy, enable_prefix_caching=False
    )
    r2, g1, g2 = retired_then_current_attempt(scheduler)
    claim = table(scheduler, r2)
    free_before = free_blocks(scheduler)
    scheduler.finish_requests(r2.request_id, RequestStatus.FINISHED_ABORTED)
    with caplog.at_level(logging.WARNING, logger="vllm.v1.core.sched.scheduler"):
        deliver_ranks(
            scheduler,
            {"load_attestations": [non_terminal(r2, g1, 0, failed=1)]},
            {},
        )
    assert not scheduler._parked_async_claims
    assert r2.request_id in scheduler._aborted_kv_loads
    assert r2.request_id in scheduler.requests
    assert free_blocks(scheduler) == free_before
    assert all(block_refs(scheduler)[bid] == 1 for bid in claim)
    assert "stale non-terminal" in caplog.text
    deliver_terminal(scheduler, r2.request_id, g2)
    assert r2.request_id not in scheduler.requests
    assert all(block_refs(scheduler)[bid] == 0 for bid in claim)
    assert free_blocks(scheduler) == free_before + len(claim)
    deliver_terminal(scheduler, r2.request_id, g2)
    deliver_terminal(scheduler, r2.request_id, g1)
    assert free_blocks(scheduler) == free_before + len(claim)


def test_absent_stale_report_does_not_change_matching_terminal_release():
    scheduler = make_scheduler(
        kv_load_failure_policy="recompute", enable_prefix_caching=False
    )
    r2, _, g2 = retired_then_current_attempt(scheduler)
    claim = table(scheduler, r2)
    free_before = free_blocks(scheduler)
    scheduler.finish_requests(r2.request_id, RequestStatus.FINISHED_ABORTED)
    deliver_terminal(scheduler, r2.request_id, g2)
    assert r2.request_id not in scheduler.requests
    assert all(block_refs(scheduler)[bid] == 0 for bid in claim)
    assert free_blocks(scheduler) == free_before + len(claim)
    deliver_terminal(scheduler, r2.request_id, g2)
    assert free_blocks(scheduler) == free_before + len(claim)


def test_stale_nonterminal_never_quarantines_a_parked_claim():
    scheduler = make_scheduler(
        kv_load_failure_policy="repair", enable_prefix_caching=False
    )
    r2, g1, g2 = retired_then_current_attempt(scheduler)
    claim = table(scheduler, r2)
    free_before = free_blocks(scheduler)
    early_report(scheduler, r2)
    pass_the_bound(scheduler, r2)
    assert r2.request_id in scheduler._parked_async_claims
    parked = scheduler._parked_async_claims[r2.request_id]
    assert not parked.permanent and parked.generation == g2
    assert free_blocks(scheduler) == free_before
    scheduler.finish_requests(r2.request_id, RequestStatus.FINISHED_ABORTED)
    assert r2.request_id not in scheduler._req_transfer_generation
    deliver_ranks(
        scheduler,
        {"load_attestations": [non_terminal(r2, g1, 0, failed=1)]},
        {},
    )
    assert scheduler._parked_async_claims[r2.request_id] is parked
    assert not scheduler._parked_async_claims[r2.request_id].permanent
    assert all(block_refs(scheduler)[bid] > 0 for bid in claim)
    deliver_terminal(scheduler, r2.request_id, g2)
    assert r2.request_id not in scheduler._parked_async_claims
    assert all(block_refs(scheduler)[bid] == 0 for bid in claim)


def test_future_generation_nonterminal_after_abort_is_ignored():
    scheduler = make_scheduler(
        kv_load_failure_policy="recompute", enable_prefix_caching=False
    )
    r2, _, g2 = retired_then_current_attempt(scheduler)
    free_before = free_blocks(scheduler)
    scheduler.finish_requests(r2.request_id, RequestStatus.FINISHED_ABORTED)
    deliver_ranks(
        scheduler,
        {"load_attestations": [non_terminal(r2, g2 + 100, 0, failed=1)]},
        {},
    )
    assert not scheduler._parked_async_claims
    assert r2.request_id in scheduler._aborted_kv_loads
    assert free_blocks(scheduler) == free_before
    deliver_terminal(scheduler, r2.request_id, g2)
    assert r2.request_id not in scheduler.requests


def mixed_retired_then_current_attempt(
    scheduler: Scheduler,
) -> tuple[Request, list[int], int, int]:
    r1, _, g1 = mixed_async_hit(scheduler)
    scheduler.finish_requests(r1.request_id, RequestStatus.FINISHED_ABORTED)
    deliver_terminal(scheduler, r1.request_id, g1)
    assert r1.request_id not in scheduler.requests
    r2 = create_request(
        request_id=1, num_tokens=MIXED_TOKENS, common_prefix_len=LOCAL_TOKENS
    )
    hit_connector(scheduler, [(r2, LOCAL_TOKENS)])
    scheduler.add_request(r2)
    step_output(scheduler)
    assert r2.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    (blocks,) = scheduler.kv_cache_manager.get_block_ids(r2.request_id)
    assert len(blocks) == MIXED_BLOCKS
    g2 = scheduler._req_transfer_generation[r2.request_id]
    assert g2 > g1
    return r2, list(blocks), g1, g2


@pytest.mark.parametrize("order", ["g1_first", "g2_first"])
def test_two_nonterminal_reports_for_live_g2_are_order_independent(order):
    scheduler = make_scheduler(kv_load_failure_policy="recompute")
    r2, blocks, g1, g2 = mixed_retired_then_current_attempt(scheduler)
    free_before = free_blocks(scheduler)
    stale = non_terminal(r2, g1, 0, failed=1)
    current = non_terminal(r2, g2, 1, failed=1)
    if order == "g1_first":
        deliver_ranks(
            scheduler,
            {"load_attestations": [stale]},
            {"load_attestations": [current]},
        )
    else:
        deliver_ranks(
            scheduler,
            {"load_attestations": [current]},
            {"load_attestations": [stale]},
        )
    parked = scheduler._parked_async_claims[r2.request_id]
    assert parked.permanent and parked.generation == g2
    assert {block.block_id for block in parked.blocks} == set(blocks[EXTERNAL_START:])
    after = block_refs(scheduler)
    assert all(after[bid] == 0 for bid in blocks[:EXTERNAL_START])
    assert all(after[bid] > 0 for bid in blocks[EXTERNAL_START:])
    assert free_blocks(scheduler) == free_before + EXTERNAL_START


def test_duplicate_nonterminal_reports_and_healthy_peer():
    scheduler = make_scheduler(kv_load_failure_policy="recompute")
    r2, blocks, _, g2 = mixed_retired_then_current_attempt(scheduler)
    r3 = create_request(request_id=3, num_tokens=PROMPT)
    hit_connector(scheduler, [(r3, PROMPT)])
    scheduler.add_request(r3)
    step_output(scheduler)
    peer_blocks = table(scheduler, r3)
    g3 = scheduler._req_transfer_generation[r3.request_id]
    free_before = free_blocks(scheduler)
    first = non_terminal(r2, g2, 0, failed=1)
    first.source_rank = 1
    second = non_terminal(r2, g2, 1, failed=1)
    second.source_rank = 0
    peer = {
        "finished_recving": {r3.request_id},
        "finished_recving_generations": {r3.request_id: g3},
    }
    deliver_ranks(
        scheduler,
        {"load_attestations": [first], **peer},
        {"load_attestations": [second], **peer},
    )
    parked = scheduler._parked_async_claims[r2.request_id]
    assert parked.permanent and parked.generation == g2
    assert {block.block_id for block in parked.blocks} == set(blocks[EXTERNAL_START:])
    after = block_refs(scheduler)
    assert all(after[bid] == 0 for bid in blocks[:EXTERNAL_START])
    assert all(after[bid] > 0 for bid in blocks[EXTERNAL_START:])
    assert free_blocks(scheduler) == free_before + EXTERNAL_START
    assert all(after[bid] > 0 for bid in peer_blocks)
    assert table(scheduler, r3) == peer_blocks
    step_output(scheduler)
    assert r3.status == RequestStatus.RUNNING


@pytest.mark.parametrize("identity", [None, True])
def test_missing_or_malformed_generation_fails_closed_on_current(identity):
    scheduler = make_scheduler(
        kv_load_failure_policy="recompute", enable_prefix_caching=False
    )
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    admit_loads(scheduler, [r1])
    generation = scheduler._req_transfer_generation[r1.request_id]
    claim = table(scheduler, r1)
    deliver_ranks(
        scheduler,
        {"load_attestations": [non_terminal(r1, identity, 0, failed=1)]},
        {},
    )
    parked = scheduler._parked_async_claims[r1.request_id]
    assert parked.permanent
    assert {block.block_id for block in parked.blocks} == claim
    deliver_terminal(scheduler, r1.request_id, generation)
    assert scheduler._parked_async_claims[r1.request_id] is parked


def test_unknown_writer_quarantine_dissolves_a_pending_repair_plan():
    """A non-terminal receive statement quarantines the claim of an async
    attempt. A repair plan built on that attempt's evidence must not survive
    and later admit repair work over fresh blocks: the quarantined request
    restarts locally on fresh blocks with no repair work authorized."""
    scheduler = make_scheduler(kv_load_failure_policy="repair")
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    free0 = free_blocks(scheduler)
    admit_loads(scheduler, [r1])
    (blocks,) = scheduler.kv_cache_manager.get_block_ids(r1.request_id)
    generation = scheduler._req_transfer_generation[r1.request_id]
    report = KVLoadFailureReport(
        request_id=r1.request_id,
        failed_block_ids=[blocks[FAILED_BLOCK]],
        token_span=(FAILED_BLOCK * BS, (FAILED_BLOCK + 1) * BS),
        rollback_boundary=FAILED_BLOCK * BS,
        observed_failed_layers=list(range(16)),
        healthy_above_span=True,
        restored_extent=PROMPT,
        source_rank=0,
        transfer_generation=generation,
    )
    failed = len(report.failed_block_ids) * len(report.observed_failed_layers)
    scheduler.update_from_output(
        scheduler.schedule(),
        rank_output(
            finished_recving={r1.request_id},
            finished_recving_generations={r1.request_id: generation},
            load_failure_reports=[report],
            load_attestations=[
                _terminal_attestation(
                    r1.request_id,
                    loaded=PROMPT // BS - failed,
                    failed=failed,
                    certified=PROMPT // BS - failed,
                    generation=generation,
                )
            ],
        ),
    )
    assert r1.request_id in scheduler.recovery_plans
    assert r1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    free_before = free_blocks(scheduler)
    scheduler.update_from_output(
        SchedulerOutput.make_empty(),
        rank_output(load_attestations=[non_terminal(r1, generation, 0, failed=1)]),
    )
    assert scheduler.recovery_plans == {}
    assert r1.status == RequestStatus.WAITING
    assert r1.num_computed_tokens == 0
    assert table(scheduler, r1) == set()
    parked = scheduler._parked_async_claims[r1.request_id]
    assert parked.permanent and parked.generation == generation
    assert {block.block_id for block in parked.blocks} == set(blocks)
    assert free_blocks(scheduler) == free_before
    out = scheduler.schedule()
    assert out.repair_works is None
    assert r1.request_id in out.num_scheduled_tokens
    assert r1.status == RequestStatus.RUNNING
    assert r1.num_computed_tokens == PROMPT
    assert len(table(scheduler, r1)) == PROMPT // BS
    assert table(scheduler, r1).isdisjoint(blocks)
    assert free_blocks(scheduler) == free0 - 2 * (PROMPT // BS)
