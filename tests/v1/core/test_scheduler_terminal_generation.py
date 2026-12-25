# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Terminal receive attempt identity: stale terminals never settle newer attempts.

The scheduler binds a transfer-attempt generation at admission and delivers it
through note_transfer_attempt. Connectors that opt into
supports_attempt_terminal_identity echo that generation on the worker terminal
record (finished_recving_generations), aggregated across TP ranks at the exact
expected finished_recving quorum. A terminal for a retired attempt, an absent
identity under an opted-in connector, or a conflicting rank identity fails
closed: it neither releases a parked claim nor promotes a newer waiting load.
"""

import logging

import pytest

from tests.v1.core import test_scheduler_async_claim_lifetime as lt
from tests.v1.core.test_scheduler_repair_budget import make_scheduler
from tests.v1.kv_connector.unit.utils import create_request
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

PROMPT = lt.PROMPT
BS = lt.BS
TP = lt.TP


def _admit(scheduler, requests, *, opt_in: bool = True) -> None:
    """Admit the requests as full-prompt async external loads."""
    lt.hit_connector(scheduler, [(request, PROMPT) for request in requests])
    if not opt_in:
        scheduler.connector.supports_attempt_terminal_identity = False
    for request in requests:
        scheduler.add_request(request)
    scheduler.schedule()
    for request in requests:
        assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS


def _generation(scheduler, request) -> int:
    return scheduler._req_transfer_generation[request.request_id]


def _terminal_kv(req_id: str, generation: int | None, *, failed: bool = False) -> dict:
    kv = {"finished_recving": {req_id}}
    if generation is not None:
        kv["finished_recving_generations"] = {req_id: generation}
    if failed:
        kv["failed_recving"] = {req_id}
    return kv


def _deliver_terminal(
    scheduler,
    req_id: str,
    generation: int | None = None,
    *,
    tp: int = TP,
    failed: bool = False,
) -> None:
    """Deliver one worker terminal record through the real aggregator."""
    kv = _terminal_kv(req_id, generation, failed=failed)
    if tp == 1:
        conn = KVConnectorOutput(**kv)
    else:
        conn = lt.aggregated(
            *(lt.rank_output(**kv) for _ in range(tp))
        ).kv_connector_output
    lt.step_output(scheduler, conn)


def _expire(scheduler, request) -> set[int]:
    claim = lt.table(scheduler, request)
    lt.early_report(scheduler, request)
    lt.pass_the_bound(scheduler, request)
    return claim


def test_stale_g1_terminal_never_releases_reused_id_g2_parked_claim(caplog):
    """Original G1/G2: a retired attempt's terminal cannot settle G2's claim."""
    scheduler = make_scheduler(
        kv_load_failure_policy="repair", enable_prefix_caching=False
    )
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    _admit(scheduler, [r1])
    g1 = _generation(scheduler, r1)
    claim1 = _expire(scheduler, r1)
    assert scheduler._parked_async_claims[r1.request_id].generation == g1
    assert set(claim1) == {
        b.block_id for b in scheduler._parked_async_claims[r1.request_id].blocks
    }

    # G1's own matching terminal settles its claim exactly once.
    _deliver_terminal(scheduler, r1.request_id, g1)
    assert not scheduler._parked_async_claims
    pool = scheduler.kv_cache_manager.block_pool
    assert all(pool.blocks[bid].ref_cnt == 0 for bid in claim1)

    scheduler.finish_requests(r1.request_id, RequestStatus.FINISHED_ABORTED)
    assert r1.request_id not in scheduler.requests
    assert scheduler.reset_prefix_cache()

    # G2 legally reuses the request id and starts a new attempt.
    r2 = create_request(request_id=1, num_tokens=PROMPT)
    _admit(scheduler, [r2])
    g2 = _generation(scheduler, r2)
    assert g2 > g1
    claim2 = _expire(scheduler, r2)
    assert scheduler._parked_async_claims[r2.request_id].generation == g2
    assert lt.table(scheduler, r2) == set()

    # An actual allocator competitor cannot acquire still-writable blocks.
    competitor = create_request(request_id=77, num_tokens=PROMPT)
    lt.hit_connector(scheduler, [])
    scheduler.add_request(competitor)
    lt.step_output(scheduler)
    assert competitor.status == RequestStatus.RUNNING
    competitor_blocks = lt.table(scheduler, competitor)
    assert competitor_blocks.isdisjoint(claim2)
    assert all(pool.blocks[bid].ref_cnt > 0 for bid in claim2)

    # Stale G1 terminal while G2 is parked: no release.
    with caplog.at_level(logging.WARNING, logger="vllm.v1.core.sched.scheduler"):
        _deliver_terminal(scheduler, r2.request_id, g1)
    assert r2.request_id in scheduler._parked_async_claims
    assert all(pool.blocks[bid].ref_cnt > 0 for bid in claim2)
    assert competitor_blocks.isdisjoint(claim2)

    # Absent provenance under an opted-in connector also fails closed.
    with caplog.at_level(logging.ERROR, logger="vllm.v1.core.sched.scheduler"):
        _deliver_terminal(scheduler, r2.request_id, None)
    assert r2.request_id in scheduler._parked_async_claims
    assert "carries no transfer-attempt identity" in caplog.text

    # The matching G2 terminal releases the claim exactly once.
    _deliver_terminal(scheduler, r2.request_id, g2)
    assert r2.request_id not in scheduler._parked_async_claims
    assert all(pool.blocks[bid].ref_cnt == 0 for bid in claim2)
    assert competitor_blocks.isdisjoint(claim2)

    # A duplicate matching terminal changes nothing.
    _deliver_terminal(scheduler, r2.request_id, g2)
    assert r2.request_id not in scheduler._parked_async_claims
    assert all(pool.blocks[bid].ref_cnt == 0 for bid in claim2)
    # A retired attempt's record arriving after the matching terminal also
    # changes nothing.
    _deliver_terminal(scheduler, r2.request_id, g1)
    assert r2.request_id not in scheduler._parked_async_claims
    assert all(pool.blocks[bid].ref_cnt == 0 for bid in claim2)


def test_idle_steps_and_reordered_callbacks_do_not_settle_parked_claim():
    scheduler = make_scheduler(
        kv_load_failure_policy="repair", enable_prefix_caching=False
    )
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    _admit(scheduler, [r1])
    generation = _generation(scheduler, r1)
    claim = _expire(scheduler, r1)
    parked = scheduler._parked_async_claims[r1.request_id]
    quiet = lt.aggregated(lt.rank_output(), lt.rank_output()).kv_connector_output
    for _ in range(8):
        lt.step_output(scheduler, quiet)
    assert scheduler._parked_async_claims[r1.request_id] is parked
    assert {b.block_id for b in parked.blocks} == claim
    # The matching terminal settles; a late duplicate of the same retired
    # attempt is inert.
    _deliver_terminal(scheduler, r1.request_id, generation)
    assert r1.request_id not in scheduler._parked_async_claims
    _deliver_terminal(scheduler, r1.request_id, generation)
    assert r1.request_id not in scheduler._parked_async_claims


def test_one_rank_late_does_not_promote_until_terminal_quorum():
    scheduler = make_scheduler(kv_load_failure_policy="repair")
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    _admit(scheduler, [r1])
    generation = _generation(scheduler, r1)
    aggregator = lt.KVOutputAggregator(TP)
    rank0 = lt.rank_output(
        finished_recving={r1.request_id},
        finished_recving_generations={r1.request_id: generation},
    )
    quiet = lt.rank_output()
    lt.step_output(scheduler, aggregator.aggregate([rank0, quiet]).kv_connector_output)
    assert r1.request_id not in scheduler.finished_recving_kv_req_ids
    assert r1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    # A duplicate report from the same rank is not a second vote.
    lt.step_output(scheduler, aggregator.aggregate([rank0, quiet]).kv_connector_output)
    assert r1.request_id not in scheduler.finished_recving_kv_req_ids
    assert r1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    rank1 = lt.rank_output(
        finished_recving={r1.request_id},
        finished_recving_generations={r1.request_id: generation},
    )
    lt.step_output(scheduler, aggregator.aggregate([quiet, rank1]).kv_connector_output)
    assert r1.request_id in scheduler.finished_recving_kv_req_ids
    lt.step_output(scheduler)
    assert r1.status == RequestStatus.RUNNING


@pytest.mark.parametrize("tp", [1, 2])
def test_stale_terminal_does_not_promote_reused_id_waiting_attempt(tp, caplog):
    """Original G1/G2 promotion: G2 stays WAITING_FOR_REMOTE_KVS on G1's record."""
    scheduler = make_scheduler(
        kv_load_failure_policy="repair", enable_prefix_caching=False
    )
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    _admit(scheduler, [r1])
    g1 = _generation(scheduler, r1)
    _deliver_terminal(scheduler, r1.request_id, g1, tp=tp)
    assert r1.request_id in scheduler.finished_recving_kv_req_ids
    scheduler.finish_requests(r1.request_id, RequestStatus.FINISHED_ABORTED)
    assert r1.request_id not in scheduler.requests
    assert scheduler.reset_prefix_cache()

    r2 = create_request(request_id=1, num_tokens=PROMPT)
    _admit(scheduler, [r2])
    g2 = _generation(scheduler, r2)
    assert g2 > g1
    assert r2.request_id in scheduler._kv_transfer_req_ids
    assert r2.request_id not in scheduler.finished_recving_kv_req_ids

    with caplog.at_level(logging.WARNING, logger="vllm.v1.core.sched.scheduler"):
        _deliver_terminal(scheduler, r2.request_id, g1, tp=tp)
    assert r2.request_id not in scheduler.finished_recving_kv_req_ids
    assert r2.request_id in scheduler._kv_transfer_req_ids
    assert r2.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    out = scheduler.schedule()
    assert r2.request_id not in out.num_scheduled_tokens

    # Absent provenance under an opted-in connector also fails closed.
    _deliver_terminal(scheduler, r2.request_id, None, tp=tp)
    assert r2.request_id not in scheduler.finished_recving_kv_req_ids
    assert r2.request_id in scheduler._kv_transfer_req_ids

    # The matching G2 terminal promotes the newer attempt.
    _deliver_terminal(scheduler, r2.request_id, g2, tp=tp)
    assert r2.request_id in scheduler.finished_recving_kv_req_ids
    assert r2.request_id not in scheduler._kv_transfer_req_ids
    lt.step_output(scheduler)
    assert r2.status == RequestStatus.RUNNING


def test_duplicate_matching_terminal_settles_once():
    scheduler = make_scheduler(
        kv_load_failure_policy="repair", enable_prefix_caching=False
    )
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    free0 = lt.free_blocks(scheduler)
    _admit(scheduler, [r1])
    g1 = _generation(scheduler, r1)
    claim = _expire(scheduler, r1)
    assert lt.free_blocks(scheduler) == free0 - len(claim)
    # Let the local recompute allocate its fresh blocks before the terminal.
    lt.step_output(scheduler)
    recomputed = lt.table(scheduler, r1)
    assert recomputed.isdisjoint(claim)
    # The request finishes while its old claim is still parked: the
    # recomputed blocks leave, the parked claim stays out of the pool.
    scheduler.finish_requests(r1.request_id, RequestStatus.FINISHED_ABORTED)
    assert r1.request_id not in scheduler.requests
    free_before_terminal = free0 - len(claim)
    assert lt.free_blocks(scheduler) == free_before_terminal
    _deliver_terminal(scheduler, r1.request_id, g1)
    assert lt.free_blocks(scheduler) == free0
    _deliver_terminal(scheduler, r1.request_id, g1)
    assert lt.free_blocks(scheduler) == free0
    assert not scheduler._parked_async_claims


def test_repeated_park_settle_across_three_generations():
    scheduler = make_scheduler(
        kv_load_failure_policy="repair", enable_prefix_caching=False
    )
    generations = []
    for attempt in range(3):
        request = create_request(request_id=1, num_tokens=PROMPT)
        _admit(scheduler, [request])
        generation = _generation(scheduler, request)
        generations.append(generation)
        if generations[:-1]:
            assert generation > max(generations[:-1])
        _expire(scheduler, request)
        assert (
            scheduler._parked_async_claims[request.request_id].generation == generation
        )
        if attempt > 0:
            _deliver_terminal(scheduler, request.request_id, generations[attempt - 1])
            assert request.request_id in scheduler._parked_async_claims
        _deliver_terminal(scheduler, request.request_id, generation)
        assert request.request_id not in scheduler._parked_async_claims
        _deliver_terminal(scheduler, request.request_id, generation)
        assert request.request_id not in scheduler._parked_async_claims
        scheduler.finish_requests(request.request_id, RequestStatus.FINISHED_ABORTED)
        assert scheduler.reset_prefix_cache()


def test_same_logical_request_preemption_readmission_gets_new_generation():
    """Preemption drops the old attempt identity; re-admission starts a new
    external attempt whose generation the old terminal cannot promote."""
    scheduler = make_scheduler(
        kv_load_failure_policy="recompute", enable_prefix_caching=False
    )
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    _admit(scheduler, [r1])
    g1 = _generation(scheduler, r1)
    _deliver_terminal(scheduler, r1.request_id, g1)
    lt.step_output(scheduler)
    assert r1.status == RequestStatus.RUNNING

    scheduler.running.remove(r1)
    scheduler._preempt_request(r1, 0.0)
    assert r1.status == RequestStatus.PREEMPTED
    assert r1.request_id not in scheduler._req_transfer_generation

    # Re-admission starts a new external attempt for the same logical request.
    lt.step_output(scheduler)
    assert r1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    g2 = _generation(scheduler, r1)
    assert g2 > g1
    assert r1.request_id in scheduler._kv_transfer_req_ids

    # The earlier attempt's terminal cannot promote the new attempt.
    _deliver_terminal(scheduler, r1.request_id, g1)
    assert r1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert r1.request_id not in scheduler.finished_recving_kv_req_ids
    assert r1.request_id in scheduler._kv_transfer_req_ids

    _deliver_terminal(scheduler, r1.request_id, g2)
    assert r1.request_id in scheduler.finished_recving_kv_req_ids
    lt.step_output(scheduler)
    assert r1.status == RequestStatus.RUNNING


def test_abort_before_dispatch_deferred_load_needs_no_terminal():
    scheduler = make_scheduler(kv_load_failure_policy="repair")
    scheduler.defer_async_loads = True
    scheduler.sched_step_seq = 1
    scheduler.processed_step_seq = 0
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    _admit(scheduler, [r1])
    generation = _generation(scheduler, r1)
    assert r1.request_id in scheduler.deferred_loads
    free0 = lt.free_blocks(scheduler)
    scheduler.finish_requests(r1.request_id, RequestStatus.FINISHED_ABORTED)
    assert r1.request_id not in scheduler.requests
    assert r1.request_id not in scheduler._aborted_kv_loads
    assert r1.request_id not in scheduler._parked_async_claims
    assert lt.free_blocks(scheduler) == free0 + PROMPT // BS
    # A stale record for the never-dispatched attempt is ignored.
    _deliver_terminal(scheduler, r1.request_id, generation)
    assert lt.free_blocks(scheduler) == free0 + PROMPT // BS


def test_abort_after_transport_starts_holds_until_matching_terminal():
    scheduler = make_scheduler(kv_load_failure_policy="repair")
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    _admit(scheduler, [r1])
    generation = _generation(scheduler, r1)
    free0 = lt.free_blocks(scheduler)
    scheduler.finish_requests(r1.request_id, RequestStatus.FINISHED_ABORTED)
    assert r1.request_id in scheduler._aborted_kv_loads
    assert r1.request_id in scheduler.requests
    assert lt.free_blocks(scheduler) == free0
    # A record naming another attempt does not free the held blocks.
    _deliver_terminal(scheduler, r1.request_id, generation + 100)
    assert r1.request_id in scheduler._aborted_kv_loads
    assert lt.free_blocks(scheduler) == free0
    _deliver_terminal(scheduler, r1.request_id, generation)
    assert r1.request_id not in scheduler.requests
    assert r1.request_id not in scheduler._aborted_kv_loads
    assert lt.free_blocks(scheduler) == free0 + PROMPT // BS
    _deliver_terminal(scheduler, r1.request_id, generation)
    assert lt.free_blocks(scheduler) == free0 + PROMPT // BS


def test_finished_recving_and_failure_same_step():
    scheduler = make_scheduler(kv_load_failure_policy="repair")
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    _admit(scheduler, [r1])
    generation = _generation(scheduler, r1)
    kv = _terminal_kv(r1.request_id, generation, failed=True)
    conn = lt.aggregated(lt.rank_output(**kv), lt.rank_output(**kv)).kv_connector_output
    lt.step_output(scheduler, conn)
    assert r1.request_id in scheduler.failed_recving_kv_req_ids
    assert r1.request_id in scheduler.finished_recving_kv_req_ids
    lt.step_output(scheduler)
    assert r1.status == RequestStatus.RUNNING
    assert r1.has_failed_kv_load
    assert r1.request_id in scheduler._untrusted_external_reqs
    assert r1.request_id not in scheduler.failed_recving_kv_req_ids
    assert r1.request_id not in scheduler.finished_recving_kv_req_ids


def test_healthy_and_failed_producer_terminal_releases_parked_claim_once(caplog):
    """A healthy and a failed producer reporting the same attempt identity
    (the MultiConnector shape) settle one parked claim once."""
    scheduler = make_scheduler(
        kv_load_failure_policy="repair", enable_prefix_caching=False
    )
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    _admit(scheduler, [r1])
    generation = _generation(scheduler, r1)
    claim = _expire(scheduler, r1)
    kv = _terminal_kv(r1.request_id, generation, failed=True)
    conn = lt.aggregated(lt.rank_output(**kv), lt.rank_output(**kv)).kv_connector_output
    lt.step_output(scheduler, conn)
    assert r1.request_id not in scheduler._parked_async_claims
    pool = scheduler.kv_cache_manager.block_pool
    assert all(pool.blocks[bid].ref_cnt == 0 for bid in claim)
    with caplog.at_level(logging.WARNING, logger="vllm.v1.core.sched.scheduler"):
        lt.step_output(scheduler, conn)
    assert r1.request_id not in scheduler._parked_async_claims
    assert "Ignoring duplicate finished_recving" in caplog.text


def test_permanent_quarantine_ignores_matching_generation():
    scheduler = make_scheduler(kv_load_failure_policy="repair")
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    _admit(scheduler, [r1])
    generation = _generation(scheduler, r1)
    claim = lt.table(scheduler, r1)
    statement = lt.non_terminal(r1, generation, 0, failed=1)
    lt.step_output(
        scheduler,
        lt.aggregated(
            lt.rank_output(load_attestations=[statement]), lt.rank_output()
        ).kv_connector_output,
    )
    parked = scheduler._parked_async_claims[r1.request_id]
    assert parked.permanent
    assert {b.block_id for b in parked.blocks} == claim
    _deliver_terminal(scheduler, r1.request_id, generation)
    assert scheduler._parked_async_claims[r1.request_id] is parked
    pool = scheduler.kv_cache_manager.block_pool
    assert all(pool.blocks[bid].ref_cnt > 0 for bid in claim)
    if r1.request_id in scheduler.requests:
        assert lt.table(scheduler, r1).isdisjoint(claim)


def test_legacy_connector_repair_expiry_is_permanent_quarantine():
    scheduler = make_scheduler(kv_load_failure_policy="repair")
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    _admit(scheduler, [r1], opt_in=False)
    claim = _expire(scheduler, r1)
    parked = scheduler._parked_async_claims[r1.request_id]
    assert parked.permanent
    assert {b.block_id for b in parked.blocks} == claim
    # The local recompute owns fresh blocks; the quarantined claim stays out.
    lt.step_output(scheduler)
    pool = scheduler.kv_cache_manager.block_pool
    _deliver_terminal(scheduler, r1.request_id, None)
    _deliver_terminal(scheduler, r1.request_id, parked.generation)
    assert scheduler._parked_async_claims[r1.request_id] is parked
    assert all(pool.blocks[bid].ref_cnt > 0 for bid in claim)
    if r1.request_id in scheduler.requests:
        assert lt.table(scheduler, r1).isdisjoint(claim)


@pytest.mark.parametrize("policy", ["fail", "recompute"])
def test_legacy_connector_ordinary_completion_still_works(policy):
    scheduler = make_scheduler(kv_load_failure_policy=policy)
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    _admit(scheduler, [r1], opt_in=False)
    generation = _generation(scheduler, r1)
    assert generation >= 1
    _deliver_terminal(scheduler, r1.request_id, None)
    assert r1.request_id in scheduler.finished_recving_kv_req_ids
    lt.step_output(scheduler)
    assert r1.status == RequestStatus.RUNNING


def test_same_id_inconsistent_generation_across_ranks_fails_closed(caplog):
    scheduler = make_scheduler(kv_load_failure_policy="repair")
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    _admit(scheduler, [r1])
    generation = _generation(scheduler, r1)
    stale = generation - 1
    rank0 = lt.rank_output(
        finished_recving={r1.request_id},
        finished_recving_generations={r1.request_id: stale},
    )
    rank1 = lt.rank_output(
        finished_recving={r1.request_id},
        finished_recving_generations={r1.request_id: generation},
    )
    with caplog.at_level(logging.ERROR, logger="vllm.v1.core.sched.scheduler"):
        lt.step_output(scheduler, lt.aggregated(rank0, rank1).kv_connector_output)
    assert r1.request_id not in scheduler.finished_recving_kv_req_ids
    assert r1.request_id in scheduler._kv_transfer_req_ids
    assert "no unambiguous transfer-attempt identity" in caplog.text or (
        "carries no transfer-attempt identity" in caplog.text
    )


def test_one_rank_late_duplicate_and_unknown_terminal_votes():
    aggregator = lt.KVOutputAggregator(TP)
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    generation = 7
    rank0 = lt.rank_output(
        finished_recving={r1.request_id},
        finished_recving_generations={r1.request_id: generation},
    )
    rank1_quiet = lt.rank_output()
    first = aggregator.aggregate([rank0, rank1_quiet])
    assert not first.kv_connector_output.finished_recving
    # A duplicate report from rank 0 is not a new vote; rank 1 is still late.
    duplicate = aggregator.aggregate([rank0, rank1_quiet])
    assert not duplicate.kv_connector_output.finished_recving
    rank1 = lt.rank_output(
        finished_recving={r1.request_id},
        finished_recving_generations={r1.request_id: generation},
    )
    complete = aggregator.aggregate([rank1_quiet, rank1])
    assert complete.kv_connector_output.finished_recving == {r1.request_id}
    assert complete.kv_connector_output.finished_recving_generations == {
        r1.request_id: generation
    }


def test_engine_restart_boundary_starts_without_old_claims():
    scheduler = make_scheduler(
        kv_load_failure_policy="repair", enable_prefix_caching=False
    )
    r1 = create_request(request_id=1, num_tokens=PROMPT)
    _admit(scheduler, [r1])
    old_generation = _generation(scheduler, r1)
    _expire(scheduler, r1)
    assert r1.request_id in scheduler._parked_async_claims

    restarted = make_scheduler(
        kv_load_failure_policy="repair", enable_prefix_caching=False
    )
    assert not restarted._parked_async_claims
    assert not restarted._req_transfer_generation
    r2 = create_request(request_id=1, num_tokens=PROMPT)
    _admit(restarted, [r2])
    assert _generation(restarted, r2) >= 1
    assert r2.request_id in restarted._kv_transfer_req_ids
    _deliver_terminal(restarted, r2.request_id, old_generation + 100)
    assert r2.request_id in restarted._kv_transfer_req_ids
    assert r2.request_id not in restarted.finished_recving_kv_req_ids
