# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Negative transitions of a failed KV load at the Core scheduler.

Every test drives the real Scheduler and Request objects through schedule() and
update_from_output(); only the connector (the external KV store) is the module's
Mock, and every worker value is a real dataclass. Fixtures:
tests/v1/core/test_scheduler_repair_budget.py and
tests/v1/core/test_scheduler_transfer_evidence.py (make_tp_scheduler: a
repair-policy scheduler whose completeness gate expects tp_size ranks). "async"
below means an async KV LOAD, not async scheduling: these tests pin the plain
(sync-scheduling) Scheduler, where the repair policy is allowed in production.
"""

import pytest

from tests.v1.core.test_scheduler_repair_budget import (
    BS,
    _drive_repair_txn_step,
    _structured_report,
    _terminal_attestation,
    admit_async_external_hit,
    make_result,
    make_scheduler,
)
from tests.v1.core.test_scheduler_transfer_evidence import make_tp_scheduler
from tests.v1.kv_connector.unit.utils import (
    assert_scheduler_empty,
    create_model_runner_output,
    create_request,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

PROMPT = 3328  # 3072 external + 256 local tail
CLAIM = 3072
HOLE_BLOCK = 96


def _output(
    *,
    finished_recving=None,
    reports=(),
    attestations=(),
    repair_results=(),
    reqs=(),
):
    """A worker step output. With repair_results it has the repair-only shape:
    the repair rows named, sampled_token_ids=None."""
    output = create_model_runner_output(reqs=list(reqs), use_eos=False)
    if repair_results:
        output.sampled_token_ids = None
    output.kv_connector_output = KVConnectorOutput(
        finished_recving=finished_recving,
        load_failure_reports=list(reports) or None,
        load_attestations=list(attestations) or None,
        repair_results=list(repair_results) or None,
    )
    return output


def _async_load_admitted(scheduler, *, num_tokens=PROMPT, claim=CLAIM):
    """A request with an async external hit; the load is in flight
    (WAITING_FOR_REMOTE_KVS)."""
    r1 = create_request(num_tokens=num_tokens)
    scheduler.add_request(r1)
    admit_async_external_hit(scheduler, r1, claim)
    out = scheduler.schedule()
    assert r1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert out.total_num_scheduled_tokens == 0
    return r1, out


def _attestation(scheduler, request, *, rank=0, failed=0):
    """A terminal, content-certified attestation of the request's latest
    attempt, reconciled with `failed` failed objects (192-object claim)."""
    return _terminal_attestation(
        request.request_id,
        rank=rank,
        expected=192,
        loaded=192 - failed,
        failed=failed,
        certified=192 - failed,
        generation=scheduler._req_transfer_generation.get(request.request_id),
    )


def _num_free_blocks(scheduler) -> int:
    return scheduler.kv_cache_manager.block_pool.free_block_queue.num_free_blocks


# ---------------------------------------------------------------------------
# One object's GET interrupted inside the batch GET
# ---------------------------------------------------------------------------


def test_failed_objects_without_a_report_fail_closed():
    """The whole batch failed on the rank: no report is representable and only
    the attestation arrives. A terminal attestation naming failed objects
    without its own report is a contract violation judged at arrival: rollback 0,
    and the external source is untrusted for the request's remaining lifetime."""
    scheduler = make_scheduler(kv_load_failure_policy="repair")
    r1, out = _async_load_admitted(scheduler)

    scheduler.update_from_output(
        out, _output(attestations=[_attestation(scheduler, r1, failed=4)])
    )

    assert scheduler.recovery_plans == {}
    assert r1.num_computed_tokens == 0
    assert r1.request_id in scheduler._untrusted_external_reqs
    # The blocks stay held until the attempt reports finished_recving.
    assert r1.status == RequestStatus.WAITING_FOR_REMOTE_KVS


# ---------------------------------------------------------------------------
# One TP rank returns an error
# ---------------------------------------------------------------------------


def test_one_silent_tp_rank_fails_the_async_delivery_closed():
    """TP=2. Rank 0 reports its hole; rank 1 never attests. At the terminal pass
    the completeness gate demands a terminal attestation from every rank and
    fails the whole claim closed with rollback 0. The retry is a local
    recompute: no second external load."""
    scheduler = make_tp_scheduler(2)
    r1, out = _async_load_admitted(scheduler)
    report = _structured_report(scheduler, r1, failed_block_idx=HOLE_BLOCK)
    report.source_rank = 0
    rank0 = _attestation(scheduler, r1, rank=0, failed=1)

    scheduler.update_from_output(out, _output(reports=[report], attestations=[rank0]))
    assert r1.request_id in scheduler._req_pending_async_reports
    assert scheduler.recovery_plans == {}
    assert r1.request_id not in scheduler._untrusted_external_reqs

    scheduler.update_from_output(
        out,
        _output(
            finished_recving={r1.request_id},
            reports=[report],
            attestations=[rank0],
        ),
    )
    assert scheduler.recovery_plans == {}
    assert r1.request_id in scheduler._untrusted_external_reqs
    assert r1.num_computed_tokens == 0

    retry = scheduler.schedule()
    assert retry.num_scheduled_tokens == {r1.request_id: PROMPT}
    assert retry.repair_works is None


def test_one_rank_fails_with_a_healthy_peer_admits_the_plan():
    """TP=2. Rank 0's single hole with rank 1 healthy and both ranks attesting
    terminally with content certification: the evidence is complete, the plan
    covers rank 0's span and the above-span extent is trusted."""
    scheduler = make_tp_scheduler(2)
    r1, out = _async_load_admitted(scheduler)
    report = _structured_report(scheduler, r1, failed_block_idx=HOLE_BLOCK)
    report.source_rank = 0

    scheduler.update_from_output(
        out,
        _output(
            finished_recving={r1.request_id},
            reports=[report],
            attestations=[
                _attestation(scheduler, r1, rank=0, failed=1),
                _attestation(scheduler, r1, rank=1, failed=0),
            ],
        ),
    )

    plan = scheduler.recovery_plans[r1.request_id]
    assert plan.repair_span == (HOLE_BLOCK * BS, (HOLE_BLOCK + 1) * BS)
    assert plan.healthy_above_span is True
    assert r1.num_computed_tokens == HOLE_BLOCK * BS
    assert r1.request_id not in scheduler._untrusted_external_reqs


def test_divergent_rank_reports_fall_back_to_recompute():
    """TP=2. The ranks name different holes: never merged, never authorized. The
    request keeps the smallest boundary every well-formed report certifies;
    divergence is not a contract violation, so the source stays trusted."""
    scheduler = make_tp_scheduler(2)
    r1, out = _async_load_admitted(scheduler)
    report0 = _structured_report(scheduler, r1, failed_block_idx=HOLE_BLOCK)
    report0.source_rank = 0
    report1 = _structured_report(scheduler, r1, failed_block_idx=HOLE_BLOCK + 1)
    report1.source_rank = 1

    scheduler.update_from_output(
        out,
        _output(
            finished_recving={r1.request_id},
            reports=[report0, report1],
            attestations=[
                _attestation(scheduler, r1, rank=0, failed=1),
                _attestation(scheduler, r1, rank=1, failed=1),
            ],
        ),
    )

    assert scheduler.recovery_plans == {}
    assert r1.num_computed_tokens == HOLE_BLOCK * BS
    assert r1.request_id not in scheduler._untrusted_external_reqs


# ---------------------------------------------------------------------------
# A late result after cancellation
# ---------------------------------------------------------------------------


def test_late_finished_recving_after_an_abort_frees_the_blocks_once():
    """The request is aborted while its async load is in flight. The receive
    thread may still be writing into its blocks, so the free is deferred and the
    Request object is kept; the late finished_recving frees the blocks exactly
    once."""
    scheduler = make_scheduler()
    free0 = _num_free_blocks(scheduler)
    r1, out = _async_load_admitted(scheduler)
    assert _num_free_blocks(scheduler) < free0

    scheduler.finish_requests(r1.request_id, RequestStatus.FINISHED_ABORTED)
    assert r1.request_id in scheduler.requests  # kept for the late completion
    assert r1.request_id in scheduler._aborted_kv_loads
    assert _num_free_blocks(scheduler) < free0  # still held

    scheduler.update_from_output(out, _output(finished_recving={r1.request_id}))
    assert r1.request_id not in scheduler.requests
    assert scheduler._aborted_kv_loads == set()
    assert _num_free_blocks(scheduler) == free0

    scheduler.schedule()  # flushes finished_req_ids
    assert_scheduler_empty(scheduler)


def test_late_evidence_after_an_abort_is_dropped():
    """Evidence of the aborted attempt arriving after the abort is
    unattributable: the attempt's identity died with the request. No plan, no
    fail-closed marking of anything."""
    scheduler = make_scheduler(kv_load_failure_policy="repair")
    r1, out = _async_load_admitted(scheduler)
    # Built while the attempt was live, so it carries the attempt's identity.
    report = _structured_report(scheduler, r1)
    attestation = _attestation(scheduler, r1, failed=1)

    scheduler.finish_requests(r1.request_id, RequestStatus.FINISHED_ABORTED)
    assert scheduler._req_transfer_generation.get(r1.request_id) is None

    scheduler.update_from_output(
        out, _output(reports=[report], attestations=[attestation])
    )
    assert scheduler.recovery_plans == {}
    assert r1.request_id not in scheduler._untrusted_external_reqs
    assert r1.status == RequestStatus.FINISHED_ABORTED

    scheduler.update_from_output(out, _output(finished_recving={r1.request_id}))
    assert r1.request_id not in scheduler.requests


# ---------------------------------------------------------------------------
# A repair that finished with a partial write
# ---------------------------------------------------------------------------


def test_aborted_tp_verdict_list_then_a_forged_commit_stays_aborted():
    """The TP-aggregated verdict list of an aborted repair consumes the plan
    once on the first element; the duplicate is stale. A later committed-looking
    echo of the same plan is stale as well: the frontier stays at the rollback
    boundary."""
    scheduler, r1, out2, plan = _drive_repair_txn_step()
    aborted = make_result(r1, False, plan, aborted=True, executed_layers=2)

    scheduler.update_from_output(
        out2, _output(repair_results=[aborted, aborted], reqs=(r1,))
    )
    assert r1.num_computed_tokens == plan.repair_span[0]
    assert scheduler.recovery_plans == {}

    assert scheduler._consume_repair_result(make_result(r1, True, plan)) == "stale"
    assert r1.num_computed_tokens == plan.repair_span[0]
