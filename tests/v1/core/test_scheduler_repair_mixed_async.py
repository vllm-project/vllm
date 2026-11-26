# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The mixed full-forward repair step under asynchronous scheduling.

Async scheduling runs the next ``schedule()`` BEFORE ``update_from_output()``
of the previous step (queue depth 2; ``EngineCore.step_with_batch_queue``).
Every test drives the real ``AsyncScheduler`` as a harness combines the two
experimental switches: ``REPAIR_ASYNC_SCHEDULING_PERMISSION`` (the production
guard of the repair policy under async scheduling stays closed -- the
production class never sets it) and ``REPAIR_MIXED_FORWARD``. The KV cache
manager, the prefix cache and the Request objects are real; the connector
(the external KV store) is a Mock and the runner output a fake, exactly as in
``tests/v1/core/test_scheduler_repair_mixed.py``, whose scenarios these tests
reuse on the async scheduler.
"""

from dataclasses import replace

import pytest

from tests.v1.core.test_scheduler_repair_async_sync_claims import _claim_attestation
from tests.v1.core.test_scheduler_repair_budget import (
    _terminal_attestation,
    admit_async_external_hit,
    admit_sync_external_hit,
)
from tests.v1.core.test_scheduler_repair_mixed import (
    BS,
    EXTENT,
    N_EFF,
    N_LAYERS,
    SPAN,
    block_hashes,
    blockwise_fault,
    build_mixed_scheduler,
    commit_verdict,
    deliver_faults,
    deliver_step_output,
    mixed_scenario,
    refused_verdict,
    waiting_queue_scenario,
)
from tests.v1.kv_connector.unit.utils import (
    create_model_runner_output,
    create_request,
)
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


class MixedAsyncScheduler(AsyncScheduler):
    """The harness shape: both experimental switches on the async scheduler."""

    REPAIR_ASYNC_SCHEDULING_PERMISSION = True
    REPAIR_MIXED_FORWARD = True


class UnpermittedMixedAsyncScheduler(AsyncScheduler):
    """The mixed switch WITHOUT the async permission."""

    REPAIR_MIXED_FORWARD = True


def make_mixed_async_scheduler(**kwargs) -> MixedAsyncScheduler:
    return build_mixed_scheduler(MixedAsyncScheduler, async_scheduling=True, **kwargs)


def running_owner(scheduler: MixedAsyncScheduler):
    """A and B decoding; X RUNNING with a DETECTED full-depth plan (a sync
    external hit whose failure report arrived); C waiting behind them. X's
    prompt shares its first EXTENT tokens with the requests the later
    tests look up."""
    return mixed_scenario(scheduler, common_prefix_len=EXTENT)


# ---------------------------------------------------------------------------
# The production guard stays closed
# ---------------------------------------------------------------------------


def test_guard_refuses_mixed_async_scheduling_without_permission():
    """Lifting the mixed step's async refusal opens nothing by itself: a
    class that carries the mixed switch but not the explicit permission is
    still refused at init, exactly like the production AsyncScheduler."""
    assert AsyncScheduler.REPAIR_ASYNC_SCHEDULING_PERMISSION is False
    assert AsyncScheduler.REPAIR_MIXED_FORWARD is False
    with pytest.raises(RuntimeError, match="not supported with async scheduling"):
        build_mixed_scheduler(UnpermittedMixedAsyncScheduler, async_scheduling=True)
    with pytest.raises(RuntimeError, match="not supported with async scheduling"):
        build_mixed_scheduler(AsyncScheduler, async_scheduling=True)


# ---------------------------------------------------------------------------
# A running owner shares its step with the healthy work
# ---------------------------------------------------------------------------


def test_running_owner_rides_the_mixed_step_under_async_scheduling():
    """With both switches on, a full-depth plan whose owner is RUNNING
    shares its step with the healthy work: X is admitted with exactly its
    span beside the decodes A and B and the prefill C, the work descriptor
    is the synchronous one, the AsyncScheduler reserves an output
    placeholder for every sampled row and none for the repaired row, and
    nothing of the transaction is matchable before the verdict."""
    scheduler = make_mixed_async_scheduler()
    a, b, c, x = running_owner(scheduler)
    plan = scheduler.recovery_plans[x.request_id]

    out = scheduler.schedule()

    assert set(out.num_scheduled_tokens) == {
        a.request_id,
        b.request_id,
        x.request_id,
        c.request_id,
    }
    assert out.num_scheduled_tokens[a.request_id] == 1
    assert out.num_scheduled_tokens[b.request_id] == 1
    assert out.num_scheduled_tokens[x.request_id] == plan.n_eff == N_EFF
    assert out.num_scheduled_tokens[c.request_id] > 0
    assert list(out.repair_works) == [x.request_id]
    work = out.repair_works[x.request_id]
    assert (work.layer_end, work.repair_span, work.restored_extent) == (
        N_LAYERS,
        SPAN,
        EXTENT,
    )
    assert plan.state == "ADMITTED"
    assert x.num_computed_tokens == SPAN[1]
    assert x.request_id in out.rewound_req_ids
    assert x.num_output_placeholders == 0
    assert a.num_output_placeholders == b.num_output_placeholders == 1
    assert scheduler._delayed_repair_txn_pubs == {x.request_id}
    assert not any(block_hashes(scheduler, x))


def test_mixed_owner_waits_for_its_verdict_while_healthy_work_runs_ahead():
    """The step after the mixed admission is scheduled BEFORE the verdict:
    the owner gets no dependent forward (its plan is admitted), the healthy
    work keeps its ordinary steps, and the owner's own output then lands.
    The mixed step's output carries the verdict (twice: TP aggregation)
    beside the healthy rows' tokens; it is consumed exactly once."""
    scheduler = make_mixed_async_scheduler()
    a, b, c, x = running_owner(scheduler)
    plan = scheduler.recovery_plans[x.request_id]
    out = scheduler.schedule()
    assert plan.state == "ADMITTED"
    assert x.num_in_flight_tokens == plan.n_eff

    ahead = scheduler.schedule()

    assert ahead.repair_works is None
    assert x.request_id not in ahead.num_scheduled_tokens
    assert a.request_id in ahead.num_scheduled_tokens
    assert b.request_id in ahead.num_scheduled_tokens
    assert plan.state == "ADMITTED"
    assert x.num_in_flight_tokens == plan.n_eff
    assert scheduler._delayed_repair_txn_pubs == {x.request_id}
    assert not any(block_hashes(scheduler, x))

    verdict = commit_verdict(x, out)
    deliver_step_output(scheduler, out, [a, b, x, c], verdicts=[verdict, verdict])

    assert scheduler.recovery_plans == {}
    assert x.num_computed_tokens == plan.post_commit_extent(True) == EXTENT
    assert x.num_output_tokens == 0
    assert x.num_output_placeholders == 0
    assert x.num_in_flight_tokens == 0
    assert a.num_output_tokens == 2 and b.num_output_tokens == 2
    assert a.num_output_placeholders == b.num_output_placeholders == 1
    assert scheduler._delayed_repair_txn_pubs == set()
    hashes = block_hashes(scheduler, x)
    assert [hashed is not None for hashed in hashes] == [
        i < EXTENT // BS for i in range(len(hashes))
    ]
    # The same verdict again is a stale echo and moves nothing.
    assert scheduler._consume_repair_result(verdict) == "stale"
    assert x.num_computed_tokens == EXTENT

    # The healthy rows' tokens of the step scheduled ahead arrive from
    # their own output.
    deliver_step_output(scheduler, ahead, [a, b, c])
    assert a.num_output_tokens == 3 and b.num_output_tokens == 3
    assert a.num_output_placeholders == b.num_output_placeholders == 0

    # The first ordinary forward of the repaired request comes only now.
    resume = scheduler.schedule()
    assert resume.repair_works is None
    assert resume.num_scheduled_tokens[x.request_id] == x.num_tokens - EXTENT
    assert x.request_id in resume.rewound_req_ids


@pytest.mark.parametrize("shape", ["abort", "missing", "stale"])
def test_mixed_verdict_fails_safe_under_schedule_ahead(shape):
    """A refused verdict, no verdict at all, or only a stale one: the plan
    never stays admitted. The frontier stays at the rollback boundary, the
    span is evicted, nothing is published, the healthy outputs of the
    mixed step AND of the step scheduled ahead still land, and the request
    resumes as an ordinary recompute."""
    scheduler = make_mixed_async_scheduler()
    a, b, c, x = running_owner(scheduler)
    plan = scheduler.recovery_plans[x.request_id]
    out = scheduler.schedule()
    assert plan.state == "ADMITTED"
    ahead = scheduler.schedule()  # a later step is scheduled before the verdict
    assert x.request_id not in ahead.num_scheduled_tokens

    verdict = {
        "abort": refused_verdict(x, out),
        "missing": None,
        # A stale echo: the previous step's epoch.
        "stale": replace(
            commit_verdict(x, out), epoch=out.repair_works[x.request_id].epoch - 1
        ),
    }[shape]
    deliver_step_output(
        scheduler, out, [a, b, x, c], verdicts=None if verdict is None else [verdict]
    )

    assert scheduler.recovery_plans == {}
    assert x.num_computed_tokens == plan.abort_extent == SPAN[0]
    assert x.num_output_tokens == 0
    assert x.num_output_placeholders == 0
    assert x.num_in_flight_tokens == 0
    assert scheduler._delayed_repair_txn_pubs == set()
    assert not any(block_hashes(scheduler, x))
    assert a.num_output_tokens == 2 and b.num_output_tokens == 2

    deliver_step_output(scheduler, ahead, [a, b, c])
    assert a.num_output_tokens == 3 and b.num_output_tokens == 3

    resume = scheduler.schedule()
    assert resume.repair_works is None
    assert resume.num_scheduled_tokens[x.request_id] == x.num_tokens - SPAN[0]
    assert x.request_id in resume.rewound_req_ids


# ---------------------------------------------------------------------------
# A waiting owner (a promoted asynchronous load) shares its step too
# ---------------------------------------------------------------------------


def block_ids_of(scheduler, request) -> list[int]:
    (ids,) = scheduler.kv_cache_manager.get_block_ids(request.request_id)
    return list(ids)


def ref_count(scheduler, block_id: int) -> int:
    return scheduler.kv_cache_manager.block_pool.blocks[block_id].ref_cnt


def published_x_blocks(scheduler, x) -> list[bool]:
    """Per block of X: whether the prefix cache can hand it to another
    request."""
    return [hashed is not None for hashed in block_hashes(scheduler, x)]


def test_waiting_owner_rides_the_mixed_step_with_the_delayed_publication():
    """The asynchronous-load shape: X's load failed, its plan was detected
    and X waits for its promotion. The promotion and the repair admission
    happen in one step, and that step is shared with the healthy decodes
    and the prefill behind X. The promotion publishes the content-certified
    prefix and nothing else: the span's block stays private until the
    verdict (the waiting-queue admission delays the transaction's
    publication exactly like the running-queue one)."""
    scheduler = make_mixed_async_scheduler()
    a, b, c, x = waiting_queue_scenario(scheduler, common_prefix_len=EXTENT)
    plan = scheduler.recovery_plans[x.request_id]

    out = scheduler.schedule()

    assert out.num_scheduled_tokens == {
        a.request_id: 1,
        b.request_id: 1,
        x.request_id: plan.n_eff,
        c.request_id: 100,
    }
    assert list(out.repair_works) == [x.request_id]
    assert x.status == RequestStatus.RUNNING
    assert plan.state == "ADMITTED"
    assert x.num_computed_tokens == SPAN[1]
    assert x.request_id in out.rewound_req_ids
    assert x.num_output_placeholders == 0
    assert scheduler._delayed_repair_txn_pubs == {x.request_id}
    assert published_x_blocks(scheduler, x) == [
        i < SPAN[0] // BS for i in range(len(block_ids_of(scheduler, x)))
    ]


def test_independent_same_prefix_request_waits_for_the_mixed_verdict():
    """An independent request with X's prefix is looked up while the
    verdict of X's mixed step is still absent (the step scheduled ahead):
    it shares exactly the content-certified prefix, never the span's block.
    After the commit the confirmed extent is matchable."""
    scheduler = make_mixed_async_scheduler()
    a, b, c, x = waiting_queue_scenario(scheduler, common_prefix_len=EXTENT)
    plan = scheduler.recovery_plans[x.request_id]
    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {
        a.request_id: 1,
        b.request_id: 1,
        x.request_id: plan.n_eff,
        c.request_id: 100,
    }
    assert plan.state == "ADMITTED"

    other = create_request(num_tokens=3328, common_prefix_len=EXTENT)
    scheduler.add_request(other)
    ahead = scheduler.schedule()

    assert x.request_id not in ahead.num_scheduled_tokens
    x_blocks = block_ids_of(scheduler, x)
    assert set(block_ids_of(scheduler, other)) & set(x_blocks) == set(
        x_blocks[: SPAN[0] // BS]
    )
    assert ref_count(scheduler, x_blocks[SPAN[0] // BS]) == 1

    deliver_step_output(scheduler, out, [a, b, x, c], verdicts=[commit_verdict(x, out)])

    assert x.num_computed_tokens == EXTENT
    assert x.num_output_tokens == 0
    assert scheduler._delayed_repair_txn_pubs == set()
    assert published_x_blocks(scheduler, x) == [
        i < EXTENT // BS for i in range(len(x_blocks))
    ]

    third = create_request(num_tokens=3328, common_prefix_len=EXTENT)
    scheduler.add_request(third)
    scheduler.schedule()
    shared = set(block_ids_of(scheduler, third)) & (
        set(x_blocks) | set(block_ids_of(scheduler, other))
    )
    assert len(shared) == EXTENT // BS


@pytest.mark.parametrize("committed", [True, False])
def test_waiting_owner_at_rollback_boundary_zero_rides_the_mixed_step(committed):
    """The failed object is X's first block: X keeps the blocks of its
    failed load and its plan. X is admitted as its repair from the waiting
    queue into a shared step, over that same first block, and no second
    external load of the claim starts; nothing is published before the
    verdict; the commit publishes the confirmed extent, an abort nothing."""
    scheduler = make_mixed_async_scheduler()
    a, b, c, x = waiting_queue_scenario(
        scheduler, common_prefix_len=EXTENT, failed_block_idx=0
    )
    plan = scheduler.recovery_plans[x.request_id]
    assert plan.region_span == (0, BS)
    generation = scheduler._req_transfer_generation[x.request_id]

    out = scheduler.schedule()

    assert out.num_scheduled_tokens == {
        a.request_id: 1,
        b.request_id: 1,
        x.request_id: BS,
        c.request_id: 100,
    }
    assert list(out.repair_works) == [x.request_id]
    assert out.repair_works[x.request_id].expected_write_block_ids == (
        block_ids_of(scheduler, x)[0],
    )
    assert plan.state == "ADMITTED"
    assert scheduler._req_transfer_generation[x.request_id] == generation
    assert scheduler._delayed_repair_txn_pubs == {x.request_id}
    assert not any(published_x_blocks(scheduler, x))

    # An independent request with the same prefix matches nothing of X
    # while the verdict is absent.
    other = create_request(num_tokens=3328, common_prefix_len=EXTENT)
    scheduler.add_request(other)
    scheduler.schedule()
    assert not set(block_ids_of(scheduler, other)) & set(block_ids_of(scheduler, x))

    verdict = commit_verdict(x, out) if committed else refused_verdict(x, out)
    deliver_step_output(scheduler, out, [a, b, x, c], verdicts=[verdict])

    assert scheduler.recovery_plans == {}
    assert x.num_output_tokens == 0
    assert x.num_output_placeholders == 0
    assert scheduler._delayed_repair_txn_pubs == set()
    published = EXTENT // BS if committed else 0
    assert published_x_blocks(scheduler, x) == [
        i < published for i in range(len(block_ids_of(scheduler, x)))
    ]
    resume = scheduler.schedule()
    assert resume.repair_works is None
    assert resume.num_scheduled_tokens[x.request_id] == x.num_tokens - (
        EXTENT if committed else 0
    )


# ---------------------------------------------------------------------------
# Identity under the batch queue's interleaving
# ---------------------------------------------------------------------------


def decoders() -> tuple:
    """Two requests that decode for the whole scenario."""
    return (
        create_request(num_tokens=10, max_tokens=16),
        create_request(num_tokens=10, max_tokens=16),
    )


def start_async_loads(scheduler, healthy, damaged):
    """The healthy requests and the damaged ones are added, and the
    asynchronous external loads of the damaged ones start in the healthy
    requests' prefill step. Returns that step."""
    for request in (*healthy, *damaged):
        scheduler.add_request(request)
    admit_async_external_hit(scheduler, damaged[0], EXTENT)
    answer = scheduler.connector.get_num_new_matched_tokens.side_effect
    ids = {request.request_id for request in damaged}
    scheduler.connector.get_num_new_matched_tokens.side_effect = lambda req, arg: (
        (EXTENT, True) if req.request_id in ids else answer(req, arg)
    )
    load = scheduler.schedule()
    assert load.num_scheduled_tokens == {request.request_id: 10 for request in healthy}
    assert all(
        request.status == RequestStatus.WAITING_FOR_REMOTE_KVS for request in damaged
    )
    return load


def load_failure_evidence(scheduler, damaged):
    """The aggregated worker output that ends the damaged requests' loads:
    finished_recving, one blockwise failure report per damaged request (all
    layers of its 96th block) and the rank's terminal attestation of each
    attempt."""
    reports = [blockwise_fault(scheduler, request) for request in damaged]
    failed = len(reports[0].observed_failed_layers)
    evidence = create_model_runner_output(reqs=[], use_eos=False)
    evidence.kv_connector_output = KVConnectorOutput(
        finished_recving={request.request_id for request in damaged},
        load_failure_reports=reports,
        load_attestations=[
            _terminal_attestation(
                request.request_id,
                loaded=192 - failed,
                failed=failed,
                certified=192 - failed,
                generation=scheduler._req_transfer_generation[request.request_id],
            )
            for request in damaged
        ],
    )
    return evidence.kv_connector_output


def failed_async_load(scheduler, healthy, damaged):
    """start_async_loads plus the healthy rows' tokens of that step, so the
    evidence output is ready to be delivered: returns (step, evidence)."""
    load = start_async_loads(scheduler, healthy, damaged)
    evidence = create_model_runner_output(reqs=list(healthy), use_eos=False)
    evidence.kv_connector_output = load_failure_evidence(scheduler, damaged)
    return load, evidence


@pytest.mark.parametrize("earlier_verdicts", [None, "stale"])
def test_earlier_output_between_the_mixed_admission_and_its_verdict(earlier_verdicts):
    """The batch queue's interleaving, at the scheduler: after the mixed
    step M is admitted, the output of the step scheduled BEFORE M is
    processed, then M's own. That earlier output is not the verdict: it
    neither retires the pending publication nor judges the plan, also
    when it carries a stale echo of M's verdict. M's own output then
    commits the plan and publishes exactly the confirmed extent."""
    scheduler = make_mixed_async_scheduler()
    a, b = decoders()
    x = create_request(num_tokens=3328, common_prefix_len=EXTENT)
    load, evidence = failed_async_load(scheduler, (a, b), (x,))
    earlier = scheduler.schedule()  # A, B decode; the tokens of `load` are pending
    scheduler.update_from_output(load, evidence)
    plan = scheduler.recovery_plans[x.request_id]
    c = create_request(num_tokens=100)
    scheduler.add_request(c)
    mixed = scheduler.schedule()

    assert list(mixed.repair_works) == [x.request_id]
    assert plan.state == "ADMITTED"
    assert scheduler._delayed_repair_txn_pubs == {x.request_id}
    certified = [True] * (SPAN[0] // BS)
    assert published_x_blocks(scheduler, x)[: SPAN[0] // BS] == certified
    assert not any(published_x_blocks(scheduler, x)[SPAN[0] // BS :])

    verdicts = None
    if earlier_verdicts == "stale":
        work = mixed.repair_works[x.request_id]
        verdicts = [replace(commit_verdict(x, mixed), epoch=work.epoch - 1)]
    deliver_step_output(scheduler, earlier, [a, b], verdicts=verdicts)

    assert scheduler.recovery_plans == {x.request_id: plan}
    assert plan.state == "ADMITTED"
    assert scheduler._delayed_repair_txn_pubs == {x.request_id}
    assert not any(published_x_blocks(scheduler, x)[SPAN[0] // BS :])

    deliver_step_output(
        scheduler, mixed, [a, b, x, c], verdicts=[commit_verdict(x, mixed)]
    )

    assert scheduler.recovery_plans == {}
    assert x.num_computed_tokens == EXTENT
    assert x.num_output_tokens == 0
    assert scheduler._delayed_repair_txn_pubs == set()
    assert published_x_blocks(scheduler, x) == [
        i < EXTENT // BS for i in range(len(block_ids_of(scheduler, x)))
    ]
    assert a.num_output_tokens == 3 and b.num_output_tokens == 3


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_two_unrelated_repairs_progress_independently_in_mixed_steps(order):
    """Two damaged requests, two mixed steps in a row (one repair per
    step), both admitted before either verdict is processed. Each verdict
    commits its own plan and publishes its own request's extent whatever
    the order the outputs are processed in; the healthy rows keep their
    tokens from both steps."""
    scheduler = make_mixed_async_scheduler()
    a, b = decoders()
    x1 = create_request(num_tokens=3328)
    x2 = create_request(num_tokens=3328)
    load, evidence = failed_async_load(scheduler, (a, b), (x1, x2))
    scheduler.update_from_output(load, evidence)
    plans = [
        scheduler.recovery_plans[x1.request_id],
        scheduler.recovery_plans[x2.request_id],
    ]

    first = scheduler.schedule()
    second = scheduler.schedule()

    assert list(first.repair_works) == [x1.request_id]
    assert list(second.repair_works) == [x2.request_id]
    assert [plan.state for plan in plans] == ["ADMITTED", "ADMITTED"]
    assert scheduler._delayed_repair_txn_pubs == {x1.request_id, x2.request_id}
    steps = [(x1, first), (x2, second)]
    committed = [False, False]

    for index in order:
        request, step = steps[index]
        deliver_step_output(
            scheduler, step, [a, b, request], verdicts=[commit_verdict(request, step)]
        )
        committed[index] = True
        for (other, _), done in zip(steps, committed):
            assert published_x_blocks(scheduler, other) == [
                i < (EXTENT if done else SPAN[0]) // BS
                for i in range(len(block_ids_of(scheduler, other)))
            ]

    assert scheduler.recovery_plans == {}
    assert scheduler._delayed_repair_txn_pubs == set()
    assert x1.num_output_tokens == x2.num_output_tokens == 0
    assert a.num_output_tokens == 3 and b.num_output_tokens == 3


def test_abort_inside_a_mixed_step_holds_the_blocks_until_its_output():
    """The owner is cancelled while its mixed step is in flight. The worker
    may still be writing the span, so the blocks stay owned until the
    mixed step's output is processed. The late committed verdict publishes
    nothing for the cancelled request, the healthy rows' tokens of the
    same output still land, and exactly the unshared blocks return to the
    pool, once."""
    scheduler = make_mixed_async_scheduler()
    a, b = decoders()
    x = create_request(num_tokens=3328, common_prefix_len=EXTENT)
    load, evidence = failed_async_load(scheduler, (a, b), (x,))
    scheduler.update_from_output(load, evidence)
    mixed = scheduler.schedule()
    plan = scheduler.recovery_plans[x.request_id]
    assert plan.state == "ADMITTED"
    x_blocks = block_ids_of(scheduler, x)
    pool = scheduler.kv_cache_manager.block_pool

    scheduler.finish_requests(x.request_id, RequestStatus.FINISHED_ABORTED)

    assert x.request_id not in scheduler.recovery_plans
    assert all(pool.blocks[bid].ref_cnt == 1 for bid in x_blocks)
    free_before_retry = pool.free_block_queue.num_free_blocks

    # A retry with the same prefix matches the certified prefix only.
    retry = create_request(num_tokens=3328, common_prefix_len=EXTENT)
    scheduler.add_request(retry)
    scheduler.schedule()
    assert set(block_ids_of(scheduler, retry)) & set(x_blocks) == set(
        x_blocks[: SPAN[0] // BS]
    )
    free_with_retry = pool.free_block_queue.num_free_blocks
    assert free_with_retry < free_before_retry  # nothing of the span was reused

    deliver_step_output(
        scheduler, mixed, [a, b, x], verdicts=[commit_verdict(x, mixed)]
    )

    assert scheduler._delayed_repair_txn_pubs == set()
    assert all(pool.blocks[bid].block_hash is None for bid in x_blocks[SPAN[0] // BS :])
    assert pool.free_block_queue.num_free_blocks == free_with_retry + (
        len(x_blocks) - SPAN[0] // BS
    )
    assert x.num_output_tokens == 0
    assert a.num_output_tokens == 2 and b.num_output_tokens == 2


def test_sync_claim_inside_the_mixed_batch_is_judged_by_its_own_step():
    """A healthy sync external claim (prefill row of the mixed step) and
    the repair of the same step are two transactions with two identities.
    The step scheduled ahead -- and an independent request looked up in
    it -- sees neither: the claim's blocks stay unpublished and X's span
    stays private. The mixed step's own output, carrying X's verdict and
    the claim's certification, commits the plan and publishes the claim."""
    scheduler = make_mixed_async_scheduler()
    a, b = decoders()
    x = create_request(num_tokens=3328, common_prefix_len=EXTENT)
    for request in (a, b, x):
        scheduler.add_request(request)
    admit_sync_external_hit(scheduler, x, EXTENT)
    out = scheduler.schedule()
    deliver_faults(scheduler, out, [a, b, x], [(x, blockwise_fault(scheduler, x))])
    plan = scheduler.recovery_plans[x.request_id]

    claim = create_request(num_tokens=3328, common_prefix_len=EXTENT)
    scheduler.add_request(claim)
    answer = scheduler.connector.get_num_new_matched_tokens.side_effect
    scheduler.connector.get_num_new_matched_tokens.side_effect = lambda req, arg: (
        (EXTENT, False) if req is claim else answer(req, arg)
    )
    mixed = scheduler.schedule()

    assert mixed.num_scheduled_tokens[claim.request_id] == 3328 - EXTENT
    assert scheduler._delayed_sync_claim_pubs == {claim.request_id}
    assert scheduler._delayed_repair_txn_pubs == {x.request_id}
    assert plan.state == "ADMITTED"

    scheduler.schedule()  # the step scheduled ahead
    other = create_request(num_tokens=3328, common_prefix_len=EXTENT)
    scheduler.add_request(other)
    scheduler.schedule()
    other_blocks = set(block_ids_of(scheduler, other))
    # Neither the claim nor anything of X is matchable before their own
    # step's output (X's claim failed, so even its prefix is unpublished).
    assert not other_blocks & set(block_ids_of(scheduler, claim))
    assert not other_blocks & set(block_ids_of(scheduler, x))
    assert not any(published_x_blocks(scheduler, x))

    evidence = KVConnectorOutput(
        load_attestations=[_claim_attestation(scheduler, claim)],
    )
    deliver_step_output(
        scheduler,
        mixed,
        [a, b, x, claim],
        verdicts=[commit_verdict(x, mixed)],
        evidence=evidence,
    )

    assert scheduler.recovery_plans == {}
    assert x.num_computed_tokens == EXTENT
    assert x.num_output_tokens == 0
    assert claim.request_id not in scheduler._untrusted_external_reqs
    assert scheduler._delayed_sync_claim_pubs == set()
    assert scheduler._delayed_repair_txn_pubs == set()
    pool = scheduler.kv_cache_manager.block_pool
    claim_blocks = block_ids_of(scheduler, claim)
    assert [pool.blocks[bid].block_hash is not None for bid in claim_blocks] == [
        i < 3328 // BS for i in range(len(claim_blocks))
    ]
    assert len(claim.output_token_ids) == 1
    assert a.num_output_tokens == 2 and b.num_output_tokens == 2


def test_tp_aggregated_mixed_output_applies_the_verdict_once():
    """Every TP rank's worker answers the mixed step with the same
    verdict beside its copy of the sampled tokens. The output aggregator
    concatenates the per-rank verdict lists and keeps rank 0's tokens; the
    scheduler commits the plan once and consumes the healthy rows' tokens
    of that one output."""
    scheduler = make_mixed_async_scheduler()
    a, b, c, x = running_owner(scheduler)
    out = scheduler.schedule()
    verdict = commit_verdict(x, out)

    def rank_output():
        output = create_model_runner_output(reqs=[a, b, x, c], use_eos=False)
        # The conforming mixed shape: no token for the repaired row nor
        # for an intermediate prefill chunk.
        output.sampled_token_ids = [[7], [7], [], []]
        output.kv_connector_output = KVConnectorOutput(repair_results=[verdict])
        return output

    aggregated = KVOutputAggregator(expected_finished_count=2).aggregate(
        [rank_output(), rank_output()], output_rank=0
    )

    assert aggregated.kv_connector_output.repair_results == [verdict, verdict]
    assert aggregated.sampled_token_ids == [[7], [7], [], []]
    scheduler.update_from_output(out, aggregated)

    assert scheduler.recovery_plans == {}
    assert x.num_computed_tokens == EXTENT
    assert x.num_output_tokens == 0
    assert x.num_output_placeholders == 0
    assert scheduler._delayed_repair_txn_pubs == set()
    assert published_x_blocks(scheduler, x) == [
        i < EXTENT // BS for i in range(len(block_ids_of(scheduler, x)))
    ]
    assert a.num_output_tokens == 2 and b.num_output_tokens == 2
    assert a.num_output_placeholders == b.num_output_placeholders == 0
