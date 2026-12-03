# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The mixed full-forward repair step through the real Scheduler.

With the class-level switch on (REPAIR_MIXED_FORWARD, the harness
subclass below) a full-depth recovery plan no longer freezes ordinary
work: the damaged request is admitted in its running-queue position (or,
after an asynchronous load, at its promotion from the waiting queue) with
exactly its repair span, the repair tokens and the plan's charge are
paid from the ordinary step budgets, healthy requests ride the same
step, and the step's verdict is consumed exactly as on an exclusive
repair-only step -- the repaired request yields no token.

Every scenario starts from a real connector report (a blockwise load
failure on all layers of one block), so the plan, its charge and its
write set are the scheduler's own products; only the connector and the
runner output are fakes.
"""

from dataclasses import replace

import pytest
import torch

from tests.v1.core.test_scheduler_repair_budget import (
    _terminal_attestation,
    admit_async_external_hit,
    admit_sync_external_hit,
    make_scheduler,
)
from tests.v1.kv_connector.unit.utils import (
    create_model_runner_output,
    create_request,
    create_vllm_config,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import RecoveryPlan, Scheduler
from tests.v1.core.utils import new_kv_cache_group
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
)
from vllm.v1.outputs import (
    KVConnectorOutput,
    KVLoadFailureReport,
    RepairResultReport,
)
from vllm.v1.request import RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

BS = 16  # fixture block_size
N_LAYERS = 16
BUDGET = 4096
EXTENT = 3072  # the damaged request's external claim (the commit target)
SPAN = (96 * BS, 97 * BS)  # the failed block
N_EFF = SPAN[1] - SPAN[0]


class MixedScheduler(Scheduler):
    """The harness shape: the class-level switch, turned on by a subclass."""

    REPAIR_MIXED_FORWARD = True


def build_mixed_scheduler(
    scheduler_cls: type[Scheduler],
    *,
    async_scheduling: bool = False,
    max_num_batched_tokens: int = BUDGET,
):
    """The repair-policy scheduler built like the published fixture
    (create_scheduler), as the given switch-carrying subclass."""
    vllm_config = create_vllm_config(
        model="facebook/opt-125m",
        hf_overrides={"num_hidden_layers": N_LAYERS, "max_position_embeddings": 8192},
        max_num_batched_tokens=max_num_batched_tokens,
        kv_load_failure_policy="repair",
    )
    vllm_config.scheduler_config.async_scheduling = async_scheduling
    block_size = vllm_config.cache_config.block_size
    num_blocks = 10000  # enough to hold every request of the scenarios
    vllm_config.cache_config.num_gpu_blocks = num_blocks
    return scheduler_cls(
        vllm_config=vllm_config,
        kv_cache_config=KVCacheConfig(
            num_blocks=num_blocks,
            kv_cache_tensors=[],
            kv_cache_groups=[
                new_kv_cache_group(
                    ["layer"], AttentionSpec(
                        block_size=block_size,
                        num_kv_heads=1,
                        head_size=1,
                        dtype=torch.float32,
                    ),
                )
            ],
        ),
        collect_stats=True,
        structured_output_manager=StructuredOutputManager(vllm_config),
        block_size=block_size,
        hash_block_size=None,
    )


def make_mixed_scheduler(**kwargs) -> MixedScheduler:
    """The switch-on subclass under synchronous scheduling."""
    return build_mixed_scheduler(MixedScheduler, **kwargs)


def blockwise_fault(
    scheduler: Scheduler,
    request,
    rollback_blocks: int | None = None,
    layers: list[int] | None = None,
    healthy_above_span: bool = True,
    failed_block: int = 96,
) -> KVLoadFailureReport:
    """A blockwise load failure of one block on the given layers (all of
    them by default), certified by the reporting rank. The rollback
    boundary is the failed block's start unless given."""
    (block_ids,) = scheduler.kv_cache_manager.get_block_ids(request.request_id)
    return KVLoadFailureReport(
        request_id=request.request_id,
        failed_block_ids=[block_ids[failed_block]],
        token_span=(failed_block * BS, (failed_block + 1) * BS),
        rollback_boundary=(failed_block if rollback_blocks is None else rollback_blocks)
        * BS,
        observed_failed_layers=(
            list(range(N_LAYERS)) if layers is None else list(layers)
        ),
        healthy_above_span=healthy_above_span,
        restored_extent=EXTENT,
        source_rank=0,
        transfer_generation=scheduler._req_transfer_generation[request.request_id],
    )


def deliver_faults(scheduler: Scheduler, out, reqs: list, faults: list) -> None:
    """update_from_output carrying one failure report per damaged request
    with its attestation; every other scheduled request samples."""
    output = create_model_runner_output(reqs=list(reqs), use_eos=False)
    output.kv_connector_output = KVConnectorOutput(
        load_failure_reports=[report for _request, report in faults],
        # The conforming evidence per damaged request, stamped with the
        # attempt's identity: the (block, layer) cells the report names
        # failed, every other one of the 192 loaded and certified.
        load_attestations=[
            _terminal_attestation(
                request.request_id,
                loaded=192
                - (
                    failed := len(report.failed_block_ids)
                    * len(report.observed_failed_layers)
                ),
                failed=failed,
                certified=192 - failed,
                generation=scheduler._req_transfer_generation[request.request_id],
            )
            for request, report in faults
        ],
    )
    scheduler.update_from_output(out, output)


def sampled_tokens(reqs: list) -> list[list[int]]:
    """What a conforming runner delivers: one token for a decode or a
    final prompt chunk, none for an intermediate chunk (the repair rows
    of a damaged request are always an intermediate chunk)."""
    return [
        [0] if request.num_computed_tokens >= request.num_tokens else []
        for request in reqs
    ]


def deliver_step_output(
    scheduler: Scheduler,
    out,
    reqs: list,
    *,
    verdicts: list | None = None,
    evidence: KVConnectorOutput | None = None,
    **tokens,
) -> dict:
    """update_from_output of a step whose runner output names `reqs` in
    the conforming shape; `tokens` overrides per request id. The repair
    verdicts ride the connector output, beside `evidence` (the transfer
    evidence of the same step's outputs) when a test supplies it."""
    output = create_model_runner_output(reqs=list(reqs), use_eos=False)
    output.sampled_token_ids = [
        tokens.get(request.request_id, default)
        for request, default in zip(reqs, sampled_tokens(reqs))
    ]
    if evidence is None:
        evidence = KVConnectorOutput()
    if verdicts:
        evidence.repair_results = list(verdicts)
    output.kv_connector_output = evidence
    return scheduler.update_from_output(out, output)


def mixed_scenario(
    scheduler: Scheduler,
    *,
    c_len: int = 4000,
    decode_max_tokens: int = 8,
    common_prefix_len: int = 0,
    **fault_kwargs,
):
    """Step 1: the decodes A and B sample once, the damaged X takes a sync
    external hit whose report installs its plan, the prefill C waits."""
    a = create_request(num_tokens=10, max_tokens=decode_max_tokens)
    b = create_request(num_tokens=10, max_tokens=decode_max_tokens)
    x = create_request(num_tokens=3328, common_prefix_len=common_prefix_len)
    for request in (a, b, x):
        scheduler.add_request(request)
    admit_sync_external_hit(scheduler, x, EXTENT)
    out = scheduler.schedule()
    deliver_faults(
        scheduler, out, [a, b, x], [(x, blockwise_fault(scheduler, x, **fault_kwargs))]
    )
    assert x.request_id in scheduler.recovery_plans
    assert x.num_output_tokens == 0
    assert a.num_output_tokens == b.num_output_tokens == 1
    c = create_request(num_tokens=c_len)
    scheduler.add_request(c)
    return a, b, c, x


def commit_verdict(x, out) -> RepairResultReport:
    """The worker verdict of a clean full-depth execution of x's work."""
    work = out.repair_works[x.request_id]
    return RepairResultReport(
        request_id=x.request_id,
        plan_id=work.plan_id,
        epoch=work.epoch,
        structural_check=True,
        executed_layers=N_LAYERS,
        span=work.repair_span,
    )


def refused_verdict(x, out) -> RepairResultReport:
    """The worker verdict of a refused execution of x's work."""
    work = out.repair_works[x.request_id]
    return RepairResultReport(
        request_id=x.request_id,
        plan_id=work.plan_id,
        epoch=work.epoch,
        structural_check=False,
        executed_layers=0,
        span=work.repair_span,
        aborted=True,
    )


def block_hashes(scheduler: Scheduler, request) -> list:
    (block_ids,) = scheduler.kv_cache_manager.get_block_ids(request.request_id)
    pool = scheduler.kv_cache_manager.block_pool
    return [pool.blocks[bid].block_hash for bid in block_ids]


def test_mixed_step_composes_repair_with_decodes_and_prefill():
    """X gets exactly its repair span in the SAME step as the decodes A
    and B and the prefill C; the repair tokens and the plan's charge are
    paid from the step budget (C receives what is left of it), and the
    work descriptor still rides the scheduler output at full depth."""
    scheduler = make_mixed_scheduler()
    a, b, c, x = mixed_scenario(scheduler)
    plan = scheduler.recovery_plans[x.request_id]
    surcharge = plan.est_equivalent_tokens - N_EFF
    assert plan.layer_end == N_LAYERS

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
    # The budget left for C after A, B, the span and the plan's charge.
    assert out.num_scheduled_tokens[c.request_id] == BUDGET - 2 - N_EFF - surcharge
    assert out.total_num_scheduled_tokens == BUDGET - surcharge

    assert list(out.repair_works) == [x.request_id]
    work = out.repair_works[x.request_id]
    assert work.repair_span == plan.region_span == SPAN
    assert work.layer_end == N_LAYERS
    assert work.restored_extent == EXTENT
    assert (work.plan_id, work.epoch) == (plan.plan_id, plan.admitted_step)
    (block_ids,) = scheduler.kv_cache_manager.get_block_ids(x.request_id)
    assert work.expected_write_block_ids == (block_ids[96],)
    assert plan.state == "ADMITTED"
    # The optimistic advance covers exactly the span.
    assert x.num_computed_tokens == SPAN[1]
    assert x.request_id in out.rewound_req_ids
    # The repaired rows reserve no output placeholder.
    assert x.num_output_placeholders == 0
    # Nothing of the transaction is matchable before the verdict.
    assert x.request_id in scheduler._delayed_repair_txn_pubs
    assert not any(block_hashes(scheduler, x))


def test_mixed_repair_deferred_whole_when_budget_too_small():
    """The region is atomic: when the budget left by the running work is
    smaller than the span, X is deferred whole (the plan stays pending,
    one deferral ticked) while A, B and C keep their tokens; X is
    admitted in the first later step whose budget funds it."""
    rollback_blocks = 80
    n_eff = SPAN[1] - rollback_blocks * BS
    charge = n_eff + N_LAYERS * Scheduler.REPAIR_LAYER_EQ_TOKENS
    # The plan's published charge beside its span leaves room for ONE
    # more token in the step: two decodes defer X, one does not.
    scheduler = make_mixed_scheduler(max_num_batched_tokens=charge + n_eff + 1)
    a, b, c, x = mixed_scenario(
        scheduler,
        c_len=1000,
        decode_max_tokens=2,
        rollback_blocks=rollback_blocks,
    )
    plan = scheduler.recovery_plans[x.request_id]
    assert (plan.n_eff, plan.est_equivalent_tokens) == (n_eff, charge)

    out = scheduler.schedule()

    assert x.request_id not in out.num_scheduled_tokens
    assert out.repair_works is None
    assert out.num_scheduled_tokens == {
        a.request_id: 1,
        b.request_id: 1,
        c.request_id: 1000,
    }
    assert plan.state == "DETECTED"
    assert plan.num_deferrals == 1
    assert x.num_computed_tokens == rollback_blocks * BS
    # A and B reach max_tokens on this step; C finishes its prompt.
    deliver_step_output(scheduler, out, [a, b, c])

    out = scheduler.schedule()

    assert out.repair_works is not None
    assert plan.state == "ADMITTED"
    assert out.num_scheduled_tokens == {x.request_id: n_eff, c.request_id: 1}


def test_mixed_verdict_commit_consumes_no_repair_tokens():
    """The commit advances X to the plan's post-commit extent without a
    token, A, B and C consume exactly their own outputs, the publication
    transaction publishes only the committed extent, and X resumes as an
    ordinary request on the next step."""
    scheduler = make_mixed_scheduler()
    a, b, c, x = mixed_scenario(scheduler)
    plan = scheduler.recovery_plans[x.request_id]

    out = scheduler.schedule()
    outputs = deliver_step_output(
        scheduler, out, [a, b, x, c], verdicts=[commit_verdict(x, out)]
    )

    assert scheduler.recovery_plans == {}
    assert x.num_computed_tokens == plan.post_commit_extent(True) == EXTENT
    assert x.num_output_tokens == 0
    assert x.num_output_placeholders == 0
    assert x.num_in_flight_tokens == 0
    # The healthy requests: two sampled tokens for the decodes, the
    # intermediate prefill chunk consumed with no token yet.
    assert a.num_output_tokens == 2 and b.num_output_tokens == 2
    assert a.num_in_flight_tokens == b.num_in_flight_tokens == 0
    assert c.num_output_tokens == 0
    assert c.num_computed_tokens == out.num_scheduled_tokens[c.request_id]
    assert c.num_in_flight_tokens == 0
    assert {o.request_id for o in outputs[0].outputs} == {
        a.request_id,
        b.request_id,
    }
    # The transaction published exactly the committed extent.
    assert scheduler._delayed_repair_txn_pubs == set()
    hashes = block_hashes(scheduler, x)
    assert [hash is not None for hash in hashes] == [
        i < EXTENT // BS for i in range(len(hashes))
    ]

    out = scheduler.schedule()
    assert out.repair_works is None
    assert out.num_scheduled_tokens[x.request_id] == x.num_tokens - EXTENT
    assert x.request_id in out.rewound_req_ids


def test_mixed_verdict_abort_takes_recompute_fallback():
    """A refused verdict truncates X to the plan's abort extent (the
    ordinary rollback-recompute reschedule owns it) and evicts the failed
    span; the healthy requests' outputs of the same step are consumed."""
    scheduler = make_mixed_scheduler()
    a, b, c, x = mixed_scenario(scheduler)
    plan = scheduler.recovery_plans[x.request_id]

    out = scheduler.schedule()
    deliver_step_output(
        scheduler, out, [a, b, x, c], verdicts=[refused_verdict(x, out)]
    )

    assert scheduler.recovery_plans == {}
    assert x.num_computed_tokens == plan.abort_extent == SPAN[0]
    assert x.num_output_tokens == 0
    assert x.num_in_flight_tokens == 0
    assert a.num_output_tokens == 2 and b.num_output_tokens == 2
    assert c.num_computed_tokens == out.num_scheduled_tokens[c.request_id]
    assert scheduler._delayed_repair_txn_pubs == set()
    assert not any(block_hashes(scheduler, x))

    out = scheduler.schedule()
    assert out.repair_works is None
    assert out.num_scheduled_tokens[x.request_id] == x.num_tokens - SPAN[0]


@pytest.mark.parametrize("shape", ["missing", "stale", "duplicate"])
def test_mixed_step_fails_safe_without_a_live_verdict(shape):
    """A missing or entirely stale verdict never leaves the plan admitted:
    the missing-verdict fail-safe aborts it (the recompute fallback)
    while the healthy outputs of the step are processed. A duplicated
    verdict is consumed exactly once."""
    scheduler = make_mixed_scheduler()
    a, b, c, x = mixed_scenario(scheduler)

    out = scheduler.schedule()
    verdict = commit_verdict(x, out)
    verdicts = {
        "missing": None,
        # A stale echo: the previous step's epoch.
        "stale": [replace(verdict, epoch=verdict.epoch - 1)],
        # TP aggregation repeats a verdict across ranks.
        "duplicate": [verdict, verdict],
    }[shape]
    deliver_step_output(scheduler, out, [a, b, x, c], verdicts=verdicts)

    expected = EXTENT if shape == "duplicate" else SPAN[0]
    assert scheduler.recovery_plans == {}
    assert x.num_computed_tokens == expected
    assert x.num_in_flight_tokens == 0
    assert x.num_output_tokens == 0
    assert a.num_output_tokens == 2 and b.num_output_tokens == 2
    assert c.num_computed_tokens == out.num_scheduled_tokens[c.request_id]
    assert scheduler._delayed_repair_txn_pubs == set()
    out = scheduler.schedule()
    assert out.repair_works is None
    assert out.num_scheduled_tokens[x.request_id] == x.num_tokens - expected


def test_mixed_step_suppresses_a_token_delivered_for_the_repair_request():
    """A non-conforming runner that samples a token on X's repair rows
    cannot feed it to the request: the scheduler consumes no token for
    the repaired request and the verdict still settles the plan."""
    scheduler = make_mixed_scheduler()
    a, b, c, x = mixed_scenario(scheduler)

    out = scheduler.schedule()
    deliver_step_output(
        scheduler,
        out,
        [a, b, x, c],
        verdicts=[commit_verdict(x, out)],
        **{x.request_id: [7]},
    )

    assert x.num_output_tokens == 0
    assert x.num_computed_tokens == EXTENT
    assert a.num_output_tokens == 2 and b.num_output_tokens == 2
    assert scheduler.recovery_plans == {}


def test_two_pending_plans_admit_one_repair_per_step():
    """Two damaged requests never share a step: the first (running-queue
    order) rides the mixed step, the second stays pending for the next
    step, and ordinary work is served in both steps."""
    scheduler = make_mixed_scheduler()
    a = create_request(num_tokens=10, max_tokens=8)
    b = create_request(num_tokens=10, max_tokens=8)
    x1 = create_request(num_tokens=3328)
    x2 = create_request(num_tokens=3328)
    for request in (a, b, x1, x2):
        scheduler.add_request(request)
    admit_sync_external_hit(scheduler, x1, EXTENT)
    answer = scheduler.connector.get_num_new_matched_tokens.side_effect
    scheduler.connector.get_num_new_matched_tokens.side_effect = lambda req, _: (
        (EXTENT, False) if req is x2 else answer(req, _)
    )
    out = scheduler.schedule()
    deliver_faults(
        scheduler,
        out,
        [a, b, x1, x2],
        [(x1, blockwise_fault(scheduler, x1)), (x2, blockwise_fault(scheduler, x2))],
    )
    plan1 = scheduler.recovery_plans[x1.request_id]
    plan2 = scheduler.recovery_plans[x2.request_id]
    assert plan1.state == plan2.state == "DETECTED"

    out = scheduler.schedule()

    assert list(out.repair_works) == [x1.request_id]
    assert plan1.state == "ADMITTED"
    assert plan2.state == "DETECTED"
    assert plan2.num_deferrals == 1
    assert out.num_scheduled_tokens == {
        a.request_id: 1,
        b.request_id: 1,
        x1.request_id: N_EFF,
    }
    deliver_step_output(scheduler, out, [a, b, x1], verdicts=[commit_verdict(x1, out)])
    assert x1.num_computed_tokens == EXTENT

    out = scheduler.schedule()

    assert list(out.repair_works) == [x2.request_id]
    assert plan2.state == "ADMITTED"
    assert out.num_scheduled_tokens[x2.request_id] == N_EFF
    assert out.num_scheduled_tokens[a.request_id] == 1


def test_partial_layer_plan_keeps_the_exclusive_step():
    """The mixed path is for a full-depth repair only: under the switch a
    plan whose layer_end is below the model depth still freezes ordinary
    work and takes the exclusive repair-only step, exactly as published;
    ordinary work resumes after the verdict."""
    scheduler = make_mixed_scheduler()
    a, b, c, x = mixed_scenario(scheduler, layers=[3])
    plan = scheduler.recovery_plans[x.request_id]
    assert plan.layer_end == 4

    out = scheduler.schedule()

    assert out.num_scheduled_tokens == {x.request_id: plan.n_eff}
    assert out.repair_works[x.request_id].layer_end == 4
    assert a.num_computed_tokens == b.num_computed_tokens == 10  # held
    verdict = refused_verdict(x, out)
    deliver_step_output(scheduler, out, [x], verdicts=[verdict])

    out = scheduler.schedule()
    assert out.repair_works is None
    assert out.num_scheduled_tokens[a.request_id] == 1
    assert out.num_scheduled_tokens[b.request_id] == 1
    assert c.request_id in out.num_scheduled_tokens


def test_switch_off_keeps_the_exclusive_step():
    """Control: the default scheduler (no subclass) composes nothing --
    a full-depth plan freezes A, B and C for its exclusive step."""
    assert Scheduler.REPAIR_MIXED_FORWARD is False
    scheduler = make_scheduler(kv_load_failure_policy="repair")
    a, b, c, x = mixed_scenario(scheduler)

    out = scheduler.schedule()

    assert list(out.num_scheduled_tokens) == [x.request_id]
    assert out.repair_works[x.request_id].layer_end == N_LAYERS


def test_uncertified_above_span_commit_lands_on_the_plan_extent():
    """The commit reads its resume position from the plan: without the
    report's certification of the above-span extent the commit stops at
    the span end, and the ordinary resume recomputes the rest."""
    scheduler = make_mixed_scheduler()
    a, b, c, x = mixed_scenario(scheduler, healthy_above_span=False)
    plan = scheduler.recovery_plans[x.request_id]
    assert plan.post_commit_extent(plan.healthy_above_span) == SPAN[1]

    out = scheduler.schedule()
    deliver_step_output(scheduler, out, [a, b, x, c], verdicts=[commit_verdict(x, out)])

    assert x.num_computed_tokens == SPAN[1]
    out = scheduler.schedule()
    assert out.num_scheduled_tokens[x.request_id] == x.num_tokens - SPAN[1]


def test_recovery_plan_region_seams():
    """The P2 seams: the admission cap, the post-commit extent, the abort
    extent and the verdict identity are read from the plan, never from
    a hardcoded span end or restoration target."""
    plan = RecoveryPlan(
        request_id="req",
        repair_span=(1280, 1552),
        est_equivalent_tokens=784,
        layer_end=N_LAYERS,
        restored_extent=EXTENT,
        plan_id=7,
        admitted_step=12,
        state="ADMITTED",
    )
    assert plan.region_span == (1280, 1552)
    assert plan.n_eff == 272
    assert plan.post_commit_extent(healthy_above_span=True) == EXTENT
    assert plan.post_commit_extent(healthy_above_span=False) == 1552
    assert plan.abort_extent == 1280

    def verdict(**overrides) -> RepairResultReport:
        fields = dict(
            request_id="req",
            plan_id=7,
            epoch=12,
            structural_check=True,
            executed_layers=N_LAYERS,
            span=(1280, 1552),
        )
        return RepairResultReport(**{**fields, **overrides})

    assert plan.echoes_identity(verdict())
    # Every identity component is load-bearing.
    assert not plan.echoes_identity(verdict(request_id="other"))
    assert not plan.echoes_identity(verdict(plan_id=8))
    assert not plan.echoes_identity(verdict(epoch=11))
    assert not plan.echoes_identity(verdict(span=(1280, 1568)))


def waiting_queue_scenario(
    scheduler: Scheduler,
    *,
    common_prefix_len: int = 0,
    failed_block_idx: int = 96,
):
    """The asynchronous-load shape: X's external load is started, the
    failure evidence arrives with the transfer's end, and the plan's
    owner waits in a queue (it is promoted on the next step) while A and
    B decode and C waits behind it."""
    a = create_request(num_tokens=10, max_tokens=8)
    b = create_request(num_tokens=10, max_tokens=8)
    x = create_request(num_tokens=3328, common_prefix_len=common_prefix_len)
    for request in (a, b, x):
        scheduler.add_request(request)
    admit_async_external_hit(scheduler, x, EXTENT)
    out1 = scheduler.schedule()
    assert out1.num_scheduled_tokens == {a.request_id: 10, b.request_id: 10}
    assert x.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    report = blockwise_fault(scheduler, x, failed_block=failed_block_idx)
    failed = len(report.failed_block_ids) * len(report.observed_failed_layers)
    output = create_model_runner_output(reqs=[a, b], use_eos=False)
    output.kv_connector_output = KVConnectorOutput(
        finished_recving={x.request_id},
        load_failure_reports=[report],
        load_attestations=[
            _terminal_attestation(
                x.request_id,
                loaded=192 - failed,
                failed=failed,
                certified=192 - failed,
                generation=scheduler._req_transfer_generation[x.request_id],
            )
        ],
    )
    scheduler.update_from_output(out1, output)
    plan = scheduler.recovery_plans[x.request_id]
    assert plan.layer_end == N_LAYERS and plan.state == "DETECTED"
    c = create_request(num_tokens=100)
    scheduler.add_request(c)
    return a, b, c, x


def test_waiting_queue_plan_rides_the_mixed_step_under_the_switch():
    """A plan whose owner waits in a queue (the asynchronous-load shape)
    shares its step like a running owner: the promotion and the repair
    admission happen in one step beside the decodes A and B and the
    prefill C. The waiting-queue admission delays the transaction's
    publication exactly like the running-queue one: before the verdict
    only the content-certified prefix the promotion publishes is
    matchable, never the span's block.

    V3 kept this step exclusive because the waiting-queue admission then
    published the span at admission; both admission arms delay that
    publication now, so the owner may share the step whichever queue it
    came from.
    """
    scheduler = make_mixed_scheduler()
    a, b, c, x = waiting_queue_scenario(scheduler, common_prefix_len=EXTENT)
    plan = scheduler.recovery_plans[x.request_id]

    out = scheduler.schedule()

    assert out.num_scheduled_tokens == {
        a.request_id: 1,
        b.request_id: 1,
        x.request_id: plan.n_eff,
        c.request_id: 100,
    }
    assert out.repair_works[x.request_id].layer_end == N_LAYERS
    assert plan.state == "ADMITTED"
    assert scheduler._delayed_repair_txn_pubs == {x.request_id}
    hashes = block_hashes(scheduler, x)
    assert [hashed is not None for hashed in hashes] == [
        i < SPAN[0] // BS for i in range(len(hashes))
    ]

    # An independent request with X's prefix is looked up before the
    # verdict (one more schedule() on the synchronous scheduler): it
    # matches the certified prefix only, and the span's block stays X's.
    other = create_request(num_tokens=3328, common_prefix_len=EXTENT)
    scheduler.add_request(other)
    scheduler.schedule()
    (x_blocks,) = scheduler.kv_cache_manager.get_block_ids(x.request_id)
    (other_blocks,) = scheduler.kv_cache_manager.get_block_ids(other.request_id)
    assert set(other_blocks) & set(x_blocks) == set(x_blocks[: SPAN[0] // BS])
    pool = scheduler.kv_cache_manager.block_pool
    assert pool.blocks[x_blocks[SPAN[0] // BS]].ref_cnt == 1


def test_mixed_step_survives_an_unrelated_update_before_its_verdict():
    """Between the mixed step's schedule and its own update, an unrelated
    step's output is processed first (the batch queue interleaves them;
    the synchronous engine never does). The verdict is still pending and
    is consumed exactly once by its own step, and nothing of the
    transaction is published before it."""
    scheduler = make_mixed_scheduler()
    a, b, c, x = mixed_scenario(scheduler)
    plan = scheduler.recovery_plans[x.request_id]

    out = scheduler.schedule()
    assert plan.state == "ADMITTED"
    assert scheduler._delayed_repair_txn_pubs == {x.request_id}

    # The unrelated update: the empty output of a step that scheduled
    # nothing (every step-level pass of update_from_output runs for it).
    scheduler.update_from_output(
        SchedulerOutput.make_empty(),
        create_model_runner_output(reqs=[], use_eos=False),
    )
    assert plan.state == "ADMITTED"
    assert scheduler.recovery_plans == {x.request_id: plan}
    assert not any(block_hashes(scheduler, x))

    deliver_step_output(scheduler, out, [a, b, x, c], verdicts=[commit_verdict(x, out)])
    assert x.num_computed_tokens == EXTENT
    assert scheduler.recovery_plans == {}
    # Consumed exactly once: the same verdict again is a stale echo.
    assert scheduler._consume_repair_result(commit_verdict(x, out)) == "stale"
    assert x.num_computed_tokens == EXTENT
    assert a.num_output_tokens == 2 and b.num_output_tokens == 2
    assert c.num_computed_tokens == out.num_scheduled_tokens[c.request_id]
