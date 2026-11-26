# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Repair-only steps of the real AsyncScheduler under schedule-ahead.

Async scheduling runs the next ``schedule()`` BEFORE ``update_from_output()`` of the
previous step (queue depth 2; ``tests/v1/core/test_async_scheduler.py`` drives
the engine the same way). Every test drives the real AsyncScheduler, the real
KVCacheManager and prefix cache, and real Request objects; only the connector
(the external KV store) is a Mock, as in
``tests/v1/core/test_scheduler_repair_budget.py``.

The production guard refuses the repair policy together with async scheduling.
The tests build a harness subclass that carries the explicit permission; the
production class never sets it.
"""

import pytest
import torch

from tests.v1.core.test_scheduler_repair_budget import (
    BS,
    BUDGET,
    N_EFF,
    RESTORED,
    E,
    _structured_report,
    _terminal_attestation,
    admit_async_external_hit,
    fail_and_truncate,
    install_plan,
)
from tests.v1.kv_connector.unit.utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
)
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
)
from vllm.v1.outputs import KVConnectorOutput, RepairResultReport
from vllm.v1.request import RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

PROMPT = 3328  # a 3072-token external claim plus a 256-token local tail
CLAIM = 3072
HOLE_BLOCK = 96  # the failed store object -> repair span [96*BS, 97*BS), n_eff == BS


class _PermittedAsyncScheduler(AsyncScheduler):
    """Test-harness opt-in: the production class leaves the permission False."""

    REPAIR_ASYNC_SCHEDULING_PERMISSION = True


def _vllm_config(policy: str):
    config = create_vllm_config(
        model="facebook/opt-125m",
        hf_overrides={"num_hidden_layers": 16, "max_position_embeddings": 8192},
        max_num_batched_tokens=BUDGET,
        kv_load_failure_policy=policy,
    )
    config.scheduler_config.async_scheduling = True
    return config


def _kv_cache_config(block_size: int) -> KVCacheConfig:
    return KVCacheConfig(
        num_blocks=10000,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            )
        ],
    )


def make_async_scheduler(*, policy: str = "repair") -> AsyncScheduler:
    """``create_scheduler`` pinned to the real AsyncScheduler. With
    policy="repair" the harness subclass carries the explicit permission that
    production code never passes."""
    config = _vllm_config(policy)
    block_size = config.cache_config.block_size
    config.cache_config.num_gpu_blocks = 10000
    scheduler_cls = _PermittedAsyncScheduler if policy == "repair" else AsyncScheduler
    return scheduler_cls(
        vllm_config=config,
        kv_cache_config=_kv_cache_config(block_size),
        log_stats=True,
        structured_output_manager=StructuredOutputManager(config),
        block_size=block_size,
        hash_block_size=None,
    )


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


def _verdict(request, plan, *, committed=True, executed_layers=None):
    """A verdict echoing the admitted plan's identity."""
    return RepairResultReport(
        request_id=request.request_id,
        plan_id=plan.plan_id,
        epoch=plan.admitted_step,
        structural_check=committed,
        executed_layers=plan.layer_end if executed_layers is None else executed_layers,
        span=plan.repair_span,
        aborted=not committed,
    )


def drive_to_admitted_repair(scheduler: AsyncScheduler):
    """Async external hit -> terminal evidence -> the NEXT schedule() promotes
    the request and admits the repair-only step in the same pass. Returns
    (request, repair_step, plan)."""
    r1 = create_request(num_tokens=PROMPT)
    scheduler.add_request(r1)
    admit_async_external_hit(scheduler, r1, CLAIM)
    out_load = scheduler.schedule()  # X starts loading; nothing is scheduled
    assert r1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert out_load.total_num_scheduled_tokens == 0

    generation = scheduler._req_transfer_generation.get(r1.request_id)
    scheduler.update_from_output(
        out_load,
        _output(
            finished_recving={r1.request_id},
            reports=[_structured_report(scheduler, r1, failed_block_idx=HOLE_BLOCK)],
            attestations=[
                _terminal_attestation(
                    r1.request_id,
                    loaded=192 - 1,
                    failed=1,
                    certified=192 - 1,
                    generation=generation,
                )
            ],
        ),
    )
    assert r1.request_id in scheduler.recovery_plans
    plan = scheduler.recovery_plans[r1.request_id]
    assert plan.repair_span == (HOLE_BLOCK * BS, (HOLE_BLOCK + 1) * BS)

    repair_step = scheduler.schedule()
    assert repair_step.repair_works is not None
    assert repair_step.num_scheduled_tokens == {r1.request_id: plan.n_eff}
    assert plan.state == "ADMITTED"
    assert r1.status == RequestStatus.RUNNING
    return r1, repair_step, plan


# ---------------------------------------------------------------------------
# The production guard stays
# ---------------------------------------------------------------------------


def test_guard_refuses_repair_with_async_scheduling_without_permission():
    """Every construction that does not carry the explicit harness permission
    is still refused at init."""
    with pytest.raises(RuntimeError, match="not supported with async scheduling"):
        create_scheduler(_vllm_config("repair"))


# ---------------------------------------------------------------------------
# No phantom output placeholder for repair rows
# ---------------------------------------------------------------------------


def test_repair_step_adds_no_output_placeholder_for_a_non_prefill_row():
    """AsyncScheduler._update_after_schedule reserves an output placeholder for
    every row that is not a prefill chunk. A repair row whose span ends at
    num_tokens is not a prefill chunk after the optimistic advance; nothing will
    ever resolve a placeholder reserved for it, because the repair step's update
    delivers no token."""
    scheduler = make_async_scheduler(policy="recompute")
    r1 = create_request(num_tokens=3072)
    scheduler.add_request(r1)
    admit_async_external_hit(scheduler, r1, 3072)
    out_load = scheduler.schedule()
    fail_and_truncate(scheduler, r1, out_load, failed_block_idx=96)
    install_plan(scheduler, r1, E)  # span [1536, 3072): span_end == num_tokens

    repair_step = scheduler.schedule()
    assert repair_step.num_scheduled_tokens == {r1.request_id: N_EFF}
    assert r1.num_computed_tokens == 3072
    assert r1.num_output_placeholders == 0
    # The moved count still reaches the worker for the repair row.
    assert repair_step.rewound_req_ids == {r1.request_id}


# ---------------------------------------------------------------------------
# Applied exactly once, after a later step was already scheduled
# ---------------------------------------------------------------------------


def test_verdict_applied_exactly_once_after_a_later_step_was_scheduled():
    scheduler = make_async_scheduler()
    r1, repair_step, plan = drive_to_admitted_repair(scheduler)
    r2 = create_request(num_tokens=300)
    scheduler.add_request(r2)

    # Schedule AHEAD of the verdict: only the repaired request is deferred; the
    # healthy neighbour is admitted.
    next_step = scheduler.schedule()
    assert next_step.repair_works is None
    assert next_step.num_scheduled_tokens == {r2.request_id: 300}

    # TP duplicates ride the same verdict list.
    verdict = _verdict(r1, plan)
    scheduler.update_from_output(
        repair_step, _output(repair_results=[verdict, verdict], reqs=(r1,))
    )
    assert r1.num_computed_tokens == RESTORED
    assert scheduler.recovery_plans == {}
    assert r1.num_output_placeholders == 0

    # A late re-delivery of the same verdict is stale and moves nothing.
    assert scheduler._consume_repair_result(verdict) == "stale"
    assert r1.num_computed_tokens == RESTORED

    # The neighbour's token is delivered from its own step.
    scheduler.update_from_output(next_step, _output(reqs=(r2,)))
    assert len(r2.output_token_ids) == 1

    # The first ordinary forward of the repaired request comes only now.
    resume = scheduler.schedule()
    assert resume.repair_works is None
    assert resume.num_scheduled_tokens == {
        r1.request_id: PROMPT - RESTORED,
        r2.request_id: 1,
    }
    assert resume.rewound_req_ids == {r1.request_id}


def test_in_flight_tokens_settle_across_the_repair_step():
    """The in-flight charge of the repair span is settled by the repair step's
    update, not left behind by the skipped sampling."""
    scheduler = make_async_scheduler()
    r1, repair_step, plan = drive_to_admitted_repair(scheduler)
    assert r1.num_in_flight_tokens == plan.n_eff
    scheduler.schedule()  # a later step is scheduled before the verdict
    assert r1.num_in_flight_tokens == plan.n_eff
    scheduler.update_from_output(
        repair_step, _output(repair_results=[_verdict(r1, plan)], reqs=(r1,))
    )
    assert r1.num_in_flight_tokens == 0


# ---------------------------------------------------------------------------
# Fail-closed verdict shapes under schedule-ahead
# ---------------------------------------------------------------------------


def test_abort_under_schedule_ahead_falls_back_to_recompute():
    """A partial write aborts on the scheduler even though a later step is
    already scheduled; the request resumes as an ordinary recompute chunk."""
    scheduler = make_async_scheduler()
    r1, repair_step, plan = drive_to_admitted_repair(scheduler)
    scheduler.schedule()  # schedule-ahead

    aborted = _verdict(r1, plan, committed=False, executed_layers=2)
    scheduler.update_from_output(
        repair_step, _output(repair_results=[aborted, aborted], reqs=(r1,))
    )
    assert r1.num_computed_tokens == plan.repair_span[0]
    assert scheduler.recovery_plans == {}

    fallback = scheduler.schedule()
    assert fallback.repair_works is None
    assert fallback.num_scheduled_tokens == {
        r1.request_id: PROMPT - plan.repair_span[0]
    }


def test_missing_verdict_under_schedule_ahead_fails_safe():
    """No verdict at the repair step's update: the synthesized failed verdict
    aborts the plan; the scheduler keeps running."""
    scheduler = make_async_scheduler()
    r1, repair_step, plan = drive_to_admitted_repair(scheduler)
    scheduler.schedule()  # schedule-ahead

    scheduler.update_from_output(repair_step, _output(reqs=(r1,)))
    assert r1.num_computed_tokens == plan.repair_span[0]
    assert scheduler.recovery_plans == {}
    fallback = scheduler.schedule()
    assert fallback.repair_works is None
    assert fallback.num_scheduled_tokens == {
        r1.request_id: PROMPT - plan.repair_span[0]
    }


def test_malformed_committed_verdict_never_advances_the_frontier():
    """structural_check=True with aborted=True, or with a layer count short of
    the plan's range, is untrusted input: abort, never a commit."""
    forged = (
        lambda r1, plan: RepairResultReport(
            request_id=r1.request_id,
            plan_id=plan.plan_id,
            epoch=plan.admitted_step,
            structural_check=True,
            executed_layers=plan.layer_end,
            span=plan.repair_span,
            aborted=True,
        ),
        lambda r1, plan: _verdict(r1, plan, executed_layers=1),
    )
    for build in forged:
        scheduler = make_async_scheduler()
        r1, repair_step, plan = drive_to_admitted_repair(scheduler)
        scheduler.schedule()
        scheduler.update_from_output(
            repair_step, _output(repair_results=[build(r1, plan)], reqs=(r1,))
        )
        assert r1.num_computed_tokens == plan.repair_span[0]
        assert scheduler.recovery_plans == {}
