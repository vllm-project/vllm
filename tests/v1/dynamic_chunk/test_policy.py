# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for dual-clock dynamic-chunking config and policy solver."""

import pytest

from vllm.v1.worker.gpu.dynamic_chunk.config import DynamicChunkConfig
from vllm.v1.worker.gpu.dynamic_chunk.policy import (
    SchedulePlan,
    StageCostCurve,
    effective_stretch_limit,
    select_execution_plan,
    solve_conditional_schedule,
    solve_heterogeneous_periodic_schedule,
    solve_periodic_schedule,
)


def test_dynamic_chunk_config_validation() -> None:
    cfg = DynamicChunkConfig.from_dict(None)
    assert cfg.policy == "auto"
    assert cfg.chunk_clock_kv is True

    cfg2 = DynamicChunkConfig.from_dict(
        {"policy": "conditional", "macro_horizon": 4, "max_staleness": 8}
    )
    assert cfg2.policy == "conditional"
    assert cfg2.macro_horizon == 4
    assert cfg2.max_staleness == 8

    with pytest.raises(ValueError, match="Unsupported dynamic_chunk policy"):
        DynamicChunkConfig(policy="invalid")
    with pytest.raises(ValueError, match="max_staleness"):
        DynamicChunkConfig(max_staleness=0)
    with pytest.raises(ValueError, match="max_stretch"):
        DynamicChunkConfig(max_stretch=0.9)
    with pytest.raises(ValueError, match="boundary_prob_hint"):
        DynamicChunkConfig(boundary_prob_hint=0.0)


def test_stage_cost_curve_interpolation_and_bucket_step() -> None:
    buckets = (1, 4, 16, 64)
    costs = (0.10, 0.12, 0.16, 0.30)
    step_curve = StageCostCurve.from_points(
        buckets, costs, max_rows=64, bucket_step=True
    )
    assert step_curve.cost(0) == 0.0
    assert step_curve.cost(1) == pytest.approx(0.10)
    assert step_curve.cost(2) == pytest.approx(0.12)
    assert step_curve.cost(5) == pytest.approx(0.16)
    assert step_curve.cost(64) == pytest.approx(0.30)


def test_periodic_and_conditional_solvers_respect_stretch_and_caps() -> None:
    buckets = (1, 2, 4, 8, 16, 32, 64)
    loc = StageCostCurve.from_points(
        buckets, (0.08, 0.08, 0.09, 0.10, 0.12, 0.16, 0.22), 64, bucket_step=True
    )
    glob = StageCostCurve.from_points(
        buckets, (1.20, 1.22, 1.25, 1.30, 1.45, 1.80, 2.50), 64, bucket_step=True
    )

    lim = effective_stretch_limit(1.35, loc.cost(64), glob.cost(64))
    assert lim >= 1.35

    per = solve_periodic_schedule(
        batch_size=64,
        boundary_prob=0.21,
        loc_curve=loc,
        glob_curve=glob,
        candidate_caps=buckets,
        max_tau=8,
        max_stretch=lim,
    )
    assert per.policy == "periodic"
    assert 1 <= per.tau <= 8
    assert per.event_cap in buckets
    assert per.bytes_per_sec > 0.0
    assert per.step_stretch <= lim + 1e-6

    cond = solve_conditional_schedule(
        batch_size=64,
        boundary_prob=0.21,
        loc_curve=loc,
        glob_curve=glob,
        candidate_caps=buckets,
        max_staleness=12,
        max_stretch=lim,
    )
    assert cond.policy == "conditional"
    assert 1 <= cond.threshold_k <= cond.event_cap <= 64
    assert cond.bytes_per_sec > 0.0


def test_select_execution_plan_guards_nonstationary_and_heterogeneous() -> None:
    per = SchedulePlan("periodic", 4, 32, 0, True, 12000.0, 0.083, 1.25, 24.0, 0.25)
    cond = SchedulePlan(
        "conditional", 16, 32, 16, True, 11000.0, 0.091, 1.20, 22.0, 0.20
    )

    # Stationary large homogeneous batch with sufficient margin selects periodic.
    mode, chosen = select_execution_plan(
        num_active=64, per_plan=per, cond_plan=cond, p_mean=0.21
    )
    assert mode == "periodic"
    assert chosen is per

    # Small batch, transient batch change, high hazard, or spread falls back to
    # conditional.
    assert (
        select_execution_plan(num_active=8, per_plan=per, cond_plan=cond)[0]
        == "conditional"
    )
    assert (
        select_execution_plan(
            num_active=64, per_plan=per, cond_plan=cond, batch_changed=True
        )[0]
        == "conditional"
    )
    assert (
        select_execution_plan(
            num_active=64, per_plan=per, cond_plan=cond, het_spread=0.15
        )[0]
        == "conditional"
    )
    assert (
        select_execution_plan(num_active=64, per_plan=per, cond_plan=cond, p_mean=0.50)[
            0
        ]
        == "conditional"
    )


def test_heterogeneous_periodic_solver_handles_mixed_hazards() -> None:
    buckets = (1, 4, 8, 16)
    loc = StageCostCurve.from_points(
        buckets, (0.1, 0.1, 0.12, 0.15), 16, bucket_step=True
    )
    glob = StageCostCurve.from_points(
        buckets, (1.0, 1.1, 1.2, 1.5), 16, bucket_step=True
    )
    slot_probs = [0.10] * 8 + [0.45] * 8
    plan = solve_heterogeneous_periodic_schedule(
        slot_probs=slot_probs,
        loc_curve=loc,
        glob_curve=glob,
        candidate_caps=buckets,
        max_tau=6,
    )
    assert plan.policy == "periodic"
    assert 1 <= plan.tau <= 6
    assert plan.bytes_per_sec > 0.0
