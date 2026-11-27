# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The region index on repair work and verdicts (Holemiss P2).

A multi-region recovery plan repairs its regions one at a time: each
``RepairWork`` describes exactly ONE region and carries that region's
index in the plan, and the worker's verdict echoes the index beside the
plan id and the epoch. The scheduler's identity check -- (request_id,
plan_id, region_index, epoch) with the region's span -- then rejects the
verdict of ANOTHER region of the same plan as stale, exactly as it
rejects a verdict of another admission epoch.

The worker paths run their real verdict builders: the exclusive
repair-only executor over the fake-model harness of
``test_repair_commit_checks`` (a clean full-depth replay of one region)
and the mixed step's verdict over a step refused before any collective.
"""

import pytest

from tests.v1.worker.test_repair_commit_checks import (
    _FakeModel,
    _run_repair,
    _single_work_setup,
)
from vllm.v1.core.sched.output import RepairWork
from vllm.v1.outputs import RepairResultReport
from vllm.v1.worker.gpu import repair_executor

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


def _verdict(**overrides) -> RepairResultReport:
    fields = dict(
        request_id="req-a",
        plan_id=1,
        epoch=7,
        structural_check=True,
        executed_layers=1,
        span=(128, 256),
    )
    fields.update(overrides)
    return RepairResultReport(**fields)


def test_work_and_verdict_carry_the_region_index():
    """The index is an explicit field of both objects and defaults to 0:
    the published single-region shape (every existing work and verdict)
    keeps its meaning."""
    work = RepairWork(
        request_id="req-a",
        repair_span=(128, 256),
        layer_end=1,
        restored_extent=512,
        region_index=1,
    )
    assert work.region_index == 1
    assert (
        RepairWork(
            request_id="req-a", repair_span=(128, 256), layer_end=1, restored_extent=512
        ).region_index
        == 0
    )
    assert _verdict(region_index=1).region_index == 1
    assert _verdict().region_index == 0


def test_repair_only_verdict_echoes_the_work_region_index():
    """The exclusive repair-only executor's verdict (the real builder,
    after a clean full-depth replay of the work) carries the executed
    work's region index."""
    works, tokens, positions, input_ids, meta = _single_work_setup()
    (work,) = works.values()
    works[work.request_id] = RepairWork(
        request_id=work.request_id,
        repair_span=work.repair_span,
        layer_end=work.layer_end,
        restored_extent=work.restored_extent,
        plan_id=work.plan_id,
        epoch=work.epoch,
        expected_write_block_ids=work.expected_write_block_ids,
        region_index=3,
    )
    model = _FakeModel(n_layers=2)

    (result,) = _run_repair(model, works, tokens, positions, input_ids, meta)

    assert result.structural_check and not result.aborted
    assert (result.plan_id, result.epoch) == (work.plan_id, work.epoch)
    assert result.region_index == 3


def test_mixed_verdict_echoes_the_work_region_index():
    """The mixed step's verdict (its real builder) carries the executed
    work's region index, on a step refused from the scheduler output
    alone: no collective is paired, so the builder runs on one process."""
    work = RepairWork(
        request_id="req-a",
        repair_span=(128, 256),
        layer_end=1,
        restored_extent=512,
        plan_id=1,
        epoch=7,
        region_index=1,
    )
    step = repair_executor.MixedRepairStep(
        work,
        row=0,
        lo=0,
        hi=128,
        depth=1,
        preflight=repair_executor._repair_preflight(
            repair_executor._REPAIR_PF_STEP_INVALID,
            work.plan_id,
            work.epoch,
            work.repair_span,
            work.layer_end,
            repair_executor._auth_fingerprint(
                tuple(work.expected_write_block_ids)
            ),
            error_detail="hole repair: a mixed step carries exactly one repair work",
        ),
        collective=False,
        step_error="hole repair: a mixed step carries exactly one repair work",
    )

    result = step.settle()

    assert result.aborted and not result.structural_check
    assert (result.plan_id, result.epoch, result.span) == (
        work.plan_id,
        work.epoch,
        work.repair_span,
    )
    assert result.region_index == 1
