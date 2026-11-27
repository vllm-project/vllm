# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Several disjoint failed regions of ONE request: the fallback frontier.

Holemiss P2. Terminal partial success: when a LATER region fails, the
regions committed before it and the certified content below stay valid --
the eviction starts at the aborted region's own failed block, the request
resumes at that region's start and only the content above it is
recomputed. Divergent evidence against an open plan fails closed to the
same verified frontier (the plan's current region start), never to the
first region's rollback. Cancellation drops the whole plan; it is P1
behavior on which multi-region adds no new state.
"""

import logging

import pytest

from tests.v1.core.repair_multi_region_utils import (
    BS,
    block_faults,
    damaged_scenario,
    deliver_faults,
    make_multi_scheduler,
    region_verdict,
    scheduled_window,
)
from tests.v1.core.test_scheduler_repair_mixed import EXTENT, deliver_step_output
from vllm.v1.request import RequestStatus

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


def test_abort_of_a_later_region_keeps_the_verified_frontier(caplog):
    """Region 0 commits; region 1's execution fails. The fallback resumes
    at region 1's start (the verified prefix and the certified gap keep
    their ownership instead of being evicted from region 0's failed
    block), and the ordinary recompute owns everything above."""
    scheduler = make_multi_scheduler()
    a, b, c, x = damaged_scenario(scheduler)
    out = scheduler.schedule()
    deliver_step_output(
        scheduler, out, [a, b, x, c], verdicts=[region_verdict(x, out)]
    )
    assert x.num_computed_tokens == 160 * BS

    out = scheduler.schedule()
    assert out.repair_works[x.request_id].region_index == 1
    (block_ids,) = scheduler.kv_cache_manager.get_block_ids(x.request_id)
    with caplog.at_level(logging.WARNING):
        deliver_step_output(
            scheduler,
            out,
            [a, b, x, c],
            verdicts=[region_verdict(x, out, structural_check=False)],
        )

    assert scheduler.recovery_plans == {}
    assert x.num_computed_tokens == 160 * BS
    # The eviction starts at the ABORTED region's failed block: everything
    # from region 1's block to the end of the request's block table, and
    # not one block below it.
    assert f"evicted={len(block_ids) - 160} ->" in caplog.text

    # The request's next forward is the ordinary recompute from the
    # verified frontier -- never from the first hole.
    out = scheduler.schedule()
    assert scheduled_window(out, x)[0] == 160 * BS


def test_divergent_evidence_against_an_open_plan_fails_closed_to_the_region_start():
    """A report that diverges from the plan while region 1 is open (the
    same failed block with different per-layer metadata) dissolves the
    plan and truncates the request to the CURRENT region's start: the
    verified prefix below it is not thrown away."""
    scheduler = make_multi_scheduler()
    a, b, c, x = damaged_scenario(scheduler)
    out = scheduler.schedule()
    deliver_step_output(
        scheduler, out, [a, b, x, c], verdicts=[region_verdict(x, out)]
    )
    assert x.num_computed_tokens == 160 * BS

    out = scheduler.schedule()
    assert out.repair_works[x.request_id].region_index == 1
    divergent = block_faults(scheduler, x, (160,), layers=[3])
    # A real connector delivers the already-certified attestation of the
    # attempt beside its reports: the rejection's trusted frontier is kept
    # only when the delivery itself is content-certified.
    deliver_faults(scheduler, out, [a, b, x, c], divergent)

    assert scheduler.recovery_plans == {}
    assert x.num_computed_tokens == 160 * BS
    assert x.request_id not in scheduler._untrusted_external_reqs


def test_cancellation_of_an_open_plan_publishes_nothing():
    """P1 behavior pinned for the multi-region shape: aborting the client
    while region 1 is pending drops the plan, its delayed publication and
    its attempt state; a stale verdict of the cancelled work arrives as a
    no-op, never a resurrected plan. (The invariant is inherited from the
    single-region lifecycle; it is a lock-in test, not a multi-region
    fix.)"""
    scheduler = make_multi_scheduler()
    a, b, c, x = damaged_scenario(scheduler)
    out = scheduler.schedule()
    deliver_step_output(
        scheduler, out, [a, b, x, c], verdicts=[region_verdict(x, out)]
    )
    out = scheduler.schedule()
    work = out.repair_works[x.request_id]
    assert work.region_index == 1
    stale_verdict = region_verdict(x, out)

    scheduler.finish_requests([x.request_id], RequestStatus.FINISHED_ABORTED)

    assert scheduler.recovery_plans == {}
    assert x.is_finished()

    # The cancelled work's verdict arrives afterwards: a stale echo that
    # neither resurrects the plan nor publishes the voided transaction.
    out = scheduler.schedule()
    assert out.repair_works is None
    deliver_step_output(scheduler, out, [a, b, c], verdicts=[stale_verdict])
    assert scheduler.recovery_plans == {}
    assert scheduler._delayed_repair_txn_pubs == set()
