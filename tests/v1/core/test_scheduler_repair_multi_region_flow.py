# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Several disjoint failed regions of ONE request: the ordered recovery.

Holemiss P2. The plan recovers its regions one at a time, in position
order: a region is admitted alone (one RepairWork), its verdict commits it
alone, and the commit advances the request to the NEXT region's start --
the loaded, certified KV between the two holes is reused as the verified
context of the next region's forward and is never recomputed. While the
plan is open the request yields no token and nothing of it is matchable;
the last verdict restores the pre-failure extent and publishes the whole
verified prefix.
"""

import pytest

from tests.v1.core.repair_multi_region_utils import (
    BS,
    CLAIM_BLOCKS,
    N_LAYERS,
    damaged_scenario,
    make_multi_scheduler,
    region_verdict,
    scheduled_window,
    span_of,
)
from tests.v1.core.test_scheduler_repair_mixed import (
    BUDGET,
    EXTENT,
    block_hashes,
    deliver_step_output,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


def test_regions_run_in_order_and_the_gap_is_never_recomputed():
    """The two-hole case end to end on the scheduler: region 0 rides the
    mixed step beside the healthy work, its verdict advances X to region
    1's START (the 1520 loaded positions between the holes are reused),
    region 1 rides the next mixed step with positions, context and write
    set of that region only, and the last verdict restores the extent and
    publishes the verified prefix. X yields no token and nothing of it is
    matchable until the last verdict; the gap is never scheduled.

    A2 production rule: a step that admits a repair does not also admit a
    WAITING request (one repair per step), so the waiting prefill C is
    deferred to the next ordinary step while the healthy decodes A and B
    still ride the repair step. C is admitted with the free budget as soon
    as the plan closes."""
    scheduler = make_multi_scheduler()
    a, b, c, x = damaged_scenario(scheduler)
    plan = scheduler.recovery_plans[x.request_id]
    (block_ids,) = scheduler.kv_cache_manager.get_block_ids(x.request_id)

    # Region 0: the mixed step. A2's one-repair-per-step rule keeps the
    # waiting prefill C out of the repair step; the healthy decodes ride it.
    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {
        a.request_id: 1,
        b.request_id: 1,
        x.request_id: BS,
    }
    assert c.request_id not in out.num_scheduled_tokens
    assert scheduled_window(out, x) == span_of(64)
    assert plan.region_index == 0 and plan.state == "ADMITTED"
    assert list(out.repair_works) == [x.request_id]
    work = out.repair_works[x.request_id]
    assert (work.repair_span, work.region_index) == (span_of(64), 0)
    assert work.layer_end == N_LAYERS
    assert work.expected_write_block_ids == (block_ids[64],)
    assert (work.plan_id, work.epoch) == (plan.plan_id, plan.admitted_step)
    assert x.request_id in out.rewound_req_ids
    assert x.num_computed_tokens == 65 * BS

    outputs = deliver_step_output(
        scheduler, out, [a, b, x], verdicts=[region_verdict(x, out)]
    )

    # The intermediate commit: the request jumps over the gap to region
    # 1's start; the plan stays open over region 1; nothing is published
    # and no token exists for X.
    assert x.num_computed_tokens == 160 * BS
    assert scheduler.recovery_plans == {x.request_id: plan}
    assert (plan.region_index, plan.state, plan.admitted_step) == (1, "DETECTED", None)
    assert len(plan.regions) == 2 and plan.is_last_region
    assert plan.region_span == span_of(160)
    assert plan.n_eff == BS
    assert plan.abort_extent == 160 * BS
    assert plan.post_commit_extent(True) == EXTENT
    assert plan.post_commit_extent(False) == 161 * BS
    assert x.num_output_tokens == 0 and x.num_output_placeholders == 0
    assert x.num_in_flight_tokens == 0
    assert not any(block_hashes(scheduler, x))
    assert scheduler._delayed_repair_txn_pubs == {x.request_id}
    assert {o.request_id for o in outputs[0].outputs} == {a.request_id, b.request_id}
    assert a.num_output_tokens == b.num_output_tokens == 2

    # Region 1: the next mixed step, over that region only (the waiting
    # prefill is still deferred by the one-repair-per-step rule).
    out = scheduler.schedule()
    assert out.num_scheduled_tokens == {
        a.request_id: 1,
        b.request_id: 1,
        x.request_id: BS,
    }
    assert c.request_id not in out.num_scheduled_tokens
    assert scheduled_window(out, x) == span_of(160)
    assert plan.region_index == 1 and plan.state == "ADMITTED"
    assert x.request_id in out.rewound_req_ids
    work = out.repair_works[x.request_id]
    assert (work.repair_span, work.region_index) == (span_of(160), 1)
    assert work.expected_write_block_ids == (block_ids[160],)
    assert (work.plan_id, work.epoch) == (plan.plan_id, plan.admitted_step)
    assert x.num_computed_tokens == 161 * BS
    assert x.num_output_placeholders == 0

    outputs = deliver_step_output(
        scheduler, out, [a, b, x], verdicts=[region_verdict(x, out)]
    )

    # The last verdict: the extent is restored, the plan closes, the
    # whole verified prefix is published.
    assert x.num_computed_tokens == EXTENT
    assert scheduler.recovery_plans == {}
    assert x.num_output_tokens == 0
    assert scheduler._delayed_repair_txn_pubs == set()
    hashes = block_hashes(scheduler, x)
    assert [hashed is not None for hashed in hashes] == [
        i < CLAIM_BLOCKS for i in range(len(hashes))
    ]
    assert {o.request_id for o in outputs[0].outputs} == {
        a.request_id,
        b.request_id,
    }

    # The first ordinary forward of X: its own uncached suffix, never the
    # gap, never the trusted ranges; the deferred waiting prefill C is
    # admitted beside it with the free budget.
    out = scheduler.schedule()
    assert out.repair_works is None
    assert scheduled_window(out, x) == (EXTENT, 3328)
    # C gets the free budget beside X's suffix and the two decode rows.
    assert out.num_scheduled_tokens[c.request_id] == BUDGET - (3328 - EXTENT) - 2
    assert x.request_id in out.rewound_req_ids
