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
    blocks_of,
    damaged_scenario,
    deliver_faults,
    make_multi_scheduler,
    region_verdict,
    scheduled_window,
)
from tests.v1.core.test_scheduler_repair_mixed import (
    EXTENT,
    block_hashes,
    deliver_step_output,
)
from tests.v1.kv_connector.unit.utils import create_request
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
    deliver_step_output(scheduler, out, [a, b, x, c], verdicts=[region_verdict(x, out)])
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
    deliver_step_output(scheduler, out, [a, b, x, c], verdicts=[region_verdict(x, out)])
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
    deliver_step_output(scheduler, out, [a, b, x, c], verdicts=[region_verdict(x, out)])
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

def test_failed_later_region_is_never_matchable_by_a_sharing_request():
    """A failed later region must not expose unverified KV to an independent
    request that shares X's prefix: while the plan is open nothing of X's
    transaction is published (a same-prefix request matches no block of X),
    and after the abort the failed region's block is evicted from the prefix
    cache, so a same-prefix request still cannot match it. Only X's ordinary
    recompute can republish content above the verified frontier."""
    scheduler = make_multi_scheduler()
    a, b, c, x = damaged_scenario(scheduler, common_prefix_len=EXTENT)
    (x_blocks,) = scheduler.kv_cache_manager.get_block_ids(x.request_id)

    def deliver_step(out, verdict):
        # A2 admits the waiting rows behind a mixed repair, so the step's
        # scheduled set is read from the output rather than assumed.
        reqs = [scheduler.requests[rid] for rid in out.num_scheduled_tokens]
        return deliver_step_output(scheduler, out, reqs, verdicts=[verdict])

    # Region 0 is admitted; the transaction is still open.
    out = scheduler.schedule()
    assert x.request_id in out.num_scheduled_tokens

    # An independent request with X's exact prompt prefix cannot match any
    # block of the open transaction.
    other = create_request(num_tokens=3328, common_prefix_len=EXTENT)
    scheduler.add_request(other)
    scheduler.schedule()
    assert set(blocks_of(scheduler, other)) & set(x_blocks) == set()

    # Region 0 commits, region 1 then fails.
    deliver_step(out, region_verdict(x, out))
    assert x.num_computed_tokens == 160 * BS
    out = scheduler.schedule()
    assert out.repair_works[x.request_id].region_index == 1
    deliver_step(out, region_verdict(x, out, structural_check=False))

    # The failed region's block is no longer in the prefix cache, and nothing
    # of X is published after the fallback (the transaction never committed),
    # so a same-prefix request cannot match its content. Block ids freed by
    # the eviction return to the pool and may be recycled for unrelated
    # content, so the invariant is asserted on ownership/hashes, not on the
    # pre-abort block-id snapshot.
    failed_block = x_blocks[160]
    assert scheduler.kv_cache_manager.block_pool.blocks[failed_block].block_hash is None
    assert not any(block_hashes(scheduler, x))
    published_x = {
        b
        for b in x_blocks
        if scheduler.kv_cache_manager.block_pool.blocks[b].block_hash is not None
    }
    other2 = create_request(num_tokens=3328, common_prefix_len=EXTENT)
    scheduler.add_request(other2)
    scheduler.schedule()
    assert set(blocks_of(scheduler, other2)) & published_x == set()
