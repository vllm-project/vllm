# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Several disjoint failed regions of ONE request: the plan geometry.

Holemiss P2. With the class-level switch on (REPAIR_MULTI_REGION, the
harness subclass) the DISTINCT failure reports of one transfer attempt --
one failed block each, the shape a conforming connector produces per
failed store object -- are the request's ordered, disjoint recovery
regions of ONE plan: adjacent blocks merge into one region at the block
size, separated blocks stay separate regions, and regions[0] is the
published single-region span (the earliest report's rollback boundary
through its end). The production class keeps the published contract:
distinct blocks are divergent evidence.

The plan carries the evidence keys of every report it was built from, and
the current-region identity (region_index) the verdict must echo; the
certified content between and around the regions is the plan's trusted
ranges -- reused, never recomputed.
"""

import pytest

from tests.v1.core.repair_multi_region_utils import (
    BS,
    CLAIM_BLOCKS,
    HOLES,
    N_LAYERS,
    MultiRegionScheduler,
    block_faults,
    blocks_of,
    damaged_scenario,
    deliver_faults,
    make_multi_scheduler,
    span_of,
)
from tests.v1.core.test_scheduler_repair_budget import admit_sync_external_hit
from tests.v1.kv_connector.unit.utils import create_request
from vllm.v1.core.sched.scheduler import RecoveryPlan, Scheduler
from vllm.v1.outputs import RepairResultReport
from vllm.v1.request import RequestStatus

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


def _verdict(**overrides) -> RepairResultReport:
    fields = dict(
        request_id="req-a",
        plan_id=1,
        epoch=7,
        structural_check=True,
        executed_layers=1,
        span=(BS, 2 * BS),
    )
    fields.update(overrides)
    return RepairResultReport(**fields)


# ---------------------------------------------------------------------------
# The plan: the request's ordered, disjoint regions
# ---------------------------------------------------------------------------


def test_two_failed_blocks_are_two_ordered_regions_of_one_plan():
    """Two separated failed blocks of one attempt are ONE plan with two
    ordered, disjoint regions; regions[0] is the published single-region
    span; the certified content between and around the holes is the
    plan's trusted ranges and is never a repair's business."""
    scheduler = make_multi_scheduler()
    a, b, c, x = damaged_scenario(scheduler)

    plan = scheduler.recovery_plans[x.request_id]
    assert (plan.regions, plan.region_index, plan.region_span) == (
        (span_of(64), span_of(160)),
        0,
        span_of(64),
    )
    assert plan.repair_span == plan.regions[0]
    assert plan.trusted_ranges == (
        (0, 64 * BS),
        (65 * BS, 160 * BS),
        (161 * BS, plan.restored_extent),
    )
    assert plan.failed_block_ids == [blocks_of(scheduler, x)[b] for b in HOLES]
    assert len(plan.evidence_keys) == 2
    assert plan.evidence_keys[0] == plan.report_evidence
    assert plan.layer_end == N_LAYERS
    # The request waits at the FIRST region, the plan's anchor.
    assert x.num_computed_tokens == 64 * BS
    assert x.status == RequestStatus.RUNNING
    # The healthy work of the detection step is untouched.
    assert a.num_output_tokens == b.num_output_tokens == 1
    assert x.num_output_tokens == 0


def test_single_failed_block_keeps_the_published_plan_shape():
    """One failed block is the published single-region plan, unchanged:
    one region equal to the repair span, the current one, with the
    report's own evidence key."""
    scheduler = make_multi_scheduler()
    a, b, c, x = damaged_scenario(scheduler, blocks=(96,))

    plan = scheduler.recovery_plans[x.request_id]
    assert plan.regions == (plan.repair_span,) == (span_of(96),)
    assert plan.region_index == 0 and plan.is_last_region
    assert plan.trusted_ranges == ((0, 96 * BS), (97 * BS, plan.restored_extent))
    assert len(plan.evidence_keys) == 1
    assert plan.evidence_keys[0] == plan.report_evidence
    assert x.num_computed_tokens == 96 * BS


def test_adjacent_failed_blocks_merge_into_one_region():
    """Two failed NEIGHBOURING blocks are one natural region of two
    blocks: one repair operation over both, never two."""
    scheduler = make_multi_scheduler()
    a, b, c, x = damaged_scenario(scheduler, blocks=(64, 65))

    plan = scheduler.recovery_plans[x.request_id]
    assert plan.regions == ((64 * BS, 66 * BS),)
    assert plan.is_last_region
    assert plan.n_eff == 2 * BS
    assert plan.failed_block_ids == [
        blocks_of(scheduler, x)[64],
        blocks_of(scheduler, x)[65],
    ]
    assert len(plan.evidence_keys) == 2


def test_first_and_last_block_holes():
    """A hole in the claim's first block starts region 0 at position 0
    (nothing loaded below it); a hole in its last block ends exactly at
    the restoration target, so the trusted ranges carry the whole loaded
    middle and no suffix."""
    scheduler = make_multi_scheduler()
    a, b, c, x = damaged_scenario(scheduler, blocks=(0, CLAIM_BLOCKS - 1))

    plan = scheduler.recovery_plans[x.request_id]
    last = CLAIM_BLOCKS - 1
    assert plan.regions == ((0, BS), (last * BS, plan.restored_extent))
    assert plan.trusted_ranges == ((BS, last * BS),)
    assert x.num_computed_tokens == 0


def test_production_class_keeps_distinct_blocks_divergent():
    """Control: without the opt-in switch the production contract holds
    -- two distinct failed blocks of one request are divergent evidence,
    refused to the minimum certified rollback, never a plan."""
    assert Scheduler.REPAIR_MULTI_REGION is False
    scheduler = make_multi_scheduler(Scheduler)
    a, b, c, x = damaged_scenario(scheduler)

    assert scheduler.recovery_plans == {}
    assert x.num_computed_tokens == 64 * BS


def test_same_block_with_different_metadata_across_ranks_is_divergent():
    """The same failed block reported by two ranks with conflicting
    metadata (one certifies the above-span ranges, the other does not)
    stays divergent under the multi-region switch: never merged, the
    request falls back to the minimum certified rollback."""
    scheduler = make_multi_scheduler(tp_size=2)
    a = create_request(num_tokens=10, max_tokens=8)
    b = create_request(num_tokens=10, max_tokens=8)
    x = create_request(num_tokens=3328)
    for request in (a, b, x):
        scheduler.add_request(request)
    admit_sync_external_hit(scheduler, x, 3072)
    out = scheduler.schedule()
    reports = block_faults(scheduler, x, (64,), rank=0) + block_faults(
        scheduler, x, (64,), rank=1, healthy_above_span=False
    )
    deliver_faults(scheduler, out, [a, b, x], reports)

    assert scheduler.recovery_plans == {}
    assert x.num_computed_tokens == 64 * BS


def test_attempt_level_disagreement_between_regions_is_divergent():
    """Two distinct blocks whose reports disagree on an attempt-level
    field (the failed layers) are divergent: no single depth requirement
    covers both regions, so no plan."""
    scheduler = make_multi_scheduler()
    a = create_request(num_tokens=10, max_tokens=8)
    b = create_request(num_tokens=10, max_tokens=8)
    x = create_request(num_tokens=3328)
    for request in (a, b, x):
        scheduler.add_request(request)
    admit_sync_external_hit(scheduler, x, 3072)
    out = scheduler.schedule()
    reports = block_faults(scheduler, x, (64,)) + block_faults(
        scheduler, x, (160,), layers=[3]
    )
    deliver_faults(scheduler, out, [a, b, x], reports)

    assert scheduler.recovery_plans == {}
    assert x.num_computed_tokens == 64 * BS


def test_later_region_without_a_certified_prefix_fails_closed():
    """A later report whose rollback boundary sits BELOW its span start
    (the published producer's rule: any earlier failed block forces the
    full-recompute floor) names a hole between the regions that no
    report covers: the delivery fails closed to the minimum certified
    rollback (0 here), never a plan over an unverified gap."""
    scheduler = make_multi_scheduler()
    a = create_request(num_tokens=10, max_tokens=8)
    b = create_request(num_tokens=10, max_tokens=8)
    x = create_request(num_tokens=3328)
    for request in (a, b, x):
        scheduler.add_request(request)
    admit_sync_external_hit(scheduler, x, 3072)
    out = scheduler.schedule()
    reports = block_faults(scheduler, x, (64, 160), rollbacks={160: 0})
    deliver_faults(scheduler, out, [a, b, x], reports)

    assert scheduler.recovery_plans == {}
    assert x.num_computed_tokens == 0


def test_ranks_naming_different_blocks_form_one_plan():
    """TP consensus over the regions: a faulted object on one rank's
    shard only (rank 0 fails both blocks, rank 1 only the first) is ONE
    plan over the union -- the repair rewrites every rank's shard of a
    failed block -- with each rank's attestation reconciled against its
    own reports."""
    scheduler = make_multi_scheduler(tp_size=2)
    a = create_request(num_tokens=10, max_tokens=8)
    b = create_request(num_tokens=10, max_tokens=8)
    x = create_request(num_tokens=3328)
    for request in (a, b, x):
        scheduler.add_request(request)
    admit_sync_external_hit(scheduler, x, 3072)
    out = scheduler.schedule()
    reports = block_faults(scheduler, x, HOLES, rank=0) + block_faults(
        scheduler, x, (HOLES[0],), rank=1
    )
    deliver_faults(scheduler, out, [a, b, x], reports)

    plan = scheduler.recovery_plans[x.request_id]
    assert plan.regions == (span_of(64), span_of(160))
    assert len(plan.evidence_keys) == 2
    assert x.num_computed_tokens == 64 * BS


# ---------------------------------------------------------------------------
# The region identity of a verdict: (plan_id, region_index, epoch, span)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("region_index", [0, 1, 2])
def test_plan_matches_only_the_verdict_of_its_current_region(region_index):
    """RecoveryPlan.echoes_identity: the identity is (request_id,
    plan_id, region_index, epoch) with the current region's span. A
    verdict of the same plan and epoch naming another region index --
    even with the right span -- is stale."""
    regions = ((0, BS), (BS, 2 * BS), (4 * BS, 5 * BS))
    plan = RecoveryPlan(
        request_id="req-a",
        repair_span=regions[0],
        est_equivalent_tokens=BS,
        layer_end=1,
        plan_id=1,
        admitted_step=7,
        state="ADMITTED",
        regions=regions,
        region_index=region_index,
    )
    span = regions[region_index]
    assert plan.region_span == span
    assert plan.echoes_identity(_verdict(region_index=region_index, span=span))
    for other in range(len(regions)):
        if other == region_index:
            continue
        # Another region's verdict: its own span and index.
        assert not plan.echoes_identity(
            _verdict(region_index=other, span=regions[other])
        )
        # The right span with a wrong index.
        assert not plan.echoes_identity(_verdict(region_index=other, span=span))
    # The other components keep their meaning.
    assert not plan.echoes_identity(_verdict(region_index=region_index, epoch=6))
    assert not plan.echoes_identity(_verdict(region_index=region_index, plan_id=2))
    assert not plan.echoes_identity(
        _verdict(region_index=region_index, request_id="req-b")
    )
