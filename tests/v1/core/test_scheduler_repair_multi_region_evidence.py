# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Several disjoint failed regions of ONE request: stale and duplicate
evidence.

Holemiss P2. A plan is built from several distinct reports of ONE
transfer attempt; the evidence key of EVERY one of them is the plan's own
evidence. A re-delivery of any of them while the plan is open is an
absorbed duplicate -- never "divergent" evidence that would dissolve the
plan -- and a late re-delivery after the plan reached a terminal
disposition (commit, fallback, preemption) is absorbed by the consumed
evidence record and never re-authorized as a fresh recovery.
"""

import pytest

from tests.v1.core.repair_multi_region_utils import (
    BS,
    HOLES,
    block_faults,
    damaged_scenario,
    deliver_reports,
    make_multi_scheduler,
    region_verdict,
)
from tests.v1.core.test_scheduler_repair_mixed import EXTENT, deliver_step_output
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


def test_redelivered_evidence_of_a_later_region_is_absorbed():
    """The whole attempt's evidence re-delivered beside region 0's
    verdict is the plan's OWN evidence: the later region's report must
    not be judged divergent against a plan that already contains it --
    the verdict still commits region 0 and the plan stays open over
    region 1."""
    scheduler = make_multi_scheduler()
    a, b, c, x = damaged_scenario(scheduler)
    reports = block_faults(scheduler, x, HOLES)

    out = scheduler.schedule()
    assert out.repair_works[x.request_id].region_index == 0
    deliver_step_output(
        scheduler,
        out,
        [a, b, x, c],
        verdicts=[region_verdict(x, out)],
        evidence=KVConnectorOutput(load_failure_reports=reports),
    )

    assert x.num_computed_tokens == 160 * BS
    plan = scheduler.recovery_plans[x.request_id]
    assert plan.region_index == 1 and plan.state == "DETECTED"


def test_late_redelivery_of_a_region_report_after_the_plan_closed_is_absorbed():
    """After the last verdict closed the plan, a late re-delivery of the
    later region's report is a duplicate of an attempt whose outcome is
    already known: absorbed, never re-authorized as a new plan, and the
    request keeps its published verified extent."""
    scheduler = make_multi_scheduler()
    a, b, c, x = damaged_scenario(scheduler)

    out = scheduler.schedule()
    deliver_step_output(
        scheduler, out, [a, b, x, c], verdicts=[region_verdict(x, out)]
    )
    out = scheduler.schedule()
    deliver_step_output(
        scheduler, out, [a, b, x, c], verdicts=[region_verdict(x, out)]
    )
    assert scheduler.recovery_plans == {}
    assert x.num_computed_tokens == EXTENT
    # Both reports of the attempt are recorded as consumed.
    assert len(scheduler._consumed_report_evidence[x.request_id]) == 2

    out = scheduler.schedule()
    before = x.num_computed_tokens
    reports = block_faults(scheduler, x, HOLES)
    deliver_reports(scheduler, out, [a, b, x, c], [reports[1]])

    assert scheduler.recovery_plans == {}
    assert x.num_computed_tokens == before
    assert x.request_id not in scheduler._untrusted_external_reqs


def test_preemption_voids_the_plan_and_remembers_all_the_evidence():
    """Preemption recomputes the whole prompt on re-admission: the open
    multi-region plan is void. Every report the plan was built from is
    recorded as consumed, so neither region's late re-delivery can
    re-authorize a recovery on the recycled block table."""
    scheduler = make_multi_scheduler()
    a, b, c, x = damaged_scenario(scheduler)
    out = scheduler.schedule()
    deliver_step_output(
        scheduler, out, [a, b, x, c], verdicts=[region_verdict(x, out)]
    )
    assert x.num_computed_tokens == 160 * BS
    # Region 1 is admitted, its verdict is still pending.
    out = scheduler.schedule()
    assert out.repair_works[x.request_id].region_index == 1

    scheduler._preempt_request(x, 0.0)

    assert scheduler.recovery_plans == {}
    assert x.status == RequestStatus.PREEMPTED
    assert x.num_computed_tokens == 0
    assert len(scheduler._consumed_report_evidence[x.request_id]) == 2
