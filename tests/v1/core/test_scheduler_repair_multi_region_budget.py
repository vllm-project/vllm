# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Several disjoint failed regions of ONE request: per-region budgeting.

Holemiss P2. Each region is one repair operation and pays its OWN charge:
the intermediate commit re-derives the equivalent-token budget charge from
the region that is now current and resets the admission-deferral budget
(every region has its own liveness bound). A region is atomic -- when the
step budget left beside the healthy rows cannot fit it, the whole region
defers to a later step and healthy decodes keep progressing meanwhile.
"""

import pytest

from tests.v1.core.repair_multi_region_utils import (
    BS,
    N_LAYERS,
    damaged_scenario,
    make_multi_scheduler,
    region_verdict,
)
from tests.v1.core.test_scheduler_repair_mixed import deliver_step_output

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

# Two regions of DIFFERENT sizes: block 64, then the adjacent pair
# [160, 161) merged into one 2-block region.
ASYMMETRIC = (64, 160, 161)


def test_each_region_pays_its_own_charge_and_has_its_own_liveness_budget():
    """After the intermediate commit the plan's equivalent-token charge is
    the NEXT region's (the small first region's charge must not be reused
    for the larger second one) and the deferral budget restarts."""
    scheduler = make_multi_scheduler()
    a, b, c, x = damaged_scenario(scheduler, blocks=ASYMMETRIC)
    plan = scheduler.recovery_plans[x.request_id]
    assert plan.regions == ((64 * BS, 65 * BS), (160 * BS, 162 * BS))

    out = scheduler.schedule()
    assert out.repair_works[x.request_id].repair_span == (64 * BS, 65 * BS)
    plan.num_deferrals = 2
    deliver_step_output(
        scheduler, out, [a, b, x, c], verdicts=[region_verdict(x, out)]
    )

    assert plan.region_index == 1
    assert plan.n_eff == 2 * BS
    assert plan.est_equivalent_tokens == scheduler._repair_estimate(
        2 * BS, N_LAYERS
    )
    assert plan.num_deferrals == 0


def test_a_region_that_does_not_fit_the_step_budget_defers_whole():
    """A 2-block region beside two healthy decodes exceeds the step's
    input budget, so it defers WHOLE (no partial region, no ordinary
    forward of the damaged request) while the healthy decodes keep
    progressing; the plan stays over the same region and only its
    deferral counter moves."""
    scheduler = make_multi_scheduler(max_num_batched_tokens=33)
    a, b, c, x = damaged_scenario(
        scheduler, blocks=ASYMMETRIC, with_prefill=False
    )
    assert c is None

    # Region 0 (one block) fits the step and is admitted.
    out = scheduler.schedule()
    assert out.num_scheduled_tokens[x.request_id] == BS
    plan = scheduler.recovery_plans[x.request_id]
    deliver_step_output(
        scheduler, out, [a, b, x], verdicts=[region_verdict(x, out)]
    )
    assert plan.region_index == 1 and plan.state == "DETECTED"
    assert x.num_computed_tokens == 160 * BS

    # Region 1 (two blocks) does not fit beside the two decodes: deferred.
    out = scheduler.schedule()
    assert x.request_id not in out.num_scheduled_tokens
    assert set(out.num_scheduled_tokens) == {a.request_id, b.request_id}
    assert (plan.region_index, plan.state) == (1, "DETECTED")
    assert plan.num_deferrals == 1
    assert x.num_computed_tokens == 160 * BS

    # A second step: the region is still whole and still deferred. The
    # healthy decode outputs of the deferred step are consumed first (a
    # scheduler step's output is delivered before the next schedule).
    deliver_step_output(scheduler, out, [a, b])
    out = scheduler.schedule()
    assert x.request_id not in out.num_scheduled_tokens
    assert plan.num_deferrals == 2
    assert plan.region_index == 1
