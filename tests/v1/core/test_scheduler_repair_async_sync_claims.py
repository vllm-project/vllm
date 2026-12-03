# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The publication gate of a sync external claim under async scheduling.

Under the repair policy a sync external claim (load_async=False) is not
published at admission: ``_delayed_sync_claim_pubs`` holds it until the
delivery verdict of its own step, and ``_check_delivery_completeness`` fails
the request closed when that verdict does not carry complete, content-certified
evidence. With async scheduling the output of an earlier step is processed
between the claim's admission and the claim's own output; it is not the
verdict. The real AsyncScheduler, KVCacheManager and prefix cache are driven;
only the connector is a Mock.
"""

import pytest

from tests.v1.core.test_scheduler_repair_async_schedule_ahead import (
    CLAIM,
    HOLE_BLOCK,
    PROMPT,
    _block_ids,
    _lookup_by_independent_request,
    _output,
    _published_blocks,
    make_async_scheduler,
)
from tests.v1.core.test_scheduler_repair_budget import (
    _structured_report,
    _terminal_attestation,
    admit_sync_external_hit,
)
from tests.v1.kv_connector.unit.utils import (
    create_model_runner_output,
    create_request,
)
from vllm.v1.outputs import KVConnectorOutput
from vllm.v1.request import RequestStatus

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


def _answer_hits(scheduler, async_hits, sync_hit):
    """One connector Mock: a full-prompt async external hit for each of
    `async_hits` and a full-prompt sync external hit for `sync_hit`."""
    admit_sync_external_hit(scheduler, sync_hit, CLAIM)
    answer = scheduler.connector.get_num_new_matched_tokens.side_effect
    async_ids = {request.request_id for request in async_hits}
    scheduler.connector.get_num_new_matched_tokens.side_effect = lambda req, arg: (
        (CLAIM, True) if req.request_id in async_ids else answer(req, arg)
    )


def _claim_attestation(scheduler, claim):
    """The rank's terminal, content-certified attestation of the claim's
    transfer attempt."""
    return _terminal_attestation(
        claim.request_id,
        generation=scheduler._req_transfer_generation[claim.request_id],
    )


def _sync_claim_over_an_in_flight_healthy_step(scheduler):
    """[healthy k in flight] -> a sync external claim admitted (step S).
    Returns (claim, healthy, k, claim_step): the output of k is still pending
    when the claim is admitted, so it is processed before the output of S."""
    healthy = create_request(num_tokens=300)
    scheduler.add_request(healthy)
    in_flight = scheduler.schedule()
    assert in_flight.num_scheduled_tokens == {healthy.request_id: 300}
    claim = create_request(num_tokens=PROMPT, common_prefix_len=CLAIM)
    admit_sync_external_hit(scheduler, claim, CLAIM)
    scheduler.add_request(claim)
    claim_step = scheduler.schedule()
    assert claim_step.num_scheduled_tokens[claim.request_id] == PROMPT - CLAIM
    assert _published_blocks(scheduler, claim) == []
    assert scheduler._delayed_sync_claim_pubs == {claim.request_id}
    return claim, healthy, in_flight, claim_step


def _claim_step_output(scheduler, healthy, claim, *, certified=True):
    """The claim step's output: the sampled tokens of its two rows and, unless
    `certified` is False, the rank's terminal content certification of the
    attempt."""
    output = create_model_runner_output(reqs=[healthy, claim], use_eos=False)
    if certified:
        output.kv_connector_output = KVConnectorOutput(
            load_attestations=[_claim_attestation(scheduler, claim)]
        )
    return output


def test_healthy_sync_claim_is_published_by_its_own_step_only():
    """The earlier step's output neither judges nor publishes the claim; the
    claim's own output, carrying the certification, publishes it, and only then
    is it matchable."""
    scheduler = make_async_scheduler()
    claim, healthy, in_flight, claim_step = _sync_claim_over_an_in_flight_healthy_step(
        scheduler
    )

    scheduler.update_from_output(in_flight, _output(reqs=(healthy,)))
    assert len(healthy.output_token_ids) == 1
    assert claim.request_id not in scheduler._untrusted_external_reqs
    assert claim.num_computed_tokens == PROMPT
    assert _published_blocks(scheduler, claim) == []
    assert scheduler._delayed_sync_claim_pubs == {claim.request_id}
    other_blocks = _lookup_by_independent_request(scheduler)
    assert not set(other_blocks) & set(_block_ids(scheduler, claim))

    scheduler.update_from_output(
        claim_step, _claim_step_output(scheduler, healthy, claim)
    )
    assert len(healthy.output_token_ids) == 2
    assert scheduler._delayed_sync_claim_pubs == set()
    assert _published_blocks(scheduler, claim) == list(range(PROMPT // 16))
    assert claim.request_id not in scheduler._untrusted_external_reqs
    assert len(claim.output_token_ids) == 1


def test_sync_claim_without_evidence_fails_closed_at_its_own_step():
    """The gate itself is unchanged: a claim step whose output carries no
    certification fails the request closed and is never published."""
    scheduler = make_async_scheduler()
    claim, healthy, in_flight, claim_step = _sync_claim_over_an_in_flight_healthy_step(
        scheduler
    )

    scheduler.update_from_output(in_flight, _output(reqs=(healthy,)))
    assert claim.request_id not in scheduler._untrusted_external_reqs
    scheduler.update_from_output(
        claim_step,
        _claim_step_output(scheduler, healthy, claim, certified=False),
    )

    assert claim.request_id in scheduler._untrusted_external_reqs
    assert claim.num_computed_tokens == 0
    assert scheduler._delayed_sync_claim_pubs == set()
    assert _published_blocks(scheduler, claim) == []
    # The retry is a local recompute of the whole prompt: no second external
    # load, the blocks publish through the ordinary path as they are written.
    retry = scheduler.schedule()
    assert retry.num_scheduled_tokens[claim.request_id] == PROMPT
    assert claim.status == RequestStatus.RUNNING


def test_independent_request_cannot_match_a_sync_claim_before_its_verdict():
    """Between the claim's admission and its own output the claim's next row
    is admitted and other requests are looked up: nothing of the unverified
    claim is matchable. A failed delivery then leaves the independent request
    untouched."""
    scheduler = make_async_scheduler()
    claim, healthy, in_flight, claim_step = _sync_claim_over_an_in_flight_healthy_step(
        scheduler
    )
    scheduler.update_from_output(in_flight, _output(reqs=(healthy,)))

    other = create_request(num_tokens=PROMPT, common_prefix_len=CLAIM)
    scheduler.add_request(other)
    next_step = scheduler.schedule()  # before the claim's own output
    assert next_step.num_scheduled_tokens[claim.request_id] == 1
    assert set(_block_ids(scheduler, other)).isdisjoint(_block_ids(scheduler, claim))

    generation = scheduler._req_transfer_generation[claim.request_id]
    output = _claim_step_output(scheduler, healthy, claim, certified=False)
    output.kv_connector_output = KVConnectorOutput(
        load_failure_reports=[
            _structured_report(scheduler, claim, failed_block_idx=HOLE_BLOCK)
        ],
        load_attestations=[
            _terminal_attestation(
                claim.request_id,
                loaded=191,
                failed=1,
                certified=191,
                generation=generation,
            )
        ],
    )
    scheduler.update_from_output(claim_step, output)

    assert claim.request_id in scheduler.recovery_plans
    assert _published_blocks(scheduler, claim) == []
    assert set(_block_ids(scheduler, other)).isdisjoint(_block_ids(scheduler, claim))
