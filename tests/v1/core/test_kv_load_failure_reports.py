# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Scheduler-side consumption of the structured load-failure reporting
channel under the EXISTING policies.

The reporting channel (KVConnectorOutput.load_failure_reports) is
transport-only until the repair policy interprets it. These tests pin
its fail-safe consumption under the existing fail / recompute
policies:

- a reported failure degrades the affected request to the policy's
  conservative treatment (the full-recompute floor: no prefix of an
  external claim whose failure was reported can be trusted), never
  the engine (regression pin for the A-1/D4
  fix: the pre-fix behavior was an engine-wide RuntimeError);
- reports for unknown or finished requests are dropped loudly;
- malformed reports take the same request-scoped refusal;
- consumers of an already-matched claim are rewound when the failure
  is reported late (the consumer-invalidation walk);
- a request whose evidence failed closed is never re-consulted for
  an external hit (the unbounded-re-attempt guard);
- structured reports on a multi-group layout reject the whole step at
  the boundary, before any output is consumed or published;
- the TP=1 and TP=2 transport tests drive the real connector getter and
  CPU worker output assembly; TP=2 aggregation preserves rank 0/1 and
  the TP=1 stamp applies only on the UniProc path;
- a healthy step is byte-identical with the channel idle.
"""

from unittest.mock import Mock

import pytest

from tests.v1.kv_connector.unit.utils import (
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.outputs import KVConnectorOutput, KVLoadFailureReport
from vllm.v1.request import RequestStatus

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

BS = 16  # the fixture's block_size


def make_async_report_scheduler(**kwargs) -> Scheduler:
    """The report fixture on the real AsyncScheduler: async scheduling
    lets a step's output be consumed after the next step is already
    scheduled (the queued-output shape the reviewer asked for)."""
    vllm_config = create_vllm_config(
        model="facebook/opt-125m",
        hf_overrides={"num_hidden_layers": 16, "max_position_embeddings": 4096},
        max_num_batched_tokens=kwargs.pop("max_num_batched_tokens", 4096),
        kv_load_failure_policy=kwargs.pop("kv_load_failure_policy", "recompute"),
    )
    vllm_config.scheduler_config.async_scheduling = True
    return create_scheduler(vllm_config, **kwargs)


def make_scheduler(**kwargs) -> Scheduler:
    vllm_config = create_vllm_config(
        model="facebook/opt-125m",
        # Same geometry as the original fixture model (16 hidden
        # layers, long context) so the validation battery's bounds and
        # the prompt-length fixtures are unchanged.
        hf_overrides={"num_hidden_layers": 16, "max_position_embeddings": 8192},
        max_num_batched_tokens=kwargs.pop("max_num_batched_tokens", 4096),
        kv_load_failure_policy=kwargs.pop("kv_load_failure_policy", "recompute"),
    )
    # Pin the plain Scheduler (the fixture default resolves
    # async_scheduling to the AsyncScheduler on this platform).
    vllm_config.scheduler_config.async_scheduling = False
    if not kwargs.pop("enable_prefix_caching", True):
        vllm_config.cache_config.enable_prefix_caching = False
    return create_scheduler(vllm_config, **kwargs)


def admit_sync_external_hit(scheduler: Scheduler, request, num_tokens: int) -> None:
    """One connector Mock answering a sync external hit: the request is
    admitted RUNNING with the external tokens committed as computed."""
    scheduler.connector = Mock()
    scheduler.connector.get_num_new_matched_tokens.side_effect = lambda req, _: (
        (num_tokens, False) if req is request else (0, False)
    )
    scheduler.connector.request_finished.return_value = (False, None)
    scheduler.connector.take_events.return_value = ()
    scheduler.connector.get_external_cache_hit_sources.return_value = None
    scheduler.connector.get_loaded_kv_cache_group_ids_for_prefix.return_value = ()


def _structured_report(scheduler, r1, failed_block_idx=96, **overrides):
    (block_ids,) = scheduler.kv_cache_manager.get_block_ids(r1.request_id)
    fields = dict(
        request_id=r1.request_id,
        failed_block_ids=[block_ids[failed_block_idx]],
        token_span=(96 * BS, 97 * BS),
        rollback_boundary=96 * BS,
        observed_failed_layers=[3],
        healthy_above_span=True,
        restored_extent=3072,
        # The conforming shape: the rank tag the TP output aggregator
        # (or the TP=1 executor stamp) authoritatively applies.
        source_rank=0,
    )
    fields.update(overrides)
    return KVLoadFailureReport(**fields)


def make_multi_group_scheduler(
    policy: str = "recompute", async_scheduling: bool = False
) -> Scheduler:
    """A valid two-group KV cache layout: both groups allocate and cache."""
    import torch

    from tests.v1.kv_connector.unit.utils import make_kv_cache_group
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig

    vllm_config = create_vllm_config(
        kv_load_failure_policy=policy,
        max_num_batched_tokens=4096,
    )
    vllm_config.scheduler_config.async_scheduling = async_scheduling
    spec = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    return create_scheduler(
        vllm_config,
        kv_cache_config=KVCacheConfig(
            num_blocks=10000,
            kv_cache_tensors=[],
            kv_cache_groups=[
                make_kv_cache_group(["layer_a"], spec),
                make_kv_cache_group(["layer_b"], spec),
            ],
        ),
    )


def make_multi_group_shared_pair(policy: str = "recompute"):
    """Two live, already matched requests sharing the same allocated block
    in every KV cache group of a valid multi-group layout.

    r1 prefills 512 tokens; r2 has the identical prompt and matches r1's
    cached prefix, so both are RUNNING and scheduled to emit in the next
    step. Returns (scheduler, r1, r2, out, shared_block_ids).
    """
    scheduler = make_multi_group_scheduler(policy, async_scheduling=False)
    r1 = create_request(request_id=1, num_tokens=512)
    scheduler.add_request(r1)
    out1 = scheduler.schedule()
    assert r1.request_id in out1.num_scheduled_tokens
    deliver(scheduler, out1, [r1])
    assert r1.num_output_tokens == 1
    r2 = create_request(request_id=1, num_tokens=512)
    r2.request_id = "id-2"
    scheduler.add_request(r2)
    out = scheduler.schedule()
    assert r2.num_computed_tokens == 512
    assert r1.request_id in out.num_scheduled_tokens
    assert r2.request_id in out.num_scheduled_tokens
    groups1 = scheduler.kv_cache_manager.get_block_ids(r1.request_id)
    groups2 = scheduler.kv_cache_manager.get_block_ids(r2.request_id)
    assert len(groups1) == len(groups2) == 2
    shared = []
    for g, (b1, b2) in enumerate(zip(groups1, groups2)):
        common = [bid for bid in b1 if bid in set(b2)]
        assert common, f"no shared block in KV cache group {g}"
        mgr = scheduler.kv_cache_manager.coordinator.single_type_managers[g]
        for bid in common:
            assert mgr.block_pool.blocks[bid].ref_cnt >= 2
        shared.append(common[0])
    return scheduler, r1, r2, out, shared


def _multi_group_report(r1, shared_block_ids):
    return KVLoadFailureReport(
        request_id=r1.request_id,
        failed_block_ids=[shared_block_ids[0]],
        token_span=(16, 32),
        rollback_boundary=16,
        observed_failed_layers=[3],
        healthy_above_span=True,
        restored_extent=512,
        source_rank=0,
    )


def deliver(scheduler, out, reqs, reports=(), finished_recving=None):
    output = create_model_runner_output(reqs=list(reqs), use_eos=False)
    output.kv_connector_output = KVConnectorOutput(
        finished_recving=finished_recving,
        load_failure_reports=list(reports) or None,
    )
    results = scheduler.update_from_output(out, output)
    return output, results


def test_reports_under_recompute_policy_fail_request_closed():
    """A connector emitting structured reports under a
    non-repair policy fails the affected request closed; the engine and
    every other request survive."""
    scheduler = make_scheduler(kv_load_failure_policy="recompute")
    r1 = create_request(num_tokens=3072)
    scheduler.add_request(r1)
    out1 = scheduler.schedule()
    report = _structured_report(scheduler, r1)
    # Pre-fix behavior: RuntimeError("the repair policy is required to
    # consume transfer evidence") killed the engine.
    deliver(scheduler, out1, [r1], reports=[report])
    # The request degrades to the recompute floor; the engine lives on.
    assert r1.num_computed_tokens == 0
    assert r1.request_id in scheduler._untrusted_external_reqs
    out2 = scheduler.schedule()
    assert out2 is not None


def test_reports_under_fail_policy_error_the_request():
    """Under kv_load_failure_policy='fail' the affected request is
    errored through the existing failure union, exactly like the flat
    channels."""
    scheduler = make_scheduler(kv_load_failure_policy="fail")
    r1 = create_request(num_tokens=3072)
    scheduler.add_request(r1)
    out1 = scheduler.schedule()
    report = _structured_report(scheduler, r1)
    deliver(scheduler, out1, [r1], reports=[report])
    assert r1.is_finished()
    assert r1.status == RequestStatus.FINISHED_ERROR


def test_reports_for_unknown_request_are_dropped():
    scheduler = make_scheduler(kv_load_failure_policy="recompute")
    r1 = create_request(num_tokens=3072)
    scheduler.add_request(r1)
    out1 = scheduler.schedule()
    report = _structured_report(scheduler, r1)
    report.request_id = "no-such-request"
    deliver(scheduler, out1, [r1], reports=[report])
    # The real request's step is untouched by a bogus foreign report.
    assert not r1.is_finished()
    assert r1.request_id not in scheduler._untrusted_external_reqs
    assert scheduler.schedule() is not None


def test_malformed_reports_fail_the_request_closed():
    """A report that fails the geometry battery is uninterpretable: the
    affected request still takes the request-scoped refusal (never an
    engine crash, never a silent ignore)."""
    scheduler = make_scheduler(kv_load_failure_policy="recompute")
    r1 = create_request(num_tokens=3072)
    scheduler.add_request(r1)
    out1 = scheduler.schedule()
    report = _structured_report(scheduler, r1, rollback_boundary=96 * BS + 8)
    deliver(scheduler, out1, [r1], reports=[report])
    assert r1.num_computed_tokens == 0
    assert r1.request_id in scheduler._untrusted_external_reqs


def test_consumer_of_reported_claim_rewound():
    """When a failure report is judged after the external claim was
    published, every request that matched the published prefix is
    rewound below the failed blocks."""
    scheduler = make_scheduler(
        kv_load_failure_policy="recompute", enable_prefix_caching=True
    )
    r1 = create_request(request_id=1, num_tokens=3328)
    scheduler.add_request(r1)
    admit_sync_external_hit(scheduler, r1, 3072)
    scheduler.schedule()
    (bids1,) = scheduler.kv_cache_manager.get_block_ids(r1.request_id)
    corrupt = bids1[96]
    assert scheduler.kv_cache_manager.block_pool.blocks[corrupt].block_hash is not None
    # r2 matches the published prefix (including the corrupt block).
    scheduler.connector.get_num_new_matched_tokens.side_effect = lambda req, _: (
        0,
        False,
    )
    r2 = create_request(request_id=1, num_tokens=3328)
    r2.request_id = "id-2"
    scheduler.add_request(r2)
    out2 = scheduler.schedule()
    assert r2.num_computed_tokens == 3328
    # The late failure report for r1's claim.
    report = _structured_report(scheduler, r1)
    deliver(scheduler, out2, [r2], reports=[report])
    # Pre-fix shape: r2 kept computed=3328 over the corrupt region.
    assert r2.num_computed_tokens <= 1536
    assert scheduler.kv_cache_manager.block_pool.blocks[corrupt].block_hash is None


def test_shared_consumers_same_step_outputs_suppressed():
    """Two and three consumers matched a published prefix whose block
    the reporting request now fails: none of them may emit a same-step
    token computed from the unconfirmed KV. The consumers are rewound
    and their in-flight outputs suppressed, under both existing
    policies."""
    for policy in ("fail", "recompute"):
        scheduler = make_scheduler(
            kv_load_failure_policy=policy, enable_prefix_caching=True
        )
        r1 = create_request(request_id=1, num_tokens=3328)
        scheduler.add_request(r1)
        admit_sync_external_hit(scheduler, r1, 3072)
        scheduler.schedule()
        (bids1,) = scheduler.kv_cache_manager.get_block_ids(r1.request_id)
        # Three consumers match the published prefix (incl. the block).
        reporter = r1

        def answer(req, _reporter=reporter):
            return (0, False) if req is not _reporter else (3072, False)

        scheduler.connector.get_num_new_matched_tokens.side_effect = answer
        consumers = []
        for i in (2, 3, 4):
            c = create_request(request_id=1, num_tokens=3328)
            c.request_id = f"id-{i}"
            scheduler.add_request(c)
            consumers.append(c)
        out = scheduler.schedule()
        for c in consumers:
            assert c.num_computed_tokens == 3328
        # The late failure report arrives with the consumers' step.
        report = _structured_report(scheduler, r1)
        _, results = deliver(scheduler, out, consumers, reports=[report])
        # No consumer keeps computed tokens over the corrupt region...
        for c in consumers:
            assert c.num_computed_tokens <= 1536, (
                f"consumer {c.request_id} kept computed={c.num_computed_tokens} "
                f"under {policy}"
            )
        # ...and none emits a token computed from it: their outputs of
        # this step are suppressed (the failed-KV set covers every
        # affected request, not only the reporting one).
        for c in consumers:
            c_outputs = [
                o
                for ec in results.values()
                for o in ec.outputs
                if o.request_id == c.request_id
            ]
            assert not c_outputs or all(not o.new_token_ids for o in c_outputs), (
                f"{c.request_id} emitted over failed KV"
            )
            assert c.num_output_tokens == 0, (
                f"{c.request_id} appended a token over failed KV"
            )


def test_refused_request_external_source_not_reconsulted():
    """After the evidence failed closed once, a connector re-offering
    the same external hit cannot start another external attempt: the
    retry is a local recompute."""
    scheduler = make_scheduler(kv_load_failure_policy="recompute")
    r1 = create_request(num_tokens=3328)
    scheduler.add_request(r1)
    admit_sync_external_hit(scheduler, r1, 3072)
    out1 = scheduler.schedule()
    report = _structured_report(scheduler, r1)
    deliver(scheduler, out1, [r1], reports=[report])
    assert r1.num_computed_tokens == 0
    # The connector still offers the full external hit on re-offer...
    out2 = scheduler.schedule()
    # ...but the request recomputes LOCALLY: the whole prompt is
    # scheduled, no external tokens are credited.
    assert out2.num_scheduled_tokens.get(r1.request_id) == 3328


def test_healthy_step_unaffected_by_idle_channel():
    """With no reports the reporting channel is inert: an ordinary step
    behaves identically (no untrusted marks, normal progress)."""
    scheduler = make_scheduler(kv_load_failure_policy="recompute")
    r1 = create_request(num_tokens=3072)
    scheduler.add_request(r1)
    out1 = scheduler.schedule()
    deliver(scheduler, out1, [r1])
    assert not r1.is_finished()
    assert r1.num_computed_tokens > 0
    assert not scheduler._untrusted_external_reqs
    assert scheduler.schedule() is not None


def test_report_for_async_transfer_takes_the_failure_promotion():
    """A report arriving while the request waits for an async load must
    arm the promotion's FAILURE arm (the flat channels' treatment):
    the claim's blocks are freed and the failed-load zeroing bookkeeping
    applies -- the success arm must not publish the untrusted claim."""
    scheduler = make_scheduler(kv_load_failure_policy="recompute")
    r1 = create_request(num_tokens=3072)
    scheduler.add_request(r1)
    scheduler.connector = Mock()
    scheduler.connector.get_num_new_matched_tokens.side_effect = lambda req, _: (
        (3072, True) if req is r1 else (0, False)
    )
    scheduler.connector.request_finished.return_value = (False, None)
    scheduler.connector.take_events.return_value = ()
    scheduler.connector.get_external_cache_hit_sources.return_value = None
    scheduler.connector.get_loaded_kv_cache_group_ids_for_prefix.return_value = ()
    scheduler.connector.get_loaded_kv_cache_group_ids.return_value = ()
    out1 = scheduler.schedule()
    assert r1.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    report = _structured_report(scheduler, r1)
    deliver(scheduler, out1, [], reports=[report])
    assert r1.request_id in scheduler.failed_recving_kv_req_ids
    # The transfer terminates (as it does for a failed load): the
    # promotion then takes the failure arm, frees the claim, and the
    # request recomputes locally with no external tokens credited.
    scheduler.connector.get_num_new_matched_tokens.side_effect = lambda req, _: (
        (0, False)
    )
    out1b = scheduler.schedule()
    deliver(scheduler, out1b, [], finished_recving={r1.request_id})
    out2 = scheduler.schedule()
    assert r1.status == RequestStatus.RUNNING
    assert out2.num_scheduled_tokens.get(r1.request_id) == 3072


def test_queued_output_after_report_rewind_is_stale():
    """Under async scheduling a step's output can be consumed after the
    next step is already scheduled. When a structured report fails the
    load closed between the two, the OLD queued output -- computed over
    the failed claim -- must be drained, not published, even though the
    later output carries no report. Covers emitted tokens, stale-output
    accounting and a healthy queued control."""
    scheduler = make_async_report_scheduler(kv_load_failure_policy="recompute")
    r1 = create_request(num_tokens=3328)
    scheduler.add_request(r1)
    admit_sync_external_hit(scheduler, r1, 3072)
    # Step 1 is scheduled (async: its output stays queued while...)
    out1 = scheduler.schedule()
    assert r1.status == RequestStatus.RUNNING
    # ...step 2 is scheduled ahead (the first output still queued).
    out2 = scheduler.schedule()
    assert out2 is not None
    # The failure report arrives with step 1's output: the claim is
    # refused, the request rewound, and stale-output machinery armed.
    report = _structured_report(scheduler, r1)
    _, results1 = deliver(scheduler, out1, [r1], reports=[report])
    assert r1.num_computed_tokens == 0
    assert r1.drop_stale_output is True
    assert r1.num_stale_output_tokens >= r1.num_in_flight_tokens
    # Step 1's own tokens are suppressed this step.
    emitted1 = [
        o
        for ec in results1.values()
        for o in ec.outputs
        if o.request_id == r1.request_id
    ]
    assert not emitted1 or all(not o.new_token_ids for o in emitted1)
    assert r1.num_output_tokens == 0
    # Step 2's output arrives with NO report: the old result is now
    # stale and its tokens are dropped, never published.
    scheduler.connector.get_num_new_matched_tokens.side_effect = lambda req, _: (
        (0, False)
    )
    _, results2 = deliver(scheduler, out2, [r1])
    emitted2 = [
        o
        for ec in results2.values()
        for o in ec.outputs
        if o.request_id == r1.request_id
    ]
    assert not emitted2 or all(not o.new_token_ids for o in emitted2), (
        "queued pre-rewind output published after the report"
    )
    assert r1.num_output_tokens == 0


def test_queued_output_healthy_control_without_reports():
    """Control: the same two-queued-steps shape with NO failure report
    publishes step outputs normally -- the stale machinery is inert
    without a report (a healthy UniProc batch-queue analog at the
    scheduler seam)."""
    scheduler = make_async_report_scheduler(kv_load_failure_policy="recompute")
    r1 = create_request(num_tokens=3328)
    scheduler.add_request(r1)
    out1 = scheduler.schedule()
    out2 = scheduler.schedule()
    _, results1 = deliver(scheduler, out1, [r1])
    # A healthy prefill step carries no sampled token.
    assert not r1.drop_stale_output
    _, results2 = deliver(scheduler, out2, [r1])
    # A healthy queued step still makes ordinary progress.
    assert r1.num_computed_tokens > 0
    assert r1.num_stale_output_tokens == 0


@pytest.mark.parametrize("policy", ["fail", "recompute"])
def test_multi_group_shared_block_report_rejects_step(policy):
    """A structured report on a valid multi-group layout must reject the
    whole step at the boundary -- before consuming or publishing outputs --
    even when the reporter and a neighbor share the failed block and are
    both eligible to emit. State stays untouched; the same fixture without
    a report emits normally (positive control)."""
    # Positive control: the same fixture emits for both requests.
    scheduler, r1, r2, out, shared = make_multi_group_shared_pair(policy)
    _, results = deliver(scheduler, out, [r1, r2])
    emitted = {
        o.request_id for ec in results.values() for o in ec.outputs if o.new_token_ids
    }
    assert emitted == {r1.request_id, r2.request_id}
    assert r1.num_output_tokens == 2
    assert r2.num_output_tokens == 1

    # Failure: the report names the actual shared block ID.
    scheduler, r1, r2, out, shared = make_multi_group_shared_pair(policy)
    before = (
        r1.num_output_tokens,
        r2.num_output_tokens,
        r1.num_computed_tokens,
        r2.num_computed_tokens,
        list(r1.output_token_ids),
        list(r2.output_token_ids),
        r1.status,
        r2.status,
        scheduler.kv_cache_manager.get_block_ids(r1.request_id),
        scheduler.kv_cache_manager.get_block_ids(r2.request_id),
    )
    report = _multi_group_report(r1, shared)
    with pytest.raises(RuntimeError, match="multiple KV cache groups"):
        deliver(scheduler, out, [r1, r2], reports=[report])
    after = (
        r1.num_output_tokens,
        r2.num_output_tokens,
        r1.num_computed_tokens,
        r2.num_computed_tokens,
        list(r1.output_token_ids),
        list(r2.output_token_ids),
        r1.status,
        r2.status,
        scheduler.kv_cache_manager.get_block_ids(r1.request_id),
        scheduler.kv_cache_manager.get_block_ids(r2.request_id),
    )
    assert after == before
    assert r1.status == r2.status == RequestStatus.RUNNING
    assert r1.request_id not in scheduler._untrusted_external_reqs
    assert r2.request_id not in scheduler._untrusted_external_reqs


def test_repair_policy_rejects_multi_group_layout_at_init():
    """The repair envelope is one KV cache group: a multi-group layout with
    kv_load_failure_policy="repair" fails loudly at scheduler construction."""
    with pytest.raises(RuntimeError, match="single KV cache group"):
        make_multi_group_scheduler("repair")


def test_multi_group_shared_block_report_rejects_step_under_repair():
    """Even with the repair policy active, a structured report on a
    multi-group layout rejects the whole step at the boundary -- before
    output publication or any state mutation -- and the shared neighbor
    emits nothing. (Construction-time validation normally prevents this
    layout/policy combination, so the repair flags are flipped on an
    already-constructed multi-group scheduler to pin the step guard.)"""
    scheduler, r1, r2, out, shared = make_multi_group_shared_pair("recompute")
    scheduler.repair_kv_load_failures = True
    scheduler.recompute_kv_load_failures = False
    before = (
        r1.num_output_tokens,
        r2.num_output_tokens,
        r1.num_computed_tokens,
        r2.num_computed_tokens,
        list(r1.output_token_ids),
        list(r2.output_token_ids),
        r1.status,
        r2.status,
        scheduler.kv_cache_manager.get_block_ids(r1.request_id),
        scheduler.kv_cache_manager.get_block_ids(r2.request_id),
    )
    report = _multi_group_report(r1, shared)
    with pytest.raises(RuntimeError, match="multiple KV cache groups"):
        deliver(scheduler, out, [r1, r2], reports=[report])
    after = (
        r1.num_output_tokens,
        r2.num_output_tokens,
        r1.num_computed_tokens,
        r2.num_computed_tokens,
        list(r1.output_token_ids),
        list(r2.output_token_ids),
        r1.status,
        r2.status,
        scheduler.kv_cache_manager.get_block_ids(r1.request_id),
        scheduler.kv_cache_manager.get_block_ids(r2.request_id),
    )
    assert after == before
    assert r1.status == r2.status == RequestStatus.RUNNING
    assert r1.request_id not in scheduler._untrusted_external_reqs
    assert r2.request_id not in scheduler._untrusted_external_reqs


@pytest.mark.parametrize("policy", ["fail", "recompute"])
def test_multi_group_report_rejects_step_with_queued_async_output(policy):
    """Async scheduling: the report arrives while a later step's output is
    already queued. The rejection raises at the step boundary before any
    output is consumed, leaving token history, placeholders and blocks
    untouched; a healthy queued control still publishes normally."""
    # Failure path.
    scheduler = make_multi_group_scheduler(policy, async_scheduling=True)
    r1 = create_request(request_id=1, num_tokens=512)
    scheduler.add_request(r1)
    out1 = scheduler.schedule()
    deliver(scheduler, out1, [r1])
    r2 = create_request(request_id=1, num_tokens=512)
    r2.request_id = "id-2"
    scheduler.add_request(r2)
    out2 = scheduler.schedule()
    out3 = scheduler.schedule()  # queued ahead while out2 is pending
    assert r2.request_id in out2.num_scheduled_tokens
    assert r1.request_id in out3.num_scheduled_tokens
    assert r2.request_id in out3.num_scheduled_tokens
    groups1 = scheduler.kv_cache_manager.get_block_ids(r1.request_id)
    groups2 = scheduler.kv_cache_manager.get_block_ids(r2.request_id)
    shared0 = next(bid for bid in groups1[0] if bid in set(groups2[0]))
    report = _multi_group_report(r1, [shared0])
    before = (
        r1.num_output_tokens,
        r2.num_output_tokens,
        r1.num_computed_tokens,
        r2.num_computed_tokens,
        list(r1.output_token_ids),
        list(r2.output_token_ids),
        r1.num_output_placeholders,
        r2.num_output_placeholders,
    )
    with pytest.raises(RuntimeError, match="multiple KV cache groups"):
        deliver(scheduler, out2, [r1, r2], reports=[report])
    after = (
        r1.num_output_tokens,
        r2.num_output_tokens,
        r1.num_computed_tokens,
        r2.num_computed_tokens,
        list(r1.output_token_ids),
        list(r2.output_token_ids),
        r1.num_output_placeholders,
        r2.num_output_placeholders,
    )
    assert after == before
    assert not r1.drop_stale_output and not r2.drop_stale_output
    assert r1.num_stale_output_tokens == 0 and r2.num_stale_output_tokens == 0

    # Healthy control: same shape without a report publishes both steps.
    scheduler = make_multi_group_scheduler(policy, async_scheduling=True)
    r1 = create_request(request_id=1, num_tokens=512)
    scheduler.add_request(r1)
    out1 = scheduler.schedule()
    deliver(scheduler, out1, [r1])
    r2 = create_request(request_id=1, num_tokens=512)
    r2.request_id = "id-2"
    scheduler.add_request(r2)
    out2 = scheduler.schedule()
    out3 = scheduler.schedule()
    _, results2 = deliver(scheduler, out2, [r1, r2])
    emitted2 = {
        o.request_id for ec in results2.values() for o in ec.outputs if o.new_token_ids
    }
    assert emitted2 == {r1.request_id, r2.request_id}
    assert r1.num_output_tokens == 2
    assert r2.num_output_tokens == 1
    _, results3 = deliver(scheduler, out3, [r1, r2])
    emitted3 = {
        o.request_id for ec in results3.values() for o in ec.outputs if o.new_token_ids
    }
    assert emitted3 == {r1.request_id, r2.request_id}
    assert r1.num_output_tokens == 3
    assert r2.num_output_tokens == 2
    assert not r1.drop_stale_output and not r2.drop_stale_output


def test_multi_group_legacy_flat_channel_guard_unchanged():
    """Legacy compatibility control: a connector reporting through the
    existing flat invalid_block_ids channel on a multi-group layout
    keeps the upstream guard (a loud RuntimeError), unchanged by the
    structured-report channel."""
    import torch

    from tests.v1.kv_connector.unit.utils import make_kv_cache_group
    from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig

    vllm_config = create_vllm_config(
        kv_load_failure_policy="recompute",
        max_num_batched_tokens=4096,
    )
    vllm_config.scheduler_config.async_scheduling = False
    spec = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    scheduler = create_scheduler(
        vllm_config,
        kv_cache_config=KVCacheConfig(
            num_blocks=10000,
            kv_cache_tensors=[],
            kv_cache_groups=[
                make_kv_cache_group(["layer_a"], spec),
                make_kv_cache_group(["layer_b"], spec),
            ],
        ),
    )
    r1 = create_request(num_tokens=3072)
    scheduler.add_request(r1)
    out1 = scheduler.schedule()
    output = create_model_runner_output(reqs=[r1], use_eos=False)
    output.kv_connector_output = KVConnectorOutput(invalid_block_ids={4})
    with pytest.raises(RuntimeError, match="multiple KV cache groups"):
        scheduler.update_from_output(out1, output)


def test_repeated_report_delivery_is_idempotent():
    """Re-delivering the same report in a later update re-refuses
    harmlessly: the request stays at the recompute floor and the engine
    keeps scheduling."""
    scheduler = make_scheduler(kv_load_failure_policy="recompute")
    r1 = create_request(num_tokens=3072)
    scheduler.add_request(r1)
    out1 = scheduler.schedule()
    report = _structured_report(scheduler, r1)
    deliver(scheduler, out1, [r1], reports=[report])
    assert r1.num_computed_tokens == 0
    out2 = scheduler.schedule()
    deliver(scheduler, out2, [r1], reports=[report])
    assert r1.num_computed_tokens == 0
    assert not r1.is_finished()
    assert scheduler.schedule() is not None


class _FakeWorkerConnector:
    """Real-connector stand-in for the CPU worker output assembly: only the
    report getter carries evidence, every other hook returns the default."""

    def __init__(self, reports):
        self._reports = list(reports)
        self.cleared = 0

    def register_kv_caches(self, kv_caches):
        pass

    def set_host_xfer_buffer_ops(self, copy_operation):
        pass

    def wait_for_save(self):
        pass

    def get_transfer_results(self, finished_req_ids):
        from vllm.distributed.kv_transfer.kv_connector.v1.base import (
            KVConnectorTransferResults,
        )

        return KVConnectorTransferResults()

    def get_block_ids_with_load_errors(self):
        return set()

    def get_load_failure_reports(self):
        return list(self._reports)

    def get_load_attestations(self):
        return []

    def get_kv_connector_stats(self):
        return None

    def get_kv_connector_kv_cache_events(self):
        return None

    def build_connector_worker_meta(self):
        return None

    def clear_connector_metadata(self):
        self.cleared += 1


def _worker_kv_connector_output(vllm_config, reports):
    """Production CPU worker output assembly (ActiveKVConnector.post_forward)
    driven with the actual connector report getter."""
    from vllm.distributed.kv_transfer import kv_transfer_state
    from vllm.v1.worker.cpu.kv_connector import ActiveKVConnector

    fake = _FakeWorkerConnector(reports)
    old_agent = kv_transfer_state._KV_CONNECTOR_AGENT
    kv_transfer_state._KV_CONNECTOR_AGENT = fake
    try:
        worker = ActiveKVConnector(vllm_config, {})
        output = worker.post_forward(finished_req_ids=set())
    finally:
        kv_transfer_state._KV_CONNECTOR_AGENT = old_agent
    assert output is not None
    assert fake.cleared == 1
    return output


def test_tp1_uniproc_report_reaches_scheduler_rank_zero():
    """TP=1: the deployed UniProc branch stamps source_rank=0 on the worker
    output assembled from the connector getter, and the scheduler consumes
    the report."""
    from concurrent.futures import Future

    from vllm.v1.executor.uniproc_executor import _SourceRankStampedFuture

    scheduler = make_scheduler(kv_load_failure_policy="recompute")
    r1 = create_request(num_tokens=3328)
    scheduler.add_request(r1)
    admit_sync_external_hit(scheduler, r1, 3072)
    out1 = scheduler.schedule()
    report = _structured_report(scheduler, r1, source_rank=None)
    kv_output = _worker_kv_connector_output(scheduler.vllm_config, [report])
    (worker_report,) = kv_output.load_failure_reports
    assert worker_report.request_id == r1.request_id
    assert worker_report.source_rank is None
    model_output = create_model_runner_output(reqs=[r1], use_eos=False)
    model_output.kv_connector_output = kv_output
    inner = Future()
    inner.set_result(model_output)
    stamped = _SourceRankStampedFuture(inner).result()
    assert stamped is not None
    (stamped_report,) = stamped.kv_connector_output.load_failure_reports
    assert stamped_report.source_rank == 0
    assert stamped_report.request_id == r1.request_id
    scheduler.update_from_output(out1, stamped)
    assert r1.num_computed_tokens == 0
    assert r1.request_id in scheduler._untrusted_external_reqs
    assert scheduler.schedule() is not None


def test_tp1_worker_assembly_no_report_control_stays_healthy():
    """TP=1 no-report control: the same worker assembly and UniProc stamp
    with an empty report list leaves the scheduler on the healthy path."""
    from concurrent.futures import Future

    from vllm.v1.executor.uniproc_executor import _SourceRankStampedFuture

    scheduler = make_scheduler(kv_load_failure_policy="recompute")
    r1 = create_request(num_tokens=3328)
    scheduler.add_request(r1)
    admit_sync_external_hit(scheduler, r1, 3072)
    out1 = scheduler.schedule()
    kv_output = _worker_kv_connector_output(scheduler.vllm_config, [])
    assert not kv_output.load_failure_reports
    model_output = create_model_runner_output(reqs=[r1], use_eos=False)
    model_output.kv_connector_output = kv_output
    inner = Future()
    inner.set_result(model_output)
    stamped = _SourceRankStampedFuture(inner).result()
    assert stamped is not None
    scheduler.update_from_output(out1, stamped)
    assert r1.request_id not in scheduler._untrusted_external_reqs
    assert r1.num_computed_tokens > 0
    assert scheduler.schedule() is not None


def test_tp2_aggregated_reports_preserve_rank_and_scheduler_consumes():
    """TP=2: two worker outputs with distinct evidence are merged by
    KVOutputAggregator, which authoritatively stamps rank 0 and rank 1
    (the TP=1 stamp is never applied on this path); the scheduler consumes
    the aggregated result."""
    from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator

    scheduler = make_scheduler(kv_load_failure_policy="recompute")
    r1 = create_request(num_tokens=3328)
    scheduler.add_request(r1)
    admit_sync_external_hit(scheduler, r1, 3072)
    out1 = scheduler.schedule()
    (bids,) = scheduler.kv_cache_manager.get_block_ids(r1.request_id)
    report0 = KVLoadFailureReport(
        request_id=r1.request_id,
        failed_block_ids=[bids[96]],
        token_span=(96 * BS, 97 * BS),
        rollback_boundary=96 * BS,
        observed_failed_layers=[3],
        healthy_above_span=True,
        restored_extent=3072,
        source_rank=7,
    )
    report1 = KVLoadFailureReport(
        request_id=r1.request_id,
        failed_block_ids=[bids[96]],
        token_span=(96 * BS, 97 * BS),
        rollback_boundary=96 * BS,
        observed_failed_layers=[4],
        healthy_above_span=False,
        restored_extent=3056,
        source_rank=7,
    )
    outputs = []
    for report in (report0, report1):
        kv_output = _worker_kv_connector_output(scheduler.vllm_config, [report])
        model_output = create_model_runner_output(reqs=[r1], use_eos=False)
        model_output.kv_connector_output = kv_output
        outputs.append(model_output)
    aggregated = KVOutputAggregator(expected_finished_count=2).aggregate(outputs)
    assert aggregated is not None
    reports = aggregated.kv_connector_output.load_failure_reports
    assert [r.source_rank for r in reports] == [0, 1]
    assert [r.observed_failed_layers for r in reports] == [[3], [4]]
    assert [r.healthy_above_span for r in reports] == [True, False]
    assert [r.restored_extent for r in reports] == [3072, 3056]
    assert [r.failed_block_ids for r in reports] == [[bids[96]], [bids[96]]]
    scheduler.update_from_output(out1, aggregated)
    assert r1.num_computed_tokens == 0
    assert r1.request_id in scheduler._untrusted_external_reqs
    assert scheduler.schedule() is not None


def test_tp2_aggregated_no_report_control_stays_healthy():
    """TP=2 no-report control: aggregating two worker outputs with empty
    report lists leaves the scheduler on the healthy path."""
    from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator

    scheduler = make_scheduler(kv_load_failure_policy="recompute")
    r1 = create_request(num_tokens=3328)
    scheduler.add_request(r1)
    admit_sync_external_hit(scheduler, r1, 3072)
    out1 = scheduler.schedule()
    outputs = []
    for _ in range(2):
        kv_output = _worker_kv_connector_output(scheduler.vllm_config, [])
        model_output = create_model_runner_output(reqs=[r1], use_eos=False)
        model_output.kv_connector_output = kv_output
        outputs.append(model_output)
    aggregated = KVOutputAggregator(expected_finished_count=2).aggregate(outputs)
    assert aggregated is not None
    assert not aggregated.kv_connector_output.load_failure_reports
    scheduler.update_from_output(out1, aggregated)
    assert r1.request_id not in scheduler._untrusted_external_reqs
    assert r1.num_computed_tokens > 0
    assert scheduler.schedule() is not None
