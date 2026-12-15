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
        hf_overrides={"num_hidden_layers": 16, "max_position_embeddings": 4096},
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
            assert not c_outputs or all(
                not o.new_token_ids for o in c_outputs
            ), f"{c.request_id} emitted over failed KV"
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


def test_reports_on_multi_group_layouts_fail_closed_without_crash():
    """Hybrid (multi-group) layouts are outside the single-group
    reporting contract: the structured-report path is rejected up front
    as unsupported for the layout (a named refusal, not a single-group
    fail-closed claim) and the reporting request still fails closed --
    never an unpack crash on the scheduler path."""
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
    groups = scheduler.kv_cache_manager.get_block_ids(r1.request_id)
    assert len(groups) == 2
    report = KVLoadFailureReport(
        request_id=r1.request_id,
        failed_block_ids=[groups[0][1]],
        token_span=(16, 32),
        rollback_boundary=16,
        observed_failed_layers=[3],
        healthy_above_span=True,
        restored_extent=3072,
    )
    deliver(scheduler, out1, [r1], reports=[report])
    assert r1.num_computed_tokens == 0
    assert r1.request_id in scheduler._untrusted_external_reqs
    assert scheduler.schedule() is not None


def test_multi_group_rejection_with_matched_consumer():
    """Negative control: on a multi-group layout, a second request
    (potential consumer of shared prefix blocks) coexists with the
    reporting request's refusal; the structured report is rejected as
    unsupported up front, the reporter fails closed, and the engine
    keeps serving. Group-aware consumer rewind stays explicitly out
    of scope: the report channel itself refuses rather than claiming
    fail-closed coverage. (A non-HMA connector cannot even schedule
    external hits on multi-group layouts -- upstream's own single-group
    assertion -- which is the deeper enforcement point.)"""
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
    scheduler.schedule()
    # A second request is scheduled beside the reporter (the real
    # connector offers it no external hits: local compute only).
    r2 = create_request(request_id=1, num_tokens=512)
    r2.request_id = "id-2"
    scheduler.add_request(r2)
    out2 = scheduler.schedule()
    assert r2.request_id in out2.num_scheduled_tokens
    report = KVLoadFailureReport(
        request_id=r1.request_id,
        failed_block_ids=[0],
        token_span=(16, 32),
        rollback_boundary=16,
        observed_failed_layers=[3],
        healthy_above_span=True,
        restored_extent=3072,
    )
    # The rejection is explicit (unsupported layout) and the reporter
    # fails closed; the engine and the neighbor survive.
    _, results = deliver(scheduler, out2, [r1, r2], reports=[report])
    assert r1.num_computed_tokens == 0
    assert r1.request_id in scheduler._untrusted_external_reqs
    out3 = scheduler.schedule()
    assert out3 is not None
    assert r2.request_id in out3.num_scheduled_tokens or r2.is_finished()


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


def test_report_travels_connector_worker_aggregator_to_scheduler():
    """End-to-end CPU fixture: a connector (worker side) producing a
    report, the KVOutputAggregator gathering two TP ranks, the UniProc
    TP=1 source-rank stamp, and the scheduler consuming the result --
    the report reaches the handler and the request is rewound."""
    from vllm.distributed.kv_transfer.kv_connector.utils import (
        KVOutputAggregator,
    )
    from vllm.v1.executor.uniproc_executor import _stamp_tp1_source_rank
    from vllm.v1.outputs import ModelRunnerOutput

    scheduler = make_scheduler(kv_load_failure_policy="recompute")
    r1 = create_request(num_tokens=3328)
    scheduler.add_request(r1)
    admit_sync_external_hit(scheduler, r1, 3072)
    out1 = scheduler.schedule()

    # Worker side: the connector hands its reports to the output.

    def worker_output(rank: int) -> ModelRunnerOutput:
        output = create_model_runner_output(reqs=[r1], use_eos=False)
        # Rank 1's copy carries the impersonation value the stamp must
        # overwrite; rank 0 reports the fault as every rank does.
        report = _structured_report(scheduler, r1, source_rank=rank)
        output.kv_connector_output = KVConnectorOutput(
            load_failure_reports=[report],
        )
        return output

    # Executor side: the TP output aggregator merges both ranks.
    aggregator = KVOutputAggregator(expected_finished_count=2)
    aggregated = aggregator.aggregate(
        [worker_output(0), worker_output(1)]
    )
    assert aggregated is not None
    reports = aggregated.kv_connector_output.load_failure_reports
    assert len(reports) == 2

    # UniProcExecutor's TP=1 stamp (the authoritative rank attribution).
    stamped = _stamp_tp1_source_rank(aggregated)
    for report in stamped.kv_connector_output.load_failure_reports:
        assert report.source_rank == 0

    # Scheduler side: the report is consumed and the request rewound.
    scheduler.update_from_output(out1, stamped)
    assert r1.num_computed_tokens == 0
    assert r1.request_id in scheduler._untrusted_external_reqs
    assert scheduler.schedule() is not None
