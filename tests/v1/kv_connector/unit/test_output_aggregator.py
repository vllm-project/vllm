# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import logging

import pytest

from vllm.distributed.kv_events import (
    BlockStored,
    KVCacheEvent,
    KVConnectorKVEvents,
)
from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorWorkerMetadata,
)
from vllm.distributed.kv_transfer.kv_connector.v1.lmcache_connector import (
    LMCacheKVEvents,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake_store.connector import (
    MooncakeStoreKVEvents,
)
from vllm.v1.outputs import (
    KVConnectorOutput,
    KVLoadAttestation,
    KVLoadFailureReport,
    ModelRunnerOutput,
    RepairResultReport,
)

pytestmark = pytest.mark.cpu_test


class DummyWorkerMeta(KVConnectorWorkerMetadata):
    def __init__(self, tags: set[str]):
        self.tags = set(tags)

    def aggregate(self, other: KVConnectorWorkerMetadata) -> "DummyWorkerMeta":
        assert isinstance(other, DummyWorkerMeta)
        return DummyWorkerMeta(self.tags | other.tags)


def _block_stored(*token_ids: int) -> BlockStored:
    return BlockStored(
        block_hashes=[b"\xab" * 32],
        parent_block_hash=None,
        token_ids=list(token_ids),
        block_size=4,
        lora_id=None,
        medium="CPU",
        lora_name=None,
    )


def make_lmcache_events(*token_ids: int) -> LMCacheKVEvents:
    events = LMCacheKVEvents(num_workers=1)
    events.add_events([_block_stored(*token_ids)])
    return events


def make_mooncake_events(*token_ids: int) -> MooncakeStoreKVEvents:
    events = MooncakeStoreKVEvents(num_workers=1)
    events.add_events([_block_stored(*token_ids)])
    return events


def lmcache_published(events: LMCacheKVEvents) -> list[KVCacheEvent]:
    """Mirror LMCacheConnectorV1.take_events: aggregate, then collect."""
    events.aggregate()
    return events.get_all_events()


class DummyModelRunnerOutput(ModelRunnerOutput):
    kv_connector_output: KVConnectorOutput

    def __init__(
        self,
        finished_sending: set[str] | None = None,
        finished_recving: set[str] | None = None,
        finished_recving_generations: dict[str, int] | None = None,
        invalid_block_ids: set[int] | None = None,
        failed_recving: set[str] | None = None,
        failed_sync_recving: set[str] | None = None,
        expected_finished_count: int = 0,
        load_failure_reports: list[KVLoadFailureReport] | None = None,
        load_attestations: list[KVLoadAttestation] | None = None,
        repair_results: list[RepairResultReport] | None = None,
        kv_connector_worker_meta: KVConnectorWorkerMetadata | None = None,
        kv_cache_events: KVConnectorKVEvents | None = None,
        mrope_position_deltas: dict[str, int] | None = None,
    ):
        self.kv_connector_output = KVConnectorOutput(
            finished_sending=finished_sending,
            finished_recving=finished_recving,
            finished_recving_generations=finished_recving_generations,
            invalid_block_ids=invalid_block_ids or set(),
            failed_recving=failed_recving or set(),
            failed_sync_recving=failed_sync_recving or set(),
            expected_finished_count=expected_finished_count,
            load_failure_reports=load_failure_reports,
            mrope_position_deltas=mrope_position_deltas,
            load_attestations=load_attestations,
            repair_results=repair_results,
            kv_connector_worker_meta=kv_connector_worker_meta,
            kv_cache_events=kv_cache_events,
        )

    def __repr__(self):
        return (
            f"DummyModelRunnerOutput("
            f"finished_sending={self.kv_connector_output.finished_sending},"
            f"finished_recving={self.kv_connector_output.finished_recving})"
            f"invalid_block_ids={self.kv_connector_output.invalid_block_ids})"
        )


def test_aggregate_workers_output():
    aggregator = KVOutputAggregator(expected_finished_count=2)

    output1 = DummyModelRunnerOutput()
    output2 = DummyModelRunnerOutput()

    aggregated_output = aggregator.aggregate([output1, output2])

    assert aggregated_output is output1
    aggregated_kv_output = output1.kv_connector_output
    assert aggregated_kv_output.finished_sending is None
    assert aggregated_kv_output.finished_recving is None
    assert not aggregated_kv_output.invalid_block_ids

    output1 = DummyModelRunnerOutput(
        finished_sending={"req1"}, finished_recving={"req2"}
    )
    output2 = DummyModelRunnerOutput(invalid_block_ids={1})

    aggregated_output = aggregator.aggregate([output1, output2])

    assert aggregated_output is output1
    aggregated_kv_output = output1.kv_connector_output
    assert aggregated_kv_output.finished_sending is None
    assert aggregated_kv_output.finished_recving is None
    assert aggregated_kv_output.invalid_block_ids == {1}

    output1 = DummyModelRunnerOutput(invalid_block_ids={2})
    output2 = DummyModelRunnerOutput(finished_sending={"req1"})

    aggregated_output = aggregator.aggregate([output1, output2])

    assert aggregated_output is output1
    aggregated_kv_output = output1.kv_connector_output
    assert aggregated_kv_output.finished_sending == {"req1"}
    assert aggregated_kv_output.finished_recving is None
    assert aggregated_kv_output.invalid_block_ids == {2}

    output1 = DummyModelRunnerOutput(invalid_block_ids={3, 4})
    output2 = DummyModelRunnerOutput(
        finished_recving={"req2"},
        invalid_block_ids={4, 5},
        failed_recving={"req3"},
    )

    aggregated_output = aggregator.aggregate([output1, output2])

    assert aggregated_output is output1
    aggregated_kv_output = output1.kv_connector_output
    assert aggregated_kv_output.finished_sending is None
    assert aggregated_kv_output.finished_recving == {"req2"}
    assert aggregated_kv_output.invalid_block_ids == {3, 4, 5}
    assert not aggregated_kv_output.failed_recving

    output1 = DummyModelRunnerOutput(finished_recving={"req3"})
    output2 = DummyModelRunnerOutput(finished_recving={"req3"})
    aggregated_output = aggregator.aggregate([output1, output2])
    assert aggregated_output is output1
    aggregated_kv_output = output1.kv_connector_output
    assert aggregated_kv_output.failed_recving == {"req3"}

    # Any worker may report a failed synchronous load.
    output1 = DummyModelRunnerOutput()
    output2 = DummyModelRunnerOutput(failed_sync_recving={"req4"})
    aggregated_output = aggregator.aggregate([output1, output2])
    assert aggregated_output is output1
    assert output1.kv_connector_output.failed_sync_recving == {"req4"}


def test_aggregate_workers_output_with_expected_finished_count():
    # We create the aggregator expecting to collect from 4 workers
    aggregator = KVOutputAggregator(expected_finished_count=4)
    assert aggregator._expected_finished_count == 4
    # Some request with default expected finished requests
    output1 = DummyModelRunnerOutput(finished_sending={"req1"})
    aggregated_output = aggregator.aggregate([output1])
    assert aggregated_output is output1
    aggregated_kv_output = output1.kv_connector_output
    # still expecting to collect from 4 workers
    assert aggregator._send_remaining_count["req1"] == 3
    assert not aggregated_kv_output.finished_sending
    assert not aggregated_kv_output.finished_recving

    # Workers discover and find that in this setup they only need to
    # collect from 2
    output1 = DummyModelRunnerOutput(
        finished_sending={"req1"}, expected_finished_count=2
    )
    output2 = DummyModelRunnerOutput(
        finished_recving={"req2"}, expected_finished_count=2
    )
    output3 = DummyModelRunnerOutput(finished_recving={"req2"})
    # Req2 only needs 2 acks
    aggregated_output = aggregator.aggregate([output1, output2, output3])
    assert aggregated_output is output1
    aggregated_kv_output = output1.kv_connector_output
    assert aggregated_kv_output.expected_finished_count == 2

    assert not aggregated_kv_output.finished_sending

    # Req2 is finished
    assert "req2" not in aggregator._recv_remaining_count
    assert aggregated_kv_output.finished_recving == {"req2"}

    # Req1 is still waiting for 2 more acks (expected_finished_count has no effect)
    # NOTE: This is to showcase dynamic update. Workers are responsible for
    # ensuring "req1" termination in this case
    assert aggregator._send_remaining_count["req1"] == 2


def test_replay_preserves_get_and_clear_fields():
    """Salvaged outputs must be replayed and their fields surfaced later."""
    aggregator = KVOutputAggregator(expected_finished_count=4)

    # Failed step: worker 0's output is salvaged, worker 1 is lost.
    salvaged = KVConnectorOutput(
        finished_sending={"req1"},
        finished_recving={"req2"},
        failed_recving={"req3"},
        invalid_block_ids={7},
        kv_connector_worker_meta=DummyWorkerMeta({"salvaged"}),
        kv_cache_events=make_lmcache_events(1, 2, 3, 4),
        expected_finished_count=2,
    )
    aggregator.ft_defer_kv_connector_outputs([salvaged, None])

    # Recovered step: both workers succeed.
    output0 = DummyModelRunnerOutput(
        finished_recving={"req3"},
        kv_connector_worker_meta=DummyWorkerMeta({"recovered"}),
        kv_cache_events=make_lmcache_events(9, 10, 11, 12),
    )
    output1 = DummyModelRunnerOutput(
        finished_sending={"req1"},
        finished_recving={"req2", "req3"},
    )
    aggregated = aggregator.aggregate([output0, output1])
    assert aggregated is not None
    kv = aggregated.kv_connector_output
    assert kv is not None

    assert kv.expected_finished_count == 2
    assert kv.finished_sending == {"req1"}
    assert kv.finished_recving == {"req2", "req3"}
    assert kv.failed_recving == {"req3"}
    assert kv.invalid_block_ids == {7}
    assert isinstance(kv.kv_connector_worker_meta, DummyWorkerMeta)
    assert kv.kv_connector_worker_meta.tags == {"salvaged", "recovered"}
    assert kv.kv_cache_events is not None
    all_token_ids = sorted(
        tuple(e.token_ids) for e in kv.kv_cache_events.get_all_events()
    )
    assert all_token_ids == [(9, 10, 11, 12)]


def test_replay_completes_finished_recving_votes():
    """Salvaged recv votes must complete via replay, or the request waits
    on WAITING_FOR_REMOTE_KVS forever."""
    aggregator = KVOutputAggregator(expected_finished_count=2)

    # Failed step: req1's recv votes completed (2/2), flagged as failed.
    aggregator.ft_defer_kv_connector_outputs(
        [
            KVConnectorOutput(finished_recving={"req1"}),
            KVConnectorOutput(finished_recving={"req1"}, failed_recving={"req1"}),
        ]
    )

    # Recovered step: nobody reports req1 anymore.
    aggregated = aggregator.aggregate(
        [DummyModelRunnerOutput(), DummyModelRunnerOutput()]
    )
    assert aggregated is not None
    kv = aggregated.kv_connector_output
    assert kv is not None
    assert kv.finished_recving == {"req1"}
    assert kv.failed_recving == {"req1"}


def test_salvaged_kv_cache_events_do_not_raise_quorum():
    """Salvaged events are extra votes only; quorum stays at live workers."""
    aggregator = KVOutputAggregator(expected_finished_count=2)

    # Failed step: only worker 0 reported event E0.
    aggregator.ft_defer_kv_connector_outputs(
        [KVConnectorOutput(kv_cache_events=make_lmcache_events(1, 2, 3, 4)), None]
    )

    # Recovered step: both workers report event E1.
    output0 = DummyModelRunnerOutput(kv_cache_events=make_lmcache_events(5, 6, 7, 8))
    output1 = DummyModelRunnerOutput(kv_cache_events=make_lmcache_events(5, 6, 7, 8))
    aggregated = aggregator.aggregate([output0, output1])
    assert aggregated is not None

    assert aggregated.kv_connector_output is not None
    events = aggregated.kv_connector_output.kv_cache_events
    assert events is not None
    assert events.get_number_of_workers() == 2
    # Mirror the LMCache consumer's take_events.
    assert [e.token_ids for e in lmcache_published(events)] == [[5, 6, 7, 8]]


def test_salvaged_votes_dropped_live_votes_unaffected_lmcache_exact_quorum():
    """A dropped salvaged vote must not take a live event down with it
    (LMCache exact-match quorum)."""
    aggregator = KVOutputAggregator(expected_finished_count=2)

    # Failed step: worker 0's vote for block E is salvaged.
    aggregator.ft_defer_kv_connector_outputs(
        [KVConnectorOutput(kv_cache_events=make_lmcache_events(1, 2, 3, 4)), None]
    )

    # Recovered step: the surviving worker reports the same block E while
    # the other live worker stays quiet.
    output0 = DummyModelRunnerOutput()
    output1 = DummyModelRunnerOutput(kv_cache_events=make_lmcache_events(1, 2, 3, 4))
    aggregated = aggregator.aggregate([output0, output1])
    assert aggregated is not None

    assert aggregated.kv_connector_output is not None
    events = aggregated.kv_connector_output.kv_cache_events
    assert events is not None
    assert len(events.get_all_events()) == 1
    assert [e.token_ids for e in lmcache_published(events)] == [[1, 2, 3, 4]]


def test_salvaged_votes_dropped_live_votes_unaffected_mooncake_quorum():
    """Same as the LMCache test, under MooncakeStore's >= quorum."""
    aggregator = KVOutputAggregator(expected_finished_count=2)

    # Failed step: worker 0's vote for block E is salvaged.
    aggregator.ft_defer_kv_connector_outputs(
        [KVConnectorOutput(kv_cache_events=make_mooncake_events(1, 2, 3, 4)), None]
    )

    # Recovered step: the surviving worker reports the same block E.
    output0 = DummyModelRunnerOutput()
    output1 = DummyModelRunnerOutput(kv_cache_events=make_mooncake_events(1, 2, 3, 4))
    aggregated = aggregator.aggregate([output0, output1])
    assert aggregated is not None

    assert aggregated.kv_connector_output is not None
    events = aggregated.kv_connector_output.kv_cache_events
    assert events is not None
    assert isinstance(events, MooncakeStoreKVEvents)
    # Mirror the MooncakeStore consumer (take_events -> pop_common_events).
    published = events.pop_common_events()
    assert [e.token_ids for e in published] == [[1, 2, 3, 4]]


def test_salvaged_event_votes_are_one_shot():
    """Salvaged votes must not leak into a later step's quorum."""
    aggregator = KVOutputAggregator(expected_finished_count=2)

    # Failed step: worker 0's vote for block E0 is salvaged.
    aggregator.ft_defer_kv_connector_outputs(
        [KVConnectorOutput(kv_cache_events=make_lmcache_events(1, 2, 3, 4)), None]
    )

    # Recovered step is quiet: no live events, salvaged votes discarded.
    aggregated = aggregator.aggregate(
        [DummyModelRunnerOutput(), DummyModelRunnerOutput()]
    )
    assert aggregated is not None
    assert aggregated.kv_connector_output is not None
    assert aggregated.kv_connector_output.kv_cache_events is None

    # A later step reports a different event: the salvaged votes must not
    # leak into this step's quorum.
    output0 = DummyModelRunnerOutput(kv_cache_events=make_lmcache_events(5, 6, 7, 8))
    output1 = DummyModelRunnerOutput(kv_cache_events=make_lmcache_events(5, 6, 7, 8))
    aggregated = aggregator.aggregate([output0, output1])
    assert aggregated is not None

    assert aggregated.kv_connector_output is not None
    events = aggregated.kv_connector_output.kv_cache_events
    assert events is not None
    assert [e.token_ids for e in lmcache_published(events)] == [[5, 6, 7, 8]]


def make_load_failure_report(request_id: str) -> KVLoadFailureReport:
    return KVLoadFailureReport(
        request_id=request_id,
        failed_block_ids=[7],
        token_span=(16, 32),
        rollback_boundary=16,
        observed_failed_layers=[3],
        healthy_above_span=True,
        restored_extent=64,
    )


def test_aggregate_load_failure_reports_from_all_ranks():
    """Every TP rank reports the same fault and the scheduler's consensus
    machinery consumes the per-rank reports: the aggregated output must
    carry ALL ranks' reports, not just the output rank's."""
    aggregator = KVOutputAggregator(expected_finished_count=2)
    report_rank0 = make_load_failure_report("req-1")
    report_rank1 = make_load_failure_report("req-2")
    output1 = DummyModelRunnerOutput(load_failure_reports=[report_rank0])
    output2 = DummyModelRunnerOutput(load_failure_reports=[report_rank1])

    aggregated = aggregator.aggregate([output1, output2])

    assert aggregated is output1
    kv_output = aggregated.kv_connector_output
    assert kv_output.load_failure_reports == [report_rank0, report_rank1]
    assert {r.request_id for r in kv_output.load_failure_reports} == {
        "req-1",
        "req-2",
    }


def test_aggregate_with_empty_or_absent_report_fields():
    """Ranks carrying None/empty for the report field (or no
    kv_connector_output at all) must not break the aggregation."""
    aggregator = KVOutputAggregator(expected_finished_count=2)
    output1 = DummyModelRunnerOutput()
    output2 = DummyModelRunnerOutput()

    aggregated = aggregator.aggregate([output1, output2])

    assert aggregated is output1
    assert not aggregated.kv_connector_output.load_failure_reports

    # Explicitly empty lists must not break the aggregation either.
    output1 = DummyModelRunnerOutput(load_failure_reports=[])
    output2 = DummyModelRunnerOutput(load_failure_reports=[])
    aggregator = KVOutputAggregator(expected_finished_count=2)
    aggregated = aggregator.aggregate([output1, output2])
    assert not aggregated.kv_connector_output.load_failure_reports

    # A rank whose kv_connector_output is None entirely is skipped, and
    # the surviving rank's report still carries through.
    report = make_load_failure_report("req-1")
    output1 = DummyModelRunnerOutput(load_failure_reports=[report])
    output2 = DummyModelRunnerOutput()
    output2.kv_connector_output = None
    aggregator = KVOutputAggregator(expected_finished_count=2)
    aggregated = aggregator.aggregate([output1, output2])
    assert aggregated.kv_connector_output.load_failure_reports == [report]


def test_single_rank_passes_reports_through():
    """Single-rank compatibility: the lone rank's reports pass through
    the aggregation unchanged."""
    aggregator = KVOutputAggregator(expected_finished_count=1)
    report = make_load_failure_report("req-1")
    output1 = DummyModelRunnerOutput(load_failure_reports=[report])

    aggregated = aggregator.aggregate([output1])

    assert aggregated is output1
    assert aggregated.kv_connector_output.load_failure_reports == [report]


def test_aggregate_invalid_block_ids_union_across_ranks_unchanged():
    """invalid_block_ids remains a set union across ranks (the
    pre-existing behavior the carry-through must not regress)."""
    aggregator = KVOutputAggregator(expected_finished_count=2)
    output1 = DummyModelRunnerOutput(invalid_block_ids={1, 2})
    output2 = DummyModelRunnerOutput(invalid_block_ids={2, 3})

    aggregated = aggregator.aggregate([output1, output2])

    assert aggregated.kv_connector_output.invalid_block_ids == {1, 2, 3}


def test_connector_output_positional_fields_unchanged():
    """KVConnectorOutput.appended load_failure_reports keeps external
    positional constructors binding the pre-existing fields."""
    import dataclasses

    names = [f.name for f in dataclasses.fields(KVConnectorOutput)]
    assert names[-4:] == [
        "load_failure_reports",
        "load_attestations",
        "repair_results",
        "finished_recving_generations",
    ]
    # A positional call through every pre-existing field (including
    # upstream's failed_sync_recving and kv_checksums) still binds those
    # fields, not the new one.
    output = KVConnectorOutput(
        None, None, None, None, None, set(), set(), None, set(), 2, None
    )
    assert output.expected_finished_count == 2
    assert output.failed_sync_recving == set()
    assert output.load_failure_reports is None
    assert output.load_attestations is None
    assert output.repair_results is None
    assert output.finished_recving_generations is None


def test_model_runner_output_transport_roundtrip_with_report():
    """A real ModelRunnerOutput carrying load-failure reports survives
    the worker->engine transports: the multiproc MessageQueue pickle
    path and the MsgpackEncoder wire encoding (structure accepted, no
    report loss)."""
    import pickle

    from vllm.v1.serial_utils import MsgpackEncoder

    report = make_load_failure_report("req-transport")
    output = ModelRunnerOutput(req_ids=["req-transport"], sampled_token_ids=[[5]])
    output.kv_connector_output = KVConnectorOutput(load_failure_reports=[report])

    back = pickle.loads(pickle.dumps(output, protocol=pickle.HIGHEST_PROTOCOL))
    (r,) = back.kv_connector_output.load_failure_reports
    assert r.request_id == "req-transport"
    assert r.failed_block_ids == report.failed_block_ids
    assert r.token_span == report.token_span
    assert r.rollback_boundary == report.rollback_boundary
    assert r.observed_failed_layers == report.observed_failed_layers
    assert r.healthy_above_span == report.healthy_above_span
    assert r.restored_extent == report.restored_extent
    assert r.source_rank == report.source_rank

    blob = b"".join(bytes(b) for b in MsgpackEncoder().encode(output))
    assert len(blob) > 0


def test_model_runner_output_transport_roundtrip_without_report():
    """The same transports stay healthy without reports: the channel is
    inert for connectors that produce none."""
    import pickle

    from vllm.v1.serial_utils import MsgpackEncoder

    output = ModelRunnerOutput(req_ids=["req-clean"], sampled_token_ids=[[7]])
    back = pickle.loads(pickle.dumps(output, protocol=pickle.HIGHEST_PROTOCOL))
    assert back.kv_connector_output is None
    blob = b"".join(bytes(b) for b in MsgpackEncoder().encode(output))
    assert len(blob) > 0


def make_repair_result(request_id: str, plan_id: int = 1) -> RepairResultReport:
    """A minimal legal per-rank repair verdict."""
    return RepairResultReport(
        request_id=request_id,
        plan_id=plan_id,
        epoch=7,
        structural_check=True,
        executed_layers=4,
        span=(96, 112),
    )


def test_aggregate_repair_verdicts_across_ranks():
    """The repair verdicts survive aggregation: the per-rank
    repair_results lists are concatenated across ranks."""
    aggregator = KVOutputAggregator(expected_finished_count=2)
    result_rank0 = make_repair_result("req-1", plan_id=1)
    result_rank1a = make_repair_result("req-2", plan_id=2)
    result_rank1b = make_repair_result("req-3", plan_id=3)
    output1 = DummyModelRunnerOutput(repair_results=[result_rank0])
    output2 = DummyModelRunnerOutput(repair_results=[result_rank1a, result_rank1b])

    aggregated = aggregator.aggregate([output1, output2])

    assert aggregated is output1
    assert aggregated.kv_connector_output.repair_results == [
        result_rank0,
        result_rank1a,
        result_rank1b,
    ]


def test_aggregate_attestations_from_all_ranks():
    """Every rank's positive transfer attestations survive aggregation
    (the completeness gate counts distinct stamped ranks against the TP
    size, so the per-rank lists must be concatenated, not merged)."""
    aggregator = KVOutputAggregator(expected_finished_count=2)
    a0 = make_load_failure_report.__globals__["KVLoadAttestation"](
        request_id="req-1",
        expected_objects=4,
        loaded_objects=4,
        failed_objects=0,
        certification="sha256",
        certified_objects=4,
        certification_failures=0,
        terminal=True,
    )
    a1 = make_load_failure_report.__globals__["KVLoadAttestation"](
        request_id="req-1",
        expected_objects=4,
        loaded_objects=4,
        failed_objects=0,
        certification="content",
        certified_objects=4,
        certification_failures=0,
        terminal=True,
    )
    output1 = DummyModelRunnerOutput(load_attestations=[a0])
    output2 = DummyModelRunnerOutput(load_attestations=[a1])

    aggregated = aggregator.aggregate([output1, output2])

    assert aggregated.kv_connector_output.load_attestations == [a0, a1]


def test_single_rank_passes_verdicts_through():
    aggregator = KVOutputAggregator(expected_finished_count=1)
    verdict = make_repair_result("req-1")
    output1 = DummyModelRunnerOutput(repair_results=[verdict])

    aggregated = aggregator.aggregate([output1])

    assert aggregated.kv_connector_output.repair_results == [verdict]

    # The multi-verdict shape: the list passes through unchanged.
    mixed_verdicts = [
        make_repair_result("req-1", plan_id=2),
        make_repair_result("req-2", plan_id=3),
    ]
    output1 = DummyModelRunnerOutput(repair_results=mixed_verdicts)
    aggregator = KVOutputAggregator(expected_finished_count=1)
    aggregated = aggregator.aggregate([output1])
    assert aggregated.kv_connector_output.repair_results == mixed_verdicts


def test_terminal_generation_quorum_requires_distinct_ranks():
    """A duplicate report from one rank does not complete the quorum while
    another rank is still writing; the generation is emitted only when every
    expected rank agreed."""
    aggregator = KVOutputAggregator(expected_finished_count=2)
    rank0 = DummyModelRunnerOutput(
        finished_recving={"req-1"},
        finished_recving_generations={"req-1": 5},
    )
    quiet = DummyModelRunnerOutput()
    first = aggregator.aggregate([rank0, quiet])
    assert not first.kv_connector_output.finished_recving
    duplicate = aggregator.aggregate([rank0, quiet])
    assert not duplicate.kv_connector_output.finished_recving
    rank1 = DummyModelRunnerOutput(
        finished_recving={"req-1"},
        finished_recving_generations={"req-1": 5},
    )
    complete = aggregator.aggregate([quiet, rank1])
    assert complete.kv_connector_output.finished_recving == {"req-1"}
    assert complete.kv_connector_output.finished_recving_generations == {"req-1": 5}


def test_terminal_generation_conflict_omits_generation_and_logs(caplog):
    """Ranks naming different attempts for the same request id fail closed:
    the terminal set still completes the quorum, but no generation is emitted."""
    aggregator = KVOutputAggregator(expected_finished_count=2)
    rank0 = DummyModelRunnerOutput(
        finished_recving={"req-1"},
        finished_recving_generations={"req-1": 5},
    )
    rank1 = DummyModelRunnerOutput(
        finished_recving={"req-1"},
        finished_recving_generations={"req-1": 6},
    )
    with caplog.at_level(
        logging.ERROR, logger="vllm.distributed.kv_transfer.kv_connector.utils"
    ):
        aggregated = aggregator.aggregate([rank0, rank1])
    kv = aggregated.kv_connector_output
    assert kv.finished_recving == {"req-1"}
    assert kv.finished_recving_generations is None
    assert "no unambiguous transfer-attempt identity" in caplog.text


def test_terminal_generation_absent_on_one_rank_omits_generation():
    """One rank echoing the generation and another omitting it is ambiguous."""
    aggregator = KVOutputAggregator(expected_finished_count=2)
    rank0 = DummyModelRunnerOutput(
        finished_recving={"req-1"},
        finished_recving_generations={"req-1": 5},
    )
    rank1 = DummyModelRunnerOutput(finished_recving={"req-1"})
    aggregated = aggregator.aggregate([rank0, rank1])
    kv = aggregated.kv_connector_output
    assert kv.finished_recving == {"req-1"}
    assert kv.finished_recving_generations is None


def test_early_failed_recving_without_generation_is_preserved():
    """A rank can report a failure before the terminal pass supplies the
    attempt identity; a later terminal generation must not drop that failure."""
    aggregator = KVOutputAggregator(expected_finished_count=2)
    # Rank 0 reports the failure early, without the terminal or generation.
    rank0_early = DummyModelRunnerOutput(failed_recving={"req-1"})
    quiet = DummyModelRunnerOutput()
    early = aggregator.aggregate([rank0_early, quiet])
    assert not early.kv_connector_output.finished_recving
    assert not early.kv_connector_output.failed_recving
    # The terminal pass arrives with the generation on both ranks.
    rank0_terminal = DummyModelRunnerOutput(
        finished_recving={"req-1"},
        finished_recving_generations={"req-1": 5},
    )
    rank1_terminal = DummyModelRunnerOutput(
        finished_recving={"req-1"},
        finished_recving_generations={"req-1": 5},
    )
    complete = aggregator.aggregate([rank0_terminal, rank1_terminal])
    kv = complete.kv_connector_output
    assert kv.finished_recving == {"req-1"}
    assert kv.finished_recving_generations == {"req-1": 5}
    assert kv.failed_recving == {"req-1"}


def test_same_step_failed_recving_with_generation_is_preserved():
    aggregator = KVOutputAggregator(expected_finished_count=2)
    kv0 = DummyModelRunnerOutput(
        finished_recving={"req-1"},
        failed_recving={"req-1"},
        finished_recving_generations={"req-1": 5},
    )
    kv1 = DummyModelRunnerOutput(
        finished_recving={"req-1"},
        failed_recving={"req-1"},
        finished_recving_generations={"req-1": 5},
    )
    aggregated = aggregator.aggregate([kv0, kv1])
    assert aggregated.kv_connector_output.finished_recving == {"req-1"}
    assert aggregated.kv_connector_output.failed_recving == {"req-1"}
    assert aggregated.kv_connector_output.finished_recving_generations == {"req-1": 5}


def test_stale_failed_recving_with_older_generation_is_dropped(caplog):
    """A failure explicitly naming an older attempt does not attach to the
    newer attempt's terminal."""
    aggregator = KVOutputAggregator(expected_finished_count=2)
    # Rank 0 reports an older attempt's failure (generation 4) before the
    # newer attempt's terminal (generation 5) arrives.
    rank0_old_failure = DummyModelRunnerOutput(
        failed_recving={"req-1"},
        finished_recving_generations={"req-1": 4},
    )
    quiet = DummyModelRunnerOutput()
    aggregator.aggregate([rank0_old_failure, quiet])
    rank0_terminal = DummyModelRunnerOutput(
        finished_recving={"req-1"},
        finished_recving_generations={"req-1": 5},
    )
    rank1_terminal = DummyModelRunnerOutput(
        finished_recving={"req-1"},
        finished_recving_generations={"req-1": 5},
    )
    with caplog.at_level(
        logging.ERROR, logger="vllm.distributed.kv_transfer.kv_connector.utils"
    ):
        aggregated = aggregator.aggregate([rank0_terminal, rank1_terminal])
    kv = aggregated.kv_connector_output
    assert kv.finished_recving == {"req-1"}
    assert kv.finished_recving_generations == {"req-1": 5}
    assert not kv.failed_recving
    assert "dropping the stale failure" in caplog.text
