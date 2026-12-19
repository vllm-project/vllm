# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
from prometheus_client import CollectorRegistry

from vllm.config import SpeculativeConfig
from vllm.v1.engine import (
    EngineCoreEvent,
    EngineCoreEventType,
    EngineCoreOutput,
    EngineCoreOutputs,
    FinishReason,
)
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.metrics.iteration_workload import (
    QueuedWorkload,
    ScheduledWorkload,
)
from vllm.v1.metrics.spec_decode import (
    SpecDecodingLogging,
    SpecDecodingProm,
    SpecDecodingStats,
)
from vllm.v1.metrics.stats import (
    IterationStats,
    LoRARequestStates,
    PrefillStats,
    PrefixCacheStats,
    PromptTokenStats,
    RequestStateStats,
    SchedulerIterationDetails,
    SchedulerStats,
)
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder


@pytest.mark.parametrize(
    "num_verified_per_req, expected_per_pos",
    [([3, 0, 0], [1, 1, 1, 0, 0]), ([1, 1, 1], [3, 0, 0, 0, 0])],
)
def test_verified_counters_differ_from_proposals(
    num_verified_per_req, expected_per_pos
):
    registry = CollectorRegistry()
    config = SpeculativeConfig(
        method="ngram",  # no weights needed
        num_speculative_tokens=5,
    )
    prom = SpecDecodingProm(
        speculative_config=config,
        registry=registry,
        labelnames=["engine"],  # any string
        per_engine_labelvalues={0: ["0"]},  # any string
    )
    stats = SpecDecodingStats.new(num_spec_tokens=5)
    for num_verified in num_verified_per_req:
        stats.observe_draft_stats_per_req(
            num_draft_tokens=5,
            num_verified_tokens=num_verified,
            num_accepted_tokens=0,
        )
    assert stats.num_verified_tokens_per_pos == expected_per_pos
    assert sum(expected_per_pos) == stats.num_verified_tokens
    prom.observe(stats)

    samples = {
        sample.name: sample.value
        for metric in registry.collect()
        for sample in metric.samples
    }
    assert samples["vllm:spec_decode_num_drafts_total"] == 3
    assert samples["vllm:spec_decode_num_draft_tokens_total"] == 15
    assert samples["vllm:spec_decode_num_accepted_tokens_total"] == 0
    assert samples["vllm:spec_decode_num_verified_tokens_total"] == 3

    per_pos_name = "vllm:spec_decode_num_verified_tokens_per_pos_total"
    for pos, expected in enumerate(expected_per_pos):
        labels = {"engine": "0", "position": str(pos)}
        assert registry.get_sample_value(per_pos_name, labels) == expected


@pytest.mark.parametrize(
    "drafts, expected_rates, expected_draft_length",
    [
        # (num_draft_tokens, num_accepted_tokens) per request. Under dynamic SD
        # drafts can be shorter than num_speculative_tokens, so later
        # positions are drafted less often.
        ([(3, 2), (1, 1)], "1.000, 1.000, 0.000", "2.00"),
        ([(1, 1), (1, 0)], "0.500, nan, nan", "1.00"),
    ],
)
def test_per_position_acceptance_rate_counts_drafted_positions(
    drafts, expected_rates, expected_draft_length
):
    registry = CollectorRegistry()
    prom = SpecDecodingProm(
        speculative_config=SpeculativeConfig(method="ngram", num_speculative_tokens=3),
        registry=registry,
        labelnames=["engine"],
        per_engine_labelvalues={0: ["0"]},
    )
    stats = SpecDecodingStats.new(num_spec_tokens=3)
    for num_draft_tokens, num_accepted_tokens in drafts:
        stats.observe_draft_stats_per_req(
            num_draft_tokens=num_draft_tokens,
            num_accepted_tokens=num_accepted_tokens,
            num_verified_tokens=num_draft_tokens,
        )
    prom.observe(stats)
    spec_logging = SpecDecodingLogging()
    spec_logging.observe(stats)
    messages: list[str] = []
    spec_logging.log(log_fn=lambda fmt, *args: messages.append(fmt % args))

    assert f"Per-position acceptance rate: {expected_rates}," in messages[0]
    assert f"Mean draft length: {expected_draft_length}," in messages[0]
    per_pos_name = "vllm:spec_decode_num_draft_tokens_per_pos_total"
    for pos in range(3):
        labels = {"engine": "0", "position": str(pos)}
        expected = sum(1 for num_draft_tokens, _ in drafts if num_draft_tokens > pos)
        assert registry.get_sample_value(per_pos_name, labels) == expected


def test_adaptive_verified_budget_logging():
    stats = SpecDecodingStats.new(num_spec_tokens=5)
    stats.observe_draft_stats_per_req(
        num_draft_tokens=5, num_accepted_tokens=2, num_verified_tokens=3
    )

    spec_logging = SpecDecodingLogging()
    spec_logging.observe(stats)
    messages: list[str] = []
    spec_logging.log(log_fn=lambda fmt, *args: messages.append(fmt % args))

    assert len(messages) == 1
    assert "Verified: 3 tokens" in messages[0]


def test_iteration_stats_repr():
    iteration_stats = IterationStats()
    assert repr(iteration_stats).startswith("IterationStats(")


def test_scheduler_iteration_details_serialization():
    iteration_details = SchedulerIterationDetails(
        iteration_index=1,
        num_ctx_requests=2,
        num_ctx_tokens=3,
        num_generation_requests=4,
        num_generation_tokens=5,
        elapsed_ms=6.7,
        num_encoder_inputs=2,
        num_encoder_output_tokens=392,
        scheduled_workload=ScheduledWorkload(
            sum_decode_kv_tokens=9, var_decode_kv_tokens=0.5
        ),
    )
    queued_workload = QueuedWorkload(num_prefill_requests=1, sum_prefill_tokens=7)
    outputs = EngineCoreOutputs(
        scheduler_stats=SchedulerStats(
            kv_cache_usage=0.5,
            iteration_records=[iteration_details],
            queued_workload=queued_workload,
        )
    )

    encoded = MsgpackEncoder().encode(outputs)
    decoded = MsgpackDecoder(EngineCoreOutputs).decode(encoded)

    assert decoded.scheduler_stats is not None
    assert decoded.scheduler_stats.kv_cache_usage == 0.5
    assert decoded.scheduler_stats.iteration_records == [iteration_details]
    assert decoded.scheduler_stats.queued_workload == queued_workload


def test_prefix_cache_stats_hits_by_source_accumulate():
    stats = PrefixCacheStats()
    stats.record(
        num_tokens=8,
        num_hits=5,
        preempted=False,
        hits_by_source={CacheHitSource.HOST: 3, CacheHitSource.DISK: 2},
    )
    stats.record(
        num_tokens=8,
        num_hits=6,
        preempted=False,
        hits_by_source={CacheHitSource.P2P: 5, CacheHitSource.HOST: 1},
    )
    # Zero counts never create an entry.
    stats.record(
        num_tokens=8,
        num_hits=4,
        preempted=False,
        hits_by_source={CacheHitSource.DISK: 4, CacheHitSource.P2P: 0},
    )

    assert stats.hits_by_source == {
        CacheHitSource.HOST: 4,
        CacheHitSource.DISK: 6,
        CacheHitSource.P2P: 5,
    }
    assert sum(stats.hits_by_source.values()) == stats.hits == 15


def test_prefix_cache_stats_record_hits_by_source():
    stats = PrefixCacheStats()
    stats.record(num_tokens=32, num_hits=16, preempted=False)
    stats.record(
        num_tokens=32,
        num_hits=24,
        preempted=False,
        hits_by_source={CacheHitSource.HOST: 16, CacheHitSource.DISK: 8},
    )
    # Preempted re-admissions never contribute to hits or the split.
    stats.record(
        num_tokens=32,
        num_hits=32,
        preempted=True,
        hits_by_source={CacheHitSource.P2P: 32},
    )
    # A connector miscount is reported as unspecified, not dropped or raised.
    stats.record(
        num_tokens=8,
        num_hits=8,
        preempted=False,
        hits_by_source={CacheHitSource.HOST: 4},
    )

    assert stats.requests == 3
    assert stats.hits == 48
    assert stats.preempted_hits == 32
    assert stats.hits_by_source == {
        CacheHitSource.HOST: 16,
        CacheHitSource.DISK: 8,
        CacheHitSource.EXTERNAL_UNSPECIFIED: 8,
    }
    assert sum(stats.hits_by_source.values()) == 48 - 16


def test_prefix_cache_stats_hits_by_source_serialization():
    connector_stats = PrefixCacheStats()
    connector_stats.record(
        num_tokens=16,
        num_hits=8,
        preempted=False,
        hits_by_source={CacheHitSource.P2P: 4, CacheHitSource.HOST: 4},
    )
    outputs = EngineCoreOutputs(
        scheduler_stats=SchedulerStats(
            connector_prefix_cache_stats=connector_stats,
        )
    )

    encoded = MsgpackEncoder().encode(outputs)
    decoded = MsgpackDecoder(EngineCoreOutputs).decode(encoded)

    assert decoded.scheduler_stats is not None
    assert decoded.scheduler_stats.connector_prefix_cache_stats is not None
    assert decoded.scheduler_stats.connector_prefix_cache_stats.hits_by_source == {
        CacheHitSource.P2P: 4,
        CacheHitSource.HOST: 4,
    }


def test_prefill_kv_computed_with_cache():
    """Test that prefill KV compute correctly excludes cached tokens."""
    iteration_stats = IterationStats()
    req_stats = RequestStateStats(arrival_time=0.0)
    req_stats.scheduled_ts = 0.1
    req_stats.first_token_ts = 0.5
    req_stats.last_token_ts = 5.0
    req_stats.num_generation_tokens = 50

    # Case 1: With prefix cache (1200 tokens cached)
    iteration_stats.update_from_finished_request(
        finish_reason=FinishReason.STOP,
        request_id="test-req-001",
        num_prompt_tokens=10000,
        max_tokens_param=100,
        req_stats=req_stats,
        num_cached_tokens=1200,
    )

    finished_req = iteration_stats.finished_requests[0]
    assert finished_req.num_prompt_tokens == 10000
    assert finished_req.num_cached_tokens == 1200
    assert finished_req.request_id == "test-req-001"

    # Verify calculation: prefill KV = prompt tokens - cached tokens
    prefill_kv_computed = finished_req.num_prompt_tokens - max(
        finished_req.num_cached_tokens, 0
    )
    assert prefill_kv_computed == 8800  # 10000 - 1200


def test_prefill_kv_computed_no_cache():
    """Test prefill KV compute without prefix caching."""
    iteration_stats = IterationStats()
    req_stats = RequestStateStats(arrival_time=0.0)
    req_stats.scheduled_ts = 0.1
    req_stats.first_token_ts = 0.5
    req_stats.last_token_ts = 2.0
    req_stats.num_generation_tokens = 10

    # Case 2: No prefix cache
    iteration_stats.update_from_finished_request(
        finish_reason=FinishReason.STOP,
        request_id="test-req-002",
        num_prompt_tokens=2000,
        max_tokens_param=100,
        req_stats=req_stats,
        num_cached_tokens=0,
    )

    finished_req = iteration_stats.finished_requests[0]
    assert finished_req.num_prompt_tokens == 2000
    assert finished_req.num_cached_tokens == 0
    assert finished_req.request_id == "test-req-002"

    # Verify calculation: prefill KV = full prompt when no cache
    prefill_kv_computed = finished_req.num_prompt_tokens - max(
        finished_req.num_cached_tokens, 0
    )
    assert prefill_kv_computed == 2000


def test_prefill_kv_computed_edge_cases():
    """Test edge cases for prefill KV compute calculation."""
    iteration_stats = IterationStats()
    req_stats = RequestStateStats(arrival_time=0.0)
    req_stats.scheduled_ts = 0.1
    req_stats.first_token_ts = 0.5
    req_stats.last_token_ts = 1.0
    req_stats.num_generation_tokens = 1

    # Case 3: Negative num_cached_tokens (shouldn't happen, but handle gracefully)
    iteration_stats.update_from_finished_request(
        finish_reason=FinishReason.STOP,
        request_id="test-req-003",
        num_prompt_tokens=100,
        max_tokens_param=10,
        req_stats=req_stats,
        num_cached_tokens=-1,
    )

    finished_req = iteration_stats.finished_requests[0]
    # max() should handle negative values
    prefill_kv_computed = finished_req.num_prompt_tokens - max(
        finished_req.num_cached_tokens, 0
    )
    assert prefill_kv_computed == 100  # Should treat negative as 0
    assert finished_req.request_id == "test-req-003"

    # Case 4: All tokens cached (shouldn't happen in practice)
    iteration_stats2 = IterationStats()
    iteration_stats2.update_from_finished_request(
        finish_reason=FinishReason.STOP,
        request_id="test-req-004",
        num_prompt_tokens=100,
        max_tokens_param=10,
        req_stats=req_stats,
        num_cached_tokens=100,
    )

    finished_req2 = iteration_stats2.finished_requests[0]
    prefill_kv_computed2 = finished_req2.num_prompt_tokens - max(
        finished_req2.num_cached_tokens, 0
    )
    assert prefill_kv_computed2 == 0  # All cached, nothing computed
    assert finished_req2.request_id == "test-req-004"


def test_prompt_token_stats_all_computed():
    """Test all tokens computed locally, no caching."""
    stats = PromptTokenStats()

    # Case 1: No caching (All tokens computed locally)
    prefill_stats = PrefillStats()
    prefill_stats.set(
        num_prompt_tokens=1000,
        num_local_cached_tokens=0,
        num_external_cached_tokens=0,
    )
    stats.update_from_output(prefill_stats)

    assert stats.computed == 1000
    assert stats.local_cache_hit == 0
    assert stats.external_kv_transfer == 0
    assert stats.cached_tokens == 0
    assert stats.total == 1000


def test_prompt_token_stats_partial_local_cache():
    """Test partial local prefix cache hit."""
    stats = PromptTokenStats()

    # Case 2: Partial local cache
    prefill_stats = PrefillStats()
    prefill_stats.set(
        num_prompt_tokens=1000,
        num_local_cached_tokens=300,
        num_external_cached_tokens=0,
    )
    stats.update_from_output(prefill_stats)

    assert stats.computed == 700
    assert stats.local_cache_hit == 300
    assert stats.external_kv_transfer == 0
    assert stats.cached_tokens == 300
    assert stats.total == 1000


def test_prompt_token_stats_partial_external_transfer():
    """Test partial external KV transfer."""
    stats = PromptTokenStats()

    # Case 3: Partial external transfer
    prefill_stats = PrefillStats()
    prefill_stats.set(
        num_prompt_tokens=1000,
        num_local_cached_tokens=0,
        num_external_cached_tokens=500,
    )
    stats.update_from_output(prefill_stats)

    assert stats.computed == 500
    assert stats.local_cache_hit == 0
    assert stats.external_kv_transfer == 500
    assert stats.cached_tokens == 500
    assert stats.total == 1000


def test_prompt_token_stats_mixed_sources():
    """Test mix of local cache and external transfer."""
    stats = PromptTokenStats()

    # Case 4: Mixed sources
    prefill_stats = PrefillStats()
    prefill_stats.set(
        num_prompt_tokens=1000,
        num_local_cached_tokens=400,
        num_external_cached_tokens=200,
    )
    stats.update_from_output(prefill_stats)

    assert stats.computed == 400
    assert stats.local_cache_hit == 400
    assert stats.external_kv_transfer == 200
    assert stats.cached_tokens == 600
    assert stats.total == 1000


def test_prompt_token_stats_full_local_cache_recompute():
    """Test full local cache triggers last token recomputation.

    When all tokens are cached, the scheduler forces the model to recompute
    the last token (num_computed_tokens=1), with the rest from cache.
    """
    stats = PromptTokenStats()

    # Case 5: Full local cache (999 cached, 1 recomputed)
    prefill_stats = PrefillStats()
    prefill_stats.set(
        num_prompt_tokens=1000,
        num_local_cached_tokens=999,
        num_external_cached_tokens=0,
    )
    stats.update_from_output(prefill_stats)

    assert stats.computed == 1
    assert stats.local_cache_hit == 999
    assert stats.external_kv_transfer == 0
    assert stats.cached_tokens == 999
    assert stats.total == 1000


def test_prompt_token_stats_full_external_transfer_recompute():
    """Test full external transfer triggers last token recomputation."""
    stats = PromptTokenStats()

    # Case 6: Full external transfer (999 from external, 1 recomputed)
    prefill_stats = PrefillStats()
    prefill_stats.set(
        num_prompt_tokens=1000,
        num_local_cached_tokens=0,
        num_external_cached_tokens=999,
    )
    stats.update_from_output(prefill_stats)

    assert stats.computed == 1
    assert stats.local_cache_hit == 0
    assert stats.external_kv_transfer == 999
    assert stats.cached_tokens == 999
    assert stats.total == 1000


@pytest.mark.parametrize("reported", [None, True, False])
@pytest.mark.parametrize("frontend", [True, False])
def test_engine_core_watermarking_overrides_frontend_flag(frontend, reported):
    """EngineCore's flag replaces the frontend's guess; None keeps it."""
    req_stats = RequestStateStats(is_watermarked=frontend)
    IterationStats().update_from_output(
        EngineCoreOutput(request_id="r", new_token_ids=[1], watermarking=reported),
        engine_core_timestamp=0.0,
        is_prefilling=True,
        req_stats=req_stats,
        lora_states=LoRARequestStates(),
        lora_name=None,
    )
    assert req_stats.is_watermarked == (frontend if reported is None else reported)


def _observe(stats, req_stats, ts, is_prefilling, *events):
    stats.update_from_output(
        EngineCoreOutput(
            request_id="r",
            new_token_ids=[1],
            events=[EngineCoreEvent(t, e_ts) for t, e_ts in events] or None,
        ),
        engine_core_timestamp=ts,
        is_prefilling=is_prefilling,
        req_stats=req_stats,
        lora_states=LoRARequestStates(),
        lora_name=None,
    )


def test_streaming_input_intervals_use_last_input():
    """Each streaming input re-queues the session; intervals follow the last one."""
    queued, scheduled = EngineCoreEventType.QUEUED, EngineCoreEventType.SCHEDULED
    stats, req_stats = IterationStats(), RequestStateStats()
    # First input: queued at 100, scheduled at 101, tokens at 102 and 104.
    _observe(stats, req_stats, 102.0, True, (queued, 100.0), (scheduled, 101.0))
    _observe(stats, req_stats, 104.0, False)
    # Second input: queued at 200, scheduled at 205, tokens at 206 and 207.
    _observe(stats, req_stats, 206.0, True, (queued, 200.0), (scheduled, 205.0))
    _observe(stats, req_stats, 207.0, False)
    stats.update_from_finished_request(FinishReason.STOP, "r", 10, None, req_stats)

    finished = stats.finished_requests[0]
    assert finished.queued_time == pytest.approx(5.0)
    assert finished.prefill_time == pytest.approx(1.0)
    assert finished.inference_time == pytest.approx(2.0)
    assert finished.decode_time == pytest.approx(1.0)


def test_preemption_keeps_first_scheduled_ts():
    """A preempted request is not re-queued, so its interval spans the preemption."""
    stats, req_stats = IterationStats(), RequestStateStats()
    _observe(
        stats,
        req_stats,
        103.0,
        True,
        (EngineCoreEventType.QUEUED, 100.0),
        (EngineCoreEventType.SCHEDULED, 101.0),
        (EngineCoreEventType.PREEMPTED, 102.0),
        (EngineCoreEventType.SCHEDULED, 102.5),
    )
    stats.update_from_finished_request(FinishReason.STOP, "r", 10, None, req_stats)

    finished = stats.finished_requests[0]
    assert finished.queued_time == pytest.approx(1.0)
    assert finished.prefill_time == pytest.approx(2.0)
