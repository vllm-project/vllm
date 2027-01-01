# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import vllm.envs as envs
from vllm.compilation.cuda_graph import CUDAGraphStat
from vllm.logger import init_logger
from vllm.v1.metrics.cache_hit_source import CacheHitSource
from vllm.v1.metrics.iteration_workload import QueuedWorkload, ScheduledWorkload
from vllm.v1.metrics.perf import PerfStats
from vllm.v1.metrics.spec_decode import SpecDecodingStats

logger = init_logger(__name__)

if TYPE_CHECKING:
    from vllm.v1.engine import EngineCoreEvent, EngineCoreOutput, FinishReason


@dataclass(slots=True)
class BaseCacheStats:
    """Stores cache hit statistics."""

    reset: bool = False
    """Whether the cache was reset."""

    requests: int = 0
    """The number of requests in this update."""

    queries: int = 0
    """The number of queries in these requests."""

    hits: int = 0
    """The number of hits in these requests."""


class CachingMetrics:
    """Metrics for caching with a hit rate of the most recent N requests.

    Args:
        max_recent_requests: The number of the most recent requests to aggregate.

    """

    def __init__(self, max_recent_requests: int = 1000) -> None:
        super().__init__()

        self.max_recent_requests = max_recent_requests
        # The current aggregated values.
        self.aggregated_requests = 0
        self.aggregated_query_total = 0
        self.aggregated_query_hit = 0

        # A deque of (requests, queries, hits) for the most recent requests.
        self.query_queue = deque[tuple[int, int, int]]()

    def observe(self, stats: BaseCacheStats):
        """Observe the prefix caching for a set of requests.

        This function is called with information gathered when new requests
        are being scheduled and are looking for computed blocks.

        When there are more than `max_recent_requests` requests, the oldest set
        of requests are removed from the metrics.

        Args:
            stats: The prefix cache stats.

        """
        # reset_prefix_cache was invoked before the current update.
        # Reset the metrics before aggregating the current stats.
        if stats.reset:
            self.reset()

        # DO NOT appending empty stats to avoid helpful info get kicked out
        # due to sliding window.
        if stats.requests == 0:
            return

        # Update the metrics.
        self.query_queue.append((stats.requests, stats.queries, stats.hits))
        self.aggregated_requests += stats.requests
        self.aggregated_query_total += stats.queries
        self.aggregated_query_hit += stats.hits

        # Remove the oldest stats until number of requests does not exceed
        # the limit.
        # NOTE: We preserve the latest added stats regardless.
        while (
            len(self.query_queue) > 1
            and self.aggregated_requests > self.max_recent_requests
        ):
            old_requests, old_queries, old_hits = self.query_queue.popleft()
            self.aggregated_requests -= old_requests
            self.aggregated_query_total -= old_queries
            self.aggregated_query_hit -= old_hits

    def reset(self):
        """Reset the metrics."""
        self.aggregated_requests = 0
        self.aggregated_query_total = 0
        self.aggregated_query_hit = 0
        self.query_queue.clear()

    @property
    def empty(self) -> bool:
        """Return true if no requests have been observed."""
        return self.aggregated_requests == 0

    @property
    def hit_rate(self) -> float:
        """Calculate the hit rate for the past N requests."""
        if self.aggregated_query_total == 0:
            return 0.0
        return self.aggregated_query_hit / self.aggregated_query_total


@dataclass(slots=True)
class PrefixCacheStats(BaseCacheStats):
    """Stores prefix cache hit statistics.
    - `reset`: Whether `reset_prefix_cache` was invoked.
    - `queries`: Refers to the number of tokens that were queried.
    """

    preempted_requests: int = 0
    """The number of previously preempted requests in this update."""

    preempted_queries: int = 0
    """The `queries` number for preempted requests."""

    preempted_hits: int = 0
    """The `hits` number for preempted requests."""
    hits_by_source: dict[CacheHitSource, int] = field(default_factory=dict)
    """`hits` split by the cache tier that supplied them (connector stats only)."""

    def record(
        self,
        num_tokens: int,
        num_hits: int,
        preempted: bool,
        hits_by_source: dict[CacheHitSource, int] | None = None,
    ) -> None:
        """Aggregate request information into the stats."""
        if preempted:
            # Previously preempted request
            self.preempted_requests += 1
            self.preempted_queries += num_tokens
            self.preempted_hits += num_hits
            return
        # New request
        self.requests += 1
        self.queries += num_tokens
        self.hits += num_hits
        if hits_by_source is None:
            return
        if sum(hits_by_source.values()) != num_hits:
            logger.warning_once(
                "Connector attributed %s for %d cached tokens; reporting them as %s.",
                str(hits_by_source),
                num_hits,
                CacheHitSource.EXTERNAL_UNSPECIFIED.value,
            )
            hits_by_source = {CacheHitSource.EXTERNAL_UNSPECIFIED: num_hits}
        for source, num_source_hits in hits_by_source.items():
            if num_source_hits:
                self.hits_by_source[source] = (
                    self.hits_by_source.get(source, 0) + num_source_hits
                )


@dataclass(slots=True)
class MultiModalCacheStats(BaseCacheStats):
    """Stores multi-modal cache hit statistics.
    - `reset`: Whether `reset_mm_cache` was invoked.
    - `queries`: Refers to the number of multi-modal data items
      that were queried.
    """

    def record(self, num_queries: int, num_hits: int) -> None:
        """Aggregate request information into the stats."""
        self.requests += 1
        self.queries += num_queries
        self.hits += num_hits


@dataclass(slots=True)
class KVCacheEvictionEvent:
    """Single KV cache block eviction sample."""

    lifetime_seconds: float
    idle_seconds: float
    reuse_gaps_seconds: tuple[float, ...]


@dataclass(slots=True)
class SchedulerIterationDetails:
    """Scheduler-side details for one engine iteration."""

    iteration_index: int
    num_ctx_requests: int
    num_ctx_tokens: int
    num_generation_requests: int
    num_generation_tokens: int
    # GPU time, measured by the output worker; None where it does not time.
    elapsed_ms: float | None = None
    num_encoder_inputs: int = 0
    num_encoder_output_tokens: int = 0
    is_dummy: bool = False
    # Only with --enable-logging-iteration-details; None for dummy iterations.
    scheduled_workload: ScheduledWorkload | None = None


KV_CHECKSUM_RESULT_VERIFIED = "verified"
KV_CHECKSUM_RESULT_MISMATCH = "mismatch"
KV_CHECKSUM_RESULT_UNVERIFIED = "unverified"
KV_CHECKSUM_RESULTS = (
    KV_CHECKSUM_RESULT_VERIFIED,
    KV_CHECKSUM_RESULT_MISMATCH,
    KV_CHECKSUM_RESULT_UNVERIFIED,
)
"""Outcomes of verifying a KV load against its producer's checksums."""

KV_CHECKSUM_REASONS = (
    # The load carried no producer checksums.
    "missing",
    # The producer's checksums could not be decoded.
    "invalid",
    # Not every worker reported its checksums.
    "incomplete_workers",
    # A worker checksummed other blocks than scheduled.
    "other_blocks",
    # None of the loaded groups can be checksummed.
    "no_checksummed_group",
    # A group is checksummed on one side only.
    "one_side_only",
    # A group holds other layers, dtypes or states on the producer.
    "layout_mismatch",
    # The two sides' block sizes are not multiples of each other.
    "block_size_mismatch",
    # The first loaded block starts inside a producer block.
    "unaligned_start",
    # The producer's checksums do not cover every loaded block.
    "partial_coverage",
    # A group has no block in common with the producer's.
    "no_common_block",
    # A replica of the KV was not checksummed.
    "replica_missing",
)
"""Why a KV load could not be verified, or a producer's checksums not sent."""

KV_CHECKSUM_UNSENT_REASONS = ("incomplete_workers", "other_blocks")
"""The `KV_CHECKSUM_REASONS` a producer's checksums can go unsent for."""


@dataclass(slots=True)
class KVChecksumStats:
    """KV checksum outcomes since the previous stats; only with
    `kv_transfer_config.enable_kv_checksum`."""

    # Loads verified against their producer's checksums, by result
    # (`KV_CHECKSUM_RESULTS`). A load with any mismatching block is a mismatch.
    loads: dict[str, int] = field(default_factory=dict)
    # Mismatching block positions, over all groups of the mismatched loads.
    mismatched_blocks: int = 0
    # Unverified loads, by reason (`KV_CHECKSUM_REASONS`). A load with
    # several reasons counts once for each.
    unverified_reasons: dict[str, int] = field(default_factory=dict)
    # Producer requests whose checksums were sent.
    sent: int = 0
    # Producer requests whose checksums were not sent, by reason.
    unsent_reasons: dict[str, int] = field(default_factory=dict)

    def is_empty(self) -> bool:
        return not (
            self.loads or self.mismatched_blocks or self.sent or self.unsent_reasons
        )


KV_FETCH_WAITING_TO_START = "waiting_to_start"
KV_FETCH_IN_PROGRESS = "in_progress"
KV_FETCH_COMPLETED_WAITING = "completed_waiting"
KV_FETCH_STAGES = (
    KV_FETCH_WAITING_TO_START,
    KV_FETCH_IN_PROGRESS,
    KV_FETCH_COMPLETED_WAITING,
)


@dataclass(slots=True)
class SchedulerStats:
    """Stats associated with the scheduler."""

    num_running_reqs: int = 0

    num_waiting_reqs: int = 0  # waiting requests not deferred
    # waiting requests deferred by transient constraints or a blocked status
    num_skipped_waiting_reqs: int = 0
    # requests preempted since the previous stats, counted at preemption time
    num_preempted_reqs: int = 0

    num_kv_fetch_reqs_by_stage: dict[str, int] = field(default_factory=dict)

    # These are used for internal DP load-balancing.
    step_counter: int = 0
    current_wave: int = 0

    kv_cache_usage: float = 0.0
    # Iterations to report: timed on the GPU by the output worker, or untimed
    # from EngineCore.
    iteration_records: list[SchedulerIterationDetails] = field(default_factory=list)
    # The waiting requests when these stats were made, which is later than the
    # iterations in iteration_records ran. Only with
    # --enable-logging-iteration-details.
    queued_workload: QueuedWorkload | None = None
    # True on the stats EngineCore sends when it stops stepping, False on those
    # it sends when it resumes, None on all others. Only with
    # --enable-logging-iteration-details.
    engine_idle: bool | None = None

    prefix_cache_stats: PrefixCacheStats = field(default_factory=PrefixCacheStats)
    connector_prefix_cache_stats: PrefixCacheStats | None = None

    kv_cache_eviction_events: list[KVCacheEvictionEvent] = field(default_factory=list)

    spec_decoding_stats: SpecDecodingStats | None = None
    kv_connector_stats: dict[str, Any] | None = None
    # Only with kv_transfer_config.enable_kv_checksum.
    kv_checksum_stats: KVChecksumStats | None = None
    ec_connector_stats: dict[str, Any] | None = None

    waiting_lora_adapters: dict[str, int] = field(default_factory=dict)
    running_lora_adapters: dict[str, int] = field(default_factory=dict)

    cudagraph_stats: CUDAGraphStat | None = None

    perf_stats: PerfStats | None = None


@dataclass(slots=True)
class RequestStateStats:
    """Stats that need to be tracked across delta updates."""

    num_generation_tokens: int = 0
    num_preemptions: int = 0

    # This is an engine frontend timestamp (wall-clock)
    arrival_time: float = 0.0

    # These are engine core timestamps (monotonic)
    queued_ts: float = 0.0
    scheduled_ts: float = 0.0
    first_token_ts: float = 0.0
    last_token_ts: float = 0.0

    # first token latency
    first_token_latency: float = 0.0

    # Track if this request is corrupted (NaNs in logits)
    is_corrupted: bool = False

    # Track if this request was sampled with the engine watermark
    is_watermarked: bool = False

    # Track if this request asked for the watermark but could not use it
    is_watermark_skipped: bool = False


@dataclass(slots=True)
class FinishedRequestStats:
    """Stats associated with a finished request."""

    finish_reason: "FinishReason"
    request_id: str | None = None
    e2e_latency: float = 0.0
    num_prompt_tokens: int = 0
    num_preemptions: int = 0
    num_generation_tokens: int = 0
    max_tokens_param: int | None = None
    queued_time: float = 0.0
    prefill_time: float = 0.0
    inference_time: float = 0.0
    decode_time: float = 0.0
    mean_time_per_output_token: float = 0.0
    is_corrupted: bool = False
    num_cached_tokens: int = 0


@dataclass(slots=True)
class PrefillStats:
    """Breakdown of a scheduled prefill computation.

    Fields:
        num_prompt_tokens: Total number of tokens to be prefilled.
        num_computed_tokens: Tokens to be prefilled locally (actual compute work).
        num_cached_tokens: Tokens to be prefilled without actual compute work.
        num_local_cached_tokens: Tokens to be prefilled from local prefix cache.
        num_external_cached_tokens: Tokens to be prefilled from external KV transfer.
        num_cache_creation_tokens: Tokens computed and written to the prefix cache.
    """

    num_prompt_tokens: int = 0
    num_computed_tokens: int = 0
    num_cached_tokens: int = 0
    num_local_cached_tokens: int = 0
    num_external_cached_tokens: int = 0
    num_cache_creation_tokens: int = 0

    def set(
        self,
        num_prompt_tokens: int,
        num_local_cached_tokens: int,
        num_external_cached_tokens: int,
    ):
        num_cached_tokens = num_local_cached_tokens + num_external_cached_tokens
        assert num_cached_tokens <= num_prompt_tokens

        self.num_prompt_tokens = num_prompt_tokens
        self.num_computed_tokens = num_prompt_tokens - num_cached_tokens
        self.num_cached_tokens = num_cached_tokens
        self.num_local_cached_tokens = num_local_cached_tokens
        self.num_external_cached_tokens = num_external_cached_tokens

    def finalize(self, num_cached_tokens: int) -> None:
        assert num_cached_tokens >= 0
        self.num_cache_creation_tokens = max(
            0, min(num_cached_tokens, self.num_prompt_tokens) - self.num_cached_tokens
        )


@dataclass(slots=True)
class RequestSpecDecodeMetrics:
    """Per-output-sequence speculative-decoding statistics accumulator.

    Accumulates, over one sequence's verify steps, a histogram of accepted
    draft-token counts (`j`, draft-only) and the total number of proposed
    draft tokens. When `detailed` is requested it also records the ordered
    per-step accepted/proposed sequences (`summary` omits them). Accumulated per
    frontend request from the verification steps in `EngineCoreOutput` (one per sampled
    sequence, so `n > 1` yields one per child), surfaced in the response
    `metrics.speculative_decoding` for single-sequence requests (see
    `to_dict`).

    Fields:
        num_spec_tokens: Configured `num_speculative_tokens` (the max `k`);
            also the histogram's upper bound.
        histogram: Dense counts indexed by accepted draft tokens `j`
            (length `num_spec_tokens + 1`).
        num_draft_tokens: Total proposed draft tokens, including
            grammar-invalid ones.
        per_step_accepted: Ordered accepted-draft count per verify step
            (`detailed` only; empty otherwise).
        per_step_drafted: Ordered proposed-draft count per verify step
            (`detailed` only; empty otherwise).
        num_verified_tokens: Total draft tokens the target model ran a forward
            pass on.
        per_step_verified: Ordered verified-draft count per verify step
            (`detailed` only; empty otherwise).
    """

    num_spec_tokens: int
    histogram: list[int] = field(default_factory=list)
    num_draft_tokens: int = 0
    per_step_accepted: list[int] = field(default_factory=list)
    per_step_drafted: list[int] = field(default_factory=list)
    num_verified_tokens: int = 0
    per_step_verified: list[int] = field(default_factory=list)

    @classmethod
    def new(cls, num_spec_tokens: int) -> "RequestSpecDecodeMetrics":
        return cls(
            num_spec_tokens=num_spec_tokens,
            histogram=[0] * (num_spec_tokens + 1),
        )

    def observe(
        self,
        num_draft_tokens: int,
        num_accepted: int,
        num_verified_tokens: int,
        detailed: bool = False,
    ) -> None:
        self.histogram[num_accepted] += 1
        self.num_draft_tokens += num_draft_tokens
        self.num_verified_tokens += num_verified_tokens
        if detailed:
            self.per_step_accepted.append(num_accepted)
            self.per_step_drafted.append(num_draft_tokens)
            self.per_step_verified.append(num_verified_tokens)

    def to_dict(self) -> dict[str, Any]:
        """Payload matching `SpeculativeDecodingMetrics` for the response.

        `acceptance_histogram` is a dense list indexed by accepted draft count
        `j` (length `num_spec_tokens + 1`). `mean_acceptance_length`
        includes the bonus token (`j + 1`); `draft_acceptance_rate` is
        draft-only, full precision. Per-step arrays are included only when
        populated (`detailed` level).
        """
        num_spec_steps = sum(self.histogram)
        num_accepted = sum(j * count for j, count in enumerate(self.histogram))
        mean_al = 1.0 + num_accepted / num_spec_steps if num_spec_steps else 1.0
        rate = num_accepted / self.num_draft_tokens if self.num_draft_tokens else 0.0
        result: dict[str, Any] = {
            "mean_acceptance_length": mean_al,
            "draft_acceptance_rate": rate,
            "acceptance_histogram": list(self.histogram),
            "num_spec_steps": num_spec_steps,
            "num_accepted_draft_tokens": num_accepted,
            "num_draft_tokens": self.num_draft_tokens,
            "num_spec_tokens": self.num_spec_tokens,
            "num_verified_draft_tokens": self.num_verified_tokens,
        }
        if self.per_step_accepted:
            result["per_step_accepted"] = self.per_step_accepted
            result["per_step_drafted"] = self.per_step_drafted
            result["per_step_verified"] = self.per_step_verified
        return result


@dataclass
class PromptTokenStats:
    """Breakdown of prompt tokens by source.

    Fields:
        computed: Tokens prefilled locally (actual compute work).
        local_cache_hit: Tokens from local prefix cache.
        external_kv_transfer: Tokens from external KV transfer.
        cached_tokens: Tokens skipped during prefill (from scheduler).
        total: Total prompt tokens.

    Invariants:
        computed + local_cache_hit + external_kv_transfer = total
        local_cache_hit + external_kv_transfer = cached_tokens
    """

    ALL_SOURCES: tuple[str, ...] = (
        "local_compute",
        "local_cache_hit",
        "external_kv_transfer",
    )

    computed: int = 0
    local_cache_hit: int = 0
    external_kv_transfer: int = 0
    cached_tokens: int = 0
    total: int = 0

    def update_from_output(self, prefill_stats: PrefillStats) -> None:
        """Update stats from a prefill output."""
        self.computed += prefill_stats.num_computed_tokens
        self.cached_tokens += prefill_stats.num_cached_tokens
        self.total += prefill_stats.num_prompt_tokens

        self.local_cache_hit += prefill_stats.num_local_cached_tokens
        self.external_kv_transfer += prefill_stats.num_external_cached_tokens

    def get_by_source(self, source: str) -> int:
        """Get token count by source label."""
        source_map = {
            "local_compute": self.computed,
            "local_cache_hit": self.local_cache_hit,
            "external_kv_transfer": self.external_kv_transfer,
        }
        if source not in source_map:
            raise ValueError(f"Unknown source: {source}")
        return source_map[source]


class IterationStats:
    """Stats associated with a single set of EngineCoreOutputs."""

    def __init__(self):
        self.iteration_timestamp = time.time()
        # Read once per iteration: update_from_output runs per request per
        # step, and each envs attribute access re-reads the environment
        # in processes that never enable the envs cache (the API server).
        self.compute_nans_in_logits = envs.VLLM_COMPUTE_NANS_IN_LOGITS
        self.num_generation_tokens = 0
        self.prompt_token_stats = PromptTokenStats()
        self.finished_requests: list[FinishedRequestStats] = []
        self.max_num_generation_tokens_iter: list[int] = []
        self.n_params_iter: list[int] = []
        self.time_to_first_tokens_iter: list[float] = []
        self.inter_token_latencies_iter: list[float] = []
        self.num_corrupted_reqs: int = 0
        self.num_watermarked_reqs: int = 0
        self.num_watermark_skipped_reqs: int = 0
        self.num_not_watermarked_reqs: int = 0

    def __repr__(self) -> str:
        field_to_value_str = ", ".join(f"{k}={v}" for k, v in vars(self).items())
        return f"{self.__class__.__name__}({field_to_value_str})"

    @property
    def num_prompt_tokens(self) -> int:
        """Total prompt tokens (for backward compatibility)."""
        return self.prompt_token_stats.total

    def _time_since(self, start: float) -> float:
        """Calculate an interval relative to this iteration's timestamp."""
        return self.iteration_timestamp - start

    def update_from_output(
        self,
        output: "EngineCoreOutput",
        engine_core_timestamp: float,
        is_prefilling: bool,
        req_stats: RequestStateStats,
        lora_states: "LoRARequestStates",
        lora_name: str | None,
    ):
        num_new_generation_tokens = len(output.new_token_ids)

        self.num_generation_tokens += num_new_generation_tokens
        if is_prefilling:
            if output.prefill_stats is not None:
                self.prompt_token_stats.update_from_output(output.prefill_stats)

            first_token_latency = self._time_since(req_stats.arrival_time)
            self.time_to_first_tokens_iter.append(first_token_latency)
            req_stats.first_token_latency = first_token_latency

        req_stats.num_generation_tokens += num_new_generation_tokens

        # Track if this request is corrupted (only check once per request)
        # Early exit if already marked as corrupted to avoid redundant checks
        if (
            self.compute_nans_in_logits
            and not req_stats.is_corrupted
            and output.num_nans_in_logits > 0
        ):
            req_stats.is_corrupted = True

        # EngineCore reports what it applied, including enforced opt-outs.
        if output.watermarking is not None:
            req_stats.is_watermarked = output.watermarking

        # Process request-level engine core events
        if output.events is not None:
            self.update_from_events(
                output.request_id,
                output.events,
                is_prefilling,
                req_stats,
                lora_states,
                lora_name,
            )

        # Process the batch-level "new tokens" engine core event
        if is_prefilling:
            req_stats.first_token_ts = engine_core_timestamp
        else:
            itl = engine_core_timestamp - req_stats.last_token_ts
            self.inter_token_latencies_iter.append(itl)

        req_stats.last_token_ts = engine_core_timestamp

    def update_from_events(
        self,
        req_id: str,
        events: list["EngineCoreEvent"],
        is_prefilling: bool,
        req_stats: RequestStateStats,
        lora_states: "LoRARequestStates",
        lora_name: str | None,
    ):
        # Avoid circular dependency
        from vllm.v1.engine import EngineCoreEventType

        for event in events:
            if event.type == EngineCoreEventType.QUEUED:
                req_stats.queued_ts = event.timestamp
                lora_states.request_waiting(req_id, lora_name)
            elif event.type == EngineCoreEventType.SCHEDULED:
                if req_stats.scheduled_ts == 0.0:  # ignore preemptions
                    req_stats.scheduled_ts = event.timestamp
                lora_states.request_running(req_id, lora_name)
            elif event.type == EngineCoreEventType.PREEMPTED:
                req_stats.num_preemptions += 1
                lora_states.request_waiting(req_id, lora_name)

    def update_from_finished_request(
        self,
        finish_reason: "FinishReason",
        request_id: str,
        num_prompt_tokens: int,
        max_tokens_param: int | None,
        req_stats: RequestStateStats,
        num_cached_tokens: int = 0,
    ):
        e2e_latency = self._time_since(req_stats.arrival_time)

        # Queued interval is from first QUEUED event to first SCHEDULED
        queued_time = req_stats.scheduled_ts - req_stats.queued_ts

        # Prefill interval is from first SCHEDULED to first NEW_TOKEN
        # Any preemptions during prefill is included in the interval
        prefill_time = req_stats.first_token_ts - req_stats.scheduled_ts

        # Decode interval is from first NEW_TOKEN to last NEW_TOKEN
        # Any preemptions during decode are included
        decode_time = req_stats.last_token_ts - req_stats.first_token_ts

        # Inference interval is from first SCHEDULED to last NEW_TOKEN
        # Any preemptions during prefill or decode are included
        inference_time = req_stats.last_token_ts - req_stats.scheduled_ts

        # Do not count the token generated by the prefill phase
        mean_time_per_output_token = (
            decode_time / (req_stats.num_generation_tokens - 1)
            if req_stats.num_generation_tokens - 1 > 0
            else 0
        )

        finished_req = FinishedRequestStats(
            finish_reason=finish_reason,
            request_id=request_id,
            e2e_latency=e2e_latency,
            num_prompt_tokens=num_prompt_tokens,
            num_preemptions=req_stats.num_preemptions,
            num_generation_tokens=req_stats.num_generation_tokens,
            max_tokens_param=max_tokens_param,
            queued_time=queued_time,
            prefill_time=prefill_time,
            inference_time=inference_time,
            decode_time=decode_time,
            mean_time_per_output_token=mean_time_per_output_token,
            is_corrupted=req_stats.is_corrupted,
            num_cached_tokens=num_cached_tokens,
        )
        self.finished_requests.append(finished_req)

        # Count corrupted requests when they finish (only once per request)
        if req_stats.is_corrupted:
            self.num_corrupted_reqs += 1

        if req_stats.is_watermarked:
            self.num_watermarked_reqs += 1
        elif req_stats.is_watermark_skipped:
            self.num_watermark_skipped_reqs += 1
        else:
            self.num_not_watermarked_reqs += 1


class LoRAStats:
    """Tracks waiting and running request IDs for a single LoRA."""

    def __init__(self):
        self.waiting: set[str] = set()
        self.running: set[str] = set()

    def update(self, req_id: str, waiting: bool, running: bool):
        assert not (waiting and running)
        if waiting:
            self.waiting.add(req_id)
        else:
            self.waiting.discard(req_id)

        if running:
            self.running.add(req_id)
        else:
            self.running.discard(req_id)

    @property
    def empty(self) -> bool:
        return not (self.waiting or self.running)


class LoRARequestStates:
    """A per-LoRA count of running and waiting requests."""

    def __init__(self, collect_stats: bool = False):
        self.collect_stats = collect_stats
        self.requests: defaultdict[str, LoRAStats] = defaultdict(LoRAStats)

    def _request_update(
        self, req_id: str, lora_name: str | None, waiting: bool, running: bool
    ):
        if not self.collect_stats or lora_name is None:
            return

        lora_stats = self.requests[lora_name]
        lora_stats.update(req_id, waiting, running)
        if lora_stats.empty:
            del self.requests[lora_name]

    def request_waiting(self, req_id: str, lora_name: str | None):
        self._request_update(req_id, lora_name, waiting=True, running=False)

    def request_running(self, req_id: str, lora_name: str | None):
        self._request_update(req_id, lora_name, waiting=False, running=True)

    def request_finished(self, req_id: str, lora_name: str | None):
        self._request_update(req_id, lora_name, waiting=False, running=False)

    def update_scheduler_stats(self, scheduler_stats: SchedulerStats | None):
        if not self.collect_stats or scheduler_stats is None:
            return
        for lora_name, stats in self.requests.items():
            scheduler_stats.waiting_lora_adapters[lora_name] = len(stats.waiting)
            scheduler_stats.running_lora_adapters[lora_name] = len(stats.running)
