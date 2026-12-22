# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics import (
    OffloadingConnectorStats,
)
from vllm.v1.kv_offload.base import LookupResult, OffloadKey, ReqContext
from vllm.v1.kv_offload.tiering.base import (
    JobResult,
    SecondaryTierManager,
    TieringOffloadingMetrics,
)

if TYPE_CHECKING:
    from vllm.v1.kv_offload.tiering.manager import TieringTransferJob

TierLabel = tuple[str]
PRIMARY_TIER_LABEL: TierLabel = ("0:primary",)


class _JobMetadataLike(Protocol):
    @property
    def transfer_job(self) -> TieringTransferJob: ...

    @property
    def tier_idx(self) -> int: ...


@dataclass(slots=True)
class _RequestMetricsState:
    observed_lookups: list[dict[OffloadKey, float | None] | None] | None = None


@dataclass(slots=True)
class _LookupCounters:
    label: TierLabel
    sync_time: float = 0.0
    keys_queried: int = 0
    chunk_queries: int = 0
    chunk_hits: int = 0
    sync_delays: list[float] = field(default_factory=list)
    async_delays: list[float] = field(default_factory=list)


@dataclass(slots=True)
class _TierState:
    active_promotion_count: int = 0
    active_cascade_count: int = 0
    primary_write_chunk_count: int = 0
    primary_read_chunk_count: int = 0
    deferred_release_chunk_count: int = 0


class TieringMetricsTracker:
    def __init__(
        self,
        tier_types: list[str],
        num_primary_chunks: int,
        primary_chunk_size: int,
    ) -> None:
        self._num_primary_chunks = num_primary_chunks
        self._primary_chunk_size = primary_chunk_size
        self._tier_labels: tuple[TierLabel, ...] = tuple(
            (f"{i + 1}:{t}",) for i, t in enumerate(tier_types)
        )
        self._num_slots = len(tier_types) + 1
        self._lookup_counters: list[_LookupCounters] = [
            _LookupCounters(label=PRIMARY_TIER_LABEL),
            *(_LookupCounters(label=label) for label in self._tier_labels),
        ]
        self._label_to_slot: dict[TierLabel, int] = {
            counters.label: slot for slot, counters in enumerate(self._lookup_counters)
        }
        self._has_lookup_counters = False
        self._request_states: dict[str, _RequestMetricsState] = {}
        self._tier_states = [_TierState() for _ in tier_types]
        self._stats = OffloadingConnectorStats()

    def tier_label(self, tier_idx: int) -> TierLabel:
        return self._tier_labels[tier_idx]

    @property
    def primary_tier_label(self) -> TierLabel:
        return PRIMARY_TIER_LABEL

    def on_new_request(self, req_context: ReqContext) -> None:
        self._request_states[req_context.req_id] = _RequestMetricsState(
            observed_lookups=[None] * self._num_slots
        )

    def on_request_allocated(self, req_context: ReqContext) -> None:
        state = self._request_states.get(req_context.req_id)
        if state is None:
            return
        state.observed_lookups = None

    def on_request_finished(self, req_context: ReqContext) -> None:
        self._request_states.pop(req_context.req_id, None)

    def on_lookup_tier(
        self,
        req_id: str,
        key: OffloadKey,
        slot: int,
        result: LookupResult,
        lookup_duration: float,
        now: float | None = None,
        *,
        record_sync: bool = True,
    ) -> None:
        counters = self._lookup_counters[slot]
        # Every scheduler-blocking lookup call counts, whatever its result.
        if record_sync:
            counters.sync_time += lookup_duration
            counters.keys_queried += 1
            self._has_lookup_counters = True

        state = self._request_states.get(req_id)
        if state is None:
            state = _RequestMetricsState(observed_lookups=[None] * self._num_slots)
            self._request_states[req_id] = state

        observed_by_slot = state.observed_lookups
        if observed_by_slot is None:
            return

        if result is LookupResult.HIT or result is LookupResult.MISS:
            observed = observed_by_slot[slot]
            if observed is None:
                observed = {}
                observed_by_slot[slot] = observed
                observed[key] = None
                counters.chunk_queries += 1
                if result is LookupResult.HIT:
                    counters.chunk_hits += 1
                counters.sync_delays.append(lookup_duration)
                self._has_lookup_counters = True
            else:
                start_time = observed.get(key)
                if start_time is not None or key not in observed:
                    observed[key] = None
                    counters.chunk_queries += 1
                    if result is LookupResult.HIT:
                        counters.chunk_hits += 1
                    counters.sync_delays.append(lookup_duration)
                    if start_time is not None:
                        ts = time.monotonic() if now is None else now
                        counters.async_delays.append(ts - start_time)
                    self._has_lookup_counters = True
        elif result is LookupResult.RETRY:
            observed = observed_by_slot[slot]
            if observed is None:
                observed = {}
                observed_by_slot[slot] = observed
            if key not in observed:
                ts = time.monotonic() if now is None else now
                observed[key] = ts - lookup_duration

    def on_lookup(
        self,
        req_context: ReqContext,
        key: OffloadKey,
        tier_label: TierLabel,
        result: LookupResult,
        lookup_duration: float,
        *,
        record_sync: bool = True,
    ) -> None:
        self.on_lookup_tier(
            req_context.req_id,
            key,
            self._label_to_slot[tier_label],
            result,
            lookup_duration,
            record_sync=record_sync,
        )

    def on_job_registered(self, job_metadata: _JobMetadataLike) -> None:
        transfer_job = job_metadata.transfer_job
        state = self._tier_states[job_metadata.tier_idx]
        if transfer_job.is_promotion:
            state.active_promotion_count += 1
        else:
            state.active_cascade_count += 1
            state.primary_read_chunk_count += len(transfer_job.chunk_ids)

    def on_job_unregistered(self, job_metadata: _JobMetadataLike) -> None:
        """Undo `on_job_registered` for a job that was never submitted."""
        transfer_job = job_metadata.transfer_job
        state = self._tier_states[job_metadata.tier_idx]
        if transfer_job.is_promotion:
            state.active_promotion_count -= 1
            if transfer_job.is_materialized():
                state.primary_write_chunk_count -= len(transfer_job.chunk_ids)
                assert state.primary_write_chunk_count >= 0
        else:
            state.active_cascade_count -= 1
            state.primary_read_chunk_count -= len(transfer_job.chunk_ids)

    def on_job_finished(
        self, job_metadata: _JobMetadataLike, result: JobResult
    ) -> None:
        """Record stats for a finished job.

        Args:
            job_metadata: The finished job.
            result: The tier-reported result.

        """
        transfer_job = job_metadata.transfer_job
        state = self._tier_states[job_metadata.tier_idx]
        # Update tier job counts
        if transfer_job.is_promotion:
            assert state.active_promotion_count > 0
            state.active_promotion_count -= 1
        else:
            assert state.active_cascade_count > 0
            state.active_cascade_count -= 1

        if not transfer_job.is_materialized():
            # Job not materialized. No further stats to update
            return

        chunk_count = len(transfer_job.chunk_ids)
        if transfer_job.is_promotion:
            state.primary_write_chunk_count -= chunk_count
            assert state.primary_write_chunk_count >= 0
        else:
            state.primary_read_chunk_count -= chunk_count
            assert state.primary_read_chunk_count >= 0

        self._observe_finished_job_stats(job_metadata, result)
        if job_metadata.transfer_job.is_promotion:
            self._observe_promotion_latency(job_metadata, result)

    def on_release_deferred(self, tier_idx: int, chunk_count: int) -> None:
        self._tier_states[tier_idx].deferred_release_chunk_count += chunk_count

    def on_deferred_release_done(
        self, tier_idx: int, chunk_count: int, hold_duration: float
    ) -> None:
        state = self._tier_states[tier_idx]
        state.deferred_release_chunk_count -= chunk_count
        assert state.deferred_release_chunk_count >= 0
        self._stats.observe_histogram(
            TieringOffloadingMetrics.DEFERRED_RELEASE_HOLD,
            hold_duration,
            self.tier_label(tier_idx),
        )

    def on_promotion_allocation_failure(self) -> None:
        self._stats.increase_counter(
            TieringOffloadingMetrics.PROMOTION_ALLOCATION_FAILURES
        )

    def on_promotion_allocated(self, tier_idx: int, chunk_count: int) -> None:
        """Record primary chunks allocated for a promotion's deferred write."""
        self._tier_states[tier_idx].primary_write_chunk_count += chunk_count

    def record_backpressure(
        self,
        tiers: list[SecondaryTierManager],
        stats: OffloadingConnectorStats | None = None,
    ) -> None:
        target = self._stats if stats is None else stats
        for i, tier in enumerate(tiers):
            detector = tier.bp_detector
            if detector is None:
                continue
            label = self.tier_label(i)
            ema = detector.stats.get("store_latency_ema")
            if ema is not None:
                target.set_gauge(
                    TieringOffloadingMetrics.BACKPRESSURE_STORE_LATENCY_EMA,
                    ema,
                    labelvalues=label,
                )
            stores_dropped, blocks_dropped = detector.policy.pop_stores_dropped()
            if stores_dropped > 0:
                target.increase_counter(
                    TieringOffloadingMetrics.BACKPRESSURE_STORES_DROPPED,
                    stores_dropped,
                    labelvalues=label,
                )
            if blocks_dropped > 0:
                target.increase_counter(
                    TieringOffloadingMetrics.BACKPRESSURE_BLOCKS_DROPPED,
                    blocks_dropped,
                    labelvalues=label,
                )

    def _flush_lookup_counters(self, stats: OffloadingConnectorStats) -> None:
        if not self._has_lookup_counters:
            return
        self._has_lookup_counters = False
        for counters in self._lookup_counters:
            if (
                not counters.keys_queried
                and not counters.chunk_queries
                and not counters.sync_delays
                and not counters.async_delays
            ):
                continue
            label = counters.label
            if counters.keys_queried:
                stats.increase_counter(
                    TieringOffloadingMetrics.LOOKUP_SYNC_TIME,
                    counters.sync_time,
                    labelvalues=label,
                )
                stats.increase_counter(
                    TieringOffloadingMetrics.LOOKUP_KEYS_QUERIED,
                    counters.keys_queried,
                    labelvalues=label,
                )
                counters.sync_time = 0.0
                counters.keys_queried = 0
            if counters.chunk_queries:
                stats.increase_counter(
                    TieringOffloadingMetrics.CHUNK_QUERIES,
                    counters.chunk_queries,
                    labelvalues=label,
                )
                counters.chunk_queries = 0
            if counters.chunk_hits:
                stats.increase_counter(
                    TieringOffloadingMetrics.CHUNK_HITS,
                    counters.chunk_hits,
                    labelvalues=label,
                )
                counters.chunk_hits = 0
            if counters.sync_delays:
                stats.observe_histogram_batch(
                    TieringOffloadingMetrics.LOOKUP_SYNC_DELAY,
                    counters.sync_delays,
                    labelvalues=label,
                )
                counters.sync_delays.clear()
            if counters.async_delays:
                stats.observe_histogram_batch(
                    TieringOffloadingMetrics.LOOKUP_ASYNC_DELAY,
                    counters.async_delays,
                    labelvalues=label,
                )
                counters.async_delays.clear()

    def add_tier_label(
        self, tier_idx: int, tier_stats: OffloadingConnectorStats
    ) -> None:
        tier_label = self.tier_label(tier_idx)
        _, values = tier_stats.metric_sections()
        for name, label_values in values.items():
            values[name] = {
                tier_label + labelvalues: value
                for labelvalues, value in label_values.items()
            }

    def record_tier_ready(
        self,
        tiers: list[SecondaryTierManager],
        stats: OffloadingConnectorStats | None = None,
    ) -> None:
        target = self._stats if stats is None else stats
        for i, tier in enumerate(tiers):
            target.set_gauge(
                TieringOffloadingMetrics.TIER_READY,
                int(tier.is_ready()),
                labelvalues=self.tier_label(i),
            )

    def flush_into(self, stats: OffloadingConnectorStats) -> None:
        """Write active gauges and accumulated stats directly into `stats`."""
        self._observe_active_transfer_stats(stats)
        self._flush_lookup_counters(stats)
        if not self._stats.is_empty():
            stats.aggregate(self._stats)
            self._stats = OffloadingConnectorStats()

    def take_stats(self) -> OffloadingConnectorStats | None:
        stats = OffloadingConnectorStats()
        self.flush_into(stats)
        return None if stats.is_empty() else stats

    def assert_idle(self) -> None:
        assert all(
            state.active_promotion_count == 0
            and state.active_cascade_count == 0
            and state.primary_write_chunk_count == 0
            and state.primary_read_chunk_count == 0
            and state.deferred_release_chunk_count == 0
            for state in self._tier_states
        )

    def _observe_finished_job_stats(
        self,
        job_metadata: _JobMetadataLike,
        completed_job: JobResult,
    ) -> None:
        transfer_job = job_metadata.transfer_job
        labelvalues = self.tier_label(job_metadata.tier_idx)
        completed_key_count = len(transfer_job.keys)
        if not completed_job.success:
            failure_metric = (
                TieringOffloadingMetrics.PROMOTION_JOB_FAILURES
                if transfer_job.is_promotion
                else TieringOffloadingMetrics.CASCADE_JOB_FAILURES
            )
            self._stats.increase_counter(failure_metric, labelvalues=labelvalues)
            if transfer_job.is_promotion and completed_job.successful_keys:
                completed_key_count = len(completed_job.successful_keys)
            else:
                return

        bytes_metric = (
            TieringOffloadingMetrics.READ_BYTES
            if transfer_job.is_promotion
            else TieringOffloadingMetrics.WRITE_BYTES
        )
        time_metric = (
            TieringOffloadingMetrics.READ_TIME
            if transfer_job.is_promotion
            else TieringOffloadingMetrics.WRITE_TIME
        )
        transfer_size = completed_key_count * self._primary_chunk_size
        if completed_job.success and completed_job.transfer_bytes is not None:
            transfer_size = completed_job.transfer_bytes
        self._stats.increase_counter(bytes_metric, transfer_size, labelvalues)
        if completed_job.transfer_time is not None:
            self._stats.increase_counter(
                time_metric, completed_job.transfer_time, labelvalues
            )

    def _observe_promotion_latency(
        self, job_metadata: _JobMetadataLike, result: JobResult
    ) -> None:
        """Record promotion time from job creation to reported completion.

        This is broader than the tier-reported `JobResult.transfer_time`, which
        covers only the active data movement, and so includes tier queueing.
        Failed promotions are observed too; PROMOTION_JOB_FAILURES counts them.
        """
        self._stats.observe_histogram(
            TieringOffloadingMetrics.PROMOTION_LATENCY,
            (time.monotonic() if result.finished_at is None else result.finished_at)
            - job_metadata.transfer_job.submit_time,
            (
                *self.tier_label(job_metadata.tier_idx),
                "success" if result.success else "failure",
            ),
        )

    def _observe_active_transfer_stats(self, stats: OffloadingConnectorStats) -> None:
        for tier_idx, state in enumerate(self._tier_states):
            labelvalues = self.tier_label(tier_idx)
            write_usage = (
                state.primary_write_chunk_count / self._num_primary_chunks
                if self._num_primary_chunks > 0
                else 0.0
            )
            read_usage = (
                state.primary_read_chunk_count / self._num_primary_chunks
                if self._num_primary_chunks > 0
                else 0.0
            )
            stats.set_gauge(
                TieringOffloadingMetrics.PRIMARY_WRITE_USAGE_PERC,
                write_usage,
                labelvalues,
            )
            stats.set_gauge(
                TieringOffloadingMetrics.PRIMARY_READ_USAGE_PERC,
                read_usage,
                labelvalues,
            )
            stats.set_gauge(
                TieringOffloadingMetrics.ACTIVE_PROMOTION_JOBS,
                state.active_promotion_count,
                labelvalues,
            )
            stats.set_gauge(
                TieringOffloadingMetrics.ACTIVE_CASCADE_JOBS,
                state.active_cascade_count,
                labelvalues,
            )
            stats.set_gauge(
                TieringOffloadingMetrics.DEFERRED_RELEASE_CHUNKS,
                state.deferred_release_chunk_count,
                labelvalues,
            )
