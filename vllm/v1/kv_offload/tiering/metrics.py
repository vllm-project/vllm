# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import functools
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol

import numpy as np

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
    observed_lookups: dict[TierLabel, dict[OffloadKey, float | None]] | None = field(
        default_factory=dict
    )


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
        host_block_bytes: int = 0,
    ) -> None:
        self._tier_types = tier_types
        self._num_primary_chunks = num_primary_chunks
        self._primary_chunk_size = primary_chunk_size
        # Bytes of a host pool block; host rows follow the primary's.
        self._host_block_bytes = host_block_bytes
        self._request_states: dict[str, _RequestMetricsState] = {}
        self._tier_states = [_TierState() for _ in tier_types]
        self._stats = OffloadingConnectorStats()

    @functools.cache  # noqa: B019
    def tier_label(self, tier_idx: int) -> TierLabel:
        return (f"{tier_idx + 1}:{self._tier_types[tier_idx]}",)

    @property
    def primary_tier_label(self) -> TierLabel:
        return PRIMARY_TIER_LABEL

    def on_new_request(self, req_context: ReqContext) -> None:
        self._request_states[req_context.req_id] = _RequestMetricsState()

    def on_request_allocated(self, req_context: ReqContext) -> None:
        state = self._request_states.get(req_context.req_id)
        if state is None:
            return
        state.observed_lookups = None

    def on_request_finished(self, req_context: ReqContext) -> None:
        self._request_states.pop(req_context.req_id, None)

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
        # Every scheduler-blocking lookup call counts, whatever its result.
        if record_sync:
            self._stats.increase_counter(
                TieringOffloadingMetrics.LOOKUP_SYNC_TIME,
                lookup_duration,
                labelvalues=tier_label,
            )
            self._stats.increase_counter(
                TieringOffloadingMetrics.LOOKUP_KEYS_QUERIED,
                labelvalues=tier_label,
            )

        state = self._request_states.get(req_context.req_id)
        if state is None:
            state = _RequestMetricsState()
            self._request_states[req_context.req_id] = state

        if state.observed_lookups is not None and result in (
            LookupResult.HIT,
            LookupResult.MISS,
        ):
            observed = state.observed_lookups.setdefault(tier_label, {})
            start_time = observed.get(key)
            if key not in observed or start_time is not None:
                observed[key] = None
                self._observe_resolved_lookup(
                    tier_label,
                    result,
                    lookup_duration,
                    start_time,
                )
        elif result is LookupResult.RETRY and state.observed_lookups is not None:
            observed = state.observed_lookups.setdefault(tier_label, {})
            observed.setdefault(key, time.monotonic() - lookup_duration)

    def _num_primary_rows(self, chunk_ids: np.ndarray) -> int:
        if not self._host_block_bytes:
            return len(chunk_ids)
        return int(np.count_nonzero(chunk_ids < self._num_primary_chunks))

    def _transfer_size(
        self,
        transfer_job: TieringTransferJob,
        completed_keys: set[OffloadKey] | None,
    ) -> int:
        if not self._host_block_bytes:
            num_keys = len(
                transfer_job.keys if completed_keys is None else completed_keys
            )
            return num_keys * self._primary_chunk_size
        return sum(
            self._primary_chunk_size
            if row < self._num_primary_chunks
            else self._host_block_bytes
            for key, row in zip(transfer_job.keys, transfer_job.chunk_ids.tolist())
            if completed_keys is None or key in completed_keys
        )

    def on_job_registered(self, job_metadata: _JobMetadataLike) -> None:
        transfer_job = job_metadata.transfer_job
        state = self._tier_states[job_metadata.tier_idx]
        if transfer_job.is_promotion:
            state.active_promotion_count += 1
        else:
            state.active_cascade_count += 1
            state.primary_read_chunk_count += self._num_primary_rows(
                transfer_job.chunk_ids
            )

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

        chunk_count = self._num_primary_rows(transfer_job.chunk_ids)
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
    ) -> None:
        for i, tier in enumerate(tiers):
            detector = tier.bp_detector
            if detector is None:
                continue
            label = self.tier_label(i)
            ema = detector.stats.get("store_latency_ema")
            if ema is not None:
                self._stats.set_gauge(
                    TieringOffloadingMetrics.BACKPRESSURE_STORE_LATENCY_EMA,
                    ema,
                    labelvalues=label,
                )
            stores_dropped, blocks_dropped = detector.policy.pop_stores_dropped()
            if stores_dropped > 0:
                self._stats.increase_counter(
                    TieringOffloadingMetrics.BACKPRESSURE_STORES_DROPPED,
                    stores_dropped,
                    labelvalues=label,
                )
            if blocks_dropped > 0:
                self._stats.increase_counter(
                    TieringOffloadingMetrics.BACKPRESSURE_BLOCKS_DROPPED,
                    blocks_dropped,
                    labelvalues=label,
                )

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

    def record_tier_ready(self, tiers: list[SecondaryTierManager]) -> None:
        for i, tier in enumerate(tiers):
            self._stats.set_gauge(
                TieringOffloadingMetrics.TIER_READY,
                int(tier.is_ready()),
                labelvalues=self.tier_label(i),
            )

    def take_stats(self) -> OffloadingConnectorStats | None:
        active_transfer_stats = OffloadingConnectorStats()
        self._observe_active_transfer_stats(active_transfer_stats)

        stats = None
        if not active_transfer_stats.is_empty():
            stats = active_transfer_stats
        if not self._stats.is_empty():
            if stats is None:
                stats = self._stats
            else:
                stats.aggregate(self._stats)
            self._stats = OffloadingConnectorStats()
        return stats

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
        completed_keys: set[OffloadKey] | None = None
        if not completed_job.success:
            failure_metric = (
                TieringOffloadingMetrics.PROMOTION_JOB_FAILURES
                if transfer_job.is_promotion
                else TieringOffloadingMetrics.CASCADE_JOB_FAILURES
            )
            self._stats.increase_counter(failure_metric, labelvalues=labelvalues)
            if transfer_job.is_promotion and completed_job.successful_keys:
                completed_keys = set(completed_job.successful_keys)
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
        if completed_job.success and completed_job.transfer_bytes is not None:
            transfer_size = completed_job.transfer_bytes
        else:
            transfer_size = self._transfer_size(transfer_job, completed_keys)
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

    def _observe_resolved_lookup(
        self,
        tier_label: TierLabel,
        result: LookupResult,
        lookup_duration: float,
        async_start_time: float | None,
    ) -> None:
        self._stats.increase_counter(
            TieringOffloadingMetrics.CHUNK_QUERIES,
            labelvalues=tier_label,
        )
        if result is LookupResult.HIT:
            self._stats.increase_counter(
                TieringOffloadingMetrics.CHUNK_HITS,
                labelvalues=tier_label,
            )
        self._stats.observe_histogram(
            TieringOffloadingMetrics.LOOKUP_SYNC_DELAY,
            lookup_duration,
            tier_label,
        )
        if async_start_time is not None:
            self._stats.observe_histogram(
                TieringOffloadingMetrics.LOOKUP_ASYNC_DELAY,
                time.monotonic() - async_start_time,
                tier_label,
            )
