# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared UMBP connector transfer statistics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from statistics import fmean
from typing import Any

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)

# Per-operation payload keys holding duration samples rather than a counter.
_DURATION_KEYS = ("queue_seconds", "execution_seconds")

# Bucket bounds shared by both UMBP transfer timing histograms, and copied
# into the Rust exporter. A restore from the embedded DRAM pool completes in
# well under a millisecond, so the series starts two decades below the
# millisecond floor the network-backed connectors use. The 30s bucket matches
# the default `timeout_ms`; both queueing and execution durations may exceed
# it and fall into +Inf, since the timeout makes a wait raise rather than
# stopping the transfer.
_TRANSFER_TIME_BUCKETS = [
    1e-4,
    2.5e-4,
    5e-4,
    1e-3,
    2.5e-3,
    5e-3,
    1e-2,
    2.5e-2,
    5e-2,
    1e-1,
    2.5e-1,
    5e-1,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
]


def _nearest_rank_percentile(values: Sequence[float], percentile: float) -> float:
    ordered = sorted(values)
    rank = max(0, min(len(ordered) - 1, int(percentile * len(ordered) - 1e-12)))
    return ordered[rank]


@dataclass
class UMBPStoreConnectorStats(KVConnectorStats):
    """Serializable interval counters shared by every UMBP runtime."""

    data: dict[str, Any] = field(default_factory=dict)

    def record(
        self,
        operation: str,
        *,
        submitted: int = 0,
        completed: int = 0,
        failed: int = 0,
        num_bytes: int = 0,
        queue_seconds: Sequence[float] = (),
        execution_seconds: Sequence[float] = (),
    ) -> None:
        entry = self.data.setdefault(
            operation,
            {
                "submitted": 0,
                "completed": 0,
                "failed": 0,
                "num_bytes": 0,
            },
        )
        entry["submitted"] += submitted
        entry["completed"] += completed
        entry["failed"] += failed
        entry["num_bytes"] += num_bytes
        # Samples stay out of the entry until one is recorded, so an operation
        # that reports counters alone exports no timing series, as in Rust.
        if queue_seconds:
            entry.setdefault("queue_seconds", []).extend(queue_seconds)
        if execution_seconds:
            entry.setdefault("execution_seconds", []).extend(execution_seconds)

    def reset(self) -> None:
        self.data.clear()

    def aggregate(self, other: KVConnectorStats) -> UMBPStoreConnectorStats:
        if not isinstance(other, UMBPStoreConnectorStats):
            raise TypeError("cannot aggregate incompatible UMBP stats")
        result = UMBPStoreConnectorStats()
        for operation, values in [*self.data.items(), *other.data.items()]:
            result.record(
                operation,
                submitted=values.get("submitted", 0),
                completed=values.get("completed", 0),
                failed=values.get("failed", 0),
                num_bytes=values.get("num_bytes", 0),
                queue_seconds=values.get("queue_seconds", ()),
                execution_seconds=values.get("execution_seconds", ()),
            )
        return result

    def reduce(self) -> dict[str, int | float]:
        result: dict[str, int | float] = {}
        for operation, values in self.data.items():
            for key, value in values.items():
                if key not in _DURATION_KEYS:
                    result[f"{operation}_{key}"] = value
                elif value:
                    name = f"{operation}_{key.removesuffix('_seconds')}"
                    result[f"{name}_count"] = len(value)
                    result[f"{name}_avg_ms"] = round(fmean(value) * 1e3, 3)
                    result[f"{name}_p90_ms"] = round(
                        _nearest_rank_percentile(value, 0.9) * 1e3, 3
                    )
        return result

    def is_empty(self) -> bool:
        return not self.data


class UMBPStorePromMetrics(KVConnectorPromMetrics):
    """Prometheus counters for shared UMBP transfer outcomes."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> None:
        super().__init__(
            vllm_config,
            metric_types,
            labelnames,
            per_engine_labelvalues,
        )
        labels = labelnames + ["operation"]
        self._submitted = self._counter_cls(
            name="vllm:umbp_transfer_submitted_total",
            documentation="Number of UMBP objects submitted.",
            labelnames=labels,
        )
        self._completed = self._counter_cls(
            name="vllm:umbp_transfer_completed_total",
            documentation="Number of UMBP objects completed.",
            labelnames=labels,
        )
        self._failed = self._counter_cls(
            name="vllm:umbp_transfer_failed_total",
            documentation="Number of UMBP objects failed.",
            labelnames=labels,
        )
        self._bytes = self._counter_cls(
            name="vllm:umbp_transfer_bytes_total",
            documentation="Bytes in successfully completed UMBP transfer ranges.",
            labelnames=labels,
        )
        self._queue_time = self._histogram_cls(
            name="vllm:umbp_transfer_queue_time_seconds",
            documentation=(
                "Time a UMBP transfer job waited for a transfer thread, from "
                "job creation until a transfer thread starts it. For "
                "operation=store this also covers preparing the GPU ready "
                "events before the job is queued. Observed only for jobs that "
                "completed every object they carried; failed, refused and "
                "cancelled jobs record no duration, so this is a strict "
                "subset of the population of vllm:umbp_transfer_bytes_total, "
                "which also counts the bytes a partly failed job delivered."
            ),
            buckets=_TRANSFER_TIME_BUCKETS,
            labelnames=labels,
        )
        self._execution_time = self._histogram_cls(
            name="vllm:umbp_transfer_execution_time_seconds",
            documentation=(
                "Runtime work of a UMBP transfer job, from the start of the "
                "transfer until its terminal status: the same span the job's "
                "deadline covers, which for operation=store includes waiting "
                "on the GPU events that make the KV readable. Observed only "
                "for jobs that completed every object they carried, a strict "
                "subset of the population of vllm:umbp_transfer_bytes_total, "
                "so dividing those bytes by this sum overstates bandwidth; "
                "pairing bytes with a duration over one population is left "
                "to a later bandwidth metric. Excludes the scheduler-side "
                "lookup before submission and the delay from completion to "
                "the worker observing it."
            ),
            buckets=_TRANSFER_TIME_BUCKETS,
            labelnames=labels,
        )

    def observe(
        self,
        transfer_stats_data: dict[str, Any] | None,
        engine_idx: int = 0,
    ) -> None:
        if not transfer_stats_data:
            return
        for operation, values in transfer_stats_data.items():
            labels = self.per_engine_labelvalues[engine_idx] + [operation]
            self._submitted.labels(*labels).inc(values.get("submitted", 0))
            self._completed.labels(*labels).inc(values.get("completed", 0))
            self._failed.labels(*labels).inc(values.get("failed", 0))
            self._bytes.labels(*labels).inc(values.get("num_bytes", 0))
            for histogram, key in (
                (self._queue_time, "queue_seconds"),
                (self._execution_time, "execution_seconds"),
            ):
                if samples := values.get(key):
                    series = histogram.labels(*labels)
                    for sample in samples:
                        series.observe(sample)
