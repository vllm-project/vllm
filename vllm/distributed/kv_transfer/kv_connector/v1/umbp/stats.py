# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared UMBP connector transfer statistics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
    KVConnectorPromMetrics,
    KVConnectorStats,
    PromMetric,
    PromMetricT,
)

# Live job counts, as opposed to the interval counters beside them. aggregate()
# sums them, which is the merge across an engine's ranks; reduce() drops them,
# so a logging interval never reports a gauge summed over its steps. Prometheus
# sets them from each per-step payload instead.
_GAUGE_FIELDS = ("in_flight", "queued", "backlog")
_FIELDS = ("submitted", "completed", "failed", "num_bytes", *_GAUGE_FIELDS)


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
        in_flight: int = 0,
        queued: int = 0,
        backlog: int = 0,
    ) -> None:
        entry = self.data.setdefault(operation, dict.fromkeys(_FIELDS, 0))
        entry["submitted"] += submitted
        entry["completed"] += completed
        entry["failed"] += failed
        entry["num_bytes"] += num_bytes
        entry["in_flight"] += in_flight
        entry["queued"] += queued
        entry["backlog"] += backlog

    def reset(self) -> None:
        self.data.clear()

    def aggregate(self, other: KVConnectorStats) -> UMBPStoreConnectorStats:
        if not isinstance(other, UMBPStoreConnectorStats):
            raise TypeError("cannot aggregate incompatible UMBP stats")
        result = UMBPStoreConnectorStats()
        for operation, values in [*self.data.items(), *other.data.items()]:
            result.record(
                operation, **{field: values.get(field, 0) for field in _FIELDS}
            )
        return result

    def reduce(self) -> dict[str, int | float]:
        return {
            f"{operation}_{key}": value
            for operation, values in self.data.items()
            for key, value in values.items()
            if key not in _GAUGE_FIELDS
        }

    def is_empty(self) -> bool:
        return not self.data


class UMBPStorePromMetrics(KVConnectorPromMetrics):
    """Prometheus metrics for shared UMBP transfer outcomes and live jobs."""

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
        self._jobs_in_flight = self._gauge_cls(
            name="vllm:umbp_transfer_jobs_in_flight",
            documentation=(
                "UMBP transfer jobs submitted to the runtime whose completion "
                "the worker has not yet reaped, summed over the engine's ranks."
            ),
            labelnames=labels,
            multiprocess_mode="mostrecent",
        )
        self._jobs_queued = self._gauge_cls(
            name="vllm:umbp_transfer_jobs_queued",
            documentation=(
                "UMBP transfer jobs submitted to the runtime that no transfer "
                "thread has picked up yet, summed over the engine's ranks. A "
                "sustained value means the runtime's transfer threads are the "
                "bottleneck."
            ),
            labelnames=labels,
            multiprocess_mode="mostrecent",
        )
        self._store_backlog = self._gauge_cls(
            name="vllm:umbp_store_backlog_batches",
            documentation=(
                "Worker-local per-step batches of UMBP stores whose completion "
                "the worker has not yet reported to the scheduler, summed over "
                "the engine's ranks. One scheduler store event becomes one batch "
                "per rank, so this counts worker-local batches and not "
                "deduplicated logical store events."
            ),
            labelnames=labelnames,
            multiprocess_mode="mostrecent",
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
            self._jobs_in_flight.labels(*labels).set(values.get("in_flight", 0))
            self._jobs_queued.labels(*labels).set(values.get("queued", 0))
        # Only stores are batched per step, so only they carry a backlog.
        if (store := transfer_stats_data.get("store")) is not None:
            self._store_backlog.labels(*self.per_engine_labelvalues[engine_idx]).set(
                store.get("backlog", 0)
            )
