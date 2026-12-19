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
        failed_jobs_by_reason: dict[str, int] | None = None,
        deadline_exceeded_jobs: int = 0,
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
        if failed_jobs_by_reason:
            reasons = entry.setdefault("failed_jobs_by_reason", {})
            for reason, count in failed_jobs_by_reason.items():
                reasons[reason] = reasons.get(reason, 0) + count
        if deadline_exceeded_jobs:
            entry["deadline_exceeded_jobs"] = (
                entry.get("deadline_exceeded_jobs", 0) + deadline_exceeded_jobs
            )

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
                failed_jobs_by_reason=values.get("failed_jobs_by_reason"),
                deadline_exceeded_jobs=values.get("deadline_exceeded_jobs", 0),
            )
        return result

    def reduce(self) -> dict[str, int | float]:
        result: dict[str, int | float] = {}
        for operation, values in self.data.items():
            for key, value in values.items():
                if key == "failed_jobs_by_reason":
                    for reason, count in value.items():
                        result[f"{operation}_failed_jobs_{reason}"] = count
                else:
                    result[f"{operation}_{key}"] = value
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
        self._restore_failed_jobs = self._counter_cls(
            name="vllm:umbp_restore_failed_jobs_total",
            documentation="Number of failed UMBP worker restore jobs by cause.",
            labelnames=labelnames + ["reason"],
        )
        self._restore_deadlines = self._counter_cls(
            name="vllm:umbp_restore_deadline_exceeded_jobs_total",
            documentation="Number of UMBP restore jobs observed past a deadline.",
            labelnames=labelnames,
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
            if operation == "load":
                engine_labels = self.per_engine_labelvalues[engine_idx]
                for reason, count in values.get("failed_jobs_by_reason", {}).items():
                    if count:
                        self._restore_failed_jobs.labels(*engine_labels, reason).inc(
                            count
                        )
                if count := values.get("deadline_exceeded_jobs", 0):
                    self._restore_deadlines.labels(*engine_labels).inc(count)
