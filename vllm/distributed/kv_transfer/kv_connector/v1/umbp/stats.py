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

# Scheduler-side KV event tracking. Prometheus owns these: reduce() drops them
# and their key, so a logging interval never sums a live gauge over its steps.
# Every entry still carries every field, keeping one payload shape for the Rust
# exporter, whose required counter fields keep other connectors' payloads from
# decoding as UMBP.
_EVENT_FIELDS = ("tracked", "pending", "suppressed")
_FIELDS = ("submitted", "completed", "failed", "num_bytes", *_EVENT_FIELDS)

# No worker path records this key, so the scheduler's one payload per step is
# never summed with a per-rank one.
KV_EVENT_OPERATION = "kv_events"


@dataclass
class UMBPStoreConnectorStats(KVConnectorStats):
    """Serializable UMBP interval counters and scheduler KV event sizes."""

    data: dict[str, Any] = field(default_factory=dict)

    def record(
        self,
        operation: str,
        *,
        submitted: int = 0,
        completed: int = 0,
        failed: int = 0,
        num_bytes: int = 0,
        tracked: int = 0,
        pending: int = 0,
        suppressed: int = 0,
    ) -> None:
        entry = self.data.setdefault(operation, dict.fromkeys(_FIELDS, 0))
        entry["submitted"] += submitted
        entry["completed"] += completed
        entry["failed"] += failed
        entry["num_bytes"] += num_bytes
        entry["tracked"] += tracked
        entry["pending"] += pending
        entry["suppressed"] += suppressed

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
            if operation != KV_EVENT_OPERATION
            for key, value in values.items()
            if key not in _EVENT_FIELDS
        }

    def is_empty(self) -> bool:
        return not self.data


class UMBPStorePromMetrics(KVConnectorPromMetrics):
    """Prometheus metrics for UMBP transfer outcomes and KV event tracking."""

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
        self._event_tracked = self._gauge_cls(
            name="vllm:umbp_kv_event_tracked_objects",
            documentation=(
                "UMBP objects whose KV cache event state the scheduler is "
                "tracking, per engine. Counts objects awaiting a BlockStored "
                "publication and published ones still watched for eviction, "
                "so it is event bookkeeping and not a count of stored objects."
            ),
            labelnames=labelnames,
            multiprocess_mode="mostrecent",
        )
        self._event_pending = self._gauge_cls(
            name="vllm:umbp_kv_event_pending_objects",
            documentation=(
                "Tracked UMBP objects awaiting a residency check or its "
                "confirmation before their BlockStored event is published, per "
                "engine. A subset of vllm:umbp_kv_event_tracked_objects. A "
                "sustained value means publication is lagging behind stores."
            ),
            labelnames=labelnames,
            multiprocess_mode="mostrecent",
        )
        self._event_suppressed = self._counter_cls(
            name="vllm:umbp_kv_event_publications_suppressed_total",
            documentation=(
                "BlockStored notifications the scheduler did not publish "
                "because KV event tracking was at its kv_event_max_objects "
                "capacity, per engine. The store itself succeeded; only the "
                "notification was dropped."
            ),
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
        # Event tracking is scheduler state, not per-operation, so it rides on
        # one reserved key rather than carrying an operation label.
        if (events := transfer_stats_data.get(KV_EVENT_OPERATION)) is not None:
            labels = self.per_engine_labelvalues[engine_idx]
            self._event_tracked.labels(*labels).set(events.get("tracked", 0))
            self._event_pending.labels(*labels).set(events.get("pending", 0))
            self._event_suppressed.labels(*labels).inc(events.get("suppressed", 0))
