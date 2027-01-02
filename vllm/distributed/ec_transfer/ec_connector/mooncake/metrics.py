# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Stats container and Prometheus metrics for ECMooncakeConnector."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

from vllm.config import VllmConfig
from vllm.distributed.ec_transfer.ec_connector.metrics import (
    ECConnectorPromMetrics,
    ECConnectorStats,
    PromMetric,
    PromMetricT,
)


class _MetricType:
    """Type tags embedded in the serialized stats payload."""

    COUNTER = "counter"
    HISTOGRAM = "histogram"


class _StatsKey:
    """Top-level keys in the serialized stats dict."""

    TYPES = "types"
    DATA = "data"


class ECMooncakeMetricName:
    """Producer push, consumer load, Store lookup, and transfer lifecycle metrics."""

    PUSH_BYTES = "vllm:ec_mooncake_push_bytes"
    PUSH_TIME = "vllm:ec_mooncake_push_time_seconds"
    PUSH_DURATION = "vllm:ec_mooncake_push_duration_seconds"
    PUSH_SIZE = "vllm:ec_mooncake_push_size_bytes"
    PUSH_FAILURES = "vllm:ec_mooncake_push_failures"
    LOAD_BYTES = "vllm:ec_mooncake_load_bytes"
    LOAD_FAILURES = "vllm:ec_mooncake_load_failures"
    EXPIRED_TRANSFERS = "vllm:ec_mooncake_expired_transfers"
    UNAVAILABLE_REQUESTS = "vllm:ec_mooncake_unavailable_requests"
    STORE_LOOKUPS = "vllm:ec_mooncake_store_lookups"
    STORE_HITS = "vllm:ec_mooncake_store_hits"
    STORE_LOOKUP_FAILURES = "vllm:ec_mooncake_store_lookup_failures"


_COUNTER_METRICS: dict[str, str] = {
    ECMooncakeMetricName.PUSH_BYTES: (
        "Total bytes written by completed Mooncake EC producer push batches "
        "across destination shards."
    ),
    ECMooncakeMetricName.PUSH_TIME: (
        "Total Mooncake data-plane write time for completed EC producer push "
        "batches, in seconds."
    ),
    ECMooncakeMetricName.PUSH_FAILURES: (
        "Failed Mooncake EC producer push items (conflicting, reservation, "
        "write, or completion failures)."
    ),
    ECMooncakeMetricName.LOAD_BYTES: (
        "Total bytes loaded into encoder cache by Mooncake EC consumer workers "
        "(including local resident reuses)."
    ),
    ECMooncakeMetricName.LOAD_FAILURES: (
        "Failed Mooncake EC consumer cache loads across receiving ranks."
    ),
    ECMooncakeMetricName.EXPIRED_TRANSFERS: (
        "Mooncake EC transfers timed out by scheduler expiration (both "
        "unconsumed AVAILABLE -> EXPIRED and timed-out LOADING -> UNAVAILABLE "
        "transitions)."
    ),
    ECMooncakeMetricName.UNAVAILABLE_REQUESTS: (
        "Requests marked unavailable due to Mooncake EC transfer failures or timeouts."
    ),
    ECMooncakeMetricName.STORE_LOOKUPS: (
        "Candidate keys submitted to scheduler Mooncake EC Store batch_exists, "
        "including failed calls."
    ),
    ECMooncakeMetricName.STORE_HITS: (
        "Keys reported present by scheduler Mooncake EC Store batch_exists "
        "before load admission."
    ),
    ECMooncakeMetricName.STORE_LOOKUP_FAILURES: (
        "Failed scheduler Mooncake EC Store lookup batches, including "
        "recoverable lookup client setup errors."
    ),
}

_HISTOGRAM_METRICS: dict[str, str] = {
    ECMooncakeMetricName.PUSH_DURATION: (
        "Histogram of Mooncake data-plane write duration per completed EC "
        "producer push batch, in seconds."
    ),
    ECMooncakeMetricName.PUSH_SIZE: (
        "Histogram of total bytes written per completed Mooncake EC producer "
        "push batch."
    ),
}

_PUSH_DURATION_BUCKETS = (
    0.0005,
    0.001,
    0.002,
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.0,
    5.0,
)

_PUSH_SIZE_BUCKETS = (
    0.5e6,
    1e6,
    2e6,
    5e6,
    10e6,
    20e6,
    50e6,
    100e6,
    250e6,
)


@dataclass
class ECMooncakeConnectorStats(ECConnectorStats):
    """Thread-safe stats container for ECMooncakeConnector.

    Producer pushes execute on background I/O threads while `clone_and_reset`
    runs on the worker's main thread, so mutations and snapshots are guarded by
    a lock. The lock is stripped during pickling and recreated on unpickle.
    """

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        if _StatsKey.DATA not in self.data:
            self.reset()

    def __getstate__(self) -> dict[str, Any]:
        return {"data": self.data}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.data = state["data"]
        self._lock = threading.Lock()

    def reset(self) -> None:
        with self._lock:
            self.data = {
                _StatsKey.TYPES: {},
                _StatsKey.DATA: {},
            }

    @property
    def _types(self) -> dict[str, str]:
        return self.data[_StatsKey.TYPES]

    @property
    def _values(self) -> dict[str, Any]:
        return self.data[_StatsKey.DATA]

    def is_empty(self) -> bool:
        with self._lock:
            return not self._values

    def increase_counter(
        self, counter_name: str, increase_value: int | float = 1
    ) -> None:
        if increase_value == 0:
            return
        with self._lock:
            self._types.setdefault(counter_name, _MetricType.COUNTER)
            self._values[counter_name] = (
                self._values.get(counter_name, 0) + increase_value
            )

    def observe_histogram(self, histogram_name: str, value: int | float) -> None:
        with self._lock:
            self._types.setdefault(histogram_name, _MetricType.HISTOGRAM)
            self._values.setdefault(histogram_name, []).append(value)

    def record_completed_push_batch(
        self, written_bytes: int, write_duration_s: float
    ) -> None:
        """Atomically record all four metrics for one completed push batch."""
        if written_bytes <= 0:
            return
        with self._lock:
            self._types.setdefault(ECMooncakeMetricName.PUSH_BYTES, _MetricType.COUNTER)
            self._values[ECMooncakeMetricName.PUSH_BYTES] = (
                self._values.get(ECMooncakeMetricName.PUSH_BYTES, 0) + written_bytes
            )
            self._types.setdefault(ECMooncakeMetricName.PUSH_TIME, _MetricType.COUNTER)
            self._values[ECMooncakeMetricName.PUSH_TIME] = (
                self._values.get(ECMooncakeMetricName.PUSH_TIME, 0) + write_duration_s
            )
            self._types.setdefault(
                ECMooncakeMetricName.PUSH_DURATION, _MetricType.HISTOGRAM
            )
            self._values.setdefault(ECMooncakeMetricName.PUSH_DURATION, []).append(
                write_duration_s
            )
            self._types.setdefault(
                ECMooncakeMetricName.PUSH_SIZE, _MetricType.HISTOGRAM
            )
            self._values.setdefault(ECMooncakeMetricName.PUSH_SIZE, []).append(
                written_bytes
            )

    def clone_and_reset(self) -> ECMooncakeConnectorStats | None:
        """Atomically detach accumulated stats and reset this container."""
        with self._lock:
            if not self._values:
                return None
            snapshot = ECMooncakeConnectorStats(data=self.data)
            self.data = {
                _StatsKey.TYPES: {},
                _StatsKey.DATA: {},
            }
            return snapshot

    def aggregate(self, other: ECConnectorStats) -> ECConnectorStats:
        """Merge another stats container after taking a consistent snapshot."""
        assert isinstance(other, ECMooncakeConnectorStats)
        with other._lock:
            if not other._values:
                return self
            other_types = dict(other._types)
            other_values = {
                key: list(value) if isinstance(value, list) else value
                for key, value in other._values.items()
            }
        with self._lock:
            for key, other_value in other_values.items():
                type_str = other_types[key]
                self._types.setdefault(key, type_str)
                if type_str == _MetricType.HISTOGRAM:
                    assert isinstance(other_value, list)
                    self._values.setdefault(key, []).extend(other_value)
                elif type_str == _MetricType.COUNTER:
                    assert isinstance(other_value, int | float)
                    self._values[key] = self._values.get(key, 0) + other_value
                else:
                    raise AssertionError(
                        f"Unknown metric type '{type_str}' for key: {key}"
                    )
        return self

    def reduce(self) -> dict[str, int | float]:
        return_dict: dict[str, int | float] = {}
        with self._lock:
            for key, value in self._values.items():
                type_str = self._types[key]
                if type_str == _MetricType.HISTOGRAM:
                    assert isinstance(value, list)
                    return_dict[f"{key}_count"] = len(value)
                    return_dict[f"{key}_sum"] = sum(value)
                elif type_str == _MetricType.COUNTER:
                    assert isinstance(value, int | float)
                    return_dict[key] = value
                else:
                    raise AssertionError(
                        f"Unknown metric type '{type_str}' for key: {key}"
                    )
        return return_dict


class ECMooncakeConnectorProm(ECConnectorPromMetrics):
    """Registers Mooncake EC connector Prometheus metrics and records snapshots."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        metric_types: dict[type[PromMetric], type[PromMetricT]],
        labelnames: list[str],
        per_engine_labelvalues: dict[int, list[object]],
    ) -> None:
        super().__init__(vllm_config, metric_types, labelnames, per_engine_labelvalues)

        metric_defs: dict[str, PromMetricT] = {
            name: self._counter_cls(name=name, documentation=doc, labelnames=labelnames)
            for name, doc in _COUNTER_METRICS.items()
        }
        metric_defs.update(
            {
                name: self._histogram_cls(
                    name=name,
                    documentation=doc,
                    buckets=_PUSH_DURATION_BUCKETS
                    if name == ECMooncakeMetricName.PUSH_DURATION
                    else _PUSH_SIZE_BUCKETS,
                    labelnames=labelnames,
                )
                for name, doc in _HISTOGRAM_METRICS.items()
            }
        )

        self._bound: dict[tuple[int, str], PromMetricT] = {
            (engine_idx, name): metric.labels(*labelvalues)
            for engine_idx, labelvalues in per_engine_labelvalues.items()
            for name, metric in metric_defs.items()
        }

    def observe(self, transfer_stats_data: dict[str, Any], engine_idx: int = 0) -> None:
        metric_types = transfer_stats_data.get(_StatsKey.TYPES, {})
        metric_data = transfer_stats_data.get(_StatsKey.DATA, {})
        for key, value in metric_data.items():
            metric = self._bound[(engine_idx, key)]
            if metric_types[key] == _MetricType.HISTOGRAM:
                assert isinstance(value, list)
                for sample in value:
                    metric.observe(sample)
            else:
                assert isinstance(value, int | float)
                metric.inc(value)
