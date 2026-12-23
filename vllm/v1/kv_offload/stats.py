# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Metrics payload of the offloading managers."""

from dataclasses import dataclass, field
from typing import Any, Self


class MetricType:
    """Type tags embedded in the serialized stats payload."""

    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"


class StatsKey:
    """Top-level keys in the serialized stats dict."""

    # Maps metric name -> MetricType value
    TYPES = "types"
    # Maps metric name -> {label values tuple -> observed value (number or list)}
    DATA = "data"
    # One mapping of info metric label name -> label value for each series.
    # None until a manager reports it, and one empty mapping for no fact.
    INFO = "info"


@dataclass
class OffloadingStats:
    """Metrics a manager and its tiers record, with flat metric names as keys.

    The `data` dict is structured using `StatsKey` / `MetricType`::

        {
            StatsKey.TYPES: {name: MetricType.*, ...},
            StatsKey.DATA:  {name: {labelvalues: value, ...}, ...},
            StatsKey.INFO:  [{labelname: labelvalue, ...}, ...] | None,
        }

    This structure is self-describing: it survives IPC serialization
    without needing the full `OffloadingMetricMetadata` objects on the
    receiving side.

    Counter values are aggregated by summing per-label-tuple, gauge values
    use the latest snapshot per-label-tuple, and histogram values are lists of
    observed samples per-label-tuple. Unlabeled metrics use `()` as their
    labelvalues tuple.

    `INFO` holds the static config facts of one series each, which the
    scheduler sends once per process. It stays out of `DATA`, because its
    label names are known only when the payload arrives. It holds label names,
    not metric names, so a manager that accesses its own metrics walks
    `metric_sections()`.
    """

    data: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if StatsKey.DATA not in self.data:
            self.reset()

    def reset(self):
        self.data = {
            StatsKey.TYPES: {},
            StatsKey.DATA: {},
            StatsKey.INFO: None,
        }

    @property
    def _types(self) -> dict[str, str]:
        return self.data[StatsKey.TYPES]

    @property
    def _values(self) -> dict[str, Any]:
        return self.data[StatsKey.DATA]

    def metric_sections(self) -> tuple[dict[str, Any], ...]:
        """Return the type section and the value section, in that order.

        A manager that accesses its own metrics walks these sections. Each one
        is a mutable reference.
        """
        return (self._types, self._values)

    def aggregate(self, other: "OffloadingStats") -> Self:
        if other.is_empty():
            return self
        # The scheduler payload merges into the worker payload
        # (v1/core/sched/scheduler.py), so the info must survive the merge in
        # this direction to reach the Prometheus frontend. reduce() drops it, so
        # it never reaches a log line. The scheduler sends it once, so a later
        # payload with no info must not clear it.
        other_info = other.data.get(StatsKey.INFO)
        if other_info is not None:
            self.data[StatsKey.INFO] = [dict(series_info) for series_info in other_info]
        other_types = other._types
        other_values = other._values
        for key, other_label_values in other_values.items():
            type_str = other_types.get(key)
            if type_str is None:
                raise AssertionError(f"Unknown offloading stats key: {key}")
            self._types.setdefault(key, type_str)
            current_label_values = self._values.setdefault(key, {})
            for labelvalues, value in other_label_values.items():
                if type_str == MetricType.HISTOGRAM:
                    assert isinstance(value, list)
                    if labelvalues not in current_label_values:
                        current_label_values[labelvalues] = list(value)
                    else:
                        assert isinstance(current_label_values[labelvalues], list)
                        current_label_values[labelvalues].extend(value)
                elif type_str == MetricType.COUNTER:
                    assert isinstance(value, int | float)
                    current_label_values[labelvalues] = (
                        current_label_values.get(labelvalues, 0) + value
                    )
                elif type_str == MetricType.GAUGE:
                    assert isinstance(value, int | float)
                    current_label_values[labelvalues] = value
                else:
                    raise AssertionError(
                        f"Unknown metric type '{type_str}' for key: {key}"
                    )
        return self

    def reduce(self) -> dict[str, int | float]:
        """Reduce the observations collected during a time interval to one or
        more representative values (eg avg/median/sum of the series).
        This is meant to be called by the logger to produce a summary of the
        stats for the last time interval.
        """
        return_dict: dict[str, int | float] = {}
        for key, label_value_map in self._values.items():
            type_str = self._types.get(key)
            if type_str is None:
                raise AssertionError(f"Unknown offloading stats key: {key}")
            for labelvalues, value in label_value_map.items():
                key_with_labels = f"{key}:{labelvalues}" if labelvalues else key
                if type_str == MetricType.HISTOGRAM:
                    assert isinstance(value, list)
                    return_dict[f"{key_with_labels}_count"] = len(value)
                    return_dict[f"{key_with_labels}_sum"] = sum(value)
                elif type_str in (MetricType.COUNTER, MetricType.GAUGE):
                    assert isinstance(value, int | float)
                    return_dict[key_with_labels] = value
                else:
                    raise AssertionError(
                        f"Unknown metric type '{type_str}' for key: {key}"
                    )
        return return_dict

    def is_empty(self) -> bool:
        # An info-only payload is not empty. It carries no observation, but the
        # caller drops an empty payload, and the info must reach the frontend.
        return not self.data.get(StatsKey.DATA) and self.data.get(StatsKey.INFO) is None

    def increase_counter(
        self,
        counter_name: str,
        counter_increase_value: int | float = 1,
        labelvalues: tuple[str, ...] = (),
    ) -> None:
        """Increase a counter on the stats payload."""
        self._types.setdefault(counter_name, MetricType.COUNTER)
        counter_values = self._values.setdefault(counter_name, {})
        counter_values[labelvalues] = (
            counter_values.get(labelvalues, 0) + counter_increase_value
        )

    def set_gauge(
        self,
        gauge_name: str,
        gauge_value: int | float,
        labelvalues: tuple[str, ...] = (),
    ) -> None:
        """Set a gauge snapshot on the stats payload."""
        self._types.setdefault(gauge_name, MetricType.GAUGE)
        gauge_values = self._values.setdefault(gauge_name, {})
        gauge_values[labelvalues] = gauge_value

    def observe_histogram(
        self,
        histogram_name: str,
        histogram_value: int | float,
        labelvalues: tuple[str, ...] = (),
    ) -> None:
        """Record a histogram observation on the stats payload."""
        self._types.setdefault(histogram_name, MetricType.HISTOGRAM)
        histogram_values = self._values.setdefault(histogram_name, {})
        histogram_values.setdefault(labelvalues, []).append(histogram_value)
