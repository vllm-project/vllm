# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Metrics payload of the offloading managers."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Self


class MetricType:
    """Type tags embedded in the serialized stats payload."""

    COUNTER = "counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"


class StatsKey:
    """Top-level keys in the serialized stats dict.

    The offloading connector adds its own top-level `info` key.
    """

    # Maps metric name -> MetricType value
    TYPES = "types"
    # Maps metric name -> {label values tuple -> observed value (number or list)}
    DATA = "data"


@dataclass
class OffloadingStats:
    """Metrics a manager and its tiers record, with flat metric names as keys.

    The `data` dict is structured using `StatsKey` / `MetricType`::

        {
            StatsKey.TYPES: {name: MetricType.*, ...},
            StatsKey.DATA:  {name: {labelvalues: value, ...}, ...},
        }

    This structure is self-describing: it survives IPC serialization
    without needing the full `OffloadingMetricMetadata` objects on the
    receiving side.

    Counter values are aggregated by summing per-label-tuple, gauge values
    use the latest snapshot per-label-tuple, and histogram values are lists of
    observed samples per-label-tuple. Unlabeled metrics use `()` as their
    labelvalues tuple.
    """

    data: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if StatsKey.DATA not in self.data:
            self.reset()

    def reset(self):
        self.data = {
            StatsKey.TYPES: {},
            StatsKey.DATA: {},
        }

    @property
    def _types(self) -> dict[str, str]:
        return self.data[StatsKey.TYPES]

    @property
    def _values(self) -> dict[str, Any]:
        return self.data[StatsKey.DATA]

    def metric_sections(self) -> tuple[dict[str, str], dict[str, Any]]:
        """Return the type section and the value section, in that order.

        A manager that accesses its own metrics walks these sections. Each one
        is a mutable reference.
        """
        return (self._types, self._values)

    def aggregate(self, other: "OffloadingStats") -> Self:
        if other.is_empty():
            return self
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

    def is_empty(self) -> bool:
        return not self.data.get(StatsKey.DATA)

    def increase_counter(
        self,
        counter_name: str,
        counter_increase_value: int | float = 1,
        labelvalues: tuple[str, ...] = (),
    ) -> None:
        """Increase a counter on the stats payload."""
        data = self.data
        values = data[StatsKey.DATA]
        counter_values = values.get(counter_name)
        if counter_values is None:
            data[StatsKey.TYPES][counter_name] = MetricType.COUNTER
            values[counter_name] = {labelvalues: counter_increase_value}
        else:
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
        data = self.data
        values = data[StatsKey.DATA]
        gauge_values = values.get(gauge_name)
        if gauge_values is None:
            data[StatsKey.TYPES][gauge_name] = MetricType.GAUGE
            values[gauge_name] = {labelvalues: gauge_value}
        else:
            gauge_values[labelvalues] = gauge_value

    def observe_histogram(
        self,
        histogram_name: str,
        histogram_value: int | float,
        labelvalues: tuple[str, ...] = (),
    ) -> None:
        """Record a histogram observation on the stats payload."""
        data = self.data
        values = data[StatsKey.DATA]
        histogram_values = values.get(histogram_name)
        if histogram_values is None:
            data[StatsKey.TYPES][histogram_name] = MetricType.HISTOGRAM
            values[histogram_name] = {labelvalues: [histogram_value]}
        else:
            samples = histogram_values.get(labelvalues)
            if samples is None:
                histogram_values[labelvalues] = [histogram_value]
            else:
                samples.append(histogram_value)

    def observe_histogram_batch(
        self,
        histogram_name: str,
        histogram_values_batch: Sequence[int | float],
        labelvalues: tuple[str, ...] = (),
    ) -> None:
        """Record a batch of histogram observations on the stats payload."""
        data = self.data
        values = data[StatsKey.DATA]
        histogram_values = values.get(histogram_name)
        if histogram_values is None:
            data[StatsKey.TYPES][histogram_name] = MetricType.HISTOGRAM
            values[histogram_name] = {labelvalues: list(histogram_values_batch)}
        else:
            samples = histogram_values.get(labelvalues)
            if samples is None:
                histogram_values[labelvalues] = list(histogram_values_batch)
            else:
                samples.extend(histogram_values_batch)
