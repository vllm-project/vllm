# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for SimpleCPUOffload stats wire format."""

from vllm.v1.simple_kv_offload.metrics import MetricName, SimpleCPUOffloadStats


def test_histogram_aggregate_and_reduce():
    left = SimpleCPUOffloadStats()
    left.observe_histogram(MetricName.BLOCK_LIFETIME, 1.5)
    left.observe_histogram(MetricName.BLOCK_LIFETIME, 2.5)
    left.increase_counter(MetricName.BLOCK_EVICTIONS, 1, ("false",))

    right = SimpleCPUOffloadStats()
    right.observe_histogram(MetricName.BLOCK_LIFETIME, 4.0)
    right.increase_counter(MetricName.BLOCK_EVICTIONS, 2, ("true",))
    right.set_gauge(MetricName.RESIDENT_PERC, 0.5)

    left.aggregate(right)
    values = left.data["data"]
    assert values[MetricName.BLOCK_LIFETIME][()] == [1.5, 2.5, 4.0]
    assert values[MetricName.BLOCK_EVICTIONS] == {("false",): 1, ("true",): 2}
    assert values[MetricName.RESIDENT_PERC][()] == 0.5

    reduced = left.reduce()
    assert reduced[f"{MetricName.BLOCK_LIFETIME}_count"] == 3
    assert reduced[f"{MetricName.BLOCK_LIFETIME}_sum"] == 8.0
    assert reduced[f"{MetricName.BLOCK_EVICTIONS}:('false',)"] == 1
    assert reduced[f"{MetricName.BLOCK_EVICTIONS}:('true',)"] == 2
    assert reduced[MetricName.RESIDENT_PERC] == 0.5
