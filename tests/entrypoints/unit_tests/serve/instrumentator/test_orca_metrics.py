# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import prometheus_client
import pytest

from vllm.entrypoints.serve.utils import orca_metrics


@pytest.mark.parametrize(
    ("metrics_format", "expected"),
    [
        (
            "TEXT",
            (
                "TEXT named_metrics.kv_cache_usage_perc=0.5, "
                "named_metrics.num_requests_waiting=40.0"
            ),
        ),
        (
            "JSON",
            (
                'JSON {"named_metrics": {"kv_cache_usage_perc": 0.5, '
                '"num_requests_waiting": 40.0}}'
            ),
        ),
    ],
    ids=["text", "json"],
)
def test_orca_header_aggregates_dp_engines(monkeypatch, metrics_format, expected):
    """With DP, the API server holds one sample per engine. The header must
    report the whole endpoint's load, not the last engine's."""
    registry = prometheus_client.CollectorRegistry()
    monkeypatch.setattr("vllm.v1.metrics.reader.REGISTRY", registry)
    for name, values in [
        ("vllm:kv_cache_usage_perc", (0.95, 0.05)),
        ("vllm:num_requests_waiting", (40.0, 0.0)),
    ]:
        gauge = prometheus_client.Gauge(
            name, name, labelnames=["model_name", "engine"], registry=registry
        )
        for engine, value in enumerate(values):
            gauge.labels(model_name="m", engine=str(engine)).set(value)

    assert orca_metrics.metrics_header(metrics_format) == {
        "endpoint-load-metrics": expected
    }
