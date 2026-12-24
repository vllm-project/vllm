# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the config info gauges exported by `PrometheusStatLogger`."""

import prometheus_client
import pytest

from tests.config_utils import create_test_vllm_config
from vllm.config import ParallelConfig
from vllm.v1.metrics.loggers import PrometheusStatLogger
from vllm.v1.metrics.prometheus import unregister_vllm_metrics

pytestmark = pytest.mark.cpu_test


def _parallel_config_samples() -> list:
    return [
        sample
        for family in prometheus_client.REGISTRY.collect()
        if family.name == "vllm:parallel_config_info"
        for sample in family.samples
    ]


def test_parallel_config_info_metric():
    config = create_test_vllm_config(
        parallel_config=ParallelConfig(tensor_parallel_size=2, pipeline_parallel_size=3)
    )
    try:
        PrometheusStatLogger(config, engine_indexes=[0, 1]).log_engine_initialized()
        samples = _parallel_config_samples()
    finally:
        unregister_vllm_metrics()

    assert len(samples) == 2
    assert [sample.value for sample in samples] == [1.0, 1.0]
    labels = {sample.labels["engine"]: sample.labels for sample in samples}
    assert set(labels) == {"0", "1"}
    for engine, engine_labels in labels.items():
        assert engine_labels == {
            "engine": engine,
            "tensor_parallel_size": "2",
            "pipeline_parallel_size": "3",
            "data_parallel_size": "1",
            "enable_expert_parallel": "False",
            "prefill_context_parallel_size": "1",
            "decode_context_parallel_size": "1",
            "world_size": "6",
            "nnodes": "1",
        }
