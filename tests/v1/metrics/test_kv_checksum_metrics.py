# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The KV checksum counters: registered only with enable_kv_checksum, every
label value at startup, and incremented from SchedulerStats."""

import prometheus_client
import pytest

from vllm.config import KVTransferConfig, ModelConfig, VllmConfig
from vllm.v1.metrics.loggers import PrometheusStatLogger
from vllm.v1.metrics.prometheus import unregister_vllm_metrics
from vllm.v1.metrics.stats import (
    KV_CHECKSUM_REASONS,
    KV_CHECKSUM_RESULTS,
    KV_CHECKSUM_UNSENT_REASONS,
    KVChecksumStats,
    SchedulerStats,
)

pytestmark = pytest.mark.cpu_test

TEST_MODEL = "distilbert/distilgpt2"

NAMES = (
    "vllm:kv_checksum_loads",
    "vllm:kv_checksum_unverified_loads",
    "vllm:kv_checksum_mismatched_blocks",
    "vllm:kv_checksum_sent",
    "vllm:kv_checksum_unsent",
)


def _config(enable_kv_checksum: bool | None) -> VllmConfig:
    config = VllmConfig(model_config=ModelConfig(model=TEST_MODEL))
    if enable_kv_checksum is not None:
        # Set after construction: VllmConfig rejects enable_kv_checksum on a
        # platform without Triton, which the counters do not need.
        config.kv_transfer_config = KVTransferConfig(
            kv_connector="NixlConnector",
            kv_role="kv_both",
            enable_kv_checksum=enable_kv_checksum,
        )
    return config


def _value(name: str, **labels: str) -> float | None:
    return prometheus_client.REGISTRY.get_sample_value(
        f"{name}_total", {"engine": "0", "model_name": TEST_MODEL, **labels}
    )


@pytest.mark.parametrize("enable_kv_checksum", [None, False, True])
def test_kv_checksum_counters_registration(enable_kv_checksum: bool | None):
    """The counters exist only with enable_kv_checksum, with every label
    value at zero."""
    try:
        PrometheusStatLogger(_config(enable_kv_checksum))
        names = {m.name for m in prometheus_client.REGISTRY.collect()}
        for name in NAMES:
            assert (name in names) == bool(enable_kv_checksum), name
        if not enable_kv_checksum:
            return
        for result in KV_CHECKSUM_RESULTS:
            assert _value("vllm:kv_checksum_loads", result=result) == 0
        for reason in KV_CHECKSUM_REASONS:
            assert _value("vllm:kv_checksum_unverified_loads", reason=reason) == 0
        for reason in KV_CHECKSUM_UNSENT_REASONS:
            assert _value("vllm:kv_checksum_unsent", reason=reason) == 0
    finally:
        unregister_vllm_metrics()


def test_kv_checksum_counters_record():
    try:
        logger = PrometheusStatLogger(_config(True))
        stats = KVChecksumStats(
            loads={"verified": 3, "mismatch": 1, "unverified": 2},
            mismatched_blocks=4,
            unverified_reasons={"missing": 1, "unaligned_start": 2},
            sent=5,
            unsent_reasons={"incomplete_workers": 1},
        )
        for _ in range(2):
            logger.record(
                scheduler_stats=SchedulerStats(kv_checksum_stats=stats),
                iteration_stats=None,
                engine_idx=0,
            )
        # Stats without checksum outcomes leave the counters alone.
        logger.record(
            scheduler_stats=SchedulerStats(), iteration_stats=None, engine_idx=0
        )

        assert _value("vllm:kv_checksum_loads", result="verified") == 6
        assert _value("vllm:kv_checksum_loads", result="mismatch") == 2
        assert _value("vllm:kv_checksum_loads", result="unverified") == 4
        assert _value("vllm:kv_checksum_unverified_loads", reason="missing") == 2
        assert (
            _value("vllm:kv_checksum_unverified_loads", reason="unaligned_start") == 4
        )
        assert _value("vllm:kv_checksum_unverified_loads", reason="invalid") == 0
        assert _value("vllm:kv_checksum_mismatched_blocks") == 8
        assert _value("vllm:kv_checksum_sent") == 10
        assert _value("vllm:kv_checksum_unsent", reason="incomplete_workers") == 2
    finally:
        unregister_vllm_metrics()
