# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import subprocess
import sys

import pytest

from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.metrics.prometheus import get_prometheus_registry
from vllm.v1.metrics.stats import SchedulerStats
from vllm.v1.serial_utils import MsgpackEncoder

pytestmark = pytest.mark.cpu_test

RECORD_SCHEDULER_STATS = """
import sys

from tests.config_utils import create_test_vllm_config
from vllm.config import DeviceConfig
from vllm.v1.engine import EngineCoreOutputs
from vllm.v1.metrics.loggers import PrometheusStatLogger
from vllm.v1.serial_utils import MsgpackDecoder

config = create_test_vllm_config(
    device_config=DeviceConfig(device="cpu"),
    model_config_kwargs={"served_model_name": "test-model"},
)
outputs = MsgpackDecoder(EngineCoreOutputs).decode(sys.stdin.buffer.read())
PrometheusStatLogger(config).record(outputs.scheduler_stats, iteration_stats=None)
"""


def test_multiprocess_scheduler_gauges_keep_latest_engine_snapshot(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path))
    busy = SchedulerStats(
        num_running_reqs=3,
        num_waiting_reqs=2,
        num_skipped_waiting_reqs=1,
        num_preempted_reqs=1,
        kv_cache_usage=0.5,
    )
    idle = SchedulerStats()
    encoder = MsgpackEncoder()
    # Two frontends receive the snapshots in reverse engine order.
    for stats in (idle, busy):
        payload = b"".join(encoder.encode(EngineCoreOutputs(scheduler_stats=stats)))
        subprocess.run(
            [sys.executable, "-c", RECORD_SCHEDULER_STATS],
            input=payload,
            check=True,
            timeout=30,
        )

    registry = get_prometheus_registry()
    labels = {"engine": "0", "model_name": "test-model"}
    assert registry.get_sample_value("vllm:num_requests_running", labels) == 0
    assert registry.get_sample_value("vllm:num_requests_waiting", labels) == 0
    assert registry.get_sample_value("vllm:kv_cache_usage_perc", labels) == 0
    for reason in ("capacity", "deferred"):
        assert (
            registry.get_sample_value(
                "vllm:num_requests_waiting_by_reason", labels | {"reason": reason}
            )
            == 0
        )
    assert registry.get_sample_value("vllm:num_preemptions_total", labels) == 1
