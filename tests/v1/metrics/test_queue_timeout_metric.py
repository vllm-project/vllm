# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""vllm:waiting_queue_timeouts, the deadline-abort counter.

The waiting-queue deadline otherwise leaves only a log line behind, so an
operator cannot see whether it is firing, or whether it falls on one
priority disproportionately.
"""

import prometheus_client
import pytest

from vllm.config import ModelConfig, SchedulerConfig, VllmConfig
from vllm.v1.metrics.loggers import PrometheusStatLogger
from vllm.v1.metrics.prometheus import unregister_vllm_metrics
from vllm.v1.metrics.stats import SchedulerStats

pytestmark = pytest.mark.cpu_test

TEST_MODEL = "distilbert/distilgpt2"
METRIC = "vllm:waiting_queue_timeouts_total"


def build_config() -> VllmConfig:
    return VllmConfig(
        model_config=ModelConfig(model=TEST_MODEL),
        scheduler_config=SchedulerConfig(max_model_len=1024, is_encoder_decoder=False),
    )


def counts_by_priority() -> dict[str, float]:
    out: dict[str, float] = {}
    for metric in prometheus_client.REGISTRY.collect():
        for sample in metric.samples:
            if sample.name == METRIC:
                out[sample.labels["priority"]] = sample.value
    return out


@pytest.fixture(autouse=True)
def _clean_registry():
    unregister_vllm_metrics()
    yield
    unregister_vllm_metrics()


def test_no_series_until_the_deadline_fires():
    """The deadline is off by default, so nothing is reported."""
    logger = PrometheusStatLogger(build_config())
    logger.record(SchedulerStats(), iteration_stats=None, engine_idx=0)
    assert counts_by_priority() == {}


def test_counts_accumulate_per_priority():
    logger = PrometheusStatLogger(build_config())
    logger.record(
        SchedulerStats(num_queue_timeouts_by_priority={0: 1, 5: 3}),
        iteration_stats=None,
        engine_idx=0,
    )
    assert counts_by_priority() == {"0": 1.0, "5": 3.0}

    # Counters accumulate; a priority absent this round keeps its total.
    logger.record(
        SchedulerStats(num_queue_timeouts_by_priority={5: 2}),
        iteration_stats=None,
        engine_idx=0,
    )
    assert counts_by_priority() == {"0": 1.0, "5": 5.0}


def test_caps_the_series_but_keeps_the_total():
    """A client cannot grow the scrape by timing out at many priorities.

    Past the cap the counts go to an "other" bucket rather than being
    dropped, so the metric never undercounts the aborts it exists to
    report.
    """
    from vllm.v1.metrics.loggers import (
        MAX_TIMEOUT_PRIORITY_SERIES,
        OTHER_PRIORITY_LABEL,
    )

    extra = 10
    logger = PrometheusStatLogger(build_config())
    logger.record(
        SchedulerStats(
            num_queue_timeouts_by_priority={
                priority: 1 for priority in range(MAX_TIMEOUT_PRIORITY_SERIES + extra)
            }
        ),
        iteration_stats=None,
        engine_idx=0,
    )
    counts = counts_by_priority()
    # One series per priority up to the cap, plus the one overflow bucket.
    assert len(counts) == MAX_TIMEOUT_PRIORITY_SERIES + 1
    assert counts[OTHER_PRIORITY_LABEL] == extra
    # Nothing was lost.
    assert sum(counts.values()) == MAX_TIMEOUT_PRIORITY_SERIES + extra
