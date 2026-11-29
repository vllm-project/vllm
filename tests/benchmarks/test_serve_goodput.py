# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from argparse import Namespace

import pytest

from vllm.benchmarks.lib.endpoint_request_func import RequestFuncOutput
from vllm.benchmarks.serve import (
    calculate_metrics_for_embeddings,
    check_goodput_args,
)


def test_pooling_e2el_goodput_counts_requests_at_or_below_threshold():
    # Two successful requests, 80ms and 120ms, over a 1 second run.
    # A 100ms e2el SLO counts only the first, so goodput is 1 req/s
    # while throughput stays 2 req/s.
    outputs = [
        RequestFuncOutput(success=True, latency=0.08, prompt_len=8),
        RequestFuncOutput(success=True, latency=0.12, prompt_len=8),
    ]
    metrics = calculate_metrics_for_embeddings(
        outputs=outputs,
        dur_s=1.0,
        selected_percentiles=[99],
        goodput_config_dict={"e2el": 100},
    )
    assert metrics.completed == 2
    assert metrics.request_throughput == pytest.approx(2.0)
    assert metrics.request_goodput == pytest.approx(1.0)


def test_pooling_goodput_is_zero_without_a_threshold():
    outputs = [RequestFuncOutput(success=True, latency=0.08, prompt_len=4)]
    metrics = calculate_metrics_for_embeddings(
        outputs=outputs,
        dur_s=1.0,
        selected_percentiles=[99],
    )
    assert metrics.request_goodput == pytest.approx(0.0)


def test_pooling_rejects_ttft_and_tpot_goodput():
    for name in ("ttft", "tpot"):
        with pytest.raises(ValueError, match="only support e2el"):
            check_goodput_args(Namespace(goodput=[f"{name}:100"]), pooling=True)


def test_pooling_accepts_e2el_goodput():
    config = check_goodput_args(Namespace(goodput=["e2el:100"]), pooling=True)
    assert config == {"e2el": 100.0}


def test_generation_still_accepts_ttft_goodput():
    config = check_goodput_args(Namespace(goodput=["ttft:100"]), pooling=False)
    assert config == {"ttft": 100.0}
