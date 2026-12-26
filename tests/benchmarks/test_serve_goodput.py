# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from argparse import Namespace

import pytest

from vllm.benchmarks.lib.endpoint_request_func import RequestFuncOutput
from vllm.benchmarks.serve import (
    _pooling_result,
    calculate_metrics_for_embeddings,
    check_goodput_args,
)


def test_pooling_e2el_goodput():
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

    result = _pooling_result(metrics, outputs, 1.0, {"e2el": 100})
    assert result["request_goodput"] == pytest.approx(1.0)


def test_pooling_goodput_rejects_ttft_and_tpot():
    for name in ("ttft", "tpot"):
        with pytest.raises(ValueError, match="only support e2el"):
            check_goodput_args(Namespace(goodput=[f"{name}:100"]), pooling=True)
