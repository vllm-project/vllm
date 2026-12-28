# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from benchmarks.benchmark_request_parallel import metrics


def test_events_cross_window_boundaries():
    rows = [
        dict(start=-2, events=[-1, 0, 0.5], done=0.6, n=64),
        dict(start=-0.1, events=[0, 0.5, 1], done=1, n=4096),
    ]
    result = metrics(rows, 0, 1)
    assert result["input_tps"] == 4096
    assert result["output_tps"] == 4
    assert result["long_ttft_p50"] == 100
    assert result["rps"] == 1

    following = metrics(rows, 1, 2)
    assert following["output_tps"] == 1
    assert following["input_tps"] == 0
    assert following["long_ttft_p50"] is None
    assert following["rps"] == 1


def test_empty_window():
    result = metrics([], 0, 20)
    assert result["input_tps"] == result["output_tps"] == result["rps"] == 0
    assert result["gap_p99"] is None
