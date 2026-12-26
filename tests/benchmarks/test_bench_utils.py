# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Latency helpers shared by the single-turn and multi-turn serve benchmarks."""

import pytest

from vllm.benchmarks.lib.utils import compute_tpot, summarize_latencies_ms

pytestmark = pytest.mark.skip_global_cleanup


def test_summarize_latencies_ms():
    stats = summarize_latencies_ms([0.1, 0.2, 0.3, 0.4], [50.0, 99.0])

    assert stats.mean == pytest.approx(250.0)
    assert stats.median == pytest.approx(250.0)
    assert stats.std == pytest.approx(111.80339887)
    assert [p for p, _ in stats.percentiles] == [50.0, 99.0]
    assert stats.percentiles[1][1] == pytest.approx(397.0)

    empty = summarize_latencies_ms([], [99.0])
    assert (empty.mean, empty.std, empty.median) == (0.0, 0.0, 0.0)
    assert empty.percentiles == [(99.0, 0.0)]


def test_compute_tpot_excludes_first_token():
    assert compute_tpot(latency=1.1, ttft=0.1, output_len=11) == pytest.approx(0.1)
    assert compute_tpot(latency=1.0, ttft=0.2, output_len=1) is None
    assert compute_tpot(latency=1.0, ttft=0.2, output_len=0) is None
