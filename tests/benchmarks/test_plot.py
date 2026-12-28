# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json

import pytest

from vllm.benchmarks.plot import generate_timeline_plot


@pytest.mark.parametrize(
    "low,high",
    [(2.6, 3.4), (2, 5), (2.6, 3.97), (2.9999999999999996, 3.0000000000000004)],
)
def test_timeline_preserves_itl_thresholds(tmp_path, low, high):
    path = tmp_path / "timeline.html"
    rows = [dict(start_time=0, ttft=0.01, itl=[0.001, 0.003, 0.006], latency=0.02)]
    generate_timeline_plot(rows, path, itl_thresholds=[low / 1000, high / 1000])

    # Read the trace names used by both the legend and the hover template.
    args = path.read_text(encoding="utf-8").rsplit("Plotly.newPlot(", 1)[1]
    traces, _ = json.JSONDecoder().raw_decode(args.split(",", 1)[1].lstrip())
    assert [trace["name"] for trace in traces] == [
        "TTFT",
        f"ITL < {low}ms",
        f"{low}ms ≤ ITL < {high}ms",
        f"ITL ≥ {high}ms",
    ]
