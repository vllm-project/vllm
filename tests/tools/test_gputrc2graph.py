# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pandas as pd

from tools.profiler.nsys_profile_tools.gputrc2graph import GPUTrace2Graph


def test_non_overlapping_kernel_times():
    # Keep nanosecond differences smaller than float64 precision at this offset.
    base = 2**54
    trace = pd.DataFrame(
        {
            "Start (ns)": [base + t for t in (8, 2, 0, 16, 12, 20)],
            "Duration (ns)": [4, 2, 10, 2, 3, 0],
        }
    )
    trace["End (ns)"] = trace["Start (ns)"] + trace["Duration (ns)"]

    result = GPUTrace2Graph().sum_non_overlapping_intervals(trace)

    # First, nested, partially overlapping, touching, disjoint, zero duration.
    assert result["Elapsed Time (ns)"].tolist() == [10, 0, 2, 3, 2, 0]


def test_overlapping_streams_csv_summary(tmp_path):
    # Each pair spans 2 s. The second stream overlaps the first by 0.5 s.
    trace = tmp_path / "trace.csv"
    summary = tmp_path / "summary.csv"
    pd.DataFrame(
        {
            "Start (ns)": [i * 1_000_000_000 for i in range(100)],
            "Duration (ns)": [1_500_000_000, 1_000_000_000] * 50,
            "Device": 0,
            "Strm": [1, 2] * 50,
            "Name": ["A", "B"] * 50,
        }
    ).to_csv(trace, index=False)

    GPUTrace2Graph().gen_nonoverlapped_sum_from_gputrace(trace, summary)

    result = pd.read_csv(summary).set_index("Name")
    assert result["Elapsed Time (sec)"].to_dict() == {"A": 75, "B": 25}
    assert result["Total Time (sec)"].to_dict() == {"A": 75, "B": 50}
    assert result["Instances"].to_dict() == {"A": 50, "B": 50}
