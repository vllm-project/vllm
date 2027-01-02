# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pybase64 as base64
import pytest
import regex as re

TOOL = (
    Path(__file__).resolve().parents[2]
    / "tools/profiler/nsys_profile_tools/gputrc2graph.py"
)


def test_short_kernel_totals_match_csv(tmp_path):
    # A newer cached trace lets the CLI run without Nsight or a GPU.
    profile = tmp_path / "demo.nsys-rep"
    profile.write_bytes(b"cached profile")
    os.utime(profile, (1_000_000_000, 1_000_000_000))
    trace = tmp_path / "demo.nsys-rep_cuda_gpu_trace.csv"
    with trace.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Start (ns)", "Duration (ns)", "Device", "Strm", "Name"])
        # Distinct names keep each 4 ms kernel separate until category aggregation.
        ops = ["gemm"] * 26 + ["flash"] * 26 + ["triton"] * 23
        for i, op in enumerate(ops):
            writer.writerow([i * 4_000_000, 4_000_000, 0, 1, f"{op}_{i}"])

    subprocess.run(
        [sys.executable, str(TOOL), "--in_file", "demo.nsys-rep,vllm,llama,0.3"],
        cwd=tmp_path,
        check=True,
    )
    rows = pd.read_csv(tmp_path / "result.csv")
    categories = rows.groupby("Category")["Elapsed Time (sec)"].sum()
    assert categories.sum() == pytest.approx(0.3)

    html = (tmp_path / "result.html").read_text(encoding="utf-8")
    args = html.rsplit("Plotly.newPlot(", 1)[1].split(",", 1)[1]
    traces, _ = json.JSONDecoder().raw_decode(args.lstrip())
    chart = {}
    for trace_data in traces:
        values = trace_data["y"]
        if isinstance(values, dict):  # Plotly 6+ encodes numeric arrays as base64.
            values = np.frombuffer(base64.b64decode(values["bdata"]), values["dtype"])
        chart[trace_data["name"]] = sum(values)
    assert chart == pytest.approx(categories.to_dict())

    total = re.search(r"<th>total_elapsed_sec</th>\s*<td>([^<]+)</td>", html)
    assert total is not None
    assert float(total[1]) == pytest.approx(categories.sum())
