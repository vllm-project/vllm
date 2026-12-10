# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[1] / "scripts" / "compare-json-results.py"
CONCURRENCY = "# of max concurrency."


@pytest.mark.parametrize(
    ("points", "expected", "axis", "compare_legacy"),
    [
        pytest.param(
            [(1, 10, 90, 9), (2, 10, 120, 9), (4, 10, 90, 12)],
            (1, 10, 90, 9),
            CONCURRENCY,
            False,
            id="nonmonotonic-latency",
        ),
        pytest.param(
            [(2, 10, 80, 14), (2, 20, 105, 10.5)],
            (2, 40, 105, 10.5),
            CONCURRENCY,
            False,
            id="same-concurrency-different-qps-at-slack-limit",
        ),
        pytest.param(
            [(2, 20, 90, 9), (2, 10, 80, 8)],
            (2, 20, 80, 8),
            CONCURRENCY,
            False,
            id="tied-passing-loads",
        ),
        pytest.param(
            [(2, 10, 80, 14), (2, 20, 120, 8)],
            (None, None, None, None),
            CONCURRENCY,
            False,
            id="no-point-passes-both",
        ),
        pytest.param(
            [(2, 10, 80, 12), (2, 20, 120, 8)],
            (None, None, None, None),
            CONCURRENCY,
            True,
            id="comparison-with-file-missing-qps",
        ),
        pytest.param(
            [(1, 10, 90, 9), (2, 20, 115, 8)],
            (10, 10, 90, 9),
            "qps",
            False,
            id="qps-axis",
        ),
    ],
)
def test_sizing_report_uses_one_passing_point(
    tmp_path, monkeypatch, points, expected, axis, compare_legacy
):
    rows = [
        {
            "Test name": "serving",
            "Model": "sample",
            CONCURRENCY: concurrency,
            "qps": qps,
            "Output Tput (tok/s)": concurrency * qps,
            "P99 TTFT (ms)": ttft,
            "P99": tpot,
        }
        for concurrency, qps, ttft, tpot in points
    ]
    input_path = tmp_path / "results.json"
    input_path.write_text(json.dumps(rows))
    inputs = ["-f", input_path.name]
    if compare_legacy:
        legacy = {key: value for key, value in rows[0].items() if key != "qps"}
        (tmp_path / "legacy.json").write_text(json.dumps([legacy]))
        inputs += ["-f", "legacy.json"]
    monkeypatch.setenv("VLLM_COMPARE_DISABLE_EXCEL", "1")
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            *inputs,
            "--xaxis",
            axis,
            "--no-plot",
            "--ttft-max-ms",
            "100",
            "--tpot-max-ms",
            "10",
            "--csv-out-dir",
            "csv",
        ],
        cwd=tmp_path,
        check=True,
    )
    with next((tmp_path / "csv").glob("*Summary.csv")).open() as report:
        configs = {row["Configuration"]: row for row in csv.DictReader(report)}
    assert set(configs) == (
        {"results.json", "legacy.json"} if compare_legacy else {"splits/tp1_pp1"}
    )
    row = configs["results.json" if compare_legacy else "splits/tp1_pp1"]
    columns = (
        f"Max {axis} (Both)",
        "Output Tput @ Both (tok/s)",
        "TTFT @ Both (ms)",
        "TPOT @ Both (ms)",
    )
    assert tuple(float(row[col]) if row[col] else None for col in columns) == expected
