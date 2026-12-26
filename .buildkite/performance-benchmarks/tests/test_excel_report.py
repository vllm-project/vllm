# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compare-json-results.py"


@pytest.mark.parametrize("engine", ["xlsxwriter", "openpyxl"])
def test_excel_report_preserves_earlier_rows(tmp_path, monkeypatch, engine):
    # A missing XlsxWriter silently selects the openpyxl fallback.
    assert importlib.util.find_spec(engine) is not None
    monkeypatch.setenv("VLLM_COMPARE_EXCEL_ENGINE", engine)
    monkeypatch.delenv("VLLM_COMPARE_DISABLE_EXCEL", raising=False)
    (tmp_path / "vllm_env.txt").write_text("OS: Linux\nGPU: example\n")
    rows = [
        {
            "Model": "demo",
            "Dataset Name": "random",
            "Input Len": 128,
            "Output Len": 32,
            "# of max concurrency.": concurrency,
            "Output Tput (tok/s)": tput,
            "P99 TTFT (ms)": 165,
            "P99": 14,
        }
        for concurrency, tput in [(1, 75), (2, 142)]
    ]
    (tmp_path / "a.json").write_text(json.dumps(rows))
    (tmp_path / "b.json").write_text(json.dumps(rows))
    subprocess.run(
        [sys.executable, str(SCRIPT), "-f", "a.json", "-f", "b.json", "--no-plot"],
        cwd=tmp_path,
        check=True,
    )

    sheets = pd.read_excel(tmp_path / "perf_comparison.xlsx", sheet_name=None)
    report = sheets["demo_128x32"]
    tput = report[report["Section"] == "Output Tput (tok/s)"]
    assert tput["a.json"].tolist() == [75, 142]
    assert sheets["Environment"]["Value"].tolist() == ["Linux", "example"]
