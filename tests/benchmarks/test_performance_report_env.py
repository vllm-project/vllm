# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / ".buildkite/performance-benchmarks/scripts/compare-json-results.py"
)


@pytest.mark.skip_global_cleanup
def test_environment_sheet_splits_at_first_separator(tmp_path, monkeypatch):
    """Values in `vllm collect-env` output may themselves contain ':' or '='."""
    monkeypatch.setenv("VLLM_COMPARE_EXCEL_ENGINE", "openpyxl")
    monkeypatch.delenv("VLLM_COMPARE_DISABLE_EXCEL", raising=False)
    (tmp_path / "vllm_env.txt").write_text(
        "OS                           : Ubuntu 22.04\n"
        "GPU 0: Example (UUID: GPU-1, id=0)\n"
        "[pip3] numpy==2.2.6\n"
        "OMP_NUM_THREADS=8\n"
        "LD_LIBRARY_PATH=/usr/local/cuda/lib64:/opt/lib\n"
    )
    row = {
        "Model": "demo",
        "Dataset Name": "random",
        "Input Len": 128,
        "Output Len": 32,
        "# of max concurrency.": 1,
        "Output Tput (tok/s)": 75,
        "P99 TTFT (ms)": 165,
        "P99": 14,
    }
    for name in ("a.json", "b.json"):
        (tmp_path / name).write_text(json.dumps([row]))

    subprocess.run(
        [sys.executable, str(SCRIPT), "-f", "a.json", "-f", "b.json", "--no-plot"],
        cwd=tmp_path,
        check=True,
    )

    env = pd.read_excel(
        tmp_path / "perf_comparison.xlsx", sheet_name="Environment", dtype=str
    )
    assert dict(zip(env["Key"], env["Value"])) == {
        "OS": "Ubuntu 22.04",
        "GPU 0": "Example (UUID: GPU-1, id=0)",
        "[pip3] numpy": "2.2.6",
        "OMP_NUM_THREADS": "8",
        "LD_LIBRARY_PATH": "/usr/local/cuda/lib64:/opt/lib",
    }
