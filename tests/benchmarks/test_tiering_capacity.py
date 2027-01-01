# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2] / "benchmarks/kv_offload/benchmark_tiering.py"
)


@pytest.mark.parametrize("tier,other", [("cpu", "gpu"), ("gpu", "cpu")])
@pytest.mark.parametrize("conflict", [False, True], ids=["missing", "both"])
def test_run_requires_one_capacity_per_tier(tier, other, conflict):
    args = [
        sys.executable,
        str(SCRIPT),
        "--mode=cpu",
        "run",
        "--concurrency=16",
        "--offload-block-size=1024",
        "--prefix-tokens=20000",
        f"--{other}-gib=8",
    ]
    if conflict:
        args.extend([f"--{tier}-gib=8", f"--{tier}-requests=4"])

    result = subprocess.run(args, capture_output=True, text=True, timeout=30)
    assert result.returncode == 2, result.stderr
    error = result.stderr.splitlines()[-1]
    assert f"--{tier}-gib" in error
    assert f"--{tier}-requests" in error
