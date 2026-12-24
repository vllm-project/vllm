# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json

import pytest

from benchmarks.kv_offload.utils import compare


@pytest.mark.parametrize(
    "field, old, new, warn",
    [
        ("concurrency", 16, 128, True),
        ("phase", "prefill", "mixed", True),
        ("prefix_tokens", 512, 256, True),
        ("isl_tokens", 128, 256, True),
        ("cpu", {"requests": 10}, {"requests": 20}, False),
        ("phase", "mixed", "mixed", False),
        ("phase", "mixed", None, False),
    ],
)
def test_compare_workload_mismatch(tmp_path, capsys, field, old, new, warn):
    a, b = tmp_path / "a", tmp_path / "b"
    for path, ttft, value in [(a, 100, old), (b, 70, new)]:
        path.mkdir()
        result = {"name": "adhoc", "ttft_p99": ttft}
        if value is not None:
            result["spec"] = {field: value}
        report = {"mode": "cpu", "results": [result]}
        (path / "results.json").write_text(json.dumps(report))

    compare(a, b)
    out, err = capsys.readouterr()
    assert "-30.00%" in out
    if warn:
        assert "adhoc" in err
        assert f"{field}={old} -> {new}" in err
    else:
        assert not err
