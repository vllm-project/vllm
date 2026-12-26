# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from pathlib import Path

import pytest

from benchmarks import benchmark_kimi_k3_ttft as ttft

pytestmark = pytest.mark.skip_global_cleanup


def test_validate_each_prompt_length():
    result = {
        "completed": 2,
        "failed": 0,
        "input_lens": [30720, 30720],
        "output_lens": [1, 1],
        "ttfts": [0.8, 0.9],
    }
    ttft.validate_samples(result, "tp2-30720-c1", 30720, 2)
    result["input_lens"] = [30720, 1024]
    with pytest.raises(RuntimeError, match="tp2-30720-c1"):
        ttft.validate_samples(result, "tp2-30720-c1", 30720, 2)


@pytest.fixture
def baseline(tmp_path: Path) -> Path:
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    for layout in ("tp2", "pcp2"):
        for length, concurrency in ttft.CASES:
            name = f"{layout}-{length}-c{concurrency}.json"
            result = {
                "model_id": ttft.MODEL,
                "max_concurrency": concurrency,
                "input_lens": [length],
                "output_lens": [1],
                "failed": 0,
                "median_ttft_ms": 100,
            }
            (baseline / name).write_text(json.dumps(result))
            result["median_ttft_ms"] = 110
            (tmp_path / name).write_text(json.dumps(result))
    return baseline


def test_regression_limit_is_inclusive(tmp_path: Path, baseline: Path):
    ttft.check_regressions(tmp_path, baseline, limit=10, compare_pcp=True)
    case = tmp_path / "pcp2-30720-c4.json"
    result = json.loads(case.read_text())
    result["median_ttft_ms"] = 111
    case.write_text(json.dumps(result))
    ttft.check_regressions(tmp_path, baseline, limit=10, compare_pcp=False)
    with pytest.raises(RuntimeError, match="pcp2-30720-c4"):
        ttft.check_regressions(tmp_path, baseline, limit=10, compare_pcp=True)


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("input_lens", [1024], "input_lens differs"),
        ("failed", 1, "Invalid baseline"),
        ("median_ttft_ms", 0, "Invalid baseline"),
    ],
)
def test_reject_invalid_baseline(tmp_path: Path, baseline: Path, field, value, message):
    case = baseline / "tp2-30720-c4.json"
    result = json.loads(case.read_text())
    result[field] = value
    case.write_text(json.dumps(result))
    with pytest.raises(ValueError, match=message):
        ttft.check_regressions(tmp_path, baseline, limit=10, compare_pcp=False)
