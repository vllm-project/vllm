# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from dataclasses import asdict

import pytest

from benchmarks.kv_offload.benchmark_tiering import Capacity, Scenario
from benchmarks.kv_offload.utils import compare


@pytest.fixture
def scenario():
    spec = Scenario(
        name="adhoc",
        desc="ad-hoc scenario",
        concurrency=16,
        phase="prefill",
        prefix_tokens=512,
        isl_tokens=128,
        offload_block_size=64,
        gpu=Capacity(requests=16),
        cpu=Capacity(bytes=1024**3),
    )
    spec.materialize(4096)
    return spec


def test_restore_materialized_scenario(scenario):
    spec = asdict(scenario)
    assert Scenario.from_dict(spec) == scenario
    assert spec == asdict(scenario)


def test_compare_only_recorded_fields(scenario):
    spec = asdict(scenario)
    spec.pop("phase")
    other = dict(spec, phase="mixed", turns=3)
    assert not Scenario.workload_differences(spec, other)
    assert Scenario.workload_differences({"concurrency": 32}, other) == [
        "concurrency=32 -> 16"
    ]


@pytest.mark.parametrize(
    "changes, expected",
    [
        ({"concurrency": 128}, "concurrency=16 -> 128"),
        ({"phase": "mixed"}, "phase=prefill -> mixed"),
        ({"prefix_tokens": 256}, "prefix_tokens=512 -> 256"),
        ({"isl_tokens": 256}, "isl_tokens=128 -> 256"),
        (
            {"concurrency": 128, "phase": "mixed"},
            "concurrency=16 -> 128, phase=prefill -> mixed",
        ),
        ({"cpu": {"requests": 20}, "gpu": {"bytes": 1024}}, None),
        ({"offload_block_size": 128}, None),
        ({}, None),
        (None, None),  # Older results without a saved spec.
    ],
)
def test_compare_workload_mismatch(tmp_path, capsys, scenario, changes, expected):
    a, b = tmp_path / "a", tmp_path / "b"
    spec = asdict(scenario)
    for path, ttft, overrides in [(a, 100, {}), (b, 70, changes)]:
        path.mkdir()
        result = {"name": "adhoc", "ttft_p99": ttft}
        if overrides is not None:
            result["spec"] = spec | overrides
        report = {"mode": "cpu", "results": [result]}
        (path / "results.json").write_text(json.dumps(report))

    compare(a, b)
    out, err = capsys.readouterr()
    assert "-30.00%" in out
    if expected:
        assert err == f"WARNING: workload differs for adhoc: {expected}\n"
    else:
        assert not err
