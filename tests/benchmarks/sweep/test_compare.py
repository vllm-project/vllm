# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
import math
from pathlib import Path

import pytest

from vllm.benchmarks.sweep.compare import SweepCompareArgs, compare, run_main

COMPARE_BY = "kv_events_config.enable_kv_cache_events"
METRICS = ["request_throughput", "median_ttft_ms"]


def _write_comb(experiment_dir: Path, name: str, *runs: dict[str, object]):
    # Same layout as `vllm bench sweep serve`
    comb_dir = experiment_dir / name
    comb_dir.mkdir(parents=True)
    (comb_dir / "summary.json").write_text(json.dumps(runs))


def _run(enabled: bool | None, throughput: object, ttft: object = 100.0):
    run = {"request_throughput": throughput, "median_ttft_ms": ttft}
    if enabled is not None:
        run[COMPARE_BY] = enabled
    return run


def _compare(experiment_dir: Path, baseline="false", compare_by=COMPARE_BY):
    return compare(
        experiment_dir, compare_by=compare_by, baseline=baseline, metrics=METRICS
    )


def _args(experiment_dir: Path, max_overhead_pct: float | None):
    return SweepCompareArgs(
        experiment_dir=experiment_dir,
        compare_by=COMPARE_BY,
        baseline="false",
        metrics=METRICS,
        max_overhead_pct=max_overhead_pct,
    )


def _by_metric(result) -> dict[str, dict[str, object]]:
    return {row["metric"]: row for row in result.to_dict("records")}


def test_compare_reports_delta_and_overhead(tmp_path: Path):
    _write_comb(
        tmp_path,
        "SERVE--off",
        _run(False, 10.0, 100.0),
        _run(False, 12.0, 120.0),
        _run(False, 11.0, None),
    )
    _write_comb(tmp_path, "SERVE--on", _run(True, 9.9, 115.5), _run(True, 9.9, 115.5))

    result = _compare(tmp_path)
    rows = _by_metric(result)

    assert set(result[COMPARE_BY]) == {"True"}
    tput, ttft = rows["request_throughput"], rows["median_ttft_ms"]
    assert tput["baseline"] == pytest.approx(11.0)
    assert tput["delta_pct"] == pytest.approx(-10.0)
    assert tput["overhead_pct"] == pytest.approx(10.0)
    assert tput["baseline_std_pct"] == pytest.approx(100 / 11)
    assert ttft["delta_pct"] == pytest.approx(5.0)
    assert ttft["overhead_pct"] == pytest.approx(5.0)
    # Runs are counted per metric
    assert (tput["baseline_runs"], ttft["baseline_runs"], ttft["runs"]) == (3, 2, 2)


def test_compare_pairs_runs_by_bench_combination(tmp_path: Path):
    _write_comb(tmp_path, "SERVE--off-BENCH--c1", _run(False, 10.0))
    _write_comb(tmp_path, "SERVE--off-BENCH--c64", _run(False, 100.0))
    _write_comb(tmp_path, "SERVE--on-BENCH--c1", _run(True, 9.0))
    # The events-on run for c64 failed, so c64 must not be compared

    result = _compare(tmp_path)

    assert set(result["bench_comb"]) == {"BENCH--c1"}
    assert _by_metric(result)["request_throughput"]["delta_pct"] == pytest.approx(-10)
    assert result.attrs["skipped"] == ["BENCH--c64"]


def test_compare_baseline_without_param(tmp_path: Path):
    _write_comb(tmp_path, "SERVE--off", _run(None, 10.0))
    _write_comb(tmp_path, "SERVE--on", _run(True, 8.0))

    rows = _by_metric(_compare(tmp_path, baseline="None"))

    assert rows["request_throughput"]["delta_pct"] == pytest.approx(-20.0)
    assert math.copysign(1, rows["median_ttft_ms"]["overhead_pct"]) == 1  # not -0.0


def test_compare_uncomparable_values_are_nan(tmp_path: Path):
    # A zero baseline (no request completed) and a non-numeric value
    _write_comb(tmp_path, "SERVE--off", _run(False, 0.0, "N/A"))
    _write_comb(tmp_path, "SERVE--on", _run(True, 1.0, 1.0))

    assert _compare(tmp_path)["delta_pct"].isna().all()


@pytest.mark.parametrize(
    "compare_by,baseline,match",
    [
        ("not_a_param", "false", "Cannot find 'not_a_param'"),
        (COMPARE_BY, "maybe", "Need runs"),
    ],
)
def test_compare_invalid_inputs(tmp_path: Path, compare_by, baseline, match):
    _write_comb(tmp_path, "SERVE--off", _run(False, 10.0))

    with pytest.raises(ValueError, match=match):
        _compare(tmp_path, baseline=baseline, compare_by=compare_by)


def test_compare_rejects_other_serve_params(tmp_path: Path):
    # e.g. max_num_seqs 16 and 64 crossed with events off/on
    _write_comb(tmp_path, "SERVE--s16_off", _run(False, 10.0))
    _write_comb(tmp_path, "SERVE--s64_off", _run(False, 100.0))
    _write_comb(tmp_path, "SERVE--s16_on", _run(True, 10.0))

    with pytest.raises(ValueError, match="must differ only in"):
        _compare(tmp_path)


def test_compare_only_baseline(tmp_path: Path):
    # e.g. the events-on server failed to start under --continue-on-error
    _write_comb(tmp_path, "SERVE--off", _run(False, 10.0))

    with pytest.raises(ValueError, match="Need runs"):
        _compare(tmp_path)


@pytest.mark.parametrize("throughput,should_fail", [(9.5, False), (8.0, True)])
def test_run_main_threshold(tmp_path: Path, throughput, should_fail):
    _write_comb(tmp_path, "SERVE--off", _run(False, 10.0))
    _write_comb(tmp_path, "SERVE--on", _run(True, throughput))

    if should_fail:
        with pytest.raises(SystemExit, match="Overhead exceeds"):
            run_main(_args(tmp_path, max_overhead_pct=10.0))
    else:
        run_main(_args(tmp_path, max_overhead_pct=10.0))

    assert (tmp_path / "compare.csv").exists()


def test_run_main_threshold_fails_on_nan(tmp_path: Path):
    _write_comb(tmp_path, "SERVE--off", _run(False, 0.0))
    _write_comb(tmp_path, "SERVE--on", _run(True, 1.0))

    with pytest.raises(SystemExit, match="cannot be computed"):
        run_main(_args(tmp_path, max_overhead_pct=100.0))


def test_run_main_threshold_fails_on_skipped_combination(tmp_path: Path):
    _write_comb(tmp_path, "SERVE--off-BENCH--c1", _run(False, 10.0))
    _write_comb(tmp_path, "SERVE--off-BENCH--c64", _run(False, 10.0))
    _write_comb(tmp_path, "SERVE--on-BENCH--c1", _run(True, 10.0))

    assert len(run_main(_args(tmp_path, max_overhead_pct=None))) == len(METRICS)

    with pytest.raises(SystemExit, match="Skipped bench combinations"):
        run_main(_args(tmp_path, max_overhead_pct=5.0))


def test_run_main_nothing_paired(tmp_path: Path):
    _write_comb(tmp_path, "SERVE--off-BENCH--c1", _run(False, 10.0))
    _write_comb(tmp_path, "SERVE--on-BENCH--c64", _run(True, 10.0))

    assert run_main(_args(tmp_path, max_overhead_pct=None)).empty

    with pytest.raises(SystemExit, match="No bench combination has both"):
        run_main(_args(tmp_path, max_overhead_pct=5.0))
