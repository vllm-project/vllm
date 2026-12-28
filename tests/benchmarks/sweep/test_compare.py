# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json
from pathlib import Path

import pytest

from vllm.benchmarks.sweep.compare import SweepCompareArgs, compare, run_main

COMPARE_BY = "kv_events_config.enable_kv_cache_events"
METRICS = ["request_throughput", "median_ttft_ms"]


def _write_comb(experiment_dir: Path, name: str, *runs: dict[str, object]):
    comb_dir = experiment_dir / name
    comb_dir.mkdir(parents=True)
    (comb_dir / "summary.json").write_text(json.dumps(runs))


def _run(enabled: bool | None, throughput: float, ttft: float, **extra):
    run = {"request_throughput": throughput, "median_ttft_ms": ttft, **extra}
    if enabled is not None:
        run[COMPARE_BY] = enabled
    return run


def _compare(
    experiment_dir: Path, baseline="false", group_by=(), compare_by=COMPARE_BY
):
    return compare(
        experiment_dir,
        compare_by=compare_by,
        baseline=baseline,
        group_by=list(group_by),
        metrics=METRICS,
    )


def _args(experiment_dir: Path, max_overhead_pct: float | None):
    return SweepCompareArgs(
        experiment_dir=experiment_dir,
        compare_by=COMPARE_BY,
        baseline="false",
        group_by=[],
        metrics=METRICS,
        max_overhead_pct=max_overhead_pct,
    )


def _by_metric(result, **filters) -> dict[str, dict[str, object]]:
    for k, v in filters.items():
        result = result[result[k] == v]
    return {row["metric"]: row for row in result.to_dict("records")}


def test_compare_reports_delta_and_overhead(tmp_path: Path):
    _write_comb(tmp_path, "off", _run(False, 10.0, 100.0), _run(False, 12.0, 120.0))
    _write_comb(tmp_path, "on", _run(True, 9.9, 115.5), _run(True, 9.9, 115.5))

    result = _compare(tmp_path)
    rows = _by_metric(result)

    assert set(result[COMPARE_BY]) == {"True"}
    assert rows["request_throughput"]["baseline"] == pytest.approx(11.0)
    assert rows["request_throughput"]["delta_pct"] == pytest.approx(-10.0)
    assert rows["request_throughput"]["overhead_pct"] == pytest.approx(10.0)
    assert rows["median_ttft_ms"]["delta_pct"] == pytest.approx(5.0)
    assert rows["median_ttft_ms"]["overhead_pct"] == pytest.approx(5.0)
    assert rows["median_ttft_ms"]["baseline_runs"] == 2


def test_compare_within_groups(tmp_path: Path):
    _write_comb(
        tmp_path,
        "off",
        _run(False, 10.0, 100.0, max_concurrency=1),
        _run(False, 40.0, 400.0, max_concurrency=8),
    )
    _write_comb(
        tmp_path,
        "on",
        _run(True, 10.0, 110.0, max_concurrency=1),
        _run(True, 30.0, 400.0, max_concurrency=8),
    )

    result = _compare(tmp_path, group_by=["max_concurrency"])

    low = _by_metric(result, max_concurrency=1)
    high = _by_metric(result, max_concurrency=8)
    assert low["median_ttft_ms"]["delta_pct"] == pytest.approx(10.0)
    assert high["request_throughput"]["delta_pct"] == pytest.approx(-25.0)


def test_compare_baseline_without_param(tmp_path: Path):
    # The baseline combination does not set the parameter at all
    _write_comb(tmp_path, "off", _run(None, 10.0, 100.0))
    _write_comb(tmp_path, "on", _run(True, 8.0, 100.0))

    rows = _by_metric(_compare(tmp_path, baseline="None"))

    assert rows["request_throughput"]["delta_pct"] == pytest.approx(-20.0)


def test_compare_zero_baseline_is_nan(tmp_path: Path):
    # e.g. a run in which no request completed
    _write_comb(tmp_path, "off", _run(False, 0.0, 0.0))
    _write_comb(tmp_path, "on", _run(True, 1.0, 1.0))

    assert _compare(tmp_path)["delta_pct"].isna().all()


def test_compare_ignores_failed_runs(tmp_path: Path):
    # Failed runs only leave a .failure.json, which is not read
    _write_comb(tmp_path, "off", _run(False, 10.0, 100.0))
    _write_comb(tmp_path, "on", _run(True, 10.0, 100.0))
    (tmp_path / "on" / "run=1.failure.json").write_text(json.dumps({"error": "x"}))

    assert (_compare(tmp_path)["runs"] == 1).all()


@pytest.mark.parametrize(
    "compare_by,baseline,match",
    [
        ("not_a_param", "false", "Cannot find 'not_a_param'"),
        (COMPARE_BY, "maybe", "No run has"),
    ],
)
def test_compare_invalid_inputs(tmp_path: Path, compare_by, baseline, match):
    _write_comb(tmp_path, "off", _run(False, 10.0, 100.0))

    with pytest.raises(ValueError, match=match):
        _compare(tmp_path, baseline=baseline, compare_by=compare_by)


def test_compare_no_results(tmp_path: Path):
    with pytest.raises(ValueError, match="Did not find any"):
        _compare(tmp_path)


@pytest.mark.parametrize("throughput,should_fail", [(9.5, False), (8.0, True)])
def test_run_main_threshold(tmp_path: Path, throughput, should_fail):
    _write_comb(tmp_path, "off", _run(False, 10.0, 100.0))
    _write_comb(tmp_path, "on", _run(True, throughput, 100.0))

    if should_fail:
        with pytest.raises(SystemExit, match="Overhead exceeds"):
            run_main(_args(tmp_path, max_overhead_pct=10.0))
    else:
        run_main(_args(tmp_path, max_overhead_pct=10.0))

    assert (tmp_path / "compare.csv").exists()


def test_run_main_threshold_fails_on_nan(tmp_path: Path):
    _write_comb(tmp_path, "off", _run(False, 0.0, 0.0))
    _write_comb(tmp_path, "on", _run(True, 1.0, 1.0))

    with pytest.raises(SystemExit, match="cannot be computed"):
        run_main(_args(tmp_path, max_overhead_pct=100.0))


def test_run_main_nothing_to_compare(tmp_path: Path):
    # e.g. the events-on server failed to start, so only the baseline has results
    _write_comb(tmp_path, "off", _run(False, 10.0, 100.0))

    assert run_main(_args(tmp_path, max_overhead_pct=None)).empty

    with pytest.raises(SystemExit, match="No runs with"):
        run_main(_args(tmp_path, max_overhead_pct=5.0))
