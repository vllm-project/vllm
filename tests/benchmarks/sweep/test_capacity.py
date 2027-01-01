# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import json

import pytest

from vllm.benchmarks.sweep import cli
from vllm.benchmarks.sweep.capacity import analyze
from vllm.utils.argparse_utils import FlexibleArgumentParser


def save(root, rate=10, run=0, **overrides):
    data: dict = dict(
        model_id="demo",
        backend="openai",
        series="fixed",
        request_rate=rate,
        request_throughput=rate,
        num_prompts=4,
        completed=4,
        failed=0,
        run_number=run,
        input_lens=[1, 3, 4, 8],
        ttfts=[0.01, 0.02, 0.06, 0.09],
        errors=[""] * 4,
        queue_times=[0.0, 0.0, 0.0, 0.01],
    )
    data.update(overrides)
    if "duration" not in data and data["request_throughput"]:
        data["duration"] = data["completed"] / data["request_throughput"]
    folder = root / str(rate)
    folder.mkdir(exist_ok=True)
    path = folder / f"run={run}.json"
    path.write_text(json.dumps(data))
    return path


def check(root, runs=1):
    return analyze(
        root, split=4, budgets=[20, 100], target=1, runs=runs, minimum=2, delivery=0.95
    )


def test_stable_capacity_requires_each_class_in_every_repeat(tmp_path):
    save(tmp_path)
    save(tmp_path, run=1)
    save(tmp_path, 20)
    save(tmp_path, 20, 1, queue_times=[0, 0, 0, 0.02])
    (tmp_path / "warmup.json").write_text("bad")
    result = check(tmp_path, 2)
    assert result["highest_passing_rate"] == 10
    worst = result["levels"][1]["runs"][1]
    assert worst["long"]["met"] == 1
    assert worst["reasons"] == ["long: below target"]


def test_failures_stay_in_denominator(tmp_path):
    save(tmp_path, errors=["", "error", "", ""], failed=1, completed=3)
    result = check(tmp_path)
    assert result["highest_passing_rate"] is None
    assert result["levels"][0]["runs"][0]["short"]["attainment"] == 0.5


def test_unsustained_offer_does_not_win(tmp_path):
    save(tmp_path, request_throughput=9)
    assert check(tmp_path)["highest_passing_rate"] is None


def test_missing_run_or_class_is_not_a_pass(tmp_path):
    save(tmp_path, input_lens=[4] * 4)
    result = check(tmp_path, 2)
    assert result["highest_passing_rate"] is None
    level = result["levels"][0]
    assert level["missing_runs"] == [1]
    assert level["runs"][0]["short"]["attainment"] is None


@pytest.mark.parametrize(
    "changes",
    [
        {"ttfts": [0] * 4},
        {"ttfts": [0.01]},
        {"queue_times": None},
        {"failed": 1},
        {"duration": 1},
        {"completed": True},
        {"series": " "},
        {"request_throughput": float("nan")},
        {"model_id": "other"},
        {"input_lens": [1, 2, 3, 5]},
        {"series": "other"},
        {"ramp_up_strategy": "linear"},
        {"errors": [False] * 4},
    ],
)
def test_reject_incomparable_or_incomplete_data(tmp_path, changes):
    save(tmp_path)
    save(tmp_path, 20, **changes)
    with pytest.raises(ValueError):
        check(tmp_path)


def test_failed_run_is_not_silently_skipped(tmp_path):
    save(tmp_path)
    (tmp_path / "run=1.failure.json").write_text("{}")
    with pytest.raises(ValueError, match="unresolved"):
        check(tmp_path)


def test_dispatch_and_exit_code(tmp_path, capsys):
    save(tmp_path)
    parser = FlexibleArgumentParser()
    cli.add_cli_args(parser)
    args = parser.parse_args(
        [
            "capacity",
            str(tmp_path),
            "--runs",
            "1",
            "--split-at",
            "4",
            "--ttft-ms",
            "20",
            "100",
            "--min-samples",
            "2",
        ]
    )
    cli.main(args)
    assert json.loads(capsys.readouterr().out)["highest_passing_rate"] == 10
    args.min_samples = 3
    with pytest.raises(SystemExit) as exc:
        cli.main(args)
    assert exc.value.code == 2
    assert json.loads(capsys.readouterr().out)["highest_passing_rate"] is None


def test_duplicate_rates_cannot_join_two_sweeps(tmp_path):
    path = save(tmp_path)
    (tmp_path / "run=0.json").write_bytes(path.read_bytes())
    with pytest.raises(ValueError, match="duplicate"):
        check(tmp_path)


def test_server_failure_incomplete_sweep(tmp_path):
    save(tmp_path)
    (tmp_path / "SERVE-x-failure.json").write_text("{}")
    with pytest.raises(ValueError, match="server failed"):
        check(tmp_path)
