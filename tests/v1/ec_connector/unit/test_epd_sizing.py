# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Exercise the E+PD measurement and sizing CLIs."""

import json
import subprocess
import sys
from contextlib import AbstractContextManager
from itertools import cycle
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).parents[4] / "examples/disaggregated/disaggregated_encoder"


@pytest.mark.cpu_test
@pytest.mark.parametrize(
    ("prompts", "outputs", "expected_rps"),
    [
        ([100], [1], 62.5),
        # One step for the first request, two prefill and two decode for the next.
        ([512, 513], [1, 3], 25.0),
    ],
)
def test_pd_sequence_limit(tmp_path, prompts, outputs, expected_rps):
    frozen = tmp_path / "frozen.json"
    model = {
        "encoder": {
            "visual_token_range": [64, 128],
            "serial_ms": {lane: [1] for lane in "HMCXGR"},
            "saturated_ms": {"X": [1], "G": [1]},
            "parallelism": {"X": 1, "G": 1},
        },
        "pd": {
            "kv_tokens": 29120,
            "chunk_tokens": 512,
            "max_num_seqs": 1,
            "step_seconds": 0.016,
        },
    }
    frozen.write_text(json.dumps(model))
    bench = tmp_path / "bench.json"
    bench.write_text(
        json.dumps({"input_lens": prompts, "output_lens": outputs, "failed": 0})
    )
    result = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                str(EXAMPLE / "size_epd.py"),
                "--num-gpus",
                "2",
                "--frozen-model",
                str(frozen),
                "--benchmark-result",
                str(bench),
                "64",
            ]
        )
    )
    assert result["predicted_capacity_rps"] == expected_rps
    interval = result["stage_rate_estimates"]["pd_model_rps_interval"]
    assert interval == [expected_rps, expected_rps]


@pytest.mark.cpu_test
@pytest.mark.parametrize("drift", [None, "input_lens", "output_lens"])
def test_measure_replays_one_sample(tmp_path, monkeypatch, capsys, drift):
    """A stable completion rate only counts for the same ordered workload."""
    monkeypatch.syspath_prepend(str(EXAMPLE))
    from epd_capacity import measure

    commands = []

    class Benchmark(AbstractContextManager):
        returncode = 0

        def __init__(self, command):
            commands.append(command)
            self.polls = iter([None, None, None])
            detail = {
                "completed": 4,
                "failed": 0,
                "start_times": [0, 1, 2, 4],
                "input_lens": [100, 200, 300, 400],
                "output_lens": [1, 2, 3, 4],
            }
            if drift and len(commands) == 2:
                detail[drift].reverse()
            path = Path(command[command.index("--result-filename") + 1])
            path.write_text(json.dumps(detail))

        def poll(self):
            return next(self.polls, 0)

        def __exit__(self, *args):
            pass

    # One completion per second, with only the target backlogged.
    counters = {url: cycle(range(5)) for url in ("target", "peer")}

    def scrape(url):
        t = next(counters[url])
        return t, {"length": t}, int(url == "target")

    monkeypatch.setattr(subprocess, "Popen", Benchmark)
    monkeypatch.setattr(measure, "snapshot", scrape)
    monkeypatch.setattr(measure, "sleep", lambda _: None)
    output = tmp_path / "rates.json"
    args = (
        "measure --stage encoder --target-metrics target --peer-metrics peer "
        "--seed 42 --concurrency-levels 8 16 --output"
    )
    monkeypatch.setattr(sys, "argv", [*args.split(), str(output), "--", "--model", "m"])
    if drift:
        with pytest.raises(SystemExit, match="2"):
            measure.main()
        assert "request lengths" in capsys.readouterr().err
        assert not output.exists()
    else:
        measure.main()
        seeds = [int(cmd[cmd.index("--seed") + 1]) for cmd in commands]
        assert seeds == [42, 42]
        assert all("--ignore-eos" in cmd for cmd in commands)
        rates = json.loads(output.read_text())
        assert rates["seed"] == 42
        assert rates["saturation_rps"] == 1
