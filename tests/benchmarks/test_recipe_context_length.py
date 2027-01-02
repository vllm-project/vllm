# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from unittest.mock import patch

import pytest
import yaml

from tools.recipes.sweep import context_length_sweep as sweep


@pytest.mark.skip_global_cleanup
def test_apply_rejects_partial_benchmark(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = tmp_path / "parallel-layout-config.yml"
    config.write_text("model: test\n")
    (tmp_path / "env.sh").touch()
    argv = ["sweep", "--env", "env.sh", "--apply", "--candidates", "4096,8192"]
    argv += ["--input-tokens", "128", "--output-tokens", "128", "--concurrency", "32"]
    monkeypatch.setattr("sys.argv", argv)

    def benchmark(*args, **kwargs):
        length, failed = next(results)
        data = dict(completed=100 - failed, failed=failed, p99_ttft_ms=5, p99_tpot_ms=1)
        (tmp_path / f"context-length/bench-{length}.json").write_text(json.dumps(data))

    results = iter([(4096, 0), (8192, 99)])
    with (
        patch("subprocess.Popen") as server,
        patch.object(sweep, "urlopen") as health,
        patch("subprocess.run", side_effect=benchmark),
    ):
        server.return_value.poll.side_effect = [None, 0, None, 0]
        health.return_value.__enter__.return_value.status = 200
        assert sweep.main() == 0

    assert yaml.safe_load(config.read_text())["max-model-len"] == 4096
