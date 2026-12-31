# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

CONVERTER = (
    Path(__file__).resolve().parents[3] / "tools/recipes/recipe_json_to_vllm_config.py"
)


@pytest.mark.skip_global_cleanup
@pytest.mark.parametrize("sla_args", [[], ["--ttft-sla-ms", "1000"]])
def test_concurrency_runner_forwards_cli_args(tmp_path, sla_args):
    """Without forwarding, a --dry-run preview starts the real benchmark."""
    recipe = {"hardware": "xeon6", "argv": ["vllm", "serve", "Qwen/Qwen3-0.6B"]}
    (tmp_path / "recipe.json").write_text(json.dumps(recipe))
    subprocess.run(
        [
            *(sys.executable, CONVERTER, "recipe.json"),
            *("--concurrency", "16"),
            *("--input-tokens", "1024", "--output-tokens", "128"),
            *sla_args,
            "--generate-concurrency-sweep",
        ],
        cwd=tmp_path,
        check=True,
    )

    # The runner launches `vllm` or, with an SLA, `python3`; record the final call.
    calls = tmp_path / "calls"
    for name in ("vllm", "python3"):
        stub = tmp_path / "bin" / name
        stub.parent.mkdir(exist_ok=True)
        stub.write_text(f'#!/bin/sh\nprintf "%s\\n" "$@" > "{calls}"\n')
        stub.chmod(0o755)

    args = ["--dry-run", "--num-runs", "1"]
    subprocess.run(
        [tmp_path / "sweep/run_concurrency_sweep.sh", *args],
        env={**os.environ, "PATH": f"{tmp_path / 'bin'}:{os.environ['PATH']}"},
        check=True,
    )
    assert calls.read_text().splitlines()[-len(args) :] == args
