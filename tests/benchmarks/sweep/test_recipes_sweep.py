# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import subprocess
import sys
from pathlib import Path

import pytest

RECIPES_DIR = Path(__file__).resolve().parents[3] / "tools/recipes"


@pytest.mark.skip_global_cleanup
def test_token_budgets_cover_max_model_len_without_chunked_prefill(tmp_path):
    """Budgets below max_model_len make the server refuse to start in this mode."""
    max_model_len = 32768
    recipe = {
        "hardware": "xeon6",
        "argv": [
            *("vllm", "serve", "Qwen/Qwen3-0.6B"),
            *("--max-model-len", str(max_model_len)),
            "--no-enable-chunked-prefill",
        ],
    }
    (tmp_path / "recipe.json").write_text(json.dumps(recipe))
    (tmp_path / "concurrency.json").write_text(
        json.dumps({"recommended": {"max_concurrency": 16}})
    )
    workload = ["--input-tokens", "1024", "--output-tokens", "128"]

    def run(script, *args):
        subprocess.run(
            [sys.executable, RECIPES_DIR / script, *args, *workload],
            cwd=tmp_path,
            check=True,
        )

    run(
        "recipe_json_to_vllm_config.py",
        "recipe.json",
        *("--concurrency", "16"),
        "--generate-scheduler-sweep",
    )
    run(
        "sweep/scheduler_sweep_prepare.py",
        *("--config", "config.yml"),
        *("--concurrency-recommendation", "concurrency.json"),
        *("--output-config", "prepared.yml"),
        *("--serve-params", "prepared.json"),
        *("--bench-params", "bench.json"),
    )

    for path in ("sweep/serve_params.json", "prepared.json"):
        budgets = [
            params["max_num_batched_tokens"]
            for params in json.loads((tmp_path / path).read_text())
            if "max_num_batched_tokens" in params
        ]
        assert budgets
        assert min(budgets) >= max_model_len
