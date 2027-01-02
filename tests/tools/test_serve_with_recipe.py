# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skip_global_cleanup
def test_launcher_uses_generated_files(tmp_path, monkeypatch):
    launcher = (
        Path(__file__).resolve().parents[2] / "tools/recipes/serve_with_recipe.sh"
    )
    (tmp_path / "recipe.json").write_text(
        '{"argv":["vllm","serve","fresh"],"env":{"RECIPE_TEST":"fresh"}}'
    )
    (tmp_path / "config.yml").write_text("model: stale\n")
    (tmp_path / "env.sh").write_text("export RECIPE_TEST=stale\n")
    vllm = tmp_path / "vllm"
    vllm.write_text('#!/bin/sh\necho "$RECIPE_TEST"\ncat "$3"\n')
    vllm.chmod(0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")

    output = subprocess.check_output(
        [launcher, "recipe.json", "--config-out", "new config.yml", "--env-out=new.sh"],
        cwd=tmp_path,
        text=True,
    )
    assert "\nfresh\n" in output
    assert "model: fresh" in output
