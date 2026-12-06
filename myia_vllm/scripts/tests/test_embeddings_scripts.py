"""Tests for the embeddings exploitation scripts ported from jsboige/Embeddings.

They run under PowerShell only: the four scripts must parse, and the execution
folder must come from EMBEDDINGS_ROOT (the fork is not the execution folder).
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

EMBEDDINGS = Path(__file__).resolve().parents[1] / "embeddings"
SCRIPTS = ("embeddings-utils.ps1", "embeddings-service.ps1", "embeddings-monitor.ps1",
           "embeddings-test.ps1")
PWSH = shutil.which("pwsh") or shutil.which("powershell")

pytestmark = pytest.mark.skipif(
    PWSH is None or not sys.platform.startswith("win"), reason="needs PowerShell on Windows")


def run_ps(command, env=None):
    return subprocess.run([PWSH, "-NoProfile", "-Command", command], capture_output=True,
                          text=True, env=env, timeout=120)


def test_the_four_scripts_parse():
    for name in SCRIPTS:
        result = run_ps(
            "$e=$null;$t=$null;[void][System.Management.Automation.Language.Parser]"
            f"::ParseFile('{EMBEDDINGS / name}',[ref]$t,[ref]$e);$e.Count")

        assert result.stdout.strip() == "0", name


def load_config_from(probe, env):
    probe.write_text(
        f". '{EMBEDDINGS / 'embeddings-utils.ps1'}'\n"
        "$c = Load-Config\n"
        "'root=' + $SCRIPT:ExecRoot + ' port=' + $c.Port + ' key=' + $c.QdrantApiKey\n",
        encoding="utf-8")

    return run_ps(f"& '{probe}'", env).stdout


def test_execution_folder_and_keys_come_from_the_environment(tmp_path):
    (tmp_path / ".env").write_text("PORT=9111\nQDRANT_API_KEY=from-the-env\n", encoding="utf-8")
    env = dict(os.environ, EMBEDDINGS_ROOT=str(tmp_path))

    assert f"root={tmp_path} port=9111 key=from-the-env" in load_config_from(
        tmp_path / "probe.ps1", env)


def test_without_the_variable_the_root_is_the_scripts_folder_and_the_key_default_is_empty(tmp_path):
    (tmp_path / "root").mkdir()
    (tmp_path / "root" / ".env").write_text("QDRANT_API_KEY=must-not-be-read\n", encoding="utf-8")
    env = {k: v for k, v in os.environ.items() if k != "EMBEDDINGS_ROOT"}

    out = load_config_from(tmp_path / "probe.ps1", env)

    assert out.strip().splitlines()[-1] == f"root={EMBEDDINGS.parent} port=8004 key="
