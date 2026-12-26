# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the built-in SageMaker endpoint plugin."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from vllm.plugins.endpoint_plugins.interface import (
    BUILTIN_ENDPOINT_PLUGINS,
    load_builtin_endpoint_plugins,
)

from .sagemaker_app_probe import PACKAGE

PROBE = Path(__file__).with_name("sagemaker_app_probe.py")
MARKER = "imported"


def _probe(tmp_path: Path, *cli_args: str, env: dict[str, str] | None = None) -> dict:
    """Build the app in a fresh interpreter and return what the launch left."""
    (tmp_path / "model.py").write_text(
        "import pathlib\n"
        f"pathlib.Path({str(tmp_path / MARKER)!r}).touch()\n"
        "async def pre_process(request, call_next):\n"
        "    return await call_next(request)\n"
    )
    base_env = {
        k: v
        for k, v in os.environ.items()
        if k != "VLLM_PLUGINS" and not k.startswith(("SAGEMAKER_", "CUSTOM_"))
    }
    probe_env = base_env | {
        "SAGEMAKER_MODEL_PATH": str(tmp_path),
        "CUSTOM_PRE_PROCESS": "model:pre_process",
    }
    result = subprocess.run(
        [sys.executable, str(PROBE), *cli_args],
        env=probe_env | (env or {}),
        capture_output=True,
        text=True,
    )
    lines = result.stdout.strip().splitlines()
    if result.returncode != 0 or not lines:
        pytest.fail(f"SageMaker probe failed:\n{result.stdout}\n{result.stderr}")
    return json.loads(lines[-1])


def _sagemaker_middleware(probe: dict) -> list[str]:
    return [mw for mw in probe["middleware"] if mw.startswith(PACKAGE)]


@pytest.mark.parametrize(
    ("disabled", "expected_names"),
    [
        (None, ["sagemaker"]),
        ([], ["sagemaker"]),
        (["sagemaker"], []),
        ([" sagemaker , all "], []),
        (["all"], []),
    ],
)
def test_load_builtin_endpoint_plugins_disable_matrix(
    disabled: list[str] | None, expected_names: list[str]
):
    plugins = load_builtin_endpoint_plugins(("generate",), disabled_plugins=disabled)
    assert [p.name for p in plugins] == expected_names


@pytest.mark.parametrize(
    ("disabled", "match"),
    [
        (["other"], "unknown built-in endpoint plugin"),
        ([""], "must not contain empty plugin names"),
        ([" "], "must not contain empty plugin names"),
        (["sagemaker,"], "must not contain empty plugin names"),
    ],
)
def test_load_builtin_endpoint_plugins_rejects_invalid_values(
    disabled: list[str], match: str
):
    with pytest.raises(ValueError, match=match):
        load_builtin_endpoint_plugins(("generate",), disabled_plugins=disabled)


def test_load_builtin_endpoint_plugins_fails_loudly_on_import_error(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setitem(
        BUILTIN_ENDPOINT_PLUGINS,
        "sagemaker",
        "vllm.entrypoints.serve.sagemaker._nonexistent_module:Plugin",
    )
    with pytest.raises(ModuleNotFoundError):
        load_builtin_endpoint_plugins(("generate",))


@pytest.mark.parametrize(
    ("disable_arg", "runtime_lora"), [("sagemaker", True), ("all", False)]
)
def test_sagemaker_plugin_is_not_imported_when_disabled(
    tmp_path: Path, disable_arg: str, runtime_lora: bool
):
    """Disabling the built-in plugin skips importing both the plugin module
    and `model_hosting_container_standards`, even with runtime LoRA enabled."""
    probe = _probe(
        tmp_path,
        "--disable-endpoint-plugins",
        disable_arg,
        env={"VLLM_ALLOW_RUNTIME_LORA_UPDATING": "1" if runtime_lora else "0"},
    )

    assert probe["loaded"] == []
    assert probe["sagemaker_modules"] == []
    assert probe["plugins"] == []
    assert _sagemaker_middleware(probe) == []
    assert not (tmp_path / MARKER).exists()
    assert not {"/ping", "/invocations", "/adapters"} & set(probe["paths"])
    if runtime_lora:
        assert {"/v1/load_lora_adapter", "/v1/unload_lora_adapter"} <= set(
            probe["paths"]
        )


def test_sagemaker_plugin_runs_by_default(tmp_path: Path):
    """Positive control: without `--disable-endpoint-plugins`, the built-in
    SageMaker plugin runs by default."""
    probe = _probe(tmp_path, env={"VLLM_ALLOW_RUNTIME_LORA_UPDATING": "1"})

    assert "sagemaker" in probe["plugins"]
    assert probe["loaded"]
    assert _sagemaker_middleware(probe)
    assert (tmp_path / MARKER).exists()
    assert "/ping" in probe["paths"]
    assert "/invocations" in probe["paths"]
    assert "/adapters" in probe["paths"]
    assert "/v1/load_lora_adapter" in probe["paths"]
