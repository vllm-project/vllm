# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the built-in SageMaker endpoint plugin and `--disable-endpoint-plugins`."""

import json
import os
import subprocess
import sys
from http import HTTPStatus
from pathlib import Path

import pytest
import requests

from tests.utils import RemoteOpenAIServer
from vllm.entrypoints.serve.sagemaker.plugin import SageMakerEndpointPlugin
from vllm.plugins.endpoint_plugins.interface import (
    BUILTIN_ENDPOINT_PLUGINS,
    EndpointPlugin,
    SupportsConfigureApp,
    load_builtin_endpoint_plugins,
)

from .conftest import MODEL_NAME_SMOLLM
from .sagemaker_app_probe import PACKAGE

DISABLED = [["--disable-endpoint-plugins", "sagemaker"]]
PROBE = Path(__file__).with_name("sagemaker_app_probe.py")
MARKER = "imported"


def _probe(tmp_path: Path, *cli_args: str, env: dict[str, str] | None = None) -> dict:
    """Build the app in a fresh interpreter and return what the launch left."""
    (tmp_path / "model.py").write_text(
        "import pathlib\n"
        f"pathlib.Path({str(tmp_path / MARKER)!r}).touch()\n"
        "\n"
        "\n"
        "async def pre_process(request, call_next):\n"
        "    return await call_next(request)\n"
    )
    probe_env = os.environ | {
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
    return [
        middleware
        for middleware in probe["middleware"]
        if middleware.startswith(PACKAGE)
    ]


def test_sagemaker_plugin_satisfies_protocol():
    plugin = SageMakerEndpointPlugin()
    assert isinstance(plugin, EndpointPlugin)
    assert isinstance(plugin, SupportsConfigureApp)
    assert plugin.name == "sagemaker"
    assert plugin.required_tasks is None


@pytest.mark.parametrize(
    ("disabled", "expected_names"),
    [
        (None, ["sagemaker"]),
        ([], ["sagemaker"]),
        (["sagemaker"], []),
        ([" sagemaker "], []),
        (["sagemaker", "sagemaker"], []),
        (["sagemaker, all"], []),
        ([" sagemaker , all "], []),
        (["all"], []),
    ],
)
def test_load_builtin_endpoint_plugins_disable_matrix(
    disabled: list[str] | None, expected_names: list[str]
):
    plugins = load_builtin_endpoint_plugins(("generate",), disabled_plugins=disabled)
    assert [p.name for p in plugins] == expected_names


@pytest.mark.parametrize("disabled", [["other"], ["other, sagemaker"]])
def test_load_builtin_endpoint_plugins_rejects_unknown_name(disabled: list[str]):
    with pytest.raises(ValueError, match="unknown built-in endpoint plugin"):
        load_builtin_endpoint_plugins(("generate",), disabled_plugins=disabled)


@pytest.mark.parametrize(
    "disabled",
    [
        [""],
        [" "],
        [",,"],
        ["sagemaker,"],
        [",sagemaker"],
        ["sagemaker,,all"],
        ["sagemaker", ""],
    ],
)
def test_load_builtin_endpoint_plugins_rejects_empty_values(disabled: list[str]):
    with pytest.raises(ValueError, match="must not contain empty plugin names"):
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


@pytest.mark.parametrize("disable_arg", ["sagemaker", "all"])
@pytest.mark.parametrize(
    "runtime_lora_updating", [False, True], ids=["no-lora", "runtime-lora"]
)
def test_sagemaker_plugin_is_not_imported_when_disabled(
    tmp_path: Path, disable_arg: str, runtime_lora_updating: bool
):
    """Disabling the built-in plugin skips importing both the plugin module
    and `model_hosting_container_standards`, even with runtime LoRA enabled."""
    probe = _probe(
        tmp_path,
        "--disable-endpoint-plugins",
        disable_arg,
        env={"VLLM_ALLOW_RUNTIME_LORA_UPDATING": "1" if runtime_lora_updating else "0"},
    )

    assert probe["loaded"] == []
    assert probe["sagemaker_modules"] == []
    assert probe["plugins"] == []
    assert _sagemaker_middleware(probe) == []
    assert not (tmp_path / MARKER).exists()
    assert "/ping" not in probe["paths"]
    assert "/invocations" not in probe["paths"]
    assert "/adapters" not in probe["paths"]
    if runtime_lora_updating:
        assert "/v1/load_lora_adapter" in probe["paths"]
        assert "/v1/unload_lora_adapter" in probe["paths"]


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


@pytest.mark.parametrize("basic_server_with_lora", DISABLED, indirect=True)
def test_sagemaker_routes_are_not_registered(
    basic_server_with_lora: RemoteOpenAIServer,
):
    server = basic_server_with_lora
    assert requests.get(server.url_for("health")).status_code == HTTPStatus.OK
    assert requests.get(server.url_for("ping")).status_code == HTTPStatus.NOT_FOUND
    assert (
        requests.post(
            server.url_for("invocations"),
            json={"model": MODEL_NAME_SMOLLM, "prompt": "Hello", "max_tokens": 1},
        ).status_code
        == HTTPStatus.NOT_FOUND
    )
    assert (
        requests.post(server.url_for("adapters"), json={}).status_code
        == HTTPStatus.NOT_FOUND
    )


@pytest.mark.parametrize("basic_server_with_lora", DISABLED, indirect=True)
def test_native_lora_adapter_endpoints_still_work(
    basic_server_with_lora: RemoteOpenAIServer,
    smollm2_lora_files,
):
    """Runtime LoRA updating keeps working without the SageMaker plugin."""
    server = basic_server_with_lora
    adapter_name = "smollm2-native-lora"
    load_response = requests.post(
        server.url_for("v1/load_lora_adapter"),
        json={"lora_name": adapter_name, "lora_path": smollm2_lora_files},
    )
    assert load_response.status_code == HTTPStatus.OK
    unload_response = requests.post(
        server.url_for("v1/unload_lora_adapter"),
        json={"lora_name": adapter_name},
    )
    assert unload_response.status_code == HTTPStatus.OK
