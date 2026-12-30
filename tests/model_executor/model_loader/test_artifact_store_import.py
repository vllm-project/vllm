# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib
import json
import subprocess
import sys
import textwrap
from types import ModuleType
from typing import Any

import pytest

pytestmark = pytest.mark.cpu_test


def _run_python(script: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.mark.parametrize(
    "module",
    [
        "vllm.preload.artifact_store",
        "vllm.model_executor.model_loader",
        "vllm.model_inspection",
    ],
)
def test_import_does_not_load_mooncake(module: str):
    result = _run_python(f"""
        import importlib
        import importlib.abc
        import sys

        class BlockMooncake(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "mooncake" or fullname.startswith("mooncake."):
                    raise AssertionError(f"unexpected Mooncake import: {{fullname}}")
                return None

        sys.meta_path.insert(0, BlockMooncake())
        importlib.import_module({module!r})
        assert not any(
            name == "mooncake" or name.startswith("mooncake.")
            for name in sys.modules
        )
        print("MOONCAKE_IMPORT_OK")
    """)
    assert result.returncode == 0, result.stderr
    assert "MOONCAKE_IMPORT_OK" in result.stdout


def test_mooncake_import_error_is_deferred_until_backend_construction():
    result = _run_python("""
        import importlib
        import importlib.abc
        import sys

        class MissingMooncake(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "mooncake" or fullname.startswith("mooncake."):
                    raise ModuleNotFoundError(
                        f"blocked optional dependency: {fullname}"
                    )
                return None

        sys.meta_path.insert(0, MissingMooncake())
        artifact_store = importlib.import_module("vllm.preload.artifact_store")
        print("ARTIFACT_STORE_IMPORT_OK", flush=True)
        try:
            artifact_store.MooncakeArtifactStore()
        except ModuleNotFoundError:
            print("MOONCAKE_ERROR_DEFERRED")
        else:
            raise AssertionError("constructing the backend did not require Mooncake")
    """)
    assert result.returncode == 0, result.stderr
    assert "ARTIFACT_STORE_IMPORT_OK" in result.stdout
    assert "MOONCAKE_ERROR_DEFERRED" in result.stdout


def test_mooncake_backend_uses_real_config_and_setup(tmp_path, monkeypatch):
    created = []

    class FakeMooncakeDistributedStore:
        def __init__(self):
            self.setup_calls = []
            created.append(self)

        def setup(self, *args, **kwargs):
            self.setup_calls.append((args, kwargs))
            return 0

    mooncake_module: Any = ModuleType("mooncake")
    store_module: Any = ModuleType("mooncake.store")
    mooncake_module.__path__ = []
    mooncake_module.store = store_module
    store_module.MooncakeDistributedStore = FakeMooncakeDistributedStore
    monkeypatch.setitem(sys.modules, "mooncake", mooncake_module)
    monkeypatch.setitem(sys.modules, "mooncake.store", store_module)

    config_path = tmp_path / "mooncake.json"
    config_path.write_text(
        json.dumps(
            {
                "metadata_server": "metadata",
                "master_server_address": "master",
                "protocol": "tcp",
                "device_name": "rdma0",
                "global_segment_size": 1024,
                "local_buffer_size": 2048,
                "tenant_id": "tenant",
            }
        )
    )
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("MOONCAKE_REQUESTER_LOCAL_HOSTNAME", "requester:12345")
    monkeypatch.delenv("MOONCAKE_MASTER", raising=False)
    monkeypatch.delenv("MOONCAKE_GLOBAL_SEGMENT_SIZE", raising=False)

    artifact_store = importlib.import_module("vllm.preload.artifact_store")
    monkeypatch.setattr(artifact_store, "get_ip", lambda: "192.0.2.1")
    store = artifact_store.MooncakeArtifactStore()

    assert isinstance(store, artifact_store.MooncakeArtifactStore)
    assert len(created) == 1
    assert created[0].setup_calls == [
        (
            (
                "requester:12345",
                "metadata",
                1024,
                2048,
                "tcp",
                "rdma0",
                "master",
            ),
            {"tenant_id": "tenant"},
        )
    ]
