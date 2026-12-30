# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import socket
from threading import Thread
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn

from tests.config_utils import create_test_vllm_config
from vllm.config import LoadConfig
from vllm.model_executor.model_loader import ipc_weight_cache_loader as ipc
from vllm.preload import daemon, protocol


@pytest.fixture
def disk_fallback(tmp_path, monkeypatch):
    config = create_test_vllm_config()
    loader = ipc.IpcWeightCacheLoader(
        LoadConfig(
            load_format="ipc_cache",
            model_loader_extra_config={"socket_path": str(tmp_path / "vault.sock")},
        )
    )
    monkeypatch.setattr(protocol, "check_ipc_platform_support", lambda: None)
    monkeypatch.setattr(ipc, "get_current_device_uuid", lambda: "GPU-test")
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)
    model = nn.Module()
    with patch.object(ipc.DefaultModelLoader, "load_model", return_value=model):
        yield loader, config, model


def test_stale_socket_skips_materialization(disk_fallback):
    loader, config, model = disk_fallback
    with socket.socket(socket.AF_UNIX) as sock:
        sock.bind(loader.socket_path)

    with patch.object(
        daemon, "_materialize_for_vault", wraps=daemon._materialize_for_vault
    ) as materialize:
        assert loader.load_model(config, config.model_config) is model
        assert materialize.call_count == 0


def test_empty_vault_receives_disk_weights(disk_fallback):
    loader, config, model = disk_fallback
    with daemon.WeightVault(socket_path=loader.socket_path) as vault:
        thread = Thread(target=vault.serve_forever)
        thread.start()
        try:
            assert loader.load_model(config, config.model_config) is model
            entry = vault.entries[("GPU-test", loader.role)]
            assert entry.cache_key == ipc.build_weight_cache_key(
                config, config.model_config
            )
        finally:
            vault.stop()
            thread.join()
