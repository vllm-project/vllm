# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Startup checks of CacheConfig.kv_cache_host_pinned on an integrated GPU."""

from types import SimpleNamespace

import pytest

from vllm.config import KVTransferConfig
from vllm.v1.worker import gpu_worker


def _worker(monkeypatch, kv_transfer_config):
    monkeypatch.setattr(gpu_worker.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        gpu_worker.current_platform, "is_integrated_gpu", lambda *_: True
    )
    worker = object.__new__(gpu_worker.Worker)
    worker.local_rank = 0
    worker.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(enable_sleep_mode=False),
        kv_transfer_config=kv_transfer_config,
        attention_config=SimpleNamespace(hisparse_config=None),
    )
    return worker


def test_rejected_without_kv_connector(monkeypatch):
    worker = _worker(monkeypatch, None)
    with pytest.raises(ValueError, match="needs a KV connector"):
        worker._check_host_pinned_kv_cache()


def test_accepted_with_kv_connector(monkeypatch):
    cfg = KVTransferConfig(kv_connector="NixlConnector", kv_role="kv_both")
    _worker(monkeypatch, cfg)._check_host_pinned_kv_cache()
