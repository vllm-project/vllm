# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Producer saves must survive requests that have no disagg handoff spec."""

import importlib.util
import logging
import sys
import types
from unittest.mock import MagicMock

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector import v1
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.lmcache_connector import (
    LMCacheConnectorV1,
)

from .utils import create_vllm_config, make_kv_cache_config

_PKG = f"{v1.__name__}.lmcache_integration"


class _Config:
    chunk_size = 4
    enable_async_loading = enable_blending = use_layerwise = False
    save_unfull_chunk = True
    save_decode_cache = False

    @classmethod
    def from_env(cls):
        return cls()


@pytest.fixture
def adapter(monkeypatch):
    """Use the native adapter with an in-memory LMCache service."""

    def module(name, **attrs):
        mod = types.ModuleType(name)
        vars(mod).update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    utils = module(
        "lmcache.utils",
        _lmcache_nvtx_annotate=lambda fn: fn,
        get_version=lambda: "test",
    )
    module("lmcache", utils=utils)
    module("lmcache.config", LMCacheEngineMetadata=MagicMock)
    module("lmcache.logging", init_logger=logging.getLogger)
    module("lmcache.observability", LMCStatsMonitor=MagicMock())
    module(
        "lmcache.v1.cache_engine",
        LMCacheEngine=MagicMock,
        LMCacheEngineBuilder=MagicMock(),
    )
    module("lmcache.v1.compute.blend", LMCBlenderBuilder=MagicMock)
    module(
        "lmcache.v1.config",
        LMCacheEngineConfig=_Config,
        _validate_and_set_config_value=MagicMock(),
    )
    module(
        "lmcache.v1.gpu_connector",
        VLLMBufferLayerwiseGPUConnector=MagicMock,
        VLLMPagedMemGPUConnectorV2=MagicMock,
        VLLMPagedMemLayerwiseGPUConnector=MagicMock,
    )
    module("lmcache.v1.internal_api_server.api_server", InternalAPIServer=MagicMock())
    module("lmcache.v1.lookup_client", LookupClientFactory=MagicMock())
    module(
        "lmcache.v1.lookup_client.lmcache_async_lookup_client",
        LMCacheAsyncLookupServer=MagicMock,
    )
    module("lmcache.v1.offload_server.zmq_server", ZMQOffloadServer=MagicMock())
    module(
        "lmcache.v1.plugin.runtime_plugin_launcher", RuntimePluginLauncher=MagicMock()
    )
    monkeypatch.delenv("LMCACHE_CONFIG_FILE", raising=False)
    spec = importlib.util.find_spec(_PKG)
    assert spec is not None
    package = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, _PKG, package)
    monkeypatch.setattr(v1, "lmcache_integration", package, raising=False)
    for name in ("utils", "vllm_v1_adapter"):
        monkeypatch.delitem(sys.modules, f"{_PKG}.{name}", raising=False)
    try:
        adapter = importlib.import_module(f"{_PKG}.vllm_v1_adapter")
        monkeypatch.setattr(adapter, "get_tensor_model_parallel_rank", lambda: 0)
        yield adapter
    finally:
        for name in ("utils", "vllm_v1_adapter"):
            sys.modules.pop(f"{_PKG}.{name}", None)


@pytest.fixture
def cpu_tensors(monkeypatch):
    monkeypatch.setattr(torch.Tensor, "cuda", lambda self, *args, **kwargs: self)


def _request(adapter, *, can_save: bool, disagg_spec, skip_leading_tokens: int):
    token_ids = list(range(8))
    return adapter.ReqMeta(
        req_id="req-1",
        token_ids=token_ids,
        slot_mapping=torch.arange(len(token_ids)),
        is_last_prefill=True,
        save_spec=adapter.SaveSpec(skip_leading_tokens, can_save),
        disagg_spec=disagg_spec,
    )


def _wait_for_save(adapter, request):
    config = create_vllm_config(
        kv_connector="LMCacheConnectorV1",
        kv_role="kv_producer",
        kv_connector_extra_config={"use_native": True},
    )
    connector = LMCacheConnectorV1(
        config, KVConnectorRole.WORKER, make_kv_cache_config(block_size=16)
    )
    connector.register_kv_caches({"layer0": torch.zeros(1)})
    metadata = adapter.LMCacheConnectorMetadata()
    metadata.add_request(request)
    connector.bind_connector_metadata(metadata)
    connector.wait_for_save()
    return adapter.LMCacheEngineBuilder.get.return_value


def test_producer_without_disagg_spec_stores_locally(adapter, cpu_tensors):
    """An ordinary producer request is stored locally and does not abort."""
    engine = _wait_for_save(
        adapter,
        _request(
            adapter,
            can_save=True,
            disagg_spec=None,
            skip_leading_tokens=0,
        ),
    )

    engine.store.assert_called_once()
    assert engine.store.call_args.kwargs["transfer_spec"] is None
    assert engine.store.call_args.kwargs["offset"] == 0


def test_producer_without_disagg_spec_skips_when_save_disabled(adapter, cpu_tensors):
    """A producer request with no handoff spec still honors can_save=False."""
    engine = _wait_for_save(
        adapter,
        _request(
            adapter,
            can_save=False,
            disagg_spec=None,
            skip_leading_tokens=0,
        ),
    )

    engine.store.assert_not_called()


def test_producer_with_disagg_spec_caps_already_transferred_tokens(
    adapter, cpu_tensors
):
    """A real handoff still limits the save to tokens not yet transferred."""
    spec = adapter.DisaggSpec(
        req_id="remote-1",
        receiver_id="host1",
        receiver_host="host",
        receiver_init_port=1,
        receiver_alloc_port=2,
        num_transferred_tokens=5,
    )
    engine = _wait_for_save(
        adapter,
        _request(adapter, can_save=True, disagg_spec=spec, skip_leading_tokens=8),
    )

    engine.store.assert_called_once()
    assert engine.store.call_args.kwargs["transfer_spec"] is spec
    # min(8, 5) aligned down to chunk size 4.
    assert engine.store.call_args.kwargs["offset"] == 4
