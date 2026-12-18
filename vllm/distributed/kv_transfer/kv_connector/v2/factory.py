# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Registry of V2 connectors, selected with
`kv_transfer_config.kv_connector_api_version = 2` and the connector's usual
name in `kv_connector`."""

import importlib
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorBase_V1
    from vllm.distributed.kv_transfer.kv_connector.v2.base import KVConnectorWorker
    from vllm.v1.kv_cache_interface import KVCacheConfig


class _Entry(NamedTuple):
    module: str
    scheduler_class: str
    worker_class: str


_REGISTRY: dict[str, _Entry] = {
    "OffloadingConnector": _Entry(
        "vllm.distributed.kv_transfer.kv_connector.v2.offloading",
        "OffloadingConnectorScheduler",
        "OffloadingConnectorWorker",
    ),
}


def register_connector(
    name: str, module: str, scheduler_class: str, worker_class: str
) -> None:
    """Register a V2 connector, e.g. one defined outside vLLM."""
    if name in _REGISTRY:
        raise ValueError(f"V2 KV connector {name!r} is already registered")
    _REGISTRY[name] = _Entry(module, scheduler_class, worker_class)


def _entry(vllm_config: "VllmConfig") -> tuple[str, _Entry]:
    kv_transfer_config = vllm_config.kv_transfer_config
    assert kv_transfer_config is not None and kv_transfer_config.uses_api_v2
    name = kv_transfer_config.kv_connector
    assert name is not None
    if name not in _REGISTRY:
        raise ValueError(
            f"KV connector {name!r} has no V2 implementation "
            f"(available: {sorted(_REGISTRY)})"
        )
    return name, _REGISTRY[name]


def connector_name(vllm_config: "VllmConfig") -> str:
    return _entry(vllm_config)[0]


def create_scheduler(
    vllm_config: "VllmConfig", kv_cache_config: "KVCacheConfig"
) -> "KVConnectorBase_V1":
    """The scheduler half, a `KVConnectorScheduler` that also has the V1
    scheduler hooks the scheduler still calls for cache-hit decisions."""
    _, entry = _entry(vllm_config)
    cls = getattr(importlib.import_module(entry.module), entry.scheduler_class)
    return cls(vllm_config, kv_cache_config)


def worker_class(vllm_config: "VllmConfig") -> type["KVConnectorWorker"]:
    _, entry = _entry(vllm_config)
    return getattr(importlib.import_module(entry.module), entry.worker_class)
