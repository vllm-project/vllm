# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Registry of V2 connectors.

Selected when `kv_transfer_config.kv_connector_api_version = 2`; resolves
capabilities, config validation, stats, Prometheus metrics, scheduler stores,
and worker classes by `kv_connector` name.
"""

import importlib
from typing import TYPE_CHECKING, Any, NamedTuple

from vllm.distributed.kv_transfer.kv_connector.v2.base import (
    KVConnectorCapabilities,
    KVConnectorWorker,
    KVStoreConnector,
)

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig, VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.metrics import (
        KVConnectorPromMetrics,
        KVConnectorStats,
    )
    from vllm.v1.kv_cache_interface import KVCacheConfig


class _Entry(NamedTuple):
    config_module: str
    scheduler_module: str
    scheduler_class: str
    worker_module: str
    worker_class: str
    capabilities_fn: str
    validate_fn: str | None = None
    stats_module: str | None = None
    stats_class: str | None = None
    prom_module: str | None = None
    prom_class: str | None = None


_REGISTRY: dict[str, _Entry] = {
    "OffloadingConnector": _Entry(
        config_module="vllm.distributed.kv_transfer.kv_connector.v2.offloading.config",
        scheduler_module=(
            "vllm.distributed.kv_transfer.kv_connector.v2.offloading.scheduler"
        ),
        scheduler_class="OffloadingStoreConnector",
        worker_module="vllm.distributed.kv_transfer.kv_connector.v2.offloading.worker",
        worker_class="OffloadingConnectorWorker",
        capabilities_fn="offloading_capabilities",
        validate_fn="validate_offloading_config",
        stats_module="vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics",
        stats_class="OffloadingConnectorStats",
        prom_module="vllm.distributed.kv_transfer.kv_connector.v1.offloading.metrics",
        prom_class="OffloadPromMetrics",
    ),
}


def _entry(kv_transfer_config: "KVTransferConfig") -> tuple[str, _Entry]:
    assert kv_transfer_config.uses_api_v2
    name = kv_transfer_config.kv_connector
    assert name is not None
    if name not in _REGISTRY:
        raise ValueError(
            f"KV connector {name!r} has no V2 implementation "
            f"(available: {sorted(_REGISTRY)})"
        )
    return name, _REGISTRY[name]


def get_capabilities(
    kv_transfer_config: "KVTransferConfig",
    vllm_config: "VllmConfig | None" = None,
) -> KVConnectorCapabilities:
    _, entry = _entry(kv_transfer_config)
    fn = getattr(importlib.import_module(entry.config_module), entry.capabilities_fn)
    return fn(kv_transfer_config, vllm_config)


def build_kv_connector_stats(
    kv_transfer_config: "KVTransferConfig",
    data: dict[str, Any],
) -> "KVConnectorStats | None":
    _, entry = _entry(kv_transfer_config)
    if entry.stats_module is None or entry.stats_class is None:
        return None
    cls = getattr(importlib.import_module(entry.stats_module), entry.stats_class)
    return cls(data=data)


def build_prom_metrics(
    vllm_config: "VllmConfig",
    metric_types: dict[type, type],
    labelnames: list[str],
    per_engine_labelvalues: dict[int, list[object]],
) -> "KVConnectorPromMetrics | None":
    kv_transfer_config = vllm_config.kv_transfer_config
    assert kv_transfer_config is not None
    _, entry = _entry(kv_transfer_config)
    if entry.prom_module is None or entry.prom_class is None:
        return None
    cls = getattr(importlib.import_module(entry.prom_module), entry.prom_class)
    return cls(vllm_config, metric_types, labelnames, per_engine_labelvalues)


def validate_config(vllm_config: "VllmConfig") -> None:
    """Validate config-known KV connector API V2 restrictions before weight
    loading and KV cache allocation."""
    kv_transfer_config = vllm_config.kv_transfer_config
    assert kv_transfer_config is not None
    _, entry = _entry(kv_transfer_config)
    parallel = vllm_config.parallel_config
    if parallel.data_parallel_size > 1:
        raise ValueError("KV connector API V2 does not support data parallelism yet")
    if (
        parallel.distributed_executor_backend == "external_launcher"
        and parallel.world_size > 1
    ):
        raise ValueError(
            "KV connector API V2 does not support multi-rank external_launcher yet"
        )
    if kv_transfer_config.enable_kv_checksum:
        raise ValueError("KV connector API V2 does not support KV checksums yet")
    if (
        vllm_config.model_config is not None
        and vllm_config.model_config.is_encoder_decoder
    ):
        raise ValueError(
            "Encoder-decoder models are not currently supported with KV connectors"
        )
    if entry.validate_fn is not None:
        fn = getattr(importlib.import_module(entry.config_module), entry.validate_fn)
        fn(vllm_config)


def create_stores(
    vllm_config: "VllmConfig",
    kv_cache_config: "KVCacheConfig",
) -> dict[str, KVStoreConnector]:
    validate_config(vllm_config)
    kv_transfer_config = vllm_config.kv_transfer_config
    assert kv_transfer_config is not None
    name, entry = _entry(kv_transfer_config)
    cls = getattr(
        importlib.import_module(entry.scheduler_module), entry.scheduler_class
    )
    return {name: cls(name, vllm_config, kv_cache_config)}


def worker_classes(
    vllm_config: "VllmConfig",
) -> dict[str, type[KVConnectorWorker]]:
    kv_transfer_config = vllm_config.kv_transfer_config
    assert kv_transfer_config is not None
    name, entry = _entry(kv_transfer_config)
    cls = getattr(importlib.import_module(entry.worker_module), entry.worker_class)
    return {name: cls}
