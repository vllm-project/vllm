# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Configuration, capabilities, and wire framing for V2 OffloadingConnector."""

from typing import TYPE_CHECKING

import msgspec

from vllm.config.kv_transfer import KVCacheAccess
from vllm.distributed.kv_transfer.kv_connector.v2.base import (
    KVConnectorCapabilities,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_offload.config import get_bool_option, get_int_option
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.factory import OffloadingSpecFactory

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig, VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig


class CPUEnd(msgspec.Struct, array_like=True, frozen=True):
    """The CPU end of a V2 offloading job."""

    op_id: int
    chunk_ids: list[int]


encode_cpu_end = msgspec.msgpack.Encoder().encode
decode_cpu_end = msgspec.msgpack.Decoder(CPUEnd).decode


def offloading_capabilities(  # unref: ignore[unused-function]
    kv_transfer_config: "KVTransferConfig",
    vllm_config: "VllmConfig | None" = None,
) -> KVConnectorCapabilities:
    extra = kv_transfer_config.kv_connector_extra_config
    spec_cls = OffloadingSpecFactory.get_spec_cls(extra)
    return KVConnectorCapabilities(
        kv_cache_access=KVCacheAccess[spec_cls.kv_cache_access(extra).name],
        supports_sleep_mode=False,
        requires_piecewise_for_cudagraph=False,
        supports_hma=False,
        required_kvcache_layout="LBHNC",
        only_restores_canonical_kv=True,
    )


def validate_offloading_config(
    vllm_config: "VllmConfig",
) -> None:
    """Validate config-known V2 OffloadingConnector restrictions early."""
    kv_transfer_config = vllm_config.kv_transfer_config
    assert kv_transfer_config is not None
    extra = kv_transfer_config.kv_connector_extra_config
    if get_bool_option(extra, "async_init", False):
        raise ValueError("KV connector API V2 OffloadingConnector rejects async_init")
    if get_int_option(extra, "sync_load_budget_bytes", 0):
        raise ValueError(
            "KV connector API V2 OffloadingConnector rejects sync_load_budget_bytes"
        )
    if (
        vllm_config.kv_events_config is not None
        and vllm_config.kv_events_config.enable_kv_cache_events
    ) or get_bool_option(extra, "self_describing_kv_events", False):
        raise ValueError(
            "KV connector API V2 OffloadingConnector does not support "
            "KV cache events yet"
        )
    spec_cls = OffloadingSpecFactory.get_spec_cls(extra)
    if spec_cls is not CPUOffloadingSpec:
        raise ValueError(
            "KV connector API V2 OffloadingConnector supports only CPUOffloadingSpec "
            f"(got {spec_cls.__name__})"
        )
    trigger = extra.get("store_trigger", "on_compute")
    if trigger != "on_compute":
        raise ValueError(
            "KV connector API V2 OffloadingConnector supports only "
            "store_trigger='on_compute'"
        )


def create_validated_cpu_spec(
    vllm_config: "VllmConfig",
    kv_cache_config: "KVCacheConfig",
) -> CPUOffloadingSpec:
    validate_offloading_config(vllm_config)
    if len(kv_cache_config.kv_cache_groups) != 1:
        raise ValueError(
            "KV connector API V2 OffloadingConnector does not support "
            "hybrid KV cache (HMA) yet"
        )
    only_group = kv_cache_config.kv_cache_groups[0]
    if only_group.manager_cls is not FullAttentionManager:
        raise ValueError(
            "KV connector API V2 OffloadingConnector supports only "
            f"FullAttentionManager groups (got {only_group.manager_cls.__name__})"
        )

    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
        build_offloading_config,
        validate_extra_config,
    )

    offload_config = build_offloading_config(vllm_config, kv_cache_config)
    validate_extra_config(offload_config)
    spec = OffloadingSpecFactory.create_spec(offload_config)
    # Exact type and `on_compute` trigger were already validated above.
    assert type(spec) is CPUOffloadingSpec
    if any(g.sliding_window_size_in_chunks is not None for g in spec.config.groups):
        raise ValueError(
            "KV connector API V2 OffloadingConnector does not support "
            "sliding-window KV cache groups yet"
        )
    return spec
