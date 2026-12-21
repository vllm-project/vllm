# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from vllm.utils.network_utils import make_zmq_path

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# Scheduler and Worker must agree on when a remote reservation becomes stale.
_RESERVATION_TTL_SECONDS = 300


def _positive_int(name: str, value: object) -> int:
    message = f"ECMooncakeConnector requires {name} to be a positive integer."
    if isinstance(value, bool):
        raise ValueError(message)
    if isinstance(value, int):
        result = value
    elif isinstance(value, float) and math.isfinite(value) and value.is_integer():
        result = int(value)
    elif isinstance(value, str):
        try:
            result = int(value)
        except ValueError as error:
            raise ValueError(message) from error
    else:
        raise ValueError(message)
    if result <= 0:
        raise ValueError(f"ECMooncakeConnector requires {name} > 0.")
    return result


def _positive_float(name: str, value: object) -> float:
    message = f"ECMooncakeConnector requires {name} > 0."
    if isinstance(value, bool):
        raise ValueError(message)
    try:
        result = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as error:
        raise ValueError(message) from error
    if not math.isfinite(result) or result <= 0:
        raise ValueError(message)
    return result


@dataclass(frozen=True, slots=True)
class MooncakeECConfig:
    """Validated settings shared by the Scheduler and Worker roles.

    `control_port` is the first TP-shard port after the DP offset;
    `control_addr` targets that shard, which advertises the full topology.
    `control_host` is the address this instance both advertises and binds,
    so reaching a Consumer means being routed to it rather than finding it on
    every interface.
    """

    is_producer: bool
    is_consumer: bool
    protocol: str
    buffer_device: str
    control_host: str
    control_port: int
    control_addr: str
    control_timeout_ms: int
    push_wait_timeout_s: float
    pool_size: int
    cross_encoder_cache: bool = False
    store_max_pending_items: int | None = None
    store_max_pending_bytes: int = 2 * 1024**3
    store_put_workers: int = 1
    store_max_put_pool_bytes: int | None = None
    store_read_buffer_bytes: int = 128 * 1024**2
    store_prefetch: bool = False
    """Read embeddings ahead into a temporary local CPU buffer."""
    store_prefetch_buffer_bytes: int = 0
    store_prefetch_workers: int = 4

    @classmethod
    def from_vllm_config(cls, vllm_config: VllmConfig) -> MooncakeECConfig:
        parallel_config = vllm_config.parallel_config
        ec_config = vllm_config.ec_transfer_config
        assert ec_config is not None

        if ec_config.is_ec_producer:
            if parallel_config.tensor_parallel_size > 1:
                raise ValueError(
                    "ECMooncakeConnector producers require tensor_parallel_size=1."
                )
            if parallel_config.pipeline_parallel_size > 1:
                raise ValueError(
                    "ECMooncakeConnector producers do not support pipeline parallelism."
                )
            if parallel_config.data_parallel_size > 1:
                raise ValueError(
                    "ECMooncakeConnector producers require data_parallel_size=1."
                )

        registered_buffer_size = _positive_int(
            "ec_buffer_size", ec_config.ec_buffer_size
        )
        get = ec_config.get_from_extra_config
        shared_reuse = get("cross_encoder_cache", False)
        if not isinstance(shared_reuse, bool):
            raise ValueError("cross_encoder_cache must be a boolean")
        legacy_pool = get("store_read_buffer_bytes", None)
        shared_pool = get(
            "store_cpu_buffer_bytes",
            legacy_pool if legacy_pool is not None else 128 * 1024**2,
        )
        if (
            legacy_pool is not None
            and get("store_cpu_buffer_bytes", None) is not None
            and legacy_pool != shared_pool
        ):
            raise ValueError(
                "store_cpu_buffer_bytes conflicts with store_read_buffer_bytes alias"
            )
        read_buffer_bytes = _positive_int("store_cpu_buffer_bytes", shared_pool)
        for obsolete in (
            "store_lookup_prefetch",
            "store_lookup_prefetch_ttl_s",
            "store_cpu_prefetch_bytes",
        ):
            if get(obsolete, None) is not None:
                raise ValueError(
                    f"{obsolete} was replaced by store_prefetch and "
                    "store_prefetch_buffer_bytes"
                )
        if get("store_prefetch_backend", "memfd") != "memfd":
            raise ValueError("Only memfd payload prefetch is supported")
        prefetch = get("store_prefetch", False)
        if not isinstance(prefetch, bool):
            raise ValueError("store_prefetch must be a boolean")
        if prefetch and not shared_reuse:
            raise ValueError("store_prefetch requires cross_encoder_cache")
        prefetch_buffer_bytes = get(
            "store_prefetch_buffer_bytes", read_buffer_bytes // 2 if prefetch else 0
        )
        if (
            type(prefetch_buffer_bytes) is not int
            or prefetch_buffer_bytes < 0
            or prefetch_buffer_bytes >= read_buffer_bytes
            or (prefetch and prefetch_buffer_bytes == 0)
        ):
            raise ValueError("store_prefetch_buffer_bytes must fit inside read buffer")
        if shared_reuse:
            if not ec_config.is_encode_only:
                raise ValueError(
                    "cross_encoder_cache requires an Encoder-only producer"
                )
            if vllm_config.lora_config is not None:
                raise ValueError("cross_encoder_cache does not support LoRA")
            mm_config = vllm_config.model_config.multimodal_config
            if mm_config is not None and mm_config.mm_processor_cache_gb == 0:
                raise ValueError(
                    "cross_encoder_cache requires mm_processor_cache_gb > 0 "
                    "to preserve content identifiers across Encoders and restarts"
                )
        control_port = int(ec_config.ec_port) + (
            parallel_config.data_parallel_index * parallel_config.tensor_parallel_size
        )
        highest_port = control_port + parallel_config.tensor_parallel_size - 1
        if not 1 <= control_port <= highest_port <= 65535:
            raise ValueError("ECMooncakeConnector ec_port must be in 1..65535.")

        return cls(
            is_producer=ec_config.is_ec_producer,
            is_consumer=ec_config.is_ec_consumer,
            protocol=str(get("mooncake_protocol", "rdma")),
            buffer_device=str(ec_config.ec_buffer_device or "cuda").lower(),
            control_host=str(ec_config.ec_ip),
            control_port=control_port,
            control_addr=make_zmq_path("tcp", ec_config.ec_ip, control_port),
            control_timeout_ms=max(
                1,
                math.ceil(
                    _positive_float("control_timeout_s", get("control_timeout_s", 30))
                    * 1000
                ),
            ),
            push_wait_timeout_s=_positive_float(
                "push_wait_timeout_s", get("push_wait_timeout_s", 60)
            ),
            pool_size=registered_buffer_size,
            cross_encoder_cache=shared_reuse,
            store_max_pending_items=(
                _positive_int(
                    "store_max_pending_items", get("store_max_pending_items", None)
                )
                if get("store_max_pending_items", None) is not None
                else None
            ),
            store_max_pending_bytes=_positive_int(
                "store_max_pending_bytes", get("store_max_pending_bytes", 2 * 1024**3)
            ),
            store_max_put_pool_bytes=(
                _positive_int(
                    "store_max_put_pool_bytes", get("store_max_put_pool_bytes", None)
                )
                if get("store_max_put_pool_bytes", None) is not None
                else None
            ),
            store_put_workers=_positive_int(
                "store_put_workers", get("store_put_workers", 1)
            ),
            store_prefetch_workers=_positive_int(
                "store_prefetch_workers", get("store_prefetch_workers", 4)
            ),
            store_prefetch=prefetch,
            store_prefetch_buffer_bytes=prefetch_buffer_bytes,
            store_read_buffer_bytes=read_buffer_bytes,
        )
