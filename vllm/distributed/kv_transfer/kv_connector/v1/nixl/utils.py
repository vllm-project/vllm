# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared constants, lazy imports and helpers for the NIXL connector."""

import contextlib
from collections.abc import Generator, Sequence
from typing import Any

import zmq

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import TransferId
from vllm.platforms import current_platform
from vllm.utils.network_utils import make_zmq_socket
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheGroup,
    KVCacheSpec,
    MambaSpec,
    MLAAttentionSpec,
)

# Supported platforms and types of kv transfer buffer.
# {device: tuple of supported kv buffer types}
_NIXL_SUPPORTED_DEVICE = {
    "cuda": (
        "cuda",
        "cpu",
    ),
    "tpu": ("cpu",),
    "xpu": (
        "cpu",
        "xpu",
    ),
    "cpu": ("cpu",),
}
# support for oot platform by providing mapping in current_platform
_NIXL_SUPPORTED_DEVICE.update(current_platform.get_nixl_supported_devices())


# TODO: merge with vllm.utils.network_utils.zmq_socket_ctx
@contextlib.contextmanager
def zmq_ctx(socket_type: Any, addr: str) -> Generator[zmq.Socket]:
    """Context manager for a ZMQ socket."""
    if socket_type not in (zmq.ROUTER, zmq.REQ):
        raise ValueError(f"Unexpected socket type: {socket_type}")

    ctx: zmq.Context | None = None
    try:
        ctx = zmq.Context()  # type: ignore[attr-defined]
        yield make_zmq_socket(
            ctx=ctx, path=addr, socket_type=socket_type, bind=socket_type == zmq.ROUTER
        )
    finally:
        if ctx is not None:
            ctx.destroy(linger=0)


def get_representative_spec_type(group: KVCacheGroup) -> type[KVCacheSpec]:
    return type(next(iter(group.kv_cache_specs.values())))


def get_dcp_replicated_group_ids(groups: Sequence[KVCacheGroup]) -> set[int]:
    """MLA groups held whole on every DCP rank, e.g. a draft running at DCP=1
    under a DCP target."""
    return {
        i
        for i, group in enumerate(groups)
        if issubclass(get_representative_spec_type(group), MLAAttentionSpec)
        and not group.dcp_sharded
    }


def _is_attention_spec(spec_type: type[KVCacheSpec]) -> bool:
    return issubclass(spec_type, AttentionSpec)


def _is_ssm_spec(spec_type: type[KVCacheSpec]) -> bool:
    return issubclass(spec_type, MambaSpec)


def kv_lease_extension(kv_lease_duration: int) -> int:
    """Seconds a heartbeat extends a KV lease by (P's renewal and D's model)."""
    return kv_lease_duration * 2 // 3


def get_transfer_id(kv_transfer_params: dict[str, Any]) -> TransferId | None:
    """Id the router sets on the prefill and decode request of one dispatch."""
    transfer_id = kv_transfer_params.get("transfer_id")
    if isinstance(transfer_id, str) and transfer_id:
        return transfer_id
    return None


def get_cuda_gpu_uuids(device_id: int) -> tuple[list[str], list[str]]:
    import torch

    if not torch.cuda.is_available():
        return [], []
    visible = []
    for index in range(torch.accelerator.device_count()):
        uuid = getattr(torch.cuda.get_device_properties(index), "uuid", None)
        if uuid is None:
            return [], []
        visible.append(str(uuid))
    own = [visible[device_id]] if 0 <= device_id < len(visible) else []
    return own, visible
