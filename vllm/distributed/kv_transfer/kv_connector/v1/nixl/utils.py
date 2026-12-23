# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared constants, lazy imports and helpers for the NIXL connector."""

import contextlib
import ctypes
import functools
from collections.abc import Generator, Sequence
from typing import Any

import regex as re
import torch
import zmq

from vllm.platforms import current_platform
from vllm.utils.network_utils import make_zmq_socket
from vllm.v1.kv_cache_interface import (
    KVCacheGroup,
    KVCacheSpec,
    MLAAttentionSpec,
)

# CUdevice_attribute value (cuda.h).
_CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED = 128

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
    return type(group.distinct_specs[0])


def get_dcp_replicated_group_ids(groups: Sequence[KVCacheGroup]) -> set[int]:
    """MLA groups held whole on every DCP rank, e.g. a draft running at DCP=1
    under a DCP target."""
    return {
        i
        for i, group in enumerate(groups)
        if issubclass(get_representative_spec_type(group), MLAAttentionSpec)
        and not group.dcp_sharded
    }


# Trailing 8-hex randomization suffix appended by
# ``input_processor.assign_request_id`` as ``-{random_uuid():.8}``.
_RANDOM_SUFFIX_RE = re.compile(r"-[0-9a-f]{8}$", re.IGNORECASE)


def kv_lease_extension(kv_lease_duration: int) -> int:
    """Seconds a heartbeat extends a KV lease by (P's renewal and D's model)."""
    return kv_lease_duration * 2 // 3


def get_base_request_id(request_id: str) -> str:
    """Strip the per-request `-<8 hex>` randomization suffix, if present."""
    return _RANDOM_SUFFIX_RE.sub("", request_id)


@functools.cache
def fabric_handles_supported() -> bool:
    """Whether the current CUDA device can export cuMem allocations as fabric
    handles (multi-node NVLink, e.g. GB200/GB300 NVL72)."""
    if not current_platform.is_cuda():
        return False
    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
        value = ctypes.c_int(0)
        ret = libcuda.cuDeviceGetAttribute(
            ctypes.byref(value),
            _CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED,
            torch.accelerator.current_device_index(),
        )
    except OSError:
        return False
    return ret == 0 and value.value == 1
