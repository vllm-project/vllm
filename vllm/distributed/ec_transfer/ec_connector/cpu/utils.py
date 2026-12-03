# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Supporting utilities for the ECCPUConnector scheduler."""

import msgspec
import numpy as np

from vllm.logger import init_logger

# (host, port) pair identifying a remote peer's ZMQ side-channel endpoint.
PeerAddr = tuple[str, int]

logger = init_logger(__name__)


# Msgpack (de)serialization for the list-of-(addr, size, device_id)
# descriptor form that NIXL's `get_xfer_descs` expects.
_MemDescList = list[tuple[int, int, int]]

_mem_desc_encoder = msgspec.msgpack.Encoder()
_mem_desc_decoder = msgspec.msgpack.Decoder(_MemDescList)


def serialize_mem_descriptor(descs: _MemDescList) -> bytes:
    return _mem_desc_encoder.encode(descs)


def deserialize_mem_descriptor(payload: bytes) -> _MemDescList:
    return _mem_desc_decoder.decode(payload)


# (base_ptr, num_blocks, block_size_bytes, device_id) of a contiguous region of
# equal blocks. `build_block_descs(*layout)` expands it to the per-block list,
# so a peer can rebuild that list from 4 ints instead of receiving 14 bytes per
# block (about 235 MB for a 64 GiB region).
RegionLayout = tuple[int, int, int, int]

_layout_decoder = msgspec.msgpack.Decoder(RegionLayout)


def serialize_region_layout(layout: RegionLayout) -> bytes:
    return _mem_desc_encoder.encode(layout)


def deserialize_region_layout(payload: bytes) -> RegionLayout:
    return _layout_decoder.decode(payload)


def build_block_descs(
    base_ptr: int,
    num_blocks: int,
    block_size_bytes: int,
    device_id: int = 0,
) -> _MemDescList:
    """Per-block `(addr, size, device_id)` tuples for an `ECSharedRegion`.

    Handed to `nixl.get_xfer_descs` to build a dlist where descriptor `i`
    addresses block `i` in the mmap. This makes a WRITE to block indices
    `[i1, i2, ...]` a simple `make_prepped_xfer(..., [i1, i2])` on both
    ends — no per-request address math.
    """
    return [
        (base_ptr + i * block_size_bytes, block_size_bytes, device_id)
        for i in range(num_blocks)
    ]


def build_block_descs_array(
    base_ptr: int,
    num_blocks: int,
    block_size_bytes: int,
    device_id: int = 0,
) -> np.ndarray:
    """Nx3 `(addr, size, device_id)` array form of `build_block_descs`.

    `nixl.get_xfer_descs` accepts this array directly, so the N-entry
    descriptor list for a large EC region can be built vectorized instead of
    as a Python tuple list on the scheduler thread.
    """
    idx = np.arange(num_blocks, dtype=np.uint64)
    return np.stack(
        [
            np.uint64(base_ptr) + idx * np.uint64(block_size_bytes),
            np.full(num_blocks, block_size_bytes, dtype=np.uint64),
            np.full(num_blocks, device_id, dtype=np.uint64),
        ],
        axis=1,
    )
