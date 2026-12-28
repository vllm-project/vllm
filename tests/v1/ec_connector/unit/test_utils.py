# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for ECCPUConnector scheduler utilities."""

import msgspec
import numpy as np
import pytest

from vllm.distributed.ec_transfer.ec_connector.cpu.p2p.utils import (
    build_block_descs,
    build_block_descs_array,
    deserialize_mem_descriptor,
    serialize_mem_descriptor,
)

# ── build_block_descs ────────────────────────────────────────────────────────


@pytest.mark.parametrize("device_id,expected_dev", [(7, 7), (None, 0)])
def test_build_block_descs(device_id, expected_dev):
    kwargs = dict(base_ptr=1000, num_blocks=4, block_size_bytes=256)
    if device_id is not None:
        kwargs["device_id"] = device_id
    descs = build_block_descs(**kwargs)
    assert len(descs) == 4
    for i, (addr, size, dev) in enumerate(descs):
        assert addr == 1000 + i * 256
        assert size == 256
        assert dev == expected_dev


def test_build_block_descs_zero_blocks_returns_empty():
    assert build_block_descs(base_ptr=100, num_blocks=0, block_size_bytes=64) == []


@pytest.mark.parametrize(
    "base_ptr,num_blocks,block_size_bytes,device_id",
    [
        (0x7F00_0000_0000, 0, 4096, 0),
        (0x7F00_0000_0000, 1, 4096, 3),
        (0x7F00_0000_0000, 5, 4096, 3),
        (4096, 3, 64, 1),
        (2**64 - 200, 4, 32, 2),  # near the u64 ceiling: no truncation
    ],
)
def test_build_block_descs_array_matches_build_block_descs(
    base_ptr, num_blocks, block_size_bytes, device_id
):
    """The array form must address exactly the blocks the tuple form does."""
    expected = build_block_descs(base_ptr, num_blocks, block_size_bytes, device_id)
    actual = build_block_descs_array(base_ptr, num_blocks, block_size_bytes, device_id)
    assert actual.dtype == np.uint64
    assert actual.shape == (num_blocks, 3)
    assert actual.flags.c_contiguous
    assert actual.tolist() == [list(row) for row in expected]


# ── serialize / deserialize_mem_descriptor ───────────────────────────────────


def test_mem_descriptor_roundtrip():
    descs = [(100, 64, 0), (164, 64, 0), (228, 64, 1)]
    assert deserialize_mem_descriptor(serialize_mem_descriptor(descs)) == descs


@pytest.mark.parametrize(
    "bad_value",
    [
        [(1, 2)],  # 2-tuple instead of 3
        [("a", "b", "c")],  # strings, not ints
    ],
)
def test_mem_descriptor_rejects_malformed_payload(bad_value):
    """Malformed descriptor lists must fail to decode."""
    encoder = msgspec.msgpack.Encoder()
    bad_payload = encoder.encode(bad_value)
    with pytest.raises((msgspec.DecodeError, msgspec.ValidationError)):
        deserialize_mem_descriptor(bad_payload)
