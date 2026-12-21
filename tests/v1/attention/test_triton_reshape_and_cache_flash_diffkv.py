# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Slot-bounds tests for triton_reshape_and_cache_flash_diffkv."""

import os

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
    triton_reshape_and_cache_flash_diffkv,
)

NUM_BLOCKS = 4
BLOCK_SIZE = 2
NUM_HEADS = 2
HEAD_SIZE_K = 8
HEAD_SIZE_V = 8
CANARY = 777.0
PAD_BLOCKS = 8


def _device() -> torch.device:
    if os.environ.get("TRITON_INTERPRET") == "1":
        return torch.device("cpu")
    return torch.device(current_platform.device_type)


def _run(slots):
    device = _device()
    torch.manual_seed(0)
    key = torch.randn(2, NUM_HEADS, HEAD_SIZE_K, dtype=torch.float16, device=device)
    value = torch.randn(2, NUM_HEADS, HEAD_SIZE_V, dtype=torch.float16, device=device)

    width = NUM_HEADS * (HEAD_SIZE_K + HEAD_SIZE_V)
    pool_elems = NUM_BLOCKS * BLOCK_SIZE * width
    pad_elems = PAD_BLOCKS * BLOCK_SIZE * width
    backing = torch.zeros(pool_elems + pad_elems, dtype=torch.float16, device=device)
    backing[pool_elems:] = CANARY
    kv_cache = backing[:pool_elems].view(
        NUM_BLOCKS, BLOCK_SIZE, NUM_HEADS, HEAD_SIZE_K + HEAD_SIZE_V
    )

    triton_reshape_and_cache_flash_diffkv(
        key=key,
        value=value,
        kv_cache=kv_cache,
        slot_mapping=torch.tensor(slots, dtype=torch.int64, device=device),
        kv_cache_dtype="auto",
        k_scale=torch.tensor(1.0, dtype=torch.float32, device=device),
        v_scale=torch.tensor(1.0, dtype=torch.float32, device=device),
    )
    return key, value, kv_cache, backing, pool_elems


@pytest.mark.parametrize("slots", [[8, 9], [3, 8], [3, -1], [0, 16]])
def test_out_of_range_slot_does_not_write_past_pool(slots):
    key, value, kv_cache, backing, pool_elems = _run(slots)

    # No token may write past the pool into the canary blocks.
    assert (backing[pool_elems:] == CANARY).all()

    num_slots = NUM_BLOCKS * BLOCK_SIZE
    written = {slot for slot in slots if 0 <= slot < num_slots}
    for slot in range(num_slots):
        block, offset = divmod(slot, BLOCK_SIZE)
        if slot not in written:
            assert (kv_cache[block, offset] == 0).all()
    for token, slot in enumerate(slots):
        if slot in written:
            block, offset = divmod(slot, BLOCK_SIZE)
            assert torch.equal(kv_cache[block, offset, :, :HEAD_SIZE_K], key[token])
            assert torch.equal(kv_cache[block, offset, :, HEAD_SIZE_K:], value[token])
