# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Slot-bounds and stride tests for triton_reshape_and_cache_flash."""

import os

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
    triton_reshape_and_cache_flash,
)

NUM_BLOCKS = 4
BLOCK_SIZE = 4
NUM_HEADS = 2
HEAD_SIZE = 16
NUM_SLOTS = NUM_BLOCKS * BLOCK_SIZE
ROW = NUM_HEADS * HEAD_SIZE
PAD_ROWS = 4
CANARY = 777.0


def _device() -> torch.device:
    if os.environ.get("TRITON_INTERPRET") == "1":
        return torch.device("cpu")
    return torch.device(current_platform.device_type)


def _randn(num_tokens, num_heads=NUM_HEADS, head_size=HEAD_SIZE, device=None):
    return torch.randn(
        num_tokens, num_heads, head_size, dtype=torch.float16, device=device
    )


def _run(slots, key=None, value=None):
    device = _device()
    torch.manual_seed(0)
    if key is None:
        key = _randn(len(slots), device=device)
    if value is None:
        value = _randn(len(slots), device=device)

    pool_elems = NUM_SLOTS * ROW
    pad_elems = PAD_ROWS * ROW
    key_parent = torch.zeros(
        pool_elems + pad_elems, dtype=torch.float16, device=device
    )
    val_parent = torch.zeros(
        pool_elems + pad_elems, dtype=torch.float16, device=device
    )
    key_parent[pool_elems:] = CANARY
    val_parent[pool_elems:] = CANARY
    key_cache = key_parent[:pool_elems].view(
        NUM_BLOCKS, BLOCK_SIZE, NUM_HEADS, HEAD_SIZE
    )
    value_cache = val_parent[:pool_elems].view(
        NUM_BLOCKS, BLOCK_SIZE, NUM_HEADS, HEAD_SIZE
    )

    if isinstance(slots, torch.Tensor):
        slot_mapping = slots.to(device)
    else:
        slot_mapping = torch.tensor(slots, dtype=torch.int64, device=device)

    triton_reshape_and_cache_flash(
        key=key,
        value=value,
        key_cache=key_cache,
        value_cache=value_cache,
        slot_mapping=slot_mapping,
        kv_cache_dtype="auto",
        k_scale=torch.tensor(1.0, dtype=torch.float32, device=device),
        v_scale=torch.tensor(1.0, dtype=torch.float32, device=device),
    )
    return key, value, key_cache, value_cache, key_parent, val_parent, pool_elems


@pytest.mark.parametrize(
    "slots",
    [
        [0, 5, NUM_SLOTS],
        [NUM_SLOTS, NUM_SLOTS + 1],
        [3, -1, NUM_SLOTS + 5],
    ],
)
def test_out_of_range_slot_does_not_write_past_pool(slots):
    key, value, key_cache, value_cache, key_parent, val_parent, pool = _run(slots)

    assert (key_parent[pool:] == CANARY).all()
    assert (val_parent[pool:] == CANARY).all()

    written = {slot for slot in slots if 0 <= slot < NUM_SLOTS}
    for slot in range(NUM_SLOTS):
        block, offset = divmod(slot, BLOCK_SIZE)
        if slot not in written:
            assert (key_cache[block, offset] == 0).all()
            assert (value_cache[block, offset] == 0).all()
    for token, slot in enumerate(slots):
        if 0 <= slot < NUM_SLOTS:
            block, offset = divmod(slot, BLOCK_SIZE)
            assert torch.equal(key_cache[block, offset], key[token])
            assert torch.equal(value_cache[block, offset], value[token])


def test_strided_slot_mapping_matches_contiguous():
    device = _device()
    slots = [0, 5, 10, 15]
    contiguous_sm = torch.tensor(slots, dtype=torch.int64, device=device)

    _, _, kc_ref, vc_ref, _, _, _ = _run(contiguous_sm)

    wide = torch.zeros(len(slots) * 2, dtype=torch.int64, device=device)
    wide[::2] = contiguous_sm
    strided_sm = wide[::2]
    assert strided_sm.stride(0) == 2

    _, _, kc, vc, key_parent, val_parent, pool = _run(strided_sm)

    assert torch.equal(kc, kc_ref)
    assert torch.equal(vc, vc_ref)
    assert (key_parent[pool:] == CANARY).all()
    assert (val_parent[pool:] == CANARY).all()


@pytest.mark.parametrize("gap_dim", ["head", "dim"])
def test_strided_key_value_matches_contiguous(gap_dim):
    device = _device()
    slots = [0, 5, 10, 15]
    sm = torch.tensor(slots, dtype=torch.int64, device=device)
    torch.manual_seed(0)
    num_tokens = len(slots)
    key = _randn(num_tokens, device=device)
    value = _randn(num_tokens, device=device)

    _, _, kc_ref, vc_ref, _, _, _ = _run(sm, key=key, value=value)

    if gap_dim == "head":
        kbase = _randn(num_tokens, 2 * NUM_HEADS, device=device)
        vbase = _randn(num_tokens, 2 * NUM_HEADS, device=device)
        kbase[:, ::2, :] = key
        vbase[:, ::2, :] = value
        kview, vview = kbase[:, ::2, :], vbase[:, ::2, :]
    else:
        shape = (num_tokens, NUM_HEADS, HEAD_SIZE, 2)
        kbase = torch.randn(*shape, dtype=torch.float16, device=device)
        vbase = torch.randn(*shape, dtype=torch.float16, device=device)
        kbase[..., 0] = key
        vbase[..., 0] = value
        kview, vview = kbase[..., 0], vbase[..., 0]

    assert not kview.is_contiguous()
    assert not vview.is_contiguous()

    _, _, kc, vc, key_parent, val_parent, pool = _run(sm, key=kview, value=vview)

    assert torch.equal(kc, kc_ref)
    assert torch.equal(vc, vc_ref)
    assert (key_parent[pool:] == CANARY).all()
    assert (val_parent[pool:] == CANARY).all()


def test_head_major_layout_slot_bounds():
    device = _device()
    torch.manual_seed(0)
    slots = [0, 5, NUM_SLOTS]
    sm = torch.tensor(slots, dtype=torch.int64, device=device)
    num_tokens = len(slots)
    key = _randn(num_tokens, device=device)
    value = _randn(num_tokens, device=device)

    pack = 8
    key_block = NUM_HEADS * (HEAD_SIZE // pack) * BLOCK_SIZE * pack
    val_block = NUM_HEADS * HEAD_SIZE * BLOCK_SIZE
    key_pool = NUM_BLOCKS * key_block
    val_pool = NUM_BLOCKS * val_block
    key_parent = torch.zeros(
        key_pool + PAD_ROWS * key_block, dtype=torch.float16, device=device
    )
    val_parent = torch.zeros(
        val_pool + PAD_ROWS * val_block, dtype=torch.float16, device=device
    )
    key_parent[key_pool:] = CANARY
    val_parent[val_pool:] = CANARY
    key_cache = key_parent[:key_pool].view(
        NUM_BLOCKS, NUM_HEADS, HEAD_SIZE // pack, BLOCK_SIZE, pack
    )
    value_cache = val_parent[:val_pool].view(
        NUM_BLOCKS, NUM_HEADS, HEAD_SIZE, BLOCK_SIZE
    )

    triton_reshape_and_cache_flash(
        key=key,
        value=value,
        key_cache=key_cache,
        value_cache=value_cache,
        slot_mapping=sm,
        kv_cache_dtype="auto",
        k_scale=torch.tensor(1.0, dtype=torch.float32, device=device),
        v_scale=torch.tensor(1.0, dtype=torch.float32, device=device),
    )

    assert (key_parent[key_pool:] == CANARY).all()
    assert (val_parent[val_pool:] == CANARY).all()
    written = {slot for slot in slots if slot < NUM_SLOTS}
    for slot in range(NUM_SLOTS):
        block, offset = divmod(slot, BLOCK_SIZE)
        if slot not in written:
            assert (key_cache[block, :, :, offset, :] == 0).all()
            assert (value_cache[block, :, :, offset] == 0).all()
    for token, slot in enumerate(slots):
        if slot in written:
            block, offset = divmod(slot, BLOCK_SIZE)
            expected_key = key[token].view(NUM_HEADS, HEAD_SIZE // pack, pack)
            assert torch.equal(key_cache[block, :, :, offset, :], expected_key)
            assert torch.equal(value_cache[block, :, :, offset], value[token])
