# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Planning a KV cache group packed as slots of block-outermost pool blocks
(`KVCacheGroup.blocks_per_pool_block`)."""

from types import SimpleNamespace

import pytest
import torch

from tests.v1.core.utils import full_layer, new_kv_cache_group, sliding_window_layer
from vllm.v1.core import kv_cache_planning
from vllm.v1.core.kv_cache_planning import (
    SLOT_STRIDE_ALIGNMENT,
    _get_kv_cache_bytes_per_block,
    get_group_slot_alignment,
    get_group_slot_bytes,
    get_slots_per_pool_block,
)
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout

pytestmark = pytest.mark.cpu_test

ROW_BLOCK, SLOT_BLOCK = 64, 16


def _vllm_config(layout: KVCacheLayout = KVCacheLayout.BLHNC):
    return SimpleNamespace(
        attention_config=SimpleNamespace(hisparse_config=None),
        cache_config=SimpleNamespace(
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=None,
            kv_cache_layout=layout.name,
            get_resolved_kv_cache_layout=lambda: layout,
        ),
    )


def _spec(block_size: int, num_kv_heads: int = 1) -> AttentionSpec:
    return AttentionSpec(
        block_size=block_size,
        num_kv_heads=num_kv_heads,
        head_size=64,
        dtype=torch.bfloat16,
    )


def _groups(slots: int):
    # One 64-token target page of 32 KiB per pool block; 4 KiB draft pages.
    target = new_kv_cache_group(["t.0"], full_layer(_spec(ROW_BLOCK, num_kv_heads=2)))
    draft = new_kv_cache_group(
        ["d.0"],
        sliding_window_layer(_spec(SLOT_BLOCK), sliding_window=32),
        blocks_per_pool_block=slots,
    )
    return target, draft


@pytest.mark.parametrize(
    ("slot_bytes", "pool_block_bytes", "expected"),
    [
        (128, 1024, 8),
        (100, 1024, 8),  # 128-byte aligned slots
        (300, 1024, 2),
        (600, 1024, 1),  # fewer than two fit
        (4096, 3 * 4096, 3),
    ],
)
def test_slots_per_pool_block(slot_bytes, pool_block_bytes, expected):
    assert (
        get_slots_per_pool_block(slot_bytes, pool_block_bytes, SLOT_STRIDE_ALIGNMENT)
        == expected
    )


def test_slot_groups_do_not_size_the_pool_block():
    target, draft = _groups(slots=4)
    layout = KVCacheLayout.BLHNC
    assert _get_kv_cache_bytes_per_block(
        [target, draft], layout
    ) == _get_kv_cache_bytes_per_block([target], layout)


def test_slot_group_tensors_tile_each_pool_block():
    target, draft = _groups(slots=1)
    pool_block_bytes = _get_kv_cache_bytes_per_block([target], KVCacheLayout.BLHNC)
    slots = get_slots_per_pool_block(
        get_group_slot_bytes(draft), pool_block_bytes, get_group_slot_alignment(draft)
    )
    assert slots == pool_block_bytes // get_group_slot_bytes(draft) == 8
    draft.blocks_per_pool_block = slots
    num_blocks = 10
    config = kv_cache_planning.get_kv_cache_config_from_groups(
        _vllm_config(), [target, draft], num_blocks
    )
    target_tensor, draft_tensor = config.kv_cache_tensors
    assert target_tensor.blocks_per_pool_block == 1
    assert config.num_blocks_of(target_tensor) == num_blocks
    assert target_tensor.block_stride == pool_block_bytes
    # Slot j of the draft lives at j * row / S, inside pool block j // S.
    assert draft_tensor.blocks_per_pool_block == slots
    assert config.num_blocks_of(draft_tensor) == num_blocks * slots
    assert draft_tensor.block_stride == pool_block_bytes // slots
    assert draft_tensor.size == target_tensor.size == num_blocks * pool_block_bytes
    # The slot count follows the pool when it shrinks (measured sizing, an
    # extensible KV cache committing fewer blocks).
    config.num_blocks = 6
    assert config.num_blocks_of(draft_tensor) == 6 * slots


def test_slots_need_a_block_outermost_layout():
    target, draft = _groups(slots=8)
    with pytest.raises(ValueError, match="cannot express|do not tile"):
        kv_cache_planning.get_kv_cache_config_from_groups(
            _vllm_config(KVCacheLayout.LBHNC), [target, draft], 10
        )


def test_too_many_slots_are_refused():
    target, draft = _groups(slots=16)
    with pytest.raises(ValueError, match="do not tile"):
        kv_cache_planning.get_kv_cache_config_from_groups(
            _vllm_config(), [target, draft], 10
        )


def test_pool_blocks_per_request_count_slots_per_pool_block():
    target, draft = _groups(slots=8)
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(max_model_len=1024),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
        max_in_flight_tokens=256,
    )
    num_slots = draft.max_allocated_blocks_per_request(vllm_config)
    assert draft.max_allocated_pool_blocks_per_request(vllm_config) == -(
        -num_slots // 8
    )
    assert target.max_allocated_pool_blocks_per_request(
        vllm_config
    ) == target.max_allocated_blocks_per_request(vllm_config)
