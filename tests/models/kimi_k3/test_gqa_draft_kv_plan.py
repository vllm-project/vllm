# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-K3.1's KV cache plan with a sliding-window GQA draft (Qwen3 DSpark) on
block-outermost DSA rows: with `enable_kv_slot_packing` the draft's blocks are
cut to the prefix-cache hit unit and packed as slots of the rows."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from tests.models.kimi_k3.test_dense_draft import (
    INDEX_BYTES,
    K31_DSA_LAYERS,
    K31_PACKED_TEXT_CONFIG,
    MLA_BYTES,
    _kda_state,
)
from tests.v1.core.utils import full_layer, mamba_layer, sliding_window_layer
from vllm.models.kimi_k3.nvidia.gqa_draft import GQADraftKVCacheGrouping
from vllm.v1.core.kv_cache_planning import (
    _get_kv_cache_bytes_per_block,
    get_group_slot_bytes,
    get_kv_cache_config_from_groups,
    get_kv_cache_groups,
)
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import AttentionSpec, MLAAttentionSpec, SparseCacheRole
from vllm.v1.kv_cache_layout import KVCacheLayout

pytestmark = pytest.mark.cpu_test

BLOCK, HIT_UNIT, WINDOW, DRAFT_LAYERS = 1024, 128, 2048, 5


def _vllm_config(packing: bool, state_groups: int | None = None):
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLHNC,
            kv_cache_layout=KVCacheLayout.BLHNC.name,
            enable_kv_slot_packing=packing,
            prefix_match_unit=HIT_UNIT,
            packed_kv_state_groups=state_groups,
            prefix_cache_retention_interval=None,
            num_gpu_blocks_override=None,
        ),
        scheduler_config=SimpleNamespace(disable_hybrid_kv_cache_manager=False),
        attention_config=SimpleNamespace(hisparse_config=None),
    )


def _layers(
    tp: int = 8,
    num_spec: int = 5,
    draft_kv_heads: int = 2,
    block: int = BLOCK,
):
    def mla(head_size, dtype=torch.uint8, **kwargs):
        return MLAAttentionSpec(
            block_size=block,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=head_size,
            dtype=dtype,
            **kwargs,
        )

    kda = _kda_state(tp, num_spec)
    specs = {}
    for i in K31_DSA_LAYERS:
        specs[f"model.layers.{i}.self_attn"] = full_layer(
            mla(576, cache_dtype_str="fp8_ds_mla", state_content_bytes=MLA_BYTES)
        )
        specs[f"model.layers.{i}.indexer"] = full_layer(
            mla(INDEX_BYTES, cache_role=SparseCacheRole.INDEXER)
        )
    for i in K31_PACKED_TEXT_CONFIG.linear_attn_config["kda_layers"]:
        specs[f"model.layers.{i}.kda"] = mamba_layer(replace(kda, block_size=block))
    for i in range(DRAFT_LAYERS):
        specs[f"draft.layers.{i}.self_attn"] = sliding_window_layer(
            AttentionSpec(
                block_size=block,
                num_kv_heads=draft_kv_heads,
                head_size=64,
                dtype=torch.bfloat16,
            ),
            sliding_window=WINDOW,
        )
    return specs


def _draft_group(groups):
    (group,) = [g for g in groups if g.layer_names[0].startswith("draft.")]
    return group


def test_unpacked_by_default():
    layers = _layers()
    groups = GQADraftKVCacheGrouping.get_kv_cache_groups(
        _vllm_config(packing=False), layers
    )
    assert groups == get_kv_cache_groups(_vllm_config(packing=False), layers)
    assert all(g.blocks_per_pool_block == 1 for g in groups)


def test_draft_blocks_are_hit_unit_slots_of_the_rows():
    vllm_config = _vllm_config(packing=True)
    groups = GQADraftKVCacheGrouping.get_kv_cache_groups(vllm_config, _layers())
    draft = _draft_group(groups)
    assert len(draft.layer_names) == DRAFT_LAYERS
    assert draft.block_size == HIT_UNIT
    # FlashAttention's 256-key tiles at head_dim 64: one more block kept below
    # the window.
    assert draft.manager_config.params.sliding_window == WINDOW + 256 - HIT_UNIT
    row_bytes = _get_kv_cache_bytes_per_block(
        [g for g in groups if g is not draft], KVCacheLayout.BLHNC
    )
    slots = draft.blocks_per_pool_block
    assert slots > 1
    assert slots * get_group_slot_bytes(draft) <= row_bytes
    assert all(g.blocks_per_pool_block == 1 for g in groups if g is not draft)
    # The draft no longer sizes the row.
    assert _get_kv_cache_bytes_per_block(groups, KVCacheLayout.BLHNC) == row_bytes

    num_blocks = 8
    config = get_kv_cache_config_from_groups(vllm_config, groups, num_blocks)
    draft_tensors = [
        t for t in config.kv_cache_tensors if t.layers[0].startswith("draft.")
    ]
    assert draft_tensors
    for tensor in draft_tensors:
        assert config.num_blocks_of(tensor) == num_blocks * slots
        assert tensor.block_stride == row_bytes // slots


def test_fixed_state_group_count():
    """`packed_kv_state_groups` fixes the KDA group count (P/D pairing across
    TP); fewer than the row fits is refused."""
    layers = _layers()
    groups = GQADraftKVCacheGrouping.get_kv_cache_groups(
        _vllm_config(packing=True), layers
    )
    num_kda = sum(issubclass(g.manager_cls, MambaManager) for g in groups)
    fixed = GQADraftKVCacheGrouping.get_kv_cache_groups(
        _vllm_config(packing=True, state_groups=num_kda + 1), layers
    )
    assert sum(issubclass(g.manager_cls, MambaManager) for g in fixed) == num_kda + 1
    if num_kda > 1:
        with pytest.raises(ValueError, match="packed_kv_state_groups"):
            GQADraftKVCacheGrouping.get_kv_cache_groups(
                _vllm_config(packing=True, state_groups=num_kda - 1), layers
            )
