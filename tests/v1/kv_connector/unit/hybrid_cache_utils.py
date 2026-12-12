# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch

from tests.v1.core.utils import new_kv_cache_group
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig


def hybrid_cache_config(
    num_blocks, *, extra_retained_tokens=0, storage_retention_tokens=0, replay=False
):
    groups = []
    for i, (size, window) in enumerate(
        ((64, 128), (64, 128), (256, 0), (8, 128), (4, 8))
    ):
        spec = AttentionSpec(
            block_size=size, num_kv_heads=1, head_size=8, dtype=torch.float32
        )
        policy = (
            SlidingWindowManager.layer_config(
                spec,
                sliding_window=window,
                extra_retained_tokens=extra_retained_tokens,
                storage_retention_tokens=storage_retention_tokens,
                bounded_replay=replay and i < 2,
                rebuilt_by_replay=replay and i > 2,
            )
            if window
            else spec
        )
        groups.append(new_kv_cache_group([f"layer{i}"], policy))
    return KVCacheConfig(
        num_blocks,
        [],
        groups,
        hash_block_size=256 if replay else 4,
        cache_hit_alignment_tokens=256,
        prefix_cache_retention_interval=0,
    )
