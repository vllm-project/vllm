# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for KV twin-group fast paths in KVCacheCoordinator."""

import torch

from vllm import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    SlidingWindowSpec,
)
from vllm.v1.request import Request


def _run_trace(disable_twins: bool):
    init_none_hash(sha256)
    block_size = 16
    config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                [f"full_{i}"],
                FullAttentionSpec(
                    block_size=block_size,
                    num_kv_heads=2,
                    head_size=64,
                    dtype=torch.bfloat16,
                ),
            )
            for i in range(3)
        ]
        + [
            KVCacheGroupSpec(
                [f"swa_{i}"],
                SlidingWindowSpec(
                    block_size=block_size,
                    num_kv_heads=2,
                    head_size=64,
                    dtype=torch.bfloat16,
                    sliding_window=block_size,
                ),
            )
            for i in range(2)
        ],
    )
    mgr = KVCacheManager(
        kv_cache_config=config,
        max_model_len=256,
        scheduler_block_size=block_size,
        hash_block_size=block_size,
        enable_caching=True,
    )
    if disable_twins:
        mgr.coordinator._twin_groups = None
    else:
        assert mgr.coordinator._twin_groups == ((0, (1, 2)), (3, (4,)))

    hasher = get_request_block_hasher(block_size, sha256)
    prompt = list(range(32))

    def _snapshot(req_ids: tuple[str, ...]):
        return (
            mgr.block_pool.get_num_free_blocks(),
            {
                rid: tuple(
                    [b.block_id for b in m.req_to_blocks.get(rid, ())]
                    for m in mgr.coordinator.single_type_managers
                )
                for rid in req_ids
            },
        )

    trace: list[object] = []
    mgr.new_step_starts()
    r1 = Request(
        "r1",
        list(prompt),
        SamplingParams(max_tokens=32),
        None,
        block_hasher=hasher,
    )
    computed, num_hit = mgr.get_computed_blocks(r1)[:2]
    assert num_hit == 0
    assert mgr.allocate_slots(r1, len(prompt), num_hit, computed) is not None
    r1.num_computed_tokens = len(prompt)
    trace.append(("prefill_r1", _snapshot(("r1",))))

    for step in range(20):
        mgr.new_step_starts()
        r1.append_output_token_ids(100 + step)
        assert mgr.allocate_slots(r1, 1) is not None
        r1.num_computed_tokens += 1
        trace.append((f"decode_r1_{step}", _snapshot(("r1",))))

    mgr.new_step_starts()
    r2 = Request(
        "r2",
        list(prompt) + [200, 201, 202, 203],
        SamplingParams(max_tokens=8),
        None,
        block_hasher=hasher,
    )
    computed2, num_hit2 = mgr.get_computed_blocks(r2)[:2]
    assert num_hit2 > 0
    assert (
        mgr.allocate_slots(r2, len(r2.prompt_token_ids) - num_hit2, num_hit2, computed2)
        is not None
    )
    r2.num_computed_tokens = len(r2.prompt_token_ids)
    trace.append(("prefill_r2_hit", num_hit2, _snapshot(("r1", "r2"))))

    mgr.free(r1)
    mgr.free(r2)
    trace.append(("after_free", _snapshot(("r1", "r2"))))
    return trace


def test_kv_twin_groups_matches_baseline():
    assert _run_trace(disable_twins=False) == _run_trace(disable_twins=True)
