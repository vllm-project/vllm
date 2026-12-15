# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from tests.v1.core.test_prefix_caching import make_request
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import init_none_hash


def test_unpin_survives_hash_eviction_until_physical_reuse():
    init_none_hash(sha256)
    pool = BlockPool(3, True, 4, blocks_per_slab=(2, 1))
    request = make_request("reader", list(range(5)), 4, sha256)
    block, sibling = pool.get_new_blocks(2)
    pool.cache_full_blocks(request, [block], 0, 1, 4, 0)
    reused = []

    def on_reuse(old):
        reused.append(old.key)

    pool.unpin_blocks([block], on_reuse)
    pool.touch([block])
    pool.unpin_blocks([block], on_reuse)
    pool.evict_blocks({block.key})
    assert pool.get_cached_block(request.block_hashes[0], [0]) is None
    pool.free_blocks([sibling])
    assert pool.get_new_blocks(1, 1)[0].block_id == 2
    assert reused == []
    assert pool.get_new_blocks(1, 1)[0].block_id == 1
    assert reused == [(0, 2)]


def test_cascade_preserves_idle_slab_order():
    init_none_hash(sha256)
    pool = BlockPool(4, True, 4, blocks_per_slab=(1, 2))
    pool.track_prefixes([0], [1])
    request = make_request("prefix", list(range(4)), 4, sha256)
    (head,) = pool.get_new_blocks(1)
    state, sibling, *newer = pool.get_new_blocks(4, 1)
    pool.cache_full_blocks(request, [head], 0, 1, 4, 0)
    pool.cache_checkpoint(request, state, 4, 1, 4)
    pool.free_blocks([state])
    pool.unpin_blocks([sibling, *newer], lambda old: None)

    pool.evict_blocks([head.key])
    assert pool.get_cached_block(request.block_hashes[0], [1]) is None
    assert pool.get_new_blocks(1, 1)[0].key == state.key


def test_reserved_slab_forces_reuse_of_held_slot():
    pool = BlockPool(3, True, 4, blocks_per_slab=(2, 1))
    left, right = pool.get_new_blocks(2)
    assert (left.block_id, right.block_id) == (2, 3)
    reused = []
    pool.unpin_blocks([left], lambda old: reused.append(old.key))
    pool.set_slab_budget([0, 1])
    assert pool.get_new_blocks(1)[0].block_id == 2
    assert reused == [(0, 2)]
    assert pool.get_new_blocks(1, 1)[0].key == (1, 2)


def test_reset_notifies_all_readers_once():
    pool = BlockPool(2, True, 4)
    blocks = pool.get_new_blocks(1)
    pool.touch(blocks)
    reused = []
    pool.unpin_blocks(blocks, lambda old: reused.append(old.key))
    pool.unpin_blocks(blocks, lambda old: reused.append(old.key))
    assert pool.reset_prefix_cache()
    pool.get_new_blocks(1)
    assert reused == [(0, 1), (0, 1)]
