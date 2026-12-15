# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest

from tests.v1.core.test_prefix_caching import make_kv_cache_config, make_request
from tests.v1.core.utils import (
    new_kv_cache_group,
    new_kv_cache_spec,
    new_sliding_window_layer,
    sliding_window_layer,
)
from vllm.distributed.kv_events import BlockStored
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import CircularBufferManager


@pytest.mark.parametrize("reverse", [False, True])
def test_admission_protects_other_group_minimum(reverse):
    init_none_hash(sha256)
    config = make_kv_cache_config(4, 4)
    config.kv_cache_groups[0].blocks_per_slab = 2
    config.kv_cache_groups.append(
        new_kv_cache_group(
            ["swa"], new_sliding_window_layer(sliding_window=8, block_size=4)
        )
    )
    if reverse:
        config.kv_cache_groups.reverse()
    manager = KVCacheManager(config, max_model_len=8, scheduler_block_size=4)
    first = make_request("first", list(range(4)), 4, sha256)
    second = make_request("second", list(range(4, 8)), 4, sha256)
    pool = manager.block_pool
    slot = pool.get_new_blocks(1, int(reverse))
    assert manager.allocate_slots(first, 4)
    pool.unpin_blocks(slot, lambda old: None)
    assert manager.allocate_slots(second, 4)
    assert manager.usage == 1


def test_insufficient_reclaim_defers_without_consuming_capacity():
    init_none_hash(sha256)
    config = make_kv_cache_config(4, 3)
    config.kv_cache_groups[0].blocks_per_slab = 2
    manager = KVCacheManager(config, max_model_len=16, scheduler_block_size=4)
    pool = manager.block_pool
    left, right = pool.get_new_blocks(2)

    def reclaim(request_id, deficit, available):
        pool.free_blocks([left])
        return True

    manager.reclaim_blocks = reclaim
    request = make_request("short", list(range(16)), 4, sha256)
    assert manager.allocate_slots(request, 16) is None
    pool.free_blocks([right])
    assert len(pool.get_new_blocks(4)) == 4


def test_allocation_clears_budget_on_exception():
    init_none_hash(sha256)
    manager = KVCacheManager(
        make_kv_cache_config(4, 3), max_model_len=4, scheduler_block_size=4
    )
    pool = manager.block_pool

    def fail_reuse(old):
        raise RuntimeError("reader failed")

    reader, held = pool.get_new_blocks(2)
    pool.unpin_blocks([reader], fail_reuse)
    request = make_request("reuse", list(range(4)), 4, sha256)
    with pytest.raises(RuntimeError, match="reader failed"):
        manager.allocate_slots(request, 4)
    pool.free_blocks([held])
    assert pool.get_new_blocks(1) == [held]


def test_scattered_prefix_shortens_to_feasible_boundary():
    init_none_hash(sha256)
    config = make_kv_cache_config(4, 3)
    config.kv_cache_groups[0].blocks_per_slab = 4
    config.kv_cache_groups.append(
        new_kv_cache_group(
            ["ring"],
            config.kv_cache_groups[0].kv_cache_specs["layer"],
            CircularBufferManager.config(),
        )
    )
    manager = KVCacheManager(config, max_model_len=16, scheduler_block_size=4)
    request = make_request("hit", list(range(16)), 4, sha256)
    pool = manager.block_pool
    assert manager.get_growth_blocks(1) == {0: 1}
    # Two hits in separate slabs leave no slab for the ring.
    blocks = pool.get_new_blocks(5)
    pool.cache_full_blocks(request, blocks[::4], 0, 2, 4, 0)
    pool.free_blocks(blocks)
    pool.new_step_starts()
    hits, tokens, _ = manager.get_computed_blocks(request)
    assert tokens == 4
    assert manager.allocate_slots(request, 4, tokens, hits)


def test_scattered_prefix_reserves_space_for_sliding_window_growth():
    init_none_hash(sha256)
    config = make_kv_cache_config(4, 6)
    config.kv_cache_groups[0].blocks_per_slab = 4
    config.kv_cache_groups.append(
        new_kv_cache_group(
            ["swa"], new_sliding_window_layer(sliding_window=4, block_size=4)
        )
    )
    manager = KVCacheManager(
        config, max_model_len=32, max_in_flight_tokens=4, scheduler_block_size=4
    )
    request = make_request("window", list(range(32)), 4, sha256)
    pool = manager.block_pool
    # Five full hits span three slabs. The window needs three of the five
    # usable slabs at peak, even though only its last hit is still readable.
    blocks = pool.get_new_blocks(9)
    pool.cache_full_blocks(request, blocks[::2], 0, 5, 4, 0)
    window = pool.get_new_blocks(2, 1)
    pool.cache_full_blocks(request, [pool.null_block] * 3 + window, 3, 5, 4, 1)
    pool.free_blocks(blocks + window)
    pool.new_step_starts()
    hits, tokens, _ = manager.get_computed_blocks(request)
    assert tokens == 16
    assert manager.allocate_slots(request, 4, tokens, hits, full_sequence_must_fit=True)


@pytest.mark.parametrize("max_model_len, expected_hit", [(20, 8), (16, 12)])
def test_scattered_prefix_with_lookahead(max_model_len, expected_hit):
    init_none_hash(sha256)
    config = make_kv_cache_config(4, 8)
    config.kv_cache_groups[0].blocks_per_slab = 4
    config.kv_cache_groups.append(
        new_kv_cache_group(["other"], new_kv_cache_spec(block_size=4))
    )
    manager = KVCacheManager(config, max_model_len, scheduler_block_size=4)
    request = make_request("hit", list(range(16)), 4, sha256)
    pool = manager.block_pool
    # Three scattered slabs leave four for the second group, but a writable
    # lookahead slot needs a fifth unless the prompt reaches max_model_len.
    packed = pool.get_new_blocks(9)
    other = pool.get_new_blocks(3, 1)
    pool.cache_full_blocks(request, packed[::4], 0, 3, 4, 0)
    pool.cache_full_blocks(request, other, 0, 3, 4, 1)
    pool.free_blocks(packed + other)
    manager.new_step_starts()
    hits, tokens, _ = manager.get_computed_blocks(request, num_lookahead_tokens=1)
    assert tokens == expected_hit
    assert manager.allocate_slots(
        request, 16 - tokens, tokens, hits, num_lookahead_tokens=1
    )


def test_full_events_skip_replay_placeholders():
    init_none_hash(sha256)
    config = make_kv_cache_config(16, 32)
    swa = sliding_window_layer(new_kv_cache_spec(block_size=4), 8, bounded_replay=True)
    config.kv_cache_groups.append(new_kv_cache_group(["swa"], swa))
    manager = KVCacheManager(config, 128, 16, enable_kv_cache_events=True)
    request = make_request("prime", list(range(65)), 16, sha256)
    assert manager.allocate_slots(request, 64)
    manager.free(request)
    manager.new_step_starts()
    manager.take_events()
    hit = make_request("hit", list(range(65)), 16, sha256)
    hit.kv_cache_report_mode = "full"
    _, tokens, _ = manager.get_computed_blocks(hit)
    assert tokens == 64
    (event,) = manager.take_events()
    assert isinstance(event, BlockStored)
    assert event.group_idx == 0 and event.token_ids == list(range(64))
