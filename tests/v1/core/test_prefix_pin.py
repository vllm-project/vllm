# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""KVCacheManager.lookup_and_pin: pin a cached prefix by block hash."""

import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager, PrefixPinMiss
from vllm.v1.core.kv_cache_utils import (
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup
from vllm.v1.request import Request

from .utils import new_kv_cache_group, new_mla_spec, sliding_window_layer

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 16
NUM_BLOCKS = 11  # 10 usable: block 0 is the null block.


@pytest.fixture(autouse=True)
def _init_hash():
    init_none_hash(sha256)


def _full_spec() -> AttentionSpec:
    return AttentionSpec(
        block_size=BLOCK_SIZE, num_kv_heads=1, head_size=1, dtype=torch.float32
    )


def make_manager(
    groups: list[KVCacheGroup] | None = None,
    enable_caching: bool = True,
) -> KVCacheManager:
    config = KVCacheConfig(
        num_blocks=NUM_BLOCKS,
        kv_cache_tensors=[],
        kv_cache_groups=groups or [new_kv_cache_group(["layer"], _full_spec())],
    )
    return KVCacheManager(
        config,
        max_model_len=8192,
        scheduler_block_size=BLOCK_SIZE,
        hash_block_size=BLOCK_SIZE,
        enable_caching=enable_caching,
    )


def make_request(request_id: str, token_ids: list[int]) -> Request:
    params = SamplingParams(max_tokens=1)
    params.update_from_generation_config({}, eos_token_id=100)
    return Request(
        request_id=request_id,
        prompt_token_ids=token_ids,
        sampling_params=params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(BLOCK_SIZE, sha256),
    )


def tokens(num_blocks: int, start: int = 0) -> list[int]:
    return [start + i for i in range(num_blocks) for _ in range(BLOCK_SIZE)]


def compute_and_free(manager: KVCacheManager, request: Request) -> None:
    """Prefill `request` fully (caching its full blocks), then free it."""
    computed, num_computed, _ = manager.get_computed_blocks(request)
    blocks = manager.allocate_slots(
        request, request.num_tokens - num_computed, num_computed, computed
    )
    assert blocks is not None
    manager.free(request)


def test_full_hit_pins_without_last_token_cap():
    manager = make_manager()
    cached = make_request("a", tokens(3))
    compute_and_free(manager, cached)
    # A request with this block-aligned prompt would recompute the last block.
    assert manager.get_computed_blocks(make_request("b", tokens(3)))[1] == 32
    free_before = manager.block_pool.get_num_free_blocks()

    pin = manager.lookup_and_pin(cached.block_hashes)

    assert pin.num_tokens == 3 * BLOCK_SIZE
    assert pin.miss is PrefixPinMiss.NONE
    assert len(pin.get_block_ids()[0]) == 3
    assert all(block.ref_cnt == 1 for block in pin.blocks[0])
    assert manager.block_pool.get_num_free_blocks() == free_before - 3
    assert manager.num_pinned_blocks == 3

    manager.release_pin(pin)
    assert all(block.ref_cnt == 0 for block in pin.blocks[0])
    assert manager.block_pool.get_num_free_blocks() == free_before
    assert manager.num_pinned_blocks == 0
    # Released blocks stay cached for later hits.
    again = manager.lookup_and_pin(cached.block_hashes)
    assert again.num_tokens == 48
    manager.release_pin(again)


def test_partial_hit_stops_at_first_uncached_hash():
    manager = make_manager()
    compute_and_free(manager, make_request("a", tokens(2)))
    longer = make_request("b", tokens(4))

    pin = manager.lookup_and_pin(longer.block_hashes)

    assert pin.num_tokens == 2 * BLOCK_SIZE
    assert pin.miss is PrefixPinMiss.NOT_CACHED
    manager.release_pin(pin)


def test_nothing_cached():
    manager = make_manager()
    pin = manager.lookup_and_pin(make_request("a", tokens(2)).block_hashes)
    assert pin.num_tokens == 0
    assert pin.blocks == ([],)
    assert pin.miss is PrefixPinMiss.NOT_CACHED
    manager.release_pin(pin)
    assert manager.block_pool.get_num_free_blocks() == NUM_BLOCKS - 1


def test_empty_lookup_is_a_full_hit_of_nothing():
    manager = make_manager()
    pin = manager.lookup_and_pin([])
    assert (pin.num_tokens, pin.miss) == (0, PrefixPinMiss.NONE)


@pytest.mark.parametrize("track", [True, False])
def test_evicted_needs_tracking(track: bool):
    manager = make_manager()
    if track:
        manager.block_pool.enable_evicted_hash_tracking(max_entries=64)
    old = make_request("a", tokens(3))
    compute_and_free(manager, old)
    # Ten fresh blocks reuse every free block, evicting the old prefix.
    compute_and_free(manager, make_request("b", tokens(10, start=100)))

    pin = manager.lookup_and_pin(old.block_hashes)

    assert pin.num_tokens == 0
    expected = PrefixPinMiss.EVICTED if track else PrefixPinMiss.NOT_CACHED
    assert pin.miss is expected
    manager.release_pin(pin)


def test_recached_hash_leaves_eviction_record():
    manager = make_manager()
    pool = manager.block_pool
    pool.enable_evicted_hash_tracking(max_entries=64)
    old = make_request("a", tokens(1))
    compute_and_free(manager, old)
    compute_and_free(manager, make_request("b", tokens(10, start=100)))
    assert pool.was_evicted(old.block_hashes[0], kv_cache_group_id=0)

    # Same tokens as "a": caching them again (into a block "b" freed) clears
    # the record.
    compute_and_free(manager, make_request("c", tokens(1)))

    assert not pool.was_evicted(old.block_hashes[0], kv_cache_group_id=0)
    pin = manager.lookup_and_pin(old.block_hashes)
    assert (pin.num_tokens, pin.miss) == (BLOCK_SIZE, PrefixPinMiss.NONE)
    manager.release_pin(pin)


def test_eviction_record_is_bounded():
    manager = make_manager()
    pool = manager.block_pool
    pool.enable_evicted_hash_tracking(max_entries=2)
    old = make_request("a", tokens(3))
    compute_and_free(manager, old)
    compute_and_free(manager, make_request("b", tokens(10, start=100)))

    # Freed tail first, the last block is reused (evicted) first, so the
    # record keeps the two most recent evictions: blocks 1 and 0.
    h0, h1, h2 = old.block_hashes
    assert pool.was_evicted(h0, kv_cache_group_id=0)
    assert pool.was_evicted(h1, kv_cache_group_id=0)
    assert not pool.was_evicted(h2, kv_cache_group_id=0)


def test_invalidated_blocks_are_not_recorded_as_evicted():
    manager = make_manager()
    pool = manager.block_pool
    pool.enable_evicted_hash_tracking(max_entries=64)
    cached = make_request("a", tokens(1))
    compute_and_free(manager, cached)
    block_id = pool.get_cached_block(cached.block_hashes[0], [0])[0].block_id

    # As for blocks whose KV load failed.
    manager.evict_blocks({block_id})

    assert pool.get_cached_block(cached.block_hashes[0], [0]) is None
    assert not pool.was_evicted(cached.block_hashes[0], kv_cache_group_id=0)


def test_pinned_blocks_are_not_reused():
    manager = make_manager()
    cached = make_request("a", tokens(3))
    compute_and_free(manager, cached)
    pin = manager.lookup_and_pin(cached.block_hashes)
    pinned_ids = set(pin.get_block_ids()[0])

    # Exactly the unpinned blocks are left to allocate.
    other = make_request("b", tokens(7, start=100))
    blocks = manager.allocate_slots(other, other.num_tokens)
    assert blocks is not None
    assert pinned_ids.isdisjoint(blocks.get_block_ids()[0])
    assert manager.allocate_slots(make_request("c", tokens(1, start=200)), 16) is None

    # The pinned prefix is still cached under its hashes.
    for block, block_hash in zip(pin.blocks[0], cached.block_hashes):
        assert manager.block_pool.get_cached_block(block_hash, [0]) == [block]
    manager.release_pin(pin)


def test_pin_and_request_share_blocks():
    manager = make_manager()
    first = make_request("a", tokens(3))
    compute_and_free(manager, first)
    pin = manager.lookup_and_pin(first.block_hashes)

    running = make_request("b", tokens(3) + [7])
    computed, num_computed, _ = manager.get_computed_blocks(running)
    assert num_computed == 48
    manager.allocate_slots(running, 1, num_computed, computed)
    assert all(block.ref_cnt == 2 for block in pin.blocks[0])

    manager.free(running)
    assert all(block.ref_cnt == 1 for block in pin.blocks[0])
    manager.release_pin(pin)
    assert all(block.ref_cnt == 0 for block in pin.blocks[0])


def test_release_is_idempotent():
    manager = make_manager()
    cached = make_request("a", tokens(2))
    compute_and_free(manager, cached)
    pin = manager.lookup_and_pin(cached.block_hashes)

    manager.release_pin(pin)
    manager.release_pin(pin)

    assert pin.released
    assert all(block.ref_cnt == 0 for block in pin.blocks[0])
    assert manager.block_pool.get_num_free_blocks() == NUM_BLOCKS - 1


def test_reset_prefix_cache_waits_for_pins_and_forgets_evictions():
    manager = make_manager()
    pool = manager.block_pool
    pool.enable_evicted_hash_tracking(max_entries=64)
    old = make_request("a", tokens(1))
    compute_and_free(manager, old)
    compute_and_free(manager, make_request("b", tokens(10, start=100)))
    kept = make_request("c", tokens(1, start=300))
    compute_and_free(manager, kept)
    pin = manager.lookup_and_pin(kept.block_hashes)

    assert not manager.reset_prefix_cache()
    # A failed reset keeps the record.
    assert pool.was_evicted(old.block_hashes[0], kv_cache_group_id=0)
    assert manager.release_all_pins() == [pin]
    assert pin.released
    assert manager.reset_prefix_cache()

    assert not pool.was_evicted(old.block_hashes[0], kv_cache_group_id=0)
    after = manager.lookup_and_pin(kept.block_hashes)
    assert (after.num_tokens, after.miss) == (0, PrefixPinMiss.NOT_CACHED)
    manager.release_pin(after)


def test_unsupported_layouts_pin_nothing():
    sliding = sliding_window_layer(_full_spec(), 2 * BLOCK_SIZE)
    hybrid = make_manager(
        [
            new_kv_cache_group(["full"], _full_spec()),
            new_kv_cache_group(["swa"], sliding),
        ]
    )
    window_only = make_manager([new_kv_cache_group(["swa"], sliding)])
    uncached = make_manager(enable_caching=False)
    hashes = make_request("a", tokens(2)).block_hashes

    for manager in (hybrid, window_only, uncached):
        assert not manager.supports_prefix_pinning()
        free_before = manager.block_pool.get_num_free_blocks()
        pin = manager.lookup_and_pin(hashes)
        assert (pin.num_tokens, pin.miss) == (0, PrefixPinMiss.UNSUPPORTED)
        assert all(group == [] for group in pin.blocks)
        assert manager.extend_pin(pin, [None]) is None
        manager.release_pin(pin)
        assert manager.block_pool.get_num_free_blocks() == free_before


def test_mla_is_supported():
    mla = new_mla_spec(block_size=BLOCK_SIZE)
    manager = make_manager([new_kv_cache_group(["mla"], mla)])
    assert manager.supports_prefix_pinning()
    cached = make_request("a", tokens(2))
    compute_and_free(manager, cached)
    pin = manager.lookup_and_pin(cached.block_hashes)
    assert (pin.num_tokens, pin.miss) == (32, PrefixPinMiss.NONE)
    manager.release_pin(pin)


def test_max_blocks_caps_the_pin():
    manager = make_manager()
    cached = make_request("a", tokens(3))
    compute_and_free(manager, cached)

    pin = manager.lookup_and_pin(cached.block_hashes, max_blocks=2)

    assert (pin.num_tokens, pin.miss) == (32, PrefixPinMiss.REFUSED)
    manager.release_pin(pin)


def test_min_free_blocks_refuses_without_touching():
    manager = make_manager()
    cached = make_request("a", tokens(3))
    compute_and_free(manager, cached)
    free_before = manager.block_pool.get_num_free_blocks()  # 10

    refused = manager.lookup_and_pin(cached.block_hashes, min_free_blocks=8)
    assert (refused.num_tokens, refused.miss) == (0, PrefixPinMiss.REFUSED)
    assert manager.block_pool.get_num_free_blocks() == free_before
    assert manager.num_pinned_blocks == 0
    manager.release_pin(refused)

    pin = manager.lookup_and_pin(cached.block_hashes, min_free_blocks=7)
    assert pin.num_tokens == 48
    manager.release_pin(pin)


def test_blocks_already_held_do_not_count_against_free_blocks():
    manager = make_manager()
    cached = make_request("a", tokens(3))
    compute_and_free(manager, cached)
    first = manager.lookup_and_pin(cached.block_hashes)

    # Pinning held blocks takes nothing from the free queue.
    free = manager.block_pool.get_num_free_blocks()
    second = manager.lookup_and_pin(cached.block_hashes, min_free_blocks=free)

    assert second.num_tokens == 48
    assert all(block.ref_cnt == 2 for block in second.blocks[0])
    assert manager.num_pinned_blocks == 6
    # Extending over held blocks takes nothing from the free queue either.
    third = manager.lookup_and_pin(cached.block_hashes, max_blocks=1)
    assert manager.extend_pin(third, cached.block_hashes[1:], min_free_blocks=free)
    manager.release_pin(third)
    manager.release_pin(first)
    manager.release_pin(second)
    assert manager.num_pinned_blocks == 0


def pin_with_tail(manager: KVCacheManager, hashes, entries):
    """Pin position 0, then extend it with `entries` (None = staged)."""
    pin = manager.lookup_and_pin(hashes, max_blocks=1)
    assert pin.miss is PrefixPinMiss.REFUSED
    assert manager.extend_pin(pin, entries) == len(entries)
    return pin


def test_pin_extends_with_staged_and_in_place_blocks():
    manager = make_manager()
    cached = make_request("a", tokens(4))
    compute_and_free(manager, cached)
    # Hold 5 blocks so that only 4 are free: staging 2 would evict the cached
    # block at position 3 (the LRU head) if it were not referenced first.
    filler = make_request("f", tokens(5, start=900))
    assert manager.allocate_slots(filler, filler.num_tokens)
    # Record zeroing for every allocation, so the check below can tell.
    for mgr in manager.coordinator.single_type_managers:
        mgr._record_new_block_ids = True
    manager.take_new_block_ids()
    hashes = cached.block_hashes

    pin = pin_with_tail(manager, hashes, [None, None, hashes[3]])

    run, in_place = pin.blocks[0][0], pin.tail[-1]
    staged = pin.staged
    assert len(staged) == 2
    assert manager.block_pool.get_cached_block(hashes[3], [0]) == [in_place]
    # Ids are per position, not contiguous.
    assert pin.get_block_ids() == [
        [run.block_id, staged[0].block_id, staged[1].block_id, in_place.block_id]
    ]
    assert pin.miss is PrefixPinMiss.NONE
    assert pin.num_tokens == 4 * BLOCK_SIZE
    assert pin.num_blocks == manager.num_pinned_blocks == 4
    # Staged blocks are fresh, unhashed and not queued for zeroing.
    assert all(b.ref_cnt == 1 and b.block_hash is None for b in staged)
    assert manager.take_new_block_ids() == []
    assert manager.block_pool.get_num_free_blocks() == 1
    # Revocation finds the pin by any of its blocks.
    assert manager.pins_holding({staged[1].block_id}) == [pin]
    assert manager.pins_holding({in_place.block_id}) == [pin]

    # Written, so release frees everything and has nothing to drain.
    manager.mark_staged_written(pin)
    detached = manager.release_pin(pin)
    assert detached.staged == [] and manager.num_peer_held_blocks == 0
    assert all(b.ref_cnt == 0 for b in (run, *staged, in_place))
    assert manager.block_pool.get_num_free_blocks() == 5


def test_staged_blocks_reused_after_preemption_queue_no_new_zeroing():
    manager = make_manager()
    cached = make_request("a", tokens(2))
    compute_and_free(manager, cached)
    pin = manager.lookup_and_pin(cached.block_hashes, max_blocks=1)
    for mgr in manager.coordinator.single_type_managers:
        mgr._record_new_block_ids = True
    # A request takes every free block and is preempted in the same schedule():
    # its blocks go back to the pool with their zeroing still queued.
    victim = make_request("v", tokens(9, start=700))
    assert manager.allocate_slots(victim, victim.num_tokens)
    manager.free(victim)

    assert manager.extend_pin(pin, [None] * 3) == 3

    # The copy that fills the staged blocks is queued after that zeroing (the
    # load stream waits on the compute stream), and nothing is queued for it
    # to wipe the copied KV later.
    zeroed = manager.take_new_block_ids()
    assert {b.block_id for b in pin.staged} <= set(zeroed) and len(zeroed) == 9
    assert manager.take_new_block_ids() == []
    manager.mark_staged_written(pin)
    manager.release_pin(pin)


def test_extend_pin_limits():
    manager = make_manager()
    cached = make_request("a", tokens(4))
    compute_and_free(manager, cached)
    hashes = cached.block_hashes
    pin = manager.lookup_and_pin(hashes, max_blocks=1)
    free = manager.block_pool.get_num_free_blocks()

    # Floor, or more blocks than are free (no ValueError): refused, no change.
    for entries, floor in (([None, None], free - 1), ([None] * (free + 1), 0)):
        assert manager.extend_pin(pin, entries, min_free_blocks=floor) is None
        assert pin.num_blocks == 1 and manager.block_pool.get_num_free_blocks() == free
    assert all(
        b.ref_cnt == 0
        for b in manager.block_pool.free_block_queue.get_all_free_blocks()
    )
    # `capped` marks a budget cut. An uncached hash stops the walk, keeping
    # what came before it.
    stranger = make_request("s", tokens(1, start=500)).block_hashes[0]
    assert manager.extend_pin(pin, [hashes[1], None, stranger, hashes[3]]) == 2
    assert pin.miss is PrefixPinMiss.NOT_CACHED
    assert pin.num_tokens == 3 * BLOCK_SIZE
    assert manager.extend_pin(pin, [hashes[3]], capped=True) == 1
    assert pin.miss is PrefixPinMiss.REFUSED
    manager.release_pin(pin)
    # A released pin cannot grow.
    assert manager.extend_pin(pin, [None]) is None


def test_detach_staged_cuts_the_pin_and_tracks_draining():
    manager = make_manager()
    cached = make_request("a", tokens(4))
    compute_and_free(manager, cached)
    hashes = cached.block_hashes
    # An in-place block before the first staged one stays in the pin.
    pin = pin_with_tail(manager, hashes, [hashes[1], None, hashes[3]])
    kept, staged, dropped = pin.tail[0], list(pin.staged), pin.tail[2]
    free = manager.block_pool.get_num_free_blocks()
    assert len(staged) == 1

    detached = manager.detach_staged(pin)

    assert detached.staged == staged and detached.in_place == [dropped]
    assert pin.tail == [kept]
    assert pin.num_blocks == manager.num_pinned_blocks == 2
    assert pin.num_tokens == 2 * BLOCK_SIZE
    # Still allocated, and still counted against peers' budget.
    assert manager.num_draining_blocks == 2 and manager.num_peer_held_blocks == 4
    assert all(b.ref_cnt == 1 for b in (*staged, dropped))
    assert manager.block_pool.get_num_free_blocks() == free
    assert manager.detach_staged(pin).staged == []

    manager.free_detached(detached, in_place_only=True)
    assert dropped.ref_cnt == 0 and detached.in_place == []
    manager.free_detached(detached)
    manager.free_detached(detached)  # consumed: a second call frees nothing
    assert all(b.ref_cnt == 0 for b in staged)
    assert manager.num_draining_blocks == 0
    assert manager.block_pool.get_num_free_blocks() == free + 2
    manager.release_pin(pin)
    assert manager.block_pool.get_num_free_blocks() == free + 4


def test_release_keeps_staged_blocks_in_flight():
    manager = make_manager()
    cached = make_request("a", tokens(2))
    compute_and_free(manager, cached)
    pin = pin_with_tail(manager, cached.block_hashes, [None])
    staged = list(pin.staged)
    free = manager.block_pool.get_num_free_blocks()

    # Nobody could drain a bulk release with a copy in flight.
    with pytest.raises(AssertionError):
        manager.release_all_pins()
    # e.g. the serve timeout: the copy may still be writing the block.
    detached = manager.release_pin(pin)

    assert detached.staged == staged
    assert staged[0].ref_cnt == 1
    assert manager.block_pool.get_num_free_blocks() == free + 1  # run block only
    assert manager.num_pinned_blocks == 0 and manager.num_draining_blocks == 1
    assert manager.detach_staged(pin).staged == []
    assert manager.release_pin(pin).staged == []
    manager.free_detached(detached)
    assert staged[0].ref_cnt == 0
    assert manager.num_peer_held_blocks == 0


def test_release_frees_later_positions_first():
    manager = make_manager()
    cached = make_request("a", tokens(3))
    compute_and_free(manager, cached)
    pin = pin_with_tail(manager, cached.block_hashes, cached.block_hashes[1:])
    ids = pin.get_block_ids()[0]

    manager.release_pin(pin)

    # Evicted in this order: the later positions go first.
    free_ids = [
        b.block_id for b in manager.block_pool.free_block_queue.get_all_free_blocks()
    ]
    assert free_ids[-3:] == ids[::-1]


def test_pins_holding_finds_pins_by_block_id():
    manager = make_manager()
    a = make_request("a", tokens(2))
    b = make_request("b", tokens(2, start=50))
    compute_and_free(manager, a)
    compute_and_free(manager, b)
    pin_a = manager.lookup_and_pin(a.block_hashes)
    pin_b = manager.lookup_and_pin(b.block_hashes)

    hit = manager.pins_holding({pin_a.get_block_ids()[0][1]})

    assert hit == [pin_a]
    manager.release_pin(pin_a)
    assert manager.pins_holding({pin_a.get_block_ids()[0][1]}) == []
    manager.release_pin(pin_b)
