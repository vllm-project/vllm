# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefix-cache retention policy (``CacheConfig.prefix_cache_policy``).

- BlockPool eviction-priority primitives, on top of #69626's
  ``deprioritize_blocks``: deprioritize at last free (a hit cancels it), low
  priority (held until the free), evict at last free (a hit does not cancel
  it), and the by-key forms used by per-conversation retention.
- ``ConversationStateTracker`` (``mamba_conversation_max_turns``).
- Policy resolution: "stock" arms nothing; "v2" deprioritizes copy-on-write
  sources and diverged generated blocks, makes short-prompt Mamba states low
  priority and retires old turns by deprioritizing them.
- The manager flows on a real ``KVCacheManager``.

Only the eviction order changes: blocks stay cached until reused or evicted.
"""

import pytest
import torch

from tests.v1.core.test_prefix_caching import (
    make_kv_cache_config,
    make_kv_cache_manager,
    make_request,
)
from tests.v1.core.utils import new_kv_cache_group
from vllm.config import CacheConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.conversation_state import ConversationStateTracker
from vllm.v1.core.kv_cache_utils import (
    get_block_hash,
    get_group_id,
    init_none_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.core.prefix_cache_policy import (
    V2_LOW_PRIORITY_SNAPSHOT_PROMPT_LEN,
    PrefixCachePolicy,
    resolve_prefix_cache_policy,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    MambaManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, MambaSpec
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test


@pytest.fixture(autouse=True)
def _auto_init_hash_fn():
    init_none_hash(sha256)


# ---------------------------------------------------------------------------
# Helpers


def _free_order(pool: BlockPool) -> list[int]:
    return [b.block_id for b in pool.free_block_queue.get_all_free_blocks()]


def _cached_free_order(pool: BlockPool) -> list[int]:
    """Free cached blocks in eviction order."""
    return [
        b.block_id
        for b in pool.free_block_queue.get_all_free_blocks()
        if b.block_hash is not None
    ]


def _cache(pool: BlockPool, block, key: int) -> None:
    block_hash = make_block_hash_with_group_id(key.to_bytes(4, "little"), 0)
    block.set_block_hash(block_hash, 16)
    pool.cached_block_hash_to_block.insert(block_hash, block)


def _pool(num: int = 3) -> tuple[BlockPool, list]:
    pool = BlockPool(num_gpu_blocks=16, enable_caching=True, hash_block_size=16)
    blocks = pool.get_new_blocks(num)
    for i, block in enumerate(blocks):
        _cache(pool, block, i)
    return pool, blocks


def _consistent(pool: BlockPool) -> bool:
    queue = pool.free_block_queue
    return len(queue.get_all_free_blocks()) == queue.num_free_blocks


def _first_cached_index(pool: BlockPool) -> int:
    order = pool.free_block_queue.get_all_free_blocks()
    return next(i for i, b in enumerate(order) if b.block_hash is not None)


# ---------------------------------------------------------------------------
# BlockPool: deprioritize at last free


def test_stock_deprioritize_leaves_referenced_blocks_alone():
    """#69626 behaviour is unchanged without ``on_last_free``."""
    pool, blocks = _pool()
    pool.deprioritize_blocks([blocks[1]])
    assert not pool._free_marks
    pool.free_blocks(blocks)
    assert _cached_free_order(pool) == [b.block_id for b in blocks]


def test_deprioritize_on_last_free_applies_when_freed():
    pool, blocks = _pool()
    pool.deprioritize_blocks([blocks[1]], on_last_free=True)
    assert blocks[1].ref_cnt == 1 and blocks[1].prev_free_block is None
    pool.free_blocks(blocks)
    assert _cached_free_order(pool) == [
        blocks[1].block_id,
        blocks[0].block_id,
        blocks[2].block_id,
    ]
    # Behind the uncached free blocks, and still cached and hit-able.
    assert all(
        b.block_hash is None
        for b in pool.free_block_queue.get_all_free_blocks()[
            : _first_cached_index(pool)
        ]
    )
    assert pool.get_cached_block(get_block_hash(blocks[1].block_hash), [0])
    assert not pool._free_marks
    assert _consistent(pool)


def test_a_hit_cancels_a_pending_deprioritization():
    pool, blocks = _pool(2)
    a, b = blocks
    pool.deprioritize_blocks([a], on_last_free=True)
    pool.touch([a])  # another request hits it: not stale
    pool.free_blocks([a])
    pool.free_blocks([a, b])
    assert _cached_free_order(pool) == [a.block_id, b.block_id]
    assert not pool._free_marks


@pytest.mark.parametrize("with_lru", [False, True])
def test_redeprioritizing_keeps_the_queue_intact(with_lru):
    """The block deprioritized last sits right before the first LRU block (or
    at the tail with none): deprioritizing it again must not lose it."""
    pool, blocks = _pool(4)
    pool.free_blocks(blocks)
    if not with_lru:
        pool.deprioritize_blocks(blocks)
    num_free = pool.free_block_queue.num_free_blocks
    for _ in range(3):
        pool.deprioritize_blocks([blocks[1]])
        pool.deprioritize_blocks([blocks[1], blocks[1]])
        pool.deprioritize_blocks([blocks[3], blocks[1]])
        assert pool.free_block_queue.num_free_blocks == num_free
        assert _consistent(pool)


# ---------------------------------------------------------------------------
# BlockPool: low priority


def test_low_priority_blocks_are_evicted_before_other_cached_blocks():
    pool, blocks = _pool(4)
    pool.mark_low_priority([blocks[1], blocks[3]])
    pool.free_blocks(blocks)
    assert _cached_free_order(pool) == [
        blocks[1].block_id,
        blocks[3].block_id,
        blocks[0].block_id,
        blocks[2].block_id,
    ]
    num_uncached = _first_cached_index(pool)
    taken = pool.get_new_blocks(num_uncached + 1)
    assert taken[-1] is blocks[1]


def test_low_priority_goes_ahead_of_deprioritized_and_survives_a_hit():
    pool, blocks = _pool(3)
    pool.deprioritize_blocks([blocks[0]], on_last_free=True)
    pool.mark_low_priority([blocks[1]])
    pool.touch([blocks[1]])  # a hit does not cancel low priority
    pool.free_blocks([blocks[1]])
    pool.free_blocks(blocks)
    assert _cached_free_order(pool) == [
        blocks[1].block_id,
        blocks[0].block_id,
        blocks[2].block_id,
    ]


def test_low_priority_mark_is_consumed_by_the_free():
    pool, blocks = _pool(2)
    pool.mark_low_priority([blocks[0]])
    pool.free_blocks(blocks)
    pool.touch([blocks[0]])  # a later request hits it and frees it again
    pool.free_blocks([blocks[0]])
    assert _cached_free_order(pool) == [blocks[1].block_id, blocks[0].block_id]


def test_uncached_and_free_blocks_are_not_marked():
    pool, blocks = _pool(1)
    uncached = pool.get_new_blocks(1)[0]
    pool.mark_low_priority([uncached])
    pool.free_blocks(blocks)
    pool.mark_low_priority(blocks)  # already free: nothing to consume the mark
    pool.deprioritize_blocks([uncached], on_last_free=True)
    assert not pool._free_marks


def test_low_priority_follows_a_copy_on_write_move():
    pool, blocks = _pool(2)
    spare = pool.get_new_blocks(1)[0]
    pool.mark_low_priority([blocks[0]])
    pool.move_block_hashes(blocks[0], spare)
    pool.free_blocks([*blocks, spare])
    assert _cached_free_order(pool) == [spare.block_id, blocks[1].block_id]


# ---------------------------------------------------------------------------
# BlockPool: evict


def test_evicting_a_free_cached_block_uncaches_it_and_moves_it_first():
    pool, blocks = _pool()
    pool.free_blocks(blocks)
    key = blocks[1].block_hash
    assert pool.evict_cached_blocks([blocks[1]]) == 1
    assert blocks[1].block_hash is None
    assert pool.cached_block_hash_to_block.get_one_block(key) is None
    assert _free_order(pool)[0] == blocks[1].block_id
    assert _cached_free_order(pool) == [blocks[0].block_id, blocks[2].block_id]
    assert _consistent(pool)


def test_a_referenced_block_leaves_the_cache_at_its_last_free():
    pool, blocks = _pool()
    assert pool.evict_cached_blocks([blocks[0]]) == 1
    # Still cached and hit-able while referenced; a new hit does not cancel.
    assert pool.get_cached_block(get_block_hash(blocks[0].block_hash), [0])
    pool.touch([blocks[0]])
    pool.free_blocks([blocks[0]])
    assert blocks[0].block_hash is not None  # one reference left
    pool.free_blocks(blocks)
    assert blocks[0].block_hash is None
    assert _cached_free_order(pool) == [blocks[1].block_id, blocks[2].block_id]
    assert _consistent(pool)


def test_excluded_and_watched_blocks_are_left_alone():
    pool, blocks = _pool()
    pool.free_blocks(blocks)
    pool._reuse_watchers[blocks[2].block_id] = lambda block: None
    assert (
        pool.evict_cached_blocks(blocks, exclude_block_ids={blocks[0].block_id})
        == 1
    )
    assert blocks[0].block_hash is not None  # pending hand-off
    assert blocks[1].block_hash is None
    assert blocks[2].block_hash is not None  # still being read


def test_eviction_wins_over_other_marks():
    pool, blocks = _pool()
    pool.deprioritize_blocks([blocks[0]], on_last_free=True)
    pool.mark_low_priority([blocks[1]])
    pool.evict_cached_blocks(blocks[:2])
    pool.free_blocks(blocks)
    assert blocks[0].block_hash is None and blocks[1].block_hash is None
    assert not pool._free_marks
    assert _cached_free_order(pool) == [blocks[2].block_id]
    assert _consistent(pool)


def test_mixed_marks_keep_the_queue_order_and_intact():
    """Uncached (incl. evicted), then low priority, then deprioritized, then
    LRU."""
    pool, blocks = _pool(5)
    plain, low, deprioritized, evicted, both = blocks
    pool.mark_low_priority([low, both])
    pool.deprioritize_blocks([deprioritized, both], on_last_free=True)
    pool.evict_cached_blocks([evicted])
    pool.free_blocks(blocks)
    assert _cached_free_order(pool) == [
        low.block_id,
        both.block_id,
        deprioritized.block_id,
        plain.block_id,
    ]
    order = _free_order(pool)
    assert evicted.block_hash is None
    assert order.index(evicted.block_id) < order.index(low.block_id)
    assert not pool._free_marks
    assert _consistent(pool)


def test_by_key_follows_copy_on_write_moves():
    pool, blocks = _pool()
    spare = pool.get_new_blocks(1)[0]
    key = blocks[0].block_hash
    pool.move_block_hashes(blocks[0], spare)
    pool.free_blocks([*blocks, spare])
    assert blocks[0].block_hash is None
    assert pool.evict_cached_hashes([key]) == 1
    assert spare.block_hash is None
    assert pool.cached_block_hash_to_block.get_one_block(key) is None
    assert pool.evict_cached_hashes([key]) == 0  # gone: nothing to do


def test_deprioritize_by_key_skips_excluded_and_watched_blocks():
    pool, blocks = _pool()
    pool._reuse_watchers[blocks[2].block_id] = lambda block: None
    pool.free_blocks(blocks)
    keys = [b.block_hash for b in blocks]
    assert (
        pool.deprioritize_cached_hashes(keys, exclude_block_ids={blocks[0].block_id})
        == 1
    )
    assert _cached_free_order(pool)[0] == blocks[1].block_id
    assert blocks[1].block_hash is not None  # deprioritized, still cached
    assert _consistent(pool)


def test_marks_do_not_follow_a_block_into_its_next_life():
    pool, blocks = _pool(1)
    pool.evict_cached_blocks(blocks)  # referenced: marked
    pool.deprioritize_blocks(blocks, on_last_free=True)
    pool._maybe_evict_cached_block(blocks[0])  # evicted some other way
    pool.free_blocks(blocks)
    taken = pool.get_new_blocks(pool.get_num_free_blocks())
    assert blocks[0] in taken and not pool._free_marks


def test_reset_prefix_cache_clears_marks():
    pool, blocks = _pool(1)
    pool.mark_low_priority(blocks)
    pool._free_marks[blocks[0].block_id] |= 1
    pool.free_blocks(blocks)
    pool._free_marks[99] = 1  # a stale mark
    assert pool.reset_prefix_cache()
    assert not pool._free_marks


def test_stock_free_path_records_no_marks():
    pool, blocks = _pool(3)
    pool.free_blocks(blocks)
    pool.touch(blocks[:1])
    pool.free_blocks(blocks[:1])
    pool.get_new_blocks(pool.get_num_free_blocks())
    assert not pool._free_marks


# ---------------------------------------------------------------------------
# ConversationStateTracker


def _tracked_request(req_id: str, session=None, conv=None) -> Request:
    params = SamplingParams(max_tokens=4)
    if conv is not None:
        params.extra_args = {"conversation_id": conv}
    return Request(
        request_id=req_id,
        prompt_token_ids=[1, 2, 3],
        sampling_params=params,
        pooling_params=None,
        session_id=session,
    )


def test_conversation_id_sources():
    cid = ConversationStateTracker.conversation_id
    assert cid(_tracked_request("a", session="s")) == "s"
    assert cid(_tracked_request("a", conv=" c ")) == "c"
    assert cid(_tracked_request("a", session="s", conv="c")) == "s"
    assert cid(_tracked_request("a")) is None


def test_tracker_drops_the_oldest_turn_minus_retained_states():
    tracker = ConversationStateTracker(max_num_turns=2)
    turns = [{"a", "b"}, {"c"}, {"d", "b"}]
    dropped = []
    for i, states in enumerate(turns):
        request = _tracked_request(f"t{i}", session="s")
        tracker.prepare(request)
        dropped.append(tracker.finish(request, states, completed=True))
    # Turn 0 leaves when turn 2 completes; "b" is also turn 2's.
    assert dropped == [set(), set(), {"a"}]
    assert tracker.num_turns_dropped == 1


def test_tracker_ignores_concurrent_and_incomplete_requests():
    tracker = ConversationStateTracker(max_num_turns=1)
    first = _tracked_request("1", session="s")
    second = _tracked_request("2", session="s")
    tracker.prepare(first)
    tracker.prepare(second)  # the conversation already has a current request
    assert tracker.finish(second, {"x"}, completed=True) == set()
    assert tracker.finish(first, {"a"}, completed=False) == set()  # aborted
    third = _tracked_request("3", session="s")
    tracker.prepare(third)
    assert tracker.finish(third, {"b"}, completed=True) == set()
    fourth = _tracked_request("4", session="s")
    tracker.prepare(fourth)
    assert tracker.finish(fourth, {"c"}, completed=True) == {"b"}
    assert tracker.finish(_tracked_request("5"), {"z"}, completed=True) == set()


def test_tracker_forgets_rather_than_drops_past_its_bound():
    tracker = ConversationStateTracker(max_num_turns=1, max_conversations=2)
    for name in ("a", "b", "c"):
        request = _tracked_request(name, session=name)
        tracker.prepare(request)
        tracker.finish(request, {name}, completed=True)
    assert len(tracker._conversations) == 2


# ---------------------------------------------------------------------------
# Policy resolution and defaults


def test_config_defaults_are_stock():
    config = CacheConfig()
    assert config.prefix_cache_policy == "stock"
    assert config.mamba_low_priority_snapshot_prompt_len == 0
    assert config.mamba_conversation_max_turns == 0
    assert config.mamba_conversation_max_turns_mode is None
    policy = resolve_prefix_cache_policy(
        config.prefix_cache_policy,
        config.mamba_low_priority_snapshot_prompt_len,
        config.mamba_conversation_max_turns,
        config.mamba_conversation_max_turns_mode,
    )
    assert policy == PrefixCachePolicy() and policy.is_stock


def test_v2_defaults_and_explicit_values():
    v2 = resolve_prefix_cache_policy("v2")
    assert v2.deprioritize_cow_sources and v2.deprioritize_diverged_blocks
    assert v2.low_priority_state_prompt_len == V2_LOW_PRIORITY_SNAPSHOT_PROMPT_LEN
    assert v2.conversation_retire_mode == "demote"
    assert not v2.is_stock
    explicit = resolve_prefix_cache_policy("v2", 4096, 5, "drop")
    assert explicit.low_priority_state_prompt_len == 4096
    assert explicit.conversation_max_turns == 5
    assert explicit.conversation_retire_mode == "drop"
    stock = resolve_prefix_cache_policy("stock", 0, 3)
    assert stock.conversation_retire_mode == "drop"
    assert not stock.deprioritize_cow_sources
    with pytest.raises(ValueError):
        resolve_prefix_cache_policy("legacy")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# KVCacheManager flows

HASH = 2
BLOCK = 4


def _hybrid_manager(num_blocks: int = 48, **kwargs):
    """Full attention + Mamba (prefix caching), block 4, hash 2."""
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=BLOCK, num_kv_heads=1, head_size=1, dtype=torch.float32
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaSpec(block_size=BLOCK, shapes=(1, 1), dtypes=(torch.float32,)),
                MambaManager.config(enable_prefix_caching=True),
            ),
        ],
    )
    return make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=HASH,
        **kwargs,
    )


def _managers(manager) -> tuple[FullAttentionManager, MambaManager]:
    full, mamba = manager.coordinator.single_type_managers
    assert isinstance(full, FullAttentionManager)
    assert isinstance(mamba, MambaManager)
    return full, mamba


def _prefill(manager, request) -> None:
    """Schedule the whole prompt in one chunk from its prefix hit."""
    blocks, num_computed, _ = manager.get_computed_blocks(request)
    num_new = request.num_tokens - num_computed
    assert manager.allocate_slots(request, num_new, num_computed, blocks) is not None
    request.num_computed_tokens = request.num_tokens
    _, retained = manager.take_kv_cache_block_copies()
    if retained:
        manager.block_pool.free_blocks(retained)  # the copy step has run


def _turn(manager, req_id, prompt, session="conv"):
    request = make_request(req_id, prompt, HASH, sha256, session_id=session)
    manager.prepare_conversation_turn(request)
    _prefill(manager, request)
    retired = manager.finish_conversation_turn(request)
    manager.free(request)
    manager.new_step_starts()
    return request, retired


def _hit(manager, prompt) -> int:
    probe = make_request("probe", prompt, HASH, sha256)
    return manager.get_computed_blocks(probe)[1]


TURN1 = [0, 0, 1, 1, 2, 2, 3, 3]
TURN2 = TURN1 + [4, 4, 5, 5]
REWIND = TURN1 + [9, 9]  # resumes at turn 1's last state


def test_stock_manager_arms_nothing():
    manager = _hybrid_manager()
    full, mamba = _managers(manager)
    assert manager.prefix_cache_policy.is_stock
    assert manager.conversation_tracker is None
    assert not full.track_divergence and not full.deprioritize_cow_sources
    assert mamba.low_priority_prompt_len == 0 and not mamba.record_state_hashes
    _turn(manager, "t1", TURN1)
    _turn(manager, "t2", TURN2)
    assert not mamba._state_hashes and not full._gen_chains
    assert not manager.block_pool._free_marks


def test_v2_manager_arms_the_policy():
    manager = _hybrid_manager(prefix_cache_policy="v2")
    full, mamba = _managers(manager)
    assert full.track_divergence and full.deprioritize_cow_sources
    assert mamba.low_priority_prompt_len == V2_LOW_PRIORITY_SNAPSHOT_PROMPT_LEN
    assert mamba.turn_retire_mode == "demote"
    assert manager.conversation_tracker is None  # max turns unset
    assert not mamba.record_state_hashes


@pytest.mark.parametrize("max_turns", [0, 1, 2])
def test_old_turns_states_leave_the_cache(max_turns):
    manager = _hybrid_manager(mamba_conversation_max_turns=max_turns)
    _turn(manager, "t1", TURN1)
    before = _hit(manager, REWIND)
    assert before == len(TURN1)
    _, retired = _turn(manager, "t2", TURN2)
    after = _hit(manager, REWIND)
    if max_turns == 1:
        assert retired > 0 and after < before
    else:
        assert retired == 0 and after == before
    # The newest turn's own states stay.
    assert _hit(manager, TURN2 + [7, 7]) == len(TURN2)


def test_demote_mode_keeps_old_states_hittable_but_first_to_go():
    manager = _hybrid_manager(
        mamba_conversation_max_turns=1, mamba_conversation_max_turns_mode="demote"
    )
    _, mamba = _managers(manager)
    _turn(manager, "t1", TURN1)
    # A request's block_hashes are plain BlockHash keys (no group id suffix):
    # the hash at TURN1's last 2-token boundary is its last 4-token block's.
    old_state = manager.block_pool.get_cached_block(
        make_request("k", TURN1, HASH, sha256).block_hashes[-1],
        [mamba.kv_cache_group_id],
    )
    assert old_state is not None
    _, retired = _turn(manager, "t2", TURN2)
    assert retired > 0
    assert _hit(manager, REWIND) == len(TURN1)  # deprioritized, not dropped
    assert _cached_free_order(manager.block_pool)[0] == old_state[0].block_id
    assert _consistent(manager.block_pool)


def test_turns_of_other_conversations_are_independent():
    manager = _hybrid_manager(mamba_conversation_max_turns=1)
    _turn(manager, "a1", TURN1, session="a")
    before = _hit(manager, REWIND)
    other = [20, 20, 21, 21, 22, 22, 23, 23]
    _turn(manager, "b1", other, session="b")
    _turn(manager, "b2", other + [24, 24, 25, 25], session="b")
    assert _hit(manager, REWIND) == before


def test_states_awaiting_a_connector_hand_off_are_kept():
    manager = _hybrid_manager(mamba_conversation_max_turns=1)
    _, mamba = _managers(manager)
    _turn(manager, "t1", TURN1)
    before = _hit(manager, REWIND)
    # Pretend every cached Mamba block still has a pending offload.
    for block in manager.block_pool.blocks:
        if block.block_hash is not None:
            mamba._pending_boundary_state_offloads.append(("x", 1, block, 0))
    _, retired = _turn(manager, "t2", TURN2)
    assert retired == 0
    assert _hit(manager, REWIND) == before


@pytest.mark.parametrize("prompt", [TURN1, TURN2])
def test_short_prompt_mamba_states_are_low_priority(prompt):
    manager = _hybrid_manager(mamba_low_priority_snapshot_prompt_len=10)
    full, mamba = _managers(manager)
    older = [30, 30, 31, 31, 32, 32, 33, 33, 34, 34, 35, 35]
    _turn(manager, "older", older, session=None)
    older_ids = set(_cached_free_order(manager.block_pool))
    _turn(manager, "r", prompt, session=None)
    pool = manager.block_pool
    cached = pool.free_block_queue.get_all_free_blocks()
    cached = [b for b in cached if b.block_hash is not None]
    first_older = min(i for i, b in enumerate(cached) if b.block_id in older_ids)
    new_mamba = [
        i
        for i, b in enumerate(cached)
        if b.block_id not in older_ids
        and get_group_id(b.block_hash) == mamba.kv_cache_group_id
    ]
    new_full = [
        i
        for i, b in enumerate(cached)
        if b.block_id not in older_ids
        and get_group_id(b.block_hash) == full.kv_cache_group_id
    ]
    assert new_mamba and new_full
    # A short prompt's Mamba states go ahead of every cached block, even the
    # older request's; attention blocks keep LRU order behind them.
    assert (max(new_mamba) < first_older) == (len(prompt) < 10)
    assert min(new_full) > first_older
    assert not pool._free_marks


@pytest.mark.parametrize("policy", ["stock", "v2"])
def test_v2_deprioritizes_the_copy_on_write_source(policy):
    manager = _hybrid_manager(prefix_cache_policy=policy)
    pool = manager.block_pool
    older = make_request("older", [40, 40, 41, 41, 42, 42, 43, 43], HASH, sha256)
    _prefill(manager, older)
    older_full = [
        b.block_id
        for b in _managers(manager)[0].req_to_blocks["older"]
        if b.block_hash is not None
    ]
    manager.free(older)
    manager.new_step_starts()

    req0 = make_request("0", [0, 0, 1, 1, 2, 2, 3], HASH, sha256)
    computed, num_computed, _ = manager.get_computed_blocks(req0)
    assert manager.allocate_slots(req0, 6, num_computed, computed) is not None
    req0.num_computed_tokens = 6
    manager.free(req0)
    manager.new_step_starts()
    source = pool.get_cached_block(req0.block_hashes[2], kv_cache_group_ids=[0])
    assert source is not None

    # A partial hit on the shared tail block: the request continues in a
    # private copy of it.
    req1 = make_request("1", [0, 0, 1, 1, 2, 2, 3, 3], HASH, sha256)
    computed, num_computed, _ = manager.get_computed_blocks(req1)
    assert num_computed == 6
    assert manager.allocate_slots(req1, 2, num_computed, computed) is not None
    _, retained = manager.take_kv_cache_block_copies()
    pool.free_blocks(retained)
    assert source[0].ref_cnt == 0 and source[0].block_hash is not None

    order = _cached_free_order(pool)
    ahead = all(
        order.index(source[0].block_id) < order.index(b)
        for b in older_full
        if b in order
    )
    assert ahead == (policy == "v2")
    assert _consistent(pool)


@pytest.mark.parametrize("policy", ["stock", "v2"])
def test_v2_deprioritizes_generated_blocks_past_a_divergence(policy):
    block_size = 16
    manager = make_kv_cache_manager(
        make_kv_cache_config(block_size, 32),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
        prefix_cache_policy=policy,
    )
    pool = manager.block_pool
    (full,) = manager.coordinator.single_type_managers
    assert full.track_divergence == (policy == "v2")

    def run(req_id, prompt, output_len=0):
        request = make_request(req_id, prompt, block_size, sha256)
        blocks, num_computed, _ = manager.get_computed_blocks(request)
        num_new = request.num_tokens - num_computed
        assert (
            manager.allocate_slots(request, num_new, num_computed, blocks)
            is not None
        )
        request.num_computed_tokens = request.num_tokens
        if output_len:
            for i in range(output_len):
                request.append_output_token_ids([10_000 + i])
            assert manager.allocate_slots(request, output_len) is not None
            request.num_computed_tokens = request.num_tokens
        return request

    # An older, unrelated request: its cached blocks are first in LRU order.
    older = run("older", list(range(5_000, 5_064)))
    older_ids = [
        b.block_id for b in full.req_to_blocks["older"] if b.block_hash is not None
    ]
    manager.free(older)

    # Turn 1: a 64-token prompt and 40 generated tokens (two generated blocks).
    prompt = list(range(64))
    parent = run("parent", prompt, output_len=40)
    parent_blocks = list(full.req_to_blocks["parent"])
    generated = [b for b in parent_blocks[4:6] if b.block_hash is not None]
    assert len(generated) == 2
    manager.free(parent)

    # Turn 2 diverges right after the prompt: the parent's generated blocks
    # will not be hit again.
    child = run("child", prompt + list(range(9_000, 9_020)))
    order = _cached_free_order(pool)
    ahead = all(
        order.index(g.block_id) < order.index(b)
        for g in generated
        for b in older_ids
        if b in order
    )
    assert ahead == (policy == "v2")
    assert all(g.block_hash is not None for g in generated)  # still cached
    manager.free(child)
    assert _consistent(pool)
