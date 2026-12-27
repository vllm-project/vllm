# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable

import pytest

import vllm.v1.core.kv_cache_utils as kv_cache_utils
from vllm.distributed.kv_events import BlockRemoved, BlockStored
from vllm.multimodal.inputs import (
    MultiModalFeatureSpec,
    MultiModalKwargsItem,
    PlaceholderRange,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashListWithBlockSize,
    KVCacheBlock,
    get_request_block_hasher,
    hash_block_tokens,
    init_none_hash,
)
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test


@pytest.fixture(autouse=True)
def _auto_init_hash_fn():
    init_none_hash(sha256)


def make_request(
    request_id: str,
    prompt_token_ids: list[int],
    hash_block_size: int,
    hash_fn: Callable,
    session_id: str | None = None,
    mm_positions: list[PlaceholderRange] | None = None,
    mm_hashes: list[str] | None = None,
) -> Request:
    mm_features = []
    if mm_positions is not None:
        for j, position in enumerate(mm_positions):
            identifier = mm_hashes[j] if mm_hashes else f"hash_{j}"
            mm_features.append(
                MultiModalFeatureSpec(
                    data=MultiModalKwargsItem.dummy(),
                    mm_position=position,
                    identifier=identifier,
                    modality="image",
                )
            )

    sampling_params = SamplingParams(max_tokens=17)
    sampling_params.update_from_generation_config({}, eos_token_id=100)
    return Request(
        request_id=request_id,
        prompt_token_ids=prompt_token_ids,
        mm_features=mm_features if mm_features else None,
        sampling_params=sampling_params,
        pooling_params=None,
        block_hasher=get_request_block_hasher(hash_block_size, hash_fn),
        session_id=session_id,
    )


def boundary_hash(req: Request, hash_block_size: int, num_tokens: int) -> BlockHash:
    # Every boundary at a hash_block_size multiple is just the fine-grained
    # chain hash ending there.
    return req.block_hashes[num_tokens // hash_block_size - 1]


def cache_full_block_and_partial_tail(
    token_ids: list[int],
    *,
    enable_kv_cache_events: bool = False,
    block_size: int = 6,
) -> tuple[BlockPool, Request, list[KVCacheBlock], BlockHash]:
    hash_block_size = 2
    kv_cache_group_id = 0
    req = make_request("0", token_ids, hash_block_size, sha256)
    pool = BlockPool(
        num_gpu_blocks=3,
        enable_caching=True,
        hash_block_size=hash_block_size,
        enable_kv_cache_events=enable_kv_cache_events,
    )
    blocks = pool.get_new_blocks(2)

    pool.cache_full_blocks(
        request=req,
        blocks=blocks,
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=block_size,
        kv_cache_group_id=kv_cache_group_id,
    )
    partial_hash = boundary_hash(req, hash_block_size, len(token_ids))
    assert pool.cache_partial_block(
        request=req,
        block=blocks[1],
        num_tokens=len(token_ids),
        kv_cache_group_id=kv_cache_group_id,
        block_size=block_size,
    )
    return pool, req, blocks, partial_hash


def test_boundary_hashes_reuse_fine_grained_chain():
    hash_block_size = 2
    block_size = 6
    token_ids = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    req = make_request("0", token_ids, hash_block_size, sha256)

    coarse = BlockHashListWithBlockSize(req.block_hashes, hash_block_size, block_size)
    # The block_size=6 full-block hash is the fine hash at the 6-token boundary,
    # not a concatenation of the three fine hashes inside the block.
    assert coarse[0] == req.block_hashes[6 // hash_block_size - 1]
    assert coarse[0] != BlockHash(
        req.block_hashes[0] + req.block_hashes[1] + req.block_hashes[2]
    )
    # A partial tail at 10 tokens is the fine hash at the 10-token boundary,
    # which chains over the entire prefix.
    tail_hash = boundary_hash(req, hash_block_size, 10)
    assert tail_hash == req.block_hashes[4]
    assert tail_hash == hash_block_tokens(sha256, req.block_hashes[3], token_ids[8:10])


def test_cache_partial_block_kv_cache_events():
    hash_block_size = 4
    block_size = 12
    kv_cache_group_id = 2

    pool = BlockPool(
        num_gpu_blocks=2,
        enable_caching=True,
        hash_block_size=hash_block_size,
        enable_kv_cache_events=True,
    )
    req = make_request(
        "req_partial_events",
        prompt_token_ids=list(range(hash_block_size * 2)),
        hash_block_size=hash_block_size,
        hash_fn=sha256,
        session_id="agent-session-partial",
    )

    block = pool.get_new_blocks(1)[0]
    partial_entry_hash = pool.cache_partial_block(
        request=req,
        block=block,
        num_tokens=hash_block_size * 2,
        kv_cache_group_id=kv_cache_group_id,
        block_size=block_size,
    )

    events = pool.take_events()
    assert len(events) == 1
    stored_event = events[0]
    assert isinstance(stored_event, BlockStored)
    assert partial_entry_hash is not None
    assert stored_event.block_hashes == [
        kv_cache_utils.maybe_convert_block_hash(req.block_hashes[1])
    ]
    assert stored_event.parent_block_hash == kv_cache_utils.maybe_convert_block_hash(
        req.block_hashes[0]
    )
    assert stored_event.token_ids == req.all_token_ids[hash_block_size:]
    assert stored_event.block_size == 4
    assert stored_event.group_idx == kv_cache_group_id
    assert stored_event.session_id == "agent-session-partial"

    duplicate_entry_hash = pool.cache_partial_block(
        request=req,
        block=block,
        num_tokens=hash_block_size * 2,
        kv_cache_group_id=kv_cache_group_id,
        block_size=block_size,
    )
    assert duplicate_entry_hash == partial_entry_hash
    assert pool.take_events() == []

    pool.free_blocks([block])
    pool.get_new_blocks(1)
    events = pool.take_events()
    assert len(events) == 1
    removed_event = events[0]
    assert isinstance(removed_event, BlockRemoved)
    assert removed_event.block_hashes == stored_event.block_hashes
    assert removed_event.group_idx == kv_cache_group_id


def test_cache_partial_block_event_keeps_every_mm_feature():
    """The event window can reach into more than one multimodal feature.

    `cache_partial_block` builds the `BlockStored` extra keys over
    `[(num_hash_blocks - 1) * hash_block_size, num_tokens)`. Starting that
    scan at the last feature drops any earlier one that also reaches into the
    window, so two requests differing only in that feature would be published
    under the same key.
    """
    hash_block_size = 4
    block_size = 8
    num_tokens = 12
    # The event window is tokens [8, 12): "A" ends inside it and "B" sits
    # entirely within it.
    mm_positions = [
        PlaceholderRange(offset=6, length=3),
        PlaceholderRange(offset=10, length=2),
    ]

    pool = BlockPool(
        num_gpu_blocks=2,
        enable_caching=True,
        hash_block_size=hash_block_size,
        enable_kv_cache_events=True,
    )
    req = make_request(
        "req_partial_mm",
        prompt_token_ids=list(range(num_tokens)),
        hash_block_size=hash_block_size,
        hash_fn=sha256,
        mm_positions=mm_positions,
        mm_hashes=["A", "B"],
    )

    assert pool.cache_partial_block(
        request=req,
        block=pool.get_new_blocks(1)[0],
        num_tokens=num_tokens,
        kv_cache_group_id=0,
        block_size=block_size,
    )

    events = pool.take_events()
    assert len(events) == 1
    assert isinstance(events[0], BlockStored)
    assert events[0].extra_keys == [(("A", -2), ("B", 2))]


def test_partial_block_replacement_emits_remove_then_store_events():
    hash_block_size = 2
    block_size = 6
    kv_cache_group_id = 0
    req = make_request("0", [0, 0, 1, 1, 2, 2, 3, 3], hash_block_size, sha256)
    pool = BlockPool(
        num_gpu_blocks=3,
        enable_caching=True,
        hash_block_size=hash_block_size,
        enable_kv_cache_events=True,
    )
    blocks = pool.get_new_blocks(2)

    pool.cache_full_blocks(
        request=req,
        blocks=blocks,
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=block_size,
        kv_cache_group_id=kv_cache_group_id,
    )
    partial_hash_8 = boundary_hash(req, hash_block_size, 8)
    assert pool.cache_partial_block(
        request=req,
        block=blocks[1],
        num_tokens=8,
        kv_cache_group_id=kv_cache_group_id,
        block_size=block_size,
    )
    assert pool.get_cached_block(partial_hash_8, [kv_cache_group_id]) == [blocks[1]]
    pool.take_events()

    req.append_output_token_ids([4, 4])
    partial_hash_10 = boundary_hash(req, hash_block_size, 10)
    assert pool.cache_partial_block(
        request=req,
        block=blocks[1],
        num_tokens=10,
        kv_cache_group_id=kv_cache_group_id,
        block_size=block_size,
    )
    events = pool.take_events()

    assert len(events) == 2
    removed_event, stored_event = events
    assert isinstance(removed_event, BlockRemoved)
    assert removed_event.block_hashes == [
        kv_cache_utils.maybe_convert_block_hash(partial_hash_8)
    ]
    assert removed_event.group_idx == kv_cache_group_id
    assert isinstance(stored_event, BlockStored)
    assert stored_event.block_hashes == [
        kv_cache_utils.maybe_convert_block_hash(partial_hash_10)
    ]
    assert stored_event.parent_block_hash == kv_cache_utils.maybe_convert_block_hash(
        boundary_hash(req, hash_block_size, 8)
    )
    assert stored_event.token_ids == req.all_token_ids[8:10]
    assert stored_event.block_size == hash_block_size
    assert stored_event.group_idx == kv_cache_group_id
    assert pool.get_cached_block(partial_hash_8, [kv_cache_group_id]) is None
    assert pool.get_cached_block(partial_hash_10, [kv_cache_group_id]) == [blocks[1]]


def test_later_request_hits_cached_partial_tail():
    hash_block_size = 2
    block_size = 6
    kv_cache_group_id = 0
    cached_token_ids = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    req = make_request("0", cached_token_ids, hash_block_size, sha256)
    pool = BlockPool(
        num_gpu_blocks=3,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )
    blocks = pool.get_new_blocks(2)

    pool.cache_full_blocks(
        request=req,
        blocks=blocks,
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=block_size,
        kv_cache_group_id=kv_cache_group_id,
    )
    partial_hash_10 = boundary_hash(req, hash_block_size, 10)
    assert pool.cache_partial_block(
        request=req,
        block=blocks[1],
        num_tokens=10,
        kv_cache_group_id=kv_cache_group_id,
        block_size=block_size,
    )

    replay = make_request("1", cached_token_ids, hash_block_size, sha256)
    replay_hash_10 = boundary_hash(replay, hash_block_size, 10)
    assert replay_hash_10 == partial_hash_10
    assert pool.get_cached_block(replay_hash_10, [kv_cache_group_id]) == [blocks[1]]

    extended = make_request("2", cached_token_ids + [10], hash_block_size, sha256)
    extended_hash_10 = boundary_hash(extended, hash_block_size, 10)
    assert extended_hash_10 == partial_hash_10
    assert pool.get_cached_block(extended_hash_10, [kv_cache_group_id]) == [blocks[1]]


def test_cache_partial_block_uses_fine_grained_boundary_hash():
    hash_block_size = 2
    block_size = 6
    kv_cache_group_id = 0
    token_ids = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    req = make_request("0", token_ids, hash_block_size, sha256)
    pool = BlockPool(
        num_gpu_blocks=3,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )
    blocks = pool.get_new_blocks(2)

    pool.cache_full_blocks(
        request=req,
        blocks=blocks,
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=block_size,
        kv_cache_group_id=kv_cache_group_id,
    )

    partial_entry_hash = pool.cache_partial_block(
        request=req,
        block=blocks[1],
        num_tokens=10,
        kv_cache_group_id=kv_cache_group_id,
        block_size=block_size,
    )
    # The partial entry is keyed by the fine-grained hash at the 10-token
    # boundary, regardless of the owning group's block_size.
    expected = boundary_hash(req, hash_block_size, 10)
    assert partial_entry_hash == kv_cache_utils.make_block_hash_with_group_id(
        expected, kv_cache_group_id
    )
    assert pool.get_cached_block(expected, [kv_cache_group_id]) == [blocks[1]]


def test_cache_partial_block_requires_hash_boundary():
    hash_block_size = 2
    block_size = 4
    req = make_request("0", [0, 0, 1, 1], hash_block_size, sha256)
    pool = BlockPool(
        num_gpu_blocks=2,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )
    block = pool.get_new_blocks(1)[0]

    with pytest.raises(AssertionError):
        pool.cache_partial_block(
            request=req,
            block=block,
            num_tokens=3,
            kv_cache_group_id=0,
            block_size=block_size,
        )


def test_cache_partial_block_duplicate_checks_all_blocks_for_hash():
    hash_block_size = 2
    block_size = 4
    kv_cache_group_id = 0
    req = make_request("0", [0, 0, 1, 1], hash_block_size, sha256)
    pool = BlockPool(
        num_gpu_blocks=4,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )
    blocks = pool.get_new_blocks(2)

    first_entry_hash = pool.cache_partial_block(
        request=req,
        block=blocks[0],
        num_tokens=2,
        kv_cache_group_id=kv_cache_group_id,
        block_size=block_size,
    )
    second_entry_hash = pool.cache_partial_block(
        request=req,
        block=blocks[1],
        num_tokens=2,
        kv_cache_group_id=kv_cache_group_id,
        block_size=block_size,
    )
    assert first_entry_hash == second_entry_hash

    duplicate_entry_hash = pool.cache_partial_block(
        request=req,
        block=blocks[1],
        num_tokens=2,
        kv_cache_group_id=kv_cache_group_id,
        block_size=block_size,
    )
    assert duplicate_entry_hash == second_entry_hash
    assert pool.cached_block_hashes_by_block == {}


def test_reset_prefix_cache_clears_partial_entry_metadata():
    pool, req, blocks, partial_hash_10 = cache_full_block_and_partial_tail(
        [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    )
    full_hash = BlockHashListWithBlockSize(req.block_hashes, 2, 6)[0]

    assert pool.get_cached_block(full_hash, [0]) == [blocks[0]]
    assert pool.get_cached_block(partial_hash_10, [0]) == [blocks[1]]

    pool.free_blocks(blocks)
    assert pool.reset_prefix_cache()

    assert pool.get_cached_block(full_hash, [0]) is None
    assert pool.get_cached_block(partial_hash_10, [0]) is None
    assert pool.cached_block_hashes_by_block == {}


@pytest.mark.parametrize("dcp_world_size", [1, 2, 4])
def test_evict_cached_block_removes_full_hash_and_partial_entry(
    dcp_world_size: int,
):
    block_size = 6 * dcp_world_size
    partial_num_tokens = 2 * block_size - 2
    pool, req, blocks, partial_hash = cache_full_block_and_partial_tail(
        list(range(partial_num_tokens)), block_size=block_size
    )
    full_hash = BlockHashListWithBlockSize(req.block_hashes, 2, block_size)[0]

    assert pool.get_cached_block(full_hash, [0]) == [blocks[0]]
    assert pool.get_cached_block(partial_hash, [0]) == [blocks[1]]

    pool.evict_blocks({blocks[0].block_id, blocks[1].block_id})

    assert pool.get_cached_block(full_hash, [0]) is None
    assert pool.get_cached_block(partial_hash, [0]) is None
    assert pool.cached_block_hashes_by_block == {}


@pytest.mark.parametrize("dcp_world_size", [1, 2, 4])
def test_partial_block_promotes_to_direct_full_block_hash(dcp_world_size: int):
    hash_block_size = 2
    block_size = 6 * dcp_world_size
    kv_cache_group_id = 0
    partial_num_tokens = 2 * block_size - hash_block_size
    token_ids = list(range(partial_num_tokens))
    req = make_request("0", token_ids, hash_block_size, sha256)
    pool = BlockPool(
        num_gpu_blocks=3,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )
    blocks = pool.get_new_blocks(2)

    pool.cache_full_blocks(
        request=req,
        blocks=blocks,
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=block_size,
        kv_cache_group_id=kv_cache_group_id,
    )
    partial_hash = boundary_hash(req, hash_block_size, partial_num_tokens)
    assert pool.cache_partial_block(
        request=req,
        block=blocks[1],
        num_tokens=partial_num_tokens,
        kv_cache_group_id=kv_cache_group_id,
        block_size=block_size,
    )
    assert pool.get_cached_block(partial_hash, [kv_cache_group_id]) == [blocks[1]]

    req.append_output_token_ids(list(range(partial_num_tokens, 2 * block_size)))
    full_hashes = BlockHashListWithBlockSize(
        req.block_hashes, hash_block_size, block_size
    )
    promoted_full_hash = full_hashes[1]
    assert promoted_full_hash == req.block_hashes[2 * block_size // hash_block_size - 1]

    pool.cache_full_blocks(
        request=req,
        blocks=blocks,
        num_cached_blocks=1,
        num_full_blocks=2,
        block_size=block_size,
        kv_cache_group_id=kv_cache_group_id,
    )
    assert pool.get_cached_block(promoted_full_hash, [kv_cache_group_id]) == [blocks[1]]
    assert pool.get_cached_block(partial_hash, [kv_cache_group_id]) is None


def _event_hashes(events) -> list[list[bytes]]:
    return [list(event.block_hashes) for event in events]


def test_duplicate_partial_tail_emits_paired_store_and_remove():
    hash_block_size = 2
    block_size = 6
    kv_cache_group_id = 0
    token_ids = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    pool = BlockPool(
        num_gpu_blocks=6,
        enable_caching=True,
        hash_block_size=hash_block_size,
        enable_kv_cache_events=True,
    )
    req = make_request("0", token_ids, hash_block_size, sha256)
    blocks = pool.get_new_blocks(2)
    pool.cache_full_blocks(
        request=req,
        blocks=blocks,
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=block_size,
        kv_cache_group_id=kv_cache_group_id,
    )
    partial_hash_10 = boundary_hash(req, hash_block_size, 10)
    assert pool.cache_partial_block(
        request=req,
        block=blocks[1],
        num_tokens=10,
        kv_cache_group_id=kv_cache_group_id,
        block_size=block_size,
    )

    # The second request skips the prefix-cache lookup, so it caches the same
    # full block and partial tail again as duplicate copies.
    replay = make_request("1", token_ids, hash_block_size, sha256)
    replay.sampling_params.skip_reading_prefix_cache = True
    replay_blocks = pool.get_new_blocks(2)
    pool.cache_full_blocks(
        request=replay,
        blocks=replay_blocks,
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=block_size,
        kv_cache_group_id=kv_cache_group_id,
    )
    assert pool.cache_partial_block(
        request=replay,
        block=replay_blocks[1],
        num_tokens=10,
        kv_cache_group_id=kv_cache_group_id,
        block_size=block_size,
    )

    stored = pool.take_events()
    assert [isinstance(event, BlockStored) for event in stored] == [True, True]
    stored_hashes = [
        block_hash for hashes in _event_hashes(stored) for block_hash in hashes
    ]
    full_hash = kv_cache_utils.maybe_convert_block_hash(
        BlockHashListWithBlockSize(req.block_hashes, hash_block_size, block_size)[0]
    )
    partial_hash = kv_cache_utils.maybe_convert_block_hash(partial_hash_10)
    assert stored_hashes.count(full_hash) == 1
    assert stored_hashes.count(partial_hash) == 1
    assert len(stored_hashes) == len(set(stored_hashes))

    # Evicting the first copy leaves the surviving copy mapped and silent.
    pool.evict_blocks({blocks[1].block_id})
    assert pool.take_events() == []
    assert pool.get_cached_block(partial_hash_10, [kv_cache_group_id]) == [
        replay_blocks[1]
    ]

    # Evicting the last copy emits the single paired BlockRemoved.
    pool.evict_blocks({replay_blocks[1].block_id})
    removed = pool.take_events()
    assert _event_hashes(removed) == [[partial_hash]]
    assert isinstance(removed[0], BlockRemoved)

    # The duplicate full blocks pair the same way when the last copy goes.
    pool.evict_blocks({blocks[0].block_id})
    assert pool.take_events() == []
    pool.evict_blocks({replay_blocks[0].block_id})
    removed = pool.take_events()
    assert isinstance(removed[0], BlockRemoved)
    assert _event_hashes(removed) == [[full_hash]]


def test_duplicate_full_blocks_emit_paired_store_and_remove():
    block_size = 4
    token_ids = list(range(8))
    pool = BlockPool(
        num_gpu_blocks=8,
        enable_caching=True,
        hash_block_size=block_size,
        enable_kv_cache_events=True,
    )
    req = make_request("0", token_ids, block_size, sha256)
    blocks = pool.get_new_blocks(2)
    pool.cache_full_blocks(
        request=req,
        blocks=blocks,
        num_cached_blocks=0,
        num_full_blocks=2,
        block_size=block_size,
        kv_cache_group_id=0,
    )
    stored = pool.take_events()
    assert len(stored) == 1
    assert isinstance(stored[0], BlockStored)
    stored_hashes = _event_hashes(stored)[0]

    # A second request that skips the prefix-cache lookup caches the same
    # blocks but must not announce them again.
    replay = make_request("1", token_ids, block_size, sha256)
    replay.sampling_params.skip_reading_prefix_cache = True
    replay_blocks = pool.get_new_blocks(2)
    pool.cache_full_blocks(
        request=replay,
        blocks=replay_blocks,
        num_cached_blocks=0,
        num_full_blocks=2,
        block_size=block_size,
        kv_cache_group_id=0,
    )
    assert pool.take_events() == []

    pool.evict_blocks({block.block_id for block in blocks})
    assert pool.take_events() == []

    pool.evict_blocks({block.block_id for block in replay_blocks})
    removed = pool.take_events()
    assert len(removed) == 2
    assert all(isinstance(event, BlockRemoved) for event in removed)
    removed_hashes = [h for hashes in _event_hashes(removed) for h in hashes]
    assert sorted(removed_hashes) == sorted(stored_hashes)


def test_duplicate_prefix_announces_only_new_suffix():
    block_size = 4
    pool = BlockPool(
        num_gpu_blocks=8,
        enable_caching=True,
        hash_block_size=block_size,
        enable_kv_cache_events=True,
    )
    req = make_request("0", list(range(4)), block_size, sha256)
    pool.cache_full_blocks(
        request=req,
        blocks=pool.get_new_blocks(1),
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=block_size,
        kv_cache_group_id=0,
    )
    original_block = pool.take_events()[0].block_hashes

    replay = make_request("1", list(range(8)), block_size, sha256)
    replay.sampling_params.skip_reading_prefix_cache = True
    pool.cache_full_blocks(
        request=replay,
        blocks=pool.get_new_blocks(2),
        num_cached_blocks=0,
        num_full_blocks=2,
        block_size=block_size,
        kv_cache_group_id=0,
    )
    stored = pool.take_events()
    assert len(stored) == 1
    assert isinstance(stored[0], BlockStored)
    assert original_block not in stored[0].block_hashes
    assert stored[0].block_hashes == [
        kv_cache_utils.maybe_convert_block_hash(replay.block_hashes[1])
    ]
    assert stored[0].parent_block_hash == original_block[0]
    assert stored[0].token_ids == list(range(4, 8))


def test_block_mask_splits_events_into_aligned_runs():
    block_size = 4
    token_ids = list(range(24))
    pool = BlockPool(
        num_gpu_blocks=16,
        enable_caching=True,
        hash_block_size=block_size,
        enable_kv_cache_events=True,
    )
    first = make_request("0", token_ids[:block_size], block_size, sha256)
    pool.cache_full_blocks(
        request=first,
        blocks=pool.get_new_blocks(1),
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=block_size,
        kv_cache_group_id=0,
    )
    first_events = pool.take_events()
    assert len(first_events) == 1
    assert isinstance(first_events[0], BlockStored)
    assert len(first_events[0].block_hashes) == 1

    replay = make_request("1", token_ids, block_size, sha256)
    replay.sampling_params.skip_reading_prefix_cache = True
    pool.cache_full_blocks(
        request=replay,
        blocks=pool.get_new_blocks(6),
        num_cached_blocks=0,
        num_full_blocks=6,
        block_size=block_size,
        kv_cache_group_id=0,
        block_mask=[True, True, True, False, True, True],
    )

    stored = pool.take_events()
    assert len(stored) == 2
    assert all(isinstance(event, BlockStored) for event in stored)
    external_hashes = [
        kv_cache_utils.maybe_convert_block_hash(block_hash)
        for block_hash in replay.block_hashes
    ]

    # Block 0 is already cached and block 3 is masked out, so the new hashes
    # are announced as two runs of adjacent blocks.
    expected_runs = [(1, 3), (4, 6)]
    for event, (start_block, end_block) in zip(stored, expected_runs):
        assert list(event.block_hashes) == external_hashes[start_block:end_block]
        assert event.parent_block_hash == external_hashes[start_block - 1]
        assert event.block_size == block_size
        assert (
            event.token_ids
            == token_ids[start_block * block_size : end_block * block_size]
        )
        assert len(event.token_ids) == len(event.block_hashes) * event.block_size
