# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fine-grained partial prefix-cache hits for hybrid (full attention + mamba
"align") models: scheduler chunk splitting, partial tail registration, CoW
on partial hits, and same-step deferral."""

from math import lcm
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tests.v1.core.test_prefix_caching import make_kv_cache_manager, make_request
from tests.v1.core.utils import new_kv_cache_group
from vllm.distributed.kv_transfer.kv_connector.v1.base import SupportsHMA
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_coordinator import HybridKVCacheCoordinator
from vllm.v1.core.kv_cache_utils import (
    BlockHashListWithBlockSize,
    KVCacheBlockCopy,
    get_block_hash,
    get_group_id,
    init_none_hash,
    resolve_cache_hit_alignment_tokens,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    DFlashSlidingWindowManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
    get_reusable_prefix_length,
    is_mamba_prefill_checkpoint_valid,
)
from vllm.v1.request import RequestStatus


@pytest.fixture(autouse=True)
def _auto_init_hash_fn():
    init_none_hash(sha256)


def test_connector_without_divergent_hit_support_uses_common_lookup():
    common_blocks = MagicMock()
    manager = MagicMock()
    manager.get_computed_blocks.return_value = (common_blocks, 0, 0)
    scheduler = SimpleNamespace(
        connector=SimpleNamespace(
            supports_divergent_local_hybrid_hits=False,
        ),
        kv_cache_manager=manager,
    )

    result = Scheduler._get_local_prefix_cache_hit(scheduler, MagicMock())

    assert result == (common_blocks, 0, 0, False)
    manager.get_computed_blocks_for_connector.assert_not_called()


def test_capable_connector_uses_divergent_partial_hit_lookup():
    per_group_blocks = MagicMock()
    manager = MagicMock()
    manager.get_computed_blocks_for_connector.return_value = (
        per_group_blocks,
        6,
        0,
        True,
    )
    scheduler = SimpleNamespace(
        connector=SimpleNamespace(
            supports_divergent_local_hybrid_hits=True,
        ),
        kv_cache_manager=manager,
    )

    result = Scheduler._get_local_prefix_cache_hit(scheduler, MagicMock())

    assert result == (per_group_blocks, 6, 0, True)
    manager.get_computed_blocks.assert_not_called()


def drain_boundary_state_offloads(manager):
    """Drain exact boundary-state block ids offered to a connector."""
    return manager.take_boundary_state_offloads()


def make_full_mamba_manager(
    *,
    dcp_world_size: int,
    hash_block_size: int = 2,
    full_block_size: int = 4,
    mamba_block_size: int = 4,
    num_blocks: int = 32,
    num_speculative_blocks: int = 0,
    num_prefill_checkpoint_blocks: int = 0,
    prefill_checkpoint_alignment: int | None = None,
    num_hash_lookahead_tokens: int = 0,
):
    alignment = (
        (16 if prefill_checkpoint_alignment is None else prefill_checkpoint_alignment)
        if num_prefill_checkpoint_blocks > 0
        else None
    )
    mamba_group = new_kv_cache_group(
        ["mamba"],
        MambaSpec(
            block_size=mamba_block_size,
            shapes=(1, 1),
            dtypes=(torch.float32,),
        ),
        MambaManager.config(
            enable_prefix_caching=True,
            num_speculative_blocks=num_speculative_blocks,
            num_prefill_checkpoint_blocks=num_prefill_checkpoint_blocks,
            prefill_checkpoint_alignment=alignment,
        ),
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=full_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            mamba_group,
        ],
    )
    scheduler_block_size = lcm(
        full_block_size * dcp_world_size,
        mamba_block_size,
    )
    return make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        dcp_world_size=dcp_world_size,
        scheduler_block_size=scheduler_block_size,
        hash_block_size=hash_block_size,
        num_hash_lookahead_tokens=num_hash_lookahead_tokens,
    )


@pytest.mark.parametrize(
    "dcp_world_size,hash_block_size,block_size,prompt_tokens,checkpoint_blocks",
    [
        (4, 2, 2, 7, 0),
        (8, 16, 16, 512, 1),
        (8, 16, 16, 513, 1),
        *[(8, 128, 896, p, 1) for p in (127, 128, 129, 7040, 7168, 7296, 7449)],
    ],
)
@pytest.mark.parametrize("extension_tokens", [0, 32])
def test_dcp_fine_hit_retention_uses_hash_alignment(
    dcp_world_size,
    hash_block_size,
    block_size,
    prompt_tokens,
    checkpoint_blocks,
    extension_tokens,
):
    """Resends and extensions reuse the retained hash-aligned checkpoint."""
    manager = make_full_mamba_manager(
        dcp_world_size=dcp_world_size,
        hash_block_size=hash_block_size,
        full_block_size=block_size,
        mamba_block_size=block_size,
        num_blocks=128,
        num_hash_lookahead_tokens=1,
        num_speculative_blocks=4,
        num_prefill_checkpoint_blocks=checkpoint_blocks,
    )
    manager.coordinator.retention_interval = 0
    assert manager.coordinator.enable_partial_hash_hits
    scheduler = SimpleNamespace(
        block_size=block_size * dcp_world_size,
        cache_config=SimpleNamespace(block_size=block_size),
        hash_block_size=hash_block_size,
        max_num_scheduled_tokens=8192,
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
        num_hash_lookahead_tokens=1,
        mamba_partial_cache_hit=True,
        mamba_shared_prefix_checkpoint=False,
        mamba_has_prefill_checkpoint_blocks=bool(checkpoint_blocks),
        mamba_prefill_checkpoint_alignment=16,
    )
    producer = make_request(
        "producer",
        list(range(prompt_tokens)),
        hash_block_size,
        sha256,
        num_hash_lookahead_tokens=1,
    )
    while producer.num_computed_tokens < prompt_tokens:
        scheduled = Scheduler._mamba_block_aligned_split(
            scheduler, producer, prompt_tokens - producer.num_computed_tokens
        )
        assert scheduled > 0
        manager.new_step_starts()
        assert manager.allocate_slots(producer, scheduled) is not None
        producer.num_computed_tokens += scheduled
    _, retained = manager.take_mamba_prefill_checkpoints()
    manager.block_pool.free_blocks(retained)
    manager.free(producer)
    manager.new_step_starts()

    replay = make_request(
        "replay",
        list(range(prompt_tokens + extension_tokens)),
        hash_block_size,
        sha256,
        num_hash_lookahead_tokens=1,
    )
    _, hit, _ = manager.get_computed_blocks(replay)
    expected = (prompt_tokens - 1) // hash_block_size * hash_block_size
    assert hit == expected
    cached_states = {
        end
        for end in range(
            hash_block_size,
            len(producer.block_hashes) * hash_block_size + 1,
            hash_block_size,
        )
        if manager.block_pool.get_cached_block(
            producer.block_hashes[end // hash_block_size - 1], [1]
        )
        is not None
    }
    assert cached_states == ({expected} if expected else set())


@pytest.mark.parametrize("dcp_world_size", [1, 4])
def test_mamba_align_split_partial_tail_schedule(dcp_world_size: int):
    """Chunk ends with partial hits on: block-aligned chunks, one extra stop
    at the prompt's last hash boundary (registering the partial tail), then
    the remaining tokens. block=512, hash=32, prompt=10000, budget=8192:
    0 -> 8192 -> 9728 -> 9984 -> 10000."""
    block_size = 512
    scheduler_block_size = block_size * dcp_world_size
    hash_block_size = 32
    mock = SimpleNamespace(
        block_size=scheduler_block_size,
        cache_config=SimpleNamespace(block_size=block_size),
        max_num_scheduled_tokens=8192,
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
        num_hash_lookahead_tokens=0,
        hash_block_size=hash_block_size,
        dcp_world_size=dcp_world_size,
        scheduler_block_size=scheduler_block_size,
        mamba_partial_cache_hit=True,
        mamba_shared_prefix_checkpoint=False,
        mamba_has_prefill_checkpoint_blocks=False,
    )
    split = Scheduler._mamba_block_aligned_split

    req = make_request("0", [0] * 10000, hash_block_size, sha256)
    req.num_computed_tokens = 0
    assert split(self=mock, request=req, num_new_tokens=8192) == 8192
    req.num_computed_tokens = 8192
    # Stop at the last block boundary (9728).
    assert split(self=mock, request=req, num_new_tokens=1808) == 1536
    req.num_computed_tokens = 9728
    # Extra stop at the prompt's last hash boundary (9984).
    assert split(self=mock, request=req, num_new_tokens=272) == 256
    req.num_computed_tokens = 9984
    # Final 16 tokens run unchanged (no mid-block-resume stop: the next
    # block boundary is past the last block boundary).
    assert split(self=mock, request=req, num_new_tokens=16) == 16

    # Partial hits off: no extra stop, the tail runs in one chunk.
    mock.mamba_partial_cache_hit = False
    req.num_computed_tokens = 9728
    assert split(self=mock, request=req, num_new_tokens=272) == 272
    mock.mamba_partial_cache_hit = True

    # A request resumed mid-block (partial hash hit at 9984): the first chunk
    # stops at the next block boundary (10240), later chunk ends re-align.
    req2 = make_request("1", [0] * 12000, hash_block_size, sha256)
    req2.num_computed_tokens = 9984
    assert req2.num_computed_tokens % scheduler_block_size != 0
    assert split(self=mock, request=req2, num_new_tokens=2016) == 256
    req2.num_computed_tokens = 10240
    assert split(self=mock, request=req2, num_new_tokens=1000) == 512


def test_mamba_align_split_when_block_exceeds_scheduling_budget():
    """Sub-block chunks make progress only when no step can fit a full block."""
    block_size = 11392
    token_budget = 8192
    prompt_length = 30000
    mock = SimpleNamespace(
        block_size=block_size,
        cache_config=SimpleNamespace(block_size=block_size),
        max_num_scheduled_tokens=token_budget,
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
        num_hash_lookahead_tokens=0,
        hash_block_size=32,
        mamba_partial_cache_hit=False,
        mamba_shared_prefix_checkpoint=False,
        mamba_has_prefill_checkpoint_blocks=False,
    )
    req = make_request("0", [0] * prompt_length, 32, sha256)
    split = Scheduler._mamba_block_aligned_split

    mock.max_num_scheduled_tokens = block_size
    assert split(self=mock, request=req, num_new_tokens=token_budget) == 0
    mock.max_num_scheduled_tokens = token_budget

    scheduled_chunks = []
    while req.num_computed_tokens < prompt_length:
        num_new_tokens = min(token_budget, prompt_length - req.num_computed_tokens)
        num_scheduled_tokens = split(
            self=mock,
            request=req,
            num_new_tokens=num_new_tokens,
        )
        assert 0 < num_scheduled_tokens <= token_budget
        scheduled_chunks.append(num_scheduled_tokens)
        req.num_computed_tokens += num_scheduled_tokens

    assert scheduled_chunks == [8192, 3200, 8192, 3200, 7216]


def test_mamba_align_split_when_block_exceeds_long_prefill_threshold():
    """A long-prefill cap below the block size permits sub-block progress."""
    block_size = 512
    token_budget = 8192
    long_prefill_threshold = 384
    prompt_length = 1300
    mock = SimpleNamespace(
        block_size=block_size,
        cache_config=SimpleNamespace(block_size=block_size),
        max_num_scheduled_tokens=token_budget,
        scheduler_config=SimpleNamespace(
            long_prefill_token_threshold=long_prefill_threshold
        ),
        num_hash_lookahead_tokens=0,
        hash_block_size=32,
        mamba_partial_cache_hit=False,
        mamba_shared_prefix_checkpoint=False,
        mamba_has_prefill_checkpoint_blocks=False,
    )
    req = make_request("0", [0] * prompt_length, 32, sha256)
    split = Scheduler._mamba_block_aligned_split

    scheduled_chunks = []
    while req.num_computed_tokens < prompt_length:
        num_new_tokens = min(
            long_prefill_threshold,
            prompt_length - req.num_computed_tokens,
        )
        num_scheduled_tokens = split(
            self=mock,
            request=req,
            num_new_tokens=num_new_tokens,
        )
        assert 0 < num_scheduled_tokens <= long_prefill_threshold
        scheduled_chunks.append(num_scheduled_tokens)
        req.num_computed_tokens += num_scheduled_tokens

    assert scheduled_chunks == [384, 128, 384, 128, 276]


def test_hybrid_mamba_align_partial_hash_hit():
    hash_block_size = 2
    mamba_block_size = 2 * hash_block_size
    kv_cache_config = KVCacheConfig(
        num_blocks=20,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=hash_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaSpec(
                    block_size=mamba_block_size,
                    shapes=(1, 1),
                    dtypes=(torch.float32,),
                ),
                MambaManager.config(enable_prefix_caching=True),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )

    req0 = make_request("0", [0, 0, 1, 1, 2, 2, 3], hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req0)
    assert num_computed == 0
    blocks = manager.allocate_slots(req0, 6, num_computed, computed_blocks)
    assert blocks is not None
    manager.free(req0)
    manager.new_step_starts()

    partial_mamba_hash = req0.block_hashes[6 // hash_block_size - 1]
    partial_mamba_block = manager.block_pool.get_cached_block(
        partial_mamba_hash, kv_cache_group_ids=[1]
    )
    assert partial_mamba_block is not None
    assert partial_mamba_block[0].block_hash_num_tokens == 6

    req1 = make_request("1", [0, 0, 1, 1, 2, 2, 3, 3], hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req1)
    assert num_computed == 6
    assert [len(group) for group in computed_blocks.blocks] == [3, 2]

    new_blocks = manager.allocate_slots(req1, 2, num_computed, computed_blocks)
    assert new_blocks is not None
    mamba_new_block_ids = new_blocks.get_block_ids()[1]
    assert len(mamba_new_block_ids) == 1
    assert mamba_new_block_ids[0] != partial_mamba_block[0].block_id
    assert manager.get_blocks("1").get_block_ids()[1][1] == mamba_new_block_ids[0]
    assert partial_mamba_block[0].block_hash is not None
    assert get_block_hash(partial_mamba_block[0].block_hash) == partial_mamba_hash
    assert get_group_id(partial_mamba_block[0].block_hash) == 1
    assert partial_mamba_block[0].block_hash_num_tokens == 6
    copies, _ = manager.take_kv_cache_block_copies()
    assert (
        KVCacheBlockCopy(
            src_block_id=partial_mamba_block[0].block_id,
            dst_block_id=mamba_new_block_ids[0],
        )
        in copies
    )
    assert manager.get_blocks("1").blocks[1][1].block_hash_num_tokens == 8


def test_hybrid_mamba_partial_tail_owner_uses_cow_on_continue():
    hash_block_size = 2
    block_size = 2 * hash_block_size
    kv_cache_config = KVCacheConfig(
        num_blocks=24,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=hash_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaSpec(
                    block_size=block_size,
                    shapes=(1, 1),
                    dtypes=(torch.float32,),
                ),
                MambaManager.config(enable_prefix_caching=True),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )

    req0 = make_request("0", [0, 0, 1, 1, 2, 2, 3], hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req0)
    assert num_computed == 0
    assert manager.allocate_slots(req0, 6, num_computed, computed_blocks) is not None

    partial_mamba_hash = req0.block_hashes[6 // hash_block_size - 1]
    partial_mamba_block = manager.block_pool.get_cached_block(
        partial_mamba_hash, kv_cache_group_ids=[1]
    )
    assert partial_mamba_block is not None
    partial_mamba_block_id = partial_mamba_block[0].block_id
    assert manager.get_blocks("0").get_block_ids()[1][1] == partial_mamba_block_id

    req0.num_computed_tokens = 6
    req0.append_output_token_ids([3])
    new_blocks = manager.allocate_slots(req0, 1)
    assert new_blocks is not None

    # Reversed CoW for the owning request: it keeps its own block (the
    # worker's block table is append-only), and no new mamba block is handed
    # to the worker. The prefix-cache entry is moved to a private copy that
    # the queued block copy fills before the next forward.
    assert new_blocks.get_block_ids()[1] == []
    assert manager.get_blocks("0").get_block_ids()[1][1] == partial_mamba_block_id
    copies, _ = manager.take_kv_cache_block_copies()
    cow_copy = next(c for c in copies if c.src_block_id == partial_mamba_block_id)
    assert cow_copy.dst_block_id != partial_mamba_block_id
    # The source block gave up the hash; the copy target now owns the entry.
    assert partial_mamba_block[0].block_hash is None
    moved = manager.block_pool.get_cached_block(
        partial_mamba_hash, kv_cache_group_ids=[1]
    )
    assert moved is not None
    assert moved[0].block_id == cow_copy.dst_block_id
    assert get_block_hash(moved[0].block_hash) == partial_mamba_hash
    assert get_group_id(moved[0].block_hash) == 1
    assert moved[0].block_hash_num_tokens == 6


def test_partial_hit_then_internal_checkpoint_uses_distinct_mamba_blocks():
    hash_block_size = 2
    mamba_block_size = 4
    manager = make_full_mamba_manager(
        dcp_world_size=1,
        hash_block_size=hash_block_size,
        full_block_size=hash_block_size,
        mamba_block_size=mamba_block_size,
        num_prefill_checkpoint_blocks=1,
        prefill_checkpoint_alignment=hash_block_size,
    )

    owner = make_request("owner", [0, 0, 1, 1, 2, 2, 3], hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(owner)
    assert manager.allocate_slots(owner, 6, num_computed, computed_blocks) is not None
    manager.free(owner)
    manager.new_step_starts()

    partial_hash = owner.block_hashes[2]
    partial_block = manager.block_pool.get_cached_block(partial_hash, [1])
    assert partial_block is not None
    partial_block_id = partial_block[0].block_id

    replay = make_request(
        "replay",
        [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6],
        hash_block_size,
        sha256,
    )
    computed_blocks, num_computed, _ = manager.get_computed_blocks(replay)
    assert num_computed == 6

    realigned_blocks = manager.allocate_slots(replay, 2, num_computed, computed_blocks)
    assert realigned_blocks is not None
    mamba_cow_block_id = realigned_blocks.get_block_ids()[1][0]
    copies, retained = manager.take_kv_cache_block_copies()
    assert KVCacheBlockCopy(partial_block_id, mamba_cow_block_id) in copies
    manager.block_pool.free_blocks(retained)

    replay.num_computed_tokens = 8
    manager.new_step_starts()
    final_blocks = manager.allocate_slots(replay, 6)
    assert final_blocks is not None
    ckpts, retained = manager.take_mamba_prefill_checkpoints()
    offset, checkpoint_block_id = ckpts[1][replay.request_id]
    assert offset == 4
    (running_block_id,) = [b for b in final_blocks.get_block_ids()[1] if b != 0]
    assert len({mamba_cow_block_id, checkpoint_block_id, running_block_id}) == 3
    mamba_blocks = manager.get_blocks(replay.request_id).blocks[1]
    assert mamba_blocks[2].is_null
    assert mamba_blocks[3].block_id == running_block_id
    manager.block_pool.free_blocks(retained)


def test_internal_checkpoint_uses_partial_hash_lifecycle():
    hash_block_size = 16
    mamba_block_size = 32
    manager = make_full_mamba_manager(
        dcp_world_size=1,
        hash_block_size=hash_block_size,
        full_block_size=hash_block_size,
        mamba_block_size=mamba_block_size,
        num_prefill_checkpoint_blocks=1,
    )
    request = make_request("producer", list(range(120)), hash_block_size, sha256)

    new_blocks = manager.allocate_slots(request, request.num_tokens)

    assert new_blocks is not None
    ckpts, retained = manager.take_mamba_prefill_checkpoints()
    offset, checkpoint_block_id = ckpts[1][request.request_id]
    [checkpoint_block] = retained
    assert checkpoint_block.block_id == checkpoint_block_id
    assert offset == 112
    mamba_blocks = manager.get_blocks(request.request_id).blocks[1]
    assert mamba_blocks[2].is_null
    running_block = mamba_blocks[3]
    assert not running_block.is_null
    assert checkpoint_block is not running_block
    assert checkpoint_block not in mamba_blocks

    # The detached checkpoint block is cached directly at state@112.
    partial_hash = request.block_hashes[112 // hash_block_size - 1]
    partial_hit = manager.block_pool.get_cached_block(partial_hash, [1])
    assert partial_hit is not None
    assert partial_hit[0] is checkpoint_block
    assert checkpoint_block.block_hash_num_tokens == 112
    full_hash = request.block_hashes[96 // hash_block_size - 1]
    assert manager.block_pool.get_cached_block(full_hash, [1]) is None
    assert drain_boundary_state_offloads(manager) == {
        request.request_id: [(1, checkpoint_block.block_id, 112)]
    }

    manager.block_pool.free_blocks(retained)
    manager.free(request)
    manager.new_step_starts()
    replay = make_request("replay", list(range(120)), hash_block_size, sha256)
    _, num_computed, _ = manager.get_computed_blocks(replay)
    assert num_computed == 112


def _resume_mid_block(retention_interval, prompt_len):
    """A 100-token prompt caches state@96, mid Mamba block 1 (block 64); a
    request extending it to `prompt_len` hits there."""
    manager = make_full_mamba_manager(
        dcp_world_size=1,
        hash_block_size=16,
        full_block_size=16,
        mamba_block_size=64,
        num_blocks=64,
        num_prefill_checkpoint_blocks=1,
    )
    manager.coordinator.retention_interval = retention_interval
    owner = make_request("owner", list(range(100)), 16, sha256)
    assert manager.allocate_slots(owner, 100) is not None
    _, retained = manager.take_mamba_prefill_checkpoints()
    manager.block_pool.free_blocks(retained)
    manager.free(owner)
    manager.new_step_starts()
    request = make_request("resume", list(range(prompt_len)), 16, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(request)
    assert num_computed == 96
    return manager, request, computed_blocks


def _mamba_split(request, num_new_tokens, num_local_computed_tokens):
    scheduler = SimpleNamespace(
        block_size=64,
        cache_config=SimpleNamespace(block_size=64),
        hash_block_size=16,
        max_num_scheduled_tokens=8192,
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
        num_hash_lookahead_tokens=0,
        mamba_partial_cache_hit=True,
        mamba_shared_prefix_checkpoint=False,
        mamba_has_prefill_checkpoint_blocks=True,
        mamba_prefill_checkpoint_alignment=16,
    )
    return Scheduler._mamba_block_aligned_split(
        scheduler, request, num_new_tokens, num_local_computed_tokens
    )


@pytest.mark.parametrize("retention_interval", [None, 0])
def test_mid_block_resume_exports_checkpoint_into_detached_block(retention_interval):
    """Resuming at 96 and ending in the next block (150) runs in one step: the
    checkpoint (144) goes into a detached checkpoint block, leaving the resumed
    block unkeyed (never hashed as block-end state 128)."""
    manager, request, computed_blocks = _resume_mid_block(retention_interval, 150)
    assert _mamba_split(request, 54, 96) == 54
    new_blocks = manager.allocate_slots(request, 54, 96, computed_blocks)
    assert new_blocks is not None
    ckpts, retained = manager.take_mamba_prefill_checkpoints()
    offset, checkpoint_block_id = ckpts[1][request.request_id]
    assert offset == 48
    mamba_blocks = manager.get_blocks(request.request_id).blocks[1]
    assert mamba_blocks[1].block_hash is None
    assert checkpoint_block_id not in [b.block_id for b in mamba_blocks]
    hit = manager.block_pool.get_cached_block(request.block_hashes[144 // 16 - 1], [1])
    assert hit is not None and hit[0].block_id == checkpoint_block_id
    assert manager.block_pool.get_cached_block(request.block_hashes[7], [1]) is None
    manager.block_pool.free_blocks(retained)


@pytest.mark.parametrize("retention_interval", [None, 0])
def test_mid_block_resume_run_past_keeps_resumed_block_unkeyed(retention_interval):
    """Resuming at 96 and ending two blocks later, the resumed block keeps
    state@96: it must not get the full-block hash of state@128."""
    manager, request, computed_blocks = _resume_mid_block(retention_interval, 230)
    assert _mamba_split(request, 134, 96) == 134
    new_blocks = manager.allocate_slots(request, 134, 96, computed_blocks)
    assert new_blocks is not None
    ckpts, retained = manager.take_mamba_prefill_checkpoints()
    offset, checkpoint_block_id = ckpts[1][request.request_id]
    assert offset == 128
    mamba_blocks = manager.get_blocks(request.request_id).blocks[1]
    assert mamba_blocks[1].block_hash is None
    assert mamba_blocks[2].is_null
    assert manager.block_pool.get_cached_block(request.block_hashes[7], [1]) is None
    hit = manager.block_pool.get_cached_block(request.block_hashes[224 // 16 - 1], [1])
    assert hit is not None and hit[0].block_id == checkpoint_block_id
    # The stale resumed block must not reach a connector either.
    offloads = drain_boundary_state_offloads(manager).get(request.request_id, [])
    assert offloads == [(1, checkpoint_block_id, 224)]
    manager.block_pool.free_blocks(retained)


def test_running_request_resuming_mid_block_exports_detached_checkpoint():
    """A running request whose chunk stopped mid-block (96) exports its next
    chunk's checkpoint into a detached block without re-keying block 1."""
    manager = make_full_mamba_manager(
        dcp_world_size=1,
        hash_block_size=16,
        full_block_size=16,
        mamba_block_size=64,
        num_blocks=64,
        num_prefill_checkpoint_blocks=1,
    )
    request = make_request("running", list(range(150)), 16, sha256)
    assert manager.allocate_slots(request, 96) is not None
    request.num_computed_tokens = 96
    manager.new_step_starts()
    new_blocks = manager.allocate_slots(request, 54)
    assert new_blocks is not None
    ckpts, retained = manager.take_mamba_prefill_checkpoints()
    offset, checkpoint_block_id = ckpts[1][request.request_id]
    assert offset == 48
    mamba_blocks = manager.get_blocks(request.request_id).blocks[1]
    assert mamba_blocks[1].block_hash is None
    hit = manager.block_pool.get_cached_block(request.block_hashes[144 // 16 - 1], [1])
    assert hit is not None and hit[0].block_id == checkpoint_block_id
    assert manager.block_pool.get_cached_block(request.block_hashes[7], [1]) is None
    manager.block_pool.free_blocks(retained)


@pytest.mark.parametrize(("num_new", "num_accepted"), [(17, 15), (40, 40)])
def test_decode_step_resuming_mid_block_exports_no_checkpoint(num_new, num_accepted):
    """A decode step with at least a hash block of drafts can pass the
    checkpoint rule, but decode rows export none: the block gets only the
    block-end state saved once 128 tokens are committed."""
    manager = make_full_mamba_manager(
        dcp_world_size=1,
        hash_block_size=16,
        full_block_size=16,
        mamba_block_size=64,
        num_blocks=64,
        num_prefill_checkpoint_blocks=1,
    )
    request = make_request("decode", list(range(112)), 16, sha256)
    assert manager.allocate_slots(request, 112) is not None
    request.num_computed_tokens = 112
    request.append_output_token_ids([1])
    manager.new_step_starts()
    assert manager.allocate_slots(request, num_new) is not None
    request.append_output_token_ids(list(range(num_accepted)))
    request.num_computed_tokens = 112 + num_accepted
    manager.cache_blocks(request, request.num_computed_tokens)

    block = manager.get_blocks(request.request_id).blocks[1][1]
    expected = 128 if request.num_computed_tokens >= 128 else None
    assert block.block_hash_num_tokens == expected


@pytest.mark.parametrize("retention_interval", [None, 0])
@pytest.mark.parametrize("hash_block_size", [16, 32])
def test_internal_checkpoint_publication_respects_retention(
    retention_interval, hash_block_size
):
    """Publish only retained block boundaries and the final prompt checkpoint."""
    manager = make_full_mamba_manager(
        dcp_world_size=1,
        hash_block_size=hash_block_size,
        full_block_size=hash_block_size,
        mamba_block_size=32,
        num_prefill_checkpoint_blocks=1,
    )
    manager.coordinator.retention_interval = retention_interval

    request = make_request("producer", list(range(240)), hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(request)

    assert manager.allocate_slots(request, 128, num_computed, computed_blocks)
    checkpoint = 127 // hash_block_size * hash_block_size
    retained_checkpoint = checkpoint % 32 == 0 and retention_interval is None
    transient_hash = request.block_hashes[checkpoint // hash_block_size - 1]
    transient_hit = manager.block_pool.get_cached_block(transient_hash, [1])
    assert (transient_hit is not None) == retained_checkpoint
    offloads = drain_boundary_state_offloads(manager).get(request.request_id, [])
    assert any(position == checkpoint for _, _, position in offloads) == (
        retained_checkpoint
    )
    assert all(
        position % 32 == 0 and retention_interval is None for _, _, position in offloads
    )
    if retention_interval is None:
        retained_hash = request.block_hashes[128 // hash_block_size - 1]
        assert manager.block_pool.get_cached_block(retained_hash, [1]) is not None

    request.num_computed_tokens = 128
    manager.new_step_starts()

    # The final checkpoint is reusable regardless of the retention interval.
    assert manager.allocate_slots(request, 112) is not None
    prompt_checkpoint = 239 // hash_block_size * hash_block_size
    end_hash = request.block_hashes[prompt_checkpoint // hash_block_size - 1]
    assert manager.block_pool.get_cached_block(end_hash, [1]) is not None
    assert any(
        position == prompt_checkpoint
        for _, _, position in drain_boundary_state_offloads(manager).get(
            request.request_id, []
        )
    )


def test_intermediate_chunk_leaves_skipped_boundary_and_transient_uncached():
    """With retention_interval=0, an intermediate chunk [0, 128) does not
    export a transient off-boundary checkpoint (112) and never hashes skipped
    block 2 (96) as if its block-end state had been materialized.
    """
    hash_block_size = 16
    manager = make_full_mamba_manager(
        dcp_world_size=1,
        hash_block_size=hash_block_size,
        full_block_size=hash_block_size,
        mamba_block_size=32,
        num_prefill_checkpoint_blocks=1,
    )
    manager.coordinator.retention_interval = 0

    request = make_request("producer", list(range(240)), hash_block_size, sha256)
    request.shared_prefix_boundary = 96
    computed_blocks, num_computed, _ = manager.get_computed_blocks(request)
    new_blocks = manager.allocate_slots(request, 128, num_computed, computed_blocks)
    assert new_blocks is not None
    ckpts, _ = manager.take_mamba_prefill_checkpoints()
    assert not ckpts
    boundary_hash = request.block_hashes[96 // hash_block_size - 1]
    assert manager.block_pool.get_cached_block(boundary_hash, [1]) is None
    transient_hash = request.block_hashes[112 // hash_block_size - 1]
    assert manager.block_pool.get_cached_block(transient_hash, [1]) is None


@pytest.mark.parametrize("prompt_len", [120, 104, 96])
def test_prompt_end_checkpoint_survives_block_aligned_cache_count(prompt_len):
    """At the default match unit the hybrid coordinator hands `cache_blocks`
    a block-aligned token count, which is below the prompt length whenever the
    prompt is not block-aligned. The prompt-end checkpoint is the replay
    boundary and must stay published under retention_interval=0; only a
    mid-prompt checkpoint is transient.
    """
    hash_block_size = mamba_block_size = 32
    manager = make_full_mamba_manager(
        dcp_world_size=1,
        hash_block_size=hash_block_size,
        full_block_size=hash_block_size,
        mamba_block_size=mamba_block_size,
        num_prefill_checkpoint_blocks=1,
    )
    manager.coordinator.retention_interval = 0
    assert not manager.coordinator.enable_partial_hash_hits

    request = make_request("producer", list(range(prompt_len)), hash_block_size, sha256)
    assert manager.allocate_slots(request, request.num_tokens) is not None
    checkpoint_position = get_reusable_prefix_length(
        prompt_len,
        num_hash_lookahead_tokens=0,
        alignment_tokens=hash_block_size,
    )
    checkpoint_hash = request.block_hashes[checkpoint_position // hash_block_size - 1]
    hit = manager.block_pool.get_cached_block(checkpoint_hash, [1])
    assert hit is not None
    assert hit[0].block_hash_num_tokens == checkpoint_position

    _, retained = manager.take_mamba_prefill_checkpoints()
    manager.block_pool.free_blocks(retained)
    manager.free(request)
    replay = make_request("replay", list(range(prompt_len)), hash_block_size, sha256)
    _, num_computed, _ = manager.get_computed_blocks(replay)
    assert num_computed == checkpoint_position


@pytest.mark.parametrize("retention_interval,reserved", [(None, True), (0, False)])
def test_intermediate_chunk_checkpoint_reserved_only_under_dense_retention(
    retention_interval, reserved
):
    """A checkpoint inside a chunk that does not finish the prefill is only
    publishable under dense retention. With retention_interval=0 it would be
    evicted as transient, so the block is not reserved in the first place;
    the prefill-end checkpoint is reserved either way.
    """
    hash_block_size = 16
    manager = make_full_mamba_manager(
        dcp_world_size=1,
        hash_block_size=hash_block_size,
        full_block_size=hash_block_size,
        mamba_block_size=32,
        num_prefill_checkpoint_blocks=1,
    )
    manager.coordinator.retention_interval = retention_interval

    request = make_request("producer", list(range(240)), hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(request)
    free_before = manager.block_pool.get_num_free_blocks()

    # Mid-prompt chunk: under dense retention the full block boundary (96) is
    # exported; under retention_interval=0 no checkpoint block is allocated.
    chunk1 = manager.allocate_slots(request, 128, num_computed, computed_blocks)
    assert chunk1 is not None
    ckpts1, retained1 = manager.take_mamba_prefill_checkpoints()
    assert (1 in ckpts1) == reserved
    allocated = free_before - manager.block_pool.get_num_free_blocks()
    assert allocated == 128 // hash_block_size + 1 + int(reserved)
    manager.block_pool.free_blocks(retained1)

    request.num_computed_tokens = 128
    manager.new_step_starts()
    # Final chunk: the prefill-end checkpoint at 224 is reserved either way.
    chunk2 = manager.allocate_slots(request, 112)
    assert chunk2 is not None
    ckpts2, retained2 = manager.take_mamba_prefill_checkpoints()
    assert ckpts2[1][request.request_id][0] == 224 - 128
    end_hash = request.block_hashes[224 // hash_block_size - 1]
    assert manager.block_pool.get_cached_block(end_hash, [1]) is not None
    manager.block_pool.free_blocks(retained2)


def test_hash_aligned_query_end_uses_regular_partial_tail():
    hash_block_size = 2
    mamba_block_size = 4
    manager = make_full_mamba_manager(
        dcp_world_size=1,
        hash_block_size=hash_block_size,
        full_block_size=hash_block_size,
        mamba_block_size=mamba_block_size,
        num_prefill_checkpoint_blocks=1,
    )
    request = make_request("producer", list(range(15)), hash_block_size, sha256)

    new_blocks = manager.allocate_slots(request, 14)

    assert new_blocks is not None
    ckpts, _ = manager.take_mamba_prefill_checkpoints()
    assert not ckpts
    mamba_blocks = manager.get_blocks(request.request_id).blocks[1]
    assert sum(not block.is_null for block in mamba_blocks) == 1

    partial_hash = request.block_hashes[14 // hash_block_size - 1]
    cached = manager.block_pool.get_cached_block(partial_hash, [1])
    assert cached is not None
    assert cached[0] is mamba_blocks[14 // mamba_block_size]
    assert cached[0].block_hash_num_tokens == 14


@pytest.mark.parametrize("case", ["local", "local_junction", "external"])
def test_mid_block_resume_running_past_block_end_does_not_cache_it(case):
    """A prefill chunk that resumes inside a Mamba block and runs past its end
    leaves that block at the resume state, so it must not get the full-block
    hash (nor be offered to a connector as the block-end state)."""
    hash_block_size, mamba_block_size, mamba_group = 16, 64, 1
    manager = make_full_mamba_manager(
        dcp_world_size=1,
        hash_block_size=hash_block_size,
        full_block_size=hash_block_size,
        mamba_block_size=mamba_block_size,
        num_blocks=128,
        num_prefill_checkpoint_blocks=1,
    )
    # "local_junction": default sparse retention, where block 1 is retained
    # because 128 is the shared-prefix junction left by a sibling; the junction
    # stop ends the chunk there, so block 1 does get state@128.
    manager.coordinator.retention_interval = 0 if case == "local_junction" else None
    scheduler = SimpleNamespace(
        block_size=mamba_block_size,
        cache_config=SimpleNamespace(block_size=mamba_block_size),
        hash_block_size=hash_block_size,
        max_num_scheduled_tokens=8192,
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
        num_hash_lookahead_tokens=0,
        mamba_partial_cache_hit=True,
        mamba_shared_prefix_checkpoint=False,
        mamba_has_prefill_checkpoint_blocks=True,
        mamba_prefill_checkpoint_alignment=16,
    )
    tokens = list(range(1000, 1300))

    def prefill(request_id, prompt, num_external=0):
        request = make_request(request_id, prompt, hash_block_size, sha256)
        computed, num_hit, junction = manager.get_computed_blocks(request)
        request.shared_prefix_boundary = junction
        start = num_hit + num_external
        num_new = Scheduler._mamba_block_aligned_split(
            scheduler, request, len(prompt) - start, num_hit, num_external
        )
        chunks = [(start, num_new)]
        assert (
            manager.allocate_slots(
                request,
                num_new,
                num_hit,
                computed,
                num_external_computed_tokens=num_external,
            )
            is not None
        )
        request.num_computed_tokens = start + num_new
        while request.num_computed_tokens < len(prompt):
            manager.new_step_starts()
            start = request.num_computed_tokens
            num_new = Scheduler._mamba_block_aligned_split(
                scheduler, request, len(prompt) - start
            )
            chunks.append((start, num_new))
            assert manager.allocate_slots(request, num_new) is not None
            request.num_computed_tokens = start + num_new
        manager.new_step_starts()
        return request, num_hit, chunks

    if case == "local_junction":
        manager.free(prefill("sibling", tokens[:130] + [7] * 40)[0])
    if case != "external":
        manager.free(prefill("owner", tokens[:100])[0])  # caches state@96
    drain_boundary_state_offloads(manager)

    # Resume at 96, inside block 1 = [64, 128). With an internal checkpoint
    # column past the resume block, the split runs [96, 230) in one step.
    resume, num_hit, chunks = prefill(
        "resume", tokens[:230], num_external=96 if case == "external" else 0
    )
    assert num_hit == (0 if case == "external" else 96)
    if case == "local_junction":
        assert chunks == [(96, 32), (128, 102)]
    else:
        assert chunks == [(96, 134)]
    resumed_block = manager.get_blocks("resume").blocks[mamba_group][1]
    offloads = drain_boundary_state_offloads(manager).get("resume", [])
    manager.free(resume)
    manager.new_step_starts()

    cached_at_block_end = case == "local_junction"
    assert (resumed_block.block_hash_num_tokens == 128) == cached_at_block_end
    assert (
        (mamba_group, resumed_block.block_id, 128) in offloads
    ) == cached_at_block_end
    probe = make_request("probe", tokens[:128] + [9] * 16, hash_block_size, sha256)
    _, num_hit, _ = manager.get_computed_blocks(probe)
    assert num_hit == {"local": 96, "local_junction": 128, "external": 0}[case]


def test_external_mamba_hit_same_block_uses_running_cow_on_continue():
    """An external mid-block hit must become a running request even when its
    first continuation does not need another Mamba block."""
    hash_block_size = 2
    mamba_block_size = 4 * hash_block_size
    kv_cache_config = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=hash_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaSpec(
                    block_size=mamba_block_size,
                    shapes=(1, 1),
                    dtypes=(torch.float32,),
                ),
                MambaManager.config(enable_prefix_caching=True),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )

    request = make_request("0", [0] * 15, hash_block_size, sha256)
    loaded_blocks = manager.allocate_slots(
        request,
        num_new_tokens=0,
        num_external_computed_tokens=10,
        delay_cache_blocks=True,
    )
    assert loaded_blocks is not None

    request.num_computed_tokens = 10
    first_step_blocks = manager.allocate_slots(request, num_new_tokens=4)
    assert first_step_blocks is not None

    source_block_id = manager.get_blocks("0").get_block_ids()[1][1]
    partial_hash = request.block_hashes[14 // hash_block_size - 1]
    partial_block = manager.block_pool.get_cached_block(
        partial_hash, kv_cache_group_ids=[1]
    )
    assert partial_block is not None
    assert partial_block[0].block_id == source_block_id

    request.num_computed_tokens = 14
    continuation_blocks = manager.allocate_slots(request, num_new_tokens=1)
    assert continuation_blocks is not None

    assert continuation_blocks.get_block_ids()[1] == []
    assert manager.get_blocks("0").get_block_ids()[1][1] == source_block_id
    copies, _ = manager.take_kv_cache_block_copies()
    cow_copy = next(c for c in copies if c.src_block_id == source_block_id)
    assert cow_copy.dst_block_id != source_block_id

    moved = manager.block_pool.get_cached_block(partial_hash, kv_cache_group_ids=[1])
    assert moved is not None
    assert moved[0].block_id == cow_copy.dst_block_id


def test_boundary_state_offloads_returns_cow_target():
    """Boundary hand-offs expose aligned snapshots and the partial-tail CoW
    target, never the overwritten CoW source."""
    hash_block_size = 2
    block_size = 2 * hash_block_size
    kv_cache_config = KVCacheConfig(
        num_blocks=24,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=hash_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaSpec(
                    block_size=block_size,
                    shapes=(1, 1),
                    dtypes=(torch.float32,),
                ),
                MambaManager.config(
                    enable_prefix_caching=True,
                    num_prefill_checkpoint_blocks=1,
                ),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )

    req0 = make_request("0", [0, 0, 1, 1, 2, 2, 3], hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req0)
    assert manager.allocate_slots(req0, 6, num_computed, computed_blocks) is not None

    # The final hash-aligned boundary uses the regular partial-tail path rather
    # than allocating an internal checkpoint at the query end.
    assert drain_boundary_state_offloads(manager) == {}

    partial_mamba_hash = req0.block_hashes[6 // hash_block_size - 1]
    source_block = manager.block_pool.get_cached_block(
        partial_mamba_hash, kv_cache_group_ids=[1]
    )
    assert source_block is not None
    source_block_id = source_block[0].block_id

    # Step B: the producer continues, triggering the CoW X->Y.
    req0.num_computed_tokens = 6
    req0.append_output_token_ids([3])
    assert manager.allocate_slots(req0, 1) is not None

    offloads = drain_boundary_state_offloads(manager)
    assert list(offloads.keys()) == ["0"]
    assert len(offloads["0"]) == 1
    group_id, block_id, boundary_tokens = offloads["0"][0]
    assert group_id == 1  # the mamba group
    assert boundary_tokens == 6
    copies, retained = manager.take_kv_cache_block_copies()
    cow_copy = next(c for c in copies if c.src_block_id == source_block_id)
    # The offload points at the durable CoW target Y, not the overwritten X.
    assert block_id == cow_copy.dst_block_id
    assert block_id != source_block_id
    # Draining clears it.
    assert manager.take_boundary_state_offloads() == {}
    # CoW consumed the producer marker, so finishing cannot emit the same
    # boundary a second time.
    assert manager.finalize_partial_tail_offloads(req0) == []

    manager.block_pool.free_blocks(retained)
    manager.free(req0)


@pytest.mark.parametrize("num_prompt_tokens", [5, 7])
def test_same_step_grown_chunk_unkeys_its_first_end(num_prompt_tokens):
    """The scheduler's leftover-budget fill grows a chunk past the prompt
    boundary its first allocation keyed in the same step: a full block at 5
    tokens, a partial tail at 7. Forward never writes that state into the
    keyed block, so the grown chunk's checkpoint is the only block and hand-off
    for the boundary."""
    hash_block_size = 2
    manager = make_full_mamba_manager(
        dcp_world_size=1,
        hash_block_size=hash_block_size,
        full_block_size=hash_block_size,
        num_prefill_checkpoint_blocks=1,
        prefill_checkpoint_alignment=hash_block_size,
    )
    prompt = [i // hash_block_size for i in range(num_prompt_tokens)]
    req0 = make_request("0", prompt, hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req0)
    assert manager.allocate_slots(req0, 2, num_computed, computed_blocks) is not None
    req0.num_computed_tokens = 2
    manager.new_step_starts()

    boundary = num_prompt_tokens - 1
    assert manager.allocate_slots(req0, boundary - 2) is not None
    boundary_hash = req0.block_hashes[boundary // hash_block_size - 1]
    [keyed] = manager.block_pool.get_cached_block(boundary_hash, [1])
    # Same step (num_computed_tokens unchanged): grow to the prompt end.
    assert manager.allocate_slots(req0, num_prompt_tokens - 2) is not None

    copies, retained = manager.take_kv_cache_block_copies()
    assert all(c.src_block_id != keyed.block_id for c in copies)
    [(group_id, block_id, num_tokens)] = drain_boundary_state_offloads(manager)["0"]
    assert (group_id, num_tokens) == (1, boundary)
    assert block_id != keyed.block_id and keyed.block_hash is None
    [cached] = manager.block_pool.get_cached_block(boundary_hash, [1])
    assert cached.block_id == block_id

    manager.block_pool.free_blocks(retained)
    manager.free(req0)


def test_finished_partial_tail_uses_table_source_once():
    """A finish without another allocation hands off the unchanged table block."""
    hash_block_size = 2
    block_size = 2 * hash_block_size
    kv_cache_config = KVCacheConfig(
        num_blocks=24,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=hash_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaSpec(
                    block_size=block_size,
                    shapes=(1, 1),
                    dtypes=(torch.float32,),
                ),
                MambaManager.config(enable_prefix_caching=True),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )

    req0 = make_request("0", [0, 0, 1, 1, 2, 2, 3], hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req0)
    assert manager.allocate_slots(req0, 6, num_computed, computed_blocks) is not None
    source_block_id = manager.get_blocks("0").get_block_ids()[1][1]

    req0.num_computed_tokens = 6
    offloads = manager.finalize_partial_tail_offloads(req0)

    assert offloads == [(1, source_block_id, 6)]
    assert manager.finalize_partial_tail_offloads(req0) == []
    assert manager.take_boundary_state_offloads() == {}

    # A table state that advanced beyond the boundary is unsafe and is
    # consumed without producing a handoff.
    advanced_manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )
    req1 = make_request("1", [0, 0, 1, 1, 2, 2, 3], hash_block_size, sha256)
    computed_blocks, num_computed, _ = advanced_manager.get_computed_blocks(req1)
    assert (
        advanced_manager.allocate_slots(req1, 6, num_computed, computed_blocks)
        is not None
    )
    req1.num_computed_tokens = 7
    assert advanced_manager.finalize_partial_tail_offloads(req1) == []
    assert advanced_manager.finalize_partial_tail_offloads(req1) == []


def test_connector_finish_registers_partial_tail_before_cleanup():
    class _Connector(SupportsHMA):
        def register_finished_partial_tail(self, request, block_ids, offloads):
            self.registered = (request, block_ids, offloads)
            return True

        def request_finished_all_groups(self, request, block_ids):
            return False, None

    scheduler = object.__new__(Scheduler)
    connector = _Connector()
    scheduler.connector = connector
    scheduler.kv_checksum = None
    scheduler.vllm_config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(is_kv_producer=True)
    )
    scheduler.kv_cache_manager = MagicMock()
    scheduler.kv_cache_manager.finalize_partial_tail_offloads.return_value = [
        (1, 9, 12)
    ]
    scheduler.kv_cache_manager.get_block_ids_for_computed_tokens.return_value = (
        [3],
        [9],
    )
    request = SimpleNamespace(
        request_id="0",
        status=RequestStatus.FINISHED_STOPPED,
        num_computed_tokens=12,
        num_in_flight_tokens=0,
        num_prompt_tokens=12,
    )

    delay_free, kv_xfer_params = scheduler._connector_finished(request)

    assert delay_free is True
    assert kv_xfer_params is None
    assert connector.registered == (
        request,
        ([3], [9]),
        [(1, 9, 12)],
    )
    scheduler.kv_cache_manager.remove_skipped_blocks.assert_called_once()


def test_boundary_state_offload_dropped_when_request_freed_before_drain():
    """A hand-off recorded in the same scheduling pass as the request's death
    must not be drained: its release hook has already run, so draining would
    leak a pinned block."""
    hash_block_size = 2
    block_size = 2 * hash_block_size
    kv_cache_config = KVCacheConfig(
        num_blocks=24,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=hash_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaSpec(
                    block_size=block_size,
                    shapes=(1, 1),
                    dtypes=(torch.float32,),
                ),
                MambaManager.config(enable_prefix_caching=True),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )
    req0 = make_request("0", [0, 0, 1, 1, 2, 2], hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req0)
    assert manager.allocate_slots(req0, 6, num_computed, computed_blocks) is not None
    req0.num_computed_tokens = 6
    req0.append_output_token_ids([3])
    assert manager.allocate_slots(req0, 1) is not None

    # The request dies (preempt/abort) before the scheduler drains.
    manager.block_pool.free_blocks(manager.pop_blocks_for_free(req0))
    assert manager.take_boundary_state_offloads() == {}


def test_boundary_state_offloads_block_aligned_prompt():
    """A prompt ending on a block boundary registers no CoW partial tail; its
    boundary state block is handed off as a snapshot instead (once)."""
    hash_block_size = 2
    block_size = 2 * hash_block_size
    kv_cache_config = KVCacheConfig(
        num_blocks=24,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=hash_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaSpec(
                    block_size=block_size,
                    shapes=(1, 1),
                    dtypes=(torch.float32,),
                ),
                MambaManager.config(enable_prefix_caching=True),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )

    # 4-token prompt ends exactly on the mamba block boundary (block_size=4).
    req0 = make_request("0", [0, 0, 1, 1], hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req0)
    assert manager.allocate_slots(req0, 4, num_computed, computed_blocks) is not None
    mamba_blocks = manager.coordinator.single_type_managers[1].req_to_blocks["0"]
    ((group_id, block_id, boundary),) = drain_boundary_state_offloads(manager)["0"]
    assert group_id == 1
    assert boundary == block_size
    assert block_id == mamba_blocks[0].block_id

    req0.num_computed_tokens = 4
    req0.append_output_token_ids([2])
    assert manager.allocate_slots(req0, 1) is not None
    # The boundary was already handed off; decoding emits nothing new.
    assert manager.take_boundary_state_offloads() == {}


def test_truncate_computed_blocks_preserves_sparse_prefix_positions():
    """truncate_computed_blocks slices each group by its own block size,
    keeps null placeholders in the retained prefix, and leaves the original
    lookup result untouched (pure view, no refcount changes)."""
    hash_block_size = 2
    kv_cache_config = KVCacheConfig(
        num_blocks=24,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=hash_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaSpec(
                    block_size=2 * hash_block_size,
                    shapes=(1, 1),
                    dtypes=(torch.float32,),
                ),
                MambaManager.config(enable_prefix_caching=True),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )
    producer = make_request("producer", [0, 0, 1, 1, 2, 2, 3], hash_block_size, sha256)
    blocks, num_computed, _ = manager.get_computed_blocks(producer)
    assert manager.allocate_slots(producer, 6, num_computed, blocks) is not None
    manager.free(producer)
    manager.new_step_starts()

    consumer = make_request(
        "consumer", [0, 0, 1, 1, 2, 2, 3, 3], hash_block_size, sha256
    )
    blocks, num_computed, _ = manager.get_computed_blocks(consumer)
    assert num_computed == 6
    assert [len(group) for group in blocks.blocks] == [3, 2]
    assert blocks.blocks[1][0].is_null

    truncated = manager.truncate_computed_blocks(blocks, 4)

    assert [len(group) for group in truncated.blocks] == [2, 1]
    assert truncated.blocks[1][0].is_null
    assert [len(group) for group in blocks.blocks] == [3, 2]


def test_truncate_computed_blocks_allows_short_mamba_group_only():
    """External state may replace a short Mamba hit, but other groups must
    cover the aligned local endpoint."""
    hash_block_size = 2
    kv_cache_config = KVCacheConfig(
        num_blocks=24,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=hash_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaSpec(
                    block_size=2 * hash_block_size,
                    shapes=(1, 1),
                    dtypes=(torch.float32,),
                ),
                MambaManager.config(enable_prefix_caching=True),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )
    producer = make_request("producer", [0, 0, 1, 1, 2, 2, 3], hash_block_size, sha256)
    blocks, num_computed, _ = manager.get_computed_blocks(producer)
    assert manager.allocate_slots(producer, 6, num_computed, blocks) is not None
    manager.free(producer)
    manager.new_step_starts()

    consumer = make_request(
        "consumer", [0, 0, 1, 1, 2, 2, 3, 3], hash_block_size, sha256
    )
    blocks, num_computed, _ = manager.get_computed_blocks(consumer)
    assert num_computed == 6
    assert [len(group) for group in blocks.blocks] == [3, 2]

    short_mamba = manager.create_kv_cache_blocks((list(blocks.blocks[0]), []))
    truncated = manager.truncate_computed_blocks(short_mamba, 4)
    assert [len(group) for group in truncated.blocks] == [2, 0]

    short_full_attention = manager.create_kv_cache_blocks(
        (list(blocks.blocks[0][:1]), list(blocks.blocks[1]))
    )
    with pytest.raises(AssertionError):
        manager.truncate_computed_blocks(short_full_attention, 4)

    with pytest.raises(AssertionError):
        manager.truncate_computed_blocks(blocks, 6)

    # The lookup result itself is never mutated.
    assert [len(group) for group in blocks.blocks] == [3, 2]


def test_hybrid_mamba_partial_tail_owner_continue_preserves_later_hit():
    hash_block_size = 2
    block_size = 2 * hash_block_size
    kv_cache_config = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=hash_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaSpec(
                    block_size=block_size,
                    shapes=(1, 1),
                    dtypes=(torch.float32,),
                ),
                MambaManager.config(enable_prefix_caching=True),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )

    req0 = make_request("0", [0, 0, 1, 1, 2, 2, 3], hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req0)
    assert num_computed == 0
    assert manager.allocate_slots(req0, 6, num_computed, computed_blocks) is not None

    partial_mamba_hash = req0.block_hashes[6 // hash_block_size - 1]
    partial_mamba_block = manager.block_pool.get_cached_block(
        partial_mamba_hash, kv_cache_group_ids=[1]
    )
    assert partial_mamba_block is not None
    partial_mamba_block_id = partial_mamba_block[0].block_id

    req0.num_computed_tokens = 6
    req0.append_output_token_ids([3])
    assert manager.allocate_slots(req0, 1) is not None
    # The owner moved the prefix-cache entry to a private copy; capture its id.
    owner_copies, _ = manager.take_kv_cache_block_copies()
    cow_copy = next(c for c in owner_copies if c.src_block_id == partial_mamba_block_id)
    moved_block_id = cow_copy.dst_block_id
    manager.new_step_starts()

    req1 = make_request("1", [0, 0, 1, 1, 2, 2, 4, 4], hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req1)
    assert num_computed == 6
    # The later request hits the moved (private-copy) entry, not the source.
    assert computed_blocks.get_block_ids()[1][1] == moved_block_id

    new_blocks = manager.allocate_slots(req1, 2, num_computed, computed_blocks)
    assert new_blocks is not None
    mamba_new_block_ids = new_blocks.get_block_ids()[1]
    assert len(mamba_new_block_ids) == 1
    assert mamba_new_block_ids[0] != moved_block_id
    # The hitting request CoWs from the moved entry into its own private block.
    copies, _ = manager.take_kv_cache_block_copies()
    assert (
        KVCacheBlockCopy(
            src_block_id=moved_block_id,
            dst_block_id=mamba_new_block_ids[0],
        )
        in copies
    )


def test_hybrid_mamba_moved_partial_entry_defers_same_step_hit():
    """The owner's move re-arms the same-step guard: the moved entry is
    filled by this step's copy, and chained same-step copies read stale
    sources, so a request hitting it in the move step must be deferred."""
    hash_block_size = 2
    block_size = 2 * hash_block_size
    kv_cache_config = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=hash_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaSpec(
                    block_size=block_size,
                    shapes=(1, 1),
                    dtypes=(torch.float32,),
                ),
                MambaManager.config(enable_prefix_caching=True),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )

    req0 = make_request("0", [0, 0, 1, 1, 2, 2, 3], hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req0)
    assert num_computed == 0
    assert manager.allocate_slots(req0, 6, num_computed, computed_blocks) is not None
    manager.new_step_starts()

    # The owning request continues decoding: the partial entry moves to a
    # private copy in this step.
    req0.num_computed_tokens = 6
    req0.append_output_token_ids([3])
    assert manager.allocate_slots(req0, 1) is not None

    # A request hitting the moved entry in the SAME step must be deferred.
    req1 = make_request("1", [0, 0, 1, 1, 2, 2, 4, 4], hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req1)
    assert num_computed == 6
    assert manager.allocate_slots(req1, 2, num_computed, computed_blocks) is None

    # Next step the moved entry is consumable.
    manager.new_step_starts()
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req1)
    assert num_computed == 6
    assert manager.allocate_slots(req1, 2, num_computed, computed_blocks) is not None


def test_hybrid_full_attention_partial_hash_hit_uses_cow():
    hash_block_size = 2
    block_size = 2 * hash_block_size
    kv_cache_config = KVCacheConfig(
        num_blocks=24,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaSpec(
                    block_size=block_size,
                    shapes=(1, 1),
                    dtypes=(torch.float32,),
                ),
                MambaManager.config(enable_prefix_caching=True),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )

    req0 = make_request("0", [0, 0, 1, 1, 2, 2, 3], hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req0)
    assert num_computed == 0
    assert manager.allocate_slots(req0, 6, num_computed, computed_blocks) is not None
    manager.free(req0)
    manager.new_step_starts()

    partial_full_hash = req0.block_hashes[6 // hash_block_size - 1]
    partial_full_block = manager.block_pool.get_cached_block(
        partial_full_hash, kv_cache_group_ids=[0]
    )
    assert partial_full_block is not None

    req1 = make_request("1", [0, 0, 1, 1, 2, 2, 3, 3], hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req1)
    assert num_computed == 6
    assert [len(group) for group in computed_blocks.blocks] == [2, 2]

    new_blocks = manager.allocate_slots(req1, 2, num_computed, computed_blocks)
    assert new_blocks is not None
    full_new_block_ids = new_blocks.get_block_ids()[0]
    assert len(full_new_block_ids) == 1
    assert full_new_block_ids[0] != partial_full_block[0].block_id
    assert partial_full_block[0].block_hash is not None
    assert get_block_hash(partial_full_block[0].block_hash) == partial_full_hash
    assert get_group_id(partial_full_block[0].block_hash) == 0
    assert partial_full_block[0].block_hash_num_tokens == 6
    copies, retained = manager.take_kv_cache_block_copies()
    assert (
        KVCacheBlockCopy(
            src_block_id=partial_full_block[0].block_id,
            dst_block_id=full_new_block_ids[0],
        )
        in copies
    )
    assert partial_full_block[0].ref_cnt == 1
    manager.block_pool.free_blocks(retained)
    assert partial_full_block[0].ref_cnt == 0


def test_hybrid_partial_hit_cow_target_starts_uncached():
    hash_block_size = 2
    block_size = 2 * hash_block_size
    kv_cache_config = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaSpec(
                    block_size=block_size,
                    shapes=(1, 1),
                    dtypes=(torch.float32,),
                ),
                MambaManager.config(enable_prefix_caching=True),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )

    req0 = make_request("0", [0, 0, 1, 1, 2, 2, 3], hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req0)
    assert num_computed == 0
    assert manager.allocate_slots(req0, 6, num_computed, computed_blocks) is not None
    manager.free(req0)
    manager.new_step_starts()

    partial_hash = req0.block_hashes[6 // hash_block_size - 1]
    partial_full_block = manager.block_pool.get_cached_block(
        partial_hash, kv_cache_group_ids=[0]
    )
    partial_mamba_block = manager.block_pool.get_cached_block(
        partial_hash, kv_cache_group_ids=[1]
    )
    assert partial_full_block is not None
    assert partial_mamba_block is not None

    req1 = make_request("1", [0, 0, 1, 1, 2, 2, 3, 3], hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req1)
    assert num_computed == 6

    new_blocks = manager.allocate_slots(
        req1,
        2,
        num_computed,
        computed_blocks,
        delay_cache_blocks=True,
    )
    assert new_blocks is not None

    full_cow_block = manager.get_blocks("1").blocks[0][1]
    mamba_cow_block = manager.get_blocks("1").blocks[1][1]
    assert full_cow_block.block_id != partial_full_block[0].block_id
    assert mamba_cow_block.block_id != partial_mamba_block[0].block_id
    assert full_cow_block.block_hash is None
    assert full_cow_block.block_hash_num_tokens is None
    assert mamba_cow_block.block_hash is None
    assert mamba_cow_block.block_hash_num_tokens is None

    assert partial_full_block[0].block_hash is not None
    assert get_block_hash(partial_full_block[0].block_hash) == partial_hash
    assert get_group_id(partial_full_block[0].block_hash) == 0
    assert partial_full_block[0].block_hash_num_tokens == 6
    assert partial_mamba_block[0].block_hash is not None
    assert get_block_hash(partial_mamba_block[0].block_hash) == partial_hash
    assert get_group_id(partial_mamba_block[0].block_hash) == 1
    assert partial_mamba_block[0].block_hash_num_tokens == 6


def test_hybrid_partial_hash_truncates_full_attention_hit_length():
    hash_block_size = 2
    block_size = 2 * hash_block_size
    kv_cache_config = KVCacheConfig(
        num_blocks=24,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaSpec(
                    block_size=block_size,
                    shapes=(1, 1),
                    dtypes=(torch.float32,),
                ),
                MambaManager.config(enable_prefix_caching=True),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )
    pool = manager.block_pool
    req = make_request(
        "0",
        [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5],
        hash_block_size,
        sha256,
    )

    full_blocks = pool.get_new_blocks(3)
    pool.cache_full_blocks(
        request=req,
        blocks=full_blocks,
        num_cached_blocks=0,
        num_full_blocks=2,
        block_size=block_size,
        kv_cache_group_id=0,
    )
    pool.cache_partial_block(
        request=req,
        block=full_blocks[2],
        num_tokens=10,
        kv_cache_group_id=0,
        block_size=block_size,
    )

    mamba_block = pool.get_new_blocks(1)[0]
    pool.cache_partial_block(
        request=req,
        block=mamba_block,
        num_tokens=6,
        kv_cache_group_id=1,
        block_size=block_size,
    )

    computed_blocks, num_computed, _ = manager.get_computed_blocks(req)
    assert num_computed == 6
    assert [len(group) for group in computed_blocks.blocks] == [2, 2]


def test_cow_retained_blocks_returned_for_release():
    """new_step_starts returns the CoW copy retentions instead of freeing
    them; the scheduler owns releasing them once the copy has run."""
    hash_block_size = 2
    block_size = 2 * hash_block_size
    kv_cache_config = KVCacheConfig(
        num_blocks=24,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=hash_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaSpec(
                    block_size=block_size,
                    shapes=(1, 1),
                    dtypes=(torch.float32,),
                ),
                MambaManager.config(enable_prefix_caching=True),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )
    req0 = make_request("0", [0, 0, 1, 1, 2, 2, 3], hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req0)
    assert manager.allocate_slots(req0, 6, num_computed, computed_blocks) is not None

    # The owner's move queues a copy and retains both endpoints.
    req0.num_computed_tokens = 6
    req0.append_output_token_ids([3])
    assert manager.allocate_slots(req0, 1) is not None
    (cow_copy,), retained = manager.take_kv_cache_block_copies()
    assert {b.block_id for b in retained} == {
        cow_copy.src_block_id,
        cow_copy.dst_block_id,
    }
    # Not freed yet: the retention refs are still held.
    assert all(b.ref_cnt > 0 for b in retained)
    manager.block_pool.free_blocks(retained)


def test_free_cow_retained_blocks_defers_until_copy_step_processed():
    """Scheduler releases CoW retentions immediately when the copy's step has
    been processed (or deferral is off), and defers them otherwise."""
    from collections import deque

    freed: list = []
    blocks = [SimpleNamespace(block_id=7), SimpleNamespace(block_id=9)]
    mock = SimpleNamespace(
        kv_cache_manager=SimpleNamespace(free_blocks=freed.extend),
        deferred_frees=deque(),
        defer_block_free=True,
        processed_step_seq=2,
    )
    free = Scheduler._free_cow_retained_blocks

    # Copy step still in flight: deferred with its fence.
    free(mock, list(blocks), fence_seq=3)
    assert not freed
    mock.processed_step_seq = 3
    Scheduler._drain_deferred_frees(mock)
    assert freed == blocks

    # Copy step processed: freed immediately.
    freed.clear()
    free(mock, list(blocks), fence_seq=3)
    assert freed == blocks

    # Deferral disabled: freed immediately regardless of the fence.
    freed.clear()
    mock.deferred_frees.clear()
    mock.defer_block_free = False
    mock.processed_step_seq = 0
    free(mock, list(blocks), fence_seq=3)
    assert freed == blocks


def test_full_attention_keeps_proven_partial_hash_boundary():
    """Full-attention lookup keeps both full and partial hash-ready boundaries."""
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

    hash_block_size = 2
    block_size = 4
    pool = BlockPool(
        num_gpu_blocks=10, enable_caching=True, hash_block_size=hash_block_size
    )
    spec = AttentionSpec(
        block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    req = make_request("0", [0, 0, 1, 1, 2, 2, 3, 3], hash_block_size, sha256)

    def find():
        return FullAttentionManager.find_longest_cache_hit(
            block_hashes=req.block_hashes,
            max_length=8,
            kv_cache_group_ids=[0],
            block_pool=pool,
            block_size=spec.block_size,
            manager_config=FullAttentionManager.config(),
            alignment_tokens=hash_block_size,
        )

    blocks = pool.get_new_blocks(2)
    pool.cache_full_blocks(
        request=req,
        blocks=blocks,
        num_cached_blocks=0,
        num_full_blocks=2,
        block_size=block_size,
        kv_cache_group_id=0,
    )
    hit_blocks, hit_length = find()
    assert (hit_length, len(hit_blocks[0])) == (8, 2)

    pool = BlockPool(
        num_gpu_blocks=10, enable_caching=True, hash_block_size=hash_block_size
    )
    blocks = pool.get_new_blocks(2)
    pool.cache_full_blocks(
        request=req,
        blocks=blocks[:1],
        num_cached_blocks=0,
        num_full_blocks=1,
        block_size=block_size,
        kv_cache_group_id=0,
    )
    assert (
        pool.cache_partial_block(
            request=req,
            block=blocks[1],
            num_tokens=6,
            kv_cache_group_id=0,
            block_size=block_size,
        )
        is not None
    )
    hit_blocks, hit_length = find()
    assert (hit_length, len(hit_blocks[0])) == (6, 2)


def test_mamba_align_split_stops_at_hash_ready_boundary():
    """The split stops where the prompt supplies finalized lookahead."""
    block_size = 1536
    hash_block_size = 128
    mock = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=block_size),
        max_num_scheduled_tokens=8192,
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
        num_hash_lookahead_tokens=1,
        hash_block_size=hash_block_size,
        mamba_partial_cache_hit=True,
        mamba_shared_prefix_checkpoint=False,
        mamba_has_prefill_checkpoint_blocks=False,
    )
    split = Scheduler._mamba_block_aligned_split

    for prompt_len in (24576, 24577):
        req = make_request("0", [0] * prompt_len, hash_block_size, sha256)
        req.num_computed_tokens = 23040
        assert (
            split(self=mock, request=req, num_new_tokens=prompt_len - 23040)
            == (24448 if prompt_len == 24576 else 24576) - 23040
        )


def test_mamba_partial_tail_hits_hash_ready_boundary():
    """A seven-token prompt retains its six-token partial checkpoint."""
    hash_block_size = 2
    mamba_block_size = 2 * hash_block_size
    kv_cache_config = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=hash_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaSpec(
                    block_size=mamba_block_size,
                    shapes=(1, 1),
                    dtypes=(torch.float32,),
                ),
                MambaManager.config(enable_prefix_caching=True),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=hash_block_size,
        num_hash_lookahead_tokens=1,
    )

    # 7 tokens: the last hash-ready boundary is 6, inside the second mamba block.
    req0 = make_request(
        "0", [7] * 7, hash_block_size, sha256, num_hash_lookahead_tokens=1
    )
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req0)
    assert num_computed == 0
    assert manager.allocate_slots(req0, 6, num_computed, computed_blocks) is not None
    req0.num_computed_tokens = 6
    manager.new_step_starts()
    assert manager.allocate_slots(req0, 1) is not None
    req0.num_computed_tokens = 7
    manager.new_step_starts()

    partial_hash = req0.block_hashes[6 // hash_block_size - 1]
    partial_block = manager.block_pool.get_cached_block(
        partial_hash, kv_cache_group_ids=[1]
    )
    assert partial_block is not None
    assert partial_block[0].block_hash_num_tokens == 6

    req1 = make_request(
        "1", [7] * 7 + [9] * 4, hash_block_size, sha256, num_hash_lookahead_tokens=1
    )
    _, num_computed, _ = manager.get_computed_blocks(req1)
    assert num_computed == 6


def test_mamba_coarse_checkpoint_retained_at_hash_ready_boundary():
    """Sparse retention keeps the materialized eight-token checkpoint."""
    block_size = 4
    kv_cache_config = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaSpec(
                    block_size=block_size,
                    shapes=(1, 1),
                    dtypes=(torch.float32,),
                ),
                MambaManager.config(enable_prefix_caching=True),
            ),
        ],
        prefix_cache_retention_interval=0,
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
        num_hash_lookahead_tokens=1,
    )

    req0 = make_request("0", [7] * 9, block_size, sha256, num_hash_lookahead_tokens=1)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req0)
    assert num_computed == 0
    assert manager.allocate_slots(req0, 8, num_computed, computed_blocks) is not None
    req0.num_computed_tokens = 8
    manager.new_step_starts()
    assert manager.allocate_slots(req0, 1) is not None
    req0.num_computed_tokens = 9
    manager.free(req0)
    manager.new_step_starts()

    # The prompt-end state (8) survives retention_interval=0.
    assert (
        manager.block_pool.get_cached_block(
            req0.block_hashes[1], kv_cache_group_ids=[1]
        )
        is not None
    )

    req1 = make_request(
        "1", [7] * 9 + [9] * 4, block_size, sha256, num_hash_lookahead_tokens=1
    )
    _, num_computed, _ = manager.get_computed_blocks(req1)
    assert num_computed == 8


def test_hybrid_sliding_window_group_disables_partial_hash_hits():
    hash_block_size = 2
    sliding_window_block_size = 2 * hash_block_size
    mamba_block_size = 2 * sliding_window_block_size
    kv_cache_config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=hash_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaSpec(
                    block_size=mamba_block_size,
                    shapes=(1, 1),
                    dtypes=(torch.float32,),
                ),
                MambaManager.config(enable_prefix_caching=True),
            ),
            new_kv_cache_group(
                ["swa_draft"],
                AttentionSpec(
                    block_size=sliding_window_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
                SlidingWindowManager.config(sliding_window=sliding_window_block_size),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )

    tokens = list(range(3 * sliding_window_block_size))
    request = make_request("0", tokens, hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(request)
    assert not manager.coordinator.enable_partial_hash_hits
    assert (
        manager.allocate_slots(request, mamba_block_size, num_computed, computed_blocks)
        is not None
    )
    request.num_computed_tokens = mamba_block_size
    manager.new_step_starts()
    assert manager.allocate_slots(request, len(tokens) - mamba_block_size) is not None
    request.num_computed_tokens = len(tokens)
    manager.free(request)
    manager.new_step_starts()

    cached_request = make_request(
        "1", tokens + [len(tokens), len(tokens) + 1], hash_block_size, sha256
    )
    computed_blocks, num_computed, _ = manager.get_computed_blocks(cached_request)

    assert num_computed == mamba_block_size
    assert len(computed_blocks.blocks[0]) * hash_block_size == num_computed


def test_hybrid_dflash_drafter_group_keeps_partial_hash_hits():
    """A DFlash/DSpark drafter window keeps hybrid hits fine-grained. A hit
    below the drafter's window needs no drafter KV: the block it ends in is
    allocated, not copied, and stays out of the prefix cache."""
    hash_block_size = 2
    block_size = 2 * hash_block_size
    drafter_group = 2

    def attention_spec():
        return AttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
        )

    kv_cache_config = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(["full"], attention_spec()),
            new_kv_cache_group(
                ["mamba"],
                MambaSpec(
                    block_size=block_size, shapes=(1, 1), dtypes=(torch.float32,)
                ),
                MambaManager.config(enable_prefix_caching=True),
            ),
            new_kv_cache_group(
                ["drafter"],
                DFlashSlidingWindowManager.layer_config(
                    attention_spec(), sliding_window=2, num_speculative_tokens=1
                ),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )
    assert manager.coordinator.enable_partial_hash_hits

    req0 = make_request("0", [0, 0, 1, 1, 2, 2, 3], hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req0)
    assert manager.allocate_slots(req0, 6, num_computed, computed_blocks) is not None
    manager.free(req0)
    manager.new_step_starts()

    # The first draft of the 8-token request reads only token 7.
    req1 = make_request("1", [0, 0, 1, 1, 2, 2, 3, 3], hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req1)
    assert num_computed == 6
    assert [b.is_null for b in computed_blocks.blocks[drafter_group]] == [True]

    new_blocks = manager.allocate_slots(req1, 2, num_computed, computed_blocks)
    assert new_blocks is not None
    drafter_block_id = manager.get_blocks("1").get_block_ids()[drafter_group][1]
    assert drafter_block_id != 0
    copies, retained = manager.take_kv_cache_block_copies()
    assert all(copy.dst_block_id != drafter_block_id for copy in copies)
    manager.block_pool.free_blocks(retained)

    # Token 7 fills block 1: full attention caches it, the drafter does not.
    full_block_hash = BlockHashListWithBlockSize(
        req1.block_hashes, hash_block_size, block_size
    )[1]
    assert manager.block_pool.get_cached_block(full_block_hash, [0]) is not None
    assert manager.block_pool.get_cached_block(full_block_hash, [drafter_group]) is None


def test_hybrid_dflash_next_turn_shorter_than_the_window_hits_the_prompt_tail():
    """A next turn that adds fewer tokens than the drafter window still hits
    the previous prompt's end, where Mamba keeps its state: the drafter copies
    the block holding its prompt-tail entry."""
    hash_block_size = 2
    block_size = 2 * hash_block_size
    drafter_group = 2

    def attention_spec():
        return AttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
        )

    kv_cache_config = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(["full"], attention_spec()),
            new_kv_cache_group(
                ["mamba"],
                MambaSpec(
                    block_size=block_size, shapes=(1, 1), dtypes=(torch.float32,)
                ),
                MambaManager.config(enable_prefix_caching=True),
            ),
            new_kv_cache_group(
                ["drafter"],
                DFlashSlidingWindowManager.layer_config(
                    attention_spec(), sliding_window=6, num_speculative_tokens=1
                ),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )

    req0 = make_request("0", [0, 0, 1, 1, 2, 2, 3], hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req0)
    assert manager.allocate_slots(req0, 6, num_computed, computed_blocks) is not None
    drafter_tail_id = manager.get_blocks("0").get_block_ids()[drafter_group][1]
    manager.free(req0)
    manager.new_step_starts()

    # The first draft of the 8-token request reads tokens 3..7, below 6.
    req1 = make_request("1", [0, 0, 1, 1, 2, 2, 3, 3], hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req1)
    assert num_computed == 6
    assert computed_blocks.blocks[drafter_group][-1].block_id == drafter_tail_id

    assert manager.allocate_slots(req1, 2, num_computed, computed_blocks) is not None
    copy_id = manager.get_blocks("1").get_block_ids()[drafter_group][1]
    copies, retained = manager.take_kv_cache_block_copies()
    assert (
        KVCacheBlockCopy(src_block_id=drafter_tail_id, dst_block_id=copy_id) in copies
    )
    manager.block_pool.free_blocks(retained)


@pytest.mark.parametrize("with_sliding_window", [False, True])
def test_resolved_cache_hit_alignment_matches_coordinator(with_sliding_window):
    """Workers place Mamba checkpoints on the engine-resolved alignment, so it
    must be where the coordinator lands hits, including when a group without
    fine-grained lookups disables partial hits."""
    hash_block_size = 2
    mamba_block_size = 4 * hash_block_size
    kv_cache_groups = [
        new_kv_cache_group(
            ["full"],
            AttentionSpec(
                block_size=hash_block_size,
                num_kv_heads=1,
                head_size=1,
                dtype=torch.float32,
            ),
        ),
        new_kv_cache_group(
            ["mamba"],
            MambaSpec(
                block_size=mamba_block_size,
                shapes=(1, 1),
                dtypes=(torch.float32,),
            ),
            MambaManager.config(enable_prefix_caching=True),
        ),
    ]
    if with_sliding_window:
        kv_cache_groups.append(
            new_kv_cache_group(
                ["swa"],
                AttentionSpec(
                    block_size=2 * hash_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
                SlidingWindowManager.config(sliding_window=2 * hash_block_size),
            )
        )
    kv_cache_config = KVCacheConfig(
        num_blocks=64, kv_cache_tensors=[], kv_cache_groups=kv_cache_groups
    )
    coordinator = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=hash_block_size,
    ).coordinator
    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(enable_prefix_caching=True),
        parallel_config=SimpleNamespace(decode_context_parallel_size=1),
    )

    assert isinstance(coordinator, HybridKVCacheCoordinator)
    assert coordinator.enable_partial_hash_hits != with_sliding_window
    assert (
        resolve_cache_hit_alignment_tokens(
            kv_cache_config,
            vllm_config,
            coordinator.scheduler_block_size,
            hash_block_size,
        )
        == coordinator._cache_hit_alignment_tokens
    )


def test_opted_out_scratch_group_keeps_partial_hash_hits():
    hash_block_size = 2
    mamba_block_size = 2 * hash_block_size
    kv_cache_config = KVCacheConfig(
        num_blocks=24,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=hash_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaSpec(
                    block_size=mamba_block_size,
                    shapes=(1, 1),
                    dtypes=(torch.float32,),
                ),
                MambaManager.config(enable_prefix_caching=True),
            ),
            new_kv_cache_group(
                ["tail"],
                AttentionSpec(
                    block_size=mamba_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
                CircularBufferManager.config(),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )

    assert manager.coordinator.enable_partial_hash_hits

    req0 = make_request("0", [0, 0, 1, 1, 2, 2, 3], hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req0)
    assert manager.allocate_slots(req0, 6, num_computed, computed_blocks) is not None
    manager.free(req0)
    manager.new_step_starts()

    req1 = make_request("1", [0, 0, 1, 1, 2, 2, 3, 3], hash_block_size, sha256)
    _, num_computed, _ = manager.get_computed_blocks(req1)
    assert num_computed == 6


def test_kpool_tail_supports_128_token_partial_hash_hits():
    hash_block_size = 128
    cache_block_size = 9 * hash_block_size
    kpool_block_size = 64
    kv_cache_config = KVCacheConfig(
        num_blocks=24,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=cache_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaSpec(
                    block_size=cache_block_size,
                    shapes=(1, 1),
                    dtypes=(torch.float32,),
                ),
                MambaManager.config(enable_prefix_caching=True),
            ),
            new_kv_cache_group(
                ["tail"],
                AttentionSpec(
                    block_size=kpool_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
                CircularBufferManager.config(),
            ),
        ],
    )
    manager = make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )

    coordinator = manager.coordinator
    assert isinstance(coordinator, HybridKVCacheCoordinator)
    assert coordinator.scheduler_block_size == cache_block_size
    assert coordinator.hash_block_size == hash_block_size
    assert coordinator.enable_partial_hash_hits

    shared_prefix = [10] * (12 * hash_block_size)
    req0 = make_request("0", shared_prefix + [11], hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req0)
    assert (
        manager.allocate_slots(req0, len(shared_prefix), num_computed, computed_blocks)
        is not None
    )
    manager.free(req0)
    manager.new_step_starts()

    req1 = make_request("1", shared_prefix + [12] * 64, hash_block_size, sha256)
    _, num_computed, _ = manager.get_computed_blocks(req1)
    assert num_computed == len(shared_prefix)


@pytest.mark.parametrize("dcp_world_size", [1, 2, 4])
def test_hybrid_partial_hash_hit_uses_cow_under_dcp(dcp_world_size: int):
    hash_block_size = 2
    physical_block_size = 4
    manager = make_full_mamba_manager(
        dcp_world_size=dcp_world_size,
        hash_block_size=hash_block_size,
        full_block_size=physical_block_size,
        mamba_block_size=physical_block_size,
    )
    assert manager.coordinator.enable_partial_hash_hits

    req0 = make_request("dcp-owner", [0, 0, 1, 1, 2, 2, 3], 2, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req0)
    assert manager.allocate_slots(req0, 6, num_computed, computed_blocks) is not None
    manager.free(req0)
    manager.new_step_starts()

    partial_hash = req0.block_hashes[2]
    partial_full_block = manager.block_pool.get_cached_block(partial_hash, [0])
    partial_mamba_block = manager.block_pool.get_cached_block(partial_hash, [1])
    assert partial_full_block is not None
    assert partial_mamba_block is not None

    req1 = make_request("dcp-replay", [0, 0, 1, 1, 2, 2, 3, 3], 2, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req1)
    assert num_computed == 6
    full_block_size = physical_block_size * dcp_world_size
    assert [len(group) for group in computed_blocks.blocks] == [
        (6 + full_block_size - 1) // full_block_size,
        2,
    ]

    new_blocks = manager.allocate_slots(req1, 2, num_computed, computed_blocks)
    assert new_blocks is not None
    full_new_block_id = new_blocks.get_block_ids()[0][0]
    mamba_new_block_id = new_blocks.get_block_ids()[1][0]
    copies, retained = manager.take_kv_cache_block_copies()
    assert KVCacheBlockCopy(partial_full_block[0].block_id, full_new_block_id) in copies
    assert (
        KVCacheBlockCopy(partial_mamba_block[0].block_id, mamba_new_block_id) in copies
    )
    manager.block_pool.free_blocks(retained)


@pytest.mark.parametrize("dcp_world_size", [2, 4])
def test_dcp_partial_hit_resumes_on_replicated_mamba_snapshot(
    dcp_world_size: int,
):
    block_size = 4
    manager = make_full_mamba_manager(
        dcp_world_size=dcp_world_size,
        hash_block_size=block_size,
        full_block_size=block_size,
        mamba_block_size=block_size,
    )
    assert manager.coordinator.enable_partial_hash_hits
    assert manager.coordinator._cache_hit_alignment_tokens == block_size
    assert manager.coordinator.single_type_managers[0].block_size == (
        block_size * dcp_world_size
    )
    assert manager.coordinator.single_type_managers[1].block_size == block_size

    prefix = list(range(12))
    req0 = make_request("snapshot-owner", prefix + [12], block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req0)
    assert manager.allocate_slots(req0, 12, num_computed, computed_blocks) is not None
    manager.free(req0)
    manager.new_step_starts()

    req1 = make_request(
        "snapshot-replay", prefix + list(range(12, 16)), block_size, sha256
    )

    computed_blocks, num_computed, _ = manager.get_computed_blocks(req1)
    assert num_computed == 12
    assert [len(group) for group in computed_blocks.blocks] == [
        (12 + block_size * dcp_world_size - 1) // (block_size * dcp_world_size),
        3,
    ]
    partial_full_block = computed_blocks.blocks[0][-1]
    new_blocks = manager.allocate_slots(req1, 4, num_computed, computed_blocks)
    assert new_blocks is not None
    full_new_block_id = new_blocks.get_block_ids()[0][0]
    copies, retained = manager.take_kv_cache_block_copies()
    assert KVCacheBlockCopy(partial_full_block.block_id, full_new_block_id) in copies
    assert all(
        copy.src_block_id != computed_blocks.blocks[1][-1].block_id for copy in copies
    )
    manager.block_pool.free_blocks(retained)


def test_dcp_joint_hit_is_bounded_by_replicated_mamba_snapshots():
    block_size = 4
    manager = make_full_mamba_manager(
        dcp_world_size=2,
        hash_block_size=block_size,
        full_block_size=block_size,
        mamba_block_size=block_size,
    )
    prefix = list(range(12))
    req0 = make_request("joint-owner", prefix + [12], block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req0)
    assert manager.allocate_slots(req0, 8, num_computed, computed_blocks) is not None
    manager.new_step_starts()

    replay_tokens = prefix + list(range(12, 16))
    req1 = make_request("joint-before", replay_tokens, block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req1)
    assert num_computed == 8
    assert [len(group) for group in computed_blocks.blocks] == [1, 2]

    req0.num_computed_tokens = 8
    assert manager.allocate_slots(req0, 4) is not None
    manager.new_step_starts()

    req2 = make_request("joint-after", replay_tokens, block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req2)
    assert num_computed == 12
    assert [len(group) for group in computed_blocks.blocks] == [2, 3]


def _snapshot_offload_kv_cache_config(
    hash_block_size: int, block_size: int, num_blocks: int = 24
):
    return KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=hash_block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaSpec(
                    block_size=block_size,
                    shapes=(1, 1),
                    dtypes=(torch.float32,),
                ),
                MambaManager.config(enable_prefix_caching=True),
            ),
        ],
    )


def test_retention_snapshots_handed_off_with_exact_block_ids():
    """Under sparse retention (0), only retained mamba boundary state blocks
    are handed to the connector with their exact block id. Connectors must not
    resolve align-mode state blocks positionally because the block table is not
    append-only."""
    hash_block_size = 2
    block_size = 4
    manager = make_kv_cache_manager(
        kv_cache_config=_snapshot_offload_kv_cache_config(hash_block_size, block_size),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=hash_block_size,
        retention_interval=0,
    )

    req0 = make_request("0", [0] * 16, hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req0)
    assert manager.allocate_slots(req0, 8, num_computed, computed_blocks) is not None

    mamba_blocks = manager.coordinator.single_type_managers[1].req_to_blocks["0"]
    # Intermediate chunk boundary is skipped under retention_interval=0.
    assert drain_boundary_state_offloads(manager) == {}

    req0.num_computed_tokens = 8
    manager.new_step_starts()
    assert manager.allocate_slots(req0, 8) is not None

    offloads = drain_boundary_state_offloads(manager)
    ((group_id, block_id2, boundary2),) = offloads["0"]
    assert group_id == 1
    assert boundary2 == 4 * block_size
    assert block_id2 == mamba_blocks[3].block_id
    # Interior align-mode positions stay null and are never handed off.
    assert mamba_blocks[0].is_null and mamba_blocks[2].is_null

    manager.free(req0)


def test_snapshot_handoff_dense_default_retention():
    """With dense (default) retention, every materialized mamba boundary
    state block is handed off — regular mamba-align + prefix-match-unit
    deployments get store-able boundary snapshots without setting a
    prefix-cache retention interval."""
    hash_block_size = 2
    block_size = 4
    manager = make_kv_cache_manager(
        kv_cache_config=_snapshot_offload_kv_cache_config(hash_block_size, block_size),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )
    assert manager.coordinator.retention_interval is None

    req0 = make_request("0", [0] * 16, hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req0)
    assert manager.allocate_slots(req0, 8, num_computed, computed_blocks) is not None

    mamba_blocks = manager.coordinator.single_type_managers[1].req_to_blocks["0"]
    ((group_id, block_id, boundary),) = drain_boundary_state_offloads(manager)["0"]
    assert group_id == 1
    assert boundary == 2 * block_size
    assert block_id == mamba_blocks[1].block_id

    req0.num_computed_tokens = 8
    manager.new_step_starts()
    assert manager.allocate_slots(req0, 8) is not None
    ((group_id, block_id2, boundary2),) = drain_boundary_state_offloads(manager)["0"]
    assert group_id == 1
    assert boundary2 == 4 * block_size
    assert block_id2 == mamba_blocks[3].block_id


def _run_chunked_prefill(manager, req, chunk_size, num_chunks):
    """Prefill `req` one `chunk_size` chunk per scheduler step, yielding the
    boundary-state hand-offs offered (and claimed) at each step."""
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req)
    for step in range(num_chunks):
        manager.new_step_starts()
        req.num_computed_tokens = step * chunk_size
        if step == 0:
            allocated = manager.allocate_slots(
                req, chunk_size, num_computed, computed_blocks
            )
        else:
            allocated = manager.allocate_slots(req, chunk_size)
        assert allocated is not None
        yield drain_boundary_state_offloads(manager).get(req.request_id, [])


def test_boundary_state_offer_includes_more_mamba_groups_than_two():
    """One offer batch carries one exact block entry per mamba group."""
    block_size = 8
    num_mamba_groups = 3
    manager = make_kv_cache_manager(
        kv_cache_config=KVCacheConfig(
            num_blocks=200,
            kv_cache_tensors=[],
            kv_cache_groups=[
                new_kv_cache_group(
                    ["full"],
                    AttentionSpec(
                        block_size=block_size,
                        num_kv_heads=1,
                        head_size=1,
                        dtype=torch.float32,
                    ),
                ),
                *(
                    new_kv_cache_group(
                        [f"mamba{i}"],
                        MambaSpec(
                            block_size=block_size,
                            shapes=(1, 1),
                            dtypes=(torch.float32,),
                        ),
                        MambaManager.config(enable_prefix_caching=True),
                    )
                    for i in range(num_mamba_groups)
                ),
            ],
        ),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
    )

    req0 = make_request("0", [0] * (2 * block_size), block_size, sha256)
    entries = next(_run_chunked_prefill(manager, req0, block_size, 1))

    assert [group_id for group_id, _, _ in entries] == [1, 2, 3]
    assert {boundary for _, _, boundary in entries} == {block_size}


def test_boundary_states_offered_past_prompt_for_resumed_prefill():
    """The core offers every committed boundary, including past
    `num_prompt_tokens`. A resumed request re-prefills its generated tokens
    and every group re-saves them, so filtering on the original prompt length
    would silently strip the mamba key for boundaries full attention still
    stores; only the connector knows where its save window ends."""
    block_size = 8
    prompt_len = block_size
    manager = make_kv_cache_manager(
        kv_cache_config=_snapshot_offload_kv_cache_config(
            hash_block_size=block_size, block_size=block_size, num_blocks=200
        ),
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=block_size,
    )

    req0 = make_request("0", [0] * prompt_len, block_size, sha256)
    assert [
        boundary
        for entries in _run_chunked_prefill(manager, req0, block_size, 1)
        for _, _, boundary in entries
    ] == [prompt_len]

    # Generate past the next mamba boundary, then replay it as a resumed
    # prefill: its committed boundary is offered even though it is past the
    # prompt, matching what full attention saves for the same range.
    for i in range(block_size):
        manager.new_step_starts()
        req0.num_computed_tokens = prompt_len + i
        req0.append_output_token_ids([1])
        assert manager.allocate_slots(req0, 1) is not None
        drain_boundary_state_offloads(manager)
    assert req0.num_tokens == 2 * block_size

    manager.free(req0)
    manager.new_step_starts()
    req0.num_computed_tokens = 0
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req0)
    assert manager.allocate_slots(req0, req0.num_tokens - num_computed, num_computed)
    offered = [b for _, _, b in drain_boundary_state_offloads(manager).get("0", [])]
    assert 2 * block_size in offered
    assert req0.num_prompt_tokens < 2 * block_size


def test_prompt_end_checkpoint_survives_sparse_retention_with_coarse_hash():
    """With hash_block_size == mamba block size (no fine-grained matching), the
    hybrid coordinator caches the final chunk only up to its last full block,
    so the managers see `num_tokens < num_prompt_tokens` there too. The
    prompt-end checkpoint must still be published under retention_interval=0,
    otherwise the next request that extends this prompt misses the prefix.
    """
    block_size = 32
    manager = make_full_mamba_manager(
        dcp_world_size=1,
        hash_block_size=block_size,
        full_block_size=block_size,
        mamba_block_size=block_size,
        num_prefill_checkpoint_blocks=1,
    )
    manager.coordinator.retention_interval = 0

    # 240 tokens: not block aligned, prompt-end checkpoint at 224.
    request = make_request("producer", list(range(240)), block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(request)
    assert manager.allocate_slots(request, 128, num_computed, computed_blocks)
    request.num_computed_tokens = 128
    manager.new_step_starts()
    assert manager.allocate_slots(request, 112) is not None

    end_hash = request.block_hashes[224 // block_size - 1]
    assert manager.block_pool.get_cached_block(end_hash, [1]) is not None

    # A request extending the prompt resumes from that checkpoint.
    follower = make_request("follower", list(range(240)) + [7] * 40, block_size, sha256)
    _, num_hit, _ = manager.get_computed_blocks(follower)
    assert num_hit == 224


@pytest.mark.parametrize(
    "hash_block_size,mamba_block_size,lookahead",
    [
        (32, 32, 0),
        (16, 32, 0),
        (32, 32, 1),
        (16, 32, 1),
        (16, 32, 2),
    ],
)
@pytest.mark.parametrize("retention_interval", [0, None])
@pytest.mark.parametrize(
    "num_prompt_tokens,num_output_tokens",
    [(104, 0), (200, 0), (40, 24), (40, 25), (150, 43)],
)
@pytest.mark.parametrize("chunk_blocks", [2, 100])
def test_scheduler_checkpoint_plan_is_detached_and_valid(
    hash_block_size,
    mamba_block_size,
    lookahead,
    retention_interval,
    num_prompt_tokens,
    num_output_tokens,
    chunk_blocks,
):
    """Every explicit checkpoint dispatched by `MambaManager` must be detached
    from `req_to_blocks`, satisfy `is_mamba_prefill_checkpoint_valid`, and
    point at a pool block keyed at the exact exported token position.
    """
    manager = make_full_mamba_manager(
        dcp_world_size=1,
        hash_block_size=hash_block_size,
        full_block_size=hash_block_size,
        mamba_block_size=mamba_block_size,
        num_blocks=64,
        num_speculative_blocks=3 if lookahead else 0,
        num_prefill_checkpoint_blocks=1,
        num_hash_lookahead_tokens=lookahead,
    )
    manager.coordinator.retention_interval = retention_interval
    mamba_manager = manager.coordinator.single_type_managers[1]

    request = make_request(
        "req",
        list(range(num_prompt_tokens)),
        hash_block_size,
        sha256,
        num_hash_lookahead_tokens=lookahead,
    )
    request.append_output_token_ids(list(range(1000, 1000 + num_output_tokens)))
    num_tokens = request.num_tokens
    prompt_checkpoint = get_reusable_prefix_length(
        num_prompt_tokens,
        num_hash_lookahead_tokens=lookahead,
        alignment_tokens=mamba_manager.cache_hit_alignment_tokens,
    )

    start = 0
    while start < num_tokens:
        end = min(start + chunk_blocks * mamba_block_size, num_tokens)
        new_blocks = manager.allocate_slots(request, end - start)
        assert new_blocks is not None
        ckpts, retained = manager.take_mamba_prefill_checkpoints()
        group_ckpt = ckpts.get(1, {}).get(request.request_id)
        if group_ckpt is not None:
            offset, block_id = group_ckpt
            position = start + offset
            assert is_mamba_prefill_checkpoint_valid(
                query_start=start,
                query_end=end,
                checkpoint_position=position,
                hash_block_size=hash_block_size,
                checkpoint_alignment=16,
            )
            assert block_id not in [
                b.block_id for b in mamba_manager.req_to_blocks[request.request_id]
            ]
            ckpt_hash = request.block_hashes[position // hash_block_size - 1]
            cached = manager.block_pool.get_cached_block(ckpt_hash, [1])
            assert cached is not None and cached[0].block_id == block_id
            assert cached[0].block_hash_num_tokens == position
            if retention_interval == 0:
                assert position == prompt_checkpoint
        manager.block_pool.free_blocks(retained)
        request.num_computed_tokens = end
        manager.new_step_starts()
        start = end


def test_dcp_truncated_partial_hit_reuses_materialized_block_without_chained_cow():
    """When a same-step full-attention block is truncated to an earlier
    sub-block Mamba hit, fall back to the materialized partial block instead of
    emitting a chained CoW copy `(B1 -> B3), (B3 -> B8)`."""
    manager = make_full_mamba_manager(
        dcp_world_size=8,
        hash_block_size=128,
        full_block_size=896,  # effective full-attn block = 7168
        mamba_block_size=896,
        num_blocks=64,
        num_prefill_checkpoint_blocks=1,
    )
    manager.coordinator.retention_interval = 0

    # Step 1: commit a partial full-attn block (B1) and Mamba checkpoint at 1024.
    prefix_1024 = list(range(1024))
    req0 = make_request("req0", prefix_1024 + [9999], 128, sha256)
    cb0, nc0, _ = manager.get_computed_blocks(req0)
    assert manager.allocate_slots(req0, len(req0.all_token_ids), nc0, cb0) is not None
    manager.take_kv_cache_block_copies()
    _, ckpt_retained = manager.take_mamba_prefill_checkpoints()
    manager.block_pool.free_blocks(ckpt_retained)
    manager.free(req0)
    manager.new_step_starts()

    b1 = manager.block_pool.get_cached_block(req0.block_hashes[1024 // 128 - 1], [0])
    assert b1 is not None

    # Step 2: req1 and req2 share [0, 7500), crossing the 7168 full-attn block.
    shared_7500 = prefix_1024 + list(range(10000, 10000 + 6476))
    req1 = make_request("req1", shared_7500 + list(range(20000, 20500)), 128, sha256)
    req2 = make_request("req2", shared_7500 + list(range(30000, 30500)), 128, sha256)

    cb1, nc1, _ = manager.get_computed_blocks(req1)
    assert nc1 == 1024
    assert manager.allocate_slots(req1, len(req1.all_token_ids) - nc1, nc1, cb1)

    cb2, nc2, spb2 = manager.get_computed_blocks(req2)
    assert nc2 == 1024
    assert spb2 == 7168
    assert cb2.blocks[0] == b1
    assert manager.allocate_slots(req2, len(req2.all_token_ids) - nc2, nc2, cb2)

    copies, retained = manager.take_kv_cache_block_copies()
    src_ids = {c.src_block_id for c in copies}
    dst_ids = {c.dst_block_id for c in copies}
    assert not (src_ids & dst_ids), f"Chained CoW copies: {copies}"
    assert b1[0].block_id in src_ids
    manager.block_pool.free_blocks(retained)


def test_partial_hit_defers_when_only_unmaterialized_full_attention_block_exists():
    """A partial hit whose only full-attention block was cached in the current
    step must be deferred until next step instead of CoW-copying uncomputed KV."""
    manager = make_full_mamba_manager(
        dcp_world_size=8,
        hash_block_size=128,
        full_block_size=896,
        mamba_block_size=896,
        num_blocks=64,
        num_prefill_checkpoint_blocks=1,
    )
    manager.coordinator.retention_interval = 0

    prefix_1024 = list(range(1024))
    req0 = make_request("req0", prefix_1024 + [9999], 128, sha256)
    cb0, nc0, _ = manager.get_computed_blocks(req0)
    assert manager.allocate_slots(req0, len(req0.all_token_ids), nc0, cb0) is not None
    manager.take_kv_cache_block_copies()
    _, ckpt_retained = manager.take_mamba_prefill_checkpoints()
    manager.block_pool.free_blocks(ckpt_retained)
    manager.free(req0)
    manager.new_step_starts()

    # Evict the full-attention block while the Mamba checkpoint at 1024 stays.
    b1 = manager.block_pool.get_cached_block(req0.block_hashes[1024 // 128 - 1], [0])
    assert b1 is not None
    manager.evict_blocks({b1[0].block_id})

    # Step 2: req1 starts from 0 and caches fresh block B3 at 7168.
    shared_7500 = prefix_1024 + list(range(10000, 10000 + 6476))
    req1 = make_request("req1", shared_7500 + list(range(20000, 20500)), 128, sha256)
    req2 = make_request("req2", shared_7500 + list(range(30000, 30500)), 128, sha256)

    cb1, nc1, _ = manager.get_computed_blocks(req1)
    assert nc1 == 0
    assert manager.allocate_slots(req1, len(req1.all_token_ids), nc1, cb1) is not None
    b3 = manager.get_blocks("req1").blocks[0][0]

    # req2 hits B3 in full-attn, truncated to Mamba's 1024; no materialized
    # partial full-attn block exists at 1024, so req2 must defer.
    cb2, nc2, _ = manager.get_computed_blocks(req2)
    assert nc2 == 1024
    assert cb2.blocks[0] == [b3]
    assert manager.allocate_slots(req2, len(req2.all_token_ids) - nc2, nc2, cb2) is None

    # Step 3: B3 is now materialized, so req2 can CoW from it safely.
    manager.new_step_starts()
    assert (
        manager.allocate_slots(req2, len(req2.all_token_ids) - nc2, nc2, cb2)
        is not None
    )
    copies, retained = manager.take_kv_cache_block_copies()
    assert any(c.src_block_id == b3.block_id for c in copies)
    manager.block_pool.free_blocks(retained)


def test_full_attention_decode_does_not_re_mark_committed_partial_block():
    """Re-calling `cache_partial_block` on decode steps of an already-committed
    partial full-attention block must not mark it unmaterialized."""
    manager = make_full_mamba_manager(
        dcp_world_size=8,
        hash_block_size=128,
        full_block_size=896,
        mamba_block_size=896,
        num_blocks=64,
        num_prefill_checkpoint_blocks=1,
    )
    manager.coordinator.retention_interval = 0

    # Prompt 897 -> boundary 896 is full for Mamba (no running Mamba CoW on
    # decode) and partial for full-attention (896 < 7168).
    prefix_896 = list(range(896))
    req0 = make_request("req0", prefix_896 + [9999], 128, sha256)
    cb0, nc0, _ = manager.get_computed_blocks(req0)
    assert manager.allocate_slots(req0, len(req0.all_token_ids), nc0, cb0) is not None
    req0.num_computed_tokens = len(req0.all_token_ids)
    manager.new_step_starts()

    # Step 2: req0 decodes one token (triggers _cache_partial_tail_block again).
    req0.append_output_token_ids([10000])
    assert manager.allocate_slots(req0, 1) is not None

    # A sibling hitting 896 in Step 2 must not be falsely deferred.
    req1 = make_request("req1", prefix_896 + [11111, 11112], 128, sha256)
    cb1, nc1, _ = manager.get_computed_blocks(req1)
    assert nc1 == 896
    assert (
        manager.allocate_slots(req1, len(req1.all_token_ids) - nc1, nc1, cb1)
        is not None
    )


def test_same_step_duplicate_block_does_not_defer_materialized_hit():
    """Caching a duplicate block under the same hash in Step 2 must not mark
    the already-materialized Step 1 block unmaterialized."""
    manager = make_full_mamba_manager(
        dcp_world_size=1,
        hash_block_size=16,
        full_block_size=16,
        mamba_block_size=16,
        num_blocks=32,
        num_prefill_checkpoint_blocks=1,
    )
    tokens = list(range(33))

    # Step 1: commit blocks for [0, 32).
    req0 = make_request("req0", tokens, 16, sha256)
    cb0, nc0, _ = manager.get_computed_blocks(req0)
    assert manager.allocate_slots(req0, len(tokens), nc0, cb0) is not None
    manager.new_step_starts()

    # Step 2: req1 skips prefix lookup and caches duplicate blocks under the
    # same hashes.
    req1 = make_request("req1", tokens, 16, sha256)
    assert manager.allocate_slots(req1, len(tokens)) is not None

    # req2 hits the Step 1 materialized blocks and must be admitted in Step 2.
    req2 = make_request("req2", tokens, 16, sha256)
    cb2, nc2, _ = manager.get_computed_blocks(req2)
    assert nc2 == 32
    assert manager.allocate_slots(req2, len(tokens) - nc2, nc2, cb2) is not None


@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("resume_from_hit", [False, True])
def test_resumed_prefill_never_caches_skipped_block_as_decode_boundary(
    async_scheduling: bool, resume_from_hit: bool
):
    """Regression test for #70066: a preempted request resuming past its
    original prompt length (prompt=50, resumed to 95, block_size=64,
    retention_interval=0) must never export a transient checkpoint at 80 or
    cache block 0 as state@64 when freed (even under async scheduling or
    when resuming from a partial hit at 48). Crossing block 1 (128) during
    subsequent decode must still cache state@128 on free.
    """
    hash_block_size = 16
    mamba_block_size = 64
    manager = make_full_mamba_manager(
        dcp_world_size=1,
        hash_block_size=hash_block_size,
        full_block_size=hash_block_size,
        mamba_block_size=mamba_block_size,
        num_blocks=64,
        num_prefill_checkpoint_blocks=1,
    )
    manager.coordinator.retention_interval = 0
    mamba_manager = manager.coordinator.single_type_managers[1]
    mamba_manager.keep_decode_resume_state = True

    tokens = list(range(200))
    if resume_from_hit:
        # Populate prefix cache with state@48 via a prior prompt of length 50.
        seed = make_request("seed", tokens[:50], hash_block_size, sha256)
        assert manager.allocate_slots(seed, 50) is not None
        seed_ckpts, seed_retained = manager.take_mamba_prefill_checkpoints()
        assert seed_ckpts[1][seed.request_id][0] == 48
        manager.block_pool.free_blocks(seed_retained)
        manager.free(seed)
        manager.new_step_starts()

    # Preempted request: 50 prompt tokens + 45 output tokens = 95 tokens total.
    request = make_request("resumed", tokens[:50], hash_block_size, sha256)
    request.append_output_token_ids(tokens[50:95])
    computed_blocks, num_hit, _ = manager.get_computed_blocks(request)
    assert num_hit == (48 if resume_from_hit else 0)

    # Step 1: resumed prefill [num_hit, 95) in one pass.
    step1_blocks = manager.allocate_slots(
        request, 95 - num_hit, num_hit, computed_blocks
    )
    assert step1_blocks is not None
    ckpts, ckpt_retained = manager.take_mamba_prefill_checkpoints()
    _, cow_retained = manager.take_kv_cache_block_copies()
    if resume_from_hit:
        # 48 was already hit, 80 is transient -> no checkpoint exported.
        assert not ckpts
    else:
        # Reusable prompt checkpoint at 48 is exported into a detached block;
        # transient position 80 is never exported.
        offset, block_id = ckpts[1][request.request_id]
        assert offset == 48
        assert block_id not in manager.get_block_ids(request.request_id)[1]
    assert manager.block_pool.get_cached_block(request.block_hashes[4], [1]) is None
    assert manager.block_pool.get_cached_block(request.block_hashes[3], [1]) is None

    if async_scheduling:
        # Step 2 (decode [95, 96)) scheduled before Step 1 completes on GPU.
        request.num_computed_tokens = 95
        request.num_in_flight_tokens = 95
        manager.new_step_starts()
        decode_blocks = manager.allocate_slots(request, 1)
        assert decode_blocks is not None
        decode_ckpts, _ = manager.take_mamba_prefill_checkpoints()
        assert not decode_ckpts
        # Step 1 now completes: processed_computed_tokens becomes 95.
        request.num_computed_tokens = 96
        request.num_in_flight_tokens = 1
        manager.block_pool.free_blocks(ckpt_retained + cow_retained)
    else:
        request.num_computed_tokens = 95
        manager.block_pool.free_blocks(ckpt_retained + cow_retained)
        manager.new_step_starts()

    # Freeing before crossing 128 must NEVER cache block 0 under the 64-token hash.
    manager.free(request)
    assert manager.block_pool.get_cached_block(request.block_hashes[3], [1]) is None
    manager.new_step_starts()

    # Now verify that decoding past 128 AFTER resumed prefill DOES cache state@128.
    request2 = make_request("resumed_then_decode", tokens[:50], hash_block_size, sha256)
    request2.append_output_token_ids(tokens[50:95])
    computed_blocks, num_hit, _ = manager.get_computed_blocks(request2)
    req2_blocks = manager.allocate_slots(
        request2, 95 - num_hit, num_hit, computed_blocks
    )
    assert req2_blocks is not None
    _, ckpt_retained = manager.take_mamba_prefill_checkpoints()
    _, cow_retained = manager.take_kv_cache_block_copies()
    manager.block_pool.free_blocks(ckpt_retained + cow_retained)
    request2.num_computed_tokens = 95
    manager.new_step_starts()

    for pos in range(95, 130):
        request2.append_output_token_ids([tokens[pos]])
        assert manager.allocate_slots(request2, 1) is not None
        request2.num_computed_tokens = pos + 1
        manager.new_step_starts()

    manager.free(request2)
    # Block 0 (64) was crossed during prefill -> still NOT cached.
    assert manager.block_pool.get_cached_block(request2.block_hashes[3], [1]) is None
    # Block 1 (128) was crossed during decode -> cached on free!
    hit_128 = manager.block_pool.get_cached_block(request2.block_hashes[7], [1])
    assert hit_128 is not None and hit_128[0].block_hash_num_tokens == 128


def test_two_token_resumed_prefill_crossing_block_boundary_never_caches_skipped_block():
    """A 2-token resumed prefill `[63, 65)` (`prompt=50, num_tokens=65,
    block_size=64`) has `start + 1 == prefill_end` yet runs as prefill and
    skips block 0's end state at 64. Freeing it must not cache block 0 as
    state@64."""
    hash_block_size = 16
    mamba_block_size = 64
    manager = make_full_mamba_manager(
        dcp_world_size=1,
        hash_block_size=hash_block_size,
        full_block_size=hash_block_size,
        mamba_block_size=mamba_block_size,
        num_blocks=32,
        num_prefill_checkpoint_blocks=1,
    )
    manager.coordinator.retention_interval = 0
    mamba_manager = manager.coordinator.single_type_managers[1]
    mamba_manager.keep_decode_resume_state = True

    tokens = list(range(80))
    request = make_request("resumed_2tok", tokens[:50], hash_block_size, sha256)
    request.append_output_token_ids(tokens[50:65])

    # Chunk 1 stops at 63 (mid-block), leaving state@63 in block 0.
    assert manager.allocate_slots(request, 63) is not None
    _, retained = manager.take_mamba_prefill_checkpoints()
    manager.block_pool.free_blocks(retained)
    request.num_computed_tokens = 63
    manager.new_step_starts()

    # Chunk 2 runs 2-token resumed prefill [63, 65), skipping state@64.
    assert manager.allocate_slots(request, 2) is not None
    request.num_computed_tokens = 65
    manager.new_step_starts()

    manager.free(request)
    assert manager.block_pool.get_cached_block(request.block_hashes[3], [1]) is None


def test_rollback_mamba_prefill_checkpoint_restores_pool_and_state():
    """Freeing a request before its same-step detached checkpoint is drained
    (e.g. PRIORITY preemption) evicts its hash, frees its block, clears its
    offload/cache tracking, omits it from take_mamba_prefill_checkpoints, and
    preserves same-step protection for another request sharing that hash."""
    hash_block_size = 16
    mamba_block_size = 64
    manager = make_full_mamba_manager(
        dcp_world_size=1,
        hash_block_size=hash_block_size,
        full_block_size=hash_block_size,
        mamba_block_size=mamba_block_size,
        num_blocks=64,
        num_prefill_checkpoint_blocks=1,
    )
    manager.coordinator.retention_interval = 0

    free_before = manager.block_pool.get_num_free_blocks()
    tokens = list(range(120))
    request = make_request("victim", tokens[:50], hash_block_size, sha256)
    assert manager.allocate_slots(request, 50) is not None
    assert manager.estimate_cached_tokens(request) == 48
    ckpt_hash = request.block_hashes[48 // hash_block_size - 1]
    assert manager.block_pool.get_cached_block(ckpt_hash, [1]) is not None

    manager.free(request)
    assert manager.block_pool.get_cached_block(ckpt_hash, [1]) is None
    assert manager.estimate_cached_tokens(request) == 0
    assert manager.take_boundary_state_offloads() == {}
    assert manager.take_mamba_prefill_checkpoints() == ({}, [])
    assert manager.block_pool.get_num_free_blocks() == free_before
    manager.new_step_starts()

    # Two running requests finishing chunk 2 [64, 120) in the same step cache
    # the same checkpoint hash@112. Rolling back one must not drop same-step
    # protection for the surviving peer's uncomputed checkpoint block.
    peer = make_request("peer", tokens, hash_block_size, sha256)
    victim2 = make_request("victim2", tokens, hash_block_size, sha256)
    assert manager.allocate_slots(peer, 64) is not None
    assert manager.allocate_slots(victim2, 64) is not None
    peer.num_computed_tokens = 64
    victim2.num_computed_tokens = 64
    manager.new_step_starts()

    assert manager.allocate_slots(peer, 56) is not None
    assert manager.allocate_slots(victim2, 56) is not None
    manager.free(victim2)

    late = make_request("late", tokens, hash_block_size, sha256)
    computed_blocks, num_hit, _ = manager.get_computed_blocks(late)
    assert num_hit == 112
    # Must still be deferred because `peer`'s checkpoint block hasn't executed.
    assert manager.allocate_slots(late, 8, num_hit, computed_blocks) is None
    ckpts, retained = manager.take_mamba_prefill_checkpoints()
    assert set(ckpts[1]) == {peer.request_id}
    manager.block_pool.free_blocks(retained)
    manager.free(peer)


def _fa_mamba_dflash_manager(sliding_window: int = 16):
    """Full attention (block 8) + Mamba (block 8, prefix caching) + a DFlash
    drafter sliding-window group (block 4), hashed at 2 tokens: the K3.1
    hybrid decode layout (MLA + KDA + DSpark SWA groups, prefix-match unit
    below the block) in miniature."""
    hash_block_size = 2
    kv_cache_config = KVCacheConfig(
        num_blocks=128,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group(
                ["full"],
                AttentionSpec(
                    block_size=8, num_kv_heads=1, head_size=1, dtype=torch.float32
                ),
            ),
            new_kv_cache_group(
                ["mamba"],
                MambaSpec(block_size=8, shapes=(1, 1), dtypes=(torch.float32,)),
                MambaManager.config(enable_prefix_caching=True),
            ),
            new_kv_cache_group(
                ["draft"],
                DFlashSlidingWindowManager.layer_config(
                    AttentionSpec(
                        block_size=4, num_kv_heads=1, head_size=1, dtype=torch.float32
                    ),
                    sliding_window=sliding_window,
                    num_speculative_tokens=2,
                ),
            ),
        ],
    )
    return make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )


def test_partial_tail_truncation_keeps_lagging_dflash_group():
    """P50 (k31-gb300-ht): a connector lookup whose full-attention hit ends
    inside a block (at the previous turn's prompt-tail entry), with a DFlash
    drafter group lagging below the block-aligned endpoint because cache
    pressure evicted its window blocks while the full-attention blocks
    survived. The scheduler truncates to the aligned endpoint when a longer
    remote hit exists; the lagging drafter group must keep only what it holds
    (the load pulls the rest) instead of tripping the full-coverage assert."""
    manager = _fa_mamba_dflash_manager()
    producer = make_request("producer", list(range(46)), 2, sha256)
    blocks, num_computed, _ = manager.get_computed_blocks(producer)
    assert (
        manager.allocate_slots(
            producer, 46, num_computed, blocks, full_sequence_must_fit=True
        )
        is not None
    )
    draft_ids = [b.block_id for b in manager.coordinator.get_blocks("producer")[2]]
    manager.free(producer)
    manager.new_step_starts()
    # Cache pressure: the drafter blocks holding tokens 32..39 are evicted.
    manager.block_pool.evict_blocks({draft_ids[8], draft_ids[9]})

    consumer = make_request(
        "consumer", list(range(46)) + [1000, 1001], 2, sha256
    )
    blocks, num_local, _, diverged = manager.get_computed_blocks_for_connector(
        consumer
    )
    fa_blocks, _, draft_blocks = blocks.blocks
    aligned = num_local - num_local % 8
    assert num_local % 8 != 0, num_local
    assert diverged
    # The drafter group lags below the aligned endpoint.
    assert len(draft_blocks) < aligned // 4, (num_local, len(draft_blocks))

    truncated = manager.truncate_computed_blocks(blocks, aligned)
    t_fa, _, t_draft = truncated.blocks
    assert len(t_fa) == aligned // 8
    assert [b.block_id for b in t_draft] == [b.block_id for b in draft_blocks]
    # Pure view.
    assert len(blocks.blocks[0]) == len(fa_blocks)

    # The scheduler's async-load allocation then backs the drafter tail with
    # fresh (unhashed) blocks for the load to fill.
    num_external = 47 - aligned
    new_blocks = manager.allocate_slots(
        consumer,
        0,
        num_new_computed_tokens=aligned,
        new_computed_blocks=truncated,
        num_external_computed_tokens=num_external,
        delay_cache_blocks=True,
    )
    assert new_blocks is not None
    draft_held = manager.coordinator.get_blocks("consumer")[2]
    assert len(draft_held) == -(-47 // 4)
    assert all(
        b.is_null or b.block_hash is None for b in draft_held[len(draft_blocks) :]
    )


def test_truncate_still_requires_full_attention_coverage():
    """Only full attention is downward-closed: a short full-attention group
    is still an accounting error."""
    manager = _fa_mamba_dflash_manager()
    producer = make_request("producer", list(range(24)), 2, sha256)
    blocks, num_computed, _ = manager.get_computed_blocks(producer)
    assert manager.allocate_slots(producer, 24, num_computed, blocks) is not None
    manager.free(producer)
    manager.new_step_starts()
    consumer = make_request("consumer", list(range(24)) + [999], 2, sha256)
    blocks, num_local, _ = manager.get_computed_blocks(consumer)
    assert num_local >= 16
    fa, mamba, draft = (list(g) for g in blocks.blocks)
    short_fa = manager.create_kv_cache_blocks((fa[:1], mamba, draft))
    with pytest.raises(AssertionError):
        manager.truncate_computed_blocks(short_fa, 16)
    short_draft = manager.create_kv_cache_blocks((fa, mamba, draft[:1]))
    t = manager.truncate_computed_blocks(short_draft, 16)
    assert [len(g) for g in t.blocks][0] == 2
    assert len(t.blocks[2]) == min(1, len(draft))


def test_lagging_group_partial_tail_trimmed_to_full_blocks():
    """A lagging non-Mamba group's sub-block tail block (a DFlash prompt-tail
    entry) is dropped, since copy-on-write keys on the request-level endpoint;
    groups at the full-attention hit and Mamba groups are untouched."""
    manager = _fa_mamba_dflash_manager()
    pool = manager.block_pool
    blocks = pool.get_new_blocks(20)
    fa, mamba, draft = blocks[:6], blocks[6:8], blocks[8:20]
    out = manager._trim_lagging_partial_tails((fa, mamba, draft), (46, 40, 42), 46)
    assert len(out[0]) == 6  # at the FA hit: untouched (CoW handles it)
    assert len(out[1]) == 2  # Mamba: untouched
    assert len(out[2]) == 42 // 4  # 10 full blocks; tail block 10 dropped
    out = manager._trim_lagging_partial_tails((fa, mamba, draft[:11]), (46, 40, 44), 46)
    assert len(out[2]) == 11  # block-aligned lag: nothing to trim


@pytest.mark.parametrize(
    "num_prompt_tokens,first_end,grown_end",
    [
        # The first end is the prompt's reusable boundary: a full block, then a
        # partial tail.
        (5, 4, 5),
        (7, 6, 7),
        # The first end's block is neither the checkpoint nor the running block
        # of the grown chunk, mid-prompt and at the prompt end.
        (21, 8, 16),
        (17, 8, 17),
    ],
)
def test_same_step_grown_chunk_keys_only_written_states(
    num_prompt_tokens, first_end, grown_end
):
    """The scheduler's leftover-budget fill grows a chunk past the end its first
    allocation keyed in the same step. Forward writes the checkpoint and the
    running state of the grown chunk only, so nothing else may stay keyed,
    copied or handed to the connector."""
    hash_block_size, mamba_block_size, start = 2, 4, 2
    manager = make_full_mamba_manager(
        dcp_world_size=1,
        hash_block_size=hash_block_size,
        full_block_size=hash_block_size,
        mamba_block_size=mamba_block_size,
        num_prefill_checkpoint_blocks=1,
        prefill_checkpoint_alignment=hash_block_size,
    )
    prompt = [i // hash_block_size for i in range(num_prompt_tokens)]
    req0 = make_request("0", prompt, hash_block_size, sha256)
    computed_blocks, num_computed, _ = manager.get_computed_blocks(req0)
    assert manager.allocate_slots(req0, start, num_computed, computed_blocks)
    req0.num_computed_tokens = start
    manager.new_step_starts()
    drain_boundary_state_offloads(manager)

    assert manager.allocate_slots(req0, first_end - start) is not None
    # Same step (num_computed_tokens unchanged).
    assert manager.allocate_slots(req0, grown_end - start) is not None

    ckpts, ckpt_blocks = manager.take_mamba_prefill_checkpoints()
    blocks = manager.get_blocks("0").blocks[1]
    checkpoints = {
        (block_id, start + offset) for offset, block_id in ckpts.get(1, {}).values()
    }
    written = checkpoints | {(blocks[-1].block_id, grown_end)}
    keyed = {
        (block.block_id, block.block_hash_num_tokens)
        for block in manager.block_pool.blocks
        if (block.block_hash_num_tokens or 0) > start
        and block.block_hash is not None
        and get_group_id(block.block_hash) == 1
    }
    assert keyed and keyed <= written
    if grown_end == num_prompt_tokens:
        assert checkpoints <= keyed
    offloads = drain_boundary_state_offloads(manager)["0"]
    assert {(block_id, num_tokens) for _, block_id, num_tokens in offloads} == keyed
    copies, retained = manager.take_kv_cache_block_copies()
    assert not {c.src_block_id for c in copies} & {b for b, _ in written}

    manager.block_pool.free_blocks(retained + ckpt_blocks)
    manager.free(req0)
