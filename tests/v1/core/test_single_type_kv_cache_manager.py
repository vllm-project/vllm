# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import random

import pytest
import torch

from tests.v1.core.utils import new_kv_cache_group
from vllm.config import VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import get_kv_cache_coordinator
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    get_request_block_hasher,
    init_none_hash,
    make_block_hash_with_group_id,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    CircularBufferManager,
    DFlashSlidingWindowManager,
    FullAttentionManager,
    MambaManager,
    RSWAManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
)
from vllm.v1.request import Request

pytestmark = pytest.mark.cpu_test


def test_external_computed_blocks_do_not_corrupt_free_pool():
    block_size = 4
    spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
    )
    block_pool = BlockPool(
        num_gpu_blocks=10,
        enable_caching=False,
        hash_block_size=block_size,
    )
    manager = FullAttentionManager(
        new_kv_cache_group(["layer"], spec),
        block_pool=block_pool,
        enable_caching=False,
        kv_cache_group_id=0,
        scheduler_block_size=block_size,
    )
    request_id = "request"
    manager.allocate_new_blocks(
        request_id,
        num_tokens=3 * block_size,
        num_tokens_main_model=3 * block_size,
    )
    num_free_blocks = block_pool.get_num_free_blocks()

    # Speculative allocations can exceed the blocks implied by the eventual
    # external computed-token count. This must not request a negative number
    # of blocks, which inflates the free-queue counter.
    manager.allocate_external_computed_blocks(
        request_id,
        num_local_computed_tokens=0,
        num_external_computed_tokens=block_size,
    )

    assert block_pool.get_num_free_blocks() == num_free_blocks
    assert len(manager.req_to_blocks[request_id]) == 3


def test_mamba_speculative_block_relocation_requires_exclusive_ownership():
    spec = MambaManager.layer_config(
        MambaSpec(block_size=4, shapes=((1, 1),), dtypes=(torch.float32,)),
        enable_prefix_caching=True,
        num_speculative_blocks=1,
    )
    block_pool = BlockPool(num_gpu_blocks=4, enable_caching=True, hash_block_size=4)
    manager = MambaManager(
        new_kv_cache_group(["layer"], spec),
        block_pool=block_pool,
        enable_caching=True,
        kv_cache_group_id=0,
        scheduler_block_size=4,
    )
    block = block_pool.get_new_blocks(1)[0]
    blocks = [block]

    manager._relocate_speculative_block(blocks, 0)

    assert blocks == [block_pool.null_block, block]
    assert block.ref_cnt == 1

    pinned_block = block_pool.get_new_blocks(1)[0]
    block_pool.touch((pinned_block,))
    with pytest.raises(AssertionError, match="exclusively owned and unhashed"):
        manager._relocate_speculative_block([pinned_block], 0)


def test_mamba_retirement_crosses_null_gaps():
    spec = MambaManager.layer_config(
        MambaSpec(block_size=4, shapes=((1, 1),), dtypes=(torch.float32,)),
        enable_prefix_caching=True,
    )
    pool = BlockPool(num_gpu_blocks=8, enable_caching=True, hash_block_size=4)
    manager = MambaManager(
        new_kv_cache_group(["layer"], spec),
        block_pool=pool,
        enable_caching=True,
        kv_cache_group_id=0,
        scheduler_block_size=4,
    )
    old, committed, in_flight = pool.get_new_blocks(3)
    manager.req_to_blocks["r"] = [old, pool.null_block, committed, in_flight]

    # The state at token 12 and the following in-flight state must survive.
    for _ in range(2):
        manager.remove_skipped_blocks("r", processed_computed_tokens=12)
        assert manager.req_to_blocks["r"] == [
            pool.null_block,
            pool.null_block,
            committed,
            in_flight,
        ]
        assert old.ref_cnt == 0
        assert committed.ref_cnt == in_flight.ref_cnt == 1
        assert pool.get_num_free_blocks() == 5

    manager.free("r")
    manager.req_to_blocks["r"] = pool.get_new_blocks(2)
    manager.remove_skipped_blocks("r", processed_computed_tokens=5)
    assert manager.req_to_blocks["r"][0].is_null
    assert manager.req_to_blocks["r"][1].ref_cnt == 1


@pytest.mark.parametrize("block_size", [3584, 4608])
@pytest.mark.parametrize("in_flight_chunks", [0, 1, 2])
def test_mamba_retirement_bounds_prefill_states(block_size, in_flight_chunks):
    spec = MambaManager.layer_config(
        MambaSpec(block_size=block_size, shapes=((1, 1),), dtypes=(torch.float32,)),
        enable_prefix_caching=True,
        num_speculative_blocks=5,
    )
    pool = BlockPool(num_gpu_blocks=1000, enable_caching=True, hash_block_size=256)
    manager = MambaManager(
        new_kv_cache_group(["layer"], spec),
        block_pool=pool,
        enable_caching=True,
        kv_cache_group_id=0,
        scheduler_block_size=block_size,
    )
    initial_free = pool.get_num_free_blocks()
    chunk = 8192 // block_size * block_size
    peak_held = 0
    # Replay full prefill chunks with an async committed-token lag.
    for target in range(chunk, 480031 + 1, chunk):
        computed = target - chunk
        committed = max(0, computed - in_flight_chunks * chunk)
        manager.remove_skipped_blocks("r", committed)
        manager.get_num_blocks_to_allocate(
            "r", target + 5, [], computed, computed, target
        )
        manager.allocate_new_blocks("r", target + 5, target)
        peak_held = max(peak_held, initial_free - pool.get_num_free_blocks())

    # Five speculative blocks, current/previous states, and bounded in-flight states.
    assert peak_held == 7 + in_flight_chunks
    manager.free("r")
    assert pool.get_num_free_blocks() == initial_free


@pytest.mark.parametrize("block_size", [896, 1536])
@pytest.mark.parametrize("num_speculative_blocks", [0, 1, 4])
@pytest.mark.parametrize("prompt_tokens", [25121, 704547])
def test_mamba_checkpoint_admission_matches_allocation(
    block_size, num_speculative_blocks, prompt_tokens
):
    """Checkpoint admission must match the subsequent physical allocation."""
    spec = MambaManager.layer_config(
        MambaSpec(block_size=block_size, shapes=((1, 1),), dtypes=(torch.float32,)),
        enable_prefix_caching=True,
        num_speculative_blocks=num_speculative_blocks,
        num_prefill_checkpoint_blocks=1,
        prefill_checkpoint_alignment=64,
    )
    pool = BlockPool(
        num_gpu_blocks=2048,
        enable_caching=True,
        hash_block_size=128,
    )
    manager = MambaManager(
        new_kv_cache_group(["layer"], spec),
        block_pool=pool,
        enable_caching=True,
        kv_cache_group_id=0,
        scheduler_block_size=block_size,
    )
    request_id = "prefill"
    computed_tokens = 23040

    def estimate(num_tokens, total_computed_tokens, apply_admission_cap):
        return manager.get_num_blocks_to_allocate(
            request_id=request_id,
            num_tokens=num_tokens,
            new_computed_blocks=[],
            total_computed_tokens=total_computed_tokens,
            num_local_computed_tokens=total_computed_tokens,
            num_tokens_main_model=num_tokens,
            apply_admission_cap=apply_admission_cap,
        )

    estimate(computed_tokens, 0, False)
    manager.allocate_new_blocks(request_id, computed_tokens, computed_tokens)
    assert request_id in manager._allocated_block_reqs

    admission_estimate = estimate(prompt_tokens, computed_tokens, True)
    allocation_estimate = estimate(prompt_tokens, computed_tokens, False)

    free_before = pool.get_num_free_blocks()
    manager.allocate_new_blocks(request_id, prompt_tokens, prompt_tokens)
    ckpt = manager.prepare_prefill_checkpoint(
        None,
        computed_tokens,
        prompt_tokens,
    )
    allocated = free_before - pool.get_num_free_blocks()

    assert admission_estimate == allocation_estimate == allocated
    assert ckpt is not None
    pool.free_blocks([ckpt[1]])


@pytest.mark.parametrize("num_speculative_blocks", [1, 2, 3])
@pytest.mark.parametrize("first_chunk_blocks", [2, 4])
@pytest.mark.parametrize("retention_interval", [0, None])
def test_mamba_checkpoint_hash_maps_only_to_checkpoint_block(
    num_speculative_blocks, first_chunk_blocks, retention_interval
):
    """A checkpoint step must not leave a never-written speculative block
    cached."""
    block_size = 128
    spec = MambaManager.layer_config(
        MambaSpec(block_size=block_size, shapes=((1, 1),), dtypes=(torch.float32,)),
        enable_prefix_caching=True,
        num_speculative_blocks=num_speculative_blocks,
        num_prefill_checkpoint_blocks=1,
        prefill_checkpoint_alignment=16,
    )
    pool = BlockPool(num_gpu_blocks=64, enable_caching=True, hash_block_size=128)
    manager = MambaManager(
        new_kv_cache_group(["layer"], spec),
        block_pool=pool,
        enable_caching=True,
        kv_cache_group_id=0,
        scheduler_block_size=block_size,
    )
    init_none_hash(sha256)
    prompt_tokens = 6 * block_size + 50
    request = Request(
        request_id="r",
        prompt_token_ids=list(range(prompt_tokens)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(block_size, sha256),
    )

    def step(start, end):
        estimate = manager.get_num_blocks_to_allocate("r", end, [], start, start, end)
        free_before = pool.get_num_free_blocks()
        manager.allocate_new_blocks("r", end, end)
        ckpt = manager.prepare_prefill_checkpoint(request, start, end)
        manager.cache_blocks(
            request,
            end,
            retention_interval=retention_interval,
            replay_boundaries=(5 * block_size,),
        )
        assert free_before - pool.get_num_free_blocks() == estimate
        request.num_computed_tokens = end
        return ckpt

    first_ckpt = step(0, first_chunk_blocks * block_size)
    if first_ckpt is not None:
        pool.free_blocks([first_ckpt[1]])
    speculative_blocks = manager.req_to_blocks["r"][-num_speculative_blocks:]
    manager.new_step_starts()
    ckpt = step(first_chunk_blocks * block_size, prompt_tokens)

    assert ckpt is not None
    offset, checkpoint_block = ckpt
    checkpoint_position = first_chunk_blocks * block_size + offset
    assert checkpoint_block not in manager.req_to_blocks["r"]
    assert all(b.block_hash is None for b in speculative_blocks)
    block_hash = request.block_hashes[checkpoint_position // block_size - 1]
    assert pool.get_cached_block(block_hash, [0]) == [checkpoint_block]
    pool.free_blocks([checkpoint_block])


def get_sliding_window_manager(
    sliding_window_spec,
    block_pool,
    enable_caching=True,
    needs_kv_cache_zeroing=False,
):
    # Tests don't exercise admission gating; pass a large cap that is a no-op.
    return sliding_window_spec.manager_cls(
        new_kv_cache_group(["layer"], sliding_window_spec),
        block_pool=block_pool,
        enable_caching=enable_caching,
        kv_cache_group_id=0,
        scheduler_block_size=sliding_window_spec.spec.block_size,
        needs_kv_cache_zeroing=needs_kv_cache_zeroing,
        max_admission_blocks_per_request=10**9,
    )


def new_dflash_window_layer(num_speculative_tokens=2, **params):
    # A 10-token tail by default: the 8-token window plus 2 drafts.
    return DFlashSlidingWindowManager.layer_config(
        AttentionSpec(block_size=4, num_kv_heads=1, head_size=1, dtype=torch.float32),
        sliding_window=8,
        num_speculative_tokens=num_speculative_tokens,
        **params,
    )


def new_dflash_window_manager(layer, num_gpu_blocks, max_admission_blocks=10**9):
    return layer.manager_cls(
        new_kv_cache_group(["layer"], layer),
        block_pool=BlockPool(
            num_gpu_blocks=num_gpu_blocks, enable_caching=False, hash_block_size=4
        ),
        enable_caching=False,
        kv_cache_group_id=0,
        scheduler_block_size=4,
        max_admission_blocks_per_request=max_admission_blocks,
    )


def test_dflash_window_backs_only_each_chunks_tail():
    """Each chunk backs only its trailing tail, and freeing reaches the tails
    that later chunks' null runs sit above."""
    manager = new_dflash_window_manager(
        new_dflash_window_layer(), num_gpu_blocks=32, max_admission_blocks=8
    )
    block_pool = manager.block_pool
    num_free_blocks = block_pool.get_num_free_blocks()

    # Two 40-token chunks plus a lookahead slot: blocks below
    # (num_target_tokens - tail_tokens) // block_size stay null.
    for num_computed, num_target_tokens in ((0, 40), (40, 80)):
        num_tokens = num_target_tokens + 1
        assert (
            manager.get_num_blocks_to_allocate(
                "r", num_tokens, [], num_computed, num_computed, num_target_tokens
            )
            == 4
        )
        manager.allocate_new_blocks("r", num_tokens, num_target_tokens)

    def resident_blocks() -> list[int]:
        return [i for i, b in enumerate(manager.req_to_blocks["r"]) if not b.is_null]

    assert resident_blocks() == [7, 8, 9, 10, 17, 18, 19, 20]
    assert block_pool.get_num_free_blocks() == num_free_blocks - 8

    # Processed tokens have no drafts in flight, so 80 of them keep only the
    # window from token 73 (block 18), like plain sliding window.
    manager.remove_skipped_blocks("r", 80)
    assert resident_blocks() == [18, 19, 20]
    assert block_pool.get_num_free_blocks() == num_free_blocks - 3

    # Admission subtracts the three held blocks from the eight-block cap.
    assert manager.get_num_blocks_to_reserve("r", 81) == 5

    # A later chunk adds four blocks, with another null run before its tail.
    manager.allocate_new_blocks("r", 121, 120)
    assert block_pool.get_num_free_blocks() == num_free_blocks - 7
    assert manager.get_num_blocks_to_reserve("r", 121) == 1


@pytest.mark.parametrize("max_in_flight_steps", [1, 2])
def test_dflash_window_tail_covers_reads_after_rejected_drafts(max_in_flight_steps):
    """An allocation's target tokens count the drafts of every step in flight.
    If all of them are rejected, the next draft step reads the window below
    the accepted tokens, which must still be backed."""
    num_speculative_tokens = 3
    layer = new_dflash_window_layer(
        num_speculative_tokens=num_speculative_tokens,
        max_in_flight_steps=max_in_flight_steps,
    )
    manager = new_dflash_window_manager(layer, num_gpu_blocks=128)
    # Every alignment of the tail start within a block.
    for num_target_tokens in range(40, 48):
        req_id = str(num_target_tokens)
        manager.allocate_new_blocks(req_id, num_target_tokens, num_target_tokens)
        num_accepted_tokens = (
            num_target_tokens - num_speculative_tokens * max_in_flight_steps
        )
        first_read = (
            num_accepted_tokens - layer.manager_config.params.sliding_window + 1
        )
        blocks = manager.req_to_blocks[req_id]
        assert blocks[0].is_null
        assert not any(block.is_null for block in blocks[first_read // 4 :])


def test_dflash_window_admission_cap_counts_in_flight_tails():
    config = new_dflash_window_layer(
        num_speculative_tokens=1, max_in_flight_steps=2
    ).manager_config
    # The processed prefix's window and two in-flight tails, 4 blocks each,
    # below the plain sliding-window bound for 100 in-flight tokens.
    assert DFlashSlidingWindowManager.max_admission_blocks(config, 4, 100, 1000) == 12
    # The 7-token window below the processed tokens plus 4 in-flight tokens
    # spans at most 4 blocks, as for plain sliding window.
    assert DFlashSlidingWindowManager.max_admission_blocks(config, 4, 4, 1000) == 4


@pytest.mark.parametrize(("num_tokens", "num_reserved_blocks"), [(5, 2), (200, 12)])
def test_dflash_window_admission_reserves_at_most_the_request_span(
    num_tokens, num_reserved_blocks
):
    """A short request never holds more drafter blocks than its tokens span, so
    admission reserves the smaller of that span and the cap."""
    manager = new_dflash_window_manager(
        new_dflash_window_layer(), num_gpu_blocks=64, max_admission_blocks=12
    )
    assert manager.get_num_blocks_to_reserve("r", num_tokens) == num_reserved_blocks


@pytest.mark.parametrize(
    ("num_speculative_tokens", "num_lookahead_tokens", "chunks"),
    [
        (2, 3, [5] * 20),  # decode-sized steps: the window bound applies
        (3, 3, [2] + [40] * 8),  # long chunks: the tail bound applies
    ],
)
def test_dflash_window_admission_cap_covers_lookahead_slots(
    num_speculative_tokens, num_lookahead_tokens, chunks
):
    """Each allocation also backs the drafts' lookahead slots past its target
    tokens, so the cap that sizes the pool and gates admission counts them."""
    layer = new_dflash_window_layer(
        num_speculative_tokens=num_speculative_tokens,
        num_lookahead_tokens=num_lookahead_tokens,
    )
    manager = new_dflash_window_manager(layer, num_gpu_blocks=64)

    num_target_tokens = 0
    max_held = 0
    for chunk in chunks:
        num_computed = num_target_tokens
        manager.remove_skipped_blocks("r", num_computed)
        num_target_tokens += chunk
        num_tokens = num_target_tokens + num_lookahead_tokens
        manager.get_num_blocks_to_allocate(
            "r", num_tokens, [], num_computed, num_computed, num_target_tokens
        )
        manager.allocate_new_blocks("r", num_tokens, num_target_tokens)
        held = sum(not block.is_null for block in manager.req_to_blocks["r"])
        max_held = max(max_held, held)

    # One step in flight, so at most one chunk of in-flight tokens.
    config = layer.manager_config
    cap = DFlashSlidingWindowManager.max_admission_blocks(config, 4, max(chunks), 1000)
    cap_without_lookahead = DFlashSlidingWindowManager.max_admission_blocks(
        config.replace_params(num_lookahead_tokens=0), 4, max(chunks), 1000
    )
    assert cap is not None
    assert cap_without_lookahead is not None
    assert cap_without_lookahead < max_held <= cap


@pytest.mark.parametrize(
    ("cached", "max_length", "num_hit_blocks"),
    [
        ({8, 9}, 40, 10),  # the window before the request end is cached
        ({8}, 40, 9),  # a missing block ends the hit there
        ({7, 9}, 40, 8),  # the window's first block is missing: no drafter KV
        (set(), 24, 6),  # the hit ends below the window: no drafter KV needed
    ],
)
def test_dflash_window_hit_needs_only_the_window_before_request_end(
    cached, max_length, num_hit_blocks
):
    block_size = 4
    block_pool = BlockPool(
        num_gpu_blocks=32, enable_caching=True, hash_block_size=block_size
    )
    block_hashes = [BlockHash(str(i).encode()) for i in range(10)]
    for i in cached:
        block_pool.cached_block_hash_to_block.insert(
            make_block_hash_with_group_id(block_hashes[i], 0), block_pool.blocks[i + 10]
        )

    # The first draft of a 41-token request reads tokens 34..40, so the hit
    # needs drafter blocks from block 8 on, not the 10-token tail's block 7.
    (blocks,), hit_length = DFlashSlidingWindowManager.find_longest_cache_hit(
        block_hashes=block_hashes,
        max_length=max_length,
        kv_cache_group_ids=[0],
        block_pool=block_pool,
        block_size=block_size,
        manager_config=new_dflash_window_layer().manager_config,
        alignment_tokens=block_size,
        num_request_tokens=41,
    )

    assert hit_length == num_hit_blocks * block_size
    assert [b.block_id for b in blocks] == [
        i + 10 if i >= 8 else 0 for i in range(num_hit_blocks)
    ]


@pytest.mark.parametrize(
    ("retention_interval", "cached"), [(None, [2, 3, 4, 7, 8, 9]), (0, [8])]
)
def test_dflash_window_sparse_retention_caches_only_what_a_replay_reads(
    retention_interval, cached
):
    """Sparse retention caches only the blocks a replay of the prompt reads,
    not every chunk's tail, and the replay still hits."""
    block_pool = BlockPool(num_gpu_blocks=32, enable_caching=True, hash_block_size=4)
    layer = new_dflash_window_layer()
    manager = get_sliding_window_manager(layer, block_pool)
    init_none_hash(sha256)
    request = Request(
        request_id="r",
        prompt_token_ids=list(range(40)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(4, sha256),
    )
    for start, end in [(0, 20), (20, 40)]:
        manager.remove_skipped_blocks("r", start)
        manager.allocate_new_blocks("r", end, end)
        manager.cache_blocks(
            request, end, retention_interval=retention_interval, replay_boundaries=[39]
        )

    assert [
        i
        for i, block_hash in enumerate(request.block_hashes)
        if block_pool.get_cached_block(block_hash, [0])
    ] == cached
    _, hit_length = DFlashSlidingWindowManager.find_longest_cache_hit(
        block_hashes=request.block_hashes,
        max_length=39,
        kv_cache_group_ids=[0],
        block_pool=block_pool,
        block_size=4,
        manager_config=layer.manager_config,
        alignment_tokens=4,
        num_request_tokens=40,
    )
    assert hit_length == 36


@pytest.mark.parametrize("num_external_tokens", [40, 41, 43])
def test_dflash_window_load_holds_only_the_window(num_external_tokens):
    """A KV-connector load has no drafts in flight, so it holds the same blocks
    as plain sliding window: a connector moving the window fills all of them."""
    layer = new_dflash_window_layer()

    def held_after_load(layer) -> list[int]:
        manager = new_dflash_window_manager(layer, num_gpu_blocks=32)
        manager.add_local_computed_blocks("r", [], 0, num_external_tokens)
        manager.allocate_external_computed_blocks("r", 0, num_external_tokens)
        manager.allocate_new_blocks("r", num_external_tokens, num_external_tokens)
        blocks = manager.req_to_blocks["r"]
        return [i for i, b in enumerate(blocks) if not b.is_null]

    held = held_after_load(layer)
    assert held == held_after_load(
        SlidingWindowManager.layer_config(layer.spec, sliding_window=8)
    )
    assert held[0] == (num_external_tokens - 8 + 1) // 4


@pytest.mark.parametrize(
    ("num_target_tokens", "resident_blocks"),
    [
        (40, [8, 9]),  # the load's window
        (45, [8, 9, 10, 11]),
        (52, [10, 11, 12]),  # the tail from token 42: no loaded block
        (80, [17, 18, 19]),
    ],
)
def test_dflash_window_chunk_after_load_backs_only_its_tail(
    num_target_tokens, resident_blocks
):
    """A chunk past a KV-connector load leaves the loaded blocks below its tail
    null, and reserves exactly the blocks it backs."""
    block_pool = BlockPool(num_gpu_blocks=32, enable_caching=False, hash_block_size=4)
    manager = get_sliding_window_manager(
        new_dflash_window_layer(), block_pool, enable_caching=False
    )
    num_free_blocks = block_pool.get_num_free_blocks()

    num_external_tokens = 40
    num_blocks = manager.get_num_blocks_to_allocate(
        "r", num_target_tokens, [], num_external_tokens, 0, num_target_tokens
    )
    manager.add_local_computed_blocks("r", [], 0, num_external_tokens)
    manager.allocate_external_computed_blocks(
        "r", 0, num_external_tokens, num_tokens_main_model=num_target_tokens
    )
    manager.allocate_new_blocks("r", num_target_tokens, num_target_tokens)

    blocks = manager.req_to_blocks["r"]
    assert [i for i, b in enumerate(blocks) if not b.is_null] == resident_blocks
    assert num_free_blocks - block_pool.get_num_free_blocks() == num_blocks


def get_chunked_local_attention_manager(
    chunked_local_attention_spec,
    block_pool,
    enable_caching=True,
    needs_kv_cache_zeroing=False,
):
    return ChunkedLocalAttentionManager(
        new_kv_cache_group(["layer"], chunked_local_attention_spec),
        block_pool=block_pool,
        enable_caching=enable_caching,
        kv_cache_group_id=0,
        scheduler_block_size=chunked_local_attention_spec.spec.block_size,
        needs_kv_cache_zeroing=needs_kv_cache_zeroing,
        max_admission_blocks_per_request=10**9,
    )


def test_circular_buffer_allocates_one_block_for_the_request_lifetime():
    block_size = 4
    spec = CircularBufferManager.layer_config(
        AttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=8, dtype=torch.bfloat16
        )
    )
    block_pool = BlockPool(
        num_gpu_blocks=10, enable_caching=True, hash_block_size=block_size
    )
    manager = CircularBufferManager(
        new_kv_cache_group(["layer"], spec),
        block_pool=block_pool,
        enable_caching=True,
        kv_cache_group_id=0,
        scheduler_block_size=block_size,
        needs_kv_cache_zeroing=True,
        max_admission_blocks_per_request=1,
    )
    request_id = "request"

    assert (
        manager.get_num_blocks_to_allocate(
            request_id,
            num_tokens=128,
            new_computed_blocks=[block_pool.blocks[1]],
            total_computed_tokens=0,
            num_local_computed_tokens=0,
            num_tokens_main_model=128,
        )
        == 1
    )
    blocks = manager.allocate_new_blocks(
        request_id, num_tokens=128, num_tokens_main_model=128
    )
    assert len(blocks) == 1
    assert not manager.records_new_block_ids
    assert manager.take_new_block_ids() == []

    for num_tokens in (256, 1024):
        assert (
            manager.get_num_blocks_to_allocate(
                request_id,
                num_tokens,
                [],
                total_computed_tokens=num_tokens - 1,
                num_local_computed_tokens=0,
                num_tokens_main_model=num_tokens,
            )
            == 0
        )
        assert manager.allocate_new_blocks(request_id, num_tokens, num_tokens) == []

    manager.cache_blocks(request_id, 1024, replay_boundaries=(0,))
    manager.remove_skipped_blocks(request_id, 1024)
    assert manager.get_num_skipped_tokens(1024) == 0
    assert manager.req_to_blocks[request_id] == blocks


@pytest.mark.parametrize("record_for_zeroing", [True, False])
def test_external_kpool_tail_zeroing(record_for_zeroing):
    """The kpool tail ring is never zeroed, transferred or not: a pool only
    reads ring slots its own request wrote."""
    spec = CircularBufferManager.layer_config(
        AttentionSpec(block_size=4, num_kv_heads=2, head_size=8, dtype=torch.bfloat16)
    )
    manager = CircularBufferManager(
        new_kv_cache_group(["layer"], spec),
        block_pool=BlockPool(10, enable_caching=True, hash_block_size=4),
        enable_caching=True,
        kv_cache_group_id=0,
        scheduler_block_size=4,
        needs_kv_cache_zeroing=True,
        max_admission_blocks_per_request=1,
    )
    manager.allocate_external_computed_blocks(
        "request", 16, 4, record_for_zeroing=record_for_zeroing
    )
    blocks = manager.req_to_blocks["request"]
    assert len(blocks) == 1
    assert manager.take_new_block_ids() == []
    assert manager.allocate_new_blocks("request", 20, 20) == []
    assert manager.take_new_block_ids() == []


def test_sliding_window_records_new_blocks_for_zeroing():
    block_size = 2
    spec = SlidingWindowManager.layer_config(
        AttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
        ),
        sliding_window=4,
    )
    block_pool = BlockPool(
        num_gpu_blocks=10, enable_caching=False, hash_block_size=block_size
    )
    manager = get_sliding_window_manager(
        spec,
        block_pool,
        enable_caching=False,
        needs_kv_cache_zeroing=True,
    )

    blocks = manager.allocate_new_blocks(
        "request", num_tokens=4, num_tokens_main_model=4
    )

    assert manager.records_new_block_ids
    assert manager.take_new_block_ids() == [block.block_id for block in blocks]
    assert manager.take_new_block_ids() == []


def test_chunked_local_attention_records_new_blocks_for_zeroing():
    block_size = 2
    spec = ChunkedLocalAttentionManager.layer_config(
        AttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
        ),
        attention_chunk_size=4,
    )
    block_pool = BlockPool(
        num_gpu_blocks=10, enable_caching=False, hash_block_size=block_size
    )
    manager = get_chunked_local_attention_manager(
        spec,
        block_pool,
        enable_caching=False,
        needs_kv_cache_zeroing=True,
    )

    blocks = manager.allocate_new_blocks(
        "request", num_tokens=4, num_tokens_main_model=4
    )

    assert manager.records_new_block_ids
    assert manager.take_new_block_ids() == [block.block_id for block in blocks]
    assert manager.take_new_block_ids() == []


def test_chunked_local_attention_possible_cached_prefix():
    block_size = 2
    chunked_local_attention_spec = ChunkedLocalAttentionManager.layer_config(
        AttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
        ),
        attention_chunk_size=4,
    )

    block_pool = BlockPool(
        num_gpu_blocks=100, enable_caching=True, hash_block_size=block_size
    )
    manager = get_chunked_local_attention_manager(
        chunked_local_attention_spec, block_pool
    )

    def run_one_case(block_is_cached, tail_token, expect_length):
        block_hash_list = [
            BlockHash(str(i).encode()) for i in range(len(block_is_cached))
        ]

        block_pool.cached_block_hash_to_block._cache.clear()

        # Mock the block pool with the cached blocks
        for i, (block_hash, is_cached) in enumerate(
            zip(block_hash_list, block_is_cached)
        ):
            if is_cached:
                block_pool.cached_block_hash_to_block.insert(
                    make_block_hash_with_group_id(block_hash, 0),
                    block_pool.blocks[i + 10],
                )

        computed_blocks = manager.find_longest_cache_hit(
            block_hashes=block_hash_list,
            max_length=len(block_hash_list) * block_size + tail_token,
            kv_cache_group_ids=[0],
            block_pool=block_pool,
            block_size=chunked_local_attention_spec.spec.block_size,
            manager_config=chunked_local_attention_spec.manager_config,
            alignment_tokens=block_size,
        )[0][0]
        assert len(computed_blocks) == expect_length

        assert all(
            block == block_pool.null_block
            for block in computed_blocks[: (expect_length - 1) // 2]
        )

    run_one_case([True], 0, 1)
    run_one_case([True], 1, 1)
    run_one_case([True, False], 0, 2)
    run_one_case([True, False], 1, 2)
    run_one_case([True, True], 0, 2)
    run_one_case([True, True], 1, 2)
    run_one_case([True, True, False], 0, 2)
    run_one_case([True, True, False], 1, 2)
    run_one_case([True, True, True], 0, 3)
    run_one_case([True, True, True], 1, 3)
    run_one_case([True, True, True, False], 0, 4)
    run_one_case([True, True, True, False], 1, 4)
    run_one_case([random.choice([True, False])] * 8 + [True], 1, 9)
    run_one_case([random.choice([True, False])] * 8 + [False], 1, 8)
    run_one_case([random.choice([True, False])] * 8 + [True, True], 1, 10)
    run_one_case([random.choice([True, False])] * 8 + [True, False], 0, 10)
    run_one_case([random.choice([True, False])] * 8 + [True, False], 1, 10)
    run_one_case([random.choice([True, False])] * 8 + [False, True], 0, 10)
    run_one_case([random.choice([True, False])] * 8 + [False, True], 1, 10)
    run_one_case([random.choice([True, False])] * 8 + [False, False], 0, 10)
    run_one_case([random.choice([True, False])] * 8 + [False, False], 1, 10)


def test_sliding_window_possible_cached_prefix():
    block_size = 2
    sliding_window_spec = SlidingWindowManager.layer_config(
        AttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
        ),
        sliding_window=4,
    )

    block_pool = BlockPool(
        num_gpu_blocks=100, enable_caching=True, hash_block_size=block_size
    )
    manager = get_sliding_window_manager(sliding_window_spec, block_pool)

    def run_one_case(block_is_cached, expect_length):
        block_hash_list = [
            BlockHash(str(i).encode()) for i in range(len(block_is_cached))
        ]

        block_pool.cached_block_hash_to_block._cache.clear()

        # Mock the block pool with the cached blocks
        for i, (block_hash, is_cached) in enumerate(
            zip(block_hash_list, block_is_cached)
        ):
            if is_cached:
                block_pool.cached_block_hash_to_block.insert(
                    make_block_hash_with_group_id(block_hash, 0),
                    block_pool.blocks[i + 10],
                )

        computed_blocks = manager.find_longest_cache_hit(
            block_hashes=block_hash_list,
            max_length=len(block_hash_list) * block_size,
            kv_cache_group_ids=[0],
            block_pool=block_pool,
            block_size=sliding_window_spec.spec.block_size,
            manager_config=sliding_window_spec.manager_config,
            alignment_tokens=block_size,
        )[0][0]
        assert len(computed_blocks) == expect_length

        assert all(
            block == block_pool.null_block
            for block in computed_blocks[: expect_length - 2]
        )
        for i in range(2):
            if i < expect_length:
                block_index = expect_length - i - 1
                assert computed_blocks[block_index].block_id == block_index + 10

    run_one_case([False] * 10, 0)
    run_one_case([True], 1)
    run_one_case([True, False], 1)
    run_one_case([True, True], 2)
    run_one_case([True, True, False], 2)
    run_one_case([True, True, True], 3)
    run_one_case([True, True, True, False], 3)
    run_one_case(
        [True, True, False, True, False, False, True, True, False, True, True, True], 12
    )
    run_one_case(
        [True, True, False, True, False, False, True, True, False, False, False], 8
    )
    run_one_case(
        [True, True, False, True, False, False, True, True, False, False, False, True],
        8,
    )


def test_sliding_window_cache_hit_with_finer_hash_alignment():
    """Sliding-window lookup uses full blocks with finer hybrid-cache hashes."""
    hash_block_size = 2
    block_size = 4
    sliding_window_spec = SlidingWindowManager.layer_config(
        AttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
        ),
        sliding_window=8,
    )
    block_pool = BlockPool(
        num_gpu_blocks=100,
        enable_caching=True,
        hash_block_size=hash_block_size,
    )
    manager = get_sliding_window_manager(sliding_window_spec, block_pool)
    block_hashes = [BlockHash(str(i).encode()) for i in range(4)]

    # Each physical block uses the last chained hash in its block-size view.
    for block_hash, block in zip(
        (block_hashes[1], block_hashes[3]), block_pool.blocks[10:12]
    ):
        block_pool.cached_block_hash_to_block.insert(
            make_block_hash_with_group_id(block_hash, 0), block
        )

    computed_blocks, hit_length = manager.find_longest_cache_hit(
        block_hashes=block_hashes,
        max_length=8,
        kv_cache_group_ids=[0],
        block_pool=block_pool,
        block_size=sliding_window_spec.spec.block_size,
        manager_config=sliding_window_spec.manager_config,
        alignment_tokens=hash_block_size,
    )

    assert hit_length == 8
    assert computed_blocks[0] == block_pool.blocks[10:12]


def test_chunked_local_attention_remove_skipped_blocks():
    attention_spec = ChunkedLocalAttentionManager.layer_config(
        AttentionSpec(block_size=2, num_kv_heads=1, head_size=1, dtype=torch.float32),
        attention_chunk_size=4,
    )

    block_pool = BlockPool(num_gpu_blocks=2000, enable_caching=True, hash_block_size=2)

    manager = get_chunked_local_attention_manager(attention_spec, block_pool)

    null_block_id = block_pool.null_block.block_id

    def id_to_block_table(ids) -> list[KVCacheBlock]:
        return [
            KVCacheBlock(id_) if id_ != null_block_id else block_pool.null_block
            for id_ in ids
        ]

    def assert_block_id(block_table: list[KVCacheBlock], ids: list[int]):
        for block, id_ in zip(block_table, ids):
            if id_ == null_block_id:
                assert block == block_pool.null_block
            else:
                assert block.block_id == id_

    original_block_ids = [
        1000,
        1001,
        1002,
        1003,
        1004,
        1005,
        1006,
        1007,
        1008,
        1009,
        1010,
    ]
    block_table = id_to_block_table(original_block_ids)
    manager.req_to_blocks["test"] = block_table

    manager.remove_skipped_blocks("test", 0)
    assert_block_id(block_table, original_block_ids)

    # For 4th token (0-indexed), token 0-3 is out of the local attention window.
    manager.remove_skipped_blocks("test", 4)
    assert_block_id(block_table, [null_block_id] * 2)

    # For 6th token (0-indexed), token 4 - 6 are in local attention window,
    # token 0 - 3 are out, 2 blocks can be removed.
    manager.remove_skipped_blocks("test", 6)
    assert_block_id(block_table, [null_block_id] * 2 + original_block_ids[2:])
    # For 12th token (0-indexed),
    # token 0-11 are out, 6 block can be removed.
    manager.remove_skipped_blocks("test", 12)
    assert_block_id(block_table, [null_block_id] * 6)


def test_sliding_window_remove_skipped_blocks():
    sliding_window_spec = SlidingWindowManager.layer_config(
        AttentionSpec(block_size=2, num_kv_heads=1, head_size=1, dtype=torch.float32),
        sliding_window=4,
    )

    block_pool = BlockPool(num_gpu_blocks=2000, enable_caching=True, hash_block_size=2)

    manager = get_sliding_window_manager(sliding_window_spec, block_pool)

    null_block_id = block_pool.null_block.block_id

    def id_to_block_table(ids) -> list[KVCacheBlock]:
        return [
            KVCacheBlock(id_) if id_ != null_block_id else block_pool.null_block
            for id_ in ids
        ]

    def assert_block_id(block_table: list[KVCacheBlock], ids: list[int]):
        for block, id_ in zip(block_table, ids):
            if id_ == null_block_id:
                assert block == block_pool.null_block
            else:
                assert block.block_id == id_

    original_block_ids = [
        1000,
        1001,
        1002,
        1003,
        1004,
        1005,
        1006,
        1007,
        1008,
        1009,
        1010,
    ]
    block_table = id_to_block_table(original_block_ids)
    manager.req_to_blocks["test"] = block_table

    manager.remove_skipped_blocks("test", 0)
    assert_block_id(block_table, original_block_ids)

    # 4 tokens are computed. Only token 0 is out of the sliding window. As
    # block 1000 also contains token 1 that is in the sliding window, block 1000
    # cannot be removed.
    manager.remove_skipped_blocks("test", 4)
    assert_block_id(block_table, original_block_ids)

    # 5 tokens are computed. Token 0 & 1 are out of the sliding window.
    # Block 1000 can be removed.
    manager.remove_skipped_blocks("test", 5)
    assert_block_id(block_table, [null_block_id] + original_block_ids[1:])

    # 6 tokens are computed. Token 0-2 are out of the sliding window.
    # Cannot remove new block as the block 1001 is still used by token 3.
    manager.remove_skipped_blocks("test", 6)
    assert_block_id(block_table, [null_block_id] + original_block_ids[1:])

    # 7 tokens are computed. Token 0-3 are out of the sliding window.
    # Block 1001 can be removed and block 1000 is already removed.
    manager.remove_skipped_blocks("test", 7)
    assert_block_id(block_table, [null_block_id] * 2 + original_block_ids[2:])

    # 11 tokens are computed. Token 0-7 are out of the sliding window.
    # Block 1002 & 1003 can be removed now. Block 1003 represents a longer
    # sequence, and is expected to be evicted earlier than 1002, so the order
    # of removed blocks should be [1003, 1002].
    manager.remove_skipped_blocks("test", 11)
    assert_block_id(block_table, [null_block_id] * 4 + original_block_ids[4:])


def test_rswa_remove_skipped_blocks_gap_range():
    block_size = 4
    rswa_spec = RSWAManager.layer_config(
        AttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
        ),
        rswa_window=8,
    )
    block_pool = BlockPool(num_gpu_blocks=2000, enable_caching=True, hash_block_size=4)
    manager = RSWAManager(
        new_kv_cache_group(["layer"], rswa_spec),
        block_pool=block_pool,
        enable_caching=True,
        kv_cache_group_id=0,
        scheduler_block_size=block_size,
    )

    null_block_id = block_pool.null_block.block_id
    original_block_ids = list(range(1000, 1010))
    block_table = [
        KVCacheBlock(id_) if id_ != null_block_id else block_pool.null_block
        for id_ in original_block_ids
    ]
    manager.req_to_blocks["test"] = block_table

    prefix_len = 16

    # Without num_prompt_tokens, R-SWA does not evict gap blocks.
    manager.remove_skipped_blocks("test", 28)
    assert [b.block_id for b in block_table] == original_block_ids

    # Gap = block 4 only (tokens [16, 20) fall in the gap).
    manager.remove_skipped_blocks("test", 28, num_prompt_tokens=prefix_len)
    expected = original_block_ids.copy()
    expected[4] = null_block_id
    assert [b.block_id for b in block_table] == expected

    # Window moves: blocks 5 and 6 also enter the gap; block 4 is already null.
    manager.remove_skipped_blocks("test", 36, num_prompt_tokens=prefix_len)
    expected[5] = null_block_id
    expected[6] = null_block_id
    assert [b.block_id for b in block_table] == expected


def test_get_num_blocks_to_allocate():
    block_size = 2
    sliding_window_spec = SlidingWindowManager.layer_config(
        AttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
        ),
        sliding_window=4,  # Placeholder value, not related to test result
    )

    block_pool = BlockPool(
        num_gpu_blocks=100, enable_caching=True, hash_block_size=block_size
    )
    manager = get_sliding_window_manager(sliding_window_spec, block_pool)
    cached_blocks_1 = block_pool.get_new_blocks(10)
    block_pool.free_blocks(cached_blocks_1)
    cached_blocks_2 = [block_pool.null_block] * 5 + cached_blocks_1[:5]

    # New blocks, then the free slabs the hits take too.
    num_new_blocks = manager.get_num_blocks_to_allocate(
        "1", 20 * block_size, cached_blocks_1, 0, 0, 20 * block_size
    )
    assert num_new_blocks == 10
    assert block_pool.get_num_slabs_to_allocate(10, cached_blocks_1) == 20
    num_new_blocks = manager.get_num_blocks_to_allocate(
        "2", 20 * block_size, cached_blocks_2, 0, 0, 20 * block_size
    )
    assert num_new_blocks == 10
    assert block_pool.get_num_slabs_to_allocate(10, cached_blocks_2) == 15


def test_evictable_cached_blocks_not_double_allocated():
    block_size = 2
    sliding_window_length = 2 * block_size
    sliding_window_spec = SlidingWindowManager.layer_config(
        AttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
        ),
        sliding_window=sliding_window_length,
    )

    block_pool = BlockPool(
        num_gpu_blocks=100, enable_caching=True, hash_block_size=block_size
    )
    manager = get_sliding_window_manager(sliding_window_spec, block_pool)

    request_id = "req"
    (evictable_block,) = block_pool.get_new_blocks(1)
    block_pool.free_blocks([evictable_block])

    num_blocks_to_allocate = manager.get_num_blocks_to_allocate(
        request_id=request_id,
        num_tokens=2 * block_size,
        new_computed_blocks=[evictable_block],
        total_computed_tokens=block_size,
        num_local_computed_tokens=block_size,
        num_tokens_main_model=2 * block_size,
    )
    # Free capacity check should count evictable cached blocks, but allocation
    # should only allocate the truly new block.
    assert num_blocks_to_allocate == 1
    num_slabs = block_pool.get_num_slabs_to_allocate(
        num_blocks_to_allocate, [evictable_block]
    )
    assert num_slabs == 2

    manager.add_local_computed_blocks(
        request_id,
        [evictable_block],
        num_local_computed_tokens=block_size,
        num_external_computed_tokens=0,
    )
    new_blocks = manager.allocate_new_blocks(
        request_id, num_tokens=4, num_tokens_main_model=4
    )
    assert len(new_blocks) == 1
    assert len(manager.req_to_blocks[request_id]) == 2


def test_chunked_local_attention_get_num_blocks_to_allocate():
    block_size = 2
    attention_spec = ChunkedLocalAttentionManager.layer_config(
        AttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
        ),
        attention_chunk_size=4,  # Placeholder value, not related to test result
    )

    block_pool = BlockPool(
        num_gpu_blocks=100, enable_caching=True, hash_block_size=block_size
    )
    manager = get_chunked_local_attention_manager(attention_spec, block_pool)
    cached_blocks_1 = block_pool.get_new_blocks(10)
    block_pool.free_blocks(cached_blocks_1)
    cached_blocks_2 = [block_pool.null_block] * 5 + cached_blocks_1[:5]

    # New blocks, then the free slabs the hits take too.
    num_new_blocks = manager.get_num_blocks_to_allocate(
        "1", 20 * block_size, cached_blocks_1, 0, 0, 20 * block_size
    )
    assert num_new_blocks == 10
    assert block_pool.get_num_slabs_to_allocate(10, cached_blocks_1) == 20
    num_new_blocks = manager.get_num_blocks_to_allocate(
        "2", 20 * block_size, cached_blocks_2, 0, 0, 20 * block_size
    )
    assert num_new_blocks == 10
    assert block_pool.get_num_slabs_to_allocate(10, cached_blocks_2) == 15


def test_predictor_matches_allocator_blocks_calculation_with_admission_cap():
    """In forward steps, `get_num_blocks_to_allocate` must return exactly what
    `allocate_new_blocks` will pull; otherwise `block_pool.get_new_blocks`
    raises `ValueError: Cannot get N free blocks from the pool`.
    """
    block_size = 2
    sliding_window = 8  # 4-block live window
    cap = sliding_window // block_size

    spec = SlidingWindowManager.layer_config(
        AttentionSpec(
            block_size=block_size, num_kv_heads=1, head_size=1, dtype=torch.float32
        ),
        sliding_window=sliding_window,
    )
    block_pool = BlockPool(
        num_gpu_blocks=100, enable_caching=True, hash_block_size=block_size
    )
    manager = SlidingWindowManager(
        new_kv_cache_group(["layer"], spec),
        block_pool=block_pool,
        enable_caching=False,
        kv_cache_group_id=0,
        scheduler_block_size=spec.spec.block_size,
        max_admission_blocks_per_request=cap,
    )

    request_id = "req"
    total_computed = 0
    # Walk through request forward steps. Check num_blocks returned by
    # `get_num_blocks_to_allocate` matches what `allocate_new_blocks` pulls
    for num_tokens in (4, 8, 12, 16):
        predicted = manager.get_num_blocks_to_allocate(
            request_id=request_id,
            num_tokens=num_tokens,
            new_computed_blocks=[],
            total_computed_tokens=total_computed,
            num_local_computed_tokens=0,
            num_tokens_main_model=num_tokens,
        )
        new_blocks = manager.allocate_new_blocks(
            request_id, num_tokens=num_tokens, num_tokens_main_model=num_tokens
        )
        assert predicted == len(new_blocks), (
            f"num_tokens={num_tokens}: predictor returned {predicted} "
            f"but allocator pulled {len(new_blocks)}"
        )
        total_computed = num_tokens


def test_pop_blocks_for_free_trims_null_head():
    block_size = 2
    spec = AttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
    )
    block_pool = BlockPool(
        num_gpu_blocks=10, enable_caching=True, hash_block_size=block_size
    )
    manager = get_sliding_window_manager(
        SlidingWindowManager.layer_config(spec, sliding_window=4), block_pool
    )
    null = block_pool.null_block
    real = block_pool.get_new_blocks(2)
    manager.req_to_blocks["swa"] = [null] * 3 + real
    manager.req_to_blocks["dense"] = dense = block_pool.get_new_blocks(2)

    assert manager.pop_blocks_for_free("swa") == real
    assert manager.pop_blocks_for_free("dense") is dense  # no null head, no copy
    assert "swa" not in manager.req_to_blocks
    assert all(b.ref_cnt == 1 for b in real + dense)

    # The null block is never pooled, so touch / free_blocks leave it alone.
    null_ref_cnt = null.ref_cnt
    num_free_blocks = block_pool.get_num_free_blocks()
    block_pool.touch([null])
    block_pool.free_blocks([null])
    assert null.ref_cnt == null_ref_cnt
    assert block_pool.get_num_free_blocks() == num_free_blocks


def new_slab_group(layer=None, blocks_per_slab=1):
    layer = layer or AttentionSpec(
        block_size=2, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    return new_kv_cache_group(["layer"], layer, blocks_per_slab=blocks_per_slab)


def new_slab_managers(*groups, num_slabs=8, slab_sharing_preference="exclusive"):
    pool = BlockPool(
        num_slabs,
        enable_caching=True,
        hash_block_size=2,
        slab_sharing_preference=slab_sharing_preference,
        blocks_per_slab=groups[0].blocks_per_slab,
    )
    return [
        group.manager_cls(
            group,
            block_pool=pool if i == 0 else pool.new_group_pool(group.blocks_per_slab),
            enable_caching=True,
            kv_cache_group_id=i,
            scheduler_block_size=2,
        )
        for i, group in enumerate(groups)
    ]


def block_ids(blocks):
    return [block.block_id for block in blocks]


def test_slab_request_takes_the_blocks_it_needs_of_whole_slabs():
    (manager,) = new_slab_managers(new_slab_group(blocks_per_slab=4))
    pool = manager.block_pool
    num_free_slabs = pool.get_num_free_blocks()

    blocks = manager.allocate_new_blocks("a", num_tokens=10, num_tokens_main_model=10)

    # Five blocks of two slabs; the other three stay free in the second.
    assert block_ids(blocks) == [4, 5, 6, 7, 8]
    assert manager.req_to_blocks["a"] == blocks
    assert pool.get_num_free_blocks() == num_free_slabs - 2
    assert pool.get_new_blocks(3, blocks[-1]) == pool.blocks[9:12]


def test_slab_request_uses_the_blocks_it_holds_before_a_new_slab():
    (manager,) = new_slab_managers(new_slab_group(blocks_per_slab=4))
    manager.allocate_new_blocks("a", num_tokens=10, num_tokens_main_model=10)
    num_free_slabs = manager.block_pool.get_num_free_blocks()

    blocks = manager.allocate_new_blocks("a", num_tokens=16, num_tokens_main_model=16)

    assert block_ids(blocks) == [9, 10, 11]
    assert manager.block_pool.get_num_free_blocks() == num_free_slabs


def test_slab_request_fits_its_block_table_row_after_a_prefix_hit():
    group = new_slab_group(blocks_per_slab=4)
    (manager,) = new_slab_managers(group)
    cached = manager.allocate_new_blocks("a", num_tokens=10, num_tokens_main_model=10)

    # Five hit blocks end mid-slab; the three more it needs are its free blocks.
    manager.add_local_computed_blocks("b", cached[:5], 10, 0)
    manager.allocate_new_blocks("b", num_tokens=16, num_tokens_main_model=16)

    blocks = manager.req_to_blocks["b"]
    assert block_ids(blocks) == [4, 5, 6, 7, 8, 9, 10, 11]
    assert len(blocks) <= group.max_num_blocks_per_req(VllmConfig(), max_len=16)


def test_slab_partial_hit_copy_comes_with_the_new_blocks():
    """A hit ending inside a block of a slab group copies it on write into a
    new slab when the next block ID is occupied, and frees every slab after."""
    layer = AttentionSpec(
        block_size=4, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    (manager,) = new_slab_managers(new_slab_group(layer, blocks_per_slab=4))
    pool = manager.block_pool
    cached = manager.allocate_new_blocks("a", num_tokens=10, num_tokens_main_model=10)
    num_free_slabs = pool.get_num_free_blocks()

    # Six hit tokens end inside the second block, which needs one new block.
    assert manager.get_num_blocks_to_allocate("b", 8, cached[:2], 6, 6, 8) == 1
    manager.add_local_computed_blocks("b", cached[:2], 6, 0)
    manager.allocate_new_blocks("b", num_tokens=8, num_tokens_main_model=8)

    assert block_ids(manager.req_to_blocks["b"]) == [4, 8]
    assert pool.get_num_free_blocks() == num_free_slabs - 1
    ((source, copy),) = manager.take_pending_cow_copies()
    assert (source, copy) == (cached[1], manager.req_to_blocks["b"][1])
    manager.free("b")
    pool.free_blocks([source, copy])
    manager.free("a")
    assert pool.get_num_free_blocks() == num_free_slabs + 1


def test_slab_blocks_stay_with_their_request():
    (manager,) = new_slab_managers(new_slab_group(blocks_per_slab=4))
    manager.allocate_new_blocks("a", num_tokens=10, num_tokens_main_model=10)

    blocks = manager.allocate_new_blocks("b", num_tokens=2, num_tokens_main_model=2)

    # The free blocks of "a"'s last slab are not "b"'s to take.
    assert block_ids(blocks) == [12]
    assert block_ids(manager.req_to_blocks["a"]) == [4, 5, 6, 7, 8]


def test_slab_freeing_a_request_returns_its_slabs():
    (manager,) = new_slab_managers(new_slab_group(blocks_per_slab=4))
    num_free_slabs = manager.block_pool.get_num_free_blocks()
    blocks = manager.allocate_new_blocks("a", num_tokens=10, num_tokens_main_model=10)

    manager.free("a")

    assert manager.block_pool.get_num_free_blocks() == num_free_slabs
    assert not any(block.ref_cnt for block in blocks)


def test_slab_groups_with_different_blocks_per_slab_share_slabs():
    by_4, by_2 = new_slab_managers(
        new_slab_group(blocks_per_slab=4),
        new_slab_group(blocks_per_slab=2),
        num_slabs=3,
    )
    pool = by_4.block_pool

    # Slab 1 goes to the first group, so the second one gets slab 2.
    assert block_ids(by_4.allocate_new_blocks("a", 2, 2)) == [4]
    assert block_ids(by_2.allocate_new_blocks("b", 2, 2)) == [4]
    assert pool.get_num_free_blocks() == 0

    by_4.free("a")

    assert block_ids(by_2.allocate_new_blocks("c", 2, 2)) == [2]
    assert pool.get_num_free_blocks() == 0


def test_slab_sliding_window_returns_slab_with_its_last_block():
    layer = SlidingWindowManager.layer_config(
        AttentionSpec(block_size=2, num_kv_heads=1, head_size=1, dtype=torch.float32),
        sliding_window=4,
    )
    (manager,) = new_slab_managers(
        new_slab_group(layer, blocks_per_slab=2), num_slabs=4
    )
    pool = manager.block_pool
    blocks = manager.allocate_new_blocks("a", num_tokens=8, num_tokens_main_model=8)
    assert block_ids(blocks) == [2, 3, 4, 5]
    num_free_slabs = pool.get_num_free_blocks()

    # Tokens 0-1 leave the window: block 2 is freed, its slab is still held.
    manager.remove_skipped_blocks("a", 5)
    assert (blocks[0].ref_cnt, blocks[1].ref_cnt) == (0, 1)
    assert pool.get_num_free_blocks() == num_free_slabs

    # Tokens 2-3 leave too: block 3 was the slab's last referenced block.
    manager.remove_skipped_blocks("a", 7)
    assert pool.get_num_free_blocks() == num_free_slabs + 1


def test_exclusive_admission_budgets_whole_slabs():
    (manager,) = new_slab_managers(new_slab_group(blocks_per_slab=4))
    pool = manager.block_pool

    def num_slabs(num_tokens, num_computed_tokens):
        num_blocks = manager.get_num_blocks_to_allocate(
            "a", num_tokens, [], num_computed_tokens, 0, num_tokens
        )
        return pool.get_num_slabs_to_allocate(num_blocks, [])

    assert num_slabs(10, 0) == 2
    manager.allocate_new_blocks("a", num_tokens=10, num_tokens_main_model=10)

    assert num_slabs(16, 10) == 1
    assert num_slabs(18, 10) == 1


@pytest.mark.parametrize(("sharing", "expected"), [("exclusive", 2), ("shared", 1)])
def test_slab_admission_counts_hit_blocks_of_a_free_slab_once(sharing, expected):
    (manager,) = new_slab_managers(
        new_slab_group(blocks_per_slab=4), slab_sharing_preference=sharing
    )
    pool = manager.block_pool
    slab_blocks = pool.get_new_blocks(4)
    pool.free_blocks(slab_blocks)

    num_blocks = manager.get_num_blocks_to_allocate(
        "b",
        num_tokens=8,
        new_computed_blocks=slab_blocks[:2],
        total_computed_tokens=4,
        num_local_computed_tokens=4,
        num_tokens_main_model=8,
    )

    assert num_blocks == 2
    assert pool.get_num_slabs_to_allocate(num_blocks, slab_blocks[:2]) == expected


@pytest.mark.parametrize(
    ("slab_sharing_preference", "expected"),
    [
        ("exclusive", [[4], [8, 9], [12, 13], None]),
        ("shared", [[4], [5, 6], [7, 8], [9, 10, 11]]),
    ],
)
def test_slab_sharing_preference_picks_free_blocks_by_mode(
    slab_sharing_preference, expected
):
    """Admission accounts for which open slabs the sharing mode can use."""
    (manager,) = new_slab_managers(
        new_slab_group(blocks_per_slab=4),
        num_slabs=4,
        slab_sharing_preference=slab_sharing_preference,
    )
    pool = manager.block_pool
    for num_blocks, ids in zip((1, 2, 2, 3), expected):
        num_free_slabs = pool.get_num_free_blocks()
        num_slabs = pool.get_num_slabs_to_allocate(num_blocks, [])
        if ids is None:
            assert num_slabs == num_free_slabs == 0
            assert len(pool.get_new_blocks(num_blocks)) == num_blocks
            continue
        assert num_slabs <= num_free_slabs
        assert block_ids(pool.get_new_blocks(num_blocks)) == ids


def cache_slab(pool, group_id, blocks=None):
    k = pool.blocks_per_slab
    init_none_hash(sha256)
    request = Request(
        request_id=str(group_id),
        prompt_token_ids=list(range(2 * k)),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=get_request_block_hasher(2, sha256),
    )
    if blocks is None:
        blocks = pool.get_new_blocks(k)
    pool.cache_full_blocks(request, blocks, 0, k, 2, group_id)
    return blocks


@pytest.mark.parametrize(("preference", "expected"), [("shared", 2), ("exclusive", 4)])
def test_uncached_hole_or_cached_whole_slab_follows_preference(preference, expected):
    a = BlockPool(3, True, 2, blocks_per_slab=2, slab_sharing_preference=preference)
    b = a.new_group_pool(2)
    hole, last = a.get_new_blocks(2)
    cached = cache_slab(b, 1)
    a.free_blocks([hole])
    b.free_blocks(cached)

    assert block_ids(a.get_new_blocks(1, last)) == [expected]
    assert all(
        (block.block_hash is not None) == (preference == "shared") for block in cached
    )


@pytest.mark.parametrize("preference", ["exclusive", "shared"])
def test_cached_successor_preserved_while_another_group_needs_clean_slab(preference):
    a = BlockPool(4, True, 2, blocks_per_slab=2, slab_sharing_preference=preference)
    b = a.new_group_pool(2)
    last, successor = cache_slab(a, 0)
    b.get_new_blocks(2)
    a.free_blocks([successor])

    # Both groups need the one remaining clean slab. Admitting both is unsafe.
    assert a.get_num_slabs_to_allocate(1, []) + b.get_num_slabs_to_allocate(1, []) == 2
    assert a.get_num_free_blocks() == 1
    assert block_ids(a.get_new_blocks(2, last)) == [6, 7]
    assert successor.block_hash is not None
    # Once no idle slab remains, the cached hole is the only option.
    assert a.get_num_slabs_to_allocate(1, []) == 0
    assert a.get_new_blocks(1, last) == [successor]
    assert successor.block_hash is None


@pytest.mark.parametrize("preference", ["exclusive", "shared"])
@pytest.mark.parametrize("local_older", [True, False])
def test_cached_slab_or_held_hole_chosen_by_final_release(preference, local_older):
    a = BlockPool(3, True, 2, blocks_per_slab=2, slab_sharing_preference=preference)
    b = a.new_group_pool(2)
    last, hole = cache_slab(a, 0)
    other = cache_slab(b, 1)
    a.touch([hole])
    a.free_blocks([hole])  # Still held by its second reference.
    if local_older:
        b.free_blocks(other[:1])
        a.free_blocks([hole])
        b.free_blocks(other[1:])
    else:
        b.free_blocks(other)
        a.free_blocks([hole])

    before = a.get_num_free_blocks()
    budget = a.get_num_slabs_to_allocate(1, [])
    assert block_ids(a.get_new_blocks(1, last)) == [3 if local_older else 4]
    assert before - a.get_num_free_blocks() <= budget
    assert (hole.block_hash is None) == local_older
    assert all((block.block_hash is not None) == local_older for block in other)


@pytest.mark.parametrize("preference", ["exclusive", "shared"])
def test_caching_a_released_block_preserves_its_eviction_order(preference):
    a = BlockPool(3, True, 2, blocks_per_slab=2, slab_sharing_preference=preference)
    b = a.new_group_pool(2)
    local = a.get_new_blocks(2)
    other = cache_slab(b, 1)
    a.free_blocks(local[1:])
    b.free_blocks(other)
    cache_slab(a, 0, local)

    assert a.get_new_blocks(1) == local[1:]
    assert all(block.block_hash is not None for block in other)


@pytest.mark.parametrize("preference", ["exclusive", "shared"])
def test_batch_rechecks_cached_hole_after_taking_clean_slab(preference):
    a = BlockPool(4, True, 2, blocks_per_slab=2, slab_sharing_preference=preference)
    b = a.new_group_pool(2)
    last, hole = cache_slab(a, 0)
    other = cache_slab(b, 1)
    a.free_blocks([hole])
    b.free_blocks(other)

    assert block_ids(a.get_new_blocks(3, last)) == [6, 7, 3]
    assert hole.block_hash is None
    assert all(block.block_hash is not None for block in other)


def test_shared_out_of_space_keeps_every_free_block_in_held_slabs():
    (manager,) = new_slab_managers(
        new_slab_group(blocks_per_slab=4), num_slabs=3, slab_sharing_preference="shared"
    )
    pool = manager.block_pool
    blocks = pool.get_new_blocks(8)
    released = [blocks[4], blocks[0], blocks[6], blocks[5]]
    pool.free_blocks(released)

    with pytest.raises(ValueError):
        pool.get_new_blocks(5)
    assert sorted(block_ids(pool.get_new_blocks(4))) == sorted(block_ids(released))


@pytest.mark.parametrize("sharing", ["exclusive", "shared"])
def test_successor_cannot_borrow_a_block_from_another_group(sharing):
    first, second = new_slab_managers(
        new_slab_group(blocks_per_slab=2),
        new_slab_group(blocks_per_slab=2),
        num_slabs=4,
        slab_sharing_preference=sharing,
    )
    a, b = first.block_pool, second.block_pool
    _, last = a.get_new_blocks(2)
    adjacent, _ = b.get_new_blocks(2)
    assert adjacent.block_id == last.block_id + 1
    b.free_blocks([adjacent])

    assert block_ids(a.get_new_blocks(1, last)) == [6]
    assert b.get_new_blocks(1) == [adjacent]


def test_slab_shared_reuses_a_block_that_left_the_sliding_window():
    layer = SlidingWindowManager.layer_config(
        AttentionSpec(block_size=2, num_kv_heads=1, head_size=1, dtype=torch.float32),
        sliding_window=4,
    )
    (manager,) = new_slab_managers(
        new_slab_group(layer, blocks_per_slab=2),
        num_slabs=3,
        slab_sharing_preference="shared",
    )
    pool = manager.block_pool
    assert block_ids(manager.allocate_new_blocks("a", 8, 8)) == [2, 3, 4, 5]

    # Tokens 0-1 leave the window: block 2 is free, though no slab is.
    manager.remove_skipped_blocks("a", 5)
    assert pool.get_num_free_blocks() == 0

    assert pool.get_num_slabs_to_allocate(1, []) == 0
    assert block_ids(manager.allocate_new_blocks("b", 2, 2)) == [2]


def test_slab_rejects_last_block_from_another_pool():
    a, b = new_slab_managers(
        new_slab_group(blocks_per_slab=4), new_slab_group(blocks_per_slab=2)
    )
    (foreign,) = a.block_pool.get_new_blocks(1)
    with pytest.raises(AssertionError):
        b.block_pool.get_new_blocks(1, foreign)


@pytest.mark.parametrize("sharing", ["exclusive", "shared"])
def test_slab_next_free_id_across_slab_boundary(sharing):
    (manager,) = new_slab_managers(
        new_slab_group(blocks_per_slab=2), slab_sharing_preference=sharing
    )
    pool = manager.block_pool
    first, last, adjacent, _ = pool.get_new_blocks(4)
    pool.free_blocks([first, adjacent])
    assert pool.get_new_blocks(1, last) == [adjacent]


@pytest.mark.parametrize("sharing", ["exclusive", "shared"])
def test_successor_reactivates_its_idle_slab_before_another_free_slab(sharing):
    (manager,) = new_slab_managers(
        new_slab_group(blocks_per_slab=2), num_slabs=4, slab_sharing_preference=sharing
    )
    pool = manager.block_pool
    blocks = pool.get_new_blocks(6)
    pool.free_blocks(blocks[2:4])
    pool.free_blocks(blocks[4:6])

    assert pool.get_new_blocks(1, blocks[1]) == [blocks[2]]
    assert pool.get_num_free_blocks() == 1


@pytest.mark.parametrize(("sharing", "expected"), [("exclusive", 6), ("shared", 2)])
def test_slab_allocation_with_a_full_last_slab(sharing, expected):
    (manager,) = new_slab_managers(
        new_slab_group(blocks_per_slab=2), num_slabs=4, slab_sharing_preference=sharing
    )
    pool = manager.block_pool
    first, _, _, last = pool.get_new_blocks(4)
    pool.free_blocks([first])

    # The last slab is full. Only shared can use the hole in the first slab.
    assert pool.get_num_slabs_to_allocate(1, []) == int(sharing == "exclusive")
    assert block_ids(pool.get_new_blocks(1, req_last_block=last)) == [expected]


@pytest.mark.parametrize("slab_sharing_preference", ["exclusive", "shared"])
def test_equal_width_groups_continue_in_their_own_slabs(slab_sharing_preference):
    spec = AttentionSpec(block_size=2, num_kv_heads=1, head_size=1, dtype=torch.float32)
    config = KVCacheConfig(
        num_blocks=5,
        kv_cache_tensors=[],
        kv_cache_groups=[
            new_kv_cache_group([name], spec, blocks_per_slab=4) for name in "xy"
        ],
        slab_sharing_preference=slab_sharing_preference,
    )
    coordinator = get_kv_cache_coordinator(
        config,
        max_model_len=64,
        max_in_flight_tokens=64,
        enable_caching=False,
        enable_kv_cache_events=False,
        dcp_world_size=1,
        scheduler_block_size=2,
        hash_block_size=2,
    )
    pool, other = (manager.block_pool for manager in coordinator.single_type_managers)
    assert pool is not other
    assert pool.slab_pool is other.slab_pool
    for num_tokens, expected_num_slabs in zip(range(2, 12, 2), (2, 0, 0, 0, 2)):
        num_free_slabs = pool.get_num_free_blocks()
        num_slabs = coordinator.get_num_slabs_to_allocate(
            "a", num_tokens, ([], []), 0, num_tokens - 2, num_tokens - 2, num_tokens
        )
        coordinator.allocate_new_blocks("a", num_tokens, num_tokens)
        assert num_slabs == (
            2 if slab_sharing_preference == "exclusive" else expected_num_slabs
        )
        assert num_free_slabs - pool.get_num_free_blocks() == expected_num_slabs


def test_interleaved_group_release_preserves_reuse_order():
    first, second = new_slab_managers(new_slab_group(), new_slab_group(), num_slabs=7)
    a, b = first.block_pool, second.block_pool
    a0, a1 = a.get_new_blocks(2)
    b0, b1 = b.get_new_blocks(2)
    release_order = [b0, a0, b1, a1]
    a.free_blocks(release_order)
    assert [a.get_new_blocks(1)[0].block_id for _ in release_order] == block_ids(
        release_order
    )


def test_slab_unpinned_blocks_are_watched_until_their_slab_is_reused():
    (manager,) = new_slab_managers(new_slab_group(blocks_per_slab=4), num_slabs=2)
    pool = manager.block_pool
    blocks = pool.get_new_blocks(4)
    reused: list[int] = []

    pool.unpin_blocks(blocks, lambda block: reused.append(block.block_id))
    assert pool.get_num_free_blocks() == 1 and not reused

    pool.get_new_blocks(1)
    assert reused == block_ids(blocks)


def test_slab_deprioritized_slab_is_reused_before_other_unpinned_slabs():
    (manager,) = new_slab_managers(new_slab_group(blocks_per_slab=4), num_slabs=4)
    pool = manager.block_pool
    first, second = pool.get_new_blocks(4), pool.get_new_blocks(4)
    pool.unpin_blocks(first, lambda block: None)
    pool.unpin_blocks(second, lambda block: None)

    pool.deprioritize_blocks(second)

    # The never-used slab goes first, then the deprioritized one.
    assert block_ids(pool.get_new_blocks(8)) == [12, 13, 14, 15, *block_ids(second)]


def test_slab_admission_counts_each_free_prefix_block_once():
    (manager,) = new_slab_managers(
        new_slab_group(blocks_per_slab=4), num_slabs=2, slab_sharing_preference="shared"
    )
    pool = manager.block_pool
    (first,) = pool.get_new_blocks(1)
    hit = pool.blocks[first.block_id + 1]
    assert pool.get_num_slabs_to_allocate(2, [hit, hit]) == 0
    pool.touch([hit, hit])
    assert block_ids(pool.get_new_blocks(2)) == [6, 7]


def test_slab_shared_borrows_from_multiple_pools_when_exhausted():
    (first, second) = new_slab_managers(
        new_slab_group(blocks_per_slab=4),
        new_slab_group(blocks_per_slab=2),
        num_slabs=3,
        slab_sharing_preference="shared",
    )
    pools = (first.block_pool, second.block_pool)
    for pool in pools:
        pool.get_new_blocks(1)
    for pool in pools:
        assert pool.get_num_free_blocks() == 0
        assert pool.get_num_slabs_to_allocate(1, ()) == 0
        assert len(pool.get_new_blocks(1)) == 1
