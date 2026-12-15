# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hybrid prefix reuse, state handoff and detached checkpoints."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from tests.v1.core.test_prefix_caching import make_kv_cache_manager, make_request
from tests.v1.core.utils import new_kv_cache_group
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import MambaManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
    get_reusable_prefix_length,
    is_mamba_prefill_checkpoint_valid,
)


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
        num_lookahead_tokens=0,
    )

    result = Scheduler._get_local_prefix_cache_hit(scheduler, MagicMock())

    assert result == (common_blocks, 0, 0, False)
    manager.get_computed_blocks_for_connector.assert_not_called()


def test_capable_connector_uses_divergent_hit_lookup():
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
        num_lookahead_tokens=0,
    )

    result = Scheduler._get_local_prefix_cache_hit(scheduler, MagicMock())

    assert result == (per_group_blocks, 6, 0, True)
    manager.get_computed_blocks.assert_not_called()


def drain_boundary_state_offloads(manager):
    """Drain exact boundary-state block ids offered to a connector."""
    return manager.take_boundary_state_offloads()


def make_full_mamba_manager(
    *,
    block_size: int,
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
            block_size=block_size,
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
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            mamba_group,
        ],
    )
    return make_kv_cache_manager(
        kv_cache_config=kv_cache_config,
        max_model_len=8192,
        enable_caching=True,
        num_hash_lookahead_tokens=num_hash_lookahead_tokens,
    )


def test_boundary_state_offload_dropped_when_request_freed_before_drain():
    """A hand-off recorded in the same scheduling pass as the request's death
    must not be drained: its release hook has already run, so draining would
    leak a pinned block."""
    block_size = 4
    manager = make_full_mamba_manager(block_size=block_size, num_blocks=24)
    req0 = make_request("0", [0, 0, 1, 1, 2, 2], block_size, sha256)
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
    block_size = 4
    manager = make_full_mamba_manager(block_size=block_size, num_blocks=24)
    req0 = make_request("0", [0, 0, 1, 1], block_size, sha256)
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


def _snapshot_offload_kv_cache_config(block_size: int, num_blocks: int = 24):
    return KVCacheConfig(
        num_blocks=num_blocks,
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


def test_retention_snapshots_handed_off_with_exact_block_ids():
    """Under sparse retention (0), only retained mamba boundary state blocks
    are handed to the connector with their exact block id. Connectors must not
    resolve align-mode state blocks positionally because the block table is not
    append-only."""
    block_size = 4
    manager = make_kv_cache_manager(
        kv_cache_config=_snapshot_offload_kv_cache_config(block_size),
        max_model_len=8192,
        enable_caching=True,
        retention_interval=0,
    )

    req0 = make_request("0", [0] * 16, block_size, sha256)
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
    """Dense retention offers every materialized state to the connector."""
    block_size = 4
    manager = make_kv_cache_manager(
        kv_cache_config=_snapshot_offload_kv_cache_config(block_size),
        max_model_len=8192,
        enable_caching=True,
    )
    assert manager.coordinator.retention_interval is None

    req0 = make_request("0", [0] * 16, block_size, sha256)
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
            block_size=block_size, num_blocks=200
        ),
        max_model_len=8192,
        enable_caching=True,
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


def test_prompt_end_checkpoint_survives_sparse_retention():
    """The final chunk only caches full blocks,
    so the managers see `num_tokens < num_prompt_tokens` there too. The
    prompt-end checkpoint must still be published under retention_interval=0,
    otherwise the next request that extends this prompt misses the prefix.
    """
    block_size = 32
    manager = make_full_mamba_manager(
        block_size=block_size,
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


@pytest.mark.parametrize("lookahead", [0, 1, 2])
@pytest.mark.parametrize("retention_interval", [0, None])
@pytest.mark.parametrize(
    "num_prompt_tokens,num_output_tokens",
    [(104, 0), (200, 0), (40, 24), (40, 25), (150, 43)],
)
@pytest.mark.parametrize("chunk_blocks", [2, 100])
def test_scheduler_checkpoint_plan_is_detached_and_valid(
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
    block_size = 32
    manager = make_full_mamba_manager(
        block_size=block_size,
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
        block_size,
        sha256,
        num_hash_lookahead_tokens=lookahead,
    )
    request.append_output_token_ids(list(range(1000, 1000 + num_output_tokens)))
    num_tokens = request.num_tokens
    prompt_checkpoint = get_reusable_prefix_length(
        num_prompt_tokens,
        num_hash_lookahead_tokens=lookahead,
        alignment_tokens=block_size,
    )

    start = 0
    while start < num_tokens:
        end = min(start + chunk_blocks * block_size, num_tokens)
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
                block_size=block_size,
                checkpoint_alignment=16,
            )
            assert block_id not in [
                b.block_id for b in mamba_manager.req_to_blocks[request.request_id]
            ]
            ckpt_hash = request.block_hashes[position // block_size - 1]
            cached = manager.block_pool.get_cached_block(ckpt_hash, [1])
            assert cached is not None and cached[0].block_id == block_id
            assert cached[0].block_hash_num_tokens == position
            if retention_interval == 0:
                assert position == prompt_checkpoint
        manager.block_pool.free_blocks(retained)
        request.num_computed_tokens = end
        manager.new_step_starts()
        start = end


def test_same_step_duplicate_block_does_not_defer_materialized_hit():
    """Caching a duplicate block under the same hash in Step 2 must not mark
    the already-materialized Step 1 block unmaterialized."""
    manager = make_full_mamba_manager(
        block_size=16,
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
    original prompt length (prompt=50, resumed to 95, block_size=16,
    retention_interval=0) must never export a transient checkpoint at 80 or
    publish a skipped state at 64 when freed (even under async scheduling or
    when resuming from a hit at 48). Crossing 128 during
    subsequent decode must still cache state@128 on free.
    """
    block_size = 16
    manager = make_full_mamba_manager(
        block_size=block_size,
        num_blocks=64,
        num_prefill_checkpoint_blocks=1,
    )
    manager.coordinator.retention_interval = 0
    mamba_manager = manager.coordinator.single_type_managers[1]
    mamba_manager.keep_decode_resume_state = True

    tokens = list(range(200))
    if resume_from_hit:
        # Populate prefix cache with state@48 via a prior prompt of length 50.
        seed = make_request("seed", tokens[:50], block_size, sha256)
        assert manager.allocate_slots(seed, 50) is not None
        seed_ckpts, seed_retained = manager.take_mamba_prefill_checkpoints()
        assert seed_ckpts[1][seed.request_id][0] == 48
        manager.block_pool.free_blocks(seed_retained)
        manager.free(seed)
        manager.new_step_starts()

    # Preempted request: 50 prompt tokens + 45 output tokens = 95 tokens total.
    request = make_request("resumed", tokens[:50], block_size, sha256)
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

    # Freeing the request must not publish the skipped state at 64.
    manager.free(request)
    assert manager.block_pool.get_cached_block(request.block_hashes[3], [1]) is None
    manager.new_step_starts()

    # Now verify that decoding past 128 AFTER resumed prefill DOES cache state@128.
    request2 = make_request("resumed_then_decode", tokens[:50], block_size, sha256)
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
    # The boundary at 64 was crossed during prefill -> still NOT cached.
    assert manager.block_pool.get_cached_block(request2.block_hashes[3], [1]) is None
    # The boundary at 128 was crossed during decode -> cached on free!
    hit_128 = manager.block_pool.get_cached_block(request2.block_hashes[7], [1])
    assert hit_128 is not None and hit_128[0].block_hash_num_tokens == 128


def test_two_token_resumed_prefill_crossing_block_boundary_never_caches_skipped_block():
    """A 2-token resumed prefill `[63, 65)` (`prompt=50, num_tokens=65,
    block_size=16`) has `start + 1 == prefill_end` yet runs as prefill and
    skips block 0's end state at 64. Freeing it must not cache block 0 as
    state@64."""
    block_size = 16
    manager = make_full_mamba_manager(
        block_size=block_size,
        num_blocks=32,
        num_prefill_checkpoint_blocks=1,
    )
    manager.coordinator.retention_interval = 0
    mamba_manager = manager.coordinator.single_type_managers[1]
    mamba_manager.keep_decode_resume_state = True

    tokens = list(range(80))
    request = make_request("resumed_2tok", tokens[:50], block_size, sha256)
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
    block_size = 16
    manager = make_full_mamba_manager(
        block_size=block_size,
        num_blocks=64,
        num_prefill_checkpoint_blocks=1,
    )
    manager.coordinator.retention_interval = 0

    free_before = manager.block_pool.get_num_free_blocks()
    tokens = list(range(120))
    request = make_request("victim", tokens[:50], block_size, sha256)
    assert manager.allocate_slots(request, 50) is not None
    assert manager.estimate_cached_tokens(request) == 48
    ckpt_hash = request.block_hashes[48 // block_size - 1]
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
    peer = make_request("peer", tokens, block_size, sha256)
    victim2 = make_request("victim2", tokens, block_size, sha256)
    assert manager.allocate_slots(peer, 64) is not None
    assert manager.allocate_slots(victim2, 64) is not None
    peer.num_computed_tokens = 64
    victim2.num_computed_tokens = 64
    manager.new_step_starts()

    assert manager.allocate_slots(peer, 56) is not None
    assert manager.allocate_slots(victim2, 56) is not None
    manager.free(victim2)

    late = make_request("late", tokens, block_size, sha256)
    computed_blocks, num_hit, _ = manager.get_computed_blocks(late)
    assert num_hit == 112
    # Must still be deferred because `peer`'s checkpoint block hasn't executed.
    assert manager.allocate_slots(late, 8, num_hit, computed_blocks) is None
    ckpts, retained = manager.take_mamba_prefill_checkpoints()
    assert set(ckpts[1]) == {peer.request_id}
    manager.block_pool.free_blocks(retained)
    manager.free(peer)
