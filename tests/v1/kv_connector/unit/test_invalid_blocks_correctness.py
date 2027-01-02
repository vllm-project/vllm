# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Tests for correctness in invalid block handling.

These tests verify correct behavior in three scenarios:
1. Sync recompute case: Invalid/downstream blocks are evicted from the prefix
   cache and affected running requests are preempted to resume and recompute
2. Sync fail case: Invalid blocks must be evicted from cache when request fails
3. Async recompute case: Invalid blocks should not be cached after transfer
"""

from collections.abc import Callable, Container
from unittest.mock import PropertyMock, patch

import pytest
import torch

from vllm.config import VllmConfig
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig
from vllm.v1.request import FinishReason, Request, RequestStatus

from .utils import (
    create_mock_connector,
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
    make_kv_cache_group,
)

pytestmark = pytest.mark.cpu_test


def _make_get_num_new_matched_tokens(
    req_num_new_matched_tokens: dict[str, int],
    async_load: bool,
) -> Callable[[Request, int], tuple[int, bool]]:
    def get_num_new_matched_tokens(request: Request, _: int) -> tuple[int, bool]:
        value = req_num_new_matched_tokens.get(request.request_id, 0)
        return value, async_load

    return get_num_new_matched_tokens


@pytest.fixture
def fail_scheduler():
    """Scheduler with kv_load_failure_policy='fail'."""
    vllm_config = create_vllm_config()
    assert vllm_config.kv_transfer_config is not None
    vllm_config.kv_transfer_config.kv_load_failure_policy = "fail"
    return create_scheduler(vllm_config)


@pytest.fixture
def recompute_scheduler():
    """Scheduler with kv_load_failure_policy='recompute'."""
    vllm_config = create_vllm_config()
    assert vllm_config.kv_transfer_config is not None
    vllm_config.kv_transfer_config.kv_load_failure_policy = "recompute"
    return create_scheduler(vllm_config)


def test_sync_recompute_evicts_and_preempts_running_requests(
    recompute_scheduler: Scheduler,
):
    """Test sync recompute case - invalid blocks are evicted and request preempted.

    When a running request has invalid blocks and retry_policy is 'recompute':
    1. Request should be preempted (status PREEMPTED, moved from running to waiting)
    2. num_computed_tokens should be reset to 0 and request blocks freed
    3. Invalid block and downstream blocks should be evicted from prefix cache
       while valid prefix blocks remain cached
    4. Request should resume via waiting queue and re-hit valid cached prefix
    """
    num_prompt_blocks = 100
    num_external_computed_blocks = 99
    invalid_block_idx = 50

    num_prompt_tokens = num_prompt_blocks * recompute_scheduler.block_size
    num_external_computed_tokens = (
        num_external_computed_blocks * recompute_scheduler.block_size
    )

    request = create_request(num_tokens=num_prompt_tokens)
    recompute_scheduler.add_request(request=request)

    req_num_new_matched_tokens = {
        request.request_id: num_external_computed_tokens,
    }

    # mock connector indicating sync load
    recompute_scheduler.connector = create_mock_connector()
    recompute_scheduler.connector.get_num_new_matched_tokens.side_effect = (
        _make_get_num_new_matched_tokens(req_num_new_matched_tokens, False)
    )
    recompute_scheduler.connector.request_finished.return_value = (False, None)
    recompute_scheduler.connector.take_events.return_value = ()

    scheduler_output = recompute_scheduler.schedule()

    # request should be running with sync KV load
    assert len(recompute_scheduler.running) == 1
    assert len(scheduler_output.scheduled_new_reqs) == 1
    assert request.status == RequestStatus.RUNNING

    # get the allocated block IDs before invalid blocks are reported
    req_block_ids = scheduler_output.scheduled_new_reqs[0].block_ids[0]
    invalid_block_ids = {req_block_ids[invalid_block_idx]}

    outputs = recompute_scheduler.update_from_output(
        scheduler_output,
        create_model_runner_output(
            [request],
            invalid_block_ids=invalid_block_ids,
            use_eos=False,  # not finished - should be preempted to recompute
        ),
    )

    # 1. request should be preempted and moved back to waiting queue
    assert request.status == RequestStatus.PREEMPTED
    assert request.num_computed_tokens == 0
    assert request not in recompute_scheduler.running
    assert request in recompute_scheduler.waiting
    assert request.request_id in recompute_scheduler.requests

    # 2. no output should be generated for the failed step
    assert len(outputs) == 0 or request.request_id not in [
        out.request_id for outs in outputs.values() for out in outs.outputs
    ]

    # 3. request blocks should be freed, invalid/downstream blocks evicted from cache
    block_ids = recompute_scheduler.kv_cache_manager.get_block_ids(request.request_id)
    assert block_ids == ([],)
    manager = recompute_scheduler.kv_cache_manager
    for idx in range(invalid_block_idx):
        assert manager.get_block_hash_info(req_block_ids[idx]).block_hash is not None
    for idx in range(invalid_block_idx, len(req_block_ids)):
        assert manager.get_block_hash_info(req_block_ids[idx]).block_hash is None

    # 4. verify request can be rescheduled on next step and re-hits valid prefix
    req_num_new_matched_tokens.clear()
    scheduler_output_2 = recompute_scheduler.schedule()
    assert len(scheduler_output_2.scheduled_new_reqs) == 1
    resumed = scheduler_output_2.scheduled_new_reqs[0]
    assert resumed.req_id == request.request_id
    assert (
        resumed.num_computed_tokens
        == invalid_block_idx * recompute_scheduler.block_size
    )
    assert request in recompute_scheduler.running


def test_sync_fail_invalid_blocks_evicted(fail_scheduler: Scheduler):
    """Test sync fail case - invalid blocks must be evicted from cache.

    When a request fails with policy='fail' and has invalid blocks from sync loading:
    1. Request should be finished with FINISHED_ERROR
    2. Invalid blocks should be evicted from the KV cache
    3. Valid blocks (if shared) should remain in cache
    4. Future requests should not reuse the invalid blocks

    This test verifies that invalid blocks are properly evicted to prevent
    cache corruption and reuse of invalid data.
    """
    num_prompt_blocks = 100
    num_external_computed_blocks = 99
    invalid_block_idx = 50

    num_prompt_tokens = num_prompt_blocks * fail_scheduler.block_size
    num_external_computed_tokens = (
        num_external_computed_blocks * fail_scheduler.block_size
    )

    request = create_request(num_tokens=num_prompt_tokens)
    fail_scheduler.add_request(request=request)

    req_num_new_matched_tokens = {
        request.request_id: num_external_computed_tokens,
    }

    # mock connector indicating sync load
    fail_scheduler.connector = create_mock_connector()
    fail_scheduler.connector.get_num_new_matched_tokens.side_effect = (
        _make_get_num_new_matched_tokens(req_num_new_matched_tokens, False)
    )
    fail_scheduler.connector.request_finished.return_value = (False, None)
    fail_scheduler.connector.take_events.return_value = ()

    scheduler_output = fail_scheduler.schedule()

    # request should be running with sync KV load
    assert len(fail_scheduler.running) == 1
    assert request.status == RequestStatus.RUNNING

    # get allocated block IDs
    req_block_ids = scheduler_output.scheduled_new_reqs[0].block_ids[0]
    invalid_block_id = req_block_ids[invalid_block_idx]
    invalid_block_ids = {invalid_block_id}

    manager = fail_scheduler.kv_cache_manager
    assert manager.get_block_ref_count(invalid_block_id) > 0

    # report invalid blocks - request should fail
    model_runner_output = create_model_runner_output(
        [request],
        invalid_block_ids=invalid_block_ids,
        use_eos=True,
    )

    outputs = fail_scheduler.update_from_output(scheduler_output, model_runner_output)

    # verify request is finished with error
    assert request.status == RequestStatus.FINISHED_ERROR
    assert request.get_finished_reason() == FinishReason.ERROR

    # verify output is generated
    assert len(outputs) == 1
    engine_outputs = next(iter(outputs.values()))
    assert len(engine_outputs.outputs) == 1
    output = engine_outputs.outputs[0]
    assert output.request_id == request.request_id
    assert output.finish_reason == FinishReason.ERROR

    # verify the request was removed from scheduler
    assert request.request_id not in fail_scheduler.requests
    assert len(fail_scheduler.running) == 0

    # critical: verify invalid block was actually freed from cache
    # this is the key assertion - the invalid block should no longer be
    # tracked by the KV cache manager for this request
    # if it's still there, a future request could reuse the invalid data
    try:
        block_ids = fail_scheduler.kv_cache_manager.get_block_ids(request.request_id)
        # if we get here, check if blocks were actually freed
        if block_ids is not None and len(block_ids[0]) > 0:
            pytest.fail(
                f"Invalid blocks still tracked for finished request! "
                f"Request {request.request_id} should have been freed but "
                f"still has {len(block_ids[0])} blocks allocated."
            )
        # blocks list exists but is empty - this is fine, they were freed
    except KeyError:
        # expected - request completely removed from tracking
        pass

    # critical: verify invalid block was evicted from prefix cache
    # the block should no longer have a hash (hash is reset on eviction)
    block_hash = manager.get_block_hash_info(invalid_block_id).block_hash
    assert block_hash is None, (
        f"Invalid block {invalid_block_id} should have been evicted from cache "
        f"(hash should be None), but hash is still {block_hash}"
    )

    # Verify connector prefix cache stats:
    # - queries = num_prompt_tokens (total tokens not in local cache)
    # - hits = num_external_computed_tokens (tokens loaded externally)
    assert engine_outputs.scheduler_stats is not None
    stats = engine_outputs.scheduler_stats
    assert stats.connector_prefix_cache_stats is not None
    conn_stats = stats.connector_prefix_cache_stats
    assert conn_stats.requests == 1
    assert conn_stats.queries == num_prompt_tokens
    assert conn_stats.hits == num_external_computed_tokens


def test_async_recompute_blocks_not_cached_when_invalid(
    recompute_scheduler: Scheduler,
):
    """Test async recompute case - invalid blocks not cached after transfer.

    When async KV loading has invalid blocks and retry_policy is 'recompute':
    1. Blocks are allocated but not cached yet
    2. When async transfer completes, only valid blocks should be cached
    3. Invalid blocks should never enter the prefix cache

    This test verifies correctness, the failed_recving_kv_req_ids protection
    ensures only valid blocks are cached when the transfer completes, and we
    only evict blocks from cache that are already hashed in the block table.
    """
    from unittest.mock import patch

    num_prompt_blocks = 100
    num_external_computed_blocks = 99
    invalid_block_idx = 50

    num_prompt_tokens = num_prompt_blocks * recompute_scheduler.block_size
    num_external_computed_tokens = (
        num_external_computed_blocks * recompute_scheduler.block_size
    )

    request = create_request(num_tokens=num_prompt_tokens)
    recompute_scheduler.add_request(request=request)

    req_num_new_matched_tokens = {
        request.request_id: num_external_computed_tokens,
    }

    # mock connector indicating async load
    recompute_scheduler.connector = create_mock_connector()
    recompute_scheduler.connector.get_num_new_matched_tokens.side_effect = (
        _make_get_num_new_matched_tokens(req_num_new_matched_tokens, True)
    )
    recompute_scheduler.connector.get_loaded_kv_cache_group_ids.return_value = (0,)
    recompute_scheduler.connector.request_finished.return_value = (False, None)
    recompute_scheduler.connector.take_events.return_value = ()

    scheduler_output = recompute_scheduler.schedule()

    # request should be waiting for remote KVs
    assert len(recompute_scheduler.kv_holding_waiting) == 1
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert request.num_computed_tokens == num_external_computed_tokens

    # get the allocated block IDs
    (req_block_ids,) = recompute_scheduler.kv_cache_manager.get_block_ids(
        request.request_id
    )
    invalid_block_id = req_block_ids[invalid_block_idx]
    invalid_block_ids = {invalid_block_id}

    manager = recompute_scheduler.kv_cache_manager

    # verify block has no hash before invalid blocks are reported
    block_hash = manager.get_block_hash_info(invalid_block_id).block_hash
    assert block_hash is None, "Async loading blocks should not be cached yet (no hash)"

    # report invalid blocks (transfer not finished yet)
    model_runner_output = create_model_runner_output(
        reqs=[],
        finished_recving=None,  # transfer NOT finished
        invalid_block_ids=invalid_block_ids,
        use_eos=False,
    )

    # critical: spy on evict_blocks to verify it's NOT called for async blocks
    original_evict_blocks = recompute_scheduler.kv_cache_manager.evict_blocks
    evict_blocks_calls = []

    def evict_blocks_spy(block_ids):
        evict_blocks_calls.append(set(block_ids))
        return original_evict_blocks(block_ids)

    with patch.object(
        recompute_scheduler.kv_cache_manager, "evict_blocks", evict_blocks_spy
    ):
        outputs = recompute_scheduler.update_from_output(
            scheduler_output, model_runner_output
        )

    # verify evict_blocks was NOT called (async blocks excluded from eviction)
    assert len(evict_blocks_calls) == 0, (
        f"evict_blocks should not be called for async-only invalid blocks, "
        f"but was called {len(evict_blocks_calls)} time(s) with {evict_blocks_calls}"
    )

    # request should still be waiting (not finished with error due to recompute policy)
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert request.request_id in recompute_scheduler.failed_recving_kv_req_ids

    # verify num_computed_tokens was truncated to before invalid block
    expected_valid_tokens = invalid_block_idx * recompute_scheduler.block_size
    assert request.num_computed_tokens == expected_valid_tokens

    # verify invalid block still has no hash (was not evicted)
    block_hash = manager.get_block_hash_info(invalid_block_id).block_hash
    assert block_hash is None, (
        f"Async loading blocks shouldn't be cached or evicted. "
        f"Block {invalid_block_id} hash should be None but is {block_hash}"
    )

    # Verify connector prefix cache stats:
    # - queries = num_prompt_tokens (total tokens not in local cache)
    # - hits = num_external_computed_tokens (tokens loaded externally)
    assert len(outputs) == 1
    engine_outputs = next(iter(outputs.values()))
    assert engine_outputs.scheduler_stats is not None
    stats = engine_outputs.scheduler_stats
    assert stats.connector_prefix_cache_stats is not None
    conn_stats = stats.connector_prefix_cache_stats
    assert conn_stats.requests == 1
    assert conn_stats.queries == num_prompt_tokens
    assert conn_stats.hits == num_external_computed_tokens

    # now simulate async transfer completing
    model_runner_output_2 = create_model_runner_output(
        reqs=[],
        finished_recving={request.request_id},
        invalid_block_ids=None,
        use_eos=False,
    )

    recompute_scheduler.update_from_output(scheduler_output, model_runner_output_2)

    # verify request is now marked as finished receiving and ready to be processed
    assert request.request_id in recompute_scheduler.finished_recving_kv_req_ids
    assert request.request_id in recompute_scheduler.failed_recving_kv_req_ids

    # critical: verify invalid block still has no hash before recompute
    # the async transfer invalid data was never cached
    block_hash = manager.get_block_hash_info(invalid_block_id).block_hash
    assert block_hash is None, (
        f"Invalid block {invalid_block_id} should not be cached before recompute "
        f"(hash should be None), but hash is {block_hash}"
    )

    # critical end-to-end test: spy on cache_blocks to verify it's called with
    # the truncated num_computed_tokens value
    original_cache_blocks = recompute_scheduler.kv_cache_manager.cache_blocks
    cache_blocks_calls = []

    def cache_blocks_spy(req, num_tokens):
        cache_blocks_calls.append((req.request_id, num_tokens))
        return original_cache_blocks(req, num_tokens)

    with patch.object(
        recompute_scheduler.kv_cache_manager, "cache_blocks", cache_blocks_spy
    ):
        # call schedule() again - this triggers _update_waiting_for_remote_kv()
        # which should call cache_blocks with the truncated value
        recompute_scheduler.schedule()

    # verify cache_blocks was called with the truncated value
    assert len(cache_blocks_calls) == 1, (
        f"cache_blocks should be called exactly once, "
        f"got {len(cache_blocks_calls)} calls"
    )
    cached_req_id, cached_num_tokens = cache_blocks_calls[0]
    assert cached_req_id == request.request_id
    assert cached_num_tokens == expected_valid_tokens, (
        f"cache_blocks should be called with truncated value {expected_valid_tokens}, "
        f"but was called with {cached_num_tokens}"
    )

    # request should now be RUNNING (scheduled immediately after transfer completes)
    # the flow is: WAITING_FOR_REMOTE_KVS -> WAITING -> RUNNING in same schedule() call
    assert request.status == RequestStatus.RUNNING

    # num_computed_tokens should be >= expected_valid_tokens because the scheduler
    # will schedule additional new tokens (up to max_num_batched_tokens) for the request
    assert request.num_computed_tokens >= expected_valid_tokens, (
        f"num_computed_tokens should be at least {expected_valid_tokens}, "
        f"got {request.num_computed_tokens}"
    )

    # request should no longer be in the failed/finished receiving sets
    assert request.request_id not in recompute_scheduler.failed_recving_kv_req_ids
    assert request.request_id not in recompute_scheduler.finished_recving_kv_req_ids

    # request should be in the running queue
    assert request in recompute_scheduler.running


def _swa_async_scheduler(
    policy: str,
    block_size: int,
    matched_tokens: dict[str, int],
    async_load_req_ids: Container[str] = frozenset(),
    sliding_window: int | None = None,
    **config,
) -> Scheduler:
    """One sliding-window KV cache group (window = block size by default),
    prefix caching, async scheduling with two batches in flight and a mock
    connector that loads `matched_tokens` per request, asynchronously for
    `async_load_req_ids` and synchronously otherwise."""
    vllm_config = create_vllm_config(
        block_size=block_size, kv_load_failure_policy=policy, **config
    )
    vllm_config.scheduler_config.async_scheduling = True
    kv_cache_config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            make_kv_cache_group(
                ["layer"],
                AttentionSpec(
                    block_size=block_size,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
                SlidingWindowManager,
                SlidingWindowManager.config(
                    sliding_window=sliding_window or block_size
                ),
            )
        ],
    )
    # Async scheduling is disabled on CPU; two batches in flight let a request
    # be scheduled before the loader's output arrives.
    with patch.object(
        VllmConfig, "max_concurrent_batches", new_callable=PropertyMock, return_value=2
    ):
        scheduler = create_scheduler(
            vllm_config, num_blocks=64, kv_cache_config=kv_cache_config
        )

    def get_num_new_matched_tokens(request: Request, _: int) -> tuple[int, bool]:
        req_id = request.request_id
        return matched_tokens.get(req_id, 0), req_id in async_load_req_ids

    scheduler.connector = create_mock_connector()
    scheduler.connector.get_num_new_matched_tokens.side_effect = (
        get_num_new_matched_tokens
    )
    scheduler.connector.request_finished.return_value = (False, None)
    scheduler.connector.take_events.return_value = ()
    return scheduler


def _assert_failed_with_derived_blocks_evicted(
    scheduler: Scheduler,
    policy: str,
    loader: Request,
    sharer: Request,
    sharer_blocks: list[int],
    derived: int,
):
    expected = (
        RequestStatus.FINISHED_ERROR if policy == "fail" else RequestStatus.PREEMPTED
    )
    assert loader.status == expected
    assert sharer.status == expected
    block_pool = scheduler.kv_cache_manager.block_pool
    for block_id in sharer_blocks[sharer_blocks.index(derived) :]:
        assert block_pool.blocks[block_id].block_hash is None


@pytest.mark.parametrize("policy", ["fail", "recompute"])
def test_sync_invalid_block_affects_swa_request_holding_derived_block(policy: str):
    """A sliding-window request that prefix-hits a block computed over a failed
    synchronous load consumed the bad KV, even though the failed block lies
    outside its window and is not in its block table: it must be failed or
    preempted like the loader, and its blocks from there on evicted."""
    block_size = 8
    loader = create_request(num_tokens=24, common_prefix_len=24, block_size=block_size)
    sharer = create_request(num_tokens=32, common_prefix_len=24, block_size=block_size)
    scheduler = _swa_async_scheduler(policy, block_size, {loader.request_id: 16})

    # Step 1: the loader loads tokens 0..15 and computes 16..23 over them.
    scheduler.add_request(loader)
    loader_output = scheduler.schedule()
    (loader_blocks,) = scheduler.kv_cache_manager.get_block_ids(loader.request_id)
    failed_block, derived_block = loader_blocks[1], loader_blocks[2]

    # Step 2, before step 1's output: the sharer hits all 24 tokens. Its window
    # holds the derived block, and the null block in place of the failed one.
    scheduler.add_request(sharer)
    scheduler.schedule()
    (sharer_blocks,) = scheduler.kv_cache_manager.get_block_ids(sharer.request_id)
    assert derived_block in sharer_blocks and failed_block not in sharer_blocks

    scheduler.update_from_output(
        loader_output,
        create_model_runner_output([loader], invalid_block_ids={failed_block}),
    )
    _assert_failed_with_derived_blocks_evicted(
        scheduler, policy, loader, sharer, sharer_blocks, derived_block
    )


@pytest.mark.parametrize("policy", ["fail", "recompute"])
def test_failed_sync_load_affects_swa_request_holding_later_chunk(policy: str):
    """The same through `failed_sync_recving`, for a block the loader computed
    in a later prefill chunk: it descends from the failed load without being
    one of the blocks recorded for that load step."""
    block_size = 8
    loader = create_request(num_tokens=40, common_prefix_len=40, block_size=block_size)
    sharer = create_request(num_tokens=48, common_prefix_len=40, block_size=block_size)
    scheduler = _swa_async_scheduler(
        policy, block_size, {loader.request_id: 16}, max_num_batched_tokens=16
    )
    scheduler.scheduler_config.long_prefill_token_threshold = block_size

    # Step 1: the loader loads tokens 0..15 and computes 16..31 over them.
    scheduler.add_request(loader)
    loader_output = scheduler.schedule()

    # Step 2, before step 1's output: the loader computes 32..39; the sharer
    # hits 40 tokens and holds only that later block of the loader's prefix.
    scheduler.add_request(sharer)
    scheduler.schedule()
    (loader_blocks,) = scheduler.kv_cache_manager.get_block_ids(loader.request_id)
    (sharer_blocks,) = scheduler.kv_cache_manager.get_block_ids(sharer.request_id)
    load_step_blocks, later_block = loader_blocks[1:4], loader_blocks[4]
    assert later_block in sharer_blocks
    assert not set(load_step_blocks) & set(sharer_blocks)

    scheduler.update_from_output(
        loader_output,
        create_model_runner_output([loader], failed_sync_recving={loader.request_id}),
    )
    _assert_failed_with_derived_blocks_evicted(
        scheduler, policy, loader, sharer, sharer_blocks, later_block
    )


@pytest.mark.parametrize("policy", ["fail", "recompute"])
def test_sync_invalid_block_affects_waiting_swa_request_holding_derived_block(
    policy: str,
):
    """Like `test_sync_invalid_block_affects_swa_request_holding_derived_block`,
    but the sharer also loads its next block asynchronously, so it is still
    waiting for that load when the loader's failure is reported. It must be
    failed, or recompute from the derived block once its load completes."""
    block_size = 8
    loader = create_request(num_tokens=24, common_prefix_len=24, block_size=block_size)
    sharer = create_request(num_tokens=40, common_prefix_len=24, block_size=block_size)
    # The sharer's window reaches back from its first computed token (32) to the
    # derived block, but not to the failed one.
    scheduler = _swa_async_scheduler(
        policy,
        block_size,
        {loader.request_id: 16, sharer.request_id: 8},
        async_load_req_ids={sharer.request_id},
        sliding_window=2 * block_size,
    )

    # Step 1: the loader loads tokens 0..15 and computes 16..23 over them.
    scheduler.add_request(loader)
    loader_output = scheduler.schedule()
    (loader_blocks,) = scheduler.kv_cache_manager.get_block_ids(loader.request_id)
    failed_block, derived_block = loader_blocks[1], loader_blocks[2]

    # Step 2, before step 1's output: the sharer hits 24 tokens and starts an
    # asynchronous load of tokens 24..31.
    scheduler.add_request(sharer)
    scheduler.schedule()
    assert sharer.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    (sharer_blocks,) = scheduler.kv_cache_manager.get_block_ids(sharer.request_id)
    assert derived_block in sharer_blocks and failed_block not in sharer_blocks

    scheduler.update_from_output(
        loader_output,
        create_model_runner_output([loader], invalid_block_ids={failed_block}),
    )
    if policy == "fail":
        assert sharer.status == RequestStatus.FINISHED_ERROR
    else:
        assert sharer.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert sharer.request_id in scheduler.failed_recving_kv_req_ids
        assert sharer.num_computed_tokens <= (
            sharer_blocks.index(derived_block) * block_size
        )
    block_pool = scheduler.kv_cache_manager.block_pool
    assert block_pool.blocks[derived_block].block_hash is None
