# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""test that invalid blocks are evicted from prefix cache to prevent pollution.

verifies that when sync-loading fails, invalid blocks are removed from the
prefix cache hash table so future requests cannot match and reuse corrupted data.
"""

from collections.abc import Callable

import pytest

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus

from .utils import (
    create_mock_connector,
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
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


def test_invalid_blocks_evicted_prevents_cache_pollution(
    fail_scheduler: Scheduler,
):
    """Verify invalid blocks are evicted to prevent future cache hits.

    scenario:
    1. request 1 loads externally-computed blocks (sync mode)
    2. some blocks fail to load and are marked invalid
    3. with fail policy, invalid blocks should be evicted from prefix cache
    4. request is marked as FINISHED_ERROR
    """
    num_prompt_blocks = 100
    num_external_computed_blocks = 99
    invalid_block_idx = 50

    num_prompt_tokens = num_prompt_blocks * fail_scheduler.block_size
    num_external_computed_tokens = (
        num_external_computed_blocks * fail_scheduler.block_size
    )

    # request 1: will have invalid blocks
    request1 = create_request(num_tokens=num_prompt_tokens, request_id=1)
    fail_scheduler.add_request(request=request1)

    req_num_new_matched_tokens = {
        request1.request_id: num_external_computed_tokens,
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
    assert request1.status == RequestStatus.RUNNING

    # get allocated block IDs
    req_block_ids = scheduler_output.scheduled_new_reqs[0].block_ids[0]
    invalid_block_id = req_block_ids[invalid_block_idx]
    invalid_block_ids = {invalid_block_id}

    manager = fail_scheduler.kv_cache_manager
    manager.cache_blocks(request1, num_external_computed_tokens)
    assert manager.get_block_hash_info(invalid_block_id).block_hash is not None

    # report invalid blocks
    model_runner_output = create_model_runner_output(
        [request1],
        invalid_block_ids=invalid_block_ids,
        use_eos=False,
    )

    fail_scheduler.update_from_output(scheduler_output, model_runner_output)

    # verify request finished with error (fail policy)
    assert request1.status == RequestStatus.FINISHED_ERROR

    # A failed block invalidates the suffix computed from it. Check both
    # the physical slots and prefix lookups for the original request.
    for idx, block_id in enumerate(req_block_ids):
        info = manager.get_block_hash_info(block_id)
        assert (info.block_hash is not None) == (idx < invalid_block_idx)
        if idx < len(request1.block_hashes):
            cached_id = manager.get_cached_block_id(request1.block_hashes[idx], 0)
            assert cached_id == (block_id if idx < invalid_block_idx else None)

    # Removing the valid copies must not expose a stale duplicate.
    manager.evict_blocks(set(req_block_ids[:invalid_block_idx]))
    assert not any(manager.has_cached_block(h, 0) for h in request1.block_hashes)


@pytest.mark.parametrize("policy", ["fail", "recompute"])
def test_blocks_computed_over_shared_invalid_block_evicted(policy: str):
    """A request that only shares an invalid block computed its own blocks over
    it. They must leave the prefix cache too, or a later request hits them once
    the shared prefix has been recomputed.
    """
    scheduler = create_scheduler(create_vllm_config(kv_load_failure_policy=policy))
    block_size = scheduler.block_size
    num_shared_tokens = 2 * block_size
    # request1 loads the shared prefix; request2 hits it in the same step and
    # computes two blocks of its own.
    request1 = create_request(
        num_tokens=3 * block_size, common_prefix_len=num_shared_tokens
    )
    request2 = create_request(
        num_tokens=4 * block_size, common_prefix_len=num_shared_tokens
    )
    scheduler.add_request(request1)
    scheduler.add_request(request2)

    scheduler.connector = create_mock_connector()
    scheduler.connector.get_num_new_matched_tokens.side_effect = (
        _make_get_num_new_matched_tokens(
            {request1.request_id: num_shared_tokens}, False
        )
    )
    scheduler.connector.request_finished.return_value = (False, None)
    scheduler.connector.take_events.return_value = ()

    scheduler_output = scheduler.schedule()
    (block_ids1,), (block_ids2,) = (
        new_req.block_ids for new_req in scheduler_output.scheduled_new_reqs
    )
    assert block_ids2[:2] == block_ids1[:2]
    manager = scheduler.kv_cache_manager
    assert all(
        manager.get_block_hash_info(block_id).block_hash is not None
        for block_id in block_ids2
    )

    scheduler.update_from_output(
        scheduler_output,
        create_model_runner_output(
            [request1, request2], invalid_block_ids={block_ids1[0]}
        ),
    )

    assert all(
        manager.get_block_hash_info(block_id).block_hash is None
        for block_id in block_ids2
    )
