# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from contextlib import nullcontext

import pytest

from tests.v1.core.utils import create_requests, create_scheduler, mock_kv
from vllm.v1.outputs import ModelRunnerOutput

pytestmark = pytest.mark.cpu_test

BLOCK_SIZE = 16


@pytest.fixture(autouse=True)
def raise_errors(monkeypatch):
    monkeypatch.setenv("VLLM_KV_BLOCK_CHECK", "error")


def _scheduler(enable_prefix_caching=True, **kwargs):
    return create_scheduler(
        enable_prefix_caching=enable_prefix_caching,
        block_size=BLOCK_SIZE,
        num_blocks=20,
        **kwargs,
    )


def _requests(num_requests: int, same_prompt: bool = False):
    return create_requests(
        num_requests=num_requests,
        num_tokens=4 * BLOCK_SIZE + 1,
        max_tokens=40,
        same_prompt=same_prompt,
        block_size=BLOCK_SIZE,
    )


def _step(scheduler):
    output = scheduler.schedule()
    req_ids = list(output.num_scheduled_tokens)
    scheduler.update_from_output(
        output, ModelRunnerOutput(req_ids, sampled_token_ids=[[7] for _ in req_ids])
    )


def test_prefix_hits_preemption_and_reuse_pass():
    """Correct bookkeeping is not flagged, including when blocks are reused."""
    scheduler = _scheduler()
    requests = _requests(6, same_prompt=True) + _requests(6)
    for i, request in enumerate(requests):
        request.request_id = str(i)
        scheduler.add_request(request)
    for _ in range(400):
        _step(scheduler)
    assert all(request.is_finished() for request in requests)
    assert sum(request.num_preemptions for request in requests) > 0


def test_block_reused_while_held():
    # Without prefix caching, freed blocks are the first to be reused.
    scheduler = _scheduler(enable_prefix_caching=False)
    holder, other = _requests(2)
    scheduler.add_request(holder)
    _step(scheduler)
    manager = scheduler.kv_cache_manager
    manager.block_pool.free_blocks(manager.get_blocks(holder.request_id).blocks[0])
    scheduler.add_request(other)
    with pytest.raises(RuntimeError, match="is allocated again while request 0 holds"):
        scheduler.schedule()


def test_hit_on_block_never_written():
    scheduler = _scheduler()
    unscheduled, request = _requests(2, same_prompt=True)
    # Allocates and caches the prompt's blocks, for a step that never runs.
    scheduler.kv_cache_manager.allocate_slots(unscheduled, 4 * BLOCK_SIZE + 1)
    scheduler.add_request(request)
    with pytest.raises(RuntimeError, match="only 0 were written"):
        scheduler.schedule()


def test_block_cached_for_another_prefix():
    scheduler = _scheduler()
    first, second = _requests(2, same_prompt=True)
    scheduler.add_request(first)
    _step(scheduler)
    blocks = scheduler.kv_cache_manager.get_blocks(first.request_id).blocks[0]
    blocks[0].block_hash = blocks[1].block_hash
    scheduler.add_request(second)
    with pytest.raises(RuntimeError, match="cached for another 16-token prefix"):
        scheduler.schedule()


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("num_skipped", [None, 0, 1])
def test_connector_load(monkeypatch, is_async, num_skipped):
    """A block that the connector reports it does not load is flagged."""
    scheduler = _scheduler(
        use_kv_connector=mock_kv(matched_tokens=4 * BLOCK_SIZE, is_async=is_async)
    )

    def get_load_block_ids(request_id):
        (block_ids,) = scheduler.kv_cache_manager.get_block_ids(request_id)
        return set(block_ids[num_skipped:])

    if num_skipped is not None:
        monkeypatch.setattr(
            scheduler.connector, "get_load_block_ids", get_load_block_ids
        )
    (request,) = _requests(1)
    scheduler.add_request(request)
    with (
        pytest.raises(RuntimeError, match="only 0 were written")
        if num_skipped
        else nullcontext()
    ):
        output = scheduler.schedule()
        if is_async:
            scheduler.finished_recving_kv_req_ids.add(request.request_id)
            output = scheduler.schedule()
        assert output.num_scheduled_tokens
