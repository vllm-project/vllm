# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm import TokensPrompt
from vllm.config import KVTransferConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import SupportsHMA
from vllm.distributed.kv_transfer.kv_connector.v1.example_connector import (
    ExampleConnector,
    ExampleConnectorMetadata,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    KVCacheBlock,
    get_request_block_hasher,
    init_none_hash,
)
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus

from .utils import (
    EOS_TOKEN_ID,
    assert_scheduler_empty,
    create_mock_connector,
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
    make_kv_cache_config,
)


def _make_get_num_new_matched_tokens(
    req_num_new_matched_tokens: dict[str, int],
    async_load,
) -> Callable[[Request, int], tuple[int, bool]]:
    def get_num_new_matched_tokens(request: Request, _: int) -> tuple[int, bool]:
        value = req_num_new_matched_tokens.get(request.request_id, 0)
        return value, async_load and value > 0

    return get_num_new_matched_tokens


@pytest.fixture
def scheduler():
    vllm_config = create_vllm_config(kv_load_failure_policy="recompute")
    return create_scheduler(vllm_config)


@pytest.mark.parametrize("policy", ["fail", "recompute"])
def test_failed_receive_completion_honors_failure_policy(policy):
    """Failed receives still need completion to free blocks or resume computation."""
    scheduler = create_scheduler(create_vllm_config(kv_load_failure_policy=policy))
    request = create_request(num_tokens=3 * scheduler.block_size)
    scheduler.add_request(request)
    scheduler.connector = create_mock_connector()
    scheduler.connector.get_loaded_kv_cache_group_ids.return_value = (0,)
    scheduler.connector.get_num_new_matched_tokens.side_effect = [
        (2 * scheduler.block_size, True),
        (0, False),
    ]
    scheduler.connector.request_finished.return_value = (False, None)
    scheduler.connector.take_events.return_value = ()
    block_pool = scheduler.kv_cache_manager.block_pool
    free_blocks_before = block_pool.get_num_free_blocks()
    scheduler_output = scheduler.schedule()
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    output = create_model_runner_output([], finished_recving={request.request_id})
    assert output.kv_connector_output is not None
    output.kv_connector_output.failed_recving = {request.request_id}
    scheduler.update_from_output(scheduler_output, output)

    if policy == "fail":
        assert request.status == RequestStatus.FINISHED_ERROR
        assert request.request_id not in scheduler.requests
        assert block_pool.get_num_free_blocks() == free_blocks_before
    else:
        assert request.num_computed_tokens == 0
        next_output = scheduler.schedule()
        assert request.request_id in next_output.num_scheduled_tokens


def _create_async_load_scheduler(
    req_num_new_matched_tokens: dict[str, int],
) -> Scheduler:
    # 13 usable blocks (plus the null block), recompute on load failure.
    vllm_config = create_vllm_config(kv_load_failure_policy="recompute")
    scheduler = create_scheduler(vllm_config, num_blocks=14)
    scheduler.connector = create_mock_connector()
    scheduler.connector.get_loaded_kv_cache_group_ids.return_value = (0,)
    scheduler.connector.get_num_new_matched_tokens.side_effect = (
        _make_get_num_new_matched_tokens(req_num_new_matched_tokens, async_load=True)
    )
    scheduler.connector.take_events.return_value = ()
    return scheduler


def test_failed_async_load_does_not_block_completed_loads():
    """A request whose failed load freed its blocks must not be scheduled ahead
    of requests that hold blocks: it can take the blocks they need, or its
    failed allocation stops the scheduling scan."""
    # Its first decode takes a block, so the three loads no longer all fit.
    running = create_request(num_tokens=16)
    failed = create_request(num_tokens=4 * 16)
    loaded = [create_request(num_tokens=4 * 16) for _ in range(2)]
    scheduler = _create_async_load_scheduler(
        {
            failed.request_id: 3 * 16,
            loaded[0].request_id: 3 * 16,
            loaded[1].request_id: 2 * 16,
        }
    )
    for request in (running, failed, *loaded):
        scheduler.add_request(request)

    scheduler_output = scheduler.schedule()
    for request in (failed, *loaded):
        assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    output = create_model_runner_output(
        [running], finished_recving={r.request_id for r in (failed, *loaded)}
    )
    assert output.kv_connector_output is not None
    output.kv_connector_output.failed_recving = {failed.request_id}
    scheduler.update_from_output(scheduler_output, output)

    # The failed request no longer holds blocks and recomputes from scratch;
    # the loaded requests, which hold blocks, must be scheduled ahead of it.
    scheduler_output = scheduler.schedule()
    for request in loaded:
        assert request.request_id in scheduler_output.num_scheduled_tokens


@pytest.mark.parametrize("policy", ["fail", "recompute"])
@pytest.mark.parametrize("override", [None, "fail", "recompute"])
def test_prompt_embeds_of_loaded_tokens_sent_unless_recomputing(policy, override):
    """Workers are sent only the prompt_embeds rows past KV loaded by the
    connector, unless a failed load can roll the request back below them."""
    scheduler = create_scheduler(create_vllm_config(kv_load_failure_policy=policy))
    block_size = scheduler.block_size
    init_none_hash(sha256)
    sampling_params = SamplingParams(max_tokens=4)
    sampling_params.update_from_generation_config({}, EOS_TOKEN_ID)
    request = Request(
        request_id="pe",
        prompt_token_ids=None,
        sampling_params=sampling_params,
        pooling_params=None,
        prompt_embeds=torch.randn(3 * block_size, 8),
        block_hasher=get_request_block_hasher(block_size, sha256),
    )
    scheduler.add_request(request)
    scheduler.connector = create_mock_connector()
    scheduler.connector.get_kv_load_failure_policy.return_value = override
    scheduler.connector.get_num_new_matched_tokens.return_value = (
        2 * block_size,
        False,
    )

    step = scheduler.schedule()
    (new_req,) = step.scheduled_new_reqs

    offset = 2 * block_size if (override or policy) == "fail" else 0
    assert new_req.prompt_embeds_offset == offset
    assert new_req.prompt_embeds is not None and request.prompt_embeds is not None
    torch.testing.assert_close(new_req.prompt_embeds, request.prompt_embeds[offset:])
    if offset == 0:
        scheduler.connector.take_events.return_value = ()
        scheduler.update_from_output(
            step,
            create_model_runner_output(
                [request], failed_sync_recving={request.request_id}
            ),
        )
        (retry,) = scheduler.schedule().scheduled_new_reqs
        assert retry.prompt_embeds_offset == 0
        torch.testing.assert_close(retry.prompt_embeds, request.prompt_embeds)
        scheduler.connector.get_kv_load_failure_policy.assert_called_once_with(
            request, 2 * block_size
        )


@pytest.mark.parametrize(
    "num_prompt_blocks,num_external_computed_blocks,invalid_block_idxs",
    [
        (100, 99, {0, 98}),
        (100, 99, {50, 98}),
        (100, 99, {98}),
    ],
)
def test_async_load_failure(
    scheduler: Scheduler,
    num_prompt_blocks: int,
    num_external_computed_blocks: int,
    invalid_block_idxs: set[int],
):
    assert num_prompt_blocks >= num_external_computed_blocks

    num_prompt_tokens = num_prompt_blocks * scheduler.block_size
    num_external_computed_tokens = num_external_computed_blocks * scheduler.block_size

    request1 = create_request(num_tokens=num_prompt_tokens)
    scheduler.add_request(request=request1)
    request2 = create_request(num_tokens=num_prompt_tokens)
    scheduler.add_request(request=request2)
    request3 = create_request(num_tokens=num_prompt_tokens)
    scheduler.add_request(request=request3)

    # Mock KV connector method.
    # req_id -> num_external_computed_tokens
    req_num_new_matched_tokens = {
        request1.request_id: num_external_computed_tokens,
        request2.request_id: num_external_computed_tokens,
        request3.request_id: num_external_computed_tokens,
    }

    scheduler.connector = create_mock_connector()
    scheduler.connector.get_loaded_kv_cache_group_ids.return_value = (0,)
    scheduler.connector.get_num_new_matched_tokens.side_effect = (
        _make_get_num_new_matched_tokens(req_num_new_matched_tokens, async_load=True)
    )
    scheduler.connector.take_events.return_value = ()

    scheduler_output = scheduler.schedule()

    assert len(scheduler.waiting) == 0
    assert len(scheduler.kv_holding_waiting) == 3
    for request in scheduler.kv_holding_waiting:
        assert request.num_computed_tokens == num_external_computed_tokens
        assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert scheduler.connector.get_num_new_matched_tokens.call_count == 3

    # Simulate a failure in loading some of request2 blocks.
    (req2_block_ids,) = scheduler.kv_cache_manager.get_block_ids(request2.request_id)
    invalid_block_ids = {req2_block_ids[i] for i in invalid_block_idxs}
    model_runner_output = create_model_runner_output(
        reqs=[],
        finished_recving={request1.request_id, request3.request_id},
        invalid_block_ids=invalid_block_ids,
        use_eos=True,
    )

    scheduler.update_from_output(scheduler_output, model_runner_output)

    min_invalid_block_idx = min(invalid_block_idxs)

    assert len(scheduler.waiting) == 0
    assert len(scheduler.kv_holding_waiting) == 3
    for request in scheduler.kv_holding_waiting:
        if request.request_id == request2.request_id:
            assert request.num_computed_tokens == (
                min_invalid_block_idx * scheduler.block_size
            )
        else:
            assert request.num_computed_tokens == num_external_computed_tokens
        assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert scheduler.failed_recving_kv_req_ids == {request2.request_id}
    assert scheduler.connector.get_num_new_matched_tokens.call_count == 3


@pytest.mark.parametrize(
    "num_prompt_blocks,num_external_computed_blocks,invalid_block_idxs",
    [
        (100, 99, {0, 98}),
        (100, 99, {50, 98}),
        (100, 99, {98}),
    ],
)
def test_sync_load_failure(
    scheduler: Scheduler,
    num_prompt_blocks: int,
    num_external_computed_blocks: int,
    invalid_block_idxs: set[int],
):
    assert num_prompt_blocks >= num_external_computed_blocks

    num_prompt_tokens = num_prompt_blocks * scheduler.block_size
    num_external_computed_tokens = num_external_computed_blocks * scheduler.block_size

    request1 = create_request(num_tokens=num_prompt_tokens)
    scheduler.add_request(request=request1)
    request2 = create_request(num_tokens=num_prompt_tokens)
    scheduler.add_request(request=request2)
    request3 = create_request(num_tokens=num_prompt_tokens)
    scheduler.add_request(request=request3)

    # Mock KV connector method.
    # req_id -> num_external_computed_tokens
    req_num_new_matched_tokens = {
        request1.request_id: num_external_computed_tokens,
        request2.request_id: num_external_computed_tokens,
        request3.request_id: num_external_computed_tokens,
    }

    scheduler.connector = create_mock_connector()
    scheduler.connector.get_num_new_matched_tokens.side_effect = (
        _make_get_num_new_matched_tokens(req_num_new_matched_tokens, async_load=False)
    )
    scheduler.connector.request_finished.return_value = (False, None)
    scheduler.connector.take_events.return_value = ()

    scheduler_output = scheduler.schedule()

    # req_id -> num_computed_tokens
    expected_computed_tokens = {
        request1.request_id: num_external_computed_tokens,
        request2.request_id: num_external_computed_tokens,
        request3.request_id: num_external_computed_tokens,
    }

    assert len(scheduler.running) == 3
    assert len(scheduler_output.scheduled_new_reqs) == 3
    for request in scheduler_output.scheduled_new_reqs:
        assert request.num_computed_tokens == expected_computed_tokens[request.req_id]
    assert scheduler.connector.get_num_new_matched_tokens.call_count == 3

    # Simulate a failure in loading some of request2 blocks.
    req2_block_ids = scheduler_output.scheduled_new_reqs[1].block_ids[0]
    invalid_block_ids = {req2_block_ids[i] for i in invalid_block_idxs}
    model_runner_output = create_model_runner_output(
        [request1, request2, request3],
        invalid_block_ids=invalid_block_ids,
        use_eos=True,
    )

    scheduler.update_from_output(scheduler_output, model_runner_output)

    min_invalid_block_idx = min(invalid_block_idxs)
    assert len(scheduler.running) == 0
    assert request2.status == RequestStatus.PREEMPTED
    assert request2.num_computed_tokens == 0
    assert list(scheduler.waiting) == [request2]
    block_pool = scheduler.kv_cache_manager.block_pool
    for idx in range(min_invalid_block_idx):
        assert block_pool.blocks[req2_block_ids[idx]].block_hash is not None
    for idx in range(min_invalid_block_idx, len(req2_block_ids)):
        assert block_pool.blocks[req2_block_ids[idx]].block_hash is None
    assert scheduler.connector.get_num_new_matched_tokens.call_count == 3
    assert scheduler.connector.request_finished.call_count == 2

    req_num_new_matched_tokens.clear()
    resumed_output = scheduler.schedule()
    assert [req.req_id for req in resumed_output.scheduled_new_reqs] == [
        request2.request_id
    ]
    assert (
        resumed_output.scheduled_new_reqs[0].num_computed_tokens
        == min_invalid_block_idx * scheduler.block_size
    )
    assert scheduler.running == [request2]


@pytest.mark.parametrize("async_scheduling", [True, False])
@pytest.mark.parametrize("request_level", [False, True])
def test_sync_load_failure_restarts_running_request(
    async_scheduling: bool, request_level: bool
):
    """A running request cannot be rewound in place after its synchronous load
    failed: the worker keeps its own progress for it, and with async scheduling
    its next step is already in flight. It must be handed to the worker again
    from its valid prefix, without the in-flight token and without another load,
    whether the connector reports the failed blocks or the failed request.
    """
    vllm_config = create_vllm_config(kv_load_failure_policy="recompute")
    vllm_config.scheduler_config.async_scheduling = async_scheduling
    scheduler = create_scheduler(vllm_config)
    block_size = scheduler.block_size
    num_external_tokens = 3 * block_size
    request = create_request(num_tokens=num_external_tokens + 1, max_tokens=3)
    scheduler.add_request(request)

    # The connector offers the same hit on every lookup.
    scheduler.connector = create_mock_connector()
    scheduler.connector.get_num_new_matched_tokens.side_effect = lambda *_: (
        num_external_tokens,
        False,
    )
    scheduler.connector.request_finished.return_value = (False, None)
    scheduler.connector.take_events.return_value = ()

    load_step = scheduler.schedule()
    (block_ids,) = load_step.scheduled_new_reqs[0].block_ids
    in_flight_step = scheduler.schedule()
    assert bool(in_flight_step.num_scheduled_tokens) == async_scheduling

    if request_level:
        # The whole load is bad.
        num_valid_tokens = 0
        load_output = create_model_runner_output(
            [request], failed_sync_recving={request.request_id}, token_id=7
        )
    else:
        num_valid_tokens = block_size
        load_output = create_model_runner_output(
            [request], invalid_block_ids={block_ids[1]}, token_id=7
        )
    scheduler.update_from_output(load_step, load_output)
    if async_scheduling:
        scheduler.update_from_output(
            in_flight_step, create_model_runner_output([request], token_id=8)
        )
    assert not request.output_token_ids

    step = scheduler.schedule()
    assert step.preempted_req_ids == {request.request_id}
    (resumed,) = step.scheduled_new_reqs
    assert resumed.num_computed_tokens == num_valid_tokens
    assert step.num_scheduled_tokens == {
        request.request_id: request.num_tokens - num_valid_tokens
    }

    for _ in range(3):
        assert not request.is_finished()
        scheduler.update_from_output(
            step, create_model_runner_output([request], token_id=9)
        )
        step = scheduler.schedule()
    assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED
    assert list(request.output_token_ids) == [9, 9, 9]


@pytest.mark.parametrize(
    "num_prompt_blocks,"
    "num_external_computed_blocks,"
    "num_common_prefix_blocks,"
    "invalid_block_idxs",
    [
        (100, 99, 50, {0, 49}),
        (100, 99, 50, {25, 49}),
        (100, 99, 50, {49}),
    ],
)
def test_sync_load_failure_with_shared_blocks(
    scheduler: Scheduler,
    num_prompt_blocks: int,
    num_external_computed_blocks: int,
    num_common_prefix_blocks: int,
    invalid_block_idxs: set[int],
):
    assert num_prompt_blocks >= num_external_computed_blocks >= num_common_prefix_blocks

    num_prompt_tokens = num_prompt_blocks * scheduler.block_size
    num_external_computed_tokens = num_external_computed_blocks * scheduler.block_size
    common_prefix_len = num_common_prefix_blocks * scheduler.block_size

    request1 = create_request(
        num_tokens=num_prompt_tokens, common_prefix_len=common_prefix_len
    )
    scheduler.add_request(request=request1)
    request2 = create_request(
        num_tokens=num_prompt_tokens, common_prefix_len=common_prefix_len
    )
    scheduler.add_request(request=request2)

    # Mock KV connector method.
    # req_id -> num_external_computed_tokens
    req_num_new_matched_tokens = {
        request1.request_id: num_external_computed_tokens,
    }

    scheduler.connector = create_mock_connector()
    scheduler.connector.get_num_new_matched_tokens.side_effect = (
        _make_get_num_new_matched_tokens(req_num_new_matched_tokens, async_load=False)
    )
    scheduler.connector.take_events.return_value = ()

    scheduler_output = scheduler.schedule()

    # req_id -> num_computed_tokens
    expected_computed_tokens = {
        request1.request_id: num_external_computed_tokens,
        request2.request_id: common_prefix_len,
    }

    assert len(scheduler.running) == 2
    assert len(scheduler_output.scheduled_new_reqs) == 2
    for new_req in scheduler_output.scheduled_new_reqs:
        assert new_req.num_computed_tokens == expected_computed_tokens[new_req.req_id]
    assert scheduler.connector.get_num_new_matched_tokens.call_count == 2

    # Simulate a failure in loading some of the shared blocks.
    req1_block_ids = scheduler_output.scheduled_new_reqs[0].block_ids[0]
    invalid_block_ids = {req1_block_ids[i] for i in invalid_block_idxs}
    model_runner_output = create_model_runner_output(
        [request1, request2], invalid_block_ids=invalid_block_ids, use_eos=True
    )

    scheduler.update_from_output(scheduler_output, model_runner_output)

    min_invalid_block_idx = min(invalid_block_idxs)
    assert len(scheduler.running) == 0
    assert list(scheduler.waiting) == [request1, request2]
    for request in (request1, request2):
        assert request.status == RequestStatus.PREEMPTED
        assert request.num_computed_tokens == 0
    block_pool = scheduler.kv_cache_manager.block_pool
    for idx in range(min_invalid_block_idx):
        assert block_pool.blocks[req1_block_ids[idx]].block_hash is not None
    for idx in range(min_invalid_block_idx, len(req1_block_ids)):
        assert block_pool.blocks[req1_block_ids[idx]].block_hash is None
    assert scheduler.connector.get_num_new_matched_tokens.call_count == 2

    req_num_new_matched_tokens.clear()
    resumed_output = scheduler.schedule()
    # max_num_batched_tokens=64 is consumed by request1's chunked recompute,
    # leaving request2 queued in waiting until token budget frees up.
    assert [req.req_id for req in resumed_output.scheduled_new_reqs] == [
        request1.request_id,
    ]
    assert (
        resumed_output.scheduled_new_reqs[0].num_computed_tokens
        == min_invalid_block_idx * scheduler.block_size
    )
    assert scheduler.running == [request1]
    assert list(scheduler.waiting) == [request2]
    assert request2.num_computed_tokens == 0


@pytest.mark.parametrize(
    "num_prompt_blocks,num_external_computed_blocks,invalid_block_idxs",
    [
        (100, 99, {0, 50, 98}),
        (100, 99, {98, 50, 0}),
    ],
)
def test_async_progressive_load_failure(
    scheduler: Scheduler,
    num_prompt_blocks: int,
    num_external_computed_blocks: int,
    invalid_block_idxs: set[int],
):
    assert num_prompt_blocks >= num_external_computed_blocks

    num_prompt_tokens = num_prompt_blocks * scheduler.block_size
    num_external_computed_tokens = num_external_computed_blocks * scheduler.block_size

    request = create_request(num_tokens=num_prompt_tokens)
    scheduler.add_request(request=request)

    # Mock KV connector method.
    # req_id -> num_external_computed_tokens
    req_num_new_matched_tokens = {
        request.request_id: num_external_computed_tokens,
    }

    scheduler.connector = create_mock_connector()
    scheduler.connector.get_loaded_kv_cache_group_ids.return_value = (0,)
    scheduler.connector.get_num_new_matched_tokens.side_effect = (
        _make_get_num_new_matched_tokens(req_num_new_matched_tokens, async_load=True)
    )
    scheduler.connector.take_events.return_value = ()

    scheduler_output = scheduler.schedule()

    assert len(scheduler.waiting) == 0
    assert len(scheduler.kv_holding_waiting) == 1
    peeked = scheduler.kv_holding_waiting.peek_request()
    assert peeked.request_id == request.request_id
    assert request.num_computed_tokens == num_external_computed_tokens
    assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert scheduler.connector.get_num_new_matched_tokens.call_count == 1

    min_invalid_block_idx = max(invalid_block_idxs) + 1
    # Simulate failures when progressively loading request blocks.
    for invalid_block_idx in invalid_block_idxs:
        (req_block_ids,) = scheduler.kv_cache_manager.get_block_ids(request.request_id)
        invalid_block_ids = {req_block_ids[invalid_block_idx]}
        model_runner_output = create_model_runner_output(
            reqs=[],
            finished_recving=set(),
            invalid_block_ids=invalid_block_ids,
            use_eos=True,
        )

        scheduler.update_from_output(scheduler_output, model_runner_output)

        min_invalid_block_idx = min(min_invalid_block_idx, invalid_block_idx)

        assert len(scheduler.waiting) == 0
        assert len(scheduler.kv_holding_waiting) == 1
        peeked = scheduler.kv_holding_waiting.peek_request()
        assert peeked.request_id == request.request_id
        assert request.num_computed_tokens == (
            min_invalid_block_idx * scheduler.block_size
        )
        assert request.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert scheduler.failed_recving_kv_req_ids == {request.request_id}
        assert scheduler.connector.get_num_new_matched_tokens.call_count == 1


@pytest.mark.cpu_test
def test_block_level_load_failure_fails_closed_with_multiple_groups():
    """Block-level invalid-block reporting is rejected on multi-group layouts.

    Block IDs are only unique within a group, so the scheduler cannot map
    them back to requests; connectors must report failed_recving instead.
    """
    vllm_config = create_vllm_config()
    scheduler = create_scheduler(
        vllm_config,
        kv_cache_config=make_kv_cache_config(block_size=16, swa_enabled=True),
    )
    assert len(scheduler.kv_cache_config.kv_cache_groups) == 2

    with pytest.raises(RuntimeError, match="failed_recving"):
        scheduler.update_from_output(
            scheduler.schedule(), create_model_runner_output([], invalid_block_ids={1})
        )


@pytest.mark.parametrize(
    "default, override, by_block",
    [
        ("recompute", None, True),
        ("fail", "recompute", True),
        ("fail", "recompute", False),
    ],
)
def test_sync_load_failure_drops_in_flight_steps(default, override, by_block):
    """With async scheduling, the step after a sync load is in flight when the
    load fails: it runs the loader's next token and a request that hits the
    loaded blocks as its prefix. Its tokens are dropped, and both requests
    recompute what they computed from the failed block."""
    vllm_config = create_vllm_config(kv_load_failure_policy=default)
    vllm_config.scheduler_config.async_scheduling = True
    scheduler = create_scheduler(vllm_config)
    loader = create_request(num_tokens=64, common_prefix_len=48, max_tokens=2)
    reader = create_request(num_tokens=80, common_prefix_len=48, max_tokens=2)
    scheduler.connector = create_mock_connector()
    scheduler.connector.get_kv_load_failure_policy.return_value = override
    req_matches = {loader.request_id: 48}

    def get_matches(request: Request, _: int) -> tuple[int, bool]:
        return req_matches.pop(request.request_id, 0), False

    scheduler.connector.get_num_new_matched_tokens.side_effect = get_matches
    scheduler.connector.request_finished.return_value = (False, None)
    scheduler.connector.take_events.return_value = ()

    scheduler.add_request(loader)
    first = scheduler.schedule()
    loader_blocks = first.scheduled_new_reqs[0].block_ids[0]
    invalid_block = loader_blocks[1]
    scheduler.add_request(reader)
    output = scheduler.schedule()
    assert output.scheduled_new_reqs[0].num_computed_tokens == 48
    scheduler.update_from_output(
        first,
        create_model_runner_output(
            [loader],
            invalid_block_ids={invalid_block} if by_block else None,
            failed_sync_recving=None if by_block else {loader.request_id},
        ),
    )
    assert len(scheduler.running) == 0
    assert list(scheduler.waiting) == [loader, reader]
    assert loader.status == RequestStatus.PREEMPTED
    assert reader.status == RequestStatus.PREEMPTED
    assert loader.num_computed_tokens == 0
    assert reader.num_computed_tokens == 0
    block_pool = scheduler.kv_cache_manager.block_pool
    assert (block_pool.blocks[loader_blocks[0]].block_hash is not None) == by_block
    assert block_pool.blocks[invalid_block].block_hash is None
    assert block_pool.blocks[loader_blocks[2]].block_hash is None

    resumed = {}
    for token_id in range(100, 110):
        reqs = [scheduler.requests[r] for r in output.num_scheduled_tokens]
        scheduler.update_from_output(
            output, create_model_runner_output(reqs, token_id=token_id)
        )
        output = scheduler.schedule()
        for req in output.scheduled_new_reqs:
            resumed[req.req_id] = req.num_computed_tokens
    # A full retry consumes the step's entire budget. The reader hits
    # the rebuilt prefix in the following step.
    assert resumed == {loader.request_id: 16 if by_block else 0, reader.request_id: 48}
    # The tokens of the step that read the failed block are dropped.
    for request in (loader, reader):
        assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED
        assert 100 not in request.output_token_ids


@pytest.mark.parametrize("policy", ["recompute", "fail"])
def test_block_error_detected_in_later_prefill_chunk(policy):
    config = create_vllm_config(
        kv_load_failure_policy="recompute" if policy == "fail" else "fail",
        max_num_batched_tokens=16,
    )
    config.scheduler_config.async_scheduling = True
    config.scheduler_config.async_scheduling_depth = 2
    config.scheduler_config.scheduler_reserve_full_isl = False
    scheduler = create_scheduler(config)
    scheduler.connector = create_mock_connector()
    scheduler.connector.take_events.return_value = ()
    scheduler.connector.request_finished.return_value = (False, None)
    scheduler.connector.get_num_new_matched_tokens.return_value = (48, False)
    scheduler.connector.get_kv_load_failure_policy.return_value = policy

    request = create_request(num_tokens=160)
    scheduler.add_request(request)
    first = scheduler.schedule()
    block = first.scheduled_new_reqs[0].block_ids[0][1]
    output = create_model_runner_output([request])
    output.sampled_token_ids = [[]]
    scheduler.update_from_output(first, output)

    second = scheduler.schedule()
    assert request.request_id in second.num_scheduled_tokens
    output = create_model_runner_output([request], invalid_block_ids={block})
    output.sampled_token_ids = [[]]
    scheduler.update_from_output(second, output)
    assert request.status == (
        RequestStatus.FINISHED_ERROR if policy == "fail" else RequestStatus.PREEMPTED
    )


def test_delayed_invalid_block_recovers_local_reader_of_optional_load():
    """Under global 'fail', a local APC reader sharing blocks from an optional
    sync load still recovers when invalid_block_ids arrives on a later chunk."""
    config = create_vllm_config(
        kv_load_failure_policy="fail",
        max_num_batched_tokens=32,
    )
    config.scheduler_config.scheduler_reserve_full_isl = False
    scheduler = create_scheduler(config)
    loader = create_request(num_tokens=96, common_prefix_len=48)
    reader = create_request(num_tokens=96, common_prefix_len=48)
    scheduler.connector = create_mock_connector()
    scheduler.connector.take_events.return_value = ()
    matches = {loader.request_id: (48, False)}
    scheduler.connector.get_num_new_matched_tokens.side_effect = lambda req, _: (
        matches.pop(req.request_id, (0, False))
    )
    scheduler.connector.get_kv_load_failure_policy.side_effect = lambda req, _: (
        "recompute" if req is loader else None
    )

    scheduler.add_request(loader)
    first = scheduler.schedule()
    bad_block = first.scheduled_new_reqs[0].block_ids[0][1]
    out1 = create_model_runner_output([loader])
    out1.sampled_token_ids = [[]]
    scheduler.update_from_output(first, out1)

    # Step 2: reader hits loader's prefix via local APC (no external load).
    scheduler.add_request(reader)
    second = scheduler.schedule()
    assert second.scheduled_new_reqs[0].req_id == reader.request_id
    assert second.scheduled_new_reqs[0].num_computed_tokens == 48
    out2 = create_model_runner_output([loader, reader], invalid_block_ids={bad_block})
    out2.sampled_token_ids = [[], []]
    scheduler.update_from_output(second, out2)

    assert loader.status == RequestStatus.PREEMPTED
    assert reader.status == RequestStatus.PREEMPTED


def test_delayed_invalid_block_fails_closed_when_reader_shares_required_load():
    """Under global 'fail', a local reader touching an invalid block from an
    earlier required load must still fail even if it also shares an optional
    load's invalid block."""
    config = create_vllm_config(
        kv_load_failure_policy="fail",
        max_num_batched_tokens=128,
    )
    config.scheduler_config.scheduler_reserve_full_isl = False
    scheduler = create_scheduler(config)
    req_req = create_request(num_tokens=160, common_prefix_len=16)
    req_opt = create_request(num_tokens=48, common_prefix_len=32)
    reader = create_request(num_tokens=48, common_prefix_len=32)
    scheduler.connector = create_mock_connector()
    scheduler.connector.take_events.return_value = ()
    scheduler.connector.request_finished.return_value = (False, None)
    matches = {req_req.request_id: (16, False), req_opt.request_id: (16, False)}
    policies = {req_req.request_id: "fail", req_opt.request_id: "recompute"}
    scheduler.connector.get_num_new_matched_tokens.side_effect = lambda req, _: (
        matches.pop(req.request_id, (0, False))
    )
    scheduler.connector.get_kv_load_failure_policy.side_effect = lambda req, _: (
        policies.get(req.request_id)
    )

    # Step 1: req_req loads [0..16) with policy "fail" and runs chunk 1
    # [16..144) (leaving 16 prompt tokens for step 2).
    scheduler.add_request(req_req)
    first = scheduler.schedule()
    b0 = first.scheduled_new_reqs[0].block_ids[0][0]
    out1 = create_model_runner_output([req_req])
    out1.sampled_token_ids = [[]]
    scheduler.update_from_output(first, out1)

    # Step 2: req_opt hits [0..16) locally and loads [16..32) as "recompute";
    # reader hits [0..32) locally. Both b0 (required) and b1 (optional) fail.
    scheduler.add_request(req_opt)
    scheduler.add_request(reader)
    second = scheduler.schedule()
    opt_new = next(
        r for r in second.scheduled_new_reqs if r.req_id == req_opt.request_id
    )
    reader_new = next(
        r for r in second.scheduled_new_reqs if r.req_id == reader.request_id
    )
    b1 = opt_new.block_ids[0][1]
    assert reader_new.block_ids[0][0] == b0
    assert reader_new.block_ids[0][1] == b1

    out2 = create_model_runner_output(
        [req_req, req_opt, reader], invalid_block_ids={b0, b1}
    )
    out2.sampled_token_ids = [[], [], []]
    scheduler.update_from_output(second, out2)

    assert req_opt.status == RequestStatus.PREEMPTED
    assert req_req.status == RequestStatus.FINISHED_ERROR
    assert reader.status == RequestStatus.FINISHED_ERROR


@pytest.mark.parametrize("by_block", [False, True])
@pytest.mark.parametrize(
    "external, delay", [(True, None), (False, False), (False, True)]
)
def test_shared_optional_failure_respects_reader_policy(by_block, external, delay):
    """Only a local reader inherits the failed source's optional policy."""
    scheduler = create_scheduler(create_vllm_config(kv_load_failure_policy="fail"))
    scheduler.connector = connector = create_mock_connector()
    connector.take_events.return_value = ()
    connector.get_num_new_matched_tokens.side_effect = [
        (16, False),
        (32 if external else 0, False),
    ]
    connector.get_kv_load_failure_policy.side_effect = ["recompute", None]
    loader = create_request(num_tokens=17, common_prefix_len=16)
    reader = create_request(num_tokens=49, common_prefix_len=16)
    connector.request_finished.return_value = (bool(delay), None)
    scheduler.add_request(loader)
    scheduler.add_request(reader)
    step = scheduler.schedule()
    a, b = step.scheduled_new_reqs
    bad = a.block_ids[0][0]
    assert b.block_ids[0][0] == bad
    assert b.num_computed_tokens == (48 if external else 16)
    if delay is not None:
        scheduler.finish_requests(loader.request_id, RequestStatus.FINISHED_ABORTED)
    scheduler.update_from_output(
        step,
        create_model_runner_output(
            [loader, reader],
            invalid_block_ids={bad} if by_block else None,
            failed_sync_recving=None if by_block else {loader.request_id},
        ),
    )
    assert reader.status == (
        RequestStatus.FINISHED_ERROR if external else RequestStatus.PREEMPTED
    )


@pytest.mark.parametrize("by_block", [False, True])
@pytest.mark.parametrize("delay", [False, True])
def test_aborted_load_evicts_later_chunks(by_block, delay):
    config = create_vllm_config(max_num_batched_tokens=32)
    config.scheduler_config.async_scheduling = True
    scheduler = create_scheduler(config)
    scheduler.connector = connector = create_mock_connector()
    connector.take_events.return_value = ()
    connector.request_finished.return_value = (delay, None)
    connector.get_num_new_matched_tokens.return_value = (32, False)
    loader = create_request(num_tokens=128)
    scheduler.add_request(loader)
    first = scheduler.schedule()
    second = scheduler.schedule()
    (blocks,) = scheduler.kv_cache_manager.get_block_ids(loader.request_id)
    scheduler.finish_requests(loader.request_id, RequestStatus.FINISHED_ABORTED)
    assert scheduler.kv_cache_manager.get_computed_blocks(loader)[1] == 96
    scheduler.update_from_output(
        first,
        create_model_runner_output(
            [loader],
            invalid_block_ids={blocks[1]} if by_block else None,
            failed_sync_recving=None if by_block else {loader.request_id},
        ),
    )
    scheduler.update_from_output(second, create_model_runner_output([loader]))
    assert scheduler.kv_cache_manager.get_computed_blocks(loader)[1] == (
        16 if by_block else 0
    )
    assert not _cached(scheduler, (blocks[1:],))


@pytest.mark.parametrize("by_block", [False, True])
@pytest.mark.parametrize("policy", ["fail", "recompute", None])
@pytest.mark.parametrize("enable_prefix_caching", [True, False])
def test_aborted_load_failure_ignores_reused_physical_blocks(
    by_block, policy, enable_prefix_caching
):
    """When freed physical blocks are reused by an unrelated request before
    the aborted loader's step output returns, reporting the old load's failure
    must not fail, preempt, or evict the unrelated request's blocks."""
    config = create_vllm_config(
        kv_role="kv_producer",
        kv_load_failure_policy="fail",
        max_num_batched_tokens=16,
    )
    config.scheduler_config.async_scheduling = True
    config.scheduler_config.async_scheduling_depth = 3
    config.scheduler_config.scheduler_reserve_full_isl = False
    config.cache_config.enable_prefix_caching = enable_prefix_caching
    # 4 blocks total: block 0 is null, 1..3 are usable.
    scheduler = create_scheduler(config, num_blocks=4)
    assert not scheduler.defer_block_free
    scheduler.connector = connector = create_mock_connector()
    connector.take_events.return_value = ()
    connector.request_finished.return_value = (False, None)
    connector.get_kv_load_failure_policy.return_value = policy

    req_a = create_request(num_tokens=48)
    req_b = create_request(num_tokens=17)
    matches = {req_a.request_id: (16, False)}
    connector.get_num_new_matched_tokens.side_effect = lambda req, _: matches.pop(
        req.request_id, (0, False)
    )

    scheduler.add_request(req_a)
    step1 = scheduler.schedule()
    a_step1_blocks = list(scheduler.kv_cache_manager.get_block_ids(req_a.request_id)[0])
    step2 = scheduler.schedule()
    a_step2_blocks = list(scheduler.kv_cache_manager.get_block_ids(req_a.request_id)[0])
    assert len(a_step2_blocks) == 3

    scheduler.finish_requests([req_a.request_id], RequestStatus.FINISHED_ABORTED)
    scheduler.add_request(req_b)
    step3 = scheduler.schedule()
    assert req_b.request_id in step3.num_scheduled_tokens
    b_blocks = list(scheduler.kv_cache_manager.get_block_ids(req_b.request_id)[0])
    assert set(b_blocks) & set(a_step2_blocks)

    failure = (
        {"invalid_block_ids": {a_step1_blocks[0]}}
        if by_block
        else {"failed_sync_recving": {req_a.request_id}}
    )
    out1 = create_model_runner_output([req_a], **failure)
    out1.sampled_token_ids = [[]]
    scheduler.update_from_output(step1, out1)

    assert req_b.status == RequestStatus.RUNNING
    if enable_prefix_caching:
        assert _cached(scheduler, (b_blocks,))
        # Unreused blocks of A must still be evicted from prefix cache.
        unreused = [b for b in a_step2_blocks if b not in b_blocks]
        assert not _cached(scheduler, (unreused,))
    out2 = create_model_runner_output([req_a])
    out2.sampled_token_ids = [[]]
    scheduler.update_from_output(step2, out2)
    scheduler.finish_requests([req_b.request_id], RequestStatus.FINISHED_ABORTED)
    scheduler.update_from_output(step3, create_model_runner_output([req_b]))
    scheduler.schedule()
    assert_scheduler_empty(scheduler)


@pytest.mark.parametrize("by_block", [False, True])
@pytest.mark.parametrize("policy", ["fail", "recompute", None])
@pytest.mark.parametrize("enable_prefix_caching", [True, False])
def test_aborted_load_failure_ignores_same_prefix_reallocation(
    by_block, policy, enable_prefix_caching
):
    """Recomputing the same prefix with skip_reading_prefix_cache=True into a
    reallocated physical block produces an identical block_hash on that block
    ID. Allocation generations must still distinguish the new allocation from
    the aborted load."""
    config = create_vllm_config(
        kv_role="kv_producer",
        kv_load_failure_policy="fail",
        max_num_batched_tokens=32,
    )
    config.scheduler_config.async_scheduling = True
    config.scheduler_config.async_scheduling_depth = 4
    config.scheduler_config.scheduler_reserve_full_isl = False
    config.cache_config.enable_prefix_caching = enable_prefix_caching
    # 6 blocks total (0=null, 1..5 usable): A takes [1, 2, 3], aborts and frees
    # [3, 2, 1] behind [4, 5]. With prefix caching enabled, chunked B allocates
    # [4, 5] then [3] -> [4, 5, 3], colliding on (block_id=3, block_hash=h3).
    scheduler = create_scheduler(config, num_blocks=6)
    assert not scheduler.defer_block_free
    scheduler.connector = connector = create_mock_connector()
    connector.take_events.return_value = ()
    connector.request_finished.return_value = (False, None)
    connector.get_kv_load_failure_policy.return_value = policy

    req_a = create_request(num_tokens=48, common_prefix_len=48)
    req_b = create_request(num_tokens=48, common_prefix_len=48)
    req_b.sampling_params.skip_reading_prefix_cache = True
    req_b.prefix_cache_hit_limit = req_b.get_prefix_cache_hit_limit()
    assert req_b.prefix_cache_hit_limit == 0
    matches = {req_a.request_id: (16, False)}
    connector.get_num_new_matched_tokens.side_effect = lambda req, _: matches.pop(
        req.request_id, (0, False)
    )

    scheduler.max_num_scheduled_tokens = 16
    scheduler.add_request(req_a)
    step1 = scheduler.schedule()
    a_step1_blocks = list(scheduler.kv_cache_manager.get_block_ids(req_a.request_id)[0])
    step2 = scheduler.schedule()
    a_step2_blocks = list(scheduler.kv_cache_manager.get_block_ids(req_a.request_id)[0])
    assert a_step2_blocks == [1, 2, 3]
    old_block3_hash = scheduler.kv_cache_manager.block_pool.blocks[3].block_hash

    scheduler.finish_requests([req_a.request_id], RequestStatus.FINISHED_ABORTED)
    scheduler.max_num_scheduled_tokens = 32
    scheduler.add_request(req_b)
    step3 = scheduler.schedule()
    step4 = scheduler.schedule()
    b_blocks = list(scheduler.kv_cache_manager.get_block_ids(req_b.request_id)[0])
    if enable_prefix_caching:
        assert b_blocks == [4, 5, 3]
        assert old_block3_hash is not None
        assert (
            scheduler.kv_cache_manager.block_pool.blocks[3].block_hash
            == old_block3_hash
        )
    else:
        assert set(b_blocks) & set(a_step2_blocks)

    failure = (
        {"invalid_block_ids": {a_step1_blocks[0]}}
        if by_block
        else {"failed_sync_recving": {req_a.request_id}}
    )
    out1 = create_model_runner_output([req_a], **failure)
    out1.sampled_token_ids = [[]]
    scheduler.update_from_output(step1, out1)

    assert req_b.status == RequestStatus.RUNNING
    if enable_prefix_caching:
        assert all(_cached(scheduler, ([bid],)) for bid in b_blocks)
        assert not _cached(scheduler, ([1, 2],))
    out2 = create_model_runner_output([req_a])
    out2.sampled_token_ids = [[]]
    scheduler.update_from_output(step2, out2)
    scheduler.finish_requests([req_b.request_id], RequestStatus.FINISHED_ABORTED)
    out3 = create_model_runner_output([req_b])
    out3.sampled_token_ids = [[]]
    scheduler.update_from_output(step3, out3)
    scheduler.update_from_output(step4, create_model_runner_output([req_b]))
    scheduler.schedule()
    assert_scheduler_empty(scheduler)


@pytest.mark.cpu_test
@pytest.mark.parametrize("async_load", [False, True])
def test_invalid_block_id_reused_directly_after_abort_leaves_new_request_intact(
    async_load,
):
    """A stale block error must spare both running and parked new allocations."""
    config = create_vllm_config(
        kv_role="kv_producer",
        kv_load_failure_policy="fail",
        max_num_batched_tokens=48,
    )
    config.scheduler_config.async_scheduling = True
    config.scheduler_config.async_scheduling_depth = 3
    config.scheduler_config.scheduler_reserve_full_isl = False
    # A takes the three usable blocks, aborts, then B reuses all three.
    scheduler = create_scheduler(config, num_blocks=4)
    assert not scheduler.defer_block_free
    scheduler.connector = connector = create_mock_connector()
    connector.take_events.return_value = ()
    connector.request_finished.return_value = (False, None)
    connector.get_kv_load_failure_policy.return_value = "fail"

    req_a = create_request(num_tokens=48, common_prefix_len=48)
    req_b = create_request(num_tokens=48, common_prefix_len=0 if async_load else 48)
    matches = {req_a.request_id: (16, False)}
    if async_load:
        matches[req_b.request_id] = (48, True)
    else:
        req_b.sampling_params.skip_reading_prefix_cache = True
        req_b.prefix_cache_hit_limit = req_b.get_prefix_cache_hit_limit()
        assert req_b.prefix_cache_hit_limit == 0
    connector.get_num_new_matched_tokens.side_effect = lambda req, _: matches.pop(
        req.request_id, (0, False)
    )

    scheduler.max_num_scheduled_tokens = 16
    scheduler.add_request(req_a)
    step1 = scheduler.schedule()
    a_step1_blocks = list(scheduler.kv_cache_manager.get_block_ids(req_a.request_id)[0])
    step2 = scheduler.schedule()

    scheduler.finish_requests([req_a.request_id], RequestStatus.FINISHED_ABORTED)
    scheduler.max_num_scheduled_tokens = 48
    scheduler.add_request(req_b)
    step3 = scheduler.schedule()
    b_blocks = list(scheduler.kv_cache_manager.get_block_ids(req_b.request_id)[0])
    assert a_step1_blocks[0] in b_blocks

    out1 = create_model_runner_output([req_a], invalid_block_ids={a_step1_blocks[0]})
    out1.sampled_token_ids = [[]]
    scheduler.update_from_output(step1, out1)

    if async_load:
        assert req_b.status == RequestStatus.WAITING_FOR_REMOTE_KVS
        assert req_b.num_computed_tokens == 48
    else:
        assert req_b.status == RequestStatus.RUNNING
        assert all(_cached(scheduler, ([bid],)) for bid in b_blocks)
    out2 = create_model_runner_output([req_a])
    out2.sampled_token_ids = [[]]
    scheduler.update_from_output(step2, out2)
    if async_load:
        scheduler.update_from_output(
            step3, create_model_runner_output([], finished_recving={req_b.request_id})
        )
        step3 = scheduler.schedule()
        assert step3.scheduled_new_reqs[0].num_computed_tokens == 47
    scheduler.finish_requests([req_b.request_id], RequestStatus.FINISHED_ABORTED)
    scheduler.update_from_output(step3, create_model_runner_output([req_b]))
    scheduler.schedule()
    assert_scheduler_empty(scheduler)


@pytest.mark.parametrize("detach", ["abort", "preempt"])
@pytest.mark.parametrize("by_block", [False, True])
@pytest.mark.parametrize("policy", ["fail", "recompute"])
def test_detached_load_failure_recovers_sharer_and_ignores_reused_block(
    detach, by_block, policy
):
    """After a sync loader is aborted or preempted and its freed block is
    reused by an unrelated request, a true APC sharer must still be recovered
    under the loader's policy while the unrelated reuser stays untouched."""
    config = create_vllm_config(
        kv_role="kv_producer",
        kv_load_failure_policy="fail",
        max_num_batched_tokens=32,
    )
    config.scheduler_config.async_scheduling = True
    config.scheduler_config.async_scheduling_depth = 3
    config.scheduler_config.scheduler_reserve_full_isl = False
    # 5 blocks total: block 0 is null, 1..4 are usable.
    scheduler = create_scheduler(config, num_blocks=5)
    assert not scheduler.defer_block_free
    scheduler.connector = connector = create_mock_connector()
    connector.take_events.return_value = ()
    connector.request_finished.return_value = (False, None)
    connector.get_kv_load_failure_policy.return_value = policy

    loader = create_request(num_tokens=48, common_prefix_len=16)
    sharer = create_request(num_tokens=32, common_prefix_len=16)
    unrelated = create_request(num_tokens=16)
    matches = {loader.request_id: (16, False)}
    connector.get_num_new_matched_tokens.side_effect = lambda req, _: matches.pop(
        req.request_id, (0, False)
    )

    # Step 1 (budget 16 for chunk 1): loader loads [1] and computes [2].
    scheduler.max_num_scheduled_tokens = 16
    scheduler.add_request(loader)
    step1 = scheduler.schedule()
    loader_s1 = list(scheduler.kv_cache_manager.get_block_ids(loader.request_id)[0])

    # Step 2 (budget 32): loader computes chunk 2 [3]; sharer hits [1] and computes [4].
    scheduler.max_num_scheduled_tokens = 32
    scheduler.add_request(sharer)
    step2 = scheduler.schedule()
    loader_s2 = list(scheduler.kv_cache_manager.get_block_ids(loader.request_id)[0])
    sharer_blks = list(scheduler.kv_cache_manager.get_block_ids(sharer.request_id)[0])
    assert len(loader_s2) == 3
    assert sharer_blks[0] == loader_s1[0]

    if detach == "abort":
        scheduler.finish_requests([loader.request_id], RequestStatus.FINISHED_ABORTED)
    else:
        scheduler.running.remove(loader)
        scheduler._preempt_request(loader, time.monotonic())

    # Step 3: unrelated request reuses one of loader's freed blocks.
    scheduler.add_request(unrelated)
    step3 = scheduler.schedule()
    assert unrelated.request_id in step3.num_scheduled_tokens
    unrelated_blks = list(
        scheduler.kv_cache_manager.get_block_ids(unrelated.request_id)[0]
    )
    assert set(unrelated_blks) & set(loader_s2[1:])

    failure = (
        {"invalid_block_ids": {loader_s1[0]}}
        if by_block
        else {"failed_sync_recving": {loader.request_id}}
    )
    out1 = create_model_runner_output([loader], **failure)
    out1.sampled_token_ids[0] = []
    scheduler.update_from_output(step1, out1)

    expected = (
        RequestStatus.PREEMPTED
        if policy == "recompute"
        else RequestStatus.FINISHED_ERROR
    )
    assert sharer.status == expected
    if detach == "preempt":
        assert loader.status == expected
    assert unrelated.status == RequestStatus.RUNNING
    assert _cached(scheduler, (unrelated_blks,))
    assert not _cached(scheduler, ([loader_s1[0]],))
    for step, reqs in ((step2, [loader, sharer]), (step3, [sharer, unrelated])):
        scheduler.update_from_output(step, create_model_runner_output(reqs))
    for req in (loader, sharer, unrelated):
        if not req.is_finished():
            scheduler.finish_requests([req.request_id], RequestStatus.FINISHED_ABORTED)
    scheduler.schedule()
    assert_scheduler_empty(scheduler)


@pytest.mark.parametrize("invalid_policy", ["retry", "FAIL", False])
@pytest.mark.parametrize("load_async", [False, True])
@pytest.mark.parametrize("local_prefix", [0, 32])
def test_invalid_kv_load_failure_policy_raises(
    invalid_policy, load_async, local_prefix
):
    scheduler = create_scheduler(create_vllm_config(kv_load_failure_policy="fail"))
    scheduler.connector = create_mock_connector()
    scheduler.connector.take_events.return_value = ()
    scheduler.connector.request_finished.return_value = (False, None)
    if local_prefix:
        seed = create_request(
            num_tokens=local_prefix + 1, common_prefix_len=local_prefix
        )
        scheduler.connector.get_num_new_matched_tokens.return_value = (0, False)
        scheduler.add_request(seed)
        step = scheduler.schedule()
        scheduler.update_from_output(
            step, create_model_runner_output([seed], use_eos=True)
        )

    free_before = scheduler.kv_cache_manager.block_pool.get_num_free_blocks()
    request = create_request(num_tokens=96, common_prefix_len=96)
    scheduler.connector.get_num_new_matched_tokens.return_value = (
        48 if local_prefix else 64,
        load_async,
    )
    scheduler.connector.get_kv_load_failure_policy.return_value = invalid_policy
    scheduler.add_request(request)
    with pytest.raises(ValueError, match="invalid policy"):
        scheduler.schedule()

    # Rollback must leak no blocks and leave no uncomputed prefix cached.
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == free_before
    assert scheduler.kv_cache_manager.get_block_ids(request.request_id) == ([],)
    probe = create_request(num_tokens=96, common_prefix_len=96)
    assert scheduler.kv_cache_manager.get_computed_blocks(probe)[1] == local_prefix

    # Fixing the connector lets the still-waiting request schedule cleanly.
    scheduler.connector.get_kv_load_failure_policy.return_value = "recompute"
    retry_step = scheduler.schedule()
    expected_status = (
        RequestStatus.WAITING_FOR_REMOTE_KVS if load_async else RequestStatus.RUNNING
    )
    assert request.status == expected_status
    scheduler.finish_requests([request.request_id], RequestStatus.FINISHED_ABORTED)
    if load_async:
        scheduler.update_from_output(
            scheduler.schedule(),
            create_model_runner_output([], finished_recving={request.request_id}),
        )
    else:
        scheduler.update_from_output(retry_step, create_model_runner_output([request]))
    scheduler.schedule()
    assert_scheduler_empty(scheduler)


def test_per_request_policy_lifecycle_cleanup():
    """Explicit policy overrides do not leak on abort or across resumable turns."""
    scheduler = create_scheduler(create_vllm_config(kv_load_failure_policy="fail"))
    scheduler.connector = create_mock_connector()
    scheduler.connector.take_events.return_value = ()
    scheduler.connector.request_finished.return_value = (False, None)
    scheduler.connector.get_kv_load_failure_policy.return_value = "recompute"

    # 1. Aborted sync load cleans up all scheduler state.
    req_abort = create_request(num_tokens=32)
    scheduler.connector.get_num_new_matched_tokens.return_value = (16, False)
    scheduler.add_request(req_abort)
    step = scheduler.schedule()
    scheduler.finish_requests([req_abort.request_id], RequestStatus.FINISHED_ABORTED)
    scheduler.update_from_output(step, create_model_runner_output([req_abort]))
    scheduler.schedule()
    assert_scheduler_empty(scheduler)

    # 2. Resumable turn transition drops Turn 1's external load override so
    # Turn 2 follows the engine-wide policy ("fail").
    req_stream = create_request(num_tokens=32)
    req_stream.resumable = True
    scheduler.connector.get_num_new_matched_tokens.return_value = (16, False)
    scheduler.add_request(req_stream)
    step = scheduler.schedule()
    scheduler.update_from_output(
        step, create_model_runner_output([req_stream], token_id=EOS_TOKEN_ID)
    )
    assert req_stream.status == RequestStatus.WAITING_FOR_STREAMING_REQ
    turn2_req = create_request(num_tokens=16)
    turn2_req.request_id = req_stream.request_id
    turn2_req.resumable = True
    scheduler.connector.get_num_new_matched_tokens.return_value = (0, False)
    scheduler.add_request(turn2_req)
    turn2_step = scheduler.schedule()
    turn2_block = scheduler.kv_cache_manager.get_block_ids(req_stream.request_id)[0][0]
    scheduler.update_from_output(
        turn2_step,
        create_model_runner_output([req_stream], invalid_block_ids={turn2_block}),
    )
    assert req_stream.status == RequestStatus.FINISHED_ERROR
    scheduler.schedule()
    assert_scheduler_empty(scheduler)


@pytest.mark.cpu_test
@pytest.mark.parametrize("bad_index", [None, 1, 2])
def test_async_retry_keeps_policy_only_for_surviving_external_kv(bad_index):
    """A later error on the local prefix uses the default once no load survives."""
    scheduler = create_scheduler(create_vllm_config(kv_load_failure_policy="fail"))
    scheduler.connector = connector = create_mock_connector()
    connector.take_events.return_value = ()
    connector.request_finished.return_value = (False, None)
    connector.get_kv_load_failure_policy.return_value = "recompute"
    connector.get_num_new_matched_tokens.side_effect = [
        (0, False),
        (32, True),
        (0, False),
    ]
    seed = create_request(num_tokens=32, common_prefix_len=16)
    scheduler.add_request(seed)
    scheduler.update_from_output(
        scheduler.schedule(), create_model_runner_output([seed], use_eos=True)
    )
    req = create_request(num_tokens=64, common_prefix_len=16)
    scheduler.add_request(req)
    step = scheduler.schedule()
    (blocks,) = scheduler.kv_cache_manager.get_block_ids(req.request_id)
    assert req.num_computed_tokens == 48
    ids = {req.request_id}
    scheduler.update_from_output(
        step,
        create_model_runner_output(
            [],
            finished_recving=ids,
            failed_recving=ids if bad_index is None else None,
            invalid_block_ids={blocks[bad_index]} if bad_index is not None else None,
        ),
    )
    retry = scheduler.schedule()
    local_block = retry.scheduled_new_reqs[0].block_ids[0][0]
    scheduler.update_from_output(
        retry, create_model_runner_output([req], invalid_block_ids={local_block})
    )
    assert req.status == (
        RequestStatus.PREEMPTED if bad_index == 2 else RequestStatus.FINISHED_ERROR
    )
    if not req.is_finished():
        scheduler.finish_requests(req.request_id, RequestStatus.FINISHED_ABORTED)
    scheduler.schedule()
    assert_scheduler_empty(scheduler)


@pytest.mark.cpu_test
def test_inflight_sync_loads_cover_current_and_earlier_steps():
    config = create_vllm_config()
    config.scheduler_config.async_scheduling = True
    scheduler = create_scheduler(config)
    scheduler.connector = connector = create_mock_connector()
    connector.take_events.return_value = ()
    connector.get_num_new_matched_tokens.return_value = (16, False)
    flags = []

    def record_loads(step):
        flags.append(step.kv_connector_block_state.has_inflight_sync_kv_loads)

    connector.build_connector_meta.side_effect = record_loads
    request = create_request(num_tokens=32)
    scheduler.add_request(request)
    first = scheduler.schedule()
    scheduler.schedule()
    scheduler.update_from_output(first, create_model_runner_output([request]))
    scheduler.schedule()
    assert flags == [True, True, False]


def test_out_of_order_sync_load_output_raises():
    """Processing steps with synchronous KV loads out of FIFO order must fail
    explicitly instead of stalling the sync-load queue."""
    config = create_vllm_config(kv_load_failure_policy="fail")
    config.scheduler_config.async_scheduling = True
    config.scheduler_config.async_scheduling_depth = 2
    scheduler = create_scheduler(config)
    scheduler.connector = create_mock_connector()
    scheduler.connector.take_events.return_value = ()
    scheduler.connector.request_finished.return_value = (False, None)
    scheduler.connector.get_num_new_matched_tokens.return_value = (16, False)

    req1 = create_request(num_tokens=32)
    req2 = create_request(num_tokens=32)
    scheduler.add_request(req1)
    step1 = scheduler.schedule()
    scheduler.add_request(req2)
    step2 = scheduler.schedule()

    with pytest.raises(RuntimeError, match="FIFO order"):
        scheduler.update_from_output(step2, create_model_runner_output([req1, req2]))

    # Processing in FIFO order still retires both sync loads cleanly.
    scheduler.update_from_output(step1, create_model_runner_output([req1]))
    scheduler.update_from_output(
        step2,
        create_model_runner_output([req1, req2], failed_sync_recving={req2.request_id}),
    )
    assert req2.status == RequestStatus.FINISHED_ERROR
    scheduler.finish_requests([req1.request_id], RequestStatus.FINISHED_ABORTED)
    scheduler.schedule()
    assert_scheduler_empty(scheduler)


def test_async_kv_checksum_and_defer_async_loads_honor_policy():
    """Both defer_async_loads and kv_checksum verification failures follow the
    per-request failure policy."""
    config = create_vllm_config(kv_load_failure_policy="fail")
    config.scheduler_config.async_scheduling = True
    scheduler = create_scheduler(config)
    scheduler.connector = create_mock_connector()
    scheduler.connector.take_events.return_value = ()
    scheduler.connector.request_finished.return_value = (False, None)
    scheduler.defer_async_loads = True

    req_fail = create_request(num_tokens=32)
    req_retry = create_request(num_tokens=32)
    # Seed an in-flight step so sched_step_seq > processed_step_seq defers loads.
    anchor = create_request(num_tokens=32)
    matches = {
        anchor.request_id: (0, False),
        req_fail.request_id: (16, True),
        req_retry.request_id: (16, True),
    }
    policies = {req_fail.request_id: "fail", req_retry.request_id: "recompute"}
    scheduler.connector.get_num_new_matched_tokens.side_effect = lambda req, _: (
        matches.pop(req.request_id, (0, False))
    )
    scheduler.connector.get_kv_load_failure_policy.side_effect = lambda req, _: (
        policies.get(req.request_id)
    )

    scheduler.add_request(anchor)
    step1 = scheduler.schedule()

    scheduler.add_request(req_fail)
    scheduler.add_request(req_retry)
    step2 = scheduler.schedule()
    assert req_fail.request_id in scheduler.deferred_loads
    assert req_retry.request_id in scheduler.deferred_loads

    # Simulate kv_checksum flagging both loads as failed during update_from_output.
    checksum_mock = Mock()
    checksum_mock.update_from_output.side_effect = lambda out: (
        out.failed_recving.update(out.finished_recving or ())
    )
    scheduler.kv_checksum = checksum_mock

    scheduler.update_from_output(step1, create_model_runner_output([anchor]))
    ids = {req_fail.request_id, req_retry.request_id}
    scheduler.update_from_output(
        step2,
        create_model_runner_output([anchor], finished_recving=ids),
    )
    assert req_fail.status == RequestStatus.FINISHED_ERROR
    assert req_retry.request_id in scheduler.failed_recving_kv_req_ids


class _HMAMockConnector(Mock, SupportsHMA):
    def get_kv_load_failure_policy(self, request, end_token):
        return None

    def request_finished_all_groups(self, request, block_ids):
        return False, None


def _multi_group_sync_load_scheduler(policy: str, *requests: Request) -> Scheduler:
    """Two KV cache groups (full + sliding window); the first request loads
    all but its last block synchronously."""
    scheduler = create_scheduler(
        create_vllm_config(kv_load_failure_policy=policy),
        kv_cache_config=make_kv_cache_config(block_size=16, swa_enabled=True),
    )
    for request in requests:
        scheduler.add_request(request=request)
    scheduler.connector = _HMAMockConnector()
    scheduler.connector.get_external_cache_hit_sources.side_effect = (
        create_mock_connector().get_external_cache_hit_sources.side_effect
    )
    scheduler.connector.get_num_new_matched_tokens.side_effect = (
        _make_get_num_new_matched_tokens(
            {requests[0].request_id: requests[0].num_tokens - 16}, async_load=False
        )
    )
    scheduler.connector.request_finished.return_value = (False, None)
    scheduler.connector.take_events.return_value = ()
    return scheduler


def _cached(scheduler: Scheduler, block_ids: tuple[list[int], ...]) -> bool:
    managers = scheduler.kv_cache_manager.coordinator.single_type_managers
    return any(
        managers[group].block_pool.blocks[block_id].block_hash is not None
        for group, ids in enumerate(block_ids)
        for block_id in ids
    )


@pytest.mark.parametrize("policy", ["recompute", "fail"])
def test_multi_group_sync_load_failure_is_request_level(policy: str):
    """A failed synchronous load under several KV cache groups is recovered
    per request: the loaded blocks leave the prefix cache, and the request is
    recomputed from scratch or failed; other requests are unaffected."""
    failed, other = create_request(num_tokens=64), create_request(num_tokens=64)
    scheduler = _multi_group_sync_load_scheduler(policy, failed, other)

    scheduler_output = scheduler.schedule()
    loaded = scheduler.kv_cache_manager.get_block_ids(failed.request_id)
    assert _cached(scheduler, loaded)

    scheduler.update_from_output(
        scheduler_output,
        create_model_runner_output(
            [failed, other],
            failed_sync_recving={failed.request_id},
            use_eos=True,
        ),
    )

    assert other.status == RequestStatus.FINISHED_STOPPED
    assert not _cached(scheduler, loaded)
    assert scheduler.running == []
    if policy == "recompute":
        assert failed.status == RequestStatus.PREEMPTED
        assert failed.num_computed_tokens == 0
        assert failed.num_output_tokens == 0
        assert scheduler.waiting.peek_request() is failed
    else:
        assert failed.status == RequestStatus.FINISHED_ERROR


@pytest.mark.parametrize("policy", ["recompute", "fail"])
def test_multi_group_sync_load_failure_recovers_sharing_requests(policy: str):
    """A request that already reuses blocks of the failed load is recomputed
    too, since those blocks hold incomplete KV. The blocks it computed over
    them leave the prefix cache as well, or a later request hits them once the
    shared prefix has been recomputed."""
    failed = create_request(num_tokens=64, common_prefix_len=48)
    sharing = create_request(num_tokens=96, common_prefix_len=48)
    scheduler = _multi_group_sync_load_scheduler(policy, failed, sharing)

    scheduler_output = scheduler.schedule()
    failed_blocks = scheduler.kv_cache_manager.get_block_ids(failed.request_id)
    sharing_blocks = scheduler.kv_cache_manager.get_block_ids(sharing.request_id)
    assert sharing_blocks[0][:3] == failed_blocks[0][:3]
    own_blocks = tuple(ids[3:] for ids in sharing_blocks)
    assert _cached(scheduler, own_blocks)

    scheduler.update_from_output(
        scheduler_output,
        create_model_runner_output(
            [failed, sharing], failed_sync_recving={failed.request_id}
        ),
    )

    assert not _cached(scheduler, sharing_blocks)
    assert scheduler.running == []
    expected = (
        RequestStatus.PREEMPTED
        if policy == "recompute"
        else RequestStatus.FINISHED_ERROR
    )
    assert failed.status == sharing.status == expected


@pytest.mark.parametrize("policy", ["recompute", "fail"])
def test_sync_load_failure_evicts_blocks_of_the_step_in_flight(policy: str):
    """Under async scheduling the request's next prefill chunk is scheduled,
    and its blocks cached, before the failed load is reported. Those blocks
    were computed over the failed load and must leave the prefix cache too."""
    vllm_config = create_vllm_config(
        kv_load_failure_policy=policy, max_num_batched_tokens=32
    )
    vllm_config.scheduler_config.async_scheduling = True
    scheduler = create_scheduler(vllm_config)
    block_size = scheduler.block_size
    request = create_request(num_tokens=8 * block_size)
    scheduler.add_request(request)
    scheduler.connector = create_mock_connector()
    scheduler.connector.get_num_new_matched_tokens.side_effect = (
        _make_get_num_new_matched_tokens(
            {request.request_id: 2 * block_size}, async_load=False
        )
    )
    scheduler.connector.request_finished.return_value = (False, None)
    scheduler.connector.take_events.return_value = ()

    load_step = scheduler.schedule()
    loaded = scheduler.kv_cache_manager.get_block_ids(request.request_id)
    scheduler.schedule()
    (block_ids,) = scheduler.kv_cache_manager.get_block_ids(request.request_id)
    later = ([block_id for block_id in block_ids if block_id not in loaded[0]],)
    assert _cached(scheduler, later)

    scheduler.update_from_output(
        load_step,
        create_model_runner_output([request], failed_sync_recving={request.request_id}),
    )

    assert not _cached(scheduler, (block_ids,))


def test_failed_sync_recving_ignores_requests_without_a_sync_load():
    failed, other = create_request(num_tokens=64), create_request(num_tokens=64)
    scheduler = _multi_group_sync_load_scheduler("recompute", failed, other)

    scheduler_output = scheduler.schedule()
    scheduler.update_from_output(
        scheduler_output,
        create_model_runner_output(
            [failed, other], failed_sync_recving={other.request_id}
        ),
    )

    assert failed.status == RequestStatus.RUNNING
    assert other.status == RequestStatus.RUNNING


def test_failed_sync_recving_ignores_a_load_whose_output_was_processed():
    """A load's record is retired with the output of the step that loaded it,
    so a later report cannot take the request's newer blocks for bad ones."""
    failed, other = create_request(num_tokens=64), create_request(num_tokens=64)
    scheduler = _multi_group_sync_load_scheduler("recompute", failed, other)

    load_step = scheduler.schedule()
    scheduler.update_from_output(load_step, create_model_runner_output([failed, other]))
    next_step = scheduler.schedule()
    scheduler.update_from_output(
        next_step,
        create_model_runner_output(
            [failed, other], failed_sync_recving={failed.request_id}
        ),
    )

    assert failed.status == RequestStatus.RUNNING


@pytest.mark.parametrize("policy", ["recompute", "fail"])
@pytest.mark.parametrize(
    "overrides", [(None, None), ("recompute", "fail"), ("fail", "recompute")]
)
def test_sync_load_failure_recovers_a_sharer_waiting_for_remote_kv(policy, overrides):
    """A request that took the failed load's blocks as its prefix while it waits
    for its own async load holds bad KV too."""
    vllm_config = create_vllm_config(kv_load_failure_policy=policy)
    vllm_config.scheduler_config.async_scheduling = True
    scheduler = create_scheduler(vllm_config)
    block_size = scheduler.block_size
    loader = create_request(num_tokens=4 * block_size, common_prefix_len=3 * block_size)
    sharer = create_request(num_tokens=5 * block_size, common_prefix_len=3 * block_size)
    matches = {
        loader.request_id: (3 * block_size, False),
        sharer.request_id: (block_size, True),
    }
    scheduler.connector = create_mock_connector()
    scheduler.connector.get_kv_load_failure_policy.side_effect = overrides
    scheduler.connector.get_num_new_matched_tokens.side_effect = lambda request, _: (
        matches.pop(request.request_id, (0, False))
    )
    scheduler.connector.get_loaded_kv_cache_group_ids.return_value = (0,)
    scheduler.connector.request_finished.return_value = (False, None)
    scheduler.connector.take_events.return_value = ()

    scheduler.add_request(loader)
    load_step = scheduler.schedule()
    scheduler.add_request(sharer)
    scheduler.schedule()
    assert sharer.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert sharer.num_computed_tokens == 4 * block_size

    scheduler.update_from_output(
        load_step,
        create_model_runner_output([loader], failed_sync_recving={loader.request_id}),
    )

    if (overrides[1] or policy) == "recompute":
        assert sharer.request_id in scheduler.failed_recving_kv_req_ids
        assert sharer.num_computed_tokens == 0
    else:
        assert sharer.status == RequestStatus.FINISHED_ERROR


@pytest.mark.parametrize("policy", ["recompute", "fail"])
def test_sync_load_failure_of_a_request_preempted_before_its_output(policy: str):
    """Under async scheduling the next schedule() can preempt a request before
    the output reporting its failed load arrives. Its blocks must still leave
    the prefix cache, and its in-flight output must not be delivered."""
    failed, other = create_request(num_tokens=64), create_request(num_tokens=64)
    scheduler = _multi_group_sync_load_scheduler(policy, failed, other)

    scheduler_output = scheduler.schedule()
    loaded = scheduler.kv_cache_manager.get_block_ids(failed.request_id)
    scheduler.running.remove(failed)
    scheduler._preempt_request(failed, time.monotonic())
    assert _cached(scheduler, loaded)

    scheduler.update_from_output(
        scheduler_output,
        create_model_runner_output(
            [failed, other], failed_sync_recving={failed.request_id}
        ),
    )

    assert not _cached(scheduler, loaded)
    assert other.status == RequestStatus.RUNNING
    if policy == "recompute":
        assert failed.status == RequestStatus.PREEMPTED
        assert failed.num_output_tokens == 0
    else:
        assert failed.status == RequestStatus.FINISHED_ERROR


@pytest.mark.parametrize("policy", ["recompute", "fail"])
def test_sync_load_failure_reported_through_both_channels(policy: str):
    """A connector may report a failed load as a request and as blocks in the
    same step; the request is restarted or failed once."""
    scheduler = create_scheduler(create_vllm_config(kv_load_failure_policy=policy))
    block_size = scheduler.block_size
    failed = create_request(num_tokens=4 * block_size)
    other = create_request(num_tokens=4 * block_size)
    scheduler.add_request(failed)
    scheduler.add_request(other)
    scheduler.connector = create_mock_connector()
    scheduler.connector.get_num_new_matched_tokens.side_effect = (
        _make_get_num_new_matched_tokens(
            {failed.request_id: 2 * block_size}, async_load=False
        )
    )
    scheduler.connector.request_finished.return_value = (False, None)
    scheduler.connector.take_events.return_value = ()

    scheduler_output = scheduler.schedule()
    (block_ids,) = scheduler.kv_cache_manager.get_block_ids(failed.request_id)
    scheduler.update_from_output(
        scheduler_output,
        create_model_runner_output(
            [failed, other],
            failed_sync_recving={failed.request_id},
            invalid_block_ids={block_ids[1]},
        ),
    )

    assert other.status == RequestStatus.RUNNING
    if policy == "recompute":
        assert failed.status == RequestStatus.PREEMPTED
        assert failed.num_preemptions == 1
        assert scheduler.schedule().preempted_req_ids == {failed.request_id}
    else:
        assert failed.status == RequestStatus.FINISHED_ERROR


def test_restarted_request_ignores_the_report_of_its_older_load():
    """With more than two steps in flight, a request can be restarted for
    sharing another request's failed load, and resume, before the report of
    its own earlier load arrives. Its new blocks were computed after the
    restart, so that report must not restart it again."""
    vllm_config = create_vllm_config(
        kv_load_failure_policy="recompute", max_num_batched_tokens=256
    )
    vllm_config.scheduler_config.async_scheduling = True
    scheduler = create_scheduler(vllm_config)
    block_size = scheduler.block_size
    owner = create_request(num_tokens=4 * block_size, common_prefix_len=2 * block_size)
    sharer = create_request(num_tokens=6 * block_size, common_prefix_len=2 * block_size)
    scheduler.connector = create_mock_connector()
    scheduler.connector.get_num_new_matched_tokens.side_effect = (
        _make_get_num_new_matched_tokens(
            {owner.request_id: 2 * block_size, sharer.request_id: 2 * block_size},
            async_load=False,
        )
    )
    scheduler.connector.request_finished.return_value = (False, None)
    scheduler.connector.take_events.return_value = ()

    scheduler.add_request(owner)
    owner_load_step = scheduler.schedule()
    # The sharer hits the owner's loaded blocks and loads two more.
    scheduler.add_request(sharer)
    sharer_load_step = scheduler.schedule()
    (sharer_new,) = sharer_load_step.scheduled_new_reqs
    assert sharer_new.num_computed_tokens == 4 * block_size
    scheduler.schedule()

    scheduler.update_from_output(
        owner_load_step,
        create_model_runner_output([owner], failed_sync_recving={owner.request_id}),
    )
    assert owner.status == sharer.status == RequestStatus.PREEMPTED
    scheduler.schedule()
    assert owner.status == sharer.status == RequestStatus.RUNNING

    scheduler.update_from_output(
        sharer_load_step,
        create_model_runner_output(
            [owner, sharer], failed_sync_recving={sharer.request_id}
        ),
    )

    assert sharer.status == RequestStatus.RUNNING
    assert sharer.num_preemptions == 1
    assert not sharer.output_token_ids


@pytest.mark.parametrize(("dcp", "expected"), [(1, ([3], [9])), (2, ([2, 3], [9]))])
def test_sync_load_bad_blocks_skip_earlier_recurrent_state_checkpoints(dcp, expected):
    """A recurrent-state block before the load start is a prefix-cache
    checkpoint the load did not write, so it is not reported as bad. Blocks are
    indexed by each manager's block size, which DCP scales for attention."""

    def block(block_id: int) -> KVCacheBlock:
        return KVCacheBlock(block_id)

    manager = SimpleNamespace(
        coordinator=SimpleNamespace(
            single_type_managers=[
                SimpleNamespace(block_size=16 * dcp),
                SimpleNamespace(block_size=16),
            ]
        ),
        get_blocks=lambda _: SimpleNamespace(
            blocks=([block(1), block(2), block(3)], [block(7), block(8), block(9)])
        ),
    )

    assert KVCacheManager.get_block_ids_from_token(manager, "req", 32) == expected


@dataclass
class LostKVConnectorMetadata(ExampleConnectorMetadata):
    # Request of each load in `requests`, in order.
    load_req_ids: list[str] = field(default_factory=list)


class LostKVConnector(ExampleConnector):
    """Reports a load whose stored KV is gone: its blocks, or the request
    itself with `report_requests` in the extra config."""

    def build_connector_meta(self, scheduler_output):
        load_req_ids = [
            new_req.req_id
            for new_req in scheduler_output.scheduled_new_reqs
            if new_req.req_id in self._requests_need_load
        ]
        metadata = super().build_connector_meta(scheduler_output)
        assert isinstance(metadata, ExampleConnectorMetadata)
        return LostKVConnectorMetadata(metadata.requests, load_req_ids)

    def start_load_kv(self, forward_context, **kwargs):
        metadata = self._get_connector_metadata()
        assert isinstance(metadata, LostKVConnectorMetadata)
        self._lost_block_ids: set[int] = set()
        self._lost_req_ids: set[str] = set()
        loads = [r for r in metadata.requests if not r.is_store]
        for req_id, request in zip(metadata.load_req_ids, loads, strict=True):
            if os.listdir(
                self._generate_foldername_debug(request.token_ids, request.mm_hashes)
            ):
                continue
            metadata.requests.remove(request)
            if self._kv_transfer_config.get_from_extra_config("report_requests", False):
                self._lost_req_ids.add(req_id)
            else:
                block_ids = (
                    request.slot_mapping[:: self._block_size] // self._block_size
                )
                self._lost_block_ids.update(block_ids.tolist())
            Path(self._storage_path, "load_failed").touch()
        super().start_load_kv(forward_context, **kwargs)

    def get_block_ids_with_load_errors(self) -> set[int]:
        return self._lost_block_ids

    def get_transfer_results(self, finished_req_ids):
        results = super().get_transfer_results(finished_req_ids)
        results.failed_sync_recving = self._lost_req_ids
        return results


@pytest.mark.timeout(300)
@pytest.mark.parametrize("async_scheduling", [True, False])
@pytest.mark.parametrize("report_requests", [False, True])
def test_recompute_after_failed_sync_load_matches_cold_run(
    vllm_runner, tmp_path, async_scheduling, report_requests
):
    """A synchronous load fills blocks of a request that is already running.
    When it fails, `recompute` must generate what the cold run generated,
    whether the connector reports the failed blocks or the failed request."""
    prompt = TokensPrompt(prompt_token_ids=[100 + i * 37 % 5000 for i in range(135)])
    params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
    with vllm_runner(
        "facebook/opt-125m",
        enforce_eager=True,
        async_scheduling=async_scheduling,
        kv_transfer_config=KVTransferConfig(
            kv_connector="LostKVConnector",
            kv_connector_module_path=__name__,
            kv_role="kv_both",
            kv_connector_extra_config={
                "shared_storage_path": str(tmp_path),
                "report_requests": report_requests,
            },
            kv_load_failure_policy="recompute",
        ),
        gpu_memory_utilization=0.5,
        max_model_len=256,
        block_size=16,
    ) as runner:
        llm = runner.llm
        computed = llm.generate(prompt, params, use_tqdm=False)
        stored = list(tmp_path.glob("*/*.safetensors"))
        assert stored, "the prompt was not stored"
        for path in stored:
            path.unlink()
        assert llm.reset_prefix_cache()

        recovered = llm.generate(prompt, params, use_tqdm=False)

        assert (tmp_path / "load_failed").exists(), "no load was attempted"
        assert recovered[0].outputs[0].token_ids == computed[0].outputs[0].token_ids
