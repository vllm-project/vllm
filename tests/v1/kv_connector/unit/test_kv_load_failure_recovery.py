# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable

import pytest
import torch

from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import Request, RequestStatus

from .utils import (
    EOS_TOKEN_ID,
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
        return value, async_load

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


@pytest.mark.parametrize("policy", ["fail", "recompute"])
def test_prompt_embeds_of_loaded_tokens_sent_unless_recomputing(policy):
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
    scheduler.connector.get_num_new_matched_tokens.return_value = (
        2 * block_size,
        False,
    )

    (new_req,) = scheduler.schedule().scheduled_new_reqs

    offset = 2 * block_size if policy == "fail" else 0
    assert new_req.prompt_embeds_offset == offset
    assert new_req.prompt_embeds is not None and request.prompt_embeds is not None
    torch.testing.assert_close(new_req.prompt_embeds, request.prompt_embeds[offset:])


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
        scheduler._handle_invalid_blocks({1})


def test_sync_load_failure_drops_in_flight_steps():
    """With async scheduling, the step after a sync load is in flight when the
    load fails: it runs the loader's next token and a request that hits the
    loaded blocks as its prefix. Its tokens are dropped, and both requests
    recompute what they computed from the failed block."""
    vllm_config = create_vllm_config(kv_load_failure_policy="recompute")
    vllm_config.scheduler_config.async_scheduling = True
    scheduler = create_scheduler(vllm_config)
    loader = create_request(num_tokens=64, common_prefix_len=48, max_tokens=2)
    reader = create_request(num_tokens=80, common_prefix_len=48, max_tokens=2)
    scheduler.connector = create_mock_connector()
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
        first, create_model_runner_output([loader], invalid_block_ids={invalid_block})
    )
    assert len(scheduler.running) == 0
    assert list(scheduler.waiting) == [loader, reader]
    assert loader.status == RequestStatus.PREEMPTED
    assert reader.status == RequestStatus.PREEMPTED
    assert loader.num_computed_tokens == 0
    assert reader.num_computed_tokens == 0
    block_pool = scheduler.kv_cache_manager.block_pool
    assert block_pool.blocks[loader_blocks[0]].block_hash is not None
    assert block_pool.blocks[invalid_block].block_hash is None
    assert block_pool.blocks[loader_blocks[2]].block_hash is None

    for token_id in range(100, 110):
        reqs = [scheduler.requests[r] for r in output.num_scheduled_tokens]
        scheduler.update_from_output(
            output, create_model_runner_output(reqs, token_id=token_id)
        )
        output = scheduler.schedule()
        if token_id == 100:
            # loader resumes from the valid prefix before invalid_block (16) and
            # caches fresh blocks for [16..47] when scheduled, which reader hits (48).
            assert [r.num_computed_tokens for r in output.scheduled_new_reqs] == [
                16,
                48,
            ]
    # The tokens of the step that read the failed block are dropped.
    for request in (loader, reader):
        assert request.is_finished() and 100 not in request.output_token_ids


@pytest.mark.parametrize("policy", ["fail", "recompute"])
def test_sync_load_failure_handled_with_an_earlier_output(policy):
    """With async scheduling, a sync load's failure may be handled with the
    output of an earlier step, before the output of the step that loaded. The
    loader is still failed or preempted, and the token that step computed from
    the failed KV is not delivered."""
    vllm_config = create_vllm_config(kv_load_failure_policy=policy)
    vllm_config.scheduler_config.async_scheduling = True
    scheduler = create_scheduler(vllm_config)
    other = create_request(num_tokens=16, max_tokens=8)
    loader = create_request(num_tokens=64, max_tokens=8)
    scheduler.connector = create_mock_connector()
    scheduler.connector.get_num_new_matched_tokens.side_effect = (
        _make_get_num_new_matched_tokens({loader.request_id: 48}, False)
    )
    scheduler.connector.request_finished.return_value = (False, None)
    scheduler.connector.take_events.return_value = ()

    scheduler.add_request(other)
    first = scheduler.schedule()
    scheduler.add_request(loader)
    second = scheduler.schedule()
    [new_req] = second.scheduled_new_reqs
    assert new_req.num_computed_tokens == 48
    invalid_block = new_req.block_ids[0][1]

    engine_outputs = [
        scheduler.update_from_output(
            first,
            create_model_runner_output([other], invalid_block_ids={invalid_block}),
        ),
        scheduler.update_from_output(
            second, create_model_runner_output([other, loader], token_id=102)
        ),
    ]
    delivered = [
        token_id
        for step_outputs in engine_outputs
        for client_outputs in step_outputs.values()
        for output in client_outputs.outputs
        if output.request_id == loader.request_id
        for token_id in output.new_token_ids
    ]
    assert delivered == []
    assert loader.status == (
        RequestStatus.FINISHED_ERROR if policy == "fail" else RequestStatus.PREEMPTED
    )
