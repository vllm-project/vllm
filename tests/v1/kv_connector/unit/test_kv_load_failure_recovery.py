# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector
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


@pytest.mark.cpu_test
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

    assert len(scheduler.running) == 1
    assert scheduler.running[0].request_id == request2.request_id
    assert scheduler.running[0].num_computed_tokens == (
        min(invalid_block_idxs) * scheduler.block_size
    )
    assert scheduler.connector.get_num_new_matched_tokens.call_count == 3
    assert scheduler.connector.request_finished.call_count == 2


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

    # req_id -> num_computed_tokens
    # all the common prefix blocks will be computed by request1
    expected_computed_tokens = {
        request1.request_id: min(invalid_block_idxs) * scheduler.block_size,
        request2.request_id: common_prefix_len,
    }

    assert len(scheduler.running) == 2
    for request in scheduler.running:
        assert (
            request.num_computed_tokens == expected_computed_tokens[request.request_id]
        )
    assert scheduler.connector.get_num_new_matched_tokens.call_count == 2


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
        scheduler._handle_invalid_blocks({1}, {})


@pytest.mark.parametrize("policy", ["fail", "recompute"])
@pytest.mark.parametrize("async_scheduling", [False, True])
@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.cpu_test
def test_sync_hybrid_failure_restarts_without_exposing_unconfirmed_kv(
    policy, async_scheduling, hybrid
):
    config = create_vllm_config(
        kv_load_failure_policy=policy, max_num_batched_tokens=128
    )
    config.scheduler_config.async_scheduling = async_scheduling
    scheduler = create_scheduler(
        config, kv_cache_config=make_kv_cache_config(16, swa_enabled=hybrid)
    )
    seed = create_request(num_tokens=32, common_prefix_len=16)
    scheduler.kv_cache_manager.allocate_slots(seed, 16)
    scheduler.kv_cache_manager.free(seed)
    failed = create_request(num_tokens=64, common_prefix_len=48)
    healthy = create_request(num_tokens=64, common_prefix_len=48)
    scheduler.connector = create_mock_connector(type(scheduler.connector))
    scheduler.connector.supports_shared_sync_kv_loads.return_value = False
    scheduler.connector.get_loaded_kv_cache_group_ids.return_value = (
        (0, 1) if hybrid else (0,)
    )
    scheduler.connector.get_num_new_matched_tokens.side_effect = lambda request, _: (
        32 if request is failed and request.num_preemptions == 0 else 0,
        False,
    )
    scheduler.connector.request_finished.return_value = (False, None)
    scheduler.connector.request_finished_all_groups.return_value = (False, None)
    scheduler.connector.take_events.return_value = ()
    scheduler.add_request(failed)
    scheduler.add_request(healthy)
    plan = scheduler.schedule()
    admitted = {r.req_id: r for r in plan.scheduled_new_reqs}
    # Both requests can use the valid local prefix, but neither can borrow
    # the other's unconfirmed external load in the same scheduler batch.
    assert admitted[failed.request_id].num_computed_tokens == 48
    assert admitted[healthy.request_id].num_computed_tokens == 16
    in_flight = scheduler.schedule() if async_scheduling else None
    output = KVOutputAggregator(2).aggregate(
        [
            create_model_runner_output([failed, healthy], token_id=7),
            create_model_runner_output(
                [failed, healthy], failed_recving={failed.request_id}, token_id=7
            ),
        ]
    )
    assert output is not None
    scheduler.update_from_output(plan, output)
    assert not failed.output_token_ids
    assert list(healthy.output_token_ids) == [7]
    if policy == "fail":
        assert failed.status == RequestStatus.FINISHED_ERROR
        return
    assert failed.status == RequestStatus.PREEMPTED
    assert failed.num_computed_tokens == 0
    assert scheduler.kv_cache_manager.prefix_cache_lookup_enabled(failed)
    assert failed.skip_reading_external_kv
    barrier = scheduler.schedule()
    assert barrier.preempted_req_ids is not None
    assert failed.request_id in barrier.preempted_req_ids
    assert failed.request_id not in barrier.num_scheduled_tokens
    if in_flight is not None:
        scheduler.update_from_output(
            in_flight, create_model_runner_output([failed, healthy], token_id=8)
        )
        assert not failed.output_token_ids
    retry = scheduler.schedule()
    restarted = next(
        r for r in retry.scheduled_new_reqs if r.req_id == failed.request_id
    )
    # The healthy request published a valid copy of the common prefix.
    assert restarted.num_computed_tokens >= 32


@pytest.mark.parametrize("policy", ["fail", "recompute"])
@pytest.mark.parametrize("child_engine_id", [None, "child-engine"])
@pytest.mark.parametrize("override", [False, True])
def test_multi_connector_failure_policy_defaults_preserve_overrides(
    policy, child_engine_id, override
):
    config = create_vllm_config(kv_load_failure_policy=policy)
    parent = config.kv_transfer_config
    assert parent is not None
    parent.kv_connector = "MultiConnector"
    parent.engine_id = "parent-engine"
    child = {"kv_connector": "ExampleConnector", "kv_role": "kv_both"}
    if child_engine_id is not None:
        child["engine_id"] = child_engine_id
    expected_policy = policy
    if override:
        expected_policy = "recompute" if policy == "fail" else "fail"
        child["kv_load_failure_policy"] = expected_policy
    parent.kv_connector_extra_config = {"connectors": [child]}
    [(connector_class, child_config)] = (
        MultiConnector._get_connector_classes_and_configs(config)
    )
    assert connector_class.__name__ == "ExampleConnector"
    transfer_config = child_config.kv_transfer_config
    assert transfer_config is not None
    assert transfer_config.kv_load_failure_policy == expected_policy
    assert transfer_config.engine_id == (child_engine_id or parent.engine_id)
    assert config.kv_transfer_config is parent


@pytest.mark.cpu_test
def test_block_failure_publishes_protected_blocks_after_recompute_only_step():
    scheduler = create_scheduler(
        create_vllm_config(
            kv_load_failure_policy="recompute", max_num_batched_tokens=128
        )
    )
    request = create_request(num_tokens=64, common_prefix_len=48)
    probe = create_request(num_tokens=64, common_prefix_len=48)
    scheduler.connector = create_mock_connector(type(scheduler.connector))
    scheduler.connector.supports_shared_sync_kv_loads.return_value = False
    scheduler.connector.get_num_new_matched_tokens.return_value = (32, False)
    scheduler.connector.take_events.return_value = ()
    scheduler.add_request(request)
    plan = scheduler.schedule()
    block_id = plan.scheduled_new_reqs[0].block_ids[0][0]
    scheduler.update_from_output(
        plan,
        create_model_runner_output([request], invalid_block_ids={block_id}),
    )
    assert not request.output_token_ids
    assert scheduler.kv_cache_manager.get_computed_blocks(probe)[1] == 0
    recompute = scheduler.schedule()
    assert not recompute.has_sync_kv_loads
    scheduler.update_from_output(
        recompute, create_model_runner_output([request], token_id=7)
    )
    assert list(request.output_token_ids) == [7]
    assert scheduler.kv_cache_manager.get_computed_blocks(probe)[1] >= 32


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.cpu_test
def test_successful_sync_hybrid_load_makes_prefix_reusable(hybrid):
    config = create_vllm_config(max_num_batched_tokens=128)
    scheduler = create_scheduler(
        config, kv_cache_config=make_kv_cache_config(16, swa_enabled=hybrid)
    )
    request = create_request(num_tokens=64, common_prefix_len=48)
    probe = create_request(num_tokens=64, common_prefix_len=48)
    scheduler.connector = create_mock_connector(type(scheduler.connector))
    scheduler.connector.supports_shared_sync_kv_loads.return_value = False
    scheduler.connector.get_loaded_kv_cache_group_ids.return_value = (
        (0, 1) if hybrid else (0,)
    )
    scheduler.connector.get_num_new_matched_tokens.return_value = (32, False)
    scheduler.connector.take_events.return_value = ()
    scheduler.add_request(request)
    plan = scheduler.schedule()
    assert scheduler.kv_cache_manager.get_computed_blocks(probe)[1] == 0
    scheduler.update_from_output(
        plan, create_model_runner_output([request], token_id=7)
    )
    assert scheduler.kv_cache_manager.get_computed_blocks(probe)[1] >= 32
