# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlConnectorWorkerMetadata,
)
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, KVConnectorOutput
from vllm.v1.request import FinishReason, RequestStatus

from .utils import (
    assert_scheduler_empty,
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
)

pytestmark = pytest.mark.cpu_test


def test_basic_lifecycle():
    """Test lifecycle of a Remote Decode request."""
    vllm_config = create_vllm_config()
    scheduler = create_scheduler(vllm_config)

    # 2 Full Blocks and 1 Half Block.
    BLOCK_SIZE = vllm_config.cache_config.block_size
    NUM_EXTERNAL_FULL_BLOCKS = 2
    NUM_TOKENS = int(BLOCK_SIZE * (NUM_EXTERNAL_FULL_BLOCKS + 0.5))

    request = create_request(
        request_id=1,
        block_size=BLOCK_SIZE,
        max_tokens=1,
        num_tokens=NUM_TOKENS,
        do_remote_decode=True,
    )

    scheduler.add_request(request)
    request_id = request.request_id

    # STEP (1): Prefill.
    # (1a): schedule()
    scheduler_output = scheduler.schedule()
    assert len(scheduler.requests) == 1
    assert len(scheduler.running) == 1
    assert len(scheduler_output.scheduled_new_reqs) == 1

    # (1b): execute_model()
    model_runner_output = create_model_runner_output(reqs=[request])

    # (1c): update_from_output()
    engine_core_outputs = scheduler.update_from_output(
        scheduler_output, model_runner_output
    )

    # Ensure the request is finished after 1 token.
    assert request.is_finished()
    assert request.status == RequestStatus.FINISHED_LENGTH_CAPPED
    output = engine_core_outputs[0].outputs[0]
    assert output.finish_reason == FinishReason.LENGTH
    assert output.kv_transfer_params is not None

    # Request freed in Scheduler and in Persistent Batch ...
    assert request_id in scheduler.finished_req_ids
    assert len(scheduler.running) == 0
    assert len(scheduler.waiting) == 0

    # ... but blocks should not be freed.
    assert len(scheduler.requests) == 1
    blocks = scheduler.kv_cache_manager.get_block_ids(request_id)[0]
    assert blocks
    assert all(
        scheduler.kv_cache_manager.get_block_ref_count(bid) == 1 for bid in blocks
    )

    # STEP (2): Send Finished to PB.
    # (2a): schedule() - pass finished request to PB.
    scheduler_output = scheduler.schedule()
    assert len(scheduler.requests) == 1
    assert len(scheduler.running) == 0
    assert len(scheduler_output.finished_req_ids) == 1
    assert request_id in scheduler_output.finished_req_ids
    assert len(scheduler_output.scheduled_new_reqs) == 0
    assert scheduler_output.scheduled_cached_reqs.num_reqs == 0
    assert len(scheduler.finished_req_ids) == 0

    # (2b): execute_model()
    model_runner_output = EMPTY_MODEL_RUNNER_OUTPUT

    # (2c): update_from_output()
    scheduler.update_from_output(scheduler_output, model_runner_output)

    # STEP (3): Finished sending.
    # (3a): schedule() - pass finished request to PB.
    scheduler_output = scheduler.schedule()
    assert len(scheduler.requests) == 1
    assert len(scheduler.running) == 0
    assert len(scheduler_output.finished_req_ids) == 0
    assert len(scheduler_output.scheduled_new_reqs) == 0
    assert scheduler_output.scheduled_cached_reqs.num_reqs == 0
    assert len(scheduler.finished_req_ids) == 0

    # (3b): execute_model()
    model_runner_output = copy.deepcopy(EMPTY_MODEL_RUNNER_OUTPUT)
    model_runner_output.kv_connector_output = KVConnectorOutput(
        finished_sending={request_id}
    )

    # (3c): update_from_output()
    scheduler.update_from_output(scheduler_output, model_runner_output)

    # Confirm we do not have any memory leaks after req lifecycle.
    assert_scheduler_empty(scheduler)


def test_short_prompt_lifecycle():
    """Test lifecycle of a Remote Decode request with short prompt."""
    vllm_config = create_vllm_config()
    scheduler = create_scheduler(vllm_config)

    # Not enough tokens for full block.
    BLOCK_SIZE = vllm_config.cache_config.block_size
    NUM_TOKENS = BLOCK_SIZE // 2
    request = create_request(
        request_id=1,
        block_size=BLOCK_SIZE,
        max_tokens=1,
        num_tokens=NUM_TOKENS,
        do_remote_decode=True,
    )

    scheduler.add_request(request)

    # STEP (1): Prefill.
    # (1a): schedule()
    scheduler_output = scheduler.schedule()
    assert len(scheduler.requests) == 1
    assert len(scheduler.running) == 1
    assert len(scheduler_output.scheduled_new_reqs) == 1

    # (1b): execute_model()
    model_runner_output = create_model_runner_output(reqs=[request])

    # (1c): update_from_output()
    # Even though tokens < block_size, there will be kv xfer for partial block.
    eco = scheduler.update_from_output(scheduler_output, model_runner_output)
    kv_transfer_params = eco[0].outputs[0].kv_transfer_params
    assert kv_transfer_params is not None

    assert len(kv_transfer_params["remote_block_ids"]) == 1

    # Confirm we do not have any memory leaks after req lifecycle.
    # We need to mark sending finish to clear data for persistent batch.
    scheduler_output = scheduler.schedule()
    # Use create_model_runner_output to pass kv_connector_output along
    model_runner_output = create_model_runner_output(
        reqs=[request], finished_sending={request.request_id}
    )
    scheduler.update_from_output(scheduler_output, model_runner_output)
    assert_scheduler_empty(scheduler)


def test_prefix_cache_lifecycle():
    """Test that remote decode params still work with a prefix cache hit."""
    vllm_config = create_vllm_config()
    scheduler = create_scheduler(vllm_config)

    # Prime the KVCache.
    BLOCK_SIZE = vllm_config.cache_config.block_size
    NUM_EXTERNAL_FULL_BLOCKS = 3
    NUM_TOKENS = int(BLOCK_SIZE * (NUM_EXTERNAL_FULL_BLOCKS + 0.5))

    request_normal = create_request(
        request_id=1, block_size=BLOCK_SIZE, num_tokens=NUM_TOKENS
    )

    scheduler.add_request(request_normal)
    scheduler_output = scheduler.schedule()
    model_runner_output = create_model_runner_output(
        reqs=[request_normal], use_eos=True
    )
    scheduler.update_from_output(scheduler_output, model_runner_output)
    scheduler_output = scheduler.schedule()
    scheduler.update_from_output(scheduler_output, EMPTY_MODEL_RUNNER_OUTPUT)

    #####################
    # Actual Test: confirm we send all blocks.

    # Step (1): Send the KV Transfer.
    NUM_EXTERNAL_FULL_BLOCKS -= 1
    NUM_TOKENS = int(BLOCK_SIZE * (NUM_EXTERNAL_FULL_BLOCKS + 0.5))

    request_remote = create_request(
        request_id=1,
        block_size=BLOCK_SIZE,
        num_tokens=NUM_TOKENS,
        do_remote_decode=True,
    )

    scheduler.add_request(request_remote)
    scheduler_output = scheduler.schedule()
    model_runner_output = create_model_runner_output(reqs=[request_remote])
    eco = scheduler.update_from_output(scheduler_output, model_runner_output)
    kv_transfer_params = eco[0].outputs[0].kv_transfer_params
    assert kv_transfer_params is not None

    # Ensure we send all block ids, including the partial blocks,
    # even if there is a cache hit.
    # remote_block_ids is BlockIds (tuple of lists); sum block counts across groups.
    num_remote_blocks = sum(len(g) for g in kv_transfer_params["remote_block_ids"])
    assert num_remote_blocks == (NUM_EXTERNAL_FULL_BLOCKS + 1)

    # STEP (2): Ensure it is freed.
    scheduler_output = scheduler.schedule()
    model_runner_output = copy.deepcopy(EMPTY_MODEL_RUNNER_OUTPUT)
    model_runner_output.kv_connector_output = KVConnectorOutput(
        finished_sending={request_remote.request_id}
    )
    scheduler.update_from_output(scheduler_output, model_runner_output)
    assert_scheduler_empty(scheduler)


def test_abort_during_kv_transfer():
    """Test aborting request does not release blocks for remote decode."""
    vllm_config = create_vllm_config()
    scheduler = create_scheduler(vllm_config)

    # Prime the KVCache.
    BLOCK_SIZE = vllm_config.cache_config.block_size
    NUM_EXTERNAL_FULL_BLOCKS = 2
    NUM_TOKENS = int(BLOCK_SIZE * (NUM_EXTERNAL_FULL_BLOCKS + 0.5))

    request = create_request(
        request_id=1,
        block_size=BLOCK_SIZE,
        num_tokens=NUM_TOKENS,
        do_remote_decode=True,
    )

    scheduler.add_request(request)
    scheduler_output = scheduler.schedule()
    model_runner_output = create_model_runner_output(reqs=[request])
    scheduler.update_from_output(scheduler_output, model_runner_output)
    scheduler_output = scheduler.schedule()
    scheduler.update_from_output(scheduler_output, EMPTY_MODEL_RUNNER_OUTPUT)

    # Request removed from PB but blocks should not be freed.
    assert len(scheduler.requests) == 1

    # Abort the request, and check the blocks are still not freed
    scheduler.finish_requests([request.request_id], RequestStatus.FINISHED_ABORTED)
    assert len(scheduler.requests) == 1

    # Simulate a finished sending notification
    scheduler_output = scheduler.schedule()
    model_runner_output = copy.deepcopy(EMPTY_MODEL_RUNNER_OUTPUT)
    model_runner_output.kv_connector_output = KVConnectorOutput(
        finished_sending={request.request_id}
    )
    scheduler.update_from_output(scheduler_output, model_runner_output)
    assert_scheduler_empty(scheduler)


@pytest.mark.parametrize("kv_connector", ["NixlConnector", "NixlPushConnector"])
def test_blocks_held_for_remote_reads_are_reported(kv_connector):
    """The producer reports what its finished requests hold until their KV is
    sent. The prefix blocks that two of them share count once."""
    vllm_config = create_vllm_config(kv_connector=kv_connector, kv_role="kv_producer")
    scheduler = create_scheduler(vllm_config)
    block_size = vllm_config.cache_config.block_size
    requests = [
        create_request(
            request_id=i,
            block_size=block_size,
            num_tokens=3 * block_size,
            common_prefix_len=2 * block_size,
            do_remote_decode=True,
        )
        for i in (1, 2)
    ]
    for request in requests:
        # Push mode pairs P and D by it.
        request.kv_transfer_params["transfer_id"] = request.request_id
        scheduler.add_request(request)

    def step(reqs, finished_sending=None):
        """Run one step; return the pinned (requests, blocks) it reports."""
        outputs = scheduler.update_from_output(
            scheduler.schedule(),
            create_model_runner_output(reqs, finished_sending=finished_sending),
        )
        stats = outputs[0].scheduler_stats.kv_connector_stats
        return stats and (stats["pinned_requests"], stats["pinned_blocks"])

    assert step(requests) == ([2], [4])
    assert step([]) is None  # nothing changed
    assert step([], {requests[0].request_id}) == ([1], [3])
    assert step([], {requests[1].request_id}) == ([0], [0])
    assert_scheduler_empty(scheduler)


def test_held_blocks_are_split_by_decoder():
    """The producer counts what its finished requests hold per decoder, by the
    sender of their heartbeats, and reports the largest share."""
    vllm_config = create_vllm_config(
        kv_connector="NixlConnector",
        kv_role="kv_producer",
        max_num_batched_tokens=1024,
    )
    scheduler = create_scheduler(vllm_config)
    block_size = vllm_config.cache_config.block_size
    requests = [
        create_request(
            request_id=i,
            block_size=block_size,
            num_tokens=3 * block_size,
            common_prefix_len=2 * block_size,
            do_remote_decode=True,
        )
        for i in range(4)
    ]
    for request in requests:
        scheduler.add_request(request)
    ids = [request.request_id for request in requests]

    def step(reqs=(), decoders=None, finished_sending=None):
        """Run one step; return the pinned blocks it reports, in total and for
        the decoder that holds the most."""
        meta = decoders and NixlConnectorWorkerMetadata(decoders)
        outputs = scheduler.update_from_output(
            scheduler.schedule(),
            create_model_runner_output(
                reqs, finished_sending=finished_sending, kv_connector_worker_meta=meta
            ),
        )
        stats = outputs[0].scheduler_stats.kv_connector_stats
        return stats and (
            stats["pinned_blocks"][0],
            stats["pinned_blocks_top_decoder"][0],
        )

    # Two shared prefix blocks and one of its own per request.
    assert step(requests) == (6, 0)
    assert step(decoders={ids[0]: "d1", ids[1]: "d1", ids[2]: "d2"}) == (6, 4)
    # The next heartbeats come from the same decoders: nothing changed.
    assert step(decoders={ids[0]: "d1", ids[2]: "d2"}) is None
    # Another rank of d1, with a smaller name, is heard for one request first.
    assert step(decoders={ids[0]: "d0"}) == (6, 3)
    assert step(decoders={ids[1]: "d0", ids[3]: "d0"}) == (6, 5)
    assert step(finished_sending=set(ids[1:])) == (3, 3)
    assert step(finished_sending={ids[0]}) == (0, 0)
    # A heartbeat that crosses with the end of the read.
    assert step(decoders={ids[0]: "d0"}) is None
    assert_scheduler_empty(scheduler)


def test_pending_kv_transfers_until_send_finishes():
    """Workers are told to poll while finished requests' blocks await a send."""
    vllm_config = create_vllm_config()
    scheduler = create_scheduler(vllm_config)
    block_size = vllm_config.cache_config.block_size
    request = create_request(
        block_size=block_size,
        max_tokens=1,
        num_tokens=block_size * 2,
        do_remote_decode=True,
    )
    scheduler.add_request(request)
    scheduler_output = scheduler.schedule()
    assert not scheduler_output.has_pending_kv_transfers

    scheduler.update_from_output(
        scheduler_output, create_model_runner_output(reqs=[request])
    )
    assert request.is_finished()
    scheduler_output = scheduler.schedule()
    assert scheduler_output.has_pending_kv_transfers

    scheduler.update_from_output(
        scheduler_output,
        create_model_runner_output(reqs=[], finished_sending={request.request_id}),
    )
    assert not scheduler.schedule().has_pending_kv_transfers
