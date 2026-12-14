# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds
from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
    NixlBaseConnector,
    NixlBaseConnectorScheduler,
    NixlConnectorMetadata,
)
from vllm.v1.core.kv_cache_utils import generate_scheduler_kv_cache_config
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    CircularBufferManager,
    CrossAttentionManager,
    FullAttentionManager,
    MambaManager,
    SingleTypeKVCacheManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    KVCacheSpec,
    MambaSpec,
)
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, KVConnectorOutput
from vllm.v1.request import FinishReason, RequestStatus

from .utils import (
    assert_scheduler_empty,
    create_model_runner_output,
    create_request,
    create_scheduler,
    create_vllm_config,
    make_kv_cache_config,
    make_kv_cache_group,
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
    blocks = scheduler.kv_cache_manager.coordinator.single_type_managers[
        0
    ].req_to_blocks[request_id]
    for block in blocks:
        assert block.ref_cnt == 1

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


def _host_buffer_scheduler(scheduler: Scheduler) -> NixlBaseConnectorScheduler:
    """Turn on host-buffer save in `scheduler`'s NIXL connector."""
    connector = scheduler.get_kv_connector()
    assert isinstance(connector, NixlBaseConnector)
    assert connector.connector_scheduler is not None
    connector.connector_scheduler.use_host_buffer = True
    return connector.connector_scheduler


def _saved_blocks(output: SchedulerOutput, req_id: str) -> BlockIds:
    """The blocks `output` asks the NIXL workers to save for `req_id`."""
    meta = output.kv_connector_metadata
    assert isinstance(meta, NixlConnectorMetadata)
    return meta.reqs_to_save[req_id].local_block_ids


@pytest.mark.parametrize(
    "num_tokens,token_budget,num_lookahead_tokens",
    [
        (40, 24, 0),  # chunk 2 = tokens 24..39: rest of b1 plus b2
        (20, 18, 0),  # chunk 2 = tokens 18..19: fits in b1, no new block
        (40, 30, 3),  # spec decode: chunk 1 also allocates lookahead block b2
    ],
)
def test_host_buffer_save_resaves_block_straddling_chunk_boundary(
    num_tokens: int, token_budget: int, num_lookahead_tokens: int
):
    """Host-buffer mode (kv_buffer_device="cpu") copies each prefill step's
    blocks to host memory. When a chunk boundary is not block aligned, the
    next chunk writes the rest of the previous chunk's last block, so that
    block must be copied again. Blocks allocated ahead of the written tokens
    (spec-decode lookahead) must not be copied before they are written."""
    block_size = 16
    vllm_config = create_vllm_config(
        block_size=block_size,
        max_num_batched_tokens=token_budget,
        kv_role="kv_producer",
    )
    scheduler = create_scheduler(vllm_config)
    scheduler.num_lookahead_tokens = num_lookahead_tokens
    connector_scheduler = _host_buffer_scheduler(scheduler)
    request = create_request(
        request_id=1,
        num_tokens=num_tokens,
        block_size=block_size,
        do_remote_decode=True,
    )
    req_id = request.request_id
    scheduler.add_request(request)

    out1 = scheduler.schedule()
    (saved1,) = _saved_blocks(out1, req_id)
    (table,) = scheduler.kv_cache_manager.get_block_ids(req_id)
    # Only the blocks holding tokens written in chunk 1.
    assert saved1 == table[: -(-token_budget // block_size)]
    model_output = create_model_runner_output([request])
    model_output.sampled_token_ids = [[]]
    scheduler.update_from_output(out1, model_output)
    assert request.num_computed_tokens % block_size != 0
    first = request.num_computed_tokens // block_size
    straddling = table[first]

    out2 = scheduler.schedule()
    (saved2,) = _saved_blocks(out2, req_id)
    (table,) = scheduler.kv_cache_manager.get_block_ids(req_id)
    assert saved2[0] == straddling
    assert saved2 == table[first : -(-num_tokens // block_size)]
    assert req_id not in connector_scheduler._reqs_need_save


def test_host_buffer_save_includes_prefix_cache_hit_blocks():
    """A first chunk that starts after a local prefix-cache hit still copies
    the cached blocks: D pulls the whole prompt from the host buffer."""
    block_size = 16
    vllm_config = create_vllm_config(
        block_size=block_size,
        max_num_batched_tokens=64,
        kv_role="kv_producer",
    )
    scheduler = create_scheduler(vllm_config)
    connector_scheduler = _host_buffer_scheduler(scheduler)

    # Request 1 computes and caches a 32-token (2-block) prefix.
    first = create_request(
        request_id=1,
        num_tokens=40,
        common_prefix_len=32,
        block_size=block_size,
        do_remote_decode=True,
    )
    scheduler.add_request(first)
    out = scheduler.schedule()
    (cached_prefix,) = scheduler.kv_cache_manager.get_block_ids(first.request_id)
    cached_prefix = cached_prefix[:2]
    scheduler.update_from_output(out, create_model_runner_output([first]))

    # Request 2 hits the prefix and needs two chunks for the rest.
    second = create_request(
        request_id=2,
        num_tokens=110,
        common_prefix_len=32,
        block_size=block_size,
        do_remote_decode=True,
    )
    req_id = second.request_id
    scheduler.add_request(second)
    out1 = scheduler.schedule()
    (saved1,) = _saved_blocks(out1, req_id)
    (table,) = scheduler.kv_cache_manager.get_block_ids(req_id)
    assert table[:2] == cached_prefix  # the prefix came from the cache
    assert saved1 == table[: (32 + 64) // block_size]
    model_output = create_model_runner_output([second])
    model_output.sampled_token_ids = [[]]
    scheduler.update_from_output(out1, model_output)

    out2 = scheduler.schedule()
    (saved2,) = _saved_blocks(out2, req_id)
    (table,) = scheduler.kv_cache_manager.get_block_ids(req_id)
    assert saved2 == table[96 // block_size : -(-110 // block_size)]
    assert req_id not in connector_scheduler._reqs_need_save


def test_host_buffer_save_restarts_after_preemption():
    """Preemption between prefill chunks frees the request's blocks. When it is
    scheduled again, as a new request, every block it covers is copied again
    from token 0."""
    block_size = 16
    vllm_config = create_vllm_config(
        block_size=block_size,
        max_num_batched_tokens=24,
        kv_role="kv_producer",
    )
    scheduler = create_scheduler(vllm_config)
    connector_scheduler = _host_buffer_scheduler(scheduler)
    request = create_request(
        request_id=1,
        num_tokens=40,
        block_size=block_size,
        do_remote_decode=True,
    )
    req_id = request.request_id
    scheduler.add_request(request)

    out1 = scheduler.schedule()
    model_output = create_model_runner_output([request])
    model_output.sampled_token_ids = [[]]
    scheduler.update_from_output(out1, model_output)
    scheduler.running.remove(request)
    scheduler._preempt_request(request, 0.0)

    out2 = scheduler.schedule()
    assert [r.req_id for r in out2.scheduled_new_reqs] == [req_id]
    (saved2,) = _saved_blocks(out2, req_id)
    (table,) = scheduler.kv_cache_manager.get_block_ids(req_id)
    assert saved2 == table[: -(-40 // block_size)]
    assert req_id not in connector_scheduler._reqs_need_save


def test_host_buffer_save_hybrid_attention_and_mamba():
    """Hybrid model without prefix caching (one SSM state block per
    request). The attention group is saved by token position, so the block
    straddling the chunk boundary is copied again. Every chunk rewrites the SSM
    state block in place, so the last chunk must copy it."""
    block_size, max_model_len, num_tokens, token_budget = 16, 1024, 40, 24
    vllm_config = create_vllm_config(
        block_size=block_size,
        max_num_batched_tokens=token_budget,
        max_model_len=max_model_len,
        kv_role="kv_producer",
    )
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = False
    vllm_config.cache_config.enable_prefix_caching = False
    kv_cache_config = make_kv_cache_config(
        block_size, mamba_enabled=True, mamba_block_size=max_model_len
    )
    kv_cache_config.hash_block_size = block_size
    scheduler = create_scheduler(
        vllm_config,
        kv_cache_config=kv_cache_config,
        scheduler_block_size=max_model_len,
    )
    connector_scheduler = _host_buffer_scheduler(scheduler)
    request = create_request(
        request_id=1,
        num_tokens=num_tokens,
        block_size=block_size,
        do_remote_decode=True,
    )
    req_id = request.request_id
    scheduler.add_request(request)

    out1 = scheduler.schedule()
    attn1, ssm1 = _saved_blocks(out1, req_id)
    attn_table, ssm_table = scheduler.kv_cache_manager.get_block_ids(req_id)
    assert attn1 == attn_table[: -(-token_budget // block_size)]
    assert ssm1 == []
    assert len(ssm_table) == 1
    model_output = create_model_runner_output([request])
    model_output.sampled_token_ids = [[]]
    scheduler.update_from_output(out1, model_output)

    out2 = scheduler.schedule()
    attn2, ssm2 = _saved_blocks(out2, req_id)
    attn_table, _ = scheduler.kv_cache_manager.get_block_ids(req_id)
    assert (
        attn2 == attn_table[token_budget // block_size : -(-num_tokens // block_size)]
    )
    assert ssm2 == ssm_table
    assert req_id not in connector_scheduler._reqs_need_save


def test_host_buffer_save_hybrid_mamba_prefix_caching_copies_final_state():
    """With prefix caching the SSM state moves to a new slot as the prefill
    advances, and ends in the table's last slot (no speculative scratch slots
    here), the one request_finished exchanges. Only the last chunk copies it;
    copying each chunk's new blocks would miss a state that ends in an older
    slot. The attention group is still saved by token position."""
    block_size, num_tokens = 16, 40
    vllm_config = create_vllm_config(
        block_size=block_size,
        max_num_batched_tokens=24,
        kv_role="kv_producer",
    )
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = False
    vllm_config.cache_config.enable_prefix_caching = True
    kv_cache_config = make_kv_cache_config(
        block_size, mamba_enabled=True, enable_prefix_caching=True
    )
    kv_cache_config.hash_block_size = block_size
    scheduler = create_scheduler(vllm_config, kv_cache_config=kv_cache_config)
    connector_scheduler = _host_buffer_scheduler(scheduler)
    request = create_request(
        request_id=1,
        num_tokens=num_tokens,
        block_size=block_size,
        do_remote_decode=True,
    )
    req_id = request.request_id
    scheduler.add_request(request)

    ssm_saves: list[list[int]] = []
    while not ssm_saves or req_id in connector_scheduler._reqs_need_save:
        start = request.num_computed_tokens
        out = scheduler.schedule()
        attn, ssm = _saved_blocks(out, req_id)
        attn_table, ssm_table = scheduler.kv_cache_manager.get_block_ids(req_id)
        end = request.num_computed_tokens
        last_chunk = end >= request.num_prompt_tokens
        assert attn == attn_table[start // block_size : -(-end // block_size)]
        assert ssm == (ssm_table[-1:] if last_chunk else [])
        ssm_saves.append(ssm)
        model_output = create_model_runner_output([request])
        if not last_chunk:
            model_output.sampled_token_ids = [[]]
        scheduler.update_from_output(out, model_output)
    # Several chunks, and the SSM state is copied once, by the last.
    assert len(ssm_saves) > 1 and sum(map(len, ssm_saves)) == 1


@pytest.mark.parametrize("group_kind", ["mixed_head_sizes", "chunked_local"])
def test_host_buffer_save_resaves_straddling_block_of_other_attention_groups(
    group_kind: str,
):
    """A full attention group whose layers have different head sizes, and a
    chunked local attention group, hold token positions too. Both are saved by
    position, so the block straddling the chunk boundary is copied again."""
    block_size, num_tokens, token_budget = 16, 40, 24
    vllm_config = create_vllm_config(
        block_size=block_size,
        max_num_batched_tokens=token_budget,
        kv_role="kv_producer",
    )
    layer_spec = dict(block_size=block_size, num_kv_heads=4, dtype=torch.float16)
    if group_kind == "mixed_head_sizes":
        group = KVCacheGroup.from_layers(
            {
                "layer0": FullAttentionManager.layer_config(
                    AttentionSpec(head_size=16, **layer_spec)
                ),
                "layer1": FullAttentionManager.layer_config(
                    AttentionSpec(head_size=32, **layer_spec)
                ),
            }
        )
    else:
        group = make_kv_cache_group(
            ["layer0", "layer1"],
            AttentionSpec(head_size=16, **layer_spec),
            ChunkedLocalAttentionManager,
            ChunkedLocalAttentionManager.config(attention_chunk_size=64),
        )
    kv_cache_config = generate_scheduler_kv_cache_config(
        [KVCacheConfig(num_blocks=100, kv_cache_tensors=[], kv_cache_groups=[group])]
    )
    scheduler = create_scheduler(vllm_config, kv_cache_config=kv_cache_config)
    _host_buffer_scheduler(scheduler)
    request = create_request(
        request_id=1,
        num_tokens=num_tokens,
        block_size=block_size,
        do_remote_decode=True,
    )
    req_id = request.request_id
    scheduler.add_request(request)

    out1 = scheduler.schedule()
    model_output = create_model_runner_output([request])
    model_output.sampled_token_ids = [[]]
    scheduler.update_from_output(out1, model_output)

    out2 = scheduler.schedule()
    (saved2,) = _saved_blocks(out2, req_id)
    (table,) = scheduler.kv_cache_manager.get_block_ids(req_id)
    assert saved2 == table[token_budget // block_size : -(-num_tokens // block_size)]


_ATTN = dict(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float16)
_MAMBA = dict(block_size=16, shapes=((16,),), dtypes=(torch.float16,))


def _group(
    spec: KVCacheSpec, manager_cls: type[SingleTypeKVCacheManager], **params
) -> KVCacheGroup:
    return make_kv_cache_group(
        ["layer"], spec, manager_cls, manager_cls.config(**params)
    )


@pytest.mark.parametrize(
    ("group", "rule"),
    [
        (_group(AttentionSpec(**_ATTN), FullAttentionManager), ("position", 32)),
        (
            _group(AttentionSpec(**_ATTN, dcp_sharded=False), FullAttentionManager),
            ("position", 16),
        ),
        (
            _group(AttentionSpec(**_ATTN), SlidingWindowManager, sliding_window=64),
            ("position", 32),
        ),
        (
            _group(
                AttentionSpec(**_ATTN),
                ChunkedLocalAttentionManager,
                attention_chunk_size=64,
            ),
            ("position", 32),
        ),
        (
            _group(MambaSpec(**_MAMBA), MambaManager, num_speculative_blocks=2),
            ("ssm_state", 2),
        ),
        (
            _group(MambaSpec(**_MAMBA), MambaManager, enable_prefix_caching=True),
            ("ssm_state", 0),
        ),
        (
            _group(
                MambaSpec(**_MAMBA),
                MambaManager,
                enable_prefix_caching=True,
                num_speculative_blocks=2,
            ),
            ("ssm_state", 2),
        ),
    ],
)
def test_host_buffer_save_rule(group, rule):
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import (
        host_buffer_save_rule,
    )

    assert host_buffer_save_rule(group, dcp_size=2) == rule


@pytest.mark.parametrize("manager_cls", [CircularBufferManager, CrossAttentionManager])
def test_host_buffer_save_rule_rejects_unknown_manager(manager_cls):
    """A KV cache group with no host-buffer save rule fails loudly instead of
    falling back to copying whatever blocks were allocated."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_scheduler import (
        host_buffer_save_rule,
    )

    with pytest.raises(NotImplementedError, match=manager_cls.__name__):
        host_buffer_save_rule(_group(AttentionSpec(**_ATTN), manager_cls), dcp_size=1)


def test_host_buffer_save_skips_groups_outside_the_transfer():
    """A KV cache group that is not transferred, like HiSparse's hot and
    resident groups, needs no host-buffer save rule: transfer-group selection
    drops its blocks, so a manager without a rule must not stop the save."""
    block_size, num_tokens = 16, 40
    vllm_config = create_vllm_config(
        block_size=block_size,
        max_num_batched_tokens=64,
        kv_role="kv_producer",
    )
    vllm_config.scheduler_config.disable_hybrid_kv_cache_manager = False
    groups = [
        make_kv_cache_group(["full"], AttentionSpec(**_ATTN)),
        make_kv_cache_group(
            ["tail"],
            AttentionSpec(**_ATTN),
            CircularBufferManager,
            enable_kv_transfer=False,
        ),
    ]
    kv_cache_config = generate_scheduler_kv_cache_config(
        [KVCacheConfig(num_blocks=100, kv_cache_tensors=[], kv_cache_groups=groups)]
    )
    kv_cache_config.hash_block_size = block_size
    scheduler = create_scheduler(vllm_config, kv_cache_config=kv_cache_config)
    _host_buffer_scheduler(scheduler)
    request = create_request(
        request_id=1,
        num_tokens=num_tokens,
        block_size=block_size,
        do_remote_decode=True,
    )
    req_id = request.request_id
    scheduler.add_request(request)

    out = scheduler.schedule()
    (saved,) = _saved_blocks(out, req_id)
    full_table, _ = scheduler.kv_cache_manager.get_block_ids(req_id)
    assert saved == full_table[: -(-num_tokens // block_size)]
