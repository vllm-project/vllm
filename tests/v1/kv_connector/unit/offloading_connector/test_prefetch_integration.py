# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefetch hints driven through a real Scheduler + OffloadingConnector pair.

`test_prefetch.py` covers the arithmetic of a hint, and the tiering manager's
tests cover the job a hint runs. What is covered here is the wiring: a hint
that arrives on a request is turned into keys and positions and handed to the
manager's `prefetch()`, once per hint, and the connector keeps no state of its
own for it -- the manager owns the job's lifetime.
"""

import torch

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    generate_store_output,
    make_kv_cache_group,
    sliding_window_layer,
)
from tests.v1.kv_connector.unit.utils import EOS_TOKEN_ID
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.prefetch import (
    PREFETCH_ACTION_TYPE,
    PREFETCH_ACTION_VERSION,
    plan_prefetch,
)
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
from vllm.v1.kv_offload.base import get_offload_group_idx

BLOCK_SIZE = 4
NUM_BLOCKS = 24
HINT_HASHES = tuple(bytes([0xA0, i]) * 16 for i in range(8))
CARRIER_TOKENS = [9] * BLOCK_SIZE
"""The request that carries a hint shares no prefix with the hinted blocks."""


def make_runner(
    request_runner,
    *,
    blocks_per_chunk=1,
    enable_prefix_caching=True,
    kv_cache_groups=None,
):
    runner = request_runner(
        block_size=BLOCK_SIZE,
        num_gpu_blocks=NUM_BLOCKS,
        async_scheduling=False,
        blocks_per_chunk=blocks_per_chunk,
        enable_prefix_caching=enable_prefix_caching,
        kv_cache_groups=kv_cache_groups,
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **kwargs: generate_store_output(
            keys
        )
    )
    return runner


def prefetch_envelope(hashes):
    return KvHintsEnvelope(
        protocol_version="0.1",
        message_id="hint-1",
        actions=[
            KvHintAction(
                action_id="prefetch-1",
                action_type=PREFETCH_ACTION_TYPE,
                action_version=PREFETCH_ACTION_VERSION,
                payload={"block_hashes": [h.hex() for h in hashes]},
            )
        ],
    )


def plan_for(runner, hashes):
    """The plan the connector should build for these hashes."""
    cs = runner.connector_scheduler
    return plan_prefetch(
        hashes,
        tokens_per_hash=cs.config.tokens_per_hash,
        hashes_per_chunk={
            group.group_idx: group.hashes_per_chunk
            for group in cs.config.kv_group_configs
        },
        load_window=cs._prefetch_load_window,
    )


def add_hint(runner, hashes, req_id="carrier"):
    runner.new_request(
        token_ids=CARRIER_TOKENS, req_id=req_id, kv_hints=prefetch_envelope(hashes)
    )


def run_carrier(runner, post_step_fn=None):
    """Run the request that carries the hint, to completion."""
    runner._run(
        decoded_tokens=[EOS_TOKEN_ID],
        complete_transfers=True,
        post_step_fn=post_step_fn,
    )


def handed_over(runner):
    """The `prefetch()` arguments the manager received, in order."""
    return [call.args for call in runner.manager.prefetch.call_args_list]


def test_hint_hands_its_plan_to_the_manager(request_runner):
    runner = make_runner(request_runner, blocks_per_chunk=2)
    keys, positions = plan_for(runner, HINT_HASHES[:4]).commits()

    add_hint(runner, HINT_HASHES[:4])
    run_carrier(runner)

    # Two chunks of two hashes: the key of each is its last hash.
    assert handed_over(runner) == [(keys, positions)]
    assert positions == (8, 16)


def test_hint_keys_a_sliding_window_group_only_where_it_loads(request_runner):
    runner = make_runner(
        request_runner,
        kv_cache_groups=[
            make_kv_cache_group(
                ["layer0"],
                AttentionSpec(
                    block_size=BLOCK_SIZE,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                ),
            ),
            make_kv_cache_group(
                ["layer1"],
                sliding_window_layer(
                    block_size=BLOCK_SIZE,
                    num_kv_heads=1,
                    head_size=1,
                    dtype=torch.float32,
                    sliding_window=2 * BLOCK_SIZE,
                ),
            ),
        ],
    )

    add_hint(runner, HINT_HASHES)
    run_carrier(runner)

    keys, positions = plan_for(runner, HINT_HASHES).commits()
    assert handed_over(runner) == [(keys, positions)]
    # The full-attention group keys every chunk; the sliding-window group is
    # keyed over the two chunks a load to the hint's end reads.
    windowed_positions = [
        position
        for key, position in zip(keys, positions)
        if get_offload_group_idx(key) == 1
    ]
    assert windowed_positions == [28, 32]


def test_a_hint_without_a_whole_chunk_is_declined(request_runner):
    runner = make_runner(request_runner, blocks_per_chunk=2)

    add_hint(runner, HINT_HASHES[:1])
    run_carrier(runner)

    assert handed_over(runner) == []


def test_each_hint_is_handed_over_once(request_runner):
    runner = make_runner(request_runner)

    add_hint(runner, HINT_HASHES[:2], req_id="carrier-a")
    add_hint(runner, HINT_HASHES[2:4], req_id="carrier-b")
    runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)

    assert handed_over(runner) == [
        plan_for(runner, HINT_HASHES[:2]).commits(),
        plan_for(runner, HINT_HASHES[2:4]).commits(),
    ]


def test_a_hint_leaves_no_state_for_the_connector_to_keep(request_runner):
    runner = make_runner(request_runner)

    add_hint(runner, HINT_HASHES[:2])
    run_carrier(runner)

    assert handed_over(runner) == [plan_for(runner, HINT_HASHES[:2]).commits()]
    assert runner.connector_scheduler._pending_prefetch_hints == []
    assert not runner.scheduler_connector.has_pending_push_work()


def test_reset_leaves_no_hint_state_on_the_connector(request_runner):
    runner = make_runner(request_runner)

    add_hint(runner, HINT_HASHES[:2])
    run_carrier(runner)
    assert handed_over(runner) == [plan_for(runner, HINT_HASHES[:2]).commits()]

    runner.scheduler_connector.reset_cache()

    assert handed_over(runner) == [plan_for(runner, HINT_HASHES[:2]).commits()]
    assert runner.connector_scheduler._pending_prefetch_hints == []
    assert not runner.scheduler_connector.has_pending_push_work()
