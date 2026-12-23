# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefetch hints driven through a real Scheduler + OffloadingConnector pair.

The tiering manager's tests cover the job a hint runs. What is covered here is
the wiring: a hint that arrives on a request is expressed as the load it
precedes, named by the load path's own chunk-range rule, and handed to the
manager's `prefetch()`, once per `cpu.prefetch` action, and the connector keeps
no state of its own for it -- the manager owns the job's lifetime.
"""

import torch

from tests.v1.kv_connector.unit.offloading_connector.utils import (
    generate_store_output,
    make_kv_cache_group,
    sliding_window_layer,
)
from tests.v1.kv_connector.unit.utils import EOS_TOKEN_ID
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
from vllm.v1.kv_offload.base import get_offload_group_idx
from vllm.v1.kv_offload.config import OffloadAccessMode
from vllm.v1.kv_offload.cpu.hints import PREFETCH_ACTION_TYPE

BLOCK_SIZE = 4
NUM_BLOCKS = 24
HINT_HASHES = tuple(bytes([0xA0, i]) * 16 for i in range(8))
CARRIER_TOKENS = [9] * BLOCK_SIZE
"""The request that carries a hint shares no prefix with the hinted blocks."""
PREFETCH_ACTION_VERSION = "1.0"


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


def attention_layer():
    return AttentionSpec(
        block_size=BLOCK_SIZE,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
    )


def prefetch_envelope(hint_sets):
    return KvHintsEnvelope(
        protocol_version="0.1",
        message_id="hint-1",
        actions=[
            KvHintAction(
                action_id=f"prefetch-{i}",
                action_type=PREFETCH_ACTION_TYPE,
                action_version=PREFETCH_ACTION_VERSION,
                payload={"block_hashes": [h.hex() for h in hashes]},
            )
            for i, hashes in enumerate(hint_sets)
        ],
    )


def plan_for(runner, hashes):
    """The keys and positions the connector should build for these hashes."""
    plan = runner.connector_scheduler._plan_prefetch(hashes)
    assert plan is not None
    return plan


def add_hint(runner, *hint_sets, req_id="carrier"):
    runner.new_request(
        token_ids=CARRIER_TOKENS,
        req_id=req_id,
        kv_hints=prefetch_envelope(hint_sets),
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
    keys, positions = plan_for(runner, HINT_HASHES[:4])

    add_hint(runner, HINT_HASHES[:4])
    run_carrier(runner)

    # Two chunks of two hashes: the key of each is its last hash.
    assert handed_over(runner) == [(keys, positions)]
    assert positions == (8, 16)


def test_hint_keys_a_sliding_window_group_only_where_it_loads(request_runner):
    runner = make_runner(
        request_runner,
        kv_cache_groups=[
            make_kv_cache_group(["layer0"], attention_layer()),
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

    keys, positions = plan_for(runner, HINT_HASHES)
    assert handed_over(runner) == [(keys, positions)]
    # The full-attention group keys every chunk; the sliding-window group is
    # keyed over the two chunks a load to the hint's end reads.
    windowed_positions = [
        position
        for key, position in zip(keys, positions)
        if get_offload_group_idx(key) == 1
    ]
    assert windowed_positions == [28, 32]


def test_a_dflash_hint_keys_the_anchor_load(request_runner):
    runner = make_runner(
        request_runner,
        kv_cache_groups=[
            make_kv_cache_group(["layer0"], attention_layer()),
            make_kv_cache_group(
                ["draft"],
                DFlashSlidingWindowManager.layer_config(
                    attention_layer(),
                    sliding_window=2 * BLOCK_SIZE,
                ),
            ),
        ],
    )

    add_hint(runner, HINT_HASHES)

    keys, positions = handed_over(runner)[0]
    # 32 hinted tokens with a 7-token reach: the drafter reads chunks 6 and 7.
    draft_positions = [
        position
        for key, position in zip(keys, positions)
        if get_offload_group_idx(key) == 1
    ]
    assert draft_positions == [28, 32]


def test_a_hint_without_a_whole_chunk_is_declined(request_runner):
    runner = make_runner(request_runner, blocks_per_chunk=2)

    add_hint(runner, HINT_HASHES[:1])

    assert handed_over(runner) == []


def test_a_hint_stops_at_a_boundary_every_group_shares(request_runner):
    """A hint ends where the load's end is a whole chunk in every group."""
    runner = make_runner(request_runner)
    cs = runner.connector_scheduler
    config = cs.config
    assert config.tokens_per_hash == BLOCK_SIZE
    group = config.kv_group_configs[0]
    cs.config = config._replace(
        kv_group_configs=(
            group._replace(tokens_per_chunk=2 * BLOCK_SIZE, hashes_per_chunk=2),
            group._replace(
                group_idx=1, tokens_per_chunk=4 * BLOCK_SIZE, hashes_per_chunk=4
            ),
        )
    )

    # Six hashes: the longest prefix whole in both groups is four hashes,
    # ending at token 16; the two groups key 2 and 1 chunks of it.
    assert cs._plan_prefetch(HINT_HASHES[:6]) is not None
    assert plan_for(runner, HINT_HASHES[:6])[1] == (8, 16, 16)
    assert cs._plan_prefetch(HINT_HASHES[:2]) is None


def test_each_hint_is_handed_over_once(request_runner):
    runner = make_runner(request_runner)

    add_hint(runner, HINT_HASHES[:2], req_id="carrier-a")
    add_hint(runner, HINT_HASHES[2:4], req_id="carrier-b")
    runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)

    assert handed_over(runner) == [
        plan_for(runner, HINT_HASHES[:2]),
        plan_for(runner, HINT_HASHES[2:4]),
    ]


def test_every_prefetch_action_is_handed_over(request_runner):
    runner = make_runner(request_runner, blocks_per_chunk=2)

    add_hint(runner, HINT_HASHES[:4], HINT_HASHES[4:])

    assert handed_over(runner) == [
        plan_for(runner, HINT_HASHES[:4]),
        plan_for(runner, HINT_HASHES[4:]),
    ]


def test_a_connector_that_does_not_read_ignores_hints(request_runner):
    runner = make_runner(request_runner)
    runner.connector_scheduler.access_mode = OffloadAccessMode.WRITE

    add_hint(runner, HINT_HASHES[:2])

    assert handed_over(runner) == []


def test_a_hint_the_manager_refuses_does_not_fail_its_carrier(request_runner):
    runner = make_runner(request_runner, blocks_per_chunk=2)
    runner.manager.prefetch.side_effect = [RuntimeError("advisory hint"), None]

    add_hint(runner, HINT_HASHES[:2], HINT_HASHES[2:4])
    run_carrier(runner)

    # The refused hint is logged and the next one still handed over.
    assert handed_over(runner) == [
        plan_for(runner, HINT_HASHES[:2]),
        plan_for(runner, HINT_HASHES[2:4]),
    ]
    assert "carrier" not in runner.connector_scheduler._req_status


def test_a_hint_leaves_no_state_for_the_connector_to_keep(request_runner):
    runner = make_runner(request_runner)

    add_hint(runner, HINT_HASHES[:2])
    run_carrier(runner)

    assert handed_over(runner) == [plan_for(runner, HINT_HASHES[:2])]
    assert not runner.scheduler_connector.has_pending_push_work()


def test_a_hint_is_handed_over_when_its_carrier_is_added(request_runner):
    runner = make_runner(request_runner)

    add_hint(runner, HINT_HASHES[:2])

    assert handed_over(runner) == [plan_for(runner, HINT_HASHES[:2])]
