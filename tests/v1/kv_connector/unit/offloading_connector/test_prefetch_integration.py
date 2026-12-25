# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefetch hints driven through a real Scheduler + OffloadingConnector pair.

The tiering manager's tests cover the job a hint runs. What is covered here is
the wiring: a hint that arrives on a request is expressed as the load it
precedes, named by the load path's own chunk-range rule, and handed to the
manager's `prefetch()`, once per `cpu.prefetch` action, and the connector keeps
no state of its own for it -- the manager owns the job's lifetime.
"""

import pytest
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
from vllm.v1.kv_offload.base import make_offload_key
from vllm.v1.kv_offload.config import OffloadAccessMode
from vllm.v1.kv_offload.cpu.hints import (
    MAX_PREFETCH_ACTIONS,
    MAX_PREFETCH_HASHES,
    PREFETCH_ACTION_TYPE,
)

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
    extra_config_overrides=None,
):
    runner = request_runner(
        block_size=BLOCK_SIZE,
        num_gpu_blocks=NUM_BLOCKS,
        async_scheduling=False,
        blocks_per_chunk=blocks_per_chunk,
        enable_prefix_caching=enable_prefix_caching,
        kv_cache_groups=kv_cache_groups,
        extra_config_overrides=extra_config_overrides,
    )
    runner.manager.prepare_store.side_effect = (
        lambda keys, positions, req_context, trigger, **kwargs: generate_store_output(
            keys
        )
    )
    return runner


def attention_layer(block_size=BLOCK_SIZE):
    return AttentionSpec(
        block_size=block_size,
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


def chunk_plan(
    first_chunk,
    num_chunks,
    *,
    blocks_per_chunk=1,
    group_idx=0,
    hash_offset=0,
):
    """The literal keys and end positions of a run of chunks in a hint."""
    keys = tuple(
        make_offload_key(
            HINT_HASHES[hash_offset + (chunk + 1) * blocks_per_chunk - 1],
            group_idx,
        )
        for chunk in range(first_chunk, first_chunk + num_chunks)
    )
    positions = tuple(
        (chunk + 1) * blocks_per_chunk * BLOCK_SIZE
        for chunk in range(first_chunk, first_chunk + num_chunks)
    )
    return keys, positions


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
    """The `prefetch()` keys, positions and carrier id the manager received."""
    return [
        (tuple(call.args[0]), tuple(call.args[1]), call.args[2].req_id)
        for call in runner.manager.prefetch.call_args_list
    ]


def test_hint_hands_its_plan_to_the_manager(request_runner):
    runner = make_runner(request_runner, blocks_per_chunk=2)
    keys, positions = chunk_plan(0, 2, blocks_per_chunk=2)

    add_hint(runner, HINT_HASHES[:4])
    run_carrier(runner)

    # Two chunks of two hashes: the key of each is its last hash.
    assert handed_over(runner) == [(keys, positions, "carrier")]
    assert keys == (
        make_offload_key(HINT_HASHES[1], 0),
        make_offload_key(HINT_HASHES[3], 0),
    )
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

    full_keys, full_positions = chunk_plan(0, len(HINT_HASHES))
    windowed_keys, windowed_positions = chunk_plan(6, 2, group_idx=1)
    # The full-attention group keys every chunk; the sliding-window group is
    # keyed over the two chunks a load to the hint's end reads.
    assert handed_over(runner) == [
        (
            full_keys + windowed_keys,
            full_positions + windowed_positions,
            "carrier",
        )
    ]
    assert windowed_positions == (28, 32)


def test_a_dflash_hint_skips_the_anchored_draft_group(request_runner):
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

    full_keys, full_positions = chunk_plan(0, len(HINT_HASHES))
    # The drafter's anchor depends on the full request length, which the hint
    # does not carry. Its group is skipped rather than keyed from a guess.
    assert handed_over(runner) == [(full_keys, full_positions, "carrier")]


def test_a_hint_without_a_whole_chunk_is_declined_and_recorded(request_runner):
    runner = make_runner(request_runner, blocks_per_chunk=2)

    add_hint(runner, HINT_HASHES[:1])

    assert handed_over(runner) == []
    runner.manager.prefetch_ignored.assert_called_once()


def test_a_hint_stops_at_a_boundary_every_group_shares(request_runner):
    """A hint ends where the load's end is a whole chunk in every group."""
    runner = make_runner(
        request_runner,
        kv_cache_groups=[
            make_kv_cache_group(["layer0"], attention_layer()),
            make_kv_cache_group(["layer1"], attention_layer(2 * BLOCK_SIZE)),
            make_kv_cache_group(["layer2"], attention_layer(4 * BLOCK_SIZE)),
        ],
    )

    add_hint(runner, HINT_HASHES[:6])
    add_hint(runner, HINT_HASHES[:2], req_id="too-short")

    # Six hashes: the longest prefix whole in all groups is four hashes,
    # ending at token 16; the three groups key 4, 2 and 1 chunks of it.
    group0_keys, group0_positions = chunk_plan(0, 4)
    group1_keys, group1_positions = chunk_plan(0, 2, blocks_per_chunk=2, group_idx=1)
    group2_keys, group2_positions = chunk_plan(0, 1, blocks_per_chunk=4, group_idx=2)
    assert handed_over(runner) == [
        (
            group0_keys + group1_keys + group2_keys,
            group0_positions + group1_positions + group2_positions,
            "carrier",
        )
    ]
    assert group0_positions + group1_positions + group2_positions == (
        4,
        8,
        12,
        16,
        8,
        16,
        16,
    )


def test_each_hint_is_handed_over_once(request_runner):
    runner = make_runner(request_runner)
    first_keys, first_positions = chunk_plan(0, 2)
    second_keys, second_positions = chunk_plan(0, 2, hash_offset=2)

    add_hint(runner, HINT_HASHES[:2], req_id="carrier-a")
    add_hint(runner, HINT_HASHES[2:4], req_id="carrier-b")
    runner._run(decoded_tokens=[EOS_TOKEN_ID], complete_transfers=True)

    assert handed_over(runner) == [
        (first_keys, first_positions, "carrier-a"),
        (second_keys, second_positions, "carrier-b"),
    ]


def test_every_prefetch_action_is_handed_over(request_runner):
    runner = make_runner(request_runner, blocks_per_chunk=2)
    first_keys, first_positions = chunk_plan(0, 2, blocks_per_chunk=2)
    second_keys, second_positions = chunk_plan(0, 2, blocks_per_chunk=2, hash_offset=4)

    add_hint(runner, HINT_HASHES[:4], HINT_HASHES[4:])

    assert handed_over(runner) == [
        (first_keys, first_positions, "carrier"),
        (second_keys, second_positions, "carrier"),
    ]


def test_only_the_first_prefetch_actions_are_handed_over(request_runner):
    runner = make_runner(request_runner)
    keys, positions = chunk_plan(0, 2)

    add_hint(runner, *[HINT_HASHES[:2]] * (MAX_PREFETCH_ACTIONS + 1))

    assert handed_over(runner) == [(keys, positions, "carrier")] * MAX_PREFETCH_ACTIONS


def test_an_oversized_prefetch_hint_is_cut_to_the_cap(request_runner):
    runner = make_runner(request_runner)
    oversized = tuple(
        bytes([0xB0, i % 256, i // 256]) * 4 for i in range(MAX_PREFETCH_HASHES + 1)
    )
    expected_hashes = oversized[:MAX_PREFETCH_HASHES]
    expected_keys = tuple(make_offload_key(h, 0) for h in expected_hashes)
    expected_positions = tuple(
        (chunk + 1) * BLOCK_SIZE for chunk in range(MAX_PREFETCH_HASHES)
    )

    add_hint(runner, oversized)

    assert handed_over(runner) == [(expected_keys, expected_positions, "carrier")]


def test_a_connector_that_does_not_read_ignores_hints(request_runner):
    runner = make_runner(
        request_runner,
        extra_config_overrides={"access_mode": OffloadAccessMode.WRITE},
    )

    add_hint(runner, HINT_HASHES[:2])

    assert handed_over(runner) == []


def test_a_hint_the_manager_refuses_does_not_fail_its_carrier(request_runner):
    runner = make_runner(request_runner, blocks_per_chunk=2)
    runner.manager.prefetch.side_effect = [RuntimeError("advisory hint"), None]
    first_keys, first_positions = chunk_plan(0, 1, blocks_per_chunk=2)
    second_keys, second_positions = chunk_plan(0, 1, blocks_per_chunk=2, hash_offset=2)

    add_hint(runner, HINT_HASHES[:2], HINT_HASHES[2:4])
    run_carrier(runner)

    # The refused hint is logged at debug and the next one still handed over.
    assert handed_over(runner) == [
        (first_keys, first_positions, "carrier"),
        (second_keys, second_positions, "carrier"),
    ]
    assert "carrier" not in runner.connector_scheduler._req_status


def test_a_failed_hint_handover_finishes_the_manager_request(request_runner):
    runner = make_runner(request_runner, blocks_per_chunk=2)
    runner.manager.prefetch.side_effect = AssertionError("hint bug")

    with pytest.raises(AssertionError, match="hint bug"):
        add_hint(runner, HINT_HASHES[:2])

    runner.manager.on_request_finished.assert_called_once()
    assert runner.manager.on_request_finished.call_args.args[0].req_id == "carrier"
    assert "carrier" not in runner.connector_scheduler._req_status


def test_a_hint_leaves_no_state_for_the_connector_to_keep(request_runner):
    runner = make_runner(request_runner)
    keys, positions = chunk_plan(0, 2)

    add_hint(runner, HINT_HASHES[:2])
    run_carrier(runner)

    assert handed_over(runner) == [(keys, positions, "carrier")]
    assert not runner.scheduler_connector.has_pending_push_work()


def test_a_hint_is_handed_over_when_its_carrier_is_added(request_runner):
    runner = make_runner(request_runner)
    keys, positions = chunk_plan(0, 2)

    add_hint(runner, HINT_HASHES[:2])

    assert handed_over(runner) == [(keys, positions, "carrier")]
