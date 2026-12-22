# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for prefetch hints: what to commit, and which key owns each chunk."""

import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.offloading.prefetch import (
    PREFETCH_ACTION_TYPE,
    PREFETCH_ACTION_VERSION,
    decode_prefetch_hashes,
    plan_prefetch,
    truncate_plan,
)
from vllm.v1.kv_hints import KvHintAction, KvHintsEnvelope
from vllm.v1.kv_offload.base import get_offload_block_hash, get_offload_group_idx

HASHES = tuple(bytes([i]) * 32 for i in range(20))

TOKENS_PER_HASH = 16


def envelope(*actions: KvHintAction) -> KvHintsEnvelope:
    return KvHintsEnvelope(
        protocol_version="0.1", message_id="m-1", actions=list(actions)
    )


def prefetch_action(hashes=HASHES, version=PREFETCH_ACTION_VERSION) -> KvHintAction:
    return KvHintAction(
        action_id="a-1",
        action_type=PREFETCH_ACTION_TYPE,
        action_version=version,
        payload={"block_hashes": [h.hex() for h in hashes]},
    )


def other_action() -> KvHintAction:
    return KvHintAction(
        action_id="a-2",
        action_type="kv.retain",
        action_version="1.0",
        payload={},
    )


def make_plan(hashes=HASHES, hashes_per_chunk=None, tokens_per_hash=TOKENS_PER_HASH):
    if hashes_per_chunk is None:
        hashes_per_chunk = {0: 8}
    return plan_prefetch(
        hashes,
        tokens_per_hash=tokens_per_hash,
        hashes_per_chunk=hashes_per_chunk,
    )


# ---------------------------------------------------------------- decoding


def test_no_envelope_means_no_prefetch():
    assert decode_prefetch_hashes(None) == ()


def test_envelope_without_a_prefetch_action():
    assert decode_prefetch_hashes(envelope(other_action())) == ()


def test_prefetch_action_round_trips_its_hashes():
    decoded = decode_prefetch_hashes(envelope(other_action(), prefetch_action()))
    assert decoded == HASHES


def test_unknown_action_version_is_ignored():
    action = prefetch_action(version="9.9")
    assert decode_prefetch_hashes(envelope(action)) == ()


def test_payload_without_hashes_is_ignored():
    action = KvHintAction(
        action_id="a-3",
        action_type=PREFETCH_ACTION_TYPE,
        action_version=PREFETCH_ACTION_VERSION,
        payload={},
    )
    assert decode_prefetch_hashes(envelope(action)) == ()


def test_malformed_hash_is_ignored():
    action = KvHintAction(
        action_id="a-4",
        action_type=PREFETCH_ACTION_TYPE,
        action_version=PREFETCH_ACTION_VERSION,
        payload={"block_hashes": ["not-hex"]},
    )
    assert decode_prefetch_hashes(envelope(action)) == ()


# ----------------------------------------------------------------- planning


def test_plan_keeps_whole_chunks_and_keys_each_by_its_last_hash():
    plan = make_plan()
    assert plan is not None
    # 20 hashes make two whole chunks; the partial tail is dropped.
    assert plan.num_hashes == 16
    assert plan.block_hashes == HASHES[:16]
    keys = plan.keys_by_group[0]
    assert [get_offload_block_hash(k) for k in keys] == [HASHES[7], HASHES[15]]
    assert [get_offload_group_idx(k) for k in keys] == [0, 0]


def test_plan_carries_one_key_per_chunk_for_every_group():
    plan = make_plan(hashes_per_chunk={0: 8, 1: 8})
    assert plan is not None
    assert sorted(plan.keys_by_group) == [0, 1]
    for group_id, keys in plan.keys_by_group.items():
        assert len(keys) == 2
        assert [get_offload_group_idx(k) for k in keys] == [group_id, group_id]
        assert [get_offload_block_hash(k) for k in keys] == [HASHES[7], HASHES[15]]


def test_plan_positions_are_the_end_of_each_chunk():
    plan = make_plan()
    assert plan is not None
    # Two chunks of eight hashes of sixteen tokens end at 128 and 256.
    assert plan.positions_by_group[0] == (128, 256)


def test_plan_follows_each_groups_stride():
    plan = make_plan(hashes_per_chunk={0: 4, 1: 8})
    assert plan is not None
    # Both groups cover the first sixteen hashes.
    assert plan.num_hashes == 16
    keys0 = plan.keys_by_group[0]
    keys1 = plan.keys_by_group[1]
    assert [get_offload_block_hash(k) for k in keys0] == [
        HASHES[3],
        HASHES[7],
        HASHES[11],
        HASHES[15],
    ]
    assert plan.positions_by_group[0] == (64, 128, 192, 256)
    assert [get_offload_block_hash(k) for k in keys1] == [HASHES[7], HASHES[15]]
    assert plan.positions_by_group[1] == (128, 256)


def test_plan_commits_keys_and_positions_in_the_same_order():
    plan = make_plan(hashes_per_chunk={0: 8, 1: 8})
    assert plan is not None
    keys, positions = plan.commits()
    assert [get_offload_group_idx(k) for k in keys] == [0, 0, 1, 1]
    assert positions == (128, 256, 128, 256)


def test_plan_declines_without_a_whole_chunk():
    assert make_plan(HASHES[:5]) is None
    assert make_plan(hashes_per_chunk={}) is None
    assert make_plan(hashes_per_chunk={0: 0}) is None
    assert make_plan(tokens_per_hash=0) is None


def test_plan_declines_without_hashes():
    assert make_plan(()) is None


# -------------------------------------------------------------- truncation


def test_truncate_keeps_the_leading_chunks_of_every_group():
    plan = make_plan(hashes_per_chunk={0: 4, 1: 8})
    assert plan is not None
    shorter = truncate_plan(plan, 10)
    assert shorter is not None
    # Eight hashes: two chunks for the stride-4 group, one for the stride-8 one.
    assert shorter.num_hashes == 8
    assert shorter.block_hashes == HASHES[:8]
    assert len(shorter.keys_by_group[0]) == 2
    assert len(shorter.keys_by_group[1]) == 1


def test_truncate_to_nothing_declines():
    plan = make_plan()
    assert plan is not None
    assert truncate_plan(plan, 0) is None


def test_truncate_beyond_the_plan_is_a_no_op():
    plan = make_plan()
    assert plan is not None
    assert truncate_plan(plan, 16) is plan
    assert truncate_plan(plan, 64) is plan


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
