# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ShardQ v2 planning (vllm/v1/attention/ops/dcp_shardq/context.py,
rank_major.py): the request-local split, the rank-balanced indexer chunks, the
rank-major rows and the configuration surface. CPU only."""

import numpy as np
import pytest

from vllm.config import AttentionConfig
from vllm.v1.attention.ops.dcp_shardq import PAGE_TOKENS
from vllm.v1.attention.ops.dcp_shardq.context import (
    REQUEST_LOCAL_ATTN_KEYS,
    WORKSPACE_TOKENS_V2,
    _local_split,
    _rank_chunk_specs,
    _rank_rows_per_request,
)
from vllm.v1.attention.ops.dcp_shardq.rank_major import (
    plan_rank_major,
    rank_major_slots,
)
from vllm.v1.attention.ops.shardq import zigzag_split


def _work(split, query_lens, context_lens):
    first = np.cumsum(query_lens) - query_lens
    ends = np.cumsum(query_lens)
    out = []
    for tokens in split:
        req = np.searchsorted(ends, tokens, side="right")
        keys = REQUEST_LOCAL_ATTN_KEYS + context_lens[req]
        out.append(float((keys + tokens - first[req] + 1).sum()))
    return np.array(out)


CASES = [
    ([2048] * 8, [153600] * 8),
    ([4096] * 4, [153600] * 4),
    ([1024] * 16, [153600] * 16),
    ([8192, 4096, 2048, 2048], [300000, 20000, 150000, 0]),
    ([10000, 3000, 3384], [0, 600000, 50000]),
    ([512, 512, 512, 512, 14336], [100000, 200000, 150000, 50000, 0]),
    ([3, 5, 1000], [10, 0, 5000]),
]


@pytest.mark.parametrize("query_lens,context_lens", CASES)
@pytest.mark.parametrize("world", [4, 8])
def test_request_local_split_counts_cover_and_balance(query_lens, context_lens, world):
    query_lens, context_lens = np.array(query_lens), np.array(context_lens)
    n = int(query_lens.sum())
    split = _local_split(query_lens, context_lens, world)
    assert split is not None and len(split) == world
    assert sorted(len(t) for t in split) == sorted(
        n // world + (r < n % world) for r in range(world)
    )
    assert all((np.diff(t) > 0).all() for t in split)
    assert np.array_equal(np.sort(np.concatenate(split)), np.arange(n))
    work = _work(split, query_lens, context_lens)
    if n >= 64 * world:
        assert work.max() <= work.mean() * 1.03


def test_request_local_split_keeps_the_fold_for_one_request():
    assert _local_split(np.array([16384]), np.array([153600]), 8) is None


@pytest.mark.parametrize("num_reqs,ranks_per_req", [(8, 1), (4, 2), (16, 1)])
def test_request_local_split_keeps_equal_requests_local(num_reqs, ranks_per_req):
    query_lens = np.full(num_reqs, 16384 // num_reqs)
    split = _local_split(query_lens, np.full(num_reqs, 153600), 8)
    rows = _rank_rows_per_request(split, np.r_[0, np.cumsum(query_lens)])
    assert ((rows > 0).sum(axis=1) == ranks_per_req).all()


def _fold(query_lens, world):
    token_ids, counts = zigzag_split(np.array(query_lens), world)
    return np.split(token_ids, np.cumsum(counts)[:-1])


@pytest.mark.parametrize("query_lens,context_lens", CASES)
@pytest.mark.parametrize("max_logits_bytes", [4 << 30, 16 << 20, 1 << 20])
@pytest.mark.parametrize("request_local", [False, True])
def test_rank_chunks_cover_rows_once_with_equal_calls(
    query_lens, context_lens, max_logits_bytes, request_local
):
    """Every rank's chunks cover its rows of every request exactly once, in
    compact row order; every rank packs the same requests and cuts an oversize
    request into the same parts (so every rank with rows makes the same
    calls), within the budgets; a rank skips chunks it has no rows of."""
    world = 8
    query_lens, context_lens = np.array(query_lens), np.array(context_lens)
    seq_lens = context_lens + query_lens
    per_rank = (
        _local_split(query_lens, context_lens, world)
        if request_local
        else _fold(query_lens, world)
    )
    rows = _rank_rows_per_request(per_rank, np.r_[0, np.cumsum(query_lens)])
    assert (rows.sum(axis=1) == query_lens).all()
    max_keys = 1 << 22
    plans = [
        _rank_chunk_specs(seq_lens, rows, rank, max_keys, max_logits_bytes)
        for rank in range(world)
    ]
    for rank, specs in enumerate(plans):
        # Compact rows of each request group, covered once and in order.
        covered = {}
        for req, qs in specs:
            assert qs.stop > qs.start
            key = (req.start, req.stop)
            assert covered.get(key, 0) == qs.start
            covered[key] = qs.stop
            assert int(seq_lens[req].sum()) <= max_keys or req.stop - req.start == 1
        total = sum(covered.values())
        assert total == int(rows[:, rank].sum())
    # The request groups are the same on every rank that has rows in them.
    groups = [{(r.start, r.stop) for r, _ in specs} for specs in plans]
    union = set().union(*groups)
    for key in union:
        owners = [
            rank for rank in range(world) if rows[key[0] : key[1], rank].sum() > 0
        ]
        for rank in owners:
            assert key in groups[rank]


def test_rank_chunks_split_an_oversize_request_in_equal_parts():
    world = 4
    query_lens = np.array([8192])
    seq_lens = np.array([200000])
    rows = _rank_rows_per_request(
        _fold(query_lens, world), np.r_[0, np.cumsum(query_lens)]
    )
    budget = 64 << 20
    parts = [
        [qs.stop - qs.start for _, qs in _rank_chunk_specs(
            seq_lens, rows, rank, 1 << 30, budget
        )]
        for rank in range(world)
    ]
    assert len({len(p) for p in parts}) == 1 and len(parts[0]) > 1
    for p in parts:
        assert max(p) - min(p) <= 1
        assert max(p) * int(seq_lens[0]) * 4 <= budget


@pytest.mark.parametrize("world", [2, 4, 8])
def test_rank_major_rows_are_a_permutation_of_the_regions(world):
    """Every token of every prefill request has one rank-major row: rank
    t % W's region, at the request's start plus t // W; the new tokens' slots
    are those rows, and the regions fit."""
    seq_lens = np.array([1000, 4097, 64, 333])
    query_lens = np.array([100, 4097, 3, 300])
    pages = 256
    plan = plan_rank_major(
        seq_lens,
        query_lens,
        2,
        pages,
        PAGE_TOKENS,
        world,
        1,
        lambda a, dtype: a,
    )
    assert plan is not None
    rows = set()
    for q, (start, n) in enumerate(zip(plan.starts.tolist(), seq_lens.tolist())):
        for t in range(n):
            row = (t % world) * plan.region_rows + start + t // world
            assert start + t // world < plan.region_rows
            rows.add(row)
            if t < n - query_lens[q]:
                assert t // world < plan.context_rows[q, t % world]
    assert len(rows) == int(seq_lens.sum())
    slots = rank_major_slots(plan, seq_lens, query_lens)
    assert len(slots) == int(query_lens.sum())
    assert set(slots.tolist()) <= rows
    assert plan.starts_by_req[:2].tolist() == [0, 0]
    assert (plan.context_rows.sum(axis=1) == seq_lens - query_lens).all()


def test_rank_major_plan_refuses_an_overflowing_region():
    assert (
        plan_rank_major(
            np.array([64 * 64]),
            np.array([64]),
            0,
            8,
            PAGE_TOKENS,
            2,
            0,
            lambda a, dtype: a,
        )
        is None
    )


def test_workspace_holds_two_million_tokens():
    assert WORKSPACE_TOKENS_V2 == 2 << 20


def test_config_defaults_are_stock():
    config = AttentionConfig()
    assert config.dcp_prefill_layout == "stock"
    assert not config.dcp_path_row_bound
    assert not config.dcp_startup_guard
    assert not config.shard_q_own_stream
    assert config.shard_q_split == "fold"
    assert not config.shard_q_prefetch


@pytest.mark.parametrize(
    "field,value",
    [
        ("shard_q_own_stream", True),
        ("shard_q_split", "request_local"),
        ("shard_q_prefetch", True),
    ],
)
def test_v2_options_require_the_v2_layout(field, value):
    with pytest.raises(ValueError, match="shardq_v2"):
        AttentionConfig(**{field: value})
    config = AttentionConfig(dcp_prefill_layout="shardq_v2", **{field: value})
    assert getattr(config, field) == value
