# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The request-local DCP ShardQ split (dcp_shardq.context._local_split): every
rank gets the fold's token count, the ranks' indexer + attention work stays even,
requests of equal context land on as few ranks as their tokens need, and the
indexer chunks over the split's rows cover every rank's rows once. CPU only."""

import numpy as np
import pytest

from vllm.v1.attention.ops.dcp_shardq.context import (
    _local_split,
    _rank_chunk_specs,
    _request_rows,
)

ATTN_KEYS = 65536
TOL = 0.02


def _work(split, query_lens, context_lens):
    first = np.cumsum(query_lens) - query_lens
    ends = np.cumsum(query_lens)
    out = []
    for tokens in split:
        req = np.searchsorted(ends, tokens, side="right")
        out.append(float((ATTN_KEYS + context_lens[req] + tokens - first[req] + 1).sum()))
    return np.array(out)


CASES = [
    ([2048] * 8, [153600] * 8),
    ([4096] * 4, [153600] * 4),
    ([8192] * 2, [153600] * 2),
    ([1024] * 16, [153600] * 16),
    ([8192, 4096, 2048, 2048], [300000, 20000, 150000, 0]),
    ([10000, 3000, 3384], [0, 600000, 50000]),
    ([8192, 4096, 4096], [0, 140000, 120000]),
    ([512, 512, 512, 512, 14336], [100000, 200000, 150000, 50000, 0]),
    ([3, 5, 1000], [10, 0, 5000]),
]


@pytest.mark.parametrize("query_lens,context_lens", CASES)
@pytest.mark.parametrize("world", [4, 8])
def test_split_counts_cover_and_balance(query_lens, context_lens, world):
    query_lens, context_lens = np.array(query_lens), np.array(context_lens)
    n = int(query_lens.sum())
    split = _local_split(query_lens, context_lens, world, ATTN_KEYS, TOL)
    assert split is not None and len(split) == world
    assert sorted(len(t) for t in split) == sorted(
        n // world + (r < n % world) for r in range(world)
    )
    assert all((np.diff(t) > 0).all() for t in split)
    assert np.array_equal(np.sort(np.concatenate(split)), np.arange(n))
    work = _work(split, query_lens, context_lens)
    if n >= 64 * world:
        assert work.max() <= work.mean() * 1.03


def test_single_request_keeps_the_fold():
    assert _local_split(np.array([16384]), np.array([153600]), 8, ATTN_KEYS, TOL) is None


@pytest.mark.parametrize("num_reqs,ranks_per_req", [(8, 1), (4, 2), (16, 1)])
def test_equal_requests_stay_local(num_reqs, ranks_per_req):
    query_lens = np.full(num_reqs, 16384 // num_reqs)
    context_lens = np.full(num_reqs, 153600)
    split = _local_split(query_lens, context_lens, 8, ATTN_KEYS, TOL)
    rows = _request_rows(split, query_lens)
    for per_rank in rows:
        assert sum(len(r) > 0 for r in per_rank) == ranks_per_req


@pytest.mark.parametrize("query_lens,context_lens", CASES)
@pytest.mark.parametrize("max_elems", [1 << 30, 1 << 22])
def test_chunks_cover_split_rows(query_lens, context_lens, max_elems):
    world = 8
    query_lens, context_lens = np.array(query_lens), np.array(context_lens)
    seq_lens = context_lens + query_lens
    split = _local_split(query_lens, context_lens, world, ATTN_KEYS, TOL)
    rows = _request_rows(split, query_lens)
    for q in range(len(query_lens)):
        assert sum(len(r) for r in rows[q]) == query_lens[q]
    for rank in range(world):
        covered = [[] for _ in query_lens]
        for req, qs in _rank_chunk_specs(
            seq_lens, query_lens, 1 << 30, max_elems, world, rank, rows
        ):
            for q in range(req.start, req.stop):
                own = rows[q][rank]
                covered[q].append(own[(own >= qs.start) & (own < qs.stop)])
        for q in range(len(query_lens)):
            got = np.concatenate(covered[q]) if covered[q] else np.empty(0, np.int64)
            assert np.array_equal(np.sort(got), rows[q][rank])
