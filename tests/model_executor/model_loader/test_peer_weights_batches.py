# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RDMA read batching in the unified Mooncake mover."""

from vllm.preload.weight_seed.mooncake import _split_batches


def test_batches_split_large_transfers_and_cover_every_byte():
    transfers = [(1000, 5000, 10), (2000, 6000, 3), (3000, 7000, 0)]
    batches = _split_batches(transfers, limit=4)
    assert all(sum(n for _, _, n in b) <= 4 for b in batches)
    pieces = [t for b in batches for t in b]
    assert pieces[:3] == [(1000, 5000, 4), (1004, 5004, 4), (1008, 5008, 2)]
    assert batches[-1] == [(2000, 6000, 3)]
    assert sum(n for _, _, n in pieces) == 13


def test_small_transfers_share_a_batch():
    assert _split_batches([(0, 0, 1), (8, 8, 2), (16, 16, 1)], limit=4) == [
        [(0, 0, 1), (8, 8, 2), (16, 16, 1)]
    ]
