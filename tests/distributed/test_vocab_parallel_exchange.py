# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check collective order, row ownership and padding without an accelerator."""

from unittest.mock import Mock

import pytest
import torch

from vllm.model_executor.layers import vocab_parallel_exchange as exchange


class _MetaGroup:
    """Propagate collective shapes without allocating full vocabulary tensors."""

    rank_in_group = 0

    def __init__(self, size, trace):
        self.world_size = size
        self.trace = trace

    def all_gather(self, x, dim):
        self.trace.append(("ag", self.world_size))
        return torch.cat([x] * self.world_size, dim=dim)

    def all_to_all_single(self, x):
        self.trace.append(("a2a", self.world_size))
        return x

    def all_reduce(self, x):
        self.trace.append(("ar", self.world_size))
        return x

    def reduce_scatter(self, x, dim):
        self.trace.append(("rs", self.world_size))
        return x.chunk(self.world_size, dim)[0]


@pytest.mark.parametrize("rows", [0, 2, 3])
@pytest.mark.parametrize("capacity,cols", [(3, 5), (4, 8)])
def test_lm_head_shard_order(rows, capacity, cols):
    data = torch.arange(4 * 2 * capacity * cols, dtype=torch.float32)
    data = data.view(4, 2, capacity, cols)
    columns = data[3].flatten(0, 1)
    local = data[:, 1, :rows]
    vocab = Mock(world_size=4, rank_in_group=3)
    dp = Mock(world_size=2, rank_in_group=1)
    pcp_tp = Mock(world_size=2, rank_in_group=1)
    dp.all_to_all_single.return_value = data[1::2, 1].reshape(-1, cols)
    pcp_tp.all_gather.return_value = local[[0, 2, 1, 3]].reshape(-1, cols)
    out = exchange.return_vocab_columns(columns, rows, vocab, dp, pcp_tp)
    torch.testing.assert_close(out, local.transpose(0, 1).reshape(rows, 4 * cols))
    if not rows:
        assert out.untyped_storage().nbytes() == 0
    dp.all_to_all_single.assert_called_once()
    assert pcp_tp.all_gather.call_count == int(rows > 0)


@pytest.mark.parametrize("single_peer", [True, False])
def test_lm_head_pure_dp_keeps_original_blocks(single_peer):
    dp = Mock(world_size=2)
    peers = Mock(world_size=1) if single_peer else None
    columns = torch.arange(6 * 5).view(6, 5)
    received = columns + 1
    dp.all_to_all_single.return_value = received
    output = exchange.return_vocab_columns(columns, 2, dp, dp, peers)
    assert dp.all_to_all_single.call_args.args[0] is columns
    expected = torch.cat((received[:2], received[3:5]), dim=-1)
    torch.testing.assert_close(output, expected)


def test_dynamic_vocab_exchange():
    trace = []
    peers = _MetaGroup(2, trace)
    vocab = _MetaGroup(4, trace)

    def run(x):
        rows = x.shape[0] // 2
        return (
            exchange.reduce_embedding(x, rows, peers, peers),
            exchange.return_vocab_columns(x, rows, vocab, peers, peers),
        )

    compiled = torch.compile(run, backend="eager", fullgraph=True, dynamic=True)
    for rows in (3, 4, 5, 3):
        trace.clear()
        local = torch.arange(rows * 5, dtype=torch.float32).view(rows, 5)
        embedding, logits = compiled(local.repeat(2, 1))
        torch.testing.assert_close(embedding, local)
        torch.testing.assert_close(logits, local.repeat(1, 4))
        assert trace == [("rs", 2), ("ar", 2), ("a2a", 2), ("ag", 2)]
