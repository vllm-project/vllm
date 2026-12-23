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


@pytest.mark.parametrize("graph,mib", [(False, 48), (True, 2)])
@pytest.mark.parametrize("size", [4, 8, 16, 32])
def test_embedding_byte_limit(graph, mib, size):
    trace = []
    tokens = _MetaGroup(size // 2, trace)
    vocab = _MetaGroup(size, trace)
    tp = _MetaGroup(2, trace)
    for extra in (-1, 0, 1):
        trace.clear()
        width = (mib << 20) // (tokens.world_size * 2) + extra
        x = torch.empty(tokens.world_size, width, dtype=torch.bfloat16, device="meta")
        out = exchange.reduce_embedding(x, 1, tokens, vocab, tp, graph=graph)
        assert out.shape == (1, width)
        if extra > 0:
            assert trace == [("rs", size // 2), ("ar", 2)]
        else:
            assert trace == [("ar", size)]


@pytest.mark.parametrize("rows", [0, 1])
@pytest.mark.parametrize("graph,mib", [(False, 64), (True, 16)])
@pytest.mark.parametrize("size,dp", [(4, 2), (8, 2), (8, 4), (16, 2), (16, 8), (32, 4)])
def test_lm_head_gathered_byte_limit(rows, graph, mib, size, dp):
    trace = []
    vocab = _MetaGroup(size, trace)
    replicas = _MetaGroup(dp, trace)
    peers = _MetaGroup(size // dp, trace)
    staged = [("a2a", dp)] + ([("ag", size // dp)] if rows else [])
    # All ranks gather two padded rows per replica, even when locally idle.
    padded_rows = dp * 2
    for extra in (-1, 0, 1):
        trace.clear()
        width = (mib << 20) // (padded_rows * size * 4) + extra
        x = torch.empty(padded_rows, width, dtype=torch.float32, device="meta")
        with exchange.vocab_graph_context(graph):
            out = exchange.return_vocab_columns(x, rows, vocab, replicas, peers)
        assert out.shape == (rows, size * width)
        assert trace == ([("ag", size)] if extra <= 0 else staged)


@pytest.mark.parametrize("rows", [0, 2])
@pytest.mark.parametrize("graph,tp_size", [(False, 2), (True, 2), (False, 1)])
def test_embedding_folded_group(monkeypatch, rows, graph, tp_size):
    partial = torch.arange(12 * 5).view(12, 5).float()
    total = partial + 1
    monkeypatch.setattr(exchange, "_EMBED_ALL_REDUCE_BYTES", partial.nbytes)
    monkeypatch.setattr(exchange, "_GRAPH_EMBED_ALL_REDUCE_BYTES", partial.nbytes - 1)
    tokens = Mock(world_size=4, rank_in_group=2)
    vocab = Mock(world_size=4 * tp_size)
    tp = Mock(world_size=tp_size)
    vocab.all_reduce.return_value = total
    tokens.reduce_scatter.return_value = total[6:9]
    tp.all_reduce.side_effect = lambda x: x
    with exchange.vocab_graph_context(graph):
        out = exchange.reduce_embedding(partial, rows, tokens, vocab, tp)
    torch.testing.assert_close(out, total[6 : 6 + rows])
    if not rows:
        assert out.untyped_storage().nbytes() == 0
    folded = not graph and tp_size > 1
    assert vocab.all_reduce.call_count == int(folded)
    assert tokens.reduce_scatter.call_count == int(not folded)
    assert tp.all_reduce.call_count == int(not folded and tp_size > 1 and rows > 0)


@pytest.mark.parametrize("rows", [0, 2])
@pytest.mark.parametrize("gather", [False, True])
@pytest.mark.parametrize("capacity,cols", [(3, 5), (4, 8)])
def test_lm_head_shard_order(monkeypatch, rows, gather, capacity, cols):
    # Two DP replicas with two PCP x TP ranks each. Exercise both an
    # unaligned destination block and an exact 128-byte block.
    data = torch.arange(4 * 2 * capacity * cols, dtype=torch.float32)
    data = data.view(4, 2, capacity, cols)
    columns = data[3].flatten(0, 1)
    local = data[:, 1, :rows]
    vocab = Mock(world_size=4, rank_in_group=3)
    dp = Mock(world_size=2, rank_in_group=1)
    pcp_tp = Mock(world_size=2, rank_in_group=1)
    vocab.all_gather.return_value = data.reshape(-1, cols)
    dp.all_to_all_single.return_value = data[1::2, 1].reshape(-1, cols)
    pcp_tp.all_gather.return_value = local[[0, 2, 1, 3]].reshape(-1, cols)
    monkeypatch.setattr(
        exchange, "_LM_HEAD_ALL_GATHER_BYTES", data.nbytes if gather else 0
    )
    out = exchange.return_vocab_columns(columns, rows, vocab, dp, pcp_tp)
    torch.testing.assert_close(out, local.transpose(0, 1).reshape(rows, 4 * cols))
    if not rows:
        assert out.untyped_storage().nbytes() == 0
    assert vocab.all_gather.call_count == int(gather)
    vocab.all_to_all_single.assert_not_called()
    assert dp.all_to_all_single.call_count == int(not gather)
    assert pcp_tp.all_gather.call_count == int(not gather and rows > 0)


@pytest.mark.parametrize("rows", [0, 2, 3])
@pytest.mark.parametrize("mode", ["eager", "small", "graph", "capture", "aligned"])
def test_lm_head_staged_alignment(monkeypatch, rows, mode):
    # Two DP replicas with two PCP x TP ranks each. All DP ranks must
    # agree on the send size even when one replica has fewer active rows.
    capacity = 3
    width = 32 if mode == "aligned" else 5
    data = torch.arange(4 * 2 * capacity * width, dtype=torch.float32)
    data = data.view(4, 2, capacity, width)
    columns = data[3].flatten(0, 1)
    vocab = Mock(world_size=4, rank_in_group=3)
    dp = Mock(world_size=2, rank_in_group=1)
    peers = Mock(world_size=2, rank_in_group=1)
    length = capacity * width
    block = length + (-length % 32) if mode == "eager" else length
    monkeypatch.setattr(exchange, "_LM_HEAD_ALL_GATHER_BYTES", 0)
    monkeypatch.setattr(exchange, "_GRAPH_LM_HEAD_ALL_GATHER_BYTES", 0)
    monkeypatch.setattr(
        exchange, "_LM_HEAD_DP_ALIGN_BYTES", columns.nbytes // 2 + int(mode == "small")
    )

    def exchange_dp(send):
        actual = send.view(2, -1)
        assert actual.shape[1] == block
        torch.testing.assert_close(actual[:, :length], columns.view(2, length))
        assert not torch.count_nonzero(actual[:, length:])
        result = torch.full_like(actual, torch.nan)
        result[:, :length] = data[1::2, 1].reshape(2, length)
        return result.view_as(send)

    def gather_peers(local, dim):
        assert dim == 0
        size = block if rows == capacity else rows * width
        assert local.is_contiguous() and local.numel() == 2 * size
        actual = local.view(2, size)
        expected = data[1::2, 1, :rows].reshape(2, -1)
        torch.testing.assert_close(actual[:, : rows * width], expected)
        result = local.new_full((4, size), torch.nan)
        result[:, : rows * width] = data[[0, 2, 1, 3], 1, :rows].reshape(4, -1)
        return result.view(-1, local.shape[1])

    dp.all_to_all_single.side_effect = exchange_dp
    peers.all_gather.side_effect = gather_peers
    with exchange.vocab_graph_context(mode == "capture"):
        output = exchange.return_vocab_columns(
            columns, rows, vocab, dp, peers, graph=mode == "graph"
        )
    expected = data[:, 1, :rows].transpose(0, 1).reshape(rows, 4 * width)
    torch.testing.assert_close(output, expected)
    assert dp.all_to_all_single.call_count == 1
    assert peers.all_gather.call_count == int(rows > 0)
    if not rows:
        assert output.untyped_storage().nbytes() == 0


@pytest.mark.parametrize("single_peer", [True, False])
def test_lm_head_pure_dp_keeps_original_blocks(monkeypatch, single_peer):
    monkeypatch.setattr(exchange, "_LM_HEAD_DP_ALIGN_BYTES", 0)
    dp = Mock(world_size=2)
    peers = Mock(world_size=1) if single_peer else None
    columns = torch.arange(6 * 5).view(6, 5)
    received = columns + 1
    dp.all_to_all_single.return_value = received
    output = exchange.return_vocab_columns(columns, 2, dp, dp, peers)
    assert dp.all_to_all_single.call_args.args[0] is columns
    expected = torch.cat((received[:2], received[3:5]), dim=-1)
    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize("graph", [False, True])
def test_dynamic_vocab_exchange(monkeypatch, graph):
    # Exercise each byte threshold with symbolic sizes. The local stand-ins
    # keep communication out of the fullgraph test.
    trace = []
    peers = _MetaGroup(2, trace)
    vocab = _MetaGroup(4, trace)
    # At four rows per replica both collectives reach their inclusive limit.
    prefix = "_GRAPH_" if graph else "_"
    input_bytes = 2 * 4 * 5 * 4
    monkeypatch.setattr(exchange, prefix + "EMBED_ALL_REDUCE_BYTES", input_bytes)
    monkeypatch.setattr(exchange, prefix + "LM_HEAD_ALL_GATHER_BYTES", 4 * input_bytes)
    monkeypatch.setattr(exchange, "_LM_HEAD_DP_ALIGN_BYTES", 0)

    def run(x):
        rows = x.shape[0] // 2
        return (
            exchange.reduce_embedding(x, rows, peers, vocab, peers, graph=graph),
            exchange.return_vocab_columns(x, rows, vocab, peers, peers, graph=graph),
        )

    compiled = torch.compile(run, backend="eager", fullgraph=True, dynamic=True)
    for rows in (3, 4, 5, 3):
        trace.clear()
        local = torch.arange(rows * 5, dtype=torch.float32).view(rows, 5)
        embedding, logits = compiled(local.repeat(2, 1))
        torch.testing.assert_close(embedding, local)
        torch.testing.assert_close(logits, local.repeat(1, 4))
        if rows <= 4:
            assert trace == [("ar", 4), ("ag", 4)]
        else:
            assert trace == [("rs", 2), ("ar", 2), ("a2a", 2), ("ag", 2)]
