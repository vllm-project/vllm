# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SM80 (Ampere) ReplicatedEmbedding and ShardedMarkovSampling."""

import types

import pytest
import torch

from vllm.models.deepseek_v41.nvidia.specialized_decode.embedding import (
    replicated as repl_mod,
)
from vllm.models.deepseek_v41.nvidia.specialized_decode.embedding.replicated import (
    ReplicatedEmbedding,
    embed_streams,
)
from vllm.models.deepseek_v41.nvidia.specialized_decode.sampling.sharded_markov import (
    RANK_DIM,
    unsupported_reason,
)
from vllm.platforms import current_platform


@pytest.mark.parametrize(
    ("capability", "expected_supported"),
    [((7, 5), False), ((8, 0), True), ((8, 6), True), ((9, 0), True), ((10, 0), True)],
)
def test_sharded_markov_capability_check(monkeypatch, capability, expected_supported):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: capability)
    vocab = 128
    embed = torch.empty(vocab, RANK_DIM, dtype=torch.bfloat16)
    head = torch.empty(vocab, RANK_DIM, dtype=torch.bfloat16)
    reason = unsupported_reason(
        world=8,
        vocab_size=vocab,
        num_steps=5,
        embed_weight=embed,
        head_weight=head,
        cache_dtype=torch.bfloat16,
    )
    if expected_supported:
        assert reason is None
    else:
        assert reason == "a GPU older than SM80"


def test_replicated_embedding_lookup_handles_oob():
    vocab, hidden, hc_mult = 64, 32, 4
    repl = object.__new__(ReplicatedEmbedding)
    repl.table = torch.randn(vocab, hidden, dtype=torch.bfloat16)
    repl.hc_mult = hc_mult

    ids = torch.tensor([-1, 0, 5, vocab, vocab + 3, vocab - 1], dtype=torch.int32)
    out = repl.lookup(ids)
    assert out.shape == (ids.numel(), hidden)
    assert out.dtype == torch.bfloat16
    assert torch.equal(out[0], torch.zeros(hidden, dtype=torch.bfloat16))
    assert torch.equal(out[1], repl.table[0])
    assert torch.equal(out[2], repl.table[5])
    assert torch.equal(out[3], torch.zeros(hidden, dtype=torch.bfloat16))
    assert torch.equal(out[4], torch.zeros(hidden, dtype=torch.bfloat16))
    assert torch.equal(out[5], repl.table[vocab - 1])


def test_replicated_embedding_refresh_preserves_data_ptr(monkeypatch):
    vocab, hidden = 64, 32
    repl = object.__new__(ReplicatedEmbedding)
    repl.table = torch.zeros(vocab, hidden, dtype=torch.bfloat16)
    repl._ranges = [(0, 32), (32, 64)]
    repl.hc_mult = 4

    peer_shard = torch.randn(32, hidden, dtype=torch.bfloat16)

    class _FakeGroup:
        rank_in_group = 0

        def broadcast(self, tensor: torch.Tensor, src: int) -> None:
            if src == 1:
                tensor.copy_(peer_shard)

    monkeypatch.setattr(repl_mod, "get_tp_group", lambda: _FakeGroup())
    local_shard = torch.randn(32, hidden, dtype=torch.bfloat16)
    embed = types.SimpleNamespace(weight=local_shard)

    ptr_before = repl.table.data_ptr()
    repl.refresh(embed)
    assert repl.table.data_ptr() == ptr_before
    assert torch.equal(repl.table[:32], local_shard)
    assert torch.equal(repl.table[32:], peer_shard)

    # A second reload updates values in place without reallocating self.table.
    local_shard.copy_(torch.randn(32, hidden, dtype=torch.bfloat16))
    peer_shard.copy_(torch.randn(32, hidden, dtype=torch.bfloat16))
    repl.refresh(embed)
    assert repl.table.data_ptr() == ptr_before
    assert torch.equal(repl.table[:32], local_shard)
    assert torch.equal(repl.table[32:], peer_shard)


@pytest.mark.skipif(
    not current_platform.is_cuda()
    or current_platform.get_device_capability() < (8, 0),
    reason="Requires NVIDIA SM80+",
)
def test_embed_streams_matches_lookup_on_cuda():
    vocab, hidden, hc_mult = 128, 256, 4
    repl = object.__new__(ReplicatedEmbedding)
    repl.table = torch.randn(vocab, hidden, dtype=torch.bfloat16, device="cuda")
    repl.hc_mult = hc_mult

    ids = torch.tensor([-2, 0, 17, vocab, 127], dtype=torch.int32, device="cuda")
    emb = torch.empty(ids.numel(), hidden, dtype=torch.bfloat16, device="cuda")
    streams = torch.empty(
        ids.numel(), hc_mult, hidden, dtype=torch.bfloat16, device="cuda"
    )
    embed_streams(ids, repl.table, emb, streams)

    ref = repl.lookup(ids)
    assert torch.equal(emb, ref)
    assert torch.equal(streams, ref.unsqueeze(1).expand(-1, hc_mult, -1).contiguous())
