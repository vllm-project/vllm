# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.v1.worker.gpu.spec_decode.dflash.kv_sharding import (
    DFlashKVLayout,
    draft_kv_group_indices,
)


@pytest.mark.parametrize(
    ("q", "kv", "tp", "physical"),
    [
        (96, 12, 8, 24),
        (96, 12, 16, 48),
        (24, 6, 4, 12),
        (96, 12, 4, 12),
        (32, 4, 8, 4),
        (32, 1, 8, 1),
    ],
)
def test_query_ownership(q, kv, tp, physical):
    layout = DFlashKVLayout(q, kv, tp)
    assert layout.projection_heads == physical
    ids = torch.arange(kv).repeat_interleave(4)
    local = [layout.local_kv(ids, rank, 4).view(-1, 4)[:, 0] for rank in range(tp)]
    actual = torch.cat(local).repeat_interleave(q // (tp * layout.local_heads))
    torch.testing.assert_close(actual, torch.arange(q) // (q // kv))


@pytest.mark.parametrize("tp", [8, 16])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("bias", [False, True])
def test_qkv_load_and_context_cache(tp, packed, bias):
    layout = DFlashKVLayout(96, 12, tp)
    dim = 4
    tail = () if bias else (8,)
    src = torch.arange(120 * dim * (1 if bias else 8)).reshape(120 * dim, *tail).float()
    q, k, v = src.split((96 * dim, 12 * dim, 12 * dim))
    local_q = 96 * dim // tp
    reference = []
    for rank in range(tp):
        param = torch.empty(local_q + 6 * dim, *tail)

        def query_loader(dst, w, shard, rank=rank):
            assert shard == "q"
            dst[:local_q].copy_(w.chunk(tp)[rank])

        shards = [(None, src)] if packed else [("q", q), ("k", k), ("v", v)]
        for shard, w in shards:
            layout.load_qkv(
                param,
                w,
                shard,
                rank=rank,
                dim=dim,
                original=query_loader,
                copy_weight=torch.Tensor.copy_,
            )
        torch.testing.assert_close(param[:local_q], q.chunk(tp)[rank])
        # The context writer consumes the two slices after the query rows.
        context = param[local_q:].reshape(2, 3, dim, *tail)
        reference.append(context.repeat_interleave(96 // tp // 3, dim=1))
    expected = (
        torch.stack((k, v)).reshape(2, 12, dim, *tail).repeat_interleave(8, dim=1)
    )
    torch.testing.assert_close(torch.cat(reference, dim=1), expected)


@pytest.mark.parametrize("tp", [8, 16])
def test_sharded_attention_matches_unsharded(tp):
    """Check the local KV cache layout against full grouped-query attention."""
    layout = DFlashKVLayout(96, 12, tp)
    generator = torch.Generator().manual_seed(42)
    query = torch.randn(96, 2, 8, generator=generator)
    key, value = torch.randn(2, 12, 5, 8, generator=generator)

    def attend(q, k, v):
        copies = q.size(0) // k.size(0)
        return torch.nn.functional.scaled_dot_product_attention(
            q, k.repeat_interleave(copies, 0), v.repeat_interleave(copies, 0)
        )

    local = [
        attend(q, layout.local_kv(key, rank, 1), layout.local_kv(value, rank, 1))
        for rank, q in enumerate(query.chunk(tp))
    ]
    torch.testing.assert_close(torch.cat(local), attend(query, key, value))


def test_mixed_cache_groups():
    groups = [["main", "loop"], ["d1", "d3"], ["indexer"], ["d0", "d2", "d4"]]
    names = [f"d{i}" for i in range(5)]
    assert draft_kv_group_indices(names, [1, 3], groups) == [1, 0, 1, 0, 1]
    with pytest.raises(ValueError, match="Missing"):
        draft_kv_group_indices(names, [3], groups)
    groups[1].append("d0")
    with pytest.raises(ValueError, match="Multiple"):
        draft_kv_group_indices(names, [1, 3], groups)


def test_invalid_layout():
    with pytest.raises(ValueError, match="divisible"):
        DFlashKVLayout(96, 13, 8)
    with pytest.raises(ValueError, match="divisible"):
        DFlashKVLayout(96, 12, 7)
    with pytest.raises(ValueError, match="projection size"):
        DFlashKVLayout(96, 12, 8).local_kv(torch.zeros(11, 2), 0, 1)
