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


@pytest.mark.parametrize("tp", [8, 16])
@pytest.mark.parametrize("packed", [False, True])
def test_dspark_qkv_checkpoint(tp, packed):
    """Load a synthetic Qwen3 DSpark checkpoint with uneven KV ownership."""
    from safetensors.torch import load, save

    from vllm.transformers_utils.configs.speculators.algos import update_dspark

    # Exercise a different GQA ratio from the 96/12 DFlash2 example.
    config = dict(num_attention_heads=48, num_key_value_heads=12, head_dim=4)
    update_dspark(
        dict(
            architectures=["Qwen3DSparkModel"],
            aux_hidden_state_layer_ids=[1, 3],
            markov_rank=4,
            enable_confidence_head=True,
        ),
        config,
    )
    assert config["architectures"] == ["Qwen3DSparkModel"]
    dim = config["head_dim"]
    layout = DFlashKVLayout(
        config["num_attention_heads"], config["num_key_value_heads"], tp
    )
    assert layout.local_heads == 3
    gen = torch.Generator().manual_seed(42)
    q, k, v = torch.randn(72 * dim, 8, generator=gen, dtype=torch.bfloat16).split(
        [48 * dim, 12 * dim, 12 * dim]
    )
    prefix = "layers.0.self_attn."
    weights = {"qkv": torch.cat([q, k, v])} if packed else {"q": q, "k": k, "v": v}
    checkpoint = load(
        save({f"{prefix}{key}_proj.weight": w for key, w in weights.items()})
    )
    q_rows = 48 * dim // tp
    for rank in range(tp):
        param = q.new_empty(q_rows + 6 * dim, 8)

        def load_query(dst, weight, shard, rank=rank):
            assert shard == "q"
            dst[:q_rows].copy_(weight.chunk(tp)[rank])

        for key in weights:
            layout.load_qkv(
                param,
                checkpoint[f"{prefix}{key}_proj.weight"],
                None if packed else key,
                rank=rank,
                dim=dim,
                original=load_query,
                copy_weight=torch.Tensor.copy_,
            )
        torch.testing.assert_close(param[:q_rows], q.chunk(tp)[rank])
        # Derive the expected head from each global query, independently
        # of the projection head count or replication factor.
        queries = torch.arange(48).chunk(tp)[rank]
        for local, full in zip(param[q_rows:].chunk(2), (k, v), strict=True):
            actual = local.view(3, dim, 8).repeat_interleave(queries.numel() // 3, 0)
            torch.testing.assert_close(actual, full.view(12, dim, 8)[queries // 4])


def test_dspark_checkpoint_shard_ids():
    """Only separate attention projections should acquire Q/K/V shard IDs."""
    from vllm.model_executor.models.qwen3_dspark import Qwen3DSparkModel

    prefix = "layers.0.self_attn."
    replicated = [
        "markov_head.markov_w1.weight",
        "markov_head.markov_w2.weight",
        "confidence_head.proj.weight",
        "confidence_head.proj.bias",
    ]
    names = [f"{prefix}{key}_proj.weight" for key in ("q", "k", "v", "qkv")]
    mapper = Qwen3DSparkModel.hf_to_vllm_mapper
    mapped = list(mapper.apply((name, torch.ones(1)) for name in names + replicated))
    assert [(name, getattr(w, "shard_id", None)) for name, w in mapped] == [
        *((f"{prefix}qkv_proj.weight", key) for key in ("q", "k", "v", None)),
        *((name, None) for name in replicated),
    ]
