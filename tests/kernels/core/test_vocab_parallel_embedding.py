# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the fused vocab-parallel embedding kernel
(`vllm._custom_ops.vocab_parallel_embedding`).

The guarantee: the kernel is a drop-in for the TP > 1 embedding path, i.e. it
returns bit-exactly what mask + shift + gather + `masked_fill_` returns on
each rank, and summing the per-rank outputs (what the all-reduce does)
reconstructs a full-table lookup.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
    get_masked_input_and_mask,
    pad_vocab_size,
)
from vllm.model_executor.model_loader.reload.meta import capture_layer_to_meta
from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

from vllm import _custom_ops as ops

requires_cuda = pytest.mark.skipif(
    not current_platform.is_cuda_alike(),
    reason="the fused vocab-parallel embedding kernel requires CUDA or ROCm",
)


def _shard_indices(vocab_size, org_vocab_size, tp_rank, tp_size, pad=64):
    return VocabParallelEmbedding._get_indices(
        pad_vocab_size(vocab_size, pad),
        pad_vocab_size(org_vocab_size, pad),
        vocab_size,
        org_vocab_size,
        tp_rank,
        tp_size,
    )


def _reference(input_ids, weight, si):
    """The path the kernel replaces."""
    masked_input, input_mask = get_masked_input_and_mask(
        input_ids,
        si.org_vocab_start_index,
        si.org_vocab_end_index,
        si.num_org_vocab_padding,
        si.added_vocab_start_index,
        si.added_vocab_end_index,
    )
    out = torch.nn.functional.embedding(masked_input.long(), weight)
    return out.masked_fill_(input_mask.unsqueeze(-1), 0)


def _fused(input_ids, weight, si):
    return ops.vocab_parallel_embedding(
        input_ids,
        weight,
        si.org_vocab_start_index,
        si.org_vocab_end_index,
        si.num_org_vocab_padding,
        si.added_vocab_start_index,
        si.added_vocab_end_index,
    )


def _shard(full_table, si, rows_per_rank, dtype):
    """Lay a rank's rows out the way the weight loader does."""
    weight = torch.zeros(rows_per_rank, full_table.shape[1], dtype=dtype, device="cuda")
    num_org = si.org_vocab_end_index - si.org_vocab_start_index
    weight[:num_org] = full_table[si.org_vocab_start_index : si.org_vocab_end_index]
    added_at = num_org + si.num_org_vocab_padding
    num_added = si.added_vocab_end_index - si.added_vocab_start_index
    weight[added_at : added_at + num_added] = full_table[
        si.added_vocab_start_index : si.added_vocab_end_index
    ]
    return weight


@requires_cuda
@torch.inference_mode()
@pytest.mark.parametrize("tp_size", [2, 4, 8])
@pytest.mark.parametrize(
    "vocab_size,org_vocab_size", [(128256, 128256), (32256, 32000)]
)
@pytest.mark.parametrize("hidden", [4096, 3584])
@pytest.mark.parametrize("id_dtype", [torch.int32, torch.int64])
def test_matches_masked_gather(tp_size, vocab_size, org_vocab_size, hidden, id_dtype):
    """Every rank's partial output is bit-exact with the eager path, including
    the added-vocab (LoRA) rows and the ids owned by another rank."""
    set_random_seed(7)
    dtype = torch.bfloat16
    rows = pad_vocab_size(vocab_size, 64) // tp_size
    full_table = torch.randn(pad_vocab_size(vocab_size, 64), hidden, dtype=dtype).cuda()
    ids = torch.randint(0, vocab_size, (257,), dtype=id_dtype, device="cuda")

    for tp_rank in range(tp_size):
        si = _shard_indices(vocab_size, org_vocab_size, tp_rank, tp_size)
        weight = _shard(full_table, si, rows, dtype)
        torch.testing.assert_close(
            _fused(ids, weight, si), _reference(ids, weight, si), atol=0.0, rtol=0.0
        )


@requires_cuda
@torch.inference_mode()
@pytest.mark.parametrize("tp_size", [2, 8])
def test_rank_sum_is_full_lookup(tp_size):
    """What the all-reduce sees: the partials add up to a full-table lookup."""
    set_random_seed(11)
    vocab_size, org_vocab_size, hidden = 32256, 32000, 2048
    dtype = torch.bfloat16
    rows = pad_vocab_size(vocab_size, 64) // tp_size
    full_table = torch.randn(pad_vocab_size(vocab_size, 64), hidden, dtype=dtype).cuda()
    # Ids from both the base and the added (LoRA) range.
    ids = torch.randint(0, vocab_size, (129,), dtype=torch.int32, device="cuda")
    ids[:16] = torch.randint(
        org_vocab_size, vocab_size, (16,), dtype=torch.int32, device="cuda"
    )

    total = torch.zeros(ids.shape[0], hidden, dtype=dtype, device="cuda")
    for tp_rank in range(tp_size):
        si = _shard_indices(vocab_size, org_vocab_size, tp_rank, tp_size)
        total += _fused(ids, _shard(full_table, si, rows, dtype), si)

    torch.testing.assert_close(total, full_table[ids.long()], atol=0.0, rtol=0.0)


@pytest.mark.parametrize("vocab_size,org_vocab_size", [(128, 128), (144, 120)])
def test_get_masked_input_and_mask_tensor_bounds(vocab_size, org_vocab_size):
    """0-d tensor shard bounds match Python int bounds across all TP ranks."""
    tp_size = 4
    ids = torch.arange(vocab_size, dtype=torch.int64)

    for tp_rank in range(tp_size):
        si = _shard_indices(vocab_size, org_vocab_size, tp_rank, tp_size, pad=16)
        int_masked, int_mask = get_masked_input_and_mask(
            ids,
            si.org_vocab_start_index,
            si.org_vocab_end_index,
            si.num_org_vocab_padding,
            si.added_vocab_start_index,
            si.added_vocab_end_index,
        )
        tensor_masked, tensor_mask = get_masked_input_and_mask(
            ids,
            torch.tensor(si.org_vocab_start_index, dtype=torch.int64),
            torch.tensor(si.org_vocab_end_index, dtype=torch.int64),
            torch.tensor(si.num_org_vocab_padding, dtype=torch.int64),
            torch.tensor(si.added_vocab_start_index, dtype=torch.int64),
            torch.tensor(si.added_vocab_end_index, dtype=torch.int64),
        )
        assert torch.equal(tensor_masked, int_masked)
        assert torch.equal(tensor_mask, int_mask)


def test_shard_index_buffers_registration_and_reload_meta(monkeypatch):
    """Shard index buffers are non-persistent, skipped by meta reload, and
    omitted on ParallelLMHead and TP=1 embeddings."""
    import vllm.model_executor.layers.vocab_parallel_embedding as vpe

    buffer_names = (
        "org_vocab_start_index",
        "org_vocab_end_index",
        "num_org_vocab_padding",
        "added_vocab_start_index",
        "added_vocab_end_index",
    )
    tp2_group = SimpleNamespace(rank_in_group=1, world_size=2)

    emb_tp1 = VocabParallelEmbedding(128, 16, disable_tp=True)
    for name in buffer_names:
        assert not hasattr(emb_tp1, name)

    monkeypatch.setattr(vpe, "get_tensor_model_parallel_rank", lambda: 1)
    monkeypatch.setattr(vpe, "get_tensor_model_parallel_world_size", lambda: 2)
    lm_head = ParallelLMHead(128, 16)
    for name in buffer_names:
        assert not hasattr(lm_head, name)

    emb_tp2 = VocabParallelEmbedding(
        144, 16, org_num_embeddings=120, parallel_group=tp2_group
    )
    if emb_tp2.use_fused_embedding:
        for name in buffer_names:
            assert not hasattr(emb_tp2, name)
    else:
        state_keys = set(emb_tp2.state_dict().keys())
        _, meta_buffers = capture_layer_to_meta(emb_tp2)
        for name in buffer_names:
            buf = getattr(emb_tp2, name)
            assert isinstance(buf, torch.Tensor)
            assert buf.dtype == torch.int64
            assert buf.item() == getattr(emb_tp2.shard_indices, name)
            assert name not in state_keys
            assert name not in meta_buffers


@requires_cuda
@torch.inference_mode()
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("use_fused", [False, True])
def test_embedding_optionally_reduces_output(dtype, use_fused, default_vllm_config):
    """SP's deferred reduction preserves masked contributions and their dtype."""
    with torch.device("cuda"):
        values = torch.arange(128 * 16).reshape(128, 16)
        table = ((values % 29 - 14) / 16).to(dtype)
        ids = torch.tensor([0, 63, 64, 127, 12])
        expected = table[ids].float()
        for rank in range(2):
            local = expected.clone()
            local[ids // 64 != rank] = 0
            remote = (expected - local).to(dtype)
            group = Mock(world_size=2, rank_in_group=rank)
            # Model the other vocabulary owner's contribution, including FP8 bytes.
            group.all_reduce.side_effect = lambda output, remote=remote: (
                output + remote.view(output.dtype)
            )
            for reduce_results in (True, False):
                embedding = VocabParallelEmbedding(
                    128,
                    16,
                    params_dtype=dtype,
                    parallel_group=group,
                    reduce_results=reduce_results,
                )
                embedding.use_fused_embedding = use_fused
                embedding.weight_loader(embedding.get_parameter("weight"), table)
                actual = embedding(ids)
                assert actual.dtype == dtype
                torch.testing.assert_close(
                    actual.float(),
                    expected if reduce_results else local,
                    atol=0,
                    rtol=0,
                )
