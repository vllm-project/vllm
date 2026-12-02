# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSA indexer prefill logits budget: `KernelConfig.sparse_indexer_max_logits_mb`
and the in-place BF16 budget of the "deep_select" prefill top-k."""

import pytest
import torch

from tests.v1.attention.utils import create_vllm_config
from tests.v1.core.utils import new_kv_cache_group
from vllm.config.kernel import sparse_indexer_max_logits_bytes
from vllm.v1.attention.backends.mla import indexer as indexer_module
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerMetadataBuilder,
    prefill_logits_budget_bytes,
    prefill_logits_reserved_bytes,
)
from vllm.v1.kv_cache_interface import MLAAttentionSpec, get_block_table_width

MiB = 1 << 20


def test_max_logits_bytes_field_overrides_env(monkeypatch):
    from vllm import envs
    from vllm.config import KernelConfig

    monkeypatch.setattr(envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", 512)
    assert sparse_indexer_max_logits_bytes(None) == 512 * MiB
    assert sparse_indexer_max_logits_bytes(KernelConfig()) == 512 * MiB
    assert sparse_indexer_max_logits_bytes(
        KernelConfig(sparse_indexer_max_logits_mb=2048)
    ) == (2048 * MiB)


def test_reservation_and_budget_math():
    budget = 512 * MiB
    # FP32 logits: the reservation is the budget, never enlarged.
    assert prefill_logits_reserved_bytes(budget, torch.float32) == budget
    assert prefill_logits_budget_bytes(budget, torch.float32, True) == budget
    # BF16 logits: the logits plus their FP32 copy.
    reserved = prefill_logits_reserved_bytes(budget, torch.bfloat16)
    assert reserved == budget // 4 * 6
    assert prefill_logits_budget_bytes(budget, torch.bfloat16, False) == budget
    # Ranked in place: 3x the FP32-counted logits fill the same reservation.
    in_place = prefill_logits_budget_bytes(budget, torch.bfloat16, True)
    assert in_place == 3 * budget
    assert in_place // 4 * 2 == reserved


def _builder(vllm_config):
    kv_cache_spec = MLAAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
    )
    group = new_kv_cache_group(["layer"], kv_cache_spec)
    max_num_blocks = group.max_num_blocks_per_req(vllm_config, 1024)
    return DeepseekV32IndexerMetadataBuilder(
        kv_cache_spec=kv_cache_spec,
        layer_names=["dummy"],
        vllm_config=vllm_config,
        device=torch.device("cpu"),
        block_table_width=get_block_table_width(max_num_blocks, 64),
    )


@pytest.mark.parametrize("in_place", [False, True])
@pytest.mark.parametrize("max_logits_mb", [None, 64])
def test_builder_prefill_chunks_fit_the_reservation(
    dist_init, monkeypatch, in_place, max_logits_mb
):
    """Each prefill chunk's logits (with the top-k's FP32 copy when it takes
    one) fit the reservation the memory profile made for one chunk; with a
    top-k that ranks BF16 logits in place the chunks use all of it. The chunks
    carry the budget they were planned with."""
    from vllm import envs

    monkeypatch.setattr(
        indexer_module, "prefill_topk_ranks_bf16_in_place", lambda cfg: in_place
    )
    vllm_config = create_vllm_config(max_model_len=1024)
    vllm_config.kernel_config.sparse_indexer_max_logits_mb = max_logits_mb
    builder = _builder(vllm_config)

    budget = (
        envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB if max_logits_mb is None else 64
    ) * MiB
    reserved = prefill_logits_reserved_bytes(budget, torch.bfloat16)
    bytes_per_logit = 2 if in_place else 2 + 4
    assert builder.max_prefill_logits_bytes == (3 * budget if in_place else budget)

    # A long prompt split by rows, then short requests packed together.
    seq_lens = torch.tensor([234_368, 9_975, 1_689, 16_384, 40_000])
    query_lens = torch.tensor([5_564, 3_200, 1_689, 6_409, 3])
    chunks = builder._split_indexer_prefill_chunks(
        seq_lens, query_lens, 10**12, builder.max_prefill_logits_bytes
    )
    covered = 0
    for req_slice, query_slice in chunks:
        rows = query_slice.stop - query_slice.start
        width = int(seq_lens[req_slice].max())
        assert rows * width * bytes_per_logit <= reserved
        covered += rows
    assert covered == int(query_lens.sum())
    # The largest chunk is one row short of overflowing the reservation.
    rows_per_chunk = chunks[0][1].stop - chunks[0][1].start
    assert (rows_per_chunk + 1) * 234_368 * bytes_per_logit > reserved


def test_in_place_budget_needs_explicit_deep_select(monkeypatch):
    """Only the explicit "deep_select" top-k (also the "trtllm_gvr2" alias)
    with BF16 logits on SM100 without DCP/PCP enlarges the budget; "auto"
    keeps the stock budget."""
    from vllm.model_executor.layers import indexer_topk
    from vllm.platforms import current_platform

    monkeypatch.setattr(indexer_topk, "deep_select_built", lambda: True)
    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        current_platform, "is_device_capability_family", lambda major: major == 100
    )
    vllm_config = create_vllm_config(
        max_model_len=1024, hf_config_override={"index_topk": 2048}
    )
    vllm_config.attention_config.indexer_logits_dtype = "bfloat16"
    check = indexer_module.prefill_topk_ranks_bf16_in_place

    vllm_config.kernel_config.sparse_indexer_topk_backend = "auto"
    assert not check(vllm_config)
    vllm_config.kernel_config.sparse_indexer_topk_backend = "deep_select"
    assert check(vllm_config)
    vllm_config.attention_config.indexer_logits_dtype = "float32"
    assert not check(vllm_config)
    vllm_config.attention_config.indexer_logits_dtype = "bfloat16"
    vllm_config.parallel_config.decode_context_parallel_size = 2
    assert not check(vllm_config)
    vllm_config.parallel_config.decode_context_parallel_size = 1
    monkeypatch.setattr(indexer_topk, "deep_select_built", lambda: False)
    assert not check(vllm_config)


def test_chunk_logits_schedule_is_built_once_per_row_window(monkeypatch):
    """The cost-balanced schedule depends on the step's metadata alone: the
    first DSA layer builds it per (row window, K rows, heads) and later layers
    reuse it from the chunk."""
    from types import SimpleNamespace

    from vllm.model_executor.layers import sparse_attn_indexer as sai

    calls = []

    def fake_metadata(ks, ke, num_kv_tokens, num_heads):
        calls.append((ks.tolist(), ke.tolist(), num_kv_tokens, num_heads))
        return torch.tensor([len(calls)])

    monkeypatch.setattr(sai, "get_mqa_logits_metadata", fake_metadata)
    chunk = SimpleNamespace(logits_inputs={})
    ks = torch.tensor([0, 0, 5, 5], dtype=torch.int32)
    ke = torch.tensor([3, 4, 9, 10], dtype=torch.int32)
    first = sai._chunk_logits_schedule(chunk, slice(0, 2), ks[:2], ke[:2], 10, 64)
    again = sai._chunk_logits_schedule(chunk, slice(0, 2), ks[:2], ke[:2], 10, 64)
    other = sai._chunk_logits_schedule(chunk, slice(2, 4), ks[2:], ke[2:], 10, 64)
    heads = sai._chunk_logits_schedule(chunk, slice(0, 2), ks[:2], ke[:2], 10, 32)
    assert again is first
    assert len(calls) == 3
    assert calls[0] == ([0, 0], [3, 4], 10, 64)
    assert calls[1] == ([5, 5], [9, 10], 10, 64)
    assert not torch.equal(other, first) and not torch.equal(heads, first)


def test_prefill_chunk_metadata_defaults():
    """Chunks planned elsewhere keep the default budget (0) and start with an
    empty per-step cache of their own."""
    import dataclasses

    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerPrefillChunkMetadata,
    )

    fields = {
        f.name: f for f in dataclasses.fields(DeepseekV32IndexerPrefillChunkMetadata)
    }
    assert fields["max_logits_bytes"].default == 0
    assert fields["logits_inputs"].default_factory is dict
