# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Candidate indexer configuration without loading model weights."""

import os

import pytest
import torch

from vllm.engine.arg_utils import EngineArgs
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda()
    or not current_platform.is_device_capability_family(90),
    reason="Requires an SM90 GPU",
)


@pytest.mark.parametrize(
    "options,expected",
    [
        pytest.param({}, True, id="default"),
        pytest.param(
            {"attention_config": {"indexer_sparse_logits": False}},
            False,
            id="disabled",
        ),
        pytest.param(
            {"attention_config": {"indexer_sparse_logits": True}},
            True,
            id="enabled",
        ),
        pytest.param(
            {"hf_overrides": {"candidate_topk_blocks": 3}},
            True,
            id="candidate-geometry",
        ),
        pytest.param(
            {"hf_overrides": {"index_n_heads": 16}},
            True,
            id="head-geometry",
        ),
        pytest.param(
            {"attention_config": {"indexer_kv_dtype": "mxfp4"}},
            True,
            id="cache-validation",
        ),
        pytest.param(
            {
                "tensor_parallel_size": 2,
                "decode_context_parallel_size": 2,
                "nnodes": 2,
            },
            False,
            id="decode-cp",
        ),
        pytest.param(
            {"prefill_context_parallel_size": 2, "nnodes": 2},
            False,
            id="prefill-cp",
        ),
    ],
)
def test_candidate_indexer_default_respects_support_and_override(options, expected):
    """Enable by platform and overrides; leave kernel constraints to the backend."""
    config = EngineArgs(
        model=os.getenv("MODEL_NAME", "deepseek-ai/DeepSeek-V4.1-Flash"),
        tokenizer_mode="deepseek_v41",
        language_model_only=True,
        max_model_len=4096,
        **options,
    ).create_engine_config()
    assert config.attention_config.indexer_sparse_logits is expected


def test_candidate_indexer_microbatching_respects_model_runner_validation():
    """Text-only mode retains the multimodal architecture's microbatching limit."""
    args = EngineArgs(
        model=os.getenv("MODEL_NAME", "deepseek-ai/DeepSeek-V4.1-Flash"),
        tokenizer_mode="deepseek_v41",
        language_model_only=True,
        max_model_len=4096,
        ubatch_size=2,
        hf_overrides={"engram_layer_ids": []},
        all2all_backend="deepep_high_throughput",
    )
    with pytest.raises(ValueError, match="dual batch overlap with multimodal models"):
        args.create_engine_config()


def _indexer_window(start: int, end: int, *, reuse: bool):
    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerPrefillChunkMetadata,
    )

    rows = torch.arange(start, end, dtype=torch.int32)
    empty = torch.empty(0, dtype=torch.int32)
    return DeepseekV32IndexerPrefillChunkMetadata(
        block_table=empty,
        cu_seqlen_ks=torch.zeros_like(rows),
        cu_seqlen_ke=rows + 23,
        cu_seq_lens=empty,
        token_to_seq=empty,
        total_seq_lens=262144,
        max_seqlen_k=262144,
        token_start=start,
        token_end=end,
        num_reqs=1,
        skip_kv_gather=reuse,
    )


def test_local_prefill_keeps_bounds_and_gathers_once():
    from vllm.models.deepseek_v41.nvidia.prefill_windows import (
        PrefillRowShard,
        local_windows,
    )
    from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerPrefillMetadata

    p = DeepseekV32IndexerPrefillMetadata(
        [
            _indexer_window(0, 6, reuse=False),
            _indexer_window(6, 12, reuse=True),
            _indexer_window(12, 15, reuse=True),
        ]
    )
    # The middle shard crosses a global cut. The last starts in a continuation.
    for rank in (1, 2):
        shard = PrefillRowShard(0, [5, 5, 5], rank)
        (c,) = local_windows(p, shard).chunks
        assert (c.token_start, c.token_end) == (shard.start, shard.stop)
        assert not c.skip_kv_gather
        assert c.cu_seqlen_ke.tolist() == list(range(shard.start + 23, shard.stop + 23))
    assert p.chunks[1].skip_kv_gather and p.chunks[0].token_end == 6


def test_local_prefill_excludes_mixed_repartitioned_or_separate_gathers():
    from dataclasses import replace

    from vllm.models.deepseek_v41.nvidia.prefill_windows import eligible
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.row_shard import (
        RowShardedPrefillMetadata,
    )
    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerMetadata,
        DeepseekV32IndexerPrefillMetadata,
        dense_logits_rows,
    )

    cap = dense_logits_rows(262144)
    first = _indexer_window(0, cap, reuse=False)
    last = _indexer_window(cap, 2 * cap, reuse=True)
    p = DeepseekV32IndexerPrefillMetadata([first, last], 524288)
    empty = torch.empty(0, dtype=torch.int32)
    meta = DeepseekV32IndexerMetadata(empty, 524288, empty, 0, 0, 1, 2 * cap, prefill=p)
    assert eligible(meta, cap, 0)
    assert not eligible(meta, 2 * cap + 1, 0)
    assert not eligible(meta, cap, 524289)
    assert not eligible(replace(meta, num_prefills=2), cap, 0)
    assert not eligible(replace(meta, num_decodes=1), cap, 0)
    assert not eligible(
        replace(meta, prefill=replace(p, shardq_gather_indices=empty)), cap, 0
    )
    sharded = RowShardedPrefillMetadata.of(p, [cap, cap])
    assert not eligible(replace(meta, prefill=sharded), cap, 0)
    last.skip_kv_gather = False
    assert not eligible(meta, cap, 0)


def test_single_call_per_rank_requires_uniform_windows_and_exact_fit():
    from dataclasses import replace

    from vllm.models.deepseek_v41.nvidia.prefill_windows import eligible
    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerMetadata,
        DeepseekV32IndexerPrefillMetadata,
        dense_logits_rows,
    )

    cap = dense_logits_rows(262144)
    chunks = [_indexer_window(i * cap, (i + 1) * cap, reuse=i > 0) for i in range(8)]
    p = DeepseekV32IndexerPrefillMetadata(chunks, 524288)
    empty = torch.empty(0, dtype=torch.int32)
    meta = DeepseekV32IndexerMetadata(empty, 524288, empty, 0, 0, 1, cap * 8, prefill=p)
    assert eligible(meta, 1024, 0)
    extra = _indexer_window(8 * cap, 8 * cap + 1, reuse=True)
    overflow = replace(p, chunks=[*chunks, extra])
    assert not eligible(
        replace(meta, num_prefill_tokens=cap * 8 + 1, prefill=overflow), 1024, 0
    )
    chunks[1] = _indexer_window(cap, 2 * cap - 1, reuse=True)
    chunks[2] = _indexer_window(2 * cap - 1, 3 * cap, reuse=True)
    assert not eligible(meta, 1024, 0)


def test_single_call_per_rank_with_smaller_planned_windows():
    from vllm.models.deepseek_v41.nvidia.prefill_windows import (
        PrefillRowShard,
        eligible,
        local_windows,
    )
    from vllm.v1.attention.backends.mla.indexer import (
        DeepseekV32IndexerMetadata,
        DeepseekV32IndexerPrefillMetadata,
    )

    # An uneven TP8 split can span three globally aligned windows.
    rows, stride = 4063, 312
    chunks = [
        _indexer_window(i, min(i + stride, rows), reuse=i > 0)
        for i in range(0, rows, stride)
    ]
    p = DeepseekV32IndexerPrefillMetadata(chunks, 524288)
    empty = torch.empty(0, dtype=torch.int32)
    meta = DeepseekV32IndexerMetadata(empty, 524288, empty, 0, 0, 1, rows, prefill=p)
    assert eligible(meta, 1024, 0)
    for rank in range(8):
        shard = PrefillRowShard(0, [508] * 7 + [507], rank)
        (chunk,) = local_windows(p, shard).chunks
        assert not chunk.skip_kv_gather
        assert (chunk.token_start, chunk.token_end) == (shard.start, shard.stop)
        torch.testing.assert_close(
            chunk.cu_seqlen_ke,
            torch.arange(shard.start, shard.stop, dtype=torch.int32) + 23,
        )


def test_windowed_prefill_mp_transfer_eligibility():
    from dataclasses import replace

    from vllm.config.kv_transfer import KVTransferConfig
    from vllm.models.deepseek_v41.nvidia.prefill_windows import _supports_kv_transfer

    cfg = KVTransferConfig(
        kv_connector="LMCacheMPConnector",
        kv_connector_module_path="lmcache.integration.vllm.lmcache_mp_connector",
        kv_role="kv_both",
        kv_connector_extra_config={"lmcache.mp.mp_transfer_mode": "lmcache_driven"},
    )
    assert _supports_kv_transfer(None)
    assert _supports_kv_transfer(cfg)
    for field, value in (
        ("kv_role", "kv_producer"),
        ("kv_role", "kv_consumer"),
        ("kv_connector", "MultiConnector"),
        ("kv_connector_module_path", "custom"),
        ("kv_connector_module_path", None),
        ("kv_connector_extra_config", {}),
        ("kv_connector_extra_config", {"lmcache.mp.mp_transfer_mode": "engine_driven"}),
        ("kv_load_failure_policy", "recompute"),
        ("enable_permute_local_kv", True),
        ("enable_kv_checksum", True),
    ):
        assert not _supports_kv_transfer(replace(cfg, **{field: value}))
