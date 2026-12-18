# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ROCM_AITER_FA with a drafter whose KV geometry differs from the target
model's (#64680)."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.attention import Attention
from vllm.platforms import current_platform
from vllm.v1.attention.backends import rocm_aiter_fa
from vllm.v1.attention.backends.rocm_aiter_fa import (
    AiterChunkContextMetadata,
    AiterFlashAttentionChunkPrefillMetadata,
    AiterFlashAttentionImpl,
    AiterFlashAttentionMetadata,
    AiterFlashAttentionMetadataBuilder,
)
from vllm.v1.kv_cache_interface import AttentionSpec

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm-specific tests"
)

# The drafter's KV geometry; the target model below has 1 KV head of size 128.
NUM_KV_HEADS = 2
HEAD_SIZE = 64


def _make_builder(
    monkeypatch: pytest.MonkeyPatch, vllm_config
) -> AiterFlashAttentionMetadataBuilder:
    layer = Attention.__new__(Attention)
    torch.nn.Module.__init__(layer)
    layer.impl = AiterFlashAttentionImpl.__new__(AiterFlashAttentionImpl)
    layer.impl.sliding_window = (-1, -1)
    layer.impl.num_heads = 8
    layer.impl.num_kv_heads = NUM_KV_HEADS
    layer.impl.head_size = HEAD_SIZE
    layer.impl.scale = 0.125
    layer.impl.alibi_slopes = None
    layer.impl.sinks = None
    layer.impl.kv_cache_dtype = "auto"
    layer.impl.use_fp8_extend_query = False
    layer.impl._fast_verify = False
    layer.kv_sharing_target_layer_name = None
    layer.kv_cache_update_bypass = False
    monkeypatch.setattr(
        vllm_config.compilation_config,
        "static_forward_context",
        {"drafter_attn": layer},
    )
    monkeypatch.setattr(
        vllm_config,
        "model_config",
        SimpleNamespace(
            dtype=torch.bfloat16,
            get_num_attention_heads=lambda _: 16,
            get_num_kv_heads=lambda _: 1,
            get_head_size=lambda: 128,
        ),
    )
    drafter_spec = AttentionSpec(
        block_size=16,
        num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE,
        dtype=torch.bfloat16,
    )
    return AiterFlashAttentionMetadataBuilder(
        drafter_spec, ["drafter_attn"], vllm_config, torch.device("cpu")
    )


def test_builder_sizes_workspace_from_kv_cache_spec(
    monkeypatch: pytest.MonkeyPatch, default_vllm_config
) -> None:
    builder = _make_builder(monkeypatch, default_vllm_config)
    assert builder.num_heads_kv == NUM_KV_HEADS
    assert builder.headdim == HEAD_SIZE
    assert tuple(builder.extend_workspace.shape[2:]) == (NUM_KV_HEADS, HEAD_SIZE)


def test_extend_forward_without_context_chunks(
    monkeypatch: pytest.MonkeyPatch, default_vllm_config
) -> None:
    """An extend step with no cached context blocks returns the suffix output."""
    builder = _make_builder(monkeypatch, default_vllm_config)
    impl = default_vllm_config.compilation_config.static_forward_context[
        "drafter_attn"
    ].impl
    expected_out = torch.randn(4, 4, HEAD_SIZE, dtype=torch.bfloat16)
    expected_lse = torch.randn(4, 4, dtype=torch.float32)
    monkeypatch.setattr(
        rocm_aiter_fa.rocm_aiter_ops,
        "flash_attn_varlen_func",
        lambda **_: (expected_out, expected_lse),
    )
    chunk_meta = AiterChunkContextMetadata(
        workspace=builder.extend_workspace,
        cu_seq_lens_chunk=torch.zeros((0, 2), dtype=torch.int32),
        max_seq_lens=[],
        chunk_starts=torch.zeros((0, 1), dtype=torch.int32),
        token_to_batch=torch.zeros((0, 0), dtype=torch.int32),
        total_token_per_batch=[],
        num_chunks=0,
        swa_metadata=None,
    )
    attn_meta = AiterFlashAttentionMetadata(
        num_actual_tokens=4,
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
        max_seq_len=4,
        seq_lens=torch.tensor([4], dtype=torch.int32),
        slot_mapping=torch.arange(4, dtype=torch.int64),
        block_table=torch.zeros((1, 1), dtype=torch.int32),
        causal=True,
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=0,
        num_extends=1,
        num_extend_tokens=4,
        decode_metadata=None,
        prefill_metadata=None,
        extend_metadata=AiterFlashAttentionChunkPrefillMetadata(
            max_query_len=4,
            max_seq_len=4,
            query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
            chunk_context_metadata=chunk_meta,
        ),
        k_scale=None,
        v_scale=None,
    )
    kv = torch.zeros(4, NUM_KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    kv_cache = torch.zeros(1, 16, NUM_KV_HEADS, HEAD_SIZE, dtype=torch.bfloat16)
    output = torch.zeros_like(expected_out)
    impl.extend_forward(
        attn_metadata=attn_meta,
        query=expected_out,
        key=kv,
        value=kv,
        key_cache=kv_cache,
        value_cache=kv_cache,
        output=output,
        cu_seqlens_q=torch.tensor([0, 4], dtype=torch.int32),
        max_seqlen_q=4,
        max_seqlen_k=4,
        seq_lens=torch.tensor([4], dtype=torch.int32),
        block_table=torch.zeros((1, 1), dtype=torch.int32),
        slot_mapping=torch.arange(4, dtype=torch.int64),
        k_scale=torch.ones(1, dtype=torch.float32),
        v_scale=torch.ones(1, dtype=torch.float32),
        q_scale=torch.ones(1, dtype=torch.float32),
    )
    torch.testing.assert_close(output, expected_out)
