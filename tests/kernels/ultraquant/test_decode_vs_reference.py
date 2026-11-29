# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the UltraQuant Triton unified-attention fallback."""

from __future__ import annotations

import pytest
import torch

from vllm.utils.torch_utils import set_random_seed
from vllm.v1.attention.ops.ultraquant.format import slot_size
from vllm.v1.attention.ops.ultraquant.reference import reference_ultraquant_attention
from vllm.v1.attention.ops.ultraquant.triton_store import ultraquant_store
from vllm.v1.attention.ops.ultraquant.triton_unified_attention import (
    ultraquant_unified_attention,
)

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA/HIP device"
)


def _build_paged_cache(key, value, block_size):
    batch_size, seq_len, num_kv_heads, head_size = key.shape
    blocks_per_seq = (seq_len + block_size - 1) // block_size
    kv_cache = torch.zeros(
        batch_size * blocks_per_seq,
        block_size,
        num_kv_heads,
        slot_size(head_size),
        dtype=torch.uint8,
        device=key.device,
    )
    block_table = torch.arange(
        batch_size * blocks_per_seq,
        dtype=torch.int32,
        device=key.device,
    ).view(batch_size, blocks_per_seq)
    slot_mapping = torch.arange(
        batch_size * blocks_per_seq * block_size,
        dtype=torch.int64,
        device=key.device,
    ).view(batch_size, -1)[:, :seq_len]
    ultraquant_store(
        key.reshape(-1, num_kv_heads, head_size),
        value.reshape(-1, num_kv_heads, head_size),
        kv_cache,
        slot_mapping.reshape(-1),
    )
    return kv_cache, block_table


def _attention_quality(actual: torch.Tensor, expected: torch.Tensor) -> dict:
    a = actual.float().reshape(-1)
    b = expected.float().reshape(-1)
    diff = (a - b).abs()
    return {
        "cos_sim": torch.nn.functional.cosine_similarity(a, b, dim=0).item(),
        "mean_abs": diff.mean().item(),
        "max_abs": diff.max().item(),
        "norm_ratio": (a.norm() / b.norm()).item(),
    }


def _unified_decode(query, kv_cache, block_table, seq_lens, scale, sinks=None):
    batch_size = query.shape[0]
    return ultraquant_unified_attention(
        query=query,
        kv_cache=kv_cache,
        block_table=block_table,
        seq_lens=seq_lens,
        query_start_loc=torch.arange(
            batch_size + 1, dtype=torch.int32, device=query.device
        ),
        scale=scale,
        max_query_len=1,
        max_seq_len=int(seq_lens.max().item()),
        sinks=sinks,
    )


@pytest.mark.parametrize("query_group_size", [6, 8])
def test_unified_decode_d256_matches_reference(query_group_size):
    """The D=256 fallback covers both target Qwen GQA layouts."""
    device = torch.device("cuda")
    set_random_seed(0xD256 + query_group_size)

    B, Hk, N, D = 2, 1, 256, 256
    Hq = query_group_size * Hk
    block_size = 32
    dtype = torch.bfloat16
    scale = D**-0.5

    query = torch.randn(B, Hq, D, dtype=dtype, device=device)
    key = torch.randn(B, N, Hk, D, dtype=dtype, device=device)
    value = torch.randn_like(key)
    kv_cache, block_table = _build_paged_cache(key, value, block_size)
    seq_lens = torch.full((B,), N, dtype=torch.int32, device=device)

    actual = _unified_decode(query, kv_cache, block_table, seq_lens, scale)
    expected = reference_ultraquant_attention(
        query=query,
        key=key,
        value=value,
        scale=scale,
    )

    quality = _attention_quality(actual, expected)
    assert quality["cos_sim"] > 0.98, quality
    assert quality["mean_abs"] < 0.08, quality
    assert quality["max_abs"] < 0.8, quality


@pytest.mark.parametrize("sink_val", [None, float("-inf"), -10000.0])
def test_unified_sliding_window_negative_logits_no_nan(sink_val):
    """All-masked earlier tiles must keep M=-inf rather than clamping M=0.0.

    Regression test: under sliding_window, later queries in a Q-block see an
    all-masked earlier KV tile before their first valid tile. Clamping the
    running max M to 0.0 causes exp(S - 0.0) underflow to 0 and NaN output
    when the valid tile has strongly negative logits.
    """
    device = torch.device("cuda")
    Hq, Hk, D = 8, 1, 256
    block_size = 32
    seq_len = 64
    q_len = 8
    sliding_window = 32
    scale = D**-0.5

    # Constant positive Q and negative K yield strongly negative logits (~ -6400)
    # on valid keys, while constant V=1.5 makes the exact output 1.5.
    query = torch.full((q_len, Hq, D), 20.0, dtype=torch.bfloat16, device=device)
    key = torch.full((1, seq_len, Hk, D), -20.0, dtype=torch.bfloat16, device=device)
    value = torch.full((1, seq_len, Hk, D), 1.5, dtype=torch.bfloat16, device=device)
    kv_cache, block_table = _build_paged_cache(key, value, block_size)

    seq_lens = torch.tensor([seq_len], dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, q_len], dtype=torch.int32, device=device)
    sinks = (
        torch.full((Hq,), sink_val, dtype=torch.float32, device=device)
        if sink_val is not None
        else None
    )

    out = ultraquant_unified_attention(
        query=query,
        kv_cache=kv_cache,
        block_table=block_table,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
        scale=scale,
        max_query_len=q_len,
        max_seq_len=seq_len,
        sliding_window=sliding_window,
        sinks=sinks,
    )
    assert torch.isfinite(out).all(), f"Non-finite output: {out}"
    torch.testing.assert_close(
        out.float(), torch.full_like(out.float(), 1.5), atol=5e-2, rtol=5e-2
    )


def test_unified_sliding_window_prefill_matches_reference():
    """Multi-token sliding-window prefill matches reference with negative logits."""
    device = torch.device("cuda")
    set_random_seed(0x5A17)

    Hq, Hk, D = 8, 1, 256
    block_size = 32
    seq_len = 96
    q_len = 8
    sliding_window = 32
    scale = D**-0.5

    # Shift Q and K in opposite directions so dot products are strongly negative
    # while keeping non-constant per-token variation across keys and values.
    query = torch.randn(q_len, Hq, D, dtype=torch.bfloat16, device=device) + 4.0
    key = torch.randn(1, seq_len, Hk, D, dtype=torch.bfloat16, device=device) - 4.0
    value = torch.randn(1, seq_len, Hk, D, dtype=torch.bfloat16, device=device)
    kv_cache, block_table = _build_paged_cache(key, value, block_size)

    seq_lens = torch.tensor([seq_len], dtype=torch.int32, device=device)
    query_start_loc = torch.tensor([0, q_len], dtype=torch.int32, device=device)

    actual = ultraquant_unified_attention(
        query=query,
        kv_cache=kv_cache,
        block_table=block_table,
        seq_lens=seq_lens,
        query_start_loc=query_start_loc,
        scale=scale,
        max_query_len=q_len,
        max_seq_len=seq_len,
        sliding_window=sliding_window,
    )
    assert torch.isfinite(actual).all()

    context_len = seq_len - q_len
    for qi in range(q_len):
        abs_pos = context_len + qi
        k_lo = max(0, abs_pos - sliding_window + 1)
        k_hi = abs_pos + 1
        expected_i = reference_ultraquant_attention(
            query=query[qi : qi + 1],
            key=key[:, k_lo:k_hi],
            value=value[:, k_lo:k_hi],
            scale=scale,
        )
        quality = _attention_quality(actual[qi : qi + 1], expected_i)
        assert quality["cos_sim"] > 0.98, (qi, quality)
        assert quality["mean_abs"] < 0.08, (qi, quality)


@pytest.mark.parametrize("use_sinks", [False, True])
def test_unified_3d_decode_sliding_window_matches_reference(use_sinks):
    """3D split-KV decode path with sliding_window matches reference."""
    device = torch.device("cuda")
    set_random_seed(0x3D5A + int(use_sinks))

    B, Hq, Hk, D = 1, 8, 1, 256
    block_size = 32
    seq_len = 1024
    sliding_window = 64
    scale = D**-0.5

    query = torch.randn(B, Hq, D, dtype=torch.bfloat16, device=device) + 4.0
    key = torch.randn(B, seq_len, Hk, D, dtype=torch.bfloat16, device=device) - 4.0
    value = torch.randn_like(key)
    kv_cache, block_table = _build_paged_cache(key, value, block_size)
    seq_lens = torch.full((B,), seq_len, dtype=torch.int32, device=device)
    # Match the sink scale to the shifted Q@K*scale (~ -256) so both sink and
    # KV values carry nontrivial softmax weight.
    sinks = (
        torch.full((Hq,), -256.0, dtype=torch.float32, device=device)
        if use_sinks
        else None
    )

    actual = ultraquant_unified_attention(
        query=query,
        kv_cache=kv_cache,
        block_table=block_table,
        seq_lens=seq_lens,
        query_start_loc=torch.arange(B + 1, dtype=torch.int32, device=device),
        scale=scale,
        max_query_len=1,
        max_seq_len=seq_len,
        sliding_window=sliding_window,
        sinks=sinks,
    )
    expected = reference_ultraquant_attention(
        query=query,
        key=key[:, -sliding_window:],
        value=value[:, -sliding_window:],
        scale=scale,
        sinks=sinks,
    )
    assert torch.isfinite(actual).all()
    quality = _attention_quality(actual, expected)
    assert quality["cos_sim"] > 0.98, quality
    assert quality["mean_abs"] < 0.08, quality
