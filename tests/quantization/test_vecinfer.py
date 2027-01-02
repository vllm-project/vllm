# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.layers.quantization.vecinfer.codec import (
    compute_smooth_factors,
    transform_keys,
    transform_queries,
    vq_decode,
    vq_encode,
)


@pytest.mark.parametrize("num_heads,num_kv_heads", [(4, 4), (8, 2)])
def test_transform_preserves_attention_scores(num_heads, num_kv_heads):
    """Smoothing and rotation must leave q.k unchanged for every GQA head."""
    torch.manual_seed(0)
    head_dim, num_tokens = 64, 16
    q = torch.randn(num_tokens, num_heads, head_dim)
    k = torch.randn(num_tokens, num_kv_heads, head_dim)
    k[..., 3] *= 50
    smooth = compute_smooth_factors(k)

    group = num_heads // num_kv_heads
    k_per_q = k.repeat_interleave(group, dim=1)
    k_t_per_q = transform_keys(k, smooth).repeat_interleave(group, dim=1)
    expected = torch.einsum("qhd,khd->hqk", q, k_per_q)
    actual = torch.einsum("qhd,khd->hqk", transform_queries(q, smooth), k_t_per_q)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-3)


def test_window_holds_short_sequences_and_ages_the_oldest_token():
    from vllm.model_executor.layers.quantization.vecinfer.window import RecentWindow

    window = RecentWindow(window=4)
    keys = torch.arange(6 * 2 * 3, dtype=torch.float32).view(6, 2, 3)
    values = keys + 100
    assert window.append(keys[:3], values[:3]) is None
    assert len(window) == 3
    aged = window.append(keys[3:], values[3:])
    assert aged is not None
    aged_k, aged_v = aged
    assert torch.equal(aged_k, keys[:2])
    assert torch.equal(aged_v, values[:2])
    held_k, held_v = window.tensors()
    assert torch.equal(held_k, keys[2:])
    assert torch.equal(held_v, values[2:])


def test_window_attention_matches_full_precision_when_nothing_ages_out():
    from vllm.model_executor.layers.quantization.vecinfer.codec import (
        compute_smooth_factors,
        kmeans,
    )
    from vllm.model_executor.layers.quantization.vecinfer.reference import (
        attention_with_window,
    )

    torch.manual_seed(0)
    tokens, heads, head_dim = 8, 2, 8
    q = torch.randn(tokens, heads, head_dim)
    k = torch.randn(tokens, heads, head_dim)
    v = torch.randn(tokens, heads, head_dim)
    smooth = compute_smooth_factors(k)
    codebook = kmeans(torch.randn(512, 4), 16, num_iters=2)
    out = attention_with_window(q, k, v, smooth, codebook, codebook, window=tokens)
    expected = (
        torch.nn.functional.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0),
            k.transpose(0, 1).unsqueeze(0),
            v.transpose(0, 1).unsqueeze(0),
            is_causal=True,
        )
        .squeeze(0)
        .transpose(0, 1)
    )
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-4)


def test_window_attention_quantizes_only_tokens_that_age_out():
    from vllm.model_executor.layers.quantization.vecinfer.codec import (
        compute_smooth_factors,
        kmeans,
    )
    from vllm.model_executor.layers.quantization.vecinfer.reference import (
        attention_with_window,
        quantize_keys,
        quantize_values,
    )

    torch.manual_seed(1)
    tokens, heads, head_dim, window = 6, 2, 8, 2
    q = torch.randn(tokens, heads, head_dim)
    k = torch.randn(tokens, heads, head_dim)
    v = torch.randn(tokens, heads, head_dim)
    smooth = compute_smooth_factors(k)
    codebook = kmeans(torch.randn(512, 4), 16, num_iters=2)
    out = attention_with_window(q, k, v, smooth, codebook, codebook, window=window)

    # Last query sees tokens [0, tokens-window) quantized and the tail raw.
    split = tokens - window
    key = torch.cat([quantize_keys(k[:split], smooth, codebook), k[split:]], dim=0)
    value = torch.cat([quantize_values(v[:split], codebook), v[split:]], dim=0)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q[-1].unsqueeze(1),
        key.transpose(0, 1),
        value.transpose(0, 1),
    ).squeeze(1)
    torch.testing.assert_close(out[-1], expected, rtol=1e-4, atol=1e-4)
    full = torch.nn.functional.scaled_dot_product_attention(
        q[-1].unsqueeze(1), k.transpose(0, 1), v.transpose(0, 1)
    ).squeeze(1)
    assert not torch.allclose(out[-1], full, rtol=1e-3, atol=1e-3)


def test_vq_roundtrip_returns_nearest_centroid():
    torch.manual_seed(0)
    codebook = torch.randn(256, 4)
    codes = torch.randint(0, 256, (3, 2, 32), dtype=torch.uint8)
    x = vq_decode(codes, codebook) + 1e-4 * torch.randn(3, 2, 128)
    assert torch.equal(vq_encode(x, codebook), codes)
