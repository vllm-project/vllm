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


def test_vq_roundtrip_returns_nearest_centroid():
    torch.manual_seed(0)
    codebook = torch.randn(256, 4)
    codes = torch.randint(0, 256, (3, 2, 32), dtype=torch.uint8)
    x = vq_decode(codes, codebook) + 1e-4 * torch.randn(3, 2, 128)
    assert torch.equal(vq_encode(x, codebook), codes)
