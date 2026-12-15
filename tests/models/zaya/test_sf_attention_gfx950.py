# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The gfx950 single-forward decode attention kernel against dense attention with
the SF masks, on the packed paged cache layout the ROCm backends use."""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm gfx950 only"
)

VERIFY, CANVAS, HQ, HKV, D = 8, 16, 8, 2, 128


def reference(query, key, value, key_cache, value_cache, block_table, anchors, scale):
    """Verify row j: the cached prefix and verify rows 0..j. Canvas rows: the
    cached prefix, verify row 0 and every canvas row of the request."""
    num_requests = anchors.numel()
    verify_total = num_requests * VERIFY
    output = torch.empty_like(query)
    for r in range(num_requests):
        prefix = int(anchors[r])
        block_size = key_cache.shape[1]
        pages = block_table[r, : (prefix + block_size - 1) // block_size].long()
        cached_k = key_cache[pages].reshape(-1, HKV, D)[:prefix]
        cached_v = value_cache[pages].reshape(-1, HKV, D)[:prefix]
        rows_v = slice(r * VERIFY, (r + 1) * VERIFY)
        rows_c = slice(verify_total + r * CANVAS, verify_total + (r + 1) * CANVAS)
        keys = torch.cat([cached_k, key[rows_v], key[rows_c]]).float()
        values = torch.cat([cached_v, value[rows_v], value[rows_c]]).float()
        queries = torch.cat([query[rows_v], query[rows_c]]).float()
        visible = torch.zeros(VERIFY + CANVAS, keys.shape[0], dtype=torch.bool)
        visible[:, :prefix] = True
        for j in range(VERIFY):
            visible[j, prefix : prefix + j + 1] = True
        visible[VERIFY:, prefix] = True
        visible[VERIFY:, prefix + VERIFY :] = True
        visible = visible.to(query.device)
        kv_index = torch.arange(HQ, device=query.device) // (HQ // HKV)
        scores = torch.einsum("qhd,khd->hqk", queries, keys[:, kv_index]) * scale
        scores = scores.masked_fill(~visible, float("-inf"))
        attended = torch.einsum("hqk,khd->qhd", scores.softmax(-1), values[:, kv_index])
        output[rows_v] = attended[:VERIFY].to(query.dtype)
        output[rows_c] = attended[VERIFY:].to(query.dtype)
    return output


@pytest.mark.parametrize("aiter_layout", [False, True])
@pytest.mark.parametrize("block_size", [16, 64])
@pytest.mark.parametrize(
    "num_requests,max_prefix",
    [
        (1, 40),
        (1, 9000),
        (2, 4000),
        (4, 9000),
        (8, 300),
        (24, 2000),
        (32, 5000),
        (64, 700),
        (128, 1500),
    ],
)
def test_matches_dense_attention(num_requests, max_prefix, block_size, aiter_layout):
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("gfx950 only")
    from vllm.models.zaya.amd.rocm import split_kv_cache
    from vllm.models.zaya.amd.sf_attention import sf_attention

    torch.manual_seed(num_requests * 7919 + max_prefix)
    device = "cuda"
    anchors = torch.randint(0, max_prefix, (num_requests,), device=device)
    anchors[0] = max_prefix  # at least one request at the longest prefix
    pages_per_request = (max_prefix + block_size - 1) // block_size + 1
    num_pages = num_requests * pages_per_request + 3
    block_table = (
        torch.randperm(num_pages, device=device)[: num_requests * pages_per_request]
        .view(num_requests, pages_per_request)
        .to(torch.int32)
    )
    # The caches as rocm.split_kv_cache views them: [blocks, block, kv_heads,
    # head] views of ROCM_AITER_UNIFIED_ATTN's [blocks, 2, block, kv_heads,
    # head] or the other backends' [blocks, kv_heads, block, 2 * head]
    if aiter_layout:
        shape = (num_pages, 2, block_size, HKV, D)
    else:
        shape = (num_pages, HKV, block_size, 2 * D)
    cache = torch.randn(shape, device=device, dtype=torch.bfloat16)
    key_cache, value_cache = split_kv_cache(cache, D)
    rows = num_requests * (VERIFY + CANVAS)
    # Q, K and V as views of one projection row, like the CCA output
    qkv = torch.randn(rows, (HQ + 2 * HKV) * D, device=device, dtype=torch.bfloat16)
    query, key, value = (
        part.unflatten(1, (-1, D)) for part in qkv.split([HQ * D, HKV * D, HKV * D], -1)
    )
    scale = D**-0.5
    output = torch.empty(rows, HQ, D, device=device, dtype=torch.bfloat16)
    sf_attention(
        query,
        key,
        value,
        key_cache,
        value_cache,
        block_table,
        anchors,
        scale,
        output,
        max_requests=256,
    )
    expected = reference(
        query, key, value, key_cache, value_cache, block_table, anchors, scale
    )
    torch.testing.assert_close(output.float(), expected.float(), atol=2e-2, rtol=2e-2)
