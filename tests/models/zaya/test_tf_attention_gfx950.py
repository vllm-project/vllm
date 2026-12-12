# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The gfx950 TF attention kernel against a PyTorch reference: each request's
rows attend to its cached prefix (64-token blocks read as 16-token pages) and,
under the verify (causal) or draft (seeded root) mask, to the step's own K/V.
Prefixes run from empty to past the 32-chunk cap; rows per request vary."""

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(), reason="ROCm gfx950 only"
)

HEADS, KV_HEADS, D, BLOCK = 8, 2, 128, 64


def reference(
    query,
    key,
    value,
    key_cache,
    value_cache,
    block_table,
    starts,
    prefix,
    seed_root,
    scale,
):
    out = torch.zeros_like(query, dtype=torch.float32)
    for r in range(prefix.numel()):
        a, b, n = int(starts[r]), int(starts[r + 1]), int(prefix[r])
        if a == b:
            continue
        positions = torch.arange(n, device=query.device)
        blocks = block_table[r, positions // BLOCK].long()
        k = torch.cat([key_cache[blocks, positions % BLOCK], key[a:b]]).float()
        v = torch.cat([value_cache[blocks, positions % BLOCK], value[a:b]]).float()
        rows = torch.arange(b - a, device=query.device)
        if seed_root:
            own = (rows[:, None] != 0) | (rows[None, :] == 0)
        else:
            own = rows[None, :] <= rows[:, None]
        mask = torch.cat([own.new_ones(b - a, n), own], 1)
        k = k.repeat_interleave(HEADS // KV_HEADS, 1)
        v = v.repeat_interleave(HEADS // KV_HEADS, 1)
        scores = torch.einsum("qhd,khd->hqk", query[a:b].float(), k) * scale
        scores = scores.masked_fill(~mask, float("-inf"))
        out[a:b] = torch.einsum("hqk,khd->qhd", scores.softmax(-1), v)
    return out


@pytest.mark.parametrize(
    "seed_root,rows", [(False, [16, 16, 9, 16, 0, 16]), (True, [17] * 5 + [0])]
)
@torch.inference_mode()
def test_matches_reference(seed_root, rows):
    from vllm.models.zaya.amd import tf_attention
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("gfx950 only")
    torch.manual_seed(0)
    prefix = torch.tensor(
        [0, 37, 4096, 20000, 0, 700], device="cuda", dtype=torch.int32
    )
    num_reqs = prefix.numel()
    max_blocks = (131072 + BLOCK - 1) // BLOCK
    num_blocks = int(sum((int(n) + BLOCK - 1) // BLOCK for n in prefix)) + 8
    cache = torch.randn(num_blocks, 2, BLOCK, KV_HEADS, D, device="cuda").bfloat16()
    key_cache, value_cache = cache[:, 0], cache[:, 1]
    block_table = torch.zeros(num_reqs, max_blocks, dtype=torch.int32, device="cuda")
    order = torch.randperm(num_blocks, device="cuda").int()
    used = 0
    for r, n in enumerate(prefix.tolist()):
        count = (n + BLOCK - 1) // BLOCK
        block_table[r, :count] = order[used : used + count]
        used += count
    starts = torch.zeros(num_reqs + 1, dtype=torch.int32, device="cuda")
    starts[1:] = torch.tensor(rows, device="cuda").cumsum(0)
    tokens = int(starts[-1])
    qkv = torch.randn(tokens, (HEADS + 2 * KV_HEADS) * D, device="cuda").bfloat16()
    query, key, value = (
        x.unflatten(1, (-1, D))
        for x in qkv.split([HEADS * D, KV_HEADS * D, KV_HEADS * D], 1)
    )
    output = torch.full_like(query, float("nan"))
    assert tf_attention.supports(max(rows), query, key_cache)
    tf_attention.tf_attention(
        query,
        key,
        value,
        key_cache,
        value_cache,
        tf_attention.page_table(block_table, key_cache),
        starts,
        prefix,
        D**-0.5,
        output,
        max(rows),
        seed_root,
    )
    expected = reference(
        query,
        key,
        value,
        key_cache,
        value_cache,
        block_table,
        starts,
        prefix,
        seed_root,
        D**-0.5,
    )
    torch.testing.assert_close(output.float(), expected, atol=2e-2, rtol=2e-2)
