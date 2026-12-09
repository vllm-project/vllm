# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GVA kernels against a PyTorch reference, on the layouts the GVA layer uses:
a paged cache with one row [v_0 .. v_{G-1}, k_rope] per token, and queries that
are strided views."""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.ops.triton_gva_decode import gva_decode_attention
from vllm.v1.attention.ops.triton_gva_prefill import gva_prefill_attention

if not current_platform.is_cuda():
    pytest.skip("GVA kernels need CUDA", allow_module_level=True)

H, G, D_H, D_R = 16, 4, 64, 16
SCALE = (64 + D_R) ** -0.5
ROW = G * D_H + D_R


def attention_ref(q_tilde, q_rope, v, k_rope, causal):
    """q_tilde [S, H, d_h], q_rope [S, H, d_r], v [N, G, d_h], k_rope [N, d_r]
    -> out [S, H, d_h] in fp32. causal: query i sees keys 0 .. N - S + i."""
    S, N = q_tilde.shape[0], v.shape[0]
    v = v.float().repeat_interleave(H // G, dim=1)  # [N, H, d_h]
    scores = torch.einsum("shd,nhd->hsn", q_tilde.float(), v)
    scores = scores + torch.einsum("shr,nr->hsn", q_rope.float(), k_rope.float())
    scores = scores * SCALE
    if causal:
        visible = torch.ones(S, N, dtype=torch.bool, device=v.device).tril(N - S)
        scores = scores.masked_fill(~visible, float("-inf"))
    return torch.einsum("hsn,nhd->shd", scores.softmax(-1), v)


@pytest.mark.parametrize("page_size", [16, 64, 128])
@pytest.mark.parametrize("num_splits", [None, 1, 3])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_gva_decode_paged(page_size, num_splits, dtype):
    torch.manual_seed(0)
    seq_lens = [1, 63, 64, 65, 300, 1000]
    max_pages = -(-max(seq_lens) // page_size)
    num_pages = len(seq_lens) * max_pages + 3
    kv_cache = torch.randn(num_pages, page_size, ROW, dtype=dtype, device="cuda")
    # Each request gets its own pages, in random order.
    pages = torch.randperm(num_pages, device="cuda")[: len(seq_lens) * max_pages]
    block_table = pages.view(len(seq_lens), max_pages).to(torch.int32)

    q = torch.randn(len(seq_lens), H, D_H + D_R, dtype=dtype, device="cuda")
    q_tilde, q_rope = q.split([D_H, D_R], dim=-1)  # strided views, as in the model
    v_cache = kv_cache[..., : G * D_H].unflatten(-1, (G, D_H))
    k_rope_cache = kv_cache[..., G * D_H :]
    out, _ = gva_decode_attention(
        q_tilde,
        q_rope,
        v_cache,
        k_rope_cache,
        torch.tensor(seq_lens, dtype=torch.int32, device="cuda"),
        SCALE,
        block_table=block_table,
        num_splits=num_splits,
    )

    for b, n in enumerate(seq_lens):
        rows = kv_cache[block_table[b].long()].flatten(0, 1)[:n]  # request b's tokens
        ref = attention_ref(
            q_tilde[b : b + 1],
            q_rope[b : b + 1],
            rows[:, : G * D_H].unflatten(-1, (G, D_H)),
            rows[:, G * D_H :],
            causal=False,
        )
        torch.testing.assert_close(out[b].float(), ref[0], atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("seq_len", [1, 17, 128, 300])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_gva_prefill(seq_len, dtype):
    torch.manual_seed(0)
    # One fused projection output per token, split into strided views.
    qkv = torch.randn(seq_len, H * (D_H + D_R) + G * D_H + D_R, dtype=dtype)
    q, v, k_rope = qkv.cuda().split([H * (D_H + D_R), G * D_H, D_R], dim=-1)
    q_tilde, q_rope = q.view(seq_len, H, D_H + D_R).split([D_H, D_R], dim=-1)
    v = v.view(seq_len, G, D_H)

    out = gva_prefill_attention(
        q_tilde[None], q_rope[None], v[None], k_rope[None], SCALE
    )[0]
    ref = attention_ref(q_tilde, q_rope, v, k_rope, causal=True)
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)
