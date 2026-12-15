# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for FlyDSL length-balanced GQA=8 HD=128 BF16-KV DSpark SW attention."""

import importlib.util

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.ops.flydsl_kernels import gqa_dspark_hd128

HD = gqa_dspark_hd128.HD
GQA = gqa_dspark_hd128.GQA
PAGES = gqa_dspark_hd128.PAGE_SIZES


def _on_gfx950_with_flydsl() -> bool:
    if not current_platform.is_rocm() or importlib.util.find_spec("flydsl") is None:
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


requires_gfx950 = pytest.mark.skipif(
    not _on_gfx950_with_flydsl(), reason="needs gfx950 and FlyDSL"
)


def _make_cache(num_pages: int, kv_heads: int, page: int, device: str):
    k = torch.zeros(
        (num_pages, page, kv_heads, HD), dtype=torch.bfloat16, device=device
    )
    v = torch.zeros(
        (num_pages, page, kv_heads, HD), dtype=torch.bfloat16, device=device
    )
    return k, v


def _reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    scale: float,
    ql: int,
    window: int,
    causal: bool,
) -> torch.Tensor:
    n = seq_lens.numel()
    page = k.shape[1]
    out = torch.empty_like(q)
    for b in range(n):
        L = int(seq_lens[b])
        pages = block_table[b, : (L + page - 1) // page].long()
        kb = k[pages].reshape(-1, k.shape[2], HD)[:L].float()
        vb = v[pages].reshape(-1, v.shape[2], HD)[:L].float()
        kb = kb.repeat_interleave(GQA, dim=1)
        vb = vb.repeat_interleave(GQA, dim=1)
        qb = q[b * ql : (b + 1) * ql].float()
        scores = torch.einsum("qhd,khd->hqk", qb, kb) * scale
        q_pos = torch.arange(L - ql, L, device=q.device)[:, None]
        k_pos = torch.arange(L, device=q.device)[None, :]
        mask = k_pos < (q_pos - window + 1)
        if causal:
            mask = mask | (k_pos > q_pos)
        scores = scores.masked_fill(mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out[b * ql : (b + 1) * ql] = torch.einsum("hqk,khd->qhd", probs, vb).to(q.dtype)
    return out


def test_layout_supported_checks_bf16_pages_and_strides():
    q = torch.zeros((8, GQA * 2, HD), dtype=torch.bfloat16)
    sl = torch.tensor([256], dtype=torch.int32)
    bt = torch.zeros((1, 16), dtype=torch.int32)
    for page in PAGES:
        k, v = _make_cache(16, 2, page, "cpu")
        assert gqa_dspark_hd128.layout_supported(q, k, v, q.clone(), sl, bt)

    k, v = _make_cache(16, 2, 16, "cpu")
    assert not gqa_dspark_hd128.layout_supported(q.float(), k, v, q.clone(), sl, bt)
    assert not gqa_dspark_hd128.layout_supported(q, k, v, q.clone(), sl.long(), bt)
    k_fp8 = torch.zeros((16, 16, 2, HD), dtype=torch.float8_e4m3fn)
    assert not gqa_dspark_hd128.layout_supported(q, k_fp8, k_fp8, q.clone(), sl, bt)


@requires_gfx950
@pytest.mark.parametrize("causal", [True, False])
@pytest.mark.parametrize("ql", [1, 8, 9])
@pytest.mark.parametrize("page", [16, 64])
def test_fast_dspark_hd128_matches_reference(causal: bool, ql: int, page: int):
    kvh = 1
    window = 512
    gen = torch.Generator(device="cuda").manual_seed(123 + ql * 31 + page + int(causal))
    seq_lens = torch.tensor([ql, 193, 600, 1500], dtype=torch.int32, device="cuda")
    n = seq_lens.numel()
    max_pages = int((seq_lens.max().item() + page - 1) // page)
    total_pages = n * max_pages
    k, v = _make_cache(total_pages, kvh, page, "cuda")
    k.copy_(
        (torch.randn(k.shape, device="cuda", generator=gen) * 0.5).to(torch.bfloat16)
    )
    v.copy_(
        (torch.randn(v.shape, device="cuda", generator=gen) * 0.5).to(torch.bfloat16)
    )
    block_table = torch.arange(total_pages, dtype=torch.int32, device="cuda").reshape(
        n, max_pages
    )
    q = (torch.randn((n * ql, GQA * kvh, HD), device="cuda", generator=gen) * 0.5).to(
        torch.bfloat16
    )
    out = torch.empty_like(q)
    scale = HD**-0.5

    cached = gqa_dspark_hd128.fast_dspark_hd128(
        q, k, v, out, seq_lens, block_table, scale, ql, window, causal=causal
    )
    assert cached is not None
    out2 = torch.empty_like(q)
    cached2 = gqa_dspark_hd128.fast_dspark_hd128(
        q,
        k,
        v,
        out2,
        seq_lens,
        block_table,
        scale,
        ql,
        window,
        causal=causal,
        cached_map=cached,
    )
    assert cached2 is cached
    assert torch.equal(out, out2)

    ref = _reference(q, k, v, seq_lens, block_table, scale, ql, window, causal)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
