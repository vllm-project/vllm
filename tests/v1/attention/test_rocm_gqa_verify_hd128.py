# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for FlyDSL length-balanced GQA=8 HD=128 BF16-Q + FP8-KV verify attention."""

import importlib.util

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.ops.flydsl_kernels import gqa_verify_hd128

HD = gqa_verify_hd128.HD
GQA = gqa_verify_hd128.GQA
PAGES = gqa_verify_hd128.PAGE_SIZES


def _on_gfx950_with_flydsl() -> bool:
    if not current_platform.is_rocm() or importlib.util.find_spec("flydsl") is None:
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


requires_gfx950 = pytest.mark.skipif(
    not _on_gfx950_with_flydsl(), reason="needs gfx950 and FlyDSL"
)


def _make_cache(num_pages: int, kv_heads: int, page: int, device: str):
    pool = torch.zeros(
        (num_pages, kv_heads, page, 2 * HD), dtype=torch.float8_e4m3fn, device=device
    )
    k = pool[..., :HD].permute(0, 2, 1, 3)
    v = pool[..., HD:].permute(0, 2, 1, 3)
    return pool, k, v


def _reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    scale: float,
    k_scale: float,
    v_scale: float,
    ql: int,
) -> torch.Tensor:
    n = seq_lens.numel()
    page = k.shape[1]
    out = torch.empty_like(q)
    for b in range(n):
        L = int(seq_lens[b])
        pages = block_table[b, : (L + page - 1) // page].long()
        kb = k[pages].reshape(-1, k.shape[2], HD)[:L].float() * k_scale
        vb = v[pages].reshape(-1, v.shape[2], HD)[:L].float() * v_scale
        kb = kb.repeat_interleave(GQA, dim=1)
        vb = vb.repeat_interleave(GQA, dim=1)
        qb = q[b * ql : (b + 1) * ql].float()
        scores = torch.einsum("qhd,khd->hqk", qb, kb) * scale
        q_pos = torch.arange(L - ql, L, device=q.device)[:, None]
        k_pos = torch.arange(L, device=q.device)[None, :]
        scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out[b * ql : (b + 1) * ql] = torch.einsum("hqk,khd->qhd", probs, vb).to(q.dtype)
    return out


def test_layout_supported_checks_page_dtype_and_strides():
    q = torch.zeros((9, GQA * 2, HD), dtype=torch.bfloat16)
    sl = torch.tensor([128], dtype=torch.int32)
    bt = torch.zeros((1, 8), dtype=torch.int32)
    for page in PAGES:
        _, k, v = _make_cache(8, 2, page, "cpu")
        assert gqa_verify_hd128.layout_supported(q, k, v, q.clone(), sl, bt)

    _, k_bad, v_bad = _make_cache(8, 2, 16, "cpu")
    assert not gqa_verify_hd128.layout_supported(
        q.float(), k_bad, v_bad, q.clone(), sl, bt
    )
    assert not gqa_verify_hd128.layout_supported(
        q, k_bad, v_bad, q.clone(), sl.long(), bt
    )
    k_bf16 = torch.zeros((8, 16, 2, HD), dtype=torch.bfloat16)
    assert not gqa_verify_hd128.layout_supported(q, k_bf16, k_bf16, q.clone(), sl, bt)


@requires_gfx950
@pytest.mark.parametrize("ql", [1, 5, 9])
@pytest.mark.parametrize("page", [16, 64])
@pytest.mark.parametrize("kvh", [1, 2])
def test_fast_verify_hd128_matches_reference(ql: int, page: int, kvh: int):
    gen = torch.Generator(device="cuda").manual_seed(42 + ql * 17 + page + kvh)
    seq_lens = torch.tensor([ql, 73, 519, 2048], dtype=torch.int32, device="cuda")
    n = seq_lens.numel()
    max_pages = int((seq_lens.max().item() + page - 1) // page)
    total_pages = n * max_pages
    pool, k, v = _make_cache(total_pages, kvh, page, "cuda")
    pool.copy_(
        (torch.randn(pool.shape, device="cuda", generator=gen) * 0.5).to(
            torch.float8_e4m3fn
        )
    )
    block_table = torch.arange(total_pages, dtype=torch.int32, device="cuda").reshape(
        n, max_pages
    )
    q = (torch.randn((n * ql, GQA * kvh, HD), device="cuda", generator=gen) * 0.5).to(
        torch.bfloat16
    )
    out = torch.empty_like(q)
    scale = HD**-0.5
    k_scale = torch.tensor([0.75], dtype=torch.float32, device="cuda")
    v_scale = torch.tensor([1.25], dtype=torch.float32, device="cuda")

    cached = gqa_verify_hd128.fast_verify_hd128(
        q, k, v, out, seq_lens, block_table, scale, k_scale, v_scale, ql
    )
    assert cached is not None
    # Verify cached balance-map reuse across layers.
    out2 = torch.empty_like(q)
    cached2 = gqa_verify_hd128.fast_verify_hd128(
        q,
        k,
        v,
        out2,
        seq_lens,
        block_table,
        scale,
        k_scale,
        v_scale,
        ql,
        cached_map=cached,
    )
    assert cached2 is cached
    assert torch.equal(out, out2)

    ref = _reference(q, k, v, seq_lens, block_table, scale, 0.75, 1.25, ql)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
