# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_xpu(), reason="Requires Intel XPU"
)


@pytest.mark.parametrize("block_topk", [8, 512])
@pytest.mark.parametrize("columns", [64, 1024])
@pytest.mark.parametrize("prefill", [False, True])
def test_xpu_qsa_selection_masks_invisible_and_pads_short_rows(
    block_topk, columns, prefill
):
    from vllm.models.qwen4_exp.xpu.ops.qsa_indexer import (
        qsa_select_paged_decode,
        qsa_select_paged_prefill,
    )

    q = torch.zeros((4, 1, 128), dtype=torch.bfloat16, device="xpu")
    q[:, :, :2] = 1
    cache = torch.zeros((columns // 16, 16, 1, 128), dtype=q.dtype, device=q.device)
    scores = torch.arange(columns, device=q.device).reshape(-1, 16)
    cache[:, :, 0, 0] = scores // 128
    cache[:, :, 0, 1] = (scores % 128) / 128
    page_table = torch.arange(columns // 16, dtype=torch.int32, device=q.device).repeat(
        4, 1
    )
    visible_counts = [0, 1, 7, columns]
    visible = torch.tensor(visible_counts, dtype=torch.int32, device=q.device)
    indices = torch.empty((4, block_topk), dtype=torch.int32, device=q.device)

    if prefill:
        query_start_loc = torch.arange(5, dtype=torch.int32, device=q.device)
        qsa_select_paged_prefill(
            q,
            cache,
            page_table,
            query_start_loc,
            visible,
            block_topk * 4,
            4,
            1,
            indices,
            columns * 4,
        )
    else:
        qsa_select_paged_decode(
            q, cache, page_table, visible, block_topk * 4, 4, 1, indices
        )

    expected = torch.full((4, block_topk), -1, dtype=torch.int32)
    for row, visible_count in enumerate(visible_counts):
        count = min(visible_count, block_topk)
        expected[row, :count] = torch.arange(
            visible_count - 1,
            visible_count - count - 1,
            -1,
            dtype=torch.int32,
        )
    actual = indices.cpu()
    torch.testing.assert_close(actual >= 0, expected >= 0, rtol=0, atol=0)
    torch.testing.assert_close(
        actual.sort(dim=-1).values, expected.sort(dim=-1).values, rtol=0, atol=0
    )


def _sycl_qsa_problem(rows, requests, page_size, heads, kv_heads, seed=0):
    head_dim, ratio, block_topk = 256, 4, 512
    gen = torch.Generator().manual_seed(seed)
    max_context = 3 * ratio * block_topk  # rows below, at and past the budget
    pages_per_request = -(-max_context // page_size) + 1
    num_pages = requests * pages_per_request
    block_table = (
        torch.randperm(num_pages, generator=gen)
        .reshape(requests, pages_per_request)
        .to(torch.int32)
    )
    positions = torch.randint(0, max_context, (rows,), generator=gen)
    positions[0] = 2  # shorter than one block: tail only
    indices = torch.full((rows, block_topk), -1, dtype=torch.int32)
    for row in range(rows):
        visible = (int(positions[row]) + 1) // ratio
        count = min(visible, block_topk)
        if count:
            indices[row, :count] = torch.randperm(visible, generator=gen)[:count].to(
                torch.int32
            )

    def rand(*shape):
        return torch.randn(*shape, generator=gen).to("xpu", torch.bfloat16)

    return dict(
        q=rand(rows, heads, head_dim) * 2,
        k_cache=rand(num_pages, page_size, kv_heads, head_dim),
        v_cache=rand(num_pages, page_size, kv_heads, head_dim),
        indices=indices.to("xpu"),
        block_table=block_table.to("xpu"),
        token_to_req=(torch.arange(rows, dtype=torch.int32) % requests).to("xpu"),
        output_gate=rand(rows, heads, head_dim),
        positions=positions.to("xpu"),
        compress_ratio=ratio,
    )


@pytest.mark.parametrize(
    "rows,requests,page_size,heads,kv_heads",
    [(1, 1, 64, 16, 2), (8, 4, 64, 16, 2), (300, 3, 64, 16, 2), (16, 4, 16, 8, 1)],
)
def test_xpu_qsa_sycl_matches_triton(rows, requests, page_size, heads, kv_heads):
    from vllm.models.qwen4_exp.xpu.ops.qsa import qsa_sparse_paged_attention
    from vllm.models.qwen4_exp.xpu.ops.qsa_sycl import (
        sycl_qsa_available,
        try_sycl_qsa_sparse_paged_attention,
    )

    if not sycl_qsa_available():
        pytest.skip("vllm-xpu-kernels has no Qwen4Exp QSA SYCL op")
    p = _sycl_qsa_problem(rows, requests, page_size, heads, kv_heads)
    sycl_out = torch.empty_like(p["q"])
    assert try_sycl_qsa_sparse_paged_attention(
        p["q"],
        p["k_cache"],
        p["v_cache"],
        p["indices"],
        p["block_table"],
        p["token_to_req"],
        sycl_out,
        output_gate=p["output_gate"],
        positions=p["positions"],
        compress_ratio=p["compress_ratio"],
    )
    triton_out = qsa_sparse_paged_attention(
        p["q"],
        p["k_cache"],
        p["v_cache"],
        p["indices"],
        p["block_table"],
        p["token_to_req"],
        rows > 64,
        output_gate=p["output_gate"],
        positions=p["positions"],
        compress_ratio=p["compress_ratio"],
    )
    torch.testing.assert_close(sycl_out, triton_out, atol=2e-2, rtol=2e-2)


def test_xpu_qsa_sycl_declines_fp8_cache():
    from vllm.models.qwen4_exp.xpu.ops.qsa_sycl import (
        try_sycl_qsa_sparse_paged_attention,
    )

    p = _sycl_qsa_problem(4, 2, 64, 16, 2)
    k8 = p["k_cache"].to(torch.float8_e4m3fn)
    assert not try_sycl_qsa_sparse_paged_attention(
        p["q"],
        k8,
        p["v_cache"].to(torch.float8_e4m3fn),
        p["indices"],
        p["block_table"],
        p["token_to_req"],
        torch.empty_like(p["q"]),
        output_gate=p["output_gate"],
        positions=p["positions"],
        compress_ratio=p["compress_ratio"],
    )


@pytest.mark.parametrize(
    "rows,requests,page_size,heads,kv_heads",
    [(1, 1, 64, 16, 2), (8, 4, 64, 16, 2), (300, 3, 64, 16, 2), (16, 4, 16, 8, 1)],
)
def test_xpu_qsa_sycl_int8_matches_triton_on_dequantized_cache(
    rows, requests, page_size, heads, kv_heads
):
    """An int8_per_token_head cache, written by the per-token-head writer, gives
    what the Triton kernel gives over the same K/V dequantized to BF16."""
    from vllm.models.qwen4_exp.xpu.ops.qsa import qsa_sparse_paged_attention
    from vllm.models.qwen4_exp.xpu.ops.qsa_sycl import (
        int8_per_token_head_slot_size,
        split_int8_per_token_head_cache,
        sycl_qsa_available,
        try_sycl_qsa_sparse_paged_attention,
    )
    from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (
        triton_reshape_and_cache_flash_per_token_head_quant,
    )
    from vllm.v1.kv_cache_interface import KVQuantMode

    if not sycl_qsa_available():
        pytest.skip("vllm-xpu-kernels has no Qwen4Exp QSA SYCL op")
    p = _sycl_qsa_problem(rows, requests, page_size, heads, kv_heads)
    num_pages, _, _, head_dim = p["k_cache"].shape
    kv_cache = torch.zeros(
        num_pages,
        kv_heads,
        page_size,
        int8_per_token_head_slot_size(head_dim),
        dtype=torch.int8,
        device="xpu",
    )
    k8, v8, k_scales, v_scales = split_int8_per_token_head_cache(kv_cache)
    triton_reshape_and_cache_flash_per_token_head_quant(
        p["k_cache"].reshape(-1, kv_heads, head_dim),
        p["v_cache"].reshape(-1, kv_heads, head_dim),
        k8,
        v8,
        k_scales,
        v_scales,
        torch.arange(num_pages * page_size, device="xpu"),
        KVQuantMode.INT8_PER_TOKEN_HEAD,
    )
    sycl_out = torch.empty_like(p["q"])
    assert try_sycl_qsa_sparse_paged_attention(
        p["q"],
        k8,
        v8,
        p["indices"],
        p["block_table"],
        p["token_to_req"],
        sycl_out,
        output_gate=p["output_gate"],
        positions=p["positions"],
        compress_ratio=p["compress_ratio"],
        k_scale_cache=k_scales,
        v_scale_cache=v_scales,
    )
    triton_out = qsa_sparse_paged_attention(
        p["q"],
        (k8.float() * k_scales[..., None]).to(torch.bfloat16),
        (v8.float() * v_scales[..., None]).to(torch.bfloat16),
        p["indices"],
        p["block_table"],
        p["token_to_req"],
        rows > 64,
        output_gate=p["output_gate"],
        positions=p["positions"],
        compress_ratio=p["compress_ratio"],
    )
    torch.testing.assert_close(sycl_out, triton_out, atol=2e-2, rtol=2e-2)


def test_xpu_qsa_sycl_int8_needs_scales():
    from vllm.models.qwen4_exp.xpu.ops.qsa_sycl import (
        try_sycl_qsa_sparse_paged_attention,
    )

    p = _sycl_qsa_problem(4, 2, 64, 16, 2)
    assert not try_sycl_qsa_sparse_paged_attention(
        p["q"],
        p["k_cache"].to(torch.int8),
        p["v_cache"].to(torch.int8),
        p["indices"],
        p["block_table"],
        p["token_to_req"],
        torch.empty_like(p["q"]),
        output_gate=p["output_gate"],
        positions=p["positions"],
        compress_ratio=p["compress_ratio"],
    )
