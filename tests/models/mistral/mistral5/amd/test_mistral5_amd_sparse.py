# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Numerics and HIP graph coverage for the NemoChonk gfx950 sparse path."""

from types import SimpleNamespace

import pytest
import torch

from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import CUDAGraphMode
from vllm.models.mistral.mistral5.amd.indexer import (
    _bf16_indexer_logits,
    _indexer_q_quant_scale,
    _write_indexer_k,
)
from vllm.models.mistral.mistral5.amd.sparse_mqa_fp8_cache import (
    FP8_ROW_BYTES,
    write_bf16_rows,
    write_fp8_rows,
)
from vllm.models.mistral.mistral5.amd.sparse_mqa_triton import (
    triton_sparse_mqa_fp8_fwd,
    triton_sparse_mqa_fwd,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backends.mla.indexer import (
    DeepSeekV32IndexerDecodeMetadata,
    DeepseekV32IndexerMetadata,
)
from vllm.v1.attention.backends.mla.sparse_utils import (
    flat_kv_row_view,
    triton_convert_req_index_to_global_index,
)
from vllm.v1.attention.ops import rocm_aiter_mla_sparse


@pytest.fixture(autouse=True)
def require_gfx950():
    if not current_platform.is_rocm():
        pytest.skip("requires ROCm")
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        pytest.skip("requires gfx950")


def _fp8_reference(x: torch.Tensor, floor: float) -> tuple[torch.Tensor, torch.Tensor]:
    f = x.float()
    scale = ((f.abs().amax(dim=-1).clamp_min(floor) / 448).log2().ceil()).exp2()
    inv = torch.where(scale > 0, scale.reciprocal(), 0)
    fp8 = (f * inv.unsqueeze(-1)).clamp(-448, 448).to(torch.float8_e4m3fn)
    return fp8, scale


@pytest.mark.parametrize("topk", [512, 1024])
def test_native_indexer_decode_overwrites_short_and_padded_rows(monkeypatch, topk):
    """Unselected rows and short-row tails must not leak the prior batch."""
    prefix = "test.indexer"
    seq_lens = torch.tensor([0, 3], device="cuda", dtype=torch.int32)
    decode = DeepSeekV32IndexerDecodeMetadata(
        block_table=torch.empty((2, 1), device="cuda", dtype=torch.int32),
        seq_lens=seq_lens,
        decode_lens=torch.ones_like(seq_lens),
        requires_padding=False,
        schedule_metadata=torch.empty(0, device="cuda"),
    )
    metadata = DeepseekV32IndexerMetadata(
        seq_lens=seq_lens,
        max_seq_len=3,
        slot_mapping=torch.empty(2, device="cuda", dtype=torch.int64),
        num_decodes=2,
        num_decode_tokens=2,
        num_prefills=0,
        num_prefill_tokens=0,
        decode=decode,
    )
    context = SimpleNamespace(
        attn_metadata={prefix: metadata}, cudagraph_runtime_mode=CUDAGraphMode.NONE
    )
    monkeypatch.setattr(rocm_aiter_mla_sparse, "get_forward_context", lambda: context)
    monkeypatch.setattr(rocm_aiter_ops, "is_indexer_top_k_supported", lambda **_: False)
    logits = torch.zeros((2, 2048), device="cuda")
    monkeypatch.setattr(
        rocm_aiter_mla_sparse, "rocm_fp8_paged_mqa_logits", lambda *_, **__: logits
    )
    indices = torch.full((4, topk), 7, device="cuda", dtype=torch.int32)
    rocm_aiter_mla_sparse.rocm_aiter_sparse_attn_indexer(
        torch.empty((3, 1), device="cuda"),
        prefix,
        torch.empty((1, 16, 132), device="cuda", dtype=torch.uint8),
        torch.empty((3, 1, 128), device="cuda", dtype=torch.float8_e4m3fn),
        None,
        torch.empty((3, 1), device="cuda"),
        128,
        "ue8m0",
        topk,
        128,
        2048,
        2048,
        indices,
        skip_k_cache_insert=True,
    )
    assert indices[1, :3].sort().values.tolist() == [0, 1, 2]
    assert (indices[1, 3:] == -1).all()
    assert (indices[[0, 2]] == -1).all()
    assert (indices[3] == 7).all()


@pytest.mark.parametrize("heads", [8, 16])  # 32 global heads at TP4 and TP2
@pytest.mark.parametrize("splits", [1, 4])
@pytest.mark.parametrize("fp8", [False, True])
def test_sparse_mqa_packed_rows(heads: int, splits: int, fp8: bool):
    torch.manual_seed(42)
    page, stride_rows = 64, 81
    width = FP8_ROW_BYTES if fp8 else 512
    dtype = torch.uint8 if fp8 else torch.bfloat16
    backing = torch.zeros((2, stride_rows, width), device="cuda", dtype=dtype)
    cache = backing[:, :page, :]
    k = torch.randn((2 * page + 1, 256), device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    slots = torch.arange(k.shape[0], device="cuda", dtype=torch.int64)
    slots[-1] = -1
    if fp8:
        write_fp8_rows(k, v, cache, slots, scale_floor=2**-10)
        values, scales = _fp8_reference(
            torch.cat((k[:-1], v[:-1]), dim=-1).reshape(-1, 4, 128),
            448 * 2**-10,
        )
        torch.testing.assert_close(
            cache[..., :512].reshape(-1, 4, 128), values.view(torch.uint8)
        )
        torch.testing.assert_close(
            cache[..., 512:].view(torch.float32).reshape(-1, 4), scales
        )
        ref = (values.float() * scales.unsqueeze(-1)).flatten(1)
        fn = triton_sparse_mqa_fp8_fwd
    else:
        write_bf16_rows(k, v, cache, slots)
        ref = torch.cat((k[:-1], v[:-1]), dim=-1).float()
        fn = triton_sparse_mqa_fwd
    assert not backing[:, page:].count_nonzero().item()
    q = torch.randn((3, heads, 256), device="cuda", dtype=torch.bfloat16)
    topk = torch.full((3, 128), -1, device="cuda", dtype=torch.int32)
    topk[0, :112] = torch.randperm(128, device="cuda")[:112]
    topk[1, 1:4] = torch.tensor([63, 64, 127], device="cuda", dtype=torch.int32)
    req = torch.tensor([0, 1, 0], device="cuda", dtype=torch.int32)
    table = torch.tensor([[1, 0], [0, 1]], device="cuda", dtype=torch.int32)
    rows, stride = flat_kv_row_view(cache, page)
    indices, counts = triton_convert_req_index_to_global_index(
        req,
        table,
        topk,
        BLOCK_SIZE=page,
        BLOCK_STRIDE_ROWS=stride,
        NUM_TOPK_TOKENS=topk.shape[1],
        return_valid_counts=True,
    )
    out, maxima, lse = fn(
        q,
        rows.unsqueeze(1),
        indices.unsqueeze(1),
        256**-0.5,
        topk_length=counts,
        num_splits=splits,
    )
    assert counts.tolist() == [112, 3, 0]
    for token in range(2):
        logical = topk[token][topk[token] >= 0]
        physical = table[req[token], logical // page] * page + logical % page
        keys, values = ref[physical].split(256, dim=-1)
        logits = q[token].float() @ keys.T * 256**-0.5
        torch.testing.assert_close(
            out[token].float(), logits.softmax(-1) @ values, atol=0.008, rtol=0.012
        )
        torch.testing.assert_close(lse[token], logits.logsumexp(-1), atol=0.002, rtol=0)
        torch.testing.assert_close(maxima[token], logits.amax(-1), atol=0.002, rtol=0)
    assert not out[2].count_nonzero().item()
    assert torch.isposinf(lse[2]).all()
    assert torch.isneginf(maxima[2]).all()


def test_fp8_indexer_block_flat_q_weight_scale_and_padding():
    torch.manual_seed(12)
    q = torch.randn((3, 8, 128), device="cuda", dtype=torch.bfloat16)
    q[0].zero_()
    weights = torch.randn((3, 10), device="cuda", dtype=torch.bfloat16)[:, :8]
    quant, weighted = _indexer_q_quant_scale(q, weights, 32, 0.125, 0.0)
    expected, scale = _fp8_reference(q, 0.0)
    torch.testing.assert_close(
        quant[:, :8].view(torch.uint8), expected.view(torch.uint8)
    )
    torch.testing.assert_close(weighted[:, :8], weights.float() * scale * 0.125)
    assert not quant[:, 8:].view(torch.uint8).count_nonzero().item()
    assert not weighted[:, 8:].count_nonzero().item()

    k = torch.randn((3, 133), device="cuda", dtype=torch.bfloat16)[:, :128]
    backing = torch.zeros((2, 67, 132), device="cuda", dtype=torch.uint8)
    cache = backing[:, :64]
    slots = torch.tensor([65, -1, 62], device="cuda")
    _write_indexer_k(k, cache, slots, 1e-4)
    expected, scales = _fp8_reference(k, 1e-4)
    flat = cache.view(2, -1)
    values = flat[:, : 64 * 128].view(2, 64, 128)
    scale_rows = flat[:, 64 * 128 :].view(torch.float32)
    torch.testing.assert_close(values[1, 1], expected[0].view(torch.uint8))
    torch.testing.assert_close(values[0, 62], expected[2].view(torch.uint8))
    torch.testing.assert_close(scale_rows[1, 1], scales[0])
    torch.testing.assert_close(scale_rows[0, 62], scales[2])
    assert not backing[:, 64:].count_nonzero().item()


def test_bf16_indexer_per_query_causal_lengths():
    q = torch.randn((3, 8, 128), device="cuda", dtype=torch.bfloat16)
    weights = torch.randn((3, 8), device="cuda", dtype=torch.bfloat16)
    cache = torch.randn((3, 72, 128), device="cuda", dtype=torch.bfloat16)[:, :64]
    req = torch.tensor([0, 0, 1], device="cuda", dtype=torch.int32)
    starts = torch.tensor([0, 2, 3], device="cuda", dtype=torch.int32)
    seqs = torch.tensor([65, 27], device="cuda", dtype=torch.int32)
    table = torch.tensor([[2, 0], [1, -1]], device="cuda", dtype=torch.int32)
    logits = torch.full((3, 96), -float("inf"), device="cuda")
    _bf16_indexer_logits[(3, 2)](
        q,
        weights,
        cache,
        req,
        starts,
        seqs,
        table,
        logits,
        0,
        q.stride(0),
        q.stride(1),
        weights.stride(0),
        cache.stride(0),
        table.stride(0),
        table.shape[1],
        logits.stride(0),
        0.125,
        HEADS=8,
        PADDED=16,
        DIM=128,
        PAGE_SIZE=64,
        TILE=32,
        SPLITS=2,
        num_warps=4,
        matrix_instr_nonkdim=16,
    )
    for i, (pages, length) in enumerate((([2], 64), ([2, 0], 65), ([1], 27))):
        keys = cache[pages].reshape(-1, 128)[:length].float()
        expected = ((keys @ q[i].float().T).relu() @ weights[i].float()) * 0.125
        torch.testing.assert_close(logits[i, :length], expected, atol=1e-4, rtol=1e-4)
        assert torch.isneginf(logits[i, length:]).all()


def test_fp8_indexer_paged_logits_consume_packed_cache():
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        rocm_fp8_paged_mqa_logits_triton,
    )
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    torch.manual_seed(29)
    q = torch.randn((2, 8, 128), device="cuda", dtype=torch.bfloat16)
    k = torch.randn((128, 128), device="cuda", dtype=torch.bfloat16)
    weights = torch.randn((2, 8), device="cuda", dtype=torch.bfloat16)
    q_fp8, w = _indexer_q_quant_scale(q, weights, 32, 0.125, 0.0)
    cache = torch.empty((2, 80, 132), device="cuda", dtype=torch.uint8)[:, :64]
    _write_indexer_k(k, cache, torch.arange(128, device="cuda"), 0.0)
    table = torch.tensor([[1, 0]], device="cuda", dtype=torch.int32)
    seq_len = torch.tensor([[66, 67]], device="cuda", dtype=torch.int32)
    init_workspace_manager(torch.device("cuda"))
    try:
        logits = rocm_fp8_paged_mqa_logits_triton(
            q_fp8.unsqueeze(0),
            cache.unsqueeze(2),
            w,
            seq_len,
            table,
            128,
        )
        k_fp8, k_scale = _fp8_reference(k, 0.0)
        order = torch.roll(torch.arange(128, device="cuda"), 64)
        for i, length in enumerate((66, 67)):
            keys = k_fp8[order[:length]].float()
            score = (keys @ q_fp8[i].float().T).relu() @ w[i]
            expected = score * k_scale[order[:length]]
            torch.testing.assert_close(
                logits[i, :length], expected, atol=1e-4, rtol=1e-4
            )
    finally:
        reset_workspace_manager()


def test_fp8_sparse_decode_replay_reads_updated_slots_and_indices():
    q = torch.zeros((1, 8, 256), device="cuda", dtype=torch.bfloat16)
    k = torch.zeros((1, 256), device="cuda", dtype=torch.bfloat16)
    v = torch.ones_like(k)
    cache = torch.zeros((2, 64, FP8_ROW_BYTES), device="cuda", dtype=torch.uint8)
    slots = torch.zeros(1, device="cuda", dtype=torch.int64)
    topk = torch.zeros((1, 1, 128), device="cuda", dtype=torch.int32)
    counts = torch.ones(1, device="cuda", dtype=torch.int32)
    out = torch.empty_like(q)

    def run():
        write_fp8_rows(k, v, cache, slots)
        triton_sparse_mqa_fp8_fwd(
            q,
            cache.view(-1, 1, FP8_ROW_BYTES),
            topk,
            256**-0.5,
            topk_length=counts,
            out=out,
            num_splits=4,
        )

    run()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    slots.fill_(70)
    topk.fill_(70)
    v.fill_(2)
    graph.replay()
    torch.testing.assert_close(out, torch.full_like(q, 2))
    counts.zero_()
    graph.replay()
    torch.testing.assert_close(out, torch.zeros_like(q))
