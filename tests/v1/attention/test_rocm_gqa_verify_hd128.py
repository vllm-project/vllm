# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for FlyDSL length-balanced GQA=8 HD=128 BF16-Q + FP8-KV verify attention."""

import pytest
import torch

from vllm._aiter_ops import is_aiter_found_and_supported
from vllm.platforms import current_platform
from vllm.v1.attention.ops.flydsl_kernels import gqa_verify_hd128, is_flydsl_available

HD = gqa_verify_hd128.HD
GQA = gqa_verify_hd128.GQA
PAGES = gqa_verify_hd128.PAGE_SIZES


def _on_gfx950_with_flydsl() -> bool:
    if not current_platform.is_rocm() or not is_flydsl_available():
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


requires_gfx950 = pytest.mark.skipif(
    not _on_gfx950_with_flydsl(), reason="needs gfx950 and FlyDSL"
)
requires_aiter = pytest.mark.skipif(
    not is_aiter_found_and_supported(),
    reason="requires AITER on supported ROCm platform",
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
    cu_seqlens_q: list[int],
) -> torch.Tensor:
    n = seq_lens.numel()
    page = k.shape[1]
    out = torch.zeros_like(q)
    for b in range(n):
        q0, q1 = cu_seqlens_q[b], cu_seqlens_q[b + 1]
        ql = q1 - q0
        L = int(seq_lens[b])
        if ql <= 0 or L <= 0:
            continue
        pages = block_table[b, : (L + page - 1) // page].long()
        kb = k[pages].reshape(-1, k.shape[2], HD)[:L].float() * k_scale
        vb = v[pages].reshape(-1, v.shape[2], HD)[:L].float() * v_scale
        kb = kb.repeat_interleave(GQA, dim=1)
        vb = vb.repeat_interleave(GQA, dim=1)
        qb = q[q0:q1].float()
        scores = torch.einsum("qhd,khd->hqk", qb, kb) * scale
        q_pos = torch.arange(L - ql, L, device=q.device)[:, None]
        k_pos = torch.arange(L, device=q.device)[None, :]
        scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out[q0:q1] = torch.einsum("hqk,khd->qhd", probs, vb).to(q.dtype)
    return out


def test_layout_supported_checks_page_dtype_narrow_v_and_strides():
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

    # Narrower V (128-wide K, 64-wide V, 64-wide output) must be rejected.
    backing = torch.zeros((2, 1, 16, 192), dtype=torch.float8_e4m3fn)
    k_128, v_64 = backing.transpose(1, 2).split(128, dim=-1)
    q2 = torch.zeros((2, GQA, HD), dtype=torch.bfloat16)
    out_64 = torch.zeros((2, GQA, 64), dtype=torch.bfloat16)
    sl2 = torch.tensor([16, 16], dtype=torch.int32)
    bt2 = torch.tensor([[0], [1]], dtype=torch.int32)
    assert not gqa_verify_hd128.layout_supported(q2, k_128, v_64, out_64, sl2, bt2)
    # Wrong head ratio (not 8:1) must be rejected.
    q_bad_h = torch.zeros((2, 4, HD), dtype=torch.bfloat16)
    _, k1, v1 = _make_cache(2, 1, 16, "cpu")
    assert not gqa_verify_hd128.layout_supported(
        q_bad_h, k1, v1, q_bad_h.clone(), sl2, bt2
    )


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

    cu_q = [i * ql for i in range(n + 1)]
    ref = _reference(q, k, v, seq_lens, block_table, scale, 0.75, 1.25, cu_q)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@requires_gfx950
def test_fast_verify_hd128_ragged_cu_seqlens_q_matches_reference():
    gen = torch.Generator(device="cuda").manual_seed(909)
    q_lens = [1, 4, 2, 9]
    cu_q_list = [0, 1, 5, 7, 16]
    seq_lens = torch.tensor([17, 73, 519, 1024], dtype=torch.int32, device="cuda")
    page = 16
    kvh = 2
    n = len(q_lens)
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
    q = (
        torch.randn((cu_q_list[-1], GQA * kvh, HD), device="cuda", generator=gen) * 0.5
    ).to(torch.bfloat16)
    cu_q = torch.tensor(cu_q_list, dtype=torch.int32, device="cuda")
    out = torch.empty_like(q)
    scale = HD**-0.5
    k_scale = torch.tensor([0.8], dtype=torch.float32, device="cuda")
    v_scale = torch.tensor([1.1], dtype=torch.float32, device="cuda")

    res = gqa_verify_hd128.fast_verify_hd128(
        q,
        k,
        v,
        out,
        seq_lens,
        block_table,
        scale,
        k_scale,
        v_scale,
        max(q_lens),
        cu_seqlens_q=cu_q,
    )
    assert res is not None
    ref = _reference(q, k, v, seq_lens, block_table, scale, 0.8, 1.1, cu_q_list)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@requires_gfx950
def test_narrow_v_rejected_without_guard_corruption():
    backing = torch.zeros((3, 1, 16, 192), dtype=torch.float8_e4m3fn, device="cuda")
    k, v = backing[:2].transpose(1, 2).split(128, dim=-1)
    q = torch.zeros((2, GQA, HD), dtype=torch.bfloat16, device="cuda")
    guarded = torch.full(
        (2 * GQA * 64 + 256,), 73.0, dtype=torch.bfloat16, device="cuda"
    )
    out = guarded[: 2 * GQA * 64].view(2, GQA, 64)
    sl = torch.tensor([16, 16], dtype=torch.int32, device="cuda")
    bt = torch.tensor([[0], [1]], dtype=torch.int32, device="cuda")
    one = torch.ones(1, dtype=torch.float32, device="cuda")

    res = gqa_verify_hd128.fast_verify_hd128(
        q, k, v, out, sl, bt, HD**-0.5, one, one, 1
    )
    assert res is None
    assert torch.all(guarded[2 * GQA * 64 :] == 73.0)


@requires_gfx950
def test_balance_map_per_row_split_cap_and_full_coverage():
    for lengths in ([8193, 64], [65536, 64], [65536, 65536, 65536], [65536, 0, 0, 0]):
        sl = torch.tensor(lengths, dtype=torch.int32, device="cuda")
        res = gqa_verify_hd128.compute_balance_map(sl, 1)
        assert res is not None
        groups, _, wgmap, wgstart = res
        splits = wgstart.diff().tolist()
        assert max(splits) <= gqa_verify_hd128._MAX_SPLITS_PER_SEQ
        assert sum(splits) <= groups
        wm = wgmap.cpu()
        ws = wgstart.cpu().tolist()
        for row, L in enumerate(lengths):
            expected_chunks = (L + 31) // 32
            if expected_chunks == 0:
                assert splits[row] == 0
                continue
            row_rows = wm[ws[row] : ws[row + 1]]
            assert torch.all(row_rows[:, 0] == row)
            assert torch.all(row_rows[:, 1] < row_rows[:, 2])
            assert torch.equal(row_rows[1:, 1], row_rows[:-1, 2])
            assert int(row_rows[0, 1]) == 0
            assert int(row_rows[-1, 2]) == expected_chunks
            assert int((row_rows[:, 2] - row_rows[:, 1]).sum()) == expected_chunks


@requires_gfx950
@requires_aiter
def test_cudagraph_variable_length_replay_uses_live_query_start_loc():
    from vllm.config import (
        AttentionConfig,
        CacheConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.v1.attention.backends.rocm_aiter_unified_attn import (
        RocmAiterUnifiedAttentionBackend,
        RocmAiterUnifiedAttentionMetadata,
    )

    cc = CacheConfig(cache_dtype="fp8")
    cfg = VllmConfig(
        cache_config=cc,
        attention_config=AttentionConfig(disable_flashinfer_q_quantization=True),
    )
    with set_current_vllm_config(cfg):
        layer = Attention(
            GQA,
            HD,
            HD**-0.5,
            1,
            cache_config=cc,
            prefix="model.layers.0.attn",
            attn_backend=RocmAiterUnifiedAttentionBackend,
        ).to(device="cuda", dtype=torch.bfloat16)

    q = torch.zeros((8, GQA, HD), dtype=torch.bfloat16, device="cuda")
    kv = torch.zeros((2, 1, 16, 2 * HD), dtype=torch.bfloat16, device="cuda")
    kv[0, :, :, HD:] = 1.0
    kv[1, :, :, HD:] = 2.0
    kv = kv.to(torch.float8_e4m3fn)
    meta = RocmAiterUnifiedAttentionMetadata(
        num_actual_tokens=8,
        max_query_len=4,
        query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32, device="cuda"),
        max_seq_len=16,
        seq_lens=torch.tensor([16, 16], dtype=torch.int32, device="cuda"),
        block_table=torch.tensor([[0], [1]], dtype=torch.int32, device="cuda"),
        causal=True,
    )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        warm = torch.empty_like(q)
        layer.impl.forward(layer, q, None, None, kv, meta, warm)
        assert meta.verify_hd128_maps is not None

        out = torch.empty_like(q)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            layer.impl.forward(layer, q, None, None, kv, meta, out)

        # Replay variable-length [2, 4] on a graph captured at [4, 4].
        meta.query_start_loc.copy_(
            torch.tensor([0, 2, 6], dtype=torch.int32, device="cuda")
        )
        meta.seq_lens.copy_(torch.tensor([14, 16], dtype=torch.int32, device="cuda"))
        graph.replay()
        assert out[:6, 0, 0].tolist() == [1.0, 1.0, 2.0, 2.0, 2.0, 2.0]

        # Replay uniform [4, 4] with changed KV lengths.
        meta.query_start_loc.copy_(
            torch.tensor([0, 4, 8], dtype=torch.int32, device="cuda")
        )
        meta.seq_lens.copy_(torch.tensor([13, 12], dtype=torch.int32, device="cuda"))
        graph.replay()
        assert out[:, 0, 0].tolist() == [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0]
    torch.cuda.current_stream().wait_stream(stream)


@requires_gfx950
@requires_aiter
def test_attention_layer_bf16_q_dispatch_and_fp8_fallback():
    from vllm.config import (
        AttentionConfig,
        CacheConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.v1.attention.backends.rocm_aiter_unified_attn import (
        RocmAiterUnifiedAttentionBackend,
        RocmAiterUnifiedAttentionMetadata,
    )

    cc = CacheConfig(cache_dtype="fp8")
    q = torch.zeros((8, GQA, HD), dtype=torch.bfloat16, device="cuda")
    kv = torch.zeros((2, 1, 16, 2 * HD), dtype=torch.bfloat16, device="cuda")
    kv[0, :, :, HD:] = 1.0
    kv[1, :, :, HD:] = 2.0
    kv = kv.to(torch.float8_e4m3fn)

    def _meta():
        return RocmAiterUnifiedAttentionMetadata(
            num_actual_tokens=8,
            max_query_len=4,
            query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32, device="cuda"),
            max_seq_len=16,
            seq_lens=torch.tensor([16, 16], dtype=torch.int32, device="cuda"),
            block_table=torch.tensor([[0], [1]], dtype=torch.int32, device="cuda"),
            causal=True,
        )

    # BF16-Q mode: Attention skips Q quantization and dispatches FlyDSL verify.
    cfg_bf16 = VllmConfig(
        cache_config=cc,
        attention_config=AttentionConfig(disable_flashinfer_q_quantization=True),
    )
    with set_current_vllm_config(cfg_bf16):
        l_bf16 = Attention(
            GQA,
            HD,
            HD**-0.5,
            1,
            cache_config=cc,
            prefix="model.layers.0.attn",
            attn_backend=RocmAiterUnifiedAttentionBackend,
        ).to(device="cuda", dtype=torch.bfloat16)
    assert not l_bf16.impl.supports_quant_query_input
    assert l_bf16.query_quant is None
    m_bf16 = _meta()
    out_bf16 = torch.empty_like(q)
    l_bf16.impl.forward(l_bf16, q, None, None, kv, m_bf16, out_bf16)
    assert m_bf16.verify_hd128_maps is not None
    assert out_bf16[:, 0, 0].tolist() == [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0]

    # Default FP8-Q mode: Attention quantizes Q and cleanly falls back to AITER.
    cfg_fp8 = VllmConfig(cache_config=cc)
    with set_current_vllm_config(cfg_fp8):
        l_fp8 = Attention(
            GQA,
            HD,
            HD**-0.5,
            1,
            cache_config=cc,
            prefix="model.layers.1.attn",
            attn_backend=RocmAiterUnifiedAttentionBackend,
        ).to(device="cuda", dtype=torch.bfloat16)
    assert l_fp8.impl.supports_quant_query_input
    assert l_fp8.query_quant is not None
    qq, _ = l_fp8.query_quant(q.flatten(1), l_fp8._q_scale)
    assert qq.dtype == torch.float8_e4m3fn
    m_fp8 = _meta()
    out_fp8 = torch.empty_like(q)
    l_fp8.impl.forward(l_fp8, qq.view_as(q), None, None, kv, m_fp8, out_fp8)
    assert m_fp8.verify_hd128_maps is None
    assert out_fp8[:, 0, 0].tolist() == [1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0]


@requires_gfx950
@requires_aiter
def test_mixed_split_disabled_on_cudagraph_capture_and_adaptive_verification(tmp_path):
    from transformers import LlamaConfig

    from vllm.config import (
        AttentionConfig,
        CacheConfig,
        ModelConfig,
        SpeculativeConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.v1.attention.backend import CommonAttentionMetadata
    from vllm.v1.attention.backends.rocm_aiter_unified_attn import (
        RocmAiterUnifiedAttentionBackend,
        RocmAiterUnifiedAttentionMetadataBuilder,
    )
    from vllm.v1.kv_cache_interface import AttentionSpec

    LlamaConfig(
        hidden_size=1024,
        intermediate_size=2048,
        num_hidden_layers=1,
        num_key_value_heads=1,
        num_attention_heads=GQA,
        architectures=["LlamaForCausalLM"],
    ).save_pretrained(tmp_path)

    cc = CacheConfig(cache_dtype="fp8")
    mc = ModelConfig(
        model=str(tmp_path),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        max_model_len=2048,
    )
    dev = torch.device("cuda")

    def _common(cpu_starts, gpu_starts, sl, maxq):
        return CommonAttentionMetadata(
            query_start_loc=torch.tensor(gpu_starts, dtype=torch.int32, device=dev),
            query_start_loc_cpu=torch.tensor(cpu_starts, dtype=torch.int32),
            seq_lens=torch.tensor(sl, dtype=torch.int32, device=dev),
            num_reqs=len(sl),
            num_actual_tokens=cpu_starts[-1],
            max_query_len=maxq,
            max_seq_len=2048,
            block_table_tensor=torch.arange(
                len(sl) * 4, dtype=torch.int32, device=dev
            ).view(len(sl), 4),
            slot_mapping=torch.arange(cpu_starts[-1], device=dev),
            seq_lens_cpu_upper_bound=torch.tensor(sl, dtype=torch.int32),
        )

    # 1. FULL CUDA graph capture must never freeze a host mixed-batch split.
    cfg = VllmConfig(
        model_config=mc,
        cache_config=cc,
        attention_config=AttentionConfig(disable_flashinfer_q_quantization=True),
    )
    spec = AttentionSpec(
        block_size=16, num_kv_heads=1, head_size=HD, dtype=torch.float8_e4m3fn
    )
    builder = RocmAiterUnifiedAttentionMetadataBuilder(
        spec, ["model.layers.0.attn"], cfg, dev
    )
    cm = _common([0, 16, 33], [0, 16, 33], [16, 17], 33)
    cap = builder.build_for_cudagraph_capture(cm)
    assert cap.mixed_decode_num_reqs == 0
    assert cap.mixed_prefill_cu_seqlens_q is None

    # Replay [1, 32] on captured graph and verify exact match against unsplit.
    with set_current_vllm_config(cfg):
        layer = Attention(
            GQA,
            HD,
            HD**-0.5,
            1,
            cache_config=cc,
            prefix="model.layers.0.attn",
            attn_backend=RocmAiterUnifiedAttentionBackend,
        ).to(device=dev, dtype=torch.bfloat16)
    kv = torch.zeros((8, 1, 16, 2 * HD), dtype=torch.bfloat16, device=dev)
    kv[:4, :, :, HD:] = 1.0
    kv[4:, :, :, HD:] = 2.0
    kv = kv.to(torch.float8_e4m3fn)
    q33 = torch.zeros((33, GQA, HD), dtype=torch.bfloat16, device=dev)
    out_cap = torch.empty_like(q33)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        layer.impl.forward(layer, q33, None, None, kv, cap, out_cap)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=stream):
            layer.impl.forward(layer, q33, None, None, kv, cap, out_cap)
        cap.query_start_loc.copy_(
            torch.tensor([0, 1, 33], dtype=torch.int32, device=dev)
        )
        cap.seq_lens.copy_(torch.tensor([16, 32], dtype=torch.int32, device=dev))
        g.replay()
    torch.cuda.current_stream().wait_stream(stream)
    assert out_cap[0, 0, 0].item() == 1.0
    assert torch.all(out_cap[1:33, 0, 0] == 2.0)

    # 2. Adaptive verification: skip host mixed split when CPU/GPU lens diverge.
    cfg_adapt = VllmConfig(
        model_config=mc,
        cache_config=cc,
        attention_config=AttentionConfig(disable_flashinfer_q_quantization=True),
        speculative_config=SpeculativeConfig(
            method="ngram",
            num_speculative_tokens=4,
            enable_adaptive_verification=True,
        ),
    )
    builder_adapt = RocmAiterUnifiedAttentionMetadataBuilder(
        spec, ["model.layers.0.attn"], cfg_adapt, dev
    )
    cm_adapt = _common([0, 2, 4, 21], [0, 3, 4, 21], [14, 12, 17], 17)
    meta_adapt = builder_adapt.build(0, cm_adapt)
    assert meta_adapt.mixed_decode_num_reqs == 0
    assert meta_adapt.mixed_prefill_cu_seqlens_q is None

    # 3. Eager non-adaptive mixed batch keeps the split fast path and matches unsplit.
    cm_eager = _common([0, 4, 8, 40], [0, 4, 8, 40], [16, 16, 32], 32)
    meta_eager = builder.build(0, cm_eager)
    assert meta_eager.mixed_decode_num_reqs == 2
    assert meta_eager.mixed_decode_num_tokens == 8
    assert meta_eager.mixed_decode_max_q_len == 4
    kv3 = torch.zeros((12, 1, 16, 2 * HD), dtype=torch.bfloat16, device=dev)
    kv3[:4, :, :, HD:] = 1.0
    kv3[4:8, :, :, HD:] = 2.0
    kv3[8:, :, :, HD:] = 3.0
    kv3 = kv3.to(torch.float8_e4m3fn)
    q40 = torch.zeros((40, GQA, HD), dtype=torch.bfloat16, device=dev)
    out_split = torch.empty_like(q40)
    layer.impl.forward(layer, q40, None, None, kv3, meta_eager, out_split)
    assert out_split[:4, 0, 0].tolist() == [1.0] * 4
    assert out_split[4:8, 0, 0].tolist() == [2.0] * 4
    assert out_split[8:, 0, 0].tolist() == [3.0] * 32
