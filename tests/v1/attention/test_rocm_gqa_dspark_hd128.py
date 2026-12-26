# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for FlyDSL length-balanced GQA=8 HD=128 BF16-KV DSpark SW attention."""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.ops.flydsl_kernels import gqa_dspark_hd128, is_flydsl_available

HD = gqa_dspark_hd128.HD
GQA = gqa_dspark_hd128.GQA
PAGES = gqa_dspark_hd128.PAGE_SIZES


def _on_gfx950_with_flydsl() -> bool:
    if not current_platform.is_rocm() or not is_flydsl_available():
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
    cu_seqlens_q: list[int],
    window: int,
    causal: bool,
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
        kb = k[pages].reshape(-1, k.shape[2], HD)[:L].float()
        vb = v[pages].reshape(-1, v.shape[2], HD)[:L].float()
        kb = kb.repeat_interleave(GQA, dim=1)
        vb = vb.repeat_interleave(GQA, dim=1)
        qb = q[q0:q1].float()
        scores = torch.einsum("qhd,khd->hqk", qb, kb) * scale
        q_pos = torch.arange(L - ql, L, device=q.device)[:, None]
        k_pos = torch.arange(L, device=q.device)[None, :]
        mask = k_pos < (q_pos - window + 1)
        if causal:
            mask = mask | (k_pos > q_pos)
        scores = scores.masked_fill(mask, float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        out[q0:q1] = torch.einsum("hqk,khd->qhd", probs, vb).to(q.dtype)
    return out


def test_layout_supported_checks_bf16_pages_narrow_v_and_strides():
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

    # Narrower V (128-wide K, 64-wide V, 64-wide output) must be rejected.
    backing = torch.zeros((2, 1, 16, 192), dtype=torch.bfloat16)
    k_128, v_64 = backing.transpose(1, 2).split(128, dim=-1)
    q2 = torch.zeros((2, GQA, HD), dtype=torch.bfloat16)
    out_64 = torch.zeros((2, GQA, 64), dtype=torch.bfloat16)
    sl2 = torch.tensor([16, 16], dtype=torch.int32)
    bt2 = torch.tensor([[0], [1]], dtype=torch.int32)
    assert not gqa_dspark_hd128.layout_supported(q2, k_128, v_64, out_64, sl2, bt2)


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

    cu_q = [i * ql for i in range(n + 1)]
    ref = _reference(q, k, v, seq_lens, block_table, scale, cu_q, window, causal)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@requires_gfx950
@pytest.mark.parametrize("causal", [True, False])
def test_fast_dspark_hd128_ragged_cu_seqlens_q_matches_reference(causal: bool):
    gen = torch.Generator(device="cuda").manual_seed(707 + int(causal))
    q_lens = [1, 4, 2, 8]
    cu_q_list = [0, 1, 5, 7, 15]
    seq_lens = torch.tensor([17, 193, 600, 1500], dtype=torch.int32, device="cuda")
    page = 16
    kvh = 1
    window = 512
    n = len(q_lens)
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
    q = (
        torch.randn((cu_q_list[-1], GQA * kvh, HD), device="cuda", generator=gen) * 0.5
    ).to(torch.bfloat16)
    cu_q = torch.tensor(cu_q_list, dtype=torch.int32, device="cuda")
    out = torch.empty_like(q)
    scale = HD**-0.5

    res = gqa_dspark_hd128.fast_dspark_hd128(
        q,
        k,
        v,
        out,
        seq_lens,
        block_table,
        scale,
        max(q_lens),
        window,
        causal=causal,
        cu_seqlens_q=cu_q,
    )
    assert res is not None
    ref = _reference(q, k, v, seq_lens, block_table, scale, cu_q_list, window, causal)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@requires_gfx950
def test_balance_map_sw_per_row_split_cap_and_full_coverage():
    window = 32768
    ql = 1
    for lengths in ([4097, 64], [65536, 64], [65536, 65536, 65536], [65536, 0, 0, 0]):
        sl = torch.tensor(lengths, dtype=torch.int32, device="cuda")
        res = gqa_dspark_hd128.compute_balance_map(sl, 1, ql, window)
        assert res is not None
        groups, _, wgmap, wgstart = res
        splits = wgstart.diff().tolist()
        assert max(splits) <= gqa_dspark_hd128._MAX_SPLITS_PER_SEQ
        assert sum(splits) <= groups
        wm = wgmap.cpu()
        ws = wgstart.cpu().tolist()
        for row, L in enumerate(lengths):
            win_start = max(0, L - ql - window + 1)
            first_c = win_start // 16
            end_c = (L + 15) // 16
            expected_chunks = max(end_c - first_c, 0)
            if expected_chunks == 0:
                assert splits[row] == 0
                continue
            row_rows = wm[ws[row] : ws[row + 1]]
            assert torch.all(row_rows[:, 0] == row)
            assert torch.all(row_rows[:, 1] < row_rows[:, 2])
            assert torch.equal(row_rows[1:, 1], row_rows[:-1, 2])
            assert int(row_rows[0, 1]) == first_c
            assert int(row_rows[-1, 2]) == end_c
            assert int((row_rows[:, 2] - row_rows[:, 1]).sum()) == expected_chunks


@requires_gfx950
def test_cudagraph_variable_length_replay_uses_live_query_start_loc(monkeypatch):
    import vllm.envs as envs
    from vllm.config import CacheConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.v1.attention.backends.triton_attn import (
        TritonAttentionBackend,
        TritonAttentionMetadata,
    )

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    cc = CacheConfig(cache_dtype="bfloat16")
    cfg = VllmConfig(cache_config=cc)
    with set_current_vllm_config(cfg):
        layer = Attention(
            GQA,
            HD,
            HD**-0.5,
            1,
            cache_config=cc,
            per_layer_sliding_window=512,
            prefix="model.layers.0.attn",
            attn_backend=TritonAttentionBackend,
        ).to(device="cuda", dtype=torch.bfloat16)

    q = torch.zeros((8, GQA, HD), dtype=torch.bfloat16, device="cuda")
    kv = torch.zeros((2, 1, 16, 2 * HD), dtype=torch.bfloat16, device="cuda")
    kv[0, :, :, HD:] = 1.0
    kv[1, :, :, HD:] = 2.0
    meta = TritonAttentionMetadata(
        num_actual_tokens=8,
        max_query_len=4,
        query_start_loc=torch.tensor([0, 4, 8], dtype=torch.int32, device="cuda"),
        max_seq_len=16,
        seq_lens=torch.tensor([16, 16], dtype=torch.int32, device="cuda"),
        block_table=torch.tensor([[0], [1]], dtype=torch.int32, device="cuda"),
        seq_threshold_3D=128,
        num_par_softmax_segments=16,
        softmax_segm_output=torch.zeros(8, GQA, 16, HD, device="cuda"),
        softmax_segm_max=torch.zeros(8, GQA, 16, device="cuda"),
        softmax_segm_expsum=torch.zeros(8, GQA, 16, device="cuda"),
        causal=True,
    )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        warm = torch.empty_like(q)
        layer.impl.forward(layer, q, None, None, kv, meta, warm)
        assert meta.dspark_hd128_maps is not None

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
def test_shared_metadata_distinct_sliding_windows_both_orders(monkeypatch):
    import vllm.envs as envs
    from vllm.config import CacheConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.v1.attention.backends.triton_attn import (
        TritonAttentionBackend,
        TritonAttentionMetadata,
    )

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", False)
    cc = CacheConfig(cache_dtype="bfloat16")
    cfg = VllmConfig(cache_config=cc)

    def _layer(sw: int):
        with set_current_vllm_config(cfg):
            return Attention(
                GQA,
                HD,
                HD**-0.5,
                1,
                cache_config=cc,
                per_layer_sliding_window=sw,
                prefix=f"model.layers.{sw}.attn",
                attn_backend=TritonAttentionBackend,
            ).to(device="cuda", dtype=torch.bfloat16)

    l512, l1024 = _layer(512), _layer(1024)
    q = torch.zeros((2, GQA, HD), dtype=torch.bfloat16, device="cuda")
    kv = torch.zeros((256, 1, 16, 2 * HD), dtype=torch.bfloat16, device="cuda")
    kv.view(2, 2048, 2 * HD)[:, 1024:1536, HD:] = 1.0

    def _meta():
        return TritonAttentionMetadata(
            num_actual_tokens=2,
            max_query_len=1,
            query_start_loc=torch.tensor([0, 1, 2], dtype=torch.int32, device="cuda"),
            max_seq_len=2048,
            seq_lens=torch.tensor([2048, 2048], dtype=torch.int32, device="cuda"),
            block_table=torch.arange(256, dtype=torch.int32, device="cuda").view(
                2, 128
            ),
            seq_threshold_3D=128,
            num_par_softmax_segments=16,
            softmax_segm_output=torch.zeros(2, GQA, 16, HD, device="cuda"),
            softmax_segm_max=torch.zeros(2, GQA, 16, device="cuda"),
            softmax_segm_expsum=torch.zeros(2, GQA, 16, device="cuda"),
            causal=True,
        )

    def _run(layer, meta):
        out = torch.empty_like(q)
        layer.impl.forward(layer, q, None, None, kv, meta, out)
        return out

    fresh_512 = _run(l512, _meta())
    fresh_1024 = _run(l1024, _meta())
    assert abs(float(fresh_512.mean()) - 0.0) < 1e-3
    assert abs(float(fresh_1024.mean()) - 0.5) < 1e-2

    # Order 1: 512 -> 1024 sharing one metadata object.
    shared_ab = _meta()
    out_a = _run(l512, shared_ab)
    out_b = _run(l1024, shared_ab)
    assert shared_ab.dspark_hd128_maps is not None
    assert len(shared_ab.dspark_hd128_maps) == 2
    torch.testing.assert_close(out_a, fresh_512, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out_b, fresh_1024, atol=1e-3, rtol=1e-3)

    # Order 2: 1024 -> 512 sharing one metadata object.
    shared_ba = _meta()
    out_b2 = _run(l1024, shared_ba)
    out_a2 = _run(l512, shared_ba)
    assert shared_ba.dspark_hd128_maps is not None
    assert len(shared_ba.dspark_hd128_maps) == 2
    torch.testing.assert_close(out_b2, fresh_1024, atol=1e-3, rtol=1e-3)
    torch.testing.assert_close(out_a2, fresh_512, atol=1e-3, rtol=1e-3)


@requires_gfx950
def test_batch_invariance_gates_off_flydsl_dspark(monkeypatch):
    import vllm.envs as envs
    from vllm.config import CacheConfig, VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.attention.attention import Attention
    from vllm.v1.attention.backends.triton_attn import (
        TritonAttentionBackend,
        TritonAttentionMetadata,
    )
    from vllm.v1.attention.ops import triton_unified_attention

    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    monkeypatch.setattr(triton_unified_attention, "is_batch_invariant", True)
    cc = CacheConfig(cache_dtype="bfloat16")
    cfg = VllmConfig(cache_config=cc)
    with set_current_vllm_config(cfg):
        layer = Attention(
            GQA,
            HD,
            HD**-0.5,
            1,
            cache_config=cc,
            per_layer_sliding_window=1024,
            prefix="model.layers.0.attn",
            attn_backend=TritonAttentionBackend,
        ).to(device="cuda", dtype=torch.bfloat16)

    gen = torch.Generator(device="cuda").manual_seed(123)
    q = torch.randn((2, GQA, HD), dtype=torch.bfloat16, device="cuda", generator=gen)
    kv = torch.randn(
        (256, 1, 16, 2 * HD), dtype=torch.bfloat16, device="cuda", generator=gen
    )

    def _run_batch(lens: list[int]):
        n = len(lens)
        meta = TritonAttentionMetadata(
            num_actual_tokens=n,
            max_query_len=1,
            query_start_loc=torch.tensor(
                list(range(n + 1)), dtype=torch.int32, device="cuda"
            ),
            max_seq_len=max(lens),
            seq_lens=torch.tensor(lens, dtype=torch.int32, device="cuda"),
            block_table=torch.arange(128 * n, dtype=torch.int32, device="cuda").view(
                n, 128
            ),
            seq_threshold_3D=128,
            num_par_softmax_segments=16,
            softmax_segm_output=torch.zeros(n, GQA, 16, HD, device="cuda"),
            softmax_segm_max=torch.zeros(n, GQA, 16, device="cuda"),
            softmax_segm_expsum=torch.zeros(n, GQA, 16, device="cuda"),
            causal=True,
        )
        out = torch.empty_like(q[:n])
        layer.impl.forward(layer, q[:n], None, None, kv, meta, out)
        assert meta.dspark_hd128_maps is None
        return out[0]

    alone = _run_batch([512])
    paired = _run_batch([512, 512])
    beside_long = _run_batch([512, 2048])
    assert torch.equal(alone, paired)
    assert torch.equal(alone, beside_long)
