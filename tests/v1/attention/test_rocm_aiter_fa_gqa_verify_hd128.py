# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Head size 128 speculative-decode verify through `rocm_gqa_verify` (AITER FA).

GQA 8, FP8 e4m3 KV, bf16 Q, 1 to 9 query tokens per request (ragged), compared
against a float32 reference. The map is built the way the FA metadata builder does
(`map_buffers` + `verify_map` once per step, outside a CUDA graph). The gate tests
run anywhere; the kernel tests need gfx950 and FlyDSL.
"""

from dataclasses import dataclass
from itertools import accumulate

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.ops import rocm_gqa_verify
from vllm.v1.attention.ops.flydsl_kernels import is_flydsl_available

HD = rocm_gqa_verify.HEAD_SIZE_128
QL = rocm_gqa_verify.QUERY_LEN_128
K_SCALE = 0.75
V_SCALE = 1.25


def _on_gfx950_with_flydsl() -> bool:
    if not current_platform.is_rocm() or not is_flydsl_available():
        return False
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950()


requires_gfx950 = pytest.mark.skipif(
    not _on_gfx950_with_flydsl(), reason="needs gfx950 and FlyDSL"
)


@dataclass
class _Meta:
    query_start_loc: torch.Tensor
    seq_lens: torch.Tensor
    block_table: torch.Tensor


@dataclass
class _Layer:
    _k_scale: torch.Tensor
    _v_scale: torch.Tensor


def _cache(num_pages, kv_heads, page, device):
    """K and V views of a `[pages, kv_heads, page, 2 * 128]` FP8 pool (the backend's
    interleaved K | V layout)."""
    pool = torch.zeros(
        (num_pages, kv_heads, page, 2 * HD), dtype=torch.float8_e4m3fn, device=device
    )
    return pool, pool[..., :HD].permute(0, 2, 1, 3), pool[..., HD:].permute(0, 2, 1, 3)


def _reference(q, k, v, cu_q, lens, table, kv_heads, scale):
    heads = q.shape[1]
    group, page = heads // kv_heads, k.shape[1]
    out = torch.zeros(q.shape, dtype=torch.float32, device=q.device)
    for i, n in enumerate(lens):
        q0, q1 = int(cu_q[i]), int(cu_q[i + 1])
        ql = q1 - q0
        if n == 0 or ql == 0:
            continue
        pages = table[i, : (n + page - 1) // page].long()
        kk = k[pages].float().reshape(-1, kv_heads, HD)[:n] * K_SCALE
        vv = v[pages].float().reshape(-1, kv_heads, HD)[:n]
        s = torch.einsum(
            "thd,lhd->htl", q[q0:q1].float(), kk.repeat_interleave(group, dim=1)
        )
        pos = torch.arange(n, device=q.device)
        qpos = n - ql + torch.arange(ql, device=q.device)
        p = torch.softmax(
            (s * scale).masked_fill(pos[None, None, :] > qpos[None, :, None], -1e30),
            dim=-1,
        )
        out[q0:q1] = torch.einsum("htl,lhd->thd", p, vv.repeat_interleave(group, dim=1))
    return out * V_SCALE


def _case(lens, qlens, kv_heads, page, seed=0, device="cuda"):
    gen = torch.Generator(device=device).manual_seed(seed)
    n = len(lens)
    max_pages = max(1, max((x + page - 1) // page for x in lens))
    num_pages = n * max_pages + 3
    pool, k, v = _cache(num_pages, kv_heads, page, device)
    x = torch.randn(pool.shape, device=device, generator=gen) * 0.5
    pool.copy_(x.to(torch.float8_e4m3fn))
    perm = torch.randperm(num_pages, device=device, generator=gen)[: n * max_pages]
    table = perm.reshape(n, max_pages).to(torch.int32)
    cu_q = torch.tensor([0, *accumulate(qlens)], dtype=torch.int32, device=device)
    tokens = int(cu_q[-1])
    q = (
        torch.randn((tokens, 8 * kv_heads, HD), device=device, generator=gen)
    ).bfloat16()
    meta = _Meta(cu_q, torch.tensor(lens, dtype=torch.int32, device=device), table)
    layer = _Layer(
        torch.tensor(K_SCALE, device=device), torch.tensor(V_SCALE, device=device)
    )
    return q, k, v, meta, layer


def _run(q, k, v, out, meta, layer, maps=None, max_ql=QL):
    n = meta.seq_lens.numel()
    return rocm_gqa_verify.fast_verify(
        q, k, v, out, meta, n, q.shape[0], max_ql, HD**-0.5, 0, layer, maps
    )


def test_supports_layer_head_128_gates():
    if not is_flydsl_available():
        pytest.skip("needs FlyDSL")
    assert rocm_gqa_verify.supports_layer(8, 1, HD, None, None, 0.0)
    assert not rocm_gqa_verify.supports_layer(8, 1, HD, None, None, 0.0, windowed=True)
    assert not rocm_gqa_verify.supports_layer(16, 1, HD, None, None, 0.0)
    assert not rocm_gqa_verify.supports_layer(8, 1, 256, None, None, 0.0)


def test_decode_supported():
    assert rocm_gqa_verify.decode_supported(HD, 3, 3 * 9, 9)
    assert rocm_gqa_verify.decode_supported(HD, 3, 20, 9)  # ragged
    assert not rocm_gqa_verify.decode_supported(HD, 2, 20, 10)
    assert not rocm_gqa_verify.decode_supported(HD, 4, 4, 1)  # plain decode
    assert not rocm_gqa_verify.decode_supported(64, 3, 20, 8)  # head 64: uniform


@requires_gfx950
@pytest.mark.parametrize("page", [16, 32, 64, 128])
@pytest.mark.parametrize(
    "lens,qlens",
    [
        pytest.param([300, 9000], [9, 9], id="uniform9"),
        pytest.param([1, 9, 70000, 33, 4097], [1, 9, 9, 5, 2], id="ragged"),
        pytest.param([65536] * 16, [9] * 16, id="b16-64k"),
        pytest.param([1024, 262144, 2048, 3000], [9, 9, 9, 9], id="skewed-256k"),
    ],
)
@pytest.mark.parametrize("kv_heads", [1, 2, 8])
def test_fast_verify_matches_reference(page, lens, qlens, kv_heads):
    if kv_heads > 1 and max(lens) > 70000:
        pytest.skip("reference memory")
    q, k, v, meta, layer = _case(lens, qlens, kv_heads, page)
    out = torch.full_like(q, 7.0)
    assert _run(q, k, v, out, meta, layer, max_ql=max(qlens))
    ref = _reference(
        q, k, v, meta.query_start_loc, lens, meta.block_table, kv_heads, HD**-0.5
    )
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)


@requires_gfx950
def test_builder_map_in_persistent_buffers_and_cuda_graph_replay():
    """FA builds the map once per step into persistent buffers, outside the graph;
    the captured kernel must follow new seq_lens / query lengths on replay."""
    kv_heads, page = 1, 32
    steps = (
        ([4096, 20000, 512, 9], [9, 9, 9, 9]),
        ([30000, 7, 999, 4], [9, 3, 1, 2]),
    )
    # pages for the longest context each request reaches across the steps
    q, k, v, meta, layer = _case(
        [30000, 20000, 999, 9], [9] * 4, kv_heads, page, seed=3
    )
    meta.seq_lens.copy_(torch.tensor(steps[0][0], dtype=torch.int32))
    bufs = rocm_gqa_verify.map_buffers(64, q.device, HD)
    maps = rocm_gqa_verify.verify_map(
        meta.seq_lens, kv_heads, bufs, head_size=HD, cu_seqlens_q=meta.query_start_loc
    )
    assert maps is not None and maps[2].data_ptr() == bufs[0].data_ptr()
    out = torch.zeros_like(q)
    assert _run(q, k, v, out, meta, layer, maps)  # compile outside the capture
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _run(q, k, v, out, meta, layer, maps)
    for lens, qlens in steps:
        meta.seq_lens.copy_(torch.tensor(lens, dtype=torch.int32))
        meta.query_start_loc.copy_(
            torch.tensor([0, *accumulate(qlens)], dtype=torch.int32)
        )
        rocm_gqa_verify.verify_map(
            meta.seq_lens,
            kv_heads,
            bufs,
            head_size=HD,
            cu_seqlens_q=meta.query_start_loc,
        )
        out.fill_(7.0)
        g.replay()
        torch.accelerator.synchronize()
        ref = _reference(
            q, k, v, meta.query_start_loc, lens, meta.block_table, kv_heads, HD**-0.5
        )
        tok = sum(qlens)
        torch.testing.assert_close(out[:tok].float(), ref[:tok], atol=2e-2, rtol=2e-2)


@requires_gfx950
@pytest.mark.parametrize(
    "lens,qlens,window",
    [
        pytest.param([300], [9], 0, id="single-request"),
        pytest.param([300, 300], [1, 1], 0, id="plain-decode"),
        pytest.param([300, 300], [10, 10], 0, id="q10"),
        pytest.param([300, 300], [9, 9], 128, id="sliding-window"),
    ],
)
def test_fast_verify_declines(lens, qlens, window):
    q, k, v, meta, layer = _case(lens, qlens, 1, 32)
    out = torch.full_like(q, 7.0)
    n = len(lens)
    ran = rocm_gqa_verify.fast_verify(
        q, k, v, out, meta, n, q.shape[0], max(qlens), HD**-0.5, window, layer
    )
    assert not ran
    assert (out == 7.0).all()
