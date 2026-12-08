# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo specialized decode kernels vs the stock ops (one GPU, SM100+)."""

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_device_capability_family(100), reason="needs SM100"
)

E, K, H, SCALE = 256, 8, 8192, 2.828
# (expert offset, local experts, tile): EP 1 and EP 8 ranks.
LAYOUTS = [(0, 256, 8), (32, 32, 8), (224, 32, 16), (64, 32, 8)]


def _stock_routing(logits, bias):
    b = logits.shape[0]
    w = torch.empty(b, K, device=logits.device)
    ids = torch.empty(b, K, dtype=torch.int32, device=logits.device)
    ops.topk_sigmoid(w, ids, torch.empty_like(ids), logits, True, bias, SCALE)
    return ids, w


def _reference_metadata(ids, offset, num_local, tile):
    b = ids.shape[0]
    tokens: list[list[int]] = [[] for _ in range(num_local)]
    for t in range(b):
        for k in range(K):
            if 0 <= int(ids[t, k]) - offset < num_local:
                tokens[int(ids[t, k]) - offset].append(t)
    cta, batch, limit, perm = 0, [], [], []
    expanded = [-1] * (b * K)
    for e in range(num_local):
        n = len(tokens[e])
        ctas, row0 = -(-n // tile), cta * tile
        for j in range(ctas):
            batch.append(e)
            limit.append(min((cta + j + 1) * tile, row0 + n))
        perm += tokens[e] + [-1] * (ctas * tile - n)
        for r, t in enumerate(tokens[e]):
            expanded[t * K + [int(x) - offset for x in ids[t]].index(e)] = row0 + r
        cta += ctas
    return cta, expanded, batch, limit, perm


@pytest.mark.parametrize("b", [1, 8, 9, 16])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("ties", [False, True])
def test_routing(b, layout, ties):
    """Bitwise ids / weights vs topk_sigmoid; exact grouped-GEMM metadata."""
    from vllm.models.ergo.nvidia.specialized_decode import routing as R

    offset, num_local, tile = layout
    dev = torch.device("cuda")
    torch.manual_seed(b)
    logits = torch.randn(b, E, device=dev) * 2
    if ties:
        logits[:, ::3] = logits[:, :1]
    bias = torch.randn(E, device=dev) * 0.01
    routing = R.ErgoRouting(offset, num_local, tile, dev)
    ids = torch.empty(b, K, dtype=torch.int32, device=dev)
    w = torch.empty(b, K, device=dev)
    routing(logits, bias, SCALE, ids, w)
    ids_ref, w_ref = _stock_routing(logits, bias)
    torch.testing.assert_close(ids, ids_ref, rtol=0, atol=0)
    assert torch.equal(w.view(torch.int32), w_ref.view(torch.int32))
    m = routing.metadata.cpu()
    ctas, expanded, batch, limit, perm = _reference_metadata(
        ids.cpu(), offset, num_local, tile
    )
    assert m[R.META_NUM_CTAS] == ctas and m[R.META_PADDED_TOKENS] == ctas * tile
    for start, ref in (
        (R.META_EXPANDED_TO_PERMUTED, expanded),
        (R.META_CTA_BATCH, batch),
        (R.META_CTA_LIMIT, limit),
        (R.META_PERMUTED_TO_TOKEN, perm),
    ):
        assert m[start : start + len(ref)].tolist() == ref


@pytest.mark.parametrize("b", [1, 8, 9, 16])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_router(b, layout):
    """The fused gate GEMM + routing: logits as accurate as cuBLAS's, and the
    routing of those logits bitwise (repeated launches re-arm the ticket)."""
    from vllm.models.ergo.nvidia.specialized_decode import routing as R

    offset, num_local, tile = layout
    dev = torch.device("cuda")
    torch.manual_seed(b)
    x = torch.randn(b, H, device=dev).bfloat16()
    gate = (torch.randn(E, H, device=dev) * 0.02).bfloat16()
    bias = torch.randn(E, device=dev) * 0.01
    fused = R.ErgoRouting(offset, num_local, tile, dev)
    ids = torch.empty(b, K, dtype=torch.int32, device=dev)
    w = torch.empty(b, K, device=dev)
    for _ in range(3):
        fused.route(x, gate, bias, SCALE, ids, w)
    parts = fused.logits.view(R.ROUTER_SPLITS, R.MAX_TOKENS, E)[:, :b]
    logits = ((parts[0] + parts[1]) + parts[2]) + parts[3]
    exact = x.double() @ gate.double().t()
    cublas = torch.mm(x, gate.t(), out_dtype=torch.float32).double()
    err = (logits.double() - exact).abs().max().item()
    assert err <= 4 * (cublas - exact).abs().max().item()
    plain = R.ErgoRouting(offset, num_local, tile, dev)
    ids2, w2 = torch.empty_like(ids), torch.empty_like(w)
    plain(logits, bias, SCALE, ids2, w2)
    assert torch.equal(ids, ids2)
    assert torch.equal(w.view(torch.int32), w2.view(torch.int32))
    assert torch.equal(fused.metadata, plain.metadata)
    assert int(fused.ticket.item()) == 0


@pytest.mark.parametrize("m", [1, 8, 9, 16])
@pytest.mark.parametrize("kind", ["bf16", "fp8"])
@pytest.mark.parametrize("use_rope", [True, False])
def test_qkv_front(m, kind, use_rope):
    """Bitwise vs GEMM + fused_qk_norm_rope + reshape_and_cache_flash
    (integer-valued operands make every GEMM summation order exact)."""
    from vllm.models.ergo.nvidia.specialized_decode import qkv_front as qf

    hq, hkv, d, eps = 8, 1, 128, 1e-5
    dev = torch.device("cuda")
    torch.manual_seed(m)
    inv = 1.0 / (10000.0 ** (torch.arange(0, d, 2, device=dev).float() / d))
    freqs = torch.arange(131072, device=dev).float()[:, None] * inv
    cos_sin = torch.cat([freqs.cos(), freqs.sin()], dim=-1) if use_rope else None
    qw, kw = torch.rand(d, device=dev) + 0.5, torch.rand(d, device=dev) + 0.5
    x = (torch.randint(-2, 3, (m, H), device=dev) / 4).bfloat16()
    w = (torch.randint(-2, 3, ((hq + 2 * hkv) * d, H), device=dev) / 8).bfloat16()
    pages, page = 64, 16 if m % 2 else 64
    dtype = torch.bfloat16 if kind == "bf16" else torch.uint8
    cache_ref = torch.zeros(pages, hkv, page, 2 * d, device=dev, dtype=dtype)
    cache = cache_ref.clone()
    positions = torch.randint(0, 100000, (m,), device=dev)
    slots = torch.randperm(pages * page, device=dev)[:m]
    if m > 2:
        slots[m // 2] = -1
    qkv = x @ w.t()
    ops.fused_qk_norm_rope(
        qkv, hq, hkv, hkv, d, eps, qw, kw, cos_sin, False,
        positions if use_rope else None,
    )  # fmt: skip
    q_ref, k, v = qkv.split([hq * d, hkv * d, hkv * d], dim=-1)
    kc, vc = cache_ref.transpose(1, 2).split(d, dim=-1)
    one = torch.ones((), device=dev)
    torch.ops._C_cache_ops.reshape_and_cache_flash(
        k.reshape(m, hkv, d), v.reshape(m, hkv, d), kc, vc, slots,
        "auto" if kind == "bf16" else "fp8", one, one,
    )  # fmt: skip
    assert qf.unsupported(w, cache, cos_sin) is None
    q = torch.empty(m, hq * d, device=dev, dtype=torch.bfloat16)
    qf.qkv_front(x, w, qw, kw, positions, cos_sin, slots, cache, q, eps)
    assert torch.equal(q, q_ref)
    assert torch.equal(cache, cache_ref)


def _fp32_decode_attn_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    seq_len: int,
    scale: float,
    window: int | None = None,
) -> torch.Tensor:
    """Exact FP32 reference for verify-decode attention (1 req, 8 Q, 1 KV head)."""
    m = q.shape[0]
    qf = q.view(m, 8, 128).float()
    kf = k[:seq_len].float()
    vf = v[:seq_len].float()
    scores = torch.einsum("mhd,sd->mhs", qf, kf) * scale
    pos = torch.arange(seq_len, device=q.device)[None, :]
    lim = torch.arange(seq_len - m, seq_len, device=q.device)[:, None]
    mask = pos <= lim
    if window is not None:
        mask = mask & (pos >= lim - window + 1)
    scores = scores.masked_fill(~mask[:, None, :], float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.einsum("mhs,sd->mhd", probs, vf).reshape(m, 1024).bfloat16()


@pytest.mark.parametrize("m", [1, 8, 9, 16])
@pytest.mark.parametrize("page", [16, 64])
@pytest.mark.parametrize("seq_len", [16, 519, 520, 521, 1024])
def test_swa_attention(m, page, seq_len):
    """Ergo SWA kernel vs FP32 reference across M, page sizes, and window edges."""
    from vllm.models.ergo.nvidia.specialized_decode import swa_attention as swa

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(m * 1000 + page * 10 + seq_len)
    m_pad = swa.padded_tokens(m)
    pages = (seq_len + page - 1) // page + 1
    q_pad = torch.zeros(m_pad, 1024, dtype=torch.bfloat16, device=dev)
    q_pad[:m] = (
        torch.randn(m, 1024, dtype=torch.bfloat16, device=dev, generator=gen) * 0.25
    )
    kv = (
        torch.randn(
            pages, 1, page, 256, dtype=torch.bfloat16, device=dev, generator=gen
        )
        * 0.25
    )
    perm = torch.randperm(pages, dtype=torch.int32, device=dev, generator=gen)
    bt = perm.unsqueeze(0).contiguous()
    sl = torch.tensor([seq_len], dtype=torch.int32, device=dev)
    scale = 128.0**-0.5

    out_pad = torch.full((m_pad, 1024), float("nan"), dtype=torch.bfloat16, device=dev)
    swa.prepare(512, page, m)
    out = swa.ergo_swa(q_pad, kv, bt, sl, out_pad, scale, window=512, query_rows=m)

    flat_k = kv[perm, 0, :, :128].reshape(-1, 128)
    flat_v = kv[perm, 0, :, 128:].reshape(-1, 128)
    ref = _fp32_decode_attn_ref(q_pad[:m], flat_k, flat_v, seq_len, scale, window=512)
    rel = (out.float() - ref.float()).norm() / (ref.float().norm() + 1e-6)
    assert rel.item() < 5e-3, f"SWA rel_err={rel.item():.5f}"

    out_ref = out.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        swa.ergo_swa(q_pad, kv, bt, sl, out_pad, scale, window=512, query_rows=m)
    out_pad.fill_(float("nan"))
    g.replay()
    assert torch.equal(out_pad[:m], out_ref)


@pytest.mark.parametrize("page", [128])
@pytest.mark.parametrize("seq_len", [9, 129, 8192])
def test_global_attention(page, seq_len):
    """Ergo FP8 global tcgen05 attention vs FP32 reference, scales, and graph replay."""
    from vllm.models.ergo.nvidia.specialized_decode import global_attention as ga

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(page * 10000 + seq_len)
    ncl = ga.default_ncl(current_platform.num_compute_units())
    pages = (seq_len + page - 1) // page + 1
    q = torch.randn(9, 1024, dtype=torch.bfloat16, device=dev, generator=gen) * 0.25
    kv_bf16 = (
        torch.randn(
            pages, 1, page, 256, dtype=torch.bfloat16, device=dev, generator=gen
        )
        * 0.3
    ).clamp(-4.0, 4.0)
    kv_fp8 = kv_bf16.to(torch.float8_e4m3fn)
    perm = torch.randperm(pages, dtype=torch.int32, device=dev, generator=gen)
    sl = torch.tensor([seq_len], dtype=torch.int32, device=dev)
    scale, k_scale, v_scale = 128.0**-0.5 * 1.1, 0.75, 1.25

    ws = torch.zeros(ga.workspace_bytes(ncl), dtype=torch.uint8, device=dev)
    out = torch.full((9, 1024), float("nan"), dtype=torch.bfloat16, device=dev)
    ga.prepare(ncl, page)
    ga.ergo_global_attn(q, kv_fp8, perm, sl, out, ws, scale, k_scale, v_scale, ncl=ncl)

    flat_k = kv_fp8[perm, 0, :, :128].reshape(-1, 128).float() * k_scale
    flat_v = kv_fp8[perm, 0, :, 128:].reshape(-1, 128).float() * v_scale
    ref = _fp32_decode_attn_ref(q, flat_k, flat_v, seq_len, scale, window=None)
    rel = (out.float() - ref.float()).norm() / (ref.float().norm() + 1e-6)
    assert rel.item() < 5e-3, f"Global rel_err={rel.item():.5f}"

    out2 = torch.full_like(out, float("nan"))
    ga.ergo_global_attn(q, kv_fp8, perm, sl, out2, ws, scale, k_scale, v_scale, ncl=ncl)
    assert torch.equal(out, out2)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        ga.ergo_global_attn(
            q, kv_fp8, perm, sl, out2, ws, scale, k_scale, v_scale, ncl=ncl
        )
    out2.fill_(float("nan"))
    g.replay()
    assert torch.equal(out, out2)


def test_swa_tail_v_nan_and_inactive_ranks():
    """SWA ignores NaNs in unused tail V slots and never reads inactive DSMEM ranks."""
    from vllm.models.ergo.nvidia.specialized_decode import swa_attention as swa

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(777)
    m, page, seq_len = 9, 64, 9
    m_pad = swa.padded_tokens(m)
    q_pad = torch.zeros(m_pad, 1024, dtype=torch.bfloat16, device=dev)
    q_pad[:m] = (
        torch.randn(m, 1024, dtype=torch.bfloat16, device=dev, generator=gen) * 0.25
    )
    kv = torch.full((2, 1, page, 256), float("nan"), dtype=torch.bfloat16, device=dev)
    kv[0, 0, :seq_len] = (
        torch.randn(seq_len, 256, dtype=torch.bfloat16, device=dev, generator=gen)
        * 0.25
    )
    bt = torch.tensor([[0, 1]], dtype=torch.int32, device=dev)
    sl = torch.tensor([seq_len], dtype=torch.int32, device=dev)
    out_pad = torch.full((m_pad, 1024), float("nan"), dtype=torch.bfloat16, device=dev)
    swa.prepare(512, page, m)
    out = swa.ergo_swa(
        q_pad, kv, bt, sl, out_pad, 128.0**-0.5, window=512, query_rows=m
    )
    assert not torch.isnan(out).any(), (
        "NaN leaked from unused tail V or inactive DSMEM ranks!"
    )
    ref = _fp32_decode_attn_ref(
        q_pad[:m],
        kv[0, 0, :, :128],
        kv[0, 0, :, 128:],
        seq_len,
        128.0**-0.5,
        window=512,
    )
    rel = (out.float() - ref.float()).norm() / (ref.float().norm() + 1e-6)
    assert rel.item() < 5e-3


@pytest.mark.parametrize("page", [128, 256])
def test_global_attention_multitile_and_late_peak(page):
    """Force >32 tiles/cluster (ncl=1, ring reuse + O rescale on late peak tile)."""
    from vllm.models.ergo.nvidia.specialized_decode import global_attention as ga

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(9000 + page)
    ncl, seq_len = (
        1,
        4608,
    )  # 36 tiles across 8 CTAs -> 4-5 tiles/CTA (> ring reuse + O rescale)
    pages = (seq_len + page - 1) // page + 1
    q = torch.randn(9, 1024, dtype=torch.bfloat16, device=dev, generator=gen) * 0.5
    kv_bf16 = (
        torch.randn(
            pages, 1, page, 256, dtype=torch.bfloat16, device=dev, generator=gen
        )
        * 0.3
    ).clamp(-4.0, 4.0)
    perm = torch.randperm(pages, dtype=torch.int32, device=dev, generator=gen)
    # Place a Q-aligned key on the physical page mapped to the last logical tile
    # to deterministically exceed the online O-rescale threshold (>8 log2 units).
    late_phys = int(perm[(seq_len - 1) // page].item())
    q_dir = q[0, :128].float()
    q_dir = (q_dir / (q_dir.norm() + 1e-6) * 32.0).clamp(-4.0, 4.0).to(torch.bfloat16)
    kv_bf16[late_phys, 0, -16:, :128] = q_dir
    kv_fp8 = kv_bf16.clamp(-4.0, 4.0).to(torch.float8_e4m3fn)
    sl = torch.tensor([seq_len], dtype=torch.int32, device=dev)
    ws = torch.zeros(ga.workspace_bytes(ncl), dtype=torch.uint8, device=dev)
    out = torch.full((9, 1024), float("nan"), dtype=torch.bfloat16, device=dev)
    ga.prepare(ncl, page)
    ga.ergo_global_attn(q, kv_fp8, perm, sl, out, ws, 128.0**-0.5, 1.0, 1.0, ncl=ncl)

    flat_k = kv_fp8[perm, 0, :, :128].reshape(-1, 128).float()
    flat_v = kv_fp8[perm, 0, :, 128:].reshape(-1, 128).float()
    ref = _fp32_decode_attn_ref(q, flat_k, flat_v, seq_len, 128.0**-0.5, window=None)
    rel = (out.float() - ref.float()).norm() / (ref.float().norm() + 1e-6)
    assert rel.item() < 5e-3, f"Multi-tile global rel_err={rel.item():.5f}"


def test_global_attention_tail_v_nan():
    """Global FP8 attention ignores NaNs in unused tail V slots beyond seq_len."""
    from vllm.models.ergo.nvidia.specialized_decode import global_attention as ga

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(4242)
    ncl, page, seq_len = 2, 128, 129
    q = torch.randn(9, 1024, dtype=torch.bfloat16, device=dev, generator=gen) * 0.25
    kv_u8 = torch.full((2, 1, page, 256), 0x7F, dtype=torch.uint8, device=dev)
    kv_fp8 = kv_u8.view(torch.float8_e4m3fn)
    valid = (
        (
            torch.randn(seq_len, 256, dtype=torch.bfloat16, device=dev, generator=gen)
            * 0.3
        )
        .clamp(-4.0, 4.0)
        .to(torch.float8_e4m3fn)
    )
    kv_fp8[0, 0, :128] = valid[:128]
    kv_fp8[1, 0, :1] = valid[128:129]
    bt = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    sl = torch.tensor([seq_len], dtype=torch.int32, device=dev)
    ws = torch.zeros(ga.workspace_bytes(ncl), dtype=torch.uint8, device=dev)
    out = torch.full((9, 1024), float("nan"), dtype=torch.bfloat16, device=dev)
    ga.prepare(ncl, page)
    ga.ergo_global_attn(q, kv_fp8, bt, sl, out, ws, 128.0**-0.5, 1.0, 1.0, ncl=ncl)
    assert not torch.isnan(out).any(), "NaN leaked from unused tail FP8 V slots!"
    ref = _fp32_decode_attn_ref(
        q, valid[:, :128].float(), valid[:, 128:].float(), seq_len, 128.0**-0.5
    )
    rel = (out.float() - ref.float()).norm() / (ref.float().norm() + 1e-6)
    assert rel.item() < 5e-3, f"Tail-V NaN rel_err={rel.item():.5f}"
