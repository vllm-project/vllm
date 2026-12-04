# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM100 checks of Gemma 4's K == V single store: the fused QKV kernel's
640-byte rows and permuted q, byte for byte against the default kernel's
outputs, and trtllm-gen decode and context attention on those rows."""

import ctypes
import math

import pytest
import torch

from vllm.platforms import current_platform

if not (current_platform.is_cuda() and current_platform.has_device_capability(100)):
    pytest.skip("needs an SM100 GPU", allow_module_level=True)

from vllm.model_executor.layers.fusion import gemma4_qkv_fusion as fusion  # noqa: E402
from vllm.model_executor.models.gemma4 import (  # noqa: E402
    k_eq_v_single_store_spans,
    permute_head_dims,
)
from vllm.v1.kv_cache_layout import KVCacheLayout  # noqa: E402

HQ, HKV, D, R, N = 32, 4, 512, 64, 32
ROW = D + 2 * R
P_V, P_K = k_eq_v_single_store_spans(D, R)
FP8 = torch.float8_e4m3fn
EPS = 1e-6
G = 0.0601  # a 31B full layer's k_norm value (layers 5..59 range 0.0601-0.0654)


def _index(spans) -> torch.Tensor:
    return torch.cat([torch.arange(a, b) for a, b in spans]).cuda()


def _launchers():
    base = fusion._load_qkv_cuda_launcher()
    if base is None:
        pytest.skip("fused Gemma 4 QKV kernel unavailable (nvcc?)")
    return base, fusion._load_qkv_single_store_launcher()


def _cos_sin(max_pos: int, fp32: bool) -> torch.Tensor:
    """[max_pos, 512]: cos in columns 0..63, sin in 256..319, as the kernel
    reads them for 64 rotated pairs."""
    inv_freq = 1.0 / (1e6 ** (torch.arange(R, dtype=torch.float32) * 2 / D))
    ang = torch.arange(max_pos, dtype=torch.float32)[:, None] * inv_freq[None]
    cs = torch.zeros(max_pos, D)
    cs[:, :R] = ang.cos()
    cs[:, D // 2 : D // 2 + R] = ang.sin()
    return cs.cuda() if fp32 else cs.to(torch.bfloat16).cuda()


class _Case:
    def __init__(self, tokens: int, max_pos: int, cs_fp32: bool, seed: int):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        self.tokens = tokens
        self.qkv = torch.randn(tokens, (HQ + HKV) * D, generator=gen, device="cuda").to(
            torch.bfloat16
        )
        self.positions = torch.randint(
            0, max_pos, (tokens,), generator=gen, device="cuda", dtype=torch.int64
        )
        self.cos_sin = _cos_sin(max_pos, cs_fp32)
        self.q_norm_w = (torch.rand(D, generator=gen, device="cuda") * 2 + 0.5).to(
            torch.bfloat16
        )
        self.q_scale = torch.tensor([0.5], device="cuda")


def _launch(fn, case, k_norm_w, k_scale, v_scale, q_out, kv, slots, num_slot_tokens,
            scratch=None, tree=(0, 0)):  # fmt: skip
    k_sc, v_sc = scratch if scratch is not None else (None, None)
    if kv is not None:
        block_size = kv.shape[2]
        s0, s1, s2 = kv.stride(0), kv.stride(1), kv.stride(2)
    else:
        block_size, s0, s1, s2 = 1, 0, 0, 0
    rc = fn(
        case.qkv.data_ptr(),
        case.positions.data_ptr(),
        case.cos_sin.data_ptr(),
        1 if case.cos_sin.dtype == torch.float32 else 0,
        case.q_norm_w.data_ptr(),
        k_norm_w.data_ptr(),
        0 if slots is None else slots.data_ptr(),
        case.q_scale.data_ptr(),
        k_scale.data_ptr(),
        v_scale.data_ptr(),
        q_out.data_ptr(),
        0 if kv is None else kv.data_ptr(),
        0 if k_sc is None else k_sc.data_ptr(),
        0 if v_sc is None else v_sc.data_ptr(),
        case.tokens,
        num_slot_tokens,
        tree[0],
        tree[1],
        HQ,
        HKV,
        D,
        R,
        1,
        1 if q_out.dtype == FP8 else 0,
        block_size,
        s0,
        s1,
        s2,
        ctypes.c_float(EPS),
        ctypes.c_void_p(torch.cuda.current_stream().cuda_stream),
    )
    assert rc == 0
    torch.cuda.synchronize()


def _blhnc_layer_cache(num_blocks: int) -> torch.Tensor:
    """A full layer's 640-byte rows inside BLHNC blocks of 10 full layers,
    at the last layer's offset (layer 59)."""
    page = HKV * N * ROW
    buf = torch.full((num_blocks * 10 * page,), 0xFF, dtype=torch.uint8, device="cuda")
    return buf.as_strided(
        (num_blocks, HKV, N, ROW), (10 * page, N * ROW, ROW, 1), 9 * page
    )


@pytest.mark.parametrize("q_fp8", [True, False])
@pytest.mark.parametrize("cs_fp32", [True, False])
@pytest.mark.parametrize("path", ["normal", "trunk", "tree"])
def test_single_store_bytes_exact(q_fp8, cs_fp32, path):
    """B4 bytes = the default kernel's bytes, permuted: with k_norm = 1 and
    scales 1 the default kernel writes V = fp8(u) and K = fp8(RoPE(u)) in
    natural order, which are exactly the row's pieces."""
    base_fn, b4_fn = _launchers()
    tokens, num_blocks = 300, 16
    case = _Case(tokens, 4096, cs_fp32, seed=3)
    q_dtype = FP8 if q_fp8 else torch.bfloat16
    one = torch.ones(1, device="cuda")
    slots = torch.randperm(num_blocks * N, device="cuda")[:tokens].to(torch.int64)
    num_slot_tokens = tokens
    if path == "trunk":
        # #19 trunk / padded steps: rows past the slot mapping and -1 slots
        # are not written.
        num_slot_tokens = tokens - 37
        slots[::7] = -1
    tree = (40, 140) if path == "tree" else (0, 0)

    ref_kv = torch.zeros(num_blocks, HKV, N, 2 * D, dtype=torch.uint8, device="cuda")
    ref_q = torch.empty(tokens, HQ, D, dtype=q_dtype, device="cuda")
    ref_scratch = None
    if path == "tree":
        ref_scratch = tuple(
            torch.zeros(100, HKV, D, dtype=torch.uint8, device="cuda") for _ in range(2)
        )
    unit_norm = torch.ones(D, dtype=torch.bfloat16, device="cuda")
    _launch(base_fn, case, unit_norm, one, one, ref_q, ref_kv, slots,
            num_slot_tokens, ref_scratch, tree)  # fmt: skip

    kv = _blhnc_layer_cache(num_blocks)
    q = torch.empty(tokens, HQ, D, dtype=q_dtype, device="cuda")
    scratch = None
    if path == "tree":
        scratch = tuple(
            torch.zeros(100, HKV, D, dtype=torch.uint8, device="cuda") for _ in range(2)
        )
    # The single store ignores k_norm and both KV scales.
    k_norm = torch.full((D,), G, dtype=torch.bfloat16, device="cuda")
    _launch(b4_fn, case, k_norm, torch.tensor([G], device="cuda"),
            torch.tensor([3.0], device="cuda"), q, kv, slots, num_slot_tokens,
            scratch, tree)  # fmt: skip

    # q in P_K order.
    view = (lambda t: t.view(torch.uint8)) if q_fp8 else (lambda t: t)
    assert torch.equal(view(q), view(ref_q)[..., _index(P_K)])

    # Written rows: [V[R] | V[U] | K[R]] of the default kernel's natural-order
    # row; everything else untouched (0xFF).
    written = torch.zeros(num_blocks * N, dtype=torch.bool, device="cuda")
    valid = slots[:num_slot_tokens]
    written[valid[valid >= 0]] = True
    v_nat, k_nat = ref_kv[..., D:], ref_kv[..., :D]
    rot = _index(((0, R), (D // 2, D // 2 + R)))
    unrot = _index(((R, D // 2), (D // 2 + R, D)))
    expected = torch.cat([v_nat[..., rot], v_nat[..., unrot], k_nat[..., rot]], -1)
    got = kv.permute(0, 2, 1, 3).reshape(num_blocks * N, HKV, ROW)
    expected = expected.permute(0, 2, 1, 3).reshape(num_blocks * N, HKV, ROW)
    assert torch.equal(got[written], expected[written])
    assert bool((got[~written] == 0xFF).all())
    if path == "tree":
        k_sc, v_sc = scratch
        ref_k_sc, ref_v_sc = ref_scratch
        assert torch.equal(v_sc, ref_v_sc[..., _index(P_V)])
        assert torch.equal(k_sc, ref_k_sc[..., _index(P_K)])


def _attention_ref(q, k, v, q_lens, kv_len):
    """Causal attention at scale 1: q [sum q, HQ, D], k/v [B, L, HKV, D]."""
    out, start = [], 0
    kpos = torch.arange(kv_len, device=q.device)
    for b, ql in enumerate(q_lens):
        qq = q[start : start + ql].view(ql, HKV, HQ // HKV, D)
        logits = torch.einsum("qhgd,lhd->qhgl", qq, k[b])
        qpos = kv_len - ql + torch.arange(ql, device=q.device)
        logits.masked_fill_((kpos[None] > qpos[:, None])[:, None, None], -math.inf)
        out.append(torch.einsum("qhgl,lhd->qhgd", logits.softmax(-1), v[b]))
        start += ql
    return torch.cat(out).view(-1, HQ, D)


@pytest.mark.parametrize("kind", ["decode", "context"])
def test_trtllm_attention_on_single_store_rows(kind):
    """End to end on the rows the kernel writes: q in P_K order, k_scale = g,
    output un-permuted from P_V, against FP32 attention; today's layout is the
    control."""
    pytest.importorskip("flashinfer")
    from types import SimpleNamespace

    from flashinfer.decode import trtllm_batch_decode_with_kv_cache
    from flashinfer.prefill import trtllm_batch_context_with_kv_cache

    from vllm.v1.attention.backends.flashinfer import FlashInferImpl

    base_fn, b4_fn = _launchers()
    batch, kv_len = 2, 2048
    q_len = 16 if kind == "decode" else 256
    blocks_per_req = kv_len // N
    num_blocks = batch * blocks_per_req + 1
    block_table = (
        (torch.randperm(num_blocks - 1, device="cuda")[: batch * blocks_per_req] + 1)
        .view(batch, blocks_per_req)
        .to(torch.int32)
    )
    tokens = batch * kv_len
    case = _Case(tokens, kv_len, True, seed=11)
    case.positions = torch.arange(kv_len, device="cuda").repeat(batch)
    case.q_scale = torch.ones(1, device="cuda")
    t = torch.arange(kv_len, device="cuda")
    slots = torch.cat(
        [block_table[b, t // N].long() * N + t % N for b in range(batch)]
    ).to(torch.int64)
    one = torch.ones(1, device="cuda")
    k_norm = torch.full((D,), G, dtype=torch.bfloat16, device="cuda")
    g = float(k_norm[0])

    today_kv = torch.zeros(num_blocks, HKV, N, 2 * D, dtype=torch.uint8, device="cuda")
    q_today = torch.empty(tokens, HQ, D, dtype=FP8, device="cuda")
    _launch(base_fn, case, k_norm, one, one, q_today, today_kv, slots, tokens)
    b4_kv = _blhnc_layer_cache(num_blocks)
    q_b4 = torch.empty(tokens, HQ, D, dtype=FP8, device="cuda")
    _launch(b4_fn, case, k_norm, one, one, q_b4, b4_kv, slots, tokens)

    impl = SimpleNamespace(
        _kv_cache_views=None, is_kvcache_nvfp4=False, kv_cache_dtype="fp8",
        head_size=D, num_kv_heads=HKV,
    )  # fmt: skip
    b4_views = FlashInferImpl._get_kv_cache_views(impl, b4_kv, KVCacheLayout.BLHNC, ROW)
    impl._kv_cache_views = None
    today_views = FlashInferImpl._get_kv_cache_views(
        impl, today_kv, KVCacheLayout.LBHNC
    )

    # The last q_len rows of each request are the queries.
    rows = torch.cat(
        [
            torch.arange(b * kv_len + kv_len - q_len, (b + 1) * kv_len)
            for b in range(batch)
        ]
    ).cuda()
    queries = {"today": q_today[rows].contiguous(), "b4": q_b4[rows].contiguous()}
    workspace = torch.zeros(256 * 2**20, dtype=torch.uint8, device="cuda")
    seq_lens = torch.full((batch,), kv_len, dtype=torch.int32, device="cuda")
    outs = {}
    for name, views, bmm1 in (("today", today_views, 1.0), ("b4", b4_views, g)):
        out = torch.empty(batch * q_len, HQ, D, dtype=torch.bfloat16, device="cuda")
        if kind == "decode":
            trtllm_batch_decode_with_kv_cache(
                query=queries[name], kv_cache=views.kv, workspace_buffer=workspace,
                block_tables=block_table, seq_lens=seq_lens, max_seq_len=kv_len,
                bmm1_scale=bmm1, bmm2_scale=1.0, window_left=-1, out=out,
                kv_layout=views.layout_name, backend="trtllm-gen",
                q_len_per_req=q_len,
            )  # fmt: skip
        else:
            cum_q = torch.arange(batch + 1, dtype=torch.int32, device="cuda") * q_len
            cum_kv = torch.arange(batch + 1, dtype=torch.int32, device="cuda") * kv_len
            trtllm_batch_context_with_kv_cache(
                query=queries[name], kv_cache=views.kv, workspace_buffer=workspace,
                block_tables=block_table, seq_lens=seq_lens, max_q_len=q_len,
                max_kv_len=kv_len, bmm1_scale=bmm1, bmm2_scale=1.0, batch_size=batch,
                cum_seq_lens_q=cum_q, cum_seq_lens_kv=cum_kv, window_left=-1, out=out,
            )  # fmt: skip
        outs[name] = out.float()
    inv_p_v = torch.argsort(_index(P_V))
    outs["b4"] = outs["b4"].view(-1, HQ, D)[..., inv_p_v]

    # FP32 reference on the unquantized u (same q as today's kernel, FP8).
    x = case.qkv.float().view(tokens, HQ + HKV, D)[:, HQ:]
    u = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    cs = case.cos_sin[case.positions].float()
    cos, sin = cs[:, None, :R], cs[:, None, D // 2 : D // 2 + R]
    k = (g * u).clone()
    a, b = k[..., :R].clone(), k[..., D // 2 : D // 2 + R].clone()
    k[..., :R] = a * cos - b * sin
    k[..., D // 2 : D // 2 + R] = b * cos + a * sin
    ref = _attention_ref(
        queries["today"].float(),
        k.view(batch, kv_len, HKV, D),
        u.view(batch, kv_len, HKV, D),
        [q_len] * batch,
        kv_len,
    )
    # The B4 query is today's query in P_K order, so both see the same q.
    assert torch.equal(
        queries["b4"].view(torch.uint8),
        queries["today"].view(torch.uint8)[..., _index(P_K)],
    )

    def rel(o):
        return float((o - ref).norm() / ref.norm())

    err_today, err_b4 = rel(outs["today"]), rel(outs["b4"])
    print(f"{kind}: rel-L2 vs FP32 today {err_today:.4%}, single store {err_b4:.4%}")
    assert torch.isfinite(outs["b4"]).all()
    # FP8 KV keeps both within a few percent of FP32 (W5-3b: 5-6%); the single
    # store must not be measurably worse than today's layout.
    assert err_today < 0.08 and err_b4 < 0.08
    assert err_b4 < err_today * 1.1 + 0.002, (err_today, err_b4)


def test_permute_head_dims_graph_safe():
    """The drafter's q slice + cat replays under a CUDA graph."""
    q = torch.randn(64, HQ * D, device="cuda", dtype=torch.bfloat16)
    eager = permute_head_dims(q, D, P_K)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        permute_head_dims(q, D, P_K)
    torch.cuda.current_stream().wait_stream(stream)
    with torch.cuda.graph(graph):
        out = permute_head_dims(q, D, P_K)
    graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, eager)
