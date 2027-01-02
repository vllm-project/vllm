# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo specialized decode kernels vs the stock ops (one GPU, SM100+)."""

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.platforms import current_platform
from vllm.utils.platform_utils import num_compute_units

pytestmark = pytest.mark.skipif(
    not current_platform.is_device_capability_family(100), reason="needs SM100"
)

E, K, H, SCALE = 256, 8, 8192, 2.828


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


def _check_routing(routing, logits, bias, ids, w, layout):
    from vllm.models.ergo.nvidia.specialized_decode import routing as R

    offset, num_local, tile = layout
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
    if num_local == E:
        assert routing.destinations is not None
        assert routing.destinations.cpu()[expanded].tolist() == list(range(ids.numel()))


ROUTING_CASES = [
    (b, (32, 32, 8)) for b in (1, 9, 16, 17, 18, 27, 32, 33, 36, 45, 54, 63, 64)
] + [
    (9, (0, 256, 8)),
    (33, (224, 32, 16)),
    (64, (64, 32, 8)),
    (27, (64, 64, 16)),
    (27, (0, 256, 16)),
]
# TP8 with all 256 experts local, including partial and full mask words.
ROUTING_CASES += [
    (b, (0, 256, 8)) for b in (72, 117, 126, 128, 129, 225, 256, 257, 324, 400)
]
ROUTING_CASES += [(126, (32, 32, 16)), (256, (0, 256, 16))]


def _routing_bias(scores, dev, gen):
    """random: spread scores; ties: every token picks experts 0-7 (each takes
    all tokens); skew: 12 hot experts take most routes."""
    if scores == "ties":
        return torch.zeros(E, device=dev)
    bias = torch.randn(E, device=dev, generator=gen) * 0.01
    if scores == "skew":
        bias[torch.randperm(E, device=dev, generator=gen)[:12]] += 4.0
    return bias


@pytest.mark.parametrize("b,layout", ROUTING_CASES)
@pytest.mark.parametrize("scores", ["random", "ties", "skew"])
def test_routing(b, layout, scores):
    """Check routing and FlashInfer slot extents after workspace reuse."""
    from flashinfer.fused_moe import core as fi

    from vllm.models.ergo.nvidia.specialized_decode import routing as R

    offset, num_local, tile = layout
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(b)
    logits = torch.randn(b, E, device=dev, generator=gen) * 2
    bias = _routing_bias(scores, dev, gen)
    if scores == "ties":
        logits.zero_()
    slots = torch.arange(R.MAX_TOKENS * K, device=dev) if num_local == E else None
    routing = R.ErgoRouting(offset, num_local, tile, dev, slots)
    ids = torch.empty(R.MAX_TOKENS, K, dtype=torch.int32, device=dev)
    w = torch.empty(R.MAX_TOKENS, K, device=dev)
    routing(
        torch.randn(R.MAX_TOKENS, E, device=dev, generator=gen), bias, SCALE, ids, w
    )
    ids, w = ids[:b], w[:b]
    routing(logits, bias, SCALE, ids, w)
    _check_routing(routing, logits, bias, ids, w, layout)
    fi_slot = fi.trtllm_moe_allocate_routing_metadata_multi_tile(
        ids, num_experts=E, top_k=K, local_expert_offset=offset,
        num_local_experts=num_local, tile_ns=(tile,),
        routing_input_mode=fi.RoutingInputMode.UnpackedPrecomputed,
        topk_weights=w,
    ).slots[0]  # fmt: skip
    assert [t.shape for t in routing.slot(w).tensors()] == [
        t.shape for t in fi_slot.tensors()
    ]


@pytest.mark.skipif(
    current_platform.is_device_capability(107), reason="SM107 uses a different MMA"
)
def test_persistent_routed_moe():
    """Compare every live BF16 row, including a slot beyond the decode cap."""
    from flashinfer.fused_moe import core as fi

    from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
    from vllm.models.ergo.nvidia.ops.mxfp8_quant import mxfp8_quantize
    from vllm.models.ergo.nvidia.ops.routed_moe import (
        INTERMEDIATE,
        TILE,
        routed_moe,
    )
    from vllm.models.ergo.nvidia.specialized_decode.routing import MAX_TOKENS

    gen = torch.Generator(device="cuda").manual_seed(17)

    def weights(n, k):
        # Both kernels read the same packed, shuffled MXFP4 bytes.
        w = torch.randint(
            256, (E, n, k // 2), device="cuda", generator=gen, dtype=torch.uint8
        )
        s = torch.randint(
            117, 122, (E, n, k // 32), device="cuda", generator=gen, dtype=torch.uint8
        )
        return w, s.view(torch.float8_e4m3fn)

    w1, s1 = weights(INTERMEDIATE, H)
    w2, s2 = weights(H, INTERMEDIATE)
    job_counter = torch.zeros(1, dtype=torch.int32, device="cuda")

    for num_tokens in (1, 2, 9, 63, 127, 128, 129, MAX_TOKENS + 1):
        x = torch.randn(
            num_tokens, H, dtype=torch.bfloat16, device="cuda", generator=gen
        )
        q, scale, _ = mxfp8_quantize(x)
        logits = torch.randn(num_tokens, E, device="cuda", generator=gen)
        if num_tokens == 9:
            logits.zero_()  # Eight hot experts, each with a one-row tail.
        ids, scores = _stock_routing(logits, logits.new_zeros(E))
        meta = fi.trtllm_moe_allocate_routing_metadata_multi_tile(
            ids,
            num_experts=E,
            top_k=K,
            local_expert_offset=0,
            num_local_experts=E,
            tile_ns=(TILE,),
            routing_input_mode=fi.RoutingInputMode.UnpackedPrecomputed,
            topk_weights=scores,
        )
        fi.populate_trtllm_moe_routing_metadata_(meta, ids, scores)
        slot = meta.slots[0]
        tile_counters = ids.new_zeros(slot.cta_idx_xy_to_batch_idx.numel())
        live = slot.expanded_idx_to_permuted_idx
        actual = x.new_empty((num_tokens * K, H))
        destinations = torch.zeros_like(
            slot.permuted_idx_to_token_idx, dtype=torch.int64
        )
        destinations[live] = (
            actual.data_ptr() + torch.arange(num_tokens * K, device="cuda") * 2 * H
        )
        routed_moe(
            q,
            scale,
            w1,
            s1,
            w2,
            s2,
            slot,
            job_counter,
            tile_counters,
            destinations,
            ids.new_zeros(2),
            actual.numel(),
        )
        expected, *_ = fi.trtllm_fp4_block_scale_routed_moe(
            topk_ids=(ids, scores),
            routing_bias=None,
            hidden_states=q,
            hidden_states_scale=scale.view(torch.float8_e4m3fn),
            gemm1_weights=w1,
            gemm1_weights_scale=s1,
            gemm1_bias=None,
            gemm1_alpha=None,
            gemm1_beta=None,
            gemm1_clamp_limit=None,
            gemm2_weights=w2,
            gemm2_weights_scale=s2,
            gemm2_bias=None,
            output1_scale_scalar=None,
            output1_scale_gate_scalar=None,
            output2_scale_scalar=None,
            num_experts=E,
            top_k=K,
            n_group=None,
            topk_group=None,
            intermediate_size=INTERMEDIATE,
            local_expert_offset=0,
            local_num_experts=E,
            routed_scaling_factor=None,
            routing_method_type=RoutingMethodType.Renormalize,
            do_finalize=False,
            enable_pdl=True,
            activation_type=fi.ActivationType.Relu2.value,
            routing_metadata=slot,
        )
        assert torch.equal(actual, expected.view(-1, H).index_select(0, live))
        assert job_counter.item() == 0


@pytest.mark.parametrize("b,layout", ROUTING_CASES)
@pytest.mark.parametrize("scores", ["random", "ties", "skew"])
def test_router(b, layout, scores):
    """Check bitwise routing against a reference GEMM across repeated launches."""
    from vllm.models.ergo.nvidia.specialized_decode import routing as R

    offset, num_local, tile = layout
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(b)
    # Small dyadic inputs keep FP32 sums exact in any reduction order.
    gate = (torch.randint(-2, 3, (E, H), device=dev, generator=gen) / 64).bfloat16()
    if scores == "ties":
        gate.zero_()
    bias = _routing_bias(scores, dev, gen)
    # Exercise the deployed TP8 router capacity and its larger stress case.
    capacity = max(324, b)
    slots = torch.arange(capacity * K, device=dev) if num_local == E else None
    fused = R.ErgoRouting(offset, num_local, tile, dev, slots, capacity=capacity)
    ids = torch.empty(capacity, K, dtype=torch.int32, device=dev)
    w = torch.empty(capacity, K, device=dev)
    big = torch.randn(capacity, H, device=dev, generator=gen).bfloat16()
    fused.route(big, gate, bias, SCALE, ids, w)
    ids, w = ids[:b], w[:b]
    for _ in range(3):
        x = (torch.randint(-2, 3, (b, H), device=dev, generator=gen) / 2).bfloat16()
        fused.route(x, gate, bias, SCALE, ids, w)
        logits = torch.mm(x, gate.t(), out_dtype=torch.float32)
        _check_routing(fused, logits, bias, ids, w, layout)


@pytest.mark.parametrize(
    "m,hq,hkv,kind,rope,sms,nhd",
    [
        *[(m, 8, 1, "bf16", True, 148, False) for m in (1, 16, 27, 36, 54, 64)],
        *[(m, 8, 1, "fp8", m != 18, 148, False) for m in (9, 18, 45, 63)],
        *[
            (m, 8, 1, "query", True, sm, False)
            for sm in (None, 132, 148)
            for m in (97, 256)
        ],
        *[
            (m, 8, 1, "query", True, 148, False)
            for m in (65, 80, 88, 96, 144, 193, 217, 257, 324)
        ],
        *[(m, 8, 1, "random", True, 148, False) for m in (9, 64, 200, 324)],
        (128, 8, 1, "saturation", True, None, False),
        # The drafter's RoPE, over every tile width it uses.
        *[(m, 8, 1, "random", "neox", 148, False) for m in (1, 16, 64, 65, 224, 896)],
        # Several KV heads, where the two cache layouts differ.
        *[
            (*case, nhd)
            for case in (
                (32, 32, 4, "query", False, 148),
                (64, 16, 2, "query", True, 148),
                (128, 32, 4, "fp8", False, 148),
            )
            for nhd in (False, True)
        ],
    ],
)
def test_qkv_tcgen05(m, hq, hkv, kind, rope, sms, nhd):
    """Check FP32 projection, normalization, rotation and paged cache writes."""
    from vllm.models.ergo.nvidia.ops import qkv_tcgen05 as qkv

    neox = rope == "neox"
    d, eps, page = 128, 1e-6, 16 if m % 2 else 64
    with torch.device("cuda"):
        g = torch.Generator("cuda").manual_seed(0)
        table = None
        if rope:
            freqs = torch.outer(
                torch.arange(4096), 10000.0 ** (-torch.arange(0, d, 2) / d)
            )
            table = torch.cat([freqs.cos(), freqs.sin()], dim=-1)
            table = table.bfloat16() if neox else table
        qw, kw = torch.rand(d, generator=g) + 0.5, torch.rand(d, generator=g) + 0.5
        shape = ((hq + 2 * hkv) * d, H)
        if kind in ("random", "saturation"):
            x = torch.randn(m, H, generator=g).bfloat16()
            w = (torch.randn(shape, generator=g) * H**-0.5).bfloat16()
        else:
            x = (torch.randint(-2, 3, (m, H), generator=g) / 4).bfloat16()
            w = (torch.randint(-2, 3, shape, generator=g) / 8).bfloat16()
        pos = torch.randint(0, 4096, (m,), generator=g)
        slots = torch.randperm(64 * page, generator=g)[:m]
        slots[1::3] = -1
        query = kind in ("query", "saturation")
        fp8 = kind == "fp8" or query
        dtype = torch.uint8 if fp8 else torch.bfloat16
        # Include padding in the byte comparison.
        storage = torch.full((64, hkv * page * 2 * d + 16), 73, dtype=dtype)
        cache = storage[:, :-16].view(64, hkv, page, 2 * d)
        if nhd:
            cache = storage[:, :-16].view(64, page, hkv, 2 * d).transpose(1, 2)
        q = torch.empty(m, hq * d, dtype=x.dtype)
        q.view(torch.uint8).fill_(255)  # NaN
    sm = sms or num_compute_units(x.device.index)
    cfg = qkv.pick_cfg(m, hq + 2 * hkv, sm)
    args = (x, w, qw, kw, pos, table, slots, cache, q, eps)
    scale = (1 / 512,) * 3 if kind == "saturation" else (0.37, 1.83, 0.61)
    qkv.fused_ergo_qkv(
        *args,
        1 / scale[0] if fp8 else 1.0,
        1 / scale[1] if fp8 else 1.0,
        cfg=cfg if sms else None,
        neox=neox,
    )

    # Use the same K partitions to isolate epilogue error near cancellation.
    _, splits, _ = cfg
    proj = sum(
        torch.mm(a.flatten(1), b.flatten(1).t(), out_dtype=torch.float32)
        for a, b in zip(
            x.view(m, -1, qkv.BK).tensor_split(splits, 1),
            w.view(w.size(0), -1, qkv.BK).tensor_split(splits, 1),
        )
    ).view(m, -1, d)
    q_ref, k_ref, v_ref = proj.split([hq, hkv, hkv], dim=1)

    def normalize(t, weight):
        t = t * torch.rsqrt(t.square().mean(-1, keepdim=True) + eps) * weight
        if table is None:
            return t
        c, sn = table[pos, None].float().chunk(2, dim=-1)
        if neox:
            a, b = t.chunk(2, dim=-1)
            return torch.cat((a * c - b * sn, b * c + a * sn), -1)
        even, odd = t[..., ::2], t[..., 1::2]
        return torch.stack((even * c - odd * sn, odd * c + even * sn), -1).flatten(-2)

    def check(actual, expected, factor, exact=False):
        if actual.dtype == torch.bfloat16:
            if exact:
                assert torch.equal(actual, expected.bfloat16())
            else:
                torch.testing.assert_close(
                    actual.float(), expected, rtol=0.008, atol=1e-5
                )
        else:
            ref = (expected / factor).clamp(-448, 448).to(torch.float8_e4m3fn)
            # Compare adjacent E4M3 codes, treating the two zeros as equal.
            a = actual.view(torch.uint8).int()
            b = ref.view(torch.uint8).int()
            assert ((a & 127) != 127).all()
            a = torch.where(a >= 128, 128 - a, a)
            b = torch.where(b >= 128, 128 - b, b)
            assert (a - b).abs().max() <= (0 if exact else 1)

    valid = slots >= 0
    pages, offsets = slots[valid] // page, slots[valid] % page
    k, v = cache.transpose(1, 2)[pages, offsets].chunk(2, dim=-1)
    check(q.view(m, hq, d), normalize(q_ref, qw), scale[2])
    check(k, normalize(k_ref, kw)[valid], scale[0])
    check(v, v_ref[valid], scale[1], exact=kind not in ("random", "saturation"))
    untouched = torch.ones((64, page), dtype=torch.bool, device=x.device)
    untouched[pages, offsets] = False
    assert (cache.transpose(1, 2)[untouched] == 73).all()
    assert (storage[:, -16:] == 73).all()
    if kind == "saturation":
        assert (cache.view(torch.float8_e4m3fn).float().abs() == 448).any()


@pytest.mark.parametrize("m", [1, 9, 16, 72, 117, 126, 128, 129, 233, 256, 257, 399])
# Shared up, and a split-K of 3 with uneven K steps (17 over 3 ranks at 148 SMs).
@pytest.mark.parametrize("n,k", [(1024, 8192), (6144, 1088)])
def test_gemm(m, n, k):
    """The local-store epilogue (test_collectives covers the mailbox)."""
    from vllm.models.ergo.nvidia.specialized_decode.decode import Gemm

    rng = torch.Generator(device="cuda").manual_seed(m + n)
    weight = (torch.randint(-2, 3, (n, k), device="cuda", generator=rng) / 8).bfloat16()
    x = (torch.randint(-2, 3, (m, k), device="cuda", generator=rng) / 4).bfloat16()
    out = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
    # Not a shared expert: SmallMTcgen05 at every m (no cuBLAS above 16).
    Gemm(weight, rows=(m,)).run(x, out)
    assert torch.equal(out, (x.float() @ weight.float().t()).bfloat16())


def _fp32_decode_attn_ref(q, k, v, seq_len, scale, window):
    """FP32 sliding-window verify-decode attention: m query tokens (the last m
    positions), 8 query heads on one KV head, head_dim 128."""
    m = q.shape[0]
    k, v = (t[:seq_len].float().view(seq_len, 128) for t in (k, v))
    scores = q.view(m, 8, 128).float() @ k.t()
    pos = torch.arange(seq_len, device=q.device)[None, :]
    lim = torch.arange(seq_len - m, seq_len, device=q.device)[:, None]
    mask = (pos <= lim) & (pos >= lim - window + 1)
    scores = (scores * scale).masked_fill(~mask[:, None], float("-inf"))
    return (scores.softmax(-1) @ v).reshape(m, 1024).nan_to_num()


def _swa_batch(m, seq_lens, page, seed):
    """Build strided BF16 Q, page-shuffled HND BF16 KV cache, block tables, and
    sequence-ordered KV rows for SWA tests."""
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(seed)
    reqs = len(seq_lens)
    pages = (max(seq_lens) + page - 1) // page + 1
    kv_seq = torch.randn(reqs, 1, pages * page, 256, device=dev, generator=gen) * 0.25
    kv = torch.empty(reqs * pages, 1, page, 256, dtype=torch.bfloat16, device=dev)
    bt_rows = []
    for r, n in enumerate(seq_lens):
        kv_seq[r, :, n:] = float("nan")
        perm = torch.randperm(pages, dtype=torch.int32, device=dev, generator=gen)
        kv[perm + r * pages] = (
            kv_seq[r].bfloat16().view(1, pages, page, 256).transpose(0, 1)
        )
        bt_rows.append(perm + r * pages)
    q = (
        torch.randn(reqs * m, 1024 + 256, device=dev, generator=gen).bfloat16()[
            :, :1024
        ]
        * 0.25
    )
    return q, kv, torch.stack(bt_rows).contiguous(), kv_seq


@pytest.mark.parametrize(
    ("requests", "m", "page"),
    [
        # Low-concurrency cluster-split path (<= 8 requests), incl. odd Q=7,9 & Q=16.
        (1, 1, 16),
        (7, 7, 64),
        (7, 8, 64),
        (7, 9, 16),
        (7, 9, 64),
        (7, 16, 64),
        # High-concurrency tcgen05 1-CTA path (8 < requests <= num_sms).
        (16, 7, 64),
        (16, 8, 64),
        (16, 9, 16),
        (16, 9, 64),
        (32, 9, 128),
        # High-concurrency tcgen05 2-CTA path (requests > num_sms).
        (160, 9, 64),
        (160, 7, 64),
    ],
)
def test_swa_attention(requests, m, page):
    """Packed requests vs FP32 across cluster-split and tcgen05 (1-CTA / 2-CTA),
    strided Q, window edges, and empty padding requests. Cache slots
    past each seq_len hold NaN, which must not reach the output."""
    from vllm.models.ergo.nvidia.specialized_decode import swa_attention as swa

    window, scale = 512, 128.0**-0.5
    edge_lens = [519, 16, 520, 521, 1024, 4097, 0, 1, 7, 9, 63, 64, 65, 511, 512, 513]
    seq_lens = [edge_lens[i % len(edge_lens)] for i in range(requests)]
    q, kv, block_table, kv_seq = _swa_batch(
        m,
        seq_lens,
        page,
        requests * 10000 + m * 100 + page,
    )
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32, device=q.device)
    out_buf = torch.full_like(q, float("nan")).contiguous()
    out = swa.ergo_swa(q, kv, block_table, seq_lens_t, out_buf, scale, window, m)
    if m == 9 and page == 64:
        g = torch.cuda.CUDAGraph()
        out_buf.fill_(float("nan"))
        with torch.cuda.graph(g):
            swa.ergo_swa(q, kv, block_table, seq_lens_t, out_buf, scale, window, m)
        g.replay()
        out = out_buf
    assert out.shape == q.shape and out.isfinite().all()
    for r, seq_len in enumerate(seq_lens):
        rows = out[r * m : (r + 1) * m]
        if seq_len == 0:
            assert torch.equal(rows, torch.zeros_like(rows))
            continue
        k, v = kv_seq[r].bfloat16().transpose(0, 1).split(128, dim=-1)
        ref = _fp32_decode_attn_ref(
            q[r * m : (r + 1) * m], k, v, seq_len, scale, window
        )
        rel = (rows.float() - ref).norm() / ref.norm()
        assert rel.item() < 5e-3, (
            f"request={r} seq_len={seq_len} rel_err={rel.item():.5f}"
        )


@pytest.mark.parametrize(
    "seq_lens,m,page",
    [
        ((1,), 8, 64),
        ((40000,), 9, 128),
        # Around the window, a tile and a page, with empty (padding) requests.
        ((0, 7, 127, 128, 129, 513, 32767, 32768, 32769, 32904, 0, 40000), 9, 64),
        ((0, 0, 0), 8, 128),
        # Several requests per CTA.
        (tuple(128 + (i * 257) % 1024 for i in range(160)), 8, 128),
    ],
)
def test_split_swa_attention(seq_lens, m, page):
    """The drafter's kernel vs FP32, replayed as the lengths change in place."""
    from vllm.models.ergo.nvidia.specialized_decode import global_attention as ga
    from vllm.models.ergo.nvidia.specialized_decode import swa_attention as swa

    scale, window = 128.0**-0.5, 32768
    q, kv, bt, kv_seq = _swa_batch(m, seq_lens, page, 300 + m)
    lens = torch.tensor(seq_lens, dtype=torch.int32, device=q.device)
    out = torch.empty_like(q).contiguous()

    def run():
        plan = None
        if len(seq_lens) > 1:
            plan = ga.ergo_global_attn_plan(lens, bt, window=window, q_tokens=m)
        swa.ergo_split_swa(q, kv, bt, lens, out, scale, window, plan=plan)

    # Warmup alone must cover the capture, which can't compile.
    for key in swa.SPLIT_SWA_JIT.get_warmup_keys(m, window, page):
        swa.SPLIT_SWA_JIT.compile(key)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for cut in (0, 1, 200):
        now = [max(n - cut, min(n, 1)) for n in seq_lens]
        lens.copy_(torch.tensor(now, dtype=torch.int32))
        out.fill_(float("nan"))
        graph.replay()
        for r, n in enumerate(now):
            rows = out[r * m : (r + 1) * m]
            if n == 0:
                assert not rows.any()
                continue
            k, v = kv_seq[r, 0].bfloat16().split(128, dim=-1)
            ref = _fp32_decode_attn_ref(q[r * m : (r + 1) * m], k, v, n, scale, window)
            _check_global(rows, ref.nan_to_num(), n)


def test_split_swa_large_values():
    """The drafter's V goes past the FP16 range."""
    from vllm.models.ergo.nvidia.specialized_decode import swa_attention as swa

    q, kv, bt, _ = _swa_batch(8, [256], 64, 42)
    q.zero_()
    kv[..., 128:] = 73728
    lens = torch.tensor([256], dtype=torch.int32, device=q.device)
    out = torch.empty_like(q).contiguous()
    swa.ergo_split_swa(q, kv, bt, lens, out, 128**-0.5, 32768)
    torch.testing.assert_close(out, torch.full_like(out, 73728), rtol=5e-3, atol=0)


def _global_case(m, seq_len, seed, page=128):
    """q, a page-shuffled FP8 cache whose unwritten slots hold FP8 NaN (0x7F),
    its block table, and the cache's K|V rows in sequence order."""
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(seed)
    spare = 3
    pages = (seq_len + page - 1) // page
    kv_seq = torch.randn(seq_len, 1, 256, device=dev, generator=gen).to(
        torch.float8_e4m3fn
    )
    kv = torch.full(
        (pages + spare, 1, page, 256), 0x7F, dtype=torch.uint8, device=dev
    ).view(torch.float8_e4m3fn)
    perm = torch.randperm(pages + spare, dtype=torch.int32, device=dev, generator=gen)
    bt = perm[None, :pages].contiguous()
    q = torch.randn(m, 1024, device=dev, generator=gen).bfloat16()
    return q, kv, bt, kv_seq


def _write_kv(kv, bt, kv_seq):
    page = kv.shape[2]
    pos = torch.arange(kv_seq.shape[0], device=kv.device)
    kv[bt[0, pos // page].long(), :, pos % page] = kv_seq


def _run_global(q, kv, bt, kv_seq, seq_len, num_ctas=None, v_scale=0.25):
    """Launch the kernel twice; check against FP32 and that the rerun on the
    reused workspace is bitwise equal. Returns the FP32 reference."""
    from vllm.models.ergo.nvidia.specialized_decode import global_attention as ga

    scale, k_scale = 128.0**-0.5, 0.5
    seq_lens = torch.tensor([seq_len], dtype=torch.int32, device=q.device)
    outs = [torch.full_like(q, float("nan")) for _ in range(2)]
    for out in outs:
        ga.ergo_global_attn(q, kv, bt, seq_lens, out, scale, k_scale, v_scale, num_ctas)
    ref = _global_ref(q, kv_seq, seq_len, scale, k_scale, v_scale)
    _check_global(outs[0], ref, seq_len)
    assert torch.equal(outs[0], outs[1])
    return ref


def _global_ref(q, kv_seq, seq_len, scale, k_scale, v_scale):
    """FP32 causal attention; rows with no key yet (seq_len < m) are zero."""
    k, v = kv_seq[:seq_len, 0].float().split(128, dim=-1)
    return _fp32_decode_attn_ref(q, k * k_scale, v * v_scale, seq_len, scale, seq_len)


def _check_global(out, ref, seq_len):
    assert not out.isnan().any()
    rel = (out.float() - ref).norm() / ref.norm()
    assert rel.item() < 4e-3, f"rel_err={rel.item():.5f}"
    assert not out[: max(0, out.shape[0] - seq_len)].any()


def _global_batch(m, seq_lens, seed, page=128):
    """Requests of seq_lens tokens and m query rows each, their pages offset
    into one cache: q, kv, block table and each request's _global_case."""
    reqs = [
        _global_case(m, max(n, 1), seed + r, page=page) for r, n in enumerate(seq_lens)
    ]
    bt = torch.zeros(len(seq_lens), max(r[2].shape[1] for r in reqs), dtype=torch.int32)
    base = 0
    for r, (_, kv_r, bt_r, kv_seq) in enumerate(reqs):
        _write_kv(kv_r, bt_r, kv_seq[: seq_lens[r]])
        bt[r, : bt_r.shape[1]] = bt_r[0].cpu() + base
        base += kv_r.shape[0]
    q = torch.cat([r[0] for r in reqs])
    return q, torch.cat([r[1] for r in reqs]), bt.cuda(), reqs


def _check_requests(m, seq_lens, reqs, out, scale, k_scale, v_scale):
    """Each request against its FP32 reference; empty requests give zeros."""
    for r, (n, (q_r, _, _, kv_seq)) in enumerate(zip(seq_lens, reqs)):
        rows = out[r * m : (r + 1) * m]
        if n == 0:
            assert not rows.any()
        else:
            ref = _global_ref(q_r, kv_seq, n, scale, k_scale, v_scale)
            _check_global(rows, ref, n)


def _run_requests(m, seq_lens, num_ctas=None, page=128):
    """Two launches back to back, the second with the lengths reversed, each
    request against its FP32 reference; empty requests give zeros. Plans are
    built first, as in decode, so non-PDL kernels separate them from the
    launches."""
    from vllm.models.ergo.nvidia.specialized_decode import global_attention as ga

    scale, k_scale, v_scale = 128.0**-0.5, 0.5, 0.25
    cases, launches = [], []
    for i, lens in enumerate((seq_lens, seq_lens[::-1])):
        q, kv, bt, reqs = _global_batch(m, lens, 100 * i, page=page)
        lens_t = torch.tensor(lens, dtype=torch.int32, device=q.device)
        plan = ga.ergo_global_attn_plan(lens_t, bt, num_ctas=num_ctas)
        out = torch.full_like(q, float("nan"))
        launches.append((q, kv, bt, lens_t, plan, out))
        cases.append((lens, reqs, out))
    # Inputs first, so the second main kernel directly follows the first merge.
    for q, kv, bt, lens_t, plan, out in launches:
        args = (scale, k_scale, v_scale, num_ctas)
        ga.ergo_global_attn(q, kv, bt, lens_t, out, *args, plan=plan)
    for lens, reqs, out in cases:
        _check_requests(m, lens, reqs, out, scale, k_scale, v_scale)


# 1, 2 and 3 softmax warps (10 = MAX_QT).
@pytest.mark.parametrize("m", [1, 5, 10])
def test_global_attention(m):
    """Global kernel vs FP32 at seq_len below M, two tiles (two CTAs), and
    every CTA with leftover tiles. Only the first seq_len rows are written each
    time, so the FP8 NaN past them must not reach the output. Then several
    requests: uneven, empty (padding) ones, and more than one lane chunk. Last,
    one CUDA graph, plan included, replayed as the lengths change in place;
    trailing zeros are a padded graph's unused requests."""
    from vllm.models.ergo.nvidia.specialized_decode import global_attention as ga

    q, kv, bt, kv_seq = _global_case(m, 32768, m)
    for seq_len in (1, 129, 32768):
        _write_kv(kv, bt, kv_seq[:seq_len])
        _run_global(q, kv, bt, kv_seq, seq_len)
    for seq_lens in (
        (9, 0, 129, 2048),
        (32768, 1, 4096, 300, 9, 0, 640),
        (0,) * 31 + (300,),
        (0, 0),
    ):
        _run_requests(m, seq_lens)
    _run_requests(m, tuple(range(0, 130 * 37, 37)))

    steps = (
        (5000, 129, 300, 40000),
        (129, 4000, 2048, 0),
        (300, 40000, 0, 0),
        (512, 128, 640, 0),  # 4, 1 and 5 partials on 148 SMs: around MERGE_UNITS
    )
    q, kv, bt, reqs = _global_batch(m, [max(n) for n in zip(*steps)], 7)
    lens_t = torch.tensor(steps[0], dtype=torch.int32, device=q.device)
    args = (128.0**-0.5, 0.5, 0.25)
    out = torch.empty_like(q)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        plan = ga.ergo_global_attn_plan(lens_t, bt)
        ga.ergo_global_attn(q, kv, bt, lens_t, out, *args, plan=plan)
    for lens in (*steps[1:], steps[0]):
        lens_t.copy_(torch.tensor(lens))
        out.fill_(float("nan"))
        graph.replay()
        _check_requests(m, lens, reqs, out, *args)


def test_global_attention_softmax_rescale():
    """A dominant key after O has accumulated a tile: 16 tiles on 8 CTAs and
    key 200 in CTA 0's second tile. Its score ~ 0.5 * 4 * sum|q| / sqrt(128)
    ~ 18, others ~ N(0, 0.7)."""
    q, kv, bt, kv_seq = _global_case(10, 2048, 1)
    kv_seq[200, :, :128] = 4.0
    _write_kv(kv, bt, kv_seq)
    _run_global(q.abs(), kv, bt, kv_seq, 2048, num_ctas=8)


def test_global_attention_output_past_fp16():
    """V >= 2 everywhere, so every output is >= 2 * v_scale. The FP16 partials
    hold values before v_scale, which the merge kernel applies."""
    q, kv, bt, kv_seq = _global_case(10, 2048, 0)
    kv_seq[:, :, 128:] = (kv_seq[:, :, 128:].float().abs() + 2).to(kv_seq.dtype)
    _write_kv(kv, bt, kv_seq)
    ref = _run_global(q, kv, bt, kv_seq, 2048, v_scale=5e4)
    assert ref.abs().amin() > torch.finfo(torch.float16).max


def test_global_attention_ring_wraps():
    """1025 tiles on 8 CTAs: many wraps of the ring and its phases."""
    q, kv, bt, kv_seq = _global_case(10, 131073, 0)
    _write_kv(kv, bt, kv_seq)
    _run_global(q, kv, bt, kv_seq, 131073, num_ctas=8)


@pytest.mark.parametrize(
    "seq_lens,num_ctas",
    [
        # More tiles than CTAs.
        ((1000, 0, 129, 2048), 5),
        # Several short requests per CTA, empty ones, boundaries on a tile.
        ((1, 0, 128, 129, 0, 0, 256, 9, 640, 1, 0, 2000) * 3, 7),
        # Empty requests across the planner's 32-request chunks.
        ((0,) * 40 + (300, 0, 5000) + (0,) * 30, 7),
        # One long request on most CTAs beside one-tile ones.
        ((131072,) + (128,) * 9, None),
        # Several long requests between short and empty ones.
        ((40000, 9, 40000, 0, 40000, 129, 40000), None),
    ],
)
def test_global_attention_plan(seq_lens, num_ctas):
    _run_requests(9, seq_lens, num_ctas=num_ctas)


@pytest.mark.parametrize("page", [64, 128])
def test_global_attention_page_size(page):
    q, kv, bt, kv_seq = _global_case(9, 4096, 17 + page, page=page)
    for seq_len in (1, 64, 65, 128, 129, 512, 4096):
        _write_kv(kv, bt, kv_seq[:seq_len])
        _run_global(q, kv, bt, kv_seq, seq_len)
    _run_requests(9, (1, 64, 65, 0, 129, 2048, 32768), page=page)
    _run_requests(9, (128,) * 8, page=page)
    _run_requests(9, (512,) * 16, page=page)


@pytest.mark.parametrize("m", [7, 8])
def test_global_attention_query_tokens(m):
    _run_requests(m, (128,) * 16)
    _run_requests(m, (512, 128, 0, 512, 65, 2048), page=64)


def test_global_attention_interleaved_cache():
    """A cache whose pages interleave several layers' slots."""
    from vllm.models.ergo.nvidia.specialized_decode import global_attention as ga

    q, kv, bt, kv_seq = _global_case(9, 2048, 31, page=64)
    layers = torch.full((kv.shape[0], 1, 4, 64, 256), 0x7F, dtype=torch.uint8)
    kv = layers.to(kv.device).view(torch.float8_e4m3fn)[:, :, 2]
    assert ga.unsupported_cache(kv) is None
    _write_kv(kv, bt, kv_seq)
    _run_global(q, kv, bt, kv_seq, 2048)


def test_global_attention_unsupported():
    from vllm.models.ergo.nvidia.specialized_decode import global_attention as ga

    cache = torch.empty(8, 1, 128, 256, dtype=torch.float8_e4m3fn, device="cuda")
    assert ga.unsupported_cache(cache) is None
    assert ga.unsupported_cache(cache.view(4, 2, 128, 256)) is not None  # KV heads
    assert ga.unsupported_cache(cache.view(256, 1, 4, 256)) is not None  # page size
    assert ga.unsupported_cache(cache.view(torch.bfloat16)) is not None
    assert ga.unsupported_query(11, 8) is not None
    assert ga.unsupported_query(9, 16) is not None


@pytest.mark.parametrize("backend", ["flashinfer_cutedsl", "flashinfer_cutlass"])
@pytest.mark.parametrize("k,n", [(H, 1024), (1024, H)])
@torch.inference_mode()
def test_shared_mxfp8(k, n, backend, tmp_path, default_vllm_config, dist_init):
    """The decode FFN's MXFP8 quant: FlashInfer's values and scales, the
    row-major ones for the routed experts too, and the GEMM's output."""
    from transformers import LlamaConfig

    from vllm.config import ModelConfig
    from vllm.config.quantization import QuantizationConfigArgs
    from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.model_executor.layers.quantization.online.base import (
        OnlineQuantizationConfig,
    )
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
        swizzle_mxfp8_scale,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        kMxfp8Dynamic,
    )
    from vllm.models.ergo.nvidia.ops.mxfp8_quant import mxfp8_quantize

    LlamaConfig(architectures=["LlamaForCausalLM"]).save_pretrained(tmp_path)
    default_vllm_config.model_config = ModelConfig(
        model=str(tmp_path), dtype="bfloat16", skip_tokenizer_init=True
    )
    default_vllm_config.kernel_config.linear_backend = backend
    with torch.device("cuda"):
        linear = ReplicatedLinear(
            k,
            n,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=OnlineQuantizationConfig(
                QuantizationConfigArgs(linear="mxfp8")
            ),
            disable_tp=True,
        )
        gen = torch.Generator(device="cuda").manual_seed(7)
        weight = torch.randn(n, k, dtype=torch.bfloat16, generator=gen) / k**0.5
        linear.weight.weight_loader(linear.weight, weight)
        assert linear.quant_method.kernel.input_quant_key() == kMxfp8Dynamic
        for m in (*range(1, 65), 129, 256):
            x = torch.randn(m, k, dtype=torch.bfloat16, generator=gen)
            # Scale edges: amax exactly 448 * 2^-3 and just above, a signed-zero
            # block, and a block whose amax / 448 is subnormal.
            x[:, :32], x[:, 32:64], x[:, 64:96], x[:, 96:128] = 56, 56.5, -0.0, 1e-38
            # The fused ReLU² rounds once from FP32 (stock rounds to BF16 first, so
            # it can differ by one FP8 step); these inputs are exact in BF16, so both
            # must agree bit for bit.
            relu2_x = (
                torch.randint(-8, 9, (m, k), dtype=torch.bfloat16, generator=gen) / 4
            )
            for a, relu2 in ((x, False), (relu2_x, True)):
                q, scale, swizzled = mxfp8_quantize(a, relu2=relu2)
                assert swizzled is not None
                y = torch.relu(a).square() if relu2 else a
                expected_q, expected_scale = mxfp8_e4m3_quantize(y, False, 256)
                assert torch.equal(q.view(torch.uint8), expected_q.view(torch.uint8))
                assert torch.equal(scale, expected_scale)
                valid = swizzle_mxfp8_scale(torch.ones_like(scale), m, k) == 1
                expected = swizzle_mxfp8_scale(scale, m, k)
                assert torch.equal(swizzled[valid], expected[valid])
                # The swizzled padding is unset: the GEMM must not depend on it.
                actual = linear.quant_method.apply(
                    linear,
                    QuantizedActivation(q, swizzled, y.dtype, y.shape, kMxfp8Dynamic),
                )
                assert torch.equal(actual, linear.quant_method.apply(linear, y))


def test_swiglu_gemm():
    """Each size at which the kernel, its tactic or its tile count changes."""
    from vllm.models.ergo.nvidia.specialized_decode.drafter.gqa import SwigluGemm

    gen = torch.Generator(device="cuda").manual_seed(0)
    weight = torch.randn(4096, 8192, device="cuda", generator=gen) * 0.02
    weight = weight.bfloat16()
    gemm = SwigluGemm(weight, range(0))
    for m in (1, 8, 16, 17, 256, 257, 448):
        x = torch.randn(m, 8192, device="cuda", generator=gen).bfloat16()
        gate, up = (x.double() @ weight.double().t()).chunk(2, dim=-1)
        ref = torch.nn.functional.silu(gate) * up
        err = gemm(x).double() - ref
        assert err.norm() < 3e-3 * ref.norm(), m
