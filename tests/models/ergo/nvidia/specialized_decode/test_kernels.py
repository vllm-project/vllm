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
