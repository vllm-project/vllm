# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo specialized decode kernels vs the stock ops (one GPU, SM100+)."""

import tempfile

import pytest
import torch
import torch.distributed as dist

from vllm import _custom_ops as ops
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_device_capability_family(100), reason="needs SM100"
)

E, K, H, SCALE = 256, 8, 8192, 2.828
# The QKV front takes up to 64 rows in one launch.
GEMM_ROWS = [1, 8, 9, 16, 18, 27, 36, 45, 54, 64]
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


@pytest.mark.parametrize("m", GEMM_ROWS)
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
    if m > 16:
        slots[1] = slots[-1] = -1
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
    qf.prepare(kinds=(kind,), rows=(m,))
    q = torch.empty(m, hq * d, device=dev, dtype=torch.bfloat16)
    qf.qkv_front(x, w, qw, kw, positions, cos_sin, slots, cache, q, eps)
    assert torch.equal(q, q_ref)
    assert torch.equal(cache, cache_ref)


# wo and shared down share the [8192, 1024] shape.
GEMM_SHAPES = [("wo", 8192, 1024), ("shared_up", 1024, 8192)]


def _gemm(name, weight, mailbox, m):
    from vllm.models.ergo.nvidia.specialized_decode.decode import SHARED_UP, Gemm
    from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.policy import (  # noqa: E501
        OPROJ,
    )

    shape = SHARED_UP if name == "shared_up" else OPROJ
    return Gemm(weight, mailbox, shape=shape, rows=(m,))


@pytest.mark.parametrize("m", GEMM_ROWS)
@pytest.mark.parametrize("shape", GEMM_SHAPES)
def test_gemm(m, shape):
    """Exact GEMMs: the Unpooler up to 16 rows, cuBLAS above."""
    name, n, k = shape
    dev = torch.device("cuda")
    torch.manual_seed(m + n + k)
    weight = (torch.randint(-2, 3, (n, k), device=dev) / 8).bfloat16()
    x = (torch.randint(-2, 3, (m, k), device=dev) / 4).bfloat16()
    out = torch.empty(m, n, device=dev, dtype=torch.bfloat16)
    _gemm(name, weight, None, m).run(x, out)
    assert torch.equal(out, x @ weight.t())


def _gemm_mailbox_rank(rank, store):
    from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.mailbox import (  # noqa: E501
        LamportMailbox,
    )

    torch.accelerator.set_device_index(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group(
        "nccl", init_method=f"file://{store}", rank=rank, world_size=2, device_id=dev
    )
    try:
        for name, n, k in GEMM_SHAPES:
            mailbox = LamportMailbox(
                dist.group.WORLD,
                tp=2,
                rank=rank,
                capacity=max(GEMM_ROWS),
                width=n,
                device=dev,
            )
            for index, m in enumerate(GEMM_ROWS):
                stage = index % mailbox.tensor.shape[0]
                mailbox.stage_state[0].fill_(stage)
                mailbox.tensor[stage].view(torch.int16).fill_(-32768)
                dist.barrier()
                torch.manual_seed(1000 * rank + m + n + k)
                weight = (torch.randint(-2, 3, (n, k), device=dev) / 8).bfloat16()
                gemm = _gemm(name, weight, mailbox, m)
                x = (torch.randint(-2, 3, (m, k), device=dev) / 4).bfloat16()
                out = torch.empty(m, n, device=dev, dtype=torch.bfloat16)
                if m in (16, max(GEMM_ROWS)):
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        gemm.run(x, out)
                    graph.replay()
                else:
                    gemm.run(x, out)
                assert torch.equal(out, x @ weight.t())
                gathered = [torch.empty_like(out) for _ in range(2)]
                dist.all_gather(gathered, out)
                assert int(mailbox.stage_state[1].item()) == stage
                for source, expected in enumerate(gathered):
                    expected = torch.where(
                        expected == 0, torch.zeros_like(expected), expected
                    )
                    actual = mailbox.tensor[stage, source]
                    mismatch = actual[:m].view(torch.int16) != expected.view(
                        torch.int16
                    )
                    assert not mismatch.any(), (
                        f"{name=}, {m=}, {stage=}, {source=}, "
                        f"bad={mismatch.sum().item()}"
                    )
                    assert (actual[m:].view(torch.int16) == -32768).all()
                dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(torch.accelerator.device_count() < 2, reason="needs 2 GPUs")
def test_gemm_mailbox():
    """The GEMMs publish every rank's rows into the mailbox."""
    with tempfile.TemporaryDirectory() as tmp:
        torch.multiprocessing.spawn(
            _gemm_mailbox_rank, args=(f"{tmp}/store",), nprocs=2
        )


def _fp32_decode_attn_ref(q, k, v, seq_len, scale, window):
    """FP32 sliding-window verify-decode attention: m query tokens (the last m
    positions), 8 query heads over one KV head, head_dim 128."""
    m = q.shape[0]
    scores = torch.einsum("mhd,sd->mhs", q.view(m, 8, 128).float(), k[:seq_len].float())
    pos = torch.arange(seq_len, device=q.device)[None, :]
    lim = torch.arange(seq_len - m, seq_len, device=q.device)[:, None]
    mask = (pos <= lim) & (pos >= lim - window + 1)
    scores = (scores * scale).masked_fill(~mask[:, None, :], float("-inf"))
    out = torch.einsum("mhs,sd->mhd", scores.softmax(-1), v[:seq_len].float())
    return out.reshape(m, 1024)


@pytest.mark.parametrize("requests", [1, 2, 3, 4, 8, 16])
@pytest.mark.parametrize("m", [1, 9, 16])
@pytest.mark.parametrize("page", [16, 64])
def test_swa_attention(requests, m, page):
    """Packed requests vs FP32, including odd-row tails and an empty request.
    Cache slots past each seq_len hold NaN, which must not reach the output."""
    from vllm.models.ergo.nvidia.specialized_decode import swa_attention as swa

    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(requests * 10000 + m * 100 + page)
    window, scale = 512, 128.0**-0.5
    lengths = [16, 519, 520, 521, 1024, 10000]
    seq_lens = [
        lengths[r % len(lengths)] + (r // len(lengths)) * page for r in range(requests)
    ]
    if requests == 1:
        seq_lens[0] = 519
    else:
        seq_lens[-1] = 0
    max_len = max(seq_lens)
    pages = (max_len + page - 1) // page + 1
    kv_seq = torch.randn(requests, pages * page, 256, device=dev, generator=gen) * 0.25
    block_tables = []
    kv = torch.empty(requests * pages, 1, page, 256, dtype=torch.bfloat16, device=dev)
    for r, seq_len in enumerate(seq_lens):
        kv_seq[r, seq_len:] = float("nan")
        perm = torch.randperm(pages, dtype=torch.int32, device=dev, generator=gen)
        kv[perm + r * pages] = kv_seq[r].bfloat16().view(pages, 1, page, 256)
        block_tables.append(perm + r * pages)
    block_table = torch.stack(block_tables).contiguous()
    q = torch.randn(requests * m, 1024, device=dev, generator=gen).bfloat16() * 0.25
    out = swa.ergo_swa(
        q,
        kv,
        block_table,
        torch.tensor(seq_lens, dtype=torch.int32, device=dev),
        torch.full_like(q, float("nan")),
        scale,
        window,
        m,
    )
    assert out.shape == q.shape and out.isfinite().all()
    for r, seq_len in enumerate(seq_lens):
        rows = out[r * m : (r + 1) * m]
        if seq_len == 0:
            assert torch.equal(rows, torch.zeros_like(rows))
            continue
        k, v = kv_seq[r].bfloat16().split(128, dim=-1)
        ref = _fp32_decode_attn_ref(
            q[r * m : (r + 1) * m], k, v, seq_len, scale, window
        )
        rel = (rows.float() - ref).norm() / ref.norm()
        assert rel.item() < 5e-3, f"request={r} rel_err={rel.item():.5f}"


def _global_case(m, seq_len, seed):
    """q, a page-shuffled FP8 cache (128-slot pages) whose unwritten slots hold
    FP8 NaN (0x7F), its block table, and the cache's K|V rows in sequence order."""
    dev = torch.device("cuda")
    gen = torch.Generator(device=dev).manual_seed(seed)
    page, spare = 128, 3
    pages = (seq_len + page - 1) // page
    kv_seq = torch.randn(seq_len, 256, device=dev, generator=gen).to(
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
    kv[bt[0, pos // page].long(), 0, pos % page] = kv_seq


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
    k, v = kv_seq[:seq_len].float().split(128, dim=-1)
    out = _fp32_decode_attn_ref(q, k * k_scale, v * v_scale, seq_len, scale, seq_len)
    return out.nan_to_num()


def _check_global(out, ref, seq_len):
    assert not out.isnan().any()
    rel = (out.float() - ref).norm() / ref.norm()
    assert rel.item() < 4e-3, f"rel_err={rel.item():.5f}"
    assert not out[: max(0, out.shape[0] - seq_len)].any()


# 1, 2 and 3 softmax warps (10 = MAX_QT).
@pytest.mark.parametrize("m", [1, 5, 10])
def test_global_attention(m):
    """Global kernel vs FP32 at seq_len below M, two tiles (two CTAs), and
    every CTA with leftover tiles. Only the first seq_len rows are written each
    time, so the FP8 NaN past them must not reach the output."""
    q, kv, bt, kv_seq = _global_case(m, 32768, m)
    for seq_len in (1, 129, 32768):
        _write_kv(kv, bt, kv_seq[:seq_len])
        _run_global(q, kv, bt, kv_seq, seq_len)


# Uneven lengths, empty (padding) requests, the last lane's request, and fewer
# CTAs than tiles.
@pytest.mark.parametrize(
    ("seq_lens", "num_ctas"),
    [
        ((9, 0, 129, 2048), None),
        ((32768, 1, 4096, 300, 9, 0, 640), None),
        ((0,) * 31 + (300,), None),
        ((0, 0), None),
        ((1000, 0, 129, 2048), 5),
    ],
)
def test_global_attention_requests(seq_lens, num_ctas):
    """Several requests in one launch, each against its own FP32 reference;
    a second launch right after with the lengths reversed reuses the
    workspace."""
    from vllm.models.ergo.nvidia.specialized_decode import global_attention as ga

    dev, m, page = torch.device("cuda"), 9, 128
    gen = torch.Generator(device=dev).manual_seed(0)
    n = len(seq_lens)
    pages = max(1, (max(seq_lens) + page - 1) // page)
    kv = torch.full(
        (2 * n * pages + 3, 1, page, 256), 0x7F, dtype=torch.uint8, device=dev
    ).view(torch.float8_e4m3fn)
    perm = torch.randperm(kv.shape[0], dtype=torch.int32, device=dev, generator=gen)
    scale, k_scale, v_scale = 128.0**-0.5, 0.5, 0.25
    cases = []
    for i, lens in enumerate((seq_lens, seq_lens[::-1])):
        bt = perm[i * n * pages : (i + 1) * n * pages].view(n, pages)
        kv_seqs = [
            torch.randn(L, 256, device=dev, generator=gen).to(kv.dtype) for L in lens
        ]
        for r, kv_seq in enumerate(kv_seqs):
            _write_kv(kv, bt[r : r + 1], kv_seq)
        q = torch.randn(n * m, 1024, device=dev, generator=gen).bfloat16()
        cases.append((lens, kv_seqs, q, bt, torch.full_like(q, float("nan"))))
    for lens, _, q, bt, out in cases:  # back to back on one stream
        lens_t = torch.tensor(lens, dtype=torch.int32, device=dev)
        ga.ergo_global_attn(q, kv, bt, lens_t, out, scale, k_scale, v_scale, num_ctas)
    for lens, kv_seqs, q, _, out in cases:
        for r, L in enumerate(lens):
            rows, qr = out[r * m : (r + 1) * m], q[r * m : (r + 1) * m]
            if L == 0:
                assert not rows.any()
                continue
            ref = _global_ref(qr, kv_seqs[r], L, scale, k_scale, v_scale)
            _check_global(rows, ref, L)


def test_global_attention_edge_cases():
    from vllm.models.ergo.nvidia.specialized_decode import global_attention as ga

    # Online-softmax rescale after O has accumulated a tile: 16 tiles on 8
    # CTAs (2 per CTA) and a dominant key 200 in CTA 0's second tile. Its
    # score ~ 0.5 * 4 * sum|q| / sqrt(128) ~ 18, others ~ N(0, 0.7).
    q, kv, bt, kv_seq = _global_case(10, 2048, 1)
    kv_seq[200, :128] = 4.0
    _write_kv(kv, bt, kv_seq)
    _run_global(q.abs(), kv, bt, kv_seq, 2048, num_ctas=8)

    # V >= 2 everywhere, so every output is >= 2 * v_scale: past FP16. The FP16
    # partials hold values before v_scale, which the merge kernel applies.
    q, kv, bt, kv_seq = _global_case(10, 2048, 0)
    kv_seq[:, 128:] = (kv_seq[:, 128:].float().abs() + 2).to(kv_seq.dtype)
    _write_kv(kv, bt, kv_seq)
    ref = _run_global(q, kv, bt, kv_seq, 2048, v_scale=5e4)
    assert ref.abs().amin() > torch.finfo(torch.float16).max

    # 1025 tiles on 8 CTAs (128 or 129 each): many wraps of the ring and its phases.
    q, kv, bt, kv_seq = _global_case(10, 131073, 0)
    _write_kv(kv, bt, kv_seq)
    _run_global(q, kv, bt, kv_seq, 131073, num_ctas=8)

    backing = torch.empty(
        8, 1, 128, 256, dtype=torch.float8_e4m3fn, device=torch.device("cuda")
    )
    assert ga.unsupported(backing, 9, 8) is None
    assert ga.unsupported(backing[::2], 9, 8) is not None  # pages not packed
    assert ga.unsupported(backing.view(16, 1, 64, 256), 9, 8) is not None
    assert ga.unsupported(backing, 11, 8) is not None
    assert ga.unsupported(backing, 9, 4) is not None
    assert ga.unsupported(backing.view(torch.bfloat16)[..., :128], 9, 8) is not None
