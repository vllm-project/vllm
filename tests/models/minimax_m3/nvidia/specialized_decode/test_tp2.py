# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP2 tests of the MiniMax-M3.1 specialized decode (NVIDIA SM100 family).

At TP2 a rank holds two KV heads and two index heads of 16 query heads each, an
o_proj input of 4096 columns and a MoE intermediate of 1536
(`kernels.geometry.RankGeometry`). These tests check the host plumbing at
TP2, each kernel at its TP2 shapes on one GPU against the stock op (bit for
bit where the same instructions run, else within a stated tolerance), and
the cross-rank pieces on two GPUs of one node (two processes, CUDA IPC
peers).

Needs an SM100-family GPU (sm_100a / sm_103a / sm_107a); the two-rank tests
need two.
Run: pytest -v tests/models/minimax_m3/nvidia/specialized_decode/test_tp2.py
"""

import socket
import time
from types import SimpleNamespace

import pytest
import torch

from vllm.models.minimax_m3.nvidia.specialized_decode import (
    SUPPORTED_TP_SIZES,
)
from vllm.models.minimax_m3.nvidia.specialized_decode import kernels as K
from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.geometry import (
    RankGeometry,
)
from vllm.platforms import current_platform

WORLD = 2


def _arch() -> str | None:
    if not current_platform.is_cuda():
        return None
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels import _arch as a

    return a.ARCHS.get(tuple(torch.cuda.get_device_capability()))


ARCH = _arch()
pytestmark = pytest.mark.skipif(
    ARCH is None, reason="needs an SM100, SM103 or SM107 GPU"
)

# The kernel stages that run at TP2 (registry `tps`), with their largest rows.
TP2_KERNELS: dict[tuple[str, str], int] = {
    ("front", ""): 16,
    ("index_score", ""): 64,
    ("page_topk", ""): 64,
    ("sparse_decode", ""): 64,
    ("o_proj", ""): 8,
    ("allreduce_norm", ""): 8,
    ("moe", ""): 8,
}


# ======================================================================================
# host plumbing (no kernels)
# ======================================================================================


def test_supported_tp_sizes():
    assert SUPPORTED_TP_SIZES == (2, 4, 8)


def test_rank_geometry_tp2():
    g = RankGeometry.for_tp(2)
    assert g.covered()
    assert (g.num_heads, g.num_kv_heads, g.num_idx_heads) == (32, 2, 2)
    assert (g.heads_per_kv, g.qkv_heads, g.ko, g.hk) == (16, 39, 4096, 3072)
    assert g.moe_inter == 1536
    # 39 head clusters hold both front buckets.
    assert g.front_max_rows == 16


def test_rank_geometry_from_modules_tp2():
    attn = SimpleNamespace(
        num_heads=32,
        num_kv_heads=2,
        num_idx_heads=2,
        head_dim=128,
        idx_head_dim=128,
        hidden_size=6144,
    )
    moe = SimpleNamespace(
        shared_experts=SimpleNamespace(
            down_proj=SimpleNamespace(input_size_per_partition=1536)
        )
    )
    assert RankGeometry.from_modules(attn, moe, 2) == RankGeometry.for_tp(2)
    # Index heads that do not follow the KV heads are not covered.
    assert not RankGeometry(2, 32, 2, 1, 1536).covered()


def test_registry_tp2():
    """Every stage serves TP2 exactly where its TP2 port is validated; the
    wide variants stay TP4-only."""
    for stage in K.STAGES:
        for impl in K.REGISTRY.get(stage, ()):
            assert 4 in impl.tps, impl.name
            want = TP2_KERNELS.get((stage, impl.variant))
            assert (2 in impl.tps) == (want is not None), impl.name
            if impl.variant == "wide":
                assert impl.tps == (4,), impl.name
    for (stage, variant), rows in TP2_KERNELS.items():
        assert K.select(stage, ARCH or "sm_103a", 2, rows, variant) is not None


def _context(tp: int, sm_count: int, step_rows=(1, 2, 4, 7, 8, 16, 24, 32, 64)):
    """A `KernelContext` with only the host state the envelope reads."""
    from vllm.models.minimax_m3.nvidia.specialized_decode import kernel_stages as ks

    ctx = object.__new__(ks.KernelContext)
    ctx.arch, ctx.tp, ctx.built = ARCH or "sm_103a", tp, False
    ctx.sm_count = sm_count
    ctx.layers = {3: None}
    ctx.geom = RankGeometry.for_tp(tp)
    ctx.enabled = frozenset(ks.KERNEL_STAGES)
    ctx.config = SimpleNamespace(step_rows=step_rows)
    ctx.ok, ctx.rows_ok = set(), {}
    return ctx


@pytest.mark.parametrize("sm_count", [152, 212])
def test_envelope_tp2(sm_count):
    """At TP2 every stage outside `TP2_KERNELS` is out of its envelope
    (stock), the pair's stages only at powers of two, and the wide variants
    never. The kernel front's 156 CTAs (39 head clusters of 4, one CTA per
    SM) need 156 SMs: on fewer (GB300's 152) the front runs stock at every
    row count."""
    ctx = _context(2, sm_count)
    front_rows = 16 if sm_count >= 156 else 0
    assert RankGeometry.for_tp(2).front_ctas == 156
    assert ctx.front_max_rows == front_rows
    for stage in (
        "front",
        "index_score",
        "page_topk",
        "sparse_decode",
        "o_proj",
        "allreduce_norm",
        "moe",
    ):
        want = TP2_KERNELS.get((stage, ""), 0)
        if stage == "front":
            want = min(want, front_rows)
        for rows in (1, 7, 8, 9, 16, 64):
            pair_ok = stage not in ("o_proj", "allreduce_norm", "moe") or rows in (
                1,
                2,
                4,
                8,
            )
            assert ctx._envelope(stage, rows) == (rows <= want and pair_ok), (
                stage,
                rows,
            )
    for stage in ("front_wide", "o_proj_wide"):
        assert not any(ctx._envelope(stage, r) for r in (9, 16, 17, 64))
    fallbacks = ctx.row_fallbacks()
    assert ("front" in fallbacks.get(8, ())) == (front_rows == 0)
    assert "front" in fallbacks[24]


# ======================================================================================
# attention at TP2 shapes (one GPU): per rank two KV heads and two index heads, 16
# query heads per KV head
# ======================================================================================

HKV = 2  # KV heads (= index query heads) per rank at TP2
HQ_PER_KV = 16


def _e4m3(*shape, scale=1.0, gen=None):
    x = torch.randn(*shape, generator=gen, device="cuda") * scale
    return x.clamp(-448, 448).to(torch.float8_e4m3fn)


@pytest.mark.parametrize("rows", [8, 64])
def test_index_score_tp2_matches_stock_op(rows):
    """The kernel stage's scorer is the stock op (upstream CuTe DSL decode
    score) at two index heads x query length 8 (a 16-row tile): bit for bit,
    including the multi-request split it uses above 8 rows."""
    from vllm.models.minimax_m3.nvidia.ops import (
        minimax_m3_index_decode_score_cutedsl,
    )
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.index_score import (
        StockIndexScoreStage,
    )

    gen = torch.Generator(device="cuda").manual_seed(rows)
    qlen, pages, cols = 8, 400, 64
    reqs = rows // qlen
    q = _e4m3(rows, HKV, 128, gen=gen)
    cache = _e4m3(pages, 128, 128, gen=gen)
    bt = torch.stack(
        [torch.randperm(pages, device="cuda")[:cols] for _ in range(reqs)]
    ).to(torch.int32)
    seq = torch.randint(qlen, cols * 128, (reqs,), device="cuda", dtype=torch.int32)
    seq[0] = cols * 128 - 5  # one request that spans every column
    nan = torch.full((rows, HKV, cols), float("nan"), device="cuda")
    want, got = nan.clone(), nan.clone()
    minimax_m3_index_decode_score_cutedsl(
        q, cache, bt, seq, int(seq.max()), 0, 0, 1, qlen, qlen,
        score_out=want.transpose(0, 1),
    )  # fmt: skip
    stage = StockIndexScoreStage(
        num_index_heads=HKV, max_decode_query_len=qlen, max_rows=64
    ).build()
    stage(q, cache, bt, seq, got.transpose(0, 1), decode_query_len=qlen)
    torch.accelerator.synchronize()
    assert torch.equal(got.view(torch.int32), want.view(torch.int32))
    assert torch.isfinite(want[0, :, : cols - 1]).all()
    # The two heads score differently (each reads its own query).
    assert not torch.equal(want[0, 0, : cols - 1], want[0, 1, : cols - 1])


@pytest.mark.parametrize("init_local", [(0, 1), (1, 2), (4, 4)])
@pytest.mark.parametrize("rows,cols", [(8, 1600), (8, 8192), (64, 300), (64, 6000)])
def test_page_topk_tp2_matches_stock_op(rows, cols, init_local):
    """The kernel page top-k selects the stock `sparse_topk_select` pages
    (forced first / last pages, then the 16 best) for each of two index
    heads; it writes them in ascending page order."""
    from vllm.third_party.fmha_sm100.api import sparse_topk_select

    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.page_topk import (
        PageTopkStage,
    )

    init, local = init_local
    gen = torch.Generator(device="cuda").manual_seed(rows * 7 + cols)
    scores = torch.randn(rows, HKV, cols, generator=gen, device="cuda")
    n_valid = torch.randint(1, cols + 1, (rows,), generator=gen, device="cuda")
    n_valid[0] = cols
    n_valid = n_valid.to(torch.int32)
    want = torch.full((rows, HKV, 16), -7, dtype=torch.int32, device="cuda")
    sparse_topk_select(
        scores,
        16,
        num_valid_pages=n_valid,
        force_begin_blocks=init,
        force_end_blocks=local,
        output=want,
        max_score_layout="THK",
    )
    stage = PageTopkStage(init_blocks=init, local_blocks=local, max_rows=64).build()
    ident = torch.arange(cols, dtype=torch.int32, device="cuda").repeat(rows, 1)
    table = torch.full((HKV, rows, 16), -7, dtype=torch.int32, device="cuda")
    stage(scores, n_valid, ident, table)
    torch.accelerator.synchronize()
    for h in range(HKV):
        for t in range(rows):
            w = sorted(int(x) for x in want[t, h] if x >= 0)
            g = [int(x) for x in table[h, t]]
            n = min(16, int(n_valid[t]))
            assert len(w) == n, (h, t, w)
            assert g[:n] == w and all(x == -1 for x in g[n:]), (h, t, g, w)


def _sparse_inputs(rows: int, gen):
    """Two KV heads: q [rows, 32, 128], k / v [pages, 2, 128, 128], each
    (head, row) its own 16 pages; every head of a row attends to the same
    length (the executor's `begin_step`)."""
    pages = 64
    k = _e4m3(pages, HKV, 128, 128, gen=gen)
    v = _e4m3(pages, HKV, 128, 128, gen=gen)
    q = _e4m3(rows, HKV * HQ_PER_KV, 128, gen=gen)
    tables = torch.stack(
        [
            torch.stack(
                [
                    torch.randperm(pages, generator=gen, device="cuda")[:16]
                    .sort()
                    .values
                    for _ in range(rows)
                ]
            )
            for _ in range(HKV)
        ]
    ).to(torch.int32)
    lens = torch.randint(1, 16 * 128 + 1, (1, rows), generator=gen, device="cuda")
    lens[0, 0] = 16 * 128
    lens = lens.to(torch.int32).expand(HKV, rows).contiguous()
    return q, k, v, tables, lens


def _sparse_run(q, k, v, tables, lens, cl, scale):
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels import (
        sparse_decode as SD,
    )

    rows, hq = q.shape[0], q.shape[1]
    out = torch.empty(rows, hq * 128, dtype=torch.bfloat16, device="cuda")
    q8 = torch.empty(rows, hq * 128, dtype=torch.uint8, device="cuda")
    sf = torch.zeros(128 * hq * 4, dtype=torch.uint8, device="cuda")
    sfp = torch.empty(rows, hq * 4, dtype=torch.uint8, device="cuda")
    SD.launch(
        q, k, v, tables, lens, out, q8, sf, sfp,
        qk_scale_log2=scale * 1.4426950408889634, v_scale=1.0, cl=cl,
        min_blocks=1, prewait=0, heads_per_kv=HQ_PER_KV,
    )  # fmt: skip
    torch.accelerator.synchronize()
    return out, q8, sf, sfp


def _sparse_ref(q, k, v, tables, lens, scale):
    """fp32 attention of each (row, query head) over its `lens` tokens of its
    KV head's pages (the reference only; the kernel rounds P to fp16)."""
    rows, hq = q.shape[0], q.shape[1]
    out = torch.zeros(rows, hq, 128, device="cuda")
    for h in range(hq // HQ_PER_KV):
        heads = slice(h * HQ_PER_KV, (h + 1) * HQ_PER_KV)
        for t in range(rows):
            n = int(lens[h, t])
            pg = tables[h, t, : (n + 127) // 128].long()
            kk = k[pg, h].float().reshape(-1, 128)[:n]
            vv = v[pg, h].float().reshape(-1, 128)[:n]
            p = torch.softmax(q[t, heads].float() @ kk.t() * scale, dim=-1)
            out[t, heads] = p @ vv
    return out.reshape(rows, hq * 128)


@pytest.mark.parametrize("cl", [16, 8])
@pytest.mark.parametrize("rows", [1, 8, 16, 64])
def test_sparse_decode_two_kv_heads_bitwise(rows, cl):
    """TP2's two KV heads in one launch are the TP4 (one KV head) launch on
    each head alone, bit for bit: the BF16 output, the MXFP8 values and both
    scale copies of that head's 16 query heads (the same clusters, merge CTAs
    and quantizer, twice the grid)."""
    gen = torch.Generator(device="cuda").manual_seed(100 * rows + cl)
    q, k, v, tables, lens = _sparse_inputs(rows, gen)
    scale = 128**-0.5
    o2, x2, sf2, sp2 = _sparse_run(q, k, v, tables, lens, cl, scale)
    w = HQ_PER_KV * 128  # output columns of one KV head's query heads
    for h in range(HKV):
        heads = slice(h * HQ_PER_KV, (h + 1) * HQ_PER_KV)
        o1, x1, sf1, sp1 = _sparse_run(
            q[:, heads].contiguous(),
            k[:, h : h + 1].contiguous(),
            v[:, h : h + 1].contiguous(),
            tables[h : h + 1].contiguous(),
            lens[h : h + 1].contiguous(),
            cl,
            scale,
        )
        cols = slice(h * w, (h + 1) * w)
        assert torch.equal(o2[:, cols].view(torch.int16), o1.view(torch.int16)), h
        assert torch.equal(x2[:, cols], x1), h
        assert torch.equal(sp2[:, h * w // 32 : (h + 1) * w // 32], sp1), h
        # 128x4 swizzle: below 128 rows a scale's index does not depend on K, and
        # head h's 64 K blocks start at block 64 h (atom 16 h).
        atoms = w // 32 // 4 * 512
        assert torch.equal(sf2[h * atoms : (h + 1) * atoms], sf1[:atoms]), h
    ref = _sparse_ref(q, k, v, tables, lens, scale)
    err = (o2.float() - ref).abs().amax() / ref.abs().amax()
    assert err < 1e-2, float(err)


def test_sparse_decode_tp2_stage_one_wave():
    """The TP2 stage builds (two KV heads, 16 query heads each) and runs the
    8-row step (16 clusters) in one wave of clusters on this device."""
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.sparse_decode import (  # noqa: E501
        ClusterSparseDecodeStage,
    )

    stage = ClusterSparseDecodeStage(
        num_kv_heads=HKV,
        heads_per_kv=HQ_PER_KV,
        sm_scale=128**-0.5,
        kv_cache_dtype="fp8",
        max_rows=64,
    ).build()
    assert 8 not in stage.multi_wave_rows
    print(f"tp2 sparse decode: multi-wave rows from {stage.multi_wave_rows[:1]}")


# ======================================================================================
# front at TP2 (32 / 2 / 2 heads: 39 head clusters, 156 CTAs at one per SM)
# ======================================================================================
# The TP8 module's comparator with TP2's two KV and two index heads: the boundary (the
# ranks' BF16 partials summed in rank order, as FlashInfer's one-shot all-reduce)
# bit for bit; q, index q, both KV heads' K / V and the index K against the stock
# epilogue op (`fused_minimax_m3_qknorm_rope_kv_insert`) on a float64 projection of
# the kernel's own boundary output, at most one E4M3 step apart on a small share of
# the values. The grid must be resident: GPUs with fewer than 156 SMs (GB300) run the
# stock front at TP2 and skip these tests.


def _front_resident() -> bool:
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels import _arch

    return RankGeometry.for_tp(2).front_ctas <= _arch.device_spec().sm_count


def _front_buffers(c: dict) -> dict:
    T8, geom, rows = _t8(), c["geom"], c["rows"]
    return dict(
        out_residual=torch.empty(rows, 6144, dtype=torch.bfloat16, device="cuda"),
        kv=torch.zeros(
            T8.FRONT_BLOCKS,
            geom.num_kv_heads,
            T8.FRONT_PAGE,
            256,
            dtype=torch.float8_e4m3fn,
            device="cuda",
        ),
        index_cache=torch.zeros(
            T8.FRONT_BLOCKS,
            T8.FRONT_PAGE,
            128,
            dtype=torch.float8_e4m3fn,
            device="cuda",
        ),
        q=torch.zeros(
            rows, geom.num_heads * 128, dtype=torch.float8_e4m3fn, device="cuda"
        ),
        index_q=torch.zeros(
            rows, geom.num_idx_heads * 128, dtype=torch.float8_e4m3fn, device="cuda"
        ),
    )


def _front_ref(c: dict, residual_mid: torch.Tensor) -> dict:
    """The stock epilogue op (two KV and two index heads) on a float64
    projection of `residual_mid`."""
    from vllm import _custom_ops as ops
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.o_proj import (
        weights as hw,
    )

    T8, geom = _t8(), c["geom"]
    x = residual_mid.float()
    normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + T8.FRONT_EPS)
    normed = (normed * (1.0 + c["norm_w"].float())).to(torch.bfloat16).float()
    xq, code = hw.mxfp8_quant_rows(normed)
    xd = hw.mxfp8_dequant(xq, code)
    qkv = (xd @ hw.mxfp8_dequant(c["w"], c["sf"]).t()).to(torch.bfloat16)
    ref = _front_buffers(c)
    ops.fused_minimax_m3_qknorm_rope_kv_insert(
        qkv, c["hw"][0], c["hw"][1], c["cos_sin"], c["positions"], geom.num_heads,
        geom.num_kv_heads, T8.FRONT_ROT, T8.FRONT_EPS, c["hw"][2], c["hw"][3],
        geom.num_idx_heads, c["slots"], c["islots"], ref["kv"].view(torch.uint8),
        ref["index_cache"], T8.FRONT_PAGE, None, ref["index_q"], "fp8",
        q_fp8_out=ref["q"], q_fp8_scale=T8.FRONT_Q_SCALE, write_qkv=False,
    )  # fmt: skip
    return ref


def _front_check(c: dict, out: dict) -> dict:
    T8 = _t8()
    torch.accelerator.synchronize()
    want_mid = T8._boundary_ref(c)
    assert torch.equal(
        out["out_residual"].view(torch.int16), want_mid.view(torch.int16)
    ), "boundary (rank-order all-reduce + residual) differs"
    ref = _front_ref(c, out["out_residual"])
    blk, off = c["slots"] // T8.FRONT_PAGE, c["slots"] % T8.FRONT_PAGE
    iblk, ioff = c["islots"] // T8.FRONT_PAGE, c["islots"] % T8.FRONT_PAGE
    shares = {
        "q": T8._e4m3_close(out["q"], ref["q"], "q"),
        "index_q": T8._e4m3_close(out["index_q"], ref["index_q"], "index_q"),
        "index_k": T8._e4m3_close(
            out["index_cache"][iblk, ioff], ref["index_cache"][iblk, ioff], "index_k"
        ),
    }
    for h in range(c["geom"].num_kv_heads):
        for name, cols in (("k", slice(0, 128)), ("v", slice(128, 256))):
            shares[f"{name}{h}"] = T8._e4m3_close(
                out["kv"][blk, h, off, cols], ref["kv"][blk, h, off, cols], name
            )
    return shares


def _front_stage(geom: RankGeometry, workspace, prepushed: bool, max_rows: int, **kw):
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.front import (
        QkvFrontStage,
    )

    T8 = _t8()
    kw.setdefault("q_scale", T8.FRONT_Q_SCALE)
    return QkvFrontStage(
        nq=geom.num_heads,
        nkv=geom.num_kv_heads,
        niq=geom.num_idx_heads,
        rot=T8.FRONT_ROT,
        block_size=T8.FRONT_PAGE,
        prepushed=prepushed,
        max_rows=max_rows,
        eps=T8.FRONT_EPS,
        head_eps=T8.FRONT_EPS,
        with_step_meta=False,
        workspace=workspace,
        **kw,
    )


def test_front_tp2_residency():
    """The TP2 front's grid is 156 CTAs; a device with fewer SMs refuses it
    at construction (the executor's envelope keeps it stock there)."""
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels import _arch

    T8 = _t8()
    geom = RankGeometry.for_tp(2)
    ex = T8._LocalExchange(world=WORLD)
    if _front_resident():
        stage = _front_stage(geom, ex.ws, False, 8, transport=None, ndst=1)
        assert stage.grid == geom.front_ctas == 156
    else:
        with pytest.raises(_arch.ResidencyError):
            _front_stage(geom, ex.ws, False, 8, transport=None, ndst=1)


@pytest.mark.parametrize("late", [False, True], ids=["landed", "late"])
@pytest.mark.parametrize(
    "bucket,prepushed", [(8, False), (8, True), (16, False)], ids=["8", "8p", "16"]
)
def test_front_fake_world2(bucket, prepushed, late):
    """The kernel front at TP2's geometry and world on one GPU, three calls
    (both exchange parities) per build (bucket 8, A in shared memory; bucket
    16, A in TMEM; the prepushed bucket-8 build the MoE pushes into): the
    boundary bit for bit, the heads against the stock epilogue op. `late`:
    the other rank's partial lands while the front polls."""
    if not _front_resident():
        pytest.skip("the TP2 front's 156 CTAs exceed this device's SMs")
    T8 = _t8()
    geom = RankGeometry.for_tp(2)
    ex = T8._LocalExchange(world=WORLD, maxt=bucket)
    stage = _front_stage(geom, ex.ws, prepushed, bucket, transport=None, ndst=1)
    stage.precompile()
    for step, rows in enumerate((8, 1, 5) if bucket == 8 else (16, 9, 12)):
        c = T8._front_case(geom, rows, WORLD, seed=3000 + 10 * step + rows)
        out = _front_buffers(c)
        parity = ex.parities()
        peers = range(0 if prepushed else 1, WORLD)

        def land(c=c, parity=parity, peers=peers):
            for r in peers:
                ex.write(c["partials"][r], r, parity)

        if late:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                torch.cuda._sleep(20_000_000)
                land()
        else:
            land()
        T8._front_call(stage, c, out, None if prepushed else c["partials"][0])
        shares = _front_check(c, out)
        now = ex.parities()
        assert all(now[t] != parity[t] for t in range(rows))
        assert now[rows:] == parity[rows:]
        print(f"tp2 bucket {bucket} rows {rows}: differing E4M3 shares {shares}")


# ======================================================================================
# MoE engine at I = 1536 per rank (one GPU)
# ======================================================================================
# The engine's I = 1536 build (FC1 96 units per slot, FC2 K six full 256-K tiles; 24
# shared CTAs of 64 positions in one K slice, or 48 of 32 in two) is checked, with a
# static route table (ext_route=2), against its TP4 (I = 768) build on the same experts
# zero-padded to 1536: the padded FC1 rows give h = 0 and the padded FC2 columns add
# exact zeros, so the routed partial must be the same bit for bit. The shared expert's
# GEMVs split K differently at the two widths (another fp32 order): within
# `T8.MOE_SHARED_TOL`. Then the engine on vLLM's own TP2-sized MoE layer against the
# stock router + TRT-LLM-gen experts + shared expert (`TK.MOE_ROW_RTOL`).

MOE_INTER = 1536


def _t8():
    from tests.models.minimax_m3.nvidia.specialized_decode import test_tp8

    return test_tp8


def _moe_run(weights, rows: int, inputs, n_shared: int):
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels import moe as M

    x4, x4sf, rt, hidden = inputs
    st = M.FusedMoeStage(
        M.FusedMoeConfig(rows=rows, ext_route=2, push=False, n_shared=n_shared),
        weights,
        rt_tab=rt,
        x4=x4,
        x4sf=x4sf,
    )
    st.warmup()
    outs = []
    for _ in range(2):
        out = torch.empty(rows, 6144, dtype=torch.bfloat16, device="cuda")
        st(hidden=hidden, out=out, rt_tab=rt)
        torch.accelerator.synchronize()
        outs.append(out)
    assert torch.equal(outs[0].view(torch.int16), outs[1].view(torch.int16))
    return st, outs[0]


@pytest.mark.parametrize("rows", [1, 2, 4, 8])
def test_moe_engine_configs_tp2(rows):
    """Every TP2 engine configuration (I = 1536, 24 or 48 shared CTAs, push to
    2 ranks) passes the kernel's trace-time asserts and leaves room for a
    co-resident post CTA; the model picks one of the two shared counts."""
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels import _arch
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels import moe as M
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.moe import (
        host as MH,
    )

    sms = _arch.device_spec().sm_count
    assert M.default_n_shared(rows, sms, MOE_INTER) in (24, 48)
    for nsh in (24, 48):
        cfg = MH.build_config(
            rows, sms - nsh, MH.nb2_cap(sms - nsh), True, nsh,
            M.engine_config(M.FusedMoeConfig(rows=rows, ext_route=1)),
            push_world=WORLD, inter=MOE_INTER,
        )  # fmt: skip
        mod = MH._kernel_module(
            {k: v for k, v in cfg.items() if k != "maxnreg"}, MH._ENGINE_PATH
        )
        assert mod.I_TP == MOE_INTER and mod.KT2 == 6 and mod.KB2_LAST == 4
        split = 1 if nsh == 24 else 2
        assert not mod.FC2_PARTIAL and split == mod.SH_SPLIT
        smem = mod.STAGES * mod._STAGE_SMEM + mod._FIXED_SMEM + 128
        assert smem + 2 * _arch.RESERVED_SMEM_PER_CTA + 4096 <= 228 * 1024, smem


@pytest.mark.parametrize("n_shared", [24, 48])
@pytest.mark.parametrize("rows", [1, 2, 4, 8])
def test_moe_engine_1536_routed_matches_768_padded(rows, n_shared):
    """The routed partial (shared expert zero) of the I = 1536 build equals
    the I = 768 build on the same experts zero-padded to 1536, bit for bit."""
    T8 = _t8()
    logical = T8._moe_logical(768, seed=41 + rows)
    inputs = T8._moe_inputs(rows, seed=600 + rows)
    st2, out2 = _moe_run(
        T8._moe_weights(
            T8._pad_moe(*logical, 768, MOE_INTER),
            MOE_INTER,
            T8._moe_shared(MOE_INTER, None),
        ),
        rows,
        inputs,
        n_shared,
    )
    assert st2.inter == MOE_INTER and st2.n_shared == n_shared
    st4, out4 = _moe_run(
        T8._moe_weights(logical, 768, T8._moe_shared(768, None)),
        rows,
        inputs,
        n_shared,
    )
    assert st4.inter == 768
    assert torch.isfinite(out2.float()).all() and out2.float().abs().amax() > 0
    assert torch.equal(out2.view(torch.int16), out4.view(torch.int16))


@pytest.mark.parametrize("n_shared", [24, 48])
@pytest.mark.parametrize("rows", [1, 8])
def test_moe_engine_1536_shared_matches_768_padded(rows, n_shared):
    """The shared expert (routed experts zero) of the I = 1536 build against
    the I = 768 build on the zero-padded shared weights."""
    T8 = _t8()
    logical = T8._moe_logical(768, seed=9, routed=False)
    inputs = T8._moe_inputs(rows, seed=950 + rows)
    sh = T8._moe_shared(768, seed=13)
    _, out2 = _moe_run(
        T8._moe_weights(
            T8._pad_moe(*logical, 768, MOE_INTER),
            MOE_INTER,
            T8._pad_shared(sh, 768, MOE_INTER),
        ),
        rows,
        inputs,
        n_shared,
    )
    _, out4 = _moe_run(
        T8._moe_weights(logical, 768, T8._swizzled_shared(sh)), rows, inputs, 24
    )
    g, w = out2.float(), out4.float()
    assert torch.isfinite(g).all() and w.abs().amax() > 0
    rel = (g - w).norm(dim=-1) / w.norm(dim=-1)
    assert float(rel.max()) <= T8.MOE_SHARED_TOL, rel.tolist()
    print(f"moe shared rows {rows} n_shared {n_shared}: rel. L2 per row {rel.tolist()}")


@pytest.fixture(scope="module")
def moe_rank_tp2():
    """One TP2 rank's stock MoE (1536 intermediate columns) in a one-GPU vLLM
    world."""
    import os
    import tempfile
    from contextlib import suppress

    from tests.models.minimax_m3.nvidia.specialized_decode import test_kernels as TK
    from vllm.config import (
        KernelConfig,
        ParallelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.distributed import (
        cleanup_dist_env_and_memory,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from vllm.v1.worker.workspace import init_workspace_manager

    config = VllmConfig(parallel_config=ParallelConfig(), kernel_config=KernelConfig())
    fd, path = tempfile.mkstemp()
    os.close(fd)
    try:
        with set_current_vllm_config(config):
            init_distributed_environment(
                world_size=1,
                rank=0,
                distributed_init_method=f"file://{path}",
                local_rank=0,
                backend="nccl",
            )
            initialize_model_parallel(1, 1)
            init_workspace_manager(torch.device("cuda"))
            yield TK._build_moe(MOE_INTER, seed=5), config
    finally:
        cleanup_dist_env_and_memory()
        with suppress(FileNotFoundError):
            os.remove(path)


@pytest.mark.parametrize("rows", [1, 2, 4, 8])
def test_moe_engine_tp2_matches_stock(moe_rank_tp2, rows):
    """The fused MoE engine on one TP2 rank's experts (I = 1536), fed what the
    post hands it (the stock per-token NVFP4 quantize of the normed rows; the
    MiniMax2 top-4 of the stock router's logits as a static route table),
    against the stock router + TRT-LLM-gen experts + shared expert, per row
    within the TP4 test's tolerance."""
    from tests.models.minimax_m3.nvidia.specialized_decode import test_kernels as TK
    from vllm.config import set_current_vllm_config
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.quantization.utils.flashinfer_utils import (
        quantize_nvfp4_per_token_input,
    )
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.moe import (
        FusedMoeConfig,
        FusedMoeStage,
        from_vllm_moe,
    )
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.o_proj import (
        weights as hw,
    )

    moe, config = moe_rank_tp2
    h = 6144
    x = (torch.randn(rows, h, generator=TK._gen(rows + 50), device="cuda") * 2).to(
        torch.bfloat16
    )
    with (
        set_current_vllm_config(config),
        set_forward_context(None, config),
        torch.inference_mode(),
    ):
        want, want_w = TK._stock_moe(moe, x)
        logits, _ = moe.gate(x)
        ids, w, _ = hw.route_minimax2(logits, moe.e_score_correction_bias)
        torch.testing.assert_close(
            w.sort(-1).values, want_w.sort(-1).values, rtol=0, atol=2.0**-7
        )
        wbits = w.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
        rt_tab = ((ids.to(torch.int32) << 16) | wbits).contiguous()
        values, scales, per_token = quantize_nvfp4_per_token_input(x)
        x4 = torch.zeros(16, h // 2, dtype=torch.uint8, device="cuda")
        x4[:rows] = values.view(torch.uint8).reshape(rows, -1)
        x4sf = torch.zeros(17, h // 16, dtype=torch.uint8, device="cuda")
        x4sf[:rows] = scales.view(torch.uint8).reshape(rows, -1)
        x4sf[16].view(torch.float32)[:rows] = per_token.float()
        weights = from_vllm_moe(moe)
        assert weights.inter == MOE_INTER
        stage = FusedMoeStage(
            FusedMoeConfig(rows=rows, ext_route=2, push=False),
            weights,
            rt_tab=rt_tab,
            x4=x4,
            x4sf=x4sf,
        )
        stage.warmup()
        out = torch.empty(rows, h, dtype=torch.bfloat16, device="cuda")
        stage(hidden=x, out=out)
        torch.accelerator.synchronize()
    TK._assert_moe_close(out, want, "moe tp2")
    errs = [
        float((out[r].float() - want[r]).norm() / want[r].norm()) for r in range(rows)
    ]
    print(f"moe tp2 rows {rows} (n_shared {stage.n_shared}): rel. L2 per row {errs}")


# ======================================================================================
# o_proj (GEMV + router CTAs at K 4096) + post at world 2, on one GPU
# ======================================================================================
# One GPU stands in for both ranks (the TP8 module's `_FakeRank`: rank r's peer
# buffers are arenas on the device), with the TP8 module's comparator: each rank's GEMV
# partial against a float64 MXFP8 product, its router partials against the float64
# fold of the folded weights (`weights.emulate`), every post against the rank-order
# reference (residual bit for bit; normed within one BF16 step; the MiniMax2 top-4),
# both ranks' posts bit for bit equal. TP4 and TP8 run the same checks as controls (the
# router CTAs' shared-memory plan is now derived per geometry).


@pytest.mark.parametrize("rows", [1, 2, 4, 8])
def test_o_proj_post_fake_world2(rows):
    """TP2's o_proj (K 4096, 3072 residual columns, the router CTAs' W''
    split over the entry burst and the consumed W') and the world-2 post on
    one GPU, three calls (both exchange parities, rx tags 1..3), outputs the
    same on every call."""
    T8 = _t8()
    c = T8._pair_case(rows, seed=5000 + rows, world=WORLD)
    steps = T8._pair_fake_world(c, steps=3)
    for st in steps[1:]:
        for name, v in st.items():
            if name != "route":
                assert torch.equal(v, steps[0][name]), name


@pytest.mark.parametrize("world", [4, 8])
def test_o_proj_post_fake_world_controls(world):
    """The same checks at TP4 (K 2048) and TP8 (K 1024), one GPU."""
    T8 = _t8()
    T8._pair_fake_world(T8._pair_case(8, seed=5100 + world, world=world), steps=2)


def _pair_world2_worker(rank: int, port: int, rows_list: tuple[int, ...]) -> None:
    from vllm.distributed import get_tp_group
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels import _comm

    T8 = _t8()
    _tp2_env(rank, port)
    group = get_tp_group()
    for rows in rows_list:
        c = T8._pair_case(rows, seed=5200 + rows, world=WORLD)
        want = T8._pair_fake_world(c, steps=3)
        torch.accelerator.synchronize()
        t = _comm.make_transport(
            "auto",
            group=group.device_group,
            cpu_group=group.cpu_group,
            rank=rank,
            world=WORLD,
            capacity=16 << 20,
        )
        slot, post, o, residual = T8._pair_rank(c, t, rank, layer=rows)
        torch.accelerator.synchronize()
        t.barrier()
        for step in range(3):
            o()
            post(residual)
            torch.accelerator.synchronize()
            got = T8._post_snapshot(post.out, rows)
            for name, v in got.items():
                assert torch.equal(v, want[step][name]), (rows, step, name)
        t.barrier()
        t.close()


def test_o_proj_post_world2():
    """The o_proj + post pair on two GPUs (CUDA IPC, unicast pushes), three
    calls per row count: every rank's post output is the one-GPU emulation's,
    bit for bit."""
    _run_tp2(_pair_world2_worker, (1, 8))


# ======================================================================================
# the post-attention chain on two GPUs against the stock TP2 ops
# ======================================================================================


def _chain_worker(rank: int, port: int, rows_list: tuple[int, ...]) -> None:
    """test_kernels' TP4 chain at TP2: o_proj GEMV + router CTAs, the post and
    the fused MoE engine (I = 1536) against the stock o_proj linear,
    FlashInfer all-reduce + Gemma norm, FP32 router and TRT-LLM-gen + shared
    experts on vLLM's TP2 group."""
    from tests.models.minimax_m3.nvidia.specialized_decode import test_kernels as TK
    from vllm.config import set_current_vllm_config
    from vllm.distributed import get_tp_group
    from vllm.forward_context import set_forward_context
    from vllm.model_executor.layers.fused_allreduce_gemma_rms_norm import (
        fused_allreduce_gemma_rms_norm,
    )
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels._comm import (
        make_transport,
    )
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels._exchange import (
        exchange_words,
    )
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.allreduce_norm import (  # noqa: E501
        NPART,
        RX_PARITIES,
        PostRouteStage,
        RouterExchangeSlot,
        unpack_route,
    )
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.moe import (
        FusedMoeConfig,
        FusedMoeStage,
        from_vllm_moe,
    )
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.o_proj import (
        OProjRouterStage,
    )
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.o_proj import (
        weights as hw,
    )

    h, ko, top_k, eps = 6144, 4096, 4, 1e-6
    config = _tp2_env(rank, port)
    dev = torch.device("cuda", rank)
    rx_bytes = RX_PARITIES * 8 * WORLD * NPART * 128 * 8
    transport = make_transport(
        "cuda_ipc",
        cpu_group=get_tp_group().cpu_group,
        rank=rank,
        world=WORLD,
        capacity=4 * exchange_words(WORLD, 8) + len(rows_list) * rx_bytes + 4096,
    )
    with set_current_vllm_config(config):
        moe = TK._build_moe(MOE_INTER * WORLD, seed=0)  # vLLM shards it: 1536 per rank
    shared = TK._gen(2, dev)
    mine = TK._gen(20 + rank, dev)
    lin = TK._Mxfp8Linear(h, ko, mine)  # this rank's o_proj columns
    o_w, o_s = lin.nk()
    post_w = (torch.randn(h, generator=shared, device=dev) * 0.1).to(torch.bfloat16)
    norm = TK._gemma_norm_module(post_w, config)
    weights = from_vllm_moe(moe)
    assert weights.inter == MOE_INTER
    sf = hw.unswizzle_128x4(o_s, h, ko // 32)
    a, r, _, _ = hw.blobs(moe.gate.weight.detach(), post_w, o_w, sf, rank, WORLD)
    blobs = (a.to(dev), r.to(dev))
    # The next layer's front, polling the MoE's push (the "g3" bucket-8 exchange the
    # o_proj also pushes into), where its grid is resident.
    front = front_pushed = None
    if _front_resident():
        front = _front_case_tp2()(rank, config, seed=3)
        front_pushed = _front_stage(
            RankGeometry.for_tp(2),
            None,
            True,
            8,
            transport=transport,
            q_scale=TK.Q_SCALE,
        )
        front_pushed.precompile()
    for rows in rows_list:
        what = f"rank {rank} rows {rows}"
        rx = RouterExchangeSlot(transport, layer_idx=3 * 16 + rows, maxt=8)
        residual = (torch.randn(rows, h, generator=shared, device=dev)).to(
            torch.bfloat16
        )
        attn = (torch.randn(rows, ko, generator=mine, device=dev)).to(torch.bfloat16)
        qa = TK._quantized(attn)
        post = PostRouteStage(
            transport=transport, rx=rx, post_norm_weight=post_w,
            router_bias=moe.e_score_correction_bias.detach(), rows=rows, eps=eps,
        )  # fmt: skip
        post.build()
        o_proj = OProjRouterStage(
            transport=transport, rx=rx, o_weight=o_w, o_weight_scale=o_s,
            router_weight=moe.gate.weight.detach(), post_norm_weight=post_w,
            residual_mid=residual, xq=qa.data.contiguous(), xsf=qa.scale, rows=rows,
            blobs=blobs,
        )  # fmt: skip
        o_proj.build()
        engine = FusedMoeStage(
            FusedMoeConfig(rows=rows, push=True),
            weights,
            transport=transport,
            handoff=post.out,
            co_resident=(post.grid_use(),),
        )
        engine.warmup()
        for call in range(2):
            transport.barrier()
            o_proj()
            hand = post(residual)
            out = torch.empty(rows, h, dtype=torch.bfloat16, device=dev)
            engine(out=out)
            torch.accelerator.synchronize()
            if call == 0:
                first = out.clone()
            else:
                assert torch.equal(out, first), f"{what}: the second call differs"
        res_out, normed_out = hand.residual_out.clone(), hand.normed.clone()
        _, ids, w = unpack_route(hand.route[0, :rows, :top_k])
        with (
            set_current_vllm_config(config),
            set_forward_context(None, config),
            torch.inference_mode(),
        ):
            partial = lin(qa)
            normed, res_ref = fused_allreduce_gemma_rms_norm(
                partial.clone(), residual.clone(), norm
            )
            want, _ = TK._stock_moe(moe, normed)
            logits, _ = moe.gate(normed)
        torch.accelerator.synchronize()
        err = (res_out.double() - res_ref.double()).abs()
        assert bool((err <= TK._boundary_bound(_gather(partial), res_ref)).all()), (
            f"{what}: residual off by {err.max()}"
        )
        # At K 4096 the GEMV and the stock MXFP8 GEMM sum the same products in another
        # order, so a residual element may differ by an ulp of the partials (within
        # the bound above), and its normed value with it. The post's norm is checked
        # on its own residual (one BF16 step), and against stock where the residuals
        # agree bit for bit.
        same = res_out == res_ref
        uf = res_out.float()
        rstd = torch.rsqrt(uf.pow(2).mean(-1, keepdim=True) + eps)
        own = (uf * rstd * (1.0 + post_w.float())).to(torch.bfloat16).float()
        d = (normed_out.float() - own).abs()
        assert bool((d <= own.abs() * 2.0**-7 + 1e-6).all()), f"{what}: normed"
        torch.testing.assert_close(
            normed_out[same].float(), normed[same].float(), rtol=2.0**-6, atol=2.0**-10
        )
        print(
            f"{what}: {int((~same).sum())} of {same.numel()} residual values differ "
            f"from stock (max {float(err.max()):.3g}, within the bound)"
        )
        want_ids, want_wts, keys = hw.route_minimax2(
            logits, moe.e_score_correction_bias
        )
        top5 = keys.sort(-1, descending=True).values[:, top_k - 1 : top_k + 1]
        clear = (top5[:, 0] - top5[:, 1]) > 1e-3
        assert bool(clear.any()), f"{what}: every row has a near tie"
        for t in range(rows):
            if bool(clear[t]):
                assert sorted(ids[t].tolist()) == sorted(want_ids[t].tolist()), what
                torch.testing.assert_close(
                    w[t].sort().values, want_wts[t].sort().values, rtol=0, atol=2.0**-7
                )
        TK._assert_moe_close(out[clear], want[clear], f"{what} moe")

        if front is not None:
            # 2. The same step with the MoE pushing into the next layer's front, which
            # lands both ranks' pushes, adds the post's residual and runs the front.
            inp = front.call_inputs(rows)
            inp.residual = res_out
            transport.barrier()
            o_proj()
            post(residual)
            out2 = torch.empty(rows, h, dtype=torch.bfloat16, device=dev)
            engine(out=out2, push=True)
            got = front.kernel(front_pushed, rows, inp, None)
            torch.accelerator.synchronize()
            assert torch.equal(out2, out), f"{what}: the pushing MoE call differs"
            stock = front.stock(rows, inp, out)
            torch.accelerator.synchronize()
            front.check(got, stock, _gather(out), f"{what} pushed front")
        transport.barrier()
    transport.close()


def _front_case_tp2():
    """test_kernels' `_FrontCase` (one rank's QKV / index projection, norms,
    RoPE cache, the kernel launch and the stock chain) at TP2's heads."""
    from tests.models.minimax_m3.nvidia.specialized_decode import test_kernels as TK

    g = RankGeometry.for_tp(2)

    class FrontCaseTP2(TK._FrontCase):
        def __init__(self, rank: int, config, seed: int):
            self.config, self.dev = config, torch.device("cuda", rank)
            shared = TK._gen(seed, self.dev)
            self.lin = TK._Mxfp8Linear(
                g.qkv_heads * 128, 6144, TK._gen(seed + 1 + rank, self.dev)
            )
            self.w, self.wsf = self.lin.nk()
            self.norm_w, self.q_w, self.k_w, self.iq_w, self.ik_w = (
                self._small(shared, 6144),
                *(self._small(shared, 128) for _ in range(4)),
            )
            self.cos_sin = TK._cos_sin()
            self.norm = TK._gemma_norm_module(self.norm_w, config)
            self.g = TK._gen(seed + 100, self.dev)

        def outputs(self, rows: int) -> SimpleNamespace:
            dev = self.dev
            return SimpleNamespace(
                kv=torch.zeros(
                    self.BLOCKS, g.num_kv_heads, TK.PAGE, 256, dtype=torch.uint8,
                    device=dev,
                ),
                ix=torch.zeros(
                    self.BLOCKS, TK.PAGE, 128, dtype=torch.float8_e4m3fn, device=dev
                ),
                q=torch.zeros(
                    rows, g.num_heads * 128, dtype=torch.float8_e4m3fn, device=dev
                ),
                iq=torch.zeros(
                    rows, g.num_idx_heads * 128, dtype=torch.float8_e4m3fn, device=dev
                ),
                res=torch.zeros(rows, 6144, dtype=torch.bfloat16, device=dev),
            )  # fmt: skip

        def stock(self, rows: int, inp, partial: torch.Tensor):
            """The stock chain on this rank's FFN partial: FlashInfer all-reduce
            + residual + Gemma norm (vLLM's TP2 group), the MXFP8 QKV linear,
            the fused q/k norm + RoPE + FP8 KV / index-K cache insert."""
            from vllm import _custom_ops as ops
            from vllm.config import set_current_vllm_config
            from vllm.model_executor.layers.fused_allreduce_gemma_rms_norm import (
                fused_allreduce_gemma_rms_norm,
            )

            with set_current_vllm_config(self.config):
                normed, res = fused_allreduce_gemma_rms_norm(
                    partial.clone(), inp.residual.clone(), self.norm
                )
                qkv = self.lin(normed)
            out = self.outputs(rows)
            out.res.copy_(res)
            ops.fused_minimax_m3_qknorm_rope_kv_insert(
                qkv, self.q_w, self.k_w, self.cos_sin, inp.positions, g.num_heads,
                g.num_kv_heads, TK.ROT, TK.EPS, self.iq_w, self.ik_w,
                g.num_idx_heads, inp.slot, inp.islot, out.kv, out.ix, TK.PAGE, None,
                out.iq, "fp8", q_fp8_out=out.q, q_fp8_scale=TK.Q_SCALE,
                write_qkv=False,
            )  # fmt: skip
            return out

    return FrontCaseTP2


def test_post_attention_chain_tp2_matches_stock():
    """The post-attention chain on two GPUs at the pair's row counts (1, 2, 4,
    8): o_proj (K 4096) + router CTAs, the world-2 post and the fused MoE
    engine (I = 1536) on the post's hand-off, called twice (the same bytes),
    against the stock o_proj, FlashInfer all-reduce + Gemma norm, FP32 router
    and TRT-LLM-gen + shared experts on vLLM's TP2 group (test_kernels'
    tolerances). Where the TP2 front is resident, then the MoE pushing its
    partial into the next layer's front (prepushed build) against the stock
    all-reduce + norm + QKV + cache insert on those partials."""
    _run_tp2(_chain_worker, (1, 2, 4, 8))


def _front_world2_worker(rank: int, port: int) -> None:
    from vllm.distributed import get_tp_group
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels import (
        _comm,
        _exchange,
    )

    T8 = _t8()
    _tp2_env(rank, port)
    group = get_tp_group()
    t = _comm.make_transport(
        "auto",
        group=group.device_group,
        cpu_group=group.cpu_group,
        rank=rank,
        world=WORLD,
        capacity=sum(4 * _exchange.exchange_words(WORLD, b) for b in (8, 16)) + 8192,
    )
    geom = RankGeometry.for_tp(2)
    for bucket in (8, 16):
        ws = _exchange.push_workspace(t, bucket, "front")
        assert ws.ndst == WORLD  # unicast (CUDA IPC has no multicast address)
        stage = _front_stage(geom, ws, False, bucket, transport=t)
        stage.precompile()
        t.barrier()
        for step, rows in enumerate((8, 1, 5, 8) if bucket == 8 else (16, 9)):
            c = T8._front_case(geom, rows, WORLD, seed=7000 + 10 * step + rows)
            out = _front_buffers(c)
            T8._front_call(stage, c, out, c["partials"][rank])
            shares = _front_check(c, out)
            mids = _gather(out["out_residual"])
            assert all(torch.equal(m, mids[0]) for m in mids)
            if rank == 0:
                print(f"world2 bucket {bucket} rows {rows}: {shares}")
    torch.accelerator.synchronize()
    t.barrier()
    t.close()


def test_front_world2():
    """The kernel front on two GPUs, each pushing its own partial (unicast):
    both ranks' boundaries are the rank-order sum, bit for bit and the same
    on both; the heads match the stock epilogue op."""
    if not _front_resident():
        pytest.skip("the TP2 front's 156 CTAs exceed this device's SMs")
    _run_tp2(_front_world2_worker)


# ======================================================================================
# two ranks (two processes on one node, one GPU each)
# ======================================================================================


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _run_tp2(worker, *args, timeout: float = 1200.0) -> None:
    """`worker(rank, port, *args)` on two processes (one GPU each); a
    worker's exception fails the test with its traceback, a hang after
    `timeout` seconds too."""
    if torch.accelerator.device_count() < WORLD:
        pytest.skip(f"needs {WORLD} GPUs")
    import torch.multiprocessing as mp

    ctx = mp.start_processes(
        worker,
        args=(_free_port(), *args),
        nprocs=WORLD,
        join=False,
        start_method="spawn",
    )
    deadline = time.monotonic() + timeout
    while not ctx.join(timeout=5):
        if time.monotonic() > deadline:
            for p in ctx.processes:
                p.terminate()
            pytest.fail(f"TP2 worker did not finish in {timeout:.0f} s")


def _tp2_env(rank: int, port: int):
    """The vLLM TP2 group on GPU `rank` (NCCL device group, gloo CPU group)."""
    from vllm.config import (
        KernelConfig,
        ParallelConfig,
        VllmConfig,
        set_current_vllm_config,
    )
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.v1.worker.workspace import init_workspace_manager

    torch.accelerator.set_device_index(rank)
    config = VllmConfig(parallel_config=ParallelConfig(), kernel_config=KernelConfig())
    with set_current_vllm_config(config):
        init_distributed_environment(
            world_size=WORLD,
            rank=rank,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            local_rank=rank,
            backend="nccl",
        )
        initialize_model_parallel(WORLD, 1)
        init_workspace_manager(torch.device("cuda", rank))
    return config


def _gather(t: torch.Tensor) -> list[torch.Tensor]:
    import torch.distributed as dist

    from vllm.distributed import get_tp_group

    out = [torch.empty_like(t) for _ in range(WORLD)]
    dist.all_gather(out, t.contiguous(), group=get_tp_group().device_group)
    return out


def _transport_worker(rank: int, port: int) -> None:
    from vllm.distributed import get_tp_group
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels import _comm

    _tp2_env(rank, port)
    group = get_tp_group()
    t = _comm.make_transport(
        "auto",
        group=group.device_group,
        cpu_group=group.cpu_group,
        rank=rank,
        world=WORLD,
        capacity=1 << 20,
    )
    assert t.kind == "cuda_ipc", t.kind
    buf = t.alloc("tp2.probe", 4096)
    buf.local.view(torch.int32).fill_(rank + 1)
    torch.accelerator.synchronize()
    t.barrier()
    seen = [
        int(_comm._wrap_ptr(p, 4096, rank).view(torch.int32)[-1]) for p in buf.peer_ptrs
    ]
    assert seen == list(range(1, WORLD + 1)), seen
    t.barrier()
    t.close()


def test_peer_transport_world2():
    """Two ranks on one node take the CUDA IPC transport; each rank's buffer
    is readable through its peer address."""
    _run_tp2(_transport_worker)


def _fake_lm_head(vocab: int, hidden: int, rank: int):
    gen = torch.Generator(device="cuda").manual_seed(1234 + rank)
    w = torch.randn(vocab // WORLD, hidden, generator=gen, device="cuda")
    head = SimpleNamespace(
        weight=(w * 0.02).to(torch.bfloat16), tp_size=WORLD, num_embeddings_padded=vocab
    )
    proc = SimpleNamespace(
        org_vocab_size=vocab,
        head_dtype=None,
        logits_as_input=False,
        scale=1.0,
        soft_cap=None,
    )
    return head, proc


def _peer_logits_worker(rank: int, port: int) -> None:
    from vllm.distributed import get_tp_group
    from vllm.models.minimax_m3.nvidia.specialized_decode import peer_logits as PL

    _tp2_env(rank, port)
    vocab, hidden = WORLD * 3127, 1024
    head, proc = _fake_lm_head(vocab, hidden, rank)
    assert PL.peer_logits_unsupported(head, proc) == ""
    for rows in (8, 64):
        peer = PL.PeerPushedLogits(head, proc, max_rows=64, name=f"tp2_logits{rows}")
        assert peer.warm_up()
        gen = torch.Generator(device="cuda").manual_seed(99 + rows)
        h = torch.randn(rows, hidden, generator=gen, device="cuda").to(torch.bfloat16)
        got = peer(h).clone()
        shard = torch.mm(h, head.weight.t())
        assert torch.equal(got, torch.cat(_gather(shard), dim=1))
        torch.accelerator.synchronize()
        get_tp_group().barrier()


def test_peer_logits_world2():
    """The pushed logits are the all-gather of both ranks' shards, bit for
    bit (the same GEMM on each rank)."""
    _run_tp2(_peer_logits_worker)


def _peer_logits_fallback_worker(rank: int, port: int) -> None:
    from vllm.distributed import get_tp_group
    from vllm.models.minimax_m3.nvidia.specialized_decode import peer_logits as PL

    _tp2_env(rank, port)
    if rank == 1:

        def fail(self):
            raise RuntimeError("injected compile failure on rank 1")

        PL.PeerShards.compile_barrier = fail
    head, proc = _fake_lm_head(WORLD * 512, 256, rank)
    peer = PL.PeerPushedLogits(head, proc, max_rows=8, name="tp2_fallback")
    assert peer.warm_up() is False
    assert peer.disabled
    h = torch.zeros(8, 256, dtype=torch.bfloat16, device="cuda")
    assert peer(h) is None
    get_tp_group().barrier()


def test_peer_logits_fallback_world2():
    """A setup failure on one rank keeps the gather on both ranks."""
    _run_tp2(_peer_logits_fallback_worker)
