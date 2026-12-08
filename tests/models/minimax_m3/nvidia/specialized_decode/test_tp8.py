# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP8 tests of the MiniMax-M3.1 specialized decode (NVIDIA SM100 family).

At TP8 a rank holds 8 query heads per KV head (each KV and index head on two
ranks), an o_proj input of 1024 columns and a MoE intermediate of 384
(`kernels.geometry.RankGeometry`). These tests check the host plumbing at
TP8, each kernel at its TP8 shapes on one GPU against the stock op (bit for
bit where the same instructions run, else within a stated tolerance), and
the cross-rank pieces on 8 ranks.

The module needs 8 GPUs and an SM100-family GPU (sm_100a / sm_103a /
sm_107a). The 8-rank tests run under a torch.distributed launch of 8
processes, one per GPU (WORLD_SIZE=8, RANK, LOCAL_RANK, MASTER_ADDR,
MASTER_PORT), e.g. on two 4-GPU trays:

    srun -N2 --ntasks-per-node=4 ... python -m pytest -v test_tp8.py
    torchrun --nproc-per-node 8 -m pytest -v test_tp8.py   # one 8-GPU node

Every rank runs the whole module in the same order (the 8-rank tests are
collective); the single-GPU tests run on each rank's own GPU.
"""

import os
from types import SimpleNamespace

import pytest
import torch

from vllm.models.minimax_m3.nvidia.specialized_decode import (
    SUPPORTED_TP_SIZES,
)
from vllm.models.minimax_m3.nvidia.specialized_decode import kernels as K
from vllm.models.minimax_m3.nvidia.specialized_decode.kernels import _comm
from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.geometry import (
    RankGeometry,
)
from vllm.platforms import current_platform

WORLD = 8


def _sm100_family() -> bool:
    return current_platform.is_cuda() and current_platform.is_device_capability_family(
        100
    )


def _eight_gpus() -> bool:
    if os.environ.get("WORLD_SIZE") == str(WORLD):
        return True
    return torch.cuda.is_available() and torch.accelerator.device_count() >= WORLD


pytestmark = [
    pytest.mark.skipif(
        not (_eight_gpus() and _sm100_family()),
        reason="needs 8 GPUs (or an 8-rank launch) of the SM100 family",
    ),
    # The 8-rank tests share one TP group (module fixture) across tests.
    pytest.mark.skip_global_cleanup,
]

# The kernel stages that run at TP8 (registry `tps`), with their largest rows.
TP8_KERNELS: dict[tuple[str, str], int] = {
    ("front", ""): 8,
    ("index_score", ""): 64,
    ("page_topk", ""): 64,
    ("sparse_decode", ""): 64,
    ("o_proj", ""): 8,
    ("allreduce_norm", ""): 8,
    ("moe", ""): 8,
}
ARCH = "sm_103a"


@pytest.fixture(scope="module", autouse=True)
def _device():
    """One GPU per rank under an 8-rank launch."""
    if "LOCAL_RANK" in os.environ:
        torch.accelerator.set_device_index(int(os.environ["LOCAL_RANK"]))
    return torch.device("cuda", torch.accelerator.current_device_index())


@pytest.fixture(scope="module")
def tp8():
    """VLLM's TP group of 8 ranks (from the torch.distributed environment)."""
    if os.environ.get("WORLD_SIZE") != str(WORLD):
        pytest.skip("needs an 8-rank launch (WORLD_SIZE=8)")
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import parallel_state as ps

    rank = int(os.environ["RANK"])
    local = int(os.environ.get("LOCAL_RANK", rank % torch.accelerator.device_count()))
    torch.accelerator.set_device_index(local)
    if not ps.model_parallel_is_initialized():
        method = f"tcp://{os.environ['MASTER_ADDR']}:{os.environ['MASTER_PORT']}"
        with set_current_vllm_config(VllmConfig()):
            ps.init_distributed_environment(
                world_size=WORLD,
                rank=rank,
                distributed_init_method=method,
                local_rank=local,
                backend="nccl",
            )
            ps.ensure_model_parallel_initialized(WORLD, 1)
    return ps.get_tp_group()


# ======================================================================================
# host plumbing (no kernels)
# ======================================================================================


def test_supported_tp_sizes():
    assert SUPPORTED_TP_SIZES == (2, 4, 8)


@pytest.mark.parametrize(
    "tp,want",
    [
        (4, dict(num_heads=16, heads_per_kv=16, qkv_heads=20, ko=2048, hk=1536)),
        (8, dict(num_heads=8, heads_per_kv=8, qkv_heads=12, ko=1024, hk=768)),
    ],
)
def test_rank_geometry(tp, want):
    g = RankGeometry.for_tp(tp)
    assert g.covered()
    assert g.num_kv_heads == g.num_idx_heads == 1
    assert g.moe_inter == 3072 // tp
    for name, value in want.items():
        assert getattr(g, name) == value, name
    # One boundary row per head cluster: TP8's 12 clusters hold bucket 8 only.
    assert g.front_max_rows == (16 if tp == 4 else 8)


def test_rank_geometry_from_modules():
    attn = SimpleNamespace(
        num_heads=8,
        num_kv_heads=1,
        num_idx_heads=1,
        head_dim=128,
        idx_head_dim=128,
        hidden_size=6144,
    )
    moe = SimpleNamespace(
        shared_experts=SimpleNamespace(
            down_proj=SimpleNamespace(input_size_per_partition=384)
        )
    )
    assert RankGeometry.from_modules(attn, moe, 8) == RankGeometry.for_tp(8)
    # TP16 (4 query heads per KV head) and odd shapes are not covered.
    assert not RankGeometry.for_tp(16).covered()
    assert not RankGeometry(8, 8, 1, 2, 384).covered()
    assert RankGeometry.from_modules(attn, SimpleNamespace(), 8) is None


def test_registry_tp8():
    """Every stage serves TP8 exactly where its TP8 port is validated; the
    wide variants stay TP4-only."""
    for stage in K.STAGES:
        for impl in K.REGISTRY.get(stage, ()):
            assert 4 in impl.tps, impl.name
            want = TP8_KERNELS.get((stage, impl.variant))
            assert (8 in impl.tps) == (want is not None), impl.name
            if impl.variant == "wide":
                assert impl.tps == (4,), impl.name
    for (stage, variant), rows in TP8_KERNELS.items():
        assert K.select(stage, ARCH, 8, rows, variant) is not None
    names = {i.name for impls in K.REGISTRY.values() for i in impls}
    assert not any("tp4" in n for n in names), names


def _context(tp: int, step_rows=(1, 2, 4, 7, 8, 16, 24, 32, 64)):
    """A `KernelContext` with only the host state the envelope reads."""
    from vllm.models.minimax_m3.nvidia.specialized_decode import kernel_stages as ks

    ctx = object.__new__(ks.KernelContext)
    ctx.arch, ctx.tp, ctx.built = ARCH, tp, False
    ctx.sm_count = None  # no residency bound on the front's grid
    ctx.layers = {3: None}
    ctx.geom = RankGeometry.for_tp(tp)
    ctx.enabled = frozenset(ks.KERNEL_STAGES)
    ctx.config = SimpleNamespace(step_rows=step_rows)
    ctx.ok, ctx.rows_ok = set(), {}
    return ctx


def test_envelope_tp8():
    """At TP8 the kernel front holds at most 8 rows (bucket 8), and every
    stage outside `TP8_KERNELS` is out of its envelope (stock)."""
    ctx = _context(8)
    assert ctx.front_max_rows == 8
    for stage in ("front", "index_score", "page_topk", "sparse_decode", "moe"):
        want = TP8_KERNELS.get((stage, ""), 0)
        for rows in (1, 8, 9, 16, 64):
            pair_ok = stage != "moe" or rows in (1, 2, 4, 8)
            assert ctx._envelope(stage, rows) == (rows <= want and pair_ok), (
                stage,
                rows,
            )
    for stage in ("front_wide", "o_proj_wide"):
        assert not any(ctx._envelope(stage, r) for r in (9, 16, 17, 64))
    # Rows the kernel front cannot hold at TP8 are logged as fallbacks once it runs.
    fallbacks = ctx.row_fallbacks()
    if TP8_KERNELS.get(("front", "")):
        assert "front" in fallbacks[16] and "front" not in fallbacks.get(8, ())


def test_envelope_tp4_unchanged():
    """TP4: the front keeps both buckets (16 rows) and the wide variants."""
    ctx = _context(4)
    assert ctx.front_max_rows == 16
    assert ctx._envelope("front", 16) and not ctx._envelope("front", 17)
    assert ctx._envelope("front_wide", 17) and ctx._envelope("o_proj_wide", 9)
    assert ctx._envelope("o_proj", 8) and not ctx._envelope("o_proj", 7)
    assert ctx.row_fallbacks() == {
        7: ("allreduce_norm", "o_proj", "moe"),
        16: ("allreduce_norm", "moe"),
        24: ("allreduce_norm", "moe"),
        32: ("allreduce_norm", "moe"),
        64: ("allreduce_norm", "moe"),
    }


# ======================================================================================
# attention at TP8 shapes (one GPU): per rank one KV head and one index head, as at
# TP4; 8 query heads per KV head
# ======================================================================================


def _e4m3(*shape, scale=1.0, gen=None):
    x = torch.randn(*shape, generator=gen, device="cuda") * scale
    return x.clamp(-448, 448).to(torch.float8_e4m3fn)


@pytest.mark.parametrize("rows", [8, 64])
def test_index_score_tp8_matches_stock_op(rows):
    """The kernel stage's scorer is the stock op (upstream CuTe DSL decode
    score) at one index head x query length 8: bit for bit, including the
    multi-request split it uses above 8 rows."""
    from vllm.models.minimax_m3.nvidia.ops import (
        minimax_m3_index_decode_score_cutedsl,
    )
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.index_score import (
        StockIndexScoreStage,
    )

    gen = torch.Generator(device="cuda").manual_seed(rows)
    qlen, pages, cols = 8, 400, 64
    reqs = rows // qlen
    q = _e4m3(rows, 1, 128, gen=gen)
    cache = _e4m3(pages, 128, 128, gen=gen)
    bt = torch.stack(
        [torch.randperm(pages, device="cuda")[:cols] for _ in range(reqs)]
    ).to(torch.int32)
    seq = torch.randint(qlen, cols * 128, (reqs,), device="cuda", dtype=torch.int32)
    seq[0] = cols * 128 - 5  # one request that spans every column
    nan = torch.full((rows, 1, cols), float("nan"), device="cuda")
    want, got = nan.clone(), nan.clone()
    minimax_m3_index_decode_score_cutedsl(
        q, cache, bt, seq, int(seq.max()), 0, 0, 1, qlen, qlen,
        score_out=want.transpose(0, 1),
    )  # fmt: skip
    stage = StockIndexScoreStage(
        num_index_heads=1, max_decode_query_len=qlen, max_rows=64
    ).build()
    stage(q, cache, bt, seq, got.transpose(0, 1), decode_query_len=qlen)
    torch.accelerator.synchronize()
    assert torch.equal(got.view(torch.int32), want.view(torch.int32))
    assert torch.isfinite(want[0, 0, : cols - 1]).all()


@pytest.mark.parametrize("init_local", [(0, 1), (1, 2), (4, 4)])
@pytest.mark.parametrize("rows,cols", [(8, 1600), (8, 8192), (64, 300), (64, 6000)])
def test_page_topk_tp8_matches_stock_op(rows, cols, init_local):
    """The kernel page top-k selects the stock `sparse_topk_select` pages
    (forced first / last pages, then the 16 best) for one index head; it
    writes them in ascending page order."""
    from vllm.third_party.fmha_sm100.api import sparse_topk_select

    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.page_topk import (
        PageTopkStage,
    )

    init, local = init_local
    gen = torch.Generator(device="cuda").manual_seed(rows * 7 + cols)
    scores = torch.randn(rows, 1, cols, generator=gen, device="cuda")
    n_valid = torch.randint(1, cols + 1, (rows,), generator=gen, device="cuda")
    n_valid[0] = cols
    n_valid = n_valid.to(torch.int32)
    want = torch.full((rows, 1, 16), -7, dtype=torch.int32, device="cuda")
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
    table = torch.full((1, rows, 16), -7, dtype=torch.int32, device="cuda")
    stage(scores, n_valid, ident, table)
    torch.accelerator.synchronize()
    for t in range(rows):
        w = sorted(int(x) for x in want[t, 0] if x >= 0)
        g = [int(x) for x in table[0, t]]
        n = min(16, int(n_valid[t]))
        assert len(w) == n, (t, w)
        assert g[:n] == w and all(x == -1 for x in g[n:]), (t, g, w)


def _sparse_inputs(rows: int, gen):
    pages = 64
    k = _e4m3(pages, 1, 128, 128, gen=gen)
    v = _e4m3(pages, 1, 128, 128, gen=gen)
    q8 = _e4m3(rows, 8, 128, gen=gen)
    tables = torch.stack(
        [torch.randperm(pages, device="cuda")[:16].sort().values for _ in range(rows)]
    ).to(torch.int32)[None]
    lens = torch.randint(1, 16 * 128 + 1, (1, rows), generator=gen, device="cuda")
    lens[0, 0] = 16 * 128
    return q8, k, v, tables, lens.to(torch.int32)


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
        min_blocks=1, prewait=0, heads_per_kv=hq,
    )  # fmt: skip
    torch.accelerator.synchronize()
    return out, q8, sf, sfp


def _sparse_ref(q, k, v, tables, lens, scale):
    """fp32 attention of each (row, head) over its `lens` tokens of the table's
    pages (the reference only; the kernel rounds P to fp16)."""
    rows, hq = q.shape[0], q.shape[1]
    out = torch.zeros(rows, hq, 128, device="cuda")
    for t in range(rows):
        n = int(lens[0, t])
        pg = tables[0, t, : (n + 127) // 128].long()
        kk = k[pg, 0].float().reshape(-1, 128)[:n]
        vv = v[pg, 0].float().reshape(-1, 128)[:n]
        p = torch.softmax(q[t].float() @ kk.t() * scale, dim=-1)
        out[t] = p @ vv
    return out.reshape(rows, hq * 128)


@pytest.mark.parametrize("cl", [16, 8])
@pytest.mark.parametrize("rows", [1, 8, 16, 64])
def test_sparse_decode_8_heads_bitwise(rows, cl):
    """TP8's 8-head build is the TP4 (16-head) build with heads 8..15 zero,
    bit for bit: the BF16 output, the MXFP8 values and both scale copies of
    heads 0..7 (the same MMA tile, merge CTAs and quantizer)."""
    gen = torch.Generator(device="cuda").manual_seed(100 * rows + cl)
    q8h, k, v, tables, lens = _sparse_inputs(rows, gen)
    q16 = torch.cat([q8h, torch.zeros_like(q8h)], dim=1)
    scale = 128**-0.5
    o8, x8, sf8, sp8 = _sparse_run(q8h, k, v, tables, lens, cl, scale)
    o16, x16, sf16, sp16 = _sparse_run(q16, k, v, tables, lens, cl, scale)
    assert torch.equal(o8.view(torch.int16), o16[:, :1024].view(torch.int16))
    assert torch.equal(x8, x16[:, :1024])
    assert torch.equal(sp8, sp16[:, :32])
    # 128x4 swizzle: below 128 rows a scale's index does not depend on K
    assert torch.equal(sf8[: 8 * 512], sf16[: 8 * 512])
    ref = _sparse_ref(q8h, k, v, tables, lens, scale)
    err = (o8.float() - ref).abs().amax() / ref.abs().amax()
    assert err < 1e-2, float(err)


# ======================================================================================
# front at TP8 (8 / 1 / 1 heads, 12 head clusters, bucket 8)
# ======================================================================================
# The boundary sums the ranks' BF16 partials in rank order (fp32), as FlashInfer's
# one-shot all-reduce does, so it is checked bit for bit. The QKV GEMV accumulates in
# another order than any stock GEMM, so the heads are checked against the stock
# epilogue op (`fused_minimax_m3_qknorm_rope_kv_insert`) run on a float64 projection
# of the kernel's own boundary output: at most one E4M3 step apart, on a small share
# of the values (`FRONT_MAX_DIFF`). The same comparator runs at TP4's geometry as a
# control.

FRONT_ROT, FRONT_PAGE, FRONT_BLOCKS, FRONT_MAX_POS = 64, 128, 6, 4096
FRONT_EPS, FRONT_Q_SCALE = 1e-6, 0.5
# Share of E4M3 values that may differ by one step from the float64 reference chain:
# the kernel's projection differs from the float64 one by its fp32 accumulation order
# and one BF16 rounding, which moves a value across an E4M3 rounding boundary in a
# few per mille of the cases (TP4 control and TP8 alike).
FRONT_MAX_DIFF = 2e-2


def _cos_sin():
    inv = 1.0 / (
        5_000_000.0
        ** (
            torch.arange(0, FRONT_ROT, 2, dtype=torch.float32, device="cuda")
            / FRONT_ROT
        )
    )
    f = torch.outer(torch.arange(FRONT_MAX_POS, device="cuda").float(), inv)
    return torch.cat((f.cos(), f.sin()), dim=-1).to(torch.bfloat16)


def _front_case(geom: RankGeometry, rows: int, world: int, seed: int) -> dict:
    """Inputs shared by every rank (the same generator): every rank's partial."""
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.o_proj import (
        weights as hw,
    )

    g = torch.Generator(device="cuda").manual_seed(seed)

    def rn(*shape, scale=1.0):
        x = torch.randn(*shape, generator=g, device="cuda") * scale
        return x.to(torch.bfloat16)

    n = geom.qkv_heads * 128
    w = (torch.randn(n, 6144, generator=g, device="cuda") * 0.5).to(torch.float8_e4m3fn)
    sf = torch.randint(118, 122, (n, 6144 // 32), generator=g, device="cuda")
    slots = torch.randperm(FRONT_BLOCKS * FRONT_PAGE, generator=g, device="cuda")
    return dict(
        geom=geom,
        rows=rows,
        world=world,
        partials=[rn(rows, 6144, scale=0.5) for _ in range(world)],
        residual=rn(rows, 6144, scale=2.0),
        norm_w=rn(6144, scale=0.1),
        w=w,
        sf=sf.to(torch.uint8),
        wsf=hw.swizzle_128x4(sf.to(torch.uint8)),
        hw=[rn(128, scale=0.1) for _ in range(4)],
        cos_sin=_cos_sin(),
        positions=torch.randint(
            0, FRONT_MAX_POS, (rows,), generator=g, device="cuda", dtype=torch.int64
        ),
        slots=slots[:rows].clone(),
        islots=slots[rows : 2 * rows].clone(),
    )


def _front_buffers(c: dict) -> dict:
    geom, rows = c["geom"], c["rows"]
    return dict(
        out_residual=torch.empty(rows, 6144, dtype=torch.bfloat16, device="cuda"),
        kv=torch.zeros(
            FRONT_BLOCKS, 1, FRONT_PAGE, 256, dtype=torch.float8_e4m3fn, device="cuda"
        ),
        index_cache=torch.zeros(
            FRONT_BLOCKS, FRONT_PAGE, 128, dtype=torch.float8_e4m3fn, device="cuda"
        ),
        q=torch.zeros(
            rows, geom.num_heads * 128, dtype=torch.float8_e4m3fn, device="cuda"
        ),
        index_q=torch.zeros(rows, 128, dtype=torch.float8_e4m3fn, device="cuda"),
    )


def _front_call(stage, c: dict, out: dict, x) -> None:
    stage(
        c["rows"],
        residual=c["residual"],
        norm_w=c["norm_w"],
        out_residual=out["out_residual"],
        w=c["w"],
        wsf=c["wsf"],
        q_w=c["hw"][0],
        k_w=c["hw"][1],
        iq_w=c["hw"][2],
        ik_w=c["hw"][3],
        cos_sin=c["cos_sin"],
        positions=c["positions"],
        slot_mapping=c["slots"],
        index_slot_mapping=c["islots"],
        kv_cache=out["kv"],
        index_cache=out["index_cache"].view(-1, 128),
        q_fp8=out["q"],
        index_q=out["index_q"],
        x=x,
    )


def _boundary_ref(c: dict) -> torch.Tensor:
    """Rank-order fp32 sum of the BF16 partials, rounded to BF16, plus the
    residual, rounded to BF16 (FlashInfer's one-shot all-reduce + norm)."""
    s = c["partials"][0].float()
    for p in c["partials"][1:]:
        s = s + p.float()
    return (s.to(torch.bfloat16).float() + c["residual"].float()).to(torch.bfloat16)


def _front_ref(c: dict, residual_mid: torch.Tensor) -> dict:
    """The stock epilogue op on a float64 projection of `residual_mid`."""
    from vllm import _custom_ops as ops
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.o_proj import (
        weights as hw,
    )

    geom = c["geom"]
    x = residual_mid.float()
    normed = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + FRONT_EPS)
    # BF16 normed rows (what the stock all-reduce + norm writes and the stock
    # MXFP8 linear quantizes; the kernel rounds them alike)
    normed = (normed * (1.0 + c["norm_w"].float())).to(torch.bfloat16).float()
    xq, code = hw.mxfp8_quant_rows(normed)
    xd = hw.mxfp8_dequant(xq, code)
    qkv = (xd @ hw.mxfp8_dequant(c["w"], c["sf"]).t()).to(torch.bfloat16)
    ref = _front_buffers(c)
    ops.fused_minimax_m3_qknorm_rope_kv_insert(
        qkv,
        c["hw"][0],
        c["hw"][1],
        c["cos_sin"],
        c["positions"],
        geom.num_heads,
        1,
        FRONT_ROT,
        FRONT_EPS,
        c["hw"][2],
        c["hw"][3],
        1,
        c["slots"],
        c["islots"],
        ref["kv"].view(torch.uint8),  # the op takes an fp8 KV cache as bytes
        ref["index_cache"],  # (an fp8 index cache as E4M3: uint8 means NVFP4)
        FRONT_PAGE,
        None,
        ref["index_q"],
        "fp8",
        q_fp8_out=ref["q"],
        q_fp8_scale=FRONT_Q_SCALE,
        write_qkv=False,
    )
    return ref


def _e4m3_close(got: torch.Tensor, want: torch.Tensor, what: str) -> float:
    """At most one E4M3 step apart; returns the share of values that differ."""
    g, w = got.float().flatten(), want.float().flatten()
    d = (g - w).abs()
    bad = d > 0.125 * w.abs() + 2.0**-6
    share = float((got.view(torch.uint8) != want.view(torch.uint8)).float().mean())
    i = int(d.argmax())
    msg = (
        f"{what}: {int(bad.sum())} of {bad.numel()} beyond one step, "
        f"{share:.4f} differ; worst at {i}: got {float(g[i])} want {float(w[i])}; "
        f"got[:6] {g[:6].tolist()} want[:6] {w[:6].tolist()}"
    )
    assert not bool(bad.any()) and share <= FRONT_MAX_DIFF, msg
    return share


def _front_check(c: dict, out: dict) -> dict:
    torch.accelerator.synchronize()
    want_mid = _boundary_ref(c)
    assert torch.equal(
        out["out_residual"].view(torch.int16), want_mid.view(torch.int16)
    ), "boundary (rank-order all-reduce + residual) differs"
    ref = _front_ref(c, out["out_residual"])
    blk, off = c["slots"] // FRONT_PAGE, c["slots"] % FRONT_PAGE
    iblk, ioff = c["islots"] // FRONT_PAGE, c["islots"] % FRONT_PAGE
    return {
        "q": _e4m3_close(out["q"], ref["q"], "q"),
        "k": _e4m3_close(
            out["kv"][blk, 0, off, :128], ref["kv"][blk, 0, off, :128], "k"
        ),
        "v": _e4m3_close(
            out["kv"][blk, 0, off, 128:], ref["kv"][blk, 0, off, 128:], "v"
        ),
        "index_q": _e4m3_close(out["index_q"], ref["index_q"], "index_q"),
        "index_k": _e4m3_close(
            out["index_cache"][iblk, ioff], ref["index_cache"][iblk, ioff], "index_k"
        ),
    }


class _LocalExchange:
    """One GPU standing in for `world` ranks: the front pushes only to its own
    exchange (one destination) and the test writes the other ranks' partials
    into their slots, as their pushes would land."""

    def __init__(self, world: int, maxt: int = 8):
        from vllm.models.minimax_m3.nvidia.specialized_decode.kernels import (
            _comm,
            _exchange,
        )

        self.world, self.maxt = world, maxt
        words = _exchange.exchange_words(world, maxt)
        self.exch = torch.full(
            (words,), _exchange.K_EMPTY, dtype=torch.int32, device="cuda"
        )
        flags = torch.zeros(maxt * _exchange.CLUSTER, dtype=torch.int32, device="cuda")
        buf = _comm.PeerBuffer(
            "tp8.front",
            words * 4,
            0,
            world,
            self.exch.view(torch.uint8),
            (self.exch.data_ptr(),) + (0,) * (world - 1),
        )
        self.ws = _exchange.PushWorkspace(maxt, buf, flags)

    def parities(self) -> list[int]:
        """Each row's current exchange parity (the consumer flips a row's flags
        after every call that has that row)."""
        from vllm.models.minimax_m3.nvidia.specialized_decode.kernels import (
            _exchange,
        )

        return [int(f) & 1 for f in self.ws.flags[:: _exchange.CLUSTER].tolist()]

    def write(self, x: torch.Tensor, rank: int, parities: list[int]) -> None:
        """Rank `rank`'s BF16 partial rows as its push stores them (BF16 pairs,
        -0 halves as +0), each row at its parity."""
        b = x.view(torch.int16).to(torch.int64) & 0xFFFF
        b = torch.where(b == 0x8000, 0, b)
        w = b[:, 0::2] | (b[:, 1::2] << 16)
        w = ((w + 2**31) % 2**32 - 2**31).to(torch.int32)
        half = self.maxt * self.world * 3072
        for t in range(x.shape[0]):
            off = parities[t] * half + (t * self.world + rank) * 3072
            self.exch[off : off + 3072] = w[t]


def _front_stage(geom: RankGeometry, ex: "_LocalExchange", prepushed: bool):
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.front import (
        QkvFrontStage,
    )

    return QkvFrontStage(
        transport=None,
        nq=geom.num_heads,
        nkv=geom.num_kv_heads,
        niq=geom.num_idx_heads,
        rot=FRONT_ROT,
        block_size=FRONT_PAGE,
        prepushed=prepushed,
        max_rows=8,  # bucket 8 (TP8 holds no other)
        eps=FRONT_EPS,
        head_eps=FRONT_EPS,
        q_scale=FRONT_Q_SCALE,
        with_step_meta=False,
        workspace=ex.ws,
        ndst=1,
    )


@pytest.mark.parametrize("late", [False, True], ids=["landed", "late"])
@pytest.mark.parametrize("prepushed", [False, True], ids=["x", "prepushed"])
@pytest.mark.parametrize("tp", [8, 4])
def test_front_fake_world(tp, prepushed, late):
    """The kernel front at TP8's geometry and world (TP4 as the control) on one
    GPU, three calls (both exchange parities): the boundary bit for bit, the
    heads against the stock epilogue op. `late`: the other ranks' partials
    land while the front polls (TP8 polls 4 ranks per round trip)."""
    geom = RankGeometry.for_tp(tp)
    ex = _LocalExchange(world=tp)
    stage = _front_stage(geom, ex, prepushed)
    assert stage.grid == geom.qkv_heads * 4 and stage.max_rows == 8
    for step, rows in enumerate((8, 1, 5)):
        c = _front_case(geom, rows, tp, seed=1000 * tp + 10 * step + rows)
        out = _front_buffers(c)
        parity = ex.parities()
        peers = range(0 if prepushed else 1, tp)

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
        _front_call(stage, c, out, None if prepushed else c["partials"][0])
        shares = _front_check(c, out)
        now = ex.parities()
        assert all(now[t] != parity[t] for t in range(rows))
        assert now[rows:] == parity[rows:]
        print(f"tp{tp} rows {rows}: differing E4M3 shares {shares}")


def test_front_tp8_rows_capped():
    """TP8's 12 head clusters hold bucket 8; a bucket-16 build is refused."""
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.front import (
        QkvFrontStage,
    )

    ex = _LocalExchange(world=8, maxt=16)
    with pytest.raises(ValueError, match="clusters"):
        QkvFrontStage(
            transport=None,
            nq=8,
            nkv=1,
            niq=1,
            rot=FRONT_ROT,
            block_size=FRONT_PAGE,
            max_rows=16,
            with_step_meta=False,
            workspace=ex.ws,
            ndst=1,
        )


# ======================================================================================
# MoE engine at I = 384 per rank (one GPU, static route table: ext_route=2)
# ======================================================================================
# The engine's I = 384 build (FC2 K = one full 256-K tile and a half one, 24 shared
# CTAs of 16 positions) is checked against its TP4 (I = 768) build on the same experts
# zero-padded to 768: the padded FC1 rows give h = 0 and the padded FC2 columns add
# exact zeros, so the routed partial must be the same bit for bit. The shared expert's
# GEMV splits K 4 ways at 384 and 2 ways at 768 (another fp32 order), so it is
# checked within `MOE_SHARED_TOL`.

MOE_E, MOE_H = 128, 6144
MOE_POOL = (3, 17, 64, 90, 101, 127)
E4M3_ONE = 0x38
# rel. L2 per row: two fp32 summation orders of the shared GEMVs, BF16 outputs (2^-9)
# and the rare MXFP8 code of the down input that flips between them
MOE_SHARED_TOL = 5e-3


def _e4m3_scale_bytes(*shape, gen):
    """Valid E4M3 scale bytes 0.5 .. 1.875 (exponents 6..7, any mantissa)."""
    return torch.randint(0x30, 0x40, shape, generator=gen, device="cuda").to(
        torch.uint8
    )


def _moe_logical(inter: int, seed: int, routed: bool = True):
    """Logical NVFP4 experts (vLLM's layout before the TRT-LLM shuffle): FC1
    [E, 2I, H/2] (two halves of I rows), FC2 [E, H, I/2], E4M3 block scales;
    random on the pool's experts (zero when not `routed`), zero elsewhere."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    w13 = torch.zeros(MOE_E, 2 * inter, MOE_H // 2, dtype=torch.uint8, device=dev)
    s13 = torch.full(
        (MOE_E, 2 * inter, MOE_H // 16), E4M3_ONE, dtype=torch.uint8, device=dev
    )
    w2 = torch.zeros(MOE_E, MOE_H, inter // 2, dtype=torch.uint8, device=dev)
    s2 = torch.full(
        (MOE_E, MOE_H, inter // 16), E4M3_ONE, dtype=torch.uint8, device=dev
    )
    if routed:
        for e in MOE_POOL:
            w13[e] = torch.randint(0, 256, w13[e].shape, generator=g, device=dev)
            s13[e] = _e4m3_scale_bytes(*s13[e].shape, gen=g)
            w2[e] = torch.randint(0, 256, w2[e].shape, generator=g, device=dev)
            s2[e] = _e4m3_scale_bytes(*s2[e].shape, gen=g)
    return w13, s13, w2, s2


def _pad_moe(w13, s13, w2, s2, inter: int, to: int):
    """The same experts at intermediate `to`: zero FC1 rows after each half's
    `inter` rows, zero FC2 columns after `inter`."""
    e, _, k = w13.shape
    w13p = torch.zeros(e, 2 * to, k, dtype=torch.uint8, device=w13.device)
    s13p = torch.full(
        (e, 2 * to, s13.shape[2]), E4M3_ONE, dtype=torch.uint8, device=w13.device
    )
    for half in range(2):
        w13p[:, half * to : half * to + inter] = w13[
            :, half * inter : (half + 1) * inter
        ]
        s13p[:, half * to : half * to + inter] = s13[
            :, half * inter : (half + 1) * inter
        ]
    w2p = torch.zeros(e, w2.shape[1], to // 2, dtype=torch.uint8, device=w2.device)
    s2p = torch.full(
        (e, w2.shape[1], to // 16), E4M3_ONE, dtype=torch.uint8, device=w2.device
    )
    w2p[..., : inter // 2] = w2
    s2p[..., : inter // 16] = s2
    return w13p, s13p, w2p, s2p


def _moe_weights(logical, inter: int, shared):
    """`MoeWeights` in the TRT-LLM layout vLLM serves (its own weight prep),
    mode-Q scalars sized for O(1) outputs."""
    from vllm.model_executor.layers.quantization.utils.flashinfer_fp4_moe import (
        prepare_static_weights_for_trtllm_fp4_moe,
    )
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels import moe as M

    w13, s13, w2, s2 = logical
    a, b, c, d = prepare_static_weights_for_trtllm_fp4_moe(
        w13, w2, s13, s2,
        hidden_size=MOE_H, intermediate_size=inter, num_experts=MOE_E,
        is_gated_activation=True,
    )  # fmt: skip
    dev = w13.device
    a13, a2 = 1.0 / (64.0 * (MOE_H / 256) ** 0.5), 1.0 / (64.0 * (384 / 64) ** 0.5)

    def per_expert(v):
        return torch.full((MOE_E,), v, dtype=torch.float32, device=dev)

    return M.MoeWeights(
        w13=a.view(torch.uint8),
        w13_scale=b.view(torch.float8_e4m3fn),
        w2=c.view(torch.uint8),
        w2_scale=d.view(torch.float8_e4m3fn),
        g1_alphas=per_expert(a13),
        g1_scale_c=per_expert(a13),
        act_alpha=per_expert(1.702),
        act_beta=per_expert(1.0 / a13),
        act_clamp=per_expert(7.0 / a13),
        g2_alphas=per_expert(a2),
        a1_gscale=torch.ones(1, dtype=torch.float32, device=dev),
        router=torch.zeros(MOE_E, MOE_H, dtype=torch.float32, device=dev),
        bias=torch.zeros(MOE_E, dtype=torch.float32, device=dev),
        shared_gu_w=shared[0],
        shared_gu_s=shared[1],
        shared_dn_w=shared[2],
        shared_dn_s=shared[3],
        fc2_enc=1.0,
    )


def _moe_shared(inter: int, seed: int | None):
    """MXFP8 shared expert ([gate | up] x 6144, 6144 x I; 128x4-swizzled UE8M0
    scales): random, or zero when `seed` is None."""
    dev = "cuda"
    if seed is None:
        return (
            torch.zeros(2 * inter, MOE_H, dtype=torch.float8_e4m3fn, device=dev),
            torch.full((2 * inter * MOE_H // 32,), 127, dtype=torch.uint8, device=dev),
            torch.zeros(MOE_H, inter, dtype=torch.float8_e4m3fn, device=dev),
            torch.full((MOE_H * inter // 32,), 127, dtype=torch.uint8, device=dev),
        )
    g = torch.Generator(device="cuda").manual_seed(seed)
    gu = torch.randn(2 * inter, MOE_H, generator=g, device=dev).to(torch.float8_e4m3fn)
    dn = torch.randn(MOE_H, inter, generator=g, device=dev).to(torch.float8_e4m3fn)
    gus = torch.randint(116, 120, (2 * inter, MOE_H // 32), generator=g, device=dev)
    dns = torch.randint(116, 120, (MOE_H, inter // 32), generator=g, device=dev)
    return gu, gus.to(torch.uint8), dn, dns.to(torch.uint8)


def _pad_shared(sh, inter: int, to: int):
    """The shared expert at intermediate `to`: zero gate / up rows and down
    columns past `inter` (unit scales there)."""
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.o_proj import (
        weights as hw,
    )

    gu, gus, dn, dns = sh
    gup = torch.zeros(2 * to, MOE_H, dtype=gu.dtype, device=gu.device)
    gusp = torch.full((2 * to, MOE_H // 32), 127, dtype=torch.uint8, device=gu.device)
    for half in range(2):
        gup[half * to : half * to + inter] = gu[half * inter : (half + 1) * inter]
        gusp[half * to : half * to + inter] = gus[half * inter : (half + 1) * inter]
    dnp = torch.zeros(MOE_H, to, dtype=dn.dtype, device=dn.device)
    dnsp = torch.full((MOE_H, to // 32), 127, dtype=torch.uint8, device=dn.device)
    dnp[:, :inter] = dn
    dnsp[:, : inter // 32] = dns
    return gup, hw.swizzle_128x4(gusp), dnp, hw.swizzle_128x4(dnsp)


def _swizzled_shared(sh):
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.o_proj import (
        weights as hw,
    )

    gu, gus, dn, dns = sh
    if gus.dim() == 1:
        return sh
    return gu, hw.swizzle_128x4(gus), dn, hw.swizzle_128x4(dns)


def _moe_inputs(rows: int, seed: int):
    """The post's hand-off for a static route table: NVFP4 FC1 input (x4 [16,
    H/2], x4sf [17, H/16] with row 16 = fp32 s_t), routes over the pool."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev = "cuda"
    x4 = torch.zeros(16, MOE_H // 2, dtype=torch.uint8, device=dev)
    x4[:rows] = torch.randint(0, 256, (rows, MOE_H // 2), generator=g, device=dev)
    x4sf = torch.zeros(17, MOE_H // 16, dtype=torch.uint8, device=dev)
    x4sf[:rows] = _e4m3_scale_bytes(rows, MOE_H // 16, gen=g)
    s_t = torch.zeros(MOE_H // 64, dtype=torch.float32, device=dev)
    s_t[:rows] = 0.02 + 0.03 * torch.rand(rows, generator=g, device=dev)
    x4sf[16] = s_t.view(torch.uint8)
    pool = torch.tensor(MOE_POOL, device=dev)
    ids = torch.stack(
        [
            pool[torch.randperm(len(MOE_POOL), generator=g, device=dev)[:4]]
            for _ in range(rows)
        ]
    )
    w = torch.rand(rows, 4, generator=g, device=dev)
    w = (2.0 * w / w.sum(-1, keepdim=True)).to(torch.bfloat16)
    rt = (ids.to(torch.int32) << 16) | (w.view(torch.int16).to(torch.int32) & 0xFFFF)
    hidden = torch.randn(rows, MOE_H, generator=g, device=dev).to(torch.bfloat16)
    return x4, x4sf, rt.contiguous(), hidden


def _moe_run(weights, rows: int, inputs):
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels import moe as M

    x4, x4sf, rt, hidden = inputs
    st = M.FusedMoeStage(
        M.FusedMoeConfig(rows=rows, ext_route=2, push=False),
        weights,
        rt_tab=rt,
        x4=x4,
        x4sf=x4sf,
    )
    st.warmup()
    outs = []
    for _ in range(2):
        out = torch.empty(rows, MOE_H, dtype=torch.bfloat16, device="cuda")
        st(hidden=hidden, out=out, rt_tab=rt)
        torch.accelerator.synchronize()
        outs.append(out)
    assert torch.equal(outs[0].view(torch.int16), outs[1].view(torch.int16))
    return st, outs[0]


@pytest.mark.parametrize("rows", [1, 2, 4, 8])
def test_moe_engine_configs_tp8(rows):
    """Every TP8 engine configuration (I = 384, 24 shared CTAs, push to 8
    ranks or once through multicast) passes the kernel's trace-time asserts
    and leaves room for a co-resident post CTA."""
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels import _arch
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels import moe as M
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.moe import (
        host as MH,
    )

    sms = _arch.device_spec().sm_count
    nsh = M.default_n_shared(rows, sms, 384)
    assert nsh == 24
    for push_world in (8, 1):
        cfg = MH.build_config(
            rows, sms - nsh, MH.nb2_cap(sms - nsh), True, nsh,
            M.engine_config(M.FusedMoeConfig(rows=rows, ext_route=1)),
            push_world=push_world, inter=384,
        )  # fmt: skip
        mod = MH._kernel_module(
            {k: v for k, v in cfg.items() if k != "maxnreg"}, MH._ENGINE_PATH
        )
        assert mod.I_TP == 384 and mod.KT2 == 2 and mod.KB2_LAST == 2
        assert mod.FC2_PARTIAL and mod.SH_SPLIT == 4
        smem = mod.STAGES * mod._STAGE_SMEM + mod._FIXED_SMEM + 128
        assert smem + 2 * _arch.RESERVED_SMEM_PER_CTA + 4096 <= 228 * 1024, smem


@pytest.mark.parametrize("rows", [1, 2, 4, 8])
def test_moe_engine_384_routed_matches_768_padded(rows):
    """The routed partial (shared expert zero) of the I = 384 build equals the
    I = 768 build on the same experts zero-padded to 768, bit for bit."""
    logical = _moe_logical(384, seed=31 + rows)
    inputs = _moe_inputs(rows, seed=500 + rows)
    st8, out8 = _moe_run(
        _moe_weights(logical, 384, _moe_shared(384, None)), rows, inputs
    )
    assert st8.inter == 384 and st8.n_shared == 24
    st4, out4 = _moe_run(
        _moe_weights(_pad_moe(*logical, 384, 768), 768, _moe_shared(768, None)),
        rows,
        inputs,
    )
    assert st4.inter == 768
    assert torch.isfinite(out8.float()).all() and out8.float().abs().amax() > 0
    assert torch.equal(out8.view(torch.int16), out4.view(torch.int16))


@pytest.mark.parametrize("rows", [1, 8])
def test_moe_engine_384_shared_matches_768_padded(rows):
    """The shared expert (routed experts zero) of the I = 384 build against the
    I = 768 build on the zero-padded shared weights."""
    logical = _moe_logical(384, seed=7, routed=False)
    inputs = _moe_inputs(rows, seed=900 + rows)
    sh = _moe_shared(384, seed=11)
    _, out8 = _moe_run(_moe_weights(logical, 384, _swizzled_shared(sh)), rows, inputs)
    _, out4 = _moe_run(
        _moe_weights(_pad_moe(*logical, 384, 768), 768, _pad_shared(sh, 384, 768)),
        rows,
        inputs,
    )
    g, w = out8.float(), out4.float()
    assert torch.isfinite(g).all() and w.abs().amax() > 0
    rel = (g - w).norm(dim=-1) / w.norm(dim=-1)
    assert float(rel.max()) <= MOE_SHARED_TOL, rel.tolist()
    print(f"moe shared rows {rows}: rel. L2 per row {rel.tolist()}")


# ======================================================================================
# o_proj (GEMV + router CTAs at K 1024) + post at world 8
# ======================================================================================
# One GPU stands in for the 8 ranks (`_FakeRank`: rank r's peer buffers are 8 arenas
# on the device), so every o_proj push lands before any post polls. Checked: each
# rank's GEMV partial against a float64 MXFP8 product (BF16 rounding class), its router
# partials against the float64 fold of the folded weights (`weights.emulate`), and
# every post against the rank-order reference (residual bit for bit; normed within one
# BF16 step; the MiniMax2 top-4 of the hoisted logits); all ranks' posts bit for bit
# equal. The 8-rank test then runs the same pair across the trays and must give the
# same bytes as this one-GPU run.

OPROJ_GEMV_TOL = (
    2.0**-8
)  # BF16 output rounding + fp32 accumulation, relative to |ref|max


class _FakeRank(_comm.PeerTransport):
    """Rank `rank` of a group whose ranks all live on this GPU (peer r's buffer
    is arenas[r])."""

    kind = "fake"

    def __init__(self, arenas, rank):
        super().__init__(rank, len(arenas), arenas[0].numel())
        self._arenas = arenas

    def _base_ptrs(self):
        return tuple(int(a.data_ptr()) for a in self._arenas)

    def _local_tensor(self):
        return self._arenas[self.rank]


def _mx_operand(g, rows: int, k: int, scale: float):
    """MXFP8 rows (e4m3 [rows, k], UE8M0 codes [rows, k / 32]) of random values
    spread over 2^-4 .. 2^4 block magnitudes."""
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.o_proj import (
        weights as hw,
    )

    x = torch.randn(rows, k, generator=g) * scale
    e = torch.randint(-4, 5, (rows, k // 32), generator=g).double()
    x = (x * torch.exp2(e).repeat_interleave(32, -1)).float()
    return hw.mxfp8_quant_rows(x)


def _pair_case(rows: int, seed: int, world: int = WORLD):
    """Every rank's o_proj inputs (same on every rank of a real run) and the
    layer's router / norm weights."""
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.o_proj import (
        weights as hw,
    )

    g = torch.Generator().manual_seed(seed)
    ko = hw.r_geom(world)[0]
    ranks = []
    for _ in range(world):
        ow, osf = _mx_operand(g, hw.H, ko, 0.05)
        xq, xcode = _mx_operand(g, rows, ko, 1.0)
        ranks.append((ow, osf, xq, xcode))
    c = dict(
        rows=rows,
        world=world,
        ranks=ranks,
        router=torch.randn(hw.E, hw.H, generator=g) * 0.02,
        post_norm=(torch.randn(hw.H, generator=g) * 0.1).to(torch.bfloat16),
        bias=torch.randn(hw.E, generator=g) * 0.05,
        residual=(torch.randn(rows, hw.H, generator=g) * 2.0).to(torch.bfloat16),
    )
    # the folded router weights of each rank (float64 fold on the CPU, once)
    c["blobs"] = [
        hw.blobs(c["router"], c["post_norm"], ow, osf, r, world)
        for r, (ow, osf, _, _) in enumerate(ranks)
    ]
    return c


def _pair_rank(c: dict, transport, rank: int, layer: int = 0):
    """Rank `rank`'s o_proj and post stages (their router exchange slot)."""
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels import (
        allreduce_norm as AN,
    )
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.o_proj import (
        OProjRouterStage,
    )
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.o_proj import (
        weights as hw,
    )

    ow, osf, xq, xcode = c["ranks"][rank]
    slot = AN.RouterExchangeSlot(transport, layer)
    post = AN.PostRouteStage(
        transport=transport,
        rx=slot,
        post_norm_weight=c["post_norm"].cuda(),
        router_bias=c["bias"].cuda(),
        rows=c["rows"],
    )
    post.build()
    residual = c["residual"].cuda().contiguous()
    o = OProjRouterStage(
        transport=transport,
        rx=slot,
        o_weight=ow.cuda(),
        o_weight_scale=hw.swizzle_128x4(osf).cuda(),
        router_weight=c["router"].cuda(),
        post_norm_weight=c["post_norm"].cuda(),
        residual_mid=residual,
        xq=xq.cuda().contiguous(),
        xsf=hw.swizzle_128x4(xcode).cuda(),
        rows=c["rows"],
        blobs=tuple(b.cuda() for b in c["blobs"][rank][:2]),
    )
    o.build()
    return slot, post, o, residual


def _post_snapshot(out, rows: int) -> dict:
    return {
        "residual_out": out.residual_out[:rows].clone(),
        "normed": out.normed[:rows].clone(),
        "x4_q": out.x4_q[:rows].clone(),
        "x4_sf": out.x4_sf_full[:rows].clone(),
        "s_t": out.x4_pts[:rows].clone(),
        "route": out.route[:, :rows, :4].clone(),
    }


def _pair_fake_world(c: dict, steps: int):
    """The o_proj + post pair of every rank on this GPU for `steps` calls;
    checks each call and returns the posts' outputs per step (rank 0's; every
    rank's are checked equal)."""
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels import (
        allreduce_norm as AN,
    )
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.o_proj import (
        weights as hw,
    )

    world, rows = c["world"], c["rows"]
    arenas = [
        torch.zeros(16 << 20, dtype=torch.uint8, device="cuda") for _ in range(world)
    ]
    tr = [_FakeRank(arenas, r) for r in range(world)]
    built = [_pair_rank(c, tr[r], r) for r in range(world)]
    res = c["residual"].double()
    per_step = []
    for step in range(1, steps + 1):
        for _, _, o, _ in built:
            o()
        torch.accelerator.synchronize()
        # 1) every rank's BF16 partial rows in rank 0's exchange (this call's parity)
        ws0 = built[0][1].ws
        half = ws0.maxt * world * 3072
        words = ws0.exch.local.view(torch.int32)[((step - 1) % 2) * half :]
        parts = torch.empty(world, rows, hw.H, dtype=torch.bfloat16)
        z = torch.empty(world, rows, hw.E, dtype=torch.float32)
        rx = built[0][0].rx.local.view(torch.int64).cpu()
        for src, (ow, osf, xq, xcode) in enumerate(c["ranks"]):
            for t in range(rows):
                base = (t * world + src) * 3072
                parts[src, t] = words[base : base + 3072].cpu().view(torch.bfloat16)
            xd = hw.mxfp8_dequant(xq, xcode)
            ref = xd @ hw.mxfp8_dequant(ow, osf).t()
            err = (parts[src].double() - ref).abs().amax() / ref.abs().amax()
            assert float(err) <= OPROJ_GEMV_TOL, f"rank {src} GEMV: {float(err):.3g}"
            # 2) its router partials (tag = step, in the tag's parity half)
            a, r, _, _ = c["blobs"][src]
            xs = torch.exp2(xcode.double() - 127)
            za, zr = hw.emulate(a, r, xq.float(), xs, res.float(), src, rows, world)
            for t in range(rows):
                i0 = (step & 1) * built[0][0].half_words + (t * world + src) * hw.E
                w = rx[i0 : i0 + hw.E]
                assert bool(((w >> 32) == step).all()), "router partial tags"
                z[src, t] = (w & 0xFFFFFFFF).to(torch.int32).view(torch.float32)
            ref_z = za + zr
            err = (z[src].double() - ref_z).abs().amax() / ref_z.abs().amax()
            assert float(err) < 2.0**-16, f"rank {src} router partial: {float(err):.3g}"
        # 3) every rank's post
        outs = []
        for _, post, _, residual in built:
            post(residual)
            torch.accelerator.synchronize()
            outs.append(_post_snapshot(post.out, rows))
        s = parts[0].float()
        for p in parts[1:]:
            s = s + p.float()
        u = (s.to(torch.bfloat16).float() + c["residual"].float()).to(torch.bfloat16)
        got = outs[0]
        assert torch.equal(
            got["residual_out"].cpu().view(torch.int16), u.view(torch.int16)
        )
        uf = u.float()
        rstd = torch.rsqrt(uf.pow(2).mean(-1, keepdim=True) + AN.EPS)
        normed = (uf * rstd * (1.0 + c["post_norm"].float())).to(torch.bfloat16)
        diff = (got["normed"].cpu().float() - normed.float()).abs()
        assert bool((diff <= normed.float().abs() * 2.0**-7 + 1e-6).all()), "normed"
        zs = z[0]
        for zr_ in z[1:]:
            zs = zs + zr_
        logits = (zs.double() * rstd.double()).float()
        ids, w, keys = hw.route_minimax2(logits, c["bias"])
        tag, got_ids, got_w = AN.unpack_route(got["route"][0].cpu())
        assert bool((tag == step).all())
        for t in range(rows):
            if set(got_ids[t].tolist()) != set(ids[t].tolist()):
                # only a near tie of the 4th and 5th keys may flip
                k = keys[t].sort(descending=True).values
                assert float(k[3] - k[4]) < 1e-5, (t, got_ids[t], ids[t])
            else:
                torch.testing.assert_close(got_w[t], w[t], rtol=2.0**-7, atol=1e-6)
        for d in range(1, world):
            for name, v in outs[d].items():
                assert torch.equal(v, got[name]), f"rank {d} {name}"
        per_step.append(got)
    return per_step


@pytest.mark.parametrize("rows", [1, 2, 4, 8])
def test_o_proj_post_fake_world8(rows):
    """TP8's o_proj (K 1024, 768 residual columns, 8-way pushes) and the
    world-8 post on one GPU, three calls (both exchange parities, rx tags
    1..3), outputs the same on every call."""
    c = _pair_case(rows, seed=4000 + rows)
    steps = _pair_fake_world(c, steps=3)
    for st in steps[1:]:
        for name, v in st.items():
            if name != "route":
                assert torch.equal(v, steps[0][name]), name


def test_o_proj_tp4_fake_world_control():
    """The same checks at TP4 (K 2048, world 4): the comparator's control."""
    _pair_fake_world(_pair_case(8, seed=4100, world=4), steps=2)


# ======================================================================================
# 8 ranks: the peer transport and the peer logits
# ======================================================================================


def test_peer_transport_world8(tp8):
    """Every rank's buffer is readable through its peer address (CUDA IPC on
    one node, symmetric memory across trays)."""
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels import _comm

    rank = tp8.rank_in_group
    t = _comm.make_transport(
        "auto",
        group=tp8.device_group,
        cpu_group=tp8.cpu_group,
        rank=rank,
        world=WORLD,
        capacity=1 << 20,
    )
    on_node = _comm.all_ranks_on_this_node(tp8.cpu_group)
    assert t.kind == ("cuda_ipc" if on_node else "symm_mem")
    buf = t.alloc("tp8.probe", 4096)
    buf.local.view(torch.int32).fill_(rank + 1)
    torch.accelerator.synchronize()
    t.barrier()
    dev = torch.accelerator.current_device_index()
    seen = [
        int(_comm._wrap_ptr(p, 4096, dev).view(torch.int32)[-1]) for p in buf.peer_ptrs
    ]
    assert seen == list(range(1, WORLD + 1))
    print(f"rank {rank}: {t.kind}, multicast {'yes' if buf.mc_ptr else 'no'}")
    t.barrier()
    t.close()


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


@pytest.mark.parametrize("rows", [8, 64])
def test_peer_logits_world8(tp8, rows):
    """The pushed logits are the all-gather of every rank's shard, bit for
    bit (the same GEMM on each rank)."""
    from vllm.models.minimax_m3.nvidia.specialized_decode import peer_logits as PL

    rank = tp8.rank_in_group
    vocab, hidden = WORLD * 3127, 1024
    head, proc = _fake_lm_head(vocab, hidden, rank)
    assert PL.peer_logits_unsupported(head, proc) == ""
    peer = PL.PeerPushedLogits(head, proc, max_rows=64, name=f"tp8_logits{rows}")
    assert peer.warm_up()
    gen = torch.Generator(device="cuda").manual_seed(99)
    h = torch.randn(rows, hidden, generator=gen, device="cuda").to(torch.bfloat16)
    got = peer(h).clone()
    shard = torch.mm(h, head.weight.t())
    parts = [torch.empty_like(shard) for _ in range(WORLD)]
    torch.distributed.all_gather(parts, shard, group=tp8.device_group)
    assert torch.equal(got, torch.cat(parts, dim=1))
    torch.accelerator.synchronize()
    tp8.barrier()


def test_peer_logits_fallback_world8(tp8, monkeypatch):
    """A setup failure on one rank keeps the gather on every rank."""
    from vllm.models.minimax_m3.nvidia.specialized_decode import peer_logits as PL

    rank = tp8.rank_in_group
    if rank == 3:

        def fail(self):
            raise RuntimeError("injected compile failure on rank 3")

        monkeypatch.setattr(PL.PeerShards, "compile_barrier", fail)
    head, proc = _fake_lm_head(WORLD * 512, 256, rank)
    peer = PL.PeerPushedLogits(head, proc, max_rows=8, name="tp8_fallback")
    assert peer.warm_up() is False
    assert peer.disabled
    h = torch.zeros(8, 256, dtype=torch.bfloat16, device="cuda")
    assert peer(h) is None
    tp8.barrier()


@pytest.mark.parametrize("multicast", [False, True], ids=["unicast", "multicast"])
def test_front_world8(tp8, multicast):
    """The kernel front on 8 ranks (two trays: symmetric memory), each pushing
    its own partial: every rank's boundary is the rank-order sum, bit for
    bit and the same on every rank; the heads match the stock epilogue op.
    Unicast is the default push at TP8; multicast is the opt-in mode."""
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels import (
        _comm,
        _exchange,
    )
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels.front import (
        QkvFrontStage,
    )

    rank = tp8.rank_in_group
    t = _comm.make_transport(
        "auto",
        group=tp8.device_group,
        cpu_group=tp8.cpu_group,
        rank=rank,
        world=WORLD,
        capacity=4 * _exchange.exchange_words(WORLD, 8) + 4096,
    )
    if multicast and not t.multicast_ptr:
        t.close()
        pytest.skip(f"the {t.kind} transport has no multicast address")
    assert _exchange.multicast_policy(WORLD, 8, True, opted_in=False) is False
    ws = _exchange.push_workspace(t, 8, "front", multicast=multicast)
    assert ws.ndst == (1 if multicast else WORLD)
    geom = RankGeometry.for_tp(WORLD)
    stage = QkvFrontStage(
        transport=t,
        nq=geom.num_heads,
        nkv=geom.num_kv_heads,
        niq=geom.num_idx_heads,
        rot=FRONT_ROT,
        block_size=FRONT_PAGE,
        prepushed=False,
        max_rows=8,
        eps=FRONT_EPS,
        head_eps=FRONT_EPS,
        q_scale=FRONT_Q_SCALE,
        with_step_meta=False,
        workspace=ws,
    )
    for step, rows in enumerate((8, 1, 5, 8)):
        c = _front_case(geom, rows, WORLD, seed=7000 + 10 * step + rows)
        out = _front_buffers(c)
        _front_call(stage, c, out, c["partials"][rank])
        shares = _front_check(c, out)
        mids = [torch.empty_like(out["out_residual"]) for _ in range(WORLD)]
        torch.distributed.all_gather(mids, out["out_residual"], group=tp8.device_group)
        assert all(torch.equal(m, mids[0]) for m in mids)
        if rank == 0:
            mode = "multicast" if multicast else "unicast"
            print(f"world8 {mode} rows {rows}: {shares}")
    torch.accelerator.synchronize()
    t.barrier()


@pytest.mark.parametrize("rows", [1, 8])
def test_o_proj_post_world8(tp8, rows):
    """The o_proj + post pair across the two trays (8 ranks, symmetric
    memory, unicast pushes), three calls: every rank's post output is the
    one-GPU emulation's, bit for bit."""
    from vllm.models.minimax_m3.nvidia.specialized_decode.kernels import _comm

    rank = tp8.rank_in_group
    c = _pair_case(rows, seed=4200 + rows)
    want = _pair_fake_world(c, steps=3)
    torch.accelerator.synchronize()
    t = _comm.make_transport(
        "auto",
        group=tp8.device_group,
        cpu_group=tp8.cpu_group,
        rank=rank,
        world=WORLD,
        capacity=16 << 20,
    )
    slot, post, o, residual = _pair_rank(c, t, rank, layer=rows)
    torch.accelerator.synchronize()
    t.barrier()
    for step in range(3):
        o()
        post(residual)
        torch.accelerator.synchronize()
        got = _post_snapshot(post.out, rows)
        for name, v in got.items():
            assert torch.equal(v, want[step][name]), f"step {step} {name}"
    t.barrier()
