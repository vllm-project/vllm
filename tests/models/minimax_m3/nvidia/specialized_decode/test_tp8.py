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
    ("index_score", ""): 64,
    ("page_topk", ""): 64,
    ("sparse_decode", ""): 64,
    ("allreduce_norm", ""): 8,  # behind the o_proj pair only (still TP4 there)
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
    assert SUPPORTED_TP_SIZES == (4, 8)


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
