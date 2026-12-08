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
    ("index_score", ""): 64,
    ("page_topk", ""): 64,
    ("sparse_decode", ""): 64,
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


def _context(tp: int, step_rows=(1, 2, 4, 7, 8, 16, 24, 32, 64)):
    """A `KernelContext` with only the host state the envelope reads."""
    from vllm.models.minimax_m3.nvidia.specialized_decode import kernel_stages as ks

    ctx = object.__new__(ks.KernelContext)
    ctx.arch, ctx.tp, ctx.built = ARCH or "sm_103a", tp, False
    ctx.layers = {3: None}
    ctx.geom = RankGeometry.for_tp(tp)
    ctx.enabled = frozenset(ks.KERNEL_STAGES)
    ctx.config = SimpleNamespace(step_rows=step_rows)
    ctx.ok, ctx.rows_ok = set(), {}
    return ctx


def test_envelope_tp2():
    """At TP2 every stage outside `TP2_KERNELS` is out of its envelope
    (stock), the pair's stages only at powers of two, and the wide variants
    never."""
    ctx = _context(2)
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
