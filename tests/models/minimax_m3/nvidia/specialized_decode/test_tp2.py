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
TP2_KERNELS: dict[tuple[str, str], int] = {}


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
