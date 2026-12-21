# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DCP pair exchange with inline SM peer swaps (K31_PAIR_SM_SWAP), on the 4
GPUs of one host.

1. Bitwise: the staged exchange with SM peer swaps rewrites the cache exactly
   like the NCCL exchange inline, for one chunk, several chunks and a last
   unit without a partner, at the served geometry (24 DSA layers, 4096-row
   blocks, 4 units per round).
2. Repeated rounds keep the per-partner counters in step (many exchanges in a
   row, no host sync between them).
3. CUPTI on rank 0 (serialized kernels, then a device sync at profiler stop)
   does not hang the inline exchange: every wait depends only on the
   partner's kernels of the same round.
"""

import importlib.util
import os

import pytest
import torch

from vllm.triton_utils import HAS_TRITON

NUM_RANKS = 4

pytestmark = pytest.mark.skipif(
    not HAS_TRITON
    or not torch.cuda.is_available()
    or torch.accelerator.device_count() < NUM_RANKS,
    reason=f"needs {NUM_RANKS} GPUs and Triton",
)


def _bench_module():
    import vllm

    root = os.path.dirname(os.path.dirname(vllm.__file__))
    path = os.path.join(root, "benchmarks/kernels/benchmark_nixl_dcp_pair_exchange.py")
    spec = importlib.util.spec_from_file_location("pair_bench", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_sm_peer_swap_is_exact_and_does_not_hang(tmp_path, monkeypatch):
    import torch.multiprocessing as mp

    monkeypatch.setenv("K31_PAIR_SM_SWAP", "1")
    mp.spawn(
        _worker,
        args=(f"file://{tmp_path / 'init'}",),
        nprocs=NUM_RANKS,
        join=True,
    )


def _worker(rank: int, init_method: str) -> None:
    import torch.distributed as dist

    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
        dcp_pair_exchange as dpe,
    )

    os.environ["K31_PAIR_SM_SWAP"] = "1"
    torch.accelerator.set_device_index(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group(
        "gloo", init_method=init_method, rank=rank, world_size=NUM_RANKS
    )
    try:
        comm = PyNcclCommunicator(dist.group.WORLD, device=dev)
        bench = _bench_module()
        block_size, chunk = 4096, 4
        counts = (1, 3, 7, 18)
        buf, table = bench.k31_cache(24, 0, block_size, max(counts) + 2)
        gen = torch.Generator(device=dev).manual_seed(4321 + rank)
        orig = torch.randint(
            0, 256, buf.shape, dtype=torch.uint8, device=dev, generator=gen
        )

        def staged():
            strides = dpe.all_exchange_strides(NUM_RANKS)
            first = dpe.DcpPairExchanger(
                table,
                dpe.pair_layout(rank, NUM_RANKS, strides[0], block_size, 1),
                dev,
                chunk_units=chunk,
                communicator=comm,
            )
            stages = {strides[0]: first}
            for s in strides[1:]:
                stages[s] = first.for_layout(
                    dpe.pair_layout(rank, NUM_RANKS, s, block_size, 1)
                )
            return dpe.DcpStagedExchanger(stages, NUM_RANKS)

        def units_of(n):
            units = [dpe.PairUnit(0, b + 1, True, NUM_RANKS, 1) for b in range(n)]
            if n > 1:
                units[-1] = dpe.PairUnit(0, n, False, NUM_RANKS - 1, 1)
            return units

        nccl = staged()
        sm = staged()
        swap = dpe.build_sm_peer_swap(sm, dist.group.WORLD)
        assert swap is not None
        assert isinstance(sm.first._communicator, dpe.SmPeerSwap)

        # 1. Bitwise vs the NCCL exchange inline.
        for n in counts:
            buf.copy_(orig)
            nccl.exchange(units_of(n))
            torch.accelerator.synchronize()
            want = buf.clone()
            buf.copy_(orig)
            sm.exchange(units_of(n))
            torch.accelerator.synchronize()
            assert not torch.equal(want, orig), f"units {n}: nothing exchanged"
            assert torch.equal(buf, want), f"rank {rank} units {n}: not bitwise"
        dist.barrier()

        # 2. Many exchanges back to back, then one check.
        buf.copy_(orig)
        for _ in range(6):
            nccl.exchange(units_of(7))
        torch.accelerator.synchronize()
        want = buf.clone()
        buf.copy_(orig)
        for _ in range(6):
            sm.exchange(units_of(7))
        torch.accelerator.synchronize()
        assert torch.equal(buf, want), f"rank {rank}: back-to-back not bitwise"
        dist.barrier()

        # 3. Rank 0 under CUPTI (serialized kernels, device sync at stop).
        from torch.profiler import ProfilerActivity, profile

        buf.copy_(orig)
        nccl.exchange(units_of(7))
        torch.accelerator.synchronize()
        want7 = buf.clone()
        for it in range(3):
            buf.copy_(orig)
            torch.accelerator.synchronize()
            dist.barrier()
            if rank == 0:
                with profile(activities=[ProfilerActivity.CUDA]):
                    torch.cuda._sleep(20_000_000)
                    sm.exchange(units_of(7))
            else:
                sm.exchange(units_of(7))
            torch.accelerator.synchronize()
            assert torch.equal(buf, want7), f"rank {rank} profiled {it}: not bitwise"
        dist.barrier()
    finally:
        dist.destroy_process_group()
