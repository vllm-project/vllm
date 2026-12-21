# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DCP exchange as one inline SM peer gather (K31_PAIR_SM_GATHER), on the 4
GPUs of one host.

1. Bitwise: the gather rewrites the cache exactly like the staged NCCL
   exchange inline, at the served geometry (24 DSA layers, 4096-row blocks,
   4 units per chunk), for one chunk and several, units with 1, 2, 3 and 4
   P blocks (P DCP 1, ratio 4), ratio-2 units (P DCP 2) and both mixed in one
   exchange, with one and with two send buffers.
2. Many exchanges back to back keep the per-stage counters and the buffer
   toggle in step (no host sync between them).
3. CUPTI on rank 0 (serialized kernels, then a device sync at profiler stop)
   does not hang the inline gather.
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


def test_sm_peer_gather_is_exact_and_does_not_hang(tmp_path, monkeypatch):
    import torch.multiprocessing as mp

    monkeypatch.setenv("K31_PAIR_SM_GATHER", "1")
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

    os.environ["K31_PAIR_SM_GATHER"] = "1"
    torch.accelerator.set_device_index(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group(
        "gloo", init_method=init_method, rank=rank, world_size=NUM_RANKS
    )
    try:
        comm = PyNcclCommunicator(dist.group.WORLD, device=dev)
        bench = _bench_module()
        block_size, chunk = 4096, 4
        num_blocks = 26
        buf, table = bench.k31_cache(24, 0, block_size, num_blocks)
        gen = torch.Generator(device=dev).manual_seed(8765 + rank)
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

        def ratio4(blocks, sources):
            return [
                dpe.PairUnit(0, b, s > 1, s, 1) for b, s in zip(blocks, sources)
            ]

        def ratio2(blocks, partner):
            return [dpe.PairUnit(0, b, p) for b, p in zip(blocks, partner)]

        cases = {
            "r4x1": ratio4([3], [4]),
            "r4x3 tail": ratio4([1, 2, 3], [4, 4, 3]),
            "r4x7 sources 1-4": ratio4(range(1, 8), [4, 1, 4, 2, 4, 3, 4]),
            "r4x18": ratio4(range(1, 19), [4] * 17 + [3]),
            "r2x5": ratio2(range(1, 6), [True, True, False, True, True]),
            "mixed": ratio4(range(1, 10), [4] * 8 + [2])
            + ratio2(range(10, 16), [True] * 5 + [False]),
        }

        nccl = staged()
        gathers = {}
        for nb in (1, 2):
            ex = staged()
            g = dpe.build_sm_peer_gather(ex, dist.group.WORLD, num_buffers=nb)
            assert g is not None and ex.gather is g
            gathers[nb] = ex

        # 1. Bitwise vs the staged NCCL exchange inline.
        for name, units in cases.items():
            buf.copy_(orig)
            nccl.exchange(units)
            torch.accelerator.synchronize()
            want = buf.clone()
            assert not torch.equal(want, orig), f"{name}: nothing exchanged"
            for nb, ex in gathers.items():
                buf.copy_(orig)
                ex.exchange(units)
                torch.accelerator.synchronize()
                assert torch.equal(buf, want), (
                    f"rank {rank} {name} buffers {nb}: not bitwise"
                )
        dist.barrier()

        # 2. Back to back (odd chunk counts toggle the two buffers).
        units = cases["r4x18"]
        buf.copy_(orig)
        for _ in range(5):
            nccl.exchange(units)
        torch.accelerator.synchronize()
        want = buf.clone()
        for nb, ex in gathers.items():
            buf.copy_(orig)
            for _ in range(5):
                ex.exchange(units)
            torch.accelerator.synchronize()
            assert torch.equal(buf, want), f"rank {rank} buffers {nb}: back-to-back"
        dist.barrier()

        # 3. Rank 0 under CUPTI (serialized kernels, device sync at stop).
        from torch.profiler import ProfilerActivity, profile

        units = cases["r4x7 sources 1-4"]
        buf.copy_(orig)
        nccl.exchange(units)
        torch.accelerator.synchronize()
        want7 = buf.clone()
        for it in range(3):
            buf.copy_(orig)
            torch.accelerator.synchronize()
            dist.barrier()
            if rank == 0:
                with profile(activities=[ProfilerActivity.CUDA]):
                    torch.cuda._sleep(20_000_000)
                    gathers[2].exchange(units)
            else:
                gathers[2].exchange(units)
            torch.accelerator.synchronize()
            assert torch.equal(buf, want7), f"rank {rank} profiled {it}: not bitwise"
        dist.barrier()
    finally:
        dist.destroy_process_group()
