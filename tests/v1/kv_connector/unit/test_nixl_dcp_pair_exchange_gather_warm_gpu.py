# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SM peer gather compiles every kernel variant at build time
(SmPeerGather.check_round_trip + _warm_chunks), so no served exchange compiles
on the host in a step. With a COLD Triton cache (served servers start cold),
the first exchange of every case (1 / 3 / 5 / 9 units at P DCP 4 and 2, and a
mixed exchange) must launch within HOST_MS of the same case repeated, and the
results stay bitwise equal to the staged NCCL exchange. Before the fix the
first exchange of more than chunk_units units compiled the middle sync variant
(signal consumed and packed) in the step.
"""

import importlib.util
import os
import time

import pytest
import torch

from vllm.triton_utils import HAS_TRITON

NUM_RANKS = 4
HOST_MS = 10.0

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


def test_gather_first_calls_do_not_compile(tmp_path, monkeypatch):
    import torch.multiprocessing as mp

    monkeypatch.setenv("K31_PAIR_SM_GATHER", "1")
    cache = tmp_path / "triton-cache"
    cache.mkdir()
    monkeypatch.setenv("TRITON_CACHE_DIR", str(cache))
    mp.spawn(
        _worker,
        args=(f"file://{tmp_path / 'init'}", str(cache)),
        nprocs=NUM_RANKS,
        join=True,
    )


def _worker(rank: int, init_method: str, cache: str) -> None:
    import torch.distributed as dist

    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl import (
        dcp_pair_exchange as dpe,
    )

    os.environ["K31_PAIR_SM_GATHER"] = "1"
    os.environ["TRITON_CACHE_DIR"] = cache
    torch.accelerator.set_device_index(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group(
        "gloo", init_method=init_method, rank=rank, world_size=NUM_RANKS
    )
    try:
        comm = PyNcclCommunicator(dist.group.WORLD, device=dev)
        bench = _bench_module()
        block_size, chunk = 4096, 4
        buf, table = bench.k31_cache(24, 0, block_size, 26)
        gen = torch.Generator(device=dev).manual_seed(777 + rank)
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
            return [dpe.PairUnit(0, b, s > 1, s, 1) for b, s in zip(blocks, sources)]

        def ratio2(blocks, partner):
            return [dpe.PairUnit(0, b, p) for b, p in zip(blocks, partner)]

        cases = [
            ratio4([3], [4]),
            ratio4([1, 2, 3], [4, 4, 3]),
            ratio4(range(4, 9), [4, 1, 4, 2, 4]),
            ratio4(range(1, 10), [4] * 8 + [2]),
            ratio2([11], [True]),
            ratio2(range(11, 14), [True, False, True]),
            ratio2(range(11, 16), [True, True, False, True, True]),
            ratio2(range(11, 20), [True] * 8 + [False]),
            ratio4(range(1, 6), [4] * 5) + ratio2(range(10, 16), [True] * 5 + [False]),
        ]
        nccl, ex = staged(), staged()
        assert dpe.build_sm_peer_gather(ex, dist.group.WORLD) is not None
        torch.accelerator.synchronize()

        def run(exchanger, timed):
            buf.copy_(orig)
            torch.accelerator.synchronize()
            host, outs = [], []
            for units in cases:
                dist.barrier()  # served ranks reach the exchange in lockstep
                t0 = time.perf_counter()
                exchanger.exchange(units)
                host.append((time.perf_counter() - t0) * 1e3)
                torch.accelerator.synchronize()
                outs.append(buf.clone())
                buf.copy_(orig)
            return host, outs

        _, want = run(nccl, False)
        first, got1 = run(ex, True)  # first call of every case (cold cache)
        again, got2 = run(ex, True)
        for i, (w, a, b) in enumerate(zip(want, got1, got2)):
            assert torch.equal(a, w), f"rank {rank} case {i}: first call not bitwise"
            assert torch.equal(b, w), f"rank {rank} case {i}: repeat not bitwise"
        excess = [round(f - a, 2) for f, a in zip(first, again)]
        print(
            f"rank {rank} host ms first {[round(x, 2) for x in first]} "
            f"repeat {[round(x, 2) for x in again]}",
            flush=True,
        )
        assert max(excess) < HOST_MS, (
            f"rank {rank}: first-call host excess (ms) per case {excess} "
            f">= {HOST_MS}: a kernel variant compiled in the step"
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()
