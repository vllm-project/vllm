# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the gfx1201 tiny-message PCIe peer all-reduce."""

import multiprocessing as mp
import os
import time

import pytest
import torch
import torch.distributed as dist

from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port

WORLD_SIZE = 2
MAX_ELEMS = 4096
NUM_ROUNDS = 300
GRAPH_ROUNDS = 10


def _gfx1201_available() -> bool:
    if not current_platform.is_rocm() or not torch.cuda.is_available():
        return False
    try:
        if torch.accelerator.device_count() < WORLD_SIZE:
            return False
        arch = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
        return "gfx1201" in str(arch)
    except Exception:  # noqa: BLE001
        return False


pytestmark = pytest.mark.skipif(
    not _gfx1201_available(),
    reason="needs two gfx1201 (RDNA4) GPUs",
)


def _worker(rank: int, port: int) -> None:
    os.environ["VLLM_ROCM_USE_PCIE_SMALL_AR"] = "1"
    if not dist.is_initialized():
        dist.init_process_group(
            backend="gloo",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank,
            world_size=WORLD_SIZE,
        )

    from vllm.distributed.device_communicators.rocm_pcie_small_ar import (
        RocmPcieSmallAllReduce,
    )

    device = torch.device(f"cuda:{rank}")
    torch.accelerator.set_device_index(device.index)
    comm = None
    try:
        comm = RocmPcieSmallAllReduce(group=dist.GroupMember.WORLD, device=device)
        assert not comm.disabled

        # Shape and dtype gates: only tiny contiguous bf16 is accepted.
        tiny = torch.ones((2, 2048), dtype=torch.bfloat16, device=device)
        assert comm.should_use(tiny)
        assert comm.should_use(
            torch.ones((1, 2048), dtype=torch.bfloat16, device=device)
        )
        assert not comm.should_use(
            torch.ones((8, 2048), dtype=torch.bfloat16, device=device)
        )
        assert not comm.should_use(
            torch.ones((2, 2048), dtype=torch.float16, device=device)
        )
        noncontig = torch.ones((2, 2048), dtype=torch.bfloat16, device=device).t()
        assert not comm.should_use(noncontig)

        # First-launch regression: construction runs one warmup launch, so the
        # first real all-reduce after opening the IPC mapping must be exact on
        # both ranks (without the warmup one rank can read zeros).
        inp = torch.full(
            (2, 2048), float(rank + 1), dtype=torch.bfloat16, device=device
        )
        out = comm.all_reduce(inp)
        torch.accelerator.synchronize()
        expected = torch.full_like(inp, 3.0)
        assert torch.equal(out, expected), (
            f"rank {rank} first all-reduce mismatch: "
            f"min={out.min().item()} max={out.max().item()}"
        )

        # Run-ahead and epoch wrap: one rank starts 50 ms later and both run
        # 300 consecutive calls. Every call must return the exact sum.
        if rank == 1:
            time.sleep(0.05)
        for i in range(NUM_ROUNDS):
            v0 = float(i % 7 + 1)
            v1 = float(2 * (i % 5 + 1))
            inp.fill_(v0 if rank == 0 else v1)
            out = comm.all_reduce(inp)
            got = out[0, 0].item()
            assert got == v0 + v1, (
                f"rank {rank} iter {i}: got {got}, expected {v0 + v1}"
            )

        # HIP graph replay: the device-side epoch must advance on every replay.
        inp = torch.ones((2, 2048), dtype=torch.bfloat16, device=device)
        torch.accelerator.synchronize()
        dist.barrier()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_out = comm.all_reduce(inp)
        torch.accelerator.synchronize()
        dist.barrier()
        for v in range(GRAPH_ROUNDS):
            inp.fill_(float(v))
            torch.accelerator.synchronize()
            dist.barrier()
            graph.replay()
            torch.accelerator.synchronize()
            dist.barrier()
            assert torch.equal(
                graph_out, torch.full_like(graph_out, float(WORLD_SIZE * v))
            ), f"rank {rank} graph round {v} mismatch"
    finally:
        if comm is not None:
            comm.destroy()
        if dist.is_initialized():
            dist.destroy_process_group()


def test_rocm_pcie_small_ar_first_launch_race_and_graph() -> None:
    ctx = mp.get_context("spawn")
    port = get_open_port()
    procs = [
        ctx.Process(target=_worker, args=(rank, port)) for rank in range(WORLD_SIZE)
    ]
    for proc in procs:
        proc.start()
    for proc in procs:
        proc.join(timeout=120)
        assert proc.exitcode == 0, f"worker exited with code {proc.exitcode}"


def test_rocm_pcie_small_ar_shape_gate_without_init() -> None:
    from vllm.distributed.device_communicators.rocm_pcie_small_ar import (
        RocmPcieSmallAllReduce,
    )

    comm = RocmPcieSmallAllReduce.__new__(RocmPcieSmallAllReduce)
    comm.disabled = False
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU tensor")
    device = torch.device("cuda:0")
    tiny = torch.ones((2, 2048), dtype=torch.bfloat16, device=device)
    assert comm.should_use(tiny)
    assert not comm.should_use(
        torch.ones((2, 2048), dtype=torch.float16, device=device)
    )
    assert not comm.should_use(
        torch.ones((8, 2048), dtype=torch.bfloat16, device=device)
    )
    assert not comm.should_use(
        torch.ones((2, 2048), dtype=torch.bfloat16, device=device).t()
    )
    comm.disabled = True
    assert not comm.should_use(tiny)
