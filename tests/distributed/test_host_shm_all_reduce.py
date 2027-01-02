# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.distributed.device_communicators.host_shm_all_reduce import (
    HostShmAllreduce,
)
from vllm.platforms import current_platform


def _worker(rank: int, world_size: int, master_port: int) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(master_port)
    torch.cuda.set_device(rank)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    group = dist.group.WORLD

    comm = HostShmAllreduce(group=group, device=f"cuda:{rank}")
    assert not comm.disabled, "HostShmAllreduce should initialize cleanly on ROCm"

    try:
        torch.manual_seed(42 + rank)
        cases = [
            (torch.bfloat16, 1024),   # 2 KB (SmallBank)
            (torch.bfloat16, 2048),   # 4 KB (SmallBank)
            (torch.bfloat16, 2051),   # non-aligned tail (SmallBank)
            (torch.float16, 8192),    # 16 KB (SmallBank)
            (torch.bfloat16, 32768),  # 64 KB (LargeBank)
            (torch.float32, 65536),   # 256 KB (LargeBank)
            (torch.float16, 131069),  # non-aligned tail (LargeBank)
        ]
        for dt, ne in cases:
            x = torch.randn((ne,), device=f"cuda:{rank}", dtype=dt)
            assert comm.should_host_shm_ar(x)
            out = comm.host_shm_all_reduce(x)
            torch.cuda.synchronize()

            ref_cpu = x.detach().cpu().float()
            dist.all_reduce(ref_cpu, group=group)
            ref = ref_cpu.to(dtype=dt)
            assert torch.allclose(out.cpu(), ref, atol=2e-2, rtol=2e-2)

            gathered = [torch.empty_like(out.cpu()) for _ in range(world_size)]
            dist.all_gather(gathered, out.cpu(), group=group)
            assert all(torch.equal(gathered[0], g) for g in gathered[1:])

        # Oversized tensor (> 256 KB) must be rejected cleanly.
        big = torch.empty((200000,), device=f"cuda:{rank}", dtype=torch.bfloat16)
        assert not comm.should_host_shm_ar(big)

        # Mixed-size HIP Graph capture + 50 replays without register_graph_buffers.
        xs = torch.randn((2048,), device=f"cuda:{rank}", dtype=torch.bfloat16)
        xl = torch.randn((32768,), device=f"cuda:{rank}", dtype=torch.bfloat16)
        s_cap = torch.cuda.Stream()
        dist.barrier(group=group)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, stream=s_cap):
            ys = comm.host_shm_all_reduce(xs)
            yl = comm.host_shm_all_reduce(xl)
        torch.cuda.synchronize()

        for it in range(50):
            nxs = torch.randn_like(xs) * 0.25
            nxl = torch.randn_like(xl) * 0.25
            xs.copy_(nxs)
            xl.copy_(nxl)
            torch.cuda.synchronize()
            dist.barrier(group=group)
            g.replay()
            torch.cuda.synchronize()
            if it == 49:
                rs = nxs.cpu().float()
                rl = nxl.cpu().float()
                dist.all_reduce(rs, group=group)
                dist.all_reduce(rl, group=group)
                assert torch.allclose(ys.cpu(), rs.to(torch.bfloat16), atol=2e-2, rtol=2e-2)
                assert torch.allclose(yl.cpu(), rl.to(torch.bfloat16), atol=2e-2, rtol=2e-2)
    finally:
        comm.close()
        dist.destroy_process_group()


@pytest.mark.skipif(
    not current_platform.is_rocm() or torch.cuda.device_count() < 2,
    reason="Requires >= 2 ROCm GPUs",
)
def test_rocm_host_shm_all_reduce_tp2():
    mp.spawn(_worker, args=(2, 29547), nprocs=2, join=True)
