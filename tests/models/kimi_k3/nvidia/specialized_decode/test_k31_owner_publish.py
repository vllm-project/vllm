# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run under torchrun on 2, 4 or 8 GB300s in the same NVLink domain."""

import os

import pytest
import torch
import torch.distributed as dist


@pytest.mark.skipif(
    int(os.getenv("WORLD_SIZE", "1")) not in (2, 4, 8),
    reason="distributed NVLink test",
)
def test_owner_publish():
    import torch.distributed._symmetric_memory as symm

    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.host import (
        stream,
        to_cute,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.moe.front import (
        WIDTH,
        compile_publish,
    )
    from vllm.models.kimi_k3.nvidia.specialized_decode.symm import (
        multicast_rendezvous,
    )

    dev = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.accelerator.set_device_index(dev.index)
    if torch.cuda.get_device_capability(dev) != (10, 3):
        pytest.skip("requires GB300")
    import cutlass as c

    dist.init_process_group("nccl", device_id=dev)
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        opts = dict(device=dev, dtype=torch.bfloat16)
        buf = symm.empty(64 * WIDTH, **opts).view(1, 64, WIDTH)
        handle, mc = multicast_rendezvous(buf, dist.group.WORLD, "MoE front")
        if not mc:
            pytest.skip("multicast unavailable")
        rng = torch.Generator(device=dev).manual_seed(193 + rank)
        weights = torch.empty((560, 7168), **opts).normal_(0, 0.02, generator=rng)
        for rows in (6, 12, 30):
            x = torch.empty((rows, 7168), **opts)
            unused = torch.empty((rows, 896), device=dev, dtype=torch.float32)
            kernels = [
                compile_publish(
                    560,
                    112,
                    112,
                    rows,
                    dev.index,
                    16,
                    (5, 2, 2 if direct and rows == 12 else 0, 16, 2),
                    direct_owner=direct,
                )
                for direct in (False, True)
            ]

            def run(kernel, x, unused):
                buf.fill_(float("nan"))
                torch.accelerator.synchronize()
                dist.barrier()
                # Each process supplies a disjoint subset of the eight shards.
                for shard in range(rank, 8, world):
                    kernel(
                        to_cute(x),
                        to_cute(weights),
                        to_cute(buf),
                        c.Int64(mc),
                        c.Int32(shard * 112),
                        c.Int32(shard * 448),
                        to_cute(unused),
                        stream(dev),
                    )
                torch.accelerator.synchronize()
                dist.barrier()
                return buf.clone()

            for scale in (0, 0.125, 1.0):
                x.normal_(0, scale, generator=rng)
                ref, got = (run(kernel, x, unused) for kernel in kernels)
                assert torch.equal(ref.view(torch.int16), got.view(torch.int16))
                assert torch.isfinite(got[:, :rows, :3584]).all()
                assert torch.isfinite(got[:, :rows, 3584:].view(torch.float32)).all()
                assert torch.isnan(got[:, rows:]).all()
        del handle
    finally:
        dist.destroy_process_group()
