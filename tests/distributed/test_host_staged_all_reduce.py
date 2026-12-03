# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The host-staged all-reduce returns the fp32 sum of all ranks, rounded once,
with the same bits on every rank and on every repeated call.

The backend disables itself when a GPU has peer access to another one, so this
runs on nodes without peer access (such as the L4 CI nodes) and is skipped
elsewhere. Ranks beyond the GPU count share a device: the path only uses
host-device copies, so it needs no device of its own per rank.
"""

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.utils.network_utils import get_open_port


def _no_peer_access() -> bool:
    n = torch.accelerator.device_count()
    return not any(
        torch.cuda.can_device_access_peer(i, j)
        for i in range(n)
        for j in range(n)
        if i != j
    )


def _input(rank: int, numel: int, dtype: torch.dtype) -> torch.Tensor:
    gen = torch.Generator().manual_seed(rank)
    return torch.randn(numel, generator=gen).to(dtype)


def _worker(rank: int, world: int, port: int, dtype: torch.dtype) -> None:
    from vllm.distributed.device_communicators.host_staged_all_reduce import (
        HostStagedAllReduce,
    )

    device = torch.device("cuda", rank % torch.accelerator.device_count())
    torch.accelerator.set_device_index(device)
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world
    )
    comm = HostStagedAllReduce(
        dist.group.WORLD, device, min_world_size=2, min_bytes=4096
    )
    assert not comm.disabled
    try:
        first: dict[int, torch.Tensor] = {}
        # Each size runs twice, so the second call reuses the slots.
        for numel in (world * 2**10, world * 2**18, world * 2**20) * 2:
            x = _input(rank, numel, dtype).to(device)
            assert comm.should_use(x)
            expected = torch.stack(
                [_input(j, numel, dtype).float() for j in range(world)]
            ).sum(0)
            out = comm.all_reduce(x).cpu()
            torch.testing.assert_close(out, expected.to(dtype))
            # Every rank holds the same bits, and a repeated call gives them again.
            outs = [torch.empty_like(out) for _ in range(world)]
            dist.all_gather(outs, out)
            assert all(torch.equal(o, out) for o in outs)
            assert torch.equal(first.setdefault(numel, out), out)
        assert not comm.should_use(torch.empty(world * 8, dtype=dtype, device=device))
        assert not comm.should_use(torch.empty(world * 2**18 + 1, device=device))
    finally:
        comm.close()
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_host_staged_all_reduce(world: int, dtype: torch.dtype) -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs a CUDA GPU")
    if not _no_peer_access():
        pytest.skip("GPU peer access available; the backend disables itself")
    mp.spawn(_worker, args=(world, get_open_port(), dtype), nprocs=world, join=True)
