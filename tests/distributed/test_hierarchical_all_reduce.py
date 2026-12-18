# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The two-level all-reduce for TP groups spread over CPU sockets without
xGMI (`HierarchicalAllReduce`): which layouts take it, and its results against
a flat all-reduce, eager and in a CUDA graph."""

import pytest
import torch

from vllm.distributed.device_communicators.hierarchical_all_reduce import (
    HierarchicalAllReduce,
    socket_groups,
)


@pytest.mark.parametrize(
    "sockets, layout",
    [
        ([0, 0, 0, 0, 1, 1, 1, 1], [[0, 1, 2, 3], [4, 5, 6, 7]]),
        ([1, 1, 0, 0], [[0, 1], [2, 3]]),
        ([0, 1, 0, 1, 0, 1, 0, 1], [[0, 2, 4, 6], [1, 3, 5, 7]]),
        ([0, 0, 1, 1, 2, 2], [[0, 1], [2, 3], [4, 5]]),
        # one socket, uneven sockets, one GPU per socket, unknown socket
        ([0] * 8, None),
        ([0, 0, 0, 1, 1, 1, 1, 1], None),
        ([0, 1, 2, 3], None),
        ([0, 0, None, 1], None),
    ],
)
def test_socket_groups(sockets, layout):
    assert socket_groups(sockets) == layout


def _worker(rank, world_size, port):
    import torch.distributed as dist

    torch.accelerator.set_device_index(rank)
    dist.init_process_group(
        "nccl",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    # Two sockets of world_size / 2 GPUs, whatever the host's topology.
    half = world_size // 2
    layout = [list(range(half)), list(range(half, world_size))]
    comm = HierarchicalAllReduce(
        dist.new_group(backend="gloo"), torch.device("cuda", rank), layout, 1
    )
    assert not comm.disabled

    def check(x, out):
        ref = x.float()
        dist.all_reduce(ref)
        torch.testing.assert_close(out.float(), ref, atol=0.1, rtol=0.03)
        # Every rank ends with the same values.
        outs = [torch.empty_like(out) for _ in range(world_size)]
        dist.all_gather(outs, out)
        assert all(torch.equal(o, outs[0]) for o in outs)

    gen = torch.Generator(device="cuda").manual_seed(rank)
    for rows in (1, 56, 2048):
        x = torch.randn(rows, 8192, generator=gen, device="cuda").bfloat16()
        assert comm.should_use(x)
        check(x, comm.all_reduce(x))

    x = torch.randn(64, 8192, generator=gen, device="cuda").bfloat16()
    torch.accelerator.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = comm.all_reduce(x)
    for _ in range(3):
        x.copy_(torch.randn(x.shape, generator=gen, device="cuda"))
        graph.replay()
        check(x, captured)
    graph.reset()

    comm.destroy()
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [4, 8])
def test_matches_flat_all_reduce(world_size):
    from torch.multiprocessing import spawn

    from vllm.utils.network_utils import get_open_port

    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"Requires {world_size} GPUs")
    spawn(_worker, args=(world_size, get_open_port()), nprocs=world_size)
