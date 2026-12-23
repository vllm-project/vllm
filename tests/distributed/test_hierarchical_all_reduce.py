# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The two-level all-reduce for TP groups spread over CPU sockets without
xGMI (`HierarchicalAllReduce`): which hosts and layouts take it, where the TP
all-reduce dispatches to it, and its results against a flat all-reduce, eager
and in a CUDA graph."""

from unittest.mock import Mock

import pytest
import torch

from vllm.distributed.device_communicators import cuda_communicator
from vllm.distributed.device_communicators.hierarchical_all_reduce import (
    HierarchicalAllReduce,
    pcie_socket_layout,
    socket_groups,
)
from vllm.platforms import current_platform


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


@pytest.mark.skipif(not current_platform.is_rocm(), reason="amdsmi topology")
@pytest.mark.parametrize(
    "link, expected",
    [
        ({"hops": 2, "type": 1}, True),  # PCIe (MI350P)
        ({"hops": 1, "type": 2}, False),  # xGMI (MI300X, MI355X)
        (None, False),  # the query fails: stay off
    ],
)
def test_pcie_links_only(monkeypatch, link, expected):
    from vllm.platforms import rocm

    class QueryError(Exception):
        pass

    def link_type(a, b):
        if link is None:
            raise QueryError
        return link

    for name, value in {
        "amdsmi_init": lambda: None,
        "amdsmi_shut_down": lambda: None,
        "amdsmi_get_processor_handles": lambda: list(range(4)),
        "amdsmi_topo_get_link_type": link_type,
        "AmdSmiException": QueryError,
    }.items():
        monkeypatch.setattr(rocm, name, value)
    assert rocm.pcie_links_only([0, 1, 2, 3]) is expected

    def failing_init():
        raise QueryError

    monkeypatch.setattr(rocm, "amdsmi_init", failing_init)
    assert rocm.pcie_links_only([0, 1, 2, 3]) is False


def _query_fails_on_one_rank_worker(rank, world_size, port):
    from unittest.mock import patch

    import torch.distributed as dist

    from vllm.distributed.device_communicators import hierarchical_all_reduce
    from vllm.platforms import rocm

    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    with (
        patch.object(rocm, "on_gfx950", lambda: True),
        patch.object(rocm, "pcie_links_only", lambda ids: rank != world_size - 1),
        patch.object(hierarchical_all_reduce, "gpu_socket", lambda d: rank // 2),
        patch.object(
            type(current_platform),
            "visible_device_id_to_physical_device_id",
            lambda *args: rank,
        ),
    ):
        layout = pcie_socket_layout(dist.group.WORLD, torch.device("cuda", rank))
    assert layout is None
    dist.destroy_process_group()


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm only")
def test_ranks_agree_when_the_link_query_fails_on_one():
    from torch.multiprocessing import spawn

    from vllm.utils.network_utils import get_open_port

    spawn(_query_fails_on_one_rank_worker, args=(4, get_open_port()), nprocs=4)


@pytest.mark.parametrize("use_hier", [True, False])
def test_dispatch(monkeypatch, use_hier):
    """In its window the TP all-reduce takes the hierarchical path, ahead of
    the AITER custom all-reduce; outside it, the next backend as before."""
    communicator = cuda_communicator.CudaCommunicator.__new__(
        cuda_communicator.CudaCommunicator
    )
    communicator.pynccl_comm = Mock(world_size=8)
    communicator.fi_ar_comm = None
    communicator.qr_comm = None
    communicator.hier_ar_comm = Mock()
    communicator.hier_ar_comm.should_use.return_value = use_hier
    communicator.fi_pcie_ipc_ar_comm = None
    communicator.use_aiter_allreduce = True
    communicator.aiter_ar_comm = Mock(disabled=False)
    communicator.aiter_ar_comm.should_custom_ar.return_value = True
    monkeypatch.setattr(
        cuda_communicator, "should_nccl_symm_mem_allreduce", lambda *_: False
    )

    out = communicator.all_reduce(object())

    if use_hier:
        assert out is communicator.hier_ar_comm.all_reduce.return_value
        communicator.aiter_ar_comm.custom_all_reduce.assert_not_called()
    else:
        assert out is communicator.aiter_ar_comm.custom_all_reduce.return_value
        communicator.hier_ar_comm.all_reduce.assert_not_called()


def _layout_worker(rank, world_size, port):
    import torch.distributed as dist

    from vllm.platforms.rocm import on_gfx950

    torch.accelerator.set_device_index(rank)
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    layout = pcie_socket_layout(dist.group.WORLD, torch.device("cuda", rank))
    physical_ids = [
        current_platform.visible_device_id_to_physical_device_id(i)
        for i in range(world_size)
    ]
    if not on_gfx950() or current_platform.is_fully_connected(physical_ids):
        # Every GPU but MI350P (other archs, xGMI MI355X) keeps the flat path.
        assert layout is None
    elif world_size == 8:
        # All 8 GPUs of an MI350P host span both sockets.
        assert layout is not None
        assert sorted(r for ranks in layout for r in ranks) == list(range(world_size))
    dist.destroy_process_group()


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm only")
@pytest.mark.parametrize("world_size", [4, 8])
def test_layout_on_this_host(world_size):
    from torch.multiprocessing import spawn

    from vllm.utils.network_utils import get_open_port

    if torch.accelerator.device_count() < world_size:
        pytest.skip(f"Requires {world_size} GPUs")
    spawn(_layout_worker, args=(world_size, get_open_port()), nprocs=world_size)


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
    min_rows, max_rows, row_bytes = 1, 2048, 8192 * 2
    comm = HierarchicalAllReduce(
        dist.new_group(backend="gloo"),
        torch.device("cuda", rank),
        layout,
        min_bytes=min_rows * row_bytes,
        max_bytes=max_rows * row_bytes,
    )
    assert not comm.disabled
    # Both size limits are inclusive.
    for size, used in ((4096, False), (8192, True), (max_rows * 8192, True)):
        assert comm.should_use(torch.empty(size, dtype=torch.bfloat16)) is used
    over = torch.empty((max_rows + 1) * 8192, dtype=torch.bfloat16)
    assert not comm.should_use(over)

    def check(x, out):
        ref = x.float()
        dist.all_reduce(ref)
        torch.testing.assert_close(out.float(), ref, atol=0.1, rtol=0.03)
        # Every rank ends with the same values.
        outs = [torch.empty_like(out) for _ in range(world_size)]
        dist.all_gather(outs, out)
        assert all(torch.equal(o, outs[0]) for o in outs)

    gen = torch.Generator(device="cuda").manual_seed(rank)
    for rows in (min_rows, 56, max_rows):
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

    # Sleep mode releases and restores both communicators.
    comm.suspend()
    comm.resume()
    x = torch.randn(56, 8192, generator=gen, device="cuda").bfloat16()
    check(x, comm.all_reduce(x))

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
