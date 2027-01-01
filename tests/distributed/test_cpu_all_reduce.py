# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for cpu_all_reduce_ (shared memory and gloo, CPU only)."""

import os
import random
import time
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.config.parallel import ParallelConfig
from vllm.distributed.device_communicators import shm_cpu_all_reduce
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.distributed.utils import (
    _gloo_cpu_all_reduce_,
    cpu_all_reduce_,
    stateless_init_torch_distributed_process_group,
)
from vllm.utils.network_utils import get_open_port

pytestmark = pytest.mark.cpu_test


def _make_input(rank: int, world_size: int, step: int) -> torch.Tensor:
    # Same shape as the V2 DP metadata tensor; values differ per rank/step.
    t = torch.zeros(6, world_size, dtype=torch.int32)
    t[:, rank] = torch.arange(6, dtype=torch.int32) * (rank + 1) + step
    return t


def _worker(rank: int, world_size: int, port: int, stateless_port: int):
    dist.init_process_group(
        "gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    coord = GroupCoordinator(
        group_ranks=[list(range(world_size))],
        local_rank=0,
        torch_distributed_backend="gloo",
        use_device_communicator=False,
        group_name="cpu_all_reduce_test",
    )

    # Several steps to exercise tag reuse across consecutive calls.
    gloo_p2p = lambda t: _gloo_cpu_all_reduce_(t, coord.cpu_group)  # noqa: E731
    for step in range(10):
        expected = _make_input(rank, world_size, step)
        dist.all_reduce(expected, group=coord.cpu_group)
        t = _make_input(rank, world_size, step)
        out = (coord.cpu_all_reduce_, gloo_p2p)[step % 2](t)
        assert out is t
        torch.testing.assert_close(t, expected, rtol=0, atol=0)

    # Float sums must be bitwise identical on every rank.
    t = torch.randn(6, world_size, generator=torch.Generator().manual_seed(rank))
    expected = t.clone()
    dist.all_reduce(expected, group=coord.cpu_group)
    coord.cpu_all_reduce_(t)
    torch.testing.assert_close(t, expected)
    gathered = [torch.empty_like(t) for _ in range(world_size)]
    dist.all_gather(gathered, t, group=coord.cpu_group)
    for other in gathered:
        assert torch.equal(other, t)

    # Unregistered (stateless) process group, as used by the engine-core DP
    # group and elastic EP.
    stateless_pg = stateless_init_torch_distributed_process_group(
        "127.0.0.1", stateless_port, rank, world_size, backend="gloo"
    )
    expected = _make_input(rank, world_size, 0)
    dist.all_reduce(expected)
    t = _make_input(rank, world_size, 0)
    cpu_all_reduce_(t, stateless_pg)
    torch.testing.assert_close(t, expected, rtol=0, atol=0)

    # The DP state sync all-gathers per-rank scheduler state in the same reduce.
    has_unfinished, pause_consensus, states = ParallelConfig().sync_dp_state(
        stateless_pg,
        has_unfinished=rank == 0,
        pending_pause=True,
        scheduler_state=[rank + 0.1, -rank / 3],
    )
    assert has_unfinished and pause_consensus
    assert states == [[r + 0.1, -r / 3] for r in range(world_size)]

    # An idle rank that drains must keep stepping until its peers drain too.
    for draining, expected in ((rank == 0, True), (True, False)):
        has_unfinished, _, _ = ParallelConfig().sync_dp_state(
            stateless_pg, has_unfinished=False, pending_pause=False, draining=draining
        )
        assert has_unfinished is expected

    dist.destroy_process_group()


# Non-power-of-two sizes exercise the cross-block exchange.
@pytest.mark.parametrize("world_size", [2, 3, 4, 6, 8, 9, 12])
def test_cpu_all_reduce(world_size: int):
    mp.spawn(
        _worker,
        args=(world_size, get_open_port(), get_open_port()),
        nprocs=world_size,
        join=True,
    )


def _timeout_worker(rank: int, world_size: int, port: int):
    pg = stateless_init_torch_distributed_process_group(
        "127.0.0.1", port, rank, world_size, backend="gloo"
    )
    if rank != 0:
        # Never joins the all-reduce; rank 0's p2p wait must time out
        # well before this peer goes away.
        time.sleep(5)
        return
    t = _make_input(rank, world_size, 0)
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="Timed out"):
        cpu_all_reduce_(t, pg, timeout=timedelta(seconds=1))
    assert time.monotonic() - start < 3


def test_cpu_all_reduce_timeout():
    mp.spawn(_timeout_worker, args=(2, get_open_port()), nprocs=2, join=True)


def _multi_node_worker(rank: int, nodes: list[int], port: int):
    world_size = len(nodes)
    # Simulate several nodes on one host.
    shm_cpu_all_reduce._shm_domain = lambda: nodes[rank] + 1
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size
    )
    group = dist.new_group(list(range(world_size)), backend="gloo")
    rng = random.Random(rank)
    for step in range(100):
        dtype = (torch.int32, torch.int64, torch.float32, torch.float64)[step % 4]
        gen = torch.Generator().manual_seed(step * world_size + rank)
        # Every 10th tensor exceeds the shared-memory slot and uses gloo P2P.
        shape = (2048, 2) if step % 10 == 9 else (7, world_size)
        # Integer values, so float sums are exact in any order.
        t = (torch.randn(shape, generator=gen) * 100).round().to(dtype)
        expected = t.clone()
        dist.all_reduce(expected)
        if rng.random() < 0.2:
            time.sleep(rng.random() * 0.002)  # Past the spin, into the futex.
        cpu_all_reduce_(t, group)
        assert torch.equal(t, expected)
        gathered = [torch.empty_like(t) for _ in range(world_size)]
        dist.all_gather(gathered, t)
        assert all(torch.equal(other, t) for other in gathered)
    dist.destroy_process_group()


@pytest.mark.parametrize(
    "nodes",
    [[0, 0, 0, 0], [0, 1, 0, 1, 1], [0, 1, 2, 2], [0, 1, 2]],
    ids=["one_node", "two_nodes", "lone_ranks", "no_shared_node"],
)
def test_cpu_all_reduce_multi_node(nodes: list[int]):
    mp.spawn(
        _multi_node_worker,
        args=(nodes, get_open_port()),
        nprocs=len(nodes),
        join=True,
    )


def _peer_failure_worker(rank: int, world_size: int, port: int, exit_: bool):
    pg = stateless_init_torch_distributed_process_group(
        "127.0.0.1", port, rank, world_size, backend="gloo"
    )
    cpu_all_reduce_(_make_input(rank, world_size, 0), pg)
    if rank != 0:
        if exit_:
            os._exit(0)
        time.sleep(5)
        return
    timeout = None if exit_ else timedelta(seconds=1)
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="exited" if exit_ else "Timed out"):
        cpu_all_reduce_(_make_input(rank, world_size, 1), pg, timeout=timeout)
    assert time.monotonic() - start < 3


@pytest.mark.parametrize("exit_", [True, False], ids=["peer_exits", "peer_hangs"])
def test_cpu_all_reduce_peer_failure(exit_: bool):
    mp.spawn(_peer_failure_worker, args=(2, get_open_port(), exit_), nprocs=2)
