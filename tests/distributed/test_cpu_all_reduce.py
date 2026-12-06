# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for cpu_all_reduce_ (intra-node POSIX SHM fast path and Gloo fallback)."""

import random
import time
from datetime import timedelta
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.config.parallel import ParallelConfig
from vllm.distributed.device_communicators import shm_cpu_all_reduce
from vllm.distributed.device_communicators.shm_cpu_all_reduce import ShmCpuAllReduce
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.distributed.utils import (
    cpu_all_reduce_,
    stateless_destroy_torch_distributed_process_group,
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
    for step in range(5):
        expected = _make_input(rank, world_size, step)
        dist.all_reduce(expected, group=coord.cpu_group)
        t = _make_input(rank, world_size, step)
        out = coord.cpu_all_reduce_(t)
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


def _shm_stress_worker(rank: int, world_size: int, port: int):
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
        group_name="shm_cpu_all_reduce_stress",
    )

    rng = random.Random(rank)
    dtypes = (torch.int32, torch.int64, torch.float32, torch.float64)
    for step in range(200):
        dtype = dtypes[step % len(dtypes)]
        if dtype.is_floating_point:
            gen = torch.Generator().manual_seed(step * 17 + rank)
            local = torch.randn(6, world_size, dtype=dtype, generator=gen)
        else:
            gen = torch.Generator().manual_seed(step * 17 + rank)
            local = torch.randint(-1000, 1000, (6, 16), dtype=dtype, generator=gen)
        expected = local.clone()
        dist.all_reduce(expected, group=coord.cpu_group)
        if rng.random() < 0.15:
            # Skew rank arrivals to exercise double buffering.
            time.sleep(rng.random() * 0.001)
        got = local.clone()
        out = coord.cpu_all_reduce_(got)
        assert out is got
        if dtype.is_floating_point:
            torch.testing.assert_close(got, expected)
        else:
            assert torch.equal(got, expected), (rank, step, dtype)

    assert coord._shm_cpu_all_reduce is not None

    # Empty tensor, oversized tensor, unsupported dtype, and non-contiguous
    # view must all work (falling back cleanly to Gloo when unsupported) without
    # desynchronizing subsequent SHM calls.
    empty = torch.empty(0, dtype=torch.int32)
    assert coord.cpu_all_reduce_(empty).numel() == 0

    large = torch.full((2048,), rank + 1, dtype=torch.int32)
    assert not ShmCpuAllReduce.supports(large)
    expected_large = large.clone()
    dist.all_reduce(expected_large, group=coord.cpu_group)
    coord.cpu_all_reduce_(large)
    assert torch.equal(large, expected_large)

    bf16 = torch.full((4, 4), float(rank + 1), dtype=torch.bfloat16)
    assert not ShmCpuAllReduce.supports(bf16)
    coord.cpu_all_reduce_(bf16)
    assert torch.allclose(bf16, torch.full_like(bf16, sum(range(1, world_size + 1))))

    non_contig = torch.arange(16, dtype=torch.int32).view(4, 4).t()
    assert not non_contig.is_contiguous()
    assert not ShmCpuAllReduce.supports(non_contig)
    expected_nc = non_contig.clone()
    dist.all_reduce(expected_nc, group=coord.cpu_group)
    coord.cpu_all_reduce_(non_contig)
    assert torch.equal(non_contig, expected_nc)

    # SHM path must still be healthy after interleaved Gloo fallbacks.
    after = _make_input(rank, world_size, 99)
    expected_after = after.clone()
    dist.all_reduce(expected_after, group=coord.cpu_group)
    coord.cpu_all_reduce_(after)
    assert torch.equal(after, expected_after)

    coord.destroy()
    assert coord._shm_cpu_all_reduce is None
    dist.destroy_process_group()


def test_shm_cpu_all_reduce_jitter_and_fallback():
    mp.spawn(_shm_stress_worker, args=(4, get_open_port()), nprocs=4, join=True)


def _cross_node_fallback_worker(rank: int, world_size: int, port: int):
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
        group_name="shm_cross_node_fallback",
    )

    def _fail_open(name: str):
        raise FileNotFoundError(name)

    if rank == 1:
        with patch.object(shm_cpu_all_reduce, "_open_shm", _fail_open):
            t = _make_input(rank, world_size, 0)
            coord.cpu_all_reduce_(t)
    else:
        t = _make_input(rank, world_size, 0)
        coord.cpu_all_reduce_(t)

    expected = _make_input(rank, world_size, 0)
    dist.all_reduce(expected, group=coord.cpu_group)
    assert torch.equal(t, expected)
    assert coord._shm_cpu_all_reduce is None

    # Subsequent calls continue using Gloo without retrying SHM.
    t2 = _make_input(rank, world_size, 1)
    expected2 = t2.clone()
    dist.all_reduce(expected2, group=coord.cpu_group)
    coord.cpu_all_reduce_(t2)
    assert torch.equal(t2, expected2)

    coord.destroy()
    dist.destroy_process_group()


def test_shm_cpu_all_reduce_cross_node_fallback():
    mp.spawn(
        _cross_node_fallback_worker, args=(3, get_open_port()), nprocs=3, join=True
    )


def _active_shm_timeout_worker(rank: int, world_size: int, port: int):
    pg = stateless_init_torch_distributed_process_group(
        "127.0.0.1", port, rank, world_size, backend="gloo"
    )
    # Step 0 initializes and verifies the SHM fast path on both ranks.
    t0 = _make_input(rank, world_size, 0)
    cpu_all_reduce_(t0, pg, timeout=timedelta(seconds=5))
    assert shm_cpu_all_reduce._SHM_ALL_REDUCE_CACHE.get(pg) is not None

    if rank != 0:
        time.sleep(3)
        stateless_destroy_torch_distributed_process_group(pg)
        assert pg not in shm_cpu_all_reduce._SHM_ALL_REDUCE_CACHE
        return

    # Step 1 must time out inside ShmCpuAllReduce.all_reduce_.
    t1 = _make_input(rank, world_size, 1)
    start = time.monotonic()
    with pytest.raises(RuntimeError, match="Timed out"):
        cpu_all_reduce_(t1, pg, timeout=timedelta(seconds=1))
    assert time.monotonic() - start < 2.5
    stateless_destroy_torch_distributed_process_group(pg)
    assert pg not in shm_cpu_all_reduce._SHM_ALL_REDUCE_CACHE


def test_shm_cpu_all_reduce_active_timeout():
    mp.spawn(_active_shm_timeout_worker, args=(2, get_open_port()), nprocs=2, join=True)
