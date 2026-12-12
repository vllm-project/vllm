# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for cpu_all_reduce_ (gloo, CPU only)."""

import time
from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from vllm.config.parallel import ParallelConfig
from vllm.distributed.parallel_state import GroupCoordinator
from vllm.distributed.utils import (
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


def _shm_worker(rank: int, ws: int, port: int, mode: str):
    import contextlib
    import random
    from unittest.mock import patch

    from vllm.distributed.device_communicators import shm_cpu_all_reduce as shm_mod
    from vllm.distributed.utils import stateless_destroy_torch_distributed_process_group

    pg = stateless_init_torch_distributed_process_group(
        "127.0.0.1", port, rank, ws, backend="gloo"
    )
    if mode == "cross_node":
        fail = patch.object(shm_mod, "_open_shm", side_effect=FileNotFoundError)
        with fail if rank == 1 else contextlib.nullcontext():
            t = cpu_all_reduce_(_make_input(rank, ws, 0), pg)
        assert shm_mod._SHM_CACHE[id(pg)] is None
        assert torch.equal(t, sum(_make_input(r, ws, 0) for r in range(ws)))
    elif mode == "timeout":
        cpu_all_reduce_(_make_input(rank, ws, 0), pg, timeout=timedelta(seconds=5))
        assert shm_mod._SHM_CACHE[id(pg)] is not None
        if rank == 0:
            t0 = time.monotonic()
            with pytest.raises(RuntimeError, match="Timed out"):
                cpu_all_reduce_(_make_input(0, ws, 1), pg, timeout=timedelta(seconds=1))
            assert time.monotonic() - t0 < 3
        else:
            time.sleep(2.5)
    else:
        rng = random.Random(rank)
        for s in range(64):
            dt = (torch.int32, torch.int64, torch.float32, torch.float64)[s % 4]
            gs = [torch.Generator().manual_seed(s * 17 + r) for r in range(ws)]
            xs = [
                torch.randn(6, 8, dtype=dt, generator=g)
                if dt.is_floating_point
                else torch.randint(-1000, 1000, (6, 8), dtype=dt, generator=g)
                for g in gs
            ]
            if rng.random() < 0.15:
                time.sleep(rng.random() * 0.001)
            got = xs[rank].clone()
            assert cpu_all_reduce_(got, pg) is got
            torch.testing.assert_close(got, torch.stack(xs).sum(0, dtype=dt))
        assert shm_mod._SHM_CACHE[id(pg)] is not None
        assert cpu_all_reduce_(torch.empty(0, dtype=torch.int32), pg).numel() == 0
        for fb in (
            torch.ones(2048, dtype=torch.int32),
            torch.ones(8, dtype=torch.bfloat16),
        ):
            assert not shm_mod.shm_cpu_all_reduce_(fb, pg)
            assert torch.all(cpu_all_reduce_(fb, pg) == ws)
        assert torch.all(cpu_all_reduce_(torch.ones(8, dtype=torch.int32), pg) == ws)
    stateless_destroy_torch_distributed_process_group(pg)
    assert id(pg) not in shm_mod._SHM_CACHE


@pytest.mark.parametrize("mode,ws", [("stress", 4), ("cross_node", 3), ("timeout", 2)])
def test_shm_cpu_all_reduce(mode: str, ws: int):
    mp.spawn(_shm_worker, args=(ws, get_open_port(), mode), nprocs=ws, join=True)
