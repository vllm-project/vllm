# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import errno
import os
import time
from datetime import timedelta
from multiprocessing import shared_memory
from unittest import mock

import torch
import torch.distributed as dist

from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    in_the_same_node_as,
    init_distributed_environment,
)
from vllm.distributed.utils import StatelessProcessGroup
from vllm.utils.network_utils import get_ip, get_open_port


def _run_test(pg):
    test_result = all(in_the_same_node_as(pg, source_rank=0))

    expected = os.environ.get("VLLM_TEST_SAME_HOST", "1") == "1"
    assert test_result == expected, f"Expected {expected}, got {test_result}"
    if pg == dist.group.WORLD:
        print("Same node test passed! when using torch distributed!")
    else:
        print("Same node test passed! when using StatelessProcessGroup!")


def _shm_create_failure_worker(rank, init_method, result_queue):
    init_distributed_environment(
        world_size=2,
        rank=rank,
        local_rank=rank,
        backend="gloo",
        distributed_init_method=init_method,
        timeout=timedelta(seconds=10),
    )
    try:
        if rank == 0:
            real_shm = shared_memory.SharedMemory

            def enospc_shm(*args, **kwargs):
                if kwargs.get("create", False):
                    raise OSError(errno.ENOSPC, "No space left on device")
                return real_shm(*args, **kwargs)

            with mock.patch.object(shared_memory, "SharedMemory", enospc_shm):
                start = time.monotonic()
                result = in_the_same_node_as(dist.group.WORLD, source_rank=0)
                elapsed = time.monotonic() - start
        else:
            start = time.monotonic()
            result = in_the_same_node_as(dist.group.WORLD, source_rank=0)
            elapsed = time.monotonic() - start
        result_queue.put((result, elapsed))
    finally:
        destroy_distributed_environment()


def test_shm_create_failure_does_not_deadlock(tmp_path, monkeypatch):
    """The source rank must join the name broadcast even when shared memory
    creation fails, or peers block until the process-group timeout."""
    monkeypatch.setenv("VLLM_DISTRIBUTED_USE_SPLIT_GROUP", "0")
    context = torch.multiprocessing.get_context("spawn")
    result_queue = context.SimpleQueue()

    torch.multiprocessing.spawn(
        _shm_create_failure_worker,
        args=(f"file://{tmp_path / 'store'}", result_queue),
        nprocs=2,
        join=True,
    )

    for result, elapsed in [result_queue.get() for _ in range(2)]:
        assert result == [False, False]
        assert elapsed < 5, f"in_the_same_node_as blocked for {elapsed:.1f}s"


if __name__ == "__main__":
    dist.init_process_group(backend="gloo")

    rank = dist.get_rank()
    if rank == 0:
        port = get_open_port()
        ip = get_ip()
        dist.broadcast_object_list([ip, port], src=0)
    else:
        recv = [None, None]
        dist.broadcast_object_list(recv, src=0)
        ip, port = recv

    stateless_pg = StatelessProcessGroup.create(ip, port, rank, dist.get_world_size())

    for pg in [dist.group.WORLD, stateless_pg]:
        if os.environ.get("VLLM_TEST_WITH_DEFAULT_DEVICE_SET", "0") == "1":
            default_devices = ["cpu"]
            if torch.cuda.is_available():
                default_devices.append("cuda")
            for device in default_devices:
                torch.set_default_device(device)
                _run_test(pg)
        else:
            _run_test(pg)
