# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import socket
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta

import pytest
import ray
import torch

import vllm.envs as envs
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.distributed.utils import StatelessProcessGroup
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port
from vllm.utils.system_utils import update_environment_variables

from ..utils import multi_gpu_test


def test_stateless_many_to_one_messages_keep_each_senders_rounds():
    store = torch.distributed.HashStore()
    groups = [StatelessProcessGroup(rank, 3, store) for rank in range(3)]
    for round_id in range(2):
        groups[1].send_obj((1, round_id), 0)
        groups[2].send_obj((2, round_id), 0)
    for round_id in range(2):
        assert groups[0].recv_obj(1) == (1, round_id)
        assert groups[0].recv_obj(2) == (2, round_id)


@ray.remote
class _CUDADeviceCountStatelessTestActor:
    def get_count(self):
        return current_platform.device_count()

    def set_cuda_visible_devices(self, cuda_visible_devices: str):
        update_environment_variables({"CUDA_VISIBLE_DEVICES": cuda_visible_devices})

    def get_cuda_visible_devices(self):
        return envs.CUDA_VISIBLE_DEVICES


def test_cuda_device_count_stateless():
    """Test that cuda_device_count_stateless changes return value if
    CUDA_VISIBLE_DEVICES is changed."""
    if current_platform.is_rocm():
        pytest.skip("Skip for ROCm because Ray uses HIP_VISIBLE_DEVICES.")
    actor = _CUDADeviceCountStatelessTestActor.options(num_gpus=2).remote()
    assert len(sorted(ray.get(actor.get_cuda_visible_devices.remote()).split(","))) == 2
    assert ray.get(actor.get_count.remote()) == 2
    ray.get(actor.set_cuda_visible_devices.remote("0"))
    assert ray.get(actor.get_count.remote()) == 1
    ray.get(actor.set_cuda_visible_devices.remote(""))
    assert ray.get(actor.get_count.remote()) == 0


def cpu_worker(rank, WORLD_SIZE, port1, port2):
    pg1 = StatelessProcessGroup.create(
        host="127.0.0.1", port=port1, rank=rank, world_size=WORLD_SIZE
    )
    if rank <= 2:
        pg2 = StatelessProcessGroup.create(
            host="127.0.0.1", port=port2, rank=rank, world_size=3
        )
    data = torch.tensor([rank])
    data = pg1.broadcast_obj(data, src=2)
    assert data.item() == 2
    if rank <= 2:
        data = torch.tensor([rank + 1])
        data = pg2.broadcast_obj(data, src=2)
        assert data.item() == 3
        pg2.barrier()
    pg1.barrier()


def gpu_worker(rank, WORLD_SIZE, port1, port2):
    torch.accelerator.set_device_index(rank)
    pg1 = StatelessProcessGroup.create(
        host="127.0.0.1", port=port1, rank=rank, world_size=WORLD_SIZE
    )
    pynccl1 = PyNcclCommunicator(pg1, device=rank)
    if rank <= 2:
        pg2 = StatelessProcessGroup.create(
            host="127.0.0.1", port=port2, rank=rank, world_size=3
        )
        pynccl2 = PyNcclCommunicator(pg2, device=rank)
    data = torch.tensor([rank]).cuda()
    pynccl1.all_reduce(data)
    pg1.barrier()
    torch.accelerator.synchronize()
    if rank <= 2:
        pynccl2.all_reduce(data)
        pg2.barrier()
        torch.accelerator.synchronize()
    item = data[0].item()
    print(f"rank: {rank}, item: {item}")
    if rank == 3:
        assert item == 6
    else:
        assert item == 18


def broadcast_worker(rank, WORLD_SIZE, port1, port2):
    pg1 = StatelessProcessGroup.create(
        host="127.0.0.1", port=port1, rank=rank, world_size=WORLD_SIZE
    )
    if rank == 2:
        pg1.broadcast_obj("secret", src=2)
    else:
        obj = pg1.broadcast_obj(None, src=2)
        assert obj == "secret"
    pg1.barrier()


def allgather_worker(rank, WORLD_SIZE, port1, port2):
    pg1 = StatelessProcessGroup.create(
        host="127.0.0.1", port=port1, rank=rank, world_size=WORLD_SIZE
    )
    data = pg1.all_gather_obj(rank)
    assert data == list(range(WORLD_SIZE))
    pg1.barrier()


@pytest.mark.skip(reason="This test is flaky and prone to hang.")
@multi_gpu_test(num_gpus=4)
@pytest.mark.parametrize(
    "worker", [cpu_worker, gpu_worker, broadcast_worker, allgather_worker]
)
def test_stateless_process_group(worker):
    port1 = get_open_port()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", port1))
        port2 = get_open_port()
    WORLD_SIZE = 4
    from multiprocessing import get_context

    ctx = get_context("fork")
    processes = []
    for i in range(WORLD_SIZE):
        rank = i
        processes.append(
            ctx.Process(target=worker, args=(rank, WORLD_SIZE, port1, port2))
        )
    for p in processes:
        p.start()
    for p in processes:
        p.join()
    for p in processes:
        assert not p.exitcode
    print("All processes finished.")


@pytest.mark.cpu_test
@pytest.mark.parametrize("world_size", [1, 3])
@pytest.mark.parametrize("dtype", [torch.int64, torch.float32])
@pytest.mark.parametrize(
    "op,expected",
    [
        (torch.distributed.ReduceOp.SUM, 6),
        (torch.distributed.ReduceOp.PRODUCT, 6),
        (torch.distributed.ReduceOp.MAX, 3),
        (torch.distributed.ReduceOp.MIN, 1),
        (torch.distributed.ReduceOp.AVG, None),
    ],
)
def test_stateless_all_reduce(world_size, dtype, op, expected):
    """Reduce real rank tensors, or reject AVG instead of returning rank zero."""
    store = torch.distributed.TCPStore(
        "127.0.0.1",
        0,
        world_size,
        True,
        timeout=timedelta(seconds=10),
        wait_for_workers=False,
    )
    stores = [store] + [
        torch.distributed.TCPStore(
            "127.0.0.1",
            store.port,
            world_size,
            False,
            timeout=timedelta(seconds=5),
        )
        for _ in range(1, world_size)
    ]
    groups = [
        StatelessProcessGroup(rank, world_size, rank_store)
        for rank, rank_store in enumerate(stores)
    ]
    inputs = [torch.tensor([rank + 1], dtype=dtype) for rank in range(world_size)]
    with ThreadPoolExecutor(max_workers=world_size) as executor:
        futures = [
            executor.submit(group.all_reduce, tensor, op)
            for group, tensor in zip(groups, inputs)
        ]
        if expected is None:
            for future in futures:
                with pytest.raises(ValueError, match="Unsupported reduction operation"):
                    future.result(timeout=10)
            futures = [
                executor.submit(group.all_reduce, tensor)
                for group, tensor in zip(groups, inputs)
            ]
            expected = 6
        results = [future.result(timeout=10) for future in futures]
    for rank, (tensor, result) in enumerate(zip(inputs, results)):
        assert torch.equal(
            result, torch.tensor([expected if world_size > 1 else 1], dtype=dtype)
        )
        assert torch.equal(tensor, torch.tensor([rank + 1], dtype=dtype))
        assert result.data_ptr() != tensor.data_ptr()


@pytest.mark.cpu_test
@pytest.mark.parametrize("world_size", [1, 3])
@pytest.mark.parametrize(
    "op",
    [
        torch.distributed.ReduceOp.AVG,
        torch.distributed.ReduceOp.PREMUL_SUM,
        torch.distributed.ReduceOp.BAND,
        torch.distributed.ReduceOp.BOR,
        torch.distributed.ReduceOp.BXOR,
    ],
)
def test_stateless_all_reduce_rejects_unsupported_before_gather(world_size, op):
    """An invalid operation must not wait for peers or publish store entries."""
    store = torch.distributed.HashStore()
    store.set_timeout(timedelta(milliseconds=100))
    group = StatelessProcessGroup(0, world_size, store)
    tensor = torch.tensor([10.0])
    with pytest.raises(ValueError, match="Unsupported reduction operation"):
        group.all_reduce(tensor, op)
    assert torch.equal(tensor, torch.tensor([10.0]))
    assert store.num_keys() == 0
