# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import socket
from datetime import timedelta
from unittest.mock import patch

import pytest
import ray
import torch

import vllm.envs as envs
from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.distributed.parallel_state import init_distributed_environment
from vllm.distributed.utils import StatelessProcessGroup
from vllm.platforms import current_platform
from vllm.utils.network_utils import get_open_port
from vllm.utils.system_utils import update_environment_variables

from ..utils import multi_gpu_test


def test_wait_for_late_tcp_store(caplog_vllm):
    """DNS can become ready before the head starts listening."""
    from vllm.distributed.utils import wait_for_tcp_store

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        host, port = listener.getsockname()
        addresses = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)

        def lookups():
            yield socket.gaierror(socket.EAI_NONAME, "head not registered")
            yield addresses
            listener.listen()
            yield addresses

        with patch("socket.getaddrinfo", side_effect=lookups()):
            wait_for_tcp_store(f"tcp://head.test:{port}", "gloo", timedelta(seconds=5))
        assert caplog_vllm.text.count("Waiting for TCPStore") == 1
        listener.settimeout(1)
        with listener.accept()[0] as probe:
            probe.settimeout(1)
            assert probe.recv(1) == b""


def test_multinode_worker_times_out_waiting_for_tcp_store():
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        host, port = reserved.getsockname()
        parallel = ParallelConfig(
            distributed_executor_backend="mp",
            tensor_parallel_size=2,
            nnodes=2,
            node_rank=1,
            master_addr=host,
            master_port=port,
        )
        with (
            set_current_vllm_config(VllmConfig(parallel_config=parallel)),
            pytest.raises(torch.distributed.DistNetworkError) as exc,
        ):
            init_distributed_environment(
                world_size=2, rank=1, backend="gloo", timeout=timedelta(milliseconds=50)
            )
    assert isinstance(exc.value.__cause__, OSError)
    assert f"{host}:{port}" in str(exc.value)


def test_preload_waits_for_ipv6_tcp_store_without_config(monkeypatch):
    def unresolved(host, *args):
        assert host == "::1"
        raise socket.gaierror(socket.EAI_AGAIN, "address not available")

    monkeypatch.setattr(socket, "getaddrinfo", unresolved)
    with pytest.raises(torch.distributed.DistNetworkError) as exc:
        init_distributed_environment(
            world_size=2,
            rank=1,
            distributed_init_method=f"tcp://[::1]:{get_open_port()}",
            backend="gloo",
            timeout=timedelta(milliseconds=50),
        )
    assert isinstance(exc.value.__cause__, socket.gaierror)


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
