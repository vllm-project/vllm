# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import multiprocessing as mp
from functools import partial

import pytest
import torch
import torch.distributed as dist

from tests.distributed.test_shm_broadcast import distributed_run
from vllm.distributed.device_communicators.base_device_communicator import (
    DeviceCommunicatorBase,
)
from vllm.distributed.device_communicators.xpu_communicator import XpuCommunicator
from vllm.utils.system_utils import update_environment_variables


def _broadcast_worker(env: dict[str, str], backend: str) -> None:
    update_environment_variables(env)
    rank = int(env["RANK"])
    ranks = [1, 2]
    device = torch.device("cpu")
    if backend == "xccl" and rank in ranks:
        device = torch.device("xpu", rank - 1)
        torch.xpu.set_device(device)

    dist.init_process_group("gloo")
    try:
        cpu_group = dist.new_group(ranks, backend="gloo")
        device_group = (
            dist.new_group(ranks, backend=backend) if backend != "gloo" else cpu_group
        )
        if rank in ranks:
            assert dist.get_backend(device_group) == backend
            communicator = XpuCommunicator(cpu_group, device, device_group)
            base = DeviceCommunicatorBase(cpu_group, device, device_group)

            tensor = torch.tensor([rank], device=device)
            assert communicator.broadcast(tensor=tensor, src=1) is None
            assert tensor.item() == 1
            tensor.fill_(rank)
            assert communicator.broadcast(input_=tensor, src=2) is None
            assert tensor.item() == 2
            tensor.fill_(rank)
            assert base.broadcast(tensor, src=1) is tensor
            assert tensor.item() == 2
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("backend", ["gloo", "xccl"])
def test_xpu_broadcast_tensor_keyword_preserves_world_rank(backend: str) -> None:
    if backend == "xccl" and (
        torch.xpu.device_count() < 2 or not dist.is_xccl_available()
    ):
        pytest.skip("requires two Intel XPU devices and XCCL")
    distributed_run(
        partial(_broadcast_worker, backend=backend),
        world_size=3,
        mp_context=mp.get_context("spawn"),
    )
