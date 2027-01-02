# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os

import multiprocess as mp
import numpy as np
import pytest
import torch
import torch.distributed

import vllm.envs as envs
from tests.utils import ensure_current_vllm_config
from vllm.distributed.communication_op import tensor_model_parallel_all_reduce  # noqa
from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.distributed.device_communicators.pynccl_wrapper import NCCLLibrary
from vllm.distributed.parallel_state import (
    ensure_model_parallel_initialized,
    get_tp_group,
    get_world_group,
    graph_capture,
    init_distributed_environment,
    init_model_parallel_group,
)
from vllm.utils.system_utils import update_environment_variables

mp.set_start_method("spawn", force=True)


def distributed_run(fn, world_size):
    number_of_processes = world_size
    processes: list[mp.Process] = []
    for i in range(number_of_processes):
        env: dict[str, str] = {}
        env["RANK"] = str(i)
        env["LOCAL_RANK"] = str(i)
        env["WORLD_SIZE"] = str(number_of_processes)
        env["LOCAL_WORLD_SIZE"] = str(number_of_processes)
        env["MASTER_ADDR"] = "localhost"
        env["MASTER_PORT"] = "12345"
        p = mp.Process(target=fn, args=(env,))
        processes.append(p)
        p.start()

    for p in processes:
        p.join()

    for p in processes:
        assert p.exitcode == 0


def worker_fn_wrapper(fn):
    # `multiprocessing.Process` cannot accept environment variables directly
    # so we need to pass the environment variables as arguments
    # and update the environment variables in the function
    def wrapped_fn(env):
        update_environment_variables(env)
        local_rank = os.environ["LOCAL_RANK"]
        device = torch.device(f"cuda:{local_rank}")
        torch.accelerator.set_device_index(device)
        init_distributed_environment()
        fn()

    return wrapped_fn


@worker_fn_wrapper
def worker_fn():
    pynccl_comm = PyNcclCommunicator(
        get_world_group().cpu_group, device=get_world_group().device
    )
    tensor = torch.ones(16, 1024, 1024, dtype=torch.float32).cuda(pynccl_comm.rank)
    tensor = pynccl_comm.all_reduce(tensor)
    torch.accelerator.synchronize()
    assert torch.all(tensor == pynccl_comm.world_size).cpu().item()


@pytest.mark.skipif(
    torch.accelerator.device_count() < 2, reason="Need at least 2 GPUs to run the test."
)
def test_pynccl():
    distributed_run(worker_fn, 2)


def test_retired_communicator_preserves_checkpoint_and_sleep_hooks():
    group = torch.distributed.ProcessGroup(0, 1)
    original = CudaCommunicator(
        group,
        device=torch.device("cpu"),
        device_group=group,
        unique_name="dp:test",
        global_ranks=[0],
        global_world_size=1,
    )
    communicator = original.retire_device_collectives()
    try:
        communicator.checkpoint_prepare()
        communicator.checkpoint_restore()
        communicator.suspend()
        communicator.resume()

        with pytest.raises(RuntimeError, match="Device collectives.*retired"):
            communicator.all_reduce(torch.ones(1))
    finally:
        communicator.destroy()
        original.destroy()


@worker_fn_wrapper
def retire_faulted_nccl_worker_fn():
    world = get_world_group()
    group = init_model_parallel_group(
        [world.ranks], world.local_rank, "nccl", group_name="dp"
    )
    try:
        original_device_group = group.device_group
        assert (
            torch.distributed.get_group_rank(original_device_group, world.rank)
            == group.rank_in_group
        )
        tensor = torch.ones(1, device=world.device)
        torch.distributed.all_reduce(tensor, group=original_device_group)
        torch.accelerator.synchronize()
        torch.distributed.barrier(group=group.cpu_group)
        cleanup = group.retire_device_collectives()
        assert cleanup is not None
        with pytest.raises(RuntimeError, match="Device collectives.*retired"):
            group.all_reduce(tensor)
        with pytest.raises(RuntimeError, match="Device collectives.*retired"):
            group.broadcast(tensor)
        assert group.retire_device_collectives() is None
        cleanup()
        with pytest.raises(ValueError, match="is not registered"):
            torch.distributed.get_group_rank(original_device_group, world.rank)
        torch.distributed.barrier(group=group.cpu_group)
        tensor = torch.ones(1, device="cpu")
        group.cpu_all_reduce_(tensor)
        assert tensor.item() == world.world_size
    finally:
        group.destroy()


@pytest.mark.skipif(
    torch.accelerator.device_count() < 2, reason="Need at least 2 GPUs to run the test."
)
def test_retire_faulted_nccl_rejects_device_collectives_and_preserves_cpu_group():
    """Release the original NCCL group while preserving CPU collectives."""
    distributed_run(retire_faulted_nccl_worker_fn, 2)


@worker_fn_wrapper
def stream_wrappers_worker_fn():
    world_group = get_world_group()
    device = world_group.device
    comm = PyNcclCommunicator(world_group.cpu_group, device=device)
    try:
        for bind_generic, stream in (
            (False, torch.cuda.default_stream(device)),
            (True, torch.cuda.Stream(device=device)),
        ):
            with torch.cuda.stream(stream):
                cuda_stream = torch.cuda.current_stream()
                generic_stream = torch.accelerator.current_stream(device)
                cuda_handle = comm._stream_handle(cuda_stream)
                generic_handle = comm._stream_handle(generic_stream)
                assert cuda_handle == cuda_stream.cuda_stream
                assert generic_handle == generic_stream.native_handle
                assert cuda_handle == generic_handle

                first, second = (
                    (generic_stream, cuda_stream)
                    if bind_generic
                    else (cuda_stream, generic_stream)
                )
                assert comm._resolve_stream(first)[0] is comm.comm
                comm.bind_stream(first)
                bound_comm, bound_stream = comm._resolve_stream(second)
                assert bound_comm is not comm.comm
                assert (bound_stream.value or 0) == cuda_handle
                comm.bind_stream(second)
                assert comm._resolve_stream(first)[0] is bound_comm
                assert comm._resolve_stream(second)[0] is bound_comm

                tensor = torch.full((4,), comm.rank + 1, device=device)
                for wrapper in (cuda_stream, generic_stream):
                    result = comm.all_reduce(tensor, stream=wrapper)
                    torch.testing.assert_close(result, torch.full_like(tensor, 3))

        standalone_stream = torch.Stream(device=device)
        assert comm._resolve_stream(standalone_stream)[0] is comm.comm
        comm.bind_stream(standalone_stream)
        assert comm._resolve_stream(standalone_stream)[0] is not comm.comm
        tensor = torch.full((4,), comm.rank + 1, device=device)
        standalone_stream.wait_stream(torch.accelerator.current_stream(device))
        result = comm.all_reduce(tensor, stream=standalone_stream)
        standalone_stream.synchronize()
        torch.testing.assert_close(result, torch.full_like(tensor, 3))

        with pytest.raises(TypeError, match="Unsupported stream type"):
            comm.bind_stream(object())

        other_device = torch.device("cuda", 1 - comm.rank)
        for other_stream in (
            torch.cuda.default_stream(other_device),
            torch.accelerator.current_stream(other_device),
            torch.Stream(device="cpu"),
        ):
            with pytest.raises(ValueError, match="does not match communicator device"):
                comm.bind_stream(other_stream)

        peer = 1 - comm.rank
        sent = torch.full((4,), comm.rank + 1, device=device)
        received = torch.zeros_like(sent)
        ops = [
            torch.distributed.P2POp(torch.distributed.isend, sent, peer),
            torch.distributed.P2POp(torch.distributed.irecv, received, peer),
        ]
        with pytest.raises(TypeError, match="Unsupported stream type"):
            comm.batch_isend_irecv(ops, stream=object())

        # A leaked group would defer this batch and leave the receive buffer unchanged.
        accel_stream = torch.accelerator.current_stream(device)
        comm.batch_isend_irecv(ops, stream=accel_stream)
        accel_stream.synchronize()
        torch.testing.assert_close(received, torch.full_like(received, peer + 1))
    finally:
        comm.destroy()


@pytest.mark.skipif(
    torch.accelerator.device_count() < 2,
    reason="Need at least 2 CUDA GPUs to run the test.",
)
def test_pynccl_stream_wrappers():
    distributed_run(stream_wrappers_worker_fn, 2)


@worker_fn_wrapper
def multiple_allreduce_worker_fn():
    device = torch.device(f"cuda:{torch.distributed.get_rank()}")
    if envs.VLLM_DISTRIBUTED_USE_SPLIT_GROUP:
        # Eager-init path: parent PG has bound_device_id + a CPU backend,
        # so split_group is supported.
        group = torch.distributed.split_group(
            split_ranks=[[0, 1], [2, 3]], backend="cpu:gloo,cuda:nccl"
        )
    else:
        groups = [
            torch.distributed.new_group(ranks=[0, 1], backend="gloo"),
            torch.distributed.new_group(ranks=[2, 3], backend="gloo"),
        ]
        group = groups[0] if torch.distributed.get_rank() in [0, 1] else groups[1]
    pynccl_comm = PyNcclCommunicator(group=group, device=device)
    tensor = torch.ones(16, 1024, 1024, dtype=torch.float32, device=device)
    # two groups can communicate independently
    if torch.distributed.get_rank() in [0, 1]:
        tensor = pynccl_comm.all_reduce(tensor)
        tensor = pynccl_comm.all_reduce(tensor)
        torch.accelerator.synchronize()
        assert torch.all(tensor == 4).cpu().item()
    else:
        tensor = pynccl_comm.all_reduce(tensor)
        torch.accelerator.synchronize()
        assert torch.all(tensor == 2).cpu().item()


@pytest.mark.skipif(
    torch.accelerator.device_count() < 4, reason="Need at least 4 GPUs to run the test."
)
def test_pynccl_multiple_allreduce():
    # this tests pynccl for multiple tp groups, in a standalone way
    # i.e. call `pynccl_comm.all_reduce` directly
    distributed_run(multiple_allreduce_worker_fn, 4)


@worker_fn_wrapper
def multiple_allreduce_with_vllm_worker_fn():
    device = torch.device(f"cuda:{torch.distributed.get_rank()}")
    with ensure_current_vllm_config():
        ensure_model_parallel_initialized(2, 2)
    tensor = torch.ones(16, 1024, 1024, dtype=torch.float32, device=device)
    with graph_capture(device=device):
        # two tp groups can communicate independently
        if torch.distributed.get_rank() in [0, 1]:
            tensor = tensor_model_parallel_all_reduce(tensor)
            tensor = tensor_model_parallel_all_reduce(tensor)
            torch.accelerator.synchronize()
            assert torch.all(tensor == 4).cpu().item()
        else:
            tensor = tensor_model_parallel_all_reduce(tensor)
            torch.accelerator.synchronize()
            assert torch.all(tensor == 2).cpu().item()


@pytest.mark.skipif(
    torch.accelerator.device_count() < 4, reason="Need at least 4 GPUs to run the test."
)
def test_pynccl_multiple_allreduce_with_vllm():
    # this tests pynccl for multiple tp groups, together with vllm
    # i.e. call `tensor_model_parallel_all_reduce`
    distributed_run(multiple_allreduce_with_vllm_worker_fn, 4)


@worker_fn_wrapper
def worker_fn_with_cudagraph():
    with torch.no_grad():
        graph = torch.cuda.CUDAGraph()
        pynccl_comm = PyNcclCommunicator(
            get_world_group().cpu_group, device=get_world_group().device
        )
        # run something in the default stream to initialize torch engine
        a = torch.ones((4, 4), device=f"cuda:{pynccl_comm.rank}")
        torch.accelerator.synchronize()
        with torch.cuda.graph(graph):
            a_out = pynccl_comm.all_reduce(a)
        torch.accelerator.synchronize()
        graph.replay()
        torch.accelerator.synchronize()
        assert torch.all(a_out == pynccl_comm.world_size).cpu().item()


@worker_fn_wrapper
def all_gather_worker_fn():
    pynccl_comm = PyNcclCommunicator(
        get_world_group().cpu_group, device=get_world_group().device
    )

    rank = pynccl_comm.rank
    world_size = pynccl_comm.world_size
    device = f"cuda:{pynccl_comm.rank}"

    num_elems = 1000
    tensor = (
        torch.arange(num_elems, dtype=torch.float32, device=device) + rank * num_elems
    )
    result = torch.zeros(num_elems * world_size, dtype=torch.float32, device=device)

    expected = torch.cat(
        [
            torch.arange(num_elems, dtype=torch.float32) + r * num_elems
            for r in range(world_size)
        ]
    ).to(device)

    pynccl_comm.all_gather(result, tensor)
    torch.accelerator.synchronize()
    torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-8)


@pytest.mark.skipif(
    torch.accelerator.device_count() < 2, reason="Need at least 2 GPUs to run the test."
)
def test_pynccl_all_gather():
    distributed_run(all_gather_worker_fn, 2)


@worker_fn_wrapper
def cuda_communicator_all_gather_dim_worker_fn():
    with ensure_current_vllm_config():
        ensure_model_parallel_initialized(2, 1)

    tp_group = get_tp_group()
    comm = tp_group.device_communicator
    assert comm is not None

    rank = tp_group.rank_in_group
    world_size = tp_group.world_size
    device = tp_group.device

    shape = (2, 3, 4)
    num_elems = 1
    for size in shape:
        num_elems *= size

    for dim in (1, -1):
        tensor = (
            torch.arange(num_elems, dtype=torch.float32, device=device).reshape(shape)
            + rank * num_elems
        )
        expected = torch.cat(
            [
                torch.arange(num_elems, dtype=torch.float32, device=device).reshape(
                    shape
                )
                + r * num_elems
                for r in range(world_size)
            ],
            dim=dim,
        )

        result = comm.all_gather(tensor, dim=dim)
        torch.accelerator.synchronize()
        torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-8)


@pytest.mark.skipif(
    torch.accelerator.device_count() < 2, reason="Need at least 2 GPUs to run the test."
)
def test_cuda_communicator_all_gather_dim_not_zero():
    distributed_run(cuda_communicator_all_gather_dim_worker_fn, 2)


@worker_fn_wrapper
def all_to_all_single_worker_fn():
    pynccl_comm = PyNcclCommunicator(
        get_world_group().cpu_group, device=get_world_group().device
    )
    rank = pynccl_comm.rank
    world_size = pynccl_comm.world_size
    device = f"cuda:{rank}"

    # Rank src sends (src + dst) % 3 rows to rank dst, so some splits are
    # empty. Row i of the src -> dst chunk carries src * 100 + dst * 10 + i.
    def num_rows(src: int, dst: int) -> int:
        return (src + dst) % 3

    def chunk(src: int, dst: int) -> torch.Tensor:
        values = src * 100 + dst * 10 + torch.arange(num_rows(src, dst))
        return values.to(torch.float32).view(-1, 1).expand(-1, 8)

    send = torch.cat([chunk(rank, dst) for dst in range(world_size)]).to(device)
    expected = torch.cat([chunk(src, rank) for src in range(world_size)]).to(device)
    recv = torch.empty_like(expected)
    output_split_sizes = [num_rows(src, rank) for src in range(world_size)]
    input_split_sizes = [num_rows(rank, dst) for dst in range(world_size)]

    pynccl_comm.all_to_all_single(recv, send, output_split_sizes, input_split_sizes)
    torch.accelerator.synchronize()
    torch.testing.assert_close(recv, expected, rtol=0, atol=0)

    # Split sizes fixed at capture, so the collective replays from a CUDA
    # graph with fresh inputs.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        pynccl_comm.all_to_all_single(recv, send, output_split_sizes, input_split_sizes)
    send.add_(1000)
    graph.replay()
    torch.accelerator.synchronize()
    torch.testing.assert_close(recv, expected + 1000, rtol=0, atol=0)


@pytest.mark.skipif(
    torch.accelerator.device_count() < 2, reason="Need at least 2 GPUs to run the test."
)
def test_pynccl_all_to_all_single():
    distributed_run(all_to_all_single_worker_fn, 2)


@worker_fn_wrapper
def all_gatherv_worker_fn():
    pynccl_comm = PyNcclCommunicator(
        get_world_group().cpu_group, device=get_world_group().device
    )

    rank = pynccl_comm.rank
    world_size = pynccl_comm.world_size
    device = f"cuda:{pynccl_comm.rank}"

    assert world_size <= 8
    sizes = [81, 20, 57, 52, 81, 5, 49, 49][:world_size]
    num_elems = sizes[rank]
    tensor = torch.arange(num_elems, dtype=torch.float32, device=device) + rank * 100
    result = torch.zeros(sum(sizes), dtype=torch.float32, device=device)

    expected = torch.cat(
        [
            torch.arange(sizes[r], dtype=torch.float32) + r * 100
            for r in range(world_size)
        ]
    ).to(device)

    pynccl_comm.all_gatherv(result, tensor, sizes=sizes)
    torch.accelerator.synchronize()
    torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-8)


@pytest.mark.skipif(
    torch.accelerator.device_count() < 2, reason="Need at least 2 GPUs to run the test."
)
def test_pynccl_all_gatherv():
    distributed_run(all_gatherv_worker_fn, 2)


@worker_fn_wrapper
def reduce_scatter_worker_fn():
    pynccl_comm = PyNcclCommunicator(
        get_world_group().cpu_group, device=get_world_group().device
    )

    rank = pynccl_comm.rank
    world_size = pynccl_comm.world_size
    device = f"cuda:{pynccl_comm.rank}"

    num_elems = 1000
    tensor = (
        torch.arange(num_elems, dtype=torch.float32, device=device) + rank * num_elems
    )
    assert num_elems % world_size == 0
    result = torch.zeros(num_elems // world_size, dtype=torch.float32, device=device)

    # Calculate expected result for this rank's chunk
    scattered_size = num_elems // world_size
    all_tensors = [
        torch.arange(num_elems, dtype=torch.float32) + r * num_elems
        for r in range(world_size)
    ]
    expected = sum(
        tensor[rank * scattered_size : (rank + 1) * scattered_size]
        for tensor in all_tensors
    ).to(device)

    pynccl_comm.reduce_scatter(result, tensor)
    torch.accelerator.synchronize()
    torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-8)


@pytest.mark.skipif(
    torch.accelerator.device_count() < 2, reason="Need at least 2 GPUs to run the test."
)
def test_pynccl_reduce_scatter():
    distributed_run(reduce_scatter_worker_fn, 2)


@worker_fn_wrapper
def reduce_scatterv_worker_fn():
    pynccl_comm = PyNcclCommunicator(
        get_world_group().cpu_group, device=get_world_group().device
    )

    rank = pynccl_comm.rank
    world_size = pynccl_comm.world_size
    device = f"cuda:{pynccl_comm.rank}"

    assert world_size <= 8
    sizes = [81, 20, 57, 52, 81, 5, 49, 49][:world_size]
    num_elems = sum(sizes)
    tensor = torch.arange(num_elems, dtype=torch.float32, device=device) + rank * 100
    result = torch.zeros(sizes[rank], dtype=torch.float32, device=device)

    # Calculate expected result for this rank's chunk
    all_tensors = [
        torch.arange(num_elems, dtype=torch.float32) + r * 100
        for r in range(world_size)
    ]
    sizes_cumsum = np.cumsum(sizes)
    start = 0 if rank == 0 else sizes_cumsum[rank - 1]
    end = sizes_cumsum[rank]
    expected = sum(tensor[start:end] for tensor in all_tensors).to(device)

    pynccl_comm.reduce_scatterv(result, tensor, sizes=sizes)
    torch.accelerator.synchronize()
    torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-8)


@pytest.mark.skipif(
    torch.accelerator.device_count() < 2, reason="Need at least 2 GPUs to run the test."
)
def test_pynccl_reduce_scatterv():
    distributed_run(reduce_scatterv_worker_fn, 2)


@pytest.mark.skipif(
    torch.accelerator.device_count() < 2, reason="Need at least 2 GPUs to run the test."
)
def test_pynccl_with_cudagraph():
    distributed_run(worker_fn_with_cudagraph, 2)


@worker_fn_wrapper
def send_recv_worker_fn():
    pynccl_comm = PyNcclCommunicator(
        get_world_group().cpu_group, device=get_world_group().device
    )
    if pynccl_comm.rank == 0:
        tensor = torch.ones(16, 1024, 1024, dtype=torch.float32).cuda(pynccl_comm.rank)
    else:
        tensor = torch.empty(16, 1024, 1024, dtype=torch.float32).cuda(pynccl_comm.rank)

    if pynccl_comm.rank == 0:
        pynccl_comm.send(tensor, dst=(pynccl_comm.rank + 1) % pynccl_comm.world_size)
    else:
        pynccl_comm.recv(tensor, src=(pynccl_comm.rank - 1) % pynccl_comm.world_size)
    torch.accelerator.synchronize()
    assert torch.all(tensor == 1).cpu().item()


@pytest.mark.skipif(
    torch.accelerator.device_count() < 2, reason="Need at least 2 GPUs to run the test."
)
def test_pynccl_send_recv():
    distributed_run(send_recv_worker_fn, 2)


@worker_fn_wrapper
def multiple_send_recv_worker_fn():
    device = torch.device(f"cuda:{torch.distributed.get_rank()}")
    if envs.VLLM_DISTRIBUTED_USE_SPLIT_GROUP:
        group = torch.distributed.split_group(
            split_ranks=[[0, 2], [1, 3]], backend="cpu:gloo,cuda:nccl"
        )
    else:
        groups = [
            torch.distributed.new_group(ranks=[0, 2], backend="gloo"),
            torch.distributed.new_group(ranks=[1, 3], backend="gloo"),
        ]
        group = groups[0] if torch.distributed.get_rank() in [0, 2] else groups[1]
    pynccl_comm = PyNcclCommunicator(group=group, device=device)
    if torch.distributed.get_rank() == 0:
        tensor = torch.ones(16, 1024, 1024, dtype=torch.float32, device=device)
    elif torch.distributed.get_rank() == 1:
        tensor = 2 * torch.ones(16, 1024, 1024, dtype=torch.float32, device=device)
    else:
        tensor = torch.empty(16, 1024, 1024, dtype=torch.float32, device=device)
    if torch.distributed.get_rank() in [0, 1]:
        pynccl_comm.send(tensor, dst=(pynccl_comm.rank + 1) % pynccl_comm.world_size)
    else:
        pynccl_comm.recv(tensor, src=(pynccl_comm.rank - 1) % pynccl_comm.world_size)
    torch.accelerator.synchronize()
    if torch.distributed.get_rank() in [0, 2]:
        assert torch.all(tensor == 1).cpu().item()
    else:
        assert torch.all(tensor == 2).cpu().item()


@pytest.mark.skipif(
    torch.accelerator.device_count() < 4, reason="Need at least 4 GPUs to run the test."
)
def test_pynccl_multiple_send_recv():
    distributed_run(multiple_send_recv_worker_fn, 4)


@pytest.mark.skipif(
    torch.accelerator.device_count() < 4, reason="Need at least 4 GPUs to run the test."
)
def test_pynccl_broadcast():
    distributed_run(broadcast_worker_fn, 4)


@worker_fn_wrapper
def broadcast_worker_fn():
    # Test broadcast for every root rank.
    # Essentially this is an all-gather operation.
    pynccl_comm = PyNcclCommunicator(
        get_world_group().cpu_group, device=get_world_group().device
    )
    recv_tensors = [
        torch.empty(16, 1024, 1024, dtype=torch.float32, device=pynccl_comm.device)
        for i in range(pynccl_comm.world_size)
    ]
    recv_tensors[pynccl_comm.rank] = (
        torch.ones(16, 1024, 1024, dtype=torch.float32, device=pynccl_comm.device)
        * pynccl_comm.rank
    )

    for i in range(pynccl_comm.world_size):
        pynccl_comm.broadcast(recv_tensors[i], src=i)
        # the broadcast op might be launched in a different stream
        # need to synchronize to make sure the tensor is ready
        torch.accelerator.synchronize()
        assert torch.all(recv_tensors[i] == i).cpu().item()


def test_ncclGetUniqueId():
    lib = NCCLLibrary()
    unique_id = lib.ncclGetUniqueId()
    # `list(unique_id.internal)` is something like this:
    # [34, -16, 23, 83, 109, -19, 59, 95, 2, 0, -86, 55, 10, -128, 0, 29, 0,
    # 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    # 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    # 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    # 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    # 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    # as long as the function doesn't raise an exception, we're good
    assert unique_id is not None


def test_nccl_error_includes_last_error():
    lib = NCCLLibrary()
    # A NULL output pointer makes NCCL return ncclInvalidArgument, whose error
    # string is only "invalid argument". The reason is in ncclGetLastError().
    with pytest.raises(RuntimeError, match="out argument is NULL"):
        lib.NCCL_CHECK(lib._funcs["ncclGetUniqueId"](None))


def test_pynccl_suspend_resume_idempotent():
    """Repeated suspend/resume (e.g. staged wake-ups) reach NCCL once each."""
    from unittest.mock import Mock

    comm = object.__new__(PyNcclCommunicator)
    comm.disabled = False
    comm._suspended = False
    comm.comm = object()
    comm._stream_comms = {}
    comm.nccl = Mock()

    comm.suspend()
    comm.suspend()
    comm.resume()
    comm.resume()

    assert comm.nccl.ncclCommSuspend.call_count == 1
    assert comm.nccl.ncclCommResume.call_count == 1


def test_pynccl_suspend_noop_without_symbol():
    """RCCL / NCCL < 2.29.7 lack ncclCommSuspend; suspend() must no-op, not
    crash, and resume() must then no-op too since nothing was suspended."""
    from unittest.mock import Mock

    comm = object.__new__(PyNcclCommunicator)
    comm.disabled = False
    comm._suspended = False
    comm.comm = object()
    comm.nccl = Mock()
    comm.nccl.has_symbol.return_value = False

    comm.suspend()
    comm.resume()

    comm.nccl.ncclCommSuspend.assert_not_called()
    comm.nccl.ncclCommResume.assert_not_called()
    assert comm._suspended is False


class _FakeNcclLibrary:
    """Minimal NCCLLibrary stub that lets PyNcclCommunicator.__init__ proceed
    through version query, unique-id broadcast, and ncclCommInitRank on CPU."""

    UNIQUE_ID_SEED = 42

    def __init__(self):
        self.init_rank_calls: list[tuple[int, list[int], int]] = []

    def ncclGetRawVersion(self) -> int:
        return 22105

    def ncclGetVersion(self) -> str:
        return "2.21.5"

    def ncclGetUniqueId(self):
        from vllm.distributed.device_communicators.pynccl_wrapper import (
            ncclUniqueId,
        )

        uid = ncclUniqueId()
        for i in range(len(uid.internal)):
            uid.internal[i] = (self.UNIQUE_ID_SEED + i) % 127
        return uid

    def ncclCommInitRank(self, world_size: int, unique_id, rank: int):
        self.init_rank_calls.append((world_size, list(unique_id.internal), rank))
        return f"fake_comm_{rank}"


def _pynccl_init_consensus_worker(
    rank: int,
    world_size: int,
    port: int,
    group_mode: str,
    failing_rank: int | None,
    drop_pg_on_rank0: bool,
    delay_rank1_last_recv: bool,
    q,
):
    import contextlib
    import gc
    import time
    from datetime import timedelta
    from unittest.mock import patch

    from vllm.distributed.utils import StatelessProcessGroup

    fake_nccl = _FakeNcclLibrary()

    def fake_nccl_ctor(library_path=None):
        if library_path is not None:
            raise OSError(f"cannot open shared object file: {library_path}")
        return fake_nccl

    lib_path = "/nonexistent/libnccl.so.missing" if rank == failing_rank else None
    try:
        if group_mode == "stateless":
            pg = StatelessProcessGroup.create(
                host="127.0.0.1",
                port=port,
                rank=rank,
                world_size=world_size,
                store_timeout=3,
            )
        else:
            os.environ["GLOO_SOCKET_IFNAME"] = "lo"
            torch.distributed.init_process_group(
                "gloo",
                init_method=f"tcp://127.0.0.1:{port}",
                rank=rank,
                world_size=world_size,
                timeout=timedelta(seconds=3),
            )
            if group_mode == "gloo_default":
                pg = None
            else:
                pg = torch.distributed.new_group(
                    list(range(world_size)),
                    backend="gloo",
                    timeout=timedelta(seconds=3),
                )

        with contextlib.ExitStack() as stack:
            stack.enter_context(
                patch(
                    "vllm.distributed.device_communicators.pynccl.NCCLLibrary",
                    side_effect=fake_nccl_ctor,
                )
            )
            stack.enter_context(
                patch(
                    "vllm.distributed.device_communicators.pynccl._warmup_deferred",
                    return_value=True,
                )
            )
            if group_mode == "stateless" and delay_rank1_last_recv and rank == 1:
                orig_broadcast_obj = StatelessProcessGroup.broadcast_obj

                def delayed_broadcast_obj(self_pg, obj, src):
                    if src == world_size - 1:
                        time.sleep(0.2)
                    return orig_broadcast_obj(self_pg, obj, src)

                stack.enter_context(
                    patch.object(
                        StatelessProcessGroup,
                        "broadcast_obj",
                        delayed_broadcast_obj,
                    )
                )

            comm = PyNcclCommunicator(
                pg, device=torch.device("cpu"), library_path=lib_path
            )
            available = comm.available
            disabled = comm.disabled
            comm_handle = getattr(comm, "comm", None)
            init_rank_calls = list(fake_nccl.init_rank_calls)
            if drop_pg_on_rank0 and rank == 0:
                # Simulate caller immediately unwinding on failure (e.g.
                # stateless_init_process_group raising RuntimeError), which
                # tears down rank 0's TCPStore server.
                del comm
                del pg
                gc.collect()
            q.put((rank, "OK", available, disabled, comm_handle, init_rank_calls))
    except Exception as exc:
        q.put((rank, f"ERR:{type(exc).__name__}:{exc}", None, None, None, []))
    finally:
        if group_mode != "stateless" and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


def _run_pynccl_consensus_workers(
    world_size: int,
    group_mode: str,
    failing_rank: int | None,
    drop_pg_on_rank0: bool = False,
    delay_rank1_last_recv: bool = False,
    deadline_s: float = 60.0,
) -> dict[int, tuple]:
    import multiprocessing
    import time

    from vllm.utils.network_utils import get_open_port

    ctx = multiprocessing.get_context("spawn")
    q = ctx.Queue()
    port = get_open_port()
    procs = [
        ctx.Process(
            target=_pynccl_init_consensus_worker,
            args=(
                r,
                world_size,
                port,
                group_mode,
                failing_rank,
                drop_pg_on_rank0,
                delay_rank1_last_recv,
                q,
            ),
        )
        for r in range(world_size)
    ]
    for p in procs:
        p.start()

    results = {}
    deadline = time.monotonic() + deadline_s
    while len(results) < world_size and time.monotonic() < deadline:
        try:
            item = q.get(timeout=0.5)
            results[item[0]] = item[1:]
        except Exception:
            pass

    for p in procs:
        p.join(timeout=5)
        if p.is_alive():
            p.terminate()
            p.join()

    assert set(results.keys()) == set(range(world_size)), (
        f"Missing rank results: {results}"
    )
    return results


@pytest.mark.parametrize("group_mode", ["gloo", "gloo_default", "stateless"])
@pytest.mark.parametrize("failing_rank", [0, 1])
def test_pynccl_init_asymmetric_nccl_load_failure_no_deadlock(
    group_mode: str, failing_rank: int
):
    """All ranks must coordinate and disable PyNcclCommunicator when any rank
    fails to load NCCLLibrary, instead of deadlocking in broadcast or init."""
    results = _run_pynccl_consensus_workers(
        world_size=2,
        group_mode=group_mode,
        failing_rank=failing_rank,
    )
    for r in (0, 1):
        status, available, disabled, comm_handle, init_rank_calls = results[r]
        assert status == "OK", f"rank {r} failed: {status}"
        assert available is False
        assert disabled is True
        assert comm_handle is None
        assert init_rank_calls == []


def test_pynccl_init_stateless_world_size_3_teardown_no_error():
    """On StatelessProcessGroup with world_size >= 3, rank 0 must synchronize
    via barrier before returning on NCCL load failure so tearing down TCPStore
    does not fail intermediate ranks still reading all_gather_obj."""
    results = _run_pynccl_consensus_workers(
        world_size=3,
        group_mode="stateless",
        failing_rank=2,
        drop_pg_on_rank0=True,
        delay_rank1_last_recv=True,
    )
    for r in (0, 1, 2):
        status, available, disabled, comm_handle, init_rank_calls = results[r]
        assert status == "OK", f"rank {r} failed: {status}"
        assert available is False
        assert disabled is True
        assert comm_handle is None
        assert init_rank_calls == []


@pytest.mark.parametrize("group_mode", ["gloo", "gloo_default", "stateless"])
def test_pynccl_init_consensus_all_ok_reaches_comm_init(group_mode: str):
    """When all ranks load NCCLLibrary, consensus succeeds and every rank
    receives rank 0's unique_id and enters ncclCommInitRank."""
    results = _run_pynccl_consensus_workers(
        world_size=2,
        group_mode=group_mode,
        failing_rank=None,
    )
    expected_uid = [(_FakeNcclLibrary.UNIQUE_ID_SEED + i) % 127 for i in range(128)]
    for r in (0, 1):
        status, available, disabled, comm_handle, init_rank_calls = results[r]
        assert status == "OK", f"rank {r} failed: {status}"
        assert available is True
        assert disabled is False
        assert comm_handle == f"fake_comm_{r}"
        assert init_rank_calls == [(2, expected_uid, r)]
