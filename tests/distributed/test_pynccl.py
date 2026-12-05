# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
import time

import multiprocess as mp
import numpy as np
import pytest
import torch
import torch.distributed

import vllm.envs as envs
from tests.utils import ensure_current_vllm_config
from vllm.distributed.communication_op import tensor_model_parallel_all_reduce  # noqa
from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator
from vllm.distributed.device_communicators.pynccl_wrapper import NCCLLibrary
from vllm.distributed.parallel_state import (
    destroy_model_parallel,
    ensure_model_parallel_initialized,
    get_tp_group,
    get_world_group,
    graph_capture,
    init_distributed_environment,
)
from vllm.platforms import current_platform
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


@torch.inference_mode()
def run_rma_sampled_fifo(group, device, max_num_reqs=1024):
    """Slot reuse preserves varying payloads and copies out before returning credit."""
    from vllm.distributed.device_communicators.nccl_rma import NcclRmaSampledRelay

    world_size = torch.distributed.get_world_size(group)
    relay = NcclRmaSampledRelay(
        group, device, max_num_reqs=max_num_reqs, depth=world_size + 2
    )
    main = torch.cuda.current_stream(device)
    ranks = torch.distributed.get_process_group_ranks(group)
    slow_rank = world_size - 2
    marker = torch.zeros(1, dtype=torch.int32)
    if not relay.is_sender:
        with pytest.raises(ValueError, match="exceeds"):
            relay.post_recv(max_num_reqs + 1, 1, False, main)
        for sample_len, recv_drafts in ((2, False), (1, True)):
            with pytest.raises(ValueError, match="drafts"):
                relay.post_recv(1, sample_len, recv_drafts, main)
    with pytest.raises(NotImplementedError, match="drafts"):
        relay.post_send_drafts(torch.empty(1, 1, device=device), main)
    # Establish lazy RMA connections before deliberately withholding a receive.
    if relay.is_sender:
        relay.post_send(
            torch.zeros((1, 1), dtype=torch.int64, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
            main,
        )
    else:
        _, _, _, ready = relay.post_recv(1, 1, False, main)
        ready.synchronize()
    torch.distributed.barrier(group)
    received = []
    for step in range(40):
        if step % 7 == 0:
            continue  # All PP stages skip steps without sampled outputs.
        n = (1, max_num_reqs, 17, 3)[step % 4]
        if relay.is_sender:
            tokens = torch.full((n, 1), step, dtype=torch.int64, device=device)
            counts = torch.full((n,), step + 1, dtype=torch.int32, device=device)
            rejected = torch.full((n,), -step, dtype=torch.int32, device=device)
            relay.post_send(tokens, counts, rejected, main)
            del tokens, counts, rejected
            if relay.sequence == relay.depth + 2:
                # Fast receivers have returned all credits; the last receiver
                # has not read the next slot. Its credit must gate slot reuse.
                for peer in range(slow_rank):
                    torch.distributed.recv(marker, src=ranks[peer], group=group)
                reused = relay.stream.record_event()
                deadline = time.monotonic() + 0.1
                while time.monotonic() < deadline:
                    assert not reused.query()
                    time.sleep(0.001)
                torch.distributed.send(marker, dst=ranks[slow_rank], group=group)
        else:
            if relay.comm.rank == slow_rank and relay.sequence == 1:
                torch.distributed.recv(marker, src=ranks[-1], group=group)
            tokens, combined, _, event = relay.post_recv(n, 1, False, main)
            received.append((step, tokens, combined, event))
            if relay.comm.rank != slow_rank and relay.sequence == relay.depth + 1:
                event.synchronize()
                torch.distributed.send(marker, dst=ranks[-1], group=group)
    for step, tokens, combined, event in received:
        main.wait_event(event)
        assert torch.all(tokens == step).item()
        assert torch.all(combined[0] == step + 1).item()
        assert torch.all(combined[1] == -step).item()
    relay.close()
    relay.close()
    if not relay.is_sender:
        with pytest.raises(RuntimeError, match="closed"):
            relay.post_recv(1, 1, False, main)


@worker_fn_wrapper
def rma_sampled_fifo_worker():
    for max_num_reqs in (17, 1024):
        run_rma_sampled_fifo(
            get_world_group().cpu_group, get_world_group().device, max_num_reqs
        )
    for recv_steps in (1, 3):
        run_rma_sampled_fifo_mismatched_close(
            get_world_group().cpu_group, get_world_group().device, recv_steps
        )
    os.environ["VLLM_PP_SAMPLED_BROADCAST"] = "rma"
    with ensure_current_vllm_config():
        ensure_model_parallel_initialized(1, get_world_group().world_size)
    run_sampled_pp_handler(get_world_group().device)
    destroy_model_parallel()
    if get_world_group().world_size == 4:
        with ensure_current_vllm_config():
            ensure_model_parallel_initialized(2, 2)
        run_sampled_pp_handler(get_world_group().device)
        destroy_model_parallel()


@torch.inference_mode()
def run_rma_sampled_fifo_mismatched_close(group, device, recv_steps):
    """Close rejects a missing/extra receive before waiting on pending GPU work."""
    from vllm.distributed.device_communicators.nccl_rma import NcclRmaSampledRelay

    world_size = torch.distributed.get_world_size(group)
    relay = NcclRmaSampledRelay(group, device, max_num_reqs=1, depth=4)
    main = torch.cuda.current_stream(device)
    received = []

    def submit(step):
        if relay.is_sender:
            relay.post_send(
                torch.full((1, 1), step, dtype=torch.int64, device=device),
                torch.ones(1, dtype=torch.int32, device=device),
                torch.zeros(1, dtype=torch.int32, device=device),
                main,
            )
        else:
            received.append((step, *relay.post_recv(1, 1, False, main)))

    steps = recv_steps if relay.comm.rank == world_size - 2 else 2
    for step in range(steps):
        submit(step)
    with pytest.raises(RuntimeError, match="Mismatched RMA send/receive counts"):
        relay.close()
    # Complete the deliberately omitted operations so the test can release its
    # resources. The failed close must not have freed a live window.
    for step in range(steps, max(2, recv_steps)):
        submit(step)
    relay.close()
    for step, tokens, counts, _, event in received:
        main.wait_event(event)
        assert torch.all(tokens == step).item()
        assert torch.all(counts[0] == 1).item()
        assert torch.all(counts[1] == 0).item()


@torch.inference_mode()
def run_sampled_pp_handler(device, num_speculative_steps=0):
    """Each non-last stage consumes the matching output exactly PP steps later."""
    from vllm.distributed.parallel_state import get_pp_group
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
    from vllm.v1.worker.gpu.pp_utils import PPHandler, _CpuSampledRelay

    pp_group = get_pp_group()
    pp_size = pp_group.world_size
    handler = PPHandler(17, num_speculative_steps, device)
    backend = envs.VLLM_PP_SAMPLED_BROADCAST
    expected = {
        "nccl": "_NcclSampledRelay",
        "cpu": "_NcclSampledRelay" if num_speculative_steps else "_CpuSampledRelay",
        "rma": "NcclRmaSampledRelay",
    }[backend]
    assert type(handler.relay).__name__ == expected
    assert not hasattr(handler, "broadcast_group")
    assert not hasattr(handler, "broadcast_stream")
    buffers = InputBuffers(17, 17, device)

    def check(step, result):
        if step < 0 or step % 5 == 0:
            assert result is None
        else:
            assert result is not None
            assert torch.all(result["sampled_tokens"] == step).item(), (
                step,
                result["sampled_tokens"].cpu().tolist(),
            )
            assert torch.all(result["num_sampled"] == 1).item()
            assert torch.all(result["num_rejected"] == 0).item()
            if num_speculative_steps:
                assert torch.all(result["draft_tokens"] == step + 100).item()

    for step in range(30):
        if not handler.is_last_rank:
            check(step - pp_size, handler.get_prev_sampled_outputs())
        n = (1, 17, 3)[step % 3]
        batch = InputBatch.make_dummy(n, n, buffers)
        batch.num_draft_tokens = num_speculative_steps
        if step % 5 == 0:
            batch.prefill_len_np[:] = 100
        if step == 1:
            with pytest.raises(AssertionError):
                if handler.is_last_rank:
                    handler.receive(batch, False)
                else:
                    handler.broadcast(
                        torch.zeros((n, 1), dtype=torch.int64, device=device),
                        torch.ones(n, dtype=torch.int32, device=device),
                        torch.zeros(n, dtype=torch.int32, device=device),
                        batch,
                    )
        if handler.is_last_rank:
            handler.broadcast(
                torch.full(
                    (n, num_speculative_steps + 1),
                    step,
                    dtype=torch.int64,
                    device=device,
                ),
                torch.ones(n, dtype=torch.int32, device=device),
                torch.zeros(n, dtype=torch.int32, device=device),
                batch,
            )
            if num_speculative_steps:
                handler.broadcast_drafts(
                    torch.full(
                        (n, num_speculative_steps),
                        step + 100,
                        dtype=torch.int64,
                        device=device,
                    )
                )
        else:
            if (
                isinstance(handler.relay, _CpuSampledRelay)
                and step == 1
                and pp_group.rank_in_group == pp_size - 2
            ):
                # Delay one receiver until the sender has queued the broadcast.
                torch.distributed.recv(
                    torch.zeros(1), src=pp_group.last_rank, group=pp_group.cpu_group
                )
            handler.receive(batch, bool(num_speculative_steps))
        if (
            isinstance(handler.relay, _CpuSampledRelay)
            and step == 1
            and handler.is_last_rank
        ):
            torch.distributed.send(
                torch.zeros(1), dst=pp_group.ranks[-2], group=pp_group.cpu_group
            )
    # Close must drain queued CPU transfers before their buffers/groups go away.
    handler.close()
    handler.close()
    if isinstance(handler.relay, _CpuSampledRelay):
        assert not handler.relay.thread.is_alive()
        with pytest.raises(RuntimeError, match="closed"):
            if handler.is_last_rank:
                handler.broadcast(
                    torch.zeros((n, 1), dtype=torch.int64, device=device),
                    torch.ones(n, dtype=torch.int32, device=device),
                    torch.zeros(n, dtype=torch.int32, device=device),
                    batch,
                )
            else:
                handler.receive(batch, False)
    if not handler.is_last_rank:
        for step in range(30 - pp_size, 30):
            check(step, handler.get_prev_sampled_outputs())
    if hasattr(handler.relay, "group"):
        torch.distributed.destroy_process_group(handler.relay.group)


@worker_fn_wrapper
def sampled_fifo_worker():
    world_size = get_world_group().world_size
    for tp_size, pp_size in [(1, world_size)] + ([(2, 2)] if world_size == 4 else []):
        with ensure_current_vllm_config():
            ensure_model_parallel_initialized(tp_size, pp_size)
        for _ in range(3):
            run_sampled_pp_handler(get_world_group().device)
        run_sampled_pp_handler(get_world_group().device, num_speculative_steps=2)
        destroy_model_parallel()


@pytest.mark.skipif(not current_platform.is_cuda(), reason="Requires CUDA")
@pytest.mark.parametrize("backend", ["nccl", "cpu"])
@pytest.mark.parametrize(
    "world_size",
    [
        pytest.param(
            size,
            marks=pytest.mark.skipif(
                torch.accelerator.device_count() < size,
                reason=f"Need at least {size} GPUs",
            ),
        )
        for size in (2, 3, 4)
    ],
)
def test_sampled_fifo(world_size, backend, monkeypatch):
    monkeypatch.setenv("VLLM_PP_SAMPLED_BROADCAST", backend)
    distributed_run(sampled_fifo_worker, world_size)


@pytest.mark.skipif(
    not current_platform.is_cuda()
    or torch.accelerator.device_count() < 2
    or torch.cuda.get_device_capability()[0] < 9,
    reason="RMA windows require CUDA GPUs with symmetric allocation support",
)
@pytest.mark.parametrize(
    "world_size",
    [
        pytest.param(
            size,
            marks=pytest.mark.skipif(
                torch.accelerator.device_count() < size,
                reason=f"Need at least {size} GPUs",
            ),
        )
        for size in (2, 3, 4)
    ],
)
def test_pynccl_rma_sampled_fifo(world_size):
    distributed_run(rma_sampled_fifo_worker, world_size)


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


@pytest.mark.parametrize(
    "version,missing,error",
    [
        (22807, None, "requires NCCL >= 2.29"),
        (22900, None, None),
        (23007, None, None),
        *[
            (23007, name, name)
            for name in (
                "ncclMemAlloc",
                "ncclMemFree",
                "ncclPutSignal",
                "ncclSignal",
                "ncclWaitSignal",
            )
        ],
    ],
)
def test_nccl_rma_compatibility(monkeypatch, tmp_path, version, missing, error):
    """Optional RMA exports must not prevent ordinary NCCL library use."""
    import ctypes
    from unittest.mock import Mock

    from vllm.distributed.device_communicators.pynccl_wrapper import ncclUniqueId

    # Stub only the external shared library, keeping the real loader and checks.
    native = Mock(spec=[f.name for f in NCCLLibrary.exported_functions])
    if missing:
        delattr(native, missing)

    def get_version(ptr):
        ctypes.cast(ptr, ctypes.POINTER(ctypes.c_int))[0] = version
        return 0

    def get_uid(ptr):
        ctypes.cast(ptr, ctypes.POINTER(ncclUniqueId))[0].internal[0] = 42
        return 0

    native.ncclGetVersion.side_effect = get_version
    native.ncclGetUniqueId.side_effect = get_uid
    monkeypatch.setattr(ctypes, "CDLL", lambda _: native)
    path = str(tmp_path / "libnccl.so")
    try:
        # Both the initial load and a cached load must expose the same capability.
        for _ in range(2):
            lib = NCCLLibrary(path)
            assert lib.ncclGetUniqueId().internal[0] == 42
            if error:
                with pytest.raises(RuntimeError, match=error):
                    lib.require_rma_support()
            else:
                lib.require_rma_support()
    finally:
        NCCLLibrary.path_to_dict_mapping.pop(path, None)
        NCCLLibrary.path_to_library_cache.pop(path, None)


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
