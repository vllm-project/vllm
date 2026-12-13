# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import ray
import torch
import torch.distributed as dist

from vllm.distributed.parallel_state import get_tp_group, graph_capture
from vllm.platforms import current_platform

from ..utils import (
    cuda_communicator,
    ensure_model_parallel_initialized,
    init_test_distributed_environment,
    multi_process_parallel,
)

DTYPES = [torch.bfloat16, torch.float16, torch.float32]
# Up to the 64 KiB cutoff: 1, 3 and 16 decode tokens at hidden size 2048 in bf16.
NBYTES = [16, 4096, 12288, 40960, 65536]


def _nccl(inputs, group):
    refs = [x.clone() for x in inputs]
    for ref in refs:
        dist.all_reduce(ref, group=group)
    return refs


@ray.remote(num_gpus=1, max_calls=1)
def pinned_host_allreduce(monkeypatch, tp_size, pp_size, rank, distributed_init_port):
    with monkeypatch.context() as m:
        m.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        m.setenv("VLLM_ALLREDUCE_USE_PINNED_HOST", "1")
        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        group = get_tp_group()
        comm = cuda_communicator(group).pinned_host_ar_comm
        # Needs no peer access, so it is built on any two GPUs of one node.
        assert comm is not None and not comm.disabled
        gen = torch.Generator(device=device).manual_seed(rank)

        def inputs():
            return [
                torch.randn(n // d.itemsize, generator=gen, device=device).to(d)
                for d in DTYPES
                for n in NBYTES
            ]

        # Two-rank sums are one fp32 add rounded once, so results must equal
        # NCCL's bit for bit. Back to back with rank 1 late now and then, so
        # the peer is sometimes one call ahead.
        xs = inputs()
        assert all(comm.should_use(x) for x in xs)
        refs = _nccl(xs, group.device_group)
        outs = []
        for i, x in enumerate(3 * xs):
            if rank == 1 and i % 5 == 0:
                a = torch.ones(4096, 4096, device=device, dtype=torch.bfloat16)
                a = a @ a
            outs.append(comm.all_reduce(x))
        for out, ref in zip(outs, 3 * refs):
            assert torch.equal(out, ref)

        static = inputs()
        with graph_capture(device=device) as ctx:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=ctx.stream):
                outs = [comm.all_reduce(x) for x in static]
        for _ in range(2):
            for x, new in zip(static, inputs()):
                x.copy_(new)
            refs = _nccl(static, group.device_group)
            graph.replay()
            for out, ref in zip(outs, refs):
                assert torch.equal(out, ref)

        # Larger, odd-sized and strided inputs stay on NCCL.
        assert not comm.should_use(torch.empty(comm.MAX_SIZE // 2 + 8, device=device))
        assert not comm.should_use(xs[1][:-1])
        assert not comm.should_use(xs[2].view(-1, 8).t())
        # An offset view is copied: the path must not depend on the address.
        x = torch.randn(1028, generator=gen, device=device).bfloat16()[4:]
        assert x.data_ptr() % 16 and comm.should_use(x)
        assert torch.equal(comm.all_reduce(x), _nccl([x], group.device_group)[0])


@pytest.mark.skipif(
    not current_platform.is_cuda() or torch.accelerator.device_count() < 2,
    reason="Needs two CUDA GPUs.",
)
def test_pinned_host_allreduce(monkeypatch: pytest.MonkeyPatch):
    multi_process_parallel(monkeypatch, 2, 1, pinned_host_allreduce)


@pytest.mark.parametrize("fails", [False, True])
def test_graph_capture_orders_caller_stream_after_capture_stream(monkeypatch, fails):
    # Eager warmups on the capture stream may still run when graph_capture()
    # exits; later calls on the caller's stream (or a stream created after it)
    # must not overlap them, or two calls would share one sequence number.
    from contextlib import nullcontext
    from unittest.mock import Mock

    from vllm.distributed.parallel_state import GraphCaptureContext, GroupCoordinator

    curr, capture = Mock(name="curr"), Mock(name="capture")
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_: curr)
    monkeypatch.setattr(torch.cuda, "stream", lambda _stream: nullcontext())
    group = GroupCoordinator.__new__(GroupCoordinator)
    group.device_communicator = None

    with (
        pytest.raises(RuntimeError) if fails else nullcontext(),
        group.graph_capture(GraphCaptureContext(capture)),
    ):
        capture.wait_stream.assert_called_once_with(curr)
        curr.wait_stream.assert_not_called()
        if fails:
            raise RuntimeError
    if fails:
        curr.wait_stream.assert_not_called()
    else:
        curr.wait_stream.assert_called_once_with(capture)

    # Capturing on the caller's own stream needs no ordering.
    curr.reset_mock()
    with group.graph_capture(GraphCaptureContext(curr)):
        pass
    curr.wait_stream.assert_not_called()
