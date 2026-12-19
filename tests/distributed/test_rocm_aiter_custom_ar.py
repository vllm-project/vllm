# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes

import pytest
import ray
import torch
import torch.distributed as dist

from vllm._aiter_ops import is_aiter_found, rocm_aiter_ops
from vllm.device_allocator import alloc_conf
from vllm.distributed.communication_op import (
    tensor_model_parallel_all_reduce,
    tensor_model_parallel_reduce_scatter,
)
from vllm.distributed.device_communicators.cuda_wrapper import find_loaded_library
from vllm.distributed.parallel_state import (
    GraphCaptureContext,
    get_dp_group,
    get_tp_group,
    graph_capture,
)
from vllm.envs import disable_envs_cache
from vllm.platforms import current_platform

from ..utils import (
    assert_rocm_custom_allreduce_backend_state,
    cuda_communicator,
    ensure_model_parallel_initialized,
    init_test_distributed_environment,
    multi_gpu_test,
    multi_process_parallel,
)

pytestmark = pytest.mark.skipif(
    not current_platform.is_rocm(),
    reason="ROCm-only AITER custom allreduce tests",
)

test_cases = [
    ((2, 7168), torch.float16),
    ((2, 7168), torch.bfloat16),
    ((128, 8192), torch.float16),
    ((128, 8192), torch.bfloat16),
]


def _configure_aiter_custom_ar_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_CUSTOM_AR", "1")
    monkeypatch.setenv("VLLM_ROCM_QUICK_REDUCE_QUANTIZATION", "NONE")
    disable_envs_cache()
    rocm_aiter_ops.refresh_env_variables()


def _assert_aiter_handles_input(inp: torch.Tensor) -> None:
    aiter_ar_comm = cuda_communicator(get_tp_group()).aiter_ar_comm
    assert aiter_ar_comm is not None
    assert aiter_ar_comm.should_custom_ar(inp), (
        f"AITER CustomAllreduce does not support input shape {inp.shape}."
    )


@ray.remote(num_gpus=1, max_calls=1)
def graph_allreduce(
    monkeypatch: pytest.MonkeyPatch,
    tp_size,
    pp_size,
    rank,
    distributed_init_port,
) -> None:
    with monkeypatch.context() as m:
        _configure_aiter_custom_ar_env(m)

        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        assert_rocm_custom_allreduce_backend_state(True, "NONE")
        group = get_tp_group().device_group

        # A small all_reduce for warmup.
        # this is needed because device communicators might be created lazily
        # (e.g. NCCL). This will ensure that the communicator is initialized
        # before any communication happens, so that this group can be used for
        # graph capture immediately.
        data = torch.zeros(1)
        data = data.to(device=device)
        dist.all_reduce(data, group=group)
        torch.accelerator.synchronize()
        del data

        for shape, dtype in test_cases:
            with graph_capture(device=device) as graph_capture_context:
                inp = torch.ones(shape, dtype=dtype, device=device)
                _assert_aiter_handles_input(inp)
                expected = inp * tp_size

                torch.accelerator.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=graph_capture_context.stream):
                    out = tensor_model_parallel_all_reduce(inp)

            graph.replay()
            torch.testing.assert_close(out, expected)


@ray.remote(num_gpus=1, max_calls=1)
def eager_allreduce(
    monkeypatch: pytest.MonkeyPatch,
    tp_size,
    pp_size,
    rank,
    distributed_init_port,
) -> None:
    with monkeypatch.context() as m:
        _configure_aiter_custom_ar_env(m)

        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        assert_rocm_custom_allreduce_backend_state(True, "NONE")

        for shape, dtype in test_cases:
            inp = torch.ones(shape, dtype=dtype, device=device)
            _assert_aiter_handles_input(inp)
            expected = inp * tp_size
            out = tensor_model_parallel_all_reduce(inp)
            torch.testing.assert_close(out, expected)

        # Raw FP8 bytes are reduced as int8, which AITER's kernel rejects.
        inp = torch.ones((2, 7168), dtype=torch.int8, device=device)
        aiter_ar_comm = cuda_communicator(get_tp_group()).aiter_ar_comm
        assert aiter_ar_comm is not None
        assert not aiter_ar_comm.should_custom_ar(inp)
        out = tensor_model_parallel_all_reduce(inp)
        torch.testing.assert_close(out, inp * tp_size)


@pytest.mark.skipif(not is_aiter_found(), reason="AITER is not installed")
@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize("tp_size", [2])
@pytest.mark.parametrize("pipeline_parallel_size", [1])
@pytest.mark.parametrize("test_target", [eager_allreduce, graph_allreduce])
def test_rocm_aiter_custom_allreduce(
    monkeypatch: pytest.MonkeyPatch,
    tp_size,
    pipeline_parallel_size,
    test_target,
):
    multi_process_parallel(monkeypatch, tp_size, pipeline_parallel_size, test_target)


def _num_memcpy_nodes(graph: torch.cuda.CUDAGraph) -> int:
    hip = ctypes.CDLL(find_loaded_library("libamdhip64"))
    handle = ctypes.c_void_p(graph.raw_cuda_graph())
    num = ctypes.c_size_t()
    assert hip.hipGraphGetNodes(handle, None, ctypes.byref(num)) == 0
    nodes = (ctypes.c_void_p * num.value)()
    assert hip.hipGraphGetNodes(handle, nodes, ctypes.byref(num)) == 0
    node_type = ctypes.c_int()
    count = 0
    for node in nodes:
        assert (
            hip.hipGraphNodeGetType(ctypes.c_void_p(node), ctypes.byref(node_type)) == 0
        )
        count += node_type.value == 1  # hipGraphNodeTypeMemcpy
    return count


@ray.remote(num_gpus=1, max_calls=1)
def graph_allreduce_expandable_segments(
    monkeypatch: pytest.MonkeyPatch,
    tp_size,
    pp_size,
    rank,
    distributed_init_port,
) -> None:
    with monkeypatch.context() as m:
        _configure_aiter_custom_ar_env(m)

        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        conf = alloc_conf.with_conf_flag(
            alloc_conf.current_alloc_conf(), alloc_conf.EXPANDABLE_SEGMENTS, True
        )
        alloc_conf.set_alloc_conf(conf)
        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        aiter_ar_comm = cuda_communicator(get_tp_group()).aiter_ar_comm
        assert aiter_ar_comm is not None
        assert aiter_ar_comm.registers_graph_buffers

        def capture_allreduce(capture_ctx) -> int:
            shape, dtype = (256, 8192), torch.bfloat16
            with capture_ctx as graph_capture_context:
                inp = torch.ones(shape, dtype=dtype, device=device)
                torch.accelerator.synchronize()
                graph = torch.cuda.CUDAGraph(keep_graph=True)
                with torch.cuda.graph(graph, stream=graph_capture_context.stream):
                    out = tensor_model_parallel_all_reduce(inp)
            graph.replay()
            torch.testing.assert_close(out, inp * tp_size)
            return _num_memcpy_nodes(graph)

        # Without the guard, AITER stages the VMM-backed input through a copy.
        unguarded = get_tp_group().graph_capture(
            GraphCaptureContext(torch.cuda.Stream(device=device))
        )
        assert capture_allreduce(unguarded) == 1
        assert capture_allreduce(graph_capture(device=device)) == 0
        assert alloc_conf.expandable_segments_enabled()


def _aiter_defers_capture_registration() -> bool:
    if not is_aiter_found():
        return False
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

    return getattr(CustomAllreduce, "defers_capture_registration", False)


@pytest.mark.skipif(not is_aiter_found(), reason="AITER is not installed")
def test_aiter_defers_capture_registration():
    """graph_capture() relies on this marker (ROCm/aiter#5799, AITER v0.1.26)."""
    assert _aiter_defers_capture_registration()


@pytest.mark.skipif(
    not _aiter_defers_capture_registration(),
    reason="AITER does not decide graph-buffer registration at capture time",
)
@multi_gpu_test(num_gpus=2)
def test_rocm_aiter_custom_allreduce_skips_copy_with_expandable_segments(
    monkeypatch: pytest.MonkeyPatch,
):
    multi_process_parallel(monkeypatch, 2, 1, graph_allreduce_expandable_segments)


def _get_aiter_ag_rs_comm():
    device_communicator = cuda_communicator(get_dp_group())
    assert device_communicator.use_aiter_ag_rs, (
        "AITER custom AG/RS was not enabled on the DP group."
    )
    aiter_comm = device_communicator.aiter_ar_comm
    assert aiter_comm is not None, "AITER custom AG/RS was not initialized."
    assert not aiter_comm.disabled, "AITER custom AG/RS is disabled."
    return aiter_comm


def _assert_aiter_handles_ag(aiter_comm, inp: torch.Tensor) -> None:
    assert aiter_comm.should_custom_ag(inp), (
        f"AITER custom all-gather does not support input shape {inp.shape}."
    )


def _assert_aiter_handles_rs(aiter_comm, inp: torch.Tensor) -> None:
    assert aiter_comm.should_custom_rs(inp, dim=0), (
        f"AITER custom reduce-scatter does not support input shape {inp.shape}."
    )


@ray.remote(num_gpus=1, max_calls=1)
def eager_ag_rs(
    monkeypatch: pytest.MonkeyPatch,
    tp_size,
    pp_size,
    rank,
    distributed_init_port,
    data_parallel_size,
    data_parallel_master_port,
) -> None:
    with monkeypatch.context() as m:
        _configure_aiter_custom_ar_env(m)

        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(
            tp_size,
            pp_size,
            rank,
            distributed_init_port,
            data_parallel_size=data_parallel_size,
            data_parallel_master_port=data_parallel_master_port,
        )

        dp_group = get_dp_group()
        group = dp_group.device_group
        dp_world = dp_group.world_size
        aiter_comm = _get_aiter_ag_rs_comm()

        for shape, dtype in test_cases:
            num_tokens, hidden = shape

            # all-gather: each rank contributes (num_tokens, hidden).
            inp = torch.ones(shape, dtype=dtype, device=device) * (rank + 1)
            _assert_aiter_handles_ag(aiter_comm, inp)
            expected = torch.empty(
                (num_tokens * dp_world, hidden), dtype=dtype, device=device
            )
            dist.all_gather_into_tensor(expected, inp, group=group)
            out = aiter_comm.custom_all_gather(inp, dim=0)
            assert out is not None
            torch.testing.assert_close(out, expected)

            # reduce-scatter: each rank contributes (num_tokens * dp, hidden).
            rs_in = torch.ones(
                (num_tokens * dp_world, hidden), dtype=dtype, device=device
            ) * (rank + 1)
            _assert_aiter_handles_rs(aiter_comm, rs_in)
            rs_expected = torch.empty((num_tokens, hidden), dtype=dtype, device=device)
            dist.reduce_scatter_tensor(rs_expected, rs_in, group=group)
            rs_out = torch.empty((num_tokens, hidden), dtype=dtype, device=device)
            aiter_comm.custom_reduce_scatter(rs_in, rs_out, dim=0)
            torch.testing.assert_close(rs_out, rs_expected)


@ray.remote(num_gpus=1, max_calls=1)
def graph_ag_rs(
    monkeypatch: pytest.MonkeyPatch,
    tp_size,
    pp_size,
    rank,
    distributed_init_port,
    data_parallel_size,
    data_parallel_master_port,
) -> None:
    with monkeypatch.context() as m:
        _configure_aiter_custom_ar_env(m)

        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(
            tp_size,
            pp_size,
            rank,
            distributed_init_port,
            data_parallel_size=data_parallel_size,
            data_parallel_master_port=data_parallel_master_port,
        )

        dp_group = get_dp_group()
        group = dp_group.device_group
        dp_world = dp_group.world_size
        aiter_comm = _get_aiter_ag_rs_comm()

        # Warmup so DP comms is initialized before graph capture
        data = torch.zeros(1, device=device)
        dist.all_reduce(data, group=group)
        torch.accelerator.synchronize()
        del data

        for shape, dtype in test_cases:
            num_tokens, hidden = shape

            # all-gather under graph capture.
            inp = torch.ones(shape, dtype=dtype, device=device) * (rank + 1)
            _assert_aiter_handles_ag(aiter_comm, inp)
            ag_expected = torch.empty(
                (num_tokens * dp_world, hidden), dtype=dtype, device=device
            )
            dist.all_gather_into_tensor(ag_expected, inp, group=group)
            with graph_capture(device=device) as graph_capture_context:
                torch.accelerator.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=graph_capture_context.stream):
                    ag_out = aiter_comm.custom_all_gather(inp, dim=0)
            graph.replay()
            torch.testing.assert_close(ag_out, ag_expected)

            # reduce-scatter under graph capture.
            rs_in = torch.ones(
                (num_tokens * dp_world, hidden), dtype=dtype, device=device
            ) * (rank + 1)
            _assert_aiter_handles_rs(aiter_comm, rs_in)
            rs_expected = torch.empty((num_tokens, hidden), dtype=dtype, device=device)
            dist.reduce_scatter_tensor(rs_expected, rs_in, group=group)
            rs_out = torch.empty((num_tokens, hidden), dtype=dtype, device=device)
            with graph_capture(device=device) as graph_capture_context:
                torch.accelerator.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=graph_capture_context.stream):
                    aiter_comm.custom_reduce_scatter(rs_in, rs_out, dim=0)
            graph.replay()
            torch.testing.assert_close(rs_out, rs_expected)


@pytest.mark.skipif(not is_aiter_found(), reason="AITER is not installed")
@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize("tp_size", [1])
@pytest.mark.parametrize("pipeline_parallel_size", [1])
@pytest.mark.parametrize("data_parallel_size", [2])
@pytest.mark.parametrize("test_target", [eager_ag_rs, graph_ag_rs])
def test_rocm_aiter_custom_ag_rs(
    monkeypatch: pytest.MonkeyPatch,
    tp_size,
    pipeline_parallel_size,
    data_parallel_size,
    test_target,
):
    multi_process_parallel(
        monkeypatch,
        tp_size,
        pipeline_parallel_size,
        test_target,
        data_parallel_size=data_parallel_size,
    )


tp_reduce_scatter_cases = [
    ((64, 2560), torch.bfloat16),
    ((64, 2560), torch.float16),
    ((128, 8192), torch.bfloat16),
]


def _tp_reduce_scatter_inputs(shape, dtype, tp_size, device) -> list[torch.Tensor]:
    """Every rank's input. Small integers keep each sum exact in bf16/fp16, so
    the comparison needs no tolerance."""
    values = torch.arange(shape[0] * shape[1], device=device)
    return [
        (values * (rank + 1) % 13 + rank).reshape(shape).to(dtype)
        for rank in range(tp_size)
    ]


def _scatter_chunk(inputs: list[torch.Tensor], rank: int) -> torch.Tensor:
    total = sum(inp.float() for inp in inputs)
    return total.to(inputs[0].dtype).chunk(len(inputs))[rank]


def _count_tp_reduce_scatters(comm) -> dict[str, int]:
    """Count the AITER and pynccl reduce-scatter launches of a TP communicator
    while calling through, so a test sees which kernel produced the result."""
    calls = {"aiter": 0, "pynccl": 0}

    def count(owner, name: str, key: str) -> None:
        real = getattr(owner, name)

        def counted(*args, **kwargs):
            calls[key] += 1
            return real(*args, **kwargs)

        setattr(owner, name, counted)

    count(comm.aiter_ar_comm, "reduce_scatter_unreg", "aiter")
    count(comm.pynccl_comm, "reduce_scatter", "pynccl")
    return calls


def _get_tp_reduce_scatter_comm():
    comm = get_tp_group().device_communicator
    assert comm.use_aiter_tp_reduce_scatter, (
        "AITER TP reduce-scatter was not enabled on the TP group."
    )
    assert comm.aiter_ar_comm is not None and not comm.aiter_ar_comm.disabled
    return comm


@ray.remote(num_gpus=1, max_calls=1)
def eager_tp_reduce_scatter(
    monkeypatch: pytest.MonkeyPatch,
    tp_size,
    pp_size,
    rank,
    distributed_init_port,
) -> None:
    with monkeypatch.context() as m:
        _configure_aiter_custom_ar_env(m)

        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        comm = _get_tp_reduce_scatter_comm()
        calls = _count_tp_reduce_scatters(comm)

        for shape, dtype in tp_reduce_scatter_cases:
            inputs = _tp_reduce_scatter_inputs(shape, dtype, tp_size, device)
            assert comm.aiter_ar_comm.should_custom_rs(inputs[rank], 0)
            calls.update(aiter=0, pynccl=0)
            out = tensor_model_parallel_reduce_scatter(inputs[rank], 0)
            torch.testing.assert_close(
                out, _scatter_chunk(inputs, rank), rtol=0, atol=0
            )
            assert calls == {"aiter": 1, "pynccl": 0}, (calls, shape, dtype)


@ray.remote(num_gpus=1, max_calls=1)
def graph_tp_reduce_scatter(
    monkeypatch: pytest.MonkeyPatch,
    tp_size,
    pp_size,
    rank,
    distributed_init_port,
) -> None:
    with monkeypatch.context() as m:
        _configure_aiter_custom_ar_env(m)

        device = torch.device(f"cuda:{rank}")
        torch.accelerator.set_device_index(device)
        conf = alloc_conf.with_conf_flag(
            alloc_conf.current_alloc_conf(), alloc_conf.EXPANDABLE_SEGMENTS, True
        )
        alloc_conf.set_alloc_conf(conf)
        init_test_distributed_environment(tp_size, pp_size, rank, distributed_init_port)
        ensure_model_parallel_initialized(tp_size, pp_size)
        comm = _get_tp_reduce_scatter_comm()
        calls = _count_tp_reduce_scatters(comm)

        for shape, dtype in tp_reduce_scatter_cases:
            inputs = _tp_reduce_scatter_inputs(shape, dtype, tp_size, device)
            inp = inputs[rank].clone()
            # Warmup, so the lazily created communicators exist before capture.
            tensor_model_parallel_reduce_scatter(inp, 0)
            calls.update(aiter=0, pynccl=0)
            with graph_capture(device=device) as graph_capture_context:
                torch.accelerator.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=graph_capture_context.stream):
                    out = tensor_model_parallel_reduce_scatter(inp, 0)
            assert calls == {"aiter": 1, "pynccl": 0}, (calls, shape, dtype)
            graph.replay()
            torch.testing.assert_close(
                out, _scatter_chunk(inputs, rank), rtol=0, atol=0
            )

            # A replay stages the input again: new contents in the same buffer.
            flipped = [x.flip(0) for x in inputs]
            inp.copy_(flipped[rank])
            graph.replay()
            torch.testing.assert_close(
                out, _scatter_chunk(flipped, rank), rtol=0, atol=0
            )
            assert not torch.equal(_scatter_chunk(inputs, rank), out)


@pytest.mark.skipif(not is_aiter_found(), reason="AITER is not installed")
@multi_gpu_test(num_gpus=2)
@pytest.mark.parametrize("tp_size", [2])
@pytest.mark.parametrize("pipeline_parallel_size", [1])
@pytest.mark.parametrize(
    "test_target", [eager_tp_reduce_scatter, graph_tp_reduce_scatter]
)
def test_rocm_aiter_tp_reduce_scatter(
    monkeypatch: pytest.MonkeyPatch,
    tp_size,
    pipeline_parallel_size,
    test_target,
):
    multi_process_parallel(monkeypatch, tp_size, pipeline_parallel_size, test_target)
