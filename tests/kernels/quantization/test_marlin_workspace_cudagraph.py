# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import ctypes
import gc

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.distributed.device_communicators.cuda_wrapper import CudaRTLibrary
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    MARLIN_MAX_BLOCKS_PER_SM,
    _allocate_outside_graph_capture,
    get_marlin_workspace,
    marlin_permute_scales,
)
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import current_stream
from vllm.v1.worker import workspace

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.has_device_capability(80),
    reason="Marlin requires CUDA compute capability 8.0 or higher",
)

M, K, N, GROUP_SIZE = 16, 1024, 1024, 128


def _collect():
    torch.accelerator.synchronize()
    gc.collect()
    torch.accelerator.empty_cache()


@pytest.fixture
def device():
    workspace.reset_workspace_manager()
    device = torch.device("cuda", torch.accelerator.current_device_index())
    workspace.init_workspace_manager(device, num_lanes=2)
    try:
        yield device
    finally:
        workspace.reset_workspace_manager()
        _collect()


@pytest.fixture
def marlin(device):
    assert current_stream() == torch.cuda.current_stream()
    rng = torch.Generator(device=device).manual_seed(77119)
    packed = torch.randint(
        -(2**31), 2**31, (K // 8, N), device=device, dtype=torch.int32, generator=rng
    )
    weight = ops.gptq_marlin_repack(packed, K, N, 4)
    scales = torch.full((K // GROUP_SIZE, N), 0.01, device=device, dtype=torch.float16)
    scales = marlin_permute_scales(scales, K, N, GROUP_SIZE)
    x = torch.randn(M, K, device=device, dtype=torch.float16, generator=rng)

    def gemm(a):
        return torch.ops.vllm.marlin_gemm(
            a, weight, None, scales, None, None, None, scalar_types.uint4b8.id, M, N, K
        )

    return gemm, x


def _require_memory_snapshot():
    segments = torch.cuda.memory_snapshot()
    if not segments:
        pytest.skip("CUDA caching allocator memory_snapshot is unavailable")
    return segments


def _assert_pool(tensor, pool):
    assert any(
        segment["device"] == tensor.device.index
        and segment["address"]
        <= tensor.data_ptr()
        < segment["address"] + segment["total_size"]
        and tuple(segment["segment_pool_id"]) == pool
        for segment in _require_memory_snapshot()
    )


def _assert_released(pool):
    _collect()
    assert not [
        segment["address"]
        for segment in _require_memory_snapshot()
        if segment["device"] == torch.accelerator.current_device_index()
        and tuple(segment["segment_pool_id"]) == pool
    ]


def _assert_cold_stream(stream):
    resources = workspace.current_workspace_manager()._persistent_resources[0]
    assert (torch.Tensor, ("marlin_locks", stream)) not in resources


def _cached_marlin_lock(stream):
    resources = workspace.current_workspace_manager()._persistent_resources[0]
    return resources[(torch.Tensor, ("marlin_locks", stream))]


def _capture(gemm, x, stream, pool):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=pool, stream=stream):
        assert current_stream() == stream == torch.cuda.current_stream()
        output = gemm(x)
        lock = _cached_marlin_lock(stream)
    _assert_pool(output, pool)
    _assert_pool(lock, (0, 0))
    assert lock.count_nonzero().item() == 0
    return graph, output, lock


def _check_replay(gemm, x, graph, output):
    expected = gemm(x)
    assert torch.isfinite(expected).all() and expected.count_nonzero()
    x.neg_()
    graph.replay()
    assert not torch.equal(expected, output)
    max_abs_diff = (output.float() - gemm(x).float()).abs().max().item()
    assert max_abs_diff == 0.0


def _check_serving(gemm, x, stream, trial_lock):
    pool_serving = torch.cuda.graph_pool_handle()
    serving, output, lock = _capture(gemm, x, stream, pool_serving)
    assert lock.data_ptr() == trial_lock.data_ptr()
    _check_replay(gemm, x, serving, output)
    serving.reset()


def _trial_then_serving(gemm, x):
    s1 = torch.cuda.Stream()
    _assert_cold_stream(s1)
    pool_trial = torch.cuda.graph_pool_handle()
    trial, output, lock = _capture(gemm, x, s1, pool_trial)
    trial.reset()
    del trial, output
    _assert_released(pool_trial)
    _check_serving(gemm, x, s1, lock)


def test_marlin_trial_then_serving_recapture_unpins_trial_pool(marlin):
    _trial_then_serving(*marlin)


def test_marlin_unreplayed_trial_on_dirty_pool_still_zero_inits_locks(marlin):
    gemm, x = marlin
    s1 = torch.cuda.Stream()
    _assert_cold_stream(s1)
    pool_trial = torch.cuda.graph_pool_handle()
    size = num_compute_units(x.device.index) * MARLIN_MAX_BLOCKS_PER_SM
    seed = torch.cuda.CUDAGraph()
    with torch.cuda.graph(seed, pool=pool_trial, stream=s1):
        dirty_control = torch.empty(size, dtype=torch.int, device=x.device)
        dirty_lock = torch.empty(size, dtype=torch.int, device=x.device)
        hold = torch.zeros(1, device=x.device)
    # Keep the segment live while returning two dirty blocks to the pool.
    dirty_control.fill_(12345)
    dirty_lock.fill_(12345)
    torch.accelerator.synchronize()
    seeded_ptrs = {dirty_control.data_ptr(), dirty_lock.data_ptr()}
    del dirty_control, dirty_lock

    trial = torch.cuda.CUDAGraph()
    with torch.cuda.graph(trial, pool=pool_trial, stream=s1):
        control = torch.zeros(size, dtype=torch.int, device=x.device)
        output = gemm(x)
        lock = _cached_marlin_lock(s1)
    _assert_pool(control, pool_trial)
    assert control.data_ptr() in seeded_ptrs
    assert torch.all(control == 12345)
    _assert_pool(lock, (0, 0))
    assert lock.count_nonzero().item() == 0

    trial.reset()
    seed.reset()
    del trial, seed, output, control, hold
    _assert_released(pool_trial)
    _check_serving(gemm, x, s1, lock)


@pytest.mark.parametrize("shared_pool", [False, True])
def test_marlin_two_streams_release_unpins_private_pool_and_preserves_replay(
    marlin, shared_pool
):
    gemm, x = marlin
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    pool1 = torch.cuda.graph_pool_handle()
    pool2 = pool1 if shared_pool else torch.cuda.graph_pool_handle()
    _assert_cold_stream(s1)
    g1, out1, lock1 = _capture(gemm, x, s1, pool1)
    _assert_cold_stream(s2)
    g2, out2, lock2 = _capture(gemm, x, s2, pool2)
    assert lock1.data_ptr() != lock2.data_ptr()

    g1.reset()
    del g1, out1
    if not shared_pool:
        _assert_released(pool1)
    _check_replay(gemm, x, g2, out2)
    g2.reset()
    del g2, out2
    _assert_released(pool2)


def test_marlin_compiled_custom_op_capture_allocates_outside_pool(marlin):
    gemm, x = marlin

    @torch.compile(backend="eager", fullgraph=True)
    def compiled(a):
        return gemm(a)

    try:
        # Warm Dynamo on the default stream; capture stream s1 stays cold.
        compiled(x)
        torch.accelerator.synchronize()
        _trial_then_serving(compiled, x)
    finally:
        torch._dynamo.reset()


def test_marlin_outside_capture_restores_stream_and_mode_on_error(device):
    s1 = torch.cuda.Stream()
    pool = torch.cuda.graph_pool_handle()
    graph = torch.cuda.CUDAGraph()
    cudart = CudaRTLibrary()
    exchange = cudart.lib.cudaThreadExchangeStreamCaptureMode
    exchange.restype = ctypes.c_int
    exchange.argtypes = [ctypes.POINTER(ctypes.c_int)]

    with torch.cuda.graph(
        graph, pool=pool, stream=s1, capture_error_mode="thread_local"
    ):
        # Install a non-default thread capture mode to verify restoration.
        orig_mode = ctypes.c_int(1)
        cudart.CUDART_CHECK(exchange(ctypes.byref(orig_mode)))
        try:
            with (
                pytest.raises(RuntimeError, match="boom"),
                _allocate_outside_graph_capture(device),
            ):
                assert torch.cuda.current_stream() != s1
                raise RuntimeError("boom")

            assert torch.cuda.current_stream() == s1
            assert torch.cuda.is_current_stream_capturing() is True
            mode = ctypes.c_int(1)
            cudart.CUDART_CHECK(exchange(ctypes.byref(mode)))
            assert mode.value == 1
            output = torch.ones(1, device=device)
        finally:
            cudart.CUDART_CHECK(exchange(ctypes.byref(orig_mode)))

    output.zero_()
    graph.replay()
    assert output.item() == 1


def test_marlin_workspace_distinct_lanes_and_streams_do_not_alias(device):
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(s1), workspace.use_workspace_lane(0):
        first = get_marlin_workspace(device)
    with torch.cuda.stream(s1), workspace.use_workspace_lane(1):
        other_lane = get_marlin_workspace(device)
    with torch.cuda.stream(s2), workspace.use_workspace_lane(0):
        other_stream = get_marlin_workspace(device)
    assert len({first.data_ptr(), other_lane.data_ptr(), other_stream.data_ptr()}) == 3
