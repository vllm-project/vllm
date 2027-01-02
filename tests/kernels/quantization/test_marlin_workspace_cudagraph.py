# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import gc

import pytest
import torch

from vllm.model_executor.layers.quantization.utils import marlin_utils_test
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types
from vllm.utils.torch_utils import current_stream
from vllm.v1.worker import workspace

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.has_device_capability(80),
    reason="Marlin requires CUDA compute capability 8.0 or higher",
)


@pytest.fixture
def marlin(workspace_init):
    assert current_stream() == torch.cuda.current_stream()
    m, k, n = 16, 1024, 1024
    rng = torch.Generator(device="cuda").manual_seed(77119)
    w = torch.randn(k, n, device="cuda", dtype=torch.float16, generator=rng)
    x = torch.randn(m, k, device="cuda", dtype=torch.float16, generator=rng)
    qtype = scalar_types.uint4b8
    _, weight, scales = marlin_utils_test.marlin_quantize(w, qtype, 128)

    def gemm(a):
        return torch.ops.vllm.marlin_gemm(
            a, weight, None, scales, None, None, None, qtype.id, m, n, k
        )

    return gemm, x


def _require_memory_snapshot():
    device = torch.accelerator.current_device_index()
    segments = [s for s in torch.cuda.memory_snapshot() if s["device"] == device]
    if not segments:
        pytest.skip("CUDA caching allocator memory_snapshot is unavailable")
    return segments


def _assert_cold_stream(stream):
    resources = workspace.current_workspace_manager()._persistent_resources[0]
    assert ("marlin_locks", stream) not in resources


def _cached_marlin_lock(stream):
    resources = workspace.current_workspace_manager()._persistent_resources[0]
    return resources[("marlin_locks", stream)]


def _capture(gemm, x, stream, pool):
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, pool=pool, stream=stream):
        assert current_stream() == stream == torch.cuda.current_stream()
        output = gemm(x)
        lock = _cached_marlin_lock(stream)
    segments = _require_memory_snapshot()
    for tensor, expected in ((output, pool), (lock, (0, 0))):
        ptr = tensor.data_ptr()
        assert any(
            s["address"] <= ptr < s["address"] + s["total_size"]
            and tuple(s["segment_pool_id"]) == expected
            for s in segments
        )
    assert lock.count_nonzero().item() == 0
    return graph, output, lock


@pytest.mark.parametrize("compiled", [False, True])
def test_marlin_trial_then_serving_recapture_unpins_trial_pool(marlin, compiled):
    gemm, x = marlin
    try:
        if compiled:

            @torch.compile(backend="eager", fullgraph=True)
            def run(a):
                return gemm(a)

            with torch.cuda.stream(torch.cuda.default_stream()):
                run(x)
            torch.accelerator.synchronize()
        else:
            run = gemm

        s1 = torch.cuda.Stream()
        _assert_cold_stream(s1)
        pool_trial = torch.cuda.graph_pool_handle()
        trial, output, trial_lock = _capture(run, x, s1, pool_trial)
        trial.reset()
        del trial, output
        torch.accelerator.synchronize()
        gc.collect()
        torch.accelerator.empty_cache()
        assert pool_trial not in {
            tuple(s["segment_pool_id"]) for s in _require_memory_snapshot()
        }

        pool_serving = torch.cuda.graph_pool_handle()
        serving, output, lock = _capture(run, x, s1, pool_serving)
        assert lock.data_ptr() == trial_lock.data_ptr()
        expected = gemm(x)
        assert torch.isfinite(expected).all() and expected.count_nonzero()
        x.neg_()
        serving.replay()
        assert not torch.equal(expected, output)
        max_abs_diff = (output.float() - gemm(x).float()).abs().max().item()
        assert max_abs_diff == 0.0
        serving.reset()
    finally:
        if compiled:
            torch._dynamo.reset()
