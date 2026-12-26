# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import pytest
import torch

import vllm.envs as envs
from vllm.compilation.cudagraph_hooks import maybe_register_small_memset_rewrite
from vllm.platforms import current_platform


def _replay_has_memset(t: torch.Tensor) -> bool:
    """Capture t.zero_() in a CUDA graph, replay it, and report whether the
    replay ran a memset (rather than a fill kernel)."""
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        t.zero_()
        with torch.cuda.graph(graph, stream=stream):
            t.zero_()
    torch.cuda.current_stream().wait_stream(stream)
    t.fill_(1)
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        graph.replay()
        torch.cuda.synchronize()
    assert t.count_nonzero().item() == 0
    return any("Memset" in e.name for e in prof.events())


@pytest.mark.skipif(not current_platform.is_cuda(), reason="needs CUDA graphs")
@pytest.mark.skipif(
    not hasattr(torch.cuda.graphs, "rewrite_small_memsets"),
    reason="needs PyTorch >= 2.17",
)
def test_small_memsets_rewritten_in_every_graph(monkeypatch: pytest.MonkeyPatch):
    """Graphs captured after registration replay small zero_() as a fill
    kernel and large ones as a memset; VLLM_CUDAGRAPH_REWRITE_SMALL_MEMSETS=0
    disables it."""
    small = torch.ones(152, device="cuda")  # 608 B
    large = torch.ones(1 << 18, device="cuda")  # 1 MiB
    assert _replay_has_memset(small)

    monkeypatch.setenv("VLLM_CUDAGRAPH_REWRITE_SMALL_MEMSETS", "0")
    envs.disable_envs_cache()
    maybe_register_small_memset_rewrite.cache_clear()
    assert maybe_register_small_memset_rewrite() is None

    monkeypatch.setenv("VLLM_CUDAGRAPH_REWRITE_SMALL_MEMSETS", "1")
    maybe_register_small_memset_rewrite.cache_clear()
    handle = maybe_register_small_memset_rewrite()
    assert handle is not None, "needs cuda-bindings >= 13.2 and a CUDA 13.2+ driver"
    try:
        assert maybe_register_small_memset_rewrite() is handle
        assert not _replay_has_memset(small)
        assert _replay_has_memset(large)
    finally:
        handle.remove()
        maybe_register_small_memset_rewrite.cache_clear()
