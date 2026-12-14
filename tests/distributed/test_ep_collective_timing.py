# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
import torch

import vllm.distributed.ep_collective_timing as ep_timing
from vllm.distributed.ep_collective_timing import EPCollectiveTimer
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA only")

SLEEP_CYCLES = 10_000_000  # a few ms on current GPUs
NUM_LAYERS = 16  # layers 1 and 9 are sampled


class FakeForwardContext:
    """Weakly referenceable, like vLLM's ForwardContext."""


@pytest.fixture
def forward(monkeypatch):
    """A forward context the test can replace to start a new forward pass."""
    current = SimpleNamespace(ctx=FakeForwardContext())
    monkeypatch.setattr(ep_timing, "get_forward_context", lambda: current.ctx)
    return current


def run_forward(timer: EPCollectiveTimer, forward, sleep_layers=()) -> None:
    forward.ctx = FakeForwardContext()
    for layer in range(NUM_LAYERS):
        timer.begin(opens_layer=True)  # dispatch
        if layer in sleep_layers:
            torch.cuda._sleep(SLEEP_CYCLES)
        timer.end()
        timer.begin(opens_layer=False)  # combine
        timer.end()


def read(timer: EPCollectiveTimer) -> int:
    host = timer.snapshot()
    torch.accelerator.synchronize()
    return int(host.item())


def test_only_sampled_layers_are_timed(forward):
    timer = EPCollectiveTimer(torch.device("cuda"))
    run_forward(timer, forward)  # first launches load the kernels between stamps
    timer.reset()
    run_forward(timer, forward, sleep_layers=(0, 2, 3))
    unsampled = read(timer)
    timer.reset()
    run_forward(timer, forward, sleep_layers=(1,))
    sampled = read(timer)

    assert timer.num_layers == NUM_LAYERS and timer.scale == NUM_LAYERS / 2
    assert sampled > 10 * unsampled
    timer.reset()
    assert read(timer) == 0


def test_cuda_graph_replay_accumulates(forward):
    timer = EPCollectiveTimer(torch.device("cuda"))
    run_forward(timer, forward)  # compile the kernels before capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_forward(timer, forward, sleep_layers=(9,))
    timer.reset()
    graph.replay()
    once = read(timer)
    graph.replay()
    assert read(timer) > once > 0
