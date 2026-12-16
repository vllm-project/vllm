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


def run_forward(timer: EPCollectiveTimer, forward, sleep_layers=(), sleep_in=0):
    """Sleeps inside dispatch (sleep_in=0) or combine (1) of `sleep_layers`."""
    forward.ctx = FakeForwardContext()
    for layer in range(NUM_LAYERS):
        for opens_layer in (True, False):  # dispatch, combine
            timer.begin(opens_layer)
            if layer in sleep_layers and sleep_in == (0 if opens_layer else 1):
                torch.cuda._sleep(SLEEP_CYCLES)
            timer.end(opens_layer)


def read(timer: EPCollectiveTimer) -> list[int]:
    """Dispatch and combine ns and timed layers of the iteration."""
    host = timer.snapshot()
    torch.accelerator.synchronize()
    return host.tolist()


def test_only_sampled_layers_are_timed(forward):
    timer = EPCollectiveTimer(torch.device("cuda"))
    run_forward(timer, forward)  # first launches load the kernels between stamps
    timer.reset()
    run_forward(timer, forward, sleep_layers=(0, 2, 3))
    unsampled = sum(read(timer)[:2])
    timer.reset()
    run_forward(timer, forward, sleep_layers=(1,))
    *totals, timed_layers = read(timer)
    sampled = sum(totals)
    assert timed_layers == 2

    assert timer.num_layers == NUM_LAYERS
    assert sampled > 10 * unsampled
    timer.reset()
    assert read(timer) == [0, 0, 0]


@pytest.mark.parametrize("sleep_in", [0, 1])
def test_dispatch_and_combine_are_separate(forward, sleep_in):
    timer = EPCollectiveTimer(torch.device("cuda"))
    run_forward(timer, forward)
    timer.reset()
    run_forward(timer, forward, sleep_layers=(1,), sleep_in=sleep_in)
    totals = read(timer)
    assert totals[sleep_in] > 10 * totals[1 - sleep_in]


def test_cuda_graph_replay_accumulates(forward):
    timer = EPCollectiveTimer(torch.device("cuda"))
    run_forward(timer, forward)  # compile the kernels before capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_forward(timer, forward, sleep_layers=(9,))
    timer.reset()
    graph.replay()
    (once, _, _) = read(timer)
    graph.replay()
    assert read(timer)[0] > once > 0


@pytest.mark.parametrize("crosses_ranks", [True, False])
def test_timed_ep_collective_skips_local_prepare(forward, monkeypatch, crosses_ranks):
    timer = EPCollectiveTimer(torch.device("cuda"))
    ep_group = SimpleNamespace(collective_timer=timer)
    monkeypatch.setattr(ep_timing.parallel_state, "_EP", ep_group)
    forward.ctx = FakeForwardContext()
    for layer in range(NUM_LAYERS):
        with ep_timing.timed_ep_collective(True, crosses_ranks):
            if layer == 1:
                torch.cuda._sleep(SLEEP_CYCLES)
        with ep_timing.timed_ep_collective(False, crosses_ranks):
            pass
    assert timer.num_layers == (NUM_LAYERS if crosses_ranks else 0)
    assert (read(timer)[0] > 0) == crosses_ranks
