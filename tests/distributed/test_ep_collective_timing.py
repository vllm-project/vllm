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


def make_timer(num_microbatches=1, model_layer_types=None, timed_layers=None):
    names = [f"model.layers.{layer}.mlp.experts" for layer in range(NUM_LAYERS)]
    layer_types = tuple(dict.fromkeys(model_layer_types or ["all"]))
    timer = EPCollectiveTimer(torch.device("cuda"), num_microbatches, layer_types)
    timer.set_layers(names, model_layer_types, timed_layers)
    return timer


def run_forward(timer: EPCollectiveTimer, forward, sleep_layers=(), sleep_in=0):
    """Sleeps inside dispatch (sleep_in=0) or combine (1) of `sleep_layers`."""
    forward.ctx = FakeForwardContext()
    for layer in range(NUM_LAYERS):
        for opens_layer in (True, False):  # dispatch, combine
            timer.begin(opens_layer)
            if layer in sleep_layers and sleep_in == (0 if opens_layer else 1):
                torch.cuda._sleep(SLEEP_CYCLES)
            timer.end()


def read_rows(timer: EPCollectiveTimer, layer_type=0) -> list[list[int]]:
    """Per microbatch: dispatch and combine ns and timed layers of a type."""
    host = timer.snapshot()
    torch.accelerator.synchronize()
    return [rows[layer_type][:3] for rows in host.tolist()]


def read(timer: EPCollectiveTimer, layer_type=0) -> list[int]:
    return read_rows(timer, layer_type)[0]


def test_only_sampled_layers_are_timed(forward):
    timer = make_timer()
    run_forward(timer, forward)  # first launches load the kernels between stamps
    timer.reset()
    run_forward(timer, forward, sleep_layers=(0, 2, 3))
    unsampled = sum(read(timer)[:2])
    timer.reset()
    run_forward(timer, forward, sleep_layers=(1,))
    *totals, timed_layers = read(timer)
    sampled = sum(totals)
    assert timed_layers == 2

    assert timer.num_layers == [NUM_LAYERS]
    assert sampled > 10 * unsampled
    timer.reset()
    assert read(timer) == [0, 0, 0]


@pytest.mark.parametrize("sleep_in", [0, 1])
def test_dispatch_and_combine_are_separate(forward, sleep_in):
    timer = make_timer()
    run_forward(timer, forward)
    timer.reset()
    run_forward(timer, forward, sleep_layers=(1,), sleep_in=sleep_in)
    totals = read(timer)
    assert totals[sleep_in] > 10 * totals[1 - sleep_in]


def test_cuda_graph_replay_accumulates(forward):
    timer = make_timer()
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
    timer = make_timer()
    ep_group = SimpleNamespace(collective_timer=timer)
    monkeypatch.setattr(ep_timing.parallel_state, "_EP", ep_group)
    forward.ctx = FakeForwardContext()
    for layer in range(NUM_LAYERS):
        with ep_timing.timed_ep_collective(True, crosses_ranks):
            if layer == 1:
                torch.cuda._sleep(SLEEP_CYCLES)
        with ep_timing.timed_ep_collective(False, crosses_ranks):
            pass
    assert (read(timer)[0] > 0) == crosses_ranks


def test_drafter_collectives_are_untimed(forward, monkeypatch):
    timer = make_timer()
    ep_group = SimpleNamespace(collective_timer=timer)
    monkeypatch.setattr(ep_timing.parallel_state, "_EP", ep_group)
    forward.ctx = FakeForwardContext()
    with ep_timing.untimed_ep_collectives():
        for layer in range(NUM_LAYERS):
            with ep_timing.timed_ep_collective(True):
                if layer == 1:
                    torch.cuda._sleep(SLEEP_CYCLES)
    assert read(timer)[0] == 0
    assert ep_group.collective_timer is timer


def test_each_layer_type_is_sampled_and_timed_apart(forward):
    """Three linear attention layers to one full attention layer, as in
    Qwen3-Next: sampling every 8th MoE layer overall would time only linear
    attention layers."""
    types = [
        "full_attention" if layer % 4 == 3 else "linear_attention"
        for layer in range(NUM_LAYERS)
    ]
    timer = make_timer(model_layer_types=types)
    linear, full = 0, 1
    assert timer.num_layers == [12, 4]
    run_forward(timer, forward)
    timer.reset()
    run_forward(timer, forward, sleep_layers=(3,))  # the first full layer
    dispatch_full, _, timed_full = read(timer, full)
    dispatch_linear, _, timed_linear = read(timer, linear)
    assert (timed_linear, timed_full) == (2, 1)
    assert dispatch_full > 10 * dispatch_linear


def test_timed_layers_can_be_chosen(forward):
    timer = make_timer(timed_layers=[0, 5, 99])
    run_forward(timer, forward)
    timer.reset()
    run_forward(timer, forward, sleep_layers=(5,))
    dispatch, _, timed = read(timer)
    assert timed == 2
    assert dispatch > 0


def test_microbatches_exclude_each_others_work(forward, monkeypatch):
    """Dual batch overlap: microbatch 0 yields inside its dispatch, then 1
    dispatches and runs 0's receive hook."""
    timer = make_timer(num_microbatches=2)
    current = SimpleNamespace(ubatch=0)
    monkeypatch.setattr(ep_timing, "dbo_current_ubatch_id", lambda: current.ubatch)
    run_forward(timer, forward)  # compile the kernels
    contexts = [FakeForwardContext(), FakeForwardContext()]
    timer.reset()

    def switch_to(ubatch):
        current.ubatch = ubatch
        forward.ctx = contexts[ubatch]

    for _ in range(2):  # layer 1 is sampled
        switch_to(0)
        timer.begin(True)
        timer.pause(0)
        switch_to(1)
        timer.begin(True)
        torch.cuda._sleep(SLEEP_CYCLES)
        timer.pause(1)
        timer.resume(0)
        torch.cuda._sleep(SLEEP_CYCLES // 10)  # 0's receive hook
        timer.pause(0)
        timer.resume(1)
        timer.end()
        switch_to(0)
        timer.resume(0)
        timer.end()
    (dispatch0, _, timed0), (dispatch1, _, timed1) = read_rows(timer)
    assert timed0 == timed1 == 1
    assert dispatch1 > 5 * dispatch0 > 0
