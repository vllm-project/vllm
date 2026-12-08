# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The mixed steps' host-time levers give the plain path's bits: the cached
Triton launch and the launch replay against plain launches of the same kernel,
and the GDP prefill gates kernel against PyTorch's eager ops."""

import pytest
import torch
import torch.nn.functional as F

from tests.utils import multi_gpu_only
from vllm.models.nemotron_shortcut.nvidia import launch_replay, mixed_fast
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="needs CUDA")


@triton.jit
def _axpy(x_ptr, y_ptr, out_ptr, a, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, a * x + y, mask=mask)


@triton.jit
def _axpy_hooked(x_ptr, y_ptr, out_ptr, a, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    x = tl.load(x_ptr + offs, mask=mask)
    y = tl.load(y_ptr + offs, mask=mask)
    tl.store(out_ptr + offs, a * x + y, mask=mask)


def _launch(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor, a: float) -> None:
    n = x.numel()
    _axpy[(triton.cdiv(n, 256),)](x, y, out, a, n, BLOCK=256)


def _inputs(n: int, seed: int, offset: int = 0):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(n + offset, device="cuda", generator=gen)[offset:]
    y = torch.randn(n, device="cuda", generator=gen)
    return x, y


@pytest.fixture
def plain_run():
    """Triton's own JITFunction.run, and the cached launch installed for the
    test (restored after it)."""
    from triton.runtime.jit import JITFunction

    saved = JITFunction.run
    plain = getattr(saved, "__wrapped__", saved)
    assert mixed_fast.install_triton_fast_launch()
    assert JITFunction.run is not plain
    yield plain
    JITFunction.run = saved


def _plain_axpy(plain, x, y, out, a):
    n = x.numel()
    plain(_axpy, x, y, out, a, n, BLOCK=256, grid=(triton.cdiv(n, 256),), warmup=False)


@pytest.mark.parametrize("n", [1, 16, 17, 1000, 4096])
@pytest.mark.parametrize("a", [1, 2.5])
@pytest.mark.parametrize("offset", [0, 1])
def test_cached_triton_launch_matches_plain_launch(plain_run, n, a, offset):
    # Several launches per signature: the first takes Triton's path, the
    # later ones the cache; every one must give the plain launch's bits.
    for seed in range(4):
        x, y = _inputs(n, seed, offset)
        ref = torch.empty_like(y)
        _plain_axpy(plain_run, x, y, ref, a)
        out = torch.empty_like(y)
        _launch(x, y, out, a)
        torch.accelerator.synchronize()
        assert torch.equal(out, ref)
    # The cache holds a usable entry for the signature.
    state = _axpy.__dict__.get("_snv_v2")
    assert state is not None
    assert any(state[0].values())


def test_cached_triton_launch_keeps_hooks(plain_run):
    # With a launch hook installed every launch takes Triton's own path: the
    # cache is not even consulted.
    from triton import knobs

    def hook(*args, **kwargs):
        pass

    x, y = _inputs(64, 0)
    ref = torch.empty_like(y)
    _plain_axpy(plain_run, x, y, ref, 1.5)
    saved = knobs.runtime.launch_enter_hook
    knobs.runtime.launch_enter_hook = hook
    try:
        for _ in range(3):
            out = torch.empty_like(y)
            _axpy_hooked[(1,)](x, y, out, 1.5, 64, BLOCK=256)
            torch.accelerator.synchronize()
            assert torch.equal(out, ref)
    finally:
        knobs.runtime.launch_enter_hook = saved
    assert "_snv_v2" not in _axpy_hooked.__dict__
    _axpy_hooked[(1,)](x, y, out, 1.5, 64, BLOCK=256)
    assert "_snv_v2" in _axpy_hooked.__dict__


def test_launch_replay_matches_the_call(plain_run):
    n, a = 3000, 0.75
    before = dict(launch_replay.STATS)
    for seed in range(5):
        x, y = _inputs(n, seed)
        ref = torch.empty_like(y)
        _plain_axpy(plain_run, x, y, ref, a)

        def call(x=x, y=y):
            out = torch.empty_like(y)
            _launch(x, y, out, a)
            return out

        out = launch_replay.run(("test_axpy", n, a), (x, y), call)
        torch.accelerator.synchronize()
        assert torch.equal(out, ref)
    # Later calls replayed the recorded launches into newly allocated outputs.
    assert launch_replay.STATS["replay"] > before["replay"]


@multi_gpu_only(num_gpus=2)
def test_launch_replay_keeps_devices_apart(plain_run):
    """Two GPUs in one process make the same call with the same layouts, each
    on its default stream, whose handle is 0 on every device. Each device
    records its own launches and replays them, never the other device's."""
    n, a = 3000, 0.75
    for index in (0, 1):
        with torch.accelerator.device_index(index):
            assert torch.cuda.current_stream() == torch.cuda.default_stream()
            assert torch.cuda.current_stream().cuda_stream == 0
            before = dict(launch_replay.STATS)
            for seed in range(4):
                x, y = _inputs(n, seed)
                ref = torch.empty_like(y)
                _plain_axpy(plain_run, x, y, ref, a)

                def call(x=x, y=y):
                    out = torch.empty_like(y)
                    _launch(x, y, out, a)
                    return out

                out = launch_replay.run(("test_axpy_devices", n, a), (x, y), call)
                torch.accelerator.synchronize()
                assert out.device == x.device
                assert torch.equal(out, ref)
            assert launch_replay.STATS["record"] == before["record"] + 1
            assert launch_replay.STATS["replay"] > before["replay"]


@pytest.mark.parametrize("num_tokens", [1, 7, 300])
@pytest.mark.parametrize("heads,num_householder", [(4, 1), (6, 3)])
@pytest.mark.parametrize("strided", [False, True])
def test_gdp_gates_match_eager(num_tokens, heads, num_householder, strided):
    gen = torch.Generator(device="cuda").manual_seed(num_tokens * heads)
    width = heads * (1 + num_householder) + (5 if strided else 0)
    ab = torch.randn(num_tokens, width, device="cuda", generator=gen) * 4
    ab = ab.to(torch.bfloat16)
    a = ab[:, :heads]
    b = ab[:, heads : heads * (1 + num_householder)]
    if not strided:
        a, b = a.contiguous(), b.contiguous()
    dt_bias = torch.randn(heads, device="cuda", generator=gen)
    neg_exp_a = -torch.rand(heads, device="cuda", generator=gen).exp()

    gates = mixed_fast.gdp_gates(a, b, dt_bias, neg_exp_a, num_householder)
    assert gates is not None
    g, beta = gates
    ref_g = (neg_exp_a * F.softplus(a + dt_bias)).exp()
    ref_beta = b.reshape(num_tokens, num_householder, heads).sigmoid().float()
    assert torch.equal(g, ref_g)
    assert torch.equal(beta, ref_beta)


def test_gdp_gates_decline_other_layouts():
    a = torch.zeros(4, 4, device="cuda", dtype=torch.float32)
    b = torch.zeros(4, 4, device="cuda", dtype=torch.bfloat16)
    dt_bias = torch.zeros(4, device="cuda")
    assert mixed_fast.gdp_gates(a, b, dt_bias, dt_bias, 1) is None
