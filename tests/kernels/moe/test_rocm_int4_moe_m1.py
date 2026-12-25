# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from contextlib import contextmanager

import pytest
import torch

from tests.kernels.moe.utils import make_dummy_moe_config, modular_triton_fused_moe
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import int4_w4a16_moe_quant_config
from vllm.model_executor.layers.fused_moe.experts import rocm_int4_moe_m1 as m1
from vllm.model_executor.layers.fused_moe.experts.triton_moe import (
    TritonWNA16Experts,
)
from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("ROCm only", allow_module_level=True)
from vllm.platforms.rocm import on_gfx942

if not on_gfx942():
    pytest.skip("gfx942 only", allow_module_level=True)

E, H, N, TOPK, G = m1.E, m1.H, m1.INTER, m1.TOPK, m1.GROUP
DEV = "cuda"


def _weights(seed):
    g = torch.Generator(device=DEV).manual_seed(seed)

    def scale(*shape):
        s = torch.rand(*shape, device=DEV, generator=g) * 0.02 + 0.001
        return s.to(torch.bfloat16)

    def packed(*shape):
        return torch.randint(0, 256, shape, dtype=torch.uint8, device=DEV, generator=g)

    w1, w2 = packed(E, 2 * N, H // 2), packed(E, H, N // 2)
    return w1, scale(E, 2 * N, H // G), w2, scale(E, H, N // G)


def _inputs(seed, m=1):
    g = torch.Generator(device=DEV).manual_seed(seed)
    x = (torch.randn(m, H, device=DEV, generator=g) * 0.5).to(torch.bfloat16)
    ids = torch.stack(
        [torch.randperm(E, device=DEV, generator=g)[:TOPK] for _ in range(m)]
    ).to(torch.int32)
    tw = torch.softmax(torch.randn(m, TOPK, device=DEV, generator=g), -1)
    return x, tw.float(), ids


def _moe(w1, s1, w2, s2):
    qc = int4_w4a16_moe_quant_config(w1_scale=s1, w2_scale=s2, block_shape=[0, G])
    fn = modular_triton_fused_moe(
        make_dummy_moe_config(), qc, experts_cls=TritonWNA16Experts
    )

    def run(x, tw, ids):
        return fn.apply(
            x,
            w1,
            w2,
            tw,
            ids,
            activation=MoEActivation.SILU,
            global_num_experts=E,
            expert_map=None,
            apply_router_weight_on_input=False,
        )

    return run


@pytest.fixture
def used(monkeypatch):
    calls = []
    real = m1.try_apply

    def spy(*args):
        calls.append(real(*args))
        return calls[-1]

    monkeypatch.setattr(m1, "try_apply", spy)
    return calls


def _run(monkeypatch, on, fn, *args):
    monkeypatch.setenv("VLLM_ROCM_INT4_MOE_M1", "1" if on else "0")
    return fn(*args).clone()


def _bits(a, b):
    return int((a.view(torch.int16) != b.view(torch.int16)).sum())


@contextmanager
def _new_stream():
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        yield stream


@pytest.mark.parametrize("m", [1, 2, 5, 8])
@pytest.mark.parametrize("scales", ["normal", "nan_inf", "large_exponent"])
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
def test_bitwise(m, scales, ids_dtype, monkeypatch, used, workspace_init):
    w1, s1, w2, s2 = _weights(0)
    if scales != "normal":
        bits = (
            [0x7FC0, 0x7FA5, -64, 0x7F80, -128]
            if scales == "nan_inf"
            else [0x75B5, -2621, 0x7635, -2399, 0x7835, 0x7F35]
        )
        for k, b in enumerate(bits):
            s1.view(torch.int16)[k * 7 % E, 3 * k + 1, 10 + k] = b
    fn = _moe(w1, s1, w2, s2)
    with set_current_vllm_config(VllmConfig()):
        for seed in range(4):
            x, tw, ids = _inputs(100 + seed, m)
            ids = ids.to(ids_dtype)
            ref = _run(monkeypatch, False, fn, x, tw, ids)
            out = _run(monkeypatch, True, fn, x, tw, ids)
            assert used[-1] is True
            assert _bits(out, ref) == 0


@pytest.mark.parametrize("m", [1, 8])
def test_graph_two_layers(m, monkeypatch, used, workspace_init):
    layers = [_moe(*_weights(s)) for s in (0, 1)]
    x, tw, ids = _inputs(7, m)
    with set_current_vllm_config(VllmConfig()):
        refs = [_run(monkeypatch, False, fn, x, tw, ids) for fn in layers]
        monkeypatch.setenv("VLLM_ROCM_INT4_MOE_M1", "1")
        graph = torch.cuda.CUDAGraph()
        with _new_stream() as stream:
            outs = [fn(x, tw, ids) for fn in layers]
            with torch.cuda.graph(graph, stream=stream):
                outs = [fn(x, tw, ids) for fn in layers]
        for _ in range(20):
            graph.replay()
            torch.accelerator.synchronize()
            assert all(_bits(o, r) == 0 for o, r in zip(outs, refs))
    assert used == [False, False] + [True] * 4


@pytest.mark.parametrize("m", [1, 8])
def test_two_streams(m, monkeypatch, used, workspace_init):
    fn = _moe(*_weights(0))
    ins = [_inputs(41, m=m), _inputs(42, m=m)]
    st = [torch.cuda.Stream(), torch.cuda.Stream()]
    n = 20
    with set_current_vllm_config(VllmConfig()):
        refs = [_run(monkeypatch, False, fn, *i) for i in ins]
        monkeypatch.setenv("VLLM_ROCM_INT4_MOE_M1", "1")
        graphs = [torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()]
        slots = [torch.empty((n,) + r.shape, dtype=r.dtype, device=DEV) for r in refs]
        for k in (0, 1):
            st[k].wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(st[k]):
                fn(*ins[k])
                with torch.cuda.graph(graphs[k], stream=st[k]):
                    for i in range(n):
                        slots[k][i].copy_(fn(*ins[k]))
        torch.accelerator.synchronize()
        for _ in range(5):
            for k in (0, 1):
                with torch.cuda.stream(st[k]):
                    graphs[k].replay()
            torch.accelerator.synchronize()
            for k in (0, 1):
                assert _bits(slots[k], refs[k].expand_as(slots[k])) == 0, k
    assert used[:2] == [False, False] and all(used[2:])


def test_first_call_in_graph(monkeypatch, used, workspace_init):
    fn = _moe(*_weights(0))
    x, tw, ids = _inputs(9)
    with set_current_vllm_config(VllmConfig()):
        ref = _run(monkeypatch, False, fn, x, tw, ids)
        monkeypatch.setenv("VLLM_ROCM_INT4_MOE_M1", "1")
        monkeypatch.setattr(m1, "_workspaces", {})
        with _new_stream() as stream:
            for want in (False, True):
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    out = fn(x, tw, ids)
                assert used[-1] is want
                graph.replay()
                torch.accelerator.synchronize()
                assert _bits(out, ref) == 0
                fn(x, tw, ids)
                assert used[-1] is True


def test_falls_back(monkeypatch, used, workspace_init):
    w1, s1, w2, s2 = _weights(0)
    fn = _moe(w1, s1, w2, s2)
    with set_current_vllm_config(VllmConfig()):
        _run(monkeypatch, True, fn, *_inputs(3, m=9))
        assert used == []
        _run(monkeypatch, False, fn, *_inputs(3))
        assert used == [False]


@pytest.mark.parametrize("graph", [False, True])
def test_reload_in_place(graph, monkeypatch, used, workspace_init):
    w1, s1, w2, s2 = _weights(0)
    fn = _moe(w1, s1, w2, s2)
    x, tw, ids = _inputs(100, m=8)
    ids[0] = torch.tensor([0, 7, 14, 21, 28, 35, 1, 2], dtype=torch.int32)
    with set_current_vllm_config(VllmConfig()):
        monkeypatch.setenv("VLLM_ROCM_INT4_MOE_M1", "1")
        with _new_stream() as stream:
            out = fn(x, tw, ids)
            if graph:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, stream=stream):
                    out = fn(x, tw, ids)
        torch.accelerator.synchronize()
        for k, b in enumerate([0x75B5, -2621, 0x7635, -2399, 0x7835, 0x7F35]):
            s1.view(torch.int16)[k * 7 % E, 3 * k + 1, 10 + k] = b
        if graph:
            g.replay()
        else:
            out = fn(x, tw, ids)
        torch.accelerator.synchronize()
        out = out.clone()
        ref = _run(monkeypatch, False, fn, x, tw, ids)
    assert used == [True, True, False]
    assert _bits(out, ref) == 0
