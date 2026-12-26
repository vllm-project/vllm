# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1's wq_b, wo_b and wo_a on AITER's gfx942 kernels for few rows."""

from unittest.mock import Mock

import pytest
import torch

from vllm import envs
from vllm.config import (
    CompilationConfig,
    CompilationMode,
    VllmConfig,
    set_current_vllm_config,
)
from vllm.platforms import current_platform


def _on_gfx942() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx942

    return on_gfx942()


pytestmark = pytest.mark.skipif(not _on_gfx942(), reason="the kernels need gfx942")

WQ_B, WO_B = (32768, 1280), (5120, 8192)
GROUPS, RANK, WO_A_K = 8, 1024, 4096


@pytest.fixture
def aiter_gemm(monkeypatch):
    linear = pytest.importorskip("aiter.ops.asm.gemm_bf16_small_m")
    grouped = pytest.importorskip("aiter.ops.asm.batched_gemm_bf16_small_m")
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.kernels.linear.mxfp8.emulation import _gemm_small_m_op
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import _batched_gemm_small_m_op

    def clear() -> None:
        for op in (_gemm_small_m_op, _batched_gemm_small_m_op):
            op.cache_clear()

    def switch(on: bool) -> None:
        monkeypatch.setattr(rocm_aiter_ops, "_LINEAR_ENABLED", on)
        clear()

    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", True)
    switch(True)
    spy = Mock()
    spy.off = lambda: switch(False)
    spy.clear = clear
    for op, name in (
        (linear, "gemm_bf16_small_m"),
        (grouped, "batched_gemm_bf16_small_m"),
    ):
        call = Mock(side_effect=getattr(op, name))
        monkeypatch.setattr(op, name, call)
        spy.attach_mock(call, name)
    yield spy
    clear()


def _mxfp8_weight(n: int, k: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(seed)
    weight = (torch.randn(n, k, device="cuda") * 8).to(torch.float8_e4m3fn)
    scale = torch.randint(112, 118, (n, k // 32), device="cuda", dtype=torch.uint8)
    return weight, scale


def _mxfp8_layer(n: int, k: int, hook=lambda layer: None):
    from vllm.model_executor.kernels.linear import EmulationMxfp8LinearKernel
    from vllm.model_executor.kernels.linear.mxfp8 import Mxfp8LinearLayerConfig

    layer = torch.nn.Module()
    kernel = EmulationMxfp8LinearKernel(Mxfp8LinearLayerConfig(weight_shape=(n, k)))

    def load(seed: int) -> None:
        kept = getattr(layer, "weight", None)
        for name, value in zip(("weight", "weight_scale"), _mxfp8_weight(n, k, seed)):
            setattr(layer, name, torch.nn.Parameter(value, requires_grad=False))
        kernel.process_weights_after_loading(layer)
        if kept is not None:
            kept.data.copy_(layer.weight)
            layer.weight = kept
        hook(layer)

    layer.load = load
    load(0)
    return layer, lambda x: kernel.apply_weights(layer, x)


def _wo_a_layer():
    from vllm.v1.attention.ops.rocm_aiter_mla_sparse import (
        rocm_inv_rope_einsum,
        rocm_pack_small_m_wo_a,
    )

    wo_a, _ = _mxfp8_layer(
        GROUPS * RANK, WO_A_K, lambda layer: rocm_pack_small_m_wo_a(layer, GROUPS)
    )
    return wo_a, lambda x: rocm_inv_rope_einsum(
        None, x, None, 64, GROUPS, RANK, wo_a, inverse_rope=False
    )


def _attn_out(rows: int) -> torch.Tensor:
    return torch.randn(rows, 64, 512, device="cuda", dtype=torch.bfloat16)


def _assert_as_accurate(got, ref, exact) -> None:
    assert got.shape == ref.shape and got.dtype == ref.dtype
    got_error, ref_error = ((t.double() - exact).abs().mean() for t in (got, ref))
    assert ref_error > 0
    assert got_error <= ref_error * 1.02


def _check_linear(got, x, layer) -> None:
    ref = torch.nn.functional.linear(x, layer.weight)
    _assert_as_accurate(got, ref, x.double() @ layer.weight.double().t())


def _check_grouped(got, x, wo_a) -> None:
    x, weight = x.view(-1, GROUPS, WO_A_K), wo_a.weight.view(GROUPS, RANK, WO_A_K)
    ref, exact = (
        torch.einsum("tgd,grd->tgr", *args)
        for args in ((x, weight), (x.double(), weight.double()))
    )
    _assert_as_accurate(got, ref, exact)


@pytest.mark.parametrize(("n", "k"), [WQ_B, WO_B])
@torch.inference_mode()
def test_linear_matches_f_linear(aiter_gemm, n, k):
    layer, linear = _mxfp8_layer(n, k)
    for rows in (1, 2, 4, 5, 16):
        x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
        aiter_gemm.gemm_bf16_small_m.reset_mock()
        got = linear(x)
        aiter_gemm.gemm_bf16_small_m.assert_called_once()
        _check_linear(got, x, layer)


@torch.inference_mode()
def test_grouped_wo_a_matches_einsum(aiter_gemm):
    wo_a, project = _wo_a_layer()
    for rows in (1, 2, 4, 5, 16):
        x = _attn_out(rows)
        aiter_gemm.batched_gemm_bf16_small_m.reset_mock()
        got = project(x)
        aiter_gemm.batched_gemm_bf16_small_m.assert_called_once()
        _check_grouped(got, x, wo_a)


@torch.inference_mode()
def test_other_calls_keep_the_current_path(aiter_gemm):
    layer, linear = _mxfp8_layer(*WQ_B)
    _, project = _wo_a_layer()
    x, o = torch.randn(17, 1280, device="cuda").bfloat16(), _attn_out(17)
    assert torch.equal(linear(x), torch.nn.functional.linear(x, layer.weight))
    project(o)
    _, unused = _wo_a_layer()
    for run, value in ((linear, x), (project, o), (unused, o)):
        torch.compile(run, backend="eager", fullgraph=True)(value[:4])
    other, _ = _mxfp8_layer(1024, 1280)
    assert other._small_m_weight is None
    aiter_gemm.off()
    linear(x[:1])
    project(o[:1])
    assert not aiter_gemm.mock_calls


@pytest.mark.parametrize("why", ["batch invariant", "MI325X"])
@torch.inference_mode()
def test_keeps_the_current_path(aiter_gemm, monkeypatch, why):
    if why == "batch invariant":
        monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    else:
        device = staticmethod(lambda device_id=0: "AMD_Instinct_MI325X")
        monkeypatch.setattr(type(current_platform), "get_device_name", device)
    aiter_gemm.clear()
    layer, linear = _mxfp8_layer(*WQ_B)
    _, project = _wo_a_layer()
    assert layer._small_m_weight is None
    linear(torch.randn(1, 1280, device="cuda").bfloat16())
    project(_attn_out(1))
    assert not aiter_gemm.mock_calls


@pytest.mark.parametrize("mode", [CompilationMode.NONE, CompilationMode.VLLM_COMPILE])
def test_only_uncompiled_models_keep_a_copy(aiter_gemm, mode):
    config = VllmConfig(compilation_config=CompilationConfig(mode=mode))
    with set_current_vllm_config(config):
        layer, _ = _mxfp8_layer(*WO_B)
    kept = layer._small_m_weight is not None
    assert kept == (mode == CompilationMode.NONE)


@torch.inference_mode()
def test_graph_replay_reads_new_inputs(aiter_gemm):
    _, linear = _mxfp8_layer(*WO_B)
    _, project = _wo_a_layer()
    o = _attn_out(4)
    linear(project(o).flatten(1))
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = linear(project(o).flatten(1))
    assert len(aiter_gemm.mock_calls) == 4
    new = _attn_out(4)
    o.copy_(new)
    graph.replay()
    assert torch.equal(out, linear(project(new).flatten(1)))


@torch.inference_mode()
def test_graph_replay_reads_reloaded_weights(aiter_gemm):
    layer, linear = _mxfp8_layer(*WO_B)
    wo_a, project = _wo_a_layer()
    o, x = _attn_out(4), torch.randn(4, 8192, device="cuda", dtype=torch.bfloat16)
    project(o), linear(x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        z, out = project(o), linear(x)
    assert len(aiter_gemm.mock_calls) == 4
    layer.load(1)
    wo_a.load(1)
    graph.replay()
    _check_linear(out, x, layer)
    _check_grouped(z, o, wo_a)
