# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dual RMSNorm + NVFP4 producer (vllm::rms_norm_nvfp4_dual)."""

import pytest
import torch

import vllm.model_executor.layers.quantization.modelopt_prq as prq
from vllm.platforms import current_platform

if not (current_platform.is_cuda() and current_platform.has_device_capability(100)):
    pytest.skip("NVFP4 norm-quant requires SM100+", allow_module_level=True)

from vllm import _custom_ops as ops  # noqa: E402
from vllm.ir.ops.layernorm import fused_add_rms_norm, rms_norm  # noqa: E402
from vllm.model_executor.layers.fusion.quant_activation import (  # noqa: E402
    QuantizedActivation,
)
from vllm.model_executor.layers.fusion.rms_nvfp4_quant import (  # noqa: E402
    maybe_rms_norm_nvfp4_dual,
)
from vllm.model_executor.layers.layernorm import RMSNorm  # noqa: E402

DEVICE = "cuda"
EPS = 1e-5


def _inputs(m, k, seed=0):
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    x = torch.randn(m, k, generator=g, device=DEVICE).bfloat16()
    residual = (torch.randn(m, k, generator=g, device=DEVICE) * 4).bfloat16()
    residual[:, 7] *= 50  # outlier channel
    weight = (torch.rand(k, generator=g, device=DEVICE) * 2).bfloat16()
    return x, residual, weight


def _native(x, residual, weight):
    # The vllm.ir reference implementations (plain PyTorch).
    if residual is None:
        return rms_norm.impls["native"].impl_fn(x, weight, EPS), None
    return fused_add_rms_norm.impls["native"].impl_fn(x, residual, weight, EPS)


def _gs(value=17.125):
    return torch.tensor([value], dtype=torch.float32, device=DEVICE)


@pytest.mark.parametrize("m", [1, 7, 128, 129, 1000])
@pytest.mark.parametrize("k", [1024, 4096, 2816])
@pytest.mark.parametrize("has_residual", [True, False])
@torch.inference_mode()
def test_rms_norm_nvfp4_dual_matches_norm_and_quant(m, k, has_residual):
    """The output matches vLLM's RMSNorm (rare 1-ulp differences from the reduction
    order), the residual update is exact, and q / scales are bitwise
    scaled_fp4_quant of y."""
    x, residual, weight = _inputs(m, k)
    ref_y, ref_res = _native(x, residual if has_residual else None, weight)
    res = residual.clone() if has_residual else None
    x_in = x.clone()
    q, sf, y = torch.ops.vllm.rms_norm_nvfp4_dual(x_in, res, weight, EPS, _gs())
    assert torch.equal(x_in, x)
    if has_residual:
        assert torch.equal(res, ref_res)
    # The normed value is rounded before the product with w (as vLLM's
    # RMSNorm), so a 1-ulp difference there can become 2 ulp of y.
    assert (y != ref_y).float().mean().item() <= 1e-3
    torch.testing.assert_close(y, ref_y, rtol=2**-6, atol=0)
    q_ref, sf_ref = ops.scaled_fp4_quant(y, _gs(), True)
    assert torch.equal(q, q_ref.view(torch.uint8))
    _assert_scale_rows(sf, sf_ref, m)


def _assert_scale_rows(sf, sf_ref, m):
    """Scale rows >= m (tile padding) are not written: compare the real rows
    in the swizzled [m_tile, k_tile, 32, 4, 4] layout."""
    mt = (m + 127) // 128
    got = sf.view(torch.uint8).reshape(mt, -1, 32, 4, 4)
    want = sf_ref.view(torch.uint8).reshape(mt, -1, 32, 4, 4)
    r = torch.arange(m, device=sf.device)
    a = got[r // 128, :, r % 32, (r // 32) % 4]
    b = want[r // 128, :, r % 32, (r // 32) % 4]
    assert torch.equal(a, b)


class _PrqLike(torch.nn.Module):
    def __init__(self, k):
        super().__init__()
        self.input_global_scale_inv = torch.ones(1, dtype=torch.float32, device=DEVICE)
        self.input_size_per_partition = k
        self.weight = torch.empty((0, k // 2), dtype=torch.uint8, device=DEVICE)
        self.needs_unquantized_rows = True
        # The real consumer policy: PrqLinearRuntime.nvfp4_input_key (always
        # offered under compile; eager steps without a forward context: None).
        runtime = object.__new__(prq.PrqLinearRuntime)
        runtime.decode_capacity, runtime.decode_query = 8, 1
        self.input_quant_key_for_step = runtime.nvfp4_input_key


def _norm(k, weight):
    from vllm.config import VllmConfig, set_current_vllm_config

    with set_current_vllm_config(VllmConfig()):
        norm = RMSNorm(k, eps=EPS, dtype=weight.dtype).to(DEVICE)
    norm.weight.data.copy_(weight)
    return norm


@torch.inference_mode()
def test_maybe_rms_norm_nvfp4_dual_keeps_the_eager_norm():
    """Eager runs keep the norm provider (e.g. vllm_c): the plain norm."""
    m, k = 33, 1024
    x, residual, weight = _inputs(m, k)
    norm = _norm(k, weight)
    out, res = maybe_rms_norm_nvfp4_dual(norm, x, residual.clone(), [_PrqLike(k)])
    assert isinstance(out, torch.Tensor)
    first, same = maybe_rms_norm_nvfp4_dual(norm, x, None, [_PrqLike(k)])
    assert same is x and isinstance(first, torch.Tensor)


@torch.inference_mode()
def test_rms_norm_nvfp4_dual_graph_replay():
    """Captured once, replayed on new inputs: bitwise the eager results."""
    m, k = 64, 4096
    x, residual, weight = _inputs(m, k)
    gs = _gs()
    res = residual.clone()
    static_x = x.clone()
    torch.ops.vllm.rms_norm_nvfp4_dual(static_x, res.clone(), weight, EPS, gs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        q, sf, y = torch.ops.vllm.rms_norm_nvfp4_dual(static_x, res, weight, EPS, gs)
    for seed in (1, 2):
        nx, nres, _ = _inputs(m, k, seed)
        static_x.copy_(nx)
        res.copy_(nres)
        graph.replay()
        torch.accelerator.synchronize()
        eres = nres.clone()
        eq, esf, ey = torch.ops.vllm.rms_norm_nvfp4_dual(nx, eres, weight, EPS, gs)
        assert torch.equal(y, ey) and torch.equal(q, eq) and torch.equal(res, eres)
        _assert_scale_rows(sf, esf, m)


@torch.inference_mode()
def test_rms_norm_nvfp4_dual_under_torch_compile():
    """Under torch.compile (key always offered) the graph holds the dual op
    and no single-output NVFP4 quant; results and the residual update are
    bitwise the eager ones."""
    m, k = 40, 2048
    x, residual, weight = _inputs(m, k)
    norm = _norm(k, weight)
    linear = _PrqLike(k)
    graphs = []

    def backend(gm, inputs):
        graphs.append(gm)
        return gm.forward

    def fn(x, residual, consumers):
        out, res = maybe_rms_norm_nvfp4_dual(norm, x, residual, consumers)
        assert isinstance(out, QuantizedActivation)
        return out.data, out.scale, out.unquantized, res

    torch.compiler.reset()
    compiled = torch.compile(fn, backend=backend, fullgraph=True, dynamic=True)
    # The first consumer that needs the rows gets them; others are skipped.
    q, sf, y, res = compiled(x, residual.clone(), [None, linear])
    targets = {str(n.target) for g in graphs for n in g.graph.nodes}
    assert any("rms_norm_nvfp4_dual" in t for t in targets), targets
    assert not any("scaled_fp4_quant" in t for t in targets), targets
    eres = residual.clone()
    eq, esf, ey = torch.ops.vllm.rms_norm_nvfp4_dual(
        x, eres, weight, EPS, linear.input_global_scale_inv
    )
    assert torch.equal(q, eq) and torch.equal(y, ey) and torch.equal(res, eres)
    _assert_scale_rows(sf, esf, m)
    ref_y, ref_res = _native(x, residual, weight)
    assert torch.equal(res, ref_res)
    torch.testing.assert_close(y, ref_y, rtol=2**-6, atol=0)
