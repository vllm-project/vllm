# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dual gated RMSNorm + NVFP4 producer (vllm::gated_rms_norm_nvfp4_dual):
Mamba2 group norm (Nemotron-H out_proj) and Qwen3.5 GDN head norm."""

import pytest
import torch
import torch.nn.functional as F

import vllm.model_executor.layers.quantization.modelopt_prq as prq
from vllm.platforms import current_platform

if not (current_platform.is_cuda() and current_platform.has_device_capability(100)):
    pytest.skip("NVFP4 norm-quant requires SM100+", allow_module_level=True)

from vllm import _custom_ops as ops  # noqa: E402
from vllm.model_executor.layers.fusion.quant_activation import (  # noqa: E402
    QuantizedActivation,
)
from vllm.model_executor.layers.fusion.rms_nvfp4_quant import (  # noqa: E402
    gated_rms_norm_nvfp4_dual_for,
)
from vllm.models.qwen3_5.common.fused_gdn_gated_norm import (  # noqa: E402
    fused_gdn_gated_rms_norm,
)

DEVICE = "cuda"
EPS = 1e-5


def _inputs(m, k, seed=0, packed=False):
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    x = torch.randn(m, k, generator=g, device=DEVICE).bfloat16()
    # The gate is a strided view of a wider projection, as in the models.
    zbuf = torch.randn(m, 2 * k if packed else k, generator=g, device=DEVICE)
    return x, zbuf.bfloat16()[:, :k]


def _mixer2_native(x, z, w, group):
    # Mixer2RMSNormGated.forward_native, n_groups > 1, one TP rank.
    h = x * F.silu(z.to(torch.float32))
    hg = h.view(x.shape[0], -1, group)
    hg = hg * torch.rsqrt(hg.pow(2).mean(-1, keepdim=True) + EPS)
    return w * hg.view_as(h).to(x.dtype)


def _assert_scale_rows(sf, sf_ref, m):
    mt = (m + 127) // 128
    got = sf.view(torch.uint8).reshape(mt, -1, 32, 4, 4)
    want = sf_ref.view(torch.uint8).reshape(mt, -1, 32, 4, 4)
    r = torch.arange(m, device=sf.device)
    a = got[r // 128, :, r % 32, (r // 32) % 4]
    b = want[r // 128, :, r % 32, (r // 32) % 4]
    assert torch.equal(a, b)


def _gs(value=17.125):
    return torch.tensor([value], dtype=torch.float32, device=DEVICE)


def _op(x, z, w, head, gs, mamba):
    return torch.ops.vllm.gated_rms_norm_nvfp4_dual(
        x, z, w, EPS, head, gs, not mamba, mamba, mamba
    )


@pytest.mark.parametrize("m", [1, 3, 128, 129, 700])
@pytest.mark.parametrize("k,group", [(8192, 1024), (2048, 256)])
@torch.inference_mode()
def test_mamba2_group_norm_dual(m, k, group):
    """The output matches Mixer2RMSNormGated.forward_native up to rare last-bit
    differences; q and scales are bitwise scaled_fp4_quant of y."""
    x, z = _inputs(m, k, packed=True)
    w = (torch.rand(k, device=DEVICE) * 2).bfloat16()
    q, sf, y = _op(x, z, w, group, _gs(), mamba=True)
    ref = _mixer2_native(x, z, w, group)
    assert (y != ref).float().mean().item() <= 1e-3
    torch.testing.assert_close(y, ref, rtol=2**-6, atol=1e-6)
    q_ref, sf_ref = ops.scaled_fp4_quant(y, _gs(), True)
    assert torch.equal(q, q_ref.view(torch.uint8))
    _assert_scale_rows(sf, sf_ref, m)


@pytest.mark.parametrize("m", [1, 5, 128, 300])
@torch.inference_mode()
def test_gdn_head_norm_dual_matches_the_gdn_kernel(m):
    """GDN (norm before a SiLU gate, shared per-head weight): y is bitwise the
    existing fused_gdn_gated_rms_norm output."""
    heads, dim = 48, 128
    x, z = _inputs(m, heads * dim, seed=1, packed=True)
    w = (torch.rand(dim, device=DEVICE) * 2).bfloat16()
    q, sf, y = _op(x, z, w, dim, _gs(), mamba=False)
    ref = torch.empty_like(x)
    fused_gdn_gated_rms_norm(
        x=x,
        z=z,
        weight=w,
        out=ref,
        eps=EPS,
        num_v_heads=heads,
        head_v_dim=dim,
        norm_before_gate=True,
        activation="silu",
    )
    assert torch.equal(y, ref)
    q_ref, sf_ref = ops.scaled_fp4_quant(y, _gs(), True)
    assert torch.equal(q, q_ref.view(torch.uint8))
    _assert_scale_rows(sf, sf_ref, m)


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


@torch.inference_mode()
def test_gated_dual_graph_replay_and_compile():
    """Captured once and replayed on new inputs, and under torch.compile
    (graph holds the dual op): bitwise the eager results."""
    m, k, group = 64, 2048, 256
    x, z = _inputs(m, k)
    w = (torch.rand(k, device=DEVICE) * 2).bfloat16()
    gs = _gs()
    sx, sz = x.clone(), z.clone()
    _op(sx, sz, w, group, gs, mamba=True)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        q, sf, y = _op(sx, sz, w, group, gs, mamba=True)
    for seed in (1, 2):
        nx, nz = _inputs(m, k, seed)
        sx.copy_(nx)
        sz.copy_(nz)
        graph.replay()
        torch.accelerator.synchronize()
        eq, esf, ey = _op(nx, nz, w, group, gs, mamba=True)
        assert torch.equal(y, ey) and torch.equal(q, eq)
        _assert_scale_rows(sf, esf, m)

    linear = _PrqLike(k)
    graphs = []

    def backend(gm, inputs):
        graphs.append(gm)
        return gm.forward

    def fn(x, z):
        qa = gated_rms_norm_nvfp4_dual_for(
            x, z, w, EPS, group, linear, weight_per_head=True, round_normed=True
        )
        assert isinstance(qa, QuantizedActivation)
        return qa.data, qa.scale, qa.unquantized

    torch.compiler.reset()
    out = torch.compile(fn, backend=backend, fullgraph=True, dynamic=True)(x, z)
    targets = {str(n.target) for g in graphs for n in g.graph.nodes}
    assert any("gated_rms_norm_nvfp4_dual" in t for t in targets), targets
    assert not any("scaled_fp4_quant" in t for t in targets), targets
    ref = _op(x, z, w, group, linear.input_global_scale_inv, mamba=True)
    assert torch.equal(out[0], ref[0]) and torch.equal(out[2], ref[2])
    _assert_scale_rows(out[1], ref[1], m)
    # Eager, without a forward context (no step): the plain norm.
    assert (
        gated_rms_norm_nvfp4_dual_for(x, z, w, EPS, group, linear, weight_per_head=True)
        is None
    )
