# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight-layout contracts of the gfx1250 W4A4 MoE preshuffled path, checked
on CPU without launching a kernel:

- the oracle interleaves SILU gate/up rows as [g0, u0, g1, u1, ...], the order
  the fused swiglu epilogue reads;
- process_weights_after_loading shuffles the [E, K/2, N] views into a decode
  view whose last dim is N // 16 (the kernel launcher multiplies it back by 16);
- the FlyDSL grouped MoE gets those bytes as zero-copy views, identical to what
  AITER's own MoE weight shuffle produces.
"""

import pytest
import torch

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.platforms import current_platform

pytest.importorskip("aiter.ops.shuffle")

from vllm.model_executor.layers.fused_moe.experts.aiter_mxfp4_w4a4_moe import (  # noqa: E402
    AiterW4A4ExpertsMonolithic,
    _flydsl_moe_views,
)
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (  # noqa: E402
    Mxfp4MoeBackend,
    _interleave_gate_up_rows,
    convert_gpt_oss_weight_to_mxfp4_moe_kernel_format,
)

ON_GFX1250 = False
if current_platform.is_rocm():
    from vllm.platforms.rocm import on_gfx1250

    ON_GFX1250 = on_gfx1250()


def test_interleave_gate_up_rows_order():
    num_experts, n, inner = 2, 4, 3
    gate = torch.arange(num_experts * n * inner).view(num_experts, n, inner)
    up = gate + 1000
    out = _interleave_gate_up_rows(torch.cat([gate, up], dim=1))
    assert out.shape == (num_experts, 2 * n, inner)
    torch.testing.assert_close(out[:, 0::2], gate)
    torch.testing.assert_close(out[:, 1::2], up)


@pytest.mark.parametrize(("n", "k_half"), [(512, 256), (1536, 2048)])
def test_preshuffled_weight_view_restores_n_with_times_16(n, k_half):
    num_experts = 2
    layer = torch.nn.Module()
    for name in ("w13_weight", "w2_weight"):
        storage = torch.randint(0, 256, (num_experts, n, k_half), dtype=torch.uint8)
        # The oracle hands over [E, K/2, N] views of [E, N, K/2] storage.
        layer.register_parameter(
            name, torch.nn.Parameter(storage.transpose(1, 2), requires_grad=False)
        )
    originals = {name: getattr(layer, name).data.clone() for name in ("w13_weight",)}

    experts = AiterW4A4ExpertsMonolithic.__new__(AiterW4A4ExpertsMonolithic)
    experts.preshuffle_weights = True
    experts.process_weights_after_loading(layer)

    for name in ("w13_weight", "w2_weight"):
        w = getattr(layer, name)
        assert w.dtype == torch.uint8
        assert w.shape == (num_experts, k_half * 16, n // 16)
        # The launcher's correction: preshuffled N = last dim * 16.
        assert w.shape[-1] * 16 == n
    # The shuffle only reorders bytes within each expert.
    before = originals["w13_weight"].reshape(num_experts, -1).sort(dim=-1).values
    after = layer.w13_weight.data.reshape(num_experts, -1).sort(dim=-1).values
    assert torch.equal(before, after)


def test_unshuffled_weights_are_left_alone():
    layer = torch.nn.Module()
    w = torch.nn.Parameter(
        torch.zeros(1, 32, 16, dtype=torch.uint8), requires_grad=False
    )
    layer.register_parameter("w13_weight", w)
    experts = AiterW4A4ExpertsMonolithic.__new__(AiterW4A4ExpertsMonolithic)
    experts.preshuffle_weights = False
    experts.process_weights_after_loading(layer)
    assert layer.w13_weight is w


# AITER's MoE weight shuffle is arch-specific; compare against its gfx1250 one.
@pytest.mark.skipif(not ON_GFX1250, reason="Requires gfx1250")
def test_flydsl_views_match_aiter_moe_shuffle():
    from aiter.ops.shuffle import moe_shuffle_scale, moe_shuffle_weight

    num_experts, hidden, inter = 4, 512, 256
    shapes = [
        (2 * inter, hidden // 2),
        (hidden, inter // 2),
        (2 * inter, hidden // 32),
        (hidden, inter // 32),
    ]
    raw = [torch.randint(0, 256, (num_experts, *s), dtype=torch.uint8) for s in shapes]
    layer = torch.nn.Module()
    layer.activation = MoEActivation.SWIGLUOAI_UNINTERLEAVE
    w13, w2, w13_scale, w2_scale, _, _ = (
        convert_gpt_oss_weight_to_mxfp4_moe_kernel_format(
            mxfp4_backend=Mxfp4MoeBackend.AITER_TRITON_MXFP4_MXFP4,
            layer=layer,
            w13_weight=raw[0].clone(),
            w2_weight=raw[1].clone(),
            w13_weight_scale=raw[2].clone(),
            w2_weight_scale=raw[3].clone(),
        )
    )
    for name, w in (("w13_weight", w13), ("w2_weight", w2)):
        layer.register_parameter(name, torch.nn.Parameter(w, requires_grad=False))
    experts = AiterW4A4ExpertsMonolithic.__new__(AiterW4A4ExpertsMonolithic)
    experts.preshuffle_weights = True
    experts.process_weights_after_loading(layer)

    views = _flydsl_moe_views(layer.w13_weight, layer.w2_weight, w13_scale, w2_scale)
    assert views is not None
    stored = (layer.w13_weight, layer.w2_weight, w13_scale, w2_scale)
    assert all(v.data_ptr() == t.data_ptr() for v, t in zip(views, stored))
    fp4, e8m0 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu
    expected = [
        moe_shuffle_weight(raw[0].view(fp4), num_experts, True, gate_up=True),
        moe_shuffle_weight(raw[1].view(fp4), num_experts),
        moe_shuffle_scale(
            raw[2].view(e8m0).flatten(0, 1), num_experts, True, gate_up=True
        ),
        moe_shuffle_scale(
            raw[3].view(e8m0).flatten(0, 1), num_experts, False, gate_up=False
        ),
    ]
    for view, ref in zip(views, expected):
        assert view.shape == ref.shape
        assert torch.equal(view, ref.contiguous().view(torch.uint8))
    assert views[0].is_shuffled and views[1].is_shuffled
    # Weights that are not transposed views of contiguous storage are refused.
    assert _flydsl_moe_views(*raw) is None
