# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo's AMD MoE ops: the per-route GEMM2 rows of the ReLU² MXFP4 experts and
the route-major permute map handed to the per-expert norm hook."""

import math
from types import MappingProxyType

import pytest
import torch

from vllm.models.ergo.amd.ops import moe as ergo_moe_ops
from vllm.models.ergo.amd.ops.moe import route_major_permuted_idx
from vllm.platforms import current_platform

# Each token routes to local experts 1 and 2, remote experts 5 and 6, and
# padding (-1).
_ROUTE_ROW = [1, 5, -1, 2, 6, -1, 1, 5]
_LOCAL_MASK = [0, 1, 1, 0, 0, 0, 0, 0]


@pytest.mark.parametrize("num_tokens", [1, 130])
@pytest.mark.parametrize("use_mask", [False, True])
@pytest.mark.parametrize("ids_dtype", [torch.int32, torch.int64])
def test_route_major_permuted_idx(num_tokens, use_mask, ids_dtype):
    """Route (t, k) maps to `t * top_k + k`; padding routes and routes to
    experts outside AITER's 0/1 mask map to `-1`. 130 tokens leave a partial
    last block; `topk_ids` is a view with a padded row stride."""
    top_k = len(_ROUTE_ROW)
    row = torch.tensor(_ROUTE_ROW, dtype=ids_dtype, device="cuda")
    padded = torch.full((num_tokens, top_k + 3), 7, dtype=ids_dtype, device="cuda")
    padded[:, :top_k] = row
    topk_ids = padded[:, :top_k]
    mask = (
        torch.tensor(_LOCAL_MASK, dtype=torch.int32, device="cuda")
        if use_mask
        else None
    )

    local = [e >= 0 and (not use_mask or _LOCAL_MASK[e]) for e in _ROUTE_ROW]
    expected = torch.tensor(
        [
            [t * top_k + k if local[k] else -1 for k in range(top_k)]
            for t in range(num_tokens)
        ],
        dtype=torch.int32,
        device="cuda",
    )
    torch.testing.assert_close(
        route_major_permuted_idx(topk_ids, mask), expected, atol=0, rtol=0
    )


def _on_gfx950_with_aiter() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm._aiter_ops import is_aiter_found_and_supported
    from vllm.platforms.rocm import on_gfx950

    return on_gfx950() and is_aiter_found_and_supported()


@pytest.fixture
def on_cuda():
    with torch.device("cuda"):
        yield


# AITER route configs (activations, block_m, stage-1 and stage-2 kwargs) the
# FlyDSL path must run as given; None is a shape without one (CK-Tile).
_RELU2_ROUTE_CONFIGS = [
    None,
    (
        "bf16",
        16,
        {"tile_n": 64, "tile_k": 256, "k_wave": 4, "b_nt": 2, "xcd_swizzle": 1},
        {"tile_n": 64, "tile_k": 256, "k_wave": 2, "b_nt": 2, "xcd_swizzle": 1},
    ),
    (
        "bf16",
        32,
        {"tile_n": 256, "tile_k": 128, "xcd_swizzle": 4},
        {"tile_n": 256, "tile_k": 128, "xcd_swizzle": 4, "prefetch": 2},
    ),
    (
        "fp8",
        64,
        {"tile_n": 128, "tile_k": 256, "use_async_copy": True},
        {"tile_n": 128, "tile_k": 256, "use_async_copy": True},
    ),
]


def _relu2_experts(num_experts, local_experts, hidden_dim, inter_dim):
    """Gate-only ReLU² MXFP4 weights as `AiterMxfp4Experts` prepares them, and
    their dequantized fp32 values."""
    from aiter import QuantType, dtypes, get_torch_quant
    from aiter.utility.fp4_utils import e8m0_to_f32, mxfp4_to_f32

    from vllm._aiter_ops import rocm_aiter_ops

    num_local = len(local_experts)
    kernel_weights, ref_weights = [], []
    for rows, cols in ((inter_dim, hidden_dim), (hidden_dim, inter_dim)):
        w = torch.randn(num_local * rows, cols, dtype=torch.bfloat16) / math.sqrt(cols)
        w_q, w_scale = get_torch_quant(QuantType.per_1x32)(w, quant_dtype=dtypes.fp4x2)
        w_scale = w_scale.view(torch.uint8)[: num_local * rows, : cols // 32]
        ref_weights.append(
            (
                mxfp4_to_f32(w_q).view(-1, cols // 32, 32)
                * e8m0_to_f32(w_scale).unsqueeze(-1)
            ).view(num_local, rows, cols)
        )
        kernel_weights += [
            rocm_aiter_ops.shuffle_weight_a16w4(
                w_q.view(torch.float4_e2m1fn_x2).view(num_local, rows, -1), 16, False
            ),
            rocm_aiter_ops.shuffle_scale_a16w4(
                w_scale.contiguous().view(torch.float8_e8m0fnu), num_local, False
            ),
        ]
    return kernel_weights, ref_weights


@pytest.mark.skipif(not _on_gfx950_with_aiter(), reason="gfx950 with AITER only")
@pytest.mark.parametrize("num_tokens", [4, 130, 300])
@pytest.mark.parametrize("use_mask", [False, True])
@pytest.mark.parametrize("config", _RELU2_ROUTE_CONFIGS)
def test_relu2_mxfp4_routes(monkeypatch, on_cuda, num_tokens, use_mask, config):
    """One unweighted row per local route, with the stage config AITER's
    tuned table gives: FlyDSL for a config (CK-Tile must not run), CK-Tile
    without one. An MXFP8 config gets both GEMM inputs rounded as vLLM's MXFP8
    quantization rounds them."""
    import aiter.fused_moe

    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quant_dequant,
    )

    mxfp8 = config is not None and config[0] == "fp8"
    a_dtypes = ("bf16", "fp8") if mxfp8 else ("bf16",)
    lookups = []
    if config is not None:
        if not ergo_moe_ops._has_relu2_routes_table():
            pytest.skip("AITER has no tuned FlyDSL ReLU² route stages")
        from aiter.ops.flydsl import moe_relu2_routes

        def lookup(*args, a_dtypes):
            lookups.append(a_dtypes)
            a_dtype, block_m, stage1, stage2 = config
            return moe_relu2_routes.RouteConfig(
                a_dtype,
                block_m,
                MappingProxyType(stage1),
                MappingProxyType(stage2),
                0.0,
            )

        def no_cktile(*args, **kwargs):
            raise AssertionError("a tuned route config ran on CK-Tile")

        monkeypatch.setattr(moe_relu2_routes, "relu2_routes_config", lookup)
        monkeypatch.setattr(aiter.fused_moe, "cktile_moe_stage1", no_cktile)
    else:
        monkeypatch.setattr(ergo_moe_ops, "relu2_routes_config", lambda *a: None)
    torch.manual_seed(0)
    hidden_dim, inter_dim, num_experts, top_k = 1024, 512, 8, 4
    expert_mask = None
    local_experts = list(range(num_experts))
    if use_mask:
        expert_mask = torch.zeros(num_experts + 1, dtype=torch.int32)
        expert_mask[1:num_experts:2] = 1
        local_experts = local_experts[1::2]
    (w1, w1_scale, w2, w2_scale), ref_weights = _relu2_experts(
        num_experts, local_experts, hidden_dim, inter_dim
    )
    hidden_states = torch.randn(num_tokens, hidden_dim, dtype=torch.bfloat16)
    topk_ids = torch.randn(num_tokens, num_experts).topk(top_k, dim=-1).indices

    routes = ergo_moe_ops.rocm_aiter_relu2_mxfp4_routes(
        hidden_states,
        w1,
        w2,
        w1_scale,
        w2_scale,
        topk_ids,
        expert_mask,
        torch.ones(num_tokens * top_k, 1, dtype=torch.float32),
        a_dtypes=a_dtypes,
    )
    assert lookups == ([a_dtypes] if config is not None else [])

    rounding = mxfp8_e4m3_quant_dequant if mxfp8 else lambda x: x.bfloat16()
    expected = torch.zeros(num_tokens, top_k, hidden_dim)
    for slot, expert in enumerate(local_experts):
        tokens, ks = torch.where(topk_ids == expert)
        x = rounding(hidden_states[tokens]).float()
        act = rounding((x @ ref_weights[0][slot].float().T).relu().square()).float()
        expected[tokens, ks] = act @ ref_weights[1][slot].float().T
    local = route_major_permuted_idx(topk_ids, expert_mask).view(-1) >= 0
    actual, expected = routes[local].float(), expected.view(-1, hidden_dim)[local]
    if mxfp8:
        # A ReLU² value at an FP8 rounding midpoint may round either way, which
        # moves its route's row by one W2 column. Without MXFP8 rounding in the
        # reference the error is about 4e-2.
        assert (actual - expected).norm() / expected.norm() < 1e-2
    else:
        torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not _on_gfx950_with_aiter(), reason="gfx950 with AITER only")
def test_relu2_mxfp4_routes_mxfp8_needs_a_config(monkeypatch, on_cuda):
    """MXFP8 alone has no CK-Tile fallback."""
    monkeypatch.setattr(ergo_moe_ops, "relu2_routes_config", lambda *a: None)
    (w1, w1_scale, w2, w2_scale), _ = _relu2_experts(2, [0, 1], 1024, 512)
    with pytest.raises(NotImplementedError, match="MXFP8 ReLU² routes"):
        ergo_moe_ops.rocm_aiter_relu2_mxfp4_routes(
            torch.randn(2, 1024, dtype=torch.bfloat16),
            w1,
            w2,
            w1_scale,
            w2_scale,
            torch.tensor([[0, 1], [1, 0]]),
            None,
            torch.ones(4, 1, dtype=torch.float32),
            a_dtypes=("fp8",),
        )
