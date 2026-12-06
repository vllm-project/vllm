# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MXFP4 MoE on AITER when BF16 activations are requested for a SiLU layer.

AITER_MXFP4_BF16 experts compute with MXFP8 by default. When the user requests
BF16 activations, they keep them if aiter runs the layer as a16w4; otherwise
the oracle selects AITER_TRITON_MXFP4_BF16. The gfx950 check and aiter's a16w4
capability are patched, so these tests run on any ROCm GPU with aiter.
"""

import os

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_rocm():
    pytest.skip("ROCm only", allow_module_level=True)

from vllm._aiter_ops import is_aiter_found_and_supported, rocm_aiter_ops

if not is_aiter_found_and_supported():
    pytest.skip("requires aiter", allow_module_level=True)

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEParallelConfig,
    RoutingMethodType,
)
from vllm.model_executor.layers.fused_moe.experts.rocm_aiter_moe import (
    mxfp4_w4a16_extra_kwargs,
)
from vllm.model_executor.layers.fused_moe.oracle import mxfp4 as oracle
from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import (
    Mxfp4MoeBackend,
    aiter_mxfp4_bf16_activations,
    convert_weight_to_mxfp4_moe_kernel_format,
    make_mxfp4_moe_quant_config,
    select_mxfp4_moe_backend,
)


def _silu_config(activation: MoEActivation = MoEActivation.SILU):
    # Qwen3-30B-A3B's routed experts at TP2.
    return FusedMoEConfig(
        num_experts=128,
        experts_per_token=8,
        hidden_dim=2048,
        intermediate_size=384,
        num_local_experts=128,
        num_logical_experts=128,
        moe_parallel_config=FusedMoEParallelConfig.make_no_parallel(),
        activation=activation,
        in_dtype=torch.bfloat16,
        device="cuda",
        routing_method=RoutingMethodType.Renormalize,
    )


@pytest.fixture
def gfx950_aiter(monkeypatch: pytest.MonkeyPatch):
    import vllm.platforms.rocm as rocm

    monkeypatch.setattr(rocm, "on_gfx950", lambda: True)
    monkeypatch.setattr(rocm, "on_gfx1250", lambda: False)
    monkeypatch.setenv("VLLM_ROCM_USE_AITER", "1")
    monkeypatch.setenv("VLLM_ROCM_USE_AITER_MOE", "1")
    monkeypatch.setattr(rocm_aiter_ops, "_AITER_ENABLED", True)
    monkeypatch.setattr(rocm_aiter_ops, "_FMOE_ENABLED", True)
    monkeypatch.setattr(
        rocm_aiter_ops, "fused_moe_supports_quant_dtype_a", lambda: True
    )


def _request_bf16(monkeypatch: pytest.MonkeyPatch) -> None:
    # What an explicit `quantization_config.moe.activation: null` resolves to.
    monkeypatch.setattr(oracle, "_user_moe_activation_override", lambda: None)
    monkeypatch.setattr(oracle, "_user_moe_activation_override_is_set", lambda: True)


def _aiter_runs_silu_a16w4(monkeypatch: pytest.MonkeyPatch, runs: bool) -> None:
    monkeypatch.setattr(
        rocm_aiter_ops, "supports_silu_a16w4_moe", lambda **kwargs: runs
    )


@pytest.mark.parametrize("runs", [True, False])
def test_requested_bf16_selects_a_backend_that_keeps_it(
    monkeypatch, gfx950_aiter, runs
):
    _request_bf16(monkeypatch)
    _aiter_runs_silu_a16w4(monkeypatch, runs)
    config = _silu_config()

    backend, _ = select_mxfp4_moe_backend(config, activation_key=None)

    assert backend == (
        Mxfp4MoeBackend.AITER_MXFP4_BF16
        if runs
        else Mxfp4MoeBackend.AITER_TRITON_MXFP4_BF16
    )
    assert aiter_mxfp4_bf16_activations(config, None) is runs


@pytest.mark.parametrize("runs", [True, False])
def test_default_is_unchanged(monkeypatch, gfx950_aiter, runs):
    _aiter_runs_silu_a16w4(monkeypatch, runs)
    config = _silu_config()

    backend, _ = select_mxfp4_moe_backend(config, activation_key=None)

    assert backend == Mxfp4MoeBackend.AITER_MXFP4_BF16
    assert not aiter_mxfp4_bf16_activations(config, None)


def test_only_silu_layers_switch_to_bf16(monkeypatch, gfx950_aiter):
    _request_bf16(monkeypatch)
    _aiter_runs_silu_a16w4(monkeypatch, True)
    config = _silu_config(MoEActivation.SWIGLUOAI)

    assert not aiter_mxfp4_bf16_activations(config, None)


def test_bf16_activations_reach_fused_moe(gfx950_aiter):
    from aiter import dtypes

    config = _silu_config()
    scale = torch.empty(0)

    bf16 = make_mxfp4_moe_quant_config(
        Mxfp4MoeBackend.AITER_MXFP4_BF16,
        w1_scale=scale,
        w2_scale=scale,
        moe_config=config,
        aiter_bf16_activations=True,
    )
    default = make_mxfp4_moe_quant_config(
        Mxfp4MoeBackend.AITER_MXFP4_BF16,
        w1_scale=scale,
        w2_scale=scale,
        moe_config=config,
    )

    assert mxfp4_w4a16_extra_kwargs(bf16, config)["q_dtype_a"] == dtypes.bf16
    assert "q_dtype_a" not in mxfp4_w4a16_extra_kwargs(default, config)


def test_bf16_weights_take_the_a16w4_interleaved_layout(monkeypatch, gfx950_aiter):
    from aiter.ops.shuffle import shuffle_scale_a16w4, shuffle_weight_a16w4

    monkeypatch.delenv("AITER_BF16_FP8_MOE_BOUND", raising=False)
    num_experts, hidden, inter = 4, 256, 256
    torch.manual_seed(0)
    w13 = torch.randint(
        0, 256, (num_experts, 2 * inter, hidden // 2), dtype=torch.uint8
    )
    w2 = torch.randint(0, 256, (num_experts, hidden, inter // 2), dtype=torch.uint8)
    s13 = torch.randint(
        118, 130, (num_experts, 2 * inter, hidden // 32), dtype=torch.uint8
    )
    s2 = torch.randint(118, 130, (num_experts, hidden, inter // 32), dtype=torch.uint8)

    out_w13, out_w2, out_s13, out_s2, _, _ = convert_weight_to_mxfp4_moe_kernel_format(
        Mxfp4MoeBackend.AITER_MXFP4_BF16,
        torch.nn.Module(),
        w13,
        w2,
        s13,
        s2,
        activation=MoEActivation.SILU,
        aiter_bf16_activations=True,
    )

    fp4, e8m0 = torch.float4_e2m1fn_x2, torch.float8_e8m0fnu
    s13_ref = shuffle_scale_a16w4(
        s13.view(e8m0).view(-1, hidden // 32), num_experts, True
    )
    s2_ref = shuffle_scale_a16w4(
        s2.view(e8m0).view(-1, inter // 32), num_experts, False
    )
    for got, ref in (
        (out_w13, shuffle_weight_a16w4(w13.view(fp4), 16, True)),
        (out_w2, shuffle_weight_a16w4(w2.view(fp4), 16, False)),
        (out_s13, s13_ref),
        (out_s2, s2_ref),
    ):
        assert torch.equal(got.view(torch.uint8), ref.view(torch.uint8))
    assert out_w13.is_shuffled and out_w2.is_shuffled
    assert "AITER_BF16_FP8_MOE_BOUND" not in os.environ
