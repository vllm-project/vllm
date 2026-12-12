# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.config import LoadConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.layers.fused_moe.layer import FusedMoEFactory
from vllm.model_executor.layers.fused_moe.router.fused_topk_bias_router import (
    FusedTopKBiasRouter,
)
from vllm.model_executor.model_loader.default_loader import DefaultModelLoader
from vllm.model_executor.models.utils import AutoWeightsLoader


def _make_model(
    *,
    with_bias: bool = True,
    explicit_router: bool = False,
    distinct_router_bias: bool = False,
    num_experts: int = 4,
    bias_as_tensor: bool = False,
    bias_as_buffer: bool = False,
):
    bias = None
    if with_bias:
        bias = torch.zeros(num_experts, dtype=torch.float32)
        if bias_as_buffer:
            bias = torch.nn.Buffer(bias, persistent=True)
        elif not bias_as_tensor:
            bias = torch.nn.Parameter(bias, requires_grad=False)
    router = None
    if explicit_router:
        router_bias = (
            torch.nn.Parameter(torch.zeros_like(bias), requires_grad=False)
            if distinct_router_bias
            else bias
        )
        router = FusedTopKBiasRouter(
            top_k=2,
            global_num_experts=num_experts,
            e_score_correction_bias=router_bias,
            scoring_func="sigmoid",
        )
    with set_current_vllm_config(VllmConfig()):
        runner = FusedMoEFactory(
            num_experts=num_experts,
            top_k=2,
            hidden_size=128,
            intermediate_size=128,
            params_dtype=torch.float32,
            tp_size=1,
            dp_size=1,
            pcp_size=1,
            prefix="experts",
            scoring_func="sigmoid",
            renormalize=True,
            e_score_correction_bias=bias,
            router=router,
        )
    root = torch.nn.Module()
    root.add_module("experts", runner)
    return root, bias


def _checkpoint(bias: torch.Tensor | None = None, num_experts: int = 4):
    weights = []
    if bias is not None:
        weights.append(("experts.e_score_correction_bias", bias))
    for expert in range(num_experts):
        for part, shape, value in (
            ("gate_proj", (128, 128), 1.0),
            ("up_proj", (128, 128), 2.0),
            ("down_proj", (128, 128), 3.0),
        ):
            weights.append(
                (
                    f"experts.{expert}.{part}.weight",
                    torch.full(shape, value + expert),
                )
            )
    return weights


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("explicit_router", [False, True])
def test_bias_is_loaded_and_strictly_accounted(dist_init, dtype, explicit_router):
    root, bias = _make_model(explicit_router=explicit_router)
    value = torch.tensor([0.25, -0.5, 1.5, -2.0], dtype=dtype)

    loaded = AutoWeightsLoader(root).load_weights(_checkpoint(value))

    torch.testing.assert_close(bias.cpu(), value.float().cpu(), rtol=0, atol=0)
    assert root.experts.router.e_score_correction_bias is bias
    assert root.experts.routed_experts.e_score_correction_bias is bias
    assert "experts.router.e_score_correction_bias" in loaded
    assert "experts.routed_experts.e_score_correction_bias" in loaded
    DefaultModelLoader(LoadConfig()).track_weights_loading(root, loaded)


def test_reload_updates_both_real_parameter_aliases(dist_init):
    root, bias = _make_model(explicit_router=True)
    for value in (
        torch.tensor([0.25, -0.5, 1.5, -2.0]),
        torch.tensor([-1.0, 2.0, -3.0, 4.0]),
    ):
        loaded = AutoWeightsLoader(root).load_weights(_checkpoint(value))
        torch.testing.assert_close(bias.cpu(), value, rtol=0, atol=0)
        assert root.experts.router.e_score_correction_bias is bias
        DefaultModelLoader(LoadConfig()).track_weights_loading(root, loaded)


def test_missing_bias_still_fails_strict_check(dist_init):
    root, bias = _make_model()
    loaded = AutoWeightsLoader(root).load_weights(_checkpoint())

    with pytest.raises(ValueError, match="e_score_correction_bias"):
        DefaultModelLoader(LoadConfig()).track_weights_loading(root, loaded)
    torch.testing.assert_close(bias.cpu(), torch.zeros(4), rtol=0, atol=0)


def test_wrong_bias_shape_is_rejected(dist_init):
    root, _ = _make_model()
    with pytest.raises(ValueError, match="shape"):
        AutoWeightsLoader(root).load_weights(_checkpoint(torch.ones(3)))


def test_unconfigured_bias_is_rejected(dist_init):
    root, _ = _make_model(with_bias=False)
    with pytest.raises(ValueError, match="bias"):
        AutoWeightsLoader(root).load_weights(_checkpoint(torch.ones(4)))


def test_projection_only_model_without_bias_remains_loadable(dist_init):
    root, _ = _make_model(with_bias=False)
    loaded = AutoWeightsLoader(root).load_weights(_checkpoint())
    DefaultModelLoader(LoadConfig()).track_weights_loading(root, loaded)


def test_distinct_router_bias_is_not_reported_as_loaded(dist_init):
    root, bias = _make_model(explicit_router=True, distinct_router_bias=True)
    value = torch.tensor([0.25, -0.5, 1.5, -2.0])

    loaded = AutoWeightsLoader(root).load_weights(_checkpoint(value))

    torch.testing.assert_close(bias.cpu(), value, rtol=0, atol=0)
    assert root.experts.router.e_score_correction_bias is not bias
    assert "experts.routed_experts.e_score_correction_bias" in loaded
    assert "experts.router.e_score_correction_bias" not in loaded
    with pytest.raises(ValueError, match="router.e_score_correction_bias"):
        DefaultModelLoader(LoadConfig()).track_weights_loading(root, loaded)


@pytest.mark.parametrize("convert_dtype", [False, True])
def test_simulated_bias_buffer_is_not_overwritten(
    monkeypatch, dist_init, convert_dtype
):
    import vllm.envs as envs

    monkeypatch.setitem(
        envs.environment_variables,
        "VLLM_MOE_ROUTING_SIMULATION_STRATEGY",
        lambda: "uniform_random",
    )
    root, bias = _make_model()
    if convert_dtype:
        root.to(torch.float64)
    value = torch.tensor([0.25, -0.5, 1.5, -2.0])

    loaded = AutoWeightsLoader(root).load_weights(_checkpoint(value))

    experts = root.experts.routed_experts
    simulated_bias = experts.e_score_correction_bias
    assert "e_score_correction_bias" in experts._non_persistent_buffers_set
    if convert_dtype:
        assert simulated_bias.dtype == torch.float64
    else:
        assert isinstance(simulated_bias, torch.nn.Buffer)
    torch.testing.assert_close(
        simulated_bias, torch.zeros_like(simulated_bias), rtol=0, atol=0
    )
    torch.testing.assert_close(bias, torch.zeros_like(bias), rtol=0, atol=0)
    assert "experts.routed_experts.e_score_correction_bias" in loaded
    DefaultModelLoader(LoadConfig()).track_weights_loading(root, loaded)


def test_plain_tensor_bias_is_loaded(dist_init):
    root, bias = _make_model(bias_as_tensor=True)
    value = torch.tensor([0.25, -0.5, 1.5, -2.0])

    loaded = AutoWeightsLoader(root).load_weights(_checkpoint(value))

    torch.testing.assert_close(bias, value, rtol=0, atol=0)
    assert "experts.routed_experts.e_score_correction_bias" in loaded


def test_persistent_buffer_bias_is_loaded(dist_init):
    root, bias = _make_model(bias_as_buffer=True)
    value = torch.tensor([0.25, -0.5, 1.5, -2.0])

    loaded = AutoWeightsLoader(root).load_weights(_checkpoint(value))

    torch.testing.assert_close(bias, value, rtol=0, atol=0)
    assert "experts.routed_experts.e_score_correction_bias" in loaded
    assert "experts.router.e_score_correction_bias" in loaded
    DefaultModelLoader(LoadConfig()).track_weights_loading(root, loaded)
