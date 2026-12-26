# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import pytest
from torch import nn

import vllm.model_executor.models.bailing_moe_linear as bailing_moe_linear


class _FakeGateLinear(nn.Module):
    def __init__(self, hidden_size, num_experts, **kwargs):
        super().__init__()
        self.expert_bias = None


@pytest.fixture
def patched_moe(monkeypatch):
    factory_calls = []

    def fake_factory(**kwargs):
        factory_calls.append(kwargs)
        return SimpleNamespace(**kwargs)

    monkeypatch.setattr(
        bailing_moe_linear, "get_tensor_model_parallel_world_size", lambda: 1
    )
    monkeypatch.setattr(bailing_moe_linear, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(bailing_moe_linear, "GateLinear", _FakeGateLinear)
    monkeypatch.setattr(bailing_moe_linear, "FusedMoEFactory", fake_factory)
    return factory_calls


def _config(score_function, expert_bias_enabled):
    return SimpleNamespace(
        hidden_size=8,
        num_experts=4,
        num_experts_per_tok=2,
        num_shared_experts=0,
        moe_intermediate_size=16,
        moe_router_enable_expert_bias=expert_bias_enabled,
        score_function=score_function,
    )


@pytest.mark.parametrize(
    ("score_function", "expert_bias_enabled", "expected_score_function"),
    [
        (None, True, "sigmoid"),
        (None, False, "softmax"),
        ("sigmoid", True, "sigmoid"),
        ("softmax", False, "softmax"),
    ],
)
def test_score_function_and_correction_bias_valid(
    patched_moe, score_function, expert_bias_enabled, expected_score_function
):
    model = bailing_moe_linear.BailingMoeV25(
        _config(score_function, expert_bias_enabled)
    )

    assert model.score_function == expected_score_function
    assert patched_moe[-1]["scoring_func"] == expected_score_function
    assert (
        patched_moe[-1]["e_score_correction_bias"] is not None
    ) is expert_bias_enabled


@pytest.mark.parametrize(
    ("score_function", "expert_bias_enabled"),
    [("softmax", True), ("sigmoid", False), ("invalid", False)],
)
def test_score_function_and_correction_bias_invalid(
    patched_moe, score_function, expert_bias_enabled
):
    with pytest.raises(ValueError, match="score_function and correction_bias"):
        bailing_moe_linear.BailingMoeV25(_config(score_function, expert_bias_enabled))
