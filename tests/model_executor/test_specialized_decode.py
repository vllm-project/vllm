# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Provider contract tests without an accelerator or an installed plugin."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from vllm.model_executor import specialized_decode as sd
from vllm.model_executor.model_loader import utils as loader


@pytest.fixture
def config(monkeypatch):
    monkeypatch.setattr(sd, "_providers", {})
    monkeypatch.setattr(sd, "_platform", lambda: "test")
    return SimpleNamespace(
        additional_config={},
        model_config=SimpleNamespace(architectures=["TestLM"]),
        kernel_config=SimpleNamespace(monokernel=False),
        quant_config=None,
        speculative_config=None,
    )


class _Backbone(nn.Module):
    supports_decode_provider = True

    def __init__(self, *, vllm_config, prefix):
        super().__init__()
        self.layers = nn.ModuleList([nn.Identity() for _ in range(4)])
        self.start_layer, self.end_layer = 1, 3


@pytest.fixture
def load(config, monkeypatch):
    monkeypatch.setattr(
        loader, "set_current_vllm_config", lambda *a, **kw: nullcontext()
    )

    def initialize(cls=_Backbone, model_config=None):
        return loader.initialize_model(
            config, model_class=cls, model_config=model_config
        )

    return initialize


def test_legacy_and_auxiliary_models_do_not_claim_switch(config, load):
    class LegacyModel(_Backbone):
        pass

    config.kernel_config.monokernel = True
    assert not hasattr(load(LegacyModel), "decode_provider")
    assert not hasattr(load(model_config=SimpleNamespace()), "decode_provider")
    with pytest.raises(ValueError, match="no specialized decode provider"):
        load()


@pytest.mark.parametrize("backend", ["auto", "stock"])
def test_stock_does_not_probe_providers(config, load, backend):
    config.additional_config["decode_backend"] = backend
    probe = Mock(side_effect=AssertionError)
    sd.register_decode_provider("TestLM", "test", sd.DecodeProvider("mono", probe))
    assert sd.build_decode_executor(load(), config) is None
    probe.assert_not_called()


def test_selection_is_per_load_and_named_provider_is_strict(config, load):
    mono = sd.DecodeProvider("mono", lambda cfg: ["requires TP4"], priority=100)
    fused = sd.DecodeProvider("fused")
    manual = sd.DecodeProvider("manual", auto=False, priority=200)
    for provider in (mono, fused, manual):
        sd.register_decode_provider("TestLM", "test", provider)
    config.kernel_config.monokernel = True
    assert load().decode_provider is fused
    config.kernel_config.monokernel = False
    config.additional_config["decode_backend"] = "manual"
    assert load().decode_provider is manual
    config.additional_config["decode_backend"] = "mono"
    with pytest.raises(ValueError, match="requires TP4"):
        load()
    config.additional_config["decode_backend"] = "unknown"
    with pytest.raises(ValueError, match="no such specialized decode provider"):
        load()


def test_auto_selection_is_platform_scoped_and_deterministic(config):
    config.kernel_config.monokernel = True
    sd.register_decode_provider(
        "TestLM", "other", sd.DecodeProvider("other", priority=99)
    )
    for name, priority in [("fallback", 0), ("z", 1), ("a", 1)]:
        sd.register_decode_provider(
            "TestLM", "test", sd.DecodeProvider(name, priority=priority)
        )
    assert sd.selected_decode_provider(config) == "a"


def test_switch_refuses_before_construction(config, load):
    class Unbuildable(_Backbone):
        supports_decode_provider = True

        def __init__(self, *, vllm_config, prefix):
            pytest.fail("constructed model before admission")

    config.additional_config["decode_backend"] = "latency_specialized"
    sd.register_decode_provider(
        "TestLM", "test", sd.DecodeProvider("mono", lambda cfg: ["requires TP4"])
    )
    with pytest.raises(ValueError, match="requires TP4"):
        load(Unbuildable)


def test_build_and_per_forward_fallback(config, load):
    executor = Mock()

    def build(model, cfg):
        sd.attach_executor(model, executor)
        return executor

    config.additional_config["decode_backend"] = "mono"
    sd.register_decode_provider(
        "TestLM", "test", sd.DecodeProvider("mono", build=build)
    )
    model = load()
    assert sd.build_decode_executor(model, config) is executor
    positions = torch.arange(2)
    # An empty Sequential is callable but falsey; only None means fallback.
    replacement = nn.Sequential()
    step = Mock()
    step.layer.side_effect = [replacement, None]
    executor.plan.side_effect = [step, None]
    assert list(sd.specialized_decode_layers(model, positions, None)) == [
        (1, replacement),
        (2, model.layers[2]),
    ]
    assert list(sd.specialized_decode_layers(model, positions, None)) == [
        (1, model.layers[1]),
        (2, model.layers[2]),
    ]
    assert executor.plan.call_count == 2
