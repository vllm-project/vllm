# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The online FP8 methods honour a kernel's UE8M0 weight-scale requirement."""

from types import SimpleNamespace

import torch

from vllm.model_executor.layers.quantization.online import fp8 as online_fp8


def _is_power_of_two(t: torch.Tensor) -> bool:
    return bool(torch.all((t.view(torch.int32) & 0x7FFFFF) == 0))


def _method(monkeypatch, wants_ue8m0: bool, chosen: dict):
    def fake_quant(weight, scale):
        chosen["scale"] = scale
        return weight.to(torch.float8_e4m3fn)

    monkeypatch.setattr(online_fp8, "_fp8_quant_per_channel", fake_quant)
    monkeypatch.setattr(online_fp8, "is_weights_pre_processed", lambda: False)
    monkeypatch.setattr(online_fp8, "expose_input_quant_key", lambda *a: None)
    monkeypatch.setattr(online_fp8, "replace_parameter", lambda layer, name, t: setattr(layer, name, t))
    monkeypatch.setattr(online_fp8, "amax_for_tp_weight_quant", lambda amax, sharded: amax)
    monkeypatch.setattr(online_fp8, "_is_tp_sharded", lambda layer, reduces_output_dim: False)
    method = online_fp8.Fp8PtpcOnlineLinearMethod.__new__(online_fp8.Fp8PtpcOnlineLinearMethod)
    method.fp8_linear = SimpleNamespace(
        wants_ue8m0_weight_scale=wants_ue8m0, process_weights_after_loading=lambda layer: None
    )
    method.get_weight_for_quantization = lambda layer: layer.weight
    method.release_requantization_source_weights = lambda layer: None
    return method


def test_channel_scale_is_exact_by_default():
    amax = torch.tensor([[1.0], [0.3828], [448.0]])

    scale = online_fp8._fp8_channel_scale(amax)

    assert torch.allclose(scale, amax / 448.0)
    assert not _is_power_of_two(scale)


def test_channel_scale_ue8m0_rounds_up_and_never_clips():
    amax = torch.tensor([[1e-6], [0.3828], [448.0]])

    scale = online_fp8._fp8_channel_scale_ue8m0(amax)

    assert _is_power_of_two(scale)
    assert torch.all(scale * 448.0 >= amax)
    # Rounding up only gives up range headroom: at most one power of two.
    assert torch.all(scale <= 2.0 * online_fp8._fp8_channel_scale(amax).clamp_min(1e-30))


def test_default_kernel_keeps_the_exact_scale(monkeypatch):
    chosen = {}
    layer = SimpleNamespace(weight=torch.rand(8, 16, dtype=torch.bfloat16) * 0.3)

    _method(monkeypatch, False, chosen).process_weights_after_loading(layer)

    assert not _is_power_of_two(chosen["scale"])


def test_ue8m0_kernel_gets_a_power_of_two_scale(monkeypatch):
    chosen = {}
    layer = SimpleNamespace(weight=torch.rand(8, 16, dtype=torch.bfloat16) * 0.3)

    _method(monkeypatch, True, chosen).process_weights_after_loading(layer)

    assert _is_power_of_two(chosen["scale"])
