# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for kernel-format in-place weight reload (`is_checkpoint_format=False`)."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

import vllm.model_executor.layers.quantization.modelopt as modelopt_mod
from vllm.model_executor.layers.fused_moe.oracle.nvfp4 import NvFp4MoeBackend
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.model_executor.layers.quantization.modelopt import ModelOptNvFp4FusedMoE
from vllm.model_executor.model_loader.reload.inplace import reload_weights
from vllm.model_executor.utils import is_weights_pre_processed, refill_derived


def _param(t: torch.Tensor) -> nn.Parameter:
    return nn.Parameter(t, requires_grad=False)


class _DummyMoEKernel:
    def __init__(self) -> None:
        self.keep_constants_calls = 0
        self.process_calls = 0
        self.fused_experts = self

    def keep_constants(self, layer: nn.Module) -> None:
        self.keep_constants_calls += 1

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        self.process_calls += 1


@pytest.mark.parametrize(
    "backend",
    [NvFp4MoeBackend.FLASHINFER_TRTLLM, NvFp4MoeBackend.VLLM_CUTLASS],
)
def test_nvfp4_moe_kernel_format_reload_refreshes_gscales_in_place(
    monkeypatch, backend: NvFp4MoeBackend
) -> None:
    """Kernel-format reload must rerun supported quant methods under
    `weights_already_processed()` so NVFP4 MoE activation global scales
    (`a1_gscale`, `a2_gscale`) refresh in place instead of staying stale."""
    num_experts = 4
    hidden_dim = 128
    inter_dim = 64

    experts = nn.Module()
    experts.w2_weight = _param(
        torch.zeros(num_experts, hidden_dim, inter_dim // 2, dtype=torch.uint8)
    )
    experts.w13_weight_scale = _param(
        torch.ones(num_experts, 256, 8).to(torch.float8_e4m3fn)
    )
    experts.w2_weight_scale = _param(
        torch.ones(num_experts, 128, 16).to(torch.float8_e4m3fn)
    )
    experts.w13_input_scale = _param(torch.full((num_experts,), 0.5))
    experts.w2_input_scale = _param(torch.full((num_experts,), 0.25))
    experts.w13_weight_scale_2 = _param(1e-3 * experts.w13_input_scale.detach())
    experts.w2_weight_scale_2 = _param(1e-3 * experts.w2_input_scale.detach())
    experts.moe_config = SimpleNamespace(
        hidden_dim=hidden_dim,
        hidden_dim_unpadded=None,
        intermediate_size_per_partition=inter_dim,
    )
    experts._expert_routing_tables = lambda: None

    method = ModelOptNvFp4FusedMoE.__new__(ModelOptNvFp4FusedMoE)
    method.nvfp4_backend = backend
    method.use_a16 = False
    method.uses_input_scales = True
    method.experts_cls = object
    method.moe = SimpleNamespace()
    method.per_token_activation = False
    method.csf_scales = False
    method.moe_quant_config = method.get_fused_moe_quant_config(experts)
    experts.quant_method = method

    dummy_kernel = _DummyMoEKernel()
    monkeypatch.setattr(
        modelopt_mod, "make_nvfp4_moe_kernel", lambda **kwargs: dummy_kernel
    )

    model = nn.Module()
    model.experts = experts

    qc_before = method.moe_quant_config
    a1_ptr = qc_before.a1_gscale.data_ptr()
    a2_ptr = qc_before.a2_gscale.data_ptr()

    update = {n: p.detach().clone() for n, p in model.named_parameters()}
    for name in (
        "w13_input_scale",
        "w2_input_scale",
        "w13_weight_scale_2",
        "w2_weight_scale_2",
    ):
        update[f"experts.{name}"] *= 2

    cfg = SimpleNamespace(
        lora_config=None,
        model_config=SimpleNamespace(quantization="modelopt_fp4"),
        load_config=SimpleNamespace(device=None),
    )

    with torch.no_grad():
        reload_weights(cfg, model, update.items(), None, is_checkpoint_format=False)

    assert dummy_kernel.keep_constants_calls == 1
    assert dummy_kernel.process_calls == 1
    assert method.moe_quant_config.a1_gscale.data_ptr() == a1_ptr
    assert method.moe_quant_config.a2_gscale.data_ptr() == a2_ptr
    torch.testing.assert_close(
        method.moe_quant_config.a1_gscale, 1.0 / experts.w13_input_scale
    )
    torch.testing.assert_close(
        method.moe_quant_config.a2_gscale, 1.0 / experts.w2_input_scale
    )


def test_kernel_format_reload_clears_oneshot_guard_and_sets_preprocessed_flag() -> None:
    """Quant methods that declare `supports_pre_processed_weights` and use the
    one-shot `_already_called_process_weights_after_loading` guard still rebuild
    derived state under `is_weights_pre_processed() == True`."""
    observed_flags: list[bool] = []

    class _SupportedQuantMethod(QuantizeMethodBase):
        supports_pre_processed_weights = True
        requires_device_loading = False

        def create_weights(self, layer, *weight_args, **extra_weight_attrs):
            pass

        def apply(self, layer, *args, **kwargs):
            pass

        def process_weights_after_loading(self, layer: nn.Module) -> None:
            if getattr(layer, "_already_called_process_weights_after_loading", False):
                return
            observed_flags.append(is_weights_pre_processed())
            refill_derived(layer, "_inv_scale", 1.0 / layer.scale.detach())
            layer._already_called_process_weights_after_loading = True

    layer = nn.Module()
    layer.scale = _param(torch.tensor([0.5, 0.25]))
    layer.quant_method = _SupportedQuantMethod()
    layer.quant_method.process_weights_after_loading(layer)
    assert observed_flags == [False]
    derived_ptr = layer._inv_scale.data_ptr()

    model = nn.Module()
    model.layer = layer
    cfg = SimpleNamespace(
        lora_config=None,
        model_config=SimpleNamespace(quantization="custom"),
        load_config=SimpleNamespace(device=None),
    )

    with torch.no_grad():
        reload_weights(
            cfg,
            model,
            [("layer.scale", torch.tensor([2.0, 4.0]))],
            None,
            is_checkpoint_format=False,
        )

    assert observed_flags == [False, True]
    assert layer._inv_scale.data_ptr() == derived_ptr
    torch.testing.assert_close(layer._inv_scale, torch.tensor([0.5, 0.25]))


def test_kernel_format_reload_unsupported_quant_warns_and_runs_module_hooks(
    monkeypatch,
) -> None:
    """When any quant method does not support pre-processed weights, kernel-format
    reload warns and falls back to `finalize_model_weights` without invoking
    unsupported quant methods."""
    quant_calls = 0
    hook_calls = 0

    class _UnsupportedQuantMethod(QuantizeMethodBase):
        supports_pre_processed_weights = False

        def create_weights(self, layer, *weight_args, **extra_weight_attrs):
            pass

        def apply(self, layer, *args, **kwargs):
            pass

        def process_weights_after_loading(self, layer: nn.Module) -> None:
            nonlocal quant_calls
            quant_calls += 1

    class _HookedModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = _param(torch.ones(2))
            self.doubled: torch.Tensor | None = None

        def process_weights_after_loading(self) -> None:
            nonlocal hook_calls
            hook_calls += 1
            self.doubled = self.weight.detach() * 2

    model = nn.Module()
    quant_layer = nn.Module()
    quant_layer.weight = _param(torch.ones(2))
    quant_layer.quant_method = _UnsupportedQuantMethod()
    model.quant_layer = quant_layer
    model.hooked = _HookedModule()

    cfg = SimpleNamespace(
        lora_config=None,
        model_config=SimpleNamespace(quantization="unsupported"),
        load_config=SimpleNamespace(device=None),
    )

    warnings: list[str] = []
    from vllm.model_executor.model_loader.reload import inplace as inplace_mod

    monkeypatch.setattr(
        inplace_mod.logger,
        "warning_once",
        lambda msg, *args, **kwargs: warnings.append(msg % args if args else msg),
    )

    with torch.no_grad():
        reload_weights(
            cfg,
            model,
            [
                ("quant_layer.weight", torch.full((2,), 3.0)),
                ("hooked.weight", torch.full((2,), 5.0)),
            ],
            None,
            is_checkpoint_format=False,
        )

    assert quant_calls == 0
    assert any("module-owned state" in w for w in warnings)
    assert hook_calls == 1
    assert model.hooked.doubled is not None
    torch.testing.assert_close(model.hooked.doubled, torch.full((2,), 10.0))
