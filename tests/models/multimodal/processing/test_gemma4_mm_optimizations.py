# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for Gemma 4 multimodal performance optimizations (PR 6).

Covers:
- Gemma4VisionRMSNorm weight preservation and hidden_size resolution
- Gemma4VisionRMSNorm guard fallbacks (dtype, variance_size_override, strided weight)
- _clear_mm_prefix_for_full_attn_layers memoization and clearing logic
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn
from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm

from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.models.gemma4_mm import (
    Gemma4ForConditionalGeneration,
    _optimize_hf_multimodal_tower,
)
from vllm.model_executor.models.gemma4_vision import Gemma4VisionRMSNorm


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required for GPU kernel tests"
)
def test_gemma4_vision_rmsnorm_weight_preservation(default_vllm_config):
    """Verify that _optimize_hf_multimodal_tower preserves pre-trained non-ones
    weights and GPU placement bit-for-bit (Bug 1 & Bug 4)."""
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    hidden_size = 128

    class DummyParent(nn.Module):
        def __init__(self):
            super().__init__()
            self.head_dim = hidden_size
            self.norm = Gemma4RMSNorm(hidden_size, eps=1e-6)

    model = DummyParent().to(device=device, dtype=dtype)
    # Fill with non-trivial pretrained weights
    torch.manual_seed(42)
    custom_weight = torch.randn(hidden_size, device=device, dtype=dtype) * 0.5 + 1.2
    model.norm.weight.data.copy_(custom_weight)

    _optimize_hf_multimodal_tower(model)

    assert isinstance(model.norm, Gemma4VisionRMSNorm)
    assert model.norm.has_weight is True
    assert model.norm.weight.device == device
    assert model.norm.weight.dtype == dtype
    assert torch.equal(model.norm.weight, custom_weight)

    x = torch.randn(2, 16, hidden_size, device=device, dtype=dtype)
    out = model.norm(x)
    assert out.shape == x.shape
    assert out.device == device
    assert torch.equal(model.norm.weight, custom_weight)


def test_gemma4_vision_rmsnorm_forward_without_active_vllm_config():
    """Verify Gemma4VisionRMSNorm.forward works outside set_current_vllm_config()
    (as in GPUWorker.execute_model()), defaults to vllm_c even when
    custom_ops=['none'], and honors '-rms_norm'."""
    from vllm import envs, ir
    from vllm.config import (
        CompilationConfig,
        VllmConfig,
        get_current_vllm_config,
        set_current_vllm_config,
    )

    hidden_size = 64

    class DummyParent(nn.Module):
        def __init__(self):
            super().__init__()
            self.head_dim = hidden_size
            self.norm = Gemma4RMSNorm(hidden_size, eps=1e-6)

    none_cfg = VllmConfig(compilation_config=CompilationConfig(custom_ops=["none"]))
    assert "none" in none_cfg.compilation_config.custom_ops

    with set_current_vllm_config(none_cfg):
        cpu_model = DummyParent()
        _optimize_hf_multimodal_tower(cpu_model)
        cuda_model = None
        if torch.cuda.is_available():
            cuda_model = DummyParent().to(device="cuda:0", dtype=torch.bfloat16)
            _optimize_hf_multimodal_tower(cuda_model)

    assert isinstance(cpu_model.norm, Gemma4VisionRMSNorm)
    assert cpu_model.norm._allow_vllm_c is True

    with set_current_vllm_config(
        VllmConfig(compilation_config=CompilationConfig(custom_ops=["-rms_norm"]))
    ):
        disabled_model = DummyParent()
        _optimize_hf_multimodal_tower(disabled_model)
    assert isinstance(disabled_model.norm, Gemma4VisionRMSNorm)
    assert disabled_model.norm._allow_vllm_c is False

    with pytest.raises(AssertionError):
        get_current_vllm_config()

    cpu_x = torch.randn(2, 8, hidden_size)
    assert cpu_model.norm(cpu_x).shape == cpu_x.shape
    if cuda_model is not None:
        assert isinstance(cuda_model.norm, Gemma4VisionRMSNorm)
        assert cuda_model.norm._allow_vllm_c is True
        cuda_x = torch.randn(2, 8, hidden_size, device="cuda:0", dtype=torch.bfloat16)
        vllm_c_impl = ir.ops.rms_norm.impls.get("vllm_c")
        if (
            vllm_c_impl is not None
            and vllm_c_impl.supported
            and not envs.VLLM_BATCH_INVARIANT
        ):
            with patch.object(
                vllm_c_impl, "impl_fn", wraps=vllm_c_impl.impl_fn
            ) as spy_impl:
                cuda_out = cuda_model.norm(cuda_x)
            assert spy_impl.call_count == 1
        else:
            cuda_out = cuda_model.norm(cuda_x)
        assert cuda_out.shape == cuda_x.shape
        assert cuda_out.is_cuda


def test_optimize_tower_head_dim_resolution(default_vllm_config):
    """Verify safe hidden_size resolution when child.with_scale is False (Bug 2)."""

    class DummyAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.head_dim = 48
            # v_norm in Gemma4VisionAttention has with_scale=False
            self.v_norm = Gemma4RMSNorm(48, eps=1e-6, with_scale=False)

    class DummyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.hidden_size = 96
            self.unscaled_norm = Gemma4RMSNorm(96, eps=1e-6, with_scale=False)

    attn = DummyAttn()
    _optimize_hf_multimodal_tower(attn)
    assert isinstance(attn.v_norm, Gemma4VisionRMSNorm)
    assert attn.v_norm.has_weight is False
    assert attn.v_norm.hidden_size == 48
    assert attn.v_norm(torch.randn(2, 4, 48)).shape == (2, 4, 48)

    layer = DummyLayer()
    _optimize_hf_multimodal_tower(layer)
    assert isinstance(layer.unscaled_norm, Gemma4VisionRMSNorm)
    assert layer.unscaled_norm.has_weight is False
    assert layer.unscaled_norm.hidden_size == 96
    assert layer.unscaled_norm(torch.randn(2, 4, 96)).shape == (2, 4, 96)


def test_clear_mm_prefix_for_full_attn_layers_memoization():
    """Verify _clear_mm_prefix_for_full_attn_layers correctly filters full attention
    layers, memoizes lookup keys, and handles cache eviction."""

    class DummyModel:
        def __init__(self):
            self._full_attn_layer_idxs = frozenset([0, 2])
            self._cached_full_attn_layer_names = {}

    dummy = DummyModel()
    clear_func = (
        Gemma4ForConditionalGeneration._clear_mm_prefix_for_full_attn_layers.__get__(
            dummy
        )
    )

    class MockMetadata:
        def __init__(self, prefix):
            self.mm_prefix_range = prefix
            self.mm_prefix_range_tensor = prefix
            self.mm_prefix_query_range_tensor = prefix

    layer_metadata = {
        "model.layers.0.self_attn": MockMetadata([0, 10]),
        "model.layers.1.self_attn": MockMetadata([0, 10]),  # sliding layer
        "model.layers.2.self_attn": MockMetadata([0, 10]),
    }

    mock_fc = MagicMock()
    mock_fc.attn_metadata = layer_metadata

    with patch("vllm.forward_context.get_forward_context", return_value=mock_fc):
        clear_func()

        # Layers 0 and 2 should have prefixes cleared
        assert layer_metadata["model.layers.0.self_attn"].mm_prefix_range is None
        assert layer_metadata["model.layers.2.self_attn"].mm_prefix_range is None
        # Layer 1 (sliding window) must retain its prefix
        assert layer_metadata["model.layers.1.self_attn"].mm_prefix_range == [0, 10]

        # Verify memoization
        keys_tuple = tuple(layer_metadata.keys())
        assert keys_tuple in dummy._cached_full_attn_layer_names
        cached = dummy._cached_full_attn_layer_names[keys_tuple]
        assert "model.layers.0.self_attn" in cached
        assert "model.layers.2.self_attn" in cached
        assert "model.layers.1.self_attn" not in cached

        # Verify cache bounding: simulate 9 different key sets
        for i in range(9):
            dummy_dict = {f"model.layers.{i}.self_attn": MockMetadata([0, 5])}
            mock_fc.attn_metadata = dummy_dict
            clear_func()

        assert len(dummy._cached_full_attn_layer_names) <= 8


def test_gemma4_vision_rmsnorm_guard_fallbacks(
    default_vllm_config, monkeypatch: pytest.MonkeyPatch
):
    """Verify Gemma4VisionRMSNorm falls back to native for float64 inputs,
    variance_size_override, and non-contiguous strided weights."""
    from vllm import envs, ir

    hidden_size = 64
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda:0"))

    vllm_c_impl = ir.ops.rms_norm.impls.get("vllm_c")
    spy_impl = None
    if vllm_c_impl is not None:
        spy_impl = MagicMock(wraps=vllm_c_impl.impl_fn)
        monkeypatch.setattr(vllm_c_impl, "impl_fn", spy_impl)

    with ir.ops.rms_norm.set_priority(["native"]):
        for device in devices:
            # 1. float64 input falls back to native and matches reference RMSNorm
            if spy_impl is not None:
                spy_impl.reset_mock()
            torch.manual_seed(0)
            norm_f64 = Gemma4VisionRMSNorm(
                hidden_size, eps=1e-6, dtype=torch.float64
            ).to(device=device)
            norm_f64.weight.data.copy_(
                torch.randn(hidden_size, device=device, dtype=torch.float64)
            )
            x_f64 = torch.randn(2, 8, hidden_size, device=device, dtype=torch.float64)
            out_f64 = norm_f64(x_f64)
            ref_f64 = RMSNorm.forward_native(norm_f64, x_f64)
            assert isinstance(ref_f64, torch.Tensor)
            assert out_f64.dtype == torch.float64
            assert torch.allclose(out_f64, ref_f64)
            if spy_impl is not None:
                assert spy_impl.call_count == 0

            # 2. var_hidden_size != hidden_size falls back to native and differs
            #    from full-width RMSNorm
            if not envs.VLLM_BATCH_INVARIANT:
                if spy_impl is not None:
                    spy_impl.reset_mock()
                var_hidden = hidden_size // 2
                norm_var = Gemma4VisionRMSNorm(
                    hidden_size,
                    eps=1e-6,
                    var_hidden_size=var_hidden,
                    dtype=torch.float32,
                ).to(device=device)
                norm_var.weight.data.copy_(
                    torch.randn(hidden_size, device=device, dtype=torch.float32)
                )
                x_var = torch.randn(
                    2, 8, hidden_size, device=device, dtype=torch.float32
                )
                x_var[..., :var_hidden] *= 0.1
                x_var[..., var_hidden:] *= 10.0

                out_var = norm_var(x_var)
                ref_var = RMSNorm.forward_native(norm_var, x_var)
                assert isinstance(ref_var, torch.Tensor)
                assert torch.allclose(out_var, ref_var)

                full_norm = RMSNorm(hidden_size, eps=1e-6, dtype=torch.float32).to(
                    device=device
                )
                full_norm.weight.data.copy_(norm_var.weight.data)
                full_out = full_norm.forward_native(x_var)
                assert isinstance(full_out, torch.Tensor)
                assert not torch.allclose(out_var, full_out, atol=1e-2, rtol=1e-2)
                if spy_impl is not None:
                    assert spy_impl.call_count == 0

            # 3. Non-contiguous strided weight falls back to native and matches
            #    reference RMSNorm
            if spy_impl is not None:
                spy_impl.reset_mock()
            norm_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
            norm_strided = Gemma4VisionRMSNorm(
                hidden_size, eps=1e-6, dtype=norm_dtype
            ).to(device=device)
            strided_weight = torch.randn(
                hidden_size * 2, device=device, dtype=norm_dtype
            )[::2]
            assert not strided_weight.is_contiguous()
            norm_strided.weight = nn.Parameter(strided_weight)
            assert not norm_strided.weight.is_contiguous()

            x_strided = torch.randn(2, 8, hidden_size, device=device, dtype=norm_dtype)
            out_strided = norm_strided(x_strided)
            ref_strided = RMSNorm.forward_native(norm_strided, x_strided)
            assert isinstance(ref_strided, torch.Tensor)
            assert torch.allclose(out_strided, ref_strided)
            if spy_impl is not None:
                assert spy_impl.call_count == 0
