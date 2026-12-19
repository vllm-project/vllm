#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for W4A16 kernel selection logic (ROCm, XPU).

Run `pytest tests/kernels/quantization/test_w4a16_kernel_selection.py`.
"""

import pytest
import torch
from compressed_tensors.quantization import QuantizationArgs

from vllm.model_executor.kernels.linear import (
    MPLinearLayerConfig,
    choose_mp_linear_kernel,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsWNA4Int,
    CompressedTensorsWNA8Int,
)
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types

if current_platform.is_rocm():
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.platforms.rocm import on_gfx1x, on_gfx1100

    def _aiter_w4a16_enabled() -> bool:
        return bool(rocm_aiter_ops.is_linear_w4a16_enabled())
else:
    on_gfx1100 = on_gfx1x = _aiter_w4a16_enabled = lambda: False  # noqa: E731

# Group sizes the HIP skinny path of RDNAHybridW4A16LinearKernel instantiates.
_HYBRID_GROUP_SIZES = (32, 64, 128)


def _expected_rocm_kernel(weight_type, group_size: int) -> str:
    """Mirror the ROCm priority order in `_POSSIBLE_KERNELS[ROCM]`:
    HIPB (gfx115x with AITER) -> RDNA3 (gfx1100, symmetric uint4b8) ->
    Hybrid (gfx11/gfx12) -> AITER (gfx942) -> Triton.
    These tests leave HIPB off.
    """
    if on_gfx1100() and weight_type == scalar_types.uint4b8:
        return "RDNA3W4A16LinearKernel"
    if on_gfx1x() and group_size in _HYBRID_GROUP_SIZES:
        return "RDNAHybridW4A16LinearKernel"
    if _aiter_w4a16_enabled():
        return "AiterW4A16LinearKernel"
    return "TritonW4A16LinearKernel"


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm only")
def test_choose_mp_linear_kernel_uint4b8():
    # int4 weights, 16-bit activations (CT W4A16 typical config).
    K, N = 1024, 256
    config = MPLinearLayerConfig(
        full_weight_shape=(K, N),
        partition_weight_shape=(K, N),
        weight_type=scalar_types.uint4b8,  # symmetric int4 (bias=8)
        act_type=torch.float16,
        group_size=128,
        zero_points=False,
    )

    kernel_type = choose_mp_linear_kernel(config)
    assert kernel_type.__name__ == _expected_rocm_kernel(scalar_types.uint4b8, 128)


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm only")
def test_choose_mp_linear_kernel_uint4_asymmetric():
    # Asymmetric int4 weights (explicit zero points).
    K, N = 512, 512
    config = MPLinearLayerConfig(
        full_weight_shape=(K, N),
        partition_weight_shape=(K, N),
        weight_type=scalar_types.uint4,  # asymmetric int4 (explicit zeros)
        act_type=torch.bfloat16,
        group_size=64,
        zero_points=True,
    )

    kernel_type = choose_mp_linear_kernel(config)
    assert kernel_type.__name__ == _expected_rocm_kernel(scalar_types.uint4, 64)


@pytest.mark.skipif(not current_platform.is_xpu(), reason="XPU only")
@pytest.mark.parametrize(
    "weight_type,K,group_size,expected",
    [
        # XPUwNa16 keeps priority for the int4 layers it implements.
        (scalar_types.uint4b8, 2048, 32, "XPUwNa16LinearKernel"),
        # e.g. an 8-bit lm_head in an otherwise W4A16 checkpoint.
        (scalar_types.uint8b128, 2048, 32, "TritonW4A16LinearKernel"),
        # int4 layers XPUwNa16 rejects: group size 16, K not a multiple of 32.
        (scalar_types.uint4b8, 2048, 16, "TritonW4A16LinearKernel"),
        (scalar_types.uint4b8, 272, -1, "TritonW4A16LinearKernel"),
    ],
)
def test_choose_mp_linear_kernel_xpu(weight_type, K, group_size, expected):
    N = 4096
    config = MPLinearLayerConfig(
        full_weight_shape=(K, N),
        partition_weight_shape=(K, N),
        weight_type=weight_type,
        act_type=torch.bfloat16,
        group_size=group_size,
        zero_points=False,
    )

    assert choose_mp_linear_kernel(config).__name__ == expected


@pytest.mark.skipif(not current_platform.is_xpu(), reason="XPU only")
@pytest.mark.parametrize(
    "weight_type,K", [(scalar_types.uint8b128, 258), (scalar_types.uint4b8, 260)]
)
def test_choose_mp_linear_kernel_xpu_rejects_padded_k(weight_type, K):
    """Per-channel K that is not a multiple of the packing factor is padded in
    the checkpoint, which the Triton repack cannot undo: reject it at load."""
    N = 256
    config = MPLinearLayerConfig(
        full_weight_shape=(K, N),
        partition_weight_shape=(K, N),
        weight_type=weight_type,
        act_type=torch.bfloat16,
        group_size=-1,
        zero_points=False,
    )

    with pytest.raises(ValueError, match=rf"Input features \({K}\) must be"):
        choose_mp_linear_kernel(config)


@pytest.mark.skipif(not current_platform.is_xpu(), reason="XPU only")
@pytest.mark.parametrize(
    "scheme_cls,act_bits",
    [(CompressedTensorsWNA8Int, 8), (CompressedTensorsWNA4Int, 4)],
)
def test_xpu_rejects_8bit_weights_with_activation_quant(
    dist_init, scheme_cls, act_bits
):
    """TritonW4A16LinearKernel does not quantize activations, so 8-bit weight
    layers that request dynamic activation quantization must not load."""
    input_quant = QuantizationArgs(
        num_bits=act_bits, type="int", strategy="token", symmetric=True, dynamic=True
    )
    scheme = scheme_cls(
        num_bits=8, strategy="group", group_size=128, input_quant=input_quant
    )

    with pytest.raises(ValueError, match="does not quantize activations"):
        scheme.create_weights(
            torch.nn.Module(),
            output_size=256,
            input_size=256,
            output_partition_sizes=[256],
            input_size_per_partition=256,
            params_dtype=torch.bfloat16,
            weight_loader=lambda *args, **kwargs: None,
        )


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm only")
def test_aiter_w4a16_compile_factor_matches_selection():
    # The HIP-free probe used in the compile cache key agrees with the gate
    # that selects AiterW4A16LinearKernel.
    assert rocm_aiter_ops.linear_w4a16_compile_factor() == _aiter_w4a16_enabled()


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm only")
def test_kernel_config_hash_tracks_aiter_w4a16(monkeypatch):
    # AiterW4A16LinearKernel changes the weight layout the compiled graph sees,
    # so the compile cache factors must change with it.
    from vllm.config import KernelConfig

    hashes = {}
    for enabled in (True, False):
        monkeypatch.setattr(
            rocm_aiter_ops,
            "linear_w4a16_compile_factor",
            classmethod(lambda cls, enabled=enabled: enabled),
        )
        hashes[enabled] = KernelConfig().compile_factors()
    assert hashes[True] != hashes[False]


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm only")
@pytest.mark.parametrize("aiter_w4a16_enabled", [True, False])
@pytest.mark.parametrize("batch_invariant", [False, True])
def test_auto_awq_rocm_selects_aiter_w4a16(
    monkeypatch, aiter_w4a16_enabled, batch_invariant
):
    """On ROCm, asymmetric AWQ routes through AutoAWQMarlinLinearMethod
    (unless VLLM_BATCH_INVARIANT is set), which selects AiterW4A16LinearKernel
    on non-RDNA GPUs when AITER W4A16 is enabled."""
    from vllm.model_executor.layers.linear import ReplicatedLinear
    from vllm.model_executor.layers.quantization import auto_awq

    monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1" if batch_invariant else "0")
    monkeypatch.setattr(
        rocm_aiter_ops,
        "is_linear_w4a16_enabled",
        classmethod(lambda cls: aiter_w4a16_enabled),
    )
    config = auto_awq.AutoAWQConfig(
        weight_bits=4, group_size=128, zero_point=True, lm_head_quantized=False
    )
    layer = object.__new__(ReplicatedLinear)
    layer.input_size = layer.input_size_per_partition = 1024
    layer.output_size = layer.output_size_per_partition = 2048
    method = config.get_quant_method(layer, "model.layers.0.mlp.down_proj")
    expected_method = (
        auto_awq.AutoAWQLinearMethod
        if batch_invariant
        else auto_awq.AutoAWQMarlinLinearMethod
    )
    assert type(method) is expected_method

    if not batch_invariant:
        mp_cfg = MPLinearLayerConfig(
            full_weight_shape=(1024, 2048),
            partition_weight_shape=(1024, 2048),
            weight_type=config.quant_type,
            act_type=torch.float16,
            group_size=config.group_size,
            zero_points=config.zero_point,
        )
        kernel_type = choose_mp_linear_kernel(mp_cfg)
        assert kernel_type.__name__ == _expected_rocm_kernel(
            config.quant_type, config.group_size
        )
