#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for W4A16 kernel selection logic (ROCm, XPU).

Run `pytest tests/kernels/quantization/test_w4a16_kernel_selection.py`.
"""

import types

import pytest
import torch
from compressed_tensors.quantization import QuantizationArgs

from vllm.config import KernelConfig, VllmConfig, set_current_vllm_config
from vllm.model_executor.kernels.linear import (
    MPLinearLayerConfig,
    TorchInt4W4A16LinearKernel,
    XPUW4A8IntLinearKernel,
    XPUwNa16LinearKernel,
    choose_mp_linear_kernel,
)
from vllm.model_executor.kernels.linear.mixed_precision import (
    pytorch as pytorch_linear_module,
)
from vllm.model_executor.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsWNA4Int,
    CompressedTensorsWNA8Int,
)
from vllm.model_executor.parameter import PackedvLLMParameter
from vllm.platforms import current_platform
from vllm.scalar_type import scalar_types

if current_platform.is_rocm():
    from vllm.platforms.rocm import on_gfx1x, on_gfx1100
else:
    on_gfx1100 = on_gfx1x = lambda: False  # noqa: E731

# Group sizes the HIP skinny path of RDNAHybridW4A16LinearKernel instantiates.
_HYBRID_GROUP_SIZES = (32, 64, 128)


def _expected_rocm_kernel(weight_type, group_size: int) -> str:
    """Mirror the ROCm priority order in `_POSSIBLE_KERNELS[ROCM]`:
    RDNA3 (gfx1100, symmetric uint4b8) -> Hybrid (gfx11/gfx12) -> Triton.
    AiterHipbW4A16LinearKernel comes first only with VLLM_ROCM_USE_AITER=1,
    which these tests leave off.
    """
    if on_gfx1100() and weight_type == scalar_types.uint4b8:
        return "RDNA3W4A16LinearKernel"
    if on_gfx1x() and group_size in _HYBRID_GROUP_SIZES:
        return "RDNAHybridW4A16LinearKernel"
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


@pytest.mark.skipif(not current_platform.is_xpu(), reason="XPU only")
@pytest.mark.parametrize("act_type", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    ("weight_type", "zero_points"),
    [(scalar_types.uint4b8, False), (scalar_types.uint4, True)],
)
@pytest.mark.parametrize("group_size", [128, -1])
def test_xpu_int4_w4a16_torch_backend_selection(
    act_type,
    weight_type,
    zero_points,
    group_size,
):
    """XPU selects TorchInt4W4A16LinearKernel with --linear-backend=torch and
    keeps XPUwNa16LinearKernel as the default under --linear-backend=auto."""
    K, N = 512, 512
    mp_config = MPLinearLayerConfig(
        full_weight_shape=(K, N),
        partition_weight_shape=(K, N),
        weight_type=weight_type,
        act_type=act_type,
        group_size=group_size,
        zero_points=zero_points,
    )

    auto_cfg = VllmConfig(kernel_config=KernelConfig(linear_backend="auto"))
    with set_current_vllm_config(auto_cfg):
        assert choose_mp_linear_kernel(mp_config) is XPUwNa16LinearKernel

    torch_cfg = VllmConfig(kernel_config=KernelConfig(linear_backend="torch"))
    with set_current_vllm_config(torch_cfg):
        assert choose_mp_linear_kernel(mp_config) is TorchInt4W4A16LinearKernel


def _pack_u4_to_int32(t_u4: torch.Tensor) -> torch.Tensor:
    shape = list(t_u4.shape[:-1]) + [t_u4.shape[-1] // 8, 8]
    v = t_u4.to(torch.int32).view(*shape)
    out = torch.zeros(shape[:-1], dtype=torch.int32, device=t_u4.device)
    for i in range(8):
        out |= v[..., i] << (4 * i)
    return out


@pytest.mark.skipif(not current_platform.is_xpu(), reason="XPU only")
@pytest.mark.parametrize("act_type", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    ("weight_type", "zero_points"),
    [(scalar_types.uint4b8, False), (scalar_types.uint4, True)],
)
@pytest.mark.parametrize("group_size", [128, -1])
@pytest.mark.parametrize("use_bias", [False, True])
@pytest.mark.parametrize("layout", ["compressed_tensors", "gptq"])
def test_xpu_torch_int4_w4a16_numerics(
    act_type, weight_type, zero_points, group_size, use_bias, layout
):
    """Verify TorchInt4W4A16LinearKernel against dequantized FP32 reference."""
    torch.manual_seed(0)
    device = torch.device("xpu")
    M, K, N = 16, 512, 256
    eff_gs = K if group_size == -1 else group_size
    num_groups = K // eff_gs

    w_u4 = torch.randint(0, 16, (N, K), dtype=torch.int32, device=device)
    scales_gn = (
        torch.rand(num_groups, N, dtype=act_type, device=device) * 0.04 + 0.01
    ).contiguous()
    if zero_points:
        zp_gn = torch.randint(0, 16, (num_groups, N), dtype=torch.int32, device=device)
    else:
        zp_gn = torch.full(
            (num_groups, N), weight_type.bias, dtype=torch.int32, device=device
        )

    bias = torch.randn(N, dtype=act_type, device=device) * 0.1 if use_bias else None
    x = torch.randn(2, M // 2, K, dtype=act_type, device=device) * 0.5

    # Reference dequantized matmul
    sc_nk = scales_gn.t().repeat_interleave(eff_gs, dim=1).float()
    zp_nk = zp_gn.t().repeat_interleave(eff_gs, dim=1).float()
    w_ref = (w_u4.float() - zp_nk) * sc_nk
    ref = x.reshape(-1, K).float() @ w_ref.t()
    if bias is not None:
        ref = ref + bias.float()
    ref = ref.to(act_type).reshape(x.shape[:-1] + (N,))

    # Build layer matching checkpoint layout
    w_q_nk8 = _pack_u4_to_int32(w_u4)  # [N, K//8]
    layer = torch.nn.Module()
    if layout == "compressed_tensors":
        layer.register_parameter(
            "w_q", torch.nn.Parameter(w_q_nk8, requires_grad=False)
        )
        layer.register_parameter(
            "w_s", torch.nn.Parameter(scales_gn.t().contiguous(), requires_grad=False)
        )
        if zero_points:
            zp_gn8 = _pack_u4_to_int32(zp_gn)  # [G, N//8]
            layer.register_parameter(
                "w_zp",
                torch.nn.Parameter(zp_gn8.t().contiguous(), requires_grad=False),
            )
    else:
        layer.register_parameter(
            "w_q", torch.nn.Parameter(w_q_nk8.t().contiguous(), requires_grad=False)
        )
        layer.register_parameter(
            "w_s", torch.nn.Parameter(scales_gn, requires_grad=False)
        )
        if zero_points:
            zp_gn8 = _pack_u4_to_int32(zp_gn)  # [G, N//8]
            layer.register_parameter(
                "w_zp", torch.nn.Parameter(zp_gn8, requires_grad=False)
            )

    cfg = MPLinearLayerConfig(
        full_weight_shape=(K, N),
        partition_weight_shape=(K, N),
        weight_type=weight_type,
        act_type=act_type,
        group_size=group_size,
        zero_points=zero_points,
    )
    kernel = TorchInt4W4A16LinearKernel(
        cfg,
        w_q_param_name="w_q",
        w_s_param_name="w_s",
        w_zp_param_name="w_zp" if zero_points else None,
    )
    kernel.process_weights_after_loading(layer)
    out = kernel.apply_weights(layer, x, bias)

    assert out.shape == ref.shape
    assert out.dtype == act_type
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.float().flatten(), dim=0
    ).item()
    assert cos > 0.9999
    torch.testing.assert_close(out, ref, rtol=1e-2, atol=0.15)


def _run_torch_int4_process_weights(
    monkeypatch,
    *,
    K: int,
    N: int,
    group_size: int,
    layout: str,
    w_zp_param: torch.nn.Parameter,
) -> torch.nn.Module:
    monkeypatch.setattr(
        pytorch_linear_module,
        "current_platform",
        types.SimpleNamespace(is_xpu=lambda: True),
    )
    num_groups = K // group_size
    w_q_nk8 = torch.zeros((N, K // 8), dtype=torch.int32)
    scales_gn = torch.ones((num_groups, N), dtype=torch.bfloat16)

    layer = torch.nn.Module()
    if layout == "compressed_tensors":
        layer.register_parameter(
            "w_q", torch.nn.Parameter(w_q_nk8, requires_grad=False)
        )
        layer.register_parameter(
            "w_s", torch.nn.Parameter(scales_gn.t().contiguous(), requires_grad=False)
        )
    else:
        layer.register_parameter(
            "w_q", torch.nn.Parameter(w_q_nk8.t().contiguous(), requires_grad=False)
        )
        layer.register_parameter(
            "w_s", torch.nn.Parameter(scales_gn, requires_grad=False)
        )
    layer.register_parameter("w_zp", w_zp_param)

    cfg = MPLinearLayerConfig(
        full_weight_shape=(K, N),
        partition_weight_shape=(K, N),
        weight_type=scalar_types.uint4,
        act_type=torch.bfloat16,
        group_size=group_size,
        zero_points=True,
    )
    kernel = TorchInt4W4A16LinearKernel(
        cfg,
        w_q_param_name="w_q",
        w_s_param_name="w_s",
        w_zp_param_name="w_zp",
    )
    kernel.process_weights_after_loading(layer)
    return layer


def _make_asymmetric_zp(K: int, N: int, group_size: int) -> torch.Tensor:
    num_groups = K // group_size
    g_idx = torch.arange(num_groups, dtype=torch.int32).unsqueeze(1)
    n_idx = torch.arange(N, dtype=torch.int32).unsqueeze(0)
    return (g_idx + 3 * n_idx) % 16


@pytest.mark.parametrize("layout", ["compressed_tensors", "auto_awq", "gptq"])
@pytest.mark.parametrize(
    ("K", "N", "group_size"),
    [
        # Square packed w_zp: G == N // 8 (8 == 8).
        (256, 64, 32),
        # Non-square control: G != N // 8 (4 != 32).
        (512, 256, 128),
    ],
)
def test_torch_int4_w4a16_process_weights_zp_orientation(
    dist_init, monkeypatch, layout, K, N, group_size
):
    """Verify TorchInt4W4A16LinearKernel unpacks w_zp in [K//gs, N] order,
    including when packed w_zp is square (K // gs == N // 8)."""
    zp_gn = _make_asymmetric_zp(K, N, group_size)
    zp_gn8 = _pack_u4_to_int32(zp_gn)  # [G, N // 8]

    def _noop_loader(*args, **kwargs):
        pass

    if layout in ("compressed_tensors", "auto_awq"):
        # CompressedTensors and AutoAWQ (after _convert_awq_to_standard_format)
        # store packed w_zp as [N//8, G] with output_dim=0.
        w_zp_param = PackedvLLMParameter(
            data=zp_gn8.t().contiguous(),
            input_dim=1,
            output_dim=0,
            packed_dim=0,
            packed_factor=8,
            weight_loader=_noop_loader,
        )
    else:
        w_zp_param = PackedvLLMParameter(
            data=zp_gn8.contiguous(),
            input_dim=0,
            output_dim=1,
            packed_dim=1,
            packed_factor=8,
            weight_loader=_noop_loader,
        )

    layer = _run_torch_int4_process_weights(
        monkeypatch,
        K=K,
        N=N,
        group_size=group_size,
        layout=layout,
        w_zp_param=w_zp_param,
    )

    assert layer.w_zp.shape == (K // group_size, N)
    assert layer.w_zp.dtype == torch.int8
    assert torch.equal(layer.w_zp, zp_gn.to(torch.int8))


@pytest.mark.parametrize(
    ("layout", "K", "N", "group_size"),
    [
        ("compressed_tensors", 512, 256, 128),
        ("gptq", 512, 256, 128),
        ("gptq", 256, 64, 32),
    ],
)
def test_torch_int4_w4a16_process_weights_zp_shape_fallback(
    monkeypatch, layout, K, N, group_size
):
    """Plain torch.nn.Parameter w_zp without output_dim falls back to shape check."""
    zp_gn = _make_asymmetric_zp(K, N, group_size)
    zp_gn8 = _pack_u4_to_int32(zp_gn)
    zp_data = zp_gn8.t().contiguous() if layout == "compressed_tensors" else zp_gn8
    layer = _run_torch_int4_process_weights(
        monkeypatch,
        K=K,
        N=N,
        group_size=group_size,
        layout=layout,
        w_zp_param=torch.nn.Parameter(zp_data, requires_grad=False),
    )
    assert torch.equal(layer.w_zp, zp_gn.to(torch.int8))


def test_torch_int4_w4a16_process_weights_unpacked_int8_zp_ignores_packed_metadata(
    monkeypatch,
):
    """Unpacked int8 w_zp already in [G, N] layout must not use packed output_dim."""
    K, N, group_size = 256, 64, 32
    zp_gn = _make_asymmetric_zp(K, N, group_size).to(torch.int8)
    w_zp_param = torch.nn.Parameter(zp_gn.clone(), requires_grad=False)
    w_zp_param.output_dim = 0
    layer = _run_torch_int4_process_weights(
        monkeypatch,
        K=K,
        N=N,
        group_size=group_size,
        layout="gptq",
        w_zp_param=w_zp_param,
    )
    assert layer.w_zp.shape == (K // group_size, N)
    assert torch.equal(layer.w_zp, zp_gn)


@pytest.mark.skipif(not current_platform.is_xpu(), reason="XPU only")
@pytest.mark.parametrize("act_type", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    ("weight_type", "zero_points"),
    [(scalar_types.uint4b8, False), (scalar_types.uint4, True)],
)
def test_xpu_wna16_per_channel_numerics(act_type, weight_type, zero_points):
    """Verify XPUwNa16LinearKernel handles per-channel (group_size=-1)."""
    torch.manual_seed(0)
    device = torch.device("xpu")
    M, K, N = 8, 512, 256

    w_u4 = torch.randint(0, 16, (N, K), dtype=torch.int32, device=device)
    scales_n1 = torch.rand(N, 1, dtype=act_type, device=device) * 0.04 + 0.01
    if zero_points:
        zp_n1 = torch.randint(0, 16, (N, 1), dtype=torch.int32, device=device)
    else:
        zp_n1 = torch.full((N, 1), weight_type.bias, dtype=torch.int32, device=device)

    x = torch.randn(M, K, dtype=act_type, device=device) * 0.5
    ref = x.float() @ ((w_u4.float() - zp_n1.float()) * scales_n1.float()).t()

    layer = torch.nn.Module()
    layer.register_parameter(
        "w_q", torch.nn.Parameter(_pack_u4_to_int32(w_u4), requires_grad=False)
    )
    layer.register_parameter(
        "w_s", torch.nn.Parameter(scales_n1.contiguous(), requires_grad=False)
    )
    if zero_points:
        zp_packed = _pack_u4_to_int32(zp_n1.t()).t().contiguous()
        layer.register_parameter(
            "w_zp", torch.nn.Parameter(zp_packed, requires_grad=False)
        )

    cfg = MPLinearLayerConfig(
        full_weight_shape=(K, N),
        partition_weight_shape=(K, N),
        weight_type=weight_type,
        act_type=act_type,
        group_size=-1,
        zero_points=zero_points,
    )
    kernel = XPUwNa16LinearKernel(
        cfg,
        w_q_param_name="w_q",
        w_s_param_name="w_s",
        w_zp_param_name="w_zp" if zero_points else None,
    )
    kernel.process_weights_after_loading(layer)
    out = kernel.apply_weights(layer, x)

    assert out.shape == (M, N)
    assert out.dtype == act_type
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.flatten(), dim=0
    ).item()
    assert cos > 0.9999


@pytest.mark.skipif(not current_platform.is_xpu(), reason="XPU only")
def test_xpu_w4a8_per_channel_numerics():
    """Verify XPUW4A8IntLinearKernel handles per-channel (group_size=-1)."""
    torch.manual_seed(0)
    device = torch.device("xpu")
    M, K, N = 8, 512, 256
    act_type = torch.float16

    w_s4 = torch.randint(-8, 8, (N, K), dtype=torch.int8, device=device)
    scales_n1 = torch.rand(N, 1, dtype=act_type, device=device) * 0.04 + 0.01
    x = torch.randn(M, K, dtype=act_type, device=device) * 0.5
    ref = x.float() @ (w_s4.float() * scales_n1.float()).t()

    layer = torch.nn.Module()
    layer.register_parameter(
        "weight_packed", torch.nn.Parameter(w_s4, requires_grad=False)
    )
    layer.register_parameter(
        "weight_scale",
        torch.nn.Parameter(scales_n1.contiguous(), requires_grad=False),
    )

    cfg = MPLinearLayerConfig(
        full_weight_shape=(K, N),
        partition_weight_shape=(K, N),
        weight_type=scalar_types.int4,
        act_type=act_type,
        group_size=-1,
        zero_points=False,
    )
    kernel = XPUW4A8IntLinearKernel(
        cfg,
        w_q_param_name="weight_packed",
        w_s_param_name="weight_scale",
        w_zp_param_name=None,
    )
    kernel.process_weights_after_loading(layer)
    out = kernel.apply_weights(layer, x)

    assert out.shape == (M, N)
    assert out.dtype == act_type
    cos = torch.nn.functional.cosine_similarity(
        out.float().flatten(), ref.flatten(), dim=0
    ).item()
    assert cos > 0.999
