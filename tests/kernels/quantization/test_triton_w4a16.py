#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the ROCm Triton W4A16 GEMM kernel.

Run `pytest tests/kernels/quantization/test_triton_w4a16.py`.
"""

import importlib

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.proxy_tensor import make_fx

from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

# This test module is ROCm/Triton specific. Avoid import-time failures on
# non-ROCm or environments without Triton by skipping early.
if not current_platform.is_rocm():
    pytest.skip("ROCm only", allow_module_level=True)

pytest.importorskip("triton")

from vllm.platforms.rocm import on_gfx950  # noqa: E402

device = "cuda"

triton_w4a16_module = importlib.import_module(
    "vllm.model_executor.kernels.linear.mixed_precision.triton_w4a16"
)
triton_w4a16_gemm = triton_w4a16_module.triton_w4a16_gemm
TritonW4A16LinearKernel = triton_w4a16_module.TritonW4A16LinearKernel


def _pack_int4_along_n(w_int4_kn: torch.Tensor, bits: int = 4) -> torch.Tensor:
    """Pack int4 (or int8) values along N: [K, N] -> [K, N//pack] int32."""
    assert w_int4_kn.dtype == torch.int32
    pack, mask = 32 // bits, (1 << bits) - 1
    K, N = w_int4_kn.shape
    assert N % pack == 0
    shifts = torch.arange(pack, device=w_int4_kn.device, dtype=torch.int32) * bits
    return torch.sum(
        (w_int4_kn.view(K, N // pack, pack) & mask) << shifts,
        dim=2,
        dtype=torch.int32,
    ).contiguous()


def _unpack_int4_along_n(w_packed_kn8: torch.Tensor, bits: int = 4) -> torch.Tensor:
    """Unpack int4 (or int8) values along N: [K, N//pack] -> [K, N] int32."""
    assert w_packed_kn8.dtype == torch.int32
    pack, mask = 32 // bits, (1 << bits) - 1
    K, N_packed = w_packed_kn8.shape
    shifts = torch.arange(pack, device=w_packed_kn8.device, dtype=torch.int32) * bits
    values = (w_packed_kn8.unsqueeze(-1) >> shifts) & mask
    return values.reshape(K, N_packed * pack)


def _pack_int4_along_k_to_ckpt(w_int4_kn: torch.Tensor) -> torch.Tensor:
    """Pack int4 values along K into CT checkpoint layout: [K,N] -> [N, K//8]."""
    assert w_int4_kn.dtype == torch.int32
    K, N = w_int4_kn.shape
    assert K % 8 == 0
    out = torch.zeros((N, K // 8), dtype=torch.int32, device=w_int4_kn.device)
    for i in range(8):
        out |= (w_int4_kn[i::8, :].t() & 0xF) << (i * 4)
    return out.contiguous()


def _w4a16_reference(
    a_mk: torch.Tensor,
    b_packed_kn8: torch.Tensor,
    scales_gn: torch.Tensor,
    *,
    group_size: int,
    qzeros_gn8: torch.Tensor | None,
    zp_bias: int,
    bits: int = 4,
    dequant_in_input_dtype: bool = False,
) -> torch.Tensor:
    """Reference implementation for W4A16.

    a_mk: [M,K] fp16/bf16
    b_packed_kn8: [K, N//8] int32, N-packed int4 weights
    scales_gn: [K//G, N] fp16/bf16
    qzeros_gn8: [K//G, N//8] int32, N-packed int4 zeros, or None
    dequant_in_input_dtype: round dequantized weights to a_mk.dtype like the
        kernel does, leaving only fp32 summation order as a source of error.
    """
    assert a_mk.dtype in (torch.float16, torch.bfloat16)
    assert b_packed_kn8.dtype == torch.int32
    assert scales_gn.dtype == a_mk.dtype

    M, K = a_mk.shape
    N = b_packed_kn8.shape[1] * (32 // bits)
    assert b_packed_kn8.shape[0] == K

    assert group_size > 0 and K % group_size == 0
    G = group_size
    num_groups = K // G
    assert scales_gn.shape == (num_groups, N)

    w_int4 = _unpack_int4_along_n(b_packed_kn8, bits)  # [K,N]
    if qzeros_gn8 is None:
        z_full = torch.full((K, N), zp_bias, dtype=torch.int32, device=a_mk.device)
    else:
        assert qzeros_gn8.shape == (num_groups, N // (32 // bits))
        z_gn = _unpack_int4_along_n(qzeros_gn8, bits)  # [G,N] in groups
        z_full = z_gn.repeat_interleave(G, dim=0)  # [K,N]

    s_full = scales_gn.repeat_interleave(G, dim=0)  # [K,N]
    if dequant_in_input_dtype:
        w_fp = ((w_int4 - z_full).to(a_mk.dtype) * s_full).to(torch.float32)
    else:
        w_fp = (w_int4 - z_full).to(torch.float32) * s_full.to(torch.float32)

    out = a_mk.to(torch.float32) @ w_fp  # [M,N]
    return out.to(a_mk.dtype)


def test_triton_w4a16_gemm_fake_impl():
    with FakeTensorMode():
        a = torch.empty((4, 256), device=device, dtype=torch.float16)
        b_q = torch.empty((256, 64), device=device, dtype=torch.int32)
        scales = torch.empty((2, 512), device=device, dtype=torch.float16)

        out = triton_w4a16_gemm(
            a=a,
            b_q=b_q,
            scales=scales,
            qzeros=None,
            group_size=128,
        )

        assert out.shape == (4, 512)
        assert out.dtype == a.dtype
        assert out.device == a.device

        graph = make_fx(
            lambda a, b_q, scales: triton_w4a16_gemm(
                a, b_q, scales, qzeros=None, group_size=128
            )
        )(a, b_q, scales)

        assert any(
            node.op == "call_function"
            and node.target == torch.ops.vllm.triton_w4a16_gemm.default
            for node in graph.graph.nodes
        )


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm only")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "M,K,N,G,has_zp,bits",
    [
        (1, 256, 256, 32, False, 4),
        (17, 256, 512, 32, False, 4),
        (32, 512, 256, 64, False, 4),
        (33, 512, 512, 128, False, 4),
        (64, 1024, 256, 256, False, 4),
        (128, 256, 1024, 32, True, 4),
        (64, 512, 512, 64, True, 4),
        (1, 256, 256, 16, False, 4),
        (1, 256, 256, 16, False, 8),
        (33, 512, 512, 32, False, 8),
        (256, 1024, 512, 128, False, 8),
        # Channelwise (group_size == K) with K not a power of two.
        (1, 96, 256, 96, False, 4),
        # gfx950: decode split-K, prefill 256x128 tiles with a 2-way split, and
        # prefill 128x128 tiles.
        (16, 4096, 1024, 128, False, 4),
        (512, 1024, 4096, 128, True, 4),
        (512, 1024, 4096, 128, False, 8),
        (128, 1024, 8192, 128, False, 4),
    ],
)
def test_triton_w4a16_gemm_matches_reference(dtype, M, K, N, G, has_zp, bits):
    if not torch.cuda.is_available():
        pytest.skip("CUDA/HIP device not available")
    if N % 8 != 0 or K % G != 0:
        pytest.skip("Invalid test shape")

    set_random_seed(0)
    zp_bias = 1 << (bits - 1)

    a = (0.25 * torch.randn((M, K), device=device, dtype=torch.float32)).to(dtype)
    w_int4 = torch.randint(0, 1 << bits, (K, N), device=device, dtype=torch.int32)
    b_packed = _pack_int4_along_n(w_int4, bits)

    # Keep outputs at the int4 magnitude so one tolerance fits both widths.
    scale_max = 0.05 / (1 << (bits - 4))
    scales = (scale_max * torch.rand((K // G, N), device=device)).to(dtype)

    qzeros = None
    if has_zp:
        zeros_int4 = torch.randint(0, 16, (K // G, N), device=device, dtype=torch.int32)
        qzeros = _pack_int4_along_n(zeros_int4)

    out = triton_w4a16_gemm(
        a=a,
        b_q=b_packed,
        scales=scales,
        qzeros=qzeros,
        group_size=G,
        zp_bias=zp_bias,
        bits=bits,
    )
    ref = _w4a16_reference(
        a,
        b_packed,
        scales,
        group_size=G,
        qzeros_gn8=qzeros,
        zp_bias=zp_bias,
        bits=bits,
    )

    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.skipif(not on_gfx950(), reason="gfx950 split-K dispatch only")
@pytest.mark.parametrize(
    "M,K,N,G,has_zp,bits",
    [
        (1, 4096, 256, 128, False, 4),
        (32, 2048, 512, 32, True, 4),
        (128, 2048, 256, 64, False, 4),
        (1, 4096, 256, 128, False, 8),
        (32, 2048, 512, 32, True, 8),
    ],
)
def test_triton_w4a16_gemm_split_k_matches_reference(M, K, N, G, has_zp, bits):
    """Split-K partials are reduced in fixed order: accurate and deterministic."""
    assert triton_w4a16_module._gfx950_config(M, N, K)[3] > 1

    set_random_seed(0)
    dtype = torch.bfloat16
    zp_bias = 1 << (bits - 1)
    a = (0.25 * torch.randn((M, K), device=device, dtype=torch.float32)).to(dtype)
    w_int = torch.randint(0, 1 << bits, (K, N), device=device, dtype=torch.int32)
    b_packed = _pack_int4_along_n(w_int, bits)
    # Keep outputs at the int4 magnitude so one tolerance fits both widths.
    scale_max = 0.05 / (1 << (bits - 4))
    scales = (scale_max * torch.rand((K // G, N), device=device)).to(dtype)
    qzeros = None
    if has_zp:
        zeros = torch.randint(
            0, 1 << bits, (K // G, N), device=device, dtype=torch.int32
        )
        qzeros = _pack_int4_along_n(zeros, bits)

    def run():
        return triton_w4a16_gemm(
            a=a,
            b_q=b_packed,
            scales=scales,
            qzeros=qzeros,
            group_size=G,
            zp_bias=zp_bias,
            bits=bits,
        )

    out = run()
    ref = _w4a16_reference(
        a,
        b_packed,
        scales,
        group_size=G,
        qzeros_gn8=qzeros,
        zp_bias=zp_bias,
        bits=bits,
        dequant_in_input_dtype=True,
    )
    torch.testing.assert_close(out, ref)

    # No atomics in the reduction, so repeated launches are bitwise identical.
    for _ in range(3):
        torch.testing.assert_close(run(), out, rtol=0, atol=0)


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm only")
def test_triton_w4a16_gemm_requires_contiguous_inputs():
    if not torch.cuda.is_available():
        pytest.skip("CUDA/HIP device not available")

    set_random_seed(0)
    M, K, N, G = 32, 256, 256, 32
    a = torch.randn((K, M), device=device, dtype=torch.float16).t()  # non-contiguous
    w_int4 = torch.randint(0, 16, (K, N), device=device, dtype=torch.int32)
    b_packed = _pack_int4_along_n(w_int4)
    scales = torch.rand((K // G, N), device=device, dtype=torch.float16)

    with pytest.raises(AssertionError):
        triton_w4a16_gemm(
            a=a,
            b_q=b_packed,
            scales=scales,
            qzeros=None,
            group_size=G,
            zp_bias=8,
        )


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm only")
def test_triton_w4a16_process_weights_after_loading_repacks_layout():
    if not torch.cuda.is_available():
        pytest.skip("CUDA/HIP device not available")

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        ensure_model_parallel_initialized,
        init_distributed_environment,
    )
    from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (
        MPLinearLayerConfig,
    )
    from vllm.model_executor.parameter import (
        GroupQuantScaleParameter,
        PackedColumnParameter,
        PackedvLLMParameter,
    )
    from vllm.scalar_type import scalar_types

    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method="tcp://127.0.0.1:0",
            local_rank=0,
        )
        ensure_model_parallel_initialized(1, 1)

    set_random_seed(0)

    # Small-but-nontrivial shapes.
    K, N = 256, 256
    G = 32
    assert K % 8 == 0 and N % 8 == 0 and K % G == 0

    # Build a canonical int4 weight grid then pack into the CT checkpoint layout.
    w_int4_kn = torch.randint(0, 16, (K, N), device=device, dtype=torch.int32)
    w_ckpt_nk8 = _pack_int4_along_k_to_ckpt(w_int4_kn)  # [N, K//8]

    # Scales in CT checkpoint layout for WNA16: [N, K//G]
    scales_ckpt_nkg = 0.05 * torch.rand((N, K // G), device=device, dtype=torch.float16)

    # Asymmetric case: zero points in CT checkpoint layout [N//8, K//G] (N-packed)
    zeros_int4_gn = torch.randint(0, 16, (K // G, N), device=device, dtype=torch.int32)
    zeros_packed_gn8 = _pack_int4_along_n(zeros_int4_gn)  # [K//G, N//8]
    zeros_ckpt_n8kg = zeros_packed_gn8.t().contiguous()  # [N//8, K//G]

    config = MPLinearLayerConfig(
        full_weight_shape=(K, N),
        partition_weight_shape=(K, N),
        weight_type=scalar_types.uint4,  # asymmetric
        act_type=torch.float16,
        group_size=G,
        zero_points=True,
    )
    kernel = TritonW4A16LinearKernel(
        config,
        w_q_param_name="weight_packed",
        w_s_param_name="weight_scale",
        w_zp_param_name="weight_zero_point",
    )

    # Build dummy layer with vLLM parameter wrappers.
    weight_loader = lambda *args, **kwargs: None

    class DummyLayer(torch.nn.Module):
        pass

    layer = DummyLayer()
    layer.register_parameter(
        "weight_packed",
        PackedvLLMParameter(
            data=w_ckpt_nk8,
            weight_loader=weight_loader,
            input_dim=1,
            output_dim=0,
            packed_factor=8,
            packed_dim=1,
        ),
    )
    layer.register_parameter(
        "weight_scale",
        GroupQuantScaleParameter(
            data=scales_ckpt_nkg,
            weight_loader=weight_loader,
            input_dim=1,
            output_dim=0,
        ),
    )
    layer.register_parameter(
        "weight_zero_point",
        PackedColumnParameter(
            data=zeros_ckpt_n8kg,
            weight_loader=weight_loader,
            output_dim=0,
            packed_factor=8,
            packed_dim=0,
        ),
    )

    # Expected transformed layouts, taken before processing: `replace_parameter`
    # writes a same-size result into the loaded parameter's own storage, which
    # the checkpoint tensors above still alias.
    expected_w_kn8 = _pack_int4_along_n(w_int4_kn)  # [K, N//8]
    expected_scales_gn = scales_ckpt_nkg.t().contiguous()  # [K//G, N]
    expected_zeros_gn8 = zeros_ckpt_n8kg.t().contiguous()  # [K//G, N//8]

    kernel.process_weights_after_loading(layer)

    assert tuple(layer.weight_packed.shape) == (K, N // 8)
    assert tuple(layer.weight_scale.shape) == (K // G, N)
    assert tuple(layer.weight_zero_point.shape) == (K // G, N // 8)

    torch.testing.assert_close(layer.weight_packed, expected_w_kn8)
    torch.testing.assert_close(layer.weight_scale, expected_scales_gn)
    torch.testing.assert_close(layer.weight_zero_point, expected_zeros_gn8)


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm only")
def test_triton_w4a16_process_weights_after_loading_keeps_gptq_qzeros_layout():
    """AutoGPTQ qzeros are already [K//G, N//8] (output_dim=1): no transpose."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA/HIP device not available")

    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.distributed import (
        ensure_model_parallel_initialized,
        init_distributed_environment,
    )
    from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (
        MPLinearLayerConfig,
    )
    from vllm.model_executor.parameter import (
        GroupQuantScaleParameter,
        PackedvLLMParameter,
    )
    from vllm.scalar_type import scalar_types

    with set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method="tcp://127.0.0.1:0",
            local_rank=0,
        )
        ensure_model_parallel_initialized(1, 1)

    set_random_seed(0)

    K, N = 256, 256
    G = 32

    w_int4_kn = torch.randint(0, 16, (K, N), device=device, dtype=torch.int32)
    w_gptq_k8n = _pack_int4_along_k_to_ckpt(w_int4_kn).t().contiguous()
    scales_gptq_gn = 0.05 * torch.rand((K // G, N), device=device, dtype=torch.float16)
    zeros_int4_gn = torch.randint(0, 16, (K // G, N), device=device, dtype=torch.int32)
    zeros_gptq_gn8 = _pack_int4_along_n(zeros_int4_gn)

    config = MPLinearLayerConfig(
        full_weight_shape=(K, N),
        partition_weight_shape=(K, N),
        weight_type=scalar_types.uint4,
        act_type=torch.float16,
        group_size=G,
        zero_points=True,
    )
    kernel = TritonW4A16LinearKernel(
        config,
        w_q_param_name="qweight",
        w_s_param_name="scales",
        w_zp_param_name="qzeros",
    )

    weight_loader = lambda *args, **kwargs: None

    class DummyLayer(torch.nn.Module):
        pass

    layer = DummyLayer()
    layer.register_parameter(
        "qweight",
        PackedvLLMParameter(
            data=w_gptq_k8n,
            weight_loader=weight_loader,
            input_dim=0,
            output_dim=1,
            packed_factor=8,
            packed_dim=0,
        ),
    )
    layer.register_parameter(
        "scales",
        GroupQuantScaleParameter(
            data=scales_gptq_gn,
            weight_loader=weight_loader,
            input_dim=0,
            output_dim=1,
        ),
    )
    layer.register_parameter(
        "qzeros",
        PackedvLLMParameter(
            data=zeros_gptq_gn8,
            weight_loader=weight_loader,
            input_dim=0,
            output_dim=1,
            packed_factor=8,
            packed_dim=1,
        ),
    )

    kernel.process_weights_after_loading(layer)

    expected_w_kn8 = _pack_int4_along_n(w_int4_kn)

    assert tuple(layer.qweight.shape) == (K, N // 8)
    assert tuple(layer.scales.shape) == (K // G, N)
    assert tuple(layer.qzeros.shape) == (K // G, N // 8)

    torch.testing.assert_close(layer.qweight, expected_w_kn8)
    torch.testing.assert_close(layer.scales, scales_gptq_gn)
    torch.testing.assert_close(layer.qzeros, zeros_gptq_gn8)


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm only")
def test_triton_w4a16_symmetric_apply_ignores_qzeros(monkeypatch):
    """For symmetric (uint4b8) layers, apply_weights must pass qzeros=None."""
    from vllm.model_executor.kernels.linear.mixed_precision.MPLinearKernel import (
        MPLinearLayerConfig,
    )
    from vllm.scalar_type import scalar_types

    K, N, G = 256, 256, 32
    config = MPLinearLayerConfig(
        full_weight_shape=(K, N),
        partition_weight_shape=(K, N),
        weight_type=scalar_types.uint4b8,
        act_type=torch.float16,
        group_size=G,
        zero_points=False,
    )
    kernel = TritonW4A16LinearKernel(
        config,
        w_q_param_name="qweight",
        w_s_param_name="scales",
        w_zp_param_name="qzeros",
    )

    class DummyLayer(torch.nn.Module):
        pass

    layer = DummyLayer()
    layer.qweight = torch.empty((K, N // 8), device=device, dtype=torch.int32)
    layer.scales = torch.empty((K // G, N), device=device, dtype=torch.float16)
    layer.qzeros = torch.empty((1, 1), device=device, dtype=torch.int32)

    captured = {}

    def fake_gemm(*, a, b_q, scales, qzeros, group_size, zp_bias, bits):
        captured["qzeros"] = qzeros
        captured["zp_bias"] = zp_bias
        return torch.empty((a.shape[0], N), device=a.device, dtype=a.dtype)

    monkeypatch.setattr(triton_w4a16_module, "triton_w4a16_gemm", fake_gemm)

    x = torch.empty((2, K), device=device, dtype=torch.float16)
    output = kernel.apply_weights(layer, x)

    assert output.shape == (2, N)
    assert captured["qzeros"] is None
    assert captured["zp_bias"] == scalar_types.uint4b8.bias


@pytest.mark.skipif(not current_platform.is_rocm(), reason="ROCm only")
@pytest.mark.parametrize(
    "K,N",
    [
        (256, 34816),  # M * N passes 2**31: output offsets
        (17408, 256),  # M * K passes 2**31: activation offsets
    ],
)
def test_triton_w4a16_gemm_rows_past_int32_offsets(K, N):
    """Rows whose element offset in A or C does not fit in int32."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA/HIP device not available")
    M = 2**31 // max(K, N) + 128

    set_random_seed(0)
    G = 128
    a = (0.25 * torch.randn((M, K), device=device)).to(torch.bfloat16)
    w_int4 = torch.randint(0, 16, (K, N), device=device, dtype=torch.int32)
    b_packed = _pack_int4_along_n(w_int4)
    scales = (0.05 * torch.rand((K // G, N), device=device)).to(torch.bfloat16)

    out = triton_w4a16_gemm(
        a=a, b_q=b_packed, scales=scales, qzeros=None, group_size=G, zp_bias=8
    )
    # Dequantize in bfloat16 as the kernel does, so a long K adds no rounding gap.
    w = (w_int4 - 8).to(torch.bfloat16) * scales.repeat_interleave(G, dim=0)
    ref = (a[-64:].float() @ w.float()).to(torch.bfloat16)

    torch.testing.assert_close(out[-64:], ref, rtol=1e-2, atol=1e-2)
