# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from tests.kernels.utils import opcheck
from vllm import _custom_ops as ops  # noqa: F401
from vllm.model_executor.determinism.batch_invariant import (
    dequantize_gptq_weight,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    gptq_pack,
    gptq_quantize_weights,
)
from vllm.scalar_type import scalar_types


def test_gptq_shuffle_opcheck():
    weight = torch.randint(
        -2000000, 2000000, (1792, 4096), device="cuda", dtype=torch.int32
    )
    bit = 4
    opcheck(torch.ops._C.gptq_shuffle, (weight, bit))


def test_gptq_gemm_opcheck():
    a = torch.rand((240, 4096), device="cuda", dtype=torch.float16)
    weight = torch.randint(
        -2000000, 2000000, (512, 6144), device="cuda", dtype=torch.int32
    )
    zeros = torch.zeros((32, 768), device="cuda", dtype=torch.int32)
    scales = torch.rand((32, 6144), device="cuda", dtype=torch.float16)
    use_exllama = True
    bit = 4
    # Test both GPTQv1 and GPTQv2 format
    opcheck(torch.ops._C.gptq_gemm, (a, weight, zeros, scales, use_exllama, True, bit))
    opcheck(torch.ops._C.gptq_gemm, (a, weight, zeros, scales, use_exllama, False, bit))


@pytest.mark.parametrize("quant_type", [scalar_types.uint4b8, scalar_types.uint8b128])
@pytest.mark.parametrize("group_size", [-1, 32, 128])
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_dequantize_gptq_weight_matches_reference(quant_type, group_size, dtype):
    # The batch-invariant AutoGPTQ path unpacks the checkpoint layout in
    # Python instead of repacking for Marlin; it must reproduce the reference
    # dequantized weight exactly.
    size_k, size_n = 512, 256
    torch.manual_seed(0)
    w = torch.randn(size_k, size_n, dtype=dtype, device="cuda")
    w_ref, q_w, scales = gptq_quantize_weights(w, quant_type, group_size)
    qweight = gptq_pack(q_w, quant_type.size_bits, size_k, size_n)

    w_deq = dequantize_gptq_weight(
        qweight,
        scales,
        num_bits=quant_type.size_bits,
        group_size=group_size,
        zero_bias=quant_type.bias,
    )

    assert w_deq.shape == (size_k, size_n)
    assert w_deq.dtype == dtype
    torch.testing.assert_close(w_deq, w_ref, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("quant_type", "size_k"),
    [
        (scalar_types.uint4b8, 48),
        (scalar_types.uint4b8, 56),
        (scalar_types.uint4b8, 144),
        (scalar_types.uint8b128, 36),
        (scalar_types.uint8b128, 52),
        (scalar_types.uint8b128, 140),
    ],
)
def test_exllama_ragged_k_and_no_oob_write(dist_init, quant_type, size_k):
    """ExllamaLinearKernel must handle K % 32 != 0 without SRAM/OOB corruption."""
    from vllm.model_executor.kernels.linear import (
        ExllamaLinearKernel,
        MPLinearLayerConfig,
        choose_mp_linear_kernel,
    )
    from vllm.model_executor.parameter import (
        ChannelQuantScaleParameter,
        PackedvLLMParameter,
    )

    torch.manual_seed(0)
    size_n = 200
    bits = quant_type.size_bits
    pack_factor = 32 // bits

    cfg = MPLinearLayerConfig(
        full_weight_shape=(size_k, size_n),
        partition_weight_shape=(size_k, size_n),
        weight_type=quant_type,
        act_type=torch.float16,
        group_size=size_k,
        zero_points=False,
    )
    kernel_cls = choose_mp_linear_kernel(cfg)
    assert kernel_cls is ExllamaLinearKernel

    pad = torch.full((256, size_n), -1, dtype=torch.int32, device="cuda")
    del pad
    w = torch.randn(size_k, size_n, dtype=torch.float16, device="cuda")
    w_ref, q_w, scales = gptq_quantize_weights(w, quant_type, size_k)
    qweight_data = gptq_pack(q_w, bits, size_k, size_n).contiguous()

    layer = torch.nn.Module()
    layer.register_parameter(
        "qweight",
        PackedvLLMParameter(
            data=qweight_data,
            input_dim=0,
            output_dim=1,
            packed_dim=0,
            packed_factor=pack_factor,
            weight_loader=lambda *args, **kwargs: None,
        ),
    )
    layer.register_parameter(
        "scales",
        ChannelQuantScaleParameter(
            data=scales.to(torch.float16).contiguous(),
            output_dim=1,
            weight_loader=lambda *args, **kwargs: None,
        ),
    )

    kernel = kernel_cls(
        cfg, w_q_param_name="qweight", w_s_param_name="scales", w_zp_param_name=None
    )
    kernel.process_weights_after_loading(layer)

    # M <= MAX_Q_GEMM_ROWS exercises gemm_half_q_half_gptq_{4,8}bit_kernel
    x_small = torch.randn(4, size_k, dtype=torch.float16, device="cuda")
    ref_small = (x_small.float() @ w_ref.float()).half()
    out_small = kernel.apply_weights(layer, x_small)
    rel_small = (
        out_small.float() - ref_small.float()
    ).norm() / ref_small.float().norm()
    assert rel_small < 1e-2
    torch.testing.assert_close(out_small, ref_small, rtol=2e-2, atol=5e-2)

    # M > MAX_Q_GEMM_ROWS exercises reconstruct_exllama_{4,8}bit_kernel; sandwich
    # an adjacent buffer right after temp_dq's cached slot to catch OOB writes.
    torch.cuda.empty_cache()
    dq_slot = torch.empty((size_k, size_n), dtype=torch.float16, device="cuda")
    adj = torch.full((32, size_n), 123.0, dtype=torch.float16, device="cuda")
    c_slot = torch.empty((64, size_n), dtype=torch.float16, device="cuda")
    del dq_slot, c_slot

    x_large = torch.randn(64, size_k, dtype=torch.float16, device="cuda")
    out_large = kernel.apply_weights(layer, x_large)
    ref_large = (x_large.float() @ w_ref.float()).half()
    assert bool((adj == 123.0).all()), "reconstruct_exllama wrote past temp_dq"
    rel_large = (
        out_large.float() - ref_large.float()
    ).norm() / ref_large.float().norm()
    assert rel_large < 1e-2
    torch.testing.assert_close(out_large, ref_large, rtol=2e-2, atol=5e-2)


@pytest.mark.parametrize("quant_type", [scalar_types.uint4b8, scalar_types.uint8b128])
@pytest.mark.parametrize("use_exllama", [True, False])
def test_gptq_gemm_empty_strided_and_unaligned_n(quant_type, use_exllama):
    """gptq_gemm must handle M == 0, strided inputs, ragged K, and N % 128 != 0."""
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        pack_quantized_values_into_int32,
    )

    torch.manual_seed(0)
    size_k, size_n = 64, 200
    bits = quant_type.size_bits
    w = torch.randn(size_k, size_n, dtype=torch.float16, device="cuda")
    w_ref, q_w, scales = gptq_quantize_weights(w, quant_type, 32)
    qweight = gptq_pack(q_w, bits, size_k, size_n).contiguous()
    if use_exllama:
        ops.gptq_shuffle(qweight, bits)
    qzeros = pack_quantized_values_into_int32(
        torch.full(
            (size_k // 32, size_n),
            quant_type.bias - 1,
            dtype=torch.int32,
            device="cuda",
        ),
        quant_type,
        packed_dim=1,
    ).contiguous()
    scales_h = scales.half().contiguous()

    # Empty batch M == 0
    x_empty = torch.empty((0, size_k), dtype=torch.float16, device="cuda")
    out_empty = ops.gptq_gemm(
        x_empty, qweight, qzeros, scales_h, use_exllama, False, bits
    )
    assert out_empty.shape == (0, size_n)

    # Non-contiguous input slice and N = 200 (not divisible by 128) at M = 4
    base = torch.randn(4, size_k * 2, dtype=torch.float16, device="cuda")
    x_strided = base[:, :size_k]
    assert not x_strided.is_contiguous()
    out = ops.gptq_gemm(x_strided, qweight, qzeros, scales_h, use_exllama, False, bits)
    ref = (x_strided.contiguous().float() @ w_ref.float()).half()
    rel = (out.float() - ref.float()).norm() / ref.float().norm()
    assert rel < 1e-2
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=5e-2)

    # Ragged single-group K (48 for 4-bit, odd-row 36 for 8-bit) on both paths
    rk = 48 if bits == 4 else 36
    rw_ref, rq_w, rscales = gptq_quantize_weights(
        torch.randn(rk, size_n, dtype=torch.float16, device="cuda"), quant_type, rk
    )
    rqweight = gptq_pack(rq_w, bits, rk, size_n).contiguous()
    if use_exllama:
        ops.gptq_shuffle(rqweight, bits)
    rqzeros = pack_quantized_values_into_int32(
        torch.full((1, size_n), quant_type.bias - 1, dtype=torch.int32, device="cuda"),
        quant_type,
        packed_dim=1,
    ).contiguous()
    rx = torch.randn(4, rk, dtype=torch.float16, device="cuda")
    rout = ops.gptq_gemm(
        rx, rqweight, rqzeros, rscales.half().contiguous(), use_exllama, False, bits
    )
    rref = (rx.float() @ rw_ref.float()).half()
    rrel = (rout.float() - rref.float()).norm() / rref.float().norm()
    assert rrel < 1e-2
    torch.testing.assert_close(rout, rref, rtol=2e-2, atol=5e-2)
