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
    pack_quantized_values_into_int32,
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


def _gptq_layer(k, n, bits):
    quant_type = scalar_types.uint4b8 if bits == 4 else scalar_types.uint8b128
    # One group covering K. Group sizes in SUPPORTED_GROUP_SIZES are multiples
    # of 32, so only the per-channel group can be a ragged K tile.
    w_ref, q_w, scales = gptq_quantize_weights(
        torch.randn(k, n, device="cuda", dtype=torch.float16),
        quant_type,
        k,
    )
    qweight = gptq_pack(q_w, bits, k, n).contiguous()
    # Stored GPTQ zeros are bias - 1; the v1 kernel adds one back.
    qzeros = pack_quantized_values_into_int32(
        torch.full((1, n), quant_type.bias - 1, dtype=torch.int32, device="cuda"),
        quant_type,
        packed_dim=1,
    )
    scales = scales.half().contiguous()
    return w_ref, qweight, qzeros, scales


def _assert_matches_reference(out, ref):
    rel_l2 = (out.float() - ref.float()).norm() / ref.float().norm().clamp(min=1e-6)
    assert rel_l2 < 0.01, rel_l2.item()


@pytest.mark.parametrize(
    "bits,use_exllama,m,k,n",
    [
        # Fused Exllama path. 1360 = 5440 // 4, so K % 32 == 16.
        (4, True, 4, 1360, 256),
        # Reconstruct path (4-bit cutoff is 50 rows).
        (4, True, 64, 48, 256),
        # 8-bit fused (cutoff 24) and reconstruct.
        (8, True, 4, 48, 256),
        (8, True, 32, 48, 256),
        # Alt GPTQ kernel, N not a multiple of 128.
        (4, False, 4, 48, 200),
    ],
)
def test_gptq_gemm_ragged_k(bits, use_exllama, m, k, n):
    # K not a multiple of 32 used to read past the packed weight and, on the
    # reconstruct path, write past the dequant buffer.
    torch.manual_seed(0)
    w_ref, qweight, qzeros, scales = _gptq_layer(k, n, bits)
    if use_exllama:
        ops.gptq_shuffle(qweight, bits)
    x = torch.randn(m, k, device="cuda", dtype=torch.float16)
    ref = (x.float() @ w_ref.float()).half()
    out = ops.gptq_gemm(x, qweight, qzeros, scales, use_exllama, False, bits)
    torch.accelerator.synchronize()
    _assert_matches_reference(out, ref)


def test_gptq_gemm_empty_batch_and_noncontiguous_a():
    # M == 0 must not launch the alt kernel (zero grid), and a non-contiguous
    # activation must match the contiguous result.
    torch.manual_seed(0)
    k, n, bits = 48, 200, 4
    _, qweight, qzeros, scales = _gptq_layer(k, n, bits)
    empty = ops.gptq_gemm(
        torch.empty(0, k, device="cuda", dtype=torch.float16),
        qweight,
        qzeros,
        scales,
        False,
        False,
        bits,
    )
    assert empty.shape == (0, n)

    x_pad = torch.randn(4, k + 8, device="cuda", dtype=torch.float16)
    x = x_pad[:, :k]
    assert not x.is_contiguous()
    out = ops.gptq_gemm(x, qweight, qzeros, scales, False, False, bits)
    out_contig = ops.gptq_gemm(
        x.contiguous(), qweight, qzeros, scales, False, False, bits
    )
    torch.accelerator.synchronize()
    torch.testing.assert_close(out, out_contig, rtol=0, atol=0)
