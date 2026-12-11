# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from tests.kernels.utils import opcheck
from vllm import _custom_ops as ops
from vllm.model_executor.determinism.batch_invariant import (
    dequantize_gptq_weight,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    gptq_pack,
    gptq_quantize_weights,
)
from vllm.scalar_type import scalar_types


@pytest.mark.parametrize("bit", [4, 8])
def test_gptq_shuffle_opcheck(bit):
    generator = torch.Generator(device="cuda").manual_seed(0)
    weight = torch.randint(
        -2000000,
        2000000,
        (32, 512),
        device="cuda",
        dtype=torch.int32,
        generator=generator,
    )
    opcheck(torch.ops._C.gptq_shuffle, (weight, bit))


@pytest.mark.parametrize("bit", [4, 8])
@pytest.mark.parametrize("num_tokens", [9, 64])
def test_gptq_gemm_opcheck(bit, num_tokens):
    size_k, size_n = 128, 512
    pack_factor = 32 // bit
    generator = torch.Generator(device="cuda").manual_seed(0)
    a = torch.rand(
        (num_tokens, size_k), device="cuda", dtype=torch.float16, generator=generator
    )
    weight = torch.randint(
        -2000000,
        2000000,
        (size_k // pack_factor, size_n),
        device="cuda",
        dtype=torch.int32,
        generator=generator,
    )
    zeros = torch.zeros((4, size_n // pack_factor), device="cuda", dtype=torch.int32)
    scales = torch.rand(
        (4, size_n), device="cuda", dtype=torch.float16, generator=generator
    )
    ops.gptq_shuffle(weight, bit)
    # Test both GPTQv1 and GPTQv2 format
    opcheck(torch.ops._C.gptq_gemm, (a, weight, zeros, scales, True, bit))
    opcheck(torch.ops._C.gptq_gemm, (a, weight, zeros, scales, False, bit))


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
