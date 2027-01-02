# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    convert_bf16_scales_to_fp8,
    convert_packed_uint4b8_to_signed_int4_inplace,
    pack_cols,
)


def test_packed_int4_conversion_on_cpu():
    # Exercise every possible value in each nibble, including the sign bit.
    values = torch.arange(16, dtype=torch.int32, device="cpu")
    codes = (values[:, None] + values[None, :]) % 16
    packed = pack_cols(codes, 4, *codes.shape).t()
    expected = pack_cols((codes - 8) & 0xF, 4, *codes.shape).t()

    result = convert_packed_uint4b8_to_signed_int4_inplace(packed)

    assert result is packed
    assert torch.equal(result, expected)


def test_packed_int4_word_boundaries_on_cpu():
    packed = torch.tensor(
        [0, 0xFFFFFFFF, 0x88888888, 0x77777777, 0x80000000, 0x7FFFFFFF],
        dtype=torch.uint32,
        device="cpu",
    ).view(torch.int32)
    expected = torch.tensor(
        [0x88888888, 0x77777777, 0, 0xFFFFFFFF, 0x08888888, 0xF7777777],
        dtype=torch.uint32,
        device="cpu",
    ).view(torch.int32)

    convert_packed_uint4b8_to_signed_int4_inplace(packed)

    assert torch.equal(packed, expected)


@pytest.mark.parametrize("shape", [(4, 2), (2, 2, 2)])
def test_w4a8_scale_conversion_on_cpu(shape, default_vllm_config):
    quant = QuantFP8(static=False, group_shape=GroupShape.PER_TOKEN)
    scales = torch.tensor(
        [1, 2, 2, 4, 4, 8, 8, 16], dtype=torch.bfloat16, device="cpu"
    ).reshape(shape)

    fp8, channel = convert_bf16_scales_to_fp8(quant.forward_native, scales)

    assert fp8.device == channel.device == scales.device
    assert fp8.dtype == torch.float8_e4m3fn
    assert fp8.shape == scales.shape
    assert channel.shape == (*shape[:-1], 1)
    torch.testing.assert_close(fp8.float() * channel.float(), scales.float())
