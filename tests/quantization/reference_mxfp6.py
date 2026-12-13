# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch


def dq_mxfp6_torch(
    x: torch.Tensor, scale: torch.Tensor, float_dtype: torch.dtype
) -> torch.Tensor:
    """Dequantize compressed-tensors mxfp6-pack-quantized weights: four E2M3
    codes packed LSB-first into three bytes, one E8M0 scale per 32 values."""
    assert x.dtype == torch.uint8
    assert scale.dtype == torch.uint8

    b = x.view(*x.shape[:-1], -1, 3).int()
    word = b[..., 0] | b[..., 1] << 8 | b[..., 2] << 16
    code = torch.stack([word >> (6 * i) & 63 for i in range(4)], -1).flatten(-2)
    exp, man = code >> 3 & 3, (code & 7).float()
    mag = torch.where(exp == 0, man / 8, (1 + man / 8) * torch.exp2(exp - 1.0))
    value = torch.where(code >> 5 == 1, -mag, mag)
    value = value.view(*scale.shape, 32) * torch.exp2(scale.float() - 127)[..., None]
    return value.flatten(-2).to(float_dtype)
