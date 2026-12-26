# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""E4M3FN finite-saturating conversion on SM80 without FP8 instructions."""

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton


def indexer_kernel_view(query: torch.Tensor) -> torch.Tensor:
    """Pass E4M3 storage as bytes to Triton on devices without FP8 instructions."""
    if current_platform.is_cuda() and current_platform.is_device_capability(80):
        return query.view(torch.uint8)
    return query


@triton.jit
def pack_e4m3(x):
    f = x.to(tl.float32)
    sign = (f.to(tl.uint32, bitcast=True) >> 24) & 128
    mag = tl.minimum(tl.abs(f), 448.0)
    bits = mag.to(tl.int32, bitcast=True)
    # Retain three significand bits with round-to-nearest-even.
    normal = ((bits + 0x7FFFF + ((bits >> 20) & 1)) >> 20) - 960
    # Spacing at 2**14 is 2**-9, the E4M3 subnormal quantum.
    sub = (mag + 16384.0).to(tl.int32, bitcast=True) - 0x46800000
    code = tl.where(mag < 0.015625, sub, normal)
    return (sign | tl.where(f != f, 127, code)).to(tl.uint8)


@triton.jit
def unpack_e4m3(raw):
    b = raw.to(tl.int32)
    mag = b & 127
    # Mapping the significand into FP16 leaves a bias difference of eight.
    bits = ((b & 128) << 8) | (mag << 7)
    h = bits.to(tl.uint16).to(tl.float16, bitcast=True)
    value = h.to(tl.float32) * 256.0
    return tl.where(mag == 127, float("nan"), value).to(tl.bfloat16)
