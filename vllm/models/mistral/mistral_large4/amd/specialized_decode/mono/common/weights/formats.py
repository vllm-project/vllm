# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
# Copyright (c) 2026 FlyDSL Project Contributors

"""Torch-side MXFP4 and MXFP8 conversion helpers shared by MoE wrappers."""

from __future__ import annotations

import torch


def e8m0_to_float(scale: torch.Tensor) -> torch.Tensor:
    """Decode E8M0 exponent bytes to FP32 power-of-two scales."""
    exponent = scale.view(torch.uint8)
    bits = exponent.to(torch.int32) << 23
    bits = torch.where(exponent == 0, torch.full_like(bits, 0x00400000), bits)
    bits = torch.where(exponent == 0xFF, torch.full_like(bits, 0x7F800001), bits)
    return bits.view(torch.float32)


def dequantize_mxfp4(q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Decode row-major packed MXFP4 values and per-1x32 E8M0 scales."""
    q = q.view(torch.uint8)
    codes = q.repeat_interleave(2, dim=-1)
    codes[..., 0::2] &= 0xF
    codes[..., 1::2] >>= 4
    values = torch.tensor(
        (
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ),
        dtype=torch.float32,
        device=q.device,
    )
    return values[codes.long()] * e8m0_to_float(scale).repeat_interleave(32, dim=-1)
