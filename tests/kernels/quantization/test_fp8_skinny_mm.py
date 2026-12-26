# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP8 skinny GEMM (SM12x): `(a @ b.T) * a_scale * b_scale + bias` for 1..16 rows."""

import pytest
import torch

import vllm._custom_ops as ops
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_device_capability_family(120)
    or not hasattr(torch.ops._C, "fp8_skinny_mm"),
    reason="fp8_skinny_mm needs an SM12x device",
)

# N x K: together with m below, every tile configuration of fp8_skinny_mm.cu,
# including the ones a shape that does not divide the tile falls back to.
SHAPES = [
    (12288, 2048),
    (2048, 4096),
    (9216, 2048),
    (16384, 2048),
    (6144, 8192),
    (2048, 512),
    (1032, 2048),
    (2048, 576),
    (1024, 256),
    (1024, 128),
]


def _fp8(shape, std):
    return (torch.randn(shape, device="cuda") * std).to(torch.float8_e4m3fn)


@pytest.mark.parametrize("n,k", SHAPES)
@pytest.mark.parametrize("m", [1, 3, 8, 9, 16])
@pytest.mark.parametrize("with_bias", [False, True])
@torch.inference_mode()
def test_fp8_skinny_mm(n, k, m, with_bias):
    torch.manual_seed(0)
    a, b = _fp8((m, k), 8), _fp8((n, k), 64)
    a_scale = torch.tensor([0.05], device="cuda")
    b_scale = torch.tensor([0.01], device="cuda")
    bias = torch.randn(n, device="cuda", dtype=torch.bfloat16) if with_bias else None

    out = ops.fp8_skinny_mm(a, b, a_scale, b_scale, bias)

    # E4M3 products are exact in FP32; up to one BF16 ulp from the rounding.
    ref = (a.float() @ b.float().t()) * (a_scale * b_scale)
    if bias is not None:
        ref += bias.float()
    torch.testing.assert_close(out.float(), ref, atol=1e-3, rtol=2**-7)


@torch.inference_mode()
def test_fp8_skinny_mm_strided_rows():
    """A column slice of a wider activation reads the same rows as a copy."""
    torch.manual_seed(0)
    a = _fp8((5, 3072), 8)[:, :2048]
    b = _fp8((4096, 2048), 64)
    scale = torch.tensor([0.01], device="cuda")

    out = ops.fp8_skinny_mm(a, b, scale, scale)

    assert torch.equal(out, ops.fp8_skinny_mm(a.contiguous(), b, scale, scale))
