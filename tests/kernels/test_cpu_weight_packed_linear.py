# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for CPU sgl-kernel `weight_packed_linear`."""

import pytest
import torch
import torch.nn.functional as F

from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed

if not current_platform.is_cpu():
    pytest.skip("skipping CPU-only tests", allow_module_level=True)

if not hasattr(torch.ops._C, "weight_packed_linear"):
    pytest.skip(
        "weight_packed_linear requires AVX512-BF16/VNNI CPU extension",
        allow_module_level=True,
    )


@pytest.mark.parametrize("n", [128, 16])
@pytest.mark.parametrize("strided_out", [False, True])
def test_weight_packed_linear_valid_output(n: int, strided_out: bool):
    set_random_seed(0)
    m, k = 64, 128
    mat1 = torch.randn(m, k, dtype=torch.bfloat16)
    weight = torch.randn(n, k, dtype=torch.bfloat16)
    packed_w = torch.ops._C.convert_weight_packed(weight)

    if strided_out:
        buf = torch.empty(m, n * 2, dtype=torch.bfloat16)
        out = buf[:, :n]
    else:
        out = torch.empty(m, n, dtype=torch.bfloat16)

    torch.ops._C.weight_packed_linear(out, mat1, packed_w, None, True)
    ref = F.linear(mat1.float(), weight.float()).to(torch.bfloat16)
    torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize(
    "make_out",
    [
        pytest.param(
            lambda m, n: torch.empty(1, 1, dtype=torch.bfloat16),
            id="undersized_1x1",
        ),
        pytest.param(
            lambda m, n: torch.empty(m // 2, n, dtype=torch.bfloat16),
            id="too_few_rows",
        ),
        pytest.param(
            lambda m, n: torch.empty(m, n // 2, dtype=torch.bfloat16),
            id="too_few_cols",
        ),
        pytest.param(
            lambda m, n: torch.empty(m * n, dtype=torch.bfloat16),
            id="rank_1",
        ),
        pytest.param(
            lambda m, n: torch.empty(2, m // 2, n, dtype=torch.bfloat16),
            id="rank_3",
        ),
        pytest.param(
            lambda m, n: torch.empty(m, n, dtype=torch.float32),
            id="wrong_dtype",
        ),
        pytest.param(
            lambda m, n: torch.empty(n, m, dtype=torch.bfloat16).t(),
            id="non_contiguous_last_dim",
        ),
        pytest.param(
            lambda m, n: torch.empty(1, n, dtype=torch.bfloat16).expand(m, n),
            id="broadcast_zero_stride",
        ),
    ],
)
@pytest.mark.parametrize("n", [128, 16])
def test_weight_packed_linear_rejects_invalid_output(make_out, n: int):
    m, k = 64, 128
    mat1 = torch.randn(m, k, dtype=torch.bfloat16)
    weight = torch.randn(n, k, dtype=torch.bfloat16)
    packed_w = torch.ops._C.convert_weight_packed(weight)
    out = make_out(m, n)

    with pytest.raises(RuntimeError):
        torch.ops._C.weight_packed_linear(out, mat1, packed_w, None, True)
