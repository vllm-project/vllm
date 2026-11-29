# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from tests.kernels.quantization.test_awq_triton import awq_dequantize_torch
from tests.kernels.utils import opcheck
from vllm import _custom_ops as ops  # noqa: F401
from vllm.utils.torch_utils import set_random_seed


@pytest.mark.skipif(
    not hasattr(torch.ops._C, "awq_dequantize"),
    reason="AWQ is not supported on this GPU type.",
)
def test_awq_dequantize_opcheck(monkeypatch: pytest.MonkeyPatch):
    with monkeypatch.context() as m:
        m.setenv("VLLM_USE_TRITON_AWQ", "0")
        qweight = torch.randint(
            -2000000000, 2000000000, (8192, 256), device="cuda", dtype=torch.int32
        )
        scales = torch.rand((64, 2048), device="cuda", dtype=torch.float16)
        zeros = torch.empty((64, 256), device="cuda", dtype=torch.int32)
        split_k_iters = 0
        thx = 0
        thy = 0
        opcheck(
            torch.ops._C.awq_dequantize,
            (qweight, scales, zeros, split_k_iters, thx, thy),
        )


@pytest.mark.skipif(
    not hasattr(torch.ops._C, "awq_dequantize"),
    reason="AWQ is not supported on this GPU type.",
)
@pytest.mark.parametrize("qweight_rows", [128, 3584])
@pytest.mark.parametrize("qweight_cols", [16, 64, 448, 576])
@pytest.mark.parametrize("group_size", [64, 128])
def test_awq_dequantize(qweight_rows, qweight_cols, group_size):
    """The CUDA dequant kernel must match the PyTorch reference element-wise."""
    set_random_seed(0)
    qweight = torch.randint(
        0,
        torch.iinfo(torch.int32).max,
        (qweight_rows, qweight_cols),
        dtype=torch.int32,
        device="cuda",
    )
    scales = torch.rand(
        qweight_rows // group_size,
        qweight_cols * 8,
        dtype=torch.float16,
        device="cuda",
    )
    zeros = torch.randint(
        0,
        torch.iinfo(torch.int32).max,
        (qweight_rows // group_size, qweight_cols),
        dtype=torch.int32,
        device="cuda",
    )

    out = torch.ops._C.awq_dequantize(qweight, scales, zeros, 0, 0, 0)

    torch.testing.assert_close(
        out, awq_dequantize_torch(qweight, scales, zeros, group_size), atol=0, rtol=0
    )


@pytest.mark.skipif(
    not hasattr(torch.ops._C, "awq_dequantize"),
    reason="AWQ is not supported on this GPU type.",
)
@pytest.mark.parametrize(
    ("qweight_rows", "qweight_cols", "group_size", "scale_pad"),
    [
        (128, 16, 64, 8),
        (128, 16, 64, 2),
        (70, 11, 35, 6),
    ],
)
def test_awq_dequantize_strided_and_empty(
    qweight_rows: int, qweight_cols: int, group_size: int, scale_pad: int
) -> None:
    """Regression test for https://github.com/vllm-project/vllm/issues/70381."""
    set_random_seed(0)
    scale_rows = qweight_rows // group_size
    out_c = qweight_cols * 8

    qweight_full = torch.randint(
        0,
        torch.iinfo(torch.int32).max,
        (qweight_rows + 4, qweight_cols + 5),
        dtype=torch.int32,
        device="cuda",
    )
    scales_full = torch.rand(
        (scale_rows + 2, out_c + scale_pad),
        dtype=torch.float16,
        device="cuda",
    )
    zeros_full = torch.randint(
        0,
        torch.iinfo(torch.int32).max,
        (scale_rows + 2, qweight_cols + 3),
        dtype=torch.int32,
        device="cuda",
    )

    qweight = qweight_full[:qweight_rows, :qweight_cols]
    scales = scales_full[:scale_rows, :out_c]
    zeros = zeros_full[:scale_rows, :qweight_cols]

    out = torch.ops._C.awq_dequantize(qweight, scales, zeros, 0, 0, 0)
    expected = torch.ops._C.awq_dequantize(
        qweight.contiguous(), scales.contiguous(), zeros.contiguous(), 0, 0, 0
    )
    assert torch.equal(out, expected)
    torch.testing.assert_close(
        out,
        awq_dequantize_torch(
            qweight.contiguous(), scales.contiguous(), zeros.contiguous(), group_size
        ),
        atol=0,
        rtol=0,
    )

    empty_out = torch.ops._C.awq_dequantize(qweight[:0], scales[:0], zeros[:0], 0, 0, 0)
    assert empty_out.shape == (0, out_c)

    bad_qw = torch.empty(
        (qweight_rows, qweight_cols * 2), dtype=torch.int32, device="cuda"
    )[:, ::2]
    with pytest.raises(RuntimeError, match="contiguous along dim 1"):
        torch.ops._C.awq_dequantize(
            bad_qw,
            scales,
            zeros,
            0,
            0,
            0,
        )
