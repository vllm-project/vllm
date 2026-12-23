# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Compare the dense FP8 MQA logits Triton kernel with the PyTorch fallback."""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.torch_utils import set_random_seed


def _uses_dense_fp8_mqa_logits_triton() -> bool:
    if not current_platform.is_rocm() or not torch.cuda.is_available():
        return False
    from vllm.platforms.rocm import on_rdna4

    return bool(on_rdna4())


pytestmark = pytest.mark.skipif(
    not _uses_dense_fp8_mqa_logits_triton(),
    reason="dense fp8_mqa_logits_triton is used on RDNA4 ROCm GPUs",
)


def _bounds(num_rows: int, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    ks = [0, 3, 128, 5, 0, seq_len - 2, seq_len, 10, 50, 0, 1, 2, 3, 4, 5, 6, 7]
    ke = [
        1,
        129,
        seq_len,
        5,
        seq_len,
        seq_len,
        seq_len,
        10,
        60,
        seq_len,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
    ]
    ks = [min(k, seq_len) for k in ks[:num_rows]]
    ke = [min(k, seq_len) for k in ke[:num_rows]]
    return (
        torch.tensor(ks, dtype=torch.int32, device="cuda"),
        torch.tensor(ke, dtype=torch.int32, device="cuda"),
    )


@pytest.mark.parametrize("num_rows", [1, 7, 17])
@pytest.mark.parametrize("num_heads", [4, 16])
@pytest.mark.parametrize("column_scales", [False, True], ids=["vector", "column"])
@torch.inference_mode()
def test_dense_fp8_mqa_logits_triton_matches_torch(
    num_rows: int, num_heads: int, column_scales: bool
) -> None:
    from vllm.v1.attention.ops import rocm_aiter_mla_sparse as mod

    set_random_seed(42)
    seq_len = 259
    head_size = 128
    dtype = current_platform.fp8_dtype()
    q = torch.randn(num_rows, num_heads, head_size, device="cuda").to(dtype)
    k = torch.randn(seq_len, head_size, device="cuda").to(dtype)
    scales = torch.linspace(0.25, 1.25, seq_len, device="cuda")
    if column_scales:
        scales = scales[:, None]
    weights = torch.rand(num_rows, num_heads, device="cuda") / num_heads
    starts, ends = _bounds(num_rows, seq_len)

    actual = mod.fp8_mqa_logits_triton(q, (k, scales), weights, starts, ends)
    expected = mod.fp8_mqa_logits_torch(q, (k, scales), weights, starts, ends)

    assert actual.shape == expected.shape == (num_rows, seq_len)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2)

    positions = torch.arange(seq_len, device="cuda")[None, :]
    masked = ~((positions >= starts[:, None]) & (positions < ends[:, None]))
    assert torch.isneginf(actual[masked]).all()
