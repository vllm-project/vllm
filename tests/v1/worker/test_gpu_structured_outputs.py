# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform

pytest.importorskip("triton")
if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
    pytest.skip("requires CUDA, ROCm, or XPU", allow_module_level=True)

from vllm.triton_utils import triton
from vllm.utils.math_utils import cdiv
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.structured_outputs import (
    StructuredOutputsWorker,
    _apply_grammar_bitmask_kernel,
)

DEVICE = torch.device(current_platform.device_type)


def _make_input_batch(num_reqs: int, num_tokens: int) -> InputBatch:
    buffers = InputBuffers(num_reqs, num_tokens, DEVICE)
    return InputBatch.make_dummy(num_reqs, num_tokens, buffers)


def _pack_bitmask(allowed: torch.Tensor) -> np.ndarray:
    return np.packbits(allowed.numpy(), axis=-1, bitorder="little").view(np.int32)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("vocab_size", [70, 8192, 50257, 248320])
def test_grammar_bitmask_matches_reference(dtype: torch.dtype, vocab_size: int) -> None:
    generator = torch.Generator().manual_seed(0)
    padded_bits = cdiv(vocab_size, 32) * 32
    allowed = torch.zeros((7, padded_bits), dtype=torch.bool)
    allowed[0] = True  # All-allowed with high padding bits set.
    allowed[1, :vocab_size] = True  # All-allowed with high padding bits clear.
    # Row 2 is all-masked with high padding bits clear.
    allowed[3, vocab_size:] = True  # All-masked with high padding bits set.
    allowed[4, [0, 1, 2, 9, vocab_size - 2]] = True  # Sparse grammar.
    allowed[5, [0, 31, 32, vocab_size - 1]] = True
    allowed[6] = torch.rand(padded_bits, generator=generator) < 0.5

    # Keep row stride 16-element aligned with guard columns to cover vectorized stores.
    row_stride = cdiv(vocab_size, 16) * 16 + 16
    storage = torch.randn((len(allowed), row_stride), generator=generator).to(
        device=DEVICE, dtype=dtype
    )
    special = torch.tensor([float("nan"), float("inf"), -float("inf")])
    storage[:, :6] = special.repeat(2).to(device=DEVICE, dtype=dtype)
    expected = storage.clone()
    expected[:, :vocab_size].masked_fill_(
        ~allowed[:, :vocab_size].to(DEVICE), -float("inf")
    )

    batch = _make_input_batch(len(allowed), len(allowed))
    worker = StructuredOutputsWorker(vocab_size, mask_stride=1)
    worker.apply_grammar_bitmask(
        storage[:, :vocab_size], batch, batch.req_ids, _pack_bitmask(allowed)
    )

    assert torch.equal(storage.view(torch.uint8), expected.view(torch.uint8))


def test_grammar_bitmask_skips_inactive_and_unmapped_logits() -> None:
    vocab_size = 70
    batch = _make_input_batch(num_reqs=7, num_tokens=19)
    # Device offsets reflect trimming to 0, 1, 1, 2, 1, 4, and 1 logits.
    batch.cu_num_logits_np = np.array([0, 4, 8, 9, 13, 14, 18, 19], dtype=np.int32)
    batch.cu_num_logits.copy_(torch.tensor([0, 0, 1, 2, 4, 5, 9, 10]))
    grammar_req_ids = [batch.req_ids[i] for i in [5, 3, 1, 0]]
    mask_stride = 4
    allowed = torch.zeros(
        (len(grammar_req_ids) * mask_stride, cdiv(vocab_size, 32) * 32),
        dtype=torch.bool,
    )
    # Active rows cover all-masked (0), all-allowed (1), and mixed rows (2, 3, 4, 5, 8).
    mask_rows = [0, 1, 2, 3, 4, 5, 8]
    allowed[1] = True
    for row in [2, 3, 4, 5, 8]:
        allowed[row, row] = True

    storage = torch.arange(10 * 80, device=DEVICE, dtype=torch.float32).reshape(10, 80)
    logits = storage[:, 1 : vocab_size + 1]
    expected = storage.clone()
    logit_rows = [5, 6, 7, 8, 2, 3, 0]
    expected[logit_rows, 1 : vocab_size + 1] = logits[logit_rows].masked_fill(
        ~allowed[mask_rows, :vocab_size].to(DEVICE), -float("inf")
    )

    worker = StructuredOutputsWorker(vocab_size, mask_stride)
    worker.apply_grammar_bitmask(logits, batch, grammar_req_ids, _pack_bitmask(allowed))

    assert torch.equal(storage, expected)


@pytest.mark.parametrize("block_size", [1024, 8192])
def test_grammar_bitmask_kernel_stride_bounds(block_size: int) -> None:
    vocab_size = 70
    cu_num_logits = torch.arange(4, dtype=torch.int32, device=DEVICE)
    logits_indices = torch.arange(3, dtype=torch.int32, device=DEVICE)
    grid = (3, triton.cdiv(vocab_size, block_size))

    # Oversized bitmask stride: extra sentinel words past vocab_words must be ignored.
    oversized_bitmask = torch.tensor(
        [
            [-1, -1, -1, 0, 0x12345678],
            [0, 0, 0, -1, 0x12345678],
            [1, 0, 0, 0x55555555, -1],
        ],
        dtype=torch.int32,
        device=DEVICE,
    )
    logits = torch.arange(3 * 80, device=DEVICE, dtype=torch.float32).reshape(3, 80)
    expected = logits.clone()
    expected[1, :vocab_size] = -float("inf")
    expected[2, 1:vocab_size] = -float("inf")
    _apply_grammar_bitmask_kernel.fn[grid](
        logits,
        logits.stride(0),
        logits_indices,
        cu_num_logits,
        oversized_bitmask,
        oversized_bitmask.stride(0),
        vocab_size,
        MASK_STRIDE=1,
        BLOCK_SIZE=block_size,
    )
    assert torch.equal(logits, expected)

    # Short bitmask stride: tokens past bitmask_stride * 32 stay untouched.
    short_bitmask = torch.tensor(
        [[0, 0], [1, 0], [-1, -1]], dtype=torch.int32, device=DEVICE
    )
    logits = torch.arange(3 * 80, device=DEVICE, dtype=torch.float32).reshape(3, 80)
    expected = logits.clone()
    expected[0, :64] = -float("inf")
    expected[1, 1:64] = -float("inf")
    _apply_grammar_bitmask_kernel.fn[grid](
        logits,
        logits.stride(0),
        logits_indices,
        cu_num_logits,
        short_bitmask,
        short_bitmask.stride(0),
        vocab_size,
        MASK_STRIDE=1,
        BLOCK_SIZE=block_size,
    )
    assert torch.equal(logits, expected)
