# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the GPU structured-outputs grammar bitmask Triton kernel."""

import os
import subprocess
import sys

import pytest
import torch

from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON, triton
from vllm.utils.math_utils import cdiv

if HAS_TRITON:
    from vllm.v1.worker.gpu.structured_outputs import _apply_grammar_bitmask_kernel

DEVICE = current_platform.device_type


def _reference_apply_bitmask(
    logits: torch.Tensor,
    logits_indices: torch.Tensor,
    cu_num_logits: torch.Tensor,
    bitmask: torch.Tensor,
    mask_stride: int,
) -> torch.Tensor:
    out = logits.clone()
    vocab_size = out.shape[-1]
    for bitmask_idx, mapping_idx in enumerate(logits_indices.tolist()):
        req_idx = mapping_idx // mask_stride
        position_idx = mapping_idx % mask_stride
        start = int(cu_num_logits[req_idx].item())
        end = int(cu_num_logits[req_idx + 1].item())
        if position_idx >= (end - start):
            continue
        row = start + position_idx
        for tok in range(vocab_size):
            word = int(bitmask[bitmask_idx, tok // 32].item())
            if ((word >> (tok % 32)) & 1) == 0:
                out[row, tok] = -float("inf")
    return out


def _run_kernel(
    vocab_size: int,
    device: str,
) -> None:
    mask_stride = 3
    # req 0: 2 active logits (pos 2 inactive, would alias req 1 row if not skipped)
    # req 1: 1 active logit (unstructured - omitted from logits_indices)
    # req 2: 3 active logits
    cu_num_logits = torch.tensor([0, 2, 3, 6], dtype=torch.int32, device=device)
    logits_indices = torch.tensor(
        [
            0 * mask_stride + 0,
            0 * mask_stride + 1,
            0 * mask_stride + 2,  # inactive speculative position
            2 * mask_stride + 0,
            2 * mask_stride + 1,
            2 * mask_stride + 2,
        ],
        dtype=torch.int32,
        device=device,
    )
    num_masks = logits_indices.shape[0]
    num_words = cdiv(vocab_size, 32)
    torch.manual_seed(0)
    logits = torch.randn((6, vocab_size), dtype=torch.float32, device=device)

    bitmask = torch.zeros((num_masks, num_words), dtype=torch.int32, device=device)
    bitmask[:, 0] = 0x55555555
    # Exercise sign bit (1 << 31) in signed int32.
    bitmask[0, 0] = -2147483648  # only token 31 allowed in word 0
    if num_words > 1:
        bitmask[1, 1] = -1  # all allowed
        bitmask[2, :] = 0  # inactive row; must NOT mask req 1
        bitmask[3, -1] = 0x00000003
    if num_words > 2:
        bitmask[4, 2] = 0x000F000F
    if num_words > 256:
        # Exercise multi-block path (BLOCK_SIZE=8192 -> 256 int32 words).
        bitmask[5, 256] = 0x00000001

    expected = _reference_apply_bitmask(
        logits.cpu(),
        logits_indices.cpu(),
        cu_num_logits.cpu(),
        bitmask.cpu(),
        mask_stride,
    )

    grid = lambda meta: (num_masks, triton.cdiv(vocab_size, meta["BLOCK_SIZE"]))
    _apply_grammar_bitmask_kernel[grid](
        logits,
        logits.stride(0),
        logits_indices,
        cu_num_logits,
        bitmask,
        bitmask.stride(0),
        vocab_size,
        MASK_STRIDE=mask_stride,
    )

    torch.testing.assert_close(logits.cpu(), expected, atol=0, rtol=0)


@pytest.mark.skipif(not HAS_TRITON, reason="Triton not available")
@pytest.mark.parametrize("vocab_size", [100, 9000])
def test_apply_grammar_bitmask_kernel_matches_reference(vocab_size: int) -> None:
    """Kernel matches reference for inactive positions, sign bit, and multi-block."""
    _run_kernel(vocab_size, DEVICE)


@pytest.mark.skipif(not HAS_TRITON, reason="Triton not available")
def test_apply_grammar_bitmask_kernel_triton_interpret() -> None:
    """Kernel runs under TRITON_INTERPRET=1 without mask dtype promotion errors."""
    code = (
        "import torch\n"
        "from vllm.triton_utils import triton\n"
        "from vllm.utils.math_utils import cdiv\n"
        "from vllm.v1.worker.gpu.structured_outputs import (\n"
        "    _apply_grammar_bitmask_kernel,\n"
        ")\n"
        "vocab_size, mask_stride = 100, 2\n"
        "logits = torch.zeros((2, vocab_size), dtype=torch.float32)\n"
        "logits_indices = torch.tensor([0, 1], dtype=torch.int32)\n"
        "cu_num_logits = torch.tensor([0, 1], dtype=torch.int32)\n"
        "bitmask = torch.full((2, cdiv(vocab_size, 32)), 0x55555555, "
        "dtype=torch.int32)\n"
        "bitmask[0, 0] = -2147483648\n"
        "grid = lambda m: (2, triton.cdiv(vocab_size, m['BLOCK_SIZE']))\n"
        "_apply_grammar_bitmask_kernel[grid](\n"
        "    logits, logits.stride(0), logits_indices, cu_num_logits,\n"
        "    bitmask, bitmask.stride(0), vocab_size, MASK_STRIDE=mask_stride,\n"
        ")\n"
        "assert logits[0, 31].item() == 0.0\n"
        "assert logits[0, 0].item() == -float('inf')\n"
        "assert (logits[1] == 0.0).all()\n"
    )
    env = os.environ.copy()
    env["TRITON_INTERPRET"] = "1"
    result = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
