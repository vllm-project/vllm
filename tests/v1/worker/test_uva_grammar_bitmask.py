# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for UVA-backed grammar bitmask reads in StructuredOutputsWorker."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.utils.platform_utils import is_uva_available
from vllm.v1.worker.gpu.structured_outputs import StructuredOutputsWorker

pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda_alike() and is_uva_available()),
    reason="Requires CUDA-alike device with UVA support",
)


@pytest.mark.parametrize(
    "num_reqs,mask_stride,vocab_size",
    [
        (4, 1, 1024),
        (6, 4, 128256),
        (3, 4, 32003),  # non-multiple of 32 vocab size
    ],
)
def test_uva_grammar_bitmask_matches_h2d_fallback(
    num_reqs: int, mask_stride: int, vocab_size: int
):
    device = torch.device("cuda")
    rng = np.random.default_rng(42 + num_reqs * 17 + mask_stride)
    # Mix variable cu_num_logits per request (adaptive verification trimming).
    req_logits = rng.integers(1, mask_stride + 1, size=num_reqs, dtype=np.int32)
    cu_num_logits = torch.zeros(num_reqs + 1, dtype=torch.int32, device=device)
    cu_num_logits[1:] = torch.cumsum(
        torch.tensor(req_logits, dtype=torch.int32, device=device), dim=0
    )
    total_logits = int(cu_num_logits[-1].item())
    req_ids = [f"r{i}" for i in range(num_reqs)]
    grammar_req_ids = [req_ids[i] for i in range(0, num_reqs, 2)]
    num_masks = len(grammar_req_ids) * mask_stride
    bitmask_cols = cdiv(vocab_size, 32)
    bitmask = rng.integers(
        -(2**31), 2**31 - 1, size=(num_masks, bitmask_cols), dtype=np.int32
    )
    input_batch = SimpleNamespace(req_ids=req_ids, cu_num_logits=cu_num_logits)

    base_logits = torch.randn(
        (total_logits, vocab_size), dtype=torch.float32, device=device
    )
    uva_logits = base_logits.clone()
    h2d_logits = base_logits.clone()

    uva_worker = StructuredOutputsWorker(
        max_num_logits=num_reqs * mask_stride,
        vocab_size=vocab_size,
        device=device,
        mask_stride=mask_stride,
        num_uva_slots=2,
    )
    assert uva_worker._use_uva
    # Lazy allocation: zero UVA slots and zero GPU H2D buffers before first use.
    assert len(uva_worker._uva_slots) == 0
    assert uva_worker.grammar_bitmask is None
    assert uva_worker.copy_stream is None

    uva_worker.apply_grammar_bitmask(uva_logits, input_batch, grammar_req_ids, bitmask)
    assert len(uva_worker._uva_slots) == 2
    assert uva_worker.copy_stream is None

    h2d_worker = StructuredOutputsWorker(
        max_num_logits=num_reqs * mask_stride,
        vocab_size=vocab_size,
        device=device,
        mask_stride=mask_stride,
    )
    h2d_worker._use_uva = False
    h2d_worker.apply_grammar_bitmask(h2d_logits, input_batch, grammar_req_ids, bitmask)

    torch.accelerator.synchronize()
    assert torch.equal(uva_logits, h2d_logits)


def test_uva_grammar_bitmask_ring_stress_no_overwrite():
    """Back-to-back bitmask applications across ring wrap-around with busy GPU
    work before each call must never observe overwritten host bitmasks."""
    device = torch.device("cuda")
    vocab_size = 16384
    mask_stride = 2
    num_reqs = 4
    bitmask_cols = cdiv(vocab_size, 32)
    cu_num_logits = torch.arange(
        0, (num_reqs + 1) * mask_stride, mask_stride, dtype=torch.int32, device=device
    )
    req_ids = [f"r{i}" for i in range(num_reqs)]
    input_batch = SimpleNamespace(req_ids=req_ids, cu_num_logits=cu_num_logits)

    worker = StructuredOutputsWorker(
        max_num_logits=num_reqs * mask_stride,
        vocab_size=vocab_size,
        device=device,
        mask_stride=mask_stride,
        num_uva_slots=2,
    )
    a = torch.randn((512, 512), device=device, dtype=torch.float16)
    b = torch.randn((512, 512), device=device, dtype=torch.float16)

    outputs: list[tuple[torch.Tensor, int]] = []
    for step in range(24):
        _ = a @ b
        # Allow ONLY token `allowed_tok` in every row; mask all others to -inf.
        allowed_tok = (step * 137) % vocab_size
        bitmask = np.zeros((num_reqs * mask_stride, bitmask_cols), dtype=np.int32)
        bitmask[:, allowed_tok // 32] = np.uint32(1 << (allowed_tok % 32)).view(
            np.int32
        )
        logits = torch.ones(
            (num_reqs * mask_stride, vocab_size), dtype=torch.float32, device=device
        )
        worker.apply_grammar_bitmask(logits, input_batch, req_ids, bitmask)
        outputs.append((logits, allowed_tok))

    torch.accelerator.synchronize()
    for logits, allowed_tok in outputs:
        assert torch.all(logits[:, allowed_tok] == 1.0)
        unmasked_count = torch.isfinite(logits).sum(dim=-1)
        assert torch.all(unmasked_count == 1)
