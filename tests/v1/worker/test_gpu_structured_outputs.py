# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import replace

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform

pytest.importorskip("triton")
if not (current_platform.is_cuda_alike() or current_platform.is_xpu()):
    pytest.skip(
        "CUDA/XPU required for Model Runner V2 grammar bitmask kernel tests",
        allow_module_level=True,
    )

from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.structured_outputs import StructuredOutputsWorker

DEVICE = torch.device(current_platform.device_type)
VOCAB_SIZE = 96
MASK_STRIDE = 2


def _batch(req_ids: list[str], cu_num_logits: torch.Tensor) -> InputBatch:
    buffers = InputBuffers(len(req_ids), len(req_ids), DEVICE)
    batch = InputBatch.make_dummy(len(req_ids), len(req_ids), buffers)
    return replace(batch, req_ids=list(req_ids), cu_num_logits=cu_num_logits)


def _all_ban_bitmask(num_rows: int) -> np.ndarray:
    return np.zeros((num_rows, VOCAB_SIZE // 32), dtype=np.int32)


def test_apply_grammar_bitmask_drops_out_of_range_logits_rows():
    """Mapping entries whose cu_num_logits range points past the logits rows
    must not write outside the logits tensor."""
    req_ids = [f"req-{i}" for i in range(6)]
    # Same controlled layout as the issue reproducer: requests 4 and 5 decode
    # to logits rows 4..5 and 12..13, outside the 4-row logits tensor.
    cu = torch.tensor([0, 2, 4, 6, 4, 12, 20], dtype=torch.int32, device=DEVICE)
    batch = _batch(req_ids, cu)

    buf = torch.full((20, VOCAB_SIZE), 7.0, device=DEVICE, dtype=torch.float32)
    logits = buf[:4]
    g = torch.Generator(device=DEVICE).manual_seed(0)
    logits.normal_(0.0, 1.0, generator=g)
    logits_before = logits.clone()
    sentinel_before = buf[4:].clone()

    worker = StructuredOutputsWorker(VOCAB_SIZE, MASK_STRIDE)
    worker.apply_grammar_bitmask(
        logits,
        batch,
        [req_ids[4], req_ids[5]],
        _all_ban_bitmask(2 * MASK_STRIDE),
    )

    torch.testing.assert_close(logits, logits_before)
    torch.testing.assert_close(buf[4:], sentinel_before)


def test_apply_grammar_bitmask_ignores_mapping_past_cu_num_logits():
    """Mapping entries that index past cu_num_logits must be ignored rather
    than reading cu_num_logits out of bounds."""
    req_ids = ["req-0", "req-1", "req-2"]
    cu_buf = torch.tensor([0, 2, 8, 12], dtype=torch.int32, device=DEVICE)
    cu = cu_buf[:2]  # view with one valid request; entries past it are sentinel values
    batch = _batch(req_ids, cu)

    buf = torch.full((14, VOCAB_SIZE), 7.0, device=DEVICE, dtype=torch.float32)
    logits = buf[:4]
    g = torch.Generator(device=DEVICE).manual_seed(0)
    logits.normal_(0.0, 1.0, generator=g)
    buf_before = buf.clone()

    worker = StructuredOutputsWorker(VOCAB_SIZE, MASK_STRIDE)
    worker.apply_grammar_bitmask(
        logits, batch, [req_ids[2]], _all_ban_bitmask(MASK_STRIDE)
    )

    torch.testing.assert_close(buf, buf_before)


@pytest.mark.parametrize(
    ("cu_values", "expected_rows"),
    [
        ([0, 2, 4], [0, 1, 2, 3]),
        ([0, 1, 4], [0, 1, 2]),
    ],
)
def test_apply_grammar_bitmask_masks_active_positions(
    cu_values: list[int], expected_rows: list[int]
):
    """In-range mappings still mask each active (request, position) row, and
    positions trimmed from cu_num_logits remain untouched."""
    req_ids = ["req-0", "req-1"]
    cu = torch.tensor(cu_values, dtype=torch.int32, device=DEVICE)
    batch = _batch(req_ids, cu)

    buf = torch.full((8, VOCAB_SIZE), 7.0, device=DEVICE, dtype=torch.float32)
    logits = buf[:4].fill_(1.0)

    worker = StructuredOutputsWorker(VOCAB_SIZE, MASK_STRIDE)
    worker.apply_grammar_bitmask(
        logits, batch, req_ids, _all_ban_bitmask(2 * MASK_STRIDE)
    )

    masked_rows = [r for r in range(4) if torch.isneginf(logits[r]).all()]
    assert masked_rows == expected_rows
    for row in set(range(4)) - set(expected_rows):
        assert torch.all(logits[row] == 1.0)
    assert torch.all(buf[4:] == 7.0)
