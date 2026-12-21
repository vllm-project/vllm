# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""pad_trailing_draft_slots must keep its write range inside the slot rows.

The kernel receives last_token_indices and query_start_loc directly. A negative
last token index makes the range start before a row, and an oversized query end
sweeps stores past the row and past the end of slot_mappings.
"""

import os

import pytest
import torch
from vllm.platforms import current_platform

pytest.importorskip("triton")
if not current_platform.is_cuda_alike() and os.environ.get("TRITON_INTERPRET") != "1":
    pytest.skip(
        "requires CUDA-like device or TRITON_INTERPRET=1", allow_module_level=True
    )

from vllm.v1.attention.backends.utils import PAD_SLOT_ID  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.speculator import (  # noqa: E402
    pad_trailing_draft_slots,
)

NUM_GROUPS = 2
ROW_WIDTH = 16
SENTINEL = 7


def _device() -> torch.device:
    if os.environ.get("TRITON_INTERPRET") == "1":
        return torch.device("cpu")
    return torch.device(current_platform.device_type)


def _reference(
    slot: torch.Tensor,
    qsl: torch.Tensor,
    lti: torch.Tensor,
    num_reqs: int,
) -> torch.Tensor:
    expected = slot.clone()
    for req in range(num_reqs):
        start = int(lti[req].item()) + 1
        end = int(qsl[req + 1].item())
        start = min(max(start, 0), ROW_WIDTH)
        end = min(max(end, 0), ROW_WIDTH)
        if start < end:
            expected[:, start:end] = PAD_SLOT_ID
    return expected


def test_pad_trailing_draft_slots_valid_range() -> None:
    device = _device()
    qsl = torch.tensor([0, 6, 12], dtype=torch.int32, device=device)
    lti = torch.tensor([3, 5], dtype=torch.int64, device=device)
    slot = torch.zeros((NUM_GROUPS, ROW_WIDTH), dtype=torch.int32, device=device)
    expected = _reference(slot, qsl, lti, 2)
    pad_trailing_draft_slots(slot, qsl, lti, 2)
    torch.testing.assert_close(slot, expected, rtol=0, atol=0)


def test_pad_trailing_draft_slots_clamps_end_to_row_width() -> None:
    device = _device()
    tail = 64
    buf = torch.zeros(
        (NUM_GROUPS * ROW_WIDTH + tail,), dtype=torch.int32, device=device
    )
    buf[NUM_GROUPS * ROW_WIDTH :] = SENTINEL
    slot = buf[: NUM_GROUPS * ROW_WIDTH].view(NUM_GROUPS, ROW_WIDTH)
    qsl = torch.tensor([0, 6, 64], dtype=torch.int32, device=device)
    lti = torch.tensor([3, 5], dtype=torch.int64, device=device)
    expected = _reference(slot, qsl, lti, 2)
    pad_trailing_draft_slots(slot, qsl, lti, 2)
    assert bool((buf[NUM_GROUPS * ROW_WIDTH :] == SENTINEL).all())
    torch.testing.assert_close(slot, expected, rtol=0, atol=0)


def test_pad_trailing_draft_slots_clamps_negative_start() -> None:
    device = _device()
    front = 16
    tail = 64
    buf = torch.zeros(
        (front + NUM_GROUPS * ROW_WIDTH + tail,), dtype=torch.int32, device=device
    )
    buf[:front] = SENTINEL
    buf[front + NUM_GROUPS * ROW_WIDTH :] = SENTINEL
    slot = buf[front : front + NUM_GROUPS * ROW_WIDTH].view(NUM_GROUPS, ROW_WIDTH)
    qsl = torch.tensor([0, 6, 12], dtype=torch.int32, device=device)
    lti = torch.tensor([-5, 5], dtype=torch.int64, device=device)
    expected = _reference(slot, qsl, lti, 2)
    pad_trailing_draft_slots(slot, qsl, lti, 2)
    assert bool((buf[:front] == SENTINEL).all())
    assert bool((buf[front + NUM_GROUPS * ROW_WIDTH :] == SENTINEL).all())
    torch.testing.assert_close(slot, expected, rtol=0, atol=0)
