# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""ZAYA MegaMoE's padding mask must cover the canvas rows (MegaMoE dropped
the experts of canvas rows that read stale entries of the runner's mask)."""

import pytest
import torch

from vllm.models.zaya.nvidia.canvas import canvas_padding_mask

pytestmark = pytest.mark.cpu_test


def test_canvas_rows_are_not_padding():
    scheduled = torch.tensor([False, False, True, True])
    # A persistent buffer whose stale entries say "padding" everywhere
    buffer = torch.ones(16, dtype=torch.bool)

    mask = canvas_padding_mask(scheduled, buffer, 10)

    assert mask is not None
    assert mask.data_ptr() == buffer.data_ptr()  # graph replays see one address
    assert mask.tolist() == [False, False, True, True] + [False] * 6


def test_padding_mask_left_alone_when_it_covers_every_row():
    buffer = torch.ones(16, dtype=torch.bool)
    full = torch.tensor([False, True, False])
    assert canvas_padding_mask(full, buffer, 3) is full
    assert canvas_padding_mask(None, buffer, 3) is None
    assert buffer.all()
