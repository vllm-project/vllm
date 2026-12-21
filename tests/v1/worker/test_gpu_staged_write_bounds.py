# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounds checks for StagedWriteTensor staging on the MRV2 GPU worker."""

import pytest
import torch

from vllm.platforms import current_platform

pytest.importorskip("triton")
if not current_platform.is_cuda_alike():
    pytest.skip("CUDA required for staged write tests", allow_module_level=True)

from vllm.v1.worker.gpu.buffer_utils import StagedWriteTensor

DEVICE = current_platform.device_type
NUM_ROWS = 3
ROW_WIDTH = 8


def _make(shape=(NUM_ROWS, ROW_WIDTH)):
    return StagedWriteTensor(shape, torch.int32, DEVICE)


def test_stage_write_accepts_in_row_write():
    staged = _make()
    staged.stage_write(1, 2, [9, 9, 9])
    staged.apply_write()
    assert staged.gpu[1, 2:5].tolist() == [9, 9, 9]
    assert not staged.gpu[0].any()
    assert not staged.gpu[2].any()


def test_stage_write_accepts_last_column():
    staged = _make()
    staged.stage_write(2, 4, [10, 11, 12, 13])
    staged.apply_write()
    assert staged.gpu[2, 4:8].tolist() == [10, 11, 12, 13]
    assert not staged.gpu[:2].any()


def test_stage_write_rejects_out_of_range_row():
    staged = _make()
    with pytest.raises(AssertionError):
        staged.stage_write(NUM_ROWS, 0, [1])
    with pytest.raises(AssertionError):
        staged.stage_write_elem(NUM_ROWS, 1)


def test_stage_write_rejects_row_spill():
    staged = _make()
    with pytest.raises(AssertionError):
        staged.stage_write(2, 4, list(range(10, 18)))
    with pytest.raises(AssertionError):
        staged.stage_write(1, ROW_WIDTH, [1])


def test_stage_write_one_dimensional_bounds():
    staged = _make(NUM_ROWS)
    with pytest.raises(AssertionError):
        staged.stage_write_elem(NUM_ROWS, 1)
    with pytest.raises(AssertionError):
        staged.stage_write(1, 0, [1, 2])
    staged.stage_write_elem(NUM_ROWS - 1, 5)
    staged.apply_write()
    assert staged.gpu.tolist() == [0, 0, 5]
