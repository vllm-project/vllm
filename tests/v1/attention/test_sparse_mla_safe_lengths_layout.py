# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.v1.attention.backends.mla.sparse_utils import (
    prepare_sparse_mla_safe_lengths,
)


def _column_major_rows(num_tokens: int, width: int) -> torch.Tensor:
    rows = torch.arange(1, num_tokens * width + 1, dtype=torch.int32).reshape(
        num_tokens, width
    )
    storage = rows.t().contiguous().reshape(-1)
    view = torch.as_strided(storage, (num_tokens, width), (1, num_tokens))
    assert torch.equal(view, rows)
    return view


def test_rejects_column_major_physical_indices():
    num_tokens, width = 8, 4
    physical_indices = _column_major_rows(num_tokens, width)
    valid_counts = torch.zeros(num_tokens, dtype=torch.int32)
    with pytest.raises(AssertionError, match="rows overlap"):
        prepare_sparse_mla_safe_lengths(physical_indices, valid_counts)


def test_rejects_2d_valid_counts():
    physical_indices = torch.zeros((8, 4), dtype=torch.int32)
    valid_counts = torch.ones((8, 1), dtype=torch.int32)
    with pytest.raises(AssertionError, match="valid_counts must be 1D"):
        prepare_sparse_mla_safe_lengths(physical_indices, valid_counts)


def test_rejects_row_count_mismatch():
    physical_indices = torch.zeros((4, 8), dtype=torch.int32)
    valid_counts = torch.ones(8, dtype=torch.int32)
    with pytest.raises(AssertionError, match="one row per token"):
        prepare_sparse_mla_safe_lengths(physical_indices, valid_counts)
