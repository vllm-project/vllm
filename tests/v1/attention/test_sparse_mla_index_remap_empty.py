# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-side empty-input guard tests for the sparse MLA index remap."""

import pytest
import torch

from vllm.v1.attention.backends.mla import sparse_utils

BLOCK_SIZE = 64
NUM_TOPK = 128


class _RecordingLauncher:
    """Stand-in for the Triton kernel: rejects empty tensors and zero grids."""

    def __init__(self):
        self.calls = []

    def __call__(
        self,
        req_id,
        block_table,
        token_indices,
        out,
        valid_counts,
        prefill_request_ids,
        prefill_starts,
        idx_mapping,
        **kwargs,
    ):
        tensors = {
            "req_id": req_id,
            "block_table": block_table,
            "token_indices": token_indices,
            "out": out,
            "valid_counts": valid_counts,
            "prefill_request_ids": prefill_request_ids,
            "prefill_starts": prefill_starts,
            "idx_mapping": idx_mapping,
        }
        empty = [
            name for name, t in tensors.items() if t is not None and t.numel() == 0
        ]
        assert not empty, f"empty tensor argument reached kernel launch: {empty}"
        grid = (
            req_id.shape[0],
            kwargs["NUM_TOPK_TOKENS"] // kwargs["BLOCK_N"],
        )
        assert grid[0] > 0 and grid[1] > 0, f"kernel launched with zero grid: {grid}"
        self.calls.append(
            {
                "grid": grid,
                "has_prefill": kwargs["HAS_PREFILL_WORKSPACE"],
                "has_idx_mapping": kwargs["HAS_IDX_MAPPING"],
                "out_data_ptr": out.data_ptr(),
                "valid_counts_data_ptr": (
                    None if valid_counts is None else valid_counts.data_ptr()
                ),
            }
        )


@pytest.fixture
def launcher(monkeypatch):
    guard = _RecordingLauncher()
    monkeypatch.setattr(
        sparse_utils, "_CONVERT_REQ_INDEX_TO_GLOBAL_INDEX_KERNEL", guard
    )
    return guard


def _base_inputs():
    block_table = torch.arange(8, dtype=torch.int32).view(2, 4) + 1
    req_id = torch.tensor([0], dtype=torch.int32)
    token_indices = torch.arange(NUM_TOPK, dtype=torch.int32).view(1, NUM_TOPK)
    return req_id, block_table, token_indices


@pytest.mark.parametrize(
    "variant",
    [
        "empty_tokens",
        "empty_block_table_rows",
        "empty_block_table_cols",
        "empty_idx_mapping",
        "empty_prefill_request_ids",
        "empty_prefill_starts",
        "zero_topk",
    ],
)
def test_empty_inputs_skip_launch_and_emit_invalid(launcher, variant):
    req_id, block_table, token_indices = _base_inputs()
    kwargs = {}
    num_topk = NUM_TOPK
    out_shape = (1, NUM_TOPK)
    counts_shape = (1,)
    if variant == "empty_tokens":
        req_id = torch.empty((0,), dtype=torch.int32)
        token_indices = torch.empty((0, NUM_TOPK), dtype=torch.int32)
        out_shape = (0, NUM_TOPK)
        counts_shape = (0,)
    elif variant == "empty_block_table_rows":
        block_table = torch.empty((0, 4), dtype=torch.int32)
    elif variant == "empty_block_table_cols":
        block_table = torch.empty((2, 0), dtype=torch.int32)
    elif variant == "empty_idx_mapping":
        kwargs["idx_mapping"] = torch.empty((0,), dtype=torch.int32)
    elif variant == "empty_prefill_request_ids":
        kwargs.update(
            HAS_PREFILL_WORKSPACE=True,
            prefill_workspace_request_ids=torch.empty((0,), dtype=torch.int32),
            prefill_workspace_starts=torch.zeros((1,), dtype=torch.int32),
            prefill_workspace_rank_stride=1,
        )
    elif variant == "empty_prefill_starts":
        kwargs.update(
            HAS_PREFILL_WORKSPACE=True,
            prefill_workspace_request_ids=torch.tensor([0], dtype=torch.int32),
            prefill_workspace_starts=torch.empty((0,), dtype=torch.int32),
            prefill_workspace_rank_stride=1,
        )
    elif variant == "zero_topk":
        req_id = torch.tensor([0, 1], dtype=torch.int32)
        token_indices = torch.empty((2, 0), dtype=torch.int32)
        out_shape = (2, 0)
        counts_shape = (2,)
        num_topk = 0

    out, valid_counts = sparse_utils.triton_convert_req_index_to_global_index(
        req_id,
        block_table,
        token_indices,
        BLOCK_SIZE=BLOCK_SIZE,
        NUM_TOPK_TOKENS=num_topk,
        return_valid_counts=True,
        **kwargs,
    )

    assert launcher.calls == []
    assert out.shape == out_shape
    assert valid_counts.shape == counts_shape
    assert (out == -1).all()
    assert (valid_counts == 0).all()


def test_empty_inputs_overwrite_preallocated_buffers(launcher):
    req_id, _, token_indices = _base_inputs()
    block_table = torch.empty((0, 4), dtype=torch.int32)
    out = torch.full((1, NUM_TOPK), 7, dtype=torch.int32)
    valid_counts = torch.full((1,), 7, dtype=torch.int32)

    result = sparse_utils.triton_convert_req_index_to_global_index(
        req_id,
        block_table,
        token_indices,
        BLOCK_SIZE=BLOCK_SIZE,
        NUM_TOPK_TOKENS=NUM_TOPK,
        return_valid_counts=True,
        out=out,
        valid_counts_out=valid_counts,
    )

    assert launcher.calls == []
    assert result[0] is out and result[1] is valid_counts
    assert (out == -1).all()
    assert (valid_counts == 0).all()


def test_dcp_filter_empty_inputs_skip_launch(launcher):
    req_id, _, token_indices = _base_inputs()
    out, valid_counts = sparse_utils.triton_filter_and_convert_dcp_index(
        req_id,
        torch.empty((0, 4), dtype=torch.int32),
        token_indices,
        dcp_size=2,
        dcp_rank=0,
        BLOCK_SIZE=BLOCK_SIZE,
        NUM_TOPK_TOKENS=NUM_TOPK,
        return_valid_counts=True,
    )

    assert launcher.calls == []
    assert out.shape == (1, NUM_TOPK)
    assert (out == -1).all()
    assert valid_counts.shape == (1,)
    assert (valid_counts == 0).all()


def test_non_empty_inputs_launch_kernel(launcher):
    req_id, block_table, token_indices = _base_inputs()
    out = sparse_utils.triton_convert_req_index_to_global_index(
        req_id,
        block_table,
        token_indices,
        BLOCK_SIZE=BLOCK_SIZE,
        NUM_TOPK_TOKENS=NUM_TOPK,
    )

    assert out.shape == (1, NUM_TOPK)
    assert launcher.calls == [
        {
            "grid": (1, 1),
            "has_prefill": False,
            "has_idx_mapping": False,
            "out_data_ptr": out.data_ptr(),
            "valid_counts_data_ptr": None,
        }
    ]
