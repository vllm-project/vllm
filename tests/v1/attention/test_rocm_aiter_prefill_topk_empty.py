# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Host-dispatch guards for _localize_aiter_prefill_topk with empty inputs."""

import pytest
import torch

from vllm.v1.attention.ops import rocm_aiter_mla_sparse as sparse_mod


class _RecordingLauncher:
    """Stand-in for the Triton kernel: rejects empty tensors and zero grids."""

    def __init__(self):
        self.calls = []

    def __getitem__(self, grid):
        def launch(indices, row_starts, indices_stride, num_topk, **kwargs):
            assert indices.numel() > 0, "empty indices reached kernel launch"
            assert row_starts.numel() >= indices.shape[0], (
                "row_starts shorter than indices rows reached kernel launch"
            )
            assert all(int(dim) > 0 for dim in grid), f"zero-sized grid: {grid}"
            row_start = row_starts[: indices.shape[0]]
            localized = torch.where(indices < 0, indices, indices - row_start[:, None])
            indices.copy_(localized)
            self.calls.append(
                {
                    "grid": grid,
                    "indices_stride": indices_stride,
                    "num_topk": num_topk,
                    "block_size": kwargs["BLOCK_SIZE"],
                }
            )

        return launch


@pytest.fixture
def launcher(monkeypatch):
    guard = _RecordingLauncher()
    monkeypatch.setattr(sparse_mod, "_localize_aiter_prefill_topk_kernel", guard)
    return guard


@pytest.mark.parametrize("shape", [(0, 4), (2, 0), (0, 0)])
def test_empty_indices_skip_launch(launcher, shape):
    indices = torch.empty(shape, dtype=torch.int32)
    row_starts = torch.zeros((shape[0],), dtype=torch.int32)
    sparse_mod._localize_aiter_prefill_topk(indices, row_starts)
    assert launcher.calls == []


def test_empty_row_starts_skips_launch(launcher):
    indices = torch.tensor([[10, 20, -1], [30, 40, 50]], dtype=torch.int32)
    before = indices.clone()
    row_starts = torch.empty((0,), dtype=torch.int32)
    sparse_mod._localize_aiter_prefill_topk(indices, row_starts)
    assert launcher.calls == []
    assert torch.equal(indices, before)


def test_short_row_starts_skips_launch(launcher):
    indices = torch.tensor([[10, 20], [30, 40]], dtype=torch.int32)
    row_starts = torch.tensor([10], dtype=torch.int32)
    sparse_mod._localize_aiter_prefill_topk(indices, row_starts)
    assert launcher.calls == []


def test_non_empty_inputs_launch_and_localize(launcher):
    indices = torch.tensor([[10, 20, -1], [30, 40, 50]], dtype=torch.int32)
    row_starts = torch.tensor([10, 25], dtype=torch.int32)
    sparse_mod._localize_aiter_prefill_topk(indices, row_starts)
    assert launcher.calls == [
        {
            "grid": (2, 1),
            "indices_stride": 3,
            "num_topk": 3,
            "block_size": 256,
        }
    ]
    assert indices.tolist() == [[0, 10, -1], [5, 15, 25]]


def test_strided_indices_keep_row_stride(launcher):
    backing = torch.tensor(
        [[10, -99, 20, -99, -1, -99], [40, -99, 50, -99, 60, -99]],
        dtype=torch.int32,
    )
    indices = backing[:, ::2]
    row_starts = torch.tensor([5, 30], dtype=torch.int32)
    sparse_mod._localize_aiter_prefill_topk(indices, row_starts)
    assert launcher.calls[0]["indices_stride"] == 6
    assert indices.tolist() == [[5, 15, -1], [10, 20, 30]]
    assert torch.equal(
        backing[:, 1::2], torch.full((2, 3), -99, dtype=torch.int32)
    )
