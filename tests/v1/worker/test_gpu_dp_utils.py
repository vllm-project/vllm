# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the DP batch-descriptor sync, in particular the AND-reduced
allow_skip_drafts flag that lets speculators skip their draft phase
uniformly across DP ranks."""

from unittest import mock

import pytest
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu import dp_utils
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor


def _run_sync(local_allow_skip: bool, other_allow_skip: bool) -> bool:
    """Run sync_cudagraph_and_dp_padding as dp rank 0 of 2, with rank 1's
    all_reduce contribution simulated."""

    def fake_all_reduce(tensor):
        assert tensor.shape == (7, 2)  # unchanged without cross-DP sampling
        tensor[0][1] = 8  # rank 1 num_tokens
        tensor[1][1] = CUDAGraphMode.NONE.value
        tensor[2][1] = 0  # uniform_token_count (0 means None)
        tensor[3][1] = -1  # max_query_len (-1 means None)
        tensor[4][1] = 0  # allow_ubatching
        tensor[5][1] = 2  # rank 1 num_reqs
        tensor[6][1] = int(other_allow_skip)

    desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.NONE, num_tokens=4, num_reqs=2
    )
    with mock.patch.object(dp_utils, "get_dp_group") as mock_group:
        mock_group.return_value.cpu_all_reduce_ = fake_all_reduce
        _, sync = dp_utils.sync_cudagraph_and_dp_padding(
            cudagraph_manager=None,
            desired_batch_desc=desc,
            num_tokens=4,
            num_reqs=2,
            uniform_token_count=None,
            dp_size=2,
            dp_rank=0,
            allow_skip_drafts=local_allow_skip,
        )
    assert sync is not None
    return sync.skip_drafts


def test_skip_drafts_requires_all_ranks():
    assert _run_sync(True, True)
    assert not _run_sync(True, False)
    assert not _run_sync(False, True)
    assert not _run_sync(False, False)


def test_dispatch_dp1_returns_no_sync():
    # With a single rank there is no agreement to make; callers fall back to
    # their local allow_skip_drafts value.
    _, sync = dp_utils.dispatch_cg_and_sync_dp(
        cudagraph_manager=None,
        num_reqs=2,
        num_tokens=4,
        uniform_token_count=None,
        dp_size=1,
        dp_rank=0,
        need_eager=True,
        allow_skip_drafts=True,
    )
    assert sync is None


@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("rank", range(4))
def test_vocab_sync_preserves_restored_rows(graph, rank):
    """PCP dispatch, target logits and the next draft have different sizes."""
    tokens = [4, 6, 13, 1]
    local_reqs = [1, 2, 2, 1]
    restored_reqs = [1, 3, 4, 1]
    logits = [2, 6, 5, 0]
    mode = CUDAGraphMode.FULL if graph else CUDAGraphMode.NONE
    # The idle last rank runs a dummy input and joins target scoring.
    votes = torch.tensor(
        [
            tokens,
            [mode.value] * 4,
            [0] * 4,
            [-1] * 4,
            [0] * 4,
            local_reqs,
            [0, 0, 0, 1],
            restored_reqs,
            logits,
        ],
        dtype=torch.int32,
    )

    def reduce(tensor):
        torch.testing.assert_close(tensor[:, rank], votes[:, rank])
        tensor.copy_(votes)

    manager = mock.Mock()
    manager.dispatch.return_value = BatchExecutionDescriptor(
        cg_mode=mode, num_tokens=16, num_reqs=8
    )
    with mock.patch.object(dp_utils, "get_dp_group") as group:
        group.return_value.cpu_all_reduce_.side_effect = reduce
        desc, sync = dp_utils.dispatch_cg_and_sync_dp(
            manager,
            num_reqs=local_reqs[rank],
            num_tokens=tokens[rank],
            uniform_token_count=None,
            dp_size=4,
            dp_rank=rank,
            need_eager=not graph,
            allow_skip_drafts=rank == 3,
            vocab_num_reqs=restored_reqs[rank],
            vocab_num_logits=logits[rank],
        )
        group.return_value.cpu_all_reduce_.assert_called_once()
    assert sync is not None
    assert desc.num_tokens == (16 if graph else tokens[rank])
    assert sync.num_reqs == 2
    assert sync.draft_num_reqs == 4
    assert sync.max_logits(rank, 2) == [6, 5][rank // 2]
    assert sync.max_logits(rank, 4) == 6
    assert not sync.skip_drafts
    assert sync.max_tokens(rank, 2) == (16 if graph else [6, 13][rank // 2])
    assert sync.max_tokens(rank, 4) == (16 if graph else 13)


def test_vocab_sync_empty_batch():
    with mock.patch.object(dp_utils, "get_dp_group") as group:
        desc, sync = dp_utils.dispatch_cg_and_sync_dp(
            None,
            num_reqs=0,
            num_tokens=0,
            uniform_token_count=None,
            dp_size=2,
            dp_rank=0,
            need_eager=True,
            vocab_num_reqs=0,
            vocab_num_logits=0,
        )
        group.return_value.cpu_all_reduce_.assert_called_once()
    assert desc.num_tokens == 0
    assert sync is None
