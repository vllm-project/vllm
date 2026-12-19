# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the DP batch-descriptor sync, in particular the AND-reduced
allow_skip_drafts flag that lets speculators skip their draft phase
uniformly across DP ranks."""

from unittest import mock

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu import dp_utils
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor


def _fake_all_reduce(other_allow_skip=False, other_drafter_batch_differs=False):
    """Rank 1's all_reduce contribution, for rank 0 of 2."""

    def fake_all_reduce(tensor):
        tensor[0][1] = 8  # rank 1 num_tokens
        tensor[1][1] = CUDAGraphMode.NONE.value
        tensor[2][1] = 0  # uniform_token_count (0 means None)
        tensor[3][1] = -1  # max_query_len (-1 means None)
        tensor[4][1] = 0  # allow_ubatching
        tensor[5][1] = 2  # rank 1 num_reqs
        tensor[6][1] = int(other_allow_skip)
        tensor[7][1] = int(other_drafter_batch_differs)

    return fake_all_reduce


def _run_sync(
    local_allow_skip: bool = False,
    other_allow_skip: bool = False,
    local_drafter_batch_differs: bool = False,
    other_drafter_batch_differs: bool = False,
) -> dp_utils.DPSyncState:
    """Run sync_cudagraph_and_dp_padding as dp rank 0 of 2, with rank 1's
    all_reduce contribution simulated."""
    desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.NONE, num_tokens=4, num_reqs=2
    )
    with mock.patch.object(dp_utils, "get_dp_group") as mock_group:
        mock_group.return_value.cpu_all_reduce_ = _fake_all_reduce(
            other_allow_skip, other_drafter_batch_differs
        )
        _, sync = dp_utils.sync_cudagraph_and_dp_padding(
            cudagraph_manager=None,
            desired_batch_desc=desc,
            num_tokens=4,
            num_reqs=2,
            uniform_token_count=None,
            dp_size=2,
            dp_rank=0,
            allow_skip_drafts=local_allow_skip,
            drafter_batch_differs=local_drafter_batch_differs,
        )
    assert sync is not None
    return sync


def test_skip_drafts_requires_all_ranks():
    assert _run_sync(True, True).skip_drafts
    assert not _run_sync(True, False).skip_drafts
    assert not _run_sync(False, True).skip_drafts
    assert not _run_sync(False, False).skip_drafts


def test_drafter_batch_differs_on_any_rank():
    """One rank drafting rows its forward did not run (P/D hidden-state
    handoff) makes every rank's drafter agree its own batch."""
    assert not _run_sync().drafter_batch_differs
    assert _run_sync(local_drafter_batch_differs=True).drafter_batch_differs
    assert _run_sync(other_drafter_batch_differs=True).drafter_batch_differs


def test_drafter_dp_sync_agrees_draft_batch():
    """A drafter reuses the forward's agreement unless some rank drafts other
    rows; then each rank agrees its own draft batch, eagerly, so the shapes
    it laid out stand."""
    forward = _run_sync()
    assert (
        dp_utils.drafter_dp_sync(
            forward, num_reqs=3, num_tokens=5, dp_size=2, dp_rank=0
        )
        is forward
    )
    forward = _run_sync(other_drafter_batch_differs=True)
    with mock.patch.object(dp_utils, "get_dp_group") as mock_group:
        mock_group.return_value.cpu_all_reduce_ = _fake_all_reduce()
        draft = dp_utils.drafter_dp_sync(
            forward, num_reqs=3, num_tokens=5, dp_size=2, dp_rank=0
        )
    assert draft is not None and draft.eager
    assert draft.num_tokens_across_dp.tolist() == [5, 8]
    assert draft.num_reqs == 3
    # The drafter's dispatch over its batch reuses it without a collective.
    batch_desc, reused = dp_utils.dispatch_cg_and_sync_dp(
        None, 3, 5, None, dp_size=2, dp_rank=0, dp_sync_state=draft
    )
    assert reused is draft and batch_desc.num_tokens == 5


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
