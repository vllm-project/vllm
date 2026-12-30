# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the DP batch-descriptor sync, in particular the AND-reduced
allow_skip_drafts flag that lets speculators skip their draft phase
uniformly across DP ranks."""

from unittest import mock

import pytest

from vllm.config import ParallelConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.metrics.stats import ALL_LAYERS
from vllm.v1.worker.gpu import dp_utils
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.iteration_timing import EPWaitExchange


def _run_sync(local_allow_skip: bool, other_allow_skip: bool) -> bool:
    """Run sync_cudagraph_and_dp_padding as dp rank 0 of 2, with rank 1's
    all_reduce contribution simulated."""

    def fake_all_reduce(tensor):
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


@pytest.mark.parametrize("times_iterations", [True, False])
def test_ep_wait_rows_do_not_depend_on_this_rank_timing(times_iterations):
    """With EP the all-reduce has the same shape on a rank that shares no EP
    times, so ranks with different timing flags cannot diverge."""
    shapes = []
    rank_0_column = []

    def fake_all_reduce(tensor):
        shapes.append(tuple(tensor.shape))
        rank_0_column.append(tensor[7:, 0].tolist())

    ep_waits = EPWaitExchange((ALL_LAYERS,)) if times_iterations else None
    num_rows = EPWaitExchange.num_rows(1)
    with mock.patch.object(dp_utils, "get_dp_group") as mock_group:
        mock_group.return_value.cpu_all_reduce_ = fake_all_reduce
        dp_utils.sync_cudagraph_and_dp_padding(
            cudagraph_manager=None,
            desired_batch_desc=BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE, num_tokens=4, num_reqs=2
            ),
            num_tokens=4,
            num_reqs=2,
            uniform_token_count=None,
            dp_size=2,
            dp_rank=0,
            parallel_config=ParallelConfig(enable_expert_parallel=True),
            ep_wait_rows=num_rows,
            ep_waits=ep_waits,
        )
    assert shapes == [(7 + num_rows, 2)]
    # The first row is the sync number, the others hold no iteration.
    sync_number = 1 if times_iterations else -1
    assert rank_0_column[0][:3] == [sync_number, -1, -1]


def test_first_live_rank_records_the_max_ep_wait_after_rank_0_is_removed():
    """Fault tolerance drops the dead ranks' columns, and the lowest rank
    left takes over recording the longest wait."""
    ep_waits = EPWaitExchange((ALL_LAYERS,))
    with (
        mock.patch.object(dp_utils, "get_dp_group") as mock_group,
        mock.patch.object(dp_utils, "ft_tp_barrier_required", return_value=False),
    ):
        mock_group.return_value.dead_dp_ranks = {0}
        dp_utils.sync_cudagraph_and_dp_padding(
            cudagraph_manager=None,
            desired_batch_desc=BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE, num_tokens=4, num_reqs=2
            ),
            num_tokens=4,
            num_reqs=2,
            uniform_token_count=None,
            dp_size=3,
            dp_rank=1,
            parallel_config=mock.Mock(enable_fault_tolerance=True),
            ep_wait_rows=EPWaitExchange.num_rows(1),
            ep_waits=ep_waits,
        )
    assert ep_waits.records_max_wait
