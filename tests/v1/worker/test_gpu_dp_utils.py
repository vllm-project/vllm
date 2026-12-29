# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the DP batch-descriptor sync, in particular the AND-reduced
allow_skip_drafts flag that lets speculators skip their draft phase
uniformly across DP ranks."""

from unittest import mock

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu import dp_utils
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.spec_decode.verification_plan import (
    ALL_MODES_MASK,
    DPModeForecast,
    ModePolicyState,
    ProposalMode,
)


def _run_sync(local_allow_skip: bool, other_allow_skip: bool) -> bool:
    """Run sync_cudagraph_and_dp_padding as dp rank 0 of 2, with rank 1's
    all_reduce contribution simulated."""

    def fake_all_reduce(tensor):
        tensor[0][1] = 8  # rank 1 num_tokens
        tensor[1][1] = 0  # replay_allowed=0
        tensor[2][1] = 0  # uniform_token_count (0 means None)
        tensor[3][1] = -1  # max_query_len (-1 means None)
        tensor[4][1] = 0  # allow_ubatching
        tensor[5][1] = 2  # rank 1 num_reqs
        tensor[6][1] = int(other_allow_skip)
        tensor[7][1] = 1  # active ordinary

    with mock.patch.object(dp_utils, "get_dp_group") as mock_group:
        mock_group.return_value.cpu_all_reduce_ = fake_all_reduce
        _, sync = dp_utils.sync_cudagraph_and_dp_padding(
            cudagraph_manager=None,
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


def test_sync_mode_consensus_skip_sets_skip_drafts_flag():
    policy = ModePolicyState(incumbent=ProposalMode.SKIP)
    f_rank0 = DPModeForecast(
        is_active_demand=1,
        legal_mode_mask=ALL_MODES_MASK,
        y_skip_bits=DPModeForecast.encode_y(64.0),
        y_chain_bits=DPModeForecast.encode_y(66.0),
        y_tree_bits=DPModeForecast.encode_y(66.0),
        w_skip_bits=DPModeForecast.encode_w(10.0),
        w_chain_bits=DPModeForecast.encode_w(25.0),
        w_tree_bits=DPModeForecast.encode_w(40.0),
    )

    def fake_all_reduce(tensor):
        tensor[0][1] = 8
        tensor[1][1] = 0
        tensor[2][1] = 0
        tensor[3][1] = -1
        tensor[4][1] = 0
        tensor[5][1] = 2
        tensor[6][1] = 0
        tensor[7][1] = 1
        for offset, val in enumerate(f_rank0.to_int32_tuple()):
            tensor[8 + offset][1] = val

    with mock.patch.object(dp_utils, "get_dp_group") as mock_group:
        mock_group.return_value.cpu_all_reduce_ = fake_all_reduce
        _, sync = dp_utils.sync_cudagraph_and_dp_padding(
            cudagraph_manager=None,
            num_tokens=4,
            num_reqs=2,
            uniform_token_count=None,
            dp_size=2,
            dp_rank=0,
            allow_skip_drafts=False,
            mode_forecast=f_rank0,
            mode_policy_state=policy,
        )
    assert sync is not None
    assert sync.agreed_proposal_mode == ProposalMode.SKIP
    assert sync.skip_drafts is True


def test_sync_mode_consensus_drops_faulted_dp_rank_zeroed_column():
    """With fault tolerance enabled, a dead rank's zeroed column (mask=0) must
    be dropped before `resolve_dp_mode_consensus` so live ranks keep CHAIN/TREE."""
    policy = ModePolicyState(incumbent=ProposalMode.TREE)
    f_live = DPModeForecast(
        is_active_demand=1,
        legal_mode_mask=ALL_MODES_MASK,
        y_skip_bits=DPModeForecast.encode_y(16.0),
        y_chain_bits=DPModeForecast.encode_y(60.0),
        y_tree_bits=DPModeForecast.encode_y(64.0),
        w_skip_bits=DPModeForecast.encode_w(10.0),
        w_chain_bits=DPModeForecast.encode_w(12.0),
        w_tree_bits=DPModeForecast.encode_w(25.0),
    )

    def fake_all_reduce(tensor):
        # Rank 1 is live with identical forecast; Rank 2 is dead (stays all-zero).
        tensor[0][1] = 16
        tensor[1][1] = 0
        tensor[2][1] = 0
        tensor[3][1] = -1
        tensor[4][1] = 0
        tensor[5][1] = 4
        tensor[6][1] = 0
        tensor[7][1] = 1
        for offset, val in enumerate(f_live.to_int32_tuple()):
            tensor[8 + offset][1] = val

    ft_cfg = mock.MagicMock(enable_fault_tolerance=True)
    with (
        mock.patch.object(dp_utils, "get_dp_group") as mock_group,
        mock.patch.object(dp_utils, "ft_tp_barrier_required", return_value=False),
    ):
        mock_group.return_value.cpu_all_reduce_ = fake_all_reduce
        mock_group.return_value.dead_dp_ranks = {2}
        for _ in range(3):
            _, sync = dp_utils.sync_cudagraph_and_dp_padding(
                cudagraph_manager=None,
                num_tokens=16,
                num_reqs=4,
                uniform_token_count=None,
                dp_size=3,
                dp_rank=0,
                parallel_config=ft_cfg,
                allow_skip_drafts=False,
                mode_forecast=f_live,
                mode_policy_state=policy,
            )
    assert sync is not None
    assert sync.agreed_proposal_mode == ProposalMode.CHAIN
    assert sync.skip_drafts is False


def test_idle_dp_rank_with_wider_dummy_query_len_preserves_ordinary_full_graph():
    """Active rank (Q=8, T=8, R=1) + idle dummy rank (Q=16, T=16, R=1) must
    select the active rank's ordinary FULL graph (T=8, Q=8) on both ranks,
    preserve veto on draft sync reuse, and handle mixed zero/eager padding."""
    from dataclasses import replace

    import torch

    ord8_desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL,
        num_tokens=8,
        num_reqs=1,
        max_query_len=8,
        tree_verify=False,
    )
    ord128_desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL,
        num_tokens=128,
        num_reqs=32,
        max_query_len=8,
        tree_verify=False,
    )
    tree_desc = BatchExecutionDescriptor(
        cg_mode=CUDAGraphMode.FULL,
        num_tokens=16,
        num_reqs=1,
        max_query_len=16,
        tree_verify=True,
    )

    class _FakeCGManager:
        cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
        enable_tree_verify = True
        graphs_ready = True

        def resolve_effective_loras(self, num_active_loras: int) -> int:
            return num_active_loras

        def dispatch(
            self,
            num_reqs,
            num_tokens,
            uniform_token_count,
            num_active_loras=0,
            max_query_len=None,
            tree_verify=False,
        ):
            if (
                not tree_verify
                and max_query_len is not None
                and max_query_len <= 8
                and num_tokens <= 8
                and num_reqs <= 1
            ):
                return ord8_desc
            if (
                not tree_verify
                and max_query_len is not None
                and max_query_len <= 8
                and num_tokens <= 128
            ):
                return ord128_desc
            if tree_verify and max_query_len is not None and max_query_len <= 16:
                return tree_desc
            return BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                tree_verify=tree_verify,
            )

    # 1) Both endpoints (active rank 0 and idle rank 1) agree on T=8, Q=8 FULL
    # even though idle dummy carried T=16, Q=16!
    for my_rank in (0, 1):

        def fake_ar_q8(tensor, _my=my_rank):
            peer = 1 - _my
            if peer == 1:
                tensor[:, peer] = torch.tensor([16, 1, 16, 16, 0, 1, 1, 0])
            else:
                tensor[:, peer] = torch.tensor([8, 1, 8, 8, 0, 1, 0, 1])

        with mock.patch.object(dp_utils, "get_dp_group") as mock_group:
            mock_group.return_value.cpu_all_reduce_ = fake_ar_q8
            synced_desc, sync = dp_utils.dispatch_cg_and_sync_dp(
                cudagraph_manager=_FakeCGManager(),
                num_reqs=1,
                num_tokens=8 if my_rank == 0 else 16,
                uniform_token_count=8 if my_rank == 0 else 16,
                dp_size=2,
                dp_rank=my_rank,
                max_query_len=8 if my_rank == 0 else 16,
                tree_verify=False,
                is_dp_idle=my_rank == 1,
            )
        assert sync is not None
        assert synced_desc.cg_mode == CUDAGraphMode.FULL
        assert synced_desc.num_tokens == 8
        assert synced_desc.tree_verify is False
        assert synced_desc.max_query_len == 8
        assert sync.replay_allowed is True
        assert sync.num_tokens_across_dp.tolist() == [8, 8]

    # 2) Released/forced peer veto sets replay_allowed=False and survives
    # draft sync reuse (`replace(sync, eager=False)` must stay eager!).
    def fake_ar_veto(tensor):
        tensor[:, 1] = torch.tensor([8, 0, 8, 8, 0, 1, 0, 1])

    with mock.patch.object(dp_utils, "get_dp_group") as mock_group:
        mock_group.return_value.cpu_all_reduce_ = fake_ar_veto
        veto_desc, veto_sync = dp_utils.dispatch_cg_and_sync_dp(
            cudagraph_manager=_FakeCGManager(),
            num_reqs=1,
            num_tokens=8,
            uniform_token_count=8,
            dp_size=2,
            dp_rank=0,
            max_query_len=8,
            tree_verify=False,
            is_dp_idle=False,
        )
    assert veto_sync is not None
    assert veto_desc.cg_mode == CUDAGraphMode.NONE
    assert veto_sync.eager is True
    assert veto_sync.replay_allowed is False
    # Reusing with `eager=False` (speculator draft rebuild) must still run eager!
    reused_desc, reused_sync = dp_utils.dispatch_cg_and_sync_dp(
        cudagraph_manager=_FakeCGManager(),
        num_reqs=1,
        num_tokens=8,
        uniform_token_count=8,
        dp_size=2,
        dp_rank=0,
        max_query_len=8,
        dp_sync_state=replace(veto_sync, eager=False),
    )
    assert reused_desc.cg_mode == CUDAGraphMode.NONE
    assert reused_sync is not None and reused_sync.eager is True

    # 3) Mixed zero/eager: live zero rank gets 1 padding token/req when peer runs.
    def fake_ar_zero_eager(tensor):
        tensor[:, 1] = torch.tensor([8, 0, 8, 8, 0, 1, 0, 1])

    with mock.patch.object(dp_utils, "get_dp_group") as mock_group:
        mock_group.return_value.cpu_all_reduce_ = fake_ar_zero_eager
        zero_desc, zero_sync = dp_utils.dispatch_cg_and_sync_dp(
            cudagraph_manager=_FakeCGManager(),
            num_reqs=0,
            num_tokens=0,
            uniform_token_count=None,
            dp_size=2,
            dp_rank=0,
            is_dp_idle=True,
        )
    assert zero_desc.cg_mode == CUDAGraphMode.NONE
    assert zero_desc.num_tokens == 1
    assert zero_desc.num_reqs == 1
    assert zero_sync is not None
    assert zero_sync.num_tokens_across_dp.tolist() == [1, 8]


def test_dbo_microbatched_full_and_eager_fallback_uses_readiness():
    """DBO microbatched FULL dispatch gates on Row-1 readiness and falls back
    to eager when any peer cannot reach the split threshold."""
    import torch

    from vllm.config import ParallelConfig

    class _FakeDBOCGManager:
        cudagraph_mode = CUDAGraphMode.FULL_DECODE_ONLY
        graphs_ready = True

        def resolve_effective_loras(self, num_active_loras: int) -> int:
            return num_active_loras

        def dispatch(
            self,
            num_reqs,
            num_tokens,
            uniform_token_count,
            num_active_loras=0,
            max_query_len=None,
            num_ubatches=1,
            tree_verify=False,
        ):
            if (
                num_ubatches == 2
                and uniform_token_count == 1
                and num_tokens in (64, 128)
            ):
                return BatchExecutionDescriptor(
                    cg_mode=CUDAGraphMode.FULL,
                    num_tokens=num_tokens,
                    num_reqs=num_reqs,
                    uniform_token_count=uniform_token_count,
                    num_ubatches=2,
                    tree_verify=tree_verify,
                )
            return BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                num_ubatches=num_ubatches,
                tree_verify=tree_verify,
            )

    pcfg = ParallelConfig(
        enable_dbo=True,
        dbo_decode_token_threshold=32,
        dbo_prefill_token_threshold=32,
    )

    def _run_dbo(toks_pair: list[int]):
        reduced = torch.zeros(8, 2, dtype=torch.int32)
        reduced[0] = torch.tensor(toks_pair, dtype=torch.int32)
        reduced[1] = 1
        reduced[2] = 1
        reduced[3] = -1
        reduced[4] = 1
        reduced[5] = 8
        reduced[6] = 0
        reduced[7] = 1
        with mock.patch.object(dp_utils, "get_dp_group") as mock_group:
            mock_group.return_value.cpu_all_reduce_ = lambda t: t.copy_(reduced)
            return dp_utils.sync_cudagraph_and_dp_padding(
                cudagraph_manager=_FakeDBOCGManager(),
                num_tokens=toks_pair[0],
                num_reqs=8,
                uniform_token_count=1,
                dp_size=2,
                dp_rank=0,
                parallel_config=pcfg,
                allow_ubatching=True,
            )

    desc_ok, sync_ok = _run_dbo([64, 64])
    assert desc_ok.cg_mode == CUDAGraphMode.FULL
    assert desc_ok.num_ubatches == 2
    assert sync_ok is not None and not sync_ok.eager

    desc_fallback, sync_fallback = _run_dbo([33, 128])
    assert desc_fallback.cg_mode == CUDAGraphMode.NONE
    assert desc_fallback.num_ubatches == 2
    assert sync_fallback is not None and sync_fallback.eager
