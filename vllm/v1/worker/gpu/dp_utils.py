# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from __future__ import annotations

from dataclasses import dataclass, replace

import torch
import torch.distributed as dist

from vllm.config import ParallelConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.config.fault_tolerance import ft_tp_barrier_required
from vllm.distributed.parallel_state import get_dp_group, get_tp_group
from vllm.v1.worker.dp_utils import should_skip_dp_coordination
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
)
from vllm.v1.worker.gpu.spec_decode.verification_plan import (
    DPModeForecast,
    ModePolicyState,
    ProposalMode,
    resolve_dp_mode_consensus,
)
from vllm.v1.worker.ubatch_utils import check_ubatch_thresholds, get_num_ubatches


@dataclass(frozen=True, slots=True)
class DPSyncState:
    """What a `dispatch_cg_and_sync_dp` call agreed across DP ranks.

    Every field is identical on every rank, so callers can branch on them
    without disagreeing about whether to run a collective. Never add a per-rank
    value here.
    """

    # Per-rank token counts, for the forward context. All entries hold the
    # agreed padded count, unless `eager`, where nothing was padded.
    num_tokens_across_dp: torch.Tensor
    # Agreed uniform decode length. None means the ranks disagreed, which is an
    # answer, not "unknown".
    uniform_token_count: int | None
    # Agreed query-length bound. None disables varlen decode graphs.
    max_query_len: int | None
    # Whether the ranks agreed to run eager. A dispatch reusing this must run
    # eager too; no shape was agreed, so picking a graph per rank would diverge.
    eager: bool
    # Largest real request count scheduled on any rank before graph padding.
    num_reqs: int
    # Whether every live DP rank permitted CUDA graph replay (false when any
    # rank forced eager, had no manager, or released its graphs). Preserved
    # across draft sync rebuilds that clear shape-specific `eager`.
    replay_allowed: bool = True
    # Whether every rank's scheduler found that none of its requests can use this
    # step's drafts, so all ranks skip drafting together.
    skip_drafts: bool = False
    # True when unpadded DP token counts differ by >2x across live ranks, so
    # barrier waits reflect peer latency rather than this rank's own work.
    peer_skewed: bool = False
    # Largest unpadded token count across live DP ranks (for live AV timing).
    max_unpadded_tokens: int = 0
    # Agreed speculative tree-verification mode across active DP ranks, or None
    # when active ranks disagreed (sharing a PIECEWISE graph if available, else
    # falling back to eager with local attention semantics).
    tree_verify: bool | None = None
    # Agreed next-step proposal mode (`SKIP`, `CHAIN`, or `TREE`) when
    # coordinated DP mode consensus is active, else None.
    agreed_proposal_mode: ProposalMode | None = None
    # Non-None when this step launched a periodic exploration probe.
    agreed_probe_mode: ProposalMode | None = None
    # Monotonic coordinated serving round incremented on every DP consensus.
    serving_round: int = 0


def sync_cudagraph_and_dp_padding(
    cudagraph_manager: CudaGraphManager | None,
    num_tokens: int,
    num_reqs: int,
    uniform_token_count: int | None,
    dp_size: int,
    dp_rank: int,
    max_query_len: int | None = None,
    num_active_loras: int = 0,
    parallel_config: ParallelConfig | None = None,
    allow_ubatching: bool = False,
    uniform_decode: bool = False,
    allow_skip_drafts: bool = False,
    tree_verify: bool = False,
    is_dp_idle: bool = False,
    mode_forecast: DPModeForecast | None = None,
    mode_policy_state: ModePolicyState | None = None,
    forced_proposal_mode: ProposalMode | None = None,
) -> tuple[BatchExecutionDescriptor, DPSyncState | None]:
    """Coordinates replay permission, batch shape, and DP padding across ranks.

    Returns (synced_batch_desc, sync). `sync` is None when no rank has work.
    """
    assert dp_size > 1, "DP size must be greater than 1"
    base_rows = 8
    has_mode_consensus = mode_forecast is not None
    total_rows = (
        base_rows + DPModeForecast.NUM_WIRE_FIELDS if has_mode_consensus else base_rows
    )
    can_replay = cudagraph_manager is not None and cudagraph_manager.graphs_ready
    eager_loras = (
        cudagraph_manager.resolve_effective_loras(num_active_loras)
        if (cudagraph_manager is not None and num_active_loras > 0)
        else num_active_loras
    )
    tensor = torch.zeros(total_rows, dp_size, dtype=torch.int32, device="cpu")
    tensor[0][dp_rank] = num_tokens
    tensor[1][dp_rank] = int(can_replay)
    tensor[2][dp_rank] = uniform_token_count or 0  # (0 means None)
    tensor[3][dp_rank] = max_query_len or -1  # (-1 means None)
    tensor[4][dp_rank] = int(allow_ubatching)
    tensor[5][dp_rank] = num_reqs
    tensor[6][dp_rank] = int(allow_skip_drafts)
    # Idle DP ranks (explicit dummy batch or num_tokens == 0) vote 0 (neutral);
    # active ranks vote 1 (ordinary attention) or 2 (speculative tree verify).
    tensor[7][dp_rank] = (
        0 if (is_dp_idle or num_tokens == 0) else (2 if tree_verify else 1)
    )
    if mode_forecast is not None:
        for offset, val in enumerate(mode_forecast.to_int32_tuple()):
            tensor[base_rows + offset][dp_rank] = val
    if should_skip_dp_coordination():
        tensor[:] = tensor[:, dp_rank, None].clone()
    else:
        get_dp_group().cpu_all_reduce_(tensor)

    # Full width, dead slots included: returned in DPSyncState, whose
    # consumers index it by original dp_rank.
    num_tokens_across_dp_full = tensor[0]
    live_ranks = list(range(dp_size))

    if parallel_config is not None and parallel_config.enable_fault_tolerance:
        # Per-step barrier over the TP cpu group: a faulted sibling stops
        # arriving, so survivors fail here on the host instead of leaving
        # an orphaned TP collective running on device.
        if ft_tp_barrier_required(parallel_config):
            dist.barrier(group=get_tp_group().cpu_group)

        if dead_dp_ranks := get_dp_group().dead_dp_ranks:
            # Drop the failed ranks' columns so the agreements below only see
            # ranks that are still running.
            live_ranks = [r for r in range(dp_size) if r not in dead_dp_ranks]
            tensor = tensor[:, live_ranks]

    # With dead DP ranks (FT), the dead ranks' columns were dropped above:
    # dim 1 (per-rank) of these rows covers live ranks only.
    num_tokens_across_dp = tensor[0]
    replay_votes_across_dp = tensor[1]
    uniform_token_counts_across_dp = tensor[2]
    allow_ubatching_across_dp = tensor[4]
    num_reqs_across_dp = tensor[5]
    allow_skip_drafts_across_dp = tensor[6]
    tree_verify_votes_across_dp = tensor[7]

    if torch.all(num_tokens_across_dp == 0).item():
        synced_desc = BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE, num_tokens=0, num_reqs=0
        )
        return synced_desc, None

    replay_allowed = bool(torch.all(replay_votes_across_dp == 1))
    skip_drafts = bool(torch.all(allow_skip_drafts_across_dp == 1))

    active_mask = tree_verify_votes_across_dp > 0
    active_tree_votes = tree_verify_votes_across_dp[active_mask]
    has_active_work = active_tree_votes.numel() > 0
    if not has_active_work or bool(torch.all(active_tree_votes == 1)):
        synced_tree_verify: bool | None = False
    elif bool(torch.all(active_tree_votes == 2)):
        synced_tree_verify = True
    else:
        synced_tree_verify = None

    # Only active ranks determine whole-batch graph shape (T, R, U, Q) and AV
    # demand statistics; when every live rank is an idle dummy with positive
    # tokens, fall back to positive physical dummy columns with ordinary layout.
    pos_mask = num_tokens_across_dp > 0
    shape_cols = tensor[:, active_mask] if has_active_work else tensor[:, pos_mask]
    bound_uniform = shape_cols[2]
    bound_max_q = shape_cols[3]

    # If active ranks disagree on the uniform token count, or it's 0 (None), set None.
    synced_uniform_token_count: int | None = int(bound_uniform[0])
    if synced_uniform_token_count == 0 or not torch.all(
        bound_uniform == synced_uniform_token_count
    ):
        synced_uniform_token_count = None

    # Varlen decode graphs need the same query-length bound on every active rank.
    synced_max_query_len: int | None = None
    if bool(torch.all(bound_max_q != -1)):
        synced_max_query_len = int(bound_max_q.max())

    agreed_proposal_mode: ProposalMode | None = None
    agreed_probe_mode: ProposalMode | None = None
    serving_round = 0
    if has_mode_consensus and has_active_work:
        # Unpack all live DP columns in one bulk host conversion.
        mode_rows = tensor[base_rows:total_rows].tolist()
        live_cols = int(tensor.shape[1])
        live_forecasts = [
            DPModeForecast.from_int32_rows(mode_rows, c) for c in range(live_cols)
        ]
        policy = (
            mode_policy_state if mode_policy_state is not None else ModePolicyState()
        )
        agreed_proposal_mode, agreed_probe_mode = resolve_dp_mode_consensus(
            live_forecasts,
            policy,
            unanimous_scheduler_skip=skip_drafts,
            forced_mode=forced_proposal_mode,
        )
        serving_round = policy.serving_round
        if agreed_proposal_mode == ProposalMode.SKIP:
            skip_drafts = True

    graph_num_tokens = int(shape_cols[0].max())
    graph_num_reqs = int(shape_cols[5].max())
    max_unpadded_tokens = graph_num_tokens
    peer_skewed = graph_num_tokens > 2 * max(1, int(shape_cols[0].min()))

    if torch.all(allow_ubatching_across_dp == 1):
        # This rank voted too, so its caller passed a config.
        assert parallel_config is not None
        # A uniform decode only if every rank runs the same uniform query
        # length, so every rank reaches the same answer here.
        uniform_decode_across_dp = uniform_decode and torch.all(
            uniform_token_counts_across_dp == (uniform_token_count or 0)
        )
        if check_ubatch_thresholds(
            parallel_config,
            # Thresholds only grow with the token count, so holding the smallest
            # rank to them holds every rank to them.
            int(num_tokens_across_dp.min()),
            uniform_decode=uniform_decode_across_dp,
        ):
            # Expert all-to-all requires every rank to split and pad equally.
            # Empty microbatches run as dummy batches.
            ubatch_num_tokens = int(num_tokens_across_dp.max())
            phys_num_reqs = int(num_reqs_across_dp.max())
            num_ubatches = get_num_ubatches(parallel_config)
            ubatch_desc = None
            if replay_allowed and cudagraph_manager is not None:
                # Match a FULL microbatched CUDA graph, falling back to an eager
                # descriptor if no graph matches.
                ubatch_desc = cudagraph_manager.dispatch(
                    phys_num_reqs,
                    ubatch_num_tokens,
                    synced_uniform_token_count,
                    num_active_loras=num_active_loras,
                    num_ubatches=num_ubatches,
                )
                if (
                    ubatch_desc.cg_mode == CUDAGraphMode.NONE
                    or 2 * int(num_tokens_across_dp.min()) < ubatch_desc.num_tokens
                ):
                    # If no graph matches or one rank has an empty second
                    # microbatch, run eager with this rank's own requests.
                    ubatch_desc = None
            if ubatch_desc is None:
                ubatch_desc = BatchExecutionDescriptor(
                    cg_mode=CUDAGraphMode.NONE,
                    num_tokens=ubatch_num_tokens,
                    num_reqs=num_reqs,
                    num_active_loras=eager_loras,
                    num_ubatches=num_ubatches,
                )
            # Refresh the token count to include CUDA graph padding.
            ubatch_num_tokens = ubatch_desc.num_tokens
            return ubatch_desc, DPSyncState(
                num_tokens_across_dp=torch.full_like(
                    num_tokens_across_dp_full, ubatch_num_tokens
                ),
                uniform_token_count=synced_uniform_token_count,
                max_query_len=synced_max_query_len,
                eager=ubatch_desc.cg_mode == CUDAGraphMode.NONE,
                num_reqs=phys_num_reqs,
                replay_allowed=replay_allowed,
                skip_drafts=skip_drafts,
                peer_skewed=peer_skewed,
                max_unpadded_tokens=max_unpadded_tokens,
                tree_verify=synced_tree_verify,
                agreed_proposal_mode=agreed_proposal_mode,
                agreed_probe_mode=agreed_probe_mode,
                serving_round=serving_round,
            )

    if replay_allowed:
        assert cudagraph_manager is not None, (
            "cudagraph_manager should only be None when replay_allowed is False"
        )
        tree_disagreed = synced_tree_verify is None
        if (
            not tree_disagreed
            or cudagraph_manager.cudagraph_mode.has_piecewise_cudagraphs()
        ):
            eff_uniform = None if tree_disagreed else synced_uniform_token_count
            eff_max_q = None if tree_disagreed else synced_max_query_len
            synced_desc = cudagraph_manager.dispatch(
                graph_num_reqs,
                graph_num_tokens,
                eff_uniform,
                num_active_loras=num_active_loras,
                max_query_len=eff_max_q,
                tree_verify=False if tree_disagreed else bool(synced_tree_verify),
            )
            valid_mode = (
                synced_desc.cg_mode == CUDAGraphMode.PIECEWISE
                if tree_disagreed
                else synced_desc.cg_mode != CUDAGraphMode.NONE
            )
            if valid_mode:
                num_tokens_across_dp_full[:] = synced_desc.num_tokens
                out_desc = (
                    replace(synced_desc, tree_verify=tree_verify)
                    if tree_disagreed
                    else synced_desc
                )
                return out_desc, DPSyncState(
                    num_tokens_across_dp=num_tokens_across_dp_full,
                    uniform_token_count=eff_uniform,
                    max_query_len=eff_max_q,
                    eager=False,
                    num_reqs=graph_num_reqs,
                    replay_allowed=True,
                    skip_drafts=skip_drafts,
                    peer_skewed=peer_skewed,
                    max_unpadded_tokens=max_unpadded_tokens,
                    tree_verify=synced_tree_verify,
                    agreed_proposal_mode=agreed_proposal_mode,
                    agreed_probe_mode=agreed_probe_mode,
                    serving_round=serving_round,
                )

    # An eager veto, tree/ordinary disagreement without a shared PIECEWISE
    # graph, or a missing shared graph leaves each rank unpadded with local
    # attention semantics. Compute uniform length across all physical ranks and
    # give any live zero-token participant 1 dummy token/request so it stays in
    # the collective without violating uniform dummy constraints.
    pos_uniform = uniform_token_counts_across_dp[pos_mask]
    eager_uniform: int | None = int(pos_uniform[0]) if pos_uniform.numel() > 0 else None
    if eager_uniform == 0 or (
        eager_uniform is not None and not torch.all(pos_uniform == eager_uniform)
    ):
        eager_uniform = None
    out_tokens = 1 if num_tokens == 0 else num_tokens
    out_reqs = 1 if num_tokens == 0 else num_reqs
    if bool(torch.any(num_tokens_across_dp == 0)):
        num_tokens_across_dp_full = num_tokens_across_dp_full.clone()
        for col_idx, orig_rank in enumerate(live_ranks):
            if int(num_tokens_across_dp[col_idx]) == 0:
                num_tokens_across_dp_full[orig_rank] = 1
        eager_uniform = None

    return (
        BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE,
            num_tokens=out_tokens,
            num_reqs=out_reqs,
            num_active_loras=eager_loras,
            tree_verify=tree_verify,
        ),
        DPSyncState(
            num_tokens_across_dp=num_tokens_across_dp_full,
            uniform_token_count=eager_uniform,
            max_query_len=synced_max_query_len,
            eager=True,
            num_reqs=int(num_reqs_across_dp.max()),
            replay_allowed=replay_allowed,
            skip_drafts=skip_drafts,
            peer_skewed=peer_skewed,
            max_unpadded_tokens=max_unpadded_tokens,
            tree_verify=synced_tree_verify,
            agreed_proposal_mode=agreed_proposal_mode,
            agreed_probe_mode=agreed_probe_mode,
            serving_round=serving_round,
        ),
    )


def dispatch_cg_and_sync_dp(
    cudagraph_manager: CudaGraphManager | None,
    num_reqs: int,
    num_tokens: int,
    uniform_token_count: int | None,
    dp_size: int,
    dp_rank: int,
    max_query_len: int | None = None,
    need_eager: bool = False,
    num_active_loras: int = 0,
    parallel_config: ParallelConfig | None = None,
    allow_ubatching: bool = False,
    uniform_decode: bool = False,
    allow_skip_drafts: bool = False,
    dp_sync_state: DPSyncState | None = None,
    tree_verify: bool = False,
    is_dp_idle: bool = False,
    mode_forecast: DPModeForecast | None = None,
    mode_policy_state: ModePolicyState | None = None,
    forced_proposal_mode: ProposalMode | None = None,
) -> tuple[BatchExecutionDescriptor, DPSyncState | None]:
    """Pick a cudagraph descriptor for this batch, agreeing it across DP ranks.

    Runs a collective when dp_size > 1 so every rank dispatches to the same
    shape. Pass `dp_sync_state` from a dispatch already made over this same batch (a
    drafter's prefill runs the target's batch shape) to reuse that agreement
    instead, with no collective.

    Args:
        cudagraph_manager: Manager to dispatch against. May be None only when
            `need_eager` is True (profile run).
        num_reqs: Requests in this rank's batch.
        num_tokens: Tokens in this rank's batch, already padded by the caller.
        uniform_token_count: Per-request token count if this rank's batch is a
            uniform decode, else None. `dp_sync_state.uniform_token_count` takes its
            place when a sync is reused, since that one is agreed across ranks.
        dp_size: Data-parallel world size. 1 skips all cross-rank work.
        dp_rank: This rank's index in the DP group.
        max_query_len: Upper bound on per-request query length, for selecting
            varlen decode graphs. None, as for a batch that is not decode-graph
            eligible, keeps the batch out of graphs that constrain it. Reusing a
            sync replaces this with `dp_sync_state.max_query_len`, including
            when it is None.
        need_eager: Force `CUDAGraphMode.NONE` instead of dispatching.
        num_active_loras: Active LoRA count for this rank. Does not need
            cross-rank agreement; it never changes a bucket's token count.
        parallel_config: Only needed for FT coordination and to decide whether
            to microbatch, so callers that do neither can leave it out.
        allow_ubatching: Whether this rank's batch may be split into
            microbatches. Agreed across ranks before it takes effect.
        uniform_decode: Whether this rank's batch is a uniform decode, used
            to pick the microbatching split.
        allow_skip_drafts: Whether this rank allows skipping drafts, because
            none of its requests can use this step's drafts. Agreed across ranks
            (all must allow it) into `DPSyncState.skip_drafts`.
        dp_sync_state: Agreement from a prior dispatch over this same batch, to reuse.
            Must come from a batch with this same padded `num_tokens` and the
            same `uniform_token_count`; `num_reqs` may differ, as neither
            depends on it. Passing a sync from a different batch is a caller
            error and trips an assert.
        tree_verify: Whether this rank executes a tree-verification decode step
            requiring a tree-verify FULL cudagraph.
        is_dp_idle: Whether this rank carries only DP-idle dummy tokens and
            should cast a neutral vote on `tree_verify` agreement.
        mode_forecast: Optional rank-local `{SKIP, CHAIN, TREE}` forecast
            packed into the existing DP all-reduce (must be provided on all
            ranks whenever active).
        mode_policy_state: Replicated deterministic hysteresis and probe
            state updated identically on every live rank.
        forced_proposal_mode: Optional explicit proposal mode override.

    Returns:
        (batch_desc, sync), where `sync` is this batch's agreement for a later
        dispatch to reuse. It is None when `dp_size` is 1 or no rank has work.

    """
    if dp_size > 1 and dp_sync_state is None:
        return sync_cudagraph_and_dp_padding(
            None if need_eager else cudagraph_manager,
            num_tokens,
            num_reqs,
            uniform_token_count,
            dp_size,
            dp_rank,
            max_query_len=max_query_len,
            num_active_loras=num_active_loras,
            parallel_config=parallel_config,
            allow_ubatching=allow_ubatching,
            uniform_decode=uniform_decode,
            allow_skip_drafts=allow_skip_drafts,
            tree_verify=tree_verify,
            is_dp_idle=is_dp_idle,
            mode_forecast=mode_forecast,
            mode_policy_state=mode_policy_state,
            forced_proposal_mode=forced_proposal_mode,
        )

    reuse_eager = dp_sync_state is not None and (
        dp_sync_state.eager or not dp_sync_state.replay_allowed
    )

    if need_eager or reuse_eager:
        batch_desc = BatchExecutionDescriptor(
            cg_mode=CUDAGraphMode.NONE,
            num_tokens=num_tokens,
            num_reqs=num_reqs,
            num_active_loras=num_active_loras,
            tree_verify=tree_verify,
        )
    else:
        assert cudagraph_manager is not None, (
            "cudagraph_manager should only be None during profile run, "
            "where need_eager must be True"
        )
        batch_desc = cudagraph_manager.dispatch(
            num_reqs,
            num_tokens,
            dp_sync_state.uniform_token_count if dp_sync_state else uniform_token_count,
            num_active_loras=num_active_loras,
            max_query_len=(
                dp_sync_state.max_query_len if dp_sync_state else max_query_len
            ),
            tree_verify=tree_verify,
        )

    if dp_size == 1:
        # all-reduce-overlap: the split is a local decision; a split step runs eager.
        if (
            allow_ubatching
            and parallel_config is not None
            and parallel_config.dbo_schedule == "all-reduce-overlap"
            and check_ubatch_thresholds(
                parallel_config, num_tokens, uniform_decode=uniform_decode
            )
        ):
            batch_desc = BatchExecutionDescriptor(
                cg_mode=CUDAGraphMode.NONE,
                num_tokens=num_tokens,
                num_reqs=num_reqs,
                num_active_loras=num_active_loras,
                num_ubatches=get_num_ubatches(parallel_config),
            )
        return batch_desc, None

    assert dp_sync_state is not None
    assert dp_sync_state.num_tokens_across_dp[dp_rank] == num_tokens, (
        "reusing a DP sync taken over a different batch"
    )
    assert (
        dp_sync_state.uniform_token_count is None
        or uniform_token_count == dp_sync_state.uniform_token_count
    ), "reusing a DP sync taken over a different batch"
    if reuse_eager and not dp_sync_state.eager:
        dp_sync_state = replace(dp_sync_state, eager=True)
    if not reuse_eager and batch_desc.num_tokens != num_tokens:
        # Capture sizes can differ between managers, so this one may
        # pad further. Every rank pads alike, so report what will run.
        dp_sync_state = replace(
            dp_sync_state,
            num_tokens_across_dp=torch.full_like(
                dp_sync_state.num_tokens_across_dp, batch_desc.num_tokens
            ),
        )
    return batch_desc, dp_sync_state
