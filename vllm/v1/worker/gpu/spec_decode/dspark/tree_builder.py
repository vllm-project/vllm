# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark Markov-head zero-sync compact tree proposal builder."""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence

import torch

from vllm.triton_utils import tl, tldevice, triton
from vllm.v1.worker.gpu.spec_decode.acceptance_estimator import (
    _max_and_excl_sumexp,
    _reduce_excl_sumexp,
)
from vllm.v1.worker.gpu.spec_decode.dspark.config import (
    MAX_FUSED_TREE_AV_POOL_SIZE,
    markov_tree_pool_size,
    markov_tree_step_specs,
)
from vllm.v1.worker.gpu.spec_decode.tree_core import TreeSpecProposal

# Keep tree log-odds below FP32 sigmoid saturation (z >= 17.33 -> 1.0f).
_MAX_LOG_ODDS = 12.0

__all__ = [
    "MAX_FUSED_TREE_AV_POOL_SIZE",
    "build_compact_markov_tree",
    "markov_tree_pool_and_cells",
    "markov_tree_pool_size",
    "markov_tree_step_specs",
]


def markov_tree_pool_and_cells(beam_widths: Sequence[int]) -> tuple[int, int]:
    """Return `(pool_size, num_cells)` where cells index `(depth, sibling_rank)`."""
    specs = markov_tree_step_specs(beam_widths)
    return specs[-1][3] + specs[-1][1] * specs[-1][2], sum(s[2] for s in specs)


@triton.jit
def _fused_add_topk_lse_pass1(
    base_ptr,
    base_stride_b,
    base_stride_v,
    bias_ptr,
    bias_stride_r,
    bias_stride_v,
    lmax_ptr,
    lmax_stride,
    lexcl_ptr,
    lexcl_stride,
    blk_topv_ptr,
    blk_topv_stride,
    blk_topi_ptr,
    blk_topi_stride,
    n_par,
    vocab_size,
    BLOCK_V: tl.constexpr,
    K: tl.constexpr,
    HAS_BASE: tl.constexpr,
):
    """Single-pass fused `base + bias`, block LSE, and per-block top-K."""
    row = tl.program_id(0).to(tl.int64)
    blk = tl.program_id(1).to(tl.int64)
    local_offs = tl.arange(0, BLOCK_V)
    offs = blk * BLOCK_V + local_offs.to(tl.int64)
    valid = offs < vocab_size

    x = tl.load(
        bias_ptr + row * bias_stride_r + offs * bias_stride_v,
        mask=valid,
        other=float("-inf"),
    ).to(tl.float32)
    if HAS_BASE:
        b = row // n_par
        base = tl.load(
            base_ptr + b * base_stride_b + offs * base_stride_v,
            mask=valid,
            other=0.0,
        ).to(tl.float32)
        x = x + base
    x = tl.where(valid, x, float("-inf"))

    bmax, bexcl = _max_and_excl_sumexp(x)
    tl.store(lmax_ptr + row * lmax_stride + blk, bmax)
    tl.store(lexcl_ptr + row * lexcl_stride + blk, bexcl)

    # Sanitize NaN for top-K selection (bmax already propagated NaN for LSE).
    x_sel = tl.where(x == x, x, float("-inf"))
    picked = ~valid
    for ki in tl.static_range(K):
        avail = ~picked
        cand = tl.where(avail, x_sel, float("-inf"))
        best_v, rel_i = tl.max(
            cand, axis=0, return_indices=True, return_indices_tie_break_left=True
        )
        has_avail, fallback_i = tl.max(
            avail.to(tl.int32),
            axis=0,
            return_indices=True,
            return_indices_tie_break_left=True,
        )
        has_finite = best_v > float("-inf")
        has_one = has_finite | (has_avail > 0)
        pick_i = tl.where(has_finite, rel_i, fallback_i)
        gidx = tl.where(has_one, blk * BLOCK_V + pick_i.to(tl.int64), -1)
        slot = blk * K + ki
        tl.store(
            blk_topv_ptr + row * blk_topv_stride + slot,
            tl.where(has_finite, best_v, float("-inf")),
        )
        tl.store(blk_topi_ptr + row * blk_topi_stride + slot, gidx)
        picked = picked | (local_offs == pick_i)


@triton.jit
def _fused_topk_lse_reduce(
    lmax_ptr,
    lmax_stride,
    lexcl_ptr,
    lexcl_stride,
    blk_topv_ptr,
    blk_topv_stride,
    blk_topi_ptr,
    blk_topi_stride,
    out_topv_ptr,
    out_topv_stride,
    out_topi_ptr,
    out_topi_stride,
    num_blocks,
    K: tl.constexpr,
    PADDED_BLOCKS: tl.constexpr,
    PADDED_CANDS: tl.constexpr,
):
    """Reduce per-block LSE and top-K candidates into exact top-K log-probs."""
    row = tl.program_id(0).to(tl.int64)
    boffs = tl.arange(0, PADDED_BLOCKS)
    bm = boffs < num_blocks
    bmax = tl.load(lmax_ptr + row * lmax_stride + boffs, mask=bm, other=float("-inf"))
    bexcl = tl.load(lexcl_ptr + row * lexcl_stride + boffs, mask=bm, other=0.0)
    has_nan = tl.sum(tl.where(bm & (bmax != bmax), 1, 0), axis=0) > 0
    safe_max, excl, finite = _reduce_excl_sumexp(bmax, bexcl, boffs, bm)
    finite = finite & (~has_nan) & (safe_max < float("inf"))
    lse_c = tldevice.log1p(tl.maximum(excl, 0.0))

    num_cands = num_blocks * K
    coffs = tl.arange(0, PADDED_CANDS)
    cm = coffs < num_cands
    cv = tl.load(
        blk_topv_ptr + row * blk_topv_stride + coffs, mask=cm, other=float("-inf")
    )
    ci = tl.load(blk_topi_ptr + row * blk_topi_stride + coffs, mask=cm, other=-1)
    picked = (~cm) | (ci < 0)

    for ki in tl.static_range(K):
        avail = ~picked
        cand = tl.where(avail, cv, float("-inf"))
        best_v, best_slot = tl.max(
            cand, axis=0, return_indices=True, return_indices_tie_break_left=True
        )
        _, fallback_slot = tl.max(
            avail.to(tl.int32),
            axis=0,
            return_indices=True,
            return_indices_tie_break_left=True,
        )
        has_finite = best_v > float("-inf")
        pick_slot = tl.where(has_finite, best_slot, fallback_slot)
        true_v = tl.where(has_finite, best_v, float("-inf"))
        true_i = tl.max(tl.where(coffs == pick_slot, ci, -1), axis=0)
        lp = tl.where(finite, tl.minimum(true_v - safe_max - lse_c, 0.0), float("-inf"))
        tl.store(out_topv_ptr + row * out_topv_stride + ki, lp)
        tl.store(out_topi_ptr + row * out_topi_stride + ki, true_i)
        picked = picked | (coffs == pick_slot)


def _topk_log_probs(
    logits: torch.Tensor,
    k: int,
    *,
    base_step: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Cancellation-free FP32 top-k log-probs with optional fused `base + bias`."""
    orig_shape, vocab = logits.shape[:-1], logits.shape[-1]
    block_v = 4096
    num_blocks = triton.cdiv(vocab, block_v) if vocab > 0 else 0
    if (
        logits.device.type != "cpu"
        and logits.numel() > 0
        and 1 <= k <= 8
        and vocab >= k
        and triton.next_power_of_2(num_blocks * k) <= 4096
    ):
        flat = logits.reshape(-1, vocab)
        num_rows = flat.shape[0]
        has_base = base_step is not None
        if has_base:
            assert base_step is not None and logits.ndim == 3
            assert base_step.shape == (logits.shape[0], vocab)
            n_par = logits.shape[1]
            base_arg = base_step
        else:
            n_par = 1
            base_arg = flat
        lmax = torch.empty(
            (num_rows, num_blocks), dtype=torch.float32, device=logits.device
        )
        lexcl = torch.empty_like(lmax)
        blk_topv = torch.empty(
            (num_rows, num_blocks * k), dtype=torch.float32, device=logits.device
        )
        blk_topi = torch.empty(
            (num_rows, num_blocks * k), dtype=torch.int64, device=logits.device
        )
        out_topv = torch.empty((num_rows, k), dtype=torch.float32, device=logits.device)
        out_topi = torch.empty((num_rows, k), dtype=torch.int64, device=logits.device)
        _fused_add_topk_lse_pass1[(num_rows, num_blocks)](
            base_arg,
            base_arg.stride(0),
            base_arg.stride(1),
            flat,
            flat.stride(0),
            flat.stride(1),
            lmax,
            lmax.stride(0),
            lexcl,
            lexcl.stride(0),
            blk_topv,
            blk_topv.stride(0),
            blk_topi,
            blk_topi.stride(0),
            n_par,
            vocab,
            BLOCK_V=block_v,
            K=k,
            HAS_BASE=has_base,
        )
        _fused_topk_lse_reduce[(num_rows,)](
            lmax,
            lmax.stride(0),
            lexcl,
            lexcl.stride(0),
            blk_topv,
            blk_topv.stride(0),
            blk_topi,
            blk_topi.stride(0),
            out_topv,
            out_topv.stride(0),
            out_topi,
            out_topi.stride(0),
            num_blocks,
            K=k,
            PADDED_BLOCKS=max(16, triton.next_power_of_2(num_blocks)),
            PADDED_CANDS=max(16, triton.next_power_of_2(num_blocks * k)),
        )
        return out_topv.view(*orig_shape, k), out_topi.view(*orig_shape, k)

    row_fp32 = (
        logits.float() + base_step.unsqueeze(1).float()
        if base_step is not None
        else logits.float()
    )
    top_logits, topi = torch.topk(row_fp32, k, dim=-1)
    row_max = row_fp32.amax(dim=-1, keepdim=True)
    finite_max = torch.isfinite(row_max)
    safe_max = torch.where(finite_max, row_max, torch.zeros_like(row_max))
    is_max = row_fp32 == safe_max
    excl = (
        torch.where(is_max, 0.0, torch.exp(row_fp32 - safe_max)).sum(
            dim=-1, keepdim=True
        )
        + (is_max.sum(dim=-1, keepdim=True, dtype=torch.float32) - 1.0)
    ).clamp_min(0.0)
    lse_centered = torch.log1p(excl)
    topv = torch.where(
        finite_max,
        (top_logits - safe_max - lse_centered).clamp_max(0.0),
        torch.full_like(top_logits, float("-inf"), dtype=torch.float32),
    )
    return topv, topi


@functools.cache
def _get_tree_calib_layout(
    widths: tuple[int, ...],
    max_parents: int | None,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached `(pool_cell_id, pool_sib_group, pool_depth)` int32 tensors."""
    step_specs = markov_tree_step_specs(widths, max_parents=max_parents)
    cell_ids: list[int] = []
    sib_groups: list[int] = []
    depths: list[int] = []
    cell_base = sib_gid = 0
    for depth_idx, (_, n_par, k_ch, _, _) in enumerate(step_specs):
        cell_ids.extend(cell_base + rank for _ in range(n_par) for rank in range(k_ch))
        sib_groups.extend(sib_gid + p for p in range(n_par) for _ in range(k_ch))
        depths.extend([depth_idx] * (n_par * k_ch))
        cell_base += k_ch
        sib_gid += n_par
    packed = torch.tensor(
        (cell_ids, sib_groups, depths), dtype=torch.int32, device=device
    )
    return packed[0], packed[1], packed[2]


@triton.jit
def _calibrate_and_permute_tree_kernel(
    all_raw_edge_lp_ptr,
    stride_raw_b,
    all_toks_ptr,
    stride_tok_b,
    all_par_ptr,
    stride_par_b,
    top_pidx_ptr,
    stride_top_b,
    calib_slope_ptr,
    calib_intercepts_ptr,
    d2t_ptr,
    pool_cell_id_ptr,
    pool_sib_group_ptr,
    pool_depth_ptr,
    req_idx_ptr,
    req_idx_stride,
    temp_ptr,
    out_toks_ptr,
    stride_out_tok_b,
    out_parents_ptr,
    stride_out_par_b,
    out_scores_ptr,
    stride_out_score_b,
    out_feats_ptr,
    stride_out_feat_b,
    out_preds_ptr,
    stride_out_pred_b,
    out_cells_ptr,
    stride_out_cell_b,
    temp_num_rows,
    obs_num_rows,
    P: tl.constexpr,
    M: tl.constexpr,
    P_PAD: tl.constexpr,
    M_PAD: tl.constexpr,
    NUM_DEPTHS: tl.constexpr,
    BASE_NUM_CELLS: tl.constexpr,
    HAS_D2T: tl.constexpr,
    HAS_REQ_IDX: tl.constexpr,
    HAS_TEMP: tl.constexpr,
    MULTI_SLOPE: tl.constexpr,
    SCATTER_OBS: tl.constexpr,
    MAX_LOG_ODDS: tl.constexpr,
):
    """Fused post-selection calibration, stable permutation, parent remap, and
    direct scatter to persistent estimator slots (`P <= 64, M <= 64`)."""
    b = tl.program_id(0).to(tl.int64)
    u = tl.arange(0, P_PAD)
    u_mask = u < P
    pos_inf = tl.full((), float("inf"), tl.float32)
    neg_inf = tl.full((), float("-inf"), tl.float32)

    # 1. Resolve per-request greedy/stochastic bank and load raw FP32 edge lp.
    req_state = (
        tl.load(req_idx_ptr + b * req_idx_stride).to(tl.int64) if HAS_REQ_IDX else b
    )
    if HAS_TEMP:
        temp_valid = (req_state >= 0) & (req_state < temp_num_rows)
        safe_temp_idx = tl.where(temp_valid, req_state, 0)
        req_temp = tl.load(temp_ptr + safe_temp_idx, mask=temp_valid, other=0.0).to(
            tl.float32
        )
        is_stoch = temp_valid & (req_temp > 0.0)
        cell_off = tl.where(is_stoch, BASE_NUM_CELLS, 0)
    else:
        cell_off = tl.zeros((), dtype=tl.int32)

    raw_lp = tl.load(
        all_raw_edge_lp_ptr + b * stride_raw_b + u, mask=u_mask, other=0.0
    ).to(tl.float32)
    valid = u_mask & (tl.abs(raw_lp) < pos_inf)
    log_q = tl.minimum(tl.where(valid, raw_lp, -1.0), 0.0)
    one_minus_q = tl.maximum(-tldevice.expm1(log_q), 1.0e-38)
    feat = tl.minimum(
        tl.maximum(log_q - tl.log(one_minus_q), -MAX_LOG_ODDS),
        MAX_LOG_ODDS,
    )
    feat = tl.where(valid, feat, 0.0)

    cell_id = tl.load(pool_cell_id_ptr + u, mask=u_mask, other=0) + cell_off
    slope_idx = tl.where(cell_off > 0, 1, 0) if MULTI_SLOPE else 0
    slope = tl.load(calib_slope_ptr + slope_idx).to(tl.float32)
    beta = tl.load(calib_intercepts_ptr + cell_id, mask=u_mask, other=0.0).to(
        tl.float32
    )
    z = slope * feat + beta
    eff_pred = tl.where(valid, tl.sigmoid(z), 0.0)

    # Simplex-normalize across ALL expanded siblings sharing the same parent.
    sib_grp = tl.load(pool_sib_group_ptr + u, mask=u_mask, other=-1)
    same_sib = (sib_grp[:, None] == sib_grp[None, :]) & u_mask[None, :]
    sib_sum = tl.maximum(
        tl.sum(tl.where(same_sib, eff_pred[None, :], 0.0), axis=1), 1.0
    )
    pred_simplex = eff_pred / sib_sum

    log_sig_z = tl.minimum(z, 0.0) - tldevice.log1p(tl.exp(-tl.abs(z)))
    log_alpha = tl.where(
        sib_sum > 1.0, tl.log(tl.maximum(pred_simplex, 1.0e-38)), log_sig_z
    )
    log_alpha = tl.where(valid, tl.minimum(log_alpha, 0.0), neg_inf)
    cell_out_pool = tl.where(valid, cell_id, -1)

    # 2. Accumulate calibrated FP32 log-survival strictly by depth.
    par_pool = tl.load(all_par_ptr + b * stride_par_b + u, mask=u_mask, other=-1).to(
        tl.int32
    )
    node_depth = tl.load(pool_depth_ptr + u, mask=u_mask, other=-1)
    cum_lp = tl.where(node_depth == 0, log_alpha, 0.0)
    par_match = (par_pool[:, None] == u[None, :]) & u_mask[None, :]
    for d in tl.static_range(1, NUM_DEPTHS):
        par_lp = tl.sum(tl.where(par_match, cum_lp[None, :], 0.0), axis=1)
        cand_lp = tl.minimum(par_lp + log_alpha, par_lp)
        cand_lp = tl.where(cand_lp == cand_lp, tl.minimum(cand_lp, 0.0), neg_inf)
        cum_lp = tl.where(node_depth == d, cand_lp, cum_lp)

    # 3. Stable descending lexicographic rank over selected top-M nodes.
    m = tl.arange(0, M_PAD)
    m_mask = m < M
    sel_pidx = tl.load(top_pidx_ptr + b * stride_top_b + m, mask=m_mask, other=-1).to(
        tl.int32
    )
    sel_match = (sel_pidx[:, None] == u[None, :]) & u_mask[None, :]
    sel_lp = tl.sum(tl.where(sel_match, cum_lp[None, :], 0.0), axis=1)

    lp_i, lp_j = sel_lp[:, None], sel_lp[None, :]
    precedes = m_mask[None, :] & (
        (lp_j > lp_i) | ((lp_j == lp_i) & (m[None, :] < m[:, None]))
    )
    rank = tl.sum(precedes.to(tl.int32), axis=1)

    # 4. Remap pool parents to output vnode IDs (root=0, sorted drafts=1..M).
    sel_par_pool = tl.load(
        all_par_ptr + b * stride_par_b + sel_pidx, mask=m_mask, other=-1
    ).to(tl.int32)
    par_eq = m_mask[None, :] & (sel_par_pool[:, None] == sel_pidx[None, :])
    mapped_par = tl.where(
        sel_par_pool < 0,
        0,
        tl.sum(tl.where(par_eq, (rank + 1)[None, :], 0), axis=1),
    )

    # 5. Gather tokens/features/preds/cells, apply d2t once, scatter to rank.
    sel_tok = tl.load(all_toks_ptr + b * stride_tok_b + sel_pidx, mask=m_mask, other=0)
    if HAS_D2T:
        sel_tok = tl.load(d2t_ptr + sel_tok, mask=m_mask, other=0)
    # Record unnormalized one-vs-rest sigmoid(z) for exact Bernoulli IRLS
    # gradients; pred_simplex is used only for tree arrival-probability ranking.
    pred_out = tl.where(valid, eff_pred, 0.5)
    sel_feat = tl.sum(tl.where(sel_match, feat[None, :], 0.0), axis=1)
    sel_pred = tl.sum(tl.where(sel_match, pred_out[None, :], 0.0), axis=1)
    sel_cell = tl.sum(tl.where(sel_match, cell_out_pool[None, :], 0), axis=1)
    sel_score = tl.where(
        sel_lp > neg_inf, tl.minimum(tl.maximum(tl.exp(sel_lp), 0.0), 1.0), 0.0
    )

    tl.store(
        out_toks_ptr + b * stride_out_tok_b + rank,
        sel_tok.to(out_toks_ptr.dtype.element_ty),
        mask=m_mask,
    )
    tl.store(out_parents_ptr + b * stride_out_par_b, -1)
    tl.store(out_parents_ptr + b * stride_out_par_b + 1 + rank, mapped_par, mask=m_mask)
    tl.store(out_scores_ptr + b * stride_out_score_b + rank, sel_score, mask=m_mask)
    obs_in_bounds = (req_state >= 0) & (req_state < obs_num_rows)
    obs_row = tl.where(obs_in_bounds, req_state, 0) if SCATTER_OBS else b
    obs_mask = m_mask & obs_in_bounds if SCATTER_OBS else m_mask
    tl.store(
        out_feats_ptr + obs_row * stride_out_feat_b + rank, sel_feat, mask=obs_mask
    )
    tl.store(
        out_preds_ptr + obs_row * stride_out_pred_b + rank, sel_pred, mask=obs_mask
    )
    tl.store(
        out_cells_ptr + obs_row * stride_out_cell_b + rank, sel_cell, mask=obs_mask
    )


def _finalize_tree_proposal(
    all_toks: torch.Tensor,
    all_par: torch.Tensor,
    final_pidx: torch.Tensor,
    final_lp: torch.Tensor,
    d2t_scatter_index: torch.Tensor | None,
    *,
    out_draft_tokens: torch.Tensor | None = None,
    out_parents: torch.Tensor | None = None,
    out_node_scores: torch.Tensor | None = None,
) -> TreeSpecProposal:
    """Gather selected nodes in final order, remap parents, and copy outputs."""
    B, p_total = all_toks.shape
    num_drafts = final_pidx.shape[1]
    device = all_toks.device

    draft_tokens = torch.gather(all_toks, 1, final_pidx)
    if d2t_scatter_index is not None:
        draft_tokens = d2t_scatter_index[draft_tokens]
    raw_parents = torch.gather(all_par, 1, final_pidx)

    pidx_to_vnode = torch.zeros((B, p_total), dtype=torch.int32, device=device)
    vnode_ids = (
        torch.arange(1, num_drafts + 1, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(B, -1)
    )
    pidx_to_vnode.scatter_(1, final_pidx, vnode_ids)

    safe_par = raw_parents.clamp_min(0)
    mapped_par = torch.gather(pidx_to_vnode, 1, safe_par)
    mapped_par = torch.where(raw_parents < 0, torch.zeros_like(mapped_par), mapped_par)

    parents = (
        out_parents
        if out_parents is not None
        else torch.empty((B, num_drafts + 1), dtype=torch.int32, device=device)
    )
    parents[:, 0] = -1
    parents[:, 1:] = mapped_par
    node_scores = torch.exp(final_lp).clamp(0.0, 1.0)

    if out_draft_tokens is not None:
        out_draft_tokens.copy_(draft_tokens)
        draft_tokens = out_draft_tokens
    if out_node_scores is not None:
        out_node_scores.copy_(node_scores)
        node_scores = out_node_scores

    return TreeSpecProposal(
        draft_tokens=draft_tokens,
        parent_indices=parents,
        node_scores=node_scores,
    )


def _validate_scatter_obs_contract(
    *,
    num_reqs: int,
    num_drafts: int,
    device: torch.device,
    req_idx_mapping: torch.Tensor | None,
    temperature_by_state: torch.Tensor | None,
    out_node_features: torch.Tensor | None,
    out_node_edge_preds: torch.Tensor | None,
    out_node_cell_ids: torch.Tensor | None,
) -> int:
    """Host-only metadata check (zero GPU sync) for scatter_obs_by_req_idx=True."""
    if req_idx_mapping is None:
        raise ValueError("scatter_obs_by_req_idx=True requires req_idx_mapping.")
    if (
        req_idx_mapping.ndim != 1
        or req_idx_mapping.device != device
        or req_idx_mapping.dtype not in (torch.int32, torch.int64)
        or req_idx_mapping.shape[0] < num_reqs
    ):
        raise ValueError(
            "scatter_obs_by_req_idx=True requires 1D int32/int64 req_idx_mapping "
            f"on {device} with len >= {num_reqs}, got shape="
            f"{tuple(req_idx_mapping.shape)} dtype={req_idx_mapping.dtype} "
            f"device={req_idx_mapping.device}."
        )
    if (
        out_node_features is None
        or out_node_edge_preds is None
        or out_node_cell_ids is None
    ):
        raise ValueError(
            "scatter_obs_by_req_idx=True requires preallocated "
            "out_node_features, out_node_edge_preds, and out_node_cell_ids "
            "buffers sized for persistent request-state slots."
        )
    expected = (
        ("out_node_features", out_node_features, torch.float32),
        ("out_node_edge_preds", out_node_edge_preds, torch.float32),
        ("out_node_cell_ids", out_node_cell_ids, torch.int32),
    )
    obs_rows: list[int] = []
    for name, buf, exp_dtype in expected:
        if (
            buf.ndim != 2
            or buf.device != device
            or buf.dtype != exp_dtype
            or buf.shape[1] < num_drafts
            or buf.stride(1) != 1
            or (buf.shape[0] > 1 and abs(buf.stride(0)) < num_drafts)
        ):
            raise ValueError(
                f"{name} must be a non-overlapping 2D {exp_dtype} tensor on "
                f"{device} with cols >= {num_drafts} and stride(1) == 1, got "
                f"shape={tuple(buf.shape)} stride={buf.stride()} "
                f"dtype={buf.dtype} device={buf.device}."
            )
        obs_rows.append(int(buf.shape[0]))
    obs_cap = min(obs_rows)
    if temperature_by_state is not None:
        if temperature_by_state.ndim != 1 or temperature_by_state.device != device:
            raise ValueError(
                "temperature_by_state must be a 1D tensor on "
                f"{device}, got shape={tuple(temperature_by_state.shape)} "
                f"device={temperature_by_state.device}."
            )
        if obs_cap < int(temperature_by_state.shape[0]):
            raise ValueError(
                "scatter_obs_by_req_idx=True observation buffers have fewer "
                f"state rows ({obs_cap}) than temperature_by_state "
                f"({temperature_by_state.shape[0]})."
            )
    return obs_cap


def _calibrate_and_permute_tree_triton(
    all_raw_edge_lp: torch.Tensor,
    all_toks: torch.Tensor,
    all_par: torch.Tensor,
    top_pidx: torch.Tensor,
    calib_slope: torch.Tensor,
    calib_intercepts: torch.Tensor,
    widths: tuple[int, ...],
    d2t_scatter_index: torch.Tensor | None = None,
    *,
    max_parents: int | None = None,
    req_idx_mapping: torch.Tensor | None = None,
    temperature_by_state: torch.Tensor | None = None,
    base_num_cells: int = 0,
    scatter_obs_by_req_idx: bool = False,
    out_draft_tokens: torch.Tensor | None = None,
    out_parents: torch.Tensor | None = None,
    out_node_scores: torch.Tensor | None = None,
    out_node_features: torch.Tensor | None = None,
    out_node_edge_preds: torch.Tensor | None = None,
    out_node_cell_ids: torch.Tensor | None = None,
) -> TreeSpecProposal:
    """Launch fused single-CTA-per-request tree calibration & permutation kernel."""
    B, p_total = all_toks.shape
    num_drafts = top_pidx.shape[1]
    device = all_toks.device

    obs_num_rows = (
        _validate_scatter_obs_contract(
            num_reqs=B,
            num_drafts=num_drafts,
            device=device,
            req_idx_mapping=req_idx_mapping,
            temperature_by_state=temperature_by_state,
            out_node_features=out_node_features,
            out_node_edge_preds=out_node_edge_preds,
            out_node_cell_ids=out_node_cell_ids,
        )
        if scatter_obs_by_req_idx
        else B
    )
    if base_num_cells < 0:
        raise ValueError(f"base_num_cells must be >= 0, got {base_num_cells}")
    if calib_slope.numel() < 1:
        raise ValueError("calib_slope must contain at least 1 element.")
    step_specs = markov_tree_step_specs(widths, max_parents=max_parents)
    num_cells = sum(s[2] for s in step_specs)
    use_temp_bank = temperature_by_state is not None and base_num_cells > 0
    if use_temp_bank and base_num_cells < num_cells:
        raise ValueError(
            f"base_num_cells ({base_num_cells}) must be >= num_cells ({num_cells}) "
            f"for widths={widths} to avoid bank overlap."
        )
    required_cells = (base_num_cells + num_cells) if use_temp_bank else num_cells
    if calib_intercepts.numel() < required_cells:
        raise ValueError(
            f"calib_intercepts has {calib_intercepts.numel()} elements, but "
            f"widths={widths} (base_num_cells={base_num_cells}) requires "
            f">= {required_cells}."
        )
    temp_num_rows = (
        int(temperature_by_state.shape[0]) if temperature_by_state is not None else 0
    )

    def _out(buf: torch.Tensor | None, cols: int, dtype: torch.dtype) -> torch.Tensor:
        if buf is not None:
            assert buf.stride(-1) == 1
            return buf
        return torch.empty((B, cols), dtype=dtype, device=device)

    tok_dtype = (
        d2t_scatter_index.dtype if d2t_scatter_index is not None else all_toks.dtype
    )
    draft_tokens = _out(out_draft_tokens, num_drafts, tok_dtype)
    parents = _out(out_parents, num_drafts + 1, torch.int32)
    node_scores = _out(out_node_scores, num_drafts, torch.float32)
    node_features = _out(out_node_features, num_drafts, torch.float32)
    node_edge_preds = _out(out_node_edge_preds, num_drafts, torch.float32)
    node_cell_ids = _out(out_node_cell_ids, num_drafts, torch.int32)
    if B > 0:
        pool_cell_id, pool_sib_group, pool_depth = _get_tree_calib_layout(
            widths, max_parents, device
        )
        assert pool_cell_id.shape[0] == p_total
        raw_lp = all_raw_edge_lp.contiguous()
        toks_c = all_toks.contiguous()
        par_c = all_par.contiguous()
        pidx_c = top_pidx.contiguous()
        slope_c = calib_slope.contiguous()
        intercepts_c = calib_intercepts.contiguous()
        d2t_arg = (
            d2t_scatter_index.contiguous() if d2t_scatter_index is not None else toks_c
        )
        req_idx_arg = req_idx_mapping if req_idx_mapping is not None else pool_cell_id
        temp_arg = (
            temperature_by_state.contiguous()
            if temperature_by_state is not None
            else slope_c
        )
        _calibrate_and_permute_tree_kernel[(B,)](
            raw_lp,
            raw_lp.stride(0),
            toks_c,
            toks_c.stride(0),
            par_c,
            par_c.stride(0),
            pidx_c,
            pidx_c.stride(0),
            slope_c,
            intercepts_c,
            d2t_arg,
            pool_cell_id,
            pool_sib_group,
            pool_depth,
            req_idx_arg,
            req_idx_mapping.stride(0) if req_idx_mapping is not None else 1,
            temp_arg,
            draft_tokens,
            draft_tokens.stride(0),
            parents,
            parents.stride(0),
            node_scores,
            node_scores.stride(0),
            node_features,
            node_features.stride(0),
            node_edge_preds,
            node_edge_preds.stride(0),
            node_cell_ids,
            node_cell_ids.stride(0),
            temp_num_rows,
            obs_num_rows,
            P=p_total,
            M=num_drafts,
            P_PAD=max(16, triton.next_power_of_2(p_total)),
            M_PAD=max(16, triton.next_power_of_2(num_drafts)),
            NUM_DEPTHS=len(widths) + 1,
            BASE_NUM_CELLS=int(base_num_cells),
            HAS_D2T=1 if d2t_scatter_index is not None else 0,
            HAS_REQ_IDX=1 if req_idx_mapping is not None else 0,
            HAS_TEMP=1 if temperature_by_state is not None else 0,
            MULTI_SLOPE=1
            if (
                calib_slope.numel() > 1
                and base_num_cells > 0
                and temperature_by_state is not None
            )
            else 0,
            SCATTER_OBS=1 if scatter_obs_by_req_idx else 0,
            MAX_LOG_ODDS=_MAX_LOG_ODDS,
        )
    return TreeSpecProposal(
        draft_tokens=draft_tokens,
        parent_indices=parents,
        node_scores=node_scores,
        node_features=node_features,
        node_edge_preds=node_edge_preds,
        node_cell_ids=node_cell_ids,
    )


def build_compact_markov_tree(
    base_logits: torch.Tensor,
    anchor_ids: torch.Tensor,
    markov_embed_fn: Callable[[torch.Tensor], torch.Tensor],
    markov_bias_fn: Callable[[torch.Tensor], torch.Tensor],
    num_drafts: int = 11,
    beam_widths: Sequence[int] = (3, 3, 2, 2),
    *,
    calib_slope: torch.Tensor | None = None,
    calib_intercepts: torch.Tensor | None = None,
    req_idx_mapping: torch.Tensor | None = None,
    temperature_by_state: torch.Tensor | None = None,
    base_num_cells: int = 0,
    scatter_obs_by_req_idx: bool = False,
    d2t_scatter_index: torch.Tensor | None = None,
    logit_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    out_draft_tokens: torch.Tensor | None = None,
    out_parents: torch.Tensor | None = None,
    out_node_scores: torch.Tensor | None = None,
    out_node_features: torch.Tensor | None = None,
    out_node_edge_preds: torch.Tensor | None = None,
    out_node_cell_ids: torch.Tensor | None = None,
) -> TreeSpecProposal:
    """Fixed-shape, zero-host-sync, graph-capturable Best-First Markov Tree Builder.

    Expands candidates using untempered Markov log-probs (`topo_edge <= 0`), then
    optionally scores/permutes the top-`M` set in a single fused Triton kernel
    (`pool_size <= 64`) so every prefix `0..k` is ancestor-closed (`0 <= par[u] < u`)
    with monotone calibrated survival scores.
    """
    if base_logits.ndim != 3:
        raise ValueError(
            f"base_logits must be 3D [B, K_blk, V], got {tuple(base_logits.shape)}"
        )
    B, K_blk, V = base_logits.shape
    widths = tuple(int(w) for w in beam_widths)
    if K_blk < 2 or len(widths) != K_blk - 1:
        raise ValueError(
            f"Expected K_blk = len(beam_widths) + 1 >= 2, got K_blk={K_blk}, {widths}"
        )
    if num_drafts < 1:
        raise ValueError(f"num_drafts ({num_drafts}) must be >= 1")
    step_specs = markov_tree_step_specs(widths, max_parents=num_drafts)
    pool_size = markov_tree_pool_size(widths, max_parents=num_drafts)
    if num_drafts > pool_size:
        raise ValueError(
            f"num_drafts ({num_drafts}) must be in [1, pool_size={pool_size}]"
        )
    if any(k_ch > V for _, _, k_ch, _, _ in step_specs):
        raise ValueError(f"Vocab size {V} smaller than beam child fanout")
    if (calib_slope is None) != (calib_intercepts is None):
        raise ValueError("calib_slope and calib_intercepts must be provided together")

    use_calib = calib_slope is not None
    device = base_logits.device
    if scatter_obs_by_req_idx and not use_calib:
        raise ValueError(
            "scatter_obs_by_req_idx=True requires calib_slope and calib_intercepts."
        )
    if use_calib:
        if pool_size > MAX_FUSED_TREE_AV_POOL_SIZE:
            raise ValueError(
                "Calibrated tree proposal building requires effective "
                f"pool_size <= {MAX_FUSED_TREE_AV_POOL_SIZE}, got {pool_size}."
            )
        if device.type == "cpu":
            raise ValueError(
                "Calibrated tree proposal building requires an accelerator device."
            )

    pool_toks: list[torch.Tensor] = []
    pool_topo_scores: list[torch.Tensor] = []
    pool_parent_pool_idx: list[torch.Tensor] = []
    pool_raw_edge_lp: list[torch.Tensor] = []

    beam_toks = anchor_ids.unsqueeze(1)
    beam_topo_lp = torch.zeros((B, 1), dtype=torch.float32, device=device)
    beam_pidx = torch.full((B, 1), -1, dtype=torch.int64, device=device)

    for step_idx, n_par, n_ch, pool_off, next_beam in step_specs:
        prev_ids = (
            d2t_scatter_index[beam_toks]
            if step_idx > 0 and d2t_scatter_index is not None
            else beam_toks
        )
        bias = markov_bias_fn(markov_embed_fn(prev_ids.reshape(B * n_par))).view(
            B, n_par, V
        )
        if logit_transform is None:
            topv, topi = _topk_log_probs(
                bias, n_ch, base_step=base_logits[:, step_idx, :]
            )
        else:
            logits = logit_transform(base_logits[:, step_idx : step_idx + 1, :] + bias)
            topv, topi = _topk_log_probs(logits, n_ch)
        topo_edge_lp = torch.nan_to_num(
            topv, nan=float("-inf"), neginf=float("-inf"), posinf=0.0
        ).clamp_max(0.0)

        par_topo_lp = beam_topo_lp.unsqueeze(-1).expand(B, n_par, n_ch)
        cand_topo_lp = (
            topo_edge_lp.reshape(B, n_ch)
            if step_idx == 0
            else torch.minimum(par_topo_lp + topo_edge_lp, par_topo_lp).reshape(
                B, n_par * n_ch
            )
        )
        cand_tok = topi.reshape(B, n_par * n_ch)
        cand_par = (
            beam_pidx.unsqueeze(-1).expand(B, n_par, n_ch).reshape(B, n_par * n_ch)
        )
        pool_toks.append(cand_tok)
        pool_topo_scores.append(cand_topo_lp)
        pool_parent_pool_idx.append(cand_par)
        if use_calib:
            pool_raw_edge_lp.append(topv.reshape(B, n_par * n_ch))

        if next_beam > 0:
            if n_par == 1:
                beam_toks, beam_topo_lp = (
                    cand_tok[:, :next_beam],
                    cand_topo_lp[:, :next_beam],
                )
                beam_pidx = (
                    torch.arange(
                        pool_off, pool_off + next_beam, dtype=torch.int64, device=device
                    )
                    .unsqueeze(0)
                    .expand(B, -1)
                )
            else:
                sel_v, sel_i = torch.topk(cand_topo_lp, next_beam, dim=-1)
                beam_toks = torch.gather(cand_tok, 1, sel_i)
                beam_topo_lp = sel_v
                beam_pidx = pool_off + sel_i

    all_toks = torch.cat(pool_toks, dim=1)
    all_topo_scores = torch.cat(pool_topo_scores, dim=1)
    all_par = torch.cat(pool_parent_pool_idx, dim=1)

    # Step 1: select the exact raw Markov M-node set in valid topological order.
    top_pidx = torch.argsort(-all_topo_scores, dim=-1, stable=True)[:, :num_drafts]
    if use_calib:
        assert calib_slope is not None and calib_intercepts is not None
        return _calibrate_and_permute_tree_triton(
            torch.cat(pool_raw_edge_lp, dim=1),
            all_toks,
            all_par,
            top_pidx,
            calib_slope,
            calib_intercepts,
            widths,
            d2t_scatter_index,
            max_parents=num_drafts,
            req_idx_mapping=req_idx_mapping,
            temperature_by_state=temperature_by_state,
            base_num_cells=base_num_cells,
            scatter_obs_by_req_idx=scatter_obs_by_req_idx,
            out_draft_tokens=out_draft_tokens,
            out_parents=out_parents,
            out_node_scores=out_node_scores,
            out_node_features=out_node_features,
            out_node_edge_preds=out_node_edge_preds,
            out_node_cell_ids=out_node_cell_ids,
        )

    return _finalize_tree_proposal(
        all_toks,
        all_par,
        top_pidx,
        torch.gather(all_topo_scores, 1, top_pidx),
        d2t_scatter_index,
        out_draft_tokens=out_draft_tokens,
        out_parents=out_parents,
        out_node_scores=out_node_scores,
    )
