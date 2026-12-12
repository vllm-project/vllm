# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSpark Markov-head zero-sync compact tree proposal builder."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch

from vllm.triton_utils import tl, tldevice, triton
from vllm.v1.worker.gpu.spec_decode.acceptance_estimator import (
    _max_and_excl_sumexp,
    _reduce_excl_sumexp,
)
from vllm.v1.worker.gpu.spec_decode.dspark.config import (
    markov_tree_pool_size,
    markov_tree_step_specs,
)
from vllm.v1.worker.gpu.spec_decode.tree_core import TreeSpecProposal

__all__ = [
    "build_compact_markov_tree",
    "markov_tree_pool_size",
    "markov_tree_step_specs",
]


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


def build_compact_markov_tree(
    base_logits: torch.Tensor,
    anchor_ids: torch.Tensor,
    markov_embed_fn: Callable[[torch.Tensor], torch.Tensor],
    markov_bias_fn: Callable[[torch.Tensor], torch.Tensor],
    num_drafts: int = 11,
    beam_widths: Sequence[int] = (3, 3, 2, 2),
    *,
    d2t_scatter_index: torch.Tensor | None = None,
    logit_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> TreeSpecProposal:
    """Fixed-shape, zero-host-sync, graph-capturable Best-First Markov Tree Builder."""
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
    pool_size = step_specs[-1][3] + step_specs[-1][1] * step_specs[-1][2]
    if num_drafts > pool_size:
        raise ValueError(
            f"num_drafts ({num_drafts}) must be in [1, pool_size={pool_size}]"
        )
    if any(k_ch > V for _, _, k_ch, _, _ in step_specs):
        raise ValueError(f"Vocab size {V} smaller than beam child fanout")

    device = base_logits.device
    pool_toks: list[torch.Tensor] = []
    pool_scores: list[torch.Tensor] = []
    pool_parent_pool_idx: list[torch.Tensor] = []

    beam_toks = anchor_ids.unsqueeze(1)
    beam_lp = torch.zeros((B, 1), dtype=torch.float32, device=device)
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
        edge_lp = torch.nan_to_num(
            topv, nan=float("-inf"), neginf=float("-inf"), posinf=0.0
        ).clamp_max(0.0)

        par_lp = beam_lp.unsqueeze(-1).expand(B, n_par, n_ch)
        cand_lp = (
            edge_lp.reshape(B, n_ch)
            if step_idx == 0
            else torch.minimum(par_lp + edge_lp, par_lp).reshape(B, n_par * n_ch)
        )
        cand_tok = topi.reshape(B, n_par * n_ch)
        cand_par = (
            beam_pidx.unsqueeze(-1).expand(B, n_par, n_ch).reshape(B, n_par * n_ch)
        )
        pool_toks.append(cand_tok)
        pool_scores.append(cand_lp)
        pool_parent_pool_idx.append(cand_par)

        if next_beam > 0:
            if n_par == 1:
                beam_toks, beam_lp = cand_tok[:, :next_beam], cand_lp[:, :next_beam]
                beam_pidx = (
                    torch.arange(
                        pool_off, pool_off + next_beam, dtype=torch.int64, device=device
                    )
                    .unsqueeze(0)
                    .expand(B, -1)
                )
            else:
                sel_v, sel_i = torch.topk(cand_lp, next_beam, dim=-1)
                beam_toks = torch.gather(cand_tok, 1, sel_i)
                beam_lp = sel_v
                beam_pidx = pool_off + sel_i

    all_toks = torch.cat(pool_toks, dim=1)
    all_scores = torch.cat(pool_scores, dim=1)
    all_par = torch.cat(pool_parent_pool_idx, dim=1)

    # Stable descending sort preserves shallower pool order -> 0 <= parent[u] < u.
    top_pidx = torch.argsort(-all_scores, dim=-1, stable=True)[:, :num_drafts]
    draft_tokens = torch.gather(all_toks, 1, top_pidx)
    if d2t_scatter_index is not None:
        draft_tokens = d2t_scatter_index[draft_tokens]
    raw_parents = torch.gather(all_par, 1, top_pidx)

    pidx_to_vnode = torch.zeros(
        (B, all_toks.shape[1]), dtype=torch.int32, device=device
    )
    vnode_ids = (
        torch.arange(1, num_drafts + 1, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(B, -1)
    )
    pidx_to_vnode.scatter_(1, top_pidx, vnode_ids)
    mapped_par = torch.where(
        raw_parents < 0, 0, torch.gather(pidx_to_vnode, 1, raw_parents.clamp_min(0))
    )

    parents = torch.empty((B, num_drafts + 1), dtype=torch.int32, device=device)
    parents[:, 0] = -1
    parents[:, 1:] = mapped_par
    return TreeSpecProposal(draft_tokens=draft_tokens, parent_indices=parents)
