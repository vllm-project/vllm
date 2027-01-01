# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Calibrated best-first draft tree builder for DFlash-2 speculation.

Builds a probability-optimal tree (Tree-16 by default for 15 speculative
tokens) directly on GPU using Triton with zero host synchronization so draft
proposal stays inside FULL CUDA graphs.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

from vllm.triton_utils import tl, triton

UNUSED_TREE_PARENT = -2
MAX_TREE_SIZE = 63
MAX_SELECTOR_TOP_K = 63


@triton.jit
def _dflash2_softmax_lattice_kernel(
    scores_ptr,
    candidate_ptr,
    prob_lattice_ptr,
    vocab_size,
    inv_tau,
    NUM_STEPS: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pos = tl.program_id(0)
    step = pos % NUM_STEPS
    p_offs = tl.arange(0, BLOCK_K)[:, None]
    c_offs = tl.arange(0, BLOCK_K)[None, :]
    c_mask = c_offs < TOP_K
    p_mask = (p_offs < TOP_K) & ((step > 0) | (p_offs == 0))

    cand_ids = tl.load(candidate_ptr + pos * TOP_K + c_offs, mask=c_mask, other=-1)
    cand_ok = c_mask & (cand_ids >= 0) & (cand_ids < vocab_size)

    score_offs = (pos * TOP_K + p_offs) * TOP_K + c_offs
    raw = tl.load(
        scores_ptr + score_offs,
        mask=p_mask & c_mask,
        other=float("-inf"),
    ).to(tl.float32)
    is_finite = (raw == raw) & (tl.abs(raw) < float("inf"))
    ok = p_mask & cand_ok & is_finite

    z = tl.where(ok, raw * inv_tau, float("-inf"))
    mx = tl.max(z, axis=1)
    valid_any = tl.sum(ok.to(tl.int32), axis=1) > 0
    safe_mx = tl.where(valid_any, mx, 0.0)
    exps = tl.where(ok, tl.exp(z - safe_mx[:, None]), 0.0)
    row_sum = tl.sum(exps, axis=1)
    inv_sum = tl.where(row_sum > 0.0, 1.0 / row_sum, 0.0)
    # Mark invalid entries with -1.0 so valid underflowed 0.0 remains eligible.
    probs = tl.where(ok, exps * inv_sum[:, None], -1.0)
    tl.store(prob_lattice_ptr + score_offs, probs, mask=p_mask & c_mask)


@triton.jit
def _dflash2_select_tree_kernel(
    prob_lattice_ptr,
    candidate_ptr,
    anchor_ptr,
    req_state_ptr,
    draft_tokens_ptr,
    draft_stride,
    spec_tree_parents_ptr,
    parents_stride,
    anchor_stride,
    vocab_size,
    gamma,
    NUM_STEPS: tl.constexpr,
    TREE_SIZE: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_T: tl.constexpr,
    UNUSED_PARENT: tl.constexpr = -2,
):
    req = tl.program_id(0)
    req_state = tl.load(req_state_ptr + req * NUM_STEPS)
    if req_state < 0:
        # Inert CUDA graph padding row: leave request-state parents untouched.
        return

    anchor_raw = tl.load(anchor_ptr + req * anchor_stride).to(tl.int32)
    safe_anchor = tl.where((anchor_raw >= 0) & (anchor_raw < vocab_size), anchor_raw, 0)

    t_offs = tl.arange(0, BLOCK_T)
    k_offs = tl.arange(0, BLOCK_K)
    k_mask = k_offs < TOP_K

    node_token = tl.where(t_offs == 0, safe_anchor, 0).to(tl.int32)
    node_parent = tl.where(t_offs == 0, -1, UNUSED_PARENT).to(tl.int32)
    node_depth = tl.where(t_offs == 0, 0, 1).to(tl.int32)
    node_prob = tl.where(t_offs == 0, 1.0, 0.0).to(tl.float32)
    node_cand = tl.full([BLOCK_T], -1, dtype=tl.int32)
    node_expanded = tl.zeros([BLOCK_T], dtype=tl.int64)

    for step in range(1, TREE_SIZE):
        best_found = tl.full([], 0, dtype=tl.int32)
        best_score = tl.full([], -1.0, dtype=tl.float32)
        best_u = tl.full([], 0, dtype=tl.int32)
        best_c = tl.full([], 0, dtype=tl.int32)
        best_id = tl.full([], 0, dtype=tl.int32)

        for u in range(0, step):
            u_mask = t_offs == u
            u_parent = tl.sum(tl.where(u_mask, node_parent, 0))
            d = tl.sum(tl.where(u_mask, node_depth, 0))
            np_u = tl.sum(tl.where(u_mask, node_prob, 0.0))
            pc = tl.sum(tl.where(u_mask, node_cand, 0))
            exp_u = tl.sum(tl.where(u_mask, node_expanded, 0))

            active = (u_parent != UNUSED_PARENT) & (d < NUM_STEPS)
            row_idx = (req * NUM_STEPS + d) * TOP_K
            cand_ids = tl.load(
                candidate_ptr + row_idx + k_offs,
                mask=k_mask & active,
                other=-1,
            ).to(tl.int32)
            pred_row = tl.where(d == 0, 0, pc)
            prob_base = ((req * NUM_STEPS + d) * TOP_K + pred_row) * TOP_K
            trans = tl.load(
                prob_lattice_ptr + prob_base + k_offs,
                mask=k_mask & active,
                other=-1.0,
            )
            not_exp = ((exp_u >> k_offs.to(tl.int64)) & 1) == 0
            valid_c = (
                k_mask
                & active
                & not_exp
                & (trans >= 0.0)
                & (cand_ids >= 0)
                & (cand_ids < vocab_size)
            )
            sc = tl.where(valid_c, np_u * trans * gamma, -1.0)
            u_max = tl.max(sc, axis=0)
            # Break ties within a parent by lowest token ID, and across
            # parents by smaller parent index (strict > while u ascends).
            is_tie = valid_c & (sc == u_max) & (u_max >= 0.0)
            u_best_id = tl.min(tl.where(is_tie, cand_ids, 2147483647), axis=0)
            u_best_c = tl.min(
                tl.where(is_tie & (cand_ids == u_best_id), k_offs, BLOCK_K),
                axis=0,
            )
            take = (u_max >= 0.0) & ((best_found == 0) | (u_max > best_score))
            best_found = tl.where(take, 1, best_found)
            best_score = tl.where(take, u_max, best_score)
            best_u = tl.where(take, u, best_u)
            best_c = tl.where(take, u_best_c, best_c)
            best_id = tl.where(take, u_best_id, best_id)

        if best_found != 0:
            parent_d = tl.sum(tl.where(t_offs == best_u, node_depth, 0))
            step_mask = t_offs == step
            node_token = tl.where(step_mask, best_id, node_token)
            node_parent = tl.where(step_mask, best_u, node_parent)
            node_depth = tl.where(step_mask, parent_d + 1, node_depth)
            node_prob = tl.where(step_mask, best_score, node_prob)
            node_cand = tl.where(step_mask, best_c, node_cand)
            bit_c = tl.full([], 1, dtype=tl.int64) << best_c.to(tl.int64)
            node_expanded = tl.where(
                t_offs == best_u, node_expanded | bit_c, node_expanded
            )

    draft_mask = (t_offs >= 1) & (t_offs < TREE_SIZE)
    tl.store(
        draft_tokens_ptr + req * draft_stride + (t_offs - 1),
        node_token.to(tl.int64),
        mask=draft_mask,
    )
    tl.store(
        spec_tree_parents_ptr + req_state * parents_stride + t_offs,
        node_parent,
        mask=t_offs < TREE_SIZE,
    )


class CalibratedTreeBuilder:
    """Persistent GPU workspace for calibrated DFlash-2 best-first trees."""

    def __init__(
        self,
        max_num_reqs: int,
        num_steps: int,
        top_k: int,
        vocab_size: int,
        device: torch.device,
    ) -> None:
        tree_size = num_steps + 1
        if tree_size > MAX_TREE_SIZE:
            raise ValueError(
                f"DFlash-2 tree builder supports at most {MAX_TREE_SIZE} nodes, "
                f"got {tree_size}."
            )
        if top_k > MAX_SELECTOR_TOP_K:
            raise ValueError(
                f"DFlash-2 tree builder supports selector_top_k <= "
                f"{MAX_SELECTOR_TOP_K}, got {top_k}."
            )
        self.num_steps = num_steps
        self.tree_size = tree_size
        self.top_k = top_k
        self.vocab_size = vocab_size
        self.prob_lattice = torch.empty(
            (max_num_reqs, num_steps, top_k, top_k),
            dtype=torch.float32,
            device=device,
        )

    def build(
        self,
        candidate_ids: torch.Tensor,
        scores: torch.Tensor,
        anchor_token_ids: torch.Tensor,
        req_state_mapping: torch.Tensor,
        draft_tokens: torch.Tensor,
        spec_tree_parents: torch.Tensor,
        num_reqs: int,
        tau: float = 1.5,
        gamma: float = 1.0,
    ) -> None:
        """Build calibrated best-first draft trees and write tokens and parents.

        Args:
            candidate_ids: `[num_reqs, num_steps, top_k]` int candidate IDs.
            scores: `[num_reqs, num_steps, top_k, top_k]` calibrated scores.
            anchor_token_ids: `[num_reqs]` (possibly strided) anchor tokens.
            req_state_mapping: Flattened `[>= num_reqs * num_steps]` mapping
                whose negative entries mark inert CUDA graph padding rows.
            draft_tokens: `[max_num_reqs, num_steps]` int64 output buffer.
            spec_tree_parents: `[max_num_reqs, num_steps + 1]` int32 buffer
                indexed by request-state slot.
            num_reqs: Number of batch rows to process.
            tau: Softmax calibration temperature (clamped to `[0.1, 10.0]`).
            gamma: Depth expansion factor (clamped to `[0.1, 1.0]`).

        """
        if num_reqs == 0:
            return
        clamped_tau = max(0.1, min(10.0, float(tau)))
        clamped_gamma = max(0.1, min(1.0, float(gamma)))
        block_k = max(16, triton.next_power_of_2(self.top_k))
        block_t = max(16, triton.next_power_of_2(self.tree_size))
        cands = candidate_ids.contiguous()
        sc = scores.contiguous()

        _dflash2_softmax_lattice_kernel[(num_reqs * self.num_steps,)](
            sc,
            cands,
            self.prob_lattice,
            self.vocab_size,
            1.0 / clamped_tau,
            NUM_STEPS=self.num_steps,
            TOP_K=self.top_k,
            BLOCK_K=block_k,
            num_warps=4,
        )
        _dflash2_select_tree_kernel[(num_reqs,)](
            self.prob_lattice,
            cands,
            anchor_token_ids,
            req_state_mapping,
            draft_tokens,
            draft_tokens.stride(0),
            spec_tree_parents,
            spec_tree_parents.stride(0),
            anchor_token_ids.stride(0),
            self.vocab_size,
            clamped_gamma,
            NUM_STEPS=self.num_steps,
            TREE_SIZE=self.tree_size,
            TOP_K=self.top_k,
            BLOCK_K=block_k,
            BLOCK_T=block_t,
            num_warps=1,
        )


def build_calibrated_tree_cpu(
    candidate_ids: Sequence[Sequence[int]],
    scores: Sequence[Sequence[Sequence[float]]],
    anchor_id: int,
    vocab_size: int,
    tau: float = 1.5,
    gamma: float = 1.0,
) -> tuple[list[int], list[int], list[int], list[float]]:
    """CPU reference for calibrated best-first draft tree expansion.

    Matches `_dflash2_softmax_lattice_kernel` and `_dflash2_select_tree_kernel`
    exactly.

    Returns:
        `(token_ids, parents, depths, node_probs)` each of length `steps + 1`.
        Unused slots are padded with `parent = -2`, `depth = 1`, `token = 0`,
        and `node_prob = 0.0`.

    """
    num_steps = len(candidate_ids)
    tree_size = num_steps + 1
    top_k = len(candidate_ids[0]) if num_steps else 0
    inv_tau = 1.0 / max(0.1, min(10.0, float(tau)))
    clamped_gamma = max(0.1, min(1.0, float(gamma)))
    safe_anchor = anchor_id if 0 <= anchor_id < vocab_size else 0

    probs: list[list[list[float]]] = []
    for step in range(num_steps):
        num_preds = 1 if step == 0 else top_k
        step_rows: list[list[float]] = []
        for p in range(num_preds):
            row_scores = scores[step][p]
            valid = [
                0 <= int(candidate_ids[step][c]) < vocab_size
                and math.isfinite(float(row_scores[c]))
                for c in range(top_k)
            ]
            mx = max(
                (float(row_scores[c]) * inv_tau for c in range(top_k) if valid[c]),
                default=0.0,
            )
            exps = [
                math.exp(float(row_scores[c]) * inv_tau - mx) if valid[c] else 0.0
                for c in range(top_k)
            ]
            total = sum(exps)
            inv_s = 1.0 / total if total > 0.0 else 0.0
            step_rows.append(
                [exps[c] * inv_s if valid[c] else -1.0 for c in range(top_k)]
            )
        probs.append(step_rows)

    token_ids = [safe_anchor] + [0] * num_steps
    parents = [-1] + [UNUSED_TREE_PARENT] * num_steps
    depths = [0] + [1] * num_steps
    node_probs = [1.0] + [0.0] * num_steps
    cand_idx = [-1] * tree_size
    expanded = [0] * tree_size

    for step in range(1, tree_size):
        best_found = False
        best_score = -1.0
        best_u = 0
        best_c = 0
        best_id = 0
        for u in range(step):
            if parents[u] == UNUSED_TREE_PARENT or depths[u] >= num_steps:
                continue
            d = depths[u]
            pred_row = 0 if d == 0 else cand_idx[u]
            for c in range(top_k):
                if (expanded[u] >> c) & 1:
                    continue
                tr = probs[d][pred_row][c]
                cid = int(candidate_ids[d][c])
                if tr < 0.0 or not (0 <= cid < vocab_size):
                    continue
                sc = node_probs[u] * tr * clamped_gamma
                if (
                    not best_found
                    or sc > best_score
                    or (
                        sc == best_score
                        and (u < best_u or (u == best_u and cid < best_id))
                    )
                ):
                    best_found = True
                    best_score = sc
                    best_u = u
                    best_c = c
                    best_id = cid
        if not best_found:
            break
        token_ids[step] = best_id
        parents[step] = best_u
        depths[step] = depths[best_u] + 1
        node_probs[step] = best_score
        cand_idx[step] = best_c
        expanded[best_u] |= 1 << best_c

    return token_ids, parents, depths, node_probs
