# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Carry: seed the next draft block with the verifier's own predictions.

Verification scores every draft position, including the ones past the first
rejection. Those rows already predict the tokens the next block has to draft,
so each draft row starts from the verifier's top-k distribution for its
position, as a probability-weighted embedding, rather than from a mask token.

`SoloSpecCarry` takes that top k from the target's logits when the model
state computes them (`compute_sample_logits`), before the sampler's token
masks or a grammar change them in place. It keeps the top k of every logits
row; the next draft block reads the rows it carries. After a draft tree, the
rows past the stop node can be on other branches: the carry then reads the
first-child chain below that node (`SoloSpecCarry.tree_block_rows`).
"""

from collections.abc import Callable

import torch

from vllm.triton_utils import tl, triton

# The first kernel takes the top k of each slice of this many logits; the
# second takes the top k of those candidates.
_SLICE = 2048


@triton.jit
def _slice_top_k_kernel(
    logits_ptr,
    logits_stride,
    # [num_rows, num_slices, TOP_K]
    values_ptr,
    ids_ptr,
    vocab_size,
    num_slices,
    TOP_K: tl.constexpr,
    TOP_K_PAD: tl.constexpr,
    SLICE: tl.constexpr,
):
    """First pass of the top k. Program (`row`, `part`) reads slice `part`
    (`SLICE` logits) of logits row `row` and writes its `TOP_K` largest
    logits and their token ids."""
    row = tl.program_id(0).to(tl.int64)
    part = tl.program_id(1)
    offs = part * SLICE + tl.arange(0, SLICE)
    x = tl.load(
        logits_ptr + row * logits_stride + offs,
        mask=offs < vocab_size,
        other=float("-inf"),
    ).to(tl.float32)
    k = tl.arange(0, TOP_K_PAD)
    top_values = tl.full([TOP_K_PAD], float("-inf"), tl.float32)
    top_ids = tl.zeros([TOP_K_PAD], tl.int32)
    for j in tl.static_range(TOP_K):
        best = tl.max(x, axis=0)
        # On a tie, the lowest token id.
        best_id = tl.min(tl.where(x == best, offs, 2147483647), axis=0)
        top_values = tl.where(k == j, best, top_values)
        top_ids = tl.where(k == j, best_id, top_ids)
        x = tl.where(offs == best_id, float("-inf"), x)
    out = (row * num_slices + part) * TOP_K + k
    tl.store(values_ptr + out, top_values, mask=k < TOP_K)
    tl.store(ids_ptr + out, top_ids, mask=k < TOP_K)


@triton.jit
def _merge_top_k_kernel(
    # [num_rows, NUM_CANDIDATES]
    values_ptr,
    ids_ptr,
    # [num_rows, TOP_K]
    out_ids_ptr,
    out_probs_ptr,
    vocab_size,
    mask_token_id,
    TOP_K: tl.constexpr,
    TOP_K_PAD: tl.constexpr,
    NUM_CANDIDATES: tl.constexpr,
    CANDIDATES_PAD: tl.constexpr,
):
    """Second pass: program `row` merges the slice candidates of logits row
    `row` into its `TOP_K` token ids and their softmax probabilities. The
    softmax leaves out the mask token."""
    row = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, TOP_K_PAD)
    in_k = k < TOP_K
    c = tl.arange(0, CANDIDATES_PAD)
    in_c = c < NUM_CANDIDATES
    x = tl.load(values_ptr + row * NUM_CANDIDATES + c, mask=in_c, other=float("-inf"))
    ids = tl.load(ids_ptr + row * NUM_CANDIDATES + c, mask=in_c, other=0)
    top_values = tl.full([TOP_K_PAD], float("-inf"), tl.float32)
    top_ids = tl.zeros([TOP_K_PAD], tl.int32)
    for j in tl.static_range(TOP_K):
        best = tl.max(x, axis=0)
        # Candidates are in token id order within a value, so a tie goes to
        # the lowest token id here too.
        pos = tl.min(tl.where(x == best, c, CANDIDATES_PAD), axis=0)
        top_values = tl.where(k == j, best, top_values)
        top_ids = tl.where(k == j, tl.sum(tl.where(c == pos, ids, 0), axis=0), top_ids)
        x = tl.where(c == pos, float("-inf"), x)
    # A slice with fewer than TOP_K logits pads with ids past the vocabulary.
    top_ids = tl.minimum(top_ids, vocab_size - 1)
    is_mask = (top_ids == mask_token_id) & in_k
    top_values = tl.where(is_mask, float("-inf"), top_values)
    best = tl.max(top_values, axis=0)
    # With TOP_K=1 the only candidate can be the mask: the row stays a mask row.
    all_mask = best == float("-inf")
    probs = tl.exp(top_values - tl.where(all_mask, 0.0, best))
    probs = probs / tl.where(all_mask, 1.0, tl.sum(probs, axis=0))
    probs = tl.where(all_mask, is_mask.to(tl.float32), probs)
    tl.store(out_ids_ptr + row * TOP_K + k, top_ids, mask=in_k)
    tl.store(out_probs_ptr + row * TOP_K + k, probs, mask=in_k)


def row_top_k(
    # [num_rows, vocab_size]
    logits: torch.Tensor,
    mask_token_id: int,
    # [num_rows, top_k], written
    token_ids: torch.Tensor,
    # [num_rows, top_k], float32, written
    probs: torch.Tensor,
    # [num_rows, cdiv(vocab_size, _SLICE), top_k], float32 and int32: the
    # candidates of each slice of the logits
    values: torch.Tensor,
    ids: torch.Tensor,
) -> None:
    """The top-k token ids of each logits row and their softmax probabilities
    without the mask token, whose probability is 0: the drafter must not be
    told to predict a mask."""
    assert logits.stride(1) == 1
    num_rows, vocab_size = logits.shape
    if num_rows == 0:
        return
    top_k = token_ids.shape[1]
    num_slices = triton.cdiv(vocab_size, _SLICE)
    assert values.shape[1:] == ids.shape[1:] == (num_slices, top_k)
    top_k_pad = triton.next_power_of_2(top_k)
    _slice_top_k_kernel[(num_rows, num_slices)](
        logits,
        logits.stride(0),
        values,
        ids,
        vocab_size,
        num_slices,
        TOP_K=top_k,
        TOP_K_PAD=top_k_pad,
        SLICE=_SLICE,
    )
    num_candidates = num_slices * top_k
    _merge_top_k_kernel[(num_rows,)](
        values,
        ids,
        token_ids,
        probs,
        vocab_size,
        mask_token_id,
        TOP_K=top_k,
        TOP_K_PAD=top_k_pad,
        NUM_CANDIDATES=num_candidates,
        CANDIDATES_PAD=triton.next_power_of_2(num_candidates),
    )


@triton.jit(do_not_specialize=["last_row"])
def _block_rows_kernel(
    # [num_rows, TOP_K]
    top_ids_ptr,
    top_probs_ptr,
    # [num_reqs]
    row_ends_ptr,
    row_ends_stride,
    num_rejected_ptr,
    num_rejected_stride,
    # [num_reqs, NUM_STEPS, TOP_K] and [num_reqs, NUM_STEPS], written
    out_ids_ptr,
    out_probs_ptr,
    out_is_carry_ptr,
    last_row,
    NUM_STEPS: tl.constexpr,
    TOP_K: tl.constexpr,
    TOP_K_PAD: tl.constexpr,
    CARRY_LAST_VERIFY_ROW: tl.constexpr,
):
    """Program (`req`, `step`) writes the carry of draft row `step + 1` of
    request `req` (see `SoloSpecCarry.block_rows`): the top k of logits row
    `row_ends - num_rejected + step`, clamped to the rows of the step, and
    whether the draft row is a carry row."""
    req = tl.program_id(0)
    step = tl.program_id(1)
    num_rejected = tl.load(num_rejected_ptr + req * num_rejected_stride).to(tl.int64)
    row = tl.load(row_ends_ptr + req * row_ends_stride).to(tl.int64)
    row = row - num_rejected + step
    row = tl.minimum(tl.maximum(row, 0), last_row)
    num_carried = num_rejected if CARRY_LAST_VERIFY_ROW else num_rejected - 1
    k = tl.arange(0, TOP_K_PAD)
    in_k = k < TOP_K
    src = row * TOP_K + k
    out = (req * NUM_STEPS + step) * TOP_K + k
    tl.store(out_ids_ptr + out, tl.load(top_ids_ptr + src, mask=in_k), mask=in_k)
    tl.store(out_probs_ptr + out, tl.load(top_probs_ptr + src, mask=in_k), mask=in_k)
    tl.store(out_is_carry_ptr + req * NUM_STEPS + step, step < num_carried)


@triton.jit(do_not_specialize=["last_row"])
def _tree_block_rows_kernel(
    # [num_rows, TOP_K]
    top_ids_ptr,
    top_probs_ptr,
    # [num_reqs + 1]: the first logits row of each request
    row_starts_ptr,
    # [num_reqs, N] each, and [num_reqs]: the verified tree, the accepted node
    # at each depth and the accepted depth
    parent_ptr,
    parent_stride,
    accepted_path_ptr,
    accepted_path_stride,
    num_accepted_ptr,
    # [num_reqs, NUM_STEPS, TOP_K] and [num_reqs, NUM_STEPS], written
    out_ids_ptr,
    out_probs_ptr,
    out_is_carry_ptr,
    last_row,
    N: tl.constexpr,
    NUM_STEPS: tl.constexpr,
    TOP_K: tl.constexpr,
    TOP_K_PAD: tl.constexpr,
    CARRY_LAST_VERIFY_ROW: tl.constexpr,
):
    """Program `req` writes the carry of the draft rows of request `req` after
    a tree step (see `SoloSpecCarry.tree_block_rows`). The vectors have one
    lane per node; node N stands for "no node"."""
    LANES: tl.constexpr = triton.next_power_of_2(N)
    req = tl.program_id(0).to(tl.int64)
    node = tl.arange(0, LANES)
    live = node < N
    parent = tl.load(parent_ptr + req * parent_stride + node, mask=live, other=-1)
    # first_child[x]: the lowest node whose parent is x, or N for a leaf.
    is_child = (parent[None, :] == node[:, None]) & live[None, :]
    first_child = tl.min(tl.where(is_child, node[None, :], N), axis=1)
    num_accepted = tl.load(num_accepted_ptr + req)
    cur = tl.load(accepted_path_ptr + req * accepted_path_stride + num_accepted)
    row_start = tl.load(row_starts_ptr + req).to(tl.int64)
    k = tl.arange(0, TOP_K_PAD)
    in_k = k < TOP_K
    for step in tl.static_range(NUM_STEPS):
        cur = tl.where(cur < N, tl.sum(tl.where(node == cur, first_child, 0)), N)
        in_chain = cur < N
        if CARRY_LAST_VERIFY_ROW:
            is_carry = in_chain
        else:
            # The chain's last node predicts the row that the training recipe
            # left a mask token.
            below = tl.sum(tl.where(node == cur, first_child, 0))
            is_carry = in_chain & (below < N)
        row = tl.minimum(row_start + tl.where(in_chain, cur, 0), last_row)
        src = row * TOP_K + k
        out = (req * NUM_STEPS + step) * TOP_K + k
        tl.store(out_ids_ptr + out, tl.load(top_ids_ptr + src, mask=in_k), mask=in_k)
        tl.store(
            out_probs_ptr + out, tl.load(top_probs_ptr + src, mask=in_k), mask=in_k
        )
        tl.store(out_is_carry_ptr + req * NUM_STEPS + step, is_carry)


class SoloSpecCarry:
    """The SoloSpec add-on of a model state: the verifier's top k of each
    logits row of the current step, for the carry rows of the next draft
    block. A *carry row* is a draft row whose input is such a distribution;
    the others are *mask rows*. All its tensors are made once, for at most
    `max_num_reqs` requests of `1 + num_steps` logits rows and at most
    `max_num_tokens` logits rows in all."""

    def __init__(
        self,
        top_k: int,
        mask_token_id: int,
        carry_last_verify_row: bool,
        max_num_reqs: int,
        num_steps: int,
        max_num_tokens: int,
        vocab_size: int,
        device: torch.device,
    ) -> None:
        assert top_k > 0
        self.mask_token_id = mask_token_id
        self.carry_last_verify_row = carry_last_verify_row
        self.num_steps = num_steps
        max_num_rows = min(max_num_reqs * (1 + num_steps), max_num_tokens)
        num_slices = triton.cdiv(vocab_size, _SLICE)
        # The top k of each logits row, and the slice candidates behind it.
        self.token_ids = torch.zeros(
            max_num_rows, top_k, dtype=torch.int64, device=device
        )
        self.probs = torch.zeros(
            max_num_rows, top_k, dtype=torch.float32, device=device
        )
        self.candidates = (
            torch.empty(
                max_num_rows, num_slices, top_k, dtype=torch.float32, device=device
            ),
            torch.empty(
                max_num_rows, num_slices, top_k, dtype=torch.int32, device=device
            ),
        )
        # The carry of each draft row (see `block_rows`).
        self.block_token_ids = torch.empty(
            max_num_reqs, num_steps, top_k, dtype=torch.int64, device=device
        )
        self.block_probs = torch.empty(
            max_num_reqs, num_steps, top_k, dtype=torch.float32, device=device
        )
        self.block_is_carry = torch.empty(
            max_num_reqs, num_steps, dtype=torch.bool, device=device
        )
        # The logits rows of the current step.
        self.num_rows = 0

    def observe(self, logits: torch.Tensor) -> None:
        """Takes the top k of each row of the target's logits of this step,
        one row for each entry of `input_batch.cu_num_logits`. Called before
        anything changes the logits in place."""
        self.num_rows = n = logits.shape[0]
        assert n <= self.token_ids.shape[0]
        values, ids = self.candidates
        row_top_k(
            logits,
            self.mask_token_id,
            self.token_ids[:n],
            self.probs[:n],
            values[:n],
            ids[:n],
        )

    def block_rows(
        self,
        # [num_reqs]: one past each request's last logits row
        row_ends: torch.Tensor,
        # [num_reqs]
        num_rejected: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The carry of each draft row of the next blocks: token ids and
        probabilities `[num_reqs, num_steps, top_k]`, and whether the row is a
        carry row `[num_reqs, num_steps]`. They are valid until the next call.

        If verification rejected `n` drafts of a request, its last `n` logits
        rows score positions past the new pending token: draft row `r`
        (1-based) reads the `r`-th of them, for `r <= n`. Without
        `carry_last_verify_row`, the last of them is not carried."""
        num_reqs, top_k = row_ends.shape[0], self.token_ids.shape[1]
        token_ids = self.block_token_ids[:num_reqs]
        probs = self.block_probs[:num_reqs]
        is_carry = self.block_is_carry[:num_reqs]
        _block_rows_kernel[(num_reqs, self.num_steps)](
            self.token_ids,
            self.probs,
            row_ends,
            row_ends.stride(0),
            num_rejected,
            num_rejected.stride(0),
            token_ids,
            probs,
            is_carry,
            max(self.num_rows - 1, 0),
            NUM_STEPS=self.num_steps,
            TOP_K=top_k,
            TOP_K_PAD=triton.next_power_of_2(top_k),
            CARRY_LAST_VERIFY_ROW=self.carry_last_verify_row,
        )
        return token_ids, probs, is_carry

    def tree_block_rows(
        self,
        # [num_reqs + 1]: the first logits row of each request
        row_starts: torch.Tensor,
        # [num_reqs, 1 + num_steps] each, and [num_reqs]: the verified tree
        # (parent -1 for the root, 0 <= parent[i] < i), the accepted node at
        # each depth and the accepted depth, as the tree acceptor writes them
        parent: torch.Tensor,
        accepted_path: torch.Tensor,
        num_accepted_drafts: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`block_rows` after a tree step, whose logits rows are the tree's
        nodes in node order. The nodes past the node where acceptance stopped
        can be on other branches, so draft row `r` (1-based) reads node `r` of
        the first-child chain below it: each step goes to the child with the
        lowest index, which the tree head ranked first, and the chain ends at
        a leaf. Without `carry_last_verify_row`, the last node of the chain is
        not carried. On a chain tree, these are the rows of `block_rows`."""
        num_reqs, num_nodes = parent.shape[0], parent.shape[1]
        top_k = self.token_ids.shape[1]
        token_ids = self.block_token_ids[:num_reqs]
        probs = self.block_probs[:num_reqs]
        is_carry = self.block_is_carry[:num_reqs]
        _tree_block_rows_kernel[(num_reqs,)](
            self.token_ids,
            self.probs,
            row_starts,
            parent,
            parent.stride(0),
            accepted_path,
            accepted_path.stride(0),
            num_accepted_drafts,
            token_ids,
            probs,
            is_carry,
            max(self.num_rows - 1, 0),
            N=num_nodes,
            NUM_STEPS=self.num_steps,
            TOP_K=top_k,
            TOP_K_PAD=triton.next_power_of_2(top_k),
            CARRY_LAST_VERIFY_ROW=self.carry_last_verify_row,
            num_warps=1,
        )
        return token_ids, probs, is_carry


def blend_carry(
    # [num_reqs, 1 + num_steps, hidden_size], updated in place
    block_embeds: torch.Tensor,
    embed: Callable[[torch.Tensor], torch.Tensor],
    # [num_reqs, num_steps, top_k]
    token_ids: torch.Tensor,
    probs: torch.Tensor,
    # [num_reqs, num_steps]
    is_carry: torch.Tensor,
) -> None:
    """Replace the carry rows of each block with the probability-weighted
    embedding of their carried tokens. Row 0, the pending token, is kept."""
    candidates = embed(token_ids)
    soft = (candidates * probs.to(candidates.dtype).unsqueeze(-1)).sum(dim=-2)
    draft_rows = block_embeds[:, 1:]
    draft_rows.copy_(torch.where(is_carry.unsqueeze(-1), soft, draft_rows))
