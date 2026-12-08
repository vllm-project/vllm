# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Carry: seed the next draft block with the verifier's own predictions.

Verification scores every draft position, including the ones past the first
rejection. Those rows already predict the tokens the next block has to draft,
so each draft row starts from the verifier's top-k distribution for its
position, as a probability-weighted embedding, rather than from a mask token.

`TopKCarry` takes that top k (`torch.topk`) from the target's logits when
the model state computes them (`compute_sample_logits`), before the sampler's
token masks or a grammar change them in place. It keeps the top k of every
logits row; the next draft block reads the rows it carries. Nothing here
depends on a drafter: SoloSpec uses it today. After a draft tree, the rows
past the stop node can be on other branches: the carry then reads the
first-child chain below that node (`TopKCarry.tree_block_rows`).
"""

from collections.abc import Callable

import torch

from vllm.triton_utils import tl, triton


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
    a tree step (see `TopKCarry.tree_block_rows`). The vectors have one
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


class TopKCarry:
    """An add-on of a model state: the verifier's top k of each logits row
    of the current step, for the carry rows of the next draft block. A *carry
    row* is a draft row whose input is such a distribution; the others are
    *mask rows*. Its top-k tensors are made once, for at most `max_num_reqs`
    requests of `1 + num_steps` logits rows and at most `max_num_tokens`
    logits rows in all."""

    def __init__(
        self,
        top_k: int,
        mask_token_id: int,
        carry_last_verify_row: bool,
        max_num_reqs: int,
        num_steps: int,
        max_num_tokens: int,
        device: torch.device,
    ) -> None:
        assert top_k > 0
        self.mask_token_id = mask_token_id
        self.carry_last_verify_row = carry_last_verify_row
        max_num_rows = min(max_num_reqs * (1 + num_steps), max_num_tokens)
        # The top k of each logits row.
        self.token_ids = torch.zeros(
            max_num_rows, top_k, dtype=torch.int64, device=device
        )
        self.probs = torch.zeros(
            max_num_rows, top_k, dtype=torch.float32, device=device
        )
        self.steps = torch.arange(num_steps, device=device)
        # The weights of a mask row: all on its first slot.
        self.first_slot = torch.zeros(top_k, dtype=torch.float32, device=device)
        self.first_slot[0] = 1.0
        # The logits rows of the current step.
        self.num_rows = 0

    def observe(self, logits: torch.Tensor) -> None:
        """Takes the top k of each row of the target's logits of this step,
        one row for each entry of `input_batch.cu_num_logits`, and their
        softmax probabilities without the mask token, whose probability is 0:
        the drafter must not be told to predict a mask. Called before anything
        changes the logits in place."""
        self.num_rows = n = logits.shape[0]
        assert n <= self.token_ids.shape[0]
        values, token_ids = torch.topk(logits, self.token_ids.shape[1], dim=-1)
        is_mask = token_ids == self.mask_token_id
        values = values.float().masked_fill(is_mask, -torch.inf)
        # A row without a candidate other than the mask (top_k=1, or every
        # other logit is -inf) stays a mask row: the mask token with weight 1.
        no_candidate = values.isneginf().all(dim=-1, keepdim=True)
        self.token_ids[:n] = token_ids.masked_fill(no_candidate, self.mask_token_id)
        self.probs[:n] = torch.where(
            no_candidate, self.first_slot, torch.softmax(values, dim=-1)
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
        carry row `[num_reqs, num_steps]`.

        If verification rejected `n` drafts of a request, its last `n` logits
        rows score positions past the new pending token: draft row `r`
        (1-based) reads the `r`-th of them, for `r <= n`. Without
        `carry_last_verify_row`, the last of them is not carried. Every other
        draft row reads a row clamped to the rows of the step, and is not a
        carry row."""
        num_rejected = num_rejected.long()[:, None]
        rows = row_ends.long()[:, None] - num_rejected + self.steps
        rows = rows.clamp(0, max(self.num_rows - 1, 0))
        num_carried = num_rejected if self.carry_last_verify_row else num_rejected - 1
        return self.token_ids[rows], self.probs[rows], self.steps < num_carried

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
        num_steps, top_k = self.steps.numel(), self.token_ids.shape[1]
        token_ids = self.token_ids.new_empty(num_reqs, num_steps, top_k)
        probs = self.probs.new_empty(num_reqs, num_steps, top_k)
        is_carry = self.steps.new_empty(num_reqs, num_steps, dtype=torch.bool)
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
            NUM_STEPS=num_steps,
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
