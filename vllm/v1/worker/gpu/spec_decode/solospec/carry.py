# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Carry: seed the next draft block with the verifier's own predictions.

Verification scores every draft position, including the ones past the first
rejection. Those rows already predict the tokens the next block has to draft,
so each draft row starts from the verifier's top-k distribution for its
position, as a probability-weighted embedding, rather than from a mask token.
"""

from collections.abc import Callable

import torch

from vllm.triton_utils import tl, triton

# The first kernel takes the top k of each slice of this many logits; the
# second takes the top k of those candidates.
_SLICE = 2048


def carry_source_rows(
    # [num_reqs + 1]
    query_start_loc: torch.Tensor,
    # [num_reqs]
    num_rejected: torch.Tensor,
    num_steps: int,
    num_rows: int,
    carry_last_verify_row: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The verified rows that predict each draft position of the next block.

    Draft row `r` (1-based) of a request reads the verifier row `r` past its
    last accepted one, which exists only for the rows that were rejected.
    Without `carry_last_verify_row`, the last verify row is not carried:
    `r <= num_rejected - 1`.

    Returns:
        `[num_reqs, num_steps]` row indices into the target's hidden states,
        clamped to `num_rows`, and whether each one exists.

    """
    num_rejected = num_rejected.to(torch.int64)
    last_accepted = query_start_loc[1:].to(torch.int64) - num_rejected - 1
    offsets = torch.arange(1, num_steps + 1, device=num_rejected.device)
    rows = last_accepted[:, None] + offsets[None, :]
    num_carried = num_rejected if carry_last_verify_row else num_rejected - 1
    valid = offsets[None, :] <= num_carried[:, None]
    return rows.clamp_(min=0, max=max(num_rows - 1, 0)), valid


def tree_carry_rows(
    # [num_reqs + 1]
    query_start_loc: torch.Tensor,
    # [num_reqs, num_nodes]: the parent of each verified node. Node 0 is the
    # pending token, with parent -1, and 0 <= parent[i] < i.
    parent: torch.Tensor,
    # [num_reqs]: the node where acceptance stopped
    stop: torch.Tensor,
    num_steps: int,
    num_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """The verified rows that predict each draft position of the next block,
    after a tree verification.

    The nodes past the stop node can be on other branches, so draft row `r`
    (1-based) reads node `r` of the first-child chain below the stop node: each
    step goes to the child with the lowest index, which the tree drafter
    ranked first. The chain ends at a leaf. On a chain tree, these are the rows
    of `carry_source_rows`.

    Returns:
        `[num_reqs, num_steps]` row indices into the target's hidden states,
        clamped to `num_rows`, and whether each one exists.

    """
    num_nodes = parent.shape[1]
    nodes = torch.arange(num_nodes, device=parent.device)
    # is_child[i, x, j]: node j is a child of node x.
    is_child = parent.long()[:, None, :] == nodes[None, :, None]
    lowest = torch.where(is_child, nodes, num_nodes).amin(dim=-1)
    first_child = torch.where(lowest < num_nodes, lowest, -1)
    node = stop.long()
    chain = []
    for _ in range(num_steps):
        # Clamped, so that no stop node can read past the tree.
        child = first_child.gather(1, node.clamp(0, num_nodes - 1)[:, None])[:, 0]
        node = torch.where(node >= 0, child, node)
        chain.append(node)
    chain_nodes = torch.stack(chain, dim=1)
    rows = query_start_loc[:-1, None].to(torch.int64) + chain_nodes.clamp(min=0)
    return rows.clamp_(max=max(num_rows - 1, 0)), chain_nodes >= 0


def tree_carry_source_rows(
    # [num_reqs + 1]
    query_start_loc: torch.Tensor,
    # [num_reqs, num_nodes]: the verified tree, as for `tree_carry_rows`
    parent: torch.Tensor,
    # [num_reqs, num_nodes] and [num_reqs]: the accepted node at each depth
    # and the accepted depth, as the tree acceptor writes them
    path: torch.Tensor,
    count: torch.Tensor,
    num_steps: int,
    num_rows: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`tree_carry_rows` below the node where acceptance stopped, `path[count]`.

    Returns:
        `[num_reqs, num_steps]` row indices into the target's hidden states, and
        the length of each request's chain, which `carry_top_k` takes in place
        of the rejected count: the valid rows are the first ones.

    """
    stop = path.gather(1, count[:, None].long())[:, 0]
    rows, valid = tree_carry_rows(query_start_loc, parent, stop, num_steps, num_rows)
    return rows, valid.sum(dim=1)


@triton.jit
def _slice_top_k_kernel(
    logits_ptr,
    logits_stride,
    row_ends_ptr,
    num_rejected_ptr,
    # [num_rows, num_slices, TOP_K]
    values_ptr,
    ids_ptr,
    vocab_size,
    num_slices,
    NUM_STEPS: tl.constexpr,
    TOP_K: tl.constexpr,
    TOP_K_PAD: tl.constexpr,
    SLICE: tl.constexpr,
    CARRY_LAST_VERIFY_ROW: tl.constexpr,
):
    row = tl.program_id(0)
    part = tl.program_id(1)
    req = row // NUM_STEPS
    step = row % NUM_STEPS
    num_rejected = tl.load(num_rejected_ptr + req)
    num_carried = num_rejected if CARRY_LAST_VERIFY_ROW else num_rejected - 1
    if step >= num_carried:
        return
    src = tl.load(row_ends_ptr + req).to(tl.int64) - num_rejected + step
    offs = part * SLICE + tl.arange(0, SLICE)
    x = tl.load(
        logits_ptr + src * logits_stride + offs,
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
def _carry_top_k_kernel(
    # [num_rows, NUM_CANDIDATES]
    values_ptr,
    ids_ptr,
    num_rejected_ptr,
    # [num_rows, TOP_K]
    out_ids_ptr,
    out_probs_ptr,
    # [num_rows]
    out_valid_ptr,
    vocab_size,
    mask_token_id,
    NUM_STEPS: tl.constexpr,
    TOP_K: tl.constexpr,
    TOP_K_PAD: tl.constexpr,
    NUM_CANDIDATES: tl.constexpr,
    CANDIDATES_PAD: tl.constexpr,
    CARRY_LAST_VERIFY_ROW: tl.constexpr,
):
    row = tl.program_id(0)
    req = row // NUM_STEPS
    step = row % NUM_STEPS
    num_rejected = tl.load(num_rejected_ptr + req)
    num_carried = num_rejected if CARRY_LAST_VERIFY_ROW else num_rejected - 1
    k = tl.arange(0, TOP_K_PAD)
    in_k = k < TOP_K
    valid = step < num_carried
    tl.store(out_valid_ptr + row, valid)
    if not valid:
        # The blend reads these rows too, so they name a real token.
        tl.store(out_ids_ptr + row * TOP_K + k, mask_token_id, mask=in_k)
        tl.store(out_probs_ptr + row * TOP_K + k, 0.0, mask=in_k)
        return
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
    probs = tl.exp(top_values - tl.max(top_values, axis=0))
    probs = probs / tl.sum(probs, axis=0)
    is_mask = (top_ids == mask_token_id) & in_k
    probs = tl.where(is_mask, 0.0, probs)
    total = tl.sum(probs, axis=0)
    # With TOP_K=1 the only candidate can be the mask: the row stays a mask row.
    probs = tl.where(total > 0, probs / tl.maximum(total, 1e-9), is_mask.to(tl.float32))
    tl.store(out_ids_ptr + row * TOP_K + k, top_ids, mask=in_k)
    tl.store(out_probs_ptr + row * TOP_K + k, probs, mask=in_k)


def carry_top_k(
    # [num_logits, vocab_size]
    logits: torch.Tensor,
    # [num_reqs]: one past each request's last row of `logits`
    row_ends: torch.Tensor,
    # [num_reqs]
    num_rejected: torch.Tensor,
    num_steps: int,
    mask_token_id: int,
    # [num_reqs * num_steps, top_k], written
    token_ids: torch.Tensor,
    # [num_reqs * num_steps, top_k], float32, written
    probs: torch.Tensor,
    # [num_reqs * num_steps], bool, written
    valid: torch.Tensor,
    carry_last_verify_row: bool = True,
) -> None:
    """The verifier's top-k token ids for each draft row and their
    renormalized probabilities without the mask token: the drafter must not be
    told to predict a mask.

    Draft row `r` (1-based) of request `i` reads row
    `row_ends[i] - num_rejected[i] + r - 1` of `logits`, which exists only for
    `r <= num_rejected[i]`; `valid` tells which rows do. Without
    `carry_last_verify_row`, the last of these rows is not carried either.
    """
    assert logits.stride(1) == 1
    num_rows = row_ends.shape[0] * num_steps
    top_k = token_ids.shape[1]
    if num_rows == 0:
        return
    vocab_size = logits.shape[1]
    num_slices = triton.cdiv(vocab_size, _SLICE)
    values = logits.new_empty((num_rows, num_slices, top_k), dtype=torch.float32)
    ids = logits.new_empty((num_rows, num_slices, top_k), dtype=torch.int32)
    top_k_pad = triton.next_power_of_2(top_k)
    _slice_top_k_kernel[(num_rows, num_slices)](
        logits,
        logits.stride(0),
        row_ends,
        num_rejected,
        values,
        ids,
        vocab_size,
        num_slices,
        NUM_STEPS=num_steps,
        TOP_K=top_k,
        TOP_K_PAD=top_k_pad,
        SLICE=_SLICE,
        CARRY_LAST_VERIFY_ROW=carry_last_verify_row,
    )
    num_candidates = num_slices * top_k
    _carry_top_k_kernel[(num_rows,)](
        values,
        ids,
        num_rejected,
        token_ids,
        probs,
        valid,
        vocab_size,
        mask_token_id,
        NUM_STEPS=num_steps,
        TOP_K=top_k,
        TOP_K_PAD=top_k_pad,
        NUM_CANDIDATES=num_candidates,
        CANDIDATES_PAD=triton.next_power_of_2(num_candidates),
        CARRY_LAST_VERIFY_ROW=carry_last_verify_row,
    )


def blend_carry(
    # [num_reqs, 1 + num_steps, hidden_size], updated in place
    block_embeds: torch.Tensor,
    embed: Callable[[torch.Tensor], torch.Tensor],
    # [num_reqs, num_steps, top_k]
    token_ids: torch.Tensor,
    probs: torch.Tensor,
    # [num_reqs, num_steps]
    valid: torch.Tensor,
) -> None:
    """Replace the draft rows that have a carried distribution with its
    probability-weighted embedding. Row 0, the pending token, is kept."""
    candidates = embed(token_ids)
    soft = (candidates * probs.to(candidates.dtype).unsqueeze(-1)).sum(dim=-2)
    draft_rows = block_embeds[:, 1:]
    draft_rows.copy_(torch.where(valid.unsqueeze(-1), soft, draft_rows))
