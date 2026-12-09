# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Draft tree of a verify step and the index tables its kernels read.

A tree step is a decode step of one request whose N rows are the pending
token (node 0, the root: the last sampled token, which the target has not
been fed yet) and N - 1 draft tokens: row `j` continues its parent
`parent[j] < j` instead of row `j - 1`. N is `num_speculative_tokens + 1`.
"""

from collections.abc import Callable
from typing import Protocol, runtime_checkable

import torch

from vllm.triton_utils import tl, triton

# The structure of a tree: (parent, depth, ancestors, ancestor_at_depth), see
# TreeState.
TreeStructure = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
# (logits [N, vocab] by node, node tokens and sampled tokens int64 [num_reqs, N])
OnAccept = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]


def chain_structure(
    num_reqs: int, num_nodes: int, device: torch.device
) -> TreeStructure:
    """Structure of the chain `parent[i] = i - 1` of `num_nodes` nodes, as
    `TreeState` holds it."""
    node = torch.arange(num_nodes, device=device)
    on_root_path = node[None, :] <= node[:, None]
    return (
        (node - 1).int().repeat(num_reqs, 1),
        node.int().repeat(num_reqs, 1),
        (2 ** (node + 1) - 1).int().repeat(num_reqs, 1),
        torch.where(on_root_path, node[None, :], -1).repeat(num_reqs, 1, 1),
    )


@triton.jit
def gather_by_index(values, index, element):
    """`values[index]` for a vector `index` of in-range indices.

    A helper for the vectors of one program, with no pointer argument:
    `element` is the number of each element of `values`, `tl.arange` over its
    length. Every index is compared with every element number and the one
    match is summed out, so the result has the length of `index`.
    """
    selected = element[None, :] == index[:, None]
    return tl.sum(tl.where(selected, values[None, :], 0), axis=1)


@triton.jit
def _prepare_step_kernel(
    parent_ptr,  # [num_reqs, N] int32, in/out: parent of each node, root -1
    seq_lens_ptr,  # [num_reqs] int32, in: `P + N`, the context with the rows
    depth_ptr,  # [num_reqs, N] int32, out: depth of each node, root 0
    ancestors_ptr,  # [num_reqs, N] int32, out: bit mask of the root path
    ancestor_at_depth_ptr,  # [num_reqs, N, N] int64, out: root path by depth
    conv_src_ptr,  # [num_reqs, N, CONV_HISTORY] int32, out: conv inputs
    carry_load_ptr,  # [num_reqs, N] int32, out: carry slot to load, or -1
    carry_save_ptr,  # [num_reqs, N] int32, out: carry slot to save to, or -1
    state_col_ptr,  # [num_reqs, N] int32, out: state slot of each node
    prefix_lens_ptr,  # [num_reqs] int32, out: `max(P, N)`
    N: tl.constexpr,
    CONV_HISTORY: tl.constexpr,
    NUM_CARRY_SLOTS: tl.constexpr,
):
    """Builds the tables of one tree step from the parent of each node.

    `parent` holds the tree that a proposer wrote: node 0 is the root and
    node `i` continues node `parent[i] < i`. A row of `parent` that is no
    such tree is replaced by the chain. The kernel then derives what the
    tree layers, the acceptor and the commit read in this step:

    * the structure: `depth`, the bit mask `ancestors` and
      `ancestor_at_depth`, which give the root path of every node;
    * `conv_src`: the `CONV_HISTORY` inputs before a node on its root path,
      for the causal conv;
    * `carry_load` and `carry_save`: the carry slots in which the state
      update keeps the recurrent state of a node for a child that is not
      the next row;
    * `state_col`: the state slot of the request that takes the state of
      each node;
    * `prefix_lens`: the sequence length of the attention call over the
      committed context.

    `TreeState` gives the exact content of every table.

    Grid `(num_reqs,)`: one program per request. Its vectors have one
    element per node, element `i` for node `i`.

    Constexpr: `N`, the nodes of a tree; `CONV_HISTORY`, the rows before a
    node's own that the causal conv reads; `NUM_CARRY_SLOTS`, the carry
    slots of the state update.
    """
    # A Triton vector has a power-of-two length, so it can have more vector
    # elements (lanes) than there are nodes. The lanes from N on, and the slot
    # lanes from NUM_CARRY_SLOTS on, are padding: no load, store or reduction
    # below takes them, and the tables keep N columns.
    LANES: tl.constexpr = triton.next_power_of_2(N)
    SLOT_LANES: tl.constexpr = triton.next_power_of_2(NUM_CARRY_SLOTS)
    req = tl.program_id(0)
    node = tl.arange(0, LANES)
    live = node < N
    chain = (node - 1).to(tl.int64)
    parent = tl.load(parent_ptr + req * N + node, mask=live, other=-1).to(tl.int64)

    # A row that is not a tree in node order is verified as the chain: every
    # index derived below is in range whatever the buffer held.
    valid = tl.where(node == 0, parent == -1, (parent >= 0) & (parent < node))
    invalid = tl.sum(tl.where(live & ~valid, 1, 0), axis=0) > 0
    # Padding has no parent and is nobody's child, also in a chain.
    parent = tl.where(live, tl.where(invalid, chain, parent), -1)
    tl.store(parent_ptr + req * N + node, parent.to(tl.int32), mask=live)

    # Climb from every node to the root.
    cur = node.to(tl.int64)
    climbing = live
    depth = tl.zeros([LANES], dtype=tl.int64)
    ancestors = tl.zeros([LANES], dtype=tl.int64)
    one = tl.full([LANES], 1, dtype=tl.int64)
    for _ in tl.static_range(N):
        ancestors = tl.where(climbing, ancestors | (one << cur), ancestors)
        above = gather_by_index(parent, cur, node)
        climbing = climbing & (above >= 0)
        depth = depth + climbing.to(tl.int64)
        cur = tl.where(climbing, above, cur)
    tl.store(depth_ptr + req * N + node, depth.to(tl.int32), mask=live)
    tl.store(ancestors_ptr + req * N + node, ancestors.to(tl.int32), mask=live)

    # The same climb again, keeping the node met at every depth.
    ancestor_at_depth = tl.full([LANES, LANES], -1, dtype=tl.int64)
    cur = node.to(tl.int64)
    cur_depth = depth
    climbing = live
    for _ in tl.static_range(N):
        here = climbing[:, None] & (node[None, :] == cur_depth[:, None])
        ancestor_at_depth = tl.where(here, cur[:, None], ancestor_at_depth)
        above = gather_by_index(parent, cur, node)
        climbing = climbing & (above >= 0)
        cur = tl.where(climbing, above, cur)
        cur_depth = cur_depth - 1
    tl.store(
        ancestor_at_depth_ptr + req * N * N + node[:, None] * N + node[None, :],
        ancestor_at_depth,
        mask=live[:, None] & live[None, :],
    )

    # `level` levels above a node: the row of an ancestor or a history column.
    above = node.to(tl.int64)
    for level in tl.static_range(1, CONV_HISTORY + 1):
        above = gather_by_index(parent, tl.maximum(above, 0), node)
        entry = CONV_HISTORY + tl.where(above >= 0, above, depth - level)
        tl.store(
            conv_src_ptr + (req * N + node) * CONV_HISTORY + CONV_HISTORY - level,
            entry.to(tl.int32),
            mask=live,
        )

    # A node with a child that is not the next row saves its state until the
    # last such child has loaded it, in the lowest carry slot that is free by
    # then.
    not_next_row = node[None, :] >= node[:, None] + 2
    non_adjacent_child = (
        (parent[None, :] == node[:, None]) & not_next_row & live[None, :]
    )
    last_non_adjacent_child = tl.max(
        tl.where(non_adjacent_child, node[None, :], -1), axis=1
    )
    slot = tl.arange(0, SLOT_LANES)
    is_slot = slot < NUM_CARRY_SLOTS
    last_reader = tl.full([SLOT_LANES], -1, dtype=tl.int32)
    carry_save = tl.full([LANES], -1, dtype=tl.int32)
    for i in tl.static_range(N):
        last = tl.sum(tl.where(node == i, last_non_adjacent_child, 0), axis=0)
        free = tl.min(
            tl.where(is_slot & (last_reader <= i), slot, NUM_CARRY_SLOTS), axis=0
        )
        saves_state = last >= 0
        last_reader = tl.where(saves_state & (slot == free), last, last_reader)
        carry_save = tl.where(saves_state & (node == i), free, carry_save)
    parent_slot = gather_by_index(carry_save, tl.maximum(parent, 0), node)
    carry_load = tl.where(parent == chain, -1, parent_slot)
    tl.store(carry_save_ptr + req * N + node, carry_save, mask=live)
    tl.store(carry_load_ptr + req * N + node, carry_load, mask=live)

    # The root and each first child after it (`first_child_path`) store their
    # states where a chain does, in state slot `depth`. The other nodes take
    # the free slots from N - 1 downwards by (depth, index), so none gets one
    # below its depth.
    same_parent = parent[None, :] == parent[:, None]
    earlier_sibling = (node[None, :] < node[:, None]) & same_parent & live[None, :]
    not_first_child = live & (tl.sum(tl.where(earlier_sibling, 1, 0), axis=1) > 0)
    not_first_children = tl.sum(
        tl.where(not_first_child, one << node.to(tl.int64), 0), axis=0
    )
    first_child_path = (ancestors & not_first_children) == 0
    deeper = depth[None, :] > depth[:, None]
    same_depth = depth[None, :] == depth[:, None]
    ahead = deeper | (same_depth & (node[None, :] > node[:, None]))
    rank = tl.sum(
        tl.where(ahead & ~first_child_path[None, :] & live[None, :], 1, 0), axis=1
    )
    state_col = tl.where(first_child_path, depth, N - 1 - rank)
    tl.store(state_col_ptr + req * N + node, state_col.to(tl.int32), mask=live)

    seq_len = tl.load(seq_lens_ptr + req)
    tl.store(prefix_lens_ptr + req, tl.maximum(seq_len - N, N))


class TreeState:
    """Tree of the verify step in flight, in device buffers at fixed addresses.

    One per worker; `num_reqs` is `max_num_seqs`, 1 in a server. `P` is the
    committed context length before the step. Tables are int32 unless noted.
    `N` is `num_nodes` and `H` is `conv_history`.

    The root path of a node is the nodes from the root down to it, itself
    included. The chain is the tree whose parent of node `i` is node `i - 1`:
    the rows of an ordinary speculative step. The structure of a tree is its
    four tables `parent`, `depth`, `ancestors` and `ancestor_at_depth`. The
    tables from `conv_src` to `prefix_lens` are the index tables of the
    step: they tell the tree kernels which rows and which state a node reads
    and where its state is stored.

    Attributes:
        num_nodes: verify rows per request, the root and the draft nodes:
            `num_speculative_tokens + 1`.
        conv_history: rows before a node's own that the causal conv of a
            Mamba2 layer reads, its kernel size - 1; 0 for a target without
            such layers.
        num_carry_slots: carry slots of the tree state update, `N // 2`. A
            carry slot is a place where the state update keeps the recurrent
            state of a node until a later child that is not the next row
            needs it; at most `N // 2` nodes wait at once for such a child.
        parent: [num_reqs, N], `parent[0] == -1`, `0 <= parent[i] < i`.
            Written by the speculator inside the drafter's CUDA graph, by
            `set_chain`, and by `prepare_step`, which makes a row that is not
            such a tree the chain.
        depth, ancestors: [num_reqs, N]: the depth of each node, 0 for the
            root, and the bit mask of its root path: bit `n` of
            `ancestors[j]` is set iff node `n` is on the root path of node
            `j`, `j` included.
        ancestor_at_depth: int64 [num_reqs, N, N], the node at depth `d` of
            the root path of node `j`; -1 for `d > depth[j]`.
        conv_src: [num_reqs, N, H], the indices into `W = [c_0, .., c_{H-1},
            x_0, .., x_{N-1}]` (history columns of the request's conv state,
            then the raw rows) of the H entries before `x_i` on the root path
            of node `i`.
        carry_load, carry_save: [num_reqs, N]. The state update runs the
            nodes in index order: node `i` first loads slot `carry_load[i]`
            (its parent is not node `i - 1`) and then saves its state in slot
            `carry_save[i]`; -1 for neither.
        state_col: [num_reqs, N], the state slot of the request that node `i`
            writes: a permutation of 0..N-1 with `state_col[i] >= depth[i]`.
        prefix_lens: [num_reqs], `max(P, N)`, the sequence length of the
            prefix call of the tree attention.
        accepted_path, num_accepted_drafts: [num_reqs, N] and [num_reqs],
            written by the acceptor: the accepted node at each depth
            `k <= num_accepted_drafts`, the root first, and the number of
            draft nodes it accepted, the depth of the last accepted node.
        ring_path_len: [num_reqs], with FlashInfer ReplaySSM: the rows of
            `accepted_path` that the last step appended to the ring in node
            order, `num_accepted_drafts + 1` after the commit of a tree step
            and 0 after any other step. The Mamba2 state update of the next
            tree step puts them into chain order.
        active: host flag: this step is a tree step, which the tree kernels
            verify.
        commit_pending: host flag, set by the acceptor when it accepted a
            path of the tree of the step.
        on_accept: called by the acceptor after it accepted a path of the
            tree of a tree step.

    """

    def __init__(
        self,
        num_reqs: int,
        device: torch.device,
        num_nodes: int,
        conv_history: int = 0,
    ) -> None:
        """Start as the chain; raises `ValueError` for a number of nodes that
        the tables cannot hold."""
        if not 2 <= num_nodes <= 31:
            raise ValueError(
                "tree verification requires 2 to 31 tree nodes: the root and at "
                "least one draft node, and one bit per node in the signed 32-bit "
                f"`ancestors` mask, got {num_nodes}"
            )
        self.num_nodes = num_nodes
        self.num_carry_slots = num_nodes // 2
        self.conv_history = conv_history
        self.chain = chain_structure(num_reqs, num_nodes, device)
        self.parent, self.depth, self.ancestors, self.ancestor_at_depth = (
            chain_structure(num_reqs, num_nodes, device)
        )
        # The index tables of the chain: with them a tree kernel computes the
        # stock decode step.
        node = torch.arange(num_nodes, dtype=torch.int32, device=device)
        history = torch.arange(conv_history, dtype=torch.int32, device=device)
        self.conv_src = (node[:, None] + history[None, :]).repeat(num_reqs, 1, 1)
        self.carry_load = torch.full_like(self.parent, -1)
        self.carry_save = torch.full_like(self.parent, -1)
        self.state_col = node.repeat(num_reqs, 1)
        self.prefix_lens = torch.full(
            (num_reqs,), num_nodes, dtype=torch.int32, device=device
        )
        self.accepted_path = node.repeat(num_reqs, 1)
        self.num_accepted_drafts = torch.zeros(
            num_reqs, dtype=torch.int32, device=device
        )
        self.ring_path_len = torch.zeros_like(self.num_accepted_drafts)
        self.active = False
        self.commit_pending = False
        self.on_accept: OnAccept | None = None

    @property
    def structure(self) -> TreeStructure:
        """Structure of the rows as they were verified: the tree of `parent`
        on a tree step, the chain on any other step."""
        if self.active:
            return self.parent, self.depth, self.ancestors, self.ancestor_at_depth
        return self.chain

    def prepare_step(self, seq_lens: torch.Tensor) -> None:
        """Derive the structure and the step's index tables from `parent` and
        `seq_lens` (int32 [num_reqs], `P + N`), in one launch with no host
        sync."""
        _prepare_step_kernel[(self.parent.shape[0],)](
            self.parent,
            seq_lens,
            self.depth,
            self.ancestors,
            self.ancestor_at_depth,
            self.conv_src,
            self.carry_load,
            self.carry_save,
            self.state_col,
            self.prefix_lens,
            N=self.num_nodes,
            CONV_HISTORY=self.conv_history,
            NUM_CARRY_SLOTS=self.num_carry_slots,
            num_warps=1,
        )

    def set_chain(self) -> None:
        """Make `parent` the chain, for a step without a draft tree."""
        self.parent.copy_(self.chain[0])


@runtime_checkable
class TreeVerifyLayer(Protocol):
    """A target layer that verifies the rows of a tree step: it runs its
    tree path iff a tree is bound and `tree.active` is set when its forward is
    traced or run eagerly, and writes the stock caches only."""

    def bind_tree(self, tree: TreeState) -> None:
        """Take the tree, once, before memory profiling and graph capture;
        raises `ValueError` unless its sizes (`num_nodes`, `num_carry_slots`,
        `conv_history`) are those the layer took from its own configuration."""
        ...
