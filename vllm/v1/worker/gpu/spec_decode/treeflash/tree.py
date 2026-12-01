# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Draft tree of a TreeFlash verify step and the plan its kernels execute.

A tree step is a decode step of one request whose N rows are the pending
token (node 0, the root) and N - 1 draft tokens, N - 1 being
`num_speculative_tokens`: row `j` continues its parent `parent[j] < j` instead
of row `j - 1`.
"""

from collections.abc import Callable
from typing import Protocol, runtime_checkable

import torch

from vllm.triton_utils import tl, triton

# Largest tree: the root path of a node is a bit set in an int32.
MAX_NUM_NODES = 31
# Rows before a node's own that the 4-tap causal conv of a Mamba2 layer reads.
CONV_HISTORY = 3

# (parent, depth, ancestors, ancestor_at_depth), see TreeState.
TreeStructure = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
# (logits [N, vocab] by node, node tokens and sampled tokens int64 [num_reqs, N])
OnAccept = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]


def chain_structure(
    num_reqs: int, num_nodes: int, device: torch.device
) -> TreeStructure:
    """Structure of the chain `parent[i] = i - 1`, as `TreeState` holds it."""
    node = torch.arange(num_nodes, device=device)
    on_root_path = node[None, :] <= node[:, None]
    return (
        (node - 1).int().repeat(num_reqs, 1),
        node.int().repeat(num_reqs, 1),
        (2 ** (node + 1) - 1).int().repeat(num_reqs, 1),
        torch.where(on_root_path, node[None, :], -1).repeat(num_reqs, 1, 1),
    )


@triton.jit
def gather_lanes(values, index, lane):
    """`values[index]` for a vector of in-range indices."""
    selected = lane[None, :] == index[:, None]
    return tl.sum(tl.where(selected, values[None, :], 0), axis=1)


@triton.jit
def _stage_kernel(
    parent_ptr,  # [num_reqs, N] int32, rewritten with the tree that is verified
    seq_lens_ptr,  # [num_reqs] int32
    depth_ptr,  # [num_reqs, N] int32
    ancestors_ptr,  # [num_reqs, N] int32
    ancestor_at_depth_ptr,  # [num_reqs, N, N] int64
    conv_src_ptr,  # [num_reqs, N, CONV_HISTORY] int32
    carry_load_ptr,  # [num_reqs, N] int32
    carry_save_ptr,  # [num_reqs, N] int32
    state_col_ptr,  # [num_reqs, N] int32
    prefix_lens_ptr,  # [num_reqs] int32
    N: tl.constexpr,
    NODE_LANES: tl.constexpr,  # N rounded up to a power of two
    CONV_HISTORY: tl.constexpr,
    NUM_CARRY_SLOTS: tl.constexpr,
    SLOT_LANES: tl.constexpr,  # NUM_CARRY_SLOTS rounded up to a power of two
):
    """One program per request, one vector lane per node. A lane past the
    last node continues the chain and is stored nowhere."""
    req = tl.program_id(0)
    node = tl.arange(0, NODE_LANES)
    is_node = node < N
    chain = (node - 1).to(tl.int64)
    parent = tl.load(parent_ptr + req * N + node, mask=is_node, other=0)
    parent = tl.where(is_node, parent.to(tl.int64), chain)

    # A row that is not a tree in node order is verified as the chain: every
    # index derived below is in range whatever the buffer held.
    valid = tl.where(node == 0, parent == -1, (parent >= 0) & (parent < node))
    invalid = tl.sum(tl.where(~valid, 1, 0), axis=0) > 0
    parent = tl.where(invalid, chain, parent)
    tl.store(parent_ptr + req * N + node, parent.to(tl.int32), mask=is_node)

    # Climb from every node to the root.
    cur = node.to(tl.int64)
    climbing = is_node
    depth = tl.zeros([NODE_LANES], dtype=tl.int64)
    ancestors = tl.zeros([NODE_LANES], dtype=tl.int64)
    one = tl.full([NODE_LANES], 1, dtype=tl.int64)
    for _ in tl.static_range(N):
        ancestors = tl.where(climbing, ancestors | (one << cur), ancestors)
        above = gather_lanes(parent, cur, node)
        climbing = climbing & (above >= 0)
        depth = depth + climbing.to(tl.int64)
        cur = tl.where(climbing, above, cur)
    tl.store(depth_ptr + req * N + node, depth.to(tl.int32), mask=is_node)
    tl.store(ancestors_ptr + req * N + node, ancestors.to(tl.int32), mask=is_node)

    # The same climb again, keeping the node met at every depth.
    ancestor_at_depth = tl.full([NODE_LANES, NODE_LANES], -1, dtype=tl.int64)
    cur = node.to(tl.int64)
    cur_depth = depth
    climbing = is_node
    for _ in tl.static_range(N):
        here = climbing[:, None] & (node[None, :] == cur_depth[:, None])
        ancestor_at_depth = tl.where(here, cur[:, None], ancestor_at_depth)
        above = gather_lanes(parent, cur, node)
        climbing = climbing & (above >= 0)
        cur = tl.where(climbing, above, cur)
        cur_depth = cur_depth - 1
    tl.store(
        ancestor_at_depth_ptr + req * N * N + node[:, None] * N + node[None, :],
        ancestor_at_depth,
        mask=is_node[:, None] & is_node[None, :],
    )

    # `level` levels above a node: the row of an ancestor or a history column.
    above = node.to(tl.int64)
    for level in tl.static_range(1, CONV_HISTORY + 1):
        above = gather_lanes(parent, tl.maximum(above, 0), node)
        entry = CONV_HISTORY + tl.where(above >= 0, above, depth - level)
        tl.store(
            conv_src_ptr + (req * N + node) * CONV_HISTORY + CONV_HISTORY - level,
            entry.to(tl.int32),
            mask=is_node,
        )

    # A node with a child that is not the next row parks its state until the
    # last such child has loaded it, in the lowest slot that is free by then.
    later_row = node[None, :] >= node[:, None] + 2
    late_child = (parent[None, :] == node[:, None]) & later_row & is_node[None, :]
    last_late_child = tl.max(tl.where(late_child, node[None, :], -1), axis=1)
    slot = tl.arange(0, SLOT_LANES)
    # A lane past the last slot is never free.
    last_reader = tl.where(slot < NUM_CARRY_SLOTS, -1, N).to(tl.int32)
    carry_save = tl.full([NODE_LANES], -1, dtype=tl.int32)
    for i in tl.static_range(N):
        last = tl.sum(tl.where(node == i, last_late_child, 0), axis=0)
        free = tl.min(tl.where(last_reader <= i, slot, NUM_CARRY_SLOTS), axis=0)
        parks = last >= 0
        last_reader = tl.where(parks & (slot == free), last, last_reader)
        carry_save = tl.where(parks & (node == i), free, carry_save)
    parent_slot = gather_lanes(carry_save, tl.maximum(parent, 0), node)
    carry_load = tl.where(parent == chain, -1, parent_slot)
    tl.store(carry_save_ptr + req * N + node, carry_save, mask=is_node)
    tl.store(carry_load_ptr + req * N + node, carry_load, mask=is_node)

    # The spine (the root and each first child of a spine node) stores its
    # states where a chain does. The other nodes take the free columns from
    # N - 1 downwards by (depth, index), so none gets one below its depth.
    same_parent = parent[None, :] == parent[:, None]
    earlier_sibling = (node[None, :] < node[:, None]) & same_parent
    not_first_child = tl.sum(tl.where(earlier_sibling, 1, 0), axis=1) > 0
    not_first_children = tl.sum(
        tl.where(not_first_child, one << node.to(tl.int64), 0), axis=0
    )
    spine = (ancestors & not_first_children) == 0
    deeper = depth[None, :] > depth[:, None]
    same_depth = depth[None, :] == depth[:, None]
    ahead = deeper | (same_depth & (node[None, :] > node[:, None]))
    rank = tl.sum(tl.where(ahead & ~spine[None, :] & is_node[None, :], 1, 0), axis=1)
    state_col = tl.where(spine, depth, N - 1 - rank)
    tl.store(state_col_ptr + req * N + node, state_col.to(tl.int32), mask=is_node)

    seq_len = tl.load(seq_lens_ptr + req)
    tl.store(prefix_lens_ptr + req, tl.maximum(seq_len - N, N))


class TreeState:
    """Tree of the verify step in flight, in device buffers at fixed addresses.

    One per worker; `num_reqs` is `max_num_seqs`, 1 in a server, and
    `num_nodes` (N) is `num_speculative_tokens + 1`. `P` is the committed
    context length before the step. Tables are int32 unless noted.

    Attributes:
        parent: [num_reqs, N], `parent[0] == -1`, `0 <= parent[i] < i`.
            Written by the speculator inside the drafter's CUDA graph, by
            `set_chain`, and by `stage`, which makes a row that is not such a
            tree the chain.
        depth, ancestors: [num_reqs, N]; bit `n` of `ancestors[j]` is set iff
            node `n` is on the root path of node `j`, `j` included.
        ancestor_at_depth: int64 [num_reqs, N, N], the node at depth `d` of
            the root path of node `j`; -1 for `d > depth[j]`.
        conv_src: [num_reqs, N, 3], the indices into `W = [c_0, c_1, c_2,
            x_0, .., x_{N-1}]` (history columns of the conv line, then the raw
            rows) of the 3 entries before `x_i` on the root path of node `i`.
        carry_load, carry_save: [num_reqs, N]. The state update runs the
            nodes in index order: node `i` first loads slot `carry_load[i]`
            (its parent is not node `i - 1`) and then parks its state in slot
            `carry_save[i]`; -1 for neither. At most N // 2 states wait at
            once: a parked node and each node parked before it that still
            waits have distinct late children after it.
        state_col: [num_reqs, N], the state slot of the request that node `i`
            writes: a permutation of 0..N-1 with `state_col[i] >= depth[i]`.
        prefix_lens: [num_reqs], `max(P, N)`, the sequence length of the
            prefix call of the tree attention.
        path, count: [num_reqs, N] and [num_reqs], written by the acceptor:
            the accepted node at each depth `k <= count`.
        active: host flag, the tree kernels verify this step.
        commit_pending: host flag, set by the acceptor when it walked the
            tree of the step.
        on_accept: called by the acceptor after the walk of a tree step.
        num_nodes, num_carry_slots, conv_history: the sizes of the plan.

    """

    def __init__(self, num_reqs: int, device: torch.device, num_nodes: int) -> None:
        if not 2 <= num_nodes <= MAX_NUM_NODES:
            raise ValueError(
                f"A draft tree has 2 to {MAX_NUM_NODES} nodes, got {num_nodes}"
            )
        self.num_nodes = num_nodes
        self.num_carry_slots = num_nodes // 2
        self.conv_history = CONV_HISTORY
        self.chain = chain_structure(num_reqs, num_nodes, device)
        self.parent, self.depth, self.ancestors, self.ancestor_at_depth = (
            chain_structure(num_reqs, num_nodes, device)
        )
        # The plan of the chain is the stock decode step.
        node = torch.arange(num_nodes, dtype=torch.int32, device=device)
        history = torch.arange(CONV_HISTORY, dtype=torch.int32, device=device)
        self.conv_src = (node[:, None] + history[None, :]).repeat(num_reqs, 1, 1)
        self.carry_load = torch.full_like(self.parent, -1)
        self.carry_save = torch.full_like(self.parent, -1)
        self.state_col = node.repeat(num_reqs, 1)
        self.prefix_lens = torch.full(
            (num_reqs,), num_nodes, dtype=torch.int32, device=device
        )
        self.path = node.repeat(num_reqs, 1)
        self.count = torch.zeros(num_reqs, dtype=torch.int32, device=device)
        self.active = False
        self.commit_pending = False
        self.on_accept: OnAccept | None = None

    @property
    def structure(self) -> TreeStructure:
        """Structure of the rows as they were verified: the staged tree on a
        tree step, the chain on any other step."""
        if self.active:
            return self.parent, self.depth, self.ancestors, self.ancestor_at_depth
        return self.chain

    def stage(self, seq_lens: torch.Tensor) -> None:
        """Derive the structure and the plan from `parent` and `seq_lens`
        (int32 [num_reqs], `P + N`), in one launch with no host sync."""
        _stage_kernel[(self.parent.shape[0],)](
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
            NODE_LANES=triton.next_power_of_2(self.num_nodes),
            CONV_HISTORY=CONV_HISTORY,
            NUM_CARRY_SLOTS=self.num_carry_slots,
            SLOT_LANES=triton.next_power_of_2(self.num_carry_slots),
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
        `conv_history`) are those the layer's kernels are built for."""
        ...
