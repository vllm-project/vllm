# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TreeFlash tree staging: the stage kernel on every tree of 8 nodes against a
reference that derives each table from its definition, and what the tree
kernels and the commit rely on, by executing the plans of that reference.
The tables hold node indices and slot numbers, so they are compared exactly."""

import itertools

import torch

from tests.models.nemotron_h.utils import (
    CHAIN,
    requires_cuda,
    root_path,
    stage,
    staged_tree,
)
from vllm.v1.worker.gpu.spec_decode.treeflash.tree import (
    CONV_HISTORY,
    N_NODES,
    NUM_CARRY_SLOTS,
    TreeState,
)

# Its deepest root path, 0-2-3-5-7, is not a prefix of the node order.
TREE = (-1, 0, 0, 2, 2, 3, 3, 5)
# Every tree of 8 nodes in node order, parent[i] < i: 7! = 5040 trees.
ALL_TREES = [
    (-1, *parents)
    for parents in itertools.product(*(range(i) for i in range(1, N_NODES)))
]
# The tables that `TreeState.stage` derives from `parent`.
TABLES = (
    "depth",
    "ancestors",
    "ancestor_at_depth",
    "conv_src",
    "carry_load",
    "carry_save",
    "state_col",
)


def stage_reference(parent):
    """The tables of one tree by name, each from its definition."""
    paths = [root_path(parent, node) for node in range(N_NODES)]
    depth = [len(path) - 1 for path in paths]
    spine = [True] * N_NODES
    for node in range(1, N_NODES):
        is_first_child = parent[node] not in parent[1:node]
        spine[node] = spine[parent[node]] and is_first_child

    # The conv window of a node ends with the rows of its root path, behind
    # the history columns; the plan names the entries before the node's own.
    history = list(range(CONV_HISTORY))
    windows = [history + [CONV_HISTORY + n for n in path] for path in paths]
    conv_src = [window[-CONV_HISTORY - 1 : -1] for window in windows]

    # The nodes run in index order. Per carry slot, the last node that loads
    # the state parked in it.
    carry_load, carry_save = [-1] * N_NODES, [-1] * N_NODES
    last_reader = [-1] * NUM_CARRY_SLOTS
    for node in range(N_NODES):
        if parent[node] != node - 1:
            carry_load[node] = carry_save[parent[node]]
        late_children = [c for c in range(node + 2, N_NODES) if parent[c] == node]
        if late_children:
            slot = min(s for s in range(NUM_CARRY_SLOTS) if last_reader[s] <= node)
            carry_save[node], last_reader[slot] = slot, late_children[-1]

    state_col = list(depth)
    off_spine = [node for node in range(N_NODES) if not spine[node]]
    off_spine.sort(key=lambda node: (depth[node], node), reverse=True)
    for rank, node in enumerate(off_spine):
        state_col[node] = N_NODES - 1 - rank

    return {
        "depth": depth,
        "ancestors": [sum(1 << node for node in path) for path in paths],
        "ancestor_at_depth": [path + [-1] * (N_NODES - len(path)) for path in paths],
        "spine": spine,
        "conv_src": conv_src,
        "carry_load": carry_load,
        "carry_save": carry_save,
        "state_col": state_col,
    }


def assert_staged_as(tree, trees):
    assert tree.parent.tolist() == [list(parent) for parent in trees]
    references = [stage_reference(parent) for parent in trees]
    for name in TABLES:
        want = [reference[name] for reference in references]
        assert getattr(tree, name).tolist() == want, name


def test_carry_plan_hands_every_node_the_state_of_its_parent():
    """The plan executed as the tree state update executes it: the nodes in
    index order, a load before and a save after each. No tree needs more
    than `NUM_CARRY_SLOTS` slots, and some tree needs them all."""
    slots_used = set()
    for parent in ALL_TREES:
        plan = stage_reference(parent)
        parked: list[int | None] = [None] * NUM_CARRY_SLOTS
        held = -1  # the node whose state the kernel holds; -1: the start state
        for node in range(N_NODES):
            if plan["carry_load"][node] >= 0:
                held = parked[plan["carry_load"][node]]
            assert held == parent[node], (parent, node)
            held = node
            if plan["carry_save"][node] >= 0:
                parked[plan["carry_save"][node]] = node
        slots_used.update(plan["carry_save"])

    assert slots_used == {-1, *range(NUM_CARRY_SLOTS)}


def test_state_columns_let_the_commit_move_every_root_path_in_place():
    """Every node stores its state in a column of its own, a spine node where
    a chain row of its depth does. Whatever root path is accepted, the commit
    `slot[k] <- slot[state_col[path[k]]]`, `k` ascending, then leaves the
    state of `path[k]` in slot `k`."""
    for parent in ALL_TREES:
        plan = stage_reference(parent)
        depth, spine, state_col = plan["depth"], plan["spine"], plan["state_col"]
        assert sorted(state_col) == list(range(N_NODES)), parent
        assert all(col >= d for col, d in zip(state_col, depth)), parent
        assert all(col == d for col, d, s in zip(state_col, depth, spine) if s), parent

        for node in range(N_NODES):
            path = root_path(parent, node)
            # The node whose state each slot holds, as the step leaves them.
            slots = sorted(range(N_NODES), key=lambda n: state_col[n])
            for k in range(1, len(path)):
                slots[k] = slots[state_col[path[k]]]
            assert slots[: len(path)] == path, (parent, path)


@requires_cuda
def test_stage_matches_reference():
    """Every tree is kept as drafted and its structure and plan derived, in
    one launch."""
    assert_staged_as(staged_tree(ALL_TREES), ALL_TREES)


@requires_cuda
def test_stage_verifies_an_invalid_tree_as_the_chain():
    """Whatever a drafter, a dummy batch or a graph capture leaves in
    `parent`, the tables hold a tree, and the requests beside it keep
    theirs."""
    int32 = torch.iinfo(torch.int32)
    invalid = [
        (0,) * N_NODES,  # no root
        (-1, 1, 0, 0, 0, 0, 0, 0),  # own parent
        (-1, 0, 0, -1, 0, 0, 0, 0),  # second root
        (-1, 0, 1, 2, 3, 4, 5, N_NODES),  # behind the last node
        (int32.max,) * N_NODES,
    ]

    tree = staged_tree([TREE, *invalid, TREE])

    assert_staged_as(tree, [TREE, *[CHAIN] * len(invalid), TREE])


@requires_cuda
def test_stage_never_gives_the_prefix_call_fewer_keys_than_rows():
    """`prefix_lens` is the committed context length, and 8 below that: also
    for a dummy batch, whose sequence length can be 0."""
    context_lens = [-N_NODES, 0, 1, N_NODES - 1, N_NODES, N_NODES + 1, 500_000]
    tree = TreeState(len(context_lens), torch.device("cuda"))
    seq_lens = torch.tensor(context_lens, dtype=torch.int32, device="cuda") + N_NODES

    stage(tree, [TREE] * len(context_lens), seq_lens)

    assert tree.prefix_lens.tolist() == [8, 8, 8, 8, 8, 9, 500_000]
