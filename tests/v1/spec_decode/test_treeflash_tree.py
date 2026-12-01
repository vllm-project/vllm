# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TreeFlash tree staging: the stage kernel on every tree of 8 nodes, on
sampled trees of 12 nodes and of the most nodes, against a reference that
derives each table from its definition, and what the tree kernels and the
commit rely on, by executing the plans of that reference. The tables hold
node indices and slot numbers, so they are compared exactly."""

import itertools

import pytest
import torch

from tests.models.nemotron_h.utils import (
    CHAIN,
    N_NODES,
    SIX_CARRIES,
    random_tree,
    requires_cuda,
    root_path,
    stage,
    staged_tree,
)
from vllm.v1.worker.gpu.spec_decode.treeflash.tree import (
    CONV_HISTORY,
    MAX_NUM_NODES,
    TreeState,
)

# Its deepest root path, 0-2-3-5-7, is not a prefix of the node order.
TREE = (-1, 0, 0, 2, 2, 3, 3, 5)
# Every tree of 8 nodes in node order, parent[i] < i: 7! = 5040 trees.
ALL_TREES = [
    (-1, *parents)
    for parents in itertools.product(*(range(i) for i in range(1, N_NODES)))
]
# By node count: the one tree of 2 nodes (fewer nodes than history columns);
# those trees; 4096 trees of 12 nodes with one that needs every carry slot; 512
# trees of the most nodes.
TREES: dict[int, list[tuple[int, ...]]] = {
    2: [(-1, 0)],
    N_NODES: ALL_TREES,
    12: [SIX_CARRIES, *(random_tree(seed, 12) for seed in range(4096))],
    MAX_NUM_NODES: [random_tree(seed, MAX_NUM_NODES) for seed in range(512)],
}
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
    num_nodes, num_carry_slots = len(parent), len(parent) // 2
    paths = [root_path(parent, node) for node in range(num_nodes)]
    depth = [len(path) - 1 for path in paths]
    spine = [True] * num_nodes
    for node in range(1, num_nodes):
        is_first_child = parent[node] not in parent[1:node]
        spine[node] = spine[parent[node]] and is_first_child

    # The conv window of a node ends with the rows of its root path, behind
    # the history columns; the plan names the entries before the node's own.
    history = list(range(CONV_HISTORY))
    windows = [history + [CONV_HISTORY + n for n in path] for path in paths]
    conv_src = [window[-CONV_HISTORY - 1 : -1] for window in windows]

    # The nodes run in index order. Per carry slot, the last node that loads
    # the state parked in it.
    carry_load, carry_save = [-1] * num_nodes, [-1] * num_nodes
    last_reader = [-1] * num_carry_slots
    for node in range(num_nodes):
        if parent[node] != node - 1:
            carry_load[node] = carry_save[parent[node]]
        late_children = [c for c in range(node + 2, num_nodes) if parent[c] == node]
        if late_children:
            slot = min(s for s in range(num_carry_slots) if last_reader[s] <= node)
            carry_save[node], last_reader[slot] = slot, late_children[-1]

    state_col = list(depth)
    off_spine = [node for node in range(num_nodes) if not spine[node]]
    off_spine.sort(key=lambda node: (depth[node], node), reverse=True)
    for rank, node in enumerate(off_spine):
        state_col[node] = num_nodes - 1 - rank

    return {
        "depth": depth,
        "ancestors": [sum(1 << node for node in path) for path in paths],
        "ancestor_at_depth": [path + [-1] * (num_nodes - len(path)) for path in paths],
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


@pytest.mark.parametrize("num_nodes", [N_NODES, 12])
def test_carry_plan_hands_every_node_the_state_of_its_parent(num_nodes):
    """The plan executed as the tree state update executes it: the nodes in
    index order, a load before and a save after each. No tree needs more
    than `num_nodes // 2` slots, and some tree needs them all."""
    slots_used = set()
    for parent in TREES[num_nodes]:
        plan = stage_reference(parent)
        parked: list[int | None] = [None] * (num_nodes // 2)
        held = -1  # the node whose state the kernel holds; -1: the start state
        for node in range(num_nodes):
            if plan["carry_load"][node] >= 0:
                held = parked[plan["carry_load"][node]]
            assert held == parent[node], (parent, node)
            held = node
            if plan["carry_save"][node] >= 0:
                parked[plan["carry_save"][node]] = node
        slots_used.update(plan["carry_save"])

    assert slots_used == {-1, *range(num_nodes // 2)}


@pytest.mark.parametrize("num_nodes", [N_NODES, 12])
def test_state_columns_let_the_commit_move_every_root_path_in_place(num_nodes):
    """Every node stores its state in a column of its own, a spine node where
    a chain row of its depth does. Whatever root path is accepted, the commit
    `slot[k] <- slot[state_col[path[k]]]`, `k` ascending, then leaves the
    state of `path[k]` in slot `k`."""
    for parent in TREES[num_nodes]:
        plan = stage_reference(parent)
        depth, spine, state_col = plan["depth"], plan["spine"], plan["state_col"]
        assert sorted(state_col) == list(range(num_nodes)), parent
        assert all(col >= d for col, d in zip(state_col, depth)), parent
        assert all(col == d for col, d, s in zip(state_col, depth, spine) if s), parent

        for node in range(num_nodes):
            path = root_path(parent, node)
            # The node whose state each slot holds, as the step leaves them.
            slots = sorted(range(num_nodes), key=lambda n: state_col[n])
            for k in range(1, len(path)):
                slots[k] = slots[state_col[path[k]]]
            assert slots[: len(path)] == path, (parent, path)


@requires_cuda
@pytest.mark.parametrize("num_nodes", list(TREES))
def test_stage_matches_reference(num_nodes):
    """Every tree is kept as drafted and its structure and plan derived, in
    one launch."""
    assert_staged_as(staged_tree(TREES[num_nodes]), TREES[num_nodes])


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
    tree = TreeState(len(context_lens), torch.device("cuda"), N_NODES)
    seq_lens = torch.tensor(context_lens, dtype=torch.int32, device="cuda") + N_NODES

    stage(tree, [TREE] * len(context_lens), seq_lens)

    assert tree.prefix_lens.tolist() == [8, 8, 8, 8, 8, 9, 500_000]
