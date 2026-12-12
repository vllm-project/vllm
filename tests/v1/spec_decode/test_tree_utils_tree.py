# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`TreeState.prepare_step` on trees of 2 to 31 nodes against a reference
that derives each table from its definition. The tables hold node indices
and slot numbers, so they are compared exactly."""

import pytest
import torch

from tests.models.nemotron_h.utils import (
    CHAIN,
    ENUMERATED_NUM_NODES,
    SAMPLED_NUM_NODES,
    prepare_step,
    prepared_tree,
    requires_cuda,
    root_path,
    trees_of,
)
from vllm.v1.worker.gpu.spec_decode.tree_utils.tree import TreeState

# Its deepest root path, 0-2-3-5-7, is not a prefix of the node order.
TREE = (-1, 0, 0, 2, 2, 3, 3, 5)
# The test's own choice: the rows before a node that a causal conv of 4 taps
# reads. The trees of 2 and of 3 nodes are shorter than this history.
CONV_HISTORY = 3
# The tables that `TreeState.prepare_step` derives from `parent`.
TABLES = (
    "depth",
    "ancestors",
    "ancestor_at_depth",
    "conv_src",
    "carry_load",
    "carry_save",
    "state_col",
)


def prepare_step_reference(parent, conv_history):
    """The tables of one tree by name, each from its definition."""
    num_nodes = len(parent)
    # As `TreeState` derives them: a slot for every second node.
    num_carry_slots = num_nodes // 2
    paths = [root_path(parent, node) for node in range(num_nodes)]
    depth = [len(path) - 1 for path in paths]
    first_child_path = [True] * num_nodes
    for node in range(1, num_nodes):
        is_first_child = parent[node] not in parent[1:node]
        first_child_path[node] = first_child_path[parent[node]] and is_first_child

    # The conv window of a node ends with the rows of its root path, behind
    # the history columns; `conv_src` names the entries before the node's own.
    history = list(range(conv_history))
    windows = [history + [conv_history + n for n in path] for path in paths]
    conv_src = [window[-conv_history - 1 : -1] for window in windows]

    # The nodes run in index order. Per carry slot, the last node that loads
    # the state saved in it.
    carry_load, carry_save = [-1] * num_nodes, [-1] * num_nodes
    last_reader = [-1] * num_carry_slots
    for node in range(num_nodes):
        if parent[node] != node - 1:
            carry_load[node] = carry_save[parent[node]]
        non_adjacent_children = [
            c for c in range(node + 2, num_nodes) if parent[c] == node
        ]
        if non_adjacent_children:
            slot = min(s for s in range(num_carry_slots) if last_reader[s] <= node)
            carry_save[node], last_reader[slot] = slot, non_adjacent_children[-1]

    state_col = list(depth)
    off_first_child_path = [
        node for node in range(num_nodes) if not first_child_path[node]
    ]
    off_first_child_path.sort(key=lambda node: (depth[node], node), reverse=True)
    for rank, node in enumerate(off_first_child_path):
        state_col[node] = num_nodes - 1 - rank

    return {
        "depth": depth,
        "ancestors": [sum(1 << node for node in path) for path in paths],
        "ancestor_at_depth": [path + [-1] * (num_nodes - len(path)) for path in paths],
        "conv_src": conv_src,
        "carry_load": carry_load,
        "carry_save": carry_save,
        "state_col": state_col,
    }


def assert_prepared_as(tree, trees):
    assert tree.parent.tolist() == [list(parent) for parent in trees]
    references = [prepare_step_reference(parent, tree.conv_history) for parent in trees]
    for name in TABLES:
        want = [reference[name] for reference in references]
        assert getattr(tree, name).tolist() == want, name


@requires_cuda
@pytest.mark.parametrize(
    ("num_nodes", "conv_history"),
    [
        *(
            pytest.param(num_nodes, CONV_HISTORY, id=f"{num_nodes}_nodes")
            for num_nodes in (*ENUMERATED_NUM_NODES, *SAMPLED_NUM_NODES)
        ),
        # A target without Mamba2 layers has no conv history, the default of
        # a tree state: its `conv_src` has no column.
        pytest.param(5, 0, id="5_nodes-no_conv_history"),
    ],
)
def test_prepare_step_matches_reference(num_nodes, conv_history):
    """Every tree is kept as drafted and its structure and index tables
    derived, in one launch. Of the sizes, only 2 and 8 fill the vector lanes
    of the kernel: with the others a lane that is no node must not count as
    one, or a tree is taken for no tree and verified as the chain."""
    trees = trees_of(num_nodes)
    assert_prepared_as(prepared_tree(trees, conv_history), trees)


@requires_cuda
def test_prepare_step_verifies_an_invalid_tree_as_the_chain():
    """Whatever a drafter, a dummy batch or a graph capture leaves in
    `parent`, the tables hold a tree, and the requests beside it keep
    theirs."""
    num_nodes = len(TREE)
    int32 = torch.iinfo(torch.int32)
    invalid = [
        (0,) * num_nodes,  # no root
        (-1, 1, 0, 0, 0, 0, 0, 0),  # own parent
        (-1, 0, 0, -1, 0, 0, 0, 0),  # second root
        (-1, 0, 1, 2, 3, 4, 5, num_nodes),  # behind the last node
        (int32.max,) * num_nodes,
    ]

    tree = prepared_tree([TREE, *invalid, TREE], CONV_HISTORY)

    assert_prepared_as(tree, [TREE, *[CHAIN] * len(invalid), TREE])


@requires_cuda
def test_prepare_step_never_gives_the_prefix_call_fewer_keys_than_rows():
    """`prefix_lens` is the committed context length, and the number of rows
    below that: also for a dummy batch, whose sequence length can be 0."""
    num_nodes = len(TREE)
    context_lens = [-num_nodes, 0, 1, num_nodes - 1, num_nodes, num_nodes + 1, 500_000]
    tree = TreeState(len(context_lens), torch.device("cuda"), num_nodes, CONV_HISTORY)
    seq_lens = torch.tensor(context_lens, dtype=torch.int32, device="cuda") + num_nodes

    prepare_step(tree, [TREE] * len(context_lens), seq_lens)

    assert tree.prefix_lens.tolist() == [*[num_nodes] * 5, num_nodes + 1, 500_000]
