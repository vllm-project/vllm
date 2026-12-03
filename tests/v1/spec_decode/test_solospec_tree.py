# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SoloSpec with a TreeFlash tree head: the carry after a verified tree. The
end-to-end case is in tests/v1/e2e/spec_decode/acceptance_rates/solospec/."""

import torch

from tests.models.nemotron_h.utils import DEVICE, requires_cuda, staged_tree
from vllm.v1.worker.gpu.spec_decode.solospec.carry import (
    carry_top_k,
    tree_carry_source_rows,
)
from vllm.v1.worker.gpu.spec_decode.treeflash.acceptor import walk_tree

# The children of node 2 are 3 and 4, of node 3 are 5 and 6, of node 5 is 7.
TREE = (-1, 0, 0, 2, 2, 3, 3, 5)
N_NODES = len(TREE)
VOCAB, MASK = 64, 1


@requires_cuda
def test_carry_after_a_tree_step_reads_the_first_child_chain():
    """The target draws node 2's token after the root and none of node 2's
    children: acceptance stops at node 2. The next block's draft rows carry the
    verifier's predictions at the first-child chain below it, nodes 3, 5, 7,
    and the rows past that leaf carry nothing."""
    tree = staged_tree([TREE])
    tokens = 10 + torch.arange(N_NODES, device=DEVICE)
    draws = torch.full((N_NODES,), 9, device=DEVICE)
    draws[0] = tokens[2]
    node_tokens = torch.zeros(1, N_NODES, dtype=torch.int64, device=DEVICE)
    qsl = torch.tensor([0, N_NODES], dtype=torch.int32, device=DEVICE)
    walk_tree(draws, tokens, qsl, tree.structure, tree.path, tree.count, node_tokens)
    assert tree.path[0, :2].tolist() == [0, 2] and tree.count.tolist() == [1]

    num_steps = N_NODES - 1
    rows, carried = tree_carry_source_rows(
        qsl, tree.parent, tree.path, tree.count, num_steps, N_NODES
    )
    # The verifier's logits of the node rows: row n predicts token 20 + n.
    nodes = torch.arange(N_NODES, device=DEVICE)
    logits = torch.zeros(N_NODES, VOCAB, device=DEVICE)
    logits[nodes, 20 + nodes] = 5.0
    ids = torch.zeros(num_steps, 1, dtype=torch.int64, device=DEVICE)
    probs = torch.zeros(num_steps, 1, device=DEVICE)
    valid = torch.zeros(num_steps, dtype=torch.bool, device=DEVICE)
    # One request: its carry rows end at the chain length.
    carry_top_k(
        logits[rows.flatten()], carried, carried, num_steps, MASK, ids, probs, valid
    )

    assert carried.tolist() == [3]
    assert valid.tolist() == [True] * 3 + [False] * 4
    assert ids[:3, 0].tolist() == [23, 25, 27]
    assert ids[3:, 0].tolist() == [MASK] * 4
