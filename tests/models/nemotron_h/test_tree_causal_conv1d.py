# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The tree causal conv update against `causal_conv1d_update`: node `i` gets
the last row of the chain on its root path from the same conv line, and the
line is left as that kernel leaves it after the same N rows (8, 12 and the
largest tree)."""

from dataclasses import dataclass

import pytest
import torch

from tests.models.nemotron_h.utils import (
    CHAIN,
    DEVICE,
    HAS_TREE_KERNELS,
    INTERLEAVED_CHAINS,
    N_NODES,
    SIX_CARRIES,
    SKIP_REASON,
    STAR,
    assert_within_bf16_rounding,
    differing,
    random_tree,
    root_path,
    staged_tree,
)

if not HAS_TREE_KERNELS:
    pytest.skip(SKIP_REASON, allow_module_level=True)

from vllm.model_executor.layers.mamba.ops.causal_conv1d import (  # noqa: E402
    causal_conv1d_update,
)
from vllm.models.nemotron_h.nvidia.ops.cute_dsl.tree_causal_conv1d import (  # noqa: E402
    _TREE_CAUSAL_CONV1D_KERNEL,
)
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID  # noqa: E402
from vllm.v1.worker.gpu.spec_decode.treeflash.tree import (  # noqa: E402
    CONV_HISTORY,
    MAX_NUM_NODES,
)

DTYPE = torch.bfloat16
KERNEL_WIDTH = CONV_HISTORY + 1
# The Mamba2 layer of Nemotron 3.5 Super: 128 heads of 64, 8 groups, state 128.
INTERMEDIATE = 128 * 64
CONV_DIM = INTERMEDIATE + 2 * 8 * 128
NUM_HEADS = 128


@dataclass
class Step:
    """Inputs of one decode step of `num_reqs` requests of `num_nodes` rows."""

    num_nodes: int
    x: torch.Tensor
    conv_cache: torch.Tensor
    weight: torch.Tensor
    bias: torch.Tensor
    conv_state_indices: torch.Tensor
    num_accepted_tokens: torch.Tensor
    query_start_loc: torch.Tensor


def _int32(values: list) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.int32, device=DEVICE)


def _randn(*shape: int) -> torch.Tensor:
    return torch.randn(*shape, device=DEVICE).to(DTYPE)


def _make_step(
    num_accepted_tokens: list[int], dim_first: bool = False, num_nodes: int = N_NODES
) -> Step:
    """Random inputs of a step; request `b` owns conv line `b + 1`."""
    torch.manual_seed(0)
    num_reqs = len(num_accepted_tokens)
    # As in `MambaMixer2`, the conv input is a slice of the projected states.
    projected = _randn(num_reqs * num_nodes, INTERMEDIATE + CONV_DIM + NUM_HEADS)
    # A conv line holds the last 3 tokens and the drafts of a step.
    state_len = CONV_HISTORY + num_nodes - 1
    line_shape = (CONV_DIM, state_len) if dim_first else (state_len, CONV_DIM)
    return Step(
        num_nodes=num_nodes,
        x=projected[:, INTERMEDIATE : INTERMEDIATE + CONV_DIM],
        # Block 0 is the null block.
        conv_cache=_randn(1 + num_reqs, *line_shape),
        weight=_randn(CONV_DIM, KERNEL_WIDTH),
        bias=_randn(CONV_DIM),
        # Only the first of the 8 state slots of a request holds its conv line.
        conv_state_indices=_int32([[b + 1] * num_nodes for b in range(num_reqs)]),
        num_accepted_tokens=_int32(num_accepted_tokens),
        query_start_loc=_int32([b * num_nodes for b in range(num_reqs + 1)]),
    )


def _conv_state_view(conv_cache: torch.Tensor) -> torch.Tensor:
    """The conv state as the conv kernels take it: (lines, dim, state_len)."""
    dim_first = conv_cache.shape[1] == CONV_DIM
    return conv_cache if dim_first else conv_cache.transpose(-1, -2)


def _run(
    step: Step, conv_cache: torch.Tensor, conv_src: torch.Tensor, out: torch.Tensor
) -> None:
    _TREE_CAUSAL_CONV1D_KERNEL(
        x=step.x,
        conv_state=_conv_state_view(conv_cache),
        weight=step.weight,
        bias=step.bias,
        conv_state_indices=step.conv_state_indices,
        num_accepted_tokens=step.num_accepted_tokens,
        query_start_loc=step.query_start_loc,
        conv_src=conv_src,
        out=out,
    )


def _tree_conv(
    step: Step, parents: list[tuple[int, ...]], out: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """The tree kernel on a copy of the conv state: output rows, state after."""
    conv_cache = step.conv_cache.clone()
    if out is None:
        out = torch.empty(step.x.shape, dtype=DTYPE, device=DEVICE)
    _run(step, conv_cache, staged_tree(parents).conv_src, out)
    return out, conv_cache


def _chain_conv(
    step: Step, req: int, path: list[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """`causal_conv1d_update` on the rows `path` of request `req`, as a chain
    on a copy of the conv state: output rows, state after."""
    conv_cache = step.conv_cache.clone()
    first_row = req * step.num_nodes
    # A copy: `causal_conv1d_update` writes its output over its input.
    rows = step.x[[first_row + node for node in path]]
    out = causal_conv1d_update(
        rows,
        _conv_state_view(conv_cache),
        step.weight,
        step.bias,
        "silu",
        conv_state_indices=step.conv_state_indices[req : req + 1],
        num_accepted_tokens=step.num_accepted_tokens[req : req + 1],
        query_start_loc=_int32([0, len(path)]),
        max_query_len=step.num_nodes,
    )
    return out, conv_cache


def _assert_rows_match_chain(
    out: torch.Tensor, step: Step, req: int, parent: tuple[int, ...]
) -> None:
    """Every node of request `req` has the last row of the chain on its root
    path. Both kernels round every product to bf16 and sum in fp32 in the same
    order: at most 1 element in 1,000 may differ at all."""
    num_nodes = step.num_nodes
    for node in range(num_nodes):
        expected = _chain_conv(step, req, root_path(parent, node))[0][-1]
        assert_within_bf16_rounding(out[req * num_nodes + node], expected, 1e-3)


@pytest.mark.parametrize("dim_first", [False, True], ids=["SD", "DS"])
@pytest.mark.parametrize(
    ("parent", "num_accepted_tokens"),
    [
        pytest.param(CHAIN, 3, id="chain"),
        # Every window but the root's is (c_1, c_2, x_0).
        pytest.param(STAR, 3, id="star"),
        # Depths 0 to 4, and from node 2 on no node follows its parent.
        pytest.param(INTERLEAVED_CHAINS, 3, id="interleaved_chains"),
        # The committed window at the first and at the last place of the line.
        pytest.param(INTERLEAVED_CHAINS, 1, id="window_first"),
        pytest.param(INTERLEAVED_CHAINS, N_NODES, id="window_last"),
        pytest.param(SIX_CARRIES, 3, id="six_carries"),
        pytest.param(random_tree(5, 12), 12, id="random12_window_last"),
        pytest.param(random_tree(6, MAX_NUM_NODES), 3, id="random_max"),
        # Fewer nodes than history columns.
        pytest.param((-1, 0), 1, id="two_nodes"),
    ],
)
def test_rows_and_line_match_chain(
    parent: tuple[int, ...], num_accepted_tokens: int, dim_first: bool
):
    """In both conv state layouts every node has the row of the chain on its
    root path, and the line holds c_1, c_2 and the raw rows in node order,
    whatever the tree: what `causal_conv1d_update` leaves after the same 8
    rows. No other line changes."""
    step = _make_step([num_accepted_tokens], dim_first, len(parent))
    out, conv_cache = _tree_conv(step, [parent])
    _assert_rows_match_chain(out, step, 0, parent)
    _, chain_cache = _chain_conv(step, 0, list(range(len(parent))))
    assert differing(conv_cache, chain_cache) == 0


def test_null_line_is_skipped():
    """As `causal_conv1d_update`, the kernel writes nothing for a request whose
    conv line is the null block, and processes the other requests."""
    step = _make_step([3, 3])
    step.conv_state_indices[0] = NULL_BLOCK_ID
    untouched = torch.full(step.x.shape, 7.0, dtype=DTYPE, device=DEVICE)
    out, conv_cache = _tree_conv(step, [CHAIN, CHAIN], untouched.clone())
    assert differing(out[:N_NODES], untouched[:N_NODES]) == 0
    assert differing(conv_cache[NULL_BLOCK_ID], step.conv_cache[NULL_BLOCK_ID]) == 0
    _assert_rows_match_chain(out, step, 1, CHAIN)


def test_cuda_graph_replay_reads_the_plan_of_the_step():
    """A decode graph is captured once and replayed on every tree: the replay
    must take the plan from `conv_src` as it is then, and give what an eager
    call on that plan gives."""
    step = _make_step([3])
    conv_cache = step.conv_cache.clone()
    conv_src = staged_tree([CHAIN]).conv_src
    out = torch.empty(step.x.shape, dtype=DTYPE, device=DEVICE)
    # The first call compiles the kernel.
    _run(step, conv_cache, conv_src, out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run(step, conv_cache, conv_src, out)

    conv_src.copy_(staged_tree([INTERLEAVED_CHAINS]).conv_src)
    conv_cache.copy_(step.conv_cache)
    graph.replay()

    eager_out, eager_cache = _tree_conv(step, [INTERLEAVED_CHAINS])
    assert differing(out, eager_out) == 0
    assert differing(conv_cache, eager_cache) == 0
