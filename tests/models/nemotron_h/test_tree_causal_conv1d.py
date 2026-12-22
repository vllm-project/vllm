# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The tree causal conv update against `causal_conv1d_update`: node `i` gets
the last row of the chain on its root path from the same conv line, and the
line is left as that kernel leaves it after the same rows."""

from dataclasses import dataclass

import pytest
import torch

from tests.models.nemotron_h.utils import (
    CHAIN,
    CONV_HISTORY,
    DEVICE,
    HAS_TREE_KERNELS,
    HF_CONFIG,
    INTERLEAVED_CHAINS,
    LARGEST_TREE,
    OTHER_SIZE_TREES,
    SKIP_REASON,
    STAR,
    assert_within_bf16_rounding,
    differing,
    prepared_tree,
    root_path,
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

DTYPE = torch.bfloat16
# The Mamba2 layer of Nemotron-H, from the defaults of its config. Its conv has
# `CONV_HISTORY + 1` taps.
INTERMEDIATE = HF_CONFIG.mamba_num_heads * HF_CONFIG.mamba_head_dim
CONV_DIM = INTERMEDIATE + 2 * HF_CONFIG.n_groups * HF_CONFIG.ssm_state_size
NUM_HEADS = HF_CONFIG.mamba_num_heads


@dataclass
class Step:
    """Inputs of one decode step of `num_reqs` requests of `num_nodes` rows,
    for a conv of `conv_history + 1` taps."""

    num_nodes: int
    conv_history: int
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
    num_nodes: int,
    num_accepted_tokens: list[int],
    dim_first: bool = False,
    conv_history: int = CONV_HISTORY,
) -> Step:
    """Random inputs of a step; request `b` owns conv line `b + 1`."""
    torch.manual_seed(0)
    num_reqs = len(num_accepted_tokens)
    # As in `MambaMixer2`, the conv input is a slice of the projected states.
    projected = _randn(num_reqs * num_nodes, INTERMEDIATE + CONV_DIM + NUM_HEADS)
    # A conv line holds the last `conv_history` tokens and the drafts of a step.
    state_len = conv_history + num_nodes - 1
    line_shape = (CONV_DIM, state_len) if dim_first else (state_len, CONV_DIM)
    return Step(
        num_nodes=num_nodes,
        conv_history=conv_history,
        x=projected[:, INTERMEDIATE : INTERMEDIATE + CONV_DIM],
        # Block 0 is the null block.
        conv_cache=_randn(1 + num_reqs, *line_shape),
        weight=_randn(CONV_DIM, conv_history + 1),
        bias=_randn(CONV_DIM),
        # Only the first of the state slots of a request holds its conv line.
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
    _run(step, conv_cache, prepared_tree(parents, step.conv_history).conv_src, out)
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
    for node in range(step.num_nodes):
        expected = _chain_conv(step, req, root_path(parent, node))[0][-1]
        assert_within_bf16_rounding(out[req * step.num_nodes + node], expected, 1e-3)


def _assert_rows_and_line_match_chain(step: Step, parent: tuple[int, ...]) -> None:
    """Every node of the one request has the row of the chain on its root
    path, and the line is what `causal_conv1d_update` leaves after the same
    rows as a chain, whatever the tree. No other line changes."""
    out, conv_cache = _tree_conv(step, [parent])
    _assert_rows_match_chain(out, step, 0, parent)
    _, chain_cache = _chain_conv(step, 0, list(range(step.num_nodes)))
    assert differing(conv_cache, chain_cache) == 0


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
        pytest.param(INTERLEAVED_CHAINS, len(INTERLEAVED_CHAINS), id="window_last"),
    ],
)
def test_rows_and_line_match_chain(
    parent: tuple[int, ...], num_accepted_tokens: int, dim_first: bool
):
    """Trees of 8 nodes in both conv state layouts: every node has the row of
    the chain on its root path, and the line holds c_1, c_2 and the raw rows
    in node order, whatever the tree: what `causal_conv1d_update` leaves after
    the same 8 rows. No other line changes."""
    step = _make_step(len(parent), [num_accepted_tokens], dim_first)
    _assert_rows_and_line_match_chain(step, parent)


@pytest.mark.parametrize(
    ("parent", "conv_history"),
    [
        *(
            pytest.param(tree, CONV_HISTORY, id=name)
            for name, tree in OTHER_SIZE_TREES.items()
        ),
        pytest.param(LARGEST_TREE, CONV_HISTORY, id="31_nodes-largest"),
        # A conv of 2 taps: a window is the row of the parent and the node's
        # own, and no column of the line outlives a step.
        pytest.param(INTERLEAVED_CHAINS, 1, id="conv_history_1"),
    ],
)
def test_rows_and_line_match_chain_at_other_sizes(
    parent: tuple[int, ...], conv_history: int
):
    """The kernel takes the number of nodes and the conv history from
    `conv_src`: trees of 5, 12 and 31 nodes, and a conv of 2 taps."""
    step = _make_step(len(parent), [3], conv_history=conv_history)
    _assert_rows_and_line_match_chain(step, parent)


@pytest.mark.parametrize("held", [float("nan"), 7.0], ids=["nan", "7"])
def test_null_line_gets_zero_rows(held: float):
    """A request whose conv line is the null block has no window. The kernel
    stores zeros to its rows of `out`, whatever they held, writes no line and
    processes the other requests. `causal_conv1d_update` skips such a request
    and works in place: there its rows keep their input."""
    num_nodes = len(CHAIN)
    step = _make_step(num_nodes, [3, 3])
    step.conv_state_indices[0] = NULL_BLOCK_ID
    out = torch.full(step.x.shape, held, dtype=DTYPE, device=DEVICE)
    out, conv_cache = _tree_conv(step, [CHAIN, CHAIN], out)
    assert differing(out[:num_nodes], torch.zeros_like(out[:num_nodes])) == 0
    assert differing(conv_cache[NULL_BLOCK_ID], step.conv_cache[NULL_BLOCK_ID]) == 0
    _assert_rows_match_chain(out, step, 1, CHAIN)


def test_line_without_request_is_refused():
    """The kernel launches one grid row per row of `conv_state_indices` and
    takes the number of requests from `conv_src`. A line without a request
    would index the step tables and `out` behind their ends: the call is
    refused before the launch."""
    num_nodes = len(CHAIN)
    step = _make_step(num_nodes, [3])
    # One more row of lines than requests, as a padded table would have.
    step.conv_state_indices = _int32([[1] * num_nodes, [NULL_BLOCK_ID] * num_nodes])
    out = torch.empty(step.x.shape, dtype=DTYPE, device=DEVICE)
    conv_src = prepared_tree([CHAIN], step.conv_history).conv_src
    with pytest.raises(ValueError, match="one line per request"):
        _run(step, step.conv_cache.clone(), conv_src, out)


def test_cuda_graph_replay_reads_the_conv_src_of_the_step():
    """A decode graph is captured once and replayed on every tree: the replay
    must read `conv_src` as it is then, and give what an eager call on that
    `conv_src` gives."""
    step = _make_step(len(CHAIN), [3])
    conv_cache = step.conv_cache.clone()
    conv_src = prepared_tree([CHAIN]).conv_src
    out = torch.empty(step.x.shape, dtype=DTYPE, device=DEVICE)
    # The first call compiles the kernel.
    _run(step, conv_cache, conv_src, out)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run(step, conv_cache, conv_src, out)

    conv_src.copy_(prepared_tree([INTERLEAVED_CHAINS]).conv_src)
    conv_cache.copy_(step.conv_cache)
    graph.replay()

    eager_out, eager_cache = _tree_conv(step, [INTERLEAVED_CHAINS])
    assert differing(out, eager_out) == 0
    assert differing(conv_cache, eager_cache) == 0
