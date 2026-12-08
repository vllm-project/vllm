# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""q38 round 19: causal conv1d update for tree speculative decoding (verify of a static
draft tree).

Per-node column layout (src_r19/TREE_INTERFACE.md): a spec-decode request has state
slots `state_indices[n, 0..V-1]`; slot column i holds the conv window ending at node /
token i (its last width - 1 inputs) at token offset 0, and the source window of a step
is column num_accepted_tokens - 1, offset 0. While a tree is configured EVERY
spec-decode step must use this layout (a step without drafts too), because the chain
layout of `causal_conv1d_update` (all windows in column 0, read at offset
num_accepted_tokens - 1) cannot read what a tree step leaves behind; `tree_conv_parents`
picks the topology for a step.

A request whose rows are all V nodes of the static tree (depth-first pre-order, node 0 =
root, parent < child) is convolved along the tree: node t at depth d takes x(d - width +
1 .. d) along its root path (x of the ancestor at each depth >= 0, the source window for
negative depths) and writes its window [x(d - width + 2), .., x(d)] to column t. A
request with fewer rows is a chain (row t follows row t - 1). Per node the arithmetic is
exactly that of `causal_conv1d_update`'s spec-decoding path (fp32 accumulator from the
bias, bf16 tap products added in tap order, then SiLU), so node t's output and window
are bit-identical to that kernel run as a chain over t's root path. The output
overwrites `x` in place.

Dynamic trees (round 19 lever 2; `parents=None` with `tree_parent`): the topology of
each request is read at run time from row n of the parent tensor (n = the request's
position in the batch; root -1, parent < child, any topological order). Node t continues
its parent's window, selected exactly among the windows of the nodes before t, which
holds the inputs of t's ancestors at depths depth(t) - width + 1 .. depth(t) - 1
(source-window entries for negative depths); same column layout, source-window and chain
rules as above, and the same arithmetic, so the results are bit-identical to the static
kernel on the same topology. (Reading the taps from the ancestor table anc[n, t, depth -
3 .. depth - 1] instead gives the same bits but costs a dependent load round trip: 3.7
vs 2.5 us per layer at V = 8, B = 1.)
"""

import os

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

# q38 r20: channels per program and warps of the tree launch (256 channels = 40 programs
# on this model's 10240 conv channels at B=1, latency-bound at 64 nodes); 0 warps =
# Triton's default
_BLOCK_N = int(os.environ.get("Q38_CONV_TREE_BN", "256"))
_WARPS = int(os.environ.get("Q38_CONV_TREE_WARPS", "0"))


@triton.jit(do_not_specialize_on_alignment=["num_cache_lines"])
def _causal_conv1d_update_tree_kernel(
    x_ptr,  # (num_tokens, dim): V rows per request, node order
    w_ptr,  # (dim, width)
    bias_ptr,
    conv_state_ptr,  # (num_cache_lines, dim, state_len)
    state_indices_ptr,  # (batch, num_cols): column i = slot of node i's window
    num_accepted_tokens_ptr,  # (batch,): source window = column num_accepted_tokens - 1
    query_start_loc_ptr,  # (batch + 1,)
    o_ptr,  # (num_tokens, dim), may alias x_ptr
    dim: tl.constexpr,
    num_cache_lines,
    num_cols,
    stride_x_token: tl.int64,
    stride_x_dim: tl.constexpr,
    stride_w_dim: tl.constexpr,
    stride_w_width: tl.constexpr,
    stride_conv_state_seq: tl.constexpr,
    stride_conv_state_dim: tl.constexpr,
    stride_conv_state_tok: tl.constexpr,
    stride_state_indices: tl.constexpr,
    stride_o_token: tl.int64,
    stride_o_dim: tl.constexpr,
    null_block_id: tl.constexpr,
    # parent node per node (root -1), depth-first pre-order; None = dynamic tree (below)
    PARENTS: tl.constexpr,
    NUM_NODES: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    KERNEL_WIDTH: tl.constexpr,
    SILU_ACTIVATION: tl.constexpr,
    HAS_NULL_BLOCK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    launch_pdl: tl.constexpr,
    # dynamic tree: (rows, NUM_NODES) int32 parent of each node; row = request in the
    # batch
    tree_parent_ptr=None,
    stride_parent_row=None,
):
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    idx_seq = tl.program_id(0)
    idx_feats = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_w = idx_feats < dim
    p_row = state_indices_ptr + idx_seq * stride_state_indices
    # padded (CUDA-graph) requests: column 0 is the null block, as in
    # causal_conv1d_update
    if HAS_NULL_BLOCK:  # noqa: SIM102
        if tl.load(p_row).to(tl.int64) == null_block_id:
            if launch_pdl:
                tl.extra.cuda.gdc_launch_dependents()
            return
    query_start_index = tl.load(query_start_loc_ptr + idx_seq).to(tl.int64)
    num_tokens = (
        tl.load(query_start_loc_ptr + idx_seq + 1).to(tl.int64) - query_start_index
    )
    if num_tokens <= 0:
        if launch_pdl:
            tl.extra.cuda.gdc_launch_dependents()
        return

    # source window: the width - 1 inputs before the root, column num_accepted_tokens -
    # 1 at offset 0
    accepted = tl.load(num_accepted_tokens_ptr + idx_seq).to(tl.int64)
    has_src = (accepted > 0) & (accepted <= num_cols)
    src_coord = tl.load(p_row + accepted - 1, mask=has_src, other=0).to(tl.int64)
    src_ok = has_src & (src_coord < num_cache_lines)
    p_src = (
        conv_state_ptr
        + src_coord * stride_conv_state_seq
        + idx_feats * stride_conv_state_dim
    )
    src_win = ()
    for j in tl.static_range(KERNEL_WIDTH - 1):
        src_win = src_win + (
            tl.load(p_src + j * stride_conv_state_tok, mask=mask_w & src_ok, other=0.0),
        )
    # every node's input (rows are overwritten in place below)
    xs = ()
    for t in tl.static_range(NUM_NODES):
        p_x = (
            x_ptr + (query_start_index + t) * stride_x_token + idx_feats * stride_x_dim
        )
        xs = xs + (tl.load(p_x, mask=mask_w & (t < num_tokens), other=0.0),)
    # weights / bias as in causal_conv1d_update
    w_base = w_ptr + idx_feats * stride_w_dim
    ws = ()
    for j in tl.static_range(KERNEL_WIDTH):
        ws = ws + (tl.load(w_base + j * stride_w_width, mask_w, other=0.0),)
    if HAS_BIAS:
        acc_preload = tl.load(bias_ptr + idx_feats, mask=mask_w, other=0.0).to(
            tl.float32
        )
    else:
        acc_preload = tl.zeros((BLOCK_N,), dtype=tl.float32)
    if PARENTS is None:
        # dynamic tree: row idx_seq of tree_parent = this request's parent per node,
        # loaded before any store (node 1's parent is the root). A request with fewer
        # rows is a chain (parent t - 1), as in the static mode.
        rt_full = num_tokens == NUM_NODES
        p_par = tree_parent_ptr + idx_seq * stride_parent_row
        rt_pars = ()  # rt_pars[t - 2] = parent of node t >= 2
        for t in tl.static_range(2, NUM_NODES):
            rt_pars = rt_pars + (tl.load(p_par + t, mask=rt_full, other=t - 1),)
    # every load above happens before any store below: the source column may be one of
    # the nodes' columns, and the outputs overwrite the input rows
    tl.debug_barrier()
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()

    # wins[(KERNEL_WIDTH - 1) * i + j] = entry j of node i's window (the last
    # KERNEL_WIDTH - 1 inputs ending at node i)
    wins = ()
    full = (
        num_tokens == NUM_NODES
    )  # tree topology only for a request with all its nodes; fewer rows = a chain
    for t in tl.static_range(NUM_NODES):
        live = t < num_tokens
        if PARENTS is None:
            if t == 0:
                prev = src_win
            elif t == 1:
                prev = wins[0 : KERNEL_WIDTH - 1]
            else:
                # the parent's window, exact selects among the windows of nodes 0 .. t -
                # 2 (default: node t - 1)
                prev = ()
                for j in tl.static_range(KERNEL_WIDTH - 1):
                    tap = wins[(KERNEL_WIDTH - 1) * (t - 1) + j]
                    for i in tl.static_range(t - 1):
                        tap = tl.where(
                            rt_pars[t - 2] == i, wins[(KERNEL_WIDTH - 1) * i + j], tap
                        )
                    prev = prev + (tap,)
        elif PARENTS[t] < 0:
            prev = src_win
        elif PARENTS[t] == t - 1:
            prev = wins[(KERNEL_WIDTH - 1) * (t - 1) : (KERNEL_WIDTH - 1) * t]
        else:
            prev = ()
            for j in tl.static_range(KERNEL_WIDTH - 1):
                prev = prev + (
                    tl.where(
                        full,
                        wins[(KERNEL_WIDTH - 1) * PARENTS[t] + j],
                        wins[(KERNEL_WIDTH - 1) * (t - 1) + j],
                    ),
                )
        acc = acc_preload
        for j in tl.static_range(KERNEL_WIDTH - 1):
            acc += prev[j] * ws[j]
        acc += xs[t] * ws[KERNEL_WIDTH - 1]
        if SILU_ACTIVATION:
            acc = acc / (1 + tl.exp(-acc))
        tl.store(
            o_ptr + (query_start_index + t) * stride_o_token + idx_feats * stride_o_dim,
            acc,
            mask=mask_w & live,
        )
        win = prev[1:] + (xs[t],)
        wins = wins + win
        dst = tl.load(p_row + t, mask=live, other=null_block_id).to(tl.int64)
        p_dst = (
            conv_state_ptr
            + dst * stride_conv_state_seq
            + idx_feats * stride_conv_state_dim
        )
        st_mask = mask_w & live & (dst != null_block_id) & (dst < num_cache_lines)
        for j in tl.static_range(KERNEL_WIDTH - 1):
            tl.store(p_dst + j * stride_conv_state_tok, win[j], mask=st_mask)


def causal_conv1d_update_tree(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    activation: bool | str | None,
    state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    query_start_loc: torch.Tensor,
    parents: tuple | None,
    null_block_id: int | None = NULL_BLOCK_ID,
    out: torch.Tensor | None = None,
    tree_parent: torch.Tensor | None = None,
    tree_anc: torch.Tensor | None = None,
    tree_depth: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-node column-layout counterpart of `causal_conv1d_update(x, conv_state,
    weight, bias, activation, conv_state_indices=state_indices[:, 0],
    num_accepted_tokens, query_start_loc, max_query_len=V)`.

    x: (num_tokens, dim), up to V = state_indices.size(1) rows per request (varlen via
    query_start_loc); a request
        with exactly V rows is the tree in node order, a request with fewer rows is a
        chain.
    conv_state: (num_cache_lines, dim, state_len) with state_len >= width - 1 (the
    kernel view, as for
        causal_conv1d_update).
    state_indices: (batch, V): column i = slot of the window ending at node / token i
    (offset 0); requests whose
        column 0 is null_block_id are skipped (CUDA-graph padding).
    num_accepted_tokens: (batch,): the source window is column num_accepted_tokens - 1
    at offset 0.
    parents: parent node per node, depth-first pre-order (parents[0] = -1, parent <
    child); a chain
        (-1, 0, 1, ..) for a step outside a tree verify (see tree_conv_parents). None =
        a dynamic tree:
    tree_parent (dynamic trees, only with parents=None): int32 (rows, V), row n = the
    parent of each node of request
        n of this call (its position in the batch; TreeTopology.parent: root -1, parent
        < child, any topological order), read at run time; rows of skipped requests are
        not read.
    tree_anc / tree_depth (q38 r20, dynamic trees): the same requests' TreeTopology.anc
    (int32 [rows, V, D + 1], -1
        below the node) and .depth (int32 [rows, V]); with them (Q38_CONV_TREE_ANC: auto
        = trees of more than 16 nodes, 1 = always, 0 = never) each node's window is
        gathered by its ancestors (_causal_conv1d_update_tree_anc_kernel) instead of
        select chains over the earlier nodes. Same result, bit for bit.
    Returns the output (x overwritten in place unless `out` is given).
    """
    if isinstance(activation, bool):
        activation = "silu" if activation is True else None
    elif activation is not None:
        assert activation in ["silu", "swish"]
    use_anc = False
    if parents is None:
        num_nodes = state_indices.size(1)
        rt = _tree_parent_kw(tree_parent, num_nodes, x.device)
        use_anc = (
            tree_anc is not None
            and tree_depth is not None
            and (_CONV_ANC == "1" or (_CONV_ANC == "auto" and num_nodes > 16))
        )
    else:
        if tree_parent is not None:
            raise ValueError(
                "causal_conv1d_update_tree: static parents and a run-time topology are "
                "exclusive"
            )
        parents = tuple(int(p) for p in parents)
        num_nodes = len(parents)
        if parents[0] != -1 or any(not 0 <= p < i for i, p in enumerate(parents) if i):
            raise ValueError(
                f"causal_conv1d_update_tree: parents {parents} is not a pre-order tree"
            )
        rt = {}
    assert state_indices.dim() == 2 and state_indices.size(1) == num_nodes, (
        state_indices.shape,
        num_nodes,
    )
    original_x_dtype = x.dtype
    x = x.to(conv_state.dtype)
    if out is None:
        out = x
    elif (
        out.shape != x.shape or out.dtype != original_x_dtype or out.device != x.device
    ):
        raise ValueError("`out` must have the shape, dtype and device of `x`")
    batch = state_indices.size(0)
    dim = x.size(1)
    _, width = weight.shape
    num_cache_lines, _, state_len = conv_state.size()
    assert (
        state_len >= width - 1 and conv_state.size(1) == dim and weight.size(0) == dim
    )
    assert num_accepted_tokens.numel() >= batch and query_start_loc.numel() >= batch + 1
    stride_x_token, stride_x_dim = x.stride()
    stride_o_token, stride_o_dim = out.stride()
    stride_w_dim, stride_w_width = weight.stride()
    stride_cs_seq, stride_cs_dim, stride_cs_tok = conv_state.stride()
    block_n = _BLOCK_N
    if use_anc:
        assert (
            tree_anc.dtype == tree_depth.dtype == torch.int32
            and tree_anc.size(1) == num_nodes
        )
        assert tree_anc.stride(2) == 1 and tree_depth.stride(1) == 1
        np_ = triton.next_power_of_2(num_nodes)
        block_n = min(block_n, max(16, 4096 // np_))
        _causal_conv1d_update_tree_anc_kernel[(batch, triton.cdiv(dim, block_n))](
            x,
            weight,
            bias,
            conv_state,
            state_indices,
            num_accepted_tokens,
            query_start_loc,
            out,
            tree_anc,
            tree_depth,
            dim,
            num_cache_lines,
            num_nodes,
            stride_x_token,
            stride_x_dim,
            stride_w_dim,
            stride_w_width,
            stride_cs_seq,
            stride_cs_dim,
            stride_cs_tok,
            state_indices.stride(0),
            stride_o_token,
            stride_o_dim,
            tree_anc.stride(0),
            tree_anc.stride(1),
            tree_depth.stride(0),
            null_block_id if null_block_id is not None else -1,
            NUM_NODES=num_nodes,
            NP=np_,
            HAS_BIAS=bias is not None,
            KERNEL_WIDTH=width,
            SILU_ACTIVATION=activation in ["silu", "swish"],
            HAS_NULL_BLOCK=null_block_id is not None,
            BLOCK_N=block_n,
            launch_pdl=current_platform.is_arch_support_pdl(),
            num_warps=4 if np_ * block_n <= 2048 else 8,
        )
        return out.to(original_x_dtype)
    _causal_conv1d_update_tree_kernel[(batch, triton.cdiv(dim, block_n))](
        x,
        weight,
        bias,
        conv_state,
        state_indices,
        num_accepted_tokens,
        query_start_loc,
        out,
        dim,
        num_cache_lines,
        num_nodes,
        stride_x_token,
        stride_x_dim,
        stride_w_dim,
        stride_w_width,
        stride_cs_seq,
        stride_cs_dim,
        stride_cs_tok,
        state_indices.stride(0),
        stride_o_token,
        stride_o_dim,
        null_block_id if null_block_id is not None else -1,
        PARENTS=parents,
        NUM_NODES=num_nodes,
        HAS_BIAS=bias is not None,
        KERNEL_WIDTH=width,
        SILU_ACTIVATION=activation in ["silu", "swish"],
        HAS_NULL_BLOCK=null_block_id is not None,
        BLOCK_N=block_n,
        launch_pdl=current_platform.is_arch_support_pdl(),
        **rt,
        **({"num_warps": _WARPS} if _WARPS else {}),
    )
    return out.to(original_x_dtype)


def _tree_parent_kw(tree_parent, num_nodes: int, device) -> dict:
    """Kernel arguments of the dynamic-tree mode (validated run-time parent tensor)."""
    if tree_parent is None:
        raise ValueError(
            "causal_conv1d_update_tree: parents=None (dynamic tree) needs tree_parent"
        )
    if (
        tree_parent.dim() != 2
        or tree_parent.size(1) != num_nodes
        or tree_parent.dtype != torch.int32
        or tree_parent.stride(1) != 1
        or tree_parent.device != device
    ):
        raise ValueError(
            f"causal_conv1d_update_tree: tree_parent must be int32 [rows, {num_nodes}] "
            "with unit column "
            f"stride on {device}; got {tree_parent.dtype} {tuple(tree_parent.shape)} "
            "stride "
            f"{tree_parent.stride()} on {tree_parent.device}"
        )
    return dict(tree_parent_ptr=tree_parent, stride_parent_row=tree_parent.stride(0))


def tree_dynamic_topology(num_cols: int, verify_tree, topology):
    """q38 r19 dynamic trees: the verify batch's per-row topology
    (`spec_decode.tree.batch_topology()`, a TreeTopology whose row b is the request at
    position b of the batch) when `verify_tree` (`verify_tree()`) is a DynamicTreeSpec;
    None otherwise (no tree verify, or a static tree: tree_conv_parents and the
    constexpr parents).
    """
    if verify_tree is None or not getattr(verify_tree, "is_dynamic", False):
        return None
    if topology is None:
        raise ValueError(
            "dynamic tree verify without a batch topology "
            "(spec_decode.tree.set_batch_topology)"
        )
    if verify_tree.num_nodes != num_cols or topology.num_nodes != num_cols:
        raise ValueError(
            f"dynamic tree verify with {verify_tree.num_nodes} nodes (topology "
            f"{topology.num_nodes}) "
            f"but {num_cols} state columns"
        )
    return topology


def tree_conv_parents(num_cols: int, active_tree, verify_tree) -> tuple | None:
    """The conv layout / topology of a spec-decode step (q38 r19), from the engine's
    configured tree (`spec_decode.tree.active_tree()`) and the tree of the current
    verify forward (`verify_tree()`):
    - no tree configured: None = the chain layout of causal_conv1d_update (unchanged);
    - inside a tree verify: the tree's parents (requests with all V rows run as the
    tree, others as chains);
    - any other spec-decode step while a tree is configured (e.g. a step without
    drafts): a chain over the num_cols
      state columns, still in the per-node column layout, so it reads what the previous
      tree step wrote.
    A dynamic tree verify has no static parents: callers take tree_dynamic_topology()
    first (an error here).
    """
    if active_tree is None:
        return None
    if verify_tree is not None:
        if getattr(verify_tree, "is_dynamic", False):
            raise ValueError(
                "tree_conv_parents: a dynamic tree verify runs on the batch topology "
                "(tree_dynamic_topology), not on static parents"
            )
        if verify_tree.num_nodes != num_cols:
            raise ValueError(
                f"tree verify with {verify_tree.num_nodes} nodes but {num_cols} state "
                "columns"
            )
        return tuple(int(p) for p in verify_tree.parent)
    return tuple(range(-1, num_cols - 1))


# q38 r20 (2026-11-24): the dynamic-tree mode on the tree's ancestor tables. Every
# node's input row is loaded once ([nodes, channels] tile); the window of node t (the
# KERNEL_WIDTH inputs ending at t along its root path; above the root, the source
# window) is gathered from that tile by t's ancestors at depths depth(t) - KERNEL_WIDTH
# + 1 .. depth(t), instead of select chains over all earlier nodes (about 3 V^2 / 2
# selects: a 64-node dynamic tree takes many minutes to compile). Products and sums in
# the order of _causal_conv1d_update_tree_kernel (bit-identical).
_CONV_ANC = os.environ.get("Q38_CONV_TREE_ANC", "auto")


@triton.jit(do_not_specialize_on_alignment=["num_cache_lines"])
def _causal_conv1d_update_tree_anc_kernel(
    x_ptr,
    w_ptr,
    bias_ptr,
    conv_state_ptr,
    state_indices_ptr,
    num_accepted_tokens_ptr,
    query_start_loc_ptr,
    o_ptr,
    # (rows, NUM_NODES, depth + 1) int32: ancestor of each node at each depth, -1 below
    # the node
    anc_ptr,
    dep_ptr,  # (rows, NUM_NODES) int32 node depths
    dim: tl.constexpr,
    num_cache_lines,
    num_cols,
    stride_x_token: tl.int64,
    stride_x_dim: tl.constexpr,
    stride_w_dim: tl.constexpr,
    stride_w_width: tl.constexpr,
    stride_conv_state_seq: tl.constexpr,
    stride_conv_state_dim: tl.constexpr,
    stride_conv_state_tok: tl.constexpr,
    stride_state_indices: tl.constexpr,
    stride_o_token: tl.int64,
    stride_o_dim: tl.constexpr,
    stride_anc_row,
    stride_anc_node,
    stride_dep_row,
    null_block_id: tl.constexpr,
    NUM_NODES: tl.constexpr,
    NP: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    KERNEL_WIDTH: tl.constexpr,
    SILU_ACTIVATION: tl.constexpr,
    HAS_NULL_BLOCK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    idx_seq = tl.program_id(0)
    idx_feats = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_w = idx_feats < dim
    p_row = state_indices_ptr + idx_seq * stride_state_indices
    if HAS_NULL_BLOCK:  # noqa: SIM102
        if tl.load(p_row).to(tl.int64) == null_block_id:
            if launch_pdl:
                tl.extra.cuda.gdc_launch_dependents()
            return
    query_start_index = tl.load(query_start_loc_ptr + idx_seq).to(tl.int64)
    num_tokens = (
        tl.load(query_start_loc_ptr + idx_seq + 1).to(tl.int64) - query_start_index
    )
    if num_tokens <= 0:
        if launch_pdl:
            tl.extra.cuda.gdc_launch_dependents()
        return
    accepted = tl.load(num_accepted_tokens_ptr + idx_seq).to(tl.int64)
    has_src = (accepted > 0) & (accepted <= num_cols)
    src_coord = tl.load(p_row + accepted - 1, mask=has_src, other=0).to(tl.int64)
    src_ok = has_src & (src_coord < num_cache_lines)
    p_src = (
        conv_state_ptr
        + src_coord * stride_conv_state_seq
        + idx_feats * stride_conv_state_dim
    )
    src_win = ()
    for j in tl.static_range(KERNEL_WIDTH - 1):
        src_win = src_win + (
            tl.load(p_src + j * stride_conv_state_tok, mask=mask_w & src_ok, other=0.0),
        )
    t = tl.arange(0, NP)
    live = t < num_tokens
    full = (
        num_tokens == NUM_NODES
    )  # tree topology only for a request with all its nodes; fewer rows = a chain
    dep = tl.load(dep_ptr + idx_seq * stride_dep_row + t, mask=live & full, other=0)
    dep = tl.where(full, dep, t)
    xt = tl.load(
        x_ptr
        + (query_start_index + t[:, None]) * stride_x_token
        + idx_feats[None, :] * stride_x_dim,
        mask=live[:, None] & mask_w[None, :],
        other=0.0,
    )
    # inputs at path positions depth - KERNEL_WIDTH + 1 + j: ancestor rows, the source
    # window above the root
    ins = ()
    for j in tl.static_range(KERNEL_WIDTH):
        pos = dep - (KERNEL_WIDTH - 1) + j
        a = tl.load(
            anc_ptr
            + idx_seq * stride_anc_row
            + t * stride_anc_node
            + tl.maximum(pos, 0),
            mask=live & full & (pos >= 0),
            other=0,
        )
        a = tl.where(full, a, tl.maximum(pos, 0))
        a = tl.where((a < 0) | (a >= NUM_NODES), 0, a)
        xin = tl.gather(xt, tl.broadcast_to(a[:, None], (NP, BLOCK_N)), axis=0)
        for q in tl.static_range(1, KERNEL_WIDTH):
            xin = tl.where(
                (pos == -q)[:, None], src_win[KERNEL_WIDTH - 1 - q][None, :], xin
            )
        ins = ins + (xin,)
    # every load above happens before any store below: the outputs may overwrite the
    # input rows
    tl.debug_barrier()
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    if HAS_BIAS:
        acc = (
            tl.zeros((NP, BLOCK_N), dtype=tl.float32)
            + tl.load(bias_ptr + idx_feats, mask=mask_w, other=0.0).to(tl.float32)[
                None, :
            ]
        )
    else:
        acc = tl.zeros((NP, BLOCK_N), dtype=tl.float32)
    w_base = w_ptr + idx_feats * stride_w_dim
    for j in tl.static_range(KERNEL_WIDTH):
        acc += ins[j] * tl.load(w_base + j * stride_w_width, mask_w, other=0.0)[None, :]
    if SILU_ACTIVATION:
        acc = acc / (1 + tl.exp(-acc))
    tl.store(
        o_ptr
        + (query_start_index + t[:, None]) * stride_o_token
        + idx_feats[None, :] * stride_o_dim,
        acc,
        mask=live[:, None] & mask_w[None, :],
    )
    dst = tl.load(p_row + t, mask=live, other=null_block_id).to(tl.int64)
    st_mask = (live & (dst != null_block_id) & (dst < num_cache_lines))[
        :, None
    ] & mask_w[None, :]
    p_dst = (
        conv_state_ptr
        + dst[:, None] * stride_conv_state_seq
        + idx_feats[None, :] * stride_conv_state_dim
    )
    for j in tl.static_range(KERNEL_WIDTH - 1):
        tl.store(p_dst + j * stride_conv_state_tok, ins[j + 1], mask=st_mask)
