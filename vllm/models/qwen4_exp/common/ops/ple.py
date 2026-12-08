# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused Qwen4Exp PLE kernels.

N-gram IDs hash each suffix with
`offset[h] + (xor_i(token[t-i] * multiplier[i]) % size[h])`. The gate computes
`d = dot(RMSNorm(key), RMSNorm(query)) / sqrt(H)` and
`g = sigmoid(sign(d) * sqrt(max(abs(d), 1e-6)))`. Short convolution adds
`silu(sum_k weight[k] * history[t + k * dilation])` to the gated output and
updates its persistent history.
"""

import functools
from typing import Literal

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID


# N-gram ID generation
@triton.jit(do_not_specialize=["num_tokens", "num_reqs", "binary_search_iters"])
def _ple_ngram_ids_kernel(
    input_ids_ptr,
    qsl_ptr,
    ctx_ptr,
    multipliers_ptr,
    sizes_ptr,
    offsets_ptr,
    out_ptr,
    tree_depth_ptr,  # [TREE_V] node depths (TREE only); [rows, TREE_V] if TREE_ROWS
    # [TREE_V, TREE_ANC_STRIDE] ancestor of a node at each depth (TREE only)
    tree_anc_ptr,
    num_tokens,
    num_reqs,
    eos_token_id,
    binary_search_iters,
    NGRAM_CONTEXT_LEN: tl.constexpr,
    HEADS_PER_NGRAM: tl.constexpr,
    BLOCK_T: tl.constexpr,
    TREE: tl.constexpr,
    TREE_V: tl.constexpr,
    TREE_ANC_STRIDE: tl.constexpr,
    TREE_ROWS: tl.constexpr,  # run-time topology: one table row per request
    TREE_DEPTH_RS: tl.constexpr,  # TREE_ROWS: row strides of the depth / ancestor table
    TREE_ANC_RS: tl.constexpr,
    TREE_MAX_DEPTH: tl.constexpr,  # TREE_ROWS: depths clamped to [0, TREE_MAX_DEPTH]
    launch_pdl: tl.constexpr,
):
    NGRAM_HEADS: tl.constexpr = NGRAM_CONTEXT_LEN * HEADS_PER_NGRAM
    BLOCK_H: tl.constexpr = triton.next_power_of_2(NGRAM_HEADS)
    pid = tl.program_id(0)
    token_offsets = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    token_mask = token_offsets < num_tokens

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    # A flattened token offset does not identify its request when query chunks
    # have different lengths. Binary-search the request boundaries instead.
    p_lo = tl.full([BLOCK_T], 1, tl.int32)
    p_hi = tl.full([BLOCK_T], num_reqs + 1, tl.int32)
    for _ in range(binary_search_iters):
        mid = (p_lo + p_hi) // 2
        qmid = tl.load(qsl_ptr + mid, mask=token_mask & (mid <= num_reqs), other=0)
        pred = qmid <= token_offsets
        p_lo = tl.where(pred, mid + 1, p_lo)
        p_hi = tl.where(pred, p_hi, mid)
    req = tl.minimum(p_lo - 1, num_reqs - 1).to(tl.int64)
    request_start = tl.load(qsl_ptr + req, mask=token_mask, other=0)
    chunk_pos = token_offsets - request_start
    if TREE:
        # Tree verify: a request with exactly TREE_V rows holds the tree's nodes
        # in order (the static tree's, or with TREE_ROWS its own run-time
        # topology's). Node i sits at depth(i) on its root path, and its
        # predecessor at distance s is its ancestor at depth(i) - s, or the
        # context before the root when s > depth(i).
        request_end = tl.load(qsl_ptr + req + 1, mask=token_mask, other=0)
        is_tree = token_mask & ((request_end - request_start) == TREE_V)
        node = tl.where(is_tree, chunk_pos, 0)
        if TREE_ROWS:
            # Dynamic tree: request req reads row req of the topology tables.
            # Clamping keeps the reads of a malformed row in bounds.
            tree_row = tl.where(is_tree, req, 0)
            node_depth = tl.load(
                tree_depth_ptr + tree_row * TREE_DEPTH_RS + node,
                mask=is_tree,
                other=0,
            )
            node_depth = tl.minimum(tl.maximum(node_depth, 0), TREE_MAX_DEPTH)
            node_anc_ptr = (
                tree_anc_ptr + tree_row * TREE_ANC_RS + node * TREE_ANC_STRIDE
            )
        else:
            node_depth = tl.load(tree_depth_ptr + node, mask=is_tree, other=0)
        chunk_pos = tl.where(is_tree, node_depth, chunk_pos)

    # Initialize every head with the current-token term.
    current_token = tl.load(input_ids_ptr + token_offsets, mask=token_mask, other=0).to(
        tl.int64
    )
    current_multiplier = tl.load(multipliers_ptr)
    mixed = current_token[:, None] * current_multiplier

    g = tl.arange(0, BLOCK_H)
    head_mask = g < NGRAM_HEADS
    ngram_order = g // HEADS_PER_NGRAM + 2

    # Walk predecessors from newest to oldest. At chunk boundaries they come
    # from ngram_context; otherwise they come from this step's input_ids.
    crossed = tl.zeros([BLOCK_T], tl.int1)
    for shift in tl.static_range(1, NGRAM_CONTEXT_LEN + 1):
        in_step = chunk_pos >= shift
        ctx_col = NGRAM_CONTEXT_LEN - shift + chunk_pos
        if TREE:
            if TREE_ROWS:
                ancestor = tl.load(
                    node_anc_ptr + (chunk_pos - shift),
                    mask=is_tree & in_step,
                    other=0,
                )
                ancestor = tl.minimum(tl.maximum(ancestor, 0), TREE_V - 1)
            else:
                ancestor = tl.load(
                    tree_anc_ptr + node * TREE_ANC_STRIDE + (chunk_pos - shift),
                    mask=is_tree & in_step,
                    other=0,
                )
            step_offsets = tl.where(
                is_tree, request_start + ancestor, token_offsets - shift
            )
            step_token = tl.load(
                input_ids_ptr + step_offsets,
                mask=token_mask & in_step,
                other=0,
            )
        else:
            step_token = tl.load(
                input_ids_ptr + token_offsets - shift,
                mask=token_mask & in_step,
                other=0,
            )
        context_token = tl.load(
            ctx_ptr + req * NGRAM_CONTEXT_LEN + ctx_col,
            mask=token_mask & (~in_step),
            other=0,
        )
        candidate = tl.where(in_step, step_token, context_token).to(tl.int64)
        # Older positions remain behind the first EOS boundary.
        candidate = tl.where(crossed, eos_token_id, candidate)
        crossed = crossed | (candidate == eos_token_id)
        multiplier = tl.load(multipliers_ptr + shift)
        term = candidate[:, None] * multiplier
        mixed = mixed ^ tl.where((ngram_order > shift)[None, :], term, 0)

    # Map each hash into its embedding-table partition.
    sizes = tl.load(sizes_ptr + g, mask=head_mask, other=1)[None, :]
    head_offsets = tl.load(offsets_ptr + g, mask=head_mask, other=0)[None, :]
    # Hash products may overflow int64; preserve torch.remainder semantics.
    remainders = mixed % sizes
    remainders = tl.where(remainders < 0, remainders + sizes, remainders)
    ids = remainders + head_offsets
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(
        out_ptr + token_offsets[:, None] * NGRAM_HEADS + g[None, :],
        ids,
        mask=token_mask[:, None] & head_mask[None, :],
    )


def _ple_ngram_ids(
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
    layer_multipliers: torch.Tensor,
    ngram_heads_vocab_sizes: torch.Tensor,
    ngram_heads_offsets: torch.Tensor,
    output: torch.Tensor,
    eos_token_id: int,
    heads_per_ngram: int,
    tree_depth: torch.Tensor | None = None,
    tree_ancestors: torch.Tensor | None = None,
) -> None:
    input_ids = input_ids.reshape(-1)
    num_tokens = input_ids.shape[0]
    num_reqs = query_start_loc.numel() - 1
    ctx_len = ngram_context.shape[1]
    BLOCK_T = 8
    launch_pdl = current_platform.is_arch_support_pdl()
    tree = tree_depth is not None
    # Static tree: depth [V], ancestors [V, D + 1]. Run-time topology (dynamic
    # trees): depth [rows, V], ancestors [rows, V, D + 1], row r = request r;
    # only the rows of requests with exactly V query rows are read.
    tree_rows = tree and tree_depth.dim() == 2
    tree_depth_rs = tree_anc_rs = 0
    if tree_rows:
        assert tree_ancestors is not None and tree_ancestors.dim() == 3
        assert tree_depth.dtype == torch.int32 and tree_ancestors.dtype == torch.int32
        assert tree_ancestors.shape[:2] == tree_depth.shape
        assert tree_depth.stride(1) == 1 and tree_ancestors.stride(2) == 1
        tree_v = tree_depth.shape[1]
        tree_anc_stride = tree_ancestors.stride(1)
        tree_max_depth = tree_ancestors.shape[2] - 1
        tree_depth_rs = tree_depth.stride(0)
        tree_anc_rs = tree_ancestors.stride(0)
    elif tree:
        assert tree_ancestors is not None
        assert tree_depth.dtype == torch.int32 and tree_ancestors.dtype == torch.int32
        assert tree_ancestors.is_contiguous()
        assert tree_ancestors.shape[0] == tree_depth.numel()
        tree_v = tree_depth.numel()
        tree_anc_stride = tree_ancestors.shape[1]
        tree_max_depth = tree_anc_stride - 1
    else:
        tree_v = tree_anc_stride = 1
        tree_max_depth = 0
    _ple_ngram_ids_kernel[(triton.cdiv(num_tokens, BLOCK_T),)](
        input_ids,
        query_start_loc,
        ngram_context,
        layer_multipliers,
        ngram_heads_vocab_sizes,
        ngram_heads_offsets,
        output,
        # Without a tree these are unused device-resident placeholders.
        tree_depth if tree else query_start_loc,
        tree_ancestors if tree else query_start_loc,
        num_tokens,
        num_reqs,
        eos_token_id,
        binary_search_iters=num_reqs.bit_length(),
        NGRAM_CONTEXT_LEN=ctx_len,
        HEADS_PER_NGRAM=heads_per_ngram,
        BLOCK_T=BLOCK_T,
        TREE=tree,
        TREE_V=tree_v,
        TREE_ANC_STRIDE=tree_anc_stride,
        TREE_ROWS=tree_rows,
        TREE_DEPTH_RS=tree_depth_rs,
        TREE_ANC_RS=tree_anc_rs,
        TREE_MAX_DEPTH=tree_max_depth,
        launch_pdl=launch_pdl,
        num_warps=4,
    )


def ple_ngram_ids(
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
    layer_multipliers: torch.Tensor,
    ngram_heads_vocab_sizes: torch.Tensor,
    ngram_heads_offsets: torch.Tensor,
    eos_token_id: int,
    heads_per_ngram: int,
    output: torch.Tensor | None = None,
    *,
    tree=None,
    topology=None,
) -> torch.Tensor:
    """N-gram embedding IDs for every input token.

    With ``tree`` (a static speculative tree, ``SpecTree``), every request with
    exactly ``tree.num_nodes`` query rows is a tree verify request whose rows
    are the tree's nodes in order: a node's n-gram predecessors are its
    ancestors, then the context before the root. Other requests keep the
    flattened order.

    With ``topology`` instead (dynamic trees: a ``TreeTopology`` whose row r
    is request r of this batch, e.g. ``batch_topology()``), a request with
    exactly ``topology.num_nodes`` rows takes its nodes' depths and ancestors
    from its own row; the rows of other requests are not read.
    """
    if output is None:
        output = torch.empty(
            (input_ids.numel(), ngram_context.shape[1] * heads_per_ngram),
            dtype=torch.int64,
            device=input_ids.device,
        )
    tree_depth = tree_ancestors = None
    if tree is not None:
        if topology is not None:
            raise ValueError("pass either a static tree or a run-time topology")
        if getattr(tree, "is_dynamic", False):
            raise TypeError(
                "a dynamic tree has no static tables; pass its run-time "
                "topology (topology=batch_topology())"
            )
        tables = tree.tensors(input_ids.device)
        tree_depth = tables["depth"]
        tree_ancestors = tables["ancestor_at_depth"]
    elif topology is not None:
        tree_depth = topology.depth
        tree_ancestors = topology.anc
    _ple_ngram_ids(
        input_ids,
        query_start_loc,
        ngram_context,
        layer_multipliers,
        ngram_heads_vocab_sizes,
        ngram_heads_offsets,
        output,
        eos_token_id,
        heads_per_ngram,
        tree_depth=tree_depth,
        tree_ancestors=tree_ancestors,
    )
    return output


# Gating and normalization
@triton.jit
def _ple_gate_kernel(
    key_ptr,  # [T, HC*H] with row stride key_rs
    value_ptr,  # [T, H] with row stride value_rs
    hidden_ptr,  # [T, HC*H]
    nk_ptr,  # [HC*H] norm_key weight
    nq_ptr,  # [HC*H] norm_query weight
    ncw_ptr,  # [HC*H] norm_conv weight
    gated_ptr,  # [T, HC*H] out
    normed_ptr,  # [T, HC*H] out
    key_rs,
    value_rs,
    eps,
    H: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_H: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    s = tl.program_id(1)
    lanes = tl.arange(0, BLOCK_H)
    mask = lanes < H
    offs = s * H + lanes
    dtype: tl.constexpr = key_ptr.dtype.element_ty

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    k = tl.load(key_ptr + t * key_rs + offs, mask=mask, other=0.0).to(tl.float32)
    q = tl.load(hidden_ptr + t * HC * H + offs, mask=mask, other=0.0).to(tl.float32)
    nk = tl.load(nk_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    nq = tl.load(nq_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    # Match eager materialization at each intermediate tensor boundary.
    k_n = (k * tl.rsqrt(tl.sum(k * k) / H + eps) * (1.0 + nk)).to(dtype)
    q_n = (q * tl.rsqrt(tl.sum(q * q) / H + eps) * (1.0 + nq)).to(dtype)
    products = (k_n.to(tl.float32) * q_n.to(tl.float32)).to(dtype)
    dot = tl.sum(products.to(tl.float32)).to(dtype).to(tl.float32)
    d = dot / tl.sqrt(float(H))
    d = d.to(dtype).to(tl.float32)
    sign = tl.where(d < 0, -1.0, 0.0)
    sign = tl.where(d > 0, 1.0, sign)
    magnitude = tl.sqrt(tl.maximum(tl.abs(d), 1e-6)).to(dtype)
    g = tl.sigmoid(sign * magnitude)
    g = g.to(dtype).to(tl.float32)

    v = tl.load(value_ptr + t * value_rs + lanes, mask=mask, other=0.0).to(tl.float32)
    gated = (g * v).to(dtype)
    gf = gated.to(tl.float32)
    ncw = tl.load(ncw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    normed = gf * tl.rsqrt(tl.sum(gf * gf) / H + eps) * (1.0 + ncw)

    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(gated_ptr + t * HC * H + offs, gated, mask=mask)
    tl.store(normed_ptr + t * HC * H + offs, normed, mask=mask)


def ple_gate(
    key: torch.Tensor,
    value: torch.Tensor,
    hidden: torch.Tensor,
    norm_key_w: torch.Tensor,
    norm_query_w: torch.Tensor,
    norm_conv_w: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_tokens = hidden.shape[0]
    h = value.shape[-1]
    hc = hidden.shape[-1] // h
    assert key.stride(1) == 1 and value.stride(1) == 1
    assert hidden.is_contiguous()
    if key.dtype != value.dtype or key.dtype != hidden.dtype:
        raise ValueError("key, value, and hidden must have the same dtype")
    if key.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("PLE gate supports BF16 and FP16 inputs")
    gated = torch.empty_like(hidden)
    normed = torch.empty_like(hidden)
    _ple_gate_kernel[(num_tokens, hc)](
        key,
        value,
        hidden,
        norm_key_w,
        norm_query_w,
        norm_conv_w,
        gated,
        normed,
        key.stride(0),
        value.stride(0),
        eps,
        H=h,
        HC=hc,
        BLOCK_H=triton.next_power_of_2(h),
        num_warps=4,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )
    return gated, normed


# Dilated short convolution
@triton.jit(do_not_specialize=["num_reqs", "bs_iters", "has_token_map"])
def _ple_conv_kernel(
    x_ptr,
    state_ptr,
    w_ptr,
    residual_ptr,
    outer_residual_ptr,
    state_idx_ptr,
    qsl_ptr,
    num_acc_ptr,
    has_init_ptr,
    token_idx_ptr,
    has_token_map,
    num_reqs,
    bs_iters,
    state_idx_stride,
    state_bs,
    state_ws,
    state_cs,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STATE_LEN: tl.constexpr,
    DILATION: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    MODE: tl.constexpr,
    HAS_INIT: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
    FUSE_RESIDUAL: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    t = tl.program_id(0)
    pid_c = tl.program_id(1)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    # Mode-specific launches use logical row indices. Mixed batches map them
    # back to the original token order without gathering inputs or residuals.
    output_t = tl.load(token_idx_ptr + t, mask=has_token_map, other=t).to(tl.int64)

    if MODE == "decode":
        r = t
        q_start = t
        j = tl.full([], 0, tl.int32)
        slot_off = tl.full([], 0, tl.int32)
        in_range = True
    else:
        # Locate the request containing this token.
        lo = tl.full([], 1, tl.int32)
        hi = tl.full([], num_reqs + 1, tl.int32)
        for _ in range(bs_iters):
            mid = (lo + hi) // 2
            qmid = tl.load(qsl_ptr + mid, mask=mid <= num_reqs, other=0)
            pred = qmid <= t
            lo = tl.where(pred, mid + 1, lo)
            hi = tl.where(pred, hi, mid)
        r = tl.minimum(lo - 1, num_reqs - 1)
        q_start = tl.load(qsl_ptr + r)
        j = (t - q_start).to(tl.int32)
        total_real = tl.load(qsl_ptr + num_reqs)
        in_range = t < total_real
        if MODE == "spec":
            num_acc = tl.load(num_acc_ptr + r)
            # Roll back draft state to the last accepted token.
            slot_off = tl.minimum(tl.maximum(num_acc - 1, 0), SPEC_QUERY_LEN - 1).to(
                tl.int32
            )
        else:
            slot_off = tl.full([], 0, tl.int32)

    sid = tl.load(state_idx_ptr + r * state_idx_stride).to(tl.int64)
    state_ok = sid != NULL_STATE_ID
    sid_safe = tl.where(state_ok, sid, 0)
    if HAS_INIT:
        has_init = tl.load(has_init_ptr + r, mask=state_ok, other=0) != 0
    else:
        has_init = state_ok
    if MODE == "spec":
        # A new spec chunk can produce output from its own tokens without a
        # prior state; null slots in other modes denote inactive rows.
        read_state = state_ok
        out_ok = in_range
    else:
        read_state = state_ok & has_init
        out_ok = in_range & state_ok

    # state[sid, w, c] may be a strided view into a shared pool.
    base_state = state_ptr + sid_safe * state_bs
    acc = tl.zeros([BLOCK_C], tl.float32)
    for k in tl.static_range(0, KERNEL_SIZE):
        h = j + DILATION * k
        from_state = h <= STATE_LEN - 1
        state_tap = tl.load(
            base_state + (h + slot_off) * state_ws + c_offs * state_cs,
            mask=c_mask & read_state & from_state,
            other=0.0,
        )
        input_t = q_start + h - STATE_LEN
        input_t = tl.load(
            token_idx_ptr + input_t,
            mask=has_token_map & out_ok & (~from_state),
            other=input_t,
        ).to(tl.int64)
        input_tap = tl.load(
            x_ptr + input_t * C + c_offs,
            mask=c_mask & out_ok & (~from_state),
            other=0.0,
        )
        tap = tl.where(from_state, state_tap, input_tap).to(tl.float32)
        weight = tl.load(
            w_ptr + c_offs * KERNEL_SIZE + k,
            mask=c_mask,
            other=0.0,
        ).to(tl.float32)
        acc += weight * tap

    # F.conv1d materializes its output dtype before SiLU.
    conv = acc.to(residual_ptr.dtype.element_ty).to(tl.float32)
    y = conv * tl.sigmoid(conv)
    conv_output = tl.where(out_ok, y, 0.0).to(residual_ptr.dtype.element_ty)
    ple_output = conv_output
    if FUSE_RESIDUAL:
        residual = tl.load(
            residual_ptr + output_t * C + c_offs,
            mask=c_mask,
            other=0.0,
        )
        # Preserve the original eager operation boundaries: short convolution is
        # first accumulated into the BF16/FP16 PLE output, then the outer residual
        # is added to that rounded value.
        ple_output = (residual + conv_output).to(residual_ptr.dtype.element_ty)
        outer_residual = tl.load(
            outer_residual_ptr + output_t * C + c_offs,
            mask=c_mask,
            other=0.0,
        )
        ple_output = outer_residual.to(tl.float32) + ple_output.to(tl.float32)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(
        residual_ptr + output_t * C + c_offs,
        ple_output,
        mask=c_mask,
    )

    if MODE == "decode":
        # Decode has one program per request and channel block, so no peer can
        # still be reading this state slice when it is updated.
        decode_input = tl.load(
            x_ptr + output_t * C + c_offs,
            mask=c_mask & state_ok,
            other=0.0,
        )
        for i in tl.static_range(0, STATE_LEN):
            if i < STATE_LEN - 1:
                next_state = tl.load(
                    base_state + (i + 1) * state_ws + c_offs * state_cs,
                    mask=c_mask & state_ok & has_init,
                    other=0.0,
                )
            else:
                next_state = decode_input
            tl.store(
                base_state + i * state_ws + c_offs * state_cs,
                next_state,
                mask=c_mask & state_ok,
            )


# Prefill and spec write back separately so every token reads the old state.
@triton.jit(do_not_specialize=["has_token_map"])
def _ple_conv_writeback_kernel(
    x_ptr,
    state_ptr,
    state_idx_ptr,
    qsl_ptr,
    num_acc_ptr,
    has_init_ptr,
    token_idx_ptr,
    has_token_map,
    state_idx_stride,
    state_bs,
    state_ws,
    state_cs,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STATE_LEN: tl.constexpr,
    SPEC_QUERY_LEN: tl.constexpr,
    STATE_WIDTH: tl.constexpr,
    MODE: tl.constexpr,
    HAS_INIT: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
):
    r = tl.program_id(0)
    pid_c = tl.program_id(1)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    sid = tl.load(state_idx_ptr + r * state_idx_stride).to(tl.int64)
    state_ok = sid != NULL_STATE_ID
    if not state_ok:
        return

    q_start = tl.load(qsl_ptr + r)
    q_end = tl.load(qsl_ptr + r + 1)
    qlen = (q_end - q_start).to(tl.int32)
    if MODE == "spec":
        num_acc = tl.load(num_acc_ptr + r)
        # Use the same rollback window as the output kernel.
        slot_off = tl.minimum(tl.maximum(num_acc - 1, 0), SPEC_QUERY_LEN - 1).to(
            tl.int32
        )
        shift = 1
    else:
        slot_off = tl.full([], 0, tl.int32)
        shift = qlen
        if qlen <= 0:
            return

    has_init = tl.load(has_init_ptr + r) != 0 if HAS_INIT else True
    src_ok = state_ok if MODE == "spec" else state_ok & has_init

    WRITE_W: tl.constexpr = STATE_WIDTH if MODE == "spec" else STATE_LEN
    base_state = state_ptr + sid * state_bs
    for i in tl.static_range(0, WRITE_W):
        m = shift + i
        from_state = m <= STATE_LEN - 1
        # Short or graph-padded spec chunks preserve the unused state tail.
        do_write = i < STATE_LEN + qlen - 1 if MODE == "spec" else True
        state_value = tl.load(
            base_state + (slot_off + m) * state_ws + c_offs * state_cs,
            mask=c_mask & from_state & src_ok,
            other=0.0,
        )
        input_t = q_start + m - STATE_LEN
        input_t = tl.load(
            token_idx_ptr + input_t,
            mask=has_token_map & (~from_state) & do_write,
            other=input_t,
        ).to(tl.int64)
        input_value = tl.load(
            x_ptr + input_t * C + c_offs,
            mask=c_mask & (~from_state) & do_write,
            other=0.0,
        )
        value = tl.where(from_state, state_value, input_value)
        tl.store(
            base_state + i * state_ws + c_offs * state_cs,
            value,
            mask=c_mask & do_write,
        )


def ple_conv(
    inputs: torch.Tensor,
    residual: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weights: torch.Tensor,
    state_indices: torch.Tensor,
    outer_residual: torch.Tensor | None,
    *,
    mode: Literal["decode", "spec", "prefill"],
    dilation: int,
    query_start_loc: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    has_initial_states: torch.Tensor | None = None,
    spec_query_len: int = 1,
    token_indices: torch.Tensor | None = None,
) -> None:
    """Update state and write activated convolution into residual.
    A non-None outer_residual enables both fused residual additions.
    """
    BLOCK_C = 512
    kernel_spec_query_len = spec_query_len if mode == "spec" else 1
    T, C = inputs.shape
    K = conv_weights.shape[1]
    state_len = (K - 1) * dilation
    state_width = state_len + kernel_spec_query_len - 1
    if token_indices is not None:
        T = token_indices.numel()
    if conv_state.shape[1] != C or conv_state.shape[2] < state_width:
        raise ValueError(
            "conv_state must have shape [slots, channels, window], with "
            f"channels={C} and window >= {state_width}"
        )
    state_bs, state_cs, state_ws = conv_state.stride()

    if mode == "decode":
        num_reqs = T
        binary_search_iters = 1
        has_initial_states_arg = has_initial_states is not None
    elif mode == "spec":
        if query_start_loc is None or num_accepted_tokens is None:
            raise ValueError(
                "query_start_loc and num_accepted_tokens are required for spec decode"
            )
        num_reqs = state_indices.numel()
        binary_search_iters = max(num_reqs, 1).bit_length()
        has_initial_states_arg = False
    elif mode == "prefill":
        if query_start_loc is None or has_initial_states is None:
            raise ValueError(
                "query_start_loc and has_initial_states are required for prefill"
            )
        num_reqs = state_indices.numel()
        binary_search_iters = max(num_reqs, 1).bit_length()
        has_initial_states_arg = True
    else:
        raise ValueError(f"Unsupported short-conv mode: {mode}")

    num_warps = 4 if mode == "prefill" else 8
    launch_pdl = current_platform.is_arch_support_pdl()
    # Pure-prefill indices can be a strided block-table column view.
    state_idx_stride = state_indices.stride(0)

    # Constexpr flags eliminate accesses to optional None arguments. Without a
    # token map, state_indices is an unused but device-resident placeholder.
    _ple_conv_kernel[(T, triton.cdiv(C, BLOCK_C))](
        inputs,
        conv_state,
        conv_weights,
        residual,
        outer_residual,
        state_indices,
        query_start_loc,
        num_accepted_tokens,
        has_initial_states,
        token_indices if token_indices is not None else state_indices,
        token_indices is not None,
        num_reqs,
        binary_search_iters,
        state_idx_stride,
        state_bs,
        state_ws,
        state_cs,
        C=C,
        BLOCK_C=BLOCK_C,
        STATE_LEN=state_len,
        DILATION=dilation,
        KERNEL_SIZE=K,
        SPEC_QUERY_LEN=kernel_spec_query_len,
        MODE=mode,
        HAS_INIT=has_initial_states_arg,
        FUSE_RESIDUAL=outer_residual is not None,
        NULL_STATE_ID=NULL_BLOCK_ID,
        launch_pdl=launch_pdl,
        num_warps=num_warps,
    )
    # conv state update is fused with the kernel above for decode
    if mode != "decode":
        _ple_conv_writeback_kernel[(num_reqs, triton.cdiv(C, BLOCK_C))](
            inputs,
            conv_state,
            state_indices,
            query_start_loc,
            num_accepted_tokens,
            has_initial_states,
            token_indices if token_indices is not None else state_indices,
            token_indices is not None,
            state_idx_stride,
            state_bs,
            state_ws,
            state_cs,
            C=C,
            BLOCK_C=BLOCK_C,
            STATE_LEN=state_len,
            SPEC_QUERY_LEN=kernel_spec_query_len,
            STATE_WIDTH=state_width,
            MODE=mode,
            HAS_INIT=has_initial_states_arg,
            NULL_STATE_ID=NULL_BLOCK_ID,
            num_warps=num_warps,
        )


# Dilated short convolution with one state column per speculative node (tree
# speculative decoding, q38 round 19). Column i of a request's state slots holds
# the last STATE_LEN inputs ending at node i, at offset 0; a step reads the
# committed window from column num_accepted - 1 (after prefill column 0, whose
# offset-0 window the prefill writeback leaves). TREE requests (exactly
# NUM_NODES rows, the tree's nodes in order) take their taps along each node's
# root path; other spec requests are chains (node j at depth j). The topology
# is the static tree's (one depth / ancestor table) or, with TREE_ROWS, given
# at run time per request (dynamic trees: row r of the tables is spec request
# r's tree).
@triton.jit(do_not_specialize=["num_reqs", "bs_iters", "has_token_map"])
def _ple_conv_tree_kernel(
    x_ptr,
    state_ptr,
    w_ptr,
    residual_ptr,
    outer_residual_ptr,
    state_idx_ptr,  # [num_reqs, >= NUM_NODES] state slot of each node column
    qsl_ptr,
    num_acc_ptr,
    token_idx_ptr,
    depth_ptr,  # [NUM_NODES] int32 node depths (TREE only); per request if TREE_ROWS
    anc_ptr,  # [NUM_NODES, ANC_STRIDE] int32 node at each depth of a root path
    has_token_map,
    num_reqs,
    bs_iters,
    state_idx_rs,
    state_idx_cs,
    state_bs,
    state_ws,
    state_cs,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STATE_LEN: tl.constexpr,
    DILATION: tl.constexpr,
    KERNEL_SIZE: tl.constexpr,
    NUM_NODES: tl.constexpr,
    ANC_STRIDE: tl.constexpr,
    TREE: tl.constexpr,
    TREE_ROWS: tl.constexpr,  # run-time topology: one table row per spec request
    DEPTH_RS: tl.constexpr,  # TREE_ROWS: row strides of the depth / ancestor tables
    ANC_RS: tl.constexpr,
    MAX_DEPTH: tl.constexpr,  # TREE_ROWS: depths are clamped to [0, MAX_DEPTH]
    NULL_STATE_ID: tl.constexpr,
    FUSE_RESIDUAL: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    t = tl.program_id(0)
    pid_c = tl.program_id(1)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    if launch_pdl:
        tl.extra.cuda.gdc_wait()

    output_t = tl.load(token_idx_ptr + t, mask=has_token_map, other=t).to(tl.int64)

    # Locate the request containing this token.
    lo = tl.full([], 1, tl.int32)
    hi = tl.full([], num_reqs + 1, tl.int32)
    for _ in range(bs_iters):
        mid = (lo + hi) // 2
        qmid = tl.load(qsl_ptr + mid, mask=mid <= num_reqs, other=0)
        pred = qmid <= t
        lo = tl.where(pred, mid + 1, lo)
        hi = tl.where(pred, hi, mid)
    r = tl.minimum(lo - 1, num_reqs - 1)
    q_start = tl.load(qsl_ptr + r)
    qlen = tl.load(qsl_ptr + r + 1) - q_start
    j = (t - q_start).to(tl.int32)
    total_real = tl.load(qsl_ptr + num_reqs)
    out_ok = (t < total_real) & (j < NUM_NODES)
    node = tl.where(out_ok, j, 0)
    if TREE:
        is_tree = qlen == NUM_NODES
        if TREE_ROWS:
            # Request r's own topology row; clamping keeps the reads of a
            # malformed row in bounds.
            row_depth_ptr = depth_ptr + r.to(tl.int64) * DEPTH_RS
            row_anc_ptr = anc_ptr + r.to(tl.int64) * ANC_RS
            tree_depth = tl.load(row_depth_ptr + node, mask=is_tree, other=0)
            tree_depth = tl.minimum(tl.maximum(tree_depth, 0), MAX_DEPTH)
            depth = tl.where(is_tree, tree_depth, node)
        else:
            depth = tl.where(is_tree, tl.load(depth_ptr + node), node)
    else:
        depth = node

    # The committed window (the STATE_LEN inputs before the root) sits in the
    # column of the last accepted node, at offset 0.
    num_acc = tl.load(num_acc_ptr + r)
    src_col = tl.minimum(tl.maximum(num_acc - 1, 0), NUM_NODES - 1)
    row_ptr = state_idx_ptr + r.to(tl.int64) * state_idx_rs
    sid = tl.load(row_ptr).to(tl.int64)
    state_ok = sid != NULL_STATE_ID
    src_sid = tl.load(
        row_ptr + src_col * state_idx_cs, mask=state_ok, other=NULL_STATE_ID
    ).to(tl.int64)
    read_state = state_ok & (src_sid != NULL_STATE_ID)
    base_state = state_ptr + tl.where(read_state, src_sid, 0) * state_bs

    acc = tl.zeros([BLOCK_C], tl.float32)
    for k in tl.static_range(0, KERNEL_SIZE):
        # Tap k reads the input DILATION * (KERNEL_SIZE - 1 - k) steps back on
        # the node's root path: an ancestor (or the node itself) when that is
        # within the node's depth, else the committed window.
        from_state = depth < DILATION * (KERNEL_SIZE - 1 - k)
        state_tap = tl.load(
            base_state
            + (STATE_LEN - DILATION * (KERNEL_SIZE - 1 - k) + depth) * state_ws
            + c_offs * state_cs,
            mask=c_mask & read_state & from_state & out_ok,
            other=0.0,
        )
        anc_depth = depth - DILATION * (KERNEL_SIZE - 1 - k)
        if TREE:
            if TREE_ROWS:
                tree_anc = tl.load(
                    row_anc_ptr + node * ANC_STRIDE + anc_depth,
                    mask=out_ok & is_tree & (~from_state),
                    other=0,
                )
                tree_anc = tl.minimum(tl.maximum(tree_anc, 0), NUM_NODES - 1)
            else:
                tree_anc = tl.load(
                    anc_ptr + node * ANC_STRIDE + anc_depth,
                    mask=out_ok & is_tree & (~from_state),
                    other=0,
                )
            ancestor = tl.where(is_tree, tree_anc, anc_depth)
        else:
            ancestor = anc_depth
        input_t = q_start + ancestor
        input_t = tl.load(
            token_idx_ptr + input_t,
            mask=has_token_map & out_ok & (~from_state),
            other=input_t,
        ).to(tl.int64)
        input_tap = tl.load(
            x_ptr + input_t * C + c_offs,
            mask=c_mask & out_ok & (~from_state),
            other=0.0,
        )
        tap = tl.where(from_state, state_tap, input_tap).to(tl.float32)
        weight = tl.load(
            w_ptr + c_offs * KERNEL_SIZE + k,
            mask=c_mask,
            other=0.0,
        ).to(tl.float32)
        acc += weight * tap

    # Same rounding and residual boundaries as _ple_conv_kernel.
    conv = acc.to(residual_ptr.dtype.element_ty).to(tl.float32)
    y = conv * tl.sigmoid(conv)
    conv_output = tl.where(out_ok, y, 0.0).to(residual_ptr.dtype.element_ty)
    ple_output = conv_output
    if FUSE_RESIDUAL:
        residual = tl.load(
            residual_ptr + output_t * C + c_offs,
            mask=c_mask,
            other=0.0,
        )
        ple_output = (residual + conv_output).to(residual_ptr.dtype.element_ty)
        outer_residual = tl.load(
            outer_residual_ptr + output_t * C + c_offs,
            mask=c_mask,
            other=0.0,
        )
        ple_output = outer_residual.to(tl.float32) + ple_output.to(tl.float32)
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.store(
        residual_ptr + output_t * C + c_offs,
        ple_output,
        mask=c_mask,
    )


# Runs after _ple_conv_tree_kernel, so every token read the committed window.
@triton.jit(do_not_specialize=["has_token_map"])
def _ple_conv_tree_writeback_kernel(
    x_ptr,
    state_ptr,
    state_idx_ptr,
    qsl_ptr,
    num_acc_ptr,
    token_idx_ptr,
    depth_ptr,  # TREE_ROWS: [num_reqs, NUM_NODES] int32 node depths
    anc_ptr,  # TREE_ROWS: [num_reqs, NUM_NODES, ANC_STRIDE] int32 root-path nodes
    has_token_map,
    state_idx_rs,
    state_idx_cs,
    state_bs,
    state_ws,
    state_cs,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STATE_LEN: tl.constexpr,
    NUM_NODES: tl.constexpr,
    TREE: tl.constexpr,
    DEPTHS: tl.constexpr,  # tuple: depth of each node (TREE only)
    ANCESTORS: tl.constexpr,  # flat tuple [NUM_NODES * ANC_STRIDE] (TREE only)
    ANC_STRIDE: tl.constexpr,
    TREE_ROWS: tl.constexpr,  # run-time topology (tables instead of DEPTHS / ANCESTORS)
    DEPTH_RS: tl.constexpr,
    ANC_RS: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
):
    r = tl.program_id(0)
    pid_c = tl.program_id(1)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    row_ptr = state_idx_ptr + r.to(tl.int64) * state_idx_rs
    sid = tl.load(row_ptr).to(tl.int64)
    if sid == NULL_STATE_ID:
        return

    q_start = tl.load(qsl_ptr + r)
    qlen = (tl.load(qsl_ptr + r + 1) - q_start).to(tl.int32)
    num_acc = tl.load(num_acc_ptr + r)
    src_col = tl.minimum(tl.maximum(num_acc - 1, 0), NUM_NODES - 1)
    src_sid = tl.load(row_ptr + src_col * state_idx_cs).to(tl.int64)
    src_ok = src_sid != NULL_STATE_ID
    src_state = state_ptr + tl.where(src_ok, src_sid, 0) * state_bs
    if TREE:
        is_tree = qlen == NUM_NODES
        if TREE_ROWS:
            # Run-time topology (request r's row): every node's depth and, for
            # each window entry h, the node STATE_LEN - 1 - h steps up its root
            # path (the node itself when the entry is in the window), loaded
            # before any store. Clamped depths keep a malformed row in bounds.
            row_depth_ptr = depth_ptr + r.to(tl.int64) * DEPTH_RS
            row_anc_ptr = anc_ptr + r.to(tl.int64) * ANC_RS
            node_depths = ()
            for n in tl.static_range(NUM_NODES):
                node_depth = tl.load(row_depth_ptr + n, mask=is_tree, other=0)
                node_depths = node_depths + (
                    tl.minimum(tl.maximum(node_depth, 0), MAX_DEPTH),
                )
            path_nodes = ()
            for n in tl.static_range(NUM_NODES):
                for h in tl.static_range(STATE_LEN):
                    path_nodes = path_nodes + (
                        tl.load(
                            row_anc_ptr
                            + n * ANC_STRIDE
                            + node_depths[n]
                            - (STATE_LEN - 1 - h),
                            mask=is_tree & (STATE_LEN - 1 - h <= node_depths[n]),
                            other=n,
                        ),
                    )

    # The committed window's column is also a node's column: load the window
    # and the node inputs before any store.
    window = ()
    for h in tl.static_range(STATE_LEN):
        window = window + (
            tl.load(
                src_state + h * state_ws + c_offs * state_cs,
                mask=c_mask & src_ok,
                other=0.0,
            ),
        )
    inputs = ()
    for n in tl.static_range(NUM_NODES):
        input_t = q_start + n
        input_t = tl.load(
            token_idx_ptr + input_t,
            mask=has_token_map & (n < qlen),
            other=input_t,
        ).to(tl.int64)
        inputs = inputs + (
            tl.load(
                x_ptr + input_t * C + c_offs,
                mask=c_mask & (n < qlen),
                other=0.0,
            ),
        )

    for n in tl.static_range(NUM_NODES):
        node_sid = tl.load(row_ptr + n * state_idx_cs).to(tl.int64)
        node_ok = (n < qlen) & (node_sid != NULL_STATE_ID)
        node_state = state_ptr + tl.where(node_ok, node_sid, 0) * state_bs
        for h in tl.static_range(STATE_LEN):
            # Entry h is the input STATE_LEN - 1 - h steps before node n on its
            # root path: node n or an ancestor, else the committed window.
            if STATE_LEN - 1 - h <= n:
                chain_value = inputs[n - (STATE_LEN - 1 - h)]
            else:
                chain_value = window[h + 1 + n]
            value = chain_value
            if TREE:
                if TREE_ROWS:
                    # Run-time topology: select the path node's input (an
                    # ancestor precedes the node: one of nodes 0..n) or, past
                    # the root, window entry h + 1 + depth(n).
                    ancestor = path_nodes[n * STATE_LEN + h]
                    tree_value = inputs[n]
                    for m in tl.static_range(NUM_NODES):
                        if m < n:
                            tree_value = tl.where(ancestor == m, inputs[m], tree_value)
                    for d in tl.static_range(MAX_DEPTH + 1):
                        if d < STATE_LEN - 1 - h:
                            tree_value = tl.where(
                                node_depths[n] == d, window[h + 1 + d], tree_value
                            )
                else:
                    if STATE_LEN - 1 - h <= DEPTHS[n]:
                        tree_value = inputs[
                            ANCESTORS[n * ANC_STRIDE + DEPTHS[n] - (STATE_LEN - 1 - h)]
                        ]
                    else:
                        tree_value = window[h + 1 + DEPTHS[n]]
                value = tl.where(is_tree, tree_value, chain_value)
            tl.store(
                node_state + h * state_ws + c_offs * state_cs,
                value,
                mask=c_mask & node_ok,
            )


@functools.lru_cache(maxsize=8)
def _flat_tree_ancestors(
    parents: tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...], int]:
    """Depths and the flattened [V, D + 1] ancestor table (-1 below a node)."""
    depths = []
    for p in parents:
        depths.append(0 if p < 0 else depths[p] + 1)
    stride = max(depths) + 1
    flat = [-1] * (len(parents) * stride)
    for n in range(len(parents)):
        a = n
        while a >= 0:
            flat[n * stride + depths[a]] = a
            a = parents[a]
    return tuple(depths), tuple(flat), stride


def ple_conv_tree(
    inputs: torch.Tensor,
    residual: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weights: torch.Tensor,
    state_indices: torch.Tensor,
    outer_residual: torch.Tensor | None,
    *,
    dilation: int,
    query_start_loc: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    num_nodes: int,
    tree=None,
    topology=None,
    token_indices: torch.Tensor | None = None,
) -> None:
    """Spec-decode short convolution with one state column per draft node.

    ``state_indices`` [num_reqs, >= num_nodes] holds every node column's state
    slot. The committed window is read from column ``num_accepted_tokens - 1``
    at offset 0 and column i receives the window ending at node i. With
    ``tree`` (a SpecTree with ``num_nodes`` nodes), requests with exactly
    ``num_nodes`` rows are tree verify requests; other requests are chains.
    With ``topology`` instead (dynamic trees: a ``TreeTopology`` whose row r
    is the tree of spec request r, i.e. of ``state_indices`` row r), a tree
    verify request takes its nodes' depths and ancestors from its own row
    (rows of requests without ``num_nodes`` query rows are not read).
    A non-None outer_residual enables both fused residual additions, as in
    ``ple_conv``.
    """
    BLOCK_C = 512
    WRITEBACK_BLOCK_C = 256
    T, C = inputs.shape
    K = conv_weights.shape[1]
    state_len = (K - 1) * dilation
    if token_indices is not None:
        T = token_indices.numel()
    if conv_state.shape[1] != C or conv_state.shape[2] < state_len:
        raise ValueError(
            "conv_state must have shape [slots, channels, window], with "
            f"channels={C} and window >= {state_len}"
        )
    if state_indices.dim() != 2 or state_indices.shape[1] < num_nodes:
        raise ValueError(
            f"state_indices must be [num_reqs, >= {num_nodes}], got "
            f"{tuple(state_indices.shape)}"
        )
    state_bs, state_cs, state_ws = conv_state.stride()
    num_reqs = state_indices.shape[0]
    if num_reqs == 0:
        return

    is_tree = tree is not None or topology is not None
    tree_rows = topology is not None
    depth_rs = anc_rs = 0
    if tree is not None:
        if tree_rows:
            raise ValueError("pass either a static tree or a run-time topology")
        if getattr(tree, "is_dynamic", False):
            raise TypeError(
                "a dynamic tree has no static tables; pass the spec requests' "
                "run-time topology (topology=...)"
            )
        if tree.num_nodes != num_nodes:
            raise ValueError(f"tree has {tree.num_nodes} nodes, expected {num_nodes}")
        tables = tree.tensors(inputs.device)
        depth_table = tables["depth"]
        anc_table = tables["ancestor_at_depth"]
        depths, ancestors, anc_stride = _flat_tree_ancestors(tuple(tree.parent))
        assert anc_table.shape[1] == anc_stride and anc_table.is_contiguous()
        max_depth = anc_stride - 1
    elif tree_rows:
        depth_table = topology.depth
        anc_table = topology.anc
        if (
            depth_table.dim() != 2
            or anc_table.dim() != 3
            or anc_table.shape[:2] != depth_table.shape
            or depth_table.shape[1] != num_nodes
        ):
            raise ValueError(
                f"topology tables must be [rows, {num_nodes}] and [rows, "
                f"{num_nodes}, D + 1], got {tuple(depth_table.shape)} and "
                f"{tuple(anc_table.shape)}"
            )
        assert depth_table.dtype == torch.int32 and anc_table.dtype == torch.int32
        assert depth_table.stride(1) == 1 and anc_table.stride(2) == 1
        depths = ancestors = (0,)
        anc_stride = anc_table.stride(1)
        max_depth = anc_table.shape[2] - 1
        depth_rs = depth_table.stride(0)
        anc_rs = anc_table.stride(0)
    else:
        depth_table = anc_table = query_start_loc
        depths = ancestors = (0,)
        anc_stride = 1
        max_depth = 0
    placeholder = token_indices if token_indices is not None else query_start_loc

    _ple_conv_tree_kernel[(T, triton.cdiv(C, BLOCK_C))](
        inputs,
        conv_state,
        conv_weights,
        residual,
        outer_residual,
        state_indices,
        query_start_loc,
        num_accepted_tokens,
        placeholder,
        depth_table,
        anc_table,
        token_indices is not None,
        num_reqs,
        max(num_reqs, 1).bit_length(),
        state_indices.stride(0),
        state_indices.stride(1),
        state_bs,
        state_ws,
        state_cs,
        C=C,
        BLOCK_C=BLOCK_C,
        STATE_LEN=state_len,
        DILATION=dilation,
        KERNEL_SIZE=K,
        NUM_NODES=num_nodes,
        ANC_STRIDE=anc_stride,
        TREE=is_tree,
        TREE_ROWS=tree_rows,
        DEPTH_RS=depth_rs,
        ANC_RS=anc_rs,
        MAX_DEPTH=max_depth,
        NULL_STATE_ID=NULL_BLOCK_ID,
        FUSE_RESIDUAL=outer_residual is not None,
        launch_pdl=current_platform.is_arch_support_pdl(),
        num_warps=8,
    )
    if tree_rows and (
        _PLE_TREE_GATHER == "1" or (_PLE_TREE_GATHER == "auto" and num_nodes > 16)
    ):
        # q38 r20: the run-time-topology write-back as ancestor gathers over a
        # [nodes, channels] tile (see _ple_conv_tree_writeback_rows_kernel)
        np_ = triton.next_power_of_2(num_nodes)
        block_c = max(16, 4096 // np_)
        _ple_conv_tree_writeback_rows_kernel[(num_reqs, triton.cdiv(C, block_c))](
            inputs,
            conv_state,
            state_indices,
            query_start_loc,
            num_accepted_tokens,
            placeholder,
            depth_table,
            anc_table,
            token_indices is not None,
            state_indices.stride(0),
            state_indices.stride(1),
            state_bs,
            state_ws,
            state_cs,
            C=C,
            BLOCK_C=block_c,
            STATE_LEN=state_len,
            NUM_NODES=num_nodes,
            NP=np_,
            ANC_STRIDE=anc_stride,
            DEPTH_RS=depth_rs,
            ANC_RS=anc_rs,
            MAX_DEPTH=max_depth,
            NULL_STATE_ID=NULL_BLOCK_ID,
            num_warps=8,
        )
        return
    _ple_conv_tree_writeback_kernel[(num_reqs, triton.cdiv(C, WRITEBACK_BLOCK_C))](
        inputs,
        conv_state,
        state_indices,
        query_start_loc,
        num_accepted_tokens,
        placeholder,
        depth_table,
        anc_table,
        token_indices is not None,
        state_indices.stride(0),
        state_indices.stride(1),
        state_bs,
        state_ws,
        state_cs,
        C=C,
        BLOCK_C=WRITEBACK_BLOCK_C,
        STATE_LEN=state_len,
        NUM_NODES=num_nodes,
        TREE=is_tree,
        DEPTHS=depths,
        ANCESTORS=ancestors,
        ANC_STRIDE=anc_stride,
        TREE_ROWS=tree_rows,
        DEPTH_RS=depth_rs,
        ANC_RS=anc_rs,
        MAX_DEPTH=max_depth,
        NULL_STATE_ID=NULL_BLOCK_ID,
        num_warps=4,
    )


# q38 r20 (2026-11-24): _ple_conv_tree_writeback_kernel's run-time-topology
# mode with the node inputs as one [nodes, channels] tile and each window entry
# gathered by the node's ancestor (tl.gather), instead of select chains over all
# earlier nodes per node and entry (about STATE_LEN * V^2 / 2 selects: a 64-node
# dynamic tree takes many minutes to compile). The same values are stored.
# Q38_PLE_TREE_GATHER: auto (default; trees of more than 16 nodes), 1, 0.
_PLE_TREE_GATHER = __import__("os").environ.get("Q38_PLE_TREE_GATHER", "auto")


@triton.jit(do_not_specialize=["has_token_map"])
def _ple_conv_tree_writeback_rows_kernel(
    x_ptr,
    state_ptr,
    state_idx_ptr,
    qsl_ptr,
    num_acc_ptr,
    token_idx_ptr,
    depth_ptr,  # [num_reqs, NUM_NODES] int32 node depths
    anc_ptr,  # [num_reqs, NUM_NODES, ANC_STRIDE] int32 root-path nodes
    has_token_map,
    state_idx_rs,
    state_idx_cs,
    state_bs,
    state_ws,
    state_cs,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
    STATE_LEN: tl.constexpr,
    NUM_NODES: tl.constexpr,
    NP: tl.constexpr,
    ANC_STRIDE: tl.constexpr,
    DEPTH_RS: tl.constexpr,
    ANC_RS: tl.constexpr,
    MAX_DEPTH: tl.constexpr,
    NULL_STATE_ID: tl.constexpr,
):
    r = tl.program_id(0)
    pid_c = tl.program_id(1)
    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    row_ptr = state_idx_ptr + r.to(tl.int64) * state_idx_rs
    sid = tl.load(row_ptr).to(tl.int64)
    if sid == NULL_STATE_ID:
        return
    q_start = tl.load(qsl_ptr + r)
    qlen = (tl.load(qsl_ptr + r + 1) - q_start).to(tl.int32)
    num_acc = tl.load(num_acc_ptr + r)
    src_col = tl.minimum(tl.maximum(num_acc - 1, 0), NUM_NODES - 1)
    src_sid = tl.load(row_ptr + src_col * state_idx_cs).to(tl.int64)
    src_ok = src_sid != NULL_STATE_ID
    src_state = state_ptr + tl.where(src_ok, src_sid, 0) * state_bs
    is_tree = qlen == NUM_NODES
    n = tl.arange(0, NP)
    live = n < qlen
    depth = tl.load(
        depth_ptr + r.to(tl.int64) * DEPTH_RS + n,
        mask=is_tree & (n < NUM_NODES),
        other=0,
    )
    depth = tl.minimum(tl.maximum(depth, 0), MAX_DEPTH)
    depth = tl.where(is_tree, depth, n)  # a chain request: node n at depth n

    # The committed window's column is also a node's column: load the window
    # and the node inputs before any store.
    window = ()
    for h in tl.static_range(STATE_LEN):
        window = window + (
            tl.load(
                src_state + h * state_ws + c_offs * state_cs,
                mask=c_mask & src_ok,
                other=0.0,
            ),
        )
    input_t = q_start + n
    input_t = tl.load(
        token_idx_ptr + input_t, mask=has_token_map & live, other=input_t
    ).to(tl.int64)
    inputs = tl.load(
        x_ptr + input_t[:, None] * C + c_offs[None, :],
        mask=live[:, None] & c_mask[None, :],
        other=0.0,
    )
    row_anc = anc_ptr + r.to(tl.int64) * ANC_RS + n * ANC_STRIDE
    values = ()
    for h in tl.static_range(STATE_LEN):
        # Entry h is the input STATE_LEN - 1 - h steps before node n on its
        # root path: node n or an ancestor, else the committed window.
        back = STATE_LEN - 1 - h
        pos = depth - back
        ancestor = tl.load(
            row_anc + tl.maximum(pos, 0), mask=is_tree & live & (pos >= 0), other=0
        )
        ancestor = tl.where(is_tree, ancestor, tl.maximum(pos, 0))
        ancestor = tl.minimum(tl.maximum(ancestor, 0), NUM_NODES - 1)
        value = tl.gather(
            inputs, tl.broadcast_to(ancestor[:, None], (NP, BLOCK_C)), axis=0
        )
        for d in tl.static_range(STATE_LEN - 1):
            if d < STATE_LEN - 1 - h:  # (spelled out: compile-time pruning)
                value = tl.where(
                    (depth == d)[:, None], window[h + 1 + d][None, :], value
                )
        values = values + (value,)
    tl.debug_barrier()
    node_sid = tl.load(row_ptr + n * state_idx_cs, mask=live, other=NULL_STATE_ID).to(
        tl.int64
    )
    node_ok = live & (node_sid != NULL_STATE_ID)
    node_state = (
        state_ptr
        + tl.where(node_ok, node_sid, 0)[:, None] * state_bs
        + c_offs[None, :] * state_cs
    )
    for h in tl.static_range(STATE_LEN):
        tl.store(
            node_state + h * state_ws,
            values[h],
            mask=node_ok[:, None] & c_mask[None, :],
        )
