"""Q38 R3-4: GDN MTP decode core in one launch with the value dimension tiled (Triton,
SM120).

Same contract as vLLM's ``ops.fused_gdn_decode_post_conv_mtp`` (C++, one CTA per
value head: 48 CTAs on this model, 13.5 us/layer at M=4) and its Triton port (V
tiled, but a second launch for the gated RMSNorm). Here:
* grid (V / BV, requests, HV): 4x more CTAs than heads, so the per-token state stores
  (4 x 1.57 MB per layer at M=4, the dominant traffic) are spread over 4x more SMs;
* the token loop is unrolled (MAXT = state_indices.shape[1]) and masked, so every
  token's q/k/v/a/b load is issued up front instead of inside the recurrence;
* the gated RMSNorm, which needs the whole value dimension, is done by the
  last-arriving tile of each (request, head): tiles publish their bf16 outputs and
  sum-of-squares partials, bump a counter (acq_rel), and the last one normalises the
  head (no second launch). Counters reset themselves.
Numerics follow the Triton port (fp32 state across tokens, bf16 state stores, output
rounded to bf16 before the norm statistics); vs the C++ op the outputs differ by <= 1
bf16 ulp on ~0.01-0.03 % of elements.

Round 19 tree verify (``parents``): the tokens of a request are the nodes of a static
draft tree in depth-first pre-order; constexpr PARENTS makes node t continue the fp32
register state of its parent instead of the previous token (no bf16 reload), so every
node's output and stored state are bit-identical to a chain run over its root path. A
request with fewer rows than tree nodes runs as a chain. The state columns are the
same in both modes (column i = state after token / node i), so a spec step outside a
tree verify simply runs the chain kernel.

Round 19 dynamic trees (``tree_parent``): the topology differs per request and step
and is read at run time (int32 parent row per request, root -1, topological: parent <
child). Every node's fp32 state stays in registers (V <= 8) and node t picks its
parent's with exact masked selects over the constexpr candidates j < t, so the
results are bit-identical to the static-tree kernel on the same topology (and to a
chain run over each node's root path).

Round 19 lever 4 (``record``, tree modes only): a tree request with all MAXT rows no
longer stores every node's state (MAXT x 1.57 MB per layer at B=1, the kernel's
dominant traffic); it records per node the delta-rule update u (after beta), the
normalised k and the decay (fp32, ~33 KB per row) in the layer's record buffer, rows
of the verify batch. After sampling, ``gdn_tree_commit`` folds each request's
accepted root path into its source state for every recording layer in one launch (h =
h * decay, h = fma(u, k, h): the verify kernel's arithmetic in its order) and stores
the bf16 state in the last accepted node's column, where the next step starts: that
state is bit-identical to the node's snapshot. Requests with fewer rows (chains) and
rows beyond the record buffer keep storing every state.

Round 20 chunk form (``Q38_GDN_TREE_CHUNK=1``, static trees in record mode, every
request a full tree (``tree_full``) and all rows fitting the record buffer):
``_gdn_tree_chunk_kernel`` computes every node's u and output from the source state
in one pass instead of the per-node recurrence (draft_research_index
VERIFY_KERNELS.md section 2b, K7 / K8): path coordinates (each node's ancestors by
depth), segment-sum decays, q / k / state products on bf16 tensor cores, and the unit
lower-triangular u system solved by forward substitution one tree depth at a time (a
gather of u rows per depth). The records are the same (gdn_tree_commit unchanged);
outputs and u differ from the per-node kernel by fp32 rounding.
"""

import os

import torch
import triton
import triton.language as tl

# R4-1: let the next kernel (the register-resident o_proj GEMV, launched with
# programmatic stream serialization) start
# loading its weights while this kernel runs; it still waits for this grid with
# griddepcontrol.wait.
_TRIGGER = os.environ.get("Q38_GDN_TRIGGER", "0") == "1"
# R4-1b: launch with PDL behind an early-triggering conv kernel; the recurrent state
# (independent of the conv output) is
# loaded before griddepcontrol.wait
_PDL = os.environ.get("Q38_GDN_PDL", "0") == "1"


@triton.jit
def _nanosleep():
    return tl.inline_asm_elementwise(
        "nanosleep.u32 64;\n\tmov.u32 $0, 0;",
        "=r",
        [],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _trap():
    return tl.inline_asm_elementwise(
        "trap;\n\tmov.u32 $0, 0;", "=r", [], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit
def _gdn_mtp_kernel(
    mixed_qkv,
    b,
    a,
    A_log,
    dt_bias,
    state,
    state_indices,
    cu_seqlens,
    num_accepted_tokens,
    out,
    z,
    norm_weight,
    part_ss,
    cnt,
    stride_qkv_row,
    stride_b_row,
    stride_a_row,
    stride_state_slot,
    stride_indices_row,
    num_indices_per_row,
    stride_z_row,
    scale,
    eps,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    MAXT: tl.constexpr,
    SIGMOID_GATE: tl.constexpr,
    TRIGGER: tl.constexpr = False,
    launch_pdl: tl.constexpr = False,
    zc_ptr=None,
    ZCTAS: tl.constexpr = 1,
    ZWAIT: tl.constexpr = False,
    MAXT_P2: tl.constexpr = 0,  # q38 P55
    # q38 r19 tree: node t continues the fp32 state of PARENTS[t]
    PARENTS: tl.constexpr = None,
    RT_TREE: tl.constexpr = False,
    tree_parent=None,
    stride_tree_row=None,  # q38 r19 dynamic trees
    RECORD: tl.constexpr = False,
    rec=None,
    rec_rows=0,
):  # q38 r19 lever 4: tree records
    if TRIGGER:
        tl.extra.cuda.gdc_launch_dependents()
    i_v, i_n, i_hv = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    NV: tl.constexpr = V // BV
    i_h = i_hv // (HV // H)
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    num_tokens = tl.load(cu_seqlens + i_n + 1).to(tl.int64) - bos
    if num_tokens <= 0:
        return
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    accepted = tl.load(num_accepted_tokens + i_n).to(tl.int64)
    has_src = (accepted > 0) & (accepted <= num_indices_per_row)
    src = tl.load(
        state_indices + i_n * stride_indices_row + accepted - 1, mask=has_src, other=0
    ).to(tl.int64)
    p_state = i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    h = tl.load(state + src * stride_state_slot + p_state, mask=src > 0, other=0.0).to(
        tl.float32
    )
    neg_A = -tl.exp(tl.load(A_log + i_hv).to(tl.float32))
    bias = tl.load(dt_bias + i_hv).to(tl.float32)
    p_ss = part_ss + ((i_n * HV + i_hv) * MAXT) * NV + i_v
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    if PARENTS is not None:
        # q38 r19 tree (static, depth-first pre-order, parent < child): hs[j] = fp32
        # register state after node j. Every
        # node's state is bound at compile time; a state stays live only until its last
        # child (the compiler frees it),
        # so only the states on the current root path that still have children pending
        # occupy registers. Only a
        # request with all MAXT rows is the tree; one with fewer rows is a chain (as the
        # tree conv treats it).
        full = num_tokens == MAXT
        hs = ()
    if RT_TREE:
        # q38 r19 dynamic tree: row i_n of tree_parent holds this request's parent per
        # node (run time; root -1,
        # parent < child). Any later node may continue any earlier state, so all of them
        # stay live in registers.
        # Same rule as above: only a request with all MAXT rows is the tree, one with
        # fewer rows is a chain.
        full = num_tokens == MAXT
        p_par = tree_parent + i_n * stride_tree_row
        # pars[t - 2] = parent of node t >= 2, loaded before any store (a chain request:
        # t - 1)
        pars = ()
        for t in tl.static_range(2, MAXT):
            pars = pars + (tl.load(p_par + t, mask=full, other=t - 1),)
        hs = ()
    if RECORD:
        # q38 r19 lever 4: a full tree request whose rows fit the record buffer records
        # its nodes instead of storing
        # their states (gdn_tree_commit uses the same rule)
        use_rec = full & (bos + MAXT <= rec_rows)
        REC: tl.constexpr = HV * V + H * K + HV
    for t in tl.static_range(MAXT):
        live = t < num_tokens
        row = bos + t
        p_qkv = mixed_qkv + row * stride_qkv_row
        b_q = tl.load(p_qkv + i_h * K + o_k, mask=live, other=0.0).to(tl.float32)
        b_k = tl.load(p_qkv + (H + i_h) * K + o_k, mask=live, other=0.0).to(tl.float32)
        b_v = tl.load(p_qkv + 2 * H * K + i_hv * V + o_v, mask=live, other=0.0).to(
            tl.float32
        )
        x = (
            tl.load(a + row * stride_a_row + i_hv, mask=live, other=0.0).to(tl.float32)
            + bias
        )
        decay = tl.exp(neg_A * tl.where(x <= 20.0, tl.log(1 + tl.exp(x)), x))
        beta = tl.sigmoid(
            tl.load(b + row * stride_b_row + i_hv, mask=live, other=0.0).to(tl.float32)
        )
        b_q = b_q * tl.rsqrt(tl.sum(b_q * b_q) + 1e-6) * scale
        b_k = b_k * tl.rsqrt(tl.sum(b_k * b_k) + 1e-6)
        if PARENTS is not None:
            # Node zero continues the source state. A chain continues hs[t - 1].
            if t > 0 and PARENTS[t] != t - 1:
                h = tl.where(full, hs[PARENTS[t]], h)
        elif RT_TREE and t > 1:
            # Node one continues the root. Otherwise select the recorded parent
            # if it precedes t - 1, or continue with h as a chain would.
            for j in tl.static_range(t - 1):
                h = tl.where(pars[t - 2] == j, hs[j], h)
        h *= decay
        b_v = (b_v - tl.sum(h * b_k[None, :], 1)) * beta
        if RECORD:
            p_rec = rec + row * REC
            tl.store(p_rec + i_hv * V + o_v, b_v, mask=live & use_rec)
            tl.store(
                p_rec + HV * V + i_h * K + o_k,
                b_k,
                mask=live & use_rec & (i_v == 0) & (i_hv % (HV // H) == 0),
            )
            tl.store(
                p_rec + HV * V + H * K + i_hv, decay, mask=live & use_rec & (i_v == 0)
            )
        h += b_v[:, None] * b_k[None, :]
        b_o = tl.where(src > 0, tl.sum(h * b_q[None, :], 1), 0.0).to(
            out.dtype.element_ty
        )
        tl.store(out + (row * HV + i_hv) * V + o_v, b_o, mask=live)
        b_of = b_o.to(tl.float32)
        tl.store(p_ss + t * NV, tl.sum(b_of * b_of), mask=live)
        dst = tl.load(
            state_indices + i_n * stride_indices_row + t, mask=live, other=0
        ).to(tl.int64)
        st_mask = (dst > 0) & (src > 0)
        if RECORD:
            st_mask = st_mask & (use_rec == 0)
        tl.store(
            state + dst * stride_state_slot + p_state,
            h.to(state.dtype.element_ty),
            mask=st_mask,
        )
        if PARENTS is not None:
            hs = hs + (h,)
        if RT_TREE:
            hs = hs + (h,)
    # last-arriving value tile of this (request, head) applies the gated RMSNorm to the
    # whole head
    tl.debug_barrier()
    old = tl.atomic_add(cnt + i_n * HV + i_hv, 1, sem="acq_rel", scope="gpu")
    if old == NV - 1:
        if MAXT_P2 == 0:
            o_t = tl.arange(0, MAXT)
            tm = o_t < num_tokens
        # q38 P55: MAXT not a power of two (MTP k=4): pad the token axis, mask the pad
        else:
            o_t = tl.arange(0, MAXT_P2)
            tm = (o_t < num_tokens) & (o_t < MAXT)
        o_w = tl.arange(0, V)
        rows = bos + o_t
        ss = tl.load(
            part_ss
            + ((i_n * HV + i_hv) * MAXT + o_t[:, None]) * NV
            + tl.arange(0, NV)[None, :],
            mask=tm[:, None],
            other=0.0,
            cache_modifier=".cg",
        )
        rstd = tl.rsqrt(tl.sum(ss, 1) / V + eps)
        p_o = out + (rows[:, None] * HV + i_hv) * V + o_w[None, :]
        o_all = tl.load(p_o, mask=tm[:, None], other=0.0, cache_modifier=".cg").to(
            tl.float32
        )
        if ZWAIT:
            # R5-7: z comes from the side-stream z GEMV; wait until every split launch
            # so far has all its z CTAs done
            need = tl.load(zc_ptr + 1, volatile=True) * ZCTAS
            got = tl.atomic_add(zc_ptr, 0, sem="acquire", scope="gpu")
            spins = 0
            while got < need:
                _nanosleep()
                got = tl.atomic_add(zc_ptr, 0, sem="acquire", scope="gpu")
                spins += 1
                # A correct schedule cannot stall for seconds.
                if spins > 20_000_000:
                    _trap()
            z_all = tl.load(
                z + rows[:, None] * stride_z_row + i_hv * V + o_w[None, :],
                mask=tm[:, None],
                other=0.0,
                cache_modifier=".cg",
            ).to(tl.float32)
        else:
            z_all = tl.load(
                z + rows[:, None] * stride_z_row + i_hv * V + o_w[None, :],
                mask=tm[:, None],
                other=0.0,
            ).to(tl.float32)
        sigmoid_z = tl.sigmoid(z_all)
        gate = sigmoid_z if SIGMOID_GATE else z_all * sigmoid_z
        w = tl.load(norm_weight + o_w).to(tl.float32)
        tl.store(
            p_o,
            (o_all * rstd[:, None] * w[None, :] * gate).to(out.dtype.element_ty),
            mask=tm[:, None],
        )
        tl.atomic_xchg(cnt + i_n * HV + i_hv, 0)


@triton.jit
def _pick(x, idx, t, axis: tl.constexpr):
    """x[..., t, ...] along `axis` for a small static t (masked sum, exact)."""
    return tl.sum(tl.where(idx == t, x, 0.0), axis=axis)


@triton.jit
def _gdn_mtp_cf_kernel(
    mixed_qkv,
    b,
    a,
    A_log,
    dt_bias,
    state,
    state_indices,
    cu_seqlens,
    num_accepted_tokens,
    out,
    z,
    norm_weight,
    part_ss,
    cnt,
    stride_qkv_row,
    stride_b_row,
    stride_a_row,
    stride_state_slot,
    stride_indices_row,
    num_indices_per_row,
    stride_z_row,
    scale,
    eps,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    MAXT: tl.constexpr,
    TP: tl.constexpr,
    SIGMOID_GATE: tl.constexpr,
):
    """Closed-form (WY) evaluation of the same recurrence: with h0 the starting state,
    G_t the cumulative decay and R[s,t] = G_t / G_s, every quantity the sequential
    loop reduces over K is h0 k_t, h0 q_t (one pass over h0 for all tokens) or
    k_s.k_t / k_s.q_t (token x token). The per-token recurrence then only touches
    [BV] vectors: u_t = beta_t (v_t - G_t h0 k_t - sum_{s<t} R[s,t] (k_s.k_t) u_s)
    o_t = G_t h0 q_t + sum_{s<=t} R[s,t] (k_s.q_t) u_s h_t = G_t h0 + sum_{s<=t}
    R[s,t] u_s k_s^T          (stored per token) Same math as the sequential kernel
    up to fp32 rounding order.
    """
    i_v, i_n, i_hv = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    NV: tl.constexpr = V // BV
    i_h = i_hv // (HV // H)
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    num_tokens = tl.load(cu_seqlens + i_n + 1).to(tl.int64) - bos
    if num_tokens <= 0:
        return
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    o_t = tl.arange(0, TP)
    live = (o_t < num_tokens) & (o_t < MAXT)
    rows = bos + o_t
    accepted = tl.load(num_accepted_tokens + i_n).to(tl.int64)
    has_src = (accepted > 0) & (accepted <= num_indices_per_row)
    src = tl.load(
        state_indices + i_n * stride_indices_row + accepted - 1, mask=has_src, other=0
    ).to(tl.int64)
    p_state = i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    h0 = tl.load(state + src * stride_state_slot + p_state, mask=src > 0, other=0.0).to(
        tl.float32
    )  # [BV, K]
    # every token's inputs up front
    p_row = mixed_qkv + rows[:, None] * stride_qkv_row
    q = tl.load(p_row + i_h * K + o_k[None, :], mask=live[:, None], other=0.0).to(
        tl.float32
    )  # [TP, K]
    k = tl.load(p_row + (H + i_h) * K + o_k[None, :], mask=live[:, None], other=0.0).to(
        tl.float32
    )  # [TP, K]
    vt = tl.load(
        mixed_qkv
        + rows[None, :] * stride_qkv_row
        + 2 * H * K
        + i_hv * V
        + o_v[:, None],
        mask=live[None, :],
        other=0.0,
    ).to(tl.float32)  # [BV, TP]
    x = tl.load(a + rows * stride_a_row + i_hv, mask=live, other=0.0).to(
        tl.float32
    ) + tl.load(dt_bias + i_hv).to(tl.float32)
    beta = tl.sigmoid(
        tl.load(b + rows * stride_b_row + i_hv, mask=live, other=0.0).to(tl.float32)
    )  # [TP]
    neg_A = -tl.exp(tl.load(A_log + i_hv).to(tl.float32))
    logd = neg_A * tl.where(x <= 20.0, tl.log(1 + tl.exp(x)), x)  # log decay
    cl = tl.cumsum(logd, axis=0)  # [TP]
    q = q * (tl.rsqrt(tl.sum(q * q, 1) + 1e-6) * scale)[:, None]
    k = k * tl.rsqrt(tl.sum(k * k, 1) + 1e-6)[:, None]
    hk = tl.sum(h0[:, None, :] * k[None, :, :], 2)  # [BV, TP] h0 k_t
    hq = tl.sum(h0[:, None, :] * q[None, :, :], 2)  # [BV, TP] h0 q_t
    kk = tl.sum(k[:, None, :] * k[None, :, :], 2)  # [TP, TP] k_s.k_t
    kq = tl.sum(k[:, None, :] * q[None, :, :], 2)  # [TP, TP] k_s.q_t
    s_idx = o_t[:, None]
    t_idx = o_t[None, :]
    R = tl.exp(tl.where(s_idx <= t_idx, cl[None, :] - cl[:, None], 0.0))  # [s, t]
    U = tl.zeros([BV, TP], dtype=tl.float32)
    p_ss = part_ss + ((i_n * HV + i_hv) * MAXT) * NV + i_v
    for t in tl.static_range(MAXT):
        g_t = tl.exp(_pick(cl, o_t, t, 0))
        c_kk = _pick(tl.where(s_idx < t, R * kk, 0.0), t_idx, t, 1)  # [TP] over s
        c_kq = _pick(tl.where(s_idx <= t, R * kq, 0.0), t_idx, t, 1)
        w_t = g_t * _pick(hk, t_idx, t, 1) + tl.sum(U * c_kk[None, :], 1)
        u_t = (_pick(vt, t_idx, t, 1) - w_t) * _pick(beta, o_t, t, 0)
        U = tl.where(t_idx == t, u_t[:, None], U)
        o = g_t * _pick(hq, t_idx, t, 1) + tl.sum(U * c_kq[None, :], 1)
        is_live = t < num_tokens
        b_o = tl.where(src > 0, o, 0.0).to(out.dtype.element_ty)
        row = bos + t
        tl.store(out + (row * HV + i_hv) * V + o_v, b_o, mask=is_live)
        b_of = b_o.to(tl.float32)
        tl.store(p_ss + t * NV, tl.sum(b_of * b_of), mask=is_live)
        c_h = tl.where(o_t <= t, _pick(R, t_idx, t, 1), 0.0)  # [TP] over s
        h_t = g_t * h0 + tl.sum((U * c_h[None, :])[:, :, None] * k[None, :, :], 1)
        dst = tl.load(
            state_indices + i_n * stride_indices_row + t, mask=is_live, other=0
        ).to(tl.int64)
        tl.store(
            state + dst * stride_state_slot + p_state,
            h_t.to(state.dtype.element_ty),
            mask=(dst > 0) & (src > 0) & is_live,
        )
    tl.debug_barrier()
    old = tl.atomic_add(cnt + i_n * HV + i_hv, 1, sem="acq_rel", scope="gpu")
    if old == NV - 1:
        tm = o_t < num_tokens
        o_w = tl.arange(0, V)
        ss = tl.load(
            part_ss
            + ((i_n * HV + i_hv) * MAXT + o_t[:, None]) * NV
            + tl.arange(0, NV)[None, :],
            mask=tm[:, None] & (o_t < MAXT)[:, None],
            other=0.0,
            cache_modifier=".cg",
        )
        rstd = tl.rsqrt(tl.sum(ss, 1) / V + eps)
        p_o = out + (rows[:, None] * HV + i_hv) * V + o_w[None, :]
        o_all = tl.load(p_o, mask=tm[:, None], other=0.0, cache_modifier=".cg").to(
            tl.float32
        )
        z_all = tl.load(
            z + rows[:, None] * stride_z_row + i_hv * V + o_w[None, :],
            mask=tm[:, None],
            other=0.0,
        ).to(tl.float32)
        sigmoid_z = tl.sigmoid(z_all)
        gate = sigmoid_z if SIGMOID_GATE else z_all * sigmoid_z
        w = tl.load(norm_weight + o_w).to(tl.float32)
        tl.store(
            p_o,
            (o_all * rstd[:, None] * w[None, :] * gate).to(out.dtype.element_ty),
            mask=tm[:, None],
        )
        tl.atomic_xchg(cnt + i_n * HV + i_hv, 0)


@triton.jit
def _bf16_parts_dot_t(h0, xt, STATE_BF16: tl.constexpr):
    """q38 r20: h0 (the state tile [BV, K]) times xt ([K, T] bf16) with fp32
    accumulation; an fp32 state in three bf16 parts (they hold it exactly), so the
    products are exact either way.
    """
    if STATE_BF16:
        acc = tl.dot(h0, xt)
    else:
        h0f = h0.to(tl.float32)
        h_hi = h0f.to(tl.bfloat16)
        h_r = h0f - h_hi.to(tl.float32)
        h_mid = h_r.to(tl.bfloat16)
        h_lo = (h_r - h_mid.to(tl.float32)).to(tl.bfloat16)
        acc = tl.dot(h_hi, xt)
        acc = tl.dot(h_mid, xt, acc)
        acc = tl.dot(h_lo, xt, acc)
    return acc


@triton.jit
def _gdn_tree_chunk_kernel(
    mixed_qkv,
    b,
    a,
    A_log,
    dt_bias,
    state,
    state_indices,
    cu_seqlens,
    num_accepted_tokens,
    out,
    z,
    norm_weight,
    part_ss,
    cnt,
    anc_tab,
    dep_tab,
    rec,
    stride_qkv_row,
    stride_b_row,
    stride_a_row,
    stride_state_slot,
    stride_indices_row,
    num_indices_per_row,
    stride_z_row,
    scale,
    eps,
    stride_anc_r,
    stride_anc_t,
    stride_dep_r,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    MAXT: tl.constexpr,
    TP: tl.constexpr,
    DEPTH: tl.constexpr,
    DP: tl.constexpr,
    SIGMOID_GATE: tl.constexpr,
    STATE_BF16: tl.constexpr,
    TRIGGER: tl.constexpr = False,
    launch_pdl: tl.constexpr = False,
    zc_ptr=None,
    ZCTAS: tl.constexpr = 1,
    ZWAIT: tl.constexpr = False,
    ALLOW_PARTIAL: tl.constexpr = False,
):
    """q38 r20: a static tree verify in chunk form (record mode, every request a full
    tree: the caller checks). Every node's output and u come from the source state H0
    in one pass instead of a per-node recurrence. With khat the normalised k, qhat
    the normalised and scaled q, lg the log decays, Gam_t = exp(sum of lg over t's
    root path, t included) and g(s, t) = exp(sum of lg over the path strictly below s
    down to t): u_t = beta_t (v_t - Gam_t H0 khat_t - sum_{s strict ancestor of t}
    g(s, t) (khat_s . khat_t) u_s) o_t = Gam_t H0 qhat_t + sum_{s on t's root path}
    g(s, t) (qhat_t . khat_s) u_s Path coordinates: column j of node t is its
    ancestor at depth j (anc_tab; t itself from its own depth on; dep_tab = depths),
    so the decays are suffix sums along the path (exact, no difference of long sums)
    and the coefficients are gathers of the dense q.k / k.k tiles. u is solved by
    forward substitution one depth at a time (at step j every node below depth j
    subtracts its depth-j ancestor's final u), then o sums its DEPTH + 1 path terms.
    The value tiles are kept as [BV, nodes] so that these row gathers run along the
    nodes axis inside a warp. q / k / state products run on bf16 tensor cores (exact
    products, fp32 accumulation; an fp32 state in three bf16 parts); everything else
    is fp32. u, khat and the decay go to the record buffer exactly as the per-node
    kernel's record mode stores them (gdn_tree_commit unchanged). Grid, output norm
    epilogue and the PDL / z-wait contract as _gdn_mtp_kernel.
    """
    if TRIGGER:
        tl.extra.cuda.gdc_launch_dependents()
    i_v, i_n, i_hv = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    NV: tl.constexpr = V // BV
    REC: tl.constexpr = HV * V + H * K + HV
    i_h = i_hv // (HV // H)
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    num_tokens = tl.load(cu_seqlens + i_n + 1).to(tl.int64) - bos
    if num_tokens <= 0:
        return
    if num_tokens != MAXT:
        # a chain request of a large dynamic tree batch: the chain kernel computed it
        if ALLOW_PARTIAL:
            return
        # the caller dispatches this kernel only when every request is a full tree
        _trap()
    o_t = tl.arange(0, TP)
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    o_j = tl.arange(0, DP)
    tm = o_t < MAXT
    rows = bos + o_t
    accepted = tl.load(num_accepted_tokens + i_n).to(tl.int64)
    has_src = (accepted > 0) & (accepted <= num_indices_per_row)
    src = tl.load(
        state_indices + i_n * stride_indices_row + accepted - 1, mask=has_src, other=0
    ).to(tl.int64)
    p_state = i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    h0 = tl.load(state + src * stride_state_slot + p_state, mask=src > 0, other=0.0)
    neg_A = -tl.exp(tl.load(A_log + i_hv).to(tl.float32))
    bias = tl.load(dt_bias + i_hv).to(tl.float32)
    # path tables: static (one [MAXT, DP] table, request stride 0) or a dynamic tree's
    # per-request topology rows
    # (anc [R, V, DEPTH + 1], -1 below the node: the node itself is used there)
    p_anc = anc_tab + i_n * stride_anc_r
    anc = tl.load(
        p_anc + o_t[:, None] * stride_anc_t + o_j[None, :],
        mask=tm[:, None] & (o_j <= DEPTH)[None, :],
        other=-1,
    )
    anc = tl.where(anc < 0, o_t[:, None], anc)
    anc_up = tl.load(
        p_anc + o_t[:, None] * stride_anc_t + o_j[None, :] + 1,
        mask=tm[:, None] & (o_j < DEPTH)[None, :],
        other=-1,
    )
    anc_up = tl.where(anc_up < 0, o_t[:, None], anc_up)
    dep = tl.load(dep_tab + i_n * stride_dep_r + o_t, mask=tm, other=0)
    on_path = o_j[None, :] <= dep[:, None]
    above = o_j[None, :] < dep[:, None]  # column j is a strict ancestor
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    x = (
        tl.load(a + rows * stride_a_row + i_hv, mask=tm, other=0.0).to(tl.float32)
        + bias
    )
    lg = tl.where(tm, neg_A * tl.where(x <= 20.0, tl.log(1 + tl.exp(x)), x), 0.0)
    decay = tl.exp(lg)  # the per-node kernel's decay, bit for bit
    beta = tl.sigmoid(
        tl.load(b + rows * stride_b_row + i_hv, mask=tm, other=0.0).to(tl.float32)
    )
    tl.store(rec + rows * REC + HV * V + H * K + i_hv, decay, mask=tm & (i_v == 0))
    # decays along each node's path: lg of the ancestor at depth j + 1, suffix-summed =
    # log g(anc_j, t)
    xu = (
        tl.load(a + (bos + anc_up) * stride_a_row + i_hv, mask=above, other=0.0).to(
            tl.float32
        )
        + bias
    )
    lgu = tl.where(above, neg_A * tl.where(xu <= 20.0, tl.log(1 + tl.exp(xu)), xu), 0.0)
    below = tl.cumsum(lgu, axis=1, reverse=True)
    gpath = tl.where(on_path, tl.exp(below), 0.0)
    x0 = tl.load(a + bos * stride_a_row + i_hv).to(tl.float32) + bias  # the root
    lg_root = neg_A * tl.where(x0 <= 20.0, tl.log(1 + tl.exp(x0)), x0)
    gam = tl.exp(lg_root + tl.sum(tl.where(o_j[None, :] == 0, below, 0.0), 1))
    # k side (khat recorded right away), then q side; the dense [TP, TP] products die
    # once gathered
    p_qkv = mixed_qkv + rows[:, None] * stride_qkv_row
    k = tl.load(p_qkv + (H + i_h) * K + o_k[None, :], mask=tm[:, None], other=0.0)
    kf = k.to(tl.float32)
    nk = tl.rsqrt(tl.sum(kf * kf, 1) + 1e-6)
    tl.store(
        rec + rows[:, None] * REC + HV * V + i_h * K + o_k[None, :],
        kf * nk[:, None],
        mask=tm[:, None] & (i_v == 0) & (i_hv % (HV // H) == 0),
    )
    kt = tl.trans(k)
    c = tl.where(
        above,
        gpath * tl.gather(tl.dot(k, kt) * (nk[:, None] * nk[None, :]), anc, axis=1),
        0.0,
    )
    c = c * beta[:, None]
    khT = _bf16_parts_dot_t(h0, kt, STATE_BF16) * nk[None, :]  # [BV, TP]: H0 khat
    q = tl.load(p_qkv + i_h * K + o_k[None, :], mask=tm[:, None], other=0.0)
    qf = q.to(tl.float32)
    nq = tl.rsqrt(tl.sum(qf * qf, 1) + 1e-6) * scale
    e = gpath * tl.gather(tl.dot(q, kt) * (nq[:, None] * nk[None, :]), anc, axis=1)
    qhT = (
        _bf16_parts_dot_t(h0, tl.trans(q), STATE_BF16) * nq[None, :]
    )  # [BV, TP]: H0 qhat
    vT = tl.load(
        mixed_qkv
        + rows[None, :] * stride_qkv_row
        + 2 * H * K
        + i_hv * V
        + o_v[:, None],
        mask=tm[None, :],
        other=0.0,
    ).to(tl.float32)
    uT = (vT - gam[None, :] * khT) * beta[None, :]
    for j in range(DEPTH):
        a_j = tl.load(p_anc + o_t * stride_anc_t + j, mask=tm, other=-1)
        a_j = tl.where(a_j < 0, o_t, a_j)
        c_j = tl.sum(tl.where(o_j[None, :] == j, c, 0.0), 1)
        uT = uT - c_j[None, :] * tl.gather(
            uT, tl.broadcast_to(a_j[None, :], (BV, TP)), axis=1
        )
    oT = gam[None, :] * qhT
    for j in range(DEPTH + 1):
        a_j = tl.load(p_anc + o_t * stride_anc_t + j, mask=tm, other=-1)
        a_j = tl.where(a_j < 0, o_t, a_j)
        e_j = tl.sum(tl.where(o_j[None, :] == j, e, 0.0), 1)
        oT += e_j[None, :] * tl.gather(
            uT, tl.broadcast_to(a_j[None, :], (BV, TP)), axis=1
        )
    b_o = tl.where(src > 0, oT, 0.0).to(out.dtype.element_ty)
    tl.store(
        out + (rows[None, :] * HV + i_hv) * V + o_v[:, None], b_o, mask=tm[None, :]
    )
    b_of = b_o.to(tl.float32)
    p_ss = part_ss + ((i_n * HV + i_hv) * MAXT) * NV + i_v
    tl.store(p_ss + o_t * NV, tl.sum(b_of * b_of, 0), mask=tm)
    tl.store(rec + rows[None, :] * REC + i_hv * V + o_v[:, None], uT, mask=tm[None, :])
    # last-arriving value tile of this (request, head) applies the gated RMSNorm to the
    # whole head
    tl.debug_barrier()
    old = tl.atomic_add(cnt + i_n * HV + i_hv, 1, sem="acq_rel", scope="gpu")
    if old == NV - 1:
        o_w = tl.arange(0, V)
        ss = tl.load(
            part_ss
            + ((i_n * HV + i_hv) * MAXT + o_t[:, None]) * NV
            + tl.arange(0, NV)[None, :],
            mask=tm[:, None],
            other=0.0,
            cache_modifier=".cg",
        )
        rstd = tl.rsqrt(tl.sum(ss, 1) / V + eps)
        p_o = out + (rows[:, None] * HV + i_hv) * V + o_w[None, :]
        o_all = tl.load(p_o, mask=tm[:, None], other=0.0, cache_modifier=".cg").to(
            tl.float32
        )
        if ZWAIT:
            need = tl.load(zc_ptr + 1, volatile=True) * ZCTAS
            got = tl.atomic_add(zc_ptr, 0, sem="acquire", scope="gpu")
            spins = 0
            while got < need:
                _nanosleep()
                got = tl.atomic_add(zc_ptr, 0, sem="acquire", scope="gpu")
                spins += 1
                if spins > 20_000_000:
                    _trap()
            z_all = tl.load(
                z + rows[:, None] * stride_z_row + i_hv * V + o_w[None, :],
                mask=tm[:, None],
                other=0.0,
                cache_modifier=".cg",
            ).to(tl.float32)
        else:
            z_all = tl.load(
                z + rows[:, None] * stride_z_row + i_hv * V + o_w[None, :],
                mask=tm[:, None],
                other=0.0,
            ).to(tl.float32)
        sigmoid_z = tl.sigmoid(z_all)
        gate = sigmoid_z if SIGMOID_GATE else z_all * sigmoid_z
        w = tl.load(norm_weight + o_w).to(tl.float32)
        tl.store(
            p_o,
            (o_all * rstd[:, None] * w[None, :] * gate).to(out.dtype.element_ty),
            mask=tm[:, None],
        )
        tl.atomic_xchg(cnt + i_n * HV + i_hv, 0)


@triton.jit
def _gdn_tree_commit_kernel(
    state_ref,
    state_tab,
    rec_tab,
    state_indices,
    cu_seqlens,
    num_accepted_tokens,
    path,
    num_sampled,
    stride_state_slot,
    stride_indices_row,
    num_indices_per_row,
    stride_path_row,
    rec_rows,
    H: tl.constexpr,
    HV: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BV: tl.constexpr,
    MAXT: tl.constexpr,
):
    """q38 r19 lever 4: grid (V / BV, requests, layers x HV). Folds request i_n's
    accepted root path (path[i_n, :a+1], node 0 = root) into its source state with
    the layer's records; stores the state in the last accepted node's column. Same
    skip rules as the verify kernel's record mode (it stored the states itself
    otherwise).
    """
    i_v, i_n, i_lh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_l = i_lh // HV
    i_hv = i_lh % HV
    i_h = i_hv // (HV // H)
    REC: tl.constexpr = HV * V + H * K + HV
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    num_tokens = tl.load(cu_seqlens + i_n + 1).to(tl.int64) - bos
    if (num_tokens != MAXT) | (bos + MAXT > rec_rows):
        return
    accepted = tl.load(num_accepted_tokens + i_n).to(tl.int64)
    has_src = (accepted > 0) & (accepted <= num_indices_per_row)
    src = tl.load(
        state_indices + i_n * stride_indices_row + accepted - 1, mask=has_src, other=0
    ).to(tl.int64)
    a1 = tl.load(num_sampled + i_n)
    if (a1 < 1) | (a1 > MAXT):
        # nothing accepted (e.g. a request still chunk-prefilling: the sampler reports
        # 0)
        return
    last = tl.load(path + i_n * stride_path_row + a1 - 1).to(tl.int64)
    if (last < 0) | (last >= MAXT):
        return
    dst = tl.load(state_indices + i_n * stride_indices_row + last).to(tl.int64)
    if (src <= 0) | (dst <= 0):
        return
    state = tl.load(state_tab + i_l).to(tl.pointer_type(state_ref.dtype.element_ty))
    rec = tl.load(rec_tab + i_l).to(tl.pointer_type(tl.float32))
    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    p_state = i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    h = tl.load(state + src * stride_state_slot + p_state).to(tl.float32)
    for j in tl.static_range(MAXT):
        if j < a1:
            p_rec = (
                rec
                + (bos + tl.load(path + i_n * stride_path_row + j).to(tl.int64)) * REC
            )
            g = tl.load(p_rec + HV * V + H * K + i_hv)
            u = tl.load(p_rec + i_hv * V + o_v)
            k = tl.load(p_rec + HV * V + i_h * K + o_k)
            h = h * g
            h = tl.fma(
                tl.broadcast_to(u[:, None], (BV, K)),
                tl.broadcast_to(k[None, :], (BV, K)),
                h,
            )
    tl.store(
        state + dst * stride_state_slot + p_state, h.to(state_ref.dtype.element_ty)
    )


# q38 r19 lever 4: rows of the verify batch a tree request must fit in to record
# (Q38_TREE_GDN_RECORD_ROWS)
REC_ROWS = int(os.environ.get("Q38_TREE_GDN_RECORD_ROWS", "64"))


def tree_record_buffer(H: int, HV: int, K: int, V: int, device) -> torch.Tensor:
    """A GDN layer's record buffer for record mode: [REC_ROWS, HV * V + H * K + HV] fp32
    (u, normalised k, decay per verify row). The layer owns it (allocate once, before
    any graph capture uses it).
    """
    return torch.empty(
        REC_ROWS, HV * V + H * K + HV, device=device, dtype=torch.float32
    )


_COMMIT_TAB = {}


def gdn_tree_commit(
    states,
    records,
    cu_seqlens: torch.Tensor,
    state_indices: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    path: torch.Tensor,
    num_sampled: torch.Tensor,
    num_requests: int,
    bv: int = 16,
) -> None:
    """q38 r19 lever 4: after a tree verify whose GDN layers ran in record mode, fold
    every tree request's accepted path (path [>= requests, depth + 1] node per depth,
    num_sampled [>= requests] = accepted nodes incl. the root) into its source state,
    for every layer in one launch. states / records: the recording layers' state
    tensors (their current kv_cache) and record buffers, same order, all of ONE
    KV-cache group; cu_seqlens / state_indices / num_accepted_tokens: that group's
    GDN spec-decode metadata (the groups have their own state slots). Must run before
    the next forward that reads the states.
    """
    if not states or num_requests == 0:
        return
    key = tuple(t.data_ptr() for t in states) + tuple(r.data_ptr() for r in records)
    tab = _COMMIT_TAB.get(key)
    if tab is None:
        s0, r0 = states[0], records[0]
        for st, r in zip(states, records):
            if (
                st.shape[1:] != s0.shape[1:]
                or st.stride() != s0.stride()
                or st.dtype != s0.dtype
                or r.shape != r0.shape
            ):
                raise ValueError(
                    "gdn_tree_commit: the recording GDN layers' "
                    "states / records differ in shape / layout"
                )
        dev = s0.device
        tab = _COMMIT_TAB[key] = (
            torch.tensor([t.data_ptr() for t in states], dtype=torch.int64, device=dev),
            torch.tensor(
                [r.data_ptr() for r in records], dtype=torch.int64, device=dev
            ),
        )
    st_tab, rec_tab = tab
    s0, r0 = states[0], records[0]
    HV, V, K = s0.shape[1:]
    H = (r0.shape[1] - HV * V - HV) // K
    _gdn_tree_commit_kernel[(V // bv, num_requests, st_tab.numel() * HV)](
        s0,
        st_tab,
        rec_tab,
        state_indices,
        cu_seqlens,
        num_accepted_tokens,
        path,
        num_sampled,
        s0.stride(0),
        state_indices.stride(0),
        state_indices.shape[1],
        path.stride(0),
        r0.shape[0],
        H=H,
        HV=HV,
        K=K,
        V=V,
        BV=bv,
        MAXT=state_indices.shape[1],
        num_warps=4,
    )


_WS = {}


def tree_parents(parents, maxt: int) -> tuple | None:
    """q38 r19: the kernel's PARENTS constexpr for a static draft tree (parent node per
    node, depth-first pre-order, root first with parent -1, parent < child), or None
    when there is no tree or the tree is a chain: a chain then compiles and runs
    exactly the kernel it did before trees existed.
    """
    if parents is None:
        return None
    parents = tuple(int(p) for p in parents)
    if (
        len(parents) != maxt
        or parents[0] != -1
        or any(not 0 <= p < i for i, p in enumerate(parents) if i)
    ):
        raise ValueError(
            f"gdn_mtp_decode: parents {parents} is "
            f"not a pre-order tree of {maxt} nodes "
            "(root first with parent -1, parent < child)"
        )
    if all(p == i - 1 for i, p in enumerate(parents)):
        return None
    return parents


def tree_parent_kw(tree_parent, maxt: int, device) -> dict:
    """q38 r19 dynamic trees: the kernel arguments of the run-time-parents mode for
    `tree_parent` (int32 [rows, maxt], row n = request n's parent per node), {} for
    None.
    """
    if tree_parent is None:
        return {}
    if (
        tree_parent.dim() != 2
        or tree_parent.size(1) != maxt
        or tree_parent.dtype != torch.int32
        or tree_parent.stride(1) != 1
        or tree_parent.device != device
    ):
        raise ValueError(
            "gdn_mtp_decode: tree_parent must be int32 "
            f"[rows, {maxt}] with unit column stride on "
            f"{device}, got {tree_parent.dtype} "
            f"{tuple(tree_parent.shape)} stride {tree_parent.stride()} "
            f"on {tree_parent.device}"
        )
    return {
        "RT_TREE": True,
        "tree_parent": tree_parent,
        "stride_tree_row": tree_parent.stride(0),
    }


# q38 r20: static tree verifies in record mode whose requests are all full trees run the
# chunk-form kernel
# (_gdn_tree_chunk_kernel); its value tile and warps
_TREE_CHUNK = os.environ.get("Q38_GDN_TREE_CHUNK", "0") == "1"
_TREE_CHUNK_BV = int(os.environ.get("Q38_GDN_TREE_CHUNK_BV", "32"))
_TREE_CHUNK_WARPS = int(os.environ.get("Q38_GDN_TREE_CHUNK_WARPS", "4"))
_ANC = {}


def tree_ancestors(parents: tuple, device) -> tuple:
    """q38 r20: the chunk kernel's path tables of a static pre-order tree: (int32
    [nodes, DP] tensor, row t = t's ancestor at depth 0 .. depth(t) then t itself;
    int32 [nodes] depths; the tree depth; DP = the next power of two above the
    depth). Cached: the first call (eager warm-up) allocates.
    """
    key = (parents, device)
    hit = _ANC.get(key)
    if hit is None:
        depth, paths = [], []
        for t, p in enumerate(parents):
            depth.append(depth[p] + 1 if p >= 0 else 0)
            paths.append((paths[p] if p >= 0 else []) + [t])
        dmax = max(depth)
        dp = triton.next_power_of_2(dmax + 1)
        tab = [pth + [t] * (dp - len(pth)) for t, pth in enumerate(paths)]
        hit = _ANC[key] = (
            torch.tensor(tab, dtype=torch.int32, device=device),
            torch.tensor(depth, dtype=torch.int32, device=device),
            dmax,
            dp,
        )
    return hit


def gdn_mtp_decode(
    mixed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    state_indices,
    cu_seqlens,
    num_accepted_tokens,
    state,
    output_gate,
    norm_weight,
    out,
    scale,
    norm_eps,
    output_gate_activation,
    bv: int = 16,
    num_warps: int = 4,
    cf: bool = False,
    parents: tuple | None = None,
    tree_parent: torch.Tensor | None = None,
    record: torch.Tensor | None = None,
    tree_full: bool = False,
    tree_anc: torch.Tensor | None = None,
    tree_depth: torch.Tensor | None = None,
):
    """Drop-in for ops.fused_gdn_decode_post_conv_mtp (same arguments / result).

    parents (q38 r19 tree verify): parent node of each of the state_indices.shape[1]
    nodes of a static draft tree in depth-first pre-order (parents[0] = -1, parent <
    child); a request with that many rows is the tree in node order (a request with
    fewer rows is a chain). Node t starts from its parent's fp32 state (the root from
    the source state, column num_accepted_tokens - 1) and stores its state to column
    t, so node t's output and state equal a chain run over t's root path. None or a
    chain: the chain kernel, unchanged.

    tree_parent (q38 r19 dynamic trees, instead of parents): int32 tensor [rows,
    state_indices.shape[1]], row n = the parent of each node of request n's tree
    (root -1, topological: parent < child; any order, not only pre-order), read at
    run time (one topology per request and step, CUDA-graph safe). Same per-node
    semantics as `parents` (a request with fewer rows than nodes is a chain; rows of
    requests with no query tokens are not read).

    record (q38 r19 lever 4, with parents or tree_parent): the layer's
    tree_record_buffer; full tree requests whose rows fit it record their nodes
    instead of storing their states, and gdn_tree_commit must fold the accepted paths
    after sampling (module docstring).

    tree_full (q38 r20, with parents and record): every request of the batch has all
    its tree rows (the caller knows from its metadata, e.g. a uniform spec-decode
    batch); then the chunk-form kernel may run (Q38_GDN_TREE_CHUNK=1). tree_anc /
    tree_depth (q38 r20, with tree_parent): the dynamic tree's topology rows
    (TreeTopology.anc [R, V, D + 1] int32, -1 below the node; .depth [R, V]); with
    them the chunk-form kernel also runs dynamic trees.
    """
    HV, V = out.shape[-2:]
    K = state.shape[-1]
    H = (mixed_qkv.shape[-1] - HV * V) // (2 * K)
    num_requests = cu_seqlens.numel() - 1
    maxt = state_indices.shape[1]
    if parents is not None and tree_parent is not None:
        raise ValueError(
            "gdn_mtp_decode: give either static parents "
            "or the run-time tree_parent, not both"
        )
    tree = tree_parents(parents, maxt)
    rt_kw = tree_parent_kw(tree_parent, maxt, out.device)
    if (tree is not None or rt_kw) and cf:
        raise NotImplementedError(
            "gdn_mtp_decode: the closed-form variant (cf=True) has no tree mode"
        )
    rec_kw = {}
    if record is not None and (tree is not None or rt_kw):
        if (
            record.dtype != torch.float32
            or record.shape[1] != HV * V + H * K + HV
            or not record.is_contiguous()
        ):
            raise ValueError(
                "gdn_mtp_decode: record must be a contiguous "
                f"fp32 [rows, {HV * V + H * K + HV}] buffer"
            )
        rec_kw = {"RECORD": True, "rec": record, "rec_rows": record.shape[0]}
    assert (
        mixed_qkv.stride(1) == 1
        and a.stride(1) == b.stride(1) == 1
        and out.is_contiguous()
    )
    assert state.stride(1) == V * K and state.stride(2) == K and state.stride(3) == 1
    assert (
        output_gate.stride(2) == 1
        and output_gate.stride(1) == V
        and norm_weight.numel() == V
    )
    assert output_gate_activation in ("silu", "sigmoid") and V % bv == 0
    key = (out.device, HV, V // bv, maxt)
    ws = _WS.get(key)
    if ws is None or ws[1].numel() < num_requests * HV:
        n = max(num_requests, 64)
        ws = _WS[key] = (
            torch.empty(
                n * HV * maxt * (V // bv), device=out.device, dtype=torch.float32
            ),
            torch.zeros(n * HV, device=out.device, dtype=torch.int32),
        )
    part_ss, cnt = ws
    args = (
        mixed_qkv,
        b,
        a,
        A_log,
        dt_bias,
        state,
        state_indices,
        cu_seqlens,
        num_accepted_tokens,
        out,
        output_gate,
        norm_weight,
        part_ss,
        cnt,
        mixed_qkv.stride(0),
        b.stride(0),
        a.stride(0),
        state.stride(0),
        state_indices.stride(0),
        state_indices.shape[1],
        output_gate.stride(0),
        scale,
        norm_eps,
    )
    kw = dict(
        H=H,
        HV=HV,
        K=K,
        V=V,
        BV=bv,
        MAXT=maxt,
        SIGMOID_GATE=output_gate_activation == "sigmoid",
        num_warps=num_warps,
    )
    dyn_tab = bool(rt_kw) and tree_anc is not None and tree_depth is not None
    # q38 r20: the per-node kernel's dynamic mode keeps every node state live and
    # selects among them (V^2 selects of
    # state tiles: beyond 32 nodes it takes hours to compile), so a large dynamic tree
    # always takes the chunk path; a
    # batch with chain requests (fewer rows) runs the chain kernel first and the chunk
    # kernel over the full trees
    big_dyn = dyn_tab and maxt > 32
    if big_dyn and not (
        _TREE_CHUNK
        and rec_kw
        and num_requests * maxt <= record.shape[0]
        and maxt <= 64
        and V % _TREE_CHUNK_BV == 0
    ):
        raise RuntimeError(
            f"gdn_mtp_decode: a {maxt}-node dynamic tree "
            "needs the chunk path (Q38_GDN_TREE_CHUNK=1, "
            f"Q38_TREE_GDN_RECORD=1, Q38_TREE_GDN_RECORD_ROWS >= requests x nodes = "
            f"{num_requests * maxt}; record rows "
            f"{None if record is None else record.shape[0]})"
        )
    if (
        _TREE_CHUNK
        and (tree_full or big_dyn)
        and (tree is not None or dyn_tab)
        and rec_kw
        and num_requests * maxt <= record.shape[0]
        and maxt <= 64
        and mixed_qkv.dtype == torch.bfloat16
        and state.dtype in (torch.bfloat16, torch.float32)
        and V % _TREE_CHUNK_BV == 0
    ):
        # q38 r20: every request a full tree whose rows fit the record buffer: the
        # chunk-form kernel
        if tree is not None:
            anc_tab, dep_tab, depth, dp = tree_ancestors(tree, out.device)
            tab_strides = (0, dp, 0)
        else:
            assert (
                tree_anc.dtype == tree_depth.dtype == torch.int32
                and tree_anc.shape[1] == maxt
            )
            assert tree_anc.stride(2) == 1 and tree_depth.stride(1) == 1
            anc_tab, dep_tab = tree_anc, tree_depth
            depth = tree_anc.shape[2] - 1
            dp = triton.next_power_of_2(depth + 1)
            tab_strides = (tree_anc.stride(0), tree_anc.stride(1), tree_depth.stride(0))
        bvc = _TREE_CHUNK_BV
        key = (out.device, HV, V // bvc, maxt)
        ws = _WS.get(key)
        if ws is None or ws[1].numel() < num_requests * HV:
            n = max(num_requests, 64)
            ws = _WS[key] = (
                torch.empty(
                    n * HV * maxt * (V // bvc), device=out.device, dtype=torch.float32
                ),
                torch.zeros(n * HV, device=out.device, dtype=torch.int32),
            )
        partial = big_dyn and not tree_full
        if partial:
            # chain requests in a large dynamic tree batch: every request as a chain
            # first (exact for the chains,
            # whose states it stores); the full trees' rows of state_indices point at
            # slot 0 (the null block) for it,
            # so their source state stays intact for the chunk kernel, which then
            # overwrites their outputs (their
            # states come from the records at commit time)
            _zsplit().zsplit_join(output_gate)
            lens = cu_seqlens[1 : num_requests + 1] - cu_seqlens[:num_requests]
            idx_chain = torch.where(
                (lens == maxt)[:, None], torch.zeros_like(state_indices), state_indices
            )
            chain_args = list(args)
            chain_args[6], chain_args[18] = idx_chain, idx_chain.stride(0)
            _gdn_mtp_kernel[(V // bv, num_requests, HV)](
                *chain_args,
                TRIGGER=False,
                **kw,
                **({"launch_pdl": True} if _PDL else {}),
                **(
                    {"MAXT_P2": triton.next_power_of_2(maxt)}
                    if maxt & (maxt - 1)
                    else {}
                ),
            )
            zs = None
        else:
            zs = _zsplit().zsplit_take(output_gate)
        _gdn_tree_chunk_kernel[(V // bvc, num_requests, HV)](
            mixed_qkv,
            b,
            a,
            A_log,
            dt_bias,
            state,
            state_indices,
            cu_seqlens,
            num_accepted_tokens,
            out,
            output_gate,
            norm_weight,
            ws[0],
            ws[1],
            anc_tab,
            dep_tab,
            record,
            mixed_qkv.stride(0),
            b.stride(0),
            a.stride(0),
            state.stride(0),
            state_indices.stride(0),
            state_indices.shape[1],
            output_gate.stride(0),
            scale,
            norm_eps,
            *tab_strides,
            H=H,
            HV=HV,
            K=K,
            V=V,
            BV=bvc,
            MAXT=maxt,
            TP=max(16, triton.next_power_of_2(maxt)),
            DEPTH=depth,
            DP=dp,
            SIGMOID_GATE=output_gate_activation == "sigmoid",
            STATE_BF16=state.dtype == torch.bfloat16,
            TRIGGER=_TRIGGER,
            num_warps=_TREE_CHUNK_WARPS,
            ALLOW_PARTIAL=partial,
            **({"launch_pdl": True} if _PDL else {}),
            **({"zc_ptr": zs[0], "ZCTAS": zs[1], "ZWAIT": True} if zs else {}),
        )
        if _TRIGGER:
            _arm_resident()
        return out
    if cf:
        _zsplit().zsplit_join(
            output_gate
        )  # R5-7: this variant has no counter wait -> stream-join a split z GEMV
        _gdn_mtp_cf_kernel[(V // bv, num_requests, HV)](
            *args, TP=max(2, triton.next_power_of_2(maxt)), **kw
        )
    else:
        zs = _zsplit().zsplit_take(output_gate)
        _gdn_mtp_kernel[(V // bv, num_requests, HV)](
            *args,
            TRIGGER=_TRIGGER,
            **kw,
            **({"launch_pdl": True} if _PDL else {}),
            **({"zc_ptr": zs[0], "ZCTAS": zs[1], "ZWAIT": True} if zs else {}),
            **({"MAXT_P2": triton.next_power_of_2(maxt)} if maxt & (maxt - 1) else {}),
            **({"PARENTS": tree} if tree is not None else {}),
            **rt_kw,
            **rec_kw,
        )
        if _TRIGGER:
            _arm_resident()
    return out


def _arm_resident():
    try:
        from . import q38_resgemv
    except ImportError:
        import q38_resgemv
    q38_resgemv.arm()


def _zsplit():
    try:
        from . import q38_mxfp8_gemv
    except ImportError:
        import q38_mxfp8_gemv
    return q38_mxfp8_gemv
