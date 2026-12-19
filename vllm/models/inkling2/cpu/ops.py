# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""PyTorch reference implementations of the Inkling2 Triton/CUDA ops.

Each function mirrors the semantics (and, where cheap, the rounding points)
of the op of the same name in `vllm/models/inkling2/nvidia/ops/`. All math
is fp32; outputs are rounded once to their storage dtype, as the kernels do.
Written for correctness on CPU, not speed.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# GEMM
# ---------------------------------------------------------------------------


def linear(
    x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor | None = None
) -> torch.Tensor:
    """ops.linear.linear: bf16 `x @ weight.T` (fp32 accumulate)."""
    if out is not None:
        return torch.mm(x, weight.t(), out=out)
    return F.linear(x, weight)


def linear_k_groups(
    x: torch.Tensor,
    weight: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """ops.linear.linear_k_groups: `x @ weight.T + bias` with fp32
    accumulation; `bias` is added before the output cast."""
    out = x.float() @ weight.float().t()
    if bias is not None:
        out = out + bias.float()
    return out.to(out_dtype)


# ---------------------------------------------------------------------------
# Norms / AttnRes / loop blending
# ---------------------------------------------------------------------------


def rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """ops.norm.rms_norm: fp32 RMSNorm over the last dim."""
    xf = x.float()
    y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    y = y * weight.float()
    return y.to(out_dtype or x.dtype)


def compute_log_scaling_tau(
    positions: torch.Tensor, n_floor: int, alpha: float
) -> torch.Tensor:
    """fp32 `1 + alpha * log(max((positions + 1) / n_floor, 1))`."""
    ratio = torch.clamp((positions + 1).float() * (1.0 / n_floor), min=1.0)
    return 1.0 + alpha * torch.log(ratio)


def attn_res(
    stack: torch.Tensor,
    last: torch.Tensor,
    addend: torch.Tensor | None,
    queries: torch.Tensor,
    norm_weight: torch.Tensor | None,
    norm_eps: float,
    normalize_values: bool,
    eps: float = 1e-6,
) -> torch.Tensor:
    """ops.attn_res.attn_res: softmax mix of `[*stack, last (+ addend)]`.

    Sources are scored `(q . x_n) * rsqrt(mean(x_n^2) + eps)`; values are
    RMS-normalized when `normalize_values`. Returns `(Q, T, D)` in
    `last.dtype` after the per-query RMSNorm, or fp32 without `norm_weight`.
    """
    lastf = last.float()
    if addend is not None:
        lastf = lastf + addend.float()
    sources = torch.cat([stack.float(), lastf.unsqueeze(0)], 0)  # (N, T, D)
    d = sources.shape[-1]
    rstd = torch.rsqrt(sources.square().sum(-1) * (1.0 / d) + eps)  # (N, T)
    q = queries.float()  # (Q, D)
    logits = torch.einsum("qd,ntd->qnt", q, sources) * rstd.unsqueeze(0)
    probs = torch.softmax(logits, dim=1)  # over sources
    if normalize_values:
        probs = probs * rstd.unsqueeze(0)
    mix = torch.einsum("qnt,ntd->qtd", probs, sources)  # (Q, T, D)
    if norm_weight is None:
        return mix
    out_rstd = torch.rsqrt(mix.square().mean(-1, keepdim=True) + norm_eps)
    mix = mix * out_rstd * norm_weight.float().unsqueeze(1)
    return mix.to(last.dtype)


def pair_rms_norm(dest: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """bf16 `(S, T, 2D)` `[rms(dest), rms(message)]`, weightless, eps 1e-6."""
    dest = dest.expand_as(message).float()
    message = message.float()
    d_n = dest * torch.rsqrt(dest.square().mean(-1, keepdim=True) + 1e-6)
    m_n = message * torch.rsqrt(message.square().mean(-1, keepdim=True) + 1e-6)
    return torch.cat([d_n, m_n], -1).to(torch.bfloat16)


def blend_rms_norm(
    dest: torch.Tensor,
    message: torch.Tensor,
    gain_forget: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
) -> torch.Tensor:
    """bf16 RMSNorm of `(1 - tanh(forget)) * dest + tanh(gain) * message`."""
    d = message.shape[-1]
    dest = dest.expand_as(message).float()
    gain = torch.tanh(gain_forget[..., :d].float())
    forget = torch.tanh(gain_forget[..., d:].float())
    x = (1.0 - forget) * dest + gain * message.float()
    y = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + norm_eps)
    y = y * norm_weight.float().unsqueeze(1)
    return y.to(torch.bfloat16)


# ---------------------------------------------------------------------------
# Paged conv-state helpers
# ---------------------------------------------------------------------------


def _token_meta(positions, seq_idx, slot_mapping, query_start):
    t = positions.shape[0]
    rows = torch.arange(t, dtype=torch.int64)
    return (
        positions.long(),
        seq_idx[:t].long(),
        slot_mapping[:t].long(),
        query_start[:t].long(),
        rows,
    )


def _gather_taps(
    x: torch.Tensor,  # (T, C), already rounded to the cache dtype
    cache: torch.Tensor,  # (B, H, N, Dc)
    block_table: torch.Tensor,
    pos,
    req,
    slot,
    qstart,
    rows,
    lag: int,
    offset: int,
    width: int,
) -> torch.Tensor:
    """fp32 `(T, C)` inputs at `pos - lag`: from `x` inside this forward,
    from the paged cache before it, zero before position 0 / for padding."""
    t, c = x.shape
    heads, n = cache.shape[1], cache.shape[2]
    valid = slot >= 0
    src = pos - lag
    row = rows - lag
    in_win = valid & (src >= 0)
    intra = in_win & (row >= qstart)
    cached = in_win & (row < qstart)
    out = torch.zeros((t, c), dtype=torch.float32)
    if bool(intra.any()):
        idx = intra.nonzero().squeeze(1)
        out[idx] = x[row[idx]].float()
    if bool(cached.any()):
        idx = cached.nonzero().squeeze(1)
        s = src[idx]
        lblk = torch.clamp(s // n, max=block_table.shape[1] - 1)
        blk = block_table[req[idx], lblk].long()
        vals = cache[blk, :, s % n, offset : offset + width]  # (k, H, width)
        out[idx] = vals.reshape(idx.numel(), heads * width).float()
    return out


def _store_cache(x, cache, slot, offset, width):
    valid = slot >= 0
    if not bool(valid.any()):
        return
    idx = valid.nonzero().squeeze(1)
    s = slot[idx]
    n, heads = cache.shape[2], cache.shape[1]
    cache[s // n, :, s % n, offset : offset + width] = (
        x[idx].view(idx.numel(), heads, width).to(cache.dtype)
    )


def conv_taps(
    x: torch.Tensor,
    cache: torch.Tensor,
    positions,
    block_table,
    seq_idx,
    slot_mapping,
    query_start,
    offset: int,
    width: int,
    *,
    static_weight: torch.Tensor | None = None,  # (C, W), oldest tap first
    dyn_static: torch.Tensor | None = None,  # (W, C), newest tap first
    dyn_delta: torch.Tensor | None = None,  # (T, H_conv, W) per-token deltas
    head_dim: int = 1,
) -> torch.Tensor:
    """Write `x` to the conv-state stream and return the fp32 conv
    `(taps + x[t]) * scale` (static `(W + 1)**-0.5`, dynamic
    `(2W + 1)**-0.5`), matching ops.sconv._conv."""
    pos, req, slot, qstart, rows = _token_meta(
        positions, seq_idx, slot_mapping, query_start
    )
    xc = x.to(cache.dtype)
    t, c = xc.shape
    # Per-lag tap weights `(T or 1, C)`: lag `l` multiplies `x[t - l]`.
    if dyn_static is not None:
        assert dyn_delta is not None and static_weight is None
        w = dyn_static.shape[0]
        lag_weights = [
            dyn_static[lag].float().unsqueeze(0)
            + dyn_delta[:, :, lag].float().repeat_interleave(head_dim, dim=1)
            for lag in range(w)
        ]
        scale = (2 * w + 1) ** -0.5
    else:
        assert static_weight is not None
        w = static_weight.shape[1]
        lag_weights = [
            static_weight[:, w - 1 - lag].to(cache.dtype).float().unsqueeze(0)
            for lag in range(w)
        ]
        scale = (w + 1) ** -0.5
    acc = torch.zeros((t, c), dtype=torch.float32)
    for lag, wt in enumerate(lag_weights):
        tap = _gather_taps(
            xc, cache, block_table, pos, req, slot, qstart, rows, lag, offset, width
        )
        acc = acc + tap * wt
    _store_cache(xc, cache, slot, offset, width)
    return (acc + xc.float()) * scale


def short_conv(
    x,
    weight,
    cache,
    positions,
    block_table,
    seq_idx,
    slot_mapping,
    query_start,
    stream_offset,
    stream_width,
    addend=None,
    residual=None,
    out=None,
):
    """ops.sconv.short_conv: static conv; with `addend`,
    `(residual + addend) + y` in fp32."""
    y = conv_taps(
        x,
        cache,
        positions,
        block_table,
        seq_idx,
        slot_mapping,
        query_start,
        stream_offset,
        stream_width,
        static_weight=weight,
    ).to(cache.dtype)
    if addend is not None:
        acc = addend.float()
        if residual is not None:
            acc = residual.float() + acc
        y = (acc + y.float()).to(cache.dtype)
    if out is None:
        return y
    out.copy_(y)
    return out


def conv_mix(
    x,
    conv_weight,
    cache,
    positions,
    block_table,
    seq_idx,
    slot_mapping,
    query_start,
    stream_offset,
    stream_width,
    conv_out,
    residual,
    addend,
    stack,
    last,
    queries,
    norm_weight,
    norm_eps,
    eps=1e-6,
    sp=None,
    halo=0,
    prefix_align=0,
):
    """ops.conv_mix.conv_mix (non-seq-parallel fallback path)."""
    assert sp is None and halo == 0
    short_conv(
        x,
        conv_weight,
        cache,
        positions,
        block_table,
        seq_idx,
        slot_mapping,
        query_start,
        stream_offset,
        stream_width,
        addend,
        residual,
        conv_out,
    )
    return attn_res(
        stack,
        conv_out if last is None else last,
        None if last is None else conv_out,
        queries,
        norm_weight,
        norm_eps,
        True,
        eps,
    )


# ---------------------------------------------------------------------------
# Attention
# ---------------------------------------------------------------------------


def l2_clip(x, scale, threshold, eps=1e-6, tau=None):
    """Per-head L2 clip of `x * scale` (`(T, H, D)`); with `tau`, the
    clipped value is rounded to bf16, then scaled by the fp32 tau."""
    y = x.float() * scale.float()
    norm = y.square().sum(-1, keepdim=True).sqrt()
    y = y * torch.clamp(threshold / (norm + eps), max=1.0)
    if tau is not None:
        y = y.to(x.dtype).float() * tau.view(-1, 1, 1)
    return y.to(x.dtype)


def rel_attention(
    q: torch.Tensor,  # (Tq, Hq, D) bf16, clipped (and tau-scaled)
    rel: torch.Tensor,  # (Tq, Hq, E) fp32 bias for distances [0, E)
    key_cache: torch.Tensor,  # (B, N, H, D)
    value_cache: torch.Tensor,
    block_row: torch.Tensor,  # (max_blocks,)
    seq_len: int,
    softmax_scale: float,
    window: int,  # 0: full attention
    q_chunk: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One request's relative-bias attention over its paged KV.

    Logits are `(q . k) * scale + bias[dist]` (bias for `dist < E`),
    visible for `0 <= dist` (and `dist < window`). Returns fp32 `out`
    `(Tq, Hq, D)` and natural-log `lse` `(Tq, Hq)`."""
    tq, hq, d = q.shape
    e = rel.shape[-1]
    n = key_cache.shape[1]
    hkv = key_cache.shape[2]
    group = hq // hkv
    past = seq_len - tq
    out = torch.empty((tq, hq, d), dtype=torch.float32)
    lse = torch.empty((tq, hq), dtype=torch.float32)
    for c0 in range(0, tq, q_chunk):
        c1 = min(c0 + q_chunk, tq)
        pos_lo, pos_hi = past + c0, past + c1 - 1
        k_lo = max(pos_lo - (window - 1), 0) if window > 0 else 0
        k_hi = pos_hi + 1
        b_lo, b_hi = k_lo // n, (k_hi + n - 1) // n
        blocks = block_row[b_lo:b_hi].long()
        kk = key_cache[blocks].reshape(-1, hkv, d)
        vv = value_cache[blocks].reshape(-1, hkv, d)
        start = b_lo * n
        kk = kk[k_lo - start : k_hi - start].float()  # (L, Hkv, D)
        vv = vv[k_lo - start : k_hi - start].float()
        if group > 1:
            kk = kk.repeat_interleave(group, dim=1)
            vv = vv.repeat_interleave(group, dim=1)
        qc = q[c0:c1].float()  # (Tc, Hq, D)
        s = torch.einsum("thd,lhd->htl", qc, kk) * softmax_scale  # (Hq, Tc, L)
        pos = torch.arange(pos_lo, pos_hi + 1).view(-1, 1)
        keys = torch.arange(k_lo, k_hi).view(1, -1)
        dist = pos - keys  # (Tc, L)
        visible = dist >= 0
        if window > 0:
            visible &= dist < window
        in_ext = visible & (dist < e)
        idx = dist.clamp(0, e - 1).unsqueeze(0).expand(hq, -1, -1)  # (Hq,Tc,L)
        bias = torch.gather(rel[c0:c1].permute(1, 0, 2), 2, idx)
        s = s + torch.where(in_ext.unsqueeze(0), bias, 0.0)
        s = s.masked_fill(~visible.unsqueeze(0), float("-inf"))
        m = s.amax(-1, keepdim=True)
        m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
        p = torch.exp(s - m)
        denom = p.sum(-1, keepdim=True)
        o = torch.einsum("htl,lhd->thd", p, vv)
        safe = torch.where(denom > 0, denom, torch.ones_like(denom))
        out[c0:c1] = o / safe.permute(1, 0, 2)
        chunk_lse = (m + torch.log(safe)).squeeze(-1)  # (Hq, Tc)
        chunk_lse = torch.where(
            denom.squeeze(-1) > 0, chunk_lse, torch.full_like(chunk_lse, float("-inf"))
        )
        lse[c0:c1] = chunk_lse.t()
    return out, lse


# ---------------------------------------------------------------------------
# MoE
# ---------------------------------------------------------------------------


def select_experts(x, gate_weight, gate_bias, topk: int, route_scale: float):
    """Top-k ids `(T, k)` by `sigmoid(logit) + bias` and renormalized
    sigmoid routing weights `* route_scale` (ops.moe._select_experts)."""
    logits = x.float() @ gate_weight.float().t()  # (T, E)
    selection = torch.sigmoid(logits) + gate_bias.float()
    ids = torch.topk(selection, topk, dim=-1, sorted=True).indices
    selected = logits.gather(1, ids)
    weights = torch.softmax(F.logsigmoid(selected), dim=-1) * route_scale
    return ids, weights


def softcap(x: torch.Tensor, cap: float) -> torch.Tensor:
    return cap * torch.tanh(x / cap) if cap > 0 else x


def situ(gate_up_halves, gamma, gate_cap, up_cap):
    """bf16 `softcap(g, gate_cap) * sigmoid(g) * softcap(u, up_cap) * gamma`
    of `[gate | up]` rows (activation._situ; sigmoid of the raw gate)."""
    i = gate_up_halves.shape[-1] // 2
    g = gate_up_halves[:, :i].float()
    u = gate_up_halves[:, i:].float()
    act = (softcap(g, gate_cap) * torch.sigmoid(g)) * softcap(u, up_cap)
    return (act * gamma.unsqueeze(1)).to(torch.bfloat16)


def moe_bf16(x, w13, w2, ids, weights, gate_cap, up_cap):
    """Routed experts on BF16 weights (`w13` `[E, 2I, H]` gate|up halves,
    `w2` `[E, H, I]`); fp32 combine over the top-k, rounded to bf16."""
    t, h = x.shape
    topk = ids.shape[1]
    flat_ids = ids.reshape(-1)
    flat_w = weights.reshape(-1)
    token_of = torch.arange(t).repeat_interleave(topk)
    order = torch.argsort(flat_ids, stable=True)
    counts = torch.bincount(flat_ids, minlength=w13.shape[0]).tolist()
    out = torch.zeros((t, h), dtype=torch.float32)
    start = 0
    for e, cnt in enumerate(counts):
        if cnt == 0:
            continue
        sel = order[start : start + cnt]
        start += cnt
        toks = token_of[sel]
        xe = x[toks]
        gate_up = F.linear(xe, w13[e])  # bf16 (fp32 accumulate)
        act = situ(gate_up, flat_w[sel], gate_cap, up_cap)
        down = F.linear(act, w2[e])  # bf16
        out.index_add_(0, toks, down.float())
    return out.to(x.dtype)
