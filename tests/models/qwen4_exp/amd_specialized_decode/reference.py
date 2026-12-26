# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pure-torch float64 references of the wide decode's stages, at
Qwen3.8-Flash-Next's TP2 shapes."""

from typing import Protocol

import torch
import torch.nn.functional as F

from tests.models.common.specialized_decode.reference import (
    E2M1_VALUES,
    F64,
    bf16_rne,
    dequant_mxfp4,
)

E2M1 = E2M1_VALUES
_E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)


def bf(t: torch.Tensor) -> torch.Tensor:
    return bf16_rne(t)


def mxfp4(n: int, k: int, gen: torch.Generator, lo: int = 118, hi: int = 124):
    """Random e2m1 codes and E8M0 scales: (packed [n, k / 2], scales [n, k /
    32], the dequantized float64 [n, k])."""
    codes = torch.randint(0, 16, (n, k), generator=gen, dtype=torch.uint8)
    sc = torch.randint(lo, hi, (n, k // 32), generator=gen, dtype=torch.uint8)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    deq = dequant_mxfp4(packed, sc)
    return packed, sc, deq


def mxfp4_scale_code(amax: torch.Tensor) -> torch.Tensor:
    """E8M0 scale code of a 32-value group from its float32 `amax`: rounds on
    the top two mantissa bits (`+ 0x200000`), shifts exponent by -2, clamps to
    `[0, 254]`."""
    bits = amax.float().cpu().view(torch.int32)
    exp = ((bits + 0x200000) >> 23) & 0xFF
    return (exp - 2).clamp(0, 254).to(torch.uint8)


def mxfp4_quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-torch MXFP4 quantization of `x` `[..., k]` (k % 32 == 0):
    `(packed [..., k // 2] uint8, scales [..., k // 32] uint8)` using
    `mxfp4_scale_code` and RNE E2M1 rounding."""
    *lead, k = x.shape
    xf = x.float().cpu().view(-1, 32)
    amax = xf.abs().amax(dim=-1)
    code = mxfp4_scale_code(amax)
    scale = torch.where(
        code == 0, torch.zeros_like(amax), torch.exp2(code.float() - 127.0)
    )
    scaled = torch.where(scale[:, None] == 0, torch.zeros_like(xf), xf / scale[:, None])
    abs_val = scaled.abs()
    nib = torch.zeros_like(abs_val, dtype=torch.uint8)
    for idx, mid in enumerate(_E2M1_MIDPOINTS):
        if idx % 2 == 0:
            nib = torch.where(abs_val > mid, idx + 1, nib)
        else:
            nib = torch.where(abs_val >= mid, idx + 1, nib)
    nib = nib | (torch.signbit(scaled).to(torch.uint8) << 3)
    packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).reshape(*lead, k // 2)
    return packed.contiguous(), code.reshape(*lead, k // 32).contiguous()


def shuffle_data(packed: torch.Tensor) -> torch.Tensor:
    """AITER's `shuffle_weight(layout=(16, 16))` of fp4 codes [.., n, k / 2]."""
    *lead, n, kb = packed.shape
    v = packed.reshape(-1, n // 16, 16, kb // 16, 16).permute(0, 1, 3, 2, 4)
    return v.contiguous().view(*lead, n, kb)


def shuffle_scale(sc: torch.Tensor) -> torch.Tensor:
    """AITER's `e8m0_shuffle` of [rows, cols] scales (cols padded to 8)."""
    rows, cols = sc.shape
    pad = (cols + 7) // 8 * 8
    if pad != cols:
        sc = torch.cat([sc, sc.new_full((rows, pad - cols), 127)], 1)
    return (
        sc.view(rows // 32, 2, 16, pad // 8, 2, 4)
        .permute(0, 3, 5, 2, 4, 1)
        .contiguous()
        .view(rows, pad)
    )


def dequant_mx(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """Dequantized [.., k] float64 of packed e2m1 codes `q` [.., k / 2] and
    E8M0 scales `s` [.., >= k / 32]."""
    k_groups = q.shape[-1] // 16
    return dequant_mxfp4(
        q.cpu().view(torch.uint8),
        s[..., :k_groups].cpu().view(torch.uint8),
    )


def gated_residual(state, norm_w, w_di, w_up, y, hc: int, lowrank: int, eps: float):
    """The gated residual's mix of `state` [rows, hc * hidden] and the
    combine of a block output `y` [rows, hidden]: (mixed x, injection
    scales, new state, rrms of state, rrms of the new state)."""
    rows = state.shape[0]
    hidden = y.shape[1]
    x = state.double().view(rows, hc, hidden)
    rrms = torch.rsqrt(x.pow(2).mean(-1) + eps)
    yn = x * rrms[..., None]
    xn = bf(yn + yn * norm_w.double().view(hc, hidden)).view(rows, hc * hidden)
    dn = bf(xn @ w_di.double().T)
    low = bf(F.silu(dn[:, :lowrank] / hc))
    inj = 2 * torch.sigmoid(dn[:, lowrank : lowrank + hc] / hc)
    gate = bf(low @ w_up.double().T)
    mixed = bf((torch.sigmoid(gate) * xn).view(rows, hc, hidden).sum(1) / hc)
    new = bf(x + bf(y.double())[:, None, :] * inj[..., None]).view(rows, hc * hidden)
    rrms2 = torch.rsqrt(new.view(rows, hc, hidden).pow(2).mean(-1) + eps)
    return mixed, inj, new, rrms, rrms2


def gated_delta_net(
    x, wq, wba, wconv, a_log, dt_bias, normw, wo, st_idx, conv_state, ssm, eps: float
):
    """The GDN block of rows `x` with state slots `st_idx` (<= 0: none):
    (conv output q | k | v, z, new conv states, new recurrent states, core
    [rows, NV * 128], out_proj output). Dims from the weights: `wq` [q | k |
    v | z rows, hidden], `wba` [b | a rows, hidden]."""
    rows = x.shape[0]
    nv = a_log.numel()
    dk = 128
    key_dim = (wq.shape[0] - 2 * nv * dk) // 2
    nk = key_dim // dk
    conv_dim = 2 * key_dim + nv * dk
    qkvz = bf(x.double() @ wq.double().T)
    bav = bf(x.double() @ wba.double().T)
    mixed, z = qkvz[:, :conv_dim], qkvz[:, conv_dim:]
    conv_state = conv_state.double().clone()
    ssm = ssm.double().clone()
    out = torch.zeros(rows, conv_dim, dtype=torch.float64)
    for r in range(rows):
        sl = int(st_idx[r])
        s = conv_state[sl] if sl > 0 else torch.zeros(3, conv_dim, dtype=torch.float64)
        win = torch.cat([s, mixed[r : r + 1]], 0)
        out[r] = bf(F.silu((win.T * wconv.double().view(conv_dim, 4)).sum(1)))
        if sl > 0:
            conv_state[sl] = torch.cat([s[1:], mixed[r : r + 1]], 0)
    q = out[:, :key_dim].view(rows, nk, dk)
    k = out[:, key_dim : 2 * key_dim].view(rows, nk, dk)
    v = out[:, 2 * key_dim :].view(rows, nv, dk)
    q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) * dk**-0.5
    k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    beta = torch.sigmoid(bav[:, :nv])
    g = -torch.exp(a_log.double()) * F.softplus(bav[:, nv:] + dt_bias.double())
    core = torch.zeros(rows, nv, dk, dtype=torch.float64)
    per_k = nv // nk
    for r in range(rows):
        sl = int(st_idx[r])
        if sl <= 0:
            continue
        for vh in range(nv):
            kh = vh // per_k
            h = ssm[sl, vh] * torch.exp(g[r, vh])  # [V, K]
            dv = (v[r, vh] - h @ k[r, kh]) * beta[r, vh]
            h = h + torch.outer(dv, k[r, kh])
            o = bf(h @ q[r, kh])
            ssm[sl, vh] = h
            gate = torch.sigmoid(z[r].view(nv, dk)[vh])
            core[r, vh] = bf(
                o * torch.rsqrt((o * o).mean() + eps) * normw.double() * gate
            )
    core = core.view(rows, nv * dk)
    return out, z, conv_state, ssm, core, bf(core @ wo.double().T)


class Experts(Protocol):
    """Expert weights read an expert at a time: `w[e]` is expert `e`'s
    float64 `[N, K]`, from a tensor `[E, N, K]` or from a view that
    dequantizes the expert at each read."""

    def __getitem__(self, e: int) -> torch.Tensor: ...


def moe(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w13d: Experts,
    w2d: Experts,
    experts: int,
    topk: int,
    ri: int,
    rip: int,
    *,
    ids: torch.Tensor | None = None,
    ws: torch.Tensor | None = None,
):
    """Pure-torch float64 MoE reference with MXFP4-quantized activations
    (input and gate-up product). Pass `(ids, ws)` to evaluate on fixed router
    outputs. Returns `(y f64, expert ids, weights)`."""
    rows, hidden = x.shape
    if ids is None or ws is None:
        logits = bf(x.double() @ w_gate.double().T)
        top_v, top_i = torch.topk(logits[:, :experts], topk, dim=-1)
        ids = torch.cat([top_i, torch.full((rows, 1), experts)], 1)
        ws = torch.cat(
            [torch.softmax(top_v, -1), torch.sigmoid(logits[:, experts])[:, None]], 1
        )
    xq, xs = mxfp4_quant(x.cpu())
    xd = dequant_mx(xq, xs)
    y = torch.zeros(rows, hidden, dtype=F64)
    for b in range(rows):
        for j in range(topk + 1):
            e = int(ids[b, j])
            gu = w13d[e].double() @ xd[b]
            act = F.silu(gu[:ri]) * gu[rip : rip + ri]
            aq, as_ = mxfp4_quant(act[None])
            y[b] += ws[b, j].double() * (
                w2d[e][:, :ri].double() @ dequant_mx(aq, as_)[0]
            )
    return y, ids, ws


def exact_moe(
    x: torch.Tensor,
    w_gate: torch.Tensor,
    w13d: Experts,
    w2d: Experts,
    experts: int,
    topk: int,
    ri: int,
    rip: int,
    *,
    ids: torch.Tensor | None = None,
    ws: torch.Tensor | None = None,
):
    """Unquantized-activation float64 MoE reference. Pass `(ids, ws)` to
    measure both `mono` and `stock` against exact float64 on identical routed
    expert IDs and weights. Returns `(y f64, expert ids, weights)`."""
    rows, hidden = x.shape
    if ids is None or ws is None:
        logits = x.double() @ w_gate.double().T
        top_v, top_i = torch.topk(logits[:, :experts], topk, dim=-1)
        ids = torch.cat([top_i, torch.full((rows, 1), experts)], 1)
        ws = torch.cat(
            [torch.softmax(top_v, -1), torch.sigmoid(logits[:, experts])[:, None]], 1
        )
    xd = x.double().cpu()
    y = torch.zeros(rows, hidden, dtype=F64)
    for b in range(rows):
        for j in range(topk + 1):
            e = int(ids[b, j])
            gu = w13d[e].double() @ xd[b]
            act = F.silu(gu[:ri]) * gu[rip : rip + ri]
            y[b] += ws[b, j].double() * (w2d[e][:, :ri].double() @ act)
    return y, ids, ws


def _gemma_rmsnorm_f64(
    x: torch.Tensor, weight: torch.Tensor, eps: float
) -> torch.Tensor:
    xf = x.double()
    rrms = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return xf * rrms * (1.0 + weight.double())


def _apply_mrope_neox_f64(
    y: torch.Tensor,
    pos_axes: torch.Tensor,
    cos_sin: torch.Tensor,
    mrope_hw: tuple[int, int] | None,
    strict: bool,
) -> torch.Tensor:
    """Partial NeoX RoPE on the first 64 dims of `y` `[..., D]` in float64."""
    pairs = torch.arange(32)
    if mrope_hw is None:
        axis = torch.zeros(32, dtype=torch.long)
    else:
        h_lim, w_lim = 3 * mrope_hw[0], 3 * mrope_hw[1]
        in_h = (pairs < h_lim) if strict else (pairs <= h_lim)
        in_w = (pairs < w_lim) if strict else (pairs <= w_lim)
        is_h = (pairs % 3 == 1) & in_h
        is_w = (pairs % 3 == 2) & in_w
        axis = torch.where(is_h, 1, torch.where(is_w, 2, 0))
    pos = pos_axes[axis].long()
    cos = cos_sin[pos, pairs].double()
    sin = cos_sin[pos, 32 + pairs].double()
    r0, r1 = y[..., :32], y[..., 32:64]
    out0 = r0 * cos - r1 * sin
    out1 = r1 * cos + r0 * sin
    return torch.cat([out0, out1, y[..., 64:]], dim=-1)


def qsa_score_select(
    q: torch.Tensor,
    kc: torch.Tensor,
    table: torch.Tensor,
    t2r: torch.Tensor,
    seq: torch.Tensor,
    ratio: int,
    top: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-torch float64 QSA indexer scoring and deterministic top-k
    selection (ties broken in favor of lower block index, sorted ascending).
    Returns `(logits [rows, cols] f64, visible [rows] i32, selected [rows, top] i32)`."""  # noqa: E501
    rows, width = table.shape
    page, _, dim = kc.shape[1], kc.shape[2], kc.shape[3]
    columns = width * page
    logits = torch.zeros(rows, columns, dtype=F64)
    visible = torch.zeros(rows, dtype=torch.int32)
    selected = torch.full((rows, top), -1, dtype=torch.int32)
    q_cpu, kc_cpu = q.double().cpu(), kc.double().cpu()
    table_cpu, t2r_cpu, seq_cpu = table.cpu(), t2r.cpu(), seq.cpu()
    for r in range(rows):
        want = 0 if int(t2r_cpu[r]) < 0 else min(int(seq_cpu[r]) // ratio, columns)
        visible[r] = want
        if want == 0:
            continue
        cols = torch.arange(want)
        keys = kc_cpu[table_cpu[r, cols // page].long(), cols % page, 0]
        scores = (q_cpu[r] @ keys.T).clamp(min=0).sum(0) / (dim**0.5)
        logits[r, :want] = scores
        if want <= top:
            selected[r, :want] = cols.to(torch.int32)
        else:
            _, order = torch.sort(scores, descending=True, stable=True)
            selected[r] = order[:top].sort().values.to(torch.int32)
    return logits, visible, selected


def qsa_prepare_ref(
    ixqk: torch.Tensor,
    qkv: torch.Tensor,
    rope_pos: torch.Tensor,
    cos_sin: torch.Tensor,
    qn: torch.Tensor,
    kn: torch.Tensor,
    iqn: torch.Tensor,
    ikn: torch.Tensor,
    eps: float,
    ix_eps: float,
    mrope_hw: tuple[int, int] | None,
    ring: torch.Tensor,
    ring_table: torch.Tensor,
    t2r: torch.Tensor,
    lp: torch.Tensor,
    comp_slots: torch.Tensor,
    ratio: int,
    main_heads: int = 12,
    main_dim: int = 256,
    ix_heads: int = 4,
    ix_dim: int = 128,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Pure-torch float64 QSA prepare reference: main-head Gemma RMSNorm+RoPE,
    indexer query Gemma RMSNorm+RoPE, and pooled compressed index-key
    RMSNorm+RoPE. Returns `(main_q, main_gate, main_k, main_v, ix_q, comp_k,
    comp_valid)`."""
    rows = ixqk.shape[0]
    size = ring.shape[1]
    ixqk_f = ixqk.double().cpu()
    qkv_f = qkv.double().cpu()
    rope_cpu = rope_pos[:, :rows].cpu()
    cs_cpu = cos_sin.double().cpu()
    qn_cpu, kn_cpu = qn.double().cpu(), kn.double().cpu()
    iqn_cpu, ikn_cpu = iqn.double().cpu(), ikn.double().cpu()
    ring_cpu = ring.cpu()
    ring_table_cpu = ring_table.cpu()
    t2r_cpu, lp_cpu, comp_slots_cpu = t2r.cpu(), lp.cpu(), comp_slots.cpu()

    main_q = torch.zeros(rows, main_heads, main_dim, dtype=F64)
    main_gate = torch.zeros(rows, main_heads, main_dim, dtype=F64)
    main_k = torch.zeros(rows, main_dim, dtype=F64)
    main_v = torch.zeros(rows, main_dim, dtype=F64)
    ix_q = torch.zeros(rows, ix_heads, ix_dim, dtype=F64)
    comp_k = torch.zeros(rows, ix_dim, dtype=F64)
    comp_valid = torch.zeros(rows, dtype=torch.bool)

    for r in range(rows):
        axes = rope_cpu[:, r]
        # Main query heads and gates
        q_and_g = qkv_f[r, : 2 * main_heads * main_dim].view(main_heads, 2, main_dim)
        main_gate[r] = q_and_g[:, 1]
        qn_out = _gemma_rmsnorm_f64(q_and_g[:, 0], qn_cpu, eps)
        main_q[r] = _apply_mrope_neox_f64(qn_out, axes, cs_cpu, mrope_hw, strict=True)
        # Main K and V
        kv_off = 2 * main_heads * main_dim
        k_raw = qkv_f[r, kv_off : kv_off + main_dim]
        main_v[r] = qkv_f[r, kv_off + main_dim : kv_off + 2 * main_dim]
        kn_out = _gemma_rmsnorm_f64(k_raw, kn_cpu, eps)
        main_k[r] = _apply_mrope_neox_f64(kn_out, axes, cs_cpu, mrope_hw, strict=True)
        # Indexer query heads
        iq_raw = ixqk_f[r, : ix_heads * ix_dim].view(ix_heads, ix_dim)
        iq_out = _gemma_rmsnorm_f64(iq_raw, iqn_cpu, ix_eps)
        ix_q[r] = _apply_mrope_neox_f64(iq_out, axes, cs_cpu, mrope_hw, strict=False)
        # Pooled compressed key on group boundary
        live = int(t2r_cpu[r]) >= 0
        cslot = int(comp_slots_cpu[r])
        if live and cslot >= 0:
            req = int(t2r_cpu[r])
            ring_no = int(ring_table_cpu[req, 0])
            pos_r = int(lp_cpu[r])
            raw_k = ixqk_f[r, ix_heads * ix_dim : (ix_heads + 1) * ix_dim]
            group = [raw_k]
            first_axes = axes
            for d in range(1, ratio):
                slot_d = (pos_r - d) % size
                entry = ring_cpu[ring_no, slot_d]
                group.append(entry[:ix_dim].double())
                if d == ratio - 1:
                    first_axes = entry[ix_dim:].view(torch.int64)[:3]
            pooled = sum(group) / ratio
            ik_out = _gemma_rmsnorm_f64(pooled, ikn_cpu, ix_eps)
            comp_k[r] = _apply_mrope_neox_f64(
                ik_out, first_axes, cs_cpu, mrope_hw, strict=False
            )
            comp_valid[r] = True

    return main_q, main_gate, main_k, main_v, ix_q, comp_k, comp_valid


def int4_roundtrip(y):
    """The TP exchange's INT4 line codec on `y` [rows, cols] (f32 math as
    the kernels do): groups of 16 columns, `scale = bf16(extremum / -8)`,
    codes `roundeven(y * (1 / scale))` clamped to [-8, 7]."""
    v = y.float().view(y.shape[0], -1, 16)
    hi, lo = v.amax(-1, keepdim=True), v.amin(-1, keepdim=True)
    ext = torch.where(hi > -lo, hi, lo)
    scale = (ext * -0.125).to(torch.bfloat16).float()
    inv = torch.where(scale == 0, torch.zeros_like(scale), 1.0 / scale)
    q = torch.round(v * inv).clamp(-8, 7)
    return (q * scale).view_as(y)


def int4_lines(words, rows: int, groups: int, lpg: int, hidden: int):
    """Decode an exchange row of INT4 lines (i32 `words`) to [rows, hidden]
    f32: a line's 64 code dwords (token `t`, segment `s` at `8 t + s`),
    then each token's two scale dwords (bf16 pairs of its four groups)."""
    lines = words.view(groups, lpg, 80).cpu().long() & 0xFFFFFFFF
    codes = lines[..., :64].view(groups, lpg, 8, 8)  # [g, blk, token, seg]
    nib = torch.stack([(codes >> (4 * e)) & 15 for e in range(8)], -1) - 8
    sc = lines[..., 64:].view(groups, lpg, 8, 2)
    halves = torch.stack([sc & 0xFFFF, sc >> 16], -1).view(groups, lpg, 8, 4)
    scale = (halves << 16).to(torch.int32).view(torch.float32)  # [g, blk, token, group]
    vals = nib.float() * scale.repeat_interleave(2, -1)[..., None]
    out = vals.view(groups, lpg, 8, 64).permute(1, 2, 0, 3).reshape(lpg * 8, hidden)
    return out[:rows]
