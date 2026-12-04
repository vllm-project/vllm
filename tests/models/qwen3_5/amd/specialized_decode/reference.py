# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Float64 references of the specialized decode's stages at one TP8 rank's
Qwen3.8-2.4T shapes, in two modes:

- stock (the default): the stock path's bf16 rounding points and AITER's MXFP4
  activation quantizers, so a stage can be localized against it;
- `exact=True`: float64 on the dequantized weights, activations unquantized
  and nothing rounded in between. The tests hold the kernels' error to this
  at most a fixed ratio times the stock path's.

The formats (E2M1 values, E8M0 scales, bf16 round-to-nearest-even) are the
shared definitions in `tests/models/common/specialized_decode/reference.py`.
Tensors stay on the device they come on."""

import torch
import torch.nn.functional as F

from tests.models.common.specialized_decode import reference as F64


def bf(t):
    return F64.bf16_rne(t.double())


def _round(t, exact: bool):
    return t.double() if exact else bf(t)


def mxfp4(n, k, gen, lo=118, hi=124, device="cpu"):
    """Random e2m1 codes and E8M0 scales: (packed [n, k / 2] uint8, scales
    [n, k / 32] uint8)."""
    codes = torch.randint(
        0, 16, (n, k), generator=gen, dtype=torch.uint8, device=device
    )
    sc = torch.randint(
        lo, hi, (n, k // 32), generator=gen, dtype=torch.uint8, device=device
    )
    return codes[..., 0::2] | (codes[..., 1::2] << 4), sc


def shuffle_data(packed):
    """AITER's `shuffle_weight(layout=(16, 16))` of fp4 codes [.., n, k / 2]."""
    *lead, n, kb = packed.shape
    v = packed.reshape(-1, n // 16, 16, kb // 16, 16).permute(0, 1, 3, 2, 4)
    return v.contiguous().view(*lead, n, kb)


def shuffle_scale(sc):
    """AITER's `e8m0_shuffle` of [rows, cols] scales (cols padded to 8)."""
    rows, cols = sc.shape
    pad = (cols + 7) // 8 * 8
    if pad != cols:
        fill = torch.full((rows, pad - cols), 127, dtype=torch.uint8, device=sc.device)
        sc = torch.cat([sc, fill], 1)
    return (
        sc.view(rows // 32, 2, 16, pad // 8, 2, 4)
        .permute(0, 3, 5, 2, 4, 1)
        .contiguous()
        .view(rows, pad)
    )


def dequant_mx(q, s):
    """Dequantized float64 [.., k] of packed e2m1 codes `q` [.., k / 2] and
    E8M0 scales `s` [.., >= k / 32] (a padded scale tail is dropped): bytes,
    or one code a wider integer word."""
    q = q.view(torch.uint8)
    k = 2 * q.shape[-1]
    if s.dtype in (torch.int16, torch.int32, torch.int64):
        s = s.to(torch.uint8)
    else:
        s = s.view(torch.uint8)
    return F64.dequant_mxfp4(q, s[..., : k // 32])


def hadamard32(device):
    h = torch.ones(1, 1, dtype=torch.float64, device=device)
    while h.shape[0] < 32:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / 32**0.5


def rotate32(x, exact: bool = False):
    """`block_hadamard_rotate` of bf16-valued `x`: f32 math, bf16 out, in
    the fast transform's order (`norm.hadamard32`) as the kernels sum it: a
    matmul's order rounds a rare bf16 ulp apart, which moves a whole 32-group's
    MXFP4 codes. `exact`: the float64 rotation."""
    if exact:
        v = x.double().unflatten(-1, (-1, 32))
        return (v @ hadamard32(x.device)).flatten(-2)
    v = x.float().unflatten(-1, (-1, 32))
    h = 1
    while h < 32:
        v = v.unflatten(-1, (-1, 2, h))
        a, b = v[..., 0, :], v[..., 1, :]
        v = torch.stack([a + b, a - b], -2).flatten(-3)
        h *= 2
    return bf((v * torch.tensor(1.0 / 32**0.5, dtype=torch.float32)).flatten(-2))


def quant_act(x, rceil: bool = True, exact: bool = False):
    """AITER's MXFP4 quantization of activation rows -> dequantized:
    `rceil` `per_1x32_f4_quant_hip` (the ASM FP4 GEMM's and
    `fused_moe`'s), else `dynamic_mxfp4_quant` (the Triton GEMM's).
    `exact`: the rows unquantized."""
    if exact:
        return x.double()
    from aiter import per_1x32_f4_quant_hip
    from aiter.ops.triton.quant import dynamic_mxfp4_quant

    xb = x.to(torch.bfloat16).contiguous()
    if rceil:
        q, s = per_1x32_f4_quant_hip(xb, shuffle=False)
    else:
        q, s = dynamic_mxfp4_quant(xb)
    return dequant_mx(q, s[: xb.shape[0]])


def linear(x, w, fmt: str, shuffled: bool = True, exact: bool = False):
    """`x @ W.T` with the stock rounding: `w` a bf16 weight, or for
    "mxfp4" / "mxfp4_h32" the dequantized float64 weight (of the rotated
    weight for h32); the input quantized (after its rotation) as the GEMM
    does (`shuffled`: the ASM one). Returns bf16-rounded float64."""
    if fmt == "bf16":
        return _round(x.double() @ w.double().T, exact)
    if fmt == "mxfp4_h32":
        x = rotate32(x, exact)
    return _round(quant_act(x, shuffled, exact) @ w.T, exact)


def gemma_norm(z, w, eps, exact: bool = False):
    """`GemmaRMSNorm` of bf16-valued rows `z`: (1 + w) weights."""
    z = z.double()
    rr = torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + eps)
    return _round(z * rr * (1 + w.double()), exact)


def gdn(
    x,
    w,
    st_idx,
    conv_state,
    ssm,
    eps: float,
    fmts=("bf16", "bf16"),
    shuffled: bool = True,
    exact: bool = False,
):
    """The GDN block of rows `x` with state slots `st_idx` (<= 0: none).
    `w`: qkvz, ba, conv, a_log, dt_bias, norm, out (dequantized float64
    for MXFP4 formats `fmts` = (in_proj_qkvz's, out_proj's), `shuffled`
    as `linear`). Returns
    (conv output q | k | v, z, new conv states, new recurrent states, core
    [rows, NV * 128], out_proj output)."""
    rows = x.shape[0]
    nv = w["a_log"].numel()
    dk = 128
    key_dim = (w["qkvz"].shape[0] - 2 * nv * dk) // 2
    nk = key_dim // dk
    conv_dim = 2 * key_dim + nv * dk
    qkvz = linear(x, w["qkvz"], fmts[0], shuffled, exact)
    bav = _round(x.double() @ w["ba"].double().T, exact)
    mixed, z = qkvz[:, :conv_dim], qkvz[:, conv_dim:]
    conv_state = conv_state.double().clone()
    ssm = ssm.double().clone()
    out = torch.zeros(rows, conv_dim, dtype=torch.float64, device=x.device)
    wconv = w["conv"].double().view(conv_dim, 4)
    for r in range(rows):
        sl = int(st_idx[r])
        s = (
            conv_state[sl]
            if sl > 0
            else torch.zeros(3, conv_dim, dtype=torch.float64, device=x.device)
        )
        win = torch.cat([s, mixed[r : r + 1]], 0)
        out[r] = _round(F.silu((win.T * wconv).sum(1)), exact)
        if sl > 0:
            conv_state[sl] = torch.cat([s[1:], mixed[r : r + 1]], 0)
    q = out[:, :key_dim].view(rows, nk, dk)
    k = out[:, key_dim : 2 * key_dim].view(rows, nk, dk)
    v = out[:, 2 * key_dim :].view(rows, nv, dk)
    q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) * dk**-0.5
    k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    beta = torch.sigmoid(bav[:, :nv])
    g = -torch.exp(w["a_log"].double()) * F.softplus(
        bav[:, nv:] + w["dt_bias"].double()
    )
    core = torch.zeros(rows, nv, dk, dtype=torch.float64, device=x.device)
    per_k = nv // nk
    zz = z.view(rows, nv, dk)
    for r in range(rows):
        sl = int(st_idx[r])
        if sl <= 0:
            continue
        kh = torch.arange(nv, device=x.device) // per_k
        h = ssm[sl] * torch.exp(g[r])[:, None, None]  # [NV, V, K]
        kk, qq = k[r, kh], q[r, kh]  # [NV, K]
        dv = (v[r] - (h @ kk[..., None])[..., 0]) * beta[r][:, None]
        h = h + dv[..., None] * kk[:, None, :]
        o = _round((h @ qq[..., None])[..., 0], exact)  # [NV, V]
        ssm[sl] = h
        rr = torch.rsqrt((o * o).mean(-1, keepdim=True) + eps)
        core[r] = _round(o * rr * w["norm"].double() * F.silu(zz[r]), exact)
    core = core.view(rows, nv * dk)
    out_proj = linear(core, w["out"], fmts[1], shuffled, exact)
    return out, z, conv_state, ssm, core, out_proj


def route(
    x,
    w_gate,
    experts: int,
    topk: int,
    prefer=None,
    margin: float = 1e-2,
    exact: bool = False,
):
    """The fused router's logits (bf16) -> (expert ids [rows, topk + 1], f64
    weights): softmax top-k of the routed experts, then the shared expert
    (index `experts`) at sigmoid of its logit. `prefer`: a kernel's
    picks [rows, topk], taken for a row when they are a top-k within
    `margin` (relative to the row's largest logit) of the boundary, as
    inputs a few bf16 ulps apart flip near-tied experts."""
    rows = x.shape[0]
    logits = _round(x.double() @ w_gate.double().T, exact)
    routed = logits[:, :experts]
    top_v, top_i = torch.topk(routed, topk, dim=-1)
    if prefer is not None:
        prefer = prefer.long().to(x.device)
        tol = margin * routed.abs().amax(-1)
        picked = routed.gather(1, prefer)
        ok = (
            (prefer < experts).all(-1)
            & (prefer.sort(-1).values.diff(dim=-1) > 0).all(-1)
            & (picked.amin(-1) >= top_v[:, -1] - tol)
        )
        top_i = torch.where(ok[:, None], prefer, top_i)
        top_v = routed.gather(1, top_i)
    shared = torch.full((rows, 1), experts, device=x.device)
    ids = torch.cat([top_i, shared], 1)
    ws = torch.cat(
        [torch.softmax(top_v, -1), torch.sigmoid(logits[:, experts])[:, None]], 1
    )
    return ids, ws, logits


def moe(
    x,
    w_gate,
    w13,
    w13s,
    w2,
    w2s,
    experts: int,
    topk: int,
    ri: int,
    rip: int,
    prefer=None,
    xd=None,
    exact: bool = False,
):
    """The MoE of rows `x` (one rank's intermediate slice; unshuffled MXFP4
    expert codes and scales), activations quantized to MXFP4 as AITER does
    (the input and the gate-up product). Returns (y f64, ids, weights);
    `prefer`: as `route`; `xd`: the experts' dequantized input rows
    (default `quant_act(x)`)."""
    ids, ws, _ = route(x, w_gate, experts, topk, prefer, exact=exact)
    if xd is None:
        xd = quant_act(x, exact=exact)
    y = expert_sum(xd, ids, ws, w13, w13s, w2, w2s, ri, rip, exact)
    return y, ids, ws


def expert_sum(xd, ids, ws, w13, w13s, w2, w2s, ri: int, rip: int, exact: bool):
    """`sum_j ws[:, j] * expert_{ids[:, j]}(xd)` in float64 on the dequantized
    (unshuffled) expert weights; the gate-up product quantized to MXFP4 as
    AITER does unless `exact`."""
    y = torch.zeros_like(xd, dtype=torch.float64)
    for e in ids.unique().tolist():
        w13d = dequant_mx(w13[e], w13s[e])
        w2d = dequant_mx(w2[e], w2s[e])[:, :ri]
        for b, j in (ids == e).nonzero().tolist():
            gu = w13d @ xd[b].double()
            act = F.silu(gu[:ri]) * gu[rip : rip + ri]
            y[b] += ws[b, j] * (w2d @ quant_act(act[None].float(), exact=exact)[0])
    return y


def fused_moe_stock(x, ids, ws, w13, w13s, w2, w2s):
    """The stock MXFP4 decode path's MoE, AITER's `fused_moe`, on the given
    routes (shuffled expert codes and scales, as the model loads them):
    the other side of the two-sided comparison."""
    from aiter import ActivationType, QuantType
    from aiter.fused_moe import fused_moe

    return fused_moe(
        x.to(torch.bfloat16),
        w13.view(torch.float4_e2m1fn_x2),
        w2.view(torch.float4_e2m1fn_x2),
        ws.float(),
        ids.to(torch.int32),
        None,
        ActivationType.Silu,
        QuantType.per_1x32,
        False,
        w13s.view(torch.float8_e8m0fnu),
        w2s.view(torch.float8_e8m0fnu),
        None,
        None,
        dtype=torch.bfloat16,
    )
