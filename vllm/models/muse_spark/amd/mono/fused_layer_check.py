# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Startup compile and self-checks of the fused layers (collective: every TP
rank runs the same sequence; a failure on any rank raises on every rank).

1. run_full: compile every (RoPE, window) kind of layer L+1 x KV block, a CPU
   barrier, then one launch a kind and block against the stock pieces (stock
   MoE half of layer L, stock attention half of layer L+1 on its stream and
   branch), on the server's real weights with a synthetic stream, y and KV.
2. run_layer(1): layer 0's route rows + the stock tail equal the stock layer-0
   MoE (bit-equal), and the launch against the stock attention half of layer
   1 on synthetic route rows.
The stock attention reference is a torch attention over the dequantized FP8
KV cache.
"""

from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist

from vllm.logger import init_logger

from . import fused_layer as F

logger = init_logger(__name__)

# (max, mean) of |err| / RMS of 64-wide units; stream: max only. A bf16
# difference of one ulp can flip one e4m3 step of a new KV row (<= |x| / 8).
LIMITS: dict[str, Any] = {
    "l1_stream": 1e-2,
    "l1_y": (0.5, 3e-2),
    "kv8": (1.0, 2e-2),
    "full_s1": 1e-4,
    "full_stream": 5e-2,
    "full_y": (0.5, 3e-2),
}


def err_rms(a, b, unit=64):
    a, b = a.double().reshape(-1, unit), b.double().reshape(-1, unit)
    e = (a - b).abs() / b.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-30)
    return e.max().item(), e.mean().item()


def _gen(seed):
    return torch.Generator().manual_seed(seed)


def synth_stream(seed, dev):
    g = _gen(seed)
    ch = torch.exp(0.5 * torch.randn(F.HID, generator=g, dtype=torch.float32))
    return (torch.randn(F.ROWS, F.HID, generator=g, dtype=torch.float32) * ch).to(dev)


def synth_y(seed, dev):
    g = _gen(seed + 1)
    y = torch.randn(F.ROWS, F.HID, generator=g, dtype=torch.float32) * 0.8
    return y.to(torch.bfloat16).to(dev)


def synth_st(seed, rank, dev):
    """This rank's route rows and real-looking top-8 weights."""
    g = _gen(seed * 100 + rank)
    row = torch.exp(
        0.7 * torch.randn(F.ROWS, F.TOPK, 1, generator=g, dtype=torch.float32)
    )
    ch = torch.exp(0.5 * torch.randn(1, 1, F.PH, generator=g, dtype=torch.float32))
    out = (
        torch.randn(F.ROWS, F.TOPK, F.PH, generator=g, dtype=torch.float32)
        * row
        * ch
        * 0.02
    )
    g2 = _gen(seed + 7)  # tw and stream: the same on every rank (as in TP)
    sc = torch.sigmoid(
        torch.randn(F.ROWS, F.TOPK, generator=g2, dtype=torch.float32) - 1.0
    )
    tw = sc / sc.sum(-1, keepdim=True)
    ids = torch.stack(
        [torch.randperm(F.NE, generator=g2)[: F.TOPK] for _ in range(F.ROWS)]
    )
    return F._St(
        synth_stream(seed + 3, dev),
        out.to(torch.bfloat16).reshape(-1, F.PH).contiguous().to(dev),
        tw.contiguous().to(dev),
        ids.int().to(dev),
    )


def kv8_quant(x):
    """bf16 values -> the stock fp8_e4m3 insert's bytes (scale 1)."""
    v = x.to(torch.bfloat16).float()
    return v.clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8)


def kv_float(kv, ks=1.0, vs=1.0):
    f = kv.view(torch.float8_e4m3fn).float()
    return torch.cat([f[..., : F.HD] * ks, f[..., F.HD :] * vs], -1)


def synth_kv(seed, ctx, bs, dev):
    """FP8 KV cache [nb, 2, bs, 128] with QK-normed old keys, a shuffled block
    table, positions ctx-8 .. ctx-1."""
    g = _gen(9000 + seed)
    nbt = -(-ctx // bs)
    nb = nbt + 8
    k = torch.randn(nb, F.NKV, bs, F.HD, generator=g, dtype=torch.float32)
    kv = torch.empty(nb, F.NKV, bs, 2 * F.HD, dtype=torch.float32)
    kv[..., : F.HD] = k * torch.rsqrt(k.pow(2).mean(-1, keepdim=True) + 1e-5)
    kv[..., F.HD :] = (
        torch.randn(nb, F.NKV, bs, F.HD, generator=g, dtype=torch.float32) * 0.5
    )
    bt = torch.randperm(nb, generator=g)[:nbt].to(torch.int32)
    pos = torch.arange(ctx - F.ROWS, ctx, dtype=torch.int64)
    slots = bt[pos // bs].long() * bs + pos % bs
    for sl in slots.tolist():  # new slots: finite garbage (both paths overwrite)
        kv[sl // bs, :, sl % bs, :] = 3.0e3
    return dict(
        kv=kv8_quant(kv).to(dev),
        bt=bt[None].contiguous().to(dev),
        pos=pos.to(dev),
        slots=slots.to(dev),
        seq_lens=torch.tensor([ctx], dtype=torch.int32, device=dev),
        ctx=ctx,
        bs=bs,
    )


def ref_attention(q, kv, bt, ctx, bs, swa, scale, ks, vs):
    """Causal (+ 2048 window) GQA attention of the 8 new tokens over keys
    0..ctx-1 of the paged cache, fp32."""
    m = q.shape[0]
    keys = torch.arange(ctx, device=q.device)
    blk = bt[0].long()[keys // bs]
    kvr = kv_float(kv[blk, :, keys % bs, :], ks, vs)
    kk, vv = kvr[..., : F.HD], kvr[..., F.HD :]
    qh = q.float().view(m, F.NKV, F.NQ // F.NKV, F.HD)
    s = torch.einsum("tkhd,skd->tkhs", qh, kk) * scale
    p = ctx - m + torch.arange(m, device=q.device)
    ok = keys[None, :] <= p[:, None]
    if swa:
        ok &= keys[None, :] > p[:, None] - 2048
    s = s.masked_fill(~ok[:, None, None, :], float("-inf"))
    o = torch.einsum("tkhs,skd->tkhd", torch.softmax(s, -1), vv)
    return o.reshape(m, F.NQ * F.HD).to(torch.bfloat16)


def stock_moe_half(fl, L, s, y):
    from vllm.models.muse_spark.common.layers import MuseSparkResidualStream

    from ..model import norm_residual_then_norm

    ly = fl.layers[L]
    h, s2 = norm_residual_then_norm(
        MuseSparkResidualStream(
            stream=s, branch=y, post_norm=ly.post_attn_norm, connection=ly.add_attn
        ),
        ly.pre_ffn_norm,
        out_dtype=torch.bfloat16,
    )
    return s2, ly.feed_forward(h)


def stock_attn_half(fl, L, c, x):
    from vllm import _custom_ops as ops

    from ..model import norm_residual_then_norm

    a = fl.layers[L].self_attn
    attn_in, s_ref = norm_residual_then_norm(
        x, a.pre_qkv_proj_norm, out_dtype=torch.bfloat16
    )
    qkv, _ = a.qkv_proj(attn_in)
    csc = a.rotary_emb.cos_sin_cache if a.rotary_emb is not None else None
    kv = c["kv"].clone()
    ops.fused_muse_spark_qknorm_rope_kv_insert(
        qkv, c["pos"], F.NQ, F.NKV, F.HD, a.rms_norm_eps, cos_sin_cache=csc,
        rotary_dim=F.HD if csc is not None else 0, slot_mapping=c["slots"],
        kv_cache=kv, block_size=c["bs"], kv_cache_dtype="fp8_e4m3",
        k_scale=a.attn._k_scale, v_scale=a.attn._v_scale,
    )  # fmt: skip
    q, _, _, og = qkv.split([F.NQ * F.HD, F.NKV * F.HD, F.NKV * F.HD, F.NQ * F.HD], -1)
    o = ref_attention(
        q, kv, c["bt"], c["ctx"], c["bs"], F._attn_kind(a) == "swa",
        float(a.attn.impl.scale), a.attn._k_scale_float, a.attn._v_scale_float,
    )  # fmt: skip
    return s_ref, a.back(o, og), kv


def ctx_of(c, kv):
    return (
        SimpleNamespace(block_table=c["bt"], seq_lens=c["seq_lens"]),
        None,
        kv,
        c["slots"],
    )


def _kv_check(c, kv_f, kv_s, bs):
    """Error of the new KV rows; every other row unchanged."""
    rows_f, rows_s = kv_f.reshape(-1, 2 * F.HD), kv_s.reshape(-1, 2 * F.HD)
    new = torch.zeros(rows_s.shape[0], dtype=torch.bool, device=kv_f.device)
    for sl in c["slots"].tolist():
        for h in range(F.NKV):
            new[(sl // bs * F.NKV + h) * bs + sl % bs] = True
    same = torch.equal(rows_f[~new], rows_s[~new])
    return err_rms(kv_float(rows_f[new]), kv_float(rows_s[new])), same


def _within(r, key, limit):
    return all(a < b for a, b in zip(r[key], LIMITS[limit]))


def check_full(fl, L, bs, seed=0, ctx=1108):
    """run_full(L) vs the stock MoE half of L and attention half of L+1."""
    from vllm.models.muse_spark.common.layers import MuseSparkResidualStream

    dev = fl.dev
    s, y = synth_stream(seed, dev), synth_y(seed, dev)
    c = synth_kv(seed, ctx, bs, dev)
    kv_f = c["kv"].clone()
    dist.barrier(group=fl.group)
    s_out, y_out = fl.full(L, c["pos"], s, y, ctx_of(c, kv_f))
    torch.accelerator.synchronize()
    s1 = fl.full.ws.s1.clone()
    s2, br = stock_moe_half(fl, L, s, y)
    ly = fl.layers[L]
    x = MuseSparkResidualStream(
        stream=s2, branch=br, post_norm=ly.post_ffn_norm, connection=ly.add_ffn
    )
    s_ref, y_ref, kv_s = stock_attn_half(fl, L + 1, c, x)
    torch.accelerator.synchronize()
    kv, same = _kv_check(c, kv_f, kv_s, bs)
    r = {
        "s1_max": err_rms(s1, s2)[0],
        "stream_max": err_rms(s_out, s_ref)[0],
        "y": err_rms(y_out, y_ref),
        "kv": kv,
        "old_kv_untouched": same,
    }
    r["ok"] = (
        r["s1_max"] < LIMITS["full_s1"]
        and r["stream_max"] < LIMITS["full_stream"]
        and same
        and _within(r, "y", "full_y")
        and _within(r, "kv", "kv8")
    )
    return r


def check_layer1(fl, bs, seed=0, ctx=1108):
    """run_layer(1) on synthetic route rows vs the stock tail of layer 0 and
    the stock attention half of layer 1."""
    dev = fl.dev
    st = synth_st(seed, fl.rank, dev)
    c = synth_kv(seed, ctx, bs, dev)
    kv_f = c["kv"].clone()
    dist.barrier(group=fl.group)
    s_out, y = fl.l1(1, c["pos"], st, ctx_of(c, kv_f))
    torch.accelerator.synchronize()
    s_ref, y_ref, kv_s = stock_attn_half(fl, 1, c, fl.stream_of(0, st))
    torch.accelerator.synchronize()
    kv, same = _kv_check(c, kv_f, kv_s, bs)
    r = {
        "stream_max": err_rms(s_out, s_ref)[0],
        "y": err_rms(y, y_ref),
        "kv": kv,
        "old_kv_untouched": same,
    }
    r["ok"] = (
        r["stream_max"] < LIMITS["l1_stream"]
        and same
        and _within(r, "y", "l1_y")
        and _within(r, "kv", "kv8")
    )
    return r


def check_routes(fl):
    """Layer 0's route rows + the stock tail == the stock layer-0 MoE."""
    l1, dev = fl.l1, fl.dev
    moe, ex = l1.ly0.feed_forward, l1.ex
    g = torch.Generator(device=dev).manual_seed(2101)
    h = (torch.randn(F.ROWS, F.HID, device=dev, generator=g) * 0.7).to(torch.bfloat16)
    ref = moe(h)
    p = moe._pool(h)
    tw, ids = moe.moe_router.select_experts(
        hidden_states=p, router_logits=moe._router_logits(h)
    )
    fl.K.routes.launch_gluon_bf16_moe_routes_decode_gfx950(
        p, ex.w13_weight, ex.w2_weight, ids, 0, l1.mo, inter=l1.inter, stock_round=1
    )
    got = fl.moe_tail(0, F._St(None, l1.mo, tw, ids))
    torch.accelerator.synchronize()
    return bool(torch.equal(ref.view(torch.int16), got.view(torch.int16)))


def _agree(fl, ok, what):
    v = torch.tensor([1 if ok else 0], dtype=torch.int32)
    dist.all_reduce(v, op=dist.ReduceOp.MIN, group=fl.group)
    if int(v.item()) == 0:
        raise RuntimeError(
            f"--monokernel: fused layer self-check failed ({what}; this rank ok={ok})"
        )


def compile_and_check(lm, fl):
    from vllm.forward_context import set_forward_context

    dev, f32 = fl.dev, torch.float32
    with set_forward_context(None, lm.vllm_config):
        kinds: dict[tuple[bool, bool], int] = {}
        for L in fl.full.a:
            w = fl.full.w[L + 1]
            kinds.setdefault((w.csc is not None, w.swa), L)
        s = torch.zeros(F.ROWS, F.HID, dtype=f32, device=dev)
        y = torch.zeros(F.ROWS, F.HID, dtype=torch.bfloat16, device=dev)
        st = F._St(
            s,
            fl.l1.mo,
            torch.zeros(F.ROWS, F.TOPK, dtype=f32, device=dev),
            torch.zeros(F.ROWS, F.TOPK, dtype=torch.int32, device=dev),
        )
        for bs in F.KV_BLOCKS:
            c = synth_kv(0, 64, bs, dev)
            for L in kinds.values():
                fl.full(L, c["pos"], s, y, ctx_of(c, c["kv"]), compile_only=True)
            fl.l1(1, c["pos"], st, ctx_of(c, c["kv"]), compile_only=True)
        torch.accelerator.synchronize()
        dist.barrier(group=fl.group)
        for L in kinds.values():
            for bs in F.KV_BLOCKS:
                r = check_full(fl, L, bs)
                logger.info(
                    "Muse Spark fused layers self-check, run_full(%d) block %d: %s",
                    L,
                    bs,
                    r,
                )
                _agree(fl, r["ok"], f"run_full layer {L} block {bs}: {r}")
        _agree(fl, check_routes(fl), "layer 0 route rows")
        for bs in F.KV_BLOCKS:
            r = check_layer1(fl, bs)
            logger.info(
                "Muse Spark fused layers self-check, run_layer(1) block %d: %s", bs, r
            )
            _agree(fl, r["ok"], f"run_layer layer 1 block {bs}: {r}")
    torch.accelerator.synchronize()
    h = fl.records()
    ok = (
        h["moe"][0] == 0
        and h["layer"][0] == 0
        and h["global"][0] == 0
        and h["layer1"][0] == 0
    )
    _agree(fl, ok, f"health after the self-checks: {h}")
