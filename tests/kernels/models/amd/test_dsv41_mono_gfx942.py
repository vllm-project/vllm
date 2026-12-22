# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The gfx942 parts of the DeepSeek-V4.1 mono decode kernels
(vllm/models/deepseek_v41/amd/mono) on the GPU.

  key lists  keylist.launch, which writes K2's key lists on an index layer,
             against a reference built in torch from its documented format;
             the key words the fast K2's split units list themselves against
             that launch.
  entry seam AITER's delayed seam on the expanded residual, which the first
             layer uses with the mono layers on, against vLLM's torch seam
             on the folded weight.
  GEMV       the attention GEMV core (attention/gemv.py) and the MoE side's
             FP8 GEMV (stages/gemv.py) on the gfx942 weight copy
             (weights942.dense_copy), against a float64 product.
  MoE        the FNUZ conversion helpers, the bf16 MFMA built from two
             MFMAs, the routed experts' up/gate GEMV and their down
             projection on the gfx942 copy, against float64 references.
  fast forms the functions that the fast build (TP8 on an MI300X) uses in
             place of main's, against main's on the same
             inputs: the MXFP8 of a 32-group, the integer bf16 rounding, the
             attention's PV operand, the route with its table, the down
             stage's factor over the codes and its shared rows on wide token
             tiles, and a sum handed between lanes.

The test kernels call the same device functions as K1 and K2, one function
at a time, on random inputs of the model's shapes.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform


def _on_gfx942() -> bool:
    if not current_platform.is_rocm():
        return False
    from vllm.platforms.rocm import on_gfx942

    return on_gfx942()


if not _on_gfx942():
    pytest.skip("the gfx942 mono kernels need a gfx942 GPU", allow_module_level=True)

pytest.importorskip("flydsl")
pytest.importorskip("aiter")

import flydsl.compiler as flyc  # noqa: E402
import flydsl.expr as fx  # noqa: E402
from aiter.ops.flydsl.kernels import buffer_ops as bo  # noqa: E402
from flydsl.expr import const_expr, gpu, range_constexpr  # noqa: E402
from flydsl.expr.typing import Int32, Int64, T  # noqa: E402

from vllm.models.deepseek_v41.amd.mono.attention import gemv as G  # noqa: E402
from vllm.models.deepseek_v41.amd.mono.attention.device import (  # noqa: E402
    THREADS,
    WAVES,
    fp8x8_bf16,
    rsrc,
)
from vllm.models.deepseek_v41.amd.mono.common.gfx942 import (  # noqa: E402
    FOLD_MANT,
    FOLD_T1,
    fold_tables,
    fp4x8_fnuz,
    fp4x8_lut,
    mfma_bf16_k32,
    ocp_to_fnuz,
)
from vllm.models.deepseek_v41.amd.mono.stages import gemv as SG  # noqa: E402
from vllm.models.deepseek_v41.amd.mono.stages import moe as M  # noqa: E402
from vllm.models.deepseek_v41.amd.mono.weights942 import (  # noqa: E402
    EVEN_ODD,
    FOLD_HALVES,
    FOLD_NONE,
    FOLD_RANGE,
    codes_tile_rounds,
    dense_copy,
    fold_bases,
    fold_copy,
    fp4_drop_negative_zero_,
    fp4_fold_encode,
    fp4_tile_major,
)

HIDDEN = 5120
E2M1 = torch.tensor(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    + [-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=torch.float64,
)


def _ld(ptr, i, n=1):
    v = bo.buffer_load(rsrc(ptr), i, vec_width=n, dtype=T.i32)
    return fx.Int32(v) if n == 1 else fx.Vector(v)


def _st(v, ptr, i):
    bo.buffer_store(v, rsrc(ptr), i)


def _rel_err(got: torch.Tensor, ref: torch.Tensor) -> float:
    return (got.double() - ref).abs().max().item() / ref.abs().max().item()


# Key lists


def _keylist_reference(slot, pos, swa_idx, swa_lens, t2r, ratio, topk, bt, cb):
    from vllm.models.deepseek_v41.amd.mono.attention.plan import KEYS, TOPK

    S = slot.shape[0]
    kt = torch.full((S, KEYS), -1, dtype=torch.int64)
    klen = torch.zeros(2 * S, dtype=torch.int32)
    for t in range(S):
        live = int(slot[t]) >= 0
        nswa = int(swa_lens[t]) if live else 0
        ntopk = min((int(pos[t]) + 1) // ratio, TOPK) if live and ratio else 0
        for k in range(ntopk):
            local = int(topk[t, k])
            if local >= 0:
                # The kernel sets bit 31 of the int32 slot. For a slot below
                # 2^31 that is the slot minus 2^31.
                blk = int(bt[int(t2r[t]), local // cb])
                kt[t, k] = blk * cb + local % cb - (1 << 31)
        kt[t, ntopk : ntopk + nswa] = swa_idx[t, 0, :nswa].long()
        klen[t], klen[S + t] = ntopk + nswa, ntopk
    return kt.to(torch.int32).view(-1), klen


@pytest.mark.parametrize("ratio", [0, 1, 2, 4])
def test_keylist_matches_torch_reference(ratio):
    from vllm.models.deepseek_v41.amd.mono import keylist
    from vllm.models.deepseek_v41.amd.mono.attention.plan import KEYS, TOPK, WINDOW

    g = torch.Generator().manual_seed(ratio)
    S, reqs, cb, blocks = 6, 2, 64, 3000
    # Short and long positions, and a padded token with slot -1.
    pos = torch.tensor([3, 40, 700, 131071, 131072, 2047], dtype=torch.int64)
    slot = torch.randint(0, 1 << 30, (S,), generator=g, dtype=torch.int64)
    slot[2] = -1
    swa_lens = torch.minimum(pos + 1, torch.tensor(WINDOW)).to(torch.int32)
    swa_idx = torch.randint(0, 1 << 24, (S, 1, WINDOW), generator=g, dtype=torch.int32)
    t2r = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int32)
    topk = torch.full((S, TOPK), -1, dtype=torch.int32)
    for t in range(S):
        n = min((int(pos[t]) + 1) // max(ratio, 1), TOPK)
        topk[t, :n] = torch.randperm(max(n, (int(pos[t]) + 1) // max(ratio, 1)))[:n]
    topk[4, 10:20] = -1
    bt = torch.randint(0, 1 << 20, (reqs, blocks), generator=g, dtype=torch.int32)
    kt = torch.full((S * KEYS,), -7, dtype=torch.int32, device="cuda")
    klen = torch.full((2 * S,), -7, dtype=torch.int32, device="cuda")
    keylist.launch(
        kt,
        klen,
        slot.cuda(),
        pos.cuda(),
        swa_idx.cuda(),
        swa_lens.cuda(),
        t2r.cuda(),
        ratio,
        topk.cuda() if ratio else None,
        bt.cuda() if ratio else None,
        cb,
    )
    torch.accelerator.synchronize()
    ref_kt, ref_klen = _keylist_reference(
        slot, pos, swa_idx, swa_lens, t2r, ratio, topk, bt, cb
    )
    assert torch.equal(klen.cpu(), ref_klen)
    assert torch.equal(kt.cpu(), ref_kt)


def _build_key_words(s, ratio):
    """The key words and counts of an index source's split units in the fast
    K2 (`back.kt_loads`, `kt_word`, `kt_count`), stored where keylist.launch
    stores them: a unit (token, chunk) a CTA, its keys one a lane."""
    from vllm.models.deepseek_v41.amd.mono.attention import back
    from vllm.models.deepseek_v41.amd.mono.attention.plan import KEYS, WINDOW

    ck = back.SPLIT_KEYS_942
    nchunk = KEYS // ck

    @flyc.kernel(
        name=f"test_key_words942_{s}_{ratio}", known_block_size=[THREADS, 1, 1]
    )
    def kern(
        kt: Int64,
        klen: Int64,
        slot: Int64,
        pos: Int64,
        swa_idx: Int64,
        swa_lens: Int64,
        t2r: Int64,
        topk: Int64,
        comp_bt: Int64,
        bt_stride: Int32,
        comp_block: Int32,
    ):
        bid = fx.block_idx.x
        t, k = bid // nchunk, bid % nchunk * ck + fx.thread_idx.x % ck
        a = dict(
            slot=slot,
            pos=pos,
            swa_idx=swa_idx,
            swa_lens=swa_lens,
            t2r=t2r,
            topk=topk,
            comp_bt=comp_bt,
            bt_stride=bt_stride,
            comp_block=comp_block,
        )
        c = {"args": a, "kt_word": (ratio, WINDOW)}
        raw = back.kt_loads(a, t, k)
        kv_len, word = back.kt_word(c, t, k, raw)
        # (every thread of a token's units holds its counts, eight a key word)
        _st(word, kt, t * KEYS + k)
        _st(kv_len, klen, t)
        _st(back.kt_count(c, raw)[1], klen, s + t)

    @flyc.jit
    def launch(
        kt: Int64,
        klen: Int64,
        slot: Int64,
        pos: Int64,
        swa_idx: Int64,
        swa_lens: Int64,
        t2r: Int64,
        topk: Int64,
        comp_bt: Int64,
        bt_stride: Int32,
        comp_block: Int32,
    ):
        kern(
            kt,
            klen,
            slot,
            pos,
            swa_idx,
            swa_lens,
            t2r,
            topk,
            comp_bt,
            bt_stride,
            comp_block,
        ).launch(grid=(s * nchunk,), block=(THREADS,))

    return launch


@pytest.mark.parametrize("ratio", [1, 2, 4])
def test_fast_k2_key_words_match_keylist(ratio):
    """In the fast build an index source's K2 lists its keys in its split
    units, in place of keylist.launch between vLLM's indexer and K2. Its key
    words and counts must be that launch's KT and KLEN, word for word: rows of
    no, some and all 512 top-k entries, with -1 entries, short and empty
    windows, a top-k tail the indexer did not write, and a padded token whose
    request and top-k row are not valid (no key word takes them)."""
    from vllm.models.deepseek_v41.amd.mono import keylist
    from vllm.models.deepseek_v41.amd.mono.attention.plan import KEYS, TOPK, WINDOW

    g = torch.Generator().manual_seed(10 + ratio)
    S, reqs, cb, blocks, pad = 8, 2, 64, 3000, 6
    edge = ratio * TOPK
    pos = torch.tensor([0, 3, 40, edge - 2, edge - 1, 131071, 70000, 2047])
    slot = torch.randint(0, 1 << 30, (S,), generator=g, dtype=torch.int64)
    slot[pad] = -1
    t2r = torch.tensor([0, 0, 0, 1, 1, 1, 1 << 20, 0], dtype=torch.int32)
    swa_lens = torch.minimum(pos + 1, torch.tensor(WINDOW)).to(torch.int32)
    swa_lens[5], swa_lens[7] = 0, 17
    swa_idx = torch.randint(0, 1 << 24, (S, 1, WINDOW), generator=g, dtype=torch.int32)
    swa_idx[3, 0, 5:9] = -1
    # past a row's entries: rows another step left there
    topk = torch.randint(0, 1 << 30, (S, TOPK), generator=g, dtype=torch.int32)
    for t in range(S):
        entries = (int(pos[t]) + 1) // ratio
        n = min(entries, TOPK)
        if t != pad:
            topk[t, :n] = torch.randperm(entries, generator=g)[:n]
    topk[4, 10:20] = -1
    bt = torch.randint(0, 1 << 20, (reqs, blocks), generator=g, dtype=torch.int32)
    ins = [t.cuda() for t in (slot, pos, swa_idx, swa_lens, t2r, topk, bt)]

    def buffers():
        # a guard past each list's end: no word outside the lists is written
        return [
            torch.full((n + 64,), -7, dtype=torch.int32, device="cuda")
            for n in (S * KEYS, 2 * S)
        ]

    ref_kt, ref_klen = buffers()
    keylist.launch(ref_kt, ref_klen, *ins[:5], ratio, ins[5], ins[6], cb)
    kt, klen = buffers()
    _build_key_words(S, ratio)(
        kt.data_ptr(),
        klen.data_ptr(),
        *(t.data_ptr() for t in ins),
        blocks,
        cb,
    )
    torch.accelerator.synchronize()
    assert torch.equal(klen, ref_klen)
    assert torch.equal(kt, ref_kt)
    # every key word and count was written, and bit 31 marks compressed rows
    assert not bool((ref_kt[: S * KEYS] == -7).any())
    assert bool((ref_kt[: S * KEYS] < -1).any())


# Entry seam


def test_entry_seam_matches_torch():
    """VLLM projects the first layer's 2-D embedding x with the sum of
    hc_attn_fn over the hc copies. With the mono layers on, the seam projects
    the expanded residual (hc equal copies of x) with hc_attn_fn itself. The
    two are the same sum with the products added in another order, and the
    layer input is the same bit for bit."""
    from vllm.model_executor.kernels.mhc.aiter import mhc_pre_delayed_aiter
    from vllm.model_executor.kernels.mhc.torch import mhc_pre_delayed_torch

    hc, iters = 4, 20
    torch.manual_seed(0)
    hc3 = hc * (2 + hc)
    fn = torch.randn(hc3, hc * HIDDEN, device="cuda") * 0.02
    scale = torch.tensor([0.5, 0.7, 0.9], device="cuda")
    base = torch.randn(hc3, device="cuda") * 0.1
    x = (torch.randn(6, HIDDEN, device="cuda") * 3).to(torch.bfloat16)
    residual = x.unsqueeze(1).expand(-1, hc, -1).contiguous()
    folded = fn.view(hc3, hc, HIDDEN).sum(dim=1)
    eps = (1e-6, 1e-6, 1e-6)
    ref = mhc_pre_delayed_torch(
        residual, folded, scale, base, *eps, 2.0, iters, pre_mix=None, x=x
    )
    new = mhc_pre_delayed_aiter(
        residual, fn, scale, base, *eps, 2.0, iters, pre_mix=None
    )
    names = ("post_mix", "comb_mix", "layer_input", "next_pre_mix")
    for name, a, b in zip(names, ref, new):
        a, b = a.float().reshape(-1), b.float().reshape(-1)
        if name == "layer_input":
            assert torch.equal(a, b), name
        else:
            assert _rel_err(b, a.double()) < 1e-4, name


# GEMV


def _build_gemv(n, k, s, stage, fast=False):
    """`fast`: the attention GEMV as the gfx942 fast build issues it (the
    scale words in VGPRs, a step's LDS operands read a step ahead)."""
    tail = SG.lds_tail(k) + 8

    @fx.struct
    class Lds:
        red: fx.Array[fx.Float32, WAVES * 64 * 4, 16]
        xl: fx.Array[fx.Int32, s * G.lds_row(k // 4) + tail, 16]
        xsl: fx.Array[fx.Int32, s * G.lds_row(k // 32) + tail, 16]

    @fx.union
    class U:
        t: Lds

    @flyc.kernel(
        name=f"test_gemv942_{n}_{k}_{s}_{int(stage)}_{int(fast)}",
        known_block_size=[THREADS, 1, 1],
    )
    def kern(w: Int64, ws: Int64, x8: Int64, x8s: Int64, out: Int64):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        lds = fx.SharedAllocator().allocate(U).t.peek()
        c = {"tid": tid, "lane": tid % 64, "wave": tid // 64, "S": s}
        if const_expr(stage):
            ops = SG.gemv_fp8_loads(c, w, ws, k, bid, row_major=True)
        else:
            ops = G.gemv_loads(c, w, ws, k, bid * 16, vscale=fast)
        # A plain copy of the rows into LDS, a dword a thread a round.
        for src, dst, width in ((x8, lds.xl.ptr, k // 4), (x8s, lds.xsl.ptr, k // 32)):
            for i in range_constexpr(-(-s * width // THREADS)):
                u = tid + THREADS * i
                if u < s * width:
                    v = fx.Int32(bo.buffer_load(rsrc(src), u, vec_width=1, dtype=T.i32))
                    fx.ptr_store(v, dst + (u // width * G.lds_row(width) + u % width))
        gpu.barrier()
        if const_expr(stage):
            SG.gemv_fp8_mfmas(c, k, lds.xl.ptr, lds.xsl.ptr, lds.red.ptr, ops, rows=s)
        else:
            G.gemv_mfmas(
                c, k, lds.xl.ptr, lds.xsl.ptr, lds.red.ptr, ops, rows=s, prefetch=fast
            )
        gpu.barrier()
        if tid < 16 * s:
            r = tid % 16
            t = tid // 16
            _st(G.row_sum(lds.red.ptr, r, t), out, t * n + bid * 16 + r)

    @flyc.jit
    def launch(
        w: Int64,
        ws: Int64,
        x8: Int64,
        x8s: Int64,
        out: Int64,
    ):
        kern(w, ws, x8, x8s, out).launch(grid=(n // 16,), block=(THREADS,))

    return launch


def _fnuz_rows(x, q_order):
    """Activations [S, K] as the gfx942 kernels quantize them: FNUZ e4m3
    bytes with maximum 224 and an int32 code a group of 32, optionally with
    each 8-byte chunk in even / odd order. Also returns the float64 values."""
    s, k = x.shape
    amax = x.view(s, k // 32, 32).abs().amax(dim=2).clamp_min(1e-30)
    code = (torch.ceil(torch.log2(amax / 224.0)) + 127).clamp(1, 254)
    mul = torch.exp2(code - 127).repeat_interleave(32, 1)
    q = (x / mul).clamp(-224, 224).to(torch.float8_e4m3fnuz)
    b = q.view(torch.uint8)
    if q_order:
        b = b.view(s, k // 8, 8)[..., EVEN_ODD].reshape(s, k)
    return b.contiguous(), code.to(torch.int32), q.double() * mul.double()


@pytest.mark.parametrize(
    ("stage", "fast", "k"),
    [
        (False, False, 1280),
        (True, False, 1280),
        (False, True, 1280),
        (True, False, 288),
    ],
    ids=["attention", "moe_side", "attention_fast", "moe_side_k288"],
)
def test_gemv_matches_float64(stage, fast, k):
    """`attention_fast`: the options of the gfx942 fast build's attention
    GEMVs, whose sums are the plain call's bit for bit. `moe_side_k288`: the
    K of the shared expert's down projection at TP8, whose last K step holds
    one block of its four. A pass of two token tiles gives each token the
    sums of a pass of its own tile, bit for bit: what the fast build's wide
    tiles rest on (`plan.wide_tiles`)."""
    n, s = 64, 6
    torch.manual_seed(0)
    # Weights with a different magnitude a block, and values that quantize
    # to -0, which the gfx942 copy must turn into +0.
    w = torch.randn(n, k, device="cuda") * torch.exp2(
        torch.randint(-6, 3, (n // 32, k // 32), device="cuda").float()
    ).repeat_interleave(32, 0).repeat_interleave(32, 1)
    w[:, ::7] = -1e-9
    blk = w.view(n // 32, 32, k // 32, 32).abs().amax(dim=(1, 3)).clamp_min(1e-30)
    code = (torch.ceil(torch.log2(blk / 448.0)) + 127).clamp(1, 254)
    mul = torch.exp2(code - 127).repeat_interleave(32, 0).repeat_interleave(32, 1)
    w8 = (w / mul).clamp(-448, 448).to(torch.float8_e4m3fn)
    wdeq = w8.double() * mul.double()
    x = torch.randn(2 * s, k, device="cuda") * 3
    x[:, 5] = 400.0
    x8, xcode, xdeq = _fnuz_rows(x, q_order=False)
    wc, wcc = dense_copy(w8.view(torch.uint8), code.to(torch.uint8))

    def run(variant, t0, rows):
        out = torch.zeros(rows, n, device="cuda", dtype=torch.float32)
        _build_gemv(n, k, rows, stage, variant)(
            wc.data_ptr(),
            wcc.data_ptr(),
            x8[t0:].data_ptr(),
            xcode[t0:].data_ptr(),
            out.data_ptr(),
        )
        torch.accelerator.synchronize()
        return out

    outs = [run(variant, 0, s) for variant in sorted({False, fast})]
    out = outs[-1]
    assert not torch.isnan(out).any()
    assert _rel_err(out, xdeq[:s] @ wdeq.t()) < 1e-5
    assert torch.equal(out, outs[0])
    wide = run(fast, 0, 2 * s)
    assert torch.equal(wide, torch.cat([out, run(fast, s, s)]))


# MoE


def _build_helpers():
    @flyc.kernel(name="test_helpers942", known_block_size=[64, 1, 1])
    def kern(fp8: Int64, ocp: Int64, fp4: Int64, ab: Int64, out: Int64):
        lane = fx.thread_idx.x
        # fp8x8_bf16: 2 FNUZ words and a power-of-two scale (2^(lane % 8 - 3)).
        scale = ((lane % 8 + 124) << 23).bitcast(fx.Float32)
        w = _ld(fp8, 2 * lane, 2)
        _st(fp8x8_bf16(w[0], w[1], scale), out, 4 * lane)
        _st(ocp_to_fnuz(_ld(ocp, lane)), out, 256 + lane)
        even, odd = fp4x8_fnuz(_ld(fp4, lane))
        _st(fx.Vector.from_elements([even, odd], fx.Int32), out, 320 + 2 * lane)
        # Lane l holds A row l % 16 and B column l % 16, K 8 (l / 16) to
        # 8 (l / 16) + 7, as 4 dwords of bf16 pairs each.
        a = _ld(ab, 4 * lane, 4).bitcast(fx.BFloat16)
        b = _ld(ab, 256 + 4 * lane, 4).bitcast(fx.BFloat16)
        cc = mfma_bf16_k32(a, b, fx.Vector.filled(4, 0.0, fx.Float32))
        _st(cc.bitcast(fx.Int32), out, 448 + 4 * lane)

    @flyc.jit
    def launch(
        fp8: Int64,
        ocp: Int64,
        fp4: Int64,
        ab: Int64,
        out: Int64,
    ):
        kern(fp8, ocp, fp4, ab, out).launch(grid=(1,), block=(64,))

    return launch


def test_gfx942_conversion_helpers():
    g = torch.Generator(device="cuda").manual_seed(1)
    u8 = dict(device="cuda", dtype=torch.uint8, generator=g)
    fnuz = torch.randint(0, 256, (64 * 8,), **u8)
    fnuz[fnuz == 0x80] = 0  # 0x80 is the FNUZ NaN, which a record never holds.
    ocp = torch.randint(0, 256, (64 * 4,), **u8)
    ocp[(ocp & 0x7F) == 0x7F] = 0  # These are the OCP NaN codes.
    ocp[:8] = 0x80  # These are -0.
    fp4 = torch.randint(0, 256, (64 * 4,), **u8)
    fp4_drop_negative_zero_(fp4)
    a = torch.randn(16, 32, device="cuda").bfloat16()
    b = torch.randn(16, 32, device="cuda").bfloat16()
    a_l = a.view(16, 4, 8).permute(1, 0, 2).reshape(64, 8)
    b_l = b.view(16, 4, 8).permute(1, 0, 2).reshape(64, 8)
    ab = torch.cat([a_l.reshape(-1), b_l.reshape(-1)]).contiguous()
    out = torch.zeros(448 + 256, device="cuda", dtype=torch.int32)
    _build_helpers()(
        fnuz.data_ptr(),
        ocp.data_ptr(),
        fp4.data_ptr(),
        ab.data_ptr(),
        out.data_ptr(),
    )
    torch.accelerator.synchronize()
    lanes = torch.arange(64, device="cuda")
    scale = torch.exp2((lanes % 8 - 3).double()).repeat_interleave(8)
    ref = fnuz.view(torch.float8_e4m3fnuz).double() * scale
    assert torch.equal(out[:256].view(torch.bfloat16).double(), ref), "fp8x8_bf16"
    # An FNUZ byte is half the OCP value of the same bits.
    got = out[256:320].contiguous().view(torch.uint8).view(torch.float8_e4m3fnuz)
    ref = ocp.view(torch.float8_e4m3fn).double()
    assert torch.equal(got.double() * 2, ref), "ocp_to_fnuz"
    # 2^7 times the FNUZ bytes are the e2m1 values, the even K first.
    got = out[320:448].contiguous().view(torch.uint8).view(64, 8)
    nib = torch.stack([fp4 & 0xF, fp4 >> 4], dim=1).view(64, 8).long()
    ref = E2M1.cuda()[nib][:, EVEN_ODD]
    assert torch.equal(got.view(torch.float8_e4m3fnuz).double() * 128, ref), "fp4"
    # Lane l holds C rows 4 (l / 16) to 4 (l / 16) + 3 of column l % 16.
    cc = out[448:].view(torch.float32).view(4, 16, 4)
    got = cc.permute(0, 2, 1).reshape(16, 16).double()
    err = (got - a.double() @ b.double().t()).abs().max().item()
    assert err < 1e-4, "mfma_bf16_k32"


def _build_fold_helpers():
    @flyc.kernel(name="test_fold942", known_block_size=[64, 1, 1])
    def kern(enc: Int64, codes: Int64, bases: Int64, out: Int64):
        lane = fx.thread_idx.x
        w = _ld(enc, lane)
        cw = [_ld(codes, 2 * lane), _ld(codes, 2 * lane + 1)]
        # the tables of a row with this base, as ug_gemv_fold_942 sets them up
        t1 = fx.Int32(FOLD_T1) - _ld(bases, lane) * 0x08080808
        for b in range_constexpr(8):
            t0d, t1d = fold_tables(cw, b, t1, fx.Int32(FOLD_MANT))
            lo, hi = fp4x8_lut(w, t0d, t1d)
            _st(fx.Vector.from_elements([lo, hi], fx.Int32), out, (8 * lane + b) * 2)

    @flyc.jit
    def launch(enc: Int64, codes: Int64, bases: Int64, out: Int64):
        kern(enc, codes, bases, out).launch(grid=(1,), block=(64,))

    return launch


def test_fold_encoding_converts_to_scaled_fnuz():
    """A fold-encoded w13 dword (weights942.fp4_fold_encode) through the
    tables of a K block whose E8M0 code is d = 0 .. FOLD_RANGE above its
    row's base (fold_tables, fp4x8_lut): FNUZ bytes that are the e2m1 values
    times 2^(d - 6) exactly, the even K first."""
    g = torch.Generator(device="cuda").manual_seed(6)
    u8 = dict(device="cuda", dtype=torch.uint8, generator=g)
    fp4 = torch.randint(0, 256, (64, 4), **u8)
    fp4_drop_negative_zero_(fp4)
    d = torch.randint(0, FOLD_RANGE + 1, (64, 8), **u8)
    d[0, 0], d[0, 1] = 0, FOLD_RANGE
    base = torch.randint(100, 130, (64,), device="cuda", generator=g, dtype=torch.int32)
    codes = (base[:, None] + d).to(torch.uint8)
    out = torch.zeros(64, 8, 2, device="cuda", dtype=torch.int32)
    _build_fold_helpers()(
        fp4_fold_encode(fp4).data_ptr(),
        codes.data_ptr(),
        base.data_ptr(),
        out.data_ptr(),
    )
    torch.accelerator.synchronize()
    got = out.view(torch.uint8).view(64, 8, 8).view(torch.float8_e4m3fnuz).double()
    nib = torch.stack([fp4 & 0xF, fp4 >> 4], dim=2).view(64, 8).long()
    ref = E2M1.cuda()[nib][:, EVEN_ODD]
    want = ref[:, None, :] * torch.exp2(d.double() - 6)[:, :, None]
    assert torch.equal(got, want)


def _fp4_weights(rows, k, g):
    """Random MXFP4 rows in vLLM's layout: bytes [rows, k / 2] with the low
    nibble the lower K and -0 removed, e8m0 codes [rows, k / 32], and the
    float64 values."""
    u8 = dict(device="cuda", dtype=torch.uint8, generator=g)
    wq = torch.randint(0, 256, (rows, k // 2), **u8)
    fp4_drop_negative_zero_(wq)
    code = torch.randint(112, 128, (rows, k // 32), **u8)
    return wq, code, _fp4_values(wq, code)


def _fp4_values(wq, code):
    """The float64 values of MXFP4 rows (`_fp4_weights`' bytes and codes)."""
    rows, k = wq.shape[0], 2 * wq.shape[1]
    nib = torch.stack([wq & 0xF, wq >> 4], dim=2).view(rows, k).long()
    scale = torch.exp2(code.double() - 127).repeat_interleave(32, 1)
    return E2M1.cuda()[nib] * scale


def _build_ug(rs, n_rows, k, fold=False):
    """The ug GEMV of the waves of `rs` (a `RouteShape`: its experts those of
    the weight copy, its tokens the rows of x): gemv_fp4_pair_fast on a folded
    copy (weights942.fold_copy) with `fold`, else gemv_fp4_pair_942. A wave
    runs both tiles of its pair, or 1 (`RouteShape.ug_wave_tiles`), tile wave
    / (2 slices) of it (`moe.ug_wave_tile`), a CTA then taking half the pairs."""
    s, slices, tiles = rs.tokens, rs.ug_k_slices, rs.ug_wave_tiles
    x_row, s_row = G.lds_row(k // 4), G.lds_row(k // 32)
    pairs_cta = WAVES // slices * tiles // 2

    @fx.struct
    class Lds:
        xl: fx.Array[fx.Int32, s * x_row + 8, 16]
        xsl: fx.Array[fx.Int32, s * s_row + 8, 16]

    @fx.union
    class U:
        t: Lds

    name = f"test_ug942_{s}_{n_rows}_{k}_{slices}_{tiles}_{int(fold)}"

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def kern(w: Int64, ws: Int64, x8: Int64, x8s: Int64, out: Int64):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        lane, wave = tid % 64, tid // 64
        lds = fx.SharedAllocator().allocate(U).t.peek()
        for src, dst, width, row in (
            (x8, lds.xl.ptr, k // 4, x_row),
            (x8s, lds.xsl.ptr, k // 32, s_row),
        ):
            for i in range_constexpr(-(-s * width // THREADS)):
                u = tid + THREADS * i
                if u < s * width:
                    fx.ptr_store(_ld(src, u), dst + (u // width * row + u % width))
        gpu.barrier()
        pair = wave // slices if tiles == 2 else wave // slices % pairs_cta
        p = bid * pairs_cta + pair
        e = p // (n_rows // 32)
        rg0 = 2 * (p % (n_rows // 32))
        ks = wave % slices
        col = fx.min(lane % 16, s - 1)
        c = {"lane": lane, "wave": wave, "rs": rs}
        gemv = M.gemv_fp4_pair_fast if fold else M.gemv_fp4_pair_942
        acc = gemv(c, w, ws, e, n_rows, k, rg0, ks, lds.xl.ptr, lds.xsl.ptr, col)
        # the first tile `acc` holds
        tile0 = rg0 if tiles == 2 else rg0 + wave // (2 * slices)
        if lane % 16 < s:
            for t in range_constexpr(tiles):
                for q in range_constexpr(4):
                    row = (tile0 + t) * 16 + 4 * (lane // 16) + q
                    dst = ((ks * 64 + e) * s + lane % 16) * n_rows + row
                    _st(acc[4 * t + q], out, dst)

    @flyc.jit
    def launch(
        w: Int64,
        ws: Int64,
        x8: Int64,
        x8s: Int64,
        out: Int64,
        grid: fx.Int32,
    ):
        kern(w, ws, x8, x8s, out).launch(grid=(grid,), block=(THREADS,))

    return launch


def _ug_shape(experts, tokens, ug_groups=2):
    """The shape of an ug task over a copy of `experts` experts in gfx942's
    fast deployment, where a task of one FP4 group runs one tile a wave."""
    from vllm.models.deepseek_v41.amd.mono.common.plan import FAST_CTAS
    from vllm.models.deepseek_v41.amd.mono.stages.moe_shape import TOPK, RouteShape

    return RouteShape(experts, TOPK, tokens, 8, ug_groups, k2=FAST_CTAS)


def test_moe_up_gate_matches_float64():
    """gemv_fp4_pair_942 with FP4 rows in the copy's fp4_tile_major byte
    order, e8m0 codes in codes_tile_rounds order, and activations in LDS as
    FNUZ bytes with each 8-byte chunk in even / odd order."""
    s, experts, n_rows, k = 6, 2, 1152, HIDDEN
    rs = _ug_shape(experts, s)
    slices = rs.ug_k_slices
    g = torch.Generator(device="cuda").manual_seed(2)
    wq, code, deq = _fp4_weights(experts * n_rows, k, g)
    x = torch.randn(s, k, device="cuda", generator=g) * 2
    x[:, 3] = 300.0
    x8, xcode, xdeq = _fnuz_rows(x, q_order=True)
    out = torch.zeros(slices, 64, s, n_rows, device="cuda", dtype=torch.float32)
    grid = experts * (n_rows // 32) // (WAVES // slices)
    _build_ug(rs, n_rows, k)(
        fp4_tile_major(wq).data_ptr(),
        codes_tile_rounds(code, M.UG_ROUND_942).data_ptr(),
        x8.data_ptr(),
        xcode.data_ptr(),
        out.data_ptr(),
        grid,
    )
    torch.accelerator.synchronize()
    got = out.sum(0)[:experts]
    ref = torch.einsum("sk,erk->esr", xdeq, deq.view(experts, n_rows, k))
    assert not torch.isnan(got).any()
    assert _rel_err(got, ref) < 1e-5


@pytest.mark.parametrize("s", [1, 6], ids=["one_pick", "six_picks"])
def test_moe_up_gate_on_the_folded_copy(s):
    """gemv_fp4_pair_fast on the folded copy of w13 (weights942.fold_copy,
    what the fast build reads at TP8) gives gemv_fp4_pair_942's sums on the
    plain copy of the same weights bit for bit, and they are the float64
    product. Expert 0 takes the folded path over its whole range: every row
    half's codes span base .. base + FOLD_RANGE (its all-zero blocks carry
    any code, which the fold replaces). Expert 1's spread too widely for the
    fold (the exact path). Half the activations are scaled down by up to
    2^-12, so a group's bytes reach the subnormals and one MFMA mixes them
    with the group's largest. A wave that runs one tile of its pair
    (`RouteShape.ug_wave_tiles` 1: the fast build's one FP4 group an ug task)
    gives the same partial sums on either copy. This runs on one GPU, so CI
    covers the TP8 width without an 8-GPU node."""
    experts, n_rows, k = 2, 2 * 288, HIDDEN
    g = torch.Generator(device="cuda").manual_seed(5)
    wq, code, _ = _fp4_weights(experts * n_rows, k, g)
    u8 = dict(device="cuda", dtype=torch.uint8, generator=g)
    hk = k // 32 // FOLD_HALVES
    base = torch.randint(100, 131, (n_rows, FOLD_HALVES, 1), **u8)
    d = torch.randint(0, FOLD_RANGE + 1, (n_rows, FOLD_HALVES, hk), **u8)
    d[:, :, 0], d[:, :, 1] = 0, FOLD_RANGE
    code[:n_rows] = (base + d).view(n_rows, k // 32)
    zero = torch.rand(n_rows, k // 32, device="cuda", generator=g) < 0.1
    wq[:n_rows].view(n_rows, k // 32, 16)[zero] = 0
    code[:n_rows][zero] = 250
    x = torch.randn(s, k, device="cuda", generator=g) * 2
    down = torch.randint(0, 13, (s, k), device="cuda", generator=g)
    x = x * torch.exp2(-down * (torch.rand(s, k, device="cuda", generator=g) < 0.5))
    x[:, 3] = 300.0
    x8, xcode, xdeq = _fnuz_rows(x, q_order=True)
    w3, code3 = wq.view(experts, n_rows, k // 2), code.view(experts, n_rows, k // 32)
    plain_copy = (fp4_tile_major(wq), codes_tile_rounds(code, M.UG_ROUND_942))
    fold = fold_copy(w3, code3)[:2]  # the ug reads the bases past the codes
    # expert 0 folds in every row half; expert 1 has row halves that do not
    bases = fold_bases(w3, code3)[1]
    assert bool((bases[0] != FOLD_NONE).all()) and bool((bases[1] == FOLD_NONE).any())
    # the plain copy and the folded one, each at two FP4 groups an ug task
    # (two tiles a wave) and at one (one tile); a wave half of K either way
    outs = []
    for on_fold, (w, ws) in ((False, plain_copy), (True, fold)):
        for ug_groups in (2, 1):
            rs = _ug_shape(experts, s, ug_groups)
            slices, tiles = rs.ug_k_slices, rs.ug_wave_tiles
            assert (slices, tiles) == (2, ug_groups)
            out = torch.zeros(slices, 64, s, n_rows, device="cuda", dtype=torch.float32)
            grid = experts * (n_rows // 32) // (WAVES // slices * tiles // 2)
            _build_ug(rs, n_rows, k, on_fold)(
                w.data_ptr(), ws.data_ptr(), x8.data_ptr(), xcode.data_ptr(),
                out.data_ptr(), grid,
            )  # fmt: skip
            torch.accelerator.synchronize()
            outs.append(out[:, :experts])
    plain = outs[0]
    deq = _fp4_values(wq, code).view(experts, n_rows, k)
    ref = torch.einsum("sk,erk->esr", xdeq, deq)
    assert not torch.isnan(plain).any()
    assert _rel_err(plain.sum(0), ref) < 1e-5
    assert all(torch.equal(out, plain) for out in outs[1:])
    # the stage adds a wave's K slices pairwise (`ug_gate_up_942`), the same
    # for both copies: equal partial sums give equal sums
    assert torch.equal(outs[2].sum(0), plain.sum(0))


def test_fast_build_needs_304_cus_and_no_batch_invariance(monkeypatch):
    """A whole layer's K1 and K2 take the fast build (K2 one CTA a CU, on the
    folded copy of w13, its ug tasks of one FP4 group up to 18 rows, merged
    with the next layer's K1 at 6 rows, an index source's keys listed by its
    split units) only at TP8 on an MI300X (304 compute units), and not under
    VLLM_BATCH_INVARIANT.
    The FFN launch, TP4 and every other deployment keep the 256-CTA kernels,
    the plain copy and main's peer buffer: none of their builds selects a fast
    path, but for the tuned seam of a DSpark draft layer's FFN launch beside a
    fast K2. So does an MI325X, a gfx942 GPU with the same compute units, alone
    or in a TP group with MI300X (`test_fast_build_is_for_an_mi300x_only`)."""
    from vllm.models.deepseek_v41.amd.mono import layer
    from vllm.models.deepseek_v41.amd.mono.common import arch, plan
    from vllm.models.deepseek_v41.amd.mono.layer import MonoBuild
    from vllm.models.deepseek_v41.amd.mono.runner import DSV41MonoLayer, ug_groups_at
    from vllm.models.deepseek_v41.amd.mono.stages.moe_shape import route_shape
    from vllm.models.deepseek_v41.amd.mono.weights942 import folded

    def selected(key):
        return (key.fast, key.tuned_front, key.tuned_seam, key.back_fast)

    def peer_regions():
        # the TP8 peer buffer past main's two tagged halves
        return layer.peer_alloc_bytes(8) - 2 * layer.peer_half_bytes(8)

    def ug_split(tp):
        # K2's FP4 groups an ug task at 6, 18 and 24 rows, then the w13 tiles
        # a wave runs where a task takes one group
        groups = [ug_groups_at(tp, rows) for rows in (6, 18, 24)]
        one = route_shape(layer._moe_key(MonoBuild(6, tp, 0, ug_groups=1)))
        return groups + [one.ug_wave_tiles]

    def draft():
        # a DSpark draft layer's FFN launch: its seam alone follows K2's grid
        # (a key holds the grid of the process state it is made in)
        return MonoBuild(6, 8, 0, ffn=True, experts=128, topk=3)

    def mergeable(tp):
        # the step widths, of one to three requests, whose K1 has the split
        # plan: the only ones a gfx942 runner may run a layer's K2 and the
        # next layer's K1 as one launch at (`DSV41MonoLayer.merges`)
        rows = (6, 7, 12, 18)
        return [s for s in rows if layer._k1_split(MonoBuild(s, tp, 0)) is not None]

    def own_keys(tp):
        # whether an index source's K2 lists the layer's keys itself, with no
        # keylist.launch between vLLM's indexer and K2
        return not DSV41MonoLayer._keylist(MonoBuild(6, tp, 2, index=True))

    names = {
        current_platform.get_device_name(i)
        for i in range(current_platform.device_count())
    }
    cus = current_platform.num_compute_units(0)
    fast = cus == plan.FAST_CTAS and names == {plan.FAST_DEVICE}
    try:
        monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
        plan.one_cta_a_cu.cache_clear()
        assert arch.k2_ctas(8) == (plan.FAST_CTAS if fast else plan.BLOCKS)
        assert arch.k2_ctas(4) == plan.BLOCKS
        assert folded(2304 // 8) == fast and not folded(2304 // 4)
        assert peer_regions() == (2 * layer.rsag_bytes() if fast else 0)
        assert selected(MonoBuild(6, 8, 0)) == (fast,) * 4
        assert (draft().ctas, draft().k2) == (plan.BLOCKS, arch.k2_ctas(8))
        assert selected(draft()) == (False, False, fast, False)
        # (its tuned seam polls tagged pairs: gfx942's TP8 peer buffer has no
        # tag-free regions)
        assert not draft().dense_seam
        for off in (MonoBuild(6, 8, 0, ffn=True), MonoBuild(6, 4, 0)):
            assert off.ctas == plan.BLOCKS and not any(selected(off))
        assert ug_split(8) == ([1, 1, 2, 1] if fast else [2] * 4)
        assert ug_split(4) == [2] * 4
        assert mergeable(8) == ([6] if fast else []) and mergeable(4) == []
        assert own_keys(8) == fast and not own_keys(4)
        monkeypatch.setenv("VLLM_BATCH_INVARIANT", "1")
        plan.one_cta_a_cu.cache_clear()
        assert arch.k2_ctas(8) == plan.BLOCKS
        assert not folded(2304 // 8) and peer_regions() == 0
        assert not any(selected(MonoBuild(6, 8, 0))) and not any(selected(draft()))
        assert not draft().dense_seam
        assert ug_split(8) == [2] * 4 and mergeable(8) == []
        assert not own_keys(8)
        # a gfx942 GPU of another size (the mono layer itself needs 256 CUs)
        monkeypatch.delenv("VLLM_BATCH_INVARIANT")
        monkeypatch.setattr(
            type(current_platform),
            "num_compute_units",
            classmethod(lambda cls, device_id=0: plan.BLOCKS),
        )
        plan.one_cta_a_cu.cache_clear()
        assert arch.k2_ctas(8) == plan.BLOCKS and not folded(2304 // 8)
        assert peer_regions() == 0
        assert not any(selected(MonoBuild(6, 8, 0))) and not any(selected(draft()))
        assert not draft().dense_seam
        assert ug_split(8) == [2] * 4 and mergeable(8) == []
        assert not own_keys(8)
    finally:
        monkeypatch.undo()
        plan.one_cta_a_cu.cache_clear()


def test_fast_build_is_for_an_mi300x_only(monkeypatch):
    """Of the gfx942 GPUs with 304 compute units, the fast build at TP8 is
    for MI300X: with every GPU the process is given an MI300X. With another
    model among them (an MI325X, which the build is not measured on, alone
    or in a TP group with MI300X), or one the platform cannot name, the
    256-CTA kernels, the plain copy of w13 and main's peer buffer stay. A
    GPU's model is the name vLLM's ROCm platform gives it
    (`plan.FAST_DEVICE`). The platform's answers are replaced here, so this
    holds on any gfx942 GPU."""
    from vllm.models.deepseek_v41.amd.mono import layer
    from vllm.models.deepseek_v41.amd.mono.common import arch, plan
    from vllm.models.deepseek_v41.amd.mono.layer import MonoBuild
    from vllm.models.deepseek_v41.amd.mono.weights942 import folded
    from vllm.platforms import interface

    assert plan.FAST_DEVICE == "AMD_Instinct_MI300X"
    mi300x, mi325x = plan.FAST_DEVICE, "AMD_Instinct_MI325X"
    # (the GPUs' names by logical id, visible GPUs, the ids assigned, fast)
    cases = (
        ((mi300x,) * 8, 8, None, True),
        ((mi325x,) * 8, 8, None, False),
        (("AMD_Instinct_MI300X_HF",) * 8, 8, None, False),
        # a TP group of both models: no rank takes the fast build
        ((mi300x,) * 7 + (mi325x,), 8, None, False),
        # `--device-ids`: the eight GPUs assigned, of sixteen visible
        ((mi300x,) * 8 + (mi325x,) * 8, 16, list(range(8)), True),
        # a GPU the platform cannot name, and none that it counts
        ((mi300x,) * 7, 8, None, False),
        ((), 0, None, False),
    )
    try:
        monkeypatch.delenv("VLLM_BATCH_INVARIANT", raising=False)
        monkeypatch.setattr(
            type(current_platform),
            "num_compute_units",
            classmethod(lambda cls, device_id=0: plan.FAST_CTAS),
        )
        for case in cases:
            names, visible, assigned, on = case
            monkeypatch.setattr(
                type(current_platform),
                "get_device_name",
                classmethod(lambda cls, device_id=0, names=names: names[device_id]),
            )
            monkeypatch.setattr(
                type(current_platform),
                "device_count",
                classmethod(lambda cls, visible=visible: visible),
            )
            monkeypatch.setattr(
                interface,
                "get_assigned_physical_gpu_ids",
                lambda assigned=assigned: assigned,
            )
            plan.one_cta_a_cu.cache_clear()
            key = MonoBuild(6, 8, 0)
            ctas = plan.FAST_CTAS if on else plan.BLOCKS
            assert arch.k2_ctas(8) == key.ctas == ctas, case
            assert folded(2304 // 8) == on, case
            regions = layer.peer_alloc_bytes(8) - 2 * layer.peer_half_bytes(8)
            assert regions == (2 * layer.rsag_bytes() if on else 0), case
            selected = (key.fast, key.tuned_front, key.tuned_seam, key.back_fast)
            assert selected == (on,) * 4, case
    finally:
        monkeypatch.undo()
        plan.one_cta_a_cu.cache_clear()


def _build_down(s, experts, inter_real, fast=False):
    """`fast`: the gfx942 fast build's down functions (TP8: the codes as f32
    factors in LDS, the activation scales as f32 in MIDS)."""
    inter = -(-inter_real // 128) * 128
    d = SimpleNamespace(inter_real=inter_real, inter=inter, mid_words=inter // 4)

    @fx.struct
    class Lds:
        fcl: fx.Array[fx.Int32, WAVES * M.down_fc_words(d), 16]

    @fx.union
    class U:
        t: Lds

    @flyc.kernel(
        name=f"test_down942_{s}_{inter_real}_{int(fast)}",
        known_block_size=[THREADS, 1, 1],
    )
    def kern(w2: Int64, w2s: Int64, mid: Int64, mids: Int64, out: Int64):
        # FlyDSL keys its compile cache on the source and the scalar closure
        # values. `d` is not a scalar, so `inter_real` is read here as one:
        # otherwise the TP8 build would reuse the TP4 kernel.
        assert d.inter_real == inter_real
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        lane, wave = tid % 64, tid // 64
        task = bid * WAVES + wave
        e = task // (HIDDEN // 16)
        tt = task % (HIDDEN // 16)
        c = {
            "lane": lane,
            "wave": wave,
            "args": {"w2": w2, "w2_s": w2s},
            "d": d,
            "mid": mid,
            "mids": mids,
            "rs": SimpleNamespace(experts=experts, picks=s),
        }
        kc = d.inter_real // 32
        acc = fx.Vector.filled(4, 0.0, fx.Float32)
        if const_expr(fast):
            c["fcl"] = fx.SharedAllocator().allocate(U).t.peek().fcl.ptr
            c.update(M.down_fc_addrs(c))
            wd, sc = M.down_weights_fast(c, e, tt)
            bvs, sxs = M.mid_operands_fast(c, 0, s)
            M.down_fc_store(c, sc[0])
            for b in range_constexpr(kc):
                fv = fx.Vector(
                    fx.ptr_load(
                        c["fc_get"] + 16 * b,
                        result_type=fx.Vector.make_type(4, fx.Int32),
                    )
                )
                fcs = [fx.Int32(fv[q]).bitcast(fx.Float32) for q in range(4)]
                sf = sxs[b].bitcast(fx.Float32)
                acc = M.fp4_mfma_fast(acc, wd[b], bvs[b], fcs, sf)
        else:
            wd, sc = M.down_weights_942(c, e, tt)
            bvs, sxs = M.mid_operands_942(c, 0, s)
            for b in range_constexpr(kc):
                codes = [M.code_byte(sc, q * kc + b) for q in range(4)]
                acc = M.fp4_mfma_942(acc, wd[b], bvs[b], codes, sxs[b] - 120)
        if lane % 16 < s:
            for q in range_constexpr(4):
                row = e * HIDDEN + tt * 16 + 4 * (lane // 16) + q
                _st(acc[q], out, (lane % 16) * (experts * HIDDEN) + row)

    @flyc.jit
    def launch(
        w2: Int64,
        w2s: Int64,
        mid: Int64,
        mids: Int64,
        out: Int64,
        grid: fx.Int32,
    ):
        kern(w2, w2s, mid, mids, out).launch(grid=(grid,), block=(THREADS,))

    return launch


@pytest.mark.parametrize("tp", [4, 8])
def test_moe_down_matches_float64(tp):
    """down_weights_942, mid_operands_942 and fp4_mfma_942 with w2 in the
    copy's fp4_tile_major byte order, against intermediate rows in the layout
    that ug_mid_store_942 writes. At TP8 a w2 row is 288 wide and ends in one
    K block, which takes the one-dword tail load, and the fast build's
    functions (down_weights_fast, mid_operands_fast, down_fc_store,
    fp4_mfma_fast) give the same sums bit for bit. This runs on one GPU, so
    CI covers the TP8 width without an 8-GPU node."""
    s, experts = 6, 2
    inter_real = 2304 // tp
    inter = -(-inter_real // 128) * 128
    g = torch.Generator(device="cuda").manual_seed(3)
    wq, code, deq = _fp4_weights(experts * HIDDEN, inter_real, g)
    y = torch.randn(s, inter_real, device="cuda", generator=g)
    y[:, 7] = -50.0
    y8, ycode, ydeq = _fnuz_rows(y, q_order=False)
    mid = torch.zeros(s, inter, device="cuda", dtype=torch.uint8)
    mid[:, :inter_real] = y8
    # Within each 128-byte step, the four 8-byte chunks of lane group j are
    # together, and each chunk holds the even K first.
    steps = inter // 128
    mid = mid.view(s, steps, 4, 4, 8)[..., EVEN_ODD].permute(0, 1, 3, 2, 4)
    mid = mid.contiguous().view(s, inter)
    mids = torch.full((s, inter // 32), 127, device="cuda", dtype=torch.int32)
    mids[:, : inter_real // 32] = ycode
    w2 = fp4_tile_major(wq)
    # the fast build's MIDS hold a block's scale as f32, 2^(code - 120)
    scales = torch.exp2(mids.float() - 120).view(torch.int32)
    outs = []
    for fast in (False, True)[: 2 if tp == 8 else 1]:
        out = torch.zeros(s, experts * HIDDEN, device="cuda", dtype=torch.float32)
        _build_down(s, experts, inter_real, fast)(
            w2.data_ptr(),
            code.data_ptr(),
            mid.data_ptr(),
            (scales if fast else mids).data_ptr(),
            out.data_ptr(),
            experts * HIDDEN // 16 // WAVES,
        )
        torch.accelerator.synchronize()
        outs.append(out)
    assert not torch.isnan(outs[0]).any()
    assert _rel_err(outs[0], ydeq @ deq.t()) < 1e-5
    # the fast build's down functions: the same sums bit for bit
    assert all(torch.equal(out, outs[0]) for out in outs)


def _down_both(wq, code, mid8, mids):
    """`_build_down`'s two arms at the TP8 width on the same rows: w2 bytes
    `wq` and codes `code` (`_fp4_weights`' layout), the picks' MID bytes
    `mid8` [6, 288] and their groups' codes `mids` [6, 9]. -> main's output
    and the fast build's, [6, rows] f32 each."""
    s, experts, inter_real = mid8.shape[0], wq.shape[0] // HIDDEN, mid8.shape[1]
    inter = -(-inter_real // 128) * 128
    mid = torch.zeros(s, inter, device="cuda", dtype=torch.uint8)
    mid[:, :inter_real] = mid8
    # the layout `ug_mid_store_942` writes (`test_moe_down_matches_float64`)
    mid = mid.view(s, inter // 128, 4, 4, 8)[..., EVEN_ODD].permute(0, 1, 3, 2, 4)
    mid = mid.contiguous().view(s, inter)
    codes = torch.full((s, inter // 32), 127, device="cuda", dtype=torch.int64)
    codes[:, : inter_real // 32] = mids
    # the fast build's MIDS word of a code: `ug_mid_store_942`'s (code + 7) << 23
    words = ((codes + 7) << 23) & 0xFFFFFFFF
    words = torch.where(words >= 1 << 31, words - (1 << 32), words).to(torch.int32)
    codes = codes.to(torch.int32)
    w2 = fp4_tile_major(wq)
    outs = []
    for fast in (False, True):
        out = torch.zeros(s, experts * HIDDEN, device="cuda", dtype=torch.float32)
        _build_down(s, experts, inter_real, fast)(
            w2.data_ptr(),
            code.data_ptr(),
            mid.data_ptr(),
            (words if fast else codes).data_ptr(),
            out.data_ptr(),
            experts * HIDDEN // 16 // WAVES,
        )
        torch.accelerator.synchronize()
        outs.append(out)
    return outs


def test_fast_down_factor_matches_main_over_the_codes():
    """The down stage scales a K block's MFMA result by 2^(the w2 block's
    code + the MID group's code - 247). Main (`fp4_mfma_942`) builds the
    factor from the sum of the two codes; the fast build (`fp4_mfma_fast`)
    multiplies by the MID group's scale, an f32 in MIDS, and then by the w2
    code's power of two.

    Every pair of a w2 code in 100 .. 135 and a MID code in 86 .. 126 (the
    codes `code_ceil` gives a group of finite values): the same sums bit for
    bit, and the float64 product.

    Where the two differ, and each side's behaviour there:

    - an all-zero w2 block whose stored code plus the MID code is 119 or 375:
      main's factor is an infinity, so its rows of that block are NaN (0
      times the infinity). The fast build's rows are the sums of their other
      blocks, unless the stored code is 255;
    - an all-zero w2 block with the stored code 255: the fast build's factor
      of the block is an infinity under every MID code, and its rows of that
      block are NaN. Main's are NaN only under the MID code 120 (the sum 375).

    The released DeepSeek-V4.1-Flash weights have no all-zero block, so
    neither case occurs with them.

    A MID group of NaNs has the code 254 and NaN bytes (`ug_mid_store_942`):
    its pick's rows are NaN in both builds."""
    s, experts, inter_real = 6, 2, 288
    kc = inter_real // 32
    rows = experts * HIDDEN
    g = torch.Generator(device="cuda").manual_seed(5)
    r = torch.arange(rows, device="cuda")
    b = torch.arange(kc, device="cuda")
    fnuz = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fnuz).double()

    def values(mid8, mids):
        """The picks' float64 values: FNUZ bytes times 2^(code - 127)."""
        scale = torch.exp2(mids.double() - 127).repeat_interleave(32, 1)
        return fnuz.cuda()[mid8.long()] * scale

    # every (w2 code, MID code) pair of the finite ranges, a pair a K block
    wq, code, _ = _fp4_weights(rows, inter_real, g)
    code[:] = (100 + (5 * r[:, None] + 7 * b[None, :]) % 36).to(torch.uint8)
    mid8 = torch.randint(0, 256, (s, inter_real), device="cuda", generator=g)
    mid8 = torch.where(mid8 == 0x80, 0, mid8).to(torch.uint8)  # no NaN byte
    mids = 86 + (6 * b[None, :] + torch.arange(s, device="cuda")[:, None]) % 41
    pairs = {
        (int(c), int(m))
        for blk in range(kc)
        for c in code[:36, blk].tolist()
        for m in mids[:, blk].tolist()
    }
    assert len(pairs) == 36 * 41
    main, fast = _down_both(wq, code, mid8, mids)
    assert bool(main.isfinite().all()) and bool(main.any())
    assert _rel_err(main, values(mid8, mids) @ _fp4_values(wq, code).t()) < 1e-5
    assert torch.equal(fast, main), "the fast factors on a pair of finite codes"

    # all-zero blocks under stored codes that make a factor an infinity:
    # every 64th row all zero, the 64 rows after it with one zero block
    c0s = torch.tensor([0, 33, 34, 248, 249, 255], device="cuda", dtype=torch.uint8)
    c0 = c0s[(r // 128) % len(c0s)]
    zero = torch.zeros(rows, kc, device="cuda", dtype=torch.bool)
    zero[r % 128 == 0] = True
    one = (r % 128 >= 1) & (r % 128 <= 64)
    zero[one, (r[one] % kc)] = True
    wq.view(rows, kc, 16)[zero] = 0
    code[zero] = c0[:, None].expand(-1, kc)[zero]
    # picks 0 .. 3: one MID code a pick; picks 4, 5: NaN groups (the code 254,
    # all NaN bytes, and NaN bytes among zeros in one K block)
    mids = torch.tensor([86, 119, 120, 126, 254, 254], device="cuda")[:, None]
    mids = mids.expand(-1, kc).contiguous()
    mid8[4] = 0x80
    mid8[5] = 0
    mid8[5, 96:128:5] = 0x80
    main, fast = _down_both(wq, code, mid8, mids)
    sums = code.long()[None, :, :] + mids[:4, None, :]  # [pick, row, block]
    inf_main = (zero[None] & ((sums == 119) | (sums == 375))).any(2)
    inf_fast = (zero & (code == 255)).any(1)[None].expand(4, -1)
    assert bool(inf_main.any()) and bool(inf_fast.any())
    assert bool((inf_main & ~inf_fast).any()) and bool((inf_fast & ~inf_main).any())
    assert torch.equal(main[:4].isnan(), inf_main), "main's rows of an infinite factor"
    assert torch.equal(fast[:4].isnan(), inf_fast), "the fast rows of one"
    both = ~inf_main & ~inf_fast
    assert bool(both.any()) and bool((zero.any(1)[None] & both).any())
    assert torch.equal(fast[:4][both], main[:4][both]), "rows of finite factors"
    ref = values(mid8[:4], mids[:4]) @ _fp4_values(wq, code).t()
    err = (main[:4].double() - ref).abs()[both].max() / ref.abs()[both].max()
    assert err < 1e-5, err
    # a NaN group's pick: NaN in every row, in both builds
    assert bool(main[4:].isnan().all()) and bool(fast[4:].isnan().all())


def _build_down_shared(n, s, fast):
    """`moe.down_shared` of one down task a CTA (16 of the `n` rows) on the
    MoE stages' own LDS (`moe.moe_smem`), the shared intermediate polled from
    tagged pairs as the shared stage leaves it: the rows it stores for the
    combine (`sdl`) -> `out`. `fast`: on the route shape of gfx942's fast
    build, whose down stage takes wide token tiles (`moe.down_tiles`)."""
    from vllm.models.deepseek_v41.amd.mono.common import plan
    from vllm.models.deepseek_v41.amd.mono.common.sync import Addr, Mailbox, Space
    from vllm.models.deepseek_v41.amd.mono.stages.moe_shape import RouteShape

    rs = RouteShape(384, 6, s, 8, ctas=plan.FAST_CTAS if fast else plan.BLOCKS)
    Smem = M.moe_smem(s, rs, False)
    offs = M.stage_lds(s, rs)["offsets"]

    @fx.union
    class U:
        t: Smem  # type: ignore[valid-type]

    @flyc.kernel(
        name=f"test_down_shared942_{n}_{s}_{int(fast)}",
        known_block_size=[THREADS, 1, 1],
    )
    def kern(sw2: Int64, sw2s: Int64, smq: Int64, smc: Int64, out: Int64):
        # FlyDSL keys its compile cache on the scalar closure values: the
        # shape's are read here as scalars (`_build_down`).
        assert (rs.tokens, rs.fast) == (s, fast)
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        lds = fx.SharedAllocator().allocate(U).t.peek()
        c = {
            "S": s,
            "tid": tid,
            "lane": tid % 64,
            "wave": tid // 64,
            "rs": rs,
            "d": rs.dims,
            "args": {"sw2": sw2, "sw2_s": sw2s},
            "poll": Mailbox(fx.Int32(1)).poll,
            "smq": Addr("smq", Space.SCRATCH, smq),
            "smc": Addr("smc", Space.SCRATCH, smc),
            "red": lds.red.ptr,
            "shared_xl": lds.stage.ptr + offs["shared_xl"],
            "shared_xsl": lds.stage.ptr + offs["shared_xsl"],
            "sdl": lds.stage.ptr + offs["sdl"],
        }
        M.down_shared(c, [bid])
        if tid < 16 * s:
            _st(fx.ptr_load(c["sdl"] + tid), out, tid // 16 * n + bid * 16 + tid % 16)

    @flyc.jit
    def launch(sw2: Int64, sw2s: Int64, smq: Int64, smc: Int64, out: Int64):
        kern(sw2, sw2s, smq, smc, out).launch(grid=(n // 16,), block=(THREADS,))

    return launch


@pytest.mark.parametrize("s", [12, 17])
def test_fast_down_shared_rows_match_main(s):
    """The fast build's down stage polls the shared expert's intermediate and
    runs its down projection 12 tokens a pass up to 18 rows (`moe.down_tiles`)
    where main takes 6. The rows `down_shared` leaves for the combine are
    main's bit for bit, at a step of one wide tile and at one of a wide tile
    and five tokens, on the TP8 share's K of 288 and its LDS layout
    (`moe.stage_lds`)."""
    n, k = 64, 2304 // 8
    g = torch.Generator(device="cuda").manual_seed(6)
    w8 = (torch.randn(n, k, device="cuda", generator=g) * 64).clamp(-448, 448)
    w8 = w8.to(torch.float8_e4m3fn)
    code = torch.randint(
        118, 126, (n // 32, k // 32), device="cuda", generator=g, dtype=torch.uint8
    )
    mul = torch.exp2(code.double() - 127)
    wdeq = w8.double() * mul.repeat_interleave(32, 0).repeat_interleave(32, 1)
    sw2, sw2s = dense_copy(w8.view(torch.uint8), code)
    y = torch.randn(s, k, device="cuda", generator=g) * 3
    y8, ycode, ydeq = _fnuz_rows(y, q_order=False)

    def pairs(words):
        """`words` as the mailbox holds them: (word, the launch's tag)."""
        p = torch.ones(words.numel(), 2, device="cuda", dtype=torch.int32)
        p[:, 0] = words.reshape(-1)
        return p

    # SMQ: a token's 72 words of FNUZ bytes; SMC: its 9 groups' codes
    smq, smc = pairs(y8.view(torch.int32)), pairs(ycode)
    outs = []
    for wide in (False, True):
        out = torch.zeros(s, n, device="cuda", dtype=torch.float32)
        _build_down_shared(n, s, wide)(
            sw2.data_ptr(), sw2s.data_ptr(), smq.data_ptr(), smc.data_ptr(),
            out.data_ptr(),
        )  # fmt: skip
        torch.accelerator.synchronize()
        outs.append(out)
    main, fast = outs
    assert not torch.isnan(main).any()
    # a row's f32 sum, rounded to bf16
    assert _rel_err(main, ydeq @ wdeq.t()) < 2**-8 + 1e-5
    assert torch.equal(fast, main)


def _build_contrib(rs):
    picks = rs.picks

    @fx.struct
    class Lds:
        tab: fx.Array[fx.Int32, 2 * picks, 16]
        contrib: fx.Array[fx.Int32, 2 * picks * 8, 16]

    @fx.union
    class U:
        t: Lds

    @flyc.kernel(
        name=f"test_contrib942_{rs.tokens}_{rs.topk}", known_block_size=[THREADS, 1, 1]
    )
    def kern(tab: Int64, v: Int64, out: Int64):
        tid = fx.thread_idx.x
        lds = fx.SharedAllocator().allocate(U).t.peek()
        c = {"contrib": lds.contrib.ptr, "rs": rs}
        for i in range_constexpr(-(-2 * picks // THREADS)):
            u = tid + THREADS * i
            if u < 2 * picks:
                fx.ptr_store(_ld(tab, u), lds.tab.ptr + u)
        gpu.barrier()
        # The words of task 1, so that the task's offset is part of the address.
        for i in range_constexpr(-(-picks * 8 // THREADS)):
            u = tid + THREADS * i
            if u < picks * 8:
                pick, word = u // 8, u % 8
                w = rs.pick_w(lds.tab.ptr, pick)
                a = _ld(v, pick * 16 + 2 * word).bitcast(fx.Float32) * w
                b = _ld(v, pick * 16 + 2 * word + 1).bitcast(fx.Float32) * w
                M.contrib_store_942(c, 1, pick, word, a, b)
        gpu.barrier()
        for i in range_constexpr(-(-picks * 16 // THREADS)):
            u = tid + THREADS * i
            if u < picks * 16:
                _st(M.contrib_load_942(c, 1, u // 16, u % 16), out, u)

    @flyc.jit
    def launch(tab: Int64, v: Int64, out: Int64):
        kern(tab, v, out).launch(grid=(1,), block=(THREADS,))

    return launch


@pytest.mark.parametrize("routing", [(384, 6), (128, 3)], ids=["target", "draft"])
def test_contrib_942_is_bf16_of_product(routing):
    """contrib_store_942 and contrib_load_942 return bf16(v w) for every row of
    every pick of a 42-row step, with w the pick's route weight from the route
    table (RouteShape.pick_w). down_combine rounds this same f32 product on
    gfx950, so the gfx942 combine adds the same values."""
    from vllm.models.deepseek_v41.amd.mono.stages.moe_shape import RouteShape

    experts, topk = routing
    rs = RouteShape(experts, topk, 42, 4)
    g = torch.Generator(device="cuda").manual_seed(4)
    v = torch.randn(rs.picks, 16, device="cuda", generator=g) * 8
    w = torch.rand(rs.tokens, topk, device="cuda", generator=g)
    # A token's route table entries: its topk expert ids, then their weights.
    tab = torch.zeros(rs.tokens, 2, topk, device="cuda", dtype=torch.int32)
    tab[:, 0] = torch.randint(
        0, experts, (rs.tokens, topk), device="cuda", generator=g, dtype=torch.int32
    )
    tab[:, 1] = w.view(torch.int32)
    out = torch.zeros(rs.picks * 16, device="cuda", dtype=torch.float32)
    _build_contrib(rs)(tab.data_ptr(), v.data_ptr(), out.data_ptr())
    torch.accelerator.synchronize()
    ref = (v * w.view(rs.picks, 1)).to(torch.bfloat16).float()
    assert torch.equal(out.view(rs.picks, 16), ref)


def _build_nan_route(rs):
    """stage_route then load_route, then a flat load of each ordered pick.

    The draft's all-NaN scores pick one expert twice. load_route counts picks
    with a token bitmap, so the order table is short and the unread entries stay
    at the sentinel. The flat load of that index is the gather that faults."""
    from vllm.models.deepseek_v41.amd.mono.common.sync import Addr, Mailbox, Space

    words = rs.tab_words
    tokens, topk = rs.tokens, rs.topk
    n = tokens * topk

    @fx.struct
    class Lds:
        tab: fx.Array[fx.Int32, words, 16]
        red: fx.Array[fx.Float32, 16, 16]

    @fx.union
    class U:
        t: Lds

    @flyc.kernel(
        name=f"test_nan_route_{tokens}_{topk}", known_block_size=[THREADS, 1, 1]
    )
    def kern(logit: Int64, bias: Int64, route: Int64, x: Int64, ids: Int64):
        tid = fx.thread_idx.x
        lds = fx.SharedAllocator().allocate(U).t.peek()
        for i in range_constexpr(-(-words // THREADS)):
            u = tid + THREADS * i
            if u < words:
                fx.ptr_store(fx.Int32(0x7FFFFFFF), lds.tab.ptr + u)
        gpu.barrier()
        mb = Mailbox(fx.Int32(1))
        c = {
            "S": tokens,
            "tid": tid,
            "bid": fx.block_idx.x,
            "lane": tid % 64,
            "wave": tid // 64,
            "rs": rs,
            "red": lds.red.ptr,
            "tab": lds.tab.ptr,
            "args": {"bias": bias},
            "put": mb.put,
            "poll": mb.poll,
            "logit": Addr("logit", Space.SCRATCH, logit),
            "route": Addr("route", Space.SCRATCH, route),
        }
        for t in range_constexpr(tokens):
            M.stage_route(c, t)
        gpu.barrier()
        M.load_route(c, lds.tab.ptr)
        gpu.barrier()
        if tid < n:
            t = tid // topk
            eid = fx.ptr_load(lds.tab.ptr + (t * 2 * topk + tid % topk))
            _st(eid, ids, tid)
            pick = rs.pick_at(lds.tab.ptr, tid)
            at = x + (fx.Int64(pick) // topk) * 4
            ptr = fx.inttoptr(fx.PointerType.get(T.f32, fx.AddressSpace.Global, 4), at)
            # Kept: an unread load is deleted, and so is the fault it raises.
            _st(fx.ptr_load(ptr).bitcast(fx.Int32), ids, n + tid)

    @flyc.jit
    def launch(logit: Int64, bias: Int64, route: Int64, x: Int64, ids: Int64):
        kern(logit, bias, route, x, ids).launch(grid=(1,), block=(THREADS,))

    return launch


def test_nan_draft_route_stays_in_range():
    """10 draft tokens, 128 experts, top-3, every logit NaN.

    This is the gfx942 multi-tile shape from the capture fault. Each token's
    three ids are unique and in range, and the ordered-pick load finishes."""
    from vllm.models.deepseek_v41.amd.mono.stages.moe_shape import RouteShape

    tokens, experts, topk = 10, 128, 3
    rs = RouteShape(experts, topk, tokens, 4)
    parts = M.ROUTER_PARTS
    n_pairs = tokens * experts * parts
    nan_bits = torch.tensor(float("nan")).view(torch.int32)
    logit = torch.empty(n_pairs * 2, device="cuda", dtype=torch.int32)
    logit[0::2] = nan_bits
    logit[1::2] = 1
    route = torch.zeros(
        M.ROUTE_COPIES * tokens * 2 * topk * 2, device="cuda", dtype=torch.int32
    )
    bias = torch.zeros(experts, device="cuda", dtype=torch.float32)
    x = torch.zeros(tokens, device="cuda", dtype=torch.float32)
    ids = torch.full((2 * tokens * topk,), -1, device="cuda", dtype=torch.int32)
    _build_nan_route(rs)(
        logit.data_ptr(),
        bias.data_ptr(),
        route.data_ptr(),
        x.data_ptr(),
        ids.data_ptr(),
    )
    torch.accelerator.synchronize()
    got = ids[: tokens * topk].view(tokens, topk).cpu()
    for row in got.tolist():
        assert all(0 <= e < experts for e in row)
        assert len(set(row)) == topk


# The fast build's functions against main's on adversarial inputs
#
# gfx942's fast build (TP8 on an MI300X) replaces some of main's device
# functions by forms that take fewer instructions. The tests
# below feed both forms the same inputs, chosen for the cases where a
# shortcut could differ: group maxima at every bf16 bit pattern (zero,
# subnormals, the code boundaries, the largest finite value, infinities and
# NaNs), values exactly halfway between two FP8 bytes, and every f32 bit
# pattern for the rounding forms. One GPU each.


def _f32_code_ceil(v: torch.Tensor) -> torch.Tensor:
    """`mx.code_ceil` of f32 `v` before its clamp: the biased exponent of the
    smallest power of two >= v."""
    bits = v.view(torch.int32)
    return ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).int()


def _bf16_groups():
    """Groups of 32 bf16 values for the MXFP8 writers, as bit patterns
    [groups, 32] (int32, the low 16 bits), and each group's class: 0 a finite
    maximum, 1 an infinite one, 2 a group with a NaN.

    One group for every bf16 bit pattern p as its first value. The others:
    p with the other sign, p with the exponent one lower, the smallest
    subnormal (beside a p that is not a zero), +0, -0, values that are
    exactly halfway between two FP8 bytes of the top binade under the
    group's scale (`2^(code - 127) (136 + 16 j)`,
    j = 0 .. 6, where that is at most |p|; once with the routed coding's code
    and once with vLLM's), a tie among the FP8 subnormals under each code, and
    random patterns of magnitude at most |p|. A p that is an infinity or a
    NaN stands among finite values, and in one more group beside the other
    special value (an infinity beside a NaN; a NaN beside an infinity and a
    NaN of the other sign and another payload). The count is padded with
    groups of zeros to whole tokens of 160 groups (the groups of p = +0 and
    -0 hold zeros only, too)."""
    g = torch.Generator().manual_seed(21)
    p = torch.arange(65536, dtype=torch.int32)
    mag = p & 0x7FFF
    special = mag >= 0x7F80
    exp = (mag >> 7) & 0xFF
    # a random pattern of magnitude at most |p| (a finite one beside a special p)
    i32 = torch.int32
    cap = torch.minimum(mag, torch.tensor(0x7F7F, dtype=i32)) + 1

    def rand():
        m = torch.randint(0, 1 << 15, (65536,), generator=g, dtype=i32) % cap
        return m | (torch.randint(0, 2, (65536,), generator=g, dtype=i32) << 15)

    grp = torch.stack([rand() for _ in range(32)], 1)
    grp[:, 0] = p
    grp[:, 1] = torch.where(special, grp[:, 1], p ^ 0x8000)
    grp[:, 2] = torch.where((exp > 1) & (exp < 255), p - 0x80, grp[:, 2])
    grp[:, 3] = torch.where(mag >= 1, torch.tensor(0x0001, dtype=i32), p)
    grp[:, 4], grp[:, 5] = 0x0000, 0x8000
    # the group's maximum as an f32 and its two codes, as the writers take them
    amax = (
        torch.where(special, torch.tensor(0, dtype=i32), mag)
        .to(torch.int16)
        .view(torch.bfloat16)
        .float()
    )
    fp8_max = torch.tensor(M.FP8_MAX, dtype=torch.float32)
    routed = _f32_code_ceil(
        torch.maximum(amax, torch.tensor(1e-10))
        * torch.tensor(1.0 / M.FP8_MAX, dtype=torch.float32)
    ).clamp(1, 254)
    q = torch.maximum(amax, torch.tensor(M.FLT_MIN)) / fp8_max
    qb = q.view(torch.int32)
    vllm = torch.where(qb < 0x800000, (qb > 0x400000).int(), _f32_code_ceil(q)).clamp(
        0, 254
    )
    for first, code in ((6, routed), (14, vllm)):
        scale = torch.exp2(code.double() - 127)
        ties = [scale * (136 + 16 * j) for j in range(7)] + [scale * 1.5 * 2.0**-10]
        for k, x in enumerate(ties):
            bits = x.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
            ok = ~special & (x <= amax.double()) & (x > 0)
            grp[:, first + k] = torch.where(ok, bits, grp[:, first + k])
    # the special patterns once more, beside the other special value
    more = grp[special].clone()
    ps = p[special]
    is_inf = (ps & 0x7F) == 0
    more[:, 2] = torch.where(
        is_inf, torch.tensor(0x7FC0, dtype=i32), torch.tensor(0x7F80, dtype=i32)
    )
    other_nan = ((ps ^ 0x8000) & 0xFF80) | (((ps & 0x7F) ^ 0x15) | 1)
    more[:, 1] = torch.where(is_inf, more[:, 1], other_nan)
    kind = torch.cat(
        [
            torch.where(special, torch.where((p & 0x7F) == 0, 1, 2), 0),
            torch.full((int(special.sum()),), 2),
        ]
    )
    grp = torch.cat([grp, more])
    pad = -grp.shape[0] % 160
    grp = torch.cat([grp, torch.zeros(pad, 32, dtype=i32)])
    assert grp.dtype == i32 and bool((grp >= 0).all()) and bool((grp < 65536).all())
    kind = torch.cat([kind, torch.zeros(pad, dtype=kind.dtype)])
    return grp, kind


def _build_x8(per: int, n: int):
    """`layer.store_x8` (main; a thread holds 8 values of a 32-group) and
    `layer.store_x8_fast` on the same groups, a thread holding `per` values
    (8, or 4 as the split norm hands them): each side's words and codes to
    its own buffers."""
    from vllm.models.deepseek_v41.amd.mono import layer as L

    lanes = 32 // per
    groups = 64 // lanes
    grid = n // groups

    @flyc.kernel(name=f"test_store_x8_{per}", known_block_size=[64, 1, 1])
    def kern(x: Int64, m8: Int64, m8s: Int64, f8: Int64, f8s: Int64):
        tid = fx.thread_idx.x
        group = fx.block_idx.x * groups + tid // lanes
        t, g = group // L.X_GROUPS, group % L.X_GROUPS
        at = group * 32 + tid % lanes * per
        col = g * 32 + tid % lanes * per
        ys = []
        for q in range_constexpr(per // 4):
            w = _ld(x, at + 4 * q, 4)
            ys += [fx.Int32(w[i]).bitcast(fx.Float32) for i in range(4)]
        if const_expr(per == 8):
            L.store_x8({"x8": m8, "x8s": m8s, "tid": tid}, t, col, ys, True)
        L.store_x8_fast({"x8": f8, "x8s": f8s, "tid": tid}, t, col, ys, True)

    @flyc.jit
    def launch(x: Int64, m8: Int64, m8s: Int64, f8: Int64, f8s: Int64):
        kern(x, m8, m8s, f8, f8s).launch(grid=(grid,), block=(64,))

    return launch


def _build_xq(tokens: int):
    """`moe.stage_xq` (main: a thread holds a 32-group of a token's bf16 row)
    and `layer.xq_chunk_k2` (K2's sq seam: a thread holds 8 values, four
    threads a group) on the same rows: each side's words and codes of both
    MXFP8 codings to its own buffers."""
    from vllm.models.deepseek_v41.amd.mono import layer as L
    from vllm.models.deepseek_v41.amd.mono.common.ops import bf_hi, bf_lo
    from vllm.models.deepseek_v41.amd.mono.common.sync import Addr, Space

    chunks = HIDDEN // 8

    @flyc.kernel(name="test_xq_chunk", known_block_size=[THREADS, 1, 1])
    def kern(
        x: Int64, mr: Int64, mrs: Int64, mv: Int64, mvs: Int64,
        fr: Int64, frs: Int64, fv: Int64, fvs: Int64,
    ):  # fmt: skip
        tid = fx.thread_idx.x
        t = fx.block_idx.x

        cm = {
            "tid": tid,
            "args": {"x": x},
            "x_cm": 0,
            "x8r": Addr("x8r", Space.SCRATCH, mr),
            "x8rs": Addr("x8rs", Space.SCRATCH, mrs),
            "x8": Addr("x8", Space.SCRATCH, mv),
            "x8s": Addr("x8s", Space.SCRATCH, mvs),
        }
        M.stage_xq(cm, t)
        cf = {
            "x8r": Addr("x8r", Space.SCRATCH, fr),
            "x8rs": Addr("x8rs", Space.SCRATCH, frs),
            "x8": Addr("x8", Space.SCRATCH, fv),
            "x8s": Addr("x8s", Space.SCRATCH, fvs),
        }
        for i in range_constexpr(-(-chunks // THREADS)):
            u = tid + THREADS * i
            live = u < chunks
            w = _ld(x, t * (HIDDEN // 2) + fx.min(u, chunks - 1) * 4, 4)
            ys = [f(fx.Int32(w[k])) for k in range(4) for f in (bf_lo, bf_hi)]
            L.xq_chunk_k2(cf, t, u * 8, ys, live)

    @flyc.jit
    def launch(
        x: Int64, mr: Int64, mrs: Int64, mv: Int64, mvs: Int64,
        fr: Int64, frs: Int64, fv: Int64, fvs: Int64,
    ):  # fmt: skip
        kern(x, mr, mrs, mv, mvs, fr, frs, fv, fvs).launch(
            grid=(tokens,), block=(THREADS,)
        )

    return launch


def _differing_groups(a, b, words: int, kind):
    """How many groups of each class differ between two buffers of `words`
    words a group: [finite, infinite maximum, with a NaN]."""
    bad = (a.view(-1, words) != b.view(-1, words)).any(1).cpu()
    return [int((bad & (kind == k)).sum()) for k in range(3)]


def test_fast_mxfp8_of_a_group_matches_main():
    """The fast build's MXFP8 of a 32-group gives main's words and codes:
    `layer.store_x8_fast` (8 values a thread and 4) against `layer.store_x8`,
    and `layer.xq_chunk_k2` against `moe.stage_xq`, both of its codings, on
    the groups of `_bf16_groups`: every bf16 bit pattern as a group's largest
    value, with FP8 ties under the group's scale beside it.

    The fast forms drop the clamp to the FP8 range where the group's code
    already bounds the quotient, and take the maximum from the values' bit
    patterns. Both hold for a finite maximum; a group whose maximum is an
    infinity or a NaN keeps main's clamp."""
    from vllm.models.deepseek_v41.amd.mono import layer as L

    grp, kind = _bf16_groups()
    n = grp.shape[0]
    tokens = n // L.X_GROUPS
    assert n % 16 == 0 and tokens * L.X_GROUPS == n
    i32 = dict(device="cuda", dtype=torch.int32)

    # store_x8 / store_x8_fast: the values as f32 words (a bf16 value each)
    x32 = (grp << 16).to("cuda").contiguous()
    found = {}
    # main's words and codes (written by the launch of 8 values a thread)
    main = [
        torch.full((tokens * L.X_WORDS,), -1, **i32),
        torch.full((tokens * L.X_GROUPS,), -1, **i32),
    ]
    for per in (8, 4):
        fast = [torch.full_like(m, -2) for m in main]
        _build_x8(per, n)(x32.data_ptr(), *[b.data_ptr() for b in main + fast])
        torch.accelerator.synchronize()
        for what, a, b, words in zip(("words", "codes"), main, fast, (8, 1)):
            assert bool((a != -1).all()), what
            found[f"store_x8_fast, {per} values a thread: {what}"] = _differing_groups(
                a, b, words, kind
            )

    # stage_xq / xq_chunk_k2: the values as a token's bf16 row
    x16 = grp.to(torch.int16).view(tokens, HIDDEN).to("cuda").contiguous()
    sizes = [tokens * M.X8_WORDS, tokens * L.X_GROUPS] * 2
    mbufs = [torch.full((s,), -1, **i32) for s in sizes]
    fbufs = [torch.full((s,), -2, **i32) for s in sizes]
    _build_xq(tokens)(x16.data_ptr(), *[b.data_ptr() for b in mbufs + fbufs])
    torch.accelerator.synchronize()
    names = ("routed coding: words", "routed coding: codes",
             "vLLM coding: words", "vLLM coding: codes")  # fmt: skip
    for name, a, b, words in zip(names, mbufs, fbufs, (8, 1, 8, 1)):
        assert bool((a != -1).all()), name
        found[f"xq_chunk_k2, {name}"] = _differing_groups(a, b, words, kind)

    counts = [int((kind == k).sum()) for k in range(3)]
    differ = {name: bad for name, bad in found.items() if any(bad)}
    assert not differ, (
        f"groups whose words or codes differ from main's, as [finite maximum, "
        f"infinite maximum, with a NaN] of {counts} groups: {differ}"
    )


def _build_rounding():
    """`ops.bf16_round` (the conversion) and the three integer forms the fast
    build rounds with, on every f32 bit pattern: thread (block b, thread t)
    takes the patterns (b << 16) | (t << 8) | i. Two words a thread, counts
    of its 256 patterns in 9 bits each. Word 0: not a NaN and a form differs
    from the conversion; a NaN that the conversion does not turn into
    0x7FC00000; a form differs from the rounding of the bit pattern (to the
    nearest even high half). Word 1: a quiet NaN with a zero low half that
    the forms do not leave as it is; a NaN that the forms round to something
    that is not a NaN."""
    from vllm.models.deepseek_v41.amd.mono.attention.front import bf16_rne
    from vllm.models.deepseek_v41.amd.mono.common.ops import bf16_round
    from vllm.models.deepseek_v41.amd.mono.stages.seam import bf16_round_int

    @flyc.kernel(name="test_bf16_rounding", known_block_size=[256, 1, 1])
    def kern(out: Int64):
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        base = (bid << 16) | (tid << 8)
        one, zero = fx.Int32(1), fx.Int32(0)
        counts = [fx.Int32(0) for _ in range(5)]
        for i in range_constexpr(256):
            b = base | i
            y = b.bitcast(fx.Float32)
            conv = bf16_round(y).bitcast(fx.Int32)
            forms = [
                bf16_rne(y).bitcast(fx.Int32),
                bf16_round_int(y).bitcast(fx.Int32),
                M.bf16_bits_rne(y) & fx.Int32(-65536),
            ]
            ref = (b + ((b >> 16) & 1) + fx.Int32(0x7FFF)) & fx.Int32(-65536)
            nan = ((b & fx.Int32(0x7FFFFFFF)) > fx.Int32(0x7F800000)).select(one, zero)
            ref_nan = ((ref & fx.Int32(0x7FFFFFFF)) > fx.Int32(0x7F800000)).select(
                one, zero
            )
            quiet = ((b & fx.Int32(0x400000)) != 0).select(one, zero) * (
                (b & fx.Int32(0xFFFF)) == 0
            ).select(one, zero)
            off_conv, off_ref = zero, zero
            for f in forms:
                off_conv = off_conv | (f != conv).select(one, zero)
                off_ref = off_ref | (f != ref).select(one, zero)
            counts[0] = counts[0] + (one - nan) * off_conv
            counts[1] = counts[1] + nan * (conv != fx.Int32(0x7FC00000)).select(
                one, zero
            )
            counts[2] = counts[2] + off_ref
            counts[3] = counts[3] + nan * quiet * (ref != b).select(one, zero)
            counts[4] = counts[4] + nan * (one - ref_nan)
        at = (bid * 256 + tid) * 2
        _st(counts[0] | (counts[1] << 9) | (counts[2] << 18), out, at)
        _st(counts[3] | (counts[4] << 9), out, at + 1)

    @flyc.jit
    def launch(out: Int64):
        kern(out).launch(grid=(65536,), block=(256,))

    return launch


def test_integer_bf16_rounding_matches_the_conversion():
    """The fast build rounds an f32 to bf16 in integer steps
    (`front.bf16_rne`, `seam.bf16_round_int`, `moe.bf16_bits_rne`: the bit
    pattern rounded to the nearest even high half) where main converts
    (`ops.bf16_round`). On every f32 bit pattern:

    - a value that is not a NaN: the three forms give the conversion's bits;
    - a NaN: the conversion gives 0x7FC00000, whatever the NaN, and the forms
      give the rounding of its bit pattern. (The conversion is compiled as
      the same integer steps followed by a select of 0x7FC00000 for a NaN.)
      A quiet NaN with a zero low half stays as it is, so it is still a NaN,
      of other bits than main's unless it is 0x7FC00000. A NaN with bits in
      its low half is rounded like a number, and 131072 of them become an
      infinity or a zero.

    So the fast build stores a NaN where main does, but not always with
    main's bits. The values the kernels round are products of values read as
    bf16 (a zero low half) and of a reciprocal square root of their sums; a
    NaN among them is an operation's result, which is quiet and has a zero
    low half."""
    out = torch.full((65536 * 256 * 2,), -1, device="cuda", dtype=torch.int32)
    _build_rounding()(out.data_ptr())
    torch.accelerator.synchronize()
    assert bool((out >= 0).all())
    w0, w1 = out[0::2], out[1::2]
    found = [
        int((w0 & 0x1FF).sum()),
        int(((w0 >> 9) & 0x1FF).sum()),
        int(((w0 >> 18) & 0x1FF).sum()),
        int((w1 & 0x1FF).sum()),
        int(((w1 >> 9) & 0x1FF).sum()),
    ]
    assert found[0] == 0, f"{found[0]} values that are not NaNs differ"
    assert found[1] == 0, f"the conversion of {found[1]} NaNs is not 0x7FC00000"
    assert found[2] == 0, f"{found[2]} patterns are not rounded to the nearest even"
    assert found[3] == 0, f"{found[3]} quiet NaNs with a zero low half change"
    # the NaNs that the rounding of the bit pattern takes out of the NaNs
    m = torch.arange(1, 1 << 23, dtype=torch.int64) | 0x7F800000
    lost = 0
    for sign in (0, 1 << 31):
        b = m | sign
        r = (b + ((b >> 16) & 1) + 0x7FFF) & 0xFFFF0000
        lost += int(((r & 0x7FFFFFFF) <= 0x7F800000).sum())
    assert lost == 131072
    assert found[4] == lost, (found[4], lost)


# (FNUZ byte, scale code) pairs whose product under the codes 1 to 3 has bits
# below a bf16's and rounds up (`test_fast_pv_operand_matches_main`)
PV_SUBNORMAL_PAIRS = 48
# The f32 bits of a NaN product on gfx942, read on an MI300X: of the FNUZ NaN
# byte (whatever the scale) and of zero times the infinite scale. They are the
# NaN the device's own arithmetic gives (its default NaN), not bits the
# kernels write, so another device may give others.
PV_NAN_PRODUCTS = frozenset({0xFFC00000})


def _build_pv_operand():
    """The attention's PV A operand of a key tile, as main's `stage_split`
    makes it and as the fast build's `back._nope_a_words` and
    `back._rope_a_words` do, from the same 4 keys' words. A thread's 16 input
    words: the keys' FNUZ words, their scale words, their rope dims' two bf16
    pair words each. Its 48 output words: main's nope operand, the fast one,
    main's rope operand, the fast one (8 dwords each: dword 2 dt + h holds
    keys 2 h and 2 h + 1 of dim dt), then the nope products' f32 bits (word
    4 j + dt: key j's dim dt)."""
    from vllm.models.deepseek_v41.amd.mono.attention import back as B
    from vllm.models.deepseek_v41.amd.mono.attention.device import pow2
    from vllm.models.deepseek_v41.amd.mono.common.ops import bf_hi, bf_lo

    def as_bf16(vals):
        """Four f32, a key each, converted to bf16: two dwords."""
        w = fx.Vector.from_elements(vals, fx.Float32).to(fx.BFloat16)
        w = w.bitcast(fx.Int32)
        return [w[0], w[1]]

    def store(words, out, at):
        for h in range(len(words) // 4):
            _st(
                fx.Vector.from_elements([words[4 * h + k] for k in range(4)], fx.Int32),
                out,
                at + 4 * h,
            )

    @flyc.kernel(name="test_pv_operand", known_block_size=[256, 1, 1])
    def kern(x: Int64, out: Int64):
        tid = fx.thread_idx.x
        u = fx.block_idx.x * 256 + tid
        # the scale byte of a nope wave: byte wave % 4 of the scale word
        sh = (tid // 64 % 4) * 8
        ws = _ld(x, 16 * u, 4)
        scs = _ld(x, 16 * u + 4, 4)
        nv = []
        for j in range_constexpr(4):
            w, scb = fx.Int32(ws[j]), fx.Int32(scs[j])
            scl = pow2((scb >> sh) & 0xFF)
            nv.append(B._fp8_pair_f32(w, scl, False) + B._fp8_pair_f32(w, scl, True))
        main = []
        for dt in range_constexpr(4):
            main += as_bf16([nv[j][dt] for j in range(4)])
        store(main, out, 48 * u)
        fast = B._nope_a_words(
            [(fx.Int32(ws[j]), fx.Int32(scs[j])) for j in range(4)], sh
        )
        store([fast[k] for k in range(8)], out, 48 * u + 8)
        store(
            [nv[j][dt].bitcast(fx.Int32) for j in range(4) for dt in range(4)],
            out,
            48 * u + 32,
        )
        rws = [_ld(x, 16 * u + 8 + 2 * j, 2) for j in range(4)]
        rv = [
            [f(fx.Int32(rw[k])) for k in range(2) for f in (bf_lo, bf_hi)] for rw in rws
        ]
        main = []
        for dt in range_constexpr(4):
            main += as_bf16([rv[j][dt] for j in range(4)])
        store(main, out, 48 * u + 16)
        fast = B._rope_a_words(rws)
        store([fast[k] for k in range(8)], out, 48 * u + 24)

    @flyc.jit
    def launch(x: Int64, out: Int64):
        kern(x, out).launch(grid=(256,), block=(256,))

    return launch


def test_fast_pv_operand_matches_main():
    """The fast build's PV operand words against main's, on every FNUZ byte
    with every scale byte (the byte in each position of a key's word, the
    scale in each byte of the scale word) and on every bf16 pattern in the
    rope dims.

    The nope dims. Main converts the product of a key's FNUZ value and its
    scale to bf16; the fast form takes the high half of the product's f32.
    The test holds each side to that, on the product's own bits:

    - a product that is a number: main stores its nearest bf16, the fast
      form its high half. These are the same value whenever a bf16 holds the
      product, which it does but for 48 (byte, scale code) pairs under the
      codes 1 to 3, where the product is a subnormal with bits below a
      bf16's that round up. K1 and the compressor floor a group's maximum at
      1e-4, so a stored code is at least 105.
    - a product that is a NaN (the FNUZ NaN byte; zero times the infinite
      scale): main stores 0x7FC0, because the conversion is compiled with a
      select that replaces every NaN by that one, and the fast form stores
      the NaN's own high half. Both are NaNs, of different bits: the product
      is the device's default NaN (`PV_NAN_PRODUCTS`, 0xFFC00000 on an
      MI300X), so the fast form stores 0xFFC0 there.

    The rope dims. The fast form copies the stored bf16; main widens it and
    converts it back, which changes a NaN to 0x7FC0 and nothing else."""
    u = torch.arange(65536, dtype=torch.int64)
    b, s = u & 0xFF, u >> 8
    base = torch.stack([b, b ^ 0x5A, (b + 1) & 0xFF, (b * 7 + 3) & 0xFF], 1)
    x = torch.zeros(65536, 16, dtype=torch.int64)
    byte = torch.zeros(65536, 4, 4, dtype=torch.int64)  # [u, key, dim]
    stored = torch.zeros(65536, 4, 4, dtype=torch.int64)  # the rope bf16
    for j in range(4):
        for pos in range(4):
            byte[:, j, pos] = base[:, (pos - j) % 4]
            x[:, j] |= byte[:, j, pos] << (8 * pos)
            # the rope dims of key j: pattern u at dim j, others beside it
            stored[:, j, pos] = u if pos == j else (u + 1 + 77 * pos) & 0xFFFF
        # the scale byte where the thread's wave reads it, other bytes beside
        sh = (b // 64 % 4) * 8
        x[:, 4 + j] = (0xA5A5A5A5 & ~(0xFF << sh)) | (s << sh)
        x[:, 8 + 2 * j] = stored[:, j, 0] | (stored[:, j, 1] << 16)
        x[:, 9 + 2 * j] = stored[:, j, 2] | (stored[:, j, 3] << 16)
    xg = x.to(torch.int32).to("cuda").contiguous()  # (wraps to the same bits)
    out = torch.full((65536, 48), -1, device="cuda", dtype=torch.int32)
    _build_pv_operand()(xg.data_ptr(), out.data_ptr())
    torch.accelerator.synchronize()
    out = out.cpu()

    def per_key(words):
        """[u, 8 dwords] -> the bf16 patterns as [u, key, dim]."""
        halves = torch.stack([words & 0xFFFF, (words >> 16) & 0xFFFF], 2)
        return halves.view(65536, 4, 4).transpose(1, 2).to(torch.int64)

    def nearest(bits):
        """f32 bit patterns (int64) of numbers -> their nearest bf16's bits."""
        f = bits.to(torch.int32).view(torch.float32)
        return f.to(torch.bfloat16).view(torch.int16).to(torch.int64) & 0xFFFF

    def is_nan32(bits):
        return (bits & 0x7FFFFFFF) > 0x7F800000

    def pairs_of(where):
        return {(int(byte[i, j, d]), int(s[i])) for i, j, d in where.nonzero().tolist()}

    # What IEEE arithmetic gives: every FNUZ value times every scale, an
    # exact f32 product. A NaN's bits are the GPU's own.
    fnuz = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fnuz).float()
    scale = (torch.arange(256, dtype=torch.int32) << 23).view(torch.float32)
    model = fnuz[None, :] * scale[:, None]  # [code, byte]
    model_bits = model.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    at = (s[:, None, None].expand_as(byte), byte)
    prod = out[:, 32:48].view(65536, 4, 4).to(torch.int64) & 0xFFFFFFFF
    nan = is_nan32(prod)
    assert torch.equal(nan, model.isnan()[at]), "other products are NaNs"
    assert torch.equal(prod[~nan], model_bits[at][~nan]), "a product's bits"
    assert int(model.isnan().sum()) == 257

    main, fast = per_key(out[:, 0:8]), per_key(out[:, 8:16])
    assert torch.equal(fast, prod >> 16), "the fast operand: the high half"
    want = torch.where(nan, torch.tensor(0x7FC0), nearest(torch.where(nan, 0, prod)))
    assert torch.equal(main, want), "main's operand: the nearest bf16, 0x7FC0"
    # where the two sides differ on a number: the 48 pairs of the model
    high = model_bits >> 16
    rounds = (
        high != nearest(torch.where(model.isnan(), 0, model_bits))
    ) & ~model.isnan()
    expect = {(bb, code) for code, bb in rounds.nonzero().tolist()}
    assert len(expect) == PV_SUBNORMAL_PAIRS and all(1 <= c <= 3 for _, c in expect)
    assert pairs_of((main != fast) & ~nan) == expect
    # the NaN products' bits
    assert set(prod[nan].tolist()) == PV_NAN_PRODUCTS, (
        f"the NaN products' f32 bits: {sorted(hex(v) for v in set(prod[nan].tolist()))}"
    )

    # rope: the fast form is the stored bf16, main's is that or, for a NaN,
    # 0x7FC0
    main, fast = per_key(out[:, 16:24]), per_key(out[:, 24:32])
    assert torch.equal(fast, stored), "the fast rope operand is not the stored bf16"
    rope_nan = (stored & 0x7FFF) > 0x7F80
    assert torch.equal(main, torch.where(rope_nan, torch.tensor(0x7FC0), stored))


def _build_route(experts: int, topk: int, tokens: int, kind: str):
    """A step's routes and its route table in LDS, dumped: `kind` "main" is
    `moe.stage_route` and `moe.load_route` as the 256-CTA build runs them,
    "fast" `moe.stage_route_fast` with a wave scoring each chunk and
    `load_route`, as the fast build does past one token tile, "one" that route
    and `route_table_one`, as it does within one tile."""
    from vllm.models.deepseek_v41.amd.mono.common.plan import BLOCKS, FAST_CTAS
    from vllm.models.deepseek_v41.amd.mono.common.sync import Addr, Mailbox, Space
    from vllm.models.deepseek_v41.amd.mono.stages.moe_shape import RouteShape

    rs = RouteShape(
        experts, topk, tokens, 8, ctas=BLOCKS if kind == "main" else FAST_CTAS
    )
    assert rs.fast == (kind != "main") and (kind != "one" or not rs.multi)
    words = rs.tab_words

    @fx.struct
    class Lds:
        tab: fx.Array[fx.Int32, words, 16]
        red: fx.Array[fx.Float32, 2 * experts, 16]

    @fx.union
    class U:
        t: Lds

    @flyc.kernel(
        name=f"test_route_{kind}_{experts}_{topk}_{tokens}",
        known_block_size=[THREADS, 1, 1],
    )
    def kern(logit: Int64, bias: Int64, route: Int64, out: Int64):
        tid = fx.thread_idx.x
        lds = fx.SharedAllocator().allocate(U).t.peek()
        for i in range_constexpr(-(-words // THREADS)):
            u = tid + THREADS * i
            if u < words:
                fx.ptr_store(fx.Int32(0x7FFFFFFF), lds.tab.ptr + u)
        gpu.barrier()
        mb = Mailbox(fx.Int32(1))
        c = {
            "S": tokens,
            "tid": tid,
            "bid": fx.block_idx.x,
            "lane": tid % 64,
            "wave": tid // 64,
            "rs": rs,
            "red": lds.red.ptr,
            "tab": lds.tab.ptr,
            "args": {"bias": bias},
            "put": mb.put,
            "poll": mb.poll,
            "logit": Addr("logit", Space.SCRATCH, logit),
            "route": Addr("route", Space.SCRATCH, route),
        }
        if const_expr(kind != "main"):
            c["early_bias"] = True
            c["route_par"] = True
        if const_expr(kind == "one"):
            c["route_fast"] = True
        for t in range_constexpr(tokens):
            if const_expr(kind == "main"):
                M.stage_route(c, t)
            else:
                M.stage_route_fast(c, t)
        gpu.barrier()
        M.load_route(c, lds.tab.ptr)
        gpu.barrier()
        for i in range_constexpr(-(-words // THREADS)):
            u = tid + THREADS * i
            if u < words:
                _st(fx.ptr_load(lds.tab.ptr + u), out, u)

    @flyc.jit
    def launch(logit: Int64, bias: Int64, route: Int64, out: Int64):
        kern(logit, bias, route, out).launch(grid=(1,), block=(THREADS,))

    return launch, rs


def _route_cases(experts: int, topk: int):
    """Tokens for the route: (name, bias group, the experts' logits, whether
    a logit is not finite). Each bias group shares one bias row: "random",
    "zero" (ties need equal biases), "pair" (two experts' biases 2^20 and
    2^20 - 1/16), "equal" and "signed zero"."""
    g = torch.Generator().manual_seed(33)
    ept = experts // 64

    def base(scale=2.0):
        return torch.randn(experts, generator=g) * scale

    def tied(ids):
        # the listed experts share the largest logit, the others far below
        x = base(0.25) - 5.0
        x[torch.tensor(ids)] = 3.0
        return x

    lane = 5
    cases = [
        ("random", "random", base(), False),
        ("every expert the same", "zero", torch.full((experts,), 0.5), False),
        (
            "a tie of topk + 1 in one chunk",
            "zero",
            tied([64 * (ept - 1) + 3 + 7 * i for i in range(topk + 1)]),
            False,
        ),
        (
            "a tie of a whole lane and two more",
            "zero",
            tied([lane + 64 * w for w in range(ept)] + [lane + 9, lane + 9 + 64]),
            False,
        ),
        (
            "a tie spread over lanes and chunks",
            "zero",
            tied(torch.randperm(experts, generator=g)[: topk + 1].tolist()),
            False,
        ),
        # scores of about 0.018 and 0.061 under biases 2^20 and 2^20 - 1/16:
        # both sums round to 2^20
        (
            "equal sums of different scores and biases",
            "pair",
            torch.cat([torch.tensor([-8.0, -5.6]), base()[2:]]),
            False,
        ),
        ("every score zero", "random", torch.full((experts,), -1e30), False),
        (
            "every score zero, equal biases",
            "equal",
            torch.full((experts,), -1e30),
            False,
        ),
        (
            "every score zero, signed zero biases",
            "signed zero",
            torch.full((experts,), -1e30),
            False,
        ),  # fmt: skip
        (
            "one NaN logit",
            "random",
            base().index_fill(0, torch.tensor([17]), torch.nan),
            True,
        ),
        ("every logit NaN", "random", torch.full((experts,), torch.nan), True),
        (
            "one +inf logit",
            "random",
            base().index_fill(0, torch.tensor([70]), torch.inf),
            True,
        ),
        (
            "+inf and -inf logits",
            "random",
            base()
            .index_fill(0, torch.tensor([1, 65, 100]), torch.inf)
            .index_fill(0, torch.tensor([2, 66, 101, 127]), -torch.inf),
            True,
        ),
        (
            "the largest and smallest finite logits",
            "random",
            base()
            .index_fill(0, torch.tensor([9, 77]), 3.4028234663852886e38)
            .index_fill(0, torch.tensor([10, 78]), -3.4028234663852886e38),
            False,
        ),
    ]
    biases = {
        "random": torch.randn(experts, generator=g) * 0.1,
        "zero": torch.zeros(experts),
        "pair": torch.cat(
            [
                torch.tensor([2.0**20, 2.0**20 - 0.0625]),
                torch.randn(experts - 2, generator=g) * 0.1,
            ]
        ),
        "equal": torch.full((experts,), 0.25),
        "signed zero": torch.where(torch.arange(experts) % 3 == 0, -0.0, 0.0),
    }
    return cases, biases


@pytest.mark.parametrize("tokens", [1, 6, 7, 42])
@pytest.mark.parametrize("routing", [(384, 6), (128, 3)], ids=["target", "draft"])
def test_fast_route_matches_main(routing, tokens):
    """The fast build's route (`moe.stage_route_fast`; within one token tile
    with a wave scoring each 64-expert chunk and `route_table_one`'s table)
    gives main's: every copy of every token's expert ids and weights, and the
    route table as its readers see it (the union, each slot's first position,
    the picks in slot order, their weights; past one tile also the pick
    tiles). The tokens of `_route_cases`: ties at the top-k boundary inside a
    chunk, across a lane and across chunks, a full tie, equal sums of
    different scores and biases, scores of zero under distinct, equal and
    signed-zero biases, NaN and infinite logits, the largest finite ones;
    each once with a logit in one router part and once split over the four.

    Where a logit is not finite the ids must agree, and which weights are NaN
    or infinite; the bits of those weights are the GPU's."""
    experts, topk = routing
    cases, biases = _route_cases(experts, topk)
    parts = M.ROUTER_PARTS
    assert parts == 4
    split = torch.tensor([0.5, 0.25, 0.125, 0.125])
    variants = []  # (name, bias group, [experts, parts] logit parts, lenient)
    for name, group, x, lenient in cases:
        whole = torch.zeros(experts, parts)
        whole[:, 0] = x
        variants.append((name, group, whole, lenient))
        variants.append((name + ", split", group, x[:, None] * split, lenient))
    # one NaN part of one expert, the others finite
    one = torch.zeros(experts, parts)
    one[:, 0] = cases[0][2]
    one[33, 2] = torch.nan
    variants.append(("one NaN part", "random", one, True))

    kind = "fast" if tokens > 6 else "one"
    run_main, rs = _build_route(experts, topk, tokens, "main")
    run_fast, rs_fast = _build_route(experts, topk, tokens, kind)
    assert rs.tab_words == rs_fast.tab_words
    n = tokens * topk
    i32 = dict(device="cuda", dtype=torch.int32)

    def run(launch, logit, bias):
        route = torch.zeros(M.ROUTE_COPIES * tokens * 2 * topk * 2, **i32)
        tab = torch.full((rs.tab_words,), -1, **i32)
        launch(logit.data_ptr(), bias.data_ptr(), route.data_ptr(), tab.data_ptr())
        torch.accelerator.synchronize()
        assert bool((route[1::2] == 1).all()), "a route word was not written"
        return route[0::2].view(M.ROUTE_COPIES, tokens, 2, topk).cpu(), tab.cpu()

    def readers(tab):
        """The route table as its readers see it, by reader."""
        u = int(tab[2 * n])
        got = {
            "union": tab[2 * n : 2 * n + 1 + u],
            "slot firsts": tab[rs.first0 : rs.first0 + u + 1],
            "pick order": tab[rs.order0 : rs.order0 + n],
        }
        if rs.multi:
            firsts = tab[rs.tile_first0 : rs.tile_first0 + u + 1]
            got["tile firsts"] = firsts
            got["tile slots"] = tab[rs.tile_slot0 : rs.tile_slot0 + int(firsts[-1])]
        return got

    bad = []
    for group, bias in biases.items():
        mine = [v for v in variants if v[1] == group]
        bias = bias.to("cuda").contiguous()
        for first in range(0, len(mine), tokens):
            took = [mine[(first + t) % len(mine)] for t in range(tokens)]
            x = torch.stack([v[2] for v in took]).to("cuda")  # [tokens, experts, parts]
            logit = torch.empty(tokens * experts * parts * 2, **i32)
            logit[0::2] = x.reshape(-1).view(torch.int32)
            logit[1::2] = 1
            (ids_m, tab_m), (ids_f, tab_f) = (
                run(launch, logit, bias) for launch in (run_main, run_fast)
            )
            for t, (name, _, _, lenient) in enumerate(took):
                where = f"{name} (token {t} of {tokens})"
                if not torch.equal(ids_m[:, t, 0], ids_f[:, t, 0]):
                    bad.append(
                        (where, "ids", ids_m[0, t, 0].tolist(), ids_f[0, t, 0].tolist())
                    )
                wm = ids_m[:, t, 1].contiguous().view(torch.float32)
                wf = ids_f[:, t, 1].contiguous().view(torch.float32)
                if lenient:
                    same = (
                        torch.equal(wm.isnan(), wf.isnan())
                        and torch.equal(wm.isinf(), wf.isinf())
                        and torch.equal(wm[wm.isfinite()], wf[wf.isfinite()])
                    )
                else:
                    same = torch.equal(ids_m[:, t, 1], ids_f[:, t, 1])
                if not same:
                    bad.append((where, "weights", wm[0].tolist(), wf[0].tolist()))
            # every copy holds the same route, and the table's copy of it
            assert bool((ids_m == ids_m[:1]).all()) and bool((ids_f == ids_f[:1]).all())
            assert torch.equal(tab_m[: 2 * n], ids_m[0].reshape(-1))
            lenient = any(v[3] for v in took)
            if not lenient and not torch.equal(tab_m[: 2 * n], tab_f[: 2 * n]):
                bad.append((took[0][0], "the table's routes", None, None))
            rm, rf = readers(tab_m), readers(tab_f)
            for what in rm:
                if not torch.equal(rm[what], rf[what]):
                    bad.append((took[0][0], what, rm[what].tolist(), rf[what].tolist()))
    assert not bad, f"{len(bad)} differences from main's route, the first: {bad[:3]}"


LANE_SUM_CHUNKS = 16
LANE_SUM_UNITS = 1 << 16


def _build_lane_sum():
    """A token's sum over its chunks, as main's `back.stage_combine` adds a
    chunk's share (`lsum + ls * wgt`, the chunk's values on the lane itself)
    and as the fast build's `back.stage_combine_fast` does (the product on
    the chunk's lane, handed over by `readlane`, then added). A unit a wave:
    its start value s[unit] and chunk cc's (sum, weight) at x[32 unit + cc]
    and x[32 unit + 16 + cc]. -> out[2 unit]: main's sum, the fast one's."""
    from vllm.models.deepseek_v41.amd.mono.attention.device import readlane

    @flyc.kernel(name="test_lane_sum", known_block_size=[256, 1, 1])
    def kern(x: Int64, s: Int64, out: Int64):
        tid = fx.thread_idx.x
        lane = tid % 64
        unit = fx.block_idx.x * 4 + tid // 64
        start = _ld(s, unit).bitcast(fx.Float32)
        lsum = start
        for cc in range_constexpr(LANE_SUM_CHUNKS):
            ls = _ld(x, 32 * unit + cc).bitcast(fx.Float32)
            wgt = _ld(x, 32 * unit + 16 + cc).bitcast(fx.Float32)
            lsum = lsum + ls * wgt
        cl = fx.min(lane, LANE_SUM_CHUNKS - 1)
        lc = _ld(x, 32 * unit + cl).bitcast(fx.Float32)
        lw = lc * _ld(x, 32 * unit + 16 + cl).bitcast(fx.Float32)
        fsum = start
        for cc in range_constexpr(LANE_SUM_CHUNKS):
            fsum = fsum + readlane(lw, cc)
        if lane == 0:
            _st(
                fx.Vector.from_elements(
                    [lsum.bitcast(fx.Int32), fsum.bitcast(fx.Int32)], fx.Int32
                ),
                out,
                2 * unit,
            )

    @flyc.jit
    def launch(x: Int64, s: Int64, out: Int64):
        kern(x, s, out).launch(grid=(LANE_SUM_UNITS // 4,), block=(256,))

    return launch


def test_a_product_handed_between_lanes_adds_as_mains():
    """Main's `stage_combine` adds a chunk's share to a token's sum as
    `lsum + ls * wgt`. The fast build's `stage_combine_fast` multiplies on
    the chunk's lane and adds the product that lane hands over, so the
    product is rounded to f32 before the add. The two are the same sum only
    while the first form is compiled as a multiply and an add, not as one
    fused multiply-add, which rounds once. On 2^20 random (sum, weight)
    pairs, 16 a unit, with the weights in (0, 1] and the sums in [0, 64):

    - the two forms give the same bits;
    - they are the multiply-then-add of IEEE f32 (torch on the CPU);
    - a fused multiply-add would give other bits on more than a tenth of the
      units (it differs only where the product's rounding moves the sum's),
      so the inputs would show it."""
    units, n = LANE_SUM_UNITS, LANE_SUM_CHUNKS
    g = torch.Generator().manual_seed(11)
    ls = torch.rand(units, n, generator=g) * 64
    ls[torch.rand(units, n, generator=g) < 0.05] = 0.0  # a chunk past the keys
    wgt = torch.exp2(-24 * torch.rand(units, n, generator=g))
    wgt[torch.arange(units), torch.randint(0, n, (units,), generator=g)] = 1.0
    start = torch.exp2(-24 * torch.rand(units, generator=g))
    x = torch.cat([ls, wgt], 1).contiguous()
    xg = x.view(torch.int32).to("cuda")
    sg = start.view(torch.int32).to("cuda")
    out = torch.full((units, 2), -1, device="cuda", dtype=torch.int32)
    _build_lane_sum()(xg.data_ptr(), sg.data_ptr(), out.data_ptr())
    torch.accelerator.synchronize()
    out = out.cpu()

    two, one = start.clone(), start.clone()
    for cc in range(n):
        two = two + ls[:, cc] * wgt[:, cc]
        # the fused form: the product exact in f64, one rounding of the sum
        one = (ls[:, cc].double() * wgt[:, cc].double() + one.double()).float()
    fused = int((one != two).sum())
    assert fused > units // 10, f"only {fused} units tell a fused multiply-add"
    assert torch.equal(out[:, 1], out[:, 0]), (
        f"{int((out[:, 1] != out[:, 0]).sum())} units: the product handed "
        "between lanes adds to another sum than main's"
    )
    assert torch.equal(out[:, 0], two.view(torch.int32)), (
        f"{int((out[:, 0] != two.view(torch.int32)).sum())} units: main's sum "
        "is not multiply-then-add; equal to the fused form on "
        f"{int((out[:, 0] == one.view(torch.int32)).sum())}"
    )
