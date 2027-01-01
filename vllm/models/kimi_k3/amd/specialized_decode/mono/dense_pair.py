# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""C1 layer-zero KDA and dense MLP, using the KDA run's tagged core handoff."""

from dataclasses import dataclass
from functools import lru_cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import gpu
from flydsl.expr.typing import Int32, Int64

from vllm.models.kimi_k3.amd.specialized_decode.mono import dense, run
from vllm.models.kimi_k3.amd.specialized_decode.mono import layer as k2
from vllm.models.kimi_k3.amd.specialized_decode.mono.attention import back, kda
from vllm.models.kimi_k3.amd.specialized_decode.mono.attention.kda import (
    HD,
    NH,
    NVCH,
    PROJ,
    TL_POINTS,
    VCH,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.debug import region_ids
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ops import (
    CM_DEV,
    CM_NT,
    lds_bytes,
    load_ptr64,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.plan import (
    BLOCKS,
    LDS_BYTES,
    THREADS,
    WAVES,
    KernelAbi,
    key_tuple,
    pair_layout,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.ranks import peer_bases
from vllm.models.kimi_k3.amd.specialized_decode.mono.common.sync import (
    Mailbox,
    preg,
    sreg,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.dense import (
    TP,
    D,
    K,
    S,
    down,
    gate_up,
    loads,
)
from vllm.models.kimi_k3.amd.specialized_decode.mono.stages import gemv, moe
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled

_STREAM = fx.Stream(None)
ABI = KernelAbi(
    (
        "prefix",
        "blocks",
        "blk_sm",
        "blk_sr",
        "in_nw",
        "w_in",
        "w_fb",
        "conv_w",
        "conv_st",
        "cs_seq",
        "cs_dim",
        "cs_tok",
        "a_log",
        "dt_bias",
        "on_w",
        "rstate",
        "rs_seq",
        "st_idx",
        "st_stride",
        "num_acc",
        "scratch",
        "epoch",
        "health",
        "alarm",
        "w_o",
        "tail_prefix",
        "mlp_nw",
        "mlp_qk",
        "post_nw",
        "w_gu",
        "w_down",
        "tail_out",
        "work",
        "peers",
        "rank",
    )
)


@dataclass(frozen=True)
class DensePairBuild:
    # The flags consumed by run.dma_prime are fixed for this kernel.
    reorder = True
    packed_input = True

    out_eps: float
    onorm_eps: float
    mlp_eps: float
    mlp_out_eps: float


def option(pre: kda.KdaPreBuild, tail: dense.DenseBuild) -> DensePairBuild | None:
    """Match the token and state layout of the ordinary layer-zero K1."""
    if pre != _pre(pre.out_eps, pre.onorm_eps):
        return None
    return DensePairBuild(pre.out_eps, pre.onorm_eps, tail.eps, tail.out_eps)


def _pre(out_eps, onorm_eps):
    return kda.KdaPreBuild(
        tokens=S,
        qlen=S,
        nblocks=0,
        delta=False,
        state_len=10,
        write_idx=0,
        ar_tok=3,
        ar_pre=True,
        g1_early=1,
        stream_states=True,
        out_eps=out_eps,
        onorm_eps=onorm_eps,
    )


def _layout(key):
    pre = _pre(key.out_eps, key.onorm_eps)
    end = (kda.scratch_bytes(pre) + 255) // 256 * 256
    return pair_layout((("ct", S * PROJ // 2), ("cf", NH * NVCH)), start=end)


def work_bytes(key):
    """K1 uses a separate arena while K2 is live on other workgroups."""
    return max(o + n for o, n in _layout(key).values())


@lru_cache(None)
def build(key: DensePairBuild):
    top = _layout(key)
    lay = kda.scratch_layout(_pre(key.out_eps, key.onorm_eps))
    lay2 = k2.scratch_layout(k2.K2Build(tokens=S, nblocks=1, reset=True))
    h_off, h_bytes = k2.tag_layout()["xt"]
    assert h_bytes >= S * D * 4
    assert kda.PROJ == back.OK and kda.LDS_PAD == gemv.LDS_PAD
    assert kda.PER_WAVE == 7 and kda.XT >= S
    xrow = K + gemv.LDS_PAD
    # K1 predecode and DMA must be disjoint. The GEMV reduction barrier
    # ends both lifetimes before any KDA state or dense work reuses xl.
    assert S == WAVES == NVCH == 8 and THREADS == 512 and VCH == 16
    assert run.DMA_BYTES == WAVES * 2 * 4 * 64 * 16 == 65536
    assert S * xrow * 2 <= 2 * run.DMA_BYTES
    assert D == 4224 and kda.NA == 56 and kda.GEMV_TASKS == 393

    @fx.struct
    class GemvLds:
        xl: fx.Array[fx.Int32, 2 * run.DMA_BYTES // 4, 16]

    @fx.struct
    class KdaLds:
        fa: fx.Array[fx.Float32, S * HD, 16]
        qkl: fx.Array[fx.Float32, S * 2 * HD, 16]
        decay: fx.Array[fx.Float32, S * HD, 16]
        vloc: fx.Array[fx.Float32, S * VCH, 16]
        ol: fx.Array[fx.Float32, S * VCH, 16]
        beta: fx.Array[fx.Float32, 16, 16]

    @fx.union
    class RoleLds:
        gemv: GemvLds
        kda: KdaLds

    @fx.struct
    class Smem:
        red: fx.Array[fx.Float32, WAVES * 64 * 4, 16]
        tls: fx.Array[fx.Int64, TL_POINTS, 16]
        other: fx.Array[fx.Float32, THREADS * 4, 16]
        vals2: fx.Array[fx.Float32, S * 2 * 128, 16]
        delta2: fx.Array[fx.Float32, S * 128, 16]

    assert lds_bytes(Smem) + lds_bytes(RoleLds) <= LDS_BYTES
    keyed = key_tuple(key, kda._SOURCES)
    name = "k31_dense_pair_s8_native_bf13_gn1"

    @flyc.kernel(name=name, known_block_size=[THREADS, 1, 1])
    def fused(
        prefix: Int64,
        blocks: Int64,
        blk_sm: Int32,
        blk_sr: Int32,
        in_nw: Int64,
        w_in: Int64,
        w_fb: Int64,
        conv_w: Int64,
        conv_st: Int64,
        cs_seq: Int32,
        cs_dim: Int32,
        cs_tok: Int32,
        a_log: Int64,
        dt_bias: Int64,
        on_w: Int64,
        rstate: Int64,
        rs_seq: Int32,
        st_idx: Int64,
        st_stride: Int32,
        num_acc: Int64,
        scratch: Int64,
        epoch: Int64,
        health: Int64,
        alarm: Int64,
        w_o: Int64,
        tail_prefix: Int64,
        mlp_nw: Int64,
        mlp_qk: Int64,
        post_nw: Int64,
        w_gu: Int64,
        w_down: Int64,
        tail_out: Int64,
        work: Int64,
        peers: Int64,
        rank: Int32,
    ):
        _ = keyed
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        alloc = fx.SharedAllocator()
        lds = alloc.allocate(Smem).peek()
        role = alloc.allocate(RoleLds)
        gl, kl = role.gemv.peek(), role.kda.peek()
        mb = Mailbox(
            kda.step_tag(epoch, 0) - 1,
            health,
            alarm,
            region_ids(kda.REGIONS),
        )
        c = {
            "S": S,
            "L": S,
            "NS": 1,
            "NB": 0,
            "SL": 10,
            "tid": tid,
            "bid": bid,
            "lane": tid % 64,
            "wave": tid // 64,
            "delta": False,
            "out_eps": key.out_eps,
            "onorm_eps": key.onorm_eps,
            "lb": -5.0,
            "kda0": 0,
            "write_idx": 0,
            "st_cm": CM_NT | CM_DEV,
            "ring": False,
            "ar_tok": 3,
            "ar_pre": True,
            "xpad": 1,
            "tk_own": True,
            "token_x": True,
            "native_x": True,
            "packed_input": True,
            "pack_column": -1,
            "predecode": True,
            "dma": gl.xl.ptr + run.DMA_BYTES // 4,
            "reorder": 1,
            "gate_norm": 1,
            "kfast": 3,
            "put": mb.put,
            "put_words": mb.put_words,
            "poll": mb.poll,
            "red": lds.red.ptr,
            "xl": gl.xl.ptr,
            "fa": kl.fa.ptr,
            "qkl": kl.qkl.ptr,
            "decay": kl.decay.ptr,
            "vloc": kl.vloc.ptr,
            "ol": kl.ol.ptr,
            "beta": kl.beta.ptr,
            "xbuf": scratch + fx.Int64(lay["x"][0]),
            "args": {
                "prefix": prefix,
                "blocks": blocks,
                "blk_sm": blk_sm,
                "blk_sr": blk_sr,
                "in_nw": in_nw,
                "w_in": w_in,
                "w_fb": w_fb,
                "conv_w": conv_w,
                "conv_st": conv_st,
                "cs_seq": cs_seq,
                "cs_dim": cs_dim,
                "cs_tok": cs_tok,
                "a_log": a_log,
                "dt_bias": dt_bias,
                "on_w": on_w,
                "rstate": rstate,
                "rs_seq": rs_seq,
                "st_idx": st_idx,
                "st_stride": st_stride,
                "num_acc": num_acc,
            },
        }
        for region in kda.REGIONS:
            c[region] = sreg(scratch, lay[region][0], region)
        tls = lds.tls.ptr
        c["on"], c["tls"] = False, tls
        c["rtl"] = tls
        run.dma_prime(c, key, w_in, c["dma"])
        if bid < S:
            kda.stage_tmix(c, bid, kda.tmix_loads(c, bid), None)
        # Conv halo on GEMV CTAs, reclaimed later by the K2 seam.
        c["delta_lds"] = lds.delta2.ptr
        if bid >= kda.NA:
            run.native_input(c, run.reordered_tile(bid - kda.NA))

        # Each KDA task publishes its BF16 core directly to the O workers.
        # K2 uses slot 128 and the layer-zero (even) sentinel banks.
        mb2 = Mailbox(
            kda.step_tag(epoch, 128) - 1,
            health,
            alarm,
            region_ids(k2.REGIONS + ("ct", "cf", "h")),
        )
        ct = sreg(scratch, top["ct"][0], "ct")
        cf = sreg(scratch, top["cf"][0], "cf")
        hand = {"put": mb2.put, "put_words": mb2.put_words, "ct": ct, "cf": cf}
        c["dbg"] = False
        c["pre"] = 0
        c["group_heads"] = 1
        c["st_defer"] = True
        c["nwp"] = 1
        run.kda_tasks_run(c, hand, False, tls)
        gpu.barrier()

        bases = peer_bases(peers, TP)
        own = load_ptr64(peers, rank)
        z = {
            "ct": ct,
            "cf": cf,
            "ntask": NH * NVCH,
            "omap": 1,
            "ohold": 0,
            "cflag": 0,
            "nap": 0,
            "S": S,
            "NS": 2,
            "NB": 1,
            "tid": tid,
            "bid": bid,
            "lane": tid % 64,
            "wave": tid // 64,
            "rank": rank,
            "delta": True,
            "reset": True,
            "vals_all": True,
            "eps": key.mlp_eps,
            "out_eps": key.mlp_out_eps,
            "put": mb2.put,
            "put_bf": mb2.put_bf,
            "put_words": mb2.put_words,
            "poll": mb2.poll,
            "mb": mb2,
            "m1b": False,
            "waits": True,
            "sent_ar": True,
            "sent_final": True,
            "fin_one": True,
            "red": lds.red.ptr,
            "red2": lds.other.ptr,
            "xl": gl.xl.ptr,
            "vals": lds.vals2.ptr,
            "delta_lds": lds.delta2.ptr,
            "xbuf": work + fx.Int64(lay2["xrow"][0]),
            "h": sreg(work, h_off, "h"),
            "w_gu": w_gu,
            "args": {
                "w_o": w_o,
                "prefix": tail_prefix,
                # K1 stores the identical embedding in block zero for later
                # launches. Read the immutable source here, avoiding a race
                # with those token-owned stores on other workgroups.
                "blocks": prefix,
                "blk_sm": fx.Int32(K),
                "blk_sr": fx.Int32(K),
                "ares_nw": mlp_nw,
                "ares_qk": mlp_qk,
                "in_nw": post_nw,
                "out": tail_out,
            },
        }
        for region in ("ars", "finals"):
            off = k2.sent_offset() + k2.sent_layout()[region][0]
            z[region + "_peer"] = [preg(b, off, region) for b in bases]
            z[region + "_own"] = preg(own, off, region)
        for region in ("part", "wgt", "msq", "xrdy"):
            z[region] = sreg(work, lay2[region][0], region)

        run.stage_oproj_run(z, bid, False, tls)
        if bid < 56:
            sld = back.slice_loads(z, bid)
            back.stage_reduce(z, bid)
            back.stage_slice_pre(z, bid, sld)
            kda.stage_gates(z, bid)
            kda.stage_mix(z, bid)
            back.rearm_ar(z, bid)

        # Start the first gate reads while 56 CTAs finish the AttnRes seam.
        gates = loads(z, w_gu, bid, K)
        kda.wait_x(z)
        gemv.rows_to_lds_first(tid, z["xbuf"], K, S, z["xl"], K + gemv.LDS_PAD, CM_DEV)
        gate_up(z, bid, gates)
        if bid >= 248:
            gate_up(z, bid + 8, loads(z, w_gu, bid + 8, K))

        # 192 CTAs do two down groups. The single-group CTAs 192..247
        # handle the final reduction so 248..255 can finish the extra SiTU.
        d0 = loads(z, w_down, bid, D)
        kda.poll_rows_to_lds(z, z["h"], D, S, z["xl"], D + gemv.LDS_PAD, D, 0, 0)
        if bid < 192:
            d1 = loads(z, w_down, bid + BLOCKS, D)
            down(z, bid, d0)
            down(z, bid + BLOCKS, d1)
        else:
            down(z, bid, d0)
        if (bid >= 192) & (bid < 248):
            moe.stage_reduce(z, bid - 192)

    @flyc.jit
    def launch(
        prefix: Int64,
        blocks: Int64,
        blk_sm: Int32,
        blk_sr: Int32,
        in_nw: Int64,
        w_in: Int64,
        w_fb: Int64,
        conv_w: Int64,
        conv_st: Int64,
        cs_seq: Int32,
        cs_dim: Int32,
        cs_tok: Int32,
        a_log: Int64,
        dt_bias: Int64,
        on_w: Int64,
        rstate: Int64,
        rs_seq: Int32,
        st_idx: Int64,
        st_stride: Int32,
        num_acc: Int64,
        scratch: Int64,
        epoch: Int64,
        health: Int64,
        alarm: Int64,
        w_o: Int64,
        tail_prefix: Int64,
        mlp_nw: Int64,
        mlp_qk: Int64,
        post_nw: Int64,
        w_gu: Int64,
        w_down: Int64,
        tail_out: Int64,
        work: Int64,
        peers: Int64,
        rank: Int32,
        stream: fx.Stream = _STREAM,
    ):
        _ = keyed
        fused(
            prefix,
            blocks,
            blk_sm,
            blk_sr,
            in_nw,
            w_in,
            w_fb,
            conv_w,
            conv_st,
            cs_seq,
            cs_dim,
            cs_tok,
            a_log,
            dt_bias,
            on_w,
            rstate,
            rs_seq,
            st_idx,
            st_stride,
            num_acc,
            scratch,
            epoch,
            health,
            alarm,
            w_o,
            tail_prefix,
            mlp_nw,
            mlp_qk,
            post_nw,
            w_gu,
            w_down,
            tail_out,
            work,
            peers,
            rank,
        ).launch(grid=(BLOCKS,), block=(THREADS,), stream=stream)

    ABI.check(fused, launch)
    return launch


def launch(
    key,
    runner,
    arena,
    prefix,
    blocks,
    weights,
    tail_prefix,
    tail_out,
    *,
    in_nw,
    w_in,
    w_fb,
    conv_w,
    conv_state,
    a_log,
    dt_bias,
    on_w,
    rstate,
    st_idx,
    num_acc,
):
    """K1 owns arena and K2 owns runner.scratch. The caller advances the epoch."""
    assert runner.world == 8 and runner.dcp == 1 and k2.SENT_READY and k2.TAG_READY
    assert w_in.dtype == torch.int32 and w_in.is_contiguous()
    assert w_in.data_ptr() % 16 == 0
    assert w_in.numel() == kda.GEMV_TASKS * 56 * 848
    assert arena.dtype == torch.uint8 and arena.numel() >= work_bytes(key)
    assert arena.data_ptr() != runner.scratch.data_ptr()
    assert runner.scratch.numel() >= k2.tag_end()
    assert prefix.shape == tail_prefix.shape == tail_out.shape == (S, K)
    assert all(
        t.is_contiguous() and t.dtype == torch.bfloat16
        for t in (prefix, tail_prefix, tail_out)
    )
    assert (
        len(
            {
                prefix.data_ptr(),
                tail_prefix.data_ptr(),
                tail_out.data_ptr(),
                blocks.data_ptr(),
            }
        )
        == 4
    )
    assert blocks.size(0) == S and blocks.size(-1) == K and blocks.stride(-1) == 1
    assert conv_state.size(-1) == 10 and st_idx.size(0) == 1 and st_idx.size(1) >= S
    _run_compiled(
        build(key),
        prefix.data_ptr(),
        blocks.data_ptr(),
        blocks.stride(0),
        blocks.stride(1),
        in_nw.data_ptr(),
        w_in.data_ptr(),
        w_fb.data_ptr(),
        conv_w.data_ptr(),
        conv_state.data_ptr(),
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
        a_log.data_ptr(),
        dt_bias.data_ptr(),
        on_w.data_ptr(),
        rstate.data_ptr(),
        rstate.stride(0),
        st_idx.data_ptr(),
        st_idx.stride(0),
        num_acc.data_ptr(),
        arena.data_ptr(),
        runner.epoch.data_ptr(),
        runner.health.data_ptr(),
        runner.alarm,
        weights["w_o"].data_ptr(),
        tail_prefix.data_ptr(),
        weights["ares_nw"].data_ptr(),
        weights["ares_qk"].data_ptr(),
        weights["in_nw"].data_ptr(),
        weights["w_gu"].data_ptr(),
        weights["w_down"].data_ptr(),
        tail_out.data_ptr(),
        runner.scratch.data_ptr(),
        runner.peer_table.data_ptr(),
        runner.rank,
        torch.cuda.current_stream(),
    )
