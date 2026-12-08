"""Q38 P21 (prototype): decode-size NVFP4 MoE without the CUTLASS permutation pipeline
(Triton, W4A16).

For M <= 16 tokens the TRT-LLM/FlashInfer path runs quant -> 3 prefix sums -> expand
-> strides -> FC1 -> act -> FC2 (~19 us of serialized glue per layer at C1) and its
grouped GEMM tiles leave a tail (FC1 1.21, FC2 0.98 TB/s). Here: FC1 and FC2 are two
kernels over (routing slot, N tile); the first slot of each distinct expert owns it
and processes every token routed to that expert (weights are read once per distinct
expert), the other CTAs exit. Weights stay in the FlashInfer layout: w13 [E, 2I, H/2]
uint8 (rows = [w3/up; w1/gate]), w2 [E, H, I/2], e2m1 pairs (low nibble first), e4m3
block scales per 16 K-elements in the 128x4 swizzled layout, fp32 per-expert global
scale. Numerics: W4A16 (bf16 activations; the dequantized weight e2m1*e4m3 is exact
in bf16), fp32 accumulation, act = silu(gate) * up rounded to bf16, FC2 partials
reduced over k in a fixed order (deterministic).
"""

import os

import torch
import triton
import triton.language as tl


@triton.jit
def _e2m1_to_bf16(c):
    # c: int32 tensor of 4-bit codes s|e1 e0|m -> bf16 value (exact)
    s = (c >> 3) & 1
    e = (c >> 1) & 3
    m = c & 1
    bits = tl.where(e == 0, m * 0x3F00, ((e + 126) << 7) | (m << 6)) | (s << 15)
    return bits.to(tl.int16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _cvt_e2m1x2(b):
    # b: uint8 bytes -> int32 holding f16x2 (low half = low nibble) via the SM100+/SM120
    # hardware conversion
    return tl.inline_asm_elementwise(
        "{ .reg .b8 t0, t1, t2, t3;\n mov.b32 {t0, t1, t2, t3}, $4;\n"
        " cvt.rn.f16x2.e2m1x2 $0, t0;\n cvt.rn.f16x2.e2m1x2 $1, t1;\n"
        " cvt.rn.f16x2.e2m1x2 $2, t2;\n cvt.rn.f16x2.e2m1x2 $3, t3; }",
        "=r,=r,=r,=r,r",
        [b],
        dtype=tl.int32,
        is_pure=True,
        pack=4,
    )


@triton.jit
def _decode_bytes(wb, lut_ptr, USE_LUT: tl.constexpr):
    """wb: int32 byte values [R, C] -> (lo, hi) element pairs (bf16, or fp16 for USE_LUT
    == 2).
    """
    if USE_LUT == 2:
        pair = _cvt_e2m1x2(wb.to(tl.uint8))
        lo = (pair & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
        hi = ((pair >> 16) & 0xFFFF).to(tl.int16).to(tl.float16, bitcast=True)
    elif USE_LUT == 1:
        pair = tl.load(lut_ptr + wb)
        lo = (pair & 0xFFFF).to(tl.int16).to(tl.bfloat16, bitcast=True)
        hi = ((pair >> 16) & 0xFFFF).to(tl.int16).to(tl.bfloat16, bitcast=True)
    else:
        lo = _e2m1_to_bf16(wb & 0xF)
        hi = _e2m1_to_bf16(wb >> 4)
    return lo, hi


@triton.jit
def _sf_offset(r, c, KP4: tl.constexpr):
    # 128x4 swizzled block-scale offset of (row r, k-block c) within one expert
    return (
        ((r // 128) * KP4 + c // 4) * 512
        + (r % 32) * 16
        + ((r % 128) // 32) * 4
        + (c % 4)
    )


@triton.jit
def _pf_l2(addr):
    return tl.inline_asm_elementwise(
        "prefetch.global.L2 [$1];\n\tmov.u32 $0, 0;",
        "=r,l",
        [addr],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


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
def _owner_and_tokens(
    ids_ptr, slot, M, TOPK: tl.constexpr, SB: tl.constexpr, BLOCK_M: tl.constexpr
):
    """Expert of `slot`, whether this slot is the first slot with that expert, and per
    token (BLOCK_M rows) the slot index routing it to the expert (-1 if none).
    """
    jj = tl.arange(0, SB)
    n_slots = M * TOPK
    idv = tl.load(ids_ptr + jj, mask=jj < n_slots, other=-1)
    e = tl.sum(tl.where(jj == slot, idv, 0))
    first = tl.min(tl.where((idv == e) & (jj < n_slots), jj, SB))
    owner = (first == slot) & (e >= 0)
    tm = tl.arange(0, BLOCK_M)
    # slot of token t for expert e: t*TOPK + k with ids[t*TOPK+k] == e
    hit = (
        (idv[None, :] == e)
        & ((jj[None, :] // TOPK) == tm[:, None])
        & (jj[None, :] < n_slots)
    )
    tok_slot = tl.max(tl.where(hit, jj[None, :], -1), axis=1)
    return e, owner, tok_slot


@triton.jit
def _fc1_kernel(
    x_ptr,
    ids_ptr,
    w_ptr,
    sf_ptr,
    gs_ptr,
    act_ptr,
    lut_ptr,
    M,
    stride_x,
    H: tl.constexpr,
    INTERMEDIATE_SIZE: tl.constexpr,
    TOPK: tl.constexpr,
    SB: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    USE_LUT: tl.constexpr,
    launch_pdl: tl.constexpr = False,
    done_ptr=None,
    LAMPORT: tl.constexpr = False,
):
    slot = tl.program_id(0)
    pn = tl.program_id(1)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    if LAMPORT:
        # R5-4: release FC2 now (after the wait, so the routing it reads is final); FC2
        # CTAs wait per expert on
        # done_ptr instead of on this whole grid
        tl.extra.cuda.gdc_launch_dependents()
    e, owner, tok_slot = _owner_and_tokens(ids_ptr, slot, M, TOPK, SB, BLOCK_M)
    if launch_pdl and not LAMPORT:
        non_owner = not owner
        if non_owner:
            tl.extra.cuda.gdc_launch_dependents()
    if owner:
        e64 = e.to(tl.int64)
        tm = tl.arange(0, BLOCK_M)
        valid = tok_slot >= 0
        offs_n = pn * BN + tl.arange(0, BN)  # act column / up row; gate row = I + n
        w_e = w_ptr + e64 * (2 * INTERMEDIATE_SIZE * (H // 2))
        sf_e = sf_ptr + e64 * (2 * INTERMEDIATE_SIZE * (H // 16))
        KP4: tl.constexpr = (H // 16) // 4
        acc_u = tl.zeros((BLOCK_M, BN), dtype=tl.float32)
        acc_g = tl.zeros((BLOCK_M, BN), dtype=tl.float32)
        for k0 in range(0, H, BK):
            offs_kb = k0 // 2 + tl.arange(0, BK // 2)  # byte offsets
            offs_k = k0 + tl.arange(0, BK)
            x = tl.load(
                x_ptr + tm[:, None] * stride_x + offs_k[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            cb = k0 // 16 + tl.arange(0, BK // 16)  # k-block indices
            for half in tl.static_range(2):
                rows = offs_n + half * INTERMEDIATE_SIZE
                wb = tl.load(w_e + rows[:, None] * (H // 2) + offs_kb[None, :]).to(
                    tl.int32
                )
                lo, hi = _decode_bytes(wb, lut_ptr, USE_LUT)
                wv = tl.reshape(tl.join(lo, hi), (BN, BK))  # [BN, BK] bf16
                sf = tl.load(
                    sf_e + _sf_offset(rows[:, None], cb[None, :], KP4)
                )  # [BN, BK/16] e4m3
                sfv = sf.to(tl.float32).to(wv.dtype)
                wv = tl.reshape(
                    tl.reshape(wv, (BN, BK // 16, 16)) * sfv[:, :, None], (BN, BK)
                )
                part = tl.dot(x.to(wv.dtype), tl.trans(wv))
                if half == 0:
                    acc_u += part
                else:
                    acc_g += part
        if launch_pdl and not LAMPORT:
            tl.extra.cuda.gdc_launch_dependents()
        gs = tl.load(gs_ptr + e64)
        g = acc_g * gs
        u = acc_u * gs
        a = (g / (1.0 + tl.exp(-g))) * u
        dst = (
            act_ptr
            + tok_slot[:, None].to(tl.int64) * INTERMEDIATE_SIZE
            + offs_n[None, :]
        )
        tl.store(dst, a.to(act_ptr.dtype.element_ty), mask=valid[:, None])
        if LAMPORT:
            tl.debug_barrier()  # every thread's act stores precede the release below
            tl.atomic_add(done_ptr + e, 1, sem="release", scope="gpu")


@triton.jit
def _fc2_kernel(
    act_ptr,
    ids_ptr,
    tw_ptr,
    w_ptr,
    sf_ptr,
    gs_ptr,
    part_ptr,
    cnt_ptr,
    out_ptr,
    lut_ptr,
    M,
    stride_o,
    H: tl.constexpr,
    INTERMEDIATE_SIZE: tl.constexpr,
    TOPK: tl.constexpr,
    SB: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    USE_LUT: tl.constexpr,
    launch_pdl: tl.constexpr = False,
    TAIL_V: tl.constexpr = False,
    sh_ptr=None,
    stride_sh=0,
    HAS_SH: tl.constexpr = False,
    TRIGGER: tl.constexpr = False,
    done_ptr=None,
    done2_ptr=None,
    NT1: tl.constexpr = 1,
    NT2: tl.constexpr = 1,
    LAMPORT: tl.constexpr = False,
):
    if TRIGGER:
        # R4-2: let the next HC chain (combine+norm -> resident HC down/up GEMVs) launch
        # and load weights during FC2
        tl.extra.cuda.gdc_launch_dependents()
    slot = tl.program_id(0)
    pn = tl.program_id(1)
    e, owner, tok_slot = _owner_and_tokens(ids_ptr, slot, M, TOPK, SB, BLOCK_M)
    offs_n = pn * BN + tl.arange(0, BN)
    tm = tl.arange(0, BLOCK_M)
    if launch_pdl:
        if owner:
            # weights-first: this CTA's FC2 weight rows (I/2 bytes each) into L2 while
            # FC1 finishes
            LPR: tl.constexpr = (INTERMEDIATE_SIZE // 2) // 128
            lj = tl.minimum(tl.arange(0, triton.next_power_of_2(LPR)), LPR - 1)
            _pf_l2(
                w_ptr
                + e.to(tl.int64) * (H * (INTERMEDIATE_SIZE // 2))
                + offs_n[:, None] * (INTERMEDIATE_SIZE // 2)
                + lj[None, :] * 128
            )
        if LAMPORT:
            if owner:
                # R5-4: wait for the NT1 FC1 CTAs of this expert only (acquire pairs
                # with their release)
                got = tl.atomic_add(done_ptr + e, 0, sem="acquire", scope="gpu")
                while got < NT1:
                    _nanosleep()
                    got = tl.atomic_add(done_ptr + e, 0, sem="acquire", scope="gpu")
                # the last of the NT2 FC2 CTAs of this expert to pass resets both
                # counters for the next layer
                if (
                    tl.atomic_add(done2_ptr + e, 1, sem="acq_rel", scope="gpu")
                    == NT2 - 1
                ):
                    tl.atomic_xchg(done2_ptr + e, 0)
                    tl.atomic_xchg(done_ptr + e, 0)
        else:
            tl.extra.cuda.gdc_wait()
    if owner:
        e64 = e.to(tl.int64)
        valid = tok_slot >= 0
        w_e = w_ptr + e64 * (H * (INTERMEDIATE_SIZE // 2))
        sf_e = sf_ptr + e64 * (H * (INTERMEDIATE_SIZE // 16))
        KP4: tl.constexpr = (INTERMEDIATE_SIZE // 16) // 4
        acc = tl.zeros((BLOCK_M, BN), dtype=tl.float32)
        for k0 in range(0, INTERMEDIATE_SIZE, BK):
            offs_kb = k0 // 2 + tl.arange(0, BK // 2)
            offs_k = k0 + tl.arange(0, BK)
            a = tl.load(
                act_ptr
                + tok_slot[:, None].to(tl.int64) * INTERMEDIATE_SIZE
                + offs_k[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            wb = tl.load(
                w_e + offs_n[:, None] * (INTERMEDIATE_SIZE // 2) + offs_kb[None, :]
            ).to(tl.int32)
            lo, hi = _decode_bytes(wb, lut_ptr, USE_LUT)
            wv = tl.reshape(tl.join(lo, hi), (BN, BK))
            cb = k0 // 16 + tl.arange(0, BK // 16)
            sfv = (
                tl.load(sf_e + _sf_offset(offs_n[:, None], cb[None, :], KP4))
                .to(tl.float32)
                .to(wv.dtype)
            )
            wv = tl.reshape(
                tl.reshape(wv, (BN, BK // 16, 16)) * sfv[:, :, None], (BN, BK)
            )
            acc += tl.dot(a.to(wv.dtype), tl.trans(wv))
        gs = tl.load(gs_ptr + e64)
        tw = tl.load(tw_ptr + tl.maximum(tok_slot, 0), mask=valid, other=0.0)
        y = acc * gs * tw[:, None]
        # partial per routing slot (all tokens routed to e), reduced below in slot order
        tl.store(
            part_ptr + tok_slot[:, None].to(tl.int64) * H + offs_n[None, :],
            y,
            mask=valid[:, None],
        )
    # last-arriving CTA of this N tile sums the M*TOPK slot partials per token in k
    # order (deterministic)
    old = tl.atomic_add(cnt_ptr + pn, 1, sem="acq_rel", scope="gpu")
    if old == M * TOPK - 1:
        if TAIL_V:
            # R3: all TOPK x [BLOCK_M, BN] partial tiles in flight at once, then the
            # same k-ordered fp32 adds
            # (bit-identical to the scalar loop below, which serialises M * TOPK
            # dependent L2 loads)
            tmask = (tm < M)[:, None]
            s2 = tl.zeros((BLOCK_M, BN), dtype=tl.float32)
            for k in tl.static_range(TOPK):
                s2 += tl.load(
                    part_ptr
                    + (tm[:, None] * TOPK + k).to(tl.int64) * H
                    + offs_n[None, :],
                    mask=tmask,
                    other=0.0,
                    cache_modifier=".cg",
                )
            r2 = s2.to(out_ptr.dtype.element_ty)
            if HAS_SH:
                # R3 join: shared_output + routed (bf16 + bf16 computed in fp32, rounded
                # once) as the runner's add
                r2 = (
                    r2.to(tl.float32)
                    + tl.load(
                        sh_ptr + tm[:, None] * stride_sh + offs_n[None, :],
                        mask=tmask,
                        other=0.0,
                    ).to(tl.float32)
                ).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + tm[:, None] * stride_o + offs_n[None, :], r2, mask=tmask)
        else:
            for t in range(0, M):
                s = tl.zeros((BN,), dtype=tl.float32)
                for k in range(0, TOPK):
                    s += tl.load(
                        part_ptr + (t * TOPK + k).to(tl.int64) * H + offs_n,
                        cache_modifier=".cg",
                    )
                r = s.to(out_ptr.dtype.element_ty)
                if HAS_SH:
                    r = (
                        r.to(tl.float32)
                        + tl.load(sh_ptr + t * stride_sh + offs_n).to(tl.float32)
                    ).to(out_ptr.dtype.element_ty)
                tl.store(out_ptr + t * stride_o + offs_n, r)
        tl.atomic_xchg(cnt_ptr + pn, 0)


_BUF = {}


# q38 r19 MoE profiling (opt-in Q38_MOE_IDLOG=<file prefix>): every MoE call with M <=
# 64 rows (the P21 path and the
# FlashInfer path alike; hooked in FusedMoEKernelModularImpl.apply via idlog) copies its
# routing
# (topk_ids) into a device ring buffer from inside the CUDA graphs. Sites = layers
# (keyed by their w13 weight, numbered
# in first-call order: the target model's layer 0 is site 0); a site-0 call advances the
# step counter and stamps
# %globaltimer, so a profile window can be aligned with an nsys trace. Saved
# (<prefix>.npz) when the CUDA profiler stops
# (vLLM's profiler window) and at exit. Off: nothing changes.
_IDLOG_PATH = os.environ.get("Q38_MOE_IDLOG", "")
_IDLOG = {}
_IDLOG_CAP, _IDLOG_NSITE, _IDLOG_W = 512, 64, 640  # up to 64 tokens x top-10 per call


@triton.jit
def _globaltimer():
    return tl.inline_asm_elementwise(
        "mov.u64 $0, %globaltimer;", "=l", [], dtype=tl.int64, is_pure=False, pack=1
    )


@triton.jit
def _idlog_kernel(
    ids_ptr,
    n,
    buf_ptr,
    mrow_ptr,
    ts_ptr,
    ctr_ptr,
    cur_ptr,
    site,
    NSITE: tl.constexpr,
    CAP: tl.constexpr,
    W: tl.constexpr,
    WP: tl.constexpr,
):
    if site == 0:
        step = tl.atomic_add(ctr_ptr, 1)
        tl.store(cur_ptr, step)
        tl.store(ts_ptr + step % CAP, _globaltimer())
    else:
        step = tl.load(cur_ptr, volatile=True)
    slot = (step % CAP) * NSITE + site
    j = tl.arange(0, WP)
    v = tl.load(ids_ptr + j, mask=j < n, other=-1)
    tl.store(buf_ptr + slot * W + j, v.to(tl.int32), mask=j < W)
    tl.store(mrow_ptr + slot, n)


def _idlog_dump(suffix: str = "") -> None:
    if _IDLOG.get("buf") is None:
        return
    import numpy as np

    try:
        torch.accelerator.synchronize()
    except Exception:  # interpreter exit after the context is gone
        return
    sites = sorted(_IDLOG["sites"].items(), key=lambda kv: kv[1])
    np.savez(
        _IDLOG_PATH + suffix + ".npz",
        ids=_IDLOG["buf"].cpu().numpy(),
        n=_IDLOG["mrow"].cpu().numpy(),
        ts=_IDLOG["ts"].cpu().numpy(),
        steps=_IDLOG["ctr"].cpu().numpy(),
        cap=_IDLOG_CAP,
        nsite=_IDLOG_NSITE,
        site_experts=np.array([_IDLOG["experts"][k] for k, _ in sites]),
    )


def _idlog(topk_ids, w13):
    if not _IDLOG:
        dev = topk_ids.device
        i32 = dict(dtype=torch.int32, device=dev)
        _IDLOG.update(
            buf=torch.full((_IDLOG_CAP * _IDLOG_NSITE, _IDLOG_W), -1, **i32),
            mrow=torch.zeros(_IDLOG_CAP * _IDLOG_NSITE, **i32),
            ts=torch.zeros(_IDLOG_CAP, dtype=torch.int64, device=dev),
            ctr=torch.zeros(1, **i32),
            cur=torch.zeros(1, **i32),
            sites={},
            experts={},
        )
        import atexit

        import torch.cuda.profiler as cuda_profiler

        stop = cuda_profiler.stop

        def stop_and_dump():
            stop()
            _idlog_dump()

        cuda_profiler.stop = (
            stop_and_dump  # vLLM's CudaProfilerWrapper calls torch.cuda.profiler.stop()
        )
        atexit.register(_idlog_dump, "_exit")
    key = w13.data_ptr()
    site = _IDLOG["sites"].get(key)
    if site is None:
        if len(_IDLOG["sites"]) >= _IDLOG_NSITE:
            return
        site = _IDLOG["sites"][key] = len(_IDLOG["sites"])
        _IDLOG["experts"][key] = w13.shape[0]
    n = topk_ids.numel()
    _idlog_kernel[(1,)](
        topk_ids,
        n,
        _IDLOG["buf"],
        _IDLOG["mrow"],
        _IDLOG["ts"],
        _IDLOG["ctr"],
        _IDLOG["cur"],
        site,
        NSITE=_IDLOG_NSITE,
        CAP=_IDLOG_CAP,
        W=_IDLOG_W,
        WP=1024,
        num_warps=4,
    )


def idlog(topk_ids, w1) -> None:
    """Hook for FusedMoEKernelModularImpl.apply: log the routing of an MoE call (M <=
    64) when Q38_MOE_IDLOG is set.
    """
    if _IDLOG_PATH and topk_ids.dim() == 2 and topk_ids.numel() <= _IDLOG_W:
        _idlog(topk_ids.contiguous(), w1)


_LUT = {}


def _lut(dev):
    if dev not in _LUT:
        v = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
            dtype=torch.bfloat16,
        )
        b = v.view(torch.int16).to(torch.int32) & 0xFFFF
        idx = torch.arange(256)
        _LUT[dev] = ((b[idx >> 4] << 16) | b[idx & 15]).to(torch.int32).to(dev)
    return _LUT[dev]


_ONEXT = (
    __import__("os").environ.get("Q38_ONEXT", "0") == "1"
    or __import__("os").environ.get("Q38_ONEXT_HC", "0") == "1"
)
_FC2_TRIGGER = __import__("os").environ.get("Q38_FC2_TRIGGER", "0") == "1"
# R5-4: FC1 releases FC2 right after its dependency wait; each FC2 CTA waits only for
# its own expert's FC1 CTAs
_LAMPORT = __import__("os").environ.get("Q38_MOE_LAMPORT", "0") == "1"
_DONE = {}
# R5-4b: with the Lamport hand-off, do not gate FC2's launch on the side-stream shared
# expert; FC2 writes the routed
# sum and the next HC combine adds the shared output (P35) after the runner's stream
# join
_LATE = __import__("os").environ.get("Q38_MOE_LATE_JOIN", "0") == "1"
# q38 P48: r24-style persistent decode MoE (kernels/q38_moe_persist.cu)
_PERSIST = __import__("os").environ.get("Q38_MOE_PERSIST", "0") == "1"
_PERSIST_MINM = int(__import__("os").environ.get("Q38_MOE_PERSIST_MINM", "2"))
_PERSIST_CAP = int(__import__("os").environ.get("Q38_MOE_PERSIST_CAP", "1"))
_PERSIST_GRID = int(__import__("os").environ.get("Q38_MOE_PERSIST_GRID", "0"))
_PERSIST_TRIG = __import__("os").environ.get("Q38_MOE_PERSIST_TRIG", "0") == "1"
_PERSIST_ONEXT = __import__("os").environ.get("Q38_MOE_PERSIST_ONEXT", "after")
_LATE_SH = {}


def _warm_fork_pending():
    try:
        from .q38_l2warm import fork_pending
    except ImportError:
        from q38_l2warm import fork_pending
    fork_pending()


def nvfp4_moe_decode(
    x,
    topk_ids,
    topk_w,
    w13,
    w13_sf,
    w13_gs,
    w2,
    w2_sf,
    w2_gs,
    out=None,
    bn1: int = 32,
    bk1: int = 256,
    bn2: int = 64,
    bk2: int = 128,
    nw: int = 4,
    lut: int = 0,
    pdl: bool = False,
    st1: int | None = None,
    st2: int | None = None,
    nw2: int | None = None,
    tailv: bool = False,
    join=None,
):
    """Use x [M, H] bf16 (M <= 16), topk_ids [M, K] int32 (all ids valid), topk_w [M, K]
    fp32. Returns out [M, H].
    """
    M, H = x.shape
    K = topk_ids.shape[1]
    E, I2, _ = w13.shape
    INTERMEDIATE_SIZE = I2 // 2
    assert M <= 16 and x.stride(1) == 1
    dev = x.device
    if _PERSIST and pdl and M >= _PERSIST_MINM and (join is None or _LATE):  # q38 P48
        try:
            from .q38_moe_persist import moe_persist_decode
        except ImportError:
            from q38_moe_persist import moe_persist_decode
        if out is None:
            out = torch.empty((M, H), device=dev, dtype=x.dtype)
        if _ONEXT and _PERSIST_ONEXT == "before":
            _warm_fork_pending()
        moe_persist_decode(
            x,
            topk_ids,
            topk_w,
            w13,
            w13_sf,
            w13_gs,
            w2,
            w2_sf,
            w2_gs,
            out=out,
            cap=_PERSIST_CAP,
            grid=_PERSIST_GRID,
            pdl=True,
            trigger=_PERSIST_TRIG,
        )
        if _ONEXT and _PERSIST_ONEXT != "before":
            _warm_fork_pending()
        if join is not None:
            # late join (P35): the next HC combine adds the side-stream shared-expert
            # output after the runner's join
            _JOINED.add(out.data_ptr())
            if _LATE_SH:
                raise RuntimeError(
                    "[q38] late shared-expert add was not consumed by an HC combine"
                )
            _LATE_SH[out.data_ptr()] = join[1]
        return out
    key = (dev, H, INTERMEDIATE_SIZE, K)
    if key not in _BUF:
        _BUF[key] = (
            torch.empty(16 * K, INTERMEDIATE_SIZE, device=dev, dtype=torch.bfloat16),
            torch.empty(16 * K, H, device=dev, dtype=torch.float32),
            {},
        )
    act, part, cnts = _BUF[key]
    if bn2 not in cnts:
        cnts[bn2] = torch.zeros(H // bn2, device=dev, dtype=torch.int32)
    cnt = cnts[bn2]
    if out is None:
        out = torch.empty((M, H), device=dev, dtype=x.dtype)
    ids = topk_ids.reshape(-1).to(torch.int32)
    tw = topk_w.reshape(-1).to(torch.float32)
    SB = triton.next_power_of_2(max(M * K, 16))
    assert w13_sf.dtype == torch.float8_e4m3fn and w2_sf.dtype == torch.float8_e4m3fn
    L = _lut(dev)
    lam = (
        _LAMPORT and pdl and M >= 2
    )  # M = 1: the hand-off costs more than FC1's tail (test_moe_lamport)
    if lam:
        if (
            dev,
            E,
        ) not in _DONE:  # per-expert FC1-done / FC2-passed counters (self-resetting)
            _DONE[(dev, E)] = (
                torch.zeros(E, device=dev, dtype=torch.int32),
                torch.zeros(E, device=dev, dtype=torch.int32),
            )
        d1, d2 = _DONE[(dev, E)]
    _fc1_kernel[(M * K, INTERMEDIATE_SIZE // bn1)](
        x,
        ids,
        w13.view(torch.uint8),
        w13_sf,
        w13_gs,
        act,
        L,
        M,
        x.stride(0),
        H=H,
        INTERMEDIATE_SIZE=INTERMEDIATE_SIZE,
        TOPK=K,
        SB=SB,
        BLOCK_M=16,
        BN=bn1,
        BK=bk1,
        USE_LUT=int(lut),
        num_warps=nw,
        **({"launch_pdl": True} if pdl else {}),
        **({"num_stages": st1} if st1 else {}),
        **({"done_ptr": d1, "LAMPORT": True} if lam else {}),
    )
    shkw = {}
    late = _LATE and lam and join is not None
    if join is not None and not late:
        # make the main stream wait for the side-stream shared expert here (it finishes
        # during FC1) and fold the
        # runner's shared + routed add into the FC2 reduction tail
        se, sh = join
        se.wait()
        shkw = dict(sh_ptr=sh, stride_sh=sh.stride(0), HAS_SH=True)
    if _ONEXT:
        _warm_fork_pending()
    _fc2_kernel[(M * K, H // bn2)](
        act,
        ids,
        tw,
        w2.view(torch.uint8),
        w2_sf,
        w2_gs,
        part,
        cnt,
        out,
        L,
        M,
        out.stride(0),
        H=H,
        INTERMEDIATE_SIZE=INTERMEDIATE_SIZE,
        TOPK=K,
        SB=SB,
        BLOCK_M=16,
        BN=bn2,
        BK=bk2,
        USE_LUT=int(lut),
        num_warps=nw2 or nw,
        **({"launch_pdl": True} if pdl else {}),
        **({"num_stages": st2} if st2 else {}),
        **({"TAIL_V": True} if tailv else {}),
        **({"TRIGGER": True} if _FC2_TRIGGER else {}),
        **shkw,
        **(
            {
                "done_ptr": d1,
                "done2_ptr": d2,
                "NT1": INTERMEDIATE_SIZE // bn1,
                "NT2": H // bn2,
                "LAMPORT": True,
            }
            if lam
            else {}
        ),
    )
    if join is not None:
        _JOINED.add(out.data_ptr())
        if late:
            if (
                _LATE_SH
            ):  # every MoE output reaches an HC combine before the next MoE layer runs
                raise RuntimeError(
                    "[q38] late shared-expert add was not consumed by an HC combine"
                )
            _LATE_SH[out.data_ptr()] = join[1]
    return out


def take_late(t):
    """R5-4b: the side-stream shared-expert output still to be added to decode-MoE
    output `t` (once), else None.
    """
    if not _LATE_SH or not isinstance(t, torch.Tensor):
        return None
    return _LATE_SH.pop(t.data_ptr(), None)


_JOINED = set()


def take_joined(t) -> bool:
    """True (once) if `t` is a decode-MoE output that already contains the shared-expert
    output.
    """
    if isinstance(t, torch.Tensor) and t.data_ptr() in _JOINED:
        _JOINED.discard(t.data_ptr())
        return True
    return False


def _join_of(shared_experts, x):
    if (
        not _JOIN
        or shared_experts is None
        or getattr(shared_experts, "_stream", None) is None
    ):
        return None
    try:
        pending = shared_experts._output[shared_experts._output_idx]
    except (AttributeError, IndexError, TypeError):
        return None
    if (
        pending is None
        or pending.shape != x.shape
        or pending.dtype != x.dtype
        or pending.stride(-1) != 1
        or pending.device != x.device
    ):
        return None
    return shared_experts, pending


def moe_decode_flashinfer(fe, x, w1, w2, topk_ids, topk_w, out, shared_experts=None):
    """P21 entry from FusedMoEKernelModularImpl.apply for a FlashInferExperts (NVFP4
    W4A4) layer: run the decode MoE in W4A16 with the same weights. The weight-only
    global scales are g*_alphas * a*_gscale (FlashInfer folds the activation global
    scale into w*_weight_scale_2); computed once per experts object.
    """
    gs = getattr(fe, "_q38_gs", None)
    if gs is None:
        gs13 = (
            (fe.g1_alphas.float() * fe.a1_gscale.float())
            .expand(w1.shape[0])
            .contiguous()
        )
        gs2 = (
            (fe.g2_alphas.float() * fe.a2_gscale.float())
            .expand(w2.shape[0])
            .contiguous()
        )
        gs = fe._q38_gs = (gs13, gs2)
    if cmp_takes(x.shape[0]):
        pc = _cmp_plan(x.shape[0])
        st1 = pc.get("st1", _CFG["st1"])
        return nvfp4_moe_cmp(
            x,
            topk_ids,
            topk_w,
            w1,
            fe.w1_scale,
            gs[0],
            w2,
            fe.w2_scale,
            gs[1],
            out=out,
            bn1=pc.get("bn1", _CFG["bn1"]),
            bk1=pc.get("bk1", _CFG["bk1"]),
            bn2=pc.get("bn2", _CFG["bn2"]),
            bk2=pc.get("bk2", _CFG["bk2"]),
            nw=_CFG["nw"],
            nw1=pc.get("nw1"),
            nw2=pc.get("nw2"),
            red=pc.get("red", 0),
            ev1=pc.get("ev1", 0),
            ev2=pc.get("ev2", 0),
            pdl=_PDL,
            st1=st1 if x.shape[0] >= 2 else None,
            st2=pc.get("st2", _CFG["st2"]),
            join=_join_of(shared_experts, x),
        )
    return nvfp4_moe_decode(
        x,
        topk_ids,
        topk_w,
        w1,
        fe.w1_scale,
        gs[0],
        w2,
        fe.w2_scale,
        gs[1],
        out=out,
        bn1=_CFG["bn1"],
        bk1=_CFG["bk1"],
        bn2=_CFG["bn2"],
        bk2=_CFG["bk2"],
        nw=_CFG["nw"],
        lut=2,
        pdl=_PDL,
        st1=_CFG["st1"] if x.shape[0] >= 2 else None,
        st2=_CFG["st2"],
        tailv=_CFG["tailv"] and x.shape[0] >= 2,
        join=_join_of(shared_experts, x),
    )


# R3: pipeline depth knobs (same math, bit-identical): FC1 with 2 stages fits 2 CTAs per
# SM (one wave at M >= 2;
# isolated M=4 FC1 39.6 -> 37.3 us; M=1 keeps 3 stages: 16.6 vs 22.1 us), FC2 with 2
# stages 22.5 -> 21.8 us
_CFG = dict(
    bn1=int(os.environ.get("Q38_MOE_DEC_BN1", "64")),
    bk1=256,
    bn2=int(os.environ.get("Q38_MOE_DEC_BN2", "64")),
    bk2=128,
    nw=4,
    st1=int(os.environ.get("Q38_MOE_DEC_ST1", "0")) or None,
    st2=int(os.environ.get("Q38_MOE_DEC_ST2", "0")) or None,
    tailv=os.environ.get("Q38_MOE_TAILV", "0") == "1",
)
_PDL = os.environ.get("Q38_MOE_DECODE_PDL", "0") == "1"
_JOIN = os.environ.get("Q38_MOE_JOIN", "0") == "1"


# --------------------------------------------------------------------------
# q38 r21 (2026-12-01): expert-compacted NVFP4 decode MoE for M <= 64 rows (DDTree
# verify, V = 8..64 at batch 1).
# P21 above keys its tiles by routing slot and its row block by token index (BLOCK_M =
# 16 = M), so it stops at M = 16
# and V >= 32 fell back to the FlashInfer CUTLASS pipeline (+0.6-0.9 ms/step of permute
# / prefix-sum / act / quant
# glue). Here a one-CTA routing kernel sorts the M*K routing slots by (expert, slot) and
# writes a compact table: D
# distinct experts, the sorted slot list, and work items = 16-row blocks of one expert's
# rows (an expert with c rows
# gives ceil(c / 16) items, adjacent in the item list). FC1 and FC2 run over (item, N
# tile): the items of one expert
# run side by side, so its weight tile comes from DRAM once and the other row blocks hit
# L2. SiLU-mul in FC1; FC2
# writes per-slot fp32 partials (y * router weight); the last of the CTAs of an output
# tile sums each token's TOPK
# partials in k order. Per-element math, tile shapes (16 rows x BN x BK, warps) and the
# reduction are P21's, so for
# M <= 16 the output is bit-identical to nvfp4_moe_decode, and for M > 16 every token's
# output equals P21 on any
# 16-token chunk holding it. W4A16 as P21 (bf16 activations, exact bf16 dequant of e2m1
# * e4m3, fp32 accumulation).
_CMP_SB = 1024  # sorted-slot capacity (M * K <= 1024)


@triton.jit
def _cmp_max(a, b):
    return tl.maximum(a, b)


@triton.jit
def _cmp_route_kernel(
    ids_ptr,
    n_slots,
    tab_ptr,
    SB: tl.constexpr,
    SBMAX: tl.constexpr,
    launch_pdl: tl.constexpr = False,
    NVAL: tl.constexpr = False,
    TOPK: tl.constexpr = 1,
):
    """Build tab (int32): [0] D; [1 + d] expert of rank d (ascending id); [1 + SBMAX +
    d] start of rank d in the sorted slot list ([1 + SBMAX + D] = n_slots); [2 + 2
    SBMAX + i] slot at sorted position i (an expert's slots ascending); [2 + 3 SBMAX
    ..) scratch; [2 + 4 SBMAX] item count; [3 + 4 SBMAX + j] first sorted position of
    item j; [3 + 5 SBMAX + j] expert rank of item j.
    """
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
    jj = tl.arange(0, SB)
    idv = tl.load(ids_ptr + jj, mask=jj < n_slots, other=-1)
    ok = idv >= 0  # CUDA-graph padding rows carry expert -1: no work
    key = tl.sort(
        tl.where(ok, idv, 0x7FFF) * SB + jj
    )  # valid keys (expert < 512) first, by (expert, slot)
    e_s = key // SB
    slot = key - e_s * SB
    m = jj < tl.sum(ok.to(tl.int32), axis=0)
    sl_ptr = tab_ptr + 2 + 2 * SBMAX
    tl.store(sl_ptr + jj, slot, mask=m)
    tl.store(
        sl_ptr + SBMAX + jj, e_s, mask=m
    )  # scratch: sorted experts, for the shifted compare
    tl.debug_barrier()
    prev = tl.load(sl_ptr + SBMAX + jj - 1, mask=m & (jj > 0), other=-1)
    first = m & (e_s != prev)
    fi = first.to(tl.int32)
    rank = tl.cumsum(fi, axis=0) - 1  # rank of the expert at every sorted position
    nd = tl.sum(fi, axis=0)
    tl.store(tab_ptr + 1 + rank, e_s, mask=first)
    tl.store(tab_ptr + 1 + SBMAX + rank, jj, mask=first)
    tl.store(tab_ptr + 1 + SBMAX + nd, tl.sum(m.to(tl.int32), axis=0))
    st = tl.associative_scan(
        tl.where(first, jj, 0), 0, _cmp_max
    )  # start of this position's expert
    bs = m & (((jj - st) % 16) == 0)
    item = tl.cumsum(bs.to(tl.int32), axis=0) - 1
    tl.store(tab_ptr + 3 + 4 * SBMAX + item, jj, mask=bs)
    tl.store(tab_ptr + 3 + 5 * SBMAX + item, rank, mask=bs)
    tl.store(tab_ptr + 2 + 4 * SBMAX, tl.sum(bs.to(tl.int32), axis=0))
    tl.store(tab_ptr, nd)
    if NVAL:
        # r22 S4-1: valid routing slots per token t (for the per-token FC2 reduction) at
        # [3 + 6 SBMAX + t], from the
        # inclusive prefix count of valid slots (scratch [3 + 7 SBMAX + j])
        cs = tl.cumsum(ok.to(tl.int32), axis=0)
        tl.store(tab_ptr + 3 + 7 * SBMAX + jj, cs, mask=jj < n_slots)
        tl.debug_barrier()
        tq = jj * TOPK
        hi_ = tl.load(
            tab_ptr + 3 + 7 * SBMAX + tq + TOPK - 1, mask=tq < n_slots, other=0
        )
        lo_ = tl.load(
            tab_ptr + 3 + 7 * SBMAX + tq - 1, mask=(tq < n_slots) & (jj > 0), other=0
        )
        tl.store(tab_ptr + 3 + 6 * SBMAX + jj, hi_ - lo_, mask=tq < n_slots)


@triton.jit
def _fc1m_kernel(
    x_ptr,
    tab_ptr,
    w_ptr,
    sf_ptr,
    gs_ptr,
    act_ptr,
    stride_x,
    H: tl.constexpr,
    INTERMEDIATE_SIZE: tl.constexpr,
    TOPK: tl.constexpr,
    SBMAX: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    launch_pdl: tl.constexpr = False,
    done_ptr=None,
    LAMPORT: tl.constexpr = False,
    EVW: tl.constexpr = "",
):
    """Use grid (G, I / BN): program (g, pn) runs N tile pn of items g, g + G, ... <
    item count. EVW: weight / scale load eviction policy (r22 S4; "" = default).
    """
    g0 = tl.program_id(0)
    pn = tl.program_id(1)
    G = tl.num_programs(0)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    if LAMPORT:
        tl.extra.cuda.gdc_launch_dependents()
    ni = tl.load(tab_ptr + 2 + 4 * SBMAX)
    if launch_pdl and not LAMPORT and g0 >= ni:
        tl.extra.cuda.gdc_launch_dependents()
    tm = tl.arange(0, 16)
    offs_n = pn * BN + tl.arange(0, BN)
    KP4: tl.constexpr = (H // 16) // 4
    for it in range(g0, ni, G):
        p0 = tl.load(tab_ptr + 3 + 4 * SBMAX + it)
        d = tl.load(tab_ptr + 3 + 5 * SBMAX + it)
        e = tl.load(tab_ptr + 1 + d)
        p1 = tl.load(tab_ptr + 2 + SBMAX + d)
        e64 = e.to(tl.int64)
        w_e = w_ptr + e64 * (2 * INTERMEDIATE_SIZE * (H // 2))
        sf_e = sf_ptr + e64 * (2 * INTERMEDIATE_SIZE * (H // 16))
        gs = tl.load(gs_ptr + e64)
        valid = (p0 + tm) < p1
        ts = tl.load(tab_ptr + 2 + 2 * SBMAX + p0 + tm, mask=valid, other=0)
        tok = (ts // TOPK).to(tl.int64)
        acc_u = tl.zeros((16, BN), dtype=tl.float32)
        acc_g = tl.zeros((16, BN), dtype=tl.float32)
        for k0 in range(0, H, BK):
            offs_kb = k0 // 2 + tl.arange(0, BK // 2)
            offs_k = k0 + tl.arange(0, BK)
            x = tl.load(
                x_ptr + tok[:, None] * stride_x + offs_k[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            cb = k0 // 16 + tl.arange(0, BK // 16)
            for half in tl.static_range(2):
                rows = offs_n + half * INTERMEDIATE_SIZE
                wb = tl.load(
                    w_e + rows[:, None] * (H // 2) + offs_kb[None, :],
                    eviction_policy=EVW,
                ).to(tl.int32)
                lo, hi = _decode_bytes(wb, tab_ptr, 2)
                wv = tl.reshape(tl.join(lo, hi), (BN, BK))
                sf = tl.load(
                    sf_e + _sf_offset(rows[:, None], cb[None, :], KP4),
                    eviction_policy=EVW,
                )
                sfv = sf.to(tl.float32).to(wv.dtype)
                wv = tl.reshape(
                    tl.reshape(wv, (BN, BK // 16, 16)) * sfv[:, :, None], (BN, BK)
                )
                part = tl.dot(x.to(wv.dtype), tl.trans(wv))
                if half == 0:
                    acc_u += part
                else:
                    acc_g += part
        g = acc_g * gs
        u = acc_u * gs
        a = (g / (1.0 + tl.exp(-g))) * u
        tl.store(
            act_ptr + ts[:, None].to(tl.int64) * INTERMEDIATE_SIZE + offs_n[None, :],
            a.to(act_ptr.dtype.element_ty),
            mask=valid[:, None],
        )
        if LAMPORT:
            tl.debug_barrier()  # every thread's act stores precede the release
            tl.atomic_add(done_ptr + e, 1, sem="release", scope="gpu")
    if launch_pdl and not LAMPORT and g0 < ni:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _fc2m_kernel(
    act_ptr,
    tab_ptr,
    tw_ptr,
    w_ptr,
    sf_ptr,
    gs_ptr,
    part_ptr,
    cnt_ptr,
    out_ptr,
    M,
    stride_o,
    H: tl.constexpr,
    INTERMEDIATE_SIZE: tl.constexpr,
    TOPK: tl.constexpr,
    SBMAX: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    launch_pdl: tl.constexpr = False,
    sh_ptr=None,
    stride_sh=0,
    HAS_SH: tl.constexpr = False,
    TRIGGER: tl.constexpr = False,
    done_ptr=None,
    done2_ptr=None,
    NT1: tl.constexpr = 1,
    NT2: tl.constexpr = 1,
    LAMPORT: tl.constexpr = False,
    RED: tl.constexpr = 0,
    tcnt_ptr=None,
    nval_ptr=None,
    EVW: tl.constexpr = "",
):
    """Use grid (G, H / BN): program (g, pn) runs output tile pn of items g, g + G, ...:
    per routing slot fp32 partials (y * router weight); then the last of the G
    programs of tile pn sums each token's TOPK partials in k order. RED = 1 (r22
    S4-1): per-(token, tile) last-arriver reduction (tcnt [H / BN, SBMAX]
    self-resetting counters, nval [M] valid slots per token from the routing kernel).
    RED = 9 (diagnostic only, wrong output): no reduction. With RED = 1 rows whose
    slots are all padding (expert -1) are not written (their output is unused).
    """
    if TRIGGER:
        tl.extra.cuda.gdc_launch_dependents()
    g0 = tl.program_id(0)
    pn = tl.program_id(1)
    G = tl.num_programs(0)
    offs_n = pn * BN + tl.arange(0, BN)
    tm = tl.arange(0, 16)
    # the routing table is final before FC1 releases this grid (FC1 passed its own wait
    # on the routing kernel)
    ni = tl.load(tab_ptr + 2 + 4 * SBMAX, volatile=True)
    KP4: tl.constexpr = (INTERMEDIATE_SIZE // 16) // 4
    LPR: tl.constexpr = (INTERMEDIATE_SIZE // 2) // 128
    lj = tl.minimum(tl.arange(0, triton.next_power_of_2(LPR)), LPR - 1)
    if launch_pdl and not LAMPORT:
        if g0 < ni:
            # weights-first: the first item's FC2 weight rows of this tile into L2 while
            # FC1 finishes
            ef = tl.load(tab_ptr + 1 + tl.load(tab_ptr + 3 + 5 * SBMAX + g0)).to(
                tl.int64
            )
            _pf_l2(
                w_ptr
                + ef * (H * (INTERMEDIATE_SIZE // 2))
                + offs_n[:, None] * (INTERMEDIATE_SIZE // 2)
                + lj[None, :] * 128
            )
        tl.extra.cuda.gdc_wait()
    for it in range(g0, ni, G):
        p0 = tl.load(tab_ptr + 3 + 4 * SBMAX + it)
        d = tl.load(tab_ptr + 3 + 5 * SBMAX + it)
        e = tl.load(tab_ptr + 1 + d)
        p1 = tl.load(tab_ptr + 2 + SBMAX + d)
        e64 = e.to(tl.int64)
        if LAMPORT:
            _pf_l2(
                w_ptr
                + e64 * (H * (INTERMEDIATE_SIZE // 2))
                + offs_n[:, None] * (INTERMEDIATE_SIZE // 2)
                + lj[None, :] * 128
            )
            nblk = (p1 - tl.load(tab_ptr + 1 + SBMAX + d) + 15) // 16
            got = tl.atomic_add(done_ptr + e, 0, sem="acquire", scope="gpu")
            while got < NT1 * nblk:
                _nanosleep()
                got = tl.atomic_add(done_ptr + e, 0, sem="acquire", scope="gpu")
            # the last of this expert's NT2 * nblk FC2 (item, tile) passes resets both
            # counters for the next layer
            if (
                tl.atomic_add(done2_ptr + e, 1, sem="acq_rel", scope="gpu")
                == NT2 * nblk - 1
            ):
                tl.atomic_xchg(done2_ptr + e, 0)
                tl.atomic_xchg(done_ptr + e, 0)
        w_e = w_ptr + e64 * (H * (INTERMEDIATE_SIZE // 2))
        sf_e = sf_ptr + e64 * (H * (INTERMEDIATE_SIZE // 16))
        gs = tl.load(gs_ptr + e64)
        valid = (p0 + tm) < p1
        ts = tl.load(tab_ptr + 2 + 2 * SBMAX + p0 + tm, mask=valid, other=0)
        ts64 = ts.to(tl.int64)
        acc = tl.zeros((16, BN), dtype=tl.float32)
        for k0 in range(0, INTERMEDIATE_SIZE, BK):
            offs_kb = k0 // 2 + tl.arange(0, BK // 2)
            offs_k = k0 + tl.arange(0, BK)
            a = tl.load(
                act_ptr + ts64[:, None] * INTERMEDIATE_SIZE + offs_k[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            wb = tl.load(
                w_e + offs_n[:, None] * (INTERMEDIATE_SIZE // 2) + offs_kb[None, :],
                eviction_policy=EVW,
            ).to(tl.int32)
            lo, hi = _decode_bytes(wb, tab_ptr, 2)
            wv = tl.reshape(tl.join(lo, hi), (BN, BK))
            cb = k0 // 16 + tl.arange(0, BK // 16)
            sfv = (
                tl.load(
                    sf_e + _sf_offset(offs_n[:, None], cb[None, :], KP4),
                    eviction_policy=EVW,
                )
                .to(tl.float32)
                .to(wv.dtype)
            )
            wv = tl.reshape(
                tl.reshape(wv, (BN, BK // 16, 16)) * sfv[:, :, None], (BN, BK)
            )
            acc += tl.dot(a.to(wv.dtype), tl.trans(wv))
        tw = tl.load(tw_ptr + ts, mask=valid, other=0.0)
        y = acc * gs * tw[:, None]
        tl.store(part_ptr + ts64[:, None] * H + offs_n[None, :], y, mask=valid[:, None])
        if RED == 1:
            # r22 S4-1: per-(token, tile) last-arriver. The CTA that stores a token's
            # last valid routing slot for this
            # tile sums that token's TOPK partials (same k order, same roundings) ->
            # tokens reduce as soon as their own
            # experts are done, and the last CTA of the layer reduces only the tokens of
            # its own item (<= 16 rows).
            tok = ts // TOPK
            tl.debug_barrier()  # every thread's partial stores precede the release
            oldt = tl.atomic_add(
                tcnt_ptr + pn * SBMAX + tok, 1, mask=valid, sem="acq_rel", scope="gpu"
            )
            fin = valid & (oldt == tl.load(nval_ptr + tok, mask=valid, other=0) - 1)
            tl.debug_barrier()
            tok64 = tok.to(tl.int64)
            s2 = tl.zeros((16, BN), dtype=tl.float32)
            for k in tl.static_range(TOPK):
                s2 += tl.load(
                    part_ptr + (tok64[:, None] * TOPK + k) * H + offs_n[None, :],
                    mask=fin[:, None],
                    other=0.0,
                    cache_modifier=".cg",
                )
            r2 = s2.to(out_ptr.dtype.element_ty)
            if HAS_SH:
                r2 = (
                    r2.to(tl.float32)
                    + tl.load(
                        sh_ptr + tok64[:, None] * stride_sh + offs_n[None, :],
                        mask=fin[:, None],
                        other=0.0,
                    ).to(tl.float32)
                ).to(out_ptr.dtype.element_ty)
            tl.store(
                out_ptr + tok64[:, None] * stride_o + offs_n[None, :],
                r2,
                mask=fin[:, None],
            )
            tl.atomic_xchg(tcnt_ptr + pn * SBMAX + tok, 0, mask=fin)
    if RED == 9 or RED == 1:
        return
    old = tl.atomic_add(cnt_ptr + pn, 1, sem="acq_rel", scope="gpu")
    if old == G - 1:
        for t0 in range(0, M, 16):
            tt = t0 + tm
            tmask = (tt < M)[:, None]
            s2 = tl.zeros((16, BN), dtype=tl.float32)
            for k in tl.static_range(TOPK):
                s2 += tl.load(
                    part_ptr
                    + (tt[:, None] * TOPK + k).to(tl.int64) * H
                    + offs_n[None, :],
                    mask=tmask,
                    other=0.0,
                    cache_modifier=".cg",
                )
            r2 = s2.to(out_ptr.dtype.element_ty)
            if HAS_SH:
                r2 = (
                    r2.to(tl.float32)
                    + tl.load(
                        sh_ptr + tt[:, None] * stride_sh + offs_n[None, :],
                        mask=tmask,
                        other=0.0,
                    ).to(tl.float32)
                ).to(out_ptr.dtype.element_ty)
            tl.store(out_ptr + tt[:, None] * stride_o + offs_n[None, :], r2, mask=tmask)
        tl.atomic_xchg(cnt_ptr + pn, 0)


def nvfp4_moe_cmp(
    x,
    topk_ids,
    topk_w,
    w13,
    w13_sf,
    w13_gs,
    w2,
    w2_sf,
    w2_gs,
    out=None,
    bn1: int = 64,
    bk1: int = 256,
    bn2: int = 64,
    bk2: int = 128,
    nw: int = 4,
    pdl: bool = False,
    st1: int | None = None,
    st2: int | None = None,
    join=None,
    lamport: bool | None = None,
    grid1: int = 0,
    grid2: int = 0,
    nw1: int | None = None,
    nw2: int | None = None,
    red: int = 0,
    ev1: int = 0,
    ev2: int = 0,
):
    """Expert-compacted decode MoE: x [M, H] bf16 (M * K <= 1024), topk_ids [M, K],
    topk_w [M, K]. Returns out. r22 S4: nw1 / nw2 = per-kernel warps (default nw);
    red = FC2 reduction mode (_fc2m_kernel RED).
    """
    M, H = x.shape
    K = topk_ids.shape[1]
    E, I2, _ = w13.shape
    INTERMEDIATE_SIZE = I2 // 2
    assert M * K <= _CMP_SB and x.stride(1) == 1
    dev = x.device
    key = (dev, H, INTERMEDIATE_SIZE, K, "cmp")
    if key not in _BUF:
        _BUF[key] = (
            torch.empty(_CMP_SB, INTERMEDIATE_SIZE, device=dev, dtype=torch.bfloat16),
            torch.empty(_CMP_SB, H, device=dev, dtype=torch.float32),
            torch.empty(4 + 8 * _CMP_SB, device=dev, dtype=torch.int32),
            {},
        )
    act, part, tab, cnts = _BUF[key]
    if bn2 not in cnts:
        cnts[bn2] = torch.zeros(H // bn2, device=dev, dtype=torch.int32)
    cnt = cnts[bn2]
    if out is None:
        out = torch.empty((M, H), device=dev, dtype=x.dtype)
    ids = topk_ids.reshape(-1)
    if ids.dtype != torch.int32:
        ids = ids.to(torch.int32)
    tw = topk_w.reshape(-1).to(torch.float32)
    n = M * K
    SB = triton.next_power_of_2(max(n, 16))
    nmax = min(n, E + n // 16)  # items <= distinct experts + extra 16-row blocks
    if M > 16 and not (grid1 or _CMP_G1):
        # item-stride grids for many items (r21 standalone, V32 / V64: 151 -> 148 / 206
        # -> 188 us per layer)
        if dev not in _NSM:
            _NSM[dev] = torch.cuda.get_device_properties(dev).multi_processor_count
        grid1, grid2 = 4 * _NSM[dev] // 10 + 1, 2 * _NSM[dev] // 10 + 1
    G1 = min(nmax, grid1 or _CMP_G1 or nmax)
    G2 = min(nmax, grid2 or _CMP_G2 or nmax)
    pkw = {"launch_pdl": True} if pdl else {}
    rkw = {}
    if red == 1:
        if ("tcnt", dev, H // bn2) not in cnts:
            cnts[("tcnt", dev, H // bn2)] = torch.zeros(
                (H // bn2) * _CMP_SB, device=dev, dtype=torch.int32
            )
        tcnt = cnts[("tcnt", dev, H // bn2)]
        rkw = dict(NVAL=True, TOPK=K)
    _cmp_route_kernel[(1,)](
        ids, n, tab, SB=SB, SBMAX=_CMP_SB, num_warps=4 if SB <= 256 else 8, **pkw, **rkw
    )
    lam = (_LAMPORT if lamport is None else lamport) and pdl and M >= 2
    if lam:
        if (dev, E) not in _DONE:
            _DONE[(dev, E)] = (
                torch.zeros(E, device=dev, dtype=torch.int32),
                torch.zeros(E, device=dev, dtype=torch.int32),
            )
        d1, d2 = _DONE[(dev, E)]
    _fc1m_kernel[(G1, INTERMEDIATE_SIZE // bn1)](
        x,
        tab,
        w13.view(torch.uint8),
        w13_sf,
        w13_gs,
        act,
        x.stride(0),
        H=H,
        INTERMEDIATE_SIZE=INTERMEDIATE_SIZE,
        TOPK=K,
        SBMAX=_CMP_SB,
        BN=bn1,
        BK=bk1,
        num_warps=nw1 or nw,
        **pkw,
        **({"EVW": "evict_first"} if ev1 else {}),
        **({"num_stages": st1} if st1 else {}),
        **({"done_ptr": d1, "LAMPORT": True} if lam else {}),
    )
    shkw = {}
    late = _LATE and lam and join is not None
    if join is not None and not late:
        # the side-stream shared expert finishes during FC1; fold the runner's shared +
        # routed add into FC2's tail
        se, sh = join
        se.wait()
        shkw = dict(sh_ptr=sh, stride_sh=sh.stride(0), HAS_SH=True)
    if _ONEXT:
        _warm_fork_pending()
    _fc2m_kernel[(G2, H // bn2)](
        act,
        tab,
        tw,
        w2.view(torch.uint8),
        w2_sf,
        w2_gs,
        part,
        cnt,
        out,
        M,
        out.stride(0),
        H=H,
        INTERMEDIATE_SIZE=INTERMEDIATE_SIZE,
        TOPK=K,
        SBMAX=_CMP_SB,
        BN=bn2,
        BK=bk2,
        num_warps=nw2 or nw,
        **pkw,
        **({"RED": red} if red else {}),
        **({"EVW": "evict_first"} if ev2 else {}),
        **({"tcnt_ptr": tcnt, "nval_ptr": tab[3 + 6 * _CMP_SB :]} if red == 1 else {}),
        **({"num_stages": st2} if st2 else {}),
        **({"TRIGGER": True} if _FC2_TRIGGER else {}),
        **shkw,
        **(
            {
                "done_ptr": d1,
                "done2_ptr": d2,
                "NT1": INTERMEDIATE_SIZE // bn1,
                "NT2": H // bn2,
                "LAMPORT": True,
            }
            if lam
            else {}
        ),
    )
    if join is not None:
        _JOINED.add(out.data_ptr())
        if late:
            if _LATE_SH:
                raise RuntimeError(
                    "[q38] late shared-expert add was not consumed by an HC combine"
                )
            _LATE_SH[out.data_ptr()] = join[1]
    return out


_CMP = os.environ.get("Q38_MOE_CMP", "0") == "1"
_CMP_MINM = int(os.environ.get("Q38_MOE_CMP_MINM", "1"))
_CMP_MAXM = min(64, int(os.environ.get("Q38_MOE_CMP_MAXM", "64")))
_CMP_G1 = int(
    os.environ.get("Q38_MOE_CMP_G1", "0")
)  # item-stride grid of FC1 / FC2 (0 = one program per item)
_CMP_G2 = int(os.environ.get("Q38_MOE_CMP_G2", "0"))


# r22 S4: per-M tiling plan for the cmp path, "<maxM>:k=v,k=v;<maxM>:..." (first entry
# with M <= maxM wins; keys bn1 bk1
# nw1 st1 bn2 bk2 nw2 st2 red; missing keys = _CFG). Same per-element math / k order
# (bit-identical, test_s4_v1.py).
_CMP_PLAN = sorted(
    (
        int(e.split(":", 1)[0]),
        {
            k: int(v)
            for k, v in (kv.split("=") for kv in e.split(":", 1)[1].split(",") if kv)
        },
    )
    for e in os.environ.get("Q38_MOE_CMP_PLAN", "").split(";")
    if e.strip()
)


def _cmp_plan(m: int) -> dict:
    for mx, c in _CMP_PLAN:
        if m <= mx:
            return c
    return {}


def cmp_takes(m: int) -> bool:
    return _CMP and _CMP_MINM <= m <= _CMP_MAXM


# --------------------------------------------------------------------------
# R3-2: byte-balanced persistent decode MoE (v2). PIC-C on CB7 showed the v1 grids leave
# work on the table: FC1 has
# ~10 owner CTAs per distinct expert at 1 CTA/SM (D ~ 20 experts -> ~203 working CTAs on
# 188 SMs = a partial 2nd wave),
# FC2 ~760 working CTAs on 752 resident slots plus a serial last-arriver k reduction. v2
# sizes the work to the GPU:
# FC1: G CTAs split the D*I (expert, act column) pairs into equal contiguous ranges (any
# D, no second wave); a chunk may
# straddle two experts (per-column expert). Same per-element math and k order as v1 ->
# act is bit-identical.
# FC2: CTA c owns rows [c*HB, c*HB+HB) of the output for every distinct expert and
# accumulates all experts of every
# token in registers (fixed distinct-expert order, deterministic) -> no partial buffer,
# no atomics, no reduction
# tail. FC1 CTA 0 publishes the routing table (D, expert per rank, slot per (rank,
# token)) for FC2.
@triton.jit
def _distinct(ids_ptr, n_slots, SB: tl.constexpr):
    """Distinct experts of the routing slots in first-occurrence order: (ids, is_first,
    rank, count).
    """
    jj = tl.arange(0, SB)
    idv = tl.load(ids_ptr + jj, mask=jj < n_slots, other=-1)
    same = (idv[:, None] == idv[None, :]) & (jj[None, :] < jj[:, None])
    dup = tl.max(same.to(tl.int32), axis=1)
    first = (dup == 0) & (idv >= 0)
    fi = first.to(tl.int32)
    rank = tl.cumsum(fi, axis=0) - 1
    return idv, first, rank, tl.sum(fi, axis=0)


@triton.jit
def _expert_of(idv, first, rank, d):
    return tl.sum(tl.where(first & (rank == d), idv, 0), axis=0)


@triton.jit
def _slots_of(
    idv, e, n_slots, TOPK: tl.constexpr, SB: tl.constexpr, BLOCK_M: tl.constexpr
):
    jj = tl.arange(0, SB)
    tm = tl.arange(0, BLOCK_M)
    hit = (
        (idv[None, :] == e)
        & ((jj[None, :] // TOPK) == tm[:, None])
        & (jj[None, :] < n_slots)
    )
    return tl.max(tl.where(hit, jj[None, :], -1), axis=1)


@triton.jit
def _fc1b_kernel(
    x_ptr,
    ids_ptr,
    w_ptr,
    sf_ptr,
    gs_ptr,
    act_ptr,
    tab_ptr,
    M,
    stride_x,
    H: tl.constexpr,
    INTERMEDIATE_SIZE: tl.constexpr,
    TOPK: tl.constexpr,
    SB: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BNC: tl.constexpr,
    BK: tl.constexpr,
    launch_pdl: tl.constexpr = False,
):
    pid = tl.program_id(0)
    G = tl.num_programs(0)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    n_slots = M * TOPK
    jj = tl.arange(0, SB)
    tm = tl.arange(0, BLOCK_M)
    idv, first, rank, nd = _distinct(ids_ptr, n_slots, SB)
    if pid == 0:
        # routing table for FC2: [0] = D, [1 + d] = expert of rank d, [1 + SB +
        # d*BLOCK_M + t] = slot of token t (-1)
        tl.store(tab_ptr + 1 + SB + jj[:, None] * BLOCK_M + tm[None, :], -1)
        tl.debug_barrier()
        tl.store(tab_ptr + 1 + rank, idv, mask=first)
        r_s = tl.max(
            tl.where(
                first[None, :] & (idv[None, :] == idv[:, None]), rank[None, :], -1
            ),
            axis=1,
        )
        tl.store(tab_ptr + 1 + SB + r_s * BLOCK_M + jj // TOPK, jj, mask=jj < n_slots)
        tl.store(tab_ptr, nd)
    P = nd * INTERMEDIATE_SIZE
    p0 = (pid * P) // G
    p1 = ((pid + 1) * P) // G
    KP4: tl.constexpr = (H // 16) // 4
    for c0 in range(p0, p1, BNC):
        cols = c0 + tl.arange(0, BNC)
        cm = cols < p1
        dA = c0 // INTERMEDIATE_SIZE
        eA = _expert_of(idv, first, rank, dA)
        eB = _expert_of(idv, first, rank, dA + 1)
        inB = cols >= (dA + 1) * INTERMEDIATE_SIZE
        j = tl.where(
            inB, cols - (dA + 1) * INTERMEDIATE_SIZE, cols - dA * INTERMEDIATE_SIZE
        )  # act column within the expert
        e64 = tl.where(inB, eB, eA).to(tl.int64)
        w_rows = w_ptr + (e64 * (2 * INTERMEDIATE_SIZE) + j) * (
            H // 2
        )  # up rows; gate rows are I below
        sf_e = sf_ptr + e64 * (2 * INTERMEDIATE_SIZE * (H // 16))
        acc_u = tl.zeros((BLOCK_M, BNC), dtype=tl.float32)
        acc_g = tl.zeros((BLOCK_M, BNC), dtype=tl.float32)
        for k0 in range(0, H, BK):
            offs_kb = k0 // 2 + tl.arange(0, BK // 2)
            offs_k = k0 + tl.arange(0, BK)
            x = tl.load(
                x_ptr + tm[:, None] * stride_x + offs_k[None, :],
                mask=(tm < M)[:, None],
                other=0.0,
            )
            cb = k0 // 16 + tl.arange(0, BK // 16)
            for half in tl.static_range(2):
                wb = tl.load(
                    w_rows[:, None]
                    + half * INTERMEDIATE_SIZE * (H // 2)
                    + offs_kb[None, :],
                    mask=cm[:, None],
                    other=0,
                ).to(tl.int32)
                lo, hi = _decode_bytes(wb, x_ptr, 2)
                wv = tl.reshape(tl.join(lo, hi), (BNC, BK))
                sf = tl.load(
                    sf_e[:, None]
                    + _sf_offset(
                        (j + half * INTERMEDIATE_SIZE)[:, None], cb[None, :], KP4
                    ),
                    mask=cm[:, None],
                    other=0.0,
                )
                sfv = sf.to(tl.float32).to(wv.dtype)
                wv = tl.reshape(
                    tl.reshape(wv, (BNC, BK // 16, 16)) * sfv[:, :, None], (BNC, BK)
                )
                part = tl.dot(x.to(wv.dtype), tl.trans(wv))
                if half == 0:
                    acc_u += part
                else:
                    acc_g += part
        gsv = tl.load(gs_ptr + e64, mask=cm, other=0.0)
        g = acc_g * gsv[None, :]
        u = acc_u * gsv[None, :]
        a = (g / (1.0 + tl.exp(-g))) * u
        tsA = _slots_of(idv, eA, n_slots, TOPK, SB, BLOCK_M)
        tsB = _slots_of(idv, eB, n_slots, TOPK, SB, BLOCK_M)
        ts = tl.where(inB[None, :], tsB[:, None], tsA[:, None])
        tl.store(
            act_ptr + ts.to(tl.int64) * INTERMEDIATE_SIZE + j[None, :],
            a.to(act_ptr.dtype.element_ty),
            mask=(ts >= 0) & cm[None, :],
        )
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()


@triton.jit
def _fc2b_kernel(
    act_ptr,
    tab_ptr,
    tw_ptr,
    w_ptr,
    sf_ptr,
    gs_ptr,
    out_ptr,
    M,
    stride_o,
    H: tl.constexpr,
    INTERMEDIATE_SIZE: tl.constexpr,
    SB: tl.constexpr,
    BLOCK_M: tl.constexpr,
    HB: tl.constexpr,
    BK: tl.constexpr,
    launch_pdl: tl.constexpr = False,
):
    pid = tl.program_id(0)
    r16 = tl.arange(0, 16)
    rows = pid * HB + r16
    rm = (r16 < HB) & (rows < H)
    tm = tl.arange(0, BLOCK_M)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    nd = tl.load(tab_ptr)
    KP4: tl.constexpr = (INTERMEDIATE_SIZE // 16) // 4
    acc = tl.zeros((BLOCK_M, 16), dtype=tl.float32)
    for d in range(0, nd):
        e64 = tl.load(tab_ptr + 1 + d).to(tl.int64)
        ts = tl.load(tab_ptr + 1 + SB + d * BLOCK_M + tm)
        valid = ts >= 0
        w_e = w_ptr + e64 * (H * (INTERMEDIATE_SIZE // 2))
        sf_e = sf_ptr + e64 * (H * (INTERMEDIATE_SIZE // 16))
        part = tl.zeros((BLOCK_M, 16), dtype=tl.float32)
        for k0 in tl.static_range(0, INTERMEDIATE_SIZE, BK):
            offs_kb = k0 // 2 + tl.arange(0, BK // 2)
            offs_k = k0 + tl.arange(0, BK)
            a = tl.load(
                act_ptr
                + tl.maximum(ts, 0)[:, None].to(tl.int64) * INTERMEDIATE_SIZE
                + offs_k[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            wb = tl.load(
                w_e + rows[:, None] * (INTERMEDIATE_SIZE // 2) + offs_kb[None, :],
                mask=rm[:, None],
                other=0,
            ).to(tl.int32)
            lo, hi = _decode_bytes(wb, tab_ptr, 2)
            wv = tl.reshape(tl.join(lo, hi), (16, BK))
            cb = k0 // 16 + tl.arange(0, BK // 16)
            sfv = (
                tl.load(
                    sf_e + _sf_offset(rows[:, None], cb[None, :], KP4),
                    mask=rm[:, None],
                    other=0.0,
                )
                .to(tl.float32)
                .to(wv.dtype)
            )
            wv = tl.reshape(
                tl.reshape(wv, (16, BK // 16, 16)) * sfv[:, :, None], (16, BK)
            )
            part += tl.dot(a.to(wv.dtype), tl.trans(wv))
        gs = tl.load(gs_ptr + e64)
        tw = tl.load(tw_ptr + tl.maximum(ts, 0), mask=valid, other=0.0)
        acc += part * gs * tw[:, None]
    tl.store(
        out_ptr + tm[:, None] * stride_o + rows[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=(tm < M)[:, None] & rm[None, :],
    )


@triton.jit
def _fc2c_kernel(
    act_ptr,
    tab_ptr,
    tw_ptr,
    w_ptr,
    sf_ptr,
    gs_ptr,
    part_ptr,
    cnt_ptr,
    out_ptr,
    M,
    stride_o,
    H: tl.constexpr,
    INTERMEDIATE_SIZE: tl.constexpr,
    TOPK: tl.constexpr,
    SB: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BR: tl.constexpr,
    BK: tl.constexpr,
    launch_pdl: tl.constexpr = False,
):
    """FC2 over (distinct expert, BR-row block) tiles dealt round-robin to a fixed grid
    (several CTAs per SM for memory parallelism, at most one tile of imbalance).
    Per-slot partials and the k-ordered last-arriver reduction per row block are
    those of _fc2_kernel, so the output is bit-identical to v1.
    """
    pid = tl.program_id(0)
    G = tl.num_programs(0)
    tm = tl.arange(0, BLOCK_M)
    rr = tl.arange(0, BR)
    NRB: tl.constexpr = H // BR
    KP4: tl.constexpr = (INTERMEDIATE_SIZE // 16) // 4
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    nd = tl.load(tab_ptr)
    T = nd * NRB
    for i in range(pid, T, G):
        d = i // NRB
        rows = (i - d * NRB) * BR + rr
        e64 = tl.load(tab_ptr + 1 + d).to(tl.int64)
        ts = tl.load(tab_ptr + 1 + SB + d * BLOCK_M + tm)
        valid = ts >= 0
        ts0 = tl.maximum(ts, 0).to(tl.int64)
        w_e = w_ptr + e64 * (H * (INTERMEDIATE_SIZE // 2))
        sf_e = sf_ptr + e64 * (H * (INTERMEDIATE_SIZE // 16))
        acc = tl.zeros((BLOCK_M, BR), dtype=tl.float32)
        for k0 in tl.static_range(0, INTERMEDIATE_SIZE, BK):
            offs_kb = k0 // 2 + tl.arange(0, BK // 2)
            offs_k = k0 + tl.arange(0, BK)
            a = tl.load(
                act_ptr + ts0[:, None] * INTERMEDIATE_SIZE + offs_k[None, :],
                mask=valid[:, None],
                other=0.0,
            )
            wb = tl.load(
                w_e + rows[:, None] * (INTERMEDIATE_SIZE // 2) + offs_kb[None, :]
            ).to(tl.int32)
            lo, hi = _decode_bytes(wb, tab_ptr, 2)
            wv = tl.reshape(tl.join(lo, hi), (BR, BK))
            cb = k0 // 16 + tl.arange(0, BK // 16)
            sfv = (
                tl.load(sf_e + _sf_offset(rows[:, None], cb[None, :], KP4))
                .to(tl.float32)
                .to(wv.dtype)
            )
            wv = tl.reshape(
                tl.reshape(wv, (BR, BK // 16, 16)) * sfv[:, :, None], (BR, BK)
            )
            acc += tl.dot(a.to(wv.dtype), tl.trans(wv))
        gs = tl.load(gs_ptr + e64)
        tw = tl.load(tw_ptr + ts0, mask=valid, other=0.0)
        y = acc * gs * tw[:, None]
        tl.store(part_ptr + ts0[:, None] * H + rows[None, :], y, mask=valid[:, None])
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    tl.debug_barrier()
    for i in range(pid, T, G):
        d = i // NRB
        rb = i - d * NRB
        old = tl.atomic_add(cnt_ptr + rb, 1, sem="acq_rel", scope="gpu")
        if old == nd - 1:
            rows = rb * BR + rr
            for t in range(0, M):
                s = tl.zeros((BR,), dtype=tl.float32)
                for k in range(0, TOPK):
                    s += tl.load(
                        part_ptr + (t * TOPK + k).to(tl.int64) * H + rows,
                        cache_modifier=".cg",
                    )
                tl.store(out_ptr + t * stride_o + rows, s.to(out_ptr.dtype.element_ty))
            tl.atomic_xchg(cnt_ptr + rb, 0)


_NSM = {}


def nvfp4_moe_decode_v2(
    x,
    topk_ids,
    topk_w,
    w13,
    w13_sf,
    w13_gs,
    w2,
    w2_sf,
    w2_gs,
    out=None,
    g1: int = 0,
    bnc: int = 64,
    bk1: int = 256,
    nw1: int = 4,
    st1: int = 3,
    hb: int = 16,
    bk2: int = 128,
    nw2: int = 4,
    st2: int = 3,
    pdl: bool = False,
    fc2: str = "c",
    g2: int = 0,
    br: int = 32,
):
    """Byte-balanced v2 of nvfp4_moe_decode (same inputs / outputs; M * K <= 128)."""
    M, H = x.shape
    K = topk_ids.shape[1]
    E, I2, _ = w13.shape
    INTERMEDIATE_SIZE = I2 // 2
    assert M <= 16 and x.stride(1) == 1 and M * K <= 128
    dev = x.device
    key = (dev, H, INTERMEDIATE_SIZE, K, "v2")
    if key not in _BUF:
        SBmax = 128
        _BUF[key] = (
            torch.empty(16 * K, INTERMEDIATE_SIZE, device=dev, dtype=torch.bfloat16),
            torch.empty(1 + SBmax + SBmax * 16, device=dev, dtype=torch.int32),
            torch.empty(16 * K, H, device=dev, dtype=torch.float32),
            {},
        )
    act, tab, part, cnts = _BUF[key]
    if dev not in _NSM:
        _NSM[dev] = torch.cuda.get_device_properties(dev).multi_processor_count
    if out is None:
        out = torch.empty((M, H), device=dev, dtype=x.dtype)
    ids = topk_ids.reshape(-1).to(torch.int32)
    tw = topk_w.reshape(-1).to(torch.float32)
    SB = triton.next_power_of_2(max(M * K, 16))
    kw = {"launch_pdl": True} if pdl else {}
    _fc1b_kernel[(g1 or _NSM[dev],)](
        x,
        ids,
        w13.view(torch.uint8),
        w13_sf,
        w13_gs,
        act,
        tab,
        M,
        x.stride(0),
        H=H,
        INTERMEDIATE_SIZE=INTERMEDIATE_SIZE,
        TOPK=K,
        SB=SB,
        BLOCK_M=16,
        BNC=bnc,
        BK=bk1,
        num_warps=nw1,
        num_stages=st1,
        **kw,
    )
    if fc2 == "b":
        _fc2b_kernel[(triton.cdiv(H, hb),)](
            act,
            tab,
            tw,
            w2.view(torch.uint8),
            w2_sf,
            w2_gs,
            out,
            M,
            out.stride(0),
            H=H,
            INTERMEDIATE_SIZE=INTERMEDIATE_SIZE,
            SB=SB,
            BLOCK_M=16,
            HB=hb,
            BK=bk2,
            num_warps=nw2,
            num_stages=st2,
            **kw,
        )
        return out
    if br not in cnts:
        cnts[br] = torch.zeros(H // br, device=dev, dtype=torch.int32)
    _fc2c_kernel[(g2 or 4 * _NSM[dev],)](
        act,
        tab,
        tw,
        w2.view(torch.uint8),
        w2_sf,
        w2_gs,
        part,
        cnts[br],
        out,
        M,
        out.stride(0),
        H=H,
        INTERMEDIATE_SIZE=INTERMEDIATE_SIZE,
        TOPK=K,
        SB=SB,
        BLOCK_M=16,
        BR=br,
        BK=bk2,
        num_warps=nw2,
        num_stages=st2,
        **kw,
    )
    return out


# R5-8: the MTP head's W4A16 NVFP4 experts run on vLLM's Marlin path (Marlin-repacked
# weights). Keep a copy of their
# checkpoint-format weights in the layout this module reads (w3/w1 row order, swizzled
# e4m3 block scales, per-expert
# weight global scales) and run decode-size calls with nvfp4_moe_decode instead
# (Q38_MTP_P21=1, +~1.4 GB).
_MTP_P21 = os.environ.get("Q38_MTP_P21", "0") == "1"
_RAW = {}


def register_raw(
    w13_final, w13, w13_scale, w13_scale_2, w2, w2_scale, w2_scale_2
) -> None:
    """Called once per W4A16 NVFP4 MoE layer at weight processing: checkpoint-format
    tensors (w13 = [w1; w3] rows), keyed by the data pointer of the layer's final
    (Marlin) w13 weight.
    """
    from vllm.logger import init_logger
    from vllm.model_executor.layers.quantization.utils.flashinfer_fp4_moe import (
        reorder_w1w3_to_w3w1,
    )
    from vllm.model_executor.layers.quantization.utils.nvfp4_utils import (
        swizzle_blockscale,
    )

    w13c, s13c = reorder_w1w3_to_w3w1(
        w13.clone().contiguous(), w13_scale.clone().contiguous()
    )
    _RAW[w13_final.data_ptr()] = (
        w13c,
        swizzle_blockscale(s13c),
        w13_scale_2.float().contiguous(),
        w2.clone().contiguous(),
        swizzle_blockscale(w2_scale.clone().contiguous()),
        w2_scale_2.float().contiguous(),
    )
    init_logger(__name__).info(
        "[q38] R5-8: decode MoE copy of a W4A16 NVFP4 MoE layer (%d experts, %.2f GB)",
        w13.shape[0],
        sum(t.numel() * t.element_size() for t in _RAW[w13_final.data_ptr()]) / 2**30,
    )


def moe_decode_raw(w1, x, topk_ids, topk_w, out, shared_experts=None):
    """R5-8 entry from FusedMoEKernelModularImpl.apply for a MarlinExperts layer
    registered by register_raw; None if the layer has no copy (then the Marlin path
    runs).
    """
    p = _RAW.get(w1.data_ptr())
    if p is None:
        return None
    w13, s13, gs13, w2, s2, gs2 = p
    return nvfp4_moe_decode(
        x,
        topk_ids,
        topk_w,
        w13,
        s13,
        gs13,
        w2,
        s2,
        gs2,
        out=out,
        bn1=_CFG["bn1"],
        bk1=_CFG["bk1"],
        bn2=_CFG["bn2"],
        bk2=_CFG["bk2"],
        nw=_CFG["nw"],
        lut=2,
        pdl=_PDL,
        st1=_CFG["st1"] if x.shape[0] >= 2 else None,
        st2=_CFG["st2"],
        tailv=_CFG["tailv"] and x.shape[0] >= 2,
        join=_join_of(shared_experts, x),
    )
