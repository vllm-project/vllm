"""Small-M W8A16 MXFP8 GEMV for SM120 (Triton).

y[M, N] = x[M, K] (bf16) @ dequant(w[N, K] e4m3, s[N, K/32] e8m0)^T, fp32
accumulation, bf16 output. Dequant is exact in bf16 (e4m3 mantissa x power-of-two
scale). Intended for decode-size M (<= 16) on layers whose N is too narrow for a
128-wide GEMM tile to fill the GPU (out_proj / o_proj / shared-expert projections).
"""

import os

import torch
import triton
import triton.language as tl


@triton.jit
def _l2_prefetch(addr):
    return tl.inline_asm_elementwise(
        "prefetch.global.L2 [$1];\n\tmov.u32 $0, 0;",
        "=r,l",
        [addr],
        dtype=tl.int32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _mxfp8_gemv_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    y_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_wn,
    stride_sn,
    stride_ym,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    PREFETCH: tl.constexpr = False,
    launch_pdl: tl.constexpr = False,
    ws_ptr=None,
    cnt_ptr=None,
    REDUCE: tl.constexpr = False,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M
    k_span = K // SPLIT_K
    k_begin = pid_k * k_span
    if PREFETCH:
        # weights-first PDL prologue: pull this CTA's weight rows into L2 before waiting
        # on the producer
        LINES: tl.constexpr = 32
        for kb in range(0, k_span, 128 * LINES):
            offs_l = kb + tl.arange(0, LINES) * 128
            _l2_prefetch(
                w_ptr
                + offs_n[:, None] * stride_wn
                + (k_begin + tl.minimum(offs_l, k_span - 128))[None, :]
            )
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kk in range(0, k_span, BLOCK_K):
        offs_k = k_begin + kk + tl.arange(0, BLOCK_K)
        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        w = tl.load(w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :])
        offs_s = (k_begin + kk) // 32 + tl.arange(0, BLOCK_K // 32)
        s = tl.load(s_ptr + offs_n[:, None] * stride_sn + offs_s[None, :])
        scale = (s.to(tl.int32) << 23).to(tl.float32, bitcast=True)  # 2^(s-127)
        wf = (
            tl.reshape(w.to(tl.float32), (BLOCK_N, BLOCK_K // 32, 32))
            * scale[:, :, None]
        )
        wb = tl.reshape(wf, (BLOCK_N, BLOCK_K)).to(tl.bfloat16)
        acc += tl.dot(x, tl.trans(wb))
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    if SPLIT_K == 1:
        tl.store(
            y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :],
            acc.to(y_ptr.dtype.element_ty),
            mask=mask_m[:, None],
        )
    elif REDUCE:
        # in-kernel split-K reduction: partials to a workspace, the last-arriving CTA of
        # this N tile sums them in
        # split order (bit-identical to fp32 atomics on a zeroed buffer for SPLIT_K ==
        # 2) and writes bf16
        tl.store(
            ws_ptr + (pid_k * BLOCK_M + offs_m[:, None]) * N + offs_n[None, :], acc
        )
        old = tl.atomic_add(cnt_ptr + pid_n, 1, sem="acq_rel", scope="gpu")
        if old == SPLIT_K - 1:
            tot = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for sk in tl.static_range(SPLIT_K):
                tot += tl.load(
                    ws_ptr + (sk * BLOCK_M + offs_m[:, None]) * N + offs_n[None, :],
                    cache_modifier=".cg",
                )
            tl.store(
                y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :],
                tot.to(y_ptr.dtype.element_ty),
                mask=mask_m[:, None],
            )
            tl.atomic_xchg(cnt_ptr + pid_n, 0)
    else:
        tl.atomic_add(
            y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :],
            acc,
            mask=mask_m[:, None],
            sem="relaxed",
        )


_PDL = (
    os.environ.get("Q38_GEMV_PDL", "0") == "1"
)  # launch with PDL (gdc_wait / launch_dependents)
_PREFETCH = (
    os.environ.get("Q38_GEMV_PREFETCH", "0") == "1"
)  # weights-first L2 prefetch before gdc_wait
_REDUCE = (
    os.environ.get("Q38_GEMV_REDUCE", "0") == "1"
)  # split-K reduced in-kernel (no memset / cast kernels)
_RES = os.environ.get("Q38_RESGEMV", "0") in (
    "1",
    "all",
)  # R4-1: register-resident GEMV for eligible (M, N, K)
_INPROJ_TRIGGER = (
    os.environ.get("Q38_INPROJ_TRIGGER", "0") == "1"
)  # R4-1c: GDN in_proj releases its dependents at entry
_res = None


def _resident():
    global _res
    if _res is None:
        try:
            from . import q38_resgemv as _res
        except ImportError:
            import q38_resgemv as _res
        _res.preload()
    return _res


_WS = {}
# r21 dense: one CTA applies its dequantized weight tile to all M rows (BLOCK_M = 16 /
# 32 / 64 = next power of two of
# M, at least 16), so a weight is read once for M <= 64 (tree verify of up to 64 nodes).
# M <= 16 keeps BLOCK_M = 16
# (bit-identical to the round-19 kernels).
MAX_M = 64


def _bm(M: int) -> int:
    return max(16, triton.next_power_of_2(M))


def mxfp8_gemv(
    x: torch.Tensor,
    w: torch.Tensor,
    s: torch.Tensor,
    block_n: int = 32,
    block_k: int = 256,
    split_k: int = 1,
    num_warps: int = 4,
    num_stages: int = 3,
    pdl: bool | None = None,
    prefetch: bool | None = None,
    reduce: bool | None = None,
) -> torch.Tensor:
    M, K = x.shape
    N = w.shape[0]
    if _RES and _resident().take(M, N, K):
        return _res.resgemv(x, w, s)
    assert K % (block_k * split_k) == 0 and N % block_n == 0 and M <= MAX_M
    BM = _bm(M)
    pdl = _PDL if pdl is None else pdl
    prefetch = (_PREFETCH if prefetch is None else prefetch) and pdl
    kw = (
        dict(PREFETCH=True, launch_pdl=True)
        if prefetch
        else (dict(launch_pdl=True) if pdl else {})
    )
    reduce = split_k > 1 and (_REDUCE if reduce is None else reduce)
    if split_k == 1 or reduce:
        y = torch.empty((M, N), device=x.device, dtype=x.dtype)
    else:
        y = torch.zeros((M, N), device=x.device, dtype=torch.float32)
    if reduce:
        key = (x.device, N, split_k, block_n, BM)
        if key not in _WS:
            _WS[key] = (
                torch.empty(split_k * BM * N, device=x.device, dtype=torch.float32),
                torch.zeros(N // block_n, device=x.device, dtype=torch.int32),
            )
        ws, cnt = _WS[key]
        kw.update(ws_ptr=ws, cnt_ptr=cnt, REDUCE=True)
    _mxfp8_gemv_kernel[(N // block_n, split_k)](
        x,
        w,
        s,
        y,
        M,
        N,
        K,
        x.stride(0),
        w.stride(0),
        s.stride(0),
        y.stride(0),
        BLOCK_M=BM,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        SPLIT_K=split_k,
        num_warps=num_warps,
        num_stages=num_stages,
        **kw,
    )
    return y if (split_k == 1 or reduce) else y.to(x.dtype)


_PLANS = None


def plan_for(n: int, k: int) -> dict:
    """Read per-M GEMV configs for an (N, K) layer from Q38_MXFP8_GEMV_PLANS."""
    global _PLANS
    if _PLANS is None:
        import json
        import os

        path = os.environ.get("Q38_MXFP8_GEMV_PLANS")
        if path:
            with open(path) as plan_file:
                _PLANS = json.load(plan_file)
        else:
            _PLANS = {}
        if _PLANS:
            from vllm.logger import init_logger

            init_logger(__name__).info(
                "[q38] MXFP8 GEMV plans active for %s", sorted(_PLANS)
            )
    if _RES and _resident().eligible(1, n, k):
        # module loaded and workspaces allocated now, at weight-processing time (no
        # graph capture active)
        pass
    return {int(m): cfg for m, cfg in _PLANS.get(f"{n}:{k}", {}).items()}


@triton.jit
def _mxfp8_gemv_plus_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    y_ptr,
    b_ptr,
    yb_ptr,
    M,
    N,
    K,
    NB,
    stride_xm,
    stride_wn,
    stride_sn,
    stride_ym,
    stride_bn,
    stride_ybm,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_NB: tl.constexpr,
    NB_CTAS: tl.constexpr,
    z_ptr=None,
    ZN=0,
    HAS_Z: tl.constexpr = False,
    TRIGGER: tl.constexpr = False,
    zep_ptr=None,
    ZEP: tl.constexpr = False,
):
    """P22: one launch computes y = x @ dequant(w, s)^T (MXFP8 rows, same math and
    tiling as _mxfp8_gemv_kernel with SPLIT_K == 1) and yb = x @ b^T for a second,
    small BF16 weight that shares the input (GDN in_proj_ba). The first NB_CTAS
    programs take the BF16 rows (BLOCK_NB rows each, sized to the same bytes per CTA
    as an MXFP8 tile so they never become the tail); the rest are the MXFP8 tiles.
    """
    if TRIGGER:
        # R4-1c: release the PDL chain conv -> GDN core -> resident o_proj at entry; the
        # o_proj CTAs take SMs as this
        # grid's CTAs drain and stream their weights in this kernel's DRAM-idle tail
        # (all dependents wait)
        tl.extra.cuda.gdc_launch_dependents()
    pid = tl.program_id(0)
    if ZEP:
        first_program = pid == 0
        if first_program:
            # R5-7: count this split launch; its z GEMV (side stream) will complete
            # ZCTAS more CTAs
            tl.atomic_add(zep_ptr, 1, sem="relaxed", scope="gpu")
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    if pid < NB_CTAS:
        offs_b = pid * BLOCK_NB + tl.arange(0, BLOCK_NB)
        mask_b = offs_b < NB
        accb = tl.zeros((BLOCK_M, BLOCK_NB), dtype=tl.float32)
        for kk in range(0, K, BLOCK_K):
            offs_k = kk + tl.arange(0, BLOCK_K)
            x = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
            b = tl.load(
                b_ptr + offs_b[:, None] * stride_bn + offs_k[None, :],
                mask=mask_b[:, None],
                other=0.0,
            )
            accb += tl.dot(x, tl.trans(b))
        tl.store(
            yb_ptr + offs_m[:, None] * stride_ybm + offs_b[None, :],
            accb.to(yb_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_b[None, :],
        )
        if HAS_Z:
            # R3 glue: zero-fill a consumer buffer (the GDN core output) here instead of
            # a separate memset kernel
            ZB: tl.constexpr = 2048
            offs_z = tl.arange(0, ZB)
            for z0 in range(pid * ZB, ZN, NB_CTAS * ZB):
                tl.store(
                    z_ptr + z0 + offs_z,
                    tl.zeros((ZB,), dtype=z_ptr.dtype.element_ty),
                    mask=z0 + offs_z < ZN,
                )
    else:
        pid_n = pid - NB_CTAS
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for kk in range(0, K, BLOCK_K):
            offs_k = kk + tl.arange(0, BLOCK_K)
            x = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
            w = tl.load(w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :])
            offs_s = kk // 32 + tl.arange(0, BLOCK_K // 32)
            s = tl.load(s_ptr + offs_n[:, None] * stride_sn + offs_s[None, :])
            scale = (s.to(tl.int32) << 23).to(tl.float32, bitcast=True)  # 2^(s-127)
            wf = (
                tl.reshape(w.to(tl.float32), (BLOCK_N, BLOCK_K // 32, 32))
                * scale[:, :, None]
            )
            wb = tl.reshape(wf, (BLOCK_N, BLOCK_K)).to(tl.bfloat16)
            acc += tl.dot(x, tl.trans(wb))
        tl.store(
            y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :],
            acc.to(y_ptr.dtype.element_ty),
            mask=mask_m[:, None],
        )


@triton.jit
def _mxfp8_gemv_z_kernel(
    x_ptr,
    w_ptr,
    s_ptr,
    y_ptr,
    zc_ptr,
    M,
    K,
    stride_xm,
    stride_wn,
    stride_sn,
    stride_ym,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """R5-7: the output-gate (z) rows of the GDN in_proj on a side stream: the MXFP8
    tile math of _mxfp8_gemv_plus_kernel unchanged (bit-identical columns); each CTA
    then releases one count on zc[0], which the GDN core's gated-norm tail acquires
    before it reads z.
    """
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kk in range(0, K, BLOCK_K):
        offs_k = kk + tl.arange(0, BLOCK_K)
        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        w = tl.load(w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :])
        offs_s = kk // 32 + tl.arange(0, BLOCK_K // 32)
        s = tl.load(s_ptr + offs_n[:, None] * stride_sn + offs_s[None, :])
        scale = (s.to(tl.int32) << 23).to(tl.float32, bitcast=True)  # 2^(s-127)
        wf = (
            tl.reshape(w.to(tl.float32), (BLOCK_N, BLOCK_K // 32, 32))
            * scale[:, :, None]
        )
        wb = tl.reshape(wf, (BLOCK_N, BLOCK_K)).to(tl.bfloat16)
        acc += tl.dot(x, tl.trans(wb))
    tl.store(
        y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :],
        acc.to(y_ptr.dtype.element_ty),
        mask=mask_m[:, None],
    )
    tl.debug_barrier()  # every thread's z stores precede the release below
    tl.atomic_add(zc_ptr, 1, sem="release", scope="gpu")


# R5-7: split the GDN in_proj: the main launch computes q/k/v (+ ba), the output-gate
# rows z (needed only by the GDN
# core's gated-norm tail) run on a side stream after it, during conv + GDN core.
# Counters per device (int64, only
# grow): zc[0] = z CTAs completed, zc[1] = split launches; the GDN tail waits until
# zc[0] >= zc[1] * ZCTAS.
_ZSPLIT = os.environ.get("Q38_INPROJ_ZSPLIT", "0") == "1"
# z GEMV tiling (default = the main launch's): fewer, wider CTAs leave whole SMs to the
# resident o_proj clusters
_ZBN = int(os.environ.get("Q38_ZSPLIT_BN", "0"))
_ZWARPS = int(os.environ.get("Q38_ZSPLIT_WARPS", "0"))
_ZSTAGES = int(os.environ.get("Q38_ZSPLIT_STAGES", "0"))
_ZC, _ZSIDE, _ZPEND, _ZDONE = {}, {}, {}, []
# r21 dense: the z side-stream split only up to this many rows (above it the whole
# in_proj is one launch: at 33..64
# rows the split's z GEMV overlaps the GDN tree core and both slow down, V=64 nsys +0.5
# ms)
_ZSPLIT_MAXM = int(os.environ.get("Q38_ZSPLIT_MAXM", "16"))


def _zsplit_can_fork() -> bool:
    try:
        from .q38_l2warm import _can_fork
    except ImportError:
        from q38_l2warm import _can_fork
    return _can_fork()


# q38 P47: a warm plan launched on its own side stream after the z GEMV's completion
# event (the DRAM trough between
# z's end and the MLP-side HC); the decoder layer joins it (postz_join).
_POSTZ_PLAN = None
_POSTZ_SIDE, _POSTZ_EVS = {}, []


def set_postz(plan) -> None:
    global _POSTZ_PLAN
    _POSTZ_PLAN = plan


def _postz_launch(dev, ev) -> None:
    global _POSTZ_PLAN
    plan, _POSTZ_PLAN = _POSTZ_PLAN, None
    if plan is None or not plan.regs:
        return
    s2 = _POSTZ_SIDE.setdefault(dev, torch.cuda.Stream(device=dev, priority=0))
    s2.wait_event(ev)
    with torch.cuda.stream(s2):
        plan.launch()
        ev2 = torch.cuda.Event()
        ev2.record(s2)
    _POSTZ_EVS.append(ev2)


def postz_join() -> None:
    evs = _POSTZ_EVS[:]
    _POSTZ_EVS.clear()
    for ev in evs:
        torch.cuda.current_stream().wait_event(ev)


def zsplit_take(z: torch.Tensor):
    """For the q38 GDN core: (counters, z CTAs) if `z` is the pending output of a split
    in_proj (then its tail must wait on the counters), else None.
    """
    if not _ZPEND or not isinstance(z, torch.Tensor):
        return None
    p = _ZPEND.pop(z.data_ptr(), None)
    if p is None:
        return None
    _ZDONE.append(p[0])
    return p[1], p[2]


def zsplit_join(z: torch.Tensor | None = None) -> None:
    """Make the current stream wait for the z GEMV of `z` (any consumer that does not
    wait on the counters), or with no argument for every split forked since the last
    call (graph-capture join at the end of the GDN layer).
    """
    if z is not None:
        p = (
            _ZPEND.pop(z.data_ptr(), None)
            if _ZPEND and isinstance(z, torch.Tensor)
            else None
        )
        if p is not None:
            torch.cuda.current_stream().wait_event(p[0])
        return
    evs = _ZDONE[:] + [p[0] for p in _ZPEND.values()]
    _ZDONE.clear()
    _ZPEND.clear()
    for ev in evs:
        torch.cuda.current_stream().wait_event(ev)


def mxfp8_gemv_plus(
    x: torch.Tensor,
    w: torch.Tensor,
    s: torch.Tensor,
    b: torch.Tensor,
    block_n: int = 32,
    block_k: int = 256,
    split_k: int = 1,
    num_warps: int = 4,
    num_stages: int = 3,
    block_nb: int | None = None,
    zero: torch.Tensor | None = None,
    zsplit: int = 0,
    **_unused,
) -> tuple[torch.Tensor, torch.Tensor]:
    """(x @ dequant(w, s)^T, x @ b^T) in one launch; w/s MXFP8 [N, K] / e8m0 [N, K/32],
    b bf16 [NB, K]. zero: optional contiguous tensor that the same launch fills with
    zeros (R3 glue fold). zsplit: R5-7 (Q38_INPROJ_ZSPLIT=1): the last `zsplit` rows
    run as a second GEMV on a side stream after this one; the caller's consumer of
    y[:, N - zsplit:] must use zsplit_take (counter wait) or zsplit_join (stream
    wait).
    """
    M, K = x.shape
    N = w.shape[0]
    NB = b.shape[0]
    assert (
        split_k == 1
        and K % block_k == 0
        and N % block_n == 0
        and M <= MAX_M
        and b.shape[1] == K
    )
    BM = _bm(M)
    assert b.dtype == x.dtype and b.stride(1) == 1
    if (
        block_nb is None
    ):  # same bytes per CTA as one MXFP8 tile (1-byte weights) for 2-byte weights
        block_nb = max(16, block_n // b.element_size())
    nb_ctas = triton.cdiv(NB, block_nb)
    y = torch.empty((M, N), device=x.device, dtype=x.dtype)
    yb = torch.empty((M, NB), device=x.device, dtype=x.dtype)
    zbn = _ZBN or block_n
    split = (
        _ZSPLIT
        and M <= _ZSPLIT_MAXM
        and 0 < zsplit < N
        and zsplit % block_n == 0
        and zsplit % zbn == 0
        and _zsplit_can_fork()
    )
    nq = N - zsplit if split else N
    kw = {}
    if split:
        dev = x.device
        if dev not in _ZC:
            _ZC[dev] = torch.zeros(2, device=dev, dtype=torch.int64)
        zc = _ZC[dev]
        kw = dict(zep_ptr=zc[1:], ZEP=True)
    _mxfp8_gemv_plus_kernel[(nb_ctas + nq // block_n,)](
        x,
        w,
        s,
        y,
        b,
        yb,
        M,
        N,
        K,
        NB,
        x.stride(0),
        w.stride(0),
        s.stride(0),
        y.stride(0),
        b.stride(0),
        yb.stride(0),
        BLOCK_M=BM,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        BLOCK_NB=block_nb,
        NB_CTAS=nb_ctas,
        num_warps=num_warps,
        num_stages=num_stages,
        **({"TRIGGER": True} if _INPROJ_TRIGGER else {}),
        **(
            {"z_ptr": zero, "ZN": zero.numel(), "HAS_Z": True}
            if zero is not None
            else {}
        ),
        **kw,
    )
    if split:
        cur = torch.cuda.current_stream()
        ev0 = torch.cuda.Event()
        ev0.record(cur)
        side = _ZSIDE.setdefault(dev, torch.cuda.Stream(device=dev, priority=0))
        side.wait_event(ev0)
        yz = y[:, nq:]
        with torch.cuda.stream(side):
            _mxfp8_gemv_z_kernel[(zsplit // zbn,)](
                x,
                w[nq:],
                s[nq:],
                yz,
                zc,
                M,
                K,
                x.stride(0),
                w.stride(0),
                s.stride(0),
                y.stride(0),
                BLOCK_M=BM,
                BLOCK_N=zbn,
                BLOCK_K=block_k,
                num_warps=_ZWARPS or num_warps,
                num_stages=_ZSTAGES or num_stages,
            )
            ev1 = torch.cuda.Event()
            ev1.record(side)
        _ZPEND[yz.data_ptr()] = (ev1, zc, zsplit // zbn)
        _postz_launch(dev, ev1)
    return y, yb
