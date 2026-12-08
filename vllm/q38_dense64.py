"""r21 dense: weight-bound BF16 GEMMs of a tree verify with M = 9..64 rows (Triton,
split-K, in-kernel reduction).

y[M, N] = x[M, K] (bf16) @ w[N, K]^T (bf16), fp32 accumulation. Every CTA owns a
[BLOCK_N, K / SPLIT_K] weight slice and applies it to all M rows (BLOCK_M = 16 / 32 /
64), so each weight is read from DRAM once per call; split-K partials go to a
workspace and the last CTA of an N tile sums them in split order (deterministic) and
runs the epilogue: EPI 0: plain output (bf16 or fp32)                      - router
logits (fp32), lm_head / shared-expert down (bf16) EPI 1: HC down + mHC SiLU: y =
bf16(x @ w^T); y[:, :rank] = bf16(SiLU(y / hc)) (the unfused path's materialized bf16
projection followed by hc_silu; columns rank.. stay the bf16 injection logits) Same
dtypes as the paths it replaces (bf16 operands, fp32 accumulation); fp32 summation
order differs.

Switches (all off by default): Q38_D64_HC=1      HC down (+SiLU) for
MAX(Q38_RESHC_MAXM) < M <= Q38_D64_MAXM Q38_D64_ROUTER=1  MoE router logits (512 x
2560, fp32 out) for 8 < M <= Q38_D64_MAXM Q38_D64_SKINNY=1  BF16 low-latency GEMMs
(lm_head, shared-expert down, ...) when the CuTe skinny plans have no entry
Q38_D64_PLANS     json {"N:K": {"M": {block_n, block_k, split_k, num_warps,
num_stages}}}; missing M -> next larger
"""

import json
import os

import torch
import triton
import triton.language as tl

MAX_M = min(64, int(os.environ.get("Q38_D64_MAXM", "64")))
HC_ON = os.environ.get("Q38_D64_HC", "0") == "1"
ROUTER_ON = os.environ.get("Q38_D64_ROUTER", "0") == "1"
SKINNY_ON = os.environ.get("Q38_D64_SKINNY", "0") == "1"
_PDL = os.environ.get("Q38_D64_PDL", "1") == "1"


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
def _skinny_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    ws_ptr,
    cnt_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_wn,
    stride_ym,
    inv_hc,
    RANK,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
    EPI: tl.constexpr,
    PREFETCH: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_nc = tl.minimum(
        offs_n, N - 1
    )  # clamped rows: unmasked, vectorized weight loads
    k_span = K // SPLIT_K
    k_begin = pid_k * k_span
    if PREFETCH:
        # weights-first PDL prologue: this CTA's weight slice into L2 before waiting on
        # the producer of x
        LINES: tl.constexpr = 16
        for kb in range(0, k_span, 64 * LINES):
            offs_l = kb + tl.arange(0, LINES) * 64
            _l2_prefetch(
                w_ptr
                + offs_nc[:, None] * stride_wn
                + (k_begin + tl.minimum(offs_l, k_span - 64))[None, :]
            )
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kk in range(0, k_span, BLOCK_K):
        offs_k = k_begin + kk + tl.arange(0, BLOCK_K)
        w = tl.load(w_ptr + offs_nc[:, None] * stride_wn + offs_k[None, :])
        x = tl.load(
            x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        acc += tl.dot(x, tl.trans(w))
    if SPLIT_K > 1:
        tl.store(
            ws_ptr + (pid_k * BLOCK_M + offs_m[:, None]) * N + offs_nc[None, :], acc
        )
        old = tl.atomic_add(cnt_ptr + pid_n, 1, sem="acq_rel", scope="gpu")
        if old == SPLIT_K - 1:
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for sk in tl.static_range(SPLIT_K):
                acc += tl.load(
                    ws_ptr + (sk * BLOCK_M + offs_m[:, None]) * N + offs_nc[None, :],
                    cache_modifier=".cg",
                )
            tl.atomic_xchg(cnt_ptr + pid_n, 0)
            _epilogue(
                acc, y_ptr, offs_m, offs_n, mask_m, mask_n, stride_ym, inv_hc, RANK, EPI
            )
    else:
        _epilogue(
            acc, y_ptr, offs_m, offs_n, mask_m, mask_n, stride_ym, inv_hc, RANK, EPI
        )


@triton.jit
def _epilogue(
    acc,
    y_ptr,
    offs_m,
    offs_n,
    mask_m,
    mask_n,
    stride_ym,
    inv_hc,
    RANK,
    EPI: tl.constexpr,
):
    mask = mask_m[:, None] & mask_n[None, :]
    if EPI == 1:
        v = acc.to(tl.bfloat16).to(tl.float32)
        s = v * inv_hc
        act = (s * tl.sigmoid(s)).to(tl.bfloat16).to(tl.float32)
        v = tl.where((offs_n < RANK)[None, :], act, v)
        tl.store(
            y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :],
            v.to(y_ptr.dtype.element_ty),
            mask=mask,
        )
    else:
        tl.store(
            y_ptr + offs_m[:, None] * stride_ym + offs_n[None, :],
            acc.to(y_ptr.dtype.element_ty),
            mask=mask,
        )


_WS = {}
_PLANS = None
# fallbacks when the plan file has no entry: (block_n, block_k, split_k, warps, stages)
# per (N, K)
_DEFAULT = {
    (336, 10240): dict(block_n=16, block_k=256, split_k=8, num_warps=4, num_stages=4),
    (512, 2560): dict(block_n=32, block_k=128, split_k=10, num_warps=4, num_stages=4),
    (2560, 640): dict(block_n=32, block_k=128, split_k=2, num_warps=4, num_stages=4),
    (248320, 2560): dict(
        block_n=128, block_k=128, split_k=1, num_warps=4, num_stages=4
    ),
}


def _plans() -> dict:
    global _PLANS
    if _PLANS is None:
        path = os.environ.get("Q38_D64_PLANS")
        _PLANS = {}
        if path:
            with open(path) as plan_file:
                plans = json.load(plan_file)
            for nk, by_m in plans.items():
                n, k = (int(v) for v in nk.split(":"))
                _PLANS[(n, k)] = {int(m): cfg for m, cfg in by_m.items()}
    return _PLANS


def config_for(n: int, k: int, m: int) -> dict | None:
    by_m = _plans().get((n, k))
    if by_m:
        for mm in sorted(by_m):
            if mm >= m:
                return by_m[mm]
    return _DEFAULT.get((n, k))


def has_plan(n: int, k: int, m: int) -> bool:
    """Only the M that the plan file lists (tuned buckets where this kernel wins); no
    file -> the defaults.
    """
    p = _plans()
    if p:
        return m in p.get((n, k), {})
    return (n, k) in _DEFAULT


def gemm(
    x: torch.Tensor,
    w: torch.Tensor,
    out_dtype: torch.dtype | None = None,
    cfg: dict | None = None,
    epi: int = 0,
    rank: int = 0,
    inv_hc: float = 1.0,
    pdl: bool | None = None,
    prefetch: bool = False,
) -> torch.Tensor:
    M, K = x.shape
    N = w.shape[0]
    cfg = cfg or config_for(N, K, M)
    bn, bk, sk = cfg["block_n"], cfg["block_k"], cfg["split_k"]
    assert (
        1 <= M <= 64
        and K % (bk * sk) == 0
        and w.shape[1] == K
        and w.stride(1) == 1
        and x.stride(1) == 1
    )
    BM = max(16, triton.next_power_of_2(M))
    y = torch.empty((M, N), device=x.device, dtype=out_dtype or x.dtype)
    nt = triton.cdiv(N, bn)
    if sk > 1:
        key = (x.device, N, sk, bn, BM)
        if key not in _WS:
            _WS[key] = (
                torch.empty(sk * BM * N, device=x.device, dtype=torch.float32),
                torch.zeros(nt, device=x.device, dtype=torch.int32),
            )
        ws, cnt = _WS[key]
    else:
        ws = cnt = y
    pdl = _PDL if pdl is None else pdl
    _skinny_kernel[(nt, sk)](
        x,
        w,
        y,
        ws,
        cnt,
        M,
        N,
        K,
        x.stride(0),
        w.stride(0),
        y.stride(0),
        inv_hc,
        rank,
        BLOCK_M=BM,
        BLOCK_N=bn,
        BLOCK_K=bk,
        SPLIT_K=sk,
        EPI=epi,
        PREFETCH=bool(prefetch and pdl),
        launch_pdl=pdl,
        num_warps=cfg.get("num_warps", 4),
        num_stages=cfg.get("num_stages", 4),
    )
    return y


# ---- call-site helpers
# --------------------------------------------------------------------------
def hc_down_ok(x: torch.Tensor, w: torch.Tensor, lo: int) -> bool:
    return (
        HC_ON
        and lo < x.shape[0] <= MAX_M
        and x.dtype == w.dtype == torch.bfloat16
        and w.is_contiguous()
        and x.stride(1) == 1
        and has_plan(w.shape[0], w.shape[1], x.shape[0])
    )


def hc_down(x: torch.Tensor, w: torch.Tensor, rank: int, hc: int):
    """(SiLU(bf16(x @ w^T)[:, :rank] / hc), bf16(x @ w^T)[:, rank:rank + hc]) as slices
    of one [M, N] bf16 tensor.
    """
    y = gemm(x, w, epi=1, rank=rank, inv_hc=1.0 / hc, prefetch=True)
    return y[:, :rank], y[:, rank : rank + hc]


def router_ok(x: torch.Tensor, w: torch.Tensor) -> bool:
    return (
        ROUTER_ON
        and 8 < x.shape[0] <= MAX_M
        and x.dim() == 2
        and x.dtype == w.dtype == torch.bfloat16
        and w.is_contiguous()
        and x.stride(1) == 1
        and has_plan(w.shape[0], w.shape[1], x.shape[0])
    )


def router(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return gemm(x, w, out_dtype=torch.float32, prefetch=True)


def skinny_ok(x: torch.Tensor, w: torch.Tensor) -> bool:
    return (
        SKINNY_ON
        and x.dim() == 2
        and 1 <= x.shape[0] <= MAX_M
        and x.dtype == w.dtype == torch.bfloat16
        and w.dim() == 2
        and w.stride(1) == 1
        and x.stride(1) == 1
        and (w.shape[0], w.shape[1]) in _plans()
        and x.shape[0] in _plans()[(w.shape[0], w.shape[1])]
    )


def skinny(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    return gemm(x, w, cfg=_plans()[(w.shape[0], w.shape[1])][x.shape[0]])
