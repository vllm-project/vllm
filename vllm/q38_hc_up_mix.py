"""Q38 P13: fused HC up-projection + gated stream mix for decode-size M (Triton, PDL).

Replaces  gate = lowrank @ W_up^T  (cuBLAS, [M, HC*D])  ->  hc_gate_mix(xn, gate)
with one kernel: out[m, d] = (1/HC) * sum_i sigmoid(bf16(lowrank[m] . W_up[i*D + d]))
* xn[m, i*D + d] The gate is rounded to bf16 before the sigmoid (the
materialized-gate boundary of the unfused path). Each CTA owns BLOCK_D columns d,
i.e. the HC*BLOCK_D weight rows {i*D + d}. Before griddepcontrol.wait it issues L2
prefetches for its whole weight slice (independent of the producer); lowrank / xn are
read after the wait.
"""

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
def _hc_up_mix_kernel(
    lr_ptr,
    w_ptr,
    xn_ptr,
    y_ptr,
    M,
    stride_lr,
    stride_xn,
    stride_y,
    D: tl.constexpr,
    R: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    PREFETCH: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    pid = tl.program_id(0)
    ROWS: tl.constexpr = HC * BLOCK_D
    rows = (
        tl.arange(0, HC)[:, None] * D + pid * BLOCK_D + tl.arange(0, BLOCK_D)[None, :]
    ).reshape(ROWS)
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    if PREFETCH:
        # one prefetch per 128 B line of the CTA's [ROWS, R] bf16 slice
        LPR: tl.constexpr = (R * 2) // 128
        lj = tl.minimum(
            tl.arange(0, triton.next_power_of_2(LPR)), LPR - 1
        )  # extra lanes re-prefetch the last line
        _l2_prefetch(w_ptr + rows[:, None] * R + lj[None, :] * 64)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    acc = tl.zeros((BLOCK_M, ROWS), dtype=tl.float32)
    for r0 in range(0, R, BLOCK_R):
        offs_r = r0 + tl.arange(0, BLOCK_R)
        x = tl.load(
            lr_ptr + offs_m[:, None] * stride_lr + offs_r[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        w = tl.load(w_ptr + rows[:, None] * R + offs_r[None, :])
        acc += tl.dot(x, tl.trans(w))
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    g = tl.sigmoid(acc.to(tl.bfloat16).to(tl.float32))  # [BLOCK_M, HC*BLOCK_D]
    xn = tl.load(
        xn_ptr + offs_m[:, None] * stride_xn + rows[None, :],
        mask=mask_m[:, None],
        other=0.0,
    )
    prod = (g * xn.to(tl.float32)).reshape(BLOCK_M, HC, BLOCK_D)
    out = tl.sum(prod, axis=1) / HC
    offs_d = pid * BLOCK_D + tl.arange(0, BLOCK_D)
    tl.store(
        y_ptr + offs_m[:, None] * stride_y + offs_d[None, :],
        out.to(y_ptr.dtype.element_ty),
        mask=mask_m[:, None],
    )


def hc_up_mix(
    lowrank: torch.Tensor,
    w_up: torch.Tensor,
    xn: torch.Tensor,
    hc: int,
    block_d: int = 16,
    block_r: int = 64,
    num_warps: int = 4,
    prefetch: bool = True,
    pdl: bool = True,
) -> torch.Tensor:
    M, R = lowrank.shape
    HD, R2 = w_up.shape
    assert (
        R2 == R
        and HD % hc == 0
        and xn.shape == (M, HD)
        and M <= 64
        and R % block_r == 0
    )
    assert (
        lowrank.stride(1) == 1
        and xn.stride(1) == 1
        and w_up.is_contiguous()
        and (R * 2) % 128 == 0
    )
    D = HD // hc
    assert D % block_d == 0
    y = torch.empty((M, D), device=xn.device, dtype=xn.dtype)
    _hc_up_mix_kernel[(D // block_d,)](
        lowrank,
        w_up,
        xn,
        y,
        M,
        lowrank.stride(0),
        xn.stride(0),
        y.stride(0),
        D=D,
        R=R,
        HC=hc,
        BLOCK_M=max(16, triton.next_power_of_2(M)),
        BLOCK_D=block_d,
        BLOCK_R=block_r,
        PREFETCH=prefetch,
        launch_pdl=pdl,
        num_warps=num_warps,
    )
    return y


_UP_PLANS = None


def plan_for(m: int) -> dict:
    """r21 dense: per-M launch config (block_d / block_r / num_warps) from
    Q38_HC_UPMIX_PLANS ({"M": {...}}; a missing M takes the next larger entry), else
    {} = the round-19 defaults.
    """
    global _UP_PLANS
    if _UP_PLANS is None:
        import json
        import os

        path = os.environ.get("Q38_HC_UPMIX_PLANS")
        if path:
            with open(path) as plan_file:
                _UP_PLANS = {int(k): v for k, v in json.load(plan_file).items()}
        else:
            _UP_PLANS = {}
    for mm in sorted(_UP_PLANS):
        if mm >= m:
            return _UP_PLANS[mm]
    return {}
