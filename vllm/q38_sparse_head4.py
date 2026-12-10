# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFlash2 candidate scoring with a calibrated sparse NVFP4 vocabulary head.

The calibration file supplies two rank-r projections and static token IDs.
For each group of remaining tokens, choose a dynamic candidate using the
maximum low-rank score over up to 64 queries. Score this set together with
the static tokens using NVFP4 weights and BF16 activations, then return the
top candidates and FP32 scores to the DFlash2 selector.
"""

import os

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _e2m1_bf16(n):
    """4-bit E2M1 codes (int32, sign in bit 3) -> BF16 values."""
    s = n >> 3
    e = (n >> 1) & 3
    mb = n & 1
    bits = tl.where(
        e > 0, ((e + 126) << 7) | (mb << 6), tl.where(mb == 1, 126 << 7, 0)
    ) | (s << 15)
    return bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)


# Use a two-stage top-k with ties resolved to the lowest column.
_Q38_DTOPK = os.environ.get("Q38_DTOPK", "0") == "1"


@triton.jit
def _dtopk_stage1(
    v_ptr, ov_ptr, oi_ptr, n, stride_v, NB, K: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    blk = tl.program_id(1)
    cols = blk * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(v_ptr + row * stride_v + cols, mask=cols < n, other=float("-inf"))
    base = (row * NB + blk) * K
    for j in tl.static_range(K):
        mx = tl.max(x, 0)
        am = tl.min(tl.where(x == mx, cols, 2147483647), 0)
        tl.store(ov_ptr + base + j, mx)
        tl.store(oi_ptr + base + j, am)
        x = tl.where(cols == am, float("-inf"), x)


@triton.jit
def _dtopk_stage2(
    iv_ptr, ii_ptr, ids_ptr, ov_ptr, oid_ptr, NC, K: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    m = c < NC
    x = tl.load(iv_ptr + row * NC + c, mask=m, other=float("-inf"))
    col = tl.load(ii_ptr + row * NC + c, mask=m, other=2147483647)
    for j in tl.static_range(K):
        mx = tl.max(x, 0)
        am = tl.min(tl.where(x == mx, col, 2147483647), 0)
        tl.store(ov_ptr + row * K + j, mx)
        tl.store(oid_ptr + row * K + j, tl.load(ids_ptr + am).to(tl.int64))
        x = tl.where(col == am, float("-inf"), x)


def dtopk(
    vals: torch.Tensor, cat_ids: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return global token IDs and FP32 logits for the top k columns per row."""
    M, n = vals.shape
    BLOCK = 2048
    nb = triton.cdiv(n, BLOCK)
    sv = torch.empty((M, nb * k), dtype=torch.float32, device=vals.device)
    si = torch.empty((M, nb * k), dtype=torch.int32, device=vals.device)
    _dtopk_stage1[(M, nb)](
        vals, sv, si, n, vals.stride(0), nb, K=k, BLOCK=BLOCK, num_warps=8
    )
    ov = torch.empty((M, k), dtype=torch.float32, device=vals.device)
    oi = torch.empty((M, k), dtype=torch.int64, device=vals.device)
    _dtopk_stage2[(M,)](
        sv,
        si,
        cat_ids,
        ov,
        oi,
        nb * k,
        K=k,
        BLOCK=triton.next_power_of_2(nb * k),
        num_warps=4,
    )
    return oi, ov


@triton.jit
def _sph4_score_kernel(
    z_ptr,
    u_ptr,
    us_ptr,
    win_ptr,
    M,
    n,
    stride_z,
    R: tl.constexpr,
    G: tl.constexpr,
    GS: tl.constexpr,
    M_PAD: tl.constexpr,
):
    pid = tl.program_id(0)
    mm = tl.arange(0, M_PAD)
    live_m = mm < M
    r = tl.arange(0, R)
    zt = tl.load(
        z_ptr + mm[None, :] * stride_z + r[:, None], mask=live_m[None, :], other=0.0
    )  # [R, M_PAD]
    rows = pid * GS * G + tl.arange(0, GS * G)
    live = rows < n
    u = tl.load(
        u_ptr + rows[:, None].to(tl.int64) * R + r[None, :], mask=live[:, None], other=0
    )
    s = tl.dot(u.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16), zt)  # [GS*G, M_PAD]
    s = s * tl.load(us_ptr + rows, mask=live, other=0.0)[:, None]
    s = tl.where(live[:, None] & live_m[None, :], s, -float("inf"))
    best = tl.argmax(tl.reshape(tl.max(s, axis=1), (GS, G)), axis=1).to(tl.int32)
    g = pid * GS + tl.arange(0, GS)
    tl.store(win_ptr + g, g * G + best, mask=g * G < n)


@triton.jit
def _sph4_logits_kernel(
    q_ptr,
    s_ptr,
    idx_ptr,
    ids_ptr,
    h_ptr,
    vals_ptr,
    cat_ids_ptr,
    M,
    n,
    col0,
    g_inv_ptr,
    stride_h,
    stride_vals,
    H: tl.constexpr,
    SB: tl.constexpr,
    M_PAD: tl.constexpr,
    BLOCK_D: tl.constexpr,
    INDIRECT: tl.constexpr,
):
    pid = tl.program_id(0)
    i = pid * SB + tl.arange(0, SB)
    live = i < n
    rows = tl.load(idx_ptr + i, mask=live, other=0) if INDIRECT else i
    rows = rows.to(tl.int64)
    mm = tl.arange(0, M_PAD)
    live_m = mm < M
    acc = tl.zeros((SB, M_PAD), dtype=tl.float32)
    for d0 in range(0, H, BLOCK_D):
        jj = d0 // 2 + tl.arange(0, BLOCK_D // 2)
        pk = tl.load(
            q_ptr + rows[:, None] * (H // 2) + jj[None, :], mask=live[:, None], other=0
        ).to(tl.int32)
        w = tl.reshape(
            tl.join(_e2m1_bf16(pk & 15), _e2m1_bf16(pk >> 4)), (SB, BLOCK_D)
        )  # element 2j: low nibble
        kk = d0 // 16 + tl.arange(0, BLOCK_D // 16)
        sc = tl.load(
            s_ptr + rows[:, None] * (H // 16) + kk[None, :], mask=live[:, None], other=0
        )
        sc = sc.to(tl.float8e4nv, bitcast=True).to(tl.bfloat16)  # [SB, BD/16]
        w = tl.reshape(
            tl.reshape(w, (SB, BLOCK_D // 16, 16)) * sc[:, :, None], (SB, BLOCK_D)
        )
        dd = d0 + tl.arange(0, BLOCK_D)
        ht = tl.load(
            h_ptr + mm[None, :] * stride_h + dd[:, None],
            mask=live_m[None, :],
            other=0.0,
        )  # [BD, M_PAD]
        acc = tl.dot(w, ht, acc=acc)
    acc = acc * tl.load(g_inv_ptr)
    tl.store(
        vals_ptr + mm[None, :] * stride_vals + col0 + i[:, None],
        acc,
        mask=live[:, None] & live_m[None, :],
    )
    if INDIRECT:
        tl.store(
            cat_ids_ptr + col0 + i,
            tl.load(ids_ptr + rows, mask=live, other=0).to(tl.int64),
            mask=live,
        )


_E2M1_STEPS = (
    0.25,
    0.75,
    1.25,
    1.75,
    2.5,
    3.5,
    5.0,
)  # round-to-nearest-even boundaries of the E2M1 grid


def nvfp4_quantize(
    w: torch.Tensor, g_inv: torch.Tensor | float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack E2M1 pairs low nibble first and return one E4M3 scale per 16 weights.
    Dequantization multiplies E2M1 by the block scale and the global scale.
    """
    n, hid = w.shape
    x = w.float().view(n, hid // 16, 16)
    s = (x.abs().amax(dim=-1) / (6.0 * g_inv)).clamp(max=448.0).to(torch.float8_e4m3fn)
    sf = s.float() * g_inv
    y = x / torch.where(sf > 0, sf, torch.ones_like(sf))[..., None]
    a = y.abs()
    code = torch.zeros_like(a, dtype=torch.int32)
    for k, b in enumerate(_E2M1_STEPS):
        code += (a >= b).int() if k % 2 else (a > b).int()  # ties go to the even code
    nib = (code | ((y < 0).int() << 3)).view(n, hid // 2, 2)
    q = (nib[..., 0] | (nib[..., 1] << 4)).to(torch.uint8)
    return q.contiguous(), s.view(torch.uint8).contiguous()


class SparseNvfp4Head:
    """Calibrated static and dynamic NVFP4 rows for a shared BF16 lm_head."""

    def __init__(
        self, weight: torch.Tensor, factors: str, group: int = 32, max_rows: int = 512
    ):
        assert weight.dtype == torch.bfloat16 and weight.dim() == 2
        self.vocab, self.hidden = weight.shape
        assert self.hidden % 128 == 0 and group in (16, 32, 64)
        dev = weight.device
        from vllm.q38_sph_factors import load_sph4_factors

        f = load_sph4_factors(factors, self.hidden, self.vocab)
        self.meta = f.get("meta", {})
        with torch.no_grad():
            self._projection = f["P"].to(dev).float()
            self.vp = f["V"].to(dev).to(torch.bfloat16).contiguous()
            self.rank = self._projection.shape[1]
            st = f["static"].to(dev).long().sort().values
            is_st = torch.zeros(self.vocab, dtype=torch.bool, device=dev)
            is_st[st] = True
            ns = (~is_st).nonzero().squeeze(1)
            self.n_static, self.n_ns = st.numel(), ns.numel()
            self.st_ids, self.ns_ids = st.to(torch.int32), ns.to(torch.int32)
            self.g_inv = torch.empty((), device=dev, dtype=torch.float32)
            self.st_q = torch.empty(
                self.n_static, self.hidden // 2, dtype=torch.uint8, device=dev
            )
            self.st_s = torch.empty(
                self.n_static, self.hidden // 16, dtype=torch.uint8, device=dev
            )
            self.ns_q = torch.empty(
                self.n_ns, self.hidden // 2, dtype=torch.uint8, device=dev
            )
            self.ns_s = torch.empty(
                self.n_ns, self.hidden // 16, dtype=torch.uint8, device=dev
            )
            self.u = torch.empty(self.n_ns, self.rank, dtype=torch.uint8, device=dev)
            self.us = torch.empty(self.n_ns, dtype=torch.float32, device=dev)
            self.refresh_weights(weight)
        self.group, self.gs = group, max(1, 128 // group)
        self.n_dyn = triton.cdiv(self.n_ns, group)
        self.max_rows = max_rows
        self.win = torch.zeros(
            triton.cdiv(self.n_dyn, self.gs) * self.gs, dtype=torch.int32, device=dev
        )
        self.vals = torch.empty(
            max_rows, self.n_static + self.n_dyn, dtype=torch.float32, device=dev
        )
        self.cat_ids = torch.zeros(
            self.n_static + self.n_dyn, dtype=torch.int64, device=dev
        )
        self.cat_ids[: self.n_static] = st
        self.mbytes = (
            self.u.numel()
            + self.us.numel() * 4
            + self.st_q.numel()
            + self.st_s.numel()
            + self.n_dyn * (self.hidden // 2 + self.hidden // 16)
        ) / 1e6

    @torch.no_grad()
    def refresh_weights(self, weight: torch.Tensor) -> None:
        """Refresh the packed rows and low-rank scores in captured graph storage."""
        if weight.shape != (self.vocab, self.hidden) or weight.dtype != torch.bfloat16:
            raise ValueError("SPH4 reload requires the original BF16 head shape.")
        maxima = [rows.abs().max().float() for rows in weight.split(32768)]
        self.g_inv.copy_((torch.stack(maxima).max() / (448.0 * 6.0)).clamp_min(1e-30))
        for ids, q, s, score in (
            (self.st_ids, self.st_q, self.st_s, False),
            (self.ns_ids, self.ns_q, self.ns_s, True),
        ):
            for start in range(0, ids.numel(), 16384):
                rows = slice(start, start + 16384)
                selected = weight[ids[rows].long()]
                q[rows], s[rows] = nvfp4_quantize(selected, self.g_inv)
                if score:
                    proj = selected.float() @ self._projection
                    scales = (proj.abs().amax(dim=1) / 448.0).clamp_min(1e-30)
                    self.u[rows] = (
                        (proj / scales[:, None])
                        .to(torch.float8_e4m3fn)
                        .view(torch.uint8)
                    )
                    self.us[rows] = scales

    def top_k(self, hidden: torch.Tensor, k: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the top k token IDs and FP32 NVFP4 logits for each query."""
        M = hidden.shape[0]
        if not 1 <= k <= self.n_static + self.n_dyn:
            raise ValueError("Requested top-k exceeds the SPH4 candidate count.")
        if M == 0:
            return (
                hidden.new_empty((0, k), dtype=torch.int64),
                hidden.new_empty((0, k), dtype=torch.float32),
            )
        if M > 64:
            parts = [self.top_k(hidden[i : i + 64], k) for i in range(0, M, 64)]
            return torch.cat([t for t, _ in parts]), torch.cat([v for _, v in parts])
        m_pad = max(16, triton.next_power_of_2(M))
        h = hidden.to(torch.bfloat16).contiguous()
        z = (h @ self.vp).contiguous()  # [M, r]
        vals = self.vals[:M]
        _sph4_score_kernel[(triton.cdiv(self.n_dyn, self.gs),)](
            z,
            self.u,
            self.us,
            self.win,
            M,
            self.n_ns,
            z.stride(0),
            R=self.rank,
            G=self.group,
            GS=self.gs,
            M_PAD=m_pad,
            num_warps=4,
        )
        _sph4_logits_kernel[(triton.cdiv(self.n_static, 64),)](
            self.st_q,
            self.st_s,
            self.st_ids,
            self.st_ids,
            h,
            vals,
            self.cat_ids,
            M,
            self.n_static,
            0,
            self.g_inv,
            h.stride(0),
            vals.stride(0),
            H=self.hidden,
            SB=64,
            M_PAD=m_pad,
            BLOCK_D=128,
            INDIRECT=False,
            num_warps=4,
        )
        _sph4_logits_kernel[(triton.cdiv(self.n_dyn, 64),)](
            self.ns_q,
            self.ns_s,
            self.win,
            self.ns_ids,
            h,
            vals,
            self.cat_ids,
            M,
            self.n_dyn,
            self.n_static,
            self.g_inv,
            h.stride(0),
            vals.stride(0),
            H=self.hidden,
            SB=64,
            M_PAD=m_pad,
            BLOCK_D=128,
            INDIRECT=True,
            num_warps=4,
        )
        if _Q38_DTOPK:
            return dtopk(vals, self.cat_ids, k)
        top = vals.topk(k, dim=1)
        return self.cat_ids[top.indices], top.values
