# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A one-launch TP all-reduce + residual add + RMSNorm for a few rows (ROCm).

AITER's ``allreduce_fusion_kernel_1stage`` (a start barrier, every rank reading
every peer's registered input, the norm, an end barrier) costs ~11-13 us for
the DSpark drafter's 8 x 7168 bf16 rows on MI355X. Here each rank pushes its
partial rows into every rank's peer memory as low-latency words (a bf16 pair
and the call's 32-bit epoch in one 64-bit store), then sums the TP ranks'
words for its rows once every word carries the epoch: no barrier, one
one-way trip.

Exactness: AITER's numerics, bitwise. The partials are summed in FP32 in rank
order 0 .. tp - 1 and rounded to bf16, the residual added in FP32 (rounded to
bf16 for the residual output), the sum of squares reduced in the same tree as
AITER's block reduce (8 values a thread, then the 32-lane and the 32-warp
butterflies), ``rsqrt(ss / H + eps)``, ``x * s * w`` rounded once.

One program a row; its 32-bit epoch is the row's own call count (a private
device word the program reads and bumps, no atomics): every rank runs the
same calls, so the ranks' row epochs agree. Peer memory: two parity halves
(the epoch's low bit) of ``[tp][MAX_ROWS * H / 2]`` words a rank. A rank writes a
word of epoch e over the word of epoch e - 2; every reader of e - 2 has
finished: it read it before writing its own e - 1 words, which this rank
waited for in call e - 1.

Also the plain all-reduce of such rows (AITER's two-stage custom all-reduce:
the same FP32 rank-order sum rounded once), e.g. layer 0's o_proj / down.

Enabled by VLLM_K31_BEAT_DRAFTAR (default 1) under
decode_backend=latency_specialized, for TP 8 bf16 rows of 7168 (at most 16).
"""

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

MAX_ROWS = 16
HIDDEN = 7168
SPIN_MAX = 1 << 22


@triton.jit
def _opaque0():
    """A zero the compiler cannot see through (an asm statement with side
    effects): a polling load at ``ptr + zero`` is re-issued every iteration.
    Triton's loads are not volatile in LLVM, so a plain poll loop is folded
    away (checked in the gfx950 ISA)."""
    return tl.inline_asm_elementwise(
        "v_mov_b32 $0, 0", "=v", [], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit
def _bf16_pair(u):
    return (u << 16).to(tl.float32, bitcast=True), (u & 0xFFFF0000).to(
        tl.float32, bitcast=True
    )


@triton.jit
def _pack_pair(lo, hi):
    a = lo.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
    b = hi.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
    return a | (b << 16)


@triton.jit
def _ll_ar_kernel(
    x_ptr,  # [n, H] bf16 partial
    res_ptr,  # [n, H] bf16 residual in (NORM)
    w_ptr,  # [H] bf16 (NORM)
    out_ptr,  # [n, H] bf16
    res_out_ptr,  # [n, H] bf16 (NORM)
    mbox_ptr,  # this rank's peer buffer (uint64 words)
    peers_ptr,  # [TP] int64 peer buffer addresses
    ep_ptr,  # [MAX_ROWS] int64 per-row call epochs (local, private to a row)
    eps,
    H: tl.constexpr,
    TP: tl.constexpr,
    ME: tl.constexpr,
    REGION: tl.constexpr,  # words a (parity, src) region
    HPP: tl.constexpr,  # H / 2 padded to a power of two
    NORM: tl.constexpr,
    SPIN: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    HP: tl.constexpr = H // 2
    # This row's own epoch: only this row's program of each call reads and
    # bumps it, and every rank runs the same calls, so the ranks agree.
    ep = tl.load(ep_ptr + row)
    par = ep & 1
    flag = (ep & 0xFFFFFFFF).to(tl.uint64)
    j = tl.arange(0, HPP)
    jm = j < HP
    xw = tl.load(
        x_ptr.to(tl.pointer_type(tl.uint32), bitcast=True) + row * HP + j, mask=jm
    )
    word = xw.to(tl.uint64) | (flag << 32)
    for q in tl.static_range(TP):
        dst = tl.load(peers_ptr + q).to(tl.pointer_type(tl.uint64))
        tl.store(
            dst + (par * TP + ME) * REGION + row * HP + j,
            word,
            mask=jm,
            cache_modifier=".wt",
        )
    # Every rank's words of the row, polled together until all carry the epoch.
    src = tl.arange(0, TP)[:, None]
    offs = mbox_ptr + (par * TP + src) * REGION + row * HP + j[None, :]
    m2 = jm[None, :] & (src >= 0)
    wv = tl.load(offs, mask=m2, other=0, cache_modifier=".cv")
    ok = tl.min(tl.min(tl.where(m2, ((wv >> 32) == flag).to(tl.int32), 1), 1), 0)
    n = 0
    while (ok == 0) & (n < SPIN):
        wv = tl.load(offs + _opaque0(), mask=m2, other=0, cache_modifier=".cv")
        ok = tl.min(tl.min(tl.where(m2, ((wv >> 32) == flag).to(tl.int32), 1), 1), 0)
        n += 1
    # FP32 sum in rank order 0 .. TP - 1 (AITER's).
    acc_lo = tl.zeros([HPP], tl.float32)
    acc_hi = tl.zeros([HPP], tl.float32)
    for s in tl.static_range(TP):
        d = (tl.sum(tl.where(src == s, wv, 0), 0) & 0xFFFFFFFF).to(tl.uint32)
        lo, hi = _bf16_pair(d)
        if s == 0:
            acc_lo = lo
            acc_hi = hi
        else:
            acc_lo = acc_lo + lo
            acc_hi = acc_hi + hi
    if not NORM:
        tl.store(
            out_ptr.to(tl.pointer_type(tl.uint32), bitcast=True) + row * HP + j,
            _pack_pair(acc_lo, acc_hi),
            mask=jm,
        )
    else:
        # The all-reduce rounded to bf16, the residual added in FP32.
        rw = tl.load(
            res_ptr.to(tl.pointer_type(tl.uint32), bitcast=True) + row * HP + j,
            mask=jm,
            other=0,
        )
        r_lo, r_hi = _bf16_pair(rw)
        x_lo = tl.where(jm, acc_lo.to(tl.bfloat16).to(tl.float32) + r_lo, 0.0)
        x_hi = tl.where(jm, acc_hi.to(tl.bfloat16).to(tl.float32) + r_hi, 0.0)
        tl.store(
            res_out_ptr.to(tl.pointer_type(tl.uint32), bitcast=True) + row * HP + j,
            _pack_pair(x_lo, x_hi),
            mask=jm,
        )
        # AITER's sum of squares: a thread's 8 elements in order, the 32-lane
        # butterfly, then the butterfly over the 32 warps (28 real, the padding
        # zero).
        T: tl.constexpr = HPP // 4
        sq = tl.reshape(tl.join(x_lo, x_hi), [T, 8])
        t = tl.zeros([T], tl.float32)
        for v in tl.static_range(8):
            e = tl.sum(tl.where(tl.arange(0, 8)[None, :] == v, sq, 0.0), 1)
            t = t + e * e
        WN: tl.constexpr = T // 32
        t = tl.reshape(t, [WN, 32])
        t = tl.sum(tl.reshape(t, [WN, 2, 16]), 1)
        t = tl.sum(tl.reshape(t, [WN, 2, 8]), 1)
        t = tl.sum(tl.reshape(t, [WN, 2, 4]), 1)
        t = tl.sum(tl.reshape(t, [WN, 2, 2]), 1)
        t = tl.reshape(tl.sum(tl.reshape(t, [WN, 2, 1]), 1), [WN])
        t = tl.sum(tl.reshape(t, [2, 16]), 0)
        t = tl.sum(tl.reshape(t, [2, 8]), 0)
        t = tl.sum(tl.reshape(t, [2, 4]), 0)
        t = tl.sum(tl.reshape(t, [2, 2]), 0)
        ss = tl.sum(tl.reshape(t, [2, 1]), 0)
        sc = tl.math.rsqrt(tl.div_rn(ss, float(H)) + eps)
        wv2 = tl.load(
            w_ptr.to(tl.pointer_type(tl.uint32), bitcast=True) + j, mask=jm, other=0
        )
        w_lo, w_hi = _bf16_pair(wv2)
        tl.store(
            out_ptr.to(tl.pointer_type(tl.uint32), bitcast=True) + row * HP + j,
            _pack_pair(x_lo * sc * w_lo, x_hi * sc * w_hi),
            mask=jm,
        )
    tl.store(ep_ptr + row, ep + 1)


class LLAllReduce:
    def __init__(self, device: torch.device, cpu_group, rank: int, tp: int):
        from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import (
            PeerBuffer,
        )

        self.tp, self.rank = tp, rank
        self.region = MAX_ROWS * HIDDEN // 2
        nbytes = 2 * tp * self.region * 8
        self.peers = PeerBuffer(nbytes, cpu_group, rank, tp, device)
        self.peers.bytes.zero_()
        self.mbox = self.peers.bytes.view(torch.uint64)
        self.ep = torch.ones(MAX_ROWS, dtype=torch.int64, device=device)
        torch.accelerator.synchronize()
        torch.distributed.barrier(group=cpu_group)

    def eligible(self, x, residual, weight, gemma_norm) -> bool:
        return (
            not gemma_norm
            and x.dim() == 2
            and x.shape[1] == HIDDEN
            and 0 < x.shape[0] <= MAX_ROWS
            and x.dtype == torch.bfloat16
            and residual.dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and residual.shape == x.shape
            and x.is_contiguous()
            and residual.is_contiguous()
            and weight.is_contiguous()
        )

    def _launch(self, x, residual, weight, out, res_out, eps, norm):
        _ll_ar_kernel[(x.shape[0],)](
            x,
            residual,
            weight,
            out,
            res_out,
            self.mbox,
            self.peers.addresses,
            self.ep,
            eps,
            H=HIDDEN,
            TP=self.tp,
            ME=self.rank,
            REGION=self.region,
            HPP=4096,
            NORM=norm,
            SPIN=SPIN_MAX,
            num_warps=16,
        )

    def __call__(self, x, residual, weight, eps):
        out = torch.empty_like(x)
        res_out = torch.empty_like(residual)
        self._launch(x, residual, weight, out, res_out, eps, True)
        return out, res_out

    def eligible_plain(self, x) -> bool:
        return (
            x.dim() == 2
            and x.shape[1] == HIDDEN
            and 0 < x.shape[0] <= MAX_ROWS
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
        )

    def all_reduce(self, x):
        """AITER's (two-stage) custom all-reduce of a few rows: the FP32 sum
        in rank order rounded once, bitwise."""
        out = torch.empty_like(x)
        self._launch(x, x, x, out, out, 0.0, False)
        return out


@triton.jit
def _ll_ag_kernel(
    x_ptr,  # [R, W] int32 words, this rank's slice (flattened N = R * W)
    out_ptr,  # [R, TP * W] int32
    mbox_ptr,  # this rank's peer buffer (uint64 words)
    peers_ptr,  # [TP] int64 peer buffer addresses
    ep_ptr,  # [MAX_PROGS] int64 per-program call epochs (local, private)
    N,
    W,
    TP: tl.constexpr,
    ME: tl.constexpr,
    REGION: tl.constexpr,  # words a (parity, src) region
    CH: tl.constexpr,  # words a program
    SPIN: tl.constexpr,
):
    p = tl.program_id(0)
    ep = tl.load(ep_ptr + p)
    par = ep & 1
    flag = (ep & 0xFFFFFFFF).to(tl.uint64)
    k = p * CH + tl.arange(0, CH)
    km = k < N
    xw = tl.load(x_ptr.to(tl.pointer_type(tl.uint32), bitcast=True) + k, mask=km)
    word = xw.to(tl.uint64) | (flag << 32)
    for q in tl.static_range(TP):
        dst = tl.load(peers_ptr + q).to(tl.pointer_type(tl.uint64))
        tl.store(
            dst + (par * TP + ME) * REGION + k, word, mask=km, cache_modifier=".wt"
        )
    src = tl.arange(0, TP)[:, None]
    offs = mbox_ptr + (par * TP + src) * REGION + k[None, :]
    m2 = km[None, :] & (src >= 0)
    wv = tl.load(offs, mask=m2, other=0, cache_modifier=".cv")
    ok = tl.min(tl.min(tl.where(m2, ((wv >> 32) == flag).to(tl.int32), 1), 1), 0)
    n = 0
    while (ok == 0) & (n < SPIN):
        wv = tl.load(offs + _opaque0(), mask=m2, other=0, cache_modifier=".cv")
        ok = tl.min(tl.min(tl.where(m2, ((wv >> 32) == flag).to(tl.int32), 1), 1), 0)
        n += 1
    r = (k // W).to(tl.int64)
    col = k % W
    dsto = (
        out_ptr.to(tl.pointer_type(tl.uint32), bitcast=True)
        + r[None, :] * (TP * W)
        + src * W
        + col[None, :]
    )
    tl.store(dsto, (wv & 0xFFFFFFFF).to(tl.uint32), mask=m2)
    tl.store(ep_ptr + p, ep + 1)


AG_CH = 1024
AG_MAX_PROGS = 128


class LLAllGather:
    """The last-dim TP all-gather of a few 32-bit words a rank (at most
    AG_CH * AG_MAX_PROGS = 128 Ki words) as one low-latency launch: each rank
    pushes its words tagged with the call's epoch into every rank's peer
    memory and copies every rank's words out once all carry the epoch. Data
    movement only (bitwise). Epochs a program slot, as ``LLAllReduce``'s rows."""

    def __init__(self, device: torch.device, cpu_group, rank: int, tp: int):
        from vllm.models.kimi_k3.amd.specialized_decode.runtime.peer import (
            PeerBuffer,
        )

        self.tp, self.rank = tp, rank
        self.context_tiles: LLAllGather | None = None
        self.region = AG_CH * AG_MAX_PROGS
        self.peers = PeerBuffer(2 * tp * self.region * 8, cpu_group, rank, tp, device)
        self.peers.bytes.zero_()
        self.mbox = self.peers.bytes.view(torch.uint64)
        self.ep = torch.ones(AG_MAX_PROGS, dtype=torch.int64, device=device)
        torch.accelerator.synchronize()
        torch.distributed.barrier(group=cpu_group)

    def gather_last(self, x: torch.Tensor) -> torch.Tensor | None:
        """``x`` [..., C] -> [..., tp * C] (rank order), or None when it does
        not take it (a decision on the shape and dtype only: every rank makes
        the same one)."""
        # Either rank may fall back locally. Keep the same physical
        # packet layout when the side path needs a staging buffer.
        if (
            self.context_tiles is not None
            and x.shape == (8, 896)
            and x.dtype == torch.bfloat16
        ):
            from vllm.models.kimi_k3.amd.specialized_decode.levers import (
                context_publish,
            )

            return context_publish.stage(self.context_tiles, x)
        row_bytes = x.shape[-1] * x.element_size()
        if x.numel() == 0 or row_bytes % 4:
            return None
        rows = x.numel() // x.shape[-1]
        w = row_bytes // 4
        if rows * w > AG_CH * AG_MAX_PROGS:
            return None
        if not x.is_contiguous():
            x = x.contiguous()
        if x.data_ptr() % 4:
            x = x.clone()
        out = torch.empty(rows, self.tp * w, dtype=torch.int32, device=x.device)
        n = rows * w
        _ll_ag_kernel[(triton.cdiv(n, AG_CH),)](
            x,
            out,
            self.mbox,
            self.peers.addresses,
            self.ep,
            n,
            w,
            TP=self.tp,
            ME=self.rank,
            REGION=self.region,
            CH=AG_CH,
            SPIN=SPIN_MAX,
            num_warps=8,
        )
        return out.view(x.dtype).view(*x.shape[:-1], -1)


_AG: LLAllGather | None = None


def setup_ag(device: torch.device) -> None:
    """Collective over the TP group (every rank, same point, not capturing)."""
    global _AG
    if _AG is None:
        from vllm.distributed import get_tp_group

        tp = get_tp_group()
        _AG = LLAllGather(device, tp.cpu_group, tp.rank_in_group, tp.world_size)
        logger.info("Low-latency all-gather ready (tp %d)", _AG.tp)


def get_ag() -> LLAllGather | None:
    return _AG


_SIDE_AG: LLAllGather | None = None


def setup_side_ag(device: torch.device) -> None:
    """A second all-gather (own peer memory and epochs) for a side stream:
    one instance must never run on two streams at once. Collective."""
    global _SIDE_AG
    if _SIDE_AG is None:
        from vllm.distributed import get_tp_group

        tp = get_tp_group()
        side = LLAllGather(device, tp.cpu_group, tp.rank_in_group, tp.world_size)
        if tp.world_size == 8:
            from vllm.models.kimi_k3.amd.specialized_decode.levers import (
                context_publish,
            )

            context_publish.configure(side, device, tp.cpu_group)
        _SIDE_AG = side


def get_side_ag() -> LLAllGather | None:
    return _SIDE_AG


_STATE: LLAllReduce | None = None


def setup(device: torch.device) -> None:
    """Collective over the TP group (every rank, same point, not capturing)."""
    global _STATE
    if _STATE is None:
        from vllm.distributed import get_tp_group

        tp = get_tp_group()
        _STATE = LLAllReduce(device, tp.cpu_group, tp.rank_in_group, tp.world_size)
        logger.info("Low-latency fused all-reduce + RMSNorm ready (tp %d)", _STATE.tp)


def get() -> LLAllReduce | None:
    return _STATE
