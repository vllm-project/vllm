# SPDX-License-Identifier: Apache-2.0
"""IDX-RS (PF-IDX2): row-split DSA indexer offload across DP ranks for deep prefill rows.

In a DEP prefill pool the DP ranks step in lockstep (the MoE exchange). A rank whose step holds a deep request
(context pairs sum n (c + n / 2) far above the pool's mean) runs a longer fused indexer (FP8 logits + top-k) in every
DSA layer while the others wait at the next MoE barrier. IDX-RS moves query ROWS of that request's deepest tokens to
under-loaded ranks of the same DP group:

- per step (host): each rank adds a descriptor to the existing DP sync all-reduce (`DESC_ROWS` int32 rows of
  `sync_cudagraph_and_dp_padding`'s tensor): its vote, whether it runs a real batch, its step pairs (>> 10) and its
  deepest prefill request (batch index, scheduled rows n, computed tokens c). Every rank derives the same plan
  (`make_plan`): a water level over pairs, <= `max_donors` donors, and contiguous row ranges at the deep end of each
  donor request, split across helpers by their deficit.
- per DSA layer (`sparse_attn_indexer`, eager under PIECEWISE): phase A before the prefill chunk loop: each donor
  gathers its request's FP8 keys + fp32 key scales and broadcasts them on the DP group (every rank joins, dummy-batch
  ranks into scratch), then batched P2P of the donated rows' q / weights / visible-key ends to their helpers. Each
  rank scores its own rows (the donor skips the donated ones). Helpers then score the donated rows against the
  broadcast keys with the same fused op, and phase B sends the [m, top-k] int32 indices back into the donor's top-k
  buffer rows. The op's indices are relative to the row's first key, so they need no translation.

Row split needs no cross-rank top-k merge: a donated row's whole key range is scored on one rank, by the same
kernel on the same inputs, so its set equals the local one up to the fused kernel's tie order (Q2).

Enable: VLLM_K31_IDX_RS=1|2[:max_donors[:min_rows[:min_keys]]] (2: dummy-batch ranks help too) (read through vllm.k31_toggles each step; every rank
votes and the plan runs only when all vote 1). Requires the fused FP8 prefill top-k path, no DCP / PCP, and
VLLM_K31_DP_SPLIT_CG off (a dummy rank must reach the indexer op eagerly to join the broadcasts).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import torch

DESC_ROWS = 11  # vote, present, pairs >> 10, top batch idx, top n, top c, prefill rows, max_donors, min_rows,
# min_gain (M pair-eq), dx (IDX-DX device exchange vote). Every plan parameter rides the all-reduce, so ranks that
# read a toggle change at different steps still derive the same plan (a mismatch would desynchronise the exchange).
# Per-row fixed cost of the fused prefill top-k in pair-equivalents (K1 bench fit at 8192 rows: ~92 ns/row vs
# 2.5 ms per G pairs). Plans balance cost = pairs + ROW_EQ x rows.
ROW_EQ = int(os.environ.get("VLLM_K31_IDX_RS_ROW_EQ", "37000"))
_ENV = "VLLM_K31_IDX_RS"


def _setting() -> str:
    v = os.environ.get(_ENV, "0")
    try:
        from vllm import k31_toggles

        v = k31_toggles.get(_ENV, v)
    except Exception:  # noqa: BLE001
        pass
    return v


def _params() -> tuple[bool, int, int, int]:
    v = _setting().split(":")
    on = v[0] in ("1", "2")
    max_donors = int(v[1]) if len(v) > 1 and v[1] else 4
    min_rows = int(v[2]) if len(v) > 2 and v[2] else 128
    min_keys = int(v[3]) if len(v) > 3 and v[3] else 65536
    return on, max_donors, min_rows, min_keys


# A step donates only when the deepest rank's excess over the water level is worth >= this many pair-equivalents
# per layer (K1 host-ahead: the exchange costs ~0.12 ms of GPU time per DSA layer; 0.15 G ~ 0.4 ms at 2.5 ms per G).
MIN_GAIN = float(os.environ.get("VLLM_K31_IDX_RS_MIN_GAIN", "1.5e8"))


def _dx_vote() -> int:
    """IDX-DEV: 1 = the device-side exchange (k31_idx_dx.py), 0 = v1.6's NCCL broadcast + P2P."""
    v = os.environ.get("VLLM_K31_IDX_RS_DX", "1")
    try:
        from vllm import k31_toggles

        v = k31_toggles.get("VLLM_K31_IDX_RS_DX", v)
    except Exception:  # noqa: BLE001
        pass
    return int(v not in ("0", ""))


# (max keys per request, max rows per step) for the IDX-DX slabs; the model runner sets them once.
SIZES: tuple[int, int] | None = None
DX = None  # the k31_idx_dx.DX of this process's DP group (created collectively by prealloc at startup, else by set_plan)
_SEQ = [0]


def _min_gain() -> float:
    try:
        from vllm import k31_toggles

        return float(k31_toggles.get("VLLM_K31_IDX_RS_MIN_GAIN", str(MIN_GAIN)))
    except Exception:  # noqa: BLE001
        return MIN_GAIN


ENV_SET = os.environ.get(_ENV, "0") != "0" or bool(os.environ.get("K31_TOGGLE_FILE"))


@dataclass
class Donation:
    donor: int  # DP rank
    batch_idx: int  # request index in the donor's batch order
    n: int  # scheduled rows of the request
    c: int  # computed tokens before this step (keys = c + n)
    # (helper rank, t0, t1): rows [t0, t1) of the request (0 = its first scheduled token)
    parts: list[tuple[int, int, int]] = field(default_factory=list)

    @property
    def keys(self) -> int:
        return self.c + self.n

    @property
    def t_first(self) -> int:
        return min(p[1] for p in self.parts)


@dataclass
class Plan:
    rank: int
    donations: list[Donation]
    # filled by the donor's indexer metadata lookup (per step, host ints)
    donor_token_start: int = -1  # batch token index of this rank's donor request's first scheduled token
    # donor, per step: {t0: ends int32 [m]} (identical for every DSA layer), the request's chunk and its index there
    ends_cache: dict | None = None
    dx: bool = False  # IDX-DX device exchange (agreed: every rank voted 1)
    seq: int = 0  # plan sequence number (agreed: every rank counts the same plans)
    calls: int = 0  # DSA layers run under this plan so far (the epoch's low bits)

    def next_epoch(self) -> int:
        self.calls += 1
        assert self.calls < 64
        return self.seq * 64 + self.calls

    def my_donation(self) -> Donation | None:
        for d in self.donations:
            if d.donor == self.rank:
                return d
        return None

    def my_parts(self) -> list[tuple[Donation, int, int]]:
        out = []
        for d in self.donations:
            for h, t0, t1 in d.parts:
                if h == self.rank:
                    out.append((d, t0, t1))
        return out


PLAN: Plan | None = None
STATS = {"steps": 0, "planned": 0, "rows": 0}


def descriptor(batch_req_state, dummy: bool) -> np.ndarray:
    """This rank's DESC_ROWS int32 column for the DP sync tensor."""
    on, max_donors, min_rows, min_keys = _params()
    col = np.zeros(DESC_ROWS, dtype=np.int64)
    col[0] = int(on)
    col[3] = -1
    col[7], col[8], col[9] = max_donors, min_rows, int(_min_gain() / 1e6)
    col[10] = _dx_vote()
    if dummy or batch_req_state is None or not on:
        # "2": a dummy-batch rank offers itself as a helper (its indexer op runs eagerly and joins every exchange)
        col[1] = int(on and dummy and _setting().split(":")[0] == "2")
        return col.astype(np.int32)
    n = batch_req_state.num_scheduled_tokens.astype(np.int64)
    c = batch_req_state.num_computed_prefill_tokens_np.astype(np.int64)
    pre = batch_req_state.is_prefilling_np & (n > 1)
    # this branch names the per-request draft counts num_draft_tokens_per_req
    drafts = getattr(batch_req_state, "num_draft_tokens_np", None)
    if drafts is None:
        drafts = getattr(batch_req_state, "num_draft_tokens_per_req", None)
    if drafts is not None:
        pre = pre & (drafts == 0)
    pairs = np.where(pre, n * c + n * (n + 1) // 2, 0)
    col[1] = 1
    col[2] = min(int(pairs.sum()) >> 10, 2**31 - 1)
    col[6] = int(np.where(pre, n, 0).sum())
    if pre.any():
        i = int(np.argmax(pairs))
        if c[i] + n[i] >= min_keys:
            col[3], col[4], col[5] = i, int(n[i]), int(c[i])
    return col.astype(np.int32)


def _rows_for_pairs(n: int, c: int, g: float) -> int:
    """Rows at the deep end of a request (rows [n - m, n)) costing ~g: sum_{t=n-m}^{n-1} (c + t + 1 + ROW_EQ)."""
    lo, hi = 0, n
    while lo < hi:
        m = (lo + hi + 1) // 2
        p = m * (c + n + ROW_EQ) - m * (m - 1) // 2
        if p <= g:
            lo = m
        else:
            hi = m - 1
    return lo


def make_plan(desc: torch.Tensor, rank: int) -> Plan | None:
    """desc: [DESC_ROWS, dp] int32 (all-reduced). Deterministic on every rank."""
    d = desc.numpy().astype(np.int64)
    W = d.shape[1]
    if W < 2 or int(d[0].min()) != 1:
        return None
    # agreed parameters (most conservative across ranks)
    max_donors, min_rows, min_gain = int(d[7].min()), int(d[8].max()), float(d[9].max()) * 1e6
    present = d[1] == 1
    p = (d[2] << 10).astype(np.float64) + ROW_EQ * d[6].astype(np.float64)
    if present.sum() < 2:
        return None
    # donor candidates: ranks with a deep request, by step pairs
    cand = [r for r in np.argsort(-p, kind="stable") if d[3, r] >= 0][:max_donors]
    if not cand:
        return None
    mean = p[present].mean()
    # donatable: the deep request's pairs, minus a kept head of min_rows rows
    don = np.zeros(W)
    for r in cand:
        n, c = int(d[4, r]), int(d[5, r])
        req_cost = n * c + n * (n + 1) / 2 + ROW_EQ * n
        don[r] = max(0.0, req_cost - min_rows * (c + min_rows / 2 + ROW_EQ))
    is_cand = np.zeros(W, bool)
    is_cand[cand] = True
    floor = p - don

    def supply(L):
        return float(np.sum(np.where(is_cand & (p > L), p - np.maximum(L, floor), 0.0)))

    def demand(L):
        # any present rank below the level helps, donor candidates included (a candidate below L donates nothing)
        return float(np.sum(np.where(present & (p < L), L - p, 0.0)))

    lo, hi = mean, float(p.max())
    if supply(lo) <= demand(lo):
        hi = lo
    for _ in range(50):
        L = 0.5 * (lo + hi)
        if supply(L) > demand(L):
            lo = L
        else:
            hi = L
    L = hi
    if p.max() - L < min_gain:
        return None
    cap = {int(h): float(L - p[h]) for h in np.argsort(p, kind="stable")
           if present[h] and p[h] < L}
    donations = []
    for r in cand:
        r = int(r)
        g = p[r] - max(L, floor[r])
        n, c = int(d[4, r]), int(d[5, r])
        m = _rows_for_pairs(n, c, g)
        m -= m % 8
        if g <= 0 or m < min_rows:
            continue
        # split rows [n - m, n) across helpers (deepest rows to the emptiest helper), multiples of 8 rows
        t_hi = n
        parts = []
        for h in list(cap):
            if t_hi <= n - m:
                break
            if cap[h] <= 0:
                continue
            # rows from t_hi downward holding cap[h] pairs
            take = 0
            lo_, hi_ = 0, t_hi - (n - m)
            while lo_ < hi_:
                k = (lo_ + hi_ + 1) // 2
                pp = k * (c + t_hi + ROW_EQ) - k * (k - 1) // 2
                if pp <= cap[h]:
                    lo_ = k
                else:
                    hi_ = k - 1
            take = lo_ - lo_ % 8
            if take < min(min_rows, t_hi - (n - m)):
                continue
            t0 = t_hi - take
            parts.append((h, t0, t_hi))
            cap[h] -= take * (c + t_hi + ROW_EQ) - take * (take - 1) / 2
            t_hi = t0
        if parts:
            donations.append(Donation(r, int(d[3, r]), n, c, parts))
    if not donations:
        return None
    # planned residual: per-rank cost after the moves (rank 0 logs the before / after max - mean)
    q = p.copy()
    for dn in donations:
        for h, t0, t1 in dn.parts:
            g = sum(dn.c + t + 1 + ROW_EQ for t in range(t0, t1, 8)) * 8
            q[dn.donor] -= g
            q[h] += g
    STATS["mm0"] = STATS.get("mm0", 0.0) + float(p[present].max() - p[present].mean())
    STATS["mm1"] = STATS.get("mm1", 0.0) + float(q[present].max() - q[present].mean())
    return Plan(rank, donations, dx=bool(int(d[10].min()) == 1) if d.shape[0] > 10 else False)


_LOG = {"t": 0.0, "n": 0}


def set_plan(desc: torch.Tensor | None, rank: int) -> None:
    global PLAN
    PLAN = None if desc is None else make_plan(desc, rank)
    STATS["steps"] += 1
    if PLAN is not None:
        _SEQ[0] += 1
        PLAN.seq = _SEQ[0]
        if PLAN.dx:
            _ensure_dx()
        STATS["planned"] += 1
        STATS["rows"] += sum(t1 - t0 for dn in PLAN.donations for _, t0, t1 in dn.parts)
    import time

    now = time.monotonic()
    if rank == 0 and (now - _LOG["t"] > 30.0 or (PLAN is not None and _LOG["n"] < 3)):
        from vllm.logger import init_logger

        msg = "" if PLAN is None else "; ".join(
            f"d{dn.donor} n{dn.n} c{dn.c} -> " + ",".join(f"{h}:{t1 - t0}" for h, t0, t1 in dn.parts)
            for dn in PLAN.donations)
        k = max(STATS["planned"], 1)
        init_logger(__name__).info("IDX-RS: steps %d planned %d donated rows %d; planned max-mean cost %.2f -> %.2f G; "
                                   "rank 0 helper layers: DX-M merged %d (fallback %d), separate %d %s",
                                   STATS["steps"], STATS["planned"], STATS["rows"], STATS.get("mm0", 0.0) / k / 1e9,
                                   STATS.get("mm1", 0.0) / k / 1e9, STATS.get("dxm", 0), STATS.get("dxm_fb", 0),
                                   STATS.get("dxsep", 0), msg)
        _LOG["t"] = now
        if PLAN is not None:
            _LOG["n"] += 1


def prealloc(max_model_len: int, max_num_tokens: int) -> bool:
    """Allocate the IDX-DX slabs at startup (collective over the DP group), before the KV cache is sized.

    The lazy path (`_ensure_dx` on the first DX plan) makes ~0.2-0.3 GB of cuMem (symmetric-memory) allocations per rank
    outside PyTorch's caching allocator, minutes into serving. By then the P GPUSEG sidecar has mounted all but its guard
    of free HBM as a Mooncake segment, so the allocation can OOM (k31mt oursC3 12-11: `CUDA driver error: out of memory`
    in `_SymmetricMemory.empty_strided_p2p` on the first DX step -> P EngineCore dead -> run lost). Allocating the same
    buffers from `profile_run` makes the memory profile count them and leaves nothing to allocate after the sidecar mounts.

    Decided from the process environment only (not the runtime toggle file), so every rank of a DP group, which shares
    the pool env, takes the same branch: VLLM_K31_IDX_RS = 1|2[...] and VLLM_K31_IDX_RS_DX != 0 at boot. Opt out with
    VLLM_K31_IDX_DX_EAGER=0 (old lazy behaviour). Same buffers, same sizes: bit-exact. Returns True if it allocated.
    """
    global SIZES
    if DX is not None:
        return False
    if os.environ.get("VLLM_K31_IDX_DX_EAGER", "1") in ("0", ""):
        return False
    if os.environ.get(_ENV, "0").split(":")[0] not in ("1", "2"):
        return False
    if os.environ.get("VLLM_K31_IDX_RS_DX", "1") in ("0", ""):
        return False
    if SIZES is None:
        SIZES = (int(max_model_len), int(max_num_tokens))
    _ensure_dx()
    return True


def _ensure_dx():
    """Create the IDX-DX slabs over the DP group (collective: every rank of the group reaches this at the same plan,
    since the plan and its dx flag are derived from the all-reduced descriptor)."""
    global DX
    if DX is not None:
        return
    from vllm.distributed.parallel_state import get_dp_group
    from vllm.v1.attention.ops import k31_idx_dx

    kmax, rmax = SIZES or (int(os.environ.get("VLLM_K31_IDX_DX_KMAX", str((1 << 20) + 16384))),
                           int(os.environ.get("VLLM_K31_IDX_DX_RMAX", "16384")))
    topk = int(os.environ.get("VLLM_K31_IDX_DX_TOPK", "2048"))
    dev = torch.device("cuda", torch.cuda.current_device())
    DX = k31_idx_dx.DX(get_dp_group().device_group, kmax + 1024, rmax, topk, dev)
    from vllm.logger import init_logger

    init_logger(__name__).info("IDX-DX: slabs over the DP group (%d ranks): SEND %.0f MB, IDX %.0f MB", DX.world,
                               DX.send_bytes / 1e6, rmax * topk * 4 / 1e6)


# ------------------------------------------------------------------ per DSA layer exchange (eager)
def _group():
    from vllm.distributed.parallel_state import get_dp_group

    g = get_dp_group()
    return g.device_group, g.ranks


def _layout(dn: Donation, qb: int, wb: int):
    """Byte offsets of one donor's broadcast: [keys K x 128 | scales K x 4 | per part: q m x qb | w m x wb | ends m x 4]."""
    K = dn.keys
    off = (K * 132 + 255) // 256 * 256  # the fused op needs 16-byte aligned q / weights / ends
    parts = {}
    for h, t0, t1 in dn.parts:
        m = t1 - t0
        parts[t0] = (h, m, off)
        off += m * (qb + wb + 4)
    return off, parts


def phase_a(plan: Plan, my_keys: dict, q, w, ends_fn, device):
    """One NCCL broadcast per donor carrying its request's keys + scales AND every donated row's q / weights / ends
    (helpers slice their part): one collective per donor per layer (K2c: c10d issue time per op is the cost).

    my_keys (donor only): {"buf": uint8 [>= K * 132] with keys then fp32 scales written}; phase_a extends it.
    Returns (slabs {donor: (k [K, 128] fp8, s [K] fp32)}, recv {(donor, t0): (q, w, ends)}).
    """
    import torch.distributed as dist

    grp, ranks = _group()
    qb = q[0].numel() * q.element_size()
    wb = w[0].numel() * w.element_size()
    qshape, wshape = tuple(q.shape[1:]), tuple(w.shape[1:])
    slabs, recv = {}, {}
    for dn in plan.donations:
        K = dn.keys
        total, parts = _layout(dn, qb, wb)
        if dn.donor == plan.rank:
            buf = my_keys["buf"]
            assert buf.numel() >= total
            for t0, (h, m, off) in parts.items():
                r0 = plan.donor_token_start + t0
                buf[off : off + m * qb].view(q.dtype).view((m,) + qshape).copy_(q[r0 : r0 + m])
                buf[off + m * qb : off + m * (qb + wb)].view(w.dtype).view((m,) + wshape).copy_(w[r0 : r0 + m])
                buf[off + m * (qb + wb) : off + m * (qb + wb + 4)].view(torch.int32).copy_(ends_fn(t0, t0 + m))
            buf = buf[:total]
        else:
            buf = torch.empty(total, dtype=torch.uint8, device=device)
        dist.broadcast(buf, src=ranks[dn.donor], group=grp)
        slabs[dn.donor] = (buf[: K * 128].view(torch.float8_e4m3fn).view(K, 128), buf[K * 128 : K * 132].view(torch.float32))
        for t0, (h, m, off) in parts.items():
            if h == plan.rank:
                recv[(dn.donor, t0)] = (
                    buf[off : off + m * qb].view(q.dtype).view((m,) + qshape),
                    buf[off + m * qb : off + m * (qb + wb)].view(w.dtype).view((m,) + wshape),
                    buf[off + m * (qb + wb) : off + m * (qb + wb + 4)].view(torch.int32),
                )
    return slabs, recv


def donor_bytes(dn: Donation, q, w) -> int:
    return _layout(dn, q[0].numel() * q.element_size(), w[0].numel() * w.element_size())[0]


def helper_score(plan: Plan, slabs, recv, topk: int, fused_op, key_scales_fn=None):
    """Score the donated rows on this rank. Returns {(donor, t0): out [m, topk] int32}."""
    outs = {}
    for dn, t0, t1 in plan.my_parts():
        k, s = slabs[dn.donor]
        qq, ww, ee = recv[(dn.donor, t0)]
        m = t1 - t0
        st = torch.zeros(m, dtype=torch.int32, device=qq.device)
        out = torch.empty(m, topk, dtype=torch.int32, device=qq.device)
        fused_op(qq, k, s, ww, st, ee, out)
        outs[(dn.donor, t0)] = out
    return outs


def phase_b(plan: Plan, outs, topk_rows_fn):
    """Indices back to donors. topk_rows_fn(t0, t1) -> the donor's [t1 - t0, topk] destination (contiguous)."""
    import torch.distributed as dist

    grp, ranks = _group()
    ops = []
    dst = []
    for dn in plan.donations:
        for h, t0, t1 in dn.parts:
            if dn.donor == plan.rank:
                t = topk_rows_fn(t0, t1)
                ops.append(dist.P2POp(dist.irecv, t, ranks[h], grp))
                dst.append(t)
            elif h == plan.rank:
                ops.append(dist.P2POp(dist.isend, outs[(dn.donor, t0)], ranks[dn.donor], grp))
    if ops:
        for r in dist.batch_isend_irecv(ops):
            r.wait()
