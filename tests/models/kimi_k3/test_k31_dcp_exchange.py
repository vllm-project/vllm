# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Multi-GPU correctness of the K3.1 DCP exchanges (dsa_kernels/dcp_exchange).

Run under torchrun (one process per GPU; W = world size, 4 on one node, 16 on
4 nodes):

    torchrun --nproc-per-node 4 tests/models/kimi_k3/test_k31_dcp_exchange.py

``K31_DCPX_GROUP_SIZE=g`` (g divides the world size) splits the world into
consecutive DCP groups of g ranks, as in DCPg x DP(W/g) (for example DCP4 x DP4
on 16 GPUs). Every group runs its own exchange on its own mailboxes at the same
time, with group-specific data, and is checked against its own reference.

Top-k: every rank holds its interleaved shard of the same global bf16 logits.
The union of the ranks' selections must EQUAL the reference set: the K
largest 16-bit keys, ties broken by ascending global token id (the stock
stable merge's rule). Each rank's output must be its tokens above the K-th
key in position order, then its selected ties in position order, padded with
-1; it must be bitwise identical across repeated calls and between the 1- and
2-round modes. Every case runs at interleave 896 and 1. Where the stock merge
(fp32 upcast + persistent_topk + pack + all_gather + stable select) runs, its
global set is compared too: equal where it equals the reference; where a rank's
local top-K cut falls inside the tie group (persistent_topk then keeps an arbitrary
subset of that rank's ties) ours must be a legal stock outcome (_check_stock).
O exchange: the owner's merged heads must equal the FP32 LSE merge of all
ranks' partials (bf16 rounding tolerance).
Spin limits: with the serving limit (600 s) or none (0), a peer that launches 7 s
after the others (past the 5 s test default) must not trap.
"""

import os
import sys

import torch
import torch.distributed as dist

from vllm.models.kimi_k3.nvidia.dsa_kernels.dcp_exchange.ops import (
    DcpExchange,
    local_len_of,
    local_to_global,
)

K = 2048
INTERLEAVE = int(os.environ.get("K31_DCPX_INTERLEAVE", "896"))
INTERLEAVE_CUR = [INTERLEAVE]  # interleave of the case being generated
WORLD = [1]
GROUP = [None]  # the DCP group under test (None: the whole world)
SEED_OFF = [0]  # per-group data offset (DCPg x DP: groups see different data)
V2_STATS = [None]  # topk_v2 row counters (main)
W_LATE_SKEW_RANK = 1  # the O exchange's late peer (rank 0 is late for the top-k)


def keys_of(x_bf16: torch.Tensor) -> torch.Tensor:
    u = x_bf16.view(torch.int16).to(torch.int32) & 0xFFFF
    nan = (u & 0x7FFF) > 0x7F80
    k = torch.where((u & 0x8000) != 0, (~u) & 0xFFFF, u | 0x8000)
    return torch.where(nan, torch.zeros_like(k), k)


def make_logits(case: str, T: int, G: torch.Tensor, gen: torch.Generator, device):
    Gmax = int(G.max())
    x = torch.randn(T, Gmax, generator=gen, device=device)
    if case == "normal":
        pass
    elif case == "relu":  # most scores exactly zero
        x = torch.relu(x - 1.2) * 3
    elif case == "hot_recent":  # last chunk(s) score much higher
        pos = torch.arange(Gmax, device=device)
        hot = (pos[None, :] >= (G[:, None] - 3 * INTERLEAVE)) & (pos[None, :] < G[:, None])
        x = x + hot * 6.0
    elif case == "wide":  # huge dynamic range
        x = torch.exp(x * 12)
    elif case == "sink":  # a few huge tokens, the rest tiny/zero
        x = torch.relu(x) * 1e-6
        x[:, :4] = 1e6
    elif case == "ties":  # few distinct values
        x = torch.randint(0, 6, (T, Gmax), generator=gen, device=device).float()
    elif case == "flat_rank0":  # every token of DCP rank 0 tied at the top
        pos = torch.arange(Gmax, device=device)
        x = torch.where(((pos // INTERLEAVE_CUR[0]) % WORLD[0]) == 0, 1.0, -1.0)
        x = x[None, :].expand(T, Gmax).clone()
    elif case in ("skew_a", "skew_b"):
        # DCP rank 1 holds every top key, spread over many octaves: its share
        # estimate lies octaves above tau, the other ranks' windows far below, so
        # the centred 1R window misses and the row takes the refine round (two
        # variants with different bins)
        pos = torch.arange(Gmax, device=device)
        owner = ((pos // INTERLEAVE_CUR[0]) % WORLD[0]) == 1 % WORLD[0]
        u = torch.rand(T, Gmax, generator=gen, device=device)
        hi = torch.exp2(u * 60 - 30) if case == "skew_a" else torch.exp2(u * 40 - 5)
        x = torch.where(owner[None, :], hi, torch.exp2(u * 10 - 70))
    elif case in ("hot_rank", "hot_rank2"):
        # rank-skewed rows (topk_v2 CG rounds): DCP rank 0 holds 600 (1500) keys two-plus
        # octaves above the rest; the round-1 windows are disjoint; tau lies among the other
        # keys above (hot_rank2: below) rank 0's theta
        pos = torch.arange(Gmax, device=device)
        owner = ((pos // INTERLEAVE_CUR[0]) % WORLD[0]) == 0
        hot = owner & (torch.cumsum(owner.int(), 0) <= (600 if case == "hot_rank" else 1500))
        x = torch.relu(x + 0.3) * 2.0 + hot[None, :] * 40.0
    elif case == "sample_high":
        # topk_v2's 1/8 sample (local 8-key group g with g % 8 == (g // 8) % 8) holds ~80
        # huge keys per rank, then small ones: its q-th-key estimate lies octaves above
        # the true q-th key (~1500 mid keys outside the sample), theta far below it. The
        # fine range centred under the estimate misses the q-th key from above; the hot
        # path must rebase down to it (one rebase, no radix tier, no complete body).
        pos = torch.arange(Gmax, device=device)
        il, w = INTERLEAVE_CUR[0], WORLD[0]
        lpos = (pos // (il * w)) * il + pos % il
        g = lpos // 8
        sampled = (g % 8) == ((g // 8) % 8)
        u = torch.rand(T, Gmax, generator=gen, device=device)
        hi = sampled & (lpos < 640)  # ~80 sampled keys per rank
        mid = ~sampled & (u < 1500.0 * w / max(Gmax, 1))
        x = torch.where(sampled[None, :], torch.exp2(u - 4), torch.exp2(u - 20))
        x = torch.where(mid, 16.0 * (1 + u), x)
        x = torch.where(hi[None, :], torch.exp2(20 + u), x)
    elif case == "dense_overflow":
        # served dense bins: ~5000 near-equal high keys per rank (8 key values) in groups
        # topk_v2's 1/8 sample skips, so its theta admits them all: the candidate list
        # overflows and the hot body re-thresholds (no saturated message, no complete body)
        pos = torch.arange(Gmax, device=device)
        il, w = INTERLEAVE_CUR[0], WORLD[0]
        lpos = (pos // (il * w)) * il + pos % il
        g = lpos // 8
        unsampled = (g % 8) != ((g // 8) % 8)
        dense = unsampled & ((lpos % 64) < 32) & (lpos < 12000)
        x = torch.relu(x + 0.3) * 0.25
        x = torch.where(dense[None, :], 3.0 + (lpos % 8)[None, :].float() / 64, x)
    elif case in ("tie_cut", "bos64"):
        # tau found in round 1 with > 256 ties at it on every rank: the id cut by radix over
        # the candidate ties. tie_cut: 600 equal keys per rank under 1200 higher keys in all
        # (K inside the ties at any DCP size); bos64: one equal sink every ~64 positions
        pos = torch.arange(Gmax, device=device)
        x = torch.relu(x + 0.3) * 0.25
        if case == "tie_cut":
            w = WORLD[0]
            tie = (pos % 37 == 5) & (pos < 37 * 600 * w)
            hi = (pos % 37 == 11) & (pos < 37 * 1200)
            x = torch.where(tie[None, :], 5.0, x)
            x = torch.where(hi[None, :], 6.0 + (pos % 997)[None, :].float() / 128, x)
        else:
            x = torch.where((pos % 61 == 0)[None, :], 8.0, x)  # spread over ranks at any IL
    elif case in ("widetie", "widetie_z"):
        # served layer-0-like rows (NoPE indexer keys: a repeated token gives bit-equal logits):
        # ~20000 equal keys (widetie_z: every key not in the top 300 is +0) at the K-th key,
        # far wider than the candidate list on every rank, under ~300 distinct higher keys:
        # the wide-tie tier (two block-count / bitmap rounds), not the complete body
        pos = torch.arange(Gmax, device=device)
        u = torch.rand(T, Gmax, generator=gen, device=device)
        hi = u > 1 - 300.0 / G[:, None].clamp(min=1).float()
        if case == "widetie":
            tie = u < 20000.0 / G[:, None].clamp(min=1).float()
            x = torch.relu(x + 0.3) * 0.25
            x = torch.where(tie, torch.full_like(x, 5.0), x)
        else:
            x = torch.zeros_like(x)
        x = torch.where(hi, 8.0 + u * 4, x)
    elif case == "allequal":
        x = torch.ones_like(x)
    elif case == "neginf_tail":  # -inf and NaN masked tails (keys 0 / never selected)
        pos = torch.arange(Gmax, device=device)
        x = torch.where((pos >= Gmax // 2)[None, :], float("-inf"), x)
        x = torch.where((pos >= 3 * Gmax // 4)[None, :], float("nan"), x)
    elif case == "neg":
        x = -torch.abs(x) * 100
    else:
        raise ValueError(case)
    return x.to(torch.bfloat16)


def _stock_global_mask(full, G, Lr, local, rank, W, il, T, Gmax, dev):
    """Stock VR merge (local persistent_topk + pack + all_gather + stable
    select) -> [T, Gmax] bool of the selected global ids, or None."""
    try:
        from vllm.model_executor.kernels.attention.dsa.dcp_indexer_cutedsl import (
            dcp_topk_id_bits,
            pack_dcp_topk_candidates_cutedsl,
            stable_topk_from_gathered_candidates_cutedsl,
        )
    except Exception:  # noqa: BLE001
        return None
    lg32 = local.float().contiguous()
    lg32 = torch.nan_to_num(lg32, nan=float("-inf"))
    loc = torch.empty(T, K, dtype=torch.int32, device=dev)
    ws = torch.empty(1024 * 1024, dtype=torch.uint8, device=dev)
    torch.ops._C.persistent_topk(lg32, Lr, loc, ws, K, int(Lr.max()))
    packed = torch.empty(T, K, 2, dtype=torch.float32, device=dev)
    pack_dcp_topk_candidates_cutedsl(lg32, loc, packed, rank, W, il, None)
    buf = torch.empty(W, T, K, 2, dtype=torch.float32, device=dev)
    dist.all_gather_into_tensor(buf, packed, group=GROUP[0])
    gathered = buf.permute(1, 0, 2, 3).reshape(T, W * K, 2).contiguous()
    sel = torch.empty(T, K, dtype=torch.int32, device=dev)
    stable_topk_from_gathered_candidates_cutedsl(
        gathered, K, out=sel, score_bits=16, id_bits=dcp_topk_id_bits(1 << 22))
    m = torch.zeros(T, Gmax + 1, dtype=torch.bool, device=dev)
    s = sel.long()
    s = torch.where((s >= 0) & (s < Gmax), s, torch.full_like(s, Gmax))
    m.scatter_(1, s, True)
    return m[:, :Gmax]


_SIX_MODES = ((True, "top"), (True, "top"), (True, "center"),
              (False, "top"), (True, "center"), (False, "top"))


def _topk_inputs(ex: DcpExchange, case: str, B: int, q: int, ctx: int, seed: int, il: int,
                 ctx_list=None):
    """(T, G, Lr, local, full, Gmax, Lmax_all) of one top-k check: every rank's interleaved
    shard of the same global bf16 logits (``ctx_list``: explicit request lengths)."""
    W, rank, dev = ex.W, ex.rank, ex.device
    T = B * q
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed + SEED_OFF[0])
    ctxs = torch.randint(max(1, ctx // 4), ctx + 1, (B,), generator=gen, device=dev)
    if case in ("short",):
        ctxs = torch.randint(1, K + 1, (B,), generator=gen, device=dev)
    if case == "edge":
        ctxs = torch.full((B,), K + 1, device=dev)
    ctxs[0] = ctx
    if ctx_list is not None:  # explicit request lengths (0: DP-pad rows)
        ctxs = torch.tensor(ctx_list, device=dev)
    # spec rows: row j of request b sees ctx_b - q + 1 + j tokens
    G = (ctxs[:, None] - q + 1 + torch.arange(q, device=dev)[None, :])
    G = G.clamp(min=0 if ctx_list is not None else 1).reshape(-1)
    G = G.to(torch.int32)
    lcase = "normal" if case in ("short", "edge") else case
    INTERLEAVE_CUR[0], WORLD[0] = il, W
    full = make_logits(lcase, T, G, gen, dev)
    Gmax = full.shape[1]
    Lr = local_len_of(G.to(torch.int64), rank, W, il).to(torch.int32)
    Lmax_all = int(local_len_of(torch.tensor([Gmax]), 0, W, il))
    pos = torch.arange(Lmax_all, device=dev)
    gid = local_to_global(pos, rank, W, il)
    stride = (Lmax_all + 7) // 8 * 8 + 8
    local = torch.full((T, stride), float("nan"), dtype=torch.bfloat16, device=dev)
    ok = gid < Gmax
    local[:, : Lmax_all][:, ok] = full[:, gid[ok]]
    return T, G, Lr, local, full, Gmax, Lmax_all


def stress_v2_delayed(ex: DcpExchange, case: str, B: int, q: int, ctx: int, seed: int, il: int,
                      reps: int = 52):
    """topk_v2 with one DCP rank late (a spin kernel before the launch), each rank in turn:
    every call must equal topk_merge bitwise (the new hot-body tiers exchange through the
    radix mailboxes; a late peer must neither hang nor desynchronize them)."""
    W, rank, dev = ex.W, ex.rank, ex.device
    T, G, Lr, local, _, _, _ = _topk_inputs(ex, case, B, q, ctx, seed, il)
    ref = torch.full((T, K + 64), -7, dtype=torch.int32, device=dev)
    rc = torch.full((T,), -7, dtype=torch.int32, device=dev)
    ex.topk_merge(local, Lr, G, ref, rc, max_local_len=int(Lr.max()), interleave=il)
    out = torch.full((T, K + 64), -7, dtype=torch.int32, device=dev)
    cnt = torch.full((T,), -7, dtype=torch.int32, device=dev)
    bad = torch.zeros(1, dtype=torch.int32, device=dev)
    for it in range(reps):
        if rank == it % W:
            torch.cuda._sleep(int(2_000_000 * (1 + it % 3)))  # ~1-3 ms late
        ex.topk_v2(local, Lr, G, out, cnt, interleave=il)
        bad += ((out[:, :K] != ref[:, :K]).any(1) | (cnt != rc)).sum().int()
    torch.cuda.synchronize()
    ex.check()
    return [f"delayed-rank {case}: {int(bad)} rows differ over {reps} calls"] if int(bad) else []


def check_topk(ex: DcpExchange, case: str, B: int, q: int, ctx: int, seed: int, il: int,
               stats: torch.Tensor, stock: bool, modes=_SIX_MODES, before_call=None,
               ctx_list=None):
    W, rank, dev = ex.W, ex.rank, ex.device
    T, G, Lr, local, full, Gmax, Lmax_all = _topk_inputs(ex, case, B, q, ctx, seed, il, ctx_list)

    # 1R (window at the local max, twice; centred at the local tau estimate,
    # twice) and 2R twice: all six outputs must be bitwise identical
    outs = []
    for one_round, window in modes:
        if before_call is not None:
            before_call()
        out = torch.full((T, K + 64), -7, dtype=torch.int32, device=dev)
        cnt = torch.full((T,), -7, dtype=torch.int32, device=dev)
        ex.topk_merge(local, Lr, G, out, cnt, max_local_len=int(Lr.max()),
                      one_round=one_round, window=window, interleave=il, stats=stats)
        outs.append((out, cnt))
    torch.cuda.synchronize()
    ex.check()
    errs = []
    out, cnt = outs[0]
    for j, (o2, c2) in enumerate(outs[1:], 1):
        if not (torch.equal(o2[:, :K], out[:, :K]) and torch.equal(c2, cnt)):
            nd = int(((o2[:, :K] != out[:, :K]).any(1) | (c2 != cnt)).sum())
            errs.append(f"nondeterministic: call {j} differs in {nd} rows")
    # topk_v2 (one CTA per row): bitwise the same output
    v2_before = V2_STATS[0].clone()
    for _ in range(2):
        o2 = torch.full((T, K + 64), -7, dtype=torch.int32, device=dev)
        c2 = torch.full((T,), -7, dtype=torch.int32, device=dev)
        ex.topk_v2(local, Lr, G, o2, c2, stats=V2_STATS[0], interleave=il)
        torch.cuda.synchronize()
        ex.check()
        if not (torch.equal(o2[:, :K], out[:, :K]) and torch.equal(c2, cnt)):
            nd = int(((o2[:, :K] != out[:, :K]).any(1) | (c2 != cnt)).sum())
            errs.append(f"topk_v2 differs from topk_merge in {nd} rows")
    d = (V2_STATS[0] - v2_before).tolist()
    # rows of the new hot-body tiers stay out of the complete body (stat 0 counts every
    # exchanged row once per body run: 2 calls x exchanged rows) and the radix tier
    nex = 2 * int((G > K).sum())  # rows exchanged by the hot body over the 2 calls
    hot_only = not d[3] and not d[5] and d[0] == nex
    if ctx_list is None and case == "dense_overflow" and (d[6] == 0 or not hot_only):
        errs.append(f"topk_v2 dense_overflow: retheta {d[6]} radix {d[3]} full-pass {d[5]}")
    if ctx_list is None and case in ("tie_cut", "bos64", "widetie", "widetie_z") and (d[2] == 0 or not hot_only):
        errs.append(f"topk_v2 {case}: tie {d[2]} radix {d[3]} full-pass {d[5]} rows {d[0]}")
    if case == "sample_high":
        d = (V2_STATS[0] - v2_before).tolist()
        # the hot path rebases (7) and stays on round 1: no radix (3), no full-pass message (5)
        if d[7] == 0 or d[3] or d[5]:
            errs.append(f"topk_v2 sample_high: rebase {d[7]} radix {d[3]} full-pass {d[5]}")

    # ---- reference: K largest keys, ties by ascending global id
    fk = keys_of(full)
    colmask = torch.arange(Gmax, device=dev)[None, :] < G[:, None]
    fk = torch.where(colmask, fk, torch.zeros_like(fk))
    gids = torch.arange(Gmax, device=dev, dtype=torch.int64)
    comb = (fk.long() << 24) | (0xFFFFFF - gids)[None, :]
    comb = torch.where(fk > 0, comb, torch.full_like(comb, -1))
    kk = min(K, Gmax)
    top = comb.topk(kk, dim=1).values
    ref = torch.zeros(T, Gmax + 1, dtype=torch.bool, device=dev)
    rg = torch.where(top >= 0, 0xFFFFFF - (top & 0xFFFFFF), torch.full_like(top, Gmax))
    ref.scatter_(1, rg, True)
    ref = ref[:, :Gmax]
    del comb, top
    nvalid = (fk > 0).sum(1)
    tau = torch.where(nvalid > K, fk.sort(dim=1, descending=True).values[:, K - 1],
                      torch.zeros_like(nvalid, dtype=fk.dtype))
    del fk

    # ---- ours: union over ranks (local positions -> global ids)
    c = cnt.long()
    ar = torch.arange(K, device=dev)[None, :]
    valid = ar < c[:, None]
    sel = out[:, :K].long()
    if bool(((sel < 0) & valid).any()) or bool(((sel >= Lr.long()[:, None]) & valid).any()):
        errs.append("bad positions")
        return errs
    if not bool((out[:, :K][~valid] == -1).all()):
        errs.append("padding not -1")
    selg = local_to_global(sel.clamp(min=0), rank, W, il)
    selg = torch.where(valid, selg, torch.full_like(selg, Gmax))
    mine = torch.zeros(T, Gmax + 1, dtype=torch.bool, device=dev)
    mine.scatter_(1, selg, True)
    mine = mine[:, :Gmax]
    if int(mine.sum()) != int(c.sum()):
        errs.append("duplicates")
    # order: above-tau tokens (increasing position), then ties (increasing position)
    lk = keys_of(local[:, :Lmax_all]).long()
    sk = lk.gather(1, sel.clamp(min=0, max=Lmax_all - 1))
    gt = (sk > tau.long()[:, None]) | (nvalid <= K)[:, None]
    nxt = torch.arange(K - 1, device=dev)
    both = valid[:, 1:]
    bad_grp = (~gt[:, :-1] & gt[:, 1:]) & both
    same = gt[:, :-1] == gt[:, 1:]
    bad_ord = same & both & (sel[:, 1:] <= sel[:, :-1])
    if bool(bad_grp.any()) or bool(bad_ord.any()):
        errs.append(f"output order: {int(bad_grp.any(1).sum())} group / "
                    f"{int(bad_ord.any(1).sum())} position rows")
    del nxt
    allm = mine.to(torch.uint8)
    dist.all_reduce(allm, group=GROUP[0])
    if int(allm.max()) > 1:
        errs.append("token selected on two ranks")
    ours = allm > 0
    bad = (ours != ref).any(1)
    if bool(bad.any()):
        rows = bad.nonzero()[:5, 0].tolist()
        errs.append(f"set != reference in {int(bad.sum())} rows {rows}")
    if stock:
        sm = _stock_global_mask(full, G, Lr, local, rank, W, il, T, Gmax, dev)
        if sm is not None:
            errs += _check_stock(sm, ours, ref, full, G, tau, nvalid, Lr, local, Lmax_all,
                                 rank, W, il, T, Gmax, dev)
    return errs


def _check_stock(sm, ours, ref, full, G, tau, nvalid, Lr, local, Lmax_all, rank, W, il,
                 T, Gmax, dev):
    """``ours`` against the stock merge's set ``sm`` (persistent_topk per rank, then
    the stable merge by (key, ascending global id)). Where stock equals the reference
    (ties by ascending global id), ours must equal stock. Where it does not, the
    rank's local top-K cut fell inside the tie group at tau: persistent_topk keeps
    an arbitrary K - (keys above tau) of that rank's ties (its tie loop takes the
    threshold bin's elements in atomicAdd order, across CTAs on long rows), so stock
    has no fixed tie rule there. On those rows ours must be a legal stock outcome:
    (1) the same keys above tau and as many keys at tau as stock, (2) only keys at
    tau differ, (3) a rank's local top-K cut is at tau (its keys >= tau exceed K) on
    each such row, (4) ours takes from every rank at most K - (its keys above tau)
    ties, so it is stock's outcome when each persistent_topk keeps its lowest-id
    ties (the stable merge then takes the lowest global ids). persistent_topk is
    rerun 8 times on those rows: its run-to-run differences are reported."""
    errs = []
    fk = keys_of(full).long()
    colmask = torch.arange(Gmax, device=dev)[None, :] < G[:, None]
    fk = torch.where(colmask, fk, torch.zeros_like(fk))
    srow = (sm != ref).any(1)
    nd = int(srow.sum())
    nmo = int(((sm != ours).any(1) & ~srow).sum())
    if nmo:
        errs.append(f"set != stock merge in {nmo} rows where stock = reference")
    # this rank's keys above / at tau, per row (local positions below Lr)
    lk = keys_of(local[:, :Lmax_all]).long()
    lk = torch.where(torch.arange(Lmax_all, device=dev)[None, :] < Lr[:, None], lk, 0)
    tl = tau.long()[:, None]
    gt_r = ((lk > tl) & (lk > 0)).sum(1)
    eq_r = ((lk == tl) & (lk > 0)).sum(1)
    every = torch.stack([gt_r, eq_r], 1)
    allr = [torch.zeros_like(every) for _ in range(W)]
    dist.all_gather(allr, every, group=GROUP[0])
    allr = torch.stack(allr, 1)  # [T, W, 2]
    owner = (torch.arange(Gmax, device=dev) // il) % W
    bad = []
    for r in srow.nonzero()[:, 0].tolist():
        t = int(tau[r])
        d = sm[r] ^ ours[r]
        if int(sm[r].sum()) != int(ours[r].sum()):
            bad.append(f"row {r}: {int(sm[r].sum())} stock vs {int(ours[r].sum())} ours")
            continue
        if bool((fk[r][d] != t).any()):
            bad.append(f"row {r}: a key off tau differs")
            continue
        cut_at_tau = (allr[r, :, 0] + allr[r, :, 1] > K) & (allr[r, :, 1] > 0)
        if not bool(cut_at_tau.any()):
            bad.append(f"row {r}: stock differs but no rank's local cut is at tau")
            continue
        mine_ties = torch.bincount(owner[ours[r] & (fk[r] == t)], minlength=W)
        if bool((mine_ties > (K - allr[r, :, 0]).clamp(min=0)).any()):
            bad.append(f"row {r}: more ties from a rank than its local top-K keeps")
    if bad:
        errs.append("stock-departing rows: " + "; ".join(bad[:3]))
    # persistent_topk's run-to-run choice on the departing rows (report only)
    reruns = 0
    if nd:
        lg32 = torch.nan_to_num(local.float().contiguous(), nan=float("-inf"))
        ws = torch.empty(1024 * 1024, dtype=torch.uint8, device=dev)
        outs = []
        for _ in range(8):
            loc = torch.empty(T, K, dtype=torch.int32, device=dev)
            torch.ops._C.persistent_topk(lg32, Lr, loc, ws, K, int(Lr.max()))
            outs.append(loc.sort(1).values)
        reruns = sum(int((o != outs[0]).any(1).sum()) for o in outs[1:])
    stat = torch.tensor([reruns], device=dev)
    dist.all_reduce(stat, group=GROUP[0])
    if rank == 0:
        print(f"     stock merge: differs from the reference in {nd}/{T} rows (a rank's "
              f"local cut at tau: ours is a legal stock outcome{' (FAIL)' if bad else ''}); "
              f"ours differs from stock in {nmo} of the others; persistent_topk reruns "
              f"changed a rank-row {int(stat)} times", flush=True)
    return errs


def check_stale_refine(ex: DcpExchange, il: int, stats: torch.Tensor):
    """Centred 1R refine messages are written only on the rows that take the refine
    round, while a row's (tag, parity) returns every 510 uses. A refine-round use
    at epoch e0 (logits skew_a), 509 one-round uses (every row's window and bin
    words rewritten, the refine words not), then different logits (skew_b) that take
    the refine round at e0 + 510 (e0's tag and parity) with DCP rank 1 (which holds
    the keys at tau) delayed, so the other ranks poll its refine message before it
    is sent: a stale refine message must not be accepted. The 3 x 511 uses per row
    also cross the epoch wrap (epochs stay in [0, 510))."""
    errs = []
    W, dev = ex.W, ex.device
    sleep = (lambda: torch.cuda._sleep(2_000_000)) if ex.rank == 1 else None
    one = ((True, "center"),)
    gen = torch.Generator(device=dev)
    gen.manual_seed(77)
    for k, (B, q, ctx) in enumerate([(4, 4, 100_000), (2, 8, 60_000), (1, 8, 139_000)]):
        T = B * q
        st = [torch.zeros_like(stats) for _ in range(3)]
        e = check_topk(ex, "skew_a", B, q, ctx, 900 + k, il, st[0], False, modes=one)
        errs += [f"prime T{T}: {x}" for x in e]
        lg = torch.randn(T, 4096, generator=gen, device=dev).to(torch.bfloat16)
        Gl = torch.full((T,), 4096 * W, dtype=torch.int32, device=dev)
        Ll = torch.full((T,), 4096, dtype=torch.int32, device=dev)
        o = torch.empty(T, K, dtype=torch.int32, device=dev)
        c = torch.empty(T, dtype=torch.int32, device=dev)
        for _ in range(509):
            ex.topk_merge(lg, Ll, Gl, o, c, max_local_len=4096, one_round=True,
                          window="center", interleave=il, stats=st[1])
        torch.cuda.synchronize()
        ex.check()
        e = check_topk(ex, "skew_b", B, q, ctx, 950 + k, il, st[2], False, modes=one,
                       before_call=sleep)
        errs += [f"stale T{T}: {x}" for x in e]
        fb = torch.stack([x[2] + x[3] for x in st])  # refine rows (centred: fallback_r8)
        dist.all_reduce(fb)
        fb = fb.tolist()
        if ex.rank == 0:
            print(f"     stale refine T{T}: refine row-ranks prime {fb[0]}, between {fb[1]}, "
                  f"victim {fb[2]}", flush=True)
        if fb[0] == 0 or fb[2] == 0:
            errs.append(f"T{T}: no refine rows (test does not exercise the refine slot)")
        for x in st:
            stats += x
    torch.cuda.synchronize()
    lo, hi = int(ex.tk_epoch.min()), int(ex.tk_epoch.max())
    if lo < 0 or hi >= 510:
        errs.append(f"epoch out of [0, 510): {lo}..{hi}")
    return errs


def check_slots(ex: DcpExchange, B: int, q: int, ctx: int, seed: int):
    """The decode wiring's form (dcp_exchange.decode): KV slots through a block table
    with a block stride above the block size (other layers' pages in between) and an
    explicit row -> request map must be exactly the position-mode selection mapped
    through that table."""
    W, rank, dev = ex.W, ex.rank, ex.device
    T, bs, bstride = B * q, 64, 96
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed + SEED_OFF[0])
    ctxs = torch.randint(ctx // 2, ctx + 1, (B,), generator=gen, device=dev)
    G = (ctxs[:, None] - q + 1 + torch.arange(q, device=dev)[None, :]).reshape(-1)
    G = G.to(torch.int32)
    Lr = local_len_of(G.to(torch.int64), rank, W, INTERLEAVE).to(torch.int32)
    Lmax = int(Lr.max())
    logits = torch.randn(T, Lmax + 64, generator=gen, device=dev).to(torch.bfloat16)
    nblk = (Lmax + bs - 1) // bs
    # request order permuted against the rows: row r -> request perm[r // q]
    perm = torch.randperm(B, generator=gen, device=dev).to(torch.int32)
    req_of_row = perm.repeat_interleave(q)
    table = torch.randperm(B * nblk + 7, generator=gen, device=dev)[: B * nblk]
    table = table.view(B, nblk).to(torch.int32)
    table = torch.cat([table, torch.full((B, 3), -5, dtype=torch.int32, device=dev)], 1)
    pos = torch.full((T, K), -7, dtype=torch.int32, device=dev)
    pcnt = torch.zeros(T, dtype=torch.int32, device=dev)
    ex.topk_merge(logits, Lr, G, pos, pcnt, max_local_len=Lmax, one_round=False)
    slots = torch.full((T, K), -7, dtype=torch.int32, device=dev)
    scnt = torch.zeros(T, dtype=torch.int32, device=dev)
    ex.err.zero_()
    ex.topk_merge(
        logits, Lr, G, slots, scnt, max_local_len=Lmax, block_table=table,
        block_size=bs, block_stride=bstride, req_of_row=req_of_row, one_round=False,
    )  # fmt: skip
    torch.cuda.synchronize()
    if int(ex.err.item()):
        return [f"kernel error {int(ex.err.item())}"]
    if not torch.equal(pcnt, scnt):
        return ["slot counts differ from position counts"]
    # Invert the table: slot -> local position of the row's request.
    errs = []
    for r in range(T):
        c = int(pcnt[r])
        req = int(req_of_row[r])
        got = slots[r, :c].long()
        blk, off = got // bstride, got % bstride
        inv = torch.full((B * nblk + 7,), -1, dtype=torch.int64, device=dev)
        inv[table[req, :nblk].long()] = torch.arange(nblk, device=dev)
        p_got = inv[blk] * bs + off
        if (off >= bs).any() or (inv[blk] < 0).any() or (p_got >= int(Lr[r])).any():
            errs.append(f"row {r}: slot outside the request's blocks"); continue
        if p_got.unique().numel() != c:
            errs.append(f"row {r}: duplicate slots"); continue
        # deterministic output (position order): exactly the mapped positions
        if not torch.equal(p_got, pos[r, :c].long()):
            errs.append(f"row {r}: slots are not the mapped positions")
    return errs


def check_layouts(ex: DcpExchange, case: str, B: int, q: int, ctx: int, seed: int):
    """Key-path equivalence: the same rows through every key path of the kernel give
    bitwise identical outputs and counts: keys staged in SMEM (segmax > 0) and keys
    streamed from global memory (segmax = 0) at 1, 2, 4 and 16 CTAs per row, both
    from 16-byte aligned rows and from a view whose rows start at odd 2-byte offsets
    (unaligned heads and tails), with 1 and 2 rounds; one-round streamed launches also
    with the pre-pass for every row and for the longer rows only (the others run their
    own passes in the same launch)."""
    W, rank, dev = ex.W, ex.rank, ex.device
    T = B * q
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed + SEED_OFF[0])
    ctxs = torch.randint(max(1, ctx // 2), ctx + 1, (B,), generator=gen, device=dev)
    ctxs[0] = ctx
    G = (ctxs[:, None] - q + 1 + torch.arange(q, device=dev)[None, :]).clamp(min=1).reshape(-1)
    G = G.to(torch.int32)
    INTERLEAVE_CUR[0], WORLD[0] = 1, W
    full = make_logits(case, T, G, gen, dev)
    Lr = local_len_of(G.to(torch.int64), rank, W, 1).to(torch.int32)
    Lmax = int(Lr.max())
    loc = full[:, rank::W][:, :Lmax]
    stride = (Lmax + 7) // 8 * 8 + 8
    aligned = torch.full((T, stride), float("nan"), dtype=torch.bfloat16, device=dev)
    aligned[:, : loc.shape[1]] = loc
    # odd row stride, rows starting 2 bytes past a 16-byte boundary (row 0) and then
    # at every 2-byte offset
    buf = torch.full((T, stride + 5), float("nan"), dtype=torch.bfloat16, device=dev)
    odd = buf[:, 1 : 1 + stride]
    odd.copy_(aligned)
    assert odd.stride(0) % 8 != 0 and odd.data_ptr() % 16 != 0
    outs = []
    paths = [("staged", None, 1 << 20, False, 0)]
    Lmid = int(Lr.float().median())
    for cl in (1, 2, 4, 16):
        if -(-Lmax // cl) <= 131072:
            paths.append((f"stream c{cl}", cl, 0, False, 0))
            paths.append((f"stream c{cl} pre-pass", cl, 0, True, 0))
            paths.append((f"stream c{cl} pre-pass > {Lmid}", cl, 0, True, Lmid))
    for name, cl, segmax, pre, pp_min in paths:
        for lname, lg in (("aligned", aligned), ("odd", odd)):
            for one_round in (True, False) if not pre else (True,):
                out = torch.full((T, K), -7, dtype=torch.int32, device=dev)
                cnt = torch.full((T,), -7, dtype=torch.int32, device=dev)
                c_ = cl
                sm = segmax
                if cl is None:  # staged: enough CTAs per row for the segment to fit 48K keys
                    c_ = 1
                    while c_ < 16 and -(-Lmax // c_) > 48 * 1024:
                        c_ *= 2
                    sm = -(-(-(-Lmax // c_)) // 8) * 8
                ex.topk_merge(lg, Lr, G, out, cnt, max_local_len=Lmax, cluster=c_, segmax=sm,
                              one_round=one_round, window="center",
                              interleave=1, prepass=pre, prepass_min=pp_min)
                outs.append((f"{name} {lname} {'1R' if one_round else '2R'}", out, cnt))
    torch.cuda.synchronize()
    ex.check()
    errs = []
    _, o0, c0 = outs[0]
    for tag, o, c in outs[1:]:
        if not (torch.equal(o, o0) and torch.equal(c, c0)):
            nd = int(((o != o0).any(1) | (c != c0)).sum())
            errs.append(f"{tag} differs from {outs[0][0]} in {nd} rows")
    # every path equals the first: that one must be the stock-tie top-k (the K largest
    # keys, ties at the K-th key by ascending global id; interleave 1 here)
    Gmax = full.shape[1]
    fk = keys_of(full)
    fk = torch.where(torch.arange(Gmax, device=dev)[None, :] < G[:, None], fk,
                     torch.zeros_like(fk))
    gids = torch.arange(Gmax, device=dev, dtype=torch.int64)
    comb = (fk.long() << 24) | (0xFFFFFF - gids)[None, :]
    comb = torch.where(fk > 0, comb, torch.full_like(comb, -1))
    top = comb.topk(min(K, Gmax), dim=1).values
    ref = torch.zeros(T, Gmax + 1, dtype=torch.bool, device=dev)
    ref.scatter_(1, torch.where(top >= 0, 0xFFFFFF - (top & 0xFFFFFF),
                                torch.full_like(top, Gmax)), True)
    del comb, top, fk
    valid = torch.arange(K, device=dev)[None, :] < c0.long()[:, None]
    selg = local_to_global(o0.long().clamp(min=0), rank, W, 1)
    selg = torch.where(valid, selg, torch.full_like(selg, Gmax))
    mine = torch.zeros(T, Gmax + 1, dtype=torch.uint8, device=dev)
    mine.scatter_(1, selg, 1)
    mine[:, Gmax] = 0
    dist.all_reduce(mine, group=GROUP[0])
    if int(mine.max()) > 1:
        errs.append("token selected on two ranks")
    bad = ((mine > 0) != ref).any(1)
    if bool(bad.any()):
        errs.append(f"set != stock-tie reference in {int(bad.sum())} rows "
                    f"{bad.nonzero()[:5, 0].tolist()}")
    return errs


def check_o(ex: DcpExchange, T: int, D: int, seed: int):
    W, rank, dev, H, hpr = ex.W, ex.rank, ex.device, ex.heads, ex.hpr
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed * 100 + rank + SEED_OFF[0])
    y = torch.randn(T, H, D, generator=gen, device=dev).to(torch.bfloat16)
    lse = torch.randn(T, H, generator=gen, device=dev) * 3
    empty = torch.rand(T, H, generator=gen, device=dev) < 0.1
    lse[empty] = float("-inf")
    y[empty] = float("nan")  # an empty partial's payload is garbage
    out = torch.empty(T, hpr, D, dtype=torch.bfloat16, device=dev)
    out_lse = torch.empty(T, hpr, dtype=torch.float32, device=dev)
    ex.err.zero_()
    ex.o_exchange(y, lse, out, lse_base_e=True, out_lse=out_lse)
    torch.cuda.synchronize()
    assert int(ex.err.item()) == 0
    ys = [torch.empty_like(y) for _ in range(W)]
    ls = [torch.empty_like(lse) for _ in range(W)]
    dist.all_gather(ys, y, group=GROUP[0])
    dist.all_gather(ls, lse, group=GROUP[0])
    Y = torch.stack(ys)[:, :, rank * hpr : (rank + 1) * hpr].float()  # [W, T, hpr, D]
    Y = torch.nan_to_num(Y, nan=0.0)
    L = torch.stack(ls)[:, :, rank * hpr : (rank + 1) * hpr]
    Lm = L.max(0).values
    w = torch.exp(L - Lm)
    w = torch.nan_to_num(w, nan=0.0)
    s = w.sum(0)
    ref = (w[..., None] * Y).sum(0) / s.clamp(min=1e-30)[..., None]
    ref = torch.where((s > 0)[..., None], ref, torch.zeros_like(ref))
    err = (out.float() - ref).abs().max().item()
    lref = torch.where(s > 0, Lm + torch.log(s), torch.full_like(s, float("-inf")))
    lerr = (torch.nan_to_num(out_lse, neginf=0) - torch.nan_to_num(lref, neginf=0)).abs().max().item()
    return [] if (err < 2e-2 and lerr < 1e-4) else [f"O mismatch T{T} D{D}: {err} lse {lerr}"]


def main():
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dev = torch.device("cuda", local_rank)
    world = dist.get_world_size()
    g = int(os.environ.get("K31_DCPX_GROUP_SIZE", str(world)))
    assert world % g == 0, (world, g)
    group = dist.group.WORLD
    if g < world:
        # every rank creates every group (new_group is collective over the world)
        groups = [dist.new_group(list(range(i, i + g))) for i in range(0, world, g)]
        group = groups[rank // g]
        GROUP[0] = group
        SEED_OFF[0] = 7919 * (rank // g)
    # K31_DCPX_TEST_NW1: the 1-round window (default 256 = the decode wiring, whose
    # data the stale-refine / epoch-wrap check is built to drive; 512 is the wider
    # variant, where that check's T8 case takes no refine round)
    nw1 = int(os.environ.get("K31_DCPX_TEST_NW1", "256"))
    ex = DcpExchange(group, dev, cap=1536, cap1=256, one_round_window=nw1,
                     interleave=INTERLEAVE)
    assert ex.W == g and ex.rank == rank % g, (ex.W, ex.rank)
    if rank == 0:
        print(f"DCP groups of {g} ranks x {world // g}", flush=True)
    stats = torch.zeros(8, dtype=torch.int32, device=dev)
    V2_STATS[0] = torch.zeros(8, dtype=torch.int32, device=dev)
    failures = []
    cases = [
        ("normal", 1, 8, 200_000),
        ("normal", 4, 4, 60_000),
        ("hot_recent", 8, 4, 190_000),
        ("relu", 4, 8, 120_000),
        ("wide", 4, 4, 100_000),
        ("sink", 2, 4, 80_000),
        ("ties", 4, 4, 50_000),
        ("neg", 2, 8, 30_000),
        ("sample_high", 1, 4, 24_000),  # topk_v2 fine range rebased down (hot path)
        ("short", 8, 4, 4000),
        ("edge", 4, 4, 4000),
        ("normal", 64, 4, 190_000),
        ("hot_recent", 128, 4, 120_000),
        ("relu", 192, 4, 60_000),       # T = 768
        ("normal", 128, 8, 190_000),    # T = 1024 (> one wave at 1 CTA/row)
        ("hot_recent", 192, 8, 150_000),  # T = 1536
        ("short", 192, 8, 4000),        # T = 1536, select-all rows
        ("flat_rank0", 2, 4, 60_000),   # one rank holds > kTieStore ties to select
        ("hot_rank", 4, 4, 120_000),    # rank-skewed rows: topk_v2 CG round (one)
        ("hot_rank2", 4, 4, 120_000),   # rank-skewed, tau below the hot rank's theta: R2
        ("skew_a", 4, 4, 60_000),       # tau octaves wide: CG rounds (two)
        ("skew_b", 2, 4, 90_000),
        # K < context < W * 896 at IL 896: ranks without keys, tau low in the context
        ("normal", 1, 8, 2600),
        ("relu", 1, 8, 3000),
        # served-content robustness (hot-body re-theta, tie cut from the candidates)
        ("dense_overflow", 4, 4, 120_000),
        ("tie_cut", 4, 4, 120_000),
        ("bos64", 2, 8, 200_000),
        ("allequal", 2, 4, 60_000),
        ("neginf_tail", 2, 4, 90_000),
        ("widetie", 4, 4, 120_000),
        ("widetie_z", 2, 4, 200_000),
        ("widetie", 2, 4, 1_000_000),   # P > 256 blocks
        # Small-items shape: 384 rows (two CTAs per SM, second turn), long rows of up to 6 chunks
        ("normal", 48, 8, 800_000),
        ("hot_recent", 64, 8, 600_000),  # T = 512
    ]
    if os.environ.get("K31_DCPX_QUICK"):
        cases = cases[:3]
    if os.environ.get("K31_DCPX_ROWS"):
        # All-R sweep at served decode row counts (high-B decode: rows above one resident top-k
        # wave, B106+ at q8): K31_DCPX_ROWS="848,856,...,960" runs q8 served-context cases at each row count only,
        # on the ticket-walk kernel copy K31_DCPX_TK (0 = dev's topk_v2_kernel, 1 = the one-body rpt ticket kernel
        # the HT env serves, without publication), each vs the reference and the stock merge (tie rule).
        tk = int(os.environ.get("K31_DCPX_TK", "0"))
        ex.ext.set_topk_rowpipe_tk(tk)
        rows = [int(x) for x in os.environ["K31_DCPX_ROWS"].split(",")]
        assert all(r % 8 == 0 and r <= 1536 for r in rows), rows
        ils = [int(x) for x in os.environ.get("K31_DCPX_ILS", f"{INTERLEAVE}").split(",")]
        for il in ils:
            for r in rows:
                for j, (case, ctx) in enumerate((("normal", 190_000), ("hot_recent", 193_000),
                                                 ("dense_overflow", 120_000), ("widetie", 120_000))):
                    errs = check_topk(ex, case, r // 8, 8, ctx, 5000 + 7 * r + j, il, stats, stock=r <= 1024)
                    tag = f"ALLR topk tk{tk} R{r} {case} ctx{ctx} IL{il}"
                    if errs:
                        failures.append(tag + ": " + "; ".join(errs[:3]))
                    if rank == 0:
                        print(("FAIL " if errs else "ok   ") + tag, flush=True)
        ex.ext.set_topk_rowpipe_tk(0)
        fl = torch.tensor([len(failures)], device=dev)
        dist.all_reduce(fl)
        if failures:
            print(f"[rank {rank}] failures:\n  " + "\n  ".join(failures), flush=True)
        dist.barrier()
        if rank == 0:
            print("ALLR PASS" if int(fl) == 0 else f"ALLR FAILURES {int(fl)}", flush=True)
        dist.destroy_process_group()
        sys.exit(0 if int(fl) == 0 else 1)
    ils = [int(x) for x in os.environ.get("K31_DCPX_ILS", f"{INTERLEAVE},1").split(",")]
    for il in ils:
        for i, (case, B, q, ctx) in enumerate(cases):
            errs = check_topk(ex, case, B, q, ctx, 1000 + i, il, stats, stock=B * q <= 1024)
            tag = f"topk {case} B{B} q{q} ctx{ctx} IL{il}"
            if errs:
                failures.append(tag + ": " + "; ".join(errs[:3]))
            if rank == 0:
                print(("FAIL " if errs else "ok   ") + tag, flush=True)
    # edge-row lengths: DP-pad rows (0), around K, around the SMEM row (kNR x 512 x 8 = 36,864
    # local keys) and its chunk boundaries; 8 causal verify rows per request
    W = ex.W
    small = [0, 1, 7, K - 1, K, K + 1, K + 7, K + 8, W * K]
    bounds = [W * b + d for b in (36_864, 73_728, 110_592) for d in (-8, -4, 0, 4, 8)]
    # long rows' global sample with 4 groups in flight (small-items): the 4-group loop's exits (kCap + 3 / 4 / 7 / 8
    # sample strides of 32,768 local keys at 512 threads; 65,536 at 1024) and a 6-chunk row (212K local keys)
    sif = [W * b + d for b in (135_168, 167_936, 266_240, 299_008, 212_000) for d in (-8, -1, 0, 1, 8)]
    for il in ils:
        for case in ("normal", "relu", "allequal", "neginf_tail", "dense_overflow"):
            for j, cl in enumerate((small, bounds, sif)):
                errs = check_topk(ex, case, len(cl), 8, max(cl), 3000 + j, il, stats,
                                  stock=False, modes=_SIX_MODES[:2], ctx_list=cl)
                tag = f"topk edge lengths {('small', 'boundaries', 'sample in flight')[j]} {case} IL{il}"
                if errs:
                    failures.append(tag + ": " + "; ".join(errs[:3]))
                if rank == 0:
                    print(("FAIL " if errs else "ok   ") + tag, flush=True)
    # LS2: rows of >= 3 SMEM chunks at the 1024-thread variant (kCap = 5 x 1024 groups = 40,960 local
    # keys) take helper CTAs for chunks 1..; chunk-boundary lengths, few long rows (every helper free), 64-112 rows
    # (helpers run out: the leader scans the chunks without a slot), short rows next to them
    ls2_lists = (
        [W * b + d for b in (81_920, 122_880, 163_840) for d in (-8, -1, 0, 1, 8)],  # 120 rows
        [W * 183_000, W * 190_000 + 5, 4000, 60_000],                                # 32 rows
        [W * 183_000, W * 171_000] + [W * 30_000 + 7 * i for i in range(10)],         # 96 rows
        [W * 299_008 + 1] * 2 + [W * 59_000] * 12,                                    # 112 rows
    )
    for il in ils:
        for case in ("normal", "relu", "dense_overflow", "allequal", "neginf_tail"):
            for j, cl in enumerate(ls2_lists):
                errs = check_topk(ex, case, len(cl), 8, max(cl), 5000 + j, il, stats,
                                  stock=False, modes=_SIX_MODES[:2], ctx_list=cl)
                tag = f"topk LS2 split rows list{j} ({len(cl) * 8} rows) {case} IL{il}"
                if errs:
                    failures.append(tag + ": " + "; ".join(errs[:3]))
                if rank == 0:
                    print(("FAIL " if errs else "ok   ") + tag, flush=True)
    # the new tiers with one DCP rank late, each rank in turn
    for i, (case, B, q, ctx) in enumerate(
        [("dense_overflow", 4, 4, 120_000), ("tie_cut", 4, 4, 120_000), ("bos64", 2, 8, 200_000),
         ("widetie", 4, 4, 120_000), ("normal", 2, 8, 740_000)]  # last: LS2 split rows with a late peer
    ):
        errs = stress_v2_delayed(ex, case, B, q, ctx, 4000 + i, 1)
        tag = f"topk_v2 delayed rank x52 {case}"
        if errs:
            failures.append(tag + ": " + "; ".join(errs[:3]))
        if rank == 0:
            print(("FAIL " if errs else "ok   ") + tag, flush=True)
    errs = check_stale_refine(ex, INTERLEAVE, stats)
    if errs:
        failures.append("stale refine / epoch wrap: " + "; ".join(errs[:3]))
    if rank == 0:
        print(("FAIL " if errs else "ok   ") + "stale refine / epoch wrap", flush=True)
    for i, (case, B, q, ctx) in enumerate(
        [("normal", 4, 4, 150_000), ("ties", 4, 4, 120_000), ("relu", 8, 4, 90_000),
         ("neg", 2, 4, 400_000), ("hot_recent", 16, 4, 40_000)]
    ):
        errs = check_layouts(ex, case, B, q, ctx, 900 + i)
        tag = f"key paths (staged / streamed, aligned / odd rows) {case} B{B} q{q} ctx{ctx}"
        if errs:
            failures.append(tag + ": " + "; ".join(errs[:3]))
        if rank == 0:
            print(("FAIL " if errs else "ok   ") + tag, flush=True)
    for i, (B, q, ctx) in enumerate([(4, 4, 150_000), (16, 8, 60_000), (64, 4, 30_000)]):
        errs = check_slots(ex, B, q, ctx, 500 + i)
        tag = f"slots B{B} q{q} ctx{ctx}"
        if errs:
            failures.append(tag + ": " + "; ".join(errs[:3]))
        if rank == 0:
            print(("FAIL " if errs else "ok   ") + tag, flush=True)
    # repeated calls (epoch / parity / tag reuse), incl. launches with no merge row
    for it in range(300):
        if it % 50 == 0:
            errs = check_topk(ex, "normal", 2, 4, 30_000, 7 + it % 3, INTERLEAVE, stats, False)
        else:
            errs = []
            T = 8
            short = it % 7 == 3  # every row global_len <= K: only the row-0 token
            lg = torch.randn(T, 4096, device=dev).to(torch.bfloat16)
            Gl = torch.full((T,), 512 * ex.W if short else 4096 * ex.W, dtype=torch.int32, device=dev)
            Ll = torch.full((T,), 512 if short else 4096, dtype=torch.int32, device=dev)
            o = torch.empty(T, K, dtype=torch.int32, device=dev)
            c = torch.empty(T, dtype=torch.int32, device=dev)
            ex.topk_merge(lg, Ll, Gl, o, c, max_local_len=4096, one_round=it % 3 == 0,
                          window="center" if it % 2 else "top")
        if errs:
            failures.append(f"repeat {it}: {errs[:2]}")
    torch.cuda.synchronize()
    ex.check()
    if rank == 0:
        print("ok   repeated calls" if not failures else "", flush=True)
    # Serving spin limits: a peer that arrives 7 s late (past the kernels' 5 s
    # test/warmup default) must not trap under the serving limit or with none.
    import time

    for limit in (600.0, 0.0):
        ex.set_spin_timeout(limit)
        torch.cuda.synchronize()
        dist.barrier()
        # top-k: no collective before the kernel, so the peers spin while rank 0
        # sleeps on the host.
        T = 8
        lg = torch.randn(T, 4096, device=dev).to(torch.bfloat16)
        Gl = torch.full((T,), 4096 * ex.W, dtype=torch.int32, device=dev)
        Ll = torch.full((T,), 4096, dtype=torch.int32, device=dev)
        o = torch.empty(T, K, dtype=torch.int32, device=dev)
        c = torch.empty(T, dtype=torch.int32, device=dev)
        if rank == 0:
            time.sleep(7.0)
        ex.topk_merge(lg, Ll, Gl, o, c, max_local_len=4096)
        torch.cuda.synchronize()
        ex.check()
        total = c.sum().clone()
        dist.all_reduce(total, group=GROUP[0])
        errs = [] if int(total) == T * K else [f"late top-k count {int(total)}"]
        # O exchange: its data is local, so the late rank delays the kernel itself.
        if rank == W_LATE_SKEW_RANK:
            time.sleep(7.0)
        errs += check_o(ex, 8, 128, 77)
        torch.cuda.synchronize()
        ex.check()
        tag = f"late peer (7 s) under spin limit {limit:g} s"
        if errs:
            failures.append(tag + ": " + "; ".join(errs[:3]))
        if rank == 0:
            print(("FAIL " if errs else "ok   ") + tag, flush=True)
    ex.set_spin_timeout(5.0)
    for T in (1, 8, 64, 512, 1536):
        for D in (128, 512):
            errs = check_o(ex, T, D, T + D)
            if errs:
                failures.extend(errs)
            if rank == 0:
                print(("FAIL " if errs else "ok   ") + f"o_exchange T{T} D{D}", flush=True)
    dist.all_reduce(stats)
    dist.all_reduce(V2_STATS[0])
    if rank == 0:
        print("topk_v2 stats (rows: exchanged, one round, tie round, radix, select all, "
              "full-pass message): " + str(V2_STATS[0].tolist()[:6]), flush=True)
        from vllm.models.kimi_k3.nvidia.dsa_kernels.dcp_exchange.ops import STAT_NAMES

        print("stats (rows, summed over ranks): "
              + ", ".join(f"{n}={int(v)}" for n, v in zip(STAT_NAMES, stats.tolist())),
              flush=True)
    fl = torch.tensor([len(failures)], device=dev)
    dist.all_reduce(fl)
    if failures:
        print(f"[rank {rank}] failures:\n  " + "\n  ".join(failures), flush=True)
    dist.barrier()
    if rank == 0:
        print("ALL PASS" if int(fl) == 0 else f"FAILURES {int(fl)}", flush=True)
    dist.destroy_process_group()
    sys.exit(0 if int(fl) == 0 else 1)


if __name__ == "__main__":
    main()
