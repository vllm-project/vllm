# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""The node group is this tree's node_tp.NodeTp (the KDA in_proj node path is always the free mode here, so
K31_MKDEP_TP4 is not needed: K31_MKDEP_R2D=1 alone turns R2d on in the DEP decode of a P/D decode instance), the
R2d core is PreparedKda with persistent_scan (as DepKda's), the o_proj input quantizer is FlashInfer's
(`_mx_quant_x`), and the KDA core writes o_proj's MXFP8 input with this tree's swizzled-scale switch.

DEP-ENG R2d (opt-in, needs K31_MKDEP_TP4): the whole KDA layer TP4 over the node's P = 4 DEP ranks inside the
DEP decode step.

Per KDA layer, member m of the node group (FULL-graph verify steps, every member at the same padded rows S):
  x all-gather + fused MXFP8 quant (R2a) -> shard in_proj [P*S, 12448] (R2a, no scatter back: the shard IS this
  member's 24 heads of q, k, v, g, f_a, beta for every node row) -> KDA core on 24 heads x P*n requests (n = S / q)
  with the MXFP8 o_proj input written by the core -> o_proj row-parallel [P*S, 3072] x [3072, 7168] (this member's
  K slice) -> node reduce-scatter (FP32 member-order sum, one BF16 rounding: node_x.NodeReduceScatter) -> [S, 7168].
  MLA / DSA layers stay DP.

  K31_MKDEP_R2D=probe   TIMING PROBE. The core runs on a member-local state region [1 + P*R, 24, 128, 128] (+ conv
                        state and RecoverSSM records, R = K31_MKDEP_R2D_ROWS // q requests per member) indexed by
                        node row (1 + o*R + i for owner o's row i), NOT the requests' real state: the outputs are
                        numerically wrong. Per-step metadata is derived from the member's own (accepted counts and
                        pending replays of its own row i stand in for every owner's row i). It measures the in-server
                        step time of the R2d chain (real exchanges, real cross-rank skew) before the serving state
                        machine is built (dep_eng.md s2: state placement, node metadata exchange, admission scatter,
                        RecoverSSM records / flushes, non-FULL steps). Never serve it for quality: logprobs are
                        garbage by construction. Steps above K31_MKDEP_R2D_ROWS rows (or n < 4 requests: the core's
                        flush keys) run R2a.
  K31_MKDEP_R2D=1       EXACT v0 (dep_eng.md s2e). The KDA state of owner o's request in request-state slot r lives in
                        every member's symmetric region at node slot 1 + o*R + r (R = max_num_seqs; member m holds heads
                        24m..). A request starts "fresh" (RecoverSSM add_request: its state is in the owner's pool page,
                        written by a local prefill or a PD landing); site 0 of its first R2d step pushes every layer's
                        four head shards into the members' regions (state + conv state; records need no copy: a fresh
                        request has no pending replay), then one in-graph exchange gives every member the node rows'
                        request slots, accepted counts and pending replays. Every FULL verify step at <= R2D_ROWS rows runs
                        R2d (fused RecoverSSM at every n: FUSED_ITEMS[24] = 96); align-mode eager commits are off (decode-
                        time boundary checkpoints are never reused under AgentX; they would fold accepted tokens into the
                        stale owner page). LIMITS (v0): a resident request must never run a non-FULL step or a FULL step
                        above R2D_ROWS rows (no gather-back yet: the stock path would read its stale owner page; counted
                        in `stale_steps`, logged); the pool page is still held (memory double-counted, s2e item 6).
  K31_MKDEP_R2D_OFREE   (EXACT; default 1) free the full TP1 o_proj weights once the node shards are built (-66 MB per
                        KDA layer, -4.5 GB per GPU): the shards live in symmetric memory and every stock / TP1 o_proj
                        call (PIECEWISE / eager steps, FULL steps above R2D_ROWS) re-assembles the layer's full weight
                        from the four members' shards (one-sided NVLink reads, 66 MB per layer; graph-safe) and runs
                        the stock MXFP8 GEMM on it: bitwise the stock o_proj (build check). R = max_num_seqs sizes the
                        node regions (139 MB per node slot, (1 + 4R) slots per member): keep R2d pools at the
                        max_num_seqs they need (HT3 DEP28 C=1088 peaks at B17 per rank; 24 -> 13.5 GB per member).
  K31_R2D_KFREE=1       (EXACT, opt-in; D pools) release a resident request's KDA pool blocks.
                        After a request's first R2d push its KDA state lives in the regions (v0 semantics); `_meta_kernel`
                        then also sets its `kfree` flag, the runner reports it in that step's ModelRunnerOutput, and
                        the scheduler frees its KDA-group blocks (MambaManager.k31_kfree_release) and stops allocating
                        them. From the step after the push, every metadata state index of a kfree row is its slot's
                        scratch block (one scheduler-reserved block id per request slot, `kfree_substitute`), and the
                        align pre / post copies skip it, so nothing addresses a released page. Non-R2d steps (stock /
                        PIECEWISE / eager): each KDA layer gathers its scheduled kfree rows' shards into the scratch
                        block (`stock_layer`), runs the stock forward there, and pushes them back (`stock_layer_done`):
                        the request stays resident. Same copies as v0.3's gather-back into the home page (Q1); refused
                        (logged, never activated) with K31_S24FM=1 or a FULL graph size R2d does not serve.
                        With K31_R2D_PULLALL (default) the all-layer pull at site 0
                        skips kfree rows: KV cache groups alias block bytes, so one scratch block per slot can hold
                        only one layer at a time. Site 0 holds the kfree spec rows' pending replays (the groups'
                        deferred flushes then skip them), and each layer's hook gathers its kfree rows into the scratch
                        block and folds that one layer (`kf_fold`: the group's flush kernels on a single-layer view);
                        the held counts are released after the last KDA layer. Bitwise PULLALL's semantics, R = mns.
  K31_R2D_NMAX=64       (EXACT, opt-in; default 32 = int-95) node-row exchange words per
                        field: the `_meta_kernel` NW (a Triton tl.arange extent, so a power of two >= 16) and the
                        mailbox / slots / rr / acc sizes. It must be >= the R2d requests per member, K31_MKDEP_R2D_ROWS
                        // q (checked at build: with NW < n the exchange would silently drop rows NW..n-1). 64 lets a
                        D at --max-num-seqs 33-64 run R2d on every FULL verify step (K31_MKDEP_R2D_ROWS = q x mns, FULL
                        captures to q x mns): without it B33+ runs R2a (+37 ms per step with OFREE re-assembly).
                        Rows <= 32 run the same metadata exchange (masked lanes past n), so their outputs are bitwise.
"""

import os
from types import SimpleNamespace

import torch

from vllm import envs
from vllm.logger import init_logger

logger = init_logger(__name__)

MODE = os.environ.get("K31_MKDEP_R2D", "0")
ROWS = int(os.environ.get("K31_MKDEP_R2D_ROWS", "120") or 120)
D = 128
# Bitwise-irrelevant here (probe); fastest cute-dsl tactics of the [P*S, 3072] x [3072, 7168] row-parallel o_proj
# (MK-DEP2 oproj_tp4.py, read flush, us: 216 rows 12.9, 312 rows 13.0, 384 rows 14.9).
OPROJ_TACTICS = (
    (216, ((128, 128), (1, 2), False, True, 1)),
    (312, ((128, 192), (4, 1), True, True, 1)),
    (1 << 20, ((128, 192), (1, 2), False, True, 1)),
)
# SLOPE (opt-in K31_SLOPE_R2DTAC=1): ((128, 192), (1, 2), False, True, 1) is not a valid
# tactic above 384 rows, so every R2d step at B17-B24 (408-576 rows) ran tactic_mm's untuned cute-dsl default
# ("not valid, default" at startup; in situ 20.1-20.4 us vs 16.7 at 384 rows). Every listed tactic below is bitwise
# the default's output (1 GPU, slope lease 1130-105536-...-ioj): (128, 192) (2, 1) 14.98 us at 360-504 rows,
# (128, 128) (1, 1) 17.02 at 528-576. Rows <= 384 keep the served (valid) entries.
if os.environ.get("K31_SLOPE_R2DTAC", "0") == "1":
    OPROJ_TACTICS = OPROJ_TACTICS[:2] + (
        (384, ((128, 192), (1, 2), False, True, 1)),
        (504, ((128, 192), (2, 1), False, False, 1)),
        (1 << 20, ((128, 128), (1, 1), False, False, 1)),
    )
# SLOPE4 (opt-in K31_SLOPE4_CLIFF=1): above 640 rows (B27-B32) the last tile walks 6+
# 128-token tiles x 56 = 336+ tiles (3 rounds on 152 SMs): 22.2-23.3 us at 672-768 rows vs 19.07 for
# ((256, 192), (2, 1)) (3 token tiles x 38 = 114). Listed and bitwise the served output at 672 / 720 / 768 rows (lease
# 1130-132210-slope3-r2dtac2-0sm); at 600 / 624 rows the served (128, 128) (1, 1) is already the fastest (16.99 us).
if os.environ.get("K31_SLOPE4_CLIFF", "0") == "1":
    OPROJ_TACTICS = tuple((640 if hi == 1 << 20 else hi, t) for hi, t in OPROJ_TACTICS) + (
        (1 << 20, ((256, 192), (2, 1), False, False, 1)),
    )

# As node_tp.SHARD_TACTICS: chosen by the time of the whole layer chain. Same bits.
if envs.K31_R2D_KDA_FAST:
    OPROJ_TACTICS = (
        (240, ((256, 128), (2, 1), False, False, 1)),
        *(entry for entry in OPROJ_TACTICS if 240 < entry[0] <= 384),
        (512, ((256, 192), (2, 1), False, False, 1)),
        *(entry for entry in OPROJ_TACTICS if entry[0] > 512),
    )


EXACT = MODE == "1"
OFREE = EXACT and os.environ.get("K31_MKDEP_R2D_OFREE", "1") not in ("", "0")
KFREE = EXACT and os.environ.get("K31_R2D_KFREE", "0") not in ("", "0")
# K31_R2D_KFREE_WARM (default on; boot only): compile the KFREE hold / push / release Triton kernels at boot
# (`_Node.kf_warm`; no-op launches); "0" = compile on first use, as int-93.
KFREE_WARM = os.environ.get("K31_R2D_KFREE_WARM", "1") not in ("", "0")
# K31_R2D_KFREE_STRICT=1: raise on the first guard hit (default: log it).
KFREE_STRICT = os.environ.get("K31_R2D_KFREE_STRICT", "0") not in ("", "0")
# K31_R2D_KFREE_POISON=1 (RIG ONLY: no KV connector, no prefix sharing): when a request is reported, NaN-fill its
# home pages (state + conv, every KDA layer) before the scheduler can reuse them, so any read of a released page
# shows up as NaN / divergent logprobs.
KFREE_POISON = os.environ.get("K31_R2D_KFREE_POISON", "0") not in ("", "0")
# KFREE activation state: "unsafe" (a reason: never activates), "on" (scratch bound), "ctx" (the align copy context).
_KF: dict = {"unsafe": None, "on": False, "ctx": None, "reports": 0, "bad": [0, 0, 0], "log_t": 0.0, "steps": 0,
             "dummy": False}
# R2D-FLUSH (default 1): a stock step gathers back EVERY layer at its first KDA layer (each
# into the current blocks of its own KV cache group), before any deferred RecoverSSM flush runs. v0.3 (0) pulled each
# layer at its own forward, but a KV cache group's flush (`KDARecoverSSMDeferred.flush`, at the group's first KDA layer)
# folds the pending replays of every layer of the group at once: every later layer of the group was then overwritten by
# its unfolded region shards and verified without the last step's accepted tokens.
PULLALL = os.environ.get("K31_R2D_PULLALL", "1") not in ("", "0")
# Debug (default off; host syncs): count, per stock step, the layers whose resident rows are gathered back AFTER their
# KV cache group's deferred RecoverSSM flush already ran this step (the v0.3 hazard; 0 with K31_R2D_PULLALL=1).
FLUSH_PROBE = os.environ.get("K31_R2D_FLUSH_PROBE", "0") not in ("", "0")
SENT = -0x80000000
NMAX = int(os.environ.get("K31_R2D_NMAX", "32") or 32)  # node-row exchange words per field (>= R2D_ROWS // q)
assert NMAX >= 16 and NMAX & (NMAX - 1) == 0, f"K31_R2D_NMAX={NMAX}: needs a power of two >= 16 (Triton tl.arange)"


def enabled(node) -> bool:
    return node is not None and MODE in ("probe", "1")


def exact() -> bool:
    return EXACT and bool(_NODE)


def mark_fresh(req_index: int) -> None:
    """RecoverSSM add_request hook: request-state slot `req_index` now holds a new (or resumed) request whose state
    is in this owner's pool page."""
    if _NODE:
        _NODE[0].fresh[req_index].fill_(1)
        _NODE[0].resident[req_index].fill_(0)  # the slot's previous occupant's region shards are dead
        if _NODE[0].kfree is not None:
            _NODE[0].kfree[req_index].fill_(0)  # KFREE: the new occupant owns real pool blocks until its first push


def mark_removed(req_index: int) -> None:
    """v2 runner remove_request hook (finish / preemption): request-state slot `req_index` holds no request, so no
    gather-back may write its (stale) home block, which the scheduler may already have handed to another request."""
    if _NODE:
        _NODE[0].resident[req_index].fill_(0)
        _NODE[0].fresh[req_index].fill_(0)
        if _NODE[0].kfree is not None:
            _NODE[0].kfree[req_index].fill_(0)
            _NODE[0].kf_slot.pop(req_index, None)


def mark_slot(req_index: int, req_id: str) -> None:
    """v2 runner add_request hook (KFREE): request-state slot `req_index` now holds `req_id` (a new incarnation)."""
    if _NODE and _NODE[0].kfree is not None:
        nx = _NODE[0]
        nx.kf_seq += 1
        nx.kf_slot[req_index] = (req_id, nx.kf_seq)


try:
    import triton
    import triton.language as tl

    @triton.jit
    def _seg(j, P: tl.constexpr):
        return j // 6, j % 6

    @triton.jit
    def _xfer_kernel(rows_ptr, nrows, fresh_ptr, resident_ptr, home_ptr, blk_tab, blk_strides, page_tab, page_sb,
                     conv_tab, conv_sb, corr_tab, kg_tab, rg_state, rg_conv, rg_corr, rg_kg, fence_ptr, slot_base,
                     NL, HSZ, CTH, CRS, KGS, PULL: tl.constexpr, P: tl.constexpr, BLOCK: tl.constexpr):
        """PULL=False (push): fresh live rows' owner-page shards -> every member's region (and the home table);
        PULL=True (gather-back): resident rows' region shards -> the owner page at its home block + owner records.
        Segments per (row, layer, member): 0 state, 1-3 conv thirds, 4 correction, 5 key_gate (int32 words)."""
        i = tl.program_id(0)
        lay = tl.program_id(1)
        j = tl.program_id(2)
        if i < nrows:
            r = tl.load(rows_ptr + i)
            if r >= 0:
                go = 0
                b = tl.zeros([], tl.int64)
                if PULL:  # resident AND not fresh: a fresh slot's truth is already its owner page
                    go = tl.load(resident_ptr + r) * (tl.load(fresh_ptr + r) == 0).to(tl.int32)
                    b = tl.load(home_ptr + r * NL + lay).to(tl.int64)
                else:
                    braw = tl.load(blk_tab + lay)
                    if braw != 0:  # 0: layer not bound yet (eager before capture)
                        b = tl.load(braw.to(tl.pointer_type(tl.int32)) + i * tl.load(blk_strides + lay)).to(tl.int64)
                        if j == 0:
                            tl.store(home_ptr + r * NL + lay, b.to(tl.int32))
                        go = tl.load(fresh_ptr + r)
                if (go != 0) & (b > 0):
                    m = j // 6
                    c = j % 6
                    slot = (slot_base + r).to(tl.int64)
                    if c == 0:
                        pg = tl.load(page_tab + lay).to(tl.pointer_type(tl.int32)) + b * tl.load(page_sb + lay) + m * HSZ
                        rg = tl.load(rg_state + m * NL + lay).to(tl.pointer_type(tl.int32)) + slot * HSZ
                        n = HSZ
                    elif c < 4:
                        sct = c - 1
                        pg = tl.load(conv_tab + lay).to(tl.pointer_type(tl.int32)) + b * tl.load(conv_sb + lay) + (sct * P + m) * CTH
                        rg = tl.load(rg_conv + m * NL + lay).to(tl.pointer_type(tl.int32)) + slot * (3 * CTH) + sct * CTH
                        n = CTH
                    elif c == 4:
                        pg = tl.load(corr_tab + lay).to(tl.pointer_type(tl.int32)) + (r.to(tl.int64) * P + m) * CRS
                        rg = tl.load(rg_corr + m * NL + lay).to(tl.pointer_type(tl.int32)) + (slot - 1) * CRS
                        n = CRS
                    else:
                        pg = tl.load(kg_tab + lay).to(tl.pointer_type(tl.int32)) + (r.to(tl.int64) * P + m) * KGS
                        rg = tl.load(rg_kg + m * NL + lay).to(tl.pointer_type(tl.int32)) + (slot - 1) * KGS
                        n = KGS
                    for off in range(0, n, BLOCK):
                        idx = off + tl.arange(0, BLOCK)
                        mk = idx < n
                        if PULL:
                            tl.store(pg + idx, tl.load(rg + idx, mask=mk, volatile=True), mask=mk)
                        else:
                            tl.store(rg + idx, tl.load(pg + idx, mask=mk), mask=mk)
                    tl.atomic_add(fence_ptr, 0, sem="release", scope="sys")

    @triton.jit
    def _pulled_kernel(rows_ptr, nrows, fresh_ptr, resident_ptr, NW: tl.constexpr):
        k = tl.arange(0, NW)
        mk = k < nrows
        r = tl.load(rows_ptr + k, mask=mk, other=-1)
        live = mk & (r >= 0)
        was = tl.load(resident_ptr + tl.maximum(r, 0), mask=live, other=0)
        fr = tl.load(fresh_ptr + tl.maximum(r, 0), mask=live, other=1)
        hit = live & (was != 0) & (fr == 0)
        tl.store(resident_ptr + tl.maximum(r, 0), tl.zeros([NW], tl.int32), mask=hit)
        tl.store(fresh_ptr + tl.maximum(r, 0), tl.full([NW], 1, tl.int32), mask=hit)

    @triton.jit
    def _pull_layer_kernel(rr_ptr, blk_ptr, blk_stride, n, fresh_ptr, resident_ptr, home_ptr, page_tab, page_sb,
                           conv_tab, conv_sb, corr_tab, kg_tab, rg_state, rg_conv, rg_corr, rg_kg, fence_ptr, slot_base,
                           lay, NL, HSZ, CTH, CRS, KGS, P: tl.constexpr, BLOCK: tl.constexpr, NW: tl.constexpr):
        """v0.3 gather-back of ONE layer before its stock / TP1 forward: every resident, non-fresh request slot r back
        into its CURRENT block for this layer (the step's block of its spec row: the runner may have moved the state
        block at an align-mode boundary this very step), else its home block (not scheduled / non-spec row)."""
        r = tl.program_id(0)
        j = tl.program_id(1)
        k = tl.arange(0, NW)
        mk = k < n
        rrv = tl.load(rr_ptr + k, mask=mk, other=-1)
        hit = mk & (rrv == r)
        bv = tl.load(blk_ptr + k.to(tl.int64) * blk_stride, mask=hit, other=0)
        cur = tl.max(tl.where(hit, bv, -1), axis=0)
        go = tl.load(resident_ptr + r) * (tl.load(fresh_ptr + r) == 0).to(tl.int32)
        b = tl.where(cur >= 0, cur, tl.load(home_ptr + r * NL + lay)).to(tl.int64)
        if (go != 0) & (b > 0):
            if j == 0:
                tl.store(home_ptr + r * NL + lay, b.to(tl.int32))
            m = j // 6
            c = j % 6
            slot = (slot_base + r).to(tl.int64)
            if c == 0:
                pg = tl.load(page_tab + lay).to(tl.pointer_type(tl.int32)) + b * tl.load(page_sb + lay) + m * HSZ
                rg = tl.load(rg_state + m * NL + lay).to(tl.pointer_type(tl.int32)) + slot * HSZ
                nn = HSZ
            elif c < 4:
                sct = c - 1
                pg = tl.load(conv_tab + lay).to(tl.pointer_type(tl.int32)) + b * tl.load(conv_sb + lay) + (sct * P + m) * CTH
                rg = tl.load(rg_conv + m * NL + lay).to(tl.pointer_type(tl.int32)) + slot * (3 * CTH) + sct * CTH
                nn = CTH
            elif c == 4:
                pg = tl.load(corr_tab + lay).to(tl.pointer_type(tl.int32)) + (r.to(tl.int64) * P + m) * CRS
                rg = tl.load(rg_corr + m * NL + lay).to(tl.pointer_type(tl.int32)) + (slot - 1) * CRS
                nn = CRS
            else:
                pg = tl.load(kg_tab + lay).to(tl.pointer_type(tl.int32)) + (r.to(tl.int64) * P + m) * KGS
                rg = tl.load(rg_kg + m * NL + lay).to(tl.pointer_type(tl.int32)) + (slot - 1) * KGS
                nn = KGS
            for off in range(0, nn, BLOCK):
                idx = off + tl.arange(0, BLOCK)
                mm = idx < nn
                tl.store(pg + idx, tl.load(rg + idx, mask=mm, volatile=True), mask=mm)
            tl.atomic_add(fence_ptr, 0, sem="release", scope="sys")

    @triton.jit
    def _meta_kernel(rr_ptr, acc_ptr, pend_ptr, fresh_ptr, resident_ptr, box_self, peer_boxes, member, n, out_slots, out_rr, out_acc,
                     out_pend, kfree_ptr, kon_ptr, R: tl.constexpr, P: tl.constexpr, NW: tl.constexpr,
                     KF: tl.constexpr = False):
        o = tl.program_id(0)
        k = tl.arange(0, NW)
        mk = k < n
        sent = tl.full([NW], -2147483648, tl.int32)
        rr = tl.load(rr_ptr + k, mask=mk, other=-1)
        acc = tl.load(acc_ptr + k, mask=mk, other=0)
        live = mk & (rr >= 0)
        pend = tl.load(pend_ptr + tl.maximum(rr, 0), mask=live, other=0)
        dst = tl.load(peer_boxes + o).to(tl.pointer_type(tl.int32)) + member * (3 * NW)
        tl.store(dst + k, rr, mask=mk)
        tl.store(dst + NW + k, acc, mask=mk)
        tl.store(dst + 2 * NW + k, pend, mask=mk)
        if o == 0:  # this member's pushed rows are resident from now on (the push kernel ran before this one)
            tl.store(fresh_ptr + tl.maximum(rr, 0), tl.zeros([NW], tl.int32), mask=live)
            tl.store(resident_ptr + tl.maximum(rr, 0), tl.full([NW], 1, tl.int32), mask=live)
            if KF:  # K31_R2D_KFREE (once bound): their pool pages are dead from now on, the scheduler may free them
                kon = tl.load(kon_ptr)
                tl.store(kfree_ptr + tl.maximum(rr, 0), tl.zeros([NW], tl.int32) + kon, mask=live & (kon != 0))
        src = box_self + o * (3 * NW)
        a = tl.load(src + k, mask=mk, other=0, volatile=True)
        b = tl.load(src + NW + k, mask=mk, other=0, volatile=True)
        c = tl.load(src + 2 * NW + k, mask=mk, other=0, volatile=True)
        wait = tl.sum((((a == sent) | (b == sent) | (c == sent)) & mk).to(tl.int32), axis=0)
        while wait > 0:
            a = tl.load(src + k, mask=mk, other=0, volatile=True)
            b = tl.load(src + NW + k, mask=mk, other=0, volatile=True)
            c = tl.load(src + 2 * NW + k, mask=mk, other=0, volatile=True)
            wait = tl.sum((((a == sent) | (b == sent) | (c == sent)) & mk).to(tl.int32), axis=0)
        tl.store(src + k, sent, mask=mk)
        tl.store(src + NW + k, sent, mask=mk)
        tl.store(src + 2 * NW + k, sent, mask=mk)
        pos = o * n + k
        ok = a >= 0
        tl.store(out_slots + pos, tl.where(ok, 1 + o * R + a, 0), mask=mk)
        tl.store(out_rr + pos, tl.where(ok, o * R + a, -1), mask=mk)
        tl.store(out_acc + pos, b, mask=mk)
        tl.store(out_pend + tl.where(ok, o * R + a, P * R), c, mask=mk & ok)

    # ------------------------------------------------------------------ K31_R2D_KFREE
    @triton.jit
    def _kf_subst_kernel(al_ptr, s0, s1, s2, idx_ptr, n, kfree_ptr, scr_ptr, G: tl.constexpr, S: tl.constexpr,
                         BG: tl.constexpr, BS: tl.constexpr, BLOCK: tl.constexpr):
        """Every aligned Mamba state index [G, rows, S] of a kfree row (batch row i -> request slot idx[i]) becomes
        its slot's scratch block: no metadata of a later step names a released page."""
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mi = i < n
        r = tl.load(idx_ptr + i, mask=mi, other=-1)
        live = mi & (r >= 0)
        kf = tl.load(kfree_ptr + tl.maximum(r, 0), mask=live, other=0)
        hit = live & (kf != 0)
        sc = tl.load(scr_ptr + tl.maximum(r, 0), mask=hit, other=0)
        g = tl.arange(0, BG)
        sl = tl.arange(0, BS)
        ptr = al_ptr + g[:, None, None] * s0 + i[None, :, None].to(tl.int64) * s1 + sl[None, None, :] * s2
        msk = (g[:, None, None] < G) & hit[None, :, None] & (sl[None, None, :] < S)
        tl.store(ptr, tl.broadcast_to(sc[None, :, None], (BG, BLOCK, BS)), mask=msk)

    @triton.jit
    def _kf_pull_layer_kernel(rr_ptr, blk_ptr, blk_stride, n, fresh_ptr, resident_ptr, home_ptr, kfree_ptr, scr_ptr,
                              inv_ptr, nblk, sched_ptr, bad_ptr, page_tab, page_sb, conv_tab, conv_sb, corr_tab,
                              kg_tab, rg_state, rg_conv, rg_corr, rg_kg, fence_ptr, slot_base, lay, NL, HSZ, CTH, CRS,
                              KGS, P: tl.constexpr, BLOCK: tl.constexpr, NW: tl.constexpr):
        """`_pull_layer_kernel` under KFREE. Non-kfree resident rows: unchanged (their current block, else home). Kfree
        rows: only if this step's metadata names their scratch block (`sched`, any row kind), into that block (never
        the home block: it was released); unscheduled kfree rows stay in the regions. Guards (bad_ptr): [0] a kfree
        spec row whose metadata block is not its scratch block, [1] a non-kfree spec row whose metadata block is a
        scratch block."""
        r = tl.program_id(0)
        j = tl.program_id(1)
        k = tl.arange(0, NW)
        mk = k < n
        rrv = tl.load(rr_ptr + k, mask=mk, other=-1)
        hit = mk & (rrv == r)
        bv = tl.load(blk_ptr + k.to(tl.int64) * blk_stride, mask=hit, other=0)
        cur = tl.max(tl.where(hit, bv, -1), axis=0)
        kf = tl.load(kfree_ptr + r)
        sc = tl.load(scr_ptr + r)
        go = tl.load(resident_ptr + r) * (tl.load(fresh_ptr + r) == 0).to(tl.int32)
        b_std = tl.where(cur >= 0, cur, tl.load(home_ptr + r * NL + lay))
        b = tl.where(kf != 0, tl.where(tl.load(sched_ptr + r) != 0, sc, 0), b_std).to(tl.int64)
        if j == 0:
            if (kf != 0) & (cur >= 0) & (cur != sc):
                tl.atomic_add(bad_ptr + 0, 1)
            if (kf == 0) & (cur > 0) & (cur < nblk):
                if tl.load(inv_ptr + cur) != 0:
                    tl.atomic_add(bad_ptr + 1, 1)
        if (go != 0) & (b > 0):
            if (j == 0) & (kf == 0):
                tl.store(home_ptr + r * NL + lay, b.to(tl.int32))
            m = j // 6
            c = j % 6
            slot = (slot_base + r).to(tl.int64)
            if c == 0:
                pg = tl.load(page_tab + lay).to(tl.pointer_type(tl.int32)) + b * tl.load(page_sb + lay) + m * HSZ
                rg = tl.load(rg_state + m * NL + lay).to(tl.pointer_type(tl.int32)) + slot * HSZ
                nn = HSZ
            elif c < 4:
                sct = c - 1
                pg = tl.load(conv_tab + lay).to(tl.pointer_type(tl.int32)) + b * tl.load(conv_sb + lay) + (sct * P + m) * CTH
                rg = tl.load(rg_conv + m * NL + lay).to(tl.pointer_type(tl.int32)) + slot * (3 * CTH) + sct * CTH
                nn = CTH
            elif c == 4:
                pg = tl.load(corr_tab + lay).to(tl.pointer_type(tl.int32)) + (r.to(tl.int64) * P + m) * CRS
                rg = tl.load(rg_corr + m * NL + lay).to(tl.pointer_type(tl.int32)) + (slot - 1) * CRS
                nn = CRS
            else:
                pg = tl.load(kg_tab + lay).to(tl.pointer_type(tl.int32)) + (r.to(tl.int64) * P + m) * KGS
                rg = tl.load(rg_kg + m * NL + lay).to(tl.pointer_type(tl.int32)) + (slot - 1) * KGS
                nn = KGS
            for off in range(0, nn, BLOCK):
                idx = off + tl.arange(0, BLOCK)
                mm = idx < nn
                tl.store(pg + idx, tl.load(rg + idx, mask=mm, volatile=True), mask=mm)
            tl.atomic_add(fence_ptr, 0, sem="release", scope="sys")

    @triton.jit
    def _kf_push_layer_kernel(sched_ptr, kfree_ptr, scr_ptr, page_tab, page_sb, conv_tab, conv_sb, corr_tab, kg_tab,
                              rg_state, rg_conv, rg_corr, rg_kg, fence_ptr, slot_base, lay, NL, HSZ, CTH, CRS, KGS,
                              P: tl.constexpr, BLOCK: tl.constexpr):
        """KFREE push-back after a layer's stock forward: every scheduled kfree row's scratch-block shards (state, conv)
        and owner records back into every member's region (the `_xfer_kernel` push with the scratch block as the page):
        the request stays resident, so the next R2d step reads the regions as after one of its own steps."""
        r = tl.program_id(0)
        j = tl.program_id(1)
        sched = tl.load(sched_ptr + r)
        kf = tl.load(kfree_ptr + r)
        b = tl.load(scr_ptr + r).to(tl.int64)
        if (sched != 0) & (kf != 0) & (b > 0):
            m = j // 6
            c = j % 6
            slot = (slot_base + r).to(tl.int64)
            if c == 0:
                pg = tl.load(page_tab + lay).to(tl.pointer_type(tl.int32)) + b * tl.load(page_sb + lay) + m * HSZ
                rg = tl.load(rg_state + m * NL + lay).to(tl.pointer_type(tl.int32)) + slot * HSZ
                nn = HSZ
            elif c < 4:
                sct = c - 1
                pg = tl.load(conv_tab + lay).to(tl.pointer_type(tl.int32)) + b * tl.load(conv_sb + lay) + (sct * P + m) * CTH
                rg = tl.load(rg_conv + m * NL + lay).to(tl.pointer_type(tl.int32)) + slot * (3 * CTH) + sct * CTH
                nn = CTH
            elif c == 4:
                pg = tl.load(corr_tab + lay).to(tl.pointer_type(tl.int32)) + (r.to(tl.int64) * P + m) * CRS
                rg = tl.load(rg_corr + m * NL + lay).to(tl.pointer_type(tl.int32)) + (slot - 1) * CRS
                nn = CRS
            else:
                pg = tl.load(kg_tab + lay).to(tl.pointer_type(tl.int32)) + (r.to(tl.int64) * P + m) * KGS
                rg = tl.load(rg_kg + m * NL + lay).to(tl.pointer_type(tl.int32)) + (slot - 1) * KGS
                nn = KGS
            for off in range(0, nn, BLOCK):
                idx = off + tl.arange(0, BLOCK)
                mm = idx < nn
                tl.store(rg + idx, tl.load(pg + idx, mask=mm), mask=mm)
            tl.atomic_add(fence_ptr, 0, sem="release", scope="sys")

    @triton.jit
    def _kf_pulled_kernel(rows_ptr, nrows, fresh_ptr, resident_ptr, kfree_ptr, NW: tl.constexpr):
        """`_pulled_kernel` under KFREE: kfree rows stay resident (pushed back per layer)."""
        k = tl.arange(0, NW)
        mk = k < nrows
        r = tl.load(rows_ptr + k, mask=mk, other=-1)
        live = mk & (r >= 0)
        was = tl.load(resident_ptr + tl.maximum(r, 0), mask=live, other=0)
        fr = tl.load(fresh_ptr + tl.maximum(r, 0), mask=live, other=1)
        kf = tl.load(kfree_ptr + tl.maximum(r, 0), mask=live, other=0)
        hit = live & (was != 0) & (fr == 0) & (kf == 0)
        tl.store(resident_ptr + tl.maximum(r, 0), tl.zeros([NW], tl.int32), mask=hit)
        tl.store(fresh_ptr + tl.maximum(r, 0), tl.full([NW], 1, tl.int32), mask=hit)

    @triton.jit
    def _kf_mark_kernel(idx_ptr, stride, n, inv_ptr, nblk, kfree_ptr, sched_ptr, bad_ptr, BLOCK: tl.constexpr):
        """The request slots a stock step schedules (any row kind) among the kfree rows: a state index that is a
        scratch block names its slot (inv = slot + 1). Guard [2]: a scratch block whose slot is not kfree (a stale
        substitution, or a scratch block handed to a request)."""
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mi = i < n
        b = tl.load(idx_ptr + i.to(tl.int64) * stride, mask=mi, other=0)
        ok = mi & (b > 0) & (b < nblk)
        s1 = tl.load(inv_ptr + tl.where(ok, b, 0), mask=ok, other=0)
        hit = ok & (s1 > 0)
        kf = tl.load(kfree_ptr + tl.maximum(s1 - 1, 0), mask=hit, other=0)
        tl.store(sched_ptr + tl.maximum(s1 - 1, 0), tl.full([BLOCK], 1, tl.int32), mask=hit & (kf != 0))
        cnt = tl.sum((hit & (kf == 0)).to(tl.int32), axis=0)
        if cnt > 0:
            tl.atomic_add(bad_ptr + 2, cnt)

    @triton.jit
    def _kf_poison_kernel(rows_ptr, home_ptr, page_tab, page_sb, conv_tab, conv_sb, NL, NS, NC,
                          BLOCK: tl.constexpr):
        """K31_R2D_KFREE_POISON: NaN over request slot rows[i]'s home page of layer `lay` (state NS + conv NC words)."""
        i = tl.program_id(0)
        lay = tl.program_id(1)
        r = tl.load(rows_ptr + i)
        b = tl.load(home_ptr + r * NL + lay).to(tl.int64)
        if b > 0:
            nan = tl.full([BLOCK], 2143289344, tl.int32)
            pg = tl.load(page_tab + lay).to(tl.pointer_type(tl.int32)) + b * tl.load(page_sb + lay)
            for off in range(0, NS, BLOCK):
                idx = off + tl.arange(0, BLOCK)
                tl.store(pg + idx, nan, mask=idx < NS)
            cg = tl.load(conv_tab + lay).to(tl.pointer_type(tl.int32)) + b * tl.load(conv_sb + lay)
            for off in range(0, NC, BLOCK):
                idx = off + tl.arange(0, BLOCK)
                tl.store(cg + idx, nan, mask=idx < NC)

    @triton.jit
    def _kf_hold_kernel(rr_ptr, si_ptr, si_stride, n, kfree_ptr, pend_ptr, save_ptr, held_ptr, NP, null_block,
                        NW: tl.constexpr):
        """K31_R2D_KFREE under K31_R2D_PULLALL (site 0 of a stock step, before any deferred flush): every kfree spec
        row's pending replay (record slot rr[i], live state slot) moves to `save` (pending 0, `held` 1), so no KV cache
        group's flush folds it on the shared scratch block; each layer folds it alone after its own gather-in. The
        rows the deferred commit after sampling rewrites (record slot >= 0, state slot > null) are exactly these."""
        k = tl.arange(0, NW)
        mk = k < n
        r = tl.load(rr_ptr + k, mask=mk, other=-1)
        sv = tl.load(si_ptr + k.to(tl.int64) * si_stride, mask=mk, other=0)
        ok = mk & (r >= 0) & (r < NP) & (sv > null_block)
        rs = tl.maximum(r, 0)
        kf = tl.load(kfree_ptr + rs, mask=ok, other=0)
        hit = ok & (kf != 0)
        pv = tl.load(pend_ptr + rs, mask=hit, other=0)
        tl.store(save_ptr + rs, pv, mask=hit)
        tl.store(held_ptr + rs, tl.full([NW], 1, tl.int32), mask=hit)
        tl.store(pend_ptr + rs, tl.zeros([NW], tl.int32), mask=hit)

    @triton.jit
    def _kf_release_kernel(pend_ptr, save_ptr, held_ptr, NP, NW: tl.constexpr):
        """After the stock step's last KDA layer: the held pending replays back (the deferred commit after sampling
        then rewrites them, as on any step), so pending is exactly as without KFREE."""
        k = tl.arange(0, NW)
        mk = k < NP
        h = tl.load(held_ptr + k, mask=mk, other=0)
        v = tl.load(save_ptr + k, mask=mk & (h != 0), other=0)
        tl.store(pend_ptr + k, v, mask=mk & (h != 0))
except ImportError:  # pragma: no cover
    pass


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def kf_waves(is_kf, f):
    """d1: split spec rows [0, n) (`is_kf[j]`: row j is kfree) into contiguous waves of <= f kfree rows, cutting just
    before the (f + 1)-th kfree row of a wave: ceil(n_kf / f) waves, every row in exactly one. [(a, b, kfree rows)];
    [] when no row is kfree."""
    assert f >= 1, f
    waves, a, rows = [], 0, []
    for j, k in enumerate(is_kf):
        if k:
            if len(rows) == f:
                waves.append((a, j, rows))
                a, rows = j, []
            rows.append(j)
    if rows:
        waves.append((a, len(is_kf), rows))
    return waves


class _KfWave(SimpleNamespace):
    """One d1 wave of a stock step: spec rows [a, b) (tokens [ta, tb)), nk kfree rows; device operands: `rw` [b - a]
    (a kfree row's wave scratch block, else -1), `scr` / `sched` [r] (slot -> wave scratch block / in this wave), `qsl`
    [b - a + 1] (the wave's query start locations from 0), `rr` [b - a] (its record rows = request slots, the same for every
    KV cache group). Each a 16-byte aligned segment of one H2D buffer."""

    def __init__(self, a, b, ta, tb, nk, rw, scr, sched, qsl, rr):
        super().__init__(a=a, b=b, ta=ta, tb=tb, nk=nk, rw=rw, scr=scr, sched=sched, qsl=qsl, rr=rr)


class _WaveDeferred:
    """A wave's view of the step's `KDARecoverSSMDeferred`: the wave's record rows; `flush` is the step's (the KV cache
    group's flush over every row, once: kfree rows are held at 0 under PULLALL)."""

    def __init__(self, base, record_rows):
        self.base = base
        self.record_rows = record_rows

    def flush(self):
        self.base.flush()

    def __getattr__(self, k):
        return getattr(self.base, k)


class _Node:
    """EXACT mode, per process: the symmetric regions of every KDA layer, their peer tables, the fresh flags, the
    node-row exchange mailbox and the step's node arrays (collective build, every member in the same order)."""

    def __init__(self, node, nl, r, q, conv_shape, conv_dtype, state_dtype, device, oshape=None):
        import torch.distributed._symmetric_memory as symm_mem

        from ..symm import peer_rendezvous

        p, h = node.p, 96 // node.p
        self.node = node
        self.p, self.r, self.q, self.nl, self.device = p, r, q, nl, device
        slots = 1 + p * r
        self.cshape = conv_shape
        from vllm.models.kimi_k3.nvidia.ops.recoverssm import KDARecoverSSMRecords

        self.h = h
        self.state, self.conv, self.records, self.handles = [], [], [], []
        tabs = {k: [[0] * nl for _ in range(p)] for k in ("state", "conv", "corr", "kg")}
        for lay in range(nl):
            st = symm_mem.empty((slots, h, D, D), dtype=state_dtype, device=device)
            cv = symm_mem.empty((slots, *conv_shape), dtype=conv_dtype, device=device)
            # RecoverSSM records (row 0 = allocate_records' row -1 scratch): symmetric for the gather-back
            cr = symm_mem.empty((slots, h, q, D), dtype=torch.float32, device=device)
            kg = symm_mem.empty((slots, h, q, 2 * D), dtype=torch.bfloat16, device=device)
            for t in (st, cv, cr, kg):
                t.zero_()
            hd = {k: peer_rendezvous(t, node.group) for k, t in (("state", st), ("conv", cv), ("corr", cr), ("kg", kg))}
            for k, hh in hd.items():
                for m in range(p):
                    base = int(hh.buffer_ptrs[m])
                    if k in ("corr", "kg"):  # the records views start one row in
                        base += (cr if k == "corr" else kg)[0].numel() * (4 if k == "corr" else 2)
                    tabs[k][m][lay] = base
            self.state.append(st)
            self.conv.append(cv)
            self.records.append(KDARecoverSSMRecords(cr[1:], kg[1:]))
            self.handles += list(hd.values())
        i64 = dict(dtype=torch.int64, device=device)
        self.rg = {k: torch.tensor(sum(v, []), **i64) for k, v in tabs.items()}
        self.page, self.page_sb = torch.zeros(nl, **i64), torch.zeros(nl, **i64)
        self.convp, self.conv_sb = torch.zeros(nl, **i64), torch.zeros(nl, **i64)
        self.corr, self.kgp = torch.zeros(nl, **i64), torch.zeros(nl, **i64)
        self.home = torch.zeros(r * nl, dtype=torch.int32, device=device)
        self.prefixes = [None] * nl  # each KDA site's layer prefix (its forward-context metadata key; K31_R2D_PULLALL)
        self.pullall_fallbacks = 0
        self.pullall_step = False  # this step's site-0 pull_all ran (the later sites' hooks are then no-ops)
        self.resident = torch.zeros(r, dtype=torch.int32, device=device)
        self.all_rows = torch.arange(r, dtype=torch.int32, device=device)  # gather-back scans every request slot
        self.pulls = 0
        # Block-id tensors of each layer's KV cache group (the FULL graphs' staged metadata buffers; recorded at capture).
        self.blk_tab = torch.zeros(nl, dtype=torch.int64, pin_memory=True)
        self.blk_strides = torch.zeros(nl, dtype=torch.int64, pin_memory=True)
        self.fresh = torch.zeros(r, dtype=torch.int32, device=device)
        self.fence = torch.zeros(1, dtype=torch.int32, device=device)
        self.box = symm_mem.empty(p * 3 * NMAX, dtype=torch.int32, device=device)
        self.box.fill_(SENT)
        hb = peer_rendezvous(self.box, node.group)
        self.handles.append(hb)
        self.peer_boxes = torch.tensor([int(hb.buffer_ptrs[m]) for m in range(p)], **i64)
        i32 = dict(dtype=torch.int32, device=device)
        self.slots = torch.zeros(p * NMAX, 1, **i32)
        self.rr = torch.full((p * NMAX,), -1, **i32)
        self.acc = torch.ones(p * NMAX, **i32)
        self.pending = torch.zeros(p * r + 1, **i32)
        self.stale_steps = 0
        # K31_R2D_KFREE: per request slot, "its KDA state lives in the regions and its pool blocks may be released"
        # (set in-graph by the push step once `kon` is 1, cleared by mark_fresh / mark_removed), its scratch block
        # (scheduler-reserved id), the guard counters and (host) slot -> (req_id, incarnation) / last report.
        self.kfree = self.scr = self.kon = self.bad = self.inv = self.sched = None
        self.kf_slot: dict = {}
        self.kf_rep: dict = {}
        self.kf_seq = 0
        if KFREE:
            self.kfree = torch.zeros(r, **i32)
            self.scr = torch.zeros(r, **i32)
            self.kon = torch.zeros(1, **i32)
            self.bad = torch.zeros(3, **i32)
            self.inv = torch.zeros(1, **i32)  # [blocks]: scratch block -> slot + 1 (bound by kfree_bind)
            self.sched = torch.zeros(r, **i32)  # per stock layer: kfree slots this step's metadata names
        # K31_R2D_KFREE under K31_R2D_PULLALL (option (i)): per KDA site the host addresses
        # of its pool state / conv caches (the single-layer fold view lookup), the single-layer views of the KV cache
        # groups' deferred commit contexts, and this stock step's held pending replays (id(pending) -> (pending, save,
        # held); set at site 0, released after the last KDA layer).
        self.page_host, self.conv_host = [0] * nl, [0] * nl
        self.kf_views: dict = {}
        self.kf_hold: dict = {}
        self.kf_holds = self.kf_folds = self.kf_stale = 0
        # d1 lazy scratch (K31_R2D_KFREE_SCRATCH): `nf` scratch blocks bound (= r: one per
        # request slot, the int-88 path); with nf < r a stock step runs its kfree spec rows in waves of <= nf
        # (`kf_plan`, set at site 0, used by every KDA layer's spec branch: `kf_wave_verify`). `unserved`: the FULL
        # sizes no R2d layer serves (their in-graph stock core would need a scratch block per kfree row).
        self.nf = r
        self.scr_ids: list = []
        self.unserved: set = set()
        # a stock KDA hook ran under graph capture with the layer's KV pages bound (an in-graph stock core of a served
        # graph; the memory-profile capture pass runs before the KV caches exist and its graphs are discarded)
        self.captured_stock = False
        self.kf_plan = None
        self.kf_zero = torch.zeros(r, **i32) if KFREE else None
        self.kf_wst = {"steps": 0, "waves": 0, "max_waves": 0, "max_rows": 0, "wave_folds": 0, "plan_bad": 0}
        # K31_MKDEP_R2D_OFREE: every layer's o_proj K shard [N, K/P] E4M3 in one symmetric buffer (peers read it to
        # re-assemble the full weight for stock calls), the re-assembly buffer, and each layer's full scales / kernel.
        self.ow_store = self.ow_peers = self.ow_full = None
        self.ow_scale, self.ow_kernel = [None] * nl, [None] * nl
        self.ow_dep = [False] * nl
        if OFREE:
            n_out, kc = oshape
            self.ow_store = symm_mem.empty((nl, n_out, kc), dtype=torch.uint8, device=device)
            hw = peer_rendezvous(self.ow_store, node.group)
            self.handles.append(hw)
            self.ow_peers = [hw.get_buffer(m, (nl, n_out, kc), torch.uint8) if m != node.member else self.ow_store
                             for m in range(p)]
            self.ow_full = torch.empty((n_out, kc * p), dtype=torch.uint8, device=device)
        if KFREE and KFREE_WARM and not _capturing():
            self.kf_warm()
        torch.accelerator.synchronize(device)
        torch.distributed.barrier(group=node.group)
        nbytes = sum(t.numel() * t.element_size() for t in self.state + self.conv)
        logger.info("K31_MKDEP_R2D=1: node regions %.2f GB per member (%d layers x %d node slots, R %d)", nbytes / 1e9,
                    nl, slots, r)

    @torch.no_grad()
    def kf_warm(self):
        """K31_R2D_KFREE_WARM (boot only, default on): JIT-compile the KFREE hold / push / release Triton kernels
        before serving (m2y: their first compile at the first KFREE hold stalled every D rank ~2 x 1.74 s). Every
        launch is a no-op: `kfree` / `sched` are a zeroed tensor and `held` is zero, so no store fires. Push = the
        served arguments for every KDA site (Triton keys an int argument on == 1 / % 16); hold / release = the
        record-row (int32 [max_num_reqs]) and align-mode state-index (stride 1) operands for each NW / row-count
        class up to the request slots."""
        import time

        from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

        t0 = time.monotonic()
        i32 = dict(dtype=torch.int32, device=self.device)
        z = torch.zeros(self.r, **i32)
        h, q, w = self.h, self.q, self.cshape[1]
        for site in range(self.nl):
            _kf_push_layer_kernel[(self.r, 6 * self.p)](
                z, z, self.scr, self.page, self.page_sb, self.convp, self.conv_sb, self.corr, self.kgp,
                self.rg["state"], self.rg["conv"], self.rg["corr"], self.rg["kg"], self.fence,
                1 + self.node.member * self.r, site, self.nl, h * D * D, h * D * w, h * q * D, h * q * D,
                P=self.p, BLOCK=2048, num_warps=8)
        nps = {self.r}
        try:
            from vllm.config import get_current_vllm_config_or_none

            cfg = get_current_vllm_config_or_none()
            if cfg is not None and cfg.scheduler_config.max_num_seqs:
                nps.add(int(cfg.scheduler_config.max_num_seqs))
        except Exception:  # pragma: no cover - no current config: the slot count only
            pass
        ns, nw = set(), 16
        while True:  # row-count classes per NW: 1, 2 .. 15, 16 (NW 16); NW/2 + 1, NW (NW 32, 64, ...)
            ns |= {1, 2, 16} if nw == 16 else {nw // 2 + 1, nw}
            if nw >= max(self.r, 1):
                break
            nw *= 2
        nh = nr = 0
        for np_ in sorted(nps):
            pend = torch.zeros(np_, **i32)
            save, held = torch.zeros_like(pend), torch.zeros_like(pend)
            for n in sorted(x for x in ns if x <= max(np_, self.r)):
                nwn = max(16, triton.next_power_of_2(n))
                rr = torch.full((nwn,), -1, **i32)
                si = torch.zeros((nwn, 1), **i32)
                _kf_hold_kernel[(1,)](rr, si, si.stride(0), n, z, pend, save, held, np_, NULL_BLOCK_ID,
                                      NW=nwn, num_warps=1)
                nh += 1
            _kf_release_kernel[(1,)](pend, save, held, np_, NW=max(16, triton.next_power_of_2(np_)), num_warps=1)
            nr += 1
        torch.accelerator.synchronize(self.device)
        logger.info("K31_R2D_KFREE_WARM: KFREE Triton kernels compiled at boot (_kf_push_layer_kernel x %d sites, "
                    "_kf_hold_kernel x %d, _kf_release_kernel x %d; max_num_reqs %s) in %.2f s", self.nl, nh, nr,
                    sorted(nps), time.monotonic() - t0)

    def bind_layer(self, site, caches, records):
        """The owner's pool caches (conv, state) of KDA layer `site` and its TP1 RecoverSSM records [R, 96, q, *]."""
        conv, state = caches[:2]
        assert state.stride()[1:] == (D * D, D, 1) and state.dtype == torch.float32, (state.stride(), state.dtype)
        assert conv.stride()[1:] == (conv.shape[2], 1) and conv.dtype == torch.float32, (conv.stride(), conv.dtype)
        self.page[site], self.page_sb[site] = state.data_ptr(), state.stride(0)  # int32-word strides == float32
        self.convp[site], self.conv_sb[site] = conv.data_ptr(), conv.stride(0)
        self.page_host[site], self.conv_host[site] = state.data_ptr(), conv.data_ptr()
        cr, kg = records.correction, records.key_gate
        assert cr.is_contiguous() and kg.is_contiguous() and cr.shape[0] >= self.r and cr.shape[1] == self.p * self.h
        self.corr[site], self.kgp[site] = cr.data_ptr(), kg.data_ptr()
        if self.inv is not None and self.inv.shape[0] < state.shape[0]:  # KFREE: block id -> slot + 1, every block
            self.inv = torch.zeros(state.shape[0], dtype=torch.int32, device=self.device)

    def _xfer(self, node, rows, nrows, pull):
        h, q, w = self.h, self.q, self.cshape[1]
        _xfer_kernel[(nrows, self.nl, 6 * self.p)](
            rows, nrows, self.fresh, self.resident, self.home, self.blk_tab, self.blk_strides, self.page, self.page_sb,
            self.convp, self.conv_sb, self.corr, self.kgp, self.rg["state"], self.rg["conv"], self.rg["corr"],
            self.rg["kg"], self.fence, 1 + node.member * self.r, self.nl, h * D * D, h * D * w, h * q * D, h * q * D,
            PULL=pull, P=self.p, BLOCK=2048, num_warps=8)

    def pull(self, node, rows, nrows):
        """Gather-back before a step that will not run R2d (stock / PIECEWISE / eager, or FULL above R2D_ROWS): the
        resident rows' shards return to the owner's page and records (home blocks of their last R2d step); they become
        fresh again (re-pushed by the next R2d step). Every member pulls its own rows (peers only read)."""
        if nrows <= 0:
            return
        assert not _KF["on"], "K31_R2D_KFREE: the v0.1 all-layer gather-back writes home blocks (released)"
        self._xfer(node, rows, nrows, True)
        _pulled_kernel[(1,)](rows, nrows, self.fresh, self.resident, NW=max(16, triton.next_power_of_2(nrows)))
        self.pulls += 1

    @staticmethod
    def _spec_rows(metadata):
        """(record rows, block tensor, its row stride, spec rows) of a layer's metadata; no spec rows: every request
        slot with n = 0 (the gather then uses each slot's home block)."""
        d = getattr(metadata, "recoverssm_deferred", None)
        blk = getattr(metadata, "spec_state_indices_tensor", None)
        n = int(getattr(metadata, "num_spec_decodes", 0) or 0)
        if d is None or blk is None or n <= 0:
            return None, None, 1, 0
        assert blk.dtype == torch.int32 and d.record_rows.dtype == torch.int32, (blk.dtype, d.record_rows.dtype)
        return d.record_rows, blk, blk.stride(0), n

    def _kf_gather(self, node, site, rr, blk_t, stride, n):
        """`_kf_pull_layer_kernel` of layer `site` (the `sched` this layer's `_kf_mark`, or a zeroed one, selects
        the kfree rows it gathers into their scratch block)."""
        h, q, w = self.h, self.q, self.cshape[1]
        _kf_pull_layer_kernel[(self.r, 6 * self.p)](
            rr, blk_t, stride, n, self.fresh, self.resident, self.home, self.kfree, self.scr, self.inv,
            self.inv.shape[0], self.sched, self.bad, self.page, self.page_sb, self.convp, self.conv_sb,
            self.corr, self.kgp, self.rg["state"], self.rg["conv"], self.rg["corr"], self.rg["kg"], self.fence,
            1 + node.member * self.r, site, self.nl, h * D * D, h * D * w, h * q * D, h * q * D,
            P=self.p, BLOCK=2048, NW=max(16, triton.next_power_of_2(max(n, 1))), num_warps=8)

    def pull_layer(self, node, site, metadata, kf_skip=False):
        """v0.3: layer `site`'s gather-back before its non-R2d forward (every KDA layer of a stock step, or of a FULL
        step above R2D_ROWS), into each spec row's current block from this layer's own metadata (each KV cache group
        has its own block table); the rows become fresh after the last KDA layer. `kf_skip` (K31_R2D_KFREE under
        K31_R2D_PULLALL's all-layer pull): kfree rows are not gathered here (they share one scratch block per slot
        across the KV cache groups, whose block bytes alias): `kf_layer` gathers them at each layer's own hook."""
        rr, blk_t, stride, n = self._spec_rows(metadata)
        if rr is None:
            rr, blk_t, stride, n = self.all_rows, self.all_rows, 1, 0
        h, q, w = self.h, self.q, self.cshape[1]
        if KFREE and self.page_host[site] and _capturing():  # KV bound: a served graph (not the memory-profile pass)
            self.captured_stock = True
        if KFREE:  # K31_R2D_KFREE (armed at build: captured graphs carry it; `kfree` flags 0 = the v0.3 copies)
            if kf_skip:
                self.sched.zero_()
            else:
                self._kf_mark(metadata)
            self._kf_gather(node, site, rr, blk_t, stride, n)
            if site == self.nl - 1:
                _kf_pulled_kernel[(1,)](self.all_rows, self.r, self.fresh, self.resident, self.kfree,
                                        NW=max(16, triton.next_power_of_2(self.r)))
                self.pulls += 1
            return
        _pull_layer_kernel[(self.r, 6 * self.p)](
            rr, blk_t, stride, n, self.fresh, self.resident, self.home, self.page, self.page_sb, self.convp,
            self.conv_sb, self.corr, self.kgp, self.rg["state"], self.rg["conv"], self.rg["corr"], self.rg["kg"],
            self.fence, 1 + node.member * self.r, site, self.nl, h * D * D, h * D * w, h * q * D, h * q * D,
            P=self.p, BLOCK=2048, NW=max(16, triton.next_power_of_2(max(n, 1))), num_warps=8)
        if site == self.nl - 1:
            _pulled_kernel[(1,)](self.all_rows, self.r, self.fresh, self.resident,
                                 NW=max(16, triton.next_power_of_2(self.r)))
            self.pulls += 1
            if self.pulls in (1, 10, 100) or self.pulls % 1000 == 0:  # host-side count (R2D-FLUSH: exposure reads)
                logger.info("K31_MKDEP_R2D gather-back steps (stock steps on this member): %d (pullall %d)",
                            self.pulls, int(PULLALL))

    def pull_all(self, node, metadata) -> bool:
        """K31_R2D_PULLALL: every layer's gather-back at the step's first KDA layer (site 0), each layer into the current
        blocks of its own KV cache group's metadata (the step's forward context), then the rows become fresh (the last
        layer's pull marks them). False (nothing launched): the forward context does not hold every site's metadata;
        the caller falls back to the per-layer pulls."""
        from vllm.forward_context import get_forward_context, is_forward_context_available

        amd = get_forward_context().attn_metadata if is_forward_context_available() else None
        if not isinstance(amd, dict) or any(p is None or p not in amd for p in self.prefixes):
            self.pullall_fallbacks += 1
            if self.pullall_fallbacks == 1:
                logger.warning("K31_R2D_PULLALL: the step's forward context lacks some KDA layer's metadata: per-layer "
                               "gather-back (v0.3) on this step")
            return False
        kf = KFREE and _KF["on"]
        for s in range(self.nl):
            self.pull_layer(node, s, metadata if s == 0 else amd[self.prefixes[s]], kf_skip=kf)
        if kf:
            self.kf_hold_pending([metadata] + [amd[self.prefixes[s]] for s in range(1, self.nl)])
        return True

    # ------------------------------------------------- K31_R2D_KFREE x K31_R2D_PULLALL: option (i), per-layer fold
    def kf_hold_pending(self, mds):
        """Site 0 of a PULLALL stock step (before any KV cache group's deferred flush): hold every kfree spec row's
        pending replay (each distinct pending tensor of the step's KDA metadata), so the groups' flushes skip those
        rows (commit length 0: no conv compaction, no state commit) and `kf_fold` folds each layer alone."""
        if self.kf_hold:  # a previous step's hold was never released (its last KDA layer did not run): drop it
            self.kf_stale += 1
            if self.kf_stale in (1, 10, 100):
                logger.warning("K31_R2D_KFREE: a stock step's pending hold was not released (%d); dropped (the deferred "
                               "commit after sampling rewrote those rows)", self.kf_stale)
            self.kf_hold = {}
        from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

        for md in mds:
            d = getattr(md, "recoverssm_deferred", None)
            rr, blk_t, stride, n = self._spec_rows(md)
            if d is None or rr is None:
                continue
            pend = d.pending
            if id(pend) in self.kf_hold:  # held once per tensor (a second hold would save the zeroed counts)
                continue
            ent = (pend, torch.zeros_like(pend), torch.zeros_like(pend))
            self.kf_hold[id(pend)] = ent
            rows = d.state_indices.shape[0]
            _kf_hold_kernel[(1,)](rr, d.state_indices, d.state_indices.stride(0), min(n, rows), self.kfree, pend,
                                  ent[1], ent[2], pend.shape[0], NULL_BLOCK_ID,
                                  NW=max(16, triton.next_power_of_2(max(min(n, rows), 1))), num_warps=1)
        if self.kf_hold:
            self.kf_holds += 1

    def kf_release_pending(self):
        """After the stock step's last KDA layer: the held pending replays back in place."""
        for pend, save, held in self.kf_hold.values():
            _kf_release_kernel[(1,)](pend, save, held, pend.shape[0],
                                     NW=max(16, triton.next_power_of_2(pend.shape[0])), num_warps=1)
        self.kf_hold = {}

    def kf_layer(self, node, site, metadata):
        """PULLALL stock step, layer `site`'s hook (after site 0's all-layer pull of the non-kfree rows): gather this
        layer's scheduled kfree rows into their scratch block (`_kf_mark` + `_kf_pull_layer_kernel`; every other
        resident row is fresh by now), then fold this layer's held pending replays on it (`kf_fold`). The stock
        forward then runs on the scratch block and `stock_layer_done` pushes it back, so one scratch block per slot
        serves every KV cache group (the groups' layers run one after another)."""
        rr, blk_t, stride, n = self._spec_rows(metadata)
        if rr is None:
            rr, blk_t, stride, n = self.all_rows, self.all_rows, 1, 0
        self._kf_mark(metadata)
        self._kf_gather(node, site, rr, blk_t, stride, n)
        if n > 0:
            return self.kf_fold(site, metadata.recoverssm_deferred)
        return None

    def kf_fold(self, site, d):
        """Fold layer `site`'s held pending replays (kfree spec rows; every other row's held count is 0) into its
        scratch-block checkpoint and conv state: the KV cache group's deferred flush restricted to this one layer
        (`_kf_view`: the same kernels, one layer's operands), i.e. bitwise what the group's flush does to this layer of
        a row gathered back before it (PULLALL). Returns False if this layer's pending tensor was not held."""
        ent = self.kf_hold.get(id(d.pending))
        if ent is None or ent[0] is not d.pending:
            return False
        view = self._kf_view(site, d.context)
        rows = d.state_indices.shape[0]
        view.flush(d.state_indices, d.record_rows[:rows], ent[1])
        self.kf_folds += 1
        return True

    def _kf_view(self, site, ctx):
        """The single-layer view of KV cache group context `ctx` (a `KDADeferredCommitContext`) for KDA site `site`:
        its operand tables sliced to the layer whose state cache is this site's, with its own plan buffers."""
        import dataclasses

        key = (site, id(ctx))
        ent = self.kf_views.get(key)
        if ent is not None and ent[1] is ctx:
            return ent[0]
        idx = [i for i, c in enumerate(ctx.checkpoints) if c.data_ptr() == self.page_host[site]]
        if len(idx) != 1 or ctx.conv_states[idx[0]].data_ptr() != self.conv_host[site]:
            raise RuntimeError(f"K31_R2D_KFREE: KDA site {site} is not a layer of its KV cache group's commit context "
                               f"({len(idx)} matches)")
        i = idx[0]
        one = lambda t: t[i : i + 1].clone()
        view = dataclasses.replace(
            ctx,
            conv_states=(ctx.conv_states[i],),
            conv_state_base_addrs=one(ctx.conv_state_base_addrs),
            conv_state_block_strides=one(ctx.conv_state_block_strides),
            conv_state_dim_strides=one(ctx.conv_state_dim_strides),
            conv_state_token_strides=one(ctx.conv_state_token_strides),
            checkpoints=(ctx.checkpoints[i],),
            state_base_addrs=one(ctx.state_base_addrs),
            state_block_strides=one(ctx.state_block_strides),
            correction_caches=(ctx.correction_caches[i],),
            correction_cache_base_addrs=one(ctx.correction_cache_base_addrs),
            correction_cache_block_strides=one(ctx.correction_cache_block_strides),
            kg_caches=(ctx.kg_caches[i],),
            kg_cache_base_addrs=one(ctx.kg_cache_base_addrs),
            kg_cache_block_strides=one(ctx.kg_cache_block_strides),
            commit_lens=torch.empty_like(ctx.commit_lens),
            final_state_indices=torch.empty_like(ctx.final_state_indices),
            boundary_state_indices=torch.empty_like(ctx.boundary_state_indices),
            boundary_recovery_lens=torch.empty_like(ctx.boundary_recovery_lens),
            A_log=one(ctx.A_log),
            dt_bias=one(ctx.dt_bias),
        )
        assert view.backend == ctx.backend
        self.kf_views[key] = (view, ctx)
        logger.info("K31_R2D_KFREE: KDA site %d = layer %d of %d of its KV cache group (single-layer fold view)", site,
                    i, len(ctx.checkpoints))
        return view

    def _kf_mark(self, metadata):
        """`sched` <- the kfree slots whose scratch block this layer's metadata names (spec column 0 + non-spec)."""
        if self.nf < self.r:  # d1: scratch blocks are bound per wave (kf_wave_verify), `inv` names no slot
            raise RuntimeError("K31_R2D_KFREE: _kf_mark with a scratch floor < request slots (a non-wave KFREE path)")
        self.sched.zero_()
        n = int(getattr(metadata, "num_spec_decodes", 0) or 0)
        for t, rows in ((getattr(metadata, "spec_state_indices_tensor", None), n),
                        (getattr(metadata, "non_spec_state_indices_tensor", None), None)):
            if t is None or t.numel() == 0:
                continue
            v = t if t.dim() == 1 else t[:, 0]
            rows = v.shape[0] if rows is None else min(rows, v.shape[0])
            if rows <= 0:
                continue
            _kf_mark_kernel[(triton.cdiv(rows, 128),)](
                v, v.stride(0), rows, self.inv, self.inv.shape[0], self.kfree, self.sched, self.bad, BLOCK=128)

    def push_layer(self, node, site, metadata):
        """K31_R2D_KFREE: after layer `site`'s stock forward, its scheduled kfree rows' scratch shards back into the
        regions (they stay resident). `sched` is the one this layer's gather-in marked."""
        h, q, w = self.h, self.q, self.cshape[1]
        _kf_push_layer_kernel[(self.r, 6 * self.p)](
            self.sched, self.kfree, self.scr, self.page, self.page_sb, self.convp, self.conv_sb, self.corr, self.kgp,
            self.rg["state"], self.rg["conv"], self.rg["corr"], self.rg["kg"], self.fence, 1 + node.member * self.r,
            site, self.nl, h * D * D, h * D * w, h * q * D, h * q * D, P=self.p, BLOCK=2048, num_warps=8)

    # ------------------------------------------- d1: K31_R2D_KFREE_SCRATCH floor (nf < r), stock-step kfree waves
    def kf_plan_step(self, metadata):
        """Site 0 of a stock step with nf < r scratch blocks (one host sync): which spec rows are kfree (their slot's
        `kfree` flag, via the record rows), split into contiguous waves of <= nf kfree rows (`kf_waves`), and per
        wave the device operands every KDA layer reuses (`_KfWave`). None: no kfree spec row scheduled, or a dummy
        batch (DP lockstep / profile: no request rows; its fake block ids may coincide with scratch ids, harmless as
        scratch holds no state between waves)."""
        self.kf_plan = None
        if _KF.get("dummy"):
            self.kf_wst["dummy"] = self.kf_wst.get("dummy", 0) + 1
            return None
        r = self.r
        n = int(getattr(metadata, "num_spec_decodes", 0) or 0)
        d = getattr(metadata, "recoverssm_deferred", None)
        blk = getattr(metadata, "spec_state_indices_tensor", None)
        qsl = getattr(metadata, "spec_query_start_loc", None)
        ns = getattr(metadata, "non_spec_state_indices_tensor", None)
        nns = int(getattr(metadata, "num_prefills", 0) or 0) + int(getattr(metadata, "num_decodes", 0) or 0)
        parts = [self.kfree]
        if n > 0:
            if d is None or blk is None or qsl is None:
                raise RuntimeError("K31_R2D_KFREE: a stock step's spec rows lack the deferred RecoverSSM metadata "
                                   "(the scratch floor needs it)")
            parts += [blk[:n, 0] if blk.dim() == 2 else blk[:n], d.record_rows[:n], qsl[: n + 1]]
        if ns is not None and nns > 0 and ns.numel() > 0:
            v = ns if ns.dim() == 1 else ns[:, 0]
            nns = min(nns, v.shape[0])
            parts.append(v[:nns])
        else:
            nns = 0
        vals = torch.cat([t.reshape(-1).to(torch.int32) for t in parts]).tolist()  # the one host sync
        kf = vals[:r]
        ids = set(self.scr_ids)
        o = r
        si, rr, ql = vals[o : o + n], vals[o + n : o + 2 * n], vals[o + 2 * n : o + 3 * n + 1]
        nsv = vals[o + 3 * n + (1 if n > 0 else 0):][:nns]
        if any(b in ids for b in nsv):
            raise RuntimeError("K31_R2D_KFREE: a non-spec row holds a scratch block (kfree rows are verify rows) "
                               "with K31_R2D_KFREE_SCRATCH < request slots")
        is_kf = [0 <= rr[j] < r and kf[rr[j]] != 0 for j in range(n)]
        bad = sum(1 for j in range(n) if is_kf[j] != (si[j] in ids))  # metadata vs flags (guards [0] / [1])
        if bad:
            self.kf_wst["plan_bad"] += bad
            msg = f"K31_R2D_KFREE GUARD HIT: {bad} spec rows whose scratch substitution disagrees with the kfree flags"
            logger.error(msg)
            if KFREE_STRICT:
                raise RuntimeError(msg)
        waves = kf_waves(is_kf, self.nf)
        if not waves:
            return None
        # Every segment starts 16-byte aligned (the CuTe fold requires it of its record rows: `commit_f32`).
        host, spans = [], []
        for a, b, rows in waves:
            rw = [-1] * (b - a)
            scr, sched = [0] * r, [0] * r
            for k, j in enumerate(rows):
                rw[j - a] = self.scr_ids[k]
                scr[rr[j]] = self.scr_ids[k]
                sched[rr[j]] = 1
            q = [ql[j] - ql[a] for j in range(a, b + 1)]
            segs = []
            for seg in (rw, scr, sched, q, rr[a:b]):
                segs.append((len(host), len(seg)))
                host += seg + [0] * (-len(seg) % 4)
            spans.append((a, b, ql[a], ql[b], len(rows), segs))
        pinned = torch.tensor(host, dtype=torch.int32)
        if pinned.device.type != torch.device(self.device).type:
            pinned = pinned.pin_memory()
        dev = pinned.to(self.device, non_blocking=True)
        out = []
        for a, b, ta, tb, nk, segs in spans:
            v = [dev[o : o + n] for o, n in segs]
            out.append(_KfWave(a, b, ta, tb, nk, *v))
        st = self.kf_wst
        st["steps"] += 1
        st["waves"] += len(out)
        st["max_waves"] = max(st["max_waves"], len(out))
        st["max_rows"] = max(st["max_rows"], sum(w.nk for w in out))
        self.kf_plan = SimpleNamespace(waves=out, host=pinned, done=set(), nkf=sum(w.nk for w in out))
        return self.kf_plan

    def kf_gather_wave(self, node, site, rr, si, w):
        """Wave `w`'s kfree rows of layer `site` from the regions into their wave scratch blocks (`_kf_pull_layer_kernel`
        with the wave's slot -> block map; `resident` = the wave's slots, so no other row is touched)."""
        h, q, wd = self.h, self.q, self.cshape[1]
        n = w.b - w.a
        _kf_pull_layer_kernel[(self.r, 6 * self.p)](
            rr, si, 1, n, self.kf_zero, w.sched, self.home, self.kfree, w.scr, self.inv,
            self.inv.shape[0], w.sched, self.bad, self.page, self.page_sb, self.convp, self.conv_sb,
            self.corr, self.kgp, self.rg["state"], self.rg["conv"], self.rg["corr"], self.rg["kg"], self.fence,
            1 + node.member * self.r, site, self.nl, h * D * D, h * D * wd, h * q * D, h * q * D,
            P=self.p, BLOCK=2048, NW=max(16, triton.next_power_of_2(max(n, 1))), num_warps=8)

    def kf_push_wave(self, node, site, w):
        """After wave `w`'s verify of layer `site`: its kfree rows' scratch shards back into the regions."""
        h, q, wd = self.h, self.q, self.cshape[1]
        _kf_push_layer_kernel[(self.r, 6 * self.p)](
            w.sched, self.kfree, w.scr, self.page, self.page_sb, self.convp, self.conv_sb, self.corr, self.kgp,
            self.rg["state"], self.rg["conv"], self.rg["corr"], self.rg["kg"], self.fence, 1 + node.member * self.r,
            site, self.nl, h * D * D, h * D * wd, h * q * D, h * q * D, P=self.p, BLOCK=2048, num_warps=8)

    def bind_metadata(self, site, md):
        t = md.spec_state_indices_tensor
        assert t.dtype == torch.int32, t.dtype
        self.blk_tab[site], self.blk_strides[site] = t.data_ptr(), t.stride(0)

    def step(self, node, n, md):
        """Site 0 of an R2d step (in-graph): push fresh rows' shards, then the node-row exchange."""
        deferred = md.recoverssm_deferred
        rr = deferred.record_rows
        self._xfer(node, rr, n, False)
        kf = self.kfree is not None
        _meta_kernel[(self.p,)](
            rr, md.num_accepted_tokens, deferred.pending, self.fresh, self.resident, self.box, self.peer_boxes,
            node.member, n,
            self.slots, self.rr, self.acc, self.pending, self.kfree if kf else self.fresh,
            self.kon if kf else self.fresh, R=self.r, P=self.p, NW=NMAX, KF=kf, num_warps=1)


_NODE: list = []


def stock_step(metadata) -> None:
    """Stock KDA forward of the FIRST KDA layer (eager / PIECEWISE / unplanned steps): gather this owner's resident
    requests back before the stock path reads their pages (v0.1 safety net; PD decode pools reach it on ~0.06% of
    steps). v0.2: every resident request slot (resident, not fresh, not removed), not only the step's spec rows, so a
    resident request scheduled as a non-spec row (0 drafts) is covered too."""
    nx = _NODE[0]
    assert not _KF["on"], "K31_R2D_KFREE: stock_step (v0.1) is not KFREE-safe"
    nx.pull(nx.node, nx.all_rows, nx.r)


def stock_layer(site, metadata) -> None:
    """v0.3 stock KDA forward hook of EVERY KDA layer (eager / PIECEWISE steps): gather this owner's resident requests'
    layer-`site` shards back into their current blocks before the stock path reads them (KFREE: kfree rows into their
    scratch block).

    K31_R2D_PULLALL (default): site 0 gathers back every layer (`_Node.pull_all`) before any stock verify, so each KV
    cache group's deferred RecoverSSM flush (run once, at the group's first KDA layer, over every layer of the group)
    folds the pending replays into the gathered-back pages; the later sites' hooks are no-ops (their rows are fresh)."""
    nx = _NODE[0]
    if KFREE and nx.page_host[site] and _capturing():  # KV bound: a served graph (not the memory-profile pass)
        nx.captured_stock = True
    if FLUSH_PROBE:
        _probe(nx, site, metadata)
    _stock_layer(nx, site, metadata)
    if FLUSH_PROBE and site == nx.nl - 1 and nx.kf_plan is None:  # d1 waves: kf_wave_verify ends it after its waves
        _probe_end(nx)


def _stock_layer(nx, site, metadata) -> None:
    waves = KFREE and _KF["on"] and nx.nf < nx.r
    if waves:  # d1 (K31_R2D_KFREE_SCRATCH < slots): kfree rows are gathered / folded / pushed per wave by the spec
        # branch (`kf_wave_verify`); this hook gathers only the non-kfree resident rows, as below.
        if site == 0:
            nx.kf_plan_step(metadata)
        _KF["pulled"] = None
        if PULLALL:
            if site == 0:
                nx.pullall_step = nx.pull_all(nx.node, metadata)  # + holds the kfree spec rows' pending replays
            if nx.pullall_step:
                return
        if site == 0:  # PULLALL=0 / its fallback: hold them too (the group flush would fold them onto shared scratch)
            nx.kf_hold_pending([metadata])
        nx.pull_layer(nx.node, site, metadata, kf_skip=True)
        return
    if PULLALL:
        if site == 0:
            nx.pullall_step = nx.pull_all(nx.node, metadata)
        if nx.pullall_step:
            if KFREE and _KF["on"]:
                # K31_R2D_KFREE option (i): this layer's kfree rows (skipped by the all-layer pull) into the scratch
                # block, folded alone with their held pending replays; pushed back by stock_layer_done.
                folded = nx.kf_layer(nx.node, site, metadata)
                _KF["pulled"] = (site, id(metadata))
                if FLUSH_PROBE:
                    _probe_kf(nx, site, metadata, folded)
            return
    nx.pull_layer(nx.node, site, metadata)
    if KFREE:
        _KF["pulled"] = (site, id(metadata))


def stock_layer_done(site, metadata) -> None:
    """K31_R2D_KFREE: after layer `site`'s stock forward, push its scheduled kfree rows back into the regions (only
    after this layer's own gather-in: `sched` is the one it marked); after the last KDA layer of a PULLALL stock
    step, release the held pending replays."""
    if not KFREE:
        return
    nx = _NODE[0]
    if _KF.get("pulled") == (site, id(metadata)):
        _KF["pulled"] = None
        nx.push_layer(nx.node, site, metadata)
    plan = nx.kf_plan
    if plan is not None and site not in plan.done:  # d1: this layer's kfree rows were never gathered into scratch
        nx.kf_plan = None
        raise RuntimeError(f"K31_R2D_KFREE: stock step KDA site {site} has {plan.nkf} kfree spec rows but its forward "
                           "ran no scratch waves (K31_R2D_KFREE_SCRATCH < slots needs the deferred RecoverSSM verify)")
    if site == nx.nl - 1:
        if nx.kf_hold:
            nx.kf_release_pending()
        nx.kf_plan = None


def kf_dummy(on: bool) -> None:
    """Runner, at each execute_model: whether this step is a dummy batch (no request rows: no scratch waves)."""
    _KF["dummy"] = bool(on)


def kf_waves_on() -> bool:
    """d1: this stock step's spec rows run in scratch waves (`kf_wave_verify`)."""
    return bool(_KF["on"]) and bool(_NODE) and _NODE[0].kf_plan is not None


def kf_wave_verify(layer, site, m, x, g, beta, conv_weight, query_start_loc, out):
    """d1 (K31_R2D_KFREE_SCRATCH = F < request slots): layer `site`'s spec-row RecoverSSM verify of a stock step in the
    plan's waves (contiguous spec rows, <= F kfree rows each). Per wave: its kfree rows' shards into the F scratch
    blocks, its held pending replays folded on them (PULLALL: the single-layer view, these rows only), the verify on
    the wave's rows (state indices: kfree rows -> their wave scratch block), the push back into the regions. The
    verify, conv update and fold kernels are per-row (per (row, head) CTAs), so each row's bytes are those of the
    one-shot path (Q1). The KV cache group's own flush runs once, inside the first wave's verify."""
    nx = _NODE[0]
    plan = nx.kf_plan
    d = getattr(m, "recoverssm_deferred", None)
    if d is None or not getattr(layer, "deferred_recoverssm", False):
        raise RuntimeError("K31_R2D_KFREE: scratch waves need the deferred RecoverSSM verify")
    if _capturing():
        raise RuntimeError("K31_R2D_KFREE: scratch waves under graph capture")
    import copy

    t = x.shape[0]
    if out is None:
        out = x.new_empty((1, t, g.shape[2], g.shape[3]))
    si = m.spec_state_indices_tensor
    si0 = si[:, 0] if si.dim() == 2 else si
    hold = nx.kf_hold.get(id(d.pending))
    if hold is not None and hold[0] is not d.pending:
        hold = None
    view = nx._kf_view(site, d.context) if hold is not None else None
    qdt = query_start_loc.dtype
    folds = 0
    for w in plan.waves:
        a, b = w.a, w.b
        si_w = torch.where(w.rw >= 0, w.rw, si0[a:b])
        rr_w = w.rr  # aligned (a slice of d.record_rows at row a is not: commit_f32 rejects it)
        nx.kf_gather_wave(nx.node, site, rr_w, si_w, w)
        if view is not None:
            view.flush(si_w, rr_w, hold[1])
            folds += 1
        mw = copy.copy(m)
        mw.spec_state_indices_tensor = si_w[:, None]
        mw.num_spec_decodes = b - a
        mw.num_accepted_tokens = m.num_accepted_tokens[a:b]
        mw.recoverssm_deferred = _WaveDeferred(d, rr_w)
        o = out[:, w.ta : w.tb]
        res = layer._recoverssm_verify(mw, x[w.ta : w.tb], g[:, w.ta : w.tb], beta[:, w.ta : w.tb], conv_weight,
                                       w.qsl if w.qsl.dtype == qdt else w.qsl.to(qdt), o)
        if res is not o and res.data_ptr() != o.data_ptr():
            o.copy_(res.view(o.shape))
        nx.kf_push_wave(nx.node, site, w)
    plan.done.add(site)
    nx.kf_folds += folds
    nx.kf_wst["wave_folds"] += folds
    if FLUSH_PROBE:
        _probe_kf(nx, site, m, (folds == len(plan.waves)) if view is not None else None, gathered=plan.nkf,
                  waves=len(plan.waves))
        if site == nx.nl - 1:  # after the last layer's waves (its pre-forward hook ran before them)
            _probe_end(nx)
    return out


# --------------------------------------------------------------- K31_R2D_KFREE: activation, substitution, reports
def kfree_on() -> bool:
    return bool(_KF["on"])


def kfree_unsafe(reason: str) -> None:
    """A configuration KFREE cannot cover (checked at build / capture): never activate (the scheduler's reserve stays
    idle, no request is ever reported)."""
    if KFREE and _KF["unsafe"] is None:
        _KF["unsafe"] = reason
        logger.warning("K31_R2D_KFREE: disabled (%s)", reason)
    if _KF["on"]:
        raise RuntimeError(f"K31_R2D_KFREE: unsafe after activation: {reason}")


def kfree_bind(scratch_ids, mamba_ctx) -> None:
    """First SchedulerOutput carrying the scheduler's scratch reserve: bind one scratch block per request slot, hand
    the align copy context the skip mask, and arm the in-graph `kfree` flag (kon). Collective-free (each rank)."""
    if not KFREE or _KF["on"] or not _NODE or _KF["unsafe"] is not None:
        return
    nx = _NODE[0]
    from ..cutedsl.kda import commit as sdec_commit

    if sdec_commit.merge_enabled():  # the merged flush folds every group's layers onto one scratch page set
        kfree_unsafe("K31_S24FM=1")
        return
    if mamba_ctx is None:
        kfree_unsafe("needs mamba_cache_mode=align (no Mamba copy context)")
        return
    if not getattr(mamba_ctx, "is_initialized", False):
        return  # retried on the next SchedulerOutput
    if getattr(mamba_ctx, "aligned_state_indices", None) is None:
        kfree_unsafe("needs mamba_cache_mode=align (aligned state indices)")
        return
    if mamba_ctx.aligned_state_indices.shape[2] != 1:
        kfree_unsafe(f"{mamba_ctx.aligned_state_indices.shape[2]} state slots per row (needs 1)")
        return
    ids = [int(b) for b in scratch_ids]
    if not ids or len(set(ids)) != len(ids) or min(ids) <= 0:
        kfree_unsafe(f"scratch reserve {len(ids)} ids for {nx.r} slots")
        return
    ids = ids[: nx.r]
    f = len(ids)
    if f < nx.r and (nx.unserved or nx.captured_stock):  # d1: an in-graph stock core needs one scratch per row
        kfree_unsafe(f"scratch floor {f} < {nx.r} slots with FULL sizes R2d does not serve "
                     f"{sorted(nx.unserved)[:8]} / a captured stock KDA layer {nx.captured_stock}")
        return
    if max(ids) >= nx.inv.shape[0]:
        kfree_unsafe(f"scratch block {max(ids)} >= {nx.inv.shape[0]} pool blocks")
        return
    nx.inv.zero_()  # in place: captured graphs hold its address
    nx.inv[torch.tensor(ids, dtype=torch.long, device=nx.device)] = torch.arange(
        1, f + 1, dtype=torch.int32, device=nx.device)
    # f < r (d1): every slot's substitution names ids[slot % f] (FULL steps never address it; a stock step binds its
    # kfree rows to the f blocks per wave), and `inv` only marks the scratch blocks (guard [1]).
    nx.scr.copy_(torch.tensor([ids[i % f] for i in range(nx.r)], dtype=torch.int32, device=nx.device))
    nx.nf, nx.scr_ids = f, ids
    mamba_ctx.k31_skip = nx.kfree
    _KF["ctx"] = mamba_ctx
    _KF["on"] = True
    nx.kon.fill_(1)
    if f == nx.r:
        logger.info("K31_R2D_KFREE: active (%d request slots, scratch blocks %s .. %s)", nx.r, ids[0], ids[nx.r - 1])
    else:
        logger.info("K31_R2D_KFREE: active (%d request slots, %d scratch blocks %s .. %s: scratch floor, stock steps "
                    "run kfree rows in waves of <= %d)", nx.r, f, ids[0], ids[f - 1], f)


def kfree_substitute(aligned: torch.Tensor, idx_mapping: torch.Tensor, num_reqs: int) -> None:
    """Every Mamba group's aligned state index of a kfree row -> its scratch block (in place, stream-ordered after
    the push step that set the flag)."""
    if not _KF["on"] or num_reqs <= 0:
        return
    nx = _NODE[0]
    g, _, sl = aligned.shape
    _kf_subst_kernel[(triton.cdiv(num_reqs, 64),)](
        aligned, aligned.stride(0), aligned.stride(1), aligned.stride(2), idx_mapping, num_reqs, nx.kfree, nx.scr,
        G=g, S=sl, BG=triton.next_power_of_2(g), BS=triton.next_power_of_2(sl), BLOCK=64, num_warps=1)


def kfree_snapshot():
    """Runner, at the end of a step's forward on the main stream: (device copy of the kfree flags + guard counters,
    the slot map of this step). None when KFREE is not active."""
    if not _KF["on"]:
        return None
    nx = _NODE[0]
    return torch.cat((nx.kfree, nx.bad)), dict(nx.kf_slot)


def kfree_report(flags, slots) -> list[str] | None:
    """Host, after the step's copy event: req_ids that became kfree (first report per request incarnation)."""
    import time

    nx = _NODE[0]
    v = flags.tolist()
    r = nx.r
    out = []
    new_slots = []
    for i in range(r):
        if v[i] and i in slots and nx.kf_rep.get(i) != slots[i]:
            nx.kf_rep[i] = slots[i]
            out.append(slots[i][0])
            new_slots.append(i)
    if KFREE_POISON and new_slots:
        rows = torch.tensor(new_slots, dtype=torch.int32, device=nx.device)
        _kf_poison_kernel[(len(new_slots), nx.nl)](
            rows, nx.home, nx.page, nx.page_sb, nx.convp, nx.conv_sb, nx.nl, nx.p * nx.h * D * D,
            3 * nx.p * nx.h * D * nx.cshape[1], BLOCK=4096, num_warps=8)
    bad = v[r : r + 3]
    _KF["steps"] += 1
    _KF["reports"] += len(out)
    if any(bad) and bad != _KF["bad"]:
        _KF["bad"] = bad
        msg = (f"K31_R2D_KFREE GUARD HIT: kfree spec row off its scratch block {bad[0]}, scratch block in a "
               f"non-kfree spec row {bad[1]}, scratch block in a non-spec row {bad[2]} (cumulative layer-hits)")
        logger.error(msg)
        if KFREE_STRICT:
            raise RuntimeError(msg)
    now = time.monotonic()
    if now - _KF["log_t"] >= 60:
        _KF["log_t"] = now
        logger.info("K31_R2D_KFREE: %d steps, %d requests reported, %d kfree now, guards %s, pulls %d, pullall holds "
                    "%d, single-layer folds %d, stale holds %d", _KF["steps"], _KF["reports"], sum(v[:r]), bad,
                    nx.pulls, nx.kf_holds, nx.kf_folds, nx.kf_stale)
        if nx.nf < r:
            w = nx.kf_wst
            logger.info("K31_R2D_KFREE scratch floor %d: wave steps %d, waves %d (max %d per step), max kfree rows %d, "
                        "wave folds %d, plan guard hits %d, dummy stock steps %d", nx.nf, w["steps"], w["waves"],
                        w["max_waves"], w["max_rows"], w["wave_folds"], w["plan_bad"], w.get("dummy", 0))
    return out or None


_PROBE = {"steps": 0, "res_steps": 0, "hazard_steps": 0, "hazards": 0, "cur": None, "kf_steps": 0, "kf_hazards": 0,
          "kf_folds": 0}


def _probe(nx, site, metadata):
    """K31_R2D_FLUSH_PROBE: before layer `site`'s gather-back, is its group's deferred flush already done this step while
    resident (pullable) rows exist? (Host sync per layer: debug only.)"""
    st = _PROBE
    if site == 0:
        nres = int(((nx.resident != 0) & (nx.fresh == 0)).sum())
        nkf = int(((nx.resident != 0) & (nx.fresh == 0) & (nx.kfree != 0)).sum()) if nx.kfree is not None else 0
        st["cur"] = {"res": nres, "haz": 0, "spec": int(getattr(metadata, "num_spec_decodes", 0) or 0), "kfres": nkf,
                     "kf": 0, "kfp": 0, "kff": 0, "kfh": 0, "kfw": 0}
    cur = st["cur"]
    if cur is None:
        return
    d = getattr(metadata, "recoverssm_deferred", None)
    # this layer pulls at its own hook: v0.3, or a step whose site-0 pull_all fell back (site 0's own flag is set after)
    pulls_here = not PULLALL or (site > 0 and not nx.pullall_step)
    if cur["res"] > 0 and d is not None and d.flushed and pulls_here:
        cur["haz"] += 1


def _probe_kf(nx, site, metadata, folded, gathered=None, waves=None):
    """K31_R2D_FLUSH_PROBE with K31_R2D_KFREE under PULLALL (option (i); host syncs, debug only), after layer `site`'s
    kfree gather + fold and before its verify: the step's kfree spec rows (held pending replays), how many carry a
    replay, and per layer a kfree HAZARD if (a) its pending tensor was not held (the group's flush would fold kfree
    rows on the shared scratch block, every later layer of the group from stale bytes), (b) a held row's pending is
    not 0 now (the group's flush would fold it a second time), (c) fewer kfree slots gathered than kfree spec rows,
    or (d) kfree spec rows with replays but no single-layer fold ran."""
    cur = _PROBE["cur"]
    if cur is None:
        return
    held = list(nx.kf_hold.values())
    if site == 0:
        cur["kf"] = sum(int((h != 0).sum()) for _, _, h in held)
        cur["kfp"] = sum(int(((h != 0) & (sv != 0)).sum()) for _, sv, h in held)
    if cur["kf"] <= 0:
        return
    d = getattr(metadata, "recoverssm_deferred", None)
    leak = sum(int(((h != 0) & (pd != 0)).sum()) for pd, _, h in held)
    if gathered is None:
        gathered = int((nx.sched != 0).sum())
    if waves is not None:  # d1: scratch waves (gathered = the plan's kfree rows, folded = every wave folded)
        cur["kfw"] = waves
    bad = (d is not None and id(d.pending) not in nx.kf_hold) or leak > 0 or gathered < cur["kf"]
    bad = bad or (cur["kfp"] > 0 and folded is not True)
    cur["kfh"] += int(bad)
    cur["kff"] += int(folded is True)


def _probe_end(nx):
    """K31_R2D_FLUSH_PROBE: after the stock step's last KDA layer's hook: totals and the log line."""
    st = _PROBE
    cur = st["cur"]
    if cur is None:
        return
    st["steps"] += 1
    if cur["haz"]:
        st["hazard_steps"] += 1
        st["hazards"] += cur["haz"]
    if cur["res"] > 0:
        st["res_steps"] += 1
    if cur["kf"] > 0:
        st["kf_steps"] += 1
        st["kf_hazards"] += cur["kfh"]
        st["kf_folds"] += cur["kff"]
    if cur["res"] > 0 and (st["res_steps"] <= 60 or st["res_steps"] % 100 == 0):
        logger.info("K31_R2D_FLUSH_PROBE stock step %d (%d with resident rows): resident rows %d, spec rows %d, "
                    "layers gathered after their group's flush %d of %d (pullall %d); totals: hazard steps %d, "
                    "hazard layer-steps %d", st["steps"], st["res_steps"], cur["res"], cur["spec"], cur["haz"], nx.nl,
                    int(PULLALL), st["hazard_steps"], st["hazards"])
        if KFREE:
            logger.info("K31_R2D_FLUSH_PROBE kfree: stock step %d: kfree resident rows %d, kfree spec rows held %d (with "
                        "a pending replay %d), layers folded alone %d of %d, kfree hazards %d; totals: kfree steps %d, "
                        "kfree hazard layer-steps %d, single-layer folds %d", st["steps"], cur["kfres"], cur["kf"],
                        cur["kfp"], cur["kff"], nx.nl, cur["kfh"], st["kf_steps"], st["kf_hazards"], st["kf_folds"])
            if nx.nf < nx.r:  # d1: the step's scratch waves (F scratch blocks for its kfree spec rows)
                logger.info("K31_R2D_FLUSH_PROBE kfree waves: stock step %d: %d waves of <= %d kfree rows (%d kfree "
                            "spec rows)", st["steps"], cur["kfw"], nx.nf, cur["kf"])
    st["cur"] = None


def _mx_quant_x(x):
    """(codes, swizzled scales) of `x` with the stock MXFP8 linear's quantizer (K31_MXFP8_FASTQ's decode-row kernel
    where it applies, else mxfp8_e4m3_quantize; bitwise the same codes)."""
    from vllm.model_executor.kernels.linear.mxfp8 import flashinfer as mxfi
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import mxfp8_e4m3_quantize

    x2 = x.view(-1, x.shape[-1])
    q = mxfi._k31_fast_quant(x2)
    if q is None:
        q = mxfp8_e4m3_quantize(x2, is_sf_swizzled_layout=True)
    return q


def tactic_mm(device, codes, scales, b, bs, n_out, table, cache, scale_dtype, tag):
    """codes [m, K] E4M3 x b [K, n_out] (column-major view) with 128x4-swizzled scales: a fixed cute-dsl tactic."""
    from flashinfer.gemm import gemm_base as gb
    from flashinfer.utils import get_compute_capability

    m = codes.shape[0]
    out = torch.empty((m, n_out), device=device, dtype=torch.bfloat16)
    ws = gb._get_stream_cache_buf("mm_mxfp8_workspace", gb.DEFAULT_WORKSPACE_SIZE, device)
    sc = scales.view(scale_dtype)
    inputs = [codes, b, sc, bs, torch.bfloat16, out, ws]
    hit = cache.get(m, 0)
    if hit == 0:
        tactic = next(t for hi, t in table if m <= hi)
        hit = None
        major, minor = get_compute_capability(device)
        for r in gb._cute_dsl_mxfp8_runners(major, minor, True, torch.bfloat16, inputs):
            try:
                if tactic in list(r.get_valid_tactics(inputs, None)):
                    hit = (r, tactic)
                    break
            except Exception:  # noqa: BLE001
                continue
        cache[m] = hit
        logger.info("K31_MKDEP_R2D %s rows %d: tactic %s %s", tag, m, tactic, "used" if hit else "not valid, default")
    if hit is None:
        from vllm.utils import flashinfer as vllm_flashinfer

        return vllm_flashinfer.mm_mxfp8(codes, b, sc, bs, out_dtype=torch.bfloat16, backend="cute-dsl")
    hit[0](inputs=inputs, tactic=hit[1])
    return out


def oproj_shard(linear, p, g, device):
    """Member g's K slice (heads 24g..24g+23 = input columns 3072g..) of a FlashInfer MXFP8 o_proj [7168, 12288]:
    ([3072, 7168] column-major E4M3 view, 128x4-swizzled E8M0 scales)."""
    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import swizzle_mxfp8_scale

    from .node_tp import _unswizzle

    w = linear.weight.t()  # [N, K] contiguous (the kernel stores it transposed)
    n, k = w.shape
    assert w.is_contiguous() and k % (32 * p) == 0, (w.shape, w.stride())
    kc = k // p
    codes = w.view(torch.uint8)[:, g * kc : (g + 1) * kc].contiguous()
    raw = _unswizzle(linear.weight_scale, n, k)
    sg = raw[:, g * kc // 32 : (g + 1) * kc // 32].contiguous()
    sw = swizzle_mxfp8_scale(sg, M=n, K=kc).view(linear.weight_scale.dtype).contiguous()
    return codes.view(torch.float8_e4m3fn).t(), sw, n


class _Step:
    """Per-process step buffers shared by every R2d layer: the node-row metadata the first KDA site of a step derives
    (probe: from this member's own metadata) and every later site reuses."""

    def __init__(self, p, r, device):
        self.p, self.r = p, r
        self.accepted = torch.ones(p * r, dtype=torch.int32, device=device)
        self.pending = torch.zeros(p * r, dtype=torch.int32, device=device)
        # Static per n: node request o*n + i -> state slot 1 + o*R + i, record slot o*R + i.
        self.slots, self.record_rows = {}, {}
        for n in range(1, r + 1):
            o = torch.arange(p, device=device, dtype=torch.int32).repeat_interleave(n)
            i = torch.arange(n, device=device, dtype=torch.int32).repeat(p)
            self.record_rows[n] = (o * r + i).contiguous()
            self.slots[n] = (1 + o * r + i).view(-1, 1).contiguous()

    def derive(self, n, metadata):
        """Probe metadata for P*n node requests from this member's n (in-graph, a few tiny kernels per step)."""
        p, r = self.p, self.r
        acc = metadata.num_accepted_tokens[:n]
        self.accepted[: p * n].view(p, n).copy_(acc.view(1, n).expand(p, n))
        deferred = getattr(metadata, "recoverssm_deferred", None)
        if deferred is not None:
            rows = deferred.record_rows[:n].clamp(min=0).long()
            pend = torch.gather(deferred.pending, 0, rows)
            self.pending.view(p, r)[:, :n].copy_(pend.view(1, n).expand(p, n))


_STEP: list = []
_SCRATCH: dict = {}


class R2dKda:
    """One KDA layer's R2d path (probe: see the module docstring)."""

    def __init__(self, node, site, attention, runtime, q, oq):
        from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

        from ..cutedsl.kda.outquant import scale_bytes
        from ..cutedsl.kda.prepared import PreparedKda
        from ..recoverssm.context import allocate_records

        self.node, self.site, self.q, self.attention = node, site, q, attention
        p, g = node.p, node.member
        heads = attention.A_log.numel()
        assert heads % p == 0, heads
        h = heads // p
        self.p, self.h, self.dim = p, h, h * D
        self.cap = min(ROWS, node.cap)
        self.r = self.cap // q
        # K31_R2D_NMAX: the node-row exchange carries <= NMAX requests per member (n <= self.r on every R2d step)
        assert not EXACT or self.r <= NMAX, (
            f"K31_MKDEP_R2D=1: {self.r} R2d requests per member (<= {self.cap} rows, q {q}) > K31_R2D_NMAX={NMAX}: "
            f"set K31_R2D_NMAX={max(16, 1 << (self.r - 1).bit_length())} or lower K31_MKDEP_R2D_ROWS")
        if EXACT and site == 0:
            logger.info("K31_R2D_NMAX: %d node-row exchange words per field (R2d requests per member <= %d, rows <= "
                        "%d, mailbox %d int32 per member)", NMAX, self.r, self.cap, node.p * 3 * NMAX)
        device = runtime.device
        self.device = device
        if not _STEP:
            _STEP.append(_Step(p, self.r, device))
        self.step = _STEP[0]
        assert self.step.r == self.r
        lo, hi = g * h * D, (g + 1) * h * D
        conv = attention.conv1d.weight  # [3 * heads * D, 1, width]
        width = conv.shape[-1]
        conv_g = conv.detach().view(3, heads * D, 1, width)[:, lo:hi].reshape(3 * h * D, 1, width).contiguous()
        bias = attention.conv1d.bias
        bias_g = None if bias is None else bias.detach().view(3, heads * D)[:, lo:hi].reshape(-1).contiguous()
        fb = attention.f_b_proj.weight
        assert fb.dtype == torch.bfloat16 and fb.shape[0] == heads * D, (fb.dtype, fb.shape)
        self.layer24 = SimpleNamespace(
            conv1d=SimpleNamespace(weight=conv_g, bias=bias_g),
            dt_bias=attention.dt_bias.detach()[lo:hi].contiguous(),
            A_log=attention.A_log.detach().view(-1)[g * h : (g + 1) * h].contiguous(),
            f_b_proj=SimpleNamespace(weight=fb.detach()[lo:hi].contiguous()),
            o_norm=attention.o_norm,
            gate_lower_bound=attention.gate_lower_bound,
            recoverssm_records=None,
            recoverssm_backend=getattr(attention, "recoverssm_backend", None),
        )
        pitch = node.shard_cols
        # Verify keys (requests, q) with >= the fused-replay item count (24 heads x 4n >= 384: n >= 4).
        from ..cutedsl.kda.prepared import replays

        if EXACT:
            from ..cutedsl.kda import prepared as _prep

            _prep.FUSED_ITEMS[h] = h * p  # every n >= 1 replays in-kernel: no region flush needed
        self.ns = [n for n in range(1, self.r + 1) if n * q in runtime.wide and replays(h, p * n, True)]
        policies = {(p * n, q): (pitch, 0) for n in self.ns}
        self.conv_dim_first = is_conv_state_dim_first()
        self.oq = oq
        slots = 1 + p * self.r
        conv_shape, state_shape = attention.get_state_shape()
        conv_dtype, state_dtype = attention.get_state_dtype()[:2]
        cdim = 3 * heads * D
        if self.conv_dim_first:
            assert conv_shape[0] == cdim, conv_shape
            cshape = (slots, cdim // p, conv_shape[1])
        else:
            assert conv_shape[1] == cdim, conv_shape
            cshape = (slots, conv_shape[0], cdim // p)
        assert tuple(state_shape) == (heads, D, D), state_shape
        wo = attention.o_proj.weight.t()  # [N, K] (the MXFP8 kernel stores the contiguous [N, K] transposed)
        if EXACT:
            if not _NODE:
                from vllm.config import get_current_vllm_config

                assert self.conv_dim_first, "K31_MKDEP_R2D=1 needs VLLM_SSM_CONV_STATE_LAYOUT=DS"
                r_req = int(os.environ.get("K31_MKDEP_R2D_REQS", "0") or 0) or \
                    get_current_vllm_config().scheduler_config.max_num_seqs
                _NODE.append(_Node(node, len(node.linears), r_req, q, cshape[1:], conv_dtype, state_dtype, device,
                                   oshape=(wo.shape[0], wo.shape[1] // p)))
            self.nodex = _NODE[0]
            self.nodex.prefixes[site] = getattr(attention, "prefix", None)
            # d1: FULL sizes this layer does not serve (DepKda's in-graph stock core: KFREE needs one scratch per row)
            self.nodex.unserved.update(b for b in runtime.wide if not self.serves(b, q))
            self.region = (self.nodex.conv[site], self.nodex.state[site])
            records = self.nodex.records[site]
        else:
            self.nodex = None
            self.region = (
                torch.zeros(cshape, dtype=conv_dtype, device=device),
                torch.zeros((slots, h, D, D), dtype=state_dtype, device=device),
            )
            records = allocate_records(p * self.r, h, q, D, torch.bfloat16, device)
            records.correction.zero_()
            records.key_gate.zero_()
        self.layer24.recoverssm_records = records
        self.core = PreparedKda(self.layer24, policies, self.conv_dim_first, persistent_scan=True)
        if oq is not None:
            self.core.quant_out = True  # swizzled MXFP8 scales (this tree's PreparedKda)
        # Per-step scratch shared by every R2d layer (the layers run one after another on one stream).
        cap_rows = p * self.cap
        key = (cap_rows, self.dim, str(device))
        if key not in _SCRATCH:
            _SCRATCH[key] = SimpleNamespace(
                local=torch.empty(cap_rows, self.dim, dtype=torch.bfloat16, device=device),
                codes=torch.empty(cap_rows, self.dim, dtype=torch.uint8, device=device),
                scales={})
        sc = _SCRATCH[key]
        self.local, self.codes = sc.local, sc.codes
        for n in self.ns:  # zeroed once: only real rows are ever written, the swizzle's padding rows stay 0
            m = p * n * q
            if m not in sc.scales:
                sc.scales[m] = torch.zeros(scale_bytes(m, self.dim), dtype=torch.uint8, device=device)
        self.scales = sc.scales
        ow, self.os, self.n_out = oproj_shard(attention.o_proj, p, g, device)
        if OFREE:
            nx = self.nodex
            nx.ow_store[site].copy_(ow.t().view(torch.uint8))
            self.ow = nx.ow_store[site].view(torch.float8_e4m3fn).t()
            nx.ow_scale[site] = attention.o_proj.weight_scale
            nx.ow_kernel[site] = attention.o_proj.quant_method.kernel
            nx.ow_dep[site] = bool(getattr(attention.o_proj, "dep_decode", False))
            del ow
        else:
            self.ow = ow
        self.runners: dict = {}
        if site == 0:
            nbytes = sum(t.numel() * t.element_size() for t in self.region) + sum(
                t.numel() * t.element_size() for t in (records.correction, records.key_gate))
            logger.info("K31_MKDEP_R2D=%s: member %d of %d, %d heads, <= %d rows (R %d requests per member), verify "
                        "keys n %s, region %.2f GB per layer, o_proj shard %s, K31_R2D_PULLALL=%d", MODE, g, p, h,
                        self.cap, self.r, self.ns, nbytes / 1e9, tuple(self.ow.shape), int(PULLALL))

    def serves(self, b, q):
        return q == self.q and b % q == 0 and (b // q) in self.ns and b <= self.cap

    def prepare(self, caches=None):
        self.core.prepare_caches(self.region)
        if self.nodex is not None and caches is not None:
            self.nodex.bind_layer(self.site, caches, self.attention.recoverssm_records)
        self._warm()

    def pull_before(self, metadata):
        """A FULL step this layer does not serve with R2d (above the cap): gather this layer's resident shards back
        (v0.3: every layer, into the step's current blocks)."""
        nx = self.nodex
        if nx is None:
            return
        nx.pull_layer(self.node, self.site, metadata)

    def push_after(self, metadata):
        """K31_R2D_KFREE: after this layer's specialized stock core (a FULL step R2d does not serve), the scheduled
        kfree rows' scratch shards back into the regions (in-graph: pure device work)."""
        nx = self.nodex
        if nx is not None and KFREE:
            nx.push_layer(self.node, self.site, metadata)

    @torch.no_grad()
    def _warm(self):
        """Local: the o_proj shard GEMM's tactic runner per row count (compiled before capture)."""
        sdt = self.node._scale_dtype()
        for n in self.ns:
            m = self.p * n * self.q
            tactic_mm(self.device, self.codes[:m].view(torch.float8_e4m3fn), self.scales[m], self.ow, self.os,
                      self.n_out, OPROJ_TACTICS, self.runners, sdt, "o_proj shard")
        torch.accelerator.synchronize(self.device)

    def run(self, x, metadata, q, out):
        """The attention output [S, 7168] of this member's normalized rows x (FULL-graph verify step)."""
        from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation  # noqa: F401

        s = x.shape[0]
        n = s // q
        p = self.p
        rows = p * s
        nx = self.nodex
        if nx is not None:
            nx.bind_metadata(self.site, metadata)
            if self.site == 0:
                nx.step(self.node, n, metadata)
            slots, acc = nx.slots[: p * n], nx.acc[: p * n]
            deferred = SimpleNamespace(record_rows=nx.rr[: p * n], pending=nx.pending[: p * nx.r],
                                       flush=lambda: None)
        else:
            if self.site == 0:
                self.step.derive(n, metadata)
            slots, acc = self.step.slots[n], self.step.accepted[: p * n]
            deferred = SimpleNamespace(record_rows=self.step.record_rows[n], pending=self.step.pending,
                                       flush=lambda: None)
        xc = getattr(x, "_deck2_pub", None)  # DEC-K2 PUB: the pre-attention AttnRes already wrote the operand
        if xc is not None:
            codes, scales = xc.fetch(self.node.slot[self.site], s)
            y = self.node._shard_mm(codes, scales, self.site)
        else:
            y = self.node.gather_project(self.site, x)  # [P*S, 12448]
        quant = None
        if self.oq is not None and self.core.quantizes(rows, q):
            quant = (self.codes[:rows], self.scales[rows])
        self.core.run(y, self.local[:rows], caches=self.region, slots=slots, accepted=acc, q=q, deferred=deferred,
                      quant=quant)
        if quant is None:
            codes, scales = _mx_quant_x(self.local[:rows])
            codes = codes.view(torch.float8_e4m3fn)
        else:
            codes, scales = quant[0].view(torch.float8_e4m3fn), quant[1]
        part = tactic_mm(self.device, codes, scales, self.ow, self.os, self.n_out, OPROJ_TACTICS, self.runners,
                         self.node._scale_dtype(), "o_proj shard")
        from . import deck2

        xm = deck2.xchg()
        if xm is not None and xm.mbx_on:  # DEC-K2 MBX: the post-attention AttnRes sums the reduce mailbox itself
            xm.scatter(self.node.slot[self.site], part, s)
            out._deck2_mbx = (xm, self.node.slot[self.site])
            return out
        return self.node.rs.reduce_scatter(self.node.slot[self.site], part, s, out)


# --------------------------------------------------------------- K31_MKDEP_R2D_OFREE: the stock / TP1 o_proj path
def _full_oproj(site):
    """Re-assemble layer `site`'s full o_proj [N, K] E4M3 from the four members' K shards (one-sided reads of static
    symmetric weights: legal in eager steps and in captured graphs) as the stock layer namespace."""
    nx = _NODE[0]
    full, kc = nx.ow_full, nx.ow_store.shape[2]
    for m in range(nx.p):
        full[:, m * kc : (m + 1) * kc].copy_(nx.ow_peers[m][site])
    # output_size_per_partition / dep_decode: what this tree's FlashInfer MXFP8 kernel reads (dep_decode: the
    # k7.MX_TABLE engines the DEP decode build gives the o_proj, as the stock linear had them)
    return SimpleNamespace(weight=full.view(torch.float8_e4m3fn).t(), weight_scale=nx.ow_scale[site],
                           params_dtype=torch.bfloat16, output_size_per_partition=full.shape[0],
                           dep_decode=nx.ow_dep[site])


def _o_proj(x: torch.Tensor, site: int) -> torch.Tensor:
    nx = _NODE[0]
    return nx.ow_kernel[site].apply_weights(layer=_full_oproj(site), x=x.reshape(-1, x.shape[-1]), bias=None)


def _o_proj_fake(x: torch.Tensor, site: int) -> torch.Tensor:
    return x.new_empty((x.reshape(-1, x.shape[-1]).shape[0], _NODE[0].ow_store.shape[1]))


_OPS: list = []


def _register_ops():
    if _OPS:
        return
    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op("k31p_r2d_o_proj", _o_proj, mutates_args=[], fake_impl=_o_proj_fake)
    _OPS.append(True)


class _OprojPullMethod:
    """quant_method stand-in for a freed KDA o_proj: BF16 inputs -> torch.ops.vllm.k31p_r2d_o_proj (opaque to the
    compiled stock forward); a QuantizedActivation (DepKda's TP1 path above R2D_ROWS) -> the same pull in Python."""

    def __init__(self, orig, site):
        self.orig, self.site = orig, site
        self.kernel = orig.kernel

    def __getattr__(self, name):
        return getattr(self.__dict__["orig"], name)

    def apply(self, layer, x, bias=None):
        assert bias is None
        if isinstance(x, torch.Tensor):
            out = torch.ops.vllm.k31p_r2d_o_proj(x, self.site)
            return out.view(*x.shape[:-1], out.shape[-1])
        return self.kernel.apply_weights(layer=_full_oproj(self.site), x=x, bias=None)


@torch.no_grad()
def free_oproj(runtime):
    """K31_MKDEP_R2D_OFREE: drop every KDA o_proj weight (the symmetric K shards replace it) after a bitwise build check
    of the re-assembled path on the first and last KDA layers. Called after every provider is built (collective-free:
    the shards were published, and every member's barrier passed, at build)."""
    from torch.nn import Parameter

    from .providers import attention_kind

    if not (OFREE and _NODE):
        return
    # The stock KDA forward hands o_proj a pre-quantized (MXFP8) activation when SA's fused o_norm + quant is on
    # (VLLM_KIMI_K3_PREFILL_KDA_NORM_QUANT; their tree: K31_PF_GNQ). The stand-in would then re-assemble the full
    # weight in Python inside the compiled region on every stock step: keep the full weights instead (as theirs).
    from vllm import envs

    if envs.VLLM_KIMI_K3_PREFILL_KDA_NORM_QUANT or os.environ.get("K31_PF_GNQ", "0") not in ("", "0"):
        logger.warning("K31_MKDEP_R2D_OFREE: VLLM_KIMI_K3_PREFILL_KDA_NORM_QUANT is on (pre-quantized o_proj input "
                       "in the stock forward): keeping the full o_proj weights")
        return
    nx = _NODE[0]
    _register_ops()
    kdas = [d.self_attn for d in runtime.layers if attention_kind(d.self_attn) == "kda"]
    gen = torch.Generator(device=runtime.device).manual_seed(4321)
    checks = {}
    for site in sorted({0, len(kdas) - 1}):
        lin = kdas[site].o_proj
        x = (torch.randn(24, lin.weight.shape[0], device=runtime.device, generator=gen) * 0.5).to(torch.bfloat16)
        checks[site] = (x, lin.quant_method.apply(lin, x).clone())
    origs = []
    for attention in kdas:  # stand-ins first (the full weights still held): a failed check restores them
        lin = attention.o_proj
        site = getattr(attention, "_k31_mkdep_site", None)
        assert site is not None and nx.ow_kernel[site] is not None, site
        origs.append(lin.quant_method)
        lin.quant_method = _OprojPullMethod(lin.quant_method, site)
    bad = 0
    for site, (x, ref) in checks.items():
        y = kdas[site].o_proj.quant_method.apply(kdas[site].o_proj, x)
        bad += int((y.view(torch.int16) != ref.view(torch.int16)).sum())
    if bad:
        for attention, orig in zip(kdas, origs):
            attention.o_proj.quant_method = orig
        logger.warning("K31_MKDEP_R2D_OFREE: the re-assembled o_proj differs from the stock o_proj (%d elements): "
                       "keeping the full o_proj weights", bad)
        return
    before = torch.cuda.mem_get_info(runtime.device)[0]
    freed = 0
    for attention in kdas:
        lin = attention.o_proj
        freed += lin.weight.numel() * lin.weight.element_size()
        lin.weight = Parameter(torch.empty(lin.weight.shape, dtype=lin.weight.dtype, device="meta"),
                               requires_grad=False)
    import gc

    gc.collect()
    torch.accelerator.empty_cache()
    after = torch.cuda.mem_get_info(runtime.device)[0]
    logger.info("K31_MKDEP_R2D_OFREE: freed %.2f GB of KDA o_proj weights (device free %.2f -> %.2f GB; shards %.2f GB, "
                "re-assembly buffer %.3f GB); build check bitwise on layers %s", freed / 1e9, before / 1e9,
                after / 1e9, nx.ow_store.numel() / 1e9, nx.ow_full.numel() / 1e9, sorted(checks))
