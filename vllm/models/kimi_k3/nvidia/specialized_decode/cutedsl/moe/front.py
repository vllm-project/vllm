# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MoE front: the weight-stationary [router shard; down shard] GEMM publishes logits
and the latent shard into a multicast mailbox row; the routing kernel polls all 896
logits, ranks the top16 (sigmoid + bias, renormalized) and Lamport-copies the latent."""

import functools
import os
from copy import copy

import cutlass as c
import cutlass.cute as cute
import torch
from cutlass import Int32, Uint32, Uint64
from cutlass.cute.runtime import make_fake_stream

from ..common.host import fake, stream, to_cute
from ..common.mailbox import poll, rearm
from ..common.policy import STEP_CAP, W112, W112_ROWS, batch_table, low_latency
from ..common.primitives import (
    alloc,
    asm,
    bits_float,
    float_bits,
    launch,
    redux,
    routing_add,
    routing_sigmoid,
    routing_weight,
    situ_and_mul,
    store_words,
    view,
)
from ..gemm.projection import PreparedProjection
from ..gemm.ws_gemm import WsGemm
from .experts import PLAN_BYTES, plan_chunk
from .experts_runtime import EXP8, EXP8_EARLY
from .shared import compile_down, compile_down_situ, compile_shared, weight_maps
from .tail_runtime import CAP, PUB8

# ROUTESITU-1 (k31-gb300 12-12) timing-decomposition arms, bench only, never served; read at import.
# K31_RS_X = comma set of: copyoff (B<=8 polled routing: no copy-role CTAs; the front publishes the latent into
# unused mailbox rows 56-63, so no Lamport cell is left dirty; the latent buffer keeps stale values: output
# changing), stub (route role polls and re-arms its logit cells, then writes ids 0..15 and weights 1/16 instead
# of the top16: forced-D cases only, output changing), nowait (route role skips its griddepcontrol_wait after
# the logit poll; bitwise).
RS_X = frozenset(t for t in os.environ.get("K31_RS_X", "").split(",") if t)
RS_X_ROW = 56  # copyoff: first spare mailbox row (STEP_CAP 64; B8 uses rows 0-7)
# ROUTESITU-1 E1 (k31-gb300 12-12): K31_RS_FAST = comma set of
#   sel   : the B<=8 polled route ranks its candidates with the parallel select (8 threads per candidate, `select`,
#           as B>8) instead of warp 0's serial 64-way compare. Same packed (key, ~expert) order -> identical ids;
#           `publish` is the same butterfly -> identical weights (bitwise). In-step rsx_d1: the serial select costs
#           ~1.9 us/layer between the logit landing and the routing kernel's exit.
#   copy2 : the latent copy runs on two CTAs per token, one 16 B cell per thread (448 cells), instead of one CTA
#           with 192 threads polling two cells (same bytes, same slots).
#   Default "sel,copy2" (LANDER-11 12-12, in-step rsf_a1 BASE 12, bitwise): -0.083 d74 / -0.088 natural / -0.091 cap2
#   ms/step; K31_RS_FAST="" (or "off") opts out.
RS_FAST = frozenset(t for t in os.environ.get("K31_RS_FAST", "sel,copy2").split(",") if t and t != "off")


@asm(Int32)
def shared_add(address, value):
    code = "atom.shared.add.u32 $0,[$1],$2;"
    return code, "=r,r,r,~{memory}", (address, Int32(value))


@cute.jit
def ordered(score):
    """Monotone uint32 key of a float; NaN maps to 0 (below every number)."""
    bits = Uint32(float_bits(score))
    key = ~bits if (bits & Uint32(0x80000000)) != 0 else bits | Uint32(0x80000000)
    return key if score == score else Uint32(0)


class RouteSitu:
    def __init__(
        self, batch, shared, renorm, early, roles, polled, plan=False
    ):  # fmt: skip
        # B>8: few registers, so routing CTAs co-reside with the front and the fused
        # shared expert, and polled logits skip the front's completion wait.
        self.lean = batch > 8
        self.batch, self.shared, self.experts, self.renorm = batch, shared, 896, renorm
        # early: release the persistent experts at entry (safe once down drains first);
        # polled: logits arrive as FP32 words in mailbox columns [3584, 5376) (Lamport);
        # plan: the copy role also writes the latent as MXFP8 into the experts' plan.
        self.early, self.polled, self.plan = early, polled, plan
        self.roles = tuple(r for r, on in zip(("route", "copy", "situ"), roles) if on)
        # ROUTESITU-1 E1 (RS_FAST): B<=8 polled routing only; part of the compile key.
        b8 = polled and not self.lean
        self.fastsel = b8 and "sel" in RS_FAST
        if b8 and "copy2" in RS_FAST and "copy" in self.roles:
            self.roles = tuple(x for r in self.roles for x in ((r, "copyb") if r == "copy" else (r,)))
        # ROUTESITU-1 arms (RS_X): only the B<=8 polled route; part of the compile key.
        arm = polled and not self.lean
        self.rs_stub, self.rs_nowait = arm and "stub" in RS_X, arm and "nowait" in RS_X
        # copyoff: no copy role -> the route CTA keeps the latent row finite (constant 1/64, written at entry,
        # before its polls: off the landing path). A stale latent went non-finite in-step (hang batch 065712).
        self.rs_fill = arm and "copyoff" in RS_X and "copy" not in self.roles

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, len(self.roles) * self.batch, 256)

    @cute.kernel
    def kernel(self, args):
        logits, bias, ids, weights, mailbox, latent, gate_up, hidden = args[0:8]
        scale, beta, linear_beta = args[8:11]
        plan = args[11] if self.plan else None
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        token, role = cta % self.batch, cta // self.batch
        if c.const_expr(self.early):
            cute.arch.griddepcontrol_launch_dependents()
        for r in c.range_constexpr(len(self.roles)):
            if role == r:
                if c.const_expr(self.roles[r] == "route"):
                    if c.const_expr(self.rs_fill):  # ROUTESITU-1 copyoff: finite latent (bench only)
                        for i in c.range_constexpr(2):
                            if tid + 256 * i < 448:
                                dst = latent.iterator + token * latent.stride[0] + (tid + 256 * i) * 8
                                store_words(dst, [Uint32(0x3C803C80)] * 4)
                    self.route(logits, bias, ids, weights, scale, token, tid, mailbox)
                elif c.const_expr(self.roles[r] == "copyb"):  # RS_FAST copy2: cells 224-447
                    base = mailbox.iterator + token * mailbox.shape[2] + (tid + 224) * 8
                    if tid < 224:
                        self.copy(base, latent, token, tid + 224, 1, plan)
                elif c.const_expr(self.roles[r] == "copy" and "copyb" in self.roles):
                    base = mailbox.iterator + token * mailbox.shape[2] + tid * 8  # RS_FAST copy2: cells 0-223
                    if tid < 224:
                        self.copy(base, latent, token, tid, 1, plan)
                elif c.const_expr(self.roles[r] == "copy"):
                    # Lamport: no dependency wait; the sentinel poll is the barrier.
                    base = mailbox.iterator + token * mailbox.shape[2] + tid * 8
                    if tid < 192:
                        self.copy(base, latent, token, tid, 2, plan)
                    else:
                        self.copy(base, latent, token, tid, 1, plan)
                else:
                    cute.arch.griddepcontrol_wait()
                    rounds = (self.shared + 255) // 256  # issue every load first
                    pair = cute.make_rmem_tensor((rounds, 2), c.Float32)
                    for i in c.range_constexpr(rounds):
                        if tid + 256 * i < self.shared:
                            pair[i, 0] = gate_up[token, tid + 256 * i]
                            pair[i, 1] = gate_up[token, self.shared + tid + 256 * i]
                    for i in c.range_constexpr(rounds):
                        if tid + 256 * i < self.shared:
                            gate = c.Float32(c.BFloat16(pair[i, 0]))
                            up = c.Float32(c.BFloat16(pair[i, 1]))
                            value = situ_and_mul(gate, up, beta, linear_beta)
                            hidden[token, tid + 256 * i] = c.BFloat16(value)
        # Late release: the persistent experts must not take SMs from the down GEMM.
        if c.const_expr(not self.early):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def select(self, key, threshold, buffers):
        """B>8 candidates (keys at or above `threshold`) append to `dense` at a
        per-warp offset from the shared count, then rank themselves: 8 threads per
        candidate (4 past 32 candidates) each count their share of the candidates above
        it (key, then lower expert). Ranks below 16 store the expert and its sigmoid."""
        dense, sig, chosen, picked, found = buffers
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % 32
        packed = cute.make_rmem_tensor(4, Uint64)
        ballots = cute.make_rmem_tensor(4, Uint32)
        total = Int32(0)
        for i in c.range_constexpr(4):  # packed 0: not a candidate
            expert = self.expert(tid, i)
            hit = (expert < self.experts) & (key[i] >= threshold)
            ballots[i] = cute.arch.vote_ballot_sync(hit)
            packed[i] = Uint64(0)
            if hit:
                packed[i] = (Uint64(key[i]) << 32) | Uint64(~Uint32(expert))
            total += cute.arch.popc(ballots[i])
        offset = Int32(0)
        if (lane == 0) & (total > 0):
            offset = shared_add(found.iterator, total)
        offset = cute.arch.shuffle_sync(offset, 0)
        below = (Uint32(1) << lane) - Uint32(1)
        for i in c.range_constexpr(4):
            if packed[i] != Uint64(0):
                dense[offset + cute.arch.popc(ballots[i] & below)] = packed[i]
            offset += cute.arch.popc(ballots[i])
        cute.arch.sync_threads()
        n = found[0]
        if n <= 32:  # usually: 8 threads per candidate, 4 slots each
            part, index = tid % 8, tid // 8
            mine, rank = Uint64(0), Int32(0)
            if index < n:
                mine = Uint64(dense[index])
            for k in c.range_constexpr(4):  # slots past n do not count
                j = part + 8 * k
                rank += Int32((j < n) & (Uint64(dense[j]) > mine))
            for shift in c.range_constexpr(3):
                rank += cute.arch.shuffle_sync_bfly(rank, 1 << shift)
            if (part == 0) & (index < n) & (rank < 16):
                expert = Int32(~Uint32(mine))
                chosen[rank], picked[rank] = expert, sig[expert]
        else:
            part = tid % 4
            for first in c.range(0, n, 64, unroll=1):
                index = first + tid // 4
                mine, rank = Uint64(0), Int32(0)
                if index < n:
                    mine = Uint64(dense[index])
                if n <= 64:  # every load issues at once; slots past n do not count
                    for k in c.range_constexpr(16):
                        j = part + 4 * k
                        rank += Int32((j < n) & (Uint64(dense[j]) > mine))
                else:
                    for j in c.range(part, n, 4, unroll=2):
                        rank += Int32(Uint64(dense[j]) > mine)
                rank += cute.arch.shuffle_sync_bfly(rank, 1)
                rank += cute.arch.shuffle_sync_bfly(rank, 2)
                if (part == 0) & (index < n) & (rank < 16):
                    expert = Int32(~Uint32(mine))
                    chosen[rank], picked[rank] = expert, sig[expert]
        cute.arch.sync_threads()

    @cute.jit
    def publish(self, chosen, picked, ids, weights, scale, token):
        """Warp 0: the 16 ids by rank and their sigmoids renormalized (lane r holds
        rank r; the butterfly sums in the same order for every lane)."""
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % 32
        if tid < 32:
            value = c.Float32(0)
            if lane < 16:
                ids[token, lane] = chosen[lane]
                value = picked[lane]
            total = value
            for shift in c.range_constexpr(4):
                total += cute.arch.shuffle_sync_bfly(total, 1 << shift)
            if lane < 16:
                value = routing_weight(value, total, scale, renorm=self.renorm)
                weights[token, lane] = c.BFloat16(value)

    def expert(self, tid, i):
        return tid * 4 + i if self.polled else tid + i * 256

    @cute.jit
    def copy(self, base, latent, token, tid, count: c.Constexpr[int], plan=None):
        got = poll(base, 2048, count, site="moe.front.poll_logits")
        for i in c.range_constexpr(count):
            dst = latent.iterator + token * latent.stride[0] + (tid + 256 * i) * 8
            words = [got[i, k] for k in range(4)]
            store_words(dst, words)
            rearm(base + i * 2048)
            if c.const_expr(plan is not None):
                plan_chunk(plan, token, tid + 256 * i, words)

    @cute.jit
    def route(self, logits, bias, ids, weights, scale, token, tid, mailbox):
        """Exact top16 by threads [0, 256): candidates at or above the 16th largest
        lane-group maximum are compacted and ranked by an unrolled 64-way compare."""
        warp, lane = tid // 32, tid % 32
        smem = c.utils.SmemAllocator()
        km = alloc(smem, Uint32, (8, 32))
        cand, dense = (alloc(smem, Uint64, shape) for shape in ((8, 128), 64))
        sig = alloc(smem, c.Float32, 1024)
        counts = alloc(smem, Int32, 8)
        cutoff = alloc(smem, Uint32, 1)
        chosen = alloc(smem, Int32, 16)
        if c.const_expr(self.lean or self.fastsel):  # candidate count; the chosen experts' sigmoids
            found, picked = alloc(smem, Int32, 1), alloc(smem, c.Float32, 16)
        # Thread t owns experts t + 256 i, or 4 t + i when polling 16-byte chunks.
        offsets = cute.make_rmem_tensor(4, c.Float32)
        for i in c.range_constexpr(4):  # bias is a weight: load before the wait
            offsets[i] = c.Float32(0)
            if self.expert(tid, i) < self.experts:
                offsets[i] = bias[self.expert(tid, i)]
        raw = cute.make_rmem_tensor(4, c.Float32)
        key, top = cute.make_rmem_tensor(4, Uint32), Uint32(0)
        for i in c.range_constexpr(4):
            key[i] = Uint32(0)
        if c.const_expr(self.polled):
            if tid < 224:
                cell = mailbox.iterator + token * mailbox.shape[2] + 3584 + tid * 8
                got = poll(cell, 0, 1, site="moe.front.poll_cell")
                rearm(cell)
                for i in c.range_constexpr(4):
                    raw[i] = bits_float(got[0, i])
                if c.const_expr(self.lean):  # all four experts: one block, no branches
                    scores = [routing_sigmoid(raw[i]) for i in range(4)]
                    for i in c.range_constexpr(4):
                        sig[4 * tid + i] = scores[i]
                        key[i] = ordered(routing_add(scores[i], offsets[i]))
            if c.const_expr(not self.lean and not self.rs_nowait):
                cute.arch.griddepcontrol_wait()
            if c.const_expr(self.rs_stub):  # ROUTESITU-1 select stub (bench only)
                if tid < 16:
                    ids[token, tid] = tid
                    weights[token, tid] = c.BFloat16(c.Float32(0.0625))
                return
        else:
            cute.arch.griddepcontrol_wait()
            for i in c.range_constexpr(4):
                if self.expert(tid, i) < self.experts:
                    raw[i] = logits[token, self.expert(tid, i)]
        for i in c.range_constexpr(4):
            expert = self.expert(tid, i)
            if c.const_expr(not (self.lean and self.polled)):  # noqa: SIM102
                if expert < self.experts:
                    score = routing_sigmoid(raw[i])
                    sig[expert] = score
                    key[i] = ordered(routing_add(score, offsets[i]))
            top = max(top, key[i])
        km[warp, lane] = top
        if c.const_expr(self.lean or self.fastsel):  # noqa: SIM102
            if tid == 0:
                found[0] = Int32(0)
        cute.arch.sync_threads()
        if warp == 0:
            group = km[0, lane]
            for w in c.range_constexpr(1, 8):
                group = max(group, km[w, lane])
            km[0, lane] = group
            cute.arch.sync_warp()
            rank = Int32(0)
            for j in c.range_constexpr(32):
                rank += Int32(km[0, j] > group)
            low = redux(group if rank < 16 else Uint32(0xFFFFFFFF))
            if lane == 0:
                cutoff[0] = low
        cute.arch.sync_threads()
        if c.const_expr(self.lean or self.fastsel):
            dense = view(cand.iterator, 0, Uint64, (1024,))
            self.select(key, cutoff[0], (dense, sig, chosen, picked, found))
            self.publish(chosen, picked, ids, weights, scale, token)
            return
        threshold, offset = cutoff[0], Int32(0)
        for i in c.range_constexpr(4):
            expert = self.expert(tid, i)
            hit = (expert < self.experts) & (key[i] >= threshold)
            ballot = cute.arch.vote_ballot_sync(hit)
            if hit:
                below = cute.arch.popc(ballot & ((Uint32(1) << lane) - Uint32(1)))
                packed = (Uint64(key[i]) << 32) | Uint64(~Uint32(expert))
                cand[warp, offset + below] = packed
            offset += cute.arch.popc(ballot)
        if lane == 0:
            counts[warp] = offset
        cute.arch.sync_threads()
        if warp == 0:
            n = Int32(0)
            for v in c.range_constexpr(8):
                n += counts[v]
            for half in c.range_constexpr(2):  # compact the regions densely
                index = lane + 32 * half
                rest, region = Int32(index), Int32(0)
                for v in c.range_constexpr(8):
                    if (region == v) & (rest >= counts[v]):
                        rest -= counts[v]
                        region += 1
                value = Uint64(0)
                if index < n:
                    value = cand[region, rest]
                dense[index] = value
            cute.arch.sync_warp()
            if n <= 64:
                for half in c.range_constexpr(2):
                    mine, rank = dense[lane + 32 * half], Int32(0)
                    for j in c.range_constexpr(64):
                        rank += Int32(dense[j] > mine)
                    if (lane + 32 * half < n) & (rank < 16):
                        chosen[rank] = Int32(~Uint32(mine))
            else:  # rare: rank every candidate against all regions
                for q in range(lane, n, 32):
                    rest, region = Int32(q), Int32(0)
                    for v in c.range_constexpr(8):
                        if (region == v) & (rest >= counts[v]):
                            rest -= counts[v]
                            region += 1
                    mine, rank = cand[region, rest], Int32(0)
                    for v in c.range_constexpr(8):
                        for j in range(counts[v]):
                            rank += Int32(cand[v, j] > mine)
                    if rank < 16:
                        chosen[rank] = Int32(~Uint32(mine))
            cute.arch.sync_warp()
            expert, value = chosen[lane % 16], c.Float32(0)
            if lane < 16:
                ids[token, lane] = expert
                value = sig[expert]
            total = value
            for shift in c.range_constexpr(4):
                total += cute.arch.shuffle_sync_bfly(total, 1 << shift)
            if lane < 16:
                value = routing_weight(value, total, scale, renorm=self.renorm)
                weights[token, lane] = c.BFloat16(value)


# Front GEMM geometry "ks.kb.tg.rt.ch" per batch, by packed rows (TP8 560, TP16 288),
# from GB300 sweeps. ks: cluster K-split; kb: 32-wide
# K blocks per warp, so a row tile takes 224 / (ks * kb) warps (at most 16); tg: tokens
# per group (0: the single-pass path); rt: 16-row tiles per CTA; ch: accumulator chains
# per 8-token tile (0: 4 / tiles per group).
FRONT = {
    560: "1-4:4.14.0.1.0,5-32:16.7.16.5.2,33-64:16.14.16.5.2",
    288: "1-4:4.14.0.1.0,5-64:16.7.16.3.2",
    # TP32 packed front (28 router rows padded to 32 + 112 latent): B8 on the token-group path (per-warp partials st.async to
    # owner CTAs + mbarrier, no cluster barriers / serial DSMEM gather). Bitwise vs the single pass.
    144: "8:4.14.8.1.0",
}
WIDTH = 3584 + 2 * 896  # front mailbox row: BF16 latent, then FP32 logit words
# Batches whose shared expert is the fused kernel (``SharedUmma``), not the split-K
# chain; of those, split batches run gate/up + SiTU beside the front and the down rows
# (``SharedDown``) on SPLIT SMs beside the routed experts (0: fused).
FUSED, SPLIT = "9-64:1", "9-12:6,13-24:4,25-64:2"
# Per-TP overrides of SPLIT entries, (q = 1, verify steps): on real prompts (GB300
# SPEED-Bench 8k mixed) SharedDown on 2 SMs (~123 us at M32) outlasts the experts (TP8
# q=1 B32: 3 SMs, -5.4% step). Verify steps (q > 1) share experts among a request's q
# tokens: TP8 DL7 M16/32/64 -5.9/-12.9/-1.1%, TP16 M32 -5.9%.
# TP8 verify 9-12 rows (two requests at k = 4): SharedDown on 12 SMs instead of 6, so
# it no longer outlasts the routed experts (decode-step A/B: -6% per token; 8 and 16
# SMs were slower). Decode-step A/B at 131K context, per token, TP8 verify 17-40 rows
# (four to eight requests): 6 SMs instead of 4 at 17-32 rows, -4.4/-4.0/-1.2% at 4/5/6
# requests; then 8 SMs at 17-24 rows, a further -2.1% at 4 requests; 6 SMs instead of
# 3 at 33-40 rows, -4.0/-2.5% at 7/8 requests.
SPLITS = {
    8: ("25-32:3", "9-12:12,13-16:6,17-24:8,25-40:6,41-64:3"),
    16: ("", "25-32:3"),
}
# K31_T8T_SD15=1: TP8 verify 13-16 rows (three requests at k = 4) run SharedDown on 12
# SMs, as 9-12 rows do. On 6 SMs it outlasts the routed
# experts whenever they take less, and the tail, launched after the side stream's last
# kernel, starts only then (2-node TP8 + DCP8 131K profile windows: 34-54% of layers).
# SharedDown computes each 64-row tile whole on one CTA, so the SM count does not
# change its output. Default on with VLLM_KIMI_K3_LOW_LATENCY_DECODE, else off.
if low_latency("K31_T8T_SD15") == "1":
    SPLITS[8] = (SPLITS[8][0], SPLITS[8][1].replace("13-16:6", "13-16:12"))
# Split-K shared-expert batches whose routing kernel releases the persistent experts
# at entry (``RouteSitu.early``): their launch and prologue (mbarriers, tensor maps,
# TMEM, x image; ~3.8 us after a late release at TP8 B5, all after the ids exist)
# overlap the cross-rank logit wait and the ranking. The routing kernel starts after
# the shared expert's split-K gate/up GEMM has taken its SMs, so the early experts
# do not starve it. GB300 TP8 K3.1 DSpark k=4 step, ms: DCP8 R1 136K 9.465 -> 9.371,
# TP8 R1 32K 8.858 -> 8.794.
# TP16: the published verify batches (tail_runtime.PUB8), whose tail polls the shared
# rows like TP8 B5-8's. K31_PUB8_JOIN=1 (default on with
# VLLM_KIMI_K3_LOW_LATENCY_DECODE) keeps them ungated instead: the shared expert
# on the side stream, the experts released after the ranking, and the tail launched
# after the side stream's last kernel (as for the front tail), so it never holds SMs
# while the experts and the shared expert still run.
_join = low_latency("K31_PUB8_JOIN") == "1"
EARLY_ROUTE = {8: "5-8:1", 16: "" if _join else PUB8[16]}
# Split-K shared-expert batches whose down GEMM peer-stores its rows into the MoE
# tail's RS mailboxes itself (`PreparedProjection.run_push`) instead of a push launch
# after it; the same bytes in the same slots. K31_PUB8_DPUSH=1 (default on with
# VLLM_KIMI_K3_LOW_LATENCY_DECODE): the TP16 published batches.
DOWN_PUSH = {8: "", 16: PUB8[16] if low_latency("K31_PUB8_DPUSH") == "1" else ""}
# Split batches whose front GEMM rows join the gate/up kernel as extra M-tiles (one
# kernel instead of two that slow each other ~2x side by side). TP8 from 33 rows: on
# verify steps at k = 4 (seven and eight requests), decode-step A/B at 131K context,
# per token, -2.0% (mean of both batch sizes and two jobs).
MERGED = {8: "33-64:1", 16: "33-64:1"}
# Shared-expert split-K tactics (M tile, N tile, split, stages) by width (TP8 768, TP16
# 384): gate_up, then down.
SHARED_TACTICS = {
    768: (
        "1-8:128.8.4.6,9-16:64.16.4.10,17-32:64.32.4.8,33-64:64.64.4.5",
        "1-8:128.8.1.6,9-16:64.16.1.6,17-32:64.32.1.6,33-64:64.64.1.6",
    ),
    384: (
        "1-16:64.8.4.8,17-32:64.16.4.10,33-64:64.32.4.8",
        "1-8:128.8.1.3,9-16:64.16.1.3,17-32:64.32.1.3,33-64:64.64.1.3",
    ),
    # TP32 (k31-gb300 TP32-C): gate/up as at 384 rows (K 7168). No split-K down: the shard's
    # down K is 192 (6144 / 32), and split-K takes K // 128 // split whole tiles, so any
    # split-K tactic would drop columns 128-191 (2048 of the 6144 shared-expert channels).
    # Batches that run this down (TP32 B1-7, B8 with K31_SHARED_SD=0) use cuBLAS
    # (`SharedFront.down_vendor`); B8 runs SharedDownSitu and B9+ the fused kernel.
    192: ("1-16:64.8.4.8,17-32:64.16.4.10,33-64:64.32.4.8", ""),
}
# K31_SHARED_SD=<batch table of SMs> (k31-gb300 SHARED lane; default 8:16): split-K
# shared-expert batches whose down GEMM + push runs as `SharedDownSitu` on that many
# persistent CTAs instead of the SiTU launch + `SplitKPushGemm`'s one-tile CTAs. The
# CTAs launch programmatically behind the gate/up GEMM, so they hold their SMs before
# the routed experts' grid takes the rest (the experts' grid shrinks to leave them),
# stream the down weights while gate/up runs and compute SiTU after the wait. TP16 B8
# (8 rows) with 136-CTA experts left the 56 one-tile down CTAs 16 SMs: four waves, the
# shared branch then ended with the experts (in-step: 15.3 us after SiTU). Same push
# bits (K16-ordered FP32 MMAs, RN BF16, -0 made +0). K31_SHARED_SD_PF=0: no L2
# prefetch of the down boxes past the first ring.
# K31_SHARED_SD_M: weight rows per down tile / MMA (64 or 128); K31_SHARED_SD_FUSED=0:
# keep the SiTU kernel (launched with an entry release, so the down CTAs still
# launch behind gate/up) and copy h in.
# Default on (8:16) for the TP16 B8 push path (k31-gb300 AR-5 in-step A/B: final hidden
# bitwise vs off, -0.012..-0.028 ms/step at 78K natural and forced D 54-128).
# K31_SHARED_SD= (empty) or 0 restores the SiTU + SplitKPushGemm down.
SHARED_SD = os.environ.get("K31_SHARED_SD", "8:16")
SHARED_SD = "" if SHARED_SD == "0" else SHARED_SD
SHARED_SD_PF = os.environ.get("K31_SHARED_SD_PF", "1") == "1"
SHARED_SD_M = int(os.environ.get("K31_SHARED_SD_M", "128"))
SHARED_SD_FUSED = os.environ.get("K31_SHARED_SD_FUSED", "0") == "1"
# K31_SHARED_SD_EARLY=0: gate/up keeps releasing its dependents after its last weight
# box (else at entry, so the down CTAs take their SMs at once).
SHARED_SD_EARLY = os.environ.get("K31_SHARED_SD_EARLY", "1") == "1"
# W112: TP8 rows 65-112 (the full step past 64 rows) take the 33-64 rows' shape:
# the fused shared expert, split (its down rows on SharedDown beside the routed
# experts), with the MoE front rows merged into the gate/up kernel. Their routing is
# the wide engine's (`SharedFront` `listed`). The split-K tactics are only the tables'
# completion (those rows never run the split-K chain). SharedDown SMs (taken from the
# routed experts' grid): 65-88 rows the whole batch on three SMs; 89-112 rows two
# token halves on two SMs each (`shared.SharedDown`). K31_W112_SD=<table> overrides
# (rows that run halves need an even SM count).
W112_SD = os.environ.get("K31_W112_SD", f"65-88:3,89-{W112_ROWS}:4")
if W112:
    FUSED = f"9-{W112_ROWS}:1"
    SPLIT += "," + W112_SD
    SPLITS[8] = tuple(table + "," + W112_SD for table in SPLITS[8])
    MERGED[8] = f"33-{W112_ROWS}:1"
    SHARED_TACTICS[768] = (
        SHARED_TACTICS[768][0] + f",65-{W112_ROWS}:64.64.4.5",
        SHARED_TACTICS[768][1] + f",65-{W112_ROWS}:64.64.1.6",
    )


# TP32 (k31-gb300 TP32-C): the TP16 batch tables (shared-expert tactics: SHARED_TACTICS[192]).
for _t in (SPLITS, EARLY_ROUTE, DOWN_PUSH, MERGED):
    _t[32] = _t[16]
# EXPSOL-2 (k31-gb300 12-11): TP32 releases the routed experts at the routing kernel's entry for the published
# batches even with K31_PUB8_JOIN=1 (EARLY_ROUTE[32] = PUB8[32]; the shared-expert join is unchanged). The
# experts' exit was launch-gated (exit = max(launch + 14.8, route + 12.8) us); in-step BASE 6 (expsol2_h1,
# 4 visits, bitwise): -0.040 / -0.045 ms/step at forced D79 / D95. K31_TP32_EARLY_ROUTE=0 restores the release
# after the ranking.
if os.environ.get("K31_TP32_EARLY_ROUTE", "1") == "1" and PUB8.get(16):
    EARLY_ROUTE[32] = PUB8[16]
# K31_TP32_SHARED_GU12 (ROLE-EXPERTS-3, default ON from BASE 9; =0 opts out): TP32 B1-16 shared gate/up on 12 CTAs (128.8.4.6: three M=128
# tiles x the same 4-way cluster K split as 64.8.4.8, so the same FP32 sums: bitwise) and SharedDownSitu launched at the
# gate/up's last weight box instead of its entry. Today 24 gate/up + 16 SD CTAs (1/SM) hold 40 SMs when the 136-CTA
# experts release at RouteSitu entry, so ~24 experts CTAs start late; with GU12 the experts' 136 + gate/up 12 fit (148)
# and SD takes the SMs gate/up frees. In-step BASE 8 (roleexp_gu1, 3 visits, bitwise): -0.067 / -0.066 ms/step at
# forced D79 / D95 (SD late alone -0.047 / -0.043; shared-branch ceiling -0.12, facts 53.25).
TP32_SHARED_GU12 = os.environ.get("K31_TP32_SHARED_GU12", "1") == "1"
if TP32_SHARED_GU12:
    SHARED_TACTICS[192] = ("1-16:128.8.4.6," + SHARED_TACTICS[192][0].split(",", 1)[1], SHARED_TACTICS[192][1])
# Bench knob (ROLE-EXPERTS-3, never served): K31_SHARED_GU_TAC=<batch table> replaces the TP32 gate/up tactic table.
_GU_TAC = os.environ.get("K31_SHARED_GU_TAC", "")
if _GU_TAC:
    SHARED_TACTICS[192] = (_GU_TAC, SHARED_TACTICS[192][1])


@functools.cache
def front_table(n):
    return batch_table(FRONT.get(n, ""))


def front_ks(batch, n):
    return front_table(n).get(batch, (4,))[0]


def front_geometry(batch, n, ks, kb=None, tg=None, rt=None, ch=None):
    """(rt, kq, staged, tg, ch) of the front GEMM over `n` rows. Unset arguments come
    from the table when `ks` is its K-split, else from the single pass; token groups
    whose x slice does not fit in SMEM fall back to the single pass."""
    entry = front_table(n).get(batch, ())
    table = entry[1:] if entry[:1] == (ks,) else (14, 0, 1, 0)
    kb, tg, rt, ch = (t if v is None else v for v, t in zip((kb, tg, rt, ch), table))
    kq = min(16, 224 // (ks * kb))
    kb, nt = 224 // (ks * kq), -(-batch // 8)
    staged = max(kb - 8, 0) if kq == 16 else 0
    used = (
        rt * kq * (nt * 544 + max(staged, 1) * 1024) + -(-nt * rt // ks) * ks * kq * 512
    )
    if nt * 8 * (7168 // ks * 2 + 64) > 220 * 1024 - used:
        tg = 0
    return rt, kq, staged, tg, ch


@functools.cache
def compile_route(
    batch, shared, renorm, roles, device, polled=False, plan=False, early=None,
    rows=64,
):  # fmt: skip
    """`early` (default: B<=2) releases the persistent experts at entry; `rows`: the
    front mailbox's rows."""
    early = batch <= 2 if early is None else early
    kernel = RouteSitu(batch, shared, renorm, early, roles, polled, plan)
    f32 = c.Float32
    args: tuple = (fake((batch, 896), None, f32), fake((896,), None, f32))
    args += (
        fake((batch, 16), None, c.Int32),
        fake((batch, 16)),
        fake((1, rows, WIDTH)),
    )
    args += (fake((batch, 3584)), fake((batch, 2 * shared), None, f32))
    args += (fake((batch, shared)), *(f32(v) for v in (1, 4, 25)))
    args += (fake((PLAN_BYTES,), None, c.Uint8),) * plan + (make_fake_stream(),)
    with torch.accelerator.device_index(device):
        return cute.compile(kernel, *args)


@functools.cache
def compile_publish(
    n, split, valid, batch, device, ks, geometry=None, rows=64,
    *, direct_owner=False, x_issuer=False,
):
    """Front GEMM that only publishes; routing then runs in the polled kernel.
    `rows`: the front mailbox's rows."""
    rt, kq, staged, tg, ch = geometry or front_geometry(batch, n, ks)
    kernel = WsGemm(
        n,
        7168,
        batch,
        rt,
        kq,
        staged,
        split,
        valid,
        ks,
        tg,
        ch,
        direct_owner=direct_owner,
        x_issuer=x_issuer,
    )
    args: tuple = (fake((batch, 7168)), fake((n, 7168)), fake((1, rows, WIDTH)))
    args += (c.Int64(0), c.Int32(0), c.Int32(0), fake((batch, 896), None, c.Float32))
    with torch.accelerator.device_index(device):
        return cute.compile(kernel, *args, make_fake_stream())


class SharedFront:
    def __init__(
        self, moe, packed, box, storage, batches, beta, linear_beta, plan=None,
        counters=None, q=1, listed=None,
    ):  # fmt: skip
        """`plan`: the experts' plan buffer, written by the routing kernel at B>8;
        `counters`: the fused shared expert's model-owned barrier counters; `q`: the
        deployment's verify length (its SPLITS entries); `listed` (W112): the
        wide experts' buffers (workspace, plan, routing lists) of the batches past
        64 rows, which route with `wide.WideRouteSharded` from the front mailbox
        (top16, the experts' routing lists and their wide MXFP8 plan)."""
        experts = moe.shared_experts
        gate_up, down = experts.gate_up_proj.weight, experts.down_proj.weight
        self.shared = shared = gate_up.shape[0] // 2
        tp = 6144 // shared
        shard, valid = 3584 // tp, 896 // tp
        self.device, self.packed, self.storage = packed.device, to_cute(packed), storage
        gu, dn = map(batch_table, SHARED_TACTICS[shared])
        self.gate_up = PreparedProjection(
            gate_up, {b: gu[b] for b in batches}, output_dtype=torch.float32
        ).prepare()
        # Batches with no split-K down tactic (SHARED_TACTICS[192]: TP32), or one that would
        # drop K tiles (K % (128 x split); PreparedProjection refuses it), run the down on
        # cuBLAS (BF16 out, full K) through the non-push path (the tail pushes the rows).
        # SharedDownSitu batches (TP32 B8, the k = 7 served step) and the fused batches never
        # run this down: their kernels are unchanged.
        k_down = down.shape[1]
        self.down_vendor = {b for b in batches if b not in dn or k_down % (128 * dn[b][2])}
        self.down = PreparedProjection(
            down, {b: dn[b] for b in batches if b not in self.down_vendor}
        ).prepare()
        for b in self.down_vendor:
            self.down.vendor[b] = lambda x, out, w=down: torch.mm(x, w.t(), out=out)
            self.down.kernels[b] = None
        scale, renorm = moe.routed_scaling_factor, moe.moe_renormalize
        self.scalars = tuple(map(c.Float32, (scale, beta, linear_beta)))
        self.box: tuple = (to_cute(box.buffer), c.Int64(box.mc))
        self.box += (c.Int32(box.rank * valid), c.Int32(box.rank * shard))
        # ROUTESITU-1 copyoff arm: the latent goes to spare rows nobody polls.
        self.rs_box = self.box[:3] + (c.Int32(box.rank * shard + RS_X_ROW * WIDTH),)
        self.rs_copyoff: set = set()
        bias = to_cute(moe.gate.e_score_correction_bias)
        dev, n = packed.device.index, packed.shape[0]
        self.publish_shape = n, n - shard, valid
        fused = batch_table(FUSED)
        fused = {b for b in batches if b > 8 and counters is not None and fused.get(b)}
        verify = q > 1
        split = batch_table(f"{SPLIT},{SPLITS[tp][verify]}")
        self.split = {b: split[b] for b in fused if split.get(b)}  # down SMs
        if fused:  # TMA maps and counters of the fused kernel
            self.maps = weight_maps(gate_up, down)
            self.fused = to_cute(self.maps, 64), to_cute(counters)
        merged = batch_table(MERGED[tp])
        self.merged = {b for b in self.split if merged.get(b)}
        if self.merged:  # gate/up, down and front maps; unused RS arguments
            self.merged_maps = weight_maps(gate_up, down, front=packed)
            # Kept alive here: a CuTe view does not hold its tensor.
            self.unused = torch.zeros(tp, dtype=torch.int64, device=packed.device)
            self.merged_args = to_cute(self.merged_maps, 64), to_cute(self.unused)
            geometry = (n, n - shard, valid, box.buffer.shape[-1])
        self.plans: dict[int, tuple] = {}
        early = batch_table(EARLY_ROUTE[tp])
        self.early = {b for b in batches if early.get(b) and b <= 8 and b not in fused}
        # K31_EXP8: the claimed grouped batches (experts_runtime.EXP8), which run no
        # unit-table kernel, release the experts at the routing kernel's entry so
        # their launch and prologue overlap routing (experts_runtime.EXP8_EARLY;
        # the tail joins are unchanged).
        release = {b for b in batches if b > 8 and EXP8_EARLY and EXP8[tp].get(b)}
        push = batch_table(DOWN_PUSH[tp])
        pushed = [b for b in batches if push.get(b) and b not in fused]
        self.pushed = {
            b: self.down.push_kernel(b, tp) for b in pushed if b not in self.down_vendor
        }
        # K31_SHARED_SD batches: SharedDownSitu on that many SMs (beside the experts).
        sd = batch_table(SHARED_SD)
        self.sd_sms = {b: sd[b] for b in pushed if sd.get(b)}
        knobs = (SHARED_SD_PF, SHARED_SD_FUSED, SHARED_SD_M)
        self.sd = {
            b: compile_down_situ(tp, b, dev, sms, *knobs)
            for b, sms in self.sd_sms.items()
        }
        self.sd_situ = {  # the SiTU kernel releasing the down CTAs at its entry
            b: compile_route(b, shared, renorm, (False, False, True), dev,
                             rows=STEP_CAP, early=True)
            for b in self.sd if not SHARED_SD_FUSED
        }  # fmt: skip
        sd_early = SHARED_SD_EARLY and not (tp == 32 and TP32_SHARED_GU12)
        for b in self.sd:  # gate/up releases the SiTU + down launches at entry
            if sd_early:
                self.gate_up.release_early(b)
        if self.sd:
            self.sd_maps = weight_maps(gate_up, down)
            self.sd_args = to_cute(self.sd_maps, 64)
        # W112 batches past 64 rows (merged): (routing kernel, its arguments,
        # the routing lists the experts take in place of the ids). The routing kernel
        # releases the experts at entry (the front kernel holds its TMEM by then).
        self.listed: dict[int, tuple] = {}
        rows = box.buffer.shape[1]  # the front mailbox's rows (STEP_CAP)
        for b in batches:
            views = tuple(t[:b] for t in storage)
            logits, gate, ids, weights, h, _, latent = map(to_cute, views)
            if listed is not None and b > 64 and b in self.merged:
                from .wide import compile_sharded_route

                route = compile_sharded_route(b, renorm, tp, dev, rows, early=True)
                wide = (listed["plan"], listed["lists"], listed["workspace"])
                tail = (*map(to_cute, wide), self.scalars[0])
                work = (self.box[0], bias, ids, weights, *tail)
                self.listed[b] = route, work, listed["lists"]
                args = (logits, bias, ids, weights, self.box[0], latent, gate, h)
                gate = compile_shared(tp, b, dev, True, geometry)
                code = gate, compile_down(tp, b, dev, self.split[b])
                self.plans[b] = views, None, None, None, args + self.scalars, (), code
                continue
            front = compile_publish(
                n, n - shard, valid, b, dev, front_ks(b, n), rows=STEP_CAP
            )
            planned = plan is not None and b > 8
            roles = (True, True, False)
            if "copyoff" in RS_X and b <= 8 and not planned and b not in self.merged:
                roles = (True, False, False)
                self.rs_copyoff.add(b)
            released = b in self.early or b in release or None
            route = compile_route(
                b, shared, renorm, roles, dev, True, planned, released, STEP_CAP
            )
            situ = compile_route(
                b, shared, renorm, (False, False, True), dev, rows=STEP_CAP
            )
            args = (logits, bias, ids, weights, self.box[0], latent, gate, h)
            extra = (to_cute(plan),) if planned else ()
            code = None
            if b in self.merged:
                gate = compile_shared(tp, b, dev, True, geometry)
                code = gate, compile_down(tp, b, dev, self.split[b])
            elif b in self.split:
                gate = compile_shared(tp, b, dev, gate=True)
                code = gate, compile_down(tp, b, dev, self.split[b])
            elif b in fused:
                code = compile_shared(tp, b, dev)
            self.plans[b] = views, front, route, situ, args + self.scalars, extra, code

    def verify_front(self, b):
        """Specialize publication only in the standalone TP8 k5 graph."""
        # B3 and B4 also use the wide shared gate here. B2 sets it in verify_gate.
        wide = b == 18 and self.split.get(b) == 8
        wide = wide or (b == 24 and self.split.get(b) == 6)
        two = b == 12 and self.split.get(b) == 12 and b not in self.listed
        issuer = (wide or two) and self.shared == 768 and self.planned(b)
        if (not issuer and b not in (6, 12, 30)) or b in self.merged:
            return self
        if self.publish_shape != (560, 112, 112) or front_ks(b, 560) != 16:
            return self
        geometry = front_geometry(b, 560, 16)
        if geometry != (5, 2, 0, 16, 2):
            return self
        # Stage two weight blocks for one or two six-token verifies.
        if b in (6, 12):
            geometry = (5, 2, 2, 16, 2)
        # One extra warp loads X and publishes on the selected verification shapes.
        front = compile_publish(
            *self.publish_shape,
            b,
            self.device.index,
            16,
            geometry,
            STEP_CAP,
            direct_owner=True,
            x_issuer=issuer,
        )
        alt = copy(self)
        alt.plans = self.plans.copy()
        views, _, route, situ, args, extra, code = self.plans[b]
        if wide:
            gate = compile_shared(8, b, self.device.index, gate=True, wide_gate=True)
            code = gate, code[1]
        alt.plans[b] = views, front, route, situ, args, extra, code
        return alt

    def verify_gate(self, b):
        """Leave more SMs for routing during the TP8 k5 shared gate."""
        splits = {12: 12, 30: 6}
        if (
            b not in splits
            or self.shared != 768
            or self.split.get(b) != splits[b]
            or b in self.merged
        ):
            return self
        alt = copy(self)
        alt.plans = self.plans.copy()
        *args, (_, down) = self.plans[b]
        gate = compile_shared(8, b, self.device.index, gate=True, wide_gate=True)
        alt.plans[b] = (*args, (gate, down))
        return alt

    def route(self, x):
        """Router logits + published down shard, then top16 and the latent copy (and
        at B>8 the experts' MXFP8 plan). Merged batches publish them from the gate/up
        kernel, which also leaves h for `shared_expert`'s down rows."""
        views, front, route, _, args, extra, code = self.plans[x.shape[0]]
        s = stream(self.device)
        if x.shape[0] in self.merged:
            maps, unused = self.merged_args
            work = (to_cute(x), maps, args[7], self.fused[1], unused)
            work += (Int32(0), Int32(0), Int32(CAP), *self.scalars[1:], *self.box[1:])
            code[0](*work, s)
        else:
            box = self.rs_box if x.shape[0] in self.rs_copyoff else self.box
            front(to_cute(x), self.packed, *box, args[0], s)
        if x.shape[0] in self.listed:  # the wide routing; the experts take the lists
            sharded, routing, lists = self.listed[x.shape[0]]
            sharded(*routing, s)
            return lists, views[3], views[6]
        route(*args, *extra, s)
        return views[2], views[3], views[6]

    def merged_batch(self, batch):
        return batch in self.merged

    def planned(self, batch):
        return batch in self.listed or bool(self.plans[batch][5])

    def gated(self, batch):
        """`EARLY_ROUTE` batches: their split-K shared expert runs on the urgent
        side stream and their tail does not join it (`PreparedMoE.finish`)."""
        return batch in self.early

    def shared_expert(self, x, tail):
        """The shared expert's rows into the tail's RS mailboxes (`tail.push`); the
        fused kernel peer-stores them itself and leaves the returned rows unwritten.
        Returns (rows, the split's down launch to run beside the experts, or None)."""
        views, _, _, situ, args, _, code = self.plans[x.shape[0]]
        s = stream(self.device)
        if code is not None:
            maps, counters = self.fused
            mailbox = (tail.peers, *tail.ring, Int32(CAP))
            front = (to_cute(x), maps, args[7], counters, *mailbox, *self.scalars[1:])
            if x.shape[0] not in self.split:
                code(*front, s)
                return views[5], None
            gate, down = code
            if x.shape[0] not in self.merged:  # merged: h comes from ``route``
                gate(*front, s)
            return views[5], lambda: down(args[7], maps, *mailbox, stream(self.device))
        self.gate_up.run(x, views[1])
        if x.shape[0] in self.sd:  # down + push on the SMs the experts leave
            mailbox = (tail.peers, *tail.ring, Int32(CAP))
            source = args[6]  # FP32 gate/up rows (SiTU fused)
            if x.shape[0] in self.sd_situ:
                self.sd_situ[x.shape[0]](*args, s)
                source = args[7]  # h
            work = (source, self.sd_args, *mailbox, *self.scalars[1:])
            self.sd[x.shape[0]](*work, s)
            return views[5], None
        situ(*args, s)
        if x.shape[0] in self.pushed:
            code, ring = self.pushed[x.shape[0]], (*tail.ring, Int32(CAP))
            shared = self.down.run_push(code, views[4], views[5], tail.peers, *ring)
            return shared, None
        shared = self.down.run(views[4], views[5])
        tail.push(shared)
        return shared, None
