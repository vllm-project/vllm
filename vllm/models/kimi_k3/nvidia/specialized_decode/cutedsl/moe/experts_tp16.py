# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501, SIM102
# mypy: ignore-errors
"""Persistent routed experts: TMA producer, MXFP8 activations, FP4 x MXFP8 FC1/FC2 MMAs,
SiTU hidden exchange and output epilogue. Capacity <= 8 keeps the batch's activations in
SMEM; capacity > 8 (grouped) runs (expert, <= 8 tokens) units whose FC1 stages gather
8-row slices of the grid-quantized batch. Capacity > 64 (wide, up to `WIDE_ROWS`
tokens) is the grouped engine over a wide workspace (`WIDE_UNITS` unit slots, a
`WIDE_ROWS`-row plan), always pregrouped by `ExpertsGroupKernel`."""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int8, Int16, Int32, Int64, Uint8, Uint16, Uint32, Uint64

from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.policy import STEP_CAP
import vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.watchdog as wdog
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.primitives import (
    acquire_tensormap,
    alloc,
    asm,
    bf16,
    bf16x2,
    bits_float,
    commit,
    commit_asm,
    copy_evict,
    copy_g2s,
    fence_tmem,
    float_bits,
    fma,
    fp8_bits,
    free_tmem,
    group_barrier,
    launch,
    load_tma3,
    load_tmem,
    load_volatile,
    load_words,
    multicast_words,
    mx_exponent,
    mx_rescale,
    pack_fp8,
    pack_pair,
    prefetch_bulk,
    prefetch_bytes,
    prefetch_map,
    release_tmem,
    shared_address,
    situ,
    smem_desc,
    smem_words,
    store_shared_words,
    store_words,
    thread,
    unpack_bf16,
    view,
    wait,
    wait_tmem,
)
from vllm.models.kimi_k3.nvidia.specialized_decode.cutedsl.common.twoshot import push

shuffle = cute.arch.shuffle_sync

# K31EXP_STAMP (debug, k31-gb300 EXPERTS lane): device address of a [grid, 128] u64
# buffer; when set, CTAs write %globaltimer stamps at fixed phase points (0 = off: the
# code below is not traced and the kernel is unchanged).
import os as _os

STAMP = int(_os.environ.get("K31EXP_STAMP", "0"))
# u64 stamp slots per CTA (EXPERTS-8: 256; slots 128-191 = per-warp finalize / FC2 stamps)
STAMP_SLOTS = 256
# EXPERTS-8: the EXPERTS-6 MMA-warp per-stage cycle accounting (110-113) and FC1 stage 0/13 clocks (102/103) read clock64
# 4-5 times per stage in the FC1 loop and slow the per-CTA FC1 rate; off unless K31EXP_STAMP_CYC=1.
STAMP_CYC = int(_os.environ.get("K31EXP_STAMP_CYC", "0"))
# EXPERTS-8 (task 3 probe): FINCLAIM line pollers sleep FINSLEEP ns between polls of the 16 staged words (0 = served
# spin). Prices the poll traffic a counter-gated publish would remove; bitwise (same sums, same order).
FINSLEEP = int(_os.environ.get("K31EXP_FINSLEEP", "0"))
# EXPERTS-8 (task 2 stand-in, SPLITALL): with SPLIT2 on, FC1 tiles from claim item SPLIT_AT on are dealt as two K
# halves (-1 = the grid: the served SPLIT2 rule, only tiles past the first wave). SPLIT_AT=0 splits every tile, so at
# D~42 the first wave covers ~half the units (group A) and the second wave the rest (group B), whose FC1 overlaps
# group A's hidden hand-off. Needs FASTFIRST=0 (the fast first-item paths assume a whole first tile).
SPLIT_AT = int(_os.environ.get("K31EXP_SPLIT_AT", "-1"))
# TP32-A: Q32MASK=1: the tp 32 FC1 map is 4-D (K, 192 rows of an expert, K chunks, expert), so tile 1's 64 pad rows are
# TMA out-of-bounds zero fill (no HBM bytes; the box and its tx count unchanged).
# EXPSTRUCT (12-11): K31_TP32_Q32_MASK=1 (with K31_TP32_Q32=1) turns it on for the served q32 decode (-9.6 MB at D84,
# -0.42 us/call b2b, bitwise: the pad rows are zero; `PersistentExperts` checks that at load).
Q32MASK = int(_os.environ.get("K31EXP_Q32MASK", "1" if _os.environ.get("K31_TP32_Q32_MASK", "0") == "1" else "0"))
# TP32-A per-item probes on the STATIC engine (claimed=0, DYN=0; pre-filled ring, no claims): STMID=1 puts every unit in
# FC1 group A (no A/B split); STOFF=k moves every interior FC1 cut of the static split k stages earlier on a
# (grid - 1)-CTA pitch, so each interior CTA streams the last k stages of one tile and the first 14 - k of the next
# (two items + one partial exchange per tile) at the same bytes per CTA as the aligned split on grid - 1 CTAs.
# EXPBUILD2 (k31-gb300 12-11): q32 FC2 boxes. Q32BOX1=1: the q32 FC2 map's box is one 128-element chunk (8 KB tx, 16 KB SMEM)
# instead of two (the served chunk 1 is never read by the "fc2q" MMAs: 3 K32 steps of chunk 0). Q32PACK2=1 (implies BOX1): the two
# FC2 tiles of a claimed item share one 32 KB ring slot (tile j at +0, tile j + 1 at +16 KB; scales at +0 / +512), so twice as many
# FC2 tiles are in flight per CTA and the MMA warp waits / releases one slot per pair. Same MMAs, operands and accumulators: bitwise.
Q32PACK2 = int(_os.environ.get("K31EXP_Q32PACK2", "0"))
Q32BOX1 = int(_os.environ.get("K31EXP_Q32BOX1", "0")) or Q32PACK2
PK2DBG = int(_os.environ.get("K31EXP_PK2DBG", "0"))  # debug bisect bits (1 TMA2 same row, 2 MMA2 A +0, 4 MMA2 scales +0)
STMID = int(_os.environ.get("K31EXP_STMID", "0"))
STOFF = int(_os.environ.get("K31EXP_STOFF", "0"))
# K31EXP_TILEPF (experiment): when > 0, a claimed FC1 tile's producer issues L2 prefetches
# (cp.async.bulk.prefetch.tensor) of the tile's stages TILEPF..13 when the tile starts, so the
# whole 243 KB tile is in flight from HBM, not only the 5 ring stages (cache hint only).
TILEPF = int(_os.environ.get("K31EXP_TILEPF", "0"))
# K31EXP_FOLD (F1 v0, k31-gb300 EXPERTS-2): with publish off, the FC2 epilogue folds each routed
# (token, slot) row straight into an FP32 rank slot: red.add.f32 of w(t, s) x BF16(row) (the served
# per-slot BF16 rounding kept; only the FP32 slot-sum order changes, Q2). `output` then points at
# [8, 3584] FP32 (the slot) followed by the [8, 16] BF16 routing weights at byte FOLD_W. No staged
# rows, no finalize. 0 = off (kernel unchanged).
FOLD = int(_os.environ.get("K31EXP_FOLD", "0"))
FOLD_W = 8 * 3584 * 4
# K31EXP_PLAN (EXPERTS-4 cut C1): the claimed T8 walker reads a plan written once upstream (the router) instead of
# deduplicating the ids in every CTA. `ids` then points at Int32 words: [0] distinct, [1, 129) the distinct experts in
# route's first-occurrence order (-1 padded), [129, 385) the 1024 Int8 token slots (unit u, token t at byte 8 u + t,
# 0xFF absent) = route's SMEM images exactly, so every later phase is unchanged (bitwise). 0 = off.
PLAN = int(_os.environ.get("K31EXP_PLAN", "0"))
PLAN_WORDS = 385
# K31EXP_HREG / K31EXP_EPI1 (EXPERTS-4 cuts C2 / C3), 0 = off.
HREG = int(_os.environ.get("K31EXP_HREG", "0"))
BURSTPAR = int(_os.environ.get("K31EXP_BURSTPAR", "0"))
EPI1 = int(_os.environ.get("K31EXP_EPI1", "0"))
# K31EXP_PLANDIRECT (EXPERTS-6 B1, needs PLAN on the claimed walker): warp 0 reads `distinct` and its first expert
# straight from the plan right after the dependency wait and requests the first item's early FC1 stages before any
# CTA barrier (route_plan's copy + barrier run after). route's first-occurrence table (ring slot 0) is not cleared
# (route_plan never reads it), so no generic store can race the early TMAs. Same stages, same bytes: bitwise.
PLANDIRECT = int(_os.environ.get("K31EXP_PLANDIRECT", "0"))
# K31EXP_WARMBURST (EXPERTS-6 B1b, claimed walker, FASTFIRST 3/4): warp 0 runs ONE loop of two passes over the same
# code: pass 0 before the dependency wait is a dry run of the first-item burst (every arrive / expect_tx / TMA /
# bulk copy predicated off: the instructions are fetched, nothing is issued), then pass 1 waits, runs route_plan
# (PLAN) or route (its CTA barriers pair with the other warps') and issues the real burst. Targets the first-iteration
# stall of the post-wait burst. Same stages: bitwise.
WARMBURST = int(_os.environ.get("K31EXP_WARMBURST", "0"))
# K31EXP_CF1 (EXPERTS-5, cluster-fused F1): the streamed static TP16 engine (DYN=0, claimed 0) launched as clusters of
# CF1 CTAs. Cluster c runs the static partition over the plan's units c, c + G, ... (G = grid / CF1) with grid = CF1 and
# cta = its cluster rank, so every FC1 K-split partner and FC2 consumer of a unit is in the cluster: non-owner FP32
# partials go straight into the owner's SMEM (DSMEM, sentinel words), the owner's `store_hidden` (served SiTU / MX / FP8)
# writes the hidden image and scales into every cluster CTA's SMEM buffer (unit u -> buffer u, <= 2 units per cluster)
# and arrives on their hfull barriers (release.cluster); no global partials, images or loader polls. 0 = off.
CF1 = int(_os.environ.get("K31EXP_CF1", "0"))
CF1_PEERS = 3
# CF1_FLAG: the hidden image + scales are data-as-flag in the destination's SMEM (0xFF sentinels set in the prologue,
# warp 2 polls them and arrives hfull locally); else the writers fence and arrive remotely.
CF1_FLAG = int(_os.environ.get("K31EXP_CF1_FLAG", "1"))  # receive slots per owner (a tile spans <= 3 CTAs when a CTA holds >= 7 of its 14 stages)
# HREDUX (EXPERTS-W4/W5 12-12, bitwise, default on): the served MX store_hidden per-token amax over the warp as one
# redux.sync.max.u32 on the bits of |h| (non-negative floats order as u32) instead of 5 dependent shfl_bfly + fmax steps.
# In-step base9 hredux1b: -0.021 ms/step d79, -0.020 d74, -0.026 78K, OPSHASH == base. K31EXP_HREDUX=0 restores the shuffle chain.
HREDUX = int(_os.environ.get("K31EXP_HREDUX", "1"))
# SHILP (EXPERTS-BODY-8 12-12, design A, bitwise, default on): store_hidden token-parallel. The 8 tokens' SiTU chains run
# in one branch-free block (gate shuffles hoisted; the lower half masked to +0 by bits instead of a per-token `if up`
# reconvergence block) and the 8 peer amax LDS are issued before the first staging STS.U8. K31EXP_SHILP=0 restores.
SHILP = int(_os.environ.get("K31EXP_SHILP", "1"))
# EXPERTS-S1 D gates (k31-gb300 12-12, per MoE layer from the routed distinct-expert count D; bitwise: they move work
# between CTAs / cache placement only). CLAIM_DMIN > 0: the claimed q32 B8 walker's FC2 grain is CLAIM_HI tiles per claim
# when D >= CLAIM_DMIN, else the compiled grain (served 2). In-step BASE 10: grain 4 is -0.053/-0.091/-0.030 ms/step at
# d74/d95/d57 but +0.055 at bench natural (D ~32). AHEAD_DMAX > 0 (TP32, with the ahead tables compiled in): the "lsu"
# next-layer attention prefetch is issued only when D < AHEAD_DMAX (ahead off wins at d74/d95, loses +0.026..0.030 at
# d57/natural). Both are read at prepare (runtime_tp16) and key the code cache. 0 = served code.
# Default 48 (EXPERTS-S2 dg_ab2b, BASE 11 2907942, ahead on, n=5, bitwise, engaged kfp b0dafc50e911): C-A cap2_c377k+f -0.061,
# cap2+q -0.066, natural b1_78k -0.005 (noise), d57 -0.061, d74 -0.079 ms/step. K31EXP_Q32CLAIM_DMIN=0 opts out. AHEAD_DMAX stays 0:
# the ahead gate lost (+0.12 ahead-off cost on BASE 11, dg_ab1).
CLAIM_DMIN = int(_os.environ.get("K31EXP_Q32CLAIM_DMIN", "48"))
CLAIM_HI = int(_os.environ.get("K31EXP_Q32CLAIM_HI", "4"))
AHEAD_DMAX = int(_os.environ.get("K31_TP32_AHEAD_DMAX", "0"))


@asm()
def _st_cluster_u32(address, rank, value):
    code = "{ .reg .b32 ra; mapa.shared::cluster.u32 ra,$0,$1; st.shared::cluster.u32 [ra],$2; }"
    return code, "r,r,r,~{memory}", (Uint32(address), Uint32(rank), Uint32(value))


@asm()
def _st_cluster_v4(address, rank, w0, w1, w2, w3):
    code = "{ .reg .b32 ra; mapa.shared::cluster.u32 ra,$0,$1; st.shared::cluster.v4.b32 [ra],{$2,$3,$4,$5}; }"
    return code, "r,r,r,r,r,r,~{memory}", (Uint32(address), Uint32(rank), Uint32(w0), Uint32(w1), Uint32(w2), Uint32(w3))


@asm()
def _st_cluster_u8(address, rank, value):
    code = "{ .reg .b32 ra; .reg .b16 h; cvt.u16.u32 h,$2; mapa.shared::cluster.u32 ra,$0,$1; st.shared::cluster.u8 [ra],h; }"
    return code, "r,r,r,~{memory}", (Uint32(address), Uint32(rank), Uint32(value))


@asm()
def _arrive_cluster(address, rank):
    code = "{ .reg .b32 ra; mapa.shared::cluster.u32 ra,$0,$1; mbarrier.arrive.release.cluster.shared::cluster.b64 _,[ra]; }"
    return code, "r,r,~{memory}", (Uint32(address), Uint32(rank))


@asm()
def _fence_cluster():
    return "fence.acq_rel.cluster;", "~{memory}", ()


@asm()
def _arrive_cluster_relaxed(address, rank):
    code = "{ .reg .b32 ra; mapa.shared::cluster.u32 ra,$0,$1; mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _,[ra]; }"
    return code, "r,r,~{memory}", (Uint32(address), Uint32(rank))


@asm()
def _fence_proxy_async_all():
    return "fence.proxy.async;", "~{memory}", ()


@asm()
def _cluster_sync():
    return "barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;", "~{memory}", ()


@asm(Uint32)
def _redux_max_u32(value):
    return "redux.sync.max.u32 $0,$1,0xffffffff;", "=r,r", (Uint32(value),)


@asm(Uint32)
def _ld_g32(address):
    return "ld.global.u32 $0,[$1];", "=r,l,~{memory}", (address,)


@asm()
def _red_f32(address, value):
    return "red.relaxed.gpu.global.add.f32 [$0],$1;", "l,f,~{memory}", (address, value)


@asm()
def _red_v4(address, a, b, c, d):
    return "red.relaxed.gpu.global.add.v4.f32 [$0],{$1,$2,$3,$4};", "l,f,f,f,f,~{memory}", (address, a, b, c, d)


@asm()
def _red_v2(address, a, b):
    return "red.relaxed.gpu.global.add.v2.f32 [$0],{$1,$2};", "l,f,f,~{memory}", (address, a, b)


@asm(Uint32)
def _ld_u32(address):
    return "ld.global.nc.u32 $0,[$1];", "=r,l", (address,)


@asm(Uint32)
def _ld_u16(address):
    return "ld.global.nc.u16 $0,[$1];", "=r,l", (address,)


@asm(Uint64)
def _globaltimer():
    return "mov.u64 $0,%globaltimer;", "=l", ()


@asm(Uint64)
def _clock64():
    return "mov.u64 $0,%clock64;", "=l", ()


@asm()
def _burst_issue_if(live, issued, full, tx, dst, desc, row, chunk, sdst, ssrc, size):
    """WARMBURST: one early FC1 stage's ISSUED arrive (issued != 0), full arrive.expect_tx, weight box TMA (evict_first)
    and scale bulk copy (evict_first), every op predicated on `live` (0: fetched, not issued)."""
    code = (
        "{ .reg .pred p,q; .reg .b64 pol,st; setp.ne.u32 p,$0,0; setp.ne.u32 q,$1,0; and.pred q,q,p; "
        "createpolicy.fractional.L2::evict_first.b64 pol,1.0; "
        "@q mbarrier.arrive.shared::cta.b64 st,[$1]; "
        "@p mbarrier.arrive.expect_tx.shared::cta.b64 st,[$2],$3; "
        "@p cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[$4],[$5,{0,$6,$7}],[$2],pol; "
        "@p cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [$8],[$9],$10,[$2],pol; }"
    )
    return code, "r,r,r,r,r,l,r,r,r,l,r,~{memory}", (
        Uint32(live), Uint32(issued), Uint32(full), Uint32(tx), Uint32(dst), desc, Int32(row), Int32(chunk),
        Uint32(sdst), ssrc, Int32(size))


@asm(Uint32)
def _probe_sts_lds(address, value):
    """EXPERTS-6 probe: one st.shared then one dependent ld.shared of the same word (returns it)."""
    return "st.shared.u32 [$1],$2; ld.volatile.shared.u32 $0,[$1];", "=r,r,r,~{memory}", (Uint32(address), Uint32(value))


@asm()
def _stamp_store(address, value):
    return "st.relaxed.gpu.global.u64 [$0],$1;", "l,l,~{memory}", (address, value)


def _stamp(index, value=None):
    """Store `value` (default: %globaltimer) at stamp `index` of this CTA."""
    cta = thread()[3]
    address = Int64(STAMP) + Int64(cta) * (8 * STAMP_SLOTS) + Int64(index) * 8
    _stamp_store(address, _globaltimer() if value is None else Uint64(value))

# Engine options (module constants; the values below are the built configuration).
# AHEAD_EARLY: the next-weights (ahead) prefetch is issued in the prologue (before the
# dependency wait; the table is static) instead of after the last weight stage.
AHEAD_EARLY = False
AHEAD_NONE = False
# PF: the producer prefetches weight stage n + PF into L2 (box + scales) when it issues
# stage n.
PF = 0
# DYN: TP16 streamed B<=8 claims every FC2 job (DYN consecutive tiles of one unit) from
# a grid-wide counter.
DYN = 2
# DYNA: with DYN, FC2(A) keeps the static per-CTA slices (no claims); only FC2(B) jobs
# are claimed.
DYNA = False
# CDEPTH: claims in flight per CTA (1 or 2).
CDEPTH = 1
# DYNT=P (> 0, a multiple of DYN): the static FC2(A) and FC2(B) slices, except the last
# P tiles of every CTA's
# FC2(B) slice, which go to a grid-wide pool claimed (DYN tiles per claim) by CTAs that
# finish their slices.
DYNT = 0
# DYNORDER: claims walk the static FC2 slices round-robin (grain k of every CTA's A
# slice, then B) instead of
# unit-major order.
DYNORDER = False
# HBUF: hidden-image SMEM buffers. != 2 moves the hidden full/empty barriers to misc +
# 4800 (TP16).
HBUF = 2
# TAIL1=n: the last n FC2 tiles (unit-major) are claimed one tile per claim (DYN tiles
# before them).
TAIL1 = 0
# STEAL16=Z (> 0): TP16 FC2 work stealing. Each CTA streams its static FC2(A) slice and
# the head of its FC2(B)
# slice, then the last Z grains (DYN tiles each) of its B slice claimed from the front
# of its own counter;
# finished CTAs steal grains from the back of the next VICTIMS CTAs' zones. Per-CTA
# counters by call parity.
STEAL16 = 0
# BOOST=k: once the first `stages` weight stages are issued, L2-prefetch stages stages
# .. stages + k - 1.
BOOST = 0
# XEARLY: warps 2..11 issue their x loads right after the dependency wait, before the
# dedup's barriers.
XEARLY = False
# CONSUME16: with DYN (TP16), the MMA warp walks the static FC1 stages without reading
# slot metadata
# (`walk_fc1`) and reads metadata only for the claimed FC2 stages (`consume16`).
CONSUME16 = False
# SPLITMMA: with DYN (TP16), the MMA warp's per-slot bookkeeping (metadata,
# accumulator/x/hidden waits and
# hand-offs, epilogue signals) moves to warp 3 (after its re-arm), which writes each
# slot's resolved operands
# into an SMEM record; warp 1 only waits for the record and issues (same MMAs, same
# order, same thread).
SPLITMMA = False
# Records [stages][16] Int32 and their `prepared` barriers [stages] in the misc block
# (free bytes 4224-4608).
REC_OFF, PREP_OFF = 4224, 4544
VICTIMS = 3
# SHPF: the prologue also L2-prefetches a second (address, bytes) table (the layer's
# shared-expert down weights).
SHPF = False
# AHEAD_END: also prefetch the ahead table after the last weight stage, besides the
# early pass.
AHEAD_END = False
# PFWARP: the warp whose 32 lanes issue the prologue prefetches (warp 3: TMEM alloc +
# rearm, off the
# producer's path).
PFWARP = 3
# PFCTAS: only CTAs below this index issue the prologue prefetches.
PFCTAS = 128
# HOIST_WEIGHTS: finalize loads its line's 16 routing weights before polling the staged
# rows.
HOIST_WEIGHTS = True
# BF16_FINALIZE: TP16 B8 reduction with BF16-operand / FP32-accumulator FMAs. Routing
# weights stay as BF16
# bits; the slot order and accumulator rounding are unchanged.
BF16_FINALIZE = False
# EARLY_WEIGHTS: keep the line's routing weights in registers throughout the epilogue
# pipeline.
# At capacity 8 and grid >= 64, every epilogue warp owns at most one final line.
EARLY_WEIGHTS = False
# FEATURE_BATCHES: batches that get DYN / SHPF / AHEAD_EARLY (others run the static FC2
# and end-of-stream
# prefetch).
FEATURE_BATCHES = (8,)
# W2FULL: TP16 FC2 boxes read whole 128 B rows (chunks at 64 B: K 0-127, 128-255)
# instead of overlapping
# chunks at 32 B (K 0-127, 64-191); K 192-255 is zero padding the MMAs do not read.
W2FULL = False
# ATMEM: TP16 B8 (dyn16) MMAs read the FP4 weights (A) from TMEM instead of the 16U4
# SMEM slot. Four converter
# warps (12-15, 512 threads per CTA) unpack each landed stage's 16U4 image into TMEM A
# buffer (stage % 2, columns
# 384 + 64 b): one byte per element, nibble << 2 (bit-identical).
ATMEM = False
ATMEM_BUFS = 2  # TMEM A buffers: columns 384, 448 (, 192)
# misc offsets: a_ready[ATMEM_BUFS] (4 converter-warp arrivals), afree[ATMEM_BUFS] (MMA
# commit)
ATMEM_BAR = 4800
# STAGES: weight ring slots of the TP16 B<=8 engine (32 KB SMEM each).
STAGES = 5
# RINGWALK: explicit cyclic slot/phase counters instead of division at each MMA stage.
RINGWALK = False
# OVERLAY: a sixth FC2 slot aliases the dead x image; FC1 still uses five.
# The xfree tcgen05 commit orders the first alias TMA after every FC1 MMA read.
OVERLAY = False
# AHEAD_LD: the prologue's ahead prefetch touches every 128 B line with an LSU-path load
# (cp.async.ca 4 B,
# L2::128B, into a dummy SMEM word) instead of bulk L2 prefetches. SHPF_LD: the same for
# the shared-expert
# down weights.
AHEAD_LD = False
# AHEAD_TOUCH: keep the prologue's bulk ahead prefetch, and once the producer has issued
# its last weight stage,
# the producer warp's 32 lanes touch every 128 B line of the ahead table (cp.async.ca 4
# B; lines dealt
# lane-major over the grid).
AHEAD_TOUCH = False
# AHEAD_TMA: the prologue's ahead prefetch is a TMA bulk load of each 16 KB chunk into a
# 16 KB dummy SMEM buffer
# (same chunks and dealing as the bulk L2 prefetch). SHPF_TMA: the same for the shared
# down weights.
AHEAD_TMA = False
SHPF_TMA = False
# AHEAD_SINK_END: keep the prologue's bulk L2 prefetch; after the producer's last weight
# stage, its warp's lanes
# load every 16 KB ahead chunk into the SMEM sink with bulk TMA loads, dealt lane-major
# over the grid.
AHEAD_SINK_END = False
# AHEAD_SINK_START (TP16 dyn16): keep the prologue's bulk L2 prefetch of the ahead
# table; after the dedup, warp
# 3's lanes also bulk-load every 16 KB ahead chunk (dealt lane-major over the whole
# grid) into the 16 KB SMEM
# sink. 1: issued before warp 3's x quantization, 2: after it.
AHEAD_SINK_START = 0
# AHEAD_TOUCH3=k (T8 / dyn16): warp 3 (idle after its rearm) touches every 128 B ahead
# line with cp.async.ca,
# k touches per lane in flight. Output bits unchanged.
AHEAD_TOUCH3 = 4
# TOUCH_STRIDE: AHEAD_TOUCH3 touches one 128 B line per TOUCH_STRIDE lines (1: every
# line).
TOUCH_STRIDE = 1
# TOUCH_DYN: AHEAD_TOUCH3's walk over the table rows is a dynamic loop (one copy of the
# touch loop instead
# of PREFETCH_ROWS unrolled copies).
TOUCH_DYN = False
# TOUCH_NOX: AHEAD_TOUCH3 starts right after warp 3's rearm instead of waiting for the
# whole x image
# (all 14 xready barriers).
TOUCH_NOX = True
SHPF_LD = False
# STATIC1: with DYN (TP16), CTA c's first FC2 job is job c (no claim); claims start at
# job `grid`.
STATIC1 = False
# FIN_NARROW: finalize polls all 16 staged words once, then only the slots whose 32
# words are not all
# published yet (a lane mask reduced with redux.sync.and). Same words: bit-identical.
FIN_NARROW = False
# FIN_PUBFIRST: finalize multicasts its line before re-arming the 16 staged words
# (re-armed with 4 x 16-byte
# stores, lane l: slot 4 i + l / 8, words 4 (l % 8)..+3) instead of issuing 16 re-arm
# stores ahead of the
# publish. Same values, same addresses: bit-identical.
FIN_PUBFIRST = False
# FC2FAST (TP16 B8 dyn16 only): the FC2 epilogue stages only the unit's present tokens:
# the 8 slot bytes are
# read as two words, a warp-uniform bitmask of present tokens is walked with ctz, and
# the token's accumulator
# value is selected with selp (no local memory) instead of reading the slot bytes one by
# one. Same words, same
# addresses, same stores: bit-identical.
FC2FAST = True
# FIN3: TP16 B8 (dyn16) final lines are published by warp 3 of every CTA (idle after its
# re-arm) instead of the
# epilogue warps of CTAs 0-55: line l by CTA l % grid. Warp 3 starts once its producer
# has issued its last FC1
# stage (mbarrier misc + FIN3_BAR), polls each line's 16 staged words (then only the
# slots not yet published,
# FIN3_SLEEP ns apart) and multicasts the line before re-arming it. Bit-identical.
FIN3 = False
FIN3_SLEEP = 200
FIN3_BAR = 4776  # misc offset (free bytes 4768-4800 with HBUF == 2 and ATMEM off)
# FINCLAIM (TP16 B8 dyn16 only): final lines are claimed, not owned: each epilogue warp,
# once its epilogue loop
# ends, takes a line from one of 8 workspace counters (`finalize_claimed`) instead of
# owning line
# cta * 8 + warp - 4. The claimed line is polled like FIN3 (first round all 16 slots,
# then only the missing
# ones, no sleep) and multicast before it is re-armed. Same words, same FMA order, same
# stores: bit-identical.
FINCLAIM = True
# SPLITFIN (TP16 B8 dyn16 only): no finalize here; the epilogue warps exit after their
# FC2 staging and the
# separate `experts_final_tp16.ExpertsFinal` kernel (launched right after this one)
# polls, sums and publishes
# the lines.
SPLITFIN = False
# XQ: TP16 B8 FC2 epilogue hand-off. TMEM lane quadrant q can only be read by warps with
# warp % 4 == q. With XQ
# the quadrant-1 epilogue warps (5, 9) only load their accumulator rows and hand the 8
# raw FP32 values to SMEM;
# the quadrant-3 warps (7, 11) pack and stage them. Same values, same stores:
# bit-identical output.
XQ = False
# FC2LITE: the TP16 B<=8 FC2 epilogue reads its unit's 8 token slots as two words (one
# LDS each) and every lane
# with lane & 8 == 0 stores its own staged word (same words, same addresses as the 4
# shuffles + 16-byte stores
# by lanes 0-3).
FC2LITE = False
# MMAPIPE: TP16 B8 (dyn16) MMA warp prepares each stage before its bytes land. The
# producer arrives on a
# per-slot `issued` barrier (misc + ISSUED_OFF) right after writing the slot's metadata;
# the MMA warp waits on
# it, reads the metadata and does the stage's accumulator / x / hidden waits and
# bookkeeping, and only then
# waits for the slot's bytes and issues. Same MMAs, same order.
MMAPIPE = False
# TWOMMA: TP16 B8 (dyn16) FC2 MMAs from two warps. Warp 1 issues every FC1 stage and the
# even FC2 stages,
# warp 3 (idle after its re-arm) the odd FC2 stages. Both walk every slot's metadata
# (identical accumulator /
# unit / hidden-buffer state); the non-issuing warp arrives on the slot's empty barrier
# (count 2) once it has
# read the metadata. Each warp copies the hidden scales into its own TMEM columns and
# commits its own release
# of every hidden buffer (hempty count 2). Same MMAs on the same operands:
# bit-identical.
TWOMMA = False
# TAILTOUCH: TP16 B8 CTAs without finalize lines (cta >= ceil(batch * 56 / 8)): once
# their epilogue loop ends,
# their 8 epilogue warps touch every 128 B line of the ahead table with a 4-byte
# cp.async.ca, lines dealt
# lane-major over those CTAs.
TAILTOUCH = False
# POLL2=g: finalize polls its line's 16 staged words with two rounds in flight
# (ping-pong buffers, the second
# issued g ns after the first). The words used are the same: bit-identical. 0: one round
# at a time.
POLL2 = 0
# FINALIZE_SPREAD: spread adjacent final lines across CTAs, so a late token's 56 final
# lines use 56 CTAs
# instead of seven. Same ordered reductions.
FINALIZE_SPREAD = False
ISSUED_OFF = 5056


@asm((Float32, Float32), pure=True)
def _weighted_bf16_pair(word, gain, low, high):
    """Two BF16 values times one BF16 gain, with independent FP32 FMAs.

    The BF16 inputs are exact operands of the original FP32 fma operations.
    Keeping their bits avoids converting both staged values and the routing gain.
    """
    code = (
        "{ .reg .b16 l,h,g,unused; mov.b32 {l,h},$2; "
        "mov.b32 {g,unused},$3; fma.rn.f32.bf16 $0,l,g,$4; "
        "fma.rn.f32.bf16 $1,h,g,$5; }"
    )
    return code, "=f,=f,r,r,f,f", (word, gain, low, high)


@asm()
def _bar_arrive(barrier, count: int):
    """Named-barrier arrive (no wait) of the calling warp; `barrier` may be a register."""
    return f"bar.arrive $0,{count};", "r,~{memory}", (Int32(barrier),)


@asm()
def _bar_sync(barrier, count: int):
    return f"barrier.sync.aligned $0,{count};", "r,~{memory}", (Int32(barrier),)


@asm(Int32)
def _test_parity(barrier, phase):
    """MMA2_SPIN: one non-blocking parity test (acquire.cta): 1 once phase `phase` of
    `barrier` has completed."""
    code = "{ .reg .pred p; mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 p,[$1],$2; selp.u32 $0,1,0,p; }"
    return code, "=r,r,r,~{memory}", (Uint32(barrier), Uint32(phase))


@asm()
def _handoff(barrier):
    """MMA2: order the calling warp's issued tcgen05 operations before whatever the
    other MMA warp
    issues after waiting on `barrier` (tcgen05.fence::before_thread_sync), then one
    elected lane arrives on it
    (release.cta). The waiter's `wait_tmem` is the acquire side
    (fence::after_thread_sync)."""
    code = (
        "{ .reg .pred e; .reg .b64 st; tcgen05.fence::before_thread_sync; elect.sync _|e,0xffffffff; "
        "@e mbarrier.arrive.shared::cta.b64 st,[$0]; }"
    )
    return code, "r,~{memory}", (Uint32(barrier),)


@asm()
def _sts4(address, w0, w1, w2, w3):
    code = "st.shared.v4.b32 [$0],{$1,$2,$3,$4};"
    return (
        code,
        "r,r,r,r,r,~{memory}",
        (Uint32(address), Uint32(w0), Uint32(w1), Uint32(w2), Uint32(w3)),
    )


@asm()
def _lds4(address):
    code = "ld.shared.v4.b32 {$0,$1,$2,$3},[$4];"
    return code, "=r,=r,=r,=r,r,~{memory}", (Uint32(address),), (Uint32,) * 4


@asm()
def _red_shared(address):
    """red.shared.add.u32 [address], 1 (CLAIM_DEPTH=2's started-items counter)."""
    return "red.shared.add.u32 [$0],1;", "r,~{memory}", (Uint32(address),)


@asm(Uint32)
def _ld_shared_volatile(address):
    return "ld.volatile.shared.u32 $0,[$1];", "=r,r,~{memory}", (Uint32(address),)


@asm()
def _fence_gpu():
    return "fence.acq_rel.gpu;", "~{memory}", ()


@asm(Uint32)
def _smid():
    return "mov.u32 $0,%smid;", "=r", ()


@asm()
def _sleep(ns: int):
    return f"nanosleep.u32 {ns};", "~{memory}", ()


@asm()
def _sleep_if_zero(value, ns: int):
    """BURST_GAP: nanosleep `ns` iff `value` == 0 (predicated; no branch)."""
    return (
        f"{{ .reg .pred p; setp.eq.s32 p, $0, 0; @p nanosleep.u32 {ns}; }}",
        "r,~{memory}",
        (Int32(value),),
    )


@asm()
def _sleep_if(value, ns: int):
    """BURST_GAP mode 1: nanosleep `ns` iff `value` != 0 (predicated; no branch)."""
    return (
        f"{{ .reg .pred p; setp.ne.s32 p, $0, 0; @p nanosleep.u32 {ns}; }}",
        "r,~{memory}",
        (Int32(value),),
    )


@asm()
def _prefetch_line(address):
    """One 128 B L2 line prefetch through the LSU (not the TMA unit's bulk queue)."""
    return "prefetch.global.L2 [$0];", "l", (Int64(address),)


@asm()
def _prefetch_line_evl(address):
    """AHEAD_EVL=1: `_prefetch_line` with L2 eviction priority evict_last."""
    return "prefetch.global.L2::evict_last [$0];", "l", (Int64(address),)


@asm()
def _prefetch_line_evict_normal(address):
    """AHEAD_EVL=2: `_prefetch_line` with an explicit evict_normal."""
    return "prefetch.global.L2::evict_normal [$0];", "l", (Int64(address),)


@asm()
def _touch_line(dst, src):
    """One 4-byte LSU-path async copy (cp.async.ca, L2 fetch size 128 B) into the dummy
    SMEM word `dst`."""
    return (
        "cp.async.ca.shared.global.L2::128B [$0],[$1],4;",
        "r,l,~{memory}",
        (dst, src),
    )


@asm()
def _sink_chunk(dst, src, size, barrier):
    """expect_tx(size) on `barrier`, then a bulk TMA load of `size` bytes from `src`
    into the SMEM sink `dst`."""
    code = (
        "mbarrier.expect_tx.relaxed.cta.shared::cta.b64 [$3],$2; "
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [$0],[$1],$2,[$3];"
    )
    return code, "r,l,r,r,~{memory}", (dst, src, Int32(size), barrier)


@asm(Uint32)
def _poll_word(pointer, keep, old):
    """`old` if `keep` != 0, else a volatile load of the word at `pointer` (predicated,
    no branch)."""
    code = "{ .reg .pred p; setp.ne.u32 p,$2,0; mov.b32 $0,$3; @!p ld.volatile.global.u32 $0,[$1]; }"
    return code, "=r,l,r,r,~{memory}", (pointer, Uint32(keep), Uint32(old))


@asm(Uint32)
def _ctz(value):
    """Index of the lowest set bit of `value` (!= 0)."""
    return (
        "{ .reg .b32 r; brev.b32 r,$1; bfind.shiftamt.u32 $0,r; }",
        "=r,r",
        (Uint32(value),),
    )


@asm(Uint32)
def _bfind(value):
    """Index of the highest set bit of `value` (0xFFFFFFFF if none)."""
    return "bfind.u32 $0,$1;", "=r,r", (Uint32(value),)


@asm(Uint32)
def _match_any(value):
    """match.any.sync over the whole (converged) warp: the mask of lanes holding the
    same 32-bit `value`."""
    return "match.any.sync.b32 $0,$1,-1;", "=r,r", (Uint32(value),)


@asm(Float32)
def _pick8(index, v0, v1, v2, v3, v4, v5, v6, v7):
    """v[index] for index in 0..7 (predicated moves, no branch, no local memory)."""
    code = "{ .reg .pred p; mov.f32 $0,$2; "
    code += (
        " ".join(f"setp.eq.u32 p,$1,{k}; @p mov.f32 $0,${k + 2};" for k in range(1, 8))
        + " }"
    )
    return code, "=f,r" + ",f" * 8, (Uint32(index), v0, v1, v2, v3, v4, v5, v6, v7)


@asm(Float32)
def _pick8_tree(index, v0, v1, v2, v3, v4, v5, v6, v7):
    """Select the same value with three bit predicates and seven selps."""
    code = """{ .reg .pred p0,p1,p2; .reg .b32 b; .reg .f32 a,c,d,e;
    and.b32 b,$1,1; setp.ne.u32 p0,b,0;
    and.b32 b,$1,2; setp.ne.u32 p1,b,0;
    and.b32 b,$1,4; setp.ne.u32 p2,b,0;
    selp.f32 a,$3,$2,p0; selp.f32 c,$5,$4,p0;
    selp.f32 d,$7,$6,p0; selp.f32 e,$9,$8,p0;
    selp.f32 a,c,a,p1; selp.f32 d,e,d,p1; selp.f32 $0,d,a,p2; }"""
    return code, "=f,r" + ",f" * 8, (Uint32(index), v0, v1, v2, v3, v4, v5, v6, v7)


@asm(Uint32)
def _redux_and(value):
    """Bitwise AND of `value` over the full warp."""
    return "redux.sync.and.b32 $0,$1,0xffffffff;", "=r,r", (Uint32(value),)


@asm(Uint32)
def _slot_mask(w0, w1):
    """Pack eight byte sign bits with two four-byte multiply reductions."""
    code = [
        "{ .reg .b32 a,b;",
        "shr.b32 a,$1,7; and.b32 a,a,0x01010101; mul.lo.u32 a,a,0x01020408; shr.b32 a,a,24;",
        "shr.b32 b,$2,7; and.b32 b,b,0x01010101; mul.lo.u32 b,b,0x01020408; shr.b32 b,b,24;",
        "shl.b32 b,b,4; or.b32 a,a,b; xor.b32 $0,a,255; }",
    ]
    return "\n".join(code), "=r,r,r", (Uint32(w0), Uint32(w1))


@asm()
def _cp_async_wait_all():
    return "cp.async.wait_all;", "~{memory}", ()


@asm()
def _unpack16u4(address):
    """The 8 data bytes of the 16U4 unit at shared `address` (16 FP4, low nibble first)
    -> four TMEM A words
    (one byte per element, nibble << 2)."""
    code = (
        "{ .reg .b32 w0,w1,x,y; ld.shared.v2.u32 {w0,w1},[$4]; "
        "shl.b32 x,w0,2; and.b32 x,x,0x3c3c3c3c; shr.b32 y,w0,2; and.b32 y,y,0x3c3c3c3c; "
        "prmt.b32 $0,x,y,0x5140; prmt.b32 $1,x,y,0x7362; "
        "shl.b32 x,w1,2; and.b32 x,x,0x3c3c3c3c; shr.b32 y,w1,2; and.b32 y,y,0x3c3c3c3c; "
        "prmt.b32 $2,x,y,0x5140; prmt.b32 $3,x,y,0x7362; }"
    )
    return code, "=r,=r,=r,=r,r,~{memory}", (Uint32(address),), (Uint32,) * 4


@asm()
def _tmem_st32(address, *words):
    """tcgen05.st.32x32b.x32 of this lane's 32 words at TMEM `address`
    (warp-collective)."""
    names = ",".join(f"${i + 1}" for i in range(32))
    code = f"tcgen05.st.sync.aligned.32x32b.x32.b32 [$0],{{{names}}};"
    return (
        code,
        ",".join(["r"] * 33) + ",~{memory}",
        (Uint32(address), *(Uint32(w) for w in words)),
    )


def atmem_column(b):
    """TMEM column of A buffer `b` (0, 1: 384, 448; 2: 192)."""
    if ATMEM_BUFS == 2:
        return 384 + b * 64
    return 192 + Int32(b > 0) * 192 + Int32(b > 1) * 64


@asm()
def _tmem_wait_st():
    return "tcgen05.wait::st.sync.aligned;", "~{memory}", ()


@asm()
def _overlay_commit(barrier):
    return (
        (
            "{ .reg .pred e; elect.sync _|e,0xffffffff; @e "
            "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$0]; }"
        ),
        "r,~{memory}",
        (shared_address(barrier),),
    )


# Rows of the experts' next-weights prefetch table (``ExpertsKernel`` ``prefetch``).
PREFETCH_ROWS = 8

# Wide grouped engine (capacity > 64): the most tokens per call, and unit slots for
# the most units such a call makes (sum over experts of ceil(n_e / 8) <= 896 + 2 x
# tokens).
WIDE_ROWS = 1024
WIDE_UNITS = 3072
# Routing lists of the listed wide engine (Int32 words): per-expert pair counts
# [2 parities, 896], then each expert's pairs (token * 16 + slot, any order)
# [2 parities, 896, WIDE_ROWS]. The wide routing kernel appends (parity = the
# workspace's grouped-call generation & 1); the experts read them and clear the other
# parity's counts.
LIST_EXPERTS = 896
LIST_PAIRS = 2 * LIST_EXPERTS
LIST_WORDS = LIST_PAIRS + LIST_PAIRS * WIDE_ROWS


def plan_xsf(rows):
    """Byte offset of the scale words in a `rows`-row plan."""
    return rows * 3584


def plan_bytes(rows):
    return rows * (3584 + 448)


def plan_rows(capacity):
    """Rows of the plan a grouped engine of `capacity` reads (64, or WIDE_ROWS)."""
    return WIDE_ROWS if capacity > 64 else 64


class ExpertsGeometry:
    """Static plain-input geometry. No cluster-local or multicast storage. The workspace
    is capacity-independent; capacity > 8 swaps the batch's SMEM activation image for
    per-slot 8-row images, which frees a sixth weight stage, and keeps per-CTA windows
    of the unit tables (expert, 8 pair rows) in the misc block."""

    def __init__(self, tp, capacity=8, world=None, hidden=2):
        # TP32-A (k31-gb300): tp 32 = the TP16 engine on the 96-row TP32 shard: FC1 2 x 96 interleaved rows padded to
        # 256 (tiles 2, tile 1 = 64 real rows), hidden image 128 columns (96 real + 32 exact zeros), FC2 K 96 (3 K32
        # steps, `stage` kind "fc2q"). Every other switch follows TP16 (self.tp = 16).
        self.q32 = tp == 32
        self.q32mask = self.q32 and Q32MASK
        if self.q32:
            tp = 16
        self.tp = tp
        # TP32-F: the latent mailbox the finalize publishes into is [3, TP, STEP_CAP, 3584] at the real TP
        # (FastTail7 tp=32 reads slot parity * 32 + rank); the q32 geometry keeps every other switch at 16.
        self.pub_tp = 32 if self.q32 else tp
        # TP32-HANG (k31-gb300): `world` = the decode's TP when it differs from the engine's (the TP16 engine on the
        # TP32 shard padded to 512 rows, which the served MXFP4 weights are): only the publish slot follows it.
        if world:
            self.pub_tp = world
        self.tiles, self.w13_rows, self.h_chunks, self.fc2_stages = (
            (6, 768, 3, 2) if tp == 8 else (2, 256, 1, 1) if self.q32 else (3, 512, 2, 1)
        )
        self.fc2_kind = "fc2q" if self.q32 else "fc2"
        self.grouped = capacity > 8
        self.overlay = OVERLAY and tp == 16 and capacity <= 8
        self.wide = capacity > 64
        assert capacity <= WIDE_ROWS, capacity
        # Unit slots of the workspace tables and hidden images, the plan's rows and
        # the per-expert token mask words of the grouping (64 tokens: 2).
        self.unit_cap = WIDE_UNITS if self.wide else 1024
        self.plan_rows = plan_rows(capacity)
        self.plan_xsf = plan_xsf(self.plan_rows)
        self.mask_words = max(2, capacity // 32)
        self.stages = stages = 6 if self.grouped else (STAGES if tp == 16 else 5)
        if self.overlay:
            assert STAGES == 5
            self.stages = stages = 6
        self.units = min(16 * capacity, self.unit_cap) if self.grouped else 128
        # Grouping SMEM: masks [mask_words x experts], base [experts], warp totals
        # [<= 32], then the unit tables (12288 for capacity <= 64).
        totals = 4 * (self.mask_words + 1) * 896 + 128
        self.table_base = max(12288, (totals + 1023) // 1024 * 1024)
        self.w13_scale_bytes = self.w13_rows * 112
        self.w2_scale_columns = 4 * self.h_chunks
        self.w2_scale_bytes = 3584 * self.w2_scale_columns
        self.w2_tile_scale_bytes = 128 * self.w2_scale_columns
        self.h_image_bytes = self.h_chunks * 1024
        self.h_scale_bytes = self.h_chunks * 128 + 384
        self.h_compact_bytes = self.h_image_bytes + 128
        self.off_sfa = (5 if self.overlay else stages) * 32768
        self.off_x = self.off_sfa + stages * 1024
        self.off_h = self.off_x + (stages * 2048 if self.grouped else 28672)
        if self.overlay:
            self.off_h = self.off_x + 32768
        self.hbuf = HBUF if tp == 16 and capacity <= 8 else hidden
        self.off_xsf = self.off_h + self.hbuf * self.h_image_bytes
        self.off_hsf = self.off_xsf + (stages * 256 if self.grouped else 28 * 128) + 384
        self.off_misc = self.off_hsf + self.hbuf * self.h_scale_bytes
        self.smem_bytes = self.off_misc + 5120
        # XQ: [2 epilogue groups][2 buffers][2 halves][32 lanes][4 words] FP32 hand-off
        # (4 KB).
        self.off_xq = self.smem_bytes
        if XQ and tp == 16 and capacity <= 8:
            self.smem_bytes += 4096
        # AHEAD_LD / SHPF_LD: a 16-byte dummy SMEM word the line-touching async copies
        # land in.
        self.off_dummy = self.smem_bytes
        if (
            AHEAD_LD
            or SHPF_LD
            or AHEAD_TOUCH
            or AHEAD_TMA
            or SHPF_TMA
            or AHEAD_SINK_END
            or AHEAD_TOUCH3
            or TAILTOUCH
            or AHEAD_SINK_START
        ):
            self.smem_bytes += 128
        # AHEAD_TMA / SHPF_TMA: mbarrier at off_dummy + 64, then a 16 KB sink for the
        # prefetch loads.
        self.off_sink = self.smem_bytes
        if AHEAD_TMA or SHPF_TMA or AHEAD_SINK_END or AHEAD_SINK_START:
            self.smem_bytes += 16384
        # Misc barriers (byte offsets): weight full/empty [stages], accumulator
        # full/empty [16], hidden full/empty [2], x ready [14]. Grouped stage metadata
        # and unit windows (4 x 16 units) use the B<=8 routing tables' space.
        self.bar_full, self.bar_empty, self.bar_accfull = (0, 8 * stages, 16 * stages)
        acc = self.bar_accfull
        self.bar_accempty, self.bar_hfull = (acc + 128, acc + 256)
        self.bar_hempty, self.bar_xready = (acc + 272, acc + 288)
        if self.hbuf != 2:  # free misc bytes 4768-5120 (after the queue barriers)
            self.bar_hfull, self.bar_hempty = (4800, 4800 + 8 * self.hbuf)
        self.off_meta = self.off_misc + (1152 if self.grouped else 520)
        if self.overlay:
            self.off_meta = self.off_misc + 5120
            self.bar_xfree = 5216
            self.smem_bytes = self.off_misc + 5248
        self.off_window = self.off_misc + 1280
        # Stealing: FC2 unit queue (producer -> hidden loader) [8], full/empty [8, 8].
        self.off_queue, self.bar_queue = (self.off_misc + 4608, 4640)
        self.ws_partial = 2 * 128 * self.h_compact_bytes
        self.ws_counter = self.ws_partial + 2 * 160 * 8 * 128 * 4
        self.ws_xflag = self.ws_counter + 160 * 4
        self.ws_stage = (self.ws_xflag + 160 * 4 + 255) // 256 * 256
        # Publish stage rows [STEP_CAP tokens x 16 slots, 3584] BF16 (the MoE tail's
        # mailbox tokens, `policy.STEP_CAP`), then grouped: call counters [160] and
        # unit counts [2], hidden images [2, unit_cap].
        self.ws_calls = self.ws_stage + 16 * STEP_CAP * 3584 * 2
        self.ws_units = self.ws_calls + 1024
        # Pregrouped unit table (``ExpertsGroupKernel``): header (units, call, grouped
        # call), experts [unit_cap], rows [unit_cap, 8].
        self.ws_group = self.ws_units + 2 * self.unit_cap * self.h_compact_bytes
        self.group_rows = 16 + 4 * self.unit_cap  # rows' offset in the table
        # FC2(B) tail claim counters [2 parities, 160] (``ExpertsKernel.steal``).
        self.ws_steal = self.ws_group + 16 + 20 * self.unit_cap
        # Dynamic FC2 claim counter (``ExpertsKernel.dynamic``; -1 between calls).
        self.ws_claim = self.ws_steal + 2 * 160 * 4
        # Reserved [160, 128] u64, keeping the offsets of the regions below. Its first
        # 1 KiB: FINCLAIM's final-line counters [8 x 128 B] (-1 between calls), apart
        # from the steal counters, whose last call's parity stays used until the next
        # B>8 call re-arms it.
        self.ws_lines = (self.ws_claim + 16 + 255) // 256 * 256
        self.workspace_bytes = self.ws_lines + 160 * 128 * 8
        # FC2_READY (claimed T8): per call parity, units' FC1 tile counters [128] (bytes
        # 0-511), the ready count
        # (512), the ready list [128] (1024-1535); all -1 between uses (the workspace
        # starts as 0xFF bytes).
        self.ws_ready = self.workspace_bytes
        self.workspace_bytes += 2 * 2048
        # STAYFIN: final-line counters [8 x 128 B] and done counters [8 x 128 B] (-1
        # between calls), then the
        # per-SM stay flags [256 x i32] (written once per device by the runtime: 1 = the
        # SM is outside the MoE
        # tail's cluster slots, so a CTA there may keep running while the tail lands).
        # [parity][8 epilogue warps] line counters, 128 B apart; then STAYCUT's [parity]
        # item claim counters.
        self.ws_fin2 = self.workspace_bytes
        self.workspace_bytes += 2048 + 256
        self.ws_stay = self.workspace_bytes
        self.workspace_bytes += 1024
        # ENDK: the end kernel's go flag (1 once the claim list is exhausted) and its
        # CTA counter,
        # -1 between calls (experts_final_tp16.ExpertsEnd re-arms both)
        self.ws_end = self.workspace_bytes
        self.workspace_bytes += 128
        # AHEAD_PRE2: [parity] chunk claim counters, 128 B apart (-1 between calls;
        # `rearm` resets the other parity's)
        self.ws_pre = self.workspace_bytes
        self.workspace_bytes += 256
        # SPLIT2: per FC1 tile the non-owner half's FP32 sum [384 tiles][8 tokens][128
        # rows],
        # 0xFFFFFFFF between calls (the owner re-arms the words it read).
        self.ws_split_part = (self.workspace_bytes + 255) // 256 * 256
        self.workspace_bytes = self.ws_split_part + 384 * 4096

    @cute.jit
    def ready_unit(self, rank):
        """FC2_READY: the unit whose FC1 tiles completed `rank`-th in this call (polls
        the ready list)."""
        # (traced before route too: the pre-wait warm decode never reaches an FC2 item;
        # parity 0 there)
        parity = getattr(self, "_ready_parity", Int32(0))
        base = self._ws.iterator + self.ws_ready + Int64(parity) * 2048 + 1024
        unit = Int32(load_volatile(base + rank * 4)[0])
        wd_t17 = wdog.start()
        while unit < 0:
            _sleep(64)
            unit = Int32(load_volatile(base + rank * 4)[0])
            wdog.check(wd_t17, "moe.xtp16.unit", src=rank, seen=unit, address=wdog.addr(base))
        wdog.passed("moe.xtp16.unit")
        return unit

    def image(self, workspace, parity, unit):
        """Compact hidden image of `unit` in the `parity` half of the workspace."""
        if self.grouped:
            base = workspace.iterator + self.ws_units
            return base + (Int64(parity) * self.unit_cap + unit) * self.h_compact_bytes
        return workspace.iterator + (Int64(parity) * 128 + unit) * self.h_compact_bytes


@cute.jit
def swizzled(chunk, row, base=0):
    """Byte offset of 16-byte `chunk` of `row` in a 128B-swizzled 8-row image."""
    return base + chunk // 8 * 1024 + row * 128 + (chunk % 8 ^ row) * 16


@cute.jit
def has_ff_byte(word: Uint32):
    value = ~word
    return value - Uint32(16843009) & ~value & Uint32(2155905152) != 0


@cute.jit
def mx_block(words):
    """MXFP8 of one 32-BF16 block (16 words): eight e4m3x4 words and the E8M0 scale."""
    values = cute.make_rmem_tensor(32, Float32)
    for i in cutlass.range_constexpr(16):
        pair = unpack_bf16(words[i])
        values[2 * i], values[2 * i + 1] = (pair[0], pair[1])
    maxima = cute.make_rmem_tensor(16, Float32)
    for j in cutlass.range_constexpr(16):
        maxima[j] = cute.arch.fmax(abs(values[j]), abs(values[j + 16]))
    for width in (8, 4, 2, 1):
        for j in cutlass.range_constexpr(width):
            maxima[j] = cute.arch.fmax(maxima[j], maxima[j + width])
    scale = mx_exponent(maxima[0])
    reciprocal = mx_rescale(scale)
    packed = [
        pack_fp8(tuple(values[4 * j + i] * reciprocal for i in range(4)))
        for j in range(8)
    ]
    return packed, scale


# Grouped expert plan, written before the experts run (by the routing kernel's copy
# role, or ExpertsPlanKernel): MXFP8 rows [64, 3584] then scale words [64, 28, 16 B]
# (bytes 0-3 used), the layout of the experts' per-slot SMEM images.
PLAN_XSF = 64 * 3584
PLAN_BYTES = PLAN_XSF + 64 * 448


@cute.jit
def plan_chunk(plan, token, chunk, words, xsf: cutlass.Constexpr = PLAN_XSF):
    """Write 8-element `chunk` (four BF16x2 `words`) of `token` as MXFP8 into
    the plan (scale words at `xsf`); lanes 4k..4k+3 hold one 32-element block, 16
    lanes one scale word. Bit-identical to `mx_block` (an exact max, the same
    scaling and packing)."""
    lane, values = (thread()[2], cute.make_rmem_tensor(8, Float32))
    for i in cutlass.range_constexpr(4):
        pair = unpack_bf16(words[i])
        values[2 * i], values[2 * i + 1] = (pair[0], pair[1])
    top = abs(values[0])
    for i in cutlass.range_constexpr(1, 8):
        top = cute.arch.fmax(top, abs(values[i]))
    for width in (1, 2):
        top = cute.arch.fmax(top, cute.arch.shuffle_sync_bfly(top, width))
    scale = mx_exponent(top)
    reciprocal = mx_rescale(scale)
    packed = [
        pack_fp8(tuple(values[4 * j + i] * reciprocal for i in range(4)))
        for j in range(2)
    ]
    store_words(plan.iterator + token * 3584 + chunk * 8, packed)
    word = Uint32(scale)
    for s in cutlass.range_constexpr(1, 4):
        word |= shuffle(Uint32(scale), lane + 4 * s) << 8 * s
    if chunk % 16 == 0:
        dst = plan.iterator + xsf + token * 448 + chunk // 16 * 16
        store_words(dst, (word, Uint32(0), Uint32(0), Uint32(0)))


class ExpertsPlanKernel:
    """Standalone plan writer (no routing kernel in front): one CTA per token.
    `early`: it releases the experts at entry (as the routing kernel of early-routed
    batches does)."""

    def __init__(self, batch, early=False):
        self.batch, self.early = batch, early
        self.xsf = plan_xsf(plan_rows(batch))

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, self.batch, 256)

    @cute.kernel
    def kernel(self, args):
        x, plan = args
        tid, _, _, token = thread()
        if cutlass.const_expr(self.early):
            cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        for i in cutlass.range_constexpr(2):
            chunk = tid + 256 * i
            if chunk < 448:  # warp-uniform: chunks 256-447 are warps 0-5
                words = load_words(
                    x.iterator + token * 3584 + chunk * 8, count=4, mutable=True
                )
                plan_chunk(plan, token, chunk, words, self.xsf)
        if cutlass.const_expr(not self.early):
            cute.arch.griddepcontrol_launch_dependents()


@asm()
def stage(
    mma,
    weight_scales,
    activation_scales,
    release,
    done,
    atm=None,
    *,
    kind,
    desc32=False,
):
    """One FC1/FC2 stage. `mma`: (TMEM accumulator, weight desc, activation desc);
    scales: (TMEM column, desc[, activation copy flag]); `release`: (FC1 accumulate
    or FC2 prior-H release, weight empty barrier); `done`: accumulator barrier."""
    half = kind in ("fc2b", "fc2p")
    # TP32-A "fc2q": FC2 K 96 = 3 K32 steps from one scale block group (no second scale copies)
    quarter = kind == "fc2q"
    steps = 6 if kind == "fc2" else 3 if quarter else 4 if half else 8
    cp = "tcgen05.cp.cta_group::1.32x128b.warpx4"
    arrive = "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64"
    code = [
        "{ .reg .pred e,p0,pt,pc,pa,ph; .reg .b32 i<4>; .reg .b64 as1,bs1,bs2;",
        f".reg .b32 af1,bf1,bf2; .reg .b64 xa<{steps}>,xb<{steps}>;",
        "elect.sync _|e,0xffffffff; setp.eq.b32 pt,0,0; setp.ne.b32 pc,$7,0;",
        "and.pred pc,pc,e; setp.ne.b32 pa,$10,0; and.pred pa,pa,e;",
    ]
    if kind == "fc1":
        code.append("setp.ne.b32 p0,$8,0;")
    elif half:
        code.append("setp.eq.b32 p0,0,0;")
    else:
        code.append("setp.eq.b32 p0,0,1; setp.ne.b32 ph,$8,0; and.pred ph,ph,e;")
        code.append(f"@ph {arrive} [$8];")
    code += [f"mov.b32 i{k},{142738048 | k << 29 | k << 4};" for k in range(4)]
    if not half:
        code.append("add.s64 as1,$4,32; add.s64 bs1,$6,8;")
        code.append("add.u32 af1,$3,4; add.u32 bf1,$5,4;")
        if kind == "fc2a":
            code.append("add.s64 bs2,$6,16; add.u32 bf2,$5,8;")
        code += [f"@pc {cp} [$5],$6;"] + ([] if quarter else [f"@pc {cp} [bf1],bs1;"])
        if kind == "fc2a":
            code.append(f"@pc {cp} [bf2],bs2;")
    code.append(f"@e {cp} [$3],$4;")
    if not half and not quarter:
        code.append(f"@e {cp} [af1],as1;")
    # DESC32: K-step offsets added to the descriptors' low words only (the 14-bit start
    # address field
    if desc32:
        # holds SMEM byte address >> 4 < 2^14 even with the largest offset here, so no
        # carry ever leaves bit 13: the
        # 64-bit descriptors are identical)
        code.append(".reg .b32 dal,dah,dbl,dbh;")
        code.append(f".reg .b32 tqa<{steps}>;")
        code.append(f".reg .b32 tqb<{steps}>;")
        code.append("mov.b64 {dal,dah},$1; mov.b64 {dbl,dbh},$2;")
    for k in range(steps):
        a = (
            k // 4 * 1024
            + k % 4 * 2
            + (4 if kind == "fc2" and k >= 4 and not W2FULL else 0)
        )
        b = k // 4 * 64 + k % 4 * 2
        if desc32:
            code.append(f"add.u32 tqa{k},dal,{a}; mov.b64 xa{k},{{tqa{k},dah}};")
            code.append(f"add.u32 tqb{k},dbl,{b}; mov.b64 xb{k},{{tqb{k},dbh}};")
        else:
            code.append(f"add.s64 xa{k},$1,{a}; add.s64 xb{k},$2,{b};")
    # A from the converters' TMEM buffer: K32 step k at column + 8 k
    if atm is not None:
        code.append(f".reg .b32 ta<{steps}>;")
        code.append("mov.b32 ta0,$11;")
        code += [f"add.u32 ta{k},$11,{8 * k};" for k in range(1, steps)]
    for k in range(steps):
        af, bf = ("$3", "$5") if k < 4 else ("af1", "bf1")
        a_op = f"[ta{k}]" if atm is not None else f"xa{k}"
        code.append(
            "@e tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale "
            f"[$0],{a_op},xb{k},i{k % 4},[{af}],[{bf}],{'p0' if k == 0 else 'pt'};"
        )
    if kind != "fc2p":
        code.append(f"@e {arrive} [$9];")
    if kind != "fc2a":
        code.append(f"@pa {arrive} [$10];")
    if atm is not None:
        # the A buffer is free once this stage's MMAs are done
        code.append(f"@e {arrive} [$12];")
    code.append("}")
    kinds = "rllrlrlrrrr" + ("rr" if atm is not None else "")
    operands = (
        *mma,
        *weight_scales,
        *activation_scales,
        *release,
        done,
        *(atm if atm is not None else ()),
    )
    values = [(Uint64 if k == "l" else Uint32)(v) for k, v in zip(kinds, operands)]
    return "\n".join(code), ",".join(kinds) + ",~{memory}", values


@asm()
def load_tma4_q32(dst, descriptor, barrier, row, chunk):
    """TP32-A Q32MASK: the FC1 box at (row within the expert = row & 255, chunk, expert = row >> 8) of the 4-D map."""
    code = "{ .reg .b64 pol; .reg .b32 r0,e0; and.b32 r0,$3,255; shr.u32 e0,$3,8; "
    code += "createpolicy.fractional.L2::evict_first.b64 pol,1.0; "
    code += "cp.async.bulk.tensor.4d.shared::cluster.global.tile.mbarrier"
    code += "::complete_tx::bytes.L2::cache_hint [$0],[$1,{0,r0,$4,e0}],[$2],pol; }"
    return code, "r,l,r,r,r", (dst, descriptor, barrier, Int32(row), Int32(chunk))


@asm()
def prefetch_map4_q32(descriptor, row, chunk):
    code = "{ .reg .b32 r0,e0; and.b32 r0,$1,255; shr.u32 e0,$1,8; "
    code += "cp.async.bulk.prefetch.tensor.4d.L2.global.tile [$0,{0,r0,$2,e0}]; }"
    return code, "l,r,r", (descriptor, Int32(row), Int32(chunk))


@asm(Uint32)
def claim(pointer, value):
    """Relaxed GPU-scope fetch-add (FC2 tail claims): the counter before the add."""
    code = "atom.relaxed.gpu.global.add.u32 $0,[$1],$2;"
    return code, "=r,l,r,~{memory}", (pointer, Uint32(value))


@asm(Uint32)
def claim_add(pointer, lane, n: int):
    """`claim_if` adding `n`."""
    code = f"{{ .reg .pred p; setp.eq.u32 p,$2,0; @p atom.relaxed.gpu.global.add.u32 $0,[$1],{n}; }}"
    return code, "=r,l,r,~{memory}", (pointer, Uint32(lane))


@asm(Uint32)
def claim_if(pointer, lane):
    """`claim(pointer, 1)` by the thread whose `lane` is 0 (others: no access, an
    undefined result), with no branch around it, so nothing waits for the result
    before its first use."""
    code = "{ .reg .pred p; setp.eq.u32 p,$2,0; @p atom.relaxed.gpu.global.add.u32 $0,[$1],1; }"
    return code, "=r,l,r,~{memory}", (pointer, Uint32(lane))


def fc2_pairs(tp, capacity, streamed):
    """TP8 FC2 jobs are tile pairs on the incremental producer from capacity 4 (the
    grouped engine always streams): chunks 0-1 of tiles t and t + 1, then both tiles'
    chunk 2 through one 256-row box (map 5), so every stage is 16 KB."""
    return tp == 8 and streamed and capacity >= 4


class ExpertsKernel(ExpertsGeometry):
    """The engine for one capacity and persistent grid. CTAs wait on other clusters'
    partials (`load_hidden`, `partials`, `finalize`), so
    `PersistentExperts.prepare` checks the grid is co-resident. It is not launched
    cooperatively: that would forfeit the PDL prologue overlap.
    `publish` stages FC2 rows for `finalize`: routing weights replace the output
    arg, and (latent multicast, parity, rank) follow the SiTU scalars; `"twoshot"`:
    (receive slots [3 x TP, 64, 3584/TP], their owners' bases, parity x TP + rank) of
    `common.twoshot` instead. Capacity > 8 (grouped) takes the plan (`PLAN_BYTES`:
    MXFP8 x) in place of x. `stream` runs capacity <= 8 on the incremental producer
    and CTA-scoped waits (grouped always). `listed` (wide, pregrouped) builds its unit
    windows from the routing lists (`LIST_WORDS`, passed as `ids`) instead of a unit
    table. `pregrouped` (grouped) reads the unit table
    `ExpertsGroupKernel` left in the workspace instead of grouping the routes itself.
    `steal` (grouped) balances the end: each CTA's last `zone` FC2(B) grains (TP8 a
    tile pair, TP16 three tiles) are claimed by the owner from the front and by the
    `victims` CTAs before it from the back, through one counter per CTA re-armed by
    call parity; a stolen grain is computed exactly as by its owner."""

    def __init__(
        self, tp, capacity, experts, grid, publish=False,
        stream=True, pregrouped=False, steal=False, listed=False, prefetch=False,
        static=True, dynamic=False, claimed=0, cut_grid=0, world=None, lag=0,
    ):  # fmt: skip
        super().__init__(tp, capacity, world, 3 if lag else 2)
        tp = self.tp  # TP32-A: tp 32 runs every TP16 switch
        # ``claimed`` (streamed, capacity 8-16): one grid-wide work list, claimed in
        # order from a counter: FC1(A) tiles, FC1(B) tiles, then FC2(A) and FC2(B)
        # jobs of ``claimed`` tile pairs (TP16: tiles) each. A CTA computes a whole
        # FC1 tile, in the K segments the static split over ``cut_grid`` CTAs makes,
        # each on its own accumulator, and sums them in that order, so every output
        # is bit-identical to the static engine's. Claims let faster CTAs take more
        # work, and FC2(A) behind FC1(B) covers the last FC1 tiles. The grouped engine
        # groups the routes itself.
        self.claimed = (
            claimed if (stream or capacity > 8) and 8 <= capacity <= 64 else 0
        )
        self.cut_grid = cut_grid or grid
        # Claimed grouped SMEM (byte offsets): the unit map [claim_cap] Int16, the FC2
        # unit rows ring [16, 8] Int16 and the routes: capacity <= 16, [256] Int32 in
        # the misc block; wider, [16 x capacity] Int16 in a block after it, and a unit
        # map for the most units 16 x capacity routes make.
        self.claim_wide = bool(self.claimed) and capacity > 16
        self.claim_cap = 256
        self.at_units = self.off_misc + self.CLAIM_UNITS
        self.at_ring = self.off_misc + self.CLAIM_RING
        self.at_ids = self.off_misc + self.CLAIM_IDS
        if self.claim_wide:
            pairs = 16 * capacity
            distinct = min(experts, pairs)
            self.claim_cap = distinct + (pairs - distinct) // 8
            self.at_ring = self.at_units + (2 * self.claim_cap + 15) // 16 * 16
            assert self.at_ring + 256 <= self.off_misc + self.CLAIM_QUEUE
            self.at_ids = self.smem_bytes
            self.smem_bytes += 2 * pairs
        if self.claimed:
            static, dynamic, steal, pregrouped, listed = (False,) * 5
        # ``prefetch``: a trailing [PREFETCH_ROWS, 2] (address, bytes) table of the
        # next weights; each CTA's producer pulls its share into L2 once its last
        # weight stage is issued.
        self.prefetch = prefetch
        self.pregrouped = pregrouped and self.grouped
        self.listed = listed and self.pregrouped and self.wide
        self.steal = steal and self.grouped
        self.streamed = stream or self.grouped
        self.paired = fc2_pairs(tp, capacity, self.streamed)
        # ``static``: the MMA warp walks the streamed B<=8 producer's schedule itself
        # (``consume_static``) instead of reading each slot's metadata.
        self.static = static and self.paired and not self.grouped
        # ``dynamic`` (static walk): every FC2 tile-pair job is claimed from one
        # grid-wide counter per call parity instead of the CTA's static slice, so
        # CTAs that stream faster take more of the tail (a pair job is computed
        # alone: bit-identical wherever it runs).
        self.dynamic = dynamic and self.static
        # TP16 streamed B<=8: FC2 tile jobs (DYN tiles of one unit each) claimed
        # grid-wide.
        self.dyn16 = (
            DYN > 0 and tp == 16 and self.streamed and not self.grouped and not claimed
        )
        # ATMEM (TP16 dyn16 only; compile_experts turns it off outside FEATURE_BATCHES).
        self.atmem = (
            ATMEM
            and self.dyn16
            and not self.overlay
            and HBUF == 2
            and not SPLITMMA
            and not CONSUME16
        )
        self.pipe = (
            MMAPIPE
            and self.dyn16
            and not self.overlay
            and not self.atmem
            and not SPLITMMA
            and not CONSUME16
            and not self.static
        )
        self.two = (
            TWOMMA
            and self.dyn16
            and not self.overlay
            and not self.atmem
            and not self.pipe
            and not SPLITMMA
            and not CONSUME16
            and not self.static
            and self.hbuf == 2
        )
        self.pf_ctas = min(PFCTAS, grid)
        # Per-instance feature switches (compile_experts turns them off outside
        # FEATURE_BATCHES).
        self.shpf = SHPF
        self.ahead_early = AHEAD_EARLY and not AHEAD_NONE
        self.hoist = HOIST_WEIGHTS
        self.early_weights = EARLY_WEIGHTS and tp == 16 and capacity <= 8 and grid >= 64
        # The MMA warp walks each claimed item from its first slot's metadata
        # (`consume_claimed`). TP16 T8 enables this at prepare time as well.
        # `lag` (claimed, grouped TP16): the dealing order of `dealt`, on the same walk.
        self.lag = lag
        self.walked = bool(self.claimed) and (self.paired or lag > 0)
        if lag:
            # Each CTA's first item is its index, outside `dealt`: all must be FC1.
            assert self.grouped and self.tiles * lag >= grid
            self.fc2_late = 3
        self.jobs = 14 if self.paired else 28  # FC2 jobs per unit
        if self.q32 and Q32PACK2 in (1, 2) and self.claimed and not self.paired and not _os.environ.get("K31EXP_PK2WIP"):
            raise RuntimeError("K31EXP_Q32PACK2=1 is WIP (launch failure in the pair path, lanes/expbuild2.md); set K31EXP_PK2WIP=1 to debug")
        if self.q32 and Q32PACK2 in (1, 2) and self.claimed and not self.paired:
            assert self.claimed % 2 == 0, f"K31EXP_Q32PACK2 needs an even FC2 claim size, got {self.claimed}"
        self.grain, self.zone, self.victims = (1 if self.paired else 3, 8, 3)
        self.threads = 384
        self.capacity, self.experts, self.grid = (capacity, experts, grid)
        self.publish = publish
        # The boolean of `publish` ("twoshot" at TP16 B33-64) for the feature tests
        # below, which
        # the DSL evaluates with its and_ (a str operand is not supported). Same
        # truthiness as `if publish:`.
        self.publish_on = bool(publish)
        # Wide capacities (> 64) run pregrouped only (``PersistentExperts``).
        assert not self.grouped or self.wide or grid >= capacity
        self.width = min(capacity, 8)
        # SHILP (EXPERTS-BODY-8 design A, bitwise): token-parallel store_hidden. Object field (compile-cache key).
        self.shilp = SHILP
        self.dense = capacity <= 4
        self.rounds = (112 * capacity + 319) // 320 if self.dense else 3
        # CF1 (EXPERTS-5): the cluster-fused static engine; receive slots [CF1_PEERS][8 tokens][128 rows] FP32 appended.
        self.cf1 = (
            CF1
            if CF1 > 1 and tp == 16 and capacity == 8 and not self.claimed and not self.dyn16
            and not self.grouped and self.streamed and not self.paired and self.hbuf == 2
            and not self.atmem and not self.two and not self.pipe and not self.overlay
            else 0
        )
        if self.cf1:
            assert grid % self.cf1 == 0, (grid, self.cf1)
            self.off_recv = (self.smem_bytes + 127) // 128 * 128
            self.smem_bytes = self.off_recv + CF1_PEERS * 4096

    def sync(self, barrier, phase=0, tmem=False):
        """Parity wait (then tcgen05 ordering if `tmem`). Every barrier here is
        CTA-local, so grouped and streamed waits use CTA scope."""
        scope = "cta" if self.streamed else "cluster"
        (wait_tmem if tmem else wait)(barrier, phase, scope=scope)

    def extra_ahead(self):
        """AHEAD_W12 (prepare knob `ahead_w12`, default off): an independent prefetch
        warp.
        Mode 1 retains end shares outside W12_CTAS; mode 2 omits those shares.
        Only the claimed T8 LSU-prefetch path supports this experiment.
        """
        return (
            self.claimed
            and not self.grouped
            and self.capacity == 8
            and self.prefetch
            and getattr(self, "ahead_mode", "end") == "lsu"
            and int(getattr(self, "ahead_w12", 0)) > 0
        )

    # MMA2: misc bytes 4400-4432, free on the claimed T8 path (claim queue/barriers end
    # at 4312,
    # the stealing queue starts at 4608): warp 1 -> warp 12 and warp 12 -> warp 1
    # hand-off mbarriers, the tile record.
    MMA2_H1, MMA2_H12, MMA2_REC = 4400, 4408, 4416

    def mma2_on(self):
        """MMA2 (prepare knob `mma2`, default 0): a 13th warp (warp 12) issues the odd
        stages of every claimed FC1
        tile and warp 1 the even ones, each stage's tcgen05 operations ordered after the
        previous stage's by a
        tcgen05 fence + mbarrier hand-off. Same MMAs, scale copies, commits and
        accumulators in the same order (bits
        unchanged); one warp's per-stage setup and waits overlap the other's MMA
        issue. FC2 stays on warp 1."""
        return (
            bool(self.claimed)
            and not self.grouped
            and self.capacity == 8
            and getattr(self, "walked", False)
            and self.pipe
            and not self.split_items()
            and int(getattr(self, "mma2", 0)) > 0
            and not self.extra_ahead()
            and not SPLITMMA
            and not self.atmem
            and not self.two
        )

    def mma2_warp_index(self):
        """MMA2's warp: `mma2` = 1 -> 12, 13..15 -> that warp; warps 12 .. index - 1
        exit at once."""
        w = int(getattr(self, "mma2", 0))
        return 12 if w < 12 else w

    def bar6(self):
        """Named barrier 6's count: the MMA warp(s), the epilogue warps and warp 3 (TMEM
        teardown)."""
        return 352 if self.mma2_on() else 320

    @cute.jit
    def cta_sync(self):
        if cutlass.const_expr(self.extra_ahead() or self.mma2_on()):
            _bar_sync(0, 384)
        else:
            cute.arch.sync_threads()

    @cute.jit
    def route(self, sm, ids, counters, batch: Int32, warp0_ids=None, first_maps=None):
        """Dedupe after the dependency wait. Capacity <= 2: one work item per routing
        pair; else first occurrences across tokens in order, keeping token slots.
        `warp0_ids` (FASTFIRST): warp 0's routes, already loaded (and ranked) by
        `fast_first`."""
        tid, warp, lane, cta = thread()
        misc = self.off_misc
        table = view(sm.iterator, getattr(self, "off_rtable", 0), Int32, self.experts)
        expert, uof = (view(sm.iterator, misc + o, Int32, 128) for o in (1140, 1652))
        slots = view(sm.iterator, misc + 2176, Int8, 1024)
        slot_words = view(sm.iterator, misc + 2176, Uint32, 256)
        counts = view(sm.iterator, misc + 868, Int32, 4)
        distinct, parity = (view(sm.iterator, misc + o, Int32, 1) for o in (860, 864))
        myid, pairs = (Int32(-1), batch * 16)
        if tid < 128:
            lo, hi = (Uint32(4294967295), Uint32(4294967295))
            if tid < pairs:
                if cutlass.const_expr(warp0_ids is not None):
                    if warp == 0:  # noqa: SIM108 (traced: no ternary on a traced value)
                        myid = warp0_ids
                    else:
                        myid = ids[tid]
                else:
                    myid = ids[tid]
                if cutlass.const_expr(self.capacity <= 2):
                    expert[tid] = myid
                    if tid < 16:
                        lo = lo & Uint32(4294967040) | Uint32(tid % 16)
                    else:
                        lo = lo & Uint32(4294902015) | Uint32(tid % 16) << 8
            slot_words[2 * tid], slot_words[2 * tid + 1] = (lo, hi)
        if tid == 160:
            parity[0] = counters[cta]
        if cutlass.const_expr(self.capacity <= 2) and tid == 0:
            distinct[0] = pairs
        if cutlass.const_expr(first_maps is not None):
            # Reuse warp 0's just-loaded token ids instead of a second global
            # load ahead of route. The hint writes no shared memory.
            first_pf: cutlass.Constexpr = int(getattr(self, "first_pf", 0))
            pflim = Int32(16 * self.tiles)
            if cutlass.const_expr(first_pf >= 30):
                # FIRST_PF_CTAS: how many of the first CTAs hint (default 48 = token 0's
                # 16 units)
                pflim = (batch - (7 if first_pf >= 40 else 8)) * Int32(
                    int(getattr(self, "first_pf_ctas", 48))
                )
            if cutlass.const_expr(first_pf >= 50):
                # FIRST_PF=51: also token 1's new experts. Warp 0 holds tokens 0 (lanes
                # 0-15) and 1
                # (lanes 16-31); route's stable dedup makes token 1's experts absent
                # from token 0, in slot order,
                # units 16, 17, ... So CTA c < 48 + 3 * new hints ids[c // 3] (token 0)
                # and CTA c >= 48 the
                # ((c // 3) - 16)-th new lane's expert. 61 = the same code with a zero
                # runtime limit.
                pflim = (batch - (7 if first_pf < 60 else 8)) * Int32(32 * self.tiles)
            if (warp == 0) & (cta < pflim):
                if cutlass.const_expr(first_pf >= 50):
                    u = cta // self.tiles
                    same = _match_any(myid)
                    new = (lane >= 16) & ((same & Uint32(65535)) == Uint32(0))
                    nmask = Uint32(cute.arch.vote_ballot_sync(new))
                    rk = Int32(cute.arch.popc(nmask & ((Uint32(1) << lane) - 1)))
                    sel = Uint32(cute.arch.vote_ballot_sync(new & (rk == u - 16)))
                    src = Int32(_bfind(sel))
                    if u < 16:
                        src = u
                    first = shuffle(myid, src & 31)
                    if src >= 0:
                        with cute.arch.elect_one():
                            self.pf13(first_maps.iterator,
                                first * self.w13_rows + cta % self.tiles * 128,
                                Int32(0),
                            )
                else:
                    first = shuffle(myid, cta // self.tiles)
                    with cute.arch.elect_one():
                        for ks in cutlass.range_constexpr(first_pf % 10):
                            # FIRST_PF_STRIDE: chunks between hints (2 = consecutive
                            # stages; 4 = every
                            # other stage)
                            self.pf13(first_maps.iterator,
                                first * self.w13_rows + cta % self.tiles * 128,
                                Int32(int(getattr(self, "first_pf_stride", 2)) * ks),
                            )
        self.cta_sync()
        if cutlass.const_expr(STAMP != 0):
            if tid == 0:
                _stamp(64)  # route: slot words written, first CTA barrier passed
        if cutlass.const_expr(self.capacity > 2):
            if tid < pairs:
                cute.arch.atomic_min(
                    table.iterator + myid, tid, sem="relaxed", scope="cta"
                )
            self.cta_sync()
            if cutlass.const_expr(STAMP != 0):
                if tid == 0:
                    _stamp(65)  # route: ids landed + first-occurrence table built
            if tid < 128:
                firstk = Int32(-1)
                if tid < pairs:
                    firstk = table[myid]
                first = (tid < pairs) & (firstk == tid)
                ballot = Uint32(cute.arch.vote_ballot_sync(first))
                if lane == 0:
                    counts[warp] = Int32(cute.arch.popc(ballot))
                cute.arch.barrier(barrier_id=1, number_of_threads=128)
                base = Int32(0)
                for w in cutlass.range_constexpr(3):
                    if warp > w:
                        base += counts[w]
                rank = base + Int32(cute.arch.popc(ballot & (Uint32(1) << lane) - 1))
                if first:
                    uof[tid] = rank
                    expert[rank] = myid
                if tid == 0:
                    distinct[0] = counts[0] + counts[1] + counts[2] + counts[3]
                cute.arch.barrier(barrier_id=1, number_of_threads=128)
                if tid < pairs:
                    slots[uof[firstk] * 8 + tid // 16] = Int8(tid % 16)
            if cutlass.const_expr(STAMP != 0):
                if tid == 0:
                    _stamp(66)  # route: ranks + slot table written (warps 0-3)
        # Retire every thread's hash accesses before async weight-ring reuse.
        cute.arch.fence_proxy("async.shared", space="cta")
        self.cta_sync()
        return (distinct[0], parity[0], expert)

    @cute.jit
    def route_plan(self, sm, ids, counters, batch: Int32, first_maps=None):
        """K31EXP_PLAN (C1): `route`'s outputs (distinct, expert list, token slots) copied from the upstream plan in one
        coalesced read; the first-stage L2 hints of FIRST_PF 30-49 kept (warp 0 lanes 0-15 = token 0's experts)."""
        tid, warp, lane, cta = thread()
        misc = self.off_misc
        expert = view(sm.iterator, misc + 1140, Int32, 128)
        slot_words = view(sm.iterator, misc + 2176, Uint32, 256)
        distinct, parity = (view(sm.iterator, misc + o, Int32, 1) for o in (860, 864))
        pbase = Int64(ids.iterator.toint())
        myid = Int32(-1)
        if cutlass.const_expr(STAMP != 0):
            if tid == 0:
                _stamp(91, _clock64())
        if tid < 256:
            word = _ld_g32(pbase + 516 + Int64(tid) * 4)
            if tid < 128:
                myid = Int32(_ld_g32(pbase + 4 + Int64(tid) * 4))
            slot_words[tid] = word
            if tid < 128:
                expert[tid] = myid
        if cutlass.const_expr(STAMP != 0):
            if tid == 0:
                _stamp(92, _clock64())
        if tid == 288:
            distinct[0] = Int32(_ld_g32(pbase))
        if tid == 320:
            parity[0] = counters[cta]
        if cutlass.const_expr(first_maps is not None):
            first_pf: cutlass.Constexpr = int(getattr(self, "first_pf", 0))
            pflim = Int32(16 * self.tiles)
            if cutlass.const_expr(first_pf >= 30):
                pflim = (batch - (7 if first_pf >= 40 else 8)) * Int32(
                    int(getattr(self, "first_pf_ctas", 48))
                )
            if (warp == 0) & (cta < pflim):
                first = shuffle(myid, cta // self.tiles)
                with cute.arch.elect_one():
                    for ks in cutlass.range_constexpr(first_pf % 10):
                        self.pf13(first_maps.iterator,
                            first * self.w13_rows + cta % self.tiles * 128,
                            Int32(int(getattr(self, "first_pf_stride", 2)) * ks),
                        )
        if cutlass.const_expr(STAMP != 0):
            if tid == 0:
                _stamp(66)
        cute.arch.fence_proxy("async.shared", space="cta")
        self.cta_sync()
        if cutlass.const_expr(STAMP != 0):
            if tid == 0:
                _stamp(93, _clock64())
        return (distinct[0], parity[0], expert)

    @cute.jit
    def clear_table(self, sm):
        """`route`'s first-occurrence table, cleared before the dependency wait."""
        table = view(sm.iterator, getattr(self, "off_rtable", 0), Int32, self.experts)
        for i in range(thread()[0], self.experts, 384):
            table[i] = Int32(2147483647)

    def tables(self, sm, window=True):
        """Grouped unit tables: (expert, eight pair rows (Int16, -1 padded), the rows
        as four words per unit) of every unit in the weight-ring scratch during
        routing, or of this CTA's windows. Views all start from the byte pointer."""
        base, units = (self.off_window, 64) if window else (self.table_base, self.units)
        experts = view(sm.iterator, base, Int32, units)
        rows = view(sm.iterator, base + 4 * units, Int16, 8 * units)
        return experts, rows, view(sm.iterator, base + 4 * units, Uint32, 4 * units)

    @cute.jit
    def first_unit(self, ranges, fc2: cutlass.Constexpr, group):
        """First unit of this CTA's FC1 or FC2 range in `group`."""
        first = ranges[group, 4] // self.jobs
        if cutlass.const_expr(not fc2):
            first = ranges[group, 0] + ranges[group, 2] // 14 // self.tiles
        return first

    @cute.jit
    def local(self, ranges, unit, fc2: cutlass.Constexpr, group):
        """Window index of `unit` (windows: FC1 A, FC1 B, FC2 A, FC2 B)."""
        return (2 * fc2 + group) * 16 + unit - self.first_unit(ranges, fc2, group)

    @cute.jit
    def windows(self, sm, ranges):
        """Copy this CTA's four unit windows (<= 16 units each) out of the scratch."""
        tid, _, _, cta = thread()
        experts, _, words = self.tables(sm, False)
        window_experts, _, window_words = self.tables(sm)
        for w in cutlass.range_constexpr(4):
            fc2, group = (w // 2, w % 2)
            lo, hi = (ranges[group, 2 + 2 * fc2], ranges[group, 3 + 2 * fc2])
            if cutlass.const_expr(self.steal and w == 3):
                hi = self.stolen_end(ranges, cta)
            last = (hi - 1) // self.jobs
            if cutlass.const_expr(not fc2):
                last = ranges[group, 0] + (hi - 1) // 14 // self.tiles
            unit = self.first_unit(ranges, fc2, group) + tid % 16
            if (tid // 16 == w) & (lo < hi) & (unit <= last):
                window_experts[tid] = experts[unit]
                for i in cutlass.range_constexpr(4):
                    window_words[4 * tid + i] = words[4 * unit + i]

    @cute.jit
    def stolen_end(self, ranges, cta):
        """End of the FC2(B) jobs of CTAs up to `cta + victims` (window 3's reach)."""
        stop = cta + self.victims + 1
        if stop > self.grid:
            stop = Int32(self.grid)
        count = ranges[1, 1] // (self.tiles * 14)
        return self.jobs * ranges[1, 0] + stop * self.jobs * count // self.grid

    @cute.jit
    def group(self, sm, ids, workspace, batch: Int32, scalars=None):
        """Grouped routing: per-expert token masks; expert e's
        tokens, in token order, fill ceil(n / 8) units numbered in expert order. Unit
        rows hold pair indices (token * 16 + slot), -1 when padded. Misc scalars:
        units, call, grouped call (`scalars` given: the units only)."""
        tid, warp, lane, cta = thread()
        mw: cutlass.Constexpr = self.mask_words
        masks = view(sm.iterator, 0, Uint32, mw * self.experts)
        base = view(sm.iterator, 4 * mw * self.experts, Int32, self.experts)
        totals = view(
            sm.iterator, 4 * (mw + 1) * self.experts, Int32, self.threads // 32
        )
        experts, rows, row_words = self.tables(sm, False)
        counted = scalars is None
        if cutlass.const_expr(counted):
            scalars = view(sm.iterator, self.off_misc + 1140, Int32, 3)
        threads: cutlass.Constexpr = self.threads
        rounds: cutlass.Constexpr = (16 * self.capacity + threads - 1) // threads
        mine = cute.make_rmem_tensor(rounds, Int32)
        for k in cutlass.range_constexpr(rounds):
            mine[k] = Int32(0)
            if tid + self.threads * k < batch * 16:
                mine[k] = ids[tid + self.threads * k]
        if cutlass.const_expr(counted):
            if tid == 0:
                scalars[1] = view(workspace.iterator, self.ws_counter, Int32, 160)[cta]
            if tid == 1:
                scalars[2] = view(workspace.iterator, self.ws_calls, Int32, 160)[cta]
        for i in range(tid, mw * self.experts, self.threads):
            masks[i] = Uint32(0)
        for i in range(tid, 4 * self.units, self.threads):
            row_words[i] = Uint32(4294967295)
        cute.arch.sync_threads()
        for k in cutlass.range_constexpr(rounds):
            pair = tid + self.threads * k
            if pair < batch * 16:
                token = pair >> 4
                bit = Uint32(1) << (token & 31)
                word = masks.iterator + mw * mine[k] + (token >> 5)
                cute.arch.atomic_or(word, bit, sem="relaxed", scope="cta")
        cute.arch.sync_threads()
        span: cutlass.Constexpr = (self.experts + self.threads - 1) // self.threads
        units = cute.make_rmem_tensor(span, Int32)
        count = Int32(0)
        for j in cutlass.range_constexpr(span):
            units[j], e = (Int32(0), span * tid + j)
            if e < self.experts:
                n = Int32(0)
                for w in cutlass.range_constexpr(mw):
                    n += Int32(cute.arch.popc(masks[mw * e + w]))
                units[j] = Int32(n + 7) >> 3
            count += units[j]
        total = count
        for shift in cutlass.range_constexpr(5):
            other = cute.arch.shuffle_sync_up(total, 1 << shift)
            if lane >= 1 << shift:
                total += other
        if lane == 31:
            totals[warp] = total
        cute.arch.sync_threads()
        start = total - count
        for w in cutlass.range_constexpr(self.threads // 32 - 1):
            if warp > w:
                start += totals[w]
        if tid == self.threads - 1:
            scalars[0] = start + count
        for j in cutlass.range_constexpr(span):
            e = span * tid + j
            if e < self.experts:
                base[e] = start
                for v in range(units[j]):
                    experts[start + v] = e
            start += units[j]
        cute.arch.sync_threads()
        for k in cutlass.range_constexpr(rounds):
            pair = tid + self.threads * k
            if pair < batch * 16:
                e, token = (mine[k], pair >> 4)
                rank, word = (Int32(0), Uint32(0))
                for w in cutlass.range_constexpr(mw):
                    if w < token >> 5:
                        rank += Int32(cute.arch.popc(masks[mw * e + w]))
                    elif w == token >> 5:
                        word = Uint32(masks[mw * e + w])
                below = (Uint32(1) << (token & 31)) - 1
                rank += Int32(cute.arch.popc(word & below))
                rows[(base[e] + (rank >> 3)) * 8 + (rank & 7)] = Int16(pair)
        cute.arch.sync_threads()

    @cute.jit
    def fetch_windows(self, sm, workspace):
        """Pregrouped: the misc scalars from the unit table's header (every CTA's call
        counters are equal between calls), then thread w * 16 + i copies unit i of
        window w (FC1 A, FC1 B, FC2 A, FC2 B as `partition`) out of the table. One
        compact block."""
        tid, _, _, cta = thread()
        scalars = view(sm.iterator, self.off_misc + 1140, Int32, 3)
        table = workspace.iterator + self.ws_group
        if tid == 0:
            header = load_words(table, count=4, mutable=True)
            for i in cutlass.range_constexpr(3):
                scalars[i] = Int32(header[i])
        cute.arch.sync_threads()
        if tid < 64:
            units, fc2, group = (scalars[0], tid >= 32, tid // 16 % 2 == 1)
            middle = units
            if units > 40:
                middle = (units * 50 + 99) // 100
            start, count = (Int32(0), middle)
            if group:
                start, count = (middle, units - middle)
            per = self.tiles * 14
            lo = cta * per * count // self.grid
            hi = (cta + 1) * per * count // self.grid
            first, last = (start + lo // per, start + (hi - 1) // per)
            if fc2:
                lo = cta * self.jobs * count // self.grid
                hi = (cta + 1) * self.jobs * count // self.grid
                if cutlass.const_expr(self.steal):
                    stop = cta + self.victims + 1
                    if stop > self.grid:
                        stop = Int32(self.grid)
                    if group:
                        hi = stop * self.jobs * count // self.grid
                first, last = (start + lo // self.jobs, start + (hi - 1) // self.jobs)
            unit = first + tid % 16
            if (lo < hi) & (unit <= last):
                expert = load_words(table + 16 + 4 * unit, count=1, mutable=True)
                row = load_words(
                    table + self.group_rows + 16 * unit, count=4, mutable=True
                )
                window_experts, _, window_words = self.tables(sm)
                window_experts[tid] = Int32(expert[0])
                for i in cutlass.range_constexpr(4):
                    window_words[4 * tid + i] = row[i]

    @cute.jit
    def list_windows(self, sm, workspace, lists):
        """Listed: this call's units are ceil(n_e / 8) per expert in expert order over
        the routing lists of parity `generation & 1`; a unit's rows are its expert's
        listed pairs 8v..8v+7 (-1 padded; any pair order: every token's FC1/FC2 column
        is computed alone, so outputs do not depend on it). Every CTA scans the 896
        counts into unit bases (SMEM scratch at 0, before the weight ring is used),
        copies its four windows as `fetch_windows` does, and clears its share of the
        other parity's counts for the next call."""
        tid, warp, lane, cta = thread()
        experts: cutlass.Constexpr = LIST_EXPERTS
        scalars = view(sm.iterator, self.off_misc + 1140, Int32, 3)
        base = view(sm.iterator, 0, Int32, experts)
        counts = view(sm.iterator, 4 * experts, Int32, experts)
        totals = view(sm.iterator, 8 * experts, Int32, self.threads // 32)
        generation = view(workspace.iterator, self.ws_calls, Int32, 160)[cta]
        parity = generation & 1
        span: cutlass.Constexpr = (experts + self.threads - 1) // self.threads
        units = cute.make_rmem_tensor(span, Int32)
        count = Int32(0)
        for j in cutlass.range_constexpr(span):
            units[j], e = (Int32(0), span * tid + j)
            if e < experts:
                n = lists[parity * experts + e]
                counts[e] = n
                units[j] = (n + 7) >> 3
            count += units[j]
        total = count
        for shift in cutlass.range_constexpr(5):
            other = cute.arch.shuffle_sync_up(total, 1 << shift)
            if lane >= 1 << shift:
                total += other
        if lane == 31:
            totals[warp] = total
        cute.arch.sync_threads()
        start = total - count
        for w in cutlass.range_constexpr(self.threads // 32 - 1):
            if warp > w:
                start += totals[w]
        if tid == self.threads - 1:
            scalars[0] = start + count
        if tid == 0:
            scalars[1] = view(workspace.iterator, self.ws_counter, Int32, 160)[cta]
            scalars[2] = generation
        for j in cutlass.range_constexpr(span):
            e = span * tid + j
            if e < experts:
                base[e] = start
            start += units[j]
        lo = cta * experts // self.grid
        hi = (cta + 1) * experts // self.grid
        for e in range(lo + tid, hi, self.threads):
            lists[(parity ^ 1) * experts + e] = Int32(0)
        cute.arch.sync_threads()
        if tid < 64:
            total_units, fc2, group = (scalars[0], tid >= 32, tid // 16 % 2 == 1)
            middle = total_units
            if total_units > 40:
                middle = (total_units * 50 + 99) // 100
            start, count = (Int32(0), middle)
            if group:
                start, count = (middle, total_units - middle)
            per = self.tiles * 14
            lo = cta * per * count // self.grid
            hi = (cta + 1) * per * count // self.grid
            first, last = (start + lo // per, start + (hi - 1) // per)
            if fc2:
                lo = cta * self.jobs * count // self.grid
                hi = (cta + 1) * self.jobs * count // self.grid
                if cutlass.const_expr(self.steal):  # window 3 reaches the victims
                    stop = cta + self.victims + 1
                    if stop > self.grid:
                        stop = Int32(self.grid)
                    if group:
                        hi = stop * self.jobs * count // self.grid
                first, last = (start + lo // self.jobs, start + (hi - 1) // self.jobs)
            unit = first + tid % 16
            if (lo < hi) & (unit <= last):
                below, above = (Int32(0), Int32(experts))  # last e with base <= unit
                for _ in cutlass.range_constexpr(10):
                    probe = (below + above) // 2
                    if above - below > 1:
                        if base[probe] <= unit:
                            below = probe
                        else:
                            above = probe
                expert, n = (below, counts[below])
                first_row = (unit - base[below]) * 8
                pairs = LIST_PAIRS + (parity * experts + expert) * WIDE_ROWS
                window_experts, _, window_words = self.tables(sm)
                window_experts[tid] = expert
                for i in cutlass.range_constexpr(4):
                    word = Uint32(0)
                    for h in cutlass.range_constexpr(2):
                        row = first_row + 2 * i + h
                        pair = Int32(-1)
                        if row < n:
                            pair = lists[pairs + row]
                        word |= (Uint32(pair) & Uint32(65535)) << 16 * h
                    window_words[4 * tid + i] = word

    @cute.jit
    def gather_x(self, sm, plan, ranges, batch):
        """Warp 3 (grouped): cp.async each FC1 stage's 8-row MXFP8 slice and scale
        rows out of the plan (complete before the dependency wait returns) into its
        slot; full[slot] counts the 32 lanes besides the producer (which stands in for
        them on FC2 stages and the end). Padded rows repeat the unit's first token
        (their outputs are dropped)."""
        lane, ws = (thread()[2], plan.iterator)
        stages, rows = (self.stages, self.tables(sm)[1])
        full, empty = (
            view(sm.iterator, self.off_misc + o, Uint64, stages)
            for o in (self.bar_full, self.bar_empty)
        )
        chunk, lanes = (lane & 15, lane // 16)
        image = [self.off_x + swizzled(chunk, 2 * j + lanes) for j in range(4)]
        scale = self.off_xsf + lane // 8 * 128 + (lane & 7) * 16
        sources = cute.make_rmem_tensor(5, Int32)
        slot, phase, issued = (Int32(0), Int32(0), Int32(0))
        for group in cutlass.range_constexpr(2):
            lo, hi = (ranges[group, 2], ranges[group, 3])
            ks, r, index = (lo % 14, lo // 14 % self.tiles, Int32(16 * group))
            if lo < hi:
                self.row_sources(rows, index, sources, batch)
            for s in cutlass.range(lo, hi, unroll=1):
                if issued >= stages:
                    self.sync(empty.iterator + slot, phase ^ 1)
                for j in cutlass.range_constexpr(4):
                    src = sources[j] + ks * 256 + chunk * 16
                    copy_g2s(sm.iterator + image[j] + slot * 2048, ws + src)
                if lane < 16:
                    src = self.plan_xsf + sources[4] + (2 * ks + lane // 8) * 16
                    copy_g2s(sm.iterator + scale + slot * 256, ws + src)
                cute.arch.cp_async_mbarrier_arrive_noinc(full.iterator + slot)
                slot, issued = (slot + 1, issued + 1)
                if slot == stages:
                    slot, phase = (Int32(0), phase ^ 1)
                ks += 1
                if ks == 14:
                    ks, r = (Int32(0), r + 1)
                    if r == self.tiles:
                        r, index = (Int32(0), index + 1)
                        if s + 1 < hi:
                            self.row_sources(rows, index, sources, batch)

    @cute.jit
    def row_sources(self, rows, index, sources, batch):
        """Byte offsets of this lane's four MXFP8 rows and scale row of window unit
        `index` (padded rows repeat its first token)."""
        lane = thread()[2]
        for j in cutlass.range_constexpr(5):
            row = 2 * j + lane // 16 if j < 4 else lane & 7
            pair = Int32(rows[index * 8 + row])
            if pair < 0:
                pair = Int32(rows[index * 8])
            sources[j] = (pair >> 4) * (3584 if j < 4 else 448)

    @cute.jit
    def partition(self, distinct: Int32, cta: Int32):
        """FC1(A), FC1(B), FC2(A), FC2(B) work partitions."""
        middle = distinct
        if distinct > 40:
            middle = (distinct * 50 + 99) // 100
        if cutlass.const_expr(STMID > 0):
            middle = distinct
        ranges = cute.make_rmem_tensor((2, 6), Int32)
        pgrid: cutlass.Constexpr = self.cf1 if self.cf1 else self.grid  # CF1: the cluster
        for group in cutlass.range_constexpr(2):
            start, end = (Int32(0), middle) if group == 0 else (middle, distinct)
            count = end - start
            size = self.tiles * 14 * count
            ranges[group, 0], ranges[group, 1] = (start, size)
            ranges[group, 2] = self.fcut(cta, size, pgrid)
            ranges[group, 3] = self.fcut(cta + 1, size, pgrid)
            n = self.jobs
            ranges[group, 4] = n * start + cta * n * count // pgrid
            ranges[group, 5] = n * start + (cta + 1) * n * count // pgrid
        if cutlass.const_expr(self.static):
            self.balance(ranges, cta)
        return ranges

    @cute.jit
    def fcut(self, c, size, grid: cutlass.Constexpr):
        """Static FC1 cut c of `size` stages over `grid` CTAs (STOFF: interior cuts k stages early on a grid - 1 pitch)."""
        cut = Int32(c * size // grid)
        if cutlass.const_expr(STOFF > 0):
            cut = Int32(c * (size // (grid - 1)) - STOFF)
            if c <= 0:
                cut = Int32(0)
            if cut < 0:
                cut = Int32(0)
            if (c >= grid) | (cut > size):
                cut = Int32(size)
        return cut

    @cute.jit
    def balance(self, ranges, cta: Int32):
        """FC2(B) jobs (three stages each) dealt so that every CTA's FC1 + FC2 stage
        count is within one job of the grid's mean, once FC2(B) has >= 2 jobs per
        CTA (so the cut points stay monotone); else the even split stays. Only FC2
        boundaries move: the FC1 split, hence every FP32 partial sum, is unchanged."""
        n, per = (self.jobs, self.tiles * 14)
        jobs_a, jobs_b = (n * (ranges[0, 1] // per), n * (ranges[1, 1] // per))
        if jobs_b >= 2 * self.grid:
            total = ranges[0, 1] + ranges[1, 1] + 3 * (jobs_a + jobs_b)
            cuts = cute.make_rmem_tensor(2, Int32)
            for i in cutlass.range_constexpr(2):
                c = cta + i
                fc1 = c * ranges[0, 1] // self.grid + c * ranges[1, 1] // self.grid
                x = c * total // self.grid - fc1 - 3 * (c * jobs_a // self.grid)
                cut = (x + 1) // 3
                if cut < 0:
                    cut = Int32(0)
                if cut > jobs_b:
                    cut = jobs_b
                cuts[i] = n * ranges[1, 0] + cut
            ranges[1, 4], ranges[1, 5] = (cuts[0], cuts[1])

    @cute.jit
    def schedule(self, ranges, experts, n: Int32):
        """Returns the stage's (kind, a, b, c) metadata and its TMA arguments."""
        n1a = ranges[0, 3] - ranges[0, 2]
        n1b = ranges[1, 3] - ranges[1, 2]
        n2a = ranges[0, 5] - ranges[0, 4]
        kind, a, b, c = (Int32(0), Int32(0), Int32(0), Int32(0))
        row, chunk, scale_bytes, scale_offset = (Int32(0), Int32(0), Int32(0), Int64(0))
        if n < n1a + n1b:
            group = Int32(n >= n1a)
            s = ranges[group, 2] + (n - n1a if group == 1 else n)
            tile = self.tiles * ranges[group, 0] + s // 14
            ks = s % 14
            expert, r = (experts[tile // self.tiles], tile % self.tiles)
            a, b = (tile, ks)
            opens = Int32((s == ranges[group, 2]) | (ks == 0))
            c = opens | Int32((s == ranges[group, 3] - 1) | (ks == 13)) << 1
            row, chunk = (expert * self.w13_rows + r * 128, 2 * ks)
            scale_offset = Int64(expert) * self.w13_scale_bytes + r * 14336 + ks * 1024
            scale_bytes = Int32(1024)
        else:
            step = n - n1a - n1b
            unit, half = (step // self.fc2_stages, step % self.fc2_stages)
            group = Int32(unit >= n2a)
            job = ranges[group, 4] + (unit - n2a if group == 1 else unit)
            u, tile = (job // 28, job % 28)
            expert = experts[u]
            kind = Int32(1) if half == 0 else Int32(3)
            a, b = (u, tile)
            row, chunk = (expert * 3584 + tile * 128, 2 * half)
            scale_offset = Int64(expert) * self.w2_scale_bytes
            scale_offset += tile * self.w2_tile_scale_bytes
            scale_offset += half * 1024
            scale_bytes = Int32(min(1024, self.w2_tile_scale_bytes) if half == 0 else self.w2_tile_scale_bytes - 1024)
        return (kind, a, b, c), (row, chunk, scale_offset, scale_bytes)

    @cute.jit
    def poll_hidden(self, sm, source, buffer: Int32):
        """Poll real K data and scale bytes, preserving TP16 padding semantics."""
        lane = thread()[2]
        chunks: cutlass.Constexpr = self.h_image_bytes // 512
        values, scale = (cute.make_rmem_tensor((chunks, 4), Uint32), Uint32(0))
        valid_bytes = min(4, max(0, self.tiles * 2 - 4 * (lane & 3)))
        mask = Uint32(4294967295)
        if valid_bytes < 4:
            mask = (Uint32(1) << 8 * valid_bytes) - 1
        ready = False
        wd_t18 = wdog.start()
        while not ready:
            bad = False
            for v in cutlass.range_constexpr(chunks):
                index = lane + 32 * v
                words = load_volatile(source + index * 16, count=4)
                for w in cutlass.range_constexpr(4):
                    values[v, w] = words[w]
                atom, token, position = (index >> 6, index >> 3 & 7, index & 7)
                if 8 * atom + (position ^ token) < self.tiles * 4:
                    for w in cutlass.range_constexpr(4):
                        bad |= has_ff_byte(words[w])
            scale = load_volatile(source + self.h_image_bytes + lane * 4)[0]
            if valid_bytes > 0:
                bad |= has_ff_byte(scale & mask)
            ready = cute.arch.vote_all_sync(not bad)
            wdog.check(wd_t18, "moe.xtp16.image", address=wdog.addr(source))
        wdog.passed("moe.xtp16.image")
        image = sm.iterator + self.off_h + buffer * self.h_image_bytes
        for v in cutlass.range_constexpr(chunks):
            words = tuple(values[v, w] for w in range(4))
            store_shared_words(image + (lane + 32 * v) * 16, words)
        word = cute.arch.shuffle_sync(scale, 4 * (lane & 7) + (lane >> 3))
        if lane < 8 * self.h_chunks:
            sf = sm.iterator + self.off_hsf + buffer * self.h_scale_bytes
            store_shared_words(sf + (lane >> 3) * 128 + (lane & 7) * 16, (word,) * 4)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()

    @cute.jit
    def poll_local_hidden(self, sm, ranges):
        """CF1_FLAG (warp 2): for each unit of this CTA's FC2 jobs, wait until the real image pieces and scale bytes
        in SMEM buffer `unit` are no longer 0xFF (the owners' DSMEM stores), then make them visible to the MMAs'
        async proxy and arrive on hfull[unit]."""
        lane = thread()[2]
        full = view(sm.iterator, self.off_misc + self.bar_hfull, Uint64, 2)
        lo, hi = (ranges[0, 4], ranges[0, 5])
        if hi > lo:
            for u in range(lo // self.jobs, (hi - 1) // self.jobs + 1):
                image = shared_address(sm.iterator + self.off_h) + Uint32(u * self.h_image_bytes)
                sf = shared_address(sm.iterator + self.off_hsf) + Uint32(u * self.h_scale_bytes)
                ready = False
                wd_t19 = wdog.start()
                while not ready:
                    bad = False
                    for v in cutlass.range_constexpr(self.h_image_bytes // 512):
                        index = lane + 32 * v
                        atom, token, position = (index >> 6, index >> 3 & 7, index & 7)
                        if 8 * atom + (position ^ token) < self.tiles * 4:
                            for w in cutlass.range_constexpr(4):
                                bad |= has_ff_byte(_ld_shared_volatile(image + Uint32(index * 16 + 4 * w)))
                    if lane < 16:
                        mask = Uint32(4294967295)
                        if lane >= 8:
                            mask = Uint32(65535)
                        for w in cutlass.range_constexpr(4):
                            word = _ld_shared_volatile(sf + Uint32((lane >> 3) * 128 + (lane & 7) * 16 + 4 * w))
                            bad |= has_ff_byte(word & mask)
                    ready = cute.arch.vote_all_sync(not bad)
                    wdog.check(wd_t19, "moe.xtp16.image_h", src=u)
                wdog.passed("moe.xtp16.image_h")
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(full.iterator + u)

    @cute.jit
    def load_hidden(self, sm, workspace, ranges, parity, ids=None, batch=None):
        """`ids` (grouped `claimed`): also each unit's rows into the ring entry of
        its ordinal (the epilogue's FC2 rows; a ring entry is reused 16 units later,
        while the epilogue trails the MMA by at most 16 accumulators)."""
        lane = thread()[2]
        full = view(sm.iterator, self.off_misc + self.bar_hfull, Uint64, self.hbuf)
        empty = view(sm.iterator, self.off_misc + self.bar_hempty, Uint64, self.hbuf)
        ordinal = Int32(-1)
        queued: cutlass.Constexpr = (
            self.steal or self.dynamic or bool(self.claimed) or self.dyn16
        )
        if cutlass.const_expr(queued):
            unit = self.pop_unit(sm, Int32(0))
            while unit >= 0:
                ordinal += 1
                buffer = ordinal % self.hbuf
                if ordinal >= self.hbuf:
                    self.sync(empty.iterator + buffer, (ordinal // self.hbuf) - 1 & 1)
                    cute.arch.fence_proxy("async.shared", space="cta")  # MMA read it
                if cutlass.const_expr(ids is not None):
                    units_map = view(sm.iterator, self.at_units, Int16, self.claim_cap)
                    entry = self.at_ring + (ordinal & 15) * 16
                    rows = view(sm.iterator, entry, Int16, 8)
                    self.unit_rows(sm, batch, Int32(units_map[unit]), rows)
                image = self.image(workspace, parity, unit)
                if cutlass.const_expr(STAMP != 0):
                    if lane == 0:
                        _stamp(74)  # claimed hidden loader: poll starts (last unit)
                self.poll_hidden(sm, image, buffer)
                if cutlass.const_expr(STAMP != 0):
                    if lane == 0:
                        _stamp(75)  # claimed hidden loader: image landed (last unit)
                if lane == 0:
                    cute.arch.mbarrier_arrive(full.iterator + buffer)
                unit = self.pop_unit(sm, ordinal + 1)
        for g in cutlass.range_constexpr(2 * (not queued)):
            if ranges[g, 5] > ranges[g, 4]:
                lo, hi = (ranges[g, 4] // self.jobs, (ranges[g, 5] - 1) // self.jobs)
                for u in range(lo, hi + 1):
                    ordinal += 1
                    buffer = ordinal & 1
                    if ordinal >= 2:
                        self.sync(empty.iterator + buffer, (ordinal >> 1) - 1 & 1)
                        cute.arch.fence_proxy("async.shared", space="cta")
                    image = self.image(workspace, parity, u)
                    if cutlass.const_expr(STAMP != 0):
                        if (lane == 0) & (ordinal == 0):
                            _stamp(52)  # static hidden loader: first poll starts
                    self.poll_hidden(sm, image, buffer)
                    if cutlass.const_expr(STAMP != 0):
                        if lane == 0:
                            _stamp(53)  # static hidden loader: image landed (last)
                    if lane == 0:
                        cute.arch.mbarrier_arrive(full.iterator + buffer)

    @cute.jit
    def queue(self, sm):
        """The unit queue: (units [8], full [8], empty [8] barriers)."""
        bars = self.off_misc + self.bar_queue
        units = view(sm.iterator, self.off_queue, Int32, 8)
        full = view(sm.iterator, bars, Uint64, 8)
        return units, full, view(sm.iterator, bars + 64, Uint64, 8)

    @cute.jit
    def push_unit(self, sm, pushed, unit):
        """Producer: queue `unit` (-1 ends) for the hidden loader."""
        units, full, empty = self.queue(sm)
        slot = pushed % 8
        if pushed >= 8:
            self.sync(empty.iterator + slot, (pushed // 8 - 1) & 1)
        units[slot] = unit
        cute.arch.mbarrier_arrive(full.iterator + slot)
        return pushed + 1

    @cute.jit
    def pop_unit(self, sm, popped):
        """Hidden loader warp: the `popped`-th queued unit."""
        units, full, empty = self.queue(sm)
        slot = popped % 8
        self.sync(full.iterator + slot, popped // 8 & 1)
        unit = units[slot]
        cute.arch.sync_warp()
        if thread()[2] == 0:
            cute.arch.mbarrier_arrive(empty.iterator + slot)
        return unit

    @cute.jit
    def fc2_job(self, ring, state, maps, experts, ranges, j, group: cutlass.Constexpr):
        """FC2 job `j` (absolute) of window `group`: queue a new unit, then issue
        its stages (TP8 a tile pair, TP16 a tile) exactly as the static walk does."""
        slot, phase, issued, pushed, current = state
        unit, job = (j // self.jobs, j % self.jobs)
        if unit != current:
            pushed = self.push_unit(ring[0], pushed, unit)
            current = unit
        index = 32 + 16 * group + unit - self.first_unit(ranges, 1, group)
        expert = experts[index]
        if cutlass.const_expr(self.paired):
            work = (maps.iterator, expert, unit, 2 * job)
            slot, phase, issued = self.fc2_pair(ring, slot, phase, issued, *work)
        else:
            row = expert * 3584 + job * 128
            offset = Int64(expert) * self.w2_scale_bytes
            offset += job * self.w2_tile_scale_bytes
            tma = (maps.iterator + 128, ring[3], row, Int32(0), offset, Int32(min(1024, self.w2_tile_scale_bytes)))
            meta = (Int32(1), unit, job, Int32(0))
            slot, phase, issued = self.issue(ring, slot, phase, issued, meta, tma, True)
        return slot, phase, issued, pushed, current

    @cute.jit
    def fc2_jobs(self, ring, state, maps, experts, ranges, lo, hi, group):
        for j in cutlass.range(lo, hi, unroll=1):
            state = self.fc2_job(ring, state, maps, experts, ranges, j, group)
        return state

    @cute.jit
    def claims(self, ring, state, maps, experts, ranges, counter, base, grains, back):
        """Grains of one zone (`grains` from job `base`) claimed through
        `counter` (baseline -1: low half front claims, high half back claims) from
        the front or the `back`; the next claim is in flight while one issues.
        Returns the state and the grains taken."""
        step = (1 << 16) if back else 1
        pending = claim(counter, step)
        active, taken = (grains > 0, Int32(0))
        while active:
            value = pending + 1
            front, rear = (Int32(value & 65535), Int32(value >> 16))
            active = front + rear < grains
            if active:
                ahead = claim(counter, step)
                index = front
                if back:
                    index = grains - 1 - rear
                lo = base + index * self.grain
                hi = lo + self.grain
                state = self.fc2_jobs(ring, state, maps, experts, ranges, lo, hi, 1)
                pending, taken = (ahead, taken + 1)
        return state, taken

    @cute.jit
    def fc2_steal(self, ring, state, maps, experts, ranges, workspace, parity):
        """FC2 with tail stealing: FC2(A) and the static head of FC2(B), the owner's
        zone from the front, then the zones of CTAs cta + 1 .. cta + victims from the
        back while their units fit window 3; the queue ends with -1."""
        cta = thread()[3]
        n, g = (self.jobs, self.grain)
        head = (ranges[0, 4], ranges[0, 5], 0)
        state = self.fc2_jobs(ring, state, maps, experts, ranges, *head)
        counters = workspace.iterator + self.ws_steal + 640 * parity
        lo, hi = (ranges[1, 4], ranges[1, 5])
        grains = (hi - lo) // g
        if grains > self.zone:
            grains = Int32(self.zone)
        base = hi - grains * g
        state = self.fc2_jobs(ring, state, maps, experts, ranges, lo, base, 1)
        own = (counters + 4 * cta, base, grains, False)
        state, _ = self.claims(ring, state, maps, experts, ranges, *own)
        start, count = (ranges[1, 0], ranges[1, 1] // (self.tiles * 14))
        first = ranges[1, 4] // n
        victim = cta + 1
        while (victim <= cta + self.victims) & (victim < self.grid):
            lo = n * start + victim * n * count // self.grid
            hi = n * start + (victim + 1) * n * count // self.grid
            grains = (hi - lo) // g
            if grains > self.zone:
                grains = Int32(self.zone)
            if (hi - 1) // n - first > 15:
                victim = cta + self.victims + 1  # beyond window 3: stop
            else:
                counter = counters + 4 * victim
                work = (counter, hi - grains * g, grains, True)
                state, taken = self.claims(ring, state, maps, experts, ranges, *work)
                victim = victim + 1
        slot, phase, issued, pushed, current = state
        pushed = self.push_unit(ring[0], pushed, Int32(-1))
        return slot, phase, issued

    @cute.jit
    def fetch(self, sm, desc, scales, full, slot, row, chunk, offset, size, more=None):
        """Weight box and scale bytes (`more`: a second `size`-byte scale run)."""
        offset_smem = slot * 32768
        if cutlass.const_expr(self.overlay):
            if slot == 5:
                offset_smem = Int32(self.off_x)
        if cutlass.const_expr(self.q32mask):
            # FC1 stages carry 1024 scale bytes, tp 32 FC2 stages 512: FC1 boxes use the 4-D map
            if size == 1024:
                load_tma4_q32(sm.iterator + offset_smem, desc, full.iterator + slot, row, chunk)
            else:
                load_tma3(sm.iterator + offset_smem, desc, full.iterator + slot, row, chunk)
        else:
            load_tma3(sm.iterator + offset_smem, desc, full.iterator + slot, row, chunk)
        dst = sm.iterator + self.off_sfa + slot * 1024
        copy_evict(dst, scales.iterator + offset, size, full.iterator + slot)
        if cutlass.const_expr(more is not None):
            copy_evict(dst + 512, scales.iterator + more, size, full.iterator + slot)

    @cute.jit
    def pf13(self, desc, row, chunk):
        """L2 prefetch of an FC1 box (TP32-A Q32MASK: the 4-D map)."""
        if cutlass.const_expr(self.q32mask):
            prefetch_map4_q32(desc, row, chunk)
        else:
            prefetch_map(desc, row, chunk)

    @cute.jit
    def produce(self, sm, maps, w13_scales, w2_scales, ranges, experts):
        """Producer lane; dynamic scale bytes: 1024, or 512 for the TP8 FC2 tail."""
        stages = self.stages
        barriers = view(sm.iterator, self.off_misc, Uint64, 2 * stages)
        metadata = view(sm.iterator, self.off_meta, Int32, 4 * stages)
        fc1 = ranges[0, 3] - ranges[0, 2] + ranges[1, 3] - ranges[1, 2]
        fc2 = ranges[0, 5] - ranges[0, 4] + ranges[1, 5] - ranges[1, 4]
        total = fc1 + self.fc2_stages * fc2
        for n in cutlass.range(total, unroll=1):
            slot, phase = (n % stages, n // stages % 2)
            meta, tma = self.schedule(ranges, experts, n)
            if n >= stages:
                empty = barriers.iterator + stages + slot
                self.sync(empty, phase ^ 1)
            for i in cutlass.range_constexpr(4):
                metadata[4 * slot + i] = meta[i]
            cute.arch.mbarrier_arrive_and_expect_tx(
                barriers.iterator + slot, 16384 + tma[3]
            )
            if meta[0] == 0:
                self.fetch(sm, maps.iterator, w13_scales, barriers, slot, *tma)
            else:
                self.fetch(sm, maps.iterator + 128, w2_scales, barriers, slot, *tma)
        slot, phase = (total % stages, total // stages % 2)
        if total >= stages:
            self.sync(barriers.iterator + stages + slot, phase ^ 1)
        for i in cutlass.range_constexpr(4):
            metadata[4 * slot + i] = Int32(2 if i == 0 else 0)
        cute.arch.mbarrier_arrive(barriers.iterator + slot)

    @cute.jit
    def stream(
        self, sm, maps, w13_scales, w2_scales, ranges, experts, steal=None, table=None
    ):
        """Producer lane walking its FC1 then FC2 stages incrementally (no per-stage
        divisions; the expert is re-read only when the unit changes). Grouped expert
        tables are this CTA's windows; else they hold every distinct expert."""
        tiles, w13, w2 = (self.tiles, maps.iterator, maps.iterator + 128)
        barriers = view(sm.iterator, self.off_misc, Uint64, 2 * self.stages)
        metadata = view(sm.iterator, self.off_meta, Int32, 4 * self.stages)
        ring = (sm, barriers, metadata, w2_scales)
        slot, phase, issued = (Int32(0), Int32(0), Int32(0))
        n_fc1 = ranges[0, 3] - ranges[0, 2] + ranges[1, 3] - ranges[1, 2]
        n_fc2 = ranges[0, 5] - ranges[0, 4] + ranges[1, 5] - ranges[1, 4]
        total = n_fc1 + self.fc2_stages * n_fc2
        ahead = (maps, w13_scales, w2_scales, ranges, experts)
        for group in cutlass.range_constexpr(2):
            lo, hi = (ranges[group, 2], ranges[group, 3])
            ks, tile = (lo % 14, tiles * ranges[group, 0] + lo // 14)
            r, index = (tile % tiles, self.first_unit(ranges, 0, group))
            if cutlass.const_expr(self.grouped):
                index = Int32(16 * group)
            expert = experts[index]
            for s in cutlass.range(lo, hi, unroll=1):
                opens, closes = ((s == lo) | (ks == 0), (s == hi - 1) | (ks == 13))
                c = Int32(opens) | Int32(closes) << 1
                if cutlass.const_expr(self.overlay):
                    c |= Int32(issued + 1 == n_fc1) << 2
                row = expert * self.w13_rows + r * 128
                offset = Int64(expert) * self.w13_scale_bytes + r * 14336 + ks * 1024
                tma = (w13, w13_scales, row, 2 * ks, offset, Int32(1024))
                if cutlass.const_expr(PF > 0):
                    self.lookahead(*ahead, issued + PF, total)
                if cutlass.const_expr(BOOST > 0):
                    if issued == self.stages:
                        for b in cutlass.range_constexpr(BOOST):
                            self.lookahead(*ahead, issued + b, total)
                slot, phase, issued = self.issue(
                    ring, slot, phase, issued, (Int32(0), tile, ks, c), tma, False
                )
                ks += 1
                if ks == 14:
                    ks, tile, r = (Int32(0), tile + 1, r + 1)
                    if r == tiles:
                        r, index = (Int32(0), index + 1)
                        expert = experts[index]
        if cutlass.const_expr(FIN3 and self.dyn16 and self.publish_on):
            fin3 = view(sm.iterator, self.off_misc + FIN3_BAR, Uint64, 1)
            cute.arch.mbarrier_arrive(fin3.iterator)
        if cutlass.const_expr(self.steal):
            state = (slot, phase, issued, Int32(0), Int32(-1))
            work = (ring, state, maps, experts, ranges, *steal)
            slot, phase, issued = self.fc2_steal(*work)
        if cutlass.const_expr(self.dynamic):
            work = (ring, slot, phase, issued, maps, experts, ranges, steal[0])
            slot, phase, issued = self.fc2_dynamic(*work)
            self.end_ring(barriers, metadata, slot, phase, issued)
            if cutlass.const_expr(table is not None):
                self.prefetch_next(table)
        if cutlass.const_expr(self.dyn16):
            work = (ring, slot, phase, issued, maps, experts, ranges, steal[0])
            if cutlass.const_expr(STEAL16 > 0):
                slot, phase, issued = self.fc2_steal16(*work, steal[1])
            elif cutlass.const_expr(DYNORDER):
                slot, phase, issued = self.fc2_rr16(*work)
            elif cutlass.const_expr(DYNT > 0):
                slot, phase, issued = self.fc2_pooled16(*work)
            else:
                slot, phase, issued = self.fc2_dynamic16(*work)
            if cutlass.const_expr(
                table is not None and getattr(self, "ahead_hold", 0) > 0
            ):
                # AHEAD_HOLD: end the ring first, then issue this CTA's share of the
                # ahead prefetch only once every
                # producer of the grid has issued its last weight TMA.
                self.end_ring(barriers, metadata, slot, phase, issued)
                self.hold_grid(steal[0], steal[1])
                self.prefetch_next(table)
            else:
                if cutlass.const_expr(table is not None):
                    self.prefetch_next(table)
                self.end_ring(barriers, metadata, slot, phase, issued)
        for group in cutlass.range_constexpr(
            2 * (not (self.steal or self.dynamic or self.dyn16))
        ):
            lo, hi = (ranges[group, 4], ranges[group, 5])
            unit, tile, index = (lo // self.jobs, lo % self.jobs, lo // self.jobs)
            if cutlass.const_expr(self.grouped):
                index = Int32(32 + 16 * group)
            expert = experts[index]
            for _ in cutlass.range(lo, hi, unroll=1):
                if cutlass.const_expr(self.paired):
                    job = (maps.iterator, expert, unit, 2 * tile)
                    slot, phase, issued = self.fc2_pair(ring, slot, phase, issued, *job)
                else:
                    for half in cutlass.range_constexpr(self.fc2_stages):
                        size = 1024 if half == 0 else self.w2_tile_scale_bytes - 1024
                        row = expert * 3584 + tile * 128
                        offset = Int64(expert) * self.w2_scale_bytes + half * 1024
                        offset += tile * self.w2_tile_scale_bytes
                        tma = (w2, w2_scales, row, 2 * half, offset, Int32(size))
                        meta = (Int32(1 if half == 0 else 3), unit, tile, Int32(0))
                        if cutlass.const_expr(PF > 0 and not self.paired):
                            self.lookahead(*ahead, issued + PF, total)
                        slot, phase, issued = self.issue(
                            ring, slot, phase, issued, meta, tma, True
                        )
                tile += 1
                if tile == self.jobs:
                    unit, tile, index = (unit + 1, Int32(0), index + 1)
                    expert = experts[index]
        if cutlass.const_expr(not (self.dynamic or self.dyn16)):
            if cutlass.const_expr(table is not None):
                self.prefetch_next(table)
            self.end_ring(barriers, metadata, slot, phase, issued)

    @cute.jit
    def hold_grid(self, workspace, parity):
        """AHEAD_HOLD: arrive on the call parity's producer counter (workspace ws_claim
        + 8 + 4 parity, -1 between
        calls: the 0xff fill, re-armed by the next call's `rearm`), then poll until all
        `grid` producers arrived.
        A stale counter can only end the wait early (never block): arrivals only add."""
        counter = workspace.iterator + self.ws_claim + 8 + 4 * parity
        claim(counter, 1)
        wd_t20 = wdog.start()
        while Int32(load_volatile(counter)[0]) < Int32(self.grid - 1):
            _sleep(self.ahead_hold)
            wdog.check(wd_t20, "moe.xtp16.ahead_grid_barrier", src=parity, want=self.grid - 1, address=wdog.addr(counter))
        wdog.passed("moe.xtp16.ahead_grid_barrier")

    @cute.jit
    def lookahead(self, maps, w13_scales, w2_scales, ranges, experts, n, total):
        """L2 prefetch of weight stage `n` (box and scale bytes), if it exists."""
        if n < total:
            meta, tma = self.schedule(ranges, experts, n)
            row, chunk, offset, size = tma
            if meta[0] == 0:
                self.pf13(maps.iterator, row, chunk)
                prefetch_bytes(w13_scales.iterator + offset, size)
            else:
                prefetch_map(maps.iterator + 128, row, chunk)
                prefetch_bytes(w2_scales.iterator + offset, size)

    @cute.jit
    def end_ring(self, barriers, metadata, slot, phase, issued):
        """The end marker (kind 2) in the next ring slot."""
        if cutlass.const_expr(self.overlay):
            if phase >> (slot + 8) & 1:
                self.sync(
                    barriers.iterator + self.stages + slot, (phase >> slot & 1) ^ 1
                )
        elif issued >= self.stages:
            self.sync(barriers.iterator + self.stages + slot, phase ^ 1)
        for i in cutlass.range_constexpr(4):
            metadata[4 * slot + i] = Int32(2 if i == 0 else 0)
        if cutlass.const_expr(self.pipe):
            cute.arch.mbarrier_arrive(barriers.iterator + ISSUED_OFF // 8 + slot)
        arrivals = 33 if self.grouped else 1
        cute.arch.mbarrier_arrive(barriers.iterator + slot, arrive_count=arrivals)

    @cute.jit
    def fc2_dynamic(self, ring, slot, phase, issued, maps, experts, ranges, ws):
        """Every FC2 tile-pair job (unit-major over all distinct experts) claimed
        from the grid-wide counter (-1 at entry), the next claim in flight while one
        issues; units are queued for the hidden loader as they change, then -1.
        Every CTA ends on exactly one claim past the jobs, so the grid's last claim
        returns total + grid - 2: its CTA re-arms the counter for the next call (no
        CTA of this call touches it again; the next call starts after this one)."""
        units = ranges[1, 0] + ranges[1, 1] // (self.tiles * 14)
        total = self.jobs * units
        counter = ws.iterator + self.ws_claim
        pending = claim(counter, 1)
        pushed, current, active = (Int32(0), Int32(-1), True)
        while active:
            job = Int32(pending) + 1
            active = job < total
            if active:
                ahead = claim(counter, 1)
                unit = job // self.jobs
                if unit != current:
                    pushed = self.push_unit(ring[0], pushed, unit)
                    current = unit
                work = (maps.iterator, experts[unit], unit, 2 * (job % self.jobs))
                slot, phase, issued = self.fc2_pair(ring, slot, phase, issued, *work)
                pending = ahead
        if Int32(pending) == total + self.grid - 2:
            store_words(counter, (Uint32(4294967295),), scope="gpu")
        self.push_unit(ring[0], pushed, Int32(-1))
        return slot, phase, issued

    @cute.jit
    def fc2_tile(self, ring, slot, phase, issued, maps, expert, unit, tile):
        """One TP16 FC2 stage: tile `tile` (128 rows, full K) of `expert`."""
        row = expert * 3584 + tile * 128
        offset = Int64(expert) * self.w2_scale_bytes + tile * self.w2_tile_scale_bytes
        tma = (maps.iterator + 128, ring[3], row, Int32(0), offset, Int32(min(1024, self.w2_tile_scale_bytes)))
        meta = (Int32(1), unit, tile, Int32(0))
        return self.issue(ring, slot, phase, issued, meta, tma, True)

    @cute.jit
    def fc2_rr16(self, ring, slot, phase, issued, maps, experts, ranges, ws):
        """DYNORDER: claim g -> grain k of CTA c's static slice (A slices first, then
        B),
        c = g % grid, k = g // grid; grains past a slice's end are empty claims."""
        # >= ceil(max slice / DYN): slices are <= 16 tiles
        rounds: cutlass.Constexpr = 8
        start, count_b = (ranges[1, 0], ranges[1, 1] // (self.tiles * 14))
        count_a = ranges[0, 1] // (self.tiles * 14)
        total = 2 * rounds * self.grid
        counter = ws.iterator + self.ws_claim
        pending = claim(counter, 1)
        pushed, current, active = (Int32(0), Int32(-1), True)
        while active:
            g = Int32(pending) + 1
            active = g < total
            if active:
                ahead = claim(counter, 1)
                half = g // (rounds * self.grid)
                r = g - half * rounds * self.grid
                k, c = (r // self.grid, r % self.grid)
                lo = c * 28 * count_a // self.grid
                hi = (c + 1) * 28 * count_a // self.grid
                if half == 1:
                    lo = 28 * start + c * 28 * count_b // self.grid
                    hi = 28 * start + (c + 1) * 28 * count_b // self.grid
                j = lo + k * DYN
                for t in cutlass.range_constexpr(DYN):
                    if j + t < hi:
                        unit, tile = ((j + t) // 28, (j + t) % 28)
                        if unit != current:
                            pushed = self.push_unit(ring[0], pushed, unit)
                            current = unit
                        work = (maps, experts[unit], unit, tile)
                        slot, phase, issued = self.fc2_tile(
                            ring, slot, phase, issued, *work
                        )
                pending = ahead
        if pending == Uint32(total + self.grid - 2):
            store_words(counter, (Uint32(4294967295),), scope="gpu")
        self.push_unit(ring[0], pushed, Int32(-1))
        return slot, phase, issued

    @cute.jit
    def zone_claims(
        self, ring, state, maps, experts, counter, zone, grains, back, pending
    ):
        """Grains [0, grains) of the zone starting at tile job `zone` claimed through
        `counter` (-1 based: low half front claims, high half back claims) from the
        front
        or the `back`; `pending`: this side's first claim, already issued. The next
        claim
        is in flight while one issues."""
        step = (1 << 16) if back else 1
        slot, phase, issued, pushed, current = state
        active = grains > 0
        while active:
            value = pending + 1
            front, rear = (Int32(value & 65535), Int32(value >> 16))
            active = front + rear < grains
            if active:
                ahead = claim(counter, step)
                index = front
                if back:
                    index = grains - 1 - rear
                j = zone + index * DYN
                for t in cutlass.range_constexpr(DYN):
                    unit, tile = ((j + t) // 28, (j + t) % 28)
                    if unit != current:
                        pushed = self.push_unit(ring[0], pushed, unit)
                        current = unit
                    work = (maps, experts[unit], unit, tile)
                    slot, phase, issued = self.fc2_tile(
                        ring, slot, phase, issued, *work
                    )
                pending = ahead
        return slot, phase, issued, pushed, current

    @cute.jit
    def fc2_steal16(self, ring, slot, phase, issued, maps, experts, ranges, ws, parity):
        """STEAL16: static FC2(A) slice, static head of the FC2(B) slice, own zone from
        the
        front, then the zones of CTAs cta + 1 .. cta + VICTIMS from the back."""
        cta = thread()[3]
        start, count = (ranges[1, 0], ranges[1, 1] // (self.tiles * 14))
        counters = ws.iterator + self.ws_steal + 640 * parity
        own = claim(counters + 4 * cta, 1)  # in flight during the static slices
        state = (slot, phase, issued, Int32(0), Int32(-1))
        state = self.fc2_static_tiles(
            ring, state, maps, experts, ranges[0, 4], ranges[0, 5]
        )
        lo, hi = (ranges[1, 4], ranges[1, 5])
        grains = (hi - lo) // DYN
        if grains > STEAL16:
            grains = Int32(STEAL16)
        zone = hi - grains * DYN
        state = self.fc2_static_tiles(ring, state, maps, experts, lo, zone)
        work = (counters + 4 * cta, zone, grains, False, own)
        state = self.zone_claims(ring, state, maps, experts, *work)
        for v in cutlass.range_constexpr(1, VICTIMS + 1):
            victim = cta + v
            if victim < self.grid:
                v_lo = 28 * start + victim * 28 * count // self.grid
                v_hi = 28 * start + (victim + 1) * 28 * count // self.grid
                v_grains = (v_hi - v_lo) // DYN
                if v_grains > STEAL16:
                    v_grains = Int32(STEAL16)
                counter = counters + 4 * victim
                first = claim(counter, 1 << 16)
                work = (counter, v_hi - v_grains * DYN, v_grains, True, first)
                state = self.zone_claims(ring, state, maps, experts, *work)
        slot, phase, issued, pushed, current = state
        self.push_unit(ring[0], pushed, Int32(-1))
        return slot, phase, issued

    @cute.jit
    def fc2_static_tiles(self, ring, state, maps, experts, lo, hi):
        """Static FC2 jobs [lo, hi) (unit-major absolute tile jobs), units queued as
        they change."""
        slot, phase, issued, pushed, current = state
        unit, tile = (lo // 28, lo % 28)
        for _ in cutlass.range(lo, hi, unroll=1):
            if unit != current:
                pushed = self.push_unit(ring[0], pushed, unit)
                current = unit
            work = (maps, experts[unit], unit, tile)
            slot, phase, issued = self.fc2_tile(ring, slot, phase, issued, *work)
            tile += 1
            if tile == 28:
                unit, tile = (unit + 1, Int32(0))
        return slot, phase, issued, pushed, current

    @cute.jit
    def fc2_pooled16(self, ring, slot, phase, issued, maps, experts, ranges, ws):
        """DYNT: this CTA's static FC2(A) slice and FC2(B) slice minus its last DYNT
        tiles,
        then pool claims: item i = grain i % (DYNT / DYN) of CTA i // (DYNT / DYN)'s
        pooled
        tail. The grid's last claim (items + grid - 2) re-arms the counter."""
        per: cutlass.Constexpr = DYNT // DYN
        counter = ws.iterator + self.ws_claim
        pending = claim(counter, 1)  # in flight during the static slices
        state = (slot, phase, issued, Int32(0), Int32(-1))
        state = self.fc2_static_tiles(
            ring, state, maps, experts, ranges[0, 4], ranges[0, 5]
        )
        lo, hi = (ranges[1, 4], ranges[1, 5])
        cut = hi - DYNT
        if cut < lo:
            cut = lo
        state = self.fc2_static_tiles(ring, state, maps, experts, lo, cut)
        slot, phase, issued, pushed, current = state
        start, count = (ranges[1, 0], ranges[1, 1] // (self.tiles * 14))
        total = per * self.grid
        active = True
        while active:
            item = Int32(pending) + 1
            active = item < total
            if active:
                ahead = claim(counter, 1)
                owner = item // per
                o_lo = 28 * start + owner * 28 * count // self.grid
                o_hi = 28 * start + (owner + 1) * 28 * count // self.grid
                o_cut = o_hi - DYNT
                if o_cut < o_lo:
                    o_cut = o_lo
                j = o_cut + (item - owner * per) * DYN
                for t in cutlass.range_constexpr(DYN):
                    if j + t < o_hi:
                        unit, tile = ((j + t) // 28, (j + t) % 28)
                        if unit != current:
                            pushed = self.push_unit(ring[0], pushed, unit)
                            current = unit
                        work = (maps, experts[unit], unit, tile)
                        slot, phase, issued = self.fc2_tile(
                            ring, slot, phase, issued, *work
                        )
                pending = ahead
        if pending == Uint32(total + self.grid - 2):
            store_words(counter, (Uint32(4294967295),), scope="gpu")
        self.push_unit(ring[0], pushed, Int32(-1))
        return slot, phase, issued

    @cute.jit
    def fc2_dynamic16(self, ring, slot, phase, issued, maps, experts, ranges, ws):
        """TP16: FC2 jobs (DYN consecutive tiles of one unit, unit-major) claimed from
        the grid-wide counter (-1 at entry), CDEPTH claims in flight; DYNA: this CTA's
        static FC2(A) slice first and only the FC2(B) units' jobs are claimed. Units are
        queued for the hidden loader as they change, then -1. The grid's last claim
        (total + CDEPTH * claimers - 2) re-arms the counter."""
        per: cutlass.Constexpr = 28 // DYN
        claimers: cutlass.Constexpr = self.grid
        units = ranges[1, 0] + ranges[1, 1] // (self.tiles * 14)
        first = Int32(0)
        pushed, current = (Int32(0), Int32(-1))
        unit, tile = (Int32(0), Int32(0))
        if cutlass.const_expr(DYNA):
            first = ranges[1, 0]
            lo, hi = (ranges[0, 4], ranges[0, 5])
            unit, tile = (lo // 28, lo % 28)
            for _ in cutlass.range(lo, hi, unroll=1):
                if unit != current:
                    pushed = self.push_unit(ring[0], pushed, unit)
                    current = unit
                work = (maps, experts[unit], unit, tile)
                slot, phase, issued = self.fc2_tile(ring, slot, phase, issued, *work)
                tile += 1
                if tile == 28:
                    unit, tile = (unit + 1, Int32(0))
        tiles_all = 28 * (units - first)
        single = Int32(0)
        if cutlass.const_expr(TAIL1 > 0):
            single = (Int32(TAIL1) // DYN) * DYN
            if single > tiles_all:
                single = tiles_all
        # DYN-tile jobs, then `single` one-tile jobs
        grained = (tiles_all - single) // DYN
        total = grained + (tiles_all - grained * DYN)
        counter = ws.iterator + self.ws_claim
        active = True
        pending, later = (Uint32(total), Uint32(total))
        static1: cutlass.Constexpr = STATIC1 and CDEPTH == 1
        # claimed jobs start at `claimers` (STATIC1)
        offset = Uint32(claimers if static1 else 0)
        if thread()[3] < claimers:
            if cutlass.const_expr(static1):
                pending = Uint32(thread()[3] - 1)  # the first job is this CTA's index
                # no static job: the one failing claim every claimer makes
                if thread()[3] >= total:
                    pending = claim(counter, 1) + offset
            else:
                pending = claim(counter, 1)
            if cutlass.const_expr(CDEPTH > 1):
                later = claim(counter, 1)
        else:
            active = False
        while active:
            job = Int32(pending) + 1
            active = job < total
            if active:
                ahead = claim(counter, 1) + offset
                if job < grained:
                    unit = first + job // per
                    tile = (job - (unit - first) * per) * DYN
                    if unit != current:
                        pushed = self.push_unit(ring[0], pushed, unit)
                        current = unit
                    expert = experts[unit]
                    for t in cutlass.range_constexpr(DYN):
                        work = (maps, expert, unit, tile + t)
                        slot, phase, issued = self.fc2_tile(
                            ring, slot, phase, issued, *work
                        )
                else:
                    j = grained * DYN + job - grained
                    unit = first + j // 28
                    tile = j % 28
                    if unit != current:
                        pushed = self.push_unit(ring[0], pushed, unit)
                        current = unit
                    work = (maps, experts[unit], unit, tile)
                    slot, phase, issued = self.fc2_tile(
                        ring, slot, phase, issued, *work
                    )
                if cutlass.const_expr(CDEPTH > 1):
                    pending, later = (later, ahead)
                else:
                    pending = ahead
        last = Uint32(total + CDEPTH * claimers - 2)
        if cutlass.const_expr(static1):
            # total claims = (total - claimers) successful + one failing claim per
            # claimer = total;
            # the last returns total - 2 (pending carries the + claimers offset).
            last = Uint32(total - 2) + offset
        mine = thread()[3] < claimers
        if (pending == last) & mine:
            store_words(counter, (Uint32(4294967295),), scope="gpu")
        if cutlass.const_expr(CDEPTH > 1):
            if (later == last) & mine:
                store_words(counter, (Uint32(4294967295),), scope="gpu")
        self.push_unit(ring[0], pushed, Int32(-1))
        return slot, phase, issued

    @cute.jit
    def prefetch_rows(
        self,
        table,
        rows: cutlass.Constexpr,
        dummy=None,
        sink=None,
        ctas: cutlass.Constexpr = 0,
    ):
        """The calling warp's share of the (address, bytes) rows as bulk L2 prefetches
        of
        16384-byte chunks: lane r loads row r, rows are shuffled to the warp, chunks are
        dealt round-robin over the grid's lanes (lane-major) in table order. `dummy`
        (an SMEM address): every 128 B line is touched by a 4-byte cp.async into it
        instead (lines dealt lane-major); the caller waits for them before exit.
        `sink` (SMEM sink address, mbarrier address): each chunk is a bulk TMA load
        into the sink instead; every lane arrives on the barrier once after its loads
        (the caller waits for phase 0 before exit)."""
        lane, cta = thread()[2], thread()[3]
        lo_a, hi_a, lo_n = (Uint32(0), Uint32(0), Uint32(0))
        if lane < rows:
            address, size = table[lane, 0], table[lane, 1]
            lo_a, hi_a = Uint32(address & Int64(4294967295)), Uint32(address >> 32)
            lo_n = Uint32(size & Int64(2147483647))
        # Lane-major workers: chunk i goes to CTA i % pf_ctas, lane i // pf_ctas (every
        # CTA issues a few).
        n_ctas: cutlass.Constexpr = ctas if ctas > 0 else self.pf_ctas
        worker, workers, phase = (
            Int32(lane * n_ctas + cta),
            Int32(n_ctas * 32),
            Int32(0),
        )
        for r in cutlass.range_constexpr(rows):
            a_lo, a_hi = (shuffle(lo_a, r), shuffle(hi_a, r))
            nbytes = Int32(shuffle(lo_n, r))
            address = Int64(a_hi) << 32 | Int64(a_lo)
            if cutlass.const_expr(dummy is not None):
                lines = nbytes >> 7
                index = (worker - phase % workers + workers) % workers
                while index < lines:
                    _touch_line(dummy, address + Int64(index) * 128)
                    index += workers
                phase += lines
            else:
                chunks = (nbytes + 16383) >> 14
                index = (worker - phase % workers + workers) % workers
                while index < chunks:
                    size = nbytes - index * 16384
                    if size > 16384:
                        size = Int32(16384)
                    size = size & Int32(-16)
                    if size > 0:
                        if cutlass.const_expr(sink is not None):
                            _sink_chunk(
                                sink[0],
                                (address + Int64(index) * 16384) & Int64(-16),
                                size,
                                sink[1],
                            )
                        else:
                            prefetch_bulk(
                                (address + Int64(index) * 16384) & Int64(-16), size
                            )
                    index += workers
                phase += chunks
        if cutlass.const_expr(sink is not None):
            cute.arch.mbarrier_arrive(sink[2])

    @cute.jit
    def touch_rows(self, table, rows: cutlass.Constexpr, dummy):
        """AHEAD_TOUCH: the calling warp's share of every 128 B line of the (address,
        bytes) rows, one 4-byte cp.async each into `dummy` (lines dealt lane-major over
        the grid's CTAs); waits for them."""
        lane, cta = thread()[2], thread()[3]
        lo_a, hi_a, lo_n = (Uint32(0), Uint32(0), Uint32(0))
        if lane < rows:
            address, size = table[lane, 0], table[lane, 1]
            lo_a, hi_a = Uint32(address & Int64(4294967295)), Uint32(address >> 32)
            lo_n = Uint32(size & Int64(2147483647))
        worker, workers, phase = (
            Int32(lane * self.grid + cta),
            Int32(self.grid * 32),
            Int32(0),
        )
        for r in cutlass.range_constexpr(rows):
            a_lo, a_hi = (shuffle(lo_a, r), shuffle(hi_a, r))
            nbytes = Int32(shuffle(lo_n, r))
            address = Int64(a_hi) << 32 | Int64(a_lo)
            lines = nbytes >> 7
            index = (worker - phase % workers + workers) % workers
            while index < lines:
                _touch_line(dummy, address + Int64(index) * 128)
                index += workers
            phase += lines
        _cp_async_wait_all()

    @cute.jit
    def touch_share(self, table, rows: cutlass.Constexpr, dummy, worker, workers):
        """TAILTOUCH: lines index = worker (mod workers) of the (address, bytes) rows,
        one 4-byte cp.async.ca each
        into `dummy`; waits for them."""
        lane = thread()[2]
        lo_a, hi_a, lo_n = (Uint32(0), Uint32(0), Uint32(0))
        if lane < rows:
            address, size = table[lane, 0], table[lane, 1]
            lo_a, hi_a = Uint32(address & Int64(4294967295)), Uint32(address >> 32)
            lo_n = Uint32(size & Int64(2147483647))
        phase = Int32(0)
        for r in cutlass.range_constexpr(rows):
            a_lo, a_hi = (shuffle(lo_a, r), shuffle(hi_a, r))
            nbytes = Int32(shuffle(lo_n, r))
            address = Int64(a_hi) << 32 | Int64(a_lo)
            lines = nbytes >> 7
            index = (worker - phase % workers + workers) % workers
            while index < lines:
                _touch_line(dummy, address + Int64(index) * 128)
                index += workers
            phase += lines
        _cp_async_wait_all()

    @cute.jit
    def touch_throttled(
        self, table, rows: cutlass.Constexpr, dummy, depth: cutlass.Constexpr
    ):
        """AHEAD_TOUCH3: `touch_rows` with at most `depth` touches per lane in flight."""
        lane, cta = thread()[2], thread()[3]
        lo_a, hi_a, lo_n = (Uint32(0), Uint32(0), Uint32(0))
        if lane < rows:
            address, size = table[lane, 0], table[lane, 1]
            lo_a, hi_a = Uint32(address & Int64(4294967295)), Uint32(address >> 32)
            lo_n = Uint32(size & Int64(2147483647))
        worker, workers, phase = (
            Int32(lane * self.grid + cta),
            Int32(self.grid * 32),
            Int32(0),
        )
        inflight = Int32(0)
        if cutlass.const_expr(TOUCH_DYN):
            for r in cutlass.range(rows, unroll=1):
                a_lo, a_hi = (shuffle(lo_a, r), shuffle(hi_a, r))
                nbytes = Int32(shuffle(lo_n, r))
                address = Int64(a_hi) << 32 | Int64(a_lo)
                lines = nbytes >> 7
                if cutlass.const_expr(TOUCH_STRIDE > 1):
                    lines = (lines + TOUCH_STRIDE - 1) // TOUCH_STRIDE
                index = (worker - phase % workers + workers) % workers
                while index < lines:
                    _touch_line(
                        dummy,
                        (address + Int64(index) * (128 * TOUCH_STRIDE)) & Int64(-16),
                    )
                    index += workers
                    inflight += 1
                    if inflight == depth:
                        _cp_async_wait_all()
                        inflight = Int32(0)
                phase += lines
        else:
            for r in cutlass.range_constexpr(rows):
                a_lo, a_hi = (shuffle(lo_a, r), shuffle(hi_a, r))
                nbytes = Int32(shuffle(lo_n, r))
                address = Int64(a_hi) << 32 | Int64(a_lo)
                lines = nbytes >> 7
                if cutlass.const_expr(TOUCH_STRIDE > 1):
                    lines = (lines + TOUCH_STRIDE - 1) // TOUCH_STRIDE
                index = (worker - phase % workers + workers) % workers
                while index < lines:
                    _touch_line(
                        dummy,
                        (address + Int64(index) * (128 * TOUCH_STRIDE)) & Int64(-16),
                    )
                    index += workers
                    inflight += 1
                    if inflight == depth:
                        _cp_async_wait_all()
                        inflight = Int32(0)
                phase += lines
        _cp_async_wait_all()

    @cute.jit
    def prefetch_next(self, table, lanes: cutlass.Constexpr = 1):
        """This CTA's share of the (address, bytes) rows as bulk L2 prefetches of
        16384-byte chunks dealt round-robin over the grid in table order (zero rows
        skipped).
        `lanes` > 1: every lane of the calling warp is a worker (CTA-major). AHEAD_WAIT
        (`self.ahead_wait` chunks): the first chunks (table order) went out at the
        wait."""
        skip: cutlass.Constexpr = getattr(self, "ahead_wait", 0) if self.dyn16 else 0
        cta = Int64(thread()[3])
        workers, phase, row = Int64(self.grid), Int64(0), Int32(0)
        if cutlass.const_expr(lanes > 1):
            cta = Int64(thread()[3] * lanes + thread()[2])
            workers = Int64(self.grid * lanes)
        while row < table.shape[0]:
            base, nbytes = table[row, 0], table[row, 1]
            if (base != 0) & (nbytes > 0):
                chunks = (nbytes + 16383) // 16384
                index = cta - phase % workers
                if index < 0:
                    index += workers
                while index < chunks:
                    size = nbytes - index * 16384
                    if size > 16384:
                        size = Int64(16384)
                    size = size & Int64(-16)
                    if cutlass.const_expr(skip > 0):
                        if (size > 0) & (phase + index >= skip):
                            address = (base + index * 16384) & Int64(-16)
                            prefetch_bulk(address, size.to(Int32))
                    else:
                        if size > 0:
                            address = (base + index * 16384) & Int64(-16)
                            prefetch_bulk(address, size.to(Int32))
                    index += workers
                phase += chunks
            row += 1

    @cute.jit
    def prefetch_lines(self, table, worker: Int32, workers: cutlass.Constexpr):
        """`prefetch_next`'s share of this CTA (16 KB chunks round-robin over the grid
        in
        table order) as 128 B LSU line prefetches dealt over `workers` threads."""
        cta, grid = Int64(thread()[3]), Int64(self.grid)
        phase, row = Int64(0), Int32(0)
        while row < table.shape[0]:
            base, nbytes = table[row, 0], table[row, 1]
            if (base != 0) & (nbytes > 0):
                chunks = (nbytes + 16383) // 16384
                index = cta - phase % grid
                if index < 0:
                    index += grid
                while index < chunks:
                    start = base + index * 16384
                    end = start + 16384
                    if end > base + nbytes:
                        end = base + nbytes
                    address = (start & Int64(-128)) + Int64(worker) * 128
                    while address < end:
                        if cutlass.const_expr(getattr(self, "ahead_evl", 0) == 1):
                            _prefetch_line_evl(address)
                        elif cutlass.const_expr(getattr(self, "ahead_evl", 0) == 2):
                            _prefetch_line_evict_normal(address)
                        else:
                            _prefetch_line(address)
                        address += workers * 128
                    index += grid
                phase += chunks
            row += 1

    @cute.jit
    def prefetch_claimed(
        self,
        table,
        counter,
        batch: cutlass.Constexpr,
        cap: cutlass.Constexpr,
        sleep: cutlass.Constexpr,
    ):
        """AHEAD_PRE2 (warp 3, before the dependency wait): claim `batch` 16 KB chunks
        of the (address, bytes) rows
        at a time from `counter` (-1 between calls; chunks in table order) and
        LSU-prefetch their lines (lane-strided),
        the next claim in flight meanwhile; stop when the rows run out or after `cap`
        claims (late CTAs find them
        claimed). `sleep` ns after each batch paces the issue."""
        lane = thread()[2]
        lo_a, hi_a, lo_n = (Uint32(0), Uint32(0), Uint32(0))
        if lane < PREFETCH_ROWS:
            address, size = table[lane, 0], table[lane, 1]
            lo_a, hi_a = Uint32(address & Int64(4294967295)), Uint32(address >> 32)
            lo_n = Uint32(size & Int64(2147483647))
        total = Int32(0)
        for r in cutlass.range_constexpr(PREFETCH_ROWS):
            total += (Int32(shuffle(lo_n, r)) + 16383) >> 14
        # the counter is -1 between calls
        mine = Int32(shuffle(claim_add(counter, lane, batch), 0)) + 1
        claims = Int32(0)
        while (mine < total) & (claims < cap):
            nxt = Int32(-1)
            if claims + 1 < cap:
                nxt = Int32(shuffle(claim_add(counter, lane, batch), 0)) + 1
            for k in cutlass.range_constexpr(batch):
                chunk = mine + k
                phase = Int32(0)
                for r in cutlass.range_constexpr(PREFETCH_ROWS):
                    nbytes = Int32(shuffle(lo_n, r))
                    chunks = (nbytes + 16383) >> 14
                    if (chunk >= phase) & (chunk < phase + chunks):
                        base = (
                            Int64(shuffle(hi_a, r)) << 32 | Int64(shuffle(lo_a, r))
                        ) + Int64(chunk - phase) * 16384
                        end = Int64(shuffle(hi_a, r)) << 32 | Int64(shuffle(lo_a, r))
                        end = end + Int64(nbytes)
                        address = (base & Int64(-128)) + Int64(lane) * 128
                        for i in cutlass.range_constexpr(4):
                            if address + i * 4096 < end:
                                _prefetch_line(address + i * 4096)
                    phase += chunks
            if cutlass.const_expr(sleep > 0):
                _sleep(sleep)
            claims += 1
            mine = Int32(-1)
            if nxt >= 0:
                mine = nxt
            if mine < 0:
                mine = total

    @cute.jit
    def prefetch_head(self, table, rows: cutlass.Constexpr, count: cutlass.Constexpr):
        """AHEAD_WAIT: the first `count` 16 KB chunks (table order) of the (address,
        bytes) rows, dealt over the
        calling warp's lanes of every CTA (lane-major: chunk i -> CTA i % grid, lane
        i // grid)."""
        lane, cta = thread()[2], thread()[3]
        lo_a, hi_a, lo_n = (Uint32(0), Uint32(0), Uint32(0))
        if lane < rows:
            address, size = table[lane, 0], table[lane, 1]
            lo_a, hi_a = Uint32(address & Int64(4294967295)), Uint32(address >> 32)
            lo_n = Uint32(size & Int64(2147483647))
        worker, phase = (Int32(lane * self.grid + cta), Int32(0))
        for r in cutlass.range_constexpr(rows):
            a_lo, a_hi = (shuffle(lo_a, r), shuffle(hi_a, r))
            nbytes = Int32(shuffle(lo_n, r))
            address = Int64(a_hi) << 32 | Int64(a_lo)
            chunks = (nbytes + 16383) >> 14
            index = worker - phase
            if (index >= 0) & (index < chunks) & (worker < count):
                size = nbytes - index * 16384
                if size > 16384:
                    size = Int32(16384)
                size = size & Int32(-16)
                if size > 0:
                    prefetch_bulk((address + Int64(index) * 16384) & Int64(-16), size)
            phase += chunks

    # Claimed grouped engine: SMEM (misc) unit map [256] Int16 (expert | v << 12, v
    # the expert's 8-token group), FC2 unit rows ring [16, 8] Int16 (by hidden
    # ordinal), the routes [16 x 16] Int32.
    CLAIM_UNITS, CLAIM_RING, CLAIM_IDS = 1280, 1792, 2080

    @cute.jit
    def fast_first(self, sm, ids, maps, w13_scales, batch: Int32):
        """FASTFIRST (claimed T8, warp 0, right after the dependency wait): warp 0 alone
        ranks the
        first occurrences of all routes (position p = 32 r + lane; `route`'s table and
        rule: the
        atomic minimum position per expert, then rank by position) and requests the
        first ring
        stages of this CTA's first item (FC1 tile `cta` = expert rank cta // tiles, row
        tile
        cta % tiles) before the CTA-wide `route`, which then reproduces the same ranks.
        The table is outside the weight ring (`off_rtable`), so these TMAs cannot race
        `route`'s table. Returns warp 0's routes (positions 0-31) for `route`."""
        lane, cta = (thread()[2], thread()[3])
        table = view(sm.iterator, self.off_rtable, Int32, self.experts)
        pairs = batch * 16
        routes = cute.make_rmem_tensor(4, Int32)
        routes.fill(-1)
        for r in cutlass.range_constexpr(4):
            if lane + 32 * r < pairs:
                routes[r] = ids[lane + 32 * r]
        for r in cutlass.range_constexpr(4):
            if routes[r] >= 0:
                cute.arch.atomic_min(
                    table.iterator + routes[r],
                    lane + 32 * r,
                    sem="relaxed",
                    scope="cta",
                )
        cute.arch.sync_warp()
        k = cta // self.tiles
        below = (Uint32(1) << Uint32(lane)) - Uint32(1)
        count, found = (Int32(0), Int32(-1))
        for r in cutlass.range_constexpr(4):
            owner = Int32(-2)  # never a position
            if routes[r] >= 0:
                owner = table[routes[r]]
            first = owner == lane + 32 * r
            bits = Uint32(cute.arch.vote_ballot_sync(first))
            rank = count + Int32(cute.arch.popc(bits & below))
            hit = Uint32(cute.arch.vote_ballot_sync(first & (rank == k)))
            if hit != Uint32(0):
                found = shuffle(routes[r], Int32(_ctz(hit)))
            count += Int32(cute.arch.popc(bits))
        if found >= 0:  # warp-uniform: this CTA's first item is an FC1 tile
            r = cta % self.tiles
            row = found * self.w13_rows + r * 128
            base = Int64(found) * self.w13_scale_bytes + r * 14336
            barriers = view(sm.iterator, self.off_misc, Uint64, 2 * self.stages)
            if lane == 0:
                for ks in cutlass.range(min(self.stages, 14), unroll=1):
                    work = (row, 2 * ks, base + ks * 1024, Int32(1024))
                    self.fetch(sm, maps.iterator, w13_scales, barriers, ks, *work)
        return routes[0]

    @cute.jit
    def warm_first(self, sm, ids, maps, w13_scales, batch: Int32):
        """FIRST_WARM: warp-0 route ranking before the CTA-wide route.

        Mode 1 runs the same ranking instructions on synthetic positions before
        the dependency wait; mode 2 skips that pass. No real input or weight
        request is accessed on the dry pass. The table is outside the TMA ring.
        Other warps cannot update it until route's first CTA barrier, which warp
        0 reaches only after this method returns.
        """
        lane, cta = thread()[2], thread()[3]
        table = view(sm.iterator, self.off_rtable, Int32, self.experts)
        barriers = view(sm.iterator, self.off_misc, Uint64, 2 * self.stages)
        metadata = view(sm.iterator, self.off_meta, Int32, 4 * self.stages)
        start = Int32(1)
        if cutlass.const_expr(int(getattr(self, "first_warm", 0)) == 1):
            start = cutlass.select_(
                cta < int(getattr(self, "first_warm_ctas", 96)), Int32(0), Int32(1)
            )
        for phase in cutlass.range(start, 2, unroll=1):
            if phase == 1:
                cute.arch.griddepcontrol_wait()
            routes = cute.make_rmem_tensor(4, Int32)
            for r in cutlass.range_constexpr(4):
                routes[r] = lane + 32 * r
                if phase == 1:
                    routes[r] = Int32(-1)
                    if lane + 32 * r < batch * 16:
                        routes[r] = ids[lane + 32 * r]
            for r in cutlass.range_constexpr(4):
                if routes[r] >= 0:
                    cute.arch.atomic_min(
                        table.iterator + routes[r],
                        lane + 32 * r,
                        sem="relaxed",
                        scope="cta",
                    )
            cute.arch.sync_warp()
            below = (Uint32(1) << Uint32(lane)) - Uint32(1)
            count, found = Int32(0), Int32(-1)
            for r in cutlass.range_constexpr(4):
                owner = Int32(-2)
                if routes[r] >= 0:
                    owner = table[routes[r]]
                first = owner == lane + 32 * r
                bits = Uint32(cute.arch.vote_ballot_sync(first))
                rank = count + Int32(cute.arch.popc(bits & below))
                hit = Uint32(
                    cute.arch.vote_ballot_sync(first & (rank == cta // self.tiles))
                )
                if hit != Uint32(0):
                    found = shuffle(routes[r], Int32(_ctz(hit)))
                count += Int32(cute.arch.popc(bits))
            if (phase == 1) & (found >= 0):
                row = found * self.w13_rows + cta % self.tiles * 128
                base = Int64(found) * self.w13_scale_bytes + cta % self.tiles * 14336
                with cute.arch.elect_one():
                    for ks in cutlass.range(self.first_burst_count(), unroll=1):
                        metadata[4 * ks], metadata[4 * ks + 1] = Int32(0), cta
                        metadata[4 * ks + 2], metadata[4 * ks + 3] = ks, Int32(0)
                        if cutlass.const_expr(self.pipe):
                            cute.arch.mbarrier_arrive(
                                barriers.iterator + ISSUED_OFF // 8 + ks
                            )
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            barriers.iterator + ks, 17408
                        )
                        self.fetch(
                            sm,
                            maps.iterator,
                            w13_scales,
                            barriers,
                            ks,
                            row,
                            2 * ks,
                            base + ks * 1024,
                            Int32(1024),
                        )
            if phase == 0:
                for i in cutlass.range(lane, self.experts, 32, unroll=1):
                    table[i] = Int32(2147483647)
                cute.arch.sync_warp()

    @cute.jit
    def first_burst_count(self):
        """FIRST_BURST: the first FC1 burst; remaining stages use the normal producer
        ring.
        1: three for all CTAs; 2: three for odd CTAs; 3: two for every fourth CTA.
        The same count is used by the early issuer and the producer's loaded mask.
        """
        cta = thread()[3]
        mode: cutlass.Constexpr = int(getattr(self, "first_burst", 0))
        count = Int32(min(self.stages, 14))
        if cutlass.const_expr(mode == 1):
            count = Int32(min(self.stages, 3))
        elif cutlass.const_expr(mode == 2):
            count = cutlass.select_(cta & 1 != 0, Int32(min(self.stages, 3)), count)
        elif cutlass.const_expr(mode == 3):
            count = cutlass.select_(cta & 3 == 0, Int32(min(self.stages, 2)), count)
        elif cutlass.const_expr(mode == 4):  # one stage early for all CTAs
            count = Int32(1)
        elif cutlass.const_expr(mode == 5):  # two stages early for all CTAs
            count = Int32(min(self.stages, 2))
        return count

    @cute.jit
    def early_after_route(
        self, sm, maps, w13_scales, experts, distinct: Int32, first_id=None, live=None
    ):
        """FASTFIRST=2 (warp 0): `stream_claimed`'s early requests of the CTA's first
        item (FC1 tile `cta`
        when the list has one), issued as soon as `route` has ranked the experts."""
        lane, cta = (thread()[2], thread()[3])
        if cutlass.const_expr(STAMP != 0):
            if lane == 0:
                _stamp(94, _clock64())
        if cta < self.tiles * distinct:
            if cutlass.const_expr(first_id is None):
                first = Int32(experts[cta // self.tiles])
            else:
                first = first_id
            r = cta % self.tiles
            row = first * self.w13_rows + r * 128
            base = Int64(first) * self.w13_scale_bytes + r * 14336
            barriers = view(sm.iterator, self.off_misc, Uint64, 2 * self.stages)
            burstpar: cutlass.Constexpr = (
                BURSTPAR > 0
                and self.fast_start(3)
                and int(getattr(self, "burst_gap", 0)) == 0
            )
            if cutlass.const_expr(burstpar):
                # BURSTPAR (EXPERTS-4 C1b): lane ks publishes and requests early stage ks (the same bmeta,
                # arrivals and TMA requests as lane 0's serial loop, issued in parallel; ~0.19 us per stage serial).
                bmeta = view(sm.iterator, self.off_meta, Int32, 4 * self.stages)
                if lane < self.first_burst_count():
                    bks = lane
                    bmeta[4 * bks], bmeta[4 * bks + 1] = (Int32(0), cta)
                    bmeta[4 * bks + 2], bmeta[4 * bks + 3] = (bks, Int32(0))
                    if cutlass.const_expr(self.pipe):
                        cute.arch.mbarrier_arrive(barriers.iterator + ISSUED_OFF // 8 + bks)
                    cute.arch.mbarrier_arrive_and_expect_tx(barriers.iterator + bks, 16384 + 1024)
                    bwork = (row, 2 * bks, base + bks * 1024, Int32(1024))
                    self.fetch(sm, maps.iterator, w13_scales, barriers, bks, *bwork)
                    if cutlass.const_expr(STAMP != 0):
                        _stamp(Int32(80) + Int32(bks))
            serial = Int32(0 if burstpar else 1)
            if (lane == 0) & (serial == 1):
                if cutlass.const_expr(self.fast_start(3)):
                    # FASTFIRST=3: each early stage is published whole (metadata with
                    # segment mask 0, which no
                    # real mask is: bit 13 is always set; the MMA warp derives the first
                    # item's mask itself),
                    # arrive/expect and request; `fc1_tile` then only advances past
                    # them.
                    metadata = view(sm.iterator, self.off_meta, Int32, 4 * self.stages)
                    burst = self.first_burst_count()
                    if cutlass.const_expr(live is not None):
                        # WARMBURST: the same loop body in both passes; pass 0 (live 0) issues nothing
                        sdst0 = shared_address(sm.iterator + self.off_sfa)
                        full0 = shared_address(barriers.iterator)
                        iss0 = shared_address(barriers.iterator + ISSUED_OFF // 8)
                        nb = burst
                        if live == 0:
                            nb = Int32(1)  # one dry iteration fetches the loop body
                        for ks in cutlass.range(nb, unroll=1):
                            if cutlass.const_expr(STAMP != 0):
                                if (ks == 0) & (live != 0):
                                    _stamp(95, _clock64())
                            metadata[4 * ks], metadata[4 * ks + 1] = (Int32(0), cta)
                            metadata[4 * ks + 2], metadata[4 * ks + 3] = (ks, Int32(0))
                            _burst_issue_if(
                                live,
                                iss0 + Uint32(8 * ks) if cutlass.const_expr(self.pipe) else Uint32(0),
                                full0 + Uint32(8 * ks),
                                Uint32(16384 + 1024),
                                shared_address(sm.iterator) + Uint32(ks * 32768),
                                Int64(maps.iterator.toint()),
                                row,
                                2 * ks,
                                sdst0 + Uint32(ks * 1024),
                                Int64(w13_scales.iterator.toint()) + base + Int64(ks * 1024),
                                Int32(1024),
                            )
                            if cutlass.const_expr(STAMP != 0):
                                if live != 0:
                                    _stamp(Int32(80) + Int32(ks))
                                    _stamp(Int32(97) + Int32(ks), _clock64())
                    else:
                        for ks in cutlass.range(burst, unroll=1):
                            if cutlass.const_expr(STAMP != 0):
                                if ks == 0:
                                    _stamp(95, _clock64())
                            metadata[4 * ks], metadata[4 * ks + 1] = (Int32(0), cta)
                            metadata[4 * ks + 2], metadata[4 * ks + 3] = (ks, Int32(0))
                            if cutlass.const_expr(STAMP != 0):
                                if ks == 0:
                                    _stamp(104, _clock64())  # metadata stored
                            if cutlass.const_expr(self.pipe):
                                cute.arch.mbarrier_arrive(
                                    barriers.iterator + ISSUED_OFF // 8 + ks
                                )
                            if cutlass.const_expr(STAMP != 0):
                                if ks == 0:
                                    _stamp(105, _clock64())  # ISSUED arrive
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                barriers.iterator + ks, 16384 + 1024
                            )
                            work = (row, 2 * ks, base + ks * 1024, Int32(1024))
                            if cutlass.const_expr(STAMP != 0):
                                if ks == 0:
                                    _stamp(96, _clock64())  # metadata + arrivals done, before the TMA
                            self.fetch(sm, maps.iterator, w13_scales, barriers, ks, *work)
                            if cutlass.const_expr(STAMP != 0):
                                _stamp(Int32(80) + Int32(ks))  # early first-item stage ks requested
                                _stamp(Int32(97) + Int32(ks), _clock64())  # 97 + ks: stage ks requested (clock)
                            # BURST_GAP (ns; 0 = off, the default): pace the first burst
                            # with one predicated
                            # nanosleep (BURST_MODE 0: after stage 0 only; 1: after every
                            # stage but the last; 2: after
                            # stage 1 only).
                            gap: cutlass.Constexpr = int(getattr(self, "burst_gap", 0))
                            if cutlass.const_expr(gap > 0):
                                bmode: cutlass.Constexpr = int(
                                    getattr(self, "burst_mode", 0)
                                )
                                last: cutlass.Constexpr = min(self.stages, 14) - 1
                                if cutlass.const_expr(bmode == 1):
                                    _sleep_if(Int32(ks) - Int32(last), gap)
                                else:
                                    _sleep_if_zero(
                                        Int32(ks) - Int32(1 if bmode == 2 else 0), gap
                                    )
                else:
                    for ks in cutlass.range_constexpr(min(self.stages, 14)):
                        work = (row, Int32(2 * ks), base + ks * 1024, Int32(1024))
                        self.fetch(
                            sm, maps.iterator, w13_scales, barriers, Int32(ks), *work
                        )

    @cute.jit
    def first_mask(self, sm, experts, distinct: Int32):
        """FASTFIRST=3 (MMA warp, before its first wait): the segment-close mask of the
        CTA's first item, if
        an FC1 tile -- `decode`'s, for the item `stream_claimed` no longer decodes;
        else 0."""
        cta = thread()[3]
        middle, t0, fc1, total, per = self.claim_plan(distinct)
        mask = Int32(0)
        if cta < fc1:
            _, mask, _ = self.decode(
                sm, cta, middle, t0, fc1, per, distinct, experts, Int32(8), None
            )
        return mask

    def dgrain_on(self):
        """CLAIM_DMIN: runtime FC2 claim grain from D (claimed q32 B8 single-job walker only)."""
        return (
            CLAIM_DMIN > 0
            and bool(self.claimed)
            and self.q32
            and not self.grouped
            and not self.paired
            and Q32PACK2 == 0
            and not int(getattr(self, "fc2_ready", 0))
        )

    @cute.jit
    def claim_grain(self, distinct: Int32):
        g = Int32(self.claimed)
        if cutlass.const_expr(self.dgrain_on()):
            if distinct >= Int32(CLAIM_DMIN):
                g = Int32(CLAIM_HI)
        return g

    @cute.jit
    def claim_plan(self, distinct: Int32):
        """(middle, FC1(A) tiles, FC1 tiles, items, FC2 items per unit) of the claimed
        work list; the groups are `partition`'s."""
        middle = distinct
        if distinct > 40:
            middle = (distinct * 50 + 99) // 100
        per = (self.jobs + self.claimed - 1) // self.claimed
        if cutlass.const_expr(self.dgrain_on()):
            g = self.claim_grain(distinct)
            per = (Int32(self.jobs) + g - 1) // g
        fc1 = self.tiles * distinct
        if cutlass.const_expr(
            self.split_items() and int(getattr(self, "split2", 0)) != 2
        ):
            # SPLIT2: the FC1 tiles past the grid's first items become two items each
            # (`decode`), so `fc1` is the
            # first FC2 item, as everywhere else (SPLIT2=2: the code without any split
            # item)
            split_at = self.grid if SPLIT_AT < 0 else SPLIT_AT
            if fc1 > split_at:
                fc1 = 2 * fc1 - split_at
        return middle, self.tiles * middle, fc1, fc1 + per * distinct, per

    def split_items(self):
        """SPLIT2 (claimed T8 walker only): each FC1 tile past the grid's first items is
        dealt as two items,
        split at the tile's last static cut (the static engine's K segment boundary): A
        = its earlier segments (summed
        in order, as the whole-tile walk does), B = its last segment. Each half stores
        its FP32 sum; the second to
        arrive adds the other's (A + B == B + A in IEEE FP32: the whole tile's last
        add) and stores the hidden."""
        return (
            bool(getattr(self, "split2", 0))
            and bool(self.claimed)
            and not self.grouped
            and bool(getattr(self, "walked", False))
        )

    @cute.jit
    def indexed_units(self, sm, ids, workspace, batch: Int32):
        """TP16, capacities 16 and 32. Sort by expert then token once per CTA.

        The prefix scan packs (number of pairs << 10) + number of units.
        Both components are <= 512. The persistent index packs a 9-bit pair
        start and the actual count (1..32), never sign-extending an Int16.
        The existing claimed prologue zeroes the masks before route entry.
        """
        tid, warp, lane, cta = thread()
        masks = view(sm.iterator, 0, Uint32, self.experts)
        totals = view(sm.iterator, 4 * self.experts, Int32, self.threads // 32)
        units = view(sm.iterator, self.at_units, Int16, self.claim_cap)
        index = view(sm.iterator, self.at_index, Int16, self.experts)
        pairs = view(sm.iterator, self.at_ids, Int16, self.capacity * 16)
        counts = view(sm.iterator, self.off_misc + 1140, Int32, 3)
        if tid == 0:
            counts[1] = view(workspace.iterator, self.ws_counter, Int32, 160)[cta]
            units[0] = Int16(0)  # The routeless preparation also decodes a dummy unit.
        if tid == 1:
            counts[2] = view(workspace.iterator, self.ws_calls, Int32, 160)[cta]
        mine = cute.make_rmem_tensor(2, Int32)
        for k in cutlass.range_constexpr(2):
            pair = tid + k * self.threads
            mine[k] = Int32(0)
            if pair < batch * 16:
                mine[k] = ids[pair]
                bit = Uint32(1) << (pair >> 4)
                cute.arch.atomic_or(masks.iterator + mine[k], bit, sem="relaxed", scope="cta")
        cute.arch.sync_threads()
        count = Int32(0)
        lens = cute.make_rmem_tensor(3, Int32)
        for j in cutlass.range_constexpr(3):
            e = tid * 3 + j
            lens[j] = Int32(0)
            if e < self.experts:
                lens[j] = Int32(cute.arch.popc(masks[e]))
            count += (lens[j] << 10) + ((lens[j] + 7) >> 3)
        total = count
        for s in cutlass.range_constexpr(5):
            other = cute.arch.shuffle_sync_up(total, 1 << s)
            if lane >= 1 << s:
                total += other
        if lane == 31:
            totals[warp] = total
        cute.arch.sync_threads()
        start = total - count
        for w in cutlass.range_constexpr(self.threads // 32 - 1):
            if warp > w:
                start += totals[w]
        if tid == self.threads - 1:
            counts[0] = (start + count) & 1023
        for j in cutlass.range_constexpr(3):
            e = tid * 3 + j
            if lens[j] > 0:
                n = (lens[j] + 7) >> 3
                index[e] = Int16((start >> 10) | (lens[j] << 9))
                for v in range(n):
                    units[(start & 1023) + v] = Int16(e | (v << 12))
                start += (lens[j] << 10) + n
        cute.arch.sync_threads()
        for k in cutlass.range_constexpr(2):
            pair = tid + k * self.threads
            if pair < batch * 16:
                e = mine[k]
                base = Int32(index[e]) & 511
                before = (Uint32(1) << (pair >> 4)) - Uint32(1)
                prior = Int32(cute.arch.popc(masks[e] & before))
                pairs[base + prior] = Int16(pair)
        cute.arch.sync_threads()

    @cute.jit
    def indexed_rows(self, sm, batch: Int32, word: Int32, rows):
        """Write the same eight ordered row numbers and -1 padding as unit_rows_wide."""
        lane = thread()[2]
        index = view(sm.iterator, self.at_index, Int16, self.experts)
        pairs = view(sm.iterator, self.at_ids, Int16, self.capacity * 16)
        if lane < 8:
            value = Int16(-1)
            if batch > 0:
                loc = Int32(index[word & 4095])
                row = lane + 8 * (word >> 12)
                if row < (loc >> 9):
                    value = pairs[(loc & 511) + row]
            rows[lane] = value
        cute.arch.sync_warp()

    @cute.jit
    def claimed_units(self, sm, ids, workspace, batch: Int32):
        """Grouped `claimed`: each expert's token count, then (in expert order) its
        ceil(n / 8) units into the unit map, and the misc scalars (units, call,
        grouped call), as `group` numbers them. Scratch at SMEM 0 (the weight ring
        is not in use yet): a byte per (expert, token), cleared before the
        dependency wait; each route sets its own byte (no shared atomics), each
        expert's count is the popcount of its 16 bytes."""
        if cutlass.const_expr(getattr(self, "pair_index", False)):
            self.indexed_units(sm, ids, workspace, batch)
        elif cutlass.const_expr(self.claim_wide):
            self.claimed_units_wide(sm, ids, workspace, batch)
        else:
            tid, warp, lane, cta = thread()
            marks = view(sm.iterator, 0, Uint8, 16 * self.experts)
            totals = view(sm.iterator, 16 * self.experts, Int32, self.threads // 32)
            units_map = view(sm.iterator, self.at_units, Int16, self.claim_cap)
            routes = view(sm.iterator, self.at_ids, Int32, 256)
            scalars = view(sm.iterator, self.off_misc + 1140, Int32, 3)
            mine = Int32(0)
            if tid < batch * 16:
                mine = ids[tid]
            if tid == 0:
                scalars[1] = view(workspace.iterator, self.ws_counter, Int32, 160)[cta]
            if tid == 1:
                scalars[2] = view(workspace.iterator, self.ws_calls, Int32, 160)[cta]
            if tid < batch * 16:
                routes[tid] = mine
                marks[mine * 16 + (tid >> 4)] = Uint8(1)
            cute.arch.sync_threads()
            span: cutlass.Constexpr = (self.experts + self.threads - 1) // self.threads
            units = cute.make_rmem_tensor(span, Int32)
            count = Int32(0)
            for j in cutlass.range_constexpr(span):
                units[j], e = (Int32(0), span * tid + j)
                if e < self.experts:
                    words = smem_words(sm.iterator + e * 16)
                    n = Int32(0)
                    for w in cutlass.range_constexpr(4):
                        n += Int32(cute.arch.popc(words[w]))
                    units[j] = (n + 7) >> 3
                count += units[j]
            total = count
            for shift in cutlass.range_constexpr(5):
                other = cute.arch.shuffle_sync_up(total, 1 << shift)
                if lane >= 1 << shift:
                    total += other
            if lane == 31:
                totals[warp] = total
            cute.arch.sync_threads()
            start = total - count
            for w in cutlass.range_constexpr(self.threads // 32 - 1):
                if warp > w:
                    start += totals[w]
            if tid == self.threads - 1:
                scalars[0] = start + count
            for j in cutlass.range_constexpr(span):
                e = span * tid + j
                if e < self.experts:
                    for v in range(units[j]):
                        units_map[start + v] = Int16(e | v << 12)
                start += units[j]
            cute.arch.sync_threads()

    @cute.jit
    def claimed_units_wide(self, sm, ids, workspace, batch: Int32):
        """`claimed_units` for capacity > 16: a byte per (expert, token) over
        `capacity` tokens, rounds of 384 pairs; each route is kept as Int16 expert |
        rank << 10 (rank: the expert's earlier tokens), so `unit_rows_wide` places
        a unit's pairs without a scan."""
        tid, warp, lane, cta = thread()
        cap: cutlass.Constexpr = self.capacity
        marks = view(sm.iterator, 0, Uint8, cap * self.experts)
        totals = view(sm.iterator, cap * self.experts, Int32, self.threads // 32)
        units_map = view(sm.iterator, self.at_units, Int16, self.claim_cap)
        routes = view(sm.iterator, self.at_ids, Int16, 16 * cap)
        scalars = view(sm.iterator, self.off_misc + 1140, Int32, 3)
        if tid == 0:
            scalars[1] = view(workspace.iterator, self.ws_counter, Int32, 160)[cta]
        if tid == 1:
            scalars[2] = view(workspace.iterator, self.ws_calls, Int32, 160)[cta]
        rounds: cutlass.Constexpr = (16 * cap + self.threads - 1) // self.threads
        mine = cute.make_rmem_tensor(rounds, Int32)
        for k in cutlass.range_constexpr(rounds):
            pair = tid + self.threads * k
            mine[k] = Int32(0)
            if pair < batch * 16:
                mine[k] = ids[pair]
                marks[mine[k] * cap + (pair >> 4)] = Uint8(1)
        cute.arch.sync_threads()
        for k in cutlass.range_constexpr(rounds):
            pair = tid + self.threads * k
            if pair < batch * 16:
                token, rank = (pair >> 4, Int32(0))
                for q in cutlass.range_constexpr(cap // 16):
                    if 16 * q < token:
                        words = smem_words(sm.iterator + mine[k] * cap + 16 * q)
                        for w in cutlass.range_constexpr(4):
                            below = token - (16 * q + 4 * w)
                            if below >= 4:
                                rank += Int32(cute.arch.popc(words[w]))
                            elif below > 0:
                                keep = (Uint32(1) << (8 * below)) - 1
                                rank += Int32(cute.arch.popc(words[w] & keep))
                routes[pair] = Int16(mine[k] | rank << 10)
        span: cutlass.Constexpr = (self.experts + self.threads - 1) // self.threads
        units = cute.make_rmem_tensor(span, Int32)
        count = Int32(0)
        for j in cutlass.range_constexpr(span):
            units[j], e = (Int32(0), span * tid + j)
            if e < self.experts:
                n = Int32(0)
                for q in cutlass.range_constexpr(cap // 16):
                    words = smem_words(sm.iterator + e * cap + 16 * q)
                    for w in cutlass.range_constexpr(4):
                        n += Int32(cute.arch.popc(words[w]))
                units[j] = (n + 7) >> 3
            count += units[j]
        total = count
        for shift in cutlass.range_constexpr(5):
            other = cute.arch.shuffle_sync_up(total, 1 << shift)
            if lane >= 1 << shift:
                total += other
        if lane == 31:
            totals[warp] = total
        cute.arch.sync_threads()
        start = total - count
        for w in cutlass.range_constexpr(self.threads // 32 - 1):
            if warp > w:
                start += totals[w]
        if tid == self.threads - 1:
            scalars[0] = start + count
        for j in cutlass.range_constexpr(span):
            e = span * tid + j
            if e < self.experts:
                for v in range(units[j]):
                    units_map[start + v] = Int16(e | v << 12)
            start += units[j]
        cute.arch.sync_threads()

    @cute.jit
    def unit_rows(self, sm, batch: Int32, word: Int32, rows):
        """Warp: the pair indices (token * 16 + slot) of unit `word` (expert | v << 12:
        the expert's tokens 8v..8v+7 in token order, as `group` fills units) into
        `rows` (8 x Int16, -1 padded), from the routes in SMEM. Lane l scans pairs
        8l..8l+7."""
        if cutlass.const_expr(getattr(self, "pair_index", False)):
            self.indexed_rows(sm, batch, word, rows)
        elif cutlass.const_expr(self.claim_wide):
            self.unit_rows_wide(sm, batch, word, rows)
        else:
            lane = thread()[2]
            expert, v = (word & 4095, word >> 12)
            first = lane * 8
            hits = Uint32(0)
            if first < batch * 16:
                for h in cutlass.range_constexpr(2):
                    routes = sm.iterator + self.at_ids + (first + 4 * h) * 4
                    words = smem_words(routes)
                    for i in cutlass.range_constexpr(4):
                        if Int32(words[i]) == expert:
                            hits |= Uint32(1) << (4 * h + i)
            count = Int32(cute.arch.popc(hits))
            total = count
            for shift in cutlass.range_constexpr(5):
                other = cute.arch.shuffle_sync_up(total, 1 << shift)
                if lane >= 1 << shift:
                    total += other
            if lane < 8:
                rows[lane] = Int16(-1)
            cute.arch.sync_warp()
            for i in cutlass.range_constexpr(8):
                if hits >> i & 1 != 0:
                    rank = total - count + Int32(cute.arch.popc(hits & (1 << i) - 1))
                    row = rank - 8 * v
                    if (row >= 0) & (row < 8):
                        rows[row] = Int16(first + i)
            cute.arch.sync_warp()

    @cute.jit
    def unit_rows_wide(self, sm, batch: Int32, word: Int32, rows):
        """`unit_rows` for capacity > 16: routes hold expert | rank << 10, so each
        lane places its own pairs (8 per 256-pair pass) at row rank - 8v."""
        lane = thread()[2]
        expert, v = (word & 4095, word >> 12)
        if lane < 8:
            rows[lane] = Int16(-1)
        cute.arch.sync_warp()
        for p in cutlass.range_constexpr((16 * self.capacity + 255) // 256):
            first = p * 256 + lane * 8
            if first < batch * 16:
                words = smem_words(sm.iterator + self.at_ids + first * 2)
                for i in cutlass.range_constexpr(8):
                    route = Int32(words[i // 2] >> (16 * (i % 2)) & Uint32(65535))
                    row = (route >> 10) - 8 * v
                    if ((route & 1023) == expert) & (row >= 0) & (row < 8):
                        rows[row] = Int16(first + i)
        cute.arch.sync_warp()

    # Claimed work queue (misc): two decoded items [2, 8] Int32 (item, unit word,
    # FC1 segment-close mask or FC2 first job, FC2 end job, FC1 unit rows [8] Int16),
    # full [2] and started barriers.
    CLAIM_QUEUE, CLAIM_BARS = 4224, 4288

    @cute.jit
    def decode(self, sm, item, middle, t0, fc1, per, distinct, experts, batch, rows):
        """(unit word, a, b) of claimed item `item`: FC1 tiles a = the 14-bit mask of
        stages that close a K segment (where the static split over `cut_grid` CTAs
        cuts the tile's group, `partition`) and grouped, the unit's rows into
        `rows` (warp); FC2 items (a, b) = their tile-pair (TP16: tile) jobs."""
        tiles = self.tiles
        word, a, b = (Int32(0), Int32(0), Int32(0))
        if item < fc1:
            tile = item
            split = Int32(0)
            if cutlass.const_expr(
                self.split_items() and int(getattr(self, "split2", 0)) != 2
            ):
                split_at = self.grid if SPLIT_AT < 0 else SPLIT_AT
                # the late tiles' count (fc1 = 2 tiles x distinct - grid)
                late = (fc1 - split_at) >> 1
                if item >= split_at:
                    split = Int32(1)
                    if cutlass.const_expr(int(getattr(self, "split2", 0)) == 3):
                        # SPLIT2=3: list 1 (q < late) deals the longer halves, list 2
                        # the shorter ones
                        tile = split_at + (item - split_at)
                        if tile >= split_at + late:
                            tile -= late
                    else:  # SPLIT2=1: half (q & 1) of tile grid + q // 2
                        tile = split_at + ((item - split_at) >> 1)
            word = Int32(experts[tile // tiles])
            local, count = (tile, middle)
            if tile >= t0:
                local, count = (tile - t0, distinct - middle)
            grid = self.cut_grid
            size = tiles * 14 * count
            first = 14 * local
            cut_index = ((first + 1) * grid + size - 1) // size  # first cut past it
            cut = size
            if cut_index < grid:
                cut = cut_index * size // grid
            mask = Int32(1 << 13)
            if cutlass.const_expr(getattr(self, "cut_walk", 0)):
                # Walk actual static split boundaries rather than testing all
                # 13 interior positions. Duplicate cuts merely OR the same bit;
                # cut == size terminates even on the last tile. The mask (and
                # thus the static engine's FP32 split sum order) is unchanged for every
                # size.
                while cut < first + 14:
                    mask |= Int32(1) << (cut - first - 1)
                    cut_index += 1
                    cut = size
                    if cut_index < grid:
                        cut = cut_index * size // grid
            else:
                for ks in cutlass.range(13, unroll=1):
                    if first + ks + 1 == cut:
                        mask |= Int32(1) << ks
                        while (cut == first + ks + 1) & (cut_index < grid):
                            cut_index += 1
                            cut = size
                            if cut_index < grid:
                                cut = cut_index * size // grid
            a = mask
            if cutlass.const_expr(
                self.split_items() and int(getattr(self, "split2", 0)) != 2
            ):
                if split != 0:
                    # b: 1 << 30 (a split item) | piece << 28 | half << 27 | hi << 20 |
                    # lo << 16 | tile. The tile's
                    # last interior close (bit m - 1) splits it at stage m: A = [0, m)
                    # with the closes below m, B =
                    # [m, 14) (one segment). No interior close: A is the whole tile (no
                    # exchange), B is empty.
                    second = Int32(item - split_at >= late)
                    if cutlass.const_expr(int(getattr(self, "split2", 0)) != 3):
                        second = (item - split_at) & 1
                    top = Int32(_bfind(Uint32(mask & 8191)))
                    m = Int32(14)
                    if top >= 0:
                        m = top + 1
                    piece = Int32(m < 14)
                    # list 1 deals A when m >= 7 (A is the longer half or a tie), else
                    # B; list 2 the other half
                    half = second
                    if cutlass.const_expr(int(getattr(self, "split2", 0)) == 3):
                        if m < 7:
                            half = 1 - second
                    lo, hi = (Int32(0), m)
                    a = mask & ((Int32(1) << m) - 1)
                    if m == 14:
                        a = mask
                    if half == 1:
                        lo, hi = (m, Int32(14))
                        a = mask & (Int32(16383) ^ ((Int32(1) << m) - 1))
                    # the owner (bit 26, completes the tile) is the half expected to end
                    # last: the longer one (dealt
                    # first), or on a tie the one dealt second
                    owner = 1 - second
                    if cutlass.const_expr(int(getattr(self, "split2", 0)) == 3):
                        if m == 7:
                            owner = second
                    else:  # tile order: the longer half, B on a tie
                        owner = Int32(half == 0)
                        if m <= 7:
                            owner = half
                    b = (
                        (Int32(1) << 30)
                        | (piece << 28)
                        | (half << 27)
                        | (owner << 26)
                        | (hi << 20)
                        | (lo << 16)
                        | tile
                    )
            if cutlass.const_expr(self.grouped):
                self.unit_rows(sm, batch, word, rows)
        else:
            q = item - fc1
            rank = q // per
            unit = rank
            if cutlass.const_expr(getattr(self, "fc2_ready", 0)):
                # FC2_READY: units in the order their FC1 completed
                unit = self.ready_unit(rank)
            word = Int32(experts[unit])
            a = (q - rank * per) * self.claimed
            b = a + self.claimed
            if cutlass.const_expr(self.dgrain_on()):
                g = self.claim_grain(distinct)
                a = (q - rank * per) * g
                b = a + g
            if b > self.jobs:
                b = Int32(self.jobs)
            if cutlass.const_expr(getattr(self, "fc2_ready", 0)):
                # the unit rides in b's high half (`stream_claimed` splits it)
                b = b | (unit << 16)
        return word, a, b

    # CLAIM_DEPTH=2: decoded-item full barriers [3] (misc 4320-4344), started counter
    # u32 at 4344
    CLAIM_BARS2 = 4320

    @cute.jit
    def arrive_started(self, pointer):
        """The producer started an item: arrive on the scheduler's mbarrier, or
        (CLAIM_DEPTH=2, where the producer
        may run up to two items ahead of the scheduler and a parity wait would then
        alias) count it in SMEM."""
        if cutlass.const_expr(
            int(getattr(self, "claim_depth", 1)) == 2 and not self.grouped
        ):
            _red_shared(shared_address(pointer))
        else:
            cute.arch.mbarrier_arrive(pointer)

    @cute.jit
    def claim_items2(self, sm, experts, workspace, batch: Int32, distinct: Int32):
        """CLAIM_DEPTH=2: `claim_items` with a three-entry queue: when the producer
        starts item j (an FC1 tile:
        reaches its CLAIM_FC1 stage), the scheduler claims until item j + 2 is decoded
        if item j is an FC2 item,
        else until j + 1. Item n (n >= 1) goes to entry (n - 1) % 3, full barrier (n -
        1) % 3, phase
        ((n - 1) // 3) & 1. Claims until one fails, as `claim_items` does (the grid's
        last claim re-arms the
        counter)."""
        lane, cta = (thread()[2], thread()[3])
        middle, t0, fc1, total, per = self.claim_plan(distinct)
        counter = workspace.iterator + self.ws_claim + 4
        queue = view(sm.iterator, self.off_misc + self.CLAIM_QUEUE, Int32, 24)
        bars = view(sm.iterator, self.off_misc + self.CLAIM_BARS2, Uint64, 4)
        # (grouped only; unused)
        rows = view(sm.iterator, self.off_misc + self.CLAIM_QUEUE + 16, Int16, 8)
        last = Int32(cta)
        kinds = Uint32(0)  # bit n: item n of this CTA is an FC2 item
        if cta >= fc1:
            kinds = Uint32(1)
        n, j, fail = (Int32(1), Int32(0), Int32(0))
        if cta >= total:
            fail = Int32(1)
        started = shared_address(bars.iterator + 3)
        while fail == 0:
            if lane == 0:  # the producer started item j (counter > j)
                wd_t21 = wdog.start()
                while Int32(_ld_shared_volatile(started)) <= j:
                    _sleep(20)
                    wdog.check(wd_t21, "moe.xtp16.started", src=j)
                wdog.passed("moe.xtp16.started")
            cute.arch.sync_warp()
            fc2_now = Int32(1)
            if j < 32:
                fc2_now = Int32((kinds >> j) & Uint32(1))
            target = j + 1 + fc2_now
            while (n <= target) & (fail == 0):
                value = shuffle(Int32(claim_if(counter, lane)), 0)
                if lane == 0:
                    if value == total - 2:
                        store_words(counter, (Uint32(4294967295),), scope="gpu")
                item = value + 1 + self.grid
                if cutlass.const_expr(bool(getattr(self, "endk", 0))):
                    if (lane == 0) & (item == total):
                        store_words(
                            workspace.iterator + self.ws_end, (Uint32(1),), scope="gpu"
                        )
                e = (n - 1) % 3
                word, a, b = (Int32(0), Int32(0), Int32(0))
                if item < total:
                    word, a, b = self.decode(
                        sm, item, middle, t0, fc1, per, distinct, experts, batch, rows
                    )
                    last = item
                    if (item >= fc1) & (n < 32):
                        kinds = kinds | (Uint32(1) << n)
                else:
                    fail = Int32(1)
                if lane == 0:
                    queue[e * 8], queue[e * 8 + 1] = (item, word)
                    queue[e * 8 + 2], queue[e * 8 + 3] = (a, b)
                    cute.arch.mbarrier_arrive(bars.iterator + e)
                cute.arch.sync_warp()
                n += 1
            j += 1
        return last

    @cute.jit
    def dealt(self, k, fc1, per, distinct):
        """`lag`: the k-th dealt item. The FC1 tiles of the first `lag` units, then for
        each unit u the FC1 tiles of unit u + lag and the FC2 items of unit u, then the
        FC2 items left: a unit's FC1 tiles always come before its FC2 items."""
        lag: cutlass.Constexpr = self.lag
        item, rest = (k, k - self.tiles * lag)
        if (rest >= 0) & (distinct > lag):
            block = self.tiles + per
            q, r = (rest // block, rest % block)
            if q >= distinct - lag:
                item = fc1 + rest - self.tiles * (distinct - lag)
            elif r < self.tiles:
                item = self.tiles * (lag + q) + r
            else:
                item = fc1 + q * per + r - self.tiles
        return item

    @cute.jit
    def claim_items(
        self,
        sm,
        experts,
        workspace,
        batch: Int32,
        distinct: Int32,
        pf=None,
        parity=None,
    ):
        """Scheduler warp of the claimed list: once the producer starts item j it
        claims item j + 1 (lookahead one, as a claim in flight), decodes it into
        queue entry j & 1 and signals full[j & 1]; an item past the list ends the
        producer. Every CTA with a first item claims until one claim fails: items
        claims in all, so the grid's last claim returns items - 2 and its CTA re-arms
        the counter (-1) for the next call (no CTA touches it again)."""
        lane, cta = (thread()[2], thread()[3])
        middle, t0, fc1, total, per = self.claim_plan(distinct)
        counter = workspace.iterator + self.ws_claim + 4
        # STAYCUT (with STAYFIN): CTAs on non-stay SMs stop claiming once the list is
        # within `staycut` items of
        # its end (a relaxed peek of the counter; they claim nothing past it), so their
        # SMs free up early for the
        # MoE tail; stay CTAs take the rest. Claims then vary in number: the counter is
        # per call parity, re-armed
        # by `rearm` (the other parity's), not by the grid's last claim.
        cut: cutlass.Constexpr = (
            int(getattr(self, "staycut", 0)) > 0
            and bool(getattr(self, "stayfin", 0))
            and parity is not None
        )
        stay = Int32(1)
        if cutlass.const_expr(cut):
            counter = workspace.iterator + self.ws_fin2 + 2048 + Int64(parity) * 128
            stay = view(workspace.iterator, self.ws_stay, Int32, 256)[Int32(_smid())]
        queue = view(sm.iterator, self.off_misc + self.CLAIM_QUEUE, Int32, 16)
        bars = view(sm.iterator, self.off_misc + self.CLAIM_BARS, Uint64, 3)
        j, item = (Int32(0), Int32(cta))
        stop = Int32(0)
        last = Int32(cta)  # the last item this CTA owns
        while item < total:
            if lane == 0:  # one poller; the warp parks at its barrier
                self.sync(bars.iterator + 2, j & 1)  # the producer started item j
            if cutlass.const_expr(STAMP != 0):  # TP32-A per-item split: 192+j claim starts
                if (lane == 0) & (j < 8):
                    _stamp(Int32(192) + j)
            cute.arch.sync_warp()
            if cutlass.const_expr(cut):
                # a non-stay CTA's claim that lands within `staycut` items of the end is
                # its last one
                value = Int32(total)  # past the list
                if stop == 0:
                    value = shuffle(Int32(claim_if(counter, lane)), 0)
                    if (stay == 0) & (
                        value + 1 + self.grid >= total - Int32(self.staycut)
                    ):
                        stop = Int32(1)
            else:
                if cutlass.const_expr(
                    int(getattr(self, "fc2_ready", 0)) == 2 and not self.grouped
                ):
                    # FC2_READY=2: FC2 units in the order their FC1 tiles reach the
                    # claim point (CLAIM_FC1's
                    # stage) rather than complete (=1). The tile in progress (item j) is
                    # counted before item j + 1
                    # is claimed: a decode blocked on the list never holds back a count.
                    rbase = (
                        workspace.iterator
                        + self.ws_ready
                        + Int64(self._ready_parity) * 2048
                    )
                    old = Int32(0)
                    if item < fc1:
                        old = Int32(claim_if(rbase + (item // self.tiles) * 4, lane))
                    value = shuffle(Int32(claim_if(counter, lane)), 0)
                    if lane == 0:
                        if (item < fc1) & (old == Int32(self.tiles - 2)):
                            index = Int32(claim(rbase + 512, 1)) + 1
                            store_words(
                                rbase + 1024 + index * 4,
                                (Uint32(item // self.tiles),),
                                scope="gpu",
                            )
                else:
                    value = shuffle(Int32(claim_if(counter, lane)), 0)
                if lane == 0:
                    if value == total - 2:
                        store_words(counter, (Uint32(4294967295),), scope="gpu")
            item = value + 1 + self.grid
            if cutlass.const_expr(self.lag > 0):
                if item < total:
                    item = self.dealt(item, fc1, per, distinct)
            if cutlass.const_expr(STAMP != 0):  # 200+j: claim returned
                if (lane == 0) & (j < 8):
                    _stamp(Int32(200) + j)
            if item < total:
                last = item
            if cutlass.const_expr(bool(getattr(self, "endk", 0))):
                # the first claim past the list: the end kernel may start
                if (lane == 0) & (item == total):
                    store_words(
                        workspace.iterator + self.ws_end, (Uint32(1),), scope="gpu"
                    )
            entry = (j & 1) * 8
            rows = view(
                sm.iterator, self.off_misc + self.CLAIM_QUEUE + entry * 4 + 16, Int16, 8
            )
            word, a, b = (Int32(0), Int32(0), Int32(0))
            if item < total:
                word, a, b = self.decode(
                    sm, item, middle, t0, fc1, per, distinct, experts, batch, rows
                )
            if lane == 0:
                queue[entry], queue[entry + 1] = (item, word)
                queue[entry + 2], queue[entry + 3] = (a, b)
                cute.arch.mbarrier_arrive(bars.iterator + (j & 1))
                if cutlass.const_expr(STAMP != 0):  # 208+j: item decoded and queued
                    if j < 8:
                        _stamp(Int32(208) + j)
            if cutlass.const_expr(pf is not None):
                # TAILPF: the grid's last `tail_pf` items, if FC2, are L2-prefetched
                # (boxes and
                # scale bytes) as soon as they are claimed, one item ahead of the
                # producer's TMA.
                if lane == 0:
                    if (item >= fc1) & (item < total) & (item + self.tail_pf >= total):
                        for jj in cutlass.range(a, b, unroll=1):
                            prefetch_map(
                                pf[0].iterator + 128, word * 3584 + jj * 128, Int32(0)
                            )
                            offset = (
                                Int64(word) * self.w2_scale_bytes
                                + jj * self.w2_tile_scale_bytes
                            )
                            prefetch_bytes(pf[1].iterator + offset, Int32(self.w2_tile_scale_bytes))
            cute.arch.sync_warp()
            j += 1
        return last

    @cute.jit
    def stream_claimed(
        self, sm, maps, w13_scales, w2_scales, experts, plan, ids, workspace,
        batch: Int32, distinct: Int32, table=None,
    ):  # fmt: skip
        """The `claimed` producer: grouped, the whole warp (lane 0 issues the weights,
        every lane cp.asyncs the FC1 stages' x slices); else lane 0 alone. CTA c's
        first item is c (decoded here), the next ones come decoded from the
        scheduler warp (`claim_items`)."""
        lane, cta = (thread()[2], thread()[3])
        if cutlass.const_expr(STAMP != 0):
            if lane == 0:
                _stamp(3)
        grouped: cutlass.Constexpr = self.grouped
        barriers = view(sm.iterator, self.off_misc, Uint64, 2 * self.stages)
        metadata = view(sm.iterator, self.off_meta, Int32, 4 * self.stages)
        ring = (sm, barriers, metadata, w2_scales)
        middle, t0, fc1, total, per = self.claim_plan(distinct)
        depth2: cutlass.Constexpr = (
            int(getattr(self, "claim_depth", 1)) == 2 and not grouped
        )
        queue = view(
            sm.iterator, self.off_misc + self.CLAIM_QUEUE, Int32, 24 if depth2 else 16
        )
        bars = view(sm.iterator, self.off_misc + self.CLAIM_BARS, Uint64, 3)
        # [full 0, 1, 2, started]: `started` stays at index 2 below via `sbar`
        if cutlass.const_expr(depth2):
            bars = view(sm.iterator, self.off_misc + self.CLAIM_BARS2, Uint64, 4)
        sbar = bars.iterator + (3 if depth2 else 2)
        # Item 0's rows go to entry 1 (item j's are in entry (j - 1) & 1); the
        # scheduler writes entry 1 once item 1 has started.
        own = view(sm.iterator, self.off_misc + self.CLAIM_QUEUE + 48, Int16, 8)
        item = Int32(cta)
        # Item 0 (an FC1 tile when the list has enough): its first ring stages' bytes
        # are requested before decoding it; their barriers expect them later.
        early = Int32(0)
        if item < fc1:
            first = Int32(experts[item // self.tiles])
            if cutlass.const_expr(grouped):
                first = first & 4095
            r = item % self.tiles
            row = first * self.w13_rows + r * 128
            base = Int64(first) * self.w13_scale_bytes + r * 14336
            # FASTFIRST: `fast_first` requested them
            # (EXPERTS-8 SPLIT_AT >= 0: the first item may be a K half; its stages are requested after `decode`)
            if cutlass.const_expr(not self.fast_start() and SPLIT_AT < 0):
                if lane == 0:
                    for ks in cutlass.range_constexpr(min(self.stages, 14)):
                        work = (row, Int32(2 * ks), base + ks * 1024, Int32(1024))
                        self.fetch(
                            sm, maps.iterator, w13_scales, barriers, Int32(ks), *work
                        )
            early = Int32(min(self.stages, 14))
            if cutlass.const_expr(self.fast_start(3)):
                early = self.first_burst_count()
        word, a, b = (Int32(0), Int32(0), Int32(0))
        if cutlass.const_expr(self.fast_start(3)):
            # published by `early_after_route`; its mask is the MMA warp's
            # (`first_mask`)
            if item < fc1:
                word = Int32(experts[item // self.tiles])
            elif item < total:
                word, a, b = self.decode(
                    sm, item, middle, t0, fc1, per, distinct, experts, batch, own
                )
        else:
            if item < total:
                word, a, b = self.decode(
                    sm, item, middle, t0, fc1, per, distinct, experts, batch, own
                )
            if cutlass.const_expr(SPLIT_AT >= 0 and not self.fast_start() and not grouped):
                # EXPERTS-8 SPLITALL: request the first item's first stages (a whole tile, or a K half lo..hi-1)
                if item < fc1:
                    s_tile, s_lo, s_hi = (item, Int32(0), Int32(14))
                    if (b >> 30) & 1 != 0:
                        s_tile = b & 65535
                        s_lo, s_hi = ((b >> 16) & 15, (b >> 20) & 15)
                    s_first = Int32(experts[s_tile // self.tiles])
                    s_r = s_tile % self.tiles
                    s_row = s_first * self.w13_rows + s_r * 128
                    s_base = Int64(s_first) * self.w13_scale_bytes + s_r * 14336
                    if lane == 0:
                        for s_j in cutlass.range_constexpr(min(self.stages, 14)):
                            if s_lo + s_j < s_hi:
                                s_ks = s_lo + s_j
                                work = (s_row, Int32(2) * s_ks, s_base + s_ks * 1024, Int32(1024))
                                self.fetch(
                                    sm, maps.iterator, w13_scales, barriers, Int32(s_j), *work
                                )
                    early = s_hi - s_lo
                    if early > min(self.stages, 14):
                        early = Int32(min(self.stages, 14))
        slot, phase, issued = (Int32(0), Int32(0), Int32(0))
        pushed, current, j = (Int32(0), Int32(-1), Int32(0))
        lateskip: cutlass.Constexpr = (
            getattr(self, "ahead_lateskip", 0) > 0 and not grouped
        )
        last = Int32(-1)
        while item < total:
            if cutlass.const_expr(lateskip):
                last = item
            sources = None
            if cutlass.const_expr(grouped):  # this lane's x rows of an FC1 tile
                entry = self.off_misc + self.CLAIM_QUEUE + ((j - 1) & 1) * 32 + 16
                rows = view(sm.iterator, entry, Int16, 8)
                sources = cute.make_rmem_tensor(5, Int32)
                for k in cutlass.range_constexpr(5):
                    row = 2 * k + lane // 16 if k < 4 else lane & 7
                    pair = Int32(rows[row])
                    if pair < 0:
                        pair = Int32(rows[0])
                    sources[k] = (pair >> 4) * (3584 if k < 4 else 448)
                cute.arch.sync_warp()
            # CLAIM_AT: 0 = the scheduler claims item j + 1 when the producer starts
            # item j (the default);
            # 1 = once item j's stages are all issued, so items are dealt later, in the
            # order producers actually
            # progress, with one item less in flight.
            claim_late: cutlass.Constexpr = (
                int(getattr(self, "claim_at", 0)) == 1 and not grouped
            )
            # CLAIM_FC1 = k: for an FC1 tile, claim item j + 1 once the tile's stage k
            # is issued
            # (not at its start), so the first wave's next items are dealt in the order
            # producers progress.
            claim_fc1: cutlass.Constexpr = (
                int(getattr(self, "claim_fc1", 0)) > 0
                and not grouped
                and not claim_late
            )
            claim_fc2: cutlass.Constexpr = (
                int(getattr(self, "claim_fc2", 0)) > 0 and claim_fc1 and not self.paired
            )
            if cutlass.const_expr(claim_fc1):
                # (CLAIM_FC2: `claimed_fc2` arrives after its first tile)
                if cutlass.const_expr(not claim_fc2):
                    if (lane == 0) & (item >= fc1):
                        self.arrive_started(sbar)  # started item j (FC2)
            elif cutlass.const_expr(not claim_late):
                if lane == 0:
                    self.arrive_started(sbar)  # started item j
            if item < fc1:
                if cutlass.const_expr(self.split_items()):
                    slot, phase, issued = self.fc1_half(
                        ring, (slot, phase, issued), maps, w13_scales, item, word, a, early,
                        sbar if claim_fc1 else None, b,
                    )  # fmt: skip
                else:
                    slot, phase, issued = self.fc1_tile(
                        ring, (slot, phase, issued), maps, w13_scales, plan, item,
                        word & 4095 if grouped else word, a, sources, early,
                        sbar if claim_fc1 else None,
                    )  # fmt: skip
                early = Int32(0)
            else:
                fc2_unit, fc2_hi = ((item - fc1) // per, b)
                if cutlass.const_expr(getattr(self, "fc2_ready", 0)):
                    fc2_unit, fc2_hi = (b >> 16, b & Int32(65535))
                slot, phase, issued, pushed, current = self.claimed_fc2(
                    ring, (slot, phase, issued, pushed, current), maps, w2_scales,
                    word, fc2_unit, a, fc2_hi, sbar if claim_fc2 else None,
                )  # fmt: skip
            if cutlass.const_expr(claim_late):
                if lane == 0:
                    self.arrive_started(sbar)  # issued item j
            if lane == 0:
                if cutlass.const_expr(depth2):
                    # item j + 1, decoded
                    self.sync(bars.iterator + j % 3, (j // 3) & 1)
                else:
                    # item j + 1, decoded
                    self.sync(bars.iterator + (j & 1), j >> 1 & 1)
                if cutlass.const_expr(STAMP != 0):  # 216+j: the producer has item j + 1
                    if j < 8:
                        _stamp(Int32(216) + j)
            if cutlass.const_expr(grouped):  # (else lane 0 runs alone)
                cute.arch.sync_warp()
            entry = (j & 1) * 8
            if cutlass.const_expr(depth2):
                entry = (j % 3) * 8
            item, word = (queue[entry], queue[entry + 1])
            a, b = (queue[entry + 2], queue[entry + 3])
            j += 1
        if cutlass.const_expr(STAMP != 0):
            if lane == 0:
                _stamp(4)
                _stamp(5, j)
        if lane == 0:
            self.push_unit(sm, pushed, Int32(-1))
            self.end_ring(barriers, metadata, slot, phase, issued)
            if cutlass.const_expr(table is not None):
                self.prefetch_next(table)
        if cutlass.const_expr(STAMP != 0):
            if lane == 0:
                _stamp(7)
        if cutlass.const_expr(lateskip):
            # AHEAD_LATESKIP: 1 if this producer's last item is among the list's final
            # `ahead_lateskip`
            # items (a late finisher: its CTA skips its share of the ahead prefetch),
            # else 0.
            late = Int32(0)
            if last >= total - Int32(self.ahead_lateskip):
                late = Int32(1)
            return late
        return None

    @cute.jit
    def claimed_fc2(
        self, ring, state, maps, w2_scales, word, unit, lo, hi, claim_bar=None
    ):
        """Claimed FC2 item: jobs lo..hi-1 (TP8 tile pairs, TP16 tiles) of `unit`,
        issued by lane 0 (grouped: the warp then takes its ring)."""
        sm = ring[0]
        lane = thread()[2]
        slot, phase, issued, pushed, current = state
        expert = word
        if cutlass.const_expr(self.grouped):
            expert = word & 4095
        if lane == 0:
            if unit != current:
                pushed = self.push_unit(sm, pushed, unit)
                current = unit
            if cutlass.const_expr(self.q32 and Q32PACK2 != 0 and not self.paired):
                npair: cutlass.Constexpr = 1 if Q32PACK2 == 3 else 2
                for jp in cutlass.range((hi - lo + npair - 1) // npair, unroll=1):  # EXPBUILD2 PACK2: tiles j, j + 1 in one slot
                    j = lo + npair * jp
                    n2: cutlass.Constexpr = npair - 1
                    offset = Int64(expert) * self.w2_scale_bytes
                    offset += j * self.w2_tile_scale_bytes
                    meta = (Int32(1), unit, j, Int32(0))
                    slot, phase, issued = self.issue_pack2(
                        ring, slot, phase, issued, meta, maps.iterator + 128, w2_scales,
                        expert * 3584 + j * 128, offset, n2,
                    )  # fmt: skip
                    if cutlass.const_expr(claim_bar is not None):
                        if jp == 0:
                            self.arrive_started(claim_bar)
            for j in cutlass.range(lo, hi if not (self.q32 and Q32PACK2 != 0 and not self.paired) else lo, unroll=1):
                if cutlass.const_expr(self.paired):
                    job = (maps.iterator, expert, unit, 2 * j)
                    slot, phase, issued = self.fc2_pair(ring, slot, phase, issued, *job)
                else:
                    row = expert * 3584 + j * 128
                    offset = Int64(expert) * self.w2_scale_bytes
                    offset += j * self.w2_tile_scale_bytes
                    tma = (maps.iterator + 128, w2_scales, row, Int32(0), offset)
                    tma += (Int32(self.w2_tile_scale_bytes),)
                    meta = (Int32(1), unit, j, Int32(0))
                    if cutlass.const_expr(self.dgrain_on()):
                        meta = (Int32(1), unit, j, hi)  # CLAIM_DMIN: the item's end tile rides in word 3
                    slot, phase, issued = self.issue(
                        ring, slot, phase, issued, meta, tma, True
                    )
                    if cutlass.const_expr(claim_bar is not None):
                        # CLAIM_FC2: claim the next item once this item's first tile is
                        # issued
                        if j == lo:
                            self.arrive_started(claim_bar)
        if cutlass.const_expr(self.grouped):  # the warp follows lane 0's ring
            slot, phase = (shuffle(slot, 0), shuffle(phase, 0))
            issued, pushed = (shuffle(issued, 0), shuffle(pushed, 0))
            current = shuffle(current, 0)
        return slot, phase, issued, pushed, current

    @cute.jit
    def fc1_tile(
        self, ring, state, maps, w13_scales, plan, item, expert, closes, sources=None,
        early=None, claim_bar=None,
    ):  # fmt: skip
        """FC1 tile `item` (unit item // tiles, row tile item % tiles) whole: 14
        stages; `closes` marks the stages that close a K segment (`decode`). Stage
        flags: bit 0 opens a segment, bit 1 closes it, bit 2 the tile's first
        segment, bit 3 its last stage. `sources`: grouped, the warp gathers each
        stage's x slice. `early`: its first `early` stages' bytes were requested
        already (the CTA's first item)."""
        slot, phase, issued = state
        r = item % self.tiles
        row = expert * self.w13_rows + r * 128
        base = Int64(expert) * self.w13_scale_bytes + r * 14336
        if cutlass.const_expr(TILEPF > 0):
            for ks in cutlass.range_constexpr(TILEPF, 14):
                self.pf13(maps.iterator, row, Int32(2 * ks))
        for ks in cutlass.range(14, unroll=1):
            flags = closes  # the walker (`consume_claimed`) reads the tile's mask
            if cutlass.const_expr(not self.walked):  # `consume` reads stage flags
                before = closes & ((Int32(1) << ks) - 1)
                close = closes >> ks & 1
                opens = Int32(ks == 0) | ((closes << 1) >> ks & 1)
                flags = opens | close << 1 | Int32(before == 0) << 2
                flags |= Int32(ks == 13) << 3
            tma = (maps.iterator, w13_scales, row, 2 * ks, base + ks * 1024)
            tma += (Int32(1024),)
            meta = (Int32(0), item, ks, flags)
            loaded = ks < early
            if cutlass.const_expr(sources is not None):
                slot, phase, issued = self.issue_x(
                    ring, slot, phase, issued, meta, tma, plan, sources, ks, loaded
                )
            else:
                slot, phase, issued = self.issue(
                    ring, slot, phase, issued, meta, tma, False, None, loaded
                )
            if cutlass.const_expr(claim_bar is not None):
                # CLAIM_FC1 = k: the scheduler claims the next item once this tile's
                # stage k is issued
                if ks == int(getattr(self, "claim_fc1", 0)):
                    self.arrive_started(claim_bar)
        return slot, phase, issued

    @cute.jit
    def fc1_half(
        self,
        ring,
        state,
        maps,
        w13_scales,
        item,
        expert,
        closes,
        early,
        claim_bar,
        split,
    ):
        """SPLIT2 producer (lane 0, walked): FC1 item `item` with `decode`'s word
        `split`: 0 = the whole tile `item`;
        else stages lo..hi-1 of its tile (none: an empty half). Every stage's metadata
        is (0, tile, ks, closes |
        piece << 14 | half << 15 | hi << 16): the walker reads the item's first slot.
        The scheduler claims the
        next item once stage max(lo, hi - (14 - CLAIM_FC1)) is issued (a whole tile:
        CLAIM_FC1), or at once for an
        empty half."""
        slot, phase, issued = state
        tile, lo, hi = (item, Int32(0), Int32(14))
        if split != 0:
            tile = split & 65535
            lo, hi = ((split >> 16) & 15, (split >> 20) & 15)
        tag = (
            closes
            | ((split >> 28) & 1) << 14
            | ((split >> 27) & 1) << 15
            | hi << 16
            | ((split >> 26) & 1) << 20
        )
        # a whole tile: its bare mask (the walker's `walk_tile`)
        if (split >> 28) & 1 == 0:
            tag = closes
        at = hi - (14 - int(getattr(self, "claim_fc1", 0)))
        if at < lo:
            at = lo
        r = tile % self.tiles
        row = expert * self.w13_rows + r * 128
        base = Int64(expert) * self.w13_scale_bytes + r * 14336
        for ks in cutlass.range(lo, hi, unroll=1):
            tma = (maps.iterator, w13_scales, row, 2 * ks, base + ks * 1024)
            tma += (Int32(1024),)
            meta = (Int32(0), tile, ks, tag)
            loaded = ks < early
            if cutlass.const_expr(SPLIT_AT >= 0):
                loaded = ks - lo < early  # EXPERTS-8: a first K half's stages lo.. were requested from slot 0
            slot, phase, issued = self.issue(
                ring, slot, phase, issued, meta, tma, False, None, loaded
            )
            if cutlass.const_expr(claim_bar is not None):
                if ks == at:
                    self.arrive_started(claim_bar)
        if cutlass.const_expr(claim_bar is not None):
            if lo == hi:  # an empty half: nothing to issue, claim the next item now
                self.arrive_started(claim_bar)
        return slot, phase, issued

    @cute.jit
    def issue_x(self, ring, slot, phase, issued, meta, tma, plan, sources, ks, loaded):
        """One grouped FC1 stage from the whole producer warp: lane 0 publishes the
        metadata and issues the weight box and scales, every lane cp.asyncs its share
        of the stage's 8-row x slice and scale rows (as `gather_x`) and arrives once
        (full: 32 + 1 arrivals and the TMA bytes)."""
        sm, barriers, metadata = ring[:3]
        desc, scales, row, chunk, offset, size = tma
        lane = thread()[2]
        if issued >= self.stages:
            if lane == 0:  # one poller; the warp parks at its barrier
                self.sync(barriers.iterator + self.stages + slot, phase ^ 1)
            cute.arch.sync_warp()
        full = barriers.iterator + slot
        if lane == 0:
            for i in cutlass.range_constexpr(4):
                metadata[4 * slot + i] = meta[i]
            cute.arch.mbarrier_arrive_and_expect_tx(full, 16384 + size)
            if not loaded:
                self.fetch(sm, desc, scales, barriers, slot, row, chunk, offset, size)
        part, half = (lane & 15, lane // 16)
        for j in cutlass.range_constexpr(4):
            dst = self.off_x + swizzled(part, 2 * j + half) + slot * 2048
            src = sources[j] + ks * 256 + part * 16
            copy_g2s(sm.iterator + dst, plan.iterator + src)
        if lane < 16:
            dst = self.off_xsf + lane // 8 * 128 + (lane & 7) * 16 + slot * 256
            src = self.plan_xsf + sources[4] + (2 * ks + lane // 8) * 16
            copy_g2s(sm.iterator + dst, plan.iterator + src)
        cute.arch.cp_async_mbarrier_arrive_noinc(full)
        slot += 1
        if slot == self.stages:
            slot, phase = (Int32(0), phase ^ 1)
        return slot, phase, issued + 1

    @cute.jit
    def fc2_pair(self, ring, slot, phase, issued, maps, expert, unit, tile):
        """The three 16 KB stages of FC2 tiles `tile` and `tile + 1`: chunks 0-1 of
        each (1 KB scales), then chunk 2 of both (map 5, two 512 B scale runs)."""
        w2, scales, step = (maps + 128, ring[3], self.w2_tile_scale_bytes)
        row = expert * 3584 + tile * 128
        offset = Int64(expert) * self.w2_scale_bytes + tile * step
        for t in cutlass.range_constexpr(2):
            tma = (w2, scales, row + 128 * t, Int32(0), offset + t * step, Int32(1024))
            meta = (Int32(1), unit, tile + t, Int32(0))
            slot, phase, issued = self.issue(ring, slot, phase, issued, meta, tma, True)
        tma = (maps + 640, scales, row, Int32(2), offset + 1024, Int32(512))
        meta = (Int32(3), unit, tile, Int32(0))
        more = offset + step + 1024
        return self.issue(ring, slot, phase, issued, meta, tma, True, more)

    @cute.jit
    def issue(
        self, ring, slot, phase, issued, meta, tma, fc2: cutlass.Constexpr, more=None,
        loaded=None,
    ):  # fmt: skip
        """One grouped stage: wait for its slot, publish the metadata, expect and issue
        the weight box and scales (FC2: standing in for the gather warp's 32
        arrivals); returns the advanced (slot, phase, issued). `loaded` (claimed):
        the box and scales were already requested (`stream_claimed`)."""
        sm, barriers, metadata = ring[:3]
        desc, scales, row, chunk, offset, size = tma
        if cutlass.const_expr(STAMP != 0 and self.cf1 > 0):
            if issued == 0:
                _stamp(3)  # CF1: producer's first stage reached `issue`
        if cutlass.const_expr(self.overlay):
            if phase >> (slot + 8) & 1:
                self.sync(
                    barriers.iterator + self.stages + slot, (phase >> slot & 1) ^ 1
                )
            elif slot == 5:
                ready = view(sm.iterator, self.off_misc + self.bar_xfree, Uint64, 1)
                self.sync(ready.iterator, 0)
            phase ^= Int32(1) << slot
            phase |= Int32(1) << (slot + 8)
        elif issued >= self.stages:
            empty = barriers.iterator + self.stages + slot
            if cutlass.const_expr(STAMP != 0 and self.cf1 == 0):
                if issued < self.stages + 5:
                    _stamp(Int32(114) - Int32(self.stages) + issued, _clock64())  # 114+j: producer at stage 5+j's empty wait
            self.sync(empty, phase ^ 1)
            if cutlass.const_expr(STAMP != 0 and self.cf1 == 0):
                if issued < self.stages + 5:
                    _stamp(Int32(119) - Int32(self.stages) + issued, _clock64())  # 119+j: its slot freed
        full = barriers.iterator + slot
        box_tx: cutlass.Constexpr = 8192 if (fc2 and self.q32 and (Q32BOX1 or Q32PACK2)) else 16384
        total = box_tx + size if more is None else box_tx + 2 * size
        if cutlass.const_expr(loaded is not None and self.fast_start(3)):
            # FASTFIRST=3: loaded stages were published whole by `early_after_route`
            if not loaded:
                for i in cutlass.range_constexpr(4):
                    metadata[4 * slot + i] = meta[i]
                if cutlass.const_expr(self.pipe):
                    cute.arch.mbarrier_arrive(
                        barriers.iterator + ISSUED_OFF // 8 + slot
                    )
                cute.arch.mbarrier_arrive_and_expect_tx(full, total)
                self.fetch(sm, desc, scales, barriers, slot, row, chunk, offset, size)
        else:
            for i in cutlass.range_constexpr(4):
                metadata[4 * slot + i] = meta[i]
            if cutlass.const_expr(self.pipe):
                cute.arch.mbarrier_arrive(barriers.iterator + ISSUED_OFF // 8 + slot)
            cute.arch.mbarrier_arrive_and_expect_tx(full, total)
        if cutlass.const_expr(loaded is not None and self.fast_start(3)):
            pass
        elif cutlass.const_expr(loaded is not None):
            if not loaded:
                self.fetch(sm, desc, scales, barriers, slot, row, chunk, offset, size)
        else:
            self.fetch(sm, desc, scales, barriers, slot, row, chunk, offset, size, more)
        if cutlass.const_expr(fc2 and self.grouped):
            cute.arch.mbarrier_arrive(full, arrive_count=32)
        if cutlass.const_expr(STAMP != 0 and self.cf1 > 0):
            if issued == 0:
                _stamp(5)  # CF1: first stage's TMA + scale copy issued
        slot += 1
        if cutlass.const_expr(self.overlay):
            if slot == (self.stages if fc2 else 5):
                slot = Int32(0)
        elif slot == self.stages:
            slot, phase = (Int32(0), phase ^ 1)
        return slot, phase, issued + 1

    @cute.jit
    def issue_pack2(self, ring, slot, phase, issued, meta, desc, scales, row, offset, n2: cutlass.Constexpr):
        """EXPBUILD2 PACK2: one 32 KB slot holding q32 FC2 tile `row` (one-chunk box at +0, scales at +0) and, if `n2`,
        tile `row` + 128 (box at +16 KB, scales at +512); `issue`'s wait / metadata / expect order."""
        sm, barriers, metadata = ring[:3]
        if issued >= self.stages:
            self.sync(barriers.iterator + self.stages + slot, phase ^ 1)
        full = barriers.iterator + slot
        for i in cutlass.range_constexpr(4):
            metadata[4 * slot + i] = meta[i]
        if cutlass.const_expr(self.pipe):  # ITEM_META: the walker acquires metadata through issued[slot]
            cute.arch.mbarrier_arrive(barriers.iterator + ISSUED_OFF // 8 + slot)
        tile_tx = 8192 + self.w2_tile_scale_bytes
        two_tma: cutlass.Constexpr = n2 != 0 and not (PK2DBG & 16)
        sc_bytes: cutlass.Constexpr = self.w2_tile_scale_bytes * (1 if PK2DBG & 8 else 1 + n2)
        cute.arch.mbarrier_arrive_and_expect_tx(full, 8192 * (2 if two_tma else 1) + sc_bytes)
        base = sm.iterator + slot * 32768
        load_tma3(base, desc, full, row, Int32(0))
        if cutlass.const_expr(two_tma):
            load_tma3(base + 16384, desc, full, row + (0 if PK2DBG & 1 else 128), Int32(0))
        dst = sm.iterator + self.off_sfa + slot * 1024
        copy_evict(dst, scales.iterator + offset, Int32(sc_bytes), full)
        slot += 1
        if slot == self.stages:
            slot, phase = (Int32(0), phase ^ 1)
        return slot, phase, issued + 1

    @cute.jit
    def ownership(self, index: cutlass.Constexpr[int], batch):
        xtid = thread()[0] - 64
        if cutlass.const_expr(self.dense):
            block = xtid + 320 * index
            q = block // 8
            stage = q // batch
            token = q - stage * batch
            kblock = block & 7
            valid = block < 112 * batch
        else:
            stage = 5 * index + xtid // 64
            token = (xtid & 63) // 8
            kblock = xtid & 7
            valid = (stage < 14) & (token < batch)
        return (stage, token, kblock, valid)

    @cute.jit
    def load_x(
        self, x, raw, batch, lo: cutlass.Constexpr = 0, hi: cutlass.Constexpr = -1
    ):
        """Warps 2..11 preload their 32-BF16 x blocks (rounds lo..hi-1) before the
        dependent launch."""
        if cutlass.const_expr(lo == 0):
            raw.fill(0)
        last: cutlass.Constexpr = self.rounds if hi < 0 else hi
        for index in cutlass.range_constexpr(lo, last):
            stage, token, kblock, valid = self.ownership(index, batch)
            if valid:
                source = x.iterator + token * 3584 + stage * 256 + kblock * 32
                for fragment in cutlass.range_constexpr(4):
                    words = load_words(
                        source + fragment * 8, count=4, cache_policy="", mutable=True
                    )
                    for j in cutlass.range_constexpr(4):
                        raw[index, fragment, j] = words[j]

    @cute.jit
    def quantize_x(
        self,
        sm,
        raw,
        barriers,
        batch,
        lo: cutlass.Constexpr = 0,
        hi: cutlass.Constexpr = -1,
    ):
        """Each thread quantizes its block (two uint4 fragments, one scale byte) and
        arrives once at xready[stage]: eight arrivals per active token, no DSMEM."""
        for index in cutlass.range_constexpr(lo, self.rounds if hi < 0 else hi):
            stage, token, kblock, valid = self.ownership(index, batch)
            if valid:
                packed, scale = mx_block([raw[index, i // 4, i % 4] for i in range(16)])
                for half, words in enumerate((packed[:4], packed[4:])):
                    offset = swizzled(16 * stage + 2 * kblock + half, token, self.off_x)
                    store_shared_words(sm.iterator + offset, words)
                kb = 8 * stage + kblock
                sm[self.off_xsf + kb // 4 * 128 + token * 16 + kb % 4] = Uint8(scale)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.mbarrier_arrive(barriers + stage)

    @cute.jit
    def quantize_x_loop(self, sm, x, raw, barriers, batch, first: cutlass.Constexpr):
        """X_ROLL: reuse one quantizer across rounds without dynamically indexing
        registers.

        Modes 1/2 retain round zero's loads before the role dispatch; mode 3
        loads it here too. Every round retains STARTPATH=512's scale calculation,
        stores, proxy fence and xready arrival. Experimental; default off.
        """
        words = cute.make_rmem_tensor(16, Uint32)
        if cutlass.const_expr(first == 0 and int(self.x_roll) == 2):
            for j in cutlass.range_constexpr(16):
                words[j] = raw[0, j // 4, j % 4]
        xtid = thread()[0] - 64
        for index in cutlass.range(first, self.rounds, unroll=1):
            if cutlass.const_expr(self.dense):
                block = xtid + 320 * index
                q = block // 8
                stage = q // batch
                token = q - stage * batch
                kblock = block & 7
                valid = block < 112 * batch
            else:
                stage = 5 * index + xtid // 64
                token = (xtid & 63) // 8
                kblock = xtid & 7
                valid = (stage < 14) & (token < batch)
            if valid:
                if (index > 0) | (int(self.x_roll) == 3):
                    source = x.iterator + token * 3584 + stage * 256 + kblock * 32
                    for fragment in cutlass.range_constexpr(4):
                        loaded = load_words(
                            source + fragment * 8,
                            count=4,
                            cache_policy="",
                            mutable=True,
                        )
                        for j in cutlass.range_constexpr(4):
                            words[4 * fragment + j] = loaded[j]
                packed, scale = mx_block([words[j] for j in range(16)])
                for half, values in enumerate((packed[:4], packed[4:])):
                    offset = swizzled(16 * stage + 2 * kblock + half, token, self.off_x)
                    store_shared_words(sm.iterator + offset, values)
                kb = 8 * stage + kblock
                sm[self.off_xsf + kb // 4 * 128 + token * 16 + kb % 4] = Uint8(scale)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.mbarrier_arrive(barriers + stage)

    @cute.jit
    def acquire(self, empty, acc: Int32, uses: Int32):
        if uses >= 16:
            self.sync(empty.iterator + acc, uses // 16 - 1 & 1, True)

    @cute.jit
    def signal(self, metadata, full, acc, values, arrivals: cutlass.Constexpr = 1):
        if thread()[2] == 0:
            for i in cutlass.range_constexpr(4):
                metadata[4 * acc + i] = values[i]
            for _ in cutlass.range_constexpr(arrivals):
                cute.arch.mbarrier_arrive(full.iterator + acc)

    @cute.jit
    def convert(self, sm, tmem):
        """ATMEM converter warps 12-15 (warp 12 + q owns TMEM lanes / weight rows 32 q
        ..): walk the ring as the
        MMA warp does; for each FC1/FC2 stage unpack this warp's rows of the 16U4 slot
        image into TMEM A buffer
        `count % 2` (K32 step k at columns 384 + 64 b + 8 k; FC2 steps 4-5 come from
        chunk 1's units 4-7), then
        arrive on a_ready[b]. Buffer b is rewritten only after afree[b] (the MMAs of
        stage count - 2)."""
        _, warp, lane, _ = thread()
        q = warp - 12
        row = q * 32 + lane
        stages = self.stages
        full = view(sm.iterator, self.off_misc + self.bar_full, Uint64, stages)
        meta = view(sm.iterator, self.off_meta, Int32, 4 * stages)
        nb: cutlass.Constexpr = ATMEM_BUFS
        abars = view(sm.iterator, self.off_misc + ATMEM_BAR, Uint64, 2 * nb)
        rsw = row % 8
        rbase = shared_address(sm.iterator) + (row // 8) * 1024 + rsw * 128
        lanes = Uint32(q * 32) << 16
        count, ended = (Int32(0), False)
        while not ended:
            slot = count % stages
            self.sync(full.iterator + slot, count // stages & 1)
            kind = meta[4 * slot]
            if kind == 2:
                ended = True
            else:
                b = count % nb
                if count >= nb:
                    self.sync(abars.iterator + nb + b, (count // nb - 1) & 1, True)
                base = rbase + slot * 32768
                column = tmem + lanes + atmem_column(b)
                for half in cutlass.range_constexpr(2):
                    words = cute.make_rmem_tensor(32, Uint32)
                    for kk in cutlass.range_constexpr(4):
                        for uu in cutlass.range_constexpr(2):
                            # FC1: chunk `half`, unit 2 kk + uu; FC2 half 1: chunk 1,
                            # units 4 + 2 kk + uu (kk < 2).
                            u = 2 * kk + uu
                            address = base + half * 16384 + Uint32((u ^ rsw) * 16)
                            if cutlass.const_expr(half == 1 and kk < 2):
                                if kind == 1:
                                    address = (
                                        base + 16384 + Uint32(((u + 4) ^ rsw) * 16)
                                    )
                            w = _unpack16u4(address)
                            for i in cutlass.range_constexpr(4):
                                words[8 * kk + 4 * uu + i] = w[i]
                    _tmem_st32(column + 32 * half, *[words[i] for i in range(32)])
                _tmem_wait_st()
                fence_tmem(before=True)
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(abars.iterator + b)
                count += 1

    @cute.jit
    def consume(self, sm, tmem):
        lane = thread()[2]
        stages = self.stages
        bars: tuple = (self.bar_full, self.bar_empty, self.bar_accfull)
        bars += (self.bar_accempty, self.bar_hfull, self.bar_hempty, self.bar_xready)
        full, empty, accfull, accempty, hfull, hempty, xready = (
            view(sm.iterator, self.off_misc + o, Uint64, n)
            for o, n in zip(bars, (stages, stages, 16, 16, self.hbuf, self.hbuf, 14))
        )
        meta = view(sm.iterator, self.off_meta, Int32, 4 * stages)
        accmeta = view(sm.iterator, self.off_misc + 600, Int32, 64)
        offsets = (0, self.off_sfa, self.off_x, self.off_xsf, self.off_h, self.off_hsf)
        a0, asf0, x0, xsf0, h0, hsf0 = (
            smem_desc(sm.iterator + o, i % 2 == 0) for i, o in enumerate(offsets)
        )
        abars = None
        if cutlass.const_expr(self.atmem):
            abars = view(sm.iterator, self.off_misc + ATMEM_BAR, Uint64, 2 * ATMEM_BUFS)
        xmask, ended = (Uint32(0), False)
        slot, uses, acc, count = (Int32(0), Int32(0), Int32(0), Int32(0))
        ring_phase = Int32(0)
        ring_size = Int32(5)
        current, ordinal, hbuffer = (Int32(-1), Int32(-1), Int32(0))
        while not ended:
            if cutlass.const_expr(not (RINGWALK or self.overlay)):
                slot = count % stages
            phase_now = ring_phase if RINGWALK else count // stages & 1
            if cutlass.const_expr(self.overlay):
                phase_now = ring_phase >> slot & 1
            ready = (full.iterator + slot, phase_now, True)
            # the slot's metadata (the bytes are waited for before the issue)
            if cutlass.const_expr(self.pipe):
                ready = (
                    full.iterator + ISSUED_OFF // 8 - self.bar_full // 8 + slot,
                    phase_now,
                    False,
                )
            self.sync(*ready)
            kind, a, b, c = (meta[4 * slot + i] for i in range(4))
            if cutlass.const_expr(STAMP != 0):
                if (lane == 0) & (count == 0):
                    _stamp(61)  # generic consume: first slot landed
                if (lane == 0) & (kind == 1):
                    _stamp(62)  # generic consume: last FC2 slot landed (overwritten)
            wd = a0 + slot * 2048
            if cutlass.const_expr(self.overlay):
                if slot == 5:
                    wd = a0 + self.off_x // 16
            if kind == 2:
                if (lane == 0) & (current >= 0) & (hbuffer < self.hbuf):
                    commit(hempty.iterator + hbuffer)
                for _ in cutlass.range(2, unroll=1):
                    self.acquire(accempty, acc, uses)
                    self.signal(accmeta, accfull, acc, (kind, a, b, c), 2)
                    uses += 1
                    acc = uses % 16
                ended = True
            else:
                publish = False
                if kind == 0:
                    first, last = (c & 1 != 0, c & 2 != 0)
                    if first:
                        self.acquire(accempty, acc, uses)
                    copy_scales = Uint32(0)
                    if cutlass.const_expr(self.grouped):
                        # The slot's own image (its cp.async completed full[slot]).
                        cute.arch.fence_proxy("async.shared", space="cta")
                        copy_scales = Uint32(1)
                    elif xmask >> b & 1 == 0:
                        self.sync(xready.iterator + b, 0, True)
                        xmask |= Uint32(1) << b
                        copy_scales = Uint32(1)
                    completion = Uint32(0)
                    if last:
                        completion = shared_address(accfull.iterator + acc)
                    xi = slot if self.grouped else b
                    atm = None
                    if cutlass.const_expr(self.atmem):
                        ab = count % ATMEM_BUFS
                        self.sync(abars.iterator + ab, count // ATMEM_BUFS & 1, True)
                        atm = (
                            tmem + atmem_column(ab),
                            shared_address(abars.iterator + ATMEM_BUFS + ab),
                        )
                    if cutlass.const_expr(self.pipe):
                        self.sync(full.iterator + slot, phase_now, True)
                    stage(
                        (tmem + acc * 8, wd, x0 + xi * 128),
                        (tmem + 128 + slot * 8, asf0 + slot * 64),
                        (tmem + 256 + xi * 8, xsf0 + xi * 16, copy_scales),
                        (Uint32(not first), shared_address(empty.iterator + slot)),
                        completion,
                        atm,
                        kind="fc1",
                    )
                    cute.arch.sync_warp()
                    if cutlass.const_expr(self.overlay):
                        if c & 4 != 0:
                            done_x = view(
                                sm.iterator, self.off_misc + self.bar_xfree, Uint64, 1
                            )
                            _overlay_commit(done_x.iterator)
                    publish = last
                else:
                    copy_scales, release = (Uint32(0), Uint32(0))
                    if a != current:
                        if (current >= 0) & (hbuffer < self.hbuf):
                            release = shared_address(hempty.iterator + hbuffer)
                        current = a
                        ordinal += 1
                        if cutlass.const_expr(self.cf1 > 0):
                            # CF1: unit a's image is buffer a, written once per call by its owners (acquire.cluster)
                            hbuffer = a
                            wait_tmem(hfull.iterator + a, 0, scope="cluster")
                            cute.arch.fence_proxy("async.shared", space="cta")
                            if cutlass.const_expr(STAMP != 0):
                                if lane == 0:
                                    _stamp(53)  # CF1: hidden image landed at this FC2 CTA (last)
                        else:
                            hbuffer = ordinal % self.hbuf
                            ready = (
                                hfull.iterator + hbuffer,
                                ordinal // self.hbuf & 1,
                                True,
                            )
                            self.sync(*ready)
                        copy_scales = Uint32(1)
                    if cutlass.const_expr(self.claimed and self.grouped):
                        c = ordinal  # the epilogue's index into the unit rows ring
                    hd = h0 + hbuffer * (self.h_image_bytes // 16)
                    hs = hsf0 + hbuffer * (self.h_scale_bytes // 16)
                    sfbc = tmem + 128 + 8 * stages + hbuffer * self.w2_scale_columns
                    tp16 = cutlass.const_expr(self.tp == 16)
                    if cutlass.const_expr(self.paired):
                        weights = (tmem + 128 + slot * 8, asf0 + slot * 64)
                        released = shared_address(empty.iterator + slot)
                        if kind == 1:  # chunks 0-1 of the pair's tile b
                            target, owner = (acc, uses)
                            if b % 2 == 1:
                                target, owner = ((uses + 1) % 16, uses + 1)
                            self.acquire(accempty, target, owner)
                            stage(
                                (tmem + target * 8, a0 + slot * 2048, hd),
                                weights,
                                (sfbc, hs, copy_scales),
                                (release, released),
                                0,
                                kind="fc2a",
                            )
                        else:  # chunk 2 of tiles b (rows 0-127) and b + 1 (128-255)
                            for t in cutlass.range_constexpr(2):
                                rows = a0 + slot * 2048 + 1024 * t
                                stage(
                                    (tmem + acc * 8, rows, hd + 128),
                                    (weights[0] + 4 * t, weights[1] + 32 * t),
                                    (sfbc + 8, 0, 0),
                                    (0, released),
                                    shared_address(accfull.iterator + acc),
                                    kind="fc2b" if t else "fc2p",
                                )
                                if cutlass.const_expr(t == 0):
                                    cute.arch.sync_warp()
                                    first = (Int32(1), a, b, c)
                                    self.signal(accmeta, accfull, acc, first)
                                    uses += 1
                                    acc = uses % 16
                                    cute.arch.sync_warp()
                            publish, kind, b = (True, Int32(1), b + 1)
                    else:
                        if tp16 or kind == 1:
                            self.acquire(accempty, acc, uses)
                            atm = None
                            if cutlass.const_expr(self.atmem):
                                ab = count % ATMEM_BUFS
                                self.sync(
                                    abars.iterator + ab, count // ATMEM_BUFS & 1, True
                                )
                                atm = (
                                    tmem + atmem_column(ab),
                                    shared_address(abars.iterator + ATMEM_BUFS + ab),
                                )
                            if cutlass.const_expr(self.pipe):
                                self.sync(full.iterator + slot, phase_now, True)
                            stage(
                                (tmem + acc * 8, wd, hd),
                                (tmem + 128 + slot * 8, asf0 + slot * 64),
                                (sfbc, hs, copy_scales),
                                (release, shared_address(empty.iterator + slot)),
                                shared_address(accfull.iterator + acc) if tp16 else 0,
                                atm,
                                kind=self.fc2_kind if tp16 else "fc2a",
                            )
                            cute.arch.sync_warp()
                            publish = tp16
                        else:
                            stage(
                                (tmem + acc * 8, a0 + slot * 2048, hd + 128),
                                (tmem + 128 + slot * 8, asf0 + slot * 64),
                                (sfbc + 8, 0, 0),
                                (0, shared_address(empty.iterator + slot)),
                                shared_address(accfull.iterator + acc),
                                kind="fc2b",
                            )
                            publish = True
                            kind = Int32(1)
                    cute.arch.sync_warp()
                if publish:
                    self.signal(accmeta, accfull, acc, (kind, a, b, c))
                    uses += 1
                    acc = uses % 16
                if cutlass.const_expr(self.claimed):
                    # A closed FC1 K segment short of its tile's end: one empty use,
                    # so the tile's next segment reaches the same epilogue group.
                    if (kind == 0) & (c & 10 == 2):
                        self.acquire(accempty, acc, uses)
                        self.signal(accmeta, accfull, acc, (Int32(6), a, b, c), 2)
                        uses += 1
                        acc = uses % 16
                count += 1
                if cutlass.const_expr(self.overlay):
                    ring_phase ^= Int32(1) << slot
                    slot += 1
                    if slot == ring_size:
                        slot = Int32(0)
                    if (kind == 0) & (c & 4 != 0):
                        ring_size = Int32(6)
                elif cutlass.const_expr(RINGWALK):
                    slot += 1
                    if slot == stages:
                        slot, ring_phase = Int32(0), ring_phase ^ 1

    @cute.jit
    def consume2(self, sm, tmem, role: cutlass.Constexpr):
        """TWOMMA (TP16 dyn16): `consume`'s TP16 path split over two MMA warps. Role 0
        (warp 1) issues every FC1
        stage and the even FC2 stages and signals the epilogue's end; role 1 (warp 3)
        the odd FC2 stages. Both
        walk every slot (same accumulator uses, units and hidden buffers); the slot's
        other warp arrives on its
        empty barrier once it has read the metadata."""
        lane = thread()[2]
        stages = self.stages
        bars: tuple = (self.bar_full, self.bar_empty, self.bar_accfull)
        bars += (self.bar_accempty, self.bar_hfull, self.bar_hempty, self.bar_xready)
        full, empty, accfull, accempty, hfull, hempty, xready = (
            view(sm.iterator, self.off_misc + o, Uint64, n)
            for o, n in zip(bars, (stages, stages, 16, 16, self.hbuf, self.hbuf, 14))
        )
        meta = view(sm.iterator, self.off_meta, Int32, 4 * stages)
        accmeta = view(sm.iterator, self.off_misc + 600, Int32, 64)
        offsets = (0, self.off_sfa, self.off_x, self.off_xsf, self.off_h, self.off_hsf)
        a0, asf0, x0, xsf0, h0, hsf0 = (
            smem_desc(sm.iterator + o, i % 2 == 0) for i, o in enumerate(offsets)
        )
        xmask, ended = (Uint32(0), False)
        slot, phase, uses, acc, count = (
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
            Int32(0),
        )
        current, ordinal, hbuffer, copied, fc2n = (
            Int32(-1),
            Int32(-1),
            Int32(0),
            Int32(1),
            Int32(0),
        )
        # this warp's hidden-scale TMEM columns (184.. for role 1)
        hcol: cutlass.Constexpr = 16 * role
        while not ended:
            self.sync(full.iterator + slot, phase, True)
            kind, a, b, c = (meta[4 * slot + i] for i in range(4))
            wd = a0 + slot * 2048
            if kind == 2:
                if (lane == 0) & (current >= 0):
                    commit(hempty.iterator + hbuffer)
                if cutlass.const_expr(role == 0):
                    for _ in cutlass.range(2, unroll=1):
                        self.acquire(accempty, acc, uses)
                        self.signal(accmeta, accfull, acc, (kind, a, b, c), 2)
                        uses += 1
                        acc = uses % 16
                ended = True
            elif kind == 0:
                first, last = (c & 1 != 0, c & 2 != 0)
                if cutlass.const_expr(role == 0):
                    if first:
                        self.acquire(accempty, acc, uses)
                    copy_scales = Uint32(0)
                    if xmask >> b & 1 == 0:
                        self.sync(xready.iterator + b, 0, True)
                        xmask |= Uint32(1) << b
                        copy_scales = Uint32(1)
                    completion = Uint32(0)
                    if last:
                        completion = shared_address(accfull.iterator + acc)
                    stage(
                        (tmem + acc * 8, wd, x0 + b * 128),
                        (tmem + 128 + slot * 8, asf0 + slot * 64),
                        (tmem + 256 + b * 8, xsf0 + b * 16, copy_scales),
                        (Uint32(not first), shared_address(empty.iterator + slot)),
                        completion,
                        kind="fc1",
                    )
                    cute.arch.sync_warp()
                    if last:
                        self.signal(accmeta, accfull, acc, (kind, a, b, c))
                else:
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(empty.iterator + slot)
                if last:
                    uses += 1
                    acc = uses % 16
            else:
                mine = (fc2n & 1) == role
                release = Uint32(0)
                if a != current:
                    if current >= 0:
                        if mine:
                            release = shared_address(hempty.iterator + hbuffer)
                        elif lane == 0:
                            commit(hempty.iterator + hbuffer)
                    current = a
                    ordinal += 1
                    hbuffer = ordinal % self.hbuf
                    copied = Int32(0)
                if mine:
                    copy_scales = Uint32(0)
                    if copied == 0:
                        self.sync(
                            hfull.iterator + hbuffer, ordinal // self.hbuf & 1, True
                        )
                        copy_scales = Uint32(1)
                        copied = Int32(1)
                    hd = h0 + hbuffer * (self.h_image_bytes // 16)
                    hs = hsf0 + hbuffer * (self.h_scale_bytes // 16)
                    sfbc = (
                        tmem + 128 + 8 * stages + hbuffer * self.w2_scale_columns + hcol
                    )
                    self.acquire(accempty, acc, uses)
                    stage(
                        (tmem + acc * 8, wd, hd),
                        (tmem + 128 + slot * 8, asf0 + slot * 64),
                        (sfbc, hs, copy_scales),
                        (release, shared_address(empty.iterator + slot)),
                        shared_address(accfull.iterator + acc),
                        kind=self.fc2_kind,
                    )
                    cute.arch.sync_warp()
                    self.signal(accmeta, accfull, acc, (kind, a, b, c))
                else:
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(empty.iterator + slot)
                uses += 1
                acc = uses % 16
                fc2n += 1
            cute.arch.sync_warp()
            count += 1
            slot += 1
            if slot == stages:
                slot, phase = (Int32(0), phase ^ 1)

    @cute.jit
    def walk_fc1(self, bars, descs, tmem, ranges):
        """The FC1 stages of `ranges` as `stream` issues them, consumed as
        `consume` does (same MMAs, scale copies, commits and published metadata):
        one accumulator per tile run, slot bytes the only per-stage wait. Returns
        the ring (slot, phase) and accumulator uses after them."""
        full, empty, accfull, accempty, xready, accmeta = bars
        a0, asf0, x0, xsf0 = descs
        stages, wsf = (self.stages, tmem + 128)
        xmask, uses = (Uint32(0), Int32(0))
        slot, phase = (Int32(0), Int32(0))
        for group in cutlass.range_constexpr(2):
            lo, hi = (ranges[group, 2], ranges[group, 3])
            tile, ks = (self.tiles * ranges[group, 0] + lo // 14, lo % 14)
            s = lo
            while s < hi:
                end = s + 14 - ks
                if end > hi:
                    end = hi
                acc = uses % 16
                self.acquire(accempty, acc, uses)
                c = Int32(1) | Int32(2)
                for t in cutlass.range(s, end, unroll=1):
                    self.sync(full.iterator + slot, phase, True)
                    copy_scales = Uint32(0)
                    if xmask >> ks & 1 == 0:
                        self.sync(xready.iterator + ks, 0, True)
                        xmask |= Uint32(1) << ks
                        copy_scales = Uint32(1)
                    completion = Uint32(0)
                    if t == end - 1:
                        completion = shared_address(accfull.iterator + acc)
                    stage(
                        (tmem + acc * 8, a0 + slot * 2048, x0 + ks * 128),
                        (wsf + slot * 8, asf0 + slot * 64),
                        (tmem + 256 + ks * 8, xsf0 + ks * 16, copy_scales),
                        (Uint32(t != s), shared_address(empty.iterator + slot)),
                        completion,
                        kind="fc1",
                    )
                    slot += 1
                    if slot == stages:
                        slot, phase = (Int32(0), phase ^ 1)
                    ks += 1
                if end - s > 1:
                    c = Int32(2)
                cute.arch.sync_warp()
                self.signal(accmeta, accfull, acc, (Int32(0), tile, ks - 1, c))
                uses += 1
                tile, ks, s = (tile + 1, Int32(0), end)
        return slot, phase, uses

    @cute.jit
    def consume16(self, sm, tmem, ranges):
        """`consume` for TP16 with claimed FC2 tiles: FC1 as `walk_fc1` (no slot
        metadata),
        then each FC2 slot's (1, unit, tile) up to the end marker, with `consume`'s
        MMAs,
        scale copies, commits and accumulator metadata (bit-identical outputs)."""
        lane = thread()[2]
        stages = self.stages
        bars: tuple = (self.bar_full, self.bar_empty, self.bar_accfull)
        bars += (self.bar_accempty, self.bar_hfull, self.bar_hempty, self.bar_xready)
        full, empty, accfull, accempty, hfull, hempty, xready = (
            view(sm.iterator, self.off_misc + o, Uint64, n)
            for o, n in zip(bars, (stages, stages, 16, 16, self.hbuf, self.hbuf, 14))
        )
        meta = view(sm.iterator, self.off_meta, Int32, 4 * stages)
        accmeta = view(sm.iterator, self.off_misc + 600, Int32, 64)
        offsets = (0, self.off_sfa, self.off_x, self.off_xsf, self.off_h, self.off_hsf)
        a0, asf0, x0, xsf0, h0, hsf0 = (
            smem_desc(sm.iterator + o, i % 2 == 0) for i, o in enumerate(offsets)
        )
        walk = (full, empty, accfull, accempty, xready, accmeta)
        slot, phase, uses = self.walk_fc1(walk, (a0, asf0, x0, xsf0), tmem, ranges)
        current, ordinal, hbuffer = (Int32(-1), Int32(-1), Int32(0))
        ended = False
        while not ended:
            self.sync(full.iterator + slot, phase, True)
            kind, a, b = (meta[4 * slot], meta[4 * slot + 1], meta[4 * slot + 2])
            ended = kind == 2
            if not ended:
                copy_scales, release = (Uint32(0), Uint32(0))
                if a != current:
                    if current >= 0:
                        release = shared_address(hempty.iterator + hbuffer)
                    current = a
                    ordinal += 1
                    hbuffer = ordinal % self.hbuf
                    self.sync(hfull.iterator + hbuffer, ordinal // self.hbuf & 1, True)
                    copy_scales = Uint32(1)
                hd = h0 + hbuffer * (self.h_image_bytes // 16)
                hs = hsf0 + hbuffer * (self.h_scale_bytes // 16)
                sfbc = tmem + 128 + 8 * stages + hbuffer * self.w2_scale_columns
                acc = uses % 16
                self.acquire(accempty, acc, uses)
                stage(
                    (tmem + acc * 8, a0 + slot * 2048, hd),
                    (tmem + 128 + slot * 8, asf0 + slot * 64),
                    (sfbc, hs, copy_scales),
                    (release, shared_address(empty.iterator + slot)),
                    shared_address(accfull.iterator + acc),
                    kind=self.fc2_kind,
                )
                cute.arch.sync_warp()
                self.signal(accmeta, accfull, acc, (kind, a, b, Int32(0)))
                uses += 1
                slot += 1
                if slot == stages:
                    slot, phase = (Int32(0), phase ^ 1)
        if (lane == 0) & (current >= 0):
            commit(hempty.iterator + hbuffer)
        for _ in cutlass.range(2, unroll=1):
            self.acquire(accempty, uses % 16, uses)
            self.signal(accmeta, accfull, uses % 16, (Int32(2), 0, 0, 0), 2)
            uses += 1

    def mma_views(self, sm):
        stages = self.stages
        bars: tuple = (self.bar_full, self.bar_empty, self.bar_accfull)
        bars += (self.bar_accempty, self.bar_hfull, self.bar_hempty, self.bar_xready)
        return tuple(
            view(sm.iterator, self.off_misc + o, Uint64, n)
            for o, n in zip(bars, (stages, stages, 16, 16, self.hbuf, self.hbuf, 14))
        )

    @cute.jit
    def write_record(self, records, slot, words):
        for i in cutlass.range_constexpr(16):
            records[16 * slot + i] = Int32(words[i])

    @cute.jit
    def schedule_slots(self, sm, tmem):
        """SPLITMMA bookkeeping warp: walks the ring as `consume` does (TP16, claimed
        FC2), waits for each slot's bytes and every accumulator / x / hidden hand-off,
        writes the slot's resolved MMA operands into its record, arrives on
        prepared[slot] and publishes the accumulator metadata to the epilogue."""
        lane = thread()[2]
        stages = self.stages
        full, empty, accfull, accempty, hfull, hempty, xready = self.mma_views(sm)
        meta = view(sm.iterator, self.off_meta, Int32, 4 * stages)
        accmeta = view(sm.iterator, self.off_misc + 600, Int32, 64)
        records = view(sm.iterator, self.off_misc + REC_OFF, Int32, 16 * stages)
        prepared = view(sm.iterator, self.off_misc + PREP_OFF, Uint64, stages)
        offsets = (0, self.off_sfa, self.off_x, self.off_xsf, self.off_h, self.off_hsf)
        a0, asf0, x0, xsf0, h0, hsf0 = (
            smem_desc(sm.iterator + o, i % 2 == 0) for i, o in enumerate(offsets)
        )
        lo32 = lambda v: Uint32(v & Uint64(4294967295))
        hi32 = lambda v: Uint32(v >> 32)
        xmask, ended = (Uint32(0), False)
        slot, phase, uses, acc = (Int32(0), Int32(0), Int32(0), Int32(0))
        current, ordinal, hbuffer = (Int32(-1), Int32(-1), Int32(0))
        while not ended:
            self.sync(full.iterator + slot, phase)
            kind, a, b, c = (meta[4 * slot + i] for i in range(4))
            adesc = a0 + slot * 2048
            wsd = asf0 + slot * 64
            if kind == 2:
                release = Uint32(0)
                if current >= 0:
                    release = shared_address(hempty.iterator + hbuffer)
                if lane == 0:
                    words = (
                        Int32(2),
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        0,
                        release,
                        0,
                        0,
                    )
                    self.write_record(records, slot, words)
                    cute.arch.mbarrier_arrive(prepared.iterator + slot)
                cute.arch.sync_warp()
                for _ in cutlass.range(2, unroll=1):
                    self.acquire(accempty, acc, uses)
                    self.signal(accmeta, accfull, acc, (kind, a, b, c), 2)
                    uses += 1
                    acc = uses % 16
                ended = True
            else:
                if kind == 0:
                    first, last = (c & 1 != 0, c & 2 != 0)
                    if first:
                        self.acquire(accempty, acc, uses)
                    copy_scales = Uint32(0)
                    if xmask >> b & 1 == 0:
                        self.sync(xready.iterator + b, 0)
                        xmask |= Uint32(1) << b
                        copy_scales = Uint32(1)
                    completion = Uint32(0)
                    if last:
                        completion = shared_address(accfull.iterator + acc)
                    bdesc = x0 + b * 128
                    xsd = xsf0 + b * 16
                    if lane == 0:
                        words = (
                            Int32(0), Uint32(tmem + acc * 8), lo32(adesc), hi32(adesc),
                            lo32(bdesc), hi32(bdesc), Uint32(tmem + 128 + slot * 8), lo32(wsd),
                            hi32(wsd), Uint32(tmem + 256 + b * 8), lo32(xsd), hi32(xsd),
                            copy_scales, Uint32(not first),
                            shared_address(empty.iterator + slot), completion,
                        )  # fmt: skip
                        self.write_record(records, slot, words)
                        cute.arch.mbarrier_arrive(prepared.iterator + slot)
                    cute.arch.sync_warp()
                    if last:
                        self.signal(accmeta, accfull, acc, (kind, a, b, c))
                        uses += 1
                        acc = uses % 16
                else:
                    copy_scales, release = (Uint32(0), Uint32(0))
                    if a != current:
                        if current >= 0:
                            release = shared_address(hempty.iterator + hbuffer)
                        current = a
                        ordinal += 1
                        hbuffer = ordinal % self.hbuf
                        self.sync(hfull.iterator + hbuffer, ordinal // self.hbuf & 1)
                        copy_scales = Uint32(1)
                    hd = h0 + hbuffer * (self.h_image_bytes // 16)
                    hs = hsf0 + hbuffer * (self.h_scale_bytes // 16)
                    sfbc = tmem + 128 + 8 * stages + hbuffer * self.w2_scale_columns
                    self.acquire(accempty, acc, uses)
                    if lane == 0:
                        words = (
                            Int32(1), Uint32(tmem + acc * 8), lo32(adesc), hi32(adesc),
                            lo32(hd), hi32(hd), Uint32(tmem + 128 + slot * 8), lo32(wsd),
                            hi32(wsd), Uint32(sfbc), lo32(hs), hi32(hs), copy_scales, release,
                            shared_address(empty.iterator + slot),
                            shared_address(accfull.iterator + acc),
                        )  # fmt: skip
                        self.write_record(records, slot, words)
                        cute.arch.mbarrier_arrive(prepared.iterator + slot)
                    cute.arch.sync_warp()
                    self.signal(accmeta, accfull, acc, (kind, a, b, c))
                    uses += 1
                    acc = uses % 16
                slot += 1
                if slot == stages:
                    slot, phase = (Int32(0), phase ^ 1)

    @cute.jit
    def issue_slots(self, sm, tmem):
        """SPLITMMA MMA warp: for each slot, wait for its record and issue its stage."""
        lane = thread()[2]
        stages = self.stages
        records = view(sm.iterator, self.off_misc + REC_OFF, Int32, 16 * stages)
        prepared = view(sm.iterator, self.off_misc + PREP_OFF, Uint64, stages)
        slot, phase, ended = (Int32(0), Int32(0), False)
        while not ended:
            self.sync(prepared.iterator + slot, phase, True)
            w = cute.make_rmem_tensor(16, Int32)
            for i in cutlass.range_constexpr(16):
                w[i] = records[16 * slot + i]
            u = lambda i: Uint32(w[i])  # noqa: B023 (used in this iteration)
            d64 = lambda i: Uint64(Uint32(w[i])) | Uint64(Uint32(w[i + 1])) << 32  # noqa: B023
            kind = w[0]
            if kind == 2:
                if (lane == 0) & (u(13) != 0):
                    commit_asm(u(13))
                ended = True
            elif kind == 0:
                stage(
                    (u(1), d64(2), d64(4)),
                    (u(6), d64(7)),
                    (u(9), d64(10), u(12)),
                    (u(13), u(14)),
                    u(15),
                    kind="fc1",
                )
                cute.arch.sync_warp()
            else:
                stage(
                    (u(1), d64(2), d64(4)),
                    (u(6), d64(7)),
                    (u(9), d64(10), u(12)),
                    (u(13), u(14)),
                    u(15),
                    kind=self.fc2_kind,
                )
                cute.arch.sync_warp()
            slot += 1
            if slot == stages:
                slot, phase = (Int32(0), phase ^ 1)

    @cute.jit
    def consume_static(self, sm, tmem, ranges):
        """`consume` for the streamed B<=8 engine with TP8 FC2 pairs: the MMA warp
        walks `stream`'s FC1 runs (one accumulator per tile segment) and FC2 tile
        pairs from `ranges` and only waits for each slot's bytes. The MMAs, scale
        copies, commits and published accumulator metadata are `consume`'s, in the
        same order (bit-identical outputs). `dynamic`: the FC2 pairs are the ones the
        producer claimed, read from each pair's first slot up to the end marker; else
        the end marker slot is not read."""
        lane = thread()[2]
        stages = self.stages
        bars: tuple = (self.bar_full, self.bar_empty, self.bar_accfull)
        bars += (self.bar_accempty, self.bar_hfull, self.bar_hempty, self.bar_xready)
        full, empty, accfull, accempty, hfull, hempty, xready = (
            view(sm.iterator, self.off_misc + o, Uint64, n)
            for o, n in zip(bars, (stages, stages, 16, 16, 2, 2, 14))
        )
        accmeta = view(sm.iterator, self.off_misc + 600, Int32, 64)
        offsets = (0, self.off_sfa, self.off_x, self.off_xsf, self.off_h, self.off_hsf)
        a0, asf0, x0, xsf0, h0, hsf0 = (
            smem_desc(sm.iterator + o, i % 2 == 0) for i, o in enumerate(offsets)
        )
        bars = (full, empty, accfull, accempty, xready, accmeta)
        slot, phase, uses = self.walk_fc1(bars, (a0, asf0, x0, xsf0), tmem, ranges)
        current, ordinal, hbuffer = (Int32(-1), Int32(-1), Int32(0))
        ctx = (full, empty, accfull, accempty, hfull, hempty, accmeta)
        ctx += (a0, asf0, h0, hsf0, tmem)  # type: ignore[assignment]
        if cutlass.const_expr(self.dynamic):
            # The producer's claims: each pair's first slot carries (1, unit,
            # tile, 0), the end marker kind 2.
            meta = view(sm.iterator, self.off_meta, Int32, 4 * stages)
            ended = False
            while not ended:
                self.sync(full.iterator + slot, phase, True)
                kind = meta[4 * slot]
                unit, job = (meta[4 * slot + 1], meta[4 * slot + 2] // 2)
                ended = kind == 2
                if not ended:
                    state = (slot, phase, uses, current, ordinal, hbuffer)
                    state = self.pair_job(ctx, state, unit, job)
                    slot, phase, uses, current, ordinal, hbuffer = state
        else:
            for group in cutlass.range_constexpr(2):
                lo, hi = (ranges[group, 4], ranges[group, 5])
                unit, job = (lo // self.jobs, lo % self.jobs)
                for _ in cutlass.range(lo, hi, unroll=1):
                    state = (slot, phase, uses, current, ordinal, hbuffer)
                    state = self.pair_job(ctx, state, unit, job)
                    slot, phase, uses, current, ordinal, hbuffer = state
                    job += 1
                    if job == self.jobs:
                        unit, job = (unit + 1, Int32(0))
        if (lane == 0) & (current >= 0):
            commit(hempty.iterator + hbuffer)
        for _ in cutlass.range(2, unroll=1):
            self.acquire(accempty, uses % 16, uses)
            self.signal(accmeta, accfull, uses % 16, (Int32(2), 0, 0, 0), 2)
            uses += 1

    @cute.jit
    def consume_claimed(self, sm, tmem, first=None):
        """`consume` for the claimed list: the MMA warp reads each
        item's first slot metadata (FC1: tile, segment-close mask; FC2: unit, first
        tile or tile pair; end: kind 2) and walks the item's stages (`walk_tile`,
        `single_job` / `pair_job`) with no per-slot metadata: the MMAs, scale copies,
        commits and
        published accumulator metadata are `consume`'s, in the same order.
        ITEM_META acquires metadata through issued[slot], before the weight bytes.
        Each walker still acquires full[slot] before using those bytes."""
        lane = thread()[2]
        stages = self.stages
        bars: tuple = (self.bar_full, self.bar_empty, self.bar_accfull)
        bars += (self.bar_accempty, self.bar_hfull, self.bar_hempty, self.bar_xready)
        full, empty, accfull, accempty, hfull, hempty, xready = (
            view(sm.iterator, self.off_misc + o, Uint64, n)
            for o, n in zip(bars, (stages, stages, 16, 16, self.hbuf, self.hbuf, 14))
        )
        accmeta = view(sm.iterator, self.off_misc + 600, Int32, 64)
        meta = view(sm.iterator, self.off_meta, Int32, 4 * stages)
        offsets = (0, self.off_sfa, self.off_x, self.off_xsf, self.off_h, self.off_hsf)
        a0, asf0, x0, xsf0, h0, hsf0 = (
            smem_desc(sm.iterator + o, i % 2 == 0) for i, o in enumerate(offsets)
        )
        walk = ((full, empty, accfull, accempty, xready, accmeta), (a0, asf0, x0, xsf0))
        ctx = (full, empty, accfull, accempty, hfull, hempty, accmeta)
        ctx += (a0, asf0, h0, hsf0, tmem)  # type: ignore[assignment]
        slot, phase, uses, xmask = (Int32(0), Int32(0), Int32(0), Uint32(0))
        current, ordinal, hbuffer = (Int32(-1), Int32(-1), Int32(0))
        first_closes = Int32(0)
        if cutlass.const_expr(first is not None):  # FASTFIRST=3: (experts, distinct)
            first_closes = self.first_mask(sm, *first)
        early4: cutlass.Constexpr = (
            first is not None and int(getattr(self, "fastfirst", 0)) == 4
        )
        m2: cutlass.Constexpr = self.mma2_on()
        h1, h12, rec = (None, None, None)
        pw, pend, fc1_open = (Int32(0), Int32(0), Int32(1))
        if cutlass.const_expr(m2):
            h1 = view(sm.iterator, self.off_misc + self.MMA2_H1, Uint64, 1)
            h12 = view(sm.iterator, self.off_misc + self.MMA2_H12, Uint64, 1)
            rec = shared_address(sm.iterator + self.off_misc + self.MMA2_REC)
        ended = False
        nstamp = Int32(0)
        while not ended:
            # FASTFIRST=4: the first item is FC1 tile `cta` (mask `first_closes`),
            # unwaited
            known = Int32(0)
            kind, a, b, c = (Int32(0), Int32(0), Int32(0), Int32(0))
            if cutlass.const_expr(early4):
                if (uses == 0) & (first_closes != 0):
                    known = Int32(1)
                    a, c = (thread()[3], first_closes)
            if cutlass.const_expr(STAMP != 0):  # TP32-A 232+n: the MMA warp is ready for item n (item n-1 issued)
                if (lane == 0) & (nstamp < 16):
                    _stamp(Int32(232) + nstamp)
            if known == 0:
                if cutlass.const_expr(self.pipe):
                    # Only metadata is acquired here. The walker keeps every
                    # data wait before stage(), including the item's first slot.
                    issued_bar = view(
                        sm.iterator, self.off_misc + ISSUED_OFF, Uint64, stages
                    )
                    self.sync(issued_bar.iterator + slot, phase, True)
                else:
                    self.sync(full.iterator + slot, phase, True)
                kind, a = (meta[4 * slot], meta[4 * slot + 1])
                b, c = (meta[4 * slot + 2], meta[4 * slot + 3])
            ended = kind == 2
            if cutlass.const_expr(STAMP != 0):
                if (lane == 0) & (nstamp < 16):
                    _stamp(8 + 2 * nstamp)
                    _stamp(9 + 2 * nstamp, (Int64(kind) << 32) | Int64(a))
                nstamp += 1
            if cutlass.const_expr(m2):
                if (kind != 0) & (fc1_open != 0):
                    # MMA2: the CTA's FC1 items are over (FC2 or the end follows; the
                    # list puts every FC1 tile first).
                    # Order warp 12's last stage before this warp's next tcgen05
                    # operation, then release warp 12.
                    if pend != 0:
                        self.hand_wait(h12.iterator, pw)
                        pw ^= 1
                        pend = Int32(0)
                    _sts4(rec, 1, 0, 0, 0)
                    _handoff(shared_address(h1.iterator))
                    fc1_open = Int32(0)
            if kind == 0:
                state = (slot, phase, uses, xmask)
                if cutlass.const_expr(first is not None):
                    if c == 0:  # the first item, published before its mask was known
                        c = first_closes
                # SPLIT2: one walker for whole tiles and halves
                if cutlass.const_expr(self.split_items()):
                    unwaited = Int32(1) if self.pipe else (known if early4 else None)
                    slot, phase, uses, xmask = self.walk_half(
                        *walk, tmem, state, a, b, c, unwaited
                    )
                elif cutlass.const_expr(self.pipe and m2):
                    # MMA2: the tile record warp 12 starts from (published by stage 0's
                    # hand-off).
                    _sts4(rec, 0, a, c, slot)
                    _sts4(rec + 16, phase, uses, xmask, 0)
                    slot, phase, uses, xmask, pw, pend = self.walk_tile2(
                        walk[0], walk[1], tmem, state, a, c, (h12, h1, pw, pend), 1
                    )
                elif cutlass.const_expr(self.pipe):
                    slot, phase, uses, xmask = self.walk_tile(
                        *walk, tmem, state, a, c, Int32(1)
                    )
                elif cutlass.const_expr(early4):
                    slot, phase, uses, xmask = self.walk_tile(
                        *walk, tmem, state, a, c, known
                    )
                else:
                    slot, phase, uses, xmask = self.walk_tile(*walk, tmem, state, a, c)
            elif kind == 1:
                if cutlass.const_expr(self.paired):
                    hi = (b >> 1) + self.claimed
                    if hi > self.jobs:
                        hi = Int32(self.jobs)
                    for job in cutlass.range(b >> 1, hi, unroll=1):
                        state = (slot, phase, uses, current, ordinal, hbuffer)
                        state = self.pair_job(ctx, state, a, job, self.grouped)
                        slot, phase, uses, current, ordinal, hbuffer = state
                elif cutlass.const_expr(self.q32 and Q32PACK2 != 0):
                    hi = b + self.claimed
                    if hi > self.jobs:
                        hi = Int32(self.jobs)
                    if cutlass.const_expr(Q32PACK2 == 3):  # bisect: pack plumbing, one tile per slot
                        for job in cutlass.range(b, hi, unroll=1):
                            state = (slot, phase, uses, current, ordinal, hbuffer)
                            state = self.pack2_job(ctx, state, a, job, 0)
                            slot, phase, uses, current, ordinal, hbuffer = state
                    else:  # PACK2=1: claimed items of an even tile count (asserted), one slot per pair
                        for jp in cutlass.range((hi - b) // 2, unroll=1):
                            state = (slot, phase, uses, current, ordinal, hbuffer)
                            state = self.pack2_job(ctx, state, a, b + 2 * jp, 1)
                            slot, phase, uses, current, ordinal, hbuffer = state
                else:
                    hi = b + self.claimed
                    if cutlass.const_expr(self.dgrain_on()):
                        hi = c  # CLAIM_DMIN: the producer's item end (word 3)
                    if hi > self.jobs:
                        hi = Int32(self.jobs)
                    for job in cutlass.range(b, hi, unroll=1):
                        state = (slot, phase, uses, current, ordinal, hbuffer)
                        state = self.single_job(ctx, state, a, job)
                        slot, phase, uses, current, ordinal, hbuffer = state
        if (lane == 0) & (current >= 0):
            commit(hempty.iterator + hbuffer)
        for _ in cutlass.range(2, unroll=1):
            self.acquire(accempty, uses % 16, uses)
            self.signal(accmeta, accfull, uses % 16, (Int32(2), 0, 0, 0), 2)
            uses += 1
        if cutlass.const_expr(STAMP != 0):
            if lane == 0:
                _stamp(40)

    @cute.jit
    def walk_tile(self, bars, descs, tmem, state, tile, closes, unwaited=None):
        """The MMA warp's 14 stages of claimed FC1 tile `tile` (its first slot's
        bytes already waited for unless `unwaited` is set): `consume`'s kind-0 handling
        with the stage
        flags `fc1_tile` derives from the segment-close mask `closes`, then an
        empty accumulator use after every segment short of the tile's end."""
        full, empty, accfull, accempty, xready, accmeta = bars
        a0, asf0, x0, xsf0 = descs
        slot, phase, uses, xmask = state
        stages, wsf = (self.stages, tmem + 128)
        acc = uses % 16
        # FASTFIRST=4: the full wait right before the MMAs
        late: cutlass.Constexpr = unwaited is not None
        # The claimed walker always consumes all 14 FC1 stages. Its xmask is
        # therefore either zero (first tile) or 0x3fff (every subsequent tile).
        # XONCE hoists this invariant without moving any xready wait or scale copy.
        xonce: cutlass.Constexpr = (
            bool(getattr(self, "fc1_xonce", 0)) and not self.grouped
        )
        need_x = xmask == 0
        st6: cutlass.Constexpr = STAMP != 0 and STAMP_CYC != 0
        cyc_f, cyc_x, cyc_s, cyc_a = (Uint64(0), Uint64(0), Uint64(0), Uint64(0))
        for ks in cutlass.range(14, unroll=int(getattr(self, "fc1_unroll", 1))):
            if cutlass.const_expr(not late):
                if ks > 0:
                    self.sync(full.iterator + slot, phase, True)
            before = closes & ((Int32(1) << ks) - 1)
            close = closes >> ks & 1
            opens = Int32(ks == 0) | ((closes << 1) >> ks & 1)
            flags = opens | close << 1 | Int32(before == 0) << 2 | Int32(ks == 13) << 3
            if cutlass.const_expr(st6):
                t_a = _clock64()
            if opens != 0:
                self.acquire(accempty, acc, uses)
            if cutlass.const_expr(st6):
                t_x = _clock64()
                cyc_a = cyc_a + (t_x - t_a)
            xi, copy_scales = (slot, Uint32(0))
            if cutlass.const_expr(self.grouped):
                # The slot's own image (its cp.async completed full[slot]).
                cute.arch.fence_proxy("async.shared", space="cta")
                copy_scales = Uint32(1)
            else:
                xi = ks
                missing_x = xmask >> ks & 1 == 0
                if cutlass.const_expr(xonce):
                    missing_x = need_x
                if missing_x:
                    self.sync(xready.iterator + ks, 0, True)
                    if cutlass.const_expr(not xonce):
                        xmask |= Uint32(1) << ks
                    copy_scales = Uint32(1)
            if cutlass.const_expr(st6):
                t_f = _clock64()
                cyc_x = cyc_x + (t_f - t_x)
            if cutlass.const_expr(late):
                if (ks > 0) | (unwaited != 0):
                    self.sync(full.iterator + slot, phase, True)
            if cutlass.const_expr(st6):
                t_s = _clock64()
                cyc_f = cyc_f + (t_s - t_f)
            if cutlass.const_expr(st6):
                # EXPERTS-6: FC1 stage 0 / 13 bytes landed (MMA warp, clock; the CTA's last tile wins)
                if (ks == 0) | (ks == 13):
                    with cute.arch.elect_one():
                        _stamp(Int32(102) + Int32(ks == 13), _clock64())
            completion = Uint32(0)
            if close != 0:
                completion = shared_address(accfull.iterator + acc)
            stage(
                (tmem + acc * 8, a0 + slot * 2048, x0 + xi * 128),
                (wsf + slot * 8, asf0 + slot * 64),
                (tmem + 256 + xi * 8, xsf0 + xi * 16, copy_scales),
                (Uint32(opens == 0), shared_address(empty.iterator + slot)),
                completion,
                kind="fc1",
                desc32=bool(getattr(self, "desc32", 0)),
            )
            cute.arch.sync_warp()
            if cutlass.const_expr(st6):
                cyc_s = cyc_s + (_clock64() - t_s)
            if close != 0:
                self.signal(accmeta, accfull, acc, (Int32(0), tile, ks, flags))
                uses += 1
                acc = uses % 16
                if ks < 13:  # empty use: the next segment reaches the same group
                    self.acquire(accempty, acc, uses)
                    self.signal(accmeta, accfull, acc, (Int32(6), tile, ks, flags), 2)
                    uses += 1
                    acc = uses % 16
            slot += 1
            if slot == stages:
                slot, phase = (Int32(0), phase ^ 1)
        if cutlass.const_expr(xonce):
            xmask = Uint32(16383)
        if cutlass.const_expr(st6):
            # EXPERTS-6: this tile's MMA-warp cycles in full waits / xready waits / stage issue / accempty (last tile wins)
            with cute.arch.elect_one():
                _stamp(110, cyc_f)
                _stamp(111, cyc_x)
                _stamp(112, cyc_s)
                _stamp(113, cyc_a)
        return slot, phase, uses, xmask

    @cute.jit
    def hand_wait(self, barrier, phase):
        """MMA2 hand-off wait: `sync` (try_wait), or with MMA2_SPIN a test_wait spin,
        then the tcgen05
        after-fence."""
        if cutlass.const_expr(bool(int(getattr(self, "mma2_spin", 0)))):
            done = _test_parity(shared_address(barrier), phase)
            wd_t22 = wdog.start()
            while done == 0:
                done = _test_parity(shared_address(barrier), phase)
                wdog.check(wd_t22, "moe.xtp16.mma2_spin", src=phase, seen=done)
            wdog.passed("moe.xtp16.mma2_spin")
            fence_tmem()
        else:
            self.sync(barrier, phase, True)

    @cute.jit
    def walk_tile2(
        self, bars, descs, tmem, state, tile, closes, hand, role: cutlass.Constexpr
    ):
        """MMA2: `walk_tile`'s pipe path (every stage's weight wait right before its
        MMAs) split over two MMA warps:
        role 1 (warp 1) issues the even stages, role 2 (warp 12) the odd ones. Both walk
        every stage's bookkeeping
        (slot, phase, accumulator uses, x mask). The issuing warp alone waits
        (accumulator, x, weights, then the
        other warp's previous stage: `hand` = (other's barrier, mine, my wait parity,
        pending)), copies the scales,
        issues the MMAs and commits, signals the epilogue, then hands off. Each stage's
        operations are
        `walk_tile`'s, in the same order; only the issuing thread alternates."""
        full, empty, accfull, accempty, xready, accmeta = bars
        a0, asf0, x0, xsf0 = descs
        slot, phase, uses, xmask = state
        h_wait, h_post, pw, pend = hand
        stages, wsf = (self.stages, tmem + 128)
        acc = uses % 16
        for kp in cutlass.range(7, unroll=1):
            for half in cutlass.range_constexpr(2):
                ks = 2 * kp + half
                close = closes >> ks & 1
                if cutlass.const_expr((half == 0) == (role == 1)):
                    before = closes & ((Int32(1) << ks) - 1)
                    opens = Int32(ks == 0) | ((closes << 1) >> ks & 1)
                    flags = (
                        opens
                        | close << 1
                        | Int32(before == 0) << 2
                        | Int32(ks == 13) << 3
                    )
                    if opens != 0:
                        self.acquire(accempty, acc, uses)
                    copy_scales = Uint32(0)
                    if xmask >> ks & 1 == 0:
                        self.sync(xready.iterator + ks, 0, True)
                        xmask |= Uint32(1) << ks
                        copy_scales = Uint32(1)
                    self.sync(full.iterator + slot, phase, True)
                    if pend != 0:
                        self.hand_wait(h_wait.iterator, pw)
                        pw ^= 1
                    completion = Uint32(0)
                    if close != 0:
                        completion = shared_address(accfull.iterator + acc)
                    stage(
                        (tmem + acc * 8, a0 + slot * 2048, x0 + ks * 128),
                        (wsf + slot * 8, asf0 + slot * 64),
                        (tmem + 256 + ks * 8, xsf0 + ks * 16, copy_scales),
                        (Uint32(opens == 0), shared_address(empty.iterator + slot)),
                        completion,
                        kind="fc1",
                        desc32=bool(getattr(self, "desc32", 0)),
                    )
                    cute.arch.sync_warp()
                    if close != 0:
                        self.signal(accmeta, accfull, acc, (Int32(0), tile, ks, flags))
                        uses += 1
                        acc = uses % 16
                        # empty use: the next segment reaches the same group
                        if ks < 13:
                            self.acquire(accempty, acc, uses)
                            self.signal(
                                accmeta, accfull, acc, (Int32(6), tile, ks, flags), 2
                            )
                            uses += 1
                            acc = uses % 16
                    _handoff(shared_address(h_post.iterator))
                    pend = Int32(1)
                else:
                    xmask |= Uint32(1) << ks
                    if close != 0:
                        uses += 1
                        if ks < 13:
                            uses += 1
                        acc = uses % 16
                slot += 1
                if slot == stages:
                    slot, phase = (Int32(0), phase ^ 1)
        return slot, phase, uses, xmask, pw, pend

    @cute.jit
    def mma2_warp(self, args, sm):
        """MMA2: warp 12. Waits for warps 0-11 to pass the route (barriers initialized,
        TMEM allocated; named barrier
        7), then for each tile record warp 1 publishes with its stage-0 hand-off walks
        the tile's odd stages
        (`walk_tile2` role 2) until the record says FC1 is over; then releases TMEM
        (named barrier 6). It reads only
        shared memory (no global input), so it needs no griddepcontrol.wait."""
        workspace = args[5]
        self._ws = workspace
        cute.arch.griddepcontrol_launch_dependents()
        _bar_sync(7, 416)
        tmem_base = view(sm.iterator, self.off_misc + 856, Uint32, 1)
        fence_tmem()
        tmem = tmem_base[0]
        stages = self.stages
        full, empty, accfull, accempty, xready = (
            view(sm.iterator, self.off_misc + o, Uint64, n)
            for o, n in zip(
                (
                    self.bar_full,
                    self.bar_empty,
                    self.bar_accfull,
                    self.bar_accempty,
                    self.bar_xready,
                ),
                (stages, stages, 16, 16, 14),
            )
        )
        accmeta = view(sm.iterator, self.off_misc + 600, Int32, 64)
        offsets = (0, self.off_sfa, self.off_x, self.off_xsf)
        a0, asf0, x0, xsf0 = (
            smem_desc(sm.iterator + o, i % 2 == 0) for i, o in enumerate(offsets)
        )
        h1 = view(sm.iterator, self.off_misc + self.MMA2_H1, Uint64, 1)
        h12 = view(sm.iterator, self.off_misc + self.MMA2_H12, Uint64, 1)
        rec = view(sm.iterator, self.off_misc + self.MMA2_REC, Int32, 8)
        bars = (full, empty, accfull, accempty, xready, accmeta)
        pw, pend = (Int32(0), Int32(0))
        slot, phase, uses, xmask = (Int32(0), Int32(0), Int32(0), Uint32(0))
        self.sync(h1.iterator, pw, True)
        pw ^= 1
        kind = rec[0]
        while kind == 0:
            state = (rec[3], rec[4], rec[5], Uint32(rec[6]))
            slot, phase, uses, xmask, pw, pend = self.walk_tile2(
                bars,
                (a0, asf0, x0, xsf0),
                tmem,
                state,
                rec[1],
                rec[2],
                (h1, h12, pw, Int32(0)),
                2,
            )
            self.hand_wait(h1.iterator, pw)
            pw ^= 1
            kind = rec[0]
        if cutlass.const_expr(self.exit_early()):
            fence_tmem(before=True)
            _bar_arrive(6, self.bar6())

    @cute.jit
    def walk_half(self, bars, descs, tmem, state, tile, lo, tag, unwaited=None):
        """SPLIT2 walker: `walk_tile` over stages lo..hi-1 of FC1 tile `tile`
        (`fc1_half`'s metadata: `lo` the
        first slot's stage, `tag` = closes | piece << 14 | half << 15 | hi << 16; a
        FASTFIRST first item carries
        its bare mask: hi 0 = 14). A segment opens at `lo` and after each close; an
        empty accumulator use follows
        every close short of `hi`. A split half's last close carries flag 16 (and its
        half as bit 5): its
        epilogue exchanges the half's FP32 sum (`half_end`)."""
        full, empty, accfull, accempty, xready, accmeta = bars
        a0, asf0, x0, xsf0 = descs
        slot, phase, uses, xmask = state
        stages, wsf = (self.stages, tmem + 128)
        acc = uses % 16
        late: cutlass.Constexpr = unwaited is not None
        closes = tag & 16383
        hi = (tag >> 16) & 15
        if hi == 0:
            hi = Int32(14)
        piece = (tag >> 14) & 1
        end_flags = (piece << 4) | (((tag >> 15) & 1) << 5) | (((tag >> 20) & 1) << 6)
        for ks in cutlass.range(lo, hi, unroll=1):
            if cutlass.const_expr(not late):
                if ks > lo:
                    self.sync(full.iterator + slot, phase, True)
            before = closes & ((Int32(1) << ks) - 1)
            close = closes >> ks & 1
            opens = Int32(ks == lo) | ((closes << 1) >> ks & 1)
            flags = opens | close << 1 | Int32(before == 0) << 2 | Int32(ks == 13) << 3
            if ks == hi - 1:
                flags |= end_flags
            if opens != 0:
                self.acquire(accempty, acc, uses)
            xi, copy_scales = (ks, Uint32(0))
            if xmask >> ks & 1 == 0:
                self.sync(xready.iterator + ks, 0, True)
                xmask |= Uint32(1) << ks
                copy_scales = Uint32(1)
            if cutlass.const_expr(late):
                if (ks > lo) | (unwaited != 0):
                    self.sync(full.iterator + slot, phase, True)
            completion = Uint32(0)
            if close != 0:
                completion = shared_address(accfull.iterator + acc)
            stage(
                (tmem + acc * 8, a0 + slot * 2048, x0 + xi * 128),
                (wsf + slot * 8, asf0 + slot * 64),
                (tmem + 256 + xi * 8, xsf0 + xi * 16, copy_scales),
                (Uint32(opens == 0), shared_address(empty.iterator + slot)),
                completion,
                kind="fc1",
                desc32=bool(getattr(self, "desc32", 0)),
            )
            cute.arch.sync_warp()
            if close != 0:
                self.signal(accmeta, accfull, acc, (Int32(0), tile, ks, flags))
                uses += 1
                acc = uses % 16
                if ks < hi - 1:  # empty use: the next segment reaches the same group
                    self.acquire(accempty, acc, uses)
                    self.signal(accmeta, accfull, acc, (Int32(6), tile, ks, flags), 2)
                    uses += 1
                    acc = uses % 16
            slot += 1
            if slot == stages:
                slot, phase = (Int32(0), phase ^ 1)
        return slot, phase, uses, xmask

    def hidden_slot(self, ordinal):
        """(buffer, barrier phase) of the `ordinal`-th hidden image."""
        if self.hbuf == 2:
            return ordinal & 1, ordinal >> 1 & 1
        return ordinal % self.hbuf, ordinal // self.hbuf & 1

    @cute.jit
    def single_job(self, ctx, state, unit, job):
        """Walk one TP16 FC2 tile with the same waits, MMAs and accumulator
        handoff as consume(), without loading redundant stage metadata.

        FC2_LATE (default 3): bit 1 moves the weight wait after setup, bit 2
        moves the hidden wait after descriptor setup and accumulator acquire.
        Every wait precedes stage(), the first operation using those operands.
        The item metadata was already acquired by consume_claimed()."""
        full, empty, accfull, accempty, hfull, hempty, accmeta = ctx[:7]
        a0, asf0, h0, hsf0, tmem = ctx[7:]
        slot, phase, uses, current, ordinal, hbuffer = state
        stages, wsf = (self.stages, tmem + 128)
        late: cutlass.Constexpr = int(getattr(self, "fc2_late", 0))
        if cutlass.const_expr(not (late & 1)):
            self.sync(full.iterator + slot, phase, True)
        copy_scales, release = (Uint32(0), Uint32(0))
        if unit != current:
            if current >= 0:
                release = shared_address(hempty.iterator + hbuffer)
            current = unit
            ordinal += 1
            hbuffer = self.hidden_slot(ordinal)[0]
            if cutlass.const_expr(not (late & 2)):
                self.sync(hfull.iterator + hbuffer, self.hidden_slot(ordinal)[1], True)
            copy_scales = Uint32(1)
        hd = h0 + hbuffer * (self.h_image_bytes // 16)
        hs = hsf0 + hbuffer * (self.h_scale_bytes // 16)
        sfbc = tmem + 128 + 8 * stages + hbuffer * self.w2_scale_columns
        acc = uses % 16
        self.acquire(accempty, acc, uses)
        if cutlass.const_expr(late & 2):
            if copy_scales != 0:
                self.sync(hfull.iterator + hbuffer, self.hidden_slot(ordinal)[1], True)
        if cutlass.const_expr(late & 1):
            self.sync(full.iterator + slot, phase, True)
        if cutlass.const_expr(STAMP != 0):
            if thread()[2] == 0:
                _stamp(76)  # FC2 job: hidden + weights acquired (last job)
        stage(
            (tmem + acc * 8, a0 + slot * 2048, hd),
            (wsf + slot * 8, asf0 + slot * 64),
            (sfbc, hs, copy_scales),
            (release, shared_address(empty.iterator + slot)),
            shared_address(accfull.iterator + acc),
            kind=self.fc2_kind,
            desc32=bool(getattr(self, "desc32", 0)),
        )
        cute.arch.sync_warp()
        tag = ordinal if self.grouped else Int32(0)  # the epilogue's unit rows entry
        self.signal(accmeta, accfull, acc, (Int32(1), unit, job, tag))
        uses += 1
        slot += 1
        if slot == stages:
            slot, phase = (Int32(0), phase ^ 1)
        return slot, phase, uses, current, ordinal, hbuffer

    @cute.jit
    def pack2_job(self, ctx, state, unit, job, n2: cutlass.Constexpr):
        """EXPBUILD2 PACK2: `single_job` for q32 FC2 tiles `job` (slot +0) and, if `n2`, `job` + 1 (slot +16 KB,
        weight scales at TMEM column + 4 from SMEM + 512) on two accumulators; the second tile's commit frees the slot."""
        full, empty, accfull, accempty, hfull, hempty, accmeta = ctx[:7]
        a0, asf0, h0, hsf0, tmem = ctx[7:]
        slot, phase, uses, current, ordinal, hbuffer = state
        stages, wsf = (self.stages, tmem + 128)
        copy_scales, release = (Uint32(0), Uint32(0))
        if unit != current:
            if current >= 0:
                release = shared_address(hempty.iterator + hbuffer)
            current = unit
            ordinal += 1
            hbuffer = ordinal & 1
            copy_scales = Uint32(1)
        hd = h0 + hbuffer * (self.h_image_bytes // 16)
        hs = hsf0 + hbuffer * (self.h_scale_bytes // 16)
        sfbc = tmem + 128 + 8 * stages + hbuffer * self.w2_scale_columns
        acc = uses % 16
        self.acquire(accempty, acc, uses)
        if copy_scales != 0:
            self.sync(hfull.iterator + hbuffer, ordinal >> 1 & 1, True)
        self.sync(full.iterator + slot, phase, True)
        free_slot = shared_address(empty.iterator + slot)
        free0 = Uint32(0)
        if cutlass.const_expr(n2 == 0):
            free0 = free_slot
        stage(
            (tmem + acc * 8, a0 + slot * 2048, hd),
            (wsf + slot * 8, asf0 + slot * 64),
            (sfbc, hs, copy_scales),
            (release, free0),
            shared_address(accfull.iterator + acc),
            kind=self.fc2_kind,
            desc32=bool(getattr(self, "desc32", 0)),
        )
        cute.arch.sync_warp()
        self.signal(accmeta, accfull, acc, (Int32(1), unit, job, Int32(0)))
        uses += 1
        if cutlass.const_expr(n2 != 0):
            acc = uses % 16
            self.acquire(accempty, acc, uses)
            cute.arch.sync_warp()  # stage() elects with a full mask: reconverge after signal's lane-0 branch
            stage(
                (tmem + acc * 8, a0 + slot * 2048 + (0 if PK2DBG & 2 else 1024), hd),
                (wsf + slot * 8 + (0 if PK2DBG & 4 else 4), asf0 + slot * 64 + (0 if PK2DBG & 4 else 32)),
                (sfbc, hs, Uint32(0)),
                (Uint32(0), free_slot),
                shared_address(accfull.iterator + acc),
                kind=self.fc2_kind,
                desc32=bool(getattr(self, "desc32", 0)),
            )
            cute.arch.sync_warp()
            self.signal(accmeta, accfull, acc, (Int32(1), unit, job + 1, Int32(0)))
            uses += 1
        slot += 1
        if slot == stages:
            slot, phase = (Int32(0), phase ^ 1)
        return slot, phase, uses, current, ordinal, hbuffer

    @cute.jit
    def pair_job(self, ctx, state, unit, job, tagged=False):
        """The MMA warp's three stages of FC2 tile pair `job` of `unit` (chunks
        0-1 of tiles 2 job and 2 job + 1, then chunk 2 of both); returns the state
        (slot, phase, accumulator uses, current unit, hidden ordinal, buffer).
        `tagged`: the published metadata carries the hidden ordinal."""
        full, empty, accfull, accempty, hfull, hempty, accmeta = ctx[:7]
        a0, asf0, h0, hsf0, tmem = ctx[7:]
        slot, phase, uses, current, ordinal, hbuffer = state
        stages, wsf = (self.stages, tmem + 128)
        copy_scales, release = (Uint32(0), Uint32(0))
        if unit != current:
            if current >= 0:
                release = shared_address(hempty.iterator + hbuffer)
            current = unit
            ordinal += 1
            hbuffer = ordinal & 1
            self.sync(hfull.iterator + hbuffer, ordinal >> 1 & 1, True)
            copy_scales = Uint32(1)
        hd = h0 + hbuffer * (self.h_image_bytes // 16)
        hs = hsf0 + hbuffer * (self.h_scale_bytes // 16)
        sfbc = tmem + 128 + 8 * stages + hbuffer * self.w2_scale_columns
        for t in cutlass.range_constexpr(2):  # chunks 0-1 of tile 2 job + t
            self.acquire(accempty, (uses + t) % 16, uses + t)
            self.sync(full.iterator + slot, phase, True)
            stage(
                (tmem + (uses + t) % 16 * 8, a0 + slot * 2048, hd),
                (wsf + slot * 8, asf0 + slot * 64),
                (sfbc, hs, copy_scales if t == 0 else Uint32(0)),
                (
                    release if t == 0 else Uint32(0),
                    shared_address(empty.iterator + slot),
                ),
                0,
                kind="fc2a",
            )
            slot += 1
            if slot == stages:
                slot, phase = (Int32(0), phase ^ 1)
        self.sync(full.iterator + slot, phase, True)
        released = shared_address(empty.iterator + slot)
        for t in cutlass.range_constexpr(2):  # chunk 2 of both tiles
            acc = (uses + t) % 16
            stage(
                (tmem + acc * 8, a0 + slot * 2048 + 1024 * t, hd + 128),
                (wsf + slot * 8 + 4 * t, asf0 + slot * 64 + 32 * t),
                (sfbc + 8, 0, 0),
                (0, released),
                shared_address(accfull.iterator + acc),
                kind="fc2b" if t else "fc2p",
            )
            cute.arch.sync_warp()
            tag = ordinal if tagged else 0
            self.signal(accmeta, accfull, acc, (Int32(1), unit, 2 * job + t, tag))
            cute.arch.sync_warp()
        uses += 2
        slot += 1
        if slot == stages:
            slot, phase = (Int32(0), phase ^ 1)
        return slot, phase, uses, current, ordinal, hbuffer

    @cute.jit
    def partials(self, workspace, values, tile, ranges, batch):
        """Publish non-owner fragments, or reduce the owner's remaining pieces."""
        ws, live = (workspace.iterator, 8 if self.grouped else batch)
        _, warp, lane, cta = thread()
        row = 32 * (warp & 3) + lane
        group = Int32(tile >= self.tiles * ranges[1, 0])
        start = (tile - self.tiles * ranges[group, 0]) * 14
        owner = start >= ranges[group, 2]
        if cutlass.const_expr(self.cf1 > 0):
            self.partials_cf1(values, start, owner, ranges[group, 1], live)
        else:
            if not owner:
                offset = self.ws_partial + ((Int64(group) * 160 + cta) * 1024 + row) * 4
                for t in cutlass.range_constexpr(self.width):
                    if t < live:
                        store_words(ws + offset + t * 512, (float_bits(values[t]),))
            else:
                peer, size = (cta + 1, ranges[group, 1])
                while (peer < self.grid) & (self.fcut(peer, size, self.grid) < start + 14):
                    if self.fcut(peer + 1, size, self.grid) != self.fcut(peer, size, self.grid):
                        source = ws + self.ws_partial
                        source += ((Int64(group) * 160 + peer) * 1024 + row) * 4
                        words = cute.make_rmem_tensor(self.width, Uint32)
                        ready = False
                        wd_t23 = wdog.start()
                        while not ready:
                            bad = False
                            for t in cutlass.range_constexpr(self.width):
                                words[t] = Uint32(0)
                                if t < live:
                                    words[t] = load_volatile(source + t * 512)[0]
                                    bad |= words[t] == Uint32(4294967295)
                            ready = cute.arch.vote_all_sync(not bad)
                            wdog.check(wd_t23, "moe.xtp16.partial_a", src=peer, seen=words[0], address=wdog.addr(source))
                        wdog.passed("moe.xtp16.partial_a")
                        for t in cutlass.range_constexpr(self.width):
                            if t < live:
                                values[t] += bits_float(words[t])
                                store_words(source + t * 512, (Uint32(4294967295),))
                        if cutlass.const_expr(STAMP != 0):
                            if lane == 0:
                                _stamp(63)  # static owner: a peer partial arrived (last)
                    peer += 1
        if cutlass.const_expr(STAMP != 0):
            if (lane == 0) & (not owner):
                _stamp(54)  # static non-owner: partial published (last)
        return owner

    @cute.jit
    def partials_cf1(self, values, start, owner, size, live):
        """CF1 `partials`: a non-owner stores its FP32 fragment into the owner's receive slot (its rank distance - 1)
        through DSMEM; the owner polls its own SMEM slots in peer order (the same FP32 adds as `partials`)."""
        _, warp, lane, cta = thread()
        row = 32 * (warp & 3) + lane
        cs: cutlass.Constexpr = self.cf1
        rank = cta % cs
        recv = shared_address(self._sm.iterator + self.off_recv) + Uint32(row * 4)
        if not owner:
            peer = rank - 1
            while peer * size // cs > start:
                peer -= 1
            base = recv + Uint32((rank - peer - 1) * 4096)
            for t in cutlass.range_constexpr(self.width):
                if t < live:
                    _st_cluster_u32(base + Uint32(t * 512), peer, float_bits(values[t]))
        else:
            peer = rank + 1
            while (peer < cs) & (peer * size // cs < start + 14):
                if (peer + 1) * size // cs != peer * size // cs:
                    source = recv + Uint32((peer - rank - 1) * 4096)
                    words = cute.make_rmem_tensor(self.width, Uint32)
                    ready = False
                    wd_t24 = wdog.start()
                    while not ready:
                        bad = False
                        for t in cutlass.range_constexpr(self.width):
                            words[t] = Uint32(0)
                            if t < live:
                                words[t] = _ld_shared_volatile(source + Uint32(t * 512))
                                bad |= words[t] == Uint32(4294967295)
                        ready = cute.arch.vote_all_sync(not bad)
                        wdog.check(wd_t24, "moe.xtp16.partial_b", src=peer, seen=words[0])
                    wdog.passed("moe.xtp16.partial_b")
                    for t in cutlass.range_constexpr(self.width):
                        if t < live:
                            values[t] += bits_float(words[t])
                    if cutlass.const_expr(STAMP != 0):
                        if lane == 0:
                            _stamp(63)  # CF1 owner: a peer partial arrived (last)
                peer += 1

    @cute.jit
    def store_hidden(self, sm, workspace, values, tile, parity, scalars):
        _, warp, lane, _ = thread()
        ew, eg = (warp & 3, (warp - 4) // 4)
        expert, chunk = (tile // self.tiles, tile % self.tiles)
        up = lane & 8 == 0
        h, maxima = (cute.make_rmem_tensor(self.width, Float32) for _ in range(2))
        if cutlass.const_expr(STAMP != 0):
            if (lane == 0) & (warp == 4):
                _stamp(70)  # store_hidden entry (last call, warp 4)
        shared_max = view(sm.iterator, self.off_misc + 884, Float32, 64)
        hreg: cutlass.Constexpr = (
            HREG > 0 and self.claimed and not self.grouped and hasattr(self, "off_hreg")
        )
        h_calls, h_count = (None, Int32(0))
        if cutlass.const_expr(hreg):
            # HREG (C2): the amax exchange alternates between two buffers by this warp's call parity (the group's
            # four warps store the same tiles in the same order), so no second group barrier guards its reuse;
            # the byte staging rows are warp-private.
            h_calls = view(sm.iterator, self.off_hreg + 256, Int32, 8)
            h_count = h_calls[warp - 4]
            h_off = Int32(self.off_misc + 884)
            if h_count & 1 == 1:
                h_off = Int32(self.off_hreg)
            shared_max = view(sm.iterator + h_off, 0, Float32, 64)
        if cutlass.const_expr(int(getattr(self, "shilp", 0))):
            # SHILP (design A): token-parallel SiTU. All 8 gate shuffles first, then every lane runs the same
            # per-value SiTU asm branch-free and the lower half's result is masked to +0 by bits (the served
            # `if up` made one reconvergent block per token, so the 8 dependent MUFU chains ran token-serially).
            # Same instructions per kept value, +0 elsewhere: bitwise.
            gates = cute.make_rmem_tensor(self.width, Float32)
            for t in cutlass.range_constexpr(self.width):
                gates[t] = cute.arch.shuffle_sync_bfly(values[t], 8)
            keep = Uint32((lane >> 3) & 1) - Uint32(1)  # all ones where up (lane & 8 == 0), else 0
            for t in cutlass.range_constexpr(self.width):
                h[t] = bits_float(Uint32(float_bits(situ(gates[t], values[t], *scalars))) & keep)
                maxima[t] = abs(h[t])
        else:
            for t in cutlass.range_constexpr(self.width):
                gate = cute.arch.shuffle_sync_bfly(values[t], 8)
                h[t] = situ(gate, values[t], *scalars) if up else Float32(0)
                maxima[t] = abs(h[t])
        for t in cutlass.range_constexpr(self.width):
            if cutlass.const_expr(HREDUX):
                maxima[t] = bits_float(_redux_max_u32(Uint32(float_bits(maxima[t]))))
            else:
                for off in cutlass.range_constexpr(5):
                    other = cute.arch.shuffle_sync_bfly(maxima[t], 1 << off)
                    maxima[t] = cute.arch.fmax(maxima[t], other)
            if lane == 0:
                shared_max[(eg * 4 + ew) * 8 + t] = maxima[t]
        group_barrier(eg)
        if cutlass.const_expr(STAMP != 0):
            if (lane == 0) & (warp == 4):
                _stamp(71)  # store_hidden: amax exchanged (group barrier 1)
        stage_base, scale_token = (self.off_misc + 3200 + (eg * 4 + ew) * 128, Int32(0))
        peers = cute.make_rmem_tensor(self.width, Float32)
        if cutlass.const_expr(int(getattr(self, "shilp", 0))):
            # SHILP: all 8 peer amax loads before the first staging byte store (the served loop ordered each LDS
            # behind the previous token's STS.U8, serializing 8 LDS round trips).
            for t in cutlass.range_constexpr(self.width):
                peers[t] = shared_max[(eg * 4 + (ew ^ 1)) * 8 + t]
        for t in cutlass.range_constexpr(self.width):
            if cutlass.const_expr(int(getattr(self, "shilp", 0))):
                peer = peers[t]
            else:
                peer = shared_max[(eg * 4 + (ew ^ 1)) * 8 + t]
            scale = mx_exponent(cute.arch.fmax(maxima[t], peer))
            if lane == t:
                scale_token = scale
            if up:
                bits = fp8_bits(h[t] * mx_rescale(scale))
                sm[stage_base + t * 16 + 2 * (lane % 8) + lane // 16] = bits
        cute.arch.sync_warp()
        if cutlass.const_expr(self.cf1 > 0):
            # CF1: the image bytes and scales straight into every cluster CTA's buffer `expert` (local unit), in the
            # SMEM layout `poll_hidden` would have copied, then every lane arrives on each CTA's hfull[expert].
            cs: cutlass.Constexpr = self.cf1
            hb = shared_address(sm.iterator + self.off_h) + Uint32(expert * self.h_image_bytes)
            sb = shared_address(sm.iterator + self.off_hsf) + Uint32(expert * self.h_scale_bytes)
            hf = shared_address(sm.iterator + self.off_misc + self.bar_hfull) + Uint32(expert * 8)
            if lane < 8:
                kc = 4 * chunk + ew
                data = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                if lane < self.width:
                    data = smem_words(sm.iterator + stage_base + lane * 16)
                dst = hb + Uint32(swizzled(kc, lane))
                for r in cutlass.range_constexpr(cs):
                    _st_cluster_v4(dst, r, data[0], data[1], data[2], data[3])
                if ew & 1 == 0:
                    blk = 2 * chunk + ew // 2
                    sdst = sb + Uint32((blk // 4) * 128 + lane * 16 + blk % 4)
                    for r in cutlass.range_constexpr(cs):
                        for rp in cutlass.range_constexpr(4):
                            _st_cluster_u8(sdst + Uint32(4 * rp), r, Uint32(scale_token))
            if cutlass.const_expr(CF1_FLAG):
                pass  # data-as-flag: warp 2 of each CTA polls its own SMEM bytes (`poll_local_hidden`)
            else:
                _fence_proxy_async_all()
            cute.arch.sync_warp()
            if (lane == 0) & (not CF1_FLAG):
                # one cluster-scope release for the warp's stores (bar.warp.sync orders the lanes' stores before
                # it), then one relaxed arrival per cluster CTA (hfull counts 4 warps x tiles)
                _fence_cluster()
                for r in cutlass.range_constexpr(cs):
                    _arrive_cluster_relaxed(hf, r)
        else:
            if lane < 8:
                kc, data = (4 * chunk + ew, (Uint32(0), Uint32(0), Uint32(0), Uint32(0)))
                if lane < self.width:
                    data = smem_words(sm.iterator + stage_base + lane * 16)
                image = self.image(workspace, parity, expert)
                store_words(image + swizzled(kc, lane), data)
                if ew & 1 == 0:
                    byte = view(image, 0, Uint8, self.h_compact_bytes)
                    value = Uint8(scale_token)
                    byte[self.h_image_bytes + lane * 16 + 2 * chunk + ew // 2] = value
        if cutlass.const_expr(hreg):
            cute.arch.sync_warp()
            if lane == 0:
                h_calls[warp - 4] = h_count + 1
            cute.arch.sync_warp()
        else:
            group_barrier(eg)
        if cutlass.const_expr(STAMP != 0):
            if (lane == 0) & (warp == 4):
                _stamp(72)  # store_hidden: image stored (group barrier 2)
        if cutlass.const_expr(
            int(getattr(self, "fc2_ready", 0)) == 1
            and self.claimed
            and not self.grouped
        ):
            # FC2_READY: after the group's four warps stored this tile's hidden columns,
            # one lane counts the tile;
            # the unit's last tile appends it to the ready list (a scheduling hint: FC2
            # still polls the image).
            if (ew == 0) & (lane == 0):
                rbase = workspace.iterator + self.ws_ready + Int64(parity) * 2048
                old_count = Int32(claim(rbase + expert * 4, 1))
                if old_count == Int32(self.tiles - 2):
                    index = Int32(claim(rbase + 512, 1)) + 1
                    store_words(
                        rbase + 1024 + index * 4, (Uint32(expert),), scope="gpu"
                    )

    @cute.jit
    def segment(self, sm, workspace, values, tile_sum, tile, c, batch, parity, scalars):
        """`claimed`: one FC1 K segment of `tile` (flags `c`, bit 2 the tile's first
        segment, bit 3 its last) into the tile's running sum, in segment order: the
        same FP32 adds as the static owner's `partials` (live token columns only);
        the last segment stores the hidden."""
        live = 8 if self.grouped else batch
        if c & 4 != 0:
            for t in cutlass.range_constexpr(self.width):
                tile_sum[t] = values[t]
        else:
            for t in cutlass.range_constexpr(self.width):
                if t < live:
                    tile_sum[t] += values[t]
        if cutlass.const_expr(self.split_items()):
            # SPLIT2: a split half's last segment (flag 16): the owner (flag 64) adds
            # the other half's stored sum
            # and stores the hidden; the other half stores its sum. One `store_hidden`
            # site.
            store = c & 8
            if c & 16 != 0:
                if cutlass.const_expr(STAMP != 0):  # 224 / 225 (+2 owner): half exchange entry / exit (last, warp 4)
                    if (thread()[2] == 0) & (thread()[1] == 4):
                        _stamp(Int32(224) + Int32(2 * ((c >> 6) & 1)))
                store = self.half_exchange(workspace, tile_sum, tile, c, batch)
                if cutlass.const_expr(STAMP != 0):
                    if (thread()[2] == 0) & (thread()[1] == 4):
                        _stamp(Int32(225) + Int32(2 * ((c >> 6) & 1)))
            if store != 0:
                self.store_hidden(sm, workspace, tile_sum, tile, parity, scalars)
        else:
            if c & 8 != 0:
                self.store_hidden(sm, workspace, tile_sum, tile, parity, scalars)

    @cute.jit
    def half_exchange(self, workspace, tile_sum, tile, c, batch):
        """SPLIT2 (`segment`, a split half's last segment, its sum in `tile_sum`): the
        other half (flag 64 clear)
        stores its FP32 sum (live token columns), returns 0; the owner (flag 64, the
        half expected to end last)
        polls the other's words until none is the sentinel 0xFFFFFFFF (`partials`'
        protocol; the workspace starts as
        0xFF bytes), adds them (A + B: the whole tile's last add, commutative in IEEE
        FP32), re-arms them and
        returns 1 (store the hidden)."""
        live = batch
        _, warp, lane, _ = thread()
        row = 32 * (warp & 3) + lane
        region = (
            workspace.iterator + self.ws_split_part + (Int64(tile) * 1024 + row) * 4
        )
        store = Int32(0)
        if c & 64 == 0:
            for t in cutlass.range_constexpr(self.width):
                if t < live:
                    store_words(region + t * 512, (float_bits(tile_sum[t]),))
        else:
            store = Int32(1)
            words = cute.make_rmem_tensor(self.width, Uint32)
            ready = False
            wd_t25 = wdog.start()
            while not ready:
                bad = False
                for t in cutlass.range_constexpr(self.width):
                    words[t] = Uint32(0)
                    if t < live:
                        words[t] = load_volatile(region + t * 512)[0]
                        bad |= words[t] == Uint32(4294967295)
                ready = cute.arch.vote_all_sync(not bad)
                wdog.check(wd_t25, "moe.xtp16.partial_c", seen=words[0], address=wdog.addr(region))
            wdog.passed("moe.xtp16.partial_c")
            for t in cutlass.range_constexpr(self.width):
                if t < live:
                    tile_sum[t] += bits_float(words[t])
                    store_words(region + t * 512, (Uint32(4294967295),))
        return store

    def pair(self, t, slot):
        """Expanded row of unit row `t`: its pair (grouped), or token t's `slot`."""
        return Int64(slot) if self.grouped else Int64(t) * 16 + slot

    @cute.jit
    def fc2(
        self, sm, workspace, output, values, unit, tile, ranges, ordinal=None, quad=None
    ):
        """Rows of `unit`: slots of tokens 0..7, or grouped pair indices (`ordinal`:
        the claimed engine's ring entry)."""
        _, warp, lane, _ = thread()
        if cutlass.const_expr(STAMP != 0):
            if (lane == 0) & (warp == 4):
                _stamp(73)  # fc2 epilogue entry (last call, warp 4)
        lite: cutlass.Constexpr = (
            FC2LITE and self.publish_on and not self.grouped and ordinal is None
        )
        if cutlass.const_expr(lite):
            slot_words = view(sm.iterator, self.off_misc + 2176, Uint32, 256)
            packed = (slot_words[2 * unit], slot_words[2 * unit + 1])
            quadrant = warp & 3 if quad is None else quad
            # Staged word 4 p + j of this warp's 16 comes from lane 2 p + (j >> 1) + 16
            # (j & 1) (see below).
            index = 4 * ((lane & 7) >> 1) + (lane & 1) * 2 + (lane >> 4)
            base = (
                workspace.iterator
                + self.ws_stage
                + (Int64(tile) * 64 + quadrant * 16 + index) * 4
            )
            for t in cutlass.range_constexpr(self.width):
                byte = packed[t // 4] >> (8 * (t % 4)) & Uint32(255)
                if byte < Uint32(128):  # the token's slot (>= 0) of this unit
                    partner = cute.arch.shuffle_sync_down(values[t], 8)
                    staged = pack_pair(values[t], partner, policy="stage")
                    if lane & 8 == 0:
                        store_words(
                            base + (Int64(t) * 16 + Int64(byte)) * 7168, (staged,)
                        )
        # The T8 claimed scheduler has the same per-unit slot table as dyn16.
        fast: cutlass.Constexpr = (
            FC2FAST
            and (self.dyn16 or getattr(self, "claimed_epilogue", 0) & 1)
            and self.publish_on
            and not self.grouped
            and ordinal is None
            and not lite
            and self.width == 8
        )
        if cutlass.const_expr(fast):
            f_w0, f_w1, f_present = self.fc2_slotmeta(sm, unit)
            f_q = lane & 3
            f_column = tile * 64 + (warp & 3 if quad is None else quad) * 16 + 4 * f_q
            while f_present != Uint32(0):
                f_t = _ctz(f_present)
                f_present &= f_present - Uint32(1)
                if cutlass.const_expr(getattr(self, "epi_pick", 0)):
                    f_value = _pick8_tree(f_t, *(values[k] for k in range(8)))
                else:
                    f_value = _pick8(f_t, *(values[k] for k in range(8)))
                f_byte = (f_w1 if f_t >= Uint32(4) else f_w0) >> (
                    (f_t & Uint32(3)) * Uint32(8)
                ) & Uint32(255)
                f_other = cute.arch.shuffle_sync_down(f_value, 8)
                f_word = pack_pair(f_value, f_other, policy="stage")
                f_words = [shuffle(f_word, f_s + 2 * f_q) for f_s in (0, 16, 1, 17)]
                f_row = (Int64(f_t) * 16 + Int64(f_byte)) * 1792 + f_column
                if lane < 4:
                    store_words(workspace.iterator + self.ws_stage + f_row * 4, f_words)
        epi1: cutlass.Constexpr = (
            EPI1 > 0
            and not lite
            and not fast
            and ordinal is None
            and not self.grouped
            and not self.publish_on
            and FOLD in (0, 3)
            and self.width == 8
        )
        if cutlass.const_expr(epi1):
            # EPI1 (C3): the unit's 8 slot bytes in one 8-byte read, the 8 partner shuffles back to back, then the
            # stores (or FOLD=3 red.v2 pairs). Same values, same destinations: rows bitwise.
            e_sw = view(sm.iterator, self.off_misc + 2176, Uint32, 256)
            e_w0, e_w1 = (e_sw[2 * unit], e_sw[2 * unit + 1])
            e_other = cute.make_rmem_tensor(8, Float32)
            for t in cutlass.range_constexpr(8):
                e_other[t] = cute.arch.shuffle_sync_down(values[t], 8)
            e_q = warp & 3 if quad is None else quad
            e_col = tile * 128 + e_q * 32 + 4 * (lane % 8) + lane // 8
            e_base = Int64(output.iterator.toint())
            for t in cutlass.range_constexpr(8):
                e_byte = ((e_w1 if t >= 4 else e_w0) >> (8 * (t % 4))) & Uint32(255)
                if e_byte < Uint32(128):
                    e_slot = Int32(e_byte)
                    if cutlass.const_expr(FOLD == 3):
                        _wi = Int32(t * 8) + e_slot // 2
                        _wa = shuffle(self._fold_w[0], _wi & 31)
                        _wb = shuffle(self._fold_w[1], _wi & 31)
                        _ww = _wa
                        if _wi >= 32:
                            _ww = _wb
                        _fw3 = bits_float(Uint32(_ww) << 16)
                        if e_slot % 2 == 1:
                            _fw3 = bits_float(Uint32(_ww) & Uint32(4294901760))
                        if lane & 8 == 0:
                            _fp = unpack_bf16(Uint32(bf16x2(values[t], e_other[t])))
                            _red_v2(e_base + (Int64(t) * 3584 + e_col) * 4, _fw3 * _fp[0], _fw3 * _fp[1])
                    else:
                        if lane & 8 == 0:
                            dst = output.iterator + self.pair(t, e_slot) * 3584 + e_col
                            store_words(dst, (bf16x2(values[t], e_other[t]),))
        if cutlass.const_expr(not lite and not fast and not epi1):
            if cutlass.const_expr(ordinal is not None):
                slots = view(sm.iterator, self.at_ring, Int16, 128)
                unit = ordinal & 15
            elif cutlass.const_expr(self.grouped):
                slots = self.tables(sm)[1]
                unit = self.local(ranges, unit, 1, Int32(unit >= ranges[1, 0]))
            else:
                slots = view(sm.iterator, self.off_misc + 2176, Int8, 1024)
            for t in cutlass.range_constexpr(self.width):
                slot = Int32(slots[unit * 8 + t])
                if slot >= 0:
                    other = cute.arch.shuffle_sync_down(values[t], 8)
                    if cutlass.const_expr(FOLD == 3):  # warp-uniform weight pick
                        _wi = Int32(t * 8) + slot // 2
                        _wa = shuffle(self._fold_w[0], _wi & 31)
                        _wb = shuffle(self._fold_w[1], _wi & 31)
                        _ww = _wa
                        if _wi >= 32:
                            _ww = _wb
                        _fw3 = bits_float(Uint32(_ww) << 16)
                        if slot % 2 == 1:
                            _fw3 = bits_float(Uint32(_ww) & Uint32(4294901760))
                    if cutlass.const_expr(self.publish_on):
                        # Stage row [token, slot]: lane q < 4 stores this warp's
                        # 8q..8q+7.
                        word, q = pack_pair(values[t], other, policy="stage"), lane & 3
                        words = [shuffle(word, s + 2 * q) for s in (0, 16, 1, 17)]
                        row = (
                            self.pair(t, slot) * 1792
                            + tile * 64
                            + (warp & 3 if quad is None else quad) * 16
                        )
                        stage = workspace.iterator + self.ws_stage + (row + 4 * q) * 4
                        if lane < 4:
                            store_words(stage, words)
                    elif cutlass.const_expr(FOLD == 2):
                        # v4 fold: lane L < 8 owns columns 4 L .. 4 L + 3 of this warp's 32
                        # (served column map: lane l holds column 4 (l % 8) + l // 8).
                        _fb = Int64(output.iterator.toint())
                        _fw = bf16(Uint32(_ld_u16(_fb + FOLD_W + (Int64(t) * 16 + slot) * 2)))
                        _fv = Float32(unpack_bf16(Uint32(bf16x2(values[t], values[t])))[0])
                        _q = [cute.arch.shuffle_sync(_fv, (lane & 7) + 8 * k) for k in range(4)]
                        _fc = tile * 128 + (warp & 3 if quad is None else quad) * 32 + 4 * (lane & 7)
                        if lane < 8:
                            _red_v4(_fb + (Int64(t) * 3584 + _fc) * 4,
                                    _fw * _q[0], _fw * _q[1], _fw * _q[2], _fw * _q[3])
                    elif lane & 8 == 0:
                        column = (
                            tile * 128
                            + (warp & 3 if quad is None else quad) * 32
                            + 4 * (lane % 8)
                            + lane // 8
                        )
                        if cutlass.const_expr(FOLD == 1 or FOLD == 3):
                            _fb = Int64(output.iterator.toint())
                            if cutlass.const_expr(FOLD == 3):
                                _fw = _fw3
                            else:
                                _fw = bf16(Uint32(_ld_u16(_fb + FOLD_W + (Int64(t) * 16 + slot) * 2)))
                            _fp = unpack_bf16(Uint32(bf16x2(values[t], other)))
                            _fd = _fb + (Int64(t) * 3584 + column) * 4
                            _red_f32(_fd, _fw * _fp[0])
                            _red_f32(_fd + 4, _fw * _fp[1])
                        else:
                            dst = output.iterator + self.pair(t, slot) * 3584 + column
                            store_words(dst, (bf16x2(values[t], other),))

    @cute.jit
    def fc2_slotmeta(self, sm, unit):
        slots = view(sm.iterator, self.off_misc + 2176, Uint32, 256)
        w0, w1 = (slots[2 * unit], slots[2 * unit + 1])
        present = Uint32(0)
        if cutlass.const_expr(getattr(self, "epi_mask", 0)):
            present = _slot_mask(w0, w1)
        else:
            for k in cutlass.range_constexpr(8):
                src = w0 if k < 4 else w1
                present |= ((src >> (8 * (k % 4) + 7) & Uint32(1)) ^ Uint32(1)) << k
        return w0, w1, present

    @cute.jit
    def finalize(self, workspace, weights, batch, box, prefetched=None):
        """Each epilogue warp polls (and re-arms) the 16 staged rows of its 64-column
        lines and multicasts their weighted sum into latent slot (parity, rank) of the
        [3, TP, STEP_CAP, 3584] mailbox (two-shot: pushes every 8 columns to their
        owner); lines stride over every CTA's epilogue warps."""
        _, warp, lane, cta = thread()
        first_line = cta * 8 + warp - 4
        if cutlass.const_expr(FINALIZE_SPREAD and self.dyn16):
            first_line = (warp - 4) * self.grid + cta
        for line in range(first_line, batch * 56, self.grid * 8):
            token, column = line // 56, line % 56 * 64
            source = workspace.iterator + self.ws_stage
            source += (Int64(token) * 16 * 1792 + column // 2 + lane) * 4
            words = cute.make_rmem_tensor(16, Uint32)
            direct: cutlass.Constexpr = BF16_FINALIZE and self.dyn16
            gain_bits = view(weights.iterator, 0, Uint16, self.capacity * 16)
            gains = prefetched
            if cutlass.const_expr(prefetched is None):
                gains = cute.make_rmem_tensor(16, Uint32 if direct else Float32)
                # routing weights read before the poll, not after
                if cutlass.const_expr(self.hoist):
                    for slot in cutlass.range_constexpr(16):
                        if cutlass.const_expr(direct):
                            gains[slot] = Uint32(gain_bits[token * 16 + slot])
                        else:
                            gains[slot] = Float32(weights[token * 16 + slot])
            ready = False
            if cutlass.const_expr(POLL2 > 0):
                other = cute.make_rmem_tensor(16, Uint32)
                for slot in cutlass.range_constexpr(16):
                    words[slot] = load_volatile(source + slot * 7168)[0]
                _sleep(POLL2)
                for slot in cutlass.range_constexpr(16):
                    other[slot] = load_volatile(source + slot * 7168)[0]
                from_other = Int32(0)
                wd_t26 = wdog.start()
                while not ready:
                    bad = False
                    for slot in cutlass.range_constexpr(16):
                        bad |= words[slot] == Uint32(4294967295)
                    ready = cute.arch.vote_all_sync(not bad)
                    if not ready:
                        for slot in cutlass.range_constexpr(16):
                            words[slot] = load_volatile(source + slot * 7168)[0]
                        bad = False
                        for slot in cutlass.range_constexpr(16):
                            bad |= other[slot] == Uint32(4294967295)
                        ready = cute.arch.vote_all_sync(not bad)
                        if ready:
                            from_other = Int32(1)
                        else:
                            for slot in cutlass.range_constexpr(16):
                                other[slot] = load_volatile(source + slot * 7168)[0]
                    wdog.check(wd_t26, "moe.xtp16.fin_other", seen=words[0], address=wdog.addr(source))
                wdog.passed("moe.xtp16.fin_other")
                if from_other == 1:
                    for slot in cutlass.range_constexpr(16):
                        words[slot] = other[slot]
            if cutlass.const_expr(FIN_NARROW and POLL2 == 0):
                # Bit s of `done`: all 32 words of slot s are published (warp-uniform);
                # only the others reload.
                done = Uint32(0)
                words.fill(Uint32(0))
                wd_t27 = wdog.start()
                while done != Uint32(65535):
                    # predicated loads: no branch between them
                    for slot in cutlass.range_constexpr(16):
                        words[slot] = _poll_word(
                            source + slot * 7168,
                            (done >> slot) & Uint32(1),
                            words[slot],
                        )
                    mask = Uint32(0)
                    for slot in cutlass.range_constexpr(16):
                        mask |= Uint32(words[slot] != Uint32(4294967295)) << slot
                    done = _redux_and(mask)
                    wdog.check(wd_t27, "moe.xtp16.fin_a", want=done, seen=words[0], address=wdog.addr(source))
                wdog.passed("moe.xtp16.fin_a")
                ready = True
            wd_t28 = wdog.start()
            while not ready:
                bad = False
                for slot in cutlass.range_constexpr(16):
                    words[slot] = load_volatile(source + slot * 7168)[0]
                    bad |= words[slot] == Uint32(4294967295)
                ready = cute.arch.vote_all_sync(not bad)
                wdog.check(wd_t28, "moe.xtp16.fin_b", seen=words[0], address=wdog.addr(source))
            wdog.passed("moe.xtp16.fin_b")
            low, high = Float32(0), Float32(0)
            for slot in cutlass.range_constexpr(16):
                if cutlass.const_expr(not FIN_PUBFIRST):
                    store_words(source + slot * 7168, (Uint32(4294967295),))
                weight = gains[slot]
                if cutlass.const_expr(not self.hoist and prefetched is None):
                    if cutlass.const_expr(direct):
                        weight = Uint32(gain_bits[token * 16 + slot])
                    else:
                        weight = Float32(weights[token * 16 + slot])
                if cutlass.const_expr(direct):
                    if cutlass.const_expr(prefetched is not None):
                        weight = float_bits(weight) >> 16
                    low, high = _weighted_bf16_pair(words[slot], weight, low, high)
                else:
                    low = fma(bf16(words[slot]), weight, low)
                    high = fma(bf16(words[slot], True), weight, high)
            word = pack_pair(low, high, policy="latent")
            packed = [shuffle(word, 4 * (lane & 7) + i) for i in range(4)]
            if lane < 8:
                if cutlass.const_expr(self.publish == "twoshot"):
                    push(*box, token, column + 8 * lane, packed)
                else:
                    mc, parity, rank = box
                    offset = (parity * self.pub_tp + rank) * STEP_CAP + token
                    offset = offset * 3584 + column
                    offset += 8 * lane
                    multicast_words(mc + Int64(offset) * 2, packed)
            if cutlass.const_expr(FIN_PUBFIRST):
                # word 0 of slot 0 of this line
                line_base = workspace.iterator + self.ws_stage
                line_base += (Int64(token) * 16 * 1792 + column // 2) * 4
                for i in cutlass.range_constexpr(4):
                    # slot rows 7168 B apart
                    rearm = line_base + (4 * i + (lane >> 3)) * 7168 + (lane & 7) * 16
                    store_words(rearm, (Uint32(4294967295),) * 4)

    @cute.jit
    def final_line(
        self, workspace, weights, line, box, sleep_ns: cutlass.Constexpr = 0
    ):
        """FIN3 / FINCLAIM: `finalize` of one line by the calling warp. The first round
        loads the 16 staged
        words, later rounds only the slots not yet published (predicated loads,
        `sleep_ns` apart); the line
        is multicast, then re-armed (4 x 16-byte stores)."""
        lane = thread()[2]
        token, column = line // 56, line % 56 * 64
        base = (
            workspace.iterator
            + self.ws_stage
            + (Int64(token) * 16 * 1792 + column // 2) * 4
        )
        source = base + lane * 4
        # The token's 16 BF16 routing weights as two 16-byte loads; BF16 -> FP32 is the
        # exact 16-bit shift.
        gain_words = view(weights.iterator, 0, Uint32, self.capacity * 8)
        g_lo = load_words(gain_words.iterator + token * 8, count=4, mutable=True)
        g_hi = load_words(gain_words.iterator + token * 8 + 4, count=4, mutable=True)
        gains = cute.make_rmem_tensor(16, Float32)
        for slot in cutlass.range_constexpr(16):
            g_word = (g_lo if slot < 8 else g_hi)[slot // 2 % 4]
            gains[slot] = bits_float(
                g_word << 16 if slot % 2 == 0 else g_word & Uint32(4294901760)
            )
        words = cute.make_rmem_tensor(16, Uint32)
        words.fill(Uint32(0))
        done = Uint32(0)
        wd_t29 = wdog.start()
        while done != Uint32(65535):
            for slot in cutlass.range_constexpr(16):
                words[slot] = _poll_word(
                    source + slot * 7168, (done >> slot) & Uint32(1), words[slot]
                )
            mask = Uint32(0)
            for slot in cutlass.range_constexpr(16):
                mask |= Uint32(words[slot] != Uint32(4294967295)) << slot
            done = _redux_and(mask)
            if cutlass.const_expr(sleep_ns > 0):
                if done != Uint32(65535):
                    _sleep(sleep_ns)
            wdog.check(wd_t29, "moe.xtp16.fin_c", want=done, seen=words[0], address=wdog.addr(source))
        wdog.passed("moe.xtp16.fin_c")
        if cutlass.const_expr(STAMP != 0):
            if lane == 0:
                _stamp(136 + thread()[1] - 4)  # EXPERTS-8: the line's 16 staged words seen, per warp
        low, high = Float32(0), Float32(0)
        for slot in cutlass.range_constexpr(16):
            low = fma(bf16(words[slot]), gains[slot], low)
            high = fma(bf16(words[slot], True), gains[slot], high)
        word = pack_pair(low, high, policy="latent")
        packed = [shuffle(word, 4 * (lane & 7) + i) for i in range(4)]
        if lane < 8:
            mc, parity, rank = box
            offset = (parity * self.pub_tp + rank) * STEP_CAP + token
            offset = offset * 3584 + column + 8 * lane
            multicast_words(mc + Int64(offset) * 2, packed)
        if cutlass.const_expr(STAMP != 0):
            if lane == 0:
                _stamp(144 + thread()[1] - 4)  # EXPERTS-8: line multicast issued, per warp
        for i in cutlass.range_constexpr(4):
            # slot rows 7168 B apart
            rearm = base + (4 * i + (lane >> 3)) * 7168 + (lane & 7) * 16
            store_words(rearm, (Uint32(4294967295),) * 4)

    @cute.jit
    def finalize3(self, workspace, weights, batch, box):
        """FIN3 (warp 3): lines cta, cta + grid, ..."""
        cta = thread()[3]
        for line in range(cta, batch * 56, self.grid):
            self.final_line(workspace, weights, line, box, FIN3_SLEEP)

    @cute.jit
    def finalize_claimed(self, workspace, weights, batch, box):
        """FINCLAIM: this warp's claim of a final line. Epilogue warp w = warp - 4
        claims from counter w
        (ws_lines + 128 w: one 128 B line each, -1 between calls; the grid's last
        claimer of a counter re-arms
        it), so each counter takes `grid` claims per call; claim k of counter w is line
        8 (55 - k) + w (the
        late tokens' lines go to the earliest-finishing warps)."""
        _, warp, lane, _ = thread()
        counter = workspace.iterator + self.ws_lines + (warp - 4) * 128
        got = claim_if(counter, lane)
        k = Int32(shuffle(got, 0)) + 1  # the counter is -1 between calls
        # the grid's last claim of this counter: re-arm it
        if (k == self.grid - 1) & (lane == 0):
            store_words(counter, (Uint32(4294967295),), scope="gpu")
        line = (batch * 7 - 1 - k) * 8 + warp - 4
        if cutlass.const_expr(STAMP != 0):
            if lane == 0:
                _stamp(128 + warp - 4)  # EXPERTS-8: line claimed, per warp
                _stamp(152 + warp - 4, Int64(k) + Int64(1))
        if k < batch * 7:
            self.final_line(workspace, weights, line, box, FINSLEEP)

    @cute.jit
    def final_lines2(self, workspace, weights, line0, line1, box):
        """`final_line` of two lines by the calling warp, their loads and polls
        interleaved (polled together);
        same sums, packing, multicast and re-arm per line."""
        lane = thread()[2]
        gains = cute.make_rmem_tensor(32, Float32)
        words = cute.make_rmem_tensor(32, Uint32)
        words.fill(Uint32(0))
        gain_words = view(weights.iterator, 0, Uint32, self.capacity * 8)
        bases = []
        for q in cutlass.range_constexpr(2):
            line = line0 if q == 0 else line1
            token, column = line // 56, line % 56 * 64
            bases.append(
                workspace.iterator
                + self.ws_stage
                + (Int64(token) * 16 * 1792 + column // 2) * 4
            )
            g_lo = load_words(gain_words.iterator + token * 8, count=4, mutable=True)
            g_hi = load_words(
                gain_words.iterator + token * 8 + 4, count=4, mutable=True
            )
            for slot in cutlass.range_constexpr(16):
                g_word = (g_lo if slot < 8 else g_hi)[slot // 2 % 4]
                gains[16 * q + slot] = bits_float(
                    g_word << 16 if slot % 2 == 0 else g_word & Uint32(4294901760)
                )
        done = Uint32(0)
        wd_t30 = wdog.start()
        while done != Uint32(4294967295):
            for q in cutlass.range_constexpr(2):
                for slot in cutlass.range_constexpr(16):
                    b = 16 * q + slot
                    words[b] = _poll_word(
                        bases[q] + lane * 4 + slot * 7168,
                        (done >> b) & Uint32(1),
                        words[b],
                    )
            mask = Uint32(0)
            for b in cutlass.range_constexpr(32):
                mask |= Uint32(words[b] != Uint32(4294967295)) << b
            done = _redux_and(mask)
            wdog.check(wd_t30, "moe.xtp16.fin32", want=done, seen=words[0])
        wdog.passed("moe.xtp16.fin32")
        mc, parity, rank = box
        for q in cutlass.range_constexpr(2):
            line = line0 if q == 0 else line1
            token, column = line // 56, line % 56 * 64
            low, high = Float32(0), Float32(0)
            for slot in cutlass.range_constexpr(16):
                low = fma(bf16(words[16 * q + slot]), gains[16 * q + slot], low)
                high = fma(bf16(words[16 * q + slot], True), gains[16 * q + slot], high)
            word = pack_pair(low, high, policy="latent")
            packed = [shuffle(word, 4 * (lane & 7) + i) for i in range(4)]
            if lane < 8:
                offset = (parity * self.pub_tp + rank) * STEP_CAP + token
                offset = offset * 3584 + column + 8 * lane
                multicast_words(mc + Int64(offset) * 2, packed)
        for q in cutlass.range_constexpr(2):
            for i in cutlass.range_constexpr(4):
                # slot rows 7168 B apart
                rearm = bases[q] + (4 * i + (lane >> 3)) * 7168 + (lane & 7) * 16
                store_words(rearm, (Uint32(4294967295),) * 4)

    @cute.jit
    def finalize_stay(self, workspace, weights, batch, box, stay, parity, k=None):
        """STAYFIN: FINCLAIM's lines, taken only by CTAs on stay SMs (outside the MoE
        tail's cluster slots),
        so CTAs elsewhere exit after their epilogue and the tail's clusters can launch
        while the stay CTAs
        finish. Epilogue warp w claims line pairs from counter (parity, w) until its 7 B
        lines run out: claim
        k = lines 8 (7 B - 1 - 2k) + w and 8 (7 B - 2 - 2k) + w (FINCLAIM's order, two
        at a time, polled
        together). The counters are -1 between calls; `rearm` resets the other
        parity's."""
        _, warp, lane, _ = thread()
        w = warp - 4
        if stay != 0:
            counter = workspace.iterator + self.ws_fin2 + parity * 1024 + w * 128
            pairs = batch * 7 // 2
            if cutlass.const_expr(k is None):  # else claimed at the epilogue's start
                # the counter is -1 between calls
                k = Int32(shuffle(claim_if(counter, lane), 0)) + 1
            while k < pairs:
                top = batch * 7 - 1 - 2 * k
                self.final_lines2(
                    workspace, weights, top * 8 + w, (top - 1) * 8 + w, box
                )
                k = Int32(shuffle(claim_if(counter, lane), 0)) + 1

    @cute.jit
    def epilogue(
        self, sm, workspace, output, tmem, ranges, batch, parity, scalars, ahead=None
    ):
        _, warp, lane, cta = thread()
        ew, eg = (warp & 3, (warp - 4) // 4)
        stayfin: cutlass.Constexpr = (
            bool(getattr(self, "stayfin", 0)) and self.publish_on and self.claimed
        )
        stay = Int32(1)
        k0 = None
        # this SM's stay flag, loaded while the warp waits for its first accumulator
        if cutlass.const_expr(stayfin):
            stay = view(workspace.iterator, self.ws_stay, Int32, 256)[Int32(_smid())]
            if cutlass.const_expr(int(getattr(self, "stayfin", 0)) >= 2):
                # STAYFIN=2: a stay warp claims its first line pair now, so at its end
                # it polls at once
                k0 = Int32(-1)
                if stay != 0:
                    fc = (
                        workspace.iterator
                        + self.ws_fin2
                        + parity * 1024
                        + (warp - 4) * 128
                    )
                    k0 = Int32(shuffle(claim_if(fc, lane), 0)) + 1
        gains = None
        if cutlass.const_expr(self.publish_on and self.early_weights):
            gains = cute.make_rmem_tensor(16, Float32)
            gains.fill(0)
            line = cta * 8 + warp - 4
            if cutlass.const_expr(FINALIZE_SPREAD and self.dyn16):
                line = (warp - 4) * self.grid + cta
            if line < batch * 56:
                for slot in cutlass.range_constexpr(16):
                    gains[slot] = Float32(output[(line // 56) * 16 + slot])
        if cutlass.const_expr(FOLD >= 3):
            # FOLD 3: the [8, 16] BF16 routing weights (64 words) in two registers per
            # lane, loaded at entry (off the epilogue tail)
            _fb0 = Int64(output.iterator.toint()) + FOLD_W
            self._fold_w = (_ld_u32(_fb0 + lane * 4), _ld_u32(_fb0 + (lane + 32) * 4))
        if cutlass.const_expr(
            HREG > 0 and self.claimed and not self.grouped and hasattr(self, "off_hreg")
        ):
            hcnt = view(sm.iterator, self.off_hreg + 256, Int32, 8)
            if lane == 0:  # HREG: this warp's store_hidden call count
                hcnt[warp - 4] = Int32(0)
        full = view(sm.iterator, self.off_misc + self.bar_accfull, Uint64, 16)
        empty = view(sm.iterator, self.off_misc + self.bar_accempty, Uint64, 16)
        meta = view(sm.iterator, self.off_misc + 600, Int32, 64)
        acc, phase, ended = (eg, Int32(0), False)
        tile_sum = None
        if cutlass.const_expr(self.claimed):  # an FC1 tile's sum over its segments
            tile_sum = cute.make_rmem_tensor(self.width, Float32)
        xq: cutlass.Constexpr = (
            XQ
            and self.tp == 16
            and self.capacity <= 8
            and not self.grouped
            and not self.claimed
        )
        # XQ: FC2 accumulators handed from the quadrant-1 warp to the quadrant-3 warp
        handed = Int32(0)
        xbase = shared_address(sm.iterator + self.off_xq) + Uint32(
            eg * 2048 + lane * 16
        )
        while not ended:
            self.sync(full.iterator + acc, phase, True)
            kind, a, b = (meta[4 * acc], meta[4 * acc + 1], meta[4 * acc + 2])
            if cutlass.const_expr(self.claimed):
                c = meta[4 * acc + 3]
            if kind == 2:
                ended = True
            else:
                raw = load_tmem(tmem + (Uint32(32 * ew) << 16) + acc * 8, 8)
                values = cute.make_rmem_tensor(self.width, Float32)
                for t in cutlass.range_constexpr(self.width):
                    values[t] = raw[t]
                fence_tmem(before=True)
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(empty.iterator + acc)
                acc += 2
                if acc >= 16:
                    acc -= 16
                    phase ^= 1
                if cutlass.const_expr(self.claimed):
                    if kind == 0:
                        work = (tile_sum, a, c, batch, parity, scalars[:4])
                        self.segment(sm, workspace, values, *work)
                        if cutlass.const_expr(STAMP != 0):
                            if lane == 0:
                                _stamp(57)
                                _stamp(176 + warp - 4)  # EXPERTS-8: last FC1 segment, per warp
                    elif kind == 1:  # 6: an empty use between a tile's segments
                        ordinal = c if self.grouped else None
                        if cutlass.const_expr(STAMP != 0):
                            if lane == 0:
                                _stamp(184 + warp - 4)  # EXPERTS-8: last FC2 epilogue entry, per warp
                        self.fc2(sm, workspace, output, values, a, b, ranges, ordinal)
                        if cutlass.const_expr(STAMP != 0):
                            if lane == 0:
                                _stamp(58)
                                _stamp(160 + warp - 4)  # EXPERTS-8: last FC2 epilogue end, per warp
                elif kind == 0:
                    if cutlass.const_expr(STAMP != 0):
                        if lane == 0:
                            _stamp(60)  # static: last FC1 accumulator read (this CTA)
                    if self.partials(workspace, values, a, ranges, batch):
                        self.store_hidden(sm, workspace, values, a, parity, scalars[:4])
                        if cutlass.const_expr(STAMP != 0):
                            if lane == 0:
                                _stamp(59)  # static: last hidden stored (owner)
                elif cutlass.const_expr(xq):
                    par = handed & 1
                    buf = xbase + par * 1024
                    # hand the raw rows to the quadrant-3 warp (named barriers 8-11
                    # full, 12-15 free)
                    if ew == 1:
                        if handed >= 2:
                            _bar_sync(12 + eg * 2 + par, 64)
                        _sts4(buf, *(float_bits(values[t]) for t in range(4)))
                        _sts4(buf + 512, *(float_bits(values[t]) for t in range(4, 8)))
                        _bar_arrive(8 + eg * 2 + par, 64)
                    else:
                        self.fc2(sm, workspace, output, values, a, b, ranges)
                        if ew == 3:
                            _bar_sync(8 + eg * 2 + par, 64)
                            lo, hi = (_lds4(buf), _lds4(buf + 512))
                            _bar_arrive(12 + eg * 2 + par, 64)
                            moved = cute.make_rmem_tensor(8, Float32)
                            for t in cutlass.range_constexpr(4):
                                moved[t] = bits_float(lo[t])
                                moved[t + 4] = bits_float(hi[t])
                            self.fc2(
                                sm, workspace, output, moved, a, b, ranges, None, 1
                            )
                    handed += 1
                else:
                    self.fc2(sm, workspace, output, values, a, b, ranges)
                    if cutlass.const_expr(STAMP != 0):
                        if lane == 0:
                            _stamp(58)  # static: last FC2 epilogue (this CTA)
        if cutlass.const_expr(STAMP != 0):
            if lane == 0:
                _stamp(41 + warp - 4)
        if cutlass.const_expr(self.exit_early()):
            fence_tmem(before=True)
            # this warp's TMEM reads are done (warp 3 frees TMEM)
            _bar_arrive(6, self.bar6())
        if cutlass.const_expr(
            TAILTOUCH and ahead is not None and self.publish_on and self.dyn16
        ):
            finals = (batch * 56 + 7) // 8  # CTAs with finalize lines
            if cta >= finals:
                ctas = self.grid - finals
                worker = lane * (ctas * 8) + (cta - finals) * 8 + warp - 4
                dummy = shared_address(sm.iterator + self.off_dummy)
                self.touch_share(ahead, PREFETCH_ROWS, dummy, worker, ctas * 256)
        claimed_lines: cutlass.Constexpr = (
            FINCLAIM
            and (self.dyn16 or getattr(self, "claimed_epilogue", 0) & 2)
            # ws_steal: counters
            and not FIN3
            and STEAL16 == 0
        )
        split: cutlass.Constexpr = bool(getattr(self, "splitfin", SPLITFIN)) and (
            self.dyn16 or self.claimed
        )
        if cutlass.const_expr(
            self.publish_on and claimed_lines and not split and stayfin
        ):
            self.finalize_stay(workspace, output, batch, scalars[4:], stay, parity, k0)
        if cutlass.const_expr(
            self.publish_on and claimed_lines and not split and not stayfin
        ):
            self.finalize_claimed(workspace, output, batch, scalars[4:])
            if cutlass.const_expr(STAMP != 0):
                if lane == 0:
                    _stamp(49 + warp - 4)
        if cutlass.const_expr(
            self.publish_on
            and not claimed_lines
            and not (FIN3 and self.dyn16)
            and not split
        ):
            self.finalize(workspace, output, batch, scalars[4:], gains)
        if cutlass.const_expr(xq):
            # match the quadrant-3 warp's last frees (clean named-barrier state at exit)
            if ew == 1:
                if handed >= 2:
                    _bar_sync(12 + eg * 2 + (handed & 1), 64)
                if handed >= 1:
                    _bar_sync(12 + eg * 2 + (handed - 1 & 1), 64)

    def start_knob(self, bit):
        """STARTPATH (claimed T8, not grouped) bits. 512 (default): load and quantize
        one round at a time.
        256: warps 2-11 load only x round 0 (stages 0-4) right after route; rounds 1-2
        (stages 5-13) load once
        round 0 is quantized. 0 loads all rounds up front."""
        return (
            self.claimed
            and not self.grouped
            and bool(int(getattr(self, "startpath", 0)) & bit)
        )

    def warm_burst(self):
        """K31EXP_WARMBURST applies (same scope as PLANDIRECT, exclusive with it, serial burst only)."""
        return (
            WARMBURST > 0
            and PLANDIRECT == 0
            and BURSTPAR == 0
            and bool(self.claimed)
            and not self.grouped
            and self.capacity > 2
            and self.cf1 == 0
            and self.fast_start(3)
            and not self.overlay
            and int(getattr(self, "first_warm", 0)) == 0
            and int(getattr(self, "first_direct", 0)) == 0
            and int(getattr(self, "burst_gap", 0)) == 0
        )

    def plan_direct(self):
        """K31EXP_PLANDIRECT applies: PLAN on the claimed (not grouped) walker with FASTFIRST 2-4, no CF1 /
        direct / warm first-stage variants."""
        return (
            PLANDIRECT > 0
            and PLAN > 0
            and bool(self.claimed)
            and not self.grouped
            and self.capacity > 2
            and self.cf1 == 0
            and (self.fast_start(2) or self.fast_start(3))
            and int(getattr(self, "first_warm", 0)) == 0
            and int(getattr(self, "first_direct", 0)) == 0
            and int(getattr(self, "fastfirst", 0)) != 1
        )

    def fast_start(self, mode=0):
        """FASTFIRST (claimed T8, not grouped): 1 = `fast_first` (warp 0 alone, before
        `route`); 2 = warp 0
        requests its first item's early stages right after `route`, ahead of the
        partition, the PDL trigger
        and `stream_claimed`'s preamble (`early_after_route`). `mode` 0: either."""
        value = (
            int(getattr(self, "fastfirst", 0))
            if self.claimed and not self.grouped
            else 0
        )
        # FASTFIRST=4 is 3 plus the MMA warp's early first-stage prologue (`walk_tile`)
        if mode == 3:
            return value in (3, 4)
        return value != 0 if mode == 0 else value == mode

    def exit_early(self):
        """EARLY_EXIT (claimed T8, walked): TMEM is freed by warp 3 once the MMA warp
        and the epilogue warps are done
        with it (named barrier 6, 320 threads), before the finalize; then every warp
        exits on its own (no CTA-wide
        teardown barrier behind the last finalize line)."""
        return (
            self.claimed
            and not self.grouped
            and self.walked
            and not self.atmem
            and not self.two
            and bool(getattr(self, "early_exit", 0))
        )

    @cute.jit
    def __call__(self, *args):
        launch(
            self.kernel,
            args,
            self.grid,
            512
            if self.atmem
            else 416
            if self.extra_ahead()
            else 32 * (self.mma2_warp_index() + 1)
            if self.mma2_on()
            else 384,
            cluster=self.cf1 if self.cf1 else 1,
        )

    @cute.jit
    def initialize(self, sm, maps, batch):
        tid, _, _ = cute.arch.thread_idx()
        barriers = view(sm.iterator, self.off_misc, Uint64, 65)
        tmem_base = view(sm.iterator, self.off_misc + 856, Uint32, 1)
        if tid == 0:
            receive = range(528, 533) if self.capacity == 4 else ()
            for i in (*range(65), *receive):
                acc = 2 * self.stages
                count = 1 if not acc <= i < acc + 32 else 2 if i < acc + 16 else 4
                count = batch * 8 if acc + 36 <= i < acc + 50 else count
                if self.cf1 and not CF1_FLAG and acc + 32 <= i < acc + 34:
                    count = 4 * self.tiles  # CF1: one arrival per owner warp (4 per tile)
                if self.grouped and i < self.stages:
                    count = 33
                if self.two and (self.stages <= i < acc or acc + 34 <= i < acc + 36):
                    # empty: issuing warp's commit + the other MMA warp; hempty: both
                    # warps' commits
                    count = 2
                cute.arch.mbarrier_init(barriers.iterator + i, count)
            if cutlass.const_expr(SPLITMMA):
                prepared = view(
                    sm.iterator, self.off_misc + PREP_OFF, Uint64, self.stages
                )
                for i in cutlass.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(prepared.iterator + i, 1)
            if cutlass.const_expr(self.hbuf != 2):
                hidden = view(
                    sm.iterator, self.off_misc + self.bar_hfull, Uint64, 2 * self.hbuf
                )
                for i in cutlass.range_constexpr(2 * self.hbuf):
                    cute.arch.mbarrier_init(hidden.iterator + i, 1)
            if cutlass.const_expr(
                self.steal or self.dynamic or bool(self.claimed) or self.dyn16
            ):
                queue = view(sm.iterator, self.off_misc + self.bar_queue, Uint64, 16)
                for i in cutlass.range_constexpr(16):
                    cute.arch.mbarrier_init(queue.iterator + i, 1)
            if cutlass.const_expr(self.claimed):  # decoded items full [2], started
                items = view(sm.iterator, self.off_misc + self.CLAIM_BARS, Uint64, 3)
                for i in cutlass.range_constexpr(3):
                    cute.arch.mbarrier_init(items.iterator + i, 1)
                if cutlass.const_expr(
                    int(getattr(self, "claim_depth", 1)) == 2 and not self.grouped
                ):
                    items2 = view(
                        sm.iterator, self.off_misc + self.CLAIM_BARS2, Uint64, 4
                    )
                    for i in cutlass.range_constexpr(3):
                        cute.arch.mbarrier_init(items2.iterator + i, 1)
                    # started counter
                    store_shared_words(
                        shared_address(items2.iterator + 3), (Uint32(0), Uint32(0))
                    )
            if cutlass.const_expr(FIN3 and self.dyn16 and self.publish_on):
                fin3 = view(sm.iterator, self.off_misc + FIN3_BAR, Uint64, 1)
                cute.arch.mbarrier_init(fin3.iterator, 1)
            if cutlass.const_expr(self.pipe):
                issued = view(
                    sm.iterator, self.off_misc + ISSUED_OFF, Uint64, self.stages
                )
                for i in cutlass.range_constexpr(self.stages):
                    cute.arch.mbarrier_init(issued.iterator + i, 1)
            if cutlass.const_expr(self.mma2_on()):
                hand = view(sm.iterator, self.off_misc + self.MMA2_H1, Uint64, 2)
                cute.arch.mbarrier_init(hand.iterator, 1)
                cute.arch.mbarrier_init(hand.iterator + 1, 1)
            if cutlass.const_expr(self.atmem):
                abars = view(
                    sm.iterator, self.off_misc + ATMEM_BAR, Uint64, 2 * ATMEM_BUFS
                )
                for i in cutlass.range_constexpr(ATMEM_BUFS):
                    # a_ready: one arrival per converter warp
                    cute.arch.mbarrier_init(abars.iterator + i, 4)
                    # afree: the MMA commit
                    cute.arch.mbarrier_init(abars.iterator + ATMEM_BUFS + i, 1)
            cute.arch.mbarrier_init_fence()
            if cutlass.const_expr(self.overlay):
                ready = view(sm.iterator, self.off_misc + self.bar_xfree, Uint64, 1)
                cute.arch.mbarrier_init(ready.iterator, 1)
                cute.arch.mbarrier_init_fence()
            acquire_tensormap(maps.iterator)
            acquire_tensormap(maps.iterator + 128)
            if cutlass.const_expr(self.paired):
                acquire_tensormap(maps.iterator + 640)
        if tid // 32 == 3:
            cute.arch.alloc_tmem(512, tmem_base.iterator)
            cute.arch.relinquish_tmem_alloc_permit()
        if cutlass.const_expr(not self.grouped):
            self.clear_x(sm, tid, batch)
        cute.arch.fence_proxy("async.shared", space="cta")
        return tmem_base

    @cute.jit
    def clear_x(self, sm, tid, batch):
        """Zero the padded token rows and the scale image (capacity <= 8)."""
        zero = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
        for i in range(tid, (8 - batch) * 224, 384):
            token, chunk = (batch + i // 224, i % 224)
            store_shared_words(sm.iterator + swizzled(chunk, token, self.off_x), zero)
        xsf = sm.iterator + self.off_xsf
        for i in range(tid, 224, 384):
            store_shared_words(xsf + (i >> 3) * 128 + (i & 7) * 16, zero)

    @cute.jit
    def rearm(self, workspace, call_count):
        """Re-arm the other parity's images: all 128, or the last grouped call's."""
        _, _, lane, cta = thread()
        items: cutlass.Constexpr = 128 * self.h_compact_bytes // 16
        lo, hi = (cta * items // self.grid, (cta + 1) * items // self.grid)
        if cutlass.const_expr(self.grouped):
            last = view(workspace.iterator, self.ws_calls + 640, Int32, 2)
            used = max(last[call_count & 1 ^ 1], 0) * (self.h_compact_bytes // 16)
            lo, hi = (cta * used // self.grid, (cta + 1) * used // self.grid)
        other = self.image(workspace, call_count & 1 ^ 1, 0)
        for i in range(lo + lane, hi, 32):
            store_words(other + i * 16, (Uint32(4294967295),) * 4)
        if cutlass.const_expr(
            int(getattr(self, "ahead_pre2", 0)) > 0
            and self.claimed
            and not self.grouped
        ):
            # AHEAD_PRE2: the other parity's chunk counter back to -1
            if (cta == 0) & (lane == 0):
                store_words(
                    workspace.iterator + self.ws_pre + Int64(call_count & 1 ^ 1) * 128,
                    (Uint32(4294967295),),
                )
        if cutlass.const_expr(
            bool(getattr(self, "stayfin", 0)) and self.publish_on and self.claimed
        ):
            # STAYFIN: the other parity's 8 line counters (and STAYCUT's item counter)
            # back to -1
            if cta == 0:
                if lane < 8:
                    store_words(
                        workspace.iterator
                        + self.ws_fin2
                        + Int64(call_count & 1 ^ 1) * 1024
                        + lane * 128,
                        (Uint32(4294967295),),
                    )
                if lane == 9:
                    store_words(
                        workspace.iterator
                        + self.ws_fin2
                        + 2048
                        + Int64(call_count & 1 ^ 1) * 128,
                        (Uint32(4294967295),),
                    )
        if cutlass.const_expr(
            getattr(self, "fc2_ready", 0) and self.claimed and not self.grouped
        ):
            # FC2_READY: the other parity's counters, count and list back to -1
            if cta == 0:
                rother = (
                    workspace.iterator
                    + self.ws_ready
                    + Int64(call_count & 1 ^ 1) * 2048
                )
                for i in cutlass.range_constexpr(4):
                    store_words(
                        rother + (i * 32 + lane) * 16, (Uint32(4294967295),) * 4
                    )
        if cutlass.const_expr(self.dyn16 and getattr(self, "ahead_hold", 0) > 0):
            # AHEAD_HOLD: the other parity's producer counter
            if (cta == 0) & (lane == 0):
                store_words(
                    workspace.iterator + self.ws_claim + 8 + 4 * (call_count & 1 ^ 1),
                    (Uint32(4294967295),),
                )
        if cutlass.const_expr(self.steal or (self.dyn16 and STEAL16 > 0)):
            # Every one of the 160 counters: grids change with the batch.
            base = self.ws_steal + 640 * (call_count & 1 ^ 1)
            counters = view(workspace.iterator, base, Int32, 160)
            if lane == 0:
                counters[cta] = Int32(-1)
                if cta < 160 - self.grid:
                    counters[self.grid + cta] = Int32(-1)

    @cute.kernel
    def kernel(self, args):
        if cutlass.const_expr(self.extra_ahead()):
            # Warp 12 has no routing, SMEM, or TMEM duties. It may still be issuing
            # hints when FrontWide completes: the original twelve warps use an
            # explicit 384-thread barrier and never wait for this warp. Only the
            # immutable ahead table is read here, before griddepcontrol.wait.
            if thread()[1] == 12:
                if thread()[3] < int(getattr(self, "ahead_w12_ctas", 136)):
                    self.prefetch_lines(args[-1], thread()[2], 32)
            else:
                self.kernel_body(args)
        elif cutlass.const_expr(self.mma2_on()):
            # one allocation for all 13 warps
            sm = alloc(cutlass.utils.SmemAllocator(), Uint8, self.smem_bytes, 1024)
            if thread()[1] == self.mma2_warp_index():
                self.mma2_warp(args, sm)
            elif thread()[1] < 12:
                self.kernel_body(args, sm)
        else:
            self.kernel_body(args)

    @cute.jit
    def kernel_body(self, args, sm_pre=None):
        x, ids, maps, w13_scales, w2_scales, workspace, output, batch, *scalars = args
        table = None
        if cutlass.const_expr(self.prefetch):
            table, scalars = scalars[-1], scalars[:-1]
            shared_table = None
            if cutlass.const_expr(self.shpf):
                shared_table, table = table, scalars[-1]
                scalars = scalars[:-1]
        tid, warp, lane, cta = thread()
        if cutlass.const_expr(sm_pre is not None):
            sm = sm_pre
        else:
            sm = alloc(cutlass.utils.SmemAllocator(), Uint8, self.smem_bytes, 1024)
        if cutlass.const_expr(STAMP != 0):
            if tid == 0:
                _stamp(0)
        tmem_base = self.initialize(sm, maps, batch)
        self._ws = workspace
        self._sm = sm
        if cutlass.const_expr(not self.grouped and not self.plan_direct()):
            self.clear_table(sm)
        if cutlass.const_expr(self.claimed and not self.grouped):
            distinct_table = view(sm.iterator, self.off_misc + 1140, Int32, 128)
            if tid == 0:  # the decode's first run in a launch, before the wait
                one, tiles = (Int32(1), Int32(self.tiles))
                work = (one, tiles, tiles, one, one, distinct_table, one, None)
                self.decode(sm, Int32(0), *work)
        if cutlass.const_expr(self.claimed and self.grouped):
            zero = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
            marked: cutlass.Constexpr = self.experts * max(self.capacity, 16) // 16
            for i in range(tid, marked, 384):  # `claimed_units`' token marks
                store_shared_words(sm.iterator + i * 16, zero)
            cute.arch.sync_threads()
            # A routeless pass of the grouping and of an FC1 item's decode before the
            # dependency wait (measured faster in A/B): early-released launches run it
            # behind routing. Its outputs are rewritten after it.
            self.claimed_units(sm, ids, workspace, Int32(0))
            if warp == 0:
                units = view(sm.iterator, self.at_units, Int16, self.claim_cap)
                rows = view(
                    sm.iterator, self.off_misc + self.CLAIM_QUEUE + 16, Int16, 8
                )
                one = Int32(1)
                self.decode(
                    sm,
                    Int32(0),
                    one,
                    Int32(self.tiles),
                    Int32(self.tiles),
                    one,
                    one,
                    units,
                    Int32(0),
                    rows,
                )
        dummy, sinks = (None, None)
        if cutlass.const_expr(AHEAD_LD or SHPF_LD):
            dummy = shared_address(sm.iterator + self.off_dummy)
        tma_sink = (AHEAD_TMA or SHPF_TMA) and self.prefetch
        if cutlass.const_expr(tma_sink):
            # One mbarrier per sinking pass (shared rows, ahead rows), 32 lane arrivals
            # each.
            sink_bars = view(sm.iterator, self.off_dummy + 64, Uint64, 2)
            if (warp == PFWARP) & (lane == 0):
                cute.arch.mbarrier_init(sink_bars.iterator, 32)
                cute.arch.mbarrier_init(sink_bars.iterator + 1, 32)
                cute.arch.mbarrier_init_fence()
            cute.arch.sync_warp()
            sink_dst = shared_address(sm.iterator + self.off_sink)
            sinks = [
                (
                    sink_dst,
                    shared_address(sink_bars.iterator + i),
                    sink_bars.iterator + i,
                )
                for i in range(2)
            ]
        start_sink = None
        if cutlass.const_expr(
            AHEAD_SINK_START > 0 and self.prefetch and self.ahead_early and self.dyn16
        ):
            start_bar = view(sm.iterator, self.off_dummy + 64, Uint64, 2)
            if (warp == 3) & (lane == 0):
                cute.arch.mbarrier_init(start_bar.iterator + 1, 32)
                cute.arch.mbarrier_init_fence()
            cute.arch.sync_warp()
            start_sink = (
                shared_address(sm.iterator + self.off_sink),
                shared_address(start_bar.iterator + 1),
                start_bar.iterator + 1,
            )
        if cutlass.const_expr(self.prefetch and self.shpf):
            if (warp == PFWARP) & (cta < self.pf_ctas):
                self.prefetch_rows(
                    shared_table,
                    2,
                    dummy if SHPF_LD else None,
                    sinks[0] if SHPF_TMA else None,
                )
                cute.arch.sync_warp()
        pre2: cutlass.Constexpr = (
            int(getattr(self, "ahead_pre2", 0)) > 0
            and self.prefetch
            and self.claimed
            and not self.grouped
        )
        if cutlass.const_expr(pre2):
            # AHEAD_PRE2: this call's parity is the previous call's per-CTA counter
            if warp == 3:
                calls = view(workspace.iterator, self.ws_counter, Int32, 160)
                pcount = workspace.iterator + self.ws_pre + Int64(calls[cta] & 1) * 128
                self.prefetch_claimed(
                    table,
                    pcount,
                    2,
                    int(self.ahead_pre2),
                    int(getattr(self, "ahead_pre2_sleep", 0)),
                )
                cute.arch.sync_warp()
        if cutlass.const_expr(self.prefetch and self.ahead_early):
            if (warp == PFWARP) & (cta < self.pf_ctas):
                self.prefetch_rows(
                    table,
                    PREFETCH_ROWS,
                    dummy if AHEAD_LD else None,
                    sinks[1] if AHEAD_TMA else None,
                )
                cute.arch.sync_warp()
        warm_first: cutlass.Constexpr = (
            self.fast_start(4) and int(getattr(self, "first_warm", 0)) > 0
        )
        if cutlass.const_expr(warm_first):
            # Finish the cooperative table clear before warp 0's dry ranking.
            self.cta_sync()
            if warp == 0:
                self.warm_first(sm, ids, maps, w13_scales, batch)
        if cutlass.const_expr(self.cf1 > 0):
            # CF1: receive slots to the sentinel, then every cluster CTA's barriers and slots are set before any
            # peer writes them (in the prologue, overlapped with the previous kernel under PDL)
            cf_recv = sm.iterator + self.off_recv
            cf_ones = (Uint32(4294967295),) * 4
            for i in range(tid, CF1_PEERS * 256, 384):
                store_shared_words(cf_recv + i * 16, cf_ones)
            if cutlass.const_expr(CF1_FLAG):
                for i in range(tid, 2 * self.h_image_bytes // 16, 384):
                    store_shared_words(sm.iterator + self.off_h + i * 16, cf_ones)
                for i in range(tid, 2 * self.h_scale_bytes // 16, 384):
                    store_shared_words(sm.iterator + self.off_hsf + i * 16, cf_ones)
            _cluster_sync()
        wb: cutlass.Constexpr = self.warm_burst()
        if cutlass.const_expr(wb):
            if warp == 0:
                wb_pf = maps if cutlass.const_expr(int(getattr(self, "first_pf", 0)) >= 20) else None
                wb_counters = view(workspace.iterator, self.ws_counter, Int32, 160)
                wb_experts = view(sm.iterator, self.off_misc + 1140, Int32, 128)
                wb_distinct = Int32(128)
                for wb_it in cutlass.range(2, unroll=1):
                    if wb_it == 1:
                        cute.arch.griddepcontrol_wait()
                        if cutlass.const_expr(STAMP != 0):
                            if lane == 0:
                                _stamp(1)
                                _stamp(90, _clock64())
                        if cutlass.const_expr(PLAN > 0):
                            wb_distinct = self.route_plan(sm, ids, wb_counters, batch, wb_pf)[0]
                        else:
                            wb_distinct = self.route(sm, ids, wb_counters, batch, None, wb_pf)[0]
                    self.early_after_route(
                        sm, maps, w13_scales, wb_experts, wb_distinct, None, Int32(wb_it)
                    )
            else:
                cute.arch.griddepcontrol_wait()
        else:
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(STAMP != 0 and not wb):
            if tid == 0:
                _stamp(1)
                _stamp(90, _clock64())  # EXPERTS-6 head clock stamps 90-99 (SM cycles)
        if cutlass.const_expr(
            self.prefetch and self.dyn16 and getattr(self, "ahead_wait", 0) > 0
        ):
            if warp == 4:
                self.prefetch_head(table, PREFETCH_ROWS, self.ahead_wait)
        counters = view(workspace.iterator, self.ws_counter, Int32, 160)
        if cutlass.const_expr(self.grouped):
            # Images and rearm alternate over grouped calls; ``x`` is the plan.
            routed = view(sm.iterator, self.off_misc + 1140, Int32, 3)
            if cutlass.const_expr(self.claimed):
                self.claimed_units(sm, ids, workspace, batch)
            elif cutlass.const_expr(self.listed):
                self.list_windows(sm, workspace, ids)
            elif cutlass.const_expr(self.pregrouped):
                self.fetch_windows(sm, workspace)
            else:
                self.group(sm, ids, workspace, batch)
                self.windows(sm, self.partition(routed[0], cta))
            # Retire the routing scratch's generic accesses before weight-ring reuse.
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_threads()
            distinct, call_count, generation = (routed[0], routed[1], routed[2])
            experts = self.tables(sm)[0]
            if cutlass.const_expr(self.claimed):
                experts = view(sm.iterator, self.at_units, Int16, self.claim_cap)
        else:
            layout = cute.make_layout((self.rounds, 4, 4), stride=(16, 4, 1))
            raw_x = cute.make_rmem_tensor(layout, Uint32)
            if cutlass.const_expr(XEARLY):
                if (warp >= 2) & (warp < 12):
                    self.load_x(x, raw_x, batch)
            # XEARLY0: warps 4..11 (not 2-3, whose threads load ids in `route`) issue
            # their x round-0 loads before
            # the route; warps 2-3 load theirs after it; every warp quantizes round 0
            # after the route.
            xearly0: cutlass.Constexpr = (
                int(getattr(self, "xearly0", 0)) > 0
                and not XEARLY
                and self.start_knob(512)
            )
            if cutlass.const_expr(xearly0):
                if (warp >= 4) & (warp < 12):
                    self.load_x(x, raw_x, batch, 0, 1)
            direct_first: cutlass.Constexpr = (
                self.fast_start(4)
                and not warm_first
                and int(getattr(self, "first_direct", 0)) > 0
            )
            first_pf: cutlass.Constexpr = int(getattr(self, "first_pf", 0))
            if cutlass.const_expr(
                self.fast_start(4) and first_pf > 0 and first_pf < 20
            ):
                # Only a cache hint: leave the original shared-memory ring,
                # route barriers and five-stage first burst unchanged.
                pflim = Int32(16 * self.tiles)
                if cutlass.const_expr(first_pf >= 10):
                    pflim = (batch - 8) * Int32(16 * self.tiles)
                if (warp == 0) & (cta < pflim):
                    first = Int32(ids[cta // self.tiles])
                    with cute.arch.elect_one():
                        for ks in cutlass.range_constexpr(first_pf % 10):
                            self.pf13(maps.iterator,
                                first * self.w13_rows + cta % self.tiles * 128,
                                Int32(2 * ks),
                            )
            direct_loop: cutlass.Constexpr = direct_first and int(
                getattr(self, "first_direct", 0)
            ) in (2, 12)
            dlim = Int32(16 * self.tiles)
            if cutlass.const_expr(int(getattr(self, "first_direct", 0)) in (9, 12, 13)):
                dlim = (batch - 8) * Int32(16 * self.tiles)
            if cutlass.const_expr(direct_loop):
                # One route site and one early-fetch site. Direct CTAs fetch then
                # route; all others route then fetch. Every CTA's threads take
                # the same phase order, preserving the route's CTA barriers.
                experts = view(sm.iterator, self.off_misc + 1140, Int32, 128)
                for phase in cutlass.range(2, unroll=1):
                    if (phase == 0) != (cta < dlim):
                        self.route(sm, ids, counters, batch)
                    elif warp == 0:
                        count = Int32(16)
                        if cta >= dlim:
                            count = view(sm.iterator, self.off_misc + 860, Int32, 1)[0]
                        if cta < self.tiles * count:
                            first = Int32(0)
                            if cta < dlim:
                                first = Int32(ids[cta // self.tiles])
                            else:
                                first = Int32(experts[cta // self.tiles])
                            self.early_after_route(
                                sm, maps, w13_scales, experts, count, first
                            )
                distinct = view(sm.iterator, self.off_misc + 860, Int32, 1)[0]
                call_count = view(sm.iterator, self.off_misc + 864, Int32, 1)[0]
                self._ready_parity = call_count & 1
            elif cutlass.const_expr(direct_first):
                # Token 0's 16 distinct ids are exactly the first 16 units of
                # route's stable deduplication. Their first 48 FC1 tiles need no
                # ranking to start fetching. The route table is outside the ring.
                if (warp == 0) & (cta < dlim):
                    self.early_after_route(sm, maps, w13_scales, ids, Int32(16))
            warp0_ids = None
            if cutlass.const_expr(self.fast_start(1)):
                warp0_ids = Int32(-1)
                if warp == 0:
                    warp0_ids = self.fast_first(sm, ids, maps, w13_scales, batch)
            if cutlass.const_expr(not direct_loop):
                pf_maps = maps if cutlass.const_expr(first_pf >= 20) else None
                if cutlass.const_expr(self.plan_direct()):
                    if cutlass.const_expr(STAMP != 0 and PLANDIRECT == 2):
                        # PLANDIRECT=2 (probe): warp 0 lane 0 times one st/ld.shared, one mbarrier test and one
                        # global load right after the wait (stamps 106-109)
                        if (warp == 0) & (lane == 0):
                            meta_w = shared_address(sm.iterator + self.off_meta) + Uint32(4 * (4 * self.stages - 1))
                            _stamp(106, _clock64())
                            v_probe = _probe_sts_lds(meta_w, Uint32(0))
                            _stamp(107, _clock64() + Uint64(v_probe))
                            fb = view(sm.iterator, self.off_misc, Uint64, 1)
                            t_probe = _test_parity(shared_address(fb.iterator), Int32(1))
                            _stamp(108, _clock64() + Uint64(t_probe & Uint32(0)))
                            g_probe = _ld_g32(Int64(ids.iterator.toint()) + 8)
                            _stamp(109, _clock64() + Uint64(g_probe & Uint32(0)))
                    if warp == 0:
                        pb = Int64(ids.iterator.toint())
                        d_direct = Int32(_ld_g32(pb))
                        e_direct = Int32(_ld_g32(pb + 4 + Int64(cta // self.tiles) * 4))
                        self.early_after_route(
                            sm, maps, w13_scales, None, d_direct, e_direct
                        )
                if cutlass.const_expr(wb):
                    if warp != 0:
                        if cutlass.const_expr(PLAN > 0):
                            self.route_plan(sm, ids, counters, batch, pf_maps)
                        else:
                            self.route(sm, ids, counters, batch, None, pf_maps)
                    experts = view(sm.iterator, self.off_misc + 1140, Int32, 128)
                    distinct = view(sm.iterator, self.off_misc + 860, Int32, 1)[0]
                    call_count = view(sm.iterator, self.off_misc + 864, Int32, 1)[0]
                elif cutlass.const_expr(
                    PLAN > 0
                    and (bool(self.claimed) or self.cf1 > 0)
                    and not self.grouped
                    and self.capacity > 2
                ):
                    distinct, call_count, experts = self.route_plan(
                        sm, ids, counters, batch, pf_maps
                    )
                else:
                    distinct, call_count, experts = self.route(
                        sm, ids, counters, batch, warp0_ids, pf_maps
                    )
                # FC2_READY's list parity (= the hidden images')
                self._ready_parity = call_count & 1
            if cutlass.const_expr(STAMP != 0):
                if tid == 0:
                    _stamp(67)  # route returned (tid 0)
            if cutlass.const_expr(self.cf1 > 0):
                # CF1: this cluster's units c, c + G, ... (route's unit and slot tables compacted in place, one thread)
                cf_units = view(sm.iterator, self.off_misc + 1140, Int32, 128)
                cf_slots = view(sm.iterator, self.off_misc + 2176, Uint32, 256)
                cf_count = view(sm.iterator, self.off_misc + 860, Int32, 1)
                if tid == 0:
                    cf_n = Int32(0)
                    cf_u = cta // self.cf1
                    while cf_u < distinct:
                        cf_units[cf_n] = cf_units[cf_u]
                        cf_slots[2 * cf_n] = cf_slots[2 * cf_u]
                        cf_slots[2 * cf_n + 1] = cf_slots[2 * cf_u + 1]
                        cf_n += 1
                        cf_u += self.grid // self.cf1
                    cf_count[0] = cf_n
                self.cta_sync()
                distinct = cf_count[0]
            if cutlass.const_expr(
                (self.fast_start(2) or self.fast_start(3))
                and not warm_first
                and not direct_loop
                and not self.plan_direct()
                and not wb
            ):
                if warp == 0:
                    if cutlass.const_expr(direct_first):
                        if cta >= dlim:
                            self.early_after_route(
                                sm, maps, w13_scales, experts, distinct
                            )
                    else:
                        self.early_after_route(sm, maps, w13_scales, experts, distinct)
            generation = call_count
            if cutlass.const_expr(xearly0):
                if (warp >= 2) & (warp < 4):
                    self.load_x(x, raw_x, batch, 0, 1)
            elif cutlass.const_expr(
                not XEARLY
                and not (self.start_knob(512) and int(getattr(self, "x_roll", 0)) == 3)
            ):
                if (warp >= 2) & (warp < 12):
                    self.load_x(
                        x, raw_x, batch, 0, 1 if self.start_knob(256 | 512) else -1
                    )
        if cutlass.const_expr(STAMP != 0):
            if tid == 0:
                _stamp(68)  # early first-item requests issued (tid 0)
        fence_tmem()
        tmem = tmem_base[0]
        if cutlass.const_expr(STAMP != 0):
            if tid == 0:
                _stamp(2)
                _stamp(6, distinct)
        if cutlass.const_expr(self.mma2_on()):
            # MMA2: barriers initialized, TMEM allocated (warp 12 waits on named barrier
            # 7)
            _bar_arrive(7, 416)
        cute.arch.griddepcontrol_launch_dependents()
        ranges = self.partition(distinct, cta % self.cf1 if self.cf1 else cta)
        claims = (sm, maps, w13_scales, w2_scales, experts, x, ids, workspace, batch)
        # AHEAD_LATESKIP (claimed T8 "lsu" path): a CTA whose producer finishes with one
        # of the list's final
        # `ahead_lateskip` items skips its share of the ahead prefetch.
        lateskip: cutlass.Constexpr = (
            self.claimed
            and not self.grouped
            and self.prefetch
            and getattr(self, "ahead_mode", "end") == "lsu"
            and getattr(self, "ahead_lateskip", 0) > 0
        )
        if warp == 0:
            late = None
            if cutlass.const_expr(lateskip):
                late = Int32(0)
            if cutlass.const_expr(self.claimed and self.grouped):
                self.stream_claimed(*claims, distinct, table)
            elif lane == 0:
                weights = (sm, maps, w13_scales, w2_scales, ranges, experts)
                if cutlass.const_expr(self.claimed):
                    # ahead_mode "end": lane 0's bulk prefetch after its last weight
                    # TMA; "lsu": the warp's
                    # line prefetches right after (below); "none": none.
                    end_table = (
                        table if getattr(self, "ahead_mode", "end") == "end" else None
                    )
                    if cutlass.const_expr(lateskip):
                        late = self.stream_claimed(*claims, distinct, end_table)
                    else:
                        self.stream_claimed(*claims, distinct, end_table)
                elif cutlass.const_expr(self.steal or self.dynamic or self.dyn16):
                    early = (
                        self.ahead_early
                        and not self.steal
                        and not self.dynamic
                        and not AHEAD_END
                    )
                    if cutlass.const_expr(
                        getattr(self, "ahead_mode", "end") in ("touch", "none")
                        and self.dyn16
                    ):
                        early = True  # no end-of-stream bulk prefetch
                    self.stream(
                        *weights, (workspace, generation & 1), None if early else table
                    )
                elif cutlass.const_expr(self.streamed):
                    self.stream(*weights, None, None if self.ahead_early else table)
                else:
                    self.produce(*weights)
            if cutlass.const_expr(
                self.claimed
                and not self.grouped
                and self.prefetch
                and getattr(self, "ahead_mode", "end") == "lsu"
            ):
                cute.arch.sync_warp()
                if cutlass.const_expr(
                    bool(getattr(self, "endk", 0))
                    or bool(getattr(self, "ahead_w3", 0))
                    or int(getattr(self, "ahead_pre2", 0)) > 0
                ):
                    pass  # ENDK / AHEAD_W3 / AHEAD_PRE2: issued elsewhere
                elif cutlass.const_expr(self.extra_ahead()):
                    if cutlass.const_expr(int(getattr(self, "ahead_w12", 0)) == 1):
                        if cta >= int(getattr(self, "ahead_w12_ctas", 136)):
                            if cutlass.const_expr(lateskip):
                                if shuffle(late, 0) == Int32(0):
                                    self.prefetch_lines(table, lane, 32)
                            else:
                                self.prefetch_lines(table, lane, 32)
                elif cutlass.const_expr(AHEAD_DMAX > 0 and self.q32):
                    # AHEAD_DMAX (EXPERTS-S1): the layer's ahead share only below the D gate
                    if distinct < Int32(AHEAD_DMAX):
                        if cutlass.const_expr(lateskip):
                            if shuffle(late, 0) == Int32(0):
                                self.prefetch_lines(table, lane, 32)
                        else:
                            self.prefetch_lines(table, lane, 32)
                elif cutlass.const_expr(lateskip):
                    if shuffle(late, 0) == Int32(0):
                        self.prefetch_lines(table, lane, 32)
                else:
                    self.prefetch_lines(table, lane, 32)
            if cutlass.const_expr(
                AHEAD_SINK_END and self.prefetch and self.ahead_early and self.dyn16
            ):
                cute.arch.sync_warp()
                end_bar = view(sm.iterator, self.off_dummy + 64, Uint64, 2)
                if lane == 0:
                    cute.arch.mbarrier_init(end_bar.iterator + 1, 32)
                    cute.arch.mbarrier_init_fence()
                cute.arch.sync_warp()
                sink = (
                    shared_address(sm.iterator + self.off_sink),
                    shared_address(end_bar.iterator + 1),
                    end_bar.iterator + 1,
                )
                self.prefetch_rows(table, PREFETCH_ROWS, None, sink, self.grid)
                cute.arch.sync_warp()
                self.sync(end_bar.iterator + 1, 0)
            if cutlass.const_expr(
                AHEAD_TOUCH and self.prefetch and self.ahead_early and self.dyn16
            ):
                cute.arch.sync_warp()
                self.touch_rows(
                    table, PREFETCH_ROWS, shared_address(sm.iterator + self.off_dummy)
                )
        else:
            if cutlass.const_expr(AHEAD_SINK_START == 1 and start_sink is not None):
                if warp == 3:
                    self.prefetch_rows(
                        table, PREFETCH_ROWS, None, start_sink, self.grid
                    )
            if cutlass.const_expr(not self.grouped):
                ready = view(sm.iterator, self.off_misc + self.bar_xready, Uint64, 14)
                if (warp >= 2) & (warp < 12):
                    if cutlass.const_expr(
                        self.start_knob(512) and int(getattr(self, "x_roll", 0)) > 0
                    ):
                        if cutlass.const_expr(int(self.x_roll) == 1):
                            self.quantize_x(sm, raw_x, ready.iterator, batch, 0, 1)
                        self.quantize_x_loop(
                            sm,
                            x,
                            raw_x,
                            ready.iterator,
                            batch,
                            1 if int(self.x_roll) == 1 else 0,
                        )
                    elif cutlass.const_expr(self.start_knob(512)):
                        # Quantize each round before loading the next one, limiting
                        # the outstanding x traffic and live raw activation registers.
                        self.quantize_x(sm, raw_x, ready.iterator, batch, 0, 1)
                        for xr in cutlass.range_constexpr(1, self.rounds):
                            self.load_x(x, raw_x, batch, xr, xr + 1)
                            self.quantize_x(
                                sm, raw_x, ready.iterator, batch, xr, xr + 1
                            )
                    elif cutlass.const_expr(self.start_knob(256)):
                        # STARTPATH bit 256: round 0 (stages 0-4) was loaded after
                        # route; the later rounds load
                        # only once it is quantized.
                        self.quantize_x(sm, raw_x, ready.iterator, batch, 0, 1)
                        self.load_x(x, raw_x, batch, 1)
                        self.quantize_x(sm, raw_x, ready.iterator, batch, 1)
                    else:
                        self.quantize_x(sm, raw_x, ready.iterator, batch)
            if warp == 1:
                if cutlass.const_expr(self.two):
                    self.consume2(sm, tmem, 0)
                elif cutlass.const_expr(SPLITMMA and self.dyn16):
                    self.issue_slots(sm, tmem)
                elif cutlass.const_expr(CONSUME16 and self.dyn16):
                    self.consume16(sm, tmem, ranges)
                elif cutlass.const_expr(self.static):
                    self.consume_static(sm, tmem, ranges)
                elif cutlass.const_expr(self.walked):
                    self.consume_claimed(
                        sm, tmem, (experts, distinct) if self.fast_start(3) else None
                    )
                    if cutlass.const_expr(self.exit_early()):
                        cute.arch.sync_warp()
                        fence_tmem(before=True)
                        _bar_arrive(6, self.bar6())
                else:
                    self.consume(sm, tmem)
            elif warp == 2:
                rows = (ids, batch) if self.claimed and self.grouped else ()
                if cutlass.const_expr(self.cf1 == 0):  # CF1: the owners write the hidden into SMEM
                    self.load_hidden(sm, workspace, ranges, generation & 1, *rows)
                elif cutlass.const_expr(CF1_FLAG):
                    self.poll_local_hidden(sm, ranges)
            elif warp == 3:
                if cutlass.const_expr(self.grouped and not self.claimed):
                    self.gather_x(sm, x, ranges, batch)
                if cutlass.const_expr(AHEAD_SINK_START == 2 and start_sink is not None):
                    self.prefetch_rows(
                        table, PREFETCH_ROWS, None, start_sink, self.grid
                    )
                self.rearm(workspace, generation)
                if cutlass.const_expr(start_sink is not None):
                    # the sink loads must land before the CTA exits
                    self.sync(start_sink[2], 0)
                if cutlass.const_expr((AHEAD_LD or SHPF_LD) and self.prefetch):
                    if cutlass.const_expr(PFWARP == 3):
                        _cp_async_wait_all()
                touch3: cutlass.Constexpr = (
                    AHEAD_TOUCH3 > 0
                    and self.prefetch
                    and self.dyn16
                    and (
                        self.ahead_early
                        or getattr(self, "ahead_mode", "end") in ("touch", "both")
                    )
                )
                if cutlass.const_expr(touch3):
                    if cutlass.const_expr(not TOUCH_NOX):
                        xr = view(
                            sm.iterator, self.off_misc + self.bar_xready, Uint64, 14
                        )
                        for b in cutlass.range_constexpr(14):
                            self.sync(xr.iterator + b, 0)
                    self.touch_throttled(
                        table,
                        PREFETCH_ROWS,
                        shared_address(sm.iterator + self.off_dummy),
                        AHEAD_TOUCH3,
                    )
                if cutlass.const_expr(
                    (AHEAD_TMA or SHPF_TMA) and self.prefetch and PFWARP == 3
                ):
                    # the sink loads must land before the CTA exits
                    if cta < self.pf_ctas:
                        bars = view(sm.iterator, self.off_dummy + 64, Uint64, 2)
                        if cutlass.const_expr(SHPF_TMA and self.shpf):
                            self.sync(bars.iterator, 0)
                        if cutlass.const_expr(AHEAD_TMA and self.ahead_early):
                            self.sync(bars.iterator + 1, 0)
                if cutlass.const_expr(SPLITMMA and self.dyn16):
                    self.schedule_slots(sm, tmem)
                if cutlass.const_expr(self.two):
                    self.consume2(sm, tmem, 1)
                if cutlass.const_expr(self.claimed):
                    tail_pf = (
                        (maps, w2_scales)
                        if getattr(self, "tail_pf", 0) > 0 and not self.grouped
                        else None
                    )
                    if cutlass.const_expr(
                        int(getattr(self, "claim_depth", 1)) == 2 and not self.grouped
                    ):
                        owned = self.claim_items2(
                            sm, experts, workspace, batch, distinct
                        )
                    else:
                        owned = self.claim_items(
                            sm,
                            experts,
                            workspace,
                            batch,
                            distinct,
                            tail_pf,
                            generation & 1,
                        )
                    if cutlass.const_expr(
                        bool(getattr(self, "ahead_w3", 0))
                        and self.prefetch
                        and not self.grouped
                        and getattr(self, "ahead_mode", "end") == "lsu"
                    ):
                        # AHEAD_W3: this warp issues the CTA's ahead share as soon as
                        # its claim runs past the list
                        # (the producer still has its last items to issue), not warp 0
                        # after the last TMA.
                        # AHEAD_LATESKIP applies to the CTA's last owned item.
                        _, _, _, total_items, _ = self.claim_plan(distinct)
                        if owned < total_items - Int32(
                            int(getattr(self, "ahead_lateskip", 0))
                        ):
                            self.prefetch_lines(table, lane, 32)
                if cutlass.const_expr(self.exit_early()):
                    # the MMA warp's and the epilogue's last tcgen05 operations
                    _bar_sync(6, self.bar6())
                    fence_tmem()
                    free_tmem(tmem, 512)
                if cutlass.const_expr(FIN3 and self.dyn16 and self.publish_on):
                    fin3 = view(sm.iterator, self.off_misc + FIN3_BAR, Uint64, 1)
                    self.sync(fin3.iterator, 0)
                    self.finalize3(workspace, output, batch, scalars[4:])
            elif warp < 12:
                self.epilogue(
                    sm,
                    workspace,
                    output,
                    tmem,
                    ranges,
                    batch,
                    generation & 1,
                    scalars,
                    table,
                )
            else:
                if cutlass.const_expr(self.atmem):
                    self.convert(sm, tmem)
        if cutlass.const_expr(not self.exit_early()):
            release_tmem(tmem, 512, warp, 3)
        if tid == 0:
            counters[cta] = call_count + 1
            if cta < 160 - self.grid:
                counters[self.grid + cta] = call_count + 1
            if cutlass.const_expr(self.grouped):
                grouped = view(workspace.iterator, self.ws_calls, Int32, 162)
                grouped[cta] = generation + 1
                if cta < 160 - self.grid:
                    grouped[self.grid + cta] = generation + 1
                if cta == 0:
                    grouped[160 + (generation & 1)] = distinct
        if cutlass.const_expr(self.cf1 > 0):
            # CF1: no CTA leaves while a cluster peer may still write its SMEM (hidden images, partials)
            _cluster_sync()


class ExpertsGroupKernel(ExpertsKernel):
    """One CTA groups the routes into the workspace unit table that pregrouped
    `ExpertsKernel` read (launched after routing, beside the shared expert). Every
    experts call advances all 160 call counters, so entry 0 stands for each CTA's."""

    def __init__(self, *args, early=False):
        super().__init__(*args)
        self.threads = 1024
        # early: release the experts at entry, so their launch and prologue overlap
        # this kernel's dependency wait and grouping (they still wait for its end).
        self.early = early

    @cute.jit
    def __call__(self, *args):
        launch(self.kernel, args, 1, self.threads)

    @cute.kernel
    def kernel(self, args):
        ids, workspace, batch = args
        tid = thread()[0]
        tables = self.table_base + 20 * self.unit_cap
        sm = alloc(cutlass.utils.SmemAllocator(), Uint8, tables + 16, 1024)
        units = view(sm.iterator, tables, Int32, 3)
        if cutlass.const_expr(self.early):
            cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(not self.early):
            cute.arch.griddepcontrol_launch_dependents()
        self.group(sm, ids, workspace, batch, units)
        experts, _, words = self.tables(sm, False)
        table = workspace.iterator + self.ws_group
        out_experts = view(table, 16, Int32, self.unit_cap)
        for i in range(tid, units[0], self.threads):
            out_experts[i] = experts[i]
            row = tuple(words[4 * i + k] for k in range(4))
            store_words(table + self.group_rows + 16 * i, row)
        if tid == 0:
            offsets = (self.ws_counter, self.ws_calls)
            calls = [Uint32(view(workspace.iterator, o, Int32, 1)[0]) for o in offsets]
            store_words(table, (Uint32(units[0]), *calls, Uint32(0)))
