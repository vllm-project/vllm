# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepared KDA core. One packed projection supplies Q/K/V, the output gate, F_A and
beta; per-batch policies select the gate schedule and the projection row pitch. Verify
batches the caller lists in `prepared` also get `KdaVerifyPrepared`, which reads
the operands an in-projection epilogue prepared (`run(..., prepared=...)`) and polls
the projection's F_A rows: the caller arms them (every BF16 element `FA_SENT`) before
the first run and gives that projection buffer to this path only; each run re-arms
them.

RecoverSSM verify steps (`--use-replayssm`: the layer keeps records and its state
slot is the checkpoint) and their deferred commit run the record cores
(`recover.KdaSplit`, `KdaWide`, `KdaStream`, `KdaWS`, `KdaFused`, `KdaFusedWS`) by
the item thresholds below (`core`); every other step runs `make_kernel`'s
tables."""

from functools import cache

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream

import vllm.envs as envs

from ...shapes import Choice, Path, Unsupported, rows_policy
from ..common.host import fake, layout, prepare_shared_carveout, stream, to_cute
from ..common.policy import batch_table
from . import fused_ws, specialized
from .cols_defer import KdaVerifyColsDefer
from .fused import KdaFused
from .fused_ws import KdaFusedWS
from .kernel import KdaSplit
from .recover import KdaSplit as RecoverKdaSplit
from .recover import KdaSplitB
from .specialized import KdaWS
from .split_defer import KdaSplitDefer
from .stream import KdaStream
from .verify import KdaVerifyCols, KdaVerifyPrepared, KdaVerifyRows
from .verify_defer import KdaVerifyHalfDefer, KdaVerifyLoopDefer4
from .verify_feed import KdaVerifyFeed
from .verify_half import KdaVerifyHalfPair, KdaVerifyHalfStock
from .verify_loop import KdaVerifyLoop, KdaVerifyLoopStock
from .verify_packed import KdaVerifyPacked
from .verify_stream import KdaVerifyStream
from .verify_stream3 import KdaVerifyStream3
from .verify_wide import KdaVerifyHalves, KdaVerifyWide
from .wide import KdaWide
from .window import check_conv_cache

# KdaSplit schedule "early.lanes.occupancy.cluster.evict" per batch by heads (TP8 12,
# TP16 6), from GB300 sweeps: early predecessor-independent loads (MMA gate modes only;
# 2 also stages the state rows in shared memory, 3 also the F_B operands), lanes per
# state row, minimum CTAs per SM, CTAs per head (0: defaults) and L2 evict-first state
# traffic.
SCHEDULE = {12: "16-32:3.16.3.2.1,64:3.16.4.2.1", 6: "16:1.0.0,32-64:3.16.3.2"}
# Per compute capability: overrides on top of SCHEDULE. Rubin (10.7, 212 SMs) TP16
# B1-8, from Rubin sweeps of the in-projection -> KdaSplit chain: staged state rows
# (evict-first), lanes 16, three CTAs per SM, eight-CTA clusters up to B4, then four.
DEVICE_SCHEDULE = {(10, 7): {6: "1-4:2.16.3.8.1,5-8:2.16.3.4.1"}}
# BF16 recurrent state (--mamba-ssm-cache-dtype bfloat16): overrides on top of those,
# from the same Rubin chain sweeps: four-CTA clusters win at B2-4. B5-8 keep the FP32
# geometry: behind an AttnRes-like predecessor and before the o-projection (the serving
# chain), two CTAs per head with staged F_B operands (3.16.3.2.1, fastest without the
# o-projection) are 0.48 us per layer slower at B8 and 0.67 at B7.
BF16_DEVICE_SCHEDULE = {(10, 7): {6: "2-4:2.16.3.4.1"}}
# Verify (q > 1) schedules by request count B, from GB300
# sweeps over q 4-8: no staging; eight-CTA clusters, then fewer as B grows (TP8:
# from B10 two-CTA clusters at two CTAs per SM, one wave where four-CTA clusters
# at three per SM take two: q5 B10-12 15.9-16.3 us instead of 18.9-20.7).
# A sixth field ("early.lanes.occupancy.cluster.evict.lean") turns on KdaSplit's
# lean prologue (bit-identical): set where an end-to-end A/B favored it (TP16, one
# request); other shapes keep the plain prologue.
SPEC_SCHEDULE = {
    12: "1:1.8.2.8,2-4:1.8.3.8,5-9:1.8.3.4,10-12:1.8.2.2,13-16:1.8.3.2",
    6: "1:1.8.2.8.0.1,2:1.8.0.8,3-12:1.8.3.8,13-16:1.8.3.4",
}
# VLLM_KIMI_K3_LOW_LATENCY_DECODE=1: TP8 verify steps of four and five requests
# take four-CTA clusters at two CTAs per SM (the same bits: only the CTA split of a
# head's state rows changes); measured faster in A/B (layer chain microbenchmark: input
# projection -> core -> o-projection and all-reduce). Default off; other shapes keep the
# table above.
if envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE:
    SPEC_SCHEDULE[12] = (
        "1:1.8.2.8,2-3:1.8.3.8,4-5:1.8.2.4,6-9:1.8.3.4,10-12:1.8.2.2,13-16:1.8.3.2"
    )

# Per compute capability: verify schedules on top of SPEC_SCHEDULE. Rubin TP16 above 16
# requests (the GB300 table stops at 16, leaving the default geometry: 16 lanes, four
# CTAs per head, no occupancy bound), from a 1-GPU sweep of KdaSplit verify alone (69
# layers, cold state slots, BF16 state), us per layer at B32 / B64: q8 34.4 / 64.4 ->
# 18.1 / 27.9, q4 15.6 / 25.9 -> 12.1 / 18.6 (lanes 8, three CTAs per SM, four per
# head); same arithmetic (8 or 16 lanes per row reduce in the same tree). B4: two CTAs
# per SM instead of three (GB300's 1.8.3.8 packs the 192 CTAs onto ~72 SMs and the
# token loop takes ~3 us); 1-GPU in-projection -> KdaSplit -> o-projection-footprint
# chain, the o-projection stand-in's PDL wait returned 11.75 -> 10.50 us after the
# AttnRes stand-in (us/call over the chain 14.34 -> 12.52). B4 also marks its
# checkpoint stores L2 evict-first (the same values; that chain, BF16 state: 10.46 ->
# 9.98 us, 13.00 -> 12.52 us/call; B2 gains nothing from it).
# TP8 (12 heads) B13-16: two CTAs per SM instead of GB300's three (1.8.3.2 spills and,
# at an FP32 conv state, costs +2.7..3.0 us more per layer at q4). VR200 TP8 verify
# alone (69 layers, own cold FP32 slots, CUDA graph, us per layer, BF16 / FP32 conv),
# 1.8.3.2 -> 1.8.2.2: q4 B13 11.83 / 13.27 -> 9.36 / 9.44, B16 14.41 / 17.30 -> 10.00
# / 10.14; q8 B13 17.73 / 18.06 -> 15.85 / 16.99, B16 23.09 / 23.57 -> 16.24 / 17.57
# (TPKDA kbs.py; same lanes, so the same reduction order: outputs bitwise).
DEVICE_SPEC_SCHEDULE = {
    (10, 7): {6: "4:1.16.2.8.1,17-64:1.8.3.4", 12: "13-16:1.8.2.2"}
}
# Compute capabilities whose verify steps activate only the gates a CTA uses and each
# beta once per CTA (`KdaSplit(lean=True)`, bitwise identical). Rubin TP16 B8 x q8,
# 1-GPU in-projection -> KdaSplit -> o-projection-footprint chain: 14.76 -> 14.66 us.
LEAN_VERIFY = {(10, 7)}
# Per compute capability: verify request counts whose KdaSplit normalizes q / k at
# operand load (`KdaSplit(load_norm=True)`, bitwise identical) instead of in a pass
# and a CTA barrier of its own. Rubin TP16 q8, the same chain, the o-projection
# stand-in's PDL wait returned (us after the AttnRes stand-in): B2 9.82 -> 9.62, B4
# 10.46 -> 10.35.
VERIFY_LOAD_NORM: dict[tuple[int, int], str] = {(10, 7): "2-4:1"}
# Per compute capability: state rows per recurrence thread of the prepared verify
# (`KdaVerifyRows`, bitwise) by request count B, "rows[.spare warps]"; 1
# (absent) keeps one row per thread. Rubin TP16 B8 x q8, in-projection -> verify ->
# o-projection-footprint chain: two rows per thread plus a spare warp (three CTAs per
# SM, as with one row; 168 registers would let four pack) 14.25 -> 13.93 us, token loop
# 7640 -> 6340 cycles. Four rows (247 registers) pack four per SM and lose; capping by
# an explicit shared-memory size delays the CTAs' residency by ~4 us.
VERIFY_ROWS: dict[tuple[int, int], str] = {(10, 7): "8:2.1"}
# Per compute capability: the prepared verify's recurrence transposed
# (`KdaVerifyCols`, bitwise) by request count B, the value its spare warps (86
# registers: one caps CTAs at three per SM); takes precedence over VERIFY_ROWS. Rubin
# TP16 B8 x q8, the same chain: 13.50 -> 12.49 us per call vs VERIFY_ROWS (one LDS.128
# per operand per lane-token).
# B8 runs seven spare warps (the served value, formerly K31PL_VERIFY_COLS=8:7; more
# spare warps leave fewer of these CTAs per SM). Bitwise: the spare warps only arrive
# on the cluster barrier. B9-B12 (the K3 fold at the N96 tile,
# providers.KDA_FOLD96_FP32): the record form ColsDefer at the real B on the fold's
# prepared rows; 1-GPU KDA chain (production AttnRes stand-in), plain in-projection +
# this verify vs the pair: -3.0..-3.25 us at B9-B11 (only prepared keys read this
# table).
VERIFY_COLS: dict[tuple[int, int], str] = {(10, 7): "8:7,9-12:1"}
# Per compute capability: the prepared verify's KdaSplit geometry by request count
# (on top of `schedule_of`; the prepared kernels need eight-CTA clusters, cluster ==
# q8, which FP32_SPLIT_Q's / SPEC_SCHEDULE's 4-CTA rows at 12-16 requests do not give).
# Empty: `schedule_of`'s.
# Rubin B9-B11: B8's geometry (1.8.3.8: three CTAs per SM); B12 (576 CTAs) loses
# 3-4 us there (a second residency wave beside the in-projection's CTAs) and takes four
# per SM (1.8.4.8: B12 12.74 vs 15.65 us for the pair; 1.8.4.8 at B9-B11 +0.5..+0.7).
PREPARED_SCHEDULE: dict[tuple[int, int], str] = {(10, 7): "9-10:1.8.3.8,11-12:1.8.4.8"}
# Per compute capability: request counts whose plain (not prepared) verify runs one
# 16-warp CTA per (request, head) (1: `KdaVerifyWide`) or a cluster of two 8-warp
# CTAs (2: `KdaVerifyHalves`) instead of KdaSplit; both bitwise. 3 / 4: the chunked
# verify (`KdaVerifyStream` / `KdaVerifyStream3`, q <= 4, BF16 state; not
# bitwise). Rubin TP16, 1-GPU verify alone (69 layers, cold slots), us per layer
# KdaSplit / Wide / Halves: q8 B16 9.60 / 10.62 / 8.93, B24 16.88 / 11.10 / 11.98,
# B32 18.13 / 11.21 / 12.13, B48 24.76 / 21.51 / 19.75, B64 27.44 / 22.21 / 23.73; q4
# B16 6.27 / 6.40 / 5.57, B24 10.57 / 6.82 / 7.27, B32 11.93 / 7.10 / 7.49, B48 16.76
# / 13.58 / 12.58, B64 18.31 / 14.10 / 14.80 (Halves fill SMs where one CTA per head
# leaves a short second wave).
# B16 is Wide: beside its neighbours (1-GPU chain: AttnRes stand-in, in-projection,
# verify, o-projection footprint; the o-projection's PDL wait returned, us after the
# AttnRes) KdaSplit / Halves / Wide q8 21.74 / 22.61 / 21.52, q4 10.62 / 11.10 / 10.21;
# Halves also trails Wide at B24 / B32 there (q8 +0.85 / +1.07, q4 +1.04 / +0.99).
VERIFY_WIDE: dict[tuple[int, int], str] = {(10, 7): "16-32:1,33-48:2,49-64:1"}
# Per compute capability and verify length q: rows read on top of DEVICE_SPEC_SCHEDULE
# ({q: {heads: spec}}) and of VERIFY_ROWS / VERIFY_COLS / VERIFY_WIDE / VERIFY_LOAD_NORM
# ({q: spec}), which key on the request count alone. A row here moves only that q's
# kernels (the same request count runs other rows at other q).
# Rubin TP16 q4 (k3), from a 1-GPU sweep of the in-projection -> verify chain between
# tail / AttnRes / o-projection stand-ins (o-projection PDL-wait release after the
# AttnRes end, us per layer, every arm bitwise): 6 requests two CTAs per SM instead of
# three (1.8.3.8 -> 1.8.2.8: 11.78 -> 10.46), 14 requests likewise (1.8.3.4 -> 1.8.2.4:
# 14.53 -> 13.86); 12 requests on KdaVerifyWide (KdaSplit 1.8.3.8 16.19 -> 13.54).
# 33-34 requests on KdaVerifyWide instead of VERIFY_WIDE's Halves (graph us per layer,
# cuBLAS in-projection: 30.00 -> 28.90, 30.13 -> 29.03); Halves stays at 36-48 (Wide
# +0.1..+0.5) and Wide at 50-64 (Halves +0.1..+2.0).
# 65-256 requests on KdaVerifyStream3 (4: the chunked verify with tensor-core row dots;
# not bitwise: u_t / o_t from dots against the step's base state, FP64-band checked)
# instead of Wide / Halves / the default-geometry KdaSplit (no row above 64). 1-GPU
# verify alone, 69 layers, own cold BF16 slots, us per layer, Wide / Halves / Stream3:
# B33 6.27 / 7.08 / 6.70 (Wide: one wave of 198 CTAs), B36 10.92 / 11.21 / 8.94, B48
# 11.66 / 12.38 / 9.27, B64 12.28 / 13.88 / 10.29, B96 18.65 / - / 16.26, B128 25.03 /
# - / 19.44, B192 37.22 / - / 28.51, B256 49.13 / - / 37.25 (KdaSplit default at B96 /
# 128 / 192: 36.38 / 47.60 / 69.85). 35-64 requests stay on VERIFY_WIDE's Halves /
# Wide, as the cap-128 serving build runs them (its numbers are
# not recorded in the tree).
# BF16 state, 36-64 requests at q4 on Stream3 too ("36-256:4", was "65-256:4" with
# the cap-128 overlay's Halves / Wide at 35-64): the VR200 kernel bench
# (1-GPU verify alone, 69 layers, own cold slots, us per layer)
# Halves or Wide / Stream3: B36 11.23 / 9.06, B40 11.51 / 9.27, B48 12.34 / 9.65,
# B56 11.98 (Wide) / 9.79, B64 12.45 (Wide) / 10.57: -15..-22%, the margin the
# verify-alone numbers above showed (B36 / B48 / B64 +2.27 / +3.11 / +1.99 us). B33-35
# stay on Wide (B33 / B34 Wide 6.29 / 6.34 vs Stream3 6.52 / 6.60; 35 requests are
# still one wave of 210 Wide CTAs on 212 SMs, Halves' 420 CTAs two).
# q8 B12 on KdaVerifyWide (it ran the 1.8.3.8 KdaSplit, the only q8 row between B8 and
# B16 off the wide kernels): same bench, KdaSplit / Wide 13.51 / 8.83 us (-35%; Halves
# 7.34 alone, but Halves trails Wide in the serving chain at B16-32, see VERIFY_WIDE).
# The bench's other BF16 retune hints stay unapplied: Halves at q4 B8 / B12 / B14 / B16
# and q8 B8 / B16 lead by 0.31-0.38 us (q4) / 0.52-1.48 us (q8) verify alone, less
# than the serving-chain shift against Halves at B16 (VERIFY_WIDE's numbers, q4 / q8:
# Halves 0.83 / 1.69 us ahead of Wide alone, 0.89 / 1.09 us behind in the chain;
# 0.70 / 0.67 ahead of KdaSplit alone, 0.48 / 0.87 behind in the chain).
# Stream3 (and Stream) need a BF16 state (`BF16_ONLY`): an FP32 state reads
# FP32_VERIFY_WIDE below instead.
DEVICE_SPEC_SCHEDULE_Q: dict = {(10, 7): {4: {6: "6:1.8.2.8,14:1.8.2.4"}}}
VERIFY_Q: dict = {
    "rows": {},
    "cols": {},
    "wide": {(10, 7): {4: "12:1,33-35:1,36-256:4", 8: "12:1"}},
    "load_norm": {},
}
# FP32 recurrent state (--mamba-ssm-cache-dtype float32, the production precision):
# the plain verify kernel by request count per q, in place of VERIFY_WIDE and VERIFY_Q
# "wide" (whose crossovers were tuned with a BF16 state; an FP32 state doubles the
# state bytes per verify, which moves them). Values as VERIFY_WIDE's (0 KdaSplit at
# its SPEC_SCHEDULE / DEVICE_SPEC_SCHEDULE(_Q) geometry, 1 Wide, 2 Halves; never the
# BF16-only 3 / 4); requests below the first row and between rows run KdaSplit, above
# the last row the last row's kernel (`wide_kind`). From the VR200 kernel bench
# (1-GPU verify alone, 69 layers, own cold FP32 slots,
# us per layer, KdaSplit / Wide / Halves):
#   q4 B1-8   2.90 / 6.73 / 5.23 .. 4.67 / 7.08 / 5.42  KdaSplit (unchanged)
#      B12    7.71 / 7.33 / 6.25   Wide (unchanged; Halves' lead 1.08 is below its
#                                  serving-chain shift vs Wide at B16, 1.72)
#      B14    5.60 / 7.20 / 6.15   KdaSplit at 1.8.2.4 (unchanged)
#      B16-34 Wide: B16 6.83 / 7.15 / 6.22, B24 11.90 / 7.98 / 9.01, B32 12.83 / 8.64 /
#             9.65, B34 12.97 / 8.75 / 9.93 (unchanged; at B16 KdaSplit's / Halves'
#             leads, 0.32 / 0.93, are below their serving-chain shifts vs Wide, 0.54
#             / 1.72; B35: one Wide wave of 210 CTAs, was Halves)
#      B36-40 KdaSplit 1.8.3.4: B36 13.05 / 14.28 / 14.59, B40 13.40 / 14.69 / 16.12
#             (was Halves: -10.5% / -16.9%)
#      B41-48 Wide: B48 19.03 / 15.48 / 18.30 (was Halves: -15.4%); KdaSplit's step
#             between B40 and B48 is unmeasured, so B41-47 take Wide, which runs two
#             even waves from B36 to B70 (B36 14.28, B65 17.13)
#      B49+   Wide: B64 20.75 / 16.95 / 19.23 .. B512 148.81 / 127.19 / 142.02 (the
#             others, Halves and KdaSplit at the default geometry or 1.8.3.4,
#             trail by 10-15%; unchanged: FP32_WIDE)
#   q8 B1-8   KdaSplit: 4.70 / 11.04 / 7.91 .. 7.49 / 11.85 / 8.24 (unchanged)
#      B12    Wide: 13.40 / 12.09 / 9.31 (was KdaSplit: -9.8%; Halves as at q4 B12)
#      B16-32 Wide: B16 11.52 / 11.77 / 9.60, B32 21.93 / 13.81 / 15.07 (unchanged)
#      B33-48 Wide: B48 31.96 / 25.24 / 27.98 (was Halves: -9.8%)
#      B49+   Wide: B64 34.19 / 27.09 / 29.34 .. B256 161.85 / 106.08 / 109.03
#             (Halves trails by 3-8%; unchanged)
# q values without a row here keep VERIFY_WIDE / VERIFY_Q with `FP32_WIDE` in place
# of the BF16-only kernels.
# an FP32 state's plain verify computes the stock composed verify's math
# (native Triton causal_conv1d_update -> fused_recurrent_kda -> rms_norm_gated, what
# stock runs at TP16: FlashInfer's packed decode rejects 6 heads) at every row: the
# Wide rows run KdaVerifyLoopStock (7, kda.verify_loop) and the KdaSplit rows (0) the
# stock-math KdaSplit (`KdaSplitStock`: recover.KdaSplit, the RecoverSSM record
# kernel's Triton formulas, record off). KdaSplit / Wide / Halves / Packed / Loop
# differ from stock by output relerr 3.4e-3 and checkpoint relerr 2.1e-3 (no BF16
# rounding of the conv / SiLU outputs, fast rsqrt / exp); never selected for an FP32
# state (`wide_kind`). The two stock-math kernels are bit for bit equal to each
# other at every measured row (q4 B1-40, q8 B1-15) and vs stock
# (1 GPU): conv window bitwise, checkpoints relerr <= 4.6e-8 (FP32 reduction order;
# ~17% of the state words differ in the last bits), outputs relerr <= 1.2e-4, at
# most 1.5e-4 of the BF16 outputs one rounding apart. VR200 kernel bench (1 GPU, 69
# layers, own cold FP32 slots, CUDA graph, us per layer), kdaf9, Wide -> LoopStock:
# q4 B16 7.43 -> 7.21, B32 8.39 -> 8.54, B64 16.85 -> 15.97, B128 32.86 -> 30.86,
# B256 64.86 -> 61.84; q8 B16 12.40 -> 12.23, B32 13.58 -> 13.90, B64 26.90 ->
# 26.12; kdaf11: q4 B25 8.10 -> 7.95, B28 8.38 -> 8.23, B35 8.74 -> 8.96, B41
# 14.92 -> 15.42, B44 15.20 -> 15.37, B47 15.50 -> 15.39 (+1..+3.3% at B32-44: the
# price of stock math, Wide's is not; KdaSplitStock trails further there). The
# KdaSplit rows, kdaf11, KdaSplit -> KdaSplitStock (LoopStock): q4 B1 2.92 -> 2.95
# (6.53), B4 3.54 -> 3.59 (6.60), B8 4.68 -> 4.69 (6.67), B11 5.64 -> 5.77, B14
# 5.59 -> 5.57, B15 6.87 -> 6.85 (7.05), B36 13.10 -> 13.20 (15.47), B40 13.37 ->
# 13.54 (15.41); q8 B1 4.73 -> 4.84 (10.44), B4 5.93 -> 6.13 (10.54), B8 7.50 ->
# 7.52 (10.84), B11 8.74 -> 8.73 (10.96), B14 11.88 -> 11.59 (11.33), B15 11.99 ->
# 11.86 (12.05): stock math at +0..3%, KdaSplit stays ahead of LoopStock there
# (q8 B14 within 2.3%), so the crossovers stand.
FP32_VERIFY_WIDE: dict = {
    (10, 7): {4: "12:7,16-35:7,36-40:0,41-512:7", 8: "12:7,16-256:7"},
}
# Plain verify kernels by VERIFY_WIDE / VERIFY_Q "wide" value (0: KdaSplit).
WIDE_KINDS = (
    KdaVerifyWide, KdaVerifyHalves, KdaVerifyStream, KdaVerifyStream3, KdaVerifyPacked,
    KdaVerifyLoop, KdaVerifyLoopStock, KdaVerifyFeed, KdaVerifyHalfPair,
    KdaVerifyHalfStock,
)
# Under the deferred-verify record protocol (`record_protocol`) an FP32 state's
# stock-math kinds run their record forms (`verify_defer`); KdaVerifyFeed has none,
# so its rows run LoopDefer.
RECORD_FORMS = {
    # LoopDefer4: LoopDefer's math with 4 state rows per thread (half the operand
    # loads; lanes/KDA round 12: -1.50 / -2.92 us per layer at q8 B32 / B64, bitwise)
    KdaVerifyLoopStock: KdaVerifyLoopDefer4,
    KdaVerifyFeed: KdaVerifyLoopDefer4,
    KdaVerifyHalfStock: KdaVerifyHalfDefer,
    # HalfPair (the halves' DSMEM output exchange) has none: its rows (q8 B11-17) run
    # HalfStock's record form (two CTAs per item, scratch + counter exchange)
    KdaVerifyHalfPair: KdaVerifyHalfDefer,
}
# The verify kernels' state protocol is a deployment's (every verify kernel, the stock
# verify and the align copies agree): the record protocol (no per-token checkpoint
# stores) where every kernel at the verify length has a record form
# and it is validated (multi-step exactness vs the stock protocol):
# Rubin, an FP32 state, q8, 6 heads per rank (TP16). Elsewhere the stock protocol.
# `RECORDS` False: the stock protocol everywhere (benches build the dev arm with it).
RECORDS = True
RECORD_SHAPES = {((10, 7), 8, 6)}  # (capability, verify length, heads per rank)


def record_protocol(tokens, bf16_state, heads, capability=None) -> bool:
    """Whether a deployment's verify kernels (and its stock verify / align copies,
    `KimiK3DeltaAttention.state_records`) run the deferred-verify record protocol."""
    if not RECORDS or bf16_state:
        return False
    if capability is None:
        capability = torch.cuda.get_device_capability()
    return (tuple(capability), tokens, heads) in RECORD_SHAPES


WIDE_NAMES = ("kdasplit", "wide", "halves", "stream", "stream3", "packed",
              "loop", "loopstock", "feed", "halfstock", "halfscratch")
# Values whose kernel holds the base state as BF16 (KdaVerifyStream / Stream3: S0
# staged as BF16 pairs and, in Stream3, fed exactly to BF16 tensor-core MMAs; their
# constructor asserts a BF16 state). An FP32 state (--mamba-ssm-cache-dtype float32)
# runs FP32_WIDE at those rows instead (KdaVerifyLoopStock, see
# FP32_VERIFY_WIDE; before: KdaVerifyWide, bitwise KdaSplit's verify, which
# reads and stores the state through `load_state` / `store_state` (FP32 rows) and
# scales with the requests (grid (1, heads, B)); with a BF16 state it led Halves and
# the default-geometry KdaSplit at every measured row above 48 (numbers above: B64
# 12.28 / 13.88, B96 18.65 vs KdaSplit 36.38). An FP32 chunked verify (S0 staged as
# FP32, three-term BF16 splits of S0 into the row-dot MMAs) is not written.)
# The FP32 crossovers are FP32_VERIFY_WIDE's (measured verify alone).
# TODO(tune): FP32 state in the serving chain (AttnRes, in-projection, verify,
# o-projection) at the FP32_VERIFY_WIDE crossovers (q4 B12 / B16 Halves vs Wide, B36-48
# KdaSplit vs Wide, q8 B12 Halves vs Wide); q4 B9-11 / B13 / B15 and q8 B9-11 / B13-15
# (KdaSplit, unmeasured); SPEC_SCHEDULE / DEVICE_SPEC_SCHEDULE(_Q) and VERIFY_ROWS /
# COLS at B8 swept with an FP32 state; the stock S1 crossover (STOCK_ROWS) too.
# (FP32_WIDE: KdaVerifyLoopStock, FP32 state only; a BF16 state at q > 4 runs Wide.)
BF16_ONLY, FP32_WIDE, KIND_WIDE = (3, 4), 7, 1
# FP32 state: request counts per q whose FP32_WIDE rows run `KdaVerifyFeed` (8,
# kda.verify_feed: LoopStock bit for bit, its per-item prologue and gated norm on
# feed warps beside the recurrence warps; q <= 4) instead of `KdaVerifyLoopStock`.
# VR200 kernel bench (1 GPU, 69 layers, own cold FP32 slots, CUDA graph, us per
# layer), LoopStock -> Feed, q4: B41 15.52 -> 14.22, B64 16.19 -> 14.86, B90 23.15
# -> 20.64, B140 32.70 -> 28.44, B256 62.87 -> 55.94, B512 117.63 -> 106.04; one
# item per CTA (B12-35: +0.4..+1.1) stays LoopStock.
FP32_FEED: dict = {(10, 7): {4: "41-:1"}}
FP32_FEED_KIND = 8
# FP32 state: request counts per q whose FP32_WIDE rows run `KdaVerifyHalfStock`
# (9, kda.verify_half: LoopStock bit for bit with each item's 128 state rows on two
# 8-warp CTAs) instead of `KdaVerifyLoopStock`. At one item per CTA LoopStock is
# bound by each item's SM (VR200 1-GPU verify alone, q8, us per layer: B4 11.89, B8
# 12.77, B16 13.20; per-CTA stamps at B16: 16 warps' token loops ~7.3 us at the SM's
# instruction issue and checkpoint store rates, warps 0-3 +2.7 us of prologue);
# two CTAs per item halve each SM's share. Keyed by q and heads (TP16's 6; other
# head counts, e.g. the SP decode's 24, keep their rows).
# The halves run as a cluster of two and exchange their outputs over DSMEM
# (`KdaVerifyHalfPair`, bitwise): 1-GPU KDA chain (carve-out-100 AttnRes stand-in ->
# the production in-projection -> verify -> o-proj stand-in, 69 layers, FP32 state +
# conv, us per layer) q8 B16 25.82 -> 24.18 vs the global scratch + arrival counter
# exchange (10, "halfscratch"), B17 32.93 -> 31.35. With the DSMEM exchange the rows
# take precedence over FP32_SPLIT_Q (checked first): q8 B11-15 vs that table's / the
# default KdaSplitStock, B11 23.73 -> 22.67, B12 23.37 -> 22.60, B13 23.65 -> 23.56,
# B14 23.88 -> 23.74, B15 (1.8.4.4) 30.22 -> 23.84; B9 / B10 keep KdaSplitStock
# (HalfPair +0.42 / +0.81).
FP32_HALF: dict = {(10, 7): {8: {6: "11-17:1"}}}
FP32_HALF_KIND = 9
# FP32 state: request counts per capability, q and heads whose verify runs FP32_WIDE
# ahead of FP32_HALF and FP32_SPLIT_Q. Under the record protocol FP32_WIDE's prepared
# form is the one-CTA-per-item loop (KdaVerifyLoopDefer4); FP32_HALF and FP32_SPLIT_Q
# were tuned before the records. Every FP32 geometry computes the same bits; measured
# faster in the 16-rank decode step A/B at 9-21 requests. The TP16 q8 entry holds the
# served rows (formerly K31PL_LOOP4=9-23:1).
FP32_LOOP: dict = {(10, 7): {8: {6: "9-23:1"}}}
HALF_KINDS = (9, 10)  # kinds that take the scratch + counter operands
# FP32 state: verify rows per compute capability, q and heads that run KdaSplitStock
# at the geometry given ("early.lanes.occupancy.cluster", as SPEC_SCHEDULE), in place
# of FP32_VERIFY_WIDE / FP32_FEED's kernel and on top of DEVICE_SPEC_SCHEDULE(_Q)'s
# geometry (a BF16 state never reads it; other head counts, e.g. the SP decode's 24,
# keep their rows). Lanes stay 8 (the lanes per row set the reduction order); the
# cluster (CTAs per head, 128 / cluster value rows each) and the CTAs-per-SM bound (a
# register cap) do not change the bits: every 8-lane KdaSplitStock geometry,
# LoopStock and Feed compute the same bits (test_fp32_geometries_equal_loopstock).
# Rows from a kernel sweep (VR200, 1 GPU,
# 69 layers, own cold FP32 slots, CUDA graph, us per layer, verify alone; every
# 8-lane geometry 1.8.{2,3,4}.{2,4,8} x LoopStock / Feed, all bitwise LoopStock): a
# row runs the measured-best arm where it beat the old pick by more than 2 %; an
# unsampled B takes it only where the sampled B on both sides agree.
#   q8 B12-14 1.8.2.4: B12 9.20 / B13 9.35 / B14 9.42 (old: LoopStock 11.11, 1.8.3.4
#             11.10 / 11.71); its two-per-SM 4-CTA clusters fall off a wave cliff
#             at B15 (360 CTAs, 12.79).
#   q8 B15    1.8.4.4: 11.08 (1.8.3.4 11.81; LoopStock 11.24); cliff at B16 (15.87).
#   q8 B18-22 1.8.3.4: B18 11.55 / B20 11.87 / B22 12.36 (LoopStock 12.81 / 13.22 /
#             13.35). B16 (LoopStock 11.33 vs 11.44) and B17 stay LoopStock, as does
#             B23 up (B24 LoopStock 13.14 vs 1.8.3.4 20.10).
#   q4 B41-42 1.8.3.4: B42 13.81 (Feed 14.28), B40 13.62 vs Feed 14.24; B43 up stay
#             Feed (B44 14.12 vs 14.31: within 2 %).
# Measured, not adopted: 8-CTA clusters at four per SM at q8 B12-15 (9.75-12.14; its
# one-wave capacity ends between 672 and 720 CTAs, not the 848 slots) and 2-CTA
# clusters at q4 B36-44 (14.52-15.04 vs 1.8.3.4's 13.25-14.12: four passes per CTA
# cost more than 1.8.3.4's second wave).
FP32_SPLIT_Q: dict = {
    (10, 7): {
        4: {6: "41-42:1.8.3.4"},
        8: {6: "12-14:1.8.2.4,15:1.8.4.4,18-22:1.8.3.4"},  # q8 B11-17: FP32_HALF first
    },
}


def wide_tuned(capability) -> bool:
    """Whether `capability` has tuned plain verify tables (VERIFY_WIDE /
    FP32_VERIFY_WIDE): its wide verify rows run these kernels, not the stock KDA
    core."""
    capability = tuple(capability)
    return capability in VERIFY_WIDE or capability in FP32_VERIFY_WIDE


def fp32_split_table(capability, tokens, heads):
    """FP32_SPLIT_Q's rows at `capability` / verify length `tokens` / `heads`."""
    return batch_table(FP32_SPLIT_Q.get(capability, {}).get(tokens, {}).get(heads, ""))


# (request, head) items from which KdaWide (a whole head per CTA, two CTAs per SM)
# beats KdaSplit's cluster-split heads, per step kind, from GB300 sweeps
# (FP32 state and conv, q5; us per layer split / wide):
#   record (RecoverSSM verify)  TP8 R16 15.7 / 17.5, R32 34.6 / 27.5, R128 115 / 83;
#                               TP1 R2 18.4 / 19.6, R4 34.3 / 29.2, R128 841 / 557
#   verify (plain, q state writes)  TP8 R64 73.8 / 76.8, R128 137.7 / 137.2;
#                               TP1 R16 137.9 / 139.8, R64 519 / 506, R128 1028 / 994
#   decode (q = 1)              TP8 R64 23.1 / 27.9, R256 88.3 / 85.8;
#                               TP1 R16 46.8 / 48.5, R64 170.7 / 162.5
WIDE_ITEMS = {"decode": 3072, "verify": 6144, "record": 384}
# (request, head) items from which the persistent KdaStream, then the
# warp-specialized KdaWS take the step, from GB300 sweeps (FP32 state
# and conv; us per layer split / wide / stream / ws):
#   record q5  TP8 R32 34.7 / 27.7 / 30.9 / 30.1, R64 61.4 / 48.2 / 45.9 / 51.7,
#              R128 115 / 82.0 / 84.2 / 68.3; TP1 R4 34.4 / 29.3 / 31.1 / 30.1,
#              R8 59.6 / 49.6 / 46.4 / 50.6, R16 111 / 84.6 / 84.0 / 68.7,
#              R128 840 / 556 / 533 / 401 (q6: TP1 R128 955 / 570 / 604 / 451)
#   decode     TP8 R64 23.1 / 27.9 / 28.1 / 24.4, R256 87.7 / 86.0 / 90.4 / 75.2;
#              TP1 R64 169 / 163 / 167 / 145, R256 665 / 615 / 666 / 564
#   verify     (q state writes) KdaWS and KdaStream lose: TP1 R128 1028 / 995 /
#              1198 / 1211.
NEVER = 1 << 30
STREAM_ITEMS = {"decode": NEVER, "verify": NEVER, "record": 768}
#   review (record q5, stream / ws): TP8 R64 45.9 / 48.2, R72 46.3 / 42.9, R80 57.6 /
#              47.3, R112 72.1 / 56.7; TP1 R8 46.1 / 47.2, R9 46.9 / 42.4, R12 60.1 /
#              51.1, R14 72.3 / 57.1: KdaWS from 864 items.
WS_ITEMS = {"decode": 3072, "verify": NEVER, "record": 864}
# Heads per rank from which RecoverSSM verify steps below WS_ITEMS take KdaStream at
# every batch (DEP's TP1 attention, 96 heads).
STREAM_HEADS = 96
# RecoverSSM verify steps of WS_SMALL to WS_SMALL_END (request, head) items take
# KdaWS too (two or three items per CTA: little steady state to sustain): TP8 R16
# split / wide / stream / ws 16.6 / 17.7 / 17.9 / 16.0, R24 27.4 / 18.2 / 18.9 /
# 16.8, R26 28.0 / 25.7 / - / 22.5, R28 32.0 / 26.5 / - / 22.1,
# R31 34.1 / 27.3 / - / 22.5, R32 34.6 / 27.6 / 30.9 / 27.9; TP1 R2 stream / ws
# 17.2 / 16.2, R3 18.6 / 17.2, R1 11.4 / 15.6. The window ends where KdaWide starts.
WS_SMALL, WS_SMALL_END = 192, 384
# Deferred RecoverSSM (`fused`): a RecoverSSM verify of at least FUSED_ITEMS
# (request, head) items runs KdaFused, the previous step's commit replayed in the
# same pass; smaller steps fold the pending replays first (the deferred commit, every
# layer at the step's first KDA layer) and run the cores below. CTAs per item by
# item count: enough clusters to fill the GPU at small batches (the rows of the
# chunked verify are independent), one CTA per item from FUSED_SPLIT[-1][0] items.
# GB300, FP32 state and conv, q5, AL 4 replayed, us per layer core + FP32 commit
# (69 layers, per layer) / KdaFused / KdaFusedWS: TP8 R1 5.8 / 10.7 / -, R8 16.2 /
# 17.2 / -, R12 18.4 / 18.1 / -, R16 22.9 / 21.3 / 18.7, R32 39.6 / 38.3 / 37.9, R64
# 81.2 / 57.1 / 70.4, R96 97 / 75.4 / 64.1, R128 118 / 97.5 / 80.4; TP1 R1 15.0 /
# 19.1 / -, R2 21.6 / 22.1 / -, R4 43.9 / 39.6 / 38.0, R8 76 / 58.8 / 71.3, R16 124 /
# 96.8 / 80.2, R64 398 / 341 / 253, R128 747 / 667 / 491.
FUSED_ITEMS = {12: 192}
FUSED_DEFAULT_ITEMS = 384
FUSED_SPLIT = ((48, 8), (96, 4), (192, 2), (1 << 30, 1))


# Deferred RecoverSSM steps of at least FUSED_WS_ITEMS items run the persistent
# warp-specialized KdaFusedWS (where its shared memory fits), else KdaFused. Its CTAs
# walk the items strided (CTA c: c, c + ctas, ...); with contiguous ranges a multiple
# of the head count (TP8 R64, TP1 R8: 6 items per CTA) every CTA read the same head's
# F_B rows and the same state page offset at once, and KdaFusedWS lost to KdaFused at
# 640-1023 items. GB300 (152 SMs), FP32 state and conv, q5, 4 replayed, us per layer
# (L2 flushed) KdaFused / contiguous / strided KdaFusedWS: TP8 R16 20.5 / 19.7 / 19.4,
# R32 26.1 / 29.1 / 26.0, R48 34.6 / 38.9 / 34.8, R56 52.6 / 44.3 / 44.6, R62 57.0 /
# 44.6 / 45.6, R64 56.9 / 50.7 / 50.4, R72 58.6 / 50.5 / 50.6, R80 67.2 / 56.4 / 56.1,
# R96 - / 63.3 / 62.4, R128 - / 80.1 / 80.8; TP1 R4 - / 31.1 / 26.4, R8 58.7 / 50.0 /
# 48.7, R16 - / 80.8 / 76.2, R64 - / 254.4 / 247.4, R128 - / 491.2 / 468.9.
FUSED_WS_ITEMS = 192

# VLLM_KIMI_K3_LOW_LATENCY_DECODE=1: RecoverSSM verify steps that take KdaSplit, for the
# request counts by heads per rank in KDA_SPLIT_B_TABLE, run KdaSplitB (same bits: the
# record slot read once and the convolution windows split over the output owners);
# KDA_SPLIT_B_LEAN (heads -> request counts) adds the lean prologue (same bits) to
# KdaSplitB. TP8 (12 heads per rank) one to eight requests and TP16 (6) one request:
# measured faster in A/B (layer chain microbenchmark: in_proj -> core -> o_proj).
KDA_SPLIT_B_TABLE = "12:1-8;6:1"
KDA_SPLIT_B_LEAN = "12:1-8"


def kda_split_b_listed(spec, heads, requests):
    for item in filter(None, spec.split(";")):
        h, _, counts = item.partition(":")
        if int(h) == heads and requests in batch_table(f"{counts}:1"):
            return True
    return False


def kda_split_b(heads, requests, tokens, record):
    if not envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE or not record or tokens < 2:
        return False
    return kda_split_b_listed(KDA_SPLIT_B_TABLE, heads, requests)


def fused_split(items):
    return next(split for limit, split in FUSED_SPLIT if items < limit)


def replays(heads, requests, fused):
    """Whether a deferred RecoverSSM verify step runs KdaFused (else: flush + core)."""
    if isinstance(FUSED_ITEMS, int):  # a forced threshold (tests, benchmarks)
        return fused and heads * requests >= FUSED_ITEMS
    items = FUSED_ITEMS.get(heads, FUSED_DEFAULT_ITEMS)
    return fused and heads * requests >= items


def kind_of(tokens, record):
    return "record" if record else "verify" if tokens > 1 else "decode"


def wide(heads, requests, tokens, record):
    return heads * requests >= WIDE_ITEMS[kind_of(tokens, record)]


def stream_layout(specs, tokens) -> tuple[bool, int] | None:
    """(conv dim-first, window) when KdaStream can cp.async this step's operands
    (16-byte aligned rows and slots), else None."""
    (_, x_stride, _), conv = specs[0], specs[3]
    shape, stride, dtype = conv
    size = torch.empty((), dtype=dtype).element_size()
    window = shape[-1]
    if stride[-1] == 1 and stride[-2] == window:
        dim_first = True
    elif stride[-2] == 1:
        dim_first = False
    else:
        return None
    aligned = (stride[0] * size) % 16 == 0 and (x_stride[0] * 2) % 16 == 0
    if not dim_first:
        aligned = aligned and (stride[-1] * size) % 16 == 0
    return (dim_first, window) if aligned and window >= tokens + 2 else None


def stream_ctas(items, device):
    """Persistent CTAs (two per SM) with an equal item count each."""
    slots = 2 * torch.cuda.get_device_properties(device).multi_processor_count
    per = -(-items // slots)
    return -(-items // per)


def items_core(specs, heads, gate_mode, has_bias, device, tokens, record, fused=False):
    """KdaFused / KdaFusedWS (a deferred RecoverSSM step that replays), else KdaWS,
    KdaStream or KdaWide by the per-kind (request, head) item thresholds above
    (DEP's 96-head RecoverSSM verify takes KdaStream below KdaWS: TP1 R1 split /
    wide / stream 14.3 / 13.0 / 12.2, R2 19.2 / 19.6 / 17.8, R6 47.3 / 37.6 / 33.7
    us), or None: a KdaSplit."""
    requests = specs[0][0][0] // tokens
    items, kind = heads * requests, kind_of(tokens, record)
    if replays(heads, requests, fused):
        streamed = stream_layout(specs, tokens)
        # q = 2 (k = 1): KdaFusedWS faults (open issue), KdaFused serves it.
        if streamed is not None and items >= FUSED_WS_ITEMS and tokens >= 3:
            conv_size = torch.empty((), dtype=specs[3][2]).element_size()
            rq = specs[15][0][2]  # tokens a record holds (corrections)
            size = fused_ws.shared_bytes(tokens, rq, *streamed, conv_size)
            if size <= fused_ws.SMEM_LIMIT:
                sms = torch.cuda.get_device_properties(device).multi_processor_count
                per = max(2, -(-items // sms))
                ctas = -(-items // per)
                mode = gate_mode % 2
                return KdaFusedWS(heads, tokens, mode, has_bias, *streamed, ctas)
        return KdaFused(heads, tokens, gate_mode % 2, has_bias, fused_split(items))
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    streamed = stream_layout(specs, tokens)
    mode = gate_mode % 2
    small = kind == "record" and WS_SMALL <= items < WS_SMALL_END
    if streamed is not None and (items >= WS_ITEMS[kind] or small):
        conv_size = torch.empty((), dtype=specs[3][2]).element_size()
        if (
            specialized.shared_bytes(tokens, *streamed, conv_size)
            <= specialized.SMEM_LIMIT
        ):
            per = max(2, -(-items // sms))  # items per CTA (one CTA per SM)
            ctas = -(-items // per)
            return KdaWS(heads, tokens, record, mode, has_bias, *streamed, ctas)
    stream = items >= STREAM_ITEMS[kind] or (kind == "record" and heads >= STREAM_HEADS)
    if streamed is not None and stream:
        ctas = stream_ctas(items, device)
        return KdaStream(heads, tokens, record, mode, has_bias, *streamed, ctas)
    if wide(heads, requests, tokens, record):
        return KdaWide(heads, tokens, record, mode, has_bias, 2 * sms)
    return None


def core(specs, heads, gate_mode, has_bias, device, tokens, record, fused=False):
    """The record core of a RecoverSSM verify step (or a deferred one, `fused`):
    `items_core`'s kernel, else the record-form `recover.KdaSplit` at SCHEDULE /
    SPEC_SCHEDULE's geometry."""
    requests = specs[0][0][0] // tokens
    kernel = items_core(
        specs, heads, gate_mode, has_bias, device, tokens, record, fused
    )
    if kernel is not None:
        return kernel
    table = SCHEDULE if tokens == 1 else SPEC_SCHEDULE
    schedule = batch_table(table.get(heads, ""))
    schedule = schedule.get(requests, (0, 0, 0)) if gate_mode != 2 else (0,) * 3
    if schedule[0] >= 2 and specs[9][1][-2:] != (128, 1):  # staging needs whole rows
        schedule = (1, *schedule[1:4])  # no evict hint without staging
    # VLLM_KIMI_K3_LOW_LATENCY_DECODE (upstream, opt-in): the tuned record core.
    if kda_split_b(heads, requests, tokens, record) and schedule[0] < 2:
        if kda_split_b_listed(KDA_SPLIT_B_LEAN, heads, requests):
            schedule = (*schedule, 0, 0, 0)[:5] + (1,)
        return KdaSplitB(heads, requests, gate_mode, has_bias, schedule, tokens)
    return RecoverKdaSplit(
        heads, requests, gate_mode, has_bias, schedule, tokens, record
    )


class KdaSplitStock(RecoverKdaSplit):
    """`KdaSplit`'s rows for an FP32 state: `recover.KdaSplit` (the stock Triton
    decode's formulas and instructions, see its docstring) without records, at
    `schedule_of`'s geometry: the plain verify (q > 1) at the KdaSplit rows and
    the q = 1 decode, TP16 (6 heads) and TP8 (12 heads, without KdaSplit's TP8 fast
    math). The L2 evict-first hint marks staged traffic only (recover's assert):
    unstaged schedules (every verify's: its FP32 checkpoint stores are predicated and
    take no hint) drop it.

    F_B (the gate projection, BF16 operands, FP32 accumulation, rounded to BF16 like
    stock's `f_b_proj` output) always runs gate mode 0 with the 8-byte K order:
    one MMA chain over K in order, which gives stock's BF16 gates bit for bit at
    every measured shape. TP8's modes 1 (four chains) and 2 (FMA partials) and the
    16-byte rows (two decays per lane, early 3's staged F_B) sum K in other orders:
    the same precision, but their BF16 gates sit a rounding off stock's now and
    then, which moves that feature's decay (TP8 B64 verify: state relerr 1.5e-5 vs
    stock instead of < 1e-7). So `gate_mode` is ignored (the F_A operands are the
    same for every mode) and early 3 stages the state rows only (early 2).

    VR200 (1 GPU, 69 layers, own cold FP32 slots, CUDA graph, us
    per layer), KdaSplit (its earlier math) -> KdaSplitStock: TP16 q1 B1
    1.86 -> 1.82, B8 2.67 -> 2.64, B16 3.32 -> 3.63, B32 4.60 -> 5.19, B64 8.56 ->
    9.24; TP8 q1 B1 2.25 -> 2.32, B8 5.00 -> 4.77, B16 4.61 -> 5.21, B64 12.98 ->
    14.51; TP8 verify q4 B1 3.62 -> 3.72, B16 14.89 -> 14.04, B64 39.53 -> 40.57, q8
    B1 4.98 -> 5.34, B16 24.72 -> 22.60, B64 78.26 -> 82.58. Of that, the stock F_B
    order costs ~0 on the verify rows (<= 0.6% vs the policy's modes) and +7..13% on
    the q1 early-3 rows (the F_B staging it drops: TP16 B32 / B64, TP8 B16-64), not
    serving rows of the spec configs (q > 1); an 8-byte-order F_B staging would
    recover it.

    "Stock" is the backend the stock layer resolves: in a speculative deployment at
    the DS conv layout that is the Triton path at every head count (q = 1 and
    verify). A plain (non-speculative) deployment at 12 / 24 / 48 / 96 heads
    resolves q = 1 to the CUDA `fused_kda_decode` (fast-math exp / rsqrt: state
    relerr ~1.9e-3 vs Triton), whose math this kernel does not compute (open:
    `test_fp32_decode_q1_plain`, strict xfail)."""

    bf16_state = False

    def __init__(self, heads, batch, gate_mode, has_bias, schedule, tokens):
        schedule = tuple(schedule)
        if schedule[0] < 2:  # not staged (keeps the lean field, bitwise)
            schedule = (*schedule[:4], 0, *schedule[5:6])
        elif schedule[0] == 3:  # no staged F_B rows (their 16-byte K order)
            schedule = (2, *schedule[1:])
        super().__init__(heads, batch, 0, has_bias, schedule, tokens)
        self.narrow_fb = True


# The FP32 KdaSplit verify kernel and its record form (`record_protocol`).
SPLIT_STOCK, SPLIT_RECORD = KdaSplitStock, KdaSplitDefer
# The prepared transposed verify kernel and its record form (FP32).
COLS_KIND, COLS_RECORD = KdaVerifyCols, KdaVerifyColsDefer

_VERIFY = {
    "rows": VERIFY_ROWS, "cols": VERIFY_COLS, "wide": VERIFY_WIDE,
    "load_norm": VERIFY_LOAD_NORM,
}  # fmt: skip


def verify_table(name, capability, tokens):
    """The request-keyed verify table `name` ("rows", "cols", "wide", "load_norm")
    at `capability` with VERIFY_Q's rows for verify length `tokens` on top."""
    base = _VERIFY[name].get(capability, "")
    extra = VERIFY_Q[name].get(capability, {}).get(tokens, "")
    return batch_table(",".join(filter(None, (base, extra))))


def wide_table(capability, tokens, bf16_state):
    """The request-keyed plain verify kernel table at verify length `tokens` for
    the state dtype: FP32_VERIFY_WIDE's row for an FP32 state where it has one, else
    VERIFY_WIDE with VERIFY_Q's "wide" rows on top."""
    fp32 = None if bf16_state else FP32_VERIFY_WIDE.get(capability, {}).get(tokens)
    if fp32 is not None:
        return batch_table(fp32)
    return verify_table("wide", capability, tokens)


def wide_kind(requests, tokens, capability, bf16_state=False, gate_mode=0, heads=6):
    """The plain (not prepared) verify kernel at `requests` x `tokens`: 0 KdaSplit,
    else the `wide_table` value (`WIDE_KINDS[value - 1]`): FP32_VERIFY_WIDE for an
    FP32 state, VERIFY_WIDE / VERIFY_Q "wide" for a BF16 one.

    Open-ended: requests above the table's last row take that row's kernel (each
    wide kernel's grid is (CTAs per head, heads, B): no request cap), so any captured
    batch runs the kernel that scales instead of the default-geometry KdaSplit (~1.9x
    Wide's time at q4 B96-192, see above). An FP32 state runs `FP32_WIDE` (the
    stock-math KdaVerifyLoopStock) wherever its table names a wide kernel, at any q
    and head count, and the stock-math `KdaSplitStock` elsewhere (`make_kernel`);
    `BF16_ONLY` values need q <= 4 (else Wide). The wide kernels run gate mode 0
    without fast math (their asserts): other layers (TP8: gate mode 1, 12 heads) keep
    KdaSplit (an FP32 state: `KdaSplitStock`)."""
    if tokens == 1 or gate_mode != 0 or heads == 12:
        return 0
    if not bf16_state:  # the record protocol's loop rows (FP32_LOOP)
        loop = FP32_LOOP.get(capability, {}).get(tokens, {}).get(heads, "")
        if batch_table(loop).get(requests):
            return FP32_WIDE
    if not bf16_state:  # LoopStock on two CTAs per item (bitwise), FP32_HALF's rows
        halves = FP32_HALF.get(capability, {}).get(tokens, {}).get(heads, "")
        if batch_table(halves).get(requests):
            return FP32_HALF_KIND
    if not bf16_state and requests in fp32_split_table(capability, tokens, heads):
        return 0  # KdaSplitStock at FP32_SPLIT_Q's geometry (`schedule_of`)
    table = wide_table(capability, tokens, bf16_state)
    kind = table.get(requests)
    if kind is None and table and requests > max(table):
        kind = table[max(table)]
    if kind and not bf16_state:  # the stock-math wide verify (FP32_VERIFY_WIDE)
        kind = FP32_WIDE
        feed = batch_table(FP32_FEED.get(capability, {}).get(tokens, ""))
        if feed.get(requests):  # LoopStock with feed warps (bitwise)
            kind = FP32_FEED_KIND
    if kind in BF16_ONLY and tokens > 4:
        kind = KIND_WIDE
    return kind or 0


def schedule_of(heads, requests, gate_mode, tokens, capability, bf16_state, rows=True):
    """KdaSplit's schedule at `requests` x `tokens` (SCHEDULE / SPEC_SCHEDULE and
    the device tables on top); `rows`: the state's rows are whole and contiguous
    (staging copies them)."""
    table = SCHEDULE if tokens == 1 else SPEC_SCHEDULE
    spec = table.get(heads, "")
    if tokens == 1:
        tables = (DEVICE_SCHEDULE, BF16_DEVICE_SCHEDULE)[: 1 + bf16_state]
        overrides = (t.get(capability, {}).get(heads, "") for t in tables)
        spec = ",".join(filter(None, (spec, *overrides)))
    else:
        override = DEVICE_SPEC_SCHEDULE.get(capability, {}).get(heads, "")
        by_q = DEVICE_SPEC_SCHEDULE_Q.get(capability, {}).get(tokens, {})
        spec = ",".join(filter(None, (spec, override, by_q.get(heads, ""))))
    schedule = batch_table(spec)
    if tokens > 1 and not bf16_state:  # FP32 state: FP32_SPLIT_Q's geometries
        schedule.update(fp32_split_table(capability, tokens, heads))
    schedule = schedule.get(requests, (0, 0, 0)) if gate_mode != 2 else (0,) * 3
    if schedule[0] >= 2 and not rows:  # staging needs whole rows
        schedule = (1, *schedule[1:4])  # no evict hint without staging
    return schedule


def pick_kernel(
    specs,
    heads,
    gate_mode,
    has_bias,
    device,
    tokens=1,
    record=False,
    fused=False,
    prepared=False,
):
    """The kernel object `executable` compiles for a step shape (no GPU work):
    `core` for RecoverSSM steps (`record`, `fused`), else `make_kernel`'s kernel,
    or `items_core`'s where the tables leave the step to KdaSplit outside the record
    protocol."""
    if record or fused:
        return core(specs, heads, gate_mode, has_bias, device, tokens, record, fused)
    requests, bf16_state = specs[0][0][0] // tokens, specs[9][2] == torch.bfloat16
    capability = tuple(torch.cuda.get_device_capability(device))
    rows = specs[9][1][-2:] == (128, 1)
    schedule = schedule_of(
        heads, requests, gate_mode, tokens, capability, bf16_state, rows
    )
    if prepared:  # the prepared verify's own geometry rows (PREPARED_SCHEDULE)
        override = batch_table(PREPARED_SCHEDULE.get(capability, "")).get(requests)
        if override is not None:
            schedule = override
    options = (heads, requests, gate_mode, has_bias, schedule, tokens, bf16_state)
    records = tokens > 1 and record_protocol(tokens, bf16_state, heads, capability)
    split = wide_kind(requests, tokens, capability, bf16_state, gate_mode, heads)
    if not prepared and not records and split == 0:
        kernel = items_core(specs, heads, gate_mode, has_bias, device, tokens, False)
        if kernel is not None:
            return kernel
    return make_kernel(options, capability, prepared)


@cache
def executable(
    specs,
    heads,
    gate_mode,
    has_bias,
    device,
    tokens=1,
    record=False,
    fused=False,
    prepared=False,
):
    """`pick_kernel`'s kernel for the operand layouts `specs`, compiled."""
    args = tuple(fake(shape, stride, dtype) for shape, stride, dtype in specs)
    scalars = (cutlass.Float32(v) for v in (-5, 128**-0.5, 1e-6))
    kernel = pick_kernel(
        specs, heads, gate_mode, has_bias, device, tokens, record, fused, prepared
    )
    with torch.accelerator.device_index(device):  # (persistent kernels: its SMs)
        compiled = cute.compile(
            kernel, *args[:13], *scalars, *args[13:], make_fake_stream()
        )
    carveout = getattr(kernel, "shared_carveout", None)  # several staged CTAs per SM
    if carveout is not None:
        compiled = prepare_shared_carveout(compiled, device, carveout)
    return compiled


def make_kernel(options, capability, prepared=False) -> KdaSplit:
    """The kernel object `executable` compiles for `options` = (heads, requests,
    gate_mode, has_bias, schedule, tokens, bf16_state) (no GPU work: the constructors'
    shape / dtype asserts run here)."""
    heads, requests, gate_mode, _, _, tokens, bf16_state = options
    rows = verify_table("rows", capability, tokens).get(requests, 1)
    rows = rows if isinstance(rows, tuple) else (rows,)
    cols = verify_table("cols", capability, tokens).get(requests)
    wide = wide_kind(requests, tokens, capability, bf16_state, gate_mode, heads)
    # (the prepared kernels compute the stock verify's math for an FP32 state, on
    # `KdaInProj64(stock=True)`'s operands)
    records = tokens > 1 and record_protocol(tokens, bf16_state, heads, capability)
    if prepared and cols is not None:  # the transposed recurrence
        return (COLS_RECORD if records else COLS_KIND)(*options, cols)
    if records and (prepared or (wide and WIDE_KINDS[wide - 1] not in RECORD_FORMS)):
        raise NotImplementedError(
            f"KDA verify {requests} x q{tokens}: no record form (record_protocol)"
        )
    if prepared and rows[0] > 1:  # several state rows per thread, operands loaded once
        return KdaVerifyRows(*options, *rows)
    if prepared:  # the gates and betas arrive activated (the in-projection epilogue)
        return KdaVerifyPrepared(*options)
    if wide:  # one or two CTAs per (request, head), or the chunked verify
        kind = WIDE_KINDS[wide - 1]
        return (RECORD_FORMS[kind] if records else kind)(*options)
    if not bf16_state:  # stock math (FP32 state): verify, q = 1, TP8
        split = KdaSplitStock
        if tokens > 1:
            split = SPLIT_RECORD if records else SPLIT_STOCK
        return split(*options[:6])
    lean = tokens > 1 and capability in LEAN_VERIFY
    norm = verify_table("load_norm", capability, tokens).get(requests)
    return KdaSplit(*options, lean, bool(norm))


def deferred_supported(backend, state, lower_bound):
    """Whether the KDA metadata of the specialized decode defers a layer's RecoverSSM
    commit: the layer's RecoverSSM kernels are Triton (the stock FP32-state path) and
    the specialized FP32 commit can fold its checkpoints (FP32 [slot, H, 128, 128] on
    SM10x, a bounded gate). `recoverssm.context.KDADeferredCommitContext` takes
    the same decision (its commit backend `fp32_deferred`)."""
    from .commit import supported

    return backend == "triton" and supported(state, lower_bound)


def decode_conv_weight(weight):
    """The [3, width, D] (Q, K, V) decode layout of the [3 * D, 1, width] conv
    weight."""
    width = weight.shape[-1]
    return weight.detach().view(3, -1, width).transpose(1, 2).contiguous()


class PreparedKda:
    def __init__(self, attention, policies, conv_dim_first, prepared=()):
        """`prepared`: verify policy keys (requests, tokens) that also run on
        prepared operands."""
        bias, dt = attention.conv1d.bias, attention.dt_bias
        self.heads = attention.A_log.numel()
        self.dim, self.has_bias = self.heads * 128, bias is not None
        conv_w = decode_conv_weight(attention.conv1d.weight)
        bias, fb = dt if bias is None else bias, attention.f_b_proj.weight
        norm = attention.o_norm.weight.detach().float()  # BF16 slows the fused kernel
        self.weights = (conv_w, bias, fb, attention.A_log, dt, norm)
        self.device, self.policies = dt.device, policies
        scalars = (attention.gate_lower_bound, 128**-0.5, attention.o_norm.eps)
        self.scalars = tuple(map(cutlass.Float32, scalars))
        self.conv_dim_first, self.kernels = conv_dim_first, {}
        self.prepared, self.prepared_kernels = frozenset(prepared), {}
        # KdaVerifyHalfStock keys: the layer's output scratch and arrival counters
        self.halves: dict = {}
        # KdaVerifyPrepared's F_A reader counts per request (its last reader re-arms)
        requests = max((r for r, _ in self.prepared), default=0)
        self.readers = torch.zeros(requests, dtype=torch.int32, device=self.device)
        # RecoverSSM: verify steps leave the state checkpoint and write the records.
        records = getattr(attention, "recoverssm_records", None)
        self.records: tuple = (records.correction, records.key_gate) if records else ()
        self.backend = getattr(attention, "recoverssm_backend", None)
        self.lower_bound = attention.gate_lower_bound
        self.fused = False  # set by prepare_caches (deferred_supported)
        self.flushes: set = set()  # deferred steps that fold the replays first (keys)
        # The deferred-verify record protocol (`record_protocol`): this layer's
        # verify kernels store records, so its stock verify and the align copies
        # read the record format (`KimiK3DeltaAttention.state_records`). Decided
        # here, before the runner reads the layer's state layout.
        self.state_records = self._records_protocol(attention)

    def _records_protocol(self, attention) -> bool:
        """Whether the plain verify policies run the record protocol; sets
        `attention.state_records` when they do."""
        tokens = max((k[1] for k in self.policies if isinstance(k, tuple)), default=1)
        if tokens == 1 or self.records:
            return False
        # the recurrent state's dtype as the layer allocates it (conv, state)
        state_dtype = getattr(attention, "get_state_dtype", None)
        if state_dtype is None:  # not a served KDA layer (no state layout)
            return False
        bf16_state = state_dtype()[1] == torch.bfloat16
        capability = torch.cuda.get_device_capability(self.device)
        if not record_protocol(tokens, bf16_state, self.heads, capability):
            return False
        if getattr(attention, "kda_spec_decode_backend", None) == "flashinfer":
            raise RuntimeError(
                "Kimi K3 decode: the KDA record protocol (FP32 state) needs the "
                "native stock verify, not FlashInfer's packed decode"
            )
        attention.state_records = True
        return True

    @torch.no_grad()
    def process_weights_after_loading(self, attention):
        """Refill the derived conv weight and FP32 norm after a weight reload."""
        conv_w, *_, norm = self.weights
        conv_w.copy_(decode_conv_weight(attention.conv1d.weight))
        norm.copy_(attention.o_norm.weight)

    def _operands(self, caches, projected, slots, out, accepted=None, deferred=()):
        """Kernel tensors in launch order: 13 before the scalars, then F_B (and the
        verify step's accepted counts and RecoverSSM records; fused: the record rows
        and pending counts)."""
        conv, state = caches[:2]
        conv = conv if self.conv_dim_first else conv.transpose(-1, -2)
        w, bias, fb, a_log, dt, norm = self.weights
        d, h = self.dim, self.heads
        p = lambda start, width: projected[:, start : start + width]
        ops = (p(0, 3 * d), w, bias, conv, p(4 * d, 128), p(4 * d + 128, h), a_log, dt)
        tail = (fb,) if accepted is None else (fb, accepted, *self.records, *deferred)
        return ops + (slots, state, out, p(3 * d, d), norm) + tail

    def prepare_caches(self, caches):
        """Policy keys: a batch, or (requests, tokens) for verify steps; prepared
        operands: [requests * tokens, 4 * dim + 8] FP32."""
        # BF16 or FP32 conv window (window.py), checked before any compile
        check_conv_cache(caches[0], self.dim, self.conv_dim_first, "PreparedKda")
        if self.state_records and caches[1].dtype != torch.float32:
            raise Unsupported(
                "kda",
                None,
                f"record protocol set up for an FP32 state, bound {caches[1].dtype}",
            )
        self.flushes = set()
        self.fused = bool(self.records) and deferred_supported(
            self.backend, caches[1], self.lower_bound
        )
        for key, (pitch, mode) in self.policies.items():
            requests, tokens = key if isinstance(key, tuple) else (key, 1)
            batch, meta = requests * tokens, dict(device="meta")
            projected = torch.empty((batch, pitch), dtype=torch.bfloat16, **meta)
            out = torch.empty(batch, self.dim, dtype=torch.bfloat16, **meta)
            accepted = torch.empty(requests, dtype=torch.int32, **meta)
            record = tokens > 1 and bool(self.records)
            # RecoverSSM verify steps have one state slot (the checkpoint).
            shape = (requests, 1 if record else tokens) if tokens > 1 else (batch,)
            slots = torch.empty(shape, dtype=torch.int32, **meta)
            accepted = accepted if tokens > 1 else None
            fused = record and self.fused
            deferred: tuple = ()
            if fused and not replays(self.heads, requests, True):
                self.flushes.add(key)
            if fused:
                rows = torch.empty(requests, dtype=torch.int32, **meta)
                count = self.records[0].shape[0]  # one pending count per record slot
                deferred = (rows, torch.empty(count, dtype=torch.int32, **meta))
            operands = self._operands(caches, projected, slots, out, accepted, deferred)
            capability = torch.cuda.get_device_capability(self.device)
            bf16_state = caches[1].dtype == torch.bfloat16
            kind = wide_kind(requests, tokens, capability, bf16_state, mode, self.heads)
            if record:  # the record cores (`core`): no halves, no prepared kernels
                specs = tuple(map(layout, operands))
                options = (self.heads, mode, self.has_bias, self.device.index, tokens)
                self.kernels[key] = executable(specs, *options, True, fused)
                continue
            base = tuple(map(layout, operands))  # (the prepared kernel's, no scratch)
            if kind in HALF_KINDS and tokens > 1:  # the plain kernel's scratch
                items, device = requests * self.heads, self.device
                self.halves[key] = (
                    torch.zeros(
                        items, 2 * tokens * 128, dtype=torch.float32, device=device
                    ),
                    torch.zeros(items, dtype=torch.int32, device=device),
                )
                operands += self.halves[key]
            specs = tuple(map(layout, operands))
            options = (self.heads, mode, self.has_bias, self.device.index, tokens)
            self.kernels[key] = executable(specs, *options)
            specs = base
            if key in self.prepared:
                width = 4 * self.dim + 8
                prepared = torch.empty((batch, width), dtype=torch.float32, **meta)
                specs = (layout(prepared), *specs[1:], layout(self.readers[:requests]))
                self.prepared_kernels[key] = executable(
                    specs, *options, prepared=True
                )
        return self

    def run(
        self,
        projected,
        out,
        *,
        caches,
        slots,
        accepted=None,
        q=None,
        deferred=None,
        prepared=None,
    ):
        """`accepted` [>= B] (verify steps of `q` tokens; default: `slots`' width):
        `slots` is [>= B, q] contiguous, or [>= B, 1] (the checkpoints) under
        RecoverSSM. `deferred` (the KDA metadata's `recoverssm_deferred`): the record
        rows [>= B] and pending counts of a deferred RecoverSSM step. `prepared`: the
        verify operands of `KdaVerifyPrepared` (its key must be in `self.prepared`;
        `projected`'s F_A rows armed, see the module docstring)."""
        batch = projected.shape[0]
        key, rows = batch, batch
        extra: tuple = ()
        if accepted is not None:
            q = q or slots.shape[1]
            rows = batch // q
            key, accepted = (rows, q), accepted[:rows]
            if slots.stride() != (slots.shape[1], 1):  # e.g. a block-table slice
                slots = slots.contiguous()
            if self.records and self.fused:
                assert deferred is not None, "a deferred KDA core needs its metadata"
                extra = (deferred.record_rows[:rows], deferred.pending)
                if key in self.flushes:
                    deferred.flush()  # this core verifies from committed checkpoints
        tensors = self._operands(caches, projected, slots[:rows], out, accepted, extra)
        kernel = self.kernels[key]
        if key in self.halves and prepared is None:  # KdaVerifyHalfStock: scratch
            tensors += self.halves[key]
        if prepared is not None:
            tensors = (prepared, *tensors[1:], self.readers[:rows])
            kernel = self.prepared_kernels[key]
        views = tuple(to_cute(t, 16) for t in tensors)
        kernel(*views[:13], *self.scalars, *views[13:], stream(self.device))
        return out


# Verify shapes above the tuned rows (`runtime.wide`) whose KDA core runs the stock
# KDA forward from the in-projection rows (seam S1) instead of KdaSplit, by q ("*":
# any).
# Set from in-graph A/Bs: generic KdaSplit at B32-64 sits 7.7-8.3x its byte floor
# (sol5), the stock crossover is being measured (kdarec); empty: KdaSplit everywhere.
STOCK_ROWS: dict = {"*": ""}


def verify_kernel(
    requests, tokens, capability, bf16_state=False, gate_mode=0, heads=None
):
    """The plain (not prepared) verify kernel `executable` builds for `requests` x
    `tokens` (coverage notes): "wide", "halves", "stream3" (`wide_kind`: by the
    state dtype) or "kdasplit". `gate_mode` as the KDA policies (TP8 verify: 1);
    `heads` per rank (default: TP8's 12 with gate mode 1, else TP16's 6; the SP
    decode passes its 24)."""
    if heads is None:
        heads = 12 if gate_mode else 6
    return WIDE_NAMES[
        wide_kind(requests, tokens, capability, bf16_state, gate_mode, heads)
    ]


def choose(shape, ctx):
    """The KDA core of a wide decode shape (the runtime's family hook): KdaSplit (or
    the wide verify kernels, `wide_kind`, by the deployment's state dtype) at any
    requests and q (GENERIC), or the stock KDA core (STOCK, seam S1)."""
    if rows_policy(STOCK_ROWS, shape, default=0):
        return Choice(Path.STOCK, note="S1")
    capability = (10, 7) if ctx.arch == "rubin" else None
    gate_mode = int(ctx.tp == 8)  # the verify policies' gate mode (providers)
    kernel = verify_kernel(
        shape.requests, shape.q, capability, ctx.bf16_state, gate_mode
    )
    state = "bf16" if ctx.bf16_state else "fp32"
    return Choice(Path.GENERIC, note=f"{kernel} {shape.requests}x{shape.q} {state}")
