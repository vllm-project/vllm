# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepared KDA core. One packed projection supplies Q/K/V, the output gate, F_A and
beta; per-batch policies select the gate schedule and the projection row pitch."""

import os
from functools import cache

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream

import vllm.envs as envs

from ..common.host import fake, layout, stream, to_cute
from ..common.policy import batch_table
from . import fused_ws, specialized
from .fused import KdaFused
from .fused_ws import KdaFusedWS
from .kernel import KdaSplit, KdaSplitB
from .one_wave import KdaSplitOneWave
from .outquant import scale_bytes
from .persistent import KdaSplitPS
from .specialized import KdaWS
from .split_owned import KdaSplitOwned, fb_owned_fragments
from .split_ws import RETAIN_ITEMS, KdaSplitWF, KdaSplitWS, KdaSplitWSGlobal
from .stream import KdaStream
from .wide import KdaWide

# Hybrid q6 verification. These are captured request counts, including padding.
# Keep compilation and provider selection on the same explicit set.
AX09_REQUESTS = (8, 11, 12)
# TP8 k5 verify graphs with direct MXFP8 output, by EP width.
WFQ_REQUESTS = {48: (8, 11, 12, 13, 16)}

# KdaSplit schedule "early.lanes.occupancy.cluster.evict" per batch by heads (TP8 12,
# TP16 6), from GB300 sweeps: early predecessor-independent loads (MMA gate modes only;
# 2 also stages the state rows in shared memory, 3 also the F_B operands), lanes per
# state row, minimum CTAs per SM, CTAs per head (0: defaults) and L2 evict-first state
# traffic (staged only).
SCHEDULE = {12: "16-32:3.16.3.2.1,64:3.16.4.2.1", 6: "16:1.0.0,32-64:3.16.3.2"}
# Verify (q > 1) schedules by request count B, from GB300
# sweeps over q 4-8: no staging; eight-CTA clusters, then fewer as B grows (TP8:
# from B10 two-CTA clusters at two CTAs per SM, one wave where four-CTA clusters
# at three per SM take two: q5 B10-12 15.9-16.3 us instead of 18.9-20.7).
# A sixth field ("early.lanes.occupancy.cluster.evict.lean") turns on KdaSplit's
# lean prologue (bit-identical): set where an end-to-end A/B favored it (TP16, one
# request); other shapes keep the plain prologue.
# Attention-width shards past TP16 (A24: 4 heads per rank, A32: 3) verify one
# request with TP16's one-request schedule: KdaSplitOwned (KDA_SPLIT_B_TABLE,
# KDA_SPLIT_OWNED below). GB300 1 GPU, q8, RecoverSSM record kind, FP32 state and
# conv, L2-cold, us per layer, core (in_proj -> core chain): 4 heads KdaSplit 5.96
# (13.20) -> KdaSplitOwned 3.39 (8.38); 3 heads 6.08 (9.97) -> 3.30 (7.24); TP16
# (6) 3.44 (10.45). Outputs, state, conv and records bitwise equal to KdaSplit.
SPEC_SCHEDULE = {
    12: "1:1.8.2.8,2-4:1.8.3.8,5-9:1.8.3.4,10-12:1.8.2.2,13-16:1.8.3.2",
    6: "1:1.8.2.8.0.1,2:1.8.0.8,3-12:1.8.3.8,13-16:1.8.3.4",
    4: "1:1.8.2.8.0.1",
    3: "1:1.8.2.8.0.1",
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
# Deferred RecoverSSM (``fused``): a RecoverSSM verify of at least FUSED_ITEMS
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

# VLLM_KIMI_K3_KDA_SPLIT_WS: the steps that take KdaFusedWS run KdaSplitWS instead (the
# same per-item math as a prep and a scan kernel, every output bitwise equal), the
# global-block variant at SPLIT_GLOBAL_ITEMS. B300 serving, FP32 state and conv,
# q6, 4 replayed, us per layer KdaFusedWS / KdaSplitWS: TP8 R28 30.9 / 24.5, R40
# 41.3 / 30.5, R48 42.2 / 32.9, R64 56.8 / 43.1. Default on under
# VLLM_KIMI_K3_HYBRID_EP_MOE (GB300 hybrid TP8 x DCP8 groups: R16 / R20 / R24 16.3 /
# 16.5 / 17.9 us per layer) and VLLM_KIMI_K3_LOW_LATENCY_DECODE, off elsewhere; set
# it to override.
KDA_SPLIT = (
    envs.VLLM_KIMI_K3_HYBRID_EP_MOE or envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE
    if envs.VLLM_KIMI_K3_KDA_SPLIT_WS is None
    else envs.VLLM_KIMI_K3_KDA_SPLIT_WS
)
SPLIT_GLOBAL_ITEMS = range(577, 901)
# VLLM_KIMI_K3_LOW_LATENCY_DECODE=1: the shared-block split runs as KdaSplitWF (an
# item's prep and scan in one CTA, the operand block kept in shared memory).
KDA_SPLIT_WF = envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE
_split_workspaces: dict = {}


def split_workspace(device, items, nbytes):
    """The operand blocks `[items, nbytes]` of KdaSplitWS, shared by the layers
    (one step's layers run in order on one stream)."""
    blocks = _split_workspaces.get((device, nbytes))
    if blocks is None or blocks.shape[0] < items:
        rows = max(items, 1536)
        blocks = torch.zeros(rows, nbytes, dtype=torch.uint8, device=device)
        _split_workspaces[device, nbytes] = blocks
    return blocks[:items]


# VLLM_KIMI_K3_LOW_LATENCY_DECODE=1: RecoverSSM verify steps that take KdaSplit, for the
# request counts by heads per rank in KDA_SPLIT_B_TABLE, run KdaSplitB (same bits: the
# record slot read once and the convolution windows split over the output owners);
# KDA_SPLIT_B_LEAN (heads -> request counts) adds the lean prologue (same bits) to
# KdaSplitB. TP8 (12 heads per rank) one to eight requests and TP16 (6) one request:
# measured faster in A/B (layer chain microbenchmark: in_proj -> core -> o_proj). TP16
# two to four requests are listed so that KdaSplitOwned below covers them.
KDA_SPLIT_B_TABLE = "12:1-8;6:1-4;4:1;3:1"
KDA_SPLIT_B_LEAN = "12:1-8"
# KDA_SPLIT_OWNED (heads -> request counts, as KDA_SPLIT_B_TABLE): those KdaSplitB steps
# of eight-CTA clusters, eight lanes per state row and q = 6 or 8 run KdaSplitOwned
# instead (split_owned: each token's q / k and output owned by one CTA of the cluster;
# the same bits) at two CTAs per SM. KDA layer microbenchmark (GB300, FP32 state and
# conv, 4 replayed; us per layer exposed after the input projection, KdaSplitB /
# KdaSplitOwned, two runs): TP8 q6 R1 4.26-4.74 / 3.36, R2 5.98 / 3.46-3.49, R3 6.05 /
# 6.50; TP8 q8 R1 5.73-5.76 / 3.59-3.65, R2 7.33 / 3.78-3.79, R3 7.49 / 7.01; TP16 R1
# q6 3.81 / 2.94, q8 4.54 / 3.20. TP16 q8 (KdaSplit / KdaSplitB / KdaSplitOwned, every
# output bitwise equal to KdaSplit): R1 4.51 / 4.54 / 3.23, R2 7.36 / 5.38 / 3.55, R3
# 8.93 / 7.68 / 3.65, R4 9.14 / 7.68 / 3.71. The default covers the faster steps; set it
# to "" to keep KdaSplitB everywhere.
KDA_SPLIT_OWNED = "12:1-2;6:1-4;4:1;3:1"


def owned_schedule(schedule, heads, requests, tokens, gate_mode, has_bias, sms):
    """KdaSplitOwned's schedule for a KdaSplitB step (early, lanes, occupancy,
    cluster, evict, lean), or None where it does not apply."""
    early, lanes, _, cluster, evict, lean = (*schedule, 0, 0, 0)[:6]
    if tokens not in (6, 8) or gate_mode not in (0, 1) or has_bias:
        return None
    # Standalone TP8 verify. Eight CTAs own one head, with three resident
    # CTAs per SM. Keep SplitB for k5 B4, where it wins in the full step.
    if (
        envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE
        and sms == 152
        and heads == 12
        and gate_mode == 1
        and (requests == 3 or (requests == 4 and tokens == 8))
        and early == 1
        and lanes == 8
        and not evict
        and lean
    ):
        return (1, 8, 3, 8, 0, 1)
    if early != 1 or lanes != 8 or cluster != 8 or evict:
        return None
    if not kda_split_b_listed(KDA_SPLIT_OWNED, heads, requests):
        return None
    return (early, lanes, 2, cluster, 0, lean)


def kda_split_b_listed(spec, heads, requests):
    for item in filter(None, spec.split(";")):
        h, _, counts = item.partition(":")
        if int(h) == heads and requests in batch_table(f"{counts}:1"):
            return True
    return False


# K31_HYB_KDA_DISPATCH (default 1 since HDO landing; =0 opts out; hybrid DPxTP groups without
# VLLM_KIMI_K3_LOW_LATENCY_DECODE; in-step hdo3-a TP8 b1/b2/b4/b8 -0.202/-0.292/-0.161/-0.003 ms/step):
# RecoverSSM verify steps listed in HYB_KDA_SPLIT_B run KdaSplitB (same bits as KdaSplit: codes,
# out, state, conv, corrections, key/gate records bitwise equal in one process at TP8 R4 / R8 and
# TP4 R4), with KdaSplitB's lean prologue; 24 heads per rank (TP4) take HYB_SPEC_SCHEDULE. TP8 R1-2
# (eight-CTA clusters) take KdaSplitOwned through KDA_SPLIT_OWNED, as under LOW_LATENCY_DECODE: bitwise
# equal to KdaSplit at K31_KDA_REC4=0; at the default REC4=2 (D1e) its RecoverSSM corrections differ by
# the FP32x2 pair order only (allowed reorder; out, state, conv equal).
# GB300 1 GPU, q6, layer chain in_proj -> core -> o_proj, us per layer exposed, KdaSplit /
# switched: TP8 R1 6.34 / 4.74 (Owned), R2 7.49 / 5.31 (Owned), R4 9.18 / 8.43-8.67, R8 10.90 /
# 10.34; TP4 R3 11.7 / 9.6, R4 12.14 / 9.98 (KdaSplitB). Read at build time
# (vllm.v1.worker.gpu.k31_ab.env, so a same-boot K31_AB A/B can capture both variants).
HYB_KDA_SPLIT_B = "12:1-2;12:4-8;24:3-4"
HYB_SPEC_SCHEDULE = {24: "3-4:1.8.3.4"}


def hyb_dispatch() -> bool:
    return os.environ.get("K31_HYB_KDA_DISPATCH", "1") == "1"


_HYB_AB = [False]  # a K31_AB variant sets K31_HYB_KDA_DISPATCH: kernels chosen per capture (else the build-time kernel)


def _hyb_variant() -> str:
    """K31_HYB_KDA_DISPATCH of the current K31_AB arm (capture time), else the process env."""
    from vllm.v1.worker.gpu import k31_ab

    return k31_ab.env("K31_HYB_KDA_DISPATCH", "1") or "1"


def _hyb_values() -> set:
    from vllm.v1.worker.gpu import k31_ab

    vals = {v or "1" for v in k31_ab.values("K31_HYB_KDA_DISPATCH", "1")}
    _HYB_AB[0] = _HYB_AB[0] or len(vals) > 1
    return vals


# K31_HYB_KDA_FUSE (default 1 since hdo_next, =0 opts out; hybrid DPxTP groups without VLLM_KIMI_K3_LOW_LATENCY_DECODE;
# kda_core_hyb): deferred RecoverSSM verify steps listed in HYB_FUSE (heads -> "requests:kernel") take
# the fused path below the FUSED_ITEMS threshold too (the pending replay folded in-kernel: no per-step
# flush of 3 x (plan + conv compaction + KdaCommitF32) over all 69 layers, page traffic 192 -> 128 KB
# per item), as KdaSplitWF ("wf": KdaSplitWS's prep and scan in one CTA, the operand block in shared
# memory; the LOW_LATENCY_DECODE form) or KdaSplitPS ("ps": KdaSplitWSGlobal's prep and the persistent
# pipelined scan of the DEP build, one CTA per SM, BF16 output here: no wave cliff past 304 items).
# Outputs vs the flush + KdaSplit/B path: the replay's FP32 association differs (KdaFusedWS's
# order vs KdaCommitF32's): state and corrections within 1 FP32 ulp (allowed same-dtype reorder);
# at >= 192 items KdaSplitPS / KdaSplitWF are bitwise equal to the served KdaSplitWS.
# GB300 1 GPU, TP8 q6, layer chain in_proj -> core -> o_proj, us per layer KDA exposed (+ the flush per
# layer, 69 layers in 3 groups), today / wf / ps: R8 10.46 + 3.46 / 12.06 / 11.92; R12 12.86 + 4.9 /
# 12.78 / 13.20; R16 17.52 / 16.85 / 16.90; R20 17.97 / 17.04 / 16.99; R26 24.46 / 25.49 / 21.25;
# R32 26.99 / 27.10 / 22.34; R4 8.48 + 2.16 / 11.46 / 11.52 (no: the fused path starts at six requests);
# R6 9.97 + 2.81 / 11.47 / 11.36 (tools/kda_core_hyb, KCH-X/X2/W).
# Read at build time through vllm.v1.worker.gpu.k31_ab.env (a same-boot K31_AB A/B captures both).
HYB_FUSE = {12: "6-12:wf,13-64:ps"}
# Default on (hdo_next 12-12): same-boot K31_AB, DP1x(TP8+DCP8) EP8, 2 boots x 2 sequences each (hbench hdn-s1 /
# hdn-s1c): ACCEPT b8 -0.15 / -0.12, b12 -0.22, b16 -0.06 ms/step; b1-b4 null; no ACCEPT loss; gate under S2
# (FUSE+PF+DFORK) PASS (real AL 3.747, det v2.1 PASS, EOS); hdo15 gate under FUSE PASS (AL 3.753).
_FUSE_DEF = "1"
_FUSE_AB = [False]


def hyb_fuse_kind(heads, requests):
    """'wf' / 'ps' where K31_HYB_KDA_FUSE routes this verify step to the fused path, else None."""
    if envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE or os.environ.get("K31_HYB_KDA_FUSE", _FUSE_DEF) != "1":
        return None
    for item in filter(None, HYB_FUSE.get(heads, "").split(",")):
        counts, _, kind = item.partition(":")
        if requests in batch_table(f"{counts}:1"):
            return kind
    return None


def _fuse_variant() -> str:
    from vllm.v1.worker.gpu import k31_ab

    return k31_ab.env("K31_HYB_KDA_FUSE", _FUSE_DEF) or "0"


def _fuse_values() -> set:
    from vllm.v1.worker.gpu import k31_ab

    vals = {v or "0" for v in k31_ab.values("K31_HYB_KDA_FUSE", _FUSE_DEF)}
    _FUSE_AB[0] = _FUSE_AB[0] or len(vals) > 1
    return vals


def kda_split_b(heads, requests, tokens, record):
    if not record or tokens < 2:
        return False
    if envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE:
        return kda_split_b_listed(KDA_SPLIT_B_TABLE, heads, requests)
    return hyb_dispatch() and kda_split_b_listed(HYB_KDA_SPLIT_B, heads, requests)


def kda_split_b_lean(heads, requests):
    if envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE or not hyb_dispatch():
        return kda_split_b_listed(KDA_SPLIT_B_LEAN, heads, requests)
    return kda_split_b_listed(HYB_KDA_SPLIT_B, heads, requests)


def fused_split(items):
    return next(split for limit, split in FUSED_SPLIT if items < limit)


def replays(heads, requests, fused):
    """Whether a deferred RecoverSSM verify step runs KdaFused (else: flush + core)."""
    if fused and hyb_fuse_kind(heads, requests) is not None:
        return True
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


def core(
    specs,
    heads,
    gate_mode,
    has_bias,
    device,
    tokens,
    record,
    fused=False,
    persistent=False,
    ax09=False,
    wf_quant=False,
):
    """The KDA core for a step shape: KdaWS, KdaStream, KdaWide or KdaSplit by the
    per-kind (request, head) item thresholds above (DEP's 96-head RecoverSSM
    verify takes KdaStream below KdaWS: TP1 R1 split / wide / stream 14.3 / 13.0 /
    12.2, R2 19.2 / 19.6 / 17.8, R6 47.3 / 37.6 / 33.7 us)."""
    requests = specs[0][0][0] // tokens
    items, kind = heads * requests, kind_of(tokens, record)
    if ax09:
        # Independent compiled replay variants for hybrid verify graphs. The
        # default DEP dispatch and all other sizes keep their existing policy.
        streamed = stream_layout(specs, tokens)
        if not (
            record
            and fused
            and heads == 12
            and (requests in AX09_REQUESTS or wf_quant)
            and tokens == 6
            and streamed
            and streamed[0]
            and specs[3][2] == torch.bfloat16
            and specs[9][2] == torch.float32
            and specs[10][0] == (requests * 6, 1536)
        ):
            raise ValueError(
                "AX09 requires a supported TP8 q6 graph and deferred BF16/FP32 DS"
            )
        rq = specs[15][0][2]
        if fused_ws.shared_bytes(tokens, rq, *streamed, 2) > fused_ws.SMEM_LIMIT:
            raise ValueError("AX09 shared memory guard")
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        if wf_quant:
            if sms != 152 or not any(requests in sizes for sizes in WFQ_REQUESTS.values()):
                raise ValueError("Unsupported direct MXFP8 replay shape")
            return KdaSplitWF(heads, tokens, gate_mode % 2, has_bias, *streamed, items, rq)
        return KdaSplitPS(
            heads, tokens, gate_mode % 2, has_bias, *streamed, items, rq, sms
        )
    if replays(heads, requests, fused):
        streamed = stream_layout(specs, tokens)
        # q = 2 (k = 1): KdaFusedWS faults (open issue), KdaFused serves it.
        fuse = hyb_fuse_kind(heads, requests)
        if streamed is not None and (items >= FUSED_WS_ITEMS or fuse) and tokens >= 3:
            conv_size = torch.empty((), dtype=specs[3][2]).element_size()
            rq = specs[15][0][2]  # tokens a record holds (corrections)
            size = fused_ws.shared_bytes(tokens, rq, *streamed, conv_size)
            # K31_KDA_PS_Q8: shared_bytes is KdaFusedWS's budget (q8: ~242 KB > 227); KdaSplitPS /
            # KdaSplitWF have their own smaller layouts (both run at q8 on GB300), so the persistent DEP
            # path (default on; =0 restores the fallback) and, with =1, the hybrid K31_HYB_KDA_FUSE wf/ps
            # routes skip this check instead of falling to KdaFused (DEP: + a separate o_proj MXFP8
            # quantize). KdaFusedWS itself never runs here. DEP48 k7 in-step (12-14): -1.41 / -1.41 /
            # -4.76 ms/step at b4 / b8 / b16 per rank; reorder-only (FP32 state max diff 1.2e-7).
            ps_q8_env = envs.K31_KDA_PS_Q8
            ps_q8 = (persistent and ps_q8_env != "0") or (
                (fuse == "ps" or (fuse == "wf" and KDA_SPLIT and items not in SPLIT_GLOBAL_ITEMS)) and ps_q8_env == "1")
            if size <= fused_ws.SMEM_LIMIT or ps_q8:
                sms = torch.cuda.get_device_properties(device).multi_processor_count
                per = max(2, -(-items // sms))
                ctas = -(-items // per)
                mode = gate_mode % 2
                if persistent or fuse == "ps":
                    # The DEP build (every head on one rank): KdaSplitWSGlobal's
                    # prep and a persistent pipelined scan, one CTA per SM (every
                    # output bitwise equal to KdaFusedWS).
                    ps = KdaSplitPS(
                        heads, tokens, mode, has_bias, *streamed, items, rq, sms
                    )
                    # K31_HYB_KDA_FUSE: BF16 output (the hybrid o_proj quantizes; the
                    # K31_AB variants of a key must agree on the caller's operands).
                    ps.HYB_FUSE = not persistent
                    return ps
                if KDA_SPLIT:
                    cls = (
                        KdaSplitWSGlobal
                        if items in SPLIT_GLOBAL_ITEMS
                        else KdaSplitWF
                        if KDA_SPLIT_WF or fuse == "wf"
                        else KdaSplitWS
                    )
                    return cls(heads, tokens, mode, has_bias, *streamed, items, rq)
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
    table = SCHEDULE if tokens == 1 else SPEC_SCHEDULE
    spec = table.get(heads, "")
    if tokens > 1 and not spec and hyb_dispatch() and not envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE:
        spec = HYB_SPEC_SCHEDULE.get(heads, "")
    schedule = batch_table(spec)
    schedule = schedule.get(requests, (0, 0, 0)) if gate_mode != 2 else (0,) * 3
    if schedule[0] >= 2 and specs[9][1][-2:] != (128, 1):  # staging needs whole rows
        schedule = (1, *schedule[1:4])  # no evict hint without staging
    if kda_split_b(heads, requests, tokens, record) and schedule[0] < 2:
        if kda_split_b_lean(heads, requests):
            schedule = (*schedule, 0, 0, 0)[:5] + (1,)
        owned = owned_schedule(schedule, heads, requests, tokens, gate_mode, has_bias, sms)
        if owned is not None:
            kernel = KdaSplitOwned(heads, requests, gate_mode, has_bias, owned, tokens)
            if owned[2] == 3:
                # Match SplitB's sequential FP32 dot order in the recovery records.
                kernel.rec4 = 1
            return kernel
        return KdaSplitB(heads, requests, gate_mode, has_bias, schedule, tokens)
    return KdaSplit(heads, requests, gate_mode, has_bias, schedule, tokens, record)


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
    persistent=False,
    quant=False,
    abl="0",
    rec4="0",
    entry_wait="0",
    hyb="0",
    ax09=False,
    fuse="0",
    wf_quant=False,
    scan=None,
    paired=False,
    compact=False,
    gate_output=False,
    value_warp=False,
    tap_window=False,
):
    args = tuple(fake(shape, stride, dtype) for shape, stride, dtype in specs)
    scalars = (cutlass.Float32(v) for v in (-5, 128**-0.5, 1e-6))
    saved = {k: os.environ.get(k) for k in ("K31_KDA_ABL", "K31_KDA_REC4", "K31_KDA_ENTRY_WAIT", "K31_HYB_KDA_DISPATCH",
                                            "K31_HYB_KDA_FUSE")}
    os.environ["K31_HYB_KDA_FUSE"] = fuse  # kda_core_hyb fused-path variant (build-time arm, part of the cache key)
    os.environ["K31_HYB_KDA_DISPATCH"] = hyb  # the hybrid KDA dispatch variant (build-time arm, part of the cache key)
    os.environ["K31_KDA_ENTRY_WAIT"] = entry_wait  # KDA-SOL-9 FLUSHWAIT: wait before state/conv loads
    os.environ["K31_KDA_ABL"] = abl  # KDA32 measurement hook: the ablation is a compile-time arm
    os.environ["K31_KDA_REC4"] = rec4  # ROLE-KDA-2 D1 (4-warp recurrence), compile-time like the ablation
    try:
        kernel = core(
            specs,
            heads,
            gate_mode,
            has_bias,
            device,
            tokens,
            record,
            fused,
            persistent,
            ax09=ax09,
            wf_quant=wf_quant,
        )
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    if tap_window:
        assert heads == 12 and tokens == 6 and len(specs) == 19 and record and fused
        requests, columns = specs[8][0]
        assert columns == 1 and 1 <= requests <= 8
        if requests >= 4:
            if type(kernel) is not KdaSplitB or kernel.cluster != 4 or not kernel.lean:
                return None
        elif type(kernel) is not KdaSplitOwned:
            return None
        kernel.tap_window = True
    if value_warp and type(kernel) is KdaSplitOwned:
        kernel.value_warp = (
            kernel.early
            and not kernel.staged
            and kernel.lean
            and kernel.occupancy == 2
            and kernel.cluster == 8
            and kernel.lanes_per_row == 8
            and kernel.tuned
            and not kernel.PACK_SMALL
        )
    if gate_output and type(kernel) is KdaSplitB:
        kernel.gate_output = (
            kernel.cluster == 4
            and kernel.lean
            and kernel.tuned
            and not kernel.PACK_SMALL
        )
        # The request count 6 inherited the five-request limit from the
        # verify-row table. Restore the B6 launch bound on ordinary TP8 layers.
        if (
            kernel.gate_output
            and heads == 12
            and tokens == 6
            and specs[0][0][0] == 36
            and kernel.occupancy == 2
            and kernel.early
            and not kernel.staged
            and kernel.lanes_per_row == 8
            and not kernel.entry_wait
            and not compact
        ):
            kernel.occupancy = 3
    one_wave = paired and scan is None
    if compact or one_wave:
        # Append the two output tensors after record_rows and pending.
        rows, dim = specs[10][0]
        assert quant and len(args) == 19 and heads == 12 and record and fused
        assert dim == 1536
        if one_wave:
            assert type(kernel) is KdaSplitPS
            kernel = KdaSplitOneWave(
                heads,
                tokens,
                kernel.gate_mode,
                has_bias,
                *stream_layout(specs, tokens),
                kernel.items,
                kernel.rq,
            )
        else:
            # Recovery records and the commit stay separate at small widths.
            assert (tokens, rows // tokens) in _PACKED_VERIFY
            assert type(kernel) in (KdaSplitOwned, KdaSplitB, KdaSplit)
            kernel.PACK_SMALL = True
        with torch.accelerator.device_index(device):
            compact_exe = cute.compile(
                kernel, *args[:13], *scalars, *args[13:],
                fake((rows, dim), (dim, 1), torch.uint8),
                fake((scale_bytes(rows, dim),), None, torch.uint8),
                make_fake_stream(),
            )

        def run_compact(*tensors):
            return compact_exe(*tensors)

        run_compact.fbowned = isinstance(kernel, KdaSplitOwned)  # type: ignore[attr-defined]
        run_compact.fbfrag = one_wave  # type: ignore[attr-defined]
        run_compact.scan_type = type(kernel)  # type: ignore[attr-defined]
        return run_compact
    if paired and type(kernel) is KdaSplitPS:
        assert kernel.items in RETAIN_ITEMS and scan == (2, 2)
        kernel = KdaSplitWF(
            heads,
            tokens,
            kernel.gate_mode,
            has_bias,
            *stream_layout(specs, tokens),
            kernel.items,
            kernel.rq,
        )
        kernel.INPLACE_U = tokens == 8
        # The paired PS -> WF conversion is specific to GB300 TP8+DCP8 EP48.
        # At k7 B13-16, use lane-owned FP32 stores with full replay.
        kernel.DIRECT_CHECKPOINT = (
            tokens == 8
            and heads == 12
            and kernel.items in RETAIN_ITEMS
            and kernel.rq == 8
            and specs[9][1][-2:] == (128, 1)
        )
    # `quant`: KdaSplitPS or the direct WF replay writes the output as MXFP8 (E4M3 codes [rows, dim] and
    # 128x4-swizzled E8M0 scales, two operands after the workspace) instead of
    # BF16; other kernels leave the quantization to the consumer.
    quant = quant and (
        (isinstance(kernel, KdaSplitPS) and not getattr(kernel, "HYB_FUSE", False))
        or ((paired or (ax09 and wf_quant)) and isinstance(kernel, KdaSplitWF))
    )
    with torch.accelerator.device_index(device):
        if isinstance(kernel, KdaSplitOwned):  # operand F_B: fb_owned_fragments
            owned = cute.compile(
                kernel, *args[:13], *scalars, *args[13:], make_fake_stream()
            )

            def run_owned(*tensors):
                return owned(*tensors)

            run_owned.fbowned = True  # type: ignore[attr-defined]
            return run_owned
        if not isinstance(kernel, KdaSplitWS):
            return cute.compile(
                kernel, *args[:13], *scalars, *args[13:], make_fake_stream()
            )
        if scan is not None:
            tile, ctas = scan
            if tokens == 6 and type(kernel) is KdaSplitPS:
                # These two non-quantized widths use the one-CTA scan.
                kernel = KdaSplitWF(
                    heads,
                    tokens,
                    kernel.gate_mode,
                    has_bias,
                    *stream_layout(specs, tokens),
                    kernel.items,
                    kernel.rq,
                )
            kernel.DOT_TILE = tile
            if type(kernel) is KdaSplitWF:
                kernel.SCAN_CTAS = ctas
        if paired:
            assert type(kernel) is KdaSplitWF and quant and scan is not None
            kernel.PAIR_REDUX = True
            # Overlap prior key preparation only on the measured EP48 scan shapes.
            kernel.PRIOR_WARPS = (
                heads == 12
                and kernel.rq == tokens
                and specs[9][2] == torch.float32
                and specs[9][1][-2:] == (128, 1)
                and (
                    (
                        tokens == 8
                        and not ax09
                        and kernel.items in (*range(72, 156, 12), *RETAIN_ITEMS)
                        and scan == ((2, 2) if kernel.items > 144 else (1, 1))
                        and kernel.DIRECT_CHECKPOINT == (kernel.items > 144)
                    )
                    or (
                        tokens == 6
                        and kernel.items in RETAIN_ITEMS
                        and (not ax09 or kernel.items in (13 * heads, 16 * heads))
                        and scan == (2, 2)
                        and not kernel.DIRECT_CHECKPOINT
                        and not kernel.INPLACE_U
                    )
                )
            )
            # The upper warps can retain their half of the page only on
            # the paired k7 direct-checkpoint path with FP32 state.
            kernel.RETAIN_REPLAY = (
                kernel.PRIOR_WARPS
                and kernel.DIRECT_CHECKPOINT
                and kernel.INPLACE_U
                and tokens == 8
                and quant
                and kernel.items in RETAIN_ITEMS
            )
            # Paired k5 keeps its separate correction buffer. Decide after
            # checking the original WF layout for ordinary and AX09 owners.
            if (
                kernel.PRIOR_WARPS
                and tokens == 6
                and quant
                and kernel.items in RETAIN_ITEMS
            ):
                kernel.DIRECT_CHECKPOINT = True
                kernel.RETAIN_REPLAY = True
            # Retained EP48 B13–16 scans load their upper rows directly.
            if kernel.RETAIN_REPLAY and kernel.items in RETAIN_ITEMS:
                kernel.ROW_GROUP = 16
        blocks = split_workspace(device, kernel.items, kernel.block_bytes)
        if quant:
            kernel.QUANT_OUT = True
            # Four R2D owners contribute 24 heads each. Keep the prep occupancy
            # hint and the one-wave record prefetch distance in sync on GB300.
            if (
                persistent
                and not ax09
                and heads == 24
                and tokens == 8
                # One request contributes 96 items. Skip batches with a
                # regression or unstable control timings in the k7 sweep.
                and kernel.items in range(3 * 96, 37 * 96, 96)
                and kernel.items // 96 not in (7, 11, 22, 31, 34)
                and os.environ.get("K31_MKDEP_R2D") == "1"
                and torch.cuda.get_device_properties(device).multi_processor_count
                == 152
            ):
                kernel.PREP_MIN_BLOCKS = 4
                kernel.CPF = kernel.PREP_MIN_BLOCKS * 152
            # Four node owners pad to the longest of them.
            kernel.PACK = envs.K31_R2D_KDA_FAST and persistent and heads == 24
            rows, dim = specs[10][0]
            exe = cute.compile(
                kernel, *args[:13], *scalars, *args[13:], fake(*layout(blocks)),
                fake((rows, dim), (dim, 1), torch.uint8),
                fake((scale_bytes(rows, dim),), None, torch.uint8),
                make_fake_stream(),
            )  # fmt: skip
            view = to_cute(blocks, 16)

            def run(*tensors):  # (..., codes, scales, stream): the workspace first
                return exe(*tensors[:-3], view, *tensors[-3:])

            run.workspace = blocks  # type: ignore[attr-defined]
            run.fbfrag = kernel.FBFRAG  # type: ignore[attr-defined]
            run.scan_type = type(kernel)  # type: ignore[attr-defined]
            run.quant = True  # type: ignore[attr-defined]
            return run
        exe = cute.compile(
            kernel, *args[:13], *scalars, *args[13:], fake(*layout(blocks)),
            make_fake_stream(),
        )  # fmt: skip
        view = to_cute(blocks, 16)

        def run(*tensors):  # the workspace goes after the op's operands
            return exe(*tensors[:-1], view, tensors[-1])

        run.workspace = blocks  # type: ignore[attr-defined]
        run.fbfrag = kernel.FBFRAG  # type: ignore[attr-defined]
        run.scan_type = type(kernel)  # type: ignore[attr-defined]
        return run


def deferred_supported(backend, state, lower_bound):
    """Whether the KDA metadata of the specialized decode defers a layer's RecoverSSM
    commit: the layer's RecoverSSM kernels are Triton (the stock FP32-state path) and
    the specialized FP32 commit can fold its checkpoints (FP32 [slot, H, 128, 128] on
    SM10x, a bounded gate). `recoverssm.context.KDADeferredCommitContext` takes
    the same decision (its commit backend `fp32_deferred`)."""
    from .commit import supported

    return backend == "triton" and supported(state, lower_bound)


def fb_fragments(fb):
    """F_B [H * 128, 128] (BF16) in the gate MMA's A-fragment order (KdaSplitWS
    FBFRAG), as the same shape: for head h, warp w, m-tile m, k-chunk j and lane
    (g, q) = (lane >> 2, lane & 3), the 16 contiguous bytes at row
    ((4 h + w) * 2 + m) * 16 + 2 j + lane // 16, columns 8 (lane % 16) .. + 8 are
    the words F_B[r, c:c + 2], F_B[r + 8, c:c + 2], F_B[r, c + 2:c + 4],
    F_B[r + 8, c + 2:c + 4] with r = 128 h + 32 w + 16 m + g, c = 16 j + 4 q."""
    heads = fb.shape[0] // 128
    assert fb.shape == (heads * 128, 128) and fb.dtype == torch.bfloat16, (
        fb.shape,
        fb.dtype,
    )
    # rows (h, w, m, hi, g) x columns (j, q, word, e) -> (h, w, m, j, g, q, word, hi, e)
    parts = fb.detach().contiguous().view(heads, 4, 2, 2, 8, 8, 4, 2, 2)
    return parts.permute(0, 1, 2, 5, 4, 6, 7, 3, 8).contiguous().view(heads * 128, 128)


def decode_conv_weight(weight):
    """The [3, width, D] (Q, K, V) decode layout of the [3 * D, 1, width] conv
    weight."""
    width = weight.shape[-1]
    return weight.detach().view(3, -1, width).transpose(1, 2).contiguous()


class PreparedKda:
    """`persistent_scan`: the deferred RecoverSSM verify steps that would run
    KdaFusedWS run KdaSplitPS (set by the DEP build, which holds every head)."""

    standalone_gb300 = False

    def __init__(self, attention, policies, conv_dim_first, persistent_scan=False):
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
        # RecoverSSM: verify steps leave the state checkpoint and write the records.
        records = getattr(attention, "recoverssm_records", None)
        self.records: tuple = (records.correction, records.key_gate) if records else ()
        self.backend = getattr(attention, "recoverssm_backend", None)
        self.lower_bound = attention.gate_lower_bound
        self.fused = False  # set by prepare_caches (deferred_supported)
        self.flushes = set()  # deferred steps that fold the replays first (keys)
        self.persistent_scan = persistent_scan
        self.fb_frag = None  # F_B in fragment order, when a kernel reads it
        self.fb_owned = None  # F_B in KdaSplitOwned's order, when it runs
        # The consumer (o_proj) takes the MXFP8 output (set before prepare_caches),
        # and the verify step keys whose kernel writes it.
        self.quant_out = False
        self.quant_keys: set = set()
        self.tap_kernels = {}

    @torch.no_grad()
    def process_weights_after_loading(self, attention):
        """Refill the derived conv weight and FP32 norm after a weight reload."""
        conv_w, *_, norm = self.weights
        conv_w.copy_(decode_conv_weight(attention.conv1d.weight))
        norm.copy_(attention.o_norm.weight)
        if self.fb_frag is not None:
            self.fb_frag.copy_(fb_fragments(self.weights[2]))
        if self.fb_owned is not None:
            self.fb_owned.copy_(fb_owned_fragments(self.weights[2]))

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

    def supports_ax09(self, requests=8, *, wf_quant=False) -> bool:
        """Check the actual bound layouts before selecting persistent replay."""
        if (
            not self.fused
            or (not wf_quant and requests not in AX09_REQUESTS)
            or (requests, 6) not in self.exe_args
            or self.heads != 12
        ):
            return False
        specs = self.exe_args[requests, 6][0]
        streamed = stream_layout(specs, 6)
        return bool(
            streamed
            and streamed[0]
            and specs[3][2] == torch.bfloat16
            and specs[9][2] == torch.float32
            and specs[10][0] == (requests * 6, 1536)
            and fused_ws.shared_bytes(6, specs[15][0][2], *streamed, 2)
            <= fused_ws.SMEM_LIMIT
        )

    def ax09_variant(self, caches, quant, requests=8, *, wf_quant=False):
        """Prepare a separate verify core, sharing records and derived weights.
        Keep the original executable, external flush and output policy intact.
        """
        import copy

        alt = copy.copy(self)
        alt.policies = {(requests, 6): self.policies[requests, 6]}
        alt.kernels = {}
        alt.quant_out = quant
        alt._ax09_persistent = True
        alt.prepare_caches(caches, ax09=True, wf_quant=wf_quant)
        if alt.flushes or not alt.fused or alt.quantizes(requests * 6, 6) != quant:
            raise RuntimeError("AX09 variant does not own the expected replay/output")
        if self.fb_frag is None:
            self.fb_frag = alt.fb_frag
        return alt

    def prepare_caches(self, caches, *, ax09=False, wf_quant=False):
        """Policy keys: a batch, or (requests, tokens) for verify steps."""
        self.flushes = set()
        self.flushes_by = {}  # K31_HYB_KDA_FUSE value -> flush keys (K31_AB: per variant)
        self.quant_keys = set()
        self.exe_args = {}
        fuse_vals = _fuse_values()
        fuse_a = os.environ.get("K31_HYB_KDA_FUSE", _FUSE_DEF) or "0"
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
            # AX09 (persistent replay, its own T48 core) owns its key: it never flushes and never takes the
            # K31_HYB_KDA_FUSE route. The main core computes its flush keys per K31_HYB_KDA_FUSE value.
            if not ax09:
                for fv in fuse_vals | {fuse_a}:
                    old = os.environ.get("K31_HYB_KDA_FUSE")
                    os.environ["K31_HYB_KDA_FUSE"] = fv
                    try:
                        if fused and not replays(self.heads, requests, True):
                            self.flushes_by.setdefault(fv, set()).add(key)
                    finally:
                        if old is None:
                            os.environ.pop("K31_HYB_KDA_FUSE", None)
                        else:
                            os.environ["K31_HYB_KDA_FUSE"] = old
            if not ax09 and key in self.flushes_by.get(fuse_a, ()):
                self.flushes.add(key)
            if fused:
                rows = torch.empty(requests, dtype=torch.int32, **meta)
                count = self.records[0].shape[0]  # one pending count per record slot
                deferred = (rows, torch.empty(count, dtype=torch.int32, **meta))
            operands = self._operands(caches, projected, slots, out, accepted, deferred)
            exe_args = (
                tuple(map(layout, operands)),
                *(self.heads, mode, self.has_bias, self.device.index, tokens),
                record,
                fused,
                self.persistent_scan,
                self.quant_out and record,
            )
            self.exe_args[key] = exe_args
            if ax09:
                # This specialization owns the replay (fuse "0": the AX09 route, never KFUSE's). A hybrid
                # dispatch or KFUSE comparison must only change the stock control kernel.
                self.kernels[key] = executable(*exe_args, ax09=True, wf_quant=wf_quant)
                combos = []
            else:
                gate_output = (
                    self.standalone_gb300
                    and envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE
                    and self.heads == 12
                    and tokens == 6
                    and 4 <= requests <= 8
                    and pitch == 6288
                    and mode == 1
                    and record
                    and not self.has_bias
                    and not self.quant_out
                    and not self.persistent_scan
                )
                self.kernels[key] = executable(
                    *exe_args, hyb=_hyb_variant(), fuse=fuse_a, gate_output=gate_output
                )
                vals = _hyb_values()
                combos = [(v, f) for v in vals for f in fuse_vals] if len(vals) > 1 or len(fuse_vals) > 1 else []
            for v, fv in combos:  # K31_AB: every variant built here, never during capture
                k = executable(*exe_args, hyb=v, fuse=fv)
                if key in self.flushes_by.get(fv, ()) and os.environ.get("K31_KDA_FLUSHWAIT", "1") != "0":
                    executable(*exe_args, entry_wait="1", hyb=v, fuse=fv)
                if getattr(k, "fbfrag", False) and self.fb_frag is None:
                    self.fb_frag = fb_fragments(self.weights[2])
                if getattr(k, "fbowned", False) and self.fb_owned is None:
                    self.fb_owned = fb_owned_fragments(self.weights[2])
            if (
                tokens == 6 and 1 <= requests <= 8
                and self.standalone_gb300
                and self.fused
                and envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE
                and self.heads == 12
                and not self.has_bias
                and not self.quant_out
                and not self.persistent_scan
                and self.conv_dim_first
                and self.policies[key] == (6288, 1)
                and key in self.flushes
                and (requests >= 4 or getattr(self.kernels[key], "fbowned", False))
                and exe_args[0][3][2] == torch.bfloat16
                and exe_args[0][9][2] == torch.float32
                and exe_args[0][3][1][-2:] == (8, 1)
                and exe_args[0][9][1][-2:] == (128, 1)
            ):
                kwargs = dict(
                    abl="0",
                    rec4="0" if requests >= 4 else "2",
                    hyb=_hyb_variant(),
                    fuse=fuse_a,
                    tap_window=True,
                )
                # B4–8 use the gate warp only on ordinary layers, never at entry.
                variants = (
                    executable(
                        *exe_args,
                        value_warp=requests == 2,
                        gate_output=requests >= 4,
                        **kwargs,
                    ),
                    executable(*exe_args, entry_wait="1", **kwargs),
                )
                if all(v is not None for v in variants):
                    self.tap_kernels[key] = variants
            if getattr(self.kernels[key], "quant", False):
                self.quant_keys.add(key)
            if getattr(self.kernels[key], "fbfrag", False) and self.fb_frag is None:
                self.fb_frag = fb_fragments(self.weights[2])
            if getattr(self.kernels[key], "fbowned", False) and self.fb_owned is None:
                self.fb_owned = fb_owned_fragments(self.weights[2])
        return self

    def quantizes(self, rows, q):
        """Whether the verify step of `rows` rows (`q` per request) writes the
        MXFP8 output instead of `out` (`run` then needs `quant`)."""
        return (rows // q, q) in self.quant_keys

    def run(
        self, projected, out, *, caches, slots, accepted=None, q=1, deferred=None,
        quant=None,
    ):  # fmt: skip
        """`accepted` [>= B] (verify steps of `q` tokens): `slots` is [>= B, q]
        contiguous, or [>= B, 1] (the checkpoints) under RecoverSSM. `deferred`
        (the KDA metadata's `recoverssm_deferred`): the record rows [>= B] and
        pending counts of a deferred RecoverSSM step. `quant`: the (codes, scales)
        of the MXFP8 output, for the steps `quantizes` reports."""
        batch = projected.shape[0]
        key, rows = batch, batch
        extra: tuple = ()
        launched = False  # KDA-SOL-10 FLUSHWAIT-1: this call launched the step's deferred flush
        fz = _fuse_variant() if _FUSE_AB[0] else (os.environ.get("K31_HYB_KDA_FUSE", _FUSE_DEF) or "0")
        flushes = self.flushes_by.get(fz, set()) if _FUSE_AB[0] else self.flushes
        if accepted is not None:
            rows = batch // q
            key, accepted = (rows, q), accepted[:rows]
            if slots.stride() != (slots.shape[1], 1):  # e.g. a block-table slice
                slots = slots.contiguous()
            if self.records and self.fused:
                assert deferred is not None, "a deferred KDA core needs its metadata"
                extra = (deferred.record_rows[:rows], deferred.pending)
                if key in flushes:
                    launched = deferred.flush()  # this core verifies from committed checkpoints
        tap_window = getattr(deferred, "tap_ready", None)
        if tap_window is not None:
            assert key in self.tap_kernels and self.standalone_gb300
            accepted = tap_window
        tensors = self._operands(caches, projected, slots[:rows], out, accepted, extra)
        hyb = _hyb_variant()
        compare = (_HYB_AB[0] or _FUSE_AB[0]) and not getattr(self, "_ax09_persistent", False)
        kernel = self.kernels[key] if not compare else executable(*self.exe_args[key], hyb=hyb, fuse=fz)
        if compare and _FUSE_AB[0] and fz == "1" and key not in flushes and key in self.flushes_by.get("0", ()):
            from vllm.v1.worker.gpu import k31_ab

            k31_ab.note("hybfuse")  # the variant's capture ran the fused path where A flushes
        if compare and _HYB_AB[0] and hyb == "1":  # the variant's capture ran the hybrid dispatch path
            from vllm.v1.worker.gpu import k31_ab

            k31_ab.note("hybkda")
        # KDA32 measurement hook, read at capture time.
        ablation = os.environ.get("K31_KDA_ABL", "0")
        rec4 = os.environ.get("K31_KDA_REC4", "2")  # ROLE-KDA-2 D1 / KDA-SOL-2 D1e, read per call (capture time); default 2 (D1e), 0 opts out
        # KDA-SOL-9 FLUSHWAIT (DETDIV-1): this step's deferred flush just wrote the state/conv this core
        # reads, so the core waits on its grid dependency before those loads (K31_KDA_FLUSHWAIT=0 opts out).
        # KDA-SOL-10 FLUSHWAIT-1 (fwab18 +0.068 ms/step): only the core launched right after the flush waits;
        # every PreparedKda (one per layer) shares the flush key, so keying on the key put the wait on all
        # 68 KDA cores (~1 us/layer of lost pre-wait state/conv loads).
        flushwait = launched and key in flushes and self.records and self.fused and (
            os.environ.get("K31_KDA_FLUSHWAIT", "1") != "0")
        # The packed variant has both entry dependencies precompiled. Preserve
        # the wait on the layer that committed the deferred records.
        if tap_window is not None:
            kernel = self.tap_kernels[key][int(bool(flushwait))]
        elif hasattr(self, "after_flush"):
            kernel = self.after_flush if flushwait else self.kernels[key]
        elif flushwait:
            owned_k = getattr(kernel, "fbowned", False)  # other kernels keep their prepare-time compile args
            kernel = executable(
                *self.exe_args[key],
                abl=ablation if owned_k else "0",
                rec4=rec4 if owned_k else "0",
                entry_wait="1",
                hyb=hyb,
                fuse=fz,
            )
            if not getattr(PreparedKda, "_flushwait_logged", False):
                PreparedKda._flushwait_logged = True
                print("KDA_FLUSHWAIT engaged key=%s kernel=%s" % (key, type(getattr(kernel, "kernel", kernel)).__name__), flush=True)
        elif (ablation != "0" or rec4 != "0") and getattr(kernel, "fbowned", False):
            # Only ordinary standalone B2 verifies use the output warp for V.
            # Keep the separate post-flush launch and other recurrence modes unchanged.
            value_warp = (
                key == (2, 6)
                and self.standalone_gb300
                and envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE
                and self.heads == 12
                and self.policies[key] == (6288, 1)
                and self.fused
                and not self.has_bias
                and not self.quant_out
                and not self.persistent_scan
                and ablation == "0"
                and rec4 == "2"
            )
            kernel = executable(
                *self.exe_args[key], abl=ablation, rec4=rec4, hyb=hyb, fuse=fz,
                value_warp=value_warp,
            )
        if getattr(kernel, "fbfrag", False):  # F_B (operand 13) reordered (the selected variant's layout)
            tensors = (*tensors[:13], self.fb_frag, *tensors[14:])
        elif getattr(kernel, "fbowned", False):
            tensors = (*tensors[:13], self.fb_owned, *tensors[14:])
        views = tuple(to_cute(t, 16) for t in tensors)
        if key in self.quant_keys:
            assert quant is not None, "this KDA core writes the MXFP8 output"
            views += tuple(to_cute(t, 16) for t in quant)
        kernel(*views[:13], *self.scalars, *views[13:], stream(self.device))
        return out


# GB300 EP48 hybrid. (verify tokens, requests) maps to the scan tile,
# minimum resident CTAs for the one-CTA scan, and the existing output ABI.
# Tiles 1/2/3 process four rows over all columns, four columns, or even/odd
# columns respectively. Other deployments retain their original scan.
# A zero tile keeps the original kernel if paired packing is unavailable.
_HYBRID_SCANS = {
    (6, 6): (0, 0, False),
    (6, 7): (0, 0, False),
    (6, 8): (0, 0, True),
    (6, 9): (0, 0, False),
    (6, 10): (0, 0, False),
    (6, 11): (3, 1, True),
    (6, 12): (3, 1, True),
    (6, 13): (0, 0, True),
    (6, 14): (2, 2, False),
    (6, 15): (0, 0, False),
    (6, 16): (0, 0, True),
    (8, 6): (0, 0, False),
    (8, 7): (0, 0, False),
    (8, 8): (0, 0, False),
    (8, 9): (1, 1, False),
    (8, 10): (1, 1, False),
    (8, 11): (1, 1, False),
    (8, 12): (1, 1, False),
    (8, 13): (0, 0, False),
    (8, 14): (3, 1, False),
    (8, 15): (3, 1, False),
    (8, 16): (0, 0, False),
}


# Smaller widths keep the separate commit and pack at the output owner.
_PACKED_VERIFY = {(q, b) for q in (6, 8) for b in range(1, 6)}


def _scan_owner(attn, key, direct):
    from ...runtime.qin import b32_requests

    b, q = key
    rows = b * q
    if rows not in attn.wide:
        return None
    core = attn.core
    if direct:
        entry = attn.ax09.get(rows)
        if (
            not entry
            or entry[0] != "1"
            or rows not in attn.wf_quant_rows
            or "1" not in entry[2]
            or not core.supports_ax09(b, wf_quant=True)
        ):
            return None
        core = entry[2]["1"]
    if (
        not core.fused
        or core.persistent_scan
        or (key in core.flushes) != ((q, b) in _PACKED_VERIFY)
        or not core.conv_dim_first
        or key not in core.exe_args
        or (key in core.quant_keys) != direct
        or core.has_bias
    ):
        return None
    op = core.kernels.get(key)
    if (q, b) in _PACKED_VERIFY:
        if op is None or getattr(op, "fbowned", False) != (b <= 2):
            return None
        if b <= 2 and core.fb_owned is None:
            return None
    else:
        base = KdaSplitWF if direct or b <= 12 else KdaSplitPS
        if (
            getattr(op, "scan_type", None) is not base
            or not getattr(op, "fbfrag", False)
            or core.fb_frag is None
            or getattr(op, "quant", False) != direct
        ):
            return None
    specs, h, mode, bias, _, t, record, fused, persistent, quant = core.exe_args[key]
    if (h, mode, bias, t, record, fused, persistent, quant) != (
        12,
        1,
        False,
        q,
        True,
        True,
        False,
        direct,
    ):
        return None
    conv_types = (torch.bfloat16,)
    if q == 8 or b > 16 or b in b32_requests(q):
        conv_types += (torch.float32,)
    if (
        len(specs) != 19
        or stream_layout(specs, q) != (True, q + 2)
        or specs[0] != ((rows, 4608), (6288, 1), torch.bfloat16)
        or specs[3][2] not in conv_types
        or specs[3][0][1:] != (4608, q + 2)
        or specs[9][2] != torch.float32
        or specs[9][0][1:] != (12, 128, 128)
        or specs[10] != ((rows, 1536), (1536, 1), torch.bfloat16)
        or specs[15][0][1:] != (12, q, 128)
        or specs[15][2] != torch.float32
        or specs[16][0][1:] != (12, q, 256)
        or specs[16][2] != torch.bfloat16
    ):
        return None
    return core


def _paired_outputs(rt, layers, owners, key, direct):
    """Bind a quantized replay only if every layer can consume its output."""
    import copy

    from ...runtime.dep import _flashinfer_mx_key

    b, q = key
    keys = [_flashinfer_mx_key(a.output.mx) for a in layers]
    if any(k is None for k in keys):
        return False
    # Both verify widths use two resident CTAs beyond a single wave.
    scan = (2, 2) if b > 12 else (3 if q == 6 else 1, 1)
    if b * 12 > max(RETAIN_ITEMS):
        scan = None
    if direct:
        # Existing direct-output replays already have the correct buffers.
        ops = [
            executable(*c.exe_args[key], ax09=True, wf_quant=True, scan=scan, paired=True)
            for c in owners
        ]
        for c, op in zip(owners, ops):
            c.kernels[key] = op
        # Only these AX09 owners received the measured paired scan.
        for a in layers:
            a.paired_direct_rows.add(b * q)
        return True

    # The normal core is also used outside run_wide. Leave its BF16
    # interface intact and share its records and weights with the wide path.
    variants = []
    for c in owners:
        args = (*c.exe_args[key][:-1], True)
        variant = copy.copy(c)
        if (q, b) in _PACKED_VERIFY:
            kwargs = dict(hyb="1", fuse="1", compact=True, rec4="2" if b <= 2 else "0")
            op = executable(*args, **kwargs)
            variant.after_flush = executable(*args, entry_wait="1", **kwargs)
        else:
            op = executable(*args, hyb=_hyb_variant(), fuse="1", scan=scan, paired=True)
        variant.exe_args = {key: args}
        variant.kernels = {key: op}
        variant.quant_keys = {key}
        variants.append(variant)
    rows = b * q
    # One stream, shared across layers. Keep scale padding specific to rows.
    output = (
        torch.zeros((rows, 1536), device=rt.device, dtype=torch.uint8),
        torch.zeros(scale_bytes(rows, 1536), device=rt.device, dtype=torch.uint8),
    )
    for a, k, variant in zip(layers, keys, variants):
        a.ax09_key = k
        a.paired_outputs[rows] = output, variant
    return True


def prepare_hybrid_scans(rt):
    """Specialize only fully prepared shapes, once before graph capture."""
    from ...runtime.hybrid import MxProjection, _gb300_hybrid, _gp_seats, attention_kind
    from ...runtime.qin import b32_requests

    for a in rt.attention.values():
        if a.kind == "kda":
            a.paired_outputs = {}
            a.paired_direct_rows = set()
    q = rt.q
    # GenPhase deployments other than EP48 validated only the full graph.
    ep48 = _gb300_hybrid(rt, (6,))
    gp_seats = 0 if ep48 else _gp_seats(rt)
    if (
        not any(t == q for t, _ in _HYBRID_SCANS)
        or not (ep48 or gp_seats)
        or torch.cuda.get_device_properties(rt.device).multi_processor_count != 152
        or len(_hyb_values()) != 1
        or _fuse_values() != {"1"}
        or _HYB_AB[0]
        or _FUSE_AB[0]
    ):
        return
    layers = [a for a in rt.attention.values() if a.kind == "kda"]
    ids = {id(a.layer) for a in layers}
    if (
        len(layers) != 69
        or len(ids) != 69
        or ids != {id(x) for x in rt.layers if attention_kind(x.self_attn) == "kda"}
        or not all(
            isinstance(a.projection, MxProjection)
            and isinstance(a.output, MxProjection)
            for a in layers
        )
    ):
        return
    scans = _HYBRID_SCANS.copy()
    scans.update({(t, b): (0, 0, False) for t in (6, 8) for b in b32_requests(t)})
    if (
        _hyb_variant() == "1"
        and not envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE
        and os.environ.get("K31_KDA_REC4", "2") == "2"
        and os.environ.get("K31_KDA_ABL", "0") == "0"
        and os.environ.get("K31_KDA_TRIG_ENTRY", "0") == "0"
    ):
        scans.update(dict.fromkeys(sorted(_PACKED_VERIFY), (0, 0, False)))
    for (t, b), (tile, ctas, direct) in scans.items():
        if gp_seats and b != gp_seats:
            continue
        if t != q or b * q not in rt.wide:
            continue
        key = b, q
        owners = [_scan_owner(a, key, direct) for a in layers]
        if any(c is None for c in owners) or len({id(c) for c in owners}) != 69:
            continue
        if _paired_outputs(rt, layers, owners, key, direct):
            continue
        if not tile:
            continue
        kwargs = (
            dict(ax09=True, wf_quant=True)
            if direct
            else dict(hyb=_hyb_variant(), fuse="1")
        )
        replacements = [
            executable(*c.exe_args[key], **kwargs, scan=(tile, ctas)) for c in owners
        ]
        for c, replacement in zip(owners, replacements):
            c.kernels[key] = replacement
