# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-layer attention providers (input projection, KDA/MLA core, o-projection) and
the helpers `SpecializedDecode.build_providers` uses.

On devices with more SMs than GB300's 152 (Rubin: 212; `wide_device`) the tuned
batches take the dev branch's Rubin wiring: the in-projection tactic tables
(`WIDE_B8` / `WIDE_B16_32` / `WIDE_B64` / `WIDE_BN`, `SKINNY` / `WIDE_SKINNY`,
`PROJECTION_GENERIC`, `INPROJ_LT`, `inproj_pin`; `RubinProjection`), the KDA heads
(`HEAD_BATCHES`, `HEAD_MULTI` / `HEAD_MULTI_FP32`), the TP16 KDA fold
(`KDA_FOLD64` / `KDA_FOLD64_FP32`) and its padded rows (`KDA_FOLD_PAD`), the MLA
layers' polled o-projection input (`polled_buffers`), polled x and verify rows, and
the AttnRes carve-outs those in-projections ask for (`MLA_BEFORE_CARVEOUT`,
`HEAD_BEFORE_CARVEOUT`). Other devices keep `tp_projection` and the plain
projection -> core -> o-projection chain.

On Rubin (compute capability 10.7) TP8 / TP16 verify deployments whose captured
rows go past the tuned 64 (`runtime.decode.wide_gate`: `wide_rows`), those rows run
the dev branch's wide-row step through these providers (`Attention.run_rows`): the
in-projection, then WideDsa / PreparedMla / KdaSplit (or the stock attention seams
S1 / S2 / S2-DSA where a family's `choose` refuses the shape), then the fused wide
o-projection (`OprojUmmaRows` + the reduced-gather consumer, `WIDE_TWOSHOT`) or the
stock o-projection + all-reduce and an unfused AttnRes (seam S3)."""

from typing import Any

import torch

from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
    trtllm_gen_query_heads,
)

from ..cutedsl.attn_res.prepared import PreparedAttnRes
from ..cutedsl.common.policy import batch_table
from ..cutedsl.dsa.attn_ds import TOPK
from ..cutedsl.dsa.index import DIM, HEADS
from ..cutedsl.dsa.prepared import QUERY_HEADS, PreparedDsa, dsa_on_flashinfer
from ..cutedsl.dsa.wide import WideDsa
from ..cutedsl.dsa.wide import choose as dsa_choose
from ..cutedsl.gemm.decode import DecodeProjection, tp_projection
from ..cutedsl.gemm.mxfp8 import Mxfp8Projection
from ..cutedsl.kda.prepared import PreparedKda, wide_tuned
from ..cutedsl.kda.prepared import choose as kda_choose
from ..cutedsl.mla.dcp import PAIR_SENT, DcpBox, polled_output
from ..cutedsl.mla.prepared import PreparedMla
from ..cutedsl.mla.prepared import choose as mla_choose
from ..cutedsl.mla.query import POLLED_X
from ..cutedsl.mla.rows import VERIFY_ROWS
from ..cutedsl.oproj.mxfp8 import Mxfp8Oproj
from ..cutedsl.oproj.prepared import PreparedOproj, fused_schedule, shared_x
from ..cutedsl.oproj.prepared import choose as oproj_choose
from ..shapes import Path, Shape, refuse, rows_policy
from .seams import StockAttnRes, gate_sigmoid_mul, warm_gate

# Decode batches (tokens) prepared when the CUDA-graph capture sizes are unknown;
# otherwise the captured sizes up to PREPARED_MAX are (`runtime.decode`).
BATCHES = (*range(1, 9), 16, 32, 64)
PREPARED_MAX = BATCHES[-1]
# Rows the attention cores (MLA, DSA, their DCP mailboxes and scratch) can prepare:
# 96 requests x 5 DSpark verify tokens. Captured steps of more than PREPARED_MAX
# requests and up to this many rows run the wide step (specialized attention, stock
# o-projection, AttnRes and dense MLP); wider steps run the stock layers. The scratch,
# mailboxes and fused indexer buffers are sized from it when the runtime is built.
ATTENTION_MAX = 480  # at most moe.experts.WIDE_ROWS (1024)
# Rows up to which the specialized attention layer beats the stock one at every measured
# context (8K, 32K, 128K, AgentX; GB300, DSpark q5, fp8 KV, input projection through
# o_proj, us per layer), per (layer kind, DCP):
#   K3 MLA   TP8   R12 (60 rows) -5..-110; R16 (80) +12 at 8K, +7 at 32K
#            DCP8  R12 -18..-123; R16 +4 at 8K
#   K3.1 DSA TP8   with the per-row-count input projection (``DecodeProjection``:
#                  cuBLAS past 64 rows) every row count to the cores' maximum (stock /
#                  spec us; 8K, 32K, 128K, AgentX): R16 (80) 136.6 / 107.5, 194.8 /
#                  128.6, 262.6 / 194.2, 231.3 / 157.3; R32 (160) 176.7 / 160.0,
#                  290.4 / 200.9, 452.9 / 338.2, 370.0 / 248.7; R48 (240) 194.1 /
#                  187.3, -, 555.6 / 443.7, 488.8 / 344.9; R64 (320) 233.0 / 238.2
#                  (8K: +2%), 365.9 / 314.6, 658.1 / 539.5, 564.8 / 402.1 (1-GPU TP8
#                  rank, fp8 KV, L2 flushed). The #108 split-K projection (64-column
#                  tiles at every width) lost from R32 at 8K and capped TP8 at R16.
#            DCP8  R64 (320, the cores' maximum) still -60..-71
# The cap sits at the crossover (TP8 R64: the 8K loss is 2%, the AgentX gain 29%),
# never past what the cores prepare (ATTENTION_MAX).
SPECIALIZED_ROWS = {
    ("mla", False): 64,
    ("mla", True): 64,
    ("dsa", False): ATTENTION_MAX,
    ("dsa", True): ATTENTION_MAX,
}


# Wide steps (more rows than the whole specialized step serves, up to ATTENTION_MAX):
# the stock layer loop (AttnRes, o_proj + all-reduce, MoE / dense MLP stay stock: their
# specialized providers stop at PREPARED_MAX), with each attention layer's input
# projection and core specialized up to its kind's crossover (rows; 0: stock), per
# (layer kind, DCP). GB300, DSpark q5, fp8 KV (per layer, and per K3.1 step with
# dummy weights, ms per step):
#   K3.1 DSA  as SPECIALIZED_ROWS (projection + core + stock o_proj: TP8 and DCP8
#             to R64, DCP8 R64 -59..-70 us per layer); step DCP8 24K R16 / R32 / R48
#             31.04 -> 29.72 / 40.74 -> 39.35 / 50.17 -> 47.67, R64 57.64 -> 55.79;
#             TP8 24K R16 30.33 -> 29.55, 4K R16 / R32 29.71 -> 29.85 / 39.09 -> 38.71
#   K3 MLA    the cores lose from R16 at short contexts (SPECIALIZED_ROWS)
#   KDA       per verify kind (``recoverssm``: the deployment's KDA layers keep
#             RecoverSSM records). RecoverSSM verify: KdaSplit, then KdaWide from
#             384 (request, head) items (kda.prepared.WIDE_ITEMS), beats the stock
#             RecoverSSM verify at every batch (TP8 12 heads, FP32 state and conv,
#             q5, us per layer stock / spec: R16 39.1 / 16.1, R64 80.1 / 47.9,
#             R128 139.3 / 81.8; its commit 45.3 -> 35.4 at R64).
#             Plain verify (q state slots): KdaSplit past 16 requests is no clear
#             win over the stock KDA (step with it vs without, TP8 4K R16 -0.95 /
#             R32 +1.84, DCP8 24K R16 +0.08 / R32 +0.57 / R48 +1.77) -> stock.
#             Devices with tuned plain verify tables (kda.prepared.wide_tuned:
#             Rubin's VERIFY_WIDE / FP32_VERIFY_WIDE rows, which run the wide verify
#             kernels and the stock-math KdaSplitStock up to 512 requests) keep the
#             specialized core at every wide row (the Rubin deployments' setting).
KDA_WIDE_ROWS = {True: ATTENTION_MAX, False: 0}
WIDE_ROWS = {
    ("dsa", False): SPECIALIZED_ROWS["dsa", False],
    ("dsa", True): SPECIALIZED_ROWS["dsa", True],
    ("mla", False): 0,
    ("mla", True): 0,
}


def step_cap(dsa: bool, dcp: bool) -> int:
    """The most rows a specialized decode step takes: the crossover of every
    attention layer kind of the model (K3: MLA; K3.1: MLA and DSA), within what the
    step's providers serve (PREPARED_MAX)."""
    kinds = ("mla", "dsa") if dsa else ("mla",)
    return min(PREPARED_MAX, *(SPECIALIZED_ROWS[kind, dcp] for kind in kinds))


def wide_caps(
    dcp: bool, recoverssm: bool = False, capability: tuple[int, int] | None = None
) -> dict[str, int]:
    """Per attention layer kind, the most rows of a wide step its specialized input
    projection and core take (0: the stock attention module), at most ATTENTION_MAX.
    `recoverssm`: the KDA layers verify with RecoverSSM records; `capability`: the
    device's (major, minor), where its plain KDA verify tables are tuned (None:
    the default rows)."""
    caps = {kind: WIDE_ROWS[kind, dcp] for kind in ("mla", "dsa")}
    caps["kda"] = KDA_WIDE_ROWS[recoverssm]
    if capability is not None and wide_tuned(capability):
        caps["kda"] = ATTENTION_MAX
    assert all(0 <= rows <= ATTENTION_MAX for rows in caps.values()), caps
    return caps


# GB300's SM count: devices with more SMs (Rubin: 212) take the Rubin tables below.
GB300_SMS = 152


def wide_device(device) -> bool:
    """Whether `device` has more SMs than GB300 (the Rubin tuned-batch wiring)."""
    sms = torch.cuda.get_device_properties(device).multi_processor_count
    return sms > GB300_SMS


# Devices with more SMs than GB300's 152 (Rubin: 212), TP16: KDA batches whose input
# projection and recurrence run as one kernel (`KdaHead`; BF16 or FP32 recurrent
# state, `kda.head.head_supported`). Single-GPU chain behind an AttnRes-like
# predecessor, B8, BF16 state: -0.36 us per KDA layer.
# FP32 state, VR200 kernel bench (1-GPU KDA chain behind
# tail / AttnRes stand-ins, graph us per layer incl. stand-ins), head vs the
# in-projection -> KdaSplit pair: q1 B8 14.05 vs 16.31, q8 M8 (KdaHeadVerify) 14.92 vs
# 17.82, q8 M16 (KdaHeadMulti) 16.38 vs 20.67, q4 M8 14.24 vs 16.89. The early-tile
# re-sweep moved HEAD_TILE to 21 (kda.head); VERIFY_EARLY_LOADS / MULTI_TILE keep 21
# (their 15 / 18 / 24 arms within 1.6% or slower; multi 24 does not fit TMEM at M16).
HEAD_BATCHES = (8,)
# Rubin TP16 (BF16 state) verify rows per q whose KDA layers run the in-projection and
# the verify recurrence of several requests in one kernel (`KdaHeadMulti`: the M8
# head with a request axis) instead of the in-projection -> KdaSplit pair. 1-GPU KDA
# chain beside tail / AttnRes / o-proj footprints, M16 (2 x q8), the o-proj's PDL wait
# after the AttnRes end: 12.40 -> 9.09 us. The projection sums K in four split-K
# partials (the M8 head's split) instead of SplitKTmemGemm64's six: a stated FP32
# accumulation reorder of the projected inputs. M8 at q4 (2 x 4, k3 B2): the M8
# head's projection with all sixteen CTAs running a 4-token KDA role (the B1 x q8 head
# leaves eight idle), so k3 B2 takes k7 B1's KDA layer (head -> polled fused
# o-projection); its projection sums K in four split-K partials instead of the 8-row
# bin's two (the same stated FP32 reorder).
# FP32 state (stock math: `KdaHead.stock`, bitwise the in-projection ->
# KdaSplitStock pair): HEAD_MULTI_FP32. VR200 kernel bench (bench_kda section a, 1
# GPU, 69 layers each behind a PDL AttnRes stand-in, graph us per layer incl. the
# stand-in), head vs that pair: q8 M8 (KdaHeadVerify) 14.57 vs 17.92, q8 M16 16.05 vs
# 20.75, q4 M8 13.89 vs 16.77, q1 B8 13.70 vs 16.18.
HEAD_MULTI = {8: "16:1", 4: "8:1"}
# FP32 state: q8 only. TP16 4-node step A/B (as KDA_FOLD64_FP32's), pair -> head: q8
# M8 (C1) 5470.2 -> 5261.1 (-3.8%), q8 M16 (C8) 7173.3 -> 7025.9 (-2.1%). The q4 M8
# head (B2) saves ~177 us at c256's config but no q4 deployment serves B2 in steady
# state, while a head layer's set-up moves the rows it does not serve (M256 +6..+16,
# M512 +15 us): q4 keeps the pair.
HEAD_MULTI_FP32 = {8: "16:1"}
# Devices with more SMs than GB300's 152 (Rubin: 212), TP16 B<=8, by rows. KDA: 102 CTAs
# (split 2) instead of 204, so every CTA starts and preloads its weights beside the
# 56-CTA AttnRes. MLA: SplitKTmemGemm, M128 tiles split over K by 7 (161 CTAs in
# clusters of 7, 16 K tiles of 64 each), 12 ring stages, 15 K tiles staged in tensor
# memory as they land, owners 4 (one-hop reduce-scatter); with the preceding AttnRes at
# carve-out 100 (`MLA_BEFORE_CARVEOUT`) every CTA is resident and preloaded before x
# lands. 1-GPU MLA chain (tail -> AttnRes -> in-proj -> MlaQuery), us/layer vs
# (64, 8, 4, 12): -0.8 cold, -0.66 warm (without the carve-out: +1.0). Split 7 sums the
# FP32 partials over K/7 in rank order (an accumulation reorder of split 4). The K3.1
# DSA rows (3040: 24 M tiles) split K by 4 (96 CTAs, 11 ring stages): 1-GPU DSA chain
# (MoE-tail stand-in -> carve-out-100 AttnRes -> in-projection -> consumer, cold
# weights), us per layer at B8 (p10-p90): split 4 12.00 (11.96-12.05), split 7 12.56
# (12.24-12.89), (64, 8, 4, 8) 15.87, with the B8 next-attention prefetch 17.37.
WIDE_B8 = {
    3216: (64, 8, 2, 12),
    2880: (128, 8, 7, 12, 15, None, 4),
    3040: (128, 8, 4, 11, 15, None, 4),
}
# Preferred shared-memory carve-out of the AttnRes before an MLA or DSA layer whose
# input projection runs SplitKTmemGemm (its ~220 KB CTAs then fit beside the AttnRes
# CTAs).
MLA_BEFORE_CARVEOUT = 100
# Preferred shared-memory carve-out of the AttnRes before a KdaHead layer: at the
# driver default its small-smem CTAs leave their ~56 SMs in a 32 KB configuration,
# where no KdaHead CTA fits; at 100 a KdaHead CTA (which asks only for the shared
# memory it uses) is placed beside an AttnRes CTA while the AttnRes waits for the MoE
# output.
HEAD_BEFORE_CARVEOUT = 100
# Devices with more SMs than GB300's 152 (Rubin), B64 (spec verify B8 x q8): split-K
# stages of both in-projections (64, 64, 2, stages). 1-GPU, cold weights, us per call
# after a 10 us PDL predecessor, MLA rows: 6 stages 7.75 vs 5 stages 8.34 (KDA rows
# already 6: 8.04). Same split and MMA order: bitwise identical.
WIDE_B64_STAGES = 6
# Devices with more SMs than GB300's 152 (Rubin), per TP: verify rows (8 requests x q
# tokens) whose KDA in-projection (the WIDE_B64 tactic; x through a 3-D map of 8 token
# columns per request at q < 8) runs KdaSplit's input prologue in its epilogue
# (KdaInProj64: conv, activations, q / k norms, the conv window) and whose verify
# recurrence reads those operands (KdaVerifyPrepared). One gate for both: the epilogue
# rewrites the conv window that KdaSplit would read. TP16 B8 x q8 (1-GPU, the
# in-projection -> verify chain behind an AttnRes-like predecessor and before an
# o-projection stand-in): 14.85 vs 16.05 us per layer for the plain projection ->
# KdaSplit. Rows 32 (q4): 11.29 vs 11.77 us per layer. Rows 40 / 48 (q 5 / 6) fold
# bitwise, untimed. An FP32 state (the production precision) folds by
# KDA_FOLD64_FP32: the epilogue and the prepared verify then compute the stock
# verify's math (KdaInProj64 / KdaVerifyPrepared with `stock`; bitwise the
# stock-math KdaSplitStock pair).
KDA_FOLD64: dict[int, str] = {16: "32:1,64:1"}
# FP32 state: B8 x q8 (and q6 B8, 48 rows). TP16 4-node step A/B (VR200, the whole
# decode step, median us of the max over 16 ranks, two processes per arm on the same
# nodes): no fold (KdaSplitStock) -> the stock-math fold at q8 M64 11648.9 -> 11576.3
# (-0.62%); the q4 fold paid nothing at step level, so q4 keeps KdaSplitStock.
KDA_FOLD64_FP32: dict[int, str] = {16: "48:1,64:1"}
# Per (compute capability, TP), verify rows of fewer than 8 requests that run the
# 8 x q fold above with padding requests appended (slot 0, accepted 1;
# `Attention.fold_pad`): x keeps its rows (the fold's x tiles load zeros past them;
# token columns are independent) and the fold computes the in-projection ->
# KdaSplitStock pair's math, so every real row is bitwise the pair's. Rubin TP16 B3-B7
# at q8 (24-56 rows): the served Rubin tuning (`tuning.VERSION`, formerly
# K31PL_FOLD_ROWS=24-56:1, set on every served render). Other devices: those rows run
# the pair.
KDA_FOLD_PAD: dict[tuple[int, int], dict[int, str]] = {(10, 7): {16: "24-56:1"}}
# Per TP, q8 verify rows of 9-12 requests (FP32 state) whose KDA layer runs the fold at
# the 96-column tile (`Attention.fold96`: KdaInProj64 N96, FOLD96_TACTIC, 12 request
# columns with padding requests appended, slot 0 / accepted 1, the projection's stores
# clipped to the b real rows) and the prepared verify (KdaVerifyColsDefer, at the real
# B on the fold's first b prepared rows; prepared.VERIFY_COLS / PREPARED_SCHEDULE).
# Every real row is bitwise the in-projection -> verify pair's. 1-GPU KDA chain
# (production AttnRes stand-in, carve-out 100, landed -> KDA done, within process) vs
# the pair: B9 / B10 / B11 / B12 -1.28 / -1.15 / -2.53 / -1.92 us per layer (SOL-KDA
# c5). Only where the 8 x q fold is built (Rubin). TP16: 72-96 rows (q8 B9-B12).
KDA_FOLD96_FP32: dict[int, str] = {16: "72-96:1"}
# The N96 fold's tile (WIDE_BN's 81-96 row, without its ring stages) and its requests.
FOLD96_TACTIC, FOLD96_REQUESTS = (128, 96, 6, 8), 12


def fill_padded(padded_slots, padded_accepted, slots, accepted, requests, q):
    """A padded fold's operands: the step's first `requests` spec slots [., q] and
    accepted counts copied in; the rows past them stay padding (slot 0, accepted 1)."""
    padded_slots[:requests].copy_(slots[:requests, :q])
    padded_accepted[:requests].copy_(accepted[:requests])


def run_fold96(fold, core, x, projected, prepared, out, *, caches, slots, accepted,
               padded):  # fmt: skip
    """The KDA_FOLD96_FP32 layer body at b = rows of `x` (b / q requests): the N96
    fold over FOLD96_REQUESTS request columns (`padded` = its (slots, accepted);
    x's TMA loads zeros past b) with its projection stores clipped to `projected[:b]`
    (the rows the verify polls and re-arms: rows past b keep their armed sentinel), then
    the prepared verify at the real B. `prepared`: >= FOLD96_REQUESTS q rows."""
    b, (pslots, paccepted) = x.shape[0], padded
    rows = FOLD96_REQUESTS * fold.tokens
    fold.run(
        x, projected[:b], prepared[:rows], caches=caches, slots=pslots,
        accepted=paccepted,
    )  # fmt: skip
    core.run(
        projected[:b], out, caches=caches, slots=slots, accepted=accepted,
        prepared=prepared[:b],
    )  # fmt: skip
    return out
# Devices with more SMs than GB300's 152 (Rubin), TP16 bins 16-64, by rows:
# SplitKTmemGemm64 (128, 64, split, x's slots, 14): the weights of each 128-row tile's K
# slice staged in tensor memory (and shared memory) before the PDL wait, clusters of
# `split` (Rubin co-schedules 28 clusters of 6 and 24 of 7 such CTAs: KDA's 26 tiles
# take 6, MLA's 23 take 7), one-hop DSMEM reduce-scatter. 1-GPU, cold weights, us per
# call after a 10 us carve-out-100 PDL predecessor (56 small CTAs) vs (64, 64, 2, 6):
# KDA 4.52 vs 7.72, MLA 4.29 vs 7.53. The 16- and 32-row bins too (5 us predecessor, us
# per call at 16 / 24 / 32 rows vs (64, 16, 2, 10) / (64, 32, 2, 8)): KDA 3.84 / 3.88 /
# 3.97 vs 4.86 / 5.68 / 5.71, MLA 3.69 / 3.71 / 3.82 vs 4.64 / 5.64 / 5.72; the 8-row
# bin keeps its tactics. Sums the split partials in rank order (an FP32 accumulation
# reorder of split 2). The DSA rows (24 tiles) take KDA's split 6 (M40 / M48 / M64
# 18.10 / 18.14 / 18.83 us per layer vs (64, 64, 2, 6) 20.22 / 20.17 / 20.86).
WIDE_B64 = {
    3216: (128, 64, 6, 14, 14),
    2880: (128, 64, 7, 16, 14),
    3040: (128, 64, 6, 14, 14),
}
# Devices with more SMs than GB300's 152 (Rubin), TP16 MLA rows, 9-32 verify rows: the
# WIDE_B8 kernel (SplitKTmemGemm: 15 tensor-memory tiles, a dedicated owner mailbox, no
# cluster barrier before the reduce-scatter) with 16 / 32 token columns instead of the
# 64-column WIDE_B64 kernel, with the ring stages that fit beside three AttnRes CTAs
# (217 / 207 KB, carve-out 100). Same split-7 K slices and rank-order sums as WIDE_B64.
# The DSA rows: split 4 at 9-16 rows (M16 15.19 us per layer, split 7 15.80,
# (64, 16, 2, 10) 16.34); 17-32 rows keep split-K (M24 / M32 18.00 / 18.17).
WIDE_B16_32 = {
    2880: {16: (128, 16, 7, 10, 15, None, 4), 32: (128, 32, 7, 6, 15, None, 4)},
    3040: {16: (128, 16, 4, 8, 15, None, 4), 32: (64, 32, 2, 8)},
}
# Devices with more SMs than GB300's 152 (Rubin), TP16 verify rows above the 64-row
# bin, by in-projection rows (KDA 3216, MLA 2880): SplitKTmemGemm64 with one N tile of
# 80 / 96 token columns (13 A tiles in tensor memory beside the accumulator, 8 x
# slots) instead of PROJECTION_GENERIC's split-K. WIDE_B64's split (6 / 7) and
# rank-order owner sums: every row's output is bitwise the 64-row kernel's on that row.
# 1 GPU, cold weights, us per call behind a MoE-tail stand-in and an AttnRes stand-in
# (carve-out 100), split-K -> this, KDA / MLA: M72 9.34 -> 4.99 / 8.94 -> 4.90, M80
# 9.36 -> 4.99 / 8.98 -> 5.05, M88 9.36 -> 8.03 / 9.00 -> 7.77, M96 9.36 -> 8.11 / 9.02
# -> 7.86. N128 at 97-128 rows loses: split-K stays there.
WIDE_BN = {
    3216: "65-80:128.80.6.8.13,81-96:128.96.6.8.13",
    2880: "65-80:128.80.7.8.13,81-96:128.96.7.8.13",
}
# B1 / B2 skinny GEMM tactics (block size, outputs per block, K unroll) by rows, and on
# devices with more SMs than GB300's 152 by in-projection rows: 8 outputs per CTA at
# B1; the KDA rows run B2 on split-K.
SKINNY = {1: (128, 4, 1), 2: (64, 4, 2)}
WIDE_SKINNY = {3216: {1: (128, 8, 1)}, 2880: {1: (128, 8, 1), 2: (64, 4, 2)}}
# Token-row bins of the tested in-projection tactics.
BINS = (8, 16, 32, 64)
# Rows above the tested bins (M = requests x q), by q ("*": any): a generic, untuned
# split-K tactic. The shape-dynamic split-K GEMM repeats its N tile over the rows, so
# one compile serves every such batch. Rows without an entry run cuBLAS (the stock
# GEMM): 1 GPU, cold weights, us per call, 64.64.2.6 vs cuBLAS, KDA (3216 x 7168) /
# MLA (2880 x 7168): M128 8.73 / 8.47 vs 9.30 / 10.51; M256 17.1 / 16.8 vs 9.82 /
# 9.76; M512 33.7 / 32.2 vs 13.06 / 12.92. Keyed by TP: TP8 (KDA 6288 / DSA 3808 x
# 7168 per rank) runs cuBLAS there (VR200, us per call 64.64.2.6 / cuBLAS: 6288
# M68-128 27.2-28.2 / 17.6-18.0; 3808 M68-128 22.2-22.9 / 15.8-17.0).
PROJECTION_GENERIC = {16: {"*": "65-128:64.64.2.6"}}
# The TP8 in-projection pitches' measured cuBLAS choice above the bins (inproj_note).
TP8_INPROJ = {6288, 3808}
# The most rows the generic split-K tactics serve (dense layer included); above, the
# projections run cuBLAS.
GENERIC_ROWS = 128
# Rubin TP16 wide rows (token rows, by in-projection rows: KDA 3216, MLA 2880) whose
# cuBLAS in-projection runs with torch's cuBLASLt preference: cuBLAS's heuristic pick
# is banded and loses there. Both libraries sum K in the same order at these rows
# (outputs bitwise equal at every 4th row of 164-768). 1 GPU, 8 cold weight copies,
# graphs of 16 calls, us per call cuBLAS -> cuBLASLt (ABBA): KDA 260-288 10.8 -> 10.4,
# 292-336 11.9 -> 11.1, 388-448 13.0 -> 12.4, 452-464 13.6 -> 12.5, 468-480 13.0 ->
# 12.4, 516-576 15.2 -> 13.9; MLA 292-320 11.6 -> 11.0, 324-384 16.3 -> 11.0-12.7,
# 388-512 12.6 -> 12.1, 516-576 19.9 -> 13.6. Rows outside the table keep torch's
# default library, the stock layer's GEMM. TODO(tune): the K3.1 DSA rows (3040, no
# entry: cuBLAS).
INPROJ_LT = {
    3216: "260-336:1,388-480:1,516-576:1",
    2880: "292-576:1",
}


def inproj_pin(weight, kind, split_k, batches, sms, tp):
    """Rubin TP16 in-projection rows above the split-K tactics (`split_k`: their
    rows, or an engine whose `kernels` they key) that have a pinned cuBLASLt
    algorithm (`ltpin` `kda_in_tp16` / `dsa_in_tp16`, measured at exactly these
    rows): one LtPin over them, else None (cuBLAS / `INPROJ_LT`)."""
    from ..cutedsl.gemm.ltpin import LtPin, pinned_rows, shape_name

    if sms <= GB300_SMS or tp != 16:
        return None
    name = shape_name(*weight.shape, "bf16")
    if name is None or not name.endswith("_tp16"):
        return None
    measured = pinned_rows(name)
    split = getattr(split_k, "kernels", split_k)
    rows = [b for b in batches if b not in split and b in measured]
    if not rows:
        return None
    return LtPin(f"{kind}_in", *weight.shape, rows, device=weight.device)


def projection_policies(tp, rows, batches, sms=GB300_SMS, q=1):
    """Split-K (M tile, N tile, split, stages[, Rubin tensor-memory fields]) per
    execution rows' next tested bin. On GB300-class devices wider batches take 64-row
    N tiles (`tp_projection` runs cuBLAS past 64 rows); on devices with more SMs
    than GB300's 152 the Rubin tables apply and rows above the bins take `WIDE_BN`
    or `PROJECTION_GENERIC` (no entry: cuBLAS, `RubinProjection`)."""
    policies = {}
    tactic: tuple[int | None, ...]
    wide = sms > GB300_SMS
    bn = batch_table(WIDE_BN.get(rows, "")) if wide and tp == 16 else {}
    for batch in batches:
        n = next((b for b in BINS if batch <= b), None)
        if n is None and not wide:
            n = 64
        if n is None:
            if batch in bn:
                policies[batch] = bn[batch]
                continue
            shape = Shape(batch, q)
            tactic = rows_policy(PROJECTION_GENERIC.get(tp, {}), shape, default=None)
            if tactic is not None:  # else cuBLAS (`RubinProjection`)
                policies[batch] = tactic
            continue
        if wide and tp == 16 and n in WIDE_B16_32.get(rows, {}):
            tactic = WIDE_B16_32[rows][n]
        elif wide and n in (16, 32, 64) and tp == 16 and rows in WIDE_B64:
            tactic = WIDE_B64[rows]
        elif wide and n == 8 and rows in WIDE_B8:
            tactic = WIDE_B8[rows]
            if tp == 16 and rows == 2880 and POLLED_X[16].get(batch):
                # MlaQuery polls x: no element may be its 0xFFFF sentinel
                tactic += (1,)
        elif rows == 6288 and (tp == 8 or n > 8):
            tactic = (64, 64, 1, 6) if n == 64 else (128, n, 2, 5 if n == 32 else 6)
        else:  # TP16 KDA B64: a sixth stage, -0.7 us per layer in the KDA chain
            stages = {8: 8, 16: 10, 32: 8, 64: 6 if rows == 3216 else 5}[n]
            if wide and n == 64:  # Rubin MLA B64 too (`WIDE_B64_STAGES`)
                stages = WIDE_B64_STAGES
            tactic = (64, n, 4 if n == 8 else 2, stages)
        policies[batch] = tactic
    return policies


def rubin_tactics(pitch, tp, batches, policies) -> dict:
    """`DecodeProjection` tactics of a Rubin in-projection: the split-K tactic
    `policies` names, else cuBLAS with torch's cuBLASLt preference at the
    `INPROJ_LT` rows (TP16), else cuBLAS."""
    lt = batch_table(INPROJ_LT.get(pitch, "") if tp == 16 else "")
    tactics: dict = {}
    for b in batches:
        if b in policies:
            tactics[b] = ("split_k", policies[b])
        elif lt.get(b):
            tactics[b] = ("lt", None)
        else:
            tactics[b] = ("cublas", None)
    return tactics


class RubinProjection:
    """A Rubin (more SMs than GB300's 152) attention in-projection: the skinny GEMM
    at its B1 / B2 rows (static K: two weight tiles loaded before the PDL wait), the
    `projection_policies` split-K tactics, the pinned cuBLASLt GEMM at its measured
    rows (`inproj_pin`), cuBLASLt at `INPROJ_LT` rows and cuBLAS elsewhere
    (`DecodeProjection` kinds; the dev branch's `SkinnyProjection` over
    `PreparedProjection`). Every tactic sums K in FP32 and rounds once to BF16."""

    def __init__(self, weight, batches, policies, *, kind, tp, sms, skinny=SKINNY):
        from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
            SkinnyGemmConfig,
            shape_dynamic_skinny_gemm,
        )

        self.weight, k = weight, weight.shape[1]
        pitch = weight.shape[0]
        tactics = rubin_tactics(pitch, tp, batches, policies)
        family = f"{kind}_in"
        self.fallback = DecodeProjection(
            weight, tuple(batches), tactics, family=family, strict=False
        )
        self.pin = inproj_pin(weight, kind, policies, batches, sms, tp)
        self.gemm = shape_dynamic_skinny_gemm
        self.configs = {m: SkinnyGemmConfig(m, *t, 8, k) for m, t in skinny.items()}
        for m, cfg in self.configs.items():  # compile before capture
            self.gemm(weight.new_zeros(m, k), weight, cfg, None)

    def kind(self, rows) -> str:
        """The engine of `rows` rows (coverage notes, `inproj_note`)."""
        if rows in self.configs:
            return "skinny"
        if self.pin is not None and rows in self.pin.plans:
            return "pin"
        return self.fallback.engine(rows)

    def run(self, x, out):
        rows = x.shape[0]
        cfg = self.configs.get(rows)
        if cfg is not None:
            return self.gemm(x, self.weight, cfg, None)
        if self.pin is not None and rows in self.pin.plans:
            return self.pin.run(self.weight, x, out)
        return self.fallback.run(x, out)


def inproj_note(attention, b) -> str:
    """The coverage note of an attention's in-projection at `b` rows: the
    specialized GEMM, or the stock cuBLAS GEMM with its measured reason
    (`PROJECTION_GENERIC` / `INPROJ_LT`; TODO(tune) where none exists)."""
    projection = attention.projection
    if getattr(attention, "mx_in", False):
        return f"inproj mxfp8 {projection.engine(b)}"
    if not isinstance(projection, RubinProjection):
        return f"inproj {projection.engine(b)}"
    kind = projection.kind(b)
    if kind == "pin":
        return "inproj pinned cuBLASLt (ltpin: the measured best above split-K)"
    if kind not in ("cublas", "lt"):
        return f"inproj {kind}"
    library = "cuBLASLt" if kind == "lt" else "cuBLAS"
    pitch = projection.weight.shape[0]
    if pitch in INPROJ_LT:
        why = "split-K loses above 128 rows: M256 17.1 vs 9.8 us"
    elif pitch in TP8_INPROJ:
        why = "TP8: split-K 64.64.2.6 loses at 65-192 rows: 6288 M128 28.2 vs 18.0 us"
    else:  # the K3.1 DSA rows (3040): no measurement of either choice
        why = f"{pitch}-row projection unmeasured vs split-K / cuBLASLt: TODO(tune)"
    return f"inproj stock {library} ({why})"


def fold_pad_rows(capability, tp, batches, q) -> frozenset[int]:
    """`KDA_FOLD_PAD`'s rows among `batches` at this compute capability / TP / q:
    whole requests, fewer than 8 of them."""
    pad = batch_table(KDA_FOLD_PAD.get(tuple(capability), {}).get(tp, ""))
    return frozenset(b for b in batches if pad.get(b) and b % q == 0 and b < 8 * q)


def scratch(runtime, name, shape, dtype=torch.bfloat16):
    if name not in runtime.buffers:
        runtime.buffers[name] = torch.empty(shape, device=runtime.device, dtype=dtype)
    return runtime.buffers[name]


def bf16_weight(linear):
    """A linear's weight, which the specialized decode reads as a BF16 [N, K]
    matrix; refuses (never silently misreads) a quantized layer."""
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    weight = linear.weight
    if (
        not isinstance(linear.quant_method, UnquantizedLinearMethod)
        or weight.dtype != torch.bfloat16
    ):
        raise ValueError(
            f"Kimi K3 specialized decode needs BF16 projections, got "
            f"{type(linear.quant_method).__name__} ({weight.dtype}) in "
            f"{getattr(linear, 'prefix', type(linear).__name__)}"
        )
    return weight


# Linears of a decoder layer the TP providers never read: stock absorbs `kv_b_proj`
# into W_UK / W_UV at load (the decode reads those).
UNREAD_LINEARS = ("kv_b_proj",)
# Unquantized linears stock keeps in another dtype, read as that dtype: the KDA
# short-convolution taps (`KimiDeltaAttention.conv1d`, FP32).
LINEAR_DTYPES = {"conv1d": torch.float32}
# Linears of a KDA layer the TP providers may also read as online MXFP8 (the NVFP4
# `modelopt_mixed` checkpoint), once the online-MXFP8 linears (`kimi_k3/nvidia/mxfp8`)
# are in the tree: the in-projection (`Attention`: `gemm.mxfp8.Mxfp8Projection`) and
# the o-projection (`oproj.mxfp8.Mxfp8Oproj`).
KDA_MXFP8_LINEARS = ("self_attn.in_proj_qkvgfab", "self_attn.o_proj")


def mxfp8_kda_linear(decoder, name, module):
    """Whether `module` (`name` in `decoder`) is a KDA projection the TP
    providers read as online MXFP8 (`KDA_MXFP8_LINEARS`). Without the online-MXFP8
    linears module, none is (such a linear is then refused as quantized)."""
    if attention_kind(decoder.self_attn) != "kda" or name not in KDA_MXFP8_LINEARS:
        return False
    try:
        from ...mxfp8 import is_mxfp8_linear
    except ModuleNotFoundError:
        return False
    return is_mxfp8_linear(module)


def check_bf16_projections(decoder, own=()):
    """Every linear of a decoder layer the TP (non-SP) providers read (attention
    projections, AttnRes, router, latent MoE down / up, shared experts, dense MLP)
    as a BF16 [N, K] matrix (`LINEAR_DTYPES`: in its stock dtype): refuses a
    checkpoint-quantized one (e.g. ModelOpt MXFP8 or NVFP4) at build instead of
    programming its packed bytes as BF16. `own`: linears a provider reads in their
    checkpoint format and checks itself (e.g. `moe.nvfp4.Mxfp8SharedExpert`'s
    online-MXFP8 shared expert)."""
    from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod

    owned = {id(linear) for linear in own}
    for name, module in decoder.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        if not isinstance(module, LinearBase) or leaf in UNREAD_LINEARS:
            continue
        if id(module) in owned or mxfp8_kda_linear(decoder, name, module):
            continue
        dtype = LINEAR_DTYPES.get(leaf)
        if dtype is None:
            bf16_weight(module)
        elif (
            not isinstance(module.quant_method, UnquantizedLinearMethod)
            or module.weight.dtype != dtype
        ):
            raise ValueError(
                f"Kimi K3 specialized decode needs an unquantized {dtype} {leaf}, "
                f"got {type(module.quant_method).__name__} ({module.weight.dtype}) "
                f"in {getattr(module, 'prefix', name)}"
            )


def routed_format(method) -> str:
    """A routed-experts quant method's name and backend for refusal messages."""
    backend = getattr(method, "mxfp4_backend", None)
    backend = getattr(backend, "value", backend)
    text = type(method).__name__
    return text if backend is None else f"{text} (backend {backend})"


def mxfp4_experts(routed):
    """(w13, w13 scales, w2, w2 scales) of a layer's routed experts as
    `PersistentExperts` reads them, which only exists for stock's MXFP4 experts:
    `Mxfp4MoEMethod` on the FlashInfer TRT-LLM MXFP4 x MXFP8 backend (its weight
    and scale layout; its MXFP8 activations), packed E2M1 weights and UE8M0 scales
    per 32-element block, no global scales. Raises ValueError naming the format of
    anything else (e.g. NVFP4: E4M3 scales per 16 elements plus global scales, or
    MXFP4 on another backend's layout), which the kernels (`kind::mxf8f6f4` over
    32-block UE8M0 scales) would silently misread."""
    from vllm.model_executor.layers.fused_moe.oracle.mxfp4 import Mxfp4MoeBackend
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod

    method = getattr(routed, "quant_method", None)
    where = getattr(routed, "layer_name", None) or type(routed).__name__

    def fail(cause):
        raise ValueError(
            "Kimi K3 specialized decode (TP) needs MXFP4 routed experts "
            "(Mxfp4MoEMethod, FLASHINFER_TRTLLM_MXFP4_MXFP8, UE8M0 scales per 32 "
            f"elements), got {routed_format(method)} in {where}: {cause}"
        )

    if type(method) is not Mxfp4MoEMethod:
        fail("not the MXFP4 experts method")
    if method.mxfp4_backend != Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8:
        fail("another backend's weight / scale layout")
    global_scales = (
        "w13_weight_scale_2", "w2_weight_scale_2", "w13_weight_global_scale",
        "w2_weight_global_scale", "w13_input_global_scale", "w2_input_global_scale",
        "w13_input_scale", "w2_input_scale",
    )  # fmt: skip
    for name in global_scales:
        if getattr(routed, name, None) is not None:
            fail(f"global scale {name} (NVFP4-style two-level scaling)")
    for name in ("w13_bias", "w2_bias"):  # (the kernels add no bias)
        if getattr(routed, name, None) is not None:
            fail(f"expert bias {name}")
    weights = []
    for name in ("w13", "w2"):
        weight = getattr(routed, f"{name}_weight", None)
        scale = getattr(routed, f"{name}_weight_scale", None)
        if weight is None or scale is None:
            fail(f"no {name} weight / scale")
        if weight.dtype != torch.uint8 or weight.dim() != 3:
            fail(f"{name} weight {weight.dtype} {tuple(weight.shape)} (packed E2M1)")
        # (one byte each; the TRT-LLM layout keeps the UE8M0 bytes in a
        # float8_e4m3fn view, so the dtype does not tell the format)
        if scale.element_size() != 1:
            fail(f"{name} scale dtype {scale.dtype} (one UE8M0 byte per block)")
        experts, rows, half = weight.shape
        if scale.numel() != experts * rows * (2 * half // 32) or (2 * half) % 32:
            fail(
                f"{name} scale numel {scale.numel()} for weight [{experts}, {rows}, "
                f"{2 * half}] (one scale per 32 elements)"
            )
        weights += [weight, scale]
    return tuple(weights)


def pack_dsa_projection(attention):
    """One [q_a | kv_a | gate | wk | wv] weight for a K3.1 DSA layer; the stock
    projections become views of it."""
    packed = getattr(attention, "packed_projection", None)
    if packed is not None:
        return packed
    linears = (
        attention.fused_qkv_a_proj,
        attention.g_proj,
        attention.dsa_indexer.wkv_index,
    )
    packed = torch.cat([linear.weight.data for linear in linears])
    row = 0
    for linear in linears:
        rows = linear.weight.shape[0]
        linear.weight.data = packed[row : row + rows]
        row += rows
    attention.packed_projection = packed
    return packed


def dsa_seam_columns(attention, pitch):
    """The widths of a K3.1 DSA layer's packed projection columns [q_c | kv_c + k_pe
    | gate | wk | wv] (`pack_dsa_projection`) as the SP DSA core
    (`cutedsl.dsa.sp.SpDsaCore`) and the wide-row seam S2-DSA (`Attention.stock_dsa`)
    split them. Raises unless the layer's stock forward is the one they reproduce:
    the wrapper forward with q-LoRA, separate q / kv RMSNorms, no RoPE (MLA or
    indexer), the output gate, local query heads and its own top-k."""
    wrapper, indexer = attention.mla_attn, attention.dsa_indexer
    columns = (
        wrapper.q_lora_rank or 0,
        wrapper.kv_lora_rank + wrapper.qk_rope_head_dim,
        wrapper.num_heads * wrapper.v_head_dim,
        indexer.index_head_dim,
        indexer.index_num_heads,
    )
    checks = (
        (wrapper.q_lora_rank is None, "MLA without q-LoRA"),
        (getattr(wrapper, "fuse_qkv_rmsnorm", False), "fused q / kv RMSNorms"),
        (getattr(wrapper, "rotary_emb", None) is not None, "MLA RoPE"),
        (getattr(indexer, "index_rope_dim", 0) != 0, "indexer RoPE"),
        (getattr(wrapper, "g_proj", None) is None, "MLA without the output gate"),
        (getattr(wrapper, "dcp_q_replicate", False), "DCP-replicated query heads"),
        (getattr(wrapper, "skip_topk", False), "a top-k shared with another layer"),
        (sum(columns) != pitch, f"{pitch}-column rows ({sum(columns)} split)"),
    )
    reason = next((reason for failed, reason in checks if failed), None)
    if reason is not None:
        raise ValueError(f"Kimi K3.1 DSA decode seams do not support {reason}")
    return columns


def attention_kind(attention):
    if hasattr(attention, "in_proj_qkvgfab"):
        return "kda"
    return "dsa" if hasattr(attention, "dsa_indexer") else "mla"


class Attention:
    """Input projection -> KDA/MLA/DSA core -> o-projection with its fused AttnRes.

    On devices with more SMs than GB300's 152 (`wide_device`) the tuned batches take
    the Rubin wiring (module docstring): the KDA layers' heads (`KdaHead` q = 1 /
    `KdaHeadVerify` / `KdaHeadMulti`), their 8 x q fold (`KdaInProj64` ->
    `KdaVerifyPrepared`) and its padded rows, the MLA layers' polled DcpValue
    output, polled x and verify rows (`mla.rows`)."""

    # The preceding AttnRes's preferred shared-memory carve-out (None: the driver
    # default; `PreparedAttnRes.for_target`), and whether only its decode-ring codes
    # take it. Set by the in-projections that load their weights beside the AttnRes
    # CTAs (the Rubin tensor-memory split-K GEMMs and the KDA heads).
    before_carveout: int | None = None
    before_ring_only = False
    # The Rubin KDA head and 8 x q fold (`build_kda`). Class defaults: `prepare_layout`
    # reads them, and `hybrid.HybridAttention` does not run this `__init__`.
    head: Any = None  # PreparedKdaHead (Rubin TP16 KDA batches)
    fold64: Any = None  # PreparedKdaInProj64 (KDA_FOLD64 verify rows)
    # The wide-row step's rows (`runtime.wide_rows`, `run_rows`) and, per family,
    # those whose MLA runs PreparedMla (`mla.prepared.choose`; else seam S2), whose
    # KDA core runs the stock KDA forward (seam S1, `kda.prepared.choose`), whose DSA
    # layers run WideDsa (`dsa.wide.choose`, its own core `core_wide`; else seam
    # S2-DSA, split by `dsa_columns`) and whose o-projection runs fused
    # (`oproj.prepared.choose`; else seam S3: the stock o_proj + all-reduce, then
    # `post` / `post_stock`).
    wide_rows: frozenset[int] = frozenset()
    mla_wide: frozenset[int] = frozenset()
    kda_stock: frozenset[int] = frozenset()
    dsa_wide: frozenset[int] = frozenset()
    dsa_columns: tuple[int, ...] = ()
    core_wide: Any = None
    oproj_wide: frozenset[int] = frozenset()
    post: Any = None
    post_stock: Any = None

    def __init__(self, decoder, runtime, prefetch, mailbox, small_batch, twoshot=None):
        attention, tp = decoder.self_attn, runtime.tp
        self.kind = kind = attention_kind(attention)
        self.runtime = runtime
        # An online-MXFP8 KDA in-projection / o-projection (the NVFP4 checkpoint's
        # KDA layers): the stock layer's MXFP8 GEMM per batch (`gemm.mxfp8`) instead
        # of a BF16 tactic, and the o-projection pushing that GEMM's partial into the
        # BF16 path's mailboxes (`oproj.mxfp8`).
        self.mx_in = mx_in = kind == "kda" and mxfp8_kda_linear(
            decoder, "self_attn.in_proj_qkvgfab", attention.in_proj_qkvgfab
        )
        mx_out = kind == "kda" and mxfp8_kda_linear(
            decoder, "self_attn.o_proj", getattr(attention, "o_proj", None)
        )
        # The rows of wide steps this layer's projection and core take (verify rows).
        self.wide = tuple(runtime.wide_batches(kind))
        batches = (*runtime.batches, *self.wide)
        q = runtime.q
        self.projection: Any  # DecodeProjection, RubinProjection or Mxfp8Projection
        self.weight: Any = None
        policies: dict = {}
        if mx_in:
            device = attention.in_proj_qkvgfab.weight.device
            with torch.accelerator.device_index(device.index):
                self.projection = Mxfp8Projection(
                    attention.in_proj_qkvgfab, batches, family="kda_in",
                    cap=max(batches),
                )  # fmt: skip
            pitch = self.projection.n
        else:
            if kind == "dsa":
                weight = pack_dsa_projection(attention)
            else:
                name = "in_proj_qkvgfab" if kind == "kda" else "fused_qkv_a_g_proj"
                weight = getattr(attention, name).weight
            device = weight.device
            pitch = weight.shape[0]
        sms = torch.cuda.get_device_properties(device).multi_processor_count
        rubin = sms > GB300_SMS
        if not mx_in:
            policies = projection_policies(tp, pitch, batches, sms, q)
            if rubin:
                skinny = WIDE_SKINNY.get(pitch, SKINNY)
                self.projection = RubinProjection(
                    weight, batches, policies, kind=kind, tp=tp, sms=sms, skinny=skinny
                )
            else:
                self.projection = tp_projection(weight, batches, policies)
            self.weight = weight
        # Tuned batches whose in-projection stages its weights in tensor memory
        # (Rubin SplitKTmemGemm / SplitKTmemGemm64 tactics): their CTAs load beside
        # the preceding AttnRes, which takes carve-out 100 (`MLA_BEFORE_CARVEOUT`;
        # a DSA layer's AttnRes on its decode-ring codes only: no DSA tactic above
        # 64 rows stages weights in tensor memory).
        tmem = [b for b in runtime.batches if len(policies.get(b, ())) > 4]
        self.tmem_batches = tuple(tmem) if rubin and kind != "kda" else ()
        if rubin and tmem:
            self.before_carveout = MLA_BEFORE_CARVEOUT
            self.before_ring_only = kind == "dsa"
        self.core: Any  # PreparedKda, PreparedMla or PreparedDsa
        self.head = None
        self.head_index = -1  # this layer's KdaHead index (its polled output buffer)
        self.head_state: Any = None  # the recurrent-state dtype the head serves
        self.fold64 = None
        # KDA_FOLD_PAD rows, and this step's padded (slots, accepted) for them
        # (`SpecializedDecode.fill_fold_pad`)
        self.fold_pad: frozenset[int] = frozenset()
        self.fold_pad_operands: Any = None
        # KDA_FOLD96_FP32 rows and their fold (PreparedKdaInProj64 at FOLD96_TACTIC);
        # their padded operands are fold_pad_operands too (`fill_fold_pad`)
        self.fold96: Any = None
        self.fold96_rows: frozenset[int] = frozenset()
        # MLA decode batches whose o-projection polls DcpValue's output (one of two
        # per-parity Lamport buffers, mla.dcp.POLLED_OUTPUT): batch -> (own, other)
        self.polled_out: dict[int, tuple] = {}
        # The wide-row step's rows (`runtime.wide_rows`; empty off Rubin, at q = 1 and
        # under SP / DEP / hybrid): each family's `choose` takes or refuses them.
        self.wide_rows = wide_rows = frozenset(runtime.wide_rows)
        shapes = [Shape(m, q) for m in sorted(wide_rows)]
        if kind == "dsa":
            if wide_rows:  # seam S2-DSA's column split (raises for other layers)
                self.dsa_columns = dsa_seam_columns(attention, pitch)
            self.dsa_wide = frozenset(
                s.rows for s in shapes if dsa_choose(s, runtime.context)
            )
            # PreparedDsa serves the tuned rows (and the upstream wide step's);
            # WideDsa the wide-row step's, over the same scratch, DcpBox and parity.
            pitches = {b: pitch for b in batches if b not in wide_rows}
            rows = dsa_scratch(runtime, max((*pitches, *self.dsa_wide)))
            policy = dict(queries=runtime.queries)
            policy.update(kernels=runtime.fi_kernels or None)
            policy.update(prims_ts_rows=runtime.prims_ts_rows or None)
            # Strict coverage: the target topology refuses a stock fallback.
            policy.update(strict=runtime.strict)
            if runtime.dcp > 1:
                heads = attention.num_local_heads
                policy.update(
                    dcp=dcp_box(
                        runtime,
                        heads,
                        dsa=True,
                        flashinfer=dsa_on_flashinfer(attention),
                    ),
                    parity=runtime.dsa_layers % 2,
                )
            runtime.dsa_layers += 1
            self.core = PreparedDsa(attention, pitches, rows, **policy)
            if self.dsa_wide:
                keys = ("queries", "dcp", "parity", "strict")
                wide = {b: pitch for b in sorted(self.dsa_wide)}
                options = {k: policy[k] for k in keys if k in policy}
                self.core_wide = WideDsa(attention, wide, rows, **options)
        elif kind == "kda":
            self.build_kda(decoder, runtime, batches, policies, pitch, rubin)
        else:
            heads = attention.num_local_heads
            rows = (max(batches), heads, 576)
            query = scratch(runtime, "mla.query", rows, torch.uint8)
            policy = dict(max_context=runtime.max_context)
            policy.update(queries=runtime.queries)
            if runtime.dcp > 1:
                parity = runtime.mla_layers % 2
                policy.update(dcp=dcp_box(runtime, heads), parity=parity)
                self.polled_out = polled_buffers(runtime, heads, sms, tp, parity)
                policy.update(polled_out=tuple(self.polled_out))
                # The first MLA layer builds the step's shared work lists (mla.wlist).
                policy.update(wlist_build=runtime.mla_layers == 0)
            runtime.mla_layers += 1
            self.mla_wide = frozenset(
                s.rows for s in shapes if mla_choose(s, runtime.context)
            )
            # (the wide-row step's rows only where `choose` admits them: seam S2)
            served = [b for b in batches if b not in wide_rows or b in self.mla_wide]
            pitches = {b: pitch for b in served}
            self.core = PreparedMla(attention, pitches, query, **policy)
        parity = decoder.layer_idx % 2
        front: tuple | None = None
        if decoder.is_moe_layer:
            front = small_batch.front_views[parity], small_batch.hint_views[parity]
            front += (small_batch.batches,)
        head_polled = self.head.polled if self.head is not None else ()
        cap = max(batches)
        projected = scratch(runtime, kind + ".projected", (cap, pitch))
        # Shared by every layer kind: the widest kind's rows.
        rows = runtime.attention_rows
        local = scratch(runtime, "attention.local", (rows, 12288 // tp))
        # The wide-row step's rows the fused o-projection admits (`oproj.prepared
        # .choose`: `OprojUmmaRows` + the reduced-gather consumer over a two-shot box
        # holding `local`'s rows); the others run seam S3 (`run_rows`).
        self.oproj_wide = frozenset(
            s.rows for s in shapes if oproj_choose(s, runtime.context)
        )
        oproj_batches = [b for b in runtime.batches if b not in wide_rows]
        oproj_batches += sorted(self.oproj_wide)
        # Row-sharded AttnRes batches (`attn_res.sharded`) and their box.
        sharded = (runtime.sharded, runtime.shard_box) if runtime.sharded else None
        # The o-projection's x rows are `local` (the Rubin x-multicast producers map
        # it once: `oproj.prepared.X_MULTICAST`).
        self.output: Any  # PreparedOproj or Mxfp8Oproj
        if mx_out:
            # the MXFP8 GEMM's partial rows (one scratch for every MXFP8 layer)
            partial = scratch(runtime, "oproj.mxfp8.partial", (rows, 7168))
            with torch.accelerator.device_index(local.device.index):
                self.output = Mxfp8Oproj(
                    decoder, mailbox, oproj_batches, front, twoshot, local, sharded,
                    partial=partial,
                )  # fmt: skip
        else:
            self.output = PreparedOproj(
                decoder, mailbox, oproj_batches, kind != "kda", front, twoshot,
                self.polled_out, head_polled, x_buffer=local, sharded=sharded,
            )  # fmt: skip
        self.prefetch, self.layer = prefetch, decoder
        # Wide-row step rows whose o-projection runs stock (seam S3): the AttnRes
        # after it runs unfused, on ClusterAttnRes or (`runtime.stock_attn_res`) the
        # stock op.
        unfused = wide_rows - self.oproj_wide
        if unfused - runtime.stock_attn_res:
            self.post = PreparedAttnRes.for_post(decoder)
        if unfused & runtime.stock_attn_res:
            self.post_stock = StockAttnRes.for_post(decoder)
        if kind == "mla" and wide_rows - self.mla_wide:  # seam S2's output gate
            warm_gate(pitch, 12288 // tp, local.device)
        self.storage = {b: (projected[:b], local[:b]) for b in range(1, cap + 1)}
        # Verify batches (token rows) whose MLA runs as single-query rows on the q = 1
        # path (mla.rows.VERIFY_ROWS; SpecializedDecode.verify_rows writes their
        # per-row metadata once per step).
        self.rows: tuple = ()
        if kind == "mla" and runtime.dcp > 1 and rubin and q > 1:
            self.rows = tuple(
                b for b in runtime.batches if VERIFY_ROWS.get(b) and b % q == 0
            )
        # Batches whose MlaQuery polls x (q = 1): their own rows, armed here once and
        # re-armed by the core every layer (`mla.query.MlaQuery.poll`).
        self.polled: dict = {}
        if kind == "mla" and runtime.dcp > 1 and rubin and not mx_in:
            table = POLLED_X.get(runtime.dcp, {})
            for b in runtime.batches:
                if table.get(b):
                    rows = scratch(runtime, f"mla.projected.polled{b}", (b, pitch))
                    PreparedMla.x_columns(rows).view(torch.int16).fill_(-1)
                    self.polled[b] = rows
            self.core.x_rows = dict(self.polled)

    def build_kda(self, decoder, runtime, batches, tactics, pitch, rubin):
        """The KDA core, and on Rubin TP16 its fold (KDA_FOLD64 / KDA_FOLD_PAD) and
        heads (HEAD_BATCHES / HEAD_MULTI)."""
        from ..cutedsl.kda.head import (
            PreparedKdaHead,
            head_supported,
            polled_out_batches,
        )
        from ..cutedsl.kda.inproj64 import PREPARED_PITCH, PreparedKdaInProj64

        attention, tp, q = decoder.self_attn, runtime.tp, runtime.q
        mx_in, weight = self.mx_in, self.weight
        mode = lambda b: (1 if b == 1 else 2 if b <= 8 else 0) if tp == 8 else 0
        # Plain (q = 1) policies at the tuned rows; the wide-row step verifies only.
        policies = {b: (pitch, mode(b)) for b in runtime.tuned}
        # Wide-row step rows whose KDA core runs the stock KDA forward (seam S1).
        shapes = (Shape(m, q) for m in sorted(runtime.wide_rows))
        self.kda_stock = frozenset(
            s.rows
            for s in shapes
            if kda_choose(s, runtime.context).path is Path.STOCK
        )
        kdasplit = [b for b in batches if b not in self.kda_stock]
        verify = [b // q for b in kdasplit if q > 1 and b % q == 0]
        policies.update({(b, q): (pitch, int(tp == 8)) for b in verify})
        fold = KDA_FOLD64 if runtime.bf16_state else KDA_FOLD64_FP32
        # (the fold's epilogue is a BF16 in-projection's: no MXFP8 layer folds)
        fold = batch_table(fold.get(tp, "") if rubin and not mx_in else "")
        wide64 = len(tactics.get(64, ())) > 4  # the tensor-memory 64-row tactic
        folded = wide64 and pitch == 3216 and bool(fold.get(8 * q))
        folded = folded and 4 <= q <= 8 and 8 in verify
        # (the N96 fold: q8, an FP32 state, on top of the B8 fold's buffers)
        wide = KDA_FOLD96_FP32.get(tp, "") if not runtime.bf16_state else ""
        wide = batch_table(wide if folded and q == 8 else "")
        self.fold96_rows = frozenset(
            b
            for b in batches
            if wide.get(b) and b % q == 0 and b // q in verify
            and 8 < b // q <= FOLD96_REQUESTS
        )  # fmt: skip
        prepared = ((8, q),) if folded else ()
        prepared += tuple(sorted((b // q, q) for b in self.fold96_rows))
        dim_first = is_conv_state_dim_first()
        core = PreparedKda(attention, policies, dim_first, prepared=prepared)
        self.core = core
        if folded:
            self.fold64 = PreparedKdaInProj64(weight, core, tactics[64][:4], tokens=q)
            if self.fold96_rows:
                self.fold96 = PreparedKdaInProj64(
                    weight, core, FOLD96_TACTIC, tokens=q
                )
            fold_rows = FOLD96_REQUESTS * q if self.fold96_rows else 64
            self.prepared = scratch(
                runtime, "kda.prepared", (fold_rows, PREPARED_PITCH), torch.float32
            )
            assert self.prepared.shape[0] >= fold_rows, "kda.prepared rows"
            # The folded rows' own projection buffer, one per layer: the prepared
            # verify polls its F_A rows (armed here once, re-armed by each verify's
            # last reader), and its gate warp's first look precedes its PDL wait.
            # With one buffer per layer, the rows' previous writer is this layer's
            # previous step (a graph launch earlier), so a look that finds them
            # written sees this step's in-projection, whatever the kernels between
            # two KDA layers release early.
            name, fa = f"kda.fold.projected.{decoder.layer_idx}", 4 * core.dim
            # (every path re-arms the rows it writes: the B8 / padded folds' verify
            # all 8 q, the N96 fold's clipped stores the b its verify reads)
            if name not in runtime.buffers:
                rows = scratch(runtime, name, (fold_rows, pitch))
                rows[:, fa : fa + 128].view(torch.int16).fill_(-1)  # FA_SENT
            self.fold_projected = runtime.buffers[name]
            capability = torch.cuda.get_device_capability(weight.device)
            self.fold_pad = fold_pad_rows(capability, tp, runtime.batches, q)
            # per row count: [KDA cache group, 8 requests, q] slots, [group, 8]
            # accepted; the rows past a step's requests stay padding
            for b in self.fold_pad:
                if f"kda.fold_pad.slots.{b}" not in runtime.buffers:
                    name = f"kda.fold_pad.slots.{b}"
                    scratch(runtime, name, (8, 8, q), torch.int32).fill_(0)
                    name = f"kda.fold_pad.accepted.{b}"
                    scratch(runtime, name, (8, 8), torch.int32).fill_(1)
            for b in self.fold96_rows:  # FOLD96_REQUESTS request columns
                if f"kda.fold_pad.slots.{b}" not in runtime.buffers:
                    name, r = f"kda.fold_pad.slots.{b}", FOLD96_REQUESTS
                    scratch(runtime, name, (8, r, q), torch.int32).fill_(0)
                    name = f"kda.fold_pad.accepted.{b}"
                    scratch(runtime, name, (8, r), torch.int32).fill_(1)
        # KdaHead batches (Rubin TP16 KDA rows): the shapes whose kernel takes this
        # state dtype, fits its shared-memory budget and (a state other than the
        # measured BF16) compiles here (`head_supported`); the others keep the
        # in-projection -> KdaSplit pair. Decided here, not in `prepare_layout`: the
        # MoE tail before this layer (`use_heads`) and its AttnRes's carve-out are
        # set up for the head. KdaHead fuses a BF16 in-projection: an MXFP8 one keeps
        # the pair.
        state = torch.bfloat16 if runtime.bf16_state else torch.float32
        eligible = rubin and tp == 16 and pitch == 3216 and not mx_in
        fa_width = pitch - 4 * core.dim
        hidden = weight.shape[1] if weight is not None else 0
        fits = lambda b, t: eligible and head_supported(
            core.heads, state, core.has_bias, hidden, b, t, core=core,
            fa_width=fa_width, cache_tokens=q, tp=tp, strict=runtime.strict,
        )  # fmt: skip
        heads = [b for b in HEAD_BATCHES if b in runtime.batches and fits(b, 1)]
        # Verify heads (KdaHeadVerify / KdaHeadMulti): an FP32 state's compute the
        # stock verify's math (`KdaHead.stock`: bitwise the in-projection ->
        # KdaSplitStock pair)
        multi = HEAD_MULTI if runtime.bf16_state else HEAD_MULTI_FP32
        multi = batch_table(multi.get(q, ""))
        multi = [
            b for b in runtime.batches if multi.get(b) and b % q == 0 and fits(b, q)
        ]
        if not (heads or multi):
            return
        index = runtime.kda_heads
        runtime.kda_heads += 1
        counters = runtime.buffers.setdefault(
            "kda.head.counters",
            torch.zeros((128, 2), dtype=torch.int32, device=runtime.device),
        )
        # one F_A buffer per layer: KdaHeadWide polls its rows (sentinel)
        fa_out = scratch(runtime, "kda.head.fa", (128, 64, fa_width))[index]
        # KdaHead batches whose fused o-projection polls the output: one buffer per
        # KdaHead layer, armed here once (kda.head.POLLED_OUT)
        polled = [b for b in polled_out_batches(tp, weight.device) if b in heads]
        if polled:
            name = "kda.head.polled"
            if name not in runtime.buffers:
                out = torch.empty((128, 8, 12288 // tp), **bf16(runtime))
                out.view(torch.int16).fill_(-1)  # OUT_SENT
                runtime.buffers[name] = out
            self.head_index = index
        # B1 x q verify rows (q = 8: the KdaHead batch): KdaHeadVerify
        verify_heads = [(b, q) for b in heads if b == q == 8 and fits(b, q)]
        verify_heads += [(b, q) for b in multi]  # KdaHeadMulti
        self.head = PreparedKdaHead(
            weight, core, heads, runtime.kda_side, counters[index], fa_out,
            polled=polled, verify=verify_heads,
        )  # fmt: skip
        self.before_carveout = HEAD_BEFORE_CARVEOUT
        self.head_state = state

    def head_polled(self, b):
        """(this KdaHead layer's polled output rows, the previous KdaHead layer's
        buffer to re-arm) for a polled batch, else None (kda.head.POLLED_OUT: the
        re-arm needs at least two KdaHead layers)."""
        count = self.runtime.kda_heads
        if b not in self.head.polled or count < 2:
            return None
        buffers = self.runtime.buffers["kda.head.polled"]
        return buffers[self.head_index, :b], buffers[(self.head_index - 1) % count]

    def head_runs(self, q) -> tuple[int, ...]:
        """The KdaHead batches whose captured steps at verify length `q` run this
        layer's head (`PreparedKdaHead.runs`: q = 1, or its KdaHeadVerify shape).
        The KdaHeadMulti rows are left out, as the dev branch's step policies keyed
        on the head batches (MoE tail early release, next-attention prefetch)."""
        head = self.head
        if head is None:
            return ()
        return tuple(b for b in head.batches if head.runs(b, q))

    def prepare_layout(self, caches):
        if self.kind == "kda":
            self.core.prepare_caches(caches)
            if self.fold64 is not None:
                self.fold64.prepare_caches(caches)
                if self.fold64.tokens < 8:  # x's tensor maps, before any capture
                    for hidden in self.runtime.hidden:
                        self.fold64.x_map(hidden[: 8 * self.fold64.tokens])
            if self.fold96 is not None:
                self.fold96.prepare_caches(caches, requests=FOLD96_REQUESTS)
            if self.head is not None and caches[1].dtype != self.head_state:
                # The MoE tail before this layer and its AttnRes were set up for the
                # head (`use_heads`, the carve-out); dropping it here would quietly
                # change the step. The state dtype comes from the same cache config,
                # so a mismatch is a bug: refuse it.
                refuse(
                    "KdaHead",
                    f"bound recurrent state {caches[1].dtype} is not the "
                    f"{self.head_state} the head was built for",
                )
            if self.head is not None:
                self.head.prepare_caches(caches)
            return
        if self.kind == "mla" and self.runtime.mla_layers % 2:
            # the polled output's re-arm needs alternating parities
            self.polled_out.clear()
            self.core.polled_out = ()
            self.core.alternating = False
        self.core.prepare_cache(caches[0])
        if self.core_wide is not None:  # WideDsa: the wide-row step's DSA rows
            self.core_wide.prepare_cache(caches[0])

    def run_dsa(self, projected, local, caches, metadata, slot_mapping, q):
        from vllm.forward_context import get_forward_context
        from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata

        attention = self.layer.self_attn
        slots = slot_mapping[attention.mla_attn.mla_attn.layer_name]
        # The packed indexer splits into kernel pages; its metadata builder
        # derives the write slots from their block table.
        indexer = get_forward_context().attn_metadata[
            attention.dsa_indexer.k_cache.prefix
        ]
        assert isinstance(indexer, DeepseekV32IndexerMetadata)
        index_slots = indexer.slot_mapping
        core = self.core_wide if projected.shape[0] in self.dsa_wide else self.core
        core.run(
            projected,
            local,
            cache=caches[0],
            slots=slots,
            index_slots=index_slots,
            metadata=metadata,
            q=q,
        )
        self.prefetch.fork("attention_moe", self.layer.layer_idx, projected.shape[0])

    def run_core(self, projected, local, caches, metadata, slot_mapping, q):
        """The KDA / MLA / DSA core of the projected rows into `local`."""
        b = projected.shape[0]
        if self.kind == "dsa":
            self.run_dsa(projected, local, caches, metadata, slot_mapping, q)
        elif self.kind == "kda":
            self.prefetch.fork("attention_moe", self.layer.layer_idx, b)
            if q > 1:  # uniform q-token verify rows
                slots = metadata.spec_state_indices_tensor
                accepted = metadata.num_accepted_tokens
                self.core.run(
                    projected,
                    local,
                    caches=caches,
                    slots=slots,
                    accepted=accepted,
                    q=q,
                    deferred=getattr(metadata, "recoverssm_deferred", None),
                )
            else:
                slots = metadata.non_spec_state_indices_tensor
                self.core.run(projected, local, caches=caches, slots=slots)
        else:
            decode = metadata.decode
            tables, lengths = decode.block_table, decode.seq_lens
            # Request metadata shorter than b: the core runs the prepared batch b
            # with the missing rows as empty requests.
            rows = min(b, q * min(lengths.numel(), tables.shape[0]))
            if rows < b:
                local[rows:].zero_()
            slots = slot_mapping[self.layer.self_attn.layer_name]
            mla = dict(cache=caches[0], block_table=tables, lengths=lengths)
            # DCP: lengths are the local shard's, totals the full sequences'.
            mla.update(totals=decode.dcp_tot_seq_lens)
            self.core.run(projected, local, slots=slots, q=q, **mla)
            self.prefetch.fork("attention_moe", self.layer.layer_idx, b)

    @staticmethod
    def stock_kda(attention, projected, local):
        """Seam S1: the stock KDA core (conv, gates, recurrence, gated norm) from the
        in-projection rows, as the stock layer splits them, into `local` (the
        reference the specialized KDA cores are checked against; under the record
        protocol the stock verify reads and writes the record format)."""
        b, width = projected.shape[0], attention.local_projection_size
        heads, dim = attention.local_num_heads, attention.head_dim
        mixed, gates, f_a, beta = projected[:, : 4 * width + dim + heads].split(
            [3 * width, width, dim, heads], dim=-1
        )
        g1 = attention.f_b_proj(f_a)[0].view(1, b, heads, dim)
        attention._forward(
            mixed_qkv=mixed,
            g1=g1,
            g2=gates.unflatten(-1, (heads, dim)),
            beta=beta.unsqueeze(0),
            core_attn_out=local.view(1, b, heads, dim),
        )

    def run_head(self, x, out, prefix, blocks, caches, metadata, q):
        """A KdaHead batch (in-projection + recurrence in one kernel), then the fused
        o-projection behind it; None where the head does not serve (b, q)."""
        head, b = self.head, x.shape[0]
        if head is None:
            return None
        verify = q > 1 and (b, q) in head.verify_kernels
        if not verify and not (q == 1 and b in head.kernels):
            return None
        local = self.storage[b][1]
        rearm, polled = None, self.head_polled(b)
        if polled is not None:
            local, rearm = polled
        if verify:  # B1 x q verify / KdaHeadMulti
            slots = metadata.spec_state_indices_tensor
            accepted = metadata.num_accepted_tokens
            head.run_verify(
                x, local, caches=caches, slots=slots, accepted=accepted, rearm=rearm
            )
        else:
            slots = metadata.non_spec_state_indices_tensor
            head.run(x, local, caches=caches, slots=slots, rearm=rearm)
        self.prefetch.fork("attention_moe", self.layer.layer_idx, b)
        self.output.run(
            local, prefix, blocks, out, after_head=True, polled=polled is not None
        )
        self.prefetch.fork("oproj_down", self.layer.layer_idx, b)
        return out

    def run_fold(self, x, caches, metadata, q, padded):
        """The 8 x q fold: the in-projection also prepares the verify operands
        (`KdaInProj64`), then the prepared verify. `padded`: a KDA_FOLD_PAD step of
        fewer requests, on the padded operands; the verify writes all 8 q local
        rows, whose first b are this step's."""
        b = x.shape[0]
        if padded:
            slots, accepted = self.fold_pad_operands
            projected = self.fold_projected[: 8 * q]
            prepared = self.prepared[: 8 * q]
            local = self.storage[8 * q][1]
        else:
            slots = metadata.spec_state_indices_tensor
            accepted = metadata.num_accepted_tokens
            projected, prepared = self.fold_projected[:b], self.prepared[:b]
            local = self.storage[b][1]
        self.fold64.run(
            x, projected, prepared, caches=caches, slots=slots, accepted=accepted
        )
        self.prefetch.fork("attention_moe", self.layer.layer_idx, b)
        self.core.run(
            projected, local, caches=caches, slots=slots, accepted=accepted,
            prepared=prepared,
        )  # fmt: skip

    def run_mla(self, x, caches, metadata, slot_mapping, q):
        """A tuned DCP MLA step: verify rows on the q = 1 path (`mla.rows`), the
        in-projection into MlaQuery's polled x rows, the polled DcpValue output.
        Returns the o-projection's x rows and whether the o-projection polls them."""
        b = x.shape[0]
        projected, local = self.storage[b]
        decode = metadata.decode
        tables, lengths = decode.block_table, decode.seq_lens
        totals = decode.dcp_tot_seq_lens
        if q > 1 and b in self.rows:  # verify rows: (tables, local lengths, totals)
            (tables, lengths, totals), q = self.runtime.rows_meta[b], 1
        if q == 1 and b in self.polled and b in self.core.polled_x:
            projected = self.polled[b]
        projected = self.projection.run(x, projected)
        # Request metadata shorter than b: the core runs the prepared batch b with
        # the missing rows as empty requests.
        rows = min(b, q * min(lengths.numel(), tables.shape[0]))
        polled = self.polled_out.get(b) if q == 1 else None
        if polled is not None:  # DcpValue writes every row; the o-proj polls x
            local = polled[0]
        elif rows < b:
            local[rows:].zero_()
        slots = slot_mapping[self.layer.self_attn.layer_name]
        # DCP: lengths are the local shard's, totals the full sequences'.
        mla = dict(cache=caches[0], block_table=tables, lengths=lengths, totals=totals)
        if polled is not None:
            mla.update(rearm=polled[1])
        self.core.run(projected, local, slots=slots, q=q, **mla)
        self.prefetch.fork("attention_moe", self.layer.layer_idx, b)
        return local, polled is not None

    def run(
        self, x, out, prefix, blocks, caches, metadata, slot_mapping, q=1,
        positions=None,
    ):  # fmt: skip
        """One layer's attention into the fused o-projection + AttnRes (`out`: its
        output rows); returns the rows the MoE / dense MLP reads (`out`, or a seam's
        own tensor at a wide-row step row). `positions`: the step's token positions
        (seam S2 reads them)."""
        b = x.shape[0]
        if b in self.wide_rows:
            return self.run_rows(
                x, out, prefix, blocks, caches, metadata, slot_mapping, q, positions
            )
        projected, local = self.storage[b]
        if self.kind == "kda":
            done = self.run_head(x, out, prefix, blocks, caches, metadata, q)
            if done is not None:
                return done
            padded = q > 1 and b in self.fold_pad
            if padded and self.fold_pad_operands is not None:
                self.run_fold(x, caches, metadata, q, padded=True)
            elif self.fold64 is not None and q > 1 and b == 8 * q:
                self.run_fold(x, caches, metadata, q, padded=False)
            else:
                projected = self.projection.run(x, projected)
                self.run_core(projected, local, caches, metadata, slot_mapping, q)
            self.output.run(local, prefix, blocks, out)
        elif self.kind == "mla" and self.runtime.dcp > 1:
            local, polled = self.run_mla(x, caches, metadata, slot_mapping, q)
            self.output.run(local, prefix, blocks, out, polled=polled)
        else:
            projected = self.projection.run(x, projected)
            self.run_core(projected, local, caches, metadata, slot_mapping, q)
            self.output.run(local, prefix, blocks, out)
        self.prefetch.fork("oproj_down", self.layer.layer_idx, b)
        return out

    def run_rows(
        self, x, out, prefix, blocks, caches, metadata, slot_mapping, q, positions
    ):  # fmt: skip
        """A wide-row step row (`runtime.wide_rows`: a verify step above the tuned
        rows): the in-projection (`RubinProjection`: the generic split-K tactic,
        the pinned cuBLASLt rows or cuBLAS / cuBLASLt, as the stock layer's GEMM),
        then the KDA core (KdaSplit / the wide verify kernels at any requests), WideDsa
        (the widened DcpBox), PreparedMla, or the stock KDA / MLA / DSA attention from
        the in-projection rows (seams S1 / S2 / S2-DSA: the stock layer's ops after
        its input GEMMs, the output gate as stock applies it), then the fused wide
        o-projection, or the stock one with its all-reduce and the unfused AttnRes
        (seam S3). Returns the AttnRes output rows."""
        b = x.shape[0]
        projected, local = self.storage[b]
        # KDA_FOLD96_FP32 rows (q8 B9-B12): the N96 fold with padding requests, then
        # the prepared verify at b (`run_fold96`); without padded operands the pair
        fold96 = self.kind == "kda" and q > 1 and b in self.fold96_rows
        fold96 = fold96 and self.fold_pad_operands is not None
        if fold96:
            run_fold96(
                self.fold96, self.core, x, self.fold_projected, self.prepared, local,
                caches=caches, slots=metadata.spec_state_indices_tensor,
                accepted=metadata.num_accepted_tokens, padded=self.fold_pad_operands,
            )  # fmt: skip
        else:
            projected = self.projection.run(x, projected)
        attention = self.layer.self_attn
        if fold96:  # (the core ran in run_fold96)
            pass
        elif self.kind == "kda" and b in self.kda_stock:
            self.stock_kda(attention, projected, local)
        elif self.kind == "kda":
            self.core.run(
                projected,
                local,
                caches=caches,
                slots=metadata.spec_state_indices_tensor,
                accepted=metadata.num_accepted_tokens,
                q=q,
                deferred=getattr(metadata, "recoverssm_deferred", None),
            )
        elif self.kind == "dsa" and b in self.dsa_wide:  # WideDsa (widened box)
            self.run_dsa(projected, local, caches, metadata, slot_mapping, q)
        elif self.kind == "dsa":
            self.stock_dsa(attention, x, projected, local, self.dsa_columns)
        elif b in self.mla_wide:  # PreparedMla into the plain local rows
            decode = metadata.decode
            tables, lengths = decode.block_table, decode.seq_lens
            rows = min(b, q * min(lengths.numel(), tables.shape[0]))
            if rows < b:  # requests the metadata lacks run as empty ones
                local[rows:].zero_()
            mla = dict(cache=caches[0], block_table=tables, lengths=lengths)
            mla.update(totals=decode.dcp_tot_seq_lens)
            slots = slot_mapping[attention.layer_name]
            self.core.run(projected, local, slots=slots, q=q, **mla)
        else:  # seam S2
            width = local.shape[1]  # the output gate's columns
            qkv, gate = projected.split([projected.shape[1] - width, width], dim=-1)
            core = attention._apply_q_lora_attention(positions, x, qkv)
            # The stock output gate's math (one kernel, FP32, rounded once) into the
            # attention.local rows, which a fused o-projection maps. Not its
            # torch.compile'd function: this strided gate view would recompile it
            # inside the capture.
            gate_sigmoid_mul(core, gate, local)
        if b in self.oproj_wide:
            return self.output.run(local, prefix, blocks, out)[0]
        # Seam S3: the stock o-projection, reduced over the TP ranks: GEMM-AR where
        # the stock layer runs it, else GEMM + all-reduce.
        fused = getattr(attention, "gemm_rs_ar", None)
        if fused is not None and fused.should_run(local):
            delta = fused.apply(local, attention.o_proj)
        else:
            delta = attention.o_proj(local)[0]
        if b in self.runtime.stock_attn_res:  # the stock op; returns its own rows
            return self.post_stock.run(delta, prefix, blocks)
        # At a block-write layer the post AttnRes has no delta: it takes the new
        # prefix from `delta` (after its PDL wait) and stores it, so no copy here.
        return self.post.run(delta, prefix, blocks, out)

    @staticmethod
    def stock_dsa(attention, x, projected, local, columns):
        """Seam S2-DSA: the stock K3.1 DSA attention from the packed in-projection
        rows (split by `columns`) into `local`, as the stock layer runs it
        (`MultiHeadLatentAttentionWrapper.forward`, the same ops in the same order)
        without its input GEMMs and o-projection: the q / kv RMSNorms, q_b, the
        indexer (query projection, key insert, scoring, top-k and its DCP merge), the
        sparse MLA attention and the output gate."""
        wrapper, indexer = attention.mla_attn, attention.dsa_indexer
        q_c, kv, gate, index_k, index_weights = projected.split(columns, dim=-1)
        q_c = wrapper.q_a_layernorm(q_c)
        kv_c, k_pe = kv.split([wrapper.kv_lora_rank, wrapper.qk_rope_head_dim], dim=-1)
        kv_c = wrapper.kv_a_layernorm(kv_c)
        q = wrapper.q_b_proj(q_c)[0].view(-1, wrapper.num_heads, wrapper.qk_head_dim)
        heads, dim = indexer.index_num_heads, indexer.index_head_dim
        index_q = indexer.wq_index(q_c)[0].view(-1, heads, dim)
        if indexer.use_fused_k_insert:
            indexer._fused_k_insert(index_k, x.shape[0])
            index_k = None
        else:
            index_k = indexer.k_index_norm(index_k)
        indexer.score(x, index_q, index_weights, index_k)
        wrapper.mla_attn.impl.record_logical_topk_ready()
        shape = (x.shape[0], wrapper.num_heads * wrapper.v_head_dim)
        core = wrapper.mla_attn(q, kv_c, k_pe.unsqueeze(1), output_shape=shape)
        # The wrapper's eager gate: two kernels, each rounding to BF16.
        torch.mul(core, gate.sigmoid(), out=local)

    def run_wide(self, x, caches, metadata, slot_mapping, q):
        """A wide step's attention (`x`: the normalized rows of a batch in
        `self.wide`): the specialized input projection and core, then the stock
        o_proj with its TP all-reduce, as the stock module ends. Returns its output."""
        projected, local = self.storage[x.shape[0]]
        projected = self.projection.run(x, projected)
        self.run_core(projected, local, caches, metadata, slot_mapping, q)
        attention = self.layer.self_attn
        fused = getattr(attention, "gemm_rs_ar", None)
        if fused is not None and fused.should_run(local):
            return fused.apply(local, attention.o_proj)
        return attention.o_proj(local)[0]


def polled_buffers(runtime, heads, sms, tp, parity):
    """MLA decode batches whose fused o-projection polls DcpValue's output
    (mla.dcp.POLLED_OUTPUT): batch -> (this parity's buffer, the other parity's),
    rows of two [64, heads * 128] buffers armed with PAIR_SENT, shared by every MLA
    layer. Separate from MlaQuery's polled in-projection rows (`Attention.polled`)."""
    device = runtime.device
    batches = [
        b
        for b in runtime.tuned
        if polled_output(heads, runtime.dcp, b, sms)
        and fused_schedule(tp, b, True, device)
        and shared_x(tp, b, device)
    ]
    if not batches:
        return {}
    name = "mla.x.polled"
    if name not in runtime.buffers:
        x = torch.empty((2, 64, heads * 128), device=device, dtype=torch.bfloat16)
        x.view(torch.int32).fill_(PAIR_SENT - (1 << 32))
        runtime.buffers[name] = x
    x = runtime.buffers[name]
    return {b: (x[parity, :b], x[1 - parity, :b]) for b in batches}


def bf16(runtime):
    return dict(device=runtime.device, dtype=torch.bfloat16)


def dsa_scratch(runtime, cap):
    """The DSA layers' shared rows (`cap`: one per prepared batch row): the BF16
    query (heads past the local ones stay zero), the normalized q_c, the indexer
    projection, FP8 query and head weights, and FlashInfer's flat top-k rows,
    their counts, latent (up to 128 heads) and LSE."""
    if "dsa.query" not in runtime.buffers:
        shape = (cap, QUERY_HEADS, 576)
        runtime.buffers["dsa.query"] = torch.zeros(
            shape, device=runtime.device, dtype=torch.bfloat16
        )
    return (
        runtime.buffers["dsa.query"],
        scratch(runtime, "dsa.qc", (cap, 1536)),
        scratch(runtime, "dsa.iq", (cap, HEADS * DIM)),
        scratch(runtime, "dsa.q_fp8", (cap, HEADS, DIM), torch.uint8),
        scratch(runtime, "dsa.weights", (cap, HEADS)),
        (
            scratch(runtime, "dsa.fi_slots", (cap, TOPK), torch.int32),
            scratch(runtime, "dsa.fi_valid", (cap,), torch.int32),
            scratch(runtime, "dsa.fi_latent", (cap * 128 * 512,)),
            scratch(runtime, "dsa.fi_lse", (cap * 128,), torch.float32),
        ),
    )


def dcp_box(runtime, heads, dsa=False, flashinfer=False):
    """The model's DCP mailboxes (one set for every MLA layer, one for every DSA
    layer: a q mailbox padded to the sparse decode's heads, BF16 for FlashMLA
    sparse's 64 or 128, FP8 for FlashInfer's trtllm-gen / prims_ts query heads),
    one slot per prepared batch row (at least 64). A DSA layer's PreparedDsa wraps
    its box in dsa.r1.DsaBox, which adds the "proj" value-row mailboxes of the
    batches that exchange them (dsa.r1.AUTO_PARTIALS)."""
    name = "dsa_dcp_box" if dsa else "dcp_box"
    if getattr(runtime, name) is None:
        from vllm.distributed import get_dcp_group

        group = get_dcp_group()
        assert group.world_size == runtime.dcp == runtime.tp
        from vllm.config import get_current_vllm_config

        args = group.device_group, runtime.device, group.world_size, group.rank_in_group
        # The box reads the interleave at each use: a NIXL P/D instance's is
        # raised to the KV block after the model is built (dcp_interleave).
        interleave = get_current_vllm_config().parallel_config
        q_heads = None
        if dsa and flashinfer:
            q_heads = trtllm_gen_query_heads(group.world_size * heads)
        elif dsa:
            q_heads = 64 if group.world_size * heads <= 64 else 128
        # The wide rows of this box's own layer kind (the MLA box past 64 rows only
        # if WIDE_ROWS ever widens MLA). The wide-row step's rows run on the box's
        # widened sets (`DcpBox.widened`: WideDsa, the wide PreparedMla).
        kind = "dsa" if dsa else "mla"
        wide = runtime.wide_batches(kind)
        cap = max(PREPARED_MAX, *runtime.tuned, *wide)
        if cap > ATTENTION_MAX:
            raise ValueError(f"DCP mailboxes of {cap} rows: at most {ATTENTION_MAX}")
        box = DcpBox(
            *args,
            heads,
            cap=cap,
            interleave=interleave,
            q_heads=q_heads,
            q_bf16=dsa and not flashinfer,
        )
        setattr(runtime, name, box)
    return getattr(runtime, name)


def pack_front(moe, rank, tp):
    """[this rank's router rows (padded to 16); this rank's latent down shard]."""
    router, down = moe.gate.weight, moe.routed_expert_down_proj.weight
    rows, shard = 896 // tp, 3584 // tp
    router = router[rank * rows : (rank + 1) * rows]
    down = down[rank * shard : (rank + 1) * shard]
    return torch.cat((router, router.new_zeros((-rows % 16, 7168)), down)).detach()
