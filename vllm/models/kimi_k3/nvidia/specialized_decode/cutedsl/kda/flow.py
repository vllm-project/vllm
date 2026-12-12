# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501
"""Persistent KDA record core with the deferred RecoverSSM fold: one state pass per
item, two independent item streams per SM, all per-item global traffic as
asynchronous bulk copies (KdaFlow).

One CTA per SM (256 threads) walks a contiguous, head-major range of (request, head)
items (at most two heads, at most MAX_ITEMS items) in two groups of 4 warps; group g
runs the CTA's items g, g + 2, ... start to finish.

Prologue (once per CTA): the items' slots, pending counts, record rows and betas are
tabled; the per-head channel weights are staged; the F_B gate projection of every
item (mma.sync; the F_B rows of the CTA's heads bulk-copied before the PDL wait)
leaves the raw gates in shared memory.

Per item (group g):

1. **prep** (thread c = channel c), shared memory only: convolution + SiLU, q / k
   normalization, decays, the fold's per-key operands. Its inputs (projection rows,
   convolution window, the pending commit's records) were bulk-copied one item
   ahead; its outputs (the new key / raw-gate records, the convolution window) leave
   by bulk stores.
2. **scan** (thread (b, l), b = c // 8, l = c % 8: rows 8 b + [0, 8), keys
   4 (l + 8 j) + [0, 4), j < 4): the item's FP32 state page goes from its slot of
   the CTA's page ring to registers, the pending commit is folded in (the stock
   Triton commit's math), the committed checkpoint leaves straight from the
   registers (streaming 16 B stores), the q tokens are verified and the outputs
   RMS-normed and gated; corrections and outputs leave by bulk stores. Each loaded
   4-key vector chunk feeds 8 rows: the shared-memory data path (128 B per clock,
   whatever the broadcast) carries ~3K cycles per item, not the ~7K of a 2-row
   layout. A row's dot product: KdaWS's per-thread partials and 8-lane transposed
   butterfly (lane l ends with row 8 b + l); its correction goes to the store
   buffer, from which the lane group reads its 8 rows' corrections back.

State stream: a ring of three page slots per CTA (two above q4, `ring_slots`); item
j uses slot j % slots, and each warp refills its own rows of the slot with item
j + slots's as soon as its scan has read them.

Verify lengths q2..q8 (DSpark k1..k7): odd q pad the 2q scan vectors to whole float4
chunks (`vectors`); above q4 the block sums run in rounds of 32 (`sums_count`) and
the scan walks its 8 rows in two halves of 4 (`scan_halves`: the q8 partials fit the
register file), with a lane -> row permutation the epilogue follows.

Prologue order: the head constants (synchronous loads) and the small copies the
prologue waits on (F_B, F_A with the betas' 16 B row chunks, the first items'
inputs) come before the first-page burst; issued after it, they wait behind the
chip-wide burst for thousands of cycles.

Synchronous global accesses wait behind the saturated state stream (L2 round trips
of thousands of cycles), so the item loops issue none: one thread per group issues
every bulk copy, and the groups wait only on mbarriers of data loaded an item ahead.

Fold (prep, thread c = key c): the recorded keys normalized as the commit's
`rsqrt.approx.ftz(sum k^2 + 1e-6) * k` (warp butterfly, then the four warps'
partials as (w0 + w2) + (w1 + w3), KdaWide's order), the suffix decays P_t (the
commit's final_decay before token t) and D_n; per state element (scan)
fc = fma(u_t * kn_t, P_t, fc) over t = q - 1 .. 0, then S = fma(S_0, D_n, fc), the
commit's association. Tokens t >= n (n pending) enter with u = kn = P = 0, which
leaves fc at its start value bit for bit: +0 (the commit's) when n > 0; -0 when
n = 0, with D_n = 1, so S is unchanged bit for bit. Branch-free.

Per item the math is the stock Triton verify's (KdaWS's formulas and instructions):
BF16 roundings of the convolution outputs, raw gates and recurrence outputs, FP32
state; only the FP32 reduction order of the recurrence's dot products differs.
"""

import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32

from ..common import mx_rows
from ..common.primitives import (
    alloc,
    asm,
    at,
    copy_g2s,
    fma,
    fma2,
    launch,
    load_bf16x8,
    mma_into,
    scatter_reduce,
    store_words,
    try_wait,
    wait,
    zeros,
)
from .recover import (
    mul_rn,
    reciprocal,
    sqrt_approx,
    triton_exp,
    triton_sigmoid,
)
from .specialized import (
    COPY_BYTES,
    PAGE_BYTES,
    KdaWS,
    fence_async_shared,
    load_shared_f32x4,
    load_shared_u32x2,
    sync_threads,
    wait_bulk_reads,
)
from .wide import rsqrt_ftz

K = 128
GROUPS = 2
GROUP_THREADS = 128
THREADS = GROUPS * GROUP_THREADS
ROWS = 8  # state rows per scan thread: 8 (c // 8) + [0, 8)
LANES = 8  # scan threads per row
CHUNKS = 4  # 4-key chunks per thread and row: keys 4 (c % 8 + 8 j)
SLOTS = 3  # the CTA's state page ring (q <= 4)
# The page ring above q4 (q5..q8): two slots. The groups take alternate items, so slot
# j % 2 is always the same group's: its next page loads under its own prep and solve
# (more work per item than at q4). Two slots leave room for the larger per-group
# blocks (2q scan vectors, q^2 couplings) in the 320 KiB budget.
SLOTS_WIDE = 2


def ring_slots(tokens):
    """Page slots of the ring at verify length `tokens`."""
    return SLOTS if tokens <= 4 else SLOTS_WIDE
MAX_ITEMS = 16  # items per CTA (tables, raw gates) of the default build
# Item-capacity builds (a KdaFlow specialization parameter): 16 serves up to 141
# requests per DP group at 24 heads on Rubin's 212 SMs (24 n / 212 <= 16); 20 serves
# only the captured sizes above that, up to 176 (C1152 / C1280); 24 serves 177 to 212
# (decode 192 / 208 per rank). The 16 and 20 builds are unchanged; ``sp.make_core``
# picks the smallest build that fits per captured shape.
ITEM_BUILDS = (16, 20, 24)
# Rubin's oversized shared memory mode (327 KiB per CTA; budget 320 KiB). Elsewhere
# the opt-in limit.
OVERSIZED_BUDGET = 320 * 1024
# Diagnostics (benchmarks only): per-phase cycle breakdown printed by a few CTAs.
TRACE = False
# Diagnostics (benchmarks only): parts of the scan to leave out ("fold", "store",
# "verify", "prep", "reduce", "epi"); results are wrong with any of them set.
SKIP = ()
# Diagnostics (benchmarks only): bounded mbarrier waits that report a stuck wait.
HANG = False
# Gate projection as a runtime item loop (GROLL): in step the prologue gate runs cold after foreign kernels
# (1-GPU layer replay at the served config: skipping it saves 4.9 us/layer, an idle 2.0 us window in its place 2.2), and its constexpr item loop
# (items // 2 unrolled copies of the F_B load + 16-MMA chain) is fetched cold item by item. GROLL runs the items as one
# runtime loop (one copy of the body; each item's raw gates stored as soon as they are computed: raw does not overlay F_A,
# and the body's barrier after the projection orders them before any read). Same MMAs in the same order: bitwise.
# On (the dev branch's default, formerly VLLM_K31_KDAFLOW_GROLL; False restores the unrolled projection). 1n L24
# in-step ABBA (C768 decode role), ms/step per 24L: B44 -0.055, B48 -0.053, B50 -0.042, B52 -0.036, B56 -0.039; all-R
# sweep bitwise at every served q8 KdaFlow n 3..90 (eager + graph). Only the fused q8 path (n >= 41) changes: the q8
# split path and every other q keep the unrolled projection (self.groll requires tokens == 8).
GROLL = True
# FP32 pair ops as packed f32x2 instructions (False: scalar; bit-identical).
PACKED = True
# Tuning: a warp sync after every FOLD_FENCE scan chunks (bounds how far ptxas
# hoists the independent chunks' loads into spills).
FOLD_FENCE = 1
# Fold passes (VR NVL72): at q8 the deferred fold runs as a runtime loop over passes of
# 4 pending tokens (ceil(n / 4) passes, tokens 4 ceil(n / 4) - 1 .. 0) instead of the branch-free q-token chain.
# The tokens it skips (t >= n) are exact no-ops of the served chain (u = +0 into fc = +0), so checkpoints, outputs
# and records are bit-identical (num_l3: n48/54/64/72, pending 0..8). 1-GPU fused q8 bench, us/layer vs the
# q-token chain: -3.3 / -0.7 / -1.2 / -0.9 at n48 / 54 / 64 / 72 in-step proxy (gap3), -1.7..-2.2 warm; 253 -> 210
# registers. False: the q-token chain.
FOLD_PASSES = True
# Code size: in step KdaFlow runs after foreign code (in-proj GEMM, MegaMoE), and
# its hot loop is refetched each item pass (instruction-supply bound: 2 warps/scheduler,
# no_instruction ~48 % of stalls), so its bytes cost time per pass. ROLL bits: 1 the
# scan's 4 key chunks as a runtime loop, 2 scan_halves' two row halves as a runtime loop
# (smaller, but slower warm: off), 4 prep's coupling-norm select chain decoded per
# thread. Same operations in the same order: outputs, records and state bit-identical
# (q4, q8). Default 5: q8 hot loop 71.3 -> 47.1 KB; DB32 24L slice k7 B25 -3.3 %, k3 B59
# -2.1 % (VR NVL72). 7 (+ bit 2, scan_halves as a runtime loop): bitwise (q8,
# n44-72 at WARM2 cap 48 and 64); 4n step ABBA on two allocations B48 -0.10, B54-72 -0.20..-0.27
# ms/step (VR NVL72). Served 7 (the high-throughput decode's
# value, formerly VLLM_K31_KDAFLOW_ROLL=7; KdaFlow runs only in the SP decode). Any value
# keeps the outputs bit-identical.
ROLL = 7
assert ROLL in (0, 1, 4, 5, 7), "ROLL: one of 0 1 4 5 7"
# Phase split: at these verify lengths (even q) the prep runs in its own
# kernel ahead of the scan (``prep_kernel``: one 128-thread CTA per (request, head) item,
# PREP_CTAS_PER_SM resident per SM), which leaves each item's scan operands in a global
# scratch (the last operand, ``split_words`` FP32 words per item); the persistent kernel
# then streams them in (two blocks per group) and runs only the scan, the solve and the
# gated norm (``finish_alone``: the same reduction trees). Same operations, same order:
# bit-identical. In step the prep is latency-bound on one warp per scheduler and group,
# serial over the group's items, and at q8 its 28.8 KB push the item loop past the
# instruction cache (VR NVL72). On at q8 up to ``split_for``'s bound
# (B <= 70 at 24 heads / 212 SMs; the prep grid stays one wave and loops items above
# 3 x SMs); q4 / q6 stay fused.
SPLIT_TOKENS = (8,)
PREP_CTAS_PER_SM = 3  # prep CTAs per SM at most (launch bound; <= 168 registers at 3)
# Resident prep CTAs per SM are set by shared memory (``prep_resident``): a CTA takes
# ``prep_shared_bytes`` (q8: 69,760 B with a BF16 conv window, 77,440 B with the served
# FP32 window: ``--mamba-cache-dtype float32``) plus the driver's 1 KB per-CTA reserve, out
# of 228 KB per SM: 3 per SM at BF16, only 2 at FP32. The prep grid and the launch bound
# come from that count, so the grid is one resident wave whatever the conv dtype
# (the earlier grid of 3 x SMs was 1.5 waves at FP32 conv
# and failed intermittently with 719, anyq q8 n33 / fold q8 FP32-conv).
SM_SHARED_BYTES = 228 * 1024  # VR200 / B200 shared memory per SM (checked at build)
CTA_RESERVED_BYTES = 1024  # cudaDevAttrReservedSharedMemoryPerBlock
# Above one wave of prep CTAs (3 x SMs items: q8 B27+ at 24 heads / 212 SMs) the prep
# grid stays ONE hardware wave (``prep_grid``: at most PREP_CTAS_PER_SM x SMs CTAs, launch
# bound 3) and a CTA preps items cta, cta + grid, ... in turn (``prep_kernel``). A grid
# larger than one resident wave (second-wave CTAs re-dispatched on an SM a sibling left)
# fails its launch with 719 depending on the launch bound x shape while every CTA runs to
# its end (driver/HW grid path, memcheck clean); 4 prep CTAs per SM never
# fit (69.8 KB each), so a bound of 4 was two waves. Same per-item
# operations in the same order: bitwise. The split serves up to SPLIT_ITEMS_PER_SM x SMs
# items (``split_for``; 8: q8 B <= 70 at 24 heads / 212 SMs). Same-node 24L slice ABBA
# (VR NVL72, served decode env, split vs fused): B26 +1, B27 -59,
# B32 -21, B34 -6, B36 -71, B40 -98, B44 -72, B48 -62, B53 -158, B56 -45, B64 -36 us per
# 24 layers (above B35 the fused path pays a third item per group chain with its prep).
# Guard: the shipped dispatch bound stays 3 x SMs items
# (q8 B <= 26 at 24 heads / 212 SMs, as v4.4 served); only the prep grid changes, to one
# resident wave (2 x SMs CTAs at the served FP32 conv window, looping items). Before this,
# B18-26 at FP32 conv launched up to 636 CTAs = 1.5 waves (the 719 class). Bitwise: same
# per-item operations in the same order. 8 (B <= 70) is the earlier tuning's value, not shipped here.
SPLIT_ITEMS_PER_SM = 3
# The split also serves the mid band up to SPLIT_MID_ITEMS[0] / SPLIT_MID_ITEMS[1] x SMs items (B27-40 at 24
# heads / 212 SMs: 648-960 items, SPLIT_MID_ITEMS), where the one-wave build measured -0.07..-0.10 ms/step on the 4n EP16
# same-host ABBA vs fused (B26 +0.02, B27-40 -0.10/-0.07/-0.06/-0.07/-0.10; noise < 11 us). Above it the fused path
# stays (B48 +0.08, B70 +0.32). The prep grid is the same one resident wave either way (prep_resident).
SPLIT_MID_ITEMS = (960, 212)  # items per SMs as an exact ratio (B40 x 24 heads at 212 SMs)


def split_items_max(sms):
    """Largest item count (heads x requests per GPU) the q8 split serves: the shipped 3 x SMs band and the
    mid band up to SPLIT_MID_ITEMS[0] / SPLIT_MID_ITEMS[1] x SMs; 0 when SPLIT_ITEMS_PER_SM is 0 (benches: never split)."""
    if not SPLIT_ITEMS_PER_SM:
        return 0
    return max(SPLIT_ITEMS_PER_SM * sms, SPLIT_MID_ITEMS[0] * sms // SPLIT_MID_ITEMS[1])
# Diagnostics (benchmarks only): which split kernels launch ("prep", "scan" or both).
SPLIT_LAUNCH = ("prep", "scan")
# Split prep (from KdaFuse): F_B / F_A rows in shared memory with the 16-B
# granule XOR-swizzled by row % 8 and F_A by cp.async. The gate's mma.sync fragment loads
# (8 rows x 256-B stride) were 8-way bank conflicted; F_A was a blocking global load. Same
# values, same MMA order: bitwise. False restores the old layout (benchmarks).
FLOW_SWZ = True
# Fused path, q > 4 (WARM2, per-batch dispatch): item 0's scan + solve first run
# as a dry pass through the same code (one runtime loop, no second copy) while the first page
# lands, split so the instruction fetches run as parallel miss chains: group 0 dry-scans
# (warps 0-1 the first row half's chunk body, warps 2-3 the second's), group 1 dry-solves;
# each group then runs its real item 0 warm (the SM's instruction cache is shared). No
# checkpoint store, no page refill in the dry pass; its u records are rewritten by the real
# pass: bitwise. On for the fused path (not split) at 0 < requests per rank <= WARM2_MAX
# (0 = off; the served value 120, formerly VLLM_K31_KDAFLOW_WARM2_MAX). Same-node step
# ABBA x2 (VR NVL72, 24L slice): B28/B32 -0.12..-0.19 ms/step, B40 -0.07, B48 -0.04; B60
# +0.05 on older code (hence the first cap at 48). Widened on the development branch with 1-GPU all-B
# bitwise sweeps B65-B106 and B107-B120 (graph == eager) and 4n EP16 in-step reads:
# cap 64 -> 84 B72 -0.164, B80 -0.158, B84 -0.132; 84 -> 120 B84 inert,
# B90 -0.125, B104 -0.153, B112 -0.185 ms/step. KdaFlow serves only the SP decode.
WARM2_MAX = 120
# UNI (fused q8): the prep's 32 channel-uniform block-sum functions (the 16 q / k norm factors
# 1 / sqrt(s + 1e-6), the 8 fold factors rsqrt(s + 1e-6) and the previous item's 8 RMSNorm factors
# 1 / sqrt(s / 128 + eps)) were computed by every thread (32 broadcast LDS.128 + 96 FADD + 56 MUFU per thread
# per item); lane l of each warp now computes value l once (one LDS.128 of its four partials, same ops in the
# same order) and the warp reads them by 32 SHFL.IDX. Same values bit for bit; no shared-memory stores added
# (1-GPU B48 replay sub-phase ceilings: norms+vectors -0.77, fold -1.01 us/layer of a -6.32 prep).
# On (the dev branch's default, formerly VLLM_K31_KDAFLOW_UNI); False restores the per-thread forms
# (benchmarks).
UNI = True


def warm2_for(tokens, requests, split, limit=None):
    """Whether WARM2 serves this shape: fused path (not split), q > 4, and
    0 < `requests` (per rank) <= `limit` (default WARM2_MAX)."""
    limit = WARM2_MAX if limit is None else limit
    return requests is not None and tokens > 4 and not split and 0 < requests <= limit


def split_for(tokens, items, sms):
    """Whether the phase split serves `items` (heads x requests) at verify length
    `tokens`: q8 in SPLIT_TOKENS, and every item's prep in the first wave of prep
    CTAs (a second wave runs its preps after the first: q8 n28 / n32 +5..+8 us warm,
    -1..-2.6 us at gap3: then; with the one-wave grid looping items, B27-34
    -29..-55 us per 24 layers vs the fused path). Up to `split_items_max(sms)` items."""
    return tokens == 8 and tokens in SPLIT_TOKENS and items <= split_items_max(sms)


def _aligned(offset, align):
    return -(-offset // align) * align


def prep_shared_bytes(tokens, window, conv_size):
    """Dynamic shared bytes of one split prep CTA (`prep_body`'s allocations in order,
    with their alignments; `SmemAllocator` packs them from offset 0)."""
    T, offset = tokens, 0
    for size, align in (
        (K * K * 2, 1024),  # fbs (F_B rows; the operand block overlays them)
        (CONSTS * K * 4, 16),  # hcs
        (T * K * 2, 16),  # raw gates
        (META * 4, 16),  # table
        (T * K * 2, 16),  # fas
        (3 * K * window * conv_size, 128),  # convs
        (T * 3 * K * 2, 128),  # xs
        (T * K * 2, 128),  # gs
        (T * 2 * K * 2, 128),  # kgs
        (T * K * 4, 128),  # uss
    ):
        offset = _aligned(offset, align) + size
    return offset


def prep_resident(tokens, window, conv_size, sm_bytes=SM_SHARED_BYTES):
    """Prep CTAs resident per SM: shared memory (with the per-CTA reserve) and the
    launch-bound cap PREP_CTAS_PER_SM (128 threads, <= 65536 / (128 x 3) registers)."""
    per = prep_shared_bytes(tokens, window, conv_size) + CTA_RESERVED_BYTES
    resident = min(PREP_CTAS_PER_SM, sm_bytes // per)
    assert resident >= 1, (tokens, window, conv_size, per)
    return resident


def split_words(tokens):
    """FP32 words of one item's scan operands in the split scratch: x / v / w blocks
    (4 q K), the old corrections (q K), D_n (K), the couplings (q^2), then the output
    gates (q K BF16)."""
    return 5 * tokens * K + K + tokens * tokens + tokens * K // 2


# Block sums per prep: 2q norms, q^2 token couplings, q recorded-key norms, q previous
# output squares (q^2 + 4q: 12, 21, 32 at q2..q4; one 32-value reduction). Above q4
# (45 / 60 / 77 / 96 at q5..q8) ``block_sums_rounds`` reduces them 32 at a time.
SUMS = 32


def sums_count(tokens):
    """Block sums one prep reduces (SUMS up to q4, else whole 32-value rounds)."""
    need = tokens * tokens + 4 * tokens
    return SUMS if need <= SUMS else 32 * -(-need // 32)


# Verify lengths KdaFlow serves (DSpark k1..k7), each checked against the stock Triton
# verify / commit (test_specialized_decode_sp_kda_anyq_gpu). q <= 4 is the C512 build
# (q3 padded vectors); q5..8 add the block-sum rounds (``sums_count``), the two-half
# scan (``scan_halves``) and the two-slot page ring (``ring_slots``).
FLOW_TOKENS = (2, 3, 4, 5, 6, 7, 8)


def vectors(tokens):
    """Scan vectors stored per key (float4 chunks): the 2q vectors G_t k_t, G_t q_t,
    padded to a multiple of 4 with zeros (odd q: 2q = 6, 10, 14). Without the pad the
    chunk loops (2q // 4 chunks) dropped the last two output vectors at odd q (q3:
    the outputs of tokens 1, 2 were wrong, corrections and checkpoints right)."""
    return 4 * -(-2 * tokens // 4)


def padded_vectors_bytes(tokens):
    """Shared bytes of the separate padded vector block (odd q) per group; 0 where
    the 2q vectors fill whole float4 chunks (their block overlays qkvd as before)."""
    if vectors(tokens) == 2 * tokens:
        return 0
    return vectors(tokens) * K * 4


# Item table columns.
SLOT, HEAD, REQUEST, CONV_SLOT, CONV_OFFSET, PENDING, RECORD = range(7)
META = 8
# Per-head channel constants: conv weights [3, 4], biases [3], exp(A_log), dt.
CONSTS = 17
A_EXP, DT = 15, 16


def group_bytes(tokens, window, conv_size, conv_bufs=2):
    """One group's operand block, staging and store buffers (bytes); `conv_bufs`
    convolution window buffers (see `conv_buffers`)."""
    block = 6 * tokens * K * 4 + K * 4 + tokens * K * 2 + sums_count(tokens) * 16  # x v w u, D
    staging = (4 * tokens * K * 2 + conv_bufs * 3 * K * window * conv_size
               + tokens * K * 8)  # fmt: skip
    stores = tokens * 2 * K * 2  # new key / gate records
    return block + staging + stores + 16 * 4 * 4


def fa_spill_bytes(tokens, items):
    """Bytes of the prologue F_A scratch (`items` x tokens x K BF16) beyond the region
    it overlays (the q / k / v / decay blocks and the old corrections u_t, which are
    unused until the first prep). 0 for the 16- and 20-item builds at every token
    count; the 24-item build reserves the rest so the scratch never runs into the
    buffers after it (D_n, couplings, staging), which are live in the prologue."""
    covered = GROUPS * 4 * tokens * K * 4 + GROUPS * tokens * K * 4
    return max(0, items * tokens * K * 2 - covered)


def shared_bytes(tokens, conv_dim_first, window, conv_size, stages=1, items=MAX_ITEMS,
                 conv_bufs=2):  # fmt: skip
    pages = ring_slots(tokens) * PAGE_BYTES
    heads = 2 * CONSTS * K * 4
    gates = items * tokens * K * 2
    tables = items * (META + 8) * 4
    groups = GROUPS * (group_bytes(tokens, window, conv_size, conv_bufs)
                       + padded_vectors_bytes(tokens))  # fmt: skip
    spill = fa_spill_bytes(tokens, items)
    return pages + heads + gates + tables + groups + spill + 64 * 8 + 4096  # (+ alignment)


def smem_budget(device):
    """Shared memory one KdaFlow CTA may use on `device`."""
    props = torch.cuda.get_device_properties(device)
    limit = props.shared_memory_per_block_optin
    if (props.major, props.minor) == (10, 7):
        limit = max(limit, OVERSIZED_BUDGET)
    return limit


def max_stages(tokens, conv_dim_first, window, conv_size, limit, items=MAX_ITEMS):
    """1 when KdaFlow (an `items`-item build) runs this layout (dim-first
    convolution window) within `limit` bytes of shared memory (with one window
    buffer per group at least), else 0."""
    if not conv_dim_first:
        return 0
    size = shared_bytes(tokens, conv_dim_first, window, conv_size, items=items,
                        conv_bufs=1)  # fmt: skip
    return int(size <= limit)


def conv_buffers(tokens, window, conv_size, limit, items=MAX_ITEMS):
    """Convolution window buffers per group: 2 (the next item's window streams in
    while this item's leaves) where they fit `limit`, else 1. One buffer is
    refilled only after this item's window bulk store has read it (FP32 conv
    state: q4 20- / 24-item builds, q7 / q8). The window bytes and the math are the
    same either way; only when the next window copy is issued differs."""
    two = shared_bytes(tokens, True, window, conv_size, items=items, conv_bufs=2)
    return 2 if two <= limit else 1


def page_barrier(state_full, j, slots=SLOTS):
    """The page barrier of item j: ring slot j % SLOTS, one of two barriers by the
    slot's generation j // SLOTS. The two groups share the ring, so the consumer of
    item j can reach its wait before item j - SLOTS's page has landed (the other
    group's item, refilled by this group). On a single barrier per slot that wait
    tests the parity of the phase two back, which is complete: it passes before the
    page is loaded, and the refills then arrive in the wrong phase (a fifth arrival:
    'Warp Barrier Arrival Mismatch'). With a barrier per generation parity, the
    phase two back on item j's barrier is item j - 2 SLOTS's, which this group
    consumed itself, so the parity wait is exact."""
    return state_full + j % slots + slots * ((j // slots) % 2)


def page_parity(j, slots=SLOTS):
    """The mbarrier phase parity of item j's page on page_barrier(j)."""
    return (j // (2 * slots)) % 2


def item_build(items, requests, sms):
    """(persistent CTAs, items per CTA, the smallest ITEM_BUILDS capacity serving
    them or None) for `items` (heads x requests) on `sms` SMs."""
    ctas = min(items, sms)
    per_cta = -(-items // ctas)
    build = next(
        (c for c in ITEM_BUILDS if per_cta <= max_items_per_cta(requests, c)), None
    )
    return ctas, per_cta, build


def max_items_per_cta(requests, items=MAX_ITEMS):
    """KdaFlow tables the weights of two heads (a CTA's head-major item range may span
    at most two heads) and `items` items (the build's capacity)."""
    return min(requests + 1, items)


@asm(Int64)
def clock64():
    return "mov.u64 $0, %clock64;", "=l", ()


@asm()
def store_shared_f32x4(pointer, values):
    return "st.shared.v4.f32 [$0], {$1, $2, $3, $4};", "r,f,f,f,f,~{memory}", (
        pointer,
        *values,
    )


@asm((Uint32,) * 4)
def load_global_u32x4(pointer):
    return "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l", (pointer,)


@asm()
def store_shared_u32x4(pointer, values):
    return "st.shared.v4.b32 [$0], {$1, $2, $3, $4};", "r,r,r,r,r,~{memory}", (
        pointer,
        *values,
    )


@asm()
def store_global_f32x4(pointer, values):
    """16 B register -> global store, streaming (evict-first) cache policy."""
    return "st.global.cs.v4.f32 [$0], {$1, $2, $3, $4};", "l,f,f,f,f,~{memory}", (
        pointer,
        *values,
    )


@asm()
def store_bulk(dst, src, size):
    """Shared -> global bulk copy (in the open bulk group)."""
    code = "cp.async.bulk.global.shared::cta.bulk_group [$0], [$1], $2;"
    return code, "l,r,r,~{memory}", (dst, src, Int32(size))


@asm()
def store_bulk_evict(dst, src, size):
    """Shared -> global bulk copy, L2 evict-first (in the open bulk group)."""
    code = "{ .reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
    code += "cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint "
    code += "[$0], [$1], $2, pol; }"
    return code, "l,r,r,~{memory}", (dst, src, Int32(size))


@asm()
def arrive_threads(barrier_id, count):
    """bar.arrive: count this warp in and go on (the waiters use bar.sync)."""
    return "bar.arrive $0, $1;", "r,r,~{memory}", (Int32(barrier_id), Int32(count))


@asm()
def bulk_commit():
    return "cp.async.bulk.commit_group;", "~{memory}", ()


class KdaFlow(KdaWS):
    """KdaWS's operands and semantics for RecoverSSM record steps (`tokens` q > 1,
    records always written, dim-first convolution window); with the deferred
    operands (`record_rows`, `pending` after the records) every item folds its
    pending commit first. `stages`: 1 (the page ring has ring_slots(tokens) slots); `ctas`
    persistent CTAs."""

    def __init__(
        self,
        heads,
        tokens,
        gate_mode,
        has_bias,
        conv_dim_first,
        window,
        ctas,
        stages=1,
        mx=False,
        items=MAX_ITEMS,
        conv_bufs=2,
        split=None,
        requests=None,
        sms=None,
        conv_size=None,
    ):
        assert tokens in FLOW_TOKENS and stages == 1 and conv_dim_first
        assert conv_bufs in (1, 2), conv_bufs
        assert items in ITEM_BUILDS and items % 2 == 0, items
        super().__init__(
            heads, tokens, True, gate_mode, has_bias, conv_dim_first, window, ctas
        )
        self.stages = stages
        self.slots = ring_slots(tokens)  # page ring depth (3 up to q4, 2 above)
        self.conv_bufs = conv_bufs  # convolution window buffers per group
        self.items = items  # items per CTA this build tables (ITEM_BUILDS)
        # MXFP8 output (``quantize_outputs``): two more operands after the others,
        # the E4M3 bytes [R, D] and the F8_128x4 scales of the online-MXFP8
        # o_proj's input.
        self.mx = mx
        self.trace, self.hang, self.packed = TRACE, HANG, PACKED
        self.fold_fence = FOLD_FENCE
        # FOLD_PASSES as an instance attribute (in the compile cache key, K7/K35); passes of 4 tokens need q % 4 == 0
        # (a pass at q5-q7 would read token rows past q).
        self.fold_passes = bool(FOLD_PASSES) and tokens % 4 == 0
        self.roll = ROLL
        assert not self.roll & 1 or self.fold_fence == 1, "ROLL syncs after every chunk"
        self.skip = tuple(SKIP)
        # GROLL is validated (all-R bitwise sweep, in-step ABBA) at q8 only: other q keep the unrolled projection
        self.groll = bool(GROLL) and tokens == 8
        self.split = tokens in SPLIT_TOKENS if split is None else bool(split)
        if self.groll and not self.split:
            from vllm.logger import init_logger

            init_logger(__name__).info_once("Kimi K3.1 KdaFlow: GROLL runtime gate-projection loop")
        # One resident wave of prep CTAs (``prep_resident``): conv_size (bytes per conv
        # window element) defaults to the FP32 window (the larger); sms to the device's.
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        sms = props.multi_processor_count if sms is None else sms
        sm_bytes = getattr(props, "shared_memory_per_multiprocessor", SM_SHARED_BYTES)
        self.conv_size = 4 if conv_size is None else int(conv_size)
        self.prep_ctas = prep_resident(tokens, window, self.conv_size, sm_bytes)
        self.prep_wave = self.prep_ctas * int(sms)
        self.split_launch = tuple(SPLIT_LAUNCH)
        self.flow_swz = FLOW_SWZ
        self.requests = requests  # per rank (the dispatch below; None: unknown -> off)
        self.warm2 = warm2_for(tokens, requests, self.split)
        self.uni = bool(UNI) and tokens == 8 and not self.split  # 2q + q + q = 32 lanes
        if self.uni:
            from vllm.logger import init_logger

            init_logger(__name__).info_once("Kimi K3.1 KdaFlow: UNI uniform prep factors (lane-computed, SHFL.IDX)")
        # Validated at q8 only (bitwise vs the fused path); the prep grid never runs a
        # second hardware wave (``prep_grid``: a second wave's launch can fail, 719).
        assert not self.split or tokens == 8, "the phase split runs q8 only"

    @cute.jit
    def __call__(self, *args):
        if cutlass.const_expr(self.split and "prep" in self.split_launch):
            items: cutlass.Constexpr = self.heads * (args[10].shape[0] // self.tokens)
            grid: cutlass.Constexpr = self.prep_grid(items)
            # The residency the grid was sized for must match the traced conv window.
            assert args[3].element_type.width // 8 <= self.conv_size, "prep wave sized for a smaller conv window"
            launch(self.prep_kernel, args, grid, GROUP_THREADS,
                   min_blocks_per_mp=self.prep_ctas)  # fmt: skip
        if cutlass.const_expr(not self.split or "scan" in self.split_launch):
            launch(self.kernel, args, self.ctas, THREADS, min_blocks_per_mp=1)

    def prep_grid(self, items):
        """Split mode: the prep kernel's grid: one CTA per item up to one resident
        wave (`prep_wave` = `prep_resident` x SMs), then CTAs loop over items
        (`prep_kernel`). Never more than one hardware wave."""
        return min(items, self.prep_wave)

    def extra_args(self):
        """Operands after the deferred ones: MXFP8 output (2), split scratch (1)."""
        return (2 if self.mx else 0) + (1 if self.split else 0)

    def folds(self, args):
        """Whether the deferred operands (record rows, pending counts) follow."""
        return len(args) - self.extra_args() > 20

    @cute.jit
    def quantize_outputs(self, args, tid, count, table):
        """`mx`: after both groups stored their items' BF16 outputs (the caller's
        CTA barrier makes them visible), the CTA quantizes its items' output rows
        into the MXFP8 o_proj input, `ops.mxfp8_act.quantize` bit for bit (4
        lanes per 32-wide block, 8 columns each: its quant8_store). Off the item
        chains: the scan loop is unchanged."""
        last: cutlass.Constexpr = len(args) - 1 - (1 if self.split else 0)
        output, data, scale = args[10], args[last - 1], args[last]
        T: cutlass.Constexpr = self.tokens
        width: cutlass.Constexpr = self.heads * K
        units: cutlass.Constexpr = T * (K // 8)  # 8-column lane units per item
        rounds: cutlass.Constexpr = -(-self.items * units // THREADS)
        lanes = count * units
        # Every round's loads first (one L2 round trip), then the quantization.
        held = cute.make_rmem_tensor((rounds, 8), Float32)
        rows = cute.make_rmem_tensor(rounds, Int32)
        cols = cute.make_rmem_tensor(rounds, Int32)
        for it in cutlass.range_constexpr(rounds):
            unit = it * THREADS + tid
            j = unit // units
            if unit >= lanes:
                j = Int32(0)
            within = unit % units
            rows[it] = table[j, REQUEST] * T + within // (K // 8)
            cols[it] = table[j, HEAD] * K + (within % (K // 8)) * 8
            for i in cutlass.range_constexpr(8):
                held[it, i] = Float32(0)
            if unit < lanes:
                loaded = load_bf16x8(at(output, rows[it], cols[it]), mutable=True)
                for i in cutlass.range_constexpr(8):
                    held[it, i] = loaded[i]
        for it in cutlass.range_constexpr(rounds):
            values = [held[it, i] for i in range(8)]
            w0, w1, e = mx_rows.quantize8_plain(values)
            if it * THREADS + tid < lanes:
                row, col = rows[it], cols[it]
                store_words(at(data, row, col), (w0, w1))
                if tid % 4 == 0:
                    where = mx_rows.scale_offset(row, col // mx_rows.BLOCK,
                                                 width // mx_rows.BLOCK)  # fmt: skip
                    scale[where] = Uint8(e)

    # ---------------------------------------------------------------- helpers
    @cute.jit
    def bwait(self, barrier, phase, tag: cutlass.Constexpr):
        """mbarrier parity wait (CTA scope); HANG: report (and leave) a wait stuck
        for more than 2^31 cycles."""
        if cutlass.const_expr(self.hang):
            start = clock64()
            done = try_wait(barrier, phase, scope="cta")
            stuck = Int32(0)
            while done == 0:
                done = try_wait(barrier, phase, scope="cta")
                if stuck == 0:
                    if clock64() - start > Int64(1 << 31):
                        stuck = Int32(1)
                        done = Int32(1)
                        tid, _, _ = cute.arch.thread_idx()
                        cta, _, _ = cute.arch.block_idx()
                        if tid % 32 == 0:
                            if cta < 3:
                                cute.printf(f"HANG {tag} cta {{}} tid {{}} phase {{}}", cta, tid, phase)  # noqa: E501
        else:
            wait(barrier, phase, scope="cta")

    @cute.jit
    def group_sync(self, g):
        cute.arch.sync_warp()  # converged before the aligned barrier
        sync_threads(1 + g, GROUP_THREADS)

    @cute.jit
    def item_slots(self, args, item):
        """(head, request, state slot, conv slot, window offset) of an item; items
        are head-major."""
        slots = args[8]
        requests: cutlass.Constexpr = args[10].shape[0] // self.tokens
        head, request = item // requests, item % requests
        offset = args[17][request] - 1
        slot, conv_slot = slots[request, offset], slots[request, 0]
        return head, request, Int32(slot), Int32(conv_slot), Int32(offset)

    @cute.jit
    def item_info(self, args, item):
        """(head, request, state slot, conv slot, window offset, pending n, record
        slot) of an item; the window offset includes the roll of the pending
        commit (the commit's compaction)."""
        head, request, slot, conv_slot, offset = self.item_slots(args, item)
        pending = Int32(0)
        rec = Int32(request)
        if cutlass.const_expr(self.folds(args)):
            rec = Int32(args[20][request])
            pending = Int32(0)
            if rec >= 0:
                pending = Int32(args[21][rec])
            if pending > self.tokens:
                pending = Int32(self.tokens)
            if pending < 0:
                pending = Int32(0)
        conv_offset = offset
        if pending > 0:
            conv_offset = offset + pending - 1
        return head, request, slot, conv_slot, conv_offset, pending, rec

    @cute.jit
    def load_quarter(self, args, pages, s, table, j, state_full, w):
        """Bulk-copy rows 32 w + [0, 32) (warp w's) of table item j's state page into
        page slot `s`: one of the slot barrier's four arrivals (a padded row's
        arrival carries no bytes)."""
        slot, head = table[j, SLOT], table[j, HEAD]
        barrier = page_barrier(state_full, j, self.slots)
        if slot > 0:
            rows: cutlass.Constexpr = COPY_BYTES // (K * 4)
            cute.arch.mbarrier_arrive_and_expect_tx(barrier, COPY_BYTES)
            source = args[9][Int64(slot), None, None, None]
            copy_g2s(at(pages, s, w * rows * K), at(source, head, w * rows, 0),
                     COPY_BYTES, barrier)  # fmt: skip
        else:
            cute.arch.mbarrier_arrive_and_expect_tx(barrier, 0)

    @cute.jit
    def load_page(self, args, pages, s, table, j, state_full):
        """Table item j's whole state page into page slot `s` (one thread)."""
        for w in cutlass.range_constexpr(PAGE_BYTES // COPY_BYTES):
            self.load_quarter(args, pages, s, table, j, state_full, w)

    @cute.jit
    def stage_item(self, args, table, j, buffers, barrier, parity, c):
        """Bulk-copy table item j's inputs (group thread c; lane 0 of the group's
        warps 0-3 issue one share each): q / k / v and output gate rows, the
        convolution window (buffer `parity`) and, with a pending commit, its
        records."""
        x, conv_state, gate = args[0], args[3], args[11]
        convs_all, xs, gs, kgs, uss = buffers
        convs = convs_all[parity, None, None]
        T: cutlass.Constexpr = self.tokens
        H: cutlass.Constexpr = self.heads
        dim: cutlass.Constexpr = H * K
        size: cutlass.Constexpr = conv_state.element_type.width // 8
        part_bytes: cutlass.Constexpr = K * self.window * size
        slot, head, pending = table[j, SLOT], table[j, HEAD], table[j, PENDING]
        if cutlass.const_expr("stagein" in self.skip):
            slot = Int32(0)
        if slot > 0:
            rows: cutlass.Constexpr = 4 * T * K * 2 + 3 * part_bytes
            records: cutlass.Constexpr = T * 2 * K * 2 + T * K * 4
            total = Int32(rows)
            if pending > 0:
                total = total + records
            token = table[j, REQUEST] * T
            if c == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(barrier, total)
                for t in cutlass.range_constexpr(T):
                    copy_g2s(at(gs, t, 0), at(gate, token + t, head * K), K * 2, barrier)
            for part in cutlass.range_constexpr(3):
                if c == 32 * (part + 1):
                    for t in cutlass.range_constexpr(T):
                        copy_g2s(at(xs, t, part, 0),
                                 at(x, token + t, part * dim + head * K), K * 2,
                                 barrier)  # fmt: skip
            # The window: thread 32 with two buffers; with one, thread 0 once its
            # bulk store of the current window (same buffer) has read it.
            conv_thread: cutlass.Constexpr = 32 if self.conv_bufs == 2 else 0
            if c == conv_thread:
                if cutlass.const_expr(self.conv_bufs == 1):
                    wait_bulk_reads()
                page = conv_state[Int64(table[j, CONV_SLOT]), None, None]
                for part in cutlass.range_constexpr(3):
                    copy_g2s(at(convs, part, 0), at(page, part * dim + head * K, 0),
                             part_bytes, barrier)  # fmt: skip
            if pending > 0:
                rec = table[j, RECORD]
                if c == 64:
                    copy_g2s(at(kgs, 0, 0), at(args[19], rec, head, 0, 0),
                             T * 2 * K * 2, barrier)  # fmt: skip
                if c == 96:
                    copy_g2s(at(uss, 0, 0), at(args[18], rec, head, 0, 0), T * K * 4,
                             barrier)  # fmt: skip
        else:
            if c == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(barrier, 0)

    # ----------------------------------------------------------------- kernel
    @cute.kernel
    def kernel(self, args):
        if cutlass.const_expr("noop" not in self.skip):
            if cutlass.const_expr(self.split):
                self.split_body(args)
            else:
                self.body(args)

    # ------------------------------------------------------------ phase split
    @cute.kernel
    def prep_kernel(self, args):
        if cutlass.const_expr("noop" not in self.skip):
            T: cutlass.Constexpr = self.tokens
            items: cutlass.Constexpr = self.heads * (args[10].shape[0] // T)
            grid: cutlass.Constexpr = self.prep_grid(items)
            cta, _, _ = cute.arch.block_idx()
            if cutlass.const_expr(grid >= items):
                self.prep_body(args, cta)
            else:
                # One resident wave; CTA c preps items c, c + grid, ... (a CTA barrier
                # after each: its bulk stores have read the shared rows the next item
                # overwrites).
                passes: cutlass.Constexpr = -(-items // grid)
                for p in cutlass.range(passes, unroll=1):
                    item = cta + p * grid
                    if item < items:
                        self.prep_body(args, item)
                        cute.arch.sync_warp()
                        cute.arch.barrier()

    @cute.jit
    def prep_body(self, args, item):
        """Split mode, one item per CTA (128 threads = one group): the persistent
        kernel's prologue pieces for this item (table row, head constants, F_B rows,
        F_A rows, inputs), its gate projection and `prep_item`; the new records and
        window leave as in `group_items`, the scan operands into the scratch row.
        No mbarriers (`prep_stage`): any number of CTA waves."""
        f_a = args[4]
        T: cutlass.Constexpr = self.tokens
        H: cutlass.Constexpr = self.heads
        dim: cutlass.Constexpr = H * K
        tid, _, _ = cute.arch.thread_idx()
        conv_state = args[3]
        conv_type: cutlass.Constexpr = conv_state.element_type
        scratch = args[len(args) - 1]
        smem = cutlass.utils.SmemAllocator()
        # F_B rows, read by the gate projection only; the operand block overlays them.
        fbs = alloc(smem, BFloat16, (1, K, K), align=1024)
        hcs = alloc(smem, Float32, (1, CONSTS, K))
        raw = alloc(smem, BFloat16, (1, T, K), align=16)
        table = alloc(smem, Int32, (1, META))
        fas = alloc(smem, BFloat16, (1, T, K), align=16)
        convs = alloc(smem, conv_type, (1, 3, K * self.window), align=128)
        xs = alloc(smem, BFloat16, (1, T, 3, K), align=128)
        gs = alloc(smem, BFloat16, (1, T, K), align=128)
        kgs = alloc(smem, BFloat16, (1, T, 2 * K), align=128)
        uss = alloc(smem, Float32, (1, T, K), align=128)
        # Over F_B (read by the gate projection only): the operand block, then the
        # block sums and the new key / gate records (all written by prep_item).
        base = cute.recast_ptr(at(fbs, 0, 0, 0), dtype=Float32)
        WORDS: cutlass.Constexpr = split_words(T)
        NS: cutlass.Constexpr = sums_count(T)
        sums = cute.make_tensor(base + WORDS, cute.make_layout((1, NS, 4), stride=(NS * 4, 4, 1)))
        kgo = cute.make_tensor(
            cute.recast_ptr(base + WORDS + NS * 4, dtype=BFloat16),
            cute.make_layout((1, T, 2 * K), stride=(T * 2 * K, 2 * K, 1)),
        )
        qkvd = cute.make_tensor(base, cute.make_layout((1, 4, T, K),
                                                       stride=(4 * T * K, T * K, K, 1)))
        xv = cute.make_tensor(base, cute.make_layout((1, 2 * T * K), stride=(4 * T * K, 1)))
        v_s, fw_s = qkvd[None, 2, None, None], qkvd[None, 3, None, None]
        fu_s = cute.make_tensor(base + 4 * T * K,
                                cute.make_layout((1, T, K), stride=(T * K, K, 1)))
        fd_s = cute.make_tensor(base + 5 * T * K, cute.make_layout((1, K), stride=(K, 1)))
        ce_s = cute.make_tensor(base + 5 * T * K + K,
                                cute.make_layout((1, T * T), stride=(T * T, 1)))
        g_s = cute.make_tensor(
            cute.recast_ptr(base + 5 * T * K + K + T * T, dtype=BFloat16),
            cute.make_layout((1, T, K), stride=(T * K, K, 1)),
        )
        if tid == 0:
            head, request, slot, conv_slot, conv_offset, pending, rec = self.item_info(
                args, item
            )
            table[0, SLOT] = slot
            table[0, HEAD] = head
            table[0, REQUEST] = request
            table[0, CONV_SLOT] = conv_slot
            table[0, CONV_OFFSET] = conv_offset
            table[0, PENDING] = pending
            table[0, RECORD] = rec
        cute.arch.sync_warp()
        cute.arch.barrier()
        head = table[0, HEAD]
        # Before the PDL wait: the head constants (synchronous loads: the stock
        # head_constants path, the same values as the bulk rows) and the F_B rows.
        self.prep_stage_fb(args, table, fbs, tid)
        self.head_constants(hcs[0, None, None], args, head, tid)
        buffers = (convs[0, None, None], xs[0, None, None, None], gs[0, None, None],
                   kgs[0, None, None], uss[0, None, None])  # fmt: skip
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        self.prep_stage(args, table, fbs, buffers, tid)
        FA_CHUNKS: cutlass.Constexpr = K * 2 // 16
        if tid < T * FA_CHUNKS:
            t, part = tid // FA_CHUNKS, tid % FA_CHUNKS
            row = table[0, REQUEST] * T + t
            if cutlass.const_expr(self.flow_swz):
                copy_g2s(at(fas, 0, t, (part ^ (t % 8)) * 8), at(f_a, row, part * 8))
            else:
                v = load_global_u32x4(at(f_a, row, part * 8))
                store_shared_u32x4(at(fas, 0, t, part * 8), [v[e] for e in range(4)])
        if cutlass.const_expr(self.flow_swz):
            cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_warp()
        cute.arch.barrier()  # F_B, F_A, inputs
        self.gate_projection(tid, 1, head, table, fbs, fas, raw, self.flow_swz)
        cute.arch.sync_warp()
        cute.arch.barrier()  # raw gates; F_B is free for the operand block
        slot, pending = table[0, SLOT], table[0, PENDING]
        po = cute.make_rmem_tensor(T, Float32)
        for t in cutlass.range_constexpr(T):
            po[t] = Float32(0)
        pt = zeros(6, Int64)
        ops = (xv, v_s, g_s, fw_s, fu_s, fd_s, ce_s)
        if slot > 0:
            self.prep_item(args, 0, tid, 0, slot, pending, table[0, CONV_OFFSET], raw,
                           hcs[0, None, None], buffers, ops, (sums[0, None, None],),
                           kgo[0, None, None], pt, po, po)  # fmt: skip
        fence_async_shared()
        self.group_sync(0)
        if tid == 0:
            if slot > 0:
                rec = table[0, RECORD]
                part_bytes: cutlass.Constexpr = K * self.window * conv_type.width // 8
                store_bulk(at(args[19], rec, head, 0, 0), at(kgo, 0, 0, 0), T * 2 * K * 2)
                page = conv_state[Int64(table[0, CONV_SLOT]), None, None]
                for part in cutlass.range_constexpr(3):
                    store_bulk(at(page, part * dim + head * K, 0),
                               at(convs, 0, part, 0), part_bytes)  # fmt: skip
                store_bulk(at(scratch, item, 0), base, WORDS * 4)
                bulk_commit()
                wait_bulk_reads()

    @cute.jit
    def prep_stage_fb(self, args, table, fbs, tid):
        """Split mode: the F_B rows of the item's head by 16-byte cp.async (weights:
        issued before the PDL wait, their own commit group)."""
        f_b = args[16]
        head = table[0, HEAD]
        FB: cutlass.Constexpr = K * K * 2 // 16
        for r in cutlass.range_constexpr(FB // GROUP_THREADS):
            i = tid + r * GROUP_THREADS
            g = i % 16
            if cutlass.const_expr(self.flow_swz):
                g = g ^ ((i // 16) % 8)
            copy_g2s(at(fbs, 0, i // 16, g * 8), at(f_b, head * K + i // 16, (i % 16) * 8))
        cute.arch.cp_async_commit_group()

    @cute.jit
    def prep_stage(self, args, table, fbs, buffers, tid):
        """Split mode's prep inputs by 16-byte cp.async (no mbarrier: with mbarriers, a
        prep CTA that started after another of the same grid had left its SM faulted
        at mbarrier.init): q / k / v and output gate rows, the
        convolution window and, with a pending commit, its records; the bytes
        `stage_item` moves. The caller waits (cp.async.wait_group 0) and syncs."""
        x, conv_state, gate = args[0], args[3], args[11]
        convs, xs, gs, kgs, uss = buffers
        T: cutlass.Constexpr = self.tokens
        H: cutlass.Constexpr = self.heads
        dim: cutlass.Constexpr = H * K
        csize: cutlass.Constexpr = conv_state.element_type.width // 8
        head, slot, pending = table[0, HEAD], table[0, SLOT], table[0, PENDING]
        token = table[0, REQUEST] * T
        if slot > 0:
            ROWS: cutlass.Constexpr = 4 * T * 16  # gates, then x parts: T rows of 16 chunks
            for r in cutlass.range_constexpr(-(-ROWS // GROUP_THREADS)):
                i = tid + r * GROUP_THREADS
                if i < ROWS:
                    part, t, ch = i // (T * 16), (i // 16) % T, i % 16
                    if part == 0:
                        copy_g2s(at(gs, t, ch * 8), at(gate, token + t, head * K + ch * 8))
                    else:
                        copy_g2s(at(xs, t, part - 1, ch * 8),
                                 at(x, token + t, (part - 1) * dim + head * K + ch * 8))  # fmt: skip
            PER: cutlass.Constexpr = 16 // csize  # window elements per chunk
            WCH: cutlass.Constexpr = K * self.window // PER
            page = conv_state[Int64(table[0, CONV_SLOT]), None, None]
            for r in cutlass.range_constexpr(-(-3 * WCH // GROUP_THREADS)):
                i = tid + r * GROUP_THREADS
                if i < 3 * WCH:
                    part, e = i // WCH, (i % WCH) * PER
                    copy_g2s(at(convs, part, e),
                             at(page, part * dim + head * K + e // self.window,
                                e % self.window))  # fmt: skip
            if pending > 0:
                rec = table[0, RECORD]
                KCH: cutlass.Constexpr = T * 2 * K * 2 // 16
                UCH: cutlass.Constexpr = T * K * 4 // 16
                for r in cutlass.range_constexpr(-(-(KCH + UCH) // GROUP_THREADS)):
                    i = tid + r * GROUP_THREADS
                    if i < KCH:
                        copy_g2s(at(kgs, i // 32, (i % 32) * 8),
                                 at(args[19], rec, head, i // 32, (i % 32) * 8))  # fmt: skip
                    elif i < KCH + UCH:
                        u = i - KCH
                        copy_g2s(at(uss, u // 32, (u % 32) * 4),
                                 at(args[18], rec, head, u // 32, (u % 32) * 4))  # fmt: skip
        cute.arch.cp_async_commit_group()

    @cute.jit
    def stage_ops(self, args, table, j, first, blk, ops, barrier, c):
        """Split mode: bulk-copy table item j's scan operands (scratch row first + j)
        into operand block `blk` (group thread 0)."""
        xv, v_s, g_s, fw_s, fu_s, fd_s, ce_s = ops
        scratch = args[len(args) - 1]
        T: cutlass.Constexpr = self.tokens
        if c == 0:
            if table[j, SLOT] > 0:
                row = first + j
                cute.arch.mbarrier_arrive_and_expect_tx(barrier, split_words(T) * 4)
                copy_g2s(at(xv, blk, 0), at(scratch, row, 0), 4 * T * K * 4, barrier)
                copy_g2s(at(fu_s, blk, 0, 0), at(scratch, row, 4 * T * K), T * K * 4,
                         barrier)  # fmt: skip
                copy_g2s(at(fd_s, blk, 0), at(scratch, row, 5 * T * K), K * 4, barrier)
                copy_g2s(at(ce_s, blk, 0), at(scratch, row, 5 * T * K + K), T * T * 4,
                         barrier)  # fmt: skip
                copy_g2s(at(g_s, blk, 0, 0), at(scratch, row, 5 * T * K + K + T * T),
                         T * K * 2, barrier)  # fmt: skip
            else:
                cute.arch.mbarrier_arrive_and_expect_tx(barrier, 0)

    @cute.jit
    def split_body(self, args):
        """Split mode's persistent kernel: `body` without the gate projection and the
        prep inputs; the state stream starts before the PDL wait (the prep kernel
        does not write the state); two operand blocks per group."""
        output = args[10]
        beta = args[5]
        T: cutlass.Constexpr = self.tokens
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        requests: cutlass.Constexpr = output.shape[0] // T
        total_items: cutlass.Constexpr = self.heads * requests
        first = Int32(total_items * cta // self.ctas)
        count = Int32(total_items * (cta + 1) // self.ctas) - first
        NB: cutlass.Constexpr = 2 * GROUPS
        smem = cutlass.utils.SmemAllocator()
        pages = alloc(smem, Float32, (self.slots, K * K), align=1024)
        table = alloc(smem, Int32, (self.items, META))
        betas = alloc(smem, Float32, (self.items, 8))
        qkvd = alloc(smem, Float32, (NB, 4, T, K), align=128)
        xv = cute.make_tensor(
            at(qkvd, 0, 0, 0, 0),
            cute.make_layout((NB, 2 * T * K), stride=(4 * T * K, 1)),
        )
        v_s, fw_s = qkvd[None, 2, None, None], qkvd[None, 3, None, None]
        fu_s = alloc(smem, Float32, (NB, T, K), align=128)
        fd_s = alloc(smem, Float32, (NB, K), align=128)
        ce_s = alloc(smem, Float32, (NB, T * T), align=128)
        g_s = alloc(smem, BFloat16, (NB, T, K), align=128)
        sums = alloc(smem, Float32, (GROUPS, sums_count(T), 4))
        # One operand barrier per block (g + GROUPS b): a block's barrier is re-armed
        # only after the whole group finished the item that used it last.
        bars = cute.recast_ptr(smem.allocate(8 * (2 * self.slots + NB), 8),
                               dtype=cutlass.Uint64)
        state_full, stage_full = bars, bars + 2 * self.slots
        if tid == 0:
            for s in cutlass.range_constexpr(2 * self.slots):
                cute.arch.mbarrier_init(state_full + s, PAGE_BYTES // COPY_BYTES)
            for b in cutlass.range_constexpr(NB):
                cute.arch.mbarrier_init(stage_full + b, 1)
            cute.arch.mbarrier_init_fence()
        if tid < count:
            head, request, slot, conv_slot, conv_offset, pending, rec = self.item_info(
                args, first + tid
            )
            table[tid, SLOT] = slot
            table[tid, HEAD] = head
            table[tid, REQUEST] = request
            table[tid, CONV_SLOT] = conv_slot
            table[tid, CONV_OFFSET] = conv_offset
            table[tid, PENDING] = pending
            table[tid, RECORD] = rec
        cute.arch.sync_warp()
        cute.arch.barrier()
        h0 = first // requests
        # The state stream before the PDL wait: the prep kernel does not touch it.
        if tid == 0:
            for s in cutlass.range_constexpr(self.slots):
                if s < count:
                    self.load_page(args, pages, s, table, s, state_full)
        if tid < count * T:
            item, t = tid // T, tid % T
            row = table[item, REQUEST] * T + t
            betas[item, t] = triton_sigmoid(Float32(beta[row, table[item, HEAD]]))
        cute.arch.sync_warp()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        g = tid // GROUP_THREADS
        c = tid % GROUP_THREADS
        ops = (xv, v_s, g_s, fw_s, fu_s, fd_s, ce_s)
        if g < count:
            self.stage_ops(args, table, g, first, g, ops, stage_full + g, c)
        cute.arch.sync_warp()
        cute.arch.barrier()  # betas
        if cutlass.const_expr("loop" not in self.skip):
            self.split_items(args, g, c, count, first, pages, table, betas, ops,
                             (sums[g, None, None],), state_full, stage_full)  # fmt: skip
        if cutlass.const_expr(self.mx):
            cute.arch.barrier()  # both groups' outputs stored
            self.quantize_outputs(args, tid, count, table)

    @cute.jit
    def split_items(self, args, g, c, count, first, pages, table, betas, ops, sums_g,
                    state_full, stage_full):  # fmt: skip
        """`group_items` in split mode: operands streamed in one item ahead (block
        g + GROUPS (jj % 2)), then scan, solve and the gated norm."""
        xv, v_s, g_s, fw_s, fu_s, fd_s, ce_s = ops
        state, output = args[9], args[10]
        T: cutlass.Constexpr = self.tokens
        lane, warp = c % 32, c // 32
        lane_in, base = c % LANES, (c // LANES) * ROWS
        own = base + lane_in
        if cutlass.const_expr(T > 4):
            own = base + 4 * (lane_in & 1) + 2 * ((lane_in >> 2) & 1) + ((lane_in >> 1) & 1)
        col = c
        if cutlass.const_expr(T > 4):
            col = own
        nw = args[12][col]
        mine = (count - g + 1) // 2
        po = cute.make_rmem_tensor(T, Float32)
        pg = cute.make_rmem_tensor(T, Float32)
        pm = cute.make_rmem_tensor(3, Int32)
        for t in cutlass.range_constexpr(T):
            po[t] = Float32(0)
        pm[0] = Int32(0)
        for jj in cutlass.range(mine, unroll=1):
            j = g + GROUPS * jj
            blk = g + GROUPS * (jj % 2)
            slot, head = table[j, SLOT], table[j, HEAD]
            pending, rec = table[j, PENDING], table[j, RECORD]
            token = table[j, REQUEST] * T
            self.bwait(stage_full + blk, (jj // 2) % 2, "split stage_full")
            for t in cutlass.range_constexpr(T):
                pg[t] = Float32(g_s[blk, t, col])
            if jj + 1 < mine:  # the next item's operands into the other block
                nb = g + GROUPS * ((jj + 1) % 2)
                self.stage_ops(args, table, j + GROUPS, first, nb, ops, stage_full + nb, c)
            cute.arch.sync_warp()
            s = j % self.slots
            self.bwait(page_barrier(state_full, j, self.slots),
                       page_parity(j, self.slots), "state_full")  # fmt: skip
            if slot > 0:
                stored = pending > 0
                destination = state[Int64(slot), head, None, None]
                if cutlass.const_expr(T <= 4):
                    acc = cute.make_rmem_tensor((ROWS, 2 * T), Float32)
                    self.scan(acc, blk, s, pages, pending, lane_in, base, xv, fw_s, fu_s,
                              fd_s, destination, stored)  # fmt: skip
                else:
                    values = self.scan_halves(blk, s, pages, pending, lane_in, base, xv,
                                              fw_s, fu_s, fd_s, destination, stored)  # fmt: skip
                fence_async_shared()
                cute.arch.sync_warp()
                if lane == 0:
                    if j + self.slots < count:
                        self.load_quarter(args, pages, s, table, j + self.slots,
                                          state_full, warp)  # fmt: skip
                cute.arch.sync_warp()
                if cutlass.const_expr(T <= 4):
                    values = self.rows_reduce(acc, lane_in)
                self.solve(values, blk, betas, j, own, v_s, ce_s,
                           args[18][rec, head, None, None], po)  # fmt: skip
                pm[0], pm[1], pm[2] = Int32(1), token, head
                self.finish_alone(args, g, c, sums_g[0], po, pg, pm, nw, col)
                pm[0] = Int32(0)
            else:
                self.release_slot(args, c, j, count, pages, table, state_full, False)
                for t in cutlass.range_constexpr(T):
                    output[token + t, head * K + c] = BFloat16(0)
                # One group sync per item, as finish_alone's on a real item: every warp
                # has waited on and read this item's block before the next iteration
                # re-arms and refills it (else a lagging warp after padded items could
                # see the stage barrier's parity flip twice, or read refilled gates).
                self.group_sync(g)

    @cute.jit
    def body(self, args):
        k0 = Int64(0)
        if cutlass.const_expr(self.trace):
            k0 = clock64()
        conv_state, output = args[3], args[10]
        f_a, beta, f_b = args[4], args[5], args[16]
        T: cutlass.Constexpr = self.tokens
        H: cutlass.Constexpr = self.heads
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        requests: cutlass.Constexpr = output.shape[0] // T
        total_items: cutlass.Constexpr = H * requests
        first = Int32(total_items * cta // self.ctas)
        count = Int32(total_items * (cta + 1) // self.ctas) - first
        conv_type: cutlass.Constexpr = conv_state.element_type

        smem = cutlass.utils.SmemAllocator()
        pages = alloc(smem, Float32, (self.slots, K * K), align=1024)
        hcs = alloc(smem, Float32, (2, CONSTS, K))  # per head slot, channel
        raw = alloc(smem, BFloat16, (self.items, T, K), align=16)  # raw gates
        table = alloc(smem, Int32, (self.items, META))
        betas = alloc(smem, Float32, (self.items, 8))  # sigmoid(beta) per token
        # Per group: the 2q scan vectors (2 blocks), v (then the outputs), the fold
        # weights w_t.
        qkvd = alloc(smem, Float32, (GROUPS, 4, T, K), align=128)
        xv = cute.make_tensor(
            at(qkvd, 0, 0, 0, 0),
            cute.make_layout((GROUPS, 2 * T * K), stride=(4 * T * K, 1)),
        )
        v_s, fw_s = qkvd[None, 2, None, None], qkvd[None, 3, None, None]
        if cutlass.const_expr(vectors(T) != 2 * T):  # odd q: a padded vector block
            xv = alloc(smem, Float32, (GROUPS, vectors(T) * K), align=128)
        fu_s = alloc(smem, Float32, (GROUPS, T, K))  # the old corrections u_t
        # The prologue F_A scratch (``fas`` below) overlays qkvd and fu_s; a build with
        # more items reserves the bytes past them here, directly after fu_s, so the
        # scratch stays off the buffers that follow (fa_spill_bytes).
        FA_SPILL: cutlass.Constexpr = fa_spill_bytes(T, self.items)
        if cutlass.const_expr(FA_SPILL > 0):
            alloc(smem, Uint8, (FA_SPILL,))
        fd_s = alloc(smem, Float32, (GROUPS, K))  # D_n
        ce_s = alloc(smem, Float32, (GROUPS, T * T))  # the scan's token couplings
        g_s = alloc(smem, BFloat16, (GROUPS, T, K))
        convs = alloc(smem, conv_type, (GROUPS, self.conv_bufs, 3, K * self.window),
                      align=128)  # fmt: skip
        xs = alloc(smem, BFloat16, (GROUPS, T, 3, K), align=128)
        gs = alloc(smem, BFloat16, (GROUPS, T, K), align=128)
        kgs = alloc(smem, BFloat16, (GROUPS, T, 2 * K), align=128)
        uss = alloc(smem, Float32, (GROUPS, T, K), align=128)
        kgo = alloc(smem, BFloat16, (GROUPS, T, 2 * K), align=128)  # new key/gate
        sums = alloc(smem, Float32, (GROUPS, sums_count(T), 4))
        # Two page barriers per ring slot, alternating by the slot's generation
        # (item j // self.slots): see page_barrier.
        # (SmemAllocator.allocate(type, n) is ONE element aligned to n: allocate bytes.)
        NBARS: cutlass.Constexpr = 2 * self.slots + GROUPS + 2
        bars = cute.recast_ptr(smem.allocate(8 * NBARS, 8), dtype=cutlass.Uint64)
        state_full, stage_full = bars, bars + 2 * self.slots
        fb_full = bars + 2 * self.slots + GROUPS
        fa_full = bars + 2 * self.slots + GROUPS + 1
        # Prologue scratch: the F_B rows of the CTA's heads in the last page slot (its
        # page is loaded after the gate projection), the F_A rows of its items over
        # the q / k / v / decay blocks (unused until the first prep).
        fbs = cute.make_tensor(
            cute.recast_ptr(at(pages, self.slots - 1, 0), dtype=BFloat16),
            cute.make_layout((2, K, K), stride=(K * K, K, 1)),
        )
        fas = cute.make_tensor(
            cute.recast_ptr(at(qkvd, 0, 0, 0, 0), dtype=BFloat16),
            cute.make_layout((self.items, T, K), stride=(T * K, K, 1)),
        )

        if tid == 0:
            for s in cutlass.range_constexpr(2 * self.slots):  # one arrival per quarter
                cute.arch.mbarrier_init(state_full + s, PAGE_BYTES // COPY_BYTES)
            for g in cutlass.range_constexpr(GROUPS):
                cute.arch.mbarrier_init(stage_full + g, 1)
            cute.arch.mbarrier_init(fb_full, 1)
            cute.arch.mbarrier_init(fa_full, 1)
            cute.arch.mbarrier_init_fence()
        # The item table: host-staged step metadata (slot table, accepted counts,
        # record rows, pending counts), no predecessor output.
        if tid < count:
            head, request, slot, conv_slot, conv_offset, pending, rec = self.item_info(
                args, first + tid
            )
            table[tid, SLOT] = slot
            table[tid, HEAD] = head
            table[tid, REQUEST] = request
            table[tid, CONV_SLOT] = conv_slot
            table[tid, CONV_OFFSET] = conv_offset
            table[tid, PENDING] = pending
            table[tid, RECORD] = rec
        cute.arch.sync_warp()
        cute.arch.barrier()
        ps = zeros(8, Int64)  # TRACE: prologue stamps
        if cutlass.const_expr(self.trace):
            ps[1] = clock64()
        h0 = first // requests
        h1 = (first + count - 1) // requests
        heads = h1 - h0 + 1
        # Before the PDL wait: the channel weights of the CTA's heads (synchronous
        # loads, issued before the state stream they would queue behind), then the
        # first pages (this layer's state) and the F_B rows.
        hslot = tid // K
        BULK_HC: cutlass.Constexpr = self.bulk_head_constants(args)
        if cutlass.const_expr(BULK_HC):  # conv weight and dt rows: 13 copies a head
            lane, hw = tid % 32, tid // 32
            if hw < heads:
                rows = hcs[hw, None, None]
                if lane < 12:
                    copy_g2s(at(rows, lane, 0),
                             at(args[1], lane // 4, lane % 4, (h0 + hw) * K), K * 4,
                             fb_full)  # fmt: skip
                if lane == 12:
                    copy_g2s(at(rows, DT, 0), at(args[7], (h0 + hw) * K), K * 4, fb_full)
        elif hslot < heads:
            self.head_constants(hcs[hslot, None, None], args, h0 + hslot, tid % K)
        if tid == 0:  # F_B first (L2-resident): the gate projection waits on it
            hc_bytes = 0
            if cutlass.const_expr(BULK_HC):
                hc_bytes = heads * 13 * K * 4
            cute.arch.mbarrier_arrive_and_expect_tx(fb_full,
                                                    heads * K * K * 2 + hc_bytes)  # fmt: skip
            for h in cutlass.range_constexpr(2):
                if h < heads:
                    copy_g2s(at(fbs, h, 0, 0), at(f_b, (h0 + h) * K, 0), K * K * 2,
                             fb_full)  # fmt: skip
        cute.arch.sync_warp()
        if cutlass.const_expr(self.trace):
            ps[2] = clock64()
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.trace):
            ps[3] = clock64()
        # The F_A rows (16 B per thread, all in flight at once) and the betas:
        # synchronous loads, before the page burst they would queue behind (dozens
        # of small bulk copies cost thousands of cycles of issue).
        FA_CHUNKS: cutlass.Constexpr = K * 2 // 16
        FA_ROUNDS: cutlass.Constexpr = -(-self.items * T * FA_CHUNKS // THREADS)
        fav = cute.make_rmem_tensor((FA_ROUNDS, 4), Uint32)
        for k in cutlass.range_constexpr(FA_ROUNDS):
            idx = tid + k * THREADS
            item = idx // (T * FA_CHUNKS)
            if item < count:
                t, part = (idx // FA_CHUNKS) % T, idx % FA_CHUNKS
                row = table[item, REQUEST] * T + t
                v = load_global_u32x4(at(f_a, row, part * 8))
                for e in cutlass.range_constexpr(4):
                    fav[k, e] = v[e]
        if tid < count * T:  # read by the groups after the gate projection's barrier
            item, t = tid // T, tid % T
            row = table[item, REQUEST] * T + t
            betas[item, t] = triton_sigmoid(Float32(beta[row, table[item, HEAD]]))
        if cutlass.const_expr(BULK_HC):  # noqa: SIM102
            if hslot < heads:  # read by the groups after the gate projection's barrier
                hcs[hslot, A_EXP, tid % K] = triton_exp(Float32(args[6][h0 + hslot]))
        for k in cutlass.range_constexpr(FA_ROUNDS):
            idx = tid + k * THREADS
            item = idx // (T * FA_CHUNKS)
            if item < count:
                t, part = (idx // FA_CHUNKS) % T, idx % FA_CHUNKS
                store_shared_u32x4(at(fas, item, t, part * 8),
                                   [fav[k, e] for e in range(4)])  # fmt: skip
        g = tid // GROUP_THREADS
        c = tid % GROUP_THREADS
        buffers = (
            convs[g, None, None, None], xs[g, None, None, None], gs[g, None, None],
            kgs[g, None, None], uss[g, None, None],
        )  # fmt: skip
        if g < count:  # the group's first item's inputs
            self.stage_item(args, table, g, buffers, stage_full + g, 0, c)
        cute.arch.sync_warp()
        if cutlass.const_expr(self.trace):
            ps[0] = clock64()
        self.bwait(fb_full, 0, "fb_full")
        if cutlass.const_expr(self.trace):
            ps[7] = clock64()
        # The state stream starts once the small copies the prologue waits on have
        # landed (issued earlier, they queue behind the chip-wide page burst); its
        # first pages fill during the gate projection.
        if tid == 0:
            for s in cutlass.range_constexpr(self.slots - 1):
                if s < count:
                    self.load_page(args, pages, s, table, s, state_full)
        cute.arch.sync_warp()
        cute.arch.barrier()  # F_A
        if cutlass.const_expr(self.trace):
            ps[4] = clock64()
        if cutlass.const_expr("gate" not in self.skip):
            if cutlass.const_expr(self.groll):
                self.gate_projection_loop(tid, count, h0, table, fbs, fas, raw)
            else:
                self.gate_projection(tid, count, h0, table, fbs, fas, raw)
        cute.arch.sync_warp()
        cute.arch.barrier()  # raw gates; the last page slot and the blocks are free
        if cutlass.const_expr(self.trace):
            ps[5] = clock64()
            if tid == 0:
                self.bwait(state_full, 0, "trace page 0")
                ps[6] = clock64()
                cta_t, _, _ = cute.arch.block_idx()
                if cta_t % 53 == 0:
                    cute.printf("PTRACE cta {} count {} table {} hc+issue {} pdl {} fa+stage-issue {} fbwait {} fawait+burst {} gate {} page0 {}", cta_t, count, ps[1] - k0, ps[2] - ps[1], ps[3] - ps[2], ps[0] - ps[3], ps[7] - ps[0], ps[4] - ps[7], ps[5] - ps[4], ps[6] - k0)  # noqa: E501
        if tid == 0:
            if self.slots - 1 < count:
                last = self.slots - 1
                self.load_page(args, pages, last, table, last, state_full)
        cute.arch.sync_warp()
        ops = (xv, v_s, g_s, fw_s, fu_s, fd_s, ce_s)
        outs = (kgo[g, None, None],)
        sums_g = (sums[g, None, None],)
        if cutlass.const_expr("loop" not in self.skip):
            self.group_items(args, g, c, count, h0, pages, table, betas, raw, hcs,
                             buffers, ops, outs, sums_g, state_full,
                             stage_full + g, k0)  # fmt: skip
        if cutlass.const_expr(self.mx):
            cute.arch.barrier()  # both groups' outputs stored
            self.quantize_outputs(args, tid, count, table)

    @cute.jit
    def gate_projection_loop(self, tid, count, h0, table, fbs, fas, raw, swz: cutlass.Constexpr = False):
        """``gate_projection`` (GROLL) with the items as a runtime loop: the same per-item F_B fragment loads (on a
        head change), the same MMA chains in the same order and the same BF16 roundings; each item's results go to
        ``raw`` at once (the caller's barrier orders them before any read; ``raw`` does not overlay F_A)."""
        T: cutlass.Constexpr = self.tokens
        lane, warp = tid % 32, tid // 32
        group_id, quarter = lane >> 2, lane & 3
        wq, half = warp % 4, warp // 4
        PER: cutlass.Constexpr = self.items // 2
        wr = cute.make_rmem_tensor((2, 8, 4), Uint32)
        acc = cute.make_rmem_tensor((2, 4), Float32)
        cached = Int32(-1)
        for i in cutlass.range(PER, unroll=1):
            j = half + 2 * i
            if j < count:
                head = table[j, HEAD]
                if head != cached:
                    fb = fbs[head - h0, None, None]
                    for m in cutlass.range_constexpr(2):
                        for chunk in cutlass.range_constexpr(8):
                            feature = 32 * wq + 16 * m + group_id
                            col = 16 * chunk + 4 * quarter
                            if cutlass.const_expr(swz):  # granule ^ row % 8 (row % 8 = group_id)
                                col = ((2 * chunk + quarter // 2) ^ group_id) * 8 + (quarter % 2) * 4
                            low = load_shared_u32x2(at(fb, feature, col))
                            high = load_shared_u32x2(at(fb, feature + 8, col))
                            wr[m, chunk, 0], wr[m, chunk, 2] = low
                            wr[m, chunk, 1], wr[m, chunk, 3] = high
                    cached = head
                cute.arch.sync_warp()  # converged for mma.sync
                for m in cutlass.range_constexpr(2):
                    chains: cutlass.Constexpr = 4 if self.gate_mode == 1 else 1
                    part = zeros((chains, 4), Float32)
                    for chunk in cutlass.range_constexpr(8):
                        chain: cutlass.Constexpr = (
                            chunk // 2 if self.gate_mode == 1 else 0
                        )
                        wa = tuple(wr[m, chunk, e] for e in range(4))
                        acol = 16 * chunk + 4 * quarter
                        if cutlass.const_expr(swz):
                            acol = ((2 * chunk + quarter // 2) ^ (group_id % T)) * 8 + (quarter % 2) * 4
                        ab = load_shared_u32x2(at(fas, j, group_id % T, acol))
                        mma_into(part[chain, None], wa, ab, bf16=True)
                    for e in cutlass.range_constexpr(4):
                        value = part[0, e]
                        if cutlass.const_expr(self.gate_mode == 1):
                            value = Float32(0) + (
                                ((value + part[1, e]) + part[2, e]) + part[3, e]
                            )
                        acc[m, e] = value
                for m in cutlass.range_constexpr(2):
                    for e in cutlass.range_constexpr(4):
                        t = 2 * quarter + e % 2
                        feature = 32 * wq + 16 * m + group_id + 8 * (e // 2)
                        if t < T:
                            raw[j, t, feature] = BFloat16(acc[m, e])
        cute.arch.sync_warp()

    @cute.jit
    def gate_projection(self, tid, count, h0, table, fbs, fas, raw, swz: cutlass.Constexpr = False):
        """raw[j, t, f] = BF16(F_B[head_j] @ F_A[j, t]) for the CTA's items (warp w:
        features 32 (w % 4) + [0, 32), items w // 4, w // 4 + 2, ...; KdaWS's MMA
        chain per item). Results are held until every warp has read F_A (which
        overlays the operand blocks)."""
        T: cutlass.Constexpr = self.tokens
        lane, warp = tid % 32, tid // 32
        group_id, quarter = lane >> 2, lane & 3
        wq, half = warp % 4, warp // 4
        PER: cutlass.Constexpr = self.items // 2
        acc = cute.make_rmem_tensor((PER, 2, 4), Float32)
        wr = cute.make_rmem_tensor((2, 8, 4), Uint32)
        cached = Int32(-1)
        for i in cutlass.range_constexpr(PER):
            j = half + 2 * i
            if j < count:
                head = table[j, HEAD]
                if head != cached:
                    fb = fbs[head - h0, None, None]
                    for m in cutlass.range_constexpr(2):
                        for chunk in cutlass.range_constexpr(8):
                            feature = 32 * wq + 16 * m + group_id
                            col = 16 * chunk + 4 * quarter
                            if cutlass.const_expr(swz):  # granule ^ row % 8 (row % 8 = group_id)
                                col = ((2 * chunk + quarter // 2) ^ group_id) * 8 + (quarter % 2) * 4
                            low = load_shared_u32x2(at(fb, feature, col))
                            high = load_shared_u32x2(at(fb, feature + 8, col))
                            wr[m, chunk, 0], wr[m, chunk, 2] = low
                            wr[m, chunk, 1], wr[m, chunk, 3] = high
                    cached = head
                cute.arch.sync_warp()  # converged for mma.sync
                for m in cutlass.range_constexpr(2):
                    chains: cutlass.Constexpr = 4 if self.gate_mode == 1 else 1
                    part = zeros((chains, 4), Float32)
                    for chunk in cutlass.range_constexpr(8):
                        chain: cutlass.Constexpr = (
                            chunk // 2 if self.gate_mode == 1 else 0
                        )
                        wa = tuple(wr[m, chunk, e] for e in range(4))
                        acol = 16 * chunk + 4 * quarter
                        if cutlass.const_expr(swz):
                            acol = ((2 * chunk + quarter // 2) ^ (group_id % T)) * 8 + (quarter % 2) * 4
                        ab = load_shared_u32x2(at(fas, j, group_id % T, acol))
                        mma_into(part[chain, None], wa, ab, bf16=True)
                    for e in cutlass.range_constexpr(4):
                        value = part[0, e]
                        if cutlass.const_expr(self.gate_mode == 1):
                            value = Float32(0) + (
                                ((value + part[1, e]) + part[2, e]) + part[3, e]
                            )
                        acc[i, m, e] = value
        cute.arch.sync_warp()
        cute.arch.barrier()  # every warp has read F_A
        for i in cutlass.range_constexpr(PER):
            j = half + 2 * i
            if j < count:
                for m in cutlass.range_constexpr(2):
                    for e in cutlass.range_constexpr(4):
                        t = 2 * quarter + e % 2
                        feature = 32 * wq + 16 * m + group_id + 8 * (e // 2)
                        if t < T:
                            raw[j, t, feature] = BFloat16(acc[i, m, e])

    # ------------------------------------------------------------- group loop
    @cute.jit
    def group_items(self, args, g, c, count, h0, pages, table, betas, raw, hcs,
                    buffers, ops, outs, sums_g, state_full, stage_full, k0):  # fmt: skip
        xv, v_s, g_s, fw_s, fu_s, fd_s, ce_s = ops
        (kgo,) = outs
        state, output = args[9], args[10]
        T: cutlass.Constexpr = self.tokens
        NV: cutlass.Constexpr = 2 * T
        H: cutlass.Constexpr = self.heads
        dim: cutlass.Constexpr = H * K
        lane, warp = c % 32, c // 32
        lane_in, base = c % LANES, (c // LANES) * ROWS  # rows base + [0, 8)
        own = base + lane_in
        if cutlass.const_expr(T > 4):  # scan_halves' row order (see there)
            own = base + 4 * (lane_in & 1) + 2 * ((lane_in >> 2) & 1) + ((lane_in >> 1) & 1)
        # The output channel / norm weight / gate of this thread's row: c up to q4.
        col = c
        if cutlass.const_expr(T > 4):
            col = own
        nw = args[12][col]
        mine = (count - g + 1) // 2  # this group's items: g, g + 2, ...
        pt = zeros(6, Int64)  # TRACE: prep sub-phases
        # The group's previous item (outputs before the gated norm, output gates,
        # valid / token / head): its norm rides on the next prep's block reduction.
        po = cute.make_rmem_tensor(T, Float32)
        pg = cute.make_rmem_tensor(T, Float32)
        pm = cute.make_rmem_tensor(3, Int32)
        pr = cute.make_rmem_tensor(T, Float32)  # UNI: the previous item's RMSNorm factors (from this prep)
        for t in cutlass.range_constexpr(T):
            po[t] = Float32(0)
            pr[t] = Float32(0)
        pm[0] = Int32(0)
        tr = zeros(9, Int64)  # TRACE: total, prep, state wait, scan, solve, epi, waits, compute, issue
        t0 = Int64(0)
        ta, tb, tc, td, te = (Int64(0) for _ in range(5))
        if cutlass.const_expr(self.trace):
            t0 = clock64()
        vals = cute.make_rmem_tensor(2 * T, Float32)  # WARM2: the scan's row sums
        if cutlass.const_expr(self.warm2 and T > 4):
            for m in cutlass.range_constexpr(2 * T):
                vals[m] = Float32(0)
        for jj in cutlass.range(mine, unroll=1):
            j = g + GROUPS * jj
            slot, head = table[j, SLOT], table[j, HEAD]
            pending, rec = table[j, PENDING], table[j, RECORD]
            token = table[j, REQUEST] * T
            if cutlass.const_expr(self.trace):
                ta = clock64()
            self.bwait(stage_full, jj % 2, "stage_full")
            if c == 0:  # the previous item's bulk stores have read their buffers
                wait_bulk_reads()
            cute.arch.sync_warp()
            if cutlass.const_expr(self.trace):
                tw = clock64()
                tr[6] = tr[6] + (tw - ta)
            item_buffers = (buffers[0][jj % self.conv_bufs, None, None], *buffers[1:])
            if cutlass.const_expr("prep" not in self.skip):
                self.prep_item(args, g, c, j, slot, pending, table[j, CONV_OFFSET],
                               raw, hcs[head - h0, None, None], item_buffers, ops,
                               sums_g, kgo, pt, po, pr)  # fmt: skip
            if cutlass.const_expr(self.trace):
                tp = clock64()
                tr[7] = tr[7] + (tp - tw)
            if pm[0] != 0:  # the previous item's outputs
                if slot > 0:
                    if cutlass.const_expr(self.uni):
                        self.finish_uni(args, col, pr, po, pg, pm, nw)
                    else:
                        self.finish(args, col, sums_g[0], NV + T * T + T, po, pg, pm, nw)
                else:
                    self.finish_alone(args, g, c, sums_g[0], po, pg, pm, nw, col)
                pm[0] = Int32(0)
            for t in cutlass.range_constexpr(T):  # this item's output gates
                pg[t] = Float32(g_s[g, t, col])
            self.group_sync(g)  # the block is complete; the staging buffers are read
            if c == 0:
                recst = slot > 0
                if cutlass.const_expr("recst" in self.skip):
                    recst = slot < 0
                if recst:  # the new key / gate records and convolution window
                    convs = item_buffers[0]
                    part_bytes: cutlass.Constexpr = (
                        K * self.window * convs.element_type.width // 8
                    )
                    store_bulk(at(args[19], rec, head, 0, 0), at(kgo, 0, 0),
                               T * 2 * K * 2)  # fmt: skip
                    page = args[3][Int64(table[j, CONV_SLOT]), None, None]
                    for part in cutlass.range_constexpr(3):
                        store_bulk(at(page, part * dim + head * K, 0),
                                   at(convs, part, 0), part_bytes)  # fmt: skip
                    bulk_commit()  # read by the next item's start (one window buffer: its stage)
            if jj + 1 < mine:  # the group's next item's inputs
                self.stage_item(args, table, j + GROUPS, buffers, stage_full,
                                (jj + 1) % self.conv_bufs, c)  # fmt: skip
            cute.arch.sync_warp()
            if cutlass.const_expr(self.trace):
                tb = clock64()
                tr[1] = tr[1] + (tb - ta)
            s = j % self.slots
            if cutlass.const_expr(self.warm2 and T > 4):
                # WARM2 (module note): item 0 runs scan + solve twice through the same
                # code, a dry pass (group 0 scans one key chunk per row half on two warp
                # pairs, group 1 solves; nothing stored, no refill) before the page wait,
                # then the real pass.
                reps = Int32(1)
                if (jj == 0) & (slot > 0):
                    reps = Int32(2)
                for rep in cutlass.range(reps, unroll=1):
                    dry = rep + 1 < reps
                    real = rep + 1 >= reps
                    do_scan = real | (g == 0)
                    do_solve = real | (g == 1)
                    if real:
                        self.bwait(page_barrier(state_full, j, self.slots),
                                   page_parity(j, self.slots), "state_full")  # fmt: skip
                    if cutlass.const_expr(self.trace):
                        tc = clock64()
                        tr[2] = tr[2] + (tc - tb)
                    if slot > 0:
                        stored = (pending > 0) & real
                        if cutlass.const_expr("store" in self.skip):
                            stored = pending < 0
                        destination = state[Int64(slot), head, None, None]
                        chunks, chunks1 = Int32(CHUNKS), Int32(CHUNKS)
                        if dry:
                            chunks, chunks1 = Int32(1) - warp // 2, warp // 2
                        if do_scan:
                            sv = self.scan_halves(g, s, pages, pending, lane_in, base, xv,
                                                  fw_s, fu_s, fd_s, destination, stored,
                                                  chunks, chunks1)  # fmt: skip
                            for m in cutlass.range_constexpr(NV):
                                vals[m] = sv[m]
                        fence_async_shared()
                        cute.arch.sync_warp()
                        if lane == 0:
                            if (j + self.slots < count) & real:
                                self.load_quarter(args, pages, s, table, j + self.slots,
                                                  state_full, warp)  # fmt: skip
                        cute.arch.sync_warp()
                        if cutlass.const_expr(self.trace):
                            td = clock64()
                            tr[3] = tr[3] + (td - tc)
                        if cutlass.const_expr("solve" not in self.skip):
                            if do_solve:
                                self.solve([vals[m] for m in range(NV)], g, betas, j, own,
                                           v_s, ce_s, args[18][rec, head, None, None],
                                           po)  # fmt: skip
                            if real:
                                pm[0], pm[1], pm[2] = Int32(1), token, head
                        if cutlass.const_expr(self.trace):
                            te = clock64()
                            tr[4] = tr[4] + (te - td)
                            tr[5] = tr[5] + (clock64() - te)
                if slot <= 0:
                    self.release_slot(args, c, j, count, pages, table, state_full, False)
                    for t in cutlass.range_constexpr(T):
                        output[token + t, head * K + c] = BFloat16(0)
            else:
                self.bwait(page_barrier(state_full, j, self.slots),
                           page_parity(j, self.slots), "state_full")  # fmt: skip
                if cutlass.const_expr(self.trace):
                    tc = clock64()
                    tr[2] = tr[2] + (tc - tb)
                if slot > 0:
                    stored = pending > 0
                    if cutlass.const_expr("store" in self.skip):
                        stored = pending < 0
                    destination = state[Int64(slot), head, None, None]
                    if cutlass.const_expr(T <= 4):
                        acc = cute.make_rmem_tensor((ROWS, NV), Float32)
                        self.scan(acc, g, s, pages, pending, lane_in, base, xv, fw_s, fu_s,
                                  fd_s, destination, stored)  # fmt: skip
                    else:
                        values = self.scan_halves(g, s, pages, pending, lane_in, base, xv,
                                                  fw_s, fu_s, fd_s, destination, stored)  # fmt: skip
                    # The checkpoint left from registers: the warp's quarter of the slot
                    # (its own rows, read) is free for the next page at once.
                    fence_async_shared()
                    cute.arch.sync_warp()
                    if lane == 0:
                        if j + self.slots < count:
                            self.load_quarter(args, pages, s, table, j + self.slots,
                                              state_full, warp)  # fmt: skip
                    cute.arch.sync_warp()
                    if cutlass.const_expr(self.trace):
                        td = clock64()
                        tr[3] = tr[3] + (td - tc)
                    if cutlass.const_expr("solve" not in self.skip):
                        if cutlass.const_expr(T <= 4):
                            values = self.rows_reduce(acc, lane_in)
                        self.solve(values, g, betas, j, own, v_s, ce_s,
                                   args[18][rec, head, None, None], po)  # fmt: skip
                        pm[0], pm[1], pm[2] = Int32(1), token, head
                    # Each warp refills its own quarter of the slot once that quarter's
                    # checkpoint store has read it (no group barrier: thread c owns row
                    # c's outputs, which its epilogue thread reads).
                    if cutlass.const_expr(self.trace):
                        te = clock64()
                        tr[4] = tr[4] + (te - td)
                    if cutlass.const_expr(self.trace):
                        tr[5] = tr[5] + (clock64() - te)
                else:
                    self.release_slot(args, c, j, count, pages, table, state_full, False)
                    for t in cutlass.range_constexpr(T):
                        output[token + t, head * K + c] = BFloat16(0)
        if pm[0] != 0:  # the group's last item
            self.finish_alone(args, g, c, sums_g[0], po, pg, pm, nw, col)
        if cutlass.const_expr(self.trace):  # noqa: SIM102
            if c == 0:
                cta, _, _ = cute.arch.block_idx()
                if cta % 53 == 0:
                    cute.printf("TRACE cta {} g {} items {} prologue {} total {} prep {} (waits {} compute {}) wstate {} scan {} solve {} epi {} | conv {} decay {} bsum {} sync {} vec {} fold {}", cta, g, mine, t0 - k0, clock64() - t0, tr[1], tr[6], tr[7], tr[2], tr[3], tr[4], tr[5], pt[0], pt[1], pt[2], pt[3], pt[4], pt[5])  # noqa: E501

    @cute.jit
    def release_slot(self, args, c, j, count, pages, table, state_full, stored):
        """Item j's slot is free once its checkpoint store has read it: thread 0
        refills it with item j + self.slots's page."""
        if c == 0:
            if stored:
                wait_bulk_reads()
            if j + self.slots < count:
                self.load_page(args, pages, j % self.slots, table, j + self.slots,
                               state_full)  # fmt: skip
        cute.arch.sync_warp()

    # ------------------------------------------------------------------- scan
    def pfma(self, a, b, c):
        """Lanewise a * b + c of FP32 pairs (packed, or two FFMAs: the same bits)."""
        if self.packed:
            return fma2(a, b, c)
        return (fma(a[0], b[0], c[0]), fma(a[1], b[1], c[1]))

    @cute.jit
    def scan(self, acc, b, s, pages, pending, lane_in, base, xv, fw_s, fu_s, fd_s,
             destination, stored):
        """One pass over this thread's state elements (rows base + [0, 8), keys
        4 (lane_in + 8 j) + [0, 4)): the pending commit is folded in,
        S = fma(S_0, D_n, fc), fc = sum_t fma(u_t, w_t, fc) over t = q - 1 .. 0
        (w_t = kn_t P_t; tokens t >= n are zeros), the committed element goes back
        into the page slot, and acc[r, m] += S[r, key] x_m[key] over the 2q scan
        vectors (x = [G_t k_t; G_t q_t])."""
        T: cutlass.Constexpr = self.tokens
        NV: cutlass.Constexpr = 2 * T
        NVP: cutlass.Constexpr = vectors(T)
        start = Float32(0)
        if pending == 0:
            start = Float32(-0.0)  # S + (-0) == S for every S, -0 included
        us = cute.make_rmem_tensor((ROWS, T), Float32)
        for t in cutlass.range_constexpr(T):
            for h in cutlass.range_constexpr(2):
                u4 = load_shared_f32x4(at(fu_s, b, t, base + 4 * h))
                for e in cutlass.range_constexpr(4):
                    us[4 * h + e, t] = u4[e]
        for rr in cutlass.range_constexpr(ROWS):
            for m in cutlass.range_constexpr(NV):
                acc[rr, m] = Float32(0)
        if cutlass.const_expr(self.roll & 1):
            for ch in cutlass.range(CHUNKS, unroll=1):
                self.scan_chunk(acc, ch, b, s, pages, start, us, lane_in, base, xv,
                                fw_s, fd_s, destination, stored)  # fmt: skip
                cute.arch.sync_warp()  # bounds ptxas's load hoisting (spills)
        else:
            for ch in cutlass.range_constexpr(CHUNKS):
                self.scan_chunk(acc, ch, b, s, pages, start, us, lane_in, base, xv,
                                fw_s, fd_s, destination, stored)  # fmt: skip
                if cutlass.const_expr(ch % self.fold_fence == self.fold_fence - 1):
                    cute.arch.sync_warp()  # bounds ptxas's load hoisting (spills)

    @cute.jit
    def scan_chunk(self, acc, ch, b, s, pages, start, us, lane_in, base, xv, fw_s, fd_s,
                   destination, stored):
        """`scan`'s key chunk ch (keys 4 (lane_in + 8 ch) + [0, 4)) over the 8 rows."""
        T: cutlass.Constexpr = self.tokens
        NV: cutlass.Constexpr = 2 * T
        NVP: cutlass.Constexpr = vectors(T)
        key = 4 * (lane_in + LANES * ch)
        d4 = load_shared_f32x4(at(fd_s, b, key))
        w4 = [load_shared_f32x4(at(fw_s, b, t, key)) for t in range(T)]
        xs = cute.make_rmem_tensor((4, NVP), Float32)
        for e in cutlass.range_constexpr(4):
            for h in cutlass.range_constexpr(NVP // 4):
                # swizzled: [chunk][e][h][lane][4] (lanes read 128 B in a row)
                pos = (((ch * 4 + e) * (NVP // 4) + h) * LANES + lane_in) * 4
                x4 = load_shared_f32x4(at(xv, b, pos))
                for i in cutlass.range_constexpr(4):
                    xs[e, 4 * h + i] = x4[i]
        if cutlass.const_expr("scan" in self.skip):
            for e in cutlass.range_constexpr(4):
                for m in cutlass.range_constexpr(NV):
                    acc[0, m] = acc[0, m] + xs[e, m] + w4[0][e] + d4[e]
        for rr in cutlass.range_constexpr(ROWS):
            address = at(pages, s, (base + rr) * K + key)
            sv = load_shared_f32x4(address)
            new = [Float32(0) for _ in range(4)]
            if cutlass.const_expr("scan" in self.skip):
                new = [sv[e] for e in range(4)]
            else:
                for p in cutlass.range_constexpr(2):
                    fc = (start, start)
                    for i in cutlass.range_constexpr(T):
                        t = T - 1 - i
                        fc = self.pfma((us[rr, t], us[rr, t]),
                                       (w4[t][2 * p], w4[t][2 * p + 1]), fc)  # fmt: skip
                    pair = self.pfma((sv[2 * p], sv[2 * p + 1]),
                                     (d4[2 * p], d4[2 * p + 1]), fc)  # fmt: skip
                    new[2 * p], new[2 * p + 1] = pair
                for e in cutlass.range_constexpr(4):
                    for p in cutlass.range_constexpr(NV // 2):
                        pair = (acc[rr, 2 * p], acc[rr, 2 * p + 1])
                        pair = self.pfma((new[e], new[e]),
                                         (xs[e, 2 * p], xs[e, 2 * p + 1]), pair)  # fmt: skip
                        acc[rr, 2 * p], acc[rr, 2 * p + 1] = pair
            if cutlass.const_expr("store" not in self.skip):  # noqa: SIM102
                if stored:
                    store_global_f32x4(at(destination, base + rr, key), new)

    @cute.jit
    def scan_halves(self, b, s, pages, pending, lane_in, base, xv, fw_s, fu_s, fd_s,
                    destination, stored, chunks=CHUNKS, chunks1=None):
        """`scan` + `rows_reduce` above q4 (2q = 10..16 vectors): the thread's 8 rows
        in two halves of 4 (rows base + 4 h + [0, 4)), so the live partials are
        `acc[4][2q]` and `us[4][q]` (~200 registers at q8, not ~290). Each half walks every
        key chunk (the chunk's vectors and fold weights are read once per half) and is
        reduced over the 8 lanes by the transposed butterfly's ^4, ^2 stages; a last
        transposed ^1 across the two halves leaves lane l the full sums of row
        base + 4 (l & 1) + 2 ((l >> 2) & 1) + ((l >> 1) & 1). Per element the fold and
        the dot-product partials are `scan`'s operations in `scan`'s order (chunks,
        then keys), and every row sum is the same xor-4, 2, 1 tree: only which lane ends
        up with which row differs."""
        T: cutlass.Constexpr = self.tokens
        NV: cutlass.Constexpr = 2 * T
        NVP: cutlass.Constexpr = vectors(T)
        HALF: cutlass.Constexpr = ROWS // 2
        start = Float32(0)
        if pending == 0:
            start = Float32(-0.0)  # S + (-0) == S for every S, -0 included
        red = cute.make_rmem_tensor((2, NV), Float32)
        if cutlass.const_expr(self.roll & 2):  # the halves as a runtime loop
            for hf in cutlass.range(2, unroll=1):
                self.scan_half(red, hf, b, s, pages, start, lane_in, base, xv, fw_s, fu_s,
                               fd_s, destination, stored, chunks, pending)  # fmt: skip
        else:
            for hf in cutlass.range_constexpr(2):
                self.scan_half(red, hf, b, s, pages, start, lane_in, base, xv, fw_s, fu_s,
                               fd_s, destination, stored,
                               chunks if hf == 0 or chunks1 is None else chunks1, pending)  # fmt: skip
        reduced = [[red[h, m] for m in range(NV)] for h in range(2)]
        # Across the halves: transposed ^1 (lane bit 0 keeps the second half's row).
        upper = (lane_in & 1) != 0
        values = []
        for m in cutlass.range_constexpr(NV):
            send = reduced[0][m] if upper else reduced[1][m]
            keep = reduced[1][m] if upper else reduced[0][m]
            values.append(keep + cute.arch.shuffle_sync_bfly(send, 1))
        return values

    @cute.jit
    def scan_half(self, red, hf, b, s, pages, start, lane_in, base, xv, fw_s, fu_s, fd_s,
                  destination, stored, chunks=CHUNKS, pending=None):
        """`scan_halves`' half hf (rows base + 4 hf + [0, 4)): every key chunk, then the
        ^4, ^2 transposed butterfly; this lane's partial row sums into red[hf]."""
        T: cutlass.Constexpr = self.tokens
        NV: cutlass.Constexpr = 2 * T
        HALF: cutlass.Constexpr = ROWS // 2
        us = cute.make_rmem_tensor((HALF, T), Float32)
        if cutlass.const_expr(not self.fold_passes):
            for t in cutlass.range_constexpr(T):
                u4 = load_shared_f32x4(at(fu_s, b, t, base + HALF * hf))
                for e in cutlass.range_constexpr(4):
                    us[e, t] = u4[e]
        acc = cute.make_rmem_tensor((HALF, NV), Float32)
        for rr in cutlass.range_constexpr(HALF):
            for m in cutlass.range_constexpr(NV):
                acc[rr, m] = Float32(0)
        if cutlass.const_expr(self.roll & 1):
            for ch in cutlass.range(chunks, unroll=1):
                if cutlass.const_expr(self.fold_passes):
                    self.halves_chunk_passes(acc, ch, b, s, pages, start, fu_s, hf, lane_in, base,
                                             xv, fw_s, fd_s, destination, stored, pending)  # fmt: skip
                else:
                    self.halves_chunk(acc, ch, b, s, pages, start, us, hf, lane_in, base, xv,
                                      fw_s, fd_s, destination, stored)  # fmt: skip
                cute.arch.sync_warp()  # bounds ptxas's load hoisting (spills)
        else:
            for ch in cutlass.range_constexpr(CHUNKS):
                if cutlass.const_expr(self.fold_passes):
                    self.halves_chunk_passes(acc, ch, b, s, pages, start, fu_s, hf, lane_in, base,
                                             xv, fw_s, fd_s, destination, stored, pending)  # fmt: skip
                else:
                    self.halves_chunk(acc, ch, b, s, pages, start, us, hf, lane_in, base, xv,
                                      fw_s, fd_s, destination, stored)  # fmt: skip
                if cutlass.const_expr(ch % self.fold_fence == self.fold_fence - 1):
                    cute.arch.sync_warp()  # bounds ptxas's load hoisting (spills)
        # This half's 4 rows over the 8 lanes: transposed ^4, ^2.
        rows = [[acc[rr, m] for m in range(NV)] for rr in range(HALF)]
        for stage in cutlass.range_constexpr(2):
            offset: cutlass.Constexpr = 4 >> stage
            half: cutlass.Constexpr = len(rows) // 2
            upper = (lane_in & offset) != 0
            merged = []
            for i in cutlass.range_constexpr(half):
                row_v = []
                for m in cutlass.range_constexpr(NV):
                    send = rows[i][m] if upper else rows[i + half][m]
                    keep = rows[i + half][m] if upper else rows[i][m]
                    row_v.append(keep + cute.arch.shuffle_sync_bfly(send, offset))
                merged.append(row_v)
            rows = merged
        if cutlass.const_expr(isinstance(hf, int)):
            for m in cutlass.range_constexpr(NV):
                red[hf, m] = rows[0][m]
        else:
            if hf == 0:
                for m in cutlass.range_constexpr(NV):
                    red[0, m] = rows[0][m]
            else:
                for m in cutlass.range_constexpr(NV):
                    red[1, m] = rows[0][m]

    @cute.jit
    def halves_chunk(self, acc, ch, b, s, pages, start, us, hf, lane_in, base, xv, fw_s,
                     fd_s, destination, stored):
        """`scan_halves`' key chunk ch of half hf (rows base + 4 hf + [0, 4))."""
        T: cutlass.Constexpr = self.tokens
        NV: cutlass.Constexpr = 2 * T
        NVP: cutlass.Constexpr = vectors(T)
        HALF: cutlass.Constexpr = ROWS // 2
        key = 4 * (lane_in + LANES * ch)
        d4 = load_shared_f32x4(at(fd_s, b, key))
        w4 = [load_shared_f32x4(at(fw_s, b, t, key)) for t in range(T)]
        xs = cute.make_rmem_tensor((4, NVP), Float32)
        for e in cutlass.range_constexpr(4):
            for h in cutlass.range_constexpr(NVP // 4):
                pos = (((ch * 4 + e) * (NVP // 4) + h) * LANES + lane_in) * 4
                x4 = load_shared_f32x4(at(xv, b, pos))
                for i in cutlass.range_constexpr(4):
                    xs[e, 4 * h + i] = x4[i]
        for r4 in cutlass.range_constexpr(HALF):
            row = base + HALF * hf + r4
            sv = load_shared_f32x4(at(pages, s, row * K + key))
            new = [Float32(0) for _ in range(4)]
            for p in cutlass.range_constexpr(2):
                fc = (start, start)
                for i in cutlass.range_constexpr(T):
                    t = T - 1 - i
                    fc = self.pfma((us[r4, t], us[r4, t]),
                                   (w4[t][2 * p], w4[t][2 * p + 1]), fc)  # fmt: skip
                pair = self.pfma((sv[2 * p], sv[2 * p + 1]),
                                 (d4[2 * p], d4[2 * p + 1]), fc)  # fmt: skip
                new[2 * p], new[2 * p + 1] = pair
            for e in cutlass.range_constexpr(4):
                for p in cutlass.range_constexpr(NV // 2):
                    pair = (acc[r4, 2 * p], acc[r4, 2 * p + 1])
                    pair = self.pfma((new[e], new[e]),
                                     (xs[e, 2 * p], xs[e, 2 * p + 1]), pair)  # fmt: skip
                    acc[r4, 2 * p], acc[r4, 2 * p + 1] = pair
            if cutlass.const_expr("store" not in self.skip):  # noqa: SIM102
                if stored:
                    store_global_f32x4(at(destination, row, key), new)

    @cute.jit
    def halves_chunk_passes(self, acc, ch, b, s, pages, start, fu_s, hf, lane_in, base, xv, fw_s,
                            fd_s, destination, stored, pending):
        """`halves_chunk` with the fold as passes of 4 pending tokens (FOLD_PASSES): per pass and token t
        (descending), the 4 rows' u_t (one LDS.128) and the chunk's 4 keys' w_t (one LDS.128) update the 16 fc
        partials of this thread's 4 rows x 4 keys; then S = fma(S_0, D_n, fc) and the 2q dot products as in
        `halves_chunk`. Per element the same fma chain as the q-token chain minus its leading t >= n terms, which
        are exact no-ops there (u = +0 into fc = +0; nothing pending: no pass, fc = start = -0)."""
        T: cutlass.Constexpr = self.tokens
        NV: cutlass.Constexpr = 2 * T
        NVP: cutlass.Constexpr = vectors(T)
        HALF: cutlass.Constexpr = ROWS // 2
        key = 4 * (lane_in + LANES * ch)
        d4 = load_shared_f32x4(at(fd_s, b, key))
        xs = cute.make_rmem_tensor((4, NVP), Float32)
        for e in cutlass.range_constexpr(4):
            for h in cutlass.range_constexpr(NVP // 4):
                pos = (((ch * 4 + e) * (NVP // 4) + h) * LANES + lane_in) * 4
                x4 = load_shared_f32x4(at(xv, b, pos))
                for i in cutlass.range_constexpr(4):
                    xs[e, 4 * h + i] = x4[i]
        f000 = start
        f001 = start
        f010 = start
        f011 = start
        f100 = start
        f101 = start
        f110 = start
        f111 = start
        f200 = start
        f201 = start
        f210 = start
        f211 = start
        f300 = start
        f301 = start
        f310 = start
        f311 = start
        passes = (pending + 3) // 4
        for ps in cutlass.range(passes, unroll=1):
            first = 4 * (passes - 1 - ps)  # this pass: tokens first + 3 .. first
            for i in cutlass.range_constexpr(4):
                t = first + 3 - i
                u4 = load_shared_f32x4(at(fu_s, b, t, base + HALF * hf))
                w4 = load_shared_f32x4(at(fw_s, b, t, key))
                f000, f001 = self.pfma((u4[0], u4[0]), (w4[0], w4[1]), (f000, f001))
                f010, f011 = self.pfma((u4[0], u4[0]), (w4[2], w4[3]), (f010, f011))
                f100, f101 = self.pfma((u4[1], u4[1]), (w4[0], w4[1]), (f100, f101))
                f110, f111 = self.pfma((u4[1], u4[1]), (w4[2], w4[3]), (f110, f111))
                f200, f201 = self.pfma((u4[2], u4[2]), (w4[0], w4[1]), (f200, f201))
                f210, f211 = self.pfma((u4[2], u4[2]), (w4[2], w4[3]), (f210, f211))
                f300, f301 = self.pfma((u4[3], u4[3]), (w4[0], w4[1]), (f300, f301))
                f310, f311 = self.pfma((u4[3], u4[3]), (w4[2], w4[3]), (f310, f311))
        fcs = [f000, f001, f010, f011, f100, f101, f110, f111, f200, f201, f210, f211, f300, f301, f310, f311]
        for r4 in cutlass.range_constexpr(HALF):
            row = base + HALF * hf + r4
            sv = load_shared_f32x4(at(pages, s, row * K + key))
            new = [Float32(0) for _ in range(4)]
            for p in cutlass.range_constexpr(2):
                pair = self.pfma((sv[2 * p], sv[2 * p + 1]), (d4[2 * p], d4[2 * p + 1]),
                                 (fcs[4 * r4 + 2 * p], fcs[4 * r4 + 2 * p + 1]))  # fmt: skip
                new[2 * p], new[2 * p + 1] = pair
            for e in cutlass.range_constexpr(4):
                for p in cutlass.range_constexpr(NV // 2):
                    pair = (acc[r4, 2 * p], acc[r4, 2 * p + 1])
                    pair = self.pfma((new[e], new[e]), (xs[e, 2 * p], xs[e, 2 * p + 1]), pair)  # fmt: skip
                    acc[r4, 2 * p], acc[r4, 2 * p + 1] = pair
            if cutlass.const_expr("store" not in self.skip):  # noqa: SIM102
                if stored:
                    store_global_f32x4(at(destination, row, key), new)

    @cute.jit
    def rows_reduce(self, acc, lane_in):
        """The 8 lanes' partials of rows base + [0, 8) -> lane l holds the 2q full
        sums of row base + l (transposed butterfly: lanes ^4, ^2, ^1)."""
        NV: cutlass.Constexpr = 2 * self.tokens
        rows = [[acc[rr, m] for m in range(NV)] for rr in range(ROWS)]
        for stage in cutlass.range_constexpr(3):
            offset: cutlass.Constexpr = 4 >> stage
            half: cutlass.Constexpr = len(rows) // 2
            upper = (lane_in & offset) != 0
            merged = []
            for i in cutlass.range_constexpr(half):
                row = []
                for m in cutlass.range_constexpr(NV):
                    send = rows[i][m] if upper else rows[i + half][m]
                    keep = rows[i + half][m] if upper else rows[i][m]
                    row.append(keep + cute.arch.shuffle_sync_bfly(send, offset))
                merged.append(row)
            rows = merged
        return rows[0]

    @cute.jit
    def solve(self, values, b, betas, j, own, v_s, ce_s, u_dst, po):
        """Row `own`'s tokens from its scan sums A_t = S_0 (G_t k_t),
        B_t = S_0 (G_t q_t): dot_t = A_t + sum_s<t c_ts u_s, u_t = (v_t - dot_t) beta_t,
        out_t = B_t + sum_s<=t e_ts u_s (BF16-rounded, into `po`); the corrections
        leave from registers into `u_dst`."""
        T: cutlass.Constexpr = self.tokens
        index = couplings(T)
        u = [Float32(0) for _ in range(T)]
        vs = [v_s[b, t, own] for t in range(T)]
        for t in cutlass.range_constexpr(T):
            dot = values[t]
            for s in cutlass.range_constexpr(t):
                dot = fma(ce_s[b, index[("c", t, s)]], u[s], dot)
            u[t] = (vs[t] - dot) * betas[j, t]
            u_dst[t, own] = u[t]
        for t in cutlass.range_constexpr(T):
            o = values[T + t]
            for s in cutlass.range_constexpr(t + 1):
                o = fma(ce_s[b, index[("e", t, s)]], u[s], o)
            po[t] = Float32(BFloat16(o))

    @cute.jit
    def finish(self, args, c, sums, at_sum, po, pg, pm, nw):
        """Gated RMSNorm of the group's previous item (`c`: this thread's channel,
        its scan row: c itself up to q4, scan_halves' permutation above) from its squares' block sums sums[at_sum + t] (synced by the caller);
        the outputs leave from registers."""
        eps, output = args[15], args[10]
        T: cutlass.Constexpr = self.tokens
        token, head = pm[1], pm[2]
        for t in cutlass.range_constexpr(T):
            sumsq = self.quad_sum(sums[at_sum + t, None])
            variance = sumsq * (1.0 / 128) + eps
            rstd = reciprocal(sqrt_approx(variance))
            sigmoid_gate = triton_sigmoid(pg[t])
            result = po[t] * rstd * nw * sigmoid_gate
            output[token + t, head * K + c] = BFloat16(result)

    @cute.jit
    def finish_uni(self, args, c, pr, po, pg, pm, nw):
        """``finish`` with the RMSNorm factors pr[t] = 1 / sqrt(s_t / 128 + eps) the prep's UNI lanes computed."""
        output = args[10]
        T: cutlass.Constexpr = self.tokens
        token, head = pm[1], pm[2]
        for t in cutlass.range_constexpr(T):
            sigmoid_gate = triton_sigmoid(pg[t])
            result = po[t] * pr[t] * nw * sigmoid_gate
            output[token + t, head * K + c] = BFloat16(result)

    @cute.jit
    def finish_alone(self, args, g, c, sums, po, pg, pm, nw, col):
        """`finish` with its own block reduction (no prep to ride on)."""
        T: cutlass.Constexpr = self.tokens
        count: cutlass.Constexpr = 2 if T <= 2 else (4 if T <= 4 else 8)
        terms = [Float32(0) for _ in range(count)]
        for t in cutlass.range_constexpr(T):
            terms[t] = po[t] * po[t]
        self.block_sums(terms, sums, c, count)
        self.group_sync(g)
        self.finish(args, col, sums, 0, po, pg, pm, nw)
        self.group_sync(g)  # sums free again

    @cute.jit
    def block_sums_rounds(self, values, sums, p, count: cutlass.Constexpr):
        """`block_sums` for more than 32 values: rounds of 32 (sums[32 r + i, warp]).
        Every value's reduction tree is the 32-value one (lanes xor 16, 8, 4, 2, 1),
        whatever its index, so each total is the q <= 4 build's bit for bit."""
        lane, warp = p % 32, p // 32
        for r in cutlass.range_constexpr(count // 32):
            chunk = [values[32 * r + i] for i in range(32)]
            total, selected = scatter_reduce(chunk, lane, 32)
            sums[32 * r + selected, warp] = total

    # ------------------------------------------------------------------- prep
    def bulk_head_constants(self, args):
        """The conv weight and dt rows bulk-copy straight into the head table (FP32,
        no conv bias)."""
        return (
            not self.has_bias
            and args[1].element_type == Float32
            and args[7].element_type == Float32
        )

    @cute.jit
    def head_constants(self, hc, args, head, c):
        """Per-head operands of channel c into hc[:, c]: conv weights [3, 4], biases
        [3], exp(A_log), dt."""
        weights, bias, a_log, dt_bias = args[1], args[2], args[6], args[7]
        H: cutlass.Constexpr = self.heads
        dim: cutlass.Constexpr = H * K
        consts = hc[None, c]
        for part in cutlass.range_constexpr(3):
            for i in cutlass.range_constexpr(4):
                consts[4 * part + i] = Float32(weights[part, i, head * K + c])
            if cutlass.const_expr(self.has_bias):
                consts[12 + part] = Float32(bias[part * dim + head * K + c])
            else:
                consts[12 + part] = Float32(0)
        consts[A_EXP] = triton_exp(Float32(a_log[head]))
        consts[DT] = Float32(dt_bias[head * K + c])

    @cute.jit
    def prep_item(self, args, g, c, j, slot, pending, offset, raw, hc, buffers, ops,
                  sums_g, kgo, pt, po, pr):  # fmt: skip
        """Item j's scan operands into the group's block (thread c = channel / key c):
        the 2q scan vectors G_t k_t, G_t q_t (G_t: the decays of tokens 0 .. t), the
        token couplings c_ts = k_s R_ts k_t, e_ts = k_s R_ts q_t (R_ts: the decays of
        tokens s + 1 .. t), v, the fold weights w_t = kn_t P_t and D_n; its new key /
        raw-gate records into `kgo` and its window into the staged one. One block
        reduction for the q / k norms, the couplings and the recorded-key norms.
        Shared memory only."""
        lower_bound, scale = args[13], args[14]
        xv, v_s, g_s, fw_s, fu_s, fd_s, ce_s = ops
        convs, xs, gs, kgs, uss = buffers
        (sums,) = sums_g
        T: cutlass.Constexpr = self.tokens
        NV: cutlass.Constexpr = 2 * T
        FOLD: cutlass.Constexpr = self.folds(args)
        blk = g
        conv_type: cutlass.Constexpr = convs.element_type
        consts = hc[None, c]
        index = couplings(T)
        q0 = Int64(0)
        if cutlass.const_expr(self.trace):
            q0 = clock64()
        if slot > 0:
            # The pending commit's records (staged before this verify writes the new
            # ones); tokens t >= n fold as zeros (+0, or -0 corrections when nothing
            # is pending: the fold's identity).
            masked = Float32(0)
            if pending == 0:
                masked = Float32(-0.0)
            old_keys = zeros(T, Float32)
            old_gates = zeros(T, Float32)
            for t in cutlass.range_constexpr(T):
                fu_s[blk, t, c] = masked
                if cutlass.const_expr(FOLD):  # noqa: SIM102
                    if t < pending:
                        old_keys[t] = Float32(kgs[t, c])
                        old_gates[t] = Float32(kgs[t, K + c])
                        fu_s[blk, t, c] = uss[t, c]
            a = consts[A_EXP]
            dt = consts[DT]

            # Convolution + SiLU of q, k, v (thread c: channel c of each part).
            values = cute.make_rmem_tensor((3, T), Float32)
            for part in cutlass.range_constexpr(3):
                taps = cute.make_rmem_tensor(3, conv_type)
                for t in cutlass.range_constexpr(3):
                    taps[t] = convs[part, c * self.window + offset + t]
                inputs = [xs[t, part, c] for t in range(T)]
                for t in cutlass.range_constexpr(T):
                    accum = Float32(0)
                    if cutlass.const_expr(self.has_bias):
                        accum = consts[12 + part]
                    for i in cutlass.range_constexpr(4):
                        tap = t + i
                        term = taps[tap] if tap < 3 else inputs[tap - 3]
                        accum = fma(Float32(term), consts[4 * part + i], accum)
                    values[part, t] = self.silu(accum)
                row = c * self.window  # the window [tap 1, tap 2, x_0, ..., x_q-1]
                convs[part, row] = conv_type(taps[1])
                convs[part, row + 1] = conv_type(taps[2])
                for t in cutlass.range_constexpr(T):
                    convs[part, row + 2 + t] = conv_type(inputs[t])
            if cutlass.const_expr(self.trace):
                q1 = clock64()
            decays = zeros(T, Float32)
            for t in cutlass.range_constexpr(T):
                v_s[blk, t, c] = values[2, t]
                g_s[blk, t, c] = gs[t, c]
                kgo[t, c] = BFloat16(values[1, t])
                raw_g = raw[j, t, c]
                kgo[t, K + c] = raw_g
                decays[t] = self.decay(a, Float32(raw_g), dt, lower_bound)
            # The decay products of this key: G_t (tokens 0 .. t), R_ts (s + 1 .. t).
            cumulative = [decays[0]]
            for t in cutlass.range_constexpr(1, T):
                cumulative.append(mul_rn(cumulative[t - 1], decays[t]))
            ratio = {}
            for t in cutlass.range_constexpr(1, T):
                ratio[(t, t - 1)] = decays[t]
                for s in cutlass.range_constexpr(t - 1):
                    ratio[(t, s)] = mul_rn(ratio[(t - 1, s)], decays[t])

            # The pending commit's recorded-key squares and decays.
            old_decays = zeros(T, Float32)
            if cutlass.const_expr(FOLD):  # noqa: SIM102
                if pending > 0:
                    for t in cutlass.range_constexpr(T):
                        old_decays[t] = self.decay(a, old_gates[t], dt, lower_bound)
            if cutlass.const_expr(self.trace):
                q2 = clock64()

            # One block reduction: q / k squares, the couplings (raw q / k), the
            # recorded-key squares.
            NS: cutlass.Constexpr = sums_count(T)
            terms = [Float32(0) for _ in range(NS)]
            for t in cutlass.range_constexpr(T):
                terms[2 * t] = values[0, t] * values[0, t]
                terms[2 * t + 1] = values[1, t] * values[1, t]
                terms[NV + T * T + t] = old_keys[t] * old_keys[t]
                terms[NV + T * T + T + t] = po[t] * po[t]  # the previous outputs
            for i in cutlass.range_constexpr(len(index)):
                key = list(index)[i]
                kind, t, s = key
                weighted = values[1, s]
                if cutlass.const_expr(s < t):
                    weighted = mul_rn(weighted, ratio[(t, s)])
                other = values[1, t] if kind == "c" else values[0, t]
                terms[NV + i] = mul_rn(weighted, other)
            if cutlass.const_expr(NS == SUMS):
                self.block_sums(terms, sums, c, SUMS)
            else:
                self.block_sums_rounds(terms, sums, c, NS)
            if cutlass.const_expr(self.trace):
                q3 = clock64()
            fence_async_shared()  # the window and records leave by bulk stores
            self.group_sync(g)  # the partial sums
            if cutlass.const_expr(self.trace):
                q4 = clock64()
            fq = [Float32(0) for _ in range(T)]
            fk = [Float32(0) for _ in range(T)]
            fr = [Float32(0) for _ in range(T)]  # UNI: the fold factors rsqrt(s + 1e-6)
            if cutlass.const_expr(self.uni):
                # Lane l: value l of the 32 uniform ones (rows 0..15 the q / k squares, 80..87 the recorded-key
                # squares, 88..95 the previous outputs' squares), the same ops as the per-thread forms below.
                lane = c % 32
                row = lane
                if lane >= 2 * T:
                    row = lane + T * T
                s_l = self.quad_sum(sums[row, None])
                a_l = s_l + 1.0e-6
                b_l = s_l * (1.0 / 128) + args[15]
                x_l = Float32(cutlass.select_(lane >= 3 * T, b_l, a_l))
                r_l = reciprocal(sqrt_approx(x_l))
                z_l = rsqrt_ftz(a_l)
                for t in cutlass.range_constexpr(T):
                    fq[t] = cute.arch.shuffle_sync(r_l, 2 * t)
                    fk[t] = cute.arch.shuffle_sync(r_l, 2 * t + 1)
                    fr[t] = cute.arch.shuffle_sync(z_l, 2 * T + t)
                    pr[t] = cute.arch.shuffle_sync(r_l, 3 * T + t)
            else:
                for t in cutlass.range_constexpr(T):
                    qn = self.quad_sum(sums[2 * t, None]) + 1.0e-6
                    kn = self.quad_sum(sums[2 * t + 1, None]) + 1.0e-6
                    fq[t] = reciprocal(sqrt_approx(qn))
                    fk[t] = reciprocal(sqrt_approx(kn))
            # The scan vectors (swizzled: [chunk][e][h][lane][4], key c =
            # 4 (lane + 8 chunk) + e).
            NVP: cutlass.Constexpr = vectors(T)
            vec = [Float32(0) for _ in range(NVP)]  # the pad stays +0
            for t in cutlass.range_constexpr(T):
                q_t = mul_rn(mul_rn(values[0, t], fq[t]), scale)
                k_t = mul_rn(values[1, t], fk[t])
                vec[t] = mul_rn(cumulative[t], k_t)
                vec[T + t] = mul_rn(cumulative[t], q_t)
            chunk, lane_in, e = c // (4 * LANES), (c // 4) % LANES, c % 4
            for h in cutlass.range_constexpr(NVP // 4):
                pos = (((chunk * 4 + e) * (NVP // 4) + h) * LANES + lane_in) * 4
                store_shared_f32x4(at(xv, blk, pos), [vec[4 * h + i] for i in range(4)])
            if cutlass.const_expr(self.trace):
                q5 = clock64()
            # The couplings, normalized (thread i: coupling i; one select chain, no
            # per-lane branches).
            norm = Float32(0)
            if cutlass.const_expr(self.roll & 4):
                # Coupling c's (kind, t, s) decoded (token t's block starts at t^2: its
                # t key-key then t + 1 key-query couplings), its operands selected by
                # token: the same products as below, ~4x fewer instructions.
                tc = Int32(0)
                for u in cutlass.range_constexpr(1, T):
                    tc = tc + Int32(cutlass.select_(c >= u * u, Int32(1), Int32(0)))
                rc = c - tc * tc
                sc = rc
                if rc >= tc:  # a key-query coupling
                    sc = rc - tc
                fk_s, fk_t, fq_t = Float32(0), Float32(0), Float32(0)
                for t in cutlass.range_constexpr(T):
                    fk_s = Float32(cutlass.select_(sc == t, fk[t], fk_s))
                    fk_t = Float32(cutlass.select_(tc == t, fk[t], fk_t))
                    fq_t = Float32(cutlass.select_(tc == t, fq[t], fq_t))
                norm = mul_rn(fk_s, fk_t)
                if rc >= tc:
                    norm = mul_rn(fk_s, mul_rn(fq_t, scale))
            else:
                for i in cutlass.range_constexpr(len(index)):
                    key = list(index)[i]
                    kind, t, s = key
                    norm_i = mul_rn(fk[s], fk[t])
                    if cutlass.const_expr(kind == "e"):
                        norm_i = mul_rn(fk[s], mul_rn(fq[t], scale))
                    norm = Float32(cutlass.select_(c == i, norm_i, norm))
            if c < len(index):
                ce_s[blk, c] = mul_rn(self.quad_sum(sums[NV + c, None]), norm)
            # The commit's reverse token loop over this key: w_t = kn_t P_t (P_t:
            # the final_decay token t's update is scaled by) and D_n; tokens t >= n
            # are zeros.
            final_decay = Float32(1)
            for i in cutlass.range_constexpr(T):
                t = T - 1 - i
                w_t = Float32(0)
                if cutlass.const_expr(FOLD):  # noqa: SIM102
                    if t < pending:
                        kn_t = Float32(0)
                        if cutlass.const_expr(self.uni):
                            kn_t = mul_rn(fr[t], old_keys[t])
                        else:
                            total = self.quad_sum(sums[NV + T * T + t, None]) + 1.0e-6
                            kn_t = mul_rn(rsqrt_ftz(total), old_keys[t])
                        w_t = mul_rn(kn_t, final_decay)
                        final_decay = mul_rn(final_decay, old_decays[t])
                fw_s[blk, t, c] = w_t
            fd_s[blk, c] = final_decay
            if cutlass.const_expr(self.trace):
                q6 = clock64()
                pt[0] = pt[0] + (q1 - q0)
                pt[1] = pt[1] + (q2 - q1)
                pt[2] = pt[2] + (q3 - q2)
                pt[3] = pt[3] + (q4 - q3)
                pt[4] = pt[4] + (q5 - q4)
                pt[5] = pt[5] + (q6 - q5)


def couplings(tokens):
    """Index of each token coupling: ("c", t, s) for s < t (key-key), ("e", t, s)
    for s <= t (key-query)."""
    index = {}
    for t in range(tokens):
        for s in range(t):
            index[("c", t, s)] = len(index)
        for s in range(t + 1):
            index[("e", t, s)] = len(index)
    return index
