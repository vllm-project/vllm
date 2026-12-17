# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# ruff: noqa: E501, E741
"""Compile-time geometry and scratch (mailbox) layout of the Qwen4-35B-A3B
launch, kept free of FlyDSL so it is testable without a GPU.

A launch serves R requests x L verify tokens = S rows (S <= 32). Every activation
mailbox is row-major `[S][n]`, row t = request t // L, draft step t % L."""

from .common.plan import BLOCKS, THREADS, WAVES, padded
from .config import (
    GDN_CONV_K,
    GDN_DK,
    GDN_DV,
    GDN_HV,
    GDN_QKVZ,
    HC,
    HC_DIM,
    HC_LOWRANK,
    HIDDEN,
    MAX_R,
    MAX_T,
    MOE_INTER,
    N_EXPERTS,
    TOPK,
)

assert (BLOCKS, THREADS, WAVES) == (256, 512, 8)  # one CTA per MI355X CU, co-resident
MOE_PAIR = TOPK + 1  # (row, expert) pairs per row: top-8 routed + the shared expert

# hyper-connection mix
MIX_KSPLIT = HC_DIM // 1024  # 8: down GEMV split-K across CTAs (1024-wide K slices)
MIX_DOWN_RG = HC_LOWRANK // 16 + 1  # 16 row tiles + the combine-gate tile
MIX_DOWN_TASKS = MIX_DOWN_RG * MIX_KSPLIT  # 136
MIX_UP_TASKS = HIDDEN // 16  # 128 (each covers 16 outputs x 4 branches)
# sum-of-squares partials per (token, branch) published with a residual stream (one
# per 16-row group)
NPART = HIDDEN // 16

# GDN
IP_ROWS = GDN_QKVZ + 2 * GDN_HV  # 12352: [q k v | z | b | a]
IP_RG_MAIN = GDN_QKVZ // 16  # 768 = 3 per CTA; CTAs [0, 4) also run the 4 b/a tiles
assert IP_RG_MAIN % BLOCKS == 0
MAX_CORE_SPLIT = 8  # the scratch's bound on core_split


def core_split(T):
    """V-row splits per value head of the GDN core: 8 for every T (32 heads x 8 =
    256 tasks, one a CTA: the per-token state stores spread over every CU)."""
    return 8


def core_geom(split):
    """(V rows per task, tasks, threads per V row, K elements per thread, xor offsets
    of a row reduce) of the GDN core at `split`."""
    rows = GDN_DV // split
    rpt = 512 // rows
    kpt = GDN_DK // rpt  # state words per thread
    red_offs = tuple(rpt >> k for k in range(1, rpt.bit_length()))
    return rows, GDN_HV * split, rpt, kpt, red_offs


OUT_RG = HIDDEN // 16  # 128

# MoE
SHARED_EXPERT = N_EXPERTS  # index of the shared expert in the stacked arrays
ROUTER_ROWS = N_EXPERTS + 16  # 256 routed logits + shared gate + 15 zero rows
ROUTER_RG = ROUTER_ROWS // 16  # 17
# MXFP4 routed experts in vLLM's AITER layout (Mxfp4MoeBackend.AITER_MXFP4_MXFP4):
# FusedMoE w13 [256, 2 * 512, 1024] (gate rows 0..511, up rows 512..1023), w2
# [256, 2048, 256]; process_weights_after_loading applies shuffle_weight(w, (16, 16))
# and e8m0_shuffles the scales over the flattened [E * rows, groups]. The intermediate
# size (512) needs no AITER padding.
MOE_INTER_PAD = MOE_INTER
# gate/up tasks per expert (32): gate tile n + up tile n + UP_TILE0
GU_PAIRS = MOE_INTER // 16
UP_TILE0 = MOE_INTER_PAD // 16  # 32: first up row tile of w13
DN_RG = HIDDEN // 16  # 128
GU_BYTES = 2 * MOE_INTER_PAD * HIDDEN // 2  # fp4 bytes per expert (w13)
GU_SGROUPS = HIDDEN // 32  # 64
GU_SBYTES = 2 * MOE_INTER_PAD * GU_SGROUPS
DN_BYTES = HIDDEN * MOE_INTER_PAD // 2  # w2: 256-byte rows
DN_SGROUPS = (MOE_INTER_PAD // 32 + 7) // 8 * 8  # 16
DN_SBYTES = HIDDEN * DN_SGROUPS
# bf16 experts (the routed ones of the BF16 checkpoint, and the shared expert): w13
# [2 * 512, 2048] (gate rows, then up rows) and w2 [2048, 512] per expert in
# shuffle_weight (16, 16) order (= packing.pack_bf16)
GU_BYTES_BF16 = 2 * MOE_INTER * HIDDEN * 2
GU_KQ = 4  # K parts of a bf16 gate/up task (16 + 16 units of 16 x 64: an MXFP4 task's bytes)
DN_BYTES_BF16 = HIDDEN * MOE_INTER * 2


def max_slots(T):
    """Union of routed experts of T tokens + the shared expert."""
    return min(TOPK * T, N_EXPERTS) + 1


def max_groups(T, sg):
    """MoE down K-groups of `sg` expert slots (partials summed by the combine)."""
    return (max_slots(T) + sg - 1) // sg


def kphases(T):
    """K phases of the K=HIDDEN activation GEMMs: `[T][2048]` bf16 rows fit the LDS for
    every T <= 32 (the kernel keeps Qwen3.8's two-phase path for wider rows)."""
    return 1


def gu_kphases(T):
    """K halves of the MoE gate/up: the staged `[T][2048]` bf16 rows + the route tables
    fit the LDS for every T <= 32."""
    return 1


def dn_sg(T):
    """Expert slots per MoE down K-group: the staged `[T][SG * 512]` bf16 mid of a
    group fits the LDS with 4 slots for every T <= 32."""
    return 4


# Stage placement: task k of a placed stage runs on CTA (base + k) % 256, so the CTAs
# a stage leaves idle issue the next stage's weights while it runs (every CTA still
# walks the stages in order: deadlock-free, outputs unchanged).
MIXA_BASE = DN_RG  # mix-a down past the MoE combine's CTAs [0, 160)
# branch-aligned mixer K split: one K slice per HC branch (84 down tasks), and a
# placement shift so the down tasks end where the previous stage's CTAs start (both
# mixers follow a 160-CTA stage: the MoE combine, out_proj) and the up tasks run on
# exactly those CTAs. The gate tile publishes rstd [T][4] in the injp slice
# MIX_RSTD_SLICE, past the branch split's 4 slices.
MIX_BRANCH_KSPLIT = (
    HC  # a K slice is one branch's HIDDEN inputs: rstd per (row, branch)
)
assert HC_DIM // MIX_BRANCH_KSPLIT == HIDDEN
MIX_BRANCH_DOWN_TASKS = MIX_DOWN_RG * MIX_BRANCH_KSPLIT  # 84
assert OUT_RG == DN_RG
MIX_SHIFT = (BLOCKS - DN_RG - MIX_BRANCH_DOWN_TASKS) % BLOCKS  # 12
MIX_RSTD_SLICE = MIX_KSPLIT - 1
assert MIX_BRANCH_KSPLIT <= MIX_RSTD_SLICE


def mix_down_tasks(branch):
    """Down tasks of a mix (branch: the branch-aligned K split)."""
    return MIX_BRANCH_DOWN_TASKS if branch else MIX_DOWN_TASKS


def mix_shift(branch):
    """Placement shift of a mix's down tasks past its base."""
    return MIX_SHIFT if branch else 0


def op_base(T, kind="gdn"):
    """out_proj base: past the GDN core's CTAs [0, C_TASKS) (192) for T > 4 (at
    T = 4, CTA 0 measured faster); a QSA layer's o_proj: past its merge."""
    if kind == "att":
        return (T * QSA_HQ) % BLOCKS
    return GDN_HV * core_split(T) if T > 4 else 0


def mixm_base(T, kind="gdn"):
    """mix-m down base: past out_proj."""
    return (op_base(T, kind) + OUT_RG) % 256


def router_base(T, branch, kind="gdn"):
    """Router base: past the mix-m up tasks (branch: the branch-aligned K split's
    shifted down tasks)."""
    down = mix_shift(branch) + mix_down_tasks(branch)
    return (mixm_base(T, kind) + down + MIX_UP_TASKS) % 256


# QSA (full attention) layer run in the launch (``att``)
QSA_HQ, QSA_HKV, QSA_D = 16, 2, 256  # q heads, KV heads, head dim
QSA_GROUP = QSA_HQ // QSA_HKV  # 8 q heads a KV head
QSA_ROT = 64  # rotary dims (partial RoPE, interleaved MRoPE sections 11 / 11 / 10)
IDX_HQ, IDX_D = 4, 128  # index q heads, index head dim
# the projection: [q | gate per head (16 x 512) | k (2 x 256) | v (2 x 256) | index q
# (4 x 128) + index k (128)] (vLLM's qkv_proj then indexer.index_qk_proj), bf16
QP_ROWS = QSA_HQ * 2 * QSA_D + 2 * QSA_HKV * QSA_D + (IDX_HQ + 1) * IDX_D  # 9856
QP_RG = QP_ROWS // 16  # 616
QP_K_OFF = QSA_HQ * 2 * QSA_D
QP_V_OFF = QP_K_OFF + QSA_HKV * QSA_D
QP_IDX_OFF = QP_V_OFF + QSA_HKV * QSA_D
QSA_OUT_K = QSA_HQ * QSA_D  # 4096: o_proj's K, the same width as out_proj's
assert QSA_OUT_K == GDN_HV * GDN_DV
# top-512 selection: an exact top-512 per segment (16 blocks a thread), then a merge
SEG_BLOCKS = 8192
NSEG_MAX = 9
MAX_BLOCKS = SEG_BLOCKS * NSEG_MAX  # 73728 compressed blocks
MAX_CTX = MAX_BLOCKS * 4  # 294912 tokens
NSEG_LIMIT = 32  # the widest build: 1048576 tokens
MAX_CTX_LIMIT = SEG_BLOCKS * NSEG_LIMIT * 4


def nseg_for(max_model_len: int) -> int:
    """Index segments a build covers for contexts of max_model_len (>= NSEG_MAX)."""
    return max(NSEG_MAX, -(-max_model_len // (SEG_BLOCKS * 4)))


ATT_CHUNK = 64  # tokens per attention split
ATT_CHUNKS = 2048 // ATT_CHUNK + 1  # 32 block chunks + 1 tail chunk
ATT_TASKS = ATT_CHUNKS  # per token; one task covers both kv heads
ATT_BLK_TASKS = (
    ATT_CHUNKS - 1
)  # the block chunks (stage qsa_attn), the tail in qsa_tail
PART_STRIDE = QSA_HQ * QSA_D + 2 * QSA_HQ  # per task: o[16][256], m[16], l[16]
MERGE_TASKS = QSA_HQ  # one per (token, head)
PREP_Q_TASKS = QSA_HQ  # CTAs [0, 16): one attention q head each (all tokens)
PREP_K_CTA = QSA_HQ  # CTAs 16, 17: k head (norm + rope) + v -> KV cache
# CTAs [18, 18 + R): index q + index-key ring / compression of request r
PREP_IDX_CTA0 = PREP_K_CTA + QSA_HKV
# QSA prep tasks start at CTA PREP_BASE (past the CTAs [0, 104) with a 3rd qsa_proj
# tile: 616 = 2 x 256 + 104), the index scores right after them
PREP_BASE = QP_RG % BLOCKS
SCORES_BASE = PREP_BASE + PREP_IDX_CTA0 + MAX_R
SEL_STRIDE = 1026  # pairs per token: (block, loc) as 2 pairs each, count at pair 1024
RING = 8  # vLLM's raw index-key ring rows a request (4 + 3 speculative, whole groups)


def sel2_cta0(T):
    """CTAs [256 - T, 256): merge of the segment top-512s of row t (long contexts)."""
    return BLOCKS - T


def _tail_ctas(base, T):
    return {(base + t) % BLOCKS for t in range(T)}


def scores_ctas(R):
    """CTAs of the index scores at an ~8k context: 2048 + 1 compressed blocks -> 129
    tiles of 16 per request, 8 tiles per CTA. Longer contexts use more CTAs and can
    reach the tail's; that costs only the tail, which runs after the scores."""
    return (R * (2048 // 16 + 1) + 7) // 8


def tail_base(R, T):
    """QSA attention tail chunk of row t on CTA tail_base + t: past the index scores'
    CTAs, or, if that reaches the select CTAs, just below the prep CTAs. Placement
    only: the tail polls prep outputs alone, so any CTA range is deadlock-free."""
    base = (SCORES_BASE + scores_ctas(R)) % BLOCKS
    if _tail_ctas(base, T) & set(range(sel2_cta0(T), BLOCKS)):
        base = PREP_BASE - T
    return base


def cnew_slots(L):
    """Compressed blocks completed inside one request's L verify tokens."""
    return L // 4 + 2


# PLE (Qwen4-35B-A3B: ple_embed_dim 2048 = 16 n-gram heads of 128; kv_proj -> key
# [HC_DIM] and value [HIDDEN]; short conv kernel 4, dilation ngram_size = 3)
PLE_DIM = 2048
NGRAM_HEADS, NGRAM_DIM, NGRAM_CTX = 16, 128, 2
HEADS_PER_NGRAM = 8
NGRAM_META_WORDS = 4 + 2 * NGRAM_HEADS  # int64: multipliers 3, eos, sizes, offsets
PLE_ROWS = HC_DIM + HIDDEN  # 10240
PLE_RG = PLE_ROWS // 16  # 640 row groups
PLE_CH = HC_DIM // BLOCKS  # short-conv channels a CTA (32)
PLE_PARTS = HIDDEN // PLE_CH  # sum-of-squares partials a (row, branch) (64)
PLE_KS, PLE_DIL = 4, 3
PLE_STATE_LEN = (PLE_KS - 1) * PLE_DIL  # 9
assert PLE_DIM == HIDDEN and NGRAM_HEADS * NGRAM_DIM == PLE_DIM


# per-layer pointer table slots
P_HCA_NORM, P_HCA_DOWN, P_HCA_UP, P_HCA_INJ = 0, 1, 2, 3
P_IP, P_CONV_W, P_NEG_A, P_DT_BIAS, P_NORM_W, P_OUT = 4, 5, 6, 7, 8, 9
P_CONV_STATE, P_SSM_STATE = 10, 11
P_HCM_NORM, P_HCM_DOWN, P_HCM_UP, P_HCM_INJ = 12, 13, 14, 15
P_ROUTER, P_GU, P_GU_S, P_DN, P_DN_S = 16, 17, 18, 19, 20
# GDN: vLLM's spec state indices of the layer's KV cache group (int32 [R, sidx_row]):
# the hybrid KV cache gives every group of GDN layers its own state slots
P_SIDX = 30
N_PTR = 64
# the shared expert: bf16 w13 [2 * MOE_INTER, HIDDEN] (gate, then up rows) and w2
# [HIDDEN, MOE_INTER], packed (packing.pack_bf16)
P_SH_GU, P_SH_DN = 38, 39
# an ``att`` (QSA) layer: the packed bf16 projection [QP_ROWS, HIDDEN], o_proj at P_OUT,
# the bf16 Gemma norm weights of q / k [256] and of the index q / k [128]; vLLM's main
# KV cache (fp8 [pages][page tokens][2 KV heads][K 256 | V 256]) and its page stride
# in bytes, the raw index-key ring (bf16 [blocks][8][raw row], the RoPE positions as 3
# int64 at bf16 element 128) and its block stride in bytes, the compressed index
# keys (fp8 [pages][page rows][128]) and their page stride in bytes; the step's block
# tables (int32 [batch][width]) with their row strides (elements) of the main KV,
# compressed keys and raw ring (column 0), and the per-token slot mappings (int64
# [T], -1: no store) of the main KV, the ring and the compressed keys
P_QP, P_QNORM, P_KNORM, P_IQNORM, P_IKNORM = 40, 41, 42, 43, 44
P_KV, P_KV_STRIDE, P_RAW, P_RAW_STRIDE, P_COMP, P_COMP_STRIDE = 45, 46, 47, 48, 49, 50
P_BT, P_BT_STRIDE, P_CBT, P_CBT_STRIDE, P_RBT, P_RBT_STRIDE = 51, 52, 53, 54, 55, 56
P_SLOT, P_RSLOT, P_CSLOT = 57, 58, 59
# a PLE layer's row (the GDN layer it precedes) also holds its PLE block: the packed
# bf16 kv_proj [key 8192 ; value 2048] x 2048, the bf16 norm_key / norm_query /
# norm_conv weights [8192], the bf16 short-conv weights [8192][4], vLLM's short-conv
# state (bf16 [blocks][9 + L - 1][8192]) and its block stride in bytes, the step's
# spec state indices (int32, column 0, their row stride in elements) and
# num_accepted_tokens (int32 [batch])
P_PLE_KV, P_PLE_NK, P_PLE_NQ, P_PLE_NC, P_PLE_CW = 21, 22, 23, 24, 25
P_PLE_STATE, P_PLE_STATE_STRIDE = 27, 28
P_PLE_SLOTS, P_PLE_SLOT_STRIDE, P_PLE_NACC = 29, 31, 32
# global row (index n_layers of the table)
G_HIN_SSQ, G_HOUT_SSQ = 11, 12  # f32 [T, 4, NPART] sum-of-squares of h_in / h_out
# vLLM's accepted tokens a request (int32 [R]; the state indices are per layer: P_SIDX)
G_NACC = 26
# ``att`` launches: the RoPE positions (int64 [3][>= T], the axis stride in elements),
# the requests' sequence lengths (int32 [batch]), vLLM's bf16 RoPE table [pos][64]
G_POS, G_POS_STRIDE, G_SEQ, G_COS = 0, 1, 2, 3
G_FIN_OUT = 4  # the final mixer's output x [T, HIDDEN] bf16 (final_mix launches)
# PLE prelude launches: the step's token ids (int32 [T]), the requests' n-gram context
# (int32 [batch][NGRAM_CTX]), the n-gram hash table (int64 [NGRAM_META_WORDS]),
# vLLM's bf16 n-gram embedding table [rows][NGRAM_DIM] and the rows the prelude
# gathers (bf16 [T][PLE_DIM], read by the next launch's PLE block)
G_INPUT_IDS, G_NGRAM_CTX, G_NGRAM_META, G_NGRAM_W, G_PLE_EMB = 5, 6, 7, 8, 9
# MTP draft launches: the hidden streams the draft step reads (bf16 [T][HC_DIM]),
# the token embedding (bf16 [vocab][HIDDEN]), the packed bf16 fc_embedding and
# fc_hidden, and the bf16 Gemma norm weights of the embedding and of the streams
G_MTP_HIN, G_EMBED_W, G_MTP_FE, G_MTP_FH, G_MTP_NE, G_MTP_NH = 10, 13, 14, 15, 16, 17
CONV_K = GDN_CONV_K
LAUNCH_SLOTS = 64  # tag = step * LAUNCH_SLOTS + launch_id + 1


def scratch_layout(
    n_layers: int, T: int, R: int = 1, kinds=(), front: str = "", nseg: int = NSEG_MAX
):
    """Byte offsets of every tagged-pair mailbox, one region per (layer, stage), and
    the total size. T = rows, R = requests; kinds: the launch's layer kinds (the
    `att` layers' attention regions); front: what runs before layer 0 (`ple`:
    its PLE block, `mtp`: the MTP draft's input fusion); nseg: the `att` layers'
    index-key segments."""
    regions = {}
    off = 0

    def add(name, pairs):
        nonlocal off
        regions[name] = off
        off += padded(pairs * 8, 256)

    if front == "ple":
        add("L0.ple_kv", T * PLE_ROWS // 2)  # bf16 pairs [T][key | value]
        add("L0.ple_h", T * HC_DIM // 2)  # bf16 pairs: the streams after the block
        add("L0.ple_ssq", T * 4 * PLE_PARTS)
    elif front == "mtp":
        add("L0.mtp_h", T * HC_DIM // 2)  # bf16 pairs: the fused draft streams
        add("L0.mtp_ssq", T * 4 * NPART)
    for layer in range(n_layers):
        p = f"L{layer}."
        if layer < len(kinds) and kinds[layer] == "att":
            add(p + "qp", T * QP_ROWS // 2)
            add(p + "q", T * QSA_HQ * QSA_D // 2)
            add(p + "kvnew", T * 2 * QSA_HKV * QSA_D // 2)
            add(p + "qi", T * IDX_HQ * IDX_D // 2)
            add(p + "cnew", R * cnew_slots(T // R) * IDX_D // 2)  # [R][CN][64]
            add(p + "ilog", T * SEG_BLOCKS * nseg)
            add(p + "sel", T * SEL_STRIDE)
            # per (token, segment): key bits of the segment's top-512
            add(p + "cand_k", T * nseg * 512)
            add(p + "cand_bl", T * nseg * 512 * 2)  # (block, KV slot)
            add(p + "part", T * ATT_TASKS * PART_STRIDE)
        add(p + "og", T * GDN_HV * GDN_DV // 2)
        for hc in ("a", "m"):
            add(p + hc + ".mixd", MIX_KSPLIT * T * HC_LOWRANK)
            add(p + hc + ".mixx", T * HIDDEN // 2)  # bf16 pairs
            add(p + hc + ".injp", MIX_KSPLIT * T * 4)
        add(p + "ip", T * IP_ROWS // 2)  # bf16 pairs
        # per (token, head, split) sum of squares of the GDN output
        add(p + "ssq", T * GDN_HV * MAX_CORE_SPLIT)
        add(p + "h1", T * HC_DIM // 2)  # bf16 pairs
        add(p + "h1ssq", T * 4 * NPART)
        add(p + "logit", T * ROUTER_ROWS)  # f32
        # (row, expert) pairs p = t * 11 + rank: bf16 h = silu(g) * u [p][640], and
        # under gu_kphases 2 the f32 K-half-0 gate/up partials [p][1280]
        add(p + "mid", MOE_PAIR * T * MOE_INTER // 2)
        # bf16 gate/up tasks run in GU_KQ K parts: parts 1.. publish f32 gate/up
        # partials [part - 1][pair][2 * 512], part 0 sums them
        add(p + "gupart", (GU_KQ - 1) * MOE_PAIR * T * 2 * MOE_INTER)
        # f32 [group][T][HIDDEN]; + 1: the shared expert's own group (MXFP4 routed experts)
        add(p + "dpart", (max_groups(T, dn_sg(T)) + 1) * T * HIDDEN)
        add(p + "h2", T * HC_DIM // 2)  # bf16 pairs
        add(p + "h2ssq", T * 4 * NPART)
    return regions, off


def _check_tail_base():
    # placement only: past 8 requests the index scores' CTAs wrap the grid
    for R in range(1, 9):
        for L in range(1, MAX_T // R + 1):
            T = R * L
            tail = _tail_ctas(tail_base(R, T), T)
            prep = {(PREP_BASE + k) % BLOCKS for k in range(PREP_IDX_CTA0 + R)}
            scores = {(SCORES_BASE + k) % BLOCKS for k in range(scores_ctas(R))}
            sel = set(range(sel2_cta0(T), BLOCKS))
            assert not tail & (prep | scores | sel), (R, L)


_check_tail_base()
