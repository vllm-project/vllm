# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Copyright (c) 2025 FlyDSL Project Contributors
# Adapted from ROCm/aiter#6173 at 56d6390def (Apache-2.0):
# aiter/ops/flydsl/kernels/glm5_mono/glm/kernel.py

"""GLM-5 indexed decode MonoKernel: one persistent launch per TP rank.

One launch of `grid = 256 CTAs x 512 threads` (one CTA per MI355X CU) runs the
whole decoder-layer body for this rank's TP shard.  The indexed path adds the
selection refresh to the same resident grid instead of consuming externally
prepared sparse indices::

    input RMSNorm -> q_a / kv_a projection -> q_a RMSNorm -> q_b (+RoPE)
      -> KV RMSNorm / k_pe RoPE -> KV/PE cache publish
      -> index K/Q/W projection -> index K norm/RoPE/Hadamard/cache
      -> index score -> exact radix top-2048
      -> absorbed q (W_UK) -> sparse MLA split softmax -> merge -> W_UV -> W_o
      -> attention TP peer reduce + residual                      (sym_attn)
      -> post-attention RMSNorm -> router sigmoid + activation FP8 quant
      -> top-8 -> 1 shared + 8 routed expert up/gate/SiLU
      -> mid FP8 quant -> expert down + route weighting
      -> MoE TP peer reduce + residual -> x_out                   (sym_ffn)

Scheduling: every stage is a list of tasks; task `t` of a stage runs on CTA
`(stage_base + t) % 256` and every CTA walks the stages in order.  There is
no grid-wide barrier: dependencies only point to earlier stages and all CTAs
are co-resident, so every spin wait makes progress.

Mailboxes are *tagged pairs*: every 32-bit value a task hands to another CTA
(or GPU) is stored next to this launch's epoch tag, `(value, tag)`, with
device- (`sc1`) or system-coherent (`sc0 sc1`) 8 / 16-byte stores.  A
consumer polls the payload itself until the tags match, so a hand-off costs
one memory round trip: no store drain, no separate flag, no second load.

GEMVs run on the matrix cores: weights are host-packed (`pack_fp8` /
`pack_bf16`) or, with `fp8_shuffled`, read in place in AITER's (16, 16)
layout, so one wave loads 16 rows x 64 k as one contiguous 1 KB, FP8 is
widened exactly to bf16 and fed to `mfma_f32_16x16x32_bf16` with the samples
as the N dimension.  Each 64-k chunk's partial is scaled by its f32 block
scale (times any activation scale / route weight) into the accumulator, so the
math is exact block-scaled FP8 on bf16 activations.  Weight loads that do not
depend on upstream results are issued before the task waits for its inputs.

Cross-GPU: each rank pushes its partial rows as tagged pairs into every peer's
symmetric buffer and polls its own; every rank sums the TP partials in rank
order, so all ranks produce bit-identical hidden states (and routing).
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from aiter.ops.flydsl.kernels import buffer_ops as bo
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm
from flydsl.expr import const_expr, gpu, range_constexpr
from flydsl.expr.typing import Int32, Int64, T, as_ir_value

from vllm.models.deepseek_v4.amd.mono.common.ops import CM_DEV, CM_SYS
from vllm.models.deepseek_v4.amd.mono.common.ops import fresh as _fresh
from vllm.models.deepseek_v4.amd.mono.common.ops import rsrc as _rsrc
from vllm.models.deepseek_v4.amd.mono.common.ops import uniform as _uniform
from vllm.models.deepseek_v4.amd.mono.common.ops import xred as _xred
from vllm.models.deepseek_v4.amd.mono.common.plan import BLOCKS, THREADS, WAVES
from vllm.models.deepseek_v4.amd.mono.common.sync import POLL_MAX
from vllm.models.glm_loop.amd.specialized_decode.mono.common import guard
from vllm.models.glm_loop.amd.specialized_decode.mono.common.epoch import spin_until
from vllm.models.glm_loop.amd.specialized_decode.mono.common.plan import (
    kernel_sources,
    key_tuple,
)

from .config import (
    HIDDEN,
    INTER,
    KV_LORA,
    MOE_SLOTS,
    NOPE_DIM,
    PE_DIM,
    TOP_K,
    V_DIM,
)
from .front import stage_qkv_a
from .index import (
    stage_index_key,
    stage_index_q,
    stage_index_scores,
    stage_index_select,
)
from .layout import (
    INDEX_CAND_STAGE_CAP,
    INDEX_DIM,
    INDEX_KEYS_PER_TASK,
    INDEX_Q_ROWS,
    INDEX_SEL_ITEMS,
    INDEX_SEL_SLICES,
    INDEX_TILE,
    N_ROUTER,
    Q_B_TILE,
    ROW_TILE,
    UG_TILE,
    UK_TILE,
    UV_TILE,
    XQ_BLOCKS,
    down_x_words,
    layout,
    paged_select_lds,
    sparse_keys_per_task,
    stage_bases,
)
from .merge_out import stage_o, stage_uv
from .norm_cache import score_plan, stage_cache, stage_q_norm
from .query import stage_q_b, stage_uk
from .split import split_plan, stage_split, stage_split_early
from .tiles import LAYER_SLOTS
from .units import kernel_units

SOURCES = kernel_sources(__name__)
# GLM-5.4 at TP8: local attention heads, ranks, sparse top-k and longest indexed row
LOCAL_HEADS, TP_SIZE, SPARSE_TOPK, INDEX_MAX_SEQ = 8, 8, 2048, 1 << 20


def build_glm5_monokernel(
    S: int,
    launches_per_step: int,
    with_indexer: bool = False,
    window: int = 0,
    kv_block_stride: int = 0,
    index_block_stride: int = 0,
    prefix_block_stride: int = 0,
):
    """Return the `@flyc.jit` launcher of one rank's attention half of a GLM-5.4
    decoder layer at TP8, for `S` rows (4, 8 or 12), as one launch.

    It runs from the input RMSNorm to o_proj and leaves this rank's unreduced
    output in `x_out`. `launches_per_step`: the launches of this build in a step,
    which tag their hand-offs.

    Layouts (vLLM's GLM-5.4 MXFP8 checkpoint and FP8 caches):
      q_a | kv_a, q_b, the indexer's wq_b and kv_b (W_UV: its value rows) are
        row-major E4M3 [N, K] with E8M0 [N, K / 32], o_proj the same scales on
        AITER's (16, 16) values; W_UK is packed bf16.
      kv_block_stride / index_block_stride: bytes between a layer's 64-token pages
        in the block-outermost caches.
      rope_cos / rope_sin are fp32 rows of 64 values a launch row (the first 32
        read), not tables indexed by position.

    `with_indexer`: the layer computes its own top-k. The index keys are in vLLM's
    paged FP8 cache: per 64-token block, 16-token x 16-byte tiles of E4M3 values
    followed by one power-of-two f32 scale per token. `req_ids` picks each row's
    `block_table` row (rows `bt_stride` entries apart; the rows of one verify
    request may share it), keys cover positions `0 .. positions[s]`, a key that a
    row of this launch writes is scored from that row's `index_k8` pairs, and the
    top-k is published as cache slots to `out_indices` at the row's
    `sparse_kv_indptr` offset. Without it the layer reads the top-k in `indices`.

    `window`: a row attends to two KV banks in one softmax: its `topk` keys of
    `indices` in the cache at `pe_cache` (pages `prefix_block_stride` bytes apart),
    which this launch does not write, and up to `window` keys in `kv_cache`, where
    its own rows go. `out_indices` holds `window` slots and their count a row.
    """
    keyed = key_tuple(locals(), SOURCES)
    heads, npes, topk = LOCAL_HEADS, TP_SIZE, SPARSE_TOPK
    index_max_seq = INDEX_MAX_SEQ if with_indexer else 0
    attention_k_chunks_per_unit = 2
    SPLIT_KEYS = sparse_keys_per_task(S, heads)
    assert S in (4, 8, 12) and topk % SPLIT_KEYS == 0
    assert 1 <= launches_per_step <= LAYER_SLOTS
    assert not with_indexer or index_max_seq % INDEX_KEYS_PER_TASK == 0
    assert not kv_block_stride or kv_block_stride % 576 == 0
    assert not index_block_stride or with_indexer
    assert not window or (
        not with_indexer
        and window % SPLIT_KEYS == 0
        and kv_block_stride
        and prefix_block_stride % 576 == 0
        and prefix_block_stride > 0
    )
    keys_per_row = topk + window
    # the kernel's Int64 arguments in signature order: argument i is the 8 bytes at
    # 8 * i of the kernarg segment
    KERNARG_I64 = [
        "h_in",
        "x_out",
        "cur_pos",
        "positions",
        "slot_mapping",
        "sparse_kv_indptr",
        "kv_cache",
        "pe_cache",
        "indices",
        "rope_cos",
        "rope_sin",
        "g_in",
        "g_q",
        "g_kv",
        "g_post",
        "w_qkv_a",
        "s_qkv_a",
        "w_q_b",
        "s_q_b",
        "w_uk",
        "s_uk",
        "w_uv",
        "s_uv",
        "w_o",
        "s_o",
        "w_r",
        "bias",
        "w_ug",
        "s_ug",
        "w_dn",
        "s_dn",
        "scratch",
        "sym",
        "peers",
        "timeline_buf",
        "step",
        "block_table",
        "req_ids",
        "out_indices",
    ]
    H = heads
    W = npes
    expert_inter = INTER
    G = BLOCKS
    SC, SY = layout(
        S,
        H,
        W,
        keys_per_row,
        with_indexer,
        index_max_seq,
        inter=expert_inter,
    )
    # split tiles a row and head group: the top-k's, then the window's
    N_SPLIT = keys_per_row // SPLIT_KEYS
    N_PREFIX = topk // SPLIT_KEYS
    QB_ROWS = H * (NOPE_DIM + PE_DIM)
    N_QB = QB_ROWS // Q_B_TILE
    # q_b tiles: half the grid (TP8), the grid (TP4) or two rounds of it (TP2)
    assert not with_indexer or (
        INDEX_Q_ROWS // INDEX_TILE == G and N_QB in (G // 2, G, 2 * G)
    )
    QB_PER_HEAD = (NOPE_DIM + PE_DIM) // Q_B_TILE
    N_UK = H * KV_LORA // UK_TILE
    UK_PER_HEAD = KV_LORA // UK_TILE
    N_UV = H * V_DIM // UV_TILE
    O_K = H * V_DIM
    QK_DIM = KV_LORA + PE_DIM
    # split LDS: bf16 q of all heads, then the KV latent / k_pe tiles (bf16 pairs); row
    # strides are padded by 4 words so the MFMA operand rows spread over the banks
    QS = QK_DIM // 2 + 4
    KS = KV_LORA // 2 + 4
    PS = PE_DIM // 2 + 4
    # above 8 rows this launch's new rows (NEW_ROW_WORDS each) outgrow the q region
    KT_OFF = max(H * QS, S * (QK_DIM // 2) if S > 8 else 0)
    PT_OFF = KT_OFF + SPLIT_KEYS * KS
    # The input projection stages up to eight samples' normalized activations in LDS
    # (96 KiB at S=8, inside the arena the split tiles already need) and runs its
    # MFMAs once for all of them; the RMSNorm takes NORM_ROWS samples at a time to
    # bound its registers.  Later stages either consume a smaller tensor or use the
    # FP8 representation and therefore fit all samples at once.
    SAMPLE_TILE = min(S, 8)
    NORM_ROWS = 4
    RED_WORDS = WAVES * 64 * 4
    LDS_KEYS = max(
        (288 if with_indexer else 264) if with_indexer else 0,
        SPLIT_KEYS,
        S * MOE_SLOTS,
    )

    # one phase-overlaid LDS arena, not the sum of every stage's needs.
    # The largest X users are the four-sample input projection, all-sample MoE FP8
    # activations, and sparse attention.  Metadata, reductions, and outputs live
    # after that common X region because they are simultaneously live in GEMVs.
    SPLIT_X_WORDS = PT_OFF + SPLIT_KEYS * PS
    X_WORDS = max(
        SAMPLE_TILE * HIDDEN // 2,
        S * HIDDEN // 4,
        SPLIT_X_WORDS,
        # the paged top-k selection's keys, bins and list (with 32 heads a rank the
        # attention's tiles no longer cover it)
        paged_select_lds(index_max_seq, 64, THREADS)[3] + topk if with_indexer else 0,
        down_x_words(S, expert_inter),
    )
    # Expert jobs (S > 1, X region words): down's FP8 mid, then its products a
    # (row group, row, unit); up/gate writes its expert groups past both and its
    # activations: [0] the group count, [1 + g] group g's expert, then each
    # (group, row)'s slot of it (-1: the row does not use it).
    MOE_GROUPS = S * TOP_K + 1
    # LDS words of a row's FP8 activation, a (row, slot)'s FP8 mid, a (row group,
    # row)'s down products; above 4 rows, where MFMA columns read different rows,
    # 4 words longer than their data, so those rows sit in different banks
    XQ_STRIDE = HIDDEN // 4 + (4 if S > 4 else 0)
    MID_STRIDE = expert_inter // 4 + 4
    DN_KU = expert_inter // 128  # down's 128-k units a (row, slot)
    DN_PROD_STRIDE = MOE_SLOTS * DN_KU * 16 + 4
    DN_PROD_OFF = S * MOE_SLOTS * MID_STRIDE
    DN_PROD_WORDS = 2 * S * DN_PROD_STRIDE
    JOB_OFF = max(S * XQ_STRIDE, DN_PROD_OFF + DN_PROD_WORDS)
    JOB_SLOT_OFF = JOB_OFF + 1 + MOE_GROUPS
    assert JOB_SLOT_OFF + MOE_GROUPS * S <= X_WORDS
    # Paged top-k: a 4096-bin histogram, then (key, position) candidates of
    # the threshold bin, both in the X region of the selecting CTA.
    SEL_ITEMS = INDEX_SEL_ITEMS
    SEL_CHUNK = THREADS * SEL_ITEMS
    SEL_BINS = 4096
    SEL_CAP = (X_WORDS - SEL_BINS) // 2
    assert not with_indexer or SEL_CAP >= 2048
    # a row selects on up to SEL_SLICES CTAs, whole rows a round of the grid
    SEL_SLICES = INDEX_SEL_SLICES
    assert not with_indexer or (SEL_CAP <= INDEX_CAND_STAGE_CAP and G % SEL_SLICES == 0)
    # At 4 rows with one up/gate task round (TP8) a CTA's up/gate jobs are one row's
    # and its first job goes out after that row's first picks (not in the NextN
    # indexer launch: there its first job's weights next to the rest of the rounds
    # add VGPR spills). Its routing scratch sits at the X region's end, past the
    # rows' FP8 activations: a routing wave's picks and a word a lane, then the
    # wave's round state (10 words a lane).
    EARLY_ISSUE = S == 4 and expert_inter == G and S * N_ROUTER < G
    ROUTE_WORDS = TOP_K + 64
    STASH_WORDS = 10 * 64
    ROUTE_OFF = X_WORDS - (WAVES * ROUTE_WORDS + S * STASH_WORDS if EARLY_ISSUE else 0)
    assert ROUTE_OFF >= S * HIDDEN // 4
    MISC_OFF = X_WORDS
    MISC_WORDS = max(
        8 + S * (XQ_BLOCKS),
        S * MOE_SLOTS * (expert_inter // (128)),
        N_SPLIT + 2 + (0),
    )
    KEYS_OFF = MISC_OFF + MISC_WORDS
    DNW_OFF = KEYS_OFF + LDS_KEYS
    RED_OFF = DNW_OFF + S * MOE_SLOTS
    OUT_OFF = RED_OFF + RED_WORDS
    # UK writes its 128-row result straight from the reduction tile to q_lat;
    # all remaining stages need at most these compact output tiles.
    OUT_WORDS = max(S * ROW_TILE, S * 2 * UG_TILE, UV_TILE)
    # with the indexer the launch's new rows are staged from RED_OFF on
    if with_indexer and S > 8:
        OUT_WORDS = max(OUT_WORDS, S * (QK_DIM // 2) - RED_WORDS + 4)
    WORK_WORDS = OUT_OFF + OUT_WORDS
    # Above 4 rows, with the paged indexer, the scoring layout (written once a CTA's
    # front tile is done, read at the scoring stage) sits ahead of the arena: the row
    # groups scored together and their requests' first rows, then each row's index
    # bound and page-table row. Up to 4 rows the scoring stage computes it from its own
    # loads (the build's registers come out worse with it ahead)
    PLANNED = with_indexer and S > 4
    PLAN_WORDS = (5 + 2 * S + 3) // 4 * 4 if PLANNED else 0
    assert WORK_WORDS + PLAN_WORDS <= 32768, (
        "keep static LDS below the MI355X per-workgroup budget"
    )

    base = stage_bases(
        S,
        H,
        keys_per_row,
        with_indexer,
        index_max_seq,
        inter=expert_inter,
    )

    # the build's names, which the stage functions read with the kernel's own
    _build = dict(locals())

    def _ctx(kernel_locals):
        return {**_build, **kernel_locals}

    @fx.struct
    class Smem:
        work: fx.Array[fx.Float32, PLAN_WORDS + WORK_WORDS, 16]

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def glm5_monokernel(
        h_in: Int64,
        x_out: Int64,
        cur_pos: Int64,
        positions: Int64,
        slot_mapping: Int64,
        sparse_kv_indptr: Int64,
        kv_cache: Int64,
        pe_cache: Int64,
        indices: Int64,
        rope_cos: Int64,
        rope_sin: Int64,
        g_in: Int64,
        g_q: Int64,
        g_kv: Int64,
        g_post: Int64,
        w_qkv_a: Int64,
        s_qkv_a: Int64,
        w_q_b: Int64,
        s_q_b: Int64,
        w_uk: Int64,
        s_uk: Int64,
        w_uv: Int64,
        s_uv: Int64,
        w_o: Int64,
        s_o: Int64,
        w_r: Int64,
        bias: Int64,
        w_ug: Int64,
        s_ug: Int64,
        w_dn: Int64,
        s_dn: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        timeline_buf: Int64,
        step: Int64,
        block_table: Int64,
        req_ids: Int64,
        out_indices: Int64,
        rank: Int32,
        layer: Int32,
        bt_stride: Int32,
    ):
        _ = keyed
        # every wait of this launch runs under the guard (deadline, error words);
        # the scope is entered by hand so the traced body keeps its indentation
        guarded = guard.scope(
            guard.Guard(
                step,
                own=sym,
                peers=peers,
                rank=rank,
                npes=W,
                flags_offset=SY["flags"],
                fault_site=None,
                fault_after=0,
                stop=True,
            )
        )
        guarded.__enter__()
        tid = fx.thread_idx.x
        bid = fx.block_idx.x
        lane = tid % 64
        wave = tid // 64
        allocator = fx.SharedAllocator()
        lds = allocator.allocate(Smem).peek()
        xs = lds.work.ptr + PLAN_WORDS if const_expr(PLAN_WORDS) else lds.work.ptr
        plan = fx.recast_iter(fx.Int32, lds.work.ptr)
        misc = xs + MISC_OFF
        keys = fx.recast_iter(fx.Int32, xs + KEYS_OFF)
        red = xs + RED_OFF
        outs = xs + OUT_OFF
        pl = xs  # score Q is dead before split probabilities are written
        attn_keys = keys
        ktile = xs + KT_OFF  # f32-typed views holding raw bf16 pairs
        petile = xs + PT_OFF
        v4f = fx.Vector.make_type(4, fx.Float32)

        r_h = _rsrc(h_in)
        # this launch's epoch: every mailbox tag must equal it.  ``step`` is a
        # device counter bumped once per decode step (graph friendly); ``layer``
        # makes it unique per layer within the step.
        step_value = _uniform(bo.buffer_load(_rsrc(step), 0, vec_width=1, dtype=T.i32))
        tag = step_value * launches_per_step + layer + 1
        # The wave's peer address (unused here, as the attention half reduces nothing
        # across ranks); its uniform reads stay so the code object matches the
        # measured build.
        pv = fx.Vector(
            bo.buffer_load(
                _rsrc(peers), fx.min(wave, W - 1) * 2, vec_width=2, dtype=T.i32
            )
        )
        _ = (fx.Int64(_uniform(pv[1])) << 32) | fx.Int64(fx.Uint32(_uniform(pv[0])))

        # ------------------------------------------------------------ helpers
        def ld_f32(r, i):
            return fx.Float32(bo.buffer_load(r, i, vec_width=1, dtype=T.f32))

        def sld_f32(addr):
            """The f32 at a wave-uniform byte address, as a scalar load issued here
            (volatile: not sunk to its use)."""
            ptr = llvm.IntToPtrOp(
                ir.Type.parse("!llvm.ptr<4>"), as_ir_value(fx.Int64(addr))
            ).result
            return fx.Float32(
                llvm.LoadOp(T.f32, ptr, alignment=4, volatile_=True).result
            )

        def sld_i32(addr):
            """The i32 at a wave-uniform byte address, as a scalar load issued here."""
            return sld_f32(addr).bitcast(fx.Int32)

        def ld_bf16(r, i):
            return fx.Float32(
                fx.BFloat16(bo.buffer_load(r, i, vec_width=1, dtype=T.bf16))
            )

        def row_index_bounds(s):
            begin = fx.Int32(
                bo.buffer_load(_rsrc(sparse_kv_indptr), s, vec_width=1, dtype=T.i32)
            )
            end = fx.Int32(
                bo.buffer_load(_rsrc(sparse_kv_indptr), s + 1, vec_width=1, dtype=T.i32)
            )
            return begin, end

        def row_active(s):
            begin, end = row_index_bounds(s)
            return end > begin

        def row_position(s):
            position = fx.Int32(
                bo.buffer_load(_rsrc(positions), s * 2, vec_width=1, dtype=T.i32)
            )
            present = row_active(s) | (row_slot(s) >= 0)
            return present.select(position, fx.Int32(0))

        def row_slot(s):
            return fx.Int32(
                bo.buffer_load(_rsrc(slot_mapping), s * 2, vec_width=1, dtype=T.i32)
            )

        def row_writes_cache(s):
            return row_slot(s) >= 0

        def ld_rope(base, s, i):
            """RoPE factor i of row s."""
            return ld_f32(_rsrc(base), fx.Int32(s) * PE_DIM + i)

        def index_bound(s):
            return row_writes_cache(s).select(row_position(s) + 1, fx.Int32(0))

        def index_request(s):
            return fx.Int32(bo.buffer_load(_rsrc(req_ids), s, vec_width=1, dtype=T.i32))

        def index_block(req, key):
            return fx.Int32(
                bo.buffer_load(
                    _rsrc(block_table),
                    req * bt_stride + key // 64,
                    vec_width=1,
                    dtype=T.i32,
                )
            )

        def page_rsrc(base, block, stride, mk=None):
            """The page of wave-uniform `block` in a cache whose pages lie `stride`
            bytes apart (beyond a buffer's 32-bit offsets)."""
            at = base + fx.Int64(_uniform(block)) * fx.Int64(stride)
            return _rsrc(at) if mk is None else mk(at)

        def kv_row_rsrc(base, slot, mk=None, in_window=None):
            """The cache row of wave-uniform `slot` with strided pages. `in_window`
            (a `window` build's keys): in `base`, else in the prefix bank."""
            slot = _uniform(slot)
            stride = kv_block_stride
            if const_expr(in_window is not None):
                base = in_window.select(base, pe_cache)
                stride = in_window.select(
                    fx.Int64(kv_block_stride), fx.Int64(prefix_block_stride)
                )
            row = base + fx.Int64(slot & 63) * fx.Int64(QK_DIM)
            return page_rsrc(row, slot >> 6, stride, mk)

        def index_value_word(block, off, d):
            """Dword holding index-cache values d .. d + 3 (d % 4 == 0) of one token."""
            if const_expr(with_indexer):
                byte = (off // 16) * (16 * INDEX_DIM) + (off % 16) * 16
                byte = byte + (d // 16) * 256 + d % 16
            return block * ((64 * (INDEX_DIM + 4)) // 4) + byte // 4

        def index_scale_word(block, off):
            return block * ((64 * (INDEX_DIM + 4)) // 4) + 64 * INDEX_DIM // 4 + off

        def lds_ld(ptr, i):
            return fx.ptr_load(ptr + i)

        def lds_st(ptr, i, v):
            fx.ptr_store(v, ptr + i)

        # The stages of a NextN, indexer or dense-MLP launch (after a NextN launch's
        # entry) load the pointer arguments they read again from the kernarg segment,
        # so no argument stays live in registers across the launch: with the NextN
        # entry's registers on top, the compiler restores such values from SGPR spill
        # lanes that were never written, and those kinds spill far fewer SGPRs. Only
        # the segment's address stays live.
        kernarg_ptr = ir.Type.parse("!llvm.ptr<4>")
        if const_expr(with_indexer):
            kernarg = fx.Int64(
                llvm.PtrToIntOp(
                    T.i64,
                    llvm.call_intrinsic(
                        kernarg_ptr, "llvm.amdgcn.kernarg.segment.ptr", [], [], []
                    ),
                ).result
            )

        def reload_args():
            """Rebind the pointer arguments to fresh loads from the kernarg segment. The
            segment's address passes through an empty asm first, so LLVM cannot merge these
            loads with another stage's."""
            nonlocal x_out, positions, slot_mapping, sparse_kv_indptr, kv_cache
            nonlocal pe_cache, indices, rope_cos, rope_sin, g_in, g_q, g_kv, g_post
            nonlocal w_qkv_a, s_qkv_a, w_q_b, s_q_b, w_uk, s_uk, w_uv, s_uv, w_o, s_o
            nonlocal w_r, bias, w_ug, s_ug, w_dn, s_dn, scratch, sym, timeline_buf
            nonlocal block_table, req_ids, out_indices
            if const_expr(not with_indexer):
                return
            base = fx.Int64(
                llvm.inline_asm(
                    T.i64, [kernarg.ir_value()], "", "=s,0", has_side_effects=True
                )
            )

            def load(name):
                at = base + fx.Int64(8 * KERNARG_I64.index(name))
                ptr = llvm.IntToPtrOp(kernarg_ptr, as_ir_value(at)).result
                return fx.Int64(
                    llvm.LoadOp(T.i64, ptr, alignment=8, invariant=True).result
                )

            # every Int64 argument but these, in signature order
            kept = ("h_in", "cur_pos", "peers", "step")
            (x_out, positions, slot_mapping, sparse_kv_indptr, kv_cache,
             pe_cache, indices, rope_cos, rope_sin, g_in, g_q, g_kv, g_post,
             w_qkv_a, s_qkv_a, w_q_b, s_q_b, w_uk, s_uk, w_uv, s_uv, w_o, s_o,
             w_r, bias, w_ug, s_ug, w_dn, s_dn, scratch, sym, timeline_buf,
             block_table, req_ids, out_indices) = [
                load(n) for n in KERNARG_I64 if n not in kept
            ]  # fmt: skip

        def bf16_pair(a, b):
            """Two f32 -> one f32-typed word holding (bf16(a), bf16(b))."""
            return (
                fx.Vector.from_elements([a, b], fx.Float32)
                .to(fx.BFloat16)
                .bitcast(fx.Float32)[0]
            )

        def bf16_round(a):
            return fx.Float32(fx.Float32(a).to(fx.BFloat16))

        def index_arg(i):
            """Load one uniform pointer from the compact indexer parameter table.

            Fused-indexer launches carry this table in the otherwise independent
            timeline argument, so both kinds share one signature.  The indices
            argument similarly carries index_cache.
            """
            pv = fx.Vector(
                bo.buffer_load(_rsrc(timeline_buf), i * 2, vec_width=2, dtype=T.i32)
            )
            return (fx.Int64(_uniform(pv[1])) << 32) | fx.Int64(
                fx.Uint32(_uniform(pv[0]))
            )

        # ---- tagged-pair mailboxes
        def mb(name):
            return scratch + fx.Int64(SC[name])

        def put(base_addr, i, v, cm=CM_DEV):
            """Pair i := (v, tag); `v` f32 (or int32 bits)."""
            bits = v.bitcast(fx.Int32) if isinstance(v, fx.Float32) else fx.Int32(v)
            bo.buffer_store(
                fx.Vector.from_elements([bits, tag], fx.Int32),
                _rsrc(base_addr),
                i * 2,
                cache_modifier=cm,
            )

        def put2(base_addr, i, v0, v1, cm=CM_DEV):
            """Pairs i, i+1 (i even) in one 16-byte store; f32 values, or int32 bits."""

            def bits(v):
                return v if isinstance(v, fx.Int32) else fx.Float32(v).bitcast(fx.Int32)

            vec = fx.Vector.from_elements([bits(v0), tag, bits(v1), tag], fx.Int32)
            bo.buffer_store(vec, _rsrc(base_addr), i * 2, cache_modifier=cm)

        def put_bf(base_addr, i, vs, cm=CM_DEV):
            """Elements i .. i + len(vs) (2 or 4, i aligned) as packed bf16 pairs: pair
            i / 2 + j := (bf16(vs[2j]) | bf16(vs[2j + 1]) << 16, tag), one 8 / 16-byte store.
            """
            words = []
            for j in range_constexpr(len(vs) // 2):
                words += [bf16_pair(vs[2 * j], vs[2 * j + 1]).bitcast(fx.Int32), tag]
            bo.buffer_store(
                fx.Vector.from_elements(words, fx.Int32),
                _rsrc(base_addr),
                i,
                cache_modifier=cm,
            )

        def bf2_f32(w):
            """Packed bf16 pair word -> (f32 low, f32 high)."""
            return (w << 16).bitcast(fx.Float32), (w & fx.Int32(-65536)).bitcast(
                fx.Float32
            )

        def poll(specs, scope="agent", batch=POLL_MAX, between=None):
            """Batched poll of mailbox pairs: `specs` = [(base_addr, pair index, npairs in {1, 2})].

            All pairs are loaded together with plain 8 / 16-byte coherent buffer loads
            (sc1 locally, sc0 sc1 for peer memory); while any tag is not this launch's
            the whole batch is re-loaded, so a batch costs one round trip after its
            last producer lands.  A side-effecting (compiler-opaque) asm statement in
            the retry loop keeps the loads from being hoisted.  Returns one list of
            Int32 value bits per spec.  `between()` runs after the first loads are
            issued and before they are checked (one batch only)."""
            if const_expr(len(specs) == 0):
                return []
            assert between is None or len(specs) <= batch
            cm = CM_DEV if const_expr(scope == "agent") else CM_SYS

            def load_all():
                words = []
                for b, i, n in specs:
                    w = fx.Vector(
                        bo.buffer_load(
                            _rsrc(b),
                            fx.Int32(i) * 2,
                            vec_width=2 * n,
                            dtype=T.i32,
                            cache_modifier=cm,
                        )
                    )
                    words += [w[e] for e in range(2 * n)]
                return fx.Vector.from_elements(words, fx.Int32)

            nw = sum(2 * n for _, _, n in specs)

            def pending(v):
                bad = v[1] != tag
                for e in range_constexpr(3, nw, 2):
                    bad = bad | (v[e] != tag)
                return bad

            issued = []
            if const_expr(between is not None):
                issued.append(load_all())
                between()

            def first_then_all():
                return issued.pop() if issued else load_all()

            v = spin_until(first_then_all, pending)
            outs_, e = [], 0
            for _, _, n in specs:
                outs_.append([v[e + 2 * q] for q in range(n)])
                e += 2 * n
            return outs_

        def hint_wait(n, addr_of, mark=None):
            """Consumers poll their payload directly (tight per-wave spins); a wave-0
            pre-poll of each producer's last pair only added a hop of latency."""
            if const_expr(mark is not None):
                pass
            gpu.barrier()

        def pre_poll(n, addr_of):
            """Wave 0 spins on one small pair per producer (lane j -> producer j < n <= 64)
            before a large payload poll, so waiting CTAs do not flood memory."""
            if wave == 0:
                b, i = addr_of(fx.min(lane, n - 1))
                poll([(b, i, 1)])
            gpu.barrier()

        def get(base_addr, i):
            return poll([(base_addr, i, 1)])[0][0]

        def get2_many(specs):
            """[(base, i)] double pairs (i even) -> list of (f32, f32)."""
            return [
                (v[0].bitcast(fx.Float32), v[1].bitcast(fx.Float32))
                for v in poll([(b, i, 2) for b, i in specs])
            ]

        # ---- wave reductions
        def wave_sum(v):
            for sh in range_constexpr(6):
                v = _xred(v, 32 >> sh, lambda a, b: a + b)
            return v

        def block_reduce(vs, wave_op, op):
            """Block-wide reductions of several per-thread values with one LDS exchange."""
            ws = [wave_op(v) for v in vs]
            if lane == 0:
                for i in range_constexpr(len(vs)):
                    lds_st(red, i * WAVES + wave, ws[i])
            gpu.barrier()
            tots = []
            for i in range_constexpr(len(vs)):
                t = lds_ld(red, i * WAVES)
                for w in range_constexpr(1, WAVES):
                    t = op(t, lds_ld(red, i * WAVES + w))
                tots.append(t)
            gpu.barrier()
            return tots

        def block_sums(vs):
            return block_reduce(vs, wave_sum, lambda a, b: a + b)

        # ------------------------------------------------ MFMA GEMV machinery
        # Weights read once a launch load nontemporal: at 2 and 8 rows the attention
        # weights and the experts; at 4 rows the up/gate tiles when a job streams each
        # expert once for every row (EARLY_ISSUE). Down's 4-row tiles re-read the
        # shared expert's and repeated experts' lines per row.
        (
            AT_CM,
            attention_b_word,
            emit_out,
            load_x_rmsnorm,
            mma_units,
            reduce_rows,
            run_units,
            stage_x_pairs,
            stage_x_rmsnorm,
            unit_attention,
            unit_bf16,
            unit_fp8x2,
        ) = kernel_units(**_ctx(locals()))

        def start(name):
            return (bid + (G - base[name])) & (G - 1)

        def warm_code(nbytes):
            """Up to `nbytes` of this kernel's code from here into this XCD's L2 (a word
            of each 64-byte line), ahead of code that runs once a launch. The buffer ends
            at the code's end: its size is the assembler's distance from the `s_getpc`
            to `.Lfunc_end0`, capped at `nbytes`, and loads past it read nothing."""
            pc_left = llvm.inline_asm(
                llvm.StructType.get_literal([T.i64, T.i32]),
                [],
                "s_getpc_b64 $0\n.Lwarm_code${:uid}:\n"
                "s_mov_b32 $1, .Lfunc_end0-.Lwarm_code${:uid}",
                "=s,=s",
                has_side_effects=True,
            )
            pc = fx.Int64(llvm.extractvalue(T.i64, pc_left, [0]))
            left = fx.Int32(llvm.extractvalue(T.i32, pc_left, [1]))
            r_code = _rsrc(pc, fx.min(left, fx.Int32(nbytes)))
            words = fx.Int32(0)
            for i in range_constexpr(nbytes // 64 // THREADS):
                words = words | fx.Int32(
                    bo.buffer_load(
                        r_code,
                        (fx.Int32(tid) + i * THREADS) * 16,
                        vec_width=1,
                        dtype=T.i32,
                    )
                )
            _fresh(words)

        def n_sel(count=S):
            """This lane's local MFMA B column; inactive columns duplicate the last one."""
            return fx.min(lane % 16, count - 1)

        # ================================================= 1. q_a / kv_a GEMV
        # 1 row group x 96 chunks: 8 waves split K, 12 chunks each (all prefetched).
        # With the indexer, the index K and weights projections are further 16-row tiles
        # of this stage, each alone on one of the grid's last CTAs: the first N_INDEX_K
        # W_k's tiles, the last N_INDEX_W the weights projection's.
        reload_args()
        ld_qa, x_rstd = stage_qkv_a(**_ctx(locals()))

        # ===================== 2. one q_a RMSNorm CTA per sample, shared downstream
        reload_args()
        # a request's consecutive rows (up to SCORE_ROWS) score its keys together
        GROUP_BITS, SCORE_ROWS, plan_layout, score_groups = score_plan(**_ctx(locals()))
        stage_q_norm(**_ctx(locals()))

        reload_args()
        (u_index_q,) = stage_index_q(**_ctx(locals()))

        stage_index_key(**_ctx(locals()))

        # ================ 3. KV RMSNorm + k_pe RoPE -> cache (+ this launch's rows)
        # one task a row
        reload_args()
        stage_cache(**_ctx(locals()))

        # ================ split's KV cache rows (section 5). Above 4 rows, in launches
        # without the indexer (the selection is the previous launch's), most split
        # tiles share a CTA with a q_norm, q_b or uk task: every tile's rows go out
        # here, after the CTA's q_norm and cache tasks and ahead of its q_b or uk task
        reload_args()
        KPW, N_SPLIT_TILES, SPLIT_EARLY, split_kv_loads, split_tile_keys = split_plan(
            **_ctx(locals())
        )
        (split_early,) = stage_split_early(**_ctx(locals()))

        # =============================================== 4. normalized q_a -> q_b (+RoPE)
        reload_args()
        stage_q_b(**_ctx(locals()))

        # ==================================== 4. absorbed query: q_lat = W_UK^T q_nope
        # 8 row groups (128 latent rows of one head) x 3 chunks: one row group per wave
        reload_args()
        stage_uk(**_ctx(locals()))

        # ====================== 4b. index scores and the exact top-2048 (paged keys)
        reload_args()
        GROUP_BITS, SCORE_ROWS, plan_layout, score_groups = score_plan(**_ctx(locals()))
        scored = stage_index_scores(**_ctx(locals()))
        stage_index_select(**_ctx(locals()))

        # ================================== 5. sparse MLA split: 32 keys x 8 heads
        reload_args()
        KPW, N_SPLIT_TILES, SPLIT_EARLY, split_kv_loads, split_tile_keys = split_plan(
            **_ctx(locals())
        )
        stage_split(**_ctx(locals()))

        # ========================== 6. split merge + W_UV: o = W_UV (softmax . KV)
        # 4 row groups x 8 chunks: 2 waves per row group, 4 chunks each
        reload_args()
        stage_uv(**_ctx(locals()))

        # ====================== 7. W_o + attention TP peer reduce + residual -> a
        # 2 row groups x 32 chunks: 4 waves per row group, 8 chunks each
        reload_args()
        stage_o(**_ctx(locals()))
        guarded.__exit__(None, None, None)
        return

    @flyc.jit
    def launch(
        h_in: Int64,
        x_out: Int64,
        cur_pos: Int64,
        positions: Int64,
        slot_mapping: Int64,
        sparse_kv_indptr: Int64,
        kv_cache: Int64,
        pe_cache: Int64,
        indices: Int64,
        rope_cos: Int64,
        rope_sin: Int64,
        g_in: Int64,
        g_q: Int64,
        g_kv: Int64,
        g_post: Int64,
        w_qkv_a: Int64,
        s_qkv_a: Int64,
        w_q_b: Int64,
        s_q_b: Int64,
        w_uk: Int64,
        s_uk: Int64,
        w_uv: Int64,
        s_uv: Int64,
        w_o: Int64,
        s_o: Int64,
        w_r: Int64,
        bias: Int64,
        w_ug: Int64,
        s_ug: Int64,
        w_dn: Int64,
        s_dn: Int64,
        scratch: Int64,
        sym: Int64,
        peers: Int64,
        timeline_buf: Int64,
        step: Int64,
        block_table: Int64,
        req_ids: Int64,
        out_indices: Int64,
        rank: Int32,
        layer: Int32,
        bt_stride: Int32,
        stream: fx.Stream = fx.Stream(None),
    ):
        _ = keyed
        glm5_monokernel(
            h_in,
            x_out,
            cur_pos,
            positions,
            slot_mapping,
            sparse_kv_indptr,
            kv_cache,
            pe_cache,
            indices,
            rope_cos,
            rope_sin,
            g_in,
            g_q,
            g_kv,
            g_post,
            w_qkv_a,
            s_qkv_a,
            w_q_b,
            s_q_b,
            w_uk,
            s_uk,
            w_uv,
            s_uv,
            w_o,
            s_o,
            w_r,
            bias,
            w_ug,
            s_ug,
            w_dn,
            s_dn,
            scratch,
            sym,
            peers,
            timeline_buf,
            step,
            block_table,
            req_ids,
            out_indices,
            rank,
            layer,
            bt_stride,
        ).launch(grid=(G,), block=(THREADS,), stream=stream)

    return launch
