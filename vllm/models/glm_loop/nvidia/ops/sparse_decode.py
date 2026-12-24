# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sparse MLA decode of 16 query heads on the `fp8_ds_mla` cache.

FlashMLA's SM100 decode kernel pads the 16 heads of a TP4 rank to 64 and runs
its tensor-core pipeline for each of them. Here 16 heads are exactly the M of
a warp `mma.sync` (m16n8k16, FP32 accumulate), so nothing is padded.

One cluster of `splits` CTAs per token; each CTA attends a contiguous run of
64-key blocks of the token's key list, which may be the concatenation of two
banks (each with its own cache), so a later loop cycle's prefix and window
banks are one softmax (equal to their LSE merge). The CTA's 16 warps are two
groups of 8 that take alternate blocks with their own softmax state, so one
group's softmax overlaps the other's tensor-core work. Per block of a group:

- its 64 cache rows are bulk-copied (TMA, one copy per row, counted on an
  mbarrier) into shared memory one block ahead; masked keys copy a zero row;
- `S = Q K^T`: warp `w` multiplies latent chunk `w // 2` (128 dims, one
  FP32 scale per key, applied after the MMA) and RoPE dims
  `16 (w // 2)..` for keys `32 (w % 2)..`, with its query fragments in
  registers; the four chunk partials are summed through shared memory. The
  E4M3 latent is converted to FP16 in registers (exactly) and the latent
  query is FP16, scaled by a power of two so its largest |q| is in
  [2^14, 2^15). Within each 16-dim step the dims are permuted so a lane reads
  4 consecutive bytes, and the query fragments follow the same order;
- an online softmax in the log2 domain (16 threads per head) writes `P`
  (FP16) once per chunk, times each key's scale over the block's largest;
- `O += P V`: warp `w` owns latent dims `64 w..64 w + 63`, converting
  the E4M3 values of 4 keys x 8 dims per lane in registers.

The CTAs then reduce the splits over distributed shared memory: each pushes
its unnormalized outputs, by dims, into the CTA that reduces those dims (runs
of the 512 cut at multiples of 8, uneven with 3, 5, 6 or 7 CTAs; with 8 or
more splits the two groups merge first), so no combine kernel is launched.

A rank with 8 heads (TP8) pads them to the 16; `live_heads=8` then takes the
keys (for `S`) and the latent dims (for `P V`) as the MMAs' M and the 8 heads
as their N. The k-steps and their slots stay as they are, so every sum is the
same MMA chain as with the heads as M, in half the MMAs.
"""

import math
from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint8, Uint32

from vllm.models.glm_loop.nvidia.ops.cutedsl.host import stream
from vllm.models.glm_loop.nvidia.ops.cutedsl.primitives import (
    alloc,
    asm,
    ldmatrix,
    load_words,
    mma_into,
    rcp_rn,
    shared_address,
    store_words,
    zeros,
)

HEADS = 16
DIM = 576  # latent 512 + RoPE 64
LATENT = 512
ROW_BYTES = 656  # 512 FP8, 4 FP32 scales, 64 BF16 RoPE values
# nvfp4_ds_mla: 512 E2M1 (2 per byte, low nibble first), 64 E4M3 RoPE values,
# 32 E4M3 scales (one per 16 latent dims, scale s at byte 8 (s & 3) + (s >> 2)).
NVFP4_ROW_BYTES = 352
NVFP4_ROPE = 256
NVFP4_SCALES = 320
BLOCK = 64  # keys per block
GROUPS = 2
WARPS = 8  # per group
GROUP_THREADS = 32 * WARPS
THREADS = GROUPS * GROUP_THREADS
STAGES = 2  # blocks of cache rows per group
SMEM_LIMIT = 232448
P_STRIDE = BLOCK + 8  # FP16 elements per head row of P (144 B)
Q_STRIDE = DIM + 16  # BF16 elements per staged query row (1184 B: 8 banks apart)
PART_STRIDE = BLOCK + 8  # FP32 Q K^T chunk partials per head row
LOG2E = 1.4426950408889634
LN2 = 0.6931471805599453
PART_TOKENS = 32  # tokens the two-cluster plan has slots for
CLUSTERS = (2, 3, 4, 5, 6, 7, 8, 16)  # CTAs per cluster the planner weighs
# A CTA's fixed cost (prologue, cluster reduction) in key blocks of its
# pipeline, with 8 live heads and with 16 (GB200).
CTA_BLOCKS = 3.4
CTA_BLOCKS_16 = 4.5
# What clusters of 3 or 5 CTAs cost a wave more, in blocks, when the waves
# fill every slot (GB200: 46 3-CTA clusters 2.1 us more than 45, 28 5-CTA
# clusters 2.9 us more than 27; 92 3-CTA clusters 5.9 us more than 91).
FULL_WAVE_BLOCKS = 2
# An empty slot of the parts' scratch: in its log2-sum half a NaN that the
# kernel never stores (its NaNs are 0x7FC00000).
EMPTY_SLOT = 0x7FC0DEAD00000000


@asm((Uint32, Uint32), pure=True)
def _e4m3x4_to_f16(word):
    """Four E4M3 values (byte order) as two FP16x2 words, exactly."""
    code = "{ .reg .b16 lo,hi; mov.b32 {lo,hi},$2; "
    code += "cvt.rn.f16x2.e4m3x2 $0,lo; cvt.rn.f16x2.e4m3x2 $1,hi; }"
    return code, "=r,=r,r", (Uint32(word),)


@asm((Uint32,) * 4, pure=True)
def _e2m1x8_to_f16(word, scale):
    """Eight E2M1 values (low nibble first) times the E4M3 byte `scale` as four
    FP16x2 words, exactly (at most 5 significant bits, inside FP16's range)."""
    code = "{ .reg .b8 b0,b1,b2,b3; .reg .b16 s,z; .reg .b32 t,f; "
    code += "prmt.b32 t,$5,0,0x0000; mov.b32 {s,z},t; cvt.rn.f16x2.e4m3x2 f,s; "
    code += "mov.b32 {b0,b1,b2,b3},$4; "
    for i in range(4):
        code += f"cvt.rn.f16x2.e2m1x2 t,b{i}; mul.rn.f16x2 ${i},t,f; "
    code += "}"
    return code, "=r,=r,=r,=r,r,r", (Uint32(word), Uint32(scale))


@asm((Uint32, Uint32), pure=True)
def _e4m3x4_to_bf16(word):
    """Four E4M3 values (byte order) as two BF16x2 words, exactly."""
    code = "{ .reg .b16 lo,hi,a,b,c,d; .reg .b32 x,y; .reg .f32 fa,fb,fc,fd; "
    code += "mov.b32 {lo,hi},$2; cvt.rn.f16x2.e4m3x2 x,lo; cvt.rn.f16x2.e4m3x2 y,hi; "
    code += "mov.b32 {a,b},x; mov.b32 {c,d},y; cvt.f32.f16 fa,a; cvt.f32.f16 fb,b; "
    code += "cvt.f32.f16 fc,c; cvt.f32.f16 fd,d; "
    code += "cvt.rn.bf16x2.f32 $0,fb,fa; cvt.rn.bf16x2.f32 $1,fd,fc; }"
    return code, "=r,=r,r", (Uint32(word),)


def _nvfp4_scale_byte(index):
    """Byte offset of latent scale `index` (16 dims each) in an nvfp4 row."""
    return NVFP4_SCALES + 8 * (index % 4) + index // 4


@asm(Uint32, pure=True)
def _prmt(a, b, selector):
    return "prmt.b32 $0,$1,$2,$3;", "=r,r,r,r", (Uint32(a), Uint32(b), Uint32(selector))


@asm(Uint32, pure=True)
def _bf16x2_to_f16x2(word, scale):
    """A BF16 pair times `scale` (a power of two) as FP16x2."""
    code = "{ .reg .b32 l,h; .reg .f32 a,b; shl.b32 l,$1,16; and.b32 h,$1,0xffff0000; "
    code += "mov.b32 a,l; mov.b32 b,h; mul.f32 a,a,$2; mul.f32 b,b,$2; "
    code += "cvt.rn.f16x2.f32 $0,b,a; }"
    return code, "=r,r,f", (Uint32(word), scale)


@asm(Uint32, pure=True)
def _abs_bf16_bits(word):
    """FP32 bits of the larger |value| of a BF16 pair (monotone as uint)."""
    code = "{ .reg .b32 l,h; shl.b32 l,$1,16; and.b32 h,$1,0xffff0000; "
    code += "and.b32 l,l,0x7fffffff; and.b32 h,h,0x7fffffff; max.u32 $0,l,h; }"
    return code, "=r,r", (Uint32(word),)


@asm(Uint32, pure=True)
def _max_bits(a, b):
    return "max.u32 $0,$1,$2;", "=r,r,r", (Uint32(a), Uint32(b))


@asm(Uint32)
def _redux_max(value):
    return "redux.sync.max.u32 $0,$1,0xffffffff;", "=r,r", (Uint32(value),)


@asm(Float32, pure=True)
def _bits_float(bits):
    return "mov.b32 $0,$1;", "=f,r", (Uint32(bits),)


@asm(Uint32, pure=True)
def _float_bits_u(value):
    return "mov.b32 $0,$1;", "=r,f", (value,)


@asm(Uint32, pure=True)
def _pack_f16(low, high):
    return "cvt.rn.f16x2.f32 $0,$2,$1;", "=r,f,f", (low, high)


@asm(Float32, pure=True)
def _pow2_reciprocal(value):
    """1 / `value` for a normal power of two (exact), 0 for 0."""
    code = "{ .reg .b32 t; .reg .pred z; setp.eq.u32 z,$1,0; "
    code += "sub.u32 t,0x7f000000,$1; @z mov.b32 t,0; mov.b32 $0,t; }"
    return code, "=f,r", (_float_bits_u(value),)


def _bulk_copier(size):
    @asm()
    def copy(dst, src, barrier):
        """One cache row from global into shared memory, counted on `barrier`."""
        code = "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
        code += f"[$0],[$1],{size},[$2];"
        return code, "r,l,r", (dst, src, barrier)

    return copy


_bulk_copy = _bulk_copier(ROW_BYTES)
_bulk_copy_nvfp4 = _bulk_copier(NVFP4_ROW_BYTES)


@asm()
def _push(address, peer, value):
    """FP32 to shared `address` of cluster CTA `peer`."""
    code = "{ .reg .b32 a; mapa.shared::cluster.u32 a,$0,$1; "
    code += "st.shared::cluster.f32 [a],$2; }"
    return code, "r,r,f", (address, Int32(peer), value)


@asm()
def _push4(address, peer, values):
    """Four FP32 to shared `address` of cluster CTA `peer`."""
    code = "{ .reg .b32 a; mapa.shared::cluster.u32 a,$0,$1; "
    code += "st.shared::cluster.v4.f32 [a],{$2,$3,$4,$5}; }"
    return code, "r,r,f,f,f,f", (address, Int32(peer), *values)


@asm(Int32)
def _load_index(address):
    return "ld.global.b32 $0,[$1];", "=r,l", (address,)


@asm()
def _store_bf16x2(address, low, high):
    code = "{ .reg .b32 w; cvt.rn.bf16x2.f32 w,$2,$1; st.global.b32 [$0],w; }"
    return code, "l,f,f", (address, low, high)


@asm()
def _store_f32(address, value):
    return "st.global.f32 [$0],$1;", "l,f", (address, value)


@asm(Int64)
def _exchange(address, low, high):
    """Swap the FP32 pair (`low`, `high`) into a 64-bit slot; the old content."""
    code = "{ .reg .b32 l,h; .reg .b64 v; mov.b32 l,$2; mov.b32 h,$3; mov.b64 v,{l,h}; "
    code += "atom.global.exch.b64 $0,[$1],v; }"
    return code, "=l,l,f,f,~{memory}", (address, low, high)


@asm((Float32, Float32), pure=True)
def _halves(value):
    code = "{ .reg .b32 l,h; mov.b64 {l,h},$2; mov.b32 $0,l; mov.b32 $1,h; }"
    return code, "=f,=f,l", (value,)


@asm()
def _store_i64(address, value):
    return "st.global.b64 [$0],$1;", "l,l,~{memory}", (address, Int64(value))


@asm()
def _store_bf16(address, value):
    code = "{ .reg .b16 h; cvt.rn.bf16.f32 h,$1; st.global.b16 [$0],h; }"
    return code, "l,f", (address, value)


@asm(Float32, pure=True)
def _exp2(value):
    return "ex2.approx.ftz.f32 $0,$1;", "=f,f", (value,)


@asm(Float32, pure=True)
def _log2(value):
    return "lg2.approx.f32 $0,$1;", "=f,f", (value,)


def _f32x4(pointer):
    return load_words(
        pointer, count=4, shared=True, result_type=Float32, word_type="f32"
    )


def _first_dim(split, splits):
    """The first latent dim cluster CTA `split` of `splits` reduces."""
    return 8 * (LATENT // 8 * split // splits)


def _raw_bytes(row_bytes: int) -> int:
    """The stages, at least the merge handoff's 64 KB plus its references."""
    return max(
        GROUPS * STAGES * BLOCK * row_bytes,
        64 * 1024 + (WARPS * 32 * 32 + WARPS) * 4,
    )


def smem_bytes(splits: int, blocks: int, parts: int, row_bytes: int) -> int:
    """Dynamic shared memory of a CTA of `splits` per cluster over `blocks`
    key blocks per token in `parts` clusters, on `row_bytes` cache rows."""
    part_blocks = -(-blocks // parts)
    most = -(-part_blocks // splits)
    smem = _raw_bytes(row_bytes) + GROUPS * 4 * HEADS * PART_STRIDE * 4
    smem += GROUPS * 4 * HEADS * P_STRIDE * 2
    smem += GROUPS * (3 * HEADS + 8 + 4 * BLOCK) * 4
    return smem + most * BLOCK * 4 + splits * GROUPS * HEADS * 4 + 32 * 4 + 1024


class _Kernel:
    def __init__(
        self, splits, widths, q_strides, out_strides, index_strides, scale,
        head_groups, live, maps=(None, None), parts=1, *, kv_scale_is_pow2=True,
        nvfp4=False, fp8_q=False,
    ):  # fmt: skip
        self.splits = splits
        # FP8 (E4M3) query, widened to BF16 exactly as it is staged; its
        # per-tensor scale is part of `scale`.
        self.fp8_q = fp8_q
        self.kv_scale_is_pow2 = kv_scale_is_pow2
        # nvfp4_ds_mla rows: the latent's scales are folded into its FP16
        # values, so every key's chunk scale is 1.
        self.nvfp4 = nvfp4
        self.row_bytes = NVFP4_ROW_BYTES if nvfp4 else ROW_BYTES
        # Clusters per token (1 or 2): each attends a contiguous run of the
        # blocks; two meet in `scratch`.
        self.parts = parts
        assert parts == 1 or (parts == 2 and live == 8 and head_groups == 1)
        # Per bank: None (row indices) or (block_size, block_stride_rows,
        # block-table row stride, blocks per row) to map logical indices.
        self.map1, self.map2 = maps
        self.head_groups = head_groups
        # Heads 0..live - 1 are real; the rest are padding nobody reads.
        self.live = live
        self.width1, self.width2 = widths
        assert self.width1 % BLOCK == 0
        # 3, 5, 6 or 7 CTAs (8 live heads, one cluster per token) reduce runs
        # of the latent dims cut at multiples of 8 (`_first_dim`), each at most
        # `width` long.
        self.even = LATENT % splits == 0
        assert self.even or (live == 8 and parts == 1 and splits < 8)
        self.width = 8 * -(-LATENT // 8 // splits)
        self.keys = self.width1 + self.width2
        self.blocks = -(-self.keys // BLOCK)
        self.blocks1 = self.width1 // BLOCK
        self.q_strides, self.out_strides = q_strides, out_strides
        self.index_strides = index_strides
        self.scale_log2 = scale * LOG2E
        part_blocks = -(-self.blocks // parts)
        self.most = -(-part_blocks // splits)
        self.raw_bytes = _raw_bytes(self.row_bytes)
        # With 8 or more splits the groups merge before the cluster reduction.
        self.merge = splits >= 8
        self.sources = splits * (1 if self.merge else GROUPS)
        # Received outputs and stats, then (merging) group 1's handoff at 64 KB.
        received = HEADS * (self.width + 2) * self.sources * 4
        assert received <= (64 * 1024 if self.merge else self.raw_bytes)
        assert self.raw_bytes >= 64 * 1024 + (WARPS * 32 * 32 + WARPS) * 4
        assert self.raw_bytes >= HEADS * Q_STRIDE * 2
        smem = smem_bytes(splits, self.blocks, parts, self.row_bytes)
        assert smem <= SMEM_LIMIT, smem
        self.smem = smem
        # With 8 live heads (TP8) the MMAs take the keys (S) or the latent
        # dims (P V) as M and the heads as N: half the MMAs, same sums.
        self.transposed = live == 8
        # Group 1 never has a second block: its stage 1 is free to receive
        # the cluster reduction while other CTAs still use their stages.
        self.spare_stage = (
            self.merge
            and self.most // 2 <= 1
            and received <= BLOCK * self.row_bytes
            and GROUPS * STAGES * BLOCK * self.row_bytes == self.raw_bytes
        )

    @cute.jit
    def __call__(
        self,
        q: Int64,
        kv1: Int64,
        kv2: Int64,
        index1: Int64,
        index2: Int64,
        out: Int64,
        lse: Int64,
        zero: Int64,
        tokens: Int32,
        req1: Int64,
        table1: Int64,
        req2: Int64,
        table2: Int64,
        scratch: Int64,
        st: cuda.CUstream,
    ):
        self.kernel(
            q,
            kv1,
            kv2,
            index1,
            index2,
            out,
            lse,
            zero,
            req1,
            table1,
            req2,
            table2,
            scratch,
        ).launch(
            grid=(self.splits, tokens * self.parts, self.head_groups),
            block=(THREADS, 1, 1),
            cluster=(self.splits, 1, 1),
            smem=self.smem,
            stream=st,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self, q: Int64, kv1: Int64, kv2: Int64, index1: Int64, index2: Int64,
        out: Int64, lse: Int64, zero: Int64, req1: Int64, table1: Int64,
        req2: Int64, table2: Int64, scratch: Int64,
    ):  # fmt: skip
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        split, token, head_group = cute.arch.block_idx()
        part = token % self.parts
        token = token // self.parts
        row, quad = lane // 4, lane % 4
        group, gwarp = warp // WARPS, warp % WARPS
        gtid = tid % GROUP_THREADS
        smem = cutlass.utils.SmemAllocator()
        raw = alloc(smem, Uint8, (self.raw_bytes,), 128)
        rb = self.row_bytes
        partial = alloc(smem, Float32, (GROUPS, 4, HEADS, PART_STRIDE), 128)
        probs = alloc(smem, Uint32, (GROUPS, 4, HEADS, P_STRIDE // 2), 128)
        row_max = alloc(smem, Float32, (GROUPS, HEADS), 16)
        row_sum = alloc(smem, Float32, (GROUPS, HEADS), 16)
        rescale = alloc(smem, Float32, (GROUPS, HEADS), 16)
        chunk_top = alloc(smem, Float32, (GROUPS, 4, 2), 16)
        key_scale = alloc(smem, Float32, (GROUPS, 4, BLOCK), 16)
        rows = alloc(smem, Int32, (self.most, BLOCK), 16)
        coef = alloc(smem, Float32, (self.sources, HEADS), 16)
        peaks = alloc(smem, Float32, 32, 16)
        landed = alloc(smem, Int64, (GROUPS, STAGES), 8)  # a stage's rows arrived
        part_first = self.blocks * part // self.parts
        part_count = self.blocks * (part + 1) // self.parts - part_first
        first = part_first + part_count * split // self.splits
        count = part_first + part_count * (split + 1) // self.splits - first
        if tid == 0:
            for i in cutlass.range_constexpr(GROUPS * STAGES):
                cute.arch.mbarrier_init(landed.iterator + i, 1)
            cute.arch.mbarrier_init_fence()
        if tid < GROUPS * HEADS:
            row_max[tid // HEADS, tid % HEADS] = Float32(-math.inf)
            row_sum[tid // HEADS, tid % HEADS] = Float32(0.0)

        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()

        # The query (BF16) staged by rows in group 0's stage 1, which no
        # gather fills before the fragments are read: thread -> head tid // 32,
        # dims 16 (tid % 32).. (latent) and, for tid < 128, RoPE dims
        # 8 (tid % 8).. of head tid // 8.
        q_token, q_head = self.q_strides
        q_bytes = 1 if self.fp8_q else 2
        q = q + Int64(head_group * HEADS * q_head * q_bytes)
        out = out + Int64(head_group * HEADS * self.out_strides[1] * 2)
        staged = cute.recast_ptr(raw.iterator + BLOCK * rb, dtype=Uint32)
        head = tid // 32
        source = q + (token * q_token + head * q_head + 16 * (tid % 32)) * q_bytes
        # With 8 live heads the query may have only those (no padded copy):
        # the padding heads' rows are zeros nobody reads.
        words = [Uint32(0)] * 8
        if head < self.live:
            if cutlass.const_expr(self.fp8_q):
                codes = load_words(source, count=4, mutable=True)
                words = [w for code in codes for w in _e4m3x4_to_bf16(code)]
            else:
                words = list(load_words(source, count=4, mutable=True))
                words += list(load_words(source + 16, count=4, mutable=True))
        rope_head, rope_dim = tid // 8, LATENT + 8 * (tid % 8)
        rope = [Uint32(0)] * 4
        if tid < self.live * 8:
            rope_source = (
                q + (token * q_token + rope_head * q_head + rope_dim) * q_bytes
            )
            if cutlass.const_expr(self.fp8_q):
                rope_codes = load_words(rope_source, count=2, mutable=True)
                rope = [w for code in rope_codes for w in _e4m3x4_to_bf16(code)]
            else:
                rope = list(load_words(rope_source, count=4, mutable=True))

        # This CTA's cache rows, -1 past the list or masked. A mapped bank's
        # indices are logical (token positions of the request) and go through
        # its block table, as `triton_convert_req_index_to_global_index`.
        stride1, stride2 = self.index_strides
        request1 = Int32(0)
        request2 = Int32(0)
        if cutlass.const_expr(self.map1 is not None):
            request1 = _load_index(req1 + token * 4)
        if cutlass.const_expr(self.map2 is not None):
            request2 = _load_index(req2 + token * 4)
        for i in cutlass.range(tid, count * BLOCK, THREADS, unroll=1):
            block = first + i // BLOCK
            j = block * BLOCK + i % BLOCK
            index = Int32(-1)
            if block < self.blocks1:
                index = _load_index(index1 + (token * stride1 + j) * 4)
                if cutlass.const_expr(self.map1 is not None):
                    index = self.physical(index, table1, request1, self.map1)
            else:
                if j < self.keys:
                    index = _load_index(
                        index2 + (token * stride2 + j - self.width1) * 4
                    )
                    if cutlass.const_expr(self.map2 is not None):
                        index = self.physical(index, table2, request2, self.map2)
            rows[i // BLOCK, i % BLOCK] = index

        target = staged + head * (Q_STRIDE // 2) + 8 * (tid % 32)
        store_words(target, words[:4], shared=True)
        store_words(target + 4, words[4:], shared=True)
        if tid < HEADS * 8:
            store_words(
                staged + rope_head * (Q_STRIDE // 2) + rope_dim // 2, rope, shared=True
            )
        q_peak = Uint32(0)
        for w in cutlass.range_constexpr(8):
            q_peak = _max_bits(q_peak, _abs_bf16_bits(words[w]))
        q_peak = _redux_max(q_peak)
        if lane == 0:
            peaks[warp] = _bits_float(q_peak)
        cute.arch.sync_threads()
        # Ping-pong groups: group g takes the CTA's blocks g, g + 2, ... The
        # first gather starts as soon as the rows are known.
        mine = (count - group + 1) // 2
        if mine > 0:
            self.gather(raw, rows, landed, group, 0, first, kv1, kv2, zero, gtid)

        # Warp gwarp multiplies latent chunk c = gwarp // 2 (one scale per
        # key) and RoPE dims 16 c.. for keys 32 (gwarp % 2)... Within a
        # 16-dim step, lane (row, quad) multiplies dims 4 quad..4 quad + 3 of
        # heads row and row + 8; the latent query is FP16, times a power of
        # two that puts its largest |q| in [2^14, 2^15).
        largest = Uint32(0)
        for w in cutlass.range_constexpr(GROUPS * WARPS):
            largest = _max_bits(largest, _float_bits_u(peaks[w]))
        exponent = Int32(largest >> 23) - 127
        exponent = cutlass.min(cutlass.max(exponent, Int32(-100)), Int32(100))
        q_scale = _bits_float(Uint32(127 + 14 - exponent) << 23)
        q_unscale = _bits_float(Uint32(127 - 14 + exponent) << 23)
        if largest == 0:
            q_scale = Float32(1.0)
            q_unscale = Float32(1.0)
        chunk, keyset = gwarp // 2, gwarp % 2
        qa = cute.make_rmem_tensor(cute.make_layout((9, 4)), Uint32)
        for i in cutlass.range_constexpr(9):
            dim = 128 * chunk + 16 * i + 4 * quad
            if cutlass.const_expr(self.nvfp4):
                # A lane's 4 bytes hold 8 dims: steps 2 j and 2 j + 1 take
                # their first and last 4.
                dim = 128 * chunk + 32 * (i // 2) + 8 * quad + 4 * (i % 2)
            if i == 8:
                dim = LATENT + 16 * chunk + 4 * quad
            # Transposed, the fragments of heads `row + 8` are never used.
            halves = [
                load_words(
                    staged + (row + 8 * h) * (Q_STRIDE // 2) + dim // 2, shared=True
                )
                for h in range(1 if self.transposed else 2)
            ]
            for h in cutlass.range_constexpr(0, 4, 2 if self.transposed else 1):
                word = halves[h % 2][h // 2]
                if i < 8:
                    word = _bf16x2_to_f16x2(word, q_scale)
                qa[i, h] = word
        # The query's stage is rewritten by a later gather (the async proxy).
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()

        acc = zeros((8, 4), Float32)
        reference = Float32(0.0)  # the power of two acc is in units of
        s_head = gtid // 16  # the head this thread's softmax is for
        for b in cutlass.range(mine, unroll=1):
            cute.arch.mbarrier_wait(
                landed.iterator + group * STAGES + b % STAGES, (b // STAGES) % 2
            )
            # This thread's reads of the stage the next gather rewrites come
            # before that (async proxy) write.
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.barrier(barrier_id=1 + group, number_of_threads=GROUP_THREADS)
            # Every thread is done with block b - 1: its stage takes b + 1.
            if b + 1 < mine:
                self.gather(
                    raw, rows, landed, group, b + 1, first, kv1, kv2, zero, gtid
                )
            block = 2 * b + group
            stage = raw.iterator + (group * STAGES + b % STAGES) * BLOCK * rb

            if cutlass.const_expr(self.transposed):
                # S^T = K Q^T: M is 16 keys (rows `row` and `row + 8` of the
                # tile), N the 8 live heads (column `row`), the same 16-dim
                # k-steps with the same dims per k slot as below, so every
                # (head, key) sum is the same MMA chain: half the MMAs.
                top = Float32(0.0)
                for m in cutlass.range_constexpr(2):
                    t_latent = zeros((1, 4), Float32)
                    t_rope = zeros((1, 4), Float32)
                    keys = [32 * keyset + 16 * m + row + 8 * r for r in range(2)]
                    pair = [(Uint32(0),) * 4] * 2
                    for i in cutlass.range_constexpr(9):
                        b_q = (qa[i, 0], qa[i, 2])
                        if i == 8:
                            if cutlass.const_expr(self.nvfp4):
                                ka, kb = [
                                    _e4m3x4_to_bf16(
                                        load_words(
                                            stage + keys[r] * rb + NVFP4_ROPE
                                            + 16 * chunk + 4 * quad,
                                            count=1, shared=True,
                                        )[0]
                                    )
                                    for r in range(2)
                                ]  # fmt: skip
                            else:
                                ka, kb = [
                                    load_words(
                                        stage + keys[r] * rb + LATENT + 16
                                        + 2 * (16 * chunk + 4 * quad),
                                        shared=True,
                                    )
                                    for r in range(2)
                                ]  # fmt: skip
                            mma_into(
                                t_rope[0, None], (ka[0], kb[0], ka[1], kb[1]), b_q,
                                bf16=True,
                            )  # fmt: skip
                        else:
                            if cutlass.const_expr(self.nvfp4):
                                if cutlass.const_expr(i % 2 == 0):
                                    index = 8 * chunk + 2 * (i // 2) + quad // 2
                                    for r in cutlass.range_constexpr(2):
                                        key_row = stage + keys[r] * rb
                                        pair[r] = _e2m1x8_to_f16(
                                            load_words(
                                                key_row + 64 * chunk + 16 * (i // 2)
                                                + 4 * quad,
                                                count=1, shared=True,
                                            )[0],
                                            load_words(
                                                key_row + _nvfp4_scale_byte(index),
                                                count=1, shared=True,
                                                word_type="u8",
                                            )[0],
                                        )  # fmt: skip
                                ka = pair[0][2 * (i % 2) : 2 * (i % 2) + 2]
                                kb = pair[1][2 * (i % 2) : 2 * (i % 2) + 2]
                            else:
                                ka, kb = [
                                    _e4m3x4_to_f16(
                                        load_words(
                                            stage + keys[r] * rb + 128 * chunk
                                            + 16 * i + 4 * quad,
                                            count=1, shared=True,
                                        )[0]
                                    )
                                    for r in range(2)
                                ]  # fmt: skip
                            mma_into(
                                t_latent[0, None], (ka[0], kb[0], ka[1], kb[1]), b_q
                            )
                    for r in cutlass.range_constexpr(2):
                        key_scale_r = Float32(1.0)
                        if cutlass.const_expr(not self.nvfp4):
                            key_scale_r = load_words(
                                stage + keys[r] * rb + LATENT + 4 * chunk, count=1,
                                shared=True, result_type=Float32, word_type="f32",
                            )[0]  # fmt: skip
                        top = cute.arch.fmax(top, key_scale_r)
                        if quad == 0:
                            store_words(
                                key_scale.iterator
                                + (group * 4 + chunk) * BLOCK
                                + keys[r],
                                [_float_bits_u(key_scale_r)],
                                shared=True,
                            )
                        for e in cutlass.range_constexpr(2):
                            value = (
                                t_latent[0, 2 * r + e] * (key_scale_r * q_unscale)
                                + t_rope[0, 2 * r + e]
                            )
                            store_words(
                                partial.iterator
                                + ((group * 4 + chunk) * HEADS + 2 * quad + e)
                                * PART_STRIDE
                                + keys[r],
                                [_float_bits_u(value)],
                                shared=True,
                            )
            else:
                # S = Q K^T: the chunk's latent in FP16 times its scale, plus RoPE.
                s_latent = zeros((4, 4), Float32)
                s_rope = zeros((4, 4), Float32)
                pairs = [(Uint32(0),) * 4] * 4
                for i in cutlass.range_constexpr(9):
                    a = tuple(qa[i, h] for h in range(4))
                    for n in cutlass.range_constexpr(4):
                        key_row = stage + (32 * keyset + 8 * n + row) * rb
                        if i == 8:
                            if cutlass.const_expr(self.nvfp4):
                                (word,) = load_words(
                                    key_row + NVFP4_ROPE + 16 * chunk + 4 * quad,
                                    count=1, shared=True,
                                )  # fmt: skip
                                kb = _e4m3x4_to_bf16(word)
                            else:
                                kb = load_words(
                                    key_row + LATENT + 16 + 2 * (16 * chunk + 4 * quad),
                                    shared=True,
                                )
                            mma_into(s_rope[n, None], a, kb, bf16=True)
                        elif cutlass.const_expr(self.nvfp4):
                            if cutlass.const_expr(i % 2 == 0):
                                index = 8 * chunk + 2 * (i // 2) + quad // 2
                                pairs[n] = _e2m1x8_to_f16(
                                    load_words(
                                        key_row + 64 * chunk + 16 * (i // 2) + 4 * quad,
                                        count=1, shared=True,
                                    )[0],
                                    load_words(
                                        key_row + _nvfp4_scale_byte(index),
                                        count=1, shared=True, word_type="u8",
                                    )[0],
                                )  # fmt: skip
                            mma_into(
                                s_latent[n, None],
                                a,
                                pairs[n][2 * (i % 2) : 2 * (i % 2) + 2],
                            )
                        else:
                            (word,) = load_words(
                                key_row + 128 * chunk + 16 * i + 4 * quad,
                                count=1,
                                shared=True,
                            )
                            mma_into(s_latent[n, None], a, _e4m3x4_to_f16(word))
                top = Float32(0.0)
                for n in cutlass.range_constexpr(4):
                    column = 32 * keyset + 8 * n + 2 * quad
                    key_scales = [Float32(1.0), Float32(1.0)]
                    if cutlass.const_expr(not self.nvfp4):
                        key_scales = [
                            load_words(
                                stage + (column + e) * rb + LATENT + 4 * chunk,
                                count=1, shared=True, result_type=Float32,
                                word_type="f32",
                            )[0]
                            for e in range(2)
                        ]  # fmt: skip
                    top = cute.arch.fmax(
                        top, cute.arch.fmax(key_scales[0], key_scales[1])
                    )
                    if row == 0:
                        store_words(
                            key_scale.iterator + (group * 4 + chunk) * BLOCK + column,
                            [_float_bits_u(v) for v in key_scales],
                            shared=True,
                        )
                    for h in cutlass.range_constexpr(2):
                        values = [
                            s_latent[n, 2 * h + e] * (key_scales[e] * q_unscale)
                            + s_rope[n, 2 * h + e]
                            for e in range(2)
                        ]
                        store_words(
                            partial.iterator
                            + ((group * 4 + chunk) * HEADS + row + 8 * h) * PART_STRIDE
                            + column,
                            [_float_bits_u(v) for v in values],
                            shared=True,
                        )
            top = _bits_float(_redux_max(_float_bits_u(top)))
            if lane == 0:
                chunk_top[group, chunk, keyset] = top
            cute.arch.barrier(barrier_id=1 + group, number_of_threads=GROUP_THREADS)

            # Online softmax in the log2 domain; the padding heads' warps of
            # the transposed layout skip it.
            if cutlass.const_expr(self.transposed):
                if s_head < self.live:
                    self.softmax(
                        partial, probs, key_scale, chunk_top, rows, row_max, row_sum,
                        rescale, group, block, gtid,
                    )  # fmt: skip
            else:
                self.softmax(
                    partial, probs, key_scale, chunk_top, rows, row_max, row_sum,
                    rescale, group, block, gtid,
                )  # fmt: skip
            cute.arch.barrier(barrier_id=1 + group, number_of_threads=GROUP_THREADS)

            # O += P V over dims 64 gwarp + 8 row + j (n-tile j), in units of
            # the chunk's block reference scale.
            top = cute.arch.fmax(chunk_top[group, chunk, 0], chunk_top[group, chunk, 1])
            ratio = Float32(1.0)
            if top > Float32(0.0):
                if reference > Float32(0.0):
                    ratio = reference * self._scale_reciprocal(top)
                reference = top
            alphas = (rescale[group, row] * ratio, rescale[group, row + 8] * ratio)
            if cutlass.const_expr(self.transposed):
                # O^T = V^T P^T: M is 16 dims, N the 8 live heads, k the same
                # 16 keys per step. acc[t, 2 r + hh] is dim 64 gwarp + 8 row +
                # 2 t + r of head 2 quad + hh.
                alphas = (
                    rescale[group, 2 * quad] * ratio,
                    rescale[group, 2 * quad + 1] * ratio,
                )
                for e in cutlass.range_constexpr(4):
                    for n in cutlass.range_constexpr(4):
                        acc[n, e] = acc[n, e] * alphas[e % 2]
            else:
                for e in cutlass.range_constexpr(4):
                    for n in cutlass.range_constexpr(8):
                        acc[n, e] = acc[n, e] * alphas[e // 2]
            matrix, r8 = lane // 8, lane % 8
            for kk in cutlass.range_constexpr(4):
                vb: list[Any] = [[None, None], [None, None]]
                for f in cutlass.range_constexpr(2):
                    pairs = []
                    if cutlass.const_expr(self.nvfp4):
                        # Dims 64 gwarp + 8 row.. of the two keys (scale
                        # 4 gwarp + row // 2), paired per dim.
                        per_key = []
                        for e in cutlass.range_constexpr(2):
                            key_row = stage + (16 * kk + 2 * quad + e + 8 * f) * rb
                            per_key.append(
                                _e2m1x8_to_f16(
                                    load_words(
                                        key_row + 32 * gwarp + 4 * row,
                                        count=1, shared=True,
                                    )[0],
                                    load_words(
                                        key_row
                                        + _nvfp4_scale_byte(4 * gwarp + row // 2),
                                        count=1, shared=True, word_type="u8",
                                    )[0],
                                )
                            )  # fmt: skip
                        for w in cutlass.range_constexpr(4):
                            for sel in (0x5410, 0x7632):
                                pairs.append(_prmt(per_key[0][w], per_key[1][w], sel))
                    else:
                        vwords = [
                            load_words(
                                stage
                                + (16 * kk + 2 * quad + e + 8 * f) * rb
                                + 64 * gwarp
                                + 8 * row,
                                shared=True,
                            )
                            for e in range(2)
                        ]
                        for half in cutlass.range_constexpr(2):
                            for sel in (0x5140, 0x7362):
                                pairs += list(
                                    _e4m3x4_to_f16(
                                        _prmt(vwords[0][half], vwords[1][half], sel)
                                    )
                                )
                    vb[f] = pairs
                if cutlass.const_expr(self.transposed):
                    # Tile t's rows are dims 2 t and 2 t + 1 of the lane's 8.
                    p_row = (
                        probs.iterator
                        + ((group * 4 + chunk) * HEADS + row) * (P_STRIDE // 2)
                        + 8 * kk
                        + quad
                    )
                    b_p = (
                        load_words(p_row, count=1, shared=True)[0],
                        load_words(p_row + 4, count=1, shared=True)[0],
                    )
                    for t in cutlass.range_constexpr(4):
                        v0, v1 = vb[0][2 * t : 2 * t + 2], vb[1][2 * t : 2 * t + 2]
                        mma_into(acc[t, None], (v0[0], v0[1], v1[0], v1[1]), b_p)
                else:
                    a = ldmatrix(
                        cute.recast_ptr(probs.iterator, dtype=Uint8)
                        + (
                            ((group * 4 + chunk) * HEADS + r8 + 8 * (matrix % 2))
                            * P_STRIDE
                            + 16 * kk
                            + 8 * (matrix // 2)
                        )
                        * 2
                    )
                    for n in cutlass.range_constexpr(8):
                        mma_into(acc[n, None], a, (vb[0][n], vb[1][n]))

        width = self.width
        first_dim = _first_dim(split, self.splits)
        sources = self.sources
        received = cute.recast_ptr(raw.iterator, dtype=Float32)
        if cutlass.const_expr(self.spare_stage):
            received = cute.recast_ptr(
                raw.iterator + (GROUPS * STAGES - 1) * BLOCK * rb, dtype=Float32
            )
        stats = received + sources * HEADS * width  # [source][max, sum][head]
        source = split * GROUPS + group
        pushing = True
        scaled = reference
        if cutlass.const_expr(self.merge):
            # Group 1 hands its partial output to group 0 (warp gwarp holds
            # the same dims in both), which merges the two: half the bytes
            # to push.
            source = split
            pushing = group == 0
            scaled = Float32(1.0)
            handoff = cute.recast_ptr(raw.iterator, dtype=Float32) + 64 * 1024 // 4
            references = handoff + WARPS * 32 * 32
            cute.arch.sync_threads()
            slot = handoff + (gwarp * 32 + lane) * 32
            # Transposed, acc has four tiles of four values.
            held = 16 if self.transposed else 32
            if group == 1:
                for k in cutlass.range_constexpr(0, held, 4):
                    store_words(
                        slot + k,
                        [
                            _float_bits_u(acc[(k + j) // 4, (k + j) % 4])
                            for j in range(4)
                        ],
                        shared=True,
                    )
                if lane == 0:
                    references[gwarp] = reference
            cute.arch.sync_threads()
            if group == 0:
                factors = []
                for h in cutlass.range_constexpr(2):
                    m0, m1 = row_max[0, row + 8 * h], row_max[1, row + 8 * h]
                    if cutlass.const_expr(self.transposed):
                        m0, m1 = row_max[0, 2 * quad + h], row_max[1, 2 * quad + h]
                    base = cute.arch.fmax(m0, m1)
                    if base == Float32(-math.inf):
                        base = Float32(0.0)
                    factors.append(
                        (
                            _exp2(m0 - base) * reference,
                            _exp2(m1 - base) * references[gwarp],
                        )
                    )
                for k in cutlass.range_constexpr(0, held, 4):
                    other = load_words(
                        slot + k, count=4, shared=True, result_type=Float32,
                        word_type="f32",
                    )  # fmt: skip
                    for j in cutlass.range_constexpr(4):
                        n, e = (k + j) // 4, (k + j) % 4
                        f0, f1 = factors[e // 2]
                        if cutlass.const_expr(self.transposed):
                            f0, f1 = factors[e % 2]
                        acc[n, e] = acc[n, e] * f0 + other[j] * f1
        # The partial outputs are pushed, by dims, into the shared memory of
        # the CTA that reduces them, and the maxima and sums into every
        # CTA's: once every CTA is done with its stages, or at once into the
        # spare stage.
        if cutlass.const_expr(self.spare_stage):
            cute.arch.sync_threads()
        else:
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
        # Both groups' maxima and sums are final here (the barrier is also
        # one over this CTA's threads).
        partial_max = Float32(0.0)
        partial_sum = Float32(0.0)
        if cutlass.const_expr(self.merge):
            if tid < HEADS:
                m0, m1 = row_max[0, tid], row_max[1, tid]
                partial_max = cute.arch.fmax(m0, m1)
                base = partial_max
                if base == Float32(-math.inf):
                    base = Float32(0.0)
                partial_sum = row_sum[0, tid] * _exp2(m0 - base)
                partial_sum = partial_sum + row_sum[1, tid] * _exp2(m1 - base)
        else:
            if tid < GROUPS * HEADS:
                partial_max = row_max[tid // HEADS, tid % HEADS]
                partial_sum = row_sum[tid // HEADS, tid % HEADS]
        if pushing:
            # Lane (row, quad) holds dims 64 gwarp + 16 quad + 8 e + n of
            # heads row (acc[n, e]) and row + 8 (acc[n, 2 + e]).
            start = 64 * gwarp + 16 * quad
            if cutlass.const_expr(self.transposed):
                start = 64 * gwarp + 8 * row
            owner = start // width
            if cutlass.const_expr(self.transposed):
                # Lane (row, quad) holds dims 64 gwarp + 8 row + 2 t + r of
                # heads 2 quad + hh (acc[t, 2 r + hh]).
                owner = (self.splits * (8 * gwarp + row + 1) - 1) // (LATENT // 8)
                for hh in cutlass.range_constexpr(2):
                    offset = (source * HEADS + 2 * quad + hh) * width
                    offset = offset + start - _first_dim(owner, self.splits)
                    for c in cutlass.range_constexpr(2):
                        dims = [4 * c + k for k in range(4)]
                        _push4(
                            shared_address(received + offset + 4 * c),
                            owner,
                            [acc[d // 2, 2 * (d % 2) + hh] * scaled for d in dims],
                        )
            heads_as_m = 0 if self.transposed else self.live // 8
            for h in cutlass.range_constexpr(heads_as_m):
                offset = (source * HEADS + row + 8 * h) * width + start - owner * width
                for c in cutlass.range_constexpr(4):
                    _push4(
                        shared_address(received + offset + 4 * c),
                        owner,
                        [
                            acc[(4 * c + k) % 8, 2 * h + (4 * c + k) // 8] * scaled
                            for k in range(4)
                        ],
                    )
        if tid < sources // self.splits * HEADS and tid % HEADS < self.live:
            here = (split * (sources // self.splits) * 2 + tid // HEADS * 2) * HEADS
            here = here + tid % HEADS
            for peer in cutlass.range_constexpr(self.splits):
                _push(shared_address(stats + here), peer, partial_max)
                _push(shared_address(stats + here + HEADS), peer, partial_sum)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()

        if tid < self.live:
            maxima = [stats[(i * 2) * HEADS + tid] for i in range(sources)]
            totals = [stats[(i * 2 + 1) * HEADS + tid] for i in range(sources)]
            peak = maxima[0]
            for i in cutlass.range_constexpr(1, sources):
                peak = cute.arch.fmax(peak, maxima[i])
            base = peak
            if peak == Float32(-math.inf):
                base = Float32(0.0)
            factors = [_exp2(m - base) for m in maxima]
            norm = Float32(0.0)
            for i in cutlass.range_constexpr(sources):
                norm = norm + totals[i] * factors[i]
            inverse = Float32(0.0)
            if norm > Float32(0.0):
                inverse = Float32(1.0) / norm
            if cutlass.const_expr(self.parts > 1):
                # This part's log2 sum, for the threads that swap its values;
                # a NaN is made the quiet NaN no empty slot holds.
                total = Float32(-math.inf)
                if norm > Float32(0.0):
                    total = peak + _log2(norm)
                if total != total:
                    total = _bits_float(Uint32(0x7FC00000))
                peaks[tid] = total
            for i in cutlass.range_constexpr(sources):
                coef[i, tid] = factors[i] * inverse
            if cutlass.const_expr(self.parts == 1):  # noqa: SIM102
                if split == 0:
                    value = Float32(-math.inf)
                    if norm > Float32(0.0):
                        value = (peak + _log2(norm)) * Float32(LN2)
                    lse_row = (token * self.head_groups + head_group) * HEADS
                    _store_f32(lse + (lse_row + tid) * 4, value)
        cute.arch.sync_threads()

        o_token, o_head = self.out_strides
        if cutlass.const_expr(self.parts > 1):
            self.merge_two(
                received, coef, peaks, scratch, out, lse, token, part, split, tid
            )
        else:
            dims = _first_dim(split + 1, self.splits) - first_dim
            for e in cutlass.range_constexpr(0, self.live * width, 2 * THREADS):
                if e + 2 * tid < self.live * width:
                    head, dim = (e + 2 * tid) // width, (e + 2 * tid) % width
                    if cutlass.const_expr(self.even):
                        self.write(received, coef, out, token, head, first_dim, dim)
                    else:
                        if dim < dims:
                            self.write(received, coef, out, token, head, first_dim, dim)

    @cute.jit
    def write(self, received, coef, out, token, head, first_dim, dim):
        """Dims `dim`, `dim + 1` of this CTA's run for `head`: the sources'
        values merged by their coefficients, as BF16."""
        pair = [Float32(0.0), Float32(0.0)]
        for i in cutlass.range_constexpr(self.sources):
            values = load_words(
                received + (i * HEADS + head) * self.width + dim, shared=True,
                result_type=Float32, word_type="f32",
            )  # fmt: skip
            for j in cutlass.range_constexpr(2):
                pair[j] = pair[j] + coef[i, head] * values[j]
        o_token, o_head = self.out_strides
        _store_bf16x2(
            out + (token * o_token + head * o_head + first_dim + dim) * 2,
            pair[0],
            pair[1],
        )

    @cute.jit
    def merge_two(
        self, received, coef, peaks, scratch, out, lse, token, part, split, tid
    ):
        """Each of this CTA's (normalized) values is swapped, with its part's
        log2 sum, into the value's slot of `scratch`; whichever part finds
        the other's there merges the two (in part order) and empties the slot."""
        live, sources = self.live, self.sources
        width = LATENT // self.splits
        o_token, o_head = self.out_strides
        for e in cutlass.range_constexpr(0, live * width, 2 * THREADS):
            if e + 2 * tid < live * width:
                head, dim = (e + 2 * tid) // width, (e + 2 * tid) % width
                pair = [Float32(0.0), Float32(0.0)]
                for i in cutlass.range_constexpr(sources):
                    values = load_words(
                        received + (i * HEADS + head) * width + dim, shared=True,
                        result_type=Float32, word_type="f32",
                    )  # fmt: skip
                    for j in cutlass.range_constexpr(2):
                        pair[j] = pair[j] + coef[i, head] * values[j]
                own = peaks[head]
                at = (token * live + head) * LATENT + split * width + dim
                got = [
                    _exchange(scratch + Int64(at + j) * 8, pair[j], own)
                    for j in range(2)
                ]
                for j in cutlass.range_constexpr(2):
                    if got[j] != Int64(EMPTY_SLOT):
                        value, other = _halves(got[j])
                        v0, l0, v1, l1 = pair[j], own, value, other
                        if part == 1:
                            v0, l0, v1, l1 = value, other, pair[j], own
                        peak = cute.arch.fmax(l0, l1)
                        base = peak
                        if peak == Float32(-math.inf):
                            base = Float32(0.0)
                        f0, f1 = _exp2(l0 - base), _exp2(l1 - base)
                        norm = f0 + f1
                        inverse = Float32(0.0)
                        if norm > Float32(0.0):
                            inverse = Float32(1.0) / norm
                        _store_bf16(
                            out
                            + (
                                token * o_token
                                + head * o_head
                                + split * width
                                + dim
                                + j
                            )
                            * 2,
                            (v0 * f0 + v1 * f1) * inverse,
                        )
                        if (split * width + dim + j) == 0:
                            total = Float32(-math.inf)
                            if norm > Float32(0.0):
                                total = (peak + _log2(norm)) * Float32(LN2)
                            _store_f32(lse + (token * HEADS + head) * 4, total)
                        _store_i64(scratch + Int64(at + j) * 8, EMPTY_SLOT)

    @cute.jit
    def softmax(
        self, partial, probs, key_scale, chunk_top, rows, row_max, row_sum, rescale,
        group, block, gtid,
    ):  # fmt: skip
        """One block's online softmax (log2 domain) for this thread's head
        `gtid // 16` and keys `4 (gtid % 16)..`: P into `probs`, the running
        maximum, sum and rescale factor into their rows."""
        s_head, s_keys = gtid // 16, 4 * (gtid % 16)
        logits = [Float32(0.0)] * 4
        for c in cutlass.range_constexpr(4):
            got = _f32x4(
                partial.iterator
                + ((group * 4 + c) * HEADS + s_head) * PART_STRIDE
                + s_keys
            )
            for e in cutlass.range_constexpr(4):
                logits[e] = logits[e] + got[e]
        scales = [
            _f32x4(key_scale.iterator + (group * 4 + c) * BLOCK + s_keys)
            for c in range(4)
        ]
        block_max = Float32(-math.inf)
        for e in cutlass.range_constexpr(4):
            logits[e] = logits[e] * Float32(self.scale_log2)
            if rows[block, s_keys + e] < 0:
                logits[e] = Float32(-math.inf)
            block_max = cute.arch.fmax(block_max, logits[e])
        for shift in cutlass.range_constexpr(4):
            block_max = cute.arch.fmax(
                block_max, cute.arch.shuffle_sync_bfly(block_max, 8 >> shift)
            )
        previous = row_max[group, s_head]
        new_max = cute.arch.fmax(previous, block_max)
        base = new_max
        if new_max == Float32(-math.inf):
            base = Float32(0.0)
        total = Float32(0.0)
        p = [Float32(0.0)] * 4
        for e in cutlass.range_constexpr(4):
            p[e] = _exp2(logits[e] - base)
            total = total + p[e]
        for shift in cutlass.range_constexpr(4):
            total = total + cute.arch.shuffle_sync_bfly(total, 8 >> shift)
        alpha = _exp2(previous - base)
        # P of chunk c carries each key's scale relative to the block's
        # largest, so it stays in [0, 1].
        for c in cutlass.range_constexpr(4):
            inverse = self._scale_reciprocal(
                cute.arch.fmax(chunk_top[group, c, 0], chunk_top[group, c, 1])
            )
            values = [p[e] * (scales[c][e] * inverse) for e in range(4)]
            store_words(
                probs.iterator
                + ((group * 4 + c) * HEADS + s_head) * (P_STRIDE // 2)
                + s_keys // 2,
                [_pack_f16(values[0], values[1]), _pack_f16(values[2], values[3])],
                shared=True,
            )
        if gtid % 16 == 0:
            row_sum[group, s_head] = row_sum[group, s_head] * alpha + total
            row_max[group, s_head] = new_max
            rescale[group, s_head] = alpha

    @cute.jit
    def _scale_reciprocal(self, value: Float32) -> Float32:
        if cutlass.const_expr(self.kv_scale_is_pow2):
            result = _pow2_reciprocal(value)
        else:
            result = Float32(0.0)
            if value > Float32(0.0):
                result = rcp_rn(value)
        return result

    @cute.jit
    def physical(self, index: Int32, table: Int64, request: Int32, mapping):
        """The cache row of logical `index` (-1 when masked or past the
        request's block table)."""
        block_size, stride_rows, table_stride, blocks = mapping
        result = Int32(-1)
        if index >= 0:
            block = index // block_size
            if block < blocks:
                entry = _load_index(table + (Int64(request) * table_stride + block) * 4)
                result = entry * stride_rows + index % block_size
        return result

    @cute.jit
    def gather(self, raw, rows, landed, group, b, first, kv1, kv2, zero, gtid):
        """Bulk-copy the 656-byte rows of the group's block `b` (the CTA's
        block `2 b + group`) into its stage, one row per copy; -1 rows copy
        the zero row."""
        block = 2 * b + group
        base = kv1
        if first + block >= self.blocks1:
            base = kv2
        rb = self.row_bytes
        stage = raw.iterator + (group * STAGES + b % STAGES) * BLOCK * rb
        barrier = landed.iterator + group * STAGES + b % STAGES
        if gtid == 0:
            cute.arch.mbarrier_arrive_and_expect_tx(barrier, BLOCK * rb)
        # A warp issues its bulk copies one lane at a time: eight per warp.
        lane = gtid % 32
        if lane < BLOCK // WARPS:
            k = lane * WARPS + gtid // 32
            index = rows[block, k]
            source = zero
            if index >= 0:
                source = base + Int64(index) * rb
            copy = _bulk_copy_nvfp4 if self.nvfp4 else _bulk_copy
            copy(shared_address(stage + k * rb), source, shared_address(barrier))


_compiled: dict[tuple, Any] = {}
_zero_rows: dict[torch.device, torch.Tensor] = {}
_active_clusters: dict[int, dict[int, int]] = {}
_slots: dict[tuple[torch.device, int], torch.Tensor] = {}


def _exchange_slots(device: torch.device) -> torch.Tensor:
    """A 64-bit slot per (token, live head, dim) for the current stream's
    launches (launches of one stream are ordered), empty between calls."""
    key = (device, torch.cuda.current_stream(device).cuda_stream)
    if key not in _slots:
        _slots[key] = torch.full(
            (PART_TOKENS * 8 * LATENT,), EMPTY_SLOT, dtype=torch.int64, device=device
        )
    return _slots[key]


def active_clusters() -> dict[int, int]:
    """Clusters of 1 to 8 and 16 CTAs of the current device that run at once
    (a CTA's shared memory takes an SM)."""
    device = torch.accelerator.current_device_index()
    if device not in _active_clusters:
        info = cutlass.utils.HardwareInfo()
        limits = {size: info.get_max_active_clusters(size) for size in CLUSTERS}
        limits[1] = torch.cuda.get_device_properties(device).multi_processor_count
        _active_clusters[device] = limits
    return _active_clusters[device]


def plan_for(
    tokens: int, live: int, limits: dict[int, int], blocks: int, row_bytes: int
) -> tuple[int, int]:
    """(CTAs per cluster, clusters per token) for `tokens` over `blocks` key
    blocks each: of the cluster sizes in `limits` (`active_clusters`) whose
    CTAs' shared memory holds their keys, the one whose waves of clusters take
    the least time, a wave about `CTA_BLOCKS` plus its CTAs' blocks. So the
    largest cluster of which every token's runs at once, unless more waves of
    smaller blocks per CTA are faster (GB200, 8 live heads, 80 tokens: two
    waves of 3-CTA clusters, 11 blocks a CTA, beat one wave of single CTAs, 32
    blocks a CTA). With 8 live heads,
    clusters of 3, 5, 6 and 7 CTAs, and two 4-CTA clusters per token (up to
    `PART_TOKENS`), are plans too. Clusters of an odd size that fill every
    slot of their waves cost `FULL_WAVE_BLOCKS` more per wave."""
    plans = [(size, 1) for size in limits if live == 8 or LATENT % size == 0]
    if live == 8 and tokens <= PART_TOKENS:
        plans.append((4, 2))
    fixed = CTA_BLOCKS if live == 8 else CTA_BLOCKS_16

    def cost(plan: tuple[int, int]) -> tuple[float, int, int]:
        splits, parts = plan
        clusters = tokens * parts
        waves = -(-clusters // limits[splits])
        part_blocks = -(-blocks // parts)
        most = -(-part_blocks // splits)  # blocks of the busiest CTA
        full = splits % 2 == 1 < splits and clusters % limits[splits] == 0
        wave = fixed + most + (FULL_WAVE_BLOCKS if full else 0)
        # On a tie, one cluster per token, then the fewer CTAs to reduce.
        return waves * wave, parts, splits

    fits = [
        (s, p) for s, p in plans if smem_bytes(s, blocks, p, row_bytes) <= SMEM_LIMIT
    ]
    return min(fits, key=cost)


def _zero_row(device: torch.device) -> torch.Tensor:
    """The row masked keys copy: zero codes, scales and RoPE."""
    if device not in _zero_rows:
        _zero_rows[device] = torch.zeros(ROW_BYTES, dtype=torch.uint8, device=device)
    return _zero_rows[device]


def sparse_decode(
    q: torch.Tensor,
    banks: list[tuple],
    scale: float,
    out: torch.Tensor,
    lse: torch.Tensor,
    splits: int | None = None,
    live_heads: int | None = None,
    parts: int | None = None,
    *,
    kv_scale_is_pow2: bool = True,
) -> None:
    """`out [T, H, 512]` (BF16) and `lse [T, H]` (FP32, natural log) of
    `q [T, H, 576]` (BF16 or FP8, H a multiple of 16, or 8 with `live_heads`
    8, where `out` and `lse` still have 16 head rows) over the keys of one or two
    `(kv, indices)` banks as one softmax: `kv` is a `fp8_ds_mla` cache
    whose rows are contiguous 656-byte records and `indices [T, width]`
    int32 row numbers into it (-1 masked). Each 16 heads are their own
    clusters. With `live_heads` (8, one group of 16) only that many leading
    heads are computed into `out` and `lse`; the rest are left unwritten.
    Set `kv_scale_is_pow2=False` for continuous FP32 cache scales.

    A bank may instead be `(kv, logical, (req_id, block_table, block_size,
    block_stride_rows))`: `logical [T, width]` token positions of each
    token's request (`req_id [T]`), mapped through `block_table` in the
    kernel as `triton_convert_req_index_to_global_index` maps them."""
    tokens, heads = q.shape[:2]
    fp8_q = q.dtype == torch.float8_e4m3fn
    assert fp8_q or q.dtype == torch.bfloat16
    # 8 live heads may come unpadded; `out` and `lse` keep the 16-head rows.
    assert heads % HEADS == 0 or (heads == live_heads == HEADS // 2)
    head_groups = max(1, heads // HEADS)
    assert q.shape[2] == DIM and q.stride(-1) == 1
    rows = head_groups * HEADS
    assert out.shape == (tokens, rows, LATENT) and out.stride(-1) == 1
    assert lse.is_contiguous() and lse.shape == (tokens, rows)
    assert 1 <= len(banks) <= 2
    maps: list[tuple | None] = []
    mapped: list[tuple[Int64, Int64]] = []
    for kv, index, *mapping in banks:
        assert kv.dtype == torch.uint8 and kv.stride(-1) == 1
        assert index.dtype == torch.int32 and index.stride(-1) == 1
        if mapping:
            req_id, table, block_size, stride_rows = mapping[0]
            assert req_id.dtype == table.dtype == torch.int32
            assert table.stride(-1) == 1
            maps.append((block_size, stride_rows, table.stride(0), table.shape[1]))
            mapped.append((Int64(req_id.data_ptr()), Int64(table.data_ptr())))
        else:
            maps.append(None)
            mapped.append((Int64(0), Int64(0)))
    if len(banks) == 1:
        maps.append(None)
        mapped.append((Int64(0), Int64(0)))
    kv1, index1 = banks[0][:2]
    kv2, index2 = banks[-1][:2]
    nvfp4 = kv1.shape[-1] == NVFP4_ROW_BYTES
    assert all(bank[0].shape[-1] == kv1.shape[-1] for bank in banks)
    assert kv1.shape[-1] in (ROW_BYTES, NVFP4_ROW_BYTES)
    widths = (index1.shape[-1], index2.shape[-1] if len(banks) == 2 else 0)
    live = live_heads or HEADS
    assert live == HEADS or (live == 8 and head_groups == 1)
    limits = active_clusters()
    blocks = -(-sum(widths) // BLOCK)
    row_bytes = NVFP4_ROW_BYTES if nvfp4 else ROW_BYTES
    if splits is None:
        # Given `parts`, the plan of 16 live heads (the same sums for 8).
        heads_planned = HEADS if parts else live
        plan = plan_for(tokens * head_groups, heads_planned, limits, blocks, row_bytes)
        splits, parts = plan[0], parts or plan[1]
    parts = parts or 1
    assert parts == 1 or tokens <= PART_TOKENS
    scratch = _exchange_slots(q.device).data_ptr() if parts == 2 else 0
    key = (
        splits, widths, q.stride()[:2], out.stride()[:2],
        (index1.stride(0), index2.stride(0)), scale, head_groups, live,
        tuple(maps), parts, kv_scale_is_pow2, nvfp4, fp8_q,
    )  # fmt: skip
    args = (
        Int64(q.data_ptr()), Int64(kv1.data_ptr()), Int64(kv2.data_ptr()),
        Int64(index1.data_ptr()), Int64(index2.data_ptr()), Int64(out.data_ptr()),
        Int64(lse.data_ptr()), Int64(_zero_row(q.device).data_ptr()), Int32(tokens),
        *mapped[0], *mapped[1], Int64(scratch),
    )  # fmt: skip
    st = stream(q.device)
    compiled = _compiled.get(key)
    if compiled is None:
        kernel = _Kernel(
            splits,
            widths,
            *key[2:4],
            key[4],
            scale,
            head_groups,
            live,
            key[8],
            parts,
            kv_scale_is_pow2=kv_scale_is_pow2,
            nvfp4=nvfp4,
            fp8_q=fp8_q,
        )
        compiled = _compiled[key] = cute.compile(kernel, *args, st)
    compiled(*args, st)


def flat_rows(kv_cache: torch.Tensor) -> torch.Tensor:
    """The cache's 656-byte rows, when every row is at 656-byte stride."""
    rows = kv_cache.view(torch.uint8)
    assert rows.shape[-1] == ROW_BYTES
    flat = rows.reshape(-1, ROW_BYTES)
    assert flat.data_ptr() == rows.data_ptr()
    return flat
