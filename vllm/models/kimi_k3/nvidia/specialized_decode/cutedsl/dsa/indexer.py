# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused decode indexer of a K3.1 DSA layer. TP (every rank scores the whole
context): the FP8 indexer query and head weights of the step's rows over the
paged FP8 indexer cache -> the exact top-k of every row as the physical KV rows
the sparse attention reads, compacted to a prefix, and their counts. Two
PDL-chained kernels replace the stock chain (DeepGEMM logits, FP32 upcast, top-k,
then the logical -> physical conversion on a side stream):

  IndexerScore   key-balanced persistent tcgen05 scorer: the 128-key tiles of
                 all requests are cut into equal ranges, one per SM, and one
                 [128 keys x q * 32] FP8 MMA per tile scores every verify row of
                 the request, so each key page is read once per step. The
                 epilogue rounds each head's relu(q . k) to BF16, sums the heads
                 with the BF16 head weights by BF16 FMAs (stock DeepGEMM
                 precision, see below), scales by the key's UE8M0 scale, and
                 stores the BF16 logits into a request-compact
                 scratch, and each 8 keys' largest (order-preserving 16-bit) key
                 into a scratch 1/8 its size. Requests whose rows all fit the
                 top-k are not scored.
  IndexerSelect  one CTA per row: the K-th largest of the row's 8-key maxima
                 bounds its K-th largest key from below, so only the keys of the
                 about K vectors at or above it are candidates; an exact radix
                 select over them (11-bit bins, then the low 5 bits) and one
                 ordered pass write the selected keys' physical rows in key
                 order. Ties at the threshold go to the lowest key indices, so
                 the result is deterministic. A row of at most `topk` keys
                 takes all of them without reading logits (the short-context
                 bypass).

Under DCP the scorer writes this rank's shard in DeepGEMM's logits layout and
(FusedIndexer.packs) the select writes the #63 merge's B' rows (run_dcp).

logits[t, k] = scale[k] * sum_h bf16(relu(q[t, h] . key[k])) * w[t, h] at stock's
precision (DeepGEMM SM100 paged MQA logits): each head's value rounded to BF16 and
accumulated by BF16 FMAs (two BF16x2 sums, then a BF16 add), on the FP8 query
with unit MX scales and the BF16 head weights that fold its scale (DsaIndex).

FP32 logits (FusedIndexer `logits_dtype` float32, the DEP decode's default: the
indexer's indexer_logits_dtype): FP32 head weights and the head sum at stock's FP32
precision (DeepGEMM's FP32 MQA logits: relu in FP32, two FP32 FMA chains over the
heads in order, their sum, the key's scale), 4 bytes a logit; each 8 keys' largest
as the high 16 bits of an order-preserving 32-bit key (order32_hi). The key scales
are applied inside a block-scaled MMA (kind::mxf8f6f4, DeepGEMM's MXFP8 MQA logits
instruction), so the epilogue reads none. The select is then IndexerSelect2
(select2.py), exact on the 32-bit keys (FP8 cache, TP layout).
"""

import functools
import os

import cutlass
import cutlass.cute as cute
import cutlass.pipeline
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32, Uint64
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import make_fake_stream

import vllm.envs as envs
from vllm.cute_utils import recast_val
from vllm.models.kimi_k3.nvidia.ops.dcp_topk_merge import index_planes, packed_row_words

from ..common.host import (
    dynamic_fake,
    dynamic_view,
    fake,
    prepare_shared_carveout,
    stream,
    to_cute,
)
from ..common.policy import batch_table, low_latency
from ..common.primitives import (
    asm,
    bits_float,
    copy_scale,
    fence_tmem,
    float_bits,
    load_words,
    shared_address,
    store_shared_words,
)
from .index import FP4_ENTRY, fp4_query_views, is_fp4_cache
from .topk_exchange import ll_push

PAGE = 64  # keys per indexer cache block
DIM = 128
HEADS = 32
TILE = 128  # keys per MMA tile (two pages)
ITEM_TILES = 16  # tiles per work item (the producer caches 32 page ids)
MAX_REQUESTS = 512  # tile prefix sum in shared memory
STAGES = 6
Q8_STAGES = 4  # FP8 key tiles in flight at q = 8 (fp8_stages)
# FP8 key tiles in flight of the FP32 scorer (the DEP decode): more memory-level
# parallelism than STAGES, with room left on the SM for a 32-token MlaAbsorb CTA
# (query_wide.absorb_tokens) beside it; 8 would leave none.
F32_STAGES = 7
FP4_STAGES = 12
EPI_GROUPS = 2  # TMEM accumulators, each tile's epilogue on one of them
# Epilogue warpgroups per accumulator, each taking a share of the tile's verify
# rows: the BF16 head sum (stock's FMA order) is latency bound, more warps hide it.
EPI_SPLIT = 1
EPI_WARPS = 4 * EPI_GROUPS * EPI_SPLIT
PRODUCER = EPI_WARPS
MMA_WARP = PRODUCER + 1
SCORE_THREADS = 32 * (MMA_WARP + 1)

# MXFP4 keys and query (FP4_ENTRY-byte indexer cache): 64-byte E2M1 rows (128B-
# aligned 64B-swizzled K-major operands), UE8M0 x4 words in TMEM (tcgen05.cp).
FP4_ROW = DIM // 2
FP4_TILE_BYTES = TILE * FP4_ROW
SF_CHUNK = 128  # scale words per tcgen05.cp (4 TMEM columns)
TMEM_COLUMNS = 512

SELECT_THREADS = 1024
SELECT_WARPS = SELECT_THREADS // 32
BINS = 2048  # first radix digit: the top 11 bits of the 16-bit key
LOW = 32  # second digit: the low 5 bits
UNROLL = 4  # 16-byte loads in flight per thread
# Vector maxima of a row kept in shared memory (32 KB: rows of up to 128K keys;
# longer rows read the rest from the scorer's scratch). The smaller allocation
# leaves L1 to the select's global reads (hot vectors, block table): GB300 q5
# MXFP4, select us at 65536 -> 16384: 32K R1 / R16 / R64 12.1 / 12.6 / 53.4 ->
# 11.7 / 12.0 / 51.4, 128K 16.9 / 19.4 / 62.3 -> 15.0 / 15.8 / 52.4 (512 or 256
# threads per CTA lose: 13-20 / 13-31 / 63-101).
TOPS = 16384
CANDIDATES = 6144  # keys at or above the bound (more: the exact fallback)
HOT = 4096  # vectors holding a candidate (more: the exact fallback)
FINE = 256  # candidate bins above the bound's bin (the last one open-ended)


# --------------------------------------------------------------------------
# PTX helpers
# --------------------------------------------------------------------------
@asm()
def bulk_g2s(dst, src, barrier, size):
    code = "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
    code += "[$0], [$1], $3, [$2];"
    return code, "r,l,r,r,~{memory}", (dst, src, barrier, Int32(size))


@asm()
def exit_thread():
    """End the calling thread (a CTA's threads call it together to end the CTA)."""
    return "exit;", "~{memory}", ()


@asm()
def store_b16(address, value):
    code = "{ .reg .b16 t; cvt.u16.u32 t, $1; st.global.b16 [$0], t; }"
    return code, "l,r,~{memory}", (Int64(address), Uint32(value))


@asm()
def store_b16_nc(address, value):
    """st.global.b16 without a memory clobber (the scorer's stores, read only by
    later kernels)."""
    code = "{ .reg .b16 t; cvt.u16.u32 t, $1; st.global.b16 [$0], t; }"
    return code, "l,r", (Int64(address), Uint32(value))


@asm()
def store_b32_nc(address, value):
    return "st.global.b32 [$0], $1;", "l,r", (Int64(address), Uint32(value))


@asm()
def shared_add(pointer, value):
    return "red.shared.add.u32 [$0], $1;", "r,r,~{memory}", (pointer, Uint32(value))


@asm()
def load_16b(address):
    """16 bytes (four words) of the scratch the scorer wrote."""
    code = "ld.global.v4.u32 {$0,$1,$2,$3}, [$4];"
    return code, "=r,=r,=r,=r,l,~{memory}", (Int64(address),), (Uint32,) * 4


@asm(Uint32)
def load_u16(address):
    return "ld.global.u16 $0, [$1];", "=r,l,~{memory}", (Int64(address),)


@asm(Int32)
def load_i32(address):
    return "ld.global.b32 $0, [$1];", "=r,l,~{memory}", (Int64(address),)


@cute.jit
def stride_pages(page, tensor):
    """The element offset of page `page` of `tensor` (mode 0), in 64 bits."""
    return Int64(page) * Int64(tensor.stride[0])


@cute.jit
def table_entry(table, r: Int32, column: Int32) -> Int32:
    """`table`: (address, row stride, width) of an int32 block table."""
    address, pitch, _ = table
    return load_i32(address + (Int64(r) * Int64(pitch) + Int64(column)) * 4)


@asm(Uint32, pure=True)
def relu_bf16x2(lo: Float32, hi: Float32):
    """BF16x2 (`lo` in the low half) of relu(x), round to nearest even (DeepGEMM's
    cvt_relu_bf16x2_f32)."""
    return "cvt.rn.relu.bf16x2.f32 $0, $2, $1;", "=r,f,f", (lo, hi)


@asm(Uint32, pure=True)
def fma_bf16x2(a: Uint32, b: Uint32, c: Uint32):
    """Return a * b + c on BF16x2, one rounding per lane (__hfma2)."""
    return "fma.rn.bf16x2 $0, $1, $2, $3;", "=r,r,r,r", (a, b, c)


@asm(Uint32, pure=True)
def add_bf16x2(a: Uint32, b: Uint32):
    """Return a + b on BF16x2 (__hadd2_rn)."""
    return "add.rn.bf16x2 $0, $1, $2;", "=r,r,r", (a, b)


@asm((Float32, Float32), pure=True)
def relu2_fma_x2(a0, a1, w0, w1, s0, s1):
    """DeepGEMM's FP32 head-sum step on a head pair (FP32 weights): (s0, s1) =
    fma.rn.f32x2(add.rn.f32x2(a, |a|), w, s); a + |a| = 2 relu(a), the 2 taken out
    once at the end (finish_f32)."""
    code = (
        "{ .reg .b64 a, b, w, s; .reg .b32 p, q, x, y; .reg .f32 u, v; "
        "abs.f32 u, $2; abs.f32 v, $3; mov.b32 p, $2; mov.b32 q, $3; "
        "mov.b32 x, u; mov.b32 y, v; mov.b64 a, {p, q}; mov.b64 b, {x, y}; "
        "add.rn.f32x2 a, a, b; mov.b32 p, $4; mov.b32 q, $5; mov.b64 w, {p, q}; "
        "mov.b32 p, $6; mov.b32 q, $7; mov.b64 s, {p, q}; fma.rn.f32x2 s, a, w, s; "
        "mov.b64 {p, q}, s; mov.b32 $0, p; mov.b32 $1, q; }"
    )
    operands = (a0, a1, w0, w1, s0, s1)
    return code, "=f,=f,f,f,f,f,f,f", tuple(Float32(x) for x in operands)


@asm(Float32, pure=True)
def finish_f32(s0, s1, s2, s3, c):
    """The row's FP32 logit from its two head-pair chains (s0, s1) and (s2, s3):
    DeepGEMM's __fadd2_rn(sum_0, sum_1), then (x + y) * 0.5; `c` = 0.5 times the
    key's power-of-two scale (DeepGEMM applies it in the MMA: the same bits, every
    step scaled exactly)."""
    code = (
        "{ .reg .f32 x, y, t; add.rn.f32 x, $1, $3; add.rn.f32 y, $2, $4; "
        "add.rn.f32 t, x, y; mul.rn.f32 $0, t, $5; }"
    )
    operands = (s0, s1, s2, s3, c)
    return code, "=f,f,f,f,f,f", tuple(Float32(x) for x in operands)


@asm(Uint32, pure=True)
def order32(bits):
    """Order-preserving 32-bit key of FP32 `bits` (a larger value, a larger key)."""
    code = (
        "{ .reg .b32 m; shr.s32 m, $1, 31; or.b32 m, m, 0x80000000; "
        "xor.b32 $0, $1, m; }"
    )
    return code, "=r,r", (Uint32(bits),)


@asm(Uint32, pure=True)
def order32_hi(bits):
    """The high 16 bits of order32(`bits`): the FP32 select's first-level key and the
    scorer's 8-key maxima."""
    code = (
        "{ .reg .b32 m; shr.s32 m, $1, 31; or.b32 m, m, 0x80000000; xor.b32 m, $1, m; "
        "shr.u32 $0, m, 16; }"
    )
    return code, "=r,r", (Uint32(bits),)


@cute.jit
def bf16_bits(x: Float32) -> Uint32:
    """FP32 -> BF16 bits, round to nearest even; -0 stored as +0."""
    u = Uint32(float_bits(x))
    rounded = (u + Uint32(0x7FFF) + ((u >> Uint32(16)) & Uint32(1))) >> Uint32(16)
    bits = rounded & Uint32(0xFFFF)
    if bits == Uint32(0x8000):
        bits = Uint32(0)
    return bits


def half(words, e):
    """BF16 element `e` of eight packed in four words."""
    return (words[e // 2] >> Uint32(16 * (e % 2))) & Uint32(0xFFFF)


@cute.jit
def order16(bits: Uint32) -> Uint32:
    """Order-preserving 16-bit key of BF16 `bits` (a larger value, a larger
    key)."""
    flip = Uint32(0x8000)
    if (bits & Uint32(0x8000)) != Uint32(0):
        flip = Uint32(0xFFFF)
    return bits ^ flip


@cute.jit
def warp_inclusive(value: Uint32, lane: Int32) -> Uint32:
    for i in cutlass.range_constexpr(5):
        up = cute.arch.shuffle_sync_up(value, offset=1 << i, mask_and_clamp=0)
        if lane >= Int32(1 << i):
            value += up
    return value


@asm(Uint32, pure=True)
def max_u16x2(a, b):
    return "max.u16x2 $0, $1, $2;", "=r,r,r", (Uint32(a), Uint32(b))


@asm()
def mma_mxf4(d, a, b, instruction, sfa, sfb, accumulate):
    """One block-scaled MXF4 tcgen05 MMA (K 64, UE8M0 per 32, DeepGEMM's FP4 MQA
    logits instruction); `accumulate` is a runtime flag."""
    words = (Uint32(v) for v in (instruction, sfa, sfb, accumulate))
    code = "{ .reg .pred p; setp.ne.b32 p,$6,0; tcgen05.mma.cta_group::1"
    code += ".kind::mxf4.block_scale.scale_vec::2X [$0],$1,$2,$3,[$4],[$5],p; }"
    return code, "r,l,l,r,r,r,r", (Uint32(d), Uint64(a), Uint64(b), *words)


@asm()
def mma_mxf8(d, a, b, instruction, sfa, sfb, accumulate):
    """One block-scaled MXF8 tcgen05 MMA (E4M3 x E4M3, K 32, one UE8M0 per 32 along
    K: DeepGEMM's MXFP8 MQA logits instruction); `accumulate` is a runtime flag."""
    words = (Uint32(v) for v in (instruction, sfa, sfb, accumulate))
    code = "{ .reg .pred p; setp.ne.b32 p,$6,0; tcgen05.mma.cta_group::1"
    code += ".kind::mxf8f6f4.block_scale.scale_vec::1X [$0],$1,$2,$3,[$4],[$5],p; }"
    return code, "r,l,l,r,r,r,r", (Uint32(d), Uint64(a), Uint64(b), *words)


def fp8_instruction(n: int, k: int) -> int:
    """MXF8F6F4 instruction descriptor: E4M3 A and B (K-major), FP32 D, UE8M0 scales,
    M 128, N `n`; K step `k` (32 values) reads scale byte k of A's and B's words."""
    return (n >> 3) << 17 | 1 << 23 | 8 << 24 | k << 29 | k << 4


@cute.jit
def sw128_desc(address: Uint32):
    """K-major 128B-swizzled operand descriptor (8-row groups 1024 B apart)."""
    value = Uint64((address & 262143) >> 4) | Uint64(1) << 46
    return value | Uint64(64) << 32 | Uint64(2) << 61


def fp4_instruction(n: int, k: int) -> int:
    """MXF4 instruction descriptor: E2M1 A and B (K-major), FP32 D, UE8M0 scales,
    M 128, N `n`; K step `k` of two reads scale bytes 2k, 2k + 1."""
    sf = 2 * k
    return 1 << 7 | 1 << 10 | (n >> 3) << 17 | 1 << 23 | 8 << 24 | sf << 29 | sf << 4


@cute.jit
def sw64_desc(address: Uint32):
    """K-major 64B-swizzled operand descriptor (8-row groups 512 B apart)."""
    value = Uint64((address & 262143) >> 4) | Uint64(1) << 46
    return value | Uint64(32) << 32 | Uint64(4) << 61


@cute.jit
def scale_desc(address: Uint32):
    """tcgen05.cp source: 32 rows of 16 B, unswizzled (8-row groups 128 B apart)."""
    return Uint64((address & 262143) >> 4) | Uint64(1) << 46 | Uint64(8) << 32


@cute.jit
def transpose_scales(words, chunk, lane):
    """In place, the 128 UE8M0 x4 words of rows 0..127 at `chunk` (Int32 smem
    tensor offset) into tcgen05.cp's 32x128b layout: lane l's 16 bytes are rows l,
    32 + l, 64 + l, 96 + l (TMEM columns 0..3 of lane l: rows c * 32 + l)."""
    values = [words[chunk + i * 32 + lane] for i in range(4)]
    cute.arch.sync_warp()
    address = words.iterator + chunk + lane * 4
    store_shared_words(address, tuple(Uint32(v) for v in values))


@cute.jit
def vector_keys(words, v: Int32, length: Int32):
    """The order-preserving keys of a vector's eight BF16 logits (two per word);
    keys at or past `length` are 0."""
    keys = []
    for i in cutlass.range_constexpr(4):
        w = words[i]
        flip = Uint32(0x80008000) | (
            ((w >> Uint32(15)) & Uint32(0x00010001)) * Uint32(0x7FFF)
        )
        keys.append(w ^ flip)
    if (v + 1) * 8 > length:
        for i in cutlass.range_constexpr(4):
            if v * 8 + 2 * i >= length:
                keys[i] = keys[i] & Uint32(0xFFFF0000)
            if v * 8 + 2 * i + 1 >= length:
                keys[i] = keys[i] & Uint32(0x0000FFFF)
    return keys


@cute.jit
def vector_max(keys) -> Uint32:
    m = max_u16x2(max_u16x2(keys[0], keys[1]), max_u16x2(keys[2], keys[3]))
    return cutlass.max(m & Uint32(0xFFFF), m >> Uint32(16))


@cute.jit
def fine_bin_of(key: Uint32, b0: Uint32) -> Uint32:
    """A candidate's 11-bit bin above the bound's `b0`; the keys FINE - 1 or
    more bins above share the last."""
    return cutlass.min((key >> Uint32(5)) - b0, Uint32(FINE - 1))


@cute.jit
def topdown(
    counts,
    bins: cutlass.Constexpr[int],
    need,
    info,
    slot: cutlass.Constexpr[int],
    scan,
    tid,
    warp,
    lane,
):
    """info[slot] = the bin where the counts summed from the top bin down reach
    `need`, info[slot + 1] = the count above it (unchanged when they never
    do)."""
    per = max(1, bins // SELECT_THREADS)
    top = bins - 1 - per * tid
    mine = Uint32(0)
    if top >= 0:
        for i in cutlass.range_constexpr(per):
            mine += counts[top - i]
    inclusive = warp_inclusive(mine, lane)
    if lane == 31:
        scan[warp] = inclusive
    cute.arch.sync_threads()
    prior, _ = warp_totals(scan, warp, lane)
    above = prior + inclusive - mine
    if above < need and above + mine >= need:
        running = above
        found = Int32(0)
        for i in cutlass.range_constexpr(per):
            count = counts[top - i]
            if found == 0 and running + count >= need:
                info[slot] = top - i
                info[slot + 1] = Int32(running)
                found = Int32(1)
            running += count
    cute.arch.sync_threads()


@cute.jit
def low_digit(count: Uint32, need: Uint32, lane: Int32):
    """Warp-wide over 32 bins (lane b holds bin b's `count`): the bin where the
    counts summed from bin 31 down reach `need`, and the count above it."""
    rev = cute.arch.shuffle_sync(count, 31 - lane)
    above = warp_inclusive(rev, lane) - rev  # the bins above bin 31 - lane
    hit = Int32(0)
    if above < need and above + rev >= need:
        hit = lane
    for i in cutlass.range_constexpr(5):  # one lane hits
        hit += cute.arch.shuffle_sync_bfly(hit, 1 << i)
    return Uint32(31) - Uint32(hit), cute.arch.shuffle_sync(above, hit)


@cute.jit
def warp_totals(scan, warp, lane):
    """(sum of `scan` over the warps before `warp`, sum over all): every
    warp scans the per-warp words itself."""
    x = Uint32(0)
    if lane < SELECT_WARPS:
        x = scan[lane]
    inclusive = warp_inclusive(x, lane)
    return (
        cute.arch.shuffle_sync(inclusive - x, warp),
        cute.arch.shuffle_sync(inclusive, 31),
    )


@cute.jit
def block_exclusive(value: Uint32, scan, warp, lane):
    """(exclusive prefix over the CTA's threads in order, total); `scan`:
    one word per warp."""
    inclusive = warp_inclusive(value, lane)
    if lane == 31:
        scan[warp] = inclusive
    cute.arch.sync_threads()
    prior, total = warp_totals(scan, warp, lane)
    cute.arch.sync_threads()
    return prior + inclusive - value, total


@cute.jit
def request_tiles(row_ends: cute.Tensor, r: Int32, q: cutlass.Constexpr[int], topk):
    """128-key tiles of request `r`; 0 when all its rows fit the top-k (its
    last row sees the most keys)."""
    end = row_ends[r * q + q - 1]
    tiles = Int32(0)
    if end > topk:
        tiles = (end + Int32(TILE - 1)) // Int32(TILE)
    return tiles


# --------------------------------------------------------------------------
# Scorer
# --------------------------------------------------------------------------
@cute.jit
def _first_request(start: cute.Tensor, requests: Int32, g: Int32) -> Int32:
    """The request whose tiles contain global tile `g` (binary search)."""
    lo = Int32(0)
    hi = requests
    while lo < hi:
        mid = (lo + hi) // 2
        if start[mid + 1] > g:
            hi = mid
        else:
            lo = mid + 1
    return lo


@cute.jit
def _next_item(start: cute.Tensor, requests: Int32, g: Int32, r: Int32, hi: Int32):
    """The work item at global tile `g` of request `r` (the CTA range ends at
    `hi`): (request, first key, tiles, next g, next r)."""
    r_end = start[r + 1]
    tiles = cutlass.min(cutlass.min(hi, r_end) - g, Int32(ITEM_TILES))
    k0 = (g - start[r]) * Int32(TILE)
    req = r
    g += tiles
    while r < requests and start[r + 1] <= g:
        r += 1
    return req, k0, tiles, g, r


def _mn_layout(t):
    """A tcgen05 accumulator as ((M), (N), stages)."""
    sh, sd = t.layout.shape, t.layout.stride
    new = cute.make_layout(
        ((sh[0][0], sh[1]), (sh[0][1], sh[2]), *sh[3:]),
        stride=((sd[0][0], sd[1]), (sd[0][1], sd[2]), *sd[3:]),
    )
    return cute.make_tensor(t.iterator, new)


def fp8_stages(q: int) -> int:
    """FP8 key tiles in flight per SM of a q-row scorer: fewer at q = 8, whose larger
    query and weight stages and one-accumulator epilogue run faster with them."""
    return Q8_STAGES if q == 8 else STAGES


def score_epilogue(q: int) -> tuple[int, int]:
    """(TMEM accumulators, epilogue warpgroups per accumulator) of a q-row scorer.
    At q = 8 (256 MMA columns a tile) one accumulator whose rows two warpgroups
    split hides the per-row BF16 head-sum chains; smaller q keep the
    double-buffered accumulators, faster there."""
    if q == 6:
        # DSpark k = 5 verify: two accumulators, each split over two warpgroups
        # (3 rows each); measured faster at q = 6, same logits bit for bit.
        return (2, 2)
    return (1, 2) if q == 8 else (EPI_GROUPS, EPI_SPLIT)


# TP8+DCP8 EP48 verification on 1408-row MLA pages. The same physical
# row count can represent different request counts at q=6 and q=8.
_EP48_PAGE1408_ROWS = {
    6: (6, 12, 18, 24, 30, 36, 42, 48, 54, 60, 66, 72, 78, 84, 90, 96),
    8: (8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128),
}

# EP48 k7 logical token rows with measured gains through the DCP query join.
_CROSS_SCORE_ROWS = (24, 32, 40, 48, 56, 64, 80, 88, 96, 104, 112, 120, 128)


@asm(Uint32, pure=True)
def summary_max(value):
    return "redux.sync.max.u32 $0,$1,0xffffffff;", "=r,r", (Uint32(value),)


@asm()
def publish_quad(address, lo_word, hi_word):
    return "st.global.v2.b32 [$0], {$1,$2};", "l,r,r", (
        Int64(address), Uint32(lo_word), Uint32(hi_word)
    )


class IndexerScore:
    """BF16 logits of `rows` rows (`q` per request) into the request-compact
    scratch: request r's rows are consecutive `tiles(r) * 128`-key rows starting
    at element `q * 128 * (tiles of the requests before r)`.

    `pitch` > 0 (DCP): DeepGEMM's paged MQA logits layout instead, row `t` at
    element `t * pitch` (key index = column; `pitch` a multiple of 512, so
    1 KiB rows), no vector maxima, and every request is scored (`topk` 0: a
    rank's share of the global top-k is unknown before the merge).

    `f32`: FP32 logits (4 bytes a key) from FP32 head weights (FP8 keys, the
    request-compact layout), the keys' UE8M0 scales applied in a block-scaled MMA
    (`bs8`; unit query scales) instead of by the epilogue."""

    def __init__(
        self,
        rows: int,
        q: int,
        ctas: int,
        topk: int,
        pitch: int = 0,
        fp4=False,
        f32=False,
        warp_schedule=False,
        cross_score=False,
    ):
        assert rows % q == 0 and 1 <= q <= 8 and rows // q <= MAX_REQUESTS
        assert pitch % 512 == 0 and not (pitch and topk)
        assert not (f32 and (fp4 or pitch)), "FP32 logits: FP8 keys, TP layout"
        self.rows, self.q, self.ctas, self.topk = rows, q, ctas, topk
        self.pitch, self.fp4, self.f32 = pitch, fp4, f32
        self.w_bytes = 4 if f32 else 2  # head weight bytes
        # One warp covers at most 16 requests. Slots 17..19 in the prefix
        # array then hold the tile bounds and the first nonempty request.
        self.warp_schedule = (
            warp_schedule
            and pitch > 0
            and not fp4
            and not f32
            and ctas == 152
            and q in (6, 8)
            and 1 <= rows // q <= 16
        )
        self.balance_tiles = (q, rows) in ((6, 42), (8, 40))
        self.prefetch = SCORE_PREFETCH and pitch > 0
        if f32:
            # The producer issues its first item's page ids and old-key tiles (whole
            # tiles before the first verify row's own key, which DsaIndex inserts)
            # before its PDL wait: issue order only.
            self.prefetch = True
        # K31_SCO (DCP, MXFP4): the tile schedule, SCO_STAGES key stages.
        self.sco = SCO and pitch > 0 and fp4
        self.defer_weights = self.sco
        self.paired_pages = False
        self.q_stages = 2
        # FP8 keys on block-scaled MMA (kind::mxf8f6f4): the epilogue reads no key
        # scale (power-of-two scales: the same logits bit for bit).
        self.bs8 = f32
        # The epilogue's TMEM accumulators and warpgroups per accumulator.
        self.epi_groups, self.epi_split = score_epilogue(q)
        self.epi_warps = 4 * self.epi_groups * self.epi_split
        self.producer = self.epi_warps
        self.mma_warp = self.producer + 1
        self.score_threads = 32 * (self.mma_warp + 1)
        # Key tiles in flight per SM (memory-level parallelism: ~100 KB keeps the
        # HBM busy): 12 MXFP4 tiles of 8.5 KB, 6 FP8 tiles of 16.5 KB.
        self.stages = FP4_STAGES if fp4 else fp8_stages(q)
        if f32:
            self.stages = F32_STAGES
        if self.sco:
            self.stages = SCO_STAGES
        self.n = q * HEADS
        self.tiler = (TILE, self.n, DIM)
        # TMEM accumulators (self.epi_groups, one per epilogue warpgroup; FP4: one when
        # two do not fit next to the scale columns, q = 8).
        self.warp_max = False
        self.quad_max = False
        self.cross_score = cross_score
        if cross_score:
            assert q == 8 and rows in _CROSS_SCORE_ROWS and ctas == 152
            assert pitch and not (fp4 or f32 or self.prefetch or self.sco)
            assert (self.epi_groups, self.epi_split, self.stages) == (1, 2, 4)
        # For eight rows the same pair of readers consumes every tile.
        # A second physical slot lets the MMA warp issue the next tile
        # while both reader groups retire the preceding one.
        self.slots = 2 if cross_score else self.epi_groups
        self.accs = self.slots
        used = self.slots * self.n
        if fp4 or self.bs8:
            # Scale columns: the keys' per K stage, the query's per Q stage (bs8: one
            # set of unit scales).
            q_sets = 2 if fp4 else 1
            self.sfb_columns = 4 * -(-self.n // SF_CHUNK)
            scales = 4 * self.stages + q_sets * self.sfb_columns
            if self.epi_groups * self.n + scales > TMEM_COLUMNS:
                self.accs = 1
            self.sfa_column = self.accs * self.n
            self.sfb_column = self.sfa_column + 4 * self.stages
            used = self.sfb_column + q_sets * self.sfb_columns
        self.columns = max(32, 1 << (used - 1).bit_length())

    @cute.jit
    def __call__(
        self,
        query: cute.Tensor,  # FP8 [rows * 32, 128, 1]
        weights: cute.Tensor,  # BF16 (FP32: `f32`) [rows * 32]
        keys: cute.Tensor,  # FP8 [64, 128, blocks]
        scales: cute.Tensor,  # Int32 (UE8M0 x4) [blocks, 64]
        table_address: Int64,  # Int32 [requests, pages]: index block ids
        table_pitch: Int32,
        table_width: Int32,
        row_ends: cute.Tensor,  # Int32 [rows]
        logits: cute.Tensor,  # BF16 bits as Int16 [capacity] (FP32: two a key)
        tops: cute.Tensor,  # Int16 [capacity / 8]: each 8 logits' largest key
        q_scales: cute.Tensor,  # FP4: Int32 (UE8M0 x4) [rows, 32]; FP8: unused
        s,
    ):
        """FP4: `query` is E2M1 bytes [64, 32, rows] (row stride 4 KiB), `keys`
        E2M1 bytes [64, 64, blocks] and `scales` the keys' UE8M0 x4 words."""
        ab = cutlass.Float8E4M3FN
        mma = sm100_utils.make_trivial_tiled_mma(
            ab,
            tcgen05.OperandMajorMode.K,
            tcgen05.OperandMajorMode.K,
            Float32,
            tcgen05.CtaGroup.ONE,
            self.tiler[:2],
        )
        vmnk = cute.tiled_divide(cute.make_layout((1, 1, 1)), (mma.thr_id.shape,))
        a_layout = sm100_utils.make_smem_layout_a(mma, self.tiler, ab, self.stages)
        b_layout = sm100_utils.make_smem_layout_b(mma, self.tiler, ab, self.q_stages)
        atom = sm100_utils.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, ab)
        page_layout = cute.tile_to_shape(atom, (PAGE, DIM, 2 * self.stages), (0, 1, 2))
        tma_k, tma_k_tensor = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(),
            keys,
            cute.slice_(page_layout, (None, None, 0)),
            (PAGE, DIM),
        )
        b_one = cute.slice_(b_layout, (None, None, None, 0))
        tma_q, tma_q_tensor = cute.nvgpu.make_tiled_tma_atom_B(
            sm100_utils.cluster_shape_to_tma_atom_B((1, 1), mma.thr_id),
            query,
            b_one,
            self.tiler,
            mma,
            vmnk.shape,
        )
        self.q_bytes = cute.size_in_bytes(ab, b_one)
        if cutlass.const_expr(self.fp4):
            # Byte operands, 64B swizzle (Swizzle<2, 4, 3>): TMA only; the MMAs
            # take raw descriptors (mma_mxf4).
            sw64 = cute.make_swizzle(2, 4, 3)
            shape = (FP4_ROW, PAGE, 2 * self.stages)
            pages = cute.make_layout(shape, stride=(1, FP4_ROW, PAGE * FP4_ROW))
            page_layout = cute.make_composed_layout(sw64, 0, pages)
            tma_k, tma_k_tensor = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                keys,
                cute.slice_(page_layout, (None, None, 0)),
                (FP4_ROW, PAGE),
            )
            q_shape = (FP4_ROW, HEADS, self.q, 2)
            q_stride = (1, FP4_ROW, HEADS * FP4_ROW, self.n * FP4_ROW)
            q_layout = cute.make_layout(q_shape, stride=q_stride)
            b_layout = cute.make_composed_layout(sw64, 0, q_layout)
            tma_q, tma_q_tensor = cpasync.make_tiled_tma_atom(
                cpasync.CopyBulkTensorTileG2SOp(),
                query,
                cute.slice_(b_layout, (None, None, None, 0)),
                (FP4_ROW, HEADS, self.q),
            )
            a_layout = page_layout
            self.q_bytes = self.n * FP4_ROW
        self.kernel(
            mma,
            tma_k,
            tma_k_tensor,
            tma_q,
            tma_q_tensor,
            a_layout,
            b_layout,
            page_layout,
            scales,
            weights,
            (table_address, table_pitch, table_width),
            row_ends,
            logits,
            tops,
            q_scales,
        ).launch(
            grid=[self.ctas, 1, 1],
            block=[self.score_threads, 1, 1],
            stream=s,
            use_pdl=True,
        )

    @cute.jit
    def schedule(self, row_ends, sStart, tidx, warp, lane):
        """sStart[r] = the first global tile of request r (row ends are step
        metadata, written before the graph runs); returns the request count."""
        Q = self.q
        requests = row_ends.shape[0] // Q
        if cutlass.const_expr(self.warp_schedule):
            # Charge a virtual tile per request boundary for selected shapes.
            # Adjacent CTAs subtract the same gaps at their common cut.
            if warp == 0:
                bid, _, _ = cute.arch.block_idx()
                count = Int32(0)
                if lane < requests:
                    count = request_tiles(row_ends, lane, Q, self.topk)
                end = Int32(warp_inclusive(Uint32(count), lane))
                total = cute.arch.shuffle_sync(end, 31)
                lo, hi = self.tile_range(total, bid)
                if cutlass.const_expr(self.balance_tiles):  # noqa: SIM102 - static DSL branch
                    if total > Int32(self.ctas):
                        span = total + Int32(requests) - Int32(1)
                        lo = (span * bid) // Int32(self.ctas)
                        hi = (span * (bid + Int32(1))) // Int32(self.ctas)
                        gap = end + lane
                        gaps_lo = cute.arch.vote_ballot_sync(
                            (lane < requests - 1) & (gap < lo)
                        )
                        gaps_hi = cute.arch.vote_ballot_sync(
                            (lane < requests - 1) & (gap < hi)
                        )
                        lo -= Int32(cute.arch.popc(Uint32(gaps_lo)))
                        hi -= Int32(cute.arch.popc(Uint32(gaps_hi)))
                done = cute.arch.vote_ballot_sync((lane < requests) & (end <= lo))
                if lane < requests:
                    sStart[lane + 1] = end
                if lane == 0:
                    sStart[0] = Int32(0)
                    sStart[17] = lo
                    sStart[18] = hi
                    sStart[19] = Int32(cute.arch.popc(Uint32(done)))
            cute.arch.sync_threads()
        else:
            for r in cutlass.range(tidx, requests, self.score_threads, unroll=1):
                sStart[r + 1] = request_tiles(row_ends, r, Q, self.topk)
            cute.arch.sync_threads()
            if warp == 0:
                carry = Int32(0)
                for base in cutlass.range(0, requests, 32, unroll=1):
                    r = base + lane
                    tiles = Int32(0)
                    if r < requests:
                        tiles = sStart[r + 1]
                    tiles = Int32(warp_inclusive(Uint32(tiles), lane))
                    if r < requests:
                        sStart[r + 1] = carry + tiles
                    carry += cute.arch.shuffle_sync(tiles, 31)
                if lane == 0:
                    sStart[0] = Int32(0)
            cute.arch.sync_threads()
        return requests

    @cute.jit
    def assigned_range(self, sStart, requests, bid):
        if cutlass.const_expr(self.warp_schedule):
            lo, hi = sStart[17], sStart[18]
        else:
            lo, hi = self.tile_range(sStart[requests], bid)
        return lo, hi

    @cute.jit
    def tile_range(self, total: Int32, bid):
        """CTA `bid`'s global tiles [lo, hi) of `total`: equal ranges, or under
        K31_SCO with at most one tile per CTA, tile `bid` (low block ids first)."""
        lo = Int32((Int64(total) * Int64(bid)) // Int64(self.ctas))
        hi = Int32((Int64(total) * Int64(bid + 1)) // Int64(self.ctas))
        if cutlass.const_expr(self.sco):  # noqa: SIM102
            if total <= Int32(self.ctas):
                lo = cutlass.min(Int32(bid), total)
                hi = cutlass.min(Int32(bid) + Int32(1), total)
        return lo, hi

    @cute.jit
    def row_weights(
        self, sW, qs, lo: cutlass.Constexpr[int], hi: cutlass.Constexpr[int]
    ):
        """Rows [lo, hi)'s BF16 head weights of Q stage `qs` (16 BF16x2 words a
        row; nothing for an empty range)."""
        rows = []
        for tok in cutlass.range_constexpr(lo, hi):
            words = []
            for h in cutlass.range_constexpr(0, HEADS, 8):
                address = sW.iterator + qs * self.n + tok * HEADS + h
                words += list(load_words(address, count=4, shared=True))
            rows.append(words)
        return rows

    @cute.jit
    def item_tiles(
        self, lo: cutlass.Constexpr[int], hi: cutlass.Constexpr[int], item, bars, views
    ):
        """One epilogue warpgroup's tiles of an item: rows [lo, hi) of every tile
        whose accumulator it owns (nothing but the barriers for an empty range).
        Only these rows' head weights are loaded, so a split epilogue keeps its
        own half of them in registers (K31_SCO: none; rows_out reads each row's
        when it sums that row; `f32`: rows_out32 reads them from shared memory and
        gets the rows' ends instead, read once for the item)."""
        k0, ntile, it0, acc, lt, qs, row0, pitch = item
        kv_full, sc_empty, acc_full, acc_empty = bars
        sSc, sW, sEnd, t2r, tAll, cD, bases = views
        ACCS = self.accs
        GROUPS = self.epi_groups if cutlass.const_expr(self.cross_score) else ACCS
        if cutlass.const_expr(self.f32):
            weights = [sEnd[tok, qs] for tok in range(lo, hi)]
        elif cutlass.const_expr(self.defer_weights):
            weights = None
        else:
            weights = self.row_weights(sW, qs, lo, hi)
        for t in cutlass.range(ntile, unroll=1):
            it = it0 + t
            if it % GROUPS == acc:
                slot = it & 1 if cutlass.const_expr(self.cross_score) else acc
                stage = (
                    it & 3
                    if cutlass.const_expr(self.cross_score and self.q == 8)
                    else it % self.stages
                )
                key = k0 + t * TILE + lt
                kscale = Float32(1)  # FP4: the scales are in the MMA
                if cutlass.const_expr(self.bs8):
                    kscale = Float32(0.5)  # rows_out32's factor (scale in the MMA)
                if cutlass.const_expr(not (self.fp4 or self.bs8)):
                    phase = (
                        it >> 2
                        if cutlass.const_expr(self.cross_score and self.q == 8)
                        else it // self.stages
                    ) & 1
                    cute.arch.mbarrier_wait(kv_full + stage, phase)
                    scale_bits = sSc[lt, stage]
                    # The producer refills the stage with cp.async.bulk (async
                    # proxy): order this generic-proxy read before the release,
                    # else a late read can see the next tile's scale (as
                    # DeepGEMM's fence before its empty-Q arrive).
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.mbarrier_arrive(sc_empty + stage)
                    # UE8M0: the low byte is the biased exponent.
                    kscale = cute.math.exp2(Float32((scale_bits & 0xFF) - 127))
                phase_acc = (
                    it >> 1 if cutlass.const_expr(self.cross_score) else it // ACCS
                ) & 1
                cute.arch.mbarrier_wait(acc_full + slot, phase_acc)
                # tcgen05.ld is .sync.aligned: reconverge the warp after the
                # per-thread barrier wait.
                cute.arch.sync_warp()
                # Order the TMEM loads after the MMAs' commit.
                fence_tmem()
                if cutlass.const_expr(lo < hi):
                    rows = row0, pitch, key, kscale, qs, slot, lt
                    out = t2r, tAll, cD, sW, sEnd, rows
                    tail = (*bases, acc_empty + slot, weights)
                    if cutlass.const_expr(self.f32):
                        self.rows_out32(lo, hi, *out, tail)
                    else:
                        self.rows_out(lo, hi, *out, tail)
                else:  # no rows: release at once
                    cute.arch.mbarrier_arrive(acc_empty + slot)

    @cute.jit
    def rows_out(
        self,
        lo: cutlass.Constexpr[int],
        hi: cutlass.Constexpr[int],
        t2r,
        tAll,
        cD,
        sW,
        sEnd,
        rows,
        bases,
    ):
        """Verify rows [lo, hi) of one tile: relu, the head weights and the key
        scale -> BF16 logits, and each 8 keys' largest (the select's bound). The
        rows' accumulators are read from TMEM and packed to relu'd BF16 pairs
        first (16 registers a row), then the accumulator is released
        (`release`: its empty barrier) so the next MMA overlaps the head sums."""
        row0, pitch, key, kscale, qs, acc, lt = rows
        out_base, tops_base, release, weights = bases
        # tcgen05.ld's registers are valid only after tcgen05.wait::ld: each row
        # is packed after the wait that covers its load, while the next row's
        # load is in flight (reading a row right after its own load gave wrong
        # logits for one warp's 32 keys, ~1 in 100 runs of the wide240 test).
        packed = []
        frags = [cute.make_fragment_like(cD, Float32) for _ in range(lo, hi)]
        if cutlass.const_expr(lo < hi):
            cute.copy(t2r, tAll[(None, None, None, 0, lo, acc)], frags[0])
            cute.arch.fence_view_async_tmem_load()
        for tok in cutlass.range_constexpr(lo, hi):
            if cutlass.const_expr(tok + 1 < hi):
                nxt = tAll[(None, None, None, 0, tok + 1, acc)]
                cute.copy(t2r, nxt, frags[tok + 1 - lo])
            frag = frags[tok - lo]
            packed.append(
                [relu_bf16x2(frag[h], frag[h + 1]) for h in range(0, HEADS, 2)]
            )
            if cutlass.const_expr(tok + 1 < hi):
                cute.arch.fence_view_async_tmem_load()
        # The loads are complete (the waits above) and ordered before the
        # release that lets the next MMA overwrite the accumulator.
        fence_tmem(before=True)
        cute.arch.mbarrier_arrive(release)
        if cutlass.const_expr(self.cross_score):
            # Interleave independent rows, preserving both BF16x2 chains
            # within each row and the final pairwise reduction.
            even = [Uint32(0) for _ in range(hi - lo)]
            odd = [Uint32(0) for _ in range(hi - lo)]
            for h in cutlass.range_constexpr(0, HEADS, 4):
                for row in cutlass.range_constexpr(hi - lo):
                    pairs = packed[row]
                    w = weights[row]
                    even[row] = fma_bf16x2(pairs[h // 2], w[h // 2], even[row])
                    odd[row] = fma_bf16x2(pairs[h // 2 + 1], w[h // 2 + 1], odd[row])
        maxima = []
        for tok in cutlass.range_constexpr(lo, hi):
            if cutlass.const_expr(self.cross_score):
                pair = add_bf16x2(even[tok - lo], odd[tok - lo])
            else:
                pairs = packed[tok - lo]
                if cutlass.const_expr(
                    self.defer_weights
                ):  # this row's head weights, now
                    row_w = self.row_weights(sW, qs, tok, tok + 1)[0]
                else:
                    row_w = weights[tok - lo]
                # Stock's precision (DeepGEMM SM100 paged MQA logits): each head's
                # relu(q . k) rounded to BF16, the BF16 head weights accumulated by
                # BF16 FMAs in two BF16x2 sums (heads 4i, 4i + 1 and 4i + 2, 4i + 3),
                # then summed in BF16. FP8: the key's UE8M0 scale (a power of two,
                # inside DeepGEMM's MMA) scales the BF16 result exactly; MXFP4: the
                # scales are in the MMA (kscale 1).
                s0 = Uint32(0)
                s1 = Uint32(0)
                for h in cutlass.range_constexpr(0, HEADS, 8):
                    w = row_w[h // 2 : h // 2 + 4]
                    s0 = fma_bf16x2(pairs[h // 2], w[0], s0)
                    s1 = fma_bf16x2(pairs[h // 2 + 1], w[1], s1)
                    s0 = fma_bf16x2(pairs[h // 2 + 2], w[2], s0)
                    s1 = fma_bf16x2(pairs[h // 2 + 3], w[3], s1)
                pair = add_bf16x2(s0, s1)
            total = add_bf16x2(pair, pair >> Uint32(16)) & Uint32(0xFFFF)
            if cutlass.const_expr(self.fp4):  # the scales are in the MMA
                bits = total
                if bits == Uint32(0x8000):  # -0 as +0
                    bits = Uint32(0)
            else:
                bits = bf16_bits(bits_float(total << Uint32(16)) * kscale)
            element = row0 + Int64(tok) * pitch + Int64(key)
            if cutlass.const_expr(self.pitch):
                if cutlass.const_expr(self.warp_max):
                    if cutlass.const_expr(self.quad_max):
                        quad_score = Uint32(0)
                        if key < sEnd[tok, qs]:
                            store_b16(out_base + element * 2, bits)
                            quad_score = order16(bits)
                        maxima.append(summary_max(quad_score))
                    else:
                        ordered_score = Uint32(0)
                        if key < sEnd[tok, qs]:
                            store_b16(out_base + element * 2, bits)
                            ordered_score = order16(bits)
                        warp_peak = summary_max(ordered_score)
                        if (
                            (lt % 32 == 0)
                            & (key < sEnd[tok, qs])
                            & (sEnd[tok, qs] >= Int32(16384))
                        ):
                            store_b16_nc(tops_base + (element >> 5) * 2, warp_peak)
                else:
                    if key < sEnd[tok, qs]:
                        store_b16(out_base + element * 2, bits)
            else:
                top = Uint32(0)
                if key < sEnd[tok, qs]:
                    store_b16(out_base + element * 2, bits)
                    top = order16(bits)
                for b in cutlass.range_constexpr(3):
                    top = cutlass.max(top, cute.arch.shuffle_sync_bfly(top, 1 << b))
                if lt % 8 == 0:
                    store_b16(tops_base + (element >> 3) * 2, top)

        if cutlass.const_expr(self.quad_max):
            # One warp covers the same 32 keys for three k5 or four k7
            # rows. Pad the last halfword for k5.
            if cutlass.const_expr(self.q == 6):
                assert hi - lo == 3
            else:
                assert hi - lo == 4
            end_a = cutlass.max(sEnd[lo, qs], sEnd[lo + 1, qs])
            if cutlass.const_expr(self.q == 6):
                end_b = sEnd[lo + 2, qs]
            else:
                end_b = cutlass.max(sEnd[lo + 2, qs], sEnd[lo + 3, qs])
            last_key = cutlass.max(end_a, end_b)
            if (lt % 32 == 0) & (key < last_key) & (last_key >= Int32(16384)):
                if cutlass.const_expr(self.q == 6):
                    # Fixed 2**17 pitch and one 4-word group per 32 keys.
                    first_group = (
                        ((row0 >> Int64(17)) + Int64(lo)) // Int64(3)
                    ) * Int64(16384)
                else:
                    first_group = (row0 + Int64(lo) * pitch) >> Int64(5)
                quad_addr = tops_base + first_group * 2 + Int64(key >> Int32(5)) * 8
                low_word = maxima[0] | (maxima[1] << Uint32(16))
                if cutlass.const_expr(self.q == 6):
                    high_word = maxima[2]
                else:
                    high_word = maxima[2] | (maxima[3] << Uint32(16))
                publish_quad(quad_addr, low_word, high_word)

    @cute.jit
    def head_sum32(self, frag, sW, qs, tok: cutlass.Constexpr[int], c):
        """Row `tok`'s FP32 logit from its 32 accumulator columns `frag` (DeepGEMM's
        FP32 reduce: heads in order, 4 at a time, from broadcast 16-byte shared loads
        of their FP32 weights, all issued before the FMA chains); `c`: 0.5 x the key
        scale."""
        base = sW.iterator + qs * self.n + tok * HEADS
        s = [Float32(0), Float32(0), Float32(0), Float32(0)]
        w = [
            load_words(
                base + h, count=4, shared=True, result_type=Float32, word_type="f32"
            )
            for h in range(0, HEADS, 4)
        ]
        for h in cutlass.range_constexpr(0, HEADS, 4):
            wh = w[h // 4]
            s[0], s[1] = relu2_fma_x2(frag[h], frag[h + 1], wh[0], wh[1], s[0], s[1])
            s[2], s[3] = relu2_fma_x2(
                frag[h + 2], frag[h + 3], wh[2], wh[3], s[2], s[3]
            )
        return finish_f32(s[0], s[1], s[2], s[3], c)

    @cute.jit
    def rows_out32(
        self,
        lo: cutlass.Constexpr[int],
        hi: cutlass.Constexpr[int],
        t2r,
        tAll,
        cD,
        sW,
        sEnd,
        rows,
        bases,
    ):
        """Verify rows [lo, hi) of one tile as FP32 logits at stock's FP32 precision
        (DeepGEMM's FP32 MQA logits: per head pair 2 relu(a) = a + |a| by FADD2, two
        FFMA2 chains over the FP32 head weights (heads 4i, 4i + 1 and 4i + 2, 4i + 3,
        in head order), their FADD2, the halves' sum, x 0.5 and the key's
        power-of-two scale), 4 bytes a key, and each 8 keys' largest as order32_hi
        (the select's 16-bit bound). Each row is reduced as soon as its TMEM load has
        landed, the next row's load in flight (32 registers a row); the accumulator
        is released once the last row's load landed. `rows`' kscale is 0.5 x the key
        scale (item_tiles); `bases`' last entry holds the rows' ends."""
        row0, pitch, key, c, qs, acc, lt = rows
        out_base, tops_base, release, rends = bases
        frags = [cute.make_fragment_like(cD, Float32) for _ in range(lo, hi)]
        if cutlass.const_expr(lo < hi):
            cute.copy(t2r, tAll[(None, None, None, 0, lo, acc)], frags[0])
            cute.arch.fence_view_async_tmem_load()
        logits = []
        for tok in cutlass.range_constexpr(lo, hi):
            if cutlass.const_expr(tok + 1 < hi):
                nxt = tAll[(None, None, None, 0, tok + 1, acc)]
                cute.copy(t2r, nxt, frags[tok + 1 - lo])
            if cutlass.const_expr(tok + 1 == hi):
                # Every row's load has landed (the waits before): release the
                # accumulator to the next MMA before the last row's head sum.
                fence_tmem(before=True)
                cute.arch.mbarrier_arrive(release)
            logits.append(self.head_sum32(frags[tok - lo], sW, qs, tok, c))
            if cutlass.const_expr(tok + 1 < hi):
                cute.arch.fence_view_async_tmem_load()
        # One 64-bit base a tile; row tok at + tok x the row stride (pitch % 8 == 0,
        # so the maxima's element >> 3 splits the same way).
        tops = []
        e0 = row0 + Int64(key)
        lp = Int64(out_base) + (e0 << Int64(2))
        tp = Int64(tops_base) + ((e0 >> Int64(3)) << Int64(1))
        p4 = pitch << Int64(2)
        p8 = (pitch >> Int64(3)) << Int64(1)
        for tok in cutlass.range_constexpr(lo, hi):
            bits = Uint32(float_bits(logits[tok - lo]))
            top = Uint32(0)
            if key < rends[tok - lo]:
                store_b32_nc(lp + Int64(tok) * p4, bits)
                top = order32_hi(bits)
            tops.append((tp + Int64(tok) * p8, top))
        if cutlass.const_expr(len(tops) > 1):
            # Two rows' 16-bit maxima as one u16x2 chain (an odd row alone).
            packs = []
            for i in cutlass.range_constexpr(0, len(tops), 2):
                if cutlass.const_expr(i + 1 < len(tops)):
                    packs.append(tops[i][1] | (tops[i + 1][1] << Uint32(16)))
                else:
                    packs.append(tops[i][1])
            for b in cutlass.range_constexpr(3):
                packs = [
                    max_u16x2(v, cute.arch.shuffle_sync_bfly(v, 1 << b)) for v in packs
                ]
            if lt % 8 == 0:
                for i in cutlass.range_constexpr(0, len(tops), 2):
                    v = packs[i // 2]
                    store_b16_nc(tops[i][0], v & Uint32(0xFFFF))
                    if cutlass.const_expr(i + 1 < len(tops)):
                        store_b16_nc(tops[i + 1][0], v >> Uint32(16))
        else:
            for b in cutlass.range_constexpr(3):
                tops = [
                    (e, cutlass.max(t, cute.arch.shuffle_sync_bfly(t, 1 << b)))
                    for e, t in tops
                ]
            if lt % 8 == 0:
                for i in cutlass.range_constexpr(len(tops)):
                    store_b16_nc(tops[i][0], tops[i][1])

    @cute.jit
    def issue_tile(
        self, pages, t, it, blocks, scales, sSc, tma_k, tKgK, tKsK, kv_full, kv_empty,
        sc_empty,
    ):  # fmt: skip
        """The producer's loads of an item's tile `t` (each lane holds one
        page ID or a pair of consecutive page IDs) into stage `it` mod stages."""
        stage = it % self.stages
        if cutlass.const_expr(self.paired_pages):
            # One lane holds both pages of a 128-key tile for spans >16 tiles.
            p0 = cute.arch.shuffle_sync(pages[0], t)
            p1 = cute.arch.shuffle_sync(pages[1], t)
        else:
            p0 = cute.arch.shuffle_sync(pages, 2 * t)
            p1 = cute.arch.shuffle_sync(pages, 2 * t + 1)
        # A partial last tile's second page may lie past the request's
        # blocks: keep its (unused) scale read in bounds.
        p1 = cutlass.min(cutlass.max(p1, Int32(0)), blocks - 1)
        ph = ((it // self.stages) & 1) ^ 1
        cute.arch.mbarrier_wait(kv_empty + stage, ph)
        if cutlass.const_expr(not (self.fp4 or self.bs8)):  # no epilogue read
            cute.arch.mbarrier_wait(sc_empty + stage, ph)
        key_bytes = FP4_TILE_BYTES if self.fp4 else TILE * DIM
        with cute.arch.elect_one():
            cute.arch.mbarrier_arrive_and_expect_tx(
                kv_full + stage, key_bytes + TILE * 4
            )
            # 64-bit page offsets: page ids index the whole KV pool
            # view, so page x stride (2112 words) passes Int32 from
            # page 1,016,801 (the static stride makes it a 32-bit
            # multiply, and the bulk copy is not bounds-checked).
            bulk_g2s(
                sSc.iterator + stage * TILE,
                scales.iterator + stride_pages(p0, scales),
                kv_full + stage,
                PAGE * 4,
            )
            bulk_g2s(
                sSc.iterator + stage * TILE + PAGE,
                scales.iterator + stride_pages(p1, scales),
                kv_full + stage,
                PAGE * 4,
            )
        cute.copy(
            tma_k,
            tKgK[(None, 0, 0, p0)],
            tKsK[(None, 2 * stage)],
            tma_bar_ptr=kv_full + stage,
        )
        cute.copy(
            tma_k,
            tKgK[(None, 0, 0, p1)],
            tKsK[(None, 2 * stage + 1)],
            tma_bar_ptr=kv_full + stage,
        )

    @cute.jit
    def mma_fp8bs(self, sA, sB, sSc, sQsc, tmem_ptr, bars, cursor, sStart, requests):
        """The MMA warp (FP8 keys, block-scaled): once, unit query scales (UE8M0 127)
        into TMEM; per tile, the keys' scale words into TMEM (smem transpose +
        tcgen05.cp, before the wait on the accumulator's release), then four K32 MXF8
        MMAs (DeepGEMM's MXFP8 instruction). The copies and MMAs are issued by one
        lane, in order."""
        kv_full, kv_empty, q_full, q_empty, acc_full, acc_empty = bars
        g, r, hi = cursor
        lane = cute.arch.lane_idx()
        n, ACCS = self.n, self.accs
        tmem = Uint32(tmem_ptr.toint())
        sfa, sfb = tmem + self.sfa_column, tmem + self.sfb_column
        a_base = shared_address(sA.iterator)
        b_base = shared_address(sB.iterator)
        sc_base = shared_address(sSc.iterator)
        qsc_base = shared_address(sQsc.iterator)
        chunks = self.sfb_columns // 4
        # Unit query scales: every UE8M0 byte 127 (2^0; the query scale is folded
        # into the head weights), so no transpose.
        for i in cutlass.range_constexpr(chunks * SF_CHUNK // 32):
            sQsc[i * 32 + lane, 0] = Int32(0x7F7F7F7F)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_warp()
        with cute.arch.elect_one():
            for c in cutlass.range_constexpr(chunks):
                copy_scale(sfb + 4 * c, scale_desc(qsc_base + c * SF_CHUNK * 4))
        it = Int32(0)
        j = Int32(0)
        while g < hi:
            _req, _k0, ntile, g, r = _next_item(sStart, requests, g, r, hi)
            qs = j % 2
            cute.arch.mbarrier_wait(q_full + qs, (j // 2) & 1)
            b_desc = sw128_desc(b_base + qs * (n * DIM))
            for _t in cutlass.range(ntile, unroll=1):
                stage = it % self.stages
                a = it % ACCS
                cute.arch.mbarrier_wait(kv_full + stage, (it // self.stages) & 1)
                transpose_scales(sSc, stage * TILE, lane)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_warp()
                with cute.arch.elect_one():
                    copy_scale(sfa + stage * 4, scale_desc(sc_base + stage * TILE * 4))
                cute.arch.mbarrier_wait(acc_empty + a, ((it // ACCS) & 1) ^ 1)
                fence_tmem()  # after the epilogue's release of the accumulator
                cute.arch.sync_warp()
                a_desc = sw128_desc(a_base + stage * (TILE * DIM))
                with cute.arch.elect_one():
                    for kb in cutlass.range_constexpr(DIM // 32):
                        mma_mxf8(
                            tmem + a * n,
                            a_desc + Uint64(2 * kb),  # +32 bytes of K
                            b_desc + Uint64(2 * kb),
                            fp8_instruction(n, kb),
                            sfa + stage * 4,
                            sfb,
                            Int32(kb),
                        )
                    tcgen05.commit(kv_empty + stage)
                    tcgen05.commit(acc_full + a)
                it += 1
            with cute.arch.elect_one():
                tcgen05.commit(q_empty + qs)
            j += 1

    @cute.jit
    def mma_fp4(self, sA, sB, sSc, sQsc, tmem_ptr, bars, cursor, sStart, requests):
        """The MMA warp (MXFP4): per item, the query's scale words into TMEM; per
        tile, the keys' scale words into TMEM (tcgen05.cp after an in-place smem
        transpose), then two K64 MXF4 MMAs into the tile's accumulator. The copies
        and MMAs are issued by one lane, in order."""
        kv_full, kv_empty, q_full, q_empty, acc_full, acc_empty = bars
        g, r, hi = cursor
        lane = cute.arch.lane_idx()
        n, ACCS = self.n, self.accs
        tmem = Uint32(tmem_ptr.toint())
        sfa, sfb = tmem + self.sfa_column, tmem + self.sfb_column
        a_base = shared_address(sA.iterator)
        b_base = shared_address(sB.iterator)
        sc_base = shared_address(sSc.iterator)
        qsc_base = shared_address(sQsc.iterator)
        chunks = self.sfb_columns // 4
        it = Int32(0)
        j = Int32(0)
        while g < hi:
            _req, _k0, ntile, g, r = _next_item(sStart, requests, g, r, hi)
            qs = j % 2
            cute.arch.mbarrier_wait(q_full + qs, (j // 2) & 1)
            for c in cutlass.range_constexpr(chunks):
                transpose_scales(sQsc, qs * 2 * SF_CHUNK + c * SF_CHUNK, lane)
            cute.arch.fence_proxy("async.shared", space="cta")
            cute.arch.sync_warp()
            q_sf = sfb + qs * self.sfb_columns
            b_desc = sw64_desc(b_base + qs * (n * FP4_ROW))
            with cute.arch.elect_one():
                for c in cutlass.range_constexpr(chunks):
                    address = qsc_base + (qs * 2 * SF_CHUNK + c * SF_CHUNK) * 4
                    copy_scale(q_sf + 4 * c, scale_desc(address))
            for _t in cutlass.range(ntile, unroll=1):
                stage = it % self.stages
                a = it % ACCS
                cute.arch.mbarrier_wait(acc_empty + a, ((it // ACCS) & 1) ^ 1)
                cute.arch.mbarrier_wait(kv_full + stage, (it // self.stages) & 1)
                fence_tmem()  # after the epilogue's release of the accumulator
                transpose_scales(sSc, stage * TILE, lane)
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_warp()
                k_sf = sfa + stage * 4
                a_desc = sw64_desc(a_base + stage * FP4_TILE_BYTES)
                with cute.arch.elect_one():
                    copy_scale(k_sf, scale_desc(sc_base + stage * TILE * 4))
                    for kb in cutlass.range_constexpr(2):
                        mma_mxf4(
                            tmem + a * n,
                            a_desc + Uint64(2 * kb),  # +32 bytes of K
                            b_desc + Uint64(2 * kb),
                            fp4_instruction(n, kb),
                            k_sf,
                            q_sf,
                            Int32(kb),
                        )
                    tcgen05.commit(kv_empty + stage)
                    tcgen05.commit(acc_full + a)
                it += 1
            with cute.arch.elect_one():
                tcgen05.commit(q_empty + qs)
            j += 1

    @cute.kernel
    def kernel(
        self,
        mma: cute.TiledMma,
        tma_k: cute.CopyAtom,
        mK: cute.Tensor,
        tma_q: cute.CopyAtom,
        mQ: cute.Tensor,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        page_layout: cute.ComposedLayout,
        scales: cute.Tensor,
        weights: cute.Tensor,
        table,
        row_ends: cute.Tensor,
        logits: cute.Tensor,
        tops: cute.Tensor,
        q_scales: cute.Tensor,
    ):
        Q = self.q
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()

        @cute.struct
        class Storage:
            kv_full: cute.struct.MemRange[cutlass.Int64, self.stages]
            kv_empty: cute.struct.MemRange[cutlass.Int64, self.stages]
            sc_empty: cute.struct.MemRange[cutlass.Int64, self.stages]
            q_full: cute.struct.MemRange[cutlass.Int64, 2]
            q_empty: cute.struct.MemRange[cutlass.Int64, 2]
            acc_full: cute.struct.MemRange[cutlass.Int64, self.slots]
            acc_empty: cute.struct.MemRange[cutlass.Int64, self.slots]
            tmem_hold: Int32
            row_end: cute.struct.MemRange[Int32, 8 * 2]
            start: cute.struct.MemRange[Int32, MAX_REQUESTS + 1]
            w: cute.struct.Align[
                cute.struct.MemRange[Float32 if self.f32 else BFloat16, 2 * self.n], 16
            ]
            scale: cute.struct.Align[
                cute.struct.MemRange[Int32, self.stages * TILE], 16
            ]
            # FP4: the query's scale words, per Q stage (SF_CHUNK-word chunks).
            q_scale: cute.struct.Align[
                cute.struct.MemRange[Int32, 2 * 2 * SF_CHUNK], 16
            ]

        smem = utils.SmemAllocator()
        st = smem.allocate(Storage)
        if cutlass.const_expr(self.fp4):
            sA = smem.allocate_tensor(
                cutlass.Uint8, a_layout.outer, 1024, swizzle=a_layout.inner
            )
            sB = smem.allocate_tensor(
                cutlass.Uint8, b_layout.outer, 1024, swizzle=b_layout.inner
            )
            sPage = sA
        else:
            sA = smem.allocate_tensor(
                cutlass.Float8E4M3FN, a_layout.outer, 1024, swizzle=a_layout.inner
            )
            sB = smem.allocate_tensor(
                cutlass.Float8E4M3FN, b_layout.outer, 1024, swizzle=b_layout.inner
            )
            sPage = cute.make_tensor(sA.iterator, page_layout.outer)
        sW = st.w.get_tensor(cute.make_layout((self.n, 2)))
        sEnd = st.row_end.get_tensor(cute.make_layout((8, 2)))
        sStart = st.start.get_tensor(cute.make_layout((MAX_REQUESTS + 1,)))
        sSc = st.scale.get_tensor(cute.make_layout((TILE, self.stages)))
        sQsc = st.q_scale.get_tensor(cute.make_layout((2 * SF_CHUNK, 2)))

        kv_full = st.kv_full.data_ptr()
        kv_empty = st.kv_empty.data_ptr()
        sc_empty = st.sc_empty.data_ptr()
        q_full = st.q_full.data_ptr()
        q_empty = st.q_empty.data_ptr()
        acc_full = st.acc_full.data_ptr()
        acc_empty = st.acc_empty.data_ptr()
        if cutlass.const_expr(self.sco):
            # K31_SCO: the schedule before the barriers, the TMEM allocation and
            # the PDL wait. A CTA without a tile ends here (CTA 0 always waits, so
            # the scorer still completes after the kernel before it).
            requests = self.schedule(row_ends, sStart, tidx, warp, lane)
            lo, hi = self.assigned_range(sStart, requests, bid)
            if (lo >= hi) & (bid != 0):
                exit_thread()
        if tidx == 0:
            for i in cutlass.range_constexpr(self.stages):
                cute.arch.mbarrier_init(kv_full + i, 1)
                cute.arch.mbarrier_init(kv_empty + i, 1)
                cute.arch.mbarrier_init(sc_empty + i, 128 * self.epi_split)
            for i in cutlass.range_constexpr(2):
                cute.arch.mbarrier_init(q_full + i, 1)
                cute.arch.mbarrier_init(q_empty + i, 1 + self.epi_warps)
            for i in cutlass.range_constexpr(self.slots):
                cute.arch.mbarrier_init(acc_full + i, 1)
                cute.arch.mbarrier_init(acc_empty + i, 128 * self.epi_split)
            cute.arch.mbarrier_init_fence()
        if warp == self.producer:
            cpasync.prefetch_descriptor(tma_k)
            cpasync.prefetch_descriptor(tma_q)

        tmem = utils.TmemAllocator(
            st.tmem_hold.ptr,
            barrier_for_retrieve=cutlass.pipeline.NamedBarrier(
                barrier_id=1, num_threads=self.score_threads
            ),
            allocator_warp_id=self.mma_warp,
        )
        tmem.allocate(self.columns)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(Float32)
        acc_shape = mma.partition_shape_C(self.tiler[:2])
        acc_fake = mma.make_fragment_C(cute.append(acc_shape, self.slots))
        tAcc = cute.make_tensor(tmem_ptr, acc_fake.layout)

        if cutlass.const_expr(self.sco):
            cute.arch.sync_threads()
        else:
            requests = self.schedule(row_ends, sStart, tidx, warp, lane)
        if cutlass.const_expr(self.prefetch):
            if warp != self.producer:  # the producer waits after its prefetch
                cute.arch.griddepcontrol_wait()
        else:
            cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(not self.sco):
            lo, hi = self.assigned_range(sStart, requests, bid)
        if cutlass.const_expr(self.warp_schedule):
            r_lo = sStart[19]
        else:
            r_lo = _first_request(sStart, requests, lo)

        if cutlass.const_expr(self.fp4):
            gQ = cute.local_tile(mQ, (FP4_ROW, HEADS, Q), (None, None, None))
            tQsQ, tQgQ = cpasync.tma_partition(
                tma_q,
                0,
                cute.make_layout(1),
                cute.group_modes(sB, 0, 3),
                cute.group_modes(gQ, 0, 3),
            )
            gK = cute.local_tile(mK, (FP4_ROW, PAGE), (None, None, None))
        else:
            gQ = cute.local_tile(
                mQ, cute.slice_(self.tiler, (0, None, None)), (None, None, None)
            )
            thr_mma = mma.get_slice(0)
            tCgQ = thr_mma.partition_B(gQ)
            tQsQ, tQgQ = cpasync.tma_partition(
                tma_q,
                0,
                cute.make_layout(1),
                cute.group_modes(sB, 0, 3),
                cute.group_modes(tCgQ, 0, 3),
            )
            gK = cute.local_tile(mK, (PAGE, DIM), (None, None, None))
        tKsK, tKgK = cpasync.tma_partition(
            tma_k,
            0,
            cute.make_layout(1),
            cute.group_modes(sPage, 0, 2),
            cute.group_modes(gK, 0, 2),
        )
        it = Int32(0)  # tiles issued / consumed by this role
        j = Int32(0)  # items issued / consumed by this role
        g = lo
        r = r_lo
        max_page = table[2] - 1
        blocks = scales.shape[0]
        if warp == self.producer:
            # One item of metadata ahead: the next item's dependent loads overlap
            # the current item's tiles.
            n_req = Int32(0)
            n_k0 = Int32(0)
            n_nt = Int32(0)
            n_page = Int32(0)
            n_end = Int32(0)
            if g < hi:
                n_req, n_k0, n_nt, g, r = _next_item(sStart, requests, g, r, hi)
                n_page = table_entry(
                    table, n_req, cutlass.min(n_k0 // PAGE + lane, max_page)
                )
                n_end = row_ends[n_req * Q + cutlass.min(lane, Q - 1)]
            skip = Int32(0)  # the first item's tiles issued ahead of the PDL wait
            if cutlass.const_expr(self.prefetch):
                if n_nt > 0:
                    # Keys from this step's first verify row's own key on are new
                    # (DsaIndex inserts them): only whole tiles before it.
                    old = cute.arch.shuffle_sync(n_end, 0) - Int32(1)
                    ahead = cutlass.min(n_nt, Int32(self.stages))
                    for t in cutlass.range(ahead, unroll=1):
                        if (skip == t) & (n_k0 + (t + Int32(1)) * Int32(TILE) <= old):
                            self.issue_tile(
                                n_page, t, it, blocks, scales, sSc, tma_k, tKgK,
                                tKsK, kv_full, kv_empty, sc_empty,
                            )  # fmt: skip
                            skip += 1
                            it += 1
                cute.arch.griddepcontrol_wait()
            has_item = n_nt > 0
            while has_item:
                req = n_req
                ntile = n_nt
                my_page = n_page
                my_end = n_end
                n_nt = Int32(0)
                if g < hi:
                    n_req, n_k0, n_nt, g, r = _next_item(sStart, requests, g, r, hi)
                    n_page = table_entry(
                        table, n_req, cutlass.min(n_k0 // PAGE + lane, max_page)
                    )
                    n_end = row_ends[n_req * Q + cutlass.min(lane, Q - 1)]
                qs = j & 1 if cutlass.const_expr(self.cross_score) else j % 2
                cute.arch.mbarrier_wait(
                    q_empty + qs,
                    ((j >> 1 if cutlass.const_expr(self.cross_score) else j // 2) & 1)
                    ^ 1,
                )
                if lane < Q:
                    sEnd[lane, qs] = my_end
                cute.arch.sync_warp()
                q_tx = self.q_bytes + self.n * self.w_bytes
                if cutlass.const_expr(self.fp4):
                    q_tx += self.n * 4
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(q_full + qs, q_tx)
                    bulk_g2s(
                        sW.iterator + qs * self.n,
                        weights.iterator + req * Q * HEADS,
                        q_full + qs,
                        self.n * self.w_bytes,
                    )
                    if cutlass.const_expr(self.fp4):
                        # The rows' UE8M0 x4 words: row t's 32 heads.
                        for t in cutlass.range_constexpr(Q):
                            bulk_g2s(
                                sQsc.iterator + qs * 2 * SF_CHUNK + t * HEADS,
                                q_scales.iterator
                                + Int64(req * Q + t) * Int64(q_scales.stride[0]),
                                q_full + qs,
                                HEADS * 4,
                            )
                if cutlass.const_expr(self.fp4):
                    cute.copy(
                        tma_q,
                        tQgQ[(None, 0, 0, req)],
                        tQsQ[(None, qs)],
                        tma_bar_ptr=q_full + qs,
                    )
                else:
                    cute.copy(
                        tma_q,
                        tQgQ[(None, req, 0, 0)],
                        tQsQ[(None, qs)],
                        tma_bar_ptr=q_full + qs,
                    )
                j += 1
                if cutlass.const_expr(self.prefetch):
                    for t in cutlass.range(ntile, unroll=1):
                        if t >= skip:
                            self.issue_tile(
                                my_page, t, it, blocks, scales, sSc, tma_k, tKgK,
                                tKsK, kv_full, kv_empty, sc_empty,
                            )  # fmt: skip
                            it += 1
                    skip = Int32(0)
                else:
                    for t in cutlass.range(ntile, unroll=1):
                        stage = (
                            it & 3
                            if cutlass.const_expr(self.cross_score and self.q == 8)
                            else it % self.stages
                        )
                        p0 = cute.arch.shuffle_sync(my_page, 2 * t)
                        p1 = cute.arch.shuffle_sync(my_page, 2 * t + 1)
                        # A partial last tile's second page may lie past the
                        # request's blocks: keep its (unused) scale read in bounds.
                        p1 = cutlass.min(cutlass.max(p1, Int32(0)), blocks - 1)
                        ph = (
                            (
                                it >> 2
                                if cutlass.const_expr(self.cross_score and self.q == 8)
                                else it // self.stages
                            )
                            & 1
                        ) ^ 1
                        cute.arch.mbarrier_wait(kv_empty + stage, ph)
                        if cutlass.const_expr(not (self.fp4 or self.bs8)):
                            cute.arch.mbarrier_wait(sc_empty + stage, ph)
                        key_bytes = FP4_TILE_BYTES if self.fp4 else TILE * DIM
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                kv_full + stage, key_bytes + TILE * 4
                            )
                            # 64-bit page offsets: page ids index the whole KV pool
                            # view, so page x stride (2112 words) passes Int32 from
                            # page 1,016,801 (the static stride makes it a 32-bit
                            # multiply, and the bulk copy is not bounds-checked).
                            bulk_g2s(
                                sSc.iterator + stage * TILE,
                                scales.iterator + stride_pages(p0, scales),
                                kv_full + stage,
                                PAGE * 4,
                            )
                            bulk_g2s(
                                sSc.iterator + stage * TILE + PAGE,
                                scales.iterator + stride_pages(p1, scales),
                                kv_full + stage,
                                PAGE * 4,
                            )
                        cute.copy(
                            tma_k,
                            tKgK[(None, 0, 0, p0)],
                            tKsK[(None, 2 * stage)],
                            tma_bar_ptr=kv_full + stage,
                        )
                        cute.copy(
                            tma_k,
                            tKgK[(None, 0, 0, p1)],
                            tKsK[(None, 2 * stage + 1)],
                            tma_bar_ptr=kv_full + stage,
                        )
                        it += 1
                has_item = n_nt > 0
        elif warp == self.mma_warp:
            if cutlass.const_expr(self.fp4):
                bars = kv_full, kv_empty, q_full, q_empty, acc_full, acc_empty
                cursor = g, r, hi
                self.mma_fp4(
                    sA, sB, sSc, sQsc, tmem_ptr, bars, cursor, sStart, requests
                )
            elif cutlass.const_expr(self.bs8):
                bars = kv_full, kv_empty, q_full, q_empty, acc_full, acc_empty
                cursor = g, r, hi
                self.mma_fp8bs(
                    sA, sB, sSc, sQsc, tmem_ptr, bars, cursor, sStart, requests
                )
            else:
                tCrA = mma.make_fragment_A(sA)
                tCrB = mma.make_fragment_B(sB)
                while g < hi:
                    _req, _k0, ntile, g, r = _next_item(sStart, requests, g, r, hi)
                    qs = j & 1 if cutlass.const_expr(self.cross_score) else j % 2
                    cute.arch.mbarrier_wait(
                        q_full + qs,
                        (j >> 1 if cutlass.const_expr(self.cross_score) else j // 2)
                        & 1,
                    )
                    for _t in cutlass.range(ntile, unroll=1):
                        stage = (
                            it & 3
                            if cutlass.const_expr(self.cross_score and self.q == 8)
                            else it % self.stages
                        )
                        a = (
                            it & 1
                            if cutlass.const_expr(self.cross_score)
                            else it % self.slots
                        )
                        phase_acc = (
                            it >> 1
                            if cutlass.const_expr(self.cross_score)
                            else it // self.slots
                        ) & 1
                        cute.arch.mbarrier_wait(acc_empty + a, phase_acc ^ 1)
                        cute.arch.mbarrier_wait(
                            kv_full + stage,
                            (
                                it >> 2
                                if cutlass.const_expr(self.cross_score and self.q == 8)
                                else it // self.stages
                            )
                            & 1,
                        )
                        fence_tmem()  # after the epilogue's release
                        # Reconverge after the per-thread waits: cute.gemm and the
                        # commits below each elect one lane, and tcgen05.commit
                        # tracks only the MMAs its own lane issued. Defensive only:
                        # it did NOT change the rate of the FP8-cache flake (one or
                        # two warps' keys of a tile wrong: 0.3-0.6 % of runs of
                        # test_fused_indexer_selects_exact_topk[wide320-36-2048]),
                        # whose cause was the epilogue's key-scale read released
                        # before it was performed (the proxy fence in item_tiles).
                        cute.arch.sync_warp()
                        mma.set(tcgen05.Field.ACCUMULATE, False)
                        for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                            cute.gemm(
                                mma,
                                tAcc[(None, None, None, a)],
                                tCrA[(None, None, kb, stage)],
                                tCrB[(None, None, kb, qs)],
                                tAcc[(None, None, None, a)],
                            )
                            mma.set(tcgen05.Field.ACCUMULATE, True)
                        with cute.arch.elect_one():
                            tcgen05.commit(kv_empty + stage)
                            tcgen05.commit(acc_full + a)
                        it += 1
                    with cute.arch.elect_one():
                        tcgen05.commit(q_empty + qs)
                    j += 1
        else:
            # Epilogue: warpgroups 2 acc and 2 acc + 1 own TMEM accumulator acc
            # (every other tile), the first the first ceil(q / 2) rows, the
            # second the rest.
            acc = warp // 4 // self.epi_split
            part = warp // 4 % self.epi_split
            lt = tidx % 128
            ld_atom = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition(HEADS)), Float32
            )
            acc_cols = cute.flat_divide(_mn_layout(tAcc), (TILE, HEADS))
            t2r = tcgen05.make_tmem_copy(ld_atom, acc_cols[(None, None, 0, 0, 0)])
            thr = t2r.get_slice(lt)
            tAll = thr.partition_S(acc_cols)
            cD = thr.partition_D(cute.make_identity_tensor((TILE, HEADS)))
            bases = logits.iterator.toint(), tops.iterator.toint()
            while g < hi:
                req, k0, ntile, g, r = _next_item(sStart, requests, g, r, hi)
                if cutlass.const_expr(self.pitch):
                    pitch = Int64(self.pitch)
                    row0 = Int64(req * Q) * pitch
                else:
                    tiles = sStart[req + 1] - sStart[req]
                    row0 = Int64(sStart[req]) * Int64(TILE * Q)
                    pitch = Int64(tiles) * Int64(TILE)
                qs = j & 1 if cutlass.const_expr(self.cross_score) else j % 2
                cute.arch.mbarrier_wait(
                    q_full + qs,
                    (j >> 1 if cutlass.const_expr(self.cross_score) else j // 2) & 1,
                )
                # This part's rows' BF16 head weights (BF16x2 words), for every
                # tile of the item.
                mid = -(-Q // self.epi_split)
                item = (k0, ntile, it, acc, lt, qs, row0, pitch)
                epi_bars = (kv_full, sc_empty, acc_full, acc_empty)
                views = (sSc, sW, sEnd, t2r, tAll, cD, bases)
                if part == 0:
                    self.item_tiles(0, mid, item, epi_bars, views)
                else:
                    self.item_tiles(mid, Q, item, epi_bars, views)
                it += ntile
                # The item's head weights (sW) and row ends (sEnd) are read
                # before the Q stage goes back to the producer's bulk / TMA
                # refill (async proxy).
                cute.arch.fence_proxy("async.shared", space="cta")
                cute.arch.sync_warp()
                if lane == 0:
                    cute.arch.mbarrier_arrive(q_empty + qs)
                j += 1

        cute.arch.sync_threads()
        if warp == self.mma_warp:
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)


# Return floor((n - 1) / d), where n is a tile count plus d.
# The half-integer margin protects conversion against approximate
# reciprocal rounding for 0..1024 tiles and d in 1..28.
@asm(Int32, pure=True)
def score_cut(n, d):
    op = "{ .reg .f32 x, y; cvt.rn.f32.s32 x,$1; cvt.rn.f32.s32 y,$2; "
    op += "rcp.approx.ftz.f32 y,y; add.rn.f32 x,x,0fBF000000; "
    op += "mul.rn.f32 x,x,y; cvt.rzi.s32.f32 $0,x; }"
    return op, "=r,r,r", (n, d)


class SingleItemIndexerScore(IndexerScore):
    """DCP8 k5. Each CTA scores one request span, so no Q ping-pong.

    Fewer KV stages and late head-weight loads leave space for IndexFront
    while old keys are prefetched. Keep the same FP8 MMA and BF16 epilogue.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert (self.q, self.ctas, self.topk) == (6, 152, 0)
        assert self.rows == 6 or (self.rows in (12, 18, 24) and self.warp_schedule)
        assert not (self.fp4 or self.f32) and self.prefetch and 0 < self.pitch <= 131072
        self.q_stages = 1
        self.stages = 4 if self.rows <= 12 else 3
        # B1 keeps two full and two empty barriers. B2+ only needs one full.
        self.q_barriers = 4 if self.rows == 6 else 1
        self.defer_weights = True
        self.paired_pages = self.rows > 12
        self.verify_pair = False

    @cute.kernel
    def kernel(
        self,
        mma: cute.TiledMma,
        tma_k: cute.CopyAtom,
        mK: cute.Tensor,
        tma_q: cute.CopyAtom,
        mQ: cute.Tensor,
        a_layout: cute.ComposedLayout,
        b_layout: cute.ComposedLayout,
        page_layout: cute.ComposedLayout,
        scales: cute.Tensor,
        weights: cute.Tensor,
        table,
        row_ends: cute.Tensor,
        logits: cute.Tensor,
        tops: cute.Tensor,
        q_scales: cute.Tensor,
    ):
        Q = self.q
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        lane = cute.arch.lane_idx()

        @cute.struct
        class Storage:
            kv_full: cute.struct.MemRange[cutlass.Int64, self.stages]
            kv_empty: cute.struct.MemRange[cutlass.Int64, self.stages]
            sc_empty: cute.struct.MemRange[cutlass.Int64, self.stages]
            q_full: cute.struct.MemRange[cutlass.Int64, self.q_barriers]
            acc_full: cute.struct.MemRange[cutlass.Int64, self.epi_groups]
            acc_empty: cute.struct.MemRange[cutlass.Int64, self.epi_groups]
            tmem_hold: Int32
            row_end: cute.struct.MemRange[Int32, 8 * 2]
            start: cute.struct.MemRange[Int32, MAX_REQUESTS + 1]
            w: cute.struct.Align[
                cute.struct.MemRange[Float32 if self.f32 else BFloat16, 2 * self.n], 16
            ]
            scale: cute.struct.Align[
                cute.struct.MemRange[Int32, self.stages * TILE], 16
            ]
            # FP4: the query's scale words, per Q stage (SF_CHUNK-word chunks).
            q_scale: cute.struct.Align[
                cute.struct.MemRange[Int32, 2 * 2 * SF_CHUNK], 16
            ]

        smem = utils.SmemAllocator()
        st = smem.allocate(Storage)
        sA = smem.allocate_tensor(
            cutlass.Float8E4M3FN, a_layout.outer, 1024, swizzle=a_layout.inner
        )
        sB = smem.allocate_tensor(
            cutlass.Float8E4M3FN, b_layout.outer, 1024, swizzle=b_layout.inner
        )
        sPage = cute.make_tensor(sA.iterator, page_layout.outer)
        sW = st.w.get_tensor(cute.make_layout((self.n, 2)))
        sEnd = st.row_end.get_tensor(cute.make_layout((8, 2)))
        sSc = st.scale.get_tensor(cute.make_layout((TILE, self.stages)))

        kv_full = st.kv_full.data_ptr()
        kv_empty = st.kv_empty.data_ptr()
        sc_empty = st.sc_empty.data_ptr()
        q_full = st.q_full.data_ptr()
        if cutlass.const_expr(self.rows == 6):
            q_empty = q_full + 2
        acc_full = st.acc_full.data_ptr()
        acc_empty = st.acc_empty.data_ptr()
        # Every warp reads the same immutable lengths, before TMEM allocation.
        # One query tile per active CTA, contiguous keys from a single request.
        # CTA 0 still waits even if all lengths are zero. At B3 or B4,
        # sum ceil(n_i / w) <= floor((total + B * (w - 1)) / w).
        # Hence (153 - B) * w >= total - (B - 1) fits all 152 CTAs.
        # Each n_i <= 1024, making the multiply-shift divisions exact.
        if cutlass.const_expr(self.rows == 6):
            # Only one request. At most 1024 key tiles, seven per CTA.
            # CTA 0 still observes the PDL wait for an empty request.
            n0 = request_tiles(row_ends, Int32(0), Q, self.topk)
            total = n0
            width = (total + 151) // 152
            r_lo = Int32(0)
            lo = bid * width
            hi = cutlass.min(n0, lo + width)
        elif cutlass.const_expr(self.rows == 12):
            left = request_tiles(row_ends, Int32(0), Q, self.topk)
            right = request_tiles(row_ends, Int32(1), Q, self.topk)
            total = left + right
            # Rounding two request counts up separately costs at most one CTA.
            # At 131072 keys each, width <= 14 tiles (28 of 32 page IDs).
            width = Int32(1)
            if total > 152:
                if cutlass.const_expr(self.verify_pair):
                    # Keep the 152-CTA launch. Redistribute longer pairs
                    # over ~104 CTAs, respecting the page-register limit.
                    width = cutlass.min(Int32(14), (total + 103) // 104)
                else:
                    width = (total + 150) // 151
            first = (left + width - 1) // width
            r_lo = Int32(bid >= first)
            lo = bid * width
            hi = cutlass.min(left, lo + width)
            if bid >= first:
                lo = (bid - first) * width
                hi = cutlass.min(right, lo + width)
        elif cutlass.const_expr(self.rows == 18):
            # At most 3072 key tiles. Rounding up three requests separately
            # adds at most two CTAs to ceil(total / width), so width <= 21.
            n0 = (cutlass.max(row_ends[5], Int32(0)) + Int32(127)) >> 7
            n1 = (cutlass.max(row_ends[11], Int32(0)) + Int32(127)) >> 7
            n2 = (cutlass.max(row_ends[17], Int32(0)) + Int32(127)) >> 7
            total = n0 + n1 + n2
            width = Int32(1)
            if total > 152:
                width = ((total + 147) * 437) >> 16
            r_lo = Int32(0)
            lo = bid * width
            hi = cutlass.min(n0, lo + width)
            start = Int32(0)
            start += score_cut(n0 + width, width)
            if bid >= start:
                r_lo = Int32(1)
                lo = (bid - start) * width
                hi = cutlass.min(n1, lo + width)
            start += score_cut(n1 + width, width)
            if bid >= start:
                r_lo = Int32(2)
                lo = (bid - start) * width
                hi = cutlass.min(n2, lo + width)
        else:
            # At most 4096 key tiles. Rounding up four requests separately
            # adds at most three CTAs to ceil(total / width), so width <= 28.
            n0 = (cutlass.max(row_ends[5], Int32(0)) + Int32(127)) >> 7
            n1 = (cutlass.max(row_ends[11], Int32(0)) + Int32(127)) >> 7
            n2 = (cutlass.max(row_ends[17], Int32(0)) + Int32(127)) >> 7
            n3 = (cutlass.max(row_ends[23], Int32(0)) + Int32(127)) >> 7
            total = n0 + n1 + n2 + n3
            width = Int32(1)
            if total > 152:
                width = ((total + 145) * 3519) >> 19
            r_lo = Int32(0)
            lo = bid * width
            hi = cutlass.min(n0, lo + width)
            start = Int32(0)
            start += score_cut(n0 + width, width)
            if bid >= start:
                r_lo = Int32(1)
                lo = (bid - start) * width
                hi = cutlass.min(n1, lo + width)
            start += score_cut(n1 + width, width)
            if bid >= start:
                r_lo = Int32(2)
                lo = (bid - start) * width
                hi = cutlass.min(n2, lo + width)
            start += score_cut(n2 + width, width)
            if bid >= start:
                r_lo = Int32(3)
                lo = (bid - start) * width
                hi = cutlass.min(n3, lo + width)
        if (lo >= hi) & (bid != 0):
            exit_thread()
        if tidx == 0:
            for i in cutlass.range_constexpr(self.stages):
                cute.arch.mbarrier_init(kv_full + i, 1)
                cute.arch.mbarrier_init(kv_empty + i, 1)
                cute.arch.mbarrier_init(sc_empty + i, 128 * self.epi_split)
            if cutlass.const_expr(self.rows == 6):
                for i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(q_full + i, 1)
                    cute.arch.mbarrier_init(q_empty + i, 1 + self.epi_warps)
            else:
                cute.arch.mbarrier_init(q_full, 1)
            for i in cutlass.range_constexpr(self.epi_groups):
                cute.arch.mbarrier_init(acc_full + i, 1)
                cute.arch.mbarrier_init(acc_empty + i, 128 * self.epi_split)
            cute.arch.mbarrier_init_fence()
        if warp == self.producer:
            cpasync.prefetch_descriptor(tma_k)
            cpasync.prefetch_descriptor(tma_q)

        tmem = utils.TmemAllocator(
            st.tmem_hold.ptr,
            barrier_for_retrieve=cutlass.pipeline.NamedBarrier(
                barrier_id=1, num_threads=self.score_threads
            ),
            allocator_warp_id=self.mma_warp,
        )
        tmem.allocate(self.columns)
        tmem.wait_for_alloc()
        tmem_ptr = tmem.retrieve_ptr(Float32)
        acc_shape = mma.partition_shape_C(self.tiler[:2])
        acc_fake = mma.make_fragment_C(cute.append(acc_shape, self.epi_groups))
        tAcc = cute.make_tensor(tmem_ptr, acc_fake.layout)

        cute.arch.sync_threads()
        if cutlass.const_expr(self.rows == 6):
            if warp < self.producer:  # producer and MMA wait after old keys
                cute.arch.griddepcontrol_wait()
        else:
            if warp != self.producer:  # the producer waits after its prefetch
                cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        gQ = cute.local_tile(
            mQ, cute.slice_(self.tiler, (0, None, None)), (None, None, None)
        )
        thr_mma = mma.get_slice(0)
        tCgQ = thr_mma.partition_B(gQ)
        tQsQ, tQgQ = cpasync.tma_partition(
            tma_q,
            0,
            cute.make_layout(1),
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgQ, 0, 3),
        )
        gK = cute.local_tile(mK, (PAGE, DIM), (None, None, None))
        tKsK, tKgK = cpasync.tma_partition(
            tma_k,
            0,
            cute.make_layout(1),
            cute.group_modes(sPage, 0, 2),
            cute.group_modes(gK, 0, 2),
        )
        it = Int32(0)  # tiles issued / consumed by this role
        g = lo
        r = r_lo
        max_page = table[2] - 1
        blocks = scales.shape[0]
        if cutlass.const_expr(self.rows == 6):
            one_n_req = Int32(0)
            one_n_k0 = g * TILE
            one_n_nt = cutlass.max(Int32(0), hi - g)
            one_n_page = Int32(0)
            one_n_end = Int32(0)
            one_skip = Int32(0)
            if warp >= self.producer:
                if one_n_nt > 0:
                    one_n_page = table_entry(
                        table, one_n_req, cutlass.min(one_n_k0 // PAGE + lane, max_page)
                    )
                    one_n_end = row_ends[cutlass.min(lane, Q - 1)]
                    one_old = cute.arch.shuffle_sync(one_n_end, 0) - Int32(1)
                    # Only complete 128-key tiles older than the first new
                    # key are safe before the PDL wait. Split the first
                    # four stages by parity. Both warps wait before the
                    # producer continues alone with the remaining tiles.
                    one_eligible = cutlass.max(Int32(0), one_old - one_n_k0) >> 7
                    one_skip = cutlass.min(
                        one_eligible, cutlass.min(one_n_nt, Int32(self.stages))
                    )
                    for one_t in cutlass.range(
                        warp - self.producer, one_skip, 2, unroll=1
                    ):
                        self.issue_tile(
                            one_n_page,
                            one_t,
                            one_t,
                            blocks,
                            scales,
                            sSc,
                            tma_k,
                            tKgK,
                            tKsK,
                            kv_full,
                            kv_empty,
                            sc_empty,
                        )
                cute.arch.griddepcontrol_wait()
        if warp == self.producer:
            if cutlass.const_expr(self.rows == 6):
                n_req, n_nt = one_n_req, one_n_nt
                n_page, n_end, skip = one_n_page, one_n_end, one_skip
            else:
                n_req = Int32(0)
                n_k0 = Int32(0)
                n_nt = Int32(0)
                if cutlass.const_expr(self.paired_pages):
                    n_page0 = Int32(0)
                    n_page1 = Int32(0)
                    n_end = Int32(0)
                    if g < hi:
                        n_req, n_k0, n_nt = r, g * TILE, hi - g
                        col = n_k0 // PAGE + 2 * lane
                        n_page0 = table_entry(table, n_req, cutlass.min(col, max_page))
                        n_page1 = table_entry(
                            table, n_req, cutlass.min(col + 1, max_page)
                        )
                        n_end = row_ends[n_req * Q + cutlass.min(lane, Q - 1)]
                    n_page = (n_page0, n_page1)
                else:
                    n_page = Int32(0)
                    n_end = Int32(0)
                    if g < hi:
                        n_req, n_k0, n_nt = r, g * TILE, hi - g
                        n_page = table_entry(
                            table, n_req, cutlass.min(n_k0 // PAGE + lane, max_page)
                        )
                        n_end = row_ends[n_req * Q + cutlass.min(lane, Q - 1)]
                skip = Int32(0)  # the first item's tiles issued ahead of the PDL wait
                if n_nt > 0:
                    # Keys from this step's first verify row's own key on are new
                    # (DsaIndex inserts them): only whole tiles before it.
                    old = cute.arch.shuffle_sync(n_end, 0) - Int32(1)
                    ahead = cutlass.min(n_nt, Int32(self.stages))
                    for t in cutlass.range(ahead, unroll=1):
                        if (skip == t) & (n_k0 + (t + Int32(1)) * Int32(TILE) <= old):
                            self.issue_tile(
                                n_page, t, it, blocks, scales, sSc, tma_k, tKgK,
                                tKsK, kv_full, kv_empty, sc_empty,
                            )  # fmt: skip
                            skip += 1
                            it += 1
                cute.arch.griddepcontrol_wait()
            if n_nt > 0:
                req, ntile, my_page, my_end = n_req, n_nt, n_page, n_end
                qs = Int32(0)
                if cutlass.const_expr(self.rows == 6):
                    # Only one item, so the empty phase starts at parity 1.
                    cute.arch.mbarrier_wait(q_empty + qs, 1)
                if lane < Q:
                    sEnd[lane, qs] = my_end
                cute.arch.sync_warp()
                q_tx = self.q_bytes + self.n * self.w_bytes
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(q_full + qs, q_tx)
                    bulk_g2s(
                        sW.iterator + qs * self.n,
                        weights.iterator + req * Q * HEADS,
                        q_full + qs,
                        self.n * self.w_bytes,
                    )
                cute.copy(
                    tma_q,
                    tQgQ[(None, req, 0, 0)],
                    tQsQ[(None, qs)],
                    tma_bar_ptr=q_full + qs,
                )
                if cutlass.const_expr(self.rows == 6):
                    for t in cutlass.range(skip, ntile, unroll=1):
                        self.issue_tile(
                            my_page,
                            t,
                            t,
                            blocks,
                            scales,
                            sSc,
                            tma_k,
                            tKgK,
                            tKsK,
                            kv_full,
                            kv_empty,
                            sc_empty,
                        )
                else:
                    for t in cutlass.range(ntile, unroll=1):
                        if t >= skip:
                            self.issue_tile(
                                my_page, t, it, blocks, scales, sSc, tma_k, tKgK,
                                tKsK, kv_full, kv_empty, sc_empty,
                            )  # fmt: skip
                            it += 1
                    skip = Int32(0)
        elif warp == self.mma_warp:
            tCrA = mma.make_fragment_A(sA)
            tCrB = mma.make_fragment_B(sB)
            if g < hi:
                ntile = hi - g
                qs = Int32(0)
                cute.arch.mbarrier_wait(q_full + qs, 0)
                for _t in cutlass.range(ntile, unroll=1):
                    stage = it % self.stages
                    a = it % self.epi_groups
                    cute.arch.mbarrier_wait(
                        acc_empty + a, ((it // self.epi_groups) & 1) ^ 1
                    )
                    cute.arch.mbarrier_wait(kv_full + stage, (it // self.stages) & 1)
                    fence_tmem()  # after the epilogue's release
                    # Reconverge after the per-thread waits: cute.gemm and the
                    # commits below each elect one lane, and tcgen05.commit
                    # tracks only the MMAs its own lane issued. Defensive only:
                    # it did NOT change the rate of the FP8-cache flake (one or
                    # two warps' keys of a tile wrong: 0.3-0.6 % of runs of
                    # test_fused_indexer_selects_exact_topk[wide320-36-2048]),
                    # whose cause was the epilogue's key-scale read released
                    # before it was performed (the proxy fence in item_tiles).
                    cute.arch.sync_warp()
                    mma.set(tcgen05.Field.ACCUMULATE, False)
                    for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                        cute.gemm(
                            mma,
                            tAcc[(None, None, None, a)],
                            tCrA[(None, None, kb, stage)],
                            tCrB[(None, None, kb, qs)],
                            tAcc[(None, None, None, a)],
                        )
                        mma.set(tcgen05.Field.ACCUMULATE, True)
                    with cute.arch.elect_one():
                        tcgen05.commit(kv_empty + stage)
                        tcgen05.commit(acc_full + a)
                    it += 1
                if cutlass.const_expr(self.rows == 6):
                    with cute.arch.elect_one():
                        tcgen05.commit(q_empty + qs)
        else:
            # Epilogue: warpgroups 2 acc and 2 acc + 1 own TMEM accumulator acc
            # (every other tile), the first the first ceil(q / 2) rows, the
            # second the rest.
            acc = warp // 4 // self.epi_split
            part = warp // 4 % self.epi_split
            lt = tidx % 128
            ld_atom = cute.make_copy_atom(
                tcgen05.Ld32x32bOp(tcgen05.Repetition(HEADS)), Float32
            )
            acc_cols = cute.flat_divide(_mn_layout(tAcc), (TILE, HEADS))
            t2r = tcgen05.make_tmem_copy(ld_atom, acc_cols[(None, None, 0, 0, 0)])
            thr = t2r.get_slice(lt)
            tAll = thr.partition_S(acc_cols)
            cD = thr.partition_D(cute.make_identity_tensor((TILE, HEADS)))
            bases = logits.iterator.toint(), tops.iterator.toint()
            if g < hi:
                req, k0, ntile = r, g * TILE, hi - g
                pitch = Int64(self.pitch)
                row0 = Int64(req * Q) * pitch
                qs = Int32(0)
                cute.arch.mbarrier_wait(q_full + qs, 0)
                # This part's rows' BF16 head weights (BF16x2 words), for every
                # tile of the item.
                mid = -(-Q // self.epi_split)
                item = (k0, ntile, it, acc, lt, qs, row0, pitch)
                epi_bars = (kv_full, sc_empty, acc_full, acc_empty)
                views = (sSc, sW, sEnd, t2r, tAll, cD, bases)
                if part == 0:
                    self.item_tiles(0, mid, item, epi_bars, views)
                else:
                    self.item_tiles(mid, Q, item, epi_bars, views)
                it += ntile
                if cutlass.const_expr(self.rows == 6):
                    # Finish reading sW and sEnd before retiring the Q stage.
                    cute.arch.fence_proxy("async.shared", space="cta")
                    cute.arch.sync_warp()
                    if lane == 0:
                        cute.arch.mbarrier_arrive(q_empty + qs)

        cute.arch.sync_threads()
        if warp == self.mma_warp:
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)


class StreamingIndexerScore(SingleItemIndexerScore):
    """Reduce one row at a time for selected standalone k5 batches."""

    @cute.jit
    def rows_out(
        self,
        lo: cutlass.Constexpr[int],
        hi: cutlass.Constexpr[int],
        t2r,
        tAll,
        cD,
        sW,
        sEnd,
        rows,
        bases,
    ):
        """Reduce one row at a time to keep packed head scores short-lived."""
        row0, pitch, key, kscale, qs, acc, lt = rows
        out_base, tops_base, release, weights = bases
        # tcgen05.ld's registers are valid only after tcgen05.wait::ld: each row
        # is packed after the wait that covers its load, while the next row's
        # load is in flight (reading a row right after its own load gave wrong
        # logits for one warp's 32 keys, ~1 in 100 runs of the wide240 test).
        totals = []
        frags = [cute.make_fragment_like(cD, Float32) for _ in range(lo, hi)]
        if cutlass.const_expr(lo < hi):
            cute.copy(t2r, tAll[(None, None, None, 0, lo, acc)], frags[0])
            cute.arch.fence_view_async_tmem_load()
        for tok in cutlass.range_constexpr(lo, hi):
            if cutlass.const_expr(tok + 1 < hi):
                nxt = tAll[(None, None, None, 0, tok + 1, acc)]
                cute.copy(t2r, nxt, frags[tok + 1 - lo])
            frag = frags[tok - lo]
            if cutlass.const_expr(tok + 1 == hi):
                fence_tmem(before=True)
                cute.arch.mbarrier_arrive(release)
            pairs = [relu_bf16x2(frag[h], frag[h + 1]) for h in range(0, HEADS, 2)]
            row_w = self.row_weights(sW, qs, tok, tok + 1)[0]
            # Stock's precision (DeepGEMM SM100 paged MQA logits): each head's
            # relu(q . k) rounded to BF16, the BF16 head weights accumulated by
            # BF16 FMAs in two BF16x2 sums (heads 4i, 4i + 1 and 4i + 2, 4i + 3),
            # then summed in BF16. FP8: the key's UE8M0 scale (a power of two,
            # inside DeepGEMM's MMA) scales the BF16 result exactly; MXFP4: the
            # scales are in the MMA (kscale 1).
            s0 = Uint32(0)
            s1 = Uint32(0)
            for h in cutlass.range_constexpr(0, HEADS, 8):
                w = row_w[h // 2 : h // 2 + 4]
                s0 = fma_bf16x2(pairs[h // 2], w[0], s0)
                s1 = fma_bf16x2(pairs[h // 2 + 1], w[1], s1)
                s0 = fma_bf16x2(pairs[h // 2 + 2], w[2], s0)
                s1 = fma_bf16x2(pairs[h // 2 + 3], w[3], s1)
            pair = add_bf16x2(s0, s1)
            total = add_bf16x2(pair, pair >> Uint32(16)) & Uint32(0xFFFF)
            totals.append(total)
            if cutlass.const_expr(tok + 1 < hi):
                cute.arch.fence_view_async_tmem_load()
        for tok in cutlass.range_constexpr(lo, hi):
            bits = bf16_bits(bits_float(totals[tok - lo] << Uint32(16)) * kscale)
            element = row0 + Int64(tok) * pitch + Int64(key)
            if cutlass.const_expr(self.warp_max):
                ordered_score = Uint32(0)
                if key < sEnd[tok, qs]:
                    store_b16(out_base + element * 2, bits)
                    ordered_score = order16(bits)
                warp_peak = summary_max(ordered_score)
                if (
                    (lt % 32 == 0)
                    & (key < sEnd[tok, qs])
                    & (sEnd[tok, qs] >= Int32(16384))
                ):
                    store_b16_nc(tops_base + (element >> 5) * 2, warp_peak)
            else:
                if key < sEnd[tok, qs]:
                    store_b16(out_base + element * 2, bits)


# --------------------------------------------------------------------------
# Select
# --------------------------------------------------------------------------
# The select of a long row over a cluster of CTAs (IndexerSelect(clusters=C)).
CLUSTER_MAX = 8  # CTAs per row (the portable cluster size)
# Rows of fewer vector maxima select on one CTA: below about this length the cluster's
# barriers cost more than the split saves.
SPLIT_FROM = 20480


def select_cluster(rows: int, ctas: int) -> int:
    """CTAs per row: the largest power of two up to CLUSTER_MAX that keeps every
    row's cluster resident at once (rows * C <= SM count)."""
    c = 1
    while c * 2 <= CLUSTER_MAX and rows * c * 2 <= ctas:
        c *= 2
    return c


@asm(Uint32)
def ld_cluster_u32(pointer, rank):
    """The word at `pointer` of cluster CTA `rank`'s shared memory."""
    code = "{ .reg .b32 a; mapa.shared::cluster.u32 a, $1, $2; "
    code += "ld.shared::cluster.u32 $0, [a]; }"
    return code, "=r,r,r,~{memory}", (pointer, Int32(rank))


@asm()
def st_cluster_u32(pointer, rank, value):
    """Store a word at `pointer` of cluster CTA `rank`'s shared memory."""
    code = "{ .reg .b32 a; mapa.shared::cluster.u32 a, $0, $1; "
    code += "st.shared::cluster.u32 [a], $2; }"
    return code, "r,r,r,~{memory}", (pointer, Int32(rank), Uint32(value))


class IndexerSelect:
    """The exact top-`topk` of every row (one CTA per row) -> `out` [rows,
    topk]: the physical KV rows (`block_rows` rows per `page`-token block of
    the MLA cache: 64, or e.g. 9216 in hybrid models whose attention pages
    match the mamba state's) of the selected keys in key order,
    -1 past the row's count, and `valid` [rows]: the counts. `ids`
    (`logical`): the key indices too.

    The K-th largest of the scorer's per-8 vector maxima bounds the K-th largest
    key from below (each of those vectors holds a key at least as large), so only
    the keys at or above it, about K of them, are candidates: pass 1
    histograms the maxima (a row of fewer than K vectors: its keys), pass 2
    gathers the candidates in key order, and a radix select over them (11-bit bin,
    then the low 5 bits) finds the threshold. Rows whose candidates overflow the
    shared list take the exact select over every key."""

    def __init__(
        self,
        rows: int,
        q: int,
        topk: int,
        logical: bool = False,
        release=True,
        page: int = PAGE,
        clusters: int = 1,
    ):
        assert topk % SELECT_THREADS == 0 and rows % q == 0
        assert page > 0, page
        self.rows, self.q, self.topk, self.logical = rows, q, topk, logical
        # CTAs per row (a cluster): rows of at least SPLIT_FROM vectors split the
        # length-proportional passes over them; 1 compiles the single-CTA select.
        self.clusters = clusters
        # release: launch the next kernel early (PDL). Off when it reads the rows
        # without waiting for this grid first (FlashInfer prims_ts' split-KV decode
        # launches with PDL but does not wait before it reads its indices).
        self.release = release
        self.page = page

    @cute.jit
    def pdl(self):
        cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(self.release):
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def __call__(
        self,
        logits: cute.Tensor,
        tops: cute.Tensor,
        row_ends: cute.Tensor,
        table_address: Int64,
        table_pitch: Int32,
        block_rows: Int32,
        out: cute.Tensor,
        valid: cute.Tensor,
        ids: cute.Tensor,
        s,
    ):
        table = (table_address, table_pitch, Int32(0))
        args = (logits, tops, row_ends, table, block_rows, out, valid, ids)
        if cutlass.const_expr(self.clusters > 1):
            self.kernel(args).launch(
                grid=(self.rows * self.clusters, 1, 1),
                block=(SELECT_THREADS, 1, 1),
                cluster=(self.clusters, 1, 1),
                stream=s,
                use_pdl=True,
            )
        else:
            self.kernel(args).launch(
                grid=(self.rows, 1, 1),
                block=(SELECT_THREADS, 1, 1),
                stream=s,
                use_pdl=True,
            )

    @cute.jit
    def emit(self, out, ids, table, request, row, pos, key, block_rows):
        size: cutlass.Constexpr = self.page
        block = key // size
        page = table_entry(table, request, block)
        out[row, pos] = page * block_rows + (key - block * size)
        if cutlass.const_expr(self.logical):
            ids[row, pos] = key

    @cute.jit
    def vector(self, address, v):
        return load_words(address + Int64(v) * 16, count=4)

    @cute.jit
    def vector_top(self, tops_s, tops_address, v):
        """Vector `v`'s largest key: pass 1 kept the first TOPS in shared
        memory."""
        top = Uint32(0)
        if v < TOPS:  # noqa: SIM108 (a branch: the global load stays conditional)
            top = Uint32(tops_s[v])
        else:
            top = load_u16(tops_address + Int64(v) * 2)
        return top

    @cute.jit
    def count_at_least(self, keys, v, length, low) -> Uint32:
        n = Uint32(0)
        for e in cutlass.range_constexpr(8):
            if half(keys, e) >= low and v * 8 + e < length:
                n += Uint32(1)
        return n

    @cute.jit
    def publish(self, whist, wabove, pub, tid):
        """Into `pub`: the low-digit histogram and the count above its bin."""
        if tid < LOW:
            total = Uint32(0)
            for w in cutlass.range_constexpr(SELECT_WARPS):
                total += whist[tid, w]
            pub[tid] = total
        if tid == LOW:
            total = Uint32(0)
            for w in cutlass.range_constexpr(SELECT_WARPS):
                total += wabove[w]
            pub[LOW] = total
        cute.arch.sync_threads()

    @cute.jit
    def resolve(self, pub, info, whist, wabove, wpre, above_high, warp, lane):
        """From `pub` and `above_high` (keys above the threshold's bin):
        info[4] = the threshold's low digit, info[5] = the ties at the threshold
        to take, and wpre = each warp's count of keys above the threshold and of
        ties before it (in key order)."""
        if warp == 0:
            need = Uint32(self.topk) - above_high
            low, above_low = low_digit(pub[lane], need, lane)
            take = need - above_low
            a = Uint32(0)
            ties = Uint32(0)
            if lane < SELECT_WARPS:
                a = wabove[lane]
                for b in cutlass.range_constexpr(LOW):
                    if Uint32(b) > low:
                        a += whist[b, lane]
                ties = whist[Int32(low), lane]
            a_incl = warp_inclusive(a, lane)
            t_incl = warp_inclusive(ties, lane)
            if lane < SELECT_WARPS:
                wpre[0, lane] = a_incl - a
                wpre[1, lane] = t_incl - ties
            if lane == 0:
                info[4] = Int32(low)
                info[5] = Int32(take)
        cute.arch.sync_threads()

    @cute.jit
    def write_selected(
        self, keys, indices, n, threshold, take, carry_a, carry_t, lane, emit_args
    ):
        """One warp round of the ordered output: `n` (0/1) per lane of key
        `keys` at `indices`; returns the carries."""
        out, ids, table, request, row, block_rows = emit_args
        n_a = Uint32(0)
        n_t = Uint32(0)
        if n != Uint32(0):
            if keys > threshold:
                n_a = Uint32(1)
            elif keys == threshold:
                n_t = Uint32(1)
        packed = (n_a << Uint32(16)) | n_t
        inclusive = warp_inclusive(packed, lane)
        exclusive = inclusive - packed
        total = cute.arch.shuffle_sync(inclusive, 31)
        pos_a = carry_a + (exclusive >> Uint32(16))
        pos_t = carry_t + (exclusive & Uint32(0xFFFF))
        if n_a != Uint32(0):
            pos = Int32(pos_a + cutlass.min(pos_t, take))
            self.emit(out, ids, table, request, row, pos, indices, block_rows)
        if n_t != Uint32(0) and pos_t < take:
            pos = Int32(pos_a + pos_t)
            self.emit(out, ids, table, request, row, pos, indices, block_rows)
        return carry_a + (total >> Uint32(16)), carry_t + (total & Uint32(0xFFFF))

    @cute.jit
    def exact(self, sm, address, length, emit_args, tid, warp, lane):
        """The exact select over every key of the row (11-bit, then 5-bit
        histograms): the fallback of rows whose candidates overflow the list,
        e.g. rows of many equal logits."""
        hist, whist, wabove, wpre, pub, scan, info = sm
        K = self.topk
        vectors = (length + 7) // 8
        per_warp = (vectors + SELECT_WARPS - 1) // SELECT_WARPS
        w0 = cutlass.min(warp * per_warp, vectors)
        w1 = cutlass.min(w0 + per_warp, vectors)
        for b in cutlass.range(tid, BINS, SELECT_THREADS, unroll=1):
            hist[b] = Uint32(0)
        whist[lane, warp] = Uint32(0)
        cute.arch.sync_threads()
        for v in cutlass.range(w0 + lane, w1, 32, unroll=1):
            keys = vector_keys(self.vector(address, v), v, length)
            for e in cutlass.range_constexpr(8):
                if v * 8 + e < length:
                    shared_add(hist.iterator + (half(keys, e) >> Uint32(5)), 1)
        cute.arch.sync_threads()
        topdown(hist, BINS, Uint32(K), info, 2, scan, tid, warp, lane)
        high = Uint32(info[2])
        above = Uint32(0)
        for v in cutlass.range(w0 + lane, w1, 32, unroll=1):
            keys = vector_keys(self.vector(address, v), v, length)
            for e in cutlass.range_constexpr(8):
                if v * 8 + e < length:
                    key = half(keys, e)
                    if (key >> Uint32(5)) > high:
                        above += Uint32(1)
                    elif (key >> Uint32(5)) == high:
                        target = whist.iterator + warp * LOW + (key & Uint32(31))
                        shared_add(target, 1)
        for i in cutlass.range_constexpr(5):
            above += cute.arch.shuffle_sync_bfly(above, 1 << i)
        if lane == 0:
            wabove[warp] = above
        cute.arch.sync_threads()
        self.publish(whist, wabove, pub, tid)
        self.resolve(pub, info, whist, wabove, wpre, Uint32(info[3]), warp, lane)
        threshold = (high << Uint32(5)) | Uint32(info[4])
        take = Uint32(info[5])
        carry_a = wpre[0, warp]
        carry_t = wpre[1, warp]
        out, ids, table, request, row, block_rows = emit_args
        for base in cutlass.range(w0, w1, 32, unroll=1):
            v = base + lane
            keys = [Uint32(0), Uint32(0), Uint32(0), Uint32(0)]
            if v < w1:
                keys = vector_keys(self.vector(address, v), v, length)
            n_a = Uint32(0)
            n_t = Uint32(0)
            for e in cutlass.range_constexpr(8):
                if v < w1 and v * 8 + e < length:
                    if half(keys, e) > threshold:
                        n_a += Uint32(1)
                    elif half(keys, e) == threshold:
                        n_t += Uint32(1)
            packed = (n_a << Uint32(16)) | n_t
            inclusive = warp_inclusive(packed, lane)
            exclusive = inclusive - packed
            total = cute.arch.shuffle_sync(inclusive, 31)
            pos_a = carry_a + (exclusive >> Uint32(16))
            pos_t = carry_t + (exclusive & Uint32(0xFFFF))
            if packed != Uint32(0):
                for e in cutlass.range_constexpr(8):
                    key = half(keys, e)
                    if v * 8 + e < length:
                        if key > threshold:
                            pos = Int32(pos_a + cutlass.min(pos_t, take))
                            self.emit(
                                out,
                                ids,
                                table,
                                request,
                                row,
                                pos,
                                v * 8 + e,
                                block_rows,
                            )
                            pos_a += Uint32(1)
                        elif key == threshold:
                            if pos_t < take:
                                pos = Int32(pos_a + pos_t)
                                self.emit(
                                    out,
                                    ids,
                                    table,
                                    request,
                                    row,
                                    pos,
                                    v * 8 + e,
                                    block_rows,
                                )
                            pos_t += Uint32(1)
            carry_a += total >> Uint32(16)
            carry_t += total & Uint32(0xFFFF)

    @cute.kernel
    def kernel(self, args):
        logits, tops, row_ends, table, block_rows, out, valid, ids = args
        Q, K = self.q, self.topk
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        row = bid // self.clusters
        # This CTA's rank in the row's cluster; CTA 0 leads (the only one at 1).
        crank = bid % self.clusters
        lead = True
        if cutlass.const_expr(self.clusters > 1):
            lead = crank == 0
        warp = cute.arch.make_warp_uniform(tid // 32)
        lane = tid % 32
        request = row // Q

        smem = utils.SmemAllocator()
        hist = smem.allocate_tensor(Uint32, cute.make_layout(BINS), 16)
        whist = smem.allocate_tensor(Uint32, cute.make_layout((LOW, SELECT_WARPS)), 16)
        wabove = smem.allocate_tensor(Uint32, cute.make_layout(SELECT_WARPS), 16)
        wpre = smem.allocate_tensor(Uint32, cute.make_layout((2, SELECT_WARPS)), 16)
        pub = smem.allocate_tensor(Uint32, cute.make_layout(LOW + 1), 16)
        scan = smem.allocate_tensor(Uint32, cute.make_layout(SELECT_WARPS), 16)
        info = smem.allocate_tensor(Int32, cute.make_layout(8), 16)
        fine_hist = smem.allocate_tensor(Uint32, cute.make_layout(FINE), 16)
        cand_index = smem.allocate_tensor(Int32, cute.make_layout(CANDIDATES), 16)
        hot_list = smem.allocate_tensor(Int32, cute.make_layout(HOT), 16)
        cand_key = smem.allocate_tensor(Uint32, cute.make_layout(CANDIDATES), 16)
        tops_s = smem.allocate_tensor(cutlass.Uint16, cute.make_layout(TOPS), 16)
        # The cluster's sums (the same allocation order in every CTA: DSMEM peers).
        ghist = smem.allocate_tensor(Uint32, cute.make_layout(BINS), 16)
        lfine = smem.allocate_tensor(Uint32, cute.make_layout(LOW), 16)
        xcount = smem.allocate_tensor(Uint32, cute.make_layout(4), 16)

        # This row's logits: request ``request``'s row ``row % Q`` of the scratch.
        if warp == 0:
            before = Int32(0)
            for base in cutlass.range(0, request + 1, 32, unroll=1):
                r = base + lane
                tiles = Int32(0)
                if r < request:
                    tiles = request_tiles(row_ends, r, Q, K)
                for i in cutlass.range_constexpr(5):
                    tiles += cute.arch.shuffle_sync_bfly(tiles, 1 << i)
                before += tiles
            if lane == 0:
                info[0] = before
                info[1] = request_tiles(row_ends, request, Q, K)
        for b in cutlass.range(tid, BINS, SELECT_THREADS, unroll=1):
            hist[b] = Uint32(0)
        whist[lane, warp] = Uint32(0)
        if tid < FINE:
            fine_hist[tid] = Uint32(0)
        if tid < LOW:
            lfine[tid] = Uint32(0)
        cute.arch.sync_threads()
        length = row_ends[row]
        emit_args = out, ids, table, request, row, block_rows
        if length <= K:
            if lead:
                # Short-context bypass: every key, no logits.
                self.pdl()
                n = cutlass.max(length, Int32(0))
                for e in cutlass.range(tid, K, SELECT_THREADS, unroll=1):
                    if e < n:
                        self.emit(out, ids, table, request, row, e, e, block_rows)
                    else:
                        out[row, e] = Int32(-1)
                        if cutlass.const_expr(self.logical):
                            ids[row, e] = Int32(-1)
                if tid == 0:
                    valid[row] = n
        else:
            element = Int64(info[0]) * Int64(TILE * Q)
            element += Int64(row % Q) * Int64(info[1]) * Int64(TILE)
            address = logits.iterator.toint() + element * 2
            tops_address = tops.iterator.toint() + (element >> 3) * 2
            vectors = (length + 7) // 8
            # Under 2K vectors the K-th largest maximum bounds loosely: histogram
            # the keys (the bound is then the threshold's own bin).
            dense = vectors < 2 * K
            split = False
            if cutlass.const_expr(self.clusters > 1):
                split = not dense and vectors >= SPLIT_FROM
            b0 = Uint32(0)
            low = Uint32(0)
            hot = Uint32(0)
            if split:
                # This CTA's contiguous share of the row's vectors (whole 16-byte
                # chunks).
                C = self.clusters
                seg = ((vectors + C - 1) // C + 7) // 8 * 8
                s0 = cutlass.min(crank * seg, vectors)
                s1 = cutlass.min(s0 + seg, vectors)
                nvec = s1 - s0
                seg_tops = tops_address + Int64(s0) * 2
                run = (nvec + SELECT_THREADS - 1) // SELECT_THREADS
                run = run + 1 - run % 2
                l0 = cutlass.min(tid * run, nvec)
                l1 = cutlass.min(l0 + run, nvec)
                self.pdl()
                # Pass 1 (share): the maxima into shared memory, their histogram.
                chunks = (nvec + 7) // 8
                for base in cutlass.range(0, chunks, SELECT_THREADS * UNROLL, unroll=1):
                    batch = []
                    for u in cutlass.range_constexpr(UNROLL):
                        j = base + u * SELECT_THREADS + tid
                        words = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                        if j < chunks:
                            words = load_16b(seg_tops + Int64(j) * 16)
                        batch.append(words)
                    for u in cutlass.range_constexpr(UNROLL):
                        j = base + u * SELECT_THREADS + tid
                        if j < chunks:
                            if j * 8 < TOPS:
                                store_shared_words(tops_s.iterator + j * 8, batch[u])
                            for e in cutlass.range_constexpr(8):
                                if j * 8 + e < nvec:
                                    bin_ = half(batch[u], e) >> Uint32(5)
                                    shared_add(hist.iterator + bin_, 1)
                cute.arch.sync_threads()
                cute.arch.cluster_arrive()  # release: the shares' histograms
                cute.arch.cluster_wait()  # acquire
                # The row's histogram: every CTA sums the cluster's in rank order.
                for b in cutlass.range(tid, BINS, SELECT_THREADS, unroll=1):
                    total = Uint32(0)
                    for r in cutlass.range_constexpr(self.clusters):
                        total += ld_cluster_u32(hist.iterator + b, r)
                    ghist[b] = total
                cute.arch.sync_threads()
                topdown(ghist, BINS, Uint32(K), info, 2, scan, tid, warp, lane)
                b0 = Uint32(info[2])
                low = b0 << Uint32(5)
                # The low 5 bits of the maxima in bin b0 (share), summed over the
                # cluster: the bound becomes the K-th largest vector maximum.
                for v in cutlass.range(l0, l1, unroll=1):
                    top = self.seg_top(tops_s, seg_tops, v)
                    if (top >> Uint32(5)) == b0:
                        shared_add(lfine.iterator + (top & Uint32(31)), 1)
                cute.arch.sync_threads()
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
                if warp == 0:
                    g = Uint32(0)
                    for r in cutlass.range_constexpr(self.clusters):
                        g += ld_cluster_u32(lfine.iterator + lane, r)
                    need = Uint32(K) - Uint32(info[3])
                    digit, _ = low_digit(g, need, lane)
                    if lane == 0:
                        info[4] = Int32(low | digit)
                cute.arch.sync_threads()
                low = Uint32(info[4])
                # The share's hot vectors (largest key >= low): count, then the
                # cluster's rank-order prefix, then their indices into CTA 0's list.
                count = Uint32(0)
                for v in cutlass.range(l0, l1, unroll=1):
                    if self.seg_top(tops_s, seg_tops, v) >= low:
                        count += Uint32(1)
                slot, mine = block_exclusive(count, scan, warp, lane)
                if tid == 0:
                    xcount[0] = mine
                cute.arch.sync_threads()
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
                if tid == 0:
                    before_c = Uint32(0)
                    total_h = Uint32(0)
                    for r in cutlass.range_constexpr(self.clusters):
                        n_r = ld_cluster_u32(xcount.iterator, r)
                        if Int32(r) < crank:
                            before_c += n_r
                        total_h += n_r
                    xcount[1] = before_c
                    xcount[2] = total_h
                cute.arch.sync_threads()
                hot = xcount[2]
                if hot <= Uint32(HOT):
                    slot += xcount[1]
                    for v in cutlass.range(l0, l1, unroll=1):
                        if self.seg_top(tops_s, seg_tops, v) >= low:
                            st_cluster_u32(hot_list.iterator + slot, 0, s0 + v)
                            slot += Uint32(1)
                cute.arch.sync_threads()
                cute.arch.cluster_arrive()  # release: CTA 0's hot list
                cute.arch.cluster_wait()  # acquire; no CTA reads a peer after this
            elif lead:
                # Lane runs (in key order); an odd run spreads the lanes' shared reads
                # over the banks.
                run = (vectors + SELECT_THREADS - 1) // SELECT_THREADS
                run = run + 1 - run % 2
                l0 = cutlass.min(tid * run, vectors)
                l1 = cutlass.min(l0 + run, vectors)
                self.pdl()

                # Pass 1: histogram of the vector maxima (dense: of the keys).
                if dense:
                    for v in cutlass.range(tid, vectors, SELECT_THREADS, unroll=1):
                        keys = vector_keys(self.vector(address, v), v, length)
                        tops_s[v] = cutlass.Uint16(vector_max(keys))
                        for e in cutlass.range_constexpr(8):
                            if v * 8 + e < length:
                                bin_ = half(keys, e) >> Uint32(5)
                                shared_add(hist.iterator + bin_, 1)
                else:
                    chunks = (vectors + 7) // 8
                    for base in cutlass.range(
                        0, chunks, SELECT_THREADS * UNROLL, unroll=1
                    ):
                        batch = []
                        for u in cutlass.range_constexpr(UNROLL):
                            j = base + u * SELECT_THREADS + tid
                            words = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                            if j < chunks:
                                words = load_16b(tops_address + Int64(j) * 16)
                            batch.append(words)
                        for u in cutlass.range_constexpr(UNROLL):
                            j = base + u * SELECT_THREADS + tid
                            if j < chunks:
                                if j * 8 < TOPS:
                                    store_shared_words(
                                        tops_s.iterator + j * 8, batch[u]
                                    )
                                for e in cutlass.range_constexpr(8):
                                    if j * 8 + e < vectors:
                                        bin_ = half(batch[u], e) >> Uint32(5)
                                        shared_add(hist.iterator + bin_, 1)
                cute.arch.sync_threads()
                topdown(hist, BINS, Uint32(K), info, 2, scan, tid, warp, lane)
                b0 = Uint32(info[2])
                low = b0 << Uint32(5)
                if not dense:
                    # The low 5 bits of the maxima in bin b0: the bound becomes the
                    # K-th largest vector maximum.
                    for v in cutlass.range(l0, l1, unroll=1):
                        top = self.vector_top(tops_s, tops_address, v)
                        if (top >> Uint32(5)) == b0:
                            shared_add(fine_hist.iterator + (top & Uint32(31)), 1)
                    cute.arch.sync_threads()
                    if warp == 0:
                        need = Uint32(K) - Uint32(info[3])
                        digit, _ = low_digit(fine_hist[lane], need, lane)
                        if lane == 0:
                            info[4] = Int32(low | digit)
                    cute.arch.sync_threads()
                    if tid < LOW:
                        fine_hist[tid] = Uint32(0)
                    cute.arch.sync_threads()
                    low = Uint32(info[4])

                # Pass 2: the candidates (keys >= low) in key order. The hot vectors
                # (largest key >= low; about K of them) are listed from the maxima
                # in shared memory, then every thread loads a run of the list at
                # once, counts its keys >= low and writes them at its offset, with
                # their bins above b0 (the last bin also counts the keys past it).
                count = Uint32(0)
                for v in cutlass.range(l0, l1, unroll=1):
                    if self.vector_top(tops_s, tops_address, v) >= low:
                        count += Uint32(1)
                slot, hot = block_exclusive(count, scan, warp, lane)
                if hot <= Uint32(HOT):
                    for v in cutlass.range(l0, l1, unroll=1):
                        if self.vector_top(tops_s, tops_address, v) >= low:
                            hot_list[slot] = v
                            slot += Uint32(1)
                cute.arch.sync_threads()
            if lead:
                listed = Uint32(CANDIDATES + 1)
                if hot <= Uint32(HOT):
                    per = (hot + SELECT_THREADS - 1) // SELECT_THREADS
                    h0 = cutlass.min(Uint32(tid) * per, hot)
                    h1 = cutlass.min(h0 + per, hot)
                    batch = []
                    for u in cutlass.range_constexpr(HOT // SELECT_THREADS):
                        words = (Uint32(0), Uint32(0), Uint32(0), Uint32(0))
                        v = Int32(0)
                        if h0 + u < h1:
                            v = hot_list[h0 + u]
                            words = self.vector(address, v)
                        batch.append((v, words))  # type: ignore[arg-type]
                    count = Uint32(0)
                    for u in cutlass.range_constexpr(HOT // SELECT_THREADS):
                        v, words = batch[u]
                        if h0 + u < h1:
                            keys = vector_keys(words, v, length)
                            count += self.count_at_least(keys, v, length, low)
                    slot, listed = block_exclusive(count, scan, warp, lane)
                    if listed <= Uint32(CANDIDATES):
                        for u in cutlass.range_constexpr(HOT // SELECT_THREADS):
                            v, words = batch[u]
                            if h0 + u < h1:
                                keys = vector_keys(words, v, length)
                                for e in cutlass.range_constexpr(8):
                                    key = half(keys, e)
                                    if key >= low and v * 8 + e < length:
                                        cand_index[slot] = v * 8 + e
                                        cand_key[slot] = key
                                        fine = fine_bin_of(key, b0)
                                        shared_add(fine_hist.iterator + fine, 1)
                                        slot += Uint32(1)
                if tid == 0:
                    info[2] = Int32(FINE - 1)
                    info[3] = Int32(0)
                cute.arch.sync_threads()
                topdown(fine_hist, FINE, Uint32(K), info, 2, scan, tid, warp, lane)
                fine_bin = Uint32(info[2])
                above_fine = Uint32(info[3])
                # The last fine bin is open-ended: a threshold there falls back.
                sm = hist, whist, wabove, wpre, pub, scan, info
                if listed > Uint32(CANDIDATES) or fine_bin == Uint32(FINE - 1):
                    self.exact(sm, address, length, emit_args, tid, warp, lane)
                else:
                    # The low 5 bits of the candidates in the threshold's bin; each
                    # warp owns one contiguous share of the list.
                    share = (listed + SELECT_WARPS - 1) // SELECT_WARPS
                    first = cutlass.min(warp * share, listed)
                    last = cutlass.min(first + share, listed)
                    above = Uint32(0)
                    for i in cutlass.range(first + lane, last, 32, unroll=1):
                        key = cand_key[i]
                        fine = fine_bin_of(key, b0)
                        if fine > fine_bin:
                            above += Uint32(1)
                        elif fine == fine_bin:
                            shared_add(
                                whist.iterator + warp * LOW + (key & Uint32(31)), 1
                            )
                    for i in cutlass.range_constexpr(5):
                        above += cute.arch.shuffle_sync_bfly(above, 1 << i)
                    if lane == 0:
                        wabove[warp] = above
                    cute.arch.sync_threads()
                    self.publish(whist, wabove, pub, tid)
                    self.resolve(pub, info, whist, wabove, wpre, above_fine, warp, lane)
                    threshold = ((b0 + fine_bin) << Uint32(5)) | Uint32(info[4])
                    take = Uint32(info[5])
                    # Pass 3: the selected candidates' positions in key order.
                    carry_a = wpre[0, warp]
                    carry_t = wpre[1, warp]
                    for start in cutlass.range(first, last, 32, unroll=1):
                        i = start + lane
                        key = Uint32(0)
                        index = Int32(0)
                        n = Uint32(0)
                        if i < last:
                            key = cand_key[i]
                            index = cand_index[i]
                            n = Uint32(1)
                        carry_a, carry_t = self.write_selected(
                            key,
                            index,
                            n,
                            threshold,
                            take,
                            carry_a,
                            carry_t,
                            lane,
                            emit_args,
                        )
                if tid == 0:
                    valid[row] = Int32(K)

    @cute.jit
    def seg_top(self, tops_s, seg_address, v):
        """Vector `v` (of this CTA's share)'s largest key: the share's first TOPS
        in shared memory, the rest from the scorer's scratch."""
        top = Uint32(0)
        if v < TOPS:  # noqa: SIM108 (a branch: the global load stays conditional)
            top = Uint32(tops_s[v])
        else:
            top = load_u16(seg_address + Int64(v) * 2)
        return top


# --------------------------------------------------------------------------
# DCP local top-N
# --------------------------------------------------------------------------
LOCAL_CACHED = 2  # vectors a thread keeps in registers across the passes


@asm()
def shared_or(pointer, value):
    return "red.shared.or.b32 [$0], $1;", "r,r,~{memory}", (pointer, Uint32(value))


@cute.jit
def warp_topdown(
    hist, need: Uint32, lane: Int32, pair_bound: cutlass.Constexpr[bool] = False
):
    """One warp over the BINS-bin `hist`: (the bin where the counts summed from
    the top bin down reach `need`, the count above it); (0, 0) when they never
    do. Lane l first sums the 64 bins [BINS - 64 (l + 1), BINS - 64 l), then the
    warp splits the hit chunk two bins per lane."""
    per = BINS // 32
    first = BINS - per * (lane + 1)
    mine = Uint32(0)
    # Lane l reads its chunk from bin l on (mod 64): the 32 lanes hit 32
    # distinct banks at every step (reads from each chunk's start put every
    # lane on the same banks); the sum is the same.
    if cutlass.const_expr(pair_bound):
        # The bound histogram has <= 1024 votes total. Even the full
        # chunk sum has no carry between the two packed halfwords.
        for i in cutlass.range(per // 2, unroll=8):
            mine += hist[first // 2 + ((lane + i) & Int32(per // 2 - 1))]
        mine = (mine & Uint32(65535)) + (mine >> Uint32(16))
    else:
        for i in cutlass.range(per, unroll=8):
            mine += hist[first + ((lane + i) & Int32(per - 1))]
    above = warp_inclusive(mine, lane) - mine
    hit = Int32(-1)
    if above < need and above + mine >= need:
        hit = lane
    for i in cutlass.range_constexpr(5):
        hit = cutlass.max(hit, cute.arch.shuffle_sync_bfly(hit, 1 << i))
    bin_ = Uint32(0)
    above_bin = Uint32(0)
    if hit >= 0:
        start = cute.arch.shuffle_sync(above, hit)
        # Bins top - 2 lane and top - 2 lane - 1 of the hit chunk.
        top = BINS - per * hit - 1 - 2 * lane
        if cutlass.const_expr(pair_bound):
            packed = hist[top // 2]
            hi = packed >> Uint32(16)
            lo = packed & Uint32(65535)
        else:
            hi = hist[top]
            lo = hist[top - 1]
        pair = hi + lo
        prior = start + warp_inclusive(pair, lane) - pair
        found = Int32(-1)
        if prior < need and prior + pair >= need:
            found = lane
        for i in cutlass.range_constexpr(5):
            found = cutlass.max(found, cute.arch.shuffle_sync_bfly(found, 1 << i))
        bin_ = Uint32(top)
        above_bin = prior
        if prior + hi < need:
            bin_ = Uint32(top - 1)
            above_bin = prior + hi
        bin_ = cute.arch.shuffle_sync(bin_, found)
        above_bin = cute.arch.shuffle_sync(above_bin, found)
    return bin_, above_bin


LOCAL_CANDIDATES = 4096  # keys at or above the bound (more: every key re-read)
LOCAL_ABOVE_BITS = 10  # a scanned count: keys above the threshold (< n), then ties
# CTAs per row of the local top-N (one cluster per row), per DCP world size and rows;
# 1, or a shape not listed: one CTA per row. Split rows: see IndexerLocalTopk. Every
# setting selects the same keys in the same slots. C = 4 at 8 rows was chosen from
# C = 4 and 8 and rows 5 and 8 by a one-GPU kernel-chain benchmark, and adopted by an
# end-to-end A/B at c = 1 (TP16 + DCP16, DSpark k = 7) together with the DCP
# MlaQuery-after-IndexFront launch order (overlap.QUERY_AFTER_FRONT). Without that
# launch order the end-to-end A/B favored one CTA per row at short contexts.
# DCP8 entries (TP8 + DCP8, DSpark k = 4, 1-3 requests = 5-15 rows): set by a
# decode-step A/B there.
LOCAL_CLUSTER = {16: "8:4", 8: "5-15:4"}
LOCAL_SPLIT_FROM = 1024  # 8-key vectors: shorter rows select on CTA 0; tunable
# VLLM_KIMI_K3_LOW_LATENCY_DECODE=1: the local select per DCP size and batch
# "rows:C.S": C CTAs per row (one cluster) and the split threshold S (8-key vectors; at
# least LOCAL_SPLIT_FROM): rows of at least S vectors split over the C CTAs, shorter
# ones select on CTA 0 alone, as one CTA per row does. Every setting selects the same
# keys in the same slots. Long rows (several hundred thousand tokens of context) then no
# longer run on one SM. Measured faster in A/B (8-rank LocalTopk -> merge chain,
# synthetic 131K-600K and mixed contexts, and real logits). Opt-in; default off.
LOCAL_SPLIT = {8: "25-35:4.2048,40:3.2048"}
LOCAL_SPLIT_ON = envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE
# VLLM_KIMI_K3_LOW_LATENCY_DECODE=1 (DCP scorer, `pitch` > 0): the producer issues the
# first item's key tiles that hold only keys from before this step (their pages, scales
# and block-table entries are fixed for the step) ahead of the PDL wait, so they are in
# flight while the kernel before (DsaIndex: this step's keys and query) finishes. The
# same tiles and stages in the same order, so the same logits. Opt-in; default off.
SCORE_PREFETCH = envs.VLLM_KIMI_K3_LOW_LATENCY_DECODE
# K31_SCO=1 (DCP scorer on MXFP4 keys, `pitch` > 0): a tile schedule that puts the
# step's tiles on the scorer CTAs that launch first. Each CTA computes the schedule
# before the PDL wait (the row ends are step metadata, written before the graph
# runs). With at most one tile per CTA, CTA `bid` < T scores tile `bid`
# (IndexerScore.tile_range; the stock ranges spread the tiles over every CTA); with
# more, the stock key-balanced ranges stay. A CTA without a tile exits before it
# allocates anything (CTA 0 always waits, so the scorer still completes after the
# kernel before it). SCO_STAGES key stages, the 100 % shared-memory carveout
# IndexFront also asks for and each row's head weights read right before its FMA
# chain (fewer live registers) let a scorer CTA share an SM with IndexFront, so under
# SCORE_PREFETCH the old-key tiles are in flight before the wait. The same tiles,
# MMAs and epilogue arithmetic: the same logits. Default on with
# VLLM_KIMI_K3_LOW_LATENCY_DECODE, else off.
SCO = low_latency("K31_SCO") == "1"
SCO_STAGES = 6  # key tiles in flight per CTA under K31_SCO (FP4_STAGES otherwise)
# A cluster's shared words (CTA 0's copy is the cluster's): this CTA's candidate count
# and pass-4 count, then the shares' candidate prefix and total (CTA-local).
XC_COUNT, XC_SLOTS, XC_PREFIX = 0, 1, 2


# Served long-row split of the DCP exchange's local top-N (literal rows -> (C, split
# vectors)): at DCP8 48 rows (q 6 x 8 requests) a row of at least 4096 8-key vectors
# (32K local keys, a >= 262K-token request) splits over a 2-CTA cluster (96 CTAs, the
# stock cluster path: the same words). dsa_selfuse DSAS-C2, same-boot K31_AB on
# DP1x(TP8+DCP8): -0.34 ms/step at 48 rows (4 blocks -0.21..-0.51, NULL -0.06), no gain
# at 24 rows (+0.15), so 48 rows only. K31DSA_C2=0 restores the one-CTA select.
LOCAL_SPLIT_SERVED = {8: {48: (2, 4096)}}
C2_ON = os.environ.get("K31DSA_C2", "1") != "0"


def _served_split(world: int, rows: int):
    return LOCAL_SPLIT_SERVED.get(world, {}).get(rows) if C2_ON else None


def local_cluster(world: int, rows: int) -> int:
    """CTAs per row of the local top-N of `rows` rows at DCP `world`."""
    if LOCAL_SPLIT_ON:
        entry = batch_table(LOCAL_SPLIT.get(world, "")).get(rows)
        if entry is not None:
            return entry[0]
    served = _served_split(world, rows)
    if served is not None:
        return served[0]
    return batch_table(LOCAL_CLUSTER.get(world, "")).get(rows, 1)


def local_split(world: int, rows: int):
    """The split threshold (8-key vectors) of the local top-N of `rows` rows at DCP
    `world` (None: LOCAL_SPLIT_FROM)."""
    if LOCAL_SPLIT_ON:
        entry = batch_table(LOCAL_SPLIT.get(world, "")).get(rows)
        if entry is not None:
            return entry[1]
    served = _served_split(world, rows)
    if served is not None:
        return served[1]
    return None


@asm()
def or_cluster_u32(pointer, rank, value):
    """OR `value` into the word at `pointer` of cluster CTA `rank`'s shared
    memory."""
    code = "{ .reg .b32 a; mapa.shared::cluster.u32 a, $0, $1; "
    code += "red.shared::cluster.or.b32 [a], $2; }"
    return code, "r,r,r,~{memory}", (pointer, Int32(rank), Uint32(value))


@asm(Uint32, pure=True)
def shortest_code(value):
    return "redux.sync.min.u32 $0,$1,0xffffffff;", "=r,r", (Uint32(value),)


@asm(Uint32, pure=True)
def ordered_pair(word):
    # Sign-replicate bytes 1 and 3 to their respective halfwords.
    # LUT 0x1e is a ^ (b | c) for a=0xf0, b=0xcc, c=0xaa.
    code = "{ .reg .b32 m; prmt.b32 m, $1, $1, 0xbb99; "
    code += "lop3.b32 $0, $1, m, 0x80008000, 0x1e; }"
    return code, "=r,r", (Uint32(word),)


@asm()
def store_three(pointer, w0, w1, lo, hi):
    """Halves (w0, lo), (w1, hi) as the two 64-bit elements of one 16-byte
    relaxed system-scope store (the word in each element's low 32 bits)."""
    code = (
        "{ .reg .b64 ll0, ll1; mov.b64 ll0, {$1, $3}; mov.b64 ll1, {$2, $4}; "
        "st.relaxed.sys.global.v2.b64 [$0], {ll0, ll1}; }"
    )
    operands = (pointer, Uint32(w0), Uint32(w1), Uint32(lo), Uint32(hi))
    return code, "l,r,r,r,r,~{memory}", operands


@asm(Uint32, pure=True)
def pick_ordinal(idx, a0, a1, a2, a3, b0, b1, b2, b3):
    """Select one register-resident 16-bit radix key from up to 16 original lanes."""
    code = (
        "{ .reg .b32 x, y, s, r0, r1, r2, r3; .reg .pred p, q; "
        "and.b32 x, $1, 3; mad.lo.u32 s, x, 34, 16; "
        "and.b32 y, $1, 4; setp.ne.u32 p, y, 0; setp.ge.u32 q, $1, 8; "
        "prmt.b32 r0, $2, $3, s; prmt.b32 r1, $4, $5, s; "
        "prmt.b32 r2, $6, $7, s; prmt.b32 r3, $8, $9, s; "
        "selp.b32 r0, r1, r0, p; selp.b32 r2, r3, r2, p; "
        "selp.b32 x, r2, r0, q; and.b32 $0, x, 0xffff; }"
    )
    operands = (idx, a0, a1, a2, a3, b0, b1, b2, b3)
    return code, "=r,r,r,r,r,r,r,r,r,r", operands


@asm(Uint32)
def read_peak(address):
    code = "{ .reg .b16 t; ld.global.cg.b16 t, [$1]; cvt.u32.u16 $0,t; }"
    return code, "=r,l", (Int64(address),)


@cute.jit
def cut_descending(value, need, lane):
    # Descending bins: exactly the lanes before the cut sum to less than need.
    prefix = warp_inclusive(value, lane)
    before = cute.arch.vote_ballot_sync(prefix < need)
    winner = Int32(cute.arch.popc(Uint32(before))) & Int32(31)
    return Uint32(31) - Uint32(winner), cute.arch.shuffle_sync(prefix - value, winner)


@cute.jit
def packed_cut_384(word, scan, info, tid, warp, lane):
    # tid zero carries the highest two bins. No inter-lane carry.
    high = word >> Uint32(16)
    total = (word & Uint32(65535)) + high
    prefix = warp_inclusive(total, lane)
    if lane == 31:
        scan[warp] = prefix
    cute.arch.sync_threads()
    start, _ = warp_totals(scan, warp, lane)
    prior = start + prefix - total
    if (prior < Uint32(384)) & (prior + total >= Uint32(384)):
        digit = Int32(2047) - tid * 2
        above = prior
        if prior + high < Uint32(384):
            digit -= Int32(1)
            above += high
        info[0] = digit
        info[1] = Int32(above)
    cute.arch.sync_threads()


@asm(Uint32, pure=True)
def sum_low_digit(value):
    return "redux.sync.add.u32 $0,$1,0xffffffff;", "=r,r", (Uint32(value),)


class IndexerLocalTopk:
    """DCP: the local top-`n` keys of every row (one CTA per row) of the
    DeepGEMM-layout logits (`IndexerScore` with `pitch`) as the DCP top-k
    merge's B' rows (`dcp_topk_merge`): `out` [rows, n + n / 32] int32,
    word j < n `(ord16 << 16) | (0xFFFF - (l & 0xFFFF))` of a selected key l
    (0: empty), bit j % 32 of word n + j // 32 bit 16 of l; `valid`: the
    counts. The selected keys are in key order: those above the threshold, then
    the ties at it (the lowest key indices). A row of at most `n` keys takes
    all of them. With `exchange` the select also stages the row's words in
    shared memory, and the push stores them from there.

    A row holds 1 / DCP of a context (a few thousand keys), so the select is
    bound by its chain of dependent steps: each thread owns a contiguous run of
    the row's 8-key vectors (the first `LOCAL_CACHED` kept in registers) and
    the pooled path scans score histograms across the CTA.
      0  each thread's largest key; the n-th largest of those bounds the n-th
         largest key from below (n threads hold a key at least as large), so
         only the keys at or above the bound's 11-bit bin are candidates (all
         keys when under n threads hold keys);
      1  the candidates, block-scanned into a shared list in key order (a few
         n at most; past `LOCAL_CANDIDATES` the passes below read every key
         instead, e.g. rows of many equal logits);
      2  their 11-bit histogram -> the threshold's bin;
      3  the low 5 bits of the candidates in it -> the threshold, the ties;
      4  each thread's count of candidates above it and ties at it, block-
         scanned -> their slots.

    `clusters` C > 1 (with `exchange`): one cluster of C CTAs per row. A row
    of at least `split_from` vectors splits into C contiguous shares, one per
    CTA, which run passes 0 and 1 over their share: the n-th largest thread
    maximum of a share bounds the row's n-th largest key from below too, so each
    share lists the keys at or above its own bound. CTA 0 then appends the other
    shares' lists to its own in rank (key) order and runs passes 2-4. When the
    lists exceed `LOCAL_CANDIDATES`, every CTA runs passes 2-4 over its share
    instead, summing the histograms and offsetting the slots over the cluster
    (DSMEM after release / acquire cluster barriers), and stages its words in CTA
    0, which pushes the row. Shorter rows select on CTA 0 alone. Every path
    selects the same keys in the same slots."""

    def __init__(
        self,
        rows: int,
        n: int,
        pitch: int,
        exchange: int = 0,
        clusters: int = 1,
        split_from: int | None = None,
        planes: int = 1,
    ):
        assert n % 32 == 0 and n < 1 << LOCAL_ABOVE_BITS and pitch % 512 == 0
        assert clusters == 1 or (exchange > 0 and 1 < clusters <= CLUSTER_MAX)
        self.rows, self.n, self.pitch = rows, n, pitch
        # B' bit planes (dcp_topk_merge.index_planes): plane p carries bit 16 + p of
        # a key's local index, words n + p * n / 32 + j // 32.
        self.planes = planes
        # exchange (W > 0): also push each row's B' words into every rank's
        # TopkExchange slot (topk_exchange.py) for ExchangeMerge.
        self.exchange = exchange
        self.clusters = clusters
        self.pooled = False
        self.dense_wire = False
        self.direct8 = False
        self.tiny = False
        self.split_register = False
        self.warp_max = False
        self.quad_max = False
        self.selector_pdl = True
        self.bounded = False
        self.sign_order = False
        self.pair_bound = False
        self.parallel_cut = False
        self.fold_cut = False
        self.wire_only = False
        self.triple_summary = False
        self.retain_keys = False
        self.compact = False
        self.refine_bound = False
        self.rank_q = 0
        # Every share of a split row holds more than n vectors (its own bound).
        split_from = max(split_from or LOCAL_SPLIT_FROM, LOCAL_SPLIT_FROM)
        self.split_from = max(split_from, clusters * (n + clusters))

    @cute.jit
    def __call__(self, logits, row_ends, out, valid, peers, epoch, xrank, xrows, s):
        """`peers` [W] int64 / `epoch` [>= rows] / `xrank` / `xrows`: the
        TopkExchange's slot addresses, epochs, this rank and its rows (unused
        without `exchange`)."""
        if cutlass.const_expr(self.clusters > 1):
            cluster_rows = self.rows
            if cutlass.const_expr(self.rank_q != 0):
                cluster_rows = 72
            kernel = self.cluster_kernel(
                logits, row_ends, out, valid, peers, epoch, xrank, xrows
            )
            kernel.launch(
                grid=(cluster_rows * self.clusters, 1, 1),
                block=(SELECT_THREADS, 1, 1),
                cluster=(self.clusters, 1, 1),
                stream=s,
                use_pdl=self.selector_pdl,
            )
        else:
            self.kernel(
                logits, row_ends, out, valid, peers, epoch, xrank, xrows
            ).launch(
                grid=(self.rows, 1, 1),
                block=(SELECT_THREADS, 1, 1),
                stream=s,
                use_pdl=self.selector_pdl,
            )

    @cute.jit
    def push(self, row, tid, peers, epoch, xrank, xrows, plane, staged):
        """The row's B' words (staged in shared memory by this CTA: `staged`
        the n key words, `plane` the bit-plane words) -> every rank's exchange
        slot [epoch parity, rank, row] as LL pairs (topk_exchange.ll_push)."""
        if cutlass.const_expr(self.dense_wire):
            pairs = 128
            cute.arch.sync_threads()
            ep = epoch[row] + Int32(1)
            tag = Uint32(ep)
            part = Int64(ep & Int32(1))
            slot = (part * Int64(self.exchange) + Int64(xrank)) * Int64(xrows) + Int64(
                row
            )
            p = tid // 128
            c = tid % 128
            dst = peers[p] + (slot * Int64(pairs) + Int64(c)) * 16
            j = 256 + (c // 64) * 64 + (c % 32) * 2 + ((c // 32) & 1)
            extra = staged[j]
            # Each half carries a complete high-index bit and 16 extra bits.
            # First half also carries the high-index bit of the third key.
            mark = tag << Uint32(18)
            head = plane[c // 16] >> Uint32((c & 15) * 2)
            tail = plane[j // 32] >> Uint32(j & 31)
            lo = (
                mark
                | (extra & Uint32(65535))
                | ((head & Uint32(1)) << Uint32(16))
                | ((tail & Uint32(1)) << Uint32(17))
            )
            hi = mark | (extra >> Uint32(16)) | ((head & Uint32(2)) << Uint32(15))
            store_three(dst, staged[c * 2], staged[c * 2 + 1], lo, hi)
        else:
            words = self.n + self.planes * (self.n // 32)
            pairs = (words + 1) // 2
            cute.arch.sync_threads()
            ep = epoch[row] + Int32(1)
            tag = Uint32(ep)
            part = Int64(ep & Int32(1))
            for i in cutlass.range(
                tid, self.exchange * pairs, SELECT_THREADS, unroll=1
            ):
                p = i // pairs
                c = i - p * pairs
                j = 2 * c
                w0 = Uint32(0)
                w1 = Uint32(0)
                if j < self.n:  # n is even: a pair is two key words or two plane words
                    w0 = staged[j]
                    w1 = staged[j + 1]
                else:
                    w0 = plane[j - self.n]
                    if j + 1 < words:
                        w1 = plane[j + 1 - self.n]
                slot = (part * Int64(self.exchange) + Int64(xrank)) * Int64(xrows)
                dst = peers[p] + ((slot + Int64(row)) * Int64(pairs) + Int64(c)) * 16
                ll_push(dst, w0, w1, tag)

    @cute.jit
    def word(self, out, row, plane, slot, index, key, remote):
        """Key `index` (16-bit `key`) into B' slot `slot`; `plane`: the
        bit-plane words and (with `exchange`) the staged key words; `remote`:
        those of cluster CTA 0."""
        bit_plane, staged = plane
        low16 = Uint32(index) & Uint32(0xFFFF)
        value = (key << Uint32(16)) | (Uint32(0xFFFF) - low16)
        if cutlass.const_expr(self.wire_only):
            # Only short rows reach word here. Their index bit 16 is always zero.
            staged[slot] = value
        else:
            out[row, slot] = Int32(value)
            if cutlass.const_expr(self.exchange > 0):
                if cutlass.const_expr(remote):
                    st_cluster_u32(staged.iterator + slot, 0, value)
                else:
                    staged[slot] = value
            for p in cutlass.range_constexpr(self.planes):
                if ((index >> (16 + p)) & 1) != 0:
                    bit = Uint32(1) << Uint32(slot % 32)
                    at = p * (self.n // 32) + slot // 32
                    if cutlass.const_expr(remote):
                        or_cluster_u32(bit_plane.iterator + at, 0, bit)
                    else:
                        shared_or(bit_plane.iterator + at, bit)

    @cute.jit
    def candidate(self, step: cutlass.Constexpr[int], key, index, state, smem, args):
        """One candidate (key >= the bound) in pass `step` (2: histogram, 3:
        low histogram, 4: count, 5: write); `state`: (the threshold's bin, the
        threshold, the ties to take, the next slot above, the next tie rank);
        `args`: (out, row), and a third item when the words go to CTA 0."""
        hist, low_hist, plane = smem
        out, row = args[0], args[1]
        remote = len(args) > 2
        bin_, threshold, take, slot, rank = state
        count = Uint32(0)
        if cutlass.const_expr(step == 2):
            shared_add(hist.iterator + (key >> Uint32(5)), 1)
        if cutlass.const_expr(step == 3):  # noqa: SIM102
            if (key >> Uint32(5)) == bin_:
                shared_add(low_hist.iterator + (key & Uint32(31)), 1)
        if cutlass.const_expr(step == 4):
            if key > threshold:
                count = Uint32(1)
            elif key == threshold:
                count = Uint32(1 << LOCAL_ABOVE_BITS)
        if cutlass.const_expr(step == 5):
            if key > threshold:
                self.word(out, row, plane, Int32(slot), index, key, remote)
                slot += Uint32(1)
            elif key == threshold:
                if rank < take:
                    tie = Int32(Uint32(self.n) - take + rank)
                    self.word(out, row, plane, tie, index, key, remote)
                rank += Uint32(1)
        return count, (bin_, threshold, take, slot, rank)

    @cute.jit
    def bound_vote(self, tops, top):
        if cutlass.const_expr(self.pair_bound):
            # The low bit of the original 11-bit bin selects its halfword.
            shift = (top >> Uint32(1)) & Uint32(16)
            shared_add(tops.iterator + (top >> Uint32(6)), Uint32(1) << shift)
        else:
            shared_add(tops.iterator + (top >> Uint32(5)), 1)

    @cute.jit
    def encode_keys(self, words, v, length):
        if cutlass.const_expr(self.sign_order):
            keys = []
            for i in cutlass.range_constexpr(4):
                keys.append(ordered_pair(words[i]))
            if (v + 1) * 8 > length:
                for i in cutlass.range_constexpr(4):
                    if v * 8 + 2 * i >= length:
                        keys[i] = keys[i] & Uint32(0xFFFF0000)
                    if v * 8 + 2 * i + 1 >= length:
                        keys[i] = keys[i] & Uint32(0x0000FFFF)
        else:
            keys = vector_keys(words, v, length)
        return keys

    @cute.jit
    def keys_pass(
        self, step: cutlass.Constexpr[int], vec, cached, low, state, smem, args
    ):
        """Pass `step` over this thread's keys >= `low` (1: count them; else
        `candidate`'s) -> (the count, the state)."""
        address, v0, v1, length, per = vec
        count = Uint32(0)
        for i in cutlass.range(per, unroll=1):
            keys = [Uint32(0), Uint32(0), Uint32(0), Uint32(0)]
            vmax = Uint32(0)
            for c in cutlass.range_constexpr(LOCAL_CACHED):
                if i == c:
                    keys, vmax = cached[c]
            if i >= LOCAL_CACHED and v0 + i < v1:
                words = load_words(address + Int64(v0 + i) * 16, count=4)
                keys = self.encode_keys(words, v0 + i, length)
                vmax = vector_max(keys)
            if vmax >= low:
                for e in cutlass.range_constexpr(8):
                    key = half(keys, e)
                    if key >= low and key != Uint32(0):
                        if cutlass.const_expr(step == 1):
                            count += Uint32(1)
                        else:
                            index = (v0 + i) * 8 + e
                            c, state = self.candidate(
                                step, key, index, state, smem, args
                            )
                            count += c
        return count, state

    @cute.jit
    def allocate(self, tid, clusters: cutlass.Constexpr[int]):
        """This CTA's shared memory (the same order in every CTA of a cluster:
        DSMEM peers), the accumulated parts zeroed (synchronized)."""
        N = self.n
        smem = utils.SmemAllocator()
        tops = smem.allocate_tensor(Uint32, cute.make_layout(BINS), 16)
        hist = smem.allocate_tensor(Uint32, cute.make_layout(BINS), 16)
        low_hist = smem.allocate_tensor(Uint32, cute.make_layout(LOW), 16)
        plane_words = self.planes * (N // 32)
        plane = smem.allocate_tensor(Uint32, cute.make_layout(plane_words), 16)
        staged = plane  # (unused without exchange)
        if cutlass.const_expr(self.exchange > 0):
            # The row's key words for the push (zero when unwritten).
            staged = smem.allocate_tensor(Uint32, cute.make_layout(N), 16)
        scan = smem.allocate_tensor(Uint32, cute.make_layout(SELECT_WARPS), 16)
        info = smem.allocate_tensor(Int32, cute.make_layout(8), 16)
        cand_key = smem.allocate_tensor(Uint32, cute.make_layout(LOCAL_CANDIDATES), 16)
        cand_index = smem.allocate_tensor(Int32, cute.make_layout(LOCAL_CANDIDATES), 16)
        xc = info  # (unused on one CTA)
        if cutlass.const_expr(clusters > 1):
            xc = smem.allocate_tensor(
                Uint32, cute.make_layout(XC_PREFIX + clusters + 1), 16
            )
        # Four striped histograms reuse the split path's candidate buffer.
        if cutlass.const_expr(self.direct8 and self.clusters == 2):
            for replica in cutlass.range_constexpr(4):
                cand_key[tid + Int32(1024 * replica)] = Uint32(0)
        if cutlass.const_expr(self.pair_bound):
            # Distributed list overflow overwrites every word before reuse.
            tops[tid] = Uint32(0)
        for b in cutlass.range(tid, BINS, SELECT_THREADS, unroll=1):
            if cutlass.const_expr(not self.pair_bound):
                tops[b] = Uint32(0)
            hist[b] = Uint32(0)
        if tid < LOW:
            low_hist[tid] = Uint32(0)
        if tid < plane_words:
            plane[tid] = Uint32(0)
        if cutlass.const_expr(self.exchange > 0):  # noqa: SIM102
            if tid < N:
                staged[tid] = Uint32(0)
        cute.arch.sync_threads()
        return tops, hist, low_hist, plane, staged, scan, info, cand_key, cand_index, xc

    @cute.kernel
    def kernel(self, logits, row_ends, out, valid, peers, epoch, xrank, xrows):
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(tid // 32)
        lane = tid % 32
        bufs = self.allocate(tid, 1)
        length = row_ends[row]
        if cutlass.const_expr(self.warp_max):
            address = logits[0].iterator.toint() + Int64(row) * Int64(self.pitch * 2)
        else:
            address = logits.iterator.toint() + Int64(row) * Int64(self.pitch * 2)
        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        if cutlass.const_expr(self.warp_max and self.rows == 18):
            if length >= Int32(16384):
                summary = logits[1].iterator.toint() + Int64(row) * Int64(
                    self.pitch // 16
                )
                self.compressed(
                    row, tid, warp, lane, length, address, summary, bufs, out, valid
                )
            elif length > Int32(384):
                self.direct_tiny(
                    row, tid, warp, lane, length, address, bufs, out, valid
                )
            else:
                self.copy_short(row, tid, warp, lane, length, address, bufs, out, valid)
        elif cutlass.const_expr(self.warp_max):
            if length >= Int32(16384):
                if cutlass.const_expr(self.triple_summary):
                    summary = (
                        logits[1].iterator.toint()
                        + Int64(row // 3) * Int64(self.pitch // 4)
                        + Int64(row % 3) * 2
                    )
                elif cutlass.const_expr(self.quad_max):
                    summary = (
                        logits[1].iterator.toint()
                        + Int64(row // 4) * Int64(self.pitch // 4)
                        + Int64(row % 4) * 2
                    )
                else:
                    summary = logits[1].iterator.toint() + Int64(row) * Int64(
                        self.pitch // 16
                    )
                self.compressed(
                    row, tid, warp, lane, length, address, summary, bufs, out, valid
                )
            else:
                self.select_row(row, tid, warp, lane, length, address, bufs, out, valid)
        else:
            self.select_row(row, tid, warp, lane, length, address, bufs, out, valid)
        if cutlass.const_expr(self.exchange > 0):
            self.push(row, tid, peers, epoch, xrank, xrows, bufs[3], bufs[4])

    @cute.kernel
    def cluster_kernel(self, logits, row_ends, out, valid, peers, epoch, xrank, xrows):
        C = self.clusters
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        row = bid // C
        crank = bid % C  # this CTA's rank in the row's cluster; CTA 0 leads
        warp = cute.arch.make_warp_uniform(tid // 32)
        lane = tid % 32
        if cutlass.const_expr(self.rank_q != 0):
            # Every warp computes the same permutation from the immutable lengths.
            # Rank the last key length of each request, tie breaking by ID.
            # Each of the 72 clusters handles a query position from one
            # long request or two shorter ones. For B requests with Q rows
            # each, S single requests satisfy Q * (S + (B - S) / 2) = 72.
            # Padded requests participate and still write their original rows.
            original = row // self.rank_q
            split_count = 144 // self.rank_q - (self.rows // self.rank_q)
            paired = original >= split_count
            want = original
            if paired:
                want = split_count + (original - split_count) * 2 + crank
            req = lane % (self.rows // self.rank_q)
            end = row_ends[(req + 1) * self.rank_q - 1]
            code = (Uint32(end) << Uint32(5)) | Uint32(req)
            bufs = self.allocate(tid, C)
            place = Int32(0)
            for other in cutlass.range_constexpr(self.rows // self.rank_q):
                place += Int32(cute.arch.shuffle_sync(code, other) > code)
            chosen = Int32(31)
            if place == want:
                chosen = req
            slot = Int32(shortest_code(Uint32(chosen)))
            row = slot * self.rank_q + row % self.rank_q
            length = row_ends[row]
            address = logits.iterator.toint() + Int64(row) * Int64(self.pitch * 2)
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            # Paired CTAs process independent short rows.
            if paired:
                self.select_row(row, tid, warp, lane, length, address, bufs, out, valid)
            elif (length + 7) // 8 >= self.split_from:
                self.select_split(
                    row, crank, tid, warp, lane, length, address, bufs, out, valid
                )
            elif crank == 0:
                self.select_row(row, tid, warp, lane, length, address, bufs, out, valid)
            if paired or crank == 0:
                self.push(row, tid, peers, epoch, xrank, xrows, bufs[3], bufs[4])

        else:
            bufs = self.allocate(tid, C)
            length = row_ends[row]
            address = logits.iterator.toint() + Int64(row) * Int64(self.pitch * 2)
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            # The same decision in every CTA of the cluster (the same row).
            if cutlass.const_expr(self.direct8):
                if length > Int32(384) and length <= Int32(32768):
                    self.direct(
                        row, crank, tid, warp, lane, length, address, bufs, out, valid
                    )
                elif (length + 7) // 8 >= self.split_from:
                    self.select_split(
                        row, crank, tid, warp, lane, length, address, bufs, out, valid
                    )
                elif crank == 0:
                    self.select_row(
                        row, tid, warp, lane, length, address, bufs, out, valid
                    )
            elif cutlass.const_expr(self.tiny):
                if (length + 7) // 8 >= self.split_from:
                    self.select_split(
                        row, crank, tid, warp, lane, length, address, bufs, out, valid
                    )
                elif crank == 0:
                    if length > Int32(384) and length <= Int32(12408):
                        self.direct_tiny(
                            row, tid, warp, lane, length, address, bufs, out, valid
                        )
                    else:
                        self.select_row(
                            row, tid, warp, lane, length, address, bufs, out, valid
                        )
            else:
                if (length + 7) // 8 >= self.split_from:
                    self.select_split(
                        row, crank, tid, warp, lane, length, address, bufs, out, valid
                    )
                elif crank == 0:
                    self.select_row(
                        row, tid, warp, lane, length, address, bufs, out, valid
                    )
            if crank == 0:
                self.push(row, tid, peers, epoch, xrank, xrows, bufs[3], bufs[4])

    @cute.jit
    def direct(self, row, crank, tid, warp, lane, length, address, bufs, out, valid):
        """Solve top384 with eight keys per C4 thread or up to sixteen for C2.
        Each 16-bit half of a packed histogram word fits 32768 votes.
        In the final vector, zero padding can vote only into the lowest
        high bin and cannot affect which bin contains the 384th key.
        Explicitly exclude padding from the low histogram and ties.
        """
        if cutlass.const_expr(self.clusters == 2):
            tops, _, low_hist, plane, staged, scan, info, stripes, _, xc = bufs
            stripe_offset = (tid & Int32(3)) * Int32(1024)
            bank_xor = (tid & Int32(3)) * Int32(8)
            group = crank * Int32(1024) + tid
            paired = length > Int32(16384)
            if paired:
                group = group * Int32(2)
            start = group * Int32(8)
            arr = [Uint32(0), Uint32(0), Uint32(0), Uint32(0)]
            if start < length:
                raw = load_words(address + Int64(group) * 16, count=4)
                arr = self.encode_keys(raw, group, length)
            second = [Uint32(0), Uint32(0), Uint32(0), Uint32(0)]
            if paired and start + Int32(8) < length:
                raw = load_words(address + Int64(group + Int32(1)) * 16, count=4)
                second = self.encode_keys(raw, group + Int32(1), length)
            if start < length:
                for j in cutlass.range_constexpr(8):
                    key = half(arr, j)
                    shift = (key >> Uint32(1)) & Uint32(16)
                    addr = stripe_offset + ((Int32(key) >> Int32(6)) ^ bank_xor)
                    shared_add(stripes.iterator + addr, Uint32(1) << shift)
            if paired and start + Int32(8) < length:
                for j in cutlass.range_constexpr(8):
                    key = half(second, j)
                    shift = (key >> Uint32(1)) & Uint32(16)
                    addr = stripe_offset + ((Int32(key) >> Int32(6)) ^ bank_xor)
                    shared_add(stripes.iterator + addr, Uint32(1) << shift)
            cute.arch.sync_threads()
            pair = Int32(1023) - tid
            subtotal = Uint32(0)
            for replica in cutlass.range_constexpr(4):
                subtotal += stripes[Int32(1024 * replica) + (pair ^ Int32(8 * replica))]
            tops[pair] = subtotal
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            both = subtotal + ld_cluster_u32(tops.iterator + pair, Int32(1) - crank)
        else:
            tops, _, low_hist, plane, staged, scan, info, _, _, xc = bufs
            # Each thread loads one ordered 16-byte vector.
            group = crank * Int32(1024) + tid
            start = group * Int32(8)
            arr = [Uint32(0), Uint32(0), Uint32(0), Uint32(0)]
            if start < length:
                raw = load_words(address + Int64(group) * 16, count=4)
                arr = self.encode_keys(raw, group, length)
                for j in cutlass.range_constexpr(8):
                    key = half(arr, j)
                    shift = (key >> Uint32(1)) & Uint32(16)
                    shared_add(tops.iterator + (key >> Uint32(6)), Uint32(1) << shift)
            cute.arch.cluster_arrive()
            cute.arch.cluster_wait()
            pair = Int32(1023) - tid
            both = Uint32(0)
            for peer in cutlass.range_constexpr(self.clusters):
                both += ld_cluster_u32(tops.iterator + pair, peer)
        high = both >> Uint32(16)
        amount = high + (both & Uint32(65535))
        above, _ = block_exclusive(amount, scan, warp, lane)
        if above < Uint32(384) and above + amount >= Uint32(384):
            c = pair * 2
            if above + high >= Uint32(384):
                c += Int32(1)
            else:
                above += high
            info[0] = c
            info[1] = Int32(Uint32(384) - above)
        cute.arch.sync_threads()
        coarse = Uint32(info[0])
        for j in cutlass.range_constexpr(8):
            key = half(arr, j)
            if (key >> Uint32(5)) == coarse and start + Int32(j) < length:
                shared_add(low_hist.iterator + (key & Uint32(31)), 1)
        if cutlass.const_expr(self.clusters == 2):  # noqa: SIM102 - static DSL branch
            if paired:
                for j in cutlass.range_constexpr(8):
                    key = half(second, j)
                    if (key >> Uint32(5)) == coarse and start + Int32(j + 8) < length:
                        shared_add(low_hist.iterator + (key & Uint32(31)), 1)
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if warp == 0:
            count = Uint32(0)
            for peer in cutlass.range_constexpr(self.clusters):
                count += ld_cluster_u32(low_hist.iterator + lane, peer)
            digit, _ = low_digit(count, Uint32(info[1]), lane)
            if lane == 0:
                info[2] = Int32((coarse << Uint32(5)) | digit)
        cute.arch.sync_threads()
        threshold = Uint32(info[2])
        gt = Uint32(0)
        eq = Uint32(0)
        for j in cutlass.range_constexpr(8):
            key = half(arr, j)
            if key > threshold:
                gt = gt | Uint32(1 << j)
            if key == threshold and start + Int32(j) < length:
                eq = eq | Uint32(1 << j)
        if cutlass.const_expr(self.clusters == 2):  # noqa: SIM102 - static DSL branch
            if paired:
                for j in cutlass.range_constexpr(8):
                    key = half(second, j)
                    if key > threshold:
                        gt = gt | Uint32(1 << (j + 8))
                    if key == threshold and start + Int32(j + 8) < length:
                        eq = eq | Uint32(1 << (j + 8))
        # At most 383 strict winners. Ties follow in increasing index order.
        cnt = Uint32(cute.arch.popc(gt)) + (Uint32(cute.arch.popc(eq)) << Uint32(10))
        prior, total = block_exclusive(cnt, scan, warp, lane)
        if tid == 0:
            xc[0] = total
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        across = Uint32(0)
        for peer in cutlass.range_constexpr(self.clusters):
            ct = ld_cluster_u32(xc.iterator, peer)
            across += ct
            if crank > Int32(peer):
                prior += ct
        slot = Int32(prior & Uint32(1023))
        tie = Int32((across & Uint32(1023)) + (prior >> Uint32(10)))
        while gt != Uint32(0):
            index = start + Int32(cute.arch.popc((gt & (Uint32(0) - gt)) - Uint32(1)))
            if cutlass.const_expr(self.clusters == 2):
                value = pick_ordinal(
                    Uint32(index - start),
                    arr[0],
                    arr[1],
                    arr[2],
                    arr[3],
                    second[0],
                    second[1],
                    second[2],
                    second[3],
                )
            else:
                value = order16(load_u16(address + Int64(index) * 2))
            self.word(out, row, (plane, staged), slot, index, value, True)
            slot += Int32(1)
            gt = gt & (gt - Uint32(1))
        while eq != Uint32(0) and tie < Int32(384):
            index = start + Int32(cute.arch.popc((eq & (Uint32(0) - eq)) - Uint32(1)))
            self.word(out, row, (plane, staged), tie, index, threshold, True)
            tie += Int32(1)
            eq = eq & (eq - Uint32(1))
        cute.arch.cluster_arrive()
        cute.arch.cluster_wait()
        if crank == 0:
            if tid < 12:
                out[row, Int32(384) + tid] = Int32(plane[tid])
            if tid == 0:
                valid[row] = Int32(384)

    @cute.jit
    def direct_tiny(self, row, tid, warp, lane, length, address, bufs, out, valid):
        tops, _, low_hist, plane, staged, scan, info, _, _, _ = bufs
        """Select 384 short-row winners in CTA 0 with one or two vectors per thread.
        Each histogram half holds at most 16384 votes, including padding.
        The low 10 prefix bits carry strict winners, at most 383.
        """
        group = tid
        paired = length > Int32(8192)
        if paired:
            group = group * Int32(2)
        start = group * Int32(8)
        arr = [Uint32(0), Uint32(0), Uint32(0), Uint32(0)]
        if start < length:
            raw = load_words(address + Int64(group) * 16, count=4)
            arr = self.encode_keys(raw, group, length)
            for j in cutlass.range_constexpr(8):
                key = half(arr, j)
                shift = (key >> Uint32(1)) & Uint32(16)
                shared_add(tops.iterator + (key >> Uint32(6)), Uint32(1) << shift)
        second = [Uint32(0), Uint32(0), Uint32(0), Uint32(0)]
        if paired and start + Int32(8) < length:
            raw = load_words(address + Int64(group + Int32(1)) * 16, count=4)
            second = self.encode_keys(raw, group + Int32(1), length)
            for j in cutlass.range_constexpr(8):
                key = half(second, j)
                shift = (key >> Uint32(1)) & Uint32(16)
                shared_add(tops.iterator + (key >> Uint32(6)), Uint32(1) << shift)
        cute.arch.sync_threads()
        pair = Int32(1023) - tid
        packed = tops[pair]
        high = packed >> Uint32(16)
        amount = high + (packed & Uint32(65535))
        above, _ = block_exclusive(amount, scan, warp, lane)
        if above < Uint32(384) and above + amount >= Uint32(384):
            c = pair * 2
            if above + high >= Uint32(384):
                c += Int32(1)
            else:
                above += high
            info[0] = c
            info[1] = Int32(Uint32(384) - above)
        cute.arch.sync_threads()
        coarse = Uint32(info[0])
        for j in cutlass.range_constexpr(8):
            key = half(arr, j)
            if (key >> Uint32(5)) == coarse and start + Int32(j) < length:
                shared_add(low_hist.iterator + (key & Uint32(31)), 1)
        if paired:
            for j in cutlass.range_constexpr(8):
                key = half(second, j)
                if (key >> Uint32(5)) == coarse and start + Int32(j + 8) < length:
                    shared_add(low_hist.iterator + (key & Uint32(31)), 1)
        cute.arch.sync_threads()
        if warp == 0:
            count = low_hist[lane]
            digit, _ = low_digit(count, Uint32(info[1]), lane)
            if lane == 0:
                info[2] = Int32((coarse << Uint32(5)) | digit)
        cute.arch.sync_threads()
        threshold = Uint32(info[2])
        gt = Uint32(0)
        eq = Uint32(0)
        for j in cutlass.range_constexpr(8):
            key = half(arr, j)
            if key > threshold:
                gt = gt | Uint32(1 << j)
            if key == threshold and start + Int32(j) < length:
                eq = eq | Uint32(1 << j)
        if paired:
            for j in cutlass.range_constexpr(8):
                key = half(second, j)
                if key > threshold:
                    gt = gt | Uint32(1 << (j + 8))
                if key == threshold and start + Int32(j + 8) < length:
                    eq = eq | Uint32(1 << (j + 8))
        cnt = Uint32(cute.arch.popc(gt)) + (Uint32(cute.arch.popc(eq)) << Uint32(10))
        prior, total = block_exclusive(cnt, scan, warp, lane)
        across = total
        slot = Int32(prior & Uint32(1023))
        tie = Int32((across & Uint32(1023)) + (prior >> Uint32(10)))
        while gt != Uint32(0):
            index = start + Int32(cute.arch.popc((gt & (Uint32(0) - gt)) - Uint32(1)))
            value = order16(load_u16(address + Int64(index) * 2))
            self.word(out, row, (plane, staged), slot, index, value, False)
            slot += Int32(1)
            gt = gt & (gt - Uint32(1))
        while eq != Uint32(0) and tie < Int32(384):
            index = start + Int32(cute.arch.popc((eq & (Uint32(0) - eq)) - Uint32(1)))
            self.word(out, row, (plane, staged), tie, index, threshold, False)
            tie += Int32(1)
            eq = eq & (eq - Uint32(1))
        cute.arch.sync_threads()
        if tid < 12:
            out[row, Int32(384) + tid] = Int32(plane[tid])
        if tid == 0:
            valid[row] = Int32(384)

    @cute.jit
    def compressed(
        self, row, tid, warp, lane, length, address, summary, bufs, out, valid
    ):
        tops, hist, low_hist, plane, staged, scan, info, cand_key, cand_index, _ = bufs
        zero = Uint32(0)
        one = Uint32(1)
        for r in cutlass.range_constexpr(4):
            cand_key[r * 1024 + tid] = zero
        # The 384th largest warp maximum bounds the 384th score from below.
        # A discarded warp cannot win a tie against earlier equal maxima.
        # Each thread owns up to four descriptors in key order.
        if cutlass.const_expr(self.quad_max):
            raw = [read_peak(summary + Int64(tid * 4 + i) * 8) for i in range(4)]
        else:
            raw = load_words(summary + Int64(tid) * 8, count=2)
        peak = []
        for j in cutlass.range_constexpr(4):
            a = zero
            if (tid * 4 + j) * 32 < length:
                if cutlass.const_expr(self.quad_max):
                    a = raw[j]
                else:
                    a = half(raw, j)
                self.bound_vote(tops, a)
            peak.append(a)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.fold_cut):
            assert self.pair_bound
            packed_cut_384(tops[Int32(1023) - tid], scan, info, tid, warp, lane)
        else:
            if cutlass.const_expr(self.parallel_cut):
                # Local length >= 16384 gives 512..4096 group votes. The
                # 384th descending vote therefore exists in exactly one pair.
                votes = tops[tid]
                upper = votes >> Uint32(16)
                amount = (votes & Uint32(65535)) + upper
                prefix = warp_inclusive(amount, lane)
                if lane == 31:
                    scan[warp] = prefix
                cute.arch.sync_threads()
                before, total = warp_totals(scan, warp, lane)
                higher_count = total - before - prefix
                if (higher_count < Uint32(384)) & (
                    higher_count + amount >= Uint32(384)
                ):
                    winning_bin = tid * Int32(2)
                    if higher_count + upper >= Uint32(384):
                        winning_bin += Int32(1)
                    else:
                        higher_count += upper
                    info[0] = winning_bin
                    info[1] = Int32(higher_count)
            else:
                if warp == 0:
                    b0, higher = warp_topdown(
                        tops, Uint32(self.n), lane, self.pair_bound
                    )
                    if lane == 0:
                        info[0] = Int32(b0)
                        info[1] = Int32(higher)
            cute.arch.sync_threads()
        coarse = Uint32(info[0])
        for j in cutlass.range_constexpr(4):
            if ((peak[j] >> Uint32(5)) == coarse) & (peak[j] != zero):
                shared_add(low_hist.iterator + (peak[j] & Uint32(31)), 1)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.wire_only):
            digit, _above = cut_descending(
                low_hist[Int32(31) - lane], Uint32(self.n) - Uint32(info[1]), lane
            )
            low = cutlass.max((coarse << Uint32(5)) | digit, one)
        else:
            if warp == 0:
                digit, _above = low_digit(
                    low_hist[lane], Uint32(self.n) - Uint32(info[1]), lane
                )
                low_hist[lane] = zero
                if lane == 0:
                    info[2] = Int32((coarse << Uint32(5)) | digit)
            cute.arch.sync_threads()
            low = cutlass.max(Uint32(info[2]), one)
        mine = zero
        for j in cutlass.range_constexpr(4):
            mine += Uint32(peak[j] > low) + (Uint32(peak[j] == low) << Uint32(16))
        if cutlass.const_expr(self.wire_only):
            # The group publication barrier below precedes the next scan reuse.
            group_prefix = warp_inclusive(mine, lane)
            if lane == 31:
                scan[warp] = group_prefix
            cute.arch.sync_threads()
            group_prior, count = warp_totals(scan, warp, lane)
            first = group_prior + group_prefix - mine
        else:
            first, count = block_exclusive(mine, scan, warp, lane)
        # Retain strict maxima and just enough tied maxima in key order.
        ties = Uint32(self.n) - (count & Uint32(65535))
        nstrict = first & Uint32(65535)
        ntied = first >> Uint32(16)
        for j in cutlass.range_constexpr(4):
            if (peak[j] > low) | ((peak[j] == low) & (ntied < ties)):
                tops[nstrict + cutlass.min(ntied, ties)] = Uint32(tid * 4 + j)
            nstrict += Uint32(peak[j] > low)
            ntied += Uint32(peak[j] == low)
        cute.arch.sync_threads()
        # 384 selected groups in key order. One warp consumes 12 groups
        # in three batches of four. Each 8-lane cohort owns 32 scores.
        bases = []
        gathered = []
        for j in cutlass.range_constexpr(3):
            group = warp * 12 + j * 4 + lane // 8
            bases.append(Int32(tops[group]) * 32 + (lane % 8) * 4)
        for j in cutlass.range_constexpr(3):
            words = load_words(address + Int64(bases[j]) * 2, count=2)
            gathered.append(words)
        codes = []
        for j in cutlass.range_constexpr(3):
            a0 = ordered_pair(gathered[j][0])
            a1 = ordered_pair(gathered[j][1])
            if bases[j] + 3 >= length:
                if bases[j] >= length:
                    a0 = zero
                if bases[j] + 1 >= length:
                    a0 = a0 & Uint32(65535)
                if bases[j] + 2 >= length:
                    a1 = zero
                if bases[j] + 3 >= length:
                    a1 = a1 & Uint32(65535)
            codes.append([a0, a1])
        # Top 11 bits. Only strict votes are needed. Pad the histogram
        # with 384 virtual votes at L, keeping ties away from hot atomics.
        stripe = lane & Int32(3)
        for j in cutlass.range_constexpr(3):
            for e in cutlass.range_constexpr(4):
                x = half(codes[j], e)
                if x > low:
                    at = (Int32(x) >> Int32(6)) ^ (stripe * 8)
                    unit = one << ((x >> one) & Uint32(16))
                    shared_add(cand_key.iterator + (stripe * 1024 + at), unit)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.fold_cut):
            # Merge directly from each thread's packed register count.
            pair_index = Int32(1023) - tid
            bucket = zero
            for r in cutlass.range_constexpr(4):
                bucket += cand_key[r * 1024 + (pair_index ^ Int32(r * 8))]
            if pair_index == Int32(low >> Uint32(6)):
                bucket += Uint32(384) << ((low >> one) & Uint32(16))
            packed_cut_384(bucket, scan, info, tid, warp, lane)
        else:
            bucket = zero
            for r in cutlass.range_constexpr(4):
                bucket += cand_key[r * 1024 + (tid ^ Int32(r * 8))]
            if tid == Int32(low >> Uint32(6)):
                bucket += Uint32(384) << ((low >> one) & Uint32(16))
            if cutlass.const_expr(self.parallel_cut):
                # At most 384 * 32 real votes and 384 virtual ones. The
                # packed halves cannot overflow and one pair must cross 384.
                votes = bucket
                upper = votes >> Uint32(16)
                amount = (votes & Uint32(65535)) + upper
                prefix = warp_inclusive(amount, lane)
                if lane == 31:
                    scan[warp] = prefix
                cute.arch.sync_threads()
                before, total = warp_totals(scan, warp, lane)
                higher_count = total - before - prefix
                if (higher_count < Uint32(384)) & (
                    higher_count + amount >= Uint32(384)
                ):
                    winning_bin = tid * Int32(2)
                    if higher_count + upper >= Uint32(384):
                        winning_bin += Int32(1)
                    else:
                        higher_count += upper
                    info[0] = winning_bin
                    info[1] = Int32(higher_count)
            else:
                hist[tid] = bucket
                cute.arch.sync_threads()
                if warp == 0:
                    digit_hi, n_hi = warp_topdown(hist, Uint32(384), lane, True)
                    if lane == 0:
                        info[0] = Int32(digit_hi)
                        info[1] = Int32(n_hi)
            cute.arch.sync_threads()
        target = Uint32(info[0])
        for j in cutlass.range_constexpr(3):
            for e in cutlass.range_constexpr(4):
                x = half(codes[j], e)
                if (x > low) & ((x >> Uint32(5)) == target):
                    at = lane * 32 + ((Int32(x) & Int32(31)) ^ lane)
                    shared_add(hist.iterator + (1024 + at), 1)
        cute.arch.sync_threads()
        if cutlass.const_expr(self.fold_cut):
            # One warp per low digit. All lanes then read the 32 totals.
            digit_hits = sum_low_digit(hist[1024 + lane * 32 + (lane ^ warp)])
            if lane == 0:
                low_hist[warp] = digit_hits
            cute.arch.sync_threads()
            if cutlass.const_expr(self.wire_only):
                reversed_lane = Int32(31) - lane
                lane_hits = low_hist[reversed_lane]
                if (reversed_lane == Int32(low & Uint32(31))) & (
                    target == (low >> Uint32(5))
                ):
                    lane_hits += Uint32(384)
                remaining = Uint32(384) - Uint32(info[1])
                digit_lo, extra = cut_descending(lane_hits, remaining, lane)
            else:
                lane_hits = low_hist[lane]
                if (lane == Int32(low & Uint32(31))) & (target == (low >> Uint32(5))):
                    lane_hits += Uint32(384)
                remaining = Uint32(384) - Uint32(info[1])
                digit_lo, extra = low_digit(lane_hits, remaining, lane)
            pivot = (target << Uint32(5)) | digit_lo
            take = remaining - extra
        else:
            if cutlass.const_expr(self.parallel_cut):
                # Reuse the dead bound histogram for one sum per low digit.
                local_count = hist[1024 + lane * 32 + (lane ^ warp)]
                sum_count = warp_inclusive(local_count, lane)
                if lane == 31:
                    low_hist[warp] = sum_count
                cute.arch.sync_threads()
            if warp == 0:
                lane_hits = zero
                if cutlass.const_expr(self.parallel_cut):
                    lane_hits = low_hist[lane]
                else:
                    for r in cutlass.range(32, unroll=8):
                        lane_hits += hist[1024 + r * 32 + (r ^ lane)]
                if (lane == Int32(low & Uint32(31))) & (target == (low >> Uint32(5))):
                    lane_hits += Uint32(384)
                remaining = Uint32(384) - Uint32(info[1])
                digit_lo, extra = low_digit(lane_hits, remaining, lane)
                if lane == 0:
                    info[2] = Int32((target << Uint32(5)) | digit_lo)
                    info[3] = Int32(remaining - extra)
            cute.arch.sync_threads()
            pivot = Uint32(info[2])
            take = Uint32(info[3])
        # Three lane-prefix scans, then one per-warp CTA prefix.
        offsets = []
        carry = zero
        for j in cutlass.range_constexpr(3):
            votes = zero
            for e in cutlass.range_constexpr(4):
                x = half(codes[j], e)
                votes += Uint32(x > pivot) + (Uint32(x == pivot) << Uint32(10))
            inc = warp_inclusive(votes, lane)
            offsets.append(carry + inc - votes)
            carry += cute.arch.shuffle_sync(inc, 31)
        if lane == 31:
            scan[warp] = carry
        cute.arch.sync_threads()
        prior, _total = warp_totals(scan, warp, lane)
        for j in cutlass.range_constexpr(3):
            pre = prior + offsets[j]
            for e in cutlass.range_constexpr(4):
                x = half(codes[j], e)
                pos = pre & Uint32(1023)
                rank = pre >> Uint32(10)
                if x == pivot:
                    pos = Uint32(384) - take + rank
                if (x > pivot) | ((x == pivot) & (rank < take)):
                    idx = bases[j] + e
                    staged[pos] = (x << Uint32(16)) | (
                        Uint32(65535) - (Uint32(idx) & Uint32(65535))
                    )
                    if cutlass.const_expr(self.wire_only):
                        if idx >= Int32(65536):
                            shared_or(
                                plane.iterator + Int32(pos >> Uint32(5)),
                                one << (pos & Uint32(31)),
                            )
                    else:
                        cand_index[pos] = idx
                pre += Uint32(x > pivot) + (Uint32(x == pivot) << Uint32(10))
        if cutlass.const_expr(not self.wire_only):
            cute.arch.sync_threads()
            if tid < 384:
                out[row, tid] = Int32(staged[tid])
                bits = cute.arch.vote_ballot_sync(cand_index[tid] >= Int32(65536))
                if lane == 0:
                    plane[tid // 32] = recast_val(bits, Uint32)
                    out[row, 384 + tid // 32] = Int32(bits)
            if tid == 0:
                valid[row] = Int32(384)

    @cute.jit
    def copy_short(self, row, tid, warp, lane, length, address, bufs, out, valid):
        """One CTA's select of row `row` (the passes in the class docstring)."""
        N = self.n
        tops, hist, low_hist, plane, staged, scan, info, cand_key, cand_index, _ = bufs
        if length <= N:
            # Every key, in key order (zero words past the count).
            for j in cutlass.range(tid, N, SELECT_THREADS, unroll=1):
                word = Uint32(0)
                index = Int32(0)
                if j < length:
                    key = order16(load_u16(address + Int64(j) * 2))
                    word = (key << Uint32(16)) | (Uint32(0xFFFF) - Uint32(j & 0xFFFF))
                    index = j
                out[row, j] = Int32(word)
                if cutlass.const_expr(self.exchange > 0):
                    staged[j] = word
                for p in cutlass.range_constexpr(self.planes):
                    high = ((index >> (16 + p)) & 1) != 0
                    bits = cute.arch.vote_ballot_sync(high)
                    at = p * (N // 32) + j // 32
                    if lane == 0:
                        out[row, N + at] = Int32(bits)
                    if cutlass.const_expr(self.exchange > 0):  # noqa: SIM102
                        if lane == 0:
                            plane[at] = recast_val(bits, Uint32)
            if tid == 0:
                valid[row] = cutlass.max(length, Int32(0))

    @cute.jit
    def select_row(self, row, tid, warp, lane, length, address, bufs, out, valid):
        """One CTA's select of row `row` (the passes in the class docstring)."""
        N = self.n
        tops, hist, low_hist, plane, staged, scan, info, cand_key, cand_index, _ = bufs
        if length <= N:
            # Every key, in key order (zero words past the count).
            for j in cutlass.range(tid, N, SELECT_THREADS, unroll=1):
                word = Uint32(0)
                index = Int32(0)
                if j < length:
                    key = order16(load_u16(address + Int64(j) * 2))
                    word = (key << Uint32(16)) | (Uint32(0xFFFF) - Uint32(j & 0xFFFF))
                    index = j
                if cutlass.const_expr(self.wire_only):
                    staged[j] = word
                else:
                    out[row, j] = Int32(word)
                    if cutlass.const_expr(self.exchange > 0):
                        staged[j] = word
                    for p in cutlass.range_constexpr(self.planes):
                        high = ((index >> (16 + p)) & 1) != 0
                        bits = cute.arch.vote_ballot_sync(high)
                        at = p * (N // 32) + j // 32
                        if lane == 0:
                            out[row, N + at] = Int32(bits)
                        if cutlass.const_expr(self.exchange > 0):  # noqa: SIM102
                            if lane == 0:
                                plane[at] = recast_val(bits, Uint32)
            if cutlass.const_expr(not self.wire_only):
                if tid == 0:
                    valid[row] = cutlass.max(length, Int32(0))
        else:
            vectors = (length + 7) // 8
            per = (vectors + SELECT_THREADS - 1) // SELECT_THREADS
            v0 = cutlass.min(tid * per, vectors)
            v1 = cutlass.min(v0 + per, vectors)
            cached = []
            top = Uint32(0)
            for i in cutlass.range_constexpr(LOCAL_CACHED):
                keys = [Uint32(0), Uint32(0), Uint32(0), Uint32(0)]
                if v0 + i < v1:
                    words = load_words(address + Int64(v0 + i) * 16, count=4)
                    keys = self.encode_keys(words, v0 + i, length)
                vmax = vector_max(keys)
                top = cutlass.max(top, vmax)
                cached.append((keys, vmax))
            vec = address, v0, v1, length, per
            zero = Uint32(0)
            if cutlass.const_expr(self.compact):
                # Reuse the bound pass's vector maxima. Pack viable vector
                # IDs in reverse so the next pass reads them in key order.
                # Longer rows retain the full scan.
                maxima = [cached[0][1], cached[1][1]]
                for i in cutlass.range_constexpr(2, 8):
                    mx = Uint32(0)
                    if v0 + i < v1:
                        words = load_words(address + Int64(v0 + i) * 16, count=4)
                        mx = vector_max(self.encode_keys(words, v0 + i, length))
                    maxima.append(mx)
                    top = cutlass.max(top, mx)
                for v in cutlass.range(v0 + 8, v1, unroll=1):
                    words = load_words(address + Int64(v) * 16, count=4)
                    top = cutlass.max(
                        top, vector_max(self.encode_keys(words, v, length))
                    )
                low = Uint32(1)
                if (vectors + per - 1) // per >= N:
                    # The 384th thread maximum bounds the 384th key from below.
                    # Resolve the low five bits to keep fewer extra candidates.
                    if cutlass.const_expr(not self.refine_bound):
                        if top != zero:
                            self.bound_vote(tops, top)
                        if cutlass.const_expr(self.pooled):
                            if tid == 0:
                                info[0] = Int32(0)
                                info[1] = Int32(0)
                            cute.arch.sync_threads()
                            topdown(
                                tops, BINS, Uint32(N), info, 0, scan, tid, warp, lane
                            )
                        else:
                            cute.arch.sync_threads()
                            if warp == 0:
                                b0, _ = warp_topdown(
                                    tops, Uint32(N), lane, self.pair_bound
                                )
                                if lane == 0:
                                    info[0] = Int32(b0)
                            cute.arch.sync_threads()
                        low = cutlass.max(Uint32(info[0]) << Uint32(5), Uint32(1))
                    else:
                        if top != zero:
                            self.bound_vote(tops, top)
                        cute.arch.sync_threads()
                        if warp == 0:
                            b0, higher = warp_topdown(
                                tops, Uint32(N), lane, self.pair_bound
                            )
                            if lane == 0:
                                info[0] = Int32(b0)
                                info[1] = Int32(higher)
                        cute.arch.sync_threads()
                        coarse = Uint32(info[0])
                        if (top >> Uint32(5)) == coarse and top != zero:
                            shared_add(low_hist.iterator + (top & Uint32(31)), 1)
                        cute.arch.sync_threads()
                        if warp == 0:
                            digit0, _ = low_digit(
                                low_hist[lane], Uint32(N) - Uint32(info[1]), lane
                            )
                            low_hist[lane] = zero
                            if coarse == zero:
                                digit0 = zero
                            if lane == 0:
                                info[2] = Int32((coarse << Uint32(5)) | digit0)
                        cute.arch.sync_threads()
                        low = cutlass.max(Uint32(info[2]), Uint32(1))
                ids, count = Uint32(0), Int32(0)
                for j in cutlass.range_constexpr(8):
                    if maxima[7 - j] >= low:
                        ids = (ids << Uint32(4)) | Uint32(7 - j)
                        count += Int32(1)
                if per > 8:
                    count = per
                mine, first, listed = self.list_compact(
                    tid, warp, lane, vec, cached, low, bufs, ids, count
                )
            else:
                # 0: the bound (when at least n threads hold keys).
                low = Uint32(1)
                if (vectors + per - 1) // per >= N:
                    for v in cutlass.range(v0 + LOCAL_CACHED, v1, unroll=1):
                        words = load_words(address + Int64(v) * 16, count=4)
                        top = cutlass.max(
                            top, vector_max(self.encode_keys(words, v, length))
                        )
                    if top != zero:
                        self.bound_vote(tops, top)
                    if cutlass.const_expr(self.pooled):
                        if tid == 0:
                            info[0] = Int32(0)
                            info[1] = Int32(0)
                        cute.arch.sync_threads()
                        topdown(tops, BINS, Uint32(N), info, 0, scan, tid, warp, lane)
                    else:
                        cute.arch.sync_threads()
                        if warp == 0:
                            b0, _ = warp_topdown(tops, Uint32(N), lane, self.pair_bound)
                            if lane == 0:
                                info[0] = Int32(b0)
                        cute.arch.sync_threads()
                    low = cutlass.max(Uint32(info[0]) << Uint32(5), Uint32(1))
                # 1: the candidates into the shared list.
                mine, first, listed = self.list_candidates(
                    tid, warp, lane, vec, cached, low, bufs
                )
            listed_ok = listed <= Uint32(LOCAL_CANDIDATES)
            cute.arch.sync_threads()
            self.select_list(
                listed,
                listed_ok,
                tid,
                warp,
                lane,
                vec,
                cached,
                low,
                bufs,
                out,
                row,
                valid,
            )

    @cute.jit
    def list_retained(self, tid, warp, lane, vec, cached, low, bufs, ids, count):
        """Keep up to four qualifying keys and lane-relative offsets in registers.
        A lane with more matches rescans. CTA overflow uses the usual histogram.
        """
        _, hist, low_hist, plane, staged, scan, _, cand_key, cand_index, _ = bufs
        address, v0, v1, length, per = vec

        zero = Uint32(0)

        k0, k1, k2, k3 = zero, zero, zero, zero
        mine = Uint32(0)
        for j in cutlass.range(count, unroll=1):
            i = j
            if per <= 8:
                i = Int32((ids >> Uint32(j * 4)) & Uint32(15))
            keys = [Uint32(0), Uint32(0), Uint32(0), Uint32(0)]
            vmax = Uint32(0)
            for c in cutlass.range_constexpr(LOCAL_CACHED):
                if i == c:
                    keys, vmax = cached[c]
            if i >= LOCAL_CACHED and v0 + i < v1:
                words = load_words(address + Int64(v0 + i) * 16, count=4)
                keys = self.encode_keys(words, v0 + i, length)
                vmax = vector_max(keys)
            if vmax >= low:
                for e in cutlass.range_constexpr(8):
                    key = half(keys, e)
                    if key >= low and key != zero:
                        packed = (key << Uint32(16)) | Uint32(i * 8 + e)
                        k0, k1, k2, k3 = k1, k2, k3, packed
                        mine += Uint32(1)
        first, listed = block_exclusive(mine, scan, warp, lane)
        listed_ok = listed <= Uint32(LOCAL_CANDIDATES)
        # Rotate forward and store backward to preserve the original tie order.
        if listed_ok and mine <= Uint32(4):
            for j in cutlass.range_constexpr(4):
                if mine > Uint32(j):
                    word = (k3, k2, k1, k0)[j]
                    dst = Int32(first + mine - Uint32(1 + j))
                    cand_key[dst] = word >> Uint32(16)
                    cand_index[dst] = v0 * 8 + Int32(word & Uint32(65535))
        elif listed_ok and mine > Uint32(4):
            slot = first
            for j in cutlass.range(count, unroll=1):
                i = j
                if per <= 8:
                    i = Int32((ids >> Uint32(j * 4)) & Uint32(15))
                keys = [Uint32(0), Uint32(0), Uint32(0), Uint32(0)]
                vmax = Uint32(0)
                for c in cutlass.range_constexpr(LOCAL_CACHED):
                    if i == c:
                        keys, vmax = cached[c]
                if i >= LOCAL_CACHED and v0 + i < v1:
                    words = load_words(address + Int64(v0 + i) * 16, count=4)
                    keys = self.encode_keys(words, v0 + i, length)
                    vmax = vector_max(keys)
                if vmax >= low:
                    for e in cutlass.range_constexpr(8):
                        key = half(keys, e)
                        if key >= low and key != zero:
                            cand_key[Int32(slot)] = key
                            cand_index[Int32(slot)] = (v0 + i) * 8 + e
                            slot += Uint32(1)
        return mine, first, listed

    @cute.jit
    def list_compact(self, tid, warp, lane, vec, cached, low, bufs, ids, count):
        """Pass 1: this thread's keys >= `low` into the CTA's list (in key order,
        unless it would overflow) -> (this thread's count, its first slot, the
        CTA's total)."""
        _, hist, low_hist, plane, staged, scan, _, cand_key, cand_index, _ = bufs
        address, v0, v1, length, per = vec

        zero = Uint32(0)

        if cutlass.const_expr(self.retain_keys):
            return self.list_retained(
                tid, warp, lane, vec, cached, low, bufs, ids, count
            )
        mine = Uint32(0)
        for j in cutlass.range(count, unroll=1):
            i = j
            if per <= 8:
                i = Int32((ids >> Uint32(j * 4)) & Uint32(15))
            keys = [Uint32(0), Uint32(0), Uint32(0), Uint32(0)]
            vmax = Uint32(0)
            for c in cutlass.range_constexpr(LOCAL_CACHED):
                if i == c:
                    keys, vmax = cached[c]
            if i >= LOCAL_CACHED and v0 + i < v1:
                words = load_words(address + Int64(v0 + i) * 16, count=4)
                keys = self.encode_keys(words, v0 + i, length)
                vmax = vector_max(keys)
            if vmax >= low:
                for e in cutlass.range_constexpr(8):
                    key = half(keys, e)
                    if key >= low and key != zero:
                        mine += Uint32(1)
        first, listed = block_exclusive(mine, scan, warp, lane)
        listed_ok = listed <= Uint32(LOCAL_CANDIDATES)
        if listed_ok and mine != zero:
            slot = first
            for j in cutlass.range(count, unroll=1):
                i = j
                if per <= 8:
                    i = Int32((ids >> Uint32(j * 4)) & Uint32(15))
                keys = [Uint32(0), Uint32(0), Uint32(0), Uint32(0)]
                vmax = Uint32(0)
                for c in cutlass.range_constexpr(LOCAL_CACHED):
                    if i == c:
                        keys, vmax = cached[c]
                if i >= LOCAL_CACHED and v0 + i < v1:
                    words = load_words(address + Int64(v0 + i) * 16, count=4)
                    keys = self.encode_keys(words, v0 + i, length)
                    vmax = vector_max(keys)
                if vmax >= low:
                    for e in cutlass.range_constexpr(8):
                        key = half(keys, e)
                        if key >= low and key != zero:
                            cand_key[Int32(slot)] = key
                            cand_index[Int32(slot)] = (v0 + i) * 8 + e
                            slot += Uint32(1)
        return mine, first, listed

    @cute.jit
    def list_candidates(self, tid, warp, lane, vec, cached, low, bufs):
        """Pass 1: this thread's keys >= `low` into the CTA's list (in key order,
        unless it would overflow) -> (this thread's count, its first slot, the
        CTA's total)."""
        _, _, _, _, _, scan, _, cand_key, cand_index, _ = bufs
        _, v0, _, _, per = vec
        zero = Uint32(0)
        if cutlass.const_expr(self.retain_keys):
            return self.list_retained(
                tid, warp, lane, vec, cached, low, bufs, Uint32(0x76543210), per
            )
        if cutlass.const_expr(self.pooled and self.bounded):
            # All lanes of this CTA have the same per. When per == 1, cached[0]
            # holds this lane's entire slice, including zero padding. low >= 1.
            mine, first, listed = zero, zero, zero
            if per == 1:
                keys0, _ = cached[0]
                mine = Uint32(0)
                for e in cutlass.range_constexpr(8):
                    key0 = half(keys0, e)
                    if key0 >= low:
                        mine += Uint32(1)
                first, listed = block_exclusive(mine, scan, warp, lane)
                if listed <= Uint32(LOCAL_CANDIDATES) and mine != zero:
                    slot = first
                    for e in cutlass.range_constexpr(8):
                        key0 = half(keys0, e)
                        if key0 >= low:
                            cand_key[Int32(slot)] = key0
                            cand_index[Int32(slot)] = v0 * 8 + e
                            slot += Uint32(1)
            else:
                mine, first, listed = self.list_general(
                    tid, warp, lane, vec, cached, low, bufs
                )
            return mine, first, listed
        return self.list_general(tid, warp, lane, vec, cached, low, bufs)

    @cute.jit
    def list_general(self, tid, warp, lane, vec, cached, low, bufs):
        _, hist, low_hist, plane, staged, scan, _, cand_key, cand_index, _ = bufs
        address, v0, v1, length, per = vec
        sm = hist, low_hist, (plane, staged)
        zero = Uint32(0)
        state = zero, zero, zero, zero, zero
        mine, _ = self.keys_pass(1, vec, cached, low, state, sm, (None, None))
        first, listed = block_exclusive(mine, scan, warp, lane)
        listed_ok = listed <= Uint32(LOCAL_CANDIDATES)
        if listed_ok and mine != zero:
            slot = first
            for i in cutlass.range(per, unroll=1):
                keys = [Uint32(0), Uint32(0), Uint32(0), Uint32(0)]
                vmax = Uint32(0)
                for c in cutlass.range_constexpr(LOCAL_CACHED):
                    if i == c:
                        keys, vmax = cached[c]
                if i >= LOCAL_CACHED and v0 + i < v1:
                    words = load_words(address + Int64(v0 + i) * 16, count=4)
                    keys = self.encode_keys(words, v0 + i, length)
                    vmax = vector_max(keys)
                if vmax >= low:
                    for e in cutlass.range_constexpr(8):
                        key = half(keys, e)
                        if key >= low and key != zero:
                            cand_key[Int32(slot)] = key
                            cand_index[Int32(slot)] = (v0 + i) * 8 + e
                            slot += Uint32(1)
        return mine, first, listed

    @cute.jit
    def select_list(
        self,
        listed,
        listed_ok,
        tid,
        warp,
        lane,
        vec,
        cached,
        low,
        bufs,
        out,
        row,
        valid,
        owned=(),
    ):
        """Passes 2-4 on this CTA over its list of `listed` candidates (in key
        order; past LOCAL_CANDIDATES, every key of `vec`) -> the row's words."""
        N = self.n
        _, hist, low_hist, plane, staged, scan, info, cand_key, cand_index, _ = bufs
        sm = hist, low_hist, (plane, staged)
        args = out, row
        zero = Uint32(0)
        state = zero, zero, zero, zero, zero
        # This thread's share of the list (in key order).
        share = (listed + SELECT_THREADS - 1) // SELECT_THREADS
        c0 = cutlass.min(Uint32(tid) * share, listed)
        c1 = cutlass.min(c0 + share, listed)
        ranges = c0, c1, listed_ok
        # The 384th highest thread maximum on this rank is a lower
        # bound on the merged pivot. Exact offsets fit one histogram;
        # bucket 255 is a cap, so fall back if the pivot lands there.
        register = Int32(0)
        saved = Uint32(0)
        where = Int32(0)
        if cutlass.const_expr(len(owned) > 0):
            register, saved, where = owned
        window_ok = Int32(0)
        if cutlass.const_expr(self.bounded or (self.split_register and len(owned) > 0)):  # noqa: SIM102 - static DSL branch
            if listed <= Uint32(LOCAL_CANDIDATES) and low > Uint32(1):
                if register != Int32(0):
                    if saved >= low:
                        shared_add(
                            hist.iterator + cutlass.min(saved - low, Uint32(255)), 1
                        )
                else:
                    for wi in cutlass.range(c0, c1, unroll=1):
                        wk = cand_key[wi]
                        if wk >= low:
                            shared_add(
                                hist.iterator + cutlass.min(wk - low, Uint32(255)), 1
                            )
                cute.arch.sync_threads()
                if warp == 0:
                    # Each lane sums eight adjacent bins in a bank-safe rotation.
                    wtotal = Uint32(0)
                    for offset in cutlass.range_constexpr(8):
                        wtotal += hist[lane * 8 + ((lane + offset) & Int32(7))]
                    group, whigher = low_digit(wtotal, Uint32(N), lane)
                    wc = Uint32(0)
                    if lane < 8:
                        wc = hist[Int32(group) * 8 + lane]
                    within, whi = low_digit(wc, Uint32(N) - whigher, lane)
                    if lane == 0:
                        delta = group * Uint32(8) + within
                        info[3] = Int32(low + delta)
                        info[4] = Int32(Uint32(N) - whigher - whi)
                        info[5] = Int32(delta < Uint32(255))
                cute.arch.sync_threads()
                window_ok = info[5]
                if window_ok == 0:
                    if tid < 256:
                        hist[tid] = zero
                    cute.arch.sync_threads()
        bin_ = Uint32(0)
        if window_ok == 0:
            # Save the per-thread list to shared memory only on a missed
            # 256-bin window. The general radix fallback needs the list.
            if register != Int32(0):
                if Uint32(tid) < listed:
                    cand_key[tid] = saved
                    cand_index[tid] = where
                cute.arch.sync_threads()
            # 2: the threshold's 11-bit bin.
            self.list_pass(
                2, ranges, vec, cached, low, state, sm, args, cand_key, cand_index
            )
            if cutlass.const_expr(self.pooled):
                if tid == 0:
                    info[1] = Int32(0)
                    info[2] = Int32(0)
                cute.arch.sync_threads()
                topdown(hist, BINS, Uint32(N), info, 1, scan, tid, warp, lane)
            else:
                cute.arch.sync_threads()
                if warp == 0:
                    b1, above = warp_topdown(hist, Uint32(N), lane)
                    if lane == 0:
                        info[1] = Int32(b1)
                        info[2] = Int32(above)
                cute.arch.sync_threads()
            bin_ = Uint32(info[1])
            need = Uint32(N) - Uint32(info[2])
            # 3: its low 5 bits -> the threshold, the ties to take.
            state = bin_, zero, zero, zero, zero
            self.list_pass(
                3, ranges, vec, cached, low, state, sm, args, cand_key, cand_index
            )
            cute.arch.sync_threads()
            if warp == 0:
                digit, above = low_digit(low_hist[lane], need, lane)
                if lane == 0:
                    info[3] = Int32((bin_ << Uint32(5)) | digit)
                    info[4] = Int32(need - above)
            cute.arch.sync_threads()
        threshold = Uint32(info[3])
        take = Uint32(info[4])
        # 4: the slots: the keys above in key order, then the ties taken.
        if register != Int32(0):
            count = Uint32(0)
            if Uint32(tid) < listed:
                if saved > threshold:
                    count = Uint32(1)
                if saved == threshold:
                    count = Uint32(1 << LOCAL_ABOVE_BITS)
            prior, _ = block_exclusive(count, scan, warp, lane)
            rank = prior >> Uint32(LOCAL_ABOVE_BITS)
            if count == Uint32(1):
                self.word(
                    out,
                    row,
                    (plane, staged),
                    Int32(prior & Uint32((1 << LOCAL_ABOVE_BITS) - 1)),
                    where,
                    saved,
                    False,
                )
            if count == Uint32(1 << LOCAL_ABOVE_BITS) and rank < take:
                self.word(
                    out,
                    row,
                    (plane, staged),
                    Int32(Uint32(N) - take + rank),
                    where,
                    saved,
                    False,
                )
        else:
            state = bin_, threshold, take, zero, zero
            count, _ = self.list_pass(
                4, ranges, vec, cached, threshold, state, sm, args, cand_key, cand_index
            )
            prior, _ = block_exclusive(count, scan, warp, lane)
            mask = Uint32((1 << LOCAL_ABOVE_BITS) - 1)
            above = count & mask
            rank = prior >> Uint32(LOCAL_ABOVE_BITS)
            if above != zero or (count != above and rank < take):
                state = bin_, threshold, take, prior & mask, rank
                self.list_pass(
                    5,
                    ranges,
                    vec,
                    cached,
                    threshold,
                    state,
                    sm,
                    args,
                    cand_key,
                    cand_index,
                )
        if cutlass.const_expr(not self.wire_only):
            cute.arch.sync_threads()
            if tid < self.planes * (N // 32):
                out[row, N + tid] = Int32(plane[tid])
            if tid == 0:
                valid[row] = Int32(N)

    @cute.jit
    def select_split(
        self, row, crank, tid, warp, lane, length, address, bufs, out, valid
    ):
        """Row `row` split over its cluster (the class docstring), on CTA
        `crank`; CTA 0 ends with the row's words staged for the push."""
        N = self.n
        C = self.clusters
        tops, hist, low_hist, plane, staged, scan, info, cand_key, cand_index, xc = bufs
        zero = Uint32(0)
        vectors = (length + 7) // 8
        # This CTA's contiguous share of the row's vectors; its threads' runs.
        seg = (vectors + C - 1) // C
        s0 = cutlass.min(crank * seg, vectors)
        s1 = cutlass.min(s0 + seg, vectors)
        nvec = s1 - s0
        per = (nvec + SELECT_THREADS - 1) // SELECT_THREADS
        v0 = s0 + cutlass.min(tid * per, nvec)
        v1 = cutlass.min(v0 + per, s1)
        cached = []
        top = Uint32(0)
        for i in cutlass.range_constexpr(LOCAL_CACHED):
            keys = [Uint32(0), Uint32(0), Uint32(0), Uint32(0)]
            if v0 + i < v1:
                words = load_words(address + Int64(v0 + i) * 16, count=4)
                keys = self.encode_keys(words, v0 + i, length)
            vmax = vector_max(keys)
            top = cutlass.max(top, vmax)
            cached.append((keys, vmax))
        vec = address, v0, v1, length, per
        sm = hist, low_hist, (plane, staged)
        args = out, row
        if cutlass.const_expr(self.rank_q != 0):
            maxima = [cached[0][1], cached[1][1]]
            for i in cutlass.range_constexpr(2, 8):
                mx = Uint32(0)
                if v0 + i < v1:
                    words = load_words(address + Int64(v0 + i) * 16, count=4)
                    mx = vector_max(self.encode_keys(words, v0 + i, length))
                maxima.append(mx)
                top = cutlass.max(top, mx)
            for v in cutlass.range(v0 + 8, v1, unroll=1):
                words = load_words(address + Int64(v) * 16, count=4)
                top = cutlass.max(top, vector_max(self.encode_keys(words, v, length)))
            low = Uint32(1)
            if top != zero:
                self.bound_vote(tops, top)
            cute.arch.sync_threads()
            if warp == 0:
                b0, higher = warp_topdown(tops, Uint32(N), lane, self.pair_bound)
                if lane == 0:
                    info[0] = Int32(b0)
                    info[1] = Int32(higher)
            cute.arch.sync_threads()
            coarse = Uint32(info[0])
            if (top >> Uint32(5)) == coarse and top != zero:
                shared_add(low_hist.iterator + (top & Uint32(31)), 1)
            cute.arch.sync_threads()
            if warp == 0:
                digit0, _ = low_digit(low_hist[lane], Uint32(N) - Uint32(info[1]), lane)
                low_hist[lane] = zero
                if coarse == zero:
                    digit0 = zero
                if lane == 0:
                    info[2] = Int32((coarse << Uint32(5)) | digit0)
            cute.arch.sync_threads()
            low = cutlass.max(Uint32(info[2]), Uint32(1))
            ids, viable_count = Uint32(0), Int32(0)
            for j in cutlass.range_constexpr(8):
                if maxima[7 - j] >= low:
                    ids = (ids << Uint32(4)) | Uint32(7 - j)
                    viable_count += Int32(1)
            if per > 8:
                viable_count = per
            mine, first, listed = self.list_compact(
                tid, warp, lane, vec, cached, low, bufs, ids, viable_count
            )
        else:
            # 0: the share's bound (split_from: at least n of its threads hold keys).
            for v in cutlass.range(v0 + LOCAL_CACHED, v1, unroll=1):
                words = load_words(address + Int64(v) * 16, count=4)
                top = cutlass.max(top, vector_max(self.encode_keys(words, v, length)))
            if cutlass.const_expr(self.pooled):
                # Pool thread maxima across this cluster. At most 4 * 1024
                # values contribute, so two adjacent counters fit into a word.
                if top != zero:
                    bucket = top >> Uint32(5)
                    shared_add(
                        tops.iterator + (bucket >> Uint32(1)),
                        Uint32(1) << ((bucket & Uint32(1)) * Uint32(16)),
                    )
                if tid == 0:
                    info[0] = Int32(0)
                cute.arch.cluster_arrive()
                cute.arch.cluster_wait()
                pair = Int32(SELECT_THREADS - 1) - tid
                both = Uint32(0)
                for peer in cutlass.range_constexpr(C):
                    both += ld_cluster_u32(tops.iterator + pair, peer)
                high = both >> Uint32(16)
                mine_pair = high + (both & Uint32(65535))
                incl = warp_inclusive(mine_pair, lane)
                if lane == 31:
                    scan[warp] = incl
                cute.arch.sync_threads()
                prior_pair, _ = warp_totals(scan, warp, lane)
                above_pair = prior_pair + incl - mine_pair
                if above_pair < Uint32(N) and above_pair + mine_pair >= Uint32(N):
                    result = pair * Int32(2)
                    if above_pair + high >= Uint32(N):
                        result += Int32(1)
                    info[0] = result
            else:
                if top != zero:
                    self.bound_vote(tops, top)
                cute.arch.sync_threads()
                if warp == 0:
                    b0, _ = warp_topdown(tops, Uint32(N), lane, self.pair_bound)
                    if lane == 0:
                        info[0] = Int32(b0)
            cute.arch.sync_threads()
            low = cutlass.max(Uint32(info[0]) << Uint32(5), Uint32(1))
            # 1: the share's candidates into its own list.
            mine, first, listed = self.list_candidates(
                tid, warp, lane, vec, cached, low, bufs
            )
        if tid == 0:
            xc[XC_COUNT] = listed
        cute.arch.cluster_arrive()  # release: the share's list and count
        cute.arch.cluster_wait()  # acquire: every share's
        if warp == 0:  # the shares' prefix (rank order = key order) and total
            n_r = Uint32(0)
            if lane < C:
                n_r = ld_cluster_u32(xc.iterator + XC_COUNT, lane)
            inclusive = warp_inclusive(n_r, lane)
            if lane < C:
                xc[XC_PREFIX + lane] = inclusive - n_r
            if lane == C - 1:
                xc[XC_PREFIX + C] = inclusive
        cute.arch.sync_threads()
        total = Uint32(xc[XC_PREFIX + C])
        # Small split lists fit one candidate per thread. Read the
        # ordered ordinal directly from its source CTA before it exits.
        register = Int32(0)
        if cutlass.const_expr(self.split_register or self.tiny and self.rows == 12):
            register = Int32(total <= Uint32(SELECT_THREADS))
        saved = Uint32(0)
        where = Int32(0)
        if total <= Uint32(LOCAL_CANDIDATES):
            if crank == 0:
                if register != Int32(0):
                    if tid < Int32(total):
                        r = Int32(0)
                        for k in cutlass.range_constexpr(1, C):
                            if tid >= Int32(xc[XC_PREFIX + k]):
                                r = Int32(k)
                        j = tid - Int32(xc[XC_PREFIX + r])
                        saved = ld_cluster_u32(cand_key.iterator + j, r)
                        where = Int32(ld_cluster_u32(cand_index.iterator + j, r))
                else:
                    # The other shares' lists after this one's, in rank order.
                    start = Int32(xc[XC_PREFIX + 1])
                    for i in cutlass.range(
                        start + tid, Int32(total), SELECT_THREADS, unroll=1
                    ):
                        r = Int32(0)
                        for k in cutlass.range_constexpr(1, C):
                            if i >= Int32(xc[XC_PREFIX + k]):
                                r = Int32(k)
                        j = i - Int32(xc[XC_PREFIX + r])
                        cand_key[i] = ld_cluster_u32(cand_key.iterator + j, r)
                        cand_index[i] = Int32(
                            ld_cluster_u32(cand_index.iterator + j, r)
                        )
                    cute.arch.sync_threads()
            cute.arch.cluster_arrive()  # CTA 0 holds every list: the peers may exit
            if crank == 0:
                self.select_list(
                    total,
                    True,
                    tid,
                    warp,
                    lane,
                    vec,
                    cached,
                    low,
                    bufs,
                    out,
                    row,
                    valid,
                    (register, saved, where),
                )
            cute.arch.cluster_wait()
        else:
            # Passes 2-4 on every CTA over its share (its list, or its keys).
            share = (listed + SELECT_THREADS - 1) // SELECT_THREADS
            c0 = cutlass.min(Uint32(tid) * share, listed)
            c1 = cutlass.min(c0 + share, listed)
            ranges = c0, c1, listed <= Uint32(LOCAL_CANDIDATES)
            state = zero, zero, zero, zero, zero
            # 2: the threshold's 11-bit bin over the cluster's histograms. A share's
            # keys under its own bound are not counted: none is at or above the
            # threshold, so the bins from the threshold's up hold every such key.
            self.list_pass(
                2, ranges, vec, cached, low, state, sm, args, cand_key, cand_index
            )
            cute.arch.cluster_arrive()  # release: the histograms
            cute.arch.cluster_wait()  # acquire
            for b in cutlass.range(tid, BINS, SELECT_THREADS, unroll=1):
                sum_b = Uint32(0)
                for r in cutlass.range_constexpr(C):
                    sum_b += ld_cluster_u32(hist.iterator + b, r)
                tops[b] = sum_b
            if cutlass.const_expr(self.pooled):
                if tid == 0:
                    info[1] = Int32(0)
                    info[2] = Int32(0)
                cute.arch.sync_threads()
                topdown(tops, BINS, Uint32(N), info, 1, scan, tid, warp, lane)
            else:
                cute.arch.sync_threads()
                if warp == 0:
                    b1, above = warp_topdown(tops, Uint32(N), lane)
                    if lane == 0:
                        info[1] = Int32(b1)
                        info[2] = Int32(above)
                cute.arch.sync_threads()
            bin_ = Uint32(info[1])
            need = Uint32(N) - Uint32(info[2])
            # 3: its low 5 bits over the cluster -> the threshold, the ties to take.
            state = bin_, zero, zero, zero, zero
            self.list_pass(
                3, ranges, vec, cached, low, state, sm, args, cand_key, cand_index
            )
            cute.arch.cluster_arrive()  # release: the low histograms
            cute.arch.cluster_wait()  # acquire
            if warp == 0:
                g = Uint32(0)
                for r in cutlass.range_constexpr(C):
                    g += ld_cluster_u32(low_hist.iterator + lane, r)
                digit, above = low_digit(g, need, lane)
                if lane == 0:
                    info[3] = Int32((bin_ << Uint32(5)) | digit)
                    info[4] = Int32(need - above)
            cute.arch.sync_threads()
            threshold = Uint32(info[3])
            take = Uint32(info[4])
            # 4: the slots, after the earlier shares' (keys above < n: one field).
            state = bin_, threshold, take, zero, zero
            count, _ = self.list_pass(
                4, ranges, vec, cached, threshold, state, sm, args, cand_key, cand_index
            )
            prior, slots = block_exclusive(count, scan, warp, lane)
            if tid == 0:
                xc[XC_SLOTS] = slots
            cute.arch.cluster_arrive()  # release: the shares' counts
            cute.arch.cluster_wait()  # acquire
            for r in cutlass.range_constexpr(C - 1):
                if Int32(r) < crank:
                    prior += ld_cluster_u32(xc.iterator + XC_SLOTS, r)
            mask = Uint32((1 << LOCAL_ABOVE_BITS) - 1)
            above = count & mask
            rank = prior >> Uint32(LOCAL_ABOVE_BITS)
            if above != zero or (count != above and rank < take):
                state = bin_, threshold, take, prior & mask, rank
                self.list_pass(
                    5,
                    ranges,
                    vec,
                    cached,
                    threshold,
                    state,
                    sm,
                    (out, row, True),
                    cand_key,
                    cand_index,
                )
            cute.arch.cluster_arrive()  # release: the words staged in CTA 0
            cute.arch.cluster_wait()  # acquire; no CTA reads a peer after this
            if crank == 0:
                if tid < self.planes * (N // 32):
                    out[row, N + tid] = Int32(plane[tid])
                if tid == 0:
                    valid[row] = Int32(N)

    @cute.jit
    def list_pass(
        self,
        step: cutlass.Constexpr[int],
        ranges,
        vec,
        cached,
        low,
        state,
        smem,
        args,
        cand_key,
        cand_index,
    ):
        """Pass `step` over this thread's share of the candidate list, or over
        its keys >= `low` when the list overflowed -> (pass 4's count, the
        state)."""
        c0, c1, listed_ok = ranges
        count = Uint32(0)
        if listed_ok:
            for i in cutlass.range(c0, c1, unroll=1):
                c, state = self.candidate(
                    step, cand_key[i], cand_index[i], state, smem, args
                )
                count += c
        else:
            count, state = self.keys_pass(step, vec, cached, low, state, smem, args)
        return count, state


# --------------------------------------------------------------------------
# Host
# --------------------------------------------------------------------------
_SCRATCH: dict = {}


def logits_scratch(device, elements: int, name: str = "logits") -> torch.Tensor:
    """One scratch per device shared by every layer (every layer prepares before
    any graph capture, so the last, largest allocation serves them all)."""
    t = _SCRATCH.get((device, name))
    if t is None or t.numel() < elements:
        t = torch.empty(elements, dtype=torch.int16, device=device)
        _SCRATCH[device, name] = t
    return t


@functools.cache
def dummy_peers(device):
    """The local select's placeholder exchange addresses (no exchange)."""
    return torch.zeros(1, dtype=torch.int64, device=device)


@functools.cache
def select_outputs(device, rows, topk, fill=-1):
    """The physical rows (DCP: B' rows) and counts, shared by every layer (each
    layer's consumer reads them before the next layer's indexer runs), and the
    per-row ends of steps with fewer requests than rows."""
    out = torch.full((rows, topk), fill, dtype=torch.int32, device=device)
    valid = torch.zeros(rows, dtype=torch.int32, device=device)
    return out, valid, torch.zeros(rows, dtype=torch.int32, device=device)


def reserve(
    indexer, device, max_rows, local_topk=0, blocks=None, logits_dtype=torch.bfloat16
):
    """The fused indexer's buffers of `max_rows` rows, shared by every layer:
    (logits, tops, rows, counts, ends, pitch). `local_topk` > 0: DCP (the
    merge's candidates per rank). `blocks`: the indexer cache's (None: no KV
    cache yet, so the longest context bounds the TP logits). PreparedDsa reserves
    them when the specialized decode is built, before vLLM profiles its memory for
    the KV cache; FusedIndexer (prepare_cache, after the KV cache is allocated)
    then takes the same buffers and allocates nothing. FP32 `logits_dtype` (TP
    only): the logits scratch is twice as large (its int16 elements: 2 a logit)."""
    f32 = logits_dtype == torch.float32
    assert not (f32 and local_topk), "FP32 logits: TP layout only"
    if local_topk:
        from vllm.model_executor.layers.sparse_attn_indexer import (
            dcp_decode_logits_width,
        )

        # A rank's keys of a context (interleave 1), in 1 KiB rows.
        max_local_len = dcp_decode_logits_width(
            indexer.max_model_len, indexer.dcp_world_size, 1
        )
        pitch = -(-max_local_len // 512) * 512
        capacity = max_rows * pitch
        width, fill = packed_row_words(local_topk), 0
    else:
        # Request-compact rows: at most every row a whole context (requests
        # may share their prefix blocks, so the cache size does not bound
        # the sum).
        pitch, context = 0, indexer.max_model_len
        if blocks is not None:
            context = min(context, blocks * PAGE)
        capacity = max_rows * (-(-context // TILE) * TILE + TILE)
        width, fill = indexer.topk_tokens, -1
    logits = logits_scratch(device, capacity * (2 if f32 else 1))
    tops = logits_scratch(device, capacity // 8, "tops")
    out, valid, ends = select_outputs(device, max_rows, width, fill=fill)
    return logits, tops, out, valid, ends, pitch


def static_unsupported(indexer, rows, q) -> str | None:
    """Why the fused indexer cannot run this layer's (rows, q), from what is known
    before the KV cache exists (None: it can, if its cache layout does)."""
    from vllm.utils.deep_gemm import mqa_logits_use_mx_scales

    if not mqa_logits_use_mx_scales():
        return "needs the SM100 MX-scaled indexer cache"
    if indexer.topk_tokens % SELECT_THREADS or indexer.topk_tokens > 4096:
        return f"top-k {indexer.topk_tokens}"
    if not 1 <= q <= 8 or rows % q or rows // q > MAX_REQUESTS:
        return f"rows {rows} q {q}"
    return None


def supports(indexer, rows, q, f32=False) -> str | None:
    """Why the fused indexer cannot run this layer (None: it can); `f32`: with FP32
    logits."""
    reason = static_unsupported(indexer, rows, q)
    cache = indexer.k_cache.kv_cache
    if reason is None and f32 and is_fp4_cache(cache):
        reason = "FP32 indexer logits: FP8 indexer cache only"
    if reason is None and (
        cache.dim() != 3
        or cache.shape[1] != PAGE
        or cache.shape[2] not in (DIM + 4, FP4_ENTRY)
    ):
        reason = (
            f"indexer cache {tuple(cache.shape)} (needs FP8 [blocks, 64, 132] or "
            f"MXFP4 [blocks, 64, {FP4_ENTRY}])"
        )
    return reason


@functools.cache
def compile_indexer(
    rows,
    q,
    topk,
    ctas,
    keys: tuple[tuple[int, ...], tuple[int, ...]],
    scales: tuple[tuple[int, ...], tuple[int, ...]],
    logits,
    tops,
    device,
    ids,
    pitch=0,
    packed=False,
    release=True,
    page=PAGE,
    fp4=False,
    exchange=0,
    planes=1,
    f32=False,
    hybrid_c2=False,
    hybrid_compact=False,
    refine_bound=False,
    standalone_c4=False,
    pooled=False,
    rank_short=False,
    warp_schedule=False,
    bounded=False,
    packed_bound=False,
    dense_wire=False,
    single_item=False,
    cross_score=False,
    direct8=False,
    tiny=False,
    warp_max=False,
    quad_max=False,
    fold_cut=False,
    wire_only=False,
    verify_pair=False,
):
    """The score and select kernels of one (rows, q) for an indexer cache layout
    (every DSA layer's is the same). DCP (`pitch`): DeepGEMM-layout logits and,
    `packed`, the local top-`topk` select into B' rows (else none), which
    with `exchange` (W > 0) also pushes them to the W ranks (topk_exchange).
    `page`: the MLA cache's tokens per block (TP select). `fp4`: MXFP4 keys
    and query. `f32`: FP32 logits and head weights (TP; IndexerSelect2)."""
    scorer = SingleItemIndexerScore if single_item else IndexerScore
    if single_item and rows in (6, 18, 24):
        scorer = StreamingIndexerScore
    score = scorer(
        rows,
        q,
        ctas,
        0 if pitch else topk,
        pitch,
        fp4=fp4,
        f32=f32,
        warp_schedule=warp_schedule,
        cross_score=cross_score,
    )
    if verify_pair:
        assert (rows, q, ctas, pitch) == (12, 6, 152, 131072)
        assert (topk, planes, page) == (384, 1, 1280)
        assert single_item and packed and warp_schedule and release
        assert not (exchange or warp_max or ids or fp4 or f32 or cross_score)
        score.verify_pair = True
    if warp_max:
        if q == 6 and rows in (78, 84, 90, 96):
            quad_max = True
            assert (ctas, exchange, topk, pitch, planes) == (152, 8, 384, 131072, 1)
            assert page in (1280, 1408) and hybrid_c2 and not hybrid_compact
            assert not rank_short and bounded == (rows == 96)
            assert packed and not cross_score and warp_schedule and packed_bound
            assert dense_wire == (rows in (78, 90))
            assert not (pooled or f32 or fp4 or single_item or direct8 or tiny)
        elif q == 6:
            assert (rows, q, ctas, exchange, topk, pitch, planes, page) == (
                18,
                6,
                152,
                8,
                384,
                131072,
                1,
                1280,
            )
            assert (
                single_item
                and standalone_c4
                and packed
                and warp_schedule
                and dense_wire
                and pooled
            )
            assert not (
                cross_score
                or hybrid_c2
                or hybrid_compact
                or rank_short
                or bounded
                or f32
                or fp4
                or direct8
                or tiny
                or packed_bound
            )
            assert scorer is StreamingIndexerScore
        else:
            assert rows in (56, 72, 80, 88, 96, 104, 112, 120, 128)
            assert (q, ctas, exchange, topk, pitch, planes) == (
                8,
                152,
                8,
                384,
                131072,
                1,
            )
            assert packed and cross_score == (rows != 72)
            assert warp_schedule == hybrid_compact == (rows != 56)
            assert hybrid_c2 == (rows not in (56, 72, 104, 112, 128))
            assert rank_short == (rows in (72, 96, 104, 112, 128))
            assert dense_wire == (rows not in (88, 112))
            assert packed_bound and bounded == (rows in (72, 96)) and not (
                pooled
                or f32
                or fp4
                or single_item
                or direct8
                or tiny
            )
        score.warp_max = True
        # Match the descriptor store and read even when the same row
        # count is prepared with different mailbox capacities.
        quad_max = quad_max or rows in (104, 112, 128)
        score.quad_max = quad_max
    fp8 = cutlass.Float8E4M3FN
    with torch.accelerator.device_index(device):
        if fp4:
            stride = (1, FP4_ROW, HEADS * DIM)
            query = fake((FP4_ROW, HEADS, rows), stride, torch.uint8)
            key_view = fake(*keys, torch.uint8)
            q_scales = fake((rows, HEADS), (HEADS * DIM // 4, 1), torch.int32, 4)
        else:
            query = fake((rows * HEADS, DIM, 1), (DIM, 1, rows * HEADS * DIM), fp8)
            key_view = fake(*keys, fp8)
            q_scales = fake((rows,), (1,), torch.int32, 4)  # unused: the row ends
        w_dtype = torch.float32 if f32 else torch.bfloat16
        weights = fake((rows * HEADS,), (1,), w_dtype)
        scale_view = fake(*scales, torch.int32)
        table = Int64(0), Int32(0), Int32(0)
        ends = fake((rows,), (1,), torch.int32, 4)
        scratch = fake(logits, (1,), cutlass.Int16)
        tops = fake(tops, (1,), cutlass.Int16)
        s = make_fake_stream()
        args: tuple = query, weights, key_view, scale_view, *table, ends, scratch, tops
        args += (q_scales, s)
        score_kernel = cute.compile(score, *args)
        if score.sco or single_item:  # same carveout as IndexFront
            score_kernel = prepare_shared_carveout(score_kernel, device, 100)
        if pitch:
            if not packed:
                return score_kernel, None
            width = packed_row_words(topk, planes)
            out = fake((rows, width), (width, 1), torch.int32, 4)
            valid = fake((rows,), (1,), torch.int32, 4)
            clusters = local_cluster(exchange, rows) if exchange else 1
            split = local_split(exchange, rows) if exchange else None
            # EP48. Split long rows earlier even when a second wave is
            # needed. Keep the original 4096 threshold for k5 B11 and B12.
            if hybrid_c2 and (exchange, topk, clusters, ctas) == (8, 384, 1, 152):
                if q == 6 and rows in (66, 72):
                    clusters, split = 2, 4096
                elif (q == 6 and rows in (54, 60, 78, 84, 90, 96)) or (
                    q == 8 and rows in (64, 80, 88, 96, 120)
                ):
                    clusters, split = 2, 2048
            # Standalone DCP8 k5 B3. The longest row gates the merge.
            # Short rows still select on CTA 0 below 2048 eight-key vectors.
            if standalone_c4 and (exchange, q, topk, rows, clusters, ctas) == (
                8,
                6,
                384,
                18,
                1,
                152,
            ):
                clusters, split = 4, 2048
            if rank_short:
                assert exchange == 8 and topk == 384 and ctas == 152
                assert (q == 8 and 72 <= rows <= 128) or (q == 6 and 72 <= rows <= 96)
                clusters, split = 2, 2048
            local = IndexerLocalTopk(
                rows, topk, pitch, exchange, clusters, split, planes=planes
            )
            # Include the deployment decision in the compile cache key.
            local.direct8 = (
                direct8
                and dense_wire
                and clusters == 4
                and planes == 1
                and (exchange, q, topk, ctas) == (8, 6, 384, 152)
                and not rank_short
                and not packed_bound
            )
            local.tiny = (
                tiny
                and pooled
                and bounded
                and local.split_from == 1552
                and dense_wire
                and clusters == 4
                and planes == 1
                and (exchange, q, topk, ctas) == (8, 6, 384, 152)
                and not rank_short
                and not packed_bound
            )
            # Only long B3 rows use the register list and bounded finish.
            local.split_register = (
                standalone_c4
                and dense_wire
                and pooled
                and clusters == 4
                and (exchange, q, topk, rows, ctas, planes, local.split_from)
                == (8, 6, 384, 18, 152, 1, 2048)
                and not packed_bound
                and not rank_short
            )
            # Let the 96-CTA MLA branch start before the 72-CTA selector
            # on the standalone B3 dense register path. Keep outgoing PDL.
            local.selector_pdl = not local.split_register
            local.bounded = bounded
            # EP48 verify. Sign ordering alone wins on the 4096-vector
            # split. Pack the lower-bound votes too at the other measured
            # geometries. The full candidate histogram always stays 32-bit.
            if packed_bound and not pooled:
                if (q == 6 and rows in (48, 66, 72)) or (q == 8 and rows == 48):
                    local.sign_order = (clusters, split) == (2, 4096)
                else:
                    single = (q == 6 and rows <= 42) or (q == 8 and rows <= 56)
                    expected = (1, None) if single else (2, 2048)
                    local.sign_order = local.pair_bound = (clusters, split) == expected
            # EP48 verify. Keep only widths measured with this exchange layout.
            local.retain_keys = (
                local.pair_bound
                and rank_short
                and q == 8
                and dense_wire
                and rows in (72, 96, 104, 128)
            )
            local.dense_wire = dense_wire
            local.rank_q = q if rank_short else 0
            local.pooled = pooled and 1 < clusters <= 4 and clusters * rows <= ctas
            local.compact = (
                hybrid_compact
                and (exchange, topk, ctas) == (8, 384, 152)
                # Keep refinement for tied scores when ranking k7 B16.
                and (clusters == 1 or (rank_short and q == 8 and rows == 128))
                and (
                    (q, rows) == (6, 42)
                    or (q == 8 and rows in (72, 80, 88, 96, 104, 112, 120, 128))
                )
            )
            # EP48 k7 B6. Keep PDL and the dense wire. Long rows still
            # split, with pooled maxima and a register-resident finish.
            if (
                direct8
                and cross_score
                and packed_bound
                and dense_wire
                and not (rank_short or warp_schedule or bounded or fp4)
                and (exchange, q, rows, topk, ctas, planes) == (8, 8, 48, 384, 152, 1)
                and (pitch, clusters, split) == (131072, 2, 4096)
            ):
                local.direct8 = local.pooled = local.split_register = True
            peers = dynamic_fake(1, torch.int64)
            epoch = dynamic_fake(1, torch.int32)
            xargs = peers, epoch, Int32(0), Int32(1)
            local.refine_bound = local.compact and refine_bound
            if warp_max:
                if q == 6 and rows in (78, 84, 90, 96):
                    assert local.clusters == 2 and local.split_from == 2048
                    assert local.pair_bound and local.sign_order
                    assert local.dense_wire == dense_wire
                    assert not local.retain_keys and not local.compact
                    local.rank_q = 0
                    local.refine_bound = local.compact = local.bounded = False
                elif q == 6:
                    assert local.clusters == 4 and local.split_from == 2048
                    assert (
                        local.split_register and local.pooled and not local.selector_pdl
                    )
                    assert local.dense_wire and not (
                        local.direct8 or local.tiny or local.compact
                    )
                    # Standalone TP8 k5 B3 only. The compressed branch
                    # below uses all 32 warps for each 384th-vote cut.
                    local.parallel_cut = (
                        standalone_c4
                        and local.split_register
                        and not local.selector_pdl
                        and single_item
                        and dense_wire
                        and not quad_max
                        and (rows, q, ctas, exchange, topk, pitch, planes, page)
                        == (18, 6, 152, 8, 384, 131072, 1, 1280)
                    )
                    local.split_register = local.pooled = False
                    local.pair_bound = local.sign_order = True
                else:
                    expected = (1, 1024) if rows == 56 else (2, 2048)
                    assert (local.clusters, local.split_from) == expected
                    assert local.pair_bound and local.sign_order
                    assert local.dense_wire == dense_wire
                    if rank_short:
                        # One CTA per row instead of a ranked 144-CTA launch.
                        assert local.retain_keys == dense_wire
                        assert local.refine_bound == local.compact == (rows == 128)
                        local.rank_q = 0
                        local.retain_keys = local.refine_bound = local.compact = False
                        local.bounded = False
                    else:
                        assert not (
                            local.retain_keys or local.refine_bound or local.compact
                        )
                local.clusters = 1
                local.warp_max = True
                local.quad_max = quad_max
                # 96 rows can be either k5 B16 (three rows per group) or
                # k7 B12 (four). The reader must match the scoring epilogue.
                local.triple_summary = q == 6 and rows in (78, 84, 90, 96)
                local.fold_cut = fold_cut
                local.wire_only = wire_only
                if wire_only:
                    assert fold_cut and quad_max and local.selector_pdl
                    assert local.sign_order and local.pair_bound
                    assert q in (6, 8)
                    assert (exchange, topk, pitch, planes) == (8, 384, 131072, 1)
                local = cute.compile(
                    local, (scratch, tops), ends, out, valid, *xargs, s
                )
            else:
                local = cute.compile(local, scratch, ends, out, valid, *xargs, s)
            return score_kernel, local
        if f32:  # the select over FP32 logits (select2.py)
            from .select2 import IndexerSelect2, split_clusters

            args = rows, q, topk, ids, release, page
            split = envs.VLLM_K31_DSA_SPLIT_SELECT
            select: IndexerSelect | IndexerSelect2 = IndexerSelect2(
                *args, clusters=split_clusters(rows, ctas) if split else 1
            )
        else:
            clusters = select_cluster(rows, ctas)
            select = IndexerSelect(
                rows,
                q,
                topk,
                logical=ids,
                release=release,
                page=page,
                clusters=clusters,
            )
        out = fake((rows, topk), (topk, 1), torch.int32, 4)
        valid = fake((rows,), (1,), torch.int32, 4)
        args = scratch, tops, ends, *table[:2], Int32(0), out, valid, out, s
        select_kernel = cute.compile(select, *args)
    return score_kernel, select_kernel


def _warp_schedule(rows, q, topk, standalone_tp8, score_rows):
    """Select the single-warp tile prefix scan for measured DCP8 shapes."""
    if topk != 384:
        return False
    if not SCORE_PREFETCH:
        return rows in score_rows
    # Standalone GB300 TP8+DCP8 only. The scan still precedes the PDL wait.
    # B1 and k7 B4 did not consistently beat the duplicate control.
    return standalone_tp8 and (
        (q == 6 and rows in (12, 18, 24, 30, 36, 42, 48, 54))
        or (q == 8 and rows in (16, 24, 40, 48, 56, 64, 72))
    )


class FusedIndexer:
    """The fused decode indexer of one DSA layer, compiled per (rows, q) for the
    layer's indexer cache. TP: `run` -> (physical rows [B, topk] of the MLA
    cache, valid counts [B]). DCP (`local_topk` N > 0, the top-k merge's
    candidates per rank): `run_dcp` scores this rank's keys into DeepGEMM's
    logits layout and, `packed`, selects each row's local top-N as the merge's
    B' rows. With an `exchange` (topk_exchange.TopkExchange) and the #63
    merge's rescue workspace, `run_exchange` instead pushes the B' rows to
    every rank over NVLink and merges them (ExchangeMerge) at the rows
    `exchanges` (`page`: the MLA cache's tokens per block). `logits_dtype`
    float32 (TP): FP32 logits from FP32 head weights, selected by IndexerSelect2."""

    def __init__(
        self,
        indexer,
        shapes,
        device,
        max_rows,
        local_topk=0,
        packed=False,
        hold=(),
        page=PAGE,
        exchange=None,
        logits_dtype=torch.bfloat16,
        c2_rows=(),
        compact_rows=(),
        score_rows=(),
        standalone_tp8=False,
        parallel_rows=(),
        early_rope_rows=(),
        paired_wait_rows=(),
        quad_rows=(),
    ):
        cache = indexer.k_cache.kv_cache
        self.logits_dtype = logits_dtype
        self.f32 = logits_dtype == torch.float32
        # The (rows, q) whose select must not launch the next kernel early (TP: it
        # is a decode that reads the rows before its PDL wait; IndexerSelect).
        self.hold = frozenset(hold)
        self.indexer, self.device, self.page = indexer, device, page
        self.topk = local_topk or indexer.topk_tokens
        self.packed = packed and local_topk > 0
        self.c2_rows = c2_rows
        self.compact_rows = compact_rows
        self.parallel_rows = parallel_rows
        self.early_rope_rows = frozenset(early_rope_rows)
        self.paired_wait_rows = frozenset(paired_wait_rows)
        self.quad_rows = frozenset(quad_rows)
        self.score_rows = score_rows
        self.standalone_tp8 = standalone_tp8
        # The B' rows' bit planes (the merge's, dcp_topk_merge.index_planes).
        self.planes = index_planes()
        self.fp4 = is_fp4_cache(cache)
        blocks, unit = cache.shape[0], cache.stride(0)
        row = FP4_ROW if self.fp4 else DIM  # key bytes per token
        if self.fp4:  # E2M1 bytes [64 B, 64 keys, blocks]
            self.keys = torch.as_strided(cache, (row, PAGE, blocks), (1, row, unit))
        else:
            self.keys = torch.as_strided(
                cache, (PAGE, DIM, blocks), (DIM, 1, unit)
            ).view(torch.float8_e4m3fn)
        words = cache.view(torch.int32)
        self.scales = torch.as_strided(
            words,
            (blocks, PAGE),
            (unit // 4, 1),
            storage_offset=words.storage_offset() + PAGE * row // 4,
        )
        if local_topk:  # a rank's keys of a context (interleave 1)
            from vllm.model_executor.layers.sparse_attn_indexer import (
                dcp_decode_logits_width,
            )

            self.max_local_len = dcp_decode_logits_width(
                indexer.max_model_len, indexer.dcp_world_size, 1
            )
        args = indexer, device, max_rows, local_topk, blocks, logits_dtype
        buffers = reserve(*args)
        self.logits, self.tops, self.out, self.valid, self.ends, self.pitch = buffers
        self.ctas = torch.cuda.get_device_properties(device).multi_processor_count
        self.ids: torch.Tensor | None = None
        self.kernels = {shape: self.compile(*shape) for shape in shapes}
        # DCP exchange (run_exchange): its push-variant local select and merge
        # per shape whose rows the exchange and the rescue workspace hold.
        self.exchange, self.workspace = exchange, None
        self.exchange_kernels: dict = {}
        self.warp_max_scores: dict = {}
        self.pair_score = None
        if exchange is not None and self.packed:
            from vllm.models.kimi_k3.nvidia.ops.dcp_topk_merge.kernels import (
                get_dcp_topk_rescue_workspace,
            )

            topk = indexer.topk_tokens
            self.workspace = get_dcp_topk_rescue_workspace(topk, local_topk)
            for rows, q in shapes:
                if self.exchanges(rows):
                    self.exchange_kernels[rows, q] = self.compile_exchange(rows, q)

    def _single_item_score(self, rows, q, packed):
        return (
            SCORE_PREFETCH
            and self.standalone_tp8
            and packed
            and not self.fp4
            and not self.f32
            and 0 < self.pitch <= 131072
            and rows in (6, 12, 18, 24)
            and (q, self.ctas, self.topk, self.planes, self.page)
            == (6, 152, 384, 1, 1280)
            and self.indexer.dcp_world_size == 8
            and self.indexer.topk_tokens == 2048
        )

    def _cross_score(self, rows, q):
        # Hybrid passes parallel_rows only for the GB300 EP48 NVFP4 path.
        if q != 8 or rows not in _CROSS_SCORE_ROWS or rows not in self.parallel_rows:
            return False
        # At these widths the faster join requires both changes. The score
        # kernel alone can regress when the FP8 sender is unavailable.
        if rows in (32, 80, 88, 104) and rows not in self.early_rope_rows:
            return False

        from ..mla.query import FP8_QWIRE
        from .topk_exchange import LL64, TB

        return (
            FP8_QWIRE
            and LL64
            and TB == 512
            and not (SCORE_PREFETCH or self.standalone_tp8 or self.fp4 or self.f32)
            and self.packs(rows)
            and (self.ctas, self.topk, self.planes) == (152, 384, 1)
            and (
                self.page == 1280
                or (self.page == 1408 and rows in _EP48_PAGE1408_ROWS[q])
            )
            and self.indexer.dcp_world_size == 8
            and self.indexer.topk_tokens == 2048
            and 0 < self.pitch <= 131072
        )

    def prepare_pair_score(self):
        """Compile a matching query/score pair only for the standalone dense wire."""
        shape = 12, 6
        if not (
            self.pitch == 131072
            and self.ids is None
            and self._single_item_score(12, 6, self.packs(12))
            and shape in self.exchange_kernels
            and shape not in self.warp_max_scores
            and shape not in self.hold
            and self.exchange is not None
            and self.logits_dtype == torch.bfloat16
            and _warp_schedule(12, 6, 384, self.standalone_tp8, self.score_rows)
        ):
            return False
        _, merge = self.exchange_kernels[shape]
        if not (
            merge.exchange.world == 8
            and merge.exchange.dense
            and merge.select == "digits"
        ):
            return False
        self.pair_score = self.compile(*shape, verify_pair=True)[0]
        return True

    def compile(self, rows, q, *, verify_pair=False):
        logits = tuple(self.logits.shape)
        keys = tuple(self.keys.shape), tuple(self.keys.stride())
        scales = tuple(self.scales.shape), tuple(self.scales.stride())
        tops = tuple(self.tops.shape)
        args: tuple = rows, q, self.topk, self.ctas, keys, scales, logits, tops
        packed = self.packs(rows)
        args += (self.device.index, self.ids is not None, self.pitch, packed)
        release = (rows, q) not in self.hold
        return compile_indexer(
            *args,
            release=release,
            single_item=self._single_item_score(rows, q, packed),
            verify_pair=verify_pair,
            page=self.page,
            cross_score=self._cross_score(rows, q),
            warp_schedule=_warp_schedule(
                rows, q, self.topk, self.standalone_tp8, self.score_rows
            ),
            fp4=self.fp4,
            planes=self.planes,
            f32=self.f32,
        )

    def exchanges(self, rows):
        """DCP: whether `run_exchange` serves `rows` rows (the exchange and
        rescue workspace hold them; the same on every rank). Also past the SM
        count: there the local select's rows share SMs (~1.7x slower than one
        row per SM), but the exchange still drops the NCCL all-gather, #63's
        DeepSelect + pack, select and rescue kernels (GB300 HIGH hybrid decode,
        310 rows at DCP8: the all-gather alone is 30-34 us per DSA layer)."""
        from vllm.models.kimi_k3.nvidia.ops.dcp_topk_merge import exchange_only

        ws, ex = self.workspace, self.exchange
        return (
            ws is not None
            and not exchange_only(ex.world)  # DCP > 16: the TP16 chain's merge only
            and self.packed
            and rows <= min(ws.max_rows, ex.rows)
            and (ws.world_size, ws.rank) == (ex.world, ex.rank)
        )

    def compile_exchange(self, rows, q, emit_ids=False):
        """(the push-variant local select, ExchangeMerge) of (rows, q)."""
        from .topk_exchange import LL64, TB, ExchangeMerge, digits_half, merge_select

        logits = tuple(self.logits.shape)
        keys = tuple(self.keys.shape), tuple(self.keys.stride())
        scales = tuple(self.scales.shape), tuple(self.scales.stride())
        tops = tuple(self.tops.shape)
        args: tuple = rows, q, self.topk, self.ctas, keys, scales, logits, tops
        args += (self.device.index, False, self.pitch, True)
        world = self.exchange.world
        # GB300 standalone k5 verification only. Keep q=1 and hybrid graphs separate.
        pooled = (
            self.standalone_tp8
            and not emit_ids
            and q == 6
            and rows in (6, 12, 18, 30, 42)
            and (world, self.topk, self.ctas, self.planes) == (8, 384, 152, 1)
            and self.indexer.topk_tokens == 2048
        )
        # parallel_rows is the EP48 policy, except k5 B16 uses C2 and
        # delayed radix. Keep the existing projection and merge exclusions.
        hybrid_1408 = (
            self.page == 1408
            and rows in _EP48_PAGE1408_ROWS.get(q, ())
            and not self.standalone_tp8
            and self.ctas == 152
            and self.planes == 1
            and (
                rows in self.parallel_rows
                or ((q, rows) == (6, 96) and rows in self.c2_rows)
            )
        )
        hybrid_radix = (
            not self.standalone_tp8
            and not emit_ids
            and LL64
            and TB == 512
            and merge_select(rows, self.indexer.topk_tokens, self.topk, world, emit_ids)
            == "radix"
            and (world, self.topk, self.ctas, self.planes, self.indexer.topk_tokens)
            == (8, 384, 152, 1, 2048)
            and (self.page == 1280 or hybrid_1408)
        )
        # EP48 NVFP4, settled parallel digits. Retain the standard
        # exchange for rescue and mixed-tie regressions on TP8.
        hybrid_dense = (
            hybrid_radix
            and rows in self.parallel_rows
            and (
                (q == 6 and (rows in range(12, 84, 6) or rows == 90))
                or (q == 8 and rows in range(16, 129, 8) and rows not in (88, 112))
            )
        )
        standalone_dense = (
            self.standalone_tp8
            and not emit_ids
            and LL64
            and TB == 512
            and q == 6
            and rows in (6, 12, 18, 24, 30, 36, 42, 48, 54)
            and (world, self.topk, self.ctas, self.planes) == (8, 384, 152, 1)
            and self.indexer.topk_tokens == 2048
            and self.page == 1280
            and digits_half(world)
        )
        dense_wire = hybrid_dense or standalone_dense
        # Standalone k5 B1 and B2 only, with four CTAs per row and
        # the tested dense one-plane transport.
        small_verify = (
            pooled
            and rows in (6, 12)
            and LL64
            and TB == 512
            and self.page == 1280
            and digits_half(world)
            and dense_wire
            and local_cluster(world, rows) == 4
            # IndexerLocalTopk clamps the split to clusters * (topk + clusters).
            and (local_split(world, rows) or LOCAL_SPLIT_FROM) <= 4 * (self.topk + 4)
        )
        warp_max = (
            q == 8
            and (
                rows in (56, 120)
                or (
                    rows in (104, 112, 128)
                    and rows in self.quad_rows
                    and (rows == 128 or self.exchange.rows == 128)
                )
                or (rows in (80, 88) and rows in self.paired_wait_rows)
            )
            and self.pitch == 131072
            and self.page in (1280, 1408)
            and hybrid_radix
            and rows in self.parallel_rows
            # B11 and B14 keep the standard LL64 exchange.
            and hybrid_dense == (rows not in (88, 112))
            and not emit_ids
            and (
                # B7 already uses a single CTA per row and the ordinary score scan.
                (
                    rows == 56
                    and rows not in self.compact_rows
                    and rows not in self.c2_rows
                    and rows not in self.score_rows
                    and local_split(world, rows) is None
                    and LOCAL_SPLIT_FROM == 1024
                )
                or (
                    rows != 56
                    and rows in self.compact_rows
                    and (rows in self.c2_rows) == (rows not in (104, 112, 128))
                    and rows in self.score_rows
                )
            )
            and rows in self.early_rope_rows
            and self._cross_score(rows, q)
            # The hybrid C2 override must see the default single-CTA layout.
            and local_cluster(world, rows) == 1
            and LOCAL_SPLIT_FROM <= 2048
        )
        # Standalone GB300 k5 B3. The streaming scorer publishes one
        # maximum per warp for the matching single-CTA selector.
        streaming_max = (
            standalone_dense
            and pooled
            and (rows, q, self.pitch) == (18, 6, 131072)
            and self._single_item_score(rows, q, True)
            and _warp_schedule(rows, q, self.topk, self.standalone_tp8, self.score_rows)
            and local_cluster(world, rows) == 1
            and LOCAL_SPLIT_FROM <= 2048
        )
        # EP48 k5 uses three score rows per warp and a padded summary.
        triple_max = (
            q == 6
            and (
                rows in (84, 96)
                or (rows in (78, 90) and rows in self.paired_wait_rows)
            )
            and hybrid_radix
            and self.pitch == 131072
            and self.exchange.rows == 96
            and self.indexer.dcp_world_size == 8
            and self.packed
            and not (self.fp4 or self.f32)
            and hybrid_dense == (rows in (78, 90))
            and rows not in self.compact_rows
            and rows in self.c2_rows
            and rows in self.score_rows
            and (rows in self.parallel_rows) == (rows != 96)
            and not self._cross_score(rows, q)
            and local_cluster(world, rows) == 1
            and LOCAL_SPLIT_FROM <= 2048
        )
        # Keep the deployed C2 selector outside these EP48 width/cap pairs.
        small_quad = (
            q == 8
            and (rows, self.exchange.rows) in ((72, 96), (72, 128), (96, 96), (96, 128))
            and self.packed
            and not (emit_ids or self.fp4 or self.f32)
            and self.pitch == 131072
            and hybrid_dense
            and hybrid_radix
            and rows in self.compact_rows
            and rows in self.score_rows
            and rows in self.early_rope_rows
            and self._cross_score(rows, q) == (rows == 96)
            and (rows in self.c2_rows) == (rows == 96)
            and local_cluster(world, rows) == 1
            and LOCAL_SPLIT_FROM <= 2048
        )
        warp_max = warp_max or streaming_max or triple_max or small_quad
        fold_cut = (
            small_quad
            or triple_max
            or (
                warp_max
                and q == 8
                and rows in self.quad_rows
                and (
                    (rows == 56 and self.exchange.rows in (64, 128))
                    or (rows in (80, 88) and self.exchange.rows in (96, 128))
                    or (rows in (104, 112, 120, 128) and self.exchange.rows == 128)
                )
            )
        )
        score, local = compile_indexer(
            *args,
            single_item=streaming_max,
            # ExchangeMerge consumes the wire and rescue logits. Only omit
            # local B' scratch for these packed EP48 exchanges without IDs.
            wire_only=small_quad
            or (
                fold_cut
                and self.packed
                and not (emit_ids or self.fp4 or self.f32)
                and (q, rows, self.exchange.rows, dense_wire)
                in (
                    (6, 78, 96, True),
                    (6, 84, 96, False),
                    (6, 90, 96, True),
                    (6, 96, 96, False),
                    (8, 56, 64, True),
                    (8, 56, 128, True),
                    (8, 80, 96, True),
                    (8, 80, 128, True),
                    (8, 88, 96, False),
                    (8, 88, 128, False),
                    (8, 104, 128, True),
                    (8, 120, 128, True),
                    (8, 128, 128, True),
                )
            ),
            warp_max=warp_max,
            # EP48 k5 B13–16 and k7 with packed warp maxima. Keep
            # the original delayed radix and LL64 publication choices.
            fold_cut=fold_cut,
            quad_max=small_quad
            or (
                warp_max
                and rows in self.quad_rows
                and (rows, self.exchange.rows)
                in (
                    (56, 64),
                    (56, 128),
                    (80, 96),
                    (80, 128),
                    (88, 96),
                    (88, 128),
                    (120, 128),
                )
            ),
            dense_wire=dense_wire,
            direct8=(standalone_dense and rows == 24)
            or (
                hybrid_dense
                and (rows, q) == (48, 8)
                and rows in self.early_rope_rows
                and min(self.exchange.rows, 128) in (64, 96, 128)
            ),
            tiny=standalone_dense and small_verify and rows in (6, 12),
            pooled=pooled,
            # GB300 EP48 NVFP4 B3-16. k5 B16 keeps delayed radix
            # instead of parallel digits and is gated by the EP48 C2 rows.
            packed_bound=hybrid_radix
            and (
                (q == 6 and rows in range(18, 96, 6) and rows in self.parallel_rows)
                or (
                    (q, rows) == (6, 96)
                    and rows in self.c2_rows
                    and rows not in self.parallel_rows
                )
                or (
                    q == 8
                    and rows in range(24, 129, 8)
                    and rows in self.parallel_rows
                    and (rows <= 64 or rows in self.compact_rows)
                )
            ),
            # Capped histogram on standalone DCP8 k5 B1 and B2 and the validated
            # hybrid widths. If the cap is hit, use full radix selection.
            bounded=small_verify
            or (
                hybrid_radix
                and (
                    (q == 6 and rows in self.c2_rows and rows in (96,))
                    or (q == 8 and rows in self.compact_rows and rows in (72, 96))
                )
            ),
            cross_score=self._cross_score(rows, q),
            warp_schedule=_warp_schedule(
                rows, q, self.topk, self.standalone_tp8, self.score_rows
            ),
            page=self.page,
            fp4=self.fp4,
            exchange=world,
            planes=self.planes,
            hybrid_c2=rows in self.c2_rows
            and ((q == 6 and rows in (66, 72)) or (q in (6, 8) and not emit_ids)),
            hybrid_compact=rows in self.compact_rows
            and (q == 8 or ((q, rows) == (6, 42) and not emit_ids)),
            refine_bound=not emit_ids
            and rows in (42, 72, 80, 88, 96, 104, 112, 120, 128),
            rank_short=not emit_ids
            and (world, self.topk, self.ctas) == (8, 384, 152)
            and q == 8
            and rows in self.compact_rows
            and (
                rows in (72, 96, 112)
                or (rows in (104, 128) and hybrid_radix and rows in self.parallel_rows)
            ),
            standalone_c4=self.standalone_tp8 and (rows, q) == (18, 6),
        )
        topk = self.indexer.topk_tokens
        wire = self.exchange
        if hybrid_dense:
            wire = wire.hybrid_dense_view()
        elif standalone_dense and rows > 24:
            wire = wire.wide_dense_view()
        elif dense_wire:
            wire = wire.dense_view()
        merge = ExchangeMerge(
            wire,
            self.workspace,
            rows,
            topk,
            self.page,
            emit_ids,
            hybrid_1408=hybrid_1408,
            hybrid_parallel=not self.standalone_tp8
            and self.ctas == 152
            and self.planes == 1
            and q in (6, 8)
            and rows in self.parallel_rows,
            stage_pages=pooled and rows <= 48,
            early_attention=pooled and rows in (6, 18),
            score_windows=self.standalone_tp8
            and self.ctas == 152
            and q == 6
            and rows == 12,
            parallel_init=self.standalone_tp8
            and self.ctas == 152
            and q == 6
            and rows in (6, 24, 36, 48, 54),
            # The EP48 policy selects these DCP8 verification widths before capture.
            delayed=not self.standalone_tp8
            and self.ctas == 152
            and self.planes == 1
            and (
                (q == 6 and rows in self.c2_rows and rows in range(54, 97, 6))
                or (q == 8 and rows in self.compact_rows and rows in range(72, 129, 8))
            ),
            preload=q == 8
            and rows in self.compact_rows
            and rows in (96, 104, 112, 120, 128),
        )
        if warp_max:
            self.warp_max_scores[rows, q] = score
        return local, merge

    def packs(self, rows):
        """DCP: whether `run_dcp` selects the B' rows itself: one CTA per row
        on its own SM (past the SM count, rows sharing an SM select about 1.7x
        slower, behind DeepSelect + #63's pack; measured on GB300 at 160-320
        rows)."""
        return self.packed and rows <= self.ctas

    def write_ids(self, ids: torch.Tensor):
        """Also write the selected key indices (the logical top-k, -1 past the
        count) into `ids` [>= rows, topk] (tests; TP only)."""
        assert not self.pitch
        self.ids = ids
        self.kernels = {shape: self.compile(*shape) for shape in self.kernels}

    def _ids(self, out, rows):
        return out if self.ids is None else self.ids[:rows]

    @staticmethod
    def _table(t):
        """(address, row pitch, width) of an int32 block table view."""
        assert t.dtype == torch.int32 and t.stride(1) == 1
        return Int64(t.data_ptr()), Int32(t.stride(0)), Int32(t.shape[1])

    def score(self, q_fp8, head_w, index_decode, rows, q, alternate=None):
        """The scorer over the step's rows -> the per-row ends (cute)."""
        score, _ = self.kernels[rows, q]
        if alternate is not None:
            score = alternate
        assert head_w.dtype == self.logits_dtype, (head_w.dtype, self.logits_dtype)
        ends = index_decode.seq_lens.reshape(-1)
        index_table = index_decode.block_table
        if q > 1 and index_table.shape[0] == ends.shape[0]:
            index_table = index_table[::q]  # expanded per row
        if ends.shape[0] < rows:  # rows past the step's decodes: empty
            self.ends[ends.shape[0] : rows].zero_()
            self.ends[: ends.shape[0]].copy_(ends)
            ends = self.ends
        ends = ends[:rows]
        if self.fp4:  # the MXFP4 query in the query rows (index.py)
            packed, q_scales = fp4_query_views(q_fp8, rows)
            query = packed.permute(2, 1, 0)  # [64 B, 32, rows]
        else:
            query = torch.as_strided(
                q_fp8[:rows].view(torch.float8_e4m3fn),
                (rows * HEADS, DIM, 1),
                (DIM, 1, rows * HEADS * DIM),
            )
            q_scales = ends  # unused (any Int32 tensor)
        score(
            to_cute(query),
            to_cute(head_w[:rows].reshape(-1)),
            to_cute(self.keys),
            to_cute(self.scales),
            *self._table(index_table),
            to_cute(ends, 4),
            to_cute(self.logits),
            to_cute(self.tops),
            to_cute(q_scales, 4),
            stream(self.device),
        )
        return ends

    def run(
        self, q_fp8, head_w, index_decode, block_table, block_rows, rows, q, beside=None
    ):
        """TP. `index_decode`: the indexer's decode metadata (per-row ends and
        index block table); `block_table` / `block_rows`: the MLA cache's.
        `beside`: launches work that waits for the scorer (the event it gets) on
        another stream, after the select, which then has its SMs first."""
        assert not self.pitch
        _, select = self.kernels[rows, q]
        ends = self.score(q_fp8, head_w, index_decode, rows, q)
        if beside is not None:
            scored = torch.cuda.current_stream(self.device).record_event()
        out, valid = self.out[:rows], self.valid[:rows]
        select(
            to_cute(self.logits),
            to_cute(self.tops),
            to_cute(ends, 4),
            *self._table(block_table[: rows // q])[:2],
            Int32(block_rows),
            to_cute(out, 4),
            to_cute(valid, 4),
            to_cute(self._ids(out, rows), 4),
            stream(self.device),
        )
        if beside is not None:
            beside(scored)
        return out, valid

    def run_dcp(self, q_fp8, head_w, index_decode, rows, q):
        """DCP -> (this rank's local top-N of every row as B' rows [rows, N + N /
        32] when `packs(rows)`, else None; the BF16 logits [rows, pitch] in
        DeepGEMM's layout; the row ends [rows]). The B' rows' counts land in
        `valid`. The exact merge takes the logits with the B' rows (a saturated
        rank re-reads its row), so nothing here writes them until the next call."""
        assert self.pitch
        ends = self.score(q_fp8, head_w, index_decode, rows, q)
        logits = self.logits[: rows * self.pitch].view(torch.bfloat16)
        logits = logits.view(rows, self.pitch)
        if not self.packs(rows):
            return None, logits, ends
        _, select = self.kernels[rows, q]
        out, valid = self.out[:rows], self.valid[:rows]
        s = stream(self.device)
        select(
            to_cute(self.logits),
            to_cute(ends, 4),
            to_cute(out, 4),
            to_cute(valid, 4),
            *self.exchange_args(),
            s,
        )
        return out, logits, ends

    def exchange_args(self, exchange=None):
        """The local select's exchange arguments (placeholders without one)."""
        ex = self.exchange if exchange is None else exchange
        if ex is None:
            dummy = self.ends[:1]
            peers = dummy_peers(self.device)
            return dynamic_view(peers), dynamic_view(dummy), Int32(0), Int32(1)
        peers, epoch = dynamic_view(ex.peers), dynamic_view(ex.epoch)
        return peers, epoch, Int32(ex.rank), Int32(ex.rows)

    def run_exchange(
        self, q_fp8, head_w, index_decode, rows, q, merge, ids=None
    ):  # fmt: skip
        """DCP over the exchange (`exchanges(rows)`): score this rank's keys,
        push the local top-N B' rows to every rank, and merge every rank's
        into this rank's KV rows. `merge`: ExchangeMerge's (req_id,
        block_table, stride_rows, rows_out, valid_out, max_local_len) of the
        `rows` rows; `ids`: also the global ids [rows, K] (tests).
        Collective over the DCP group (every rank the same rows)."""
        assert self.pitch and (rows, q) in self.exchange_kernels
        req_id, block_table, stride_rows, rows_out, valid_out, max_local_len = merge
        alternate = self.warp_max_scores.get((rows, q)) if ids is None else None
        # Only the warp-max selector consumes the auxiliary tops array.
        scorer = alternate
        if ids is None and (rows, q) == (12, 6) and self.pair_score is not None:
            scorer = self.pair_score
        ends = self.score(q_fp8, head_w, index_decode, rows, q, scorer)
        logits = self.logits[: rows * self.pitch].view(torch.bfloat16)
        logits = logits.view(rows, self.pitch)
        key = (rows, q) if ids is None else (rows, q, "ids")
        if key not in self.exchange_kernels:
            self.exchange_kernels[key] = self.compile_exchange(rows, q, emit_ids=True)
        local, merger = self.exchange_kernels[key]
        out, valid = self.out[:rows], self.valid[:rows]
        s = stream(self.device)
        dense = to_cute(self.logits)
        local(
            (dense, to_cute(self.tops)) if alternate is not None else dense,
            to_cute(ends, 4),
            to_cute(out, 4),
            to_cute(valid, 4),
            *self.exchange_args(merger.exchange),
            s,
        )
        if max_local_len < logits.shape[1]:  # as the #63 merge's _bound_logits
            logits = logits[:, :max_local_len]
        merger(logits, ends, req_id, block_table, stride_rows, rows_out, valid_out, ids)
        return logits, ends
