# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W4A4 MXFP4 MoE prefill kernels for RDNA4 (gfx1200, gfx1201), in FlyDSL.

The OCP MX emulation experts dequantize every routed expert to bf16 on each
call and run the bf16 Triton grouped GEMM on activations that were MXFP4
quantize-dequantized. These kernels compute the same values from the packed
checkpoint layout, with no bf16 weight copy:

  quant    bf16 rows -> E2M1 codes + E8M0 scales per 32 values along K, with
           the rules of Quark's qdq_mxfp4 (scale mode "even"), so the codes
           dequantize bit for bit to what the emulation feeds its GEMM.
  gate_up  grouped over experts on moe_align_block_size's sorted rows; the
           epilogue rounds to bf16, applies silu_and_mul and quantizes its
           output to MXFP4 for the down projection.
  down     the same grouped GEMM, weighted by the router and rounded to bf16
           per slot; the workgroup that writes a token's last slot sums its
           slots as moe_sum does.

Both GEMM operands are E2M1 codes in E4M3 bytes. A W code's bits placed in
the low exponent bits and the top mantissa bit give exactly its value times
2^-6 (code 1, 0.5, lands on the E4M3 subnormal 0.5 * 2^-6); an A code goes
through a v_perm_b32 table to its value times 2^6 (2^-5 in blocks below
2^-120), which keeps the A factor, and its product with the W factor, within
fp32 where the block's result is. A 32-element block is two 16x16x16 FP8
WMMAs whose fp32 result is the exact block dot product (products of two E2M1
values are multiples of 0.25 up to 36). The block result is scaled by both
E8M0 exponents (exact) and added to an fp32 accumulator in K order (gate_up
starts at an expert-dependent 128-element chunk and wraps around), so the only
difference from the emulation is the order of the fp32 additions. This holds
for weight scales up to MAX_W_SCALE (larger ones keep the emulation) while the
accumulators stay finite: unfolded ones hold the results themselves, folded
ones (below) hold them in units of the column's weight scale, which stays
finite while every activation block scale times K is below 2^116.

Given a weight's per-column reference exponents R (`w_fold_ref`, computed
once per weight), the W scale goes into the W operand instead: code *
2^(scale - R) is still an exact E4M3 value when a column's block exponents
span at most WF_SPAN, the accumulator holds the column's sums in units of
2^R, and only the A scale multiplies the block result. gate_up then also
folds each A row's scales over a 4-block chunk when they span at most 9
exponents: where the chunk's rows and a wave's W columns together span at
most 9, its eight WMMAs accumulate in one exact chain and one FMA adds the
chunk, instead of one per block.

A workgroup stages each 4-block K chunk of its W and A rows (and the chunk's
A scales) in LDS, loaded in 16-byte pieces of each row's 64 contiguous bytes,
and the next chunk, or the next column tile's first, loads while the current
one is computed. Within a block a lane's two words of codes are split into
even and odd elements; A and W use the same split, which only reorders K
inside the block.

gfx12 wave32 16x16x16 WMMA lane layout (l = lane):
  A/B: row l % 16, K elements (l // 16) * 8 .. + 8
  C:   element i at row 8 * (l // 16) + i, column l % 16
"""

import functools

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import const_expr, gpu, range_constexpr

from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.attention.ops.flydsl_kernels import _run_compiled
from vllm.v1.attention.ops.flydsl_kernels.mma_utils import mma

QBLOCK = 32
BM = 32
NW = 4
THREADS = NW * 32
WAVE_N = 64
# gate_up: expert e starts its K loop at chunk (e * GATE_UP_ROT) % (K / 128),
# so the experts' workgroups do not all read the same DRAM channels at once.
GATE_UP_ROT = 7
# Largest span of a W column's block exponents that w_fold_ref folds.
WF_SPAN = 11
# Largest E8M0 weight scale the kernels take: the unfolded GEMM's factor
# 2^(scale + 6 - 127) must be a finite fp32.
MAX_W_SCALE = 248


def _ld(ptr, off, n, dt, atom):
    view = fx.make_view(ptr + off, fx.make_layout(n, 1))
    frag = fx.make_rmem_tensor(n, dt)
    fx.copy(fx.make_copy_atom(atom, dt), view, frag)
    return frag.load()


def _st(ptr, off, vec, n, dt, atom):
    view = fx.make_view(ptr + off, fx.make_layout(n, 1))
    frag = fx.make_rmem_tensor(n, dt)
    frag.store(vec)
    fx.copy(fx.make_copy_atom(atom, dt), frag, view)


def _g_ld(it, off, n, dt):
    return _ld(it, off, n, dt, fx.rocdl.BufferCopy(n * dt.width))


def _g_st(it, off, vec, n, dt):
    _st(it, off, vec, n, dt, fx.rocdl.BufferCopy(n * dt.width))


def _lds_ld(ptr, off, n, dt):
    return _ld(ptr, off, n, dt, fx.UniversalCopy(n * dt.width))


def _lds_st(ptr, off, vec, n, dt):
    _st(ptr, off, vec, n, dt, fx.UniversalCopy(n * dt.width))


def _vec(values, dt=fx.Float32):
    return fx.Vector.from_elements(list(values), dtype=dt)


def _lds_barrier():
    """Workgroup barrier that orders LDS only, so register prefetches of
    global memory stay in flight across it."""
    gpu.barrier(address_spaces=gpu.ir.ArrayAttr.get([gpu.lds_space()]))


def _pow2(biased):
    """fp32 2^(biased - 127) from an int32 biased exponent in [1, 254]."""
    return (biased << 23).bitcast(fx.Float32)


def _e4m3_pair(word):
    """Eight E2M1 codes (element 2j in the low nibble of byte j) as two words
    of E4M3 bytes worth each code's value times 2^-6: even elements, odd
    elements."""
    w = word.bitcast(fx.Uint32)
    even = ((w << 4) & 0x80808080) | ((w << 2) & 0x1C1C1C1C)
    odd = (w & 0x80808080) | ((w >> 2) & 0x1C1C1C1C)
    return even, odd


def _frag(word):
    """WMMA A/B operand (8 E4M3 values) from one word of codes."""
    even, odd = _e4m3_pair(word)
    return _vec([even, odd], fx.Uint32).bitcast(fx.Float8E4M3FN)


# E4M3 bytes of the E2M1 magnitudes 0..7 (0, 0.5, 1, 1.5, 2, 3, 4, 6) times
# 2^-5, low and high words; adding 8 * d to the nonzero bytes multiplies them
# by 2^d, exact (and normal) for d in [0, 11].
_TM5_LO, _TM5_HI = 0x14100800, 0x24201C18


def _frag_wf(word, t_lo, t_hi):
    """WMMA operand from one word of codes, magnitudes mapped through the
    table words (t_lo, t_hi) with v_perm_b32; even elements, odd elements."""
    w = word.bitcast(fx.Uint32)
    lo = (w & 0x07070707).bitcast(fx.Int32)
    hi = ((w >> 4) & 0x07070707).bitcast(fx.Int32)
    even = fx.Int32(fx.rocdl.perm_b32(t_hi, t_lo, lo)).bitcast(fx.Uint32)
    odd = fx.Int32(fx.rocdl.perm_b32(t_hi, t_lo, hi)).bitcast(fx.Uint32)
    even = even | ((w << 4) & 0x80808080)
    odd = odd | (w & 0x80808080)
    return _vec([even, odd], fx.Uint32).bitcast(fx.Float8E4M3FN)


def _a_block(eb):
    """An A block with E8M0 exponent eb: the shift d of its codes in E4M3
    (code * 2^(d - 5), through the _frag_wf tables) and its fp32 factor
    2^(eb + 5 - d - 127). d = 11 keeps the factor normal up to eb 252, and its
    product with a W factor finite where the block's result is; d = 0 below
    eb 7."""
    d = (eb >= 7).select(fx.Int32(11), fx.Int32(0))
    return d, _pow2(eb + 5 - d)


def _wmma(a, b, c):
    """16x16x16 E4M3 WMMA with fp32 accumulation."""
    atom = fx.make_mma_atom(fx.rocdl.WMMA(16, 16, 16, fx.Float8E4M3FN, fx.Float32))
    return mma(atom, c, a, b)


# ------------------------------------------------------------------ quantize


def _scale_exp(amax):
    """Quark "even" scale of a group with bf16 maximum `amax`: the maximum
    rounded to a power of two (up from a mantissa of 0.75), over 4, as an
    E8M0 exponent in [-127, 127]."""
    e = (((amax.bitcast(fx.Int32) >> 16) + 0x20) & 0x7F80) >> 7
    return (e == 0xFF).select(fx.Int32(127), fx.max(e - 129, fx.Int32(-127)))


def _code(v, inv):
    """E2M1 code of v * inv (inv = 2^-scale): |v| * inv rounded to a multiple
    of its E2M1 step (0.5 below 2, then 1, then 2) by adding and subtracting
    1.5 * 2^23 * step (fp32 addition rounds half to even), saturating at 6."""
    a = abs(v) * inv
    ea = fx.min(fx.max(a.bitcast(fx.Int32) >> 23, 127), 129)
    c = ((ea << 23) + ((22 << 23) | 0x400000)).bitcast(fx.Float32)
    rb = ((a + c) - c).minimumf(fx.Float32(6.0)).bitcast(fx.Int32)
    code = (rb == 0).select(fx.Int32(0), fx.max((rb >> 22) - 252, 1))
    return code | ((v.bitcast(fx.Int32) >> 28) & 8)


def _silu_mul(gate, up):
    """bf16(bf16(silu(gate)) * up) of bf16 values held in fp32, as
    silu_and_mul rounds it."""
    silu = gate / (fx.Float32(1.0) + fx.math.exp(-gate))
    prod = silu.to(fx.BFloat16).to(fx.Float32) * up
    return prod.to(fx.BFloat16).to(fx.Float32)


def _round_bf16(v):
    return v.to(fx.BFloat16).to(fx.Float32)


@functools.cache
def compile_quant():
    """MXFP4 quantization of bf16 values in groups of 32: codes (int32 words
    of eight) and E8M0 scales (uint8). One thread per group."""
    GT = 256

    @flyc.kernel
    def mxfp4_moe_quant(x: fx.Tensor, q: fx.Tensor, s: fx.Tensor, groups: fx.Int32):
        g = fx.block_idx.x * GT + fx.thread_idx.x
        bx, bq, bs = [fx.get_iter(fx.rocdl.make_buffer_tensor(t)) for t in (x, q, s)]
        if g < groups:
            vals = []
            for j in range_constexpr(4):
                chunk = _g_ld(bx, g * QBLOCK + 8 * j, 8, fx.BFloat16)
                vals.extend(chunk[i].to(fx.Float32) for i in range(8))
            amax = fx.Float32(0.0)
            for i in range_constexpr(QBLOCK):
                amax = amax.maximumf(abs(vals[i]))
            sexp = _scale_exp(amax)
            inv = _pow2(127 - sexp)
            words = []
            for wi in range_constexpr(4):
                word = fx.Int32(0)
                for bi in range_constexpr(8):
                    word = word | (_code(vals[wi * 8 + bi], inv) << (4 * bi))
                words.append(word)
            _g_st(bq, g * 4, _vec(words, fx.Int32), 4, fx.Int32)
            _g_st(bs, g, _vec([(sexp + 127).to(fx.Uint8)], fx.Uint8), 1, fx.Uint8)

    @flyc.jit
    def launch(
        x: fx.Tensor,
        q: fx.Tensor,
        s: fx.Tensor,
        groups: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        mxfp4_moe_quant(x, q, s, groups).launch(
            grid=(grid,), block=(GT,), stream=stream
        )

    return launch


# ---------------------------------------------------------------------- gemm


def _act_quant_words(g0, g1, u0, u1):
    """MXFP4 codes of silu_and_mul over one row of a 32-column group spread
    over the 16 lanes of a half wave: lane j holds gate/up columns j (g0, u0)
    and 16 + j (g1, u1). Returns the scale exponent and, at lanes 0 and 8 of
    the half, code words (lane 8q holds words q and 2 + q of the group)."""
    h0, h1 = _silu_mul(g0, u0), _silu_mul(g1, u1)
    amax = abs(h0).maximumf(abs(h1))
    for off in (1, 2, 4, 8):
        amax = amax.maximumf(amax.shuffle_xor(off, 32))
    sexp = _scale_exp(amax)
    inv = _pow2(127 - sexp)
    words = []
    for hv in (h0, h1):
        c = _code(hv, inv)
        c = c | (c.shuffle_xor(1, 32) << 4)
        c = c | (c.shuffle_xor(2, 32) << 8)
        words.append(c | (c.shuffle_xor(4, 32) << 16))
    return sexp, words


def _down_groups(N: int) -> int:
    nwg = N // (NW * WAVE_N)
    return next(g for g in (4, 2, 1) if nwg % g == 0)


@functools.cache
def compile_gemm(*, N: int, K: int, top_k: int, GATE_UP: bool, WF: bool):
    """Grouped W4A4 GEMM over the BM-row blocks of moe_align_block_size of
    topk_ids [tokens, top_k], A [rows, K] and W [E, N, K] in MXFP4, rows =
    tokens * top_k: row sid takes expert e of its block.

    Grid (blocks * N / (NTL * 256),), four wave32s. A workgroup owns one block
    and NTL tiles of 256 columns; wave w owns 32 rows x 64 columns of a tile as
    2 x 4 WMMA tiles.

    GATE_UP (N = 2I, A row sid // top_k): wave w's tiles are gate columns
    j..j+32 and the matching up columns, and the epilogue writes the MXFP4
    codes (out, [rows, I/8] words) and scales (out_s, [rows, I/32]) of
    silu_and_mul of the bf16-rounded outputs.

    Down (A row sid): out[sid] = bf16(A[sid] @ W[e].T * topk_w[sid]). A
    workgroup covers the N / CG columns of column group g (workgroup g *
    blocks + block) and, once its rows are written, adds one to each of its
    tokens' arrival counters for g (out_s, [CG, tokens] zeroed int32); the
    workgroup that brings a token to top_k sums the token's top_k rows of out
    over the group's columns into fin as moe_sum does: fp32 from zero in slot
    order, rounded to bf16 once. The workgroups run group-major, so the slot
    rows written but not yet summed are those of one group.

    WF: wref [E, N] (uint8) holds each W column's reference exponent R (its
    largest block exponent - 6, at least 1; the others at least R - 5). A
    block's W operand is code * 2^(sw - R) in E4M3 (exact), so the block sum
    needs only the A factor and the accumulator holds the column's sums in
    units of 2^(R - 127), restored once at the end: the same fp32 operations
    on values scaled by a power of two, so the same results.

    gate_up rotates K: expert e's workgroups take the 128-element K chunks
    starting at chunk (e * GATE_UP_ROT) % (K / 128), wrapping around. Only the
    order of the fp32 additions changes.

    Chaining (gate_up with WF): rows whose four block exponents in a chunk
    span at most 9 (largest at least 7) are staged as code * 2^(6 - (max -
    e)) in E4M3 (exact) with one factor 2^(max - 133). When all rows of the
    chunk are and they span at most 9 together with the wave's W columns,
    the chunk's WMMAs chain into one exact sum per element (below 2^24
    units), added by one FMA; otherwise each block is added as without it.
    """
    FUSE_ACT, MUL_W, CH = GATE_UP, not GATE_UP, GATE_UP and WF
    A_DIV, TOPK = (top_k, 0) if GATE_UP else (1, top_k)
    CG = 1 if GATE_UP else _down_groups(N)
    ROT = GATE_UP_ROT if GATE_UP else 0
    KB = K // QBLOCK
    KW = K // 8
    TR = NW * WAVE_N
    NWG = N // TR
    NTL = NWG // CG if TOPK else 1
    # Fused sum: columns per group, and per thread and pass.
    CN = N // CG
    VS = next((v for v in (8, 4, 2, 1) if CN % (THREADS * v) == 0), 0)
    NKC = K // 128
    NI = TR * 4 // THREADS
    INTER = N // 2
    # LDS row pitches in int32: W keeps its codes (72-byte rows), A holds the
    # E4M3 operands its four waves share (144-byte rows); both keep the
    # fragment reads free of bank conflicts.
    RW, RA = 18, 36
    assert N % TR == 0 and K % 128 == 0 and THREADS == 4 * BM
    assert not TOPK or VS > 0

    @fx.struct
    class Storage:
        fa: fx.Array[fx.Float32, 4 * BM]
        wbuf: fx.Array[fx.Int32, TR * RW]
        abuf: fx.Array[fx.Int32, BM * RA]
        flag: fx.Array[fx.Int32, BM]
        aspan: fx.Array[fx.Int32, NW]

    @flyc.kernel
    def mxfp4_moe_gemm(
        aq: fx.Tensor,
        ascale: fx.Tensor,
        wq: fx.Tensor,
        wscale: fx.Tensor,
        sorted_ids: fx.Tensor,
        expert_ids: fx.Tensor,
        num_post: fx.Tensor,
        out: fx.Tensor,
        out_s: fx.Tensor,
        topk_w: fx.Tensor,
        fin: fx.Tensor,
        wref: fx.Tensor,
        numel: fx.Int32,
        blocks: fx.Int32,
    ):
        tid = fx.thread_idx.x
        lane, wave = tid % 32, tid // 32
        l16, h = lane % 16, lane // 16
        if const_expr(TOPK > 0):
            mb, grp = fx.block_idx.x % blocks, fx.block_idx.x // blocks
            nwg0 = grp * NTL
        else:
            mb, nwg0 = fx.block_idx.x // NWG, fx.block_idx.x % NWG
        ba, bas, bw, bws, bsid, beid, bnp, bout, bouts, btw, bfin, bref = [
            fx.get_iter(fx.rocdl.make_buffer_tensor(t))
            for t in (
                aq, ascale, wq, wscale, sorted_ids, expert_ids, num_post, out,
                out_s, topk_w, fin, wref,
            )
        ]  # fmt: skip
        npost = _g_ld(bnp, 0, 1, fx.Int32)[0]
        if mb * BM < npost:
            e = _g_ld(beid, mb, 1, fx.Int32)[0]
            sid = [
                _g_ld(bsid, mb * BM + mt * 16 + l16, 1, fx.Int32)[0] for mt in range(2)
            ]
            if const_expr(MUL_W):
                # Router weight of row mt * 16 + l16 (padding rows read entry 0).
                rw = [
                    _g_ld(btw, (s_ < numel).select(s_, fx.Int32(0)), 1, fx.Float32)[0]
                    for s_ in sid
                ]
            storage = fx.SharedAllocator().allocate(Storage).peek()
            pfa, pw, pa = storage.fa.ptr, storage.wbuf.ptr, storage.abuf.ptr
            # Loader: piece p4 of A row ra and of W tile rows (i * THREADS +
            # tid) // 4.
            p4, ra = tid % 4, tid // 4
            s_t = _g_ld(bsid, mb * BM + ra, 1, fx.Int32)[0]
            arow_t = (s_t < numel).select(s_t // A_DIV, fx.Int32(0))
            # Column tile nwg's columns are nwg * STEP + a fixed offset.
            STEP = TR // 2 if FUSE_ACT else TR
            if const_expr(FUSE_ACT):
                j00 = wave * (WAVE_N // 2)
                col0 = [j00, j00 + 16, INTER + j00, INTER + j00 + 16]
            else:
                col0 = [wave * WAVE_N + nt * 16 for nt in range(4)]
            # The loader's W rows (in the tile, and their column offsets).
            lrow = []
            for i in range_constexpr(NI):
                r = (i * THREADS + tid) // 4
                col = r
                if const_expr(FUSE_ACT):
                    w_, nt_ = r // WAVE_N, (r % WAVE_N) // 16
                    col = (
                        w_ * (WAVE_N // 2)
                        + (nt_ % 2) * 16
                        + (nt_ // 2) * INTER
                        + r % 16
                    )
                lrow.append((r, col))

            def gload(kc, nwg):
                """Chunk kc of tile nwg: W pieces, the A piece, A scale byte
                p4 of the chunk (all four with chaining), then the lane's W
                scale words [nt]."""
                wbase = e * N + nwg * STEP
                if const_expr(ROT):
                    kc = (kc + e * ROT) % NKC
                words = []
                for i in range_constexpr(NI):
                    off = (wbase + lrow[i][1]) * KW + kc * 16 + p4 * 4
                    v = _g_ld(bw, off, 4, fx.Int32)
                    words.extend(v[j] for j in range(4))
                v = _g_ld(ba, arow_t * KW + kc * 16 + p4 * 4, 4, fx.Int32)
                words.extend(v[j] for j in range(4))
                if const_expr(CH):
                    sa = _g_ld(bas, arow_t * KB + kc * 4, 4, fx.Uint8)
                    sa4 = fx.Int32(0)
                    for j in range_constexpr(4):
                        sa4 = sa4 | ((sa[j].to(fx.Int32) & 0xFF) << (8 * j))
                    words.append(sa4)
                else:
                    sa = _g_ld(bas, arow_t * KB + kc * 4 + p4, 1, fx.Uint8)[0]
                    words.append(sa.to(fx.Int32) & 0xFF)
                for nt in range_constexpr(4):
                    row = wbase + col0[nt] + l16
                    sw = _g_ld(bws, row * (KB // 4) + kc, 1, fx.Int32)[0]
                    words.append(sw)
                return words

            def lds_put(words):
                for i in range_constexpr(NI):
                    base = lrow[i][0] * RW + p4 * 4
                    for q in range_constexpr(2):
                        pair = words[i * 4 + 2 * q : i * 4 + 2 * q + 2]
                        _lds_st(pw, base + 2 * q, _vec(pair, fx.Int32), 2, fx.Int32)
                enc = []
                if const_expr(CH):
                    # Row ra's chunk exponents; a row whose blocks span at
                    # most 9 (largest mx >= 7) is staged folded: code *
                    # 2^(6 - (mx - e_b)) in E4M3 (exact), factor 2^(mx - 133)
                    # for all four blocks.
                    sa4 = fx.Int32(words[NI * 4 + 4])
                    bj = [(sa4 >> (8 * j)) & 0xFF for j in range(4)]
                    mx = fx.max(fx.max(bj[0], bj[1]), fx.max(bj[2], bj[3]))
                    mn = fx.min(fx.min(bj[0], bj[1]), fx.min(bj[2], bj[3]))
                    eb = (sa4 >> (p4 * 8)) & 0xFF
                    span = (mx >= 7).select(mx - mn, fx.Int32(99))
                    ok = span <= 9
                    d, fa_ = _a_block(eb)
                    d = ok.select(11 - mx + eb, d)
                    fa_ = ok.select(_pow2(mx - 6), fa_)
                    # The largest row span this wave staged (rows 8w..8w+7).
                    for off in (4, 8, 16):
                        span = fx.max(span, span.shuffle_xor(off, 32))
                    if lane == 0:
                        _lds_st(
                            storage.aspan.ptr, wave, _vec([span], fx.Int32), 1, fx.Int32
                        )
                else:
                    d, fa_ = _a_block(fx.Int32(words[NI * 4 + 4]))
                t_lo = (d * 0x08080808 + _TM5_LO) & -256
                t_hi = d * 0x08080808 + _TM5_HI
                for j in range_constexpr(4):
                    f = _frag_wf(words[NI * 4 + j], t_lo, t_hi).bitcast(fx.Int32)
                    enc.extend([f[0], f[1]])
                for q in range_constexpr(2):
                    quad = _vec(enc[4 * q : 4 * q + 4], fx.Int32)
                    _lds_st(pa, ra * RA + p4 * 8 + 4 * q, quad, 4, fx.Int32)
                # Block p4's A factor of row ra, laid out [block][row].
                _lds_st(pfa, p4 * BM + ra, _vec([fa_]), 1, fx.Float32)

            def ntile(nwg, sw0):
                """The block's 256 output columns of column tile nwg, whose
                chunk 0 is staged (W scale words sw0); stages the next
                tile's chunk 0 (the same tile's for the last) and returns its
                W scale words."""
                cols = [nwg * STEP + c for c in col0]
                wrow = [e * N + c + l16 for c in cols]
                rb, rb5 = [], []
                if const_expr(WF):
                    rb = [
                        _g_ld(bref, r_, 1, fx.Uint8)[0].to(fx.Int32) & 0xFF
                        for r_ in wrow
                    ]
                    # R - 5 in every byte, to take from the W scale words.
                    rb5 = [(r_ - 5) * 0x01010101 for r_ in rb]
                if const_expr(FUSE_ACT):
                    j0 = cols[0]
                nwg_next = fx.min(nwg + 1, nwg0 + (NTL - 1))

                def compute(accv, sw, kb):
                    """Block kb of the staged chunk. WF: sw holds 8 * (block
                    exponent - R + 5) in byte kb."""
                    zero = fx.Vector.filled(8, 0.0, fx.Float32)
                    af = []
                    for mt in range_constexpr(2):
                        q = _lds_ld(
                            pa, (mt * 16 + l16) * RA + kb * 8 + 4 * h, 4, fx.Int32
                        )
                        af.append(
                            [
                                _vec([q[2 * p], q[2 * p + 1]], fx.Int32).bitcast(
                                    fx.Float8E4M3FN
                                )
                                for p in range(2)
                            ]
                        )
                    bf, fw = [], []
                    for nt in range_constexpr(4):
                        off = (wave * WAVE_N + nt * 16 + l16) * RW + kb * 4 + 2 * h
                        v = _lds_ld(pw, off, 2, fx.Int32)
                        if const_expr(WF):
                            # 8 * (block exponent - R + 5) in every byte.
                            d8 = fx.Int32(
                                fx.rocdl.perm_b32(
                                    sw[nt], sw[nt], fx.Int32(kb * 0x01010101)
                                )
                            )
                            t_lo = (d8 + _TM5_LO) & -256
                            t_hi = d8 + _TM5_HI
                            bf.append([_frag_wf(v[j], t_lo, t_hi) for j in range(2)])
                        else:
                            ew = (sw[nt] >> (8 * kb)) & 0xFF
                            bf.append([_frag(v[0]), _frag(v[1])])
                            fw.append(_pow2(ew + 6))
                    tiles = []
                    for mt in range_constexpr(2):
                        base = kb * BM + mt * 16 + 8 * h
                        lo = _lds_ld(pfa, base, 4, fx.Float32)
                        hi = _lds_ld(pfa, base + 4, 4, fx.Float32)
                        fa = [lo[i] for i in range(4)] + [hi[i] for i in range(4)]
                        for nt in range_constexpr(4):
                            blk = _wmma(af[mt][0], bf[nt][0], zero)
                            blk = _wmma(af[mt][1], bf[nt][1], blk)
                            t8 = (mt * 4 + nt) * 8
                            if const_expr(WF):
                                tiles.extend(
                                    fx.fma(blk[i], fa[i], accv[t8 + i])
                                    for i in range(8)
                                )
                            else:
                                tiles.extend(
                                    fx.fma(blk[i], fa[i] * fw[nt], accv[t8 + i])
                                    for i in range(8)
                                )
                    return _vec(tiles)

                def chunk_chained(accv, sw):
                    """The staged chunk with every row folded: each tile's
                    eight WMMAs accumulate in one chain (exact: blocks and
                    columns span at most 9 exponents), then one FMA by the
                    row factor."""
                    zero = fx.Vector.filled(8, 0.0, fx.Float32)
                    af = []
                    for kb in range_constexpr(4):
                        afk = []
                        for mt in range_constexpr(2):
                            q = _lds_ld(
                                pa, (mt * 16 + l16) * RA + kb * 8 + 4 * h, 4, fx.Int32
                            )
                            afk.append(
                                [
                                    _vec([q[2 * p], q[2 * p + 1]], fx.Int32).bitcast(
                                        fx.Float8E4M3FN
                                    )
                                    for p in range(2)
                                ]
                            )
                        af.append(afk)
                    fr = []
                    for mt in range_constexpr(2):
                        lo = _lds_ld(pfa, mt * 16 + 8 * h, 4, fx.Float32)
                        hi = _lds_ld(pfa, mt * 16 + 8 * h + 4, 4, fx.Float32)
                        fr.append([lo[i] for i in range(4)] + [hi[i] for i in range(4)])
                    out = [None] * 64
                    for nt in range_constexpr(4):
                        bfs = []
                        for kb in range_constexpr(4):
                            off = (wave * WAVE_N + nt * 16 + l16) * RW + kb * 4 + 2 * h
                            v = _lds_ld(pw, off, 2, fx.Int32)
                            d8 = fx.Int32(
                                fx.rocdl.perm_b32(
                                    sw[nt], sw[nt], fx.Int32(kb * 0x01010101)
                                )
                            )
                            t_lo = (d8 + _TM5_LO) & -256
                            t_hi = d8 + _TM5_HI
                            bfs.append([_frag_wf(v[j], t_lo, t_hi) for j in range(2)])
                        for mt in range_constexpr(2):
                            c = zero
                            for kb in range_constexpr(4):
                                c = _wmma(af[kb][mt][0], bfs[kb][0], c)
                                c = _wmma(af[kb][mt][1], bfs[kb][1], c)
                            t8 = (mt * 4 + nt) * 8
                            for i in range_constexpr(8):
                                out[t8 + i] = fx.fma(c[i], fr[mt][i], accv[t8 + i])
                    return _vec(out)

                accv = fx.Vector.filled(64, 0.0, fx.Float32)
                for kc, state in range(0, NKC, 1, init=[accv, *sw0]):  # ty: ignore[no-matching-overload, not-iterable]
                    kc = fx.Int32(kc)
                    accv = fx.Vector(state[0])
                    sw = [fx.Int32(v) for v in state[1:]]
                    last = kc == NKC - 1
                    nxt = gload(
                        last.select(fx.Int32(0), kc + 1), last.select(nwg_next, nwg)
                    )
                    if const_expr(CH):
                        # Chain the chunk when its rows (staged span) plus
                        # this wave's columns span at most 9 exponents.
                        wsp = fx.Int32(0)
                        for w_ in sw:
                            bw_ = [(w_ >> (8 * j)) & 0xFF for j in range(4)]
                            hi_ = fx.max(fx.max(bw_[0], bw_[1]), fx.max(bw_[2], bw_[3]))
                            lo_ = fx.min(fx.min(bw_[0], bw_[1]), fx.min(bw_[2], bw_[3]))
                            wsp = fx.max(wsp, hi_ - lo_)
                        for off in (1, 2, 4, 8):
                            wsp = fx.max(wsp, wsp.shuffle_xor(off, 32))
                        asp = _lds_ld(storage.aspan.ptr, fx.Int32(0), 4, fx.Int32)
                        asp = fx.max(fx.max(asp[0], asp[1]), fx.max(asp[2], asp[3]))
                    if const_expr(WF):
                        sw = [(w_ - r_) << 3 for w_, r_ in zip(sw, rb5)]
                    if const_expr(CH):
                        if asp + wsp <= 9:
                            accv = chunk_chained(accv, sw)
                        else:
                            for kb in range_constexpr(4):
                                accv = compute(accv, sw, kb)
                    else:
                        for kb in range_constexpr(4):
                            accv = compute(accv, sw, kb)
                    _lds_barrier()
                    lds_put(nxt)
                    _lds_barrier()
                    result = yield [accv, *nxt[-4:]]
                accv = fx.Vector(result[0])
                if const_expr(WF):
                    # From units of 2^(R - 127) to values (exact).
                    pr = [_pow2(r_) for r_ in rb]
                    accv = _vec(
                        [
                            accv[t * 8 + i] * pr[t % 4]
                            for t in range(8)
                            for i in range(8)
                        ]
                    )

                for mt in range_constexpr(2):
                    for i in range_constexpr(8):
                        s = fx.Int32(gpu.shuffle_idx(sid[mt], 8 * h + i, 32))
                        vals = [accv[(mt * 4 + nt) * 8 + i] for nt in range(4)]
                        if const_expr(FUSE_ACT):
                            g0, g1, u0, u1 = [_round_bf16(v) for v in vals]
                            sexp, words = _act_quant_words(g0, g1, u0, u1)
                            if (s < numel) & (l16 % 8 == 0):
                                base = s * (INTER // 8) + j0 // 8 + l16 // 8
                                _g_st(
                                    bout,
                                    base,
                                    _vec([words[0]], fx.Int32),
                                    1,
                                    fx.Int32,
                                )
                                _g_st(
                                    bout,
                                    base + 2,
                                    _vec([words[1]], fx.Int32),
                                    1,
                                    fx.Int32,
                                )
                                if l16 == 0:
                                    _g_st(
                                        bouts,
                                        s * (INTER // QBLOCK) + j0 // QBLOCK,
                                        _vec([(sexp + 127).to(fx.Uint8)], fx.Uint8),
                                        1,
                                        fx.Uint8,
                                    )
                        else:
                            w = fx.Float32(gpu.shuffle_idx(rw[mt], 8 * h + i, 32))
                            if s < numel:
                                for nt in range_constexpr(4):
                                    v = vals[nt] * w
                                    _g_st(
                                        bout,
                                        s * N + cols[nt] + l16,
                                        _vec([v.to(fx.BFloat16)], fx.BFloat16),
                                        1,
                                        fx.BFloat16,
                                    )
                return [fx.Int32(v) for v in result[1:]]

            cur = gload(fx.Int32(0), nwg0)
            lds_put(cur)
            _lds_barrier()
            if const_expr(NTL == 1):
                ntile(nwg0, cur[-4:])
            else:
                for ntl, tstate in range(0, NTL, 1, init=cur[-4:]):  # ty: ignore[no-matching-overload, not-iterable]
                    sw_next = ntile(nwg0 + fx.Int32(ntl), [fx.Int32(v) for v in tstate])
                    tres = yield sw_next  # noqa: F841

            if const_expr(TOPK > 0):
                agent = fx.rocdl.SyncScope.Agent
                fx.memory_fence(syncscope=agent, ordering=fx.AtomicOrdering.Release)
                gpu.barrier()
                pflag = storage.flag.ptr
                if tid < BM:
                    srow = _g_ld(bsid, mb * BM + tid, 1, fx.Int32)[0]
                    tok = fx.Int32(-1)
                    if srow < numel:
                        t = srow // TOPK
                        ctr = grp * (numel // TOPK) + t
                        ptr = fx.inttoptr(
                            fx.PointerType.get(
                                fx.Int32.ir_type, fx.AddressSpace.Global, 4
                            ),
                            fx.ptrtoint(fx.get_iter(out_s)) + fx.Int64(ctr) * 4,
                        )
                        old = fx.atomic_add(
                            ptr,
                            fx.Int32(1),
                            syncscope=agent,
                            ordering=fx.AtomicOrdering.AcqRel,
                        )
                        if old == TOPK - 1:
                            tok = t
                    _lds_st(pflag, tid, _vec([tok], fx.Int32), 1, fx.Int32)
                gpu.barrier()
                # Every thread acquires: a workgroup can span two L0 caches.
                fx.memory_fence(syncscope=agent, ordering=fx.AtomicOrdering.Acquire)
                for r in range(0, BM):
                    tok = _lds_ld(pflag, fx.Int32(r), 1, fx.Int32)[0]
                    if tok >= 0:
                        for c in range_constexpr(CN // (THREADS * VS)):
                            col = grp * CN + (c * THREADS + tid) * VS
                            acc = [fx.Float32(0.0)] * VS
                            for k in range_constexpr(TOPK):
                                v = _g_ld(
                                    bout, (tok * TOPK + k) * N + col, VS, fx.BFloat16
                                )
                                acc = [acc[j] + v[j].to(fx.Float32) for j in range(VS)]
                            _g_st(
                                bfin,
                                tok * N + col,
                                _vec([a.to(fx.BFloat16) for a in acc], fx.BFloat16),
                                VS,
                                fx.BFloat16,
                            )

    @flyc.jit
    def launch(
        aq: fx.Tensor,
        ascale: fx.Tensor,
        wq: fx.Tensor,
        wscale: fx.Tensor,
        sorted_ids: fx.Tensor,
        expert_ids: fx.Tensor,
        num_post: fx.Tensor,
        out: fx.Tensor,
        out_s: fx.Tensor,
        topk_w: fx.Tensor,
        fin: fx.Tensor,
        wref: fx.Tensor,
        numel: fx.Int32,
        blocks: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        mxfp4_moe_gemm(
            aq, ascale, wq, wscale, sorted_ids, expert_ids, num_post, out, out_s,
            topk_w, fin, wref, numel, blocks,
        ).launch(grid=(grid,), block=(THREADS,), stream=stream)  # fmt: skip

    return launch


# ---------------------------------------------------------------- host side


def supports_w_scales(*w_scales: torch.Tensor) -> bool:
    """Whether every E8M0 weight scale is at most MAX_W_SCALE. Syncs with the
    host: call it at weight load."""
    return all(int(s.max()) <= MAX_W_SCALE for s in w_scales)


def w_fold_ref(w_scale: torch.Tensor) -> torch.Tensor | None:
    """Per-column reference exponents [E, N] (uint8) of MXFP4 weight scales
    [E, N, K/32] for the folded W operand (each column's largest block
    exponent - 6, at least 1), or None when some column's block exponents
    span more than WF_SPAN (the kernels then scale each block). Syncs with
    the host: call it at weight load."""
    s = w_scale.to(torch.int32)
    ref = (s.amax(-1) - 6).clamp_(min=1)
    if not bool(((s.amin(-1) - ref) >= WF_SPAN - 16).all()):
        return None
    return ref.to(torch.uint8).contiguous()


def _workspace_layout(
    M: int, top_k: int, H: int, inter: int
) -> list[tuple[int, int, torch.dtype]]:
    """(byte offset, elements, dtype) of the flat scratch tensors of
    `mxfp4_moe` in its workspace: the bf16 slot rows, the MXFP4 codes (int32
    words of eight) and scales of the input and of the SiLU-and-mul output,
    and the arrival counters."""
    rows = M * top_k
    parts = [
        (rows * H, torch.bfloat16),
        (M * H // 8, torch.int32),
        (M * H // QBLOCK, torch.uint8),
        (rows * inter // 8, torch.int32),
        (rows * inter // QBLOCK, torch.uint8),
        (_down_groups(H) * M, torch.int32),
    ]
    layout, off = [], 0
    for n, dtype in parts:
        layout.append((off, n, dtype))
        off = round_up(off + n * dtype.itemsize, 256)
    return layout


def workspace_bytes(M: int, top_k: int, H: int, inter: int) -> int:
    """Bytes of workspace `mxfp4_moe` needs for M tokens."""
    off, n, dtype = _workspace_layout(M, top_k, H, inter)[-1]
    return off + n * dtype.itemsize


def mxfp4_moe(
    x: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    output: torch.Tensor,
    workspace: torch.Tensor,
    w13_ref: torch.Tensor | None,
    w2_ref: torch.Tensor | None,
) -> None:
    """The routed experts of a W4A4 MXFP4 MoE with SiLU-and-mul into
    output [M, H], as the OCP MX emulation computes them: MXFP4-quantized x,
    gate_up, silu_and_mul, MXFP4 quantization, down weighted by the router,
    moe_sum.

    Every top-k id must name one of the w13.size(0) experts. workspace: at
    least workspace_bytes(M, top_k, H, I) bytes, not overlapping output.
    w13_ref / w2_ref: w_fold_ref of the weight scales.
    """
    M, top_k = topk_ids.shape
    H, inter = x.size(1), w13.size(1) // 2
    ws = workspace.view(-1).view(torch.uint8)
    slots, aq, a_scale, hq, h_scale, counters = [
        ws[off : off + n * dtype.itemsize].view(dtype)
        for off, n, dtype in _workspace_layout(M, top_k, H, inter)
    ]
    sorted_ids, expert_ids, num_post = moe_align_block_size(topk_ids, BM, w13.size(0))
    blocks = expert_ids.numel()
    stream = torch.cuda.current_stream(x.device)
    w13, w13_scale, w2, w2_scale = [
        t.view(torch.int32).view(-1) for t in (w13, w13_scale, w2, w2_scale)
    ]
    # Stand-in for the kernel arguments a variant does not read.
    unused = num_post

    groups = M * (H // QBLOCK)
    _run_compiled(
        compile_quant(), x.view(-1), aq, a_scale, groups, cdiv(groups, 256), stream
    )
    gate_up = compile_gemm(
        N=2 * inter, K=H, top_k=top_k, GATE_UP=True, WF=w13_ref is not None
    )
    down = compile_gemm(N=H, K=inter, top_k=top_k, GATE_UP=False, WF=w2_ref is not None)
    _run_compiled(
        gate_up,
        aq, a_scale, w13, w13_scale, sorted_ids, expert_ids, num_post, hq, h_scale,
        unused.view(torch.float32), unused,
        unused.view(torch.uint8) if w13_ref is None else w13_ref.view(-1),
        M * top_k, blocks, blocks * (2 * inter // (NW * WAVE_N)), stream,
    )  # fmt: skip
    counters.zero_()
    _run_compiled(
        down,
        hq, h_scale, w2, w2_scale, sorted_ids, expert_ids, num_post, slots, counters,
        topk_weights.view(-1), output.view(-1),
        unused.view(torch.uint8) if w2_ref is None else w2_ref.view(-1),
        M * top_k, blocks, blocks * _down_groups(H), stream,
    )  # fmt: skip
