# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MLA's per-head `W_UK` and `W_UV` products on the FP8 `kv_b_proj`.

The stock path dequantizes `kv_b_proj` to BF16 once and runs both products
as cuBLAS BMMs, which at a few decode tokens stream 29 MB of BF16 weights per
layer (at the HBM floor). These kernels read the FP8 weights instead: each
E4M3 code widens exactly to F16 and the tensor cores multiply it with the
activation in F16 (exact for BF16 values in F16's normal range), summing each
16-row x 64-column weight tile in FP32 before its block scale. Only rounding
inside the sums differs from the stock path, which also rounds every weight
to BF16.

`W_UV` can also quantize its output with the stock DeepGEMM activation rule
(identical codes and scales for `o_proj`), since a CTA owns one 128-value
group of every token.
"""

from typing import Any

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32

from vllm.model_executor.utils import refill_derived
from vllm.models.glm_loop.nvidia.ops.cutedsl.host import stream
from vllm.models.glm_loop.nvidia.ops.cutedsl.primitives import (
    asm,
    float_bits,
    load_vector,
    load_words,
    mma,
)

from .gemv import _f16x4, _round_bf16, _store_bf16_if, _ue8m0_scale

TILE = 16
SEG = 64
MAX_TOKENS = 32


@asm(Uint32, pure=True)
def _bf16x2_to_f16x2(word):
    code = "{ .reg .b16 lo,hi; .reg .f32 a,b; mov.b32 {lo,hi},$1; "
    code += "cvt.f32.bf16 a,lo; cvt.f32.bf16 b,hi; cvt.rn.f16x2.f32 $0,b,a; }"
    return code, "=r,r", (word,)


@asm(Float32, pure=True)
def _load_f32(address):
    return "ld.global.nc.f32 $0,[$1];", "=f,l", (address,)


@asm()
def _store_fp8_if(pointer, value, when):
    code = "{ .reg .pred p; .reg .b16 h; .reg .b32 w; setp.ne.u32 p,$2,0; "
    code += "cvt.rn.satfinite.e4m3x2.f32 h,0f00000000,$1; cvt.u32.u16 w,h; "
    code += "@p st.global.u8 [$0],w; }"
    return code, "l,f,r", (pointer, value, Uint32(when))


@asm()
def _store_u8_if(pointer, value, when):
    code = "{ .reg .pred p; setp.ne.u32 p,$2,0; @p st.global.u8 [$0],$1; }"
    return code, "l,r,r", (pointer, value, Uint32(when))


class _Kernel:
    """`out[t, h, n] = sum_k x[t, h, k] w[h][n, k]` for 1 to 32 tokens, in
    8-token MMA column tiles.

    `w` is packed per (head, 16-row tile, 64-column segment) in MMA fragment
    order (32 bytes per lane) and `s` holds one FP32 scale per such tile.
    A CTA owns `warps * tiles` row tiles of one head and stages that head's
    tokens in shared memory as F16 (row `g` is token `g`; missing tokens
    are zero). With `mn` the CTA's 128 rows of every token are quantized
    instead: FP8 codes into `out` ([tokens, heads * n]) and packed UE8M0
    scales into `scales` (strides `(1, mn)`).
    """

    def __init__(self, heads, n, k, cols, warps, tiles, x_strides, out_strides,
                 mn=None):  # fmt: skip
        rows = TILE * warps * tiles
        assert n % rows == 0 and k % SEG == 0 and 1 <= cols <= MAX_TOKENS // 8
        assert mn is None or rows == 128
        self.heads, self.n, self.k = heads, n, k
        self.warps, self.tiles, self.mn = warps, tiles, mn
        self.x_strides, self.out_strides = x_strides, out_strides
        self.parts = n // rows
        self.segs = k // SEG
        self.cols = cols  # 8-token column tiles
        self.staged = 8 * self.cols
        # Words per staged token row, padded so the B loads hit 32 banks.
        self.row_words = k // 2 + 4

    @cute.jit
    def __call__(self, w: Int64, s: Int64, x: Int64, out: Int64, scales: Int64,
                 tokens: Int32, st: cuda.CUstream):  # fmt: skip
        self.kernel(w, s, x, out, scales, tokens).launch(
            grid=(self.heads * self.parts, 1, 1), block=(32 * self.warps, 1, 1),
            smem=(self.staged * self.row_words + self.warps * self.staged) * 4 + 64,
            stream=st, use_pdl=True,
        )  # fmt: skip

    @cute.kernel
    def kernel(self, w: Int64, s: Int64, x: Int64, out: Int64, scales: Int64,
               tokens: Int32):  # fmt: skip
        k, n, tiles, segs = self.k, self.n, self.tiles, self.segs
        cols, staged = self.cols, self.staged
        threads = 32 * self.warps
        rw = self.row_words
        allocator = cutlass.memory.SmemAllocator()
        xs = allocator.allocate_array(Uint32, staged * rw, byte_alignment=16)
        amax_s = allocator.allocate_array(Float32, self.warps * staged)
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        cta, _, _ = cute.arch.block_idx()
        head = cta // self.parts
        part = cta % self.parts
        tile0 = part * self.warps * tiles + warp * tiles
        g, q = lane // 4, lane % 4

        words = cute.make_rmem_tensor(cute.make_layout((tiles, segs, 8)), Uint32)
        scale = cute.make_rmem_tensor(cute.make_layout((tiles, segs)), Float32)
        for i in cutlass.range_constexpr(tiles):
            for j in cutlass.range_constexpr(segs):
                block = (Int64(head) * (n // TILE) + tile0 + i) * segs + j
                base = w + (block * 32 + lane) * 32
                for v in cutlass.range_constexpr(2):
                    got = load_vector(base + v * 16, cache="weight")
                    for e in cutlass.range_constexpr(4):
                        words[i, j, 4 * v + e] = got[e]
                scale[i, j] = _load_f32(s + block * 4)

        cute.arch.griddepcontrol_wait()
        x_token, x_head = self.x_strides
        chunks = k // 8
        for c0 in cutlass.range_constexpr(0, staged * chunks, threads):
            c = tid + c0
            if c < staged * chunks:
                t, kc = c // chunks, c % chunks
                source = cutlass.min(t, tokens - 1)
                got = load_words(
                    x + (Int64(source) * x_token + head * x_head + kc * 8) * 2,
                    count=4,
                    mutable=True,
                )
                keep = Uint32(0) - Uint32(t < tokens)
                for e in cutlass.range_constexpr(4):
                    word = _bf16x2_to_f16x2(got[e]) & keep
                    cute.arch.store((xs + t * rw + kc * 4 + e).llvm_ptr, word)
        cute.arch.barrier()
        cute.arch.griddepcontrol_launch_dependents()

        acc = cute.make_rmem_tensor(cute.make_layout((tiles, cols, 4)), Float32)
        for i in cutlass.range_constexpr(tiles):
            for ct in cutlass.range_constexpr(cols):
                total = [Float32(0.0)] * 4
                for j in cutlass.range_constexpr(segs):
                    d = (Float32(0.0),) * 4
                    for m in cutlass.range_constexpr(4):
                        column = j * SEG + m * 16 + 2 * q
                        row_base = xs + (8 * ct + g) * rw
                        b = tuple(
                            cute.arch.load(
                                (row_base + (column + 8 * h) // 2).llvm_ptr, Uint32
                            )
                            for h in range(2)
                        )
                        a = (
                            *_f16x4(words[i, j, 2 * m]),
                            *_f16x4(words[i, j, 2 * m + 1]),
                        )
                        d = mma(a, b, d)
                    total = [total[e] + d[e] * scale[i, j] for e in range(4)]
                for e in cutlass.range_constexpr(4):
                    acc[i, ct, e] = total[e]

        out_token, out_head = self.out_strides
        if cutlass.const_expr(self.mn is None):
            for i in cutlass.range_constexpr(tiles):
                for ct in cutlass.range_constexpr(cols):
                    for e in cutlass.range_constexpr(4):
                        t = 8 * ct + 2 * q + e % 2
                        row = (tile0 + i) * TILE + g + 8 * (e // 2)
                        element = Int64(t) * out_token + head * out_head + row
                        _store_bf16_if(out + element * 2, acc[i, ct, e], t < tokens)
        else:
            # Stock quantization reads the BF16-rounded output.
            for i in cutlass.range_constexpr(tiles):
                for ct in cutlass.range_constexpr(cols):
                    for e in cutlass.range_constexpr(4):
                        acc[i, ct, e] = _round_bf16(acc[i, ct, e])
            for ct in cutlass.range_constexpr(cols):
                for c in cutlass.range_constexpr(2):
                    peak = Float32(0.0)
                    for i in cutlass.range_constexpr(tiles):
                        for h in cutlass.range_constexpr(2):
                            value = acc[i, ct, 2 * h + c]
                            peak = cute.arch.fmax(peak, cute.arch.fmax(value, -value))
                    for shift in cutlass.range_constexpr(2, 5):
                        peak = cute.arch.fmax(
                            peak, cute.arch.shuffle_sync_bfly(peak, offset=1 << shift)
                        )
                    if g == 0:
                        cute.arch.store(
                            (amax_s + warp * staged + 8 * ct + 2 * q + c).llvm_ptr,
                            peak,
                        )
            cute.arch.barrier()
            group = head * (n // 128) + part
            for ct in cutlass.range_constexpr(cols):
                for c in cutlass.range_constexpr(2):
                    t = 8 * ct + 2 * q + c
                    peak = Float32(0.0)
                    for v in cutlass.range_constexpr(self.warps):
                        peak = cute.arch.fmax(
                            peak,
                            cute.arch.load((amax_s + v * staged + t).llvm_ptr, Float32),
                        )
                    group_scale, inverse = _ue8m0_scale(peak)
                    live = t < tokens
                    for i in cutlass.range_constexpr(tiles):
                        for h in cutlass.range_constexpr(2):
                            row = (tile0 + i) * TILE + g + 8 * h
                            pointer = out + Int64(t) * out_token + head * out_head + row
                            value = acc[i, ct, 2 * h + c] * inverse
                            _store_fp8_if(pointer, value, live)
                    exponent = Uint32(float_bits(group_scale)) >> Uint32(23)
                    word = Int64(t) + Int64(group // 4) * self.mn
                    _store_u8_if(
                        scales + word * 4 + group % 4,
                        exponent,
                        Uint32(live) & Uint32(tid < 4),
                    )


def _pack(w: torch.Tensor) -> torch.Tensor:
    """FP8 `[heads, n, k]` in the kernel's fragment order: per (head, 16-row
    tile, 64-column segment) 32 lanes of 32 bytes. Lane (g, q) holds, per 16
    columns `m`, rows g and g + 8 at columns 2q, 2q + 1, 2q + 8, 2q + 9 in
    the order of `mma`'s A registers."""
    heads, n, k = w.shape
    lane = torch.arange(32, device=w.device)
    byte = torch.arange(32, device=w.device)
    g, q = (lane // 4)[:, None], (lane % 4)[:, None]
    m, e = byte // 8, byte % 8
    row = g + 8 * ((e // 2) % 2)
    column = 16 * m + 2 * q + e % 2 + 8 * (e // 4)
    tiles = w.view(torch.uint8).view(heads, n // TILE, TILE, k // SEG, SEG)
    return tiles.permute(0, 1, 3, 2, 4)[:, :, :, row, column].contiguous()


class HeadWeights:
    """`W_UK` (`[heads, rank, nope]`) and `W_UV` (`[heads, v, rank]`)
    as packed FP8 with per-tile scales, from `kv_b_proj`'s FP8 weight
    `[heads * (nope + v), rank]` and FP32 128 x 128 block scales."""

    def __init__(self, weight: torch.Tensor, block_scale: torch.Tensor,
                 heads: int, nope: int, v: int):  # fmt: skip
        rank = weight.shape[1]
        assert weight.shape[0] == heads * (nope + v)
        assert nope % SEG == 0 and v % SEG == 0 and rank % 128 == 0
        per_head = weight.view(heads, nope + v, rank)
        self.uk = _pack(per_head[:, :nope].transpose(1, 2))
        self.uv = _pack(per_head[:, nope:])
        device = weight.device
        h = torch.arange(heads, device=device)[:, None, None]
        # The tiles and segments never straddle a 128-block (nope + v and
        # nope are multiples of 64).
        tile = torch.arange(rank // TILE, device=device)[None, :, None]
        seg = torch.arange(nope // SEG, device=device)[None, None, :]
        self.uk_scale = block_scale[
            (h * (nope + v) + seg * SEG) // 128, tile * TILE // 128
        ].contiguous()
        tile = torch.arange(v // TILE, device=device)[None, :, None]
        seg = torch.arange(rank // SEG, device=device)[None, None, :]
        self.uv_scale = block_scale[
            (h * (nope + v) + nope + tile * TILE) // 128, seg * SEG // 128
        ].contiguous()
        self.heads, self.nope, self.v, self.rank = heads, nope, v, rank

    def refill(self, new: "HeadWeights") -> None:
        """Take `new`'s values into this object's tensors, whose addresses
        captured graphs read (a weight update)."""
        for name in ("uk", "uv", "uk_scale", "uv_scale"):
            refill_derived(self, name, getattr(new, name))


# (warps, tiles per warp) by (n, k): W_UK 512 x 192 and W_UV 256 x 512.
_SHAPES = {(512, 192): (8, 1), (256, 512): (8, 1)}
_compiled: dict[tuple, Any] = {}


def _launch(heads, n, k, w, s, x, out, scales, mn):
    tokens = x.shape[0]
    warps, tiles = _SHAPES.get((n, k), (8, 1))
    cols = -(-tokens // 8)
    key = (heads, n, k, cols, x.stride()[:2], out.stride()[:2], mn)
    args = (
        Int64(w.data_ptr()), Int64(s.data_ptr()), Int64(x.data_ptr()),
        Int64(out.data_ptr()), Int64(scales.data_ptr() if scales is not None else 0),
        Int32(tokens), stream(x.device),
    )  # fmt: skip
    compiled = _compiled.get(key)
    if compiled is None:
        kernel = _Kernel(heads, n, k, cols, warps, tiles, x.stride()[:2],
                         out.stride()[:2], mn)  # fmt: skip
        compiled = _compiled[key] = cute.compile(kernel, *args)
    compiled(*args)


def supported(x: torch.Tensor) -> bool:
    """For `x` `[tokens, heads, k]`; at one token of 16 heads the BF16
    head GEMV is faster."""
    tokens, heads = x.shape[:2]
    return 1 <= tokens <= MAX_TOKENS and tokens * heads >= 32 and x.stride(-1) == 1


def uk(weights: HeadWeights, q_nope: torch.Tensor, out: torch.Tensor) -> None:
    """`out[t, h] = q_nope[t, h] @ W_UK_T[h]` (BF16 `[tokens, heads, *]`
    views with unit last strides)."""
    w = weights
    _launch(w.heads, w.rank, w.nope, w.uk, w.uk_scale, q_nope, out, None, None)


def uv(weights: HeadWeights, x: torch.Tensor, out: torch.Tensor) -> None:
    """`out[t, h] = x[t, h] @ W_UV[h]` into BF16 `out` `[tokens, heads, v]`."""
    w = weights
    _launch(w.heads, w.v, w.rank, w.uv, w.uv_scale, x, out, None, None)


def uv_quant(
    weights: HeadWeights, x: torch.Tensor, rows: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """`x[t, h] @ W_UV[h]` flattened to `[rows, heads * v]` and quantized
    as the stock DeepGEMM linear would: FP8 codes and packed UE8M0 scales
    `[rows, heads * v / 512]` at strides `(1, mn)`. Rows past `x`'s are
    left unwritten."""
    w = weights
    hidden = w.heads * w.v
    codes = torch.empty(rows, hidden, dtype=torch.float8_e4m3fn, device=x.device)
    mn = (rows + 3) // 4 * 4
    scales = torch.empty(hidden // 512 * mn, dtype=torch.int32, device=x.device)
    scales = scales.as_strided((rows, hidden // 512), (1, mn))
    view = codes.view(rows, w.heads, w.v)
    _launch(w.heads, w.v, w.rank, w.uv, w.uv_scale, x, view, scales, mn)
    return codes, scales


# ------------------------------------------------- BF16 W_UV into o_proj's operand
UV_MAX_TOKENS = 32
# Rows of the low-latency GEMM's operand (`uv_mx`): that GEMM's (`ll_mxfp8`).
UV_MX_MAX_TOKENS = 128
# Rows of the DeepGEMM operand variant (`uv_dg`), where `o_proj` runs DeepGEMM.
UV_DG_MAX_TOKENS = 128


class _UvMxKernel:
    """`out[t, h, n] = sum_k x[t, h, k] W_UV[h][k, n]` on the BF16 `W_UV` the
    stock step multiplies, with its `torch.bmm`'s bits (one FP32 accumulator
    per output, `mma.sync` m16n8k16 BF16 over k in ascending steps of 16),
    rounded to BF16 and quantized as `o_proj` takes its input: the stock
    per-128 UE8M0 rule (`_ue8m0_scale`, as `ll_mxfp8._ActQuantKernel`), E4M3
    codes `[rows, heads * n]` and every 32-block's scale in the low-latency
    MXFP8 GEMM's F8_128x4 layout, or (`deepgemm`) every 128-group's in
    DeepGEMM's packed words `[rows, groups / 4]` at strides `(1, mn)` (as
    `uv_quant` and `per_token_group_quant_fp8_packed_for_deepgemm` write them).
    Rows `[tokens, rows)` get zero codes and unit scales. With `out` it also
    writes the BF16 rows, as `torch.bmm`.

    CTA (head, 128 outputs: one scale group of every token, `per_cta`
    8-token column tiles), warp w the 16 outputs `[16 w, 16 w + 16)` on the
    MMA's rows (A, the packed weight: `pack_uv_bf16`), the tokens on its
    columns (B, staged in shared memory). The weights are read before the grid
    wait; dependents may launch at entry (the GEMM loads its weights
    meanwhile).
    """

    WARPS = 8

    def __init__(self, heads, n, k, per_cta, x_strides, deepgemm=False):
        assert n % 128 == 0 and k % 16 == 0 and 1 <= per_cta <= UV_MAX_TOKENS // 8
        assert not deepgemm or (heads * n // 128) % 4 == 0
        self.heads, self.n, self.k, self.per_cta = heads, n, k, per_cta
        self.deepgemm = deepgemm
        self.x_strides = x_strides
        self.parts = n // 128
        self.steps = k // 16
        self.staged = 8 * per_cta
        # Words per staged token row, padded so the B loads hit 32 banks.
        self.row_words = k // 2 + 4

    @cute.jit
    def __call__(self, w: Int64, x: Int64, codes: Int64, scales: Int64,
                 out: Int64, tokens: Int32, rows: Int32,
                 st: cuda.CUstream):  # fmt: skip
        chunks = (tokens + self.staged - 1) // self.staged
        self.kernel(w, x, codes, scales, out, tokens, rows).launch(
            grid=(self.heads * self.parts, chunks, 1), block=(32 * self.WARPS, 1, 1),
            smem=(self.staged * self.row_words + self.WARPS * self.staged) * 4 + 64,
            stream=st, use_pdl=True,
        )  # fmt: skip

    @cute.kernel
    def kernel(self, w: Int64, x: Int64, codes: Int64, scales: Int64,
               out: Int64, tokens: Int32, rows: Int32):  # fmt: skip
        n, k, steps, staged = self.n, self.k, self.steps, self.staged
        per_cta, warps = self.per_cta, self.WARPS
        threads = 32 * warps
        rw = self.row_words
        hidden = self.heads * n
        groups = hidden // 128
        allocator = cutlass.memory.SmemAllocator()
        xs = allocator.allocate_array(Uint32, staged * rw, byte_alignment=16)
        amax_s = allocator.allocate_array(Float32, warps * staged)
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        cta, chunk, _ = cute.arch.block_idx()
        head = cta // self.parts
        part = cta % self.parts
        group = head * self.parts + part
        first = chunk * staged  # this CTA's first token
        g, q = lane // 4, lane % 4
        cute.arch.griddepcontrol_launch_dependents()

        # This warp's 16 rows of the packed weight, every k-step (constant).
        tile = part * warps + warp
        a = cute.make_rmem_tensor(cute.make_layout((steps, 4)), Uint32)
        for s in cutlass.range_constexpr(steps):
            block = (Int64(head) * (n // 16) + tile) * steps + s
            got = load_vector(w + (block * 32 + lane) * 16, cache="weight")
            for e in cutlass.range_constexpr(4):
                a[s, e] = got[e]

        cute.arch.griddepcontrol_wait()
        x_token, x_head = self.x_strides
        chunks = k // 8
        for c0 in cutlass.range_constexpr(0, staged * chunks, threads):
            c = tid + c0
            if c < staged * chunks:
                t, kc = c // chunks, c % chunks
                source = cutlass.min(first + t, tokens - 1)
                got = load_words(
                    x + (Int64(source) * x_token + head * x_head + kc * 8) * 2,
                    count=4,
                    mutable=True,
                )
                keep = Uint32(0) - Uint32(first + t < tokens)
                for e in cutlass.range_constexpr(4):
                    cute.arch.store((xs + t * rw + kc * 4 + e).llvm_ptr, got[e] & keep)
        cute.arch.barrier()

        acc = cute.make_rmem_tensor(cute.make_layout((per_cta, 4)), Float32)
        for ct in cutlass.range_constexpr(per_cta):
            d = (Float32(0.0),) * 4
            row_base = xs + (8 * ct + g) * rw
            for s in cutlass.range_constexpr(steps):
                b = tuple(
                    cute.arch.load((row_base + 8 * s + q + 4 * h).llvm_ptr, Uint32)
                    for h in range(2)
                )
                d = mma(tuple(a[s, e] for e in range(4)), b, d, bf16=True)
            for e in cutlass.range_constexpr(4):
                acc[ct, e] = _round_bf16(d[e])

        # Per token (column 8 ct + 2 q + c) the group's amax: this warp's 16
        # rows (lanes g, rows g and g + 8), then the 8 warps.
        for ct in cutlass.range_constexpr(per_cta):
            for c in cutlass.range_constexpr(2):
                peak = Float32(0.0)
                for h in cutlass.range_constexpr(2):
                    value = acc[ct, 2 * h + c]
                    peak = cute.arch.fmax(peak, cute.arch.fmax(value, -value))
                for shift in cutlass.range_constexpr(2, 5):
                    peak = cute.arch.fmax(
                        peak, cute.arch.shuffle_sync_bfly(peak, offset=1 << shift)
                    )
                if g == 0:
                    cute.arch.store(
                        (amax_s + warp * staged + 8 * ct + 2 * q + c).llvm_ptr, peak
                    )
        cute.arch.barrier()
        for ct in cutlass.range_constexpr(per_cta):
            for c in cutlass.range_constexpr(2):
                local = 8 * ct + 2 * q + c
                t = first + local
                peak = Float32(0.0)
                for v in cutlass.range_constexpr(warps):
                    peak = cute.arch.fmax(
                        peak,
                        cute.arch.load((amax_s + v * staged + local).llvm_ptr, Float32),
                    )
                group_scale, inverse = _ue8m0_scale(peak)
                live = t < tokens
                for h in cutlass.range_constexpr(2):
                    feature = head * n + tile * 16 + g + 8 * h
                    _store_fp8_if(
                        codes + Int64(t) * hidden + feature,
                        acc[ct, 2 * h + c] * inverse,
                        live,
                    )
                    _store_bf16_if(
                        out + (Int64(t) * hidden + feature) * 2,
                        acc[ct, 2 * h + c],
                        Uint32(live) & Uint32(out != Int64(0)),
                    )
                exponent = Uint32(float_bits(group_scale)) >> Uint32(23)
                first_lane = Uint32(live) & Uint32(warp == 0) & Uint32(g == 0)
                if cutlass.const_expr(self.deepgemm):
                    _store_u8_if(
                        scales + _dg_scale_byte(t, group, rows), exponent, first_lane
                    )
                else:
                    _store_scale_word(scales, t, group, groups, exponent, first_lane)
        # Rows past the tokens (a padded batch), by the first chunk's CTAs:
        # zero codes, unit scales.
        pad = (rows - tokens) * 128 * Int32(chunk == 0)
        for i0 in range(0, pad, threads):
            i = tid + i0
            if i < pad:
                t = tokens + i // 128
                _store_u8_if(
                    codes + Int64(t) * hidden + group * 128 + i % 128,
                    Uint32(0),
                    Uint32(1),
                )
                if cutlass.const_expr(self.deepgemm):
                    _store_u8_if(
                        scales + _dg_scale_byte(t, group, rows),
                        Uint32(127),
                        Uint32(i % 128 == 0),
                    )
                else:
                    _store_scale_word(
                        scales, t, group, groups, Uint32(127), Uint32(i % 128 == 0)
                    )


def _dg_scale_byte(t, group, rows):
    """Byte offset of 128-group `group`'s UE8M0 exponent of row `t` in
    DeepGEMM's packed words `[rows, groups / 4]` at strides `(1, mn)`."""
    mn = (rows + 3) // 4 * 4
    return (Int64(group // 4) * Int64(mn) + Int64(t)) * 4 + Int64(group % 4)


def _store_scale_word(scales, t, group, groups, exponent, when):
    """With `when`, the group's UE8M0 exponent in its four 32-blocks: F8_128x4
    word `(t // 128, group, t % 32, t % 128 // 32)`."""
    index = Int64(
        (t // 128) * (groups * 128) + group * 128 + (t % 32) * 4 + (t % 128) // 32
    )
    _store_u32_if(scales + index * 4, exponent * Uint32(0x01010101), when)


@asm()
def _store_u32_if(pointer, value, when):
    code = "{ .reg .pred p; setp.ne.u32 p,$2,0; @p st.global.b32 [$0],$1; }"
    return code, "l,r,r", (pointer, value, Uint32(when))


def pack_uv_bf16(w_uv: torch.Tensor) -> torch.Tensor:
    """BF16 `W_UV` `[heads, k, n]` in `_UvMxKernel`'s A-fragment order: per
    (head, 16-output tile, 16-wide k-step) 32 lanes of 16 bytes; lane (g, q)
    holds `mma`'s A registers, outputs g and g + 8 at k = 2q, 2q + 1 and
    2q + 8, 2q + 9 (the lower k in the low half)."""
    heads, k, n = w_uv.shape
    a = w_uv.transpose(1, 2).contiguous().view(torch.int16)  # [heads, n, k]
    # [heads, tiles, steps, 16 outputs, 16 k]
    a = a.view(heads, n // 16, 16, k // 16, 16).permute(0, 1, 3, 2, 4)
    lane = torch.arange(32, device=w_uv.device)
    g, q = lane // 4, lane % 4
    e = torch.arange(4, device=w_uv.device)
    row = g[:, None] + 8 * (e[None, :] % 2)  # [32, 4]
    col = 2 * q[:, None] + 8 * (e[None, :] // 2)
    lo = a[..., row, col]  # [heads, tiles, steps, 32, 4]
    hi = a[..., row, col + 1]
    words = (lo.to(torch.int32) & 0xFFFF) | (hi.to(torch.int32) << 16)
    return words.contiguous()


_uv_compiled: dict[tuple, Any] = {}


def uv_mx_supported(x: torch.Tensor, w_uv: torch.Tensor, rows: int) -> bool:
    """For `x` `[tokens, heads, k]` (BF16, unit last stride) and the
    contiguous BF16 `w_uv` `[heads, k, n]`, up to `UV_MX_MAX_TOKENS` rows."""
    return (
        x.dim() == 3
        and x.dtype == w_uv.dtype == torch.bfloat16
        and w_uv.dim() == 3
        and w_uv.is_contiguous()
        and x.shape[1] == w_uv.shape[0]
        and x.shape[2] == w_uv.shape[1]
        and w_uv.shape[1] % 16 == 0
        and w_uv.shape[2] % 128 == 0
        and x.stride(-1) == 1
        and x.stride(0) % 8 == 0
        and x.stride(1) % 8 == 0
        and x.data_ptr() % 16 == 0
        and 1 <= x.shape[0] <= rows <= UV_MX_MAX_TOKENS
    )


def uv_dg_supported(x: torch.Tensor, w_uv: torch.Tensor, rows: int) -> bool:
    """`uv_dg`'s shapes: `uv_mx_supported`'s, up to `UV_DG_MAX_TOKENS` rows."""
    tokens = x.shape[0] if x.dim() == 3 else 0
    return (
        UV_MAX_TOKENS < rows <= UV_DG_MAX_TOKENS
        and 1 <= tokens <= rows
        and w_uv.dim() == 3
        and (w_uv.shape[0] * w_uv.shape[2] // 128) % 4 == 0
        and uv_mx_supported(x[: min(tokens, UV_MAX_TOKENS)], w_uv, UV_MAX_TOKENS)
    )


def uv_dg(
    packed: torch.Tensor, x: torch.Tensor, n: int, rows: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """`uv_mx` as DeepGEMM's FP8 operand (for `o_proj` past the low-latency
    GEMM's rows): E4M3 codes `[rows, heads * n]` and packed UE8M0 words
    `[rows, heads * n / 512]` at strides `(1, mn)`, the bits `uv_quant` (and
    `torch.bmm` plus the DeepGEMM per-128 quant) give. GB300, 12 layers:
    2.3-3.0 us vs `uv_quant`'s 7.1-7.3 us at 33-128 rows."""
    tokens, heads, k = x.shape
    hidden = heads * n
    mn = (rows + 3) // 4 * 4
    codes = torch.empty(rows, hidden, dtype=torch.float8_e4m3fn, device=x.device)
    words = torch.empty(hidden // 512 * mn, dtype=torch.int32, device=x.device)
    per_cta = 1 if rows <= 64 else 2
    key = (heads, n, k, per_cta, x.stride()[:2], "dg")
    args = (
        Int64(packed.data_ptr()), Int64(x.data_ptr()), Int64(codes.data_ptr()),
        Int64(words.data_ptr()), Int64(0), Int32(tokens), Int32(rows), stream(x.device),
    )  # fmt: skip
    compiled = _uv_compiled.get(key)
    if compiled is None:
        kernel = _UvMxKernel(heads, n, k, per_cta, x.stride()[:2], deepgemm=True)
        compiled = _uv_compiled[key] = cute.compile(kernel, *args)
    compiled(*args)
    return codes, words.as_strided((rows, hidden // 512), (1, mn))


def uv_mx(
    packed: torch.Tensor,
    x: torch.Tensor,
    n: int,
    rows: int,
    out: torch.Tensor | None = None,
    per_cta: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`x[t, h] @ W_UV[h]` (`packed` from `pack_uv_bf16`, `n` outputs a head)
    flattened to `[rows, heads * n]` as the low-latency MXFP8 GEMM's operand:
    E4M3 codes and F8_128x4 UE8M0 scales (`ll_mxfp8.quantize` of the
    BF16 `torch.bmm` output, bit for bit). Rows past `x`'s are zero. With
    `out` (contiguous BF16 `[rows, heads * n]`) the BF16 rows too.

    `per_cta` 8-token column tiles a CTA, by default 1 up to 64 rows and 2
    above (as `uv_dg`): 1 was fastest at 1-32 rows (GB300, W_UV -> o_proj
    GEMM chain over 12 layers: 2 at 12-32 rows, 3 / 4 at 24 / 32 rows were
    0.1-2.7 us slower); at 128 rows (16 layers) 2 takes 3.3 us, 1 4.9 us."""
    from .ll_mxfp8 import scale_bytes

    if per_cta is None:
        per_cta = 1 if rows <= 64 else 2

    tokens, heads, k = x.shape
    hidden = heads * n
    codes = torch.empty(rows, hidden, dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty(scale_bytes(rows, hidden), dtype=torch.uint8, device=x.device)
    key = (heads, n, k, per_cta, x.stride()[:2])
    args = (
        Int64(packed.data_ptr()), Int64(x.data_ptr()), Int64(codes.data_ptr()),
        Int64(scales.data_ptr()), Int64(out.data_ptr() if out is not None else 0),
        Int32(tokens), Int32(rows), stream(x.device),
    )  # fmt: skip
    compiled = _uv_compiled.get(key)
    if compiled is None:
        kernel = _UvMxKernel(heads, n, k, per_cta, x.stride()[:2])
        compiled = _uv_compiled[key] = cute.compile(kernel, *args)
    compiled(*args)
    return codes, scales
