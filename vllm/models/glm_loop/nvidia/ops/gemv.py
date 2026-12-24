# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FP8 block-scaled GEMVs for attention projections at one or two decode tokens.

At one token DeepGEMM plus its activation-quant kernel takes ~12 us for
`fused_qkv_a` (16 MB of weights, ~2 us of HBM time) and ~11 us for `o_proj`,
on the attention's critical path. These GEMVs (adapted from the GLM-5.3
specialized decode shared expert) load their weight rows into registers before
the PDL wait, quantize the BF16 activations per 128 inside the kernel with the
stock UE8M0 rule (identical FP8 codes and scales), and multiply on the
DeepGEMM-prepared weights in place. Products are exact (E4M3 pairs widened to
F16, `fma.rn.f32.f16`) and summed in FP32, so only the summation order
differs from DeepGEMM.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint8, Uint32

import vllm.envs as envs
from vllm.model_executor.utils import refill_derived
from vllm.models.common.ops.moe_tail_fusion.primitives import (
    ACTIVE_STAGE,
    NEXT_STAGE,
    f32_to_bf16_bits,
    load_volatile_u32,
    sanitize_negative_zero_u32x4,
    stmc_bf16x8,
    store_global_u32,
)
from vllm.models.glm_loop.nvidia.ops.cutedsl.host import (
    stream,
    to_cute,
)
from vllm.models.glm_loop.nvidia.ops.cutedsl.primitives import (
    asm,
    bits_float,
    div_rn,
    float_bits,
    load_vector,
    load_words,
    pack_fp8,
    shared_address,
    store_words,
    unpack_bf16,
    warp_max_abs,
)

if TYPE_CHECKING:
    from .ll_mxfp8 import LowLatencyMxfp8

GROUP = 128
WARPS = 4
THREADS = 32 * WARPS
FP8_MAX = 448.0
# Values each thread quantizes per pass; 8 lanes share one 128-value group.
PER = 16


@asm((Uint32, Uint32), pure=True)
def _f16x4(word):
    """The four E4M3 values of `word` (low byte first) as two exact F16x2 words."""
    code = "{ .reg .b16 lo,hi; mov.b32 {lo,hi},$2; "
    code += "cvt.rn.f16x2.e4m3x2 $0,lo; cvt.rn.f16x2.e4m3x2 $1,hi; }"
    return code, "=r,=r,r", (word,)


@asm(Float32, pure=True)
def _fma_f16x2(a, b, c):
    """`c` plus the two products of the F16x2 words `a` and `b`: each product
    exact, each sum rounded in FP32."""
    code = "{ .reg .b16 al,ah,bl,bh; .reg .f32 t; mov.b32 {al,ah},$1; "
    code += "mov.b32 {bl,bh},$2; fma.rn.f32.f16 t,al,bl,$3; "
    code += "fma.rn.f32.f16 $0,ah,bh,t; }"
    return code, "=f,r,r,f", (a, b, c)


@asm(Float32, pure=True)
def _select(upper, high, low):
    code = "{ .reg .pred p; setp.ne.u32 p,$1,0; selp.f32 $0,$2,$3,p; }"
    return code, "=f,r,f,f", (upper, high, low)


@asm()
def _store_bf16_if(pointer, value, when):
    code = "{ .reg .pred p; .reg .b16 h; setp.ne.u32 p,$2,0; "
    code += "cvt.rn.bf16.f32 h,$1; @p st.global.b16 [$0],h; }"
    return code, "l,f,r", (pointer, value, Uint32(when))


@asm(Float32, pure=True)
def _round_bf16(value):
    code = "{ .reg .b16 h,z; mov.b16 z,0; cvt.rn.bf16.f32 h,$1; mov.b32 $0,{z,h}; }"
    return code, "=f,f", (value,)


def _ue8m0_scale(amax):
    """The stock packed-UE8M0 scale of a group (amax at least 1e-10) and its
    exact reciprocal."""
    scale = div_rn(cute.arch.fmax(amax, Float32(1e-10)), Float32(FP8_MAX))
    bits = Uint32(float_bits(cute.arch.fmax(scale, Float32(1e-10))))
    exponent = (bits >> 23) + Uint32((bits & Uint32(0x7FFFFF)) != 0)
    return bits_float(exponent << 23), bits_float((254 - exponent) << 23)


def _dot(weights, values, total):
    """`total` plus the dot product of two lists of F16x2 words."""
    for i in range(len(weights)):
        total = _fma_f16x2(weights[i], values[i], total)
    return total


def _reduce_rows(values, lane):
    """Warp sums of `len(values)` (a power of two up to 32) per-lane values:
    returns the sum of value `(lane >> shift) % len(values)` and `shift`.
    Each halving step trades half the values with the partner lane."""
    count = len(values)
    offset = 16
    while count > 1:
        half = count // 2
        upper = lane & offset
        kept = []
        for i in range(half):
            send = _select(upper, values[i], values[i + half])
            keep = _select(upper, values[i + half], values[i])
            kept.append(keep + cute.arch.shuffle_sync_bfly(send, offset=offset))
        values, count, offset = kept, half, offset // 2
    total = values[0]
    shift = 0
    while (1 << shift) <= offset:
        shift += 1
    for s in range(shift):
        total = total + cute.arch.shuffle_sync_bfly(total, offset=offset >> s)
    return total, shift


def _store_rows(values, lane, out, first, n, rows):
    """Warp-sums `values` (token-major, `rows` per token) and stores each as
    BF16 at `out[token, first + row]`."""
    total, shift = _reduce_rows(values, lane)
    index = (lane >> shift) % len(values)
    pointer = out.iterator + index // rows * n + first + index % rows
    _store_bf16_if(pointer, total, lane % (1 << shift) == 0)


def _store_scale(pointer, index, value):
    cute.arch.store((pointer + index).llvm_ptr, value)


def _load_scale(pointer, index):
    return cute.arch.load((pointer + index).llvm_ptr, Float32)


class _LinearKernel:
    """BF16 [tokens, n] = FP8-quantized BF16 x [tokens, k] times FP8 w [n, k]."""

    def __init__(self, n: int, k: int, tokens: int, rows: int):
        assert k % (THREADS * PER) == 0 and n % (WARPS * rows) == 0
        assert GROUP % (WARPS * rows) == 0
        self.n, self.k, self.tokens, self.rows = n, k, tokens, rows
        self.chunks = k // 512  # 16-byte chunks per lane per row
        self.ctas = n // (WARPS * rows)
        self.smem = tokens * (k + k // GROUP * 4)

    @cute.jit
    def __call__(
        self, w: cute.Tensor, s: cute.Tensor, x: cute.Tensor, out: cute.Tensor,
        st: cuda.CUstream,
    ):  # fmt: skip
        self.kernel(w, s, x, out).launch(
            grid=(self.ctas, 1, 1), block=(THREADS, 1, 1), smem=self.smem,
            stream=st, use_pdl=True,
        )  # fmt: skip

    @cute.kernel
    def kernel(self, w: cute.Tensor, s: cute.Tensor, x: cute.Tensor, out: cute.Tensor):
        k, tokens, rows = self.k, self.tokens, self.rows
        allocator = cutlass.memory.SmemAllocator()
        quantized = allocator.allocate_array(Uint32, tokens * k // 4, byte_alignment=16)
        x_scales = allocator.allocate_array(Float32, tokens * k // GROUP)
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        cta, _, _ = cute.arch.block_idx()
        first = (cta * WARPS + warp) * rows
        words = cute.make_rmem_tensor(cute.make_layout((rows, self.chunks, 4)), Uint32)
        scales = cute.make_rmem_tensor(cute.make_layout((self.chunks,)), Float32)
        for r in cutlass.range_constexpr(rows):
            row = Int64(first + r)
            for c in cutlass.range_constexpr(self.chunks):
                got = load_vector(
                    w.iterator + row * k + c * 512 + lane * 16, cache="weight"
                )
                for i in cutlass.range_constexpr(4):
                    words[r, c, i] = got[i]
        for c in cutlass.range_constexpr(self.chunks):
            scales[c] = s[first // GROUP, c * 4 + lane // 8]

        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        for p in cutlass.range_constexpr(k // (THREADS * PER)):
            base = p * THREADS * PER + tid * PER
            loaded = [
                [
                    word
                    for h in range(PER // 8)
                    for word in load_words(
                        x.iterator + t * k + base + h * 8, count=4, mutable=True
                    )
                ]
                for t in range(tokens)
            ]
            for t in cutlass.range_constexpr(tokens):
                values = [v for word in loaded[t] for v in unpack_bf16(word)]
                amax = Float32(0.0)
                for v in values:
                    amax = cute.arch.fmax(amax, cute.arch.fmax(v, -v))
                for shift in cutlass.range_constexpr(3):
                    amax = cute.arch.fmax(
                        amax, cute.arch.shuffle_sync_bfly(amax, offset=1 << shift)
                    )
                scale, inverse = _ue8m0_scale(amax)
                packed = [
                    pack_fp8(tuple(values[4 * j + v] * inverse for v in range(4)))
                    for j in range(PER // 4)
                ]
                store_words(quantized + (t * k + base) // 4, packed, shared=True)
                if tid % (GROUP // PER) == 0:
                    _store_scale(x_scales, t * (k // GROUP) + base // GROUP, scale)
        cute.arch.barrier()

        acc = [[Float32(0.0)] * rows for _ in range(tokens)]
        for c in cutlass.range_constexpr(self.chunks):
            activations, combined = [], []
            for t in cutlass.range_constexpr(tokens):
                got = load_words(
                    quantized + t * k // 4 + c * 128 + lane * 4,
                    count=4, shared=True,
                )  # fmt: skip
                activations.append([h for word in got for h in _f16x4(word)])
                index = t * (k // GROUP) + c * 4 + lane // 8
                combined.append(_load_scale(x_scales, index) * scales[c])
            for r in cutlass.range_constexpr(rows):
                weights = [h for i in range(4) for h in _f16x4(words[r, c, i])]
                for t in cutlass.range_constexpr(tokens):
                    part = _dot(weights, activations[t], Float32(0.0))
                    acc[t][r] = acc[t][r] + part * combined[t]
        _store_rows([a for row in acc for a in row], lane, out, first, self.n, rows)


class _SiluDownKernel:
    """BF16 [tokens, n] = SiluAndMul of BF16 gate/up [tokens, 2 * 512], quantized
    as the stock down projection would, times FP8 w [n, 512]."""

    def __init__(self, n: int, inter: int, tokens: int, rows: int):
        assert inter == 512 and n % (WARPS * rows) == 0
        assert GROUP % (WARPS * rows) == 0 and inter // THREADS * 32 == GROUP
        self.n, self.inter, self.tokens, self.rows = n, inter, tokens, rows
        self.ctas = n // (WARPS * rows)
        self.smem = tokens * (inter + inter // GROUP * 4)

    @cute.jit
    def __call__(
        self, w: cute.Tensor, s: cute.Tensor, gate_up: cute.Tensor, out: cute.Tensor,
        st: cuda.CUstream,
    ):  # fmt: skip
        self.kernel(w, s, gate_up, out).launch(
            grid=(self.ctas, 1, 1), block=(THREADS, 1, 1), smem=self.smem,
            stream=st, use_pdl=True,
        )  # fmt: skip

    @cute.kernel
    def kernel(
        self, w: cute.Tensor, s: cute.Tensor, gate_up: cute.Tensor, out: cute.Tensor
    ):
        inter, tokens, rows = self.inter, self.tokens, self.rows
        allocator = cutlass.memory.SmemAllocator()
        quantized = allocator.allocate_array(
            Uint32, tokens * inter // 4, byte_alignment=16
        )
        h_scales = allocator.allocate_array(Float32, tokens * inter // GROUP)
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        cta, _, _ = cute.arch.block_idx()
        first = (cta * WARPS + warp) * rows
        words = cute.make_rmem_tensor(cute.make_layout((rows, 4)), Uint32)
        for r in cutlass.range_constexpr(rows):
            got = load_vector(
                w.iterator + Int64(first + r) * inter + lane * 16, cache="weight"
            )
            for i in cutlass.range_constexpr(4):
                words[r, i] = got[i]
        w_scale = s[first // GROUP, lane // 8]

        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        # Thread i computes and quantizes values 4i..4i+3; warp j owns group j.
        loaded = []
        for t in cutlass.range_constexpr(tokens):
            base = gate_up.iterator + t * 2 * inter + tid * 4
            loaded.append(
                (
                    load_words(base, count=2, mutable=True),
                    load_words(base + inter, count=2, mutable=True),
                )
            )
        for t in cutlass.range_constexpr(tokens):
            gates, ups = loaded[t]
            values = []
            for i in cutlass.range_constexpr(2):
                for gate, up in zip(unpack_bf16(gates[i]), unpack_bf16(ups[i])):
                    # act_and_mul: BF16 silu (expf, IEEE divide), then BF16 product.
                    silu = div_rn(
                        gate, Float32(1.0) + cute.math.exp(-gate, fastmath=False)
                    )
                    values.append(_round_bf16(_round_bf16(silu) * up))
            amax = Float32(0.0)
            for v in values:
                amax = cute.arch.fmax(amax, cute.arch.fmax(v, -v))
            scale, inverse = _ue8m0_scale(warp_max_abs(amax))
            word = pack_fp8(tuple(v * inverse for v in values))
            store_words(quantized + t * inter // 4 + tid, (word,), shared=True)
            if lane == 0:
                _store_scale(h_scales, t * (inter // GROUP) + warp, scale)
        cute.arch.barrier()

        activations, combined = [], []
        for t in cutlass.range_constexpr(tokens):
            got = load_words(
                quantized + t * inter // 4 + lane * 4, count=4, shared=True
            )
            activations.append([h for word in got for h in _f16x4(word)])
            index = t * (inter // GROUP) + lane // 8
            combined.append(_load_scale(h_scales, index) * w_scale)
        partials = [[None] * rows for _ in range(tokens)]
        for r in cutlass.range_constexpr(rows):
            weights = [h for i in range(4) for h in _f16x4(words[r, i])]
            for t in cutlass.range_constexpr(tokens):
                part = _dot(weights, activations[t], Float32(0.0))
                partials[t][r] = part * combined[t]
        _store_rows(
            [p for row in partials for p in row], lane, out, first, self.n, rows
        )


class _PrequantLinearKernel:
    """BF16 [tokens, n] = FP8 x [tokens, k] with packed UE8M0 per-128 scales
    (DeepGEMM's activation layout) times FP8 w [n, k]."""

    def __init__(self, n: int, k: int, tokens: int, rows: int):
        assert k % 512 == 0 and n % (WARPS * rows) == 0
        assert GROUP % (WARPS * rows) == 0
        self.n, self.k, self.tokens, self.rows = n, k, tokens, rows
        self.chunks = k // 512
        self.ctas = n // (WARPS * rows)

    @cute.jit
    def __call__(
        self, w: cute.Tensor, s: cute.Tensor, x: cute.Tensor, x_scale: cute.Tensor,
        out: cute.Tensor, st: cuda.CUstream,
    ):  # fmt: skip
        self.kernel(w, s, x, x_scale, out).launch(
            grid=(self.ctas, 1, 1), block=(THREADS, 1, 1), stream=st, use_pdl=True,
        )  # fmt: skip

    @cute.kernel
    def kernel(
        self, w: cute.Tensor, s: cute.Tensor, x: cute.Tensor, x_scale: cute.Tensor,
        out: cute.Tensor,
    ):  # fmt: skip
        k, tokens, rows = self.k, self.tokens, self.rows
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        cta, _, _ = cute.arch.block_idx()
        first = (cta * WARPS + warp) * rows
        words = cute.make_rmem_tensor(cute.make_layout((rows, self.chunks, 4)), Uint32)
        scales = cute.make_rmem_tensor(cute.make_layout((self.chunks,)), Float32)
        for r in cutlass.range_constexpr(rows):
            row = Int64(first + r)
            for c in cutlass.range_constexpr(self.chunks):
                got = load_vector(
                    w.iterator + row * k + c * 512 + lane * 16, cache="weight"
                )
                for i in cutlass.range_constexpr(4):
                    words[r, c, i] = got[i]
        for c in cutlass.range_constexpr(self.chunks):
            scales[c] = s[first // GROUP, c * 4 + lane // 8]

        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        acc = [[Float32(0.0)] * rows for _ in range(tokens)]
        for c in cutlass.range_constexpr(self.chunks):
            activations, combined = [], []
            for t in cutlass.range_constexpr(tokens):
                got = load_words(x.iterator + t * k + c * 512 + lane * 16, count=4)
                activations.append([h for word in got for h in _f16x4(word)])
                packed = Uint32(x_scale[t, c])
                exponent = (packed >> Uint32((lane // 8) * 8)) & Uint32(0xFF)
                combined.append(bits_float(exponent << 23) * scales[c])
            for r in cutlass.range_constexpr(rows):
                weights = [h for i in range(4) for h in _f16x4(words[r, c, i])]
                for t in cutlass.range_constexpr(tokens):
                    part = _dot(weights, activations[t], Float32(0.0))
                    acc[t][r] = acc[t][r] + part * combined[t]
        _store_rows([a for row in acc for a in row], lane, out, first, self.n, rows)


@asm((Float32,) * 4, pure=True)
def _mma_e4m3(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3):
    """`mma.sync` m16n8k32 E4M3 x E4M3 with FP32 accumulate."""
    code = "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
    code += "{$0,$1,$2,$3},{$4,$5,$6,$7},{$8,$9},{$10,$11,$12,$13};"
    return (
        code,
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        (a0, a1, a2, a3, b0, b1, c0, c1, c2, c3),
    )


class _MmaKernel:
    """BF16 [tokens, n] = FP8 x [tokens, k] with packed UE8M0 per-128 scales
    (DeepGEMM's activation layout) times FP8 w [n, k], for 3 to 8 tokens, on
    tensor cores.

    A CTA owns 16 weight rows (the MMA's M) and its `kw` warps split K into
    `gpw` 128-wide groups each, holding their weights in registers (loaded
    before the PDL wait). The tokens are the MMA's N (8; the padding columns
    repeat the last token and are not stored). In a group lane (g, q) holds
    bytes [16q, 16q + 16) and [64 + 16q, 80 + 16q) of rows g and g + 8 and of
    token g; MMA m takes words 2m and 2m + 1 of them as its k slots, the same
    slots in A and B, so the products are exact and each group sums in FP32
    before its two scales. The warps reduce through shared memory.
    """

    def __init__(
        self,
        n: int,
        k: int,
        tokens: int,
        kw: int,
        publish: tuple[int, int, int] | None = None,
    ):
        groups = k // GROUP
        assert n % 16 == 0 and k % GROUP == 0 and groups % kw == 0
        assert 3 <= tokens <= 8
        self.n, self.k, self.tokens, self.kw = n, k, tokens, kw
        self.gpw = groups // kw
        # `(tp, rank, capacity)` of a Lamport mailbox the rows go to instead
        # of `out` (`_PublishDeviceKernel`'s layout and stage protocol).
        self.publish = publish

    @cute.jit
    def __call__(
        self, w: cute.Tensor, s: cute.Tensor, x: cute.Tensor, x_scale: cute.Tensor,
        out: cute.Tensor, stage_state: cute.Tensor, multicast: Int64,
        st: cuda.CUstream,
    ):  # fmt: skip
        self.kernel(w, s, x, x_scale, out, stage_state, multicast).launch(
            grid=(self.n // 16, 1, 1), block=(32 * self.kw, 1, 1),
            smem=self.kw * 128 * 4, stream=st, use_pdl=True,
        )  # fmt: skip

    @cute.kernel
    def kernel(
        self, w: cute.Tensor, s: cute.Tensor, x: cute.Tensor, x_scale: cute.Tensor,
        out: cute.Tensor, stage_state: cute.Tensor, multicast: Int64,
    ):  # fmt: skip
        k, tokens, gpw = self.k, self.tokens, self.gpw
        allocator = cutlass.memory.SmemAllocator()
        partial = allocator.allocate_array(Float32, self.kw * 128, byte_alignment=16)
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        cta, _, _ = cute.arch.block_idx()
        g, q = lane // 4, lane % 4
        row0 = cta * 16
        group0 = warp * gpw
        words = cute.make_rmem_tensor(cute.make_layout((gpw, 2, 2, 4)), Uint32)
        for j in cutlass.range_constexpr(gpw):
            for h in cutlass.range_constexpr(2):
                weight_row = Int64(row0 + g + 8 * h)
                for v in cutlass.range_constexpr(2):
                    got = load_vector(
                        w.iterator
                        + weight_row * k
                        + (group0 + j) * GROUP
                        + q * 16
                        + v * 64,
                        cache="weight",
                    )
                    for i in cutlass.range_constexpr(4):
                        words[j, h, v, i] = got[i]
        scales = cute.make_rmem_tensor(cute.make_layout((gpw,)), Float32)
        for j in cutlass.range_constexpr(gpw):
            scales[j] = s[row0 // GROUP, group0 + j]

        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        token = cutlass.min(g, Int32(tokens - 1))
        columns = [cutlass.min(2 * q + c, Int32(tokens - 1)) for c in range(2)]
        acc = [Float32(0.0)] * 4
        for j in cutlass.range_constexpr(gpw):
            group = group0 + j
            values = [
                word
                for v in range(2)
                for word in load_words(
                    x.iterator + Int64(token) * k + group * GROUP + q * 16 + v * 64,
                    count=4,
                )
            ]
            d = [Float32(0.0)] * 4
            for m in cutlass.range_constexpr(4):
                v, i = m // 2, (m % 2) * 2
                d = list(
                    _mma_e4m3(
                        words[j, 0, v, i],
                        words[j, 1, v, i],
                        words[j, 0, v, i + 1],
                        words[j, 1, v, i + 1],
                        values[2 * m],
                        values[2 * m + 1],
                        *d,
                    )  # fmt: skip
                )
            for c in cutlass.range_constexpr(2):
                packed = Uint32(x_scale[columns[c], group // 4])
                exponent = (packed >> Uint32((group % 4) * 8)) & Uint32(0xFF)
                both = bits_float(exponent << 23) * scales[j]
                acc[c] = acc[c] + d[c] * both
                acc[2 + c] = acc[2 + c] + d[2 + c] * both
        for i in cutlass.range_constexpr(4):
            _store_scale(partial, (warp * 32 + lane) * 4 + i, acc[i])
        cute.arch.barrier()
        if cutlass.const_expr(self.publish is None):
            for e0 in cutlass.range_constexpr(0, 128, 32 * self.kw):
                e = tid + e0
                if e < 128:
                    total = Float32(0.0)
                    for i in cutlass.range_constexpr(self.kw):
                        total = total + _load_scale(partial, i * 128 + e)
                    source, i = e // 4, e % 4
                    row = row0 + source // 4 + 8 * (i // 2)
                    column = (source % 4) * 2 + i % 2
                    pointer = out.iterator + Int64(column) * self.n + row
                    _store_bf16_if(pointer, total, column < tokens)
        else:
            # Thread (column, half) multicasts rows [8 half, 8 half + 8) of
            # the CTA's 16 for one token, as one 16-byte Lamport fragment.
            tp, rank, capacity = cast(tuple[int, int, int], self.publish)
            if tid < 2 * tokens:
                column, half = tid // 2, tid % 2
                fragment = cute.make_rmem_tensor(cute.make_layout((4,)), Uint32)
                for pair in cutlass.range_constexpr(4):
                    bits = Uint32(0)
                    for j in cutlass.range_constexpr(2):
                        e = 4 * (4 * (2 * pair + j) + column // 2) + 2 * half
                        e = e + column % 2
                        total = Float32(0.0)
                        for i in cutlass.range_constexpr(self.kw):
                            total = total + _load_scale(partial, i * 128 + e)
                        bits = bits | (f32_to_bf16_bits(total) << Uint32(16 * j))
                    fragment[pair] = bits
                stage = load_volatile_u32(stage_state.iterator + NEXT_STAGE)
                slot = (
                    ((Int64(stage) * tp + rank) * capacity + Int64(column)) * self.n
                    + row0
                    + 8 * half
                )
                stmc_bf16x8(
                    multicast + slot * 2, sanitize_negative_zero_u32x4(fragment.load())
                )
                if cta == 0 and tid == 0:
                    store_global_u32(stage_state.iterator + ACTIVE_STAGE, stage)


@asm()
def _bulk_row(dst, src, size, barrier):
    """`size` bytes from global `src` to shared `dst`, counted on `barrier`."""
    code = "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
    code += "[$0],[$1],$2,[$3];"
    return code, "r,l,r,r", (dst, src, Uint32(size), barrier)


class _MmaTilesKernel:
    """BF16 [tokens, n] = FP8 x [tokens, k] with packed UE8M0 per-128 scales
    times FP8 w [n, k], for 9 to 32 tokens: `_MmaKernel`'s arithmetic (the same
    MMAs, per-group FP32 scaling and fixed-order warp reduction) in 8-token
    tiles.

    The weights do not fit in registers next to several token tiles, so a CTA
    bulk-copies its 16 weight rows into shared memory before the PDL wait (one
    copy per row; rows padded by 64 bytes, so the fragment loads below hit 8
    distinct bank groups per quarter warp). After the wait each of the `kw`
    warps takes every `kw`-th 128-wide K group and multiplies it into all
    `tiles` token tiles, loading each weight fragment once. Token count is a
    runtime value up to 8 * `tiles` (rows past it repeat the last token and
    are not stored).
    """

    def __init__(self, n: int, k: int, tiles: int, kw: int):
        assert n % 16 == 0 and k % (GROUP * kw) == 0 and 2 <= tiles <= 4
        self.n, self.k, self.tiles, self.kw = n, k, tiles, kw
        self.gpw = k // GROUP // kw
        self.stride = k + 64
        self.smem = max(16 * self.stride, kw * 32 * 4 * tiles * 4) + 16

    @cute.jit
    def __call__(
        self, w: cute.Tensor, s: cute.Tensor, x: cute.Tensor, x_scale: cute.Tensor,
        out: cute.Tensor, tokens: Int32, st: cuda.CUstream,
    ):  # fmt: skip
        self.kernel(w, s, x, x_scale, out, tokens).launch(
            grid=(self.n // 16, 1, 1), block=(32 * self.kw, 1, 1),
            smem=self.smem, stream=st, use_pdl=True,
        )  # fmt: skip

    @cute.kernel
    def kernel(
        self, w: cute.Tensor, s: cute.Tensor, x: cute.Tensor, x_scale: cute.Tensor,
        out: cute.Tensor, tokens: Int32,
    ):  # fmt: skip
        k, gpw, tiles, stride = self.k, self.gpw, self.tiles, self.stride
        allocator = cutlass.memory.SmemAllocator()
        rows = allocator.allocate_array(Uint8, 16 * stride, byte_alignment=128)
        landed = allocator.allocate_array(Int64, 1, byte_alignment=8)
        partial = cute.recast_ptr(rows, dtype=Float32)  # once every warp is done
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        cta, _, _ = cute.arch.block_idx()
        g, q = lane // 4, lane % 4
        row0 = cta * 16
        if tid == 0:
            cute.arch.mbarrier_init(landed, 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.barrier()
        if warp == 0:
            if lane == 0:
                cute.arch.mbarrier_arrive_and_expect_tx(landed, 16 * k)
            cute.arch.sync_warp()
            if lane < 16:
                _bulk_row(
                    shared_address(rows + lane * stride),
                    (w.iterator + Int64(row0 + lane) * k).toint(),
                    k,
                    shared_address(landed),
                )
        scales = cute.make_rmem_tensor(cute.make_layout((gpw,)), Float32)
        for j in cutlass.range_constexpr(gpw):
            scales[j] = s[row0 // GROUP, warp + j * self.kw]

        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.mbarrier_wait(landed, 0)
        acc = [[Float32(0.0)] * 4 for _ in range(tiles)]
        for j in cutlass.range_constexpr(gpw):
            group = warp + j * self.kw
            a = [
                [
                    load_words(
                        rows + (g + 8 * h) * stride + group * GROUP + q * 16 + v * 64,
                        count=4, shared=True,
                    )
                    for v in range(2)
                ]
                for h in range(2)
            ]  # fmt: skip
            values = []
            for t in cutlass.range_constexpr(tiles):
                token = cutlass.min(8 * t + g, tokens - 1)
                base = x.iterator + Int64(token) * k + group * GROUP + q * 16
                values.append(
                    [u for v in range(2) for u in load_words(base + v * 64, count=4)]
                )
            for t in cutlass.range_constexpr(tiles):
                d = [Float32(0.0)] * 4
                for m in cutlass.range_constexpr(4):
                    v, i = m // 2, (m % 2) * 2
                    d = list(
                        _mma_e4m3(
                            a[0][v][i], a[1][v][i], a[0][v][i + 1], a[1][v][i + 1],
                            values[t][2 * m], values[t][2 * m + 1], *d,
                        )
                    )  # fmt: skip
                for c in cutlass.range_constexpr(2):
                    column = cutlass.min(8 * t + 2 * q + c, tokens - 1)
                    packed = Uint32(x_scale[column, group // 4])
                    exponent = (packed >> Uint32((group % 4) * 8)) & Uint32(0xFF)
                    both = bits_float(exponent << 23) * scales[j]
                    acc[t][c] = acc[t][c] + d[c] * both
                    acc[t][2 + c] = acc[t][2 + c] + d[2 + c] * both
        cute.arch.barrier()  # every warp is done with the weight rows
        for t in cutlass.range_constexpr(tiles):
            for i in cutlass.range_constexpr(4):
                _store_scale(
                    partial, ((t * self.kw + warp) * 32 + lane) * 4 + i, acc[t][i]
                )
        cute.arch.barrier()
        for e0 in cutlass.range_constexpr(0, 128 * tiles, 32 * self.kw):
            e = tid + e0
            if e < 128 * tiles:
                t, f = e // 128, e % 128
                total = Float32(0.0)
                for i in cutlass.range_constexpr(self.kw):
                    total = total + _load_scale(partial, (t * self.kw + i) * 128 + f)
                source, i = f // 4, f % 4
                row = row0 + source // 4 + 8 * (i // 2)
                column = 8 * t + (source % 4) * 2 + i % 2
                pointer = out.iterator + Int64(column) * self.n + row
                _store_bf16_if(pointer, total, column < tokens)


# Warps splitting K per 16-row CTA at the DEP4 (TP1) and TP4 shapes of an
# earlier GLM-5.4 snapshot. GB300 sweeps used 3 (DEP4) and 4 to 8 (TP4)
# tokens with the weights rotated out of L2; other shapes take 4. TP4 o_proj:
# 6.8 us with 16 warps, 7.8 with 4.
_MMA_WARPS = {(2624, 6144): 4, (4096, 6144): 4, (16384, 2048): 8, (6144, 2048): 4,
              (4096, 2048): 16, (6144, 4096): 16}  # fmt: skip
# Above this many weights DeepGEMM streams them as fast (o_proj, 6144 x 16384).
MMA_MAX_WEIGHTS = 40 << 20
MMA_TOKENS = range(3, 9)
# The tiled MMA kernel's (warps, largest token count) per (n, k) where it beats
# DeepGEMM, from a GB300 sweep at 9 to 32 tokens with the weights rotated out of
# L2 (us, DeepGEMM -> tiled): fused_qkv_a 7.6 -> 7.2 at 16 tokens (8 warps);
# TP8 q_b 4.2 -> 2.3 at 16, 4.2 -> 3.1 at 32; TP8 wq_b / TP4 q_b 4.3 -> 3.0 at
# 16 (16 warps). o_proj loses at every count (one 16-row block per CTA each
# reading all of x) and keeps DeepGEMM.
_TILE_PLANS = {(2624, 6144): (8, 16), (2048, 2048): (16, 32), (4096, 2048): (16, 16)}
TILE_TOKENS = range(9, 33)


def tiles_supported(n: int, k: int, tokens: int) -> bool:
    plan = _TILE_PLANS.get((n, k))
    return plan is not None and tokens in TILE_TOKENS and tokens <= plan[1]


def mma_supported(n: int, k: int) -> bool:
    from .skinny import supported

    if n * k > MMA_MAX_WEIGHTS:
        # Large weights stream through the persistent skinny GEMM.
        return supported(n, k, MMA_TOKENS[-1])
    kw = _MMA_WARPS.get((n, k), 4)
    groups = k // GROUP
    return (
        n % 16 == 0
        and k % GROUP == 0
        and groups % kw == 0
        and groups // kw <= 16
        and n * k <= MMA_MAX_WEIGHTS
    )


@dataclass
class Publish:
    """A Lamport mailbox an MMA GEMV may multicast its rows into in place of
    its output (`all_reduce_norm`'s publish): the `[2]` int32 stage state,
    the multicast address and `(tp, rank, capacity)`."""

    stage_state: torch.Tensor
    multicast: int
    config: tuple[int, int, int]


_stage_dummies: dict[torch.device, torch.Tensor] = {}


def _no_stage(device: torch.device) -> torch.Tensor:
    if device not in _stage_dummies:
        _stage_dummies[device] = torch.zeros(2, dtype=torch.int32, device=device)
    return _stage_dummies[device]


def _mma(
    w: torch.Tensor,
    s: torch.Tensor,
    x: torch.Tensor,
    x_scale: torch.Tensor,
    publish: Publish | None = None,
):
    n, k = w.shape
    out = torch.empty(x.shape[0], n, dtype=torch.bfloat16, device=x.device)
    args = tuple(to_cute(t, 16) for t in (w, s, x, x_scale, out))
    if publish is None:
        args += (to_cute(_no_stage(w.device), 4), Int64(0))
    else:
        args += (to_cute(publish.stage_state, 4), Int64(publish.multicast))
    st = stream(w.device)
    config = None if publish is None else publish.config
    key = ("mma", n, k, x.shape[0], config)
    compiled: Any = _compiled.get(key)
    if compiled is None:
        kernel = _MmaKernel(n, k, x.shape[0], _MMA_WARPS.get((n, k), 4), config)
        compiled = _compiled[key] = cute.compile(kernel, *args, st)
    compiled(*args, st)
    return out


def _mma_tiles(
    w: torch.Tensor, s: torch.Tensor, x: torch.Tensor, x_scale: torch.Tensor
):
    n, k = w.shape
    tokens = x.shape[0]
    tiles = (tokens + 7) // 8
    out = torch.empty(tokens, n, dtype=torch.bfloat16, device=x.device)
    # x_scale's column stride is the token count rounded up to 4: dynamic, so
    # one compile serves every count of a tile size.
    scale = to_cute(x_scale, 16).mark_layout_dynamic(leading_dim=0)
    args = (
        *(to_cute(t, 16) for t in (w, s, x)),
        scale,
        to_cute(out, 16),
        Int32(tokens),
    )
    st = stream(w.device)
    key = ("mma_tiles", n, k, tiles)
    compiled: Any = _compiled.get(key)
    if compiled is None:
        kernel = _MmaTilesKernel(n, k, tiles, _TILE_PLANS[(n, k)][0])
        compiled = _compiled[key] = cute.compile(kernel, *args, st)
    compiled(*args, st)
    return out


def _quant(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The stock DeepGEMM linear's activation quantization (same codes and
    packed UE8M0 scales)."""
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8_packed_for_deepgemm,
    )

    return per_token_group_quant_fp8_packed_for_deepgemm(x, GROUP, use_ue8m0=True)


def block_scales(scale: torch.Tensor, n: int, k: int) -> torch.Tensor:
    """FP32 [ceil(n / 128), k / 128] block scales of a DeepGEMM-prepared weight.

    `scale` is FP32 block scales already, or DeepGEMM's packed UE8M0 layout
    (int32 [n, k / 512] with one row per output row; byte g % 4 of column
    g // 4 holds K group g), whose rows repeat inside each 128-row block.
    """
    if scale.dtype == torch.float32:
        return scale.contiguous()
    groups = k // GROUP
    index = torch.arange(groups, device=scale.device)
    exponents = (scale[:, index // 4] >> (index % 4 * 8)) & 0xFF
    blocks = exponents[::GROUP]
    expanded = blocks.repeat_interleave(GROUP, 0)[:n]
    assert torch.equal(expanded, exponents), "scales vary inside a 128-row block"
    return (blocks.to(torch.int32) << 23).view(torch.float32).contiguous()


# Rows per warp by (kernel, tokens), from a GB300 sweep with weights rotated
# out of L2 at the TP4 shapes of an earlier GLM-5.4 snapshot.
_ROWS = {
    ("linear", 1): 2,
    ("linear", 2): 2,
    ("prequant", 1): 4,
    ("prequant", 2): 4,
    ("silu_down", 1): 8,
    ("silu_down", 2): 8,
}
_KERNELS = {
    "linear": _LinearKernel,
    "prequant": _PrequantLinearKernel,
    "silu_down": _SiluDownKernel,
}
_compiled: dict[tuple, Any] = {}


def _launch(kind: str, w, s, *inputs) -> None:
    n, k = w.shape
    tokens = inputs[0].shape[0]
    rows = _ROWS[(kind, tokens)]
    args = tuple(to_cute(t, 16) for t in (w, s, *inputs))
    st = stream(w.device)
    key = (kind, n, k, tokens, rows)
    compiled = _compiled.get(key)
    if compiled is None:
        kernel = _KERNELS[kind](n, k, tokens, rows)
        compiled = _compiled[key] = cute.compile(kernel, *args, st)
    compiled(*args, st)


class PlanSlot:
    """A plan derived from weights: built by the model-level post-load hook,
    then rederived in place on every update."""

    def __init__(self, build: Callable[[], Any]):
        self.build: Callable[[], Any] | None = build
        self.plan: Any = None
        self.kinds: set[str] = set()

    def process_weights_after_loading(self) -> None:
        if self.build is not None:
            self.plan, self.build = self.build(), None
        elif self.plan is not None:
            self.plan.process_weights_after_loading()


def process_weights_after_loading(model: torch.nn.Module) -> None:
    """Build or rederive every plan slot of `model`: the linears' first, as the
    MoE plans reuse them."""
    with torch.inference_mode():
        for module in model.modules():
            if (slot := module.__dict__.get("_glm_loop_gemv")) is not None:
                slot.process_weights_after_loading()
        for module in model.modules():
            for slot in module.__dict__.get("_glm_loop_plans", ()):
                slot.process_weights_after_loading()


def add_plan(module: torch.nn.Module, build: Callable[[], Any]) -> PlanSlot:
    """A `PlanSlot` of `module`, built after the linears' (it may reuse their
    GEMVs)."""
    slot = PlanSlot(build)
    module.__dict__.setdefault("_glm_loop_plans", []).append(slot)
    return slot


class Fp8Gemv:
    """One DeepGEMM-prepared FP8 linear as a GEMV at `MAX_TOKENS` or fewer.
    `scale` is FP32 blocks of the layer's packed UE8M0 scale parameter."""

    MAX_TOKENS = 2

    def __init__(self, weight: torch.Tensor, scale: torch.Tensor):
        self.weight = weight
        self.source_scale = scale
        n, k = weight.shape
        self.scale = block_scales(scale, n, k)
        self.addresses = (weight.data_ptr(), scale.data_ptr())  # graphs keep them
        self.kinds: set[str] = set()
        self.has_mma = False

    def process_weights_after_loading(self) -> None:
        """Rederive `scale` in place; the weight and scale must not have moved."""
        if (self.weight.data_ptr(), self.source_scale.data_ptr()) != self.addresses:
            raise RuntimeError(
                "GLM Loop GEMV plan: the layer's FP8 weight or scale moved; "
                "captured graphs would read the old storage"
            )
        if self.scale is not self.source_scale:  # else it is the parameter
            n, k = self.weight.shape
            refill_derived(self, "scale", block_scales(self.source_scale, n, k))

    def supports(self, kind: str) -> bool:
        n, k = self.weight.shape
        rows = max(_ROWS[(kind, t)] for t in range(1, self.MAX_TOKENS + 1))
        if kind == "prequant":
            return k % 512 == 0 and n % (WARPS * rows) == 0
        if kind == "silu_down":
            return k == 512 and n % (WARPS * rows) == 0
        return k % (THREADS * PER) == 0 and n % (WARPS * rows) == 0

    def prepare(self, kind: str) -> None:
        """Compile and run every token count once, before graph capture."""
        device = self.weight.device
        k = self.weight.shape[1]
        for tokens in range(1, self.MAX_TOKENS + 1):
            if kind == "prequant":
                x = torch.zeros(tokens, k, dtype=torch.float8_e4m3fn, device=device)
                mn = (tokens + 3) // 4 * 4
                scale = torch.zeros(k // 512 * mn, dtype=torch.int32, device=device)
                self(kind, x, scale.as_strided((tokens, k // 512), (1, mn)))
            else:
                width = 2 * k if kind == "silu_down" else k
                x = torch.zeros(tokens, width, dtype=torch.bfloat16, device=device)
                self(kind, x)

    def handles(self, tokens: int) -> bool:
        n, k = self.weight.shape
        return tokens in MMA_TOKENS or tiles_supported(n, k, tokens)

    def mma(
        self, x: torch.Tensor, x_scale: torch.Tensor, publish: Publish | None = None
    ) -> torch.Tensor:
        """FP8 `x` with DeepGEMM's packed scales at the token counts it
        `handles`; with `publish`, at 3 to 8 tokens and up to
        `MMA_MAX_WEIGHTS`, the rows go to that mailbox and the returned
        tensor is unwritten."""
        n, k = self.weight.shape
        if x.shape[0] in TILE_TOKENS:
            return _mma_tiles(self.weight, self.scale, x, x_scale)
        if n * k > MMA_MAX_WEIGHTS:
            from .skinny import skinny

            return skinny(self.weight, self.scale, x, x_scale)
        return _mma(self.weight, self.scale, x, x_scale, publish)

    def prepare_mma(self) -> None:
        """Compile and run every `MMA_TOKENS` count once, before capture."""
        k = self.weight.shape[1]
        tiled = [t for t in (9, 16, 17, 24, 25, 32) if self.handles(t)]
        for tokens in [*MMA_TOKENS, *tiled]:
            x = torch.zeros(tokens, k, dtype=torch.bfloat16, device=self.weight.device)
            self.mma(*_quant(x))

    def __call__(
        self,
        kind: str,
        x: torch.Tensor,
        *extra: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if out is None:
            out = torch.empty(
                x.shape[0], self.weight.shape[0], dtype=torch.bfloat16, device=x.device
            )
        _launch(kind, self.weight, self.scale, x, *extra, out)
        return out


def _deep_gemm_weight(
    layer: torch.nn.Module,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The DeepGEMM-prepared FP8 weight and scale of `layer`, if it has them."""
    from vllm.models.glm_loop.nvidia.attention import _prequantized_kernel

    kernel = _prequantized_kernel(layer)
    # The GEMVs read 128x128 block scales; MXFP8 weights run on DeepGEMM.
    if kernel is None or layer.weight_block_size != [128, 128]:
        return None
    params = kernel._get_layer_params(layer)
    return params.weight, params.block_scale


# The (N, K) of every low-latency MXFP8 plan, for `prepare_publish`.
_mx_shapes: set[tuple[int, int]] = set()


def prepare_publish(mailbox: Publish) -> None:
    """Compile the low-latency MXFP8 GEMMs that publish into `mailbox` for
    every plan's shape, outside graph capture (`ll_mxfp8.prepare_publish`)."""
    if _mx_shapes:
        from .ll_mxfp8 import prepare_publish as prepare

        for n, k in sorted(_mx_shapes):
            prepare(n, k, mailbox)


def _mx_weight(
    layer: torch.nn.Module,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """The DeepGEMM-prepared MXFP8 weight and packed scales of `layer`, if it
    has them at a shape `ll_mxfp8` has tactics for."""
    from vllm.models.glm_loop.nvidia.attention import _prequantized_kernel

    from .ll_mxfp8 import supported

    kernel = _prequantized_kernel(layer)
    if (
        kernel is None
        or not getattr(kernel, "mxfp8_weight", False)
        or layer.weight_block_size != [1, 32]
    ):
        return None
    params = kernel._get_layer_params(layer)
    weight, scale = params.weight, params.block_scale
    n, k = weight.shape
    if (
        not supported(n, k)
        or weight.stride() != (k, 1)
        or scale.dtype != torch.int32
        or scale.shape != (n, k // GROUP)
        or scale.stride(0) != 1
    ):
        return None
    return weight, scale


# An activation already quantized by the kernel that produced it (the fused
# reduce-scatter + RMSNorm): ``(x, codes, scales, mx)``, taken by the next
# ``linear`` call on that very tensor; ``mx`` marks MXFP8 codes with F8_128x4
# scales, which only the low-latency GEMM (``ll_mxfp8``) reads.
_prequantized: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, bool] | None] = [
    None
]


# `(layer, mailbox, on_published)`: the next `prequant_linear` of `layer` that
# runs as an MMA GEMV multicasts its rows into `mailbox` and hands its
# (unwritten) output to `on_published`.
_publish_into: list[tuple[torch.nn.Module, Any, Any] | None] = [None]


def publish_next(
    layer: torch.nn.Module | None, mailbox: Publish | None = None, on_published=None
) -> None:
    """Set (or, with `layer=None`, clear) `_publish_into`."""
    _publish_into[0] = None if layer is None else (layer, mailbox, on_published)


def _mma_or_publish(
    layer: torch.nn.Module, mma: Fp8Gemv, x: torch.Tensor, x_scale: torch.Tensor
) -> torch.Tensor:
    """`mma.mma(x, x_scale)`, publishing the rows if `publish_next` named
    `layer` and the shape has a publishing kernel."""
    target = _publish_into[0]
    if target is None or target[0] is not layer:
        return mma.mma(x, x_scale)
    _publish_into[0] = None
    n, k = mma.weight.shape
    if x.shape[0] in MMA_TOKENS and n * k <= MMA_MAX_WEIGHTS:
        out = mma.mma(x, x_scale, target[1])
        target[2](out)
        return out
    return mma.mma(x, x_scale)


def _mx_or_publish(
    layer: torch.nn.Module,
    mx: "LowLatencyMxfp8",
    x: torch.Tensor,
    x_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """`mx(x, x_scale)`, publishing the rows if `publish_next` named `layer`.
    Like the boundary that consumes them, on the current stream: a publish is
    part of the collective, so never on a side stream."""
    # F8_128x4 uint8 scales: `x` is the GEMM's own MXFP8 operand.
    run = mx.mm if x_scale is not None and x_scale.dtype == torch.uint8 else mx
    target = _publish_into[0]
    if target is None or target[0] is not layer:
        return run(x, x_scale)
    _publish_into[0] = None
    if (
        not mx.publishes(x.shape[0], target[1])
        and torch.cuda.is_current_stream_capturing()
    ):
        # Not compiled for this mailbox (`prepare_publish`), and compiling
        # would invalidate the capture: the boundary publishes the rows.
        return run(x, x_scale)
    out = run(x, x_scale, target[1])
    target[2](out)
    return out


def set_prequantized(
    x: torch.Tensor, codes: torch.Tensor, scales: torch.Tensor, mx: bool = False
):
    """Hand `x`'s DeepGEMM FP8 codes and packed scales (or, with `mx`, its
    MXFP8 codes and F8_128x4 scales) to the next `linear` of `x`."""
    _prequantized[0] = (x, codes, scales, mx)


def use(layer: torch.nn.Module, *kinds: str) -> None:
    """Run `layer` through the GEMVs of `kinds` (plus the MMA for linear and
    prequant); the model-level post-load hook builds its one plan."""
    slot = layer.__dict__.setdefault("_glm_loop_gemv", PlanSlot(lambda: _build(layer)))
    slot.kinds.update(kinds)


def _build(layer: torch.nn.Module) -> "Fp8Gemv | LowLatencyMxfp8 | None":
    weight = _deep_gemm_weight(layer)
    if weight is None:
        # DeepGEMM MXFP8 linears at small M: the low-latency MXFP8 GEMM (`ll_mxfp8`;
        # 1-32 rows, the attention projections up to 128).
        kinds = layer.__dict__["_glm_loop_gemv"].kinds
        mx = _mx_weight(layer) if kinds & {"linear", "prequant"} else None
        if mx is None:
            return None
        from .ll_mxfp8 import LowLatencyMxfp8

        low_latency = LowLatencyMxfp8(*mx)
        low_latency.prepare()
        _mx_shapes.add((mx[0].shape[0], mx[0].shape[1]))
        return low_latency
    plan = Fp8Gemv(*weight)
    kinds = layer.__dict__["_glm_loop_gemv"].kinds
    plan.kinds = {kind for kind in kinds if plan.supports(kind)}
    for kind in plan.kinds:
        plan.prepare(kind)
    plan.has_mma = bool(kinds & {"linear", "prequant"}) and mma_supported(
        *plan.weight.shape
    )
    if plan.has_mma:
        plan.prepare_mma()
    return plan


def plan(layer: torch.nn.Module, kind: str) -> "Fp8Gemv | None":
    slot = layer.__dict__.get("_glm_loop_gemv")
    gemv = slot.plan if slot is not None else None
    return gemv if isinstance(gemv, Fp8Gemv) and kind in gemv.kinds else None


def mma_plan(layer: torch.nn.Module) -> "Fp8Gemv | None":
    slot = layer.__dict__.get("_glm_loop_gemv")
    gemv = slot.plan if slot is not None else None
    return gemv if isinstance(gemv, Fp8Gemv) and gemv.has_mma else None


def mx_plan(layer: torch.nn.Module) -> "LowLatencyMxfp8 | None":
    slot = layer.__dict__.get("_glm_loop_gemv")
    gemv = slot.plan if slot is not None else None
    return gemv if gemv is not None and not isinstance(gemv, Fp8Gemv) else None


def linear(layer: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    """`layer(x)[0]`, taking the GEMV at a few tokens (no bias: DeepGEMM
    linears here have none)."""
    pending, _prequantized[0] = _prequantized[0], None
    if envs.VLLM_BATCH_INVARIANT:
        return layer(x)[0]
    if (mx := mx_plan(layer)) is not None and mx.handles(x.shape[0]):
        if pending is not None and pending[0] is x:
            # pending[3]: the GEMM's own operand (`ll_mxfp8.MX_INPUTS`)
            return _mx_or_publish(layer, mx, pending[1], pending[2])
        return _mx_or_publish(layer, mx, x.contiguous())
    if pending is not None and pending[3]:
        pending = None  # MXFP8 codes: the BF16 rows take the stock path
    if x.shape[0] in MMA_TOKENS or x.shape[0] in TILE_TOKENS:
        mma = mma_plan(layer)
        if mma is not None and mma.handles(x.shape[0]):
            if pending is not None and pending[0] is x:
                return _mma_or_publish(layer, mma, pending[1], pending[2])
            return _mma_or_publish(layer, mma, *_quant(x.contiguous()))
    few = x.shape[0] <= Fp8Gemv.MAX_TOKENS
    gemv = plan(layer, "linear") if few else None
    # Without a BF16 GEMV (any count above it, or a layer without its plan)
    # the layer quantizes `x` for DeepGEMM: take the boundary's identical codes.
    if pending is not None and pending[0] is x and gemv is None:
        from vllm.models.glm_loop.nvidia.attention import (
            _apply_prequantized,
            _prequantized_kernel,
        )

        kernel = _prequantized_kernel(layer)
        if kernel is not None:
            return _apply_prequantized(layer, kernel, pending[1], pending[2])
        # Norm boundaries also write BF16 rows, which FlashInfer MXFP8 consumes.
    if gemv is not None:
        return gemv("linear", x.contiguous())
    return layer(x)[0]


def prequant_linear(
    layer: torch.nn.Module, kernel: Any, x: torch.Tensor, x_scale: torch.Tensor
) -> torch.Tensor:
    """The DeepGEMM linear `layer` on FP8 `x` with DeepGEMM's packed UE8M0
    `x_scale` (`kernel` is its DeepGEMM kernel), taking the GEMV at a few
    tokens, or the low-latency MXFP8 GEMM. A uint8 `x_scale` marks MXFP8 `x`
    with F8_128x4 scales, which only the latter takes (`ll_mxfp8.MX_INPUTS`)."""
    from vllm.models.glm_loop.nvidia.attention import _apply_prequantized

    mx = mx_plan(layer)
    if x_scale.dtype == torch.uint8:
        assert mx is not None and mx.handles(x.shape[0])
        return mx.mm(x, x_scale)
    if envs.VLLM_BATCH_INVARIANT:
        return _apply_prequantized(layer, kernel, x, x_scale)
    if mx is not None and mx.handles(x.shape[0]):
        return _mx_or_publish(layer, mx, x, x_scale)
    if x.shape[0] in MMA_TOKENS or x.shape[0] in TILE_TOKENS:
        mma = mma_plan(layer)
        if mma is not None and mma.handles(x.shape[0]):
            return _mma_or_publish(layer, mma, x, x_scale)
    gemv = plan(layer, "prequant") if x.shape[0] <= Fp8Gemv.MAX_TOKENS else None
    if gemv is not None:
        return gemv("prequant", x, x_scale)
    return _apply_prequantized(layer, kernel, x, x_scale)


class _HeadKernel:
    """BF16 `out[t, h, :] = x[t, h, :] @ w[h]` for a contiguous `w` of shape
    `[heads, k, n]`, at one or two tokens.

    One CTA per (head, 128 columns); each lane owns four columns and each
    warp (8, or `k / 32` above `k` 256) a slice of `k`. The weight slice
    is loaded before the PDL wait, products and sums are FP32, and the warps'
    partial sums are added in a fixed order through shared memory. `x` and
    `out` are read and written through their (token, head) strides.
    """

    @staticmethod
    def warps(k: int) -> int:
        return max(8, k // 32)

    def __init__(self, heads, k, n, tokens, x_strides, out_strides):
        self.WARPS = self.warps(k)
        assert k % (self.WARPS * 8) == 0 and n % 128 == 0 and self.WARPS <= 32
        self.heads, self.k, self.n, self.tokens = heads, k, n, tokens
        self.x_strides, self.out_strides = x_strides, out_strides
        self.rows = k // self.WARPS
        self.blocks = n // 128
        self.smem = self.WARPS * tokens * 128 * 4

    @cute.jit
    def __call__(
        self, w: cute.Tensor, x: cute.Tensor, out: cute.Tensor, st: cuda.CUstream
    ):
        self.kernel(w, x, out).launch(
            grid=(self.heads * self.blocks, 1, 1), block=(32 * self.WARPS, 1, 1),
            smem=self.smem, stream=st, use_pdl=True,
        )  # fmt: skip

    @cute.kernel
    def kernel(self, w: cute.Tensor, x: cute.Tensor, out: cute.Tensor):
        k, n, tokens, rows = self.k, self.n, self.tokens, self.rows
        allocator = cutlass.memory.SmemAllocator()
        partial = allocator.allocate_array(Float32, self.WARPS * tokens * 128)
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        cta, _, _ = cute.arch.block_idx()
        head = cta // self.blocks
        column = (cta % self.blocks) * 128
        first = warp * rows
        words = cute.make_rmem_tensor(cute.make_layout((rows, 2)), Uint32)
        base = w.iterator + (head * k + first) * n + column + lane * 4
        for r in cutlass.range_constexpr(rows):
            got = load_words(base + r * n, count=2)
            words[r, 0] = got[0]
            words[r, 1] = got[1]

        cute.arch.griddepcontrol_wait()
        cute.arch.griddepcontrol_launch_dependents()
        x_token, x_head = self.x_strides
        for t in cutlass.range_constexpr(tokens):
            values = []
            for c in cutlass.range_constexpr(rows // 8):
                got = load_words(
                    x.iterator + t * x_token + head * x_head + first + c * 8,
                    count=4,
                )
                values += [v for word in got for v in unpack_bf16(word)]
            acc = [Float32(0.0)] * 4
            for r in cutlass.range_constexpr(rows):
                weights = [*unpack_bf16(words[r, 0]), *unpack_bf16(words[r, 1])]
                for c in cutlass.range_constexpr(4):
                    acc[c] = acc[c] + values[r] * weights[c]
            for c in cutlass.range_constexpr(4):
                index = (warp * tokens + t) * 128 + lane * 4 + c
                _store_scale(partial, index, acc[c])
        cute.arch.barrier()

        out_token, out_head = self.out_strides
        if tid < tokens * 128:
            t = tid // 128
            c = tid % 128
            total = Float32(0.0)
            for v in cutlass.range_constexpr(self.WARPS):
                total = total + _load_scale(partial, (v * tokens + t) * 128 + c)
            pointer = out.iterator + t * out_token + head * out_head + column + c
            _store_bf16_if(pointer, total, Uint32(1))


_head_compiled: dict[tuple, Any] = {}


def head_matmul(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    """`out[t, h] = x[t, h] @ w[h]` for `x` `[tokens, heads, k]`,
    contiguous `w` `[heads, k, n]` and `out` `[tokens, heads, n]` (both
    BF16 with a unit last stride), at one or two tokens."""
    tokens, heads, k = x.shape
    n = w.shape[-1]
    key = (heads, k, n, tokens, x.stride()[:2], out.stride()[:2])
    args = tuple(to_cute(t, 16) for t in (w, x, out))
    st = stream(w.device)
    compiled = _head_compiled.get(key)
    if compiled is None:
        kernel = _HeadKernel(heads, k, n, tokens, x.stride()[:2], out.stride()[:2])
        compiled = _head_compiled[key] = cute.compile(kernel, *args, st)
    compiled(*args, st)


def head_matmul_supported(x: torch.Tensor, w: torch.Tensor) -> bool:
    tokens, heads, k = x.shape
    return (
        tokens <= Fp8Gemv.MAX_TOKENS
        and w.is_contiguous()
        and w.shape[:2] == (heads, k)
        and k % (_HeadKernel.warps(k) * 8) == 0
        and _HeadKernel.warps(k) <= 32
        and w.shape[-1] % 128 == 0
        and x.stride(-1) == 1
    )
