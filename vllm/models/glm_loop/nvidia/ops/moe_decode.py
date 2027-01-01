# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DP + EP MoE at decode sizes in one prologue kernel and two collectives.

The stock path runs the router GEMV, a padding mask, the MXFP8 activation
quantization and NCCL-free but separate gather, experts, reduce-scatter and
shared-expert add as ~8 short kernels around the experts. Here one kernel
computes the router logits (padding rows get `PADDING_LOGIT`) and the MXFP8
codes and scales, the one-shot gather and the padding reroute follow, then
TRTLLM-Gen's routed experts, and the one-shot reduce-scatter adds the shared
expert's output (computed on a side stream) before its single rounding.
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Float32, Int32, Int64, Uint32
from flashinfer.quantization.quantization_cute_dsl_utils import (
    INV_FLOAT8_E4M3_MAX,
    bfloat2_hmax_reduce_to_f32,
    bfloat2_max_abs_4,
    bfloat2x4_to_fp8x8_packed,
    float_to_ue8m0_fast,
    ue8m0_to_inv_scale_fast,
)

from vllm.models.glm_loop.nvidia.ops.cutedsl.host import stream
from vllm.models.glm_loop.nvidia.ops.cutedsl.primitives import (
    asm,
)

WARPS = 8
THREADS = 32 * WARPS
MX = 32  # values per MXFP8 scale
MAX_TOKENS = 8


@asm((Uint32,) * 4)
def _load16(address):
    return "ld.global.v4.b32 {$0,$1,$2,$3},[$4];", "=r,=r,=r,=r,l", (address,)


@asm((Uint32,) * 4)
def _load16_weight(address):
    code = "{ .reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol,1.0; "
    code += "ld.global.L1::no_allocate.L2::cache_hint.v4.b32 {$0,$1,$2,$3},[$4],pol; }"
    return code, "=r,=r,=r,=r,l", (address,)


@asm()
def _store8(address, value):
    return "st.global.b64 [$0],$1;", "l,l", (address, value)


@asm()
def _store_u8(address, value):
    return "st.global.u8 [$0],$1;", "l,r", (address, value)


@asm()
def _store_f32(address, value):
    return "st.global.f32 [$0],$1;", "l,f", (address, value)


@asm(Uint32)
def _load_u8(address):
    return "ld.global.u8 $0,[$1];", "=r,l", (address,)


@asm((Float32, Float32))
def _bf16x2(word):
    code = "{ .reg .b32 t; shl.b32 t,$2,16; mov.b32 $0,t; "
    code += "and.b32 t,$2,0xFFFF0000; mov.b32 $1,t; }"
    return code, "=f,=f,r", (word,)


class _Prologue:
    """Router logits `[T, E]` (FP32) of BF16 `x [T, H]` and gate `w [E, H]`,
    and `x`'s MXFP8 codes `[T, H]` and UE8M0 scales `[T, H / 32]`.

    CTA `e` owns expert `e`: its warps split the hidden dim, lane `l` of
    warp `w` holding 16 bytes of the gate row every 512 bytes of the warp's
    slice (loaded before the PDL wait); products are summed in FP32 per lane,
    across the warp, then across the warps through shared memory. Thread `i`
    of the CTAs after the experts' quantizes 32-value group `i` of `x`
    exactly as FlashInfer's `mxfp8_quantize` (linear scale layout).
    """

    def __init__(self, tokens: int, hidden: int, experts: int, padding: float):
        assert hidden % (WARPS * 32 * 8) == 0
        self.tokens, self.hidden, self.experts = tokens, hidden, experts
        self.quant_ctas = -(-tokens * hidden // MX // THREADS)
        self.padding = padding
        self.chunks = hidden // (WARPS * 32 * 8)

    @cute.jit
    def __call__(
        self, x: Int64, w: Int64, mask: Int64, logits: Int64, codes: Int64,
        scales: Int64, st: cuda.CUstream,
    ):  # fmt: skip
        self.kernel(x, w, mask, logits, codes, scales).launch(
            grid=(self.experts + self.quant_ctas, 1, 1), block=(THREADS, 1, 1),
            stream=st,
            use_pdl=True,
        )  # fmt: skip

    @cute.kernel
    def kernel(
        self, x: Int64, w: Int64, mask: Int64, logits: Int64, codes: Int64,
        scales: Int64,
    ):  # fmt: skip
        hidden, tokens, chunks = self.hidden, self.tokens, self.chunks
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        cta, _, _ = cute.arch.block_idx()
        allocator = cutlass.utils.SmemAllocator()
        partial = allocator.allocate_array(
            Float32, WARPS * MAX_TOKENS, byte_alignment=16
        )
        if cta < self.experts:
            expert = cta
            first = warp * chunks * 32 * 8  # this warp's first hidden index
            row = w + (Int64(expert) * hidden + first) * 2
            weights = [
                _load16_weight(row + (c * 32 + lane) * 16) for c in range(chunks)
            ]
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            values = [
                [
                    _load16(x + (Int64(t) * hidden + first + (c * 32 + lane) * 8) * 2)
                    for c in range(chunks)
                ]
                for t in range(tokens)
            ]
            for t in cutlass.range_constexpr(tokens):
                total = Float32(0.0)
                for c in cutlass.range_constexpr(chunks):
                    for i in cutlass.range_constexpr(4):
                        a0, a1 = _bf16x2(values[t][c][i])
                        b0, b1 = _bf16x2(weights[c][i])
                        total = total + a0 * b0 + a1 * b1
                for shift in cutlass.range_constexpr(5):
                    total = total + cute.arch.shuffle_sync_bfly(
                        total, offset=16 >> shift
                    )
                if lane == 0:
                    cute.arch.store((partial + warp * MAX_TOKENS + t).llvm_ptr, total)
            cute.arch.sync_threads()
            if tid < tokens:
                total = Float32(0.0)
                for i in cutlass.range_constexpr(WARPS):
                    total = total + cute.arch.load(
                        (partial + i * MAX_TOKENS + tid).llvm_ptr, Float32
                    )
                if _load_u8(mask + tid) != Uint32(0):
                    total = Float32(self.padding)
                _store_f32(logits + (Int64(tid) * self.experts + expert) * 4, total)
        else:
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            group = (cta - self.experts) * THREADS + tid
            if group < tokens * hidden // MX:
                source = x + Int64(group) * MX * 2
                words = [_load16(source + 16 * j) for j in range(4)]
                peak = Float32(0.0)
                for j in cutlass.range_constexpr(4):
                    peak = cute.arch.fmax(
                        peak, bfloat2_hmax_reduce_to_f32(bfloat2_max_abs_4(*words[j]))
                    )
                exponent = float_to_ue8m0_fast(peak * Float32(INV_FLOAT8_E4M3_MAX))
                inverse = ue8m0_to_inv_scale_fast(exponent)
                for j in cutlass.range_constexpr(4):
                    packed = bfloat2x4_to_fp8x8_packed(*words[j], inverse)
                    _store8(codes + Int64(group) * MX + 8 * j, packed)
                _store_u8(scales + Int64(group), exponent)


@asm(Uint32, pure=True)
def _add_bf16x2(a, b):
    """`a + b` of two BF16 pairs, each sum rounded once (as the stock
    fused add + RMSNorm's residual)."""
    code = "{ .reg .b32 al,ah,bl,bh; .reg .f32 x,y,u,v; "
    code += "shl.b32 al,$1,16; and.b32 ah,$1,0xFFFF0000; "
    code += "shl.b32 bl,$2,16; and.b32 bh,$2,0xFFFF0000; "
    code += "mov.b32 x,al; mov.b32 y,ah; mov.b32 u,bl; mov.b32 v,bh; "
    code += "add.f32 x,x,u; add.f32 y,y,v; cvt.rn.bf16x2.f32 $0,y,x; }"
    return code, "=r,r,r", (a, b)


@asm(Uint32, pure=True)
def _norm_bf16x2(z, gamma, scale):
    """`bf16(z * scale * gamma)` per element of BF16 pairs."""
    code = "{ .reg .b32 zl,zh,gl,gh; .reg .f32 a,b,c,d; "
    code += "shl.b32 zl,$1,16; and.b32 zh,$1,0xFFFF0000; "
    code += "shl.b32 gl,$2,16; and.b32 gh,$2,0xFFFF0000; "
    code += "mov.b32 a,zl; mov.b32 b,zh; mov.b32 c,gl; mov.b32 d,gh; "
    code += "mul.f32 a,a,$3; mul.f32 b,b,$3; mul.f32 a,a,c; mul.f32 b,b,d; "
    code += "cvt.rn.bf16x2.f32 $0,b,a; }"
    return code, "=r,r,r,f", (z, gamma, scale)


@asm(Float32, pure=True)
def _rsqrt(value):
    return "rsqrt.approx.f32 $0,$1;", "=f,f", (value,)


@asm()
def _store16(address, a, b, c, d):
    return "st.global.v4.b32 [$0],{$1,$2,$3,$4};", "l,r,r,r,r", (address, a, b, c, d)


def _sum_squares(words):
    total = Float32(0.0)
    for word in words:
        lo, hi = _bf16x2(word)
        total = total + lo * lo + hi * hi
    return total


class _NormPrologue:
    """`_Prologue` with the stock fused add + RMSNorm in front: from the
    attention output `a` and the residual `r` (BF16 `[T, H]`), the new
    residual `z = a + r` (each sum rounded to BF16), `x = bf16(z * s *
    gamma)` with `s = rsqrt(mean(z^2) + eps)`, then `x`'s router logits
    and MXFP8 codes and scales.

    CTA `e < E` owns expert `e`: its warps split the hidden dim, sum
    `z^2` over their slice for every token and share the sums through
    shared memory, then normalize their slice and take its dot products with
    the gate row (loaded before the PDL wait) as in `_Prologue`. CTA
    `E + t` writes token `t`'s `z`, `x` and MXFP8 codes and scales,
    one 32-value group per thread; it sums `z^2` in its own order, so its
    `x` may differ from the router's in the last BF16 bit.
    """

    def __init__(self, tokens, hidden, experts, padding, eps):
        assert hidden % (WARPS * 32 * 8) == 0 and hidden // MX <= THREADS
        self.tokens, self.hidden, self.experts = tokens, hidden, experts
        self.padding, self.eps = padding, eps
        self.chunks = hidden // (WARPS * 32 * 8)

    @cute.jit
    def __call__(
        self, a: Int64, r: Int64, gamma: Int64, w: Int64, mask: Int64, z_out: Int64,
        x_out: Int64, logits: Int64, codes: Int64, scales: Int64, st: cuda.CUstream,
    ):  # fmt: skip
        self.kernel(a, r, gamma, w, mask, z_out, x_out, logits, codes, scales).launch(
            grid=(self.experts + self.tokens, 1, 1), block=(THREADS, 1, 1),
            stream=st, use_pdl=True,
        )  # fmt: skip

    @cute.kernel
    def kernel(
        self, a: Int64, r: Int64, gamma: Int64, w: Int64, mask: Int64, z_out: Int64,
        x_out: Int64, logits: Int64, codes: Int64, scales: Int64,
    ):  # fmt: skip
        hidden, tokens, chunks = self.hidden, self.tokens, self.chunks
        tid, _, _ = cute.arch.thread_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        lane = cute.arch.lane_idx()
        cta, _, _ = cute.arch.block_idx()
        allocator = cutlass.utils.SmemAllocator()
        partial = allocator.allocate_array(
            Float32, WARPS * MAX_TOKENS, byte_alignment=16
        )
        if cta < self.experts:
            expert = cta
            first = warp * chunks * 32 * 8
            row = w + (Int64(expert) * hidden + first) * 2
            weights = [
                _load16_weight(row + (c * 32 + lane) * 16) for c in range(chunks)
            ]
            gammas = [
                _load16(gamma + (first + (c * 32 + lane) * 8) * 2)
                for c in range(chunks)
            ]
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            offsets = [
                [
                    (Int64(t) * hidden + first + (c * 32 + lane) * 8) * 2
                    for c in range(chunks)
                ]
                for t in range(tokens)
            ]
            loaded = [
                [(_load16(a + o), _load16(r + o)) for o in offsets[t]]
                for t in range(tokens)
            ]
            z = [
                [[_add_bf16x2(av[i], rv[i]) for i in range(4)] for av, rv in loaded[t]]
                for t in range(tokens)
            ]
            for t in cutlass.range_constexpr(tokens):
                total = Float32(0.0)
                for c in cutlass.range_constexpr(chunks):
                    total = total + _sum_squares(z[t][c])
                for shift in cutlass.range_constexpr(5):
                    total = total + cute.arch.shuffle_sync_bfly(
                        total, offset=16 >> shift
                    )
                if lane == 0:
                    cute.arch.store((partial + warp * MAX_TOKENS + t).llvm_ptr, total)
            cute.arch.sync_threads()
            for t in cutlass.range_constexpr(tokens):
                squares = Float32(0.0)
                for i in cutlass.range_constexpr(WARPS):
                    squares = squares + cute.arch.load(
                        (partial + i * MAX_TOKENS + t).llvm_ptr, Float32
                    )
                scale = _rsqrt(squares / Float32(hidden) + Float32(self.eps))
                total = Float32(0.0)
                for c in cutlass.range_constexpr(chunks):
                    for i in cutlass.range_constexpr(4):
                        x0, x1 = _bf16x2(_norm_bf16x2(z[t][c][i], gammas[c][i], scale))
                        w0, w1 = _bf16x2(weights[c][i])
                        total = total + x0 * w0 + x1 * w1
                for shift in cutlass.range_constexpr(5):
                    total = total + cute.arch.shuffle_sync_bfly(
                        total, offset=16 >> shift
                    )
                cute.arch.sync_threads()
                if lane == 0:
                    cute.arch.store((partial + warp * MAX_TOKENS + t).llvm_ptr, total)
                cute.arch.sync_threads()
                if tid == 0:
                    logit = Float32(0.0)
                    for i in cutlass.range_constexpr(WARPS):
                        logit = logit + cute.arch.load(
                            (partial + i * MAX_TOKENS + t).llvm_ptr, Float32
                        )
                    if _load_u8(mask + t) != Uint32(0):
                        logit = Float32(self.padding)
                    _store_f32(logits + (Int64(t) * self.experts + expert) * 4, logit)
        else:
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            token = cta - self.experts
            groups = hidden // MX
            mine = tid < groups
            group_in_row = cutlass.min(tid, Int32(groups - 1))
            offset = (Int64(token) * hidden + group_in_row * MX) * 2
            words = []
            for j in cutlass.range_constexpr(4):
                av, rv = _load16(a + offset + 16 * j), _load16(r + offset + 16 * j)
                zw = [_add_bf16x2(av[i], rv[i]) for i in range(4)]
                if mine:
                    _store16(z_out + offset + 16 * j, *zw)
                words += zw
            total = _sum_squares(words)
            if not mine:
                total = Float32(0.0)
            for shift in cutlass.range_constexpr(5):
                total = total + cute.arch.shuffle_sync_bfly(total, offset=16 >> shift)
            if lane == 0:
                cute.arch.store((partial + warp).llvm_ptr, total)
            cute.arch.sync_threads()
            squares = Float32(0.0)
            for i in cutlass.range_constexpr(WARPS):
                squares = squares + cute.arch.load((partial + i).llvm_ptr, Float32)
            scale = _rsqrt(squares / Float32(hidden) + Float32(self.eps))
            xs = []
            for j in cutlass.range_constexpr(4):
                gv = _load16(gamma + (group_in_row * MX + 8 * j) * 2)
                xw = [_norm_bf16x2(words[4 * j + i], gv[i], scale) for i in range(4)]
                if mine:
                    _store16(x_out + offset + 16 * j, *xw)
                xs.append(xw)
            peak = Float32(0.0)
            for j in cutlass.range_constexpr(4):
                peak = cute.arch.fmax(
                    peak, bfloat2_hmax_reduce_to_f32(bfloat2_max_abs_4(*xs[j]))
                )
            exponent = float_to_ue8m0_fast(peak * Float32(INV_FLOAT8_E4M3_MAX))
            inverse = ue8m0_to_inv_scale_fast(exponent)
            group = Int64(token) * groups + group_in_row
            if mine:
                for j in cutlass.range_constexpr(4):
                    packed = bfloat2x4_to_fp8x8_packed(*xs[j], inverse)
                    _store8(codes + group * MX + 8 * j, packed)
                _store_u8(scales + group, exponent)


_compiled: dict = {}


def prologue(
    x: torch.Tensor, gate_weight: torch.Tensor, padding: torch.Tensor, pad_logit: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """`(logits [T, E] FP32, codes [T, H] FP8, scales [T, H / 32] uint8)` of
    BF16 `x` for the router `gate_weight` (BF16 `[E, H]`); rows where
    the uint8 `padding` is set get `pad_logit` logits."""
    tokens, hidden = x.shape
    experts = gate_weight.shape[0]
    assert x.is_contiguous() and gate_weight.is_contiguous()
    assert (
        x.dtype == gate_weight.dtype == torch.bfloat16 and padding.dtype == torch.uint8
    )
    logits = torch.empty(tokens, experts, dtype=torch.float32, device=x.device)
    codes = torch.empty(tokens, hidden, dtype=torch.float8_e4m3fn, device=x.device)
    scales = torch.empty(tokens, hidden // MX, dtype=torch.uint8, device=x.device)
    args = tuple(
        Int64(t.data_ptr()) for t in (x, gate_weight, padding, logits, codes, scales)
    ) + (stream(x.device),)
    key = (tokens, hidden, experts, pad_logit)
    compiled = _compiled.get(key)
    if compiled is None:
        kernel = _Prologue(tokens, hidden, experts, pad_logit)
        compiled = _compiled[key] = cute.compile(kernel, *args)
    compiled(*args)
    return logits, codes, scales


def supported(tokens: int, hidden: int, experts: int) -> bool:
    return (
        1 <= tokens <= MAX_TOKENS and hidden % 256 == 0 and hidden % (WARPS * 256) == 0
    )


def norm_prologue(
    attn: torch.Tensor,
    residual: torch.Tensor,
    gamma: torch.Tensor,
    eps: float,
    gate_weight: torch.Tensor,
    padding: torch.Tensor,
    pad_logit: float,
) -> tuple[torch.Tensor, ...]:
    """The stock fused add + RMSNorm of `attn` and `residual` followed by
    `prologue`: `(new residual, normed x, logits, codes, scales)`."""
    tokens, hidden = attn.shape
    experts = gate_weight.shape[0]
    for t in (attn, residual, gamma, gate_weight):
        assert t.is_contiguous() and t.dtype == torch.bfloat16
    device = attn.device
    z = torch.empty_like(attn)
    x = torch.empty_like(attn)
    logits = torch.empty(tokens, experts, dtype=torch.float32, device=device)
    codes = torch.empty(tokens, hidden, dtype=torch.float8_e4m3fn, device=device)
    scales = torch.empty(tokens, hidden // MX, dtype=torch.uint8, device=device)
    tensors = (attn, residual, gamma, gate_weight, padding, z, x, logits, codes, scales)
    args = tuple(Int64(t.data_ptr()) for t in tensors) + (stream(device),)
    key = ("norm", tokens, hidden, experts, pad_logit, eps)
    compiled = _compiled.get(key)
    if compiled is None:
        kernel = _NormPrologue(tokens, hidden, experts, pad_logit, eps)
        compiled = _compiled[key] = cute.compile(kernel, *args)
    compiled(*args)
    return z, x, logits, codes, scales
