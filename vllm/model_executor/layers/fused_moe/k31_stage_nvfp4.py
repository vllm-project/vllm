# SPDX-License-Identifier: Apache-2.0
"""PF-TAIL (CuTe DSL): the activation half ("XQ") of the MegaMoE NVFP4 input staging at prefill rows
(K31_PF_STAGE2=1, used by `prepare_megamoe_nvfp4_inputs`).

Bitwise to the Triton `_prepare_megamoe_nvfp4_inputs_kernel` XQ path with a static input scale by construction, per
16-value block of one token row (the stock order of IEEE operations):
  v      = x (BF16 -> FP32), divided by the static scale with div.rn.f32 unless it is exactly 1.0 (x / 1.0 == x);
  s      = max |v| over the block * fp32(1/6) (mul.rn), clamped max(s, 2^-9), min(., 448);
  s8     = E4M3(s) by cvt.rn.satfinite (RNE, as Triton's fp32 -> float8e4nv), sf = FP32(s8) (exact);
  q      = div.rn.f32(v, sf) per value;
  code   = RNE onto the E2M1 grid {0, .5, 1, 1.5, 2, 3, 4, 6} with saturation: cvt.rn.satfinite.e2m1x2.f32 gives the
           stock threshold code exactly (ties 0.25 / 1.25 / 2.5 / 5 down, 0.75 / 1.75 / 3.5 up = RNE on the grid);
           a negative value that rounds to zero keeps the sign bit in hardware (0x8) but code 0 in the stock kernel,
           so nibbles with zero magnitude get their sign cleared;
  bytes  = (even value) | (odd value) << 4; scales one E4M3 byte per block, little-endian four per int32 word.
NaN inputs are outside the contract (the stock kernel's NaN codes are not reproduced). Each lane owns 8 consecutive
values (one 16-B load, one 4-B store), lane pairs share a block (one shfl for the block max). The routing half
(top-k ids / weights, EPLB map and load record) and the L1 / L2 alphas stay in the Triton kernel (XQ_ACT=False)."""
import functools

import torch

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.cute.runtime import make_ptr

UNROLL = 4
THREADS = 256


def _ptx(code, constraints, operands, result, effects, loc=None, ip=None):
    vals = []
    kinds = [c for c in constraints.split(",") if c[:1] not in ("=", "~", "")]
    for kind, v in zip(kinds, operands):
        if hasattr(v, "toint"):
            v = v.toint(loc=loc, ip=ip)
        vals.append(v.ir_value(loc=loc, ip=ip))
    if isinstance(result, tuple):
        ty = llvm.StructType.get_literal([d.mlir_type for d in result])
    else:
        ty = None if result is None else result.mlir_type
    out = llvm.inline_asm(ty, vals, code, constraints, has_side_effects=effects, is_align_stack=False,
                          asm_dialect=llvm.AsmDialect.AD_ATT, loc=loc, ip=ip)
    if result is None:
        return None
    if isinstance(result, tuple):
        return tuple(d(llvm.extractvalue(d.mlir_type, out, [i], loc=loc, ip=ip)) for i, d in enumerate(result))
    return result(out)


@dsl_user_op
def _ld4(ptr, pred, *, loc=None, ip=None):
    code = ("{ .reg .pred p; setp.ne.u32 p, $5, 0; mov.b32 $0, 0; mov.b32 $1, 0; mov.b32 $2, 0; mov.b32 $3, 0; "
            "@p ld.global.nc.v4.b32 {$0, $1, $2, $3}, [$4]; }")
    return _ptx(code, "=r,=r,=r,=r,l,r", (ptr, Uint32(pred)), (Uint32,) * 4, True, loc, ip)


_UNPACK = ("shl.b32 x0, $1, 16; and.b32 x1, $1, 0xFFFF0000; shl.b32 x2, $2, 16; and.b32 x3, $2, 0xFFFF0000; "
           "shl.b32 x4, $3, 16; and.b32 x5, $3, 0xFFFF0000; shl.b32 x6, $4, 16; and.b32 x7, $4, 0xFFFF0000; ")


@dsl_user_op
def _amax8(w0, w1, w2, w3, xs, divx: bool, *, loc=None, ip=None):
    """max |v| of the lane's 8 values (v = x, or div.rn(x, xs)); max is exact in any order."""
    dv = ""
    if divx:
        dv = "".join(f"div.rn.f32 x{i}, x{i}, $5; " for i in range(8))
    code = ("{ .reg .f32 x0, x1, x2, x3, x4, x5, x6, x7; " + _UNPACK + dv +
            "abs.f32 x0, x0; abs.f32 x1, x1; abs.f32 x2, x2; abs.f32 x3, x3; abs.f32 x4, x4; abs.f32 x5, x5; "
            "abs.f32 x6, x6; abs.f32 x7, x7; max.f32 x0, x0, x1; max.f32 x2, x2, x3; max.f32 x4, x4, x5; "
            "max.f32 x6, x6, x7; max.f32 x0, x0, x2; max.f32 x4, x4, x6; max.f32 $0, x0, x4; }")
    return _ptx(code, "=f,r,r,r,r,f", (Uint32(w0), Uint32(w1), Uint32(w2), Uint32(w3), Float32(xs)), Float32,
                False, loc, ip)


@dsl_user_op
def _bfly_max(v, off, *, loc=None, ip=None):
    code = f"{{ .reg .f32 o; shfl.sync.bfly.b32 o, $1, {off}, 31, -1; max.f32 $0, $1, o; }}"
    return _ptx(code, "=f,f", (Float32(v),), Float32, True, loc, ip)


@dsl_user_op
def _block_scale(amax, *, loc=None, ip=None):
    """E4M3 byte of clamp(amax * fp32(1/6), 2^-9, 448) (RNE), its exact FP32 value sf, and the refined reciprocal
    of sf from div.rn.f32's fast path (MUFU.RCP, then fma(r, fma(-sf, r, 1), r))."""
    code = ("{ .reg .f32 s, e; .reg .b16 h; .reg .b32 r; .reg .b16 l16, h16; "
            "mul.rn.f32 s, $3, 0f3E2AAAAB; max.f32 s, s, 0f3B000000; min.f32 s, s, 0f43E00000; "
            "cvt.rn.satfinite.e4m3x2.f32 h, 0f00000000, s; cvt.u32.u16 $0, h; "
            "cvt.rn.f16x2.e4m3x2 r, h; mov.b32 {l16, h16}, r; cvt.f32.f16 $1, l16; "
            "rcp.approx.ftz.f32 s, $1; neg.f32 e, $1; fma.rn.f32 e, e, s, 0f3F800000; fma.rn.f32 $2, s, e, s; }")
    return _ptx(code, "=r,=f,=f,f", (Float32(amax),), (Uint32, Float32, Float32), False, loc, ip)


@dsl_user_op
def _e2m1x8(w0, w1, w2, w3, sf, xs, rcp, divx: bool, fastdiv: bool, *, loc=None, ip=None):
    """8 values -> 4 bytes of packed E2M1 (even value in the low nibble), q = v / sf, -0 codes cleared.
    fastdiv: q by div.rn.f32's fast-path sequence with the block's refined reciprocal shared by its 16 values
    (q0 = v * r, rem = fma(-sf, q0, v), q = fma(r, rem, q0)); it equals div.rn wherever div.rn's FCHK passes
    (normal-range quotients), and elsewhere |q| is far from every E2M1 rounding boundary, so the codes are equal
    (checked exhaustively over BF16 values x E4M3 scales by stage_test.py kind 'exh')."""
    dv = ""
    if divx:
        dv = "".join(f"div.rn.f32 x{i}, x{i}, $6; " for i in range(8))
    if fastdiv:
        q = "neg.f32 ns, $5; " + "".join(
            f"mul.rn.f32 q{i}, x{i}, $7; fma.rn.f32 rm{i}, ns, q{i}, x{i}; fma.rn.f32 x{i}, $7, rm{i}, q{i}; "
            for i in range(8))
    else:
        q = "".join(f"div.rn.f32 x{i}, x{i}, $5; " for i in range(8))
    code = ("{ .reg .f32 x0, x1, x2, x3, x4, x5, x6, x7, ns, q0, q1, q2, q3, q4, q5, q6, q7, rm0, rm1, rm2, rm3, rm4, "
            "rm5, rm6, rm7; .reg .b8 b0, b1, b2, b3; .reg .b32 w, m, t, u; "
            + _UNPACK + dv + q +
            "cvt.rn.satfinite.e2m1x2.f32 b0, x1, x0; cvt.rn.satfinite.e2m1x2.f32 b1, x3, x2; "
            "cvt.rn.satfinite.e2m1x2.f32 b2, x5, x4; cvt.rn.satfinite.e2m1x2.f32 b3, x7, x6; "
            "mov.b32 w, {b0, b1, b2, b3}; "
            "and.b32 m, w, 0x77777777; shr.b32 t, m, 1; or.b32 t, t, m; shr.b32 u, m, 2; or.b32 t, t, u; "
            "and.b32 t, t, 0x11111111; shl.b32 t, t, 3; and.b32 t, t, w; or.b32 $0, m, t; }")
    return _ptx(code, "=r,r,r,r,r,f,f,f", (Uint32(w0), Uint32(w1), Uint32(w2), Uint32(w3), Float32(sf), Float32(xs),
                                          Float32(rcp)), Uint32, False, loc, ip)


@dsl_user_op
def _st1_if(ptr, a, pred, *, loc=None, ip=None):
    code = "{ .reg .pred p; setp.ne.u32 p, $2, 0; @p st.global.u8 [$0], $1; }"
    _ptx(code, "l,r,r,~{memory}", (ptr, Uint32(a), Uint32(pred)), None, True, loc, ip)


@dsl_user_op
def _st4_if(ptr, a, pred, *, loc=None, ip=None):
    code = "{ .reg .pred p; setp.ne.u32 p, $2, 0; @p st.global.b32 [$0], $1; }"
    _ptx(code, "l,r,r,~{memory}", (ptr, Uint32(a), Uint32(pred)), None, True, loc, ip)


class K31StageNvfp4:
    """x [T, hidden] BF16 (compact rows) -> q [T, hidden / 2] uint8 (row stride
    q_stride bytes), sf [T, hidden / 16] E4M3 bytes (row stride sf_stride bytes)."""

    def __init__(self, hidden: int, divx: bool, unroll: int = UNROLL, threads: int = THREADS, fastdiv: bool = True):
        assert hidden % 16 == 0
        self.G = hidden // 8          # lanes per row (8 values each); even since hidden % 16 == 0
        self.divx = divx
        self.fastdiv = fastdiv
        self.unroll = unroll
        self.threads = threads

    @cute.jit
    def __call__(self, x: cute.Tensor, q_ptr: cute.Pointer, sf_ptr: cute.Pointer, q_stride: Int32,
                 sf_stride: Int32, xs: Float32, stream):
        x_ptr = x.iterator
        T = cute.size(x, mode=[0])
        x_stride = Int32(self.G * 8)
        total = T * self.G
        per_cta = self.threads * self.unroll
        grid = (total + per_cta - 1) // per_cta
        self.kernel(x_ptr, q_ptr, sf_ptr, total, x_stride, q_stride, sf_stride, xs).launch(
            grid=(grid, 1, 1), block=(self.threads, 1, 1), stream=stream)

    @cute.kernel
    def kernel(self, x_ptr: cute.Pointer, q_ptr: cute.Pointer, sf_ptr: cute.Pointer, total: Int32, x_stride: Int32,
               q_stride: Int32, sf_stride: Int32, xs: Float32):
        tid, _, _ = cute.arch.thread_idx()
        cta, _, _ = cute.arch.block_idx()
        G = self.G
        base = cta * (self.threads * self.unroll) + tid
        ws = []
        rows = []
        gs = []
        oks = []
        for u in cutlass.range_constexpr(self.unroll):
            i = base + u * self.threads
            ok = Int32(i < total)
            ii = cutlass.min(i, total - 1)
            r = ii // G
            g = ii % G
            ws.append(_ld4(x_ptr + (Int64(r) * Int64(x_stride) + Int64(g * 8)), ok))
            rows.append(r)
            gs.append(g)
            oks.append(ok)
        for u in cutlass.range_constexpr(self.unroll):
            w = ws[u]
            r = rows[u]
            g = gs[u]
            amax = _amax8(w[0], w[1], w[2], w[3], xs, self.divx)
            amax = _bfly_max(amax, 1)
            s8, sf, rcp = _block_scale(amax)
            packed = _e2m1x8(w[0], w[1], w[2], w[3], sf, xs, rcp, self.divx, self.fastdiv)
            _st4_if(q_ptr + (Int64(r) * Int64(q_stride) + Int64(g * 4)), packed, oks[u])
            _st1_if(sf_ptr + (Int64(r) * Int64(sf_stride) + Int64(g // 2)), s8, Int32((oks[u] != 0) & (g % 2 == 0)))


FASTDIV = __import__("os").environ.get("K31_PF_STAGE2_FASTDIV", "1") == "1"


@functools.cache
def _compiled(hidden: int, divx: bool, unroll: int = UNROLL, threads: int = THREADS, fastdiv: bool = True):
    k = K31StageNvfp4(hidden, divx, unroll, threads, fastdiv)
    p = lambda dt, a: make_ptr(dt, 16, cute.AddressSpace.gmem, a)  # noqa: E731
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    x_fake = cute.runtime.make_fake_compact_tensor(cutlass.BFloat16, (cute.sym_int(), hidden), stride_order=(1, 0),
                                                   assumed_align=16)
    return cute.compile(k, x_fake, p(cutlass.Uint8, 4), p(cutlass.Uint8, 1), Int32(1), Int32(1), Float32(1.0), stream,
                        options="--enable-tvm-ffi")


def supported(hidden_states: torch.Tensor, x: torch.Tensor, x_sf: torch.Tensor) -> bool:
    if hidden_states.dtype != torch.bfloat16 or hidden_states.dim() != 2 or hidden_states.stride(1) != 1:
        return False
    H = hidden_states.shape[1]
    if H % 16 or hidden_states.data_ptr() % 16 or hidden_states.stride(0) != H:
        return False
    if x.stride(-1) != 1 or x.data_ptr() % 4 or x.stride(0) % 4 or x.shape[-1] * 2 < H:
        return False
    return x_sf.stride(-1) == 1 and x_sf.element_size() * x_sf.shape[-1] * 16 >= H


def stage_x_nvfp4(hidden_states: torch.Tensor, x: torch.Tensor, x_sf: torch.Tensor, static_x_scale: float,
                  unroll: int = UNROLL, threads: int = THREADS, fastdiv: bool | None = None) -> None:
    """hidden_states [T, H] BF16; x [T, H / 2] (uint8 or any 1-byte view); x_sf [T, H / 64] int32 (four E4M3 per
    word, little-endian) or [T, H / 16] uint8."""
    T, H = hidden_states.shape
    if T == 0:
        return
    import tvm_ffi
    divx = float(static_x_scale) != 1.0
    fn = _compiled(H, divx, unroll, threads, FASTDIV if fastdiv is None else fastdiv)
    xb = x.view(torch.uint8)
    sfb_stride = x_sf.stride(0) * x_sf.element_size()
    with tvm_ffi.use_torch_stream():
        fn(hidden_states, xb.data_ptr(), x_sf.data_ptr(), xb.stride(0), sfb_stride, float(static_x_scale))
