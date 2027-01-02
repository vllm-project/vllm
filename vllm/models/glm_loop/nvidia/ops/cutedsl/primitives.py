# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Copy of Kimi K3's
`vllm/models/kimi_k3/nvidia/specialized_decode/cutedsl/common/primitives.py`.

Inline-PTX, memory, synchronization and math helpers of the decode kernels."""

import math
from functools import partial, wraps

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.experimental import primitives as nvvm


def ptx(assembly, constraints, operands=(), result=None, *, effects, loc=None, ip=None):
    """One verbatim asm block; a tuple `result` (even a 1-tuple) returns a tuple."""
    if isinstance(result, tuple) and len(result) == 1:
        args = (assembly, constraints, operands, result[0])
        return (ptx(*args, effects=effects, loc=loc, ip=ip),)
    if result is None:
        ir_type = None
    elif isinstance(result, tuple):
        ir_type = llvm.StructType.get_literal([dtype.mlir_type for dtype in result])
    else:
        ir_type = result.mlir_type
    value = llvm.inline_asm(
        ir_type,
        [operand.ir_value(loc=loc, ip=ip) for operand in operands],
        assembly,
        constraints,
        has_side_effects=effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    if result is None:
        return None
    if isinstance(result, tuple):
        return tuple(
            dtype(llvm.extractvalue(dtype.mlir_type, value, [i], loc=loc, ip=ip))
            for i, dtype in enumerate(result)
        )
    return result(value)


def asm(result=None, *, pure=False):
    """`f(*args) -> (code, constraints, operands[, result, pure])` as one inline-PTX
    op. Pointer operands pass their address: 32-bit for "r" (shared), 64-bit for "l"."""

    def wrap(fn):
        @dsl_user_op
        @wraps(fn)
        def op(*args, loc=None, ip=None, **kwargs):
            code, constraints, operands, *rest = fn(*args, **kwargs)
            res, fx = (*rest, pure)[:2] if rest else (result, pure)
            kinds = [c for c in constraints.split(",") if c[:1] not in ("=", "~", "")]
            values = []
            for kind, v in zip(kinds, operands):
                if hasattr(v, "toint"):
                    v = v.toint(loc=loc, ip=ip)
                    v = Int32(v) if kind == "r" else v
                values.append(v)
            return ptx(code, constraints, values, res, effects=not fx, loc=loc, ip=ip)

        return op

    return wrap


def _vector(count, first=0):
    """(".vN", "{$first,...}") of an N-word access; ("", "$first") for one word."""
    names = ",".join(f"${first + i}" for i in range(count))
    return (f".v{count}", "{" + names + "}") if count > 1 else ("", names)


div_rn = partial(cute.math.div, rounding=cute.math.RoundingMode.NEAREST_EVEN)


@asm(Float32, pure=True)
def add_rn(a, b):
    return "add.rn.f32 $0,$1,$2;", "=f,f,f", (Float32(a), Float32(b))


@asm(Float32, pure=True)
def routing_add(a: Float32, b: Float32):
    return "add.ftz.f32 $0,$1,$2;", "=f,f,f", (a, b)


@asm(Float32, pure=True)
def sigmoid_reciprocal(denominator: Float32, *, fast_math):
    """1 / (1 + exp(-x)) from its denominator: an approximate divide with `fast_math`,
    else the approximate reciprocal refined by two IEEE FMAs (out-of-range: div.rn)."""
    if fast_math:
        return "div.approx.ftz.f32 $0, 0f3f800000, $1;", "=f,f", (denominator,)
    code = (
        "{\n.reg .f32 r,error,neg_error; .reg .b32 bits; .reg .pred regular;\n"
        "mov.b32 bits,$1; add.u32 bits,bits,0x01800000; and.b32 bits,bits,0x7f800000;\n"
        "setp.gt.u32 regular,bits,0x01ffffff; rcp.approx.ftz.f32 r,$1;\n"
        "fma.rn.f32 error,$1,r,0fbf800000; neg.f32 neg_error,error;\n"
        "fma.rn.f32 $0,r,neg_error,r; @!regular div.rn.f32 $0,0f3f800000,$1;\n}"
    )
    return code, "=f,f", (denominator,)


@cute.jit
def sigmoid(value: Float32, fast_math: cutlass.Constexpr = None):
    """1 / (1 + exp(-x)); correctly rounded when `fast_math` is None."""
    if cutlass.const_expr(fast_math is None):
        result = div_rn(Float32(1), Float32(1) + cute.math.exp(-value, fastmath=False))
    else:
        denominator = Float32(1) + cute.math.exp(-value, fastmath=True)
        result = sigmoid_reciprocal(denominator, fast_math=fast_math)
    return result


@asm(Float32, pure=True)
def routing_sigmoid(value: Float32):
    code = "{ .reg .f32 h,t; mul.ftz.f32 h,$1,0f3f000000; tanh.approx.f32 t,h; "
    code += "fma.rn.ftz.f32 $0,t,0f3f000000,0f3f000000; }"
    return code, "=f,f", (value,)


@asm(Float32, pure=True)
def routing_weight(score: Float32, total: Float32, scale: Float32, *, renorm=True):
    code = "mul.ftz.f32 $0,$3,$1;"
    if renorm:
        code = (
            "{ .reg .f32 n,d; mul.ftz.f32 n,$3,$1; "
            "add.ftz.f32 d,0f1e3ce508,$2; div.approx.ftz.f32 $0,n,d; }"
        )
    return code, "=f,f,f,f", (score, total, scale)


@asm(Float32, pure=True)
def rcp_rn(x: Float32):
    return "rcp.rn.f32 $0,$1;", "=f,f", (Float32(x),)


def bits_float(bits):
    return Float32(llvm.bitcast(T.f32(), Uint32(bits).ir_value()))


def float_bits(value: Float32) -> Int32:
    return Int32(llvm.bitcast(T.i32(), value.ir_value()))


@asm((Float32, Float32), pure=True)
def unpack_bf16(word: Uint32):
    return "shl.b32 $0,$2,16; and.b32 $1,$2,0xffff0000;", "=f,=f,r", (word,)


@asm(Uint32, pure=True)
def pack_pair(low, high, *, policy="plain"):
    """BF16x2 of (low, high); `policy=None` is the bare conversion."""
    code = "cvt.rn.bf16x2.f32 $0,$2,$1; "
    if policy == "stage":
        # NaN halves become canonical, so no word is the 0xffffffff staging sentinel.
        code += (
            "and.b32 bits,$0,0x7fff; setp.gt.u32 p,bits,0x7f80; "
            "@p and.b32 $0,$0,0xffff0000; @p or.b32 $0,$0,0x7fc0; "
            "and.b32 bits,$0,0x7fff0000; setp.gt.u32 p,bits,0x7f800000; "
            "@p and.b32 $0,$0,0xffff; @p or.b32 $0,$0,0x7fc00000; "
        )
    if policy == "latent":
        # Negative BF16 zero is the downstream mailbox's unpublished sentinel.
        code += (
            "and.b32 bits,$0,0xffff; setp.eq.u32 p,bits,0x8000; "
            "@p and.b32 $0,$0,0xffff0000; shr.u32 bits,$0,16; "
            "setp.eq.u32 p,bits,0x8000; @p and.b32 $0,$0,0xffff; "
        )
    if policy is not None:
        code = "{ .reg .b32 bits; .reg .pred p; " + code + "}"
    return code, "=r,f,f", (Float32(low), Float32(high))


@asm(Uint32, pure=True)
def pack_fp8(values):
    code = "{ .reg .b16 lo,hi; cvt.rn.satfinite.e4m3x2.f32 lo,$2,$1; "
    code += "cvt.rn.satfinite.e4m3x2.f32 hi,$4,$3; mov.b32 $0,{lo,hi}; }"
    return code, "=r,f,f,f,f", values


@cute.jit
def mx_exponent(amax: Float32):
    """E8M0 scale of an MXFP8 block: amax's exponent minus 8, plus one when its
    mantissa exceeds 448's (1.75), as the trtllm-gen MoE FC1 epilogue and FlashInfer's
    mxfp8_quantize round it."""
    bits = Uint32(float_bits(amax))
    e = Int32(bits >> 23)
    result = Int32(0)
    if e != 0:
        result = min(max(e - 8 + Int32(bits & 8388607 > 6291456), 0), 254)
    return result


@cute.jit
def mx_rescale(scale: Int32):
    e = 254 - scale
    return bits_float(Uint32(e) << 23) if e >= 1 else Float32(0)


@asm(Uint32, pure=True)
def redux(value, op="min"):
    return f"redux.sync.{op}.u32 $0,$1,0xffffffff;", "=r,r", (Uint32(value),)


def warp_max_abs(value):
    return bits_float(redux(float_bits(abs(value)), "max"))


@asm((Float32,) * 4, pure=True)
def mma(a, b, accumulator, *, fp8=False, bf16=False):
    """m16n8k16 (FP8: k32) mma.sync."""
    kind = "e4m3" if fp8 else "bf16" if bf16 else "f16"
    code = f"mma.sync.aligned.m16n8k{32 if fp8 else 16}.row.col.f32.{kind}.{kind}.f32 "
    code += "{$0,$1,$2,$3},{$4,$5,$6,$7},{$8,$9},{$10,$11,$12,$13};"
    return code, "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f", (*a, *b, *accumulator)


def mma_into(acc, a, b, **kwargs):
    """`acc += a @ b` with one `mma`; `acc` is a four-element register view."""
    result = mma(a, b, tuple(acc[k] for k in range(4)), **kwargs)
    for k in range(4):
        acc[k] = result[k]


@asm()
def ldmatrix(pointer, *, trans=False, count=4):
    """`count` 8x8 b16 shared matrices; lanes 8i..8i+7 address matrix i's rows."""
    names = ",".join(f"${i}" for i in range(count))
    code = f"ldmatrix.sync.aligned.m8n8.x{count}{'.trans' * trans}.shared.b16 "
    code += f"{{{names}}},[${count}];"
    constraints = ",".join(["=r"] * count + ["r"])
    return code, constraints, (pointer,), (Uint32,) * count


def shared_address(pointer):
    return Uint32(pointer.toint())


def view(base, offset, dtype, shape, stride=None):
    """`dtype` tensor at byte `offset` of pointer `base`."""
    pointer = cute.recast_ptr(base + offset, dtype=dtype)
    return cute.make_tensor(pointer, cute.make_layout(shape, stride=stride))


def zeros(shape, dtype):
    tensor = cute.make_rmem_tensor(shape, dtype)
    tensor.fill(0)
    return tensor


def alloc(allocator, dtype, shape, align=16):
    """Row-major `shape` tensor from a `SmemAllocator`."""
    stride = None
    if isinstance(shape, tuple):
        stride = tuple(math.prod(shape[i + 1 :]) for i in range(len(shape)))
    layout = cute.make_layout(shape, stride=stride)
    return allocator.allocate_tensor(dtype, layout, align)


@asm()
def load_words(
    pointer,
    *,
    count=2,
    shared=False,
    evict_first=False,
    mutable=False,
    volatile=False,
    scope=None,
    cache_policy="cg",
    word_type="b32",
    result_type=Uint32,
):
    """`count` words (a tuple); `scope` is a relaxed load at that scope.
    `mutable` (a side-effecting load) for data written during the step (activations,
    tables, refills). Only static weights use `evict_first`."""
    space = "global" + (f".{cache_policy}" if cache_policy else "")
    if shared:
        space = "shared"
    if volatile:
        space = "volatile.global"
    if scope:
        space = f"relaxed.{scope}.global"
    policy = hint = tail = ""
    if evict_first:
        assert not shared
        space = "global.nc.L1::no_allocate"
        policy = ".reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
        hint, tail = ".L2::cache_hint", ", pol"
    vector, registers = _vector(count)
    address = f"[${count}]{tail}"
    code = f"{{ {policy}ld.{space}{hint}{vector}.{word_type} {registers}, {address}; }}"
    constraints = ["=f" if result_type is Float32 else "=r"] * count
    constraints += ["r" if shared else "l"] + (["~{memory}"] if scope else [])
    # Shared data is written by other threads between reads: never pure.
    pure = not (shared or mutable or volatile or scope)
    return code, ",".join(constraints), (pointer,), (result_type,) * count, pure


smem_words = partial(load_words, count=4, shared=True, mutable=True)


@asm()
def load_bf16x8(pointer, *, shared=False, mutable=False):
    opcode = "ld.shared.v4.b32" if shared else "ld.global.cg.v4.b32"
    # Shifting BF16 bits into the high FP32 half preserves values exactly.
    code = "{ .reg .b32 x<4>; " + opcode + " {x0,x1,x2,x3}, [$8]; "
    for j in range(4):
        code += f"shl.b32 ${2 * j}, x{j}, 16; and.b32 ${2 * j + 1}, x{j}, 0xffff0000; "
    constraints = ",".join(["=f"] * 8 + ["r" if shared else "l"])
    return code + "}", constraints, (pointer,), (Float32,) * 8, not (shared or mutable)


@asm()
def load_vector(pointer, *, cache="cg"):
    """`cache` "weight": a streaming L2 evict_first load of static weights; else
    `ld.global.<cache>`. Side-effecting in every mode."""
    opcode, policy, tail = "ld.global." + cache, "", ""
    if cache == "weight":
        policy = ".reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol,1.0; "
        opcode = "ld.global.L1::no_allocate.L2::cache_hint.L2::256B"
        tail = ",pol"
    if cache == "volatile":
        opcode = "ld.volatile.global"
    code = "{ " + policy + opcode + ".v4.b32 {$0,$1,$2,$3},[$4]" + tail + "; }"
    clobber = ",~{memory}" if cache == "volatile" else ""
    return code, "=r,=r,=r,=r,l" + clobber, (pointer,), (Uint32,) * 4


@asm()
def store_words(pointer, words, *, shared=False, scope=None):
    """`scope` is a relaxed global store at that scope."""
    vector, registers = _vector(len(words), 1)
    if shared:
        # Other threads read it: a memory side effect, like the global stores.
        space, constraints = (
            f"shared{vector}.b32",
            "r" + ",r" * len(words) + ",~{memory}",
        )
    else:
        space = (
            f"relaxed.{scope}.global{vector}.u32" if scope else f"global{vector}.b32"
        )
        constraints = "l" + ",r" * len(words) + ",~{memory}"
        words = tuple(Uint32(v) for v in words)
    return f"st.{space} [$0], {registers};", constraints, (pointer, *words)


store_shared_words = partial(store_words, shared=True)


@asm()
def copy_g2s(dst, src, size=16, barrier=None, *, evict_first=False):
    """16-byte cp.async, or a static/dynamic `size` bulk copy on `barrier`."""
    operands = [dst, src]
    policy = hint = tail = ""
    if evict_first:
        policy = ".reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol, 1.0; "
        hint, tail = ".L2::cache_hint", ", pol"
    if barrier is None:
        assert size == 16
        code = f"cp.async.cg.shared.global{hint} [$0], [$1], 16{tail};"
    else:
        operands.append(barrier)
        if not isinstance(size, int):
            operands.append(size)
            size = "$3"
        code = (
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
            f"{hint} [$0], [$1], {size}, [$2]{tail};"
        )
    constraints = ",".join(["r", "l"] + ["r"] * (len(operands) - 2))
    return "{ " + policy + code + " }", constraints, operands


@asm()
def copy_bulk(dst, src, barrier, size):
    code = "{ .reg .b64 p; createpolicy.fractional.L2::evict_first.b64 p,1.0; "
    code += "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
    code += ".L2::cache_hint [$0],[$1],$3,[$2],p; }"
    return code, "r,l,r,r,~{memory}", (dst, src, barrier, Int32(size))


@asm()
def copy_s2cluster(dst, src, barrier, peer, *, size):
    code = "{ .reg .b32 dst,bar; mapa.shared::cluster.u32 dst,$0,$3; "
    code += "mapa.shared::cluster.u32 bar,$2,$3; cp.async.bulk.shared::cluster"
    code += f".shared::cta.mbarrier::complete_tx::bytes [dst],[$1],{size},[bar]; }}"
    return code, "r,r,r,r", (dst, src, barrier, Int32(peer))


@asm()
def load_tma3(dst, descriptor, barrier, row, chunk):
    code = "{ .reg .b64 pol; createpolicy.fractional.L2::evict_first.b64 pol,1.0; "
    code += "cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier"
    code += "::complete_tx::bytes.L2::cache_hint [$0],[$1,{0,$3,$4}],[$2],pol; }"
    return code, "r,l,r,r,r", (dst, descriptor, barrier, Int32(row), Int32(chunk))


@asm()
def acquire_tensormap_asm(pointer):
    """`acquire_tensormap` as one asm block on the unfolded address."""
    code = "fence.proxy.tensormap::generic.acquire.sys [$0],128; "
    return code + "prefetch.tensormap [$0];", "l", (pointer,)


@asm(Int32)
def try_wait(barrier, phase=0, *, test=False, scope="cluster"):
    """Acquire parity probe at `scope` ("cluster", or "cta" when every arrival is
    CTA-local); `test` is the non-blocking probe of phase 0."""
    op, parity = ("test_wait", "0") if test else ("try_wait", "$2")
    code = f"{{ .reg .pred p; mbarrier.{op}.parity.acquire.{scope}.shared::cta.b64 "
    code += f"p,[$1],{parity}; selp.u32 $0,1,0,p; }}"
    if test:
        return code, "=r,r", (barrier,)
    return code, "=r,r,r,~{memory}", (barrier, Int32(phase))


@cute.jit
def wait(barrier, phase=0, test: cutlass.Constexpr[bool] = False, scope="cluster"):
    done = try_wait(barrier, phase, test=test, scope=scope)
    while done == 0:
        done = try_wait(barrier, phase, test=test, scope=scope)


@cute.jit
def smem_desc(pointer: cute.Pointer, swizzle: cutlass.Constexpr[bool]):
    address = shared_address(pointer)
    value = Uint64((address & 262143) >> 4) | Uint64(1) << 46
    if cutlass.const_expr(swizzle):
        value |= Uint64(1) << 16 | Uint64(64) << 32 | Uint64(2) << 61
    else:
        value |= Uint64(8) << 32
    return value


def fence_tmem(*, before=False):
    nvvm.tcgen05_fence("before_thread_sync" if before else "after_thread_sync")


def wait_tmem(barrier, phase=0, scope="cluster"):
    """`wait`, then order later tcgen05 operations after it."""
    wait(barrier, phase, scope=scope)
    fence_tmem()


@asm()
def free_tmem(address, columns):
    code = f"tcgen05.dealloc.cta_group::1.sync.aligned.b32 $0,{columns};"
    return code, "r", (Uint32(address),)


@cute.jit
def release_tmem(tmem, columns: cutlass.Constexpr[int], warp, owner):
    """CTA teardown: warp `owner` frees the TMEM after every tcgen05 operation."""
    fence_tmem(before=True)
    cute.arch.sync_threads()
    if warp == owner:
        fence_tmem()
        free_tmem(tmem, columns)


@asm()
def load_tmem(address, count=1):
    """`count` FP32 TMEM columns of this lane, waiting for the load."""
    registers = ",".join(f"${i}" for i in range(count))
    code = f"tcgen05.ld.sync.aligned.32x32b.x{count}.b32 {{{registers}}},[${count}]; "
    code += "tcgen05.wait::ld.sync.aligned;"
    constraints = ",".join(["=f"] * count + ["r", "~{memory}"])
    result = Float32 if count == 1 else (Float32,) * count
    return code, constraints, (Uint32(address),), result
