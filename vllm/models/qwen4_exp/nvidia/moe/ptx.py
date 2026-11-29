# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inline-PTX helpers on raw 64-bit global and 32-bit shared addresses.

The communication kernels address the symmetric buffers of all EP ranks
through raw peer pointers, so they use explicit PTX instead of CuTe tensors.
"""

from cutlass import Float32, Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op


def _i32(x, loc, ip):
    return Int32(x).ir_value(loc=loc, ip=ip)


def _i64(x, loc, ip):
    return Int64(x).ir_value(loc=loc, ip=ip)


def _f32(x, loc, ip):
    return Float32(x).ir_value(loc=loc, ip=ip)


def _asm(ret, args, text, cons, loc, ip):
    return llvm.inline_asm(
        ret, args, text, cons, has_side_effects=True, asm_dialect=0, loc=loc, ip=ip
    )


def _unpack(res, n, loc, ip):
    return [
        Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(n)
    ]


# ----------------------------------------------------------------------------
# Global memory
# ----------------------------------------------------------------------------


@dsl_user_op
def ld_v4(addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_i64(addr, loc, ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        loc,
        ip,
    )
    return _unpack(res, 4, loc, ip)


@dsl_user_op
def ld_v4_pred(addr, pred, *, loc=None, ip=None):
    """`ld_v4` if `pred` != 0, else zeros without a memory access."""
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_i64(addr, loc, ip), _i32(pred, loc, ip)],
        "{ .reg .pred p; setp.ne.b32 p, $5, 0; "
        "mov.b32 $0, 0; mov.b32 $1, 0; mov.b32 $2, 0; mov.b32 $3, 0; "
        "@p ld.global.v4.b32 {$0, $1, $2, $3}, [$4]; }",
        "=r,=r,=r,=r,l,r",
        loc,
        ip,
    )
    return _unpack(res, 4, loc, ip)


@dsl_user_op
def ld_b32(addr, *, loc=None, ip=None):
    return Int32(
        _asm(T.i32(), [_i64(addr, loc, ip)], "ld.global.b32 $0, [$1];", "=r,l", loc, ip)
    )


@dsl_user_op
def ld_b64(addr, *, loc=None, ip=None):
    return Int64(
        _asm(T.i64(), [_i64(addr, loc, ip)], "ld.global.b64 $0, [$1];", "=l,l", loc, ip)
    )


@dsl_user_op
def ld_volatile_b32(addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_i64(addr, loc, ip)],
            "ld.volatile.global.b32 $0, [$1];",
            "=r,l,~{memory}",
            loc,
            ip,
        )
    )


@dsl_user_op
def ld_volatile_b64(addr, *, loc=None, ip=None):
    return Int64(
        _asm(
            T.i64(),
            [_i64(addr, loc, ip)],
            "ld.volatile.global.b64 $0, [$1];",
            "=l,l,~{memory}",
            loc,
            ip,
        )
    )


@dsl_user_op
def st_b32(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(v, loc, ip)],
        "st.global.b32 [$0], $1;",
        "l,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def st_b64(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [_i64(addr, loc, ip), _i64(v, loc, ip)],
        "st.global.b64 [$0], $1;",
        "l,l,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def st_v4(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(
        None,
        [_i64(addr, loc, ip)] + [_i32(x, loc, ip) for x in (a, b, c, d)],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def st_volatile_v4(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(
        None,
        [_i64(addr, loc, ip)] + [_i32(x, loc, ip) for x in (a, b, c, d)],
        "st.volatile.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def ld_volatile_v4_pred(addr, pred, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_i64(addr, loc, ip), _i32(pred, loc, ip)],
        "{ .reg .pred e; setp.ne.b32 e, $5, 0;"
        " mov.b32 $0, 0; mov.b32 $1, 0; mov.b32 $2, 0; mov.b32 $3, 0;"
        " @e ld.volatile.global.v4.b32 {$0, $1, $2, $3}, [$4]; }",
        "=&r,=&r,=&r,=&r,l,r,~{memory}",
        loc,
        ip,
    )
    return _unpack(res, 4, loc, ip)


@dsl_user_op
def st_volatile_v4_pred(addr, pred, v, *, loc=None, ip=None):
    """`pred` != 0: the word `v` into all four words of the 16 B at `addr`."""
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(pred, loc, ip), _i32(v, loc, ip)],
        "{ .reg .pred e; setp.ne.b32 e, $1, 0;"
        " @e st.volatile.global.v4.b32 [$0], {$2, $2, $2, $2}; }",
        "l,r,r,~{memory}",
        loc,
        ip,
    )


def wait_landed(addr, mask, nq: int, qstride: int, nvec: int, vstride: int):
    """Spin until no word of the 16 B vectors `addr + q * qstride + i *
    vstride` (`i < nvec`, for each set bit `q < nq` of `mask`) is the
    sentinel -1: every load of a round is in flight before any check."""
    return _wait_landed(addr, mask, text=_wait_landed_ptx(nq, qstride, nvec, vstride))


def _wait_landed_ptx(nq, qstride, nvec, vstride):
    n = nq * nvec * 4
    t = [f"{{ .reg .pred p, e<{nq}>; .reg .b32 m, v<{n}>;"]
    for q in range(nq):
        t.append(f"and.b32 m, $1, {1 << q}; setp.ne.b32 e{q}, m, 0;")
    t.append("LAB_WAIT:")
    for q in range(nq):
        for i in range(nvec):
            k = 4 * (q * nvec + i)
            regs = ", ".join(f"v{k + j}" for j in range(4))
            t.append(
                f"mov.b32 v{k}, 0; mov.b32 v{k + 1}, 0; mov.b32 v{k + 2}, 0;"
                f" mov.b32 v{k + 3}, 0;"
                f" @e{q} ld.volatile.global.v4.b32 {{{regs}}},"
                f" [$0+{q * qstride + i * vstride}];"
            )
    t.append("setp.eq.b32 p, v0, -1;")
    for k in range(1, n):
        t.append(f"setp.eq.or.b32 p, v{k}, -1, p;")
    t.append("@p bra LAB_WAIT; }")
    return " ".join(t)


@dsl_user_op
def _wait_landed(addr, mask, *, text, loc=None, ip=None):
    args = [_i64(addr, loc, ip), _i32(mask, loc, ip)]
    _asm(None, args, text, "l,r,~{memory}", loc, ip)


def ld_landed(addr, mask, n: int, stride: int, vec: int, sentinel: int):
    """The `n` vectors of `vec` (1, 2 or 4) words at `addr + i * stride`,
    loaded volatile until no word is `sentinel`; vectors whose bit in `mask`
    is clear (`mask` None: none) are zeros without a memory access. Every
    load of a round is in flight before any check."""
    text = _ld_landed_ptx(n, stride, vec, sentinel & 0xFFFFFFFF, mask is not None)
    return _ld_landed(addr, Int32(-1) if mask is None else mask, n * vec, text=text)


def _ld_landed_ptx(n, stride, vec, sentinel, masked):
    nw = n * vec
    sfx = {1: "", 2: ".v2", 4: ".v4"}[vec]
    t = ["{ .reg .pred p;"]
    if masked:
        t.append(f".reg .pred e<{n}>; .reg .b32 m;")
        for i in range(n):
            t.append(f"and.b32 m, ${nw + 1}, {1 << i}; setp.ne.b32 e{i}, m, 0;")
        t.extend(f"mov.b32 ${k}, 0;" for k in range(nw))
    t.append("LAB_LANDED:")
    for i in range(n):
        regs = ", ".join(f"${i * vec + j}" for j in range(vec))
        if vec > 1:
            regs = f"{{{regs}}}"
        guard = f"@e{i} " if masked else ""
        t.append(f"{guard}ld.volatile.global{sfx}.b32 {regs}, [${nw}+{i * stride}];")
    t.append(f"setp.eq.b32 p, $0, {sentinel};")
    for k in range(1, nw):
        t.append(f"setp.eq.or.b32 p, ${k}, {sentinel}, p;")
    t.append("@p bra LAB_LANDED; }")
    return " ".join(t)


@dsl_user_op
def _ld_landed(addr, mask, nw, *, text, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * nw) if nw > 1 else T.i32(),
        [_i64(addr, loc, ip), _i32(mask, loc, ip)],
        text,
        ",".join(["=&r"] * nw) + ",l,r,~{memory}",
        loc,
        ip,
    )
    return _unpack(res, nw, loc, ip) if nw > 1 else [Int32(res)]


@dsl_user_op
def atom_add_gpu(addr, v, *, loc=None, ip=None):
    """Relaxed gpu-scope atomic add, returns the old value."""
    return Int32(
        _asm(
            T.i32(),
            [_i64(addr, loc, ip), _i32(v, loc, ip)],
            "atom.relaxed.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            loc,
            ip,
        )
    )


@dsl_user_op
def atom_add_acq_rel_gpu(addr, v, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_i64(addr, loc, ip), _i32(v, loc, ip)],
            "atom.acq_rel.gpu.global.add.u32 $0, [$1], $2;",
            "=r,l,r,~{memory}",
            loc,
            ip,
        )
    )


@dsl_user_op
def red_relaxed_gpu_add(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(v, loc, ip)],
        "red.relaxed.gpu.global.add.u32 [$0], $1;",
        "l,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def red_relaxed_sys_add(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(v, loc, ip)],
        "red.relaxed.sys.global.add.u32 [$0], $1;",
        "l,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def st_relaxed_sys(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(v, loc, ip)],
        "st.relaxed.sys.global.b32 [$0], $1;",
        "l,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def ld_acquire_gpu(addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_i64(addr, loc, ip)],
            "ld.acquire.gpu.global.b32 $0, [$1];",
            "=r,l,~{memory}",
            loc,
            ip,
        )
    )


@dsl_user_op
def ld_acquire_sys(addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_i64(addr, loc, ip)],
            "ld.acquire.sys.global.b32 $0, [$1];",
            "=r,l,~{memory}",
            loc,
            ip,
        )
    )


@dsl_user_op
def ld_relaxed_sys(addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_i64(addr, loc, ip)],
            "ld.relaxed.sys.global.b32 $0, [$1];",
            "=r,l,~{memory}",
            loc,
            ip,
        )
    )


@dsl_user_op
def fence_acq_rel_sys(*, loc=None, ip=None):
    _asm(None, [], "fence.acq_rel.sys;", "~{memory}", loc, ip)


@dsl_user_op
def fence_acq_rel_gpu(*, loc=None, ip=None):
    _asm(None, [], "fence.acq_rel.gpu;", "~{memory}", loc, ip)


@dsl_user_op
def fence_proxy_async(*, loc=None, ip=None):
    _asm(None, [], "fence.proxy.async;", "~{memory}", loc, ip)


@dsl_user_op
def fence_proxy_async_shared(*, loc=None, ip=None):
    _asm(None, [], "fence.proxy.async.shared::cta;", "~{memory}", loc, ip)


# ----------------------------------------------------------------------------
# Shared memory (32-bit shared-window addresses)
# ----------------------------------------------------------------------------


@dsl_user_op
def sts_v4(addr, a, b, c, d, *, loc=None, ip=None):
    _asm(
        None,
        [_i32(addr, loc, ip)] + [_i32(x, loc, ip) for x in (a, b, c, d)],
        "st.shared.v4.b32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def sts_v2(addr, a, b, *, loc=None, ip=None):
    _asm(
        None,
        [_i32(addr, loc, ip), _i32(a, loc, ip), _i32(b, loc, ip)],
        "st.shared.v2.b32 [$0], {$1, $2};",
        "r,r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def sts_b32(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [_i32(addr, loc, ip), _i32(v, loc, ip)],
        "st.shared.b32 [$0], $1;",
        "r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def sts_u8(addr, v, *, loc=None, ip=None):
    _asm(
        None,
        [_i32(addr, loc, ip), _i32(v, loc, ip)],
        "st.shared.u8 [$0], $1;",
        "r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def lds_v4(addr, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [_i32(addr, loc, ip)],
        "ld.shared.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r,~{memory}",
        loc,
        ip,
    )
    return _unpack(res, 4, loc, ip)


@dsl_user_op
def lds_b32(addr, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_i32(addr, loc, ip)],
            "ld.shared.b32 $0, [$1];",
            "=r,r,~{memory}",
            loc,
            ip,
        )
    )


@dsl_user_op
def atom_add_shared(addr, v, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_i32(addr, loc, ip), _i32(v, loc, ip)],
            "atom.shared.add.u32 $0, [$1], $2;",
            "=r,r,r,~{memory}",
            loc,
            ip,
        )
    )


# ----------------------------------------------------------------------------
# Bulk async copies (TMA engine, non-tensor)
# ----------------------------------------------------------------------------


@dsl_user_op
def bulk_s2g(dst, src_smem, nbytes, *, loc=None, ip=None):
    _asm(
        None,
        [_i64(dst, loc, ip), _i32(src_smem, loc, ip), _i32(nbytes, loc, ip)],
        "cp.async.bulk.global.shared::cta.bulk_group [$0], [$1], $2;",
        "l,r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def bulk_commit(*, loc=None, ip=None):
    _asm(None, [], "cp.async.bulk.commit_group;", "~{memory}", loc, ip)


@dsl_user_op
def bulk_wait_read(n: int, *, loc=None, ip=None):
    _asm(None, [], f"cp.async.bulk.wait_group.read {n};", "~{memory}", loc, ip)


@dsl_user_op
def bulk_wait(n: int, *, loc=None, ip=None):
    _asm(None, [], f"cp.async.bulk.wait_group {n};", "~{memory}", loc, ip)


# createpolicy encoding of an L2 evict-first access (CUTLASS CacheHintSm90).
L2_EVICT_FIRST = 0x12F0000000000000


@dsl_user_op
def bulk_g2s(
    dst_smem, src, nbytes, mbar, evict_first: bool = False, *, loc=None, ip=None
):
    """Bulk copy global -> own smem, completing `nbytes` tx on `mbar`."""
    args = [_i32(dst_smem, loc, ip), _i64(src, loc, ip), _i32(nbytes, loc, ip)]
    args.append(_i32(mbar, loc, ip))
    hint, cons = "", "r,l,r,r"
    if evict_first:
        args.append(_i64(Int64(L2_EVICT_FIRST), loc, ip))
        hint, cons = ".L2::cache_hint", cons + ",l"
    _asm(
        None,
        args,
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
        f"{hint} [$0], [$1], $2, [$3]{', $4' if evict_first else ''};",
        cons + ",~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def bulk_prefetch_l2(addr, nbytes, *, loc=None, ip=None):
    """L2 prefetch hint for `nbytes` (a multiple of 16) from `addr`."""
    _asm(
        None,
        [_i64(addr, loc, ip), _i32(nbytes, loc, ip)],
        "cp.async.bulk.prefetch.L2.global [$0], $1;",
        "l,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def mbar_init(addr, count, *, loc=None, ip=None):
    _asm(
        None,
        [_i32(addr, loc, ip), _i32(count, loc, ip)],
        "mbarrier.init.shared::cta.b64 [$0], $1;",
        "r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def mbar_fence_init(*, loc=None, ip=None):
    _asm(None, [], "fence.mbarrier_init.release.cluster;", "~{memory}", loc, ip)


@dsl_user_op
def mbar_expect_tx(addr, nbytes, *, loc=None, ip=None):
    """Arrive once on `addr` and expect `nbytes` of transactions."""
    _asm(
        None,
        [_i32(addr, loc, ip), _i32(nbytes, loc, ip)],
        "mbarrier.arrive.expect_tx.shared::cta.b64 _, [$0], $1;",
        "r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def mbar_try_wait(addr, parity, *, loc=None, ip=None):
    """1 once the phase with `parity` of `addr` has completed."""
    return Int32(
        _asm(
            T.i32(),
            [_i32(addr, loc, ip), _i32(parity, loc, ip)],
            "{ .reg .pred p; mbarrier.try_wait.parity.shared::cta.b64 p, [$1], $2; "
            "selp.b32 $0, 1, 0, p; }",
            "=r,r,r,~{memory}",
            loc,
            ip,
        )
    )


# ----------------------------------------------------------------------------
# Conversions
# ----------------------------------------------------------------------------


@dsl_user_op
def as_f32(x, *, loc=None, ip=None):
    return Float32(
        _asm(T.f32(), [_i32(x, loc, ip)], "mov.b32 $0, $1;", "=f,r", loc, ip)
    )


def bf16x2_lo(x):
    return as_f32(x << 16)


def bf16x2_hi(x):
    return as_f32(x & Int32(-65536))


@dsl_user_op
def pack_bf16x2(lo, hi, *, loc=None, ip=None):
    return Int32(
        _asm(
            T.i32(),
            [_f32(hi, loc, ip), _f32(lo, loc, ip)],
            "cvt.rn.bf16x2.f32 $0, $1, $2;",
            "=r,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def absmax(a, b, *, loc=None, ip=None):
    """max(|a|, b) for b >= 0."""
    return Float32(
        _asm(
            T.f32(),
            [_f32(a, loc, ip), _f32(b, loc, ip)],
            "{ .reg .f32 t; abs.f32 t, $1; max.f32 $0, t, $2; }",
            "=f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def rcp(x, *, loc=None, ip=None):
    return Float32(
        _asm(T.f32(), [_f32(x, loc, ip)], "rcp.approx.ftz.f32 $0, $1;", "=f,f", loc, ip)
    )


@dsl_user_op
def f32_to_e4m3(x, *, loc=None, ip=None):
    """Saturating round-to-nearest E4M3 byte of x (in the low 8 bits)."""
    return Int32(
        _asm(
            T.i32(),
            [_f32(x, loc, ip)],
            "{ .reg .b16 h; .reg .f32 z; mov.f32 z, 0f00000000;"
            " cvt.rn.satfinite.e4m3x2.f32 h, z, $1; cvt.u32.u16 $0, h; }",
            "=r,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def e4m3_to_f32(b, *, loc=None, ip=None):
    return Float32(
        _asm(
            T.f32(),
            [_i32(b, loc, ip)],
            "{ .reg .b16 h; .reg .b32 r; .reg .f16 lo; .reg .f16 hi;"
            " cvt.u16.u32 h, $1; cvt.rn.f16x2.e4m3x2 r, h; mov.b32 {lo, hi}, r;"
            " cvt.f32.f16 $0, lo; }",
            "=f,r",
            loc,
            ip,
        )
    )


@dsl_user_op
def f32x8_to_e2m1x8(v0, v1, v2, v3, v4, v5, v6, v7, *, loc=None, ip=None):
    """Pack 8 floats into 8 E2M1 nibbles; element 0 in the lowest nibble."""
    return Int32(
        _asm(
            T.i32(),
            [_f32(v, loc, ip) for v in (v0, v1, v2, v3, v4, v5, v6, v7)],
            "{ .reg .b8 b0; .reg .b8 b1; .reg .b8 b2; .reg .b8 b3;"
            " cvt.rn.satfinite.e2m1x2.f32 b0, $2, $1;"
            " cvt.rn.satfinite.e2m1x2.f32 b1, $4, $3;"
            " cvt.rn.satfinite.e2m1x2.f32 b2, $6, $5;"
            " cvt.rn.satfinite.e2m1x2.f32 b3, $8, $7;"
            " mov.b32 $0, {b0, b1, b2, b3}; }",
            "=r,f,f,f,f,f,f,f,f",
            loc,
            ip,
        )
    )
