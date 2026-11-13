# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inline-PTX tcgen05 helpers for the block-scaled NVFP4 UMMA (M = 128,
K-major operands, E4M3 block scales of 16 elements) on raw smem and TMEM
addresses."""

import cuda.bindings.driver as cuda
from cutlass import Int32, Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from .. import ptx

SW_NONE = 0
SW_64B = 4


def desc_bits(lbo: int, sbo: int, layout: int) -> int:
    """UMMA shared-memory matrix descriptor (sm100 version 1) without the start
    address, as a signed 64-bit constant."""
    v = ((lbo >> 4) << 16) | ((sbo >> 4) << 32) | (1 << 46) | (layout << 61)
    return v - (1 << 64) if v >= 1 << 63 else v


def smem_desc(addr, bits: int):
    """Descriptor of the matrix at smem address ``addr`` (16 B aligned)."""
    return Int64(addr >> 4) + Int64(bits)


def instr_desc_nvf4(n: int) -> int:
    """kind::mxf4nvf4 block16: E2M1 A and B, UE4M3 scales, M = 128."""
    return (1 << 7) | (1 << 10) | ((n >> 3) << 17) | (8 << 24)


@dsl_user_op
def tmem_alloc(dst_smem, ncols: int, *, loc=None, ip=None):
    ptx._asm(
        None,
        [ptx._i32(dst_smem, loc, ip)],
        f"tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [$0], {ncols};"
        " tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;",
        "r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def tmem_dealloc(taddr, ncols: int, *, loc=None, ip=None):
    ptx._asm(
        None,
        [ptx._i32(taddr, loc, ip)],
        f"tcgen05.dealloc.cta_group::1.sync.aligned.b32 $0, {ncols};",
        "r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def cp_sf(taddr, sdesc, *, loc=None, ip=None):
    """One 512 B scale atom (32 lanes x 16 B) to 4 TMEM columns of all four
    lane quarters."""
    ptx._asm(
        None,
        [ptx._i32(taddr, loc, ip), ptx._i64(sdesc, loc, ip)],
        "tcgen05.cp.cta_group::1.32x128b.warpx4 [$0], $1;",
        "r,l,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def mma_nvf4(d, adesc, bdesc, idesc, sfa, sfb, acc, *, loc=None, ip=None):
    ptx._asm(
        None,
        [ptx._i32(d, loc, ip), ptx._i64(adesc, loc, ip), ptx._i64(bdesc, loc, ip)]
        + [ptx._i32(v, loc, ip) for v in (idesc, acc, sfa, sfb)],
        "{ .reg .pred p; setp.ne.b32 p, $4, 0;"
        " tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16"
        " [$0], $1, $2, $3, [$5], [$6], p; }",
        "r,l,l,r,r,r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def commit(mbar, *, loc=None, ip=None):
    """Arrive on ``mbar`` once this thread's prior tcgen05 ops completed."""
    ptx._asm(
        None,
        [ptx._i32(mbar, loc, ip)],
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [$0];",
        "r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def fence_before(*, loc=None, ip=None):
    ptx._asm(None, [], "tcgen05.fence::before_thread_sync;", "~{memory}", loc, ip)


@dsl_user_op
def fence_after(*, loc=None, ip=None):
    ptx._asm(None, [], "tcgen05.fence::after_thread_sync;", "~{memory}", loc, ip)


@dsl_user_op
def ld_acc(taddr, n: int, *, loc=None, ip=None):
    """Warp: ``n`` f32 columns of its 32 TMEM lanes (as i32 bits)."""
    regs = ", ".join(f"${i}" for i in range(n))
    res = ptx._asm(
        llvm.StructType.get_literal([T.i32()] * n),
        [ptx._i32(taddr, loc, ip)],
        f"tcgen05.ld.sync.aligned.32x32b.x{n}.b32 {{{regs}}}, [${n}];"
        " tcgen05.wait::ld.sync.aligned;",
        ",".join(["=r"] * n + ["r", "~{memory}"]),
        loc,
        ip,
    )
    return ptx._unpack(res, n, loc, ip)


# createpolicy encoding of an L2 evict-first access (CUTLASS CacheHintSm90).
L2_EVICT_FIRST = 0x12F0000000000000


@dsl_user_op
def tma_3d(dst, tmap, x, y, z, mbar, evict_first: bool, *, loc=None, ip=None):
    args = [ptx._i32(dst, loc, ip), ptx._i64(tmap, loc, ip)]
    args += [ptx._i32(v, loc, ip) for v in (x, y, z, mbar)]
    hint, cons = "", "r,l,r,r,r,r"
    if evict_first:
        args.append(ptx._i64(Int64(L2_EVICT_FIRST), loc, ip))
        hint, cons = ".L2::cache_hint", cons + ",l"
    ptx._asm(
        None,
        args,
        "cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes"
        f"{hint} [$0], [$1, {{$2, $3, $4}}], [$5]{', $6' if evict_first else ''};",
        cons + ",~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def prefetch_3d(tmap, y, z, *, loc=None, ip=None):
    """L2 prefetch of the box at (0, ``y``, ``z``) of a 3D TMA descriptor."""
    ptx._asm(
        None,
        [ptx._i64(tmap, loc, ip)] + [ptx._i32(v, loc, ip) for v in (Int32(0), y, z)],
        "cp.async.bulk.prefetch.tensor.3d.L2.global.tile [$0, {$1, $2, $3}];",
        "l,r,r,r,~{memory}",
        loc,
        ip,
    )


@dsl_user_op
def bulk_g2s(dst, src, nbytes, mbar, evict_first: bool, *, loc=None, ip=None):
    args = [ptx._i32(dst, loc, ip), ptx._i64(src, loc, ip)]
    args += [ptx._i32(nbytes, loc, ip), ptx._i32(mbar, loc, ip)]
    hint, cons = "", "r,l,r,r"
    if evict_first:
        args.append(ptx._i64(Int64(L2_EVICT_FIRST), loc, ip))
        hint, cons = ".L2::cache_hint", cons + ",l"
    ptx._asm(
        None,
        args,
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
        f"{hint} [$0], [$1], $2, [$3]{', $4' if evict_first else ''};",
        cons + ",~{memory}",
        loc,
        ip,
    )


def sw64_tensor_map(w, rows_box: int, chunks_box: int):
    """Device copy of a 3D TMA descriptor of the K-major NVFP4 rows of ``w``
    (``[..., rows, K / 2]`` bytes): boxes of ``chunks_box`` 64 B K chunks x
    ``rows_box`` rows, stored chunk-major with the 64 B swizzle (the UMMA
    SW64 K-major layout, 8-row atoms 512 B apart)."""
    import torch

    kb = w.shape[-1]
    rows = w.numel() // kb
    err, tmap = cuda.cuTensorMapEncodeTiled(
        cuda.CUtensorMapDataType.CU_TENSOR_MAP_DATA_TYPE_UINT8,
        3,
        w.data_ptr(),
        [cuda.cuuint64_t(64), cuda.cuuint64_t(rows), cuda.cuuint64_t(kb // 64)],
        [cuda.cuuint64_t(kb), cuda.cuuint64_t(64)],
        [cuda.cuuint32_t(64), cuda.cuuint32_t(rows_box), cuda.cuuint32_t(chunks_box)],
        [cuda.cuuint32_t(1)] * 3,
        cuda.CUtensorMapInterleave.CU_TENSOR_MAP_INTERLEAVE_NONE,
        cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_64B,
        cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        cuda.CUtensorMapFloatOOBfill.CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
    )
    assert err == cuda.CUresult.CUDA_SUCCESS, err
    words = [int(x) for x in tmap.opaque]
    return torch.tensor(
        [x - (1 << 64) if x >= 1 << 63 else x for x in words],
        dtype=torch.int64,
        device=w.device,
    )
