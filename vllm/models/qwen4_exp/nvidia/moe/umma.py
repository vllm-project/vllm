# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inline-PTX tcgen05 helpers for the block-scaled NVFP4 UMMA (M = 128,
K-major operands, E4M3 block scales of 16 elements) on raw smem and TMEM
addresses."""

import functools

import cuda.bindings.driver as cuda
import cutlass.memory
import torch
from cutlass import Int64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from . import ptx

SW_NONE = 0
SW_64B = 4
# TMEM columns of an SM (sm_100, sm_103); the GEMM kernels allocate them all.
TMEM_COLS = 512


@functools.cache
def smem_capacity() -> int:
    """Shared memory one CTA can use on the current device's arch."""
    major, minor = torch.cuda.get_device_capability()
    return cutlass.memory.get_smem_capacity_in_bytes(f"sm_{major}{minor}")


def desc_bits(lbo: int, sbo: int, layout: int) -> int:
    """UMMA shared-memory matrix descriptor (sm100 version 1) without the start
    address, as a signed 64-bit constant."""
    v = ((lbo >> 4) << 16) | ((sbo >> 4) << 32) | (1 << 46) | (layout << 61)
    return v - (1 << 64) if v >= 1 << 63 else v


def instr_desc_nvf4(n: int) -> int:
    """kind::mxf4nvf4 block16: E2M1 A and B, UE4M3 scales, M = 128."""
    return (1 << 7) | (1 << 10) | ((n >> 3) << 17) | (8 << 24)


@dsl_user_op
def ld_acc(taddr, n: int, *, loc=None, ip=None):
    """Warp: `n` f32 columns of its 32 TMEM lanes (as i32 bits)."""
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
    """Device copy of a 3D TMA descriptor of the K-major NVFP4 rows of `w`
    (`[..., rows, K / 2]` bytes): boxes of `chunks_box` 64 B K chunks x
    `rows_box` rows, stored chunk-major with the 64 B swizzle (the UMMA
    SW64 K-major layout, 8-row atoms 512 B apart)."""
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
    if err != cuda.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuTensorMapEncodeTiled failed: {err}")
    words = [int(x) for x in tmap.opaque]
    return torch.tensor(
        [x - (1 << 64) if x >= 1 << 63 else x for x in words],
        dtype=torch.int64,
        device=w.device,
    )
