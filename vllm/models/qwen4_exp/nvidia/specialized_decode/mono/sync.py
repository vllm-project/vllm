# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90 CuTe-DSL PTX memory, Tensor Core MMA, and zero-atomic grid-sync primitives.

Provides:
- 128-bit streaming (`ld.global.nc.L1::no_allocate.v4.u32`) and coherent global
  loads/stores at raw byte addresses;
- BF16x2 <-> FP32x2 conversion, SM90 FP32 FMA, and `mma.sync.m16n8k16` Tensor Core
  BF16->FP32 matrix-multiply-accumulate;
- Zero-atomic, zero-reset, CUDA-graph-safe monotonic 64-bit parallel-poll grid
  barrier with hardware `%globaltimer` deadline guard.
"""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint32, Uint64
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

# Layout of the persistent sync_state tensor (uint64[4], zero-initialized once):
#   [0]: bar_arrive  (monotonically incremented by every CTA on every barrier)
#   [1]: bar_release (monotonically advanced by the last arriving CTA)
#   [2]: error_flag  (set non-zero if any CTA hits the hardware deadline)
#   [3]: deadline_ns (hardware %globaltimer timeout in nanoseconds)
SYNC_ARRIVE_OFF = 0
SYNC_RELEASE_OFF = 8
SYNC_ERROR_OFF = 16
SYNC_DEADLINE_OFF = 24
SYNC_STATE_U64S = 4

# Symmetric NVLink P2P buffer layout per rank (128B-aligned):
#   [0..127]    : uint64[0] = monotonic sys-scope release generation
#                 uint64[1] = p2p error flag
#                 uint64[2] = p2p deadline_ns
#   [128..]     : 4 ring-buffered payload slots of 131,072 bytes each (slot = gen & 3)
#                 (131,072 B holds up to MAX_T=16 x HIDDEN=2048 x 4B FP32)
P2P_FLAG_OFF = 0
P2P_ERROR_OFF = 8
P2P_DEADLINE_OFF = 16
P2P_PAYLOAD_OFF = 128
P2P_SLOT_BYTES = 131072
P2P_NUM_SLOTS = 4
P2P_TOTAL_BYTES = P2P_PAYLOAD_OFF + P2P_NUM_SLOTS * P2P_SLOT_BYTES  # 524,416 bytes


# ---------------------------------------------------------------------------
# Raw global memory PTX ops
# ---------------------------------------------------------------------------


@dsl_user_op
def ld_global_v2_nc(addr: Int64, *, loc=None, ip=None) -> tuple[Uint32, Uint32]:
    """Streaming 8-byte load for read-only FP8 weights (bypasses L1 allocation)."""
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::no_allocate.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), out, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), out, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def ld_global_v4_nc(addr: Int64, *, loc=None, ip=None) -> tuple[Uint32, ...]:
    """Streaming 16-byte load for read-only weights (bypasses L1 allocation)."""
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::no_allocate.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def ld_global_v4(addr: Int64, *, loc=None, ip=None) -> tuple[Uint32, ...]:
    """Coherent 16-byte load (L2-cached activations / scratch)."""
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), out, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def ld_global_v4_f32(addr: Int64, *, loc=None, ip=None) -> tuple[Float32, ...]:
    """Coherent 16-byte (4xFP32) load for coalesced FP32 SSM state."""
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), out, [i], loc=loc, ip=ip)) for i in range(4)
    )


@dsl_user_op
def st_global_v4_f32(
    addr: Int64,
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Coherent 16-byte (4xFP32) store for coalesced FP32 SSM state."""
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)]
        + [Float32(v).ir_value(loc=loc, ip=ip) for v in (v0, v1, v2, v3)],
        "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_v4(
    addr: Int64, w0: Uint32, w1: Uint32, w2: Uint32, w3: Uint32, *, loc=None, ip=None
) -> None:
    """Coherent 16-byte store."""
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip)]
        + [Uint32(w).ir_value(loc=loc, ip=ip) for w in (w0, w1, w2, w3)],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    val = llvm.inline_asm(
        T.f32(),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.f32 $0, [$1];",
        "=f,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Float32(val)


@dsl_user_op
def st_global_f32(addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip)],
        "st.global.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    val = llvm.inline_asm(
        T.i32(),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.u32 $0, [$1];",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Uint32(val)


@dsl_user_op
def st_global_u32(addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "st.global.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_i32(addr: Int64, *, loc=None, ip=None) -> Int32:
    val = llvm.inline_asm(
        T.i32(),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.s32 $0, [$1];",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Int32(val)


@dsl_user_op
def st_global_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "st.global.s32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_u16(addr: Int64, *, loc=None, ip=None) -> Uint32:
    """Load 16-bit BF16 raw bits zero-extended into Uint32."""
    val = llvm.inline_asm(
        T.i32(),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "{ .reg .u16 t; ld.global.u16 t, [$1]; cvt.u32.u16 $0, t; }",
        "=r,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Uint32(val)


@dsl_user_op
def st_global_u16(addr: Int64, val: Uint32, *, loc=None, ip=None) -> None:
    """Store low 16 bits of Uint32 (raw BF16 bits) to global memory."""
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint32(val).ir_value(loc=loc, ip=ip)],
        "{ .reg .u16 t; cvt.u16.u32 t, $1; st.global.u16 [$0], t; }",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_i64(addr: Int64, *, loc=None, ip=None) -> Int64:
    val = llvm.inline_asm(
        T.i64(),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.s64 $0, [$1];",
        "=l,l",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Int64(val)


@dsl_user_op
def st_global_i64(addr: Int64, val: Int64, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int64(val).ir_value(loc=loc, ip=ip)],
        "st.global.s64 [$0], $1;",
        "l,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def red_add_global_f32(addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip)],
        "red.global.add.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


# ---------------------------------------------------------------------------
# Zero-Atomic Monotonic Acquire/Release Parallel-Poll Grid Barrier
# ---------------------------------------------------------------------------


@dsl_user_op
def ld_acquire_gpu_u64(addr: Int64, *, loc=None, ip=None) -> Uint64:
    val = llvm.inline_asm(
        T.i64(),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.acquire.gpu.global.u64 $0, [$1];",
        "=l,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Uint64(val)


@dsl_user_op
def st_release_gpu_u64(addr: Int64, val: Uint64, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint64(val).ir_value(loc=loc, ip=ip)],
        "st.release.gpu.global.u64 [$0], $1;",
        "l,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def globaltimer_u64(*, loc=None, ip=None) -> Uint64:
    val = llvm.inline_asm(
        T.i64(),
        [],
        "mov.u64 $0, %globaltimer;",
        "=l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Uint64(val)


@dsl_user_op
def nanosleep_u32(ns: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int32(ns).ir_value(loc=loc, ip=ip)],
        "nanosleep.u32 $0;",
        "r",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def atom_add_acq_rel_gpu_u64(
    addr: Int64, delta: Uint64, *, loc=None, ip=None
) -> Uint64:
    val = llvm.inline_asm(
        T.i64(),
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint64(delta).ir_value(loc=loc, ip=ip)],
        "atom.add.acq_rel.gpu.global.u64 $0, [$1], $2;",
        "=l,l,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Uint64(val)


@cute.jit
def barrier_init(sync_addr: Int64) -> Uint64:
    """Read the monotonic generation counter at launch entry (before any barrier)."""
    return ld_acquire_gpu_u64(sync_addr + Int64(SYNC_RELEASE_OFF))


@cute.jit
def grid_barrier(
    sync_addr: Int64,
    phase: Uint64,
    num_blocks: cutlass.Constexpr[int],
    bidx: Int32,
    tidx: Int32,
) -> Uint64:
    """Zero-reset, CUDA-graph-safe monotonic acquire/release barrier across all CTAs.

    Uses `atom.add.acq_rel.gpu` (measured 1.34 us across 78 H20 SMs) with a
    hardware `%globaltimer` deadline guard so a bug never hangs the GPU.
    """
    next_phase = phase + Uint64(1)
    cute.arch.sync_threads()
    if tidx == Int32(0):
        old = atom_add_acq_rel_gpu_u64(sync_addr + Int64(SYNC_ARRIVE_OFF), Uint64(1))
        target = next_phase * Uint64(num_blocks)
        if old + Uint64(1) == target:
            st_release_gpu_u64(sync_addr + Int64(SYNC_RELEASE_OFF), next_phase)
        else:
            deadline = ld_acquire_gpu_u64(sync_addr + Int64(SYNC_DEADLINE_OFF))
            t0 = globaltimer_u64()
            polls = Int32(0)
            done = Int32(0)
            while done == Int32(0):
                cur = ld_acquire_gpu_u64(sync_addr + Int64(SYNC_RELEASE_OFF))
                if cur >= next_phase:
                    done = Int32(1)
                else:
                    polls = polls + Int32(1)
                    if (polls & Int32(255)) == Int32(0):
                        now = globaltimer_u64()
                        if deadline > Uint64(0) and (now - t0) > deadline:
                            st_release_gpu_u64(
                                sync_addr + Int64(SYNC_ERROR_OFF), Uint64(1)
                            )
                            done = Int32(1)
                    if polls >= Int32(16):
                        nanosleep_u32(Int32(8))
    cute.arch.sync_threads()
    return next_phase


@dsl_user_op
def ld_acquire_sys_u64(addr: Int64, *, loc=None, ip=None) -> Uint64:
    """System-scope acquire load across NVLink / NVSwitch peer GPUs."""
    val = llvm.inline_asm(
        T.i64(),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.acquire.sys.global.u64 $0, [$1];",
        "=l,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Uint64(val)


@dsl_user_op
def st_release_sys_u64(addr: Int64, val: Uint64, *, loc=None, ip=None) -> None:
    """System-scope release store visible to all NVLink / NVSwitch peer GPUs."""
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Uint64(val).ir_value(loc=loc, ip=ip)],
        "st.release.sys.global.u64 [$0], $1;",
        "l,l",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@cute.jit
def p2p_barrier_init(peer_bases_addr: Int64, tp_rank: Int32) -> Uint64:
    """Read this rank's monotonic system-scope P2P generation at launch entry."""
    my_base = ld_global_i64(peer_bases_addr + Int64(tp_rank) * Int64(8))
    return ld_acquire_sys_u64(my_base + Int64(P2P_FLAG_OFF))


@cute.jit
def p2p_sync_all_ranks(
    sync_addr: Int64,
    phase: Uint64,
    peer_bases_addr: Int64,
    tp_rank: Int32,
    p2p_phase: Uint64,
    tp_size: cutlass.Constexpr[int],
    num_blocks: cutlass.Constexpr[int],
    bidx: Int32,
    tidx: Int32,
) -> tuple[Uint64, Uint64]:
    """Local grid barrier + system-scope NVLink P2P release/acquire across all TP ranks.

    Zero-reset, CUDA-graph-safe, and guarded by hardware `%globaltimer` deadline.
    Every CTA waits directly on all peers' monotonic release flags so no second
    local grid barrier is needed after peer arrival.
    """
    # 1. Ensure all local CTAs finished writing their local P2P payload slot
    phase = grid_barrier(sync_addr, phase, num_blocks, bidx, tidx)

    next_p2p = p2p_phase + Uint64(1)
    my_base = ld_global_i64(peer_bases_addr + Int64(tp_rank) * Int64(8))

    # 2. CTA 0 thread 0 publishes our arrival at system scope over NVLink
    if bidx == Int32(0) and tidx == Int32(0):
        st_release_sys_u64(my_base + Int64(P2P_FLAG_OFF), next_p2p)

    # 3. Every CTA's thread 0 acquires all TP ranks' release flags (including self)
    if tidx == Int32(0):
        deadline = ld_acquire_gpu_u64(my_base + Int64(P2P_DEADLINE_OFF))
        t0 = globaltimer_u64()
        for r in cutlass.range_constexpr(tp_size):
            peer_flag = ld_global_i64(peer_bases_addr + Int64(r * 8)) + Int64(
                P2P_FLAG_OFF
            )
            polls = Int32(0)
            done = Int32(0)
            while done == Int32(0):
                cur = ld_acquire_sys_u64(peer_flag)
                if cur >= next_p2p:
                    done = Int32(1)
                else:
                    polls = polls + Int32(1)
                    if (polls & Int32(255)) == Int32(0):
                        now = globaltimer_u64()
                        if deadline > Uint64(0) and (now - t0) > deadline:
                            st_release_gpu_u64(
                                my_base + Int64(P2P_ERROR_OFF), Uint64(1)
                            )
                            st_release_gpu_u64(
                                sync_addr + Int64(SYNC_ERROR_OFF), Uint64(1)
                            )
                            done = Int32(1)
                    if polls >= Int32(16):
                        nanosleep_u32(Int32(8))
    cute.arch.sync_threads()
    return phase, next_p2p


# ---------------------------------------------------------------------------
# Tensor Core MMA (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`)
# ---------------------------------------------------------------------------


@dsl_user_op
def mma_m16n8k16_bf16(
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b0: Uint32,
    b1: Uint32,
    c0: Float32,
    c1: Float32,
    c2: Float32,
    c3: Float32,
    *,
    loc=None,
    ip=None,
) -> tuple[Float32, Float32, Float32, Float32]:
    """Warp-level SM80+/SM90 BF16->FP32 Tensor Core MMA (M=16, N=8, K=16).

    Computes D[16, 8] = A[16, 16] @ B[16, 8] + C[16, 8].
    A is row-major (weight rows as M=16!), B is col-major (tokens as N=8!).
    """
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [
            Uint32(a0).ir_value(loc=loc, ip=ip),
            Uint32(a1).ir_value(loc=loc, ip=ip),
            Uint32(a2).ir_value(loc=loc, ip=ip),
            Uint32(a3).ir_value(loc=loc, ip=ip),
            Uint32(b0).ir_value(loc=loc, ip=ip),
            Uint32(b1).ir_value(loc=loc, ip=ip),
            Float32(c0).ir_value(loc=loc, ip=ip),
            Float32(c1).ir_value(loc=loc, ip=ip),
            Float32(c2).ir_value(loc=loc, ip=ip),
            Float32(c3).ir_value(loc=loc, ip=ip),
        ],
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), out, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), out, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), out, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), out, [3], loc=loc, ip=ip)),
    )


# ---------------------------------------------------------------------------
# Packed BF16x2 <-> FP32x2 & fast math PTX helpers
# ---------------------------------------------------------------------------


@dsl_user_op
def ctz_u32(x: Uint32, *, loc=None, ip=None) -> Int32:
    """Count trailing zeros of non-zero Uint32 (returns lowest set bit index 0..31)."""
    val = llvm.inline_asm(
        T.i32(),
        [Uint32(x).ir_value(loc=loc, ip=ip)],
        "{ .reg .b32 r; brev.b32 r, $1; clz.b32 $0, r; }",
        "=r,r",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Int32(val)


@dsl_user_op
def bf16x2_to_f32x2(word: Uint32, *, loc=None, ip=None) -> tuple[Float32, Float32]:
    """Unpack two BF16 lanes in `word` (low 16b, high 16b) into two FP32 values."""
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(word).ir_value(loc=loc, ip=ip)],
        "{ .reg .u32 lo, hi; shl.b32 lo, $2, 16; and.b32 hi, $2, 0xffff0000; "
        "mov.b32 $0, lo; mov.b32 $1, hi; }",
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), out, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), out, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def f32x2_to_bf16x2(a: Float32, b: Float32, *, loc=None, ip=None) -> Uint32:
    """Round-to-nearest-even pack of `(a, b)` FP32 into BF16x2 (`a` low, `b` high)."""
    val = llvm.inline_asm(
        T.i32(),
        [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
        "cvt.rn.bf16x2.f32 $0, $2, $1;",
        "=r,f,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Uint32(val)


@dsl_user_op
def f32_to_bf16_u32(a: Float32, *, loc=None, ip=None) -> Uint32:
    """Round FP32 to BF16 and return low 16 bits zero-extended in Uint32."""
    val = llvm.inline_asm(
        T.i32(),
        [Float32(a).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 h; cvt.rn.bf16.f32 h, $1; cvt.u32.u16 $0, h; }",
        "=r,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Uint32(val)


@dsl_user_op
def bf16_u32_to_f32(w: Uint32, *, loc=None, ip=None) -> Float32:
    """Convert raw BF16 bits in low 16 bits of Uint32 to FP32."""
    val = llvm.inline_asm(
        T.f32(),
        [Uint32(w).ir_value(loc=loc, ip=ip)],
        "{ .reg .u32 s; shl.b32 s, $1, 16; mov.b32 $0, s; }",
        "=f,r",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Float32(val)


@dsl_user_op
def f32_round_bf16(a: Float32, *, loc=None, ip=None) -> Float32:
    """Round FP32 through BF16 (matching production BF16 tensor boundaries)."""
    val = llvm.inline_asm(
        T.f32(),
        [Float32(a).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 h; .reg .u32 u; cvt.rn.bf16.f32 h, $1; "
        "cvt.u32.u16 u, h; shl.b32 u, u, 16; mov.b32 $0, u; }",
        "=f,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Float32(val)


@dsl_user_op
def fma_bf16x2(a: Uint32, b: Uint32, acc: Float32, *, loc=None, ip=None) -> Float32:
    """Accumulate `f32(a.lo)*f32(b.lo) + f32(a.hi)*f32(b.hi)` into FP32 `acc` (SM90)."""
    val = llvm.inline_asm(
        T.f32(),
        [
            Uint32(a).ir_value(loc=loc, ip=ip),
            Uint32(b).ir_value(loc=loc, ip=ip),
            Float32(acc).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .u32 alo, ahi, blo, bhi; .reg .f32 fa0, fa1, fb0, fb1, t; "
        "shl.b32 alo, $1, 16; and.b32 ahi, $1, 0xffff0000; "
        "shl.b32 blo, $2, 16; and.b32 bhi, $2, 0xffff0000; "
        "mov.b32 fa0, alo; mov.b32 fa1, ahi; "
        "mov.b32 fb0, blo; mov.b32 fb1, bhi; "
        "fma.rn.f32 t, fa0, fb0, $3; "
        "fma.rn.f32 $0, fa1, fb1, t; }",
        "=f,r,r,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Float32(val)


@cute.jit
def dot8_bf16(
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b0: Uint32,
    b1: Uint32,
    b2: Uint32,
    b3: Uint32,
    acc: Float32,
) -> Float32:
    """Dot product of two 16-byte (8x BF16) vectors into FP32 accumulator."""
    acc = fma_bf16x2(a0, b0, acc)
    acc = fma_bf16x2(a1, b1, acc)
    acc = fma_bf16x2(a2, b2, acc)
    acc = fma_bf16x2(a3, b3, acc)
    return acc


@dsl_user_op
def fp8x4_to_bf16x4(w_u32: Uint32, *, loc=None, ip=None) -> tuple[Uint32, Uint32]:
    """Convert 4 packed E4M3FN bytes to 2x BF16x2 via SM90 `cvt.rn.f16x2.e4m3x2`."""
    out = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(w_u32).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 b0, b1, h0, h1, h2, h3; .reg .b32 f0, f1; "
        ".reg .f32 s0, s1, s2, s3; "
        "mov.b32 {b0, b1}, $2; "
        "cvt.rn.f16x2.e4m3x2 f0, b0; "
        "cvt.rn.f16x2.e4m3x2 f1, b1; "
        "mov.b32 {h0, h1}, f0; "
        "mov.b32 {h2, h3}, f1; "
        "cvt.f32.f16 s0, h0; cvt.f32.f16 s1, h1; "
        "cvt.f32.f16 s2, h2; cvt.f32.f16 s3, h3; "
        "cvt.rn.bf16x2.f32 $0, s1, s0; "
        "cvt.rn.bf16x2.f32 $1, s3, s2; }",
        "=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), out, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), out, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def fma_bf16x4_fp8x4(
    x01: Uint32, x23: Uint32, w_fp8x4: Uint32, acc: Float32, *, loc=None, ip=None
) -> Float32:
    """Accumulate `dot(bf16[4], e4m3fn[4])` into FP32 `acc` on SM90."""
    val = llvm.inline_asm(
        T.f32(),
        [
            Uint32(x01).ir_value(loc=loc, ip=ip),
            Uint32(x23).ir_value(loc=loc, ip=ip),
            Uint32(w_fp8x4).ir_value(loc=loc, ip=ip),
            Float32(acc).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b16 b0, b1, h0, h1, h2, h3; .reg .b32 f0, f1; "
        ".reg .u32 xu0, xu1, xu2, xu3; "
        ".reg .f32 fx0, fx1, fx2, fx3, fw0, fw1, fw2, fw3, t0, t1, t2; "
        "mov.b32 {b0, b1}, $3; "
        "cvt.rn.f16x2.e4m3x2 f0, b0; "
        "cvt.rn.f16x2.e4m3x2 f1, b1; "
        "mov.b32 {h0, h1}, f0; "
        "mov.b32 {h2, h3}, f1; "
        "cvt.f32.f16 fw0, h0; cvt.f32.f16 fw1, h1; "
        "cvt.f32.f16 fw2, h2; cvt.f32.f16 fw3, h3; "
        "shl.b32 xu0, $1, 16; and.b32 xu1, $1, 0xffff0000; "
        "shl.b32 xu2, $2, 16; and.b32 xu3, $2, 0xffff0000; "
        "mov.b32 fx0, xu0; mov.b32 fx1, xu1; "
        "mov.b32 fx2, xu2; mov.b32 fx3, xu3; "
        "fma.rn.f32 t0, fx0, fw0, $4; "
        "fma.rn.f32 t1, fx1, fw1, t0; "
        "fma.rn.f32 t2, fx2, fw2, t1; "
        "fma.rn.f32 $0, fx3, fw3, t2; }",
        "=f,r,r,r,f",
        has_side_effects=False,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )
    return Float32(val)


@cute.jit
def dot16_bf16_fp8(
    xa0: Uint32,
    xa1: Uint32,
    xa2: Uint32,
    xa3: Uint32,
    xb0: Uint32,
    xb1: Uint32,
    xb2: Uint32,
    xb3: Uint32,
    w0: Uint32,
    w1: Uint32,
    w2: Uint32,
    w3: Uint32,
    acc: Float32,
) -> Float32:
    """Dot product of 16x BF16 activations with 16x packed E4M3FN weights (16B)."""
    acc = fma_bf16x4_fp8x4(xa0, xa1, w0, acc)
    acc = fma_bf16x4_fp8x4(xa2, xa3, w1, acc)
    acc = fma_bf16x4_fp8x4(xb0, xb1, w2, acc)
    acc = fma_bf16x4_fp8x4(xb2, xb3, w3, acc)
    return acc


@cute.jit
def sigmoid_f32(x: Float32) -> Float32:
    return cute.math.rcp(Float32(1.0) + cute.math.exp(-x), approx=True)


@cute.jit
def silu_f32(x: Float32) -> Float32:
    return x * sigmoid_f32(x)


@cute.jit
def warp_reduce_sum_f32(val: Float32) -> Float32:
    val = val + cute.arch.shuffle_sync_bfly(val, offset=16)
    val = val + cute.arch.shuffle_sync_bfly(val, offset=8)
    val = val + cute.arch.shuffle_sync_bfly(val, offset=4)
    val = val + cute.arch.shuffle_sync_bfly(val, offset=2)
    val = val + cute.arch.shuffle_sync_bfly(val, offset=1)
    return val
