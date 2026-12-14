# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The Ergo attention front for decode batches (1 <= M <= 64) in one launch:
the QKV projection (split-K BF16 GEMM, mma.sync, FP32 accumulate), the
per-head RMS norm with its FP32 weight, the interleaved RoPE of sliding
layers (none on global layers), the q store and the paged K/V insert. It
writes what the projection GEMM, `fused_qk_norm_rope` and the stock K/V
insert write, up to the GEMM's summation order; q goes to its own
contiguous [M, HQ * 128] buffer and k, v only to the cache.

Structure: Muse Spark's QKV front (`cutedsl/attention/qkv_front.py`) at
head_dim 128. A cluster of 8 CTAs computes one head: two 64-column halves,
each split 4 ways over K. Its TMA producer and mma.sync consumer warps run
unchanged; every CTA sends its partial of token t to the owner CTA (rank
t % 8) with st.async, and the owner sums each half's 4 partials in fixed
order, rounds to BF16 and runs the epilogue (one warp per token, 4 columns
per lane, as `fused_qk_norm_rope` reads them).

Cache: [pages, HKV, P, 256] with K | V per slot (FlashInfer HND), BF16 or
FP8 E4M3 stored times 1 / k_scale and 1 / v_scale, saturated; P a power of
two, given at run time.

PDL: before griddepcontrol.wait only weights are read; every warp waits
before it reads x, positions or slots and before any global store.
"""

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass.cute.runtime import make_fake_stream
from cutlass.experimental.cuda import (
    TensorMap,
    TensorMapFloatOOBFill,
    TensorMapL2Promotion,
    TensorMapSwizzle,
    create_tensor_map_tiled,
)

from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.attention import (
    qkv_front as muse,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.host import (
    assert_not_capturing,
    fp32,
    on_device,
)
from vllm.models.muse_spark.nvidia.specialized_decode.cutedsl.common.primitives import (  # noqa: E501
    add_rn,
    bf16x2_to_f32x2,
    fence_mbarrier_init_cluster,
    fma_rn,
    fms_rn,
    load_global_nc_f32_address,
    load_global_s64_address,
    load_shared_f32x4_address,
    map_shared_address_to_peer,
    mbarrier_arrive_expect_tx_address,
    mbarrier_init_address,
    mbarrier_wait_cluster_address,
    mul_rn,
    pack_bf16x2_rn,
    quant_e4m3x2,
    rsqrt_approx_f32,
    store_async_cluster_f32x2,
    store_global_u32_address,
    store_global_u32x2,
    tma_load_2d,
)

HEAD_DIM = 128
HALF = muse.HEAD_DIM  # the columns of one CTA: Muse's head
HIDDEN = muse.HIDDEN
MAX_TOKENS = muse.MAX_TOKENS
SPLITS = 4  # K split of each half
CLUSTER = 2 * SPLITS
STAGES = muse.DEEP_STAGES
MAX_ROWS = 64  # 8 column tiles, the widest variant built and tested
KINDS = ("bf16", "fp8")


class QkvFrontKernel(muse.QkvFrontKernel):
    """One variant: `tiles` 8-token column tiles and the cache format `kind`.
    Reuses Muse's `produce` and `consume`, which read the attributes set
    here."""

    def __init__(self, tiles: int, kind: str) -> None:
        assert 1 <= tiles <= MAX_ROWS // 8 and kind in KINDS
        self.tiles, self.kind = tiles, kind
        # Fewer stages above 40 rows: the wider x boxes must fit in SMEM.
        self.stages, self.splits = (STAGES if tiles <= 5 else 6), SPLITS
        self.elem_bytes = 1 if kind == "fp8" else 2
        self.x_box_bytes = tiles * 8 * muse.BOXK * 2
        self.w_bytes = muse.NBOX * muse.W_BOX_BYTES
        self.stage_bytes = self.w_bytes + muse.NBOX * self.x_box_bytes
        self.max_owned = (8 * tiles + CLUSTER - 1) // CLUSTER
        self.nk = muse.KTILES // SPLITS
        self.npre = min(self.nk, self.stages)
        self.full_unroll = tiles == 2

    @cute.jit
    def __call__(
        self,
        w: Int64,
        x: Int64,
        positions: Int64,
        cos_sin: Int64,
        slots: Int64,
        kv_cache: Int64,
        kv_page_stride: Int64,
        q_out: Int64,
        q_weight: Int64,
        k_weight: Int64,
        m: Int32,
        hq: Int32,
        hkv: Int32,
        rope: Int32,
        page_shift: Int32,
        eps: Float32,
        inv_k_scale: Float32,
        inv_v_scale: Float32,
        stream: cuda.CUstream,
    ) -> None:
        n = (hq + 2 * hkv) * HEAD_DIM
        row_units = HIDDEN * 2 // 16
        tm_w = create_tensor_map_tiled(
            w,
            BFloat16,
            [HIDDEN, n],
            [row_units],
            [muse.BOXK, HALF],
            swizzle=TensorMapSwizzle.s128b,
            l2_promotion=TensorMapL2Promotion.l2_256b,
            oob_fill=TensorMapFloatOOBFill.none,
        )
        tm_x = create_tensor_map_tiled(
            x,
            BFloat16,
            [HIDDEN, m],
            [row_units],
            [muse.BOXK, 8 * self.tiles],
            swizzle=TensorMapSwizzle.s128b,
            l2_promotion=TensorMapL2Promotion.l2_256b,
            oob_fill=TensorMapFloatOOBFill.none,
        )
        self.kernel(
            tm_w,
            tm_x,
            positions,
            cos_sin,
            slots,
            kv_cache,
            kv_page_stride,
            q_out,
            q_weight,
            k_weight,
            m,
            hq,
            hkv,
            rope,
            page_shift,
            eps,
            inv_k_scale,
            inv_v_scale,
        ).launch(
            grid=((hq + 2 * hkv) * CLUSTER, 1, 1),
            block=(muse.THREADS, 1, 1),
            cluster=(CLUSTER, 1, 1),
            stream=stream,
            use_pdl=True,
            preferred_smem_carveout=-1,
        )

    @cute.kernel
    def kernel(
        self,
        tm_w: cutlass.GridConstant[TensorMap],
        tm_x: cutlass.GridConstant[TensorMap],
        positions: Int64,
        cos_sin: Int64,
        slots: Int64,
        kv_cache: Int64,
        kv_page_stride: Int64,
        q_out: Int64,
        q_weight: Int64,
        k_weight: Int64,
        m: Int32,
        hq: Int32,
        hkv: Int32,
        rope: Int32,
        page_shift: Int32,
        eps: Float32,
        inv_k_scale: Float32,
        inv_v_scale: Float32,
    ) -> None:
        stages = self.stages
        tidx, _, _ = cute.arch.thread_idx()
        warp = tidx // muse.WARP_SIZE
        lane = cute.arch.lane_idx()
        rank = cute.arch.block_idx_in_cluster()
        bidx, _, _ = cute.arch.block_idx()
        head = Int32(bidx) // CLUSTER
        split = rank % SPLITS
        row0 = head * HEAD_DIM + (rank // SPLITS) * HALF
        w_map = tm_w.get_ptr().toint()
        x_map = tm_x.get_ptr().toint()

        smem = cutlass.utils.SmemAllocator()
        ring = smem.allocate(stages * self.stage_bytes + 1024, byte_alignment=16)
        bars = smem.allocate_array(Int64, 2 * stages + 1, byte_alignment=8)
        # [source rank][local token][64 rows] split-K partials.
        s_recv = smem.allocate_array(
            Float32, CLUSTER * self.max_owned * HALF, byte_alignment=16
        )
        s_slot = smem.allocate_array(Int64, self.max_owned, byte_alignment=8)
        s_pos = smem.allocate_array(Int64, self.max_owned, byte_alignment=8)
        sbase = (Int32(ring.toint()) + 1023) & Int32(-1024)
        fb = Int32(bars.toint())
        eb = fb + 8 * stages
        rb = eb + 8 * stages

        if warp == muse.PRODUCER_WARP and lane == 0:
            mbarrier_init_address(fb, Int32(1))
            mbarrier_init_address(eb, Int32(muse.CONSUMER_WARPS))
            fence_mbarrier_init_cluster()
            mbarrier_arrive_expect_tx_address(fb, Int32(self.stage_bytes))
            k0 = muse._k_tile(0, split, SPLITS)
            for j in cutlass.range_constexpr(muse.NBOX):
                tma_load_2d(
                    sbase + j * muse.W_BOX_BYTES, w_map, k0 + j * muse.BOXK, row0, fb
                )
            for s in cutlass.range_constexpr(1, stages):
                mbarrier_init_address(fb + 8 * s, Int32(1))
                mbarrier_init_address(eb + 8 * s, Int32(muse.CONSUMER_WARPS))
            mbarrier_init_address(rb, Int32(1))
            fence_mbarrier_init_cluster()

        # Local token u of this CTA is global token rank + u * CLUSTER.
        ntok_max = (m + CLUSTER - 1) // CLUSTER
        ntok = (m - rank + CLUSTER - 1) // CLUSTER
        if warp == muse.PRODUCER_WARP and lane == 0:
            mbarrier_arrive_expect_tx_address(rb, CLUSTER * ntok * HALF * 4)
        cute.arch.barrier()
        cute.arch.cluster_arrive_relaxed()

        acc = cute.make_rmem_tensor(cute.make_layout((4, self.tiles, 4)), Float32)
        for a in cutlass.range_constexpr(4):
            for b in cutlass.range_constexpr(self.tiles):
                for c in cutlass.range_constexpr(4):
                    acc[a, b, c] = Float32(0.0)

        if warp == muse.AUX_WARP:
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            if lane < ntok:
                token = Int64(rank + lane * CLUSTER)
                cute.arch.store(
                    (s_slot + lane).llvm_ptr,
                    load_global_s64_address(slots + token * 8, ordered=True),
                )
                cute.arch.store(
                    (s_pos + lane).llvm_ptr,
                    load_global_s64_address(positions + token * 8, ordered=True),
                )
        elif warp == muse.PRODUCER_WARP:
            self.produce(w_map, x_map, sbase, fb, eb, split, row0, lane)
        else:
            self.consume(sbase, fb, eb, warp, lane, acc)
            self.send(acc, s_recv, rb, warp, lane, rank, ntok_max, m)
        if warp >= muse.CONSUMER_WARPS:
            cute.arch.cluster_wait()
        cute.arch.barrier()  # s_slot and s_pos visible to every warp

        # This lane's norm weights: columns 4 lane .. 4 lane + 3 of the head.
        group_k, group_v = hq, hq + hkv
        weight = q_weight
        if head >= group_k:
            weight = k_weight
        nw = [
            load_global_nc_f32_address(weight + Int64(4 * lane + i) * 4)
            for i in range(4)
        ]
        mbarrier_wait_cluster_address(rb, Int32(0))
        cute.arch.cluster_arrive_relaxed()
        for u in cutlass.range(warp, ntok, muse.WARPS):
            self.finish(
                s_recv,
                s_slot,
                s_pos,
                u,
                rank,
                ntok_max,
                nw,
                lane,
                head,
                hq,
                hkv,
                rope,
                cos_sin,
                kv_cache,
                kv_page_stride,
                page_shift,
                q_out,
                eps,
                inv_k_scale,
                inv_v_scale,
                group_k,
                group_v,
            )
        cute.arch.cluster_wait()

    @cute.jit
    def send(self, acc, s_recv, rb, warp, lane, rank, ntok_max, m) -> None:
        """Muse's `send` with the owner of token t at cluster rank t % 8 and
        the slot `[rank][t / 8][row]` (64 rows a half)."""
        g = lane >> 2
        t = lane & 3
        for nt in cutlass.range_constexpr(self.tiles):
            for e in cutlass.range_constexpr(4):
                acc[0, nt, e] = add_rn(
                    add_rn(add_rn(acc[0, nt, e], acc[1, nt, e]), acc[2, nt, e]),
                    acc[3, nt, e],
                )
        cute.arch.cluster_wait()  # every peer's receive barrier is initialized
        recv = Int32(s_recv.toint())
        odd = g & 1
        for nt in cutlass.range_constexpr(self.tiles):
            for h in cutlass.range_constexpr(2):
                a = acc[0, nt, 2 * h]
                b = acc[0, nt, 2 * h + 1]
                mine = b
                if odd != 0:
                    mine = a
                other = cute.arch.shuffle_sync_bfly(mine, 4)
                lo = a
                hi = other
                if odd != 0:
                    lo = other
                    hi = b
                row = 16 * warp + 8 * h + (g & ~1)
                token = 8 * nt + 2 * t + odd
                if token < m:
                    owner = token % CLUSTER
                    offset = ((rank * ntok_max + token // CLUSTER) * HALF + row) * 4
                    store_async_cluster_f32x2(
                        map_shared_address_to_peer(recv + offset, owner),
                        lo,
                        hi,
                        map_shared_address_to_peer(rb, owner),
                    )

    @cute.jit
    def finish(
        self,
        s_recv,
        s_slot,
        s_pos,
        u,
        rank,
        ntok_max,
        nw,
        lane,
        head,
        hq,
        hkv,
        rope,
        cos_sin,
        kv_cache,
        kv_page_stride,
        page_shift,
        q_out,
        eps,
        inv_k_scale,
        inv_v_scale,
        group_k,
        group_v,
    ) -> None:
        """Local token `u`, head columns 4 lane .. 4 lane + 3: each half's 4
        partials summed in split order and rounded to BF16; for q and k heads
        the RMS norm times the weight and, with `rope`, the interleaved
        rotation (pairs (2i, 2i + 1) by cos | sin entry i); q to `q_out`,
        k and v to the cache row of the token's slot (-1: none)."""
        token = rank + u * CLUSTER
        half = lane // 16
        col = 4 * (lane % 16)
        v = [Float32(0.0)] * 4
        for s in cutlass.range_constexpr(SPLITS):
            base = s_recv + ((half * SPLITS + s) * ntok_max + u) * HALF + col
            p = load_shared_f32x4_address(Int32(base.toint()))
            v = [add_rn(v[i], p[i]) for i in range(4)]
        raw0 = pack_bf16x2_rn(v[0], v[1])
        raw1 = pack_bf16x2_rn(v[2], v[3])
        slot = cute.arch.load((s_slot + u).llvm_ptr, Int64)
        out0 = raw0
        out1 = raw1
        if head < group_v:
            x0, x1 = bf16x2_to_f32x2(raw0)
            x2, x3 = bf16x2_to_f32x2(raw1)
            ss = fma_rn(x3, x3, fma_rn(x2, x2, fma_rn(x1, x1, mul_rn(x0, x0))))
            for o in cutlass.range_constexpr(5):
                ss = add_rn(ss, cute.arch.shuffle_sync_bfly(ss, 16 >> o))
            rn = rsqrt_approx_f32(fma_rn(ss, Float32(1.0 / HEAD_DIM), eps))
            o0 = mul_rn(x0, mul_rn(rn, nw[0]))
            o1 = mul_rn(x1, mul_rn(rn, nw[1]))
            o2 = mul_rn(x2, mul_rn(rn, nw[2]))
            o3 = mul_rn(x3, mul_rn(rn, nw[3]))
            if rope != 0:
                row = cos_sin + cute.arch.load((s_pos + u).llvm_ptr, Int64) * (
                    HEAD_DIM * 4
                )
                c0 = load_global_nc_f32_address(row + Int64(2 * lane) * 4)
                c1 = load_global_nc_f32_address(row + Int64(2 * lane + 1) * 4)
                sin = row + Int64(HEAD_DIM // 2) * 4
                s0 = load_global_nc_f32_address(sin + Int64(2 * lane) * 4)
                s1 = load_global_nc_f32_address(sin + Int64(2 * lane + 1) * 4)
                r0 = fms_rn(o0, c0, mul_rn(o1, s0))
                r1 = fma_rn(o1, c0, mul_rn(o0, s0))
                r2 = fms_rn(o2, c1, mul_rn(o3, s1))
                r3 = fma_rn(o3, c1, mul_rn(o2, s1))
                o0 = r0
                o1 = r1
                o2 = r2
                o3 = r3
            out0 = pack_bf16x2_rn(o0, o1)
            out1 = pack_bf16x2_rn(o2, o3)
            if head < group_k:
                store_global_u32x2(
                    q_out
                    + (Int64(token) * Int64(hq * HEAD_DIM) + Int64(head * HEAD_DIM)) * 2
                    + Int64(lane) * 8,
                    (out0, out1),
                )
        if head >= group_k and slot >= 0:
            kv_head = head - group_k
            offset = Int64(0)
            scale = inv_k_scale
            if head >= group_v:
                kv_head = head - group_v
                offset = Int64(HEAD_DIM)
                scale = inv_v_scale
            page_slots = Int64(1) << Int64(page_shift)
            entry = Int64(kv_head) * page_slots + (slot & (page_slots - 1))
            row = (
                kv_cache
                + (slot >> Int64(page_shift)) * kv_page_stride
                + (entry * (2 * HEAD_DIM) + offset + Int64(4 * lane)) * self.elem_bytes
            )
            if cutlass.const_expr(self.kind == "fp8"):
                a0, a1 = bf16x2_to_f32x2(out0)
                a2, a3 = bf16x2_to_f32x2(out1)
                lo = quant_e4m3x2(a0, a1, scale)
                hi = quant_e4m3x2(a2, a3, scale)
                store_global_u32_address(row, lo | (hi << Uint32(16)))
            else:
                store_global_u32x2(row, (out0, out1))


@cache
def compile_qkv_front(tiles: int, kind: str):
    """The compiled variant; called (TVM FFI) with the `__call__` arguments,
    addresses and the stream handle as ints."""
    assert_not_capturing("the Ergo QKV front")
    address = Int64(0)
    return cute.compile(
        QkvFrontKernel(tiles, kind),
        *(address,) * 6,
        Int64(16),
        *(address,) * 3,
        Int32(1),
        Int32(8),
        Int32(1),
        Int32(1),
        Int32(4),
        Float32(1e-5),
        Float32(1.0),
        Float32(1.0),
        make_fake_stream(),
        options="--enable-tvm-ffi",
    )


def kv_kind(kv_cache: torch.Tensor) -> str:
    return "bf16" if kv_cache.dtype == torch.bfloat16 else "fp8"


def unsupported(
    weight: torch.Tensor, kv_cache: torch.Tensor, cos_sin_cache: torch.Tensor | None
) -> str | None:
    """Why the kernel cannot serve a layer of this weight, cache and RoPE
    table, or None."""
    if not muse.hidden_rows_ok(weight):
        return f"weight must be a contiguous bf16 [N, {HIDDEN}] tensor"
    if kv_cache.dim() != 4 or kv_cache.dtype not in (
        torch.bfloat16,
        torch.uint8,
        torch.float8_e4m3fn,
    ):
        return f"kv_cache {kv_cache.dtype} {tuple(kv_cache.shape)}"
    _, hkv, page, row = kv_cache.shape
    stride = kv_cache.stride()
    if not (
        row == 2 * HEAD_DIM
        and page & (page - 1) == 0
        and stride[1:] == (page * row, row, 1)
        and stride[0] * kv_cache.element_size() % 16 == 0
        and kv_cache.data_ptr() % 16 == 0
    ):
        return f"kv_cache layout {tuple(kv_cache.shape)} {stride}"
    if weight.shape[0] % HEAD_DIM or weight.shape[0] // HEAD_DIM <= 2 * hkv:
        return f"N = {weight.shape[0]} with {hkv} KV heads"
    if cos_sin_cache is not None and not (
        cos_sin_cache.dtype == torch.float32
        and cos_sin_cache.dim() == 2
        and cos_sin_cache.shape[1] == HEAD_DIM
        and cos_sin_cache.is_contiguous()
    ):
        return "cos_sin_cache must be a contiguous fp32 [P, 128] tensor"
    return None


def prepare(kinds=KINDS, rows=range(1, MAX_TOKENS + 1)) -> None:
    """Compile the variants of these cache kinds and row counts (before
    CUDA graph capture)."""
    for kind in kinds:
        for m in rows:
            compile_qkv_front((m + 7) // 8, kind)


def qkv_front(
    x: torch.Tensor,
    weight: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    slot_mapping: torch.Tensor,
    kv_cache: torch.Tensor,
    q_out: torch.Tensor,
    eps: float,
    inv_scales: tuple[float, float] = (1.0, 1.0),
) -> torch.Tensor:
    """q_out [M, HQ * 128] = the normed (and rotated) q heads of x @ weight^T;
    the normed (rotated) k and raw v heads written to the cache rows of
    `slot_mapping`. For a layer `unsupported` took; x a contiguous bf16
    [M, 8192], positions and slot_mapping int64 vectors of at least M."""
    m = x.shape[0]
    hkv = kv_cache.shape[1]
    hq = weight.shape[0] // HEAD_DIM - 2 * hkv
    device = x.get_device()
    on_device(
        device,
        _call,
        device,
        m,
        kv_kind(kv_cache),
        weight.data_ptr(),
        x.data_ptr(),
        positions.data_ptr(),
        0 if cos_sin_cache is None else cos_sin_cache.data_ptr(),
        slot_mapping.data_ptr(),
        kv_cache.data_ptr(),
        kv_cache.stride(0) * kv_cache.element_size(),
        q_out.data_ptr(),
        q_weight.data_ptr(),
        k_weight.data_ptr(),
        m,
        hq,
        hkv,
        int(cos_sin_cache is not None),
        kv_cache.shape[2].bit_length() - 1,
        fp32(eps),
        *inv_scales,
    )
    return q_out


def _call(device: int, m: int, kind: str, *args) -> None:
    compile_qkv_front((m + 7) // 8, kind)(
        *args, torch.cuda.current_stream(device).cuda_stream
    )
