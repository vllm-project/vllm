# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM100/SM103 fused Ergo QKV projection, RMSNorm, RoPE and paged KV insert.

SwapAB only: the MMA computes (x @ w.T).T per head, with the head's 128 weight
rows on M (operand A) and tokens on N (operand B), so small decode batches
need only a narrow N tile. Every weight byte is reloaded once per token tile.

A cluster splits K, so every CTA holds partial sums for the whole token tile.
They are combined by a reduce-scatter (a scatter, then a local reduce): CTAs own
groups of tokens in round-robin order, every CTA sends each group's partial to
its owner over DSMEM, and each owner sums its groups' partials in rank order and
runs the epilogue for its tokens only. The receive buffer reuses both operand
rings after the last MMA. The epilogue ignores the partials of unfilled token
rows.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import cuda.bindings.driver as cuda_driver
import cutlass
import torch
from cutlass import (
    BFloat16,
    Float8E4M3FN,
    Float32,
    Int32,
    Int64,
    Uint8,
    Uint32,
    Uint64,
    const_expr,
    cute,
    dsl_user_op,
)
from cutlass._mlir.dialects import llvm, nvvm
from cutlass.cute.runtime import make_fake_tensor
from cutlass.cutlass_dsl import T
from cutlass.experimental.cuda import (
    TensorMap,
    TensorMapFloatOOBFill,
    TensorMapSwizzle,
    create_tensor_map_tiled,
)

from vllm import envs
from vllm.cute_utils import EVICT_FIRST, EVICT_NORMAL, _tcgen05, recast_val
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.linear import (
    QKVParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.warmup.jit_warmup_cutedsl_helper import VllmCuTeDSLJitKernel
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.platform_utils import num_compute_units

HEAD_DIM = 128
# Up to this many rows a single token tile covers the batch.
SINGLE_TILE_ROWS = 64
BK = 64


def tensor_map(
    addr: Int64, hidden: int, num_rows: int | Int32, box_rows: int | Int32
) -> TensorMap:
    return create_tensor_map_tiled(
        addr,
        BFloat16,
        [hidden, num_rows],
        [hidden // 8],
        [BK, box_rows],
        swizzle=TensorMapSwizzle.s128b,
        oob_fill=TensorMapFloatOOBFill.none,
    )


# Native cp_async_bulk_tensor adds redundant loads in this kernel.
@dsl_user_op
def _tma_g2s_2d(
    dst: Int32,
    tmap: Int64,
    c0: Int32,
    c1: Int32,
    bar: cute.Pointer,
    policy: Int64,
    *,
    loc=None,
    ip=None,
) -> None:
    """Use the runtime L2 policy with a raw tensor map."""
    llvm.inline_asm(
        None,
        [
            v.ir_value(loc=loc, ip=ip)
            for v in (
                Int32(dst),
                Int64(tmap),
                Int32(c0),
                Int32(c1),
                Int32(bar.toint()),
                Int64(policy),
            )
        ],
        "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
        " [$0], [$1, {$2, $3}], [$4], $5;",
        "r,l,r,r,r,l,~{memory}",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _smem_desc(desc_hi: Uint32, start: Uint32, *, loc=None, ip=None) -> Uint64:
    """A shared memory descriptor from its constant high word and its start
    (address >> 4). Side-effecting so LLVM keeps it ahead of a barrier wait
    instead of sinking it next to the MMA."""
    desc = llvm.inline_asm(
        T.i64(),
        [start.ir_value(loc=loc, ip=ip), desc_hi.ir_value(loc=loc, ip=ip)],
        "mov.b64 $0, {$1, $2};",
        "=l,r,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )
    return Uint64(desc)


@cute.jit
def _store_output(
    dst: cute.Tensor,
    values: cute.TensorSSA,
    inv_scale: Float32,
    fp8: cutlass.Constexpr[bool],
) -> None:
    if const_expr(fp8):
        value = (values * inv_scale).to(Float8E4M3FN).bitcast(Uint32)[0]
        ptr = cute.recast_ptr(dst.iterator, dtype=Uint32)
    else:
        value = values.to(BFloat16).bitcast(Uint64)[0]
        ptr = cute.recast_ptr(dst.iterator, dtype=Uint64)
    cute.arch.store(ptr, value, level1_eviction_priority="evict_no_allocate")


class QkvSwapAB:
    """One cluster per head and token tile; A = the head's weight rows (M = 128),
    B = the token tile (N = mma_n)."""

    def __init__(self, cfg: tuple[int, int, int], kv_fp8: bool, neox: bool):
        self.mma_n, self.split_k, self.stages = cfg
        self.neox = neox
        self.kv_fp8 = kv_fp8

        # Split-K partials move in packs of consecutive tokens. Four-token packs
        # give one 16-B store per lane on wide tiles; narrow tiles send single
        # tokens so every rank in the cluster owns some.
        self.pack_tokens = 4 if self.mma_n > 64 else 1
        # A flat grid gives better overlap with attention on small split tiles.
        self.flat_grid = self.mma_n <= 64

        pack_span = self.pack_tokens * self.split_k
        self.owned_packs = cdiv(self.mma_n, pack_span)
        self.max_owned_tokens = self.owned_packs * self.pack_tokens
        # Eight warps cover the roles; four more only join the epilogue, which
        # pays off once a CTA finishes more than 32 tokens.
        self.num_warps = 12 if self.max_owned_tokens > 32 else 8

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        w: cute.Tensor,
        q_out: cute.Tensor,
        kv_cache: cute.Tensor,
        positions: cute.Tensor,
        slot_mapping: cute.Tensor,
        q_weight: cute.Tensor,
        k_weight: cute.Tensor,
        inv_k_scale: Float32,
        inv_v_scale: Float32,
        cos_sin: cute.Tensor | None,
        eps: Float32,
        stream: cuda_driver.CUstream,
    ):
        m = x.shape[0]
        num_heads = w.shape[0] // HEAD_DIM
        # Load only the batch's rows when it fits in one tile.
        x_box = cutlass.min(m, Int32(self.mma_n))
        hidden = x.shape[1]
        tm_w = tensor_map(w.iterator.toint(), hidden, w.shape[0], HEAD_DIM)
        tm_x = tensor_map(x.iterator.toint(), hidden, m, x_box)

        m_tiles = cute.ceil_div(m, self.mma_n)
        grid = (m_tiles * self.split_k, num_heads, 1)
        if const_expr(self.flat_grid):
            grid = (m_tiles * self.split_k * num_heads, 1, 1)
        self.kernel(
            tm_w,
            tm_x,
            x_box,
            hidden,
            q_out,
            kv_cache,
            positions,
            slot_mapping,
            cos_sin,
            q_weight,
            k_weight,
            inv_k_scale,
            inv_v_scale,
            eps,
        ).launch(
            grid=grid,
            block=(self.num_warps * 32, 1, 1),
            cluster=(self.split_k, 1, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.jit
    def _rotate(self, vals: cute.Tensor, cos_sin: cute.Tensor, lane: Int32) -> None:
        """Rotate a lane's four channels in place."""
        if const_expr(self.neox):
            # Channel c pairs with c + HEAD_DIM / 2, held by lane ^ 16.
            vec = lane % 16
            cos = cute.local_tile(cos_sin, (4,), (vec,)).load().to(Float32)
            sin = cute.local_tile(cos_sin, (4,), (vec + 16,)).load().to(Float32)
            other = cute.make_rmem_tensor(4, Float32)
            for c in cutlass.range_constexpr(4):
                other[c] = cute.arch.shuffle_sync_bfly(vals[c], 16)
            sign = cutlass.select_(lane < 16, Float32(-1.0), Float32(1.0))
            vals.store(vals.load() * cos + other.load() * sin * sign)
        else:
            cos = cute.local_tile(cos_sin, (2,), (lane,)).load()
            sin = cute.local_tile(cos_sin, (2,), (lane + HEAD_DIM // 4,)).load()
            pair = cute.make_rmem_tensor((2, 2), Float32)
            pair.store(vals.load().reshape((2, 2)))
            even = pair[0, None].load()
            odd = pair[1, None].load()
            pair[0, None].store(even * cos - odd * sin)
            pair[1, None].store(odd * cos + even * sin)
            vals.store(pair.load().reshape((4,)))

    @cute.kernel
    def kernel(
        self,
        tm_w: cutlass.GridConstant[TensorMap],
        tm_x: cutlass.GridConstant[TensorMap],
        x_box: Int32,
        hidden: cutlass.Constexpr[int],
        g_q_out: cute.Tensor,
        g_kv_cache: cute.Tensor,
        positions: cute.Tensor,
        slots: cute.Tensor,
        cos_sin: cute.Tensor | None,
        q_weight: cute.Tensor,
        k_weight: cute.Tensor,
        inv_k_scale: Float32,
        inv_v_scale: Float32,
        eps: Float32,
    ):
        m, q_cols = g_q_out.shape
        hq = q_cols // HEAD_DIM
        hkv, page_size = g_kv_cache.shape[1:3]
        page_shift = 31 - Int32(cute.arch.clz(page_size))

        stages = self.stages
        split_k = self.split_k
        mma_n = self.mma_n
        max_owned_tokens = self.max_owned_tokens
        # tcgen05.alloc takes a power of two of at least 32 columns.
        TMEM_COLS = max(32, 1 << (mma_n - 1).bit_length())

        # Warps 0-3 drain TMEM; the next four load W, load X, issue the MMAs and
        # stage norm weights and slots. Every warp runs the epilogue.
        DRAIN_WARPS = 4
        WARP_LOAD_W = DRAIN_WARPS
        WARP_LOAD_X = WARP_LOAD_W + 1
        WARP_MMA = WARP_LOAD_X + 1
        WARP_META = WARP_MMA + 1
        BAR_DRAIN = 1  # drain warps are done with TMEM
        BAR_TMEM_ALLOC = 2  # warp 0 allocated TMEM for the MMA warp

        tidx, _, _ = cute.arch.thread_idx()
        bidx, head, _ = cute.arch.block_idx()
        warp = cute.arch.warp_idx()
        lane = cute.arch.lane_idx()
        rank = cute.arch.block_idx_in_cluster()

        m_tile = bidx // split_k
        if const_expr(self.flat_grid):
            m_tiles = cute.ceil_div(m, mma_n)
            head = m_tile // m_tiles
            m_tile = m_tile % m_tiles
        row0 = m_tile * mma_n
        tile_rows = cutlass.min(m - row0, Int32(mma_n))

        base_k, rem_k = divmod(hidden // BK, split_k)
        k_begin = rank * base_k + cutlass.min(rank, Int32(rem_k))
        k_steps = Int32(base_k) + Int32(rank < Int32(rem_k))

        pack_tokens = self.pack_tokens
        full_rounds = tile_rows // (pack_tokens * split_k)
        tail = tile_rows - full_rounds * pack_tokens * split_k - rank * pack_tokens
        owned_tokens = full_rounds * pack_tokens + cutlass.min(
            cutlass.max(tail, Int32(0)), Int32(pack_tokens)
        )
        first_token = row0 + rank * pack_tokens

        smem = cutlass.memory.SmemAllocator()
        # The receive tensor overlays both operand rings after the last MMA.
        # One K step of BF16 operands: a head's weight rows and the token tile.
        W_STAGE_BYTES = HEAD_DIM * BK * 2
        X_STAGE_BYTES = mma_n * BK * 2
        RING_BYTES = stages * (W_STAGE_BYTES + X_STAGE_BYTES)
        assert split_k * max_owned_tokens * HEAD_DIM * 4 <= RING_BYTES
        s_ring = smem.allocate_tensor(Float32, cute.make_layout(RING_BYTES // 4), 1024)
        s_partials = cute.make_tensor(
            s_ring.iterator,
            cute.make_layout((pack_tokens * HEAD_DIM, self.owned_packs, split_k)),
        )
        s_w_addr = Int32(s_ring.iterator.toint())
        s_x_addr = s_w_addr + stages * W_STAGE_BYTES

        bars = smem.allocate_array(Int64, 2 * stages + 2, byte_alignment=8)
        s_slots = smem.allocate_tensor(Int64, cute.make_layout(max_owned_tokens), 8)
        rope_dtype = Float32 if cos_sin is None else cos_sin.element_type
        s_cos_sin = smem.allocate_tensor(
            rope_dtype, cute.make_layout((HEAD_DIM, max_owned_tokens)), 16
        )
        s_norm_w = smem.allocate_tensor(Float32, cute.make_layout(HEAD_DIM), 16)
        taddr = smem.allocate_tensor(Int32, cute.make_layout(1), 4)
        tma_full, tma_empty = bars, bars + stages
        tmem_full, recv_bar = tma_empty + stages, tma_empty + stages + 1
        copy_16b = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(), Float32, num_bits_per_copy=128
        )

        if warp == 0:
            with cute.arch.elect_one():
                for s in cutlass.range_constexpr(stages):
                    # The W and X loaders both arrive on a stage's full barrier.
                    cute.arch.mbarrier_init(tma_full + s, 2)
                    cute.arch.mbarrier_init(tma_empty + s, 1)
                cute.arch.mbarrier_init(tmem_full, 1)
                # With 4-token packs every drain thread stores its own slice locally
                # and arrives; the peers' slices complete the transaction count.
                LOCAL_OWN_SLICE = pack_tokens > 1
                cute.arch.mbarrier_init(
                    recv_bar, 1 + DRAIN_WARPS * 32 * LOCAL_OWN_SLICE
                )
                # Peers arrive on recv_bar, so publish the inits cluster-wide.
                cute.arch.mbarrier_init_fence()
                cute.arch.mbarrier_arrive_and_expect_tx(
                    recv_bar,
                    ((mma_n // pack_tokens + split_k - 1 - rank) // split_k)
                    * pack_tokens
                    * (split_k - LOCAL_OWN_SLICE)
                    * HEAD_DIM
                    * 4,
                )
        elif warp == 1:
            with cute.arch.elect_one():
                nvvm.prefetch(tm_w.get_ptr().ir_value(), tensormap=True)
                nvvm.prefetch(tm_x.get_ptr().ir_value(), tensormap=True)

        cute.arch.sync_threads()

        if warp == WARP_LOAD_W:
            # A head's weights are read once per token tile: evict them first
            # unless several narrow tiles reuse them.
            policy = Int64(EVICT_FIRST)
            if const_expr(mma_n < HEAD_DIM):
                policy = cutlass.select_(m > mma_n, Int64(EVICT_NORMAL), policy)
            tmap_ptr = tm_w.get_ptr().toint()
            stage = Int32(0)
            parity = Int32(1)
            for i in cutlass.range(k_steps, unroll=1):
                cute.arch.mbarrier_wait(tma_empty + stage, parity)
                with cute.arch.elect_one():
                    bar = tma_full + stage
                    cute.arch.mbarrier_arrive_and_expect_tx(bar, Int32(W_STAGE_BYTES))
                    _tma_g2s_2d(
                        s_w_addr + stage * W_STAGE_BYTES,
                        tmap_ptr,
                        (k_begin + i) * BK,
                        head * HEAD_DIM,
                        bar,
                        policy,
                    )
                stage = (stage + 1) % stages
                if stage == 0:
                    parity ^= 1

        elif warp == WARP_LOAD_X:
            cute.arch.griddepcontrol_wait()
            # Every head's CTAs read the same token tile, so keep it in L2; the
            # balanced 72-120-wide tiles stream it instead.
            policy = Int64(
                EVICT_FIRST if const_expr(64 < mma_n < HEAD_DIM) else EVICT_NORMAL
            )
            tmap_ptr = tm_x.get_ptr().toint()
            stage = Int32(0)
            parity = Int32(1)
            for i in cutlass.range(k_steps, unroll=1):
                cute.arch.mbarrier_wait(tma_empty + stage, parity)
                with cute.arch.elect_one():
                    bar = tma_full + stage
                    cute.arch.mbarrier_arrive_and_expect_tx(bar, Int32(x_box * BK * 2))
                    _tma_g2s_2d(
                        s_x_addr + stage * X_STAGE_BYTES,
                        tmap_ptr,
                        (k_begin + i) * BK,
                        row0,
                        bar,
                        policy,
                    )
                stage = (stage + 1) % stages
                if stage == 0:
                    parity ^= 1

        elif warp == WARP_MMA:
            cute.arch.barrier(barrier_id=BAR_TMEM_ALLOC, number_of_threads=2 * 32)
            _tcgen05.fence_after_thread_sync()
            tmem_base = taddr[0]
            desc_hi = Uint32(_tcgen05.make_sdesc_128B_swizzle(0) >> 32)
            # SwapAB: M = the head's weight rows, N = tokens.
            instr_desc = _tcgen05.make_bf16_idesc(HEAD_DIM, mma_n)
            # Only the descriptors' low word (start address >> 4, below 2^14 in
            # shared memory) varies, so keep their arithmetic 32-bit.
            w_start = Uint32(s_w_addr) >> 4
            x_start = Uint32(s_x_addr) >> 4
            stage = Int32(0)
            parity = Int32(0)
            for i in cutlass.range(k_steps, unroll=1):
                # Build the descriptors before the wait so only MMAs follow it;
                # LLVM would otherwise sink them past the wait loop. 16 BF16
                # columns of a K step are 32 bytes = 2 descriptor units.
                a_start = w_start + Uint32(stage) * (W_STAGE_BYTES >> 4)
                b_start = x_start + Uint32(stage) * (X_STAGE_BYTES >> 4)
                a_descs = [
                    _smem_desc(desc_hi, a_start + 2 * k_sub)
                    for k_sub in range(BK // 16)
                ]
                b_descs = [
                    _smem_desc(desc_hi, b_start + 2 * k_sub)
                    for k_sub in range(BK // 16)
                ]
                cute.arch.mbarrier_wait(tma_full + stage, parity)
                _tcgen05.fence_after_thread_sync()
                for k_sub in cutlass.range_constexpr(BK // 16):
                    _tcgen05.mma_f16(
                        tmem_base,
                        a_descs[k_sub],
                        b_descs[k_sub],
                        instr_desc,
                        i > 0 or k_sub > 0,
                        1,
                    )
                _tcgen05.commit(tma_empty + stage)
                wrap = stage + 1 == stages
                stage = cutlass.select_(wrap, Int32(0), stage + 1)
                parity = cutlass.select_(wrap, parity ^ 1, parity)
            _tcgen05.commit(tmem_full)

        elif warp == WARP_META:
            # Layer parameters are independent of the preceding activation producer.
            if head < hq + hkv:
                weight = q_weight if head < hq else k_weight
                cute.copy(
                    copy_16b,
                    cute.local_tile(weight, (4,), (lane,)),
                    cute.local_tile(s_norm_w, (4,), (lane,)),
                )
            cute.arch.cp_async_commit_group()
            cute.arch.griddepcontrol_wait()
            # Trigger early so attention starts its independent work while QKV runs.
            cute.arch.griddepcontrol_launch_dependents()

            for owned in cutlass.range(lane, owned_tokens, 32, unroll=2):
                token = Int64(
                    first_token
                    + (owned // pack_tokens) * split_k * pack_tokens
                    + owned % pack_tokens
                )
                s_slots[owned] = slots[token]
            cute.arch.cp_async_wait_group(0)

        elif warp < DRAIN_WARPS:
            cute.arch.griddepcontrol_wait()
            if warp == 0:
                cute.arch.alloc_tmem(TMEM_COLS, taddr.iterator)
                # No further allocations. A dependent CTA can now start.
                cute.arch.relinquish_tmem_alloc_permit()
                _tcgen05.fence_before_thread_sync()
                cute.arch.barrier(barrier_id=BAR_TMEM_ALLOC, number_of_threads=2 * 32)

            # Positions depend on the PDL wait. Stage RoPE while the MMA runs.
            if const_expr(cos_sin is not None):
                assert cos_sin is not None
                ROPE_VEC = 128 // rope_dtype.width
                copy_rope = cute.make_copy_atom(
                    cute.nvgpu.cpasync.CopyG2SOp(), rope_dtype, num_bits_per_copy=128
                )
                s_cos_sin_vecs = cute.logical_divide(s_cos_sin, (ROPE_VEC, None))
                if head < hq + hkv:
                    for owned in cutlass.range(
                        warp, owned_tokens, DRAIN_WARPS, unroll=1
                    ):
                        token = Int64(
                            first_token
                            + (owned // pack_tokens) * split_k * pack_tokens
                            + owned % pack_tokens
                        )
                        g_cos_sin_row = cos_sin[positions[token], None]
                        if lane < HEAD_DIM // ROPE_VEC:
                            cute.copy(
                                copy_rope,
                                cute.local_tile(g_cos_sin_row, (ROPE_VEC,), (lane,)),
                                s_cos_sin_vecs[(None, lane), owned],
                            )
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(0)

            cute.arch.mbarrier_wait(tmem_full, Int32(0))
            _tcgen05.fence_after_thread_sync()

        cute.arch.sync_threads()
        # Every CTA's MMAs are done (its rings are free for partials) and its recv
        # barrier is armed.
        cute.arch.cluster_arrive_relaxed()

        inv_scale = cutlass.select_(head < hq + hkv, inv_k_scale, inv_v_scale)

        cute.arch.cluster_wait()

        if warp < DRAIN_WARPS:
            tmem_base = taddr[0]
            # XOR spreads both vector sends and transposed reads over the banks.
            dst_lane = tidx ^ ((tidx // 4) % 8) if const_expr(pack_tokens > 1) else tidx
            if const_expr(pack_tokens > 1):
                # Scatter: send each peer the packs it owns, then store the own packs
                # locally; a st.async to the own CTA costs DSMEM bandwidth like a
                # remote one.
                for j in cutlass.range_constexpr(1, split_k + 1):
                    peer = (rank + j) % split_k
                    for op in cutlass.range_constexpr(self.owned_packs):
                        col = (op * split_k + peer) * pack_tokens
                        if col < mma_n:
                            tmem_vals = _tcgen05.ld(
                                warp * 32, tmem_base + col, "32x32b", pack_tokens
                            )
                            _tcgen05.wait_ld()
                            dst = cute.local_tile(
                                s_partials[None, op, rank], (pack_tokens,), (dst_lane,)
                            )
                            if const_expr(j < split_k):
                                words = tuple(
                                    recast_val(tmem_vals[i], Int32)
                                    for i in range(pack_tokens)
                                )
                                cute.arch.store_async_dsmem(
                                    dst.iterator, words, recv_bar, peer
                                )
                            else:
                                dst.store(tmem_vals)
                cute.arch.mbarrier_arrive(recv_bar)
            else:
                # Scatter single tokens chunk by chunk (each eight-column chunk
                # reaches every owner).
                for col in cutlass.range_constexpr(0, mma_n, 8):
                    tmem_vals = _tcgen05.ld(warp * 32, tmem_base + col, "32x32b", 8)
                    _tcgen05.wait_ld()
                    for token in cutlass.range_constexpr(col, col + 8):
                        dst = cute.local_tile(
                            s_partials[None, token // split_k, rank], (1,), (dst_lane,)
                        )
                        cute.arch.store_async_dsmem(
                            dst.iterator,
                            recast_val(tmem_vals[token - col], Int32),
                            recv_bar,
                            token % split_k,
                        )

            _tcgen05.fence_before_thread_sync()
            cute.arch.barrier(barrier_id=BAR_DRAIN, number_of_threads=DRAIN_WARPS * 32)
            if warp == 0:
                _tcgen05.fence_after_thread_sync()
                cute.arch.dealloc_tmem(
                    cute.make_ptr(Float32, tmem_base, cute.AddressSpace.tmem),
                    TMEM_COLS,
                )

        # Peers st.async into our smem, so a CTA-scope wait suffices; cluster scope
        # would only add an L1 invalidate (CCTL.IVALL).
        cute.arch.mbarrier_wait(recv_bar, 0)
        cute.arch.cluster_arrive_relaxed()

        # Reduce: sum the owned tokens' partials in rank order, then the epilogue.
        # Keep channels contiguous for paired normalization and RoPE.
        s_vectors = cute.logical_divide(s_partials, (4, None, None))
        vals = cute.make_rmem_tensor((4, pack_tokens), Float32)
        for owned in cutlass.range(
            warp * pack_tokens, owned_tokens, self.num_warps * pack_tokens, unroll=1
        ):
            # A vector spans four channels or the same channel of four tokens.
            for j in cutlass.range_constexpr(pack_tokens):
                vec = lane
                if const_expr(pack_tokens > 1):
                    vec = (4 * lane + j) ^ (lane % 8)
                acc = s_vectors[(None, vec), owned // pack_tokens, 0].load()
                for s in cutlass.range_constexpr(1, split_k):
                    acc = acc + s_vectors[(None, vec), owned // pack_tokens, s].load()
                if const_expr(pack_tokens == 1):
                    vals[None, 0].store(acc)
                else:
                    vals[j, None].store(acc)

            if head < hq + hkv:
                norm_w = cute.local_tile(s_norm_w, (4,), (lane,)).load()
                sum_sq = cute.full((pack_tokens,), 0.0, Float32)
                for j in cutlass.range_constexpr(4):
                    channel = vals[j, None].load()
                    sum_sq = sum_sq + channel * channel

                peer_sum_sq = cute.make_rmem_tensor(pack_tokens, Float32)
                for step in cutlass.range_constexpr(5):
                    for i in cutlass.range_constexpr(pack_tokens):
                        peer_sum_sq[i] = cute.arch.shuffle_sync_bfly(
                            sum_sq[i], 16 >> step
                        )
                    sum_sq = sum_sq + peer_sum_sq.load()

                rstd = cute.math.rsqrt(sum_sq * (1.0 / HEAD_DIM) + eps)
                for i in cutlass.range_constexpr(pack_tokens):
                    vals[None, i].store(vals[None, i].load() * rstd[i] * norm_w)

            if const_expr(cos_sin is not None):
                for i in cutlass.range_constexpr(pack_tokens):
                    if head < hq + hkv and owned + i < owned_tokens:
                        s_cos_sin_row = s_cos_sin[None, owned + i]
                        self._rotate(vals[None, i], s_cos_sin_row, lane)

            if head < hq:
                for i in cutlass.range_constexpr(pack_tokens):
                    if owned + i < owned_tokens:
                        token = first_token + owned * split_k + i
                        out = vals[None, i].load()
                        col = head * HEAD_DIM + 4 * lane
                        dst = cute.domain_offset((token, col), g_q_out)
                        _store_output(dst, out, inv_scale, False)
            else:
                for i in cutlass.range_constexpr(pack_tokens):
                    if owned + i < owned_tokens:
                        out = vals[None, i].load()
                        slot = s_slots[owned + i]
                        if slot >= 0:
                            is_v = head >= hq + hkv
                            kv_head = head - hq - cutlass.select_(is_v, hkv, Int32(0))
                            page = slot >> Int64(page_shift)
                            page_offset = slot & (Int64(page_size) - 1)
                            col = (
                                cutlass.select_(is_v, Int32(HEAD_DIM), Int32(0))
                                + 4 * lane
                            )
                            coord = (page, kv_head, page_offset, col)
                            dst = cute.domain_offset(coord, g_kv_cache)
                            _store_output(dst, out, inv_scale, self.kv_fp8)

        # All incoming stores completed before arrival.
        cute.arch.cluster_wait()


def _stage_capacity(mma_n: int, split_k: int) -> int:
    # Each owned row needs a RoPE vector and a slot index.
    metadata = cdiv(mma_n, split_k) * (HEAD_DIM * 4 + 8)
    # Keep 2 KiB for barriers, norm weights and alignment.
    available = (227 - 2) * 1024 - metadata
    return available // ((HEAD_DIM + mma_n) * BK * 2)


def pick_cfg(m: int, num_heads: int, sm_count: int) -> tuple[int, int, int]:
    if m <= SINGLE_TILE_ROWS:
        mma_n = max(8, round_up(m, 8))
    else:
        # Balance three tiles with four splits only if the pipeline stays deep.
        balanced_n = max(64, round_up(cdiv(m, 3), 8))
        min_stages = 7 if balanced_n < HEAD_DIM else 5
        balanced = (
            3 * 4 * num_heads <= sm_count
            and _stage_capacity(balanced_n, 4) >= min_stages
        )
        mma_n = balanced_n if balanced else HEAD_DIM

    # Use the largest supported cluster that fits in one wave.
    tiles = cdiv(m, mma_n) * num_heads
    for split_k in (8, 6, 4, 3, 2):
        if tiles * split_k <= sm_count:
            break
    return mma_n, split_k, _stage_capacity(mma_n, split_k)


class QkvJit(VllmCuTeDSLJitKernel["QkvJit.CompileKey"]):
    @dataclass(frozen=True, slots=True)
    class CompileKey:
        cfg: tuple[int, int, int]
        hidden: int
        kv_fp8: bool
        rope: bool
        # The drafter's RoPE: halves instead of neighbours paired, BF16 table
        # (FP32 would take 512 MB for its 1M positions).
        neox: bool = False

    @staticmethod
    def kernel(key: CompileKey) -> QkvSwapAB:
        return QkvSwapAB(key.cfg, key.kv_fp8, key.neox)

    def get_warmup_keys(
        self,
        rows: Iterable[int],
        num_heads: int,
        hidden: int,
        kv_fp8: bool,
        rope: bool,
        neox: bool = False,
    ) -> list[CompileKey]:
        sm_count = num_compute_units(torch.accelerator.current_device_index())
        cfgs = dict.fromkeys(pick_cfg(m, num_heads, sm_count) for m in rows)
        return [self.CompileKey(cfg, hidden, kv_fp8, rope, neox) for cfg in cfgs]

    def warmup_inputs(self, compile_key: CompileKey) -> tuple[Any, ...]:
        rows, q_cols = cute.sym_int32(), cute.sym_int32()
        kv_row = 2 * HEAD_DIM
        x = make_fake_tensor(
            BFloat16,
            (rows, compile_key.hidden),
            (compile_key.hidden, 1),
            assumed_align=16,
        )
        w = make_fake_tensor(
            BFloat16,
            (cute.sym_int32(), compile_key.hidden),
            (compile_key.hidden, 1),
            assumed_align=16,
        )
        q_out = make_fake_tensor(
            BFloat16,
            (rows, q_cols),
            (q_cols, 1),
            assumed_align=16,
        )
        kv_cache = make_fake_tensor(
            Uint8 if compile_key.kv_fp8 else BFloat16,
            (cute.sym_int32(), cute.sym_int32(), cute.sym_int32(), kv_row),
            # NHD and HND caches differ in the head and token strides.
            (
                cute.sym_int64(),
                cute.sym_int64(),
                cute.sym_int64(divisibility=kv_row),
                1,
            ),
            assumed_align=16,
        )
        positions = make_fake_tensor(Int64, (cute.sym_int32(),), (1,))
        slot_mapping = make_fake_tensor(Int64, (cute.sym_int32(),), (1,))
        q_weight = k_weight = make_fake_tensor(
            Float32, (HEAD_DIM,), (1,), assumed_align=16
        )
        cos_sin = None
        if compile_key.rope:
            cos_sin = make_fake_tensor(
                BFloat16 if compile_key.neox else Float32,
                (cute.sym_int32(), HEAD_DIM),
                (HEAD_DIM, 1),
                assumed_align=16,
            )
        inv_k_scale = inv_v_scale = Float32(1.0)
        eps = Float32(1e-5)
        return (
            x,
            w,
            q_out,
            kv_cache,
            positions,
            slot_mapping,
            q_weight,
            k_weight,
            inv_k_scale,
            inv_v_scale,
            cos_sin,
            eps,
        )


QKV_JIT = QkvJit()


def fused_ergo_qkv(
    x: torch.Tensor,
    w: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor | None,
    slot_mapping: torch.Tensor,
    kv_cache: torch.Tensor,
    q_out: torch.Tensor,
    eps: float,
    inv_k_scale: float = 1.0,
    inv_v_scale: float = 1.0,
    cfg: tuple[int, int, int] | None = None,
    neox: bool = False,
) -> torch.Tensor:
    m = x.shape[0]
    assert slot_mapping.numel() >= m and positions.numel() >= m
    hkv = kv_cache.shape[1]
    hq = w.shape[0] // HEAD_DIM - 2 * hkv
    kv_fp8 = kv_cache.dtype != torch.bfloat16
    if q_out.shape != (m, hq * HEAD_DIM) or not q_out.is_contiguous():
        raise ValueError("Expected contiguous query output matching QKV heads")

    if cfg is None:
        sm_count = num_compute_units(x.device.index)
        cfg = pick_cfg(m, hq + 2 * hkv, sm_count)
    if kv_fp8:
        kv_cache = kv_cache.view(torch.uint8)
    rope = cos_sin_cache is not None
    key = QKV_JIT.CompileKey(cfg, x.shape[1], kv_fp8, rope, neox)
    QKV_JIT._get_or_compile(key)(
        x,
        w,
        q_out,
        kv_cache,
        positions,
        slot_mapping,
        q_weight,
        k_weight,
        inv_k_scale,
        inv_v_scale,
        cos_sin_cache,
        eps,
    )
    return q_out


def unsupported(
    attn: Attention, wqkv: QKVParallelLinear, head_dim: int, block_size: int
) -> str | None:
    """Why an attention layer must keep the stock QKV path, or None. Shapes and
    strides the kernel assumes are checked again by the TVM FFI call."""
    if not current_platform.is_device_capability_family(100):
        return "needs an SM100-family GPU"
    if envs.VLLM_BATCH_INVARIANT:
        return "batch-invariant mode"
    if head_dim != HEAD_DIM:
        return f"head size {head_dim}"
    # FP8 caches must be E4M3.
    if attn.kv_cache_dtype not in ("auto", "bfloat16", "fp8", "fp8_e4m3"):
        return f"KV cache dtype {attn.kv_cache_dtype}"
    if block_size <= 0 or block_size & (block_size - 1):
        return f"block size {block_size}"
    # Quantized projections may not have a weight attribute.
    if not isinstance(wqkv.quant_method, UnquantizedLinearMethod):
        return "quantized QKV projection"
    weight, hkv = wqkv.weight, wqkv.num_kv_heads
    # Eight K splits of whole BK steps.
    if weight.dtype != torch.bfloat16 or weight.shape[1] % (8 * BK):
        return f"weight must be bf16 [N, K] with K a multiple of {8 * BK}"
    num_heads = weight.shape[0] // HEAD_DIM
    if weight.shape[0] % HEAD_DIM or num_heads <= 2 * hkv:
        return f"N = {weight.shape[0]} with {hkv} KV heads"
    # The kernel needs at least two K splits per head in one wave.
    if 2 * num_heads > num_compute_units(torch.accelerator.current_device_index()):
        return f"{num_heads} heads need more than half the SMs"
    return None


def max_rows(num_heads: int) -> int:
    # Beyond small decodes, keep at least two K splits per tile in one wave.
    sm_count = num_compute_units(torch.accelerator.current_device_index())
    return max(SINGLE_TILE_ROWS, sm_count // (2 * num_heads) * HEAD_DIM)
