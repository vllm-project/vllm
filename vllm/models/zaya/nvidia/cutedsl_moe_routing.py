# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CuTeDSL SM100 routing-metadata builder for ZAYA1 MXFP8 MoE (M <= 4096).

Builds the exact TRT-LLM-gen routing metadata tensors expected by FlashInfer's
`TrtllmMoERunner(..., da_routing_metadata=..., da_body_workspace=...)` for
ZAYA1's 16-expert top-1 routing (with `expert_id >= 16` / `< 0` treated as
skip/padding rows, matching `pad_expert_id = 16`), eliminating FlashInfer's
heavy `routingIndicesClusterKernel` / `routingIndicesDynBlockKernel`.

Three specialized 1-token-per-thread PDL kernels:
  * `ZayaMoeMetaWarpKernel` (`M <= 32`): 1 CTA of 1 warp (32T), zero SMEM,
    zero `__syncthreads()`, ballot + 4-step warp prefix-sum.
  * `ZayaMoeMetaBlockKernel` (`32 < M <= 256`): 1 CTA of 8 warps (256T),
    ~0.8 KB SMEM, single-pass ballot + warp-0 scan + parallel scatter/CTA/pad.
  * `ZayaMoeMetaClusterKernel` (`256 < M <= 4096`): 1 SM100 cluster of
    8 CTAs x 16 warps (4096T across 8 SMs), warp-interleaved token balance,
    DSMEM single-barrier cluster scan + parallel scatter/CTA/pad across 8 SMs.
"""

from __future__ import annotations

import functools
import os
from typing import NamedTuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Uint32
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor
from cutlass.cutlass_dsl import dsl_user_op

from vllm.logger import init_logger
from vllm.platforms import current_platform

logger = init_logger(__name__)

NUM_EXPERTS = 16
WARP_MAX_TOKENS = 32
SINGLE_CTA_MAX_TOKENS = 256
BLOCK_MAX_TOKENS = 4096
# Worst-case padded rows at M=4096, tile_n=128 is 47*128+1 = 6017; 8192 also
# covers tile_n up to 256 with clean 16-byte alignment.
MAX_PERMUTED_TOKENS = 8192

# 16-byte aligned int32 offsets inside the shared metadata buffer.
# +32 int32 (128 B) skew between large regions avoids 16 KB L1 set aliasing.
META_PADDED_TOKENS = 0  # [1] total_ctas * tile
META_NUM_CTAS = 1  # [1] total_ctas
META_EXPANDED_TO_PERMUTED = 4  # [<= 4096]
META_CTA_BATCH = META_EXPANDED_TO_PERMUTED + BLOCK_MAX_TOKENS + 32  # [<= 4096]
META_CTA_LIMIT = META_CTA_BATCH + BLOCK_MAX_TOKENS + 32  # [<= 4096]
META_PERMUTED_TO_TOKEN = META_CTA_LIMIT + BLOCK_MAX_TOKENS + 32  # [<= 8192]

assert META_EXPANDED_TO_PERMUTED % 4 == 0
assert META_CTA_BATCH % 4 == 0
assert META_CTA_LIMIT % 4 == 0
assert META_PERMUTED_TO_TOKEN % 4 == 0

META_TOTAL_INTS = META_PERMUTED_TO_TOKEN + MAX_PERMUTED_TOKENS


@dsl_user_op
def _ld_dsmem_i32(smem_ptr, elem_idx, peer_cta, *, loc=None, ip=None) -> Int32:
    """Load an int32 from a peer CTA's shared memory via SM100 DSMEM."""
    dsmem_ptr = cute.arch.map_dsmem_ptr(smem_ptr + elem_idx, peer_cta, loc=loc, ip=ip)
    val = llvm.load(
        ir.IntegerType.get_signless(32),
        dsmem_ptr.to_llvm_ptr(loc=loc, ip=ip),
        loc=loc,
        ip=ip,
    )
    return Int32(val)


def max_ctas_for(num_tokens: int, tile_n: int) -> int:
    """Upper bound on non-exiting CTAs for top-1 routing over 16 experts."""
    return min(num_tokens, (num_tokens + NUM_EXPERTS * (tile_n - 1)) // tile_n)


class ZayaMoeMetaBuffers(NamedTuple):
    meta: torch.Tensor
    histogram: torch.Tensor
    expert_counts: torch.Tensor


_META_BUFFERS: dict[int, ZayaMoeMetaBuffers] = {}


def ensure_moe_meta_buffers(device: torch.device) -> ZayaMoeMetaBuffers:
    """Return persistent per-device metadata scratch (CUDA-graph safe)."""
    idx = (
        device.index
        if device.index is not None
        else torch.accelerator.current_device_index()
    )
    buf = _META_BUFFERS.get(idx)
    if buf is None:
        buf = ZayaMoeMetaBuffers(
            meta=torch.full((META_TOTAL_INTS,), -1, dtype=torch.int32, device=device),
            histogram=torch.zeros((2 * NUM_EXPERTS,), dtype=torch.int32, device=device),
            expert_counts=torch.zeros((NUM_EXPERTS,), dtype=torch.int32, device=device),
        )
        _META_BUFFERS[idx] = buf
    return buf


def build_da_routing_metadata(
    buf: ZayaMoeMetaBuffers,
    num_tokens: int,
    tile_n: int,
    topk_weights: torch.Tensor,
) -> list[torch.Tensor]:
    """Slice the 9 tensors required by FlashInfer `da_routing_metadata`."""
    m = buf.meta
    max_ctas = max_ctas_for(num_tokens, tile_n)
    max_padded = max_ctas * tile_n + 1
    assert max_padded <= MAX_PERMUTED_TOKENS, (
        f"max_padded={max_padded} exceeds MAX_PERMUTED_TOKENS={MAX_PERMUTED_TOKENS}"
    )
    return [
        m[META_PADDED_TOKENS : META_PADDED_TOKENS + 1],
        m[META_EXPANDED_TO_PERMUTED : META_EXPANDED_TO_PERMUTED + num_tokens],
        m[META_PERMUTED_TO_TOKEN : META_PERMUTED_TO_TOKEN + max_padded],
        topk_weights,
        buf.histogram,
        buf.expert_counts,
        m[META_CTA_BATCH : META_CTA_BATCH + max_ctas],
        m[META_CTA_LIMIT : META_CTA_LIMIT + max_ctas],
        m[META_NUM_CTAS : META_NUM_CTAS + 1],
    ]


class ZayaMoeMetaWarpKernel:
    """1-warp (32T) zero-SMEM PDL kernel for M <= 32, E = 16, top-1."""

    def __init__(self, use_pdl: bool = True):
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        topk_ids: cute.Tensor,
        meta: cute.Tensor,
        num_tokens: Int32,
        tile: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(topk_ids, meta, num_tokens, tile).launch(
            grid=(1, 1, 1),
            block=(32, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        topk_ids: cute.Tensor,
        meta: cute.Tensor,
        num_tokens: Int32,
        tile: Int32,
    ) -> None:
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        lane = cute.arch.lane_idx()
        e = Int32(NUM_EXPERTS)
        if lane < num_tokens:
            e = topk_ids[lane]

        my_mask = Uint32(0)
        for exp in cutlass.range_constexpr(NUM_EXPERTS):
            v = cute.arch.vote_ballot_sync(e == Int32(exp))
            my_mask = Uint32(cutlass.select_(lane == Int32(exp), v, my_mask))

        my_count = Int32(cute.arch.popc(my_mask))
        my_ctas = Int32(Uint32(my_count + tile - Int32(1)) // Uint32(tile))

        inc = my_ctas
        for s in cutlass.range_constexpr(4):
            below = cute.arch.shuffle_sync_up(inc, 1 << s)
            inc = inc + Int32(cutlass.select_(lane >= Int32(1 << s), below, Int32(0)))
        cta0 = inc - my_ctas
        total_ctas = cute.arch.shuffle_sync(inc, Int32(NUM_EXPERTS - 1))

        is_valid = Uint32(e) < Uint32(NUM_EXPERTS)
        safe_e = Int32(cutlass.select_(is_valid, e, Int32(0)))
        tok_cta0 = cute.arch.shuffle_sync(cta0, safe_e)
        tok_mask = cute.arch.shuffle_sync(my_mask, safe_e)
        earlier = (Uint32(1) << Uint32(lane)) - Uint32(1)
        rank = Int32(cute.arch.popc(tok_mask & earlier))

        if lane < num_tokens:
            if is_valid:
                perm = tok_cta0 * tile + rank
                meta[META_EXPANDED_TO_PERMUTED + lane] = perm
                meta[META_PERMUTED_TO_TOKEN + perm] = lane
            else:
                meta[META_EXPANDED_TO_PERMUTED + lane] = Int32(-1)

        if lane < Int32(NUM_EXPERTS) and my_ctas > Int32(0):
            row0 = cta0 * tile
            j = Int32(0)
            while j < my_ctas:
                meta[META_CTA_BATCH + cta0 + j] = lane
                meta[META_CTA_LIMIT + cta0 + j] = cutlass.min(
                    (cta0 + j + Int32(1)) * tile, row0 + my_count
                )
                j = j + Int32(1)
            p = row0 + my_count
            p_end = (cta0 + my_ctas) * tile
            while p < p_end:
                meta[META_PERMUTED_TO_TOKEN + p] = Int32(-1)
                p = p + Int32(1)

        if lane == Int32(0):
            meta[META_PADDED_TOKENS] = total_ctas * tile
            meta[META_NUM_CTAS] = total_ctas


class ZayaMoeMetaBlockKernel:
    """1-CTA 8-warp (256T) single-pass PDL kernel for 32 < M <= 256, E = 16, top-1."""

    def __init__(self, use_pdl: bool = True):
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        topk_ids: cute.Tensor,
        meta: cute.Tensor,
        num_tokens: Int32,
        tile: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(topk_ids, meta, num_tokens, tile).launch(
            grid=(1, 1, 1),
            block=(256, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        topk_ids: cute.Tensor,
        meta: cute.Tensor,
        num_tokens: Int32,
        tile: Int32,
    ) -> None:
        smem = cutlass.memory.SmemAllocator()
        warp_counts = smem.allocate_tensor(Int32, cute.make_layout((8, NUM_EXPERTS)))
        warp_base = smem.allocate_tensor(Int32, cute.make_layout((8, NUM_EXPERTS)))
        exp_row0 = smem.allocate_tensor(Int32, cute.make_layout((NUM_EXPERTS,)))
        exp_cta0 = smem.allocate_tensor(Int32, cute.make_layout((NUM_EXPERTS,)))
        exp_ctas = smem.allocate_tensor(Int32, cute.make_layout((NUM_EXPERTS,)))
        exp_pad_start = smem.allocate_tensor(Int32, cute.make_layout((NUM_EXPERTS,)))
        exp_pad_end = smem.allocate_tensor(Int32, cute.make_layout((NUM_EXPERTS,)))

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        tid = cute.arch.thread_idx()[0]
        warp = tid >> Int32(5)  # 0..7
        lane = tid & Int32(31)  # 0..31

        base_t = warp * Int32(32)
        e = Int32(NUM_EXPERTS)
        rk = Int32(0)
        my_w_cnt = Int32(0)

        if base_t < num_tokens:
            if tid < num_tokens:
                e = topk_ids[tid]
            c_mask = Uint32(0)
            for exp in cutlass.range_constexpr(NUM_EXPERTS):
                v = cute.arch.vote_ballot_sync(e == Int32(exp))
                c_mask = Uint32(cutlass.select_(lane == Int32(exp), v, c_mask))

            is_valid = Uint32(e) < Uint32(NUM_EXPERTS)
            safe_e = Int32(cutlass.select_(is_valid, e, Int32(0)))
            tok_mask = cute.arch.shuffle_sync(c_mask, safe_e)
            earlier = (Uint32(1) << Uint32(lane)) - Uint32(1)
            rk = Int32(cute.arch.popc(tok_mask & earlier))
            my_w_cnt = Int32(cute.arch.popc(c_mask))

        if lane < Int32(NUM_EXPERTS):
            warp_counts[warp, lane] = my_w_cnt
        cute.arch.sync_threads()

        # Warp 0 (lanes 0..15): sum across 8 warps + CTA prefix-sum
        if warp == Int32(0):
            my_count = Int32(0)
            if lane < Int32(NUM_EXPERTS):
                for w in cutlass.range_constexpr(8):
                    cw = warp_counts[w, lane]
                    warp_base[w, lane] = my_count
                    my_count = my_count + cw

            my_ctas = Int32(Uint32(my_count + tile - Int32(1)) // Uint32(tile))
            inc = my_ctas
            for s in cutlass.range_constexpr(4):
                below = cute.arch.shuffle_sync_up(inc, 1 << s)
                inc = inc + Int32(
                    cutlass.select_(lane >= Int32(1 << s), below, Int32(0))
                )
            cta0 = inc - my_ctas
            total_ctas = cute.arch.shuffle_sync(inc, Int32(NUM_EXPERTS - 1))

            if lane < Int32(NUM_EXPERTS):
                row0 = cta0 * tile
                exp_row0[lane] = row0
                exp_cta0[lane] = cta0
                exp_ctas[lane] = my_ctas
                exp_pad_start[lane] = row0 + my_count
                exp_pad_end[lane] = (cta0 + my_ctas) * tile

            if lane == Int32(0):
                meta[META_PADDED_TOKENS] = total_ctas * tile
                meta[META_NUM_CTAS] = total_ctas

        cute.arch.sync_threads()

        # Pass 2: all 256 threads scatter token mappings, CTA map & -1 padding
        if tid < num_tokens:
            if Uint32(e) < Uint32(NUM_EXPERTS):
                perm = exp_row0[e] + warp_base[warp, e] + rk
                meta[META_EXPANDED_TO_PERMUTED + tid] = perm
                meta[META_PERMUTED_TO_TOKEN + perm] = tid
            else:
                meta[META_EXPANDED_TO_PERMUTED + tid] = Int32(-1)

        pad_exp = tid >> Int32(4)  # 0..15
        pad_sub = tid & Int32(15)  # 0..15
        c0 = exp_cta0[pad_exp]
        nc = exp_ctas[pad_exp]
        p_s = exp_pad_start[pad_exp]
        p_e = exp_pad_end[pad_exp]
        j = pad_sub
        while j < nc:
            meta[META_CTA_BATCH + c0 + j] = pad_exp
            meta[META_CTA_LIMIT + c0 + j] = cutlass.min((c0 + j + Int32(1)) * tile, p_s)
            j = j + Int32(16)
        p = p_s + pad_sub
        while p < p_e:
            meta[META_PERMUTED_TO_TOKEN + p] = Int32(-1)
            p = p + Int32(16)


class ZayaMoeMetaClusterKernel:
    """1-Cluster 8-CTA x 16-warp (4096T) SM100 DSMEM PDL kernel for M <= 4096.

    Assigns warps interleaved across all 8 CTAs (`t = (warp * 8 + cta) * 32 + lane`)
    so every SM receives balanced load within 32 tokens for any `M <= 4096` with
    exactly 1 token per thread (zero chunk loop, zero register arrays).
    """

    def __init__(self, use_pdl: bool = True):
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self,
        topk_ids: cute.Tensor,
        meta: cute.Tensor,
        num_tokens: Int32,
        tile: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(topk_ids, meta, num_tokens, tile).launch(
            grid=(8, 1, 1),
            block=(512, 1, 1),
            cluster=(8, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        topk_ids: cute.Tensor,
        meta: cute.Tensor,
        num_tokens: Int32,
        tile: Int32,
    ) -> None:
        smem = cutlass.memory.SmemAllocator()
        cta_counts = smem.allocate_tensor(Int32, cute.make_layout((NUM_EXPERTS,)))
        warp_counts = smem.allocate_tensor(Int32, cute.make_layout((16, NUM_EXPERTS)))
        warp_base = smem.allocate_tensor(Int32, cute.make_layout((16, NUM_EXPERTS)))
        exp_cta_base = smem.allocate_tensor(Int32, cute.make_layout((NUM_EXPERTS,)))
        exp_cta0 = smem.allocate_tensor(Int32, cute.make_layout((NUM_EXPERTS,)))
        exp_ctas = smem.allocate_tensor(Int32, cute.make_layout((NUM_EXPERTS,)))
        exp_pad_start = smem.allocate_tensor(Int32, cute.make_layout((NUM_EXPERTS,)))
        exp_pad_end = smem.allocate_tensor(Int32, cute.make_layout((NUM_EXPERTS,)))

        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()

        cta = cute.arch.block_idx_in_cluster()  # 0..7
        tid = cute.arch.thread_idx()[0]  # 0..511
        warp = tid >> Int32(5)  # 0..15
        lane = tid & Int32(31)  # 0..31

        base_t = (warp * Int32(8) + cta) * Int32(32)
        t = base_t + lane
        e = Int32(NUM_EXPERTS)
        rk = Int32(0)
        my_w_cnt = Int32(0)

        if base_t < num_tokens:
            if t < num_tokens:
                e = topk_ids[t]
            c_mask = Uint32(0)
            for exp in cutlass.range_constexpr(NUM_EXPERTS):
                v = cute.arch.vote_ballot_sync(e == Int32(exp))
                c_mask = Uint32(cutlass.select_(lane == Int32(exp), v, c_mask))

            is_valid = Uint32(e) < Uint32(NUM_EXPERTS)
            safe_e = Int32(cutlass.select_(is_valid, e, Int32(0)))
            tok_mask = cute.arch.shuffle_sync(c_mask, safe_e)
            earlier = (Uint32(1) << Uint32(lane)) - Uint32(1)
            rk = Int32(cute.arch.popc(tok_mask & earlier))
            my_w_cnt = Int32(cute.arch.popc(c_mask))

        if lane < Int32(NUM_EXPERTS):
            warp_counts[warp, lane] = my_w_cnt
        cute.arch.sync_threads()

        # Warp 0 reduces local 16 warps and publishes cta_counts to DSMEM
        if warp == Int32(0) and lane < Int32(NUM_EXPERTS):
            c_sum = Int32(0)
            for w in cutlass.range_constexpr(16):
                cw = warp_counts[w, lane]
                warp_base[w, lane] = c_sum
                c_sum = c_sum + cw
            cta_counts[lane] = c_sum

        cute.arch.cluster_arrive(aligned=True)
        cute.arch.cluster_wait()

        # Every CTA's Warp 0 reads all 8 peers' cta_counts via DSMEM
        if warp == Int32(0):
            prefix_before = Int32(0)
            total_cnt = Int32(0)
            if lane < Int32(NUM_EXPERTS):
                for peer in cutlass.range_constexpr(8):
                    pc = _ld_dsmem_i32(cta_counts.iterator, lane, Int32(peer))
                    prefix_before = prefix_before + Int32(
                        cutlass.select_(Int32(peer) < cta, pc, Int32(0))
                    )
                    total_cnt = total_cnt + pc

            my_ctas = Int32(Uint32(total_cnt + tile - Int32(1)) // Uint32(tile))
            inc = my_ctas
            for s in cutlass.range_constexpr(4):
                below = cute.arch.shuffle_sync_up(inc, 1 << s)
                inc = inc + Int32(
                    cutlass.select_(lane >= Int32(1 << s), below, Int32(0))
                )
            cta0 = inc - my_ctas
            total_ctas = cute.arch.shuffle_sync(inc, Int32(NUM_EXPERTS - 1))

            if lane < Int32(NUM_EXPERTS):
                row0 = cta0 * tile
                exp_cta_base[lane] = row0 + prefix_before
                exp_cta0[lane] = cta0
                exp_ctas[lane] = my_ctas
                exp_pad_start[lane] = row0 + total_cnt
                exp_pad_end[lane] = (cta0 + my_ctas) * tile

            if cta == Int32(0) and lane == Int32(0):
                meta[META_PADDED_TOKENS] = total_ctas * tile
                meta[META_NUM_CTAS] = total_ctas

        cute.arch.sync_threads()
        # Relaxed arrive signals DSMEM reads are done without an unneeded
        # cluster release fence, overlapping exit cluster_wait with scatter.
        cute.arch.cluster_arrive_relaxed(aligned=True)

        # Pass 2: 4096 threads across 8 SMs scatter token maps in parallel
        if t < num_tokens:
            if Uint32(e) < Uint32(NUM_EXPERTS):
                perm = exp_cta_base[e] + warp_base[warp, e] + rk
                meta[META_EXPANDED_TO_PERMUTED + t] = perm
                meta[META_PERMUTED_TO_TOKEN + perm] = t
            else:
                meta[META_EXPANDED_TO_PERMUTED + t] = Int32(-1)

        # Each CTA owns 2 experts (256 threads per expert) for CTA map & pad fill
        local_e = tid >> Int32(8)  # 0 or 1
        sub = tid & Int32(255)  # 0..255
        e_idx = cta * Int32(2) + local_e
        c0 = exp_cta0[e_idx]
        nc = exp_ctas[e_idx]
        p_s = exp_pad_start[e_idx]
        p_e = exp_pad_end[e_idx]
        j = sub
        while j < nc:
            meta[META_CTA_BATCH + c0 + j] = e_idx
            meta[META_CTA_LIMIT + c0 + j] = cutlass.min((c0 + j + Int32(1)) * tile, p_s)
            j = j + Int32(256)
        p = p_s + sub
        while p < p_e:
            meta[META_PERMUTED_TO_TOKEN + p] = Int32(-1)
            p = p + Int32(256)

        # Guarantee all peer DSMEM reads completed before any CTA tears down SMEM
        cute.arch.cluster_wait()


@functools.cache
def compile_moe_meta_warp(use_pdl: bool = True):
    """Compile and cache the 1-warp (M <= 32) metadata kernel."""
    return cute.compile(
        ZayaMoeMetaWarpKernel(use_pdl=use_pdl),
        make_fake_tensor(Int32, (cute.sym_int32(),), (1,), assumed_align=4),
        make_fake_tensor(Int32, (cute.sym_int32(),), (1,), assumed_align=16),
        Int32(24),
        Int32(8),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@functools.cache
def compile_moe_meta_block(use_pdl: bool = True):
    """Compile and cache the 1-CTA 8-warp (32 < M <= 256) metadata kernel."""
    return cute.compile(
        ZayaMoeMetaBlockKernel(use_pdl=use_pdl),
        make_fake_tensor(Int32, (cute.sym_int32(),), (1,), assumed_align=4),
        make_fake_tensor(Int32, (cute.sym_int32(),), (1,), assumed_align=16),
        Int32(128),
        Int32(8),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


@functools.cache
def compile_moe_meta_cluster(use_pdl: bool = True):
    """Compile and cache the 8-CTA cluster (256 < M <= 4096) metadata kernel."""
    return cute.compile(
        ZayaMoeMetaClusterKernel(use_pdl=use_pdl),
        make_fake_tensor(Int32, (cute.sym_int32(),), (1,), assumed_align=4),
        make_fake_tensor(Int32, (cute.sym_int32(),), (1,), assumed_align=16),
        Int32(1024),
        Int32(64),
        make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def cutedsl_build_moe_routing_meta(
    topk_ids_1d: torch.Tensor,
    meta_buf: torch.Tensor,
    num_tokens: int,
    tile_n: int,
    *,
    use_pdl: bool = True,
) -> None:
    """Launch the CuTeDSL metadata kernel on the current stream."""
    if num_tokens <= WARP_MAX_TOKENS:
        fn = compile_moe_meta_warp(use_pdl=use_pdl)
    elif num_tokens <= SINGLE_CTA_MAX_TOKENS:
        fn = compile_moe_meta_block(use_pdl=use_pdl)
    else:
        assert num_tokens <= BLOCK_MAX_TOKENS, (
            f"num_tokens={num_tokens} exceeds BLOCK_MAX_TOKENS={BLOCK_MAX_TOKENS}"
        )
        fn = compile_moe_meta_cluster(use_pdl=use_pdl)
    fn(topk_ids_1d, meta_buf, num_tokens, tile_n)


@functools.cache
def get_mxfp8_da_moe_op():
    """Return a FlashInfer SM100 MoE op supporting MXFP8 DA `do_finalize=False`.

    Needs flashinfer#10338 (see `flashinfer_mxfp8_da_patch`). If the
    installed launcher source carries it (a release with the fix, or the image
    build's in-place patch) and the op is JIT-built from that source, this is
    FlashInfer's own op. Otherwise (stock 0.7.3 source, or a prebuilt
    flashinfer-jit-cache op that ignores the source) it JIT-builds a patched
    copy in the FlashInfer workspace without touching site-packages. Returns
    `None`, falling back to stock MoE routing, if neither works.
    """
    if not (
        current_platform.is_cuda() and current_platform.is_device_capability_family(100)
    ):
        return None
    try:
        from flashinfer.fused_moe import core
        from flashinfer.jit.fused_moe import gen_trtllm_gen_fused_moe_sm100_module

        from .flashinfer_mxfp8_da_patch import (
            PATCHED,
            STOCK,
            UPSTREAM_PR,
            installed_launcher_path,
            patch_source,
            patch_state,
        )

        orig_cu = installed_launcher_path()
        if orig_cu is None:
            logger.warning_once(
                "ZAYA: FlashInfer launcher source not found; MXFP8 DA routing "
                "off, using stock MoE routing."
            )
            return None
        src = orig_cu.read_text()
        state = patch_state(src)
        spec = gen_trtllm_gen_fused_moe_sm100_module()
        if state == PATCHED and not spec.is_aot:
            op = core.get_trtllm_moe_sm100_module().moe_op
            logger.info_once(
                "ZAYA: MXFP8 DA routing on (installed FlashInfer has %s).",
                UPSTREAM_PR,
            )
            return op
        if state not in (STOCK, PATCHED):
            logger.warning_once(
                "ZAYA: FlashInfer launcher source matches neither stock 0.7.3 "
                "nor %s; MXFP8 DA routing off, using stock MoE routing.",
                UPSTREAM_PR,
            )
            return None

        from flashinfer.jit.core import gen_jit_spec
        from flashinfer.jit.cubin_loader import setup_cubin_loader
        from flashinfer.jit.env import FLASHINFER_WORKSPACE_DIR

        patch_dir = os.path.join(
            str(FLASHINFER_WORKSPACE_DIR), "zaya_mxfp8_da_nofin_src"
        )
        os.makedirs(patch_dir, exist_ok=True)
        patched_cu = os.path.join(patch_dir, "trtllm_fused_moe_kernel_launcher.cu")
        patched_src = patch_source(src)
        need_write = not os.path.exists(patched_cu)
        if not need_write:
            with open(patched_cu) as f:
                need_write = f.read() != patched_src
        if need_write:
            tmp_cu = f"{patched_cu}.{os.getpid()}.tmp"
            with open(tmp_cu, "w") as f:
                f.write(patched_src)
            os.replace(tmp_cu, patched_cu)

        patched_sources = [
            patched_cu if str(s).endswith("trtllm_fused_moe_kernel_launcher.cu") else s
            for s in spec.sources
        ]
        patched_spec = gen_jit_spec(
            "trtllm_gen_fused_moe_sm100_mxfp8_da_nofin_v2",
            patched_sources,
            extra_cflags=spec.extra_cflags,
            extra_cuda_cflags=spec.extra_cuda_cflags,
            extra_ldflags=spec.extra_ldflags,
            extra_include_paths=spec.extra_include_dirs,
            needs_device_linking=spec.needs_device_linking,
        )
        op = patched_spec.build_and_load()
        setup_cubin_loader(str(patched_spec.get_library_path()))
        logger.info_once(
            "ZAYA: MXFP8 DA routing on (JIT-built patched FlashInfer copy, %s; "
            "apply it at image build to skip this: %s).",
            UPSTREAM_PR,
            "python vllm/models/zaya/nvidia/flashinfer_mxfp8_da_patch.py",
        )
        return op
    except Exception as exc:
        logger.warning_once(
            "ZAYA: MXFP8 DA routing off (%s); using stock MoE routing.",
            exc,
        )
        return None
