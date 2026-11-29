# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CuTe DSL small-M block-FP8 GEMM kernels for DeepGEMM packed UE8M0 scales.

Provides two Blackwell (SM100/SM103) decode-oriented kernels reading
DeepGEMM's MN-major TMA-aligned packed int32 UE8M0 scale tensors in place:

- ``CuteSkinnyFp8Ue8m0Gemm``: W8A8 FP8 GEMM for pre-quantized FP8 activations
  (e.g. attention ``o_proj``).
- ``CuteSkinnyFp8W8A16Ue8m0Gemm``: W8A16 GEMM taking BF16/FP16 activations
  directly against FP8 weights, skipping dynamic FP8 activation quantization
  at small decode token counts (e.g. ``fused_qkv_a_proj``, shared experts).
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cuda.bindings.driver import CUstream
from cutlass import const_expr

from vllm.cute_utils import recast_val

_PREFETCH_TILES = 2
# FP8 elements per vectorized (16-byte) load.
_VEC = 16
# BF16/FP16 elements per vectorized (16-byte) load (2 loads cover _VEC=16).
_A_VEC_16BIT = 8
# K and N extent of one weight scale block, and K extent of one activation
# scale group.
_BLOCK = 128
# Four UE8M0 (8-bit exponent) scales packed per int32 in DeepGEMM SM100+ layout.
_UE8M0_PACK = 4


def _unpack_ue8m0_scale(
    packed_word: cutlass.Int32, byte_shift: cutlass.Uint32
) -> cutlass.Float32:
    """Decode one UE8M0 byte from a DeepGEMM packed int32 scale word to FP32."""
    word_u32 = recast_val(packed_word, cutlass.Uint32)
    exp_u32 = (word_u32 >> byte_shift) & cutlass.Uint32(0xFF)
    return recast_val(exp_u32 << cutlass.Uint32(23), cutlass.Float32)


class CuteSkinnyFp8Ue8m0Gemm:
    """Low-latency W8A8 block-scaled FP8 GEMM for DeepGEMM packed UE8M0 scales.

    Computes ``C[M, N] = (A[M, K] * As) @ (B[N, K] * Bs).T`` where ``A`` and
    ``B`` are FP8 E4M3FN row-major tensors and ``As`` / ``Bs`` are DeepGEMM
    MN-major TMA-aligned packed ``int32`` UE8M0 scale tensors (4 K-groups of
    128 elements packed per ``int32`` word).

    Each CTA owns ``outputs_per_block`` consecutive output columns inside one
    128-row weight scale block. Every thread streams 16 contiguous FP8 values
    of K per tile, unpacks one UE8M0 weight and activation scale per 128-K
    group in registers, and reduces partial FP32 sums across the CTA.
    """

    def __init__(
        self,
        *,
        out_type,
        num_rows: int,
        block_size: int,
        outputs_per_block: int,
        static_k: int,
        use_pdl: bool = False,
    ) -> None:
        if block_size % cute.arch.WARP_SIZE != 0:
            raise ValueError("block_size must be a multiple of the warp size")
        if _BLOCK % outputs_per_block != 0:
            raise ValueError("outputs_per_block must divide 128")
        k_tile_size = block_size * _VEC
        if k_tile_size % _BLOCK != 0:
            raise ValueError("block_size * 16 must be a multiple of 128")
        if static_k % k_tile_size or static_k < k_tile_size:
            raise ValueError("static K must be a whole number of tiles")
        self.out_type = out_type
        self.num_rows = num_rows
        self.block_size = block_size
        self.outputs_per_block = outputs_per_block
        self.static_k = static_k
        self.use_pdl = use_pdl
        self.num_warps = block_size // cute.arch.WARP_SIZE
        self.num_prefetch = min(_PREFETCH_TILES, static_k // k_tile_size)

    @cute.jit
    def __call__(
        self,
        gA: cute.Tensor,
        gAs: cute.Tensor,
        gB: cute.Tensor,
        gBs: cute.Tensor,
        gC: cute.Tensor,
        stream: CUstream,
    ) -> None:
        n = cute.size(gB, mode=[0])
        copy_a = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            cutlass.Float8E4M3FN,
            num_bits_per_copy=128,
            load_cache_mode=cute.nvgpu.LoadCacheMode.ALWAYS,
        )
        copy_b = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            cutlass.Float8E4M3FN,
            num_bits_per_copy=128,
            load_cache_mode=cute.nvgpu.LoadCacheMode.STREAMING,
        )
        self.kernel(gA, gAs, gB, gBs, gC, copy_a, copy_b).launch(
            grid=[cute.ceil_div(n, self.outputs_per_block), 1, 1],
            block=[self.block_size, 1, 1],
            smem=self.num_rows * self.outputs_per_block * self.num_warps * 4,
            stream=stream,
            use_pdl=self.use_pdl,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        gA: cute.Tensor,
        gAs: cute.Tensor,
        gB: cute.Tensor,
        gBs: cute.Tensor,
        gC: cute.Tensor,
        copy_a: cute.CopyAtom,
        copy_b: cute.CopyAtom,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        block_idx, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.warp_idx()

        num_rows: cutlass.Constexpr = self.num_rows
        outputs_per_block: cutlass.Constexpr = self.outputs_per_block
        block_size: cutlass.Constexpr = self.block_size
        num_warps: cutlass.Constexpr = self.num_warps
        k_tile_size: cutlass.Constexpr = block_size * _VEC
        num_k_tiles: cutlass.Constexpr = self.static_k // k_tile_size
        num_prefetch: cutlass.Constexpr = self.num_prefetch
        groups_per_tile: cutlass.Constexpr = k_tile_size // _BLOCK
        lanes_per_group: cutlass.Constexpr = _BLOCK // _VEC
        thread_group = tidx // lanes_per_group
        packs_per_tile: cutlass.Constexpr = groups_per_tile // _UE8M0_PACK
        thread_pack = thread_group // _UE8M0_PACK
        byte_shift = recast_val((thread_group % _UE8M0_PACK) * 8, cutlass.Uint32)

        acc = cute.make_rmem_tensor(
            cute.make_layout(
                (num_rows, outputs_per_block), stride=(outputs_per_block, 1)
            ),
            cutlass.Float32,
        )
        acc.fill(0.0)

        n_base = block_idx * outputs_per_block

        gA_vec = cute.logical_divide(gA, (None, _VEC))
        gB_vec = cute.logical_divide(gB, (None, _VEC))
        tA_all = cute.logical_divide(gA_vec, (None, (None, block_size)))
        tB_all = cute.logical_divide(gB_vec, (None, (None, block_size)))
        tA = tA_all[None, (None, (tidx, None))]

        a_regs = cute.make_rmem_tensor(
            cute.make_layout((num_rows, _VEC), stride=(_VEC, 1)),
            cutlass.Float8E4M3FN,
        )
        b_tiles = cute.make_rmem_tensor(
            cute.make_layout(
                (num_prefetch, outputs_per_block, _VEC),
                stride=(outputs_per_block * _VEC, _VEC, 1),
            ),
            cutlass.Float8E4M3FN,
        )
        b_regs = cute.make_rmem_tensor(
            cute.make_layout((outputs_per_block, _VEC), stride=(_VEC, 1)),
            cutlass.Float8E4M3FN,
        )

        # Prefetch weights before PDL wait so loads overlap upstream tail.
        for k_tile in cutlass.range_constexpr(num_prefetch):
            for ni in cutlass.range_constexpr(outputs_per_block):
                tB_n = tB_all[n_base + ni, (None, (tidx, None))]
                cute.copy(copy_b, tB_n[None, k_tile], b_tiles[k_tile, ni, None])

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        for k_tile in cutlass.range_constexpr(num_k_tiles):
            if const_expr(k_tile < num_prefetch):
                b_f32 = b_tiles[k_tile, None, None].load().to(cutlass.Float32)
            else:
                for ni in cutlass.range_constexpr(outputs_per_block):
                    tB_n = tB_all[n_base + ni, (None, (tidx, None))]
                    cute.copy(copy_b, tB_n[None, k_tile], b_regs[ni, None])
                b_f32 = b_regs.load().to(cutlass.Float32)

            for mi in cutlass.range_constexpr(num_rows):
                cute.copy(copy_a, tA[mi, None, k_tile], a_regs[mi, None])

            k_pack = k_tile * packs_per_tile + thread_pack
            w_scale = _unpack_ue8m0_scale(gBs[n_base, k_pack], byte_shift)
            for mi in cutlass.range_constexpr(num_rows):
                a_f32 = a_regs[mi, None].load().to(cutlass.Float32)
                a_scale = _unpack_ue8m0_scale(gAs[mi, k_pack], byte_shift)
                scale = a_scale * w_scale
                for ni in cutlass.range_constexpr(outputs_per_block):
                    dot = cutlass.Float32(0.0)
                    for vi in cutlass.range_constexpr(_VEC):
                        dot += a_f32[vi] * b_f32[ni, vi]
                    acc[mi, ni] += dot * scale

        for mi in cutlass.range_constexpr(num_rows):
            for ni in cutlass.range_constexpr(outputs_per_block):
                acc[mi, ni] = cute.arch.warp_reduction_sum(acc[mi, ni])

        smem_layout = cute.make_layout(
            (num_rows, outputs_per_block, num_warps),
            stride=(outputs_per_block * num_warps, num_warps, 1),
        )
        smem = cutlass.utils.SmemAllocator()
        partials = smem.allocate_tensor(cutlass.Float32, smem_layout, byte_alignment=16)
        with cute.arch.elect_one():
            for mi in cutlass.range_constexpr(num_rows):
                for ni in cutlass.range_constexpr(outputs_per_block):
                    partials[mi, ni, warp_idx] = acc[mi, ni]

        cute.arch.sync_threads()
        if tidx == 0:
            for mi in cutlass.range_constexpr(num_rows):
                for ni in cutlass.range_constexpr(outputs_per_block):
                    total = (
                        partials[mi, ni, None]
                        .load()
                        .reduce(
                            cute.ReductionOp.ADD,
                            init_val=cutlass.Float32(0.0),
                            reduction_profile=0,
                        )
                    )
                    gC[mi, n_base + ni] = cutlass.Float32(total).to(self.out_type)

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


class CuteSkinnyFp8W8A16Ue8m0Gemm:
    """Low-latency W8A16 block-scaled FP8 GEMM (BF16/FP16 A, FP8 B, UE8M0 Bs).

    Computes ``C[M, N] = A[M, K] @ (B[N, K] * Bs).T`` directly from BF16/FP16
    activations and DeepGEMM-prepared FP8 weights with MN-major packed int32
    UE8M0 128x128 block scales (``Bs``), eliminating the separate FP8
    activation quantization launch at small decode token counts.
    """

    def __init__(
        self,
        *,
        in_type,
        out_type,
        num_rows: int,
        block_size: int,
        outputs_per_block: int,
        static_k: int,
        use_pdl: bool = False,
    ) -> None:
        if block_size % cute.arch.WARP_SIZE != 0:
            raise ValueError("block_size must be a multiple of the warp size")
        if _BLOCK % outputs_per_block != 0:
            raise ValueError("outputs_per_block must divide 128")
        k_tile_size = block_size * _VEC
        if k_tile_size % _BLOCK != 0:
            raise ValueError("block_size * 16 must be a multiple of 128")
        if static_k % k_tile_size or static_k < k_tile_size:
            raise ValueError("static K must be a whole number of tiles")
        self.in_type = in_type
        self.out_type = out_type
        self.num_rows = num_rows
        self.block_size = block_size
        self.outputs_per_block = outputs_per_block
        self.static_k = static_k
        self.use_pdl = use_pdl
        self.num_warps = block_size // cute.arch.WARP_SIZE
        self.num_prefetch = min(_PREFETCH_TILES, static_k // k_tile_size)

    @cute.jit
    def __call__(
        self,
        gA: cute.Tensor,
        gB: cute.Tensor,
        gBs: cute.Tensor,
        gC: cute.Tensor,
        stream: CUstream,
    ) -> None:
        n = cute.size(gB, mode=[0])
        copy_a = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            self.in_type,
            num_bits_per_copy=128,
            load_cache_mode=cute.nvgpu.LoadCacheMode.ALWAYS,
        )
        copy_b = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            cutlass.Float8E4M3FN,
            num_bits_per_copy=128,
            load_cache_mode=cute.nvgpu.LoadCacheMode.STREAMING,
        )
        self.kernel(gA, gB, gBs, gC, copy_a, copy_b).launch(
            grid=[cute.ceil_div(n, self.outputs_per_block), 1, 1],
            block=[self.block_size, 1, 1],
            smem=self.num_rows * self.outputs_per_block * self.num_warps * 4,
            stream=stream,
            use_pdl=self.use_pdl,
            min_blocks_per_mp=1,
        )

    @cute.kernel
    def kernel(
        self,
        gA: cute.Tensor,
        gB: cute.Tensor,
        gBs: cute.Tensor,
        gC: cute.Tensor,
        copy_a: cute.CopyAtom,
        copy_b: cute.CopyAtom,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        block_idx, _, _ = cute.arch.block_idx()
        warp_idx = cute.arch.warp_idx()

        num_rows: cutlass.Constexpr = self.num_rows
        outputs_per_block: cutlass.Constexpr = self.outputs_per_block
        block_size: cutlass.Constexpr = self.block_size
        num_warps: cutlass.Constexpr = self.num_warps
        k_tile_size: cutlass.Constexpr = block_size * _VEC
        num_k_tiles: cutlass.Constexpr = self.static_k // k_tile_size
        num_prefetch: cutlass.Constexpr = self.num_prefetch
        groups_per_tile: cutlass.Constexpr = k_tile_size // _BLOCK
        lanes_per_group: cutlass.Constexpr = _BLOCK // _VEC
        thread_group = tidx // lanes_per_group
        packs_per_tile: cutlass.Constexpr = groups_per_tile // _UE8M0_PACK
        thread_pack = thread_group // _UE8M0_PACK
        byte_shift = recast_val((thread_group % _UE8M0_PACK) * 8, cutlass.Uint32)

        acc = cute.make_rmem_tensor(
            cute.make_layout(
                (num_rows, outputs_per_block), stride=(outputs_per_block, 1)
            ),
            cutlass.Float32,
        )
        acc.fill(0.0)

        n_base = block_idx * outputs_per_block

        gA_vec = cute.logical_divide(gA, (None, _VEC))
        gB_vec = cute.logical_divide(gB, (None, _VEC))
        tA_all = cute.logical_divide(gA_vec, (None, (None, block_size)))
        tB_all = cute.logical_divide(gB_vec, (None, (None, block_size)))
        tA = tA_all[None, (None, (tidx, None))]
        tA_half = cute.logical_divide(tA, (None, _A_VEC_16BIT, None))

        a_row_regs = cute.make_rmem_tensor(
            cute.make_layout((_A_VEC_16BIT, 2), stride=(1, _A_VEC_16BIT)),
            self.in_type,
        )
        b_tiles = cute.make_rmem_tensor(
            cute.make_layout(
                (num_prefetch, outputs_per_block, _VEC),
                stride=(outputs_per_block * _VEC, _VEC, 1),
            ),
            cutlass.Float8E4M3FN,
        )
        b_regs = cute.make_rmem_tensor(
            cute.make_layout((outputs_per_block, _VEC), stride=(_VEC, 1)),
            cutlass.Float8E4M3FN,
        )

        # Prefetch weights before PDL wait to overlap with upstream tail.
        for k_tile in cutlass.range_constexpr(num_prefetch):
            for ni in cutlass.range_constexpr(outputs_per_block):
                tB_n = tB_all[n_base + ni, (None, (tidx, None))]
                cute.copy(copy_b, tB_n[None, k_tile], b_tiles[k_tile, ni, None])

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        for k_tile in cutlass.range_constexpr(num_k_tiles):
            if const_expr(k_tile < num_prefetch):
                b_f32 = b_tiles[k_tile, None, None].load().to(cutlass.Float32)
            else:
                for ni in cutlass.range_constexpr(outputs_per_block):
                    tB_n = tB_all[n_base + ni, (None, (tidx, None))]
                    cute.copy(copy_b, tB_n[None, k_tile], b_regs[ni, None])
                b_f32 = b_regs.load().to(cutlass.Float32)

            k_pack = k_tile * packs_per_tile + thread_pack
            w_scale = _unpack_ue8m0_scale(gBs[n_base, k_pack], byte_shift)

            for mi in cutlass.range_constexpr(num_rows):
                for sub in cutlass.range_constexpr(2):
                    cute.copy(
                        copy_a,
                        tA_half[mi, (None, sub), k_tile],
                        a_row_regs[None, sub],
                    )
                a_f32 = a_row_regs.load().to(cutlass.Float32)
                for ni in cutlass.range_constexpr(outputs_per_block):
                    dot = cutlass.Float32(0.0)
                    for sub in cutlass.range_constexpr(2):
                        for vj in cutlass.range_constexpr(_A_VEC_16BIT):
                            dot += a_f32[vj, sub] * b_f32[ni, sub * _A_VEC_16BIT + vj]
                    acc[mi, ni] += dot * w_scale

        for mi in cutlass.range_constexpr(num_rows):
            for ni in cutlass.range_constexpr(outputs_per_block):
                acc[mi, ni] = cute.arch.warp_reduction_sum(acc[mi, ni])

        smem_layout = cute.make_layout(
            (num_rows, outputs_per_block, num_warps),
            stride=(outputs_per_block * num_warps, num_warps, 1),
        )
        smem = cutlass.utils.SmemAllocator()
        partials = smem.allocate_tensor(cutlass.Float32, smem_layout, byte_alignment=16)
        with cute.arch.elect_one():
            for mi in cutlass.range_constexpr(num_rows):
                for ni in cutlass.range_constexpr(outputs_per_block):
                    partials[mi, ni, warp_idx] = acc[mi, ni]

        cute.arch.sync_threads()
        if tidx == 0:
            for mi in cutlass.range_constexpr(num_rows):
                for ni in cutlass.range_constexpr(outputs_per_block):
                    total = (
                        partials[mi, ni, None]
                        .load()
                        .reduce(
                            cute.ReductionOp.ADD,
                            init_val=cutlass.Float32(0.0),
                            reduction_profile=0,
                        )
                    )
                    gC[mi, n_base + ni] = cutlass.Float32(total).to(self.out_type)

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()
