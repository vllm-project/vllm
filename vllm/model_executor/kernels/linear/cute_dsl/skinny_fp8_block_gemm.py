# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Skinny block-FP8 GEMM (CuTe DSL) for the small-M token counts a plan lists."""

import functools
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings.driver import CUstream
from cutlass import const_expr

import vllm.envs as envs
from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
    ShapeDynamicSkinnyGemm,
)
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_cutedsl_helper import (
    CuTeDSLLaunchSpec,
    VllmCuTeDSLJitKernel,
)
from vllm.platforms import current_platform

_PREFETCH_TILES = 2
# FP8 elements per vectorized (16-byte) load.
_VEC = 16
# K and N extent of one weight scale block, and K extent of one activation
# scale group.
_BLOCK = 128


class CuteSkinnyFp8BlockGemm:
    """BF16 block-FP8 GEMM with per-K-group scaling, a CTA per few output columns."""

    def __init__(
        self,
        *,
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
            # Faster than no bound on most plan configs (ptxas allocates
            # registers differently).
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
        # K groups (of 128) per tile; this thread's group within a tile.
        groups_per_tile: cutlass.Constexpr = k_tile_size // _BLOCK
        lanes_per_group: cutlass.Constexpr = _BLOCK // _VEC
        thread_group = tidx // lanes_per_group

        acc = cute.make_rmem_tensor(
            cute.make_layout(
                (num_rows, outputs_per_block), stride=(outputs_per_block, 1)
            ),
            cutlass.Float32,
        )
        acc.fill(0.0)

        n_base = block_idx * outputs_per_block
        n_block = n_base // _BLOCK

        gA_vec = cute.logical_divide(gA, (None, _VEC))
        gB_vec = cute.logical_divide(gB, (None, _VEC))
        # (M/N, K_TILE, K_LANE, K_VEC) after both divides.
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

        # Weights do not depend on the previous kernel: prefetch before the
        # PDL wait so their loads overlap its tail.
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

            k_group = k_tile * groups_per_tile + thread_group
            w_scale = gBs[n_block, k_group]
            for mi in cutlass.range_constexpr(num_rows):
                # One row at a time to limit live registers.
                a_f32 = a_regs[mi, None].load().to(cutlass.Float32)
                scale = gAs[mi, k_group] * w_scale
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
        smem = cutlass.memory.SmemAllocator()
        partials = smem.allocate_tensor(cutlass.Float32, smem_layout, byte_alignment=16)
        if cute.arch.lane_idx() == 0:
            for mi in cutlass.range_constexpr(num_rows):
                for ni in cutlass.range_constexpr(outputs_per_block):
                    partials[mi, ni, warp_idx] = acc[mi, ni]

        cute.arch.sync_threads()
        # At most 16 x 2 outputs per CTA, so one thread stores them all.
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
                    gC[mi, n_base + ni] = cutlass.Float32(total).to(cutlass.BFloat16)

        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_launch_dependents()


@dataclass(frozen=True, slots=True)
class SkinnyFp8BlockGemmConfig:
    num_rows: int
    block_size: int
    outputs_per_block: int
    static_k: int


class ShapeDynamicSkinnyFp8BlockGemm(VllmCuTeDSLJitKernel[SkinnyFp8BlockGemmConfig]):
    @staticmethod
    def kernel(config: SkinnyFp8BlockGemmConfig) -> Any:
        # One GPU architecture per process, so PDL support is not in the key.
        return CuteSkinnyFp8BlockGemm(
            num_rows=config.num_rows,
            block_size=config.block_size,
            outputs_per_block=config.outputs_per_block,
            static_k=config.static_k,
            use_pdl=ShapeDynamicSkinnyGemm._use_pdl(),
        )

    def get_warmup_keys(
        self, configs: Iterable[SkinnyFp8BlockGemmConfig]
    ) -> list[SkinnyFp8BlockGemmConfig]:
        return list(configs)

    def warmup_inputs(self, compile_key: SkinnyFp8BlockGemmConfig) -> tuple[Any, ...]:
        from quack.compile_utils import make_fake_tensor

        m, k = compile_key.num_rows, compile_key.static_k
        n = cute.sym_int(divisibility=128)
        return (
            make_fake_tensor(cutlass.Float8E4M3FN, (m, k), divisibility=16),
            # Column-major activation scales, as the CUTLASS kernel takes them.
            make_fake_tensor(cutlass.Float32, (m, k // 128), leading_dim=0),
            make_fake_tensor(cutlass.Float8E4M3FN, (n, k), divisibility=16),
            make_fake_tensor(cutlass.Float32, (cute.sym_int(), k // 128)),
            make_fake_tensor(cutlass.BFloat16, (m, n), divisibility=1),
        )

    @kernel_launcher
    def __call__(
        self,
        a: torch.Tensor,
        a_scale: torch.Tensor,
        b: torch.Tensor,
        b_scale: torch.Tensor,
        config: SkinnyFp8BlockGemmConfig,
    ) -> CuTeDSLLaunchSpec[SkinnyFp8BlockGemmConfig]:
        """BF16 `(a * a_scale) @ (b * b_scale).T` with `cutlass_scaled_mm` layouts."""
        out = torch.empty(
            (a.shape[0], b.shape[0]), dtype=torch.bfloat16, device=a.device
        )
        return config, (a, a_scale, b, b_scale, out), out


shape_dynamic_skinny_fp8_block_gemm = ShapeDynamicSkinnyFp8BlockGemm()


SkinnyFp8BlockGemmPlan = dict[int, SkinnyFp8BlockGemmConfig]
_C = SkinnyFp8BlockGemmConfig

# B200, Qwen3.6-35B-A3B-FP8 (TP=1/2/4) and Qwen3.6-27B-FP8 (TP=1/2) local
# shapes. _C(num_rows, block_size, outputs_per_block, static_k).
SM100_SKINNY_FP8_BLOCK_GEMM_PLANS: dict[tuple[int, int], SkinnyFp8BlockGemmPlan] = {
    # Qwen3.6-35B-A3B TP1 GDN out_proj / attention o_proj.
    (2048, 4096): {
        1: _C(1, 256, 2, 4096),
        2: _C(2, 128, 2, 4096),
        4: _C(4, 64, 2, 4096),
        8: _C(8, 64, 4, 4096),
    },
    # Qwen3.6-35B-A3B TP1 shared-expert gate_up_proj.
    (1024, 2048): {
        1: _C(1, 128, 2, 2048),
        2: _C(2, 128, 2, 2048),
        4: _C(4, 128, 2, 2048),
        8: _C(8, 128, 1, 2048),
    },
    # Qwen3.6-35B-A3B TP1 shared-expert down_proj.
    (2048, 512): {
        1: _C(1, 32, 4, 512),
        2: _C(2, 32, 4, 512),
        4: _C(4, 32, 4, 512),
        8: _C(8, 32, 4, 512),
    },
    # Qwen3.6-35B-A3B TP1 attention qkv_proj.
    (9216, 2048): {
        1: _C(1, 64, 4, 2048),
    },
    # Qwen3.6-35B-A3B TP2 GDN in_proj_qkvz.
    (6144, 2048): {
        1: _C(1, 128, 4, 2048),
        2: _C(2, 32, 4, 2048),
    },
    # Qwen3.6-35B-A3B TP2 attention qkv_proj.
    (4608, 2048): {
        1: _C(1, 128, 4, 2048),
        2: _C(2, 128, 4, 2048),
    },
    # Qwen3.6-35B-A3B TP2 GDN out_proj / attention o_proj.
    (2048, 2048): {
        1: _C(1, 128, 4, 2048),
        2: _C(2, 128, 2, 2048),
        4: _C(4, 128, 2, 2048),
        8: _C(8, 32, 2, 2048),
    },
    # Qwen3.6-35B-A3B TP2 shared-expert gate_up_proj.
    (512, 2048): {
        1: _C(1, 128, 1, 2048),
        2: _C(2, 128, 1, 2048),
        4: _C(4, 128, 1, 2048),
        8: _C(8, 128, 1, 2048),
    },
    # Qwen3.6-35B-A3B TP4 GDN in_proj_qkvz.
    (3072, 2048): {
        1: _C(1, 128, 4, 2048),
        2: _C(2, 128, 2, 2048),
        4: _C(4, 32, 2, 2048),
    },
    # Qwen3.6-35B-A3B TP4 attention qkv_proj.
    (2304, 2048): {
        1: _C(1, 128, 4, 2048),
        2: _C(2, 128, 4, 2048),
        4: _C(4, 128, 2, 2048),
        8: _C(8, 32, 2, 2048),
    },
    # Qwen3.6-35B-A3B TP4 GDN out_proj / attention o_proj.
    (2048, 1024): {
        1: _C(1, 64, 4, 1024),
        2: _C(2, 64, 4, 1024),
        4: _C(4, 32, 4, 1024),
        8: _C(8, 32, 2, 1024),
    },
    # Qwen3.6-35B-A3B TP4 shared-expert gate_up_proj.
    (256, 2048): {
        1: _C(1, 128, 1, 2048),
        2: _C(2, 128, 1, 2048),
        4: _C(4, 128, 1, 2048),
        8: _C(8, 128, 1, 2048),
    },
    # Qwen3.6-27B TP1 GDN out_proj / attention o_proj.
    (5120, 6144): {
        1: _C(1, 128, 2, 6144),
        2: _C(2, 128, 1, 6144),
    },
    # Qwen3.6-27B TP1 MLP down_proj.
    (5120, 17408): {
        1: _C(1, 64, 2, 17408),
        2: _C(2, 64, 2, 17408),
    },
    # Qwen3.6-27B TP2 GDN out_proj / attention o_proj.
    (5120, 3072): {
        1: _C(1, 64, 2, 3072),
        2: _C(2, 64, 2, 3072),
    },
    # Qwen3.6-27B TP2 GDN in_proj_qkvz.
    (8192, 5120): {
        1: _C(1, 64, 2, 5120),
    },
    # Qwen3.6-27B TP2 attention qkv_proj.
    (7168, 5120): {
        1: _C(1, 32, 4, 5120),
        2: _C(2, 64, 4, 5120),
    },
    # Qwen3.6-27B TP2 MLP down_proj.
    (5120, 8704): {
        1: _C(1, 32, 1, 8704),
        2: _C(2, 32, 2, 8704),
    },
}

# B300, Qwen3.6-35B-A3B-FP8 local shapes at TP=1/2. _C(num_rows, block_size,
# outputs_per_block, static_k).
SM103_SKINNY_FP8_BLOCK_GEMM_PLANS: dict[tuple[int, int], SkinnyFp8BlockGemmPlan] = {
    # Qwen3.6-35B-A3B TP1 GDN out_proj / attention o_proj.
    (2048, 4096): {
        1: _C(1, 64, 1, 4096),
        2: _C(2, 128, 2, 4096),
        4: _C(4, 64, 2, 4096),
    },
    # Qwen3.6-35B-A3B shared-expert gate_up_proj (TP1).
    (1024, 2048): {
        1: _C(1, 128, 2, 2048),
        2: _C(2, 128, 2, 2048),
        4: _C(4, 128, 1, 2048),
    },
    # Qwen3.6-35B-A3B shared-expert down_proj (TP1).
    (2048, 512): {
        1: _C(1, 32, 2, 512),
        2: _C(2, 32, 2, 512),
        4: _C(4, 32, 2, 512),
    },
    # Qwen3.6-35B-A3B TP2 GDN in_proj_qkvz.
    (6144, 2048): {
        2: _C(2, 128, 2, 2048),
    },
    # Qwen3.6-35B-A3B TP2 attention qkv_proj.
    (4608, 2048): {
        2: _C(2, 128, 2, 2048),
    },
    # Qwen3.6-35B-A3B TP2 GDN out_proj / attention o_proj.
    (2048, 2048): {
        2: _C(2, 128, 2, 2048),
        4: _C(4, 128, 2, 2048),
    },
    # Qwen3.6-35B-A3B TP2 shared-expert gate_up_proj.
    (512, 2048): {
        2: _C(2, 128, 1, 2048),
        4: _C(4, 128, 1, 2048),
    },
}

SKINNY_FP8_BLOCK_GEMM_PLANS_BY_CAPABILITY: dict[
    tuple[int, int] | None, dict[tuple[int, int], SkinnyFp8BlockGemmPlan]
] = {
    (10, 0): SM100_SKINNY_FP8_BLOCK_GEMM_PLANS,
    (10, 3): SM103_SKINNY_FP8_BLOCK_GEMM_PLANS,
}


@functools.cache
def get_skinny_fp8_block_gemm_plan(n: int, k: int) -> SkinnyFp8BlockGemmPlan | None:
    """Return the token-count plan for an `(N, K)` block-FP8 weight on this device."""
    plans = SKINNY_FP8_BLOCK_GEMM_PLANS_BY_CAPABILITY.get(
        current_platform.get_device_capability()
    )
    # The skinny GEMM sums in a different order than the TRT-LLM / CUTLASS GEMM.
    if plans is None or envs.VLLM_BATCH_INVARIANT:
        return None
    return plans.get((n, k))
