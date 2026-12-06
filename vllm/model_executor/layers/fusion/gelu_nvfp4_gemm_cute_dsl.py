# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM100 CuTe DSL block-scaled NVFP4 GEMM with fused GeGLU + NVFP4 epilogue.

Fuses `gate_up_proj (NVFP4) -> GeGLU(tanh.approx.f32) -> BF16 round ->
NVFP4 E2M1 + swizzled E4M3 SF` in one persistent tcgen05 kernel, eliminating
the `[M, 2 * D]` BF16 intermediate HBM write and read (704 MB/layer at M=4096
for Gemma-4-31B).

Requires `gate_up_proj` weights and scales to be interleaved offline in 16-row
blocks `[gate_16, up_16, ...]` via `interleave_gate_up_nvfp4_weights`.

At decode sizes (`M <= _UNFUSED_MAX_ROWS`) the `gemma4_gate_up_gelu_nvfp4` op
runs the cute-dsl `gate_up` GEMM and the GeGLU + NVFP4 kernel back to back on
the same interleaved weights instead, which is faster there on B200.
"""

import functools
import os

import torch

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.platforms import current_platform
from vllm.utils.flashinfer import flashinfer_scaled_fp4_mm
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import direct_register_custom_op

logger = init_logger(__name__)

_HAS_CUTE_DSL = False
try:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import cutlass.pipeline as pipeline
    import cutlass.utils as utils
    import cutlass.utils.blackwell_helpers as sm100_utils
    import cutlass.utils.blockscaled_layout as blockscaled_utils
    from cutlass import Float32, Int32, Int64, Uint32, Uint64
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.arch import (
        griddepcontrol_launch_dependents,
        griddepcontrol_wait,
    )
    from cutlass.cute.nvgpu import cpasync, tcgen05
    from cutlass.cutlass_dsl import T, dsl_user_op
    from cutlass.pipeline import PipelineTmaUmma, PipelineUmmaAsync
    from flashinfer.cute_dsl.fp4_common import (
        FLOAT4_E2M1_MAX,
        FLOAT8_E4M3_MAX,
        cvt_e2m1x8_f32,
        cvt_f32_to_e4m3,
        fabs_f32,
        fmax_f32,
        fmin_f32,
        fp8_e4m3_to_f32,
        rcp_approx_ftz,
        st_global_u32,
    )
    from flashinfer.gemm.kernels.dense_blockscaled_gemm_sm100 import (
        Sm100BlockScaledPersistentDenseGemmKernel,
        _l2_cache_policy,
    )

    _HAS_CUTE_DSL = True
except ImportError:
    pass


def interleave_gate_up_nvfp4_weights(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Interleave stacked [gate; up] NVFP4 weight and raw (unswizzled) scales
    into 16-row alternating blocks [gate_16, up_16, ...].

    Each 32-row block maps cleanly to one 16-element NVFP4 output group so
    each epilogue thread in the fused SM100 GEMM holds both gate[0..15] and
    up[0..15] in local registers with zero cross-thread communication.
    """
    two_d = weight.shape[0]
    assert two_d % 32 == 0, f"Expected 2*D divisible by 32, got {two_d}"
    d = two_d // 2
    assert d % 16 == 0
    w = (
        weight.view(2, d // 16, 16, weight.shape[1])
        .transpose(0, 1)
        .reshape(two_d, weight.shape[1])
        .contiguous()
    )
    s = (
        weight_scale.view(2, d // 16, 16, weight_scale.shape[1])
        .transpose(0, 1)
        .reshape(two_d, weight_scale.shape[1])
        .contiguous()
    )
    return w, s


def _build_kernel_cls():
    """Return the CuTe DSL kernel class when cutlass + flashinfer exist."""
    assert _HAS_CUTE_DSL, "CuTe DSL + FlashInfer SM100 GEMM required"

    @dsl_user_op
    def tanh_approx_f32(a: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                T.f32(),
                [Float32(a).ir_value(loc=loc, ip=ip)],
                "tanh.approx.f32 $0, $1;",
                "=f,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def round_bf16_f32(a: Float32, *, loc=None, ip=None) -> Float32:
        return Float32(
            llvm.inline_asm(
                T.f32(),
                [Float32(a).ir_value(loc=loc, ip=ip)],
                "{ .reg .b16 b; cvt.rn.bf16.f32 b, $1; cvt.f32.bf16 $0, b; }",
                "=f,f",
                has_side_effects=False,
                is_align_stack=False,
                asm_dialect=llvm.AsmDialect.AD_ATT,
                loc=loc,
                ip=ip,
            )
        )

    @dsl_user_op
    def st_global_v2_u64(
        base_ptr: Int64, v0: Uint64, v1: Uint64, *, loc=None, ip=None
    ) -> None:
        llvm.inline_asm(
            None,
            [
                Int64(base_ptr).ir_value(loc=loc, ip=ip),
                Uint64(v0).ir_value(loc=loc, ip=ip),
                Uint64(v1).ir_value(loc=loc, ip=ip),
            ],
            "st.global.v2.u64 [$0], {$1, $2};",
            "l,l,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )

    @dsl_user_op
    def ptr_to_int64(ptr: cute.Pointer, *, loc=None, ip=None) -> Int64:
        return Int64(llvm.ptrtoint(T.i64(), ptr.llvm_ptr, loc=loc, ip=ip))

    @cute.jit
    def gelu_tanh_mul_quantize_16(
        acc_vals: cute.Tensor,
        base_idx: cutlass.Constexpr,
        alpha_val: Float32,
        global_scale_inv: Float32,
        rcp_global_scale_inv: Float32,
        rcp_6: Float32,
    ) -> tuple[Uint64, Uint32]:
        act = cute.make_rmem_tensor((16,), Float32)
        amax = Float32(0.0)
        for i in cutlass.range_constexpr(16):
            g = round_bf16_f32(acc_vals[base_idx + i] * alpha_val)
            u = round_bf16_f32(acc_vals[base_idx + 16 + i] * alpha_val)
            inner = Float32(0.7978845608028654) * (g + Float32(0.044715) * (g * g * g))
            t = tanh_approx_f32(inner)
            a = round_bf16_f32(Float32(0.5) * g * (Float32(1.0) + t) * u)
            act[i] = a
            amax = fmax_f32(amax, fabs_f32(a))

        sf_raw = fmin_f32(global_scale_inv * (amax * rcp_6), Float32(FLOAT8_E4M3_MAX))
        sf_u32 = cvt_f32_to_e4m3(sf_raw)
        sf_f32 = fp8_e4m3_to_f32(sf_u32)
        packed64 = Uint64(0)
        if sf_f32 != Float32(0.0):
            out_scale = rcp_approx_ftz(sf_f32 * rcp_global_scale_inv)
            p0 = cvt_e2m1x8_f32(
                act[0] * out_scale,
                act[1] * out_scale,
                act[2] * out_scale,
                act[3] * out_scale,
                act[4] * out_scale,
                act[5] * out_scale,
                act[6] * out_scale,
                act[7] * out_scale,
            )
            p1 = cvt_e2m1x8_f32(
                act[8] * out_scale,
                act[9] * out_scale,
                act[10] * out_scale,
                act[11] * out_scale,
                act[12] * out_scale,
                act[13] * out_scale,
                act[14] * out_scale,
                act[15] * out_scale,
            )
            packed64 = (Uint64(p1) << Uint64(32)) | Uint64(p0)
        return packed64, sf_u32 & Uint32(0xFF)

    class Sm100GeluNvfp4PersistentGemmKernel(Sm100BlockScaledPersistentDenseGemmKernel):
        """Persistent SM100 NVFP4 GEMM fusing GeGLU + NVFP4 quantization in
        registers inside the epilogue warps with zero BF16 HBM round-trip."""

        def __init__(
            self,
            mma_tiler_mn: tuple[int, int] = (128, 128),
            cluster_shape_mn: tuple[int, int] = (1, 1),
            use_prefetch: bool = False,
            enable_pdl: bool = False,
            mma_inst_tile_k: int = 4,
            a_l2_evict_first: bool = False,
            b_l2_evict_first: bool = False,
            a_l2_evict_last: bool = False,
            b_l2_evict_last: bool = False,
        ):
            assert mma_tiler_mn[1] == 128, "Fused epilogue requires tile_n == 128"
            super().__init__(
                sf_vec_size=16,
                mma_tiler_mn=mma_tiler_mn,
                cluster_shape_mn=cluster_shape_mn,
                use_prefetch=use_prefetch,
                enable_pdl=enable_pdl,
                per_token_alpha=None,
                mma_inst_tile_k=mma_inst_tile_k,
                a_l2_evict_first=a_l2_evict_first,
                b_l2_evict_first=b_l2_evict_first,
                a_l2_evict_last=a_l2_evict_last,
                b_l2_evict_last=b_l2_evict_last,
            )

        def _prepare_tma_ab_only(
            self,
            a_tensor: cute.Tensor,
            b_tensor: cute.Tensor,
            sfa_tensor: cute.Tensor,
            sfb_tensor: cute.Tensor,
        ):
            self.a_dtype = a_tensor.element_type
            self.b_dtype = b_tensor.element_type
            self.sf_dtype = sfa_tensor.element_type
            self.c_dtype = cutlass.BFloat16
            self.a_major_mode = utils.LayoutEnum.from_tensor(a_tensor).mma_major_mode()
            self.b_major_mode = utils.LayoutEnum.from_tensor(b_tensor).mma_major_mode()
            self.c_layout = utils.LayoutEnum.ROW_MAJOR

            self._setup_attributes()

            sfa_layout = blockscaled_utils.tile_atom_to_shape_SF(
                a_tensor.shape, self.sf_vec_size
            )
            sfa_tensor = cute.make_tensor(sfa_tensor.iterator, sfa_layout)
            sfb_layout = blockscaled_utils.tile_atom_to_shape_SF(
                b_tensor.shape, self.sf_vec_size
            )
            sfb_tensor = cute.make_tensor(sfb_tensor.iterator, sfb_layout)

            tiled_mma = sm100_utils.make_blockscaled_trivial_tiled_mma(
                self.a_dtype,
                self.b_dtype,
                self.a_major_mode,
                self.b_major_mode,
                self.sf_dtype,
                self.sf_vec_size,
                self.cta_group,
                self.mma_inst_shape_mnk[:2],
            )
            tiled_mma_sfb = sm100_utils.make_blockscaled_trivial_tiled_mma(
                self.a_dtype,
                self.b_dtype,
                self.a_major_mode,
                self.b_major_mode,
                self.sf_dtype,
                self.sf_vec_size,
                cute.nvgpu.tcgen05.CtaGroup.ONE,
                self.mma_inst_shape_mnk_sfb[:2],
            )
            atom_thr_size = cute.size(tiled_mma.thr_id.shape)

            a_op = sm100_utils.cluster_shape_to_tma_atom_A(
                self.cluster_shape_mn, tiled_mma.thr_id
            )
            a_smem_layout = cute.slice_(
                self.a_smem_layout_staged, (None, None, None, 0)
            )
            tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                a_op,
                a_tensor,
                a_smem_layout,
                self.mma_tiler,
                tiled_mma,
                self.cluster_layout_vmnk.shape,
            )

            b_op = sm100_utils.cluster_shape_to_tma_atom_B(
                self.cluster_shape_mn, tiled_mma.thr_id
            )
            b_smem_layout = cute.slice_(
                self.b_smem_layout_staged, (None, None, None, 0)
            )
            tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
                b_op,
                b_tensor,
                b_smem_layout,
                self.mma_tiler,
                tiled_mma,
                self.cluster_layout_vmnk.shape,
            )

            sfa_op = sm100_utils.cluster_shape_to_tma_atom_A(
                self.cluster_shape_mn, tiled_mma.thr_id
            )
            sfa_smem_layout = cute.slice_(
                self.sfa_smem_layout_staged, (None, None, None, 0)
            )
            tma_atom_sfa, tma_tensor_sfa = cute.nvgpu.make_tiled_tma_atom_A(
                sfa_op,
                sfa_tensor,
                sfa_smem_layout,
                self.mma_tiler,
                tiled_mma,
                self.cluster_layout_vmnk.shape,
                internal_type=cutlass.Int16,
            )

            sfb_op = sm100_utils.cluster_shape_to_tma_atom_SFB(
                self.cluster_shape_mn, tiled_mma.thr_id
            )
            sfb_smem_layout = cute.slice_(
                self.sfb_smem_layout_staged, (None, None, None, 0)
            )
            tma_atom_sfb, tma_tensor_sfb = cute.nvgpu.make_tiled_tma_atom_B(
                sfb_op,
                sfb_tensor,
                sfb_smem_layout,
                self.mma_tiler_sfb,
                tiled_mma_sfb,
                self.cluster_layout_sfb_vmnk.shape,
                internal_type=cutlass.Int16,
            )

            a_copy_size = cute.size_in_bytes(self.a_dtype, a_smem_layout)
            b_copy_size = cute.size_in_bytes(self.b_dtype, b_smem_layout)
            sfa_copy_size = cute.size_in_bytes(self.sf_dtype, sfa_smem_layout)
            sfb_copy_size = cute.size_in_bytes(self.sf_dtype, sfb_smem_layout)
            self.num_tma_load_bytes = (
                a_copy_size + b_copy_size + sfa_copy_size + sfb_copy_size
            ) * atom_thr_size

            return (
                tiled_mma,
                tiled_mma_sfb,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                tma_atom_sfa,
                tma_tensor_sfa,
                tma_atom_sfb,
                tma_tensor_sfb,
            )

        @cute.jit
        def launch_fused(
            self,
            a_tensor: cute.Tensor,
            b_tensor: cute.Tensor,
            sfa_tensor: cute.Tensor,
            sfb_tensor: cute.Tensor,
            out_fp4_ptr: cute.Pointer,
            out_sf_ptr: cute.Pointer,
            alpha: cute.Tensor,
            down_global_scale_inv: cute.Tensor,
            real_m: Int32,
            real_n: Int32,
            sf_m: Int32,
            max_active_clusters: cutlass.Constexpr,
            stream: cuda.CUstream,
        ):
            (
                tiled_mma,
                tiled_mma_sfb,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                tma_atom_sfa,
                tma_tensor_sfa,
                tma_atom_sfb,
                tma_tensor_sfb,
            ) = self._prepare_tma_ab_only(a_tensor, b_tensor, sfa_tensor, sfb_tensor)

            c_identity = cute.make_identity_tensor((real_m, real_n, 1))
            self.tile_sched_params, grid = self._compute_grid(
                c_identity,
                self.cta_tile_shape_mnk,
                self.cluster_shape_mn,
                max_active_clusters,
            )
            self.buffer_align_bytes = 1024

            @cute.struct
            class SharedStorage:
                ab_full_mbar_ptr: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage]
                ab_empty_mbar_ptr: cute.struct.MemRange[
                    cutlass.Int64, self.num_ab_stage
                ]
                acc_full_mbar_ptr: cute.struct.MemRange[
                    cutlass.Int64, self.num_acc_stage
                ]
                acc_empty_mbar_ptr: cute.struct.MemRange[
                    cutlass.Int64, self.num_acc_stage
                ]
                tmem_dealloc_mbar_ptr: cutlass.Int64
                tmem_holding_buf: cutlass.Int32
                sA: cute.struct.Align[
                    cute.struct.MemRange[
                        self.a_dtype, cute.cosize(self.a_smem_layout_staged.outer)
                    ],
                    self.buffer_align_bytes,
                ]
                sB: cute.struct.Align[
                    cute.struct.MemRange[
                        self.b_dtype, cute.cosize(self.b_smem_layout_staged.outer)
                    ],
                    self.buffer_align_bytes,
                ]
                sSFA: cute.struct.Align[
                    cute.struct.MemRange[
                        self.sf_dtype, cute.cosize(self.sfa_smem_layout_staged)
                    ],
                    self.buffer_align_bytes,
                ]
                sSFB: cute.struct.Align[
                    cute.struct.MemRange[
                        self.sf_dtype,
                        cute.cosize(self.sfb_smem_layout_staged)
                        + self.sfb_smem_pad_bytes,
                    ],
                    self.buffer_align_bytes,
                ]

            self.shared_storage = SharedStorage

            self.fused_kernel(
                tiled_mma,
                tiled_mma_sfb,
                tma_atom_a,
                tma_tensor_a,
                tma_atom_b,
                tma_tensor_b,
                tma_atom_sfa,
                tma_tensor_sfa,
                tma_atom_sfb,
                tma_tensor_sfb,
                out_fp4_ptr,
                out_sf_ptr,
                self.cluster_layout_vmnk,
                self.cluster_layout_sfb_vmnk,
                self.a_smem_layout_staged,
                self.b_smem_layout_staged,
                self.sfa_smem_layout_staged,
                self.sfb_smem_layout_staged,
                self.epi_tile,
                self.tile_sched_params,
                alpha,
                down_global_scale_inv,
                real_m,
                real_n,
                sf_m,
            ).launch(
                grid=grid,
                block=[self.threads_per_cta, 1, 1],
                cluster=(*self.cluster_shape_mn, 1),
                smem=self.shared_storage.size_in_bytes(),  # type: ignore[attr-defined]
                min_blocks_per_mp=1,
                stream=stream,
                use_pdl=self.enable_pdl,
            )

        @cute.kernel
        def fused_kernel(
            self,
            tiled_mma: cute.TiledMma,
            tiled_mma_sfb: cute.TiledMma,
            tma_atom_a: cute.CopyAtom,
            mA_mkl: cute.Tensor,
            tma_atom_b: cute.CopyAtom,
            mB_nkl: cute.Tensor,
            tma_atom_sfa: cute.CopyAtom,
            mSFA_mkl: cute.Tensor,
            tma_atom_sfb: cute.CopyAtom,
            mSFB_nkl: cute.Tensor,
            out_fp4_ptr: cute.Pointer,
            out_sf_ptr: cute.Pointer,
            cluster_layout_vmnk: cute.Layout,
            cluster_layout_sfb_vmnk: cute.Layout,
            a_smem_layout_staged: cute.ComposedLayout,
            b_smem_layout_staged: cute.ComposedLayout,
            sfa_smem_layout_staged: cute.Layout,
            sfb_smem_layout_staged: cute.Layout,
            epi_tile: cute.Tile,
            tile_sched_params: utils.PersistentTileSchedulerParams,
            alpha: cute.Tensor,
            down_global_scale_inv: cute.Tensor,
            real_m: Int32,
            real_n: Int32,
            sf_m: Int32,
        ):
            alpha_value = alpha[0].to(Float32)
            gs_inv = down_global_scale_inv[0].to(Float32)
            rcp_gs_inv = rcp_approx_ftz(gs_inv)
            rcp_6 = rcp_approx_ftz(Float32(FLOAT4_E2M1_MAX))

            warp_idx = cute.arch.warp_idx()
            warp_idx = cute.arch.make_warp_uniform(warp_idx)

            if warp_idx == self.tma_warp_id:
                cpasync.prefetch_descriptor(tma_atom_a)
                cpasync.prefetch_descriptor(tma_atom_b)
                cpasync.prefetch_descriptor(tma_atom_sfa)
                cpasync.prefetch_descriptor(tma_atom_sfb)

            use_2cta_instrs = cute.size(tiled_mma.thr_id.shape) == 2

            bidx, bidy, bidz = cute.arch.block_idx()
            mma_tile_coord_v = bidx % cute.size(tiled_mma.thr_id.shape)
            is_leader_cta = mma_tile_coord_v == 0
            cta_rank_in_cluster = cute.arch.make_warp_uniform(
                cute.arch.block_idx_in_cluster()
            )
            block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(
                cta_rank_in_cluster
            )
            block_in_cluster_coord_sfb_vmnk = cluster_layout_sfb_vmnk.get_flat_coord(
                cta_rank_in_cluster
            )
            tidx, _, _ = cute.arch.thread_idx()

            smem = utils.SmemAllocator()
            storage = smem.allocate(self.shared_storage)

            tmem_dealloc_mbar_ptr = storage.tmem_dealloc_mbar_ptr.ptr
            tmem_holding_buf = storage.tmem_holding_buf.ptr

            ab_pipeline_producer_group = pipeline.CooperativeGroup(
                pipeline.Agent.Thread
            )
            num_tma_producer = self.num_mcast_ctas_a + self.num_mcast_ctas_b - 1
            ab_pipeline_consumer_group = pipeline.CooperativeGroup(
                pipeline.Agent.Thread, num_tma_producer
            )
            ab_pipeline = PipelineTmaUmma.create(
                barrier_storage=storage.ab_full_mbar_ptr.data_ptr(),
                num_stages=self.num_ab_stage,
                producer_group=ab_pipeline_producer_group,
                consumer_group=ab_pipeline_consumer_group,
                tx_count=self.num_tma_load_bytes,
                cta_layout_vmnk=cluster_layout_vmnk,
            )

            acc_pipeline_producer_group = pipeline.CooperativeGroup(
                pipeline.Agent.Thread
            )
            num_acc_consumer_threads = len(self.epilog_warp_id) * (
                2 if use_2cta_instrs else 1
            )
            acc_pipeline_consumer_group = pipeline.CooperativeGroup(
                pipeline.Agent.Thread, num_acc_consumer_threads
            )
            acc_pipeline = PipelineUmmaAsync.create(
                barrier_storage=storage.acc_full_mbar_ptr.data_ptr(),
                num_stages=self.num_acc_stage,
                producer_group=acc_pipeline_producer_group,
                consumer_group=acc_pipeline_consumer_group,
                cta_layout_vmnk=cluster_layout_vmnk,
            )

            if use_2cta_instrs:  # noqa: SIM102
                if warp_idx == self.tma_warp_id:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_init(tmem_dealloc_mbar_ptr, 32)
            cute.arch.mbarrier_init_fence()

            if cute.size(self.cluster_shape_mn) > 1:
                cute.arch.cluster_arrive_relaxed(aligned=True)

            sA = storage.sA.get_tensor(
                a_smem_layout_staged.outer, swizzle=a_smem_layout_staged.inner
            )
            sB = storage.sB.get_tensor(
                b_smem_layout_staged.outer, swizzle=b_smem_layout_staged.inner
            )
            sSFA = storage.sSFA.get_tensor(sfa_smem_layout_staged)
            sSFB = storage.sSFB.get_tensor(sfb_smem_layout_staged)

            a_full_mcast_mask = None
            b_full_mcast_mask = None
            sfa_full_mcast_mask = None
            sfb_full_mcast_mask = None
            if cutlass.const_expr(
                self.is_a_mcast or self.is_b_mcast or use_2cta_instrs
            ):
                a_full_mcast_mask = cpasync.create_tma_multicast_mask(
                    cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
                )
                b_full_mcast_mask = cpasync.create_tma_multicast_mask(
                    cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=1
                )
                sfa_full_mcast_mask = cpasync.create_tma_multicast_mask(
                    cluster_layout_vmnk, block_in_cluster_coord_vmnk, mcast_mode=2
                )
                sfb_full_mcast_mask = cpasync.create_tma_multicast_mask(
                    cluster_layout_sfb_vmnk,
                    block_in_cluster_coord_sfb_vmnk,
                    mcast_mode=1,
                )

            gA_mkl = cute.local_tile(
                mA_mkl, cute.slice_(self.mma_tiler, (None, 0, None)), (None, None, None)
            )
            gB_nkl = cute.local_tile(
                mB_nkl, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
            )
            gSFA_mkl = cute.local_tile(
                mSFA_mkl,
                cute.slice_(self.mma_tiler, (None, 0, None)),
                (None, None, None),
            )
            gSFB_nkl = cute.local_tile(
                mSFB_nkl,
                cute.slice_(self.mma_tiler_sfb, (0, None, None)),
                (None, None, None),
            )
            cC_mnl = cute.local_tile(
                cute.make_identity_tensor((real_m, real_n, 1)),
                cute.slice_(self.mma_tiler, (None, None, 0)),
                (None, None, None),
            )
            k_block_cnt = Int32(cute.size(gA_mkl, mode=[3]))

            thr_mma = tiled_mma.get_slice(mma_tile_coord_v)
            thr_mma_sfb = tiled_mma_sfb.get_slice(mma_tile_coord_v)
            tCgA = thr_mma.partition_A(gA_mkl)
            tCgB = thr_mma.partition_B(gB_nkl)
            tCgSFA = thr_mma.partition_A(gSFA_mkl)
            tCgSFB = thr_mma_sfb.partition_B(gSFB_nkl)
            tCcC = thr_mma.partition_C(cC_mnl)

            a_cta_layout = cute.make_layout(
                cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape
            )
            tAsA, tAgA = cpasync.tma_partition(
                tma_atom_a,
                block_in_cluster_coord_vmnk[2],
                a_cta_layout,
                cute.group_modes(sA, 0, 3),
                cute.group_modes(tCgA, 0, 3),
            )
            b_cta_layout = cute.make_layout(
                cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
            )
            tBsB, tBgB = cpasync.tma_partition(
                tma_atom_b,
                block_in_cluster_coord_vmnk[1],
                b_cta_layout,
                cute.group_modes(sB, 0, 3),
                cute.group_modes(tCgB, 0, 3),
            )
            tAsSFA, tAgSFA = cpasync.tma_partition(
                tma_atom_sfa,
                block_in_cluster_coord_vmnk[2],
                a_cta_layout,
                cute.group_modes(sSFA, 0, 3),
                cute.group_modes(tCgSFA, 0, 3),
            )
            tAsSFA = cute.filter_zeros(tAsSFA)
            tAgSFA = cute.filter_zeros(tAgSFA)

            sfb_cta_layout = cute.make_layout(
                cute.slice_(cluster_layout_sfb_vmnk, (0, None, 0, 0)).shape
            )
            tBsSFB, tBgSFB = cpasync.tma_partition(
                tma_atom_sfb,
                block_in_cluster_coord_sfb_vmnk[1],
                sfb_cta_layout,
                cute.group_modes(sSFB, 0, 3),
                cute.group_modes(tCgSFB, 0, 3),
            )
            tBsSFB = cute.filter_zeros(tBsSFB)
            tBgSFB = cute.filter_zeros(tBgSFB)

            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_fake = tiled_mma.make_fragment_C(
                cute.append(acc_shape, self.num_acc_stage)
            )

            if cute.size(self.cluster_shape_mn) > 1:
                cute.arch.cluster_wait()
            else:
                cute.arch.barrier(
                    barrier_id=self.cta_sync_bar_id,
                    number_of_threads=self.threads_per_cta,
                )

            griddepcontrol_wait()

            # ---- Specialized TMA load warp ----
            if warp_idx == self.tma_warp_id:
                tile_sched = utils.StaticPersistentTileScheduler.create(
                    tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
                )
                work_tile = tile_sched.initial_work_tile_info()
                ab_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.num_ab_stage
                )
                a_cache_policy = None
                b_cache_policy = None
                if cutlass.const_expr(self.a_l2_evict_first):
                    a_cache_policy = _l2_cache_policy("evict_first")
                if cutlass.const_expr(self.a_l2_evict_last):
                    a_cache_policy = _l2_cache_policy("evict_last")
                if cutlass.const_expr(self.b_l2_evict_last):
                    b_cache_policy = _l2_cache_policy("evict_last")
                if cutlass.const_expr(self.b_l2_evict_first):
                    b_cache_policy = _l2_cache_policy("evict_first")

                while work_tile.is_valid_tile:
                    cur_tile_coord = work_tile.tile_idx
                    mma_tile_coord_mnl = (
                        cur_tile_coord[0] // cute.size(tiled_mma.thr_id.shape),
                        cur_tile_coord[1],
                        cur_tile_coord[2],
                    )
                    tAgA_slice = tAgA[
                        (None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])
                    ]
                    tBgB_slice = tBgB[
                        (None, mma_tile_coord_mnl[1], None, mma_tile_coord_mnl[2])
                    ]
                    tAgSFA_slice = tAgSFA[
                        (None, mma_tile_coord_mnl[0], None, mma_tile_coord_mnl[2])
                    ]
                    tBgSFB_slice = tBgSFB[
                        (None, mma_tile_coord_mnl[1], None, mma_tile_coord_mnl[2])
                    ]

                    ab_producer_state.reset_count()
                    peek_ab_empty_status = cutlass.Boolean(1)
                    if ab_producer_state.count < k_block_cnt:
                        peek_ab_empty_status = ab_pipeline.producer_try_acquire(
                            ab_producer_state
                        )
                    for _k_block in cutlass.range(0, k_block_cnt, 1, unroll=1):
                        ab_pipeline.producer_acquire(
                            ab_producer_state, peek_ab_empty_status
                        )
                        cute.copy(
                            tma_atom_a,
                            tAgA_slice[(None, ab_producer_state.count)],
                            tAsA[(None, ab_producer_state.index)],
                            tma_bar_ptr=ab_pipeline.producer_get_barrier(
                                ab_producer_state
                            ),
                            mcast_mask=a_full_mcast_mask,
                            cache_policy=a_cache_policy,
                        )
                        cute.copy(
                            tma_atom_b,
                            tBgB_slice[(None, ab_producer_state.count)],
                            tBsB[(None, ab_producer_state.index)],
                            tma_bar_ptr=ab_pipeline.producer_get_barrier(
                                ab_producer_state
                            ),
                            mcast_mask=b_full_mcast_mask,
                            cache_policy=b_cache_policy,
                        )
                        cute.copy(
                            tma_atom_sfa,
                            tAgSFA_slice[(None, ab_producer_state.count)],
                            tAsSFA[(None, ab_producer_state.index)],
                            tma_bar_ptr=ab_pipeline.producer_get_barrier(
                                ab_producer_state
                            ),
                            mcast_mask=sfa_full_mcast_mask,
                            cache_policy=a_cache_policy,
                        )
                        cute.copy(
                            tma_atom_sfb,
                            tBgSFB_slice[(None, ab_producer_state.count)],
                            tBsSFB[(None, ab_producer_state.index)],
                            tma_bar_ptr=ab_pipeline.producer_get_barrier(
                                ab_producer_state
                            ),
                            mcast_mask=sfb_full_mcast_mask,
                            cache_policy=b_cache_policy,
                        )
                        ab_producer_state.advance()
                        peek_ab_empty_status = cutlass.Boolean(1)
                        if ab_producer_state.count < k_block_cnt:
                            peek_ab_empty_status = ab_pipeline.producer_try_acquire(
                                ab_producer_state
                            )

                    tile_sched.advance_to_next_work()
                    work_tile = tile_sched.get_current_work()
                ab_pipeline.producer_tail(ab_producer_state)

            # ---- Specialized MMA warp ----
            if warp_idx == self.mma_warp_id:
                tmem_ptr_read_threads = 32 * len(
                    (self.mma_warp_id, *self.epilog_warp_id)
                )
                cute.arch.barrier(
                    barrier_id=self.tmem_ptr_sync_bar_id,
                    number_of_threads=tmem_ptr_read_threads,
                )
                acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
                    self.acc_dtype,
                    alignment=16,
                    ptr_to_buffer_holding_addr=tmem_holding_buf,
                )
                tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)
                sfa_tmem_ptr = cute.recast_ptr(
                    acc_tmem_ptr + self.num_accumulator_tmem_cols,
                    dtype=self.sf_dtype,
                )
                tCtSFA_layout = blockscaled_utils.make_tmem_layout_sfa(
                    tiled_mma,
                    self.mma_tiler,
                    self.sf_vec_size,
                    cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
                )
                tCtSFA = cute.make_tensor(sfa_tmem_ptr, tCtSFA_layout)

                sfb_tmem_ptr = cute.recast_ptr(
                    acc_tmem_ptr
                    + self.num_accumulator_tmem_cols
                    + self.num_sfa_tmem_cols,
                    dtype=self.sf_dtype,
                )
                tCtSFB_layout = blockscaled_utils.make_tmem_layout_sfb(
                    tiled_mma,
                    self.mma_tiler,
                    self.sf_vec_size,
                    cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
                )
                tCtSFB = cute.make_tensor(sfb_tmem_ptr, tCtSFB_layout)

                (
                    tiled_copy_s2t_sfa,
                    tCsSFA_compact_s2t,
                    tCtSFA_compact_s2t,
                ) = self.mainloop_s2t_copy_and_partition(sSFA, tCtSFA)
                (
                    tiled_copy_s2t_sfb,
                    tCsSFB_compact_s2t,
                    tCtSFB_compact_s2t,
                ) = self.mainloop_s2t_copy_and_partition(sSFB, tCtSFB)

                tile_sched = utils.StaticPersistentTileScheduler.create(
                    tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
                )
                work_tile = tile_sched.initial_work_tile_info()
                ab_consumer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_ab_stage
                )
                acc_producer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Producer, self.num_acc_stage
                )

                while work_tile.is_valid_tile:
                    ab_consumer_state.reset_count()
                    peek_ab_full_status = cutlass.Boolean(1)
                    if ab_consumer_state.count < k_block_cnt and is_leader_cta:
                        peek_ab_full_status = ab_pipeline.consumer_try_wait(
                            ab_consumer_state
                        )
                    if is_leader_cta:
                        acc_pipeline.producer_acquire(acc_producer_state)

                    tCtAcc = tCtAcc_base[(None, None, None, acc_producer_state.index)]
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, False)

                    for _k_block in range(k_block_cnt):
                        if is_leader_cta:
                            ab_pipeline.consumer_wait(
                                ab_consumer_state, peek_ab_full_status
                            )
                            s2t_stage_coord = (
                                None,
                                None,
                                None,
                                None,
                                ab_consumer_state.index,
                            )
                            cute.copy(
                                tiled_copy_s2t_sfa,
                                tCsSFA_compact_s2t[s2t_stage_coord],
                                tCtSFA_compact_s2t,
                            )
                            cute.copy(
                                tiled_copy_s2t_sfb,
                                tCsSFB_compact_s2t[s2t_stage_coord],
                                tCtSFB_compact_s2t,
                            )
                            num_kphases = cute.size(tCrA, mode=[2])
                            for kphase_idx in cutlass.range(
                                num_kphases, unroll_full=True
                            ):
                                kphase_coord = (
                                    None,
                                    None,
                                    kphase_idx,
                                    ab_consumer_state.index,
                                )
                                sf_kphase_coord = (None, None, kphase_idx)
                                tiled_mma.set(
                                    tcgen05.Field.SFA,
                                    tCtSFA[sf_kphase_coord].iterator,
                                )
                                tiled_mma.set(
                                    tcgen05.Field.SFB,
                                    tCtSFB[sf_kphase_coord].iterator,
                                )
                                cute.gemm(
                                    tiled_mma,
                                    tCtAcc,
                                    tCrA[kphase_coord],
                                    tCrB[kphase_coord],
                                    tCtAcc,
                                )
                                tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                            ab_pipeline.consumer_release(ab_consumer_state)

                        ab_consumer_state.advance()
                        peek_ab_full_status = cutlass.Boolean(1)
                        if ab_consumer_state.count < k_block_cnt and is_leader_cta:
                            peek_ab_full_status = ab_pipeline.consumer_try_wait(
                                ab_consumer_state
                            )

                    if is_leader_cta:
                        acc_pipeline.producer_commit(acc_producer_state)
                    acc_producer_state.advance()

                    tile_sched.advance_to_next_work()
                    work_tile = tile_sched.get_current_work()
                acc_pipeline.producer_tail(acc_producer_state)

            # ---- Specialized fused GeGLU + NVFP4 epilogue warps ----
            if warp_idx < self.mma_warp_id:
                if warp_idx == self.epilog_warp_id[0]:
                    cute.arch.alloc_tmem(
                        self.num_tmem_alloc_cols,
                        tmem_holding_buf,
                        is_two_cta=use_2cta_instrs,
                    )
                tmem_ptr_read_threads = 32 * len(
                    (self.mma_warp_id, *self.epilog_warp_id)
                )
                cute.arch.barrier(
                    barrier_id=self.tmem_ptr_sync_bar_id,
                    number_of_threads=tmem_ptr_read_threads,
                )
                acc_tmem_ptr = cute.arch.retrieve_tmem_ptr(
                    self.acc_dtype,
                    alignment=16,
                    ptr_to_buffer_holding_addr=tmem_holding_buf,
                )
                tCtAcc_base = cute.make_tensor(acc_tmem_ptr, tCtAcc_fake.layout)

                epi_tidx = tidx
                tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = (
                    self.epilog_tmem_copy_and_partition(
                        epi_tidx, tCtAcc_base, tCcC, epi_tile, use_2cta_instrs
                    )
                )

                out_fp4_base = ptr_to_int64(out_fp4_ptr)
                out_sf_base = ptr_to_int64(out_sf_ptr)
                d_half = Int64(real_n >> 2)  # D / 2 bytes per row
                num_k_tiles = Int64(real_n >> 7)  # (D / 16) / 4 = 2*D / 128

                r_in_tile = Int32(epi_tidx)
                q_idx = Int64(r_in_tile >> 5)  # 0..3
                lane_idx = Int64(r_in_tile & 31)  # 0..31
                intra_tile_sf_off = lane_idx * Int64(16) + q_idx * Int64(4)

                tile_sched = utils.StaticPersistentTileScheduler.create(
                    tile_sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
                )
                work_tile = tile_sched.initial_work_tile_info()
                acc_consumer_state = pipeline.make_pipeline_state(
                    pipeline.PipelineUserType.Consumer, self.num_acc_stage
                )

                blocks_per_subtile = self.epi_tile_n // 32
                subtile_cnt = 128 // self.epi_tile_n

                while work_tile.is_valid_tile:
                    cur_tile_coord = work_tile.tile_idx
                    m_tile = Int64(cur_tile_coord[0])
                    k_tile = Int64(cur_tile_coord[1])
                    m_row = Int32(cur_tile_coord[0]) * Int32(128) + r_in_tile

                    tTR_tAcc = tTR_tAcc_base[
                        (None, None, None, None, None, acc_consumer_state.index)
                    ]
                    acc_pipeline.consumer_wait(acc_consumer_state)
                    tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))

                    p_arr = cute.make_rmem_tensor((4,), Uint64)
                    sf_arr = cute.make_rmem_tensor((4,), Uint32)

                    for subtile_idx in cutlass.range_constexpr(subtile_cnt):
                        tTR_tAcc_mn = tTR_tAcc[(None, None, None, subtile_idx)]
                        cute.copy(tiled_copy_t2r, tTR_tAcc_mn, tTR_rAcc)
                        for b in cutlass.range_constexpr(blocks_per_subtile):
                            blk_idx = subtile_idx * blocks_per_subtile + b
                            p64, sfb = gelu_tanh_mul_quantize_16(
                                tTR_rAcc,
                                b * 32,
                                alpha_value,
                                gs_inv,
                                rcp_gs_inv,
                                rcp_6,
                            )
                            p_arr[blk_idx] = p64
                            sf_arr[blk_idx] = sfb

                    # Release TMEM accumulator immediately after all subtiles load.
                    cute.arch.fence_view_async_tmem_load()
                    with cute.arch.elect_one():
                        acc_pipeline.consumer_release(acc_consumer_state)
                    acc_consumer_state.advance()

                    if k_tile < num_k_tiles:
                        sf_tile_off = (m_tile * num_k_tiles + k_tile) * Int64(
                            512
                        ) + intra_tile_sf_off
                        if m_row < real_m:
                            row_ptr = (
                                out_fp4_base
                                + Int64(m_row) * d_half
                                + k_tile * Int64(32)
                            )
                            st_global_v2_u64(row_ptr, p_arr[0], p_arr[1])
                            st_global_v2_u64(row_ptr + Int64(16), p_arr[2], p_arr[3])
                            sf_word = (
                                sf_arr[0]
                                | (sf_arr[1] << Uint32(8))
                                | (sf_arr[2] << Uint32(16))
                                | (sf_arr[3] << Uint32(24))
                            )
                            st_global_u32(out_sf_base + sf_tile_off, sf_word)
                        elif m_tile < Int64(sf_m):
                            st_global_u32(out_sf_base + sf_tile_off, Uint32(0))

                    tile_sched.advance_to_next_work()
                    work_tile = tile_sched.get_current_work()

                if warp_idx == self.epilog_warp_id[0]:
                    cute.arch.relinquish_tmem_alloc_permit(is_two_cta=use_2cta_instrs)
                epilog_threads = 32 * len(self.epilog_warp_id)
                cute.arch.barrier(
                    barrier_id=self.epilog_sync_bar_id,
                    number_of_threads=epilog_threads,
                )
                if warp_idx == self.epilog_warp_id[0]:
                    if use_2cta_instrs:
                        cute.arch.mbarrier_arrive(
                            tmem_dealloc_mbar_ptr, cta_rank_in_cluster ^ 1
                        )
                        cute.arch.mbarrier_wait(tmem_dealloc_mbar_ptr, 0)
                    cute.arch.dealloc_tmem(
                        acc_tmem_ptr,
                        self.num_tmem_alloc_cols,
                        is_two_cta=use_2cta_instrs,
                    )

            griddepcontrol_launch_dependents()

        @cute.jit
        def wrapper(
            self,
            mA: cute.Tensor,
            mB: cute.Tensor,
            sf_m: Int32,
            sf_n: Int32,
            sf_k: Int32,
            a_sf_ptr: cute.Pointer,
            b_sf_ptr: cute.Pointer,
            out_fp4_ptr: cute.Pointer,
            out_sf_ptr: cute.Pointer,
            alpha_tensor: cute.Tensor,
            down_gs_inv_tensor: cute.Tensor,
            max_active_clusters: cutlass.Constexpr,
            current_stream: cuda.CUstream,
        ):
            m = mA.shape[0]
            k = mA.shape[1] * 2
            n = mB.shape[0]

            a_fp4_ptr = cute.recast_ptr(mA.iterator, dtype=cutlass.Float4E2M1FN)
            b_fp4_ptr = cute.recast_ptr(mB.iterator, dtype=cutlass.Float4E2M1FN)
            a_tensor = cute.make_tensor(
                a_fp4_ptr,
                layout=cute.make_ordered_layout((m, k, 1), order=(1, 0, 2)),
            )
            b_tensor = cute.make_tensor(
                b_fp4_ptr,
                layout=cute.make_ordered_layout((n, k, 1), order=(1, 0, 2)),
            )
            sfa_tensor = cute.make_tensor(
                a_sf_ptr,
                layout=cute.make_ordered_layout(
                    (32, 4, sf_m, 4, sf_k, 1),
                    order=(2, 1, 4, 0, 3, 5),
                ),
            )
            sfb_tensor = cute.make_tensor(
                b_sf_ptr,
                layout=cute.make_ordered_layout(
                    (32, 4, sf_n, 4, sf_k, 1),
                    order=(2, 1, 4, 0, 3, 5),
                ),
            )
            self.launch_fused(
                a_tensor,
                b_tensor,
                sfa_tensor,
                sfb_tensor,
                out_fp4_ptr,
                out_sf_ptr,
                alpha_tensor,
                down_gs_inv_tensor,
                Int32(m),
                Int32(n),
                sf_m,
                max_active_clusters,
                current_stream,
            )

    return Sm100GeluNvfp4PersistentGemmKernel


_COMPILED_CACHE: dict[tuple, object] = {}


def _gemma4_pdl_enabled() -> bool:
    return envs.VLLM_GEMMA4_PDL


def _get_compiled_gelu_nvfp4_gemm(
    mma_tiler_mn: tuple[int, int],
    cluster_shape_mn: tuple[int, int],
    l2_policy: str | None,
    device_index: int,
):
    enable_pdl = _gemma4_pdl_enabled()
    key = (device_index, mma_tiler_mn, cluster_shape_mn, l2_policy, enable_pdl)
    cached = _COMPILED_CACHE.get(key)
    if cached is not None:
        return cached

    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import make_ptr
    from flashinfer.cute_dsl.utils import get_max_active_clusters
    from flashinfer.jit.cute_dsl_core import build_and_load_cute_dsl_kernel

    kernel_cls = _build_kernel_cls()
    gemm = kernel_cls(
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
        use_prefetch=False,
        enable_pdl=enable_pdl,
        mma_inst_tile_k=4,
        b_l2_evict_first=(l2_policy == "b_ef"),
        a_l2_evict_last=(l2_policy == "ab_el"),
        b_l2_evict_last=(l2_policy == "ab_el"),
    )
    cluster_size = cluster_shape_mn[0] * cluster_shape_mn[1]
    max_active_clusters = get_max_active_clusters(cluster_size)

    def compile_kernel():
        sym_m = cute.sym_int()
        sym_k = cute.sym_int()
        sym_n = cute.sym_int()
        a_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Uint8, (sym_m, sym_k), stride_order=(1, 0), assumed_align=32
        )
        b_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Uint8, (sym_n, sym_k), stride_order=(1, 0), assumed_align=32
        )
        a_sf_ptr = make_ptr(cutlass.Float8E4M3FN, 16, cute.AddressSpace.gmem, 16)
        b_sf_ptr = make_ptr(cutlass.Float8E4M3FN, 16, cute.AddressSpace.gmem, 16)
        out_fp4_ptr = make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, 16)
        out_sf_ptr = make_ptr(cutlass.Uint8, 16, cute.AddressSpace.gmem, 16)
        alpha_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Float32, (1,), assumed_align=4
        )
        down_gs_fake = cute.runtime.make_fake_compact_tensor(
            cutlass.Float32, (1,), assumed_align=4
        )
        stream_fake = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        return cute.compile(
            gemm.wrapper,
            a_fake,
            b_fake,
            cutlass.Int32(1),
            cutlass.Int32(1),
            cutlass.Int32(1),
            a_sf_ptr,
            b_sf_ptr,
            out_fp4_ptr,
            out_sf_ptr,
            alpha_fake,
            down_gs_fake,
            max_active_clusters,
            stream_fake,
            options="--opt-level 2 --enable-tvm-ffi",
        )

    l2_tag = l2_policy or "none"
    pdl_tag = "pdl1" if enable_pdl else "pdl0"
    disk_name = (
        f"gelu_nvfp4_t{mma_tiler_mn[0]}x{mma_tiler_mn[1]}"
        f"_c{cluster_shape_mn[0]}x{cluster_shape_mn[1]}"
        f"_l2{l2_tag}_{pdl_tag}_mac{max_active_clusters}"
    )
    compiled = build_and_load_cute_dsl_kernel(
        "mallow_gelu_nvfp4_gemm",
        disk_name,
        compile_kernel,
        extra_key_files=(__file__,),
    )
    _COMPILED_CACHE[key] = compiled
    return compiled


@functools.lru_cache(maxsize=1)
def is_fused_gate_up_gelu_nvfp4_supported() -> bool:
    if os.environ.get("MALLOW_FUSE_GATE_UP_GELU_NVFP4", "1") == "0":
        return False
    if not (
        current_platform.is_cuda() and current_platform.is_device_capability_family(100)
    ):
        return False
    try:
        import cutlass  # noqa: F401
        import flashinfer.gemm.kernels.dense_blockscaled_gemm_sm100  # noqa: F401
    except ImportError:
        return False
    return True


def warmup_gelu_nvfp4_gemm(device_index: int = 0) -> None:
    """Eagerly compile/load all runtime tactics outside CUDA graph capture."""
    if not is_fused_gate_up_gelu_nvfp4_supported():
        return
    configs: list[tuple[tuple[int, int], tuple[int, int], str]] = [
        ((128, 128), (1, 1), "b_ef"),
        ((256, 128), (2, 1), "b_ef"),
        ((128, 128), (1, 2), "ab_el"),
        ((256, 128), (2, 1), "ab_el"),
    ]
    if _UNFUSED_MAX_ROWS < _CLUSTER_1X4_MAX_ROWS:
        configs.insert(0, ((128, 128), (1, 4), "b_ef"))
    for tiler, cluster, l2 in configs:
        _get_compiled_gelu_nvfp4_gemm(tiler, cluster, l2, device_index)


# Row ranges of the default tile and cluster, from B200 sweeps over Gemma 4
# 31B's gate_up shape (every config gives the same output bits): up to 48 rows
# cluster (1, 4) is 16-20% faster than (1, 1), and over 257-384 rows (three
# 128-row tiles) (128, 128) tiles with cluster (1, 2) are 8-9% faster than
# (256, 128) tiles.
_CLUSTER_1X4_MAX_ROWS = 48
_CLUSTER_1X2_MAX_ROWS = 384


def _default_gelu_nvfp4_l2_policy(m: int) -> str:
    return "b_ef" if m <= 256 else "ab_el"


def _default_gelu_nvfp4_config(
    m: int, two_d: int | None = None
) -> tuple[tuple[int, int], tuple[int, int]]:
    """`(mma_tiler_mn, cluster_shape_mn)` for `m` rows (and optional `two_d`)."""
    num_n_tiles = None if two_d is None else two_d // 128
    if m <= _CLUSTER_1X4_MAX_ROWS:
        if num_n_tiles is None or num_n_tiles % 4 == 0:
            return (128, 128), (1, 4)
        return (128, 128), (1, 1)
    if m < 256:
        return (128, 128), (1, 1)
    if 256 < m <= _CLUSTER_1X2_MAX_ROWS:
        if num_n_tiles is None or num_n_tiles % 2 == 0:
            return (128, 128), (1, 2)
        return (256, 128), (2, 1)
    return (256, 128), (2, 1)


def _launch_gelu_nvfp4_gemm_into(
    packed_out: torch.Tensor,
    sf_out: torch.Tensor,
    x_fp4: torch.Tensor,
    x_sf: torch.Tensor,
    w_interleaved: torch.Tensor,
    w_sf_interleaved: torch.Tensor,
    alpha: torch.Tensor,
    down_global_scale_inv: torch.Tensor,
    mma_tiler_mn: tuple[int, int] | None = None,
    cluster_shape_mn: tuple[int, int] | None = None,
) -> None:
    m = x_fp4.shape[0]
    if m == 0:
        return
    real_k = x_fp4.shape[1] * 2
    two_d = w_interleaved.shape[0]
    assert two_d % 128 == 0 and real_k % 128 == 0

    if mma_tiler_mn is None or cluster_shape_mn is None:
        mma_tiler_mn, cluster_shape_mn = _default_gelu_nvfp4_config(m, two_d)

    l2_policy = _default_gelu_nvfp4_l2_policy(m)
    compiled = _get_compiled_gelu_nvfp4_gemm(
        mma_tiler_mn, cluster_shape_mn, l2_policy, x_fp4.device.index or 0
    )

    rounded_m = round_up(m, 128)
    sf_m = rounded_m // 128
    sf_n = two_d // 128
    sf_k = (real_k // 16 + 3) // 4
    alpha_1d = alpha.reshape(1)
    gs_inv_1d = down_global_scale_inv.reshape(1)

    compiled(
        x_fp4,
        w_interleaved,
        sf_m,
        sf_n,
        sf_k,
        x_sf.data_ptr(),
        w_sf_interleaved.data_ptr(),
        packed_out.data_ptr(),
        sf_out.data_ptr(),
        alpha_1d,
        gs_inv_1d,
    )


def gemm_gelu_tanh_nvfp4_cute_dsl(
    x_fp4: torch.Tensor,
    w_interleaved: torch.Tensor,
    x_sf: torch.Tensor,
    w_sf_interleaved: torch.Tensor,
    alpha: torch.Tensor,
    down_global_scale_inv: torch.Tensor,
    mma_tiler_mn: tuple[int, int] | None = None,
    cluster_shape_mn: tuple[int, int] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run fused gate_up NVFP4 GEMM + GeGLU(tanh.approx) + NVFP4 quantization.

    Inputs:
      x_fp4: [M, K // 2] uint8
      w_interleaved: [2 * D, K // 2] uint8 (16-row interleaved gate/up)
      x_sf: swizzled E4M3 scale tensor for x_fp4
      w_sf_interleaved: swizzled E4M3 scale tensor for w_interleaved
      alpha: [1] float32 (gate_up_proj.alpha)
      down_global_scale_inv: [1] float32 (down_proj.input_global_scale_inv)

    Returns:
      (packed_out [M, D // 2] uint8, sf_out [round_up(M, 128), D // 16] fp8_e4m3)

    """
    m = x_fp4.shape[0]
    d = w_interleaved.shape[0] // 2
    packed_out = torch.empty((m, d // 2), dtype=torch.uint8, device=x_fp4.device)
    rounded_m = round_up(m, 128)
    sf_out = torch.empty(
        (rounded_m, d // 16),
        dtype=current_platform.fp8_dtype(),
        device=x_fp4.device,
    )
    _launch_gelu_nvfp4_gemm_into(
        packed_out,
        sf_out,
        x_fp4,
        x_sf,
        w_interleaved,
        w_sf_interleaved,
        alpha,
        down_global_scale_inv,
        mma_tiler_mn=mma_tiler_mn,
        cluster_shape_mn=cluster_shape_mn,
    )
    return packed_out, sf_out


# Largest row count served by the unfused pair. On B200 with Gemma 4 31B's MLP
# shapes the fused kernel is slower up to 48 rows and faster from 52 (measured
# at M = 1-128); both paths give bit-identical outputs.
_UNFUSED_MAX_ROWS = 48


def _launch_gate_up_then_gelu_nvfp4_into(
    packed_out: torch.Tensor,
    sf_out: torch.Tensor,
    x_fp4: torch.Tensor,
    x_sf: torch.Tensor,
    w_interleaved: torch.Tensor,
    w_sf_interleaved: torch.Tensor,
    alpha: torch.Tensor,
    down_global_scale_inv: torch.Tensor,
) -> None:
    """The unfused pair on the interleaved weights: cute-dsl NVFP4 GEMM to
    `[M, 2 * D]` BF16 in `[gate_16, up_16, ...]` column order, then GeGLU +
    NVFP4 into the same outputs as the fused kernel."""
    gate_up = flashinfer_scaled_fp4_mm(
        x_fp4,
        w_interleaved,
        x_sf,
        w_sf_interleaved,
        alpha,
        torch.bfloat16,
        backend="cute-dsl",
    )
    torch.ops.vllm.gelu_tanh_and_mul_nvfp4_quant(
        packed_out, sf_out, gate_up, down_global_scale_inv, True
    )


def _gemma4_gate_up_gelu_nvfp4_op(
    packed_out: torch.Tensor,
    sf_out: torch.Tensor,
    x_fp4: torch.Tensor,
    x_sf: torch.Tensor,
    w_interleaved: torch.Tensor,
    w_sf_interleaved: torch.Tensor,
    alpha: torch.Tensor,
    down_global_scale_inv: torch.Tensor,
) -> None:
    # The row count is concrete here: torch.compile sees an opaque op, and each
    # CUDA graph captures the path of its own size.
    launch = (
        _launch_gate_up_then_gelu_nvfp4_into
        if 0 < x_fp4.shape[0] <= _UNFUSED_MAX_ROWS
        else _launch_gelu_nvfp4_gemm_into
    )
    launch(
        packed_out,
        sf_out,
        x_fp4,
        x_sf,
        w_interleaved,
        w_sf_interleaved,
        alpha,
        down_global_scale_inv,
    )


def _gemma4_gate_up_gelu_nvfp4_fake(
    packed_out: torch.Tensor,
    sf_out: torch.Tensor,
    x_fp4: torch.Tensor,
    x_sf: torch.Tensor,
    w_interleaved: torch.Tensor,
    w_sf_interleaved: torch.Tensor,
    alpha: torch.Tensor,
    down_global_scale_inv: torch.Tensor,
) -> None:
    return None


if current_platform.is_cuda():
    # Registers gelu_tanh_and_mul_nvfp4_quant for the unfused pair.
    import vllm.model_executor.layers.fusion.gelu_tanh_nvfp4_quant  # noqa: F401

    direct_register_custom_op(
        op_name="gemma4_gate_up_gelu_nvfp4",
        op_func=_gemma4_gate_up_gelu_nvfp4_op,
        mutates_args=["packed_out", "sf_out"],
        fake_impl=_gemma4_gate_up_gelu_nvfp4_fake,
    )
