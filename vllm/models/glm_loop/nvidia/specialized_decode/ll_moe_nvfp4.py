# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.4's NVFP4 routed experts at 1-128 rows on DeepSeek-V4.1's persistent
low-batch routed-expert GEMMs (`vllm/models/deepseek_v41/nvidia/specialized_decode/
moe/routed_expert_gemm_cute.py`), in NVFP4 x NVFP4, with GEMM1 and GEMM2 in one
persistent kernel (`Nvfp4MoeGemms`).

TRTLLM-Gen's FC2 at these sizes runs one short-lived CTA per (128 output rows,
8-token tile) with a single 256-wide K step, about 4.4 TB/s. Here one weight
pipeline per SM streams w13 and then w2 under a dynamic schedule, so neither
GEMM has a ramp-up or a partial last wave of its own and GEMM2 starts on a token
tile as soon as GEMM1 has finished it. The GEMMs are DSv4.1's with:

* NVFP4 operands: `tcgen05` `mxf4nvf4` MMAs with E4M3 scales per 16 values,
  against the weights vLLM prepares for TRTLLM-Gen's NVFP4 backend (`w13`
  [E, 512, 3072] u8 with gated rows interleaved and shuffled for 128-row epilogue
  tiles, scales [E, 512, 384] in the 128x4 layout; `w2` [E, 6144, 128] u8,
  scales [E, 6144, 16]);
* GEMM1 gathers each token tile's rows of the NVFP4 input (3,072 bytes and 96
  scale words a row) and its epilogue forms `h = (acc_up * g1_scale_c[e]) *
  silu(acc_gate * g1_alpha[e])` and quantizes `h` to NVFP4 per 16 values (E4M3
  scale `amax / 6`, rounded to nearest; values times its reciprocal, E2M1
  rounded to nearest, saturated), TRT-LLM's NVFP4 rule with the global scale folded
  into `g1_scale_c`;
* GEMM2's epilogue scales the rows by `g2_alpha[e]` before rounding to BF16;
* `cta_k` 256 for both GEMMs (GEMM1 K 6,144, GEMM2 K 256), so a pipeline stage
  is 128 weight rows x 256 K of either.

Numerics: the MMAs multiply the same codes and scales as TRTLLM-Gen in ascending
K, and the epilogues follow TRT-LLM's NVFP4 rule; on vLLM-processed tensors the
unfinalized rows are bitwise TRTLLM-Gen's at 1-128 rows (`h` codes included), and
`top8` picks TRTLLM-Gen's DeepSeekV3 routes and weights bitwise.

`glm_loop_moe_ll_nvfp4`, a decode option on by default (`config.decode_opt`), up to
`glm_loop_max_rows["moe_ll_nvfp4"]` rows (`MAX_ROWS`); the small-M engine keeps
the rows it covers.
"""

from __future__ import annotations

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import torch
from cutlass import Float32, Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import make_fake_stream, make_ptr
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.pipeline import (
    Agent,
    CooperativeGroup,
    PipelineAsync,
    PipelineUmmaAsync,
    PipelineUserType,
    make_pipeline_state,
    pipeline_init_arrive,
    pipeline_init_wait,
)

from vllm.models.common.ops.moe_tail_fusion.primitives import current_cu_stream
from vllm.models.deepseek_v41.nvidia.specialized_decode.moe import (
    routed_expert_gemm as host,
)
from vllm.models.deepseek_v41.nvidia.specialized_decode.moe.routed_expert_gemm_cute import (  # noqa: E501
    EVICT_FIRST,
    TILE,
    TMEM_COLUMNS,
    RoutedExpertGemm,
    _asm,
    cp_async_4,
    cp_async_16,
    publish_stage,
    red_add_release,
    unshuffled_row,
    wait_ready,
)
from vllm.models.deepseek_v41.nvidia.specialized_decode.moe.routed_expert_route_cute import (  # noqa: E501
    RoutedExpertRoute,
    levels_for,
)

from . import moe_front
from .sm103.moe._core_ptx import (
    ld_cg_v4_f32,
    ld_nc_v4_f32,
    st_global_b32,
    st_global_b32f,
)
from .sm103.moe.routing import PER_LANE, top8_rows
from .sm103.primitives.ptx_tc import routing_key, routing_sigmoid, routing_weight

HIDDEN, INTER, EXPERTS, TOP_K = 6144, 256, 256, 8
SF_VEC = 16
# Kernel geometry swept on GB300 at GLM-5.4's TP8 shapes.
CTA_K = 256
MAX_ROWS = 128
WIDTHS = (8, 16, 32, 64, 128)


def tile_scale_bytes(k: int) -> int:
    """Bytes of one 8-row tile's NVFP4 block scales over `k` columns in the
    per-tile layout B's scales use (one 512-byte atom per 64 columns)."""
    return k // 64 * 512


# ---------------------------------------------------------------- epilogue math
@dsl_user_op
def silu_mul(up, gate, alpha, scale_c, *, loc=None, ip=None) -> Float32:
    """`(up * scale_c) * silu(gate * alpha)`, sigmoid as `1 / (1 + 2^(-g log2 e))`
    with the approximate exp2 and reciprocal."""
    return Float32(
        _asm(
            T.f32(),
            [Float32(v).ir_value(loc=loc, ip=ip) for v in (up, gate, alpha, scale_c)],
            "{\n.reg .f32 s_u, s_g, s_x;\n"
            "mul.rn.f32 s_u, $1, $4;\n"
            "mul.rn.f32 s_g, $2, $3;\n"
            "mul.rn.f32 s_x, s_g, 0fBFB8AA3B;\n"
            "ex2.approx.ftz.f32 s_x, s_x;\n"
            "add.rn.f32 s_x, s_x, 0f3F800000;\n"
            "rcp.approx.ftz.f32 s_x, s_x;\n"
            "mul.rn.f32 s_x, s_g, s_x;\n"
            "mul.rn.f32 $0, s_u, s_x;\n}",
            "=f,f,f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def nvfp4_scale(amax, *, loc=None, ip=None):
    """The E4M3 block scale of `amax` (`amax / 6`, nearest, saturated) as its
    byte, and the reciprocal of its value (0 for a zero scale)."""
    result = _asm(
        llvm.StructType.get_literal([T.i32(), T.f32()]),
        [Float32(amax).ir_value(loc=loc, ip=ip)],
        "{\n.reg .f32 q_s, q_lo;\n.reg .b16 q_h, q_z;\n.reg .b32 q_w;\n"
        ".reg .pred q_p;\n"
        "mul.rn.f32 q_s, $2, 0f3E2AAAAB;\n"
        "mov.f32 q_lo, 0f00000000;\n"
        "cvt.rn.satfinite.e4m3x2.f32 q_h, q_lo, q_s;\n"
        "cvt.u32.u16 $0, q_h;\n"
        "and.b32 $0, $0, 255;\n"
        "cvt.rn.f16x2.e4m3x2 q_w, q_h;\n"
        "mov.b32 {q_h, q_z}, q_w;\n"
        "cvt.f32.f16 q_s, q_h;\n"
        "setp.eq.f32 q_p, q_s, 0f00000000;\n"
        "rcp.approx.ftz.f32 q_s, q_s;\n"
        "selp.f32 $1, 0f00000000, q_s, q_p;\n}",
        "=r,=f,f",
        loc,
        ip,
    )
    return (
        Int32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def e2m1_pair(lo, hi, inverse, *, loc=None, ip=None) -> Int32:
    """One byte of two E2M1 codes: `lo * inverse` (low nibble) and `hi *
    inverse`, rounded to nearest and saturated."""
    return Int32(
        _asm(
            T.i32(),
            [Float32(v).ir_value(loc=loc, ip=ip) for v in (lo, hi, inverse)],
            "{\n.reg .f32 e_a, e_b;\n.reg .b8 e_c;\n"
            "mul.rn.f32 e_a, $1, $3;\n"
            "mul.rn.f32 e_b, $2, $3;\n"
            "cvt.rn.satfinite.e2m1x2.f32 e_c, e_b, e_a;\n"
            "cvt.u32.u8 $0, e_c;\n}",
            "=r,f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def abs_max(a, b, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Float32(v).ir_value(loc=loc, ip=ip) for v in (a, b)],
            "{\n.reg .f32 m_a, m_b;\nabs.f32 m_a, $1;\nabs.f32 m_b, $2;\n"
            "max.f32 $0, m_a, m_b;\n}",
            "=f,f,f",
            loc,
            ip,
        )
    )


@dsl_user_op
def st_global_v2_b32(address, lo, hi, *, loc=None, ip=None) -> None:
    """Store the words `lo`, `hi` (8 bytes) at global `address`."""
    llvm.inline_asm(
        None,
        [
            Int64(address).ir_value(loc=loc, ip=ip),
            Uint32(lo).ir_value(loc=loc, ip=ip),
            Uint32(hi).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def take_work(address, *, loc=None, ip=None) -> Int32:
    """Atomically add 1 to the 32-bit word at global `address` (relaxed,
    GPU scope); its old value."""
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(address).ir_value(loc=loc, ip=ip)],
            "atom.relaxed.gpu.global.add.u32 $0, [$1], 1;",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


# ---------------------------------------------------------------- GEMM1 + GEMM2
# Both GEMMs' pipeline stages are 128 weight rows x 256 K (16 KB of NVFP4, 2 KB
# of scales) and 8 token rows, so one pipeline streams w13 and then w2.
FUSED_STAGES, FUSED_ACC_STAGES, GATHER_LAG, CHUNK = 10, 4, 4, 4
RING = 8  # work slots between the scheduling warp and the others
# SMs the kernel leaves to the shared expert, which `LowLatencyNvfp4Moe` runs on
# a side stream meanwhile: a CTA of the kernel fills its SM's shared memory, so
# without them the shared expert's later kernels would wait for the kernel's end.
SIDE_SMS = 32


class Nvfp4MoeGemms(RoutedExpertGemm):
    """GEMM1 and GEMM2 of the routed experts in one persistent kernel with a
    dynamic schedule.

    The work is GEMM1's items `w < n1` (tile-major, 4 per token tile), then
    GEMM2's chunks of `chunk` m tiles of one token tile. CTA `b` starts with
    work `b`; its scheduling warp (the A load warp) then takes `G + c` for
    every value `c` it reads off the record's counter (`record[2]`, zeroed
    with the record) with an atomic add, and passes each work to the B load,
    MMA and epilogue warps through a shared-memory ring. So the w2 stream
    follows the w13 stream without a second launch or ramp, and CTAs that
    finish GEMM1 early take GEMM2's first chunks. The next take and its
    expert's load are issued a work ahead.

    GEMM2's B (H and HS of the chunk's token tile) is loaded with TMA once
    the tile's ready count shows GEMM1's four items of the tile stored
    (DSv4.1's ready words, GEMM1's epilogue counting them); a chunk is taken
    only after every GEMM1 item was, and the B warp publishes its pending
    GEMM1 stages before it waits, so no wait depends on a stalled CTA.
    """

    def __init__(
        self,
        num_ab_stage: int = FUSED_STAGES,
        num_acc_stage: int = FUSED_ACC_STAGES,
        gather_lag: int = GATHER_LAG,
        chunk: int = CHUNK,
    ):
        super().__init__(2 * INTER, 2 * INTER // 128, HIDDEN, CTA_K, num_ab_stage)
        assert INTER == CTA_K and gather_lag < num_ab_stage
        assert (HIDDEN // 128) % chunk == 0
        self.num_acc_stage = num_acc_stage
        self.sf_vec_size = SF_VEC
        self.padded = INTER
        self.gather_lag = gather_lag
        self.chunk = chunk
        self.chunks = HIDDEN // 128 // chunk  # GEMM2 chunks per token tile

    @cute.jit
    def __call__(
        self,
        w13_ptr: cute.Pointer,
        s13_ptr: cute.Pointer,
        w2_ptr: cute.Pointer,
        s2_ptr: cute.Pointer,
        xb_ptr: cute.Pointer,
        xs_ptr: cute.Pointer,
        h_ptr: cute.Pointer,
        hb_ptr: cute.Pointer,
        hs_ptr: cute.Pointer,
        hsb_ptr: cute.Pointer,
        c_ptr: cute.Pointer,
        route_ptr: cute.Pointer,
        alpha1_ptr: cute.Pointer,
        scale_c_ptr: cute.Pointer,
        alpha2_ptr: cute.Pointer,
        rows: Int32,
        experts: Int32,
        cta_words: Int32,
        h_rows: Int32,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        """w13 (512, hidden, experts) and w2 (hidden, inter, experts) NVFP4,
        K-major, with their 128x4 scales; x as NVFP4 bytes `xb` (rows,
        hidden / 2) and linear scale words `xs`; H (`h_rows`, inter) NVFP4
        (`h_ptr` for GEMM2's TMA, `hb_ptr` its bytes) and HS in the per-tile
        layout (`hs_ptr`, `hsb_ptr` its bytes); C (`h_rows`, hidden) BF16;
        per-expert FP32 `g1_alpha`, `g1_scale_c`, `g2_alpha`."""
        self.a_dtype = w13_ptr.value_type
        self.b_dtype = h_ptr.value_type
        self.sf_dtype = s13_ptr.value_type
        self.mxf8f6f4 = False
        self.smem_alloc_a_dtype = self.a_dtype
        self.smem_alloc_b_dtype = self.b_dtype
        a1 = cute.make_tensor(
            w13_ptr,
            cute.make_ordered_layout((2 * INTER, HIDDEN, experts), order=(1, 0, 2)),
        )
        sfa1 = cute.make_tensor(
            s13_ptr, blockscaled_utils.tile_atom_to_shape_SF(a1.shape, SF_VEC)
        )
        a2 = cute.make_tensor(
            w2_ptr, cute.make_ordered_layout((HIDDEN, INTER, experts), order=(1, 0, 2))
        )
        sfa2 = cute.make_tensor(
            s2_ptr, blockscaled_utils.tile_atom_to_shape_SF(a2.shape, SF_VEC)
        )
        b = cute.make_tensor(
            h_ptr, cute.make_ordered_layout((h_rows, INTER, 1), order=(1, 0, 2))
        )
        sfb = cute.make_tensor(
            hs_ptr,
            blockscaled_utils.tile_atom_to_shape_SF(
                cute.make_ordered_layout(
                    (cute.ceil_div(h_rows, TILE) * 128, INTER, 1), order=(1, 0, 2)
                ).shape,
                SF_VEC,
            ),
        )
        c = cute.make_tensor(
            c_ptr, cute.make_ordered_layout((HIDDEN, h_rows), order=(0, 1))
        )
        words = HIDDEN // 64
        xb = cute.make_tensor(xb_ptr, cute.make_layout(rows * (HIDDEN // 2)))
        xs = cute.make_tensor(
            xs_ptr, cute.make_layout((rows, words), stride=(words, 1))
        )
        hb = cute.make_tensor(hb_ptr, cute.make_layout(h_rows * (INTER // 2)))
        hsb = cute.make_tensor(
            hsb_ptr,
            cute.make_layout((h_rows + TILE - 1) // TILE * tile_scale_bytes(INTER)),
        )
        alpha1 = cute.make_tensor(alpha1_ptr, cute.make_layout(experts))
        scale_c = cute.make_tensor(scale_c_ptr, cute.make_layout(experts))
        alpha2 = cute.make_tensor(alpha2_ptr, cute.make_layout(experts))
        ready = 4 + 2 * cta_words + h_rows
        route = cute.make_tensor(route_ptr, cute.make_layout(ready + cta_words))

        self.a_major_mode = cutlass.utils.LayoutEnum.from_tensor(a1).mma_major_mode()
        self.b_major_mode = cutlass.utils.LayoutEnum.from_tensor(b).mma_major_mode()
        self._setup_attributes()
        tiled_mma = self._tiled_mma((self.cta_m, self.cta_n))
        tile_mnk = (self.cta_m, self.cta_n, self.cta_k)
        a_op = sm100_utils.cluster_shape_to_tma_atom_A(
            self.cluster_shape_mn, tiled_mma.thr_id
        )
        b_op = sm100_utils.cluster_shape_to_tma_atom_B(
            self.cluster_shape_mn, tiled_mma.thr_id
        )
        a_smem_layout = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        sfa_smem_layout = cute.slice_(
            self.sfa_smem_layout_staged, (None, None, None, 0)
        )
        vmnk = self.cluster_layout_vmnk.shape
        tma_atom_a1, tma_a1 = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, a1, a_smem_layout, tile_mnk, tiled_mma, vmnk
        )
        tma_atom_sfa1, tma_sfa1 = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            sfa1,
            sfa_smem_layout,
            tile_mnk,
            tiled_mma,
            vmnk,
            internal_type=cutlass.Int16,
        )
        tma_atom_a2, tma_a2 = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, a2, a_smem_layout, tile_mnk, tiled_mma, vmnk
        )
        tma_atom_sfa2, tma_sfa2 = cute.nvgpu.make_tiled_tma_atom_A(
            a_op,
            sfa2,
            sfa_smem_layout,
            tile_mnk,
            tiled_mma,
            vmnk,
            internal_type=cutlass.Int16,
        )
        b_smem_layout = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        tma_atom_b, tma_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, b, b_smem_layout, tile_mnk, tiled_mma, vmnk
        )
        sfb_smem_layout = cute.slice_(
            self.sfb_smem_layout_staged, (None, None, None, 0)
        )
        tma_atom_sfb, tma_sfb = cute.nvgpu.make_tiled_tma_atom_B(
            sm100_utils.cluster_shape_to_tma_atom_B(
                self.cluster_shape_mn, self.tiled_mma_sfb.thr_id
            ),
            sfb,
            sfb_smem_layout,
            self.mma_tiler_sfb,
            self.tiled_mma_sfb,
            vmnk,
            internal_type=cutlass.Int16,
        )
        self.tma_bytes_a = cute.size_in_bytes(
            self.a_dtype, a_smem_layout
        ) + cute.size_in_bytes(self.sf_dtype, sfa_smem_layout)
        self.tma_bytes_b = cute.size_in_bytes(
            self.b_dtype, b_smem_layout
        ) + cute.size_in_bytes(self.sf_dtype, sfb_smem_layout)
        self.fused_kernel(
            tiled_mma,
            self.tiled_mma_sfb,
            (tma_atom_a1, tma_a1, tma_atom_sfa1, tma_sfa1),
            (tma_atom_a2, tma_a2, tma_atom_sfa2, tma_sfa2),
            (tma_atom_b, tma_b, tma_atom_sfb, tma_sfb),
            route,
            (hb, hsb, alpha1, scale_c, c, alpha2),
            (xb, xs),
            cta_words,
            ready,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.sfa_smem_layout_staged,
            self.sfb_smem_layout_staged,
        ).launch(
            grid=(ctas, 1, 1),
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def fused_kernel(
        self,
        tiled_mma: cute.TiledMma,
        tiled_mma_sfb: cute.TiledMma,
        a1_side: tuple,
        a2_side: tuple,
        b_tma: tuple,
        mRoute: cute.Tensor,
        epi: tuple,
        b_side: tuple,
        cta_words: Int32,
        ready: Int32,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
    ):
        """Warps: 0 schedules and loads A, 1 loads B, 2 issues the MMAs, 4-7
        run the epilogues (DSv4.1's roles)."""
        tma_atom_a1, mA1, tma_atom_sfa1, mSFA1 = a1_side
        tma_atom_a2, mA2, tma_atom_sfa2, mSFA2 = a2_side
        tma_atom_b, mB, tma_atom_sfb, mSFB = b_tma
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        if warp_idx == 0:
            for atom in (
                tma_atom_a1,
                tma_atom_sfa1,
                tma_atom_a2,
                tma_atom_sfa2,
                tma_atom_b,
                tma_atom_sfb,
            ):
                cpasync.prefetch_descriptor(atom)
        block_in_cluster_coord_vmnk = cluster_layout_vmnk.get_flat_coord(
            cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        )
        AB_Stage = self.num_ab_stage
        Acc_Stage = self.num_acc_stage

        @cute.struct
        class SharedStorage:
            ab_pipeline_bars: cute.struct.MemRange[cutlass.Int64, AB_Stage * 2]
            acc_pipeline_bars: cute.struct.MemRange[cutlass.Int64, Acc_Stage * 2]
            tmem_barrier: cutlass.Int64
            tmem_base_ptr: cutlass.Int32
            ring_full: cute.struct.MemRange[cutlass.Int64, RING]
            ring_empty: cute.struct.MemRange[cutlass.Int64, RING]
            ring_work: cute.struct.MemRange[cutlass.Int32, RING]

        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        ring = (
            cute.make_tensor(storage.ring_work.data_ptr(), cute.make_layout(RING)),
            storage.ring_full.data_ptr(),
            storage.ring_empty.data_ptr(),
        )
        ab_pipeline = PipelineAsync.create(
            barrier_storage=storage.ab_pipeline_bars.data_ptr(),
            num_stages=AB_Stage,
            producer_group=CooperativeGroup(Agent.Thread, 2),
            consumer_group=CooperativeGroup(Agent.Thread),
            defer_sync=True,
        )
        ab_full_bar = ab_pipeline.sync_object_full.barrier_storage
        ab_empty_bar = ab_pipeline.sync_object_empty.barrier_storage
        acc_pipeline = PipelineUmmaAsync.create(
            barrier_storage=storage.acc_pipeline_bars.data_ptr(),
            num_stages=Acc_Stage,
            producer_group=CooperativeGroup(Agent.Thread),
            consumer_group=CooperativeGroup(Agent.Thread, 128),
            defer_sync=True,
        )
        tmem_bar = storage.tmem_barrier.ptr
        tmem_base_smem_ptr = storage.tmem_base_ptr.ptr
        if warp_idx == 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(tmem_bar, 32 + 128)
                for j in cutlass.range_constexpr(RING):
                    cute.arch.mbarrier_init(ring[1] + j, 1)
                    # The B and MMA warps and the four epilogue warps.
                    cute.arch.mbarrier_init(ring[2] + j, 6)
        pipeline_init_arrive(cluster_shape_mn=None, is_relaxed=True)
        pipeline_init_wait(cluster_shape_mn=None)
        sA = smem.allocate_tensor(
            element_type=self.smem_alloc_a_dtype,
            layout=a_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=a_smem_layout_staged.inner,
        )
        sB = smem.allocate_tensor(
            element_type=self.smem_alloc_b_dtype,
            layout=b_smem_layout_staged.outer,
            byte_alignment=128,
            swizzle=b_smem_layout_staged.inner,
        )
        sSFA = smem.allocate_tensor(
            element_type=self.sf_dtype,
            layout=sfa_smem_layout_staged,
            byte_alignment=128,
        )
        sSFB = smem.allocate_tensor(
            element_type=self.sf_dtype,
            layout=sfb_smem_layout_staged,
            byte_alignment=128,
        )

        # The record comes from the kernel before this one (the route kernel
        # or `moe_front`). The first work's expert, if it is a GEMM1 item,
        # loads with the tile count.
        cute.arch.griddepcontrol_wait()
        bid, _, _ = cute.arch.block_idx()
        n1 = mRoute[1] * self.m_tiles
        first_expert = mRoute[4 + bid // self.m_tiles]
        thr_mma = tiled_mma.get_slice(Int32(0))
        if warp_idx == 0:
            a_cta_layout = cute.make_layout(
                cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape
            )
            tile_mk = (self.cta_m, self.cta_k)

            def partition(atom, tensor, smem_tensor):
                return cpasync.tma_partition(
                    atom,
                    block_in_cluster_coord_vmnk[2],
                    a_cta_layout,
                    cute.group_modes(smem_tensor, 0, 3),
                    cute.group_modes(
                        thr_mma.partition_A(
                            cute.local_tile(tensor, tile_mk, (None, None, None))
                        ),
                        0,
                        3,
                    ),
                )

            tAsA, tAgA1 = partition(tma_atom_a1, mA1, sA)
            _, tAgA2 = partition(tma_atom_a2, mA2, sA)
            tAsSFA, tAgSFA1 = partition(tma_atom_sfa1, mSFA1, sSFA)
            _, tAgSFA2 = partition(tma_atom_sfa2, mSFA2, sSFA)
            self.a_warp(
                ring,
                mRoute,
                n1,
                first_expert,
                ab_full_bar,
                ab_empty_bar,
                (tma_atom_a1, tAgA1, tma_atom_sfa1, cute.filter_zeros(tAgSFA1)),
                (tma_atom_a2, tAgA2, tma_atom_sfa2, cute.filter_zeros(tAgSFA2)),
                tAsA,
                cute.filter_zeros(tAsSFA),
            )
        elif warp_idx == 1:
            self.b_warp(
                tma_atom_b,
                mB,
                tma_atom_sfb,
                mSFB,
                tiled_mma_sfb,
                thr_mma,
                cluster_layout_vmnk,
                block_in_cluster_coord_vmnk,
                sB,
                sSFB,
                ab_full_bar,
                ab_empty_bar,
                mRoute,
                b_side,
                cta_words,
                ready,
                ring,
                n1,
            )
        elif warp_idx == 2:
            self.mma_warp2(
                ab_full_bar,
                ab_empty_bar,
                acc_pipeline,
                tmem_bar,
                tmem_base_smem_ptr,
                tiled_mma,
                sA,
                sB,
                sSFA,
                sSFB,
                sfa_smem_layout_staged,
                sfb_smem_layout_staged,
                ring,
                n1,
            )
        elif warp_idx >= self.epilogue_warp:
            self.epilogue(
                tidx - 32 * self.epilogue_warp,
                tmem_bar,
                tmem_base_smem_ptr,
                acc_pipeline,
                tiled_mma,
                thr_mma,
                mB,
                mRoute,
                epi,
                cta_words,
                ready,
                ring,
                n1,
            )
        cute.arch.barrier()

    @cute.jit
    def tile_of(self, w: Int32, n1: Int32, total: Int32) -> Int32:
        """The token tile of work `w` (0 past the last work)."""
        tile = Int32(0)
        if w < n1:
            tile = w // self.m_tiles
        elif w < total:
            tile = (w - n1) // self.chunks
        return tile

    @cute.jit
    def a_warp(
        self,
        ring: tuple,
        mRoute: cute.Tensor,
        n1: Int32,
        first_expert: Int32,
        ab_full_bar: cute.Pointer,
        ab_empty_bar: cute.Pointer,
        a1: tuple,
        a2: tuple,
        tAsA: cute.Tensor,
        tAsSFA: cute.Tensor,
    ):
        """Schedule (class docstring) and load each work's A and its scales
        at the work's expert; -1 ends the ring."""
        tma_atom_a1, tAgA1, tma_atom_sfa1, tAgSFA1 = a1
        tma_atom_a2, tAgA2, tma_atom_sfa2, tAgSFA2 = a2
        mWork, ring_full, ring_empty = ring
        lane = cute.arch.lane_idx()
        bid, _, _ = cute.arch.block_idx()
        grid, _, _ = cute.arch.grid_dim()
        counter = (mRoute.iterator + 2).toint()
        total = n1 + n1 // self.m_tiles * self.chunks
        policy = Int64(EVICT_FIRST)
        state = make_pipeline_state(PipelineUserType.Producer, self.num_ab_stage)
        posted = make_pipeline_state(PipelineUserType.Producer, RING)
        taken = Int32(0)
        if lane == 0:
            taken = take_work(counter)
        w = bid
        expert = first_expert
        if w >= n1:
            expert = mRoute[4 + self.tile_of(w, n1, total)]
        while w < total:
            # The next work and its expert, then the take after it, all in
            # flight while this work's loads issue.
            w_next = grid + cute.arch.shuffle_sync(taken, 0)
            if lane == 0:
                taken = take_work(counter)
            expert_next = mRoute[4 + self.tile_of(w_next, n1, total)]
            cute.arch.mbarrier_wait(ring_empty + posted.index, posted.phase)
            if lane == 0:
                mWork[posted.index] = w
                cute.arch.mbarrier_arrive(ring_full + posted.index)
            posted.advance()
            if w < n1:
                n_tile = w // self.m_tiles
                m_tile = w - n_tile * self.m_tiles
                tAgA_item = tAgA1[(None, m_tile, None, expert)]
                tAgSFA_item = tAgSFA1[(None, m_tile, None, expert)]
                for k_tile in cutlass.range(self.k_tiles, unroll=1):
                    cute.arch.mbarrier_wait(ab_empty_bar + state.index, state.phase)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            ab_full_bar + state.index, self.tma_bytes_a
                        )
                    cute.copy(
                        tma_atom_a1,
                        tAgA_item[(None, k_tile)],
                        tAsA[(None, state.index)],
                        tma_bar_ptr=ab_full_bar + state.index,
                        cache_policy=policy,
                    )
                    cute.copy(
                        tma_atom_sfa1,
                        tAgSFA_item[(None, k_tile)],
                        tAsSFA[(None, state.index)],
                        tma_bar_ptr=ab_full_bar + state.index,
                        cache_policy=policy,
                    )
                    state.advance()
            else:
                chunk = w - n1
                n_tile = chunk // self.chunks
                m0 = (chunk - n_tile * self.chunks) * self.chunk
                for j in cutlass.range(self.chunk, unroll=1):
                    cute.arch.mbarrier_wait(ab_empty_bar + state.index, state.phase)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            ab_full_bar + state.index, self.tma_bytes_a
                        )
                    cute.copy(
                        tma_atom_a2,
                        tAgA2[(None, m0 + j, 0, expert)],
                        tAsA[(None, state.index)],
                        tma_bar_ptr=ab_full_bar + state.index,
                        cache_policy=policy,
                    )
                    cute.copy(
                        tma_atom_sfa2,
                        tAgSFA2[(None, m0 + j, 0, expert)],
                        tAsSFA[(None, state.index)],
                        tma_bar_ptr=ab_full_bar + state.index,
                        cache_policy=policy,
                    )
                    state.advance()
            w = w_next
            expert = expert_next
        cute.arch.mbarrier_wait(ring_empty + posted.index, posted.phase)
        if lane == 0:
            mWork[posted.index] = Int32(-1)
            cute.arch.mbarrier_arrive(ring_full + posted.index)
        cute.arch.griddepcontrol_launch_dependents()
        # Keep shared memory alive until the MMA warp releases every stage.
        for _ in cutlass.range(self.num_ab_stage, unroll=1):
            cute.arch.mbarrier_wait(ab_empty_bar + state.index, state.phase)
            state.advance()

    @cute.jit
    def read_work(self, ring: tuple, index: Int32, phase: Int32) -> Int32:
        """The ring's work at `index`; the warp then releases the slot."""
        mWork, ring_full, ring_empty = ring
        cute.arch.mbarrier_wait(ring_full + index, phase)
        w = mWork[index]
        cute.arch.sync_warp()
        if cute.arch.lane_idx() == 0:
            cute.arch.mbarrier_arrive(ring_empty + index)
        return w

    @cute.jit
    def b_warp(
        self,
        tma_atom_b: cute.CopyAtom,
        mB: cute.Tensor,
        tma_atom_sfb: cute.CopyAtom,
        mSFB: cute.Tensor,
        tiled_mma_sfb: cute.TiledMma,
        thr_mma: cute.ThrMma,
        cluster_layout_vmnk: cute.Layout,
        block_in_cluster_coord_vmnk: tuple,
        sB: cute.Tensor,
        sSFB: cute.Tensor,
        ab_full_bar: cute.Pointer,
        ab_empty_bar: cute.Pointer,
        mRoute: cute.Tensor,
        b_side: tuple,
        cta_words: Int32,
        ready: Int32,
        ring: tuple,
        n1: Int32,
    ):
        """GEMM1 items: B gathered from x. Per stage, the lanes copy the 16-byte
        chunks of the tile's rows (`cta_k / 2` bytes each) with `cp.async` to
        their addresses under the 128-byte swizzle TMA and the MMA apply, and
        each row's scale words (one per 64 columns) into B's scale atom; rows
        past the tile's limit are skipped (their columns are never stored).
        A stage is published `gather_lag` stages after its copies are issued,
        so the warp never waits for a copy it has just issued. GEMM2 chunks:
        H and HS of the token tile with TMA once its ready count reaches
        GEMM1's m tiles; the pending GEMM1 stages are published first."""
        xb, xs = b_side
        lane = cute.arch.lane_idx()
        S = self.num_ab_stage
        lag = self.gather_lag
        row_bytes = self.cta_k // 2
        chunks = row_bytes // 16  # 16-byte chunks of a stage row
        atoms = self.cta_k // 64  # scale words of a stage row
        b_stage_bytes = TILE * row_bytes
        sf_stage_bytes = 512 * atoms
        b_base = sB.iterator.toint()
        sf_base = sSFB.iterator.toint()
        per_lane = TILE * chunks // 32
        sf_per_lane = (TILE * atoms + 31) // 32
        token = cute.make_rmem_tensor((per_lane,), Int32)
        sf_token = cute.make_rmem_tensor((sf_per_lane,), Int32)
        k_bytes = self.k // 2
        k_words = self.k // 64
        b_cta_layout = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_atom_b,
            block_in_cluster_coord_vmnk[1],
            b_cta_layout,
            cute.group_modes(sB, 0, 3),
            cute.group_modes(
                thr_mma.partition_B(
                    cute.local_tile(mB, (self.cta_n, self.cta_k), (None, None, None))
                ),
                0,
                3,
            ),
        )
        tBsSFB, tBgSFB = cpasync.tma_partition(
            tma_atom_sfb,
            block_in_cluster_coord_vmnk[1],
            b_cta_layout,
            cute.group_modes(sSFB, 0, 3),
            cute.group_modes(
                tiled_mma_sfb.get_slice(Int32(0)).partition_B(
                    cute.local_tile(mSFB, (128, self.cta_k), (None, None, None))
                ),
                0,
                3,
            ),
        )
        tBsSFB = cute.filter_zeros(tBsSFB)
        tBgSFB = cute.filter_zeros(tBgSFB)
        state = make_pipeline_state(PipelineUserType.Producer, S)
        taken = make_pipeline_state(PipelineUserType.Consumer, RING)
        issued = Int32(0)  # gathered stages of the item, before its flush
        w = self.read_work(ring, taken.index, taken.phase)
        taken.advance()
        self.gather_rows(token, sf_token, w, n1, mRoute, cta_words)
        while w >= 0:
            if w < n1:
                for k_tile in cutlass.range(self.k_tiles, unroll=1):
                    cute.arch.mbarrier_wait(ab_empty_bar + state.index, state.phase)
                    for j in cutlass.range_constexpr(sf_per_lane):
                        u = lane + 32 * j
                        if sf_token[j] >= 0:
                            r = u // atoms
                            atom = u - r * atoms
                            cp_async_4(
                                sf_base
                                + state.index * sf_stage_bytes
                                + atom * 512
                                + r * 16,
                                (
                                    xs.iterator
                                    + sf_token[j] * k_words
                                    + k_tile * atoms
                                    + atom
                                ).toint(),
                            )
                    for j in cutlass.range_constexpr(per_lane):
                        if token[j] >= 0:
                            u = lane + 32 * j
                            r = u // chunks
                            c = u - r * chunks
                            linear = (
                                b_base
                                + state.index * b_stage_bytes
                                + (c // 8) * (TILE * 128)
                                + r * 128
                                + (c % 8) * 16
                            )
                            cp_async_16(
                                linear ^ (((linear >> 7) & 7) << 4),
                                (
                                    xb.iterator
                                    + token[j] * k_bytes
                                    + k_tile * row_bytes
                                    + c * 16
                                ).toint(),
                            )
                    cute.arch.cp_async_commit_group()
                    if issued >= lag:
                        cute.arch.cp_async_wait_group(lag)
                        publish_stage(ab_full_bar + (state.index + S - lag) % S)
                    issued += 1
                    state.advance()
            else:
                n_tile = (w - n1) // self.chunks
                wait_ready((mRoute.iterator + ready + n_tile).toint(), self.m_tiles)
                for _ in cutlass.range(self.chunk, unroll=1):
                    cute.arch.mbarrier_wait(ab_empty_bar + state.index, state.phase)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            ab_full_bar + state.index, self.tma_bytes_b
                        )
                    cute.copy(
                        tma_atom_b,
                        tBgB[(None, n_tile, 0, 0)],
                        tBsB[(None, state.index)],
                        tma_bar_ptr=ab_full_bar + state.index,
                    )
                    cute.copy(
                        tma_atom_sfb,
                        tBgSFB[(None, n_tile, 0, 0)],
                        tBsSFB[(None, state.index)],
                        tma_bar_ptr=ab_full_bar + state.index,
                    )
                    state.advance()
            w_next = self.read_work(ring, taken.index, taken.phase)
            taken.advance()
            if w < n1:
                # The next work's token rows load while this item's last
                # stages are published, before any wait of the next work
                # (else the MMA would wait for them until the next item's
                # gather has started).
                self.gather_rows(token, sf_token, w_next, n1, mRoute, cta_words)
                issued = self.flush_gather(ab_full_bar, state.index, issued)
            w = w_next
        for _ in cutlass.range(S, unroll=1):
            cute.arch.mbarrier_wait(ab_empty_bar + state.index, state.phase)
            state.advance()

    @cute.jit
    def gather_rows(
        self,
        token: cute.Tensor,
        sf_token: cute.Tensor,
        w: Int32,
        n1: Int32,
        mRoute: cute.Tensor,
        cta_words: Int32,
    ):
        """The x rows this lane copies for GEMM1 item `w` (-1: none, or `w`
        not a GEMM1 item): `token[j]` for the 16-byte chunks `lane + 32 j`
        of the stage, `sf_token[j]` for its scale words. The rows and the
        tile's limit are loaded independently, then masked."""
        lane = cute.arch.lane_idx()
        chunks = self.cta_k // 32
        atoms = self.cta_k // 64
        for j in cutlass.range_constexpr(cute.size(token)):
            token[j] = Int32(-1)
        for j in cutlass.range_constexpr(cute.size(sf_token)):
            sf_token[j] = Int32(-1)
        if w >= 0 and w < n1:
            n_tile = w // self.m_tiles
            row0 = n_tile * TILE
            limit = mRoute[4 + cta_words + n_tile]
            for j in cutlass.range_constexpr(cute.size(token)):
                r = (lane + 32 * j) // chunks
                row = mRoute[4 + 2 * cta_words + row0 + r]
                if row0 + r < limit:
                    token[j] = row
            for j in cutlass.range_constexpr(cute.size(sf_token)):
                u = lane + 32 * j
                r = u // atoms
                if u < TILE * atoms:
                    row = mRoute[4 + 2 * cta_words + row0 + r]
                    if row0 + r < limit:
                        sf_token[j] = row

    @cute.jit
    def flush_gather(
        self, ab_full_bar: cute.Pointer, index: Int32, issued: Int32
    ) -> Int32:
        """Publish the gathered stages still pending (the last `min(issued,
        gather_lag)` before stage `index`, oldest first); returns 0."""
        S = self.num_ab_stage
        cute.arch.cp_async_wait_group(0)
        pending = issued
        if pending > self.gather_lag:
            pending = Int32(self.gather_lag)
        for j in cutlass.range(pending, unroll=1):
            publish_stage(ab_full_bar + (index + S - pending + j) % S)
        return Int32(0)

    @cute.jit
    def mma_warp2(
        self,
        ab_full_bar,
        ab_empty_bar,
        acc_pipeline,
        tmem_bar,
        tmem_base_smem_ptr,
        tiled_mma: cute.TiledMma,
        sA: cute.Tensor,
        sB: cute.Tensor,
        sSFA: cute.Tensor,
        sSFB: cute.Tensor,
        sfa_smem_layout_staged: cute.Layout,
        sfb_smem_layout_staged: cute.Layout,
        ring: tuple,
        n1: Int32,
    ):
        """DSv4.1's MMA warp: a GEMM1 item is one accumulator over 24 K
        tiles, a GEMM2 chunk `chunk` accumulators of one K tile."""
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrB = tiled_mma.make_fragment_B(sB)
        cute.arch.alloc_tmem(TMEM_COLUMNS, tmem_base_smem_ptr)
        cute.arch.mbarrier_arrive(tmem_bar)
        cute.arch.relinquish_tmem_alloc_permit()
        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_smem_ptr)
        tCtAcc_base = cute.make_tensor(tmem_ptr, self._acc_layout(tiled_mma))
        tCtSFA = cute.make_tensor(
            cute.recast_ptr(tmem_ptr + self.num_acc_tmem_cols, dtype=self.sf_dtype),
            blockscaled_utils.make_tmem_layout_sfa(
                tiled_mma,
                tiled_mma.shape_mnk,
                self.sf_vec_size,
                cute.slice_(sfa_smem_layout_staged, (None, None, None, 0)),
            ),
        )
        tCtSFB = cute.make_tensor(
            cute.recast_ptr(
                tmem_ptr + self.num_acc_tmem_cols + self.num_sfa_tmem_cols,
                dtype=self.sf_dtype,
            ),
            blockscaled_utils.make_tmem_layout_sfb(
                tiled_mma,
                tiled_mma.shape_mnk,
                self.sf_vec_size,
                cute.slice_(sfb_smem_layout_staged, (None, None, None, 0)),
            ),
        )
        copy_sfa, tCsSFA_s2t, tCtSFA_s2t = self._s2t_copy(sSFA, tCtSFA)
        copy_sfb, tCsSFB_s2t, tCtSFB_s2t = self._s2t_copy(sSFB, tCtSFB)
        ab_state = make_pipeline_state(PipelineUserType.Consumer, self.num_ab_stage)
        acc_state = make_pipeline_state(PipelineUserType.Producer, self.num_acc_stage)
        taken = make_pipeline_state(PipelineUserType.Consumer, RING)
        w = self.read_work(ring, taken.index, taken.phase)
        taken.advance()
        while w >= 0:
            items = Int32(self.chunk)
            k_tiles = Int32(1)
            if w < n1:
                items = Int32(1)
                k_tiles = Int32(self.k_tiles)
            for _ in cutlass.range(items, unroll=1):
                acc_pipeline.producer_acquire(acc_state)
                tCtAcc = tCtAcc_base[(None, None, None, acc_state.index)]
                for k_tile in cutlass.range(k_tiles, unroll=1):
                    cute.arch.mbarrier_wait(
                        ab_full_bar + ab_state.index, ab_state.phase
                    )
                    stage = (None, None, None, None, ab_state.index)
                    cute.copy(copy_sfa, tCsSFA_s2t[stage], tCtSFA_s2t)
                    cute.copy(copy_sfb, tCsSFB_s2t[stage], tCtSFB_s2t)
                    tiled_mma.set(tcgen05.Field.ACCUMULATE, k_tile != 0)
                    operand = (None, None, None, ab_state.index)
                    cute.gemm(
                        tiled_mma,
                        tCtAcc,
                        [tCrA[operand], tCtSFA],
                        [tCrB[operand], tCtSFB],
                        tCtAcc,
                    )
                    with cute.arch.elect_one():
                        tcgen05.commit(
                            ab_empty_bar + ab_state.index, None, self.cta_group
                        )
                    ab_state.advance()
                acc_pipeline.producer_commit(acc_state)
                acc_state.advance()
            w = self.read_work(ring, taken.index, taken.phase)
            taken.advance()
        # Free the tensor memory once the epilogue has read it.
        cute.arch.mbarrier_wait(tmem_bar, 0)
        cute.arch.mbarrier_arrive(tmem_bar)
        cute.arch.mbarrier_wait(tmem_bar, 1)
        cute.arch.dealloc_tmem(tmem_ptr, TMEM_COLUMNS)

    @cute.jit
    def epilogue(
        self,
        epi_tid: Int32,
        tmem_bar,
        tmem_base_smem_ptr,
        acc_pipeline,
        tiled_mma: cute.TiledMma,
        thr_mma: cute.ThrMma,
        mB: cute.Tensor,
        mRoute: cute.Tensor,
        epi: tuple,
        cta_words: Int32,
        ready: Int32,
        ring: tuple,
        n1: Int32,
    ):
        """GEMM1 items: `store1`, then the tile's ready count (DSv4.1's
        GEMM1). GEMM2 chunks: `store2` per m tile."""
        cute.arch.mbarrier_arrive(tmem_bar)
        cute.arch.mbarrier_wait(tmem_bar, 0)
        tmem_ptr = cute.arch.retrieve_tmem_ptr(self.acc_dtype, 16, tmem_base_smem_ptr)
        tCtAcc_base = cute.make_tensor(tmem_ptr, self._acc_layout(tiled_mma))
        # FlashInfer's TMEM load for M-major BF16 C (16x256b): each thread
        # holds rows s, s + 8, s + 16, s + 24 of its warp's 32 (s = lane / 4),
        # two columns each.
        copy_atom_t2r = sm100_utils.get_tmem_load_op(
            (self.cta_m, self.cta_n, self.cta_k),
            cutlass.utils.LayoutEnum.COL_MAJOR,
            cutlass.BFloat16,
            self.acc_dtype,
            (self.cta_m, self.cta_n),
            False,
        )
        tiled_copy_t2r = tcgen05.make_tmem_copy(
            copy_atom_t2r, tCtAcc_base[((None, None), 0, 0, 0)]
        )
        thr_copy_t2r = tiled_copy_t2r.get_slice(epi_tid)
        tDtAcc_base = thr_copy_t2r.partition_S(tCtAcc_base[((None, None), 0, 0, None)])
        coord_c = cute.make_identity_tensor((HIDDEN, cute.size(mB, mode=[0]), 1))
        tCcC = thr_mma.partition_C(
            cute.local_tile(coord_c, (self.cta_m, self.cta_n), (None, None, None))
        )
        tDcC_all = thr_copy_t2r.partition_D(
            tCcC[((None, None), 0, 0, None, None, None)]
        )
        tDrAcc = cute.make_rmem_tensor(
            tDcC_all[(None, None, None, 0, 0, 0)].shape, self.acc_dtype
        )
        _, _, _, _, _, mAlpha2 = epi
        state = make_pipeline_state(PipelineUserType.Consumer, self.num_acc_stage)
        taken = make_pipeline_state(PipelineUserType.Consumer, RING)
        w = self.read_work(ring, taken.index, taken.phase)
        taken.advance()
        while w >= 0:
            if w < n1:
                n_tile = w // self.m_tiles
                m_tile = w - n_tile * self.m_tiles
                acc_pipeline.consumer_wait(state)
                cute.copy(
                    tiled_copy_t2r, tDtAcc_base[(None, None, None, state.index)], tDrAcc
                )
                cute.arch.fence_view_async_tmem_load()
                acc_pipeline.consumer_release(state)
                state.advance()
                self.store1(tDrAcc, epi, mRoute, cta_words, n_tile, m_tile)
                # Every epilogue warp's stores of the item, then one release
                # of its tile's ready count.
                cute.arch.barrier(barrier_id=2, number_of_threads=128)
                if epi_tid == 0:
                    cute.arch.fence_proxy("async.global")
                    red_add_release((mRoute.iterator + ready + n_tile).toint())
            else:
                chunk = w - n1
                n_tile = chunk // self.chunks
                m0 = (chunk - n_tile * self.chunks) * self.chunk
                row_limit = mRoute[4 + cta_words + n_tile]
                alpha = mAlpha2[mRoute[4 + n_tile]]
                for j in cutlass.range(self.chunk, unroll=1):
                    acc_pipeline.consumer_wait(state)
                    cute.copy(
                        tiled_copy_t2r,
                        tDtAcc_base[(None, None, None, state.index)],
                        tDrAcc,
                    )
                    cute.arch.fence_view_async_tmem_load()
                    acc_pipeline.consumer_release(state)
                    state.advance()
                    self.store2(
                        tDrAcc,
                        tDcC_all[(None, None, None, m0 + j, n_tile, 0)],
                        epi,
                        row_limit,
                        alpha,
                    )
            w = self.read_work(ring, taken.index, taken.phase)
            taken.advance()
        cute.arch.mbarrier_arrive(tmem_bar)
        cute.arch.mbarrier_wait(tmem_bar, 1)

    @cute.jit
    def store1(self, tDrAcc, epi, mRoute, cta_words, n_tile, m_tile):
        """GEMM1's epilogue: H and HS of the item (module docstring). The
        thread holds, for tile rows `t, t + 1` (`t` = 2 x lane % 4), the up and
        gate rows of H columns `p` (registers 0-3) and `p + 1` (4-7), `p` =
        64 x m_tile + 16 x warp + 2 x lane / 4; a 16-column block, one warp's
        columns, shares an E4M3 scale. HS is in the per-tile layout GEMM2's
        B scales use."""
        mH, mHS, mAlpha, mScaleC, _, _ = epi
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx()) - self.epilogue_warp
        lane = cute.arch.lane_idx()
        token = (lane % 4) * 2
        pair = warp * 16 + (lane // 4) * 2
        expert = mRoute[4 + n_tile]
        alpha = mAlpha[expert]
        scale_c = mScaleC[expert]
        row0 = n_tile * TILE
        valid = mRoute[4 + cta_words + n_tile] - row0
        lo_a = silu_mul(tDrAcc[0], tDrAcc[2], alpha, scale_c)
        lo_b = silu_mul(tDrAcc[1], tDrAcc[3], alpha, scale_c)
        hi_a = silu_mul(tDrAcc[4], tDrAcc[6], alpha, scale_c)
        hi_b = silu_mul(tDrAcc[5], tDrAcc[7], alpha, scale_c)
        amax_a = abs_max(lo_a, hi_a)
        amax_b = abs_max(lo_b, hi_b)
        for shift in cutlass.range_constexpr(4, 1, -1):
            amax_a = cute.arch.fmax(
                amax_a, cute.arch.shuffle_sync_bfly(amax_a, 1 << shift)
            )
            amax_b = cute.arch.fmax(
                amax_b, cute.arch.shuffle_sync_bfly(amax_b, 1 << shift)
            )
        code_a, inverse_a = nvfp4_scale(amax_a)
        code_b, inverse_b = nvfp4_scale(amax_b)
        h_row = self.padded // 2
        column = (m_tile * 64 + pair) // 2
        if token < valid:
            mH[(row0 + token) * h_row + column] = Uint8(
                e2m1_pair(lo_a, hi_a, inverse_a)
            )
        if token + 1 < valid:
            mH[(row0 + token + 1) * h_row + column] = Uint8(
                e2m1_pair(lo_b, hi_b, inverse_b)
            )
        if lane < 4:
            tile_bytes = tile_scale_bytes(self.padded)
            block = m_tile * 4 + warp
            base = n_tile * tile_bytes + (block // 4) * 512 + block % 4
            if token < valid:
                mHS[base + token * 16] = Uint8(code_a)
            if token + 1 < valid:
                mHS[base + (token + 1) * 16] = Uint8(code_b)

    @cute.jit
    def store2(self, tDrAcc, tDcC, epi, row_limit, alpha):
        """GEMM2's epilogue: the tile's rows below its limit times
        `g2_alpha[e]`, rounded to BF16, at their unshuffled hidden index.
        Register `2 j + c` holds shuffled row `s + 8 j` of token column `c`,
        which is hidden index `4 s + j` unshuffled, so a column's four values
        are one 8-byte store."""
        _, _, _, _, mC, _ = epi
        tDrC = cute.make_rmem_tensor(tDrAcc.shape, cutlass.BFloat16)
        tDrC.store((tDrAcc.load() * alpha).to(cutlass.BFloat16))
        bits = cute.recast_tensor(tDrC, cutlass.Uint16)
        for c in cutlass.range_constexpr(2):
            coord = tDcC[c]
            if coord[1] < row_limit:
                st_global_v2_b32(
                    (
                        mC.iterator + coord[1] * HIDDEN + unshuffled_row(coord[0])
                    ).toint(),
                    Uint32(bits[c]) | (Uint32(bits[2 + c]) << Uint32(16)),
                    Uint32(bits[4 + c]) | (Uint32(bits[6 + c]) << Uint32(16)),
                )


# ---------------------------------------------------------------- host
def _ptr(dtype, t: torch.Tensor, align: int):
    return make_ptr(dtype, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=align)


def _fake(dtype, align: int):
    return make_ptr(dtype, align, cute.AddressSpace.gmem, assumed_align=align)


@cache
def _route(device_index: int, built: int):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            RoutedExpertRoute(levels_for(built)),
            _fake(cutlass.Int32, 4),
            _fake(cutlass.Int32, 4),
            _fake(cutlass.Int32, 4),
            Int32(1),
            Int32(TOP_K),
            Int32(EXPERTS),
            make_fake_stream(),
        )


@cache
def _gemms(device_index: int):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            Nvfp4MoeGemms(),
            _fake(cutlass.Float4E2M1FN, 32),
            _fake(cutlass.Float8E4M3FN, 16),
            _fake(cutlass.Float4E2M1FN, 32),
            _fake(cutlass.Float8E4M3FN, 16),
            _fake(cutlass.Uint8, 16),
            _fake(cutlass.Uint32, 16),
            _fake(cutlass.Float4E2M1FN, 16),
            _fake(cutlass.Uint8, 16),
            _fake(cutlass.Float8E4M3FN, 16),
            _fake(cutlass.Uint8, 16),
            _fake(cutlass.BFloat16, 16),
            _fake(cutlass.Int32, 16),
            _fake(cutlass.Float32, 16),
            _fake(cutlass.Float32, 16),
            _fake(cutlass.Float32, 16),
            Int32(1),
            Int32(EXPERTS),
            Int32(4),
            Int32(TILE),
            Int32(1),
            make_fake_stream(),
        )


@cache
def _sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def width(rows: int) -> int:
    return next(w for w in WIDTHS if rows <= w)


class LowLatencyNvfp4Experts:
    """Route kernel and the fused GEMMs bound to one layer's TRTLLM-Gen NVFP4
    expert tensors; `__call__` returns TRTLLM-Gen's `do_finalize=False` form
    (permuted unweighted rows, weights, permute map)."""

    def __init__(self, w13, w13_scale, w2, w2_scale, g1_alpha, g1_scale_c, g2_alpha):
        self.w13, self.w13_scale, self.w2, self.w2_scale = w13, w13_scale, w2, w2_scale
        self.g1_alpha = g1_alpha.float().contiguous()
        self.g1_scale_c = g1_scale_c.float().contiguous()
        self.g2_alpha = g2_alpha.float().contiguous()
        index = w13.device.index
        self.device_index = (
            torch.accelerator.current_device_index() if index is None else index
        )
        for built in WIDTHS:
            _route(self.device_index, built)
        _gemms(self.device_index)

    def __call__(
        self,
        x_fp4: torch.Tensor,
        x_scale: torch.Tensor,
        topk_ids: torch.Tensor,
        routed: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        """`x_fp4` [rows, 3072] u8 NVFP4 codes, `x_scale` [rows, 384] E4M3 bytes
        (linear), `topk_ids` int32 [rows, 8]; `routed`: the permutation and
        record the fused front built from them (`moe_front`), else the route
        kernel builds them. Returns (rows [8 x tiles, 6144] BF16 in permuted
        order, permuted [rows, 8] int32)."""
        rows = x_fp4.shape[0]
        device = x_fp4.device
        ctas = host.max_ctas(rows, TOP_K, EXPERTS)
        cw = host.cta_words(ctas)
        stream = current_cu_stream()
        if routed is not None:
            permuted, record = routed
        else:
            ids = topk_ids.to(torch.int32).contiguous()
            permuted = torch.empty((rows, TOP_K), dtype=torch.int32, device=device)
            record = torch.empty(
                host.route_words(ctas), dtype=torch.int32, device=device
            )
            _route(self.device_index, width(rows))(
                _ptr(cutlass.Int32, ids, 4),
                _ptr(cutlass.Int32, permuted, 4),
                _ptr(cutlass.Int32, record, 4),
                Int32(rows),
                Int32(TOP_K),
                Int32(EXPERTS),
                stream,
            )
        h_rows = TILE * ctas
        h = torch.empty((h_rows, INTER // 2), dtype=torch.uint8, device=device)
        hs = torch.empty(
            ctas * tile_scale_bytes(INTER), dtype=torch.uint8, device=device
        )
        sms = _sms(self.device_index)
        out = torch.empty((h_rows, HIDDEN), dtype=torch.bfloat16, device=device)
        _gemms(self.device_index)(
            _ptr(cutlass.Float4E2M1FN, self.w13, 32),
            _ptr(cutlass.Float8E4M3FN, self.w13_scale, 16),
            _ptr(cutlass.Float4E2M1FN, self.w2, 32),
            _ptr(cutlass.Float8E4M3FN, self.w2_scale, 16),
            _ptr(cutlass.Uint8, x_fp4, 16),
            _ptr(cutlass.Uint32, x_scale, 16),
            _ptr(cutlass.Float4E2M1FN, h, 16),
            _ptr(cutlass.Uint8, h, 16),
            _ptr(cutlass.Float8E4M3FN, hs, 16),
            _ptr(cutlass.Uint8, hs, 16),
            _ptr(cutlass.BFloat16, out, 16),
            _ptr(cutlass.Int32, record, 16),
            _ptr(cutlass.Float32, self.g1_alpha, 16),
            _ptr(cutlass.Float32, self.g1_scale_c, 16),
            _ptr(cutlass.Float32, self.g2_alpha, 16),
            Int32(rows),
            Int32(EXPERTS),
            Int32(cw),
            Int32(h_rows),
            Int32(sms - SIDE_SMS),
            stream,
        )
        return out, permuted


# ---------------------------------------------------------------- top-k
class RouteTop8Rows:
    """The small-M engine's top-8 (`sm103/moe/routing.py`: sigmoid, bias, top-8,
    weights normalized and scaled, rounded to BF16 values as TRTLLM-Gen's
    DeepSeekV3 routing emits them) for any row count: one warp per row, eight
    rows per CTA."""

    @cute.jit
    def __call__(
        self,
        logits: cutlass.Int64,
        bias: cutlass.Int64,
        scale: Float32,
        ids_out: cutlass.Int64,
        weights_out: cutlass.Int64,
        rows: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(logits, bias, scale, ids_out, weights_out, rows).launch(
            grid=[(rows + 7) // 8, 1, 1], block=[256, 1, 1], stream=stream, use_pdl=True
        )

    @cute.kernel
    def kernel(
        self,
        logits: cutlass.Int64,
        bias: cutlass.Int64,
        scale: Float32,
        ids_out: cutlass.Int64,
        weights_out: cutlass.Int64,
        rows: Int32,
    ):
        Int64 = cutlass.Int64
        cute.arch.griddepcontrol_launch_dependents()
        cute.arch.griddepcontrol_wait()
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        n = bid * 8 + (tid >> 5)
        lane = tid & 31
        if n < rows:
            src = logits + Int64(n * EXPERTS + lane * PER_LANE) * 4
            l0 = ld_cg_v4_f32(src)
            l1 = ld_cg_v4_f32(src + 16)
            b0 = ld_nc_v4_f32(bias + Int64(lane * PER_LANE) * 4)
            b1 = ld_nc_v4_f32(bias + Int64(lane * PER_LANE) * 4 + 16)
            logit = (*l0, *l1)
            bias_v = (*b0, *b1)
            scores = [routing_sigmoid(logit[j]) for j in range(PER_LANE)]
            keys = [routing_key(scores[j], bias_v[j]) for j in range(PER_LANE)]
            chosen, mine, total = top8_rows(scores, keys, lane)
            if lane < TOP_K:
                slot = Int64(n * TOP_K + lane) * 4
                st_global_b32(ids_out + slot, Uint32(chosen))
                st_global_b32f(weights_out + slot, routing_weight(scale, mine, total))


@cache
def _top8(device_index: int):
    with torch.accelerator.device_index(device_index):
        z = cutlass.Int64(0)
        return cute.compile(
            RouteTop8Rows(), z, z, Float32(1.0), z, z, Int32(1), make_fake_stream()
        )


def top8(logits: torch.Tensor, bias: torch.Tensor, scale: float):
    """(ids int32 [rows, 8], weights FP32 [rows, 8]) of FP32 `logits`."""
    rows = logits.shape[0]
    ids = torch.empty(rows, TOP_K, dtype=torch.int32, device=logits.device)
    weights = torch.empty(rows, TOP_K, dtype=torch.float32, device=logits.device)
    I64 = cutlass.Int64
    _top8(logits.device.index)(
        I64(logits.data_ptr()),
        I64(bias.data_ptr()),
        Float32(scale),
        I64(ids.data_ptr()),
        I64(weights.data_ptr()),
        Int32(rows),
        current_cu_stream(),
    )
    return ids, weights


# ---------------------------------------------------------------- layer plan
# Rows the plan is dispatched at (`config.max_rows("moe_ll_nvfp4")`), set by
# `enabled`; the kernels take up to MAX_ROWS.
DISPATCH_ROWS: list[int] = [MAX_ROWS]
# Whether any layer runs the plan (the boundary then builds its NVFP4 norm).
ENABLED: list[bool] = [False]


def enabled(vllm_config) -> bool:
    """The decode option `glm_loop_moe_ll_nvfp4`; also records the row caps
    (`moe_ll_nvfp4`, and `moe_front`'s `FRONT_ROWS`)."""
    from .config import decode_opt, max_rows

    DISPATCH_ROWS[0] = max_rows(vllm_config, "moe_ll_nvfp4", MAX_ROWS)
    moe_front.FRONT_ROWS[0] = max_rows(vllm_config, "moe_front", moe_front.DEFAULT_ROWS)
    on = bool(decode_opt(vllm_config, "glm_loop_moe_ll_nvfp4"))
    ENABLED[0] = ENABLED[0] or on
    return on


class LowLatencyNvfp4Moe:
    """One GLM-5.4 MoE layer's routed experts on the fused GEMMs: the
    layer's gate and top-8 (`top8`), or at `moe_front.covers` rows the fused
    front (`moe_front`); the NVFP4 input as the boundary wrote it, else the
    experts' own prepare; route + GEMM1 + GEMM2, and the stock shared expert on
    a side stream. The routes stay unfinalized for a fused boundary
    (`MoEOutput`), else `finalize_routes` finalizes them."""

    def __init__(self, moe, experts: LowLatencyNvfp4Experts, impl, fused, bias, scale):
        self.moe, self.experts, self.impl, self.fused = moe, experts, impl, fused
        self.bias, self.scale = bias, scale
        # The experts' static input global scale, element 0 of which the
        # stock quantization (`scaled_fp4_quant`) reads; the boundary's NVFP4
        # norm reads the same element.
        self.input_scale = fused.quant_config.a1_gscale.flatten()[:1]
        self.addresses = self._addresses()
        # Gate, top-8 and record in one kernel (`moe_front`).
        self.front = moe_front.FRONT_ROWS[0] >= moe_front.MIN_ROWS and (
            moe_front.supported(moe.gate, bias)
        )
        if self.front:
            moe_front.warmup(experts.device_index)

    @staticmethod
    def covers(rows: int) -> bool:
        return 1 <= rows <= DISPATCH_ROWS[0]

    @staticmethod
    def build(moe) -> LowLatencyNvfp4Moe | None:
        from vllm.logger import init_logger
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
        from vllm.model_executor.layers.fused_moe.experts.trtllm_nvfp4_moe import (
            TrtLlmNvFp4ExpertsMonolithic,
        )

        logger = init_logger(__name__)
        runner = moe.experts
        routed = runner.routed_experts
        impl = getattr(getattr(routed.quant_method, "moe_kernel", None), "impl", None)
        fused = getattr(impl, "fused_experts", None)

        def no(why: str) -> LowLatencyNvfp4Moe | None:
            logger.info_once("GLM Loop low-latency NVFP4 MoE: not used: %s", why)
            return None

        if not isinstance(fused, TrtLlmNvFp4ExpertsMonolithic):
            return no(f"routed experts are {type(fused).__name__}")
        qc = fused.quant_config
        assert qc is not None
        bias = routed.e_score_correction_bias
        if (
            moe.shared_experts is None
            or moe.is_sequence_parallel
            or runner.gate is None
            or routed.global_num_experts != EXPERTS
            or fused.local_num_experts != EXPERTS
            or routed.expert_map is not None
            or fused.topk != TOP_K
            or fused.intermediate_size_per_partition != INTER
            or routed.activation != MoEActivation.SILU
            or fused.routing_method_type != RoutingMethodType.DeepSeekV3
            or (routed.num_expert_group or 1) != 1
            or not routed.renormalize
            or fused.gemm1_alpha is not None
            or fused.gemm1_beta is not None
            or fused.gemm1_clamp_limit is not None
            or fused.expects_unquantized_inputs
            or routed.apply_router_weight_on_input
            or runner.routed_scaling_factor != 1.0
            or bias is None
            or bias.dtype != torch.float32
            or qc.g1_alphas is None
            or qc.g2_alphas is None
            or getattr(fused, "g1_scale_c", None) is None
            or qc.a1_gscale is None
            or qc.a1_gscale.dtype != torch.float32
            or qc.is_scale_swizzled
        ):
            return no(
                "needs TP8 GLM shapes (256 experts x inter 256, top-8 DeepSeekV3, SiLU)"
            )
        u8 = torch.uint8
        w13 = routed.w13_weight.data.view(u8)
        w2 = routed.w2_weight.data.view(u8)
        assert qc.w1_scale is not None and qc.w2_scale is not None
        s13 = qc.w1_scale.data.view(u8)
        s2 = qc.w2_scale.data.view(u8)
        if (
            tuple(w13.shape) != (EXPERTS, 2 * INTER, HIDDEN // 2)
            or tuple(w2.shape) != (EXPERTS, HIDDEN, INTER // 2)
            or s13.numel() != EXPERTS * 2 * INTER * HIDDEN // SF_VEC
            or s2.numel() != EXPERTS * HIDDEN * INTER // SF_VEC
            or not all(t.is_contiguous() for t in (w13, w2, s13, s2))
        ):
            return no("expert tensors are not TRTLLM-Gen's NVFP4 layout")
        experts = LowLatencyNvfp4Experts(
            w13, s13, w2, s2, qc.g1_alphas, fused.g1_scale_c, qc.g2_alphas
        )
        logger.info_once(
            "GLM Loop low-latency NVFP4 MoE: fused persistent GEMMs up to %d rows",
            DISPATCH_ROWS[0],
        )
        return LowLatencyNvfp4Moe(
            moe, experts, impl, fused, bias, float(routed.routed_scaling_factor)
        )

    def _addresses(self) -> tuple[int, ...]:
        """The layer's current tensors this plan (and the boundary's NVFP4
        input quantization, `input_scale`) reads in place."""
        qc = self.fused.quant_config
        routed = self.moe.experts.routed_experts
        return tuple(
            t.data_ptr()
            for t in (
                routed.w13_weight,
                qc.w1_scale,
                routed.w2_weight,
                qc.w2_scale,
                routed.e_score_correction_bias,
                qc.a1_gscale,
            )
        )

    def process_weights_after_loading(self) -> None:
        """After a weight update: the expert tensors, their block scales, the
        bias and the input scale must not have moved (graphs read them in
        place); the per-expert scales are refilled in place."""
        if self._addresses() != self.addresses:
            raise RuntimeError(
                "GLM Loop low-latency NVFP4 MoE: the expert weights, their scales, "
                "the routing bias or the input scale moved; captured graphs would "
                "read the old storage"
            )
        qc = self.fused.quant_config
        for mine, source in (
            (self.experts.g1_alpha, qc.g1_alphas),
            (self.experts.g1_scale_c, self.fused.g1_scale_c),
            (self.experts.g2_alpha, qc.g2_alphas),
        ):
            if mine.data_ptr() != source.data_ptr():
                mine.copy_(source.float())

    def __call__(self, x: torch.Tensor, boundary, quantized=None):
        """The layer's MoE output of BF16 `x`: unfinalized for `boundary` if it
        takes `x`'s rows, else finalized. `quantized`: `x`'s NVFP4 codes and
        scales as the boundary that produced `x` wrote them (bitwise the stock
        quantization's), else the experts' own quantization runs."""
        from vllm.model_executor.layers.fused_moe.moe_output import (
            MoEOutput,
            UnfinalizedMoEOutput,
        )
        from vllm.models.glm_loop.common.ops.kernels import (
            _side_stream,
            finalize_routes,
        )

        moe = self.moe
        rows = x.shape[0]
        main = torch.cuda.current_stream()
        side = _side_stream(x.device)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            shared = moe.shared_experts(x)
            shared = shared[0] if isinstance(shared, tuple) else shared
        front = self.front and moe_front.covers(rows)
        routed = None
        logits = None
        if not front:
            logits, _ = moe.gate(x)
            logits = logits.float().contiguous()
            ids, weights = top8(logits, self.bias, self.scale)
        if quantized is not None:
            a1q, a1q_scale = quantized
        else:
            # The stock NVFP4 quantization of the routed input (it passes the
            # logits through).
            a1q, a1q_scale, _ = self.impl.prepare_finalize.prepare(
                x,
                router_logits=logits if logits is not None else x,
                quant_config=self.fused.quant_config,
                defer_input_quant=False,
            )
        if front:
            # Right before the GEMMs, their PDL primary.
            ids, weights, routed = moe_front.front(
                moe.gate.weight, x, self.bias, self.scale
            )
        out, permuted = self.experts(
            a1q.view(torch.uint8),
            a1q_scale.view(torch.uint8).reshape(rows, HIDDEN // SF_VEC),
            ids,
            routed,
        )
        main.wait_stream(side)
        shared.record_stream(main)
        routed = UnfinalizedMoEOutput(
            gemm2_permuted=out,
            expert_weights=weights,
            expanded_idx_to_permuted_idx=permuted,
        )
        if boundary is not None and boundary.supports(rows):
            return MoEOutput(routed=routed, shared_output=shared)
        # TRTLLM-Gen finalizes in its small-batch order below this many tokens.
        stock_order = -(-HIDDEN // 256) * rows < 1184
        return finalize_routes(out, permuted, weights, shared, stock_order=stock_order)
