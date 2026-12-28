# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.4's MXFP8 routed experts at 9-128 rows in one persistent kernel
(`Mxfp8MoeGemms`): `Nvfp4MoeGemms` (`ll_moe_nvfp4.py`) in MXFP8 x MXFP8.

The MXFP8 MoE layers (the "Mix" checkpoints' `mix.fp8_expert_layers` and the
MTP layer) are served on TRTLLM-Gen's MXFP8 backend: `w13` [E, 512, 6144] E4M3
with its gated rows interleaved and shuffled for 128-row epilogue tiles, scales
[E, 512, 192] UE8M0 in the 128x4 layout; `w2` [E, 6144, 256], scales [E, 6144,
8]. Today `MegaMx` runs them at 1-32 rows and TRTLLM-Gen's MoE above. Here one
weight pipeline per SM streams w13 and then w2 under `Nvfp4MoeGemms`'s dynamic
schedule (work counter in record word 2, GEMM1 -> GEMM2 handoff by DSv4.1's
per-tile ready words, `SIDE_SMS` left to the shared expert), with:

* `tcgen05` `mxf8f6f4` block-scaled MMAs (E4M3 x E4M3, UE8M0 scales per 32);
* GEMM1 gathers each token tile's rows of the MXFP8 input (6,144 bytes and 48
  scale words a row; DSv4.1's GEMM1 gather) and quantizes `h = SwiGLU(FC1)`
  per 32 values to E4M3 with a UE8M0 scale; a block spans two epilogue warps,
  which exchange their halves' amax in shared memory;
* GEMM2's epilogue rounds the rows to BF16 (nearest even), no per-expert scale.

Numerics: the unfinalized rows are bitwise those of the MoE that runs today at
the same row count. Above `SPLIT_ROWS` (TRTLLM-Gen's MoE) the MMAs multiply the
served codes and scales in ascending K, the order of TRTLLM-Gen's MXFP8 tactics,
and GEMM1's epilogue is TRTLLM-Gen's FC1 epilogue instruction for instruction
(DSv4.1's GEMM1: `up * (gate * rcp(1 + ex2(-gate log2 e)))` with the
approximate `ex2` and `rcp`, scale `amax * (1 / 448)` rounded up to a power of
two). Up to `SPLIT_ROWS` (`MegaMx`, `split`) a GEMM1 item accumulates its two K
halves in two accumulators that the epilogue adds, and the epilogue is
`MegaMx`'s (`gate / (1 + exp(-gate)) * up`, `mx_exponent` of the amax). The two
rules differ in about one row in a thousand. The routes and weights are
`top8`'s, bitwise both MoEs'.

With `glm_loop_moe_ll_nvfp4` (the low-latency routed-expert family, a decode
option on by default: `config.decode_opt`), from `MIN_ROWS` rows (below,
`MegaMx` is faster) up to `glm_loop_max_rows["moe_ll_mxfp8"]` (at most
`MAX_ROWS`).
"""

from __future__ import annotations

from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.blackwell_helpers as sm100_utils
import cutlass.utils.blockscaled_layout as blockscaled_utils
import torch
from cutlass import Float32, Int32, Int64, Uint8, Uint16, Uint32
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.runtime import make_fake_stream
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
    abs_max_x2,
    clamped_swiglu_x2,
    cp_async_4,
    cp_async_16,
    publish_stage,
    quantize_e4m3x2,
    red_add_release,
    scale_bits_x2,
    tile_scale_bytes,
    ue8m0_code,
    unshuffled_row,
    wait_ready,
)

from ..ops.cutedsl.primitives import bits_float, float_bits, mx_exponent, mx_rescale
from .ll_moe_nvfp4 import (
    RING,
    SIDE_SMS,
    WIDTHS,
    _fake,
    _ptr,
    _route,
    _sms,
    st_global_v2_b32,
    take_work,
    top8,
    width,
)

HIDDEN, INTER, EXPERTS, TOP_K = 6144, 256, 256, 8
SF_VEC = 32
MAX_ROWS = 128
# Kernel geometry swept on GB300 at GLM-5.4's TP8 shapes: a pipeline stage is
# 128 weight rows x `CTA_K` of either GEMM (32 KB of E4M3, 1 KB of scales).
CTA_K, STAGES, ACC_STAGES, GATHER_LAG, CHUNK = 256, 6, 4, 2, 4
# L2 policy of the streamed weights (TMA cache hints): evict-normal above
# `SPLIT_ROWS` (GB300, 8 layers a graph: 2-5 us faster a layer at 64-128 rows
# than evict-first), evict-first below (DSv4.1's; the same within noise there).
EVICT_NORMAL = 0x1000000000000000


# ---------------------------------------------------------------- epilogue math
@cute.jit
def swiglu(up: Float32, gate: Float32) -> Float32:
    """`MegaMx`'s SwiGLU, spelled as it spells it."""
    return gate / (Float32(1.0) + cute.math.exp(-gate)) * up


@cute.jit
def magnitude_bits(value: Float32) -> Uint32:
    return Uint32(float_bits(cute.arch.fmax(value, -value)))


@cute.jit
def max_bits(a: Uint32, b: Uint32) -> Uint32:
    return a if a > b else b


@dsl_user_op
def e4m3_pair(lo, hi, *, loc=None, ip=None) -> Uint16:
    """Two saturating E4M3 codes, `lo` in the low byte."""
    return Uint16(
        _asm(
            T.i16(),
            [Float32(v).ir_value(loc=loc, ip=ip) for v in (lo, hi)],
            "cvt.rn.satfinite.e4m3x2.f32 $0, $2, $1;",
            "=h,f,f",
            loc,
            ip,
        )
    )


# ---------------------------------------------------------------- GEMM1 + GEMM2
class Mxfp8MoeGemms(RoutedExpertGemm):
    """GEMM1 and GEMM2 of the MXFP8 routed experts in one persistent kernel
    with `Nvfp4MoeGemms`'s dynamic schedule.

    The work is GEMM1's items `w < n1` (tile-major, 4 per token tile), then
    GEMM2's chunks of `chunk` m tiles of one token tile. CTA `b` starts with
    work `b`; its scheduling warp (the A load warp) then takes `G + c` for
    every value `c` it reads off the record's counter (`record[2]`, zeroed
    with the record) and passes each work to the B load, MMA and epilogue
    warps through a shared-memory ring.

    GEMM2's B (H and HS of the chunk's token tile) is loaded with TMA once
    the tile's ready count shows GEMM1's four items of the tile stored; a
    chunk is taken only after every GEMM1 item was, and the B warp publishes
    its pending GEMM1 stages before it waits, so no wait depends on a stalled
    CTA. With `split`, a GEMM1 item's MMAs fill two accumulators (K halves),
    which the epilogue adds (module docstring)."""

    def __init__(
        self,
        num_ab_stage: int = STAGES,
        num_acc_stage: int = ACC_STAGES,
        gather_lag: int = GATHER_LAG,
        chunk: int = CHUNK,
        cta_k: int = CTA_K,
        split: bool = False,
        trt_epilogue: bool | None = None,
    ):
        super().__init__(2 * INTER, 2 * INTER // 128, HIDDEN, cta_k, num_ab_stage)
        assert cta_k % 128 == 0 and INTER % cta_k == 0
        assert gather_lag < num_ab_stage
        assert (HIDDEN // 128) % chunk == 0
        self.num_acc_stage = num_acc_stage
        self.sf_vec_size = SF_VEC
        self.padded = INTER
        self.gather_lag = gather_lag
        self.chunk = chunk
        self.chunks = HIDDEN // 128 // chunk  # GEMM2 chunks per token tile
        self.k2_tiles = INTER // cta_k  # GEMM2's K tiles of one m tile
        self.split = split
        self.evict = EVICT_FIRST if split else EVICT_NORMAL
        # GEMM1's epilogue: TRTLLM-Gen's (in its K order), else `MegaMx`'s.
        self.trt_epilogue = not split if trt_epilogue is None else trt_epilogue
        self.halves = 2 if split else 1
        assert self.k_tiles % self.halves == 0 and num_acc_stage >= 2 * self.halves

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
        rows: Int32,
        experts: Int32,
        cta_words: Int32,
        h_rows: Int32,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        """w13 (512, hidden, experts) and w2 (hidden, inter, experts) E4M3,
        K-major, with their 128x4 UE8M0 scales; x as E4M3 bytes `xb` (rows,
        hidden) and linear scale words `xs`; H (`h_rows`, inter) E4M3
        (`h_ptr` for GEMM2's TMA, `hb_ptr` as code pairs) and HS in the
        per-tile layout (`hs_ptr`, `hsb_ptr` its bytes); C (`h_rows`, hidden)
        BF16."""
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
        words = HIDDEN // 128
        xb = cute.make_tensor(xb_ptr, cute.make_layout(rows * HIDDEN))
        xs = cute.make_tensor(
            xs_ptr, cute.make_layout((rows, words), stride=(words, 1))
        )
        hb = cute.make_tensor(hb_ptr, cute.make_layout(h_rows * (INTER // 2)))
        hsb = cute.make_tensor(
            hsb_ptr,
            cute.make_layout((h_rows + TILE - 1) // TILE * tile_scale_bytes(INTER)),
        )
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
            (hb, hsb, c),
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
            # The epilogue warps' block amax halves, double-buffered by item.
            epi_exchange: cute.struct.MemRange[cutlass.Float32, 2 * 4 * TILE]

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
        # or a fused front). The first work's expert, if it is a GEMM1 item,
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
                cute.make_tensor(
                    storage.epi_exchange.data_ptr(), cute.make_layout(2 * 4 * TILE)
                ),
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
        policy = Int64(self.evict)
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
                    for k_tile in cutlass.range_constexpr(self.k2_tiles):
                        cute.arch.mbarrier_wait(ab_empty_bar + state.index, state.phase)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                ab_full_bar + state.index, self.tma_bytes_a
                            )
                        cute.copy(
                            tma_atom_a2,
                            tAgA2[(None, m0 + j, k_tile, expert)],
                            tAsA[(None, state.index)],
                            tma_bar_ptr=ab_full_bar + state.index,
                            cache_policy=policy,
                        )
                        cute.copy(
                            tma_atom_sfa2,
                            tAgSFA2[(None, m0 + j, k_tile, expert)],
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
        """GEMM1 items: B gathered from x (DSv4.1's GEMM1 gather). Per stage,
        the lanes copy the 16-byte chunks of the tile's rows (`cta_k` bytes
        each) with `cp.async` to their addresses under the 128-byte swizzle
        TMA and the MMA apply, and each row's scale words (one per 128
        columns) into B's scale atom; rows past the tile's limit are skipped
        (their columns are never stored). A stage is published `gather_lag`
        stages after its copies are issued. GEMM2 chunks: H and HS of the
        token tile with TMA once its ready count reaches GEMM1's m tiles; the
        pending GEMM1 stages are published first."""
        xb, xs = b_side
        lane = cute.arch.lane_idx()
        S = self.num_ab_stage
        lag = self.gather_lag
        row_bytes = self.cta_k
        chunks = row_bytes // 16  # 16-byte chunks of a stage row
        atoms = self.cta_k // 128  # scale words of a stage row
        b_stage_bytes = TILE * row_bytes
        sf_stage_bytes = 512 * atoms
        b_base = sB.iterator.toint()
        sf_base = sSFB.iterator.toint()
        per_lane = TILE * chunks // 32
        sf_per_lane = (TILE * atoms + 31) // 32
        token = cute.make_rmem_tensor((per_lane,), Int32)
        sf_token = cute.make_rmem_tensor((sf_per_lane,), Int32)
        k_bytes = self.k
        k_words = self.k // 128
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
                    for k_tile in cutlass.range_constexpr(self.k2_tiles):
                        cute.arch.mbarrier_wait(ab_empty_bar + state.index, state.phase)
                        with cute.arch.elect_one():
                            cute.arch.mbarrier_arrive_and_expect_tx(
                                ab_full_bar + state.index, self.tma_bytes_b
                            )
                        cute.copy(
                            tma_atom_b,
                            tBgB[(None, n_tile, k_tile, 0)],
                            tBsB[(None, state.index)],
                            tma_bar_ptr=ab_full_bar + state.index,
                        )
                        cute.copy(
                            tma_atom_sfb,
                            tBgSFB[(None, n_tile, k_tile, 0)],
                            tBsSFB[(None, state.index)],
                            tma_bar_ptr=ab_full_bar + state.index,
                        )
                        state.advance()
            w_next = self.read_work(ring, taken.index, taken.phase)
            taken.advance()
            if w < n1:
                # The next work's token rows load while this item's last
                # stages are published, before any wait of the next work.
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
        chunks = self.cta_k // 16
        atoms = self.cta_k // 128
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
        """DSv4.1's MMA warp: a GEMM1 item is one accumulator over its K tiles
        (two, one per K half, with `split`), a GEMM2 chunk `chunk`
        accumulators of `k2_tiles` K tiles."""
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
            k_tiles = Int32(self.k2_tiles)
            if w < n1:
                items = Int32(self.halves)
                k_tiles = Int32(self.k_tiles // self.halves)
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
        exchange: cute.Tensor,
    ):
        """GEMM1 items: (with `split`, the K halves' accumulators added)
        `store1`, then the tile's ready count (DSv4.1's GEMM1). GEMM2
        chunks: `store2` per m tile."""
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
        tDrHalf = cute.make_rmem_tensor(
            tDcC_all[(None, None, None, 0, 0, 0)].shape, self.acc_dtype
        )
        state = make_pipeline_state(PipelineUserType.Consumer, self.num_acc_stage)
        taken = make_pipeline_state(PipelineUserType.Consumer, RING)
        parity = Int32(0)  # this CTA's GEMM1 items so far, mod 2 (`exchange`)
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
                if cutlass.const_expr(self.split):
                    # The second K half's accumulator, added to the first's.
                    acc_pipeline.consumer_wait(state)
                    cute.copy(
                        tiled_copy_t2r,
                        tDtAcc_base[(None, None, None, state.index)],
                        tDrHalf,
                    )
                    cute.arch.fence_view_async_tmem_load()
                    acc_pipeline.consumer_release(state)
                    state.advance()
                    for j in cutlass.range_constexpr(cute.size(tDrAcc)):
                        tDrAcc[j] = tDrAcc[j] + tDrHalf[j]
                self.store1(
                    tDrAcc, epi, mRoute, cta_words, n_tile, m_tile, parity, exchange
                )
                parity = parity ^ 1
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
                    )
            w = self.read_work(ring, taken.index, taken.phase)
            taken.advance()
        cute.arch.mbarrier_arrive(tmem_bar)
        cute.arch.mbarrier_wait(tmem_bar, 1)

    @cute.jit
    def store1(self, tDrAcc, epi, mRoute, cta_words, n_tile, m_tile, parity, exchange):
        """GEMM1's epilogue: H and HS of the item (module docstring). The
        thread holds, for tile rows `t, t + 1` (`t` = 2 x lane % 4), the up and
        gate rows of H columns `p` (registers 0-3) and `p + 1` (4-7), `p` =
        64 x m_tile + 16 x warp + 2 x lane / 4; a 32-column block spans warps
        2j, 2j + 1, which exchange their halves' amax through `exchange`
        (double-buffered by `parity`). HS is in the per-tile layout GEMM2's B
        scales use."""
        mH, mHS, _ = epi
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx()) - self.epilogue_warp
        lane = cute.arch.lane_idx()
        token = (lane % 4) * 2
        pair = warp * 16 + (lane // 4) * 2
        row0 = n_tile * TILE
        valid = mRoute[4 + cta_words + n_tile] - row0
        acc = cute.make_rmem_tensor((8,), Float32)
        for j in cutlass.range_constexpr(8):
            acc[j] = tDrAcc[j]
        # Rows past the tile's limit hold stale columns: keep them off the
        # SFU and divide slow paths (never stored).
        if token >= valid:
            for j in cutlass.range_constexpr(0, 8, 2):
                acc[j] = Float32(0.0)
        if token + 1 >= valid:
            for j in cutlass.range_constexpr(1, 8, 2):
                acc[j] = Float32(0.0)
        base = parity * (4 * TILE)
        partner = base + (warp ^ 1) * TILE + token
        h_row = self.padded // 2
        column = (m_tile * 64 + pair) // 2
        code_a = Uint32(0)
        code_b = Uint32(0)
        if cutlass.const_expr(self.trt_epilogue):
            # TRTLLM-Gen's FC1 epilogue, instruction for instruction (DSv4.1's
            # GEMM1, whose clamp is the identity at an infinite limit).
            inf = bits_float(Uint32(0x7F800000))
            lo_a, lo_b = clamped_swiglu_x2(acc[0], acc[1], acc[2], acc[3], inf, -inf)
            hi_a, hi_b = clamped_swiglu_x2(acc[4], acc[5], acc[6], acc[7], inf, -inf)
            amax_a = abs_max_x2(lo_a, hi_a)
            amax_b = abs_max_x2(lo_b, hi_b)
            for shift in cutlass.range_constexpr(4, 1, -1):
                amax_a = cute.arch.fmax(
                    amax_a, cute.arch.shuffle_sync_bfly(amax_a, 1 << shift), ftz=True
                )
                amax_b = cute.arch.fmax(
                    amax_b, cute.arch.shuffle_sync_bfly(amax_b, 1 << shift), ftz=True
                )
            if lane < 4:
                exchange[base + warp * TILE + token] = amax_a
                exchange[base + warp * TILE + token + 1] = amax_b
            cute.arch.barrier(barrier_id=1, number_of_threads=128)
            bits_a, bits_b = scale_bits_x2(
                amax_a, exchange[partner], amax_b, exchange[partner + 1]
            )
            code_a, inverse_a = ue8m0_code(bits_a)
            code_b, inverse_b = ue8m0_code(bits_b)
            if token < valid:
                mH[(row0 + token) * h_row + column] = quantize_e4m3x2(
                    lo_a, hi_a, inverse_a
                )
            if token + 1 < valid:
                mH[(row0 + token + 1) * h_row + column] = quantize_e4m3x2(
                    lo_b, hi_b, inverse_b
                )
        else:
            # `MegaMx`'s.
            lo_a = swiglu(acc[0], acc[2])
            lo_b = swiglu(acc[1], acc[3])
            hi_a = swiglu(acc[4], acc[6])
            hi_b = swiglu(acc[5], acc[7])
            mag_a = max_bits(magnitude_bits(lo_a), magnitude_bits(hi_a))
            mag_b = max_bits(magnitude_bits(lo_b), magnitude_bits(hi_b))
            for shift in cutlass.range_constexpr(4, 1, -1):
                mag_a = max_bits(
                    mag_a,
                    Uint32(cute.arch.shuffle_sync_bfly(mag_a, offset=1 << shift)),
                )
                mag_b = max_bits(
                    mag_b,
                    Uint32(cute.arch.shuffle_sync_bfly(mag_b, offset=1 << shift)),
                )
            if lane < 4:
                exchange[base + warp * TILE + token] = bits_float(mag_a)
                exchange[base + warp * TILE + token + 1] = bits_float(mag_b)
            cute.arch.barrier(barrier_id=1, number_of_threads=128)
            mag_a = max_bits(mag_a, Uint32(float_bits(exchange[partner])))
            mag_b = max_bits(mag_b, Uint32(float_bits(exchange[partner + 1])))
            code_a = Uint32(mx_exponent(bits_float(mag_a)))
            code_b = Uint32(mx_exponent(bits_float(mag_b)))
            rescale_a = mx_rescale(Int32(code_a))
            rescale_b = mx_rescale(Int32(code_b))
            if token < valid:
                mH[(row0 + token) * h_row + column] = e4m3_pair(
                    lo_a * rescale_a, hi_a * rescale_a
                )
            if token + 1 < valid:
                mH[(row0 + token + 1) * h_row + column] = e4m3_pair(
                    lo_b * rescale_b, hi_b * rescale_b
                )
        if warp % 2 == 0 and lane < TILE:
            tile_bytes = tile_scale_bytes(self.padded)
            block = m_tile * 2 + warp // 2
            row = token
            code = code_a
            if lane >= 4:
                row = token + 1
                code = code_b
            if row < valid:
                mHS[n_tile * tile_bytes + (block // 4) * 512 + row * 16 + block % 4] = (
                    Uint8(code)
                )

    @cute.jit
    def store2(self, tDrAcc, tDcC, epi, row_limit):
        """GEMM2's epilogue: the tile's rows below its limit rounded to BF16
        (nearest even), at their unshuffled hidden index. Register `2 j + c`
        holds shuffled row `s + 8 j` of token column `c`, which is hidden index
        `4 s + j` unshuffled, so a column's four values are one 8-byte
        store."""
        _, _, mC = epi
        tDrC = cute.make_rmem_tensor(tDrAcc.shape, cutlass.BFloat16)
        tDrC.store(tDrAcc.load().to(cutlass.BFloat16))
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
# (stages, acc stages, gather lag, chunk, cta_k) of the kernel.
CONFIG = (STAGES, ACC_STAGES, GATHER_LAG, CHUNK, CTA_K)


@cache
def _gemms(
    device_index: int,
    config: tuple[int, int, int, int, int] = CONFIG,
    split: bool = False,
):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            Mxfp8MoeGemms(*config, split=split),
            _fake(cutlass.Float8E4M3FN, 32),
            _fake(cutlass.Float8E8M0FNU, 16),
            _fake(cutlass.Float8E4M3FN, 32),
            _fake(cutlass.Float8E8M0FNU, 16),
            _fake(cutlass.Uint8, 16),
            _fake(cutlass.Uint32, 16),
            _fake(cutlass.Float8E4M3FN, 16),
            _fake(cutlass.Uint16, 16),
            _fake(cutlass.Float8E8M0FNU, 16),
            _fake(cutlass.Uint8, 16),
            _fake(cutlass.BFloat16, 16),
            _fake(cutlass.Int32, 16),
            Int32(1),
            Int32(EXPERTS),
            Int32(4),
            Int32(TILE),
            Int32(1),
            make_fake_stream(),
        )


class LowLatencyMxfp8Experts:
    """Route kernel and the fused GEMMs bound to one layer's TRTLLM-Gen MXFP8
    expert tensors; `__call__` returns TRTLLM-Gen's `do_finalize=False` form
    (permuted unweighted rows, permute map)."""

    def __init__(self, w13, w13_scale, w2, w2_scale, config: tuple = CONFIG):
        """`w13` [E, 512, 6144] / `w2` [E, 6144, 256] E4M3 and their UE8M0
        scales (any 1-byte dtype), as vLLM leaves them for TRTLLM-Gen."""
        self.w13, self.w13_scale, self.w2, self.w2_scale = w13, w13_scale, w2, w2_scale
        self.config = tuple(config)
        index = w13.device.index
        self.device_index = (
            torch.accelerator.current_device_index() if index is None else index
        )
        for built in WIDTHS:
            _route(self.device_index, built)
        for split in (False, True):
            _gemms(self.device_index, self.config, split)

    def route(self, topk_ids: torch.Tensor):
        """The route kernel on `topk_ids` int32 [rows, 8]: (permuted, record)."""
        rows = topk_ids.shape[0]
        device = topk_ids.device
        ids = topk_ids.to(torch.int32).contiguous()
        ctas = host.max_ctas(rows, TOP_K, EXPERTS)
        permuted = torch.empty((rows, TOP_K), dtype=torch.int32, device=device)
        record = torch.empty(host.route_words(ctas), dtype=torch.int32, device=device)
        _route(self.device_index, width(rows))(
            _ptr(cutlass.Int32, ids, 4),
            _ptr(cutlass.Int32, permuted, 4),
            _ptr(cutlass.Int32, record, 4),
            Int32(rows),
            Int32(TOP_K),
            Int32(EXPERTS),
            current_cu_stream(),
        )
        return permuted, record

    def __call__(
        self,
        x: torch.Tensor,
        x_scale: torch.Tensor,
        topk_ids: torch.Tensor | None,
        routed: tuple[torch.Tensor, torch.Tensor] | None = None,
        split: bool = False,
    ):
        """`x` [rows, 6144] E4M3 codes (uint8 or FP8), `x_scale` [rows, 192]
        UE8M0 bytes (linear), `topk_ids` int32 [rows, 8]; `routed`: the
        permutation and routing record a fused front built, else the route
        kernel builds them from `topk_ids`. `split`: `MegaMx`'s K-half
        accumulation (module docstring). Returns (rows [8 x tiles, 6144] BF16
        in permuted order, permuted [rows, 8] int32)."""
        rows = x.shape[0]
        device = x.device
        ctas = host.max_ctas(rows, TOP_K, EXPERTS)
        cw = host.cta_words(ctas)
        permuted, record = routed if routed is not None else self.route(topk_ids)
        h_rows = TILE * ctas
        h = torch.empty((h_rows, INTER), dtype=torch.uint8, device=device)
        hs = torch.empty(
            ctas * tile_scale_bytes(INTER), dtype=torch.uint8, device=device
        )
        out = torch.empty((h_rows, HIDDEN), dtype=torch.bfloat16, device=device)
        _gemms(self.device_index, self.config, split)(
            _ptr(cutlass.Float8E4M3FN, self.w13, 32),
            _ptr(cutlass.Float8E8M0FNU, self.w13_scale, 16),
            _ptr(cutlass.Float8E4M3FN, self.w2, 32),
            _ptr(cutlass.Float8E8M0FNU, self.w2_scale, 16),
            _ptr(cutlass.Uint8, x, 16),
            _ptr(cutlass.Uint32, x_scale, 16),
            _ptr(cutlass.Float8E4M3FN, h, 16),
            _ptr(cutlass.Uint16, h, 16),
            _ptr(cutlass.Float8E8M0FNU, hs, 16),
            _ptr(cutlass.Uint8, hs, 16),
            _ptr(cutlass.BFloat16, out, 16),
            _ptr(cutlass.Int32, record, 16),
            Int32(rows),
            Int32(EXPERTS),
            Int32(cw),
            Int32(h_rows),
            Int32(_sms(self.device_index) - SIDE_SMS),
            current_cu_stream(),
        )
        return out, permuted


# ---------------------------------------------------------------- layer plan
# Rows the plan is dispatched at: from MIN_ROWS (below, `MegaMx` is faster) up
# to `config.max_rows("moe_ll_mxfp8")`, set by `enabled`.
MIN_ROWS = 9
DISPATCH_ROWS: list[int] = [MAX_ROWS]
# Whether the flag is on (set by `enabled` when the MoE layers are installed).
ENABLED: list[bool] = [False]
# Up to here the current MoE is `MegaMx` (`MegaMx.MAX_TOKENS`), whose K-half
# order GEMM1 keeps (`split`); above, TRTLLM-Gen's.
SPLIT_ROWS = 32


def enabled(vllm_config) -> bool:
    """`glm_loop_moe_ll_nvfp4` (the low-latency routed-expert family, a decode
    option on by default: `config.decode_opt`); also records the row cap."""
    from .config import decode_opt, max_rows

    DISPATCH_ROWS[0] = max_rows(vllm_config, "moe_ll_mxfp8", MAX_ROWS)
    on = bool(decode_opt(vllm_config, "glm_loop_moe_ll_nvfp4"))
    ENABLED[0] = ENABLED[0] or on
    return on


class LowLatencyMxfp8Moe:
    """The routed experts of one MXFP8 MoE layer (the experts `MegaMx` takes)
    on the fused GEMMs: `top8` of the FP32 router logits (or a fused front's
    routing), then route + `Mxfp8MoeGemms` on the MXFP8 input. Returns
    TRTLLM-Gen's `do_finalize=False` form, bitwise `MegaMx`'s rows up to
    `SPLIT_ROWS` rows and TRTLLM-Gen's above."""

    def __init__(self, w13, w13_scale, w2, w2_scale, bias, scale: float):
        u8 = torch.uint8
        self.experts = LowLatencyMxfp8Experts(
            w13, w13_scale.view(u8), w2, w2_scale.view(u8)
        )
        self.bias, self.scale = bias, float(scale)
        self.addresses = (w13.data_ptr(), w2.data_ptr())

    @staticmethod
    def supported(bias: torch.Tensor | None) -> bool:
        return (
            bias is not None
            and bias.dtype == torch.float32
            and bias.numel() == EXPERTS
            and bias.is_contiguous()
        )

    @staticmethod
    def covers(rows: int) -> bool:
        return MIN_ROWS <= rows <= DISPATCH_ROWS[0]

    def process_weights_after_loading(self) -> None:
        """The expert tensors must not have moved (graphs read them in place)."""
        if (self.experts.w13.data_ptr(), self.experts.w2.data_ptr()) != self.addresses:
            raise RuntimeError(
                "GLM Loop low-latency MXFP8 MoE: the expert weights moved; "
                "captured graphs would read the old storage"
            )

    def __call__(self, a1q, a1q_scale, logits=None, routed=None):
        """`a1q` [rows, 6144] MXFP8 codes, `a1q_scale` [rows, 192] UE8M0 bytes
        (linear); `logits` FP32 [rows, 256], or `routed` = (ids, weights,
        permuted, record) from a fused front. Returns (unweighted BF16 rows
        in permuted order, FP32 weights [rows, 8], permuted [rows, 8])."""
        rows = a1q.shape[0]
        if routed is None:
            assert logits is not None
            ids, weights = top8(logits.contiguous(), self.bias, self.scale)
            order = None
        else:
            ids, weights, permuted, record = routed
            order = (permuted, record)
        out, permuted = self.experts(
            a1q.view(torch.uint8), a1q_scale, ids, order, split=rows <= SPLIT_ROWS
        )
        return out, weights, permuted
