# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill `W_UV` with `o_proj`'s FP8 input quantization in the epilogue.

`out[t, h] = x[t, h] @ W_UV[h]` (`[tokens, heads, 512] @ [heads, 512, 256]`)
is rounded to BF16 and written as the per-128 UE8M0 FP8 codes and packed scale
words `per_token_group_quant_fp8_packed_for_deepgemm` makes of the flattened
`[tokens, heads * 256]` output. Bit-exact with `torch.bmm` plus that quant.

With a second bank, `x` is the LSE merge of two attention outputs (as
`merge_banks`), applied to the two accumulators: `wa * (a @ W) + wb * (b @ W)`
skips the merged latent's BF16 rounding, so it is at least as accurate.

A persistent 2-CTA tcgen05 GEMM per head, derived from CUTLASS's
`examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py`.
"""

from functools import cache
from typing import cast

import cutlass
import cutlass.cute as cute
import cutlass.pipeline as pipeline
import cutlass.utils as utils
import torch
from cuda.bindings.driver import CUstream
from cutlass import BFloat16, Float8E4M3FN, Float32, Int32, Uint8, Uint32
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.pipeline import pipeline_init_arrive, pipeline_init_wait

from vllm.platforms import current_platform

RANK = 512
V_DIM = 256


def supported(x: torch.Tensor, w_uv: torch.Tensor) -> bool:
    """For `x` `[tokens, heads, RANK]` and contiguous `w_uv`
    `[heads, RANK, V_DIM]`, both BF16."""
    return (
        current_platform.is_device_capability_family(100)
        and x.dtype == w_uv.dtype == torch.bfloat16
        and x.dim() == 3
        and x.shape[-1] == RANK
        and x.stride(-1) == 1
        and x.stride(0) % 8 == 0
        and x.stride(1) % 8 == 0
        and x.data_ptr() % 16 == 0
        and w_uv.shape == (x.shape[1], RANK, V_DIM)
        and w_uv.is_contiguous()
    )


def uv_quant(
    x: torch.Tensor,
    w_uv: torch.Tensor,
    b: torch.Tensor | None = None,
    x_lse: torch.Tensor | None = None,
    b_lse: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP8 codes `[tokens, heads * V_DIM]` and DeepGEMM-packed UE8M0 words
    `[tokens, heads * V_DIM // 512]` (stride `(1, tokens aligned to 4)`) of
    `x @ W_UV`, or with `b` of the LSE merge of banks `x` and `b`
    (`x_lse`/`b_lse` `[tokens, heads]` FP32)."""
    tokens, heads, _ = x.shape
    codes = torch.empty(
        (tokens, heads * V_DIM), dtype=torch.float8_e4m3fn, device=x.device
    )
    mn = (tokens + 3) // 4 * 4
    words = torch.empty((heads * V_DIM // 512) * mn, dtype=torch.int32, device=x.device)
    if tokens:
        merge = b is not None
        _compile(heads, merge)(
            x,
            b,
            x_lse,
            b_lse,
            w_uv,
            codes.view(tokens, heads, V_DIM),
            words.view(torch.uint8),
            Int32(mn),
        )
    return codes, words.as_strided((tokens, heads * V_DIM // 512), (1, mn))


def _fake(dtype, shape, divisibility):
    stride = tuple(
        1 if i == len(shape) - 1 else cute.sym_int64(divisibility=divisibility)
        for i in range(len(shape))
    )
    return cute.runtime.make_fake_tensor(
        dtype, shape, stride, assumed_align=divisibility * dtype.width // 8
    )


@cache
def _compile(heads: int, merge: bool):
    tokens = cute.sym_int()
    x = _fake(BFloat16, (tokens, heads, RANK), 8)
    b = _fake(BFloat16, (tokens, heads, RANK), 8) if merge else None
    x_lse = b_lse = None
    if merge:
        x_lse, b_lse = (
            cute.runtime.make_fake_tensor(
                Float32,
                (tokens, heads),
                (cute.sym_int64(), cute.sym_int64()),
                assumed_align=4,
            )
            for _ in range(2)
        )
    w = cute.runtime.make_fake_tensor(
        BFloat16, (heads, RANK, V_DIM), (RANK * V_DIM, V_DIM, 1), assumed_align=16
    )
    codes = _fake(Float8E4M3FN, (tokens, heads, V_DIM), 16)
    words = cute.runtime.make_fake_tensor(
        Uint8, (cute.sym_int(),), (1,), assumed_align=16
    )
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    max_clusters = utils.HardwareInfo().get_max_active_clusters(2)
    return cute.compile(
        _UVQuantGemm(2 if merge else 1, max_clusters),
        x,
        b,
        x_lse,
        b_lse,
        w,
        codes,
        words,
        Int32(4),
        stream,
        options="--enable-tvm-ffi",
    )


def _select(t: cute.Tensor, modes) -> cute.Tensor:
    return cute.make_tensor(t.iterator, cute.select(t.layout, mode=modes))


class _UVQuantGemm:
    """2-CTA `(256, 256)` MMA tiles over (tokens, V_DIM, heads), K = RANK.

    One TMA warp, one MMA warp and four epilogue warps; each epilogue thread
    owns one token row of a 128-column quant group (a TMEM lane).
    """

    def __init__(self, num_src: int, max_active_clusters: int):
        self.num_src = num_src
        self.max_active_clusters = max_active_clusters
        self.cta_group = tcgen05.CtaGroup.TWO
        self.cluster_shape_mn = (2, 1)
        self.mma_tiler = (256, V_DIM, 1)
        self.acc_dtype = Float32
        self.epilog_warp_id = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.tma_warp_id = 5
        self.threads_per_cta = 32 * 6
        self.epilog_sync_bar_id = 1
        self.tmem_alloc_sync_bar_id = 2
        self.smem_capacity = utils.get_smem_capacity_in_bytes("sm_100")

    def _setup(self, tiled_mma: cute.TiledMma) -> None:
        k_inst = cute.size(tiled_mma.shape_mnk, mode=[2])
        self.mma_tiler = (self.mma_tiler[0], self.mma_tiler[1], k_inst * 4)
        self.cta_tile = (
            self.mma_tiler[0] // cute.size(tiled_mma.thr_id.shape),
            self.mma_tiler[1],
            self.mma_tiler[2],
        )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((*self.cluster_shape_mn, 1)), (tiled_mma.thr_id.shape,)
        )
        # One quant group per epilogue subtile.
        self.epi_tile = (self.cta_tile[0], 128)
        a_one = utils.sm100.make_smem_layout_a(tiled_mma, self.mma_tiler, BFloat16, 1)
        b_one = utils.sm100.make_smem_layout_b(tiled_mma, self.mma_tiler, BFloat16, 1)
        stage_bytes = cute.size_in_bytes(
            BFloat16, a_one
        ) * self.num_src + cute.size_in_bytes(BFloat16, b_one)
        self.num_c_stage = 2
        c_bytes = self.num_c_stage * cute.size_in_bytes(
            Float8E4M3FN,
            utils.sm100.make_smem_layout_epi(
                Float8E4M3FN, self.c_layout, self.epi_tile, 1
            ),
        )
        self.num_ab_stage = (self.smem_capacity - 1024 - c_bytes) // stage_bytes
        # Two sources fill the 512 TMEM columns with one stage.
        self.num_acc_stage = 2 // self.num_src
        self.a_smem_staged = utils.sm100.make_smem_layout_a(
            tiled_mma, self.mma_tiler, BFloat16, self.num_ab_stage
        )
        self.b_smem_staged = utils.sm100.make_smem_layout_b(
            tiled_mma, self.mma_tiler, BFloat16, self.num_ab_stage
        )
        self.c_smem_staged = utils.sm100.make_smem_layout_epi(
            Float8E4M3FN, self.c_layout, self.epi_tile, self.num_c_stage
        )
        acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
        self.num_tmem_cols = utils.get_num_tmem_alloc_cols(
            tiled_mma.make_fragment_C(
                cute.append(acc_shape, self.num_acc_stage * self.num_src)
            )
        )

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        b: cute.Tensor | None,
        x_lse: cute.Tensor | None,
        b_lse: cute.Tensor | None,
        w: cute.Tensor,
        codes: cute.Tensor,
        words: cute.Tensor,
        words_mn: Int32,
        stream: CUstream,
    ):
        # (tokens, heads, k) -> (M, K, L); (heads, k, n) -> (N, K, L);
        # (tokens, heads, n) -> (M, N, L).
        a = _select(x, [0, 2, 1])
        a2 = _select(b, [0, 2, 1]) if cutlass.const_expr(self.num_src == 2) else a
        bw = _select(w, [2, 1, 0])
        c = _select(codes, [0, 2, 1])
        self.c_layout = utils.LayoutEnum.from_tensor(c)
        tiled_mma = utils.sm100.make_trivial_tiled_mma(
            BFloat16,
            utils.LayoutEnum.from_tensor(a).mma_major_mode(),
            utils.LayoutEnum.from_tensor(bw).mma_major_mode(),
            self.acc_dtype,
            self.cta_group,
            self.mma_tiler[:2],
        )
        self._setup(tiled_mma)
        atom_thr_size = cute.size(tiled_mma.thr_id.shape)

        a_op = utils.sm100.cluster_shape_to_tma_atom_A(
            self.cluster_shape_mn, tiled_mma.thr_id
        )
        a_smem = cute.slice_(self.a_smem_staged, (None, None, None, 0))
        tma_a, tma_ta = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, a, a_smem, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )
        tma_a2, tma_ta2 = cute.nvgpu.make_tiled_tma_atom_A(
            a_op, a2, a_smem, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )
        b_op = utils.sm100.cluster_shape_to_tma_atom_B(
            self.cluster_shape_mn, tiled_mma.thr_id
        )
        b_smem = cute.slice_(self.b_smem_staged, (None, None, None, 0))
        tma_b, tma_tb = cute.nvgpu.make_tiled_tma_atom_B(
            b_op, bw, b_smem, self.mma_tiler, tiled_mma, self.cluster_layout_vmnk.shape
        )
        self.tma_bytes = (
            cute.size_in_bytes(BFloat16, a_smem) * self.num_src
            + cute.size_in_bytes(BFloat16, b_smem)
        ) * atom_thr_size
        tma_c, tma_tc = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(),
            c,
            cute.select(self.c_smem_staged, mode=[0, 1]),
            self.epi_tile,
        )

        tiles = cute.zipped_divide(c, tiler=self.cta_tile[:2])
        sched_params = utils.PersistentTileSchedulerParams(
            tiles[(0, (None, None, None))].shape, (*self.cluster_shape_mn, 1)
        )
        grid = utils.StaticPersistentTileScheduler.get_grid_shape(
            sched_params, self.max_active_clusters
        )
        self.kernel(
            tiled_mma,
            tma_a,
            tma_ta,
            tma_a2,
            tma_ta2,
            tma_b,
            tma_tb,
            tma_c,
            tma_tc,
            x_lse,
            b_lse,
            words,
            words_mn,
            cute.size(c, mode=[0]),
            self.cluster_layout_vmnk,
            self.a_smem_staged,
            self.b_smem_staged,
            self.c_smem_staged,
            sched_params,
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(*self.cluster_shape_mn, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_a: cute.CopyAtom,
        mA: cute.Tensor,
        tma_a2: cute.CopyAtom,
        mA2: cute.Tensor,
        tma_b: cute.CopyAtom,
        mB: cute.Tensor,
        tma_c: cute.CopyAtom,
        mC: cute.Tensor,
        mLse: cute.Tensor | None,
        mLse2: cute.Tensor | None,
        mWords: cute.Tensor,
        words_mn: Int32,
        num_rows: Int32,
        cluster_layout_vmnk: cute.Layout,
        a_smem_staged: cute.ComposedLayout,
        b_smem_staged: cute.ComposedLayout,
        c_smem_staged: cute.ComposedLayout,
        sched_params: utils.PersistentTileSchedulerParams,
    ):
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        if warp_idx == self.tma_warp_id:
            cpasync.prefetch_descriptor(tma_a)
            if cutlass.const_expr(self.num_src == 2):
                cpasync.prefetch_descriptor(tma_a2)
            cpasync.prefetch_descriptor(tma_b)
            cpasync.prefetch_descriptor(tma_c)
        bidx, _, _ = cute.arch.block_idx()
        mma_v = bidx % cute.size(tiled_mma.thr_id.shape)
        is_leader = mma_v == 0
        coord_vmnk = cluster_layout_vmnk.get_flat_coord(
            cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())
        )
        tidx, _, _ = cute.arch.thread_idx()

        @cute.struct
        class SharedStorage:
            ab_mbar: cute.struct.MemRange[cutlass.Int64, self.num_ab_stage * 2]
            acc_mbar: cute.struct.MemRange[cutlass.Int64, self.num_acc_stage * 2]
            tmem_dealloc_mbar: cutlass.Int64
            tmem_holding_buf: cutlass.Int32

        smem = utils.SmemAllocator()
        storage = smem.allocate(SharedStorage)
        num_mcast = cute.size(cluster_layout_vmnk.shape[2]) + cute.size(
            cluster_layout_vmnk.shape[1]
        )
        ab_producer, ab_consumer = pipeline.PipelineTmaUmma.create(
            barrier_storage=storage.ab_mbar.data_ptr(),
            num_stages=self.num_ab_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, num_mcast - 1
            ),
            tx_count=self.tma_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        ).make_participants()
        acc_pipeline = pipeline.PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=pipeline.CooperativeGroup(pipeline.Agent.Thread),
            consumer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 2 * len(self.epilog_warp_id)
            ),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        tmem = utils.TmemAllocator(
            storage.tmem_holding_buf,
            barrier_for_retrieve=pipeline.NamedBarrier(
                barrier_id=self.tmem_alloc_sync_bar_id,
                num_threads=32 * (1 + len(self.epilog_warp_id)),
            ),
            allocator_warp_id=self.epilog_warp_id[0],
            is_two_cta=True,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar,
        )
        pipeline_init_arrive(cluster_shape_mn=cluster_layout_vmnk, is_relaxed=True)

        sA = smem.allocate_tensor(
            BFloat16, a_smem_staged.outer, 128, a_smem_staged.inner
        )
        sA2 = sA
        if cutlass.const_expr(self.num_src == 2):
            sA2 = smem.allocate_tensor(
                BFloat16, a_smem_staged.outer, 128, a_smem_staged.inner
            )
        sB = smem.allocate_tensor(
            BFloat16, b_smem_staged.outer, 128, b_smem_staged.inner
        )
        sC = smem.allocate_tensor(
            Float8E4M3FN, c_smem_staged.outer, 128, c_smem_staged.inner
        )
        a_mask = cpasync.create_tma_multicast_mask(
            cluster_layout_vmnk, coord_vmnk, mcast_mode=2
        )
        b_mask = cpasync.create_tma_multicast_mask(
            cluster_layout_vmnk, coord_vmnk, mcast_mode=1
        )

        a_tiler = cute.slice_(self.mma_tiler, (None, 0, None))
        thr_mma = tiled_mma.get_slice(mma_v)
        tCgA = thr_mma.partition_A(cute.local_tile(mA, a_tiler, (None, None, None)))
        tCgA2 = thr_mma.partition_A(cute.local_tile(mA2, a_tiler, (None, None, None)))
        gB = cute.local_tile(
            mB, cute.slice_(self.mma_tiler, (0, None, None)), (None, None, None)
        )
        tCgB = thr_mma.partition_B(gB)
        tCgC = thr_mma.partition_C(
            cute.local_tile(
                mC, cute.slice_(self.mma_tiler, (None, None, 0)), (None, None, None)
            )
        )
        k_tiles = cute.size(gB, mode=[3])
        a_cta = cute.make_layout(
            cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape
        )
        tAsA, tAgA = cpasync.tma_partition(
            tma_a,
            coord_vmnk[2],
            a_cta,
            cute.group_modes(sA, 0, 3),
            cute.group_modes(tCgA, 0, 3),
        )
        tAsA2, tAgA2 = cpasync.tma_partition(
            tma_a2,
            coord_vmnk[2],
            a_cta,
            cute.group_modes(sA2, 0, 3),
            cute.group_modes(tCgA2, 0, 3),
        )
        tBsB, tBgB = cpasync.tma_partition(
            tma_b,
            coord_vmnk[1],
            cute.make_layout(cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape),
            cute.group_modes(sB, 0, 3),
            cute.group_modes(tCgB, 0, 3),
        )
        tCrA = tiled_mma.make_fragment_A(sA)
        tCrA2 = tiled_mma.make_fragment_A(sA2)
        tCrB = tiled_mma.make_fragment_B(sB)
        tCtAcc_fake = tiled_mma.make_fragment_C(
            cute.append(
                tiled_mma.partition_shape_C(self.mma_tiler[:2]),
                self.num_acc_stage * self.num_src,
            )
        )
        pipeline_init_wait(cluster_shape_mn=cluster_layout_vmnk)

        if warp_idx == self.tma_warp_id:
            sched = utils.StaticPersistentTileScheduler.create(
                sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work = sched.initial_work_tile_info()
            while work.is_valid_tile:
                crd = work.tile_idx
                m, n, head = crd[0] // 2, crd[1], crd[2]
                gA_s = tAgA[(None, m, None, head)]
                gA2_s = tAgA2[(None, m, None, head)]
                gB_s = tBgB[(None, n, None, head)]
                ab_producer.reset()
                peek = ab_producer.try_acquire()
                for _ in cutlass.range(0, k_tiles, 1, unroll=1):
                    h = ab_producer.acquire_and_advance(peek)
                    cute.copy(
                        tma_a,
                        gA_s[(None, h.count)],
                        tAsA[(None, h.index)],
                        tma_bar_ptr=h.barrier,
                        mcast_mask=a_mask,
                    )
                    if cutlass.const_expr(self.num_src == 2):
                        cute.copy(
                            tma_a2,
                            gA2_s[(None, h.count)],
                            tAsA2[(None, h.index)],
                            tma_bar_ptr=h.barrier,
                            mcast_mask=a_mask,
                        )
                    cute.copy(
                        tma_b,
                        gB_s[(None, h.count)],
                        tBsB[(None, h.index)],
                        tma_bar_ptr=h.barrier,
                        mcast_mask=b_mask,
                    )
                    peek = cutlass.Boolean(1)
                    if h.count + 1 < k_tiles:
                        peek = ab_producer.try_acquire()
                sched.advance_to_next_work()
                work = sched.get_current_work()
            ab_producer.tail()

        if warp_idx == self.mma_warp_id:
            tmem.wait_for_alloc()
            tCtAcc_base = cute.make_tensor(
                tmem.retrieve_ptr(self.acc_dtype), tCtAcc_fake.layout
            )
            sched = utils.StaticPersistentTileScheduler.create(
                sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            work = sched.initial_work_tile_info()
            acc_state = pipeline.make_pipeline_state(
                pipeline.PipelineUserType.Producer, self.num_acc_stage
            )
            while work.is_valid_tile:
                tAcc = tCtAcc_base[(None, None, None, acc_state.index * self.num_src)]
                tAcc2 = tAcc
                if cutlass.const_expr(self.num_src == 2):
                    tAcc2 = tCtAcc_base[(None, None, None, acc_state.index * 2 + 1)]
                ab_consumer.reset()
                peek = cutlass.Boolean(1)
                if is_leader:
                    peek = ab_consumer.try_wait()
                    acc_pipeline.producer_acquire(acc_state)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for _ in range(k_tiles):
                    if is_leader:
                        h = ab_consumer.wait_and_advance(peek)
                        for kb in cutlass.range(
                            cute.size(tCrA, mode=[2]), unroll_full=True
                        ):
                            crd = (None, None, kb, h.index)
                            cute.gemm(tiled_mma, tAcc, tCrA[crd], tCrB[crd], tAcc)
                            if cutlass.const_expr(self.num_src == 2):
                                cute.gemm(
                                    tiled_mma, tAcc2, tCrA2[crd], tCrB[crd], tAcc2
                                )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        h.release()
                        peek = cutlass.Boolean(1)
                        if h.count + 1 < k_tiles:
                            peek = ab_consumer.try_wait()
                if is_leader:
                    acc_pipeline.producer_commit(acc_state)
                acc_state.advance()
                sched.advance_to_next_work()
                work = sched.get_current_work()
            acc_pipeline.producer_tail(acc_state)

        if warp_idx < self.mma_warp_id:
            tmem.allocate(self.num_tmem_cols)
            tmem.wait_for_alloc()
            tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            sched = utils.StaticPersistentTileScheduler.create(
                sched_params, cute.arch.block_idx(), cute.arch.grid_dim()
            )
            self.epilogue(
                tidx,
                warp_idx,
                acc_pipeline,
                tma_c,
                cute.make_tensor(tmem_ptr, tCtAcc_fake.layout),
                sC,
                tCgC,
                mLse,
                mLse2,
                mWords,
                words_mn,
                num_rows,
                sched,
            )
            tmem.relinquish_alloc_permit()
            tmem.free(tmem_ptr)

    @cute.jit
    def epilogue(
        self,
        tidx: Int32,
        warp_idx: Int32,
        acc_pipeline: pipeline.PipelineAsync,
        tma_c: cute.CopyAtom,
        tAcc_all: cute.Tensor,
        sC: cute.Tensor,
        tCgC: cute.Tensor,
        mLse: cute.Tensor | None,
        mLse2: cute.Tensor | None,
        mWords: cute.Tensor,
        words_mn: Int32,
        num_rows: Int32,
        sched: utils.StaticPersistentTileScheduler,
    ) -> None:
        acc_tiles = tAcc_all[((None, None), 0, 0, None)]
        gC_tiles = tCgC[((None, None), 0, 0, None, None, None)]

        def t2r_for(tile):
            copy = tcgen05.make_tmem_copy(
                utils.sm100.get_tmem_load_op(
                    self.cta_tile,
                    self.c_layout,
                    Float8E4M3FN,
                    self.acc_dtype,
                    tile,
                    True,
                ),
                cute.flat_divide(acc_tiles, tile)[(None, None, 0, 0, 0)],
            )
            thr = copy.get_slice(tidx)
            src = thr.partition_S(cute.flat_divide(acc_tiles, tile))
            dst = thr.partition_D(cute.flat_divide(gC_tiles, tile))
            regs = cute.make_rmem_tensor(
                dst[(None, None, None, 0, 0, 0, 0, 0)].shape, self.acc_dtype
            )
            return copy, src, regs

        tiled_t2r, tTR_tAcc_all, tTR_rAcc = t2r_for(self.epi_tile)
        # The second source streams in 32-column chunks (register budget).
        tiled_t2r_b, tTR_tAcc_b_all, tTR_rB = t2r_for((self.cta_tile[0], 32))
        tiled_r2s = cute.make_tiled_copy_D(
            utils.sm100.get_smem_store_op(
                self.c_layout, Float8E4M3FN, self.acc_dtype, tiled_t2r
            ),
            tiled_t2r,
        )
        tRS_sC = tiled_r2s.get_slice(tidx).partition_D(sC)
        tRS_rC = tiled_r2s.retile(cute.make_rmem_tensor(tTR_rAcc.shape, Float8E4M3FN))
        bSG_sC, bSG_gC_all = cpasync.tma_partition(
            tma_c,
            0,
            cute.make_layout(1),
            cute.group_modes(sC, 0, 2),
            cute.group_modes(cute.flat_divide(gC_tiles, self.epi_tile), 0, 2),
        )
        acc_state = pipeline.make_pipeline_state(
            pipeline.PipelineUserType.Consumer, self.num_acc_stage
        )
        c_pipeline = pipeline.PipelineTmaStore.create(
            num_stages=self.num_c_stage,
            producer_group=pipeline.CooperativeGroup(
                pipeline.Agent.Thread, 32 * len(self.epilog_warp_id)
            ),
        )
        epi_bar = pipeline.NamedBarrier(
            barrier_id=self.epilog_sync_bar_id,
            num_threads=32 * len(self.epilog_warp_id),
        )
        num_vals = cute.size(tTR_rAcc)
        chunk_vals = cute.size(tTR_rB)
        chunks = num_vals // chunk_vals

        work = sched.initial_work_tile_info()
        while work.is_valid_tile:
            crd = work.tile_idx
            head = crd[2]
            row = crd[0] * self.cta_tile[0] + tidx
            bSG_gC = cute.group_modes(
                bSG_gC_all[(None, None, None, crd[0] // 2, crd[1], head)], 1, 3
            )
            tAcc = cute.group_modes(
                tTR_tAcc_all[
                    (None, None, None, None, None, acc_state.index * self.num_src)
                ],
                3,
                5,
            )
            tAcc_b = tAcc
            wa = Float32(1.0)
            wb = Float32(0.0)
            if cutlass.const_expr(self.num_src == 2):
                tAcc_b = cute.group_modes(
                    tTR_tAcc_b_all[
                        (None, None, None, None, None, acc_state.index * 2 + 1)
                    ],
                    3,
                    5,
                )
                if row < num_rows:
                    # Either attention kernel marks an empty bank with +inf.
                    inf = Float32(float("inf"))
                    la = cast(cute.Tensor, mLse)[row, head]
                    lb = cast(cute.Tensor, mLse2)[row, head]
                    if la == inf:
                        la = -inf
                    if lb == inf:
                        lb = -inf
                    m = cute.arch.fmax(la, lb)
                    if m != -inf:
                        ea = cute.math.exp(la - m)
                        eb = cute.math.exp(lb - m)
                        wa = ea / (ea + eb)
                        wb = eb / (ea + eb)
            acc_pipeline.consumer_wait(acc_state)
            groups = cute.size(tAcc.shape, mode=[3])
            prev = sched.num_tiles_executed * groups
            for st in cutlass.range(groups):
                cute.copy(tiled_t2r, tAcc[(None, None, None, st)], tTR_rAcc)
                if cutlass.const_expr(self.num_src == 2):
                    for ch in cutlass.range_constexpr(chunks):
                        cute.copy(
                            tiled_t2r_b,
                            tAcc_b[(None, None, None, st * chunks + ch)],
                            tTR_rB,
                        )
                        for i in cutlass.range_constexpr(chunk_vals):
                            j = ch * chunk_vals + i
                            tTR_rAcc[j] = tTR_rAcc[j] * wa + tTR_rB[i] * wb
                # Quantize the BF16 output, as the stock bmm + quant does.
                tTR_rAcc.store(tTR_rAcc.load().to(BFloat16).to(Float32))
                amax = Float32(1e-10)
                for i in cutlass.range_constexpr(num_vals):
                    amax = cute.arch.fmax(amax, cute.math.absf(tTR_rAcc[i]))
                scale = cute.arch.fmax(amax / Float32(448.0), Float32(1e-10))
                exp_bits = (scale.bitcast(Uint32) + Uint32(0x007FFFFF)) & Uint32(
                    0x7F800000
                )
                inv_scale = (Uint32(0x7F000000) - exp_bits).bitcast(Float32)
                tRS_rC.store(
                    (tiled_r2s.retile(tTR_rAcc).load() * inv_scale).to(Float8E4M3FN)
                )
                if row < num_rows:
                    group = head * groups + st
                    mWords[((group // 4) * words_mn + row) * 4 + group % 4] = Uint8(
                        exp_bits >> 23
                    )
                buf = (prev + st) % self.num_c_stage
                cute.copy(tiled_r2s, tRS_rC, tRS_sC[(None, None, None, buf)])
                cute.arch.fence_proxy("async.shared", space="cta")
                epi_bar.arrive_and_wait()
                if warp_idx == self.epilog_warp_id[0]:
                    cute.copy(tma_c, bSG_sC[(None, buf)], bSG_gC[(None, st)])
                    c_pipeline.producer_commit()
                    c_pipeline.producer_acquire()
                epi_bar.arrive_and_wait()
            with cute.arch.elect_one():
                acc_pipeline.consumer_release(acc_state)
            acc_state.advance()
            sched.advance_to_next_work()
            work = sched.get_current_work()
        c_pipeline.producer_tail()
