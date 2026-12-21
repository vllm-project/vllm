# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass
from typing import Any

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings.driver import CUstream
from cutlass import Float32, Int32, Uint32, Uint64
from quack.compile_utils import make_fake_tensor

from vllm.cute_utils import recast_val
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_cutedsl_helper import (
    CuTeDSLLaunchSpec,
    VllmCuTeDSLJitKernel,
)
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    LaunchSpec,
    TritonWarmupTensor,
    VllmTritonJitKernel,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.deep_gemm import mqa_logits_use_mx_scales
from vllm.v1.attention.backends.utils import dcp_local_to_global_index


def _dcp_merge_topk_and_interleave(vllm_config: Any) -> tuple[int, int]:
    """(topk, cp_interleave) the DCP merge runs with.

    Kpool indexers (GLM-5.x) merge pool ids: topk and the interleave are both
    in units of ``index_kpool`` tokens.
    """
    hf_text_config = vllm_config.model_config.hf_text_config
    topk = hf_text_config.index_topk
    cp_interleave = vllm_config.parallel_config.cp_kv_cache_interleave_size
    kpool = getattr(hf_text_config, "index_kpool", None) or 1
    if kpool > 1:
        topk //= kpool
        cp_interleave //= kpool
    return topk, cp_interleave


def dcp_topk_id_bits(num_positions: int) -> int:
    """Bits that hold every candidate id (a position below num_positions)."""
    return max(1, min(32, (num_positions - 1).bit_length()))


def stable_topk_from_gathered_candidates_cutedsl(
    gathered: torch.Tensor,
    topk: int,
    out: torch.Tensor | None = None,
    score_bits: int = 32,
    id_bits: int = 32,
) -> torch.Tensor:
    """`score_bits`: high score bits that rank (16 for upcast BF16 logits).
    `id_bits`: bits that hold every token id."""
    if out is None:
        out = torch.empty(
            (gathered.shape[0], topk),
            dtype=torch.int32,
            device=gathered.device,
        )
    _STABLE_TOPK_FROM_GATHERED_CANDIDATES_KERNEL(
        gathered, out, topk=topk, score_bits=score_bits, id_bits=id_bits
    )
    return out


def pack_dcp_topk_candidates_cutedsl(
    logits: torch.Tensor,
    topk_indices: torch.Tensor,
    packed: torch.Tensor,
    dcp_rank: int,
    dcp_world_size: int,
    cp_interleave: int,
    row_starts: torch.Tensor | None,
) -> None:
    topk = topk_indices.shape[1]
    row_starts_arg = row_starts if row_starts is not None else topk_indices
    _PACK_DCP_TOPK_CANDIDATES_KERNEL(
        logits,
        topk_indices,
        packed,
        row_starts_arg,
        logits_stride0=logits.stride(0),
        logits_stride1=logits.stride(1),
        topk_stride0=topk_indices.stride(0),
        topk_stride1=topk_indices.stride(1),
        packed_stride0=packed.stride(0),
        packed_stride1=packed.stride(1),
        packed_stride2=packed.stride(2),
        num_cols=logits.shape[1],
        dcp_rank=dcp_rank,
        dcp_world_size=dcp_world_size,
        cp_interleave=cp_interleave,
        has_row_starts=row_starts is not None,
        topk=topk,
        block_size=512,
    )


class PackDCPTopkCandidatesKernel(
    VllmTritonJitKernel["PackDCPTopkCandidatesKernel.CompileKey"]
):
    # dcp_rank is a runtime scalar, not part of the key: it only offsets the
    # global ids (dcp_local_to_global_index), so one variant serves every DCP
    # rank and each rank's warmup compiles exactly the variants it launches.
    # Keying it compiled a variant per rank that warmup could not name without
    # the DCP group (seen as post-ready compiles on TP16=DCP16 decode).
    @dataclass(frozen=True)
    class CompileKey:
        logits_dtype: torch.dtype
        dcp_world_size: int
        cp_interleave: int
        has_row_starts: bool
        topk: int
        block_size: int

    # These scalars only describe runtime layouts and bounds; the constexpr
    # fields below own the launch geometry and algorithmic specialization.
    @staticmethod
    @triton.jit(
        do_not_specialize=[
            "logits_stride0",
            "logits_stride1",
            "topk_stride0",
            "topk_stride1",
            "packed_stride0",
            "packed_stride1",
            "packed_stride2",
            "num_cols",
            "dcp_rank",
        ]
    )
    def kernel(
        logits,
        topk_indices,
        packed,
        row_starts,
        logits_stride0,
        logits_stride1,
        topk_stride0,
        topk_stride1,
        packed_stride0,
        packed_stride1,
        packed_stride2,
        num_cols,
        dcp_rank,
        DCP_WORLD_SIZE: tl.constexpr,
        CP_INTERLEAVE: tl.constexpr,
        HAS_ROW_STARTS: tl.constexpr,
        TOPK: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        tile = tl.program_id(1)
        cols = tile * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = cols < TOPK

        local_idx = tl.load(
            topk_indices + row * topk_stride0 + cols * topk_stride1,
            mask=mask,
            other=-1,
        )
        valid = local_idx >= 0
        safe_local_idx = tl.maximum(local_idx, 0)

        row_start = 0
        if HAS_ROW_STARTS:
            row_start = tl.load(row_starts + row)

        score_col = safe_local_idx + row_start
        score_col = tl.minimum(score_col, tl.maximum(num_cols - 1, 0))
        score = tl.load(
            logits + row * logits_stride0 + score_col * logits_stride1,
            mask=mask & valid,
            other=-float("inf"),
        )

        global_id = dcp_local_to_global_index(
            safe_local_idx, dcp_rank, DCP_WORLD_SIZE, CP_INTERLEAVE
        )
        global_id = tl.where(valid, global_id, -1)

        packed_base = packed + row * packed_stride0 + cols * packed_stride1
        tl.store(packed_base, score, mask=mask)
        tl.store(packed_base + packed_stride2, global_id.to(tl.float32), mask=mask)

    def dispatch(  # type: ignore[override]
        self,
        *,
        logits_dtype: torch.dtype,
        has_row_starts: bool,
        **compile_key_fields: int,
    ) -> CompileKey:
        return self.CompileKey(
            **compile_key_fields,
            logits_dtype=logits_dtype,
            has_row_starts=has_row_starts,
        )

    def get_warmup_keys(self, vllm_config: Any) -> list[CompileKey]:
        dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
        if dcp_world_size <= 1:
            return []
        topk, cp_interleave = _dcp_merge_topk_and_interleave(vllm_config)
        if topk <= 0:
            return []

        # The merge sees FP32 logits everywhere and, on SM100, also the BF16
        # MQA logits that the top-k keeps.
        logits_dtypes: tuple[torch.dtype, ...] = (torch.float32,)
        if current_platform.is_device_capability_family(100):
            logits_dtypes += (torch.bfloat16,)
        return self._trace_dispatch(self.dispatch)(
            logits_dtype=logits_dtypes,
            dcp_world_size=dcp_world_size,
            cp_interleave=cp_interleave,
            has_row_starts=(False, True),
            topk=topk,
            block_size=512,
        )

    def warmup_inputs(self, compile_key: CompileKey) -> dict[str, Any]:
        fp32_ptr = TritonWarmupTensor(torch.float32)
        int32_ptr = TritonWarmupTensor(torch.int32)
        return dict(
            logits=TritonWarmupTensor(compile_key.logits_dtype),
            topk_indices=TritonWarmupTensor(torch.int32, shape=(1, compile_key.topk)),
            packed=fp32_ptr,
            row_starts_arg=int32_ptr,
            logits_stride0=1,
            logits_stride1=1,
            topk_stride0=1,
            topk_stride1=1,
            packed_stride0=1,
            packed_stride1=1,
            packed_stride2=1,
            num_cols=1,
            dcp_rank=0,
            dcp_world_size=compile_key.dcp_world_size,
            cp_interleave=compile_key.cp_interleave,
            has_row_starts=compile_key.has_row_starts,
            topk=compile_key.topk,
            block_size=compile_key.block_size,
        )

    @kernel_launcher
    def __call__(
        self,
        logits: torch.Tensor,
        topk_indices: torch.Tensor,
        packed: torch.Tensor,
        row_starts_arg: torch.Tensor,
        *,
        logits_stride0: int,
        logits_stride1: int,
        topk_stride0: int,
        topk_stride1: int,
        packed_stride0: int,
        packed_stride1: int,
        packed_stride2: int,
        num_cols: int,
        dcp_rank: int,
        dcp_world_size: int,
        cp_interleave: int,
        has_row_starts: bool,
        topk: int,
        block_size: int,
    ) -> LaunchSpec:
        grid = (topk_indices.shape[0], triton.cdiv(topk, block_size))
        return grid, dict(
            row_starts=row_starts_arg,
            DCP_WORLD_SIZE=dcp_world_size,
            CP_INTERLEAVE=cp_interleave,
            HAS_ROW_STARTS=has_row_starts,
            TOPK=topk,
            BLOCK_SIZE=block_size,
            num_warps=8,
        )


class StableTopKFromGatheredCandidatesKernel(
    VllmCuTeDSLJitKernel["StableTopKFromGatheredCandidatesKernel.CompileKey"]
):
    tb_size = 512
    hist_bins = 2048
    radix_bits = (hist_bins - 1).bit_length()
    key_bits = Uint64.width
    hist_chunks = (hist_bins + tb_size - 1) // tb_size
    warps_per_block = tb_size // cute.arch.WARP_SIZE

    @dataclass(frozen=True)
    class CompileKey:
        topk: int
        num_candidates: int
        # The key holds the top score_bits of the score (16 for upcast BF16
        # logits, whose low half is zero) and the id_bits that hold every
        # token id, so the radix never spends a pass on constant bits.
        score_bits: int = 32
        id_bits: int = 32

    @staticmethod
    def kernel(compile_key: CompileKey) -> Any:
        tb_size = StableTopKFromGatheredCandidatesKernel.tb_size
        hist_bins = StableTopKFromGatheredCandidatesKernel.hist_bins
        radix_bits = StableTopKFromGatheredCandidatesKernel.radix_bits
        key_bits = StableTopKFromGatheredCandidatesKernel.key_bits
        score_bits = compile_key.score_bits
        id_bits = compile_key.id_bits
        assert 0 < score_bits <= 32 and 0 < id_bits <= 32
        used_bits = score_bits + id_bits
        radix_passes = (used_bits + radix_bits - 1) // radix_bits
        final_radix_bits = used_bits - radix_bits * (radix_passes - 1)
        id_shift = key_bits - used_bits
        id_mask = (1 << id_bits) - 1
        hist_chunks = StableTopKFromGatheredCandidatesKernel.hist_chunks
        warps_per_block = StableTopKFromGatheredCandidatesKernel.warps_per_block
        topk = compile_key.topk
        assert hist_bins == 1 << radix_bits
        assert compile_key.num_candidates % tb_size == 0, (
            "StableTopKFromGatheredCandidatesKernel requires candidate count "
            f"to be a multiple of {tb_size}, got {compile_key.num_candidates}"
        )
        keys_per_thread = compile_key.num_candidates // tb_size

        @cute.struct
        class SharedStorage:
            hist: cute.struct.MemRange[Int32, hist_bins]
            committed_count: cute.struct.MemRange[Int32, 1]
            running_count: cute.struct.MemRange[Int32, 1]
            threshold_bin: cute.struct.MemRange[Int32, 1]
            threshold_found: cute.struct.MemRange[Int32, 1]
            include_threshold_bin: cute.struct.MemRange[Int32, 1]
            prefix_s: cute.struct.Align[cute.struct.MemRange[Uint64, 1], 8]
            warp_totals: cute.struct.MemRange[Int32, warps_per_block]

        shared_storage = SharedStorage

        @cute.jit
        def warp_scan_inclusive_i32(val: Int32, lane: Int32) -> Int32:
            for i in cutlass.range_constexpr(cute.arch.WARP_SIZE.bit_length() - 1):
                offset = 1 << i
                partial = cute.arch.shuffle_sync_up(
                    val, offset=offset, mask_and_clamp=0
                )
                if lane >= offset:
                    val += partial
            return val

        @cute.jit
        def block_scan_inclusive_i32(
            val: Int32,
            lane: Int32,
            warp_id: Int32,
            warp_scratch: cute.Tensor,
            warps_per_block: int,
        ) -> Int32:
            prefix = warp_scan_inclusive_i32(val, lane)
            if lane == Int32(cute.arch.WARP_SIZE - 1):
                warp_scratch[0, warp_id] = prefix
            cute.arch.sync_threads()

            if warp_id == Int32(0):
                warp_total = Int32(0)
                if lane < Int32(warps_per_block):
                    warp_total = warp_scratch[0, lane]
                warp_prefix = warp_scan_inclusive_i32(warp_total, lane)
                if lane < Int32(warps_per_block):
                    warp_scratch[0, lane] = warp_prefix - warp_total
            cute.arch.sync_threads()

            return prefix + warp_scratch[0, warp_id]

        @cute.jit
        def stable_key(score: Float32, token_id: Int32) -> Uint64:
            bits = recast_val(score, Uint32)
            mask = Uint32(0x80000000)
            if (bits & Uint32(0x80000000)) != Uint32(0):
                mask = Uint32(0xFFFFFFFF)
            score_key = Uint64((bits ^ mask) >> Uint32(32 - score_bits)) << Uint64(
                key_bits - score_bits
            )
            id_key = Uint64(~Uint32(token_id) & Uint32(id_mask)) << Uint64(id_shift)
            key = score_key | id_key
            if token_id < Int32(0):
                key = Uint64(0)
            return key

        @cute.jit
        def prefix_matches(
            key: Uint64,
            prefix: Uint64,
            prefix_bits: Int32,
        ):
            matches = prefix_bits == Int32(0)
            if prefix_bits != Int32(0):
                shift = Int32(key_bits) - prefix_bits
                matches = (key >> Uint64(shift)) == (prefix >> Uint64(shift))
            return matches

        @cute.jit
        def radix_pass(
            keys: cute.Tensor,
            output: cute.Tensor,
            storage,
            tid: Int32,
            step: Int32,
            bits: int,
            is_final_pass: bool,
        ):
            hist_smem = storage.hist.get_tensor(cute.make_layout((hist_bins,)))
            committed_count_smem = storage.committed_count.data_ptr()
            running_count_smem = storage.running_count.data_ptr()
            threshold_bin_smem = storage.threshold_bin.data_ptr()
            threshold_found_smem = storage.threshold_found.data_ptr()
            include_threshold_bin_smem = storage.include_threshold_bin.data_ptr()
            prefix_smem = storage.prefix_s.data_ptr()
            warp_totals_smem = storage.warp_totals.get_tensor(
                cute.make_layout((1, warps_per_block))
            )

            prefix_bits = step * Int32(radix_bits)
            num_bins = 1 << bits
            # Narrow final passes still scan whole tb_size slices; bins at or
            # above num_bins stay zero.
            scan_bins = max(num_bins, tb_size)
            block_scan_iterations = scan_bins // tb_size
            shift = Int32(key_bits) - prefix_bits - Int32(bits)
            bin_mask = Uint64(num_bins - 1)
            prefix = prefix_smem.load()

            for chunk in cutlass.range_constexpr(hist_chunks):
                hist_smem[tid + Int32(chunk * tb_size)] = Int32(0)
            if tid == Int32(0):
                running_count_smem.store(committed_count_smem.load())
                include_threshold_bin_smem.store(Int32(0))
                threshold_found_smem.store(Int32(0))
            cute.arch.sync_threads()

            for key_idx in cutlass.range_constexpr(keys_per_thread):
                key = keys[key_idx]
                if prefix_matches(key, prefix, prefix_bits):
                    bin_idx = Int32((key >> Uint64(shift)) & bin_mask)
                    cute.arch.atomic_add(
                        hist_smem.iterator + bin_idx,
                        Int32(1),
                        sem="relaxed",
                        scope="cta",
                    )
            cute.arch.sync_threads()

            lane = cute.arch.lane_idx()
            warp_id = cute.arch.warp_idx()
            # Each iteration scans one tb_size-wide slice of bins, high to low.
            iter = Int32(0)
            threshold_found = threshold_found_smem.load()
            while threshold_found == Int32(0) and iter < Int32(block_scan_iterations):
                bin_idx = Int32(scan_bins - 1) - (iter * Int32(tb_size) + tid)
                count = hist_smem[bin_idx]
                chunk_inclusive = block_scan_inclusive_i32(
                    count,
                    lane,
                    warp_id,
                    warp_totals_smem,
                    warps_per_block,
                )
                running_count = running_count_smem.load()
                prior_in_scan_slice = chunk_inclusive - count
                remaining = Int32(topk) - running_count - prior_in_scan_slice
                if count > Int32(0) and remaining > Int32(0) and remaining <= count:
                    threshold_bin_smem.store(bin_idx)
                    if count <= remaining or cutlass.const_expr(is_final_pass):
                        include_threshold_bin_smem.store(Int32(1))
                    threshold_found_smem.store(Int32(1))
                # Barrier: every thread must finish reading running_count for this
                # slice before tb_size-1 advances it, else a warp racing ahead to
                # the store makes a lagging thread double-count the slice total
                # (-> remaining too small -> threshold too high -> under-fill).
                cute.arch.sync_threads()
                if tid == Int32(tb_size - 1):
                    running_count_smem.store(running_count + chunk_inclusive)
                cute.arch.sync_threads()

                threshold_found = threshold_found_smem.load()
                iter += Int32(1)

            threshold = threshold_bin_smem.load()
            should_include_threshold = include_threshold_bin_smem.load() != Int32(0)
            # Emit the selected keys at fixed positions (thread-major, then key
            # order): a block scan of the per-thread counts, not an atomic slot
            # counter, whose order changes per call. The sparse MLA consumer is
            # order-sensitive, so an atomic order made DCP prefill steps
            # without ShardQ non-reproducible.
            num_selected = Int32(0)
            for key_idx in cutlass.range_constexpr(keys_per_thread):
                key = keys[key_idx]
                if prefix_matches(key, prefix, prefix_bits):
                    bin_idx = Int32((key >> Uint64(shift)) & bin_mask)
                    selected = bin_idx > threshold
                    if should_include_threshold:
                        selected = selected or bin_idx == threshold
                    if selected:
                        num_selected += Int32(1)
            committed = committed_count_smem.load()
            selected_inclusive = block_scan_inclusive_i32(
                num_selected,
                lane,
                warp_id,
                warp_totals_smem,
                warps_per_block,
            )
            dst = committed + selected_inclusive - num_selected
            for key_idx in cutlass.range_constexpr(keys_per_thread):
                key = keys[key_idx]
                if prefix_matches(key, prefix, prefix_bits):
                    bin_idx = Int32((key >> Uint64(shift)) & bin_mask)
                    selected = bin_idx > threshold
                    if should_include_threshold:
                        selected = selected or bin_idx == threshold
                    if selected:
                        if dst < Int32(topk):
                            # Padding keys are 0 and decode to -1.
                            token_id = Int32(-1)
                            if key != Uint64(0):
                                id_key = Uint32(key >> Uint64(id_shift))
                                token_id = recast_val(~id_key & Uint32(id_mask), Int32)
                            output[dst] = token_id
                        dst += Int32(1)
            # Every thread has read committed_count above (the scan synced).
            if tid == Int32(tb_size - 1):
                committed_count_smem.store(committed + selected_inclusive)
            cute.arch.sync_threads()

            pass_finished = include_threshold_bin_smem.load()
            if tid == Int32(0) and pass_finished == Int32(0):
                prefix_smem.store(prefix | (Uint64(threshold) << Uint64(shift)))
            cute.arch.sync_threads()
            return pass_finished

        @cute.kernel
        def device_kernel(input: cute.Tensor, out: cute.Tensor):
            row, _, _ = cute.arch.block_idx()
            tid, _, _ = cute.arch.thread_idx()
            input_row = input[row, None, None]
            output_row = out[row, None]
            keys = cute.make_rmem_tensor((keys_per_thread,), Uint64)

            smem = cutlass.utils.SmemAllocator()
            storage = smem.allocate(shared_storage, 8)
            committed_count_smem = storage.committed_count.data_ptr()
            prefix_smem = storage.prefix_s.data_ptr()
            for i in range(tid, topk, tb_size):
                output_row[i] = Int32(-1)

            for key_idx in cutlass.range_constexpr(keys_per_thread):
                col = tid + Int32(key_idx * tb_size)
                score = Float32(input_row[col, 0])
                token_id = Int32(input_row[col, 1])
                keys[key_idx] = stable_key(score, token_id)

            if tid == Int32(0):
                committed_count_smem.store(Int32(0))
                prefix_smem.store(Uint64(0))
            cute.arch.sync_threads()

            step = Int32(0)
            finished = Int32(0)
            while finished == Int32(0) and step < Int32(radix_passes - 1):
                finished = radix_pass(
                    keys,
                    output_row,
                    storage,
                    tid,
                    step,
                    radix_bits,
                    False,
                )
                step += Int32(1)

            if finished == Int32(0):
                radix_pass(
                    keys,
                    output_row,
                    storage,
                    tid,
                    Int32(radix_passes - 1),
                    final_radix_bits,
                    True,
                )

        @cute.jit
        def host_entrypoint(
            gathered: cute.Tensor,
            out: cute.Tensor,
            stream: CUstream,
        ):
            grid = (gathered.shape[0], 1, 1)
            device_kernel(gathered, out).launch(
                grid=grid,
                block=(tb_size, 1, 1),
                stream=stream,
            )

        return host_entrypoint

    def dispatch(  # type: ignore[override]
        self,
        **compile_key_fields: int,
    ) -> CompileKey:
        return self.CompileKey(**compile_key_fields)

    def get_warmup_keys(self, vllm_config: Any) -> list[CompileKey]:
        dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
        if dcp_world_size <= 1:
            return []
        topk, _ = _dcp_merge_topk_and_interleave(vllm_config)
        if topk <= 0:
            return []
        model_config = vllm_config.model_config
        kpool = getattr(model_config.hf_text_config, "index_kpool", None) or 1
        return self._trace_dispatch(self.dispatch)(
            topk=topk,
            num_candidates=topk * dcp_world_size,
            # SM100 MQA logits are BF16, upcast for the top-k.
            score_bits=16 if mqa_logits_use_mx_scales() else 32,
            # Candidate ids are positions (pool ids for kpool) in max_model_len.
            id_bits=dcp_topk_id_bits(model_config.max_model_len // kpool),
        )

    def warmup_inputs(self, compile_key: CompileKey) -> tuple[Any, ...]:
        num_rows = cute.sym_int()
        gathered = cute.runtime.make_fake_tensor(
            Float32,
            (num_rows, compile_key.num_candidates, 2),
            stride=(cute.sym_int64(divisibility=2), 2, 1),
            assumed_align=8,
        )
        out = make_fake_tensor(
            Int32,
            (num_rows, compile_key.topk),
            divisibility=1,
        )
        return gathered, out

    @kernel_launcher
    def __call__(
        self,
        gathered: torch.Tensor,
        out: torch.Tensor,
        *,
        topk: int,
        score_bits: int = 32,
        id_bits: int = 32,
    ) -> CuTeDSLLaunchSpec[CompileKey]:
        compile_key = self.dispatch(
            topk=topk,
            num_candidates=gathered.shape[1],
            score_bits=score_bits,
            id_bits=id_bits,
        )
        return compile_key, (gathered, out)


_PACK_DCP_TOPK_CANDIDATES_KERNEL = PackDCPTopkCandidatesKernel()
_STABLE_TOPK_FROM_GATHERED_CANDIDATES_KERNEL = StableTopKFromGatheredCandidatesKernel()


def register_dcp_candidate_merge_warmup() -> None:
    """Register the generic DCP top-k merge kernels (candidate pack + stable
    top-k) for JIT warmup. Every indexer that can reach
    ``_merge_dcp_topk_global`` on CUDA with DCP > 1 must call this at
    construction: decode steps above the one-round merge's row cap and
    prefill chunks outside the histogram merge take that path."""
    _PACK_DCP_TOPK_CANDIDATES_KERNEL.register_warmup()
    _STABLE_TOPK_FROM_GATHERED_CANDIDATES_KERNEL.register_warmup()
