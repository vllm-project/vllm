# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused small-M HyperConnection up-projection + sigmoid + 4-stream mean in CuTe DSL.

Each CTA covers 16 hidden columns across 4 streams (one warp/stream) for one to four
groups of eight token rows, preloading weights into registers before the PDL wait.
"""

from typing import Any

import cutlass
import cutlass.cute as cute
import torch
from cuda.bindings.driver import CUstream
from cutlass import BFloat16, Float16, Float32
from cutlass.cute import Tensor
from cutlass.cute.runtime import make_fake_tensor

from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_cutedsl_helper import (
    CuTeDSLLaunchSpec,
    VllmCuTeDSLJitKernel,
)
from vllm.platforms import current_platform

STREAMS = 4
COLUMNS = 16  # hidden columns per CTA (MMA M=16)
THREADS = 32 * STREAMS  # one warp per stream
GROUP_ROWS = 8  # token rows per MMA (MMA N=8)
MAX_ROWS = 64
_DTYPES = {torch.bfloat16: BFloat16, torch.float16: Float16}


def dispatch_max_m() -> int:
    """Largest M dispatched here, from the decode chain (PDL span through the
    next GEMM). B300: about 5% faster than tcgen05 hc_up_gate_mix through
    M=32, tied to M=44. H200: faster than F.linear + hc_gate_mix through M=16,
    tied to M=32. Ties go to the large-M path.

    The kernel also runs on other SM80+ GPUs, which take H200's value; their
    performance and this threshold are not validated yet (future work)."""
    return 32 if current_platform.is_device_capability_family(100) else 16


def hc_up_gate_mix_supported(w_up: torch.Tensor, hc_count: int) -> bool:
    """Warp MMAs over 32-wide K tiles, 16 hidden columns per CTA."""
    width, rank = w_up.shape
    return (
        current_platform.has_device_capability(80)
        and hc_count == STREAMS
        and w_up.dtype in _DTYPES
        and rank % 32 == 0
        and width % (STREAMS * COLUMNS) == 0
    )


# (hidden size, rank, eight-row groups per CTA, dtype, device index)
CompileKey = tuple[int, int, int, torch.dtype, int]


class HcUpGateMix:
    def __init__(
        self, hidden: int, low_rank: int, row_groups_per_cta: int, use_pdl: bool
    ):
        self.hidden = hidden
        self.low_rank = low_rank
        self.row_groups_per_cta = row_groups_per_cta
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(
        self, low: Tensor, xn: Tensor, weight: Tensor, out: Tensor, stream: CUstream
    ):
        row_tiles = cute.ceil_div(low.shape[0], GROUP_ROWS * self.row_groups_per_cta)
        self.kernel(low, xn, weight, out).launch(
            grid=(self.hidden // COLUMNS, row_tiles, 1),
            block=(THREADS, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
            min_blocks_per_mp=4,
        )

    @cute.kernel
    def kernel(self, low: Tensor, inputs: Tensor, weight: Tensor, outputs: Tensor):
        hidden = self.hidden
        low_rank = self.low_rank
        row_groups_per_cta = self.row_groups_per_cta
        dtype = low.element_type
        rows = low.shape[0]
        rows_per_cta = GROUP_ROWS * row_groups_per_cta
        num_k_tiles = low_rank // 32
        # Shift alternating rows by 16 banks for the warp's vector loads.
        smem_row_stride = low_rank + (32 if low_rank % 64 == 0 else 0)
        allocator = cutlass.memory.SmemAllocator()
        shared_bytes = max(
            rows_per_cta * smem_row_stride * 2, STREAMS * rows_per_cta * COLUMNS * 4
        )
        shared = allocator.allocate_array(
            cutlass.Uint8, shared_bytes, byte_alignment=16
        )
        staged_low = cute.make_tensor(
            cute.recast_ptr(shared, dtype=dtype),
            cute.make_layout((rows_per_cta, low_rank), stride=(smem_row_stride, 1)),
        )
        staged_vectors = cute.logical_divide(staged_low, (None, 8))
        low_vectors = cute.logical_divide(low, (None, 8))
        gated_values = cute.make_tensor(
            cute.recast_ptr(shared, dtype=Float32),
            cute.make_layout(
                (STREAMS, rows_per_cta, COLUMNS),
                stride=(rows_per_cta * COLUMNS, COLUMNS, 1),
            ),
        )

        thread_id, _, _ = cute.arch.thread_idx()
        column_tile, row_tile, _ = cute.arch.block_idx()
        stream_id = cute.arch.make_warp_uniform(thread_id // 32)
        lane_id = thread_id % 32
        lane_group = lane_id // 4
        lane_in_group = lane_id % 4
        first_column = column_tile * COLUMNS

        # Flatten stream and hidden before scaling by rank for the pre-PDL loads.
        # Each lane loads eight BF16s from each of two hidden rows in each K tile.
        stream_column = stream_id * hidden + first_column + lane_group
        offset = weight.layout((stream_column, lane_in_group * 8))
        lane_weight = cute.make_tensor(
            weight.iterator + cute.assume(offset, divby=8),
            cute.make_layout((8, 2, num_k_tiles), stride=(1, 8 * low_rank, 32)),
        )
        weight_regs = cute.make_rmem_tensor((8, 2, num_k_tiles), dtype)
        # No L1 allocation: plain loads were neutral on the stock decode chain
        # but 3-6% slower on #66865's earlier-triggering one at M <= 16 (B300);
        # .nc and an L2 evict-first hint made no difference.
        load_weight = cute.make_copy_atom(
            cute.nvgpu.CopyG2ROp(),
            dtype,
            num_bits_per_copy=128,
            l1c_evict_priority=cute.nvgpu.CacheEvictionPriority.NO_ALLOCATE,
        )
        cute.copy(load_weight, lane_weight, weight_regs)
        load_128b = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), dtype, num_bits_per_copy=128
        )
        # MMA A alternates BF16 pairs from the two hidden rows.
        copy_bf16_pair = cute.make_copy_atom(
            cute.nvgpu.CopyUniversalOp(), dtype, num_bits_per_copy=32
        )
        mma_weights = cute.make_tensor(
            weight_regs.iterator,
            cute.make_layout(((2, 2, 2), 2, num_k_tiles), stride=((1, 8, 2), 4, 16)),
        )

        load_atom = cute.make_copy_atom(
            cute.nvgpu.cpasync.CopyG2SOp(
                cache_mode=cute.nvgpu.cpasync.LoadCacheMode.GLOBAL
            ),
            dtype,
            num_bits_per_copy=128,
        )
        mma = cute.make_mma_atom(
            cute.nvgpu.warp.MmaF16BF16Op(dtype, Float32, (16, 8, 16))
        )

        if cutlass.const_expr(self.use_pdl):
            # Trigger after the weight loads, before the wait: with these loads,
            # triggering after the wait was up to 10% slower at M >= 16 (B300).
            cute.arch.griddepcontrol_launch_dependents()
            cute.arch.griddepcontrol_wait()

        # Invalid token rows feed only discarded MMA outputs.
        first_row = rows_per_cta * row_tile
        vectors_per_row = low_rank // 8
        tile_vectors = rows_per_cta * vectors_per_row
        for step in cutlass.range_constexpr(cute.ceil_div(tile_vectors, THREADS)):
            vector_idx = step * THREADS + thread_id
            tile_row = vector_idx // vectors_per_row
            token = first_row + tile_row
            if (vector_idx < tile_vectors) & (token < rows):
                vector_in_row = vector_idx % vectors_per_row
                # The clamp improves B300 codegen at small M.
                token = cute.min(token, rows - 1)
                src = low_vectors[token, (None, vector_in_row)]
                dst = staged_vectors[tile_row, (None, vector_in_row)]
                cute.copy(load_atom, src, dst)
        cute.arch.cp_async_commit_group()

        stream_values = []
        for row_group in cutlass.range_constexpr(row_groups_per_cta):
            for acc_idx in cutlass.range_constexpr(4):
                tile_row = GROUP_ROWS * row_group + 2 * lane_in_group + (acc_idx & 1)
                token = cute.min(first_row + tile_row, rows - 1)
                column = stream_column + 8 * (acc_idx >> 1)
                stream_values.append(Float32(inputs[token, column]))
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        accumulators = []
        for _row_group in cutlass.range_constexpr(row_groups_per_cta):
            acc = cute.make_rmem_tensor(4, Float32)
            acc.fill(0.0)
            accumulators.append(acc)
        for k_tile in cutlass.range_constexpr(num_k_tiles):
            for row_group in cutlass.range_constexpr(row_groups_per_cta):
                tile_row = GROUP_ROWS * row_group + lane_group
                vector_in_row = k_tile * 4 + lane_in_group
                low_vector = cute.make_rmem_tensor(8, dtype)
                src = staged_vectors[tile_row, (None, vector_in_row)]
                cute.copy(load_128b, src, low_vector)
                for k_half in cutlass.range_constexpr(2):
                    weight_fragment = cute.make_rmem_tensor(8, dtype)
                    pairs = mma_weights[None, k_half, k_tile]
                    cute.copy(copy_bf16_pair, pairs, weight_fragment)
                    low_fragment = cute.make_tensor(low_vector.iterator + 4 * k_half, 4)
                    acc = accumulators[row_group]
                    cute.mma_atom_call(mma, acc, weight_fragment, low_fragment, acc)
        cute.arch.sync_threads()

        for row_group in cutlass.range_constexpr(row_groups_per_cta):
            for acc_idx in cutlass.range_constexpr(4):
                tile_row = GROUP_ROWS * row_group + 2 * lane_in_group + (acc_idx & 1)
                column = lane_group + 8 * (acc_idx >> 1)
                gate = cute.math.rcp(
                    1.0 + cute.math.exp(-accumulators[row_group][acc_idx]), approx=True
                )
                gated_values[stream_id, tile_row, column] = (
                    gate * stream_values[4 * row_group + acc_idx]
                )
        cute.arch.sync_threads()

        # Stream mean in stream order: ((((m0 + m1) + m2) + m3) / 4).
        tile_elements = rows_per_cta * COLUMNS
        for step in cutlass.range_constexpr(cute.ceil_div(tile_elements, THREADS)):
            element_idx = step * THREADS + thread_id
            if element_idx < tile_elements:
                tile_row = element_idx // COLUMNS
                column = element_idx % COLUMNS
                row = first_row + tile_row
                if row < rows:
                    total = gated_values[0, tile_row, column]
                    for stream in cutlass.range_constexpr(1, STREAMS):
                        total += gated_values[stream, tile_row, column]
                    outputs[row, first_column + column] = dtype(total * (1.0 / STREAMS))


class HcUpGateMixKernel(VllmCuTeDSLJitKernel[CompileKey]):
    @staticmethod
    def kernel(key: CompileKey) -> HcUpGateMix:
        hidden, low_rank, row_groups_per_cta, _, device = key
        capability = current_platform.get_device_capability(device)
        use_pdl = capability is not None and capability.major >= 9
        return HcUpGateMix(hidden, low_rank, row_groups_per_cta, use_pdl)

    def get_warmup_keys(
        self, hidden: int, rank: int, max_m: int, dtype: torch.dtype, device: int
    ) -> list[CompileKey]:
        return [
            (hidden, rank, row_groups_per_cta, dtype, device)
            for row_groups_per_cta in range(1, (max_m + 15) // 16 + 1)
        ]

    def warmup_inputs(self, key: CompileKey) -> tuple[Any, ...]:
        hidden, rank, _, dtype, _ = key
        dtype = _DTYPES[dtype]
        rows = cute.sym_int()
        width = STREAMS * hidden
        low_stride = (cute.sym_int(divisibility=8), 1)
        return (
            make_fake_tensor(dtype, (rows, rank), low_stride, assumed_align=16),
            make_fake_tensor(dtype, (rows, width), (width, 1), assumed_align=2),
            make_fake_tensor(dtype, (width, rank), (rank, 1), assumed_align=16),
            make_fake_tensor(dtype, (rows, hidden), (hidden, 1), assumed_align=16),
        )

    def compile(self, key: CompileKey) -> None:
        with torch.cuda.device(key[-1]):
            super().compile(key)

    @kernel_launcher
    def __call__(
        self, low: torch.Tensor, xn: torch.Tensor, w_up: torch.Tensor
    ) -> CuTeDSLLaunchSpec[CompileKey]:
        """`mean_s(sigmoid(low @ w_up_s.T) * xn_s)` over the four streams.

        low: `[M, rank]` with unit column stride and a row stride that is a
        multiple of 8 (a column view of the down projection's output);
        xn: contiguous `[M, 4 * hidden]`; w_up: contiguous `[4 * hidden, rank]`.
        """
        rows, rank = low.shape
        assert 1 <= rows <= MAX_ROWS
        assert low.stride(1) == 1 and low.stride(0) % 8 == 0
        assert xn.is_contiguous() and w_up.is_contiguous()
        hidden = xn.shape[1] // STREAMS
        out = xn.new_empty(rows, hidden)
        return (
            (hidden, rank, (rows + 15) // 16, low.dtype, low.get_device()),
            (low, xn, w_up, out),
            out,
        )


hc_up_gate_mix = HcUpGateMixKernel()
