# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#
# Route-major specialization of glm5next's finalize/publish kernel, which
# adapts the FlashInfer low-latency MNNVL CuTe DSL all-reduce.
#
# Copyright (c) 2026 by FlashInfer team.
# FlashInfer's NOTICE: FlashInfer / Copyright 2025-2026 NVIDIA /
# Copyright 2023-2026 FlashInfer community (https://flashinfer.ai/)

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass.cute.runtime import make_fake_compact_tensor

from vllm.models.common.ops.moe_tail_fusion.primitives import (
    ACTIVE_STAGE,
    NEXT_STAGE,
    QUAD_BF16,
    bf16x4_to_packed_u32x2,
    current_cu_stream,
    load_global_bf16_as_f32,
    load_global_u32x2,
    load_volatile_u32,
    make_fake_dynamic_compact_tensor,
    packed_u32x2_to_bf16x4,
    sanitize_negative_zero_u32x2,
    stmc_bf16x4,
    store_global_u32,
    to_cute,
    to_cute_dynamic,
)
from vllm.models.glm5next.nvidia.specialized_decode.all_reduce_norm import (
    AllReduceNorm,
)

from .moe import RouteMajorMoEOutput

THREADS = 128


class _RouteMajorPublish:
    """Reduce the local top-k routes and publish the BF16 TP partial."""

    def __init__(self, hidden, top_k, tp, rank, capacity):
        assert hidden % (QUAD_BF16 * THREADS) == 0 and top_k <= THREADS
        self.hidden = hidden
        self.top_k = top_k
        self.tp = tp
        self.rank = rank
        self.capacity = capacity
        self.ctas_per_token = hidden // (QUAD_BF16 * THREADS)

    @cute.jit
    def __call__(
        self, rows: cute.Tensor, weights: cute.Tensor, ids: cute.Tensor,
        shared: cute.Tensor, state: cute.Tensor, multicast: Int64,
        tokens: Int32, stream: cuda.CUstream,
    ):  # fmt: skip
        self.kernel(rows, weights, ids, shared, state, multicast).launch(
            grid=(tokens * self.ctas_per_token, 1, 1),
            block=(THREADS, 1, 1),
            smem=self.top_k * 8,
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self, rows: cute.Tensor, weights: cute.Tensor, ids: cute.Tensor,
        shared: cute.Tensor, state: cute.Tensor, multicast: Int64,
    ):  # fmt: skip
        block, _, _ = cute.arch.block_idx()
        tidx, _, _ = cute.arch.thread_idx()
        token = block // self.ctas_per_token
        fragment = block % self.ctas_per_token * THREADS + tidx
        route_start = Int64(token) * self.top_k
        smem = cutlass.utils.SmemAllocator()
        staged_ids = smem.allocate_array(Int32, self.top_k)
        staged_weights = smem.allocate_array(Float32, self.top_k)
        if tidx < self.top_k:
            index = route_start + tidx
            expert_id = cute.arch.load((ids.iterator + index).llvm_ptr, Int32)
            if cutlass.const_expr(weights.element_type == Float32):
                weight = cute.arch.load((weights.iterator + index).llvm_ptr, Float32)
            else:
                weight = load_global_bf16_as_f32(
                    Int64((weights.iterator + index).toint())
                )
            if expert_id < 0:
                weight = Float32(0.0)
            cute.arch.store((staged_ids + tidx).llvm_ptr, expert_id)
            cute.arch.store((staged_weights + tidx).llvm_ptr, weight)
        cute.arch.barrier()
        cute.arch.griddepcontrol_wait()

        column = Int64(fragment) * QUAD_BF16
        shared_pointer = cute.make_ptr(
            BFloat16,
            (shared.iterator + Int64(token) * self.hidden + column).llvm_ptr,
            cute.AddressSpace.gmem,
            assumed_align=8,
        )
        shared_values = packed_u32x2_to_bf16x4(load_global_u32x2(shared_pointer))
        stage = load_volatile_u32(state.iterator + NEXT_STAGE)
        inputs = cute.make_rmem_tensor(cute.make_layout((self.top_k, 2)), Uint32)
        inputs.fill(Uint32(0))
        for k in cutlass.range_constexpr(self.top_k):
            if cute.arch.load((staged_ids + k).llvm_ptr, Int32) >= 0:
                source = cute.make_ptr(
                    BFloat16,
                    (rows.iterator + (route_start + k) * self.hidden + column).llvm_ptr,
                    cute.AddressSpace.gmem,
                    assumed_align=8,
                )
                words = load_global_u32x2(source)
                inputs[k, 0], inputs[k, 1] = words[0], words[1]
        acc = cute.make_rmem_tensor(cute.make_layout((QUAD_BF16,)), Float32)
        acc.fill(Float32(0.0))
        for k in cutlass.range_constexpr(self.top_k):
            words = cute.make_rmem_tensor(cute.make_layout((2,)), Uint32)
            words[0], words[1] = inputs[k, 0], inputs[k, 1]
            value = packed_u32x2_to_bf16x4(words.load()).to(Float32)
            weight = cute.arch.load((staged_weights + k).llvm_ptr, Float32)
            acc.store(acc.load() + value * weight)
        result = (acc.load() + shared_values.to(Float32)).to(BFloat16)
        packed = sanitize_negative_zero_u32x2(bf16x4_to_packed_u32x2(result))
        offset = (
            (Int64(stage) * self.tp + self.rank) * self.capacity + Int64(token)
        ) * self.hidden + column
        stmc_bf16x4(multicast + offset * 2, packed)
        if block == 0 and tidx == 0:
            store_global_u32((state.iterator + ACTIVE_STAGE).toint(), stage)
        cute.arch.barrier()
        cute.arch.griddepcontrol_launch_dependents()


class Glm53AllReduceNorm(AllReduceNorm):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        hidden = self.hidden_size
        top_k = self.top_k
        kernel = _RouteMajorPublish(hidden, top_k, self.tp, self.rank, self.capacity)

        def dynamic(dtype, alignment, size):
            return make_fake_dynamic_compact_tensor(
                dtype, alignment=alignment, divisibility=size
            )

        with torch.accelerator.device_index(self.device.index):
            self._route_publish = {
                dtype: cute.compile(
                    kernel,
                    dynamic(BFloat16, 16, hidden),
                    dynamic(
                        Float32 if dtype == torch.float32 else BFloat16,
                        dtype.itemsize,
                        top_k,
                    ),
                    dynamic(Int32, 4, top_k),
                    dynamic(BFloat16, 16, hidden),
                    make_fake_compact_tensor(Int32, (2,), assumed_align=4),
                    Int64(0),
                    Int32(self.capacity),
                    current_cu_stream(),
                )
                for dtype in (torch.float32, torch.bfloat16)
            }

    def __call__(self, x, residual, norm_weight):
        if not isinstance(x, RouteMajorMoEOutput):
            return super().__call__(x, residual, norm_weight)
        hidden = self.hidden_size
        m = x.shared.shape[0]
        state = to_cute(self._stage_state, 4)
        self._route_publish[x.weights.dtype](
            to_cute_dynamic(x.rows.flatten(), 16, divisibility=hidden),
            to_cute_dynamic(
                x.weights.flatten(), x.weights.element_size(), divisibility=self.top_k
            ),
            to_cute_dynamic(x.expert_ids.flatten(), 4, divisibility=self.top_k),
            to_cute_dynamic(x.shared.flatten(), 16, divisibility=hidden),
            state,
            Int64(self._multicast),
            Int32(m),
            current_cu_stream(),
        )
        # publish partial sum to TP buffer in local rank
        # then norm directly with other ranks' buffer
        residual = residual.contiguous()
        residual_output = torch.empty_like(residual)
        norm_output = torch.empty_like(residual)
        self._norm(
            to_cute(self._mailbox.flatten(), 16),
            to_cute_dynamic(residual.flatten(), 16, divisibility=hidden),
            to_cute(norm_weight, 16),
            to_cute_dynamic(residual_output.flatten(), 16, divisibility=hidden),
            to_cute_dynamic(norm_output.flatten(), 16, divisibility=hidden),
            state,
            Int32(m),
            current_cu_stream(),
        )
        return norm_output, residual_output
