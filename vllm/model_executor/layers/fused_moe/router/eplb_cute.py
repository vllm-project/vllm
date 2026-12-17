# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Map single-replica expert IDs and combine load updates within each CTA."""

from functools import cache

import cutlass
import cutlass.cute as cute
import torch
from cutlass import Int32, Int64, Uint8


def _elem(dtype, addr):
    return cute.make_tensor(
        cute.make_ptr(dtype, addr, cute.AddressSpace.gmem), cute.make_layout(1)
    )


@cache
def _compile_kernel(num_experts: int, top_k: int):
    threads, span = 128, 512

    @cute.kernel
    def route(
        load: cute.Tensor,
        ids: Int64,
        mapping: Int64,
        out: Int64,
        record: Int64,
        limit: Int64,
        n: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        smem = cutlass.memory.SmemAllocator()
        hist = smem.allocate_tensor(Int32, cute.make_layout(num_experts), 16)
        enabled = _elem(Uint8, record)[0] != Uint8(0)
        valid_rows = _elem(Int32, limit)[0] if limit != Int64(0) else n
        for j in cutlass.range_constexpr(num_experts // threads):
            hist[tid + j * threads] = Int32(0)
        cute.arch.sync_threads()
        for j in cutlass.range_constexpr(2):
            pos = bid * span + (tid + j * threads) * 2
            token = pos // top_k
            if token < n:
                for lane in cutlass.range_constexpr(2):
                    off = Int64(pos + lane) * Int64(4)
                    logical = _elem(Int32, ids + off)[0]
                    phys = Int64(-1)
                    if (logical >= 0) & (logical < num_experts):
                        phys = _elem(Int64, mapping + Int64(logical) * Int64(8))[0]
                    _elem(Int32, out + off)[0] = Int32(phys)
                    if (
                        enabled
                        & (token < valid_rows)
                        & (phys >= 0)
                        & (phys < num_experts)
                    ):
                        cute.arch.atomic_add(
                            hist.iterator + Int32(phys),
                            Int32(1),
                            sem="relaxed",
                            scope="cta",
                        )
        cute.arch.sync_threads()
        for j in cutlass.range_constexpr(num_experts // threads):
            idx = tid + j * threads
            count = hist[idx]
            if count != Int32(0):
                cute.arch.atomic_add(
                    load.iterator + idx, count, sem="relaxed", scope="gpu"
                )

    @cute.jit
    def entry(
        load: cute.Tensor,
        ids: Int64,
        mapping: Int64,
        out: Int64,
        record: Int64,
        limit: Int64,
        n: Int32,
        stream,
    ):
        route(load, ids, mapping, out, record, limit, n).launch(
            grid=((n * top_k + span - 1) // span, 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    return cute.compile(
        entry,
        cute.runtime.make_fake_tensor(
            Int32, (num_experts,), stride=(1,), assumed_align=4
        ),
        *[Int64(0) for _ in range(5)],
        Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )


def map_and_record(
    ids: torch.Tensor,
    mapping: torch.Tensor,
    out: torch.Tensor,
    load: torch.Tensor,
    record: torch.Tensor,
    limit: torch.Tensor | None,
) -> None:
    n, top_k = ids.shape
    _compile_kernel(mapping.shape[0], top_k)(
        load,
        ids.data_ptr(),
        mapping.data_ptr(),
        out.data_ptr(),
        record.data_ptr(),
        0 if limit is None else limit.data_ptr(),
        n,
    )
