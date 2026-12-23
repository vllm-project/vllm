# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Map single-replica expert IDs and combine load updates within each CTA."""

from functools import cache

import torch

from vllm.platforms import current_platform
from vllm.utils.import_utils import has_cutedsl


def try_cute_map_and_record(
    ids: torch.Tensor,
    mapping: torch.Tensor,
    load: torch.Tensor,
    record: torch.Tensor,
    limit: torch.Tensor | None,
) -> torch.Tensor | None:
    if (
        torch.compiler.is_compiling()
        or ids.dtype != torch.int32
        or ids.ndim != 2
        or ids.shape[1] not in (6, 8)
        or ids.shape[0] == 0
        or mapping.shape not in ((256, 1), (384, 1))
        or load.shape != (mapping.shape[0],)
        or mapping.dtype != torch.int64
        or load.dtype != torch.int32
        or record.dtype != torch.bool
        or not ids.is_contiguous()
        or not mapping.is_contiguous()
        or not load.is_contiguous()
        or not ids.is_cuda
        or not current_platform.is_cuda()
        or not (ids.device == mapping.device == load.device == record.device)
        or (
            limit is not None
            and (limit.dtype != torch.int32 or limit.device != ids.device)
        )
        or not has_cutedsl()
    ):
        return None

    out = torch.empty_like(ids)
    map_and_record(ids, mapping, out, load, record, limit)
    return out


@cache
def _compile_kernel(num_experts: int, top_k: int):
    import cutlass
    import cutlass.cute as cute
    from cutlass import Int32, Int64, Uint8

    def _elem(dtype, addr):
        return cute.make_tensor(
            cute.make_ptr(dtype, addr, cute.AddressSpace.gmem), cute.make_layout(1)
        )

    @cute.kernel
    def route(
        load: cute.Tensor,
        ids: cute.Tensor,
        mapping: cute.Tensor,
        out: cute.Tensor,
        record: Int64,
        limit: Int64,
        n: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        base = bid * (2 * num_experts) + tid
        enabled = _elem(Uint8, record)[0] != Uint8(0)
        mapped = cute.make_rmem_tensor((2,), Int64)
        for i in cutlass.range_constexpr(2):
            pos = base + i * num_experts
            logical = ids[pos] if pos < n * top_k else Int32(-1)
            valid = (logical >= 0) & (logical < num_experts)
            raw = mapping[logical if valid else Int32(0)]
            mapped[i] = raw if valid else Int64(-1)
        for i in cutlass.range_constexpr(2):
            pos = base + i * num_experts
            if pos < n * top_k:
                out[pos] = Int32(mapped[i])

        # One thread per bin. The device flag is uniform across the CTA.
        smem = cutlass.memory.SmemAllocator()
        hist = smem.allocate_tensor(Int32, cute.make_layout(num_experts), 16)
        if enabled:
            valid_rows = _elem(Int32, limit)[0] if limit != Int64(0) else n
            hist[tid] = Int32(0)
            cute.arch.sync_threads()
            for i in cutlass.range_constexpr(2):
                pos = base + i * num_experts
                phys = mapped[i]
                if (pos < valid_rows * top_k) & (phys >= 0) & (phys < num_experts):
                    cute.arch.atomic_add(
                        hist.iterator + Int32(phys),
                        Int32(1),
                        sem="relaxed",
                        scope="cta",
                    )
            cute.arch.sync_threads()
            count = hist[tid]
            if count != Int32(0):
                cute.arch.atomic_add(
                    load.iterator + tid, count, sem="relaxed", scope="gpu"
                )

    @cute.jit
    def entry(
        load: cute.Tensor,
        ids: cute.Tensor,
        mapping: cute.Tensor,
        out: cute.Tensor,
        record: Int64,
        limit: Int64,
        n: Int32,
        stream,
    ):
        route(load, ids, mapping, out, record, limit, n).launch(
            grid=((n * top_k + 2 * num_experts - 1) // (2 * num_experts), 1, 1),
            block=(num_experts, 1, 1),
            stream=stream,
        )

    flat = cute.runtime.make_fake_tensor(
        Int32, (cute.sym_int(),), stride=(1,), assumed_align=4
    )
    return cute.compile(
        entry,
        cute.runtime.make_fake_tensor(
            Int32, (num_experts,), stride=(1,), assumed_align=4
        ),
        flat,
        cute.runtime.make_fake_tensor(
            Int64, (num_experts,), stride=(1,), assumed_align=8
        ),
        flat,
        Int64(0),
        Int64(0),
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
        ids.view(-1),
        mapping.view(-1),
        out.view(-1),
        record.data_ptr(),
        0 if limit is None else limit.data_ptr(),
        n,
    )
