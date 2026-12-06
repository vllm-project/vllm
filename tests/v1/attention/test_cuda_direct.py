# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for direct CUDA driver calls and handle-launched Triton kernels."""

import ctypes

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.attention.ops import cuda_direct
from vllm.v1.attention.ops.cuda_direct import CudaDriver, Int32Table

cuda = pytest.mark.skipif(
    not (current_platform.is_cuda() and torch.cuda.is_available()),
    reason="needs a CUDA GPU",
)


def test_int32_table_writes_in_place_and_before_slots():
    driver = CudaDriver.__new__(CudaDriver)
    seen: list = []

    def batch_mem_op(stream, count, params, flags) -> int:
        ops = ctypes.cast(
            params, ctypes.POINTER(cuda_direct._MemOpParams * count)
        ).contents
        seen.append(
            (
                stream,
                [
                    (
                        op.write_value.operation,
                        op.write_value.address,
                        op.write_value.value,
                    )
                    for op in ops
                ],
            )
        )
        return 0

    driver._batch_mem_op = batch_mem_op
    tensor = torch.zeros(9, dtype=torch.int32)
    base, write = tensor.data_ptr(), CudaDriver.OP_WRITE_VALUE_32

    table = Int32Table(driver, tensor)
    table.write(5, 0, [11, 12, 13])
    assert seen == [(5, [(write, base + 4 * i, 11 + i) for i in range(3)])]
    seen.clear()
    values = [7, 0, 2**31 - 1, 9, 1]
    table.write(6, 4, values)
    assert seen == [(6, [(write, base + 4 * (4 + i), v) for i, v in enumerate(values)])]

    seen.clear()
    outside = Int32Table(driver, tensor, before=(0x7000, 0x7004))
    outside.write(8, -2, [2**32 - 1, 5, 21, 22])
    assert seen == [
        (
            8,
            [
                (write, 0x7000, 2**32 - 1),
                (write, 0x7004, 5),
                (write, base, 21),
                (write, base + 4, 22),
            ],
        )
    ]
    seen.clear()
    outside.write(8, 3, [4])
    assert seen == [(8, [(write, base + 12, 4)])]


@cuda
def test_direct_launch_matches_triton_launch():
    from tests.v1.attention import kv_ce_triton_launch as triton_ref
    from vllm.triton_utils import triton
    from vllm.v1.attention.ops import kv_ce_rows

    device, g = "cuda", torch.Generator().manual_seed(0)
    new, pad, start, dcp, interleave, per_rank = 3000, 24, 130_001, 4, 16, 1024
    restore = torch.randperm(new + pad, generator=g)[:new].to(device)
    want = torch.full((new + pad,), -1, dtype=torch.int64, device=device)
    triton_ref.stage_slots(restore, want, start, interleave, dcp, per_rank)
    k_slots = kv_ce_rows.stage_slots_kernel()
    assert k_slots is not None and k_slots.direct
    slots = torch.empty_like(want)
    stream = torch.cuda.current_stream().cuda_stream
    k_slots.driver.fill(slots.data_ptr(), 0xFF, 8 * slots.numel(), stream)
    k_slots.bind(
        restore_ptr=restore.data_ptr(),
        slots_ptr=slots.data_ptr(),
        context_start=start,
        new_rows=new,
        interleave=interleave,
        dcp_size=dcp,
        per_rank=per_rank,
    )(stream, triton.cdiv(new, kv_ce_rows.SLOT_BLOCK))
    torch.accelerator.synchronize()
    assert torch.equal(slots, want)

    entry, row = kv_ce_rows.FP8_ENTRY, kv_ce_rows.ROW_DIM
    cache = torch.randint(0, 256, (8, 16, entry), generator=g, dtype=torch.uint8).to(
        device
    )
    cache.view(-1, entry)[:, 512:528] = (
        torch.ones(128, 4).view(torch.uint8).view(128, 16).to(device)
    )
    i32 = {"dtype": torch.int32, "device": device}
    sources = torch.tensor([0, 40, 64, 100], **i32)
    targets = torch.tensor([3, 70, 120, 180], **i32)
    counts = torch.tensor([33, 0, 16, 20], **i32)
    expected = torch.zeros((220, row), dtype=torch.bfloat16, device=device)
    triton_ref.stage_rows(cache, sources, targets, counts, expected, 33)
    k_rows = kv_ce_rows.stage_rows_kernel()
    assert k_rows is not None
    region = torch.zeros_like(expected)
    k_rows.bind(
        cache_ptr=cache.data_ptr(),
        sources_ptr=sources.data_ptr(),
        targets_ptr=targets.data_ptr(),
        counts_ptr=counts.data_ptr(),
        region_ptr=region.data_ptr(),
    )(stream, triton.cdiv(33, kv_ce_rows.STAGE_ROWS), 4)
    torch.accelerator.synchronize()
    assert torch.equal(region.view(torch.int16), expected.view(torch.int16))
    assert int(expected.view(torch.int16).ne(0).sum()) > 0
