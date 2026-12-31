# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit test for the Triton `swap_blocks_batch` fast-path kernel."""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.kv_offload.cpu.platforms.cuda import (
    MIN_N_LARGE_PAGE,
    swap_blocks_batch,
)


def _addrs(buffers: list[torch.Tensor]) -> torch.Tensor:
    return torch.tensor([b.data_ptr() for b in buffers], dtype=torch.int64)


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Triton swap fast path requires CUDA"
)
def test_triton_swap_copies_source_bytes():
    # 8-byte-aligned, sub-threshold sizes covering 8 KiB chunk boundaries and
    # odd tail-mask lengths, with enough descriptors to take the Triton path.
    sizes = [8, 4096, 8192, 8200, 16384, 4088] * 8
    src = [torch.randint(256, (s,), dtype=torch.uint8, device="cuda") for s in sizes]
    dst = [torch.zeros_like(s) for s in src]
    sizes_t = torch.tensor(sizes, dtype=torch.int64)

    swap_blocks_batch(_addrs(src), _addrs(dst), sizes_t.clone(), bytes_per_chunk=8192)
    torch.accelerator.synchronize()

    for s, t in zip(src, dst):
        assert torch.equal(t, s)  # kernel copied the source bytes verbatim


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Triton swap fast path requires CUDA"
)
@pytest.mark.parametrize("page_bytes", [32768, 65536])
def test_triton_swap_whole_block_pages(page_bytes: int):
    # Whole-block load pages routed to Triton by the selector: many pages per
    # batch, covering kernel chunking and the end-of-batch tail.
    num_pages = 1024
    src = torch.randint(
        1, 250, (num_pages * page_bytes,), dtype=torch.uint8, device="cuda"
    )
    dst = torch.zeros_like(src)
    offsets = torch.arange(num_pages, dtype=torch.int64) * page_bytes
    sizes_t = torch.full((num_pages,), page_bytes, dtype=torch.int64)

    swap_blocks_batch(
        offsets + src.data_ptr(),
        offsets + dst.data_ptr(),
        sizes_t.clone(),
        bytes_per_chunk=8192,
        min_ops=MIN_N_LARGE_PAGE,
    )
    torch.accelerator.synchronize()

    assert torch.equal(dst, src)


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="Triton swap fast path requires CUDA"
)
def test_triton_swap_handles_small_batches_via_dma():
    # Batches below min_ops fall back to the DMA op; the copy must still be
    # correct, including an empty batch.
    src = [
        torch.randint(1, 250, (4096,), dtype=torch.uint8, device="cuda")
        for _ in range(4)
    ]
    dst = [torch.zeros_like(s) for s in src]
    swap_blocks_batch(
        _addrs(src),
        _addrs(dst),
        torch.full((len(src),), 4096, dtype=torch.int64),
        bytes_per_chunk=4096,
        min_ops=16,
    )
    torch.accelerator.synchronize()
    for s, t in zip(src, dst):
        assert torch.equal(t, s)

    empty = torch.zeros(0, dtype=torch.int64)
    swap_blocks_batch(empty, empty, empty, bytes_per_chunk=4096)
