# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit test for the Triton `swap_blocks_batch` fast-path kernel."""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.kv_offload.cpu.platforms.cuda import swap_blocks_batch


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
def test_triton_swap_packed_partial_batch_across_streams():
    # Exercise the packed (3, capacity) descriptor layout used by TorchCopyEngine
    # with a partial slice (n < capacity), 9 KiB MLA-sized pages, and two
    # streams to verify per-stream staging buffer isolation.
    sizes = [8, 4088, 8192, 9216, 16384, 18432] * 6
    n = len(sizes)
    cap = n + 16
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    pairs: list[tuple[list[torch.Tensor], list[torch.Tensor]]] = []

    for stream in streams:
        src = [
            torch.randint(256, (s,), dtype=torch.uint8, pin_memory=True) for s in sizes
        ]
        packed = torch.empty((3, cap), dtype=torch.int64, pin_memory=True)
        with torch.cuda.stream(stream):
            dst = [torch.zeros(s, dtype=torch.uint8, device="cuda") for s in sizes]
            for i, (s, d, sz) in enumerate(zip(src, dst, sizes)):
                packed[0, i] = s.data_ptr()
                packed[1, i] = d.data_ptr()
                packed[2, i] = sz
            swap_blocks_batch(
                packed[0, :n], packed[1, :n], packed[2, :n], bytes_per_chunk=8192
            )
        # Drop and immediately allocate a same-sized pinned tensor before sync
        # to verify the pinned allocator holds the previous block until copied.
        del packed
        torch.zeros((3, cap), dtype=torch.int64, pin_memory=True)
        pairs.append((src, dst))

    torch.accelerator.synchronize()
    for src, dst in pairs:
        for s, t in zip(src, dst):
            assert torch.equal(t.cpu(), s)
