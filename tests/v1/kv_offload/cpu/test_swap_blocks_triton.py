# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit test for the Triton `swap_blocks_batch` fast-path kernel."""

import pytest
import torch

from vllm import _custom_ops as ops
from vllm.platforms import current_platform
from vllm.v1.kv_offload.cpu.platforms import cuda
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


@pytest.mark.parametrize(
    ("store", "pinned", "canonical", "triton"),
    [
        (True, True, True, True),
        (False, False, True, True),
        (False, True, False, True),
        (False, True, True, False),
    ],
)
def test_large_page_dma_fallback(store, pinned, canonical, triton, monkeypatch):
    monkeypatch.setattr(cuda, "HAS_TRITON", triton)
    copy = cuda.CudaRuntime()._select_copy_fn(
        store, pinned, [cuda.THRESHOLD_BYTES], canonical_layout=canonical
    )
    assert copy is ops.swap_blocks_batch


@pytest.mark.parametrize(
    ("n_small", "n_large", "split"),
    [
        (0, cuda.MIN_SMALL_COPIES_FOR_SPLIT + 1, False),
        (cuda.MIN_SMALL_COPIES_FOR_SPLIT + 1, 0, False),
        (cuda.MIN_N - 1, 4, False),
        (cuda.MIN_N, 4, False),
        (432, 112, False),
        (864, 160, False),
        (cuda.MIN_SMALL_COPIES_FOR_SPLIT - 1, 4, False),
        (cuda.MIN_SMALL_COPIES_FOR_SPLIT, 4, True),
        (cuda.MIN_SMALL_COPIES_FOR_SPLIT + 1, 4, True),
    ],
)
def test_mixed_canonical_dispatch(n_small, n_large, split, monkeypatch):
    """Only aligned, sub-threshold copies count towards a Triton launch."""
    monkeypatch.setattr(cuda, "HAS_TRITON", True)
    copy = cuda.CudaRuntime()._select_copy_fn(
        False, True, [cuda.THRESHOLD_BYTES * 2], canonical_layout=True
    )
    sizes = torch.tensor([1024] * n_small + [cuda.THRESHOLD_BYTES] * n_large)
    src = torch.arange(1, len(sizes) + 1) * 65536
    dst = src + 4096
    if n_small and n_large:
        # The last three are small but violate a different alignment each.
        sizes[-3:] = torch.tensor([13, 24, 32])
        src[-2] += 1
        dst[-1] += 4
    batches = {}

    def record(path):
        def submit(s, d, n, is_src_access_order_any=False, **kwargs):
            assert is_src_access_order_any
            assert path not in batches
            batches[path] = torch.stack((s, d, n))

        return submit

    monkeypatch.setattr(ops, "swap_blocks_batch", record("dma"))
    monkeypatch.setattr(cuda, "swap_blocks_batch", record("triton"))
    original = torch.stack((src, dst, sizes))
    copy(src, dst, sizes, is_src_access_order_any=True)
    if not split:
        assert set(batches) == {"dma"}
        assert torch.equal(batches["dma"], original)
    else:
        assert torch.equal(batches["dma"], original[:, n_small:])
        assert torch.equal(batches["triton"], original[:, :n_small])
    assert torch.equal(torch.stack((src, dst, sizes)), original)


@pytest.mark.skipif(
    not (current_platform.is_cuda() and cuda.HAS_TRITON), reason="requires CUDA Triton"
)
def test_mixed_canonical_load_on_copy_stream():
    sizes = torch.tensor(
        [1024, 3072] * (cuda.MIN_SMALL_COPIES_FOR_SPLIT // 2) + [768 * 1024, 15]
    )
    offsets = sizes.cumsum(0) - sizes
    src = torch.randint(256, (int(sizes.sum()),), dtype=torch.uint8, pin_memory=True)
    dst = torch.empty_like(src, device="cuda")
    copy = cuda.CudaRuntime()._select_copy_fn(
        False, True, [768 * 1024], canonical_layout=True
    )
    assert copy is not ops.swap_blocks_batch
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        copy(
            offsets + src.data_ptr(),
            offsets + dst.data_ptr(),
            sizes,
            is_src_access_order_any=True,
        )
    stream.synchronize()
    assert torch.equal(dst.cpu(), src)
