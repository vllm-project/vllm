# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for CUDA kernels in cache_kernels.cu."""

import pytest
import torch

try:
    from vllm import _custom_ops as ops
except ImportError:
    pytest.skip(
        "Could not import vllm._custom_ops. (pip install -e .)", allow_module_level=True
    )


@pytest.mark.skipif(torch.accelerator.device_count() < 1, reason="Need CUDA device")
def test_gather_cache_oob():
    """Tests for OOB read in gather_and_maybe_dequant_cache (Issue #27909).
    This test constructs a boundary case identified in the issue where
    seq_starts causes the block_table offset to read out of bounds.
    """
    block_size = 64
    # The kernel only supports the MLA entry sizes.
    entry_size = 576

    block_table = torch.tensor([[1, 2]], dtype=torch.int32, device="cuda")

    # This will result in offset = 128 / block_size = 128 / 64 = 2
    # This will cause the kernel to try to read from
    # block_table[0, 2], but its size is only 2.
    seq_starts = torch.tensor([128], dtype=torch.int32, device="cuda")

    seq_len = 65
    cu_seq_lens = torch.tensor([0, seq_len], dtype=torch.int32, device="cuda")
    token_to_seq = torch.zeros(seq_len, dtype=torch.int32, device="cuda")

    # src_cache: [num_blocks, block_size, entry_size]
    num_blocks = 5
    src_cache = torch.randn(
        (num_blocks, block_size, entry_size), dtype=torch.float16, device="cuda"
    )

    dst = torch.empty((seq_len, entry_size), dtype=torch.float16, device="cuda")

    scale = torch.tensor([1.0], dtype=torch.float32, device="cuda")

    # Calling the C++ function gather_and_maybe_dequant_cache
    ops.gather_and_maybe_dequant_cache(
        src_cache,
        dst,
        block_table,
        cu_seq_lens,
        token_to_seq,
        seq_len,
        "auto",  # kv_cache_dtype
        scale,
        seq_starts,
    )

    torch.accelerator.synchronize()
    assert True


@pytest.mark.skipif(torch.accelerator.device_count() < 1, reason="Need CUDA device")
@pytest.mark.parametrize("row_stride", [256, 130, 129])
@pytest.mark.parametrize("scale_fmt", ["ue8m0", "mxfp8"])
def test_indexer_k_quant_and_cache_strided_k(row_stride: int, scale_fmt: str):
    """Strided k views (both 8-byte aligned and unaligned row strides) must
    quantize identically to a contiguous copy without cross-row corruption."""
    torch.manual_seed(0)
    num_tokens = 16
    head_dim = 128
    quant_block_size = 128
    cache_stride = head_dim + head_dim * 4 // quant_block_size

    k_full = torch.randn(
        num_tokens, row_stride, device="cuda", dtype=torch.bfloat16
    )
    k_strided = k_full[:, :head_dim]
    k_contig = k_strided.contiguous()
    slots = torch.arange(num_tokens, device="cuda", dtype=torch.int64)

    kv_ref = torch.zeros(2, 16, cache_stride, device="cuda", dtype=torch.uint8)
    kv_str = torch.zeros_like(kv_ref)
    ops.indexer_k_quant_and_cache(
        k_contig, kv_ref, slots, quant_block_size, scale_fmt
    )
    ops.indexer_k_quant_and_cache(
        k_strided, kv_str, slots, quant_block_size, scale_fmt
    )
    torch.accelerator.synchronize()
    assert torch.equal(kv_ref, kv_str)


@pytest.mark.skipif(torch.accelerator.device_count() < 1, reason="Need CUDA device")
@pytest.mark.parametrize("storage_offset", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_indexer_k_quant_and_cache_unaligned_k(
    storage_offset: int, dtype: torch.dtype
):
    """Contiguous views whose data_ptr is not 8-byte aligned must fall back to
    scalar loads instead of faulting with misaligned address."""
    torch.manual_seed(0)
    num_tokens = 16
    head_dim = 128
    quant_block_size = 128
    cache_stride = head_dim + head_dim * 4 // quant_block_size

    buf = torch.randn(
        num_tokens * head_dim + storage_offset, device="cuda", dtype=dtype
    )
    k_unaligned = buf[storage_offset:].view(num_tokens, head_dim)
    assert k_unaligned.is_contiguous()
    assert k_unaligned.data_ptr() % 8 != 0
    k_aligned = k_unaligned.clone()
    assert k_aligned.data_ptr() % 8 == 0
    slots = torch.arange(num_tokens, device="cuda", dtype=torch.int64)

    kv_ref = torch.zeros(2, 16, cache_stride, device="cuda", dtype=torch.uint8)
    kv_out = torch.zeros_like(kv_ref)
    ops.indexer_k_quant_and_cache(
        k_aligned, kv_ref, slots, quant_block_size, "ue8m0"
    )
    ops.indexer_k_quant_and_cache(
        k_unaligned, kv_out, slots, quant_block_size, "ue8m0"
    )
    torch.accelerator.synchronize()
    assert torch.equal(kv_ref, kv_out)


@pytest.mark.skipif(torch.accelerator.device_count() < 1, reason="Need CUDA device")
def test_indexer_k_quant_and_cache_padded_k_and_validation():
    """CUDA-graph padded k (k.size(0) > slot_mapping.size(0)) must only process
    slot_mapping.size(0) tokens, and invalid shapes/strides must be rejected."""
    torch.manual_seed(0)
    head_dim = 128
    quant_block_size = 128
    cache_stride = head_dim + head_dim * 4 // quant_block_size

    # Padded k must not read past slot_mapping or overwrite live slots.
    slot_backing = torch.zeros(32, device="cuda", dtype=torch.int64)
    slot_backing[:16] = torch.arange(16, device="cuda", dtype=torch.int64)
    slots_16 = slot_backing[:16]
    k_padded = torch.randn(32, head_dim, device="cuda", dtype=torch.bfloat16)

    kv_clean = torch.zeros(
        2, 16, cache_stride, device="cuda", dtype=torch.uint8
    )
    kv_padded = torch.zeros_like(kv_clean)
    ops.indexer_k_quant_and_cache(
        k_padded[:16], kv_clean, slots_16, quant_block_size, "ue8m0"
    )
    ops.indexer_k_quant_and_cache(
        k_padded, kv_padded, slots_16, quant_block_size, "ue8m0"
    )
    torch.accelerator.synchronize()
    assert torch.equal(kv_clean, kv_padded)

    # Empty slot_mapping with padded k is a clean no-op.
    kv_empty = torch.full(
        (2, 16, cache_stride), 0x5A, device="cuda", dtype=torch.uint8
    )
    ops.indexer_k_quant_and_cache(
        k_padded,
        kv_empty,
        torch.empty(0, device="cuda", dtype=torch.int64),
        quant_block_size,
        "ue8m0",
    )
    torch.accelerator.synchronize()
    assert (kv_empty == 0x5A).all()

    # Invalid inputs raise RuntimeError.
    with pytest.raises(RuntimeError):
        ops.indexer_k_quant_and_cache(
            k_padded[:8], kv_clean, slots_16, quant_block_size, "ue8m0"
        )
    with pytest.raises(RuntimeError):
        ops.indexer_k_quant_and_cache(
            torch.randn(16, 256, device="cuda", dtype=torch.bfloat16)[:, ::2],
            kv_clean,
            slots_16,
            quant_block_size,
            "ue8m0",
        )
    with pytest.raises(RuntimeError):
        ops.indexer_k_quant_and_cache(
            k_padded[:16],
            kv_clean,
            torch.arange(32, device="cuda", dtype=torch.int64)[::2],
            quant_block_size,
            "ue8m0",
        )
    with pytest.raises(RuntimeError):
        ops.indexer_k_quant_and_cache(
            k_padded[:16],
            kv_clean,
            slots_16.view(4, 4),
            quant_block_size,
            "ue8m0",
        )


if __name__ == "__main__":
    pytest.main([__file__])
