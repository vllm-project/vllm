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
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_indexer_k_quant_and_cache_strided_k(
    row_stride: int, scale_fmt: str, dtype: torch.dtype
):
    """Strided k views (both 8-byte aligned and unaligned row strides, plus
    float32 which always takes the scalar-load branch) must quantize
    identically to a contiguous copy without cross-row corruption."""
    torch.manual_seed(0)
    num_tokens = 16
    head_dim = 128
    quant_block_size = 128
    cache_stride = head_dim + head_dim * 4 // quant_block_size

    k_full = torch.randn(num_tokens, row_stride, device="cuda", dtype=dtype)
    k_strided = k_full[:, :head_dim]
    k_contig = k_strided.contiguous()
    slots = torch.arange(num_tokens, device="cuda", dtype=torch.int64)

    kv_ref = torch.zeros(2, 16, cache_stride, device="cuda", dtype=torch.uint8)
    kv_str = torch.zeros_like(kv_ref)
    ops.indexer_k_quant_and_cache(k_contig, kv_ref, slots, quant_block_size, scale_fmt)
    ops.indexer_k_quant_and_cache(k_strided, kv_str, slots, quant_block_size, scale_fmt)
    torch.accelerator.synchronize()
    assert torch.equal(kv_ref, kv_str)


@pytest.mark.skipif(torch.accelerator.device_count() < 1, reason="Need CUDA device")
@pytest.mark.parametrize("scale_fmt", ["ue8m0", "mxfp8"])
def test_indexer_k_quant_and_cache_float32_matches_bfloat16(scale_fmt: str):
    """Aligned contiguous and strided float32 inputs (which always run the
    ALIGNED=false scalar-load branch) must be bitwise-identical to the
    aligned vectorized bfloat16 reference on exact bfloat16 values."""
    torch.manual_seed(0)
    num_tokens = 16
    head_dim = 128
    quant_block_size = 128
    cache_stride = head_dim + head_dim * 4 // quant_block_size

    k_bf16_full = torch.randn(num_tokens, 256, device="cuda", dtype=torch.bfloat16)
    k_bf16_contig = k_bf16_full[:, :head_dim].contiguous()
    k_fp32_contig = k_bf16_contig.float()
    k_fp32_strided = k_bf16_full.float()[:, :head_dim]
    assert k_bf16_contig.data_ptr() % 8 == 0
    assert k_fp32_contig.data_ptr() % 8 == 0
    slots = torch.arange(num_tokens, device="cuda", dtype=torch.int64)

    kv_bf16 = torch.zeros(2, 16, cache_stride, device="cuda", dtype=torch.uint8)
    kv_fp32_contig = torch.zeros_like(kv_bf16)
    kv_fp32_strided = torch.zeros_like(kv_bf16)
    ops.indexer_k_quant_and_cache(
        k_bf16_contig, kv_bf16, slots, quant_block_size, scale_fmt
    )
    ops.indexer_k_quant_and_cache(
        k_fp32_contig, kv_fp32_contig, slots, quant_block_size, scale_fmt
    )
    ops.indexer_k_quant_and_cache(
        k_fp32_strided, kv_fp32_strided, slots, quant_block_size, scale_fmt
    )
    torch.accelerator.synchronize()
    assert torch.equal(kv_bf16, kv_fp32_contig)
    assert torch.equal(kv_bf16, kv_fp32_strided)


@pytest.mark.skipif(torch.accelerator.device_count() < 1, reason="Need CUDA device")
@pytest.mark.parametrize("row_stride", [512, 258, 257])
@pytest.mark.parametrize("scale_fmt", ["ue8m0", ""])
def test_indexer_k_quant_and_cache_multiblock_row(row_stride: int, scale_fmt: str):
    """Multi-block rows (quant_block_size < head_dim) under strided k must
    compute per-block dst_scale_idx identically to contiguous k."""
    torch.manual_seed(0)
    num_tokens = 16
    head_dim = 256
    quant_block_size = 128
    block_size = 8
    num_blocks = 2
    cache_stride = head_dim + head_dim * 4 // quant_block_size

    k_full = torch.randn(num_tokens, row_stride, device="cuda", dtype=torch.bfloat16)
    # Give each quantization block a distinct scale so per-block dst_scale_idx
    # placement is verified across both blocks.
    k_full[:, quant_block_size:head_dim] *= 8.0
    k_strided = k_full[:, :head_dim]
    k_contig = k_strided.contiguous()
    slots = torch.arange(num_tokens, device="cuda", dtype=torch.int64)

    kv_ref = torch.zeros(
        num_blocks, block_size, cache_stride, device="cuda", dtype=torch.uint8
    )
    kv_str = torch.zeros_like(kv_ref)
    ops.indexer_k_quant_and_cache(k_contig, kv_ref, slots, quant_block_size, scale_fmt)
    ops.indexer_k_quant_and_cache(k_strided, kv_str, slots, quant_block_size, scale_fmt)
    torch.accelerator.synchronize()
    assert torch.equal(kv_ref, kv_str)
    # Confirm both per-block scales were written to distinct dst_scale_idx slots.
    scales = (
        kv_str.view(num_blocks, -1)[:, block_size * head_dim :]
        .contiguous()
        .view(torch.float32)
        .view(num_blocks, block_size, head_dim // quant_block_size)
    )
    assert (scales[:, :, 1] > scales[:, :, 0]).all()


@pytest.mark.skipif(torch.accelerator.device_count() < 1, reason="Need CUDA device")
@pytest.mark.parametrize(
    ("head_dim", "scale_fmt"),
    [(128, "ue8m0"), (128, "mxfp8"), (256, "ue8m0")],
)
def test_indexer_k_quant_and_cache_strided_kv_cache(head_dim: int, scale_fmt: str):
    """Unified-slot strided kv_cache views (stride(0) > size(1) * size(2))
    must match a contiguous kv_cache and leave inter-block gaps untouched."""
    torch.manual_seed(0)
    num_tokens = 24
    quant_block_size = 128
    block_size = 8
    num_blocks = 3
    cache_stride = head_dim + head_dim * 4 // quant_block_size
    block_bytes = block_size * cache_stride
    sentinel = 0x5A

    k_full = torch.randn(num_tokens, head_dim * 2, device="cuda", dtype=torch.bfloat16)
    if head_dim > quant_block_size:
        k_full[:, quant_block_size:head_dim] *= 8.0
    k_strided = k_full[:, :head_dim]
    k_contig = k_strided.contiguous()
    # Span blocks 0, 1, and 2 so non-zero block_idx * cache_block_stride is
    # exercised for both quantized values and scales.
    slots = torch.arange(num_tokens, device="cuda", dtype=torch.int64)

    kv_ref = torch.zeros(
        num_blocks, block_size, cache_stride, device="cuda", dtype=torch.uint8
    )
    ops.indexer_k_quant_and_cache(k_contig, kv_ref, slots, quant_block_size, scale_fmt)

    # Layout 1: extra inter-block padding bytes (unified-slot style gap).
    pad_bytes = 64
    backing_padded = torch.full(
        (num_blocks, block_bytes + pad_bytes),
        sentinel,
        device="cuda",
        dtype=torch.uint8,
    )
    kv_padded_view = backing_padded[:, :block_bytes].view(
        num_blocks, block_size, cache_stride
    )
    kv_padded_view.zero_()
    assert kv_padded_view.stride(0) > (kv_padded_view.size(1) * kv_padded_view.size(2))
    ops.indexer_k_quant_and_cache(
        k_strided, kv_padded_view, slots, quant_block_size, scale_fmt
    )

    # Layout 2: 3D backing sliced along dim 0 with step 2.
    backing_step2 = torch.full(
        (num_blocks * 2, block_size, cache_stride),
        sentinel,
        device="cuda",
        dtype=torch.uint8,
    )
    kv_step2_view = backing_step2[::2]
    kv_step2_view.zero_()
    assert kv_step2_view.stride(0) > (kv_step2_view.size(1) * kv_step2_view.size(2))
    ops.indexer_k_quant_and_cache(
        k_strided, kv_step2_view, slots, quant_block_size, scale_fmt
    )

    torch.accelerator.synchronize()
    assert torch.equal(kv_ref, kv_padded_view)
    assert (backing_padded[:, block_bytes:] == sentinel).all()
    assert torch.equal(kv_ref, kv_step2_view)
    assert (backing_step2[1::2] == sentinel).all()


@pytest.mark.skipif(torch.accelerator.device_count() < 1, reason="Need CUDA device")
@pytest.mark.parametrize("storage_offset", [1, 2, 3])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_indexer_k_quant_and_cache_unaligned_k(storage_offset: int, dtype: torch.dtype):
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
    ops.indexer_k_quant_and_cache(k_aligned, kv_ref, slots, quant_block_size, "ue8m0")
    ops.indexer_k_quant_and_cache(k_unaligned, kv_out, slots, quant_block_size, "ue8m0")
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

    kv_clean = torch.zeros(2, 16, cache_stride, device="cuda", dtype=torch.uint8)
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
    kv_empty = torch.full((2, 16, cache_stride), 0x5A, device="cuda", dtype=torch.uint8)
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

    # Multi-page kv_cache page stride must be 4-byte aligned because scale
    # stores index kv_cache as 4-byte words (dst_scale_idx / 4).
    k_24 = torch.randn(24, head_dim, device="cuda", dtype=torch.bfloat16)
    slots_24 = torch.arange(24, device="cuda", dtype=torch.int64)
    kv_24_ref = torch.zeros(3, 8, cache_stride, device="cuda", dtype=torch.uint8)
    ops.indexer_k_quant_and_cache(k_24, kv_24_ref, slots_24, quant_block_size, "ue8m0")

    # 1060-byte page stride (4-byte aligned, +4-byte inter-page gap) succeeds.
    backing_1060 = torch.full((3 * 1060,), 0x5A, device="cuda", dtype=torch.uint8)
    kv_1060 = torch.as_strided(
        backing_1060, size=(3, 8, cache_stride), stride=(1060, cache_stride, 1)
    )
    kv_1060.zero_()
    ops.indexer_k_quant_and_cache(k_24, kv_1060, slots_24, quant_block_size, "ue8m0")
    torch.accelerator.synchronize()
    assert torch.equal(kv_24_ref, kv_1060)
    for page_idx in range(3):
        gap_start = page_idx * 1060 + 8 * cache_stride
        gap = backing_1060[gap_start : (page_idx + 1) * 1060]
        assert (gap == 0x5A).all()

    # 1057-byte page stride (not 4-byte aligned) must be rejected.
    backing_1057 = torch.zeros(3 * 1057, device="cuda", dtype=torch.uint8)
    kv_1057 = torch.as_strided(
        backing_1057, size=(3, 8, cache_stride), stride=(1057, cache_stride, 1)
    )
    for bad_fmt in ("ue8m0", "mxfp8"):
        with pytest.raises(RuntimeError, match="4-byte aligned"):
            ops.indexer_k_quant_and_cache(
                k_24, kv_1057, slots_24, quant_block_size, bad_fmt
            )

    # Unaligned kv_cache base pointer (offset 1 byte) must be rejected.
    backing_unaligned = torch.zeros(3 * 1056 + 4, device="cuda", dtype=torch.uint8)
    kv_unaligned_ptr = torch.as_strided(
        backing_unaligned[1:], size=(3, 8, cache_stride), stride=(1056, cache_stride, 1)
    )
    with pytest.raises(RuntimeError, match="4-byte aligned"):
        ops.indexer_k_quant_and_cache(
            k_24, kv_unaligned_ptr, slots_24, quant_block_size, "ue8m0"
        )

    # Only quant_block_size == 128 is supported (32-lane warp x VEC_SIZE=4).
    kv_q64 = torch.zeros(
        2, 16, head_dim + head_dim * 4 // 64, device="cuda", dtype=torch.uint8
    )
    with pytest.raises(RuntimeError, match="quant_block_size == 128"):
        ops.indexer_k_quant_and_cache(k_padded[:16], kv_q64, slots_16, 64, "ue8m0")
    with pytest.raises(RuntimeError, match="quant_block_size == 128"):
        ops.indexer_k_quant_and_cache(
            torch.randn(16, 256, device="cuda", dtype=torch.bfloat16),
            torch.zeros(2, 16, 256 + 4, device="cuda", dtype=torch.uint8),
            slots_16,
            256,
            "ue8m0",
        )


if __name__ == "__main__":
    pytest.main([__file__])
