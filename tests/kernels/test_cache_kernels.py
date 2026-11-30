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


if __name__ == "__main__":
    pytest.main([__file__])


@pytest.mark.skipif(torch.accelerator.device_count() < 1, reason="Need CUDA device")
def test_concat_and_cache_mla_rope_fused_slot_oob():
    """Issue #70761 follow-up: an OOB slot_mapping in the fused MLA rope
    kernel used to write outside the cache tensor. The kernel now skips
    those tokens entirely."""
    num_blocks, block_size, num_q_heads = 4, 8, 2
    kv_lora_rank, rot_dim = 16, 8
    entry = kv_lora_rank + rot_dim
    num_slots = num_blocks * block_size
    cache_elems = num_blocks * block_size * entry

    # Flat buffer with a sentinel flank right after the cache region
    # (an unguarded slot==num_slots write lands past the end).
    flank = torch.full((cache_elems + 64,), 777.0, dtype=torch.float32,
                       device="cuda")
    kv_cache = flank[:cache_elems].view(num_blocks, block_size, entry)
    q_pe = torch.randn((2, num_q_heads, rot_dim), dtype=torch.float32,
                       device="cuda")
    k_pe = torch.randn((2, rot_dim), dtype=torch.float32, device="cuda")
    kv_c = torch.randn((2, kv_lora_rank), dtype=torch.float32, device="cuda")
    cos_sin_cache = torch.randn((16, rot_dim), dtype=torch.float32,
                                device="cuda")
    positions = torch.tensor([0, 1], dtype=torch.int64, device="cuda")
    # Token 0: valid slot; token 1: one past the last valid slot.
    slot_mapping = torch.tensor([0, num_slots], dtype=torch.int64,
                                device="cuda")
    scale = torch.tensor([1.0], dtype=torch.float32, device="cuda")

    ops.concat_and_cache_mla_rope_fused(
        positions, q_pe, k_pe, kv_c, cos_sin_cache, True, slot_mapping,
        kv_cache, "auto", scale)
    torch.accelerator.synchronize()

    # The valid token landed in the cache (NOPE part = kv_c, linear).
    assert torch.equal(kv_cache[0, 0, :kv_lora_rank], kv_c[0])
    # The OOB token did not write past the cache tensor.
    assert (flank[cache_elems:] == 777.0).all()
