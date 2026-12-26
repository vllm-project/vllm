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
def test_reshape_and_cache_flash_slot_oob():
    """Issue #70761: slot_mapping beyond num_blocks * block_size used to
    write outside the cache tensor. The kernel now skips those tokens."""
    num_blocks, block_size, num_heads, head_size = 4, 8, 2, 16
    num_slots = num_blocks * block_size
    cache_elems = num_blocks * block_size * num_heads * head_size

    # Flat buffer with a sentinel flank right after the cache region
    # (an unguarded slot==num_slots write lands 32 elems past the end).
    flank = torch.full((cache_elems + 64,), 777.0, dtype=torch.float16, device="cuda")
    key_cache = flank[:cache_elems].view(num_blocks, block_size, num_heads, head_size)
    value_cache = torch.zeros(
        (num_blocks, block_size, num_heads, head_size),
        dtype=torch.float16,
        device="cuda",
    )
    key = torch.randn((2, num_heads, head_size), dtype=torch.float16, device="cuda")
    value = torch.randn_like(key)
    # Token 0: valid slot; token 1: one past the last valid slot.
    slot_mapping = torch.tensor([0, num_slots], dtype=torch.int64, device="cuda")
    k_scale = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    v_scale = torch.tensor([1.0], dtype=torch.float32, device="cuda")

    ops.reshape_and_cache_flash(
        key, value, key_cache, value_cache, slot_mapping, "auto", k_scale, v_scale
    )
    torch.accelerator.synchronize()

    # The valid token landed in the cache.
    assert torch.equal(key_cache[0, 0], key[0])
    # The OOB token did not write past the cache tensor.
    assert (flank[cache_elems:] == 777.0).all()


@pytest.mark.skipif(torch.accelerator.device_count() < 1, reason="Need CUDA device")
def test_cp_gather_cache_block_table_oob():
    """Issue #70761: an out-of-range block_table page id used to read past
    the cache buffer into dst. The kernel now skips those pages."""
    num_blocks, block_size, entry = 4, 16, 512
    total_tokens = 2 * block_size

    src_cache = torch.randn(
        (num_blocks, block_size, entry), dtype=torch.float16, device="cuda"
    )
    # Sentinel pre-fill: skipped rows must stay sentinel (fresh device
    # memory is often zero, which would mask an unguarded OOB read).
    dst = torch.full((total_tokens, entry), 777.0, dtype=torch.float16, device="cuda")
    # Page 0 is valid; page `num_blocks` is one past the last valid page.
    block_table = torch.tensor([[0, num_blocks]], dtype=torch.int32, device="cuda")
    cu_seq_lens = torch.tensor([0, total_tokens], dtype=torch.int32, device="cuda")

    ops.cp_gather_cache(src_cache, dst, block_table, cu_seq_lens, 1)
    torch.accelerator.synchronize()

    # The valid page was gathered.
    assert torch.equal(dst[:block_size], src_cache[0])
    # The OOB page was skipped: rows stay sentinel instead of OOB memory.
    assert (dst[block_size:] == 777.0).all()


@pytest.mark.skipif(torch.accelerator.device_count() < 1, reason="Need CUDA device")
def test_gather_and_maybe_dequant_cache_page_id_oob():
    """Issue #70761: an out-of-range block_table page id used to read past
    the cache buffer. The kernel now skips the page."""
    num_blocks, block_size, entry = 4, 64, 576
    seq_len = block_size + 1  # spans two pages

    src_cache = torch.randn(
        (num_blocks, block_size, entry), dtype=torch.float16, device="cuda"
    )
    # Sentinel pre-fill: skipped rows must stay sentinel (fresh device
    # memory is often zero, which would mask an unguarded OOB read).
    dst = torch.full((seq_len, entry), 777.0, dtype=torch.float16, device="cuda")
    # Page 1 is valid; page `num_blocks` is one past the last valid page.
    block_table = torch.tensor([[1, num_blocks]], dtype=torch.int32, device="cuda")
    cu_seq_lens = torch.tensor([0, seq_len], dtype=torch.int32, device="cuda")
    token_to_seq = torch.zeros(seq_len, dtype=torch.int32, device="cuda")
    scale = torch.tensor([1.0], dtype=torch.float32, device="cuda")

    ops.gather_and_maybe_dequant_cache(
        src_cache,
        dst,
        block_table,
        cu_seq_lens,
        token_to_seq,
        seq_len,
        "auto",
        scale,
        None,
    )
    torch.accelerator.synchronize()

    # The valid page was gathered.
    assert torch.equal(dst[:block_size], src_cache[1])
    # The OOB page was skipped: the extra token stays sentinel.
    assert (dst[block_size:] == 777.0).all()


@pytest.mark.skipif(torch.accelerator.device_count() < 1, reason="Need CUDA device")
def test_swap_blocks_mapping_oob():
    """Issue #70761: out-of-range block_mapping ids used to memcpy outside
    the tensors. swap_blocks now raises instead."""
    num_blocks, block_elems = 4, 128
    src = torch.randn((num_blocks, block_elems), dtype=torch.float16, device="cuda")
    dst = torch.zeros_like(src)
    block_bytes = block_elems * src.element_size()

    # Control: a valid mapping still copies.
    ops.swap_blocks(src, dst, block_bytes, torch.tensor([[0, 1]], dtype=torch.int64))
    torch.accelerator.synchronize()
    assert torch.equal(dst[1], src[0])

    # One past the last valid dst block raises instead of writing OOB.
    with pytest.raises(RuntimeError, match="swap_blocks"):
        ops.swap_blocks(
            src, dst, block_bytes, torch.tensor([[0, num_blocks]], dtype=torch.int64)
        )

    # Negative ids are rejected too.
    with pytest.raises(RuntimeError, match="swap_blocks"):
        ops.swap_blocks(
            src, dst, block_bytes, torch.tensor([[-1, 0]], dtype=torch.int64)
        )

    # Validate-before-copy: a mapping with one valid row and one bad row
    # raises without copying the valid row either.
    before = dst.clone()
    with pytest.raises(RuntimeError, match="swap_blocks"):
        ops.swap_blocks(
            src,
            dst,
            block_bytes,
            torch.tensor([[0, 1], [0, num_blocks]], dtype=torch.int64),
        )
    torch.accelerator.synchronize()
    assert torch.equal(dst, before)


@pytest.mark.skipif(torch.accelerator.device_count() < 1, reason="Need CUDA device")
def test_cp_gather_cache_block_table_width_oob():
    """Issue #70761: a page whose logical block is past the request's row in
    block_table used to read the next row as a page id. It is now skipped."""
    num_blocks, block_size, entry = 4, 16, 64
    total_tokens = 2 * block_size
    src_cache = torch.full(
        (num_blocks, block_size, entry), 7, dtype=torch.uint8, device="cuda"
    )
    dst = torch.full((total_tokens, entry), 255, dtype=torch.uint8, device="cuda")
    # Row width 1 (as_strided view): the second page's logical block (1) is
    # out of width, and the entry it would read is a valid page id, so the
    # old page-id guard alone would not catch it.
    base = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
    block_table = torch.as_strided(base, (1, 1), (1, 1))
    cu_seq_lens = torch.tensor([0, total_tokens], dtype=torch.int32, device="cuda")
    ops.cp_gather_cache(src_cache, dst, block_table, cu_seq_lens, 1)
    torch.accelerator.synchronize()
    assert (dst[:block_size] == 7).all()
    assert (dst[block_size:] == 255).all()


@pytest.mark.skipif(torch.accelerator.device_count() < 1, reason="Need CUDA device")
def test_cp_gather_and_upconvert_fp8_kv_cache_page_oob():
    """Issue #70761: out-of-range and out-of-width block_table entries must
    skip the page instead of reading past the cache or the table row."""
    num_blocks, block_size, entry, out_entry = 4, 16, 656, 576
    total_tokens = 2 * block_size
    src_cache = torch.full(
        (num_blocks, block_size, entry), 0.5, dtype=torch.float8_e4m3fn, device="cuda"
    )
    workspace_starts = torch.tensor([0], dtype=torch.int32, device="cuda")

    # Page id one past the last cache block: the second page is skipped.
    dst = torch.full(
        (total_tokens, out_entry), 777.0, dtype=torch.bfloat16, device="cuda"
    )
    block_table = torch.tensor([[0, num_blocks]], dtype=torch.int32, device="cuda")
    ops.cp_gather_and_upconvert_fp8_kv_cache(
        src_cache, dst, block_table, workspace_starts, 1
    )
    torch.accelerator.synchronize()
    assert (dst[:block_size] != 777.0).all()
    assert (dst[block_size:] == 777.0).all()

    # Row width 1 (as_strided view): the second page's logical block (1) is
    # out of width, and the entry it would read is a valid page id, so the
    # old page-id guard alone would not catch it.
    dst = torch.full(
        (total_tokens, out_entry), 777.0, dtype=torch.bfloat16, device="cuda"
    )
    base = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
    block_table = torch.as_strided(base, (1, 1), (1, 1))
    ops.cp_gather_and_upconvert_fp8_kv_cache(
        src_cache, dst, block_table, workspace_starts, 1
    )
    torch.accelerator.synchronize()
    assert (dst[:block_size] != 777.0).all()
    assert (dst[block_size:] == 777.0).all()


@pytest.mark.skipif(torch.accelerator.device_count() < 1, reason="Need CUDA device")
def test_cp_gather_indexer_k_quant_block_table_oob():
    """Issue #70761: out-of-range page ids and logical blocks past the
    request's block_table row must skip the token instead of reading OOB."""
    num_blocks, block_size, head_dim, quant_group = 4, 16, 256, 16
    num_tokens = 2 * block_size
    # k region (block_size * head_dim bytes) followed by one f32 scale per
    # quant_group bytes of k data.
    row = block_size * head_dim + block_size * head_dim // quant_group * 4
    base = torch.full((num_blocks, row), 7, dtype=torch.uint8, device="cuda")
    kv_cache = torch.as_strided(
        base, (num_blocks, block_size, head_dim), (row, head_dim, 1)
    )
    cu_seq_lens = torch.tensor([0, num_tokens], dtype=torch.int32, device="cuda")

    # Page id one past the last cache block: tokens 16..31 are skipped.
    dst_k = torch.full((num_tokens, head_dim), 255, dtype=torch.uint8, device="cuda")
    dst_scale = torch.full(
        (num_tokens, head_dim // 4), 777.0, dtype=torch.float32, device="cuda"
    )
    block_table = torch.tensor([[0, num_blocks]], dtype=torch.int32, device="cuda")
    ops.cp_gather_indexer_k_quant_cache(
        kv_cache, dst_k, dst_scale, block_table, cu_seq_lens
    )
    torch.accelerator.synchronize()
    assert (dst_k[:block_size] == 7).all()
    assert (dst_k[block_size:] == 255).all()
    # The kernel writes one f32 scale per token at flat index token * 16,
    # so only tokens 0..15 (flat indices 0..255) may be written.
    assert (dst_scale.view(-1)[:256] != 777.0).any()
    assert (dst_scale.view(-1)[256:] == 777.0).all()

    # Row width 1 (as_strided view): the second page's logical block (1) is
    # out of width, and the entry it would read is a valid page id, so the
    # old page-id guard alone would not catch it.
    dst_k = torch.full((num_tokens, head_dim), 255, dtype=torch.uint8, device="cuda")
    dst_scale = torch.full(
        (num_tokens, head_dim // 4), 777.0, dtype=torch.float32, device="cuda"
    )
    base = torch.tensor([[0, 1]], dtype=torch.int32, device="cuda")
    block_table = torch.as_strided(base, (1, 1), (1, 1))
    ops.cp_gather_indexer_k_quant_cache(
        kv_cache, dst_k, dst_scale, block_table, cu_seq_lens
    )
    torch.accelerator.synchronize()
    assert (dst_k[:block_size] == 7).all()
    assert (dst_k[block_size:] == 255).all()


@pytest.mark.skipif(torch.accelerator.device_count() < 1, reason="Need CUDA device")
def test_reshape_and_cache_slot_oob():
    """Issue #70761 (classic path): an out-of-range slot in
    reshape_and_cache used to write outside the cache tensors. The kernel
    now skips those tokens."""
    num_blocks, block_size, num_heads, head_size = 4, 8, 2, 16
    x = 8
    num_slots = num_blocks * block_size
    h_block_count = head_size // x
    cache_elems = num_blocks * num_heads * h_block_count * block_size * x

    # Classic layout: key_cache [nb, nh, head_size/x, block_size, x] as a
    # flat buffer with a sentinel flank (an unguarded slot==num_slots write
    # lands at block num_blocks, right past the end), value_cache separate.
    flank = torch.full((cache_elems + 64,), 777.0, dtype=torch.float16, device="cuda")
    key_cache = flank[:cache_elems].view(
        num_blocks, num_heads, h_block_count, block_size, x
    )
    value_cache = torch.zeros(
        (num_blocks, num_heads, head_size, block_size),
        dtype=torch.float16,
        device="cuda",
    )
    key = torch.randn((2, num_heads, head_size), dtype=torch.float16, device="cuda")
    value = torch.randn_like(key)
    slot_mapping = torch.tensor([0, num_slots], dtype=torch.int64, device="cuda")
    k_scale = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    v_scale = torch.tensor([1.0], dtype=torch.float32, device="cuda")

    ops.reshape_and_cache(
        key, value, key_cache, value_cache, slot_mapping, "auto", k_scale, v_scale
    )
    torch.accelerator.synchronize()

    assert torch.equal(key_cache[0, :, :, 0, :].reshape(num_heads, head_size), key[0])
    assert torch.equal(value_cache[0, :, :, 0], value[0])
    assert (flank[cache_elems:] == 777.0).all()


@pytest.mark.skipif(torch.accelerator.device_count() < 1, reason="Need CUDA device")
def test_reshape_and_cache_flash_slot_oob_asym():
    """Issue #70761 (flash path, v_head_size != head_size): same slot
    bound check on the asymmetric-width branch of the unified kernel."""
    num_blocks, block_size, num_heads = 4, 8, 2
    head_size, v_head_size = 16, 8
    content = head_size + v_head_size
    num_slots = num_blocks * block_size
    cache_elems = num_blocks * block_size * num_heads * content

    # K and V caches must share block/page/head strides, so split them out
    # of one packed buffer (same construction as the upstream asym tests).
    # The sentinel flank sits right after the packed buffer: an unguarded
    # slot==num_slots write lands at block num_blocks' first element.
    flank = torch.full((cache_elems + 64,), 777.0, dtype=torch.float16, device="cuda")
    packed = flank[:cache_elems].view(num_blocks, num_heads, block_size, content)
    key_cache, value_cache = packed.transpose(1, 2).split(
        [head_size, v_head_size], dim=-1
    )
    key = torch.randn((2, num_heads, head_size), dtype=torch.float16, device="cuda")
    value = torch.randn((2, num_heads, v_head_size), dtype=torch.float16, device="cuda")
    slot_mapping = torch.tensor([0, num_slots], dtype=torch.int64, device="cuda")
    k_scale = torch.tensor([1.0], dtype=torch.float32, device="cuda")
    v_scale = torch.tensor([1.0], dtype=torch.float32, device="cuda")

    ops.reshape_and_cache_flash(
        key, value, key_cache, value_cache, slot_mapping, "auto", k_scale, v_scale
    )
    torch.accelerator.synchronize()

    assert torch.equal(key_cache[0, 0], key[0])
    assert torch.equal(value_cache[0, 0], value[0])
    assert (flank[cache_elems:] == 777.0).all()


@pytest.mark.skipif(torch.accelerator.device_count() < 1, reason="Need CUDA device")
def test_concat_and_cache_mla_slot_oob():
    """Issue #70761: concat_and_cache_mla with an out-of-range slot used to
    write outside the cache tensor. The kernel now skips those tokens."""
    num_blocks, block_size, kv_lora_rank, pe_dim = 4, 16, 512, 64
    entry = kv_lora_rank + pe_dim
    num_slots = num_blocks * block_size
    cache_elems = num_blocks * block_size * entry

    flank = torch.full((cache_elems + 64,), 777.0, dtype=torch.bfloat16, device="cuda")
    kv_cache = flank[:cache_elems].view(num_blocks, block_size, entry)
    kv_c = torch.randn((2, kv_lora_rank), dtype=torch.bfloat16, device="cuda")
    k_pe = torch.randn((2, pe_dim), dtype=torch.bfloat16, device="cuda")
    slot_mapping = torch.tensor([0, num_slots], dtype=torch.int64, device="cuda")
    scale = torch.tensor([1.0], dtype=torch.float32, device="cuda")

    ops.concat_and_cache_mla(kv_c, k_pe, kv_cache, slot_mapping, "auto", scale)
    torch.accelerator.synchronize()

    assert torch.equal(kv_cache[0, 0, :kv_lora_rank], kv_c[0])
    assert torch.equal(kv_cache[0, 0, kv_lora_rank:], k_pe[0])
    assert (flank[cache_elems:] == 777.0).all()


@pytest.mark.skipif(torch.accelerator.device_count() < 1, reason="Need CUDA device")
def test_concat_and_cache_ds_mla_slot_oob():
    """Issue #70761 (fp8_ds_mla path): same slot bound check for the
    DeepSeek-style packed uint8 MLA cache. The quantized row is asserted
    structurally (written vs untouched) since values go through fp8."""
    num_blocks, block_size, kv_lora_rank, pe_dim = 4, 16, 512, 64
    entry = kv_lora_rank + 16 + 2 * pe_dim  # 656 bytes per token row
    num_slots = num_blocks * block_size
    cache_bytes = num_blocks * block_size * entry

    flank = torch.full((cache_bytes + 64,), 255, dtype=torch.uint8, device="cuda")
    kv_cache = flank[:cache_bytes].view(num_blocks, block_size, entry)
    kv_c = torch.randn((2, kv_lora_rank), dtype=torch.bfloat16, device="cuda")
    k_pe = torch.randn((2, pe_dim), dtype=torch.bfloat16, device="cuda")
    slot_mapping = torch.tensor([0, num_slots], dtype=torch.int64, device="cuda")
    scale = torch.tensor([1.0], dtype=torch.float32, device="cuda")

    ops.concat_and_cache_mla(kv_c, k_pe, kv_cache, slot_mapping, "fp8_ds_mla", scale)
    torch.accelerator.synchronize()

    assert (kv_cache[0, 0] != 255).any()
    assert (kv_cache[1:].view(-1) == 255).all()
    assert (flank[cache_bytes:] == 255).all()


@pytest.mark.skipif(torch.accelerator.device_count() < 1, reason="Need CUDA device")
def test_indexer_k_quant_and_cache_slot_oob():
    """Issue #70761 (write path): indexer_k_quant_and_cache with an
    out-of-range slot used to quantize and write outside the cache tensor.
    The kernel now skips those tokens."""
    num_blocks, block_size, head_dim, quant_block_size = 4, 16, 128, 128
    num_slots = num_blocks * block_size
    # Each cache block row: block_size * head_dim quantized bytes followed
    # by block_size * head_dim / quant_block_size f32 scale bytes.
    row = block_size * head_dim + block_size * head_dim // quant_block_size * 4
    cache_bytes = num_blocks * row

    flank = torch.full((cache_bytes + 64,), 255, dtype=torch.uint8, device="cuda")
    kv_cache = torch.as_strided(
        flank[:cache_bytes], (num_blocks, block_size, head_dim), (row, head_dim, 1)
    )
    k = torch.randn((2, head_dim), dtype=torch.bfloat16, device="cuda")
    slot_mapping = torch.tensor([0, num_slots], dtype=torch.int64, device="cuda")

    ops.indexer_k_quant_and_cache(k, kv_cache, slot_mapping, quant_block_size, "ue8m0")
    torch.accelerator.synchronize()

    assert (kv_cache[0, 0] != 255).any()
    assert (flank[row:] == 255).all()


if __name__ == "__main__":
    pytest.main([__file__])
