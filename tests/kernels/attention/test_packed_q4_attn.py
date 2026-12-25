# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the native Triton Packed Q4 KV-cache attention backend."""

import math

import pytest
import torch

from vllm.platforms import current_platform
from vllm.triton_utils import triton
from vllm.v1.attention.backends.packed_q4_attn import (
    PackedQ4AttentionBackend,
    PackedQ4AttentionImpl,
    PackedQ4Metadata,
)
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.ops.triton_packed_q4_attn import (
    packed_q4_slot_bytes,
    triton_packed_q4_decode,
    triton_packed_q4_prefill,
    triton_packed_q4_write,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVQuantMode,
    get_kv_quant_mode,
)


def _reference_quantize_kv(x: torch.Tensor) -> torch.Tensor:
    """Reference per-group-32 affine uint4 quant-dequant matching _quantize_groups."""
    orig_shape = x.shape
    g = x.float().view(-1, 32)
    lo = g.min(dim=-1).values
    hi = g.max(dim=-1).values
    span = torch.where(hi > lo, hi - lo, hi.abs())
    s = (span / 15.0).clamp(min=5.960464477539063e-8).to(torch.float16).float()
    o = (lo / s).to(torch.float16).float()
    q = torch.round(g / s[:, None] - o[:, None]).clamp(0.0, 15.0)
    y = (q + o[:, None]) * s[:, None]
    return y.view(orig_shape).to(x.dtype)


def test_backend_registration_and_spec():
    assert get_kv_quant_mode("packed_q4") == KVQuantMode.PACKED_Q4
    assert KVQuantMode.PACKED_Q4.is_packed_q4
    assert AttentionBackendEnum.PACKED_Q4.get_class() is PackedQ4AttentionBackend
    assert PackedQ4AttentionBackend.supports_kv_cache_dtype("packed_q4")
    assert not PackedQ4AttentionBackend.supports_kv_cache_dtype("auto")
    assert PackedQ4AttentionBackend.supports_head_size(64)
    assert PackedQ4AttentionBackend.supports_head_size(128)
    assert PackedQ4AttentionBackend.supports_head_size(256)
    assert not PackedQ4AttentionBackend.supports_head_size(96)

    assert packed_q4_slot_bytes(64) == 80
    assert packed_q4_slot_bytes(128) == 160
    assert packed_q4_slot_bytes(256) == 320

    spec = AttentionSpec(
        block_size=64,
        num_kv_heads=2,
        head_size=128,
        dtype=torch.uint8,
        kv_quant_mode=KVQuantMode.PACKED_Q4,
    )
    custom = PackedQ4AttentionBackend.customize_spec(spec)
    assert custom.state_content_bytes == 160
    assert custom.block_size == 64


def _run_attention_case(
    seq_lens: list[int],
    q_lens: list[int],
    num_heads: int,
    num_kv_heads: int,
    head_size: int,
    block_size: int,
    dtype: torch.dtype,
    pad_rows: int = 0,
) -> float:
    torch.manual_seed(7)
    device = torch.device("cuda")
    r = len(seq_lens)
    max_seq = max(seq_lens)
    max_q = max(q_lens)
    max_blocks = triton.cdiv(max_seq, block_size)
    total_blocks = sum(triton.cdiv(s, block_size) for s in seq_lens)
    slot_bytes = packed_q4_slot_bytes(head_size)

    perm = torch.randperm(total_blocks, dtype=torch.int32, device=device)
    table = torch.zeros(r, max_blocks, dtype=torch.int32, device=device)
    kv_cache = torch.zeros(
        total_blocks,
        num_kv_heads,
        block_size,
        slot_bytes,
        dtype=torch.uint8,
        device=device,
    )

    scale = 1.0 / math.sqrt(head_size)
    q_list, ref_list = [], []
    blk_cursor = 0

    for i, (sl, ql) in enumerate(zip(seq_lens, q_lens, strict=True)):
        nb = triton.cdiv(sl, block_size)
        pages = perm[blk_cursor : blk_cursor + nb]
        blk_cursor += nb
        table[i, :nb] = pages

        k = torch.randn(sl, num_kv_heads, head_size, dtype=dtype, device=device)
        v = torch.randn(sl, num_kv_heads, head_size, dtype=dtype, device=device)
        pos = torch.arange(sl, device=device)
        slots = pages[pos // block_size].long() * block_size + (pos % block_size)
        triton_packed_q4_write(k, v, kv_cache, slots)

        q = torch.randn(ql, num_heads, head_size, dtype=dtype, device=device)
        q_list.append(q)

        qk = _reference_quantize_kv(k).transpose(0, 1).float()
        qv = _reference_quantize_kv(v).transpose(0, 1).float()
        qq = q.transpose(0, 1).float()
        base_pos = sl - ql
        mask = torch.arange(sl, device=device)[None, :] <= torch.arange(
            base_pos, sl, device=device
        )[:, None]
        ref = torch.nn.functional.scaled_dot_product_attention(
            qq,
            qk,
            qv,
            attn_mask=mask,
            scale=scale,
            enable_gqa=(num_heads != num_kv_heads),
        ).transpose(0, 1)
        ref_list.append(ref)

    q_all = torch.cat(q_list, dim=0)
    ref_all = torch.cat(ref_list, dim=0)
    n_actual = q_all.size(0)
    if pad_rows > 0:
        pad = torch.zeros(pad_rows, num_heads, head_size, dtype=dtype, device=device)
        q_in = torch.cat([q_all, pad], dim=0)
    else:
        q_in = q_all

    starts = torch.tensor([0, *q_lens], dtype=torch.int32, device=device).cumsum(
        0, dtype=torch.int32
    )
    lens = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    out = torch.full_like(q_in, float("nan"))

    torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated()

    is_prefill = max_q > 1
    if is_prefill:
        triton_packed_q4_prefill(
            query=q_in,
            kv_cache=kv_cache,
            output=out,
            query_start_loc=starts,
            seq_lens=lens,
            block_table=table,
            scale=scale,
            max_query_len=max_q,
            max_seq_len=max_seq,
            num_actual_tokens=n_actual,
            has_decodes=any(ql == 1 for ql in q_lens),
        )
    else:
        triton_packed_q4_decode(
            query=q_in,
            kv_cache=kv_cache,
            output=out,
            query_start_loc=starts,
            seq_lens=lens,
            block_table=table,
            scale=scale,
        )
    torch.cuda.synchronize()
    extra_mb = (torch.cuda.max_memory_allocated() - base_mem) / (1024**2)

    got = out[:n_actual]
    assert not torch.isnan(got).any()
    assert not torch.isinf(got).any()
    rel_err = ((got.float() - ref_all).norm() / ref_all.norm()).item()
    assert rel_err < 0.006, f"rel_err={rel_err:.6f}"
    if not is_prefill and pad_rows > 0:
        assert torch.count_nonzero(out[n_actual:]) == 0
    return extra_mb


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="CUDA required for Triton Packed Q4 kernels"
)
@pytest.mark.parametrize("head_size", [64, 128, 256])
@pytest.mark.parametrize(
    "num_heads,num_kv_heads",
    [(16, 16), (32, 8), (32, 4), (32, 2)],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_prefill_and_decode_geometries(
    head_size: int, num_heads: int, num_kv_heads: int, dtype: torch.dtype
):
    bs = 64
    _run_attention_case(
        [97, 135], [97, 135], num_heads, num_kv_heads, head_size, bs, dtype
    )
    _run_attention_case(
        [97, 135], [1, 1], num_heads, num_kv_heads, head_size, bs, dtype, pad_rows=2
    )


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="CUDA required for Triton Packed Q4 kernels"
)
def test_mixed_prefill_decode_and_zero_buffer():
    # Large single prefill must allocate zero temporary KV gather buffer
    extra_mb = _run_attention_case([4096], [2048], 32, 2, 128, 192, torch.bfloat16)
    assert extra_mb < 0.1, f"Expected ~0 MB extra memory, got {extra_mb:.2f} MB"

    # Mixed 11 decode + 1 large chunked prefill
    _run_attention_case(
        [2048] * 11 + [2048], [1] * 11 + [2037], 32, 2, 128, 192, torch.bfloat16
    )
    # Mixed decode + short split-K prefix-hit prefill (in arbitrary order)
    _run_attention_case(
        [2048, 2048, 2048, 2048], [1, 17, 1, 191], 32, 2, 128, 192, torch.bfloat16
    )
    # More than 16 concurrent requests (r = 20)
    _run_attention_case(
        [300] * 20, [1] * 20, 32, 2, 128, 192, torch.bfloat16, pad_rows=4
    )
    # block_size = 32
    _run_attention_case([100, 140], [1, 65], 32, 8, 128, 32, torch.bfloat16)


@pytest.mark.skipif(
    not current_platform.is_cuda(), reason="CUDA required for PackedQ4AttentionImpl"
)
def test_attention_impl_end_to_end():
    device = torch.device("cuda")
    impl = PackedQ4AttentionImpl(
        num_heads=32,
        head_size=128,
        scale=128**-0.5,
        num_kv_heads=2,
        alibi_slopes=None,
        sliding_window=None,
        kv_cache_dtype="packed_q4",
    )
    block_size = 192
    kv_cache = torch.zeros(
        4, 2, block_size, packed_q4_slot_bytes(128), dtype=torch.uint8, device=device
    )
    n = 150
    q = torch.randn(n, 32, 128, dtype=torch.bfloat16, device=device)
    k = torch.randn(n, 2, 128, dtype=torch.bfloat16, device=device)
    v = torch.randn(n, 2, 128, dtype=torch.bfloat16, device=device)
    slots = torch.arange(n, dtype=torch.int64, device=device)
    impl.do_kv_cache_update(None, k, v, kv_cache, slots)

    meta = PackedQ4Metadata(
        seq_lens=torch.tensor([n], dtype=torch.int32, device=device),
        slot_mapping=slots,
        block_table=torch.tensor([[0]], dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, n], dtype=torch.int32, device=device),
        num_actual_tokens=n,
        max_query_len=n,
        max_seq_len=n,
        is_prefill=True,
        num_decodes=0,
        num_prefills=1,
    )
    out = torch.empty_like(q)
    impl.forward(None, q, k, v, kv_cache, meta, output=out)
    assert not torch.isnan(out).any()

    # Decode last token and verify consistency with prefill output
    dec_meta = PackedQ4Metadata(
        seq_lens=torch.tensor([n], dtype=torch.int32, device=device),
        slot_mapping=slots[-1:],
        block_table=torch.tensor([[0]], dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, 1], dtype=torch.int32, device=device),
        num_actual_tokens=1,
        max_query_len=1,
        max_seq_len=n,
        is_prefill=False,
        num_decodes=1,
        num_prefills=0,
    )
    dec_out = torch.empty_like(q[-1:])
    impl.forward(
        None,
        q[-1:].contiguous(),
        k[-1:],
        v[-1:],
        kv_cache,
        dec_meta,
        output=dec_out,
    )
    torch.testing.assert_close(dec_out[0], out[-1], rtol=0.015, atol=0.005)
