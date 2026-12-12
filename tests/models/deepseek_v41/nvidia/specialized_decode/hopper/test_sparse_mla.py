# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SM90 decode attention's sparse MLA over V4 records written by vLLM's
own V4 writer (`quantize_and_insert_k_cache`):

* the reference decoder reads those records back within E4M3 rounding, the
  BF16 dims exactly;
* the CuTe DSL kernel matches the reference over them;
* on SM90, it matches FlashMLA's decode on the same caches, with the queries
  padded to 64 heads as the stock layer pads them.

The writer converts to FP8 in Triton, so SM89 or newer runs the first two.
"""

import pytest
import torch

from vllm.platforms import current_platform

from ..ampere import reference

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda() or not current_platform.has_device_capability(89),
    reason="needs an SM89-or-newer CUDA GPU",
)

DEVICE = "cuda"
BLOCK_SIZE = 64
WINDOW, TOP_K = 128, 512


@pytest.mark.skipif(
    not current_platform.is_device_capability(90), reason="needs an SM90 GPU"
)
@torch.inference_mode()
def test_sm90_h64_fused_rope_grouped_projection():
    """The grouped output feeds the stock BF16 wo_a projection directly."""
    from vllm.models.deepseek_v4.common.ops.fused_inv_rope_fp8_quant import (
        fused_inv_rope_fp8_quant,
    )
    from vllm.v1.attention.ops.flashmla import flash_mla_sparse_fwd

    ops = torch.ops._flashmla_C
    if not hasattr(ops, "sparse_prefill_h64_fused_rope"):
        pytest.skip("FlashMLA build lacks the fused H64 operator")
    torch.manual_seed(17)
    with torch.device(DEVICE):
        rows = 5
        q = torch.randn(rows, 64, 512, dtype=torch.bfloat16)
        kv = torch.randn(127, 1, 512, dtype=torch.bfloat16)
        indices = torch.randint(0, len(kv), (rows, 1, 128), dtype=torch.int32)
        lengths = torch.tensor([0, 1, 63, 65, 127], dtype=torch.int32)
        sink = torch.zeros(64)
        positions = torch.arange(rows, dtype=torch.int64)
        phase = positions[:, None] * torch.linspace(0.01, 0.1, 32)
        angles = torch.cat((phase.cos(), phase.sin()), dim=-1)
        cos, sin = angles[:, None, :].chunk(2, dim=-1)
        even, odd = q[..., 448::2].float(), q[..., 449::2].float()
        rotated = q.clone()
        rotated[..., 448::2] = torch.addcmul(-odd * sin, even, cos)
        rotated[..., 449::2] = torch.addcmul(odd * cos, even, sin)

        scale = 512**-0.5
        output, _, _ = flash_mla_sparse_fwd(
            rotated, kv, indices, scale, attn_sink=sink, topk_length=lengths
        )
        unfused, _ = fused_inv_rope_fp8_quant(
            output, positions, angles, n_groups=8, heads_per_group=8,
            nope_dim=448, rope_dim=64, quantize=False,
        )
        grouped = torch.empty((8, rows, 4096), dtype=torch.bfloat16)
        ops.sparse_prefill_h64_fused_rope(
            q, kv, indices, scale, sink, lengths, positions, angles, grouped
        )
        torch.testing.assert_close(grouped, unfused.transpose(0, 1), atol=0, rtol=0)
        weight = torch.randn(8, 4096, 16, dtype=torch.bfloat16)
        torch.testing.assert_close(
            grouped.bmm(weight), unfused.transpose(0, 1).bmm(weight), atol=0, rtol=0
        )


def _stock_cache(blocks: int) -> tuple[torch.Tensor, torch.Tensor]:
    """A V4-record cache `[blocks, 64, 584]` (pages padded to a multiple of
    576 bytes) filled by vLLM's writer, and the BF16 keys it holds."""
    from vllm.models.deepseek_v41.common.ops import quantize_and_insert_k_cache

    page = BLOCK_SIZE * 584
    raw = torch.zeros(blocks, page + -page % 576, dtype=torch.uint8, device=DEVICE)
    cache = raw[:, :page].view(blocks, BLOCK_SIZE, 584)
    k = torch.randn(blocks * BLOCK_SIZE, 8, 64, device=DEVICE)
    k *= torch.exp2(torch.randint(-3, 4, (len(k), 8, 1), device=DEVICE))
    k = k.flatten(1).bfloat16()
    slots = torch.arange(len(k), device=DEVICE)
    quantize_and_insert_k_cache(k, raw, slots, block_size=BLOCK_SIZE)
    return cache, k


def _inputs(tokens: int, heads: int):
    """Caches, slot lists (some entries -1) and BF16 queries of `tokens`
    decode tokens."""
    swa, _ = _stock_cache(16)
    compressed, _ = _stock_cache(32)
    swa_indices = torch.randint(
        0, 16 * BLOCK_SIZE, (tokens, WINDOW), device=DEVICE, dtype=torch.int32
    )
    swa_lens = torch.randint(
        WINDOW // 2, WINDOW + 1, (tokens,), device=DEVICE, dtype=torch.int32
    )
    compressed_indices = torch.randint(
        0, 32 * BLOCK_SIZE, (tokens, TOP_K), device=DEVICE, dtype=torch.int32
    )
    compressed_indices[:, 5::40] = -1
    compressed_lens = torch.randint(
        TOP_K // 2, TOP_K + 1, (tokens,), device=DEVICE, dtype=torch.int32
    )
    q = torch.randn(tokens, heads, 512, device=DEVICE).bfloat16()
    caches = (swa, swa_indices, swa_lens, compressed, compressed_indices)
    return q, *caches, compressed_lens


def test_stock_records():
    torch.manual_seed(0)
    cache, k = _stock_cache(4)
    got = reference.decode_v4_records(cache, torch.arange(len(k), device=DEVICE))
    want = k.float()
    assert torch.equal(got[:, 448:], want[:, 448:])
    # E4M3 keeps 3 mantissa bits: within 1/16 of each 64-dim block's amax.
    error = (got[:, :448] - want[:, :448]).abs().unflatten(-1, (7, 64))
    amax = want[:, :448].abs().unflatten(-1, (7, 64)).amax(-1, keepdim=True)
    assert (error <= amax / 16).all()


@pytest.mark.parametrize("tokens", [6, 48])
def test_sparse_mla_stock_records(tokens):
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import sparse_mla

    torch.manual_seed(0)
    q, swa, swa_indices, swa_lens, compressed, compressed_indices, compressed_lens = (
        _inputs(tokens, 8)
    )
    sink = torch.randn(8, device=DEVICE)
    caches = (swa, swa_indices, swa_lens, compressed, compressed_indices)
    args = (q, *caches, compressed_lens, sink, 512**-0.5, None, None)
    want = reference.sparse_mla(*args, v4_records=True)
    got = torch.full_like(q, float("nan"))
    sparse_mla.sparse_mla(*args, got, v4_records=True)
    assert (got.float() - want.float()).abs().max() < 2e-2 * want.float().abs().max()


@pytest.mark.skipif(
    not current_platform.is_device_capability(90), reason="FlashMLA's SM90 decode"
)
@pytest.mark.parametrize("tokens", [6, 48, 192])
def test_sparse_mla_matches_flashmla(tokens):
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import sparse_mla
    from vllm.v1.attention.ops.flashmla import (
        flash_mla_with_kvcache,
        get_mla_metadata,
        is_flashmla_sparse_supported,
    )

    if not is_flashmla_sparse_supported()[0]:
        pytest.skip("FlashMLA sparse decode is not built")
    torch.manual_seed(0)
    heads, padded = 8, 64
    q, swa, swa_indices, swa_lens, compressed, compressed_indices, compressed_lens = (
        _inputs(tokens, heads)
    )
    q_padded = torch.zeros(tokens, padded, 512, dtype=q.dtype, device=DEVICE)
    q_padded[:, :heads] = q
    sink = torch.full((padded,), float("-inf"), device=DEVICE)
    sink[:heads] = torch.randn(heads, device=DEVICE)
    want = torch.empty_like(q_padded)
    flash_mla_with_kvcache(
        q=q_padded.unsqueeze(1),
        k_cache=swa.unsqueeze(-2),
        block_table=None,
        head_dim_v=512,
        tile_scheduler_metadata=get_mla_metadata()[0],
        cache_seqlens=None,
        is_fp8_kvcache=True,
        indices=swa_indices.unsqueeze(1),
        topk_length=swa_lens,
        softmax_scale=512**-0.5,
        attn_sink=sink,
        extra_k_cache=compressed.unsqueeze(-2),
        extra_indices_in_kvcache=compressed_indices.unsqueeze(1),
        extra_topk_length=compressed_lens,
        out=want.unsqueeze(1),
    )
    got = torch.full_like(q_padded, float("nan"))
    sparse_mla.sparse_mla(
        q_padded[:, :heads],
        swa,
        swa_indices,
        swa_lens,
        compressed,
        compressed_indices,
        compressed_lens,
        sink[:heads],
        512**-0.5,
        None,
        None,
        got[:, :heads],
        v4_records=True,
    )
    want, got = want[:, :heads].float(), got[:, :heads].float()
    assert (got - want).abs().max() < 2e-2 * want.abs().max()


def _paged_compact(blocks: int, block_size: int, record: int, align: int):
    page = block_size * record
    stride = page + (-page % align)
    raw = torch.zeros(blocks, stride, dtype=torch.uint8, device=DEVICE)
    return raw, raw[:, :page].view(blocks, block_size, record)


@pytest.mark.parametrize("heads", [8, 64])
def test_sparse_mla_compact_records(heads):
    """528 B MXFP8 SWA + 288 B NVFP4 compressed records read via CuTe
    `sparse_mla(..., v4_records=False)` match `reference.sparse_mla`."""
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import (
        quantize,
        sparse_mla,
    )

    torch.manual_seed(0)
    tokens, swa_bs, comp_bs = 16, 32, 32
    swa_blocks, comp_blocks = 12, 24
    cos_sin = torch.randn(4096, 64, device=DEVICE, dtype=torch.float32)

    _, swa = _paged_compact(swa_blocks, swa_bs, 528, 512)
    swa_tokens = swa_blocks * swa_bs
    swa_kv = torch.randn(swa_tokens, 512, device=DEVICE).bfloat16()
    swa_pos = torch.arange(swa_tokens, device=DEVICE, dtype=torch.int64)
    swa_slots = torch.arange(swa_tokens, device=DEVICE, dtype=torch.int64)
    torch.ops._C.fused_deepseek_v4_kv_rope_insert(
        swa_kv, swa, swa_slots, swa_pos, cos_sin, swa_bs, None, True
    )

    _, comp = _paged_compact(comp_blocks, comp_bs, 288, 512)
    comp_tokens = comp_blocks * comp_bs
    comp_latent = torch.randn(comp_tokens, 512, device=DEVICE).bfloat16()
    comp_pos = torch.arange(comp_tokens, device=DEVICE, dtype=torch.int64)
    comp_slots = torch.arange(comp_tokens, device=DEVICE, dtype=torch.int64)
    quantize.store_compressed_records(
        comp_latent, comp_pos, comp_slots, cos_sin, 1, comp, strict_rope=True
    )

    swa_indices = torch.randint(
        0, swa_tokens, (tokens, WINDOW), device=DEVICE, dtype=torch.int32
    )
    swa_lens = torch.randint(
        WINDOW // 2, WINDOW + 1, (tokens,), device=DEVICE, dtype=torch.int32
    )
    comp_indices = torch.randint(
        0, comp_tokens, (tokens, TOP_K), device=DEVICE, dtype=torch.int32
    )
    comp_indices[:, 7::37] = -1
    comp_lens = torch.randint(
        TOP_K // 2, TOP_K + 1, (tokens,), device=DEVICE, dtype=torch.int32
    )
    q = torch.randn(tokens, heads, 512, device=DEVICE).bfloat16()
    sink = torch.randn(heads, device=DEVICE)

    args = (
        q,
        swa,
        swa_indices,
        swa_lens,
        comp,
        comp_indices,
        comp_lens,
        sink,
        512**-0.5,
        None,
        None,
    )
    want = reference.sparse_mla(*args, v4_records=False)
    got = torch.full_like(q, float("nan"))
    sparse_mla.sparse_mla(*args, got, v4_records=False)
    assert (got.float() - want.float()).abs().max() < 2e-2 * want.float().abs().max()


@pytest.mark.parametrize("record_bytes", [584, 528, 288])
def test_dequantize_and_gather_k_cache_roundtrip(record_bytes):
    """Full prefill and suffix (bounded-replay) gather round-trips across
    584, 528, and 288 SM90 KV records."""
    from vllm.models.deepseek_v41.common.ops import (
        dequantize_and_gather_k_cache,
        quantize_and_insert_k_cache,
    )
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import quantize

    torch.manual_seed(0)
    block_size, blocks = 32, 12
    total_tokens = blocks * block_size
    align = 576 if record_bytes == 584 else 512
    raw, cache = _paged_compact(blocks, block_size, record_bytes, align)
    cos_sin = torch.randn(1024, 64, device=DEVICE, dtype=torch.float32)
    kv = torch.randn(total_tokens, 512, device=DEVICE).bfloat16()
    pos = torch.arange(total_tokens, device=DEVICE, dtype=torch.int64)
    slots = torch.arange(total_tokens, device=DEVICE, dtype=torch.int64)

    if record_bytes == 584:
        quantize_and_insert_k_cache(kv, raw, slots, block_size=block_size)
        decoded_all = reference.decode_v4_records(cache, slots)
    elif record_bytes == 528:
        torch.ops._C.fused_deepseek_v4_kv_rope_insert(
            kv, cache, slots, pos, cos_sin, block_size, None, True
        )
        decoded_all = reference.decode_mxfp8_record(cache.reshape(-1, 528))
    else:
        quantize.store_compressed_records(
            kv, pos, slots, cos_sin, 1, cache, strict_rope=True
        )
        decoded_all = reference.decode_nvfp4_record(cache.reshape(-1, 288))

    seq_lens = torch.tensor([19, 77, 130], device=DEVICE, dtype=torch.int32)
    block_table = torch.tensor(
        [[3, 0, 0, 0, 0], [5, 1, 7, 0, 0], [2, 9, 4, 11, 6]],
        device=DEVICE,
        dtype=torch.int32,
    )

    out_full = torch.zeros((3, 140, 512), device=DEVICE, dtype=torch.bfloat16)
    dequantize_and_gather_k_cache(
        out_full, cache, seq_lens, None, block_table, block_size, offset=0
    )
    for req in range(3):
        n = int(seq_lens[req])
        phys = [
            int(block_table[req, i // block_size]) * block_size + (i % block_size)
            for i in range(n)
        ]
        torch.testing.assert_close(
            out_full[req, :n], decoded_all[phys].bfloat16(), rtol=0, atol=0
        )

    gather_lens = torch.tensor([19, 45, 64], device=DEVICE, dtype=torch.int32)
    offset = 16
    out_suffix = torch.zeros((3, 100, 512), device=DEVICE, dtype=torch.bfloat16)
    dequantize_and_gather_k_cache(
        out_suffix, cache, seq_lens, gather_lens, block_table, block_size, offset=offset
    )
    for req in range(3):
        n, g = int(seq_lens[req]), int(gather_lens[req])
        phys = [
            int(block_table[req, i // block_size]) * block_size + (i % block_size)
            for i in range(n - g, n)
        ]
        torch.testing.assert_close(
            out_suffix[req, offset : offset + g],
            decoded_all[phys].bfloat16(),
            rtol=0,
            atol=0,
        )
