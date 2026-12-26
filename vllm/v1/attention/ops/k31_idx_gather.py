# SPDX-License-Identifier: Apache-2.0
"""PF-TAIL opt-in (K31_PF_IDXG=1): prefill gather of the FP8 indexer K cache into the contiguous logits workspace.

Same bytes as `ops.cp_gather_indexer_k_quant_cache` (FP8 cache: per page [block_size x head_dim] E4M3 values then
[block_size x 4] fp32 scales; tokens past cu_seq_lens[-1] are not written), but each program copies TOK consecutive
tokens as 16-byte vectors (the stock CUDA kernel moves 32 tokens x 132 B per 256-thread block and every thread scans
the batch: ~23 us for a 135k-token sequence, ~4.6x its byte floor). A pure copy: bitwise by construction."""
import os

import torch

from vllm.triton_utils import tl, triton

ENABLED = os.environ.get("K31_PF_IDXG", "0") == "1"
TOK = int(os.environ.get("K31_PF_IDXG_TOK", "128"))
WARPS = int(os.environ.get("K31_PF_IDXG_WARPS", "4"))


@triton.jit
def _k31_idx_gather_kernel(
    cache_ptr,
    cache_i32_ptr,
    dst_k_ptr,
    dst_s_ptr,
    bt_ptr,
    cu_ptr,
    batch,
    bt_stride,
    block_stride,
    dst_k_stride,
    dst_s_stride,
    num_tokens,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    TOK: tl.constexpr,
    BB: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64) * TOK + tl.arange(0, TOK)
    bidx = tl.arange(0, BB)
    cu_hi = tl.load(cu_ptr + 1 + bidx, mask=bidx < batch, other=2147483647).to(tl.int64)
    b = tl.sum((t[:, None] >= cu_hi[None, :]).to(tl.int32), axis=1)
    valid = (t < num_tokens) & (b < batch)
    bs = tl.where(valid, b, 0)
    start = tl.load(cu_ptr + bs, mask=valid, other=0).to(tl.int64)
    j = t - start
    page = tl.load(bt_ptr + bs.to(tl.int64) * bt_stride + j // BLOCK_SIZE, mask=valid, other=0).to(tl.int64)
    off = j % BLOCK_SIZE
    base = page * block_stride
    cols = tl.arange(0, HEAD_DIM)
    v = tl.load(cache_ptr + (base + off * HEAD_DIM)[:, None] + cols[None, :], mask=valid[:, None])
    tl.store(dst_k_ptr + (t * dst_k_stride)[:, None] + cols[None, :], v, mask=valid[:, None])
    s = tl.load(cache_i32_ptr + (base + BLOCK_SIZE * HEAD_DIM + off * 4) // 4, mask=valid)
    tl.store(dst_s_ptr + t * dst_s_stride, s, mask=valid)


def supported(kv_cache: torch.Tensor, dst_k: torch.Tensor, dst_scale: torch.Tensor) -> bool:
    if not ENABLED or kv_cache.dim() != 3 or dst_k.dim() != 2 or dst_scale.dim() != 2:
        return False
    hd = dst_k.shape[1]
    if dst_k.element_size() != 1 or dst_scale.element_size() != 1 or dst_scale.shape[1] != 4 or hd != 128:
        return False
    if kv_cache.element_size() != 1 or kv_cache.stride(0) % 16 or kv_cache.data_ptr() % 16:
        return False
    if dst_k.stride(1) != 1 or dst_k.stride(0) % 16 or dst_k.data_ptr() % 16:
        return False
    if dst_scale.stride(1) != 1 or dst_scale.stride(0) % 4 or dst_scale.data_ptr() % 4:
        return False
    return kv_cache.shape[1] * (hd + 4) <= kv_cache.stride(0)


def gather(kv_cache: torch.Tensor, dst_k: torch.Tensor, dst_scale: torch.Tensor, block_table: torch.Tensor,
           cu_seq_lens: torch.Tensor) -> None:
    """kv_cache [num_blocks, block_size, 132] uint8 view of the FP8 indexer cache; dst_k [N, 128] fp8;
    dst_scale [N, 4] uint8 (fp32 bits); block_table [batch, max_blocks] int32; cu_seq_lens [batch + 1] int32."""
    n = dst_k.shape[0]
    batch = block_table.shape[0]
    if n == 0 or batch == 0:
        return
    bsz = kv_cache.shape[1]
    grid = (triton.cdiv(n, TOK),)
    _k31_idx_gather_kernel[grid](
        kv_cache,
        kv_cache.view(torch.int32),
        dst_k.view(torch.uint8),
        dst_scale.view(torch.int32),
        block_table,
        cu_seq_lens,
        batch,
        block_table.stride(0),
        kv_cache.stride(0),
        dst_k.stride(0),
        dst_scale.stride(0) // 4,
        n,
        BLOCK_SIZE=bsz,
        HEAD_DIM=dst_k.shape[1],
        TOK=TOK,
        BB=triton.next_power_of_2(max(batch, 2)),
        num_warps=WARPS,
    )
