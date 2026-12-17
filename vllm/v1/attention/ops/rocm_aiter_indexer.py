# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import functools
import importlib
import inspect
from collections.abc import Callable
from dataclasses import dataclass
from importlib.util import find_spec

import torch
import torch.nn.functional as F

import vllm.envs as envs
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CUDAGraphMode, get_current_vllm_config
from vllm.distributed import get_tp_group
from vllm.distributed.parallel_state import get_pcp_group
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.warmup.jit_warmup import VllmJitKernel
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.torch_utils import LayerNameType, async_tensor_h2d
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerMetadata,
    DeepseekV32IndexerPrefillMetadata,
)
from vllm.v1.attention.ops.common import pack_seq_triton, unpack_seq_triton
from vllm.v1.attention.ops.pcp import maybe_gather_indexer_k
from vllm.v1.worker.workspace import current_workspace_manager

if current_platform.is_rocm():
    from vllm.platforms.rocm import (
        _ON_GFX942,
        _ON_GFX950,
        _ON_GFX1151,
        _ON_GFX1250,
        _ON_RDNA,
        get_cdna_version,
    )
else:
    _ON_GFX942 = False
    _ON_GFX950 = False
    _ON_GFX1151 = False
    _ON_GFX1250 = False
    _ON_RDNA = False

    def get_cdna_version() -> int:
        return 0


logger = init_logger(__name__)

FP8_DTYPE = current_platform.fp8_dtype()
_USE_FUSED_PAGED_MQA_LOGITS = _ON_GFX942 or _ON_GFX950 or _ON_RDNA


def decode_logits_workspace(num_rows: int, max_model_len: int) -> torch.Tensor:
    from vllm.model_executor.layers.indexer_topk import RADIX_TOPK_WORKSPACE_SIZE

    # GLM-5-next's kpool indexer runs SparseIndexerTopk on these logits, which
    # takes its top-k workspace from the start of the same buffer.
    _, logits = current_workspace_manager().get_simultaneous(
        ((RADIX_TOPK_WORKSPACE_SIZE,), torch.uint8),
        ((num_rows, max_model_len), torch.float32),
    )
    return logits


@functools.lru_cache
def _decode_cu_count() -> int:
    try:
        return torch.cuda.get_device_properties(0).multi_processor_count
    except Exception:
        return 256  # For gfx950 arch, gated behind a fallback path for other archs.


def indexer_k_is_c4a_block_flat(compress_ratio: int) -> bool:
    """V4.0 C4A is block-flat (NORMAL). Ratio 1 and 2 are 16×16 SHUFFLE."""
    return compress_ratio == 4


def indexer_k_cache_is_shuffled(block_size: int) -> bool:
    """Value layout of the ROCm FP8 indexer-K cache (ratio 1 / 2): 16x16 SHUFFLE
    tiles when a block holds more than one token, flat rows otherwise.

    The one rule shared by the insert, the prefill gather and the paged-logits
    readers (and by fused writers, through their cache object), so a writer and
    its readers cannot disagree on the layout.
    """
    return block_size > 1


@triton.jit
def _localize_aiter_prefill_topk_kernel(
    indices_ptr,
    row_starts_ptr,
    indices_stride,
    num_topk,
    BLOCK_SIZE: tl.constexpr,
):
    row_idx = tl.program_id(0)
    offsets = tl.program_id(1) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < num_topk
    indices = tl.load(indices_ptr + row_idx * indices_stride + offsets, mask=mask)
    row_start = tl.load(row_starts_ptr + row_idx)
    localized = tl.where(indices < 0, indices, indices - row_start)
    tl.store(
        indices_ptr + row_idx * indices_stride + offsets,
        localized,
        mask=mask,
    )


def _localize_aiter_prefill_topk(
    indices: torch.Tensor,
    row_starts: torch.Tensor,
) -> None:
    num_rows, num_topk = indices.shape
    block_size = 256
    _localize_aiter_prefill_topk_kernel[(num_rows, triton.cdiv(num_topk, block_size))](
        indices,
        row_starts,
        indices.stride(0),
        num_topk,
        BLOCK_SIZE=block_size,
    )


def launch_aiter_top_k_per_row_prefill(
    logits: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    indices: torch.Tensor,
    topk_tokens: int,
) -> None:
    from vllm._aiter_ops import rocm_aiter_ops

    rocm_aiter_ops.indexer_top_k_prefill(
        logits, row_starts, row_ends, indices, topk_tokens
    )
    _localize_aiter_prefill_topk(indices, row_starts)


@triton.jit
def _indexer_k_quant_and_cache_kernel(
    k_ptr,  # [num_tokens, head_dim]
    kv_cache_ptr,  # [n_blks, blk_size//tile_block, head_dim // 16B, tile_block, 16B]
    # [n_blocks, blk_size, head_dim]
    kv_cache_scale_ptr,  # [n_blks, blk_size]
    slot_mapping_ptr,  # [num_tokens]
    kv_cache_scale_stride,
    kv_cache_value_stride,
    block_size,
    num_tokens,
    head_dim: tl.constexpr,
    LAYOUT: tl.constexpr,
    BLOCK_TILE_SIZE: tl.constexpr,
    HEAD_TILE_SIZE: tl.constexpr,
    IS_FNUZ: tl.constexpr,
    USE_UE8M0: tl.constexpr,
):
    tid = tl.program_id(0)
    offset = tl.arange(0, head_dim)
    if LAYOUT == "SHUFFLE":
        tile_offset = (
            offset // HEAD_TILE_SIZE * BLOCK_TILE_SIZE * HEAD_TILE_SIZE
            + offset % HEAD_TILE_SIZE
        )
    else:
        tile_offset = offset
    tile_store_offset = tile_offset
    # for idx in tl.range(tid, num_tokens, n_program):
    src_ptr = k_ptr + tid * head_dim
    slot_id = tl.load(slot_mapping_ptr + tid)
    if slot_id < 0:
        return
    # The packed KV layout makes per-block strides large
    # enough that block_id * stride can exceed 32-bit range.
    block_id = (slot_id // block_size).to(tl.int64)
    block_offset = slot_id % block_size
    tile_block_id = block_offset // BLOCK_TILE_SIZE
    tile_block_offset = block_offset % BLOCK_TILE_SIZE
    val = tl.load(src_ptr + offset)
    amax = tl.max(val.abs(), axis=-1).to(tl.float32)
    if IS_FNUZ:
        scale = tl.maximum(1e-4, amax) / 224.0
    else:
        scale = tl.maximum(1e-4, amax) / 448.0

    if USE_UE8M0:
        scale = tl.exp2(tl.ceil(tl.log2(scale)))

    fp8_val = (val.to(tl.float32) / scale).to(kv_cache_ptr.type.element_ty)
    if LAYOUT == "SHUFFLE":
        dst_ptr = (
            kv_cache_ptr
            + block_id * kv_cache_value_stride
            + tile_block_id * BLOCK_TILE_SIZE * head_dim
            + tile_block_offset * HEAD_TILE_SIZE
        )
    else:
        dst_ptr = (
            kv_cache_ptr + block_id * kv_cache_value_stride + block_offset * head_dim
        )
    tl.store(dst_ptr + tile_store_offset, fp8_val)
    dst_scale_ptr = kv_cache_scale_ptr + block_id * kv_cache_scale_stride + block_offset
    tl.store(dst_scale_ptr, scale)


def indexer_k_quant_and_cache_triton(
    k: torch.Tensor,
    kv_cache: torch.Tensor,  # [num_blocks, block_size, head_dim + 4]
    slot_mapping: torch.Tensor,
    quant_block_size,
    scale_fmt,
    block_tile_size=16,
    head_tile_size=16,
    cache_layout: str | None = None,
):
    num_blocks = kv_cache.shape[0]
    head_dim = k.shape[-1]
    num_tokens = slot_mapping.shape[0]
    block_size = kv_cache.shape[1]
    # In real layout, we store the first portion as kv cache value
    # and second portion as kv cache scale
    kv_cache = kv_cache.view(num_blocks, -1)
    kv_cache_value = kv_cache[:, : block_size * head_dim].view(FP8_DTYPE)
    kv_cache_scale = kv_cache[:, block_size * head_dim :].view(torch.float32)
    head_tile_size = head_tile_size // kv_cache.element_size()
    if cache_layout is None:
        layout = "SHUFFLE" if indexer_k_cache_is_shuffled(block_size) else "NORMAL"
    else:
        layout = cache_layout
    grid = (num_tokens,)
    _indexer_k_quant_and_cache_kernel[grid](
        k,
        kv_cache_value,
        kv_cache_scale,
        slot_mapping,
        kv_cache_scale.stride(0),
        kv_cache_value.stride(0),
        block_size,
        num_tokens,
        head_dim,
        layout,
        block_tile_size,
        head_tile_size,
        IS_FNUZ=torch.float8_e4m3fnuz == FP8_DTYPE,
        USE_UE8M0=scale_fmt == "ue8m0",
    )


# Token and batch counts change with every prefill chunk; specializing them
# recompiles mid-serving.
@triton.jit(do_not_specialize=["num_tokens", "num_batches"])
def _cp_gather_indexer_quant_cache_kernel(
    kv_cache_ptr,  # [n_blks,blk_size//tile_blk,head_dim//16B,tile_blk,16B]
    # [n_blks, blk_size, head_dim]
    kv_cache_scale_ptr,  # [n_blks, blk_size]
    k_fp8_ptr,  # [num_tokens, head_dim]
    k_scale_ptr,  # [num_tokens]
    block_table_ptr,  # [batch_size, block_table_stride]
    cu_seqlen_ptr,  # [batch_size + 1]
    token_to_seq_ptr,  # [num_tokens]
    block_size,
    block_table_stride,
    kv_cache_stride,
    kv_cache_scale_stride,
    LAYOUT: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_TILE_SIZE: tl.constexpr,
    HEAD_TILE_SIZE: tl.constexpr,
    num_tokens,
    num_batches,
    block_table_width,
    num_blocks,
):
    tid = tl.program_id(0)
    offset = tl.arange(0, HEAD_DIM)
    valid_tid = tid < num_tokens
    batch_id = tl.load(token_to_seq_ptr + tid, mask=valid_tid, other=-1)
    valid_batch = (batch_id >= 0) & (batch_id < num_batches)
    safe_batch_id = tl.where(valid_batch, batch_id, 0)
    batch_start = tl.load(cu_seqlen_ptr + safe_batch_id, mask=valid_batch, other=0)
    batch_end = tl.load(cu_seqlen_ptr + safe_batch_id + 1, mask=valid_batch, other=0)
    batch_offset = tid - batch_start
    valid_token = valid_tid & valid_batch & (tid >= batch_start) & (tid < batch_end)
    if not valid_token:
        return
    block_table_id = batch_offset // block_size
    block_offset = batch_offset % block_size
    valid_block_table = (
        valid_token
        & (block_table_id >= 0)
        & (block_table_id < block_table_width)
        & (block_offset >= 0)
        & (block_offset < block_size)
    )
    safe_block_table_id = tl.where(valid_block_table, block_table_id, 0)
    block_table_offset = safe_batch_id * block_table_stride + safe_block_table_id
    block_id = tl.load(
        block_table_ptr + block_table_offset, mask=valid_block_table, other=-1
    )
    valid_block = valid_block_table & (block_id >= 0) & (block_id < num_blocks)
    # The packed KV layout makes per-block strides large
    # enough that block_id * stride can exceed 32-bit range.
    safe_block_id = tl.where(valid_block, block_id, 0).to(tl.int64)
    safe_block_offset = tl.where(valid_block, block_offset, 0)
    tiled_block_offset = safe_block_offset % BLOCK_TILE_SIZE
    if LAYOUT == "SHUFFLE":
        src_cache_offset = (
            safe_block_id * kv_cache_stride
            + (safe_block_offset // BLOCK_TILE_SIZE) * HEAD_DIM * BLOCK_TILE_SIZE
            + tiled_block_offset * HEAD_TILE_SIZE
        )
    else:
        src_cache_offset = (
            safe_block_id * kv_cache_stride + safe_block_offset * HEAD_DIM
        )
    src_scale_offset = safe_block_id * kv_cache_scale_stride + safe_block_offset
    dst_offset = tid * HEAD_DIM
    src_scale_ptr = kv_cache_scale_ptr + src_scale_offset
    src_cache_ptr = kv_cache_ptr + src_cache_offset
    dst_k_ptr = k_fp8_ptr + dst_offset
    scale_val = tl.load(src_scale_ptr, mask=valid_block, other=0.0)
    tl.store(k_scale_ptr + tid, scale_val)
    if LAYOUT == "SHUFFLE":
        tiled_src_offset = (
            offset // HEAD_TILE_SIZE * HEAD_TILE_SIZE * BLOCK_TILE_SIZE
            + offset % HEAD_TILE_SIZE
        )
    else:
        tiled_src_offset = offset
    val = tl.load(src_cache_ptr + tiled_src_offset)
    tl.store(dst_k_ptr + offset, val, mask=valid_block)


@triton.jit(do_not_specialize=["num_batches"])
def _cp_gather_indexer_quant_cache_gfx950_kernel(
    kv_cache_ptr,  # [n_blks,blk_size//tile_blk,head_dim//16B,tile_blk,16B]
    # [n_blks, blk_size, head_dim]
    kv_cache_scale_ptr,  # [n_blks, blk_size]
    k_fp8_ptr,  # [num_tokens, head_dim]
    k_scale_ptr,  # [num_tokens]
    block_table_ptr,  # [batch_size, block_table_stride]
    cu_seqlen_ptr,  # [batch_size + 1]
    token_to_seq_ptr,  # [num_tokens]
    block_size,
    block_table_stride,
    kv_cache_stride,
    kv_cache_scale_stride,
    LAYOUT: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_TILE_SIZE: tl.constexpr,
    HEAD_TILE_SIZE: tl.constexpr,
    num_batches,
    BLOCK_TABLE_WIDTH: tl.constexpr,
    NUM_BLOCKS: tl.constexpr,
):
    tid = tl.program_id(0)
    offset = tl.arange(0, HEAD_DIM)
    batch_id = tl.load(token_to_seq_ptr + tid)
    valid_batch = (batch_id >= 0) & (batch_id < num_batches)
    safe_batch_id = tl.where(valid_batch, batch_id, 0)
    batch_start = tl.load(cu_seqlen_ptr + safe_batch_id, mask=valid_batch, other=0)
    batch_end = tl.load(cu_seqlen_ptr + safe_batch_id + 1, mask=valid_batch, other=0)
    batch_offset = tid - batch_start
    valid_token = valid_batch & (tid >= batch_start) & (tid < batch_end)
    if not valid_token:
        return
    block_table_id = batch_offset // block_size
    block_offset = batch_offset % block_size
    valid_block_table = (
        valid_token
        & (block_table_id >= 0)
        & (block_table_id < BLOCK_TABLE_WIDTH)
        & (block_offset >= 0)
        & (block_offset < block_size)
    )
    safe_block_table_id = tl.where(valid_block_table, block_table_id, 0)
    block_table_offset = safe_batch_id * block_table_stride + safe_block_table_id
    block_id = tl.load(
        block_table_ptr + block_table_offset, mask=valid_block_table, other=-1
    )
    valid_block = valid_block_table & (block_id >= 0) & (block_id < NUM_BLOCKS)
    # The packed KV layout makes per-block strides large
    # enough that block_id * stride can exceed 32-bit range.
    safe_block_id = tl.where(valid_block, block_id, 0).to(tl.int64)
    safe_block_offset = tl.where(valid_block, block_offset, 0)
    tiled_block_offset = safe_block_offset % BLOCK_TILE_SIZE
    if LAYOUT == "SHUFFLE":
        src_cache_offset = (
            safe_block_id * kv_cache_stride
            + (safe_block_offset // BLOCK_TILE_SIZE) * HEAD_DIM * BLOCK_TILE_SIZE
            + tiled_block_offset * HEAD_TILE_SIZE
        )
    else:
        src_cache_offset = (
            safe_block_id * kv_cache_stride + safe_block_offset * HEAD_DIM
        )
    src_scale_offset = safe_block_id * kv_cache_scale_stride + safe_block_offset
    dst_offset = tid * HEAD_DIM
    src_scale_ptr = kv_cache_scale_ptr + src_scale_offset
    src_cache_ptr = kv_cache_ptr + src_cache_offset
    dst_k_ptr = k_fp8_ptr + dst_offset
    scale_val = tl.load(src_scale_ptr, mask=valid_block, other=0.0)
    tl.store(k_scale_ptr + tid, scale_val)
    if LAYOUT == "SHUFFLE":
        tiled_src_offset = (
            offset // HEAD_TILE_SIZE * HEAD_TILE_SIZE * BLOCK_TILE_SIZE
            + offset % HEAD_TILE_SIZE
        )
    else:
        tiled_src_offset = offset
    val = tl.load(src_cache_ptr + tiled_src_offset)
    tl.store(dst_k_ptr + offset, val, mask=valid_block)


def cp_gather_indexer_k_quant_cache_triton(
    k_cache: torch.Tensor,  # [num_blocks, block_size, head_dim + 4]
    k_fp8: torch.Tensor,
    k_fp8_scale: torch.Tensor,
    block_table: torch.Tensor,
    cu_seqlen: torch.Tensor,
    token_to_seq: torch.Tensor,
    block_tile_size: int = 16,
    head_tile_size: int = 16,
    cache_layout: str | None = None,
):
    num_tokens = k_fp8.size(0)
    block_size = k_cache.size(1)
    block_table_stride = block_table.stride(0)
    head_dim = k_fp8.shape[-1]
    num_blocks = k_cache.shape[0]
    # we assume the kv cache already been split to 2 portion
    k_cache = k_cache.view(num_blocks, -1)
    k_cache_value = k_cache[:, : block_size * head_dim].view(FP8_DTYPE)
    k_cache_scale = k_cache[:, block_size * head_dim :].view(torch.float32)
    grid = (num_tokens,)
    k_fp8_scale = k_fp8_scale.view(torch.float32)
    if cache_layout is None:
        layout = "SHUFFLE" if indexer_k_cache_is_shuffled(block_size) else "NORMAL"
    else:
        layout = cache_layout
    kernel_args = (
        k_cache_value,
        k_cache_scale,
        k_fp8,
        k_fp8_scale,
        block_table,
        cu_seqlen,
        token_to_seq,
        block_size,
        block_table_stride,
        k_cache_value.stride(0),
        k_cache_scale.stride(0),
        layout,
        head_dim,
        block_tile_size,
        head_tile_size,
    )
    if _ON_GFX950:
        _cp_gather_indexer_quant_cache_gfx950_kernel[grid](
            *kernel_args,
            cu_seqlen.shape[0] - 1,
            block_table.shape[1],
            num_blocks,
        )
    else:
        _cp_gather_indexer_quant_cache_kernel[grid](
            *kernel_args,
            num_tokens,
            cu_seqlen.shape[0] - 1,
            block_table.shape[1],
            num_blocks,
        )


def _unshuffle_indexer_k_values(
    values: torch.Tensor, block_size: int, dim: int
) -> torch.Tensor:
    """`[..., block_size * dim]` FP8 bytes in 16x16 SHUFFLE tile order
    ([blk/16, dim/16, 16, 16]) -> flat rows ([blk, dim])."""
    lead = values.shape[:-1]
    values = values.reshape(*lead, block_size // 16, dim // 16, 16, 16)
    return values.transpose(-3, -2).reshape(*lead, block_size * dim)


# Taken from https://github.com/deepseek-ai/DeepGEMM/blob/main/tests/test_attention.py#L156
# ``shuffled``: the cache's value layout (indexer_k_cache_is_shuffled).
def fp8_paged_mqa_logits_torch(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
    shuffled: bool = False,
):
    from vllm.utils.math_utils import cdiv

    batch_size, next_n, _, dim = q.size()
    if next_n == 1:
        block_size = kv_cache.shape[1]
        logits = torch.full(
            [batch_size, max_model_len],
            float("-inf"),
            device=q.device,
            dtype=torch.float32,
        )
        if context_lens.dim() > 1:
            context_lens = context_lens.squeeze(-1)
        kv_cache_flat = kv_cache.view(-1, block_size * (dim + 4))
        for i in range(batch_size):
            q_i = q[i, 0].to(torch.float32)
            q_scale = weights[i]
            seq_len = int(context_lens[i].item())
            assert seq_len <= max_model_len
            num_pages = cdiv(seq_len, block_size)
            padded_seq_len = num_pages * block_size
            pages = block_tables[i, :num_pages]
            cache = kv_cache_flat[pages]
            scale_offset = block_size * dim
            cache_value = cache[..., :scale_offset]
            if shuffled:
                cache_value = _unshuffle_indexer_k_values(cache_value, block_size, dim)
            cache_value = cache_value.view(dtype=FP8_DTYPE).to(torch.float32)
            cache_scale = (
                cache[..., scale_offset:].view(dtype=torch.float32).contiguous()
            )
            cache_value = cache_value.view(padded_seq_len, dim)
            cache_scale = cache_scale.view(padded_seq_len)
            score = F.linear(cache_value, q_i)
            score = F.relu(score)
            score *= q_scale[None, :]
            score = score.sum(dim=1)
            score *= cache_scale
            logits[i, :seq_len] = score[:seq_len]
        return logits

    # A block holds its block_size * dim values, then its block_size scales
    # (not per-token [values | scale] rows).
    num_block, block_size = kv_cache.shape[:2]
    kv_cache_flat = kv_cache.reshape(num_block, -1)
    values = kv_cache_flat[:, : block_size * dim]
    if shuffled:
        values = _unshuffle_indexer_k_values(values, block_size, dim)
    scale = kv_cache_flat[:, block_size * dim :].contiguous().view(torch.float)
    q = q.float()
    kv_cache = values.reshape(num_block, block_size, 1, dim).view(FP8_DTYPE).float()
    kv_cache = kv_cache * scale.view(num_block, block_size, 1, 1)
    logits = torch.full(
        [batch_size * next_n, max_model_len],
        float("-inf"),
        device=q.device,
        dtype=torch.float32,
    )
    for i in range(batch_size):
        context_len = context_lens[i]
        if context_len.ndim == 0:
            context_len_i = int(context_len.item())
            q_offsets = torch.arange(
                context_len_i - next_n, context_len_i, device=q.device
            )
            context_limit = torch.full(
                (next_n,), context_len_i, dtype=torch.int32, device=q.device
            )
        else:
            context_limit = context_len.to(device=q.device, dtype=torch.int32)
            q_offsets = context_limit - 1
        weight_slice = (
            weights[i * next_n : (i + 1) * next_n, :].transpose(0, 1).contiguous()
        )
        max_context_len = int(context_limit.max().item())
        for block_rk in range(cdiv(max_context_len, block_size)):
            block_idx = block_tables[i][block_rk]
            qx, kx = q[i], kv_cache[block_idx]
            k_offsets = torch.arange(
                block_rk * block_size, (block_rk + 1) * block_size, device=q.device
            )
            mask = (k_offsets[None, :] < context_limit[:, None]) & (
                k_offsets[None, :] <= q_offsets[:, None]
            )
            s = torch.where(
                mask[None, :, :],
                (qx.transpose(0, 1) @ kx.transpose(0, 1).transpose(1, 2)).to(
                    logits.dtype
                ),
                float("-inf"),
            )
            s = torch.relu(s) * weight_slice[..., None]
            s = s.sum(dim=0)
            logits[
                i * next_n : (i + 1) * next_n,
                block_rk * block_size : (block_rk + 1) * block_size,
            ] = torch.where(k_offsets[None, :] <= q_offsets[:, None], s, float("-inf"))
    return logits


@triton.jit
def _fp8_paged_mqa_logits_decode_kernel(
    q_ptr,  # fp8 [B, NEXT_N, H, D]
    kv_val_ptr,  # fp8, block-flat: [num_blocks, block_size*(D+4)]
    kv_scale_ptr,  # fp32, block-flat: [num_blocks, block_size*(D+4)//4]
    weights_ptr,  # fp32 [B*NEXT_N, H]
    ctx_lens_ptr,  # int32 [B*NEXT_N] if CTX_PER_ROW else [B]
    block_tables_ptr,  # int32 [B, max_blocks]
    logits_ptr,  # fp32 [B*NEXT_N, max_model_len]
    stride_q_b,
    stride_q_n,
    stride_q_h,
    stride_w_row,
    stride_kvblk_fp8,
    stride_kvblk_f32,
    scale_region_off,  # block_size*D // 4 (fp32 offset of scale region within a block)
    stride_bt_b,
    stride_logits_row,
    max_blocks,  # block_tables width; guards the block-table gather
    max_model_len,
    NUM_HEADS: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,  # paged-cache page size
    BLOCK_KV: tl.constexpr,  # positions per tile; must divide BLOCK_SIZE
    N_SPLITS: tl.constexpr,  # KV-tile parallelism factor (grid dim 1)
    NEXT_N: tl.constexpr,  # query positions per batch (1 = decode; >1 = MTP verify)
    CTX_PER_ROW: tl.constexpr,  # ctx_lens is already per-(b, n)
):
    # scale_region_off = block_size*D//4 needs D % 4 == 0 (D=128).
    tl.static_assert(HEAD_SIZE % 4 == 0)
    # Grid (B*NEXT_N, N_SPLITS): disjoint KV tiles per program, no host sync.
    row = tl.program_id(0)
    split = tl.program_id(1)
    b = row // NEXT_N
    n = row % NEXT_N
    if CTX_PER_ROW:
        seq_len = tl.load(ctx_lens_ptr + row)
    else:
        seq_len = tl.load(ctx_lens_ptr + b) - NEXT_N + n + 1
    seq_len = tl.minimum(tl.maximum(seq_len, 0), max_model_len)

    h = tl.arange(0, NUM_HEADS)
    d = tl.arange(0, HEAD_SIZE)
    # keep q/kv fp8 -> fp8 MFMA (f32 accum), not the slow f32 path
    q = tl.load(
        q_ptr + b * stride_q_b + n * stride_q_n + h[:, None] * stride_q_h + d[None, :]
    )
    w = tl.load(weights_ptr + row * stride_w_row + h).to(tl.float32)  # [H]

    kv_col = tl.arange(0, BLOCK_KV)
    for kv_start in tl.range(split * BLOCK_KV, seq_len, N_SPLITS * BLOCK_KV):
        pos = kv_start + kv_col
        # Tiles are page-aligned (BLOCK_KV | BLOCK_SIZE), so a tile is one page.
        logical_blk = kv_start // BLOCK_SIZE
        blk_ok = logical_blk < max_blocks  # guard against a wild page -> fault
        mask_pos = (pos < seq_len) & blk_ok
        page = tl.load(
            block_tables_ptr + b * stride_bt_b + logical_blk, mask=blk_ok, other=0
        ).to(tl.int64)
        pos_in_blk = pos - logical_blk * BLOCK_SIZE  # [BLOCK_KV] == pos % BLOCK_SIZE

        # block-flat layout: values region, then scales region.
        val_off = page * stride_kvblk_fp8 + pos_in_blk[:, None] * HEAD_SIZE + d[None, :]
        kv = tl.load(
            kv_val_ptr + val_off, mask=mask_pos[:, None], other=0.0
        )  # [BLOCK_KV, D] fp8
        sc = tl.load(
            kv_scale_ptr + page * stride_kvblk_f32 + scale_region_off + pos_in_blk,
            mask=mask_pos,
            other=0.0,
        )  # [BLOCK_KV]

        # fp8 upcasts exactly; bit-identical on gfx942, ~1e-5 rel on gfx950
        # (accum order), top-k unchanged.
        s = tl.dot(kv, tl.trans(q))  # [BLOCK_KV, H]
        s = tl.maximum(s, 0.0)
        s = s * w[None, :]
        s = tl.sum(s, axis=1)  # [BLOCK_KV]
        s = s * sc
        tl.store(logits_ptr + row * stride_logits_row + pos, s, mask=mask_pos)


def rocm_fp8_paged_mqa_logits_triton(
    q_fp8: torch.Tensor,
    kv_cache_fp8: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    max_model_len: int,
) -> torch.Tensor:
    """Triton paged MQA-logits for decode and MTP; matches the torch ref but
    has no host sync, so it is safe to capture under a full CUDA graph."""
    batch_size, next_n, num_heads, head_size = q_fp8.shape
    block_size = kv_cache_fp8.shape[1]
    BLOCK_KV = 64
    assert block_size % BLOCK_KV == 0

    fp8_dtype = current_platform.fp8_dtype()
    num_blocks = kv_cache_fp8.shape[0]
    kv_flat = kv_cache_fp8.reshape(
        num_blocks, -1
    )  # uint8 [num_blocks, block_size*(D+4)]
    kv_val = kv_flat.view(fp8_dtype)  # [num_blocks, block_size*(D+4)] fp8
    kv_scale = kv_flat.view(torch.float32)  # [num_blocks, block_size*(D+4)//4] fp32

    cl = context_lens.reshape(-1)
    ctx_per_row = not (next_n > 1 and cl.numel() == batch_size)

    max_blocks = block_tables.shape[1]
    out_logits = decode_logits_workspace(batch_size * next_n, max_model_len)

    # Memory-bound over the KV range: split each row's keys across programs so
    # few-row / long-context launches still fill the GPU. Cap splits at the
    # device CU count (304 on gfx942, 256 on gfx950) rather than a gfx950-sized
    # constant. All terms are static at launch, so the grid stays CUDA-graph-safe.
    rows = batch_size * next_n
    tiles_cap = (max_model_len + BLOCK_KV - 1) // BLOCK_KV
    N_SPLITS = max(1, min(max(1, _decode_cu_count()), tiles_cap, 1024 // rows))
    _fp8_paged_mqa_logits_decode_kernel[(rows, N_SPLITS)](
        q_fp8,
        kv_val,
        kv_scale,
        weights,
        cl,
        block_tables,
        out_logits,
        q_fp8.stride(0),
        q_fp8.stride(1),
        q_fp8.stride(2),
        weights.stride(0),
        kv_val.stride(0),
        kv_scale.stride(0),
        (block_size * head_size) // 4,
        block_tables.stride(0),
        out_logits.stride(0),
        max_blocks,
        max_model_len,
        NUM_HEADS=num_heads,
        HEAD_SIZE=head_size,
        BLOCK_SIZE=block_size,
        BLOCK_KV=BLOCK_KV,
        N_SPLITS=N_SPLITS,
        NEXT_N=next_n,
        CTX_PER_ROW=ctx_per_row,
        num_warps=4,
        num_stages=2,
    )
    return out_logits


@functools.lru_cache
def paged_mqa_logits_module():
    paged_mqa_logits_module_path = None
    if find_spec("aiter.ops.triton.pa_mqa_logits") is not None:
        paged_mqa_logits_module_path = "aiter.ops.triton.pa_mqa_logits"
    elif find_spec("aiter.ops.triton.attention.pa_mqa_logits") is not None:
        paged_mqa_logits_module_path = "aiter.ops.triton.attention.pa_mqa_logits"

    if paged_mqa_logits_module_path is not None:
        try:
            module = importlib.import_module(paged_mqa_logits_module_path)
        except ImportError as error:
            logger.warning_once(
                "AITER paged-MQA logits module %s could not be imported: %s",
                paged_mqa_logits_module_path,
                str(error),
            )
            return None
        if _USE_FUSED_PAGED_MQA_LOGITS:
            function_name = "deepgemm_fp8_paged_mqa_logits"
            required_parameters = {
                "Preshuffle",
                "KVBlockSize",
                "ChunkK",
                "WavePerEU",
            }
        else:
            function_name = "deepgemm_fp8_paged_mqa_logits_stage1"
            required_parameters = {"ChunkQ"}
        function = getattr(module, function_name, None)
        if not callable(function) or not _accepts_parameters(
            function, required_parameters
        ):
            logger.warning_once(
                "AITER paged-MQA logits module %s lacks a compatible %s API.",
                paged_mqa_logits_module_path,
                function_name,
            )
            return None
        return module
    return None


def _accepts_parameters(function: Callable, required: set[str]) -> bool:
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):
        return False
    return required.issubset(parameters) or any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )


def rocm_fp8_paged_mqa_logits(
    q_fp8: torch.Tensor,
    kv_cache_fp8: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_tables: torch.Tensor,
    schedule_metadata: torch.Tensor,
    max_model_len: int,
    *,
    compress_ratio: int = 1,
    cache_layout: str | None = None,
    dcp_world_size: int = 1,
) -> torch.Tensor:
    """Compute FP8 MQA logits using paged KV-cache.

    Args:
        q_fp8: Query tensor of shape [B, next_n, H, D]. Casted to
            `torch.float8_e4m3fn` by caller.
        kv_cache_fp8: Paged KV-cache in packed FP8+scale layout with shape
            [num_blocks, block_size, 1, D+4], dtype `torch.uint8`.
        weights: Tensor of shape [B * next_n, H], dtype `torch.float32`.
        context_lens: Tensor of shape [B] or [B, next_n], dtype int32; effective
            context length for each batch element, or for each of its Q rows.
        block_tables: Tensor of shape [B, max_blocks], dtype int32; maps logical
            block indices to physical blocks in the paged cache.
        schedule_metadata: Returned by `get_paged_mqa_logits_metadata`;
            used to distribute work across SMs.
        max_model_len: Maximum sequence length used to size the logits output.
        compress_ratio: C4A (4) takes block-flat Triton; 1 and 2 stay on AITER.
        cache_layout: Explicit cache layout override; "NORMAL" (block-flat)
            also takes the Triton path.
        dcp_world_size: DCP ranks; with next_n > 1 and DCP the per-row lengths
            are localized per rank, so the call stays on Gluon (see below).

    Returns:
        Logits tensor of shape [B * next_n, max_model_len], dtype
        `torch.float32`.

    """
    from vllm._aiter_ops import rocm_aiter_ops

    batch_size, next_n = q_fp8.shape[:2]
    block_size = kv_cache_fp8.shape[1]

    # Block-flat (NORMAL) caches take the Triton path: C4A by ratio, others
    # by explicit cache_layout. Flash/DSv3.2 also skip insert but write SHUFFLE.
    if (
        (_ON_GFX950 or _ON_GFX942)
        and block_size > 1
        and (cache_layout == "NORMAL" or indexer_k_is_c4a_block_flat(compress_ratio))
    ):
        if block_size % 64 == 0:
            return rocm_fp8_paged_mqa_logits_triton(
                q_fp8, kv_cache_fp8, weights, context_lens, block_tables, max_model_len
            )
        # Non 64-aligned page size (not used in prod): eager torch ref.
        return fp8_paged_mqa_logits_torch(
            q_fp8, kv_cache_fp8, weights, context_lens, block_tables, max_model_len
        )

    aiter_paged_mqa_logits_module = None

    if rocm_aiter_ops.is_enabled() or rocm_aiter_ops.is_rdna_aiter_enabled():
        aiter_paged_mqa_logits_module = paged_mqa_logits_module()

    if aiter_paged_mqa_logits_module is not None:
        # gfx1250 needs a preshuffled indexer K cache when block_size > 1;
        # C4A (DeepSeek-V4) is row-major, so it never takes this path.
        if _USE_FUSED_PAGED_MQA_LOGITS or (
            _ON_GFX1250 and not indexer_k_is_c4a_block_flat(compress_ratio)
        ):
            batch_size, next_n, heads, _ = q_fp8.shape
            out_logits = decode_logits_workspace(batch_size * next_n, max_model_len)
            preshuffle = indexer_k_cache_is_shuffled(block_size) and not _ON_RDNA
            # gfx1250 stays on Gluon: aiter.paged_mqa_logits is not validated
            # there.
            if _ON_GFX1250 or (next_n > 1 and dcp_world_size > 1):
                # Both kernels bound MTP row j by the last per-row length, and
                # top-k reads each row's own length. DCP localizes those per
                # rank, so two rows can share one length and top-k reads one
                # column past the bound. Gluon writes -inf there; FlyDSL
                # leaves it stale, so keep Gluon until AITER fills it.
                logger.info_once(
                    "Using AITER Gluon paged-MQA logits from %s.",
                    aiter_paged_mqa_logits_module.__name__,
                )
                aiter_paged_mqa_logits_module.deepgemm_fp8_paged_mqa_logits(
                    q_fp8,
                    kv_cache_fp8,
                    weights,
                    out_logits,
                    context_lens,
                    block_tables,
                    max_model_len,
                    ChunkK=256,
                    Preshuffle=preshuffle,
                    KVBlockSize=block_size,
                    WavePerEU=2,
                )
                return out_logits

            # Picks the kernel and launch knobs per shape.
            from aiter.paged_mqa_logits import paged_mqa_logits

            logger.info_once("Using AITER paged-MQA logits (aiter.paged_mqa_logits).")
            paged_mqa_logits(
                q_fp8,
                kv_cache_fp8,
                weights,
                out_logits,
                context_lens,
                block_tables,
                max_model_len,
                Preshuffle=preshuffle,
                KVBlockSize=block_size,
            )
            return out_logits
        deepgemm_fp8_paged_mqa_logits_stage1 = (
            aiter_paged_mqa_logits_module.deepgemm_fp8_paged_mqa_logits_stage1
        )
        batch_size, next_n, heads, _ = q_fp8.shape
        (out_qk,) = current_workspace_manager().get_simultaneous(
            ((heads, batch_size * next_n, max_model_len), torch.float32),
        )
        out_qk.fill_(float("-inf"))
        deepgemm_fp8_paged_mqa_logits_stage1(
            q_fp8,
            kv_cache_fp8,
            weights,
            out_qk,
            context_lens,
            block_tables,
            max_model_len,
            ChunkQ=heads,
        )
        return out_qk.sum(dim=0)
    else:
        logger.warning_once(
            "AITER paged-MQA logits is unavailable; using the PyTorch "
            "fallback. Set VLLM_ROCM_USE_AITER=1 and ensure "
            "aiter.ops.triton.attention.pa_mqa_logits is importable."
        )
        return fp8_paged_mqa_logits_torch(
            q_fp8,
            kv_cache_fp8,
            weights,
            context_lens,
            block_tables,
            max_model_len,
            shuffled=indexer_k_cache_is_shuffled(block_size),
        )


# Take from https://github.com/deepseek-ai/DeepGEMM/blob/main/tests/test_attention.py#L84
def fp8_mqa_logits_torch(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
) -> torch.Tensor:
    """Compute FP8 MQA logits for a single sequence without KV paging.

    Args:
        q: Query tensor of shape [M, H, D]. Casted to
            `torch.float8_e4m3fn` by caller.
        kv: Tuple `(k_fp8, k_scales)` where `k_fp8` has shape [N, D] with
            dtype `torch.float8_e4m3fn` and `k_scales` has shape [N] (or
            [N, 1]) with dtype `torch.float32`.
        weights: weights of shape [M, H], dtype `torch.float32`.
        cu_seqlen_ks: Start indices (inclusive) for valid K per query position,
            shape [M], dtype int32.
        cu_seqlen_ke: End indices (exclusive) for valid K per query position,
            shape [M], dtype int32.

    Returns:
        Logits tensor of shape [M, N], dtype `torch.float32`.

    """
    k_fp8, scale = kv
    seq_len_kv = k_fp8.shape[0]
    k = k_fp8.to(torch.bfloat16)
    q = q.to(torch.bfloat16)
    device = q.device

    mask_lo = (
        torch.arange(0, seq_len_kv, device=device)[None, :] >= cu_seqlen_ks[:, None]
    )
    mask_hi = (
        torch.arange(0, seq_len_kv, device=device)[None, :] < cu_seqlen_ke[:, None]
    )
    mask = mask_lo & mask_hi

    # ``score`` is [H, M, N]; ``scale`` is the per-KV-token scale, which
    # vLLM callers hand us as ``[N, 1]`` (a ``[N, 4]`` uint8 buffer cast
    # to fp32). PyTorch right-aligns dimensions for broadcasting, so a
    # naked ``score * scale`` would align ``scale``'s leading dim with
    # ``score``'s M dim and raise a shape mismatch. Flatten to ``[N]`` so
    # broadcasting lines up with the last dim of ``score``.
    score = torch.einsum("mhd,nd->hmn", q, k).float() * scale.reshape(-1)
    logits = (score.relu() * weights.unsqueeze(-1).transpose(0, 1)).sum(dim=0)
    logits = logits.masked_fill(~mask, float("-inf"))

    return logits


@functools.lru_cache
def mqa_logits_module():
    mqa_logits_module_path = None
    if find_spec("aiter.ops.triton.fp8_mqa_logits") is not None:
        mqa_logits_module_path = "aiter.ops.triton.fp8_mqa_logits"
    elif find_spec("aiter.ops.triton.attention.fp8_mqa_logits") is not None:
        mqa_logits_module_path = "aiter.ops.triton.attention.fp8_mqa_logits"

    if mqa_logits_module_path is not None:
        try:
            module = importlib.import_module(mqa_logits_module_path)
            return module
        except ImportError:
            return None
    return None


def rocm_fp8_mqa_logits(
    q: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor],
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
) -> torch.Tensor:
    """Compute FP8 MQA logits for a single sequence without KV paging.

    Args:
        q: Query tensor of shape [M, H, D]. Casted to
            `torch.float8_e4m3fn` by caller.
        kv: Tuple `(k_fp8, k_scales)` where `k_fp8` has shape [N, D] with
            dtype `torch.float8_e4m3fn` and `k_scales` has shape [N] (or
            [N, 1]) with dtype `torch.float32`.
        weights: weights of shape [M, H], dtype `torch.float32`.
        cu_seqlen_ks: Start indices (inclusive) for valid K per query position,
            shape [M], dtype int32.
        cu_seqlen_ke: End indices (exclusive) for valid K per query position,
            shape [M], dtype int32.

    Returns:
        Logits tensor of shape [M, N], dtype `torch.float32`.

    """
    from vllm._aiter_ops import rocm_aiter_ops

    k_fp8, scale = kv

    if _ON_GFX942 and rocm_aiter_ops.is_enabled():
        from aiter.ops.flydsl import flydsl_fp8_mqa_logits

        return flydsl_fp8_mqa_logits(
            q, k_fp8, scale, weights, cu_seqlen_ks, cu_seqlen_ke
        )

    if get_cdna_version() >= 4 and rocm_aiter_ops.is_enabled():
        from aiter.mqa_logits import mqa_logits

        return mqa_logits(
            q, k_fp8, scale, weights, cu_seqlen_ks, cu_seqlen_ke, clean_logits=False
        )

    aiter_mqa_logits_module = None
    if rocm_aiter_ops.is_enabled() or rocm_aiter_ops.is_rdna_aiter_enabled():
        aiter_mqa_logits_module = mqa_logits_module()

    if aiter_mqa_logits_module is not None:
        fp8_mqa_logits = aiter_mqa_logits_module.fp8_mqa_logits
        return fp8_mqa_logits(
            q, k_fp8, scale, weights, cu_seqlen_ks, cu_seqlen_ke, clean_logits=False
        )
    else:
        return fp8_mqa_logits_torch(q, kv, weights, cu_seqlen_ks, cu_seqlen_ke)


# Programs along the column axis of the decode mask grid. The shared kernel in
# model_executor/kernels/attention/dsa/candidate_blocks.py launches one program
# per 1024-column tile, which is 1024 of them per row at max_model_len 1048576
# with only the first few doing work. This is a fixed count that strides
# instead, measured on gfx950; it is not a portable choice, which is why this
# variant lives here rather than replacing the shared one.
_MASK_GRID_COLS = 128
# Columns each program handles per iteration. Work stops at the tile boundary
# containing a row's end rather than at the end itself; the overshoot is
# masked the same way the shared kernel masks it, so it costs a tile and
# changes nothing.
_MASK_TILE = 1024


@triton.jit(do_not_specialize=["width", "nblocks"])
def _mask_candidates_strided_kernel(
    logits,
    starts,
    ends,
    flags,
    stride_row,
    stride_col,
    stride_start,
    stride_end,
    width,
    nblocks,
    BLOCK_SIZE: tl.constexpr,
    HAS_STARTS: tl.constexpr,
    ROW_REPEAT: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    start = tl.load(starts + row // ROW_REPEAT * stride_start) if HAS_STARTS else 0
    end = tl.load(ends + row // ROW_REPEAT * stride_end)
    edge = tl.load(flags + row * (nblocks + 1) + nblocks)
    step = tl.num_programs(1) * TILE
    tile_start = tl.program_id(1) * TILE
    # The shared kernel also sanitizes columns at or past `end`. Nothing reads
    # them: top_k_per_row_decode bounds its scan by the same row ends passed
    # here, and persistent_topk/cooperative_topk clamp by the same lengths.
    # Stopping at `end` is what makes the cost track the live context rather
    # than max_model_len.
    while tile_start < end:
        cols = tile_start + tl.arange(0, TILE)
        valid = (cols >= start) & (cols < end) & (cols < width)
        block = (cols - start) // BLOCK_SIZE
        keep = tl.load(flags + row * (nblocks + 1) + block, valid, other=0)
        keep = (keep != 0) | ((cols == width - 1) & (edge != 0))
        tl.store(
            logits + row * stride_row + cols * stride_col,
            -float("inf"),
            (cols < width) & ~(valid & keep),
        )
        tile_start += step


@triton.jit
def _wait_global_stores(x):
    # tl.debug_barrier only waits on LDS traffic on AMD; the flags live in
    # global memory, so their stores must land before the barrier.
    tl.inline_asm_elementwise(
        "s_waitcnt vmcnt(0)", "=v,v", [x], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit(do_not_specialize=["width", "nblocks"])
def _mask_candidates_fused_kernel(
    logits,
    starts,
    ends,
    candidates,
    flags,
    stride_row,
    stride_col,
    stride_start,
    stride_end,
    stride_cand_row,
    stride_cand_col,
    width,
    nblocks,
    BLOCK_SIZE: tl.constexpr,
    K: tl.constexpr,
    HAS_STARTS: tl.constexpr,
    ROW_REPEAT: tl.constexpr,
    TILE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    start = tl.load(starts + row // ROW_REPEAT * stride_start) if HAS_STARTS else 0
    end = tl.minimum(tl.load(ends + row // ROW_REPEAT * stride_end), width)
    pid = tl.program_id(1)
    num_progs = tl.num_programs(1)
    # As in _mask_candidates_strided_kernel, nothing at or past `end` is
    # written; here the stores stop at `end` itself, not its tile boundary.
    if HAS_STARTS:
        head_end = tl.minimum(start, end)
        head = pid * TILE
        while head < head_end:
            cols = head + tl.arange(0, TILE)
            tl.store(
                logits + row * stride_row + cols * stride_col,
                -float("inf"),
                cols < head_end,
            )
            head += num_progs * TILE

    # Tiles are laid out in block space from `start` and dealt round-robin to
    # the programs of a row. Each program owns the flags of its own tiles, so
    # it clears them, scatters the candidates that land in them and reads them
    # back across workgroup barriers: one launch, and no flags are touched
    # past the live context.
    BLOCK_P2: tl.constexpr = triton.next_power_of_2(BLOCK_SIZE)
    TILE_BLOCKS: tl.constexpr = TILE // BLOCK_P2
    live_blocks = tl.cdiv(end - start, BLOCK_SIZE)
    first = pid * TILE_BLOCKS
    step = num_progs * TILE_BLOCKS
    if first < live_blocks:
        row_flags = flags + row * nblocks
        blocks = tl.arange(0, TILE_BLOCKS)
        tile = first
        while tile < live_blocks:
            tl.store(row_flags + tile + blocks, 0, tile + blocks < live_blocks)
            tile += step

        k = tl.arange(0, triton.next_power_of_2(K))
        cand = tl.load(
            candidates + row * stride_cand_row + k * stride_cand_col,
            k < K,
            other=-1,
        )
        # Preserve the packed-column clamp for candidates beyond the logits
        # width: any such candidate keeps the row's last column.
        past = start + cand * BLOCK_SIZE >= width
        edge = tl.max(past.to(tl.int32), axis=0)
        owned = (
            (cand >= 0)
            & (cand < live_blocks)
            & ((cand // TILE_BLOCKS) % num_progs == pid)
        )
        _wait_global_stores(pid)
        tl.debug_barrier()
        tl.store(row_flags + cand, 1, owned)
        _wait_global_stores(pid)
        tl.debug_barrier()

        offsets = tl.arange(0, BLOCK_P2)
        tile = first
        while tile < live_blocks:
            b = tile + blocks
            # .cv skips L1: a neighbouring row's program may have pulled a
            # line holding these flags into it before they were written.
            keep = tl.load(
                row_flags + b, b < live_blocks, other=0, cache_modifier=".cv"
            )
            cols = start + b[:, None] * BLOCK_SIZE + offsets[None, :]
            keep = (keep[:, None] != 0) | ((cols == width - 1) & (edge != 0))
            tl.store(
                logits + row * stride_row + cols * stride_col,
                -float("inf"),
                (offsets[None, :] < BLOCK_SIZE) & (cols < end) & ~keep,
            )
            tile += step


def apply_candidate_mask_strided(
    logits: torch.Tensor,
    row_ks: torch.Tensor | None,
    row_ke: torch.Tensor,
    candidate_blocks: torch.Tensor,
    block_size: int,
    row_repeat: int = 1,
) -> None:
    """ROCm decode variant of `apply_candidate_mask`.

    Same masking semantics over `[0, end)`, but the grid is sized by a fixed
    program count rather than by the logits width. Only worth using where the
    width is the `max_model_len` workspace and the live context is far
    shorter, i.e. the paged decode path below; the prefill chunks pass
    chunk-sized logits and stay on the shared kernel.

    On gfx942 and gfx950 the candidate flags are built by the masking
    programs themselves, each over only its own live tiles, so the whole mask
    is a single launch and the flags past each row's end are never cleared.
    """
    from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
        _candidate_flags_kernel,
    )

    rows, width = logits.shape
    if not rows or not width:
        return
    nblocks = triton.cdiv(width, block_size)
    start_stride = row_ks.stride(0) if row_ks is not None else 0
    tile = _MASK_TILE
    if (_ON_GFX950 or _ON_GFX942) and rows >= 16:
        # Every live tile of the fused kernel scans the row's candidate list,
        # so wider tiles win once there are enough rows to fill the GPU
        # without them. Measured on gfx950.
        tile = 2048 if rows < 64 else 4096
    # Derived from tensor shapes, so the grid stays static and a FULL cudagraph
    # capture remains valid across replays; only the loop trip count inside
    # the kernel is data-dependent. The min keeps narrow widths from launching
    # programs that would only fall through.
    grid_cols = min(_MASK_GRID_COLS, triton.cdiv(width, tile))
    if _ON_GFX950 or _ON_GFX942:
        flags = torch.empty((rows, nblocks), device=logits.device, dtype=torch.uint8)
        _mask_candidates_fused_kernel[(rows, grid_cols)](
            logits,
            row_ks,
            row_ke,
            candidate_blocks,
            flags,
            *logits.stride(),
            start_stride,
            row_ke.stride(0),
            *candidate_blocks.stride(),
            width,
            nblocks,
            block_size,
            candidate_blocks.shape[1],
            row_ks is not None,
            row_repeat,
            tile,
        )
        return

    flags = torch.empty((rows, nblocks + 1), device=logits.device, dtype=torch.uint8)
    _candidate_flags_kernel[(rows,)](
        candidate_blocks,
        row_ks,
        flags,
        *candidate_blocks.stride(),
        start_stride,
        width,
        nblocks,
        block_size,
        candidate_blocks.shape[1],
        row_ks is not None,
        row_repeat,
    )
    _mask_candidates_strided_kernel[(rows, grid_cols)](
        logits,
        row_ks,
        row_ke,
        flags,
        *logits.stride(),
        start_stride,
        row_ke.stride(0),
        width,
        nblocks,
        block_size,
        row_ks is not None,
        row_repeat,
        tile,
    )


def _prefill_k_workspace_specs(
    rows: int, head_dim: int
) -> tuple[tuple[tuple[int, int], torch.dtype], ...]:
    """Gathered indexer K values and their fp32 scale bytes."""
    return ((rows, head_dim), FP8_DTYPE), ((rows, 4), torch.uint8)


def max_decode_logits_rows(num_batched_tokens: int) -> int:
    """Upper bound on decode rows the paged-MQA logits buffer can ever hold.

    `rocm_fp8_paged_mqa_logits` sizes its workspace as
    `(batch_size * next_n, max_model_len)`. `batch_size` is bounded by
    `max_num_seqs` and `next_n` by `1 + num_speculative_tokens`, which is
    far tighter than `max_num_batched_tokens` -- 192 vs 16384 for a typical
    32-seq DSpark-5 deployment. The loose bound is harmless at short contexts
    but scales with `max_model_len`, so at the model's full context it asks
    for tens of TiB and the engine cannot start. Take whichever valid bound is
    smaller; the workspace is locked after profiling, so it must not be under-
    estimated.
    """
    try:
        vllm_config = get_current_vllm_config()
    except Exception:
        return num_batched_tokens
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    max_num_seqs = getattr(scheduler_config, "max_num_seqs", None)
    if not max_num_seqs:
        return num_batched_tokens
    speculative_config = getattr(vllm_config, "speculative_config", None)
    num_spec = getattr(speculative_config, "num_speculative_tokens", 0) or 0
    return min(num_batched_tokens, max_num_seqs * (1 + num_spec))


class Gfx942FlyDslDecodeTopKKernel(
    VllmJitKernel["Gfx942FlyDslDecodeTopKKernel.CompileKey"]
):
    """Warm the FlyDSL decode top-k that MI300X/MI325X run for DSA decode.

    Full decode graphs build it during capture. Any other decode step picks it
    from the batch's context length, so without warmup the first one at 16K+
    context builds it mid-step. AITER builds one module for few rows and one
    for many, so one row and the most decode rows cover every batch.
    """

    @dataclass(frozen=True)
    class CompileKey:
        topk_tokens: int
        width: int
        num_rows: int

    def get_warmup_keys(  # type: ignore[override]
        self,
        *,
        topk_tokens: int,
        compress_ratio: int,
        width: int,
        max_rows: int,
    ) -> list[CompileKey]:
        from vllm._aiter_ops import (
            _GFX942_DSA_FLYDSL_MAX_DECODE_ROWS,
            rocm_aiter_ops,
        )

        if not rocm_aiter_ops.is_gfx942_dsa_decode_top_k_enabled():
            return []
        max_rows = min(max_rows, _GFX942_DSA_FLYDSL_MAX_DECODE_ROWS)
        return [
            self.CompileKey(topk_tokens, width, num_rows)
            for num_rows in sorted({1, max_rows})
            if rocm_aiter_ops.is_indexer_top_k_supported(
                is_prefill=False,
                compress_ratio=compress_ratio,
                num_rows=num_rows,
                max_valid_seq_len=width,
                topk_tokens=topk_tokens,
            )
        ]

    def compile(self, compile_key: CompileKey) -> None:
        from vllm._aiter_ops import rocm_aiter_ops

        num_rows, width = compile_key.num_rows, compile_key.width
        # Profiling reserved the decode logits buffer at this bound already.
        logits = decode_logits_workspace(num_rows, width).normal_()
        seq_lens = torch.full(
            (num_rows,), width, dtype=torch.int32, device=logits.device
        )
        indices = torch.empty(
            (num_rows, compile_key.topk_tokens),
            dtype=torch.int32,
            device=logits.device,
        )
        # FlyDSL compiles on first launch; AITER has no compile-only entry for it.
        rocm_aiter_ops.indexer_top_k_decode(
            logits, 1, seq_lens, indices, compile_key.topk_tokens
        )
        torch.accelerator.synchronize()
        self._compiled_cache[compile_key] = True


GFX942_FLYDSL_DECODE_TOP_K_KERNEL = Gfx942FlyDslDecodeTopKKernel()


def _gathers_shardq_topk(k_cache_prefix: str) -> bool:
    layer = get_forward_context().no_compile_layers.get(k_cache_prefix)
    return getattr(layer, "gather_shardq_topk", False)


def reserve_shardq_exchange(k_cache_prefix: str, *gathered: torch.Tensor) -> None:
    """Profiling run: the layer's ShardQ gathers, live together."""
    if _gathers_shardq_topk(k_cache_prefix):
        _ = [torch.empty_like(t) for t in gathered]


def exchange_shardq_topk(
    k_cache_prefix: str,
    prefill_metadata: DeepseekV32IndexerPrefillMetadata,
    topk_buffer: torch.Tensor,
    width: int,
) -> None:
    """Each TP rank scored only its ShardQ slice of the prefill tokens, written
    compactly after the decode rows; for layers with `gather_shardq_topk`,
    gather every rank's rows back into token order."""
    split = prefill_metadata.shardq_split
    if split is None or not _gathers_shardq_topk(k_cache_prefix):
        return
    start = split.num_decode_tokens
    sizes = split.num_tokens_per_rank.tolist()
    group = get_tp_group()
    local = topk_buffer[start : start + sizes[group.rank_in_group], :width]
    gathered = group.all_gatherv(local.contiguous(), dim=0, sizes=sizes)
    if (rows := prefill_metadata.shardq_rows) is None:
        rows = async_tensor_h2d(split.token_ids + start, device=topk_buffer.device)
        prefill_metadata.shardq_rows = rows
    topk_buffer[:, :width].index_copy_(0, rows, gathered)


def rocm_aiter_sparse_attn_indexer_fake(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q_fp8: torch.Tensor,
    k: torch.Tensor | None,
    weights: torch.Tensor,
    quant_block_size: int,
    scale_fmt: str | None,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor | None,
    skip_k_cache_insert: bool = False,
    compress_ratio: int = 1,
    candidate_blocks: torch.Tensor | None = None,
    candidate_block_size: int = 0,
    candidate_write: bool = False,
    use_pcp: bool = False,
    pcp_shard_decode_requests: bool = False,
    cache_layout: str | None = None,
    dcp_rank: int = 0,
    dcp_world_size: int = 1,
    cp_interleave: int = 1,
) -> torch.Tensor:
    return topk_indices_buffer


@eager_break_during_capture
def rocm_aiter_sparse_attn_indexer(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q_fp8: torch.Tensor,
    k: torch.Tensor | None,
    weights: torch.Tensor,
    quant_block_size: int,
    scale_fmt: str | None,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor | None,
    skip_k_cache_insert: bool = False,
    compress_ratio: int = 1,
    candidate_blocks: torch.Tensor | None = None,
    candidate_block_size: int = 0,
    candidate_write: bool = False,
    use_pcp: bool = False,
    pcp_shard_decode_requests: bool = False,
    cache_layout: str | None = None,
    dcp_rank: int = 0,
    dcp_world_size: int = 1,
    cp_interleave: int = 1,
) -> torch.Tensor:
    from vllm._aiter_ops import rocm_aiter_ops
    from vllm.model_executor.layers.sparse_attn_indexer import (
        _merge_dcp_topk_global,
        dcp_decode_logits_width,
    )

    if dcp_world_size > 1 and (compress_ratio != 1 or candidate_blocks is not None):
        raise NotImplementedError(
            "ROCm DCP indexing requires uncompressed full candidates"
        )

    # Decode scores only this rank's keys; keep the bound valid for graph replay.
    decode_max_model_len = dcp_decode_logits_width(
        max_model_len, dcp_world_size, cp_interleave
    )

    # careful! this will be None in dummy run
    forward_context = get_forward_context()
    attn_metadata = forward_context.attn_metadata
    from vllm.utils.torch_utils import _resolve_layer_name

    k_cache_prefix = _resolve_layer_name(k_cache_prefix)
    # assert isinstance(attn_metadata, dict)
    if not isinstance(attn_metadata, dict):
        # Profiling early-exit: reserve memory to account for runtime
        # allocations. Must be in the real impl, not the fake impl —
        # torch.compile calls the fake impl under FakeTensor mode where
        # workspace manager operations on the locked real workspace
        # would corrupt PyTorch's dispatch state.
        workspace_manager = current_workspace_manager()

        # Prefill k_fp8 and k_scale buffers, used by
        # rocm_aiter_sparse_attn_indexer's prefill path. PCP+DCP adds the
        # all-gather destination and the de-interleaved result.
        num_k_buffers = 3 if use_pcp and dcp_world_size > 1 else 1
        workspace_manager.get_simultaneous(
            *_prefill_k_workspace_specs(total_seq_lens, head_dim) * num_k_buffers
        )

        # Decode logits buffer, used by rocm_fp8_paged_mqa_logits.
        decode_rows = max_decode_logits_rows(hidden_states.shape[0])
        if _USE_FUSED_PAGED_MQA_LOGITS:
            decode_logits_workspace(decode_rows, decode_max_model_len)
        else:
            workspace_manager.get_simultaneous(
                (
                    (q_fp8.shape[1], decode_rows, decode_max_model_len),
                    torch.float32,
                ),
            )
        # Transient logits tensor peak memory, produced by
        # rocm_fp8_mqa_logits (prefill) and rocm_fp8_paged_mqa_logits
        # (decode). Prefill logits are bounded by
        # VLLM_SPARSE_INDEXER_MAX_LOGITS_MB via chunking in
        # split_indexer_prefill_chunks; decode logits are smaller.
        max_logits_elems = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
        max_logits = torch.empty(
            max_logits_elems, dtype=torch.uint8, device=hidden_states.device
        )
        # The DCP top-k merge allocates its candidates on top of the live
        # logits: run it at the largest row count a step can merge.
        merge_rows = decode_rows if use_pcp else hidden_states.shape[0]
        if dcp_world_size > 1 and topk_indices_buffer is not None and merge_rows:
            logits = max_logits.view(torch.float32)
            logits = logits[: logits.numel() // merge_rows * merge_rows]
            _merge_dcp_topk_global(
                logits.view(merge_rows, -1),
                topk_indices_buffer[:merge_rows, :topk_tokens].fill_(-1),
                topk_tokens,
                dcp_rank,
                dcp_world_size,
                cp_interleave,
                row_starts=torch.zeros(
                    merge_rows, dtype=torch.int32, device=hidden_states.device
                ),
            )
        if topk_indices_buffer is not None:
            reserve_shardq_exchange(k_cache_prefix, q_fp8, weights, topk_indices_buffer)

        return rocm_aiter_sparse_attn_indexer_fake(
            hidden_states,
            k_cache_prefix,
            kv_cache,
            q_fp8,
            k,
            weights,
            quant_block_size,
            scale_fmt,
            topk_tokens,
            head_dim,
            max_model_len,
            total_seq_lens,
            topk_indices_buffer,
            skip_k_cache_insert,
            compress_ratio,
            candidate_blocks,
            candidate_block_size,
            candidate_write,
            use_pcp,
            pcp_shard_decode_requests,
            cache_layout=cache_layout,
            dcp_rank=dcp_rank,
            dcp_world_size=dcp_world_size,
            cp_interleave=cp_interleave,
        )
    layer_attn_metadata = attn_metadata[k_cache_prefix]
    assert isinstance(layer_attn_metadata, DeepseekV32IndexerMetadata)
    assert topk_indices_buffer is not None
    assert scale_fmt is not None
    slot_mapping = layer_attn_metadata.slot_mapping
    has_decode = layer_attn_metadata.num_decodes > 0
    has_prefill = layer_attn_metadata.num_prefills > 0
    num_decode_tokens = layer_attn_metadata.num_decode_tokens
    pcp_partitioned = layer_attn_metadata.pcp_partitioned
    topk_indices_buffer[: hidden_states.shape[0]] = -1

    # during speculative decoding, k may be padded to the CUDA graph batch
    # size while slot_mapping only covers actual tokens.
    # Keep PCP padding so every rank contributes the same all-gather shape.
    num_tokens = slot_mapping.shape[0]
    if k is not None:
        if pcp_partitioned:
            num_tokens //= get_pcp_group().world_size
        k = k[:num_tokens]
    elif not skip_k_cache_insert:
        raise ValueError("k must be provided when skip_k_cache_insert is False")

    if not skip_k_cache_insert:
        k, slot_mapping = maybe_gather_indexer_k(
            k,
            slot_mapping,
            num_decode_tokens,
            pcp_partitioned,
            pcp_shard_decode_requests=pcp_shard_decode_requests,
        )
        indexer_k_quant_and_cache_triton(
            k,
            kv_cache,
            slot_mapping,
            quant_block_size,
            scale_fmt,
            cache_layout=cache_layout,
        )

    # C4A caches are block-flat by ratio; other block-flat callers pass
    # cache_layout="NORMAL" explicitly. The rest keep the auto-selected layout.
    resolved_cache_layout = cache_layout
    if resolved_cache_layout is None and indexer_k_is_c4a_block_flat(compress_ratio):
        resolved_cache_layout = "NORMAL"

    if has_prefill:
        prefill_metadata = layer_attn_metadata.prefill
        assert prefill_metadata is not None

        workspace_manager = current_workspace_manager()
        gather_specs: tuple[tuple[tuple[int, int], torch.dtype], ...] = ()
        pcp_chunks = [
            (c, c.pcp_deinterleave_idx)
            for c in prefill_metadata.chunks
            if c.pcp_deinterleave_idx is not None
        ]
        if pcp_chunks:
            gathered_rows = max(
                dcp_world_size * c.local_total_seq_lens for c, _ in pcp_chunks
            )
            out_rows = max(idx.shape[0] for _, idx in pcp_chunks)
            gather_specs = _prefill_k_workspace_specs(
                gathered_rows, head_dim
            ) + _prefill_k_workspace_specs(out_rows, head_dim)
        k_fp8_full, k_scale_full, *gather_bufs = workspace_manager.get_simultaneous(
            *_prefill_k_workspace_specs(total_seq_lens, head_dim), *gather_specs
        )
        # Under ShardQ the chunks index the shardq_gather_indices tokens. The
        # candidate source and consumers keep their rows in that order too.
        prefill_q, prefill_weights = q_fp8, weights
        if (indices := prefill_metadata.shardq_gather_indices) is not None:
            prefill_q, prefill_weights = q_fp8[indices], weights[indices]
        for chunk in prefill_metadata.chunks:
            deinterleave_idx = chunk.pcp_deinterleave_idx
            local_length = chunk.total_seq_lens
            cu_lens, token_to_seq = chunk.cu_seq_lens, chunk.token_to_seq
            if dcp_world_size > 1:
                # Gather this rank's KV shard. PCP+DCP all-gathers the shards
                # into the global token order below; DCP alone merges the
                # per-rank top-k instead.
                assert chunk.local_cu_seq_lens is not None
                local_length = chunk.local_total_seq_lens
                cu_lens = chunk.local_cu_seq_lens
                token_to_seq = (
                    torch.searchsorted(
                        cu_lens,
                        torch.arange(local_length, device=q_fp8.device),
                        right=True,
                    ).to(torch.int32)
                    - 1
                )
                # Under PCP+DCP every rank must still enter the all-gather.
                if local_length == 0 and deinterleave_idx is None:
                    selected = topk_indices_buffer[
                        chunk.token_start : chunk.token_end, :topk_tokens
                    ]
                    selected.fill_(-1)
                    _merge_dcp_topk_global(
                        torch.empty(
                            (selected.shape[0], 0),
                            dtype=torch.float32,
                            device=q_fp8.device,
                        ),
                        selected,
                        topk_tokens,
                        dcp_rank,
                        dcp_world_size,
                        cp_interleave,
                    )
                    continue
            k_fp8 = k_fp8_full[:local_length]
            k_scale = k_scale_full[:local_length]
            # Query-split sub-chunks of one request share the K workspace
            # filled by the first sub-chunk.
            if not chunk.skip_kv_gather and local_length > 0:
                cp_gather_indexer_k_quant_cache_triton(
                    kv_cache,
                    k_fp8,
                    k_scale,
                    chunk.block_table,
                    cu_lens,
                    token_to_seq=token_to_seq,
                    cache_layout=resolved_cache_layout,
                )
            if deinterleave_idx is not None:
                from vllm.model_executor.layers.sparse_attn_indexer import (
                    dcp_gather_kv_rows,
                )

                gathered_fp8, gathered_scale, out_fp8, out_scale = gather_bufs
                k_fp8 = dcp_gather_kv_rows(
                    k_fp8, deinterleave_idx, gathered_fp8, out_fp8
                )
                k_scale = dcp_gather_kv_rows(
                    k_scale, deinterleave_idx, gathered_scale, out_scale
                )
            logits = rocm_fp8_mqa_logits(
                prefill_q[chunk.token_start : chunk.token_end],
                (k_fp8, k_scale.view(torch.float32)),
                prefill_weights[chunk.token_start : chunk.token_end],
                chunk.cu_seqlen_ks,
                chunk.cu_seqlen_ke,
            )
            if candidate_blocks is not None:
                from vllm.model_executor.layers.sparse_attn_indexer import (
                    _apply_candidate_mask,
                    _select_candidate_blocks,
                )

                chunk_candidates = candidate_blocks[chunk.token_start : chunk.token_end]
                if candidate_write:
                    _select_candidate_blocks(
                        logits,
                        chunk.cu_seqlen_ks,
                        chunk.cu_seqlen_ke,
                        chunk_candidates.shape[1],
                        candidate_block_size,
                        chunk_candidates,
                    )
                else:
                    _apply_candidate_mask(
                        logits,
                        chunk.cu_seqlen_ks,
                        chunk.cu_seqlen_ke,
                        chunk_candidates,
                        candidate_block_size,
                    )
            topk_indices = topk_indices_buffer[
                chunk.token_start : chunk.token_end, :topk_tokens
            ]

            num_rows = logits.shape[0]

            if rocm_aiter_ops.is_indexer_top_k_supported(
                is_prefill=True,
                compress_ratio=compress_ratio,
                num_rows=num_rows,
                max_valid_seq_len=chunk.max_seqlen_k,
                topk_tokens=topk_tokens,
            ):
                launch_aiter_top_k_per_row_prefill(
                    logits,
                    chunk.cu_seqlen_ks,
                    chunk.cu_seqlen_ke,
                    topk_indices,
                    topk_tokens,
                )
            else:
                torch.ops._C.top_k_per_row_prefill(
                    logits,
                    chunk.cu_seqlen_ks,
                    chunk.cu_seqlen_ke,
                    topk_indices,
                    num_rows,
                    logits.stride(0),
                    logits.stride(1),
                    topk_tokens,
                )
            if deinterleave_idx is None:
                _merge_dcp_topk_global(
                    logits,
                    topk_indices,
                    topk_tokens,
                    dcp_rank,
                    dcp_world_size,
                    cp_interleave,
                    chunk.cu_seqlen_ks,
                )

        exchange_shardq_topk(
            k_cache_prefix, prefill_metadata, topk_indices_buffer, topk_tokens
        )

    if has_decode:
        decode_metadata = layer_attn_metadata.decode
        assert decode_metadata is not None
        # kv_cache size requirement [num_block, block_size, n_head, head_dim],
        # we only have [num_block, block_size, head_dim],
        kv_cache = kv_cache.unsqueeze(-2)
        decode_lens = decode_metadata.decode_lens
        if decode_metadata.requires_padding:
            # pad in edge case where we have short chunked prefill length <
            # decode_threshold since we unstrictly split
            # prefill and decode by decode_threshold
            # (currently set to 1 + speculative tokens)
            padded_q_fp8_decode_tokens = pack_seq_triton(
                q_fp8[:num_decode_tokens], decode_lens
            )
        else:
            padded_q_fp8_decode_tokens = q_fp8[:num_decode_tokens].reshape(
                decode_lens.shape[0], -1, *q_fp8.shape[1:]
            )
        # TODO: move and optimize below logic with triton kernels
        batch_size = padded_q_fp8_decode_tokens.shape[0]
        next_n = padded_q_fp8_decode_tokens.shape[1]
        assert batch_size == decode_metadata.seq_lens.shape[0]
        num_padded_tokens = batch_size * next_n

        logits = rocm_fp8_paged_mqa_logits(
            padded_q_fp8_decode_tokens,
            kv_cache,
            weights[:num_padded_tokens],
            decode_metadata.seq_lens,
            decode_metadata.block_table,
            decode_metadata.schedule_metadata,
            max_model_len=decode_max_model_len,
            compress_ratio=compress_ratio,
            cache_layout=cache_layout,
            dcp_world_size=dcp_world_size,
        )

        if candidate_blocks is not None:
            from vllm.model_executor.layers.sparse_attn_indexer import (
                _select_candidate_blocks,
            )

            num_rows = logits.shape[0]
            # Decode rows start at column 0 and the kernels take int32 ends, so
            # no starts tensor or dtype cast is needed. Rows sharing one
            # seq_len (next_n > 1 with per-request lens) are expanded in-kernel.
            visible = decode_metadata.seq_lens.reshape(-1)
            row_repeat = next_n if visible.numel() != num_rows else 1
            visible = visible[:num_rows]
            decode_candidates = candidate_blocks[:num_rows]
            if candidate_write:
                _select_candidate_blocks(
                    logits,
                    None,
                    visible,
                    decode_candidates.shape[1],
                    candidate_block_size,
                    decode_candidates,
                    row_repeat,
                )
            else:
                apply_candidate_mask_strided(
                    logits,
                    None,
                    visible,
                    decode_candidates,
                    candidate_block_size,
                    row_repeat,
                )

        topk_indices = topk_indices_buffer[:num_padded_tokens, :topk_tokens]
        num_rows = logits.shape[0]

        # FULL graphs are not keyed by context length, so use a replay-safe
        # upper bound when choosing the captured kernel.
        if forward_context.cudagraph_runtime_mode == CUDAGraphMode.FULL:
            max_compressed_seq_len = decode_max_model_len
        else:
            max_compressed_seq_len = layer_attn_metadata.max_seq_len // compress_ratio
        if rocm_aiter_ops.is_indexer_top_k_supported(
            is_prefill=False,
            compress_ratio=compress_ratio,
            num_rows=num_rows,
            max_valid_seq_len=max_compressed_seq_len,
            topk_tokens=topk_tokens,
        ) and not rocm_aiter_ops.dsv4_indexer_prefers_native_top_k(
            num_rows=num_rows,
            num_columns=logits.shape[1],
            topk_tokens=topk_tokens,
        ):
            rocm_aiter_ops.indexer_top_k_decode(
                logits,
                1,
                decode_metadata.seq_lens.reshape(-1),
                topk_indices,
                topk_tokens,
            )
        else:
            torch.ops._C.top_k_per_row_decode(
                logits,
                next_n,
                decode_metadata.seq_lens,
                topk_indices,
                num_rows,
                logits.stride(0),
                logits.stride(1),
                topk_tokens,
            )

        _merge_dcp_topk_global(
            logits,
            topk_indices,
            topk_tokens,
            dcp_rank,
            dcp_world_size,
            cp_interleave,
        )
        if decode_metadata.requires_padding:
            # if padded, we need to unpack
            # the topk indices removing padded tokens
            topk_indices = unpack_seq_triton(
                topk_indices.reshape(batch_size, next_n, topk_indices.shape[-1]),
                decode_lens,
            )
            topk_indices_buffer[:num_decode_tokens, : topk_indices.shape[-1]] = (
                topk_indices
            )

    return topk_indices_buffer
