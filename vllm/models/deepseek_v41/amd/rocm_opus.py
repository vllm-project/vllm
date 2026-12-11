# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek V4.1 sparse MLA on gfx1250 through aiter's OPUS v4.1 a8w8 kernel,
which reads the V4.1 528 B MXFP8 KV records (see common/ops/cache_utils.py)
in place."""

import functools

import torch

from vllm._aiter_ops import rocm_aiter_ops
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.models.deepseek_v41.common.ops.cache_utils import V41_BYTES_PER_TOKEN
from vllm.platforms.rocm import on_gfx1250
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

_DIM = 512


@functools.cache
def opus_sparse_mla_enabled() -> bool:
    """gfx1250 with aiter enabled and an aiter that ships the v4.1 OPUS op."""
    if not rocm_aiter_ops.is_enabled() or not on_gfx1250():
        return False
    try:
        from aiter.ops.mla_sparse_prefill import mla_sparse_prefill_v41  # noqa: F401
    except ImportError:
        logger.warning_once(
            "aiter has no mla_sparse_prefill_v41; DeepSeek V4.1 keeps the "
            "Triton sparse MLA and the V4 KV record."
        )
        return False
    logger.info_once("DeepSeek V4.1: V4.1 MXFP8 KV records with aiter OPUS sparse MLA.")
    return True


def _rows(cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """(values [rows, 512] fp8, scales [rows, 16] uint8, block_size,
    rows_per_block) of a paged V4.1 record cache [blocks, block_size, 528]
    whose block stride is a whole number of records."""
    assert cache.dtype == torch.uint8 and cache.dim() == 3, (cache.dtype, cache.shape)
    num_blocks, block_size, rec = cache.shape
    assert rec == V41_BYTES_PER_TOKEN
    assert cache.stride(1) == rec and cache.stride(2) == 1
    assert cache.stride(0) % rec == 0, (
        f"V4.1 record cache block stride {cache.stride(0)} is not a whole "
        f"number of {rec} B records"
    )
    rows_per_block = cache.stride(0) // rec
    assert rows_per_block >= block_size
    flat = cache.as_strided(
        ((num_blocks - 1) * rows_per_block + block_size, rec), (rec, 1)
    )
    return (
        flat[:, :_DIM].view(torch.float8_e4m3fn),
        flat[:, _DIM:],
        block_size,
        rows_per_block,
    )


@triton.jit
def _slot_to_row_kernel(
    src, dst, n, BLOCK_SIZE: tl.constexpr, ROWS_PER_BLOCK, BLOCK: tl.constexpr
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    slot = tl.load(src + offs, mask=mask)
    row = (slot // BLOCK_SIZE) * ROWS_PER_BLOCK + slot % BLOCK_SIZE
    tl.store(dst + offs, row, mask=mask)


def _slot_rows(
    indices: torch.Tensor, block_size: int, rows_per_block: int
) -> torch.Tensor:
    """Cache rows of int32 paged slots, computed once per index tensor and
    layout a step. The memo holds the source tensor, so its id is not reused
    while cached."""
    if rows_per_block == block_size:
        return indices
    memo = None
    if is_forward_context_available():
        memo = get_forward_context().__dict__.setdefault("_dsv41_opus_slot_rows", {})
        key = (id(indices), block_size, rows_per_block)
        hit = memo.get(key)
        if hit is not None:
            return hit[1]
    assert indices.dtype == torch.int32 and indices.is_contiguous()
    rows = torch.empty_like(indices)
    n = indices.numel()
    if n:
        _slot_to_row_kernel[(triton.cdiv(n, 1024),)](
            indices,
            rows,
            n,
            BLOCK_SIZE=block_size,
            ROWS_PER_BLOCK=rows_per_block,
            BLOCK=1024,
        )
    if memo is not None:
        memo[key] = (indices, rows)
    return rows


_EMPTY: dict[torch.device, torch.Tensor] = {}


def _empty_csr(n: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    buf = _EMPTY.get(device)
    if buf is None or buf.numel() < n + 1:
        buf = torch.zeros(max(n + 1, 1 << 16), dtype=torch.int32, device=device)
        _EMPTY[device] = buf
    return buf[:1], buf[: n + 1]


def opus_sparse_mla(
    q: torch.Tensor,
    output: torch.Tensor,
    swa_cache: torch.Tensor,
    swa_indices: torch.Tensor,
    swa_indptr: torch.Tensor,
    compressed_cache: torch.Tensor | None,
    topk_indices: torch.Tensor | None,
    topk_indptr: torch.Tensor | None,
    attn_sink: torch.Tensor | None,
    scale: float,
) -> None:
    """Sparse MLA of rotated BF16 `q` [N, H, 512] over the SWA slots and, for
    compressed layers, the top-k compressed slots (int32 CSR lists of paged
    slots) into rotated BF16 `output` [N, H, 512]. `q` is quantized to group32
    MXFP8 first."""
    from aiter.ops.mla_sparse_prefill import mla_sparse_prefill_v41

    from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
        mxfp8_e4m3_quantize,
    )

    n, h, d = q.shape
    assert d == _DIM and output.shape == q.shape, (q.shape, output.shape)
    if n == 0:
        return
    q_values, q_scales = mxfp8_e4m3_quantize(q.reshape(n * h, d))
    q_values = q_values.view(n, h, d)
    q_scales = q_scales.view(n, h, d // 32)

    swa_values, swa_scales, bs, rpb = _rows(swa_cache)
    swa_indices = _slot_rows(swa_indices, bs, rpb)
    if compressed_cache is None:
        assert topk_indices is None and topk_indptr is None
        extra_values, extra_scales = swa_values, swa_scales
        topk_indices, topk_indptr = _empty_csr(n, q.device)
    else:
        assert topk_indices is not None and topk_indptr is not None
        extra_values, extra_scales, bs, rpb = _rows(compressed_cache)
        topk_indices = _slot_rows(topk_indices, bs, rpb)
    mla_sparse_prefill_v41(
        q_values,
        q_scales,
        swa_values,
        swa_scales,
        swa_indices,
        swa_indptr,
        extra_values,
        extra_scales,
        topk_indices,
        topk_indptr,
        attn_sink,
        scale,
        out=output,
    )
