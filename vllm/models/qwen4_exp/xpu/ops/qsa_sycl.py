# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QSA sparse paged attention through the vllm-xpu-kernels SYCL op.

``Qwen4ExpQSAImpl.attend`` hands small BF16 calls (decode of a few requests:
fewer than ``SYCL_BF16_ROW_HEADS_LIMIT`` query rows x KV heads) to
``vllm_xpu_kernels.qwen4_exp.qsa_sparse_attention`` when the installed
vllm-xpu-kernels provides it, and keeps the Triton kernel otherwise (larger
calls such as prefill, older vllm-xpu-kernels, FP8 caches, resolved-row
``valid_counts`` calls). ``VLLM_XPU_QWEN4_QSA_SYCL=0`` forces the Triton kernel.

``int8_per_token_head`` caches run only through the SYCL op (there is no
Triton INT8 QSA kernel on XPU). Each (slot, kv head) packs
``[K | K scale | V | V scale]``: ``head_dim`` int8 values per side followed by
one float32 dequant scale padded to 16 bytes, which keeps every K and V row
16-byte aligned for vectorized loads.
"""

import functools
from collections.abc import Callable

import torch

import vllm.envs as envs
from vllm.logger import init_logger

logger = init_logger(__name__)


@functools.cache
def _sycl_qsa_op() -> Callable | None:
    if not envs.VLLM_XPU_QWEN4_QSA_SYCL:
        return None
    try:
        from vllm_xpu_kernels.qwen4_exp import qsa_sparse_attention
    except ImportError:
        return None
    logger.info_once("Qwen4Exp QSA: using the vllm-xpu-kernels SYCL kernel")
    return qsa_sparse_attention


def sycl_qsa_available() -> bool:
    return _sycl_qsa_op() is not None


# Over a BF16 cache the SYCL op is faster than the Triton kernel while query
# rows x KV heads stays below this (measured on an Arc Pro B70 at TP1 and TP2);
# from there on, Triton's split-K launch config wins, so larger calls stay on it.
SYCL_BF16_ROW_HEADS_LIMIT = 32


def sycl_qsa_preferred(num_rows: int, num_kv_heads: int) -> bool:
    """Whether a BF16 QSA call of this size should run through the SYCL op."""
    return num_rows * num_kv_heads < SYCL_BF16_ROW_HEADS_LIMIT


INT8_ROW_PAD = 16


def int8_per_token_head_slot_size(head_dim: int) -> int:
    """Bytes per (slot, kv head) of an int8_per_token_head QSA cache (K + V)."""
    return 2 * (head_dim + INT8_ROW_PAD)


def split_int8_per_token_head_cache(
    kv_cache: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Views of a ``[blocks, kv_heads, page, 2 * (head_dim + 16)]`` int8 cache.

    Returns K and V data ``[blocks, page, kv_heads, head_dim]`` (int8) and K and
    V scales ``[blocks, page, kv_heads]`` (float32), all aliasing ``kv_cache``.
    """
    assert kv_cache.dtype == torch.int8 and kv_cache.shape[-1] % 2 == 0
    padded = kv_cache.shape[-1] // 2
    head_dim = padded - INT8_ROW_PAD
    key_rows, value_rows = kv_cache.transpose(1, 2).split(padded, dim=-1)
    return (
        key_rows[..., :head_dim],
        value_rows[..., :head_dim],
        key_rows[..., head_dim : head_dim + 4].view(torch.float32).squeeze(-1),
        value_rows[..., head_dim : head_dim + 4].view(torch.float32).squeeze(-1),
    )


def try_sycl_qsa_sparse_paged_attention(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    indices: torch.Tensor,
    block_table: torch.Tensor,
    token_to_req: torch.Tensor,
    out: torch.Tensor,
    *,
    output_gate: torch.Tensor,
    positions: torch.Tensor | None,
    compress_ratio: int,
    k_scale_cache: torch.Tensor | None = None,
    v_scale_cache: torch.Tensor | None = None,
) -> bool:
    """Run QSA with the SYCL op if it covers this call; return whether it ran.

    Takes the same compressed-block-ID form as ``qsa_sparse_paged_attention``
    (``indices`` [rows, block_topk], -1 padded) over a BF16 paged cache
    ``[blocks, page, kv_heads, head_dim]``, or over an int8 cache with its
    ``k_scale_cache``/``v_scale_cache`` views. Declines BF16 calls too large
    for the SYCL op to win (see ``sycl_qsa_preferred``); int8 calls have no
    Triton kernel to fall back to and always run.
    """
    is_int8 = k_cache.dtype == torch.int8
    op = _sycl_qsa_op()
    if (
        op is None
        or positions is None
        or compress_ratio <= 0
        or q.dtype != torch.bfloat16
        or k_cache.dtype not in (torch.bfloat16, torch.int8)
        or (is_int8 and (k_scale_cache is None or v_scale_cache is None))
        or (not is_int8 and not sycl_qsa_preferred(q.shape[0], k_cache.shape[-2]))
        or out.shape != q.shape
        or not output_gate.is_contiguous()
    ):
        return False
    # The gate may arrive flattened to [rows, heads * head_dim]; the Triton
    # kernel views it with the query's shape, and so does the SYCL op.
    op(
        q,
        k_cache,
        v_cache,
        indices.to(torch.int32),
        positions.to(torch.int64),
        block_table.to(torch.int32),
        token_to_req.to(torch.int32),
        output_gate.view_as(q),
        compress_ratio=compress_ratio,
        out=out,
        k_scale_cache=k_scale_cache if is_int8 else None,
        v_scale_cache=v_scale_cache if is_int8 else None,
    )
    return True
