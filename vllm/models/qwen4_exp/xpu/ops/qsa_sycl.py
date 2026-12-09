# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QSA sparse paged attention through the vllm-xpu-kernels SYCL op.

``Qwen4ExpQSAImpl.attend`` hands small BF16 calls (decode of a few requests:
fewer than ``SYCL_BF16_ROW_HEADS_LIMIT`` query rows x KV heads) to
``vllm_xpu_kernels.qwen4_exp.qsa_sparse_attention`` when the installed
vllm-xpu-kernels provides it, and keeps the Triton kernel otherwise (larger
calls such as prefill, older vllm-xpu-kernels, FP8 caches, resolved-row
``valid_counts`` calls). ``VLLM_XPU_QWEN4_QSA_SYCL=0`` forces the Triton kernel.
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
) -> bool:
    """Run QSA with the SYCL op if it covers this call; return whether it ran.

    Takes the same compressed-block-ID form as ``qsa_sparse_paged_attention``
    (``indices`` [rows, block_topk], -1 padded) over a BF16 paged cache
    ``[blocks, page, kv_heads, head_dim]``. Declines calls too large for the
    SYCL op to win (see ``sycl_qsa_preferred``).
    """
    op = _sycl_qsa_op()
    if (
        op is None
        or positions is None
        or compress_ratio <= 0
        or q.dtype != torch.bfloat16
        or k_cache.dtype != torch.bfloat16
        or not sycl_qsa_preferred(q.shape[0], k_cache.shape[-2])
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
    )
    return True
