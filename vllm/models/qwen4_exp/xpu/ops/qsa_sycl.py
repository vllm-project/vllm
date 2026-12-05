# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""QSA sparse paged attention through the vllm-xpu-kernels SYCL op.

``Qwen4ExpQSAImpl.attend`` hands BF16 KV caches to
``vllm_xpu_kernels.qwen4_exp.qsa_sparse_attention`` when the installed
vllm-xpu-kernels provides it and keeps the Triton kernel otherwise (older
vllm-xpu-kernels, FP8 caches, resolved-row ``valid_counts`` calls).
``VLLM_XPU_QWEN4_QSA_SYCL=0`` forces the Triton kernel.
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
    (``indices`` [rows, block_topk], -1 padded) over a BF16 paged cache.
    """
    op = _sycl_qsa_op()
    if (
        op is None
        or positions is None
        or compress_ratio <= 0
        or q.dtype != torch.bfloat16
        or k_cache.dtype != torch.bfloat16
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
