# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""A fixed FP32 reduction tree for BF16 row-parallel matrix multiplication.

The shared local and distributed tree follows the Tree-Based Invariant
Kernels (TBIK) approach described by Zhang et al. (arXiv:2511.17826).
"""

import torch

from vllm.distributed import tensor_model_parallel_all_gather
from vllm.triton_utils import tl, triton

_LEAVES = 8
_BLOCK_K = 64
_SUPPORTED_TP = (1, 2, 4, 8)


def validate_tp_invariant_geometry(tp_size: int, global_k: int) -> None:
    if tp_size not in _SUPPORTED_TP:
        raise ValueError("VLLM_TP_INVARIANT: requires TP size 1, 2, 4, or 8")
    if global_k <= 0 or global_k % (_LEAVES * _BLOCK_K):
        raise ValueError(
            "VLLM_TP_INVARIANT: requires positive global K divisible by 512"
        )


@triton.jit(do_not_specialize=["M"])
def _leaf_matmul(
    X,
    W,
    P,
    M,
    N: tl.constexpr,
    LEAF_K: tl.constexpr,
    SX0: tl.constexpr,
    SX1: tl.constexpr,
    SW0: tl.constexpr,
    SW1: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    leaf = tl.program_id(2)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(0, LEAF_K, BK):
        k = leaf * LEAF_K + start + tl.arange(0, BK)
        x = tl.load(X + rows[:, None] * SX0 + k[None, :] * SX1, rows[:, None] < M, 0)
        w = tl.load(W + k[:, None] * SW1 + cols[None, :] * SW0, cols[None, :] < N, 0)
        acc = tl.dot(x, w, acc)
    offset = (leaf.to(tl.int64) * M + rows.to(tl.int64))[:, None] * N + cols[None, :]
    tl.store(
        P + offset,
        acc,
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@triton.jit
def _pair(P, i, size, valid, FIRST: tl.constexpr):
    return tl.load(P + FIRST * size + i, valid, 0) + tl.load(
        P + (FIRST + 1) * size + i, valid, 0
    )


@triton.jit
def _fold(P, Y, SIZE, LEAVES: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = i < SIZE
    result = _pair(P, i, SIZE, valid, 0)
    if LEAVES >= 4:
        result = result + _pair(P, i, SIZE, valid, 2)
    if LEAVES == 8:
        right = _pair(P, i, SIZE, valid, 4) + _pair(P, i, SIZE, valid, 6)
        result = result + right
    if Y.dtype.element_ty == tl.bfloat16:
        result = result.to(tl.bfloat16, fp_downcast_rounding="rtne")
    tl.store(Y + i, result, valid)


def _fold_leaves(partials: torch.Tensor, final: bool) -> torch.Tensor:
    leaves, m, n = partials.shape
    if leaves == 1:
        return partials[0]
    dtype = torch.bfloat16 if final else torch.float32
    output = partials.new_empty((m, n), dtype=dtype)
    if m:
        block = 1024
        _fold[(triton.cdiv(m * n, block),)](partials, output, m * n, leaves, block)
    return output


def _output_tile(m: int) -> tuple[int, int, int, int]:
    if m < 64:
        return 16, 64, 4, 3
    if m < 256:
        return 64, 64, 4, 3
    return 64, 128, 4, 3


@torch.library.custom_op("vllm::tp_invariant_matmul", mutates_args=())
def _matmul(x: torch.Tensor, weight: torch.Tensor, tp_size: int) -> torch.Tensor:
    m, local_k = x.shape
    n = weight.shape[0]
    leaves = _LEAVES // tp_size
    partials = x.new_empty((leaves, m, n), dtype=torch.float32)
    if m:
        bm, bn, warps, stages = _output_tile(m)
        _leaf_matmul[(triton.cdiv(m, bm), triton.cdiv(n, bn), leaves)](
            x,
            weight,
            partials,
            m,
            n,
            local_k // leaves,
            *x.stride(),
            *weight.stride(),
            bm,
            bn,
            _BLOCK_K,
            num_warps=warps,
            num_stages=stages,
        )
    return _fold_leaves(partials, final=tp_size == 1)


@_matmul.register_fake
def _matmul_fake(x, weight, tp_size):
    dtype = torch.bfloat16 if tp_size == 1 else torch.float32
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=dtype)


@torch.library.custom_op("vllm::tp_invariant_rank_fold", mutates_args=())
def _rank_fold(gathered: torch.Tensor, tp_size: int) -> torch.Tensor:
    rows, n = gathered.shape
    return _fold_leaves(gathered.reshape(tp_size, rows // tp_size, n), final=True)


@_rank_fold.register_fake
def _rank_fold_fake(gathered, tp_size):
    return gathered.new_empty(
        (gathered.shape[0] // tp_size, gathered.shape[1]), dtype=torch.bfloat16
    )


def row_parallel_tp_invariant(
    x: torch.Tensor, weight: torch.Tensor, tp_size: int
) -> torch.Tensor:
    if (
        x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not x.is_cuda
        or torch.version.hip is not None
        or x.device != weight.device
        or x.layout != torch.strided
        or x.ndim == 0
        or x.shape[-1] != weight.shape[1]
    ):
        raise ValueError("VLLM_TP_INVARIANT: requires matching dense CUDA BF16 shards")
    output = _matmul(x.reshape(-1, x.shape[-1]), weight, tp_size)
    if tp_size > 1 and output.shape[0]:
        # Local subtrees cover consecutive leaves in TP rank order.
        gathered = tensor_model_parallel_all_gather(output, dim=0)
        output = _rank_fold(gathered, tp_size)
    return output.to(torch.bfloat16).reshape(*x.shape[:-1], weight.shape[0])
