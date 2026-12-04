# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""A fixed BF16 reduction tree for row-parallel matrix multiplication."""

import torch

from vllm.distributed import tensor_model_parallel_all_gather
from vllm.triton_utils import tl, triton

_LEAVES = 4
_BLOCK_K = 64
_SUPPORTED_TP = (1, 2, 4)


def four_leaf_unsupported_reason(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    *,
    unquantized: bool,
    reduce_results: bool,
    tp_size: int,
    global_k: int,
    local_k: int,
) -> str | None:
    if not unquantized:
        return "requires an unquantized linear method"
    if not reduce_results:
        return "requires reduce_results=True"
    if tp_size not in _SUPPORTED_TP:
        return "requires TP size 1, 2, or 4"
    if global_k <= 0 or global_k % (_LEAVES * _BLOCK_K):
        return "requires positive global K divisible by 256"
    if weight is None or x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return "requires BF16 activations and weights"
    if torch.version.hip is not None or not x.is_cuda or x.device != weight.device:
        return "requires activations and weights on the same CUDA device"
    if (
        x.layout != torch.strided
        or weight.layout != torch.strided
        or x.ndim == 0
        or weight.ndim != 2
        or weight.shape[0] == 0
        or weight.shape[1] != global_k // tp_size
        or x.shape[-1] != local_k
    ):
        return "requires dense row shards with matching input and weight dimensions"
    return None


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
        acc.to(tl.bfloat16, fp_downcast_rounding="rtne"),
        (rows[:, None] < M) & (cols[None, :] < N),
    )


@triton.jit
def _fold(P, Y, SIZE, LEAVES: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = i < SIZE
    a = tl.load(P + i, valid, 0).to(tl.float32)
    b = tl.load(P + SIZE + i, valid, 0).to(tl.float32)
    result = (a + b).to(tl.bfloat16, fp_downcast_rounding="rtne")
    if LEAVES == 4:
        c = tl.load(P + 2 * SIZE + i, valid, 0).to(tl.float32)
        d = tl.load(P + 3 * SIZE + i, valid, 0).to(tl.float32)
        right = (c + d).to(tl.bfloat16, fp_downcast_rounding="rtne")
        result = (result.to(tl.float32) + right.to(tl.float32)).to(
            tl.bfloat16, fp_downcast_rounding="rtne"
        )
    tl.store(Y + i, result, valid)


def _fold_leaves(partials: torch.Tensor) -> torch.Tensor:
    leaves, m, n = partials.shape
    if leaves == 1:
        return partials[0]
    output = partials.new_empty((m, n))
    if m:
        block = 1024
        _fold[(triton.cdiv(m * n, block),)](partials, output, m * n, leaves, block)
    return output


@torch.library.custom_op("vllm::four_leaf_matmul", mutates_args=())
def _matmul(x: torch.Tensor, weight: torch.Tensor, tp_size: int) -> torch.Tensor:
    m, local_k = x.shape
    n = weight.shape[0]
    leaves = _LEAVES // tp_size
    partials = x.new_empty((leaves, m, n))
    if m:
        # Keep the tensor-core tile fixed as the number of input rows changes.
        bm, bn = 16, 128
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
            num_warps=4,
            num_stages=3,
        )
    return _fold_leaves(partials)


@_matmul.register_fake
def _matmul_fake(x, weight, tp_size):
    return x.new_empty((x.shape[0], weight.shape[0]))


@torch.library.custom_op("vllm::four_leaf_rank_fold", mutates_args=())
def _rank_fold(gathered: torch.Tensor, tp_size: int) -> torch.Tensor:
    rows, n = gathered.shape
    return _fold_leaves(gathered.reshape(tp_size, rows // tp_size, n))


@_rank_fold.register_fake
def _rank_fold_fake(gathered, tp_size):
    return gathered.new_empty((gathered.shape[0] // tp_size, gathered.shape[1]))


def row_parallel_four_leaf(
    x: torch.Tensor, weight: torch.Tensor, tp_size: int
) -> torch.Tensor:
    output = _matmul(x.reshape(-1, x.shape[-1]), weight, tp_size)
    if tp_size > 1 and output.shape[0]:
        # Local subtrees cover consecutive leaves in TP rank order.
        gathered = tensor_model_parallel_all_gather(output, dim=0)
        output = _rank_fold(gathered, tp_size)
    return output.reshape(*x.shape[:-1], weight.shape[0])
