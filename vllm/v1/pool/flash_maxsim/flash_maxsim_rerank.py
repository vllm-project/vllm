# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Flash-MaxSim rerank: one query vs variable-length docs in a packed tensor.

The kernel reads doc embeddings directly from a packed [total_tokens, d]
tensor using per-doc (offset, length) pairs — no padding, no per-doc
tensors, no materialised [B, Lq, Ld] similarity tensor.
"""

from functools import cache

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import next_power_of_2


@cache
def _smem_budget(device: int) -> int:
    props = triton.runtime.driver.active.utils.get_device_properties(device)
    return int(props["max_shared_mem"])


def _rerank_config(d: int, smem_budget: int) -> tuple[int, int, int]:
    """Choose one tile per embedding width and device, independent of lengths."""
    d_pad = next_power_of_2(max(d, 16))
    for bq, bd in ((32, 64), (32, 32), (16, 32)):
        # On Turing, Triton reserves twice the fp16 input tile footprint.
        if (bq + bd) * d_pad * 4 <= smem_budget:
            return d_pad, bq, bd
    # Try the smallest tile even if the conservative estimate exceeds the budget.
    return d_pad, 16, 16


@triton.jit(do_not_specialize=["Lq"])
def _maxsim_rerank_kernel(
    Q_ptr,
    D_ptr,
    doc_offsets_ptr,
    doc_lengths_ptr,
    scores_ptr,
    Lq,
    d: tl.constexpr,
    d_pad: tl.constexpr,
    stride_q_t,
    stride_q_d,
    stride_d_t,
    stride_d_d,
    BLOCK_Q: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    """One program per doc. Q shared (read from same location). D scattered."""
    pid = tl.program_id(0)

    # Each doc has its own offset and length in the batch tensor.
    # int64: (d_start + d_off) * stride overflows int32 past ~16.7M batch
    # tokens. The host-side offsets tensor stays int32.
    d_start = tl.load(doc_offsets_ptr + pid).to(tl.int64)
    d_len = tl.load(doc_lengths_ptr + pid).to(tl.int32)

    k_off = tl.arange(0, d_pad)
    k_mask = k_off < d
    score_acc = tl.zeros([], dtype=tl.float32)

    # Q is shared — always read from start of Q_ptr
    for q_blk in range(0, Lq, BLOCK_Q):
        q_off = q_blk + tl.arange(0, BLOCK_Q)
        q_valid = q_off < Lq

        Q_block = tl.load(
            Q_ptr + q_off[:, None] * stride_q_t + k_off[None, :] * stride_q_d,
            mask=q_valid[:, None] & k_mask[None, :],
            other=0.0,
        ).to(tl.float16)

        m = tl.full([BLOCK_Q], float("-inf"), dtype=tl.float32)

        for d_blk in range(0, d_len, BLOCK_D):
            d_off = d_blk + tl.arange(0, BLOCK_D)
            d_valid = d_off < d_len

            D_block = tl.load(
                D_ptr
                + (d_start + d_off[:, None]) * stride_d_t
                + k_off[None, :] * stride_d_d,
                mask=d_valid[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float16)

            S = tl.dot(Q_block, tl.trans(D_block))
            S = tl.where(d_valid[None, :], S, float("-inf"))
            m = tl.maximum(m, tl.max(S, axis=1))

        m = tl.where(q_valid, m, 0.0)
        score_acc += tl.sum(m)

    tl.store(scores_ptr + pid, score_acc)


def flash_maxsim_rerank_direct(
    Q: torch.Tensor,
    batch_tensor: torch.Tensor,
    doc_offsets: torch.Tensor,
    doc_lengths: torch.Tensor,
    max_seqlen_d: int | None = None,
) -> torch.Tensor:
    """Return one fp32 MaxSim score per document for a query of shape `[Lq, d]`.

    Each program reads its token offset and length in the packed
    `[total_tokens, d]` tensor. `max_seqlen_d` is accepted for compatibility.
    """
    assert Q.dim() == 2, f"Q must be 2D [Lq, d], got {Q.dim()}D"
    assert batch_tensor.dim() == 2, (
        f"batch_tensor must be 2D, got {batch_tensor.dim()}D"
    )
    assert Q.shape[1] == batch_tensor.shape[1]
    assert Q.is_cuda, f"Q must be on CUDA, got {Q.device}"
    assert batch_tensor.is_cuda, f"D must be on CUDA, got {batch_tensor.device}"
    Lq, d = Q.shape
    B = doc_offsets.shape[0]

    Q = Q.contiguous().half()
    D_tensor = batch_tensor.contiguous().half()

    doc_offsets = doc_offsets.to(torch.int32).contiguous()
    doc_lengths = doc_lengths.to(torch.int32).contiguous()
    scores = torch.empty(B, device=Q.device, dtype=torch.float32)

    if B == 0:
        return scores

    d_pad, block_q, block_d = _rerank_config(d, _smem_budget(Q.get_device()))

    # Pad Q dimension if needed (Q is small, safe to copy).
    # D is NOT padded — the kernel uses k_mask to handle d < d_pad.
    if d < d_pad:
        Q_pad = torch.zeros(Lq, d_pad, device=Q.device, dtype=Q.dtype)
        Q_pad[:, :d] = Q
    else:
        Q_pad = Q

    _maxsim_rerank_kernel[(B,)](
        Q_pad,
        D_tensor,
        doc_offsets,
        doc_lengths,
        scores,
        Lq,
        d,
        d_pad,
        Q_pad.stride(0),
        Q_pad.stride(1),
        D_tensor.stride(0),
        D_tensor.stride(1),
        BLOCK_Q=block_q,
        BLOCK_D=block_d,
        num_warps=4 if block_q == 32 else 2,
        num_stages=2,
    )
    return scores
