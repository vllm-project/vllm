# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared GLM-5.3-Flash prefill pooling for CUDA and ROCm."""

from vllm.triton_utils import tl, triton


@triton.jit
def kpool_softmax(
    key_ptr,
    score_ptr,
    ape_ptr,
    tail_ptr,
    tslot_ptr,
    row,
    tslot,
    key_stride,
    score_stride,
    TAIL_BLOCK_ELEMS: tl.constexpr,
    KPOOL_HEAD: tl.constexpr,
    RING: tl.constexpr,
    POOL_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    """Pool a completed window, reading missing members from its request's tail."""
    offs = tl.arange(0, HEAD_DIM)
    if tail_ptr is not None:
        # The ring spans whole pools, so a completed pool never wraps.
        tail_end = (tslot // RING) * TAIL_BLOCK_ELEMS + (tslot % RING) * HEAD_DIM
    else:
        # Pre-grouped input has one output slot per complete pool.
        row = (row + 1) * POOL_SIZE - 1

    keys = ()
    scores = ()
    max_score = tl.full((HEAD_DIM,), -float("inf"), tl.float32)
    for slot in tl.static_range(POOL_SIZE):
        delta = POOL_SIZE - 1 - slot
        src = row - delta
        # A matching tail slot identifies both the request and the ring offset.
        if tail_ptr is not None and slot != POOL_SIZE - 1:
            prev = tl.load(tslot_ptr + src, mask=src >= 0, other=-1)
            from_batch = prev == tslot - delta
        else:
            from_batch = True
        if tail_ptr is None or from_batch:
            key = tl.load(key_ptr + src * key_stride + offs)
            score = tl.load(score_ptr + src * score_stride + offs).to(tl.float32)
        else:
            base = tail_end - delta * HEAD_DIM
            key = tl.load(tail_ptr + base + offs)
            score = tl.load(tail_ptr + base + KPOOL_HEAD + offs).to(tl.float32)
        score += tl.load(ape_ptr + slot * HEAD_DIM + offs)
        max_score = tl.maximum(max_score, score)
        keys += (key,)
        scores += (score,)

    acc = tl.full((HEAD_DIM,), 0.0, tl.float32)
    denom = tl.full((HEAD_DIM,), 0.0, tl.float32)
    for slot in tl.static_range(POOL_SIZE):
        prob = tl.exp(scores[slot] - max_score)
        denom += prob
        acc += keys[slot].to(tl.float32) * prob
    return (acc / denom).to(tl.bfloat16).to(tl.float32)
