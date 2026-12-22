# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Paged MXFP4 scoring for V4.1 candidate consumers in SM80 prefill.

The source layer has already chosen the blocks. Sort the logical block IDs,
score their keys directly from the cache, and reuse the decode selector on
the resulting narrow rows. That selector returns positions in ascending
order, taking lower positions first on threshold ties. The stock prefill
selector allows any tied positions and does not guarantee order.
"""

import torch

from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerPrefillMetadata,
    dense_logits_rows,
)

from .row_shard import PrefillRowShard
from .topk import decode_topk

_BLOCKS = 2048
_WIDTH = _BLOCKS * 8
# Per row, in 32-bit words: scores, two int64 page offsets and one int32
# block ID per candidate, a [32, 128] BF16 query and two lengths.
_WORDS_PER_ROW = _WIDTH + 5 * _BLOCKS + 32 * 128 // 2 + 2


def _supported(
    prefill: DeepseekV32IndexerPrefillMetadata,
    num_decode_tokens: int,
    cache: torch.Tensor,
    q: torch.Tensor,
    qscale: torch.Tensor,
    weights: torch.Tensor,
    out: torch.Tensor,
    candidates: torch.Tensor,
) -> bool:
    # Decide for the whole step: a later chunk may reuse the gathered keys
    # of an earlier one, so switching back mid-step could read stale keys.
    if not prefill.chunks or any(
        not 2 * _WIDTH <= chunk.max_seqlen_k <= 1 << 20 for chunk in prefill.chunks
    ):
        return False
    rows = q.size(0)
    device = q.device
    if not (
        q.is_cuda
        and hasattr(torch.ops._C, "dsv41_sm80_candidate_logits")
        and all(x.device == device for x in (cache, qscale, weights, out, candidates))
        and q.shape == (rows, 32, 64)
        and q.dtype == torch.uint8
        and q.is_contiguous()
        and qscale.shape == (rows, 32, 4)
        and qscale.dtype == torch.uint8
        and qscale.is_contiguous()
        and weights.shape == (rows, 32)
        and weights.dtype == torch.float32
        and cache.ndim == 3
        and cache.dtype == torch.uint8
        and 0 < cache.size(0) < 2**31
        and 8 <= cache.size(1) <= 65536
        and cache.size(1) % 8 == 0
        and cache.size(2) >= 68
        and cache.stride(2) == 1
        and cache.stride(1) >= 68
        and cache.stride(0) >= 68 * cache.size(1)
        and cache.stride(0) % 16 == 0
        and cache.data_ptr() % 16 == 0
        and candidates.ndim == 2
        and candidates.size(0) >= rows
        and candidates.size(1) == _BLOCKS
        and candidates.dtype == torch.int32
        and candidates.stride(1) == 1
        and out.ndim == 2
        and out.size(0) >= rows
        and out.size(1) == 512
        and out.dtype == torch.int32
        and out.is_contiguous()
    ):
        return False

    def vector(x: torch.Tensor, size: int) -> bool:
        return (
            x.device == device
            and x.dtype == torch.int32
            and x.shape == (size,)
            and x.is_contiguous()
        )

    for chunk in prefill.chunks:
        table = chunk.block_table
        count = chunk.token_end - chunk.token_start
        if not (
            0 <= num_decode_tokens <= chunk.token_start <= chunk.token_end <= rows
            and vector(chunk.cu_seqlen_ks, count)
            and vector(chunk.cu_seqlen_ke, count)
            and 0 < chunk.total_seq_lens < 2**31
            and vector(chunk.token_to_seq, chunk.total_seq_lens)
            and table.device == device
            and table.dtype == torch.int32
            and table.ndim == 2
            and table.stride(1) == 1
            and 0 < table.size(0) < 2**31
            and 0 < table.size(1) < 2**31
            and chunk.local_total_seq_lens == chunk.total_seq_lens
            and chunk.pcp_deinterleave_idx is None
        ):
            return False
    return True


def try_candidate_prefill(
    prefill: DeepseekV32IndexerPrefillMetadata,
    num_decode_tokens: int,
    cache: torch.Tensor,
    q: torch.Tensor,
    qscale: torch.Tensor,
    weights: torch.Tensor,
    out: torch.Tensor,
    candidates: torch.Tensor,
) -> bool:
    """Write only prefill rows, or return False without changing any output."""
    if not _supported(
        prefill, num_decode_tokens, cache, q, qscale, weights, out, candidates
    ):
        return False

    shard = PrefillRowShard.from_metadata(prefill, num_decode_tokens)
    # Bound resident score and planning buffers at about 56 MiB.
    step = min(512, dense_logits_rows(_WORDS_PER_ROW))
    with torch.accelerator.device_index(q.device.index):
        for chunk in prefill.chunks:
            first, end = chunk.token_start, chunk.token_end
            starts, ends = chunk.cu_seqlen_ks, chunk.cu_seqlen_ke
            if shard is not None:
                window = shard.narrow(chunk)
                if window is None:
                    continue
                first, end, starts, ends = window
            for lo in range(first, end, step):
                hi = min(lo + step, end)
                rows = slice(lo - first, hi - first)
                scores, lengths, ordered, key_lens = (
                    torch.ops._C.dsv41_sm80_candidate_logits(
                        q[lo:hi],
                        qscale[lo:hi],
                        cache,
                        weights[lo:hi].contiguous(),
                        starts[rows],
                        ends[rows],
                        chunk.token_to_seq,
                        chunk.block_table,
                        candidates[lo:hi],
                        chunk.max_seqlen_k,
                    )
                )
                decode_topk(
                    scores,
                    lengths,
                    out[lo:hi],
                    candidates=ordered,
                    candidate_block_size=8,
                    key_lens=key_lens,
                )
                del scores, lengths, ordered, key_lens
    if shard is not None:
        shard.exchange_topk(out, 512)
    return True
