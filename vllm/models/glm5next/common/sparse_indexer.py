# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared helpers for the glm5next sparse attention indexer (kpool) layers."""

from typing import Any

import torch

from vllm.model_executor.layers.attention.kv_transfer_utils import (
    maybe_notify_indexer_topk_ready,
    maybe_save_kv_layer,
)

RADIX_TOPK_WORKSPACE_SIZE = 1024 * 1024

# MXFP4 layout: 2 values packed per byte, ue8m0 (1-byte) scale per block of 32.
MXFP4_BLOCK_SIZE = 32


def _build_decode_scatter_indices(
    decode_lens: torch.Tensor,
    num_requests: int,
    n: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token (request id, intra-request index) for a non-uniform decode
    batch. `n` is the graph-padded token count and may be larger than
    `decode_lens.sum()` under adaptive verification. All graph-padding tokens
    are mapped to a dummy request that is appended as the last one
    (`idx=num_requests`).

    Shared by every `_scatter_decode_tokens_by_request` call in a step:
    building it per call would repeat the same repeat_interleave/cumsum chain
    up to 5x per layer on the eager decode break.
    """
    device = decode_lens.device
    dl = decode_lens.to(torch.int64)
    # FULL CUDA graphs pad to the captured token count. Adaptive verification
    # changes the live per-request lengths only on the GPU, so the padding
    # amount must remain device-resident too.
    graph_padding = n - dl.sum()
    dl_with_dummy = torch.cat((dl, graph_padding.reshape(1)))
    req_id = torch.repeat_interleave(
        torch.arange(num_requests + 1, device=device, dtype=torch.int64),
        dl_with_dummy,
        output_size=n,
    )
    req_starts = torch.cumsum(
        torch.cat(
            [
                torch.zeros(1, device=device, dtype=torch.int64),
                dl_with_dummy[:-1],
            ]
        ),
        dim=0,
    )
    # Broadcast the per-request start offsets to per-token (length n ==
    # dl_with_dummy.sum()) so each token's intra-request index subtracts its
    # own request's start.
    starts = torch.repeat_interleave(req_starts, dl_with_dummy, output_size=n)
    intra = torch.arange(n, device=device, dtype=torch.int64) - starts
    # Padding may produce arbitrarily large intra-request indices, while the
    # the dummy request has a fixed width. Since padding values are ignored,
    # map every padding token to column zero.
    intra = torch.where(req_id == num_requests, 0, intra)
    return req_id, intra


def _scatter_decode_tokens_by_request(
    tokens: torch.Tensor,
    pad_value,
    num_requests: int,
    lmax: int,
    scatter_indices: tuple[torch.Tensor, torch.Tensor],
) -> torch.Tensor:
    """Group `[N, ...]` decode tokens into a padded `[num_requests, lmax, ...]`
    layout: request `r`'s tokens at row `r` in order; short requests padded.

    Unlike `pack_seq_triton` this is dtype-agnostic (needed for the int32
    slot/pos tensors) — it scatters with the shared per-step indices from
    `_build_decode_scatter_indices`. Used only for the non-uniform
    (`requires_padding`) decode batch; uniform batches use a zero-copy
    reshape.
    """
    req_id, intra = scatter_indices
    # The final row is the dummy request. It receives graph-padding tokens and
    # is removed from the result. This avoids out-of-bounds advanced indexing
    # without letting padding overwrite a live request's first token.
    out = torch.full(
        (num_requests + 1, lmax, *tokens.shape[1:]),
        pad_value,
        dtype=tokens.dtype,
        device=tokens.device,
    )
    out[req_id, intra] = tokens
    return out[:num_requests]


def _decode_topk_seq_lens(
    positions: torch.Tensor,
    decode_lens: torch.Tensor,
    num_decode_tokens: int,
    batch_size: int,
    next_n: int,
    requires_padding: bool,
) -> torch.Tensor:
    """Token-granular seq_len (pos + 1) per pool-topk row, layout-aware.

    `pool_topk` (and the logits it comes from) follow the padded
    `[batch_size, next_n]` grid whenever `requires_padding` is set, so row
    `(b, t)` corresponds to flat decode token `offset_b + t` -- NOT
    `b * next_n + t`. Slicing flat `positions[: batch_size * next_n]`
    (the uniform-layout shortcut) misaligns every row after the first
    non-uniform request and, past the decode region, reads prefill tokens'
    positions; `expand_pools_and_append_tail` then anchors the tail at
    another request's length, dropping the row's real tail tokens or emitting
    indices past its sequence (out-of-bounds block-table reads). Padded rows
    get 0 (empty tail); they are dropped by `unpack_seq_triton` anyway.
    """
    n = batch_size * next_n
    if not requires_padding:
        return positions[:n].to(torch.int32) + 1
    scatter_idx = _build_decode_scatter_indices(
        decode_lens, batch_size, num_decode_tokens
    )
    padded = _scatter_decode_tokens_by_request(
        positions[:num_decode_tokens].to(torch.int32),
        -1,
        batch_size,
        next_n,
        scatter_idx,
    )
    return padded.reshape(n) + 1  # pad rows: -1 + 1 = 0 -> empty tail


def _fill_causal_indices(rows: torch.Tensor, positions: torch.Tensor) -> None:
    causal_range = torch.arange(rows.shape[1], device=rows.device, dtype=torch.int32)
    positions = positions.to(torch.int32)
    rows[:] = causal_range[None, :]
    rows[causal_range[None, :] > positions[:, None]] = -1


def _fill_short_decode_causal_indices(
    topk_indices_buffer: torch.Tensor,
    positions: torch.Tensor | None,
    num_decode_tokens: int,
    max_seq_len: int,
    topk_tokens: int,
) -> bool:
    """Fill exact causal rows when sparse decode would select every token."""
    if positions is None or positions.numel() == 0 or max_seq_len > topk_tokens:
        return False
    _fill_causal_indices(
        topk_indices_buffer[:num_decode_tokens], positions[:num_decode_tokens]
    )
    return True


def _gather_workspace_shapes(
    total_seq_lens: int,
    head_dim: int,
    fp8_dtype: torch.dtype,
    use_fp4_cache: bool,
) -> tuple[tuple[tuple[int, int], torch.dtype], tuple[tuple[int, int], torch.dtype]]:
    """Return ((values_shape, values_dtype), (scales_shape, scales_dtype)) for
    the K-gather workspace. FP8 path: (T, head_dim) fp8 + (T, 4) uint8 fp32
    scales. MXFP4 path: (T, head_dim // 2) uint8 packed mxfp4 +
    (T, head_dim // MXFP4_BLOCK_SIZE) uint8 ue8m0 scales."""
    if use_fp4_cache:
        return (
            ((total_seq_lens, head_dim // 2), torch.uint8),
            ((total_seq_lens, head_dim // MXFP4_BLOCK_SIZE), torch.uint8),
        )
    return (
        ((total_seq_lens, head_dim), fp8_dtype),
        ((total_seq_lens, 4), torch.uint8),
    )


def kv_cache_as_quant_view(
    kv_cache: torch.Tensor,
    head_dim: int,
    use_fp4_cache: bool,
) -> torch.Tensor:
    """4D `[num_blocks, block_size, 1, head_width]` view expected by
    DeepGEMM, from the 3D indexer kv-cache allocation."""
    if use_fp4_cache:
        assert kv_cache.ndim == 3 and kv_cache.dtype == torch.uint8
        num_blocks, block_size, _ = kv_cache.shape
        page_bytes = int(kv_cache.stride(0))
        fp4_bytes = head_dim // 2 + head_dim // MXFP4_BLOCK_SIZE
        return torch.as_strided(
            kv_cache,
            size=(num_blocks, block_size, 1, fp4_bytes),
            stride=(page_bytes, fp4_bytes, fp4_bytes, 1),
        )
    return kv_cache.unsqueeze(-2)


def _finish_kpool_kv_transfer(
    k_cache_prefix: str,
    raw_kv_cache: torch.Tensor,
    tail_prefix: str | None,
    tail_kv_cache: torch.Tensor | None,
    *,
    topk_indices_buffer: torch.Tensor | None = None,
    prefill_metadata: Any = None,
    default_num_rows: int = 0,
    topk_tokens: int = 0,
    index_kpool: int = 1,
) -> None:
    maybe_save_kv_layer(k_cache_prefix, raw_kv_cache)
    if tail_prefix is not None and tail_kv_cache is not None:
        maybe_save_kv_layer(tail_prefix, tail_kv_cache)
    if topk_indices_buffer is not None:
        gather_idx = (
            getattr(prefill_metadata, "shardq_gather_indices", None)
            if prefill_metadata is not None
            else None
        )
        rows = gather_idx.shape[0] if gather_idx is not None else default_num_rows
        col_end = min(
            topk_indices_buffer.shape[1],
            topk_tokens + max(0, index_kpool - 1),
        )
        maybe_notify_indexer_topk_ready(
            k_cache_prefix, topk_indices_buffer[:rows, :col_end]
        )
