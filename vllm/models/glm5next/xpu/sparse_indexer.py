# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash kpool sparse attention indexer — XPU branch.

Fork of `vllm/model_executor/layers/sparse_attn_indexer_kpool.py` with the
CUDA (DeepGEMM) and ROCm (AITER) leaves replaced by their XPU counterparts:

* MQA logits / paged MQA logits: DeepKLOX (`xpu_fp8_*mqa_logits`).
* top-k: the vllm-xpu-kernels `top_k_per_row_{prefill,decode}` ops.
* kpool compress / tail / expand: `glm5next/xpu/ops/kpool_compress.py`
  (DeepKLOX SYCL kernels).
* cached index-K gather: the vllm-xpu-kernels `cp_gather_indexer_k_quant_cache`.

Only the FP8 index-K cache is supported (no MXFP4 kernel on XPU), and only the
kpool layout (`index_kpool > 1`) that GLM-5.3-Flash uses.
"""

import torch

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm._xpu_ops import xpu_ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import get_current_vllm_config_or_none
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    get_tensor_model_parallel_world_size,
)
from vllm.forward_context import get_forward_context
from vllm.model_executor.custom_op import CustomOp
from vllm.models.glm5next.xpu.ops import kpool_compress as kpool_ops
from vllm.models.glm5next.xpu.shardq import gather_shardq_topk
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import (
    LayerNameType,
    _resolve_layer_name,
)
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerMetadata,
)
from vllm.v1.attention.ops.common import pack_seq_triton, unpack_seq_triton
from vllm.v1.worker.workspace import current_workspace_manager

# kpool write helper: form pools from the current token batch and compress them
# into the index K cache via the DeepKLOX kernel.


def _kpool_compress_insert(
    k: torch.Tensor,
    gate_score: torch.Tensor,
    ape: torch.Tensor,
    kv_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    kpool: int,
    head_dim: int,
    round_scale: bool,
) -> None:
    """Pool `kpool` consecutive tokens into one fp8 K and write at pool slots.

    `slot_mapping` is pool-granular (compress_ratio == kpool on the spec):
    only the *last* token of each complete pool carries a valid (>=0) slot;
    intra-pool tokens are -1. Every position is treated as a pool-completion
    candidate and non-completions are masked off inside the kernel. Compacting
    the valid rows first costs two device syncs on the eager prefill path and
    buys nothing numerically. Assumes pool-aligned chunk starts.
    """
    n = slot_mapping.shape[0]
    # No pool can complete in a batch smaller than one pool.
    if n < kpool:
        return
    kpool_ops.kpool_compress_prefill_and_write_cache(
        kv_cache, k, gate_score, ape, slot_mapping, kpool, head_dim, round_scale
    )


def _build_decode_scatter_indices(
    decode_lens: torch.Tensor,
    num_requests: int,
    n: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token (request id, intra-request index) for a non-uniform decode
    batch, with `n == decode_lens.sum()` as a host int (avoids a
    device sync and keeps both repeat_interleaves sync-free).

    Shared by every `_scatter_decode_tokens_by_request` call in a step:
    building it per call would repeat the same repeat_interleave/cumsum chain
    up to 5x per layer on the eager decode break.
    """
    device = decode_lens.device
    dl = decode_lens.to(torch.int64)
    req_id = torch.repeat_interleave(
        torch.arange(num_requests, device=device, dtype=torch.int64),
        dl,
        output_size=n,
    )
    req_starts = torch.cumsum(
        torch.cat([torch.zeros(1, device=device, dtype=torch.int64), dl[:-1]]),
        dim=0,
    )
    # Broadcast the per-request start offsets to per-token (length n ==
    # dl.sum()) so each token's intra-request index subtracts its own
    # request's start.
    starts = torch.repeat_interleave(req_starts, dl, output_size=n)
    intra = torch.arange(n, device=device, dtype=torch.int64) - starts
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
    out = torch.full(
        (num_requests, lmax, *tokens.shape[1:]),
        pad_value,
        dtype=tokens.dtype,
        device=tokens.device,
    )
    out[req_id, intra] = tokens
    return out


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
) -> tuple[tuple[tuple[int, int], torch.dtype], tuple[tuple[int, int], torch.dtype]]:
    """Return ((values_shape, values_dtype), (scales_shape, scales_dtype)) for
    the K-gather workspace: (T, head_dim) fp8 + (T, 4) uint8 fp32 scales."""
    return (
        ((total_seq_lens, head_dim), fp8_dtype),
        ((total_seq_lens, 4), torch.uint8),
    )


def _cap_decode_row_lens(
    row_seq_lens: torch.Tensor,
    req_seq_lens: torch.Tensor,
    row_pool_lens: torch.Tensor,
    batch_size: int,
    next_n: int,
    num_decodes: int,
    index_kpool: int,
) -> torch.Tensor:
    """Zero the token-granular length of CUDA-graph padding rows.

    `row_seq_lens` comes from `positions`, which the model runner never
    writes for graph padding requests, so those rows carry stale lengths and
    would make the logits kernel, the pool expand and sparse MLA read through
    garbage block-table rows. Real rows are left untouched.

    * Rows grouped per request (`batch_size == num_decodes`): cap at the
      request's token length `req_seq_lens` (0 for padding; a real row has
      `pos + 1 <= L`).
    * One row per token (flattened by the metadata builder): the builder's
      pool count `row_pool_lens` is exactly `(pos + 1) // kpool` for a real
      token and 0 for padding, so 0 pools with `pos + 1 >= kpool` marks
      padding.
    """
    if batch_size == num_decodes:
        cap = req_seq_lens[:batch_size].to(row_seq_lens.dtype)
        return torch.minimum(
            row_seq_lens.view(batch_size, next_n), cap[:, None]
        ).reshape(-1)
    pools = row_pool_lens[:batch_size].reshape(-1)
    is_pad = (pools == 0) & (row_seq_lens >= index_kpool)
    return torch.where(is_pad, torch.zeros_like(row_seq_lens), row_seq_lens)


def _flatten_kpool_decode_rows(
    padded_q: torch.Tensor,
    block_table: torch.Tensor,
    row_seq_lens: torch.Tensor,
    index_kpool: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Turn `[B, next_n]` decode rows into `B * next_n` single-row requests.

    DeepKLOX paged MQA logits and `top_k_per_row_decode` derive draft row
    `j`'s limit as `context_len - next_n + j` from one length per request.
    That holds for token counts but not for kpool pool counts, where row `j`
    has `(L - next_n + j + 1) // kpool` complete pools, so the shared form
    would hide a row's newest pool. One row per request with its own pool count
    is exact. `row_seq_lens` is token-granular (`pos + 1`), with padding
    rows already zeroed by `_cap_decode_row_lens`.
    """
    batch_size, next_n = padded_q.shape[:2]
    q = padded_q.reshape(batch_size * next_n, 1, *padded_q.shape[2:])
    block_table = block_table[:batch_size].repeat_interleave(next_n, dim=0)
    context_lens = (row_seq_lens // index_kpool).to(torch.int32)
    return q, block_table, context_lens


@eager_break_during_capture
def sparse_attn_indexer_kpool(
    hidden_states: torch.Tensor,
    k_cache_prefix: LayerNameType,
    kv_cache: torch.Tensor,
    q_quant: torch.Tensor,
    k: torch.Tensor,
    weights: torch.Tensor,
    quant_block_size: int,
    scale_fmt: str | None,
    topk_tokens: int,
    head_dim: int,
    max_model_len: int,
    total_seq_lens: int,
    topk_indices_buffer: torch.Tensor,
    skip_k_cache_insert: bool,
    # kpool params (Plan-A: gate is consumed at write time and read back at
    # topk time to softmax-weight the pool).
    gate_score: torch.Tensor,
    compress_ape: torch.Tensor,
    index_kpool: int,
    positions: torch.Tensor,
    # Paged tail cache (in-progress pool's raw K + gate score), replacing the
    # transient _DECODE_TAIL ring. tail_prefix resolves attn_metadata[tail_prefix]
    # for the tail group's token-granular slot_mapping. None on the dummy/profiling
    # path and when the tail cache is disabled.
    tail_kv_cache: torch.Tensor | None = None,
    tail_prefix: str | None = None,
    # SP ShardQ: True when called from `forward_sp_shardq`, so this rank only
    # needs its own contiguous rows written into `topk_indices_buffer` (no
    # top-k all-gather). `shardq_row_slice` supplies `(start, end)` when
    # `shardq_split` is None (e.g. short prefill or below shard_q min_tokens).
    shardq_local_only: bool = False,
    shardq_row_slice: tuple[int, int] | None = None,
) -> torch.Tensor:
    # careful! this will be None in dummy run
    attn_metadata = get_forward_context().attn_metadata
    fp8_dtype = current_platform.fp8_dtype()
    k_cache_prefix = _resolve_layer_name(k_cache_prefix)
    assert index_kpool > 1, "the XPU sparse indexer only supports kpool caches"

    # assert isinstance(attn_metadata, dict)
    if not isinstance(attn_metadata, dict):
        # Reserve workspace for indexer during profiling run
        values_spec, scales_spec = _gather_workspace_shapes(
            total_seq_lens, head_dim, fp8_dtype
        )
        current_workspace_manager().get_simultaneous(
            values_spec,
            scales_spec,
        )

        # Reserve profiler-visible memory for the worst-case decode logits,
        # whose shape is [B * next_n, max_model_len]. This profiling branch
        # returns before invoking the logits kernel itself.
        cfg = get_current_vllm_config_or_none()
        worst_decode_tokens = 0
        if cfg is not None:
            sched = cfg.scheduler_config
            num_spec = (
                cfg.speculative_config.num_speculative_tokens
                if cfg.speculative_config is not None
                else 0
            )
            worst_decode_tokens = min(
                sched.max_num_seqs * (num_spec + 1),
                sched.max_num_batched_tokens,
            )
        # float32 logits -> 4 bytes/element; uint8 sentinel so elems == bytes.
        decode_logits_elems = worst_decode_tokens * max_model_len * 4
        prefill_cap_elems = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
        max_logits_elems = max(decode_logits_elems, prefill_cap_elems)
        _ = torch.empty(
            max_logits_elems, dtype=torch.uint8, device=hidden_states.device
        )

        return topk_indices_buffer
    attn_metadata_narrowed = attn_metadata[k_cache_prefix]
    assert isinstance(attn_metadata_narrowed, DeepseekV32IndexerMetadata)
    slot_mapping = attn_metadata_narrowed.slot_mapping
    has_decode = attn_metadata_narrowed.num_decodes > 0
    has_prefill = attn_metadata_narrowed.num_prefills > 0
    num_decode_tokens = attn_metadata_narrowed.num_decode_tokens
    prefill_metadata = attn_metadata_narrowed.prefill if has_prefill else None
    split = prefill_metadata.shardq_split if prefill_metadata is not None else None
    tail_meta = (
        attn_metadata.get(_resolve_layer_name(tail_prefix))
        if tail_prefix is not None
        else None
    )
    if tail_meta is not None:
        assert isinstance(tail_meta, DeepseekV32IndexerMetadata)

    # During speculative decoding, k may be padded to the CUDA graph batch
    # size while slot_mapping only covers actual tokens. Truncate k to avoid
    # out-of-bounds reads in the kernel.
    num_tokens = slot_mapping.shape[0]
    if k is not None:
        k = k[:num_tokens]

    if not skip_k_cache_insert:
        # When ShardQ q_proj_pcp folds decode rows into prefill scoring chunks,
        # attn_metadata_narrowed.num_decode_tokens is 0, while tail_meta retains
        # the true decode/prefill split needed for kpool cache writes.
        cache_decode_meta = (
            tail_meta
            if (split is not None and split.q_proj_pcp and tail_meta is not None)
            else attn_metadata_narrowed
        )
        cache_num_decode_tokens = cache_decode_meta.num_decode_tokens

        # kpool prefill write: pool kpool consecutive prefill tokens via
        # softmax(gate+ape)-weighted sum -> Hadamard -> fp8 -> pool slots.
        # Decode tokens (the first cache_num_decode_tokens in the batch) cannot
        # be pooled here — their pool's earlier tokens are not in this batch —
        # so they go through the tail-buffer kernel below.
        n_prefill = num_tokens - cache_num_decode_tokens
        if n_prefill > 0:
            prefill_slice = slice(cache_num_decode_tokens, num_tokens)
            _kpool_compress_insert(
                k[prefill_slice],
                gate_score[prefill_slice],
                compress_ape,
                kv_cache,
                slot_mapping[prefill_slice],
                index_kpool,
                head_dim,
                round_scale=(scale_fmt is not None),
            )
            # Persist each request's incomplete prefill pool so decode can
            # finish it, including after PD transfer.
            if tail_kv_cache is not None and tail_meta is not None:
                kpool_ops.kpool_seed_tail_cache(
                    tail_kv_cache,
                    k[prefill_slice],
                    gate_score[prefill_slice],
                    tail_meta.slot_mapping[prefill_slice],
                    index_kpool,
                    head_dim,
                )

        # Decode kpool write: runs before scoring so mixed steps with ShardQ
        # q_proj_pcp see newly completed pools during prefill-chunk scoring.
        if cache_decode_meta.num_decodes > 0:
            cache_decode_md = cache_decode_meta.decode
            assert cache_decode_md is not None
            num_requests = cache_decode_meta.num_decodes
            per_req_lens = cache_decode_md.per_req_decode_lens
            if per_req_lens is not None:
                use_uniform = (
                    cache_decode_md.decode_is_uniform
                    and cache_num_decode_tokens
                    == num_requests * cache_decode_md.write_max_decode_len
                )
                group_lens = per_req_lens
                lmax = cache_decode_md.write_max_decode_len
            else:
                use_uniform = not cache_decode_md.requires_padding
                group_lens = cache_decode_md.decode_lens
                lmax = int(cache_decode_md.decode_lens.max().item())
            if not use_uniform:
                scatter_idx = _build_decode_scatter_indices(
                    group_lens, num_requests, cache_num_decode_tokens
                )
                dec_k = _scatter_decode_tokens_by_request(
                    k[:cache_num_decode_tokens], 0, num_requests, lmax, scatter_idx
                )
                dec_gate = _scatter_decode_tokens_by_request(
                    gate_score[:cache_num_decode_tokens],
                    0,
                    num_requests,
                    lmax,
                    scatter_idx,
                )
                dec_slot = _scatter_decode_tokens_by_request(
                    slot_mapping[:cache_num_decode_tokens],
                    -1,
                    num_requests,
                    lmax,
                    scatter_idx,
                )
                dec_pos = _scatter_decode_tokens_by_request(
                    positions[:cache_num_decode_tokens].to(torch.int32),
                    -1,
                    num_requests,
                    lmax,
                    scatter_idx,
                )
            else:
                next_n = cache_num_decode_tokens // num_requests
                shape2 = (num_requests, next_n)
                dec_k = k[:cache_num_decode_tokens].view(*shape2, head_dim)
                dec_gate = gate_score[:cache_num_decode_tokens].view(*shape2, head_dim)
                dec_slot = slot_mapping[:cache_num_decode_tokens].view(shape2)
                dec_pos = (
                    positions[:cache_num_decode_tokens].to(torch.int32).view(shape2)
                )
            if tail_meta is None or tail_kv_cache is None:
                dec_tail_slot = None
            elif not use_uniform:
                dec_tail_slot = _scatter_decode_tokens_by_request(
                    tail_meta.slot_mapping[:cache_num_decode_tokens],
                    -1,
                    num_requests,
                    lmax,
                    scatter_idx,
                )
            else:
                dec_tail_slot = tail_meta.slot_mapping[:cache_num_decode_tokens].view(
                    shape2
                )
            if dec_tail_slot is not None:
                kpool_ops.kpool_decode_update_and_maybe_write_cache_batched(
                    kv_cache,
                    tail_kv_cache,
                    dec_tail_slot,
                    dec_k,
                    dec_gate,
                    compress_ape,
                    dec_slot,
                    dec_pos,
                    index_kpool,
                    head_dim,
                    round_scale=(scale_fmt is not None),
                )

    if split is not None and split.q_proj_pcp:
        tp_world = get_tensor_model_parallel_world_size()
        tp_rank = get_tensor_model_parallel_rank()
        chunk_start = tp_rank * cdiv(num_tokens, tp_world)
        own_len = int(split.num_tokens_per_rank[tp_rank])
        if shardq_local_only:
            topk_indices_buffer[chunk_start : chunk_start + own_len] = -1
        else:
            topk_indices_buffer[:num_tokens] = -1
    elif shardq_row_slice is not None:
        row_lo, row_hi = shardq_row_slice
        topk_indices_buffer[row_lo:row_hi] = -1
    else:
        topk_indices_buffer[: hidden_states.shape[0]] = -1

    if has_prefill:
        assert prefill_metadata is not None

        if split is not None and split.q_proj_pcp:
            prefill_q = (
                q_quant
                if q_quant.shape[0] == own_len
                else q_quant[chunk_start : chunk_start + own_len]
            )
            prefill_weights = (
                weights
                if weights.shape[0] == own_len
                else weights[chunk_start : chunk_start + own_len]
            )
            prefill_positions = positions[chunk_start : chunk_start + own_len]
            buf_offset = chunk_start if shardq_local_only else 0
            workspace_manager = current_workspace_manager()
            values_spec, scales_spec = _gather_workspace_shapes(
                total_seq_lens, head_dim, fp8_dtype
            )
            k_quant_full, k_scale_full = workspace_manager.get_simultaneous(
                values_spec,
                scales_spec,
            )
            for chunk in prefill_metadata.chunks:
                start, end = chunk.token_start, chunk.token_end
                k_quant = k_quant_full[: chunk.total_seq_lens]
                k_scale = k_scale_full[: chunk.total_seq_lens]
                if not chunk.skip_kv_gather:
                    ops.cp_gather_indexer_k_quant_cache(
                        kv_cache,
                        k_quant,
                        k_scale,
                        chunk.block_table,
                        chunk.cu_seq_lens,
                    )
                logits = torch.ops.vllm.xpu_fp8_mqa_logits(
                    prefill_q[start:end],
                    k_quant,
                    k_scale.view(torch.float32).squeeze(-1),
                    prefill_weights[start:end],
                    chunk.cu_seqlen_ks,
                    chunk.cu_seqlen_ke,
                )
                num_rows = logits.shape[0]
                select_k = topk_tokens // index_kpool
                pool_topk = torch.empty(
                    (num_rows, select_k), dtype=torch.int32, device=logits.device
                )
                xpu_ops.top_k_per_row_prefill(
                    logits,
                    chunk.cu_seqlen_ks,
                    chunk.cu_seqlen_ke,
                    pool_topk,
                    num_rows,
                    logits.stride(0),
                    logits.stride(1),
                    select_k,
                )
                q_seq = prefill_positions[start:end].to(torch.int32) + 1
                expanded = kpool_ops.expand_pools_and_append_tail(
                    pool_topk, q_seq, index_kpool
                )
                topk_indices_buffer[
                    buf_offset + start : buf_offset + end, : expanded.shape[-1]
                ] = expanded
            if not shardq_local_only:
                gather_shardq_topk(
                    topk_indices_buffer, prefill_metadata, topk_tokens, num_tokens
                )
        elif split is not None:
            indices = prefill_metadata.shardq_gather_indices
            assert indices is not None
            prefill_q = q_quant[indices]
            prefill_weights = weights[indices]
            prefill_positions = positions[indices]
            workspace_manager = current_workspace_manager()
            values_spec, scales_spec = _gather_workspace_shapes(
                total_seq_lens, head_dim, fp8_dtype
            )
            k_quant_full, k_scale_full = workspace_manager.get_simultaneous(
                values_spec,
                scales_spec,
            )
            for chunk in prefill_metadata.chunks:
                start, end = chunk.token_start, chunk.token_end
                k_quant = k_quant_full[: chunk.total_seq_lens]
                k_scale = k_scale_full[: chunk.total_seq_lens]
                if not chunk.skip_kv_gather:
                    ops.cp_gather_indexer_k_quant_cache(
                        kv_cache,
                        k_quant,
                        k_scale,
                        chunk.block_table,
                        chunk.cu_seq_lens,
                    )
                logits = torch.ops.vllm.xpu_fp8_mqa_logits(
                    prefill_q[start:end],
                    k_quant,
                    k_scale.view(torch.float32).squeeze(-1),
                    prefill_weights[start:end],
                    chunk.cu_seqlen_ks,
                    chunk.cu_seqlen_ke,
                )
                num_rows = logits.shape[0]
                select_k = topk_tokens // index_kpool
                pool_topk = torch.empty(
                    (num_rows, select_k), dtype=torch.int32, device=logits.device
                )
                xpu_ops.top_k_per_row_prefill(
                    logits,
                    chunk.cu_seqlen_ks,
                    chunk.cu_seqlen_ke,
                    pool_topk,
                    num_rows,
                    logits.stride(0),
                    logits.stride(1),
                    select_k,
                )
                q_seq = prefill_positions[start:end].to(torch.int32) + 1
                expanded = kpool_ops.expand_pools_and_append_tail(
                    pool_topk, q_seq, index_kpool
                )
                topk_indices_buffer[start:end, : expanded.shape[-1]] = expanded
            gather_shardq_topk(
                topk_indices_buffer, prefill_metadata, topk_tokens, num_tokens
            )
        else:
            row_lo, row_hi = (
                shardq_row_slice
                if shardq_row_slice is not None
                else (0, hidden_states.shape[0])
            )
            q_off = row_lo if shardq_row_slice is not None else 0
            # Short sequences select every pool, so skip sparse scoring and fill
            # the top-k buffer with all causal token indices. The index-K cache
            # was already written above.
            n_prefill_sf = num_tokens - num_decode_tokens
            if prefill_metadata.max_prefill_seq_len >= 0:
                short_prefill = (
                    n_prefill_sf > 0
                    and prefill_metadata.max_prefill_seq_len <= topk_tokens
                )
            else:
                short_prefill = (
                    n_prefill_sf > 0
                    and int(positions[num_decode_tokens:num_tokens].max().item()) + 1
                    <= topk_tokens
                )
            if short_prefill:
                lo = max(num_decode_tokens, row_lo)
                hi = min(num_tokens, row_hi)
                _fill_causal_indices(
                    topk_indices_buffer[lo:hi], positions[lo:hi].to(torch.int32)
                )

            workspace_manager = current_workspace_manager()
            values_spec, scales_spec = _gather_workspace_shapes(
                total_seq_lens, head_dim, fp8_dtype
            )
            k_quant_full, k_scale_full = workspace_manager.get_simultaneous(
                values_spec,
                scales_spec,
            )
            for chunk in prefill_metadata.chunks if not short_prefill else ():
                start = max(chunk.token_start, row_lo)
                end = min(chunk.token_end, row_hi)
                if start >= end:
                    continue
                ks = chunk.cu_seqlen_ks[
                    start - chunk.token_start : end - chunk.token_start
                ]
                ke = chunk.cu_seqlen_ke[
                    start - chunk.token_start : end - chunk.token_start
                ]
                k_quant = k_quant_full[: chunk.total_seq_lens]
                k_scale = k_scale_full[: chunk.total_seq_lens]

                if not chunk.skip_kv_gather:
                    ops.cp_gather_indexer_k_quant_cache(
                        kv_cache,
                        k_quant,
                        k_scale,
                        chunk.block_table,
                        chunk.cu_seq_lens,
                    )

                # DeepKLOX always cleans invalid positions (-inf), a superset of
                # what `clean_logits=False` promises here.
                logits = torch.ops.vllm.xpu_fp8_mqa_logits(
                    q_quant[start - q_off : end - q_off],
                    k_quant,
                    k_scale.view(torch.float32).squeeze(-1),
                    weights[start - q_off : end - q_off],
                    ks,
                    ke,
                )
                num_rows = logits.shape[0]

                # kpool: logits are pool-granular (compress_ratio == index_kpool),
                # so topk selects pools. We pick topk_tokens // kpool pools then
                # expand each pool back to its kpool constituent tokens.
                select_k = topk_tokens // index_kpool
                pool_topk = torch.empty(
                    (num_rows, select_k), dtype=torch.int32, device=logits.device
                )

                xpu_ops.top_k_per_row_prefill(
                    logits,
                    ks,
                    ke,
                    pool_topk,
                    num_rows,
                    logits.stride(0),
                    logits.stride(1),
                    select_k,
                )

                q_seq = positions[start:end].to(torch.int32) + 1
                expanded = kpool_ops.expand_pools_and_append_tail(
                    pool_topk, q_seq, index_kpool
                )
                topk_indices_buffer[start:end, : expanded.shape[-1]] = expanded

    if has_decode:
        decode_metadata = attn_metadata_narrowed.decode
        assert decode_metadata is not None
        # [num_blocks, block_size, 1, head_dim+4] view for paged MQA logits.
        kv_cache = kv_cache.unsqueeze(-2)
        if _fill_short_decode_causal_indices(
            topk_indices_buffer,
            positions,
            num_decode_tokens,
            attn_metadata_narrowed.max_seq_len,
            topk_tokens,
        ):
            return topk_indices_buffer
        decode_lens = decode_metadata.decode_lens
        if decode_metadata.requires_padding:
            # Padding also covers short chunked prefills classified as decode.
            padded_q_quant_decode_tokens = pack_seq_triton(
                q_quant[:num_decode_tokens], decode_lens
            )
            padded_weights = pack_seq_triton(
                weights[:num_decode_tokens], decode_lens, pad_value=0
            ).reshape(-1, *weights.shape[1:])
        else:
            padded_q_quant_decode_tokens = q_quant[:num_decode_tokens].reshape(
                decode_lens.shape[0], -1, *q_quant.shape[1:]
            )
            padded_weights = weights[:num_decode_tokens]
        batch_size = padded_q_quant_decode_tokens.shape[0]
        next_n = padded_q_quant_decode_tokens.shape[1]
        num_padded_tokens = batch_size * next_n
        # Token-granular seq_len (pos + 1) per padded [B, next_n] row; the
        # expand/tail kernel needs it, and it gives exact per-row pool counts.
        dec_seq = _decode_topk_seq_lens(
            positions,
            decode_lens,
            num_decode_tokens,
            batch_size,
            next_n,
            decode_metadata.requires_padding,
        )
        dec_seq = _cap_decode_row_lens(
            dec_seq,
            attn_metadata_narrowed.seq_lens,
            decode_metadata.seq_lens,
            batch_size,
            next_n,
            attn_metadata_narrowed.num_decodes,
            index_kpool,
        )
        if next_n > 1:
            # Native spec-decode rows: the shared `context_len - next_n + j`
            # limit is wrong for pool counts, so give every row its own.
            q_rows, block_table, context_lens = _flatten_kpool_decode_rows(
                padded_q_quant_decode_tokens,
                decode_metadata.block_table,
                dec_seq,
                index_kpool,
            )
            row_next_n = 1
        else:
            # One row per request (plain decode, or rows the metadata builder
            # already flattened): seq_lens is pool-granular, shape (B, 1).
            q_rows = padded_q_quant_decode_tokens
            block_table = decode_metadata.block_table
            context_lens = (
                decode_metadata.seq_lens[:batch_size]
                .reshape(-1)
                .to(torch.int32)
                .contiguous()
            )
            row_next_n = next_n
        schedule_metadata = decode_metadata.schedule_metadata
        if schedule_metadata is None:
            schedule_metadata = torch.empty(
                (0, 2), dtype=torch.int32, device=context_lens.device
            )
        logits = torch.ops.vllm.xpu_fp8_paged_mqa_logits(
            q_rows,
            kv_cache,
            padded_weights[:num_padded_tokens],
            context_lens,
            block_table,
            schedule_metadata,
            max_model_len,
        )
        num_rows = logits.shape[0]
        # kpool: logits are pool-granular -> select topk_tokens//kpool pools,
        # then expand each pool back to its kpool tokens.
        select_k = topk_tokens // index_kpool
        pool_topk = torch.empty(
            (num_rows, select_k), dtype=torch.int32, device=logits.device
        )
        xpu_ops.top_k_per_row_decode(
            logits,
            row_next_n,
            context_lens,
            pool_topk,
            num_rows,
            logits.stride(0),
            logits.stride(1),
            select_k,
        )

        # Resolve to token-level indices in the output buffer.
        out = kpool_ops.expand_pools_and_append_tail(pool_topk, dec_seq, index_kpool)

        if decode_metadata.requires_padding:
            # Drop padded query rows introduced by the next_n padding above.
            out = unpack_seq_triton(
                out.reshape(batch_size, -1, out.shape[-1]), decode_lens
            )
        topk_indices_buffer[: out.shape[0], : out.shape[-1]] = out

    return topk_indices_buffer


@CustomOp.register("xpu_sparse_attn_indexer_kpool")
class SparseAttnIndexerKpool(CustomOp):
    """XPU kpool sparse attention indexer.

    `forward_native` also routes to the XPU path, so the op runs the same
    kernels whether or not it is enabled in `CompilationConfig.custom_ops`.
    """

    def __init__(
        self,
        k_cache,
        quant_block_size: int,
        scale_fmt: str,
        topk_tokens: int,
        head_dim: int,
        max_model_len: int,
        max_total_seq_len: int,
        topk_indices_buffer: torch.Tensor,
        skip_k_cache_insert: bool = False,
        tail_cache=None,
    ):
        super().__init__()
        self.k_cache = k_cache
        self.tail_cache = tail_cache
        self.quant_block_size = quant_block_size
        self.scale_fmt = scale_fmt
        self.topk_tokens = topk_tokens
        self.head_dim = head_dim
        self.max_model_len = max_model_len
        self.max_total_seq_len = max_total_seq_len
        self.topk_indices_buffer = topk_indices_buffer
        self.skip_k_cache_insert = skip_k_cache_insert
        _cfg = get_current_vllm_config_or_none()
        _parallel = _cfg.parallel_config if _cfg is not None else None
        if (
            _parallel is not None
            and _parallel.prefill_context_parallel_size > 1
            and _parallel.decode_context_parallel_size > 1
        ):
            raise NotImplementedError(
                "SparseAttnIndexerKpool does not support PCP+DCP."
            )

    def forward_native(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor,
        k: torch.Tensor,
        weights: torch.Tensor,
        *,
        gate_score: torch.Tensor,
        compress_ape: torch.Tensor,
        index_kpool: int,
        positions: torch.Tensor,
        shardq_local_only: bool = False,
        shardq_row_slice: tuple[int, int] | None = None,
    ):
        return self.forward_xpu(
            hidden_states,
            q_quant,
            k,
            weights,
            gate_score=gate_score,
            compress_ape=compress_ape,
            index_kpool=index_kpool,
            positions=positions,
            shardq_local_only=shardq_local_only,
            shardq_row_slice=shardq_row_slice,
        )

    def forward_xpu(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor,
        k: torch.Tensor,
        weights: torch.Tensor,
        *,
        gate_score: torch.Tensor,
        compress_ape: torch.Tensor,
        index_kpool: int,
        positions: torch.Tensor,
        shardq_local_only: bool = False,
        shardq_row_slice: tuple[int, int] | None = None,
    ):
        # The per-token Q scale is folded into `weights`.
        return sparse_attn_indexer_kpool(
            hidden_states,
            self.k_cache.prefix,
            self.k_cache.kv_cache,
            q_quant,
            k,
            weights,
            self.quant_block_size,
            self.scale_fmt,
            self.topk_tokens,
            self.head_dim,
            self.max_model_len,
            self.max_total_seq_len,
            self.topk_indices_buffer,
            self.skip_k_cache_insert,
            gate_score,
            compress_ape,
            index_kpool,
            positions,
            self.tail_cache.kv_cache if self.tail_cache is not None else None,
            self.tail_cache.prefix if self.tail_cache is not None else None,
            shardq_local_only,
            shardq_row_slice,
        )
