# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi-only replay of the three KDA, indexer and sparse builders."""

import torch

from vllm.logger import init_logger
from vllm.models.kimi_k3.amd.kda_metadata import KimiK3ROCmKDAMetadataBuilder
from vllm.models.kimi_k3.common.dsa_cache import KimiK3IndexerMetadataBuilder
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
from vllm.v1.attention.backends.mla.indexer import (
    DeepSeekV32IndexerDecodeMetadata,
    DeepseekV32IndexerMetadata,
)
from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
    ROCMAiterMLASparseMetadataBuilder,
)
from vllm.v1.kv_cache_interface import MambaSpec

logger = init_logger(__name__)


@triton.jit
def _stage_kda(bt, state, spec_mask, token, start, accepted, seq, block, qsl, n):
    offset = tl.maximum((seq - 1) // block, 0)
    t = tl.arange(0, 8)
    tl.store(state + t, tl.load(bt + offset + t))
    tl.store(spec_mask, 1)
    tl.store(token + t, t)
    tl.store(start + tl.arange(0, 2), qsl)
    tl.store(accepted, n)


@triton.jit
def _c1_target_metadata(
    nacc,
    idx,
    lens,
    qsl,
    bt0,
    state0,
    mask0,
    token0,
    start0,
    accepted0,
    bt1,
    state1,
    mask1,
    token1,
    start1,
    accepted1,
    bt2,
    state2,
    mask2,
    token2,
    start2,
    accepted2,
    bt,
    offsets,
    mapped,
    expanded,
    slots,
    islots,
    decode_lens,
    per_req_lens,
    decode_seq_lens,
    req_ids,
    indptr,
    BLOCK0: tl.constexpr,
    BLOCK1: tl.constexpr,
    BLOCK2: tl.constexpr,
    PAGE_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # No inter-CTA dependencies. Both consumers derive table addresses from
    # the manager table; the indexer writes 64-token pages, not manager slots.
    pid = tl.program_id(0)
    seq = tl.load(lens)
    tok = tl.arange(0, 8)
    bounds = seq - 8 + tok + 1
    sparse = tl.where(seq == 0, 0, tl.minimum(bounds, 2048))
    if pid == 0:
        r = tl.load(idx)
        n = tl.load(nacc + tl.where(r < 0, r + 1, r))
        q = tl.load(qsl + tl.arange(0, 2))
        _stage_kda(bt0, state0, mask0, token0, start0, accepted0, seq, BLOCK0, q, n)
        _stage_kda(bt1, state1, mask1, token1, start1, accepted1, seq, BLOCK1, q, n)
        _stage_kda(bt2, state2, mask2, token2, start2, accepted2, seq, BLOCK2, q, n)
        pos = bounds - 1
        valid = (tl.load(slots + tok) != -1) & (pos >= 0)
        page = tl.maximum(pos, 0) // 64
        physical = tl.load(bt + page // 20) * PAGE_STRIDE + tl.load(offsets + page % 20)
        slot = physical.to(tl.int64) * 64 + (pos % 64)
        tl.store(islots + tok, tl.where(valid, slot, -1))
        tl.store(per_req_lens, tl.load(qsl + 1) - tl.load(qsl))
        tl.store(decode_lens + tok, 1)
        tl.store(decode_seq_lens + tok, tl.maximum(bounds, 0))
        # The common token-to-req map and the ROCm-specific overwrite agree.
        tl.store(req_ids + tok, 0)
        tl.store(indptr + 1 + tok, tl.cumsum(sparse, 0))
    else:
        col = (pid - 1) * BLOCK + tl.arange(0, BLOCK)
        value = tl.load(bt + col // 20, col < 16400, other=0)
        value = value * PAGE_STRIDE + tl.load(offsets + col % 20)
        tl.store(mapped + col, value, col < 16400)
        for row in tl.static_range(8):
            tl.store(expanded + 16400 * row + col, value, col < 16400)

        # All tails include previously longer prefill rows, irrespective of
        # the request currently occupying slot zero.
        tail = (col >= 8) & (col < 16384)
        tl.store(islots + col, -1, tail)
        tl.store(decode_seq_lens + col, 0, tail)
        tl.store(indptr + 1 + col, tl.sum(sparse, 0), tail)


def dispatch(accepted, batch, kdas, index, sparse, *, warmup=False, block=256):
    args = [accepted, batch.idx_mapping, batch.seq_lens, batch.query_start_loc]
    sizes = []
    for table, b in kdas:
        args.extend(
            (
                table,
                b.spec_state_indices_tensor,
                b.spec_sequence_masks,
                b.spec_token_indx,
                b.spec_query_start_loc,
                b.num_accepted_tokens,
            )
        )
        sizes.append(b.kv_cache_spec.block_size)
    table, slots, g, i = index
    args.extend(
        (
            table,
            g.kernel_block_offsets,
            g.kernel_block_table,
            i.expanded_block_table_buffer,
            slots,
            i.slot_mapping_buffer,
            i.decode_lens_buffer,
            i.per_req_decode_lens_buffer,
            i.decode_seq_lens_buffer,
            sparse.req_id_per_token_buffer,
            sparse.paged_kv_indptr,
        )
    )
    grid = (1 + triton.cdiv(16400, block),)
    args.extend((*sizes, g.kernel_block_stride or 20, block))
    if warmup:
        return _c1_target_metadata.warmup(*args, grid=grid, num_warps=1)
    return _c1_target_metadata[grid](*args, num_warps=1)


def _eligible(state, batch, groups, max_query_len):
    config = state.vllm_config
    pc = config.parallel_config
    return (
        state._align_mode
        and state.recoverssm is None
        and state.max_model_len == 1048576
        and config.scheduler_config.max_num_seqs == 1
        and config.scheduler_config.max_num_batched_tokens == 16384
        and config.cache_config.mamba_cache_mode == "align"
        and not config.cache_config.use_kda_recoverssm
        and config.speculative_config is not None
        and config.speculative_config.method == "dspark"
        and config.num_speculative_tokens == 7
        and not config.speculative_config.enable_adaptive_verification
        and pc.tensor_parallel_size == 8
        and pc.pipeline_parallel_size == 1
        and pc.decode_context_parallel_size == pc.prefill_context_parallel_size == 1
        and len(groups) == 5
        and not groups[4]
        and batch.num_reqs == batch.num_reqs_after_padding == 1
        and batch.num_tokens == batch.num_tokens_after_padding == max_query_len == 8
        and not batch.has_prefill
        and not batch.is_prefilling_np[0]
        and not batch.has_structured_output_reqs
        and batch.pcp is None
        and batch.dcp_local_seq_lens is None
        and batch.num_draft_tokens == 7
        and batch.num_draft_tokens_per_req is not None
        and batch.num_draft_tokens_per_req[0] == 7
        and batch.num_scheduled_tokens[0] == 8
        and tuple(batch.query_start_loc_np) == (0, 8)
    )


def _layout(state, batch, bt, slots, groups):
    device = state.num_accepted_tokens_gpu.device

    def ok(t, shape, dtype=torch.int32):
        return (
            t is not None
            and t.shape == shape
            and t.dtype == dtype
            and t.device == device
            and t.is_contiguous()
            and t.data_ptr() % 16 == 0
        )

    if not (
        len(bt) == 5
        and slots.shape == (5, 8)
        and slots.dtype == torch.int64
        and slots.device == device
        and slots.stride(1) == 1
        and slots.stride(0) % 2 == 0
        and slots.data_ptr() % 16 == 0
        and ok(state.num_accepted_tokens_gpu, (1,))
        and ok(batch.idx_mapping, (1,), torch.int64)
        and ok(batch.query_start_loc, (2,))
        and ok(batch.seq_lens, (1,))
    ):
        return
    kdas = []
    index = sparse = None
    for gid, gs in enumerate(groups):
        table = bt[gid]
        for g in gs:
            if len(g.metadata_builders) != 1 or g.kv_cache_group_id != gid:
                return
            b = g.get_metadata_builder(0)
            if type(b) is KimiK3ROCmKDAMetadataBuilder:
                size = b.kv_cache_spec.block_size
                if not (
                    b.use_spec_decode
                    and b.num_spec == 7
                    and not b.use_replayssm
                    and not b._adaptive_verification
                    and not b.supports_update_block_table
                    and not hasattr(b, "mamba_aligned_state_indices")
                    and isinstance(b.kv_cache_spec, MambaSpec)
                    and b.kv_cache_spec.num_speculative_blocks >= 7
                    and b._stage_spec_decode(0, 0, 1, 8)
                    and g.kernel_block_size is None
                    and size > 0
                    and table.ndim == 2
                    and ok(table, (1, table.shape[1]))
                    and table.shape[1] >= (1048576 + size - 1) // size + 7
                    and ok(b.spec_state_indices_tensor, (8, 8))
                    and ok(b.spec_sequence_masks, (8,), torch.bool)
                    and ok(b.spec_token_indx, (64,))
                    and ok(b.spec_query_start_loc, (9,))
                    and ok(b.num_accepted_tokens, (8,))
                ):
                    return
                kdas.append((table, g, b))
            elif type(b) is KimiK3IndexerMetadataBuilder:
                if not (
                    index is None
                    and b.indexer_uses_fp4
                    and b.kv_cache_spec.block_size == g.kernel_block_size == 64
                    and g.kv_cache_spec.block_size == 1280
                    and g.kernel_block_stride >= 0
                    and g.kernel_slot_mapping is None
                    and b.dcp_world_size == 1
                    and b.compress_ratio == 1
                    and b.use_flattening
                    and not b.supports_varlen
                    and b.num_speculative_tokens == 7
                    and b.decode_threshold >= 8
                    and not b.use_adaptive_verification
                    and not b.use_pcp
                    and ok(table, (1, 820))
                    and ok(g.kernel_block_offsets, (20,))
                    and ok(g.kernel_block_table, (1, 1, 16400))
                    and ok(b.expanded_block_table_buffer, (8, 16400))
                    and ok(b.slot_mapping_buffer, (16384,), torch.int64)
                    and ok(b.decode_lens_buffer, (16384,))
                    and ok(b.per_req_decode_lens_buffer, (16384,))
                    and ok(b.decode_seq_lens_buffer, (16384,))
                ):
                    return
                index = (table, slots[gid], g, b)
            elif type(b) is ROCMAiterMLASparseMetadataBuilder:
                if not (
                    sparse is None
                    and b.dcp_world_size == 1
                    and not b.use_pcp
                    and g.kernel_block_size is None
                    and not b._use_persistent_metadata
                    and b.topk_tokens == 2048
                    and (b.reorder_batch_threshold or 1) >= 8
                    and not b.use_shardq
                    and ok(b.req_id_per_token_buffer, (16384,))
                    and ok(b.paged_kv_indptr, (16385,))
                ):
                    return
                sparse = (table, slots[gid], g, b)
            else:
                return
    if len(kdas) == 3 and index is not None and sparse is not None:
        return kdas, index, sparse


def _kda(b):
    return GDNAttentionMetadata(
        num_prefills=0,
        num_prefill_tokens=0,
        num_decodes=0,
        num_decode_tokens=0,
        num_spec_decodes=1,
        num_spec_decode_tokens=8,
        num_actual_tokens=8,
        spec_query_start_loc=b.spec_query_start_loc[:2],
        spec_state_indices_tensor=b.spec_state_indices_tensor[:1],
        spec_sequence_masks=b.spec_sequence_masks[:1],
        spec_sequence_masks_cpu=torch.ones(1, dtype=torch.bool, device="cpu"),
        spec_token_indx=b.spec_token_indx[:8],
        non_spec_token_indx=b.non_spec_token_indx[:0],
        num_accepted_tokens=b.num_accepted_tokens[:1],
        uniform_spec_sequence_length=8,
    )


def _index(g, i, lens, starts, bound):
    return DeepseekV32IndexerMetadata(
        seq_lens=lens,
        max_seq_len=bound,
        slot_mapping=i.slot_mapping_buffer[:8],
        num_decodes=1,
        num_decode_tokens=8,
        num_prefills=0,
        num_prefill_tokens=0,
        prefill=None,
        block_table=g.kernel_block_table[0],
        decode=DeepSeekV32IndexerDecodeMetadata(
            block_table=i.expanded_block_table_buffer[:8],
            seq_lens=i.decode_seq_lens_buffer[:8].unsqueeze(-1),
            decode_lens=i.decode_lens_buffer[:8],
            requires_padding=False,
            schedule_metadata=i.scheduler_metadata_buffer,
            indices=None,
            global_seq_lens=None,
            per_req_decode_lens=i.per_req_decode_lens_buffer[:1],
            decode_is_uniform=True,
            write_max_decode_len=8,
            query_start_loc=starts[:2],
        ),
    )


def _sparse(s, table, slots, lens, starts, bound):
    return s.metadata_cls(
        num_reqs=1,
        max_query_len=8,
        max_seq_len=bound,
        num_actual_tokens=8,
        query_start_loc=starts,
        slot_mapping=slots,
        block_table=table,
        req_id_per_token=s.req_id_per_token_buffer[:8],
        seq_lens=lens,
        block_size=s.kv_cache_spec.block_size,
        topk_tokens=s.topk_tokens,
        num_decodes=1,
        num_prefills=0,
        num_decode_tokens=8,
        decode_max_query_len=8,
        prefill_max_seq_len=0,
        prefill=None,
        cp_kv_cache_interleave_size=s.cp_kv_cache_interleave_size,
        shardq=None,
        attn_out_dtype=s.model_dtype,
        qo_indptr=s.qo_indptr[:9],
        paged_kv_last_page_len=s.paged_kv_last_page_len[:8],
        paged_kv_indices=s.paged_kv_indices[:16384],
        paged_kv_indptr=s.paged_kv_indptr[:9],
    )


def prepare(state, batch, bt, slots, groups, max_query_len, max_seq_len):
    if not _eligible(state, batch, groups, max_query_len):
        return
    plan = _layout(state, batch, bt, slots, groups)
    if plan is None:
        return
    kdas, index, sparse = plan
    if getattr(state, "_sd_metadata_key", None) != _key(
        batch.seq_lens.device, kdas, index
    ):
        return
    table, sm, group, s = sparse
    # Match the sparse builder's shrink clears on the first replay after
    # prefill. Dispatch rewrites the active request IDs and the full indptr.
    if s._prev_req_extent > 8:
        s.req_id_per_token_buffer[8 : s._prev_req_extent].fill_(0)
    if s._prev_indices_extent > 16384:
        s.paged_kv_indices[16384 : s._prev_indices_extent].fill_(0)
    dispatch(
        state.num_accepted_tokens_gpu,
        batch,
        [(t, b) for t, _, b in kdas],
        index,
        s,
    )
    logger.info_once("K31_C1_METADATA staged KDA, indexer and sparse metadata")
    s._prev_req_extent = 8
    s._prev_indices_extent = 16384
    args = batch.seq_lens[:1], batch.query_start_loc, max_seq_len
    metadata = {}
    for _, g, k in kdas:
        metadata.update(dict.fromkeys(g.layer_names, _kda(k)))
    metadata.update(
        dict.fromkeys(index[2].layer_names, _index(index[2], index[3], *args))
    )
    metadata.update(dict.fromkeys(group.layer_names, _sparse(s, table, sm, *args)))
    return metadata


def _key(device, kdas, index):
    # Only scalars. There are no cached views across graph/KV cache rebuilds.
    return (
        device,
        *(b.kv_cache_spec.block_size for _, _, b in kdas),
        index[2].kernel_block_stride or 20,
    )


@torch.inference_mode()
def warmup(runner):
    """Compile without reading or modifying any cache, slot, or step data."""
    from types import SimpleNamespace

    from vllm.models.kimi_k3.amd.specialized_decode.levers import (
        DRAFTMETA,
        EAGERPREP,
        SIDEPREP,
        lever_on,
    )
    from vllm.models.kimi_k3.amd.specialized_decode.model_state import (
        KimiK3ModelState,
        drop_draft_only_attn_groups,
    )

    state = runner.model_state
    p = getattr(runner, "_sd_prep", None)
    if not (
        type(state) is KimiK3ModelState
        and state._draft_layers
        and p
        and p.rejoin
        and not p.active
        and p.bt is runner.block_tables
        and p.gt == 4
        and p.draft == [4]
        and len(p.staging) == 1
        and p.draft == runner.speculator.draft_kv_cache_group_ids
        and runner.max_num_reqs == 1
        and runner.decode_query_len == 8
        and state.num_accepted_tokens_gpu.is_cuda
        and all(lever_on(flag) for flag in (SIDEPREP, DRAFTMETA, EAGERPREP))
        and not torch.cuda.is_current_stream_capturing()
    ):
        return
    state._sd_metadata_key = None
    groups = drop_draft_only_attn_groups(runner.attn_groups, state._draft_layers)
    ib = runner.input_buffers
    batch = SimpleNamespace(
        idx_mapping=ib.input_ids.new_empty(1, dtype=torch.int64),
        seq_lens=ib.seq_lens[:1],
        query_start_loc=ib.query_start_loc[:2],
    )
    tables = tuple(t[:1] for t in p.bt.input_block_tables)
    plan = _layout(state, batch, tables, p.bt.slot_mappings[:, :8], groups)
    if plan is None:
        logger.warning("K31_C1_METADATA skipped incompatible builder layout")
        return
    kdas, index, sparse = plan
    dispatch(
        state.num_accepted_tokens_gpu,
        batch,
        [(t, b) for t, _, b in kdas],
        index,
        sparse[3],
        warmup=True,
    )
    state._sd_metadata_key = _key(ib.seq_lens.device, kdas, index)
    logger.info("K31_C1_METADATA warmed target metadata for %s", state._sd_metadata_key)
