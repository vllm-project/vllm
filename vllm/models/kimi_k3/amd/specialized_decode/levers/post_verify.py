# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""C1 postprocessing for the guarded Kimi verification path."""

import os

import torch

from vllm.logger import init_logger
from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first
from vllm.models.kimi_k3.amd.ops.query_handoff import wait_row
from vllm.models.kimi_k3.amd.specialized_decode.levers import query_ticket
from vllm.models.kimi_k3.amd.specialized_decode.levers.dflash_pad import (
    PAD_SLOT_ID,
    _prepare_c1_kernel,
    _query_buffers,
)
from vllm.triton_utils import tl, triton
from vllm.v1.worker.gpu.input_batch import _post_update_kernel
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
    _prepare_dflash_inputs_kernel,
)
from vllm.v1.worker.mamba_utils import (
    _TEMPORAL_TILES,
    MambaSpecDecodeGPUContext,
    _copy_mamba_state_block,
)

logger = init_logger(__name__)

# K31_POST_UPDATE_VEC=1: the request-state update in _post_verify_c1 issues
# every load up front (_post_update_c1). Read once; part of the kernel key.
POST_UPDATE_VEC = tl.constexpr(os.getenv("K31_POST_UPDATE_VEC", "0") == "1")
# K31_PV_PREFETCH=1: the C1 query preparation and the vectorized request
# update issue every independent load in one round trip (slot 0, query
# [0, 8) assumed, checked on the loaded values; any other operand takes the
# original code). Read once; part of the kernel key.
PV_PREFETCH = tl.constexpr(os.getenv("K31_PV_PREFETCH", "0") == "1")


@triton.jit
def _pick8(values, i):
    """values[i] of an 8-lane vector (integers; 0 outside [0, 8))."""
    lanes = tl.arange(0, 8)
    return tl.sum(tl.where(lanes == i, values, 0), axis=0)


@triton.jit
def _prepare_c1_fast(
    inputs, positions, padding, starts, lens, slots, ctx_pos, ctx_slots,
    idx, sample_pos, idx_map, temp, seeds, target_pos, target_starts, req_idx,
    sampled, count, prefill, rejected, input_temp, input_seeds, table, stride,
    mask_token, block_size, max_len,
    INTERLEAVE: tl.constexpr, PAD: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    """_prepare_c1_kernel's program 0 (``_prepare_dflash_inputs_kernel`` with
    one request, seven query rows, CP 1, sampling from the anchor) for the C1
    operands: the slot, the query bounds, the counts, all eight target
    positions and sampled tokens, the sampling state and the prefill token
    are loaded together; only the block-table lookups depend on them. The
    same values are stored; other operands run the original kernel."""
    lanes = tl.arange(0, 8)
    r = tl.load(req_idx)
    ctx_start = tl.load(target_starts)
    ctx_end = tl.load(target_starts + 1)
    num_rejected = tl.load(rejected)
    num_sampled = tl.load(count)
    pos8 = tl.load(target_pos + lanes)
    tok8 = tl.load(sampled + lanes)
    pre0 = tl.load(prefill)
    t0 = tl.load(input_temp)
    s0 = tl.load(input_seeds)
    valid_ctx_end = ctx_end - num_rejected
    fast = (
        (r == 0) & (ctx_start == 0) & (ctx_end == 8)
        & (valid_ctx_end >= 1) & (valid_ctx_end <= 8) & (num_sampled <= 8)
    )  # fmt: skip
    if fast:
        num_ctx = ctx_end - ctx_start
        num_valid_ctx = valid_ctx_end - ctx_start
        if num_sampled > 0:
            bonus_token = _pick8(tok8, num_sampled - 1).to(tl.int32)
        else:
            bonus_token = pre0.to(tl.int32)
        last_valid_pos = _pick8(pos8, valid_ctx_end - 1)
        j = tl.arange(0, BLOCK)
        is_ctx = j < num_ctx
        is_valid_ctx = j < num_valid_ctx
        is_query = (j >= num_valid_ctx) & (j < num_valid_ctx + 7)
        query_off = j - num_valid_ctx
        sel = (j[:, None] == lanes[None, :]) & is_valid_ctx[:, None]
        ctx_p = tl.sum(tl.where(sel, pos8[None, :], 0), axis=1)
        ctx_block_num = tl.minimum(ctx_p // block_size, stride - 1)
        ctx_block_id = tl.load(table + ctx_block_num, mask=is_valid_ctx, other=0).to(
            tl.int64
        )
        ctx_resident = is_valid_ctx & (ctx_block_id != 0)
        local_ctx_slot = ctx_block_id * block_size + ctx_p % block_size
        ctx_slot = tl.where(ctx_resident, local_ctx_slot, PAD)
        tl.store(ctx_pos + ctx_start + j, ctx_p, mask=is_ctx)
        tl.store(ctx_slots + ctx_start + j, ctx_slot, mask=is_ctx)
        query_pos = last_valid_pos + 1 + query_off
        is_bonus = is_query & (query_off == 0)
        input_id = tl.where(is_bonus, bonus_token, mask_token)
        q_block_num = tl.minimum(query_pos // block_size, stride - 1)
        q_block_id = tl.load(table + q_block_num, mask=is_query, other=0).to(tl.int64)
        q_resident = is_query & (q_block_id != 0)
        local_q_slot = q_block_id * block_size + query_pos % block_size
        q_slot = tl.where(q_resident, local_q_slot, PAD)
        tl.store(inputs + query_off, input_id, mask=is_query)
        tl.store(padding + query_off, False, mask=is_query)
        clamped_query_pos = tl.minimum(query_pos, max_len - 1)
        tl.store(positions + query_off, clamped_query_pos, mask=is_query)
        tl.store(slots + query_off, q_slot, mask=is_query)
        tl.store(idx + query_off, query_off, mask=is_query)
        tl.store(sample_pos + query_off, query_pos + 1, mask=is_query)
        tl.store(idx_map + query_off, r, mask=is_query)
        tl.store(starts, 0)
        tl.store(lens, tl.minimum(last_valid_pos + 1 + 7, max_len))
        tl.store(temp + r, t0)
        tl.store(seeds + r, s0)
        tl.store(starts + 1 + j, 7, mask=j < 1)
    else:
        _prepare_dflash_inputs_kernel(
            inputs, positions, padding, starts, lens, slots, ctx_pos, ctx_slots,
            idx, sample_pos, idx_map, temp, seeds, target_pos, target_starts, req_idx,
            sampled + tl.maximum(num_sampled - 1, 0), prefill, count, rejected,
            input_temp, input_seeds, table, stride, mask_token, block_size,
            7, 7, 1, 7, max_len, 0,
            SAMPLE_FROM_ANCHOR=True, PAD_SLOT_ID=PAD, CP_SIZE=1,
            CP_INTERLEAVE=INTERLEAVE, BLOCK_SIZE=BLOCK,
        )  # fmt: skip


@triton.jit
def _post_update_c1_fast(
    idx_mapping_ptr,
    num_computed_tokens_ptr,
    last_sampled_tokens_ptr,
    output_bin_counts_ptr,
    output_bin_counts_stride,
    sampled_tokens_ptr,
    num_sampled_ptr,
    num_rejected_ptr,
    query_start_loc_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    total_len_ptr,
):
    """_post_update_c1 (request 0, at most 8 sampled tokens) with the slot-0
    request state loaded beside the slot itself: one round trip before the
    stores. Another slot takes _post_update_c1."""
    lanes = tl.arange(0, 8)
    r = tl.load(idx_mapping_ptr)
    total0 = tl.load(total_len_ptr)
    computed0 = tl.load(num_computed_tokens_ptr)
    num_sampled = tl.load(num_sampled_ptr)
    num_rejected = tl.load(num_rejected_ptr)
    query_start = tl.load(query_start_loc_ptr)
    query_end = tl.load(query_start_loc_ptr + 1)
    tok8 = tl.load(sampled_tokens_ptr + lanes)
    if (r == 0) & (num_sampled <= 8):
        query_len = query_end - query_start
        taken = lanes < num_sampled
        last = _pick8(tok8, tl.maximum(num_sampled - 1, 0))
        if num_sampled > 0:
            tl.store(last_sampled_tokens_ptr, last)
            tl.store(total_len_ptr, total0 + num_sampled)
        tl.store(all_token_ids_ptr + total0 + lanes, tok8, mask=taken)
        if output_bin_counts_ptr is not None:
            tl.atomic_add(output_bin_counts_ptr + tok8, 1, mask=taken, sem="relaxed")
        computed_delta = query_len - num_rejected
        if computed_delta != 0:
            tl.store(num_computed_tokens_ptr, computed0 + computed_delta)
    else:
        _post_update_c1(
            idx_mapping_ptr,
            num_computed_tokens_ptr,
            last_sampled_tokens_ptr,
            output_bin_counts_ptr,
            output_bin_counts_stride,
            sampled_tokens_ptr,
            0,
            num_sampled_ptr,
            num_rejected_ptr,
            query_start_loc_ptr,
            all_token_ids_ptr,
            all_token_ids_stride,
            total_len_ptr,
            MAX_SAMPLED=8,
        )


@triton.jit
def _post_update_c1(
    idx_mapping_ptr,
    num_computed_tokens_ptr,
    last_sampled_tokens_ptr,
    output_bin_counts_ptr,
    output_bin_counts_stride,
    sampled_tokens_ptr,
    sampled_tokens_stride,
    num_sampled_ptr,
    num_rejected_ptr,
    query_start_loc_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    total_len_ptr,
    MAX_SAMPLED: tl.constexpr,
):
    """_post_update_kernel without drafts for rows of at most MAX_SAMPLED
    tokens: the same final request state. The stock loop takes two dependent
    round trips per sampled token (the token, then its output bin) and its
    stores keep every later load behind them. Here all loads issue up front,
    the tokens as one vector, and each output bin is an integer atomic add
    (exact, and correct for repeated tokens)."""
    req_id = tl.program_id(0)
    req_state_idx = tl.load(idx_mapping_ptr + req_id)
    if req_state_idx >= 0:
        lanes = tl.arange(0, MAX_SAMPLED)
        total_len = tl.load(total_len_ptr + req_state_idx)
        num_sampled = tl.load(num_sampled_ptr + req_id)
        num_rejected = tl.load(num_rejected_ptr + req_id)
        num_computed = tl.load(num_computed_tokens_ptr + req_state_idx)
        if query_start_loc_ptr is None:
            query_len = 0
        else:
            query_start = tl.load(query_start_loc_ptr + req_id)
            query_end = tl.load(query_start_loc_ptr + req_id + 1)
            query_len = query_end - query_start
        row = sampled_tokens_ptr + req_id * sampled_tokens_stride
        taken = lanes < num_sampled
        tokens = tl.load(row + lanes, mask=taken, other=0)
        last = tl.load(row + tl.maximum(num_sampled - 1, 0))
        if num_sampled > 0:
            tl.store(last_sampled_tokens_ptr + req_state_idx, last)
            tl.store(total_len_ptr + req_state_idx, total_len + num_sampled)
        tl.store(
            all_token_ids_ptr
            + req_state_idx * all_token_ids_stride
            + total_len
            + lanes,
            tokens,
            mask=taken,
        )
        if output_bin_counts_ptr is not None:
            tl.atomic_add(
                output_bin_counts_ptr
                + req_state_idx * output_bin_counts_stride
                + tokens,
                1,
                mask=taken,
                sem="relaxed",
            )
        computed_delta = query_len - num_rejected
        if computed_delta != 0:
            tl.store(
                num_computed_tokens_ptr + req_state_idx, num_computed + computed_delta
            )


@triton.jit
def _post_verify_c1(
    idx,
    computed,
    last,
    bins,
    bin_stride,
    sampled,
    sample_stride,
    count,
    rejected,
    starts,
    all_ids,
    all_stride,
    total,
    seq_lens,
    accepted,
    snapshot,
    state_idx,
    tables,
    table_stride: tl.int64,
    bases,
    block_strides,
    elem_sizes,
    inner_sizes,
    widths,
    groups,
    dim_rows,
    dim_strides,
    BLOCK: tl.constexpr,
    COPY: tl.constexpr,
    DIM_FIRST: tl.constexpr,
    TILES: tl.constexpr,
    OFFSET: tl.constexpr = 0,
):
    # C1 has one slot, one fully scheduled verify and no padding. Before the
    # forward pass, prepare_pos_seq_lens wrote seq_lens = computed + query_len.
    # Use this read-only value in every CTA. Only state 0, tile 0 writes request
    # state, so there is no inter-CTA dependence on the advanced counter.
    state = tl.program_id(1)
    tile = tl.program_id(2) - OFFSET
    n = tl.maximum(tl.load(count), 1)
    new = tl.load(seq_lens) - tl.load(rejected)
    src = tl.load(state_idx)
    running = new - n + 1
    aligned = (new // BLOCK) * BLOCK
    copy = aligned >= running
    bias = aligned - running
    dst = aligned // BLOCK - 1
    same = src == dst

    if state == 0 and tile == 0:
        if PV_PREFETCH:
            # Every load of the update first; the two counters after it.
            _post_update_c1_fast(
                idx,
                computed,
                last,
                bins,
                bin_stride,
                sampled,
                count,
                rejected,
                starts,
                all_ids,
                all_stride,
                total,
            )
            tl.store(snapshot, n)
            tl.store(accepted, tl.where(copy & same, 1, n))
        else:
            # Preserve the V2 snapshot even when a same-block copy resets the
            # live accepted count. The original update serializes repeated IDs.
            tl.store(snapshot, n)
            tl.store(accepted, tl.where(copy & same, 1, n))
        if PV_PREFETCH:
            pass
        elif POST_UPDATE_VEC:
            _post_update_c1(
                idx,
                computed,
                last,
                bins,
                bin_stride,
                sampled,
                sample_stride,
                count,
                rejected,
                starts,
                all_ids,
                all_stride,
                total,
                MAX_SAMPLED=8,
            )
        else:
            _post_update_kernel(
                idx,
                computed,
                last,
                bins,
                bin_stride,
                sampled,
                sample_stride,
                count,
                rejected,
                starts,
                all_ids,
                all_stride,
                total,
                None,
                None,
                0,
            )

    if copy and not (same and bias == 0):
        _copy_mamba_state_block(
            state,
            0,
            src,
            dst,
            bias,
            tables,
            table_stride,
            bases,
            block_strides,
            elem_sizes,
            inner_sizes,
            widths,
            groups,
            dim_rows,
            dim_strides,
            tile,
            COPY,
            DIM_FIRST,
            TILES,
        )


@triton.jit
def _post_verify_query_c1(
    idx, computed, last, bins, bin_stride, sampled, sample_stride, count,
    rejected, starts, all_ids, all_stride, total, seq_lens, accepted, snapshot,
    state_idx, tables, table_stride: tl.int64, bases, block_strides, elem_sizes,
    inner_sizes, widths, groups, dim_rows, dim_strides,
    inputs, positions, padding, q_starts, q_lens, slots, ctx_pos, ctx_slots,
    sample_idx, sample_pos, idx_map, temp, seeds, target_pos, prefill,
    input_temp, input_seeds, table, stride, mask_token, block_size,
    max_tokens, max_len, n_states, n_query,
    INTERLEAVE: tl.constexpr, PAD: tl.constexpr,
    BLOCK: tl.constexpr, COPY: tl.constexpr, DIM_FIRST: tl.constexpr,
    TILES: tl.constexpr,
):  # fmt: skip
    # The first plane prepares the entire query. Other planes keep the
    # original (state, temporal tile) mapping. They have disjoint outputs.
    state = tl.program_id(1)
    if tl.program_id(2) == 0:
        if state < n_query:
            # C1 slot 0. Use the exact source of _post_update_kernel's last
            # token so this CTA never reads another CTA's output. On count
            # zero the DFlash kernel reads prefill instead.
            if PV_PREFETCH:
                if state == 0:
                    _prepare_c1_fast(
                        inputs, positions, padding, q_starts, q_lens, slots, ctx_pos,
                        ctx_slots, sample_idx, sample_pos, idx_map, temp, seeds,
                        target_pos, starts, idx, sampled, count, prefill, rejected,
                        input_temp, input_seeds, table, stride, mask_token, block_size,
                        max_len, INTERLEAVE=INTERLEAVE, PAD=PAD, BLOCK=256,
                    )  # fmt: skip
                else:
                    # Query padding rows (program 0 of the plane is above).
                    bonus = sampled + tl.maximum(tl.load(count) - 1, 0)
                    _prepare_c1_kernel(
                        inputs, positions, padding, q_starts, q_lens, slots, ctx_pos,
                        ctx_slots, sample_idx, sample_pos, idx_map, temp, seeds,
                        target_pos, starts, idx, bonus, prefill, count, rejected,
                        input_temp, input_seeds, table, stride, mask_token, block_size,
                        max_tokens, max_len, INTERLEAVE=INTERLEAVE, PAD=PAD, BLOCK=256,
                    )  # fmt: skip
            else:
                bonus = sampled + tl.maximum(tl.load(count) - 1, 0)
                _prepare_c1_kernel(
                    inputs, positions, padding, q_starts, q_lens, slots, ctx_pos,
                    ctx_slots, sample_idx, sample_pos, idx_map, temp, seeds,
                    target_pos, starts, idx, bonus, prefill, count, rejected,
                    input_temp, input_seeds, table, stride, mask_token, block_size,
                    max_tokens, max_len, INTERLEAVE=INTERLEAVE, PAD=PAD, BLOCK=256,
                )  # fmt: skip
    elif state < n_states:
        _post_verify_c1(
            idx, computed, last, bins, bin_stride, sampled, sample_stride, count,
            rejected, starts, all_ids, all_stride, total, seq_lens, accepted, snapshot,
            state_idx, tables, table_stride, bases, block_strides, elem_sizes,
            inner_sizes, widths, groups, dim_rows, dim_strides,
            BLOCK=BLOCK, COPY=COPY, DIM_FIRST=DIM_FIRST, TILES=TILES, OFFSET=1,
        )  # fmt: skip


@triton.jit(do_not_specialize=["generation"])
def _post_verify_query_c1_acquire(
    words, generation,
    idx, computed, last, bins, bin_stride, sampled, sample_stride, count,
    rejected, starts, all_ids, all_stride, total, seq_lens, accepted, snapshot,
    state_idx, tables, table_stride: tl.int64, bases, block_strides, elem_sizes,
    inner_sizes, widths, groups, dim_rows, dim_strides,
    inputs, positions, padding, q_starts, q_lens, slots, ctx_pos, ctx_slots,
    sample_idx, sample_pos, idx_map, temp, seeds, target_pos, prefill,
    input_temp, input_seeds, table, stride, mask_token, block_size,
    max_tokens, max_len, n_states, n_query,
    INTERLEAVE: tl.constexpr, PAD: tl.constexpr,
    BLOCK: tl.constexpr, COPY: tl.constexpr, DIM_FIRST: tl.constexpr,
    TILES: tl.constexpr,
):  # fmt: skip
    _post_verify_query_c1(
        idx, computed, last, bins, bin_stride, sampled, sample_stride, count,
        rejected, starts, all_ids, all_stride, total, seq_lens, accepted, snapshot,
        state_idx, tables, table_stride, bases, block_strides, elem_sizes,
        inner_sizes, widths, groups, dim_rows, dim_strides, inputs, positions,
        padding, q_starts, q_lens, slots, ctx_pos, ctx_slots, sample_idx, sample_pos,
        idx_map, temp, seeds, target_pos, prefill, input_temp, input_seeds, table,
        stride, mask_token, block_size, max_tokens, max_len, n_states, n_query,
        INTERLEAVE, PAD, BLOCK, COPY, DIM_FIRST, TILES,
    )  # fmt: skip
    # Exactly eight previously idle CTAs on the query plane.
    state = tl.program_id(1)
    if (tl.program_id(2) == 0) & (state >= n_query) & (state < n_query + 8):
        wait_row(words, state - n_query, generation)


@triton.jit(do_not_specialize=["generation"])
def _post_verify_query_c1_relay(
    relay_word, relay_epoch, words, generation,
    idx, computed, last, bins, bin_stride, sampled, sample_stride, count,
    rejected, starts, all_ids, all_stride, total, seq_lens, accepted, snapshot,
    state_idx, tables, table_stride: tl.int64, bases, block_strides, elem_sizes,
    inner_sizes, widths, groups, dim_rows, dim_strides,
    inputs, positions, padding, q_starts, q_lens, slots, ctx_pos, ctx_slots,
    sample_idx, sample_pos, idx_map, temp, seeds, target_pos, prefill,
    input_temp, input_seeds, table, stride, mask_token, block_size,
    max_tokens, max_len, n_states, n_query,
    INTERLEAVE: tl.constexpr, PAD: tl.constexpr,
    BLOCK: tl.constexpr, COPY: tl.constexpr, DIM_FIRST: tl.constexpr,
    TILES: tl.constexpr,
):  # fmt: skip
    """K31_RELEASE_EPOCH: the acquire launch, and its idle plane-0 row after
    the ticket waiters records the draft epoch it sees, tagged with the
    ticket generation, for the prep stream's release relay
    (release_epoch). This launch runs after the previous DSpark stack and
    before the next one, which bumps the epoch first."""
    _post_verify_query_c1_acquire(
        words, generation,
        idx, computed, last, bins, bin_stride, sampled, sample_stride, count,
        rejected, starts, all_ids, all_stride, total, seq_lens, accepted, snapshot,
        state_idx, tables, table_stride, bases, block_strides, elem_sizes,
        inner_sizes, widths, groups, dim_rows, dim_strides, inputs, positions,
        padding, q_starts, q_lens, slots, ctx_pos, ctx_slots, sample_idx, sample_pos,
        idx_map, temp, seeds, target_pos, prefill, input_temp, input_seeds, table,
        stride, mask_token, block_size, max_tokens, max_len, n_states, n_query,
        INTERLEAVE, PAD, BLOCK, COPY, DIM_FIRST, TILES,
    )  # fmt: skip
    if (tl.program_id(2) == 0) & (tl.program_id(1) == n_query + 8):
        seen = tl.load(relay_epoch, cache_modifier=".cv").to(tl.int64)
        tag = generation.to(tl.int64) << 32
        tl.store(relay_word, tag | (seen & 0xFFFFFFFF), cache_modifier=".wt")


def _query(runner, batch, idx, sampled, count, starts, lens):
    """Only the eager, single-group DSpark proposal after a verified C1 step."""
    from vllm.models.kimi_k3.amd.specialized_decode.levers import is_active
    from vllm.v1.worker.gpu.spec_decode.dspark.speculator import DSparkSpeculator

    spec = runner.speculator
    if (
        not is_active()
        or os.getenv("K31_DFLASH_PAD") != "1"
        or type(spec) is not DSparkSpeculator
        or spec.pcp_manager is not None
        or spec.dcp_size != 1
        or spec.dp_size != 1
        or spec.max_num_reqs != 1
        or spec.num_speculative_steps != 7
        or spec.num_query_per_req != 7
        or not spec.sample_from_anchor
        or len(spec.draft_kv_cache_group_ids) != 1
        or spec.input_buffers is spec.target_input_buffers
        or batch.idx_mapping is not idx
        or batch.query_start_loc is not starts
        or batch.seq_lens is not lens
        or sampled.dtype != torch.int64
        or sampled.device.type != "cuda"
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    gid = spec.draft_kv_cache_group_ids[0]
    bt = spec.block_tables
    if not 0 <= gid < len(bt.input_block_tables):
        return None
    req = runner.req_states
    sampling = runner.sampler.sampling_states
    # DFlashSpeculator.propose's positional arguments to prepare_dflash_inputs,
    # excluding num_rejected. It holds the single-use mark so must not be in it.
    return _query_plan((
        spec.input_buffers, bt.slot_mappings[gid], spec.context_positions,
        spec._context_slot_mappings[0], spec.sample_indices, spec.sample_pos,
        spec.sample_idx_mapping, spec.temperature, spec.seeds, batch, count,
        req.last_sampled_tokens, req.next_prefill_tokens, sampling.temperature.gpu,
        sampling.seeds.gpu, bt.input_block_tables[gid], bt.block_sizes[gid],
        bt.cp_rank, spec.dcp_size, bt.cp_interleave, spec.parallel_drafting_token_id,
        spec.num_query_per_req, spec.num_speculative_steps, spec.max_num_reqs,
        spec.max_num_tokens, spec.max_model_len, spec.sample_from_anchor,
        batch.num_reqs,
    ))  # fmt: skip


def _query_plan(expected):
    (
        ib, slots, ctx_pos, ctx_slots, idx, pos, idx_map, temp, seeds, batch, count,
        last, prefill, input_temp, input_seeds, table, block_size, cp_rank, cp_size,
        interleave, mask_token, nq, k, max_reqs, capacity, max_len, anchor, num_reqs,
    ) = expected  # fmt: skip
    if (
        num_reqs != 1
        or batch.num_reqs != 1
        or batch.num_tokens != 8
        or batch.idx_mapping_np.shape != (1,)
        or batch.idx_mapping_np[0] != 0
        or max_reqs != 1
        or cp_rank != 0
        or cp_size != 1
        or not anchor
        or nq != 7
        or k != 7
        or capacity < 1024
        or ib.max_num_tokens < capacity
        or slots.numel() < capacity
        or ctx_pos.numel() < 8
        or ctx_slots.numel() < 8
        or min(idx.numel(), pos.numel(), idx_map.numel()) < 7
        or not slots.is_contiguous()
        or not ctx_slots.is_contiguous()
        or table.ndim != 2
        or table.shape[0] != 1
        or table.shape[1] == 0
        or table.stride() != (table.shape[1], 1)
    ):
        return None
    extra = (
        ib.input_ids, ib.positions, ib.is_padding, ib.query_start_loc, ib.seq_lens,
        slots, ctx_pos, ctx_slots, idx, pos, idx_map, temp, seeds, batch.positions,
        prefill, input_temp, input_seeds, table, table.stride(0), mask_token,
        block_size, capacity, max_len,
    )  # fmt: skip
    return expected, extra, interleave, 1 + (capacity - 7 + 255) // 256


def try_update(
    runner, idx, sampled, count, rejected, starts, lens, batch=None, *, warmup=False
):
    """Called after output-copy dispatch with the same verified C1 tensors."""
    from vllm.models.kimi_k3.amd.specialized_decode.model_state import KimiK3ModelState

    state = runner.model_state
    if (
        type(state) is not KimiK3ModelState
        or not state._align_mode
        or state.recoverssm is not None
        or not runner.is_last_pp_rank
        or runner.pp_handler is not None
        or runner.pcp_manager is not None
        or runner.dcp_size != 1
        or runner.max_num_reqs != 1
        or runner.batch_sharder is not None
        or runner.adaptive_verification is not None
        or runner.sampler is None
        or runner.sampler.req_states is not runner.req_states
        or idx.shape != (1,)
        or sampled.shape != (1, 8)
        or sampled.stride(1) != 1
        or count.shape != (1,)
        or rejected.shape != (1,)
        or starts.shape != (2,)
        or not starts.is_contiguous()
        or lens.shape != (1,)
        or lens.dtype != torch.int32
    ):
        return False
    ctx = state._mamba_ctx
    if (
        type(ctx) is not MambaSpecDecodeGPUContext
        or not ctx.is_initialized
        or ctx.num_states < 1
        or ctx.block_size < 8
        or ctx.num_accepted_tokens_out.shape != (1,)
        or state.num_accepted_tokens_gpu.shape != (1,)
        or state._mamba_state_idx_gpu.shape != (1,)
    ):
        return False
    plan = None
    if batch is not None:
        plan = _query(runner, batch, idx, sampled, count, starts, lens)
    if warmup and plan is None:
        return False
    _launch(runner, idx, sampled, count, rejected, starts, lens, plan, warmup=warmup)
    return True


def _relay(runner, grid, n_query):
    """K31_RELEASE_EPOCH: the release relay when this acquire launch has the
    idle plane-0 row after its eight ticket waiters (n_query + 8)."""
    from vllm.models.kimi_k3.amd.specialized_decode.levers import release_epoch

    if not release_epoch.enabled() or grid[2] != 17 or grid[1] < n_query + 9:
        return None
    return release_epoch.relay_for(runner)


def _launch(runner, idx, sampled, count, rejected, starts, lens, plan, *, warmup=False):
    state = runner.model_state
    ctx = state._mamba_ctx
    req = runner.req_states
    bins = runner.sampler.penalties_state.output_bin_counts
    ids = req.all_token_ids.gpu
    kernel = _post_verify_c1
    grid = (1, ctx.num_states, _TEMPORAL_TILES)
    extra = ()
    options = {}
    if plan is not None:
        expected, extra, interleave, n_query = plan
        kernel = _post_verify_query_c1
        extra += (ctx.num_states, n_query)
        options = dict(INTERLEAVE=interleave, PAD=PAD_SLOT_ID)
        grid = (1, max(n_query, ctx.num_states), _TEMPORAL_TILES + 1)
    ticket = None
    if plan is not None and not warmup:
        ticket = query_ticket.claim(runner, expected[9], ctx.num_states, n_query)
        if ticket is not None:
            kernel = _post_verify_query_c1_acquire
    args = (
        idx,
        req.num_computed_tokens.gpu,
        req.last_sampled_tokens,
        bins,
        bins.stride(0) if bins is not None else 0,
        sampled,
        sampled.stride(0),
        count,
        rejected,
        starts,
        ids,
        ids.stride(0),
        req.total_len.gpu,
        lens,
        state.num_accepted_tokens_gpu,
        ctx.num_accepted_tokens_out,
        state._mamba_state_idx_gpu,
        ctx.block_table_ptrs,
        ctx.block_table_stride_req,
        ctx.state_base_addrs,
        ctx.state_block_strides,
        ctx.state_elem_sizes,
        ctx.state_inner_sizes,
        ctx.state_conv_widths,
        ctx.state_group_indices,
        ctx.state_dim_row_count,
        ctx.state_dim_row_stride,
        *extra,
    )
    options.update(
        BLOCK=ctx.block_size,
        COPY=1024,
        DIM_FIRST=is_conv_state_dim_first(),
        TILES=_TEMPORAL_TILES,
        num_warps=1,
    )
    if warmup:
        kernel.warmup(*args, **options, grid=grid)
        if (
            plan is not None
            and ctx.num_states >= n_query + 8
            and query_ticket.enabled()
            and query_ticket.supported(idx.device)
        ):
            # Compile both signatures. No live publication or poll.
            from vllm.models.kimi_k3.amd.specialized_decode.levers import ctxkv

            words = idx.new_empty((8, 64), dtype=torch.int32)
            _post_verify_query_c1_acquire.warmup(words, 17, *args, **options, grid=grid)
            relay = _relay(runner, grid, n_query)
            if relay is not None:
                _post_verify_query_c1_relay.warmup(
                    relay.word, relay.epoch, words, 17, *args, **options, grid=grid
                )
            ctxkv.warmup_release(runner.speculator, words)
        return
    if ticket is None:
        kernel[grid](*args, **options)
    else:
        relay = _relay(runner, grid, n_query)
        if relay is not None:
            _post_verify_query_c1_relay[grid](
                relay.word, relay.epoch, *ticket.args, *args, **options
            )
            # AsyncOutput.on_draft_prepared (device_event) launches the relay.
            rejected._sd_release_relay = (relay, ticket.generation, ticket.box.prep)
        else:
            kernel[grid](*ticket.args, *args, **options)
        rejected._sd_ctx_acquired = ticket
    if plan is not None:
        # DSpark.prepare_propose updates draft-logit ownership only on this
        # route. No query inputs or destinations are modified before propose.
        rejected._sd_query_done = (
            expected,
            _query_buffers(expected[0], expected[9]),
            torch.cuda.current_stream(),
        )
        logger.info_once("K31_VERIFY_QUERY prepared DSpark inputs in C1 post")
    logger.info_once("K31_VERIFY_POST fused C1 request and Mamba state updates")
