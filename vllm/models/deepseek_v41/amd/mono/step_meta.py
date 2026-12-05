# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One-launch input preparation of a --monokernel decode step (gfx950).

Before the target graph of a decode step `GPUModelRunner.prepare_inputs` and
`prepare_attn` issue about a dozen small launches and three host-to-device
copies. `FusedDecodeInputs.prepare` (through the model state's
`prepare_step_inputs` hook) does their work in one launch: the batch's
`idx_mapping`, `cu_num_logits` and `query_start_loc` are staged in one pinned
host slot that `_step_meta_kernel` reads in place over UVA, and the kernel runs
the work of

  * the unpack of the three arrays, `torch.arange` of `cu_num_logits`, the
    `expanded_local_pos` zeros and the `is_padding` fills,
  * `expand_idx_mapping`,
  * `prepare_pos_seq_lens`,
  * `combine_sampled_and_draft_tokens`,
  * `BlockTables.gather_block_tables`,
  * `BlockTables.compute_slot_mappings` and
  * the engram lookback gather of `DeepseekV41ModelState._fill_lookback`,

with the same arithmetic, so every output is bit-identical to the runner's
(`tests/models/test_dsv41_mono_decode.py` compares them with the runner's ops
and with `prepare_inputs` / `prepare_attn` themselves).

The fused path covers the steady-state decode batch only: no prefill row, no
adaptive verification, no context parallelism, no LoRA, no R-SWA, no fast
prefill. Anything else returns None and the runner takes its own path.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch

from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import is_uva_available
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu.buffer_utils import UvaBuffer, _load_ptr

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
    from vllm.v1.worker.gpu.model_runner import BatchReqState, GPUModelRunner
    from vllm.v1.worker.gpu.states import RequestState

TAIL_CHUNK = 4096
BLOCK = 1024


@triton.jit
def _gather_row(
    src_row_ptr,
    dst_row_ptr,
    num_blocks,
    num_null,
    BLOCK_SIZE: tl.constexpr,
):
    for i in tl.range(0, num_blocks, BLOCK_SIZE):
        offset = i + tl.arange(0, BLOCK_SIZE)
        block_ids = tl.load(
            src_row_ptr + offset,
            mask=(offset >= num_null) & (offset < num_blocks),
            other=0,
        )
        tl.store(dst_row_ptr + offset, block_ids, mask=offset < num_blocks)


@triton.jit(
    do_not_specialize=[
        "num_reqs",
        "num_tokens",
        "num_tokens_padded",
        "num_rows",
        "max_num_tokens",
        "num_tail",
        "all_token_ids_stride",
    ]
)
def _step_meta_kernel(
    # [num_reqs] int32 idx_mapping, [num_reqs + 1] cu_num_logits,
    # [qsl_len] query_start_loc, back to back (UVA)
    stage_ptr,
    num_reqs,
    qsl_len,
    # persistent request state
    num_computed_tokens_ptr,
    last_sampled_tokens_ptr,
    prefill_len_ptr,
    draft_tokens_ptr,
    draft_tokens_stride,
    # per-step outputs
    idx_mapping_ptr,  # [num_reqs] int64
    cu_num_logits_ptr,  # [num_reqs + 1] int32
    query_start_loc_ptr,  # [qsl_len] int32
    positions_ptr,
    seq_lens_ptr,  # [max_num_reqs] int32
    max_num_reqs,
    input_ids_ptr,
    logits_indices_ptr,  # [num_logits] int64
    expanded_idx_mapping_ptr,  # [num_logits] int64
    expanded_local_pos_ptr,  # [num_logits] int32
    is_padding_ptr,
    num_tokens,
    num_tokens_padded,
    # block tables and slot mappings
    src_block_table_ptrs,
    dst_block_table_ptrs,
    block_table_strides,
    num_blocks_ptr,
    num_blocks_stride,
    sliding_window_reach_ptr,
    block_sizes_ptr,
    slot_mapping_enabled_ptr,
    slot_mappings_ptr,
    slot_mappings_stride,
    num_rows,
    max_num_tokens,
    num_tail,
    # engram lookback windows [num_lookback, DEPTH] (optional)
    lookback_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    NUM_GROUPS: tl.constexpr,
    TAIL_CHUNK: tl.constexpr,
    NUM_NEW_SAMPLED_TOKENS: tl.constexpr,
    MASK_SLIDING_WINDOW: tl.constexpr,
    SET_PADDING: tl.constexpr,
    PAD_ID: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    LOGITS_BLOCK: tl.constexpr,
    DEPTH: tl.constexpr,
    BLOCK_DEPTH: tl.constexpr,
):
    pid = tl.program_id(0)
    n_req = num_reqs + 1
    n_bt = NUM_GROUPS * num_rows
    n_slot = NUM_GROUPS * num_reqs

    if pid < n_req:
        # ---- per request: positions, seq_lens, expanded rows, input ids ----
        r = pid
        if r == num_reqs:
            # The program after the last request: unused seq_lens as 0, the
            # padded query_start_loc, and the is_padding fills.
            for i in tl.range(num_reqs, max_num_reqs, BLOCK_SIZE):
                offs = i + tl.arange(0, BLOCK_SIZE)
                tl.store(seq_lens_ptr + offs, 0, mask=offs < max_num_reqs)
            for i in tl.range(0, qsl_len, BLOCK_SIZE):
                offs = i + tl.arange(0, BLOCK_SIZE)
                v = tl.load(
                    stage_ptr + num_reqs + n_req + offs,
                    mask=offs < qsl_len,
                    other=0,
                )
                tl.store(query_start_loc_ptr + offs, v, mask=offs < qsl_len)
            if SET_PADDING:
                for i in tl.range(0, num_tokens_padded, BLOCK_SIZE):
                    offs = i + tl.arange(0, BLOCK_SIZE)
                    tl.store(
                        is_padding_ptr + offs,
                        offs >= num_tokens,
                        mask=offs < num_tokens_padded,
                    )
            return

        req_state_idx = tl.load(stage_ptr + r)
        cu_start = tl.load(stage_ptr + num_reqs + r)
        cu_end = tl.load(stage_ptr + num_reqs + r + 1)
        qsl_base = stage_ptr + num_reqs + n_req
        start = tl.load(qsl_base + r)
        end = tl.load(qsl_base + r + 1)
        query_len = end - start

        tl.store(idx_mapping_ptr + r, req_state_idx.to(tl.int64))
        tl.store(cu_num_logits_ptr + r, cu_start)
        if r == num_reqs - 1:
            tl.store(cu_num_logits_ptr + num_reqs, cu_end)

        num_computed = tl.load(num_computed_tokens_ptr + req_state_idx)
        seq_len = num_computed + query_len
        tl.store(seq_lens_ptr + r, seq_len)
        for i in tl.range(0, query_len, BLOCK_SIZE):
            offs = i + tl.arange(0, BLOCK_SIZE)
            tl.store(
                positions_ptr + start + offs, num_computed + offs, mask=offs < query_len
            )

        # expand_idx_mapping
        num_logits = cu_end - cu_start
        blk = tl.arange(0, LOGITS_BLOCK)
        lmask = blk < num_logits
        tl.store(
            expanded_idx_mapping_ptr + cu_start + blk,
            req_state_idx.to(tl.int64),
            mask=lmask,
        )
        tl.store(expanded_local_pos_ptr + cu_start + blk, blk, mask=lmask)

        # combine_sampled_and_draft_tokens
        num_draft_tokens = num_logits - NUM_NEW_SAMPLED_TOKENS
        logits_start = end - num_logits
        tl.store(logits_indices_ptr + cu_start + blk, logits_start + blk, mask=lmask)
        prefill_len = tl.load(prefill_len_ptr + req_state_idx)
        if seq_len > prefill_len:
            first_logit_seq_pos = seq_len - num_logits
            if NUM_NEW_SAMPLED_TOKENS > 0 and first_logit_seq_pos >= prefill_len:
                last_token_id = tl.load(last_sampled_tokens_ptr + req_state_idx)
                tl.store(input_ids_ptr + logits_start, last_token_id)
            if num_draft_tokens > 0:
                dmask = blk < num_draft_tokens
                draft = tl.load(
                    draft_tokens_ptr + req_state_idx * draft_tokens_stride + blk,
                    mask=dmask,
                )
                tl.store(
                    input_ids_ptr + end - num_draft_tokens + blk, draft, mask=dmask
                )
    elif pid < n_req + n_bt:
        # ---- gather_block_tables: one program per (group, row) ----
        idx = pid - n_req
        group_id = idx // num_rows
        batch_idx = idx % num_rows
        stride = tl.load(block_table_strides + group_id)
        dst_bt = _load_ptr(dst_block_table_ptrs + group_id, tl.int32)
        dst_row_ptr = dst_bt + batch_idx * stride
        if batch_idx >= num_reqs:
            for i in tl.range(0, stride, BLOCK_SIZE):
                offs = i + tl.arange(0, BLOCK_SIZE)
                tl.store(dst_row_ptr + offs, 0, mask=offs < stride)
        else:
            req_idx = tl.load(stage_ptr + batch_idx)
            num_blocks = tl.load(
                num_blocks_ptr + group_id * num_blocks_stride + req_idx
            )
            src_bt = _load_ptr(src_block_table_ptrs + group_id, tl.int32)
            src_row_ptr = src_bt + req_idx * stride
            num_null = 0
            if MASK_SLIDING_WINDOW:
                reach = tl.load(sliding_window_reach_ptr + group_id)
                first_pos = tl.load(num_computed_tokens_ptr + req_idx)
                block_size = tl.load(block_sizes_ptr + group_id)
                num_null = tl.where(
                    reach > 0, tl.maximum(first_pos - reach, 0) // block_size, 0
                )
            _gather_row(src_row_ptr, dst_row_ptr, num_blocks, num_null, BLOCK_SIZE)
    elif pid < n_req + n_bt + n_slot:
        # ---- compute_slot_mappings: one program per (group, request) ----
        idx = pid - n_req - n_bt
        group_id = idx // num_reqs
        batch_idx = idx % num_reqs
        slot_mapping_ptr = slot_mappings_ptr + group_id * slot_mappings_stride
        block_table_ptr = _load_ptr(src_block_table_ptrs + group_id, tl.int32)
        block_table_stride = tl.load(block_table_strides + group_id)
        kv_block_size = tl.load(block_sizes_ptr + group_id)
        mapping_enabled = tl.load(slot_mapping_enabled_ptr + group_id)
        req_state_idx = tl.load(stage_ptr + batch_idx)
        is_real_req = req_state_idx >= 0
        start_idx = tl.load(stage_ptr + num_reqs + n_req + batch_idx)
        end_idx = tl.load(stage_ptr + num_reqs + n_req + batch_idx + 1)
        num_computed = tl.load(
            num_computed_tokens_ptr + req_state_idx, mask=is_real_req, other=0
        )
        for i in range(start_idx, end_idx, BLOCK_SIZE):
            offset = i + tl.arange(0, BLOCK_SIZE)
            positions = num_computed + (offset - start_idx)
            local_positions = positions
            block_indices = tl.where(
                mapping_enabled, local_positions // kv_block_size, 0
            )
            block_offsets = local_positions % kv_block_size
            block_numbers = tl.load(
                block_table_ptr + req_state_idx * block_table_stride + block_indices,
                mask=is_real_req & (offset < end_idx),
                other=0,
            )
            slot_ids = block_numbers * kv_block_size + block_offsets
            slot_ids = tl.where(mapping_enabled & is_real_req, slot_ids, PAD_ID)
            tl.store(slot_mapping_ptr + offset, slot_ids, mask=offset < end_idx)
    elif pid < n_req + n_bt + n_slot + NUM_GROUPS * num_tail:
        # ---- the slot mappings' tail past the batch's tokens: PAD ----
        idx = pid - n_req - n_bt - n_slot
        group_id = idx // num_tail
        chunk = idx % num_tail
        slot_mapping_ptr = slot_mappings_ptr + group_id * slot_mappings_stride
        qsl_base = stage_ptr + num_reqs + n_req
        actual = tl.load(qsl_base + num_reqs)
        first = actual + chunk * TAIL_CHUNK
        for i in tl.range(0, TAIL_CHUNK, BLOCK_SIZE):
            offs = first + i + tl.arange(0, BLOCK_SIZE)
            tl.store(slot_mapping_ptr + offs, PAD_ID, mask=offs < max_num_tokens)
    else:
        # ---- the engram lookback window of row `b`: the DEPTH tokens before
        # the request's chunk; rows past the batch are -1 ----
        b = pid - (n_req + n_bt + n_slot + NUM_GROUPS * num_tail)
        in_batch = b < num_reqs
        req_state_idx = tl.load(stage_ptr + b, mask=in_batch, other=0)
        qsl_base = stage_ptr + num_reqs + n_req
        begin = tl.load(qsl_base + b, mask=in_batch, other=0)
        end = tl.load(qsl_base + b + 1, mask=in_batch, other=0)
        in_batch = in_batch & (end > begin)
        num_computed = tl.load(
            num_computed_tokens_ptr + req_state_idx, mask=in_batch, other=0
        )
        offs = tl.arange(0, BLOCK_DEPTH)
        pos = num_computed - 1 - offs
        valid = in_batch & (offs < DEPTH) & (pos >= 0)
        ids = tl.load(
            all_token_ids_ptr + req_state_idx.to(tl.int64) * all_token_ids_stride + pos,
            mask=valid,
            other=-1,
        )
        tl.store(lookback_ptr + b * DEPTH + offs, ids, mask=offs < DEPTH)


def launch_step_meta(
    stage: torch.Tensor,
    num_reqs: int,
    num_logits: int,
    num_tokens: int,
    num_tokens_padded: int,
    num_reqs_padded: int,
    req_states: "RequestState",
    block_tables: "BlockTables",
    input_buffers: "InputBuffers",
    num_new_sampled_tokens: int,
    set_padding: bool,
    lookback: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Run `_step_meta_kernel` on a staged batch. `stage` holds the batch's
    int32 idx_mapping [num_reqs], cu_num_logits [num_reqs + 1] and the padded
    query_start_loc [max_num_reqs + 1], back to back. Returns idx_mapping,
    cu_num_logits, logits_indices, expanded_idx_mapping and expanded_local_pos
    and fills the runner's input buffers, block tables and slot mappings, and
    `lookback` ([rows, depth], the engram windows) if given."""
    device = input_buffers.positions.device
    max_num_reqs = input_buffers.max_num_reqs
    idx_mapping = torch.empty(num_reqs, dtype=torch.int64, device=device)
    cu_num_logits = torch.empty(num_reqs + 1, dtype=torch.int32, device=device)
    logits_indices = torch.empty(num_logits, dtype=torch.int64, device=device)
    expanded_idx_mapping = torch.empty(num_logits, dtype=torch.int64, device=device)
    expanded_local_pos = torch.empty(num_logits, dtype=torch.int32, device=device)

    groups = block_tables.num_kv_cache_groups
    slot_mappings = block_tables.slot_mappings
    max_num_tokens = slot_mappings.shape[1]
    # Rows left by a larger batch in the shared block table buffers are cleared:
    # the dirty-row count of `BlockTables.gather_block_tables`, kept the same.
    num_rows = max(num_reqs_padded, block_tables._num_dirty_rows)
    block_tables._num_dirty_rows = num_reqs
    mask_sliding_window = block_tables.has_sliding_window_groups
    num_tail = triton.cdiv(max(max_num_tokens - num_tokens, 0), TAIL_CHUNK)
    num_lookback = 0 if lookback is None else lookback.shape[0]
    num_programs = (
        (num_reqs + 1)
        + groups * num_rows
        + groups * num_reqs
        + groups * num_tail
        + num_lookback
    )
    all_token_ids = req_states.all_token_ids.gpu if lookback is not None else stage
    depth = 1 if lookback is None else lookback.shape[1]
    draft_tokens = req_states.draft_tokens
    num_computed = req_states.num_computed_tokens.gpu
    _step_meta_kernel[(num_programs,)](
        stage,
        num_reqs,
        max_num_reqs + 1,
        num_computed,
        req_states.last_sampled_tokens,
        req_states.prefill_len.gpu,
        draft_tokens,
        draft_tokens.stride(0),
        idx_mapping,
        cu_num_logits,
        input_buffers.query_start_loc,
        input_buffers.positions,
        input_buffers.seq_lens,
        max_num_reqs,
        input_buffers.input_ids,
        logits_indices,
        expanded_idx_mapping,
        expanded_local_pos,
        input_buffers.is_padding,
        num_tokens,
        num_tokens_padded,
        block_tables.block_table_ptrs,
        block_tables.input_block_table_ptrs,
        block_tables.block_table_strides,
        block_tables.num_blocks.gpu,
        block_tables.num_blocks.gpu.stride(0),
        block_tables.sliding_window_reach,
        block_tables.block_sizes_tensor,
        block_tables.slot_mapping_enabled,
        slot_mappings,
        slot_mappings.stride(0),
        num_rows,
        max_num_tokens,
        num_tail,
        stage if lookback is None else lookback,
        all_token_ids,
        all_token_ids.stride(0) if lookback is not None else 0,
        NUM_GROUPS=groups,
        TAIL_CHUNK=TAIL_CHUNK,
        NUM_NEW_SAMPLED_TOKENS=num_new_sampled_tokens,
        MASK_SLIDING_WINDOW=mask_sliding_window,
        SET_PADDING=set_padding,
        PAD_ID=PAD_SLOT_ID,
        BLOCK_SIZE=BLOCK,
        LOGITS_BLOCK=triton.next_power_of_2(
            max(draft_tokens.shape[-1] + num_new_sampled_tokens, 1)
        ),
        DEPTH=depth,
        BLOCK_DEPTH=triton.next_power_of_2(depth),
        num_warps=4,
    )
    return (
        idx_mapping,
        cu_num_logits,
        logits_indices,
        expanded_idx_mapping,
        expanded_local_pos,
    )


class StagingRing:
    """Pinned host slots that `_step_meta_kernel` reads in place over UVA.

    The kernel reads its slot when it runs, not when it is launched, so a slot
    is rewritten only after the last kernel that read it has run: `write`
    waits for the event `mark_read` recorded after that launch. Serving never
    waits (the engine is at most a step or two ahead of the GPU); a caller that
    queues more than `depth` steps without synchronizing (the warm-up decode
    steps) waits instead of changing the inputs of a step still queued. The
    kernel's other UVA-backed inputs (`num_blocks`, `prefill_len`) are the
    runner's own, under the same contract as for its kernels.
    """

    def __init__(self, size: int, depth: int = 4) -> None:
        self.size = size
        self._bufs = [UvaBuffer(size, torch.int32) for _ in range(depth)]
        self._events: list[torch.cuda.Event | None] = [None] * depth
        self._curr = 0

    def write(self, chunks: Sequence[np.ndarray], n: int) -> torch.Tensor:
        """Concatenate `chunks` (`n` values) into the next slot; its UVA view."""
        assert n <= self.size
        self._curr = (self._curr + 1) % len(self._bufs)
        event = self._events[self._curr]
        if event is not None:
            event.synchronize()
        buf = self._bufs[self._curr]
        np.concatenate(chunks, out=buf.np[:n], casting="unsafe")
        return buf.uva(n)

    def mark_read(self) -> None:
        """Record, on the current stream, that the kernel reading the slot
        `write` returned last has been launched."""
        event = self._events[self._curr]
        if event is None:
            event = self._events[self._curr] = torch.cuda.Event()
        event.record()


class FusedDecodeInputs:
    """`GPUModelRunner.prepare_inputs` and `prepare_attn` of a steady-state
    decode batch in one launch (see the module docstring)."""

    def __init__(self, max_num_reqs: int) -> None:
        self._staging = StagingRing(3 * max_num_reqs + 2)

    @staticmethod
    def supports(
        runner: "GPUModelRunner",
        scheduler_output: "SchedulerOutput",
        batch_req_state: "BatchReqState",
    ) -> bool:
        return (
            not batch_req_state.has_prefill
            and is_uva_available()
            and runner.pcp_manager is None
            and runner.dcp_size == 1
            and runner.lora_config is None
            and runner.block_tables.cp_size == 1
            and runner.block_tables.num_kv_cache_groups > 0
            and runner.adaptive_verification is None
            and runner.fast_prefill is None
            and runner.model_config.rswa_window is None
            and runner.model_state.num_new_sampled_tokens_per_step in (0, 1)
            and not scheduler_output.mamba_prefill_checkpoints
        )

    def prepare(
        self,
        runner: "GPUModelRunner",
        scheduler_output: "SchedulerOutput",
        batch_req_state: "BatchReqState",
        batch_desc: "BatchExecutionDescriptor",
        lookback: torch.Tensor | None = None,
    ) -> tuple["InputBatch", tuple[torch.Tensor, ...], torch.Tensor] | None:
        """The (input batch, block tables, slot mappings) that `prepare_inputs`
        and `prepare_attn` build, or None to let them run. `lookback` is the
        engram lookback buffer to fill in the same launch."""
        from vllm import envs
        from vllm.v1.worker.gpu.input_batch import InputBatch

        if not self.supports(runner, scheduler_output, batch_req_state):
            return None
        num_tokens = batch_req_state.num_tokens
        num_tokens_after_padding = max(num_tokens, batch_desc.num_tokens)
        req_ids = batch_req_state.req_ids
        num_scheduled_tokens_np = batch_req_state.num_scheduled_tokens
        idx_mapping_np = batch_req_state.idx_mapping_np
        num_reqs = len(req_ids)
        num_bonus_tokens = runner.model_state.num_new_sampled_tokens_per_step

        draft_tokens = scheduler_output.scheduled_spec_decode_tokens
        num_draft_tokens_per_req = None
        if not draft_tokens and num_bonus_tokens == 1:
            total_num_draft_tokens = 0
            total_num_logits = num_reqs
            cu_num_logits_np = np.arange(num_reqs + 1, dtype=np.int32)
        else:
            num_draft_tokens_per_req = batch_req_state.num_draft_tokens_np
            if num_draft_tokens_per_req is None:
                num_draft_tokens_per_req = np.zeros(num_reqs, dtype=np.int32)
            total_num_draft_tokens = int(num_draft_tokens_per_req.sum())
            total_num_logits = num_reqs * num_bonus_tokens + total_num_draft_tokens
            num_logits = num_draft_tokens_per_req + num_bonus_tokens
            assert (num_scheduled_tokens_np >= num_logits).all()
            cu_num_logits_np = np.empty(num_reqs + 1, dtype=np.int32)
            cu_num_logits_np[0] = 0
            np.cumsum(num_logits, out=cu_num_logits_np[1:])

        max_num_reqs = runner.max_num_reqs
        num_reqs_padded = batch_desc.num_reqs or num_reqs
        query_start_loc_np = np.empty(max_num_reqs + 1, dtype=np.int32)
        query_start_loc_np[0] = 0
        np.cumsum(num_scheduled_tokens_np, out=query_start_loc_np[1 : num_reqs + 1])
        query_start_loc_np[num_reqs + 1 :] = num_tokens

        stage = self._staging.write(
            [idx_mapping_np, cu_num_logits_np, query_start_loc_np],
            num_reqs + (num_reqs + 1) + (max_num_reqs + 1),
        )
        input_buffers = runner.input_buffers
        (
            idx_mapping,
            cu_num_logits,
            logits_indices,
            expanded_idx_mapping,
            expanded_local_pos,
        ) = launch_step_meta(
            stage,
            num_reqs,
            total_num_logits,
            num_tokens,
            num_tokens_after_padding,
            num_reqs_padded,
            runner.req_states,
            runner.block_tables,
            input_buffers,
            num_bonus_tokens,
            envs.VLLM_MOE_SKIP_PADDING,
            lookback,
        )
        self._staging.mark_read()

        num_computed_tokens_np = runner.req_states.num_computed_tokens_np[
            idx_mapping_np
        ]
        seq_lens_cpu_upper_bound_np = np.zeros(num_reqs_padded, dtype=np.int32)
        np.add(
            num_computed_tokens_np,
            num_scheduled_tokens_np,
            out=seq_lens_cpu_upper_bound_np[:num_reqs],
        )
        input_batch = InputBatch(
            req_ids=req_ids,
            num_reqs=num_reqs,
            num_reqs_after_padding=num_reqs_padded,
            idx_mapping=idx_mapping,
            idx_mapping_np=idx_mapping_np,
            expanded_idx_mapping=expanded_idx_mapping,
            expanded_local_pos=expanded_local_pos,
            num_scheduled_tokens=num_scheduled_tokens_np,
            num_tokens=num_tokens,
            num_tokens_after_padding=num_tokens_after_padding,
            num_draft_tokens=total_num_draft_tokens,
            num_draft_tokens_per_req=num_draft_tokens_per_req,
            num_admitted_draft_tokens=None,
            query_start_loc=input_buffers.query_start_loc[: num_reqs_padded + 1],
            query_start_loc_np=query_start_loc_np[: num_reqs_padded + 1],
            seq_lens=input_buffers.seq_lens[:num_reqs_padded],
            seq_lens_cpu_upper_bound=torch.from_numpy(seq_lens_cpu_upper_bound_np),
            dcp_local_seq_lens=None,
            num_computed_tokens_np=num_computed_tokens_np,
            prefill_len_np=batch_req_state.prefill_len_np,
            num_computed_prefill_tokens_np=batch_req_state.num_computed_prefill_tokens_np,
            is_prefilling_np=batch_req_state.is_prefilling_np,
            has_prefill=batch_req_state.has_prefill,
            prefill_runs_as_decode_np=batch_req_state.prefill_runs_as_decode_np,
            decode_graph_eligible=batch_req_state.decode_graph_eligible,
            max_seq_len_np=batch_req_state.max_seq_len_np,
            input_ids=input_buffers.input_ids[:num_tokens_after_padding],
            positions=input_buffers.positions[:num_tokens_after_padding],
            is_padding=input_buffers.is_padding[:num_tokens_after_padding],
            logits_indices=logits_indices,
            cu_num_logits=cu_num_logits,
            cu_num_logits_np=cu_num_logits_np,
            has_structured_output_reqs=scheduler_output.has_structured_output_requests,
            prompt_lens=None,
            fast_prefill=None,
            max_query_len=None,
        )
        block_tables = tuple(
            bt[:num_reqs_padded] for bt in runner.block_tables.input_block_tables
        )
        slot_mappings = runner.block_tables.slot_mappings[:, :num_tokens_after_padding]
        return input_batch, block_tables, slot_mappings
