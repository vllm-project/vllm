# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Kimi K3 fused KDA step prep (`vllm/models/kimi_k3/nvidia/step_prep.py`): one
launch writes exactly what the runner's and the hybrid model state's separate
launches write on a steady spec-decode step (expand_idx_mapping,
prepare_pos_seq_lens, combine_sampled_and_draft_tokens, the block-table gather,
the slot mappings, the Mamba align preprocess, the accepted-count gather, the
aligned state indices and the KDA builders' graph staging)."""

from types import SimpleNamespace

import pytest
import torch

from vllm.platforms import current_platform

if not current_platform.is_cuda():
    pytest.skip("requires CUDA", allow_module_level=True)

from vllm.models.kimi_k3.nvidia.kda_metadata import stage_spec_decode_metadata
from vllm.models.kimi_k3.nvidia.step_prep import KdaStepPrep, StepInputs
from vllm.triton_utils import triton
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.input_batch import (
    combine_sampled_and_draft_tokens,
    expand_idx_mapping,
    prepare_pos_seq_lens,
)
from vllm.v1.worker.mamba_utils import (
    get_aligned_state_indices_multi_group_kernel,
    preprocess_mamba_align_fused_kernel,
)

MAX_REQS = 8
MAX_TOKENS = 64
NUM_SPEC = 2  # drafts per request; query length 3
SLOTS = NUM_SPEC + 1
ATTN_BLOCK, MAMBA_BLOCK = 16, 64
MAMBA_GROUP = 1


def _setup(device, num_reqs: int, num_rows: int):
    gen = torch.Generator().manual_seed(0)
    bt = BlockTables(
        block_sizes=[ATTN_BLOCK, MAMBA_BLOCK],
        max_num_reqs=MAX_REQS,
        max_num_batched_tokens=MAX_TOKENS,
        max_num_blocks_per_group=[32, 32],
        device=device,
    )
    slots = torch.randperm(MAX_REQS, generator=gen)[:num_reqs].tolist()
    num_computed = torch.zeros(MAX_REQS, dtype=torch.int32)
    # The second request's step crosses a Mamba block boundary (191 -> 194).
    computed_per_row = [100, 191, 250]
    for i, slot in enumerate(slots):
        computed = computed_per_row[i]
        num_computed[slot] = computed
        seq_len = computed + NUM_SPEC + 1
        num_attn = triton.cdiv(seq_len, ATTN_BLOCK)
        num_mamba = triton.cdiv(seq_len, MAMBA_BLOCK) + 2
        blocks = (
            torch.randint(1, 1000, (num_attn,), generator=gen).tolist(),
            torch.randint(1, 1000, (num_mamba,), generator=gen).tolist(),
        )
        bt.append_block_ids(slot, blocks, overwrite=True)
    bt.apply_staged_writes()

    query_len = NUM_SPEC + 1
    num_tokens = num_reqs * query_len
    qsl = torch.full((MAX_REQS + 1,), num_tokens, dtype=torch.int32)
    qsl[: num_reqs + 1] = torch.arange(num_reqs + 1, dtype=torch.int32) * query_len
    state = SimpleNamespace(
        idx_mapping=torch.tensor(slots, dtype=torch.int64, device=device),
        query_start_loc=qsl[: num_rows + 1].to(device),
        cu_num_logits=(
            torch.arange(num_reqs + 1, dtype=torch.int32) * query_len
        ).to(device),
        num_computed=num_computed.to(device),
        prefill_len=torch.full((MAX_REQS,), 50, dtype=torch.int32, device=device),
        last_sampled=torch.randint(
            0, 30000, (MAX_REQS, 1), generator=gen, dtype=torch.int64
        ).to(device),
        draft_tokens=torch.randint(
            0, 30000, (MAX_REQS, NUM_SPEC), generator=gen, dtype=torch.int64
        ).to(device),
        state_idx=torch.tensor(
            [((int(c) - 1) // MAMBA_BLOCK) for c in num_computed], dtype=torch.int32
        ).to(device),
        num_accepted=torch.randint(1, NUM_SPEC + 2, (MAX_REQS,), generator=gen)
        .to(torch.int32)
        .to(device),
        num_reqs=num_reqs,
        num_rows=num_rows,
        num_tokens=num_tokens,
        num_tokens_padded=num_rows * query_len,
    )
    return bt, state


def _buffers(device):
    return SimpleNamespace(
        input_ids=torch.zeros(MAX_TOKENS, dtype=torch.int32, device=device),
        positions=torch.zeros(MAX_TOKENS, dtype=torch.int64, device=device),
        seq_lens=torch.zeros(MAX_REQS, dtype=torch.int32, device=device),
        src_col=torch.full((MAX_REQS,), -1, dtype=torch.int32, device=device),
        src_off=torch.zeros(MAX_REQS, dtype=torch.int32, device=device),
        aligned=torch.zeros(1, MAX_REQS, SLOTS, dtype=torch.int32, device=device),
        staged_state=torch.zeros(MAX_REQS, SLOTS, dtype=torch.int32, device=device),
        staged_qsl=torch.zeros(MAX_REQS + 1, dtype=torch.int32, device=device),
        staged_accepted=torch.zeros(MAX_REQS, dtype=torch.int32, device=device),
    )


def _stock(bt, s, buf, state_idx, num_accepted):
    """The runner's and the model state's separate launches."""
    total = s.num_tokens
    expanded_idx, expanded_pos = expand_idx_mapping(
        s.idx_mapping, total, s.cu_num_logits, NUM_SPEC + 1
    )
    prepare_pos_seq_lens(
        s.idx_mapping, s.query_start_loc, s.num_computed, buf.positions, buf.seq_lens
    )
    logits_indices = combine_sampled_and_draft_tokens(
        buf.input_ids,
        s.idx_mapping,
        s.last_sampled,
        s.query_start_loc,
        buf.seq_lens[: s.num_rows],
        s.prefill_len,
        s.draft_tokens,
        s.cu_num_logits,
        total,
        1,
    )
    tables = bt.gather_block_tables(s.idx_mapping, s.num_rows)
    slot_mappings = bt.compute_slot_mappings(
        s.idx_mapping, s.query_start_loc, buf.positions, s.num_tokens_padded
    )
    preprocess_mamba_align_fused_kernel[(1,)](
        s.idx_mapping,
        state_idx,
        s.num_computed,
        s.query_start_loc,
        num_accepted,
        buf.src_col,
        buf.src_off,
        s.num_reqs,
        BLOCK_SIZE=256,
        MAMBA_BLOCK_SIZE=MAMBA_BLOCK,
    )
    accepted = num_accepted.new_ones(s.num_rows)
    accepted[: s.num_reqs] = num_accepted[s.idx_mapping]
    ptrs = torch.tensor(
        [bt.input_block_tables[MAMBA_GROUP].data_ptr()],
        dtype=torch.int64,
        device=accepted.device,
    )
    stride = bt.input_block_tables[MAMBA_GROUP].stride(0)
    get_aligned_state_indices_multi_group_kernel[(1,)](
        ptrs,
        buf.seq_lens,
        buf.aligned,
        stride,
        buf.seq_lens.stride(0),
        buf.aligned.stride(0),
        buf.aligned.stride(1),
        buf.aligned.stride(2),
        s.num_rows,
        CACHE_BLOCK_SIZE=MAMBA_BLOCK,
        NUM_GROUPS=1,
        BLOCK_GROUPS=1,
        NUM_STATE_SLOTS=SLOTS,
        BLOCK_STATE_SLOTS=triton.next_power_of_2(SLOTS),
        BLOCK_ROWS=32,
    )
    stage_spec_decode_metadata(
        state_indices=buf.aligned[0, : s.num_reqs],
        query_start_loc=s.query_start_loc[: s.num_reqs + 1],
        num_accepted_tokens=accepted[: s.num_reqs],
        staged_state_indices=buf.staged_state[: s.num_rows],
        staged_query_start_loc=buf.staged_qsl[: s.num_rows + 1],
        staged_num_accepted_tokens=buf.staged_accepted[: s.num_rows],
        num_spec_decodes=s.num_reqs,
    )
    return dict(
        expanded_idx=expanded_idx,
        expanded_pos=expanded_pos,
        logits_indices=logits_indices,
        tables=[t.clone() for t in tables],
        slot_mappings=slot_mappings.clone(),
        accepted=accepted,
    )


def _fused(bt, s, buf, state_idx, num_accepted):
    ptrs = torch.tensor(
        [bt.input_block_tables[MAMBA_GROUP].data_ptr()],
        dtype=torch.int64,
        device=state_idx.device,
    )
    ctx = SimpleNamespace(
        aligned_state_indices=buf.aligned,
        aligned_index_block_table_ptrs=ptrs,
        block_table_stride_req=bt.input_block_tables[MAMBA_GROUP].stride(0),
        block_size=MAMBA_BLOCK,
        num_groups=1,
    )
    builder = SimpleNamespace(
        spec_state_indices_tensor=buf.staged_state,
        spec_query_start_loc=buf.staged_qsl,
        num_accepted_tokens=buf.staged_accepted,
    )
    prep = KdaStepPrep(ctx, [(0, builder)], MAMBA_BLOCK, state_idx.device)
    total = s.num_tokens
    expanded_idx = s.idx_mapping.new_empty(total)
    expanded_pos = torch.empty_like(expanded_idx, dtype=torch.int32)
    logits_indices = torch.empty_like(expanded_idx)
    input_batch = SimpleNamespace(
        idx_mapping=s.idx_mapping,
        query_start_loc=s.query_start_loc,
        num_reqs=s.num_reqs,
    )
    inputs = StepInputs(
        block_tables=bt,
        dcp_local_seq_lens=None,
        cu_num_logits=s.cu_num_logits,
        expanded_idx_mapping=expanded_idx,
        expanded_local_pos=expanded_pos,
        logits_indices=logits_indices,
        input_ids=buf.input_ids,
        positions=buf.positions,
        seq_lens=buf.seq_lens,
        last_sampled_tokens=s.last_sampled,
        num_blocks=torch.from_numpy(bt.num_blocks.np.copy()).to(state_idx.device),
        prefill_len=s.prefill_len,
        draft_tokens=s.draft_tokens,
        num_new_sampled=1,
        max_expand_len=NUM_SPEC + 1,
        num_tokens_padded=s.num_tokens_padded,
    )
    accepted, _ = prep.run(
        input_batch,
        s.num_rows,
        s.num_computed,
        state_idx,
        num_accepted,
        buf.src_col,
        buf.src_off,
        inputs,
    )
    tables = [t[: s.num_rows] for t in bt.input_block_tables]
    return dict(
        expanded_idx=expanded_idx,
        expanded_pos=expanded_pos,
        logits_indices=logits_indices,
        tables=[t.clone() for t in tables],
        slot_mappings=bt.slot_mappings[:, : s.num_tokens_padded].clone(),
        accepted=accepted.clone(),
    )


@pytest.mark.parametrize("num_reqs, num_rows", [(3, 3), (3, 4), (1, 2)])
def test_fused_step_prep_matches_the_separate_launches(num_reqs, num_rows):
    device = torch.device("cuda")
    bt, s = _setup(device, num_reqs, num_rows)
    stock_buf, fused_buf = _buffers(device), _buffers(device)

    stock_state_idx, stock_accepted = s.state_idx.clone(), s.num_accepted.clone()
    stock = _stock(bt, s, stock_buf, stock_state_idx, stock_accepted)
    # Reset the runner-owned outputs the fused launch writes in place.
    for table in bt.input_block_tables:
        table.fill_(-7)
    bt.slot_mappings.fill_(-7)
    fused_state_idx, fused_accepted = s.state_idx.clone(), s.num_accepted.clone()
    fused = _fused(bt, s, fused_buf, fused_state_idx, fused_accepted)
    torch.accelerator.synchronize()

    n = s.num_tokens
    for key in ("expanded_idx", "expanded_pos", "logits_indices", "slot_mappings"):
        torch.testing.assert_close(fused[key], stock[key], rtol=0, atol=0)
    torch.testing.assert_close(fused["accepted"], stock["accepted"], rtol=0, atol=0)
    for buf_key in ("input_ids", "positions"):
        torch.testing.assert_close(
            getattr(fused_buf, buf_key)[:n], getattr(stock_buf, buf_key)[:n]
        )
    torch.testing.assert_close(fused_buf.seq_lens, stock_buf.seq_lens)
    # Mamba align preprocess: running state block, pre-copy source, reset count.
    torch.testing.assert_close(fused_state_idx, stock_state_idx)
    torch.testing.assert_close(fused_accepted, stock_accepted)
    idx = s.idx_mapping
    torch.testing.assert_close(fused_buf.src_col[idx], stock_buf.src_col[idx])
    torch.testing.assert_close(fused_buf.src_off[idx], stock_buf.src_off[idx])
    # Aligned state indices and the KDA builders' graph buffers.
    torch.testing.assert_close(
        fused_buf.aligned[:, :num_rows], stock_buf.aligned[:, :num_rows]
    )
    torch.testing.assert_close(
        fused_buf.staged_state[:num_rows], stock_buf.staged_state[:num_rows]
    )
    torch.testing.assert_close(
        fused_buf.staged_qsl[: num_rows + 1], stock_buf.staged_qsl[: num_rows + 1]
    )
    torch.testing.assert_close(
        fused_buf.staged_accepted[:num_rows], stock_buf.staged_accepted[:num_rows]
    )
    # Gathered block tables: every real row's blocks, padded rows zeroed.
    num_blocks = bt.num_blocks.np
    slots = idx.tolist()
    for g, (f, st) in enumerate(zip(fused["tables"], stock["tables"])):
        for row in range(num_rows):
            if row < num_reqs:
                count = int(num_blocks[g, slots[row]])
                torch.testing.assert_close(f[row, :count], st[row, :count])
            else:
                assert not f[row].any() and not st[row].any()
