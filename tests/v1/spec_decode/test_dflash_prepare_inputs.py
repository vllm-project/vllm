# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from vllm.config import VllmConfig
from vllm.platforms import current_platform
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
    DFlashSpeculator,
    _concat_columns,
    _prepare_dflash_inputs_kernel,
    drop_old_draft_context,
)

pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="requires a CUDA or XPU device",
)


def _run_prepare(
    *,
    target_positions: list[int],
    block_table_values: list[int],
    cp_rank: int = 0,
    cp_size: int = 1,
    cp_interleave: int = 1,
    draft_dcp_size: int | None = None,
    num_scheduled_tokens: int = 4,
    attn_groups: list | None = None,
    draft_temperature: float | None = None,
    draft_context_window: int | None = None,
):
    device = torch.device(current_platform.device_type)
    max_num_reqs = 4
    max_num_tokens = 16
    num_speculative_steps = 3
    if draft_dcp_size is None:
        draft_dcp_size = cp_size

    input_buffers = SimpleNamespace(
        input_ids=torch.full((max_num_tokens,), -1, dtype=torch.int32, device=device),
        positions=torch.full((max_num_tokens,), -1, dtype=torch.int64, device=device),
        is_padding=torch.zeros(max_num_tokens, dtype=torch.bool, device=device),
        query_start_loc=torch.full(
            (max_num_reqs + 1,), -1, dtype=torch.int32, device=device
        ),
        seq_lens=torch.full((max_num_reqs,), -1, dtype=torch.int32, device=device),
    )
    input_batch = SimpleNamespace(
        num_reqs=1,
        num_tokens=4,
        num_scheduled_tokens=np.array([num_scheduled_tokens], dtype=np.int32),
        seq_lens_cpu_upper_bound=torch.tensor([target_positions[-1] + 1]),
        positions=torch.tensor(target_positions, dtype=torch.int64, device=device),
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32, device=device),
        idx_mapping=torch.tensor([2], dtype=torch.int32, device=device),
    )
    query_slot_mapping = torch.full(
        (max_num_tokens,), -2, dtype=torch.int64, device=device
    )
    context_positions = torch.full(
        (max_num_tokens,), -1, dtype=torch.int64, device=device
    )
    context_slot_mapping = torch.full(
        (max_num_tokens,), -2, dtype=torch.int64, device=device
    )
    sample_indices = torch.full(
        (max_num_reqs * num_speculative_steps,),
        -1,
        dtype=torch.int64,
        device=device,
    )
    sample_pos = torch.full_like(sample_indices, -1)
    sample_idx_mapping = torch.full(
        sample_indices.shape, -1, dtype=torch.int32, device=device
    )
    temperature = torch.zeros(max_num_reqs, dtype=torch.float32, device=device)
    seeds = torch.zeros(max_num_reqs, dtype=torch.int64, device=device)
    input_temperature = torch.tensor(
        [0.0, 0.0, 1.0 if draft_temperature is None else draft_temperature, 0.0],
        dtype=torch.float32,
        device=device,
    )
    input_seeds = torch.tensor([0, 0, 17, 0], dtype=torch.int64, device=device)
    last_sampled = torch.tensor([0, 0, 99, 0], dtype=torch.int64, device=device)
    next_prefill_tokens = torch.zeros_like(last_sampled)
    block_table = torch.tensor([block_table_values], dtype=torch.int32, device=device)

    class InputsPrepared(Exception):
        pass

    draft = SimpleNamespace(
        vllm_config=VllmConfig(),
        input_buffers=input_buffers,
        context_positions=context_positions,
        _context_slot_mappings=context_slot_mapping.unsqueeze(0),
        sample_indices=sample_indices,
        sample_pos=sample_pos,
        sample_idx_mapping=sample_idx_mapping,
        temperature=temperature,
        seeds=seeds,
        hidden_states=torch.zeros(4, 1, device=device),
        prepare_context_anchor=lambda *args: None,
        model_state=SimpleNamespace(prepare_draft_inputs=lambda shared, groups: False),
        query_cudagraph_manager=None,
        dp_size=1,
        dp_rank=0,
        pcp_manager=None,
        draft_kv_cache_group_id=0,
        draft_kv_cache_group_ids=[0],
        _layer_group_idx=None,
        attn_groups=[attn_groups or [SimpleNamespace(kernel_block_stride=0)]],
        block_tables=SimpleNamespace(
            slot_mappings=query_slot_mapping.unsqueeze(0),
            input_block_tables=[block_table],
            block_sizes=[4],
            cp_rank=cp_rank,
            cp_size=cp_size,
            cp_interleave=cp_interleave,
        ),
        dcp_size=draft_dcp_size,
        draft_context_window=draft_context_window,
        _context_window_span=4 * draft_dcp_size,
        parallel_drafting_token_id=123,
        num_query_per_req=num_speculative_steps,
        num_speculative_steps=num_speculative_steps,
        max_num_reqs=max_num_reqs,
        max_num_tokens=max_num_tokens,
        max_model_len=128,
        sample_from_anchor=True,
        context_kv_only=False,
    )
    with (
        patch(
            "vllm.v1.worker.gpu.spec_decode.dflash.speculator.dispatch_cg_and_sync_dp",
            side_effect=InputsPrepared,
        ),
        pytest.raises(InputsPrepared),
    ):
        DFlashSpeculator.propose(
            draft,
            input_batch,
            {},
            {},
            draft.hidden_states,
            None,
            torch.tensor([1], dtype=torch.int32, device=device),
            torch.tensor([2], dtype=torch.int32, device=device),
            last_sampled,
            next_prefill_tokens,
            input_temperature,
            input_seeds,
        )
    torch.accelerator.synchronize()
    return SimpleNamespace(
        input_buffers=input_buffers,
        query_slot_mapping=query_slot_mapping.cpu(),
        context_positions=context_positions.cpu(),
        context_slot_mapping=context_slot_mapping.cpu(),
        sample_indices=sample_indices.cpu(),
        sample_pos=sample_pos.cpu(),
        sample_idx_mapping=sample_idx_mapping.cpu(),
        temperature=temperature.cpu(),
        input_temperature=input_temperature.cpu(),
        seeds=seeds.cpu(),
        block_table=block_table.cpu(),
    )


@pytest.mark.parametrize("draft_temperature", [0.0, 0.5])
def test_prepare_dflash_inputs_copies_resolved_draft_temperature(draft_temperature):
    out = _run_prepare(
        target_positions=[10, 11, 12, 13],
        block_table_values=[0, 0, 7, 8, 9, 10, 11, 12],
        draft_temperature=draft_temperature,
    )

    assert out.temperature[2].item() == draft_temperature
    assert out.input_temperature[2].item() == draft_temperature


@pytest.mark.parametrize("cp_rank,cp_size", [(0, 1), (0, 2), (1, 2)])
def test_prepare_dflash_inputs_excludes_rejected_context_suffix(cp_rank, cp_size):
    # Positions 10/11 use physical block 7. Rejected positions 12/13 would use
    # block 8, but must be PAD context rather than contaminating draft KV.
    out = _run_prepare(
        target_positions=[10, 11, 12, 13],
        block_table_values=[0, 0, 7, 8, 9, 10, 11, 12],
        cp_rank=cp_rank,
        cp_size=cp_size,
        cp_interleave=2,
        draft_dcp_size=1,
    )

    assert out.context_positions[:4].tolist() == [10, 11, 0, 0]
    assert out.context_slot_mapping[:4].tolist() == [30, 31, PAD_SLOT_ID, PAD_SLOT_ID]

    # The replacement query starts immediately after the two valid rows and
    # advances from the last accepted position (11).
    assert out.input_buffers.input_ids[:3].cpu().tolist() == [99, 123, 123]
    assert out.input_buffers.positions[:3].cpu().tolist() == [12, 13, 14]
    assert out.query_slot_mapping[:3].tolist() == [32, 33, 34]
    assert out.sample_indices[:3].tolist() == [0, 1, 2]
    assert out.sample_pos[:3].tolist() == [13, 14, 15]
    assert out.sample_idx_mapping[:3].tolist() == [2, 2, 2]
    assert out.temperature[2].item() == 1.0
    assert out.seeds[2].item() == 17
    assert not out.input_buffers.is_padding[:3].any()
    assert out.input_buffers.is_padding[3:].all()
    assert (out.input_buffers.input_ids[3:] == 0).all()
    assert (out.input_buffers.positions[3:] == 0).all()
    assert (out.query_slot_mapping[3:] == PAD_SLOT_ID).all()


def test_prepare_dflash_inputs_excludes_rejected_context_suffix_with_dcp():
    out = _run_prepare(
        target_positions=[10, 11, 12, 13],
        block_table_values=[0, 7, 8, 9],
        cp_rank=1,
        cp_size=2,
        cp_interleave=2,
    )

    assert out.context_positions[:4].tolist() == [10, 11, 0, 0]
    assert out.context_slot_mapping[:4].tolist() == [28, 29, PAD_SLOT_ID, PAD_SLOT_ID]
    assert out.query_slot_mapping[:3].tolist() == [PAD_SLOT_ID, PAD_SLOT_ID, 30]


def test_prepare_dflash_inputs_slots_step_by_block_stride():
    # Blocks of 4 tokens that start 5 kernel blocks of 2 tokens apart.
    group = SimpleNamespace(kernel_block_stride=5, kernel_block_size=2)
    out = _run_prepare(
        target_positions=[10, 11, 12, 13],
        block_table_values=[0, 0, 7, 8, 9, 10, 11, 12],
        attn_groups=[group],
    )

    assert out.context_slot_mapping[:2].tolist() == [72, 73]
    assert out.query_slot_mapping[:3].tolist() == [80, 81, 82]


def test_prepare_dflash_inputs_never_writes_the_null_block():
    # The valid context uses logical block 0 and the replacement query uses
    # logical block 1. Both map to the null block and must remain unwritable.
    out = _run_prepare(
        target_positions=[2, 3, 4, 5],
        block_table_values=[0, 0, 7, 8, 9, 10, 11, 12],
    )

    assert out.context_slot_mapping[:4].tolist() == [
        PAD_SLOT_ID,
        PAD_SLOT_ID,
        PAD_SLOT_ID,
        PAD_SLOT_ID,
    ]
    assert out.query_slot_mapping[:3].tolist() == [
        PAD_SLOT_ID,
        PAD_SLOT_ID,
        PAD_SLOT_ID,
    ]


def test_prepare_dflash_inputs_never_writes_past_the_context_limit():
    # The block table ends at the 128-token context limit. The last query row
    # is at position 128; a clamped block lookup would give it slot 160, which
    # holds the KV of position 124.
    out = _run_prepare(
        target_positions=[124, 125, 126, 127],
        block_table_values=list(range(9, 41)),
    )

    assert out.query_slot_mapping[:3].tolist() == [162, 163, PAD_SLOT_ID]


def test_prepare_dflash_inputs_compiles_once_for_all_query_lengths():
    def compiled_variants() -> set:
        return {
            key
            for caches in _prepare_dflash_inputs_kernel.device_caches.values()
            for key in caches[0]
        }

    kwargs = dict(target_positions=[10, 11, 12, 13], block_table_values=[0, 7, 8])
    _run_prepare(**kwargs)
    warmed = compiled_variants()
    _run_prepare(**kwargs, num_scheduled_tokens=300)
    assert compiled_variants() == warmed


def test_concat_columns_is_a_view_only_for_adjacent_columns():
    """DSpark aux hidden states staged as column slices of one buffer are
    concatenated without a copy; other inputs match `torch.cat`."""
    buf = torch.arange(40.0).reshape(4, 10)
    parts = [buf[:3, 0:3], buf[:3, 3:6], buf[:3, 6:9]]
    merged = _concat_columns(parts)
    assert merged.data_ptr() == buf.data_ptr()
    assert torch.equal(merged, torch.cat(parts, dim=-1))
    gap = [buf[:, 0:3], buf[:, 4:7]]
    out = _concat_columns(gap)
    assert out.data_ptr() != buf.data_ptr()
    assert torch.equal(out, torch.cat(gap, dim=-1))
    loose = [torch.ones(2, 3), torch.zeros(2, 3)]
    assert torch.equal(_concat_columns(loose), torch.cat(loose, dim=-1))


@pytest.mark.parametrize(
    "cp_rank,cp_size,block_table_values,shifted_entries",
    [(0, 1, [0, 0, 7, 8, 9, 10, 11, 12], [7, 8]), (1, 2, [0, 7, 8, 9], [7])],
)
def test_draft_context_window_applies_after_slot_mappings(
    cp_rank, cp_size, block_table_values, shifted_entries
):
    # Context ends at position 11, so the draft length is 15. A window of 4
    # drops 8 positions: two entries of 4, or one entry of 4 x DCP 2.
    kwargs = dict(
        target_positions=[10, 11, 12, 13],
        block_table_values=block_table_values,
        cp_rank=cp_rank,
        cp_size=cp_size,
        cp_interleave=2,
    )
    full = _run_prepare(**kwargs)
    windowed = _run_prepare(**kwargs, draft_context_window=4)

    assert full.input_buffers.seq_lens[0].item() == 15
    assert windowed.input_buffers.seq_lens[0].item() == 7
    num_shifted = len(shifted_entries)
    assert windowed.block_table[0][:num_shifted].tolist() == shifted_entries
    assert windowed.query_slot_mapping.tolist() == full.query_slot_mapping.tolist()
    assert windowed.context_slot_mapping.tolist() == full.context_slot_mapping.tolist()


def _drop_old_context(
    seq_lens: list[int],
    block_table: list[list[int]],
    *,
    context_window: int,
    window_span: int,
    entry_span: int,
    update_seq_lens: bool = True,
    num_query_per_req: int = 4,
):
    device = torch.device(current_platform.device_type)
    seq_lens_t = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    block_table_t = torch.tensor(block_table, dtype=torch.int32, device=device)
    drop_old_draft_context(
        block_table_t,
        seq_lens_t,
        len(seq_lens),
        num_query_per_req,
        context_window,
        window_span,
        entry_span,
        update_seq_lens=update_seq_lens,
    )
    return seq_lens_t.tolist(), block_table_t.tolist()


def test_draft_context_window_drops_whole_entries():
    # block_size 4 x DCP 2: one entry covers 8 positions. Request 0 has 83
    # context tokens, so 64 are dropped and 19 (>= the window of 16) stay
    # visible. Request 1 fits in the window and the padded row is untouched.
    rows = [list(range(100, 116)), list(range(200, 216)), list(range(300, 316))]
    seq_lens, block_table = _drop_old_context(
        [87, 20, 0], rows, context_window=16, window_span=8, entry_span=8
    )

    assert seq_lens == [23, 20, 0]
    assert block_table[0][:3] == [108, 109, 110]
    assert block_table[1:] == rows[1:]


def test_draft_context_window_shifts_groups_with_different_block_sizes():
    # Groups with block sizes 4 and 8 drop the same 24 positions (a multiple
    # of their lcm), and only the last group rewrites the shared seq_lens.
    seq_lens = [40]
    small, large = [list(range(100, 116))], [list(range(200, 208))]

    seq_lens, small = _drop_old_context(
        seq_lens,
        small,
        context_window=10,
        window_span=8,
        entry_span=4,
        update_seq_lens=False,
    )
    assert seq_lens == [40]
    seq_lens, large = _drop_old_context(
        seq_lens, large, context_window=10, window_span=8, entry_span=8
    )

    assert seq_lens == [16]
    assert small[0][:4] == [106, 107, 108, 109]
    assert large[0][:2] == [203, 204]


def test_draft_context_window_shifts_long_rows_in_place():
    # A one-entry shift across several kernel chunks must not read entries
    # that an earlier lane already overwrote.
    num_entries, entry_span = 4096, 16
    seq_len = num_entries * entry_span
    row = list(range(1, num_entries + 1))
    seq_lens, block_table = _drop_old_context(
        [seq_len],
        [row],
        context_window=seq_len - 4 - entry_span - 4,
        window_span=entry_span,
        entry_span=entry_span,
    )

    assert seq_lens == [seq_len - entry_span]
    assert block_table[0][: num_entries - 1] == row[1:]
