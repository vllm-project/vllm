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
from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
    DFlashSpeculator,
    _concat_columns,
    _prepare_dflash_inputs_kernel,
)
from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache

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
    sample_from_anchor: bool = True,
    scheduled_k: int | None = None,
):
    device = torch.device(current_platform.device_type)
    max_num_reqs = 4
    max_num_tokens = 16
    num_speculative_steps = 3
    offset = int(not sample_from_anchor)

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
    sample_idx_mapping = torch.zeros_like(sample_indices, dtype=torch.int32)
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
        dcp_size=cp_size if draft_dcp_size is None else draft_dcp_size,
        parallel_drafting_token_id=123,
        num_query_per_req=num_speculative_steps + offset,
        decode_query_lens={1 + offset: max_num_reqs, num_speculative_steps + offset: 2},
        enable_adaptive_verification=False,
        num_speculative_steps=num_speculative_steps,
        max_num_reqs=max_num_reqs,
        max_num_tokens=max_num_tokens,
        max_model_len=128,
        sample_from_anchor=sample_from_anchor,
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
            num_speculative_tokens=scheduled_k,
        )
    torch.accelerator.synchronize()
    return SimpleNamespace(
        input_buffers=input_buffers,
        query_slot_mapping=query_slot_mapping.cpu(),
        context_positions=context_positions.cpu(),
        context_slot_mapping=context_slot_mapping.cpu(),
        sample_indices=sample_indices.cpu(),
        sample_pos=sample_pos,
        sample_idx_mapping=sample_idx_mapping,
        temperature=temperature,
        input_temperature=input_temperature.cpu(),
        seeds=seeds,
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


def test_narrow_draft_padding_does_not_overwrite_logits():
    out = _run_prepare(
        target_positions=[10, 11, 12, 13],
        block_table_values=[0, 0, 7, 8],
        sample_from_anchor=False,
        scheduled_k=1,
    )
    assert out.input_buffers.query_start_loc.tolist() == [0, 2, 2, 2, 2]
    assert out.sample_indices[:4].tolist() == [1, 0, 0, 0]
    assert out.sample_idx_mapping[:4].tolist() == [2, -1, -1, -1]

    device = out.input_buffers.input_ids.device
    logits = torch.arange(32, dtype=torch.float32, device=device).view(4, 8)
    cache = DraftLogitsCache(4, 3, 8, dtype=logits.dtype, fill=-1.0, device=device)
    gumbel_sample(
        logits,
        out.sample_idx_mapping[:4],
        out.temperature,
        out.seeds,
        out.sample_pos[:4],
        apply_temperature=True,
        is_drafting=True,
        logits_cache=cache.values,
        logits_cache_col=torch.tensor(0, dtype=torch.int32, device=device),
    )
    expected = torch.full_like(cache.values, -1.0)
    expected[2, 0] = logits[0]
    assert torch.equal(cache.values, expected)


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
    narrow = _run_prepare(**kwargs, scheduled_k=1)
    assert narrow.input_buffers.query_start_loc.tolist() == [0, 1, 1, 1, 1]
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


def test_narrowed_draft_block_leaves_no_stale_sample_rows():
    """A K < N pass after a full-width pass lays sample rows out as
    req * K + offset and marks every row up to max_num_reqs * K inert, so no
    row a K-wide graph reads keeps the previous step's request."""
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
        prepare_dflash_inputs,
    )

    device = torch.device(current_platform.device_type)
    max_num_reqs, max_num_tokens, num_steps = 4, 32, 4
    buffers = SimpleNamespace(
        input_ids=torch.zeros(max_num_tokens, dtype=torch.int32, device=device),
        positions=torch.zeros(max_num_tokens, dtype=torch.int64, device=device),
        is_padding=torch.zeros(max_num_tokens, dtype=torch.bool, device=device),
        query_start_loc=torch.zeros(max_num_reqs + 1, dtype=torch.int32, device=device),
        seq_lens=torch.zeros(max_num_reqs, dtype=torch.int32, device=device),
    )
    sample_indices = torch.zeros(
        max_num_reqs * num_steps, dtype=torch.int64, device=device
    )
    sample_pos = torch.zeros_like(sample_indices)
    sample_idx_mapping = torch.full_like(sample_indices, -1)
    block_table = torch.tensor(
        [[1, 2, 3, 4]] * max_num_reqs, dtype=torch.int32, device=device
    )

    def prepare(num_reqs: int, width: int) -> None:
        positions = [p for r in range(num_reqs) for p in (8 * r + 4, 8 * r + 5)]
        batch = SimpleNamespace(
            num_reqs=num_reqs,
            num_scheduled_tokens=np.full(num_reqs, 2, dtype=np.int32),
            positions=torch.tensor(positions, dtype=torch.int64, device=device),
            query_start_loc=torch.arange(
                0, 2 * num_reqs + 1, 2, dtype=torch.int32, device=device
            ),
            idx_mapping=torch.arange(
                10, 10 + num_reqs, dtype=torch.int32, device=device
            ),
        )
        ones = torch.ones(max_num_reqs, dtype=torch.int32, device=device)
        state = torch.zeros(16, dtype=torch.int64, device=device)
        prepare_dflash_inputs(
            buffers,
            torch.zeros(max_num_tokens, dtype=torch.int64, device=device),
            torch.zeros(max_num_tokens, dtype=torch.int64, device=device),
            torch.zeros(max_num_tokens, dtype=torch.int64, device=device),
            sample_indices,
            sample_pos,
            sample_idx_mapping,
            torch.zeros(16, dtype=torch.float32, device=device),
            torch.zeros(16, dtype=torch.int64, device=device),
            batch,
            ones,
            ones * 0,
            state,
            state,
            torch.zeros(16, dtype=torch.float32, device=device),
            state,
            block_table,
            block_size=16,
            block_stride=16,
            cp_rank=0,
            cp_size=1,
            cp_interleave=1,
            parallel_drafting_token_id=123,
            num_query_per_req=1 + width,
            num_speculative_steps=width,
            max_num_reqs=max_num_reqs,
            max_num_tokens=max_num_tokens,
            max_model_len=128,
        )

    prepare(num_reqs=3, width=num_steps)
    prepare(num_reqs=2, width=2)
    torch.accelerator.synchronize()

    mapping = sample_idx_mapping.cpu().tolist()
    # Two requests of two rows each, then inert rows up to max_num_reqs * K.
    assert mapping[:4] == [10, 10, 11, 11]
    assert mapping[4 : max_num_reqs * 2] == [-1] * (max_num_reqs * 2 - 4)
    # Each row samples the mask query of its own request (query base req * 3).
    assert sample_indices[:4].cpu().tolist() == [1, 2, 4, 5]
