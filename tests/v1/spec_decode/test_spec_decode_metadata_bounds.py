# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounds guards for spec-decode draft-input metadata kernels.

Each test gives a kernel a backing buffer larger than the metadata view so an
out-of-bounds read or write lands on a controlled sentinel cell, then checks
that invalid metadata neither consumes nor corrupts neighbouring state.
"""

import pytest
import torch

from vllm.platforms import current_platform
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import (
    _prepare_dflash_inputs_kernel,
)
from vllm.v1.worker.gpu.spec_decode.multi_module_mtp.speculator import (
    _shift_input_embeds_kernel,
    _shift_input_ids_kernel,
)
from vllm.v1.worker.gpu.spec_decode.standalone_ar.speculator import (
    _prepare_prefill_inputs_kernel as _standalone_prefill_kernel,
)
from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import (
    _prepare_prefill_inputs_kernel as _target_dependent_prefill_kernel,
)

pytestmark = pytest.mark.skipif(
    not (current_platform.is_cuda_alike() or current_platform.is_xpu()),
    reason="requires a CUDA or XPU device",
)

DEVICE = torch.device(current_platform.device_type)


def _big_view(n, dtype, fill, before=8, after=32):
    big = torch.full((before + n + after,), fill, dtype=dtype, device=DEVICE)
    return big, big[before : before + n]


def _dflash_call(idx_mapping, num_rejected, positions_big=None):
    m, t, s = 4, 16, 3
    positions = (
        positions_big
        if positions_big is not None
        else torch.tensor(
            [10, 11, 12, 13, 14, 15, 16, 17], dtype=torch.int64, device=DEVICE
        )
    )
    out_input_ids = torch.full((t,), -1, dtype=torch.int32, device=DEVICE)
    out_query_positions = torch.full((t,), -1, dtype=torch.int64, device=DEVICE)
    out_is_padding = torch.zeros(t, dtype=torch.bool, device=DEVICE)
    out_query_start_loc = torch.full((m + 1,), -1, dtype=torch.int32, device=DEVICE)
    out_seq_lens = torch.full((m,), -1, dtype=torch.int32, device=DEVICE)
    out_query_slot_mapping = torch.full((t,), -2, dtype=torch.int64, device=DEVICE)
    out_context_positions = torch.full((t,), -1, dtype=torch.int64, device=DEVICE)
    out_context_slot_mapping = torch.full((t,), -2, dtype=torch.int64, device=DEVICE)
    out_sample_indices = torch.full((m * s,), -1, dtype=torch.int64, device=DEVICE)
    out_sample_pos = torch.full((m * s,), -1, dtype=torch.int64, device=DEVICE)
    out_sample_idx_mapping = torch.full((m * s,), -1, dtype=torch.int32, device=DEVICE)
    last_big, last_sampled = _big_view(m, torch.int64, -99)
    last_sampled[:] = torch.tensor([7, 8, 9, 10], dtype=torch.int64, device=DEVICE)
    last_big[8 + m] = 4242
    next_prefill_tokens = torch.zeros(m, dtype=torch.int64, device=DEVICE)
    temp_big, temperature = _big_view(m, torch.float32, -77.0)
    temperature[:] = torch.tensor(
        [0.25, 0.5, 0.75, 1.0], dtype=torch.float32, device=DEVICE
    )
    temp_big[8 + m] = 0.0
    out_temp_big, out_temperature = _big_view(m, torch.float32, -77.0)
    seeds_big, seeds = _big_view(m, torch.int64, -99)
    seeds[:] = torch.tensor([1, 2, 3, 4], dtype=torch.int64, device=DEVICE)
    seeds_big[8 + m] = 999
    out_seeds_big, out_seeds = _big_view(m, torch.int64, -11)
    block_table = torch.full((m, 16), 5, dtype=torch.int32, device=DEVICE)
    _prepare_dflash_inputs_kernel[(2, 1)](
        out_input_ids,
        out_query_positions,
        out_is_padding,
        out_query_start_loc,
        out_seq_lens,
        out_query_slot_mapping,
        out_context_positions,
        out_context_slot_mapping,
        out_sample_indices,
        out_sample_pos,
        out_sample_idx_mapping,
        out_temperature,
        out_seeds,
        positions,
        torch.tensor([0, 2, 4], dtype=torch.int32, device=DEVICE),
        idx_mapping,
        last_sampled,
        next_prefill_tokens,
        torch.tensor([1, 1], dtype=torch.int32, device=DEVICE),
        num_rejected,
        temperature,
        seeds,
        block_table,
        16,
        123,
        4,
        16,
        3,
        3,
        m,
        t,
        128,
        0,
        2,
        SAMPLE_FROM_ANCHOR=True,
        PAD_SLOT_ID=-1,
        CP_SIZE=1,
        CP_INTERLEAVE=1,
        BLOCK_SIZE=128,
        NUM_PAD_PROGRAMS=32,
    )
    return (
        out_input_ids,
        out_seq_lens,
        out_sample_idx_mapping,
        out_temp_big,
        out_seeds_big,
    )


def test_dflash_prepare_inputs_masks_out_of_range_state_index():
    out_input_ids, _, sample_idx_mapping, out_temp_big, out_seeds_big = _dflash_call(
        torch.tensor([0, 4], dtype=torch.int32, device=DEVICE),
        torch.tensor([0, 0], dtype=torch.int32, device=DEVICE),
    )
    # 4242 sits one int64 past the last_sampled view.
    assert out_input_ids[3].item() == 0
    assert sample_idx_mapping[3:6].tolist() == [-1, -1, -1]
    assert out_temp_big[8 + 4].item() == -77.0
    assert out_seeds_big[8 + 4].item() == -11


def test_dflash_prepare_inputs_clamps_rejected_overshoot():
    pos_big = torch.full((64,), -3, dtype=torch.int64, device=DEVICE)
    pos_view = pos_big[8:16]
    pos_view[:] = torch.tensor(
        [10, 11, 12, 13, 14, 15, 16, 17], dtype=torch.int64, device=DEVICE
    )
    pos_big[6] = 555  # cell one row before the view (the previous request)
    out_input_ids, out_seq_lens, _, _, _ = _dflash_call(
        torch.tensor([0, 1], dtype=torch.int32, device=DEVICE),
        torch.tensor([0, 5], dtype=torch.int32, device=DEVICE),
        positions_big=pos_view,
    )
    assert out_seq_lens[:2].tolist() == [15, 16]
    assert out_input_ids[3:6].tolist() == [8, 123, 123]


def _standalone_call(idx_mapping, num_rejected, last_sampled):
    m = 4
    out_input_ids = torch.full((8,), -1, dtype=torch.int32, device=DEVICE)
    out_positions = torch.full((8,), -1, dtype=torch.int64, device=DEVICE)
    last_token_indices = torch.full((m,), -1, dtype=torch.int64, device=DEVICE)
    out_qsl = torch.full((m + 1,), -1, dtype=torch.int32, device=DEVICE)
    out_seq_lens = torch.full((m,), -1, dtype=torch.int32, device=DEVICE)
    _standalone_prefill_kernel[(2,)](
        torch.tensor([101, 102, 103, 104, 105, 106], dtype=torch.int32, device=DEVICE),
        torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int64, device=DEVICE),
        last_sampled,
        idx_mapping,
        out_input_ids,
        out_positions,
        last_token_indices,
        out_qsl,
        out_seq_lens,
        torch.tensor([0, 3, 6], dtype=torch.int32, device=DEVICE),
        torch.tensor([10, 10], dtype=torch.int32, device=DEVICE),
        num_rejected,
        m,
        64,
        BLOCK_SIZE=8,
    )
    return out_input_ids, last_token_indices


def test_standalone_ar_prepare_prefill_masks_out_of_range_state_index():
    big, last_sampled = _big_view(4, torch.int32, -99)
    last_sampled[:] = torch.tensor([42, 42, 42, 42], dtype=torch.int32, device=DEVICE)
    big[8 + 4] = 4242
    out_input_ids, last_token_indices = _standalone_call(
        torch.tensor([0, 4], dtype=torch.int32, device=DEVICE),
        torch.tensor([0, 0], dtype=torch.int32, device=DEVICE),
        last_sampled,
    )
    assert out_input_ids[7].item() == 0
    assert out_input_ids[3].item() == 42
    assert last_token_indices[1].item() == 7


def test_standalone_ar_prepare_prefill_clamps_rejected_overshoot():
    last_sampled = torch.tensor([42, 42, 42, 42], dtype=torch.int32, device=DEVICE)
    out_input_ids, last_token_indices = _standalone_call(
        torch.tensor([0, 1], dtype=torch.int32, device=DEVICE),
        torch.tensor([0, 11], dtype=torch.int32, device=DEVICE),
        last_sampled,
    )
    assert last_token_indices[1].item() == 4
    assert out_input_ids[4].item() == 42
    assert out_input_ids.tolist() == [101, 102, 103, 42, 42, 0, 0, 0]


def _target_dependent_call(idx_mapping, num_rejected, last_sampled):
    m = 4
    draft_big = torch.full((48,), -9, dtype=torch.int32, device=DEVICE)
    draft_input_ids = draft_big[8:24]
    draft_input_ids[:6] = 0
    draft_positions = torch.full((16,), -1, dtype=torch.int64, device=DEVICE)
    draft_qsl = torch.full((m + 1,), -1, dtype=torch.int32, device=DEVICE)
    draft_seq_lens = torch.full((m,), -1, dtype=torch.int32, device=DEVICE)
    last_token_indices = torch.full((m,), -1, dtype=torch.int64, device=DEVICE)
    _target_dependent_prefill_kernel[(2,)](
        last_token_indices,
        torch.tensor([0], dtype=torch.int64, device=DEVICE),
        draft_input_ids,
        draft_positions,
        draft_qsl,
        draft_seq_lens,
        torch.tensor([101, 102, 103, 104, 105, 106], dtype=torch.int32, device=DEVICE),
        torch.tensor([1, 2, 3, 4, 5, 6], dtype=torch.int64, device=DEVICE),
        idx_mapping,
        last_sampled,
        torch.zeros(m, dtype=torch.int64, device=DEVICE),
        torch.tensor([1, 1], dtype=torch.int32, device=DEVICE),
        num_rejected,
        torch.tensor([0, 3, 6], dtype=torch.int32, device=DEVICE),
        torch.tensor([10, 10], dtype=torch.int32, device=DEVICE),
        m,
        BLOCK_SIZE=16,
    )
    return draft_input_ids, draft_big, last_token_indices


def test_target_dependent_ar_prepare_prefill_masks_out_of_range_state_index():
    big, last_sampled = _big_view(4, torch.int64, -99)
    last_sampled[:] = torch.tensor([42, 43, 44, 45], dtype=torch.int64, device=DEVICE)
    big[8 + 4] = 4242
    draft_input_ids, _, last_token_indices = _target_dependent_call(
        torch.tensor([0, 4], dtype=torch.int32, device=DEVICE),
        torch.tensor([0, 0], dtype=torch.int32, device=DEVICE),
        last_sampled,
    )
    assert draft_input_ids[:6].tolist() == [102, 103, 42, 105, 106, 0]
    assert last_token_indices[1].item() == 5


def test_target_dependent_ar_prepare_prefill_clamps_rejected_overshoot():
    last_sampled = torch.tensor([42, 43, 44, 45], dtype=torch.int64, device=DEVICE)
    draft_input_ids, draft_big, last_token_indices = _target_dependent_call(
        torch.tensor([0, 1], dtype=torch.int32, device=DEVICE),
        torch.tensor([0, 11], dtype=torch.int32, device=DEVICE),
        last_sampled,
    )
    assert draft_big[2].item() == -9
    assert last_token_indices[1].item() == 3
    assert draft_input_ids[3:6].tolist() == [0, 0, 0]


def test_multi_module_mtp_shift_input_ids_ignores_out_of_range_last_index():
    big = torch.full((64,), -5, dtype=torch.int32, device=DEVICE)
    view = big[8:24]
    view[:] = torch.arange(100, 116, dtype=torch.int32, device=DEVICE)
    _shift_input_ids_kernel[(2,)](
        view,
        torch.tensor([0, 1], dtype=torch.int64, device=DEVICE),
        torch.tensor([0, 4, 8], dtype=torch.int32, device=DEVICE),
        torch.tensor([3, 24], dtype=torch.int64, device=DEVICE),
        torch.tensor([21, 22], dtype=torch.int32, device=DEVICE),
        16,
        BLOCK_SIZE=1024,
    )
    assert view[:4].tolist() == [101, 102, 103, 21]
    assert view[4:8].tolist() == [104, 105, 106, 107]
    assert big[8 + 24].item() == -5


def test_multi_module_mtp_shift_input_ids_in_range_control():
    view = torch.arange(100, 116, dtype=torch.int32, device=DEVICE)
    _shift_input_ids_kernel[(2,)](
        view,
        torch.tensor([0, 1], dtype=torch.int64, device=DEVICE),
        torch.tensor([0, 4, 8], dtype=torch.int32, device=DEVICE),
        torch.tensor([3, 7], dtype=torch.int64, device=DEVICE),
        torch.tensor([21, 22], dtype=torch.int32, device=DEVICE),
        16,
        BLOCK_SIZE=1024,
    )
    assert view[4:8].tolist() == [105, 106, 107, 22]


def test_multi_module_mtp_shift_input_embeds_ignores_out_of_range_last_index():
    hidden = 4
    big = torch.full((64, hidden), -5.0, dtype=torch.float32, device=DEVICE)
    view = big[8:24]
    view[:8] = (
        torch.arange(8 * hidden, dtype=torch.float32, device=DEVICE).reshape(8, hidden)
        + 100.0
    )
    draft_embeds = torch.tensor(
        [[7.0, 7.5, 7.25, 7.75], [8.0, 8.5, 8.25, 8.75]],
        dtype=torch.float32,
        device=DEVICE,
    )
    _shift_input_embeds_kernel[(2, 1)](
        view,
        view.stride(0),
        draft_embeds,
        draft_embeds.stride(0),
        torch.tensor([0, 1], dtype=torch.int64, device=DEVICE),
        torch.tensor([0, 4, 8], dtype=torch.int32, device=DEVICE),
        torch.tensor([3, 24], dtype=torch.int64, device=DEVICE),
        hidden,
        16,
        BLOCK_SIZE_Q=16,
        BLOCK_SIZE_H=4,
    )
    assert big[8 + 24, 0].item() == -5.0
    assert view[7].tolist() == [128.0, 129.0, 130.0, 131.0]


def test_multi_module_mtp_shift_input_embeds_in_range_control():
    hidden = 4
    view = (
        torch.arange(16 * hidden, dtype=torch.float32, device=DEVICE).reshape(
            16, hidden
        )
        + 100.0
    )
    draft_embeds = torch.tensor(
        [[7.0, 7.5, 7.25, 7.75], [8.0, 8.5, 8.25, 8.75]],
        dtype=torch.float32,
        device=DEVICE,
    )
    _shift_input_embeds_kernel[(2, 1)](
        view,
        view.stride(0),
        draft_embeds,
        draft_embeds.stride(0),
        torch.tensor([0, 1], dtype=torch.int64, device=DEVICE),
        torch.tensor([0, 4, 8], dtype=torch.int32, device=DEVICE),
        torch.tensor([3, 7], dtype=torch.int64, device=DEVICE),
        hidden,
        16,
        BLOCK_SIZE_Q=16,
        BLOCK_SIZE_H=4,
    )
    assert view[3].tolist() == [7.0, 7.5, 7.25, 7.75]
    assert view[7].tolist() == [8.0, 8.5, 8.25, 8.75]
