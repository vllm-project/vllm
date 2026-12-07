# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton


# Index/mask slices (mixed batches) and strides (spec-decode block tables)
# vary in serving. state_ptr is unspecialized because the pool's size picks
# the ROCm buffer-op variant; aligned pools get an explicit row alignment hint.
@triton.jit(
    do_not_specialize=[
        "state_ptr",
        "stride_state_batch",
        "stride_indices",
        "stride_has_initial_state",
    ],
    do_not_specialize_on_alignment=["indices_ptr", "has_initial_state_ptr"],
)
def _gather_initial_states_kernel(
    state_ptr,
    indices_ptr,
    has_initial_state_ptr,
    output_ptr,
    stride_state_batch,
    stride_indices,
    stride_has_initial_state,
    row_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    state_rows_aligned: tl.constexpr,
    launch_pdl: tl.constexpr,
):
    block_idx = tl.program_id(0)
    batch_idx = tl.program_id(1)
    offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < row_size

    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    has_initial_state = tl.load(
        has_initial_state_ptr + batch_idx * stride_has_initial_state
    ).to(tl.int1)
    state_idx = tl.load(indices_ptr + batch_idx * stride_indices).to(tl.int64)
    state_idx = tl.where(has_initial_state, state_idx, 0)
    state_row = state_ptr + state_idx * stride_state_batch
    if state_rows_aligned:
        state_row = tl.multiple_of(state_row, 16)
    values = tl.load(
        state_row + offsets,
        mask=mask & has_initial_state,
        other=0.0,
    )
    tl.store(output_ptr + batch_idx * row_size + offsets, values, mask=mask)


def gather_initial_states(
    state: torch.Tensor,
    indices: torch.Tensor,
    has_initial_state: torch.Tensor,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Gather dense state rows, replacing uninitialized rows with zeros.

    The rows are cast to `dtype` when given (default: the state dtype).
    """
    assert state.ndim >= 2
    assert state.is_cuda or state.is_xpu
    assert indices.ndim == 1 and has_initial_state.ndim == 1
    assert indices.shape == has_initial_state.shape
    assert indices.device == state.device
    assert has_initial_state.device == state.device
    assert indices.dtype in (torch.int32, torch.int64)
    assert has_initial_state.dtype == torch.bool

    row_size = state[0].numel()
    # Mamba pages may pad stride(0), but each state row remains dense.
    assert state[0].is_contiguous()
    state_stride = state.stride(0)
    state_rows_aligned = (
        state.data_ptr() % 16 == 0 and state_stride * state.element_size() % 16 == 0
    )
    output = torch.empty(
        (indices.numel(), *state.shape[1:]),
        dtype=state.dtype if dtype is None else dtype,
        device=state.device,
    )
    block_size = min(triton.next_power_of_2(row_size), 1024)
    grid = (triton.cdiv(row_size, block_size), indices.numel())
    _gather_initial_states_kernel[grid](
        state,
        indices,
        has_initial_state,
        output,
        state_stride,
        indices.stride(0),
        has_initial_state.stride(0),
        row_size=row_size,
        BLOCK_SIZE=block_size,
        state_rows_aligned=state_rows_aligned,
        num_warps=8,
        launch_pdl=current_platform.is_arch_support_pdl(),
    )
    return output
