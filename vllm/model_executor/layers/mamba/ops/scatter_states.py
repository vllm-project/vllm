# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Any

import torch
from torch._subclasses.fake_tensor import FakeTensor

from vllm.model_executor.warmup.jit_warmup import WarmupIntRange
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    DispatchSpec,
    TritonWarmupTensor,
    triton_kernel_dispatcher_with_warmup,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID


# See _gather_initial_states_kernel.
@triton.jit(
    do_not_specialize=["state_ptr", "stride_state_batch", "stride_indices"],
    do_not_specialize_on_alignment=["indices_ptr"],
)
def _scatter_states_kernel(
    state_ptr,
    src_ptr,
    indices_ptr,
    stride_state_batch,
    stride_src_batch,
    stride_indices,
    row_size: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    state_rows_aligned: tl.constexpr,
    launch_pdl: tl.constexpr,
    NULL_BLOCK_ID: tl.constexpr,
):
    block_idx = tl.program_id(0)
    batch_idx = tl.program_id(1)
    offsets = block_idx * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < row_size

    if launch_pdl:
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()

    state_idx = tl.load(indices_ptr + batch_idx * stride_indices).to(tl.int64)
    # Padded and dummy rows point at the null block, which every KV cache group
    # shares: sliding-window attention reads it under mask in place of evicted
    # blocks, so it must not receive state.
    mask = mask & (state_idx != NULL_BLOCK_ID)
    values = tl.load(src_ptr + batch_idx * stride_src_batch + offsets, mask=mask)
    state_row = state_ptr + state_idx * stride_state_batch
    if state_rows_aligned:
        state_row = tl.multiple_of(state_row, 16)
    tl.store(state_row + offsets, values, mask=mask)


def _scatter_states_warmup_inputs(
    *,
    state_shape: tuple[int, ...],
    state_dtype: torch.dtype,
    indices_dtype: torch.dtype,
    max_num_tokens: int,
    src_dtype: torch.dtype | None = None,
) -> dict[str, object]:
    num_tokens: Any = WarmupIntRange(1, max_num_tokens + 1)
    return dict(
        state=TritonWarmupTensor(
            state_dtype,
            shape=(1,) + state_shape,
        ),
        src=TritonWarmupTensor(
            src_dtype or state_dtype,
            shape=(num_tokens,) + state_shape,
        ),
        indices=TritonWarmupTensor(
            indices_dtype,
            shape=(num_tokens,),
        ),
    )


@triton_kernel_dispatcher_with_warmup(
    kernel=_scatter_states_kernel,
    warmup_inputs=_scatter_states_warmup_inputs,
)
def scatter_states(
    state: torch.Tensor,
    src: torch.Tensor,
    indices: torch.Tensor,
) -> DispatchSpec:
    """Scatter `src` rows into `state` at `indices` (in place).

    Equivalent to `state[indices] = src` but non-atomic and bandwidth-bound,
    since mamba cache slots are unique per sequence. Rows indexed
    `NULL_BLOCK_ID` (padded or dummy requests) are skipped, leaving the null
    block untouched. `gather_initial_states` is the read-side counterpart.
    """
    assert state.ndim >= 2
    assert src.ndim == state.ndim
    assert indices.ndim == 1
    assert indices.device == state.device
    assert src.shape[1:] == state.shape[1:]
    assert src.shape[0] == indices.shape[0]
    assert indices.dtype in (torch.int32, torch.int64)

    row_size = state[0].numel()
    assert state[0].is_contiguous()
    assert src[0].is_contiguous()
    state_stride = state.stride(0)
    if isinstance(state, FakeTensor):
        base_aligned = (
            getattr(state, "_vllm_warmup_aligned", True)
            and state.storage_offset() * state.element_size() % 16 == 0
        )
    else:
        base_aligned = state.data_ptr() % 16 == 0
    state_rows_aligned = base_aligned and state_stride * state.element_size() % 16 == 0
    block_size = min(triton.next_power_of_2(row_size), 1024)
    grid = (triton.cdiv(row_size, block_size), indices.numel())
    return grid, dict(
        stride_state_batch=state_stride,
        stride_src_batch=src.stride(0),
        stride_indices=indices.stride(0),
        row_size=row_size,
        BLOCK_SIZE=block_size,
        state_rows_aligned=state_rows_aligned,
        num_warps=8,
        launch_pdl=current_platform.is_arch_support_pdl(),
        NULL_BLOCK_ID=NULL_BLOCK_ID,
    )
