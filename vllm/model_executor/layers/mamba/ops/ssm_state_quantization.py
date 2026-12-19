# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill conversion for 8-bit Mamba SSM state with FP32 per-row scales."""

import torch

from vllm.triton_utils import tl, triton


# Index slices start at num_decodes in mixed batches: one variant for any offset.
@triton.jit(do_not_specialize_on_alignment=["destinations", "sources"])
def _quantize_checkpoint(
    source,
    state,
    scales,
    destinations,
    sources,
    source_stride0,
    source_stride1,
    source_stride2,
    source_stride3,
    state_stride0,
    state_stride1,
    state_stride2,
    state_stride3,
    scale_stride0,
    scale_stride1,
    scale_stride2,
    D2: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    QMAX: tl.constexpr,
    HAS_SOURCES: tl.constexpr,
    INT8: tl.constexpr,
    SOURCE_CONTIG_COL: tl.constexpr,
    STATE_CONTIG_COL: tl.constexpr,
):
    batch = tl.program_id(0).to(tl.int64)
    row = tl.program_id(1).to(tl.int64)
    dst = tl.load(destinations + batch).to(tl.int64)
    # Skip padded (-1) and null-block (0) destinations.
    if dst <= 0:
        return
    src = tl.load(sources + batch).to(tl.int64) if HAS_SOURCES else batch
    d1 = row // D2
    d2 = row % D2
    cols = tl.arange(0, BLOCK_N)
    mask = cols < N
    source_col = cols if SOURCE_CONTIG_COL else cols.to(tl.int64) * source_stride3
    source_ptr = (
        source
        + src * source_stride0
        + d1 * source_stride1
        + d2 * source_stride2
        + source_col
    )
    value = tl.load(source_ptr, mask=mask, other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(value), axis=0)
    denominator = amax
    if not INT8:
        # Keep nonzero FP8 values normal after decoding into FP32.
        minimum_amax = QMAX * 2.0**-117
        denominator = tl.where(amax < minimum_amax, minimum_amax, amax)
    encode = tl.where(amax == 0, 1.0, QMAX / denominator)
    if INT8:
        encode = tl.minimum(encode, 2.0**126)
    quantized = tl.minimum(tl.maximum(value * encode, -QMAX), QMAX)
    if INT8:
        quantized = tl.inline_asm_elementwise(
            "cvt.rni.s32.f32 $0, $1;",
            constraints="=r,f",
            args=[quantized],
            dtype=tl.int32,
            is_pure=True,
            pack=1,
        ).to(tl.int8)
    else:
        quantized = quantized.to(tl.float8e4nv, fp_downcast_rounding="rtne")
    state_col = cols if STATE_CONTIG_COL else cols.to(tl.int64) * state_stride3
    state_ptr = (
        state
        + dst * state_stride0
        + d1 * state_stride1
        + d2 * state_stride2
        + state_col
    )
    tl.store(state_ptr, quantized, mask=mask)
    scale_ptr = scales + dst * scale_stride0 + d1 * scale_stride1 + d2 * scale_stride2
    tl.store(scale_ptr, 1.0 / encode)


def quantize_ssm_state(
    states: torch.Tensor,
    state: torch.Tensor,
    state_scale: torch.Tensor,
    state_indices: torch.Tensor,
    source_indices: torch.Tensor | None = None,
) -> None:
    """Store prefill states with per-row decode scales and nearest rounding."""
    if state.dtype not in (torch.float8_e4m3fn, torch.int8):
        raise ValueError("8-bit SSM state must be FP8 E4M3FN or INT8")
    if states.ndim != 4 or state.ndim != 4 or state_scale.ndim != 3:
        raise ValueError(
            "Expected 4D states/state and 3D state_scale, got "
            f"states.ndim={states.ndim}, state.ndim={state.ndim}, "
            f"state_scale.ndim={state_scale.ndim}"
        )
    if states.shape[1:] != state.shape[1:] or state_scale.shape[1:] != state.shape[1:3]:
        raise ValueError(
            "Mismatched SSM state shapes: "
            f"states={tuple(states.shape)}, state={tuple(state.shape)}, "
            f"state_scale={tuple(state_scale.shape)}"
        )
    if state_indices.numel() == 0 or state.shape[1:].numel() == 0:
        return
    rows = state.shape[1] * state.shape[2]
    d_state = state.shape[3]
    _quantize_checkpoint[(state_indices.numel(), rows)](
        states,
        state,
        state_scale,
        state_indices.contiguous(),
        None if source_indices is None else source_indices.contiguous(),
        *states.stride(),
        *state.stride(),
        *state_scale.stride(),
        D2=state.shape[2],
        N=d_state,
        BLOCK_N=triton.next_power_of_2(d_state),
        QMAX=127.0 if state.dtype == torch.int8 else 448.0,
        HAS_SOURCES=source_indices is not None,
        INT8=state.dtype == torch.int8,
        SOURCE_CONTIG_COL=states.stride(3) == 1,
        STATE_CONTIG_COL=state.stride(3) == 1,
    )


@triton.jit(do_not_specialize_on_alignment=["indices", "has_initial"])
def _dequantize_checkpoint(
    state,
    scales,
    indices,
    has_initial,
    output,
    state_stride0,
    state_stride1,
    state_stride2,
    state_stride3,
    scale_stride0,
    scale_stride1,
    scale_stride2,
    D2: tl.constexpr,
    ROWS: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    STATE_CONTIG_COL: tl.constexpr,
):
    batch = tl.program_id(0).to(tl.int64)
    row = tl.program_id(1).to(tl.int64)
    d1 = row // D2
    d2 = row % D2
    src = tl.load(indices + batch).to(tl.int64)
    valid = (src >= 0) & tl.load(has_initial + batch)
    cols = tl.arange(0, BLOCK_N)
    col_mask = cols < N
    state_col = cols if STATE_CONTIG_COL else cols.to(tl.int64) * state_stride3
    state_ptr = (
        state
        + src * state_stride0
        + d1 * state_stride1
        + d2 * state_stride2
        + state_col
    )
    value = tl.load(state_ptr, mask=valid & col_mask, other=0.0).to(tl.float32)
    scale_ptr = scales + src * scale_stride0 + d1 * scale_stride1 + d2 * scale_stride2
    scale = tl.load(scale_ptr, mask=valid, other=0.0)
    tl.store(
        output + batch * ROWS * N + row * N + cols,
        value * scale,
        mask=col_mask,
    )


def dequantize_ssm_state(
    state: torch.Tensor,
    state_scale: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial: torch.Tensor,
) -> torch.Tensor:
    """Gather existing checkpoints into the floating-point prefill input."""
    if state.dtype not in (torch.float8_e4m3fn, torch.int8):
        raise ValueError("8-bit SSM state must be FP8 E4M3FN or INT8")
    if state.ndim != 4 or state_scale.ndim != 3:
        raise ValueError(
            "Expected 4D state and 3D state_scale, got "
            f"state.ndim={state.ndim}, state_scale.ndim={state_scale.ndim}"
        )
    if state_scale.shape[1:] != state.shape[1:3]:
        raise ValueError(
            "Mismatched SSM state shapes: "
            f"state={tuple(state.shape)}, state_scale={tuple(state_scale.shape)}"
        )
    output = torch.empty(
        (state_indices.numel(), *state.shape[1:]),
        dtype=torch.float32,
        device=state.device,
    )
    if output.numel() == 0:
        return output
    rows = state.shape[1] * state.shape[2]
    d_state = state.shape[3]
    _dequantize_checkpoint[(state_indices.numel(), rows)](
        state,
        state_scale,
        state_indices.contiguous(),
        has_initial.contiguous(),
        output,
        *state.stride(),
        *state_scale.stride(),
        D2=state.shape[2],
        ROWS=rows,
        N=d_state,
        BLOCK_N=triton.next_power_of_2(d_state),
        STATE_CONTIG_COL=state.stride(3) == 1,
    )
    return output
