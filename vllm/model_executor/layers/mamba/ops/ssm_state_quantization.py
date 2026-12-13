# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefill conversion for 8-bit Mamba SSM state with FP32 per-row scales."""

import torch

from vllm.triton_utils import tl, triton


def _is_inner_contiguous_4d(tensor: torch.Tensor) -> bool:
    _, h, d, n = tensor.shape
    return (
        (n <= 1 or tensor.stride(3) == 1)
        and (d <= 1 or tensor.stride(2) == n)
        and (h <= 1 or tensor.stride(1) == d * n)
    )


def _is_inner_contiguous_3d(tensor: torch.Tensor) -> bool:
    _, h, d = tensor.shape
    return (d <= 1 or tensor.stride(2) == 1) and (h <= 1 or tensor.stride(1) == d)


# Index slices start at num_decodes in mixed batches: one variant for any offset.
@triton.jit(do_not_specialize_on_alignment=["destinations", "sources"])
def _quantize_checkpoint(
    source,
    state,
    scales,
    destinations,
    sources,
    source_stride_b,
    source_stride_h,
    source_stride_d,
    source_stride_n,
    state_stride_b,
    state_stride_h,
    state_stride_d,
    state_stride_n,
    scale_stride_b,
    scale_stride_h,
    scale_stride_d,
    head_dim,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    INNER_CONTIG: tl.constexpr,
    QMAX: tl.constexpr,
    HAS_SOURCES: tl.constexpr,
    INT8: tl.constexpr,
):
    batch, row = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    dst = tl.load(destinations + batch).to(tl.int64)
    # Skip padded (-1) and null-block (0) destinations.
    if dst <= 0:
        return
    src = tl.load(sources + batch).to(tl.int64) if HAS_SOURCES else batch
    cols = tl.arange(0, BLOCK_N)
    if INNER_CONTIG:
        src_ptrs = source + src * source_stride_b + row * N + cols
        dst_ptrs = state + dst * state_stride_b + row * N + cols
        scale_ptr = scales + dst * scale_stride_b + row
    else:
        head = row // head_dim
        dim = row % head_dim
        cols_i64 = cols.to(tl.int64)
        src_ptrs = (
            source
            + src * source_stride_b
            + head * source_stride_h
            + dim * source_stride_d
            + cols_i64 * source_stride_n
        )
        dst_ptrs = (
            state
            + dst * state_stride_b
            + head * state_stride_h
            + dim * state_stride_d
            + cols_i64 * state_stride_n
        )
        scale_ptr = (
            scales + dst * scale_stride_b + head * scale_stride_h + dim * scale_stride_d
        )
    if BLOCK_N == N:
        value = tl.load(src_ptrs).to(tl.float32)
    else:
        value = tl.load(src_ptrs, mask=cols < N, other=0.0).to(tl.float32)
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
    if BLOCK_N == N:
        tl.store(dst_ptrs, quantized)
    else:
        tl.store(dst_ptrs, quantized, mask=cols < N)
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
    if states.ndim != 4 or state.ndim != 4:
        raise ValueError(
            f"states and state must be 4D tensors, got {states.ndim}D and {state.ndim}D"
        )
    if state_scale.ndim != 3:
        raise ValueError(f"state_scale must be a 3D tensor, got {state_scale.ndim}D")
    if states.shape[1:] != state.shape[1:]:
        raise ValueError(
            f"states shape {tuple(states.shape)} does not match "
            f"state shape {tuple(state.shape)} on dims 1..3"
        )
    if state_scale.shape[1:] != state.shape[1:3]:
        raise ValueError(
            f"state_scale shape {tuple(state_scale.shape)} does not match "
            f"state shape {tuple(state.shape)} on dims 1..2"
        )
    if state_indices.ndim != 1 or state_indices.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError(
            "state_indices must be a 1D int32 or int64 tensor, "
            f"got shape {tuple(state_indices.shape)} and dtype {state_indices.dtype}"
        )
    if source_indices is not None and (
        source_indices.ndim != 1
        or source_indices.dtype not in (torch.int32, torch.int64)
        or source_indices.numel() != state_indices.numel()
    ):
        raise ValueError(
            "source_indices must be a 1D int32 or int64 tensor matching state_indices"
        )
    num_heads, head_dim, d_state = state.shape[1], state.shape[2], state.shape[3]
    rows = num_heads * head_dim
    if state_indices.numel() == 0 or rows == 0 or d_state == 0:
        return
    inner_contig = (
        _is_inner_contiguous_4d(states)
        and _is_inner_contiguous_4d(state)
        and _is_inner_contiguous_3d(state_scale)
    )
    _quantize_checkpoint[(state_indices.numel(), rows)](
        states,
        state,
        state_scale,
        state_indices.contiguous(),
        None if source_indices is None else source_indices.contiguous(),
        states.stride(0),
        states.stride(1),
        states.stride(2),
        states.stride(3),
        state.stride(0),
        state.stride(1),
        state.stride(2),
        state.stride(3),
        state_scale.stride(0),
        state_scale.stride(1),
        state_scale.stride(2),
        head_dim,
        N=d_state,
        BLOCK_N=triton.next_power_of_2(d_state),
        INNER_CONTIG=inner_contig,
        QMAX=127.0 if state.dtype == torch.int8 else 448.0,
        HAS_SOURCES=source_indices is not None,
        INT8=state.dtype == torch.int8,
    )


@triton.jit(do_not_specialize_on_alignment=["indices", "has_initial"])
def _dequantize_checkpoint(
    state,
    scales,
    indices,
    has_initial,
    output,
    state_stride_b,
    state_stride_h,
    state_stride_d,
    state_stride_n,
    scale_stride_b,
    scale_stride_h,
    scale_stride_d,
    head_dim,
    ROWS: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    INNER_CONTIG: tl.constexpr,
):
    batch, row = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    src = tl.load(indices + batch).to(tl.int64)
    valid = (src >= 0) & (tl.load(has_initial + batch) != 0)
    cols = tl.arange(0, BLOCK_N)
    if INNER_CONTIG:
        state_ptrs = state + src * state_stride_b + row * N + cols
        scale_ptr = scales + src * scale_stride_b + row
    else:
        head = row // head_dim
        dim = row % head_dim
        state_ptrs = (
            state
            + src * state_stride_b
            + head * state_stride_h
            + dim * state_stride_d
            + cols.to(tl.int64) * state_stride_n
        )
        scale_ptr = (
            scales + src * scale_stride_b + head * scale_stride_h + dim * scale_stride_d
        )
    load_mask = valid if BLOCK_N == N else (valid & (cols < N))
    value = tl.load(state_ptrs, mask=load_mask, other=0.0).to(tl.float32)
    scale = tl.load(scale_ptr, mask=valid, other=0.0)
    out_ptrs = output + batch * ROWS * N + row * N + cols
    if BLOCK_N == N:
        tl.store(out_ptrs, value * scale)
    else:
        tl.store(out_ptrs, value * scale, mask=cols < N)


def dequantize_ssm_state(
    state: torch.Tensor,
    state_scale: torch.Tensor,
    state_indices: torch.Tensor,
    has_initial: torch.Tensor,
) -> torch.Tensor:
    """Gather existing checkpoints into the floating-point prefill input."""
    if state.ndim != 4:
        raise ValueError(f"state must be a 4D tensor, got {state.ndim}D")
    if state_scale.ndim != 3:
        raise ValueError(f"state_scale must be a 3D tensor, got {state_scale.ndim}D")
    if state_scale.shape[1:] != state.shape[1:3]:
        raise ValueError(
            f"state_scale shape {tuple(state_scale.shape)} does not match "
            f"state shape {tuple(state.shape)} on dims 1..2"
        )
    if state_indices.ndim != 1 or state_indices.dtype not in (
        torch.int32,
        torch.int64,
    ):
        raise ValueError(
            "state_indices must be a 1D int32 or int64 tensor, "
            f"got shape {tuple(state_indices.shape)} and dtype {state_indices.dtype}"
        )
    if has_initial.ndim != 1 or has_initial.numel() != state_indices.numel():
        raise ValueError(
            "has_initial must be a 1D tensor matching state_indices length"
        )
    output = torch.empty(
        (state_indices.numel(), *state.shape[1:]),
        dtype=torch.float32,
        device=state.device,
    )
    num_heads, head_dim, d_state = state.shape[1], state.shape[2], state.shape[3]
    rows = num_heads * head_dim
    if output.numel() == 0:
        return output
    inner_contig = _is_inner_contiguous_4d(state) and _is_inner_contiguous_3d(
        state_scale
    )
    _dequantize_checkpoint[(state_indices.numel(), rows)](
        state,
        state_scale,
        state_indices.contiguous(),
        has_initial.contiguous(),
        output,
        state.stride(0),
        state.stride(1),
        state.stride(2),
        state.stride(3),
        state_scale.stride(0),
        state_scale.stride(1),
        state_scale.stride(2),
        head_dim,
        ROWS=rows,
        N=d_state,
        BLOCK_N=triton.next_power_of_2(d_state),
        INNER_CONTIG=inner_contig,
    )
    return output
