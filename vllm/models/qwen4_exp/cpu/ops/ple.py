# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU Triton operations for Qwen4Exp position-learning enhancement."""

from typing import Literal

import torch

from vllm.triton_utils import HAS_TRITON, tl, triton
from vllm.utils.torch_utils import direct_register_custom_op
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

from ...common.ops.ple import _ple_conv_kernel, _ple_conv_writeback_kernel


def _require_cpu_triton(*tensors: torch.Tensor) -> None:
    if not HAS_TRITON:
        raise RuntimeError("CPU Qwen4Exp PLE requires an active Triton CPU backend")
    if any(tensor.device.type != "cpu" for tensor in tensors):
        raise RuntimeError("CPU Qwen4Exp PLE requires CPU tensors")


@triton.jit(do_not_specialize=["num_tokens", "num_reqs", "binary_search_iters"])
def _ple_ngram_ids_kernel(
    input_ids_ptr,
    query_start_ptr,
    context_ptr,
    multipliers_ptr,
    sizes_ptr,
    offsets_ptr,
    output_ptr,
    num_tokens,
    num_reqs,
    eos_token_id,
    binary_search_iters,
    NGRAM_CONTEXT_LEN: tl.constexpr,
    HEADS_PER_NGRAM: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    ngram_heads: tl.constexpr = NGRAM_CONTEXT_LEN * HEADS_PER_NGRAM
    block_h: tl.constexpr = triton.next_power_of_2(ngram_heads)
    pid = tl.program_id(0)
    token_offsets = pid * BLOCK_T + tl.arange(0, BLOCK_T)
    token_mask = token_offsets < num_tokens

    request_lo = tl.full([BLOCK_T], 1, tl.int32)
    request_hi = tl.full([BLOCK_T], num_reqs + 1, tl.int32)
    for _ in range(binary_search_iters):
        middle = (request_lo + request_hi) // 2
        boundary = tl.load(
            query_start_ptr + middle,
            mask=token_mask & (middle <= num_reqs),
            other=0,
        )
        boundary_precedes_token = boundary <= token_offsets
        request_lo = tl.where(boundary_precedes_token, middle + 1, request_lo)
        request_hi = tl.where(boundary_precedes_token, request_hi, middle)
    request = tl.minimum(request_lo - 1, num_reqs - 1).to(tl.int64)
    request_start = tl.load(query_start_ptr + request, mask=token_mask, other=0)
    chunk_position = token_offsets - request_start

    current_token = tl.load(input_ids_ptr + token_offsets, mask=token_mask, other=0).to(
        tl.int64
    )
    mixed = current_token[:, None] * tl.load(multipliers_ptr)

    head = tl.arange(0, block_h)
    head_mask = head < ngram_heads
    ngram_order = head // HEADS_PER_NGRAM + 2

    crossed_eos = tl.zeros([BLOCK_T], tl.int1)
    for shift in tl.static_range(1, NGRAM_CONTEXT_LEN + 1):
        in_chunk = chunk_position >= shift
        context_column = NGRAM_CONTEXT_LEN - shift + chunk_position
        chunk_token = tl.load(
            input_ids_ptr + token_offsets - shift,
            mask=token_mask & in_chunk,
            other=0,
        )
        context_token = tl.load(
            context_ptr + request * NGRAM_CONTEXT_LEN + context_column,
            mask=token_mask & (~in_chunk),
            other=0,
        )
        candidate = tl.where(in_chunk, chunk_token, context_token).to(tl.int64)
        candidate = tl.where(crossed_eos, eos_token_id, candidate)
        crossed_eos = crossed_eos | (candidate == eos_token_id)
        term = candidate[:, None] * tl.load(multipliers_ptr + shift)
        mixed = mixed ^ tl.where((ngram_order > shift)[None, :], term, 0)

    sizes = tl.load(sizes_ptr + head, mask=head_mask, other=1)[None, :]
    head_offsets = tl.load(offsets_ptr + head, mask=head_mask, other=0)[None, :]
    remainders = mixed % sizes
    remainders = tl.where(remainders < 0, remainders + sizes, remainders)
    ids = remainders + head_offsets
    tl.store(
        output_ptr + token_offsets.to(tl.int64)[:, None] * ngram_heads + head[None, :],
        ids,
        mask=token_mask[:, None] & head_mask[None, :],
    )


def _ple_ngram_ids(
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
    layer_multipliers: torch.Tensor,
    ngram_heads_vocab_sizes: torch.Tensor,
    ngram_heads_offsets: torch.Tensor,
    output: torch.Tensor,
    eos_token_id: int,
    heads_per_ngram: int,
) -> None:
    tensors = (
        input_ids,
        query_start_loc,
        ngram_context,
        layer_multipliers,
        ngram_heads_vocab_sizes,
        ngram_heads_offsets,
        output,
    )
    _require_cpu_triton(*tensors)
    if any(not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("PLE n-gram tensors must be contiguous")
    if input_ids.dtype != torch.int32 or query_start_loc.dtype != torch.int32:
        raise ValueError("PLE n-gram input IDs and request offsets must be int32")
    if ngram_context.dtype != torch.int32:
        raise ValueError("PLE n-gram context must be int32")
    if any(
        tensor.dtype != torch.int64
        for tensor in (
            layer_multipliers,
            ngram_heads_vocab_sizes,
            ngram_heads_offsets,
            output,
        )
    ):
        raise ValueError("PLE n-gram hash parameters and output must be int64")
    if ngram_context.ndim != 2 or query_start_loc.ndim != 1:
        raise ValueError("PLE n-gram context and request offsets must be 2D and 1D")

    num_tokens = input_ids.numel()
    num_reqs = query_start_loc.numel() - 1
    context_len = ngram_context.shape[1]
    ngram_heads = context_len * heads_per_ngram
    if num_reqs < 0 or ngram_context.shape[0] != num_reqs:
        raise ValueError("PLE n-gram context must have one row per request")
    if context_len <= 0 or heads_per_ngram <= 0:
        raise ValueError("PLE n-gram context and heads per n-gram must be positive")
    if layer_multipliers.numel() != context_len + 1:
        raise ValueError("PLE n-gram multipliers must cover every context position")
    if (
        ngram_heads_vocab_sizes.numel() != ngram_heads
        or ngram_heads_offsets.numel() != ngram_heads
    ):
        raise ValueError("PLE n-gram hash parameters must cover every head")
    if output.shape != (num_tokens, ngram_heads):
        raise ValueError("PLE n-gram output has an unexpected shape")
    if num_tokens and num_reqs == 0:
        raise ValueError("PLE n-gram tokens require at least one request")

    block_tokens = 8
    if num_tokens:
        _ple_ngram_ids_kernel[(triton.cdiv(num_tokens, block_tokens),)](
            input_ids,
            query_start_loc,
            ngram_context,
            layer_multipliers,
            ngram_heads_vocab_sizes,
            ngram_heads_offsets,
            output,
            num_tokens,
            num_reqs,
            eos_token_id,
            binary_search_iters=num_reqs.bit_length(),
            NGRAM_CONTEXT_LEN=context_len,
            HEADS_PER_NGRAM=heads_per_ngram,
            BLOCK_T=block_tokens,
            num_cpu_threads=0,
        )


def _ple_ngram_ids_fake(
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
    layer_multipliers: torch.Tensor,
    ngram_heads_vocab_sizes: torch.Tensor,
    ngram_heads_offsets: torch.Tensor,
    output: torch.Tensor,
    eos_token_id: int,
    heads_per_ngram: int,
) -> None:
    del (
        input_ids,
        query_start_loc,
        ngram_context,
        layer_multipliers,
        ngram_heads_vocab_sizes,
        ngram_heads_offsets,
        output,
        eos_token_id,
        heads_per_ngram,
    )


direct_register_custom_op(
    op_name="qwen4_exp_cpu_ple_ngram_ids",
    op_func=_ple_ngram_ids,
    mutates_args=["output"],
    fake_impl=_ple_ngram_ids_fake,
    dispatch_key="CPU",
)


def ple_ngram_ids(
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
    layer_multipliers: torch.Tensor,
    ngram_heads_vocab_sizes: torch.Tensor,
    ngram_heads_offsets: torch.Tensor,
    eos_token_id: int,
    heads_per_ngram: int,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    if output is None:
        output = torch.empty(
            (input_ids.numel(), ngram_context.shape[1] * heads_per_ngram),
            dtype=torch.int64,
            device=input_ids.device,
        )
    torch.ops.vllm.qwen4_exp_cpu_ple_ngram_ids(
        input_ids,
        query_start_loc,
        ngram_context,
        layer_multipliers,
        ngram_heads_vocab_sizes,
        ngram_heads_offsets,
        output,
        eos_token_id,
        heads_per_ngram,
    )
    return output


@triton.jit
def _ple_gate_kernel(
    key_ptr,
    value_ptr,
    hidden_ptr,
    nk_ptr,
    nq_ptr,
    ncw_ptr,
    gated_ptr,
    normed_ptr,
    key_rs,
    value_rs,
    eps,
    H: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    stream = tl.program_id(1)
    lanes = tl.arange(0, BLOCK_H)
    mask = lanes < H
    offsets = stream * H + lanes
    dtype: tl.constexpr = key_ptr.dtype.element_ty

    key = tl.load(key_ptr + token * key_rs + offsets, mask=mask, other=0.0).to(
        tl.float32
    )
    query = tl.load(hidden_ptr + token * HC * H + offsets, mask=mask, other=0.0).to(
        tl.float32
    )
    norm_key = tl.load(nk_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    norm_query = tl.load(nq_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    key = (key * tl.rsqrt(tl.sum(key * key) / H + eps) * (1.0 + norm_key)).to(dtype)
    query = (query * tl.rsqrt(tl.sum(query * query) / H + eps) * (1.0 + norm_query)).to(
        dtype
    )
    products = (key.to(tl.float32) * query.to(tl.float32)).to(dtype)
    similarity = tl.sum(products.to(tl.float32)).to(dtype).to(tl.float32)
    similarity = (similarity / tl.sqrt(float(H))).to(dtype).to(tl.float32)
    sign = tl.where(similarity < 0, -1.0, 0.0)
    sign = tl.where(similarity > 0, 1.0, sign)
    magnitude = tl.sqrt(tl.maximum(tl.abs(similarity), 1e-6)).to(dtype)
    gate = tl.sigmoid(sign * magnitude).to(dtype).to(tl.float32)

    value = tl.load(value_ptr + token * value_rs + lanes, mask=mask, other=0.0).to(
        tl.float32
    )
    gated = (gate * value).to(dtype)
    gated_float = gated.to(tl.float32)
    norm_conv = tl.load(ncw_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    normalized = (
        gated_float
        * tl.rsqrt(tl.sum(gated_float * gated_float) / H + eps)
        * (1.0 + norm_conv)
    )

    tl.store(gated_ptr + token * HC * H + offsets, gated, mask=mask)
    tl.store(normed_ptr + token * HC * H + offsets, normalized, mask=mask)


def _ple_gate(
    key: torch.Tensor,
    value: torch.Tensor,
    hidden: torch.Tensor,
    norm_key_w: torch.Tensor,
    norm_query_w: torch.Tensor,
    norm_conv_w: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    tensors = (
        key,
        value,
        hidden,
        norm_key_w,
        norm_query_w,
        norm_conv_w,
    )
    _require_cpu_triton(*tensors)
    if any(tensor.device != key.device for tensor in tensors):
        raise ValueError("PLE gate tensors must share one device")
    if key.dtype != value.dtype or key.dtype != hidden.dtype:
        raise ValueError("key, value, and hidden must have the same dtype")
    if key.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("PLE gate supports BF16 and FP16 inputs")
    if key.ndim != 2 or value.ndim != 2 or hidden.shape != key.shape:
        raise ValueError("PLE gate expects matching two-dimensional activations")
    hidden_size = value.shape[1]
    if not hidden_size or key.shape[1] % hidden_size:
        raise ValueError("key and hidden must contain whole hidden-size groups")
    if key.stride(1) != 1 or value.stride(1) != 1 or not hidden.is_contiguous():
        raise ValueError("PLE gate activations must be contiguous in hidden size")
    if any(
        w.shape != (key.shape[1],) or not w.is_contiguous()
        for w in (norm_key_w, norm_query_w, norm_conv_w)
    ):
        raise ValueError(
            "PLE gate norm weights must be contiguous 1D tensors matching key width"
        )

    num_tokens = hidden.shape[0]
    hc_count = hidden.shape[1] // hidden_size
    gated = torch.empty_like(hidden)
    normalized = torch.empty_like(hidden)
    if num_tokens:
        _ple_gate_kernel[(num_tokens, hc_count)](
            key,
            value,
            hidden,
            norm_key_w,
            norm_query_w,
            norm_conv_w,
            gated,
            normalized,
            key.stride(0),
            value.stride(0),
            eps,
            H=hidden_size,
            HC=hc_count,
            BLOCK_H=triton.next_power_of_2(hidden_size),
            num_cpu_threads=0,
        )
    return gated, normalized


def _ple_gate_fake(
    key: torch.Tensor,
    value: torch.Tensor,
    hidden: torch.Tensor,
    norm_key_w: torch.Tensor,
    norm_query_w: torch.Tensor,
    norm_conv_w: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    del key, value, norm_key_w, norm_query_w, norm_conv_w, eps
    return torch.empty_like(hidden), torch.empty_like(hidden)


direct_register_custom_op(
    op_name="qwen4_exp_cpu_ple_gate",
    op_func=_ple_gate,
    mutates_args=[],
    fake_impl=_ple_gate_fake,
    dispatch_key="CPU",
)


def ple_gate(
    key: torch.Tensor,
    value: torch.Tensor,
    hidden: torch.Tensor,
    norm_key_w: torch.Tensor,
    norm_query_w: torch.Tensor,
    norm_conv_w: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.vllm.qwen4_exp_cpu_ple_gate(
        key,
        value,
        hidden,
        norm_key_w,
        norm_query_w,
        norm_conv_w,
        eps,
    )


def _launch_ple_conv(
    inputs: torch.Tensor,
    conv_output: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weights: torch.Tensor,
    state_indices: torch.Tensor,
    mode: str,
    dilation: int,
    query_start_loc: torch.Tensor | None,
    num_accepted_tokens: torch.Tensor | None,
    has_initial_states: torch.Tensor | None,
    spec_query_len: int,
    token_indices: torch.Tensor | None,
) -> None:
    token_count, channels = inputs.shape
    if token_indices is not None:
        token_count = token_indices.numel()
    kernel_size = conv_weights.shape[1]
    state_len = (kernel_size - 1) * dilation
    kernel_spec_query_len = spec_query_len if mode == "spec" else 1
    state_width = state_len + kernel_spec_query_len - 1
    if (
        conv_state.ndim != 3
        or conv_state.shape[1] != channels
        or conv_state.shape[2] < state_width
    ):
        raise ValueError(
            "conv_state must have shape [slots, channels, window], with "
            f"channels={channels} and window >= {state_width}"
        )

    if mode == "decode":
        num_reqs = token_count
        binary_search_iters = 1
        has_initial_states_arg = has_initial_states is not None
    elif mode == "spec":
        if query_start_loc is None or num_accepted_tokens is None:
            raise ValueError(
                "query_start_loc and num_accepted_tokens are required for spec decode"
            )
        num_reqs = state_indices.numel()
        binary_search_iters = max(num_reqs, 1).bit_length()
        has_initial_states_arg = False
    elif mode == "prefill":
        if query_start_loc is None or has_initial_states is None:
            raise ValueError(
                "query_start_loc and has_initial_states are required for prefill"
            )
        num_reqs = state_indices.numel()
        if token_count and num_reqs == 0:
            raise ValueError("PLE convolution tokens require at least one request")
        binary_search_iters = max(num_reqs, 1).bit_length()
        has_initial_states_arg = True
    else:
        raise ValueError(f"Unsupported short-conv mode: {mode}")

    state_bs, state_cs, state_ws = conv_state.stride()
    state_idx_stride = state_indices.stride(0)
    # Triton-CPU ignores a runtime-false mask on the scalar token-map load, so
    # pass an identity map instead of a placeholder pointer.
    token_map = (
        token_indices
        if token_indices is not None
        else torch.arange(token_count, dtype=torch.int32)
    )
    block_channels = min(256, triton.next_power_of_2(channels))
    grid_channels = triton.cdiv(channels, block_channels)
    if token_count:
        _ple_conv_kernel[(token_count, grid_channels)](
            inputs,
            conv_state,
            conv_weights,
            conv_output,
            None,
            state_indices,
            query_start_loc,
            num_accepted_tokens,
            has_initial_states,
            token_map,
            True,
            num_reqs,
            binary_search_iters,
            state_idx_stride,
            state_bs,
            state_ws,
            state_cs,
            C=channels,
            BLOCK_C=block_channels,
            STATE_LEN=state_len,
            DILATION=dilation,
            KERNEL_SIZE=kernel_size,
            SPEC_QUERY_LEN=kernel_spec_query_len,
            MODE=mode,
            HAS_INIT=has_initial_states_arg,
            NULL_STATE_ID=NULL_BLOCK_ID,
            FUSE_RESIDUAL=False,
            launch_pdl=False,
            num_cpu_threads=0,
        )
    if mode != "decode" and num_reqs:
        _ple_conv_writeback_kernel[(num_reqs, grid_channels)](
            inputs,
            conv_state,
            state_indices,
            query_start_loc,
            num_accepted_tokens,
            has_initial_states,
            token_map,
            True,
            state_idx_stride,
            state_bs,
            state_ws,
            state_cs,
            C=channels,
            BLOCK_C=block_channels,
            STATE_LEN=state_len,
            SPEC_QUERY_LEN=kernel_spec_query_len,
            STATE_WIDTH=state_width,
            MODE=mode,
            HAS_INIT=has_initial_states_arg,
            NULL_STATE_ID=NULL_BLOCK_ID,
            num_cpu_threads=0,
        )


def ple_conv(
    inputs: torch.Tensor,
    conv_output: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weights: torch.Tensor,
    state_indices: torch.Tensor,
    *,
    mode: Literal["decode", "spec", "prefill"],
    dilation: int,
    query_start_loc: torch.Tensor | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    has_initial_states: torch.Tensor | None = None,
    spec_query_len: int = 1,
    token_indices: torch.Tensor | None = None,
) -> None:
    """Write activated short-convolution output and update CPU-resident state.

    Rows keep the original token order: `token_indices` maps the logical rows
    of a mixed spec/non-spec batch back to `inputs` and `conv_output`.
    """
    _require_cpu_triton(
        *(
            tensor
            for tensor in (
                inputs,
                conv_output,
                conv_state,
                conv_weights,
                state_indices,
                query_start_loc,
                num_accepted_tokens,
                has_initial_states,
                token_indices,
            )
            if tensor is not None
        )
    )
    if inputs.ndim != 2 or conv_output.shape != inputs.shape:
        raise ValueError("inputs and conv_output must be matching 2D tensors")
    if conv_weights.ndim != 2 or conv_weights.shape[0] != inputs.shape[1]:
        raise ValueError("conv_weights must have one row per input channel")
    if not inputs.is_contiguous() or not conv_output.is_contiguous():
        raise ValueError("PLE convolution inputs and outputs must be contiguous")
    if not conv_weights.is_contiguous():
        raise ValueError("PLE convolution weights must be contiguous")
    if dilation <= 0 or conv_weights.shape[1] <= 0:
        raise ValueError("PLE convolution kernel size and dilation must be positive")
    _launch_ple_conv(
        inputs,
        conv_output,
        conv_state,
        conv_weights,
        state_indices,
        mode,
        dilation,
        query_start_loc,
        num_accepted_tokens,
        has_initial_states,
        spec_query_len,
        token_indices,
    )


__all__ = ["ple_conv", "ple_gate", "ple_ngram_ids"]
