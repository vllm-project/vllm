# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from vllm import _cpu_ops as ops
from vllm._cpu_ops import causal_conv1d_update_cpu_vec
from vllm.platforms import CpuArchEnum, current_platform
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID, PAD_SLOT_ID

if TYPE_CHECKING:
    from vllm.model_executor.layers.mamba.checkpoint import (
        MambaPrefillCheckpointMetadata,
    )

# The conv.cpp kernels use VDPBF16PS on x86 and BF16 MMLA on aarch64.
_HAS_CPP_CONV = hasattr(torch.ops._C, "causal_conv1d_fwd_cpu") and (
    torch.cpu._is_avx512_bf16_supported()
    or (
        current_platform.get_cpu_architecture() == CpuArchEnum.ARM
        and torch.cpu.get_capabilities().get("bf16", False)
    )
)


def _packed_conv_weight(weight: torch.Tensor) -> torch.Tensor:
    # Packed on every call (a few us): weight reloads write through `.data`,
    # which a cache keyed on the tensor cannot see.
    return ops.causal_conv1d_weight_pack(weight.contiguous())


def _use_cpp_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_states: torch.Tensor,
    activation: str | None,
) -> bool:
    # The kernels need width 4, 32-aligned dims, and conv_states contiguous on
    # dim (the SD layout).
    return (
        _HAS_CPP_CONV
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and conv_states.dtype == torch.bfloat16
        and (bias is None or bias.dtype == torch.bfloat16)
        and weight.shape[-1] == 4
        and weight.shape[0] % 32 == 0
        and conv_states.stride(-2) == 1
        and conv_states.stride(-1) == conv_states.shape[-2]
        and conv_states.shape[-1] == 3
        and activation in (None, "silu", "swish")
    )


def causal_conv1d_fn_cpu(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    activation: str | None = "silu",
    pad_slot_id: int = PAD_SLOT_ID,
    checkpoint: MambaPrefillCheckpointMetadata | None = None,
    **kwargs,
) -> torch.Tensor:
    """CPU implementation for causal_conv1d_fwd."""
    if isinstance(activation, bool) and activation:
        activation = "silu"
    elif isinstance(activation, bool):
        activation = None

    original_x_dtype = x.dtype
    x = x.to(conv_states.dtype)

    out = torch.empty_like(x)
    state_len = weight.shape[1] - 1
    assert activation in {None, "silu", "swish"}

    seq_begin_end_idx = [
        (int(query_start_loc[idx].item()), int(query_start_loc[idx + 1].item()))
        for idx in range(query_start_loc.shape[0] - 1)
    ]
    weight = weight.unsqueeze(1)

    for seq_idx, (bos, eos) in enumerate(seq_begin_end_idx):
        if bos == eos:
            continue

        slot = (
            int(cache_indices[seq_idx].item()) if cache_indices is not None else seq_idx
        )

        if slot == pad_slot_id:
            continue

        seq_x = x[:, bos:eos].unsqueeze(0)

        if has_initial_state is not None and bool(has_initial_state[seq_idx].item()):
            initial_state = conv_states[slot, :, :state_len].unsqueeze(0)
        else:
            initial_state = torch.zeros(
                1,
                weight.shape[0],
                state_len,
                device=seq_x.device,
                dtype=seq_x.dtype,
            )

        conv_input = torch.cat([initial_state, seq_x], dim=-1).to(weight.dtype)
        seq_out = F.conv1d(
            conv_input,
            weight,
            bias,
            padding=0,
            groups=weight.shape[0],
        )
        seq_out = seq_out[..., -seq_x.shape[-1] :].to(dtype=x.dtype)

        if activation in ("silu", "swish"):
            seq_out = F.silu(seq_out)

        out[:, bos:eos] = seq_out.squeeze(0)
        conv_states[slot, :, :state_len].copy_(conv_input[..., -state_len:].squeeze(0))
        if checkpoint is not None:
            offset = int(checkpoint.checkpoint_offsets[seq_idx])
            dest = int(checkpoint.state_indices[seq_idx])
            if offset > 0 and dest != NULL_BLOCK_ID:
                # conv_input starts with the incoming state. At offset tokens
                # its trailing convolution window therefore starts at offset.
                conv_states[dest, :, :state_len].copy_(
                    conv_input[0, :, offset : offset + state_len]
                )

    return out.to(original_x_dtype)


def causal_conv1d_update_cpu(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: bool | str | None = None,
    conv_state_indices: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    pad_slot_id: int | None = None,
    **kwargs,
) -> torch.Tensor:
    """CPU implementation for causal_conv1d_update."""
    if isinstance(activation, bool):
        activation = "silu" if activation else None

    if pad_slot_id is None:
        pad_slot_id = kwargs.get("null_block_id", NULL_BLOCK_ID)
        if pad_slot_id is None:
            pad_slot_id = NULL_BLOCK_ID

    return causal_conv1d_update_cpu_vec(
        x,
        conv_state,
        weight,
        bias,
        activation,
        conv_state_indices,
        query_start_loc,
        pad_slot_id,
    )


def causal_conv1d_fn_cpu_dispatch(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    conv_states: torch.Tensor,
    query_start_loc: torch.Tensor,
    cache_indices: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
    activation: str | None = "silu",
    pad_slot_id: int = PAD_SLOT_ID,
    **kwargs,
) -> torch.Tensor:
    """causal_conv1d_fn_cpu, using the conv.cpp kernel when it applies."""
    if isinstance(activation, bool):
        activation = "silu" if activation else None
    num_seqs = query_start_loc.numel() - 1
    if (
        x.dim() == 2
        and (cache_indices is None or cache_indices.numel() == num_seqs)
        and (has_initial_state is None or has_initial_state.numel() == num_seqs)
        and _use_cpp_conv(x, weight, bias, conv_states, activation)
    ):
        # The kernel reads x as a transposed token-major (T, dim) tensor with
        # row stride dim; .contiguous() alone keeps the stride when T == 1.
        x_tokens = x.transpose(0, 1)
        if x_tokens.stride() != (x_tokens.shape[1], 1):
            x_tokens = x_tokens.clone(memory_format=torch.contiguous_format)
        return ops.causal_conv1d_fwd_cpu(
            x=x_tokens.transpose(0, 1),
            weight=_packed_conv_weight(weight),
            bias=bias,
            conv_states=conv_states,
            query_start_loc=query_start_loc.to(torch.int32).contiguous(),
            cache_indices=(
                None
                if cache_indices is None
                else cache_indices.to(torch.int32).contiguous()
            ),
            has_initial_state=(
                None if has_initial_state is None else has_initial_state.contiguous()
            ),
            silu_activation=activation is not None,
            is_weight_packed=True,
            pad_slot_id=pad_slot_id,
        )
    return causal_conv1d_fn_cpu(
        x,
        weight,
        bias,
        conv_states,
        query_start_loc,
        cache_indices,
        has_initial_state,
        activation,
        pad_slot_id,
        **kwargs,
    )


def causal_conv1d_update_cpu_dispatch(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: bool | str | None = None,
    conv_state_indices: torch.Tensor | None = None,
    query_start_loc: torch.Tensor | None = None,
    pad_slot_id: int | None = None,
    **kwargs,
) -> torch.Tensor:
    """causal_conv1d_update_cpu, using the conv.cpp kernel when it applies."""
    if isinstance(activation, bool):
        activation = "silu" if activation else None
    null_slot = pad_slot_id
    if null_slot is None:
        null_slot = kwargs.get("null_block_id", NULL_BLOCK_ID)
    indices = conv_state_indices
    if indices is not None and indices.dim() == 2 and indices.size(1) == 1:
        indices = indices[:, 0]
    if (
        x.dim() == 2
        and kwargs.get("num_accepted_tokens") is None
        and indices is not None
        and indices.dim() == 1
        and _use_cpp_conv(x, weight, bias, conv_state, activation)
    ):
        return ops.causal_conv1d_update_cpu(
            x=x.contiguous(),
            conv_states=conv_state,
            weight=_packed_conv_weight(weight),
            bias=bias,
            silu_activation=activation is not None,
            conv_state_indices=indices.to(torch.int32).contiguous(),
            is_weight_packed=True,
            pad_slot_id=null_slot,
        )
    return causal_conv1d_update_cpu(
        x,
        conv_state,
        weight,
        bias,
        activation,
        conv_state_indices,
        query_start_loc,
        pad_slot_id,
        **kwargs,
    )


def causal_conv1d_update_torch(
    x: torch.Tensor,
    conv_state: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
) -> torch.Tensor:
    """Pure PyTorch fallback for causal_conv1d_update.
    Currently used as a fallback for Arm (aarch64) to leverage
    oneDNN/ACL F.conv1d kernels for batched decoding.
    """
    assert activation in {None, "silu", "swish"}

    _, dim, seq_len = x.shape
    state_len = conv_state.shape[-1]

    x_new = torch.cat([conv_state, x], dim=-1).to(weight.dtype)
    conv_state.copy_(x_new[:, :, -state_len:])

    out = F.conv1d(
        x_new,
        weight.unsqueeze(1),
        bias,
        padding=0,
        groups=dim,
    )[:, :, -seq_len:]
    if activation in ("silu", "swish"):
        out = F.silu(out)
    return out
