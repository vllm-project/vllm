# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import torch


def lora_grouped_linear(
    output_tensor: torch.Tensor,
    inputs: torch.Tensor,
    lora_a_stacked: torch.Tensor,
    lora_b_stacked: torch.Tensor,
    token_lora_mapping: torch.Tensor,
) -> None:
    """Add grouped LoRA updates in place using the batch's token mapping."""
    token_lora_indices = token_lora_mapping[: inputs.shape[0]]
    inputs_by_group = inputs.transpose(0, 1)
    output_by_group = output_tensor.transpose(0, 1)
    for slot in range(lora_a_stacked.shape[0]):
        buffer = inputs_by_group @ lora_a_stacked[slot].transpose(-2, -1)
        delta = buffer @ lora_b_stacked[slot].transpose(-2, -1)
        mask = (token_lora_indices == slot)[None, :, None]
        output_by_group.add_(torch.where(mask, delta, 0))


def sgmv_expand(
    inputs: torch.Tensor,
    lora_b_weights: torch.Tensor,
    output_tensor: torch.Tensor,
    b_seq_start_loc: torch.Tensor,
    seq_len_tensor: torch.Tensor,
    lora_indices_tensor: torch.Tensor,
    batches: int,
    max_seq_length: int,
    token_nums: int,
    add_inputs: bool = False,
):
    exploded_indices = torch.repeat_interleave(lora_indices_tensor, seq_len_tensor)

    bgmv_expand(inputs, lora_b_weights, output_tensor, exploded_indices, add_inputs)


def bgmv_expand(
    inputs: torch.Tensor,
    lora_b_weights: torch.Tensor,
    output_tensor: torch.Tensor,
    lora_indices_tensor: torch.Tensor,
    add_inputs: bool = True,
):
    # -1 means "no LoRA for this row". There is no dedicated null slot in
    # lora_b_weights, so gathering with -1 would alias the last real LoRA
    # slot via negative indexing; skip those rows instead.
    valid_mask = lora_indices_tensor >= 0
    if not valid_mask.any():
        return
    all_valid = bool(valid_mask.all())
    valid_inputs = inputs if all_valid else inputs[valid_mask]
    valid_indices = (
        lora_indices_tensor if all_valid else lora_indices_tensor[valid_mask]
    )

    selected_loras = lora_b_weights[valid_indices].to(dtype=output_tensor.dtype)
    if len(selected_loras.shape) == 4:
        selected_loras = selected_loras.squeeze(dim=1)
    valid_inputs = valid_inputs.to(dtype=output_tensor.dtype)
    outputs = torch.einsum("bi, boi -> bo", valid_inputs, selected_loras)

    # LoRA adapter and model may add different amounts of padding to output
    common_len = min(outputs.shape[1], output_tensor.shape[1])

    if all_valid:
        limit = output_tensor.shape[0]
        if outputs.shape[0] == 1 and output_tensor.shape[0] != 1:
            limit = 1
        if add_inputs:
            output_tensor[:, :common_len] += outputs[:limit, :common_len]
        else:
            output_tensor[:, :common_len] = outputs[:limit, :common_len]
    else:
        # valid_mask selects exactly outputs.shape[0] rows, so this is
        # always a 1:1 row correspondence — the broadcast case above
        # doesn't apply here.
        if add_inputs:
            output_tensor[valid_mask, :common_len] += outputs[:, :common_len]
        else:
            output_tensor[valid_mask, :common_len] = outputs[:, :common_len]


def sgmv_shrink(
    inputs: torch.Tensor,
    lora_a_weights: torch.Tensor,
    output_tensor: torch.Tensor,
    b_seq_start_loc: torch.Tensor,
    seq_len_tensor: torch.Tensor,
    lora_indices_tensor: torch.Tensor,
    batches: int,
    max_seq_length: int,
    token_nums: int,
    scaling: float,
):
    exploded_indices = torch.repeat_interleave(lora_indices_tensor, seq_len_tensor)

    bgmv_shrink(inputs, lora_a_weights, output_tensor, exploded_indices, scaling)


def bgmv_shrink(
    inputs: torch.Tensor,
    lora_b_weights: torch.Tensor,
    output_tensor: torch.Tensor,
    lora_indices_tensor: torch.Tensor,
    scaling: float = 1.0,
):
    # -1 means "no LoRA for this row" — see bgmv_expand for why this must
    # be skipped rather than gathered.
    valid_mask = lora_indices_tensor >= 0
    if not valid_mask.any():
        return
    all_valid = bool(valid_mask.all())
    valid_inputs = inputs if all_valid else inputs[valid_mask]
    valid_indices = (
        lora_indices_tensor if all_valid else lora_indices_tensor[valid_mask]
    )

    selected_loras = lora_b_weights[valid_indices].to(dtype=output_tensor.dtype)
    if len(selected_loras.shape) == 4:
        selected_loras = selected_loras.squeeze(dim=1)
    valid_inputs = valid_inputs.to(dtype=output_tensor.dtype)
    outputs = torch.einsum("bi, boi -> bo", valid_inputs, selected_loras)

    if all_valid:
        output_tensor[:, : outputs.shape[1]] = scaling * outputs[:]
    else:
        output_tensor[valid_mask, : outputs.shape[1]] = scaling * outputs[:]


def sgmv_expand_slice(
    inputs: torch.Tensor,
    lora_b_weights: torch.Tensor,
    output_tensor: torch.Tensor,
    b_seq_start_loc: torch.Tensor,
    seq_len_tensor: torch.Tensor,
    lora_indices_tensor: torch.Tensor,
    batches: int,
    max_seq_length: int,
    token_nums: int,
    slice_offset: int,
    slice_size: int,
    add_inputs: bool = False,
):
    exploded_indices = torch.repeat_interleave(lora_indices_tensor, seq_len_tensor)

    bgmv_expand_slice(
        inputs,
        lora_b_weights,
        output_tensor,
        exploded_indices,
        slice_offset,
        slice_size,
        add_inputs,
    )


def bgmv_expand_slice(
    inputs: torch.Tensor,
    lora_b_weights: torch.Tensor,
    output_tensor: torch.Tensor,
    lora_indices_tensor: torch.Tensor,
    slice_offset: int,
    slice_size: int,
    add_inputs: bool = True,
):
    # -1 means "no LoRA for this row" — see bgmv_expand for why this must
    # be skipped rather than gathered.
    valid_mask = lora_indices_tensor >= 0
    if not valid_mask.any():
        return
    all_valid = bool(valid_mask.all())
    valid_inputs = inputs if all_valid else inputs[valid_mask]
    valid_indices = (
        lora_indices_tensor if all_valid else lora_indices_tensor[valid_mask]
    )

    selected_loras = lora_b_weights[valid_indices].to(dtype=output_tensor.dtype)
    valid_inputs = valid_inputs.to(dtype=output_tensor.dtype)
    if len(selected_loras.shape) == 4:
        selected_loras = selected_loras.squeeze(dim=1)
    outputs = torch.einsum("bi, boi -> bo", valid_inputs, selected_loras)

    if all_valid:
        if add_inputs:
            output_tensor[:, slice_offset : slice_offset + slice_size] += outputs[:]
        else:
            output_tensor[:, slice_offset : slice_offset + slice_size] = outputs[:]
    else:
        if add_inputs:
            output_tensor[valid_mask, slice_offset : slice_offset + slice_size] += (
                outputs[:]
            )
        else:
            output_tensor[valid_mask, slice_offset : slice_offset + slice_size] = (
                outputs[:]
            )
