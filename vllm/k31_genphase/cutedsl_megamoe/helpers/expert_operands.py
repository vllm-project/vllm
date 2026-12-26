# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause
"""Rules of the optional per-expert operands of the inference kernels, written once.

Three ProblemDesc keys change what a kernel takes from its caller: ``fc1_bias`` and ``fc2_bias`` add one fp32 bias
operand each, and ``activation_hidden_size`` makes the input tokens narrower than the weights. A kernel that
implements them states its own facts to the functions below from its constructor, so a combination it cannot run is
refused when the kernel is built, not when it is first compiled. A kernel that does not implement them calls
``refuse_optional_expert_operands``, so the keys are never silently ignored.

"Refused" covers both what cannot work and what has never run on a GPU: a caller can rely on every combination
these functions let through.
"""

from typing import Optional

import cutlass

OPTIONAL_EXPERT_OPERAND_KEYS = ("fc1_bias", "fc2_bias", "activation_hidden_size")


def refuse_optional_expert_operands(problem_desc, kernel: str) -> None:
    """For a kernel without the bias operands and with tokens as wide as its weights."""
    for key in ("fc1_bias", "fc2_bias"):
        if problem_desc.get(key):
            raise NotImplementedError(f"{kernel} has no {key} operand.")
    width = problem_desc.get("activation_hidden_size")
    if width is not None and width != problem_desc["hidden_size"]:
        raise NotImplementedError(
            f"{kernel} takes input tokens as wide as hidden_size={problem_desc['hidden_size']}, not "
            f"activation_hidden_size={width}."
        )


def refuse_unsupported_expert_bias(
    *,
    fc1_bias: bool,
    fc2_bias: bool,
    shared_expert: bool,
    bf16_bulk_fc2_store: bool,
    per_token_activation_scale: bool = False,
    combine_dedup: bool = False,
    scores_at_fc2_epilogue: bool = False,
    internode: bool = False,
    ring_token_blocks: int = 0,
    adaptive_route: bool = False,
    token_tile_ready: bool = False,
) -> None:
    """The combinations of an expert bias a kernel refuses. ``bf16_bulk_fc2_store``: the FC2 epilogue stores BF16 rows
    with the bulk store (fc2_use_bulk, a bf16 combine format and, on the prefill kernels, token_back_mode
    'epi_warps'), the one store whose register layout the FC2 bias add is written for."""
    if not (fc1_bias or fc2_bias):
        return
    if shared_expert:
        # The routed FC1 epilogue also activates the shared tiles, which would get the routed experts' FC1 bias; the
        # shared FC2 tiles have no bias add.
        raise NotImplementedError("fc1_bias / fc2_bias are not supported together with a shared expert.")
    if internode:
        raise NotImplementedError("fc1_bias / fc2_bias have not run with the internode transfer.")
    if ring_token_blocks:
        raise NotImplementedError("fc1_bias / fc2_bias have not run with the ring workspace (ring_token_blocks).")
    if adaptive_route:
        raise NotImplementedError("fc1_bias / fc2_bias have not run with the adaptive route (adaptive_route_experts).")
    if token_tile_ready:
        # Reachable with the FC1 bias only: the token-tile return-ready has its own token-back warps, which the
        # FC2 bias excludes.
        raise NotImplementedError(
            "fc1_bias / fc2_bias have not run with token_back_ready_granularity='token_tile'."
        )
    if fc1_bias and per_token_activation_scale:
        # The per-token scale folds alpha into a multiplier that, for the second token half, exists only after the
        # transpose; the bias is added ahead of it.
        raise NotImplementedError("fc1_bias is not supported together with fc1_activation_per_token_scale.")
    if fc2_bias:
        if combine_dedup:
            raise NotImplementedError(
                "fc2_bias is not supported with combine_dedup: the dedup FC2 epilogue has no bias add."
            )
        if not bf16_bulk_fc2_store:
            raise NotImplementedError(
                "fc2_bias needs the BF16 bulk FC2 store: fc2_use_bulk, a bf16 combine format and, on the prefill "
                "kernels, token_back_mode='epi_warps'."
            )
        if scores_at_fc2_epilogue:
            raise NotImplementedError("fc2_bias is not combined with the scores applied in the FC2 epilogue.")


def check_narrow_token_width(*, activation_hidden_size: int, hidden_size: int, sf_vec_size: int) -> None:
    """Input tokens narrower than the weights: hidden_size must be the tokens' width rounded up to the K atom of the
    scale factors (four scale vectors, 4 * sf_vec_size elements). The tokens then lack less than one atom, so

    * no K tile of FC1 lies wholly outside the token operand, whose TMA fills the missing columns with zeros, and
    * the scale factors FC1 consumes for the missing columns are in the 16-byte padding of the caller's scale row
      (an atom holds four scales and a 16-byte line a multiple of four). That padding must hold finite scales.

    The same width is the absent key."""
    if activation_hidden_size == hidden_size:
        return
    if not 0 < activation_hidden_size < hidden_size:
        raise ValueError(
            f"activation_hidden_size must be in (0, hidden_size={hidden_size}], got {activation_hidden_size}."
        )
    scale_atom = 4 * sf_vec_size
    weight_width = -(-activation_hidden_size // scale_atom) * scale_atom
    if hidden_size != weight_width:
        raise ValueError(
            f"activation_hidden_size={activation_hidden_size} goes with hidden_size={weight_width} (the tokens' "
            f"width rounded up to {scale_atom} elements, four scale vectors), not with hidden_size={hidden_size}."
        )


def refuse_unsupported_narrow_tokens(
    *,
    narrow: bool,
    shared_expert: bool,
    combine_dedup: bool = False,
    internode: bool = False,
    comm_clusters: int = 0,
    ring_token_blocks: int = 0,
    token_back_mode: Optional[str] = None,
    adaptive_route: bool = False,
) -> None:
    """The combinations of ``activation_hidden_size`` narrower than ``hidden_size`` a kernel refuses. The widths
    themselves are checked by the token transfer (``check_narrow_token_width``)."""
    if not narrow:
        return
    refused = None
    if combine_dedup:
        refused = "combine_dedup (the dedup transfer moves tokens at the weights' width)"
    elif internode:
        refused = "the internode transfer"
    elif comm_clusters > 0:
        refused = "communication clusters"
    elif shared_expert:
        refused = "a shared expert (never run together)"
    elif ring_token_blocks:
        refused = "the ring workspace (never run together)"
    elif token_back_mode == "reuse_dispatch_warps":
        refused = "token_back_mode='reuse_dispatch_warps' (its staging is sized by a token row)"
    elif adaptive_route:
        refused = "the adaptive route (never run together)"
    if refused is not None:
        raise NotImplementedError(f"activation_hidden_size narrower than hidden_size is not supported with {refused}.")


def check_token_operand_width(activation, activation_hidden_size: int) -> None:
    """A prefill kernel reads token ``t`` at ``t * activation_hidden_size`` elements from the start of the operand:
    rows of that width, stored back to back. An operand whose static row width or row stride is another one (a
    slice of wider rows, say) would be read misaligned. A dynamic extent or stride is the caller's promise."""
    width = activation.shape[-1]
    if isinstance(width, int) and width != activation_hidden_size:
        raise ValueError(
            f"activation rows must be activation_hidden_size={activation_hidden_size} elements wide, got {width}."
        )
    row_stride = activation.stride[0]
    if isinstance(row_stride, int) and row_stride != activation_hidden_size:
        raise ValueError(
            f"activation rows must be stored back to back (a row stride of activation_hidden_size="
            f"{activation_hidden_size} elements), got a row stride of {row_stride}: pass contiguous rows, not a "
            "slice of wider ones."
        )


def check_expert_bias_operands(
    fc1_bias,
    fc2_bias,
    *,
    expects_fc1_bias: bool,
    expects_fc2_bias: bool,
    local_experts: int,
    fc1_rows: int,
    hidden: int,
) -> None:
    """The bias operands of a kernel call: present iff the problem has the bias, fp32, and, in every extent that is
    static, this rank's experts by the rows the epilogue indexes: the FC1 output rows (gate and up rows in the
    kernel's row order) and the kernel's hidden size."""
    for name, layer, tensor, expected, shape, shape_words in (
        ("fc1_bias", "FC1", fc1_bias, expects_fc1_bias, (local_experts, fc1_rows), "(local_experts, FC1 output rows)"),
        ("fc2_bias", "FC2", fc2_bias, expects_fc2_bias, (local_experts, hidden), "(local_experts, hidden)"),
    ):
        if expected != (tensor is not None):
            raise ValueError(
                f"{name} must be a tensor iff the problem has an {layer} bias (problem {name}={expected})."
            )
        if tensor is None:
            continue
        if tensor.element_type is not cutlass.Float32:
            raise TypeError(f"{name} must be Float32, got {tensor.element_type}.")
        # A static extent is checked on its own: a dynamic expert count does not excuse a wrong row width.
        static_mismatch = any(
            isinstance(extent, int) and extent != wanted for extent, wanted in zip(tensor.shape, shape)
        )
        if len(tensor.shape) != len(shape) or static_mismatch:
            raise ValueError(f"{name} must be {shape_words} = {shape}, got {tuple(tensor.shape)}.")
