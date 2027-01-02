# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Output contract between a MoE layer and a consumer that fuses its tail."""

from dataclasses import dataclass

import torch

from vllm.triton_utils import HAS_TRITON, tl, triton


@dataclass(slots=True)
class UnfinalizedMoEOutput:
    """Unfinalized output of a MoE kernel.

    Kernels that can stop after GEMM2 (the TRTLLM-Gen `do_finalize=False` path)
    hand back their permuted, unweighted output plus the routing weights and the
    permute map, so that the top-k reduction can be fused with whatever follows
    -- the shared-expert add and the tensor-parallel all-reduce -- instead of
    running as its own kernel.

    The buffers are consumed as-is by the fused kernels, which index
    `gemm2_permuted` by row: it must be densely packed at `hidden_dim`, and
    its row count (an autotuner-dependent padded value) is never referenced.
    """

    # [num_permuted_rows, hidden_dim] permuted, unweighted GEMM2 output.
    gemm2_permuted: torch.Tensor
    # [num_tokens, top_k] routing weights, in the activation dtype when the
    # kernel routed itself and in the router's dtype for modular experts --
    # consumers index them as such, and a buffer typed wider than its contents
    # reads as garbage. These already carry routed_scaling_factor for routing
    # methods that fold it in.
    expert_weights: torch.Tensor
    # [num_tokens, top_k] int32 permute map; -1 = expert not local to this rank.
    expanded_idx_to_permuted_idx: torch.Tensor
    # Row t * top_k + k holds route (t, k): the permute map is the identity apart
    # from its -1 slots, and the row count is num_tokens * top_k on every rank.
    route_major: bool = False
    # [num_tokens, top_k] global expert ids, for consumers that treat routes
    # per expert. Only set by experts that pass them on.
    topk_ids: torch.Tensor | None = None


def route_major_moe_output(
    routes: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor | None,
) -> UnfinalizedMoEOutput:
    """Wrap one-row-per-route GEMM2 output; remote and padding routes
    (`topk_ids < 0`) map to `-1`."""
    num_tokens, top_k = topk_ids.shape
    permuted_idx = torch.arange(
        num_tokens * top_k, dtype=torch.int32, device=routes.device
    ).view(num_tokens, top_k)
    return UnfinalizedMoEOutput(
        gemm2_permuted=routes.view(num_tokens * top_k, routes.shape[-1]),
        expert_weights=topk_weights,
        expanded_idx_to_permuted_idx=permuted_idx.masked_fill(
            _skipped_routes(topk_ids, expert_map), -1
        ),
        route_major=True,
        topk_ids=topk_ids,
    )


@triton.jit
def _mask_permuted_idx_kernel(
    permuted_ptr,
    topk_ids_ptr,
    expert_map_ptr,
    out_ptr,
    n_elements,
    HAS_EXPERT_MAP: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """`out = permuted`, with -1 where the route's expert id is negative
    (padding) or maps to a negative slot in `expert_map` (another rank's)."""
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_elements
    eid = tl.load(topk_ids_ptr + offs, mask=mask, other=-1)
    idx = tl.load(permuted_ptr + offs, mask=mask, other=-1)
    valid = eid >= 0
    if HAS_EXPERT_MAP:
        local_eid = tl.load(expert_map_ptr + eid, mask=mask & valid, other=-1)
        valid = valid & (local_eid >= 0)
    tl.store(out_ptr + offs, tl.where(valid, idx, -1), mask=mask)


def permuted_moe_output(
    rows: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor | None,
    permuted_idx: torch.Tensor,
) -> UnfinalizedMoEOutput:
    """Wrap expert-sorted GEMM2 output, where `permuted_idx` holds the row of
    each route; remote and padding routes map to `-1`."""
    idx = permuted_idx.view(topk_ids.shape)
    n = idx.numel()
    if (
        HAS_TRITON
        and n > 0
        and idx.is_cuda
        and idx.is_contiguous()
        and topk_ids.is_contiguous()
        and (expert_map is None or expert_map.is_contiguous())
    ):
        # One launch for what `masked_fill(_skipped_routes(...))` does in
        # eight, which a decode step of a few rows pays in every MoE layer.
        masked = torch.empty_like(idx)
        _mask_permuted_idx_kernel[(triton.cdiv(n, 256),)](
            idx,
            topk_ids,
            topk_ids if expert_map is None else expert_map,
            masked,
            n,
            HAS_EXPERT_MAP=expert_map is not None,
            BLOCK=256,
            num_warps=4,
        )
    else:
        masked = idx.masked_fill(_skipped_routes(topk_ids, expert_map), -1)
    return UnfinalizedMoEOutput(
        gemm2_permuted=rows,
        expert_weights=topk_weights,
        expanded_idx_to_permuted_idx=masked,
        topk_ids=topk_ids,
    )


def _skipped_routes(
    topk_ids: torch.Tensor, expert_map: torch.Tensor | None
) -> torch.Tensor:
    skipped = topk_ids < 0
    if expert_map is not None:
        skipped |= expert_map[topk_ids.clamp(min=0)] < 0
    return skipped


def convert_flashinfer_moe_output(
    flashinfer_output: torch.Tensor | list[torch.Tensor],
    *,
    do_finalize: bool,
    num_tokens: int,
    top_k: int,
    finalized_output: torch.Tensor | None = None,
) -> torch.Tensor | UnfinalizedMoEOutput:
    """Normalize the two FlashInfer TRTLLM MoE return layouts.

    Args:
        flashinfer_output: Tensor returned by the FlashInfer BF16 wrapper's
            legacy finalized path, or its mode-dependent tensor list.
        do_finalize: Whether FlashInfer ran its top-k finalize step.
        num_tokens: Number of input tokens.
        top_k: Number of routed experts per token.
        finalized_output: Optional destination passed to FlashInfer's `output`
            argument.

    Returns:
        A finalized tensor or the structured deferred-finalize output.

    Raises:
        ValueError: If FlashInfer returns an unexpected layout.

    """
    if num_tokens < 0:
        raise ValueError("num_tokens must be non-negative.")
    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    if do_finalize:
        if isinstance(flashinfer_output, torch.Tensor):
            returned_output = flashinfer_output
        elif len(flashinfer_output) == 1 and isinstance(
            flashinfer_output[0], torch.Tensor
        ):
            returned_output = flashinfer_output[0]
        else:
            raise ValueError(
                "Finalized FlashInfer MoE output must contain exactly one tensor."
            )
        if finalized_output is not None and (
            returned_output.shape != finalized_output.shape
            or returned_output.dtype != finalized_output.dtype
            or returned_output.device != finalized_output.device
            or returned_output.data_ptr() != finalized_output.data_ptr()
        ):
            raise ValueError(
                "Finalized FlashInfer MoE output must alias the provided destination."
            )
        return returned_output

    if finalized_output is not None:
        raise ValueError("Deferred FlashInfer MoE output cannot have a destination.")
    if isinstance(flashinfer_output, torch.Tensor) or len(flashinfer_output) != 3:
        raise ValueError(
            "Deferred FlashInfer MoE output must contain GEMM2 output, routing "
            "weights, and a permutation map."
        )
    gemm2_permuted, expert_weights, expanded_idx = flashinfer_output
    if gemm2_permuted.ndim != 2:
        raise ValueError("Deferred FlashInfer GEMM2 output must be rank-2.")
    if expanded_idx.dtype != torch.int32:
        raise ValueError("Deferred FlashInfer permutation map must use int32.")
    expected_routes = num_tokens * top_k
    if expert_weights.numel() != expected_routes:
        raise ValueError(
            "Deferred FlashInfer routing weights must contain "
            f"num_tokens * top_k ({expected_routes}) elements."
        )
    if expanded_idx.numel() != expected_routes:
        raise ValueError(
            "Deferred FlashInfer permutation map must contain "
            f"num_tokens * top_k ({expected_routes}) elements."
        )
    if not (gemm2_permuted.device == expert_weights.device == expanded_idx.device):
        raise ValueError("Deferred FlashInfer outputs must share a device.")
    if not all(
        output.is_contiguous()
        for output in (gemm2_permuted, expert_weights, expanded_idx)
    ):
        raise ValueError("Deferred FlashInfer outputs must be contiguous.")
    return UnfinalizedMoEOutput(
        gemm2_permuted=gemm2_permuted,
        expert_weights=expert_weights.view(num_tokens, top_k),
        expanded_idx_to_permuted_idx=expanded_idx.view(num_tokens, top_k),
    )


@dataclass(slots=True)
class MoEOutput:
    """A MoE layer's output with its final reduction still open.

    Returned by layers whose MoE runs un-reduced (`reduce_results=False`) so
    that the consumer -- typically the next layer's RMSNorm -- can fuse the
    tensor-parallel all-reduce into itself instead of paying for a standalone
    one. Keeping the shared-expert output and the routed scale separate leaves
    that reduction the consumer's to schedule; when the routed output is still
    unfinalized, the top-k reduction is open too and can fold into the same
    kernel.

    Producers only leave the routed output unfinalized when a fused consumer can
    actually take that form -- the token ceiling and topology support are theirs
    to check -- so an `UnfinalizedMoEOutput` here means the fused path applies,
    and a consumer need not re-derive that.
    """

    # Un-reduced routed output, either finalized or not.
    routed: torch.Tensor | UnfinalizedMoEOutput
    # Un-reduced shared-expert output, folded in by whoever finalizes.
    shared_output: torch.Tensor | None = None
    # Applied to the routed sum before the shared add. Already folded into the
    # routing weights for methods that do so, in which case this is 1.0.
    routed_scaling_factor: float = 1.0
