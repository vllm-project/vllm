# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Top-k/top-p masking on CPU platforms, for both CPU model runners."""

import torch

from vllm.platforms import CpuArchEnum, current_platform

_CPU_KERNEL_ARCHS = (
    CpuArchEnum.X86,
    CpuArchEnum.ARM,
    CpuArchEnum.POWERPC,
    CpuArchEnum.S390X,
)


def apply_top_k_top_p(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
) -> torch.Tensor:
    """Apply top-k and/or top-p masking to CPU logits."""
    if p is None and k is None:
        return logits
    if current_platform.get_cpu_architecture() in _CPU_KERNEL_ARCHS:
        return apply_top_k_top_p_cpu(logits, k, p)
    return apply_top_k_top_p_pytorch(logits, k, p)


def apply_top_k_top_p_pytorch(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
) -> torch.Tensor:
    """Apply top-k and top-p masks to the logits.

    If a top-p is used, this function will sort the logits tensor,
    which can be slow for large batches.

    The logits tensor may be updated in-place.
    """
    if p is None:
        if k is None:
            return logits
        # Avoid sorting vocab for top-k only case.
        return apply_top_k_only(logits, k)

    logits_sort, logits_idx = logits.sort(dim=-1, descending=False)

    if k is not None:
        # Apply top-k.
        top_k_mask = logits_sort.size(1) - k.to(torch.long)  # shape: B
        # Get all the top_k values.
        top_k_mask = logits_sort.gather(1, top_k_mask.unsqueeze(dim=1))
        top_k_mask = logits_sort < top_k_mask
        logits_sort.masked_fill_(top_k_mask, -float("inf"))

    # Apply top-p.
    probs_sort = logits_sort.softmax(dim=-1)
    probs_sum = torch.cumsum(probs_sort, dim=-1, out=probs_sort)
    # With top-p disabled, keep finite logits even if softmax underflows.
    cutoff = torch.where(p < 1, 1 - p, -1.0)
    top_p_mask = probs_sum <= cutoff.unsqueeze(1)
    # at least one
    top_p_mask[:, -1] = False
    logits_sort.masked_fill_(top_p_mask, -float("inf"))

    # Re-sort the probabilities.
    return logits.scatter_(dim=-1, index=logits_idx, src=logits_sort)


def apply_top_k_only(logits: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Apply top-k mask to the logits without sorting the entire vocab.

    The logits tensor may be updated in-place.
    """
    no_top_k_mask = k == logits.shape[1]
    # Set non-top-k rows to 1 so that we can gather.
    k = k.masked_fill(no_top_k_mask, 1)
    max_top_k = k.max()
    # topk.values tensor has shape [batch_size, max_top_k].
    # Convert top k to 0-based index in range [0, max_top_k).
    k_index = k.sub_(1).unsqueeze(1)
    top_k_mask = logits.topk(max_top_k, dim=1).values.gather(1, k_index.long())
    # Handle non-topk rows.
    top_k_mask.masked_fill_(no_top_k_mask.unsqueeze(1), -float("inf"))
    return logits.masked_fill_(logits < top_k_mask, -float("inf"))


def apply_top_k_top_p_cpu(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
) -> torch.Tensor:
    """CPU-optimized top-k + top-p. Uses the exact C++ kernel on x86 and C++
    ternary-search kernels elsewhere."""
    from vllm._cpu_ops import cpu_topk_sampling as _cpu_topk_sampling_op
    from vllm._cpu_ops import (
        cpu_topk_topp_exact as _cpu_topk_topp_exact_op,
    )
    from vllm._cpu_ops import (
        cpu_topk_topp_sampling as _cpu_topk_topp_sampling_op,
    )
    from vllm._cpu_ops import cpu_topp_sampling as _cpu_topp_sampling_op

    if p is None and k is None:
        return logits

    if k is not None:
        # k=0 is not valid; callers use k=vocab_size to disable top-k.
        assert (k > 0).all(), (
            "k values must be > 0; use k=vocab_size to disable top-k filtering"
        )
        k = k.to(torch.int32).contiguous()

    if p is not None:
        p = p.float().contiguous()

    if current_platform.get_cpu_architecture() == CpuArchEnum.X86:
        # Masks FP32 logits in place, rows at any stride.
        logits = logits.float()
        _cpu_topk_topp_exact_op(logits, k, p)
        return logits

    if p is None:
        logits = logits.contiguous()
        _cpu_topk_sampling_op(logits, k)
        return logits

    if k is None:
        logits = logits.contiguous()
        _cpu_topp_sampling_op(logits, p)
        return logits

    # Joint k+p path.
    logits = logits.contiguous()
    _cpu_topk_topp_sampling_op(logits, k, p)
    return logits
