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
    """Mask logits in place, preferring lower token IDs at equal scores."""
    if p is None:
        return logits if k is None else apply_top_k_only(logits, k)
    if logits.numel() == 0:
        return logits

    # Only the cutoff score and its tie budget matter. Avoid a stable CPU sort.
    batch, vocab = logits.shape
    logits.nan_to_num_(nan=-torch.inf, posinf=torch.inf, neginf=-torch.inf)
    values = logits.sort(dim=1).values
    if k is None:
        start = None
        cdf = values.softmax(dim=1)
    else:
        start = (vocab - k.long()).clamp_min_(0).unsqueeze(1)
        ranks = torch.arange(vocab, device=logits.device)
        cdf = values.masked_fill(ranks < start, -torch.inf)
        torch.softmax(cdf, dim=1, out=cdf)
    torch.cumsum(cdf, dim=1, out=cdf)

    # Discard mass <= 1-p, except when p=1 or the softmax is undefined.
    threshold = torch.where(p < 1, 1 - p, -1.0).expand(batch).unsqueeze(1)
    cut = torch.searchsorted(cdf, threshold.contiguous(), right=True)
    cut.clamp_max_(vocab - 1).masked_fill_(cdf[:, -1:].isnan(), 0)
    if start is not None:
        cut = torch.maximum(cut, start)
    cutoff = values.gather(1, cut)
    logits.masked_fill_(logits < cutoff, -torch.inf)

    previous = values.gather(1, (cut - 1).clamp_min_(0))
    split = (cut > 0) & (previous == cutoff) & (cutoff > -torch.inf)
    if split.any():
        keep = torch.searchsorted(values.contiguous(), cutoff, right=True) - cut
        _mask_excess_ties(logits, cutoff, keep, split)
    return logits


def _mask_excess_ties(
    logits: torch.Tensor, cutoff: torch.Tensor, keep: torch.Tensor, split: torch.Tensor
) -> None:
    # Avoid a batch-wide prefix sum when only a few rows need tie breaking.
    # For dense ties, ranking in place saves the copy out and back.
    rows = split.nonzero(as_tuple=True)[0]
    scores = logits
    if 2 * rows.numel() < logits.shape[0]:
        scores = logits.index_select(0, rows)
        cutoff = cutoff[rows]
        keep = keep[rows]
    tied = scores == cutoff
    rank = tied.cumsum(dim=1, dtype=torch.int32)
    scores.masked_fill_(tied & (rank > keep.int()), -torch.inf)
    if scores is not logits:
        logits.index_copy_(0, rows, scores)


def apply_top_k_only(logits: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Keep the first k scores in descending score, ascending token ID order."""
    logits.nan_to_num_(nan=-torch.inf, posinf=torch.inf, neginf=-torch.inf)
    batch, vocab = logits.shape
    if logits.numel() == 0 or vocab == 1:
        return logits

    k = k.long().expand(batch).unsqueeze(1)
    disabled = k >= vocab
    k = k.masked_fill(disabled, 1)
    # A few extra candidates usually capture the entire boundary tie.
    width = min(vocab, int(k.max()) + 16)
    values, ids = logits.topk(width, dim=1)
    cutoff = values.gather(1, k - 1)
    cutoff.masked_fill_(disabled, -torch.inf)
    logits.masked_fill_(logits < cutoff, -torch.inf)
    split = (values.gather(1, k) == cutoff) & (cutoff > -torch.inf)
    if not split.any():
        return logits

    keep = k - (values > cutoff).sum(dim=1, keepdim=True)
    if width < vocab and (split & (values[:, -1:] == cutoff)).any():
        # The window may omit lower token IDs. Rank ties across the full row.
        _mask_excess_ties(logits, cutoff, keep, split)
        return logits

    tied_ids = ids.masked_fill((values != cutoff) | ~split, vocab).sort(dim=1).values
    drop = (tied_ids < vocab) & (torch.arange(width, device=logits.device) >= keep)
    rows, slots = drop.nonzero(as_tuple=True)
    logits[rows, tied_ids[rows, slots]] = -torch.inf
    return logits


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
