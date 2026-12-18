# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING

import torch

from vllm import envs
from vllm.config.model import PROCESSED_LOGPROBS_MODES, LogprobsMode
from vllm.logger import init_logger
from vllm.platforms import CpuArchEnum, current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.triton_utils import HAS_TRITON
from vllm.utils.flashinfer import has_flashinfer

if HAS_TRITON:
    from vllm.v1.sample.ops import topk_topp_triton

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


def register_top_k_top_p_warmups() -> None:
    """Register every native accelerator sampling kernel used at runtime."""
    if HAS_TRITON:
        topk_topp_triton.register_warmups()


def maybe_reserve_topk_topp_workspace(
    vllm_config: "VllmConfig", device: torch.device, vocab_size: int
) -> None:
    """Spec-decode verification filters 1 + K rows per request, more than the dummy
    sampler run does, so allocate the Triton filter's workspace for them while
    memory profiling counts it."""
    if not HAS_TRITON:
        return
    if not topk_topp_triton.is_supported(vocab_size):
        return
    spec = vllm_config.speculative_config
    if spec is None:
        return
    scheduler = vllm_config.scheduler_config
    rows_per_req = 1 + spec.num_speculative_tokens
    rows = min(scheduler.max_num_batched_tokens, scheduler.max_num_seqs * rows_per_req)
    topk_topp_triton.reserve_workspace(device, rows, vocab_size)


def _flashinfer_jit_unsupported_reason(capability: DeviceCapability) -> str | None:
    """Return why FlashInfer JIT codegen cannot target the current GPU, or
    None if it can.

    FlashInfer swallows arch-detection errors when building its compilation
    context (e.g. SM 12.x with a CUDA toolkit older than 12.9), leaving an
    empty target-arch set that makes every JIT spec fail with a misleading
    "requires sm75 or higher" error at first use — killing the engine during
    startup profiling (https://github.com/vllm-project/vllm/issues/42393).
    """
    try:
        from flashinfer.jit.core import check_cuda_arch
    except ImportError:
        return None
    try:
        check_cuda_arch()
        return None
    except RuntimeError as e:
        reason = str(e)
    try:
        # Re-derive the real error that FlashInfer swallowed during arch
        # detection, e.g. "SM 12.x requires CUDA >= 12.9".
        from flashinfer.compilation_context import CompilationContext

        CompilationContext._normalize_cuda_arch(capability.major, capability.minor)
    except RuntimeError as e:
        reason = str(e)
    except Exception:
        # FlashInfer internals changed; keep the original error message.
        pass
    return reason


def flashinfer_sampler_supported() -> bool:
    """Decide whether FlashInfer's top-p/top-k sampler can be used.

    Returns False (with appropriate logging) when `VLLM_USE_FLASHINFER_SAMPLER`
    is 0, when the platform isn't CUDA, when the GPU's compute capability is
    unsupported, when the GPU has 16 or fewer SMs, or when FlashInfer cannot
    JIT-compile for the current GPU/CUDA toolchain. Raises `RuntimeError` if
    the user explicitly opted in via the env var but FlashInfer is unavailable.

    Assumes flashinfer is installed, as guaranteed by `requirements/cuda.txt`;
    otherwise importing the FlashInfer backend below raises `ImportError`.

    Note: callers must additionally ensure `logprobs_mode` doesn't require
    post-top-k/top-p logits/logprobs for any request whose logprobs will be
    returned in this step, since FlashInfer doesn't expose those.
    """
    if not current_platform.is_cuda():
        return False
    if not envs.VLLM_USE_FLASHINFER_SAMPLER:
        logger.info_once(
            "FlashInfer top-p/top-k sampling disabled via "
            "VLLM_USE_FLASHINFER_SAMPLER=0."
        )
        return False
    from vllm.v1.attention.backends.flashinfer import FlashInferBackend

    capability = current_platform.get_device_capability()
    assert capability is not None
    unsupported_reason: str | None = None
    if not has_flashinfer():
        unsupported_reason = "FlashInfer kernels are disabled"
    elif not FlashInferBackend.supports_compute_capability(capability):
        unsupported_reason = (
            f"unsupported compute capability {capability.as_version_str()}"
        )
    elif (
        num_sms := current_platform.num_compute_units(
            torch.accelerator.current_device_index()
        )
    ) <= 16:
        # FlashInfer 0.7+ rejects multi-CTA top-k masking on <=16 SMs because
        # its cross-CTA software barrier cannot guarantee forward progress.
        unsupported_reason = (
            f"top-k masking requires more than 16 SMs; device has {num_sms}"
        )
    else:
        unsupported_reason = _flashinfer_jit_unsupported_reason(capability)

    if unsupported_reason is None:
        logger.info_once("Using FlashInfer for top-p & top-k sampling.", scope="global")
        return True
    if envs.is_set("VLLM_USE_FLASHINFER_SAMPLER"):
        raise RuntimeError(
            f"FlashInfer top-p/top-k sampling unavailable: {unsupported_reason}. "
            "Unset VLLM_USE_FLASHINFER_SAMPLER=1."
        )
    logger.warning_once(
        "FlashInfer top-p/top-k sampling unavailable: %s; falling back. "
        "Set VLLM_USE_FLASHINFER_SAMPLER=0 to silence.",
        unsupported_reason,
    )
    return False


def xpu_sampler_supported() -> bool:
    """Decide whether the fused XPU top-k/top-p sampler kernel can be used.

    Returns False (with appropriate logging) when the platform isn't XPU, when
    `VLLM_XPU_USE_SAMPLER_KERNEL` is 0.

    Note: callers must additionally ensure no request needs a per-request seed
    or greedy sampling, since the kernel draws from the device's default
    generator and always samples randomly.
    """
    if not current_platform.is_xpu():
        return False
    if not envs.VLLM_XPU_USE_SAMPLER_KERNEL:
        logger.info_once(
            "Fused XPU top-p/top-k sampling disabled via VLLM_XPU_USE_SAMPLER_KERNEL=0."
        )
        return False

    logger.info_once("Using the fused XPU kernel for top-p & top-k sampling.")
    return True


def xpu_sample(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    logprobs_mode: LogprobsMode = "raw_logprobs",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Sample from the logits using the fused XPU top-k/top-p kernel.

    Statistically equivalent to top-k/top-p filtering followed by weighted random
    sampling, but avoids sorting the vocab and never materializes the probability
    tensor. The noise comes from the
    device's default generator, so per-request generators aren't supported.

    Returns the sampled token ids and, for processed logprobs modes, the
    post-top-k/top-p logits (or logprobs); otherwise None.
    """
    logits = logits.to(dtype=torch.float32).contiguous()
    sampled = torch.empty(logits.shape[0], dtype=torch.int64, device=logits.device)
    logits_to_return = (
        torch.empty_like(logits) if logprobs_mode in PROCESSED_LOGPROBS_MODES else None
    )

    generator = torch.xpu.default_generators[logits.device.index]
    state = generator.get_state()
    seed, offset = state.view(torch.int64).tolist()
    seeds = torch.tensor([seed, offset], dtype=torch.int64, device="cpu")
    # The XPU kernel expects k as int64 (Long), but the input batch
    # stores top_k as int32. Cast here to avoid dtype mismatch.
    if k is not None:
        k = k.to(torch.int64)
    torch.ops.vllm.xpu_topk_topp_sampler(
        sampled, logits_to_return, logits, k, p, logprobs_mode, seeds
    )
    # The custom XPU sampler kernel consumes RNG values internally, so advance
    # the default generator's offset to keep future draws deterministic.
    # pytorch: offset must be multiple of 4
    offset = (offset + logits.numel() + 3) // 4 * 4
    state.view(torch.int64)[1] = offset
    generator.set_state(state)
    return sampled, logits_to_return


def apply_top_k_top_p(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
) -> torch.Tensor:
    """Apply top-k and/or top-p masking to logits."""
    if p is None and k is None:
        return logits

    if HAS_TRITON and topk_topp_triton.is_supported(logits.shape[-1]):
        return topk_topp_triton.apply_top_k_top_p_triton(logits, k, p)

    if current_platform.is_cpu() and current_platform.get_cpu_architecture() in (
        CpuArchEnum.X86,
        CpuArchEnum.ARM,
        CpuArchEnum.POWERPC,
        CpuArchEnum.S390X,
    ):
        return apply_top_k_top_p_cpu(logits, k, p)

    is_cpu = current_platform.is_cpu()
    return apply_top_k_top_p_pytorch(logits, k, p, allow_cpu_sync=is_cpu)


def apply_top_k_top_p_pytorch(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    allow_cpu_sync: bool = False,
) -> torch.Tensor:
    """Apply top-k and top-p masks to the logits.

    If a top-p is used, this function will sort the logits tensor,
    which can be slow for large batches.

    Exact ties favor lower token IDs. The logits tensor may be updated in-place.
    """
    if p is None:
        if k is None:
            return logits

        if allow_cpu_sync:
            # Avoid sorting vocab for top-k only case.
            return apply_top_k_only(logits, k)

    if logits.numel() == 0:
        return logits

    if p is not None and logits.device.type == "cpu":
        return _apply_top_p_cpu(logits, k, p)

    # NaN ranks ahead of finite logits in descending sort and poisons softmax.
    logits.nan_to_num_(nan=-torch.inf, posinf=torch.inf, neginf=-torch.inf)
    # Stable descending order puts lower token IDs first at each score.
    values, indices = logits.sort(dim=-1, descending=True, stable=True)
    if k is not None:
        values.masked_fill_(
            torch.arange(logits.shape[1], device=logits.device)
            >= k.long().unsqueeze(1),
            -torch.inf,
        )

    if p is not None:
        # Keep the existing ascending softmax and cumsum for low-probability tails.
        # A negative threshold disables top-p even when the tail underflows to zero.
        p = p.unsqueeze(1)
        threshold = torch.where(p < 1, 1 - p, -1.0)
        torch.softmax(values.flip((-1,)), dim=-1, out=logits)
        torch.cumsum(logits, dim=-1, out=logits)
        discard = logits <= threshold
        discard[:, -1] = False
        values.masked_fill_(discard.flip((-1,)), -torch.inf)

    return logits.scatter_(dim=-1, index=indices, src=values)


def _apply_top_p_cpu(
    logits: torch.Tensor, k: torch.Tensor | None, p: torch.Tensor
) -> torch.Tensor:
    """Filter from the final cutoff, resolving only exact cutoff ties by ID."""
    rows, vocab = logits.shape
    values = logits.sort(dim=-1).values
    # NaNs sort last on CPU. Keep the common case to a single vocabulary sort.
    if values[:, -1].isnan().any():
        logits.masked_fill_(logits.isnan(), -torch.inf)
        values = logits.sort(dim=-1).values

    if k is None:
        topk_start = None
        cdf = values.softmax(dim=-1)
    else:
        topk_start = (vocab - k.long()).clamp_min_(0).view(-1, 1)
        cdf = values.masked_fill(
            torch.arange(vocab, device=logits.device) < topk_start, -torch.inf
        )
        torch.softmax(cdf, dim=-1, out=cdf)
    torch.cumsum(cdf, dim=-1, out=cdf)
    threshold = torch.where(p < 1, 1 - p, -1).expand(rows).reshape(-1, 1)
    # Right insertion preserves the original "discard cumulative mass <= 1-p"
    # rule. NaN mass (e.g. +inf logits) leaves top-p filtering disabled.
    cut = torch.searchsorted(cdf, threshold.contiguous(), right=True)
    cut.clamp_max_(vocab - 1).masked_fill_(cdf[:, -1:].isnan(), 0)
    if topk_start is not None:
        cut = torch.maximum(cut, topk_start)
    cutoff = values.gather(1, cut)
    logits.masked_fill_(logits < cutoff, -torch.inf)

    previous = values.gather(1, (cut - 1).clamp_min_(0))
    split = (cut > 0) & (previous == cutoff) & (cutoff > -torch.inf)
    split_rows = split.squeeze(1).nonzero(as_tuple=True)[0]
    if split_rows.numel():
        stop = torch.searchsorted(values.contiguous(), cutoff, right=True)
        keep = (stop - cut).index_select(0, split_rows)
        row_logits = logits.index_select(0, split_rows)
        tied = row_logits == cutoff.index_select(0, split_rows)
        tie_rank = tied.cumsum(dim=1, dtype=torch.int32)
        row_logits.masked_fill_(tied & (tie_rank > keep), -torch.inf)
        logits.index_copy_(0, split_rows, row_logits)
    return logits


def apply_top_k_only(logits: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Apply top-k mask to the logits.

    This implementation doesn't involve sorting the entire vocab.
    Note however that it involves a GPU->CPU sync which can be detrimental for
    async scheduling performance.

    Exact ties favor lower token IDs. The logits tensor may be updated in-place.
    """
    vocab_size = logits.shape[1]
    if logits.numel() == 0:
        return logits
    k = k.expand(logits.shape[0])
    no_top_k_mask = k >= vocab_size
    # Set non-top-k rows to 1 so that we can gather.
    k = k.masked_fill(no_top_k_mask, 1)
    if logits.device.type != "cpu":
        logits.nan_to_num_(nan=-torch.inf, posinf=torch.inf, neginf=-torch.inf)
        max_top_k = k.max()
        topk_values = logits.topk(max_top_k, dim=1).values
        cutoff = topk_values.gather(1, (k - 1).long().unsqueeze(1))
        num_above = (topk_values > cutoff).sum(dim=1, keepdim=True)
        num_ties_to_keep = k.unsqueeze(1) - num_above
        cutoff.masked_fill_(no_top_k_mask.unsqueeze(1), -float("inf"))
        tied = logits == cutoff
        tie_rank = tied.cumsum(dim=1, dtype=torch.int32)
        mask = (logits < cutoff) | (tied & (tie_rank > num_ties_to_keep))
        return logits.masked_fill_(mask, -float("inf"))

    max_k = int(k.max())
    window = min(vocab_size, max_k + min(max(16, max_k // 2), 256))
    topk_values, topk_indices = logits.topk(window, dim=1)
    # CPU topk sorts NaN first. Only rescan the vocabulary if a row has one.
    if topk_values[:, 0].isnan().any():
        logits.masked_fill_(logits.isnan(), -torch.inf)
        topk_values, topk_indices = logits.topk(window, dim=1)
    cutoff = topk_values.gather(1, (k - 1).long().unsqueeze(1))
    next_val = topk_values.gather(1, k.clamp_max(window - 1).long().unsqueeze(1))
    split_ties = (
        (cutoff == next_val) & (cutoff > -float("inf")) & ~no_top_k_mask.unsqueeze(1)
    ).squeeze(1)
    cutoff.masked_fill_(no_top_k_mask.unsqueeze(1), -float("inf"))
    if not split_ties.any():
        return logits.masked_fill_(logits < cutoff, -float("inf"))

    num_ties_to_keep = k.unsqueeze(1) - (topk_values > cutoff).sum(dim=1, keepdim=True)
    rows = split_ties.nonzero(as_tuple=True)[0]
    row_cutoff = cutoff.index_select(0, rows)
    vals = topk_values.index_select(0, rows)
    # When the window holds every cutoff tie, mask only the excess higher IDs.
    if window == vocab_size or bool((vals[:, -1] < row_cutoff[:, 0]).all()):
        logits.masked_fill_(logits < cutoff, -float("inf"))
        ids = topk_indices.index_select(0, rows).masked_fill(
            vals != row_cutoff, vocab_size
        )
        sorted_ids = ids.sort(dim=1).values
        drop = (
            torch.arange(window, device=logits.device)
            >= num_ties_to_keep.index_select(0, rows)
        ) & (sorted_ids < vocab_size)
        grid = rows.unsqueeze(1).expand_as(sorted_ids)
        logits[grid[drop], sorted_ids[drop]] = -float("inf")
        return logits

    # Otherwise, the top-k ties bound a prefix containing enough lower-ID ties.
    in_top_k = torch.arange(window, device=logits.device) < k.unsqueeze(1)
    candidate_ids = topk_indices.masked_fill(
        ~in_top_k | (topk_values != cutoff) | (cutoff == -float("inf")), 0
    )
    prefix = int(candidate_ids.max()) + 1
    tied = logits[:, :prefix] == cutoff
    tie_rank = tied.cumsum(dim=1, dtype=torch.int32)
    mask = logits <= cutoff
    mask[:, :prefix] &= ~(tied & (tie_rank <= num_ties_to_keep))
    return logits.masked_fill_(mask, -float("inf"))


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


def flashinfer_sample(
    logits: torch.Tensor,
    k: torch.Tensor | None,
    p: torch.Tensor | None,
    generators: dict[int, torch.Generator] = {},  # noqa
) -> torch.Tensor:
    """Sample from the logits using FlashInfer.

    Statistically, this function is equivalent to top-k/top-p filtering followed by
    weighted random sampling. However, this function is faster because it avoids
    sorting the logits tensor via rejection sampling.
    """
    import flashinfer

    assert not (k is None and p is None)
    if k is None:
        # Top-p only.
        probs = logits.softmax(dim=-1, dtype=torch.float32)
        next_token_ids = flashinfer.sampling.top_p_sampling_from_probs(
            probs, p, deterministic=True
        )
    elif p is None:
        # Top-k only.
        probs = logits.softmax(dim=-1, dtype=torch.float32)
        next_token_ids = flashinfer.sampling.top_k_sampling_from_probs(
            probs, k, deterministic=True
        )
    else:
        # Both top-k and top-p.
        next_token_ids = flashinfer.sampling.top_k_top_p_sampling_from_logits(
            logits, k, p, deterministic=True
        )

    return next_token_ids.view(-1)
