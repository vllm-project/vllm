# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.v1.worker.gpu.warmup import run_mixed_prefill_decode_warmup

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)


def mixed_batch_attention_warmup(worker: "Worker", num_tokens: int = 16) -> None:
    """Run a mixed prefill+decode batch to warm up both attention paths."""
    num_tokens = min(
        num_tokens,
        worker.scheduler_config.max_num_batched_tokens,
        worker.model_config.max_model_len,
    )
    if not run_mixed_prefill_decode_warmup(
        worker.model_runner,
        worker.execute_model,
        worker.sample_tokens,
        num_tokens,
    ):
        logger.info_once(
            "Skipping mixed prefill+decode attention warmup; attention kernels "
            "will be loaded on the first request."
        )


def build_rocm_aiter_prefix_prefill_warmup_shapes(
    *,
    block_size: int,
    max_num_batched_tokens: int,
    max_model_len: int,
    max_num_reqs: int,
) -> tuple[tuple[int, int, int], ...]:
    """Return generic ``(num_tokens, context_len, num_reqs)`` warmup shapes
    covering Triton unified-attention prefix-prefill specialization bands:
    ``max_seqlen_q`` bands (``<= 16``, ``17..64``, ``> 64``, ``> 128``,
    ``>= 256``), 16-token alignment vs non-alignment, single vs multi-sequence
    batches, and multi-block non-zero prefix context reads."""
    if max_num_batched_tokens <= 0 or max_model_len <= 1 or max_num_reqs <= 0:
        return ()

    bs = max(16, int(block_size))
    # (query_len_per_req, context_len, num_reqs)
    candidates = (
        (16, bs, 1),
        (17, bs, 1),
        (64, 2 * bs, 1),
        (65, 2 * bs, 1),
        (128, 4 * bs, 1),
        (129, 4 * bs, 1),
        (256, 4 * bs, 1),
        (65, 2 * bs, 2),
    )

    shapes: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int, int]] = set()
    for q_per_req, raw_ctx, reqs in candidates:
        if reqs > max_num_reqs:
            continue
        total_tokens = q_per_req * reqs
        if total_tokens > max_num_batched_tokens or q_per_req >= max_model_len:
            continue
        ctx = min(raw_ctx, max_model_len - q_per_req)
        if ctx <= 0:
            continue
        entry = (total_tokens, ctx, reqs)
        if entry not in seen:
            seen.add(entry)
            shapes.append(entry)

    if not shapes:
        q = min(16, max_num_batched_tokens, max_model_len - 1)
        ctx = min(bs, max_model_len - q)
        if q >= 1 and ctx >= 1:
            shapes.append((q, ctx, 1))

    return tuple(shapes)


def rocm_aiter_unified_prefix_prefill_warmup(worker: "Worker") -> None:
    """Warm up ROCm AITER Triton unified-attention prefix-prefill kernels at
    startup using dummy runs with non-zero paged KV context so first-use JIT
    compilation does not stall the first prefix-cached request."""
    runner = worker.model_runner
    block_size = int(worker.vllm_config.cache_config.block_size or 16)
    shapes = build_rocm_aiter_prefix_prefill_warmup_shapes(
        block_size=block_size,
        max_num_batched_tokens=worker.scheduler_config.max_num_batched_tokens,
        max_model_len=worker.model_config.max_model_len,
        max_num_reqs=worker.scheduler_config.max_num_reqs,
    )
    if not shapes:
        logger.info_once(
            "Skipping ROCm AITER prefix-prefill attention warmup: no valid "
            "bounded shapes for max_model_len=%d, max_num_batched_tokens=%d.",
            worker.model_config.max_model_len,
            worker.scheduler_config.max_num_batched_tokens,
        )
        return

    logger.info_once(
        "Warming up ROCm AITER unified prefix-prefill attention (%d shapes).",
        len(shapes),
    )
    for num_tokens, context_len, num_reqs in shapes:
        runner._dummy_run(
            num_tokens=num_tokens,
            skip_eplb=True,
            context_len=context_len,
            num_reqs=num_reqs,
            allow_skip_drafts=True,
        )
