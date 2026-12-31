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
    covering ROCm AITER Triton unified-attention prefix-prefill and segmented
    3D split-KV specialization bands:

    - 2D prefix-prefill (``max_seqlen_k <= 512``): ``max_seqlen_q`` bands
      (``<= 16``, ``17..64``, ``> 64``, ``> 128``, ``>= 256``), 16-token
      alignment vs non-alignment, single vs multi-sequence batches.
    - 3D split-KV + ``reduce_segments`` (``max_seqlen_k > 512``, where AITER's
      ``use_2d_kernel`` switches to 3D when ``max_seqlen_k > USE_2D_MAX_SEQLEN_K``
      (default 512)): ``NUM_SEGMENTS_PER_SEQ`` bands (8, 16, 32, 64, 128) across
      cached prefix lengths (512, 1024, 2048, 4096), both ``ALL_DECODE=False``
      (``qlen > 1``) and ``ALL_DECODE=True`` (``qlen == 1``), and Triton
      ``num_seqs`` specialization (``num_seqs == 1`` vs ``num_seqs > 1``)."""
    if max_num_batched_tokens <= 0 or max_model_len <= 1 or max_num_reqs <= 0:
        return ()

    bs = max(16, int(block_size))
    # (query_len_per_req, context_len, num_reqs)
    candidates_2d = (
        # 2D prefix-prefill bands (max_seqlen_k <= 512)
        (16, bs, 1),
        (17, bs, 1),
        (64, 2 * bs, 1),
        (65, 2 * bs, 1),
        (128, 4 * bs, 1),
        (129, 4 * bs, 1),
        (256, 4 * bs, 1),
        (65, 2 * bs, 2),
    )
    # 3D split-KV + reduce_segments cached-prefix bands
    # (AITER's use_2d_kernel only switches to 3D when max_seqlen_k > 512).
    candidates_3d = (
        # Prefill (ALL_DECODE=False): NUM_SEGMENTS_PER_SEQ in {8,16,32,64,128}
        (17, 512, 1),
        (17, 1024, 1),
        (17, 2048, 1),
        (17, 4096, 1),
        (384, 512, 1),
        (2, 512, 2),
        (2, 1024, 2),
        (2, 2048, 2),
        (2, 4096, 2),
        # Decode (ALL_DECODE=True): NUM_SEGMENTS_PER_SEQ in {16,32,64,128}
        (1, 512, 1),
        (1, 1024, 1),
        (1, 2048, 1),
        (1, 4096, 1),
        (1, 512, 2),
        (1, 1024, 2),
        (1, 2048, 2),
        (1, 4096, 2),
    )

    shapes: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int, int]] = set()
    for is_3d, group in ((False, candidates_2d), (True, candidates_3d)):
        for q_per_req, raw_ctx, reqs in group:
            if reqs > max_num_reqs:
                continue
            total_tokens = q_per_req * reqs
            if total_tokens > max_num_batched_tokens or q_per_req >= max_model_len:
                continue
            ctx = min(raw_ctx, max_model_len - q_per_req)
            if ctx <= 0:
                continue
            if is_3d and (q_per_req + ctx) <= 512:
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
        max_num_reqs=worker.scheduler_config.max_num_seqs,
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


def build_triton_attn_prefix_prefill_warmup_shapes(
    *,
    block_size: int,
    max_num_batched_tokens: int,
    max_model_len: int,
    max_num_reqs: int,
    segment_switch_thresholds: tuple[tuple[int, int], ...] = (),
) -> tuple[tuple[int, int, int], ...]:
    """Return compact generic ``(num_tokens, context_len, num_reqs)`` warmup
    shapes for ``TRITON_ATTN`` covering 2D prefix-prefill (``q > 8``),
    short-tail 3D (``2 <= q <= 8``, ``WINDOW_SEGMENTS=False`` for both
    ``num_seqs == 1`` and ``num_seqs > 1``), decode 3D (``q == 1``,
    ``WINDOW_SEGMENTS=True`` on SWA), and 64-to-16 softmax-segment transitions
    triggered by either ``max_seqs_64_segments`` (request count) or
    ``softmax_segm_max.shape[0]`` (scratch-row token capacity)."""
    if max_num_batched_tokens <= 0 or max_model_len <= 1 or max_num_reqs <= 0:
        return ()

    bs = max(16, int(block_size))
    max_3d_q = 8
    candidates: list[tuple[int, int, int]] = [
        (17, bs, 1),
        (17, bs, 2),
        (2, bs, 1),
        (2, bs, 2),
        (1, bs, 1),
        (1, bs, 2),
    ]
    extra_shapes: list[tuple[int, int, int]] = []
    for max_64_seqs, scratch_rows in sorted(set(segment_switch_thresholds)):
        if max_64_seqs <= 0:
            continue
        req_cross = max_64_seqs + 1
        if req_cross > 2:
            candidates.append((1, bs, req_cross))
            candidates.append((2, bs, req_cross))
        if scratch_rows > 0:
            # Single-request short-tail crossing when scratch_rows < MAX_3D_QUERY_LEN
            if scratch_rows + 1 <= max_3d_q:
                candidates.append((scratch_rows + 1, bs, 1))
            # Multi-request short-tail crossing (num_actual_tokens > scratch_rows
            # while 2 <= max_q_per_req <= MAX_3D_QUERY_LEN and both budgets hold).
            if max_num_reqs >= 2:
                found_uniform = False
                for q_cand in range(2, max_3d_q + 1):
                    if q_cand >= max_model_len:
                        break
                    reqs_needed = max(2, (scratch_rows // q_cand) + 1)
                    if (
                        reqs_needed <= max_num_reqs
                        and q_cand * reqs_needed <= max_num_batched_tokens
                    ):
                        candidates.append((q_cand, bs, reqs_needed))
                        found_uniform = True
                        break
                fallback_tok = max(3, scratch_rows + 1)
                if not found_uniform and fallback_tok <= max_num_batched_tokens:
                    q_limit = min(max_3d_q, max_model_len - 1)
                    if q_limit >= 2:
                        min_reqs = max(2, (fallback_tok + q_limit - 1) // q_limit)
                        if min_reqs <= max_num_reqs:
                            max_q = (fallback_tok + min_reqs - 1) // min_reqs
                            if 2 <= max_q <= q_limit:
                                ctx_non_u = min(bs, max_model_len - max_q)
                                if ctx_non_u > 0:
                                    extra_shapes.append(
                                        (fallback_tok, ctx_non_u, min_reqs)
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
    for entry in extra_shapes:
        if entry not in seen:
            seen.add(entry)
            shapes.append(entry)
    return tuple(shapes)


def collect_triton_attn_segment_switch_thresholds(
    worker: "Worker",
) -> tuple[tuple[int, int], ...]:
    """Collect local ``(max_seqs_64_segments, scratch_rows)`` pairs from
    ``TRITON_ATTN`` metadata builders on this worker."""
    runner = worker.model_runner
    thresholds: set[tuple[int, int]] = set()
    for groups in getattr(runner, "attn_groups", ()) or ():
        for group in groups:
            for builder in getattr(group, "metadata_builders", ()) or ():
                max_64 = int(getattr(builder, "max_seqs_64_segments", 0) or 0)
                if max_64 > 0:
                    segm_max = getattr(builder, "softmax_segm_max", None)
                    scratch_rows = (
                        int(segm_max.shape[0])
                        if segm_max is not None and len(segm_max.shape) > 0
                        else 0
                    )
                    thresholds.add((max_64, scratch_rows))
    return tuple(sorted(thresholds))


def triton_attn_prefix_prefill_warmup(
    worker: "Worker",
    *,
    segment_switch_thresholds: tuple[tuple[int, int], ...] | None = None,
) -> None:
    """Warm up ``TRITON_ATTN`` prefix-prefill and short-tail kernels at startup
    using tiny dummy runs with non-zero paged KV context."""
    runner = worker.model_runner
    block_size = int(worker.vllm_config.cache_config.block_size or 16)
    if segment_switch_thresholds is None:
        segment_switch_thresholds = collect_triton_attn_segment_switch_thresholds(
            worker
        )

    shapes = build_triton_attn_prefix_prefill_warmup_shapes(
        block_size=block_size,
        max_num_batched_tokens=worker.scheduler_config.max_num_batched_tokens,
        max_model_len=worker.model_config.max_model_len,
        max_num_reqs=worker.scheduler_config.max_num_seqs,
        segment_switch_thresholds=segment_switch_thresholds,
    )
    if not shapes:
        return

    logger.info_once(
        "Warming up TRITON_ATTN prefix-prefill attention (%d shapes).",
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
