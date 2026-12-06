# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Warm up the Inkling 2 ROCm prefill kernels before serving.

The memory-profiling run skips attention, and decode graphs only see
one-token requests, so the first prefill batches compile new Triton
kernels while serving: prefill attention, the MoE token tiles and the
attention residual's prefill path. Dummy prefills over the query-length
classes and the MoE launch plans compile them at start-up instead.
"""

from __future__ import annotations

import sys
import time
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)

# Query tokens per dummy request. They select the attention query tiles
# (1-2, 3-4, 5-8, 9+ rows per head group); the batch token counts
# (max_num_reqs x these) select the MoE token tiles.
_QUERY_LENS = (1, 2, 4, 8, 16, 64)


def _moe_token_counts(worker: Worker, max_tokens: int) -> list[int]:
    """The first batch size of each MoE launch plan `(tile, ctas_pow2)`, the
    expert kernels' batch-dependent constexprs, and 2, past Triton's
    specialization of a size-1 batch."""
    from vllm.models.inkling2.amd.moe import Inkling2Experts

    experts = next(
        (m for m in worker.get_model().modules() if isinstance(m, Inkling2Experts)),
        None,
    )
    if experts is None:
        return []
    first: dict[tuple[int, int], int] = {}
    for n in range(1, max_tokens + 1):
        plan = experts.plan(n)
        first.setdefault((plan.tile, plan.ctas_pow2), n)
    return sorted(set(first.values()) | ({2} if max_tokens >= 2 else set()))


def _warmup_sizes(
    moe_counts: list[int], max_num_reqs: int, max_tokens: int
) -> list[int]:
    """Dummy-run token counts: the MoE plans and one batch per query class."""
    query_classes = {min(q * max_num_reqs, max_tokens) for q in _QUERY_LENS}
    return sorted(set(moe_counts) | query_classes)


@torch.inference_mode()
def inkling2_rocm_warmup(worker: Worker) -> None:
    if not current_platform.is_rocm():
        return
    # Only when the Inkling 2 ROCm model is loaded.
    if "vllm.models.inkling2.amd.ops.attention" not in sys.modules:
        return
    runner = worker.model_runner
    max_tokens = runner.max_num_tokens
    moe_counts = _moe_token_counts(worker, max_tokens)
    start = time.perf_counter()
    for num_tokens in _warmup_sizes(moe_counts, runner.max_num_reqs, max_tokens):
        runner._dummy_run(num_tokens, skip_eplb=True)
    logger.info(
        "Inkling 2 ROCm prefill warm-up finished in %.2fs.",
        time.perf_counter() - start,
    )
