# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Startup warmup for the Triton prefill GEMMs of the RDNA hybrid W4A16 MoE."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import MoERunner
from vllm.model_executor.layers.fused_moe.experts.rdna_hybrid_w4a16_moe import (
    RDNAHybridW4A16Experts,
)
from vllm.utils.math_utils import cdiv

if TYPE_CHECKING:
    import torch

    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)


def _rdna_hybrid_w4a16_moe_top_k(model: torch.nn.Module) -> int | None:
    for module in model.modules():
        if not isinstance(module, MoERunner):
            continue
        moe_kernel = getattr(module._quant_method, "moe_kernel", None)
        if moe_kernel is not None and isinstance(
            moe_kernel.impl.fused_experts, RDNAHybridW4A16Experts
        ):
            return module.moe_config.experts_per_token
    return None


def rocm_rdna_hybrid_moe_warmup(worker: Worker) -> None:
    """Compile the Triton prefill GEMMs of the RDNA hybrid W4A16 MoE backend.

    The Triton GEMMs (GEMM2, and GEMM1 when the WMMA kernel doesn't apply)
    compile once per tile config, which depends on the routed-row count.
    Warm up the smallest prefill of each config so the first prefills don't
    compile.
    """
    top_k = _rdna_hybrid_w4a16_moe_top_k(worker.get_model())
    if top_k is None:
        return

    experts = RDNAHybridW4A16Experts
    narrow = experts.MAX_SKINNY_BATCH_SIZE + 1
    wide = max(narrow, cdiv(experts.TRITON_WIDE_TILE_MIN_ROWS, top_k))
    max_tokens = worker.scheduler_config.max_num_batched_tokens
    sizes = sorted({s for s in (narrow, wide) if s <= max_tokens})
    if not sizes:
        return
    start = time.perf_counter()
    for num_tokens in sizes:
        worker.model_runner._dummy_run(num_tokens, skip_eplb=True)
    logger.info(
        "Warmed up RDNA hybrid W4A16 MoE Triton GEMMs at %s tokens in %.1fs.",
        sizes,
        time.perf_counter() - start,
    )
