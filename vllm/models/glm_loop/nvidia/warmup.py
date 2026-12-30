# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Warm GLM Loop prefill over a context longer than the indexer top-k.

Startup steps attend short contexts, so the top-k sparse prefill path (the
per-token union packing and the workspace index remap) would otherwise JIT on
the first serving prefill with a long cached prefix; under DP and EP every
rank stalls on that rank.
"""

import sys
from typing import TYPE_CHECKING

from vllm.logger import init_logger
from vllm.v1.worker.gpu.warmup import run_context_prefill_warmup

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)


def glm_loop_prefill_warmup(worker: "Worker") -> None:
    attention_mod = sys.modules.get("vllm.models.glm_loop.nvidia.attention")
    if attention_mod is None:
        return
    GlmLoopAttention = attention_mod.GlmLoopAttention
    context = worker.vllm_config.compilation_config.static_forward_context
    if not any(isinstance(layer, GlmLoopAttention) for layer in context.values()):
        return
    topk = worker.vllm_config.model_config.hf_text_config.index_topk
    logger.info("Warming up GLM Loop sparse prefill over %d cached tokens.", 2 * topk)
    run_context_prefill_warmup(
        worker.model_runner, worker.execute_model, worker.sample_tokens, 2 * topk
    )
