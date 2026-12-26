# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SamplingParams.for_sampler_warmup() forces fp32, but requests can use model dtype."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)

_NUM_WARMUP_TOKENS = 1


@torch.inference_mode()
def watermark_sample_warmup(worker: Worker) -> None:
    if getattr(worker.vllm_config, "watermark_config", None) is None:
        return
    if not current_platform.is_cuda_alike():
        return

    from vllm.v1.watermarking.gpu_sampler import GPUWatermarkSampler
    from vllm.v1.watermarking.watermarker import RandomSampler

    sampler = worker.model_runner.sampler
    if not isinstance(sampler, GPUWatermarkSampler):
        return

    model_config = worker.vllm_config.model_config
    device = worker.device
    try:
        watermarker = sampler.watermarker
        dtypes = {cast("torch.dtype", model_config.dtype), torch.float32}
        vocab_size = model_config.get_vocab_size()
        contexts = torch.zeros(
            (_NUM_WARMUP_TOKENS, watermarker.context_width),
            dtype=torch.int32,
            device=device,
        )
        skip_mask = torch.zeros(_NUM_WARMUP_TOKENS, dtype=torch.bool, device=device)
        random_sampler = RandomSampler(
            expanded_idx_mapping=torch.zeros(
                _NUM_WARMUP_TOKENS, dtype=torch.int64, device=device
            ),
            temperatures=torch.ones(
                _NUM_WARMUP_TOKENS, dtype=torch.float32, device=device
            ),
            seeds=torch.zeros(_NUM_WARMUP_TOKENS, dtype=torch.int64, device=device),
            positions=torch.zeros(_NUM_WARMUP_TOKENS, dtype=torch.int64, device=device),
            use_fp64=sampler.use_fp64_gumbel,
        )

        logger.info(
            "Warming up %s (vocab=%d, dtypes=%s).",
            type(watermarker).__name__,
            vocab_size,
            sorted(dtypes, key=str),
        )
        for dtype in dtypes:
            logits = torch.zeros(
                (_NUM_WARMUP_TOKENS, vocab_size), dtype=dtype, device=device
            )
            watermarker.sample(logits, contexts, random_sampler, skip_mask=skip_mask)
    except Exception:
        logger.warning("Skipping watermark sampler warmup.", exc_info=True)
