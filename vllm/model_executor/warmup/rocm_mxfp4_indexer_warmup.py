# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Warm the ROCm paged MXFP4 indexer's MQA-logits launches before serving.

aiter's kernel compiles a variant per launch config, which it plans from a
prefill chunk's rows per sequence, its context and the layer's role. The
startup dummy runs reach only a few of them, so the rest compiled on the
first requests, each a stall of the whole step on every rank.
"""

import time
from typing import TYPE_CHECKING, Any

from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)


def rocm_mxfp4_indexer_warmup(worker: "Worker") -> None:
    from vllm.model_executor.layers.rocm_paged_mxfp4_indexer import (
        RocmSparseAttnIndexer,
        RocmSparseMQAIndexer,
    )
    from vllm.v1.attention.backends.mla.rocm_paged_mxfp4_indexer import (
        RocmMxfp4IndexerMetadataBuilder,
    )
    from vllm.v1.attention.ops.rocm_paged_mxfp4_indexer import (
        warmup_rocm_mxfp4_indexer_logits,
    )

    builders: dict[str, RocmMxfp4IndexerMetadataBuilder] = {}
    for groups in worker.model_runner.attn_groups:
        for group in groups:
            builder = next(iter(group.metadata_builders), None)
            if isinstance(builder, RocmMxfp4IndexerMetadataBuilder):
                builders.update(dict.fromkeys(group.layer_names, builder))
    if not builders:
        return

    start = time.perf_counter()
    warmed: set[tuple] = set()
    for model in (worker.get_model(), worker.get_draft_model()):
        if model is None:
            continue
        for module in model.modules():
            if isinstance(module, RocmSparseAttnIndexer):
                candidate_write, num_candidate_cols = module.candidate_write, 0
            elif isinstance(module, RocmSparseMQAIndexer):
                candidate_write = False
                num_candidate_cols = module.num_candidate_cols
            else:
                continue
            builder = builders.get(module.k_cache.prefix)
            if builder is None:
                continue
            kv_cache = module.k_cache.kv_cache
            args: dict[str, Any] = dict(
                num_heads=builder.num_heads,
                head_dim=builder.head_dim,
                block_table_width=builder.expanded_block_table_buffer.shape[1],
                max_rows=worker.scheduler_config.max_num_batched_tokens,
                logits_width=builder.logits_width,
                candidate_block_size=module.candidate_block_size,
                candidate_write=candidate_write,
                num_candidate_cols=num_candidate_cols,
            )
            # Layers of one geometry and role launch the same variants.
            key = (kv_cache.shape[1:], kv_cache.stride(0), *sorted(args.items()))
            if key in warmed:
                continue
            warmed.add(key)
            warmup_rocm_mxfp4_indexer_logits(kv_cache, **args)
    logger.info(
        "Warmed the ROCm MXFP4 indexer's MQA-logits launches for %d layer "
        "geometries in %.2fs.",
        len(warmed),
        time.perf_counter() - start,
    )
