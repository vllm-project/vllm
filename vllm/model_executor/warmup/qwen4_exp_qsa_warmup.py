# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Connect loaded Qwen4Exp QSA modules to their kernel-owned warmup."""

import sys
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.platforms import current_platform

if TYPE_CHECKING:
    from vllm.v1.worker.gpu_worker import Worker

logger = init_logger(__name__)


def _block_table_for(worker: "Worker", prefix: str) -> torch.Tensor:
    runner = worker.model_runner
    group_id = next(
        i
        for i, group in enumerate(runner.kv_cache_config.kv_cache_groups)
        if prefix in group.layer_names
    )
    return runner.block_tables.input_block_tables[group_id]


def _amd_qsa_triton_warmup(worker: "Worker") -> None:
    """Compile the MFMA scorer the AMD indexer uses for prefill chunks; its
    first launch would otherwise come after warmup, in a served step."""
    qsa_module = sys.modules.get("vllm.models.qwen4_exp.amd.qsa_indexer")
    if qsa_module is None:
        return
    indexer = next(
        (
            layer
            for layer in worker.get_model().modules()
            if isinstance(layer, qsa_module.QSAIndexer)
        ),
        None,
    )
    if indexer is None:
        return

    from vllm.models.qwen4_exp.amd.ops.qsa_mfma_scorer import (
        warmup_qsa_mqa_paged_mfma,
    )

    k_cache = indexer.compressed_key_cache.kv_cache
    assert k_cache.numel()
    widths = warmup_qsa_mqa_paged_mfma(
        k_cache,
        _block_table_for(worker, indexer.compressed_key_cache.prefix),
        num_heads=indexer.index_n_heads,
        head_dim=indexer.index_head_dim,
        compress_ratio=indexer.compress_ratio,
        max_num_batched_tokens=worker.model_runner.max_num_tokens,
    )
    logger.info("Warmed up Qwen4Exp QSA MFMA scorer at score widths %s.", widths)


def _amd_qsa_flydsl_warmup(worker: "Worker") -> None:
    """Compile AITER's FlyDSL sparse prefill kernels for the QSA cache, which a
    served step would otherwise compile on its first long prefill."""
    qsa_module = sys.modules.get("vllm.models.qwen4_exp.amd.qsa")
    if qsa_module is None:
        return
    owner = next(
        (
            layer
            for layer in worker.get_model().modules()
            if isinstance(layer, qsa_module.Qwen4ExpQSAAttention)
        ),
        None,
    )
    if owner is None:
        return

    from vllm.models.qwen4_exp.amd.ops.qsa_flydsl_prefill import (
        flydsl_prefill_available,
        warmup_flydsl_qsa_prefill,
    )

    # The op reads bf16 caches only; fp8 and Octave caches are uint8 storage.
    if owner.kv_cache.dtype != torch.bfloat16 or not flydsl_prefill_available():
        return
    k_cache, v_cache = owner.impl.kv_cache_views(owner.kv_cache)
    layouts = warmup_flydsl_qsa_prefill(
        owner.num_heads, k_cache, v_cache, owner.indexer.output_width
    )
    if layouts:
        logger.info(
            "Warmed up Qwen4Exp QSA FlyDSL sparse prefill for prefill requests "
            "of %s rows.",
            layouts,
        )


def qwen4_exp_qsa_triton_warmup(worker: "Worker") -> None:
    """Warm every reachable QSA specialization: indexer decode-query-length
    profiles plus the sparse attention split-K/merge configs (NVIDIA), the
    prefill MFMA scorer (AMD)."""
    _amd_qsa_triton_warmup(worker)
    _amd_qsa_flydsl_warmup(worker)
    qsa_module = sys.modules.get("vllm.models.qwen4_exp.nvidia.qsa_indexer")
    attn_module = sys.modules.get("vllm.models.qwen4_exp.nvidia.qsa")
    if qsa_module is None or attn_module is None:
        return
    indexer = None
    # First owner per KV dtype: `--kv-cache-dtype-skip-layers` can mix them.
    owners: dict[bool, torch.nn.Module] = {}
    for layer in worker.get_model().modules():
        if indexer is None and isinstance(layer, qsa_module.QSAIndexer):
            indexer = layer
        elif isinstance(layer, attn_module.Qwen4ExpQSAAttention):
            owners.setdefault(layer.impl.is_nvfp4, layer)
    if indexer is None:
        return

    runner = worker.model_runner

    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import (
        qsa_prefill_logits_width,
        use_gvr2_topk,
        warmup_gvr2_topk,
        warmup_qsa_mqa_paged_decode,
    )

    k_cache = indexer.compressed_key_cache.kv_cache
    assert k_cache.numel()
    profiles = warmup_qsa_mqa_paged_decode(
        k_cache,
        _block_table_for(worker, indexer.compressed_key_cache.prefix),
        num_heads=indexer.index_n_heads,
        head_dim=indexer.index_head_dim,
        max_decode_query_len=runner.decode_query_len,
        max_num_reqs=runner.max_num_reqs,
        max_num_batched_tokens=runner.max_num_tokens,
    )
    logger.info("Warmed up Qwen4Exp QSA decode kernels: %s.", profiles)

    # Pre-compile gvr_2 so neither CUDA-graph capture nor serving compiles it.
    block_topk = indexer.block_topk
    decode_width = (
        _block_table_for(worker, indexer.compressed_key_cache.prefix).shape[1]
        * k_cache.shape[1]
    )
    prefill_width = qsa_prefill_logits_width(
        worker.vllm_config.model_config.max_model_len,
        indexer.compress_ratio,
        decode_width,
    )
    # prefill_width is float4-aligned, so this only checks platform and k.
    if use_gvr2_topk(indexer.topk_backend, block_topk, prefill_width):
        warmup_gvr2_topk(
            indexer.topk_backend,
            block_topk,
            decode_width=decode_width,
            max_decode_rows=runner.max_num_reqs * runner.decode_query_len,
            prefill_width=prefill_width,
        )
        logger.info(
            "Warmed up Qwen4Exp QSA gvr_2 top-k (k=%d, decode width %d, "
            "prefill width %d).",
            block_topk,
            decode_width,
            prefill_width,
        )

    nvfp4_owner = owners.get(True)
    if nvfp4_owner is not None and current_platform.has_device_capability(110):
        from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4_triton import (
            warmup_qsa_nvfp4_triton,
        )

        assert nvfp4_owner.kv_cache.numel()
        nvfp4_profiles = warmup_qsa_nvfp4_triton(
            nvfp4_owner.kv_cache,
            _block_table_for(worker, nvfp4_owner.layer_name),
            num_query_heads=nvfp4_owner.num_heads,
            block_topk=indexer.block_topk,
            compress_ratio=indexer.compress_ratio,
        )
        logger.info("Warmed up Qwen4Exp QSA NVFP4 kernels: %s.", nvfp4_profiles)

    owner = owners.get(False)
    if owner is None:
        return

    from vllm.models.qwen4_exp.nvidia.ops.qsa import (
        warmup_qsa_sparse_paged_attention,
    )

    kv_cache = owner.kv_cache
    assert kv_cache.numel()
    attention_profiles = warmup_qsa_sparse_paged_attention(
        kv_cache,
        _block_table_for(worker, owner.layer_name),
        num_query_heads=owner.num_heads,
        block_topk=indexer.block_topk,
        compress_ratio=indexer.compress_ratio,
    )
    logger.info(
        "Warmed up Qwen4Exp QSA sparse attention kernels: %s.",
        attention_profiles,
    )
    if owner.index_group is not None:
        hot_profiles = warmup_qsa_sparse_paged_attention(
            owner.impl.kv_view(owner.index_group.physical_kv_cache(0)),
            _block_table_for(worker, owner.layer_name),
            num_query_heads=owner.num_heads,
            block_topk=indexer.block_topk,
            compress_ratio=indexer.compress_ratio,
            physical_indices=True,
        )
        logger.info("Warmed up Qwen4Exp QSA HiSparse decode kernels: %s.", hot_profiles)
