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


def qwen4_hc_fused_warmup(
    device_index: int | None = None,
    *,
    model_dtype: torch.dtype | None = None,
    model_config: object | None = None,
) -> None:
    """Touch fused HC kernel state before CUDA-graph capture."""
    if sys.modules.get("vllm.models.qwen4_exp.nvidia.hyperconnection") is None:
        return
    from vllm.models.qwen4_exp.nvidia.ops.hc import warmup_hc_fused

    hf_config = getattr(model_config, "hf_config", None)
    hf_text_config = getattr(model_config, "hf_text_config", None)
    if hf_text_config is None:
        hf_text_config = getattr(hf_config, "text_config", None)
    config = hf_text_config if hf_text_config is not None else hf_config

    def _config_value(name: str):
        value = getattr(config, name, None)
        if value is None:
            value = getattr(hf_config, name, None)
        return value

    warmup_hc_fused(
        device_index=device_index,
        model_dtype=model_dtype,
        hidden_size=_config_value("hidden_size"),
        hc_lowrank=_config_value("hc_lowrank"),
        hc_count=_config_value("hc_count"),
    )


def qwen4_exp_qsa_triton_warmup(worker: "Worker") -> None:
    """Warm every reachable QSA specialization: indexer decode-query-length
    profiles plus the sparse attention split-K/merge configs."""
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

    def block_table_for(prefix: str) -> torch.Tensor:
        group_id = next(
            i
            for i, group in enumerate(runner.kv_cache_config.kv_cache_groups)
            if prefix in group.layer_names
        )
        return runner.block_tables.input_block_tables[group_id]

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
        block_table_for(indexer.compressed_key_cache.prefix),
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
        block_table_for(indexer.compressed_key_cache.prefix).shape[1] * k_cache.shape[1]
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
    if nvfp4_owner is not None and (
        current_platform.has_device_capability(110)
        or nvfp4_owner.index_group is not None
    ):
        from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4_triton import (
            warmup_qsa_nvfp4_triton,
        )

        assert nvfp4_owner.kv_cache.numel()
        nvfp4_profiles = warmup_qsa_nvfp4_triton(
            nvfp4_owner.kv_cache,
            block_table_for(nvfp4_owner.layer_name),
            num_query_heads=nvfp4_owner.num_heads,
            block_topk=indexer.block_topk,
            compress_ratio=indexer.compress_ratio,
        )
        logger.info("Warmed up Qwen4Exp QSA NVFP4 kernels: %s.", nvfp4_profiles)
        if nvfp4_owner.index_group is not None:
            hot_profiles = warmup_qsa_nvfp4_triton(
                nvfp4_owner.impl.kv_view(nvfp4_owner.index_group.physical_kv_cache(0)),
                block_table_for(nvfp4_owner.layer_name),
                num_query_heads=nvfp4_owner.num_heads,
                block_topk=indexer.block_topk,
                compress_ratio=indexer.compress_ratio,
                physical_indices=True,
            )
            logger.info(
                "Warmed up Qwen4Exp QSA NVFP4 HiSparse decode kernels: %s.",
                hot_profiles,
            )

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
        block_table_for(owner.layer_name),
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
            block_table_for(owner.layer_name),
            num_query_heads=owner.num_heads,
            block_topk=indexer.block_topk,
            compress_ratio=indexer.compress_ratio,
            physical_indices=True,
        )
        logger.info("Warmed up Qwen4Exp QSA HiSparse decode kernels: %s.", hot_profiles)
