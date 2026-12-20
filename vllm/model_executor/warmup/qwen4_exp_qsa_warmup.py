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


def qwen4_exp_qsa_triton_warmup(worker: "Worker") -> None:
    """Warm every reachable QSA specialization: indexer decode-query-length
    profiles plus the sparse attention split-K/merge configs."""
    qsa_module = sys.modules.get("vllm.models.qwen4_exp.nvidia.qsa_indexer")
    attn_module = sys.modules.get("vllm.models.qwen4_exp.nvidia.qsa")
    if qsa_module is None or attn_module is None:
        return
    indexer = None
    # First owner per cache dtype and HiSparse mode:
    # `--kv-cache-dtype-skip-layers` can mix KV cache dtypes.
    owners: dict[tuple[bool, object, bool, bool], torch.nn.Module] = {}
    for layer in worker.get_model().modules():
        if indexer is None and isinstance(layer, qsa_module.QSAIndexer):
            indexer = layer
        elif isinstance(layer, attn_module.Qwen4ExpQSAAttention):
            key = (
                layer.impl.is_nvfp4,
                layer.kv_cache_torch_dtype,
                getattr(layer, "kv_cache_dtype", "") == "fp8_per_token_head",
                layer.index_group is not None,
            )
            owners.setdefault(key, layer)
    if indexer is None:
        return

    runner = worker.model_runner
    out_dtype = worker.vllm_config.model_config.dtype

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
    indexer_table = block_table_for(indexer.compressed_key_cache.prefix)
    decode_width = indexer_table.shape[1] * k_cache.shape[1]
    prefill_width = qsa_prefill_logits_width(
        worker.vllm_config.model_config.max_model_len,
        indexer.compress_ratio,
        decode_width,
    )
    profiles = warmup_qsa_mqa_paged_decode(
        k_cache,
        indexer_table,
        num_heads=indexer.index_n_heads,
        head_dim=indexer.index_head_dim,
        max_decode_query_len=runner.decode_query_len,
        max_num_reqs=runner.max_num_reqs,
        max_num_batched_tokens=runner.max_num_tokens,
    )
    logger.info("Warmed up Qwen4Exp QSA decode kernels: %s.", profiles)

    # Pre-compile gvr_2 so neither CUDA-graph capture nor serving compiles it.
    block_topk = indexer.block_topk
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

    def warmup_gate(owner: torch.nn.Module, label: str) -> None:
        from vllm.models.qwen4_exp.nvidia.ops.qsa_flashinfer import (
            warmup_sigmoid_gate_mul,
        )

        warmup_sigmoid_gate_mul(
            num_heads=owner.num_heads,
            head_dim=owner.head_dim,
            out_dtype=out_dtype,
        )
        logger.info("Warmed up Qwen4Exp QSA %s gate kernel.", label)

    for owner in owners.values():
        owner_table = block_table_for(owner.layer_name)
        if owner.impl.is_nvfp4:
            if (
                current_platform.has_device_capability(110)
                or owner.index_group is not None
            ):
                from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4_triton import (
                    warmup_qsa_nvfp4_triton,
                )

                assert owner.kv_cache.numel()
                nvfp4_profiles = warmup_qsa_nvfp4_triton(
                    owner.kv_cache,
                    owner_table,
                    num_query_heads=owner.num_heads,
                    block_topk=block_topk,
                    compress_ratio=indexer.compress_ratio,
                    out_dtype=out_dtype,
                )
                logger.info("Warmed up Qwen4Exp QSA NVFP4 kernels: %s.", nvfp4_profiles)
                if owner.index_group is not None:
                    hot_profiles = warmup_qsa_nvfp4_triton(
                        owner.impl.kv_view(owner.index_group.physical_kv_cache(0)),
                        owner_table,
                        num_query_heads=owner.num_heads,
                        block_topk=block_topk,
                        compress_ratio=indexer.compress_ratio,
                        physical_indices=True,
                        out_dtype=out_dtype,
                    )
                    logger.info(
                        "Warmed up Qwen4Exp QSA NVFP4 HiSparse decode kernels: %s.",
                        hot_profiles,
                    )
                continue
            # The default backend needs the FP32 gate only for FP16, while
            # PrimTS routes all dtypes through it.
            if current_platform.is_device_capability_family(100) or (
                owner.q_dtype != torch.bfloat16
            ):
                warmup_gate(owner, "NVFP4")
            continue

        from vllm.models.qwen4_exp.nvidia.ops.qsa import (
            warmup_qsa_sparse_paged_attention,
        )

        # HiSparse binds the layer's host pool on CPU; attention always reads
        # a CUDA cache view, so warm the kernels with that device cache.
        hot_cache = (
            owner.impl.kv_view(owner.index_group.physical_kv_cache(0))
            if owner.index_group is not None
            else None
        )
        attention_cache = owner.kv_cache if hot_cache is None else hot_cache
        assert attention_cache.numel()
        per_token_head = getattr(owner, "kv_cache_dtype", "") == "fp8_per_token_head"
        attention_profiles = warmup_qsa_sparse_paged_attention(
            attention_cache,
            owner_table,
            num_query_heads=owner.num_heads,
            block_topk=block_topk,
            compress_ratio=indexer.compress_ratio,
            per_token_head=per_token_head,
            out_dtype=out_dtype,
            max_num_reqs=runner.max_num_reqs,
            max_num_batched_tokens=runner.max_num_tokens,
            decode_query_len=runner.decode_query_len,
        )
        logger.info(
            "Warmed up Qwen4Exp QSA sparse attention kernels: %s.",
            attention_profiles,
        )
        if owner.flashinfer_qsa_supported:
            warmup_gate(owner, "FlashInfer")
        if hot_cache is not None:
            hot_profiles = warmup_qsa_sparse_paged_attention(
                hot_cache,
                owner_table,
                num_query_heads=owner.num_heads,
                block_topk=block_topk,
                compress_ratio=indexer.compress_ratio,
                physical_indices=True,
                per_token_head=per_token_head,
                out_dtype=out_dtype,
                max_num_reqs=runner.max_num_reqs,
                max_num_batched_tokens=runner.max_num_tokens,
                decode_query_len=runner.decode_query_len,
            )
            logger.info(
                "Warmed up Qwen4Exp QSA HiSparse decode kernels: %s.", hot_profiles
            )
