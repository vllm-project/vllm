# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Mistral Large 5 implementation for AMD gfx950."""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.config import VllmConfig


def verify_device(vllm_config: "VllmConfig | None" = None) -> None:
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        raise NotImplementedError("Mistral Large 5 on ROCm requires gfx950.")
    if vllm_config is None:
        return

    parallel = vllm_config.parallel_config
    if parallel.pipeline_parallel_size > 1:
        # Shared DSA indices live in a stage-local buffer.
        raise NotImplementedError(
            "Mistral Large 5 on ROCm does not support pipeline parallelism (PP)."
        )
    if parallel.decode_context_parallel_size > 1:
        raise NotImplementedError(
            "Mistral Large 5 on ROCm does not support decode context parallelism (DCP)."
        )

    kv_transfer = vllm_config.kv_transfer_config
    hisparse = vllm_config.attention_config.hisparse_config
    # Offloading and automatic HiSparse can create connectors after this hook.
    if (
        (kv_transfer is not None and kv_transfer.is_kv_transfer_instance)
        or vllm_config.cache_config.kv_offloading_size is not None
        or (hisparse is not None and hisparse.auto_total_host_mem_gib is not None)
    ):
        raise NotImplementedError(
            "Mistral Large 5 on ROCm does not support KV connectors."
        )

    if vllm_config.model_config is None:
        return
    from vllm.models.mistral.common.layer_pattern import get_ml5_layer_specs

    config = vllm_config.model_config.hf_text_config
    for spec in get_ml5_layer_specs(config):
        if not spec.is_linear_attention and not spec.use_sparse:
            raise NotImplementedError(
                f"Mistral Large 5 on ROCm does not support dense/off attention "
                f"in layer {spec.layer_idx}; non-GDP layers require sparse DSA."
            )
