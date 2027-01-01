# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA backend selection for `CompressedAttention`."""

from vllm.config import VllmConfig
from vllm.models.deepseek_v4.attention import CompressedAttention
from vllm.models.deepseek_v4.nvidia.flashinfer_sparse import (
    FlashInferCompressedAttention,
    FlashInferSM120CompressedAttention,
)
from vllm.models.deepseek_v4.nvidia.flashmla import FlashMLACompressedAttention
from vllm.platforms import current_platform
from vllm.v1.attention.backends.registry import AttentionBackendEnum


def select_compressed_attn_cls(vllm_config: VllmConfig) -> type[CompressedAttention]:
    """Pick the CUDA sparse-MLA attention class for the configured backend.

    The generic CUDA backend selector does not instantiate DSv4 layers directly,
    so map generic sparse-MLA choices to the DSv4-specialized attention class.
    Without an explicit backend, SM12 defaults to FlashInfer while the other
    CUDA arches keep the FlashMLA path.
    """
    backend = vllm_config.attention_config.backend
    device_capability = current_platform.get_device_capability()
    if backend in (
        AttentionBackendEnum.FLASHINFER_MLA_SPARSE,
        AttentionBackendEnum.FLASHINFER_MLA_SPARSE_SM120,
    ):
        raise ValueError(
            f"{backend.name} is not a DeepSeek V4 attention backend. "
            "Use FLASHINFER_MLA_SPARSE_DSV4 for DeepSeek V4 FlashInfer "
            "sparse MLA."
        )
    if backend == AttentionBackendEnum.FLASHINFER_MLA_SPARSE_DSV4:
        if device_capability is not None and device_capability.major == 12:
            return FlashInferSM120CompressedAttention
        return FlashInferCompressedAttention
    if backend in (
        AttentionBackendEnum.FLASHMLA_SPARSE,
        AttentionBackendEnum.FLASHMLA_SPARSE_DSV4,
    ):
        return FlashMLACompressedAttention

    if device_capability is not None and device_capability.major == 12:
        return FlashInferSM120CompressedAttention
    return FlashMLACompressedAttention
