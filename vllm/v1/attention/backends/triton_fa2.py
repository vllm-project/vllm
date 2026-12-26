# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ampere/Ada composite: FlashAttention 2 for prefill, Triton for decode."""

from typing import ClassVar

import torch

from vllm.config import VllmConfig
from vllm.config.cache import CacheDType
from vllm.platforms.interface import DeviceCapability
from vllm.v1.attention.backend import (
    AttentionCGSupport,
    CommonAttentionMetadata,
    max_decode_query_len,
)
from vllm.v1.attention.backends.composite import (
    CompositeAttentionRouting,
    create_composite_attention_backend,
)
from vllm.v1.attention.backends.fa_utils import get_flash_attn_version
from vllm.v1.attention.backends.flash_attn import FlashAttentionBackend
from vllm.v1.attention.backends.triton_attn import TritonAttentionBackend
from vllm.v1.kv_cache_interface import KVCacheSpec

# Longest query above which the Triton unified kernel leaves its small-query
# configuration band (see `triton_unified_attention.py`).
PREFILL_MIN_QUERY_LEN = 64


class PrefillQueryRouting(CompositeAttentionRouting):
    """Route prefill-shaped batches to variant one and the rest to variant zero."""

    capture_variant: ClassVar[int] = 0

    def __init__(self, layer_names: list[str], vllm_config: VllmConfig) -> None:
        pass

    def select(self, metadata: CommonAttentionMetadata) -> int:
        return int(metadata.max_query_len > PREFILL_MIN_QUERY_LEN)

    @staticmethod
    def get_cudagraph_support(
        vllm_config: VllmConfig, kv_cache_spec: KVCacheSpec
    ) -> AttentionCGSupport:
        # Captured batches are uniform decodes, including spec-decode
        # verification, which stay on the Triton child below the threshold.
        if max_decode_query_len(vllm_config) <= PREFILL_MIN_QUERY_LEN:
            return AttentionCGSupport.UNIFORM_BATCH
        return AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE

    @staticmethod
    def variant_uses_mm_prefix(variant: int) -> bool:
        # Routing is by query length, so either child can see image masks.
        return True


class _FA2Backend(FlashAttentionBackend):
    """FlashAttention 2 on SM8x, restricted to what the composite can verify."""

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major == 8

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype in (None, "auto")

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return False

    @classmethod
    def supports_sink(cls) -> bool:
        return False

    @classmethod
    def supports_mm_prefix(cls) -> bool:
        return False

    @classmethod
    def supports_combination(
        cls,
        head_size: int,
        dtype: torch.dtype,
        kv_cache_dtype: CacheDType | None,
        block_size: int | None,
        use_mla: bool,
        has_sink: bool,
        use_sparse: bool,
        use_mm_prefix: bool,
        device_capability: DeviceCapability,
    ) -> str | None:
        if has_sink:
            return "attention sinks are not routed to FlashAttention 2"
        if use_mm_prefix:
            return "mm_prefix is not routed to FlashAttention 2"
        if not cls.supports_kv_cache_dtype(kv_cache_dtype):
            return "quantized KV cache is not routed to FlashAttention 2"
        reason = super().supports_combination(
            head_size,
            dtype,
            kv_cache_dtype,
            block_size,
            use_mla,
            has_sink,
            use_sparse,
            use_mm_prefix,
            device_capability,
        )
        if reason is not None:
            return reason
        if get_flash_attn_version(head_size=head_size) != 2:
            return "prefill route requires FlashAttention v2"
        return None


TritonFA2Backend = create_composite_attention_backend(
    TritonAttentionBackend,
    _FA2Backend,
    name="TritonFA2Backend",
    backend_name="TRITON_FA2",
    module=__name__,
    routing_policy=PrefillQueryRouting,
    device_major=8,
)
