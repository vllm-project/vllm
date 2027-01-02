# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Page-local key centering and full-precision prefix for Triton INT4."""

from dataclasses import replace
from functools import cache

import torch

from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionImpl,
)
from vllm.v1.attention.ops.int4_per_token_head import (
    reshape_and_cache_int4,
    unified_attention_int4,
)
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.kv_cache_layout import KVCacheLayout


@cache
def protected_int4_backend(
    backend: type[AttentionBackend],
    cache_dtype: str,
    num_sink_tokens: int,
    dtype: torch.dtype,
) -> type[AttentionBackend]:
    if backend is not TritonAttentionBackend or cache_dtype != "int4_per_token_head":
        raise ValueError("Key centering requires Triton int4_per_token_head attention")

    class ProtectedImpl(ProtectedInt4Impl):
        sink_count = num_sink_tokens

    class ProtectedBackend(TritonAttentionBackend):
        @staticmethod
        def get_impl_cls() -> type[ProtectedInt4Impl]:
            return ProtectedImpl

        @classmethod
        def supported_kv_cache_layouts(cls):
            return (KVCacheLayout.LBHNC,)

        @classmethod
        def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
            if spec.state_content_bytes is not None:
                return spec
            if spec.head_size != spec.head_size_v or spec.head_size % 8:
                raise ValueError(
                    "Protected INT4 requires equal K/V sizes divisible by 8"
                )
            if num_sink_tokens > spec.block_size:
                raise ValueError("num_sink_tokens must fit in one KV block")
            vector_bytes = spec.head_size * dtype.itemsize
            extra = 2 * (1 + num_sink_tokens) * vector_bytes
            content = (
                spec.head_size + 8 + (extra + spec.block_size - 1) // spec.block_size
            )
            return replace(spec, state_content_bytes=content)

    return ProtectedBackend


def split_int4_pages(
    kv_cache: torch.Tensor, head_size: int, sink_count: int, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split each HND page into INT4 slots and [mean1, mean2, K0, V0, ...]."""
    blocks, heads, tokens, _ = kv_cache.shape
    pages = kv_cache.view(blocks, heads, -1)
    split = tokens * (head_size + 8)
    packed = pages[..., :split].view(blocks, heads, tokens, head_size + 8)
    count = 2 * (1 + sink_count)
    size = count * head_size * dtype.itemsize
    prefix = (
        pages[..., split : split + size]
        .view(dtype)
        .view(blocks, heads, count, head_size)
    )
    return packed, prefix


class ProtectedInt4Impl(TritonAttentionImpl):
    sink_count: int

    def cache_views(self, kv_cache: torch.Tensor, dtype: torch.dtype):
        packed, prefix = split_int4_pages(
            kv_cache, self.head_size, self.sink_count, dtype
        )
        key_cache, value_cache = self._pth_key_value_caches(packed)
        return key_cache, value_cache, prefix

    def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
        key_cache, value_cache, prefix = self.cache_views(kv_cache, key.dtype)
        num_tokens = slot_mapping.shape[0]
        reshape_and_cache_int4(
            key[:num_tokens],
            value[:num_tokens],
            key_cache,
            value_cache,
            slot_mapping,
            k_scale_cache=self._k_scale_cache,
            v_scale_cache=self._v_scale_cache,
            prefix=prefix,
        )

    def forward(
        self,
        layer,
        query,
        key,
        value,
        kv_cache,
        attn_metadata,
        output,
        output_scale=None,
        output_block_scale=None,
    ):
        if attn_metadata is None:
            return output.zero_()
        if attn_metadata.causal is not True or output_block_scale is not None:
            raise ValueError(
                "Protected INT4 requires causal attention without block scales"
            )
        key_cache, value_cache, prefix = self.cache_views(kv_cache, query.dtype)
        count = attn_metadata.num_actual_tokens
        unified_attention_int4(
            query[:count],
            key_cache,
            value_cache,
            output[:count],
            cu_seqlens_q=attn_metadata.query_start_loc,
            max_seqlen_q=attn_metadata.max_query_len,
            seqused_k=attn_metadata.seq_lens,
            max_seqlen_k=attn_metadata.max_seq_len,
            softmax_scale=self.scale,
            window_size=self.sliding_window,
            block_table=attn_metadata.block_table,
            softcap=self.logits_soft_cap,
            sinks=self.sinks,
            alibi_slopes=self.alibi_slopes,
            use_alibi_sqrt=self.use_alibi_sqrt,
            qq_bias=None,
            output_scale=output_scale,
            mm_prefix_range=attn_metadata.mm_prefix_range_tensor
            if layer.use_mm_prefix
            else None,
            k_scale_cache=self._k_scale_cache,
            v_scale_cache=self._v_scale_cache,
            seq_threshold_3D=attn_metadata.seq_threshold_3D,
            num_par_softmax_segments=attn_metadata.num_par_softmax_segments,
            softmax_segm_output=attn_metadata.softmax_segm_output,
            softmax_segm_max=attn_metadata.softmax_segm_max,
            softmax_segm_expsum=attn_metadata.softmax_segm_expsum,
            prefix=prefix,
        )
        return output
