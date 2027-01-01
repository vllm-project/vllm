# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass
from typing import ClassVar

import torch

from vllm._aiter_ops import rocm_aiter_ops
from vllm.v1.attention.backend import (
    AttentionCGSupport,
    AttentionType,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.rocm_aiter_unified_attn import (
    RocmAiterUnifiedAttentionBackend,
    RocmAiterUnifiedAttentionImpl,
    RocmAiterUnifiedAttentionMetadataBuilder,
)
from vllm.v1.attention.backends.rocm_attn import RocmAttentionMetadata
from vllm.v1.attention.ops.prefix_prefill import context_attention_fwd
from vllm.v1.kv_cache_interface import is_quantized_kv_cache


@dataclass
class RocmAiterHybridAttentionMetadata:
    base: RocmAttentionMetadata
    no_cached_tokens: bool = False
    decode: RocmAttentionMetadata | None = None
    decode_tokens: torch.Tensor | None = None


class RocmAiterHybridAttentionMetadataBuilder(RocmAiterUnifiedAttentionMetadataBuilder):
    _cudagraph_support: ClassVar[AttentionCGSupport] = (
        AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
    )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> RocmAttentionMetadata | RocmAiterHybridAttentionMetadata:
        base = super().build(common_prefix_len, common_attn_metadata, fast_build)
        if base.max_query_len == 1:
            return base
        metadata = RocmAiterHybridAttentionMetadata(base)
        seq_lens = common_attn_metadata.seq_lens_cpu_upper_bound
        starts = common_attn_metadata.query_start_loc_cpu
        query_lens = starts.diff()
        if seq_lens is not None:
            metadata.no_cached_tokens = torch.equal(
                query_lens.long(), seq_lens[: len(query_lens)].long()
            )
        rows = (query_lens == 1).nonzero().flatten()
        n = len(rows)
        if n > 0:
            device = base.seq_lens.device
            metadata.decode_tokens = starts[rows].long().to(device, non_blocking=True)
            decode_starts = torch.arange(n + 1, dtype=torch.int32)
            max_seq_len = base.max_seq_len
            if seq_lens is not None:
                seq_lens = seq_lens[rows]
                max_seq_len = int(seq_lens.max())
            rows = rows.to(device, non_blocking=True)
            metadata.decode = super().build(
                common_prefix_len,
                common_attn_metadata.replace(
                    num_reqs=n,
                    num_actual_tokens=n,
                    max_query_len=1,
                    max_seq_len=max_seq_len,
                    query_start_loc=decode_starts.to(device, non_blocking=True),
                    query_start_loc_cpu=decode_starts,
                    seq_lens=base.seq_lens[rows],
                    seq_lens_cpu_upper_bound=seq_lens,
                    block_table_tensor=base.block_table[rows],
                ),
                fast_build,
            )
        return metadata


class RocmAiterHybridAttentionBackend(RocmAiterUnifiedAttentionBackend):
    @classmethod
    def get_preferred_block_size(cls, default_block_size: int) -> int:
        return 16

    @staticmethod
    def get_name() -> str:
        return "ROCM_AITER_HYBRID_ATTN"

    @staticmethod
    def get_impl_cls() -> type["RocmAiterHybridAttentionImpl"]:
        return RocmAiterHybridAttentionImpl

    @staticmethod
    def get_builder_cls() -> type["RocmAiterHybridAttentionMetadataBuilder"]:
        return RocmAiterHybridAttentionMetadataBuilder


class RocmAiterHybridAttentionImpl(RocmAiterUnifiedAttentionImpl):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.supports_quant_query_input = False
        from vllm.platforms.rocm import get_cdna_version

        self.unroll_4_spills = (
            get_cdna_version() == 3
            and self.head_size > 128
            and self.sliding_window[0] < 0
        )

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: RocmAttentionMetadata | RocmAiterHybridAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mixed = isinstance(attn_metadata, RocmAiterHybridAttentionMetadata)
        if not mixed or self.attn_type != AttentionType.DECODER:
            return super().forward(
                layer,
                query,
                key,
                value,
                kv_cache,
                attn_metadata.base if mixed else attn_metadata,
                output,
                output_scale,
                output_block_scale,
            )
        if output_block_scale is not None:
            raise NotImplementedError(
                "fused block_scale output quantization is not supported"
                " for RocmAiterHybridAttentionImpl"
            )

        key_cache, value_cache = self._prefill_views(
            kv_cache, attn_metadata.no_cached_tokens
        )
        base = attn_metadata.base
        n = base.num_actual_tokens
        context_attention_fwd(
            q=query[:n],
            k=key[:n],
            v=value[:n],
            o=output[:n],
            kv_cache_dtype=self.kv_cache_dtype,
            k_cache=key_cache,
            v_cache=value_cache,
            b_loc=base.block_table,
            b_start_loc=base.query_start_loc,
            b_seq_len=base.seq_lens,
            max_seq_len=base.max_seq_len,
            max_input_len=base.max_query_len,
            k_scale=layer._k_scale,
            v_scale=layer._v_scale,
            alibi_slopes=self.alibi_slopes,
            sliding_window=self.sliding_window[0] + 1,
            sm_scale=self.scale,
            skip_decode=True,
            fp8_out_scale=output_scale,
            sinks=self.sinks,
            causal=base.causal,
            cache_unroll=self._cache_unroll(kv_cache, attn_metadata.no_cached_tokens),
        )
        if attn_metadata.decode is not None:
            tokens = attn_metadata.decode_tokens
            output[tokens] = super().forward(
                layer,
                query[tokens],
                key,
                value,
                kv_cache,
                attn_metadata.decode,
                output.new_empty(len(tokens), *output.shape[1:]),
                output_scale,
            )
        return output

    def _cache_unroll(
        self, kv_cache: torch.Tensor, no_cached_tokens: bool
    ) -> int | None:
        if no_cached_tokens or not self.unroll_4_spills:
            return None
        # Unroll 4 spills here; it only repays that in short blocks past 2 GiB.
        long_blocks = kv_cache.shape[2] >= 2048
        within_2gb = kv_cache.untyped_storage().size() <= 2**31 - 1
        return 1 if long_blocks or within_2gb else None

    def _prefill_views(
        self, kv_cache: torch.Tensor, no_cached_tokens: bool
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key_cache, value_cache = self._split_kv_cache(kv_cache)
        if is_quantized_kv_cache(self.kv_cache_dtype):
            key_cache = key_cache.view(self.fp8_dtype)
            value_cache = value_cache.view(self.fp8_dtype)
        nb, bs, nkv, hd = key_cache.shape
        x = 16 // key_cache.element_size()
        if no_cached_tokens:
            stride = key_cache.stride(0)
            return (
                key_cache.as_strided(
                    (nb, nkv, hd // x, bs, x), (stride, hd * bs, x * bs, x, 1)
                ),
                key_cache.as_strided((nb, nkv, hd, bs), (stride, hd * bs, bs, 1)),
            )
        return (
            key_cache.unflatten(-1, (hd // x, x)).permute(0, 2, 3, 1, 4),
            value_cache.permute(0, 2, 3, 1),
        )

    def fused_qk_norm_mrope_kvcache_supported(self) -> bool:
        return False

    def fused_v_norm_kvcache_supported(self) -> bool:
        return False

    def do_qk_norm_rope_kvcache_update(
        self,
        layer,
        qkv: torch.Tensor,
        q_out: torch.Tensor,
        k_out: torch.Tensor,
        positions: torch.Tensor,
        q_weight: torch.Tensor,
        k_weight: torch.Tensor,
        rms_norm_eps: float,
        cos_sin_cache: torch.Tensor,
        is_neox: bool,
        kv_cache: torch.Tensor,
        layer_slot_mapping: torch.Tensor,
        q_out_fp8: torch.Tensor | None = None,
        q_scale: torch.Tensor | None = None,
        v_norm: bool = False,
    ):
        key_cache, value_cache = self._split_kv_cache(kv_cache)
        rocm_aiter_ops.do_qk_norm_rope_kvcache_update(
            qkv=qkv,
            q_weight=q_weight,
            k_weight=k_weight,
            cos_sin_cache=cos_sin_cache,
            positions=positions,
            num_heads_q=self.num_heads,
            num_heads_k=self.num_kv_heads,
            head_dim=self.head_size,
            is_neox=is_neox,
            rms_norm_eps=rms_norm_eps,
            q_out=q_out,
            k_out=k_out,
            key_cache=key_cache,
            value_cache=value_cache,
            slot_mapping=layer_slot_mapping,
            k_scale=layer._k_scale_cpu,
            v_scale=layer._v_scale_cpu,
            kv_cache_dtype=self.kv_cache_dtype,
            use_shuffle_layout=False,
            return_kv=True,
            q_out_fp8=q_out_fp8,
            q_scale=q_scale,
            v_norm=v_norm,
        )
