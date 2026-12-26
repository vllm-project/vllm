# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Native Triton Packed Q4 KV-cache attention backend for vLLM.

Stores K and V compressed as per-group-32 affine unsigned 4-bit codes with FP16
scale and offset (`(5 * head_size) // 4` bytes per token per KV head, 3.2x
smaller than BF16/FP16). Both decode and prefill read directly from the packed
paged cache without staging a temporary full-precision KV buffer.
"""

from dataclasses import dataclass, replace
from typing import Any, ClassVar

import torch

from vllm.config import VllmConfig
from vllm.config.cache import CacheDType
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionLayer,
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.attention.ops.triton_packed_q4_attn import (
    SUPPORTED_HEAD_SIZES,
    packed_q4_slot_bytes,
    triton_packed_q4_decode,
    triton_packed_q4_prefill,
    triton_packed_q4_write,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayout


class PackedQ4AttentionBackend(AttentionBackend):
    """Attention backend using native Triton Packed Q4 KV-cache compression."""

    accept_output_buffer: bool = True
    forward_includes_kv_cache_update: bool = False

    supported_dtypes: ClassVar[list[torch.dtype]] = [
        torch.bfloat16,
        torch.float16,
    ]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["packed_q4"]

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        """Publish packed Q4 slot bytes per (token, kv_head)."""
        if spec.state_content_bytes is not None or not spec.kv_quant_mode.is_packed_q4:
            return spec
        return replace(spec, state_content_bytes=packed_q4_slot_bytes(spec.head_size))

    @staticmethod
    def get_name() -> str:
        return "PACKED_Q4"

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (KVCacheLayout.LBNHC,)

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: AttentionSpec | None = None,
    ) -> list[int | MultipleOf]:
        del kv_cache_spec
        return [MultipleOf(32)]

    @classmethod
    def get_preferred_block_size(cls, default_block_size: int) -> int:
        return 64 if default_block_size < 64 else default_block_size

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return attn_type == AttentionType.DECODER

    @classmethod
    def supports_per_head_quant_scales(cls) -> bool:
        return False

    @classmethod
    def supports_kv_cache_dtype(cls, kv_cache_dtype: CacheDType | None) -> bool:
        return kv_cache_dtype == "packed_q4"

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size in SUPPORTED_HEAD_SIZES

    @classmethod
    def supports_sink(cls) -> bool:
        return False

    @staticmethod
    def get_impl_cls() -> type["PackedQ4AttentionImpl"]:
        return PackedQ4AttentionImpl

    @staticmethod
    def get_builder_cls() -> type["PackedQ4MetadataBuilder"]:
        return PackedQ4MetadataBuilder


@dataclass
class PackedQ4Metadata(AttentionMetadata):
    """Metadata for Packed Q4 attention."""

    seq_lens: torch.Tensor
    slot_mapping: torch.Tensor
    block_table: torch.Tensor
    query_start_loc: torch.Tensor
    num_actual_tokens: int
    max_query_len: int
    max_seq_len: int
    is_prefill: bool
    num_decodes: int
    num_prefills: int


class PackedQ4MetadataBuilder(AttentionMetadataBuilder[PackedQ4Metadata]):
    """Builds PackedQ4Metadata from scheduler output."""

    kv_cache_spec: AttentionSpec
    _cudagraph_support: ClassVar[AttentionCGSupport] = (
        AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
    )

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=False)

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> PackedQ4Metadata:
        attn_metadata = self.build(0, common_attn_metadata)
        attn_metadata.seq_lens.fill_(1)
        return attn_metadata

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> PackedQ4Metadata:
        del common_prefix_len, fast_build
        cam = common_attn_metadata
        assert self.reorder_batch_threshold is not None
        num_decodes, num_prefills, _, _ = split_decodes_and_prefills(
            cam, decode_threshold=self.reorder_batch_threshold
        )
        return PackedQ4Metadata(
            seq_lens=cam.seq_lens,
            slot_mapping=cam.slot_mapping,
            block_table=cam.block_table_tensor,
            query_start_loc=cam.query_start_loc,
            num_actual_tokens=cam.num_actual_tokens,
            max_query_len=cam.max_query_len,
            max_seq_len=cam.max_seq_len,
            is_prefill=(cam.max_query_len > 1),
            num_decodes=num_decodes,
            num_prefills=num_prefills,
        )


class PackedQ4AttentionImpl(AttentionImpl[PackedQ4Metadata]):
    """Native Triton Packed Q4 KV-cache attention implementation."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None = None,
        attn_type: AttentionType = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        sinks: torch.Tensor | None = None,
        **extra_impl_args: Any,
    ) -> None:
        del extra_impl_args
        if alibi_slopes is not None:
            raise NotImplementedError("PackedQ4Attention does not support ALiBi.")
        if sliding_window is not None:
            raise NotImplementedError(
                "PackedQ4Attention does not support sliding window attention; "
                "use --kv-cache-dtype-skip-layers sliding_window for hybrid models."
            )
        if logits_soft_cap is not None and logits_soft_cap != 0.0:
            raise NotImplementedError(
                "PackedQ4Attention does not support logits soft capping."
            )
        if sinks is not None:
            raise NotImplementedError("PackedQ4Attention does not support sinks.")
        if attn_type != AttentionType.DECODER:
            raise NotImplementedError(
                f"PackedQ4Attention only supports DECODER attention, got {attn_type}."
            )
        if kv_sharing_target_layer_name is not None:
            raise NotImplementedError("PackedQ4Attention does not support KV sharing.")
        if head_size not in SUPPORTED_HEAD_SIZES:
            raise ValueError(
                f"PackedQ4Attention supports head_size in {SUPPORTED_HEAD_SIZES}, "
                f"got {head_size}."
            )

        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.max_num_splits = 128

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        del layer
        num_tokens = slot_mapping.shape[0]
        if num_tokens <= 0:
            return
        k = key[:num_tokens].view(num_tokens, self.num_kv_heads, self.head_size)
        v = value[:num_tokens].view(num_tokens, self.num_kv_heads, self.head_size)
        triton_packed_q4_write(k, v, kv_cache, slot_mapping)

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: PackedQ4Metadata | None,
        output: torch.Tensor | None = None,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del layer, key, value
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(
                "PackedQ4Attention does not support fused output quantization."
            )
        if output is None:
            output = torch.empty_like(query)
        if attn_metadata is None:
            return output.zero_()

        q3 = query.view(-1, self.num_heads, self.head_size)
        out3 = output.view(-1, self.num_heads, self.head_size)

        if attn_metadata.is_prefill:
            triton_packed_q4_prefill(
                query=q3,
                kv_cache=kv_cache,
                output=out3,
                query_start_loc=attn_metadata.query_start_loc,
                seq_lens=attn_metadata.seq_lens,
                block_table=attn_metadata.block_table,
                scale=self.scale,
                max_query_len=attn_metadata.max_query_len,
                max_seq_len=attn_metadata.max_seq_len,
                num_actual_tokens=attn_metadata.num_actual_tokens,
                has_decodes=(attn_metadata.num_decodes > 0),
                max_num_splits=self.max_num_splits,
            )
        else:
            triton_packed_q4_decode(
                query=q3,
                kv_cache=kv_cache,
                output=out3,
                query_start_loc=attn_metadata.query_start_loc,
                seq_lens=attn_metadata.seq_lens,
                block_table=attn_metadata.block_table,
                scale=self.scale,
                max_num_splits=self.max_num_splits,
            )
        return output
