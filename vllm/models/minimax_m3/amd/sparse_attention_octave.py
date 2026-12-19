# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax-M3 sparse attention over an Octave KV cache (ROCm)."""

from dataclasses import replace
from typing import ClassVar

import torch

from vllm.config.cache import CacheDType
from vllm.forward_context import get_forward_context
from vllm.models.minimax_m3.amd.sparse_attention_msa import (
    MiniMaxM3SparseAiterPABackend,
    MiniMaxM3SparseAiterPAMetadataBuilder,
)
from vllm.models.minimax_m3.common.sparse_attention import (
    MiniMaxM3SparseImpl,
    MiniMaxM3SparseMetadata,
    minimax_m3_query_token_positions,
)
from vllm.v1.attention.backend import AttentionLayer, CommonAttentionMetadata
from vllm.v1.attention.ops import rocm_octave
from vllm.v1.kv_cache_interface import AttentionSpec

OCTAVE_KV_DTYPES = ("octave_k3v3", "octave_k3v4")


def _octave_format(cache_dtype: str, head_size: int) -> rocm_octave.OctaveFormat:
    return rocm_octave.OctaveFormat.from_cache_dtype(
        cache_dtype, head_size, rocm_octave.registered_rope_dim(head_size)
    )


class MiniMaxM3SparseRocmOctaveMetadataBuilder(MiniMaxM3SparseAiterPAMetadataBuilder):
    """The page-16 table is only for the MSA indexer's top-k, whose emitted
    attend table this backend does not read."""

    @classmethod
    def supports_varlen_decode(cls) -> bool:
        return False

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> MiniMaxM3SparseMetadata:
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        p = metadata.prefill
        if p is not None and p.query_req_id is None:
            p.query_req_id, p.query_abs_pos = minimax_m3_query_token_positions(
                p.cu_seqlens_q, p.context_lens, metadata.num_prefill_tokens
            )
        return metadata


class MiniMaxM3SparseRocmOctaveBackend(MiniMaxM3SparseAiterPABackend):
    """MiniMax M3 block-sparse attend over packed Octave K/V slots."""

    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = list(OCTAVE_KV_DTYPES)

    @staticmethod
    def get_builder_cls() -> type[MiniMaxM3SparseRocmOctaveMetadataBuilder]:
        return MiniMaxM3SparseRocmOctaveMetadataBuilder

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        """One packed K+V slot per (token, KV head)."""
        if spec.state_content_bytes is not None or not spec.kv_quant_mode.is_octave:
            return spec
        fmt = _octave_format(spec.kv_quant_mode.name.lower(), spec.head_size)
        return replace(spec, state_content_bytes=fmt.slot_bytes)


class MiniMaxM3SparseRocmOctaveImpl(MiniMaxM3SparseImpl):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.fmt = _octave_format(self.kv_cache_dtype, self.head_size)
        # This step's rotated K/V, exact, for its own prefill rows.
        self._exact_kv: tuple[torch.Tensor, torch.Tensor] | None = None

    def store(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        from vllm.models.minimax_m3.amd.ops.octave_sparse import octave_store

        if kv_cache.numel() == 0:
            return
        n = slot_mapping.shape[0]
        self._exact_kv = octave_store(
            key[:n], value[:n], kv_cache, slot_mapping, self.fmt
        )

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        output: torch.Tensor,
    ) -> torch.Tensor:
        from vllm.models.minimax_m3.amd.ops.octave_sparse import (
            octave_sparse_decode,
            octave_sparse_prefill,
        )

        attn_metadata = get_forward_context().attn_metadata
        if not isinstance(attn_metadata, dict):
            return output  # profiling run; caches unbound
        md = attn_metadata[layer.layer_name]  # ty: ignore[missing-attribute]
        assert isinstance(md, MiniMaxM3SparseMetadata)
        nd = md.num_decode_tokens
        num_tokens = md.num_actual_tokens
        topk = layer.topk_indices_buffer  # ty: ignore[missing-attribute]
        assert topk is not None
        q = query[:num_tokens].view(-1, self.num_heads, self.head_size)
        out = output[:num_tokens].view(-1, self.num_heads, self.head_size)
        if md.num_decodes > 0:
            d = md.decode
            assert d is not None
            octave_sparse_decode(
                q[:nd],
                kv_cache,
                topk[:, :nd, :],
                d.block_table,
                d.seq_lens,
                self.num_kv_heads,
                self.scale,
                out[:nd],
                d.decode_query_len,
                self.fmt,
            )
        if md.num_prefills > 0:
            p = md.prefill
            assert p is not None
            assert self._exact_kv is not None and p.query_req_id is not None
            k_ex, v_ex = self._exact_kv
            octave_sparse_prefill(
                q[nd:],
                kv_cache,
                topk[:, nd:num_tokens, :],
                p.block_table,
                p.query_req_id,
                p.query_abs_pos,
                p.max_seq_len,
                self.num_kv_heads,
                self.scale,
                out[nd:],
                self.fmt,
                (k_ex[nd:num_tokens], v_ex[nd:num_tokens]),
            )
        return output
