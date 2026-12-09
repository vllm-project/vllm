# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax M3 block-sparse attention over an NVFP4 K/V cache on ROCm (gfx950).

The cache spec is NVIDIA's, but the bytes inside a page are laid out for the
FlyDSL kernels, so pages are not interchangeable with NVIDIA's.
"""

from dataclasses import dataclass, fields, replace
from typing import ClassVar

import torch

from vllm.config import VllmConfig
from vllm.config.cache import CacheDType
from vllm.forward_context import get_forward_context
from vllm.models.minimax_m3.amd import akr_attn, akr_config
from vllm.models.minimax_m3.common.sparse_attention import (
    MiniMaxM3SparseBackend,
    MiniMaxM3SparseImpl,
    MiniMaxM3SparseMetadata,
    MiniMaxM3SparseMetadataBuilder,
    MiniMaxM3SparsePrefillMetadata,
    minimax_m3_query_token_positions,
)
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import get_dtype_size, nvfp4_kv_cache_full_dim
from vllm.v1.attention.backend import AttentionLayer, CommonAttentionMetadata
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayout


class MiniMaxM3SparseRocmNvfp4MetadataBuilder(MiniMaxM3SparseMetadataBuilder):
    """Adds each prefill token's request and absolute position."""

    @classmethod
    def supports_varlen_decode(cls) -> bool:
        # The NVFP4 decode kernel scores uniform per-request query rows.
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


class MiniMaxM3SparseRocmNvfp4Backend(MiniMaxM3SparseBackend):
    """MiniMax M3 sparse attend over NVFP4 K/V pages (ROCm, gfx950)."""

    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["nvfp4"]

    @staticmethod
    def get_builder_cls() -> type[MiniMaxM3SparseMetadataBuilder]:
        return MiniMaxM3SparseRocmNvfp4MetadataBuilder

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        """Store each head's K and V as two slots of packed data + block scales."""
        if spec.state_content_bytes is not None or not spec.kv_quant_mode.is_nvfp4:
            return spec
        return replace(
            spec,
            num_head_slots=2 * spec.num_kv_heads,
            state_content_bytes=nvfp4_kv_cache_full_dim(spec.head_size)
            * get_dtype_size(spec.dtype),
        )

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...] | None:
        # The kernels read the page stride from stride(0) and address pages in
        # 64 bits, so block-outer packing works too (opt in with BLHNC).
        return (KVCacheLayout.LBHNC, KVCacheLayout.BLHNC)


def rocm_nvfp4_unsupported_reason(
    num_heads: int, num_kv_heads: int, head_dim: int, topk_blocks: int, block_size: int
) -> str | None:
    """Why the ROCm NVFP4 attend cannot serve this layer, None when it can."""
    from vllm.models.minimax_m3.amd.ops.nvfp4_prefill.host import (
        supports_nvfp4_sparse_prefill,
    )

    if not supports_nvfp4_sparse_prefill(
        num_heads, num_kv_heads, head_dim, topk_blocks, block_size
    ):
        return (
            "needs gfx950, head_dim 128, 16 query heads per KV head and 16 "
            f"selected 128-token blocks (got num_heads={num_heads}, "
            f"num_kv_heads={num_kv_heads}, head_dim={head_dim}, "
            f"topk_blocks={topk_blocks}, block_size={block_size})"
        )
    return None


class MiniMaxM3SparseRocmNvfp4Impl(MiniMaxM3SparseImpl):
    """FlyDSL NVFP4 sparse decode (bf16 compute) and prefill (fp16 compute)."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        reason = rocm_nvfp4_unsupported_reason(
            self.num_heads,
            self.num_kv_heads,
            self.head_size,
            self.topk_blocks,
            self.block_size,
        )
        if reason is not None:
            raise ValueError(f"MiniMax M3 NVFP4 KV cache on ROCm {reason}")

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        output: torch.Tensor,
        quant_out: tuple[torch.Tensor, torch.Tensor, int] | None = None,
    ) -> torch.Tensor:
        """`quant_out` (`akr_attn.oproj_quant`): the decode's MXFP8 output."""
        from vllm.models.minimax_m3.amd.ops.nvfp4_prefill.host import (
            minimax_m3_nvfp4_sparse_prefill,
        )
        from vllm.models.minimax_m3.amd.ops.nvfp4_sparse_decode.host import (
            minimax_m3_nvfp4_sparse_decode_fly,
        )

        if akr_config.on("attention"):  # amd_kernels, the same call contract
            minimax_m3_nvfp4_sparse_prefill = akr_attn.kernels().sparse_prefill
        attn_metadata = get_forward_context().attn_metadata
        if not isinstance(attn_metadata, dict):
            return output  # profiling run; caches unbound
        md = attn_metadata[layer.layer_name]  # type: ignore[attr-defined]
        assert isinstance(md, MiniMaxM3SparseMetadata)

        nd = md.num_decode_tokens
        num_tokens = md.num_actual_tokens
        topk = layer.topk_indices_buffer  # type: ignore[attr-defined]
        assert topk is not None
        q = query[:num_tokens].view(-1, self.num_heads, self.head_size)
        out = output[:num_tokens].view(-1, self.num_heads, self.head_size)
        k_scale = layer._k_scale  # type: ignore[attr-defined]
        v_scale = layer._v_scale  # type: ignore[attr-defined]

        if md.num_decodes > 0 and akr_config.on("attention"):
            akr_attn.decode(
                layer,
                q[:nd].contiguous(),
                kv_cache,
                topk[:, :nd, :],
                md.decode,
                self.scale,
                out[:nd],
                k_scale,
                v_scale,
                quant_out,
            )
        elif md.num_decodes > 0:
            d = md.decode
            assert d is not None
            minimax_m3_nvfp4_sparse_decode_fly(
                q[:nd].contiguous(),
                kv_cache,
                topk[:, :nd, :],
                d.block_table,
                d.seq_lens,
                self.scale,
                out[:nd],
                k_scale=k_scale,
                v_scale=v_scale,
                decode_query_len=d.decode_query_len,
            )
        if md.num_prefills > 0:
            p = md.prefill
            assert p is not None
            assert p.query_req_id is not None and p.query_abs_pos is not None
            minimax_m3_nvfp4_sparse_prefill(
                q[nd:],
                kv_cache,
                topk[:, nd:num_tokens, :],
                p.block_table,
                p.query_req_id,
                p.query_abs_pos,
                self.num_kv_heads,
                self.scale,
                out[nd:],
                k_scale=k_scale,
                v_scale=v_scale,
            )
        return output

    def forward_decode_mxfp8(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        out_q: torch.Tensor,
        out_scale: torch.Tensor,
    ) -> None:
        """`forward` of a decode-only batch with the output emitted as MXFP8
        (E4M3 values `out_q` [tokens, H * D], row-major E8M0 scales
        `out_scale` [tokens, H * D / 32]) for the o_proj that follows, instead
        of bf16. Equal to `mxfp8_e4m3_quantize` of the bf16 output."""
        from vllm.models.minimax_m3.amd.ops.nvfp4_sparse_decode.host import (
            minimax_m3_nvfp4_sparse_decode_fly,
        )

        md = get_forward_context().attn_metadata[layer.layer_name]  # type: ignore[attr-defined,index]
        assert isinstance(md, MiniMaxM3SparseMetadata)
        assert md.num_prefills == 0 and md.num_decodes > 0
        d = md.decode
        assert d is not None
        nd = md.num_decode_tokens
        topk = layer.topk_indices_buffer  # type: ignore[attr-defined]
        assert topk is not None
        q = query[:nd].view(-1, self.num_heads, self.head_size)
        minimax_m3_nvfp4_sparse_decode_fly(
            q.contiguous(),
            kv_cache,
            topk[:, :nd, :],
            d.block_table,
            d.seq_lens,
            self.scale,
            None,
            k_scale=layer._k_scale,  # type: ignore[attr-defined]
            v_scale=layer._v_scale,  # type: ignore[attr-defined]
            decode_query_len=d.decode_query_len,
            out_q=out_q[:nd],
            out_scale=out_scale[:nd],
        )


def nvfp4_dequant_page_budget(vllm_config: VllmConfig, block_size: int) -> int:
    """Pages a prefill batch dequantizes at most: always one full-length
    request. Larger batches decode the NVFP4 pages in-kernel instead."""
    scheduler_config = vllm_config.scheduler_config
    return cdiv(
        max(
            vllm_config.model_config.max_model_len,
            4 * scheduler_config.max_num_batched_tokens,
        ),
        block_size,
    )


@dataclass
class MiniMaxM3SparseRocmNvfp4TritonPrefillMetadata(MiniMaxM3SparsePrefillMetadata):
    """Adds the compact cache a prefill batch dequantizes its NVFP4 pages into
    (``minimax_m3_nvfp4_kv_dequant_layout``). Batches over the budget keep the
    base metadata and attend the NVFP4 pages in the kernel."""

    dequant_page_start: torch.Tensor | None = None
    dequant_block_table: torch.Tensor | None = None


class MiniMaxM3SparseRocmNvfp4TritonMetadataBuilder(MiniMaxM3SparseMetadataBuilder):
    """Adds the compact layout prefill dequantizes its NVFP4 pages into."""

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.max_dequant_pages = nvfp4_dequant_page_budget(
            vllm_config, kv_cache_spec.block_size
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> MiniMaxM3SparseMetadata:
        from vllm.models.minimax_m3.amd.ops.nvfp4_triton import (
            minimax_m3_nvfp4_kv_dequant_layout,
        )

        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        p = metadata.prefill
        if p is not None and p.total_kv_blocks <= self.max_dequant_pages:
            page_start, block_table = minimax_m3_nvfp4_kv_dequant_layout(
                p.seq_lens, p.max_seq_len
            )
            metadata.prefill = MiniMaxM3SparseRocmNvfp4TritonPrefillMetadata(
                **{f.name: getattr(p, f.name) for f in fields(p)},
                dequant_page_start=page_start,
                dequant_block_table=block_table,
            )
        return metadata


class MiniMaxM3SparseRocmNvfp4TritonBackend(MiniMaxM3SparseRocmNvfp4Backend):
    """The same NVFP4 pages, attended by the portable Triton kernels (gfx1250)."""

    @staticmethod
    def get_builder_cls() -> type["MiniMaxM3SparseRocmNvfp4TritonMetadataBuilder"]:
        return MiniMaxM3SparseRocmNvfp4TritonMetadataBuilder


class MiniMaxM3SparseRocmNvfp4TritonImpl(MiniMaxM3SparseImpl):
    """Triton sparse attend over NVFP4 pages (gfx1250): decode reads them
    in-kernel, prefill attends a dequantized bf16 copy when the batch fits."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if (self.head_size, self.block_size) != (128, 128):
            raise ValueError(
                "MiniMax M3 Triton NVFP4 attend needs head_dim 128 and 128-token "
                f"blocks (got {self.head_size}, {self.block_size})"
            )

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        output: torch.Tensor,
    ) -> torch.Tensor:
        from vllm.models.minimax_m3.amd.ops.nvfp4_triton import (
            minimax_m3_nvfp4_kv_dequant_pages,
        )
        from vllm.models.minimax_m3.amd.ops.sparse_attn import minimax_m3_sparse_attn
        from vllm.models.minimax_m3.amd.ops.sparse_attn_nvfp4 import (
            minimax_m3_sparse_attn_decode_nvfp4,
            minimax_m3_sparse_attn_nvfp4,
        )

        attn_metadata = get_forward_context().attn_metadata
        if not isinstance(attn_metadata, dict):
            return output  # profiling run; caches unbound
        main_md = attn_metadata[layer.layer_name]  # type: ignore[attr-defined]
        assert isinstance(main_md, MiniMaxM3SparseMetadata)

        nd = main_md.num_decode_tokens
        num_tokens = main_md.num_actual_tokens
        # Indexer top-k from the shared buffer: decode [:, :nd], prefill [:, nd:].
        topk = layer.topk_indices_buffer  # type: ignore[attr-defined]
        assert topk is not None
        hd = self.head_size
        q = query[:num_tokens].view(-1, self.num_heads, hd)
        out = output[:num_tokens].view(-1, self.num_heads, hd)
        k_scale = getattr(layer, "_k_scale", None)
        v_scale = getattr(layer, "_v_scale", None)

        if main_md.num_decodes > 0:
            d = main_md.decode
            assert d is not None
            minimax_m3_sparse_attn_decode_nvfp4(
                q[:nd],
                kv_cache,
                topk[:, :nd, :],
                d.block_table,
                d.seq_lens,
                self.num_kv_heads,
                self.scale,
                out[:nd],
                d.decode_query_len,
                k_scale=k_scale,
                v_scale=v_scale,
                query_start_loc=d.query_start_loc,
                token_to_req_indices=d.token_to_req_indices,
            )

        if main_md.num_prefills > 0:
            p = main_md.prefill
            assert p is not None
            args = (
                p.cu_seqlens_q,
                p.seq_lens,
                p.context_lens,
                p.max_query_len,
                self.num_kv_heads,
                self.scale,
                out[nd:],
            )
            if (
                isinstance(p, MiniMaxM3SparseRocmNvfp4TritonPrefillMetadata)
                and p.dequant_block_table is not None
                and not torch.cuda.is_current_stream_capturing()
            ):
                # Decode each attended NVFP4 page once instead of once per
                # query tile, then run the bf16 attend over the compact copy.
                assert p.dequant_page_start is not None
                compact = minimax_m3_nvfp4_kv_dequant_pages(
                    kv_cache,
                    p.block_table,
                    p.seq_lens,
                    p.dequant_page_start,
                    p.dequant_block_table.shape[1],
                    p.total_kv_blocks,
                    k_scale,
                    v_scale,
                    q.dtype,
                )
                minimax_m3_sparse_attn(
                    q[nd:],
                    compact,
                    topk[:, nd:num_tokens, :],
                    p.dequant_block_table,
                    *args,
                )
            else:
                minimax_m3_sparse_attn_nvfp4(
                    q[nd:],
                    kv_cache,
                    topk[:, nd:num_tokens, :],
                    p.block_table,
                    *args,
                    k_scale=k_scale,
                    v_scale=v_scale,
                )
        return output
