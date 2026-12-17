# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax M3 block-sparse attention over an NVFP4 K/V cache on ROCm (gfx950).

The cache spec is NVIDIA's, but the bytes inside a page are laid out for the
FlyDSL kernels, so pages are not interchangeable with NVIDIA's.
"""

import weakref
from dataclasses import replace
from typing import Any, ClassVar

import torch

from vllm.config.cache import CacheDType
from vllm.forward_context import get_forward_context
from vllm.models.minimax_m3.amd import akr_attn, akr_config
from vllm.models.minimax_m3.common.sparse_attention import (
    MiniMaxM3SparseBackend,
    MiniMaxM3SparseImpl,
    MiniMaxM3SparseMetadata,
    MiniMaxM3SparseMetadataBuilder,
    minimax_m3_query_token_positions,
)
from vllm.utils.torch_utils import (
    get_dtype_size,
    nvfp4_kv_cache_full_dim,
    nvfp4_split_data_scale,
)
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
    def get_builder_cls() -> type["MiniMaxM3SparseRocmNvfp4MetadataBuilder"]:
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


class _WorkPlans:
    """AITER pa_decode work plans, refreshed in place. With `per_step`, a plan
    is refreshed by the first call of a forward step (or of a CUDA graph
    capture) only and reused by the later layers of that step."""

    def __init__(self, per_step: bool = False) -> None:
        self.per_step = per_step
        self.plans: dict[tuple[int, int, int], Any] = {}
        self.fresh: set[tuple[int, int, int]] = set()
        self.step: tuple[weakref.ref | None, bool] = (None, False)

    def get(
        self, lens: torch.Tensor, key: tuple[int, int, int], max_partitions: int | None
    ) -> Any:
        from aiter.ops.flydsl.pa_decode import plan_pa_decode

        if self.per_step:
            ctx = get_forward_context()
            capturing = torch.cuda.is_current_stream_capturing()
            ref, was_capturing = self.step
            if ref is None or ref() is not ctx or was_capturing != capturing:
                self.step = (weakref.ref(ctx), capturing)
                self.fresh.clear()
            if key in self.fresh:
                return self.plans[key]
            self.fresh.add(key)
        plan = self.plans[key] = plan_pa_decode(
            lens, 1, max_partitions=max_partitions, plan=self.plans.get(key)
        )
        return plan


# Decode plans of the layers whose rows always select their own block.
_STEP_PLANS = _WorkPlans(per_step=True)


class MiniMaxM3SparseRocmNvfp4AiterImpl(MiniMaxM3SparseImpl):
    """AITER FlyDSL paged attention (gfx1250): every query row attends its
    selected pages as a sequence of its own. A side of a block holds its packed
    data, then its block scales (`nvfp4_split_data_scale`)."""

    # Rows of one AITER work plan.
    MAX_ROWS = 4096

    def __init__(self, *args, local_blocks: int = 0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if (self.head_size, self.block_size) != (128, 128):
            raise ValueError(
                "MiniMax M3 NVFP4 KV cache on gfx1250 needs head_dim 128 and "
                f"128-token blocks (got {self.head_size}, {self.block_size})"
            )
        # When the indexer always selects the row's own (last) block, a decode
        # row's sparse context length depends on its position only, the same
        # in every layer, so all layers share one plan per step.
        self._decode_plans = _STEP_PLANS if local_blocks >= 1 else _WorkPlans()

    def _attend(
        self,
        q: torch.Tensor,  # [rows, num_heads, head_dim]
        kv_cache: torch.Tensor,
        sparse_tables: list[tuple[torch.Tensor, torch.Tensor]],  # per KV head
        out: torch.Tensor,
        plans: _WorkPlans,
        max_partitions: int | None = None,
    ) -> None:
        from aiter.ops.flydsl.pa_decode import pa_decode

        group = self.num_heads // self.num_kv_heads
        (k, k_scale), (v, v_scale) = (
            nvfp4_split_data_scale(side)
            for side in kv_cache.split(self.num_kv_heads, dim=1)
        )
        for h, (table, lens) in enumerate(sparse_tables):
            heads = slice(h * group, (h + 1) * group)
            kv_head = slice(h, h + 1)
            for start in range(0, q.shape[0], self.MAX_ROWS):
                rows = slice(start, start + self.MAX_ROWS)
                num_rows = lens[rows].shape[0]
                plan = plans.get(lens[rows], (num_rows, start, h), max_partitions)
                pa_decode(
                    out[rows, heads],
                    q[rows, heads],
                    k[:, kv_head],
                    v[:, kv_head],
                    lens[rows],
                    table[rows],
                    self.scale,
                    1,
                    key_scale=k_scale[:, kv_head],
                    value_scale=v_scale[:, kv_head],
                    work_plan=plan,
                )

    def forward(
        self,
        layer: AttentionLayer,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        output: torch.Tensor,
    ) -> torch.Tensor:
        from vllm.models.minimax_m3.amd.ops.sparse_pa import (
            minimax_m3_build_sparse_block_table_decode,
            minimax_m3_build_sparse_block_table_prefill,
        )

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
        kv_heads = range(self.num_kv_heads)

        if md.num_decodes > 0:
            d = md.decode
            assert d is not None
            tables = [
                minimax_m3_build_sparse_block_table_decode(
                    topk[h : h + 1, :nd],
                    d.block_table,
                    d.seq_lens,
                    d.decode_query_len,
                    block_page_stride=1,
                    pages_per_block=1,
                )
                for h in kv_heads
            ]
            self._attend(q[:nd], kv_cache, tables, out[:nd], self._decode_plans)
        if md.num_prefills > 0:
            p = md.prefill
            assert p is not None
            assert p.query_req_id is not None and p.query_abs_pos is not None
            tables = [
                minimax_m3_build_sparse_block_table_prefill(
                    topk[h : h + 1, nd:num_tokens],
                    p.block_table,
                    p.query_req_id,
                    p.query_abs_pos,
                    block_page_stride=1,
                    pages_per_block=1,
                )
                for h in kv_heads
            ]
            # One partition a row: a prefill batch has more rows than the
            # device runs partitions.
            self._attend(
                q[nd:], kv_cache, tables, out[nd:], _WorkPlans(), max_partitions=1
            )
        return output
