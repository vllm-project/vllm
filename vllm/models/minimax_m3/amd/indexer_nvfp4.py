# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax M3 lightning indexer over NVFP4 index-K pages on ROCm (gfx950).

Keys score as `e4m3_rn_satfinite(e2m1 * scale)` with AITER's init / local
sentinels; the top-k writes logical block ids for the NVFP4 attend, no page
table. With `indexer_decode_cp` at TP4, decode steps 4/8 rows
per request (DSpark 3/7) and at most 256 4-row requests score
context-parallel (`ops/index_cp`).
"""

from dataclasses import dataclass, fields

import torch

from vllm.config import VllmConfig, get_current_vllm_config
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.models.minimax_m3.amd import akr_attn, akr_config
from vllm.models.minimax_m3.amd.indexer_msa import (
    MSA_INDEX_HEAD_DIM,
    MSA_SCORE_TYPE,
    MSA_SPARSE_BLOCK_SIZE,
    MSA_TOPK_BLOCKS,
    MiniMaxM3IndexerMSABackend,
    MiniMaxM3IndexerMSAMetadata,
    _score_width,
)
from vllm.models.minimax_m3.amd.sparse_attention_nvfp4 import (
    nvfp4_dequant_page_budget,
)
from vllm.models.minimax_m3.common.indexer import (
    MiniMaxM3IndexerBackend,
    MiniMaxM3IndexerDecodeMetadata,
    MiniMaxM3IndexerImpl,
    MiniMaxM3IndexerMetadata,
    MiniMaxM3IndexerPrefillMetadata,
    MiniMaxM3IndexerTritonImpl,
    MiniMaxM3IndexerTritonMetadataBuilder,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker.ubatching import dbo_enabled

logger = init_logger(__name__)

# Index heads per rank (TP4 / TP2 / TP1).
NUM_INDEX_HEADS = (1, 2, 4)
# Decode CP: rows per request (DSpark 3); DSpark 7 splits each request in two.
CP_QUERY_LEN = 4
# DSpark 7 steps with fewer requests than this score locally: CP's cross-rank
# hops cost a fixed ~13 us a layer, more than the single-head scorer below it.
# The batch's context is unknown at CUDA graph capture, so the gate is by count.
CP_MIN_REQS = 3


def _cp_requests(
    d: MiniMaxM3IndexerDecodeMetadata,
) -> tuple[torch.Tensor, torch.Tensor]:
    """DSpark 7's 8-row requests as 4-row CP requests: two on its block table
    row, the first 4 tokens shorter, so every row keeps its causal length.

    The scorer takes 8-row requests directly (one page read for both halves);
    this split form is kept as the reference the tests compare against."""
    if d.decode_query_len == CP_QUERY_LEN:
        return d.block_table, d.seq_lens
    first = (d.seq_lens - CP_QUERY_LEN).clamp_(min=0)  # padding stays 0
    seq_lens = torch.stack((first, d.seq_lens), dim=1).flatten()
    return d.block_table.repeat_interleave(2, dim=0), seq_lens


def rocm_nvfp4_indexer_unsupported_reason(
    *,
    topk_blocks: int,
    sparse_block_size: int,
    num_index_heads: int,
    index_head_dim: int,
    score_type: str,
) -> str | None:
    """Why the ROCm NVFP4 indexer cannot serve this config, None when it can."""
    if not current_platform.is_rocm():
        return "needs ROCm"
    from vllm.platforms.rocm import on_gfx950

    if not on_gfx950():
        return "needs gfx950"
    if (topk_blocks, sparse_block_size, index_head_dim, score_type) != (
        MSA_TOPK_BLOCKS,
        MSA_SPARSE_BLOCK_SIZE,
        MSA_INDEX_HEAD_DIM,
        MSA_SCORE_TYPE,
    ):
        return (
            f"needs topk_blocks={MSA_TOPK_BLOCKS}, block_size="
            f"{MSA_SPARSE_BLOCK_SIZE}, index_head_dim={MSA_INDEX_HEAD_DIM} and "
            f"score_type={MSA_SCORE_TYPE!r}"
        )
    if num_index_heads not in NUM_INDEX_HEADS:
        return f"needs num_index_heads in {NUM_INDEX_HEADS}, got {num_index_heads}"
    return None


def init_rocm_nvfp4_indexer_decode_cp(max_model_len: int) -> bool:
    """Set up decode CP if configured (a TP collective); returns whether it is on."""
    from vllm.distributed import get_tensor_model_parallel_world_size

    from .ops.index_cp import host as index_cp

    if not get_current_vllm_config().attention_config.indexer_decode_cp:
        return False
    if get_tensor_model_parallel_world_size() != index_cp.WORLD:
        logger.warning_once(
            "indexer_decode_cp needs TP %d on ROCm; scoring decode locally.",
            index_cp.WORLD,
        )
        return False
    index_cp.init(
        torch.device("cuda", torch.accelerator.current_device_index()),
        _score_width(max_model_len, MSA_SPARSE_BLOCK_SIZE),
    )
    if index_cp.get() is None:
        return False
    logger.info_once("MiniMax M3 NVFP4 indexer: decode context parallelism on (TP4)")
    return True


class MiniMaxM3IndexerRocmNvfp4Impl(MiniMaxM3IndexerImpl):
    """FlyDSL NVFP4 index scores + top-k block ids for prefill and decode."""

    # Its builder materializes the prefill rows' block counts.
    indexer_backend_cls = MiniMaxM3IndexerMSABackend

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        if self.indexer_kv_dtype != "nvfp4":
            raise ValueError(
                f"{type(self).__name__} requires indexer_kv_dtype='nvfp4', got "
                f"{self.indexer_kv_dtype!r}"
            )
        reason = rocm_nvfp4_indexer_unsupported_reason(
            topk_blocks=self.topk_blocks,
            sparse_block_size=self.block_size,
            num_index_heads=self.num_index_heads,
            index_head_dim=self.index_head_dim,
            score_type=self.score_type,
        )
        if reason is not None:
            raise ValueError(f"MiniMax M3 NVFP4 indexer on ROCm {reason}")
        # the prefill top-16 on amd_kernels (route "indexer") unless it says why not
        self.akr_prefill = akr_config.on("indexer")
        if self.akr_prefill and (why := akr_attn.index_prefill_blocker(self)):
            logger.warning_once("amd_kernels prefill indexer stays stock (%s)", why)
            self.akr_prefill = False

    def _new_score(self, rows: int, max_seq_len: int) -> torch.Tensor:
        """Uninitialized: the scorer writes every block the top-k reads."""
        return torch.empty(
            (
                self.num_index_heads,
                rows,
                _score_width(max_seq_len, self.block_size),
            ),
            dtype=torch.float32,
            device=self.index_cache.kv_cache.device,
        )

    def _decode_cp(self, num_decodes: int, query_len: int):
        from .ops.index_cp import host as index_cp

        cp = index_cp.get()
        if (
            cp is None
            # The push has no back-pressure; under DBO no all-reduce orders it.
            or dbo_enabled()
            or (query_len == 2 * CP_QUERY_LEN and num_decodes < CP_MIN_REQS)
            or self.num_index_heads != 1
            or query_len not in (CP_QUERY_LEN, 2 * CP_QUERY_LEN)
            or num_decodes * query_len > cp.max_rows
        ):
            return None
        return cp

    def forward(
        self,
        index_query: torch.Tensor,
        **_aiter_table_args,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        from .ops.index_topk_decode.host import (
            minimax_m3_index_topk_decode_indices,
            minimax_m3_index_topk_prefill_indices,
        )
        from .ops.nvfp4_index_decode.host import minimax_m3_nvfp4_index_score_decode
        from .ops.nvfp4_index_prefill.host import (
            minimax_m3_nvfp4_index_score_prefill,
        )

        attn_metadata = get_forward_context().attn_metadata
        if not isinstance(attn_metadata, dict):
            return None, None  # profiling run; caches unbound
        md = attn_metadata[self.index_cache.prefix]
        assert isinstance(md, MiniMaxM3IndexerMSAMetadata)
        num_tokens = md.num_actual_tokens
        nd = md.num_decode_tokens
        iq = index_query[:num_tokens].view(
            -1, self.num_index_heads, self.index_head_dim
        )
        kv = self.index_cache.kv_cache
        buf = self.topk_indices_buffer
        if buf is None:
            buf = torch.empty(
                (self.num_index_heads, num_tokens, self.topk_blocks),
                dtype=torch.int32,
                device=iq.device,
            )

        decode_topk: torch.Tensor | None = None
        prefill_topk: torch.Tensor | None = None
        if md.num_decodes > 0 and akr_config.on("indexer"):
            # run by this layer's sparse decode (akr_attn.decode)
            akr_attn.index_decode(
                self, iq[:nd], kv, md.decode, self.init_blocks, self.local_blocks
            )
            decode_topk = buf[:, :nd, :]
        elif md.num_decodes > 0:
            d = md.decode
            assert d is not None
            cp = self._decode_cp(md.num_decodes, d.decode_query_len)
            if cp is not None:
                # A view of the receive buffer, valid until the next call. An
                # 8-row (DSpark 7) request scores both 4-row groups per page.
                score = cp.score_push(
                    iq[:nd, 0],
                    kv,
                    d.block_table,
                    d.seq_lens,
                    self.init_blocks,
                    self.local_blocks,
                    _score_width(d.max_seq_len, self.block_size),
                    query_len=d.decode_query_len,
                )
            else:
                score = self._new_score(nd, d.max_seq_len)
                minimax_m3_nvfp4_index_score_decode(
                    iq[:nd],
                    kv,
                    score,
                    d.block_table,
                    d.seq_lens,
                    init_blocks=self.init_blocks,
                    local_blocks=self.local_blocks,
                    query_len=d.decode_query_len,
                    max_seq_len=d.max_seq_len,
                )
            decode_topk = buf[:, :nd, :]
            minimax_m3_index_topk_decode_indices(
                score,
                decode_topk,
                d.seq_lens,
                max_seq_len=d.max_seq_len,
                query_len=d.decode_query_len,
            )

        if md.num_prefills > 0 and self.akr_prefill:
            p = md.prefill
            assert p is not None and md.prefill_num_valid_pages is not None
            prefill_topk = buf[:, nd:num_tokens, :]
            akr_attn.index_prefill(
                self, iq[nd:], kv, p, md.prefill_num_valid_pages, prefill_topk
            )
        elif md.num_prefills > 0:
            p = md.prefill
            assert p is not None and md.prefill_num_valid_pages is not None
            score = self._new_score(num_tokens - nd, p.max_seq_len)
            minimax_m3_nvfp4_index_score_prefill(
                iq[nd:],
                kv,
                score,
                p.block_table,
                p.cu_seqlens_q,
                p.seq_lens,
                init_blocks=self.init_blocks,
                local_blocks=self.local_blocks,
                max_query_len=p.max_query_len,
                max_seq_len=p.max_seq_len,
            )
            prefill_topk = buf[:, nd:num_tokens, :]
            minimax_m3_index_topk_prefill_indices(
                score,
                prefill_topk,
                max_seq_len=p.max_seq_len,
                num_valid_pages=md.prefill_num_valid_pages,
            )
        return decode_topk, prefill_topk


@dataclass(slots=True)
class MiniMaxM3IndexerRocmNvfp4TritonPrefillMetadata(MiniMaxM3IndexerPrefillMetadata):
    """Adds the compact cache a prefill batch dequantizes its NVFP4 index pages
    into (``minimax_m3_nvfp4_kv_dequant_layout``). Batches over the budget keep
    the base metadata and score the NVFP4 pages in the kernel."""

    dequant_total_pages: int = 0
    dequant_page_start: torch.Tensor | None = None
    dequant_block_table: torch.Tensor | None = None


class MiniMaxM3IndexerRocmNvfp4TritonMetadataBuilder(
    MiniMaxM3IndexerTritonMetadataBuilder
):
    """Adds the compact layout prefill dequantizes its NVFP4 index pages into."""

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
    ) -> MiniMaxM3IndexerMetadata:
        from vllm.models.minimax_m3.amd.ops.nvfp4_triton import (
            minimax_m3_nvfp4_kv_dequant_layout,
        )

        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)
        p = metadata.prefill
        seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
        if p is None or seq_lens_cpu is None:
            return metadata
        block = self.kv_cache_spec.block_size
        total = int(((seq_lens_cpu[metadata.num_decodes :] + block - 1) // block).sum())
        if total <= self.max_dequant_pages:
            page_start, block_table = minimax_m3_nvfp4_kv_dequant_layout(
                p.seq_lens, p.max_seq_len
            )
            metadata.prefill = MiniMaxM3IndexerRocmNvfp4TritonPrefillMetadata(
                **{f.name: getattr(p, f.name) for f in fields(p)},
                dequant_total_pages=total,
                dequant_page_start=page_start,
                dequant_block_table=block_table,
            )
        return metadata


class MiniMaxM3IndexerRocmNvfp4TritonBackend(MiniMaxM3IndexerBackend):
    """NVFP4 index pages scored by the Triton indexer (gfx1250)."""

    @staticmethod
    def get_builder_cls() -> type[MiniMaxM3IndexerRocmNvfp4TritonMetadataBuilder]:
        return MiniMaxM3IndexerRocmNvfp4TritonMetadataBuilder


class MiniMaxM3IndexerRocmNvfp4TritonImpl(MiniMaxM3IndexerTritonImpl):
    """Triton indexer over NVFP4 index pages (gfx1250). Decode scores them in
    the kernel; prefill scores a compact FP8 copy when the batch fits."""

    indexer_backend_cls = MiniMaxM3IndexerRocmNvfp4TritonBackend

    def _prefill_index_cache(
        self, kv: torch.Tensor, p: MiniMaxM3IndexerPrefillMetadata
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            not isinstance(p, MiniMaxM3IndexerRocmNvfp4TritonPrefillMetadata)
            or p.dequant_block_table is None
            or torch.cuda.is_current_stream_capturing()
        ):
            return kv, p.block_table
        from vllm.models.minimax_m3.amd.ops.nvfp4_triton import (
            minimax_m3_nvfp4_index_dequant_pages,
        )

        # Decode each NVFP4 index page once into compact FP8 pages
        # (`e4m3_rn_satfinite(e2m1 * scale)`, as the NVIDIA Q8KV8 prefill
        # gathers them) and score those with the e4m3 Q.
        assert p.dequant_page_start is not None
        compact = minimax_m3_nvfp4_index_dequant_pages(
            kv,
            p.block_table,
            p.seq_lens,
            p.dequant_page_start,
            p.dequant_block_table.shape[1],
            p.dequant_total_pages,
            torch.float8_e4m3fn,
        )
        return compact, p.dequant_block_table
