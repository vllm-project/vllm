# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax M3 lightning indexer over NVFP4 index-K pages on ROCm (gfx950).

Keys score as `e4m3_rn_satfinite(e2m1 * scale)` with AITER's init / local
sentinels; the top-k writes logical block ids for the NVFP4 attend, no page
table. With `indexer_decode_cp` at TP4, decode steps 4/8 rows
per request (DSpark 3/7) and at most 256 4-row requests score
context-parallel (`ops/index_cp`).
"""

import torch

from vllm.config import KVTransferConfig, VllmConfig, get_current_vllm_config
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
from vllm.models.minimax_m3.amd.indexer_owned import OwnedIndexCache
from vllm.models.minimax_m3.common.indexer import (
    MiniMaxM3IndexerDecodeMetadata,
    MiniMaxM3IndexerImpl,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.kv_cache_interface import get_kv_quant_mode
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


def _fills_owned_pages(transfer: KVTransferConfig) -> bool:
    """Whether the KV connector writes each index page to its owner's slot."""
    if transfer.kv_connector != "MoRIIOConnector":
        return False
    from vllm.distributed.kv_transfer.kv_connector.v1.moriio.moriio_common import (
        MoRIIOMode,
        get_moriio_mode,
    )

    return (
        transfer.kv_role == "kv_consumer"
        and get_moriio_mode(transfer) == MoRIIOMode.WRITE
    )


def rocm_nvfp4_indexer_owns_blocks(vllm_config: VllmConfig) -> bool:
    """Whether each TP rank keeps only its own blocks' NVFP4 index pages
    (`indexer_cache_sharding="block"`); raises where that cannot run."""
    from .ops.nvfp4_index_decode import kernel_cp_push as cp

    attention = vllm_config.attention_config
    if attention.indexer_cache_sharding != "block":
        return False
    transfer = vllm_config.kv_transfer_config
    if transfer is not None and transfer.is_kv_producer and not transfer.is_kv_consumer:
        logger.info_once(
            "indexer_cache_sharding='block': a KV producer keeps its index cache "
            "replicated, since it hands every page to its consumers."
        )
        return False
    from vllm.platforms.rocm import on_gfx950

    parallel = vllm_config.parallel_config
    spec = vllm_config.speculative_config
    query_len = 1 + (spec.num_speculative_tokens if spec is not None else 0)
    max_rows = vllm_config.scheduler_config.max_num_seqs * query_len
    unmet = [
        why
        for ok, why in (
            (current_platform.is_rocm() and on_gfx950(), "ROCm gfx950"),
            (parallel.tensor_parallel_size == cp.WORLD, f"TP {cp.WORLD}"),
            (
                get_kv_quant_mode(vllm_config.cache_config.cache_dtype).is_nvfp4,
                "an NVFP4 KV cache (NVFP4 index keys)",
            ),
            (attention.indexer_decode_cp, "indexer_decode_cp"),
            (query_len in (CP_QUERY_LEN, 2 * CP_QUERY_LEN), "3 or 7 draft tokens"),
            # Their index layers would score one-token draft steps through the
            # owned plan's per-step allocations, which the drafter's CUDA
            # graphs cannot replay.
            (
                spec is None or spec.method not in ("mtp", "draft_model"),
                "a drafter without index layers (not mtp or draft_model)",
            ),
            (max_rows <= cp.MAX_ROWS, f"max_num_seqs x {query_len} <= {cp.MAX_ROWS}"),
            (
                parallel.decode_context_parallel_size == 1
                and parallel.prefill_context_parallel_size == 1,
                "no decode or prefill context parallelism",
            ),
            (not parallel.use_ubatching, "no dual-batch overlap"),
            (
                transfer is None or _fills_owned_pages(transfer),
                "no KV connector but MoRIIOConnector as kv_consumer in WRITE mode",
            ),
            (not vllm_config.kernel_config.monokernel, "no --monokernel"),
        )
        if not ok
    ]
    if unmet:
        raise ValueError(
            "indexer_cache_sharding='block' needs " + ", ".join(unmet) + "."
        )
    return True


def _owned_score_width(max_seq_len: int) -> int:
    """Columns of a block-owned score row: its blocks in rank-major spans of
    whole runs (`kernel_cp_push`); whole 64 B rows keep the runs' stores in
    whole 32 B sectors."""
    from .ops.nvfp4_index_decode.kernel_cp_push import BLK, OWNED_PAD

    return round_up(cdiv(max_seq_len, BLK) + OWNED_PAD, 16)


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
    width = _score_width(max_model_len, MSA_SPARSE_BLOCK_SIZE)
    if rocm_nvfp4_indexer_owns_blocks(get_current_vllm_config()):
        # As OwnedIndexPlanner: draft rows can reach past max_model_len.
        width = _owned_score_width(max_model_len + MSA_SPARSE_BLOCK_SIZE)
    index_cp.init(torch.device("cuda", torch.accelerator.current_device_index()), width)
    if index_cp.get() is None:
        return False
    logger.info_once("MiniMax M3 NVFP4 indexer: decode context parallelism on (TP4)")
    return True


class MiniMaxM3IndexerRocmNvfp4Impl(MiniMaxM3IndexerImpl):
    """FlyDSL NVFP4 index scores + top-k block ids for prefill and decode."""

    # Its builder materializes the prefill rows' block counts.
    indexer_backend_cls = MiniMaxM3IndexerMSABackend
    index_cache_cls = OwnedIndexCache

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
        if rocm_nvfp4_indexer_owns_blocks(get_current_vllm_config()):
            if self.num_index_heads != 1:
                raise ValueError(
                    "indexer_cache_sharding='block' needs one index head per rank"
                )
            from .ops.index_cp import host as index_cp

            assert isinstance(self.index_cache, OwnedIndexCache)
            self.index_cache.owned_block_world = index_cp.WORLD
        # the prefill top-16 on amd_kernels (route "indexer") unless it says why not
        self.akr_prefill = akr_config.on("indexer")
        if self.akr_prefill and (why := akr_attn.index_prefill_blocker(self)):
            logger.warning_once("amd_kernels prefill indexer stays stock (%s)", why)
            self.akr_prefill = False

    @staticmethod
    def insert_slot_mapping(prefix: str, slot_mapping: torch.Tensor) -> torch.Tensor:
        """Where the fused insert writes index cache `prefix`'s keys."""
        attn_metadata = get_forward_context().attn_metadata
        if not isinstance(attn_metadata, dict):
            return slot_mapping
        md = attn_metadata[prefix]
        assert isinstance(md, MiniMaxM3IndexerMSAMetadata)
        if md.owned is None:
            return slot_mapping
        return md.owned.slot_mapping[: slot_mapping.shape[0]]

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

        if md.owned is not None:
            return self._forward_owned(md, iq, buf)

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

    def _forward_owned(
        self, md: MiniMaxM3IndexerMSAMetadata, iq: torch.Tensor, buf: torch.Tensor
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Decode rows scored context-parallel over this rank's pages, in calls
        of at most the receive buffers' rows, and prefill rows by the prefill
        scorer over their requests' pages gathered from every rank (see
        `OwnedIndexPlan`)."""
        from vllm.distributed import tensor_model_parallel_all_reduce

        from .indexer_owned import owned_pages
        from .ops.index_cp import host as index_cp
        from .ops.index_topk_decode.host import (
            minimax_m3_index_topk_decode_indices,
            minimax_m3_index_topk_prefill_indices,
        )
        from .ops.nvfp4_index_prefill.host import (
            minimax_m3_nvfp4_index_score_prefill,
        )

        cp = index_cp.get()
        assert cp is not None
        o = md.owned
        assert o is not None
        ql, num_tokens, nd = o.query_len, md.num_actual_tokens, md.num_decode_tokens
        kv = self.index_cache.kv_cache
        rows = iq[:, 0] if o.rows is None else iq[o.rows, 0]
        out = buf if o.dst is None else buf.new_empty(1, rows.shape[0], buf.shape[2])
        per_call, pieces = cp.max_rows // ql, o.seq_lens.shape[0]
        for start in range(0, pieces, per_call):
            if start:
                # The push writes the peers' receive buffers: order it after
                # their top-k of the previous call.
                tensor_model_parallel_all_reduce(iq.new_zeros(1, dtype=torch.float32))
            end = min(start + per_call, pieces)
            cols, ncols, span = (t[start:end] for t in o.owned)
            score = cp.score_push(
                rows[start * ql : end * ql],
                kv,
                o.block_table[start:end],
                o.seq_lens[start:end],
                self.init_blocks,
                self.local_blocks,
                _owned_score_width(md.max_seq_len),
                query_len=ql,
                owned=(cols, span),
            )
            minimax_m3_index_topk_decode_indices(
                score,
                out[:, start * ql : end * ql],
                o.seq_lens[start:end],
                max_seq_len=md.max_seq_len,
                query_len=ql,
                mapped=(cols, ncols),
            )
        if o.dst is not None:
            buf[:, :nd] = out[:, o.dst]
        p = md.prefill
        for g, (a, b, t0, t1) in enumerate(o.prefill_groups):
            assert p is not None and md.prefill_num_valid_pages is not None
            assert o.prefill_slots is not None and o.prefill_table is not None
            assert o.prefill_cu is not None
            score = self._new_score(t1 - t0, p.max_seq_len)
            minimax_m3_nvfp4_index_score_prefill(
                iq[nd + t0 : nd + t1],
                owned_pages(kv, o.prefill_slots[g]),
                score,
                o.prefill_table[g, : b - a],
                o.prefill_cu[g, : b - a + 1],
                p.seq_lens[a:b],
                init_blocks=self.init_blocks,
                local_blocks=self.local_blocks,
                max_query_len=p.max_query_len,
                max_seq_len=p.max_seq_len,
            )
            minimax_m3_index_topk_prefill_indices(
                score,
                buf[:, nd + t0 : nd + t1],
                max_seq_len=p.max_seq_len,
                num_valid_pages=md.prefill_num_valid_pages[t0:t1],
            )
        return (
            buf[:, :nd] if md.num_decodes else None,
            buf[:, nd:num_tokens] if md.num_prefills else None,
        )
