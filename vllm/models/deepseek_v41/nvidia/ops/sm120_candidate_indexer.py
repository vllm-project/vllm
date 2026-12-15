# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import inspect
from functools import cache

import torch

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import get_current_vllm_config
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.sparse_attn_indexer import SparseAttnIndexer
from vllm.models.deepseek_v41.attention import DeepseekV4Indexer, DeepseekV4IndexerCache
from vllm.triton_utils import tl, triton
from vllm.utils.flashinfer import has_flashinfer
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerMetadata,
    dsa_indexer_uses_fp4,
)


@cache
def has_sm120_candidate_topk() -> bool:
    if not has_flashinfer():
        return False
    try:
        from flashinfer.dsa_indexer import dsa_indexer_det_topk
    except ImportError:
        return False
    return "candidate_blocks" in inspect.signature(dsa_indexer_det_topk).parameters


@triton.jit
def _restore_short_prefix(context_lens, indices, TOP_K: tl.constexpr):
    row = tl.program_id(0)
    length = tl.load(context_lens + row)
    if length <= TOP_K:
        cols = tl.arange(0, TOP_K)
        tl.store(indices + row * TOP_K + cols, tl.where(cols < length, cols, -1))


def try_sm120_candidate_topk(
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    context_lens: torch.Tensor,
    block_table: torch.Tensor,
    candidate_blocks: torch.Tensor,
    candidate_block_size: int,
    indices: torch.Tensor,
) -> bool:
    """Rank published FP8 candidate pages for a single-token decode batch."""
    rows, top_k = indices.shape
    page_rows = kv_cache.shape[1]
    page_bytes = page_rows * 132  # E4M3 keys followed by FP32 scales.
    page_stride = kv_cache.stride(0) * kv_cache.element_size()
    if (
        q.dtype != torch.float8_e4m3fn
        or q.shape[:2] != (rows, 1)
        or q.shape[2:] not in ((32, 128), (64, 128))
        or weights.dtype != torch.float32
        or context_lens.shape != (rows, 1)
        or context_lens.dtype != torch.int32
        or block_table.dtype != torch.int32
        or block_table.shape[0] != rows
        or block_table.stride(1) != 1
        or block_table.shape[1] == 0
        or top_k not in (512, 1024, 2048)
        or not indices.is_contiguous()
        or page_rows not in (32, 64, 128, 256)
        or kv_cache.shape[0] == 0
        or not kv_cache[0].is_contiguous()
        or kv_cache[0].numel() * kv_cache.element_size() < page_bytes
        or page_stride < page_bytes
        or page_stride % 16
        or kv_cache.data_ptr() % 16
        or candidate_blocks.shape[0] != rows
        or candidate_block_size not in (8, 16)
        or not (
            top_k + candidate_block_size - 1
            <= candidate_blocks.shape[1] * candidate_block_size
            <= 16384
        )
    ):
        return False

    from flashinfer.dsa_indexer import dsa_indexer_det_topk

    context_lens = context_lens.contiguous()
    dsa_indexer_det_topk(
        q,
        kv_cache,
        weights,
        None,
        None,
        top_k=top_k,
        backend="sm120",
        block_table=block_table,
        context_lens=context_lens,
        indices=indices,
        return_scores=False,
        candidate_blocks=candidate_blocks,
        candidate_block_size=candidate_block_size,
        enable_pdl=False,
    )
    # vLLM represents rows that fit in top-k as an ordered prefix.
    _restore_short_prefix[(rows,)](context_lens, indices, top_k)
    return True


class SM120IndexerCache(DeepseekV4IndexerCache):
    """Use the regular paged indexer metadata and cache layout for FlashInfer."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.sparse_logits = False


class SM120CandidateIndexer(SparseAttnIndexer):
    """Score published blocks with FlashInfer for one query per decode row."""

    weights_dtype = torch.float32

    def __init__(
        self,
        k_cache: SM120IndexerCache,
        topk_tokens: int,
        head_dim: int,
        max_total_seq_len: int,
        topk_indices_buffer: torch.Tensor,
        candidate_blocks: torch.Tensor,
        candidate_block_size: int,
    ) -> None:
        config = get_current_vllm_config()
        super().__init__(
            k_cache,
            128,
            "ue8m0",
            topk_tokens,
            head_dim,
            config.model_config.max_model_len // k_cache.compress_ratio,
            max_total_seq_len,
            topk_indices_buffer,
            skip_k_cache_insert=True,
            use_fp4_cache=dsa_indexer_uses_fp4(config),
            compress_ratio=k_cache.compress_ratio,
            candidate_blocks=candidate_blocks,
            candidate_block_size=candidate_block_size,
        )
        parallel = self._parallel_config
        if (
            self.use_fp4_cache
            or parallel.tensor_parallel_size != 1
            or self.dcp_world_size != 1
            or self.use_pcp
            or parallel.use_ubatching
            or self.topk_backend != "auto"
            or self.logits_dtype != torch.float32
            or not has_sm120_candidate_topk()
        ):
            raise ValueError(
                "SM120 candidate-only scoring requires the FlashInfer DSA "
                "indexer, FP8 KV, FP32 logits, auto top-k, TP1, and no "
                "context parallelism or microbatching."
            )

    @eager_break_during_capture
    def forward_cuda(
        self,
        hidden_states: torch.Tensor,
        q_quant: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        k: torch.Tensor | None,
        weights: torch.Tensor,
    ) -> torch.Tensor:
        assert isinstance(q_quant, torch.Tensor) and k is None
        assert self.candidate_blocks is not None
        attn_metadata = get_forward_context().attn_metadata
        if not isinstance(attn_metadata, dict):
            return super().forward_cuda(hidden_states, q_quant, k, weights)

        metadata = attn_metadata[self.k_cache.prefix]
        assert isinstance(metadata, DeepseekV32IndexerMetadata)
        decode = metadata.decode
        rows = metadata.num_decode_tokens
        if (
            decode is not None
            and metadata.num_prefills == 0
            and not decode.requires_padding
            and rows > 0
            and decode.decode_lens.shape[0] == rows
            and metadata.max_seq_len > self.topk_tokens
        ):
            output = self.topk_indices_buffer
            if try_sm120_candidate_topk(
                q_quant[:rows].unsqueeze(1),
                self.k_cache.kv_cache,
                weights[:rows],
                decode.seq_lens[:rows],
                decode.block_table[:rows],
                self.candidate_blocks[:rows],
                self.candidate_block_size,
                output[:rows, : self.topk_tokens],
            ):
                if rows < hidden_states.shape[0]:
                    output[rows : hidden_states.shape[0]].fill_(-1)
                return output
        return super().forward_cuda(hidden_states, q_quant, k, weights)


class SM120Indexer(DeepseekV4Indexer):
    mqa_cls = SM120CandidateIndexer
