# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer indexer impl for MiniMax M3 on SM90 and SM120/SM121.

One whole-batch `msa_proxy_score` call plus one `msa_topk_select` call, no
decode/prefill split. Each token's causal extent and trailing local window go
to the top-k kernel through the per-token `num_valid_pages` tensor and
`force_end_blocks`. Imported only when `minimax_m3_use_flashinfer_msa`
passes.
"""

from typing import Any, ClassVar

import torch
from flashinfer.msa_ops import msa_proxy_score, msa_topk_select

from vllm.forward_context import get_forward_context
from vllm.models.minimax_m3.common.indexer import (
    MiniMaxM3IndexerBackend,
    MiniMaxM3IndexerImpl,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backend import (
    AttentionBackend,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills

# KV page size == sparse block size == flashinfer's MSA block size.
PAGE_SIZE = 128

# The SM90 proxy scores an fp8 index cache with fp8 queries only; the SM120/SM121
# path upcasts them, which every flashinfer build passing the gate accepts.
_PROXY_TAKES_FP8_Q = current_platform.is_device_capability(90)


class MiniMaxM3IndexerFlashInferBackend(MiniMaxM3IndexerBackend):
    """Indexer side-cache backend with whole-batch proxy/top-k inputs;
    `prefill`/`decode` stay `None`. The impl runs under the eager cudagraph
    break, so nothing here needs a stable address."""

    proxy_cu_seqlens_q: torch.Tensor  # [num_reqs + 1] int32
    proxy_seqused_k: torch.Tensor  # [num_reqs] int32
    proxy_page_table: torch.Tensor  # [num_reqs, max_pages] int32
    proxy_max_seqlen_q: int
    max_k_tiles: int
    num_valid_pages: torch.Tensor  # [total_q] int32

    @classmethod
    def supports_varlen_decode(cls) -> bool:
        return False

    def prepare(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        for_cudagraph_capture: bool = False,
        **kwargs: Any,
    ) -> None:
        num_reqs = common_attn_metadata.num_reqs
        num_tokens = common_attn_metadata.num_actual_tokens
        query_start_loc = common_attn_metadata.query_start_loc
        seq_lens = common_attn_metadata.seq_lens
        block_table = common_attn_metadata.block_table_tensor

        num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
            split_decodes_and_prefills(
                common_attn_metadata,
                decode_threshold=self.decode_threshold,
                require_uniform=True,
            )
        )

        positions = common_attn_metadata.positions
        assert positions is not None
        num_valid_pages = self.num_valid_pages_buffer[:num_tokens]
        num_valid_pages.copy_(positions[:num_tokens] // PAGE_SIZE + 1)

        self._prepare_common(
            common_attn_metadata,
            num_decodes,
            num_decode_tokens,
            num_prefills,
            num_prefill_tokens,
        )
        self.prefill = None
        self.decode = None
        self.proxy_cu_seqlens_q = query_start_loc[: num_reqs + 1].to(torch.int32)
        self.proxy_seqused_k = seq_lens[:num_reqs].to(torch.int32)
        self.proxy_page_table = block_table[:num_reqs]
        self.proxy_max_seqlen_q = common_attn_metadata.max_query_len
        self.max_k_tiles = (
            common_attn_metadata.max_seq_len + PAGE_SIZE - 1
        ) // PAGE_SIZE
        # msa_topk_select wants int32. .to() is a no-op when the shared buffer
        # already is, and this runs once per step rather than once per layer.
        self.num_valid_pages = num_valid_pages.to(torch.int32)


class MiniMaxM3IndexerFlashInferImpl(MiniMaxM3IndexerImpl):
    """One flashinfer proxy-score + top-k pair over the whole batch."""

    indexer_backend_cls: ClassVar[type[AttentionBackend]] = (
        MiniMaxM3IndexerFlashInferBackend
    )

    def forward(
        self,
        index_query: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        attn_backends = get_forward_context().attn_backends
        assert not isinstance(attn_backends, list)
        indexer_backend = (attn_backends or {}).get(self.index_cache.prefix)
        if indexer_backend is None:
            return None, None  # profiling run; caches unbound
        assert isinstance(indexer_backend, MiniMaxM3IndexerFlashInferBackend)

        num_tokens = indexer_backend.num_actual_tokens
        index_q = index_query[:num_tokens].view(
            -1, self.num_index_heads, self.index_head_dim
        )
        if index_q.dtype == torch.float8_e4m3fn and not _PROXY_TAKES_FP8_Q:
            index_q = index_q.to(torch.bfloat16)
        if _PROXY_TAKES_FP8_Q and indexer_backend.num_prefills > 0:
            # flashinfer 0.7.3's SM90 msa_proxy_score can read up to 127 rows
            # past the end of q on prefill; keep that read in bounds.
            padded = index_q.new_empty((num_tokens + 127, *index_q.shape[1:]))
            padded[:num_tokens] = index_q
            index_q = padded[:num_tokens]
        # Index-K cache viewed as a paged MQA cache.
        kv = self.index_cache.kv_cache
        k_pages = kv.view(kv.shape[0], 1, PAGE_SIZE, self.index_head_dim)
        buf = self.topk_indices_buffer
        assert buf is not None

        # The default q_offset right-aligns tokens, matching vLLM's positions.
        # Scores are unscaled; a positive scale cannot change the ranking.
        scores = msa_proxy_score(
            index_q,
            k_pages,
            indexer_backend.proxy_cu_seqlens_q,
            page_table=indexer_backend.proxy_page_table,
            seqused_k=indexer_backend.proxy_seqused_k,
            causal=True,
            max_seqlen_q=indexer_backend.proxy_max_seqlen_q,
            max_k_tiles=indexer_backend.max_k_tiles,
        )

        # Per-token valid-page counts carry both the causal clamp and the
        # trailing local window into the kernel, so nothing needs repairing
        # afterwards: no selected index can exceed its own token's extent, and
        # the ascending, -1-tail-padded contract holds by construction.
        # Both clamped so msa_topk_select's force-region checks cannot raise.
        force_begin = min(
            self.init_blocks, indexer_backend.max_k_tiles, self.topk_blocks
        )
        force_end = min(self.local_blocks, self.topk_blocks - force_begin)
        msa_topk_select(
            scores,
            self.topk_blocks,
            num_valid_pages=indexer_backend.num_valid_pages,
            force_begin_blocks=force_begin,
            force_end_blocks=force_end,
            output=buf[:num_tokens],
        )

        # The attend reads the shared buffer directly.
        return None, None
