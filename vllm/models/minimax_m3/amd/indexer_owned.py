# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Per-step plan for a block-owned NVFP4 index cache (`indexer_cache_sharding=
"block"`), where TP rank r keeps only the pages of blocks b with b % 4 == r.

No rank can score a row alone. Decode rows go through the context-parallel
push scorer, `query_len` rows per scored request. A uniform decode step scores
its requests as they are. Any other step cuts each decode request's rows into
pieces of `query_len` rows that end at its last token, the first piece padded
at the front, so a piece is scored as a decode request whose length is the
position after its last row. Prefill rows are scored by the local prefill
scorer over their requests' pages, gathered from every rank each layer.
"""

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from vllm.config import VllmConfig
from vllm.distributed import (
    get_tensor_model_parallel_rank,
    tensor_model_parallel_all_gather,
)
from vllm.models.minimax_m3.common.indexer import MiniMaxM3IndexerCache
from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    BlockOwnedMLASpec,
    KVCacheLayerConfig,
    SparseCacheRole,
)


class OwnedIndexCache(MiniMaxM3IndexerCache):
    """The index cache; with `owned_block_world` > 1 this rank keeps only its
    own blocks' pages (`BlockOwnedMLASpec`)."""

    owned_block_world = 1
    _block_stride = 0

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        if self.owned_block_world > 1:
            kv_cache = self._owned_pages(kv_cache)
        super().bind_kv_cache(kv_cache)

    def _owned_pages(self, kv_cache: torch.Tensor) -> torch.Tensor:
        """The layer's allocation, `[B, 1, N, C / world]` with padded pages,
        as this rank's whole pages, `[slots, 1, N, C]` (block `b` at slot
        `b // world`)."""
        num_blocks, _, block_size, _ = kv_cache.shape
        stride = kv_cache.stride(0) * kv_cache.element_size()
        if stride != self._block_stride:
            raise ValueError(
                f"{self.prefix}: a block-owned index cache needs its pages back "
                f"to back (block stride {self._block_stride}B, got {stride}B), "
                "which needs a layer-major KV cache layout such as LBNHC or LBHNC."
            )
        row = self.head_size * self.dtype.itemsize
        page = block_size * row
        # Below the blocks of one max-length request (the memory profiling
        # run's pool) a rank's last page may not fit; serving pools hold more.
        slots = min(
            cdiv(num_blocks, self.owned_block_world), num_blocks * stride // page
        )
        return torch.as_strided(
            kv_cache,
            (slots, 1, block_size, row),
            (page, page, row, 1),
            kv_cache.storage_offset(),
        )

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        world = self.owned_block_world
        if world == 1:
            return super().get_kv_cache_config(vllm_config)
        block_size = vllm_config.cache_config.block_size
        row = self.head_size * self.dtype.itemsize
        # A rank's last page can need up to (world - 1) / world of a page beyond
        # its share, so a pool of one max-length request's blocks pads each page
        # by its part of that.
        min_blocks = cdiv(vllm_config.model_config.max_model_len, block_size)
        pad = cdiv(block_size * row * (world - 1), world * min_blocks)
        self._block_stride = block_size * row // world + round_up(pad, 16)
        return FullAttentionManager.layer_config(
            BlockOwnedMLASpec(
                block_size=block_size,
                num_kv_heads=1,
                head_size=self.head_size,
                dtype=self.dtype,
                cache_role=SparseCacheRole.INDEXER,
                state_content_bytes=row // world,
                page_size_padded=self._block_stride,
                owned_block_world=world,
            )
        )


@dataclass
class OwnedIndexPlan:
    query_len: int
    block_table: torch.Tensor  # [pieces, >= blocks] int32
    seq_lens: torch.Tensor  # [pieces] int32
    # Each piece's score columns, their count and this rank's span of them
    # (`minimax_m3_nvfp4_owned_blocks`).
    owned: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    # Index-K insert slots: this rank's pages, -1 for the other ranks' blocks.
    slot_mapping: torch.Tensor
    # [pieces * query_len] token of each scored row; None when rows are tokens.
    rows: torch.Tensor | None = None
    # [num_decode_tokens] scored row of each decode token.
    dst: torch.Tensor | None = None
    # Per gather g of prefill requests [a, b): [g, world, n] each rank's slots
    # of the requests' blocks it keeps, padded with slot 0; [g, b - a, blocks]
    # int32 the place of block j of request a + i in the gathered pages
    # (rank-major, n per rank); [g, b - a + 1] int32 query starts from a.
    prefill_slots: torch.Tensor | None = None
    prefill_table: torch.Tensor | None = None
    prefill_cu: torch.Tensor | None = None
    # (a, b, first token, end token) of each gather, relative to the prefills.
    prefill_groups: list[tuple[int, int, int, int]] = field(default_factory=list)


def owned_pages(kv: torch.Tensor, slots: torch.Tensor) -> torch.Tensor:
    """Every rank's pages at its `slots[rank]`, gathered rank-major."""
    pages = kv.index_select(0, slots[get_tensor_model_parallel_rank()])
    # 16-bit lanes reach the custom all-gather, which copies them bit for bit.
    pages = tensor_model_parallel_all_gather(pages.view(torch.bfloat16), 0)
    return pages.view(torch.uint8)


class OwnedIndexPlanner:
    def __init__(
        self, spec: BlockOwnedMLASpec, vllm_config: VllmConfig, device: torch.device
    ) -> None:
        from .ops.nvfp4_index_decode.kernel_cp_push import OWNED_PAD

        self.world = spec.owned_block_world
        self.rank = get_tensor_model_parallel_rank()
        self.block_size = spec.block_size
        speculative = vllm_config.speculative_config
        assert speculative is not None
        self.query_len = 1 + speculative.num_speculative_tokens
        max_reqs = vllm_config.scheduler_config.max_num_seqs
        # Draft rows can reach past max_model_len by up to query_len tokens.
        max_blocks = cdiv(vllm_config.model_config.max_model_len, self.block_size) + 1
        # Read by captured decode steps, so they keep their addresses.
        self.cols = torch.empty(
            max_reqs, max_blocks + OWNED_PAD, dtype=torch.int32, device=device
        )
        self.ncols, self.span = torch.empty(
            2, max_reqs, dtype=torch.int32, device=device
        )
        self.max_blocks = max_blocks
        self.slots = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            dtype=torch.int64,
            device=device,
        )

    def build(
        self, cm: CommonAttentionMetadata, uniform_decode: bool, num_decodes: int
    ) -> OwnedIndexPlan:
        from .ops.nvfp4_index_decode.host import minimax_m3_nvfp4_owned_blocks

        bs, ql = self.block_size, self.query_len
        width = min(
            cdiv(cm.max_seq_len, bs), cm.block_table_tensor.shape[1], self.max_blocks
        )
        slot = cm.slot_mapping
        block = slot // bs
        slot_mapping = self.slots[: slot.shape[0]]
        slot_mapping.copy_(block // self.world * bs + slot % bs)
        slot_mapping.masked_fill_((slot < 0) | (block % self.world != self.rank), -1)
        if uniform_decode:
            n = cm.num_reqs
            table, seq_lens = cm.block_table_tensor[:n], cm.seq_lens[:n]
            owned = minimax_m3_nvfp4_owned_blocks(
                table, seq_lens, self.rank, width, ql, self.cols, self.ncols, self.span
            )
            return OwnedIndexPlan(ql, table, seq_lens, owned, slot_mapping)

        n = num_decodes
        qsl_cpu = cm.query_start_loc_cpu[: n + 1]
        num_pieces = int(((qsl_cpu[1:] - qsl_cpu[:-1] + ql - 1) // ql).sum())
        device = cm.seq_lens.device
        qsl = cm.query_start_loc[: n + 1].long()
        q = qsl[1:] - qsl[:-1]
        pieces = cdiv(q, ql)
        first = torch.cumsum(pieces, 0) - pieces
        pad = pieces * ql - q
        reqs = torch.arange(n, device=device)
        piece_req = torch.repeat_interleave(reqs, pieces, output_size=num_pieces)
        # Pieces after this one in its request, each `ql` tokens later.
        later = (first + pieces - 1)[piece_req] - torch.arange(
            num_pieces, device=device
        )
        row_req = piece_req.repeat_interleave(ql)
        local = torch.arange(num_pieces * ql, device=device) - first[row_req] * ql
        rows = qsl[row_req] + (local - pad[row_req]).clamp(min=0)
        num_tokens = int(qsl_cpu[-1])
        token_req = torch.repeat_interleave(reqs, q, output_size=num_tokens)
        dst = (first * ql + pad)[token_req] + (
            torch.arange(num_tokens, device=device) - qsl[token_req]
        )

        seq_lens = (cm.seq_lens[piece_req] - later * ql).to(torch.int32)
        table = cm.block_table_tensor[piece_req, :width]
        owned = minimax_m3_nvfp4_owned_blocks(
            table,
            seq_lens,
            self.rank,
            width,
            ql,
            seq_lens.new_empty(num_pieces, self.cols.shape[1]),
            *seq_lens.new_empty(2, num_pieces),
        )
        plan = OwnedIndexPlan(
            ql, table, seq_lens, owned, slot_mapping, rows=rows, dst=dst
        )
        if cm.num_reqs > n:
            self._plan_prefill_gathers(plan, cm, n)
        return plan

    def _plan_prefill_gathers(
        self, plan: OwnedIndexPlan, cm: CommonAttentionMetadata, n: int
    ) -> None:
        bs, world, num_prefills = self.block_size, self.world, cm.num_reqs - n
        lens = cm.seq_lens_cpu_upper_bound
        longest = cm.max_seq_len if lens is None else int(lens[n : cm.num_reqs].max())
        width = min(cdiv(longest, bs), cm.block_table_tensor.shape[1])
        # Whatever the batch, a gather holds at most one max_model_len request's
        # pages.
        per = min(max(1, self.max_blocks // width), num_prefills)
        groups, pad = cdiv(num_prefills, per), -num_prefills % per
        device = cm.block_table_tensor.device
        blocks = F.pad(cm.block_table_tensor[n : cm.num_reqs, :width], (0, 0, 0, pad))
        valid = torch.arange(width, device=device) * bs < F.pad(
            cm.seq_lens[n : cm.num_reqs], (0, pad)
        ).view(-1, 1)
        blocks, valid = blocks.view(groups, -1), valid.view(groups, -1)
        # Blocks past a request's end go to an extra rank that is dropped.
        owner = torch.where(valid, blocks % world, world).long()
        mine = owner[..., None] == torch.arange(world + 1, device=device)
        local = mine.cumsum(1).gather(2, owner[..., None])[..., 0] - 1
        slots = blocks.new_zeros(groups, world + 1, per * width)
        g = torch.arange(groups, device=device)[:, None].expand_as(owner)
        slots.index_put_((g, owner, local), blocks // world)
        plan.prefill_slots = slots[:, :world]
        plan.prefill_table = (
            torch.where(valid, owner * (per * width) + local, 0)
            .view(groups, per, width)
            .to(torch.int32)
        )
        first = torch.arange(groups, device=device)[:, None] * per
        reqs = (first + torch.arange(per + 1, device=device)).clamp(max=num_prefills)
        q = cm.query_start_loc[n : cm.num_reqs + 1]
        plan.prefill_cu = q[reqs] - q[first]
        qsl = cm.query_start_loc_cpu[n : cm.num_reqs + 1]
        qsl = (qsl - qsl[0]).tolist()
        for a in range(0, num_prefills, per):
            b = min(a + per, num_prefills)
            plan.prefill_groups.append((a, b, qsl[a], qsl[b]))
