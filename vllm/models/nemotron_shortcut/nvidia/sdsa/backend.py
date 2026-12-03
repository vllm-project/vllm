# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import torch

from vllm import _custom_ops as ops
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.config.cache import CacheDType
from vllm.distributed.parallel_state import get_dcp_world_size_and_rank
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.models.nemotron_shortcut.nvidia.mixed_fast import SparseDecodeLauncher
from vllm.models.nemotron_shortcut.nvidia.sdsa.dcp import (
    DcpPrefillGather,
    SdsaDcpComm,
    build_prefill_gather,
    dcp_local_lengths,
    gather_prefill_pages,
    get_sdsa_dcp_comm,
    nvfp4_core_token_bytes,
    prefill_gather_buffer,
    prefill_gather_capacity,
    prefill_gather_rounds,
)
from vllm.models.nemotron_shortcut.nvidia.sdsa.flashinfer_ops import (
    has_nvfp4_kv_conversion,
    has_nvfp4_row_write,
)
from vllm.models.nemotron_shortcut.nvidia.sdsa.nvfp4_rows import nvfp4_row_views
from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import (
    GROUP_UNION_MASKS_KERNEL,
    PAGE,
    SdsaConfig,
    SdsaPrefillPlan,
    _fused,
    _sample_capacity,
    _sample_offsets,
    union_columns,
    union_group,
)
from vllm.models.nemotron_shortcut.nvidia.sdsa.sdsa_cache import (
    SdsaCoreSpec,
    SdsaIndexerSpec,
    sdsa_core_cache_dtypes,
)
from vllm.platforms.interface import DeviceCapability
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import (
    async_tensor_h2d,
    nvfp4_kv_cache_full_dim,
    nvfp4_split_data_scale,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImpl,
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.mla.compressor_utils import (
    get_compressed_slot_mapping,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.hisparse.runtime import (
    HiSparsePrefillStagingPlan,
    build_hisparse_prefill_staging_plan,
    hisparse_staging_block_capacity,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayout,
    KVCacheSpec,
    is_quantized_kv_cache,
)
from vllm.v1.worker.workspace import current_workspace_manager

logger = init_logger(__name__)

if TYPE_CHECKING:
    from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup

SDSA_CORE_HEAD_SIZE = 256


def dcp_gather_page_bytes(kv_cache_dtype: str) -> int:
    """The pages DCP's prefill gather (sdsa/dcp.py) holds: the core cache's,
    the largest SDSA page under DCP (the indexer's pages reuse them)."""
    if kv_cache_dtype == "nvfp4":  # K and V: packed values, then block scales
        return 2 * PAGE * nvfp4_kv_cache_full_dim(SDSA_CORE_HEAD_SIZE)
    return PAGE * 2 * SDSA_CORE_HEAD_SIZE * torch.bfloat16.itemsize  # [K | V] rows


def _compact_nvfp4(kv, scales, *args, **kwargs) -> None:
    """FlashInfer's compact_nvfp4_kv_cache, imported where it is used."""
    from flashinfer.sdsa.token_sparse import compact_nvfp4_kv_cache

    compact_nvfp4_kv_cache(kv, scales, *args, **kwargs)


# Block-outer only: a block row packs every SDSA layer's core and indexer
# pages with the GDP states, so no page is padded to a GDP state
# (`packed_sdsa_block_size`). The SDSA kernels address 64-key pages through
# block tables with any page stride, and the caches are written at slots of
# those pages (`SelfAddressed`), so vLLM splits a packed block into them.
SDSA_KV_CACHE_LAYOUTS = (KVCacheLayout.BLHNC,)


class SdsaIndexerBackend(AttentionBackend):
    """The indexer's key cache: packed NVFP4 keys and their scales."""

    @staticmethod
    def get_name() -> str:
        return "NEMOTRON_SHORTCUT_SDSA_INDEXER"

    @staticmethod
    def get_builder_cls() -> type[AttentionMetadataBuilder]:
        return SdsaIndexerMetadataBuilder

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[int | MultipleOf]:
        return [PAGE]

    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        return False

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return SDSA_KV_CACHE_LAYOUTS

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        return SdsaIndexerSpec.from_spec(spec)


@dataclass
class SdsaPagesMetadata(AttentionMetadata):
    """A step's token count, each request's pages of one cache (the indexer's
    or the core's) in kernel pages of PAGE tokens, and the slots of that cache
    to write the step's tokens at (-1: none). In a block-outer row the two
    caches' kernel pages have different ids: vLLM maps each cache's table to
    its own kernel pages, its builder derives the slots from that table
    (`kernel_page_slots`), and the core maps the indexer's selected keys to
    its slots with its own pages."""

    num_actual_tokens: int
    block_table: torch.Tensor
    slot_mapping: torch.Tensor


class SdsaPagesMetadataBuilder(AttentionMetadataBuilder[SdsaPagesMetadata]):
    # CUDA graphs for pure-decode steps, speculative ones included.
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH

    # AttentionMetadataBuilder declares __init__ abstract.
    def __init__(
        self,
        kv_cache_spec: KVCacheSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # The step's slots, which CUDA graphs read: persistent buffers.
        tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.slots = torch.full((tokens,), -1, dtype=torch.int64, device=device)
        self.written = torch.zeros_like(self.slots)
        # Decode context parallelism (sdsa/dcp.py), when this group's caches
        # are sharded over the DCP ranks: a rank holds the positions p with
        # p // I % W == rank (I the interleave), at local position
        # p // (I W) * I + p % I.
        parallel_config = vllm_config.parallel_config
        self.dcp_world, self.dcp_rank = get_dcp_world_size_and_rank(
            parallel_config.decode_context_parallel_size > 1
            and kv_cache_spec.dcp_sharded
        )
        self.dcp_interleave = parallel_config.cp_kv_cache_interleave_size
        self.tokens = torch.arange(tokens, device=device)

    def kernel_page_slots(self, common: CommonAttentionMetadata) -> torch.Tensor:
        """The step's tokens' slots in this cache's kernel pages: vLLM computes
        none for a self-addressed cache, and `block_table_tensor` holds the
        cache's kernel pages. As vLLM's own slots, -1 for the padding and for
        a token without a position (a padded request's), whose slot would be
        another page's; under DCP, also for the positions other ranks hold."""
        num_tokens = len(common.slot_mapping)
        written = self.written[:num_tokens]
        if not common.num_reqs:
            written.fill_(-1)
        else:
            # Each token's position, from its request's length and query.
            tokens = self.tokens[:num_tokens]
            starts = common.query_start_loc[: common.num_reqs + 1].long()
            request = torch.searchsorted(starts[1:], tokens, right=True)
            request.clamp_(max=common.num_reqs - 1)
            position = common.seq_lens[request] - starts[request + 1] + tokens
            keep = (position >= 0) & (tokens < common.num_actual_tokens)
            if self.dcp_world > 1:
                owner = position // self.dcp_interleave % self.dcp_world
                keep &= owner == self.dcp_rank
            written.copy_(keep).sub_(1)  # 0 written, else -1
        return get_compressed_slot_mapping(
            num_tokens,
            self.written,
            common.query_start_loc,
            common.seq_lens,
            common.block_table_tensor,
            self.kv_cache_spec.block_size,
            compress_ratio=1,
            out=self.slots,
            dcp_world_size=self.dcp_world,
            cp_interleave=self.dcp_interleave,
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> SdsaPagesMetadata:
        return SdsaPagesMetadata(
            num_actual_tokens=common_attn_metadata.num_actual_tokens,
            block_table=common_attn_metadata.block_table_tensor,
            slot_mapping=self.kernel_page_slots(common_attn_metadata),
        )


@dataclass
class DcpRound:
    """Under DCP, a run of a step's prefill requests whose context the
    prefill gather holds at once (sdsa/dcp.py): their plan, its tokens and
    tile rows numbered from 0 and its block table the gather's paging, and
    where its tokens and tile rows start among the step's prefill ones."""

    plan: SdsaPrefillPlan
    gather: DcpPrefillGather
    first_token: int
    first_row: int
    # The round's requests: their rows of each cache's block table, from
    # which the core packs its own pages (`DcpPrefillGather.local_rows`).
    requests: slice


@dataclass
class SdsaHiSparsePagesMetadata(SdsaPagesMetadata):
    """The core's metadata under HiSparse: the batch fields its cache handle and
    index group read. `block_table` is the host source's."""

    num_reqs: int
    num_decodes: int
    num_decode_tokens: int
    max_query_len: int
    block_size: int
    req_id_per_token: torch.Tensor
    query_start_loc: torch.Tensor
    # Prefill requests' pages, to stage from the host source when their context
    # is not all resident.
    prefill_staging: HiSparsePrefillStagingPlan | None = None


class SdsaHiSparseMetadataBuilder(SdsaPagesMetadataBuilder):
    def __init__(
        self,
        kv_cache_spec: KVCacheSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # Decodes come first, as for the indexer, which reorders the batch.
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)
        self.token_to_req_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            dtype=torch.int32,
            device=device,
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> SdsaHiSparsePagesMetadata:
        common = common_attn_metadata
        num_decodes, num_prefills, num_decode_tokens, _ = split_decodes_and_prefills(
            common, decode_threshold=self.reorder_batch_threshold or 1
        )
        block_size = self.kv_cache_spec.block_size
        staging = None
        if num_prefills:
            seq_lens_cpu = common.seq_lens_cpu_upper_bound
            assert seq_lens_cpu is not None
            staging = build_hisparse_prefill_staging_plan(
                common.block_table_tensor[num_decodes:],
                common.seq_lens[num_decodes:],
                block_size,
                hisparse_staging_block_capacity(seq_lens_cpu[num_decodes:], block_size),
            )
        return SdsaHiSparsePagesMetadata(
            num_actual_tokens=common.num_actual_tokens,
            block_table=common.block_table_tensor,
            # The core writes through its cache handle, not a slot mapping.
            slot_mapping=common.slot_mapping,
            num_reqs=common.num_reqs,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            max_query_len=common.max_query_len,
            block_size=self.kv_cache_spec.block_size,
            req_id_per_token=common.token_to_req_indices(self.token_to_req_buffer),
            query_start_loc=common.query_start_loc,
            prefill_staging=staging,
        )


@dataclass
class SdsaIndexerMetadata(SdsaPagesMetadata):
    """Decode requests come first, `decode_rows` tokens each (1 + k with k
    drafts; unequal ones as one-row requests), with their pages in
    `block_table`; the prefill plan covers the rest of the batch. A decode
    request takes the dense or the fused selector (SdsaConfig.decode_fused):
    its length for the one it does not take is 0, and a selector that takes
    none has no lengths. `fused_ends` are its rows' ends in its 128-row tile.
    The step's query tokens go to query rows query_slots: decode tokens to
    their own rows, then prefill tokens to their rows in the plan's tiles.
    `table_rows` select the step's requests whose pages `block_table` holds,
    row by row (one per token when unequal decodes are flattened), so that the
    core takes the same rows of its own pages."""

    num_decodes: int
    decode_rows: int
    table_rows: torch.Tensor | slice
    query_slots: torch.Tensor
    token_requests: torch.Tensor
    dense_lens: torch.Tensor | None
    fused_lens: torch.Tensor | None
    fused_ends: torch.Tensor
    sample_offsets: torch.Tensor
    prefill: SdsaPrefillPlan | None
    # Decode context parallelism (sdsa/dcp.py), else None. Decode groups take
    # the dense selector over this rank's keys: `dense_lens` holds each group's
    # local key count, `dcp_row_lens` each row's (its Top-K's), and
    # `dcp_group_requests` each group's row of `block_table`. Prefill requests
    # come in `dcp_rounds`, each gathered and planned on its own (`prefill` is
    # the first round's plan).
    dcp_row_lens: torch.Tensor | None = None
    dcp_group_requests: torch.Tensor | None = None
    dcp_rounds: list[DcpRound] | None = None


class SdsaIndexerMetadataBuilder(SdsaPagesMetadataBuilder):
    # The JIT warm-up of the union core needs the block table's width.
    requires_block_table_width = True

    def __init__(self, *args, block_table_width: int, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # Under DCP vLLM drops the threshold to 1 unless the builder takes
        # decodes of unequal lengths; DCP's decode rows do (_build_dcp), and a
        # threshold of 1 would make every request that verifies drafts a prefill.
        self._init_reorder_batch_threshold(
            1, supports_spec_as_decode=True, supports_dcp_with_varlen=True
        )
        assert self.reorder_batch_threshold is not None
        config, device = self.vllm_config, self.device
        # Decode requests, or their tokens when flattened.
        rows = config.scheduler_config.max_num_seqs * self.reorder_batch_threshold
        self.token_requests = torch.zeros(rows, dtype=torch.int32, device=device)
        self.decode_slots = torch.arange(rows, dtype=torch.int64, device=device)
        self.dense_lens, self.fused_lens = torch.zeros(2, rows).to(self.token_requests)
        self.fused_ends = torch.zeros(rows, 128).to(self.token_requests)
        capacity = _sample_capacity(config.model_config.max_model_len)
        self.sample_offsets = _sample_offsets(capacity, device)
        self.heads = config.model_config.get_num_attention_heads(config.parallel_config)
        # The SDSA layers of a model share one config; their indexer caches,
        # this builder's layers, hold it.
        context = config.compilation_config.static_forward_context
        self.sdsa_config = context[self.layer_names[0]].sdsa_config
        # The step's prefill core serves every SDSA layer, an MTP head's too:
        # if any core is NVFP4, the token core, the one NVFP4 takes.
        core_dtypes = sdsa_core_cache_dtypes(config)
        self.prefill_dtype = "nvfp4" if "nvfp4" in core_dtypes else core_dtypes[0]
        # The union core's mask rows, in one buffer that each step's plan holds:
        # every layer on the plan, an MTP head's too, writes its rows there.
        group = union_group(self.heads)
        max_model_len = config.model_config.max_model_len
        columns = union_columns(group, self.sdsa_config.top_k, max_model_len)
        max_tokens = config.scheduler_config.max_num_batched_tokens
        self.mask = torch.zeros(
            max_tokens, columns // 32, dtype=torch.int32, device=device
        )
        # Decode context parallelism (sdsa/dcp.py): see SdsaPagesMetadataBuilder.
        if self.dcp_world > 1:
            if self.sdsa_config.fused("decode") is not False:
                raise NotImplementedError(
                    "SDSA under decode context parallelism takes the dense decode "
                    "selector (sdsa_decode_fused false)"
                )
            # Every token may be a decode row (_build_dcp); groups and rows
            # index alike.
            dcp_rows = max(rows, config.scheduler_config.max_num_batched_tokens)
            self.dcp_slots = torch.arange(dcp_rows, dtype=torch.int64, device=device)
            (
                self.dcp_row_lens,
                self.dcp_group_lens,
                self.dcp_group_requests,
                self.dcp_token_requests,
            ) = torch.zeros(4, dcp_rows, dtype=torch.int32, device=device)
            # Local pages a step's prefill gather may take.
            self.dcp_gather_capacity = prefill_gather_capacity(
                config.model_config.max_model_len,
                dcp_gather_page_bytes(config.cache_config.cache_dtype),
                self.dcp_world,
            )
            # Steps whose prefill requests the gather cannot hold.
            self.dcp_gather_fallbacks = 0
        # The JIT warm-up builds the union core's kernels at startup. The
        # config can pick the union core if it picks it for a small step.
        small_step_core = self.sdsa_config.prefill(
            heads=self.heads,
            context=PAGE,
            rows=PAGE,
            kv_cache_dtype=self.prefill_dtype,
        )
        if small_step_core == "union":
            GROUP_UNION_MASKS_KERNEL.register_warmup(
                group=group,
                top_k=self.sdsa_config.top_k,
                max_model_len=max_model_len,
                # Under DCP the union core reads a step's context gathered into
                # TP's paging (sdsa/dcp.py): W times a rank's pages.
                table_pages=block_table_width * self.dcp_world,
                columns=columns,
            )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> SdsaIndexerMetadata:
        common = common_attn_metadata
        if self.dcp_world > 1:
            return self._build_dcp(common)
        # vLLM's indexer builder (DeepseekV32IndexerMetadataBuilder) uses this
        # split too. It puts the decode requests first in the batch.
        assert self.reorder_batch_threshold is not None
        num_decodes, num_prefills, num_tokens, _ = split_decodes_and_prefills(
            common, decode_threshold=self.reorder_batch_threshold
        )
        query_lens = torch.diff(common.query_start_loc_cpu)
        rows = int(query_lens[:num_decodes].max()) if num_decodes else 1
        lengths = common.seq_lens[:num_decodes]
        table_rows = slice(None, num_decodes)
        if ((query_lens[:num_decodes] != rows) & (query_lens[:num_decodes] > 0)).any():
            # Decodes of unequal lengths: each token a one-row decode of its own
            # length, as vLLM's indexer builder flattens them.
            starts = common.query_start_loc[: num_decodes + 1]
            request = torch.arange(num_decodes, device=self.device).repeat_interleave(
                starts.diff(), output_size=num_tokens
            )
            token = torch.arange(num_tokens, device=self.device)
            lengths = lengths[request] - starts[request + 1] + token + 1
            table_rows, num_decodes, rows = request, num_tokens, 1
        rule = self.sdsa_config.fused("decode")
        fused = _fused(rule, lengths)
        dense_lens = fused_lens = None
        if rule is not True:
            dense_lens = self.dense_lens[:num_decodes]
            dense_lens.copy_(lengths.masked_fill(fused, 0))
        if rule is not False:
            fused_lens = self.fused_lens[:num_decodes]
            fused_lens.copy_(lengths.masked_fill(~fused, 0))
            column = torch.arange(128, device=self.device)
            ends = (fused_lens[:, None] - rows + 1 + column).clamp(min=0)
            self.fused_ends[:num_decodes] = ends.masked_fill(column >= rows, 0)
        tokens = self.token_requests[: num_decodes * rows]
        torch.arange(len(tokens), out=tokens).floor_divide_(rows)
        prefill = None
        if num_prefills or rule is not False:
            self.sample_offsets.copy_(
                _sample_offsets(len(self.sample_offsets), self.device)
            )
        if num_prefills:
            requests = slice(common.num_reqs - num_prefills, common.num_reqs)
            seq_lens = common.seq_lens_cpu_upper_bound
            assert seq_lens is not None
            prefill = SdsaPrefillPlan(
                first_row=num_decodes * rows,
                query_lens=tuple(query_lens[requests].tolist()),
                context_lens=tuple(seq_lens[requests].tolist()),
                seq_lens=common.seq_lens[requests],
                block_table=common.block_table_tensor[requests],
                table_rows=requests,
                sample_offsets=self.sample_offsets,
                mask=self.mask,
                heads=self.heads,
                config=self.sdsa_config,
                kv_cache_dtype=self.prefill_dtype,
            )
        return SdsaIndexerMetadata(
            num_actual_tokens=common.num_actual_tokens,
            block_table=common.block_table_tensor[table_rows],
            slot_mapping=self.kernel_page_slots(common),
            num_decodes=num_decodes,
            decode_rows=rows,
            table_rows=table_rows,
            query_slots=(
                self.decode_slots[: len(tokens)]
                if prefill is None
                else prefill.query_slots
            ),
            token_requests=tokens,
            dense_lens=dense_lens,
            fused_lens=fused_lens,
            fused_ends=self.fused_ends.view(-1),
            sample_offsets=self.sample_offsets,
            prefill=prefill,
        )

    def _dcp_row_lengths(self, lengths: torch.Tensor, rows: int) -> torch.Tensor:
        """Rows of `rows`-token requests of `lengths` keys: each row's local
        key count. Row t of a request sees its first lengths - rows + t + 1."""
        offsets = torch.arange(rows - 1, -1, -1, device=lengths.device)
        positions = (lengths[:, None] - offsets.to(lengths.dtype)).flatten()
        return dcp_local_lengths(positions, self.dcp_rank, self.dcp_world)

    def _build_dcp(self, common: CommonAttentionMetadata) -> SdsaIndexerMetadata:
        """Decode context parallelism (sdsa/dcp.py). Decode requests come
        first, as decode rows: a run of requests of one token count of at most
        MAX_ROWS (a decode step, with CUDA graph padding requests of no tokens)
        groups each request's rows; others (unequal decodes) are one-row
        groups, each token a decode of its own length. Their lengths count
        this rank's keys. Prefill requests take TP's prefill plan over their
        context gathered into TP's paging, in rounds of consecutive requests
        that the gather buffer holds at once; only a request it cannot hold
        alone sends every token of the step to a one-row group (exact,
        slower)."""
        from flashinfer.sdsa.shapes import MAX_ROWS

        num_reqs, num_tokens = common.num_reqs, common.num_actual_tokens
        query_start = common.query_start_loc_cpu[: num_reqs + 1]
        query_lens = torch.diff(query_start)
        assert self.reorder_batch_threshold is not None
        num_decodes, num_prefills, num_decode_tokens, _ = split_decodes_and_prefills(
            common, decode_threshold=self.reorder_batch_threshold
        )
        rounds = None
        if num_prefills:
            seq_lens_cpu = common.seq_lens_cpu_upper_bound
            assert seq_lens_cpu is not None
            context_lens = seq_lens_cpu[num_decodes:num_reqs].tolist()
            rounds = prefill_gather_rounds(
                context_lens, self.dcp_world, self.dcp_gather_capacity
            )
            if rounds is None:
                self.dcp_gather_fallbacks += 1
                count = self.dcp_gather_fallbacks
                if count & (count - 1) == 0:  # 1, 2, 4, ...
                    logger.warning(
                        "SDSA DCP%d: a prefill request of %d positions of context "
                        "does not fit the prefill gather (%d positions): its step "
                        "runs every token as a decode row (%d such steps so far)",
                        self.dcp_world,
                        max(context_lens),
                        self.dcp_gather_capacity * self.dcp_world * PAGE,
                        count,
                    )
        if rounds is None:  # every request as decode rows
            num_decodes, num_decode_tokens = num_reqs, num_tokens
        decode_lens = query_lens[:num_decodes]
        rows = int(decode_lens.max()) if num_decodes else 1
        seq_lens = common.seq_lens[:num_decodes]
        # A full CUDA graph's padding requests have no tokens; as in TP, they
        # stay groups of the batch's rows (lengths 0, no keys), so a padded
        # batch keeps the groups its graph was captured with.
        uniform = bool(((decode_lens == rows) | (decode_lens == 0)).all())
        if num_decodes and rows <= MAX_ROWS and uniform:
            groups, count = num_decodes, num_decodes * rows
            row_lens = self._dcp_row_lengths(seq_lens, rows)
            group_requests = torch.arange(groups, device=self.device)
            token_requests = torch.arange(count, device=self.device) // rows
        else:
            groups = count = num_decode_tokens
            starts = common.query_start_loc[: num_decodes + 1]
            request = torch.arange(num_decodes, device=self.device).repeat_interleave(
                starts.diff(), output_size=count
            )
            token = torch.arange(count, device=self.device)
            lengths = seq_lens[request] - starts[request + 1] + token + 1
            row_lens = dcp_local_lengths(lengths, self.dcp_rank, self.dcp_world)
            group_requests = token_requests = request
            rows = 1
        self.dcp_row_lens[:count].copy_(row_lens)
        self.dcp_group_lens[:groups].copy_(row_lens.view(groups, rows)[:, -1])
        self.dcp_group_requests[:groups].copy_(group_requests)
        self.dcp_token_requests[:count].copy_(token_requests)
        prefill, query_slots = None, self.dcp_slots[:count]
        dcp_rounds = None
        if rounds is not None:
            self.sample_offsets.copy_(
                _sample_offsets(len(self.sample_offsets), self.device)
            )
            # The step's query rows: the decode rows, then each round's tiles.
            dcp_rounds, slots, first_row = [], [query_slots], 0
            for first, last in rounds:
                requests = slice(num_decodes + first, num_decodes + last)
                gather = build_prefill_gather(
                    context_lens[first:last],
                    common.block_table_tensor[requests],
                    self.dcp_world,
                    self.dcp_gather_capacity,
                    self.device,
                )
                assert gather is not None
                first_token = int(query_start[requests.start]) - num_decode_tokens
                plan = SdsaPrefillPlan(
                    first_row=0,
                    query_lens=tuple(query_lens[requests].tolist()),
                    context_lens=tuple(context_lens[first:last]),
                    seq_lens=common.seq_lens[requests],
                    block_table=gather.table,
                    sample_offsets=self.sample_offsets,
                    mask=self.mask[first_token:],
                    heads=self.heads,
                    config=self.sdsa_config,
                    kv_cache_dtype=self.prefill_dtype,
                )
                dcp_rounds.append(
                    DcpRound(plan, gather, first_token, first_row, requests)
                )
                slots.append(plan.query_slots + count + first_row)
                first_row += len(plan.query_rows)
            prefill, query_slots = dcp_rounds[0].plan, torch.cat(slots)
            if len(rounds) > 1:
                logger.info_once(
                    "SDSA DCP%d: prefill requests whose context passes the prefill "
                    "gather (%d positions) are gathered in rounds",
                    self.dcp_world,
                    self.dcp_gather_capacity * self.dcp_world * PAGE,
                )
        return SdsaIndexerMetadata(
            num_actual_tokens=common.num_actual_tokens,
            block_table=common.block_table_tensor[:num_reqs],
            slot_mapping=self.kernel_page_slots(common),
            table_rows=slice(None, num_reqs),
            num_decodes=groups,
            decode_rows=rows,
            query_slots=query_slots,
            token_requests=self.dcp_token_requests[:count],
            dense_lens=self.dcp_group_lens[:groups],
            fused_lens=None,
            fused_ends=self.fused_ends.view(-1),
            sample_offsets=self.sample_offsets,
            prefill=prefill,
            dcp_row_lens=self.dcp_row_lens[:count],
            dcp_group_requests=self.dcp_group_requests[:groups],
            dcp_rounds=dcp_rounds,
        )


class SdsaAttentionBackend(AttentionBackend):
    """Core attention over the tokens the indexer selected, in FlashAttention's
    cache layout; K/V BF16, FP8 E4M3, or packed NVFP4."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "nvfp4",
    ]

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        spec = SdsaCoreSpec.from_spec(spec)
        # NVFP4: 2 x 144 B per token; the core reads each kernel page as the K
        # of its tokens, then their V, each its values, then their block scales.
        if spec.state_content_bytes is not None or not spec.kv_quant_mode.is_nvfp4:
            return spec
        return replace(
            spec, state_content_bytes=2 * nvfp4_kv_cache_full_dim(spec.head_size)
        )

    # Attention caches the K/V first, with SdsaAttentionImpl.do_kv_cache_update,
    # at SdsaPagesMetadata.slot_mapping.
    forward_includes_kv_cache_update: bool = False

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[int | MultipleOf]:
        return [PAGE]  # the indexer's page; the Top-K maps keys to slots with it

    @staticmethod
    def get_name() -> str:
        return "NEMOTRON_SHORTCUT_SDSA"

    @staticmethod
    def get_impl_cls() -> type["SdsaAttentionImpl"]:
        return SdsaAttentionImpl

    @staticmethod
    def get_builder_cls() -> type["SdsaPagesMetadataBuilder"]:
        return SdsaPagesMetadataBuilder

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size == SDSA_CORE_HEAD_SIZE

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major == 10

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return SDSA_KV_CACHE_LAYOUTS


class SdsaHiSparseAttentionBackend(SdsaAttentionBackend):
    """The core backend when HiSparse holds the layer's K/V.

    HiSparse keeps K/V in its host source and in its own hot and resident
    pages, which the core reads as token rows through the layer's cache handle;
    the layer's standard KV cache is not used. So no KV cache layout is
    required of the core, and HiSparse's connector picks the block-outermost
    layout it needs. NVFP4 K/V are kept as one 288-byte row per token
    (`nvfp4_rows.py`: K data, K scales, V data, V scales), not in the plain
    cache's pages that keep K and V in separate head slots.
    """

    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "nvfp4",
    ]

    @staticmethod
    def get_builder_cls() -> type["SdsaHiSparseMetadataBuilder"]:
        return SdsaHiSparseMetadataBuilder

    @classmethod
    def supports_hisparse(cls) -> bool:
        return True

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...] | None:
        return None


# The core kernel runs one request per CTA row of its grid (grid z <= 65535).
_CORE_MAX_ROWS = 65535
# The kernel's smaller query tile (Q64). A token's heads may be split into
# requests of at most this many heads each.
_CORE_HEADS_PER_REQUEST = 64
# trtllm_fmha_kernel_launcher.cu: num_qo_heads / num_kv_heads <= 128.
_CORE_MAX_HEADS = 128
# FlashInfer's recommended trtllm-gen workspace size (decode.py: "The
# recommended size is 128MB"); the launcher's multi-CTA scratch takes it all.
_CORE_WORKSPACE_BYTES = 128 << 20


# NVFP4 under HiSparse converts the rows the resolver picked. The gather takes a
# page table and per-token positions; here each token is its own request, its page
# table is the token's resolved rows, and its positions are 0..top_k-1. The two
# helper tensors depend only on (rows per launch, top_k), never on the KV pool size
# (which grows after warmup), so they are plain device tensors made once.
_NVFP4_STEP_HELPERS: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _nvfp4_row_helpers(
    num_tokens: int, top_k: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """(positions (n, top_k), request ids (n,)), int32, for at most num_tokens."""
    key = (device, top_k)
    helpers = _NVFP4_STEP_HELPERS.get(key)
    if helpers is None or helpers[1].shape[0] < num_tokens:
        positions = (
            torch.arange(top_k, dtype=torch.int32, device=device)
            .expand(num_tokens, top_k)
            .contiguous()
        )
        ids = torch.arange(num_tokens, dtype=torch.int32, device=device)
        helpers = (positions, ids)
        _NVFP4_STEP_HELPERS[key] = helpers
    return helpers


# NVFP4 K/V converted to FP8 (rows of [K | V]): workspace shared by the decode
# and prefill conversions; one launch converts as many rows as fit.
_NVFP4_FAST_WORKSPACE_BYTES = 512 << 20
# Decode batches of at least this many requests that verify drafts convert
# each request's selected keys once (compact_nvfp4_kv_cache); smaller ones
# convert each row's (gather_nvfp4_kv_cache_by_position, one launch).
_NVFP4_UNION_MIN_DECODES = 16
# Most row groups (requests, or parts of a long prefill) per compaction launch;
# sizes its key bitmap (a bit per key of max_model_len per group).
_NVFP4_MAX_GROUPS = 256
# Rows per trtllm-gen launch over the converted K/V. trtllm-gen picks its
# kernel (split-KV or not, hence the summation order) by the launch's rows.
# Prefill takes 256-row launches, those of the earlier per-row conversion, so
# its outputs are bit-identical to it. A decode conversion launch's rows attend
# in one launch, in trtllm-gen's own configuration for that many rows (one CTA
# per row once they fill the GPU, no KV split).
_NVFP4_PREFILL_FMHA_ROWS = 256
# Conversion launch tuning (tokens per program, warps); no numerical effect.
_NVFP4_CONVERT_TOKENS = 16
_NVFP4_CONVERT_WARPS = 4
# Rows per trtllm-gen launch under DCP (every head of a row, with its LSE):
# trtllm-gen sizes its split-KV scratch in the 128 MB workspace by the rows.
_DCP_FMHA_ROWS = 1024


def _nvfp4_prefill_launches(
    query_lens: tuple[int, ...],
    context_lens: tuple[int, ...],
    top_k: int,
    region_rows: int,
    max_rows: int,
    max_groups: int,
) -> tuple[list[tuple[int, int, int, int, int]], np.ndarray]:
    """Split prefill requests' tokens into compaction groups and launches.

    A group is a run of one request's tokens whose selected keys get one
    region of the FP8 workspace: all its tokens when the region fits, else
    runs of region_rows // top_k tokens. A group is dense (its region holds
    every key up to its context, by position) when its rows select at least
    as many keys as its context holds, else a union (its region holds each
    selected key once; at most rows * top_k of them). Launches take whole
    groups while their regions fit region_rows, their tokens max_rows and
    they number at most max_groups.

    Returns the launches as (first group, end group, first token, end token,
    largest region), and per group (request, first token, tokens, region
    offset in its launch, dense).

    >>> launches, groups = _nvfp4_prefill_launches(
    ...     (2816, 50), (200_000, 150_000), 2048, 1 << 20, 65535, 256
    ... )
    >>> launches
    [(0, 2, 0, 2866, 200000)]
    >>> groups.tolist()
    [[0, 0, 2816, 0, 1], [1, 2816, 50, 200000, 0]]
    >>> launches, _ = _nvfp4_prefill_launches(
    ...     (3000,), (900_000,), 2048, 300_000, 65535, 256
    ... )
    >>> len(launches), launches[0], launches[-1]
    (21, (0, 1, 0, 146, 299008), (20, 21, 2920, 3000, 163840))
    """
    groups = []
    token = 0
    for request, (tokens, context) in enumerate(zip(query_lens, context_lens)):
        if min(tokens * top_k, context) <= region_rows:
            run = tokens
        else:
            run = max(1, region_rows // top_k)
        run = max(1, min(run, max_rows))
        for first in range(0, tokens, run):
            count = min(run, tokens - first)
            dense = context <= count * top_k
            region = context if dense else count * top_k
            groups.append([request, token + first, count, region, int(dense)])
        token += tokens
    launches, begin, used, rows = [], 0, 0, 0
    for index, group in enumerate(groups):
        count, region = group[2], group[3]
        if index > begin and (
            used + region > region_rows
            or rows + count > max_rows
            or index - begin >= max_groups
        ):
            launches.append((begin, index))
            begin, used, rows = index, 0, 0
        group[3] = used  # the region's offset in its launch
        used += region
        rows += count
        group.append(region)
    launches.append((begin, len(groups)))
    table = np.array(groups, dtype=np.int64).reshape(-1, 6)
    result = []
    for begin, end in launches:
        part = table[begin:end]
        result.append(
            (
                begin,
                end,
                int(part[0, 1]),
                int(part[-1, 1] + part[-1, 2]),
                int(part[:, 5].max()),
            )
        )
    return result, table[:, :5]


def _flat_rows(cache: torch.Tensor) -> torch.Tensor:
    """A HiSparse `(blocks, block_size, row)` cache as one flat `(rows, row)` view.
    Its blocks may be whole rows apart; a row id is `block * rows_per_block + i`."""
    num_blocks, block_size, width = cache.shape
    assert cache.stride(1) == width and cache.stride(2) == 1
    assert cache.stride(0) % width == 0
    rows_per_block = cache.stride(0) // width
    return torch.as_strided(
        cache,
        ((num_blocks - 1) * rows_per_block + block_size, width),
        (width, 1),
        cache.storage_offset(),
    )


class SdsaAttentionImpl(AttentionImpl):
    """MQA over each query's selected tokens. K and V are views of the cache's
    [K | V] rows as page-size-1 pages, so there is no paging and no plan.

    Each phase's core (SdsaConfig) attends in one of three ways. "token": a
    token runs FlashInfer's trtllm-gen head-dim-256 static token-sparse kernel
    as one or more requests, each with an equal share of its heads, whose page
    list is its selected slots, as vLLM's FlashInfer sparse MLA backend
    (FlashInferMLASparseImpl) gives that kernel its selections. "fa4": a token
    is a FlashAttention 4 batch over its selected slots. "union": a group of
    consecutive prefill tokens is an FA4 batch over the union of their
    selections (SdsaPrefillPlan.run), each token's bitmask over it its mask,
    the group's heads in one tile (PackGQA).
    K/V are BF16, FP8 E4M3 or packed NVFP4 with the layer's per-tensor scales;
    for FP8 and NVFP4 the query arrives quantized to FP8 by Attention with the
    layer's q scale, as in vLLM's FlashInfer backend. NVFP4 K/V take the token
    core: their selected tokens are first converted to FP8 scratch by key
    position (FlashInfer's compact_nvfp4_kv_cache, once per request, or
    gather_nvfp4_kv_cache_by_position, per row), divided by 6 to fit E4M3's
    range, which the BMM scales restore. Their decode rows instead attend
    straight from the NVFP4 cache (sdsa/nvfp4_native.py), decoding each
    selected token to the same FP8 bytes; the layer checks that kernel's limits
    when it is built.

    Under decode context parallelism (BF16 or NVFP4 K/V; sdsa/dcp.py) a decode
    row attends with every head over this rank's share of its Top-K and the
    ranks merge their outputs by LSE (_forward_dcp); prefill tokens take TP's
    prefill core over their context gathered from the ranks.
    """

    supports_quant_query_input = True
    # Only decode context parallelism asks for it: trtllm-gen's LSE, base 2.
    can_return_lse_for_decode = True
    lse_base_on_e = False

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
        attn_type: str = AttentionType.DECODER,
        kv_sharing_target_layer_name: str | None = None,
        sinks: torch.Tensor | None = None,
        *,
        topk_indices_buffer: torch.Tensor,
        valid_counts_buffer: torch.Tensor,
        indexer_name: str,
        sdsa_config: SdsaConfig,
        index_group: "HiSparseMLAIndexGroup | None" = None,
    ) -> None:
        if num_kv_heads != 1:
            raise ValueError("SDSA requires one KV head")
        if head_size != SDSA_CORE_HEAD_SIZE:
            raise NotImplementedError("SDSA core attention serves head size 256")
        # trtllm_fmha_kernel_launcher.cu: num_qo_heads / num_kv_heads <= 128.
        if num_heads > 128:
            raise NotImplementedError("SDSA core attention serves at most 128 heads")
        if kv_cache_dtype not in SdsaAttentionBackend.supported_kv_cache_dtypes:
            raise NotImplementedError(
                f"SDSA core does not support {kv_cache_dtype} K/V"
            )
        if alibi_slopes is not None or sliding_window is not None or sinks is not None:
            raise NotImplementedError(
                "SDSA does not support ALiBi, sliding window, or sinks"
            )
        if logits_soft_cap:
            raise NotImplementedError("SDSA does not support logits soft cap")
        if attn_type != AttentionType.DECODER:
            raise NotImplementedError("SDSA supports decoder self-attention only")
        if kv_sharing_target_layer_name is not None:
            raise NotImplementedError("SDSA does not support KV sharing")
        self.num_heads = num_heads
        # The fewest core requests per token that each fit the Q64 tile.
        self.requests_per_token = next(
            n
            for n in range(1, num_heads + 1)
            if num_heads % n == 0 and num_heads // n <= _CORE_HEADS_PER_REQUEST
        )
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = 1
        self.kv_cache_dtype = kv_cache_dtype
        self.attn_type = attn_type
        # The core attends in FP8 for FP8 and NVFP4 caches alike (NVFP4 K/V are
        # converted to FP8); nvfp4_kv adds the packed layout and the conversion.
        self.fp8_kv = is_quantized_kv_cache(kv_cache_dtype)
        self.nvfp4_kv = kv_cache_dtype == "nvfp4"
        if self.nvfp4_kv and not has_nvfp4_kv_conversion():
            raise NotImplementedError(
                "SDSA with NVFP4 K/V needs FlashInfer's conversion by key position "
                "(flashinfer.sdsa.token_sparse.compact_nvfp4_kv_cache and "
                "gather_nvfp4_kv_cache_by_position, FlashInfer 0.7.6 or later)"
            )
        self.topk_indices_buffer = topk_indices_buffer
        self.valid_counts_buffer = valid_counts_buffer
        self.indexer_name = indexer_name
        # Under HiSparse the layer's K/V are in its index group's resident and
        # hot caches and the host source, not in the layer's KV cache.
        self.index_group = index_group
        self.counter_bytes: int | None = None  # needs the device, known in forward
        vllm_config = get_current_vllm_config()
        drafts = vllm_config.num_speculative_tokens
        self.decode_core = sdsa_config.decode(
            heads=num_heads, drafts=drafts, kv_cache_dtype=kv_cache_dtype
        )
        if self.nvfp4_kv and index_group is not None and not has_nvfp4_row_write():
            raise NotImplementedError(
                "SDSA with NVFP4 K/V under HiSparse needs FlashInfer's "
                "flashinfer.page.nvfp4_quantize_append_paged_kv_cache_with_slot_mapping"
            )
        # Key positions are below the context length; the compaction bitmap
        # takes a bit per possible key.
        self.max_keys = vllm_config.model_config.max_model_len + drafts + 1
        self.decode_rows = 1 + drafts
        # NVFP4 decode rows attend straight from the cache (nvfp4_native.py).
        # Its limits are checked here, once: a layer outside them raises.
        self.nvfp4_native = self.nvfp4_kv
        if self.nvfp4_native:
            from vllm.models.nemotron_shortcut.nvidia.sdsa import nvfp4_native

            top_k = topk_indices_buffer.shape[1]
            nvfp4_native.check_supported(top_k, head_size)
            logger.info_once(
                "SDSA NVFP4 decode: straight from the cache (Top-K %d)", top_k
            )
        if self.dcp_world_size > 1:
            if kv_cache_dtype not in ("auto", "bfloat16", "nvfp4"):
                raise NotImplementedError(
                    "SDSA under decode context parallelism serves BF16 and NVFP4 "
                    f"K/V; {kv_cache_dtype} K/V take tensor parallelism without it"
                )
            # Rank r holds positions r, r + W, ... (sdsa/dcp.py).
            if vllm_config.parallel_config.cp_kv_cache_interleave_size != 1:
                raise NotImplementedError(
                    "SDSA under decode context parallelism needs "
                    "--cp-kv-cache-interleave-size 1"
                )
            from vllm.v1.attention.ops.dcp import get_dcp_workspace_max_num_tokens

            # Each rank attends with every head over its keys, as requests of
            # at most a Q64 tile's heads each (sdsa/dcp.py).
            self.dcp_heads = num_heads * self.dcp_world_size
            if self.dcp_heads > _CORE_MAX_HEADS:
                raise NotImplementedError(
                    "SDSA under decode context parallelism attends with every "
                    f"head on each rank: at most {_CORE_MAX_HEADS} in all"
                )
            self.dcp_requests_per_token = next(
                n
                for n in range(1, self.dcp_heads + 1)
                if self.dcp_heads % n == 0
                and self.dcp_heads // n <= _CORE_HEADS_PER_REQUEST
            )
            self.dcp_max_tokens = get_dcp_workspace_max_num_tokens(vllm_config)
            self.dcp_gather_page_bytes = dcp_gather_page_bytes(
                vllm_config.cache_config.cache_dtype
            )
            self.dcp_gather_capacity = prefill_gather_capacity(
                vllm_config.model_config.max_model_len,
                self.dcp_gather_page_bytes,
                self.dcp_world_size,
            )

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        if self.index_group is not None:
            self._update_resident_cache(layer, key, value, slot_mapping)
            return
        # (B, 1, N, 2*D) -> ((B, N, 1, D), (B, N, 1, D)), as FlashAttention's;
        # NVFP4 (B, 1, N, 2*C) -> (B, 2, N, C): each page's K, then its V.
        if self.nvfp4_kv:
            kv_cache = kv_cache.view(len(kv_cache), 2, PAGE, -1)
            key_cache, value_cache = kv_cache.transpose(1, 2).chunk(2, dim=-2)
        else:
            key_cache, value_cache = kv_cache.transpose(1, 2).split(
                self.head_size, dim=-1
            )
        # The core's own slots, in its kernel pages: vLLM's slot mapping holds
        # none for a self-addressed cache (SdsaCoreSpec).
        metadata = get_forward_context().attn_metadata
        if metadata is None:
            return  # no step to write, e.g. a profiling run
        own = metadata[layer.layer_name]
        assert isinstance(own, SdsaPagesMetadata)
        slot_mapping = own.slot_mapping[: len(slot_mapping)]
        ops.reshape_and_cache_flash(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            self.kv_cache_dtype,
            layer._k_scale,
            layer._v_scale,
        )

    def _update_resident_cache(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """Write this step's K/V rows to the resident cache, as the handle's
        write target tells; the host mirror follows `finish_kv_update`."""
        assert self.index_group is not None
        group, cache = self.index_group, self.index_group.cache(0)
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            return  # a profiling run: nothing to write
        group.prepare_for_batch(0, metadata[layer.layer_name])
        resident, slots, num_rows = cache.write_target(
            key.shape[0], slot_mapping.shape[0]
        )
        if self.nvfp4_kv:
            # One 288 B row per token [K data | K scales | V data | V scales]
            # (nvfp4_rows.py), written through FlashInfer's page views of the
            # resident blocks; the slots are `block * block_size + row`, as the
            # plain cache's. The global scales are the layer's, applied back by the
            # core's BMM scales.
            from flashinfer.page import (
                nvfp4_quantize_append_paged_kv_cache_with_slot_mapping,
            )

            data, scales = nvfp4_row_views(resident, self.head_size)
            nvfp4_quantize_append_paged_kv_cache_with_slot_mapping(
                key[:num_rows],
                value[:num_rows],
                slots,
                data,
                scales,
                layer._k_scale,
                layer._v_scale,
                kv_layout="HND",
            )
            cache.finish_kv_update()
            return
        # (B, N, 2*D) rows -> ((B, N, 1, D), (B, N, 1, D)), as the plain cache's.
        key_cache, value_cache = resident.unsqueeze(2).split(self.head_size, dim=-1)
        ops.reshape_and_cache_flash(
            key[:num_rows],
            value[:num_rows],
            key_cache,
            value_cache,
            slots,
            self.kv_cache_dtype,
            layer._k_scale,
            layer._v_scale,
        )
        cache.finish_kv_update()

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: SdsaPagesMetadata | None,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError("SDSA does not support fused output quantization")
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache
        from flashinfer.token_sparse import token_sparse_kv_indices

        from vllm.models.nemotron_shortcut.nvidia.sdsa.mask import sdsa_mask_mod
        from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd

        # Requested before the profiling run returns, so their memory is counted.
        manager = current_workspace_manager()
        workspace = manager.get_persistent(
            "sdsa_core_workspace", (_CORE_WORKSPACE_BYTES,), torch.uint8, zero_init=True
        )
        # Zeroed once; the kernel leaves its split-KV semaphores zeroed.
        if self.counter_bytes is None:
            from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes

            self.counter_bytes = get_trtllm_gen_multi_ctas_kv_counter_bytes(
                _CORE_MAX_ROWS, self.num_heads, num_compute_units(query.device.index)
            )
        counters = manager.get_persistent(
            ("sdsa_core_counters", self.num_heads),
            (self.counter_bytes,),
            torch.uint8,
            zero_init=True,
        )
        # The kernel reads a K and a V slot list per request; ours are one list
        # per token, repeated for each of its requests.
        max_tokens, top_k = self.topk_indices_buffer.shape
        layout = [((max_tokens, 2, top_k), torch.int32), ((max_tokens,), torch.int32)]
        # NVFP4 conversion: FP8 [K | V] rows, then one zero row.
        fast_rows = _NVFP4_FAST_WORKSPACE_BYTES // (2 * self.head_size)
        decode_region = self.decode_rows * top_k
        decode_groups = max(1, min(_NVFP4_MAX_GROUPS, fast_rows // decode_region))
        if self.nvfp4_kv:
            from flashinfer.sdsa.token_sparse import (
                compact_nvfp4_bitmap_numel,
                compact_nvfp4_scratch_numel,
            )

            layout.extend(
                [
                    ((fast_rows + 1, 1, 1, 2 * self.head_size), torch.float8_e4m3fn),
                    (
                        (
                            compact_nvfp4_scratch_numel(
                                _NVFP4_MAX_GROUPS, self.max_keys, fast_rows + 1
                            ),
                        ),
                        torch.int32,
                    ),
                ]
            )
            # Zeroed once; every compaction leaves it zeroed.
            bitmap = manager.get_persistent(
                ("sdsa_nvfp4_bitmap", self.max_keys),
                (compact_nvfp4_bitmap_numel(_NVFP4_MAX_GROUPS, self.max_keys),),
                torch.int32,
                zero_init=True,
            )
            # Decode request i is group i, at region i * decode_region of a launch.
            device = query.device
            group_ids = manager.get_persistent_resource(
                ("sdsa_nvfp4_group_ids", max_tokens),
                lambda: torch.arange(max_tokens, dtype=torch.int32, device=device),
            )
            decode_offsets = manager.get_persistent_resource(
                ("sdsa_nvfp4_decode_offsets", decode_groups, decode_region),
                lambda: (
                    torch.arange(decode_groups, dtype=torch.int64, device=device)
                    * decode_region
                ),
            )
        scratch = manager.get_simultaneous(*layout)
        block_tables, counts = scratch[:2]
        if self.nvfp4_kv:
            converted, compact_scratch = scratch[2:]
        # DCP's buffers and collectives, requested in the profiling run too.
        dcp = (
            self._dcp_resources(query.device, fast_rows)
            if self.dcp_world_size > 1
            else None
        )
        if attn_metadata is None:
            return output.zero_()
        num_tokens = attn_metadata.num_actual_tokens
        metadata = get_forward_context().attn_metadata
        assert isinstance(metadata, dict)
        indexer = metadata[self.indexer_name]
        assert isinstance(indexer, SdsaIndexerMetadata)
        decode_tokens = min(indexer.num_decodes * indexer.decode_rows, num_tokens)
        prefill = indexer.prefill
        core_table = attn_metadata.block_table
        # The decode rows' K/V pages: the same rows of the core's own table.
        decode_table = core_table[indexer.table_rows]

        hisparse = self.index_group is not None
        # Under HiSparse the core's rows are the resolver's, not the indexer's pages.
        decode_table = None if hisparse else core_decode_table(attn_metadata, indexer)
        if hisparse and prefill is not None:
            # The indexer built the unions in the resident cache's rows (see
            # SdsaAttention._hisparse_core_pages).
            assert self.index_group is not None
        block_scales = None
        if hisparse:
            # The hot cache's token rows [K | V]; the resolver's row ids index it.
            assert self.index_group is not None
            rows = _flat_rows(self.index_group.physical_kv_cache(0))
            if self.nvfp4_kv:
                # NVFP4 rows [K data | K scales | V data | V scales]: page-size-1
                # pages of FlashInfer's NVFP4 K/V cache, a row id being a page id.
                (key_cache, value_cache), block_scales = nvfp4_row_views(
                    rows, self.head_size
                )
                kv_dtype = torch.float8_e4m3fn
            else:
                rows = rows.reshape(-1, 1, 1, 2 * self.head_size)
                if self.fp8_kv:
                    rows = rows.view(torch.float8_e4m3fn)
                kv_dtype = rows.dtype
                key_cache, value_cache = rows.split(self.head_size, dim=-1)
        elif self.nvfp4_kv:
            # (B, 1, N, 2*C) -> (B, 2, N, C): each page's K, then its V, each
            # its values, then their block scales.
            kv_cache = kv_cache.view(len(kv_cache), 2, PAGE, -1)
            key_cache, value_cache = kv_cache.chunk(2, dim=1)
            key_cache, key_scales = nvfp4_split_data_scale(key_cache)
            value_cache, value_scales = nvfp4_split_data_scale(value_cache)
            block_scales = (key_scales, value_scales)
            kv_dtype = torch.float8_e4m3fn
        else:
            # (B, 1, N, 2*D) -> token rows [K | V]; K and V as (B*N, 1, 1, D).
            kv_cache = kv_cache.transpose(1, 2)
            if kv_cache.stride(0) != kv_cache.shape[1] * kv_cache.stride(1):
                raise RuntimeError("SDSA core attention requires contiguous KV pages")
            rows = kv_cache.reshape(-1, 1, 1, 2 * self.head_size)
            if self.fp8_kv:
                rows = rows.view(torch.float8_e4m3fn)
            kv_dtype = rows.dtype
            key_cache, value_cache = rows.split(self.head_size, dim=-1)
        if query.dtype != kv_dtype:
            raise TypeError("SDSA core attention needs the query in the K/V dtype")
        bmm1_scale, bmm2_scale = self.scale, 1.0
        if self.fp8_kv:
            bmm1_scale *= layer._q_scale_float * layer._k_scale_float
            bmm2_scale = layer._v_scale_float
        if self.nvfp4_kv:
            # NVFP4's range is 6 * 448: the conversion divides by 6 to fit E4M3.
            bmm1_scale *= 6.0
            bmm2_scale *= 6.0
        if dcp is not None:
            nvfp4: _Nvfp4Scratch | None = None
            if self.nvfp4_kv:
                assert block_scales is not None
                nvfp4 = _Nvfp4Scratch(
                    block_scales=block_scales,
                    bmm_scales=(bmm1_scale, bmm2_scale),
                    converted=converted,
                    compact_scratch=compact_scratch,
                    bitmap=bitmap,
                    group_ids=group_ids,
                    decode_offsets=decode_offsets,
                    decode_groups=decode_groups,
                    decode_region=decode_region,
                    zero_row=fast_rows,
                )
            self._forward_dcp(
                query,
                output,
                indexer,
                dcp,
                (key_cache, value_cache),
                workspace,
                block_tables,
                counts,
                core_table,
                nvfp4,
            )
            if prefill is None:
                return output[:num_tokens]
            cache_pages = kv_cache.view(torch.uint8).view(len(kv_cache), -1)

        def flash(q, out, page_table, lengths, **kwargs) -> None:
            # A 0-dim scale expands to stride 0 everywhere; for one row PyTorch
            # calls that contiguous, so FA4 passes it on and CuTe rejects the 0
            # last stride.
            v_descale = (
                layer._v_scale.reshape(1, 1).expand(len(lengths), 1)
                if self.fp8_kv
                else None
            )
            _flash_attn_fwd(
                q,
                key_cache,
                value_cache,
                page_table=page_table,
                seqused_k=lengths,
                softmax_scale=bmm1_scale,
                v_descale=v_descale,
                out=out,
                **kwargs,
            )

        def per_token(core, tokens, slots, lengths) -> None:
            """Each of `tokens` attends to its lengths[t] slots: as an FA4 batch
            whose page table is slots[t] ("fa4"), or as trtllm-gen requests of
            an equal share of its heads, whose K and V lists are slots[r]
            ("token")."""
            q = query[tokens].reshape(len(lengths), -1, self.head_size)
            out = output[tokens].view_as(q)
            if core == "fa4":
                flash(q[:, None], out[:, None], slots, lengths, num_splits=0)
                return
            trtllm_batch_decode_with_kv_cache(
                q,
                (key_cache, value_cache),
                workspace,
                slots,
                lengths,
                top_k,
                bmm1_scale=bmm1_scale,
                bmm2_scale=bmm2_scale,
                out=out,
                backend="trtllm-gen",
                uses_shared_paged_kv_idx=False,
                multi_ctas_kv_counter_buffer=counters,
                sparse_top_k=top_k,
            )

        def converted_attention(tokens, tables, lengths, launch_rows) -> None:
            """trtllm-gen token-sparse attention of `tokens` (len(lengths)
            requests, `split` per token) over the converted FP8 K/V rows, in
            launches of launch_rows requests (0: one launch), each with the
            argument list built once (SparseDecodeLauncher)."""
            keys, values = converted.chunk(2, dim=-1)
            q = query[tokens].reshape(len(lengths), -1, self.head_size)
            out = output[tokens].view_as(q)
            launcher = SparseDecodeLauncher(
                keys, values, workspace, counters, top_k, bmm1_scale, bmm2_scale
            )
            step = launch_rows or len(lengths) or 1
            launcher.launch_all(q, out, tables, lengths, step)

        def decode_attention(tokens, tables, lengths) -> None:
            """converted_attention over a decode conversion launch's rows, in
            one launch."""
            converted_attention(tokens, tables, lengths, 0)

        def nvfp4_prefill(plan, kv, scales, first_token, sizes) -> None:
            """NVFP4 prefill core for `plan`'s tokens (the step's tokens from
            first_token) over the cache pages `kv` / `scales` (`plan.core_pages`
            addresses them): each request's selected keys converted once, its
            tokens' rows holding key positions; the rows' counts in `sizes`."""
            # The step's plan, made by its first layer (the token core; this
            # layer's `plan.run` kept positions).
            assert plan.core == "token"
            if plan.nvfp4_launches is None:
                launches, groups = _nvfp4_prefill_launches(
                    plan.query_lens,
                    plan.context_lens,
                    top_k,
                    fast_rows,
                    min(max_tokens, _CORE_MAX_ROWS),
                    _NVFP4_MAX_GROUPS,
                )
                device = query.device
                token_groups = np.repeat(
                    np.arange(len(groups), dtype=np.int32), groups[:, 2]
                )
                columns = [groups[:, i].copy() for i in (0, 3, 4)]
                plan.nvfp4_launches = [
                    launches,
                    async_tensor_h2d(token_groups, device, torch.int32),
                    async_tensor_h2d(columns[0].astype(np.int32), device),
                    async_tensor_h2d(columns[1], device, torch.int64),
                    async_tensor_h2d(columns[2].astype(np.int32), device),
                ]
            launches, token_groups, requests, offsets, dense = plan.nvfp4_launches
            logger.info_once(
                "SDSA NVFP4 prefill: once-per-request conversion (dense when a "
                "chunk's rows x %d >= its context, else union), FMHA launches of "
                "%s rows",
                top_k,
                _NVFP4_PREFILL_FMHA_ROWS or "all",
            )
            for begin, end, first, stop, region in launches:
                num_rows = stop - first
                _compact_nvfp4(
                    kv,
                    scales,
                    plan.unions[first:stop],
                    token_groups[first:stop],
                    requests[begin:end],
                    plan.core_pages(core_table),
                    offsets[begin:end],
                    out=converted,
                    block_tables=block_tables,
                    seq_lens=counts,
                    scratch=compact_scratch,
                    bitmap=bitmap,
                    max_keys=self.max_keys,
                    max_capacity=region,
                    zero_row=fast_rows,
                    group_base=begin,
                    group_dense=dense[begin:end],
                    # Valid counts: TP ranks all-gather only the rows' columns
                    # that short contexts can fill; later ones may be stale.
                    lengths=sizes[first:stop],
                    tokens_per_program=_NVFP4_CONVERT_TOKENS,
                    num_warps=_NVFP4_CONVERT_WARPS,
                )
                converted_attention(
                    slice(first_token + first, first_token + stop),
                    block_tables[:num_rows],
                    counts[:num_rows],
                    _NVFP4_PREFILL_FMHA_ROWS,
                )

        def bf16_prefill(plan, first_token, sizes_from) -> None:
            """BF16 prefill core for `plan`'s tokens (the step's tokens from
            first_token) over key_cache / value_cache; their unions' sizes
            are the valid counts from sizes_from."""
            tokens = slice(first_token, first_token + sum(plan.query_lens))
            unions = plan.unions
            sizes = self.valid_counts_buffer[sizes_from : sizes_from + len(unions)]
            if plan.core == "union":
                flash(
                    query[tokens].view(-1, self.num_heads, self.head_size),
                    output[tokens].view(-1, self.num_heads, self.head_size),
                    unions,
                    sizes,
                    cu_seqlens_q=plan.batch_starts,
                    max_seqlen_q=plan.group,
                    mask_mod=sdsa_mask_mod,
                    aux_tensors=[plan.mask],
                )
                return
            # each one-token group's union is its token's slots
            for start in range(0, len(unions), _CORE_MAX_ROWS):
                part = slice(start, start + _CORE_MAX_ROWS)
                slots, first = unions[part], first_token + start
                if plan.core == "token":  # as the K and the V list
                    slots = block_tables[: len(slots)]
                    slots.copy_(unions[part, None, :top_k])
                tokens = slice(first, first + len(slots))
                per_token(plan.core, tokens, slots, sizes[part])

        # Each decode token is `split` core requests. The token core splits a
        # token's heads to fit its Q64 tile, only while the split grid has at
        # most one request per SM and fits the table.
        split = self.requests_per_token if self.decode_core == "token" else 1
        if decode_tokens * split > min(
            num_compute_units(query.device.index), max_tokens
        ):
            split = 1
        tokens_per_launch = min(max_tokens, _CORE_MAX_ROWS) // split
        if hisparse:
            # One resolution for all the step's decode tokens: the resolver
            # reads the requests from the first token on.
            assert self.index_group is not None
            physical, valid = self.index_group.convert_logical_to_physical_topk(
                0,
                self.topk_indices_buffer[:decode_tokens],
                attn_metadata,
                block_stride_rows=None,
                return_valid_counts=True,
            )
        if hisparse and self.nvfp4_kv:
            # Each token is its own request: its page table is its resolved rows
            # (entries past the valid count are -1, never read: lengths=valid), and
            # its positions are 0..top_k-1 (see _nvfp4_row_helpers).
            row_positions, row_ids = _nvfp4_row_helpers(
                max(fast_rows // top_k, 1), top_k, query.device
            )
        # Under HiSparse the decode rows are the resolver's NVFP4 rows (page-size-1
        # pages, linear V scales), not the paged cache the native kernel reads.
        native = bool(
            dcp is None and decode_tokens and self.nvfp4_native and not hisparse
        )
        if native:
            assert block_scales is not None
            shape = (decode_tokens, self.num_heads, self.head_size)
            self._native_decode(
                query[:decode_tokens].reshape(shape),
                (key_cache, value_cache),
                block_scales,
                indexer,
                decode_table,
                (bmm1_scale, bmm2_scale),
                output[:decode_tokens].view(shape),
                (block_tables, converted),
            )
        if dcp is not None or native:  # the decode rows are done
            decode_tokens_left = 0
        elif self.nvfp4_kv and decode_tokens:
            from flashinfer.sdsa.token_sparse import gather_nvfp4_kv_cache_by_position

            # Decode request i owns tokens i * n .. i * n + n - 1 (token_requests).
            rows_per_request = indexer.decode_rows
            requests = -(-decode_tokens // rows_per_request)
            # Under HiSparse the rows are converted one by one: the hot rows have
            # no key-position block table to compact over.
            union = (
                rows_per_request > 1
                and requests >= _NVFP4_UNION_MIN_DECODES
                and not hisparse
            )
            logger.info_once(
                "SDSA NVFP4 decode: %s conversion (%d+ requests x %d rows), "
                "one FMHA launch per conversion launch",
                "union (once per request)" if union else "per-row",
                _NVFP4_UNION_MIN_DECODES if union else 1,
                rows_per_request,
            )
            if union:
                # Each request's selected keys once: its rows overlap.
                per_launch = min(decode_groups, tokens_per_launch // rows_per_request)
                for first in range(0, requests, per_launch):
                    end = min(first + per_launch, requests)
                    tokens = slice(
                        first * rows_per_request,
                        min(end * rows_per_request, decode_tokens),
                    )
                    num_rows = (tokens.stop - tokens.start) * split
                    _compact_nvfp4(
                        (key_cache, value_cache),
                        block_scales,
                        self.topk_indices_buffer[tokens],
                        indexer.token_requests[tokens],
                        group_ids[first:end],
                        decode_table,
                        decode_offsets[: end - first],
                        out=converted,
                        block_tables=block_tables,
                        seq_lens=counts,
                        scratch=compact_scratch,
                        bitmap=bitmap,
                        max_keys=self.max_keys,
                        max_capacity=decode_region,
                        zero_row=fast_rows,
                        group_base=first,
                        requests_per_row=split,
                        tokens_per_program=_NVFP4_CONVERT_TOKENS,
                        num_warps=_NVFP4_CONVERT_WARPS,
                    )
                    decode_attention(tokens, block_tables[:num_rows], counts[:num_rows])
            else:
                per_launch = min(tokens_per_launch, fast_rows // top_k)
                for start in range(0, decode_tokens, per_launch):
                    tokens = slice(start, min(start + per_launch, decode_tokens))
                    num_rows = (tokens.stop - tokens.start) * split
                    if hisparse:
                        count = tokens.stop - tokens.start
                        positions = row_positions[:count]
                        position_requests = row_ids[:count]
                        page_table = physical[tokens].clamp_min(0)
                        extra = dict(lengths=valid[tokens], v_sf_swizzled=False)
                    else:
                        positions = self.topk_indices_buffer[tokens]
                        position_requests = indexer.token_requests[tokens]
                        page_table = decode_table
                        extra = {}
                    gather_nvfp4_kv_cache_by_position(
                        (key_cache, value_cache),
                        block_scales,
                        positions,
                        position_requests,
                        page_table,
                        out=converted,
                        block_tables=block_tables,
                        seq_lens=counts,
                        requests_per_row=split,
                        tokens_per_program=_NVFP4_CONVERT_TOKENS,
                        num_warps=_NVFP4_CONVERT_WARPS,
                        **extra,
                    )
                    decode_attention(tokens, block_tables[:num_rows], counts[:num_rows])
            decode_tokens_left = 0
        else:
            decode_tokens_left = decode_tokens
        for start in range(0, decode_tokens_left, tokens_per_launch):
            stop = min(start + tokens_per_launch, decode_tokens_left)
            num_rows = (stop - start) * split
            if hisparse:
                # K and V lists are the same rows; rows past a token's count
                # are -1 and the kernel may still load them, so point them at
                # the token's own first row: valid memory, never another
                # request's (possibly uninitialized, NaN) hot rows.
                rows = physical[start:stop]
                rows = torch.where(rows < 0, rows[:, :1], rows).clamp_min(0)
                block_tables[:num_rows].view(stop - start, split, 2, top_k).copy_(
                    rows[:, None, None, :]
                )
                counts[:num_rows].view(stop - start, split).copy_(
                    valid[start:stop, None]
                )
            else:
                token_sparse_kv_indices(
                    self.topk_indices_buffer[start:stop],
                    indexer.token_requests[start:stop],
                    decode_table,
                    block_tables=block_tables,
                    seq_lens=counts,
                    requests_per_token=split,
                )
            slots = block_tables[:num_rows]
            if self.decode_core == "fa4":
                slots = slots[:, 0]
            per_token(self.decode_core, slice(start, stop), slots, counts[:num_rows])
        if prefill is not None and self.nvfp4_kv and hisparse:
            from flashinfer.sdsa.token_sparse import gather_nvfp4_kv_cache_by_position

            # Each token's Top-K rows, in the resident cache or, when the context is
            # not all resident, in the pages staged from the host source (as for
            # FP8, below): converted row by row, then attended by the token core.
            assert self.index_group is not None
            cache = self.index_group.cache(0)
            prefill_k, prefill_v, prefill_scales = key_cache, value_cache, block_scales
            if not cache.all_context_pages_on_device:
                plan = attn_metadata.prefill_staging
                host_rows = cache.runtime.host_cache.view(
                    -1, attn_metadata.block_size, cache.runtime.row_width
                )
                staged = cache.stage_prefill_rows(
                    host_rows, plan, attn_metadata.num_decodes
                ).reshape(-1, cache.runtime.row_width)
                (prefill_k, prefill_v), prefill_scales = nvfp4_row_views(
                    staged, self.head_size
                )
            row_positions, row_ids = _nvfp4_row_helpers(
                max(fast_rows // top_k, 1), top_k, query.device
            )
            unions = prefill.unions
            sizes = self.valid_counts_buffer[: len(unions)]
            logger.info_once(
                "SDSA NVFP4 prefill under HiSparse: per-row conversion, FMHA "
                "launches of %s rows",
                _NVFP4_PREFILL_FMHA_ROWS or "all",
            )
            per_launch = min(_CORE_MAX_ROWS, fast_rows // top_k)
            for begin in range(0, len(unions), per_launch):
                part = slice(begin, min(begin + per_launch, len(unions)))
                num_rows = part.stop - part.start
                gather_nvfp4_kv_cache_by_position(
                    (prefill_k, prefill_v),
                    prefill_scales,
                    row_positions[:num_rows],
                    row_ids[:num_rows],
                    unions[part].clamp_min(0),
                    out=converted,
                    block_tables=block_tables,
                    seq_lens=counts,
                    lengths=sizes[part],
                    v_sf_swizzled=False,
                    tokens_per_program=_NVFP4_CONVERT_TOKENS,
                    num_warps=_NVFP4_CONVERT_WARPS,
                )
                converted_attention(
                    slice(decode_tokens + part.start, decode_tokens + part.stop),
                    block_tables[:num_rows],
                    counts[:num_rows],
                    _NVFP4_PREFILL_FMHA_ROWS,
                )
        elif prefill is not None and dcp is not None:
            # Prefill tokens: TP's prefill core (this rank's heads, no combine)
            # per round, over its requests' context gathered from the ranks
            # into TP's paging, which the round plan's unions address; their
            # sizes follow the decode rows' kept counts.
            assert indexer.dcp_rounds and dcp.gather is not None
            blocks = nvfp4_core_token_bytes(self.head_size) if self.nvfp4_kv else None
            for round_ in indexer.dcp_rounds:
                gather = round_.gather
                # The core's own pages of the round's local pages.
                own = core_table[round_.requests][gather.local_rows, gather.local_cols]
                pages = gather_prefill_pages(
                    dcp.comm,
                    cache_pages,
                    gather,
                    dcp.gather,
                    blocks,
                    swizzled_last=self.nvfp4_kv,
                    pack_pages=own.long(),
                )
                first = decode_tokens + round_.first_token
                if self.nvfp4_kv:  # the cache's (B, 2, N, C) view of the pages
                    keys, values = pages.view(-1, *kv_cache.shape[1:]).chunk(2, dim=1)
                    keys, key_scales = nvfp4_split_data_scale(keys)
                    values, value_scales = nvfp4_split_data_scale(values)
                    sizes = self.valid_counts_buffer[first:]
                    kv, scales = (keys, values), (key_scales, value_scales)
                    nvfp4_prefill(round_.plan, kv, scales, first, sizes)
                    continue
                rows = pages.view(torch.bfloat16).view(-1, 1, 1, 2 * self.head_size)
                # flash and per_token read these: the round's gathered K/V.
                key_cache, value_cache = rows.split(self.head_size, dim=-1)
                bf16_prefill(round_.plan, first, first)
        elif prefill is not None and self.nvfp4_kv:
            assert block_scales is not None
            nvfp4_prefill(
                prefill,
                (key_cache, value_cache),
                block_scales,
                decode_tokens,
                self.valid_counts_buffer,
            )
        elif prefill is not None:
            cache = self.index_group.cache(0) if hisparse else None
            if cache is not None and not cache.all_context_pages_on_device:
                # The unions locate the context in pages staged from the host
                # source (SdsaAttention._hisparse_core_pages). Staged here, after
                # this step's rows are written to the resident cache, which the
                # staging reads for the pages it holds.
                plan = attn_metadata.prefill_staging
                host_rows = cache.runtime.host_cache.view(
                    -1, attn_metadata.block_size, cache.runtime.row_width
                )
                staged = cache.stage_prefill_rows(
                    host_rows, plan, attn_metadata.num_decodes
                ).reshape(-1, 1, 1, 2 * self.head_size)
                if self.fp8_kv:
                    staged = staged.view(torch.float8_e4m3fn)
                key_cache, value_cache = staged.split(self.head_size, dim=-1)
            bf16_prefill(prefill, decode_tokens, 0)
        return output[:num_tokens]

    def _native_decode(
        self,
        query: torch.Tensor,
        kv: tuple[torch.Tensor, torch.Tensor],
        kv_scales: tuple[torch.Tensor, torch.Tensor],
        indexer: SdsaIndexerMetadata,
        table: torch.Tensor,
        bmm_scales: tuple[float, float],
        out: torch.Tensor,
        scratch: tuple[torch.Tensor, torch.Tensor],
        lengths: torch.Tensor | None = None,
        lse: torch.Tensor | None = None,
    ) -> None:
        """Decode rows (FP8 `query`, [rows, heads, head_size]) attending straight
        from the NVFP4 cache into `out` (BF16, the same shape) with
        sdsa/nvfp4_native.py: each over its Top-K row (its first `lengths`
        entries, if given), with its base-2 LSE into `lse` ([rows, heads]) if
        given. `table` holds the core's own pages, in the rows the indexer's
        `token_requests` index. `scratch` (int32, any) holds the rows' slots and
        their split partials. The layer checked the kernel's limits when it was
        built, so an error here is a bug and raises."""
        from vllm.models.nemotron_shortcut.nvidia.sdsa import nvfp4_native

        rows = len(query)
        nvfp4_native.decode(
            query.contiguous(),
            kv,
            kv_scales,
            self.topk_indices_buffer[:rows],
            indexer.token_requests[:rows],
            table,
            *bmm_scales,
            out,
            scratch,
            lengths=lengths,
            lse=lse,
        )

    def _dcp_resources(self, device: torch.device, fast_rows: int) -> "_DcpBuffers":
        """DCP's collectives and buffers, shared by the SDSA layers: requested
        on every call, the profiling run included, so their memory is counted
        and the combine's symmetric buffers are allocated on every rank at
        once. NVFP4 K/V convert up to `fast_rows` rows per launch."""
        from flashinfer.utils import get_trtllm_gen_multi_ctas_kv_counter_bytes

        manager = current_workspace_manager()
        heads, max_rows = self.dcp_heads, len(self.valid_counts_buffer)
        request_heads = heads // self.dcp_requests_per_token
        # Zeroed once; the kernel leaves its split-KV semaphores zeroed.
        counters = manager.get_persistent(
            ("sdsa_dcp_counters", request_heads),
            (
                get_trtllm_gen_multi_ctas_kv_counter_bytes(
                    _CORE_MAX_ROWS, request_heads, num_compute_units(device.index)
                ),
            ),
            torch.uint8,
            zero_init=True,
        )
        # Every head's BF16 partial output and FP32 LSE of a step's decode rows.
        partial = manager.get_persistent(
            ("sdsa_dcp_partial", max_rows, heads),
            (max_rows, heads, self.head_size),
            torch.bfloat16,
        )
        lse = manager.get_persistent(
            ("sdsa_dcp_lse", max_rows, heads), (max_rows, heads), torch.float32
        )
        comm = get_sdsa_dcp_comm(
            self.dcp_max_tokens, self.num_heads, self.head_size, device
        )
        gather = prefill_gather_buffer(
            self.dcp_gather_capacity, self.dcp_gather_page_bytes, self.dcp_world_size
        )
        row_offsets = None
        if self.nvfp4_kv:  # one-row groups: group i of a launch at i * top_k
            top_k = self.topk_indices_buffer.shape[1]
            groups = min(_NVFP4_MAX_GROUPS, fast_rows // top_k)
            row_offsets = manager.get_persistent_resource(
                ("sdsa_dcp_row_offsets", groups, top_k),
                lambda: torch.arange(groups, dtype=torch.int64, device=device) * top_k,
            )
        return _DcpBuffers(comm, partial, lse, counters, gather, row_offsets)

    def _forward_dcp(
        self,
        query: torch.Tensor,
        output: torch.Tensor,
        indexer: SdsaIndexerMetadata,
        dcp: "_DcpBuffers",
        kv: tuple[torch.Tensor, torch.Tensor],
        workspace: torch.Tensor,
        block_tables: torch.Tensor,
        counts: torch.Tensor,
        core_table: torch.Tensor,
        nvfp4: "_Nvfp4Scratch | None" = None,
    ) -> None:
        """The decode rows under DCP (sdsa/dcp.py): every row attends with all
        heads (gathered from the ranks) over this rank's share of its Top-K
        (local key positions at the front of its Top-K row, -1 after them, as
        the indexer keeps them), with trtllm-gen's token-sparse kernel, which
        returns each row's LSE: over the BF16 cache, or for NVFP4 K/V
        (`nvfp4`) over its kept keys converted to FP8, unless they attend
        straight from the cache (_native_decode). The ranks' outputs merge by
        their LSEs and this rank keeps its heads, in `output`."""
        from flashinfer.decode import trtllm_batch_decode_with_kv_cache
        from flashinfer.token_sparse import token_sparse_kv_indices

        rows = indexer.num_decodes * indexer.decode_rows
        if rows == 0:
            return
        max_tokens, top_k = self.topk_indices_buffer.shape
        split = self.dcp_requests_per_token
        heads = self.dcp_heads // split  # per attention request
        query_all = dcp.comm.gather_query(
            query[:rows].reshape(rows, self.num_heads, self.head_size)
        )
        out, lse = dcp.partial[:rows], dcp.lse[:rows]
        kept = self.valid_counts_buffer[:rows]

        def attend(
            tokens: slice, kv_rows, bmm1_scale: float, bmm2_scale: float
        ) -> None:
            """Rows `tokens` over `kv_rows`, their K and V lists and counts at
            the front of block_tables and counts, _DCP_FMHA_ROWS at a time."""
            for start in range(tokens.start, tokens.stop, _DCP_FMHA_ROWS):
                stop = min(start + _DCP_FMHA_ROWS, tokens.stop)
                lists = slice(
                    (start - tokens.start) * split, (stop - tokens.start) * split
                )
                num_requests = lists.stop - lists.start
                trtllm_batch_decode_with_kv_cache(
                    query_all[start:stop].reshape(num_requests, heads, self.head_size),
                    kv_rows,
                    workspace,
                    block_tables[lists],
                    counts[lists],
                    top_k,
                    bmm1_scale=bmm1_scale,
                    bmm2_scale=bmm2_scale,
                    out=out[start:stop].view(num_requests, heads, self.head_size),
                    backend="trtllm-gen",
                    uses_shared_paged_kv_idx=False,
                    multi_ctas_kv_counter_buffer=dcp.counters,
                    sparse_top_k=top_k,
                    lse=lse[start:stop].view(num_requests, heads),
                )

        tokens_per_launch = min(max_tokens, _CORE_MAX_ROWS) // split
        if nvfp4 is None:  # BF16 K/V: the lists hold the cache's slots
            per_launch = min(_DCP_FMHA_ROWS, max_tokens // split)
            for start in range(0, rows, per_launch):
                stop = min(start + per_launch, rows)
                token_sparse_kv_indices(
                    self.topk_indices_buffer[start:stop],
                    indexer.token_requests[start:stop],
                    core_table,  # the core's own pages, rows as the indexer's
                    block_tables=block_tables,
                    seq_lens=counts,
                    requests_per_token=split,
                )
                # BF16 K/V: no quantization scales
                attend(slice(start, stop), kv, self.scale, 1.0)
        elif split == 1 and self.nvfp4_native:
            self._native_decode(
                query_all,
                kv,
                nvfp4.block_scales,
                indexer,
                core_table,
                nvfp4.bmm_scales,
                out,
                (block_tables, nvfp4.converted),
                lengths=kept,
                lse=lse,
            )
        else:
            fp8_rows = nvfp4.converted.chunk(2, dim=-1)
            convert = dict(
                out=nvfp4.converted,
                block_tables=block_tables,
                seq_lens=counts,
                scratch=nvfp4.compact_scratch,
                bitmap=nvfp4.bitmap,
                max_keys=self.max_keys,
                zero_row=nvfp4.zero_row,
                requests_per_row=split,
                tokens_per_program=_NVFP4_CONVERT_TOKENS,
                num_warps=_NVFP4_CONVERT_WARPS,
            )
            rows_per_request, requests = indexer.decode_rows, indexer.num_decodes
            if rows_per_request > 1 and requests >= _NVFP4_UNION_MIN_DECODES:
                # Each request's kept keys once: its rows overlap.
                per_launch = min(
                    nvfp4.decode_groups, tokens_per_launch // rows_per_request
                )
                for first in range(0, requests, per_launch):
                    end = min(first + per_launch, requests)
                    tokens = slice(first * rows_per_request, end * rows_per_request)
                    _compact_nvfp4(
                        kv,
                        nvfp4.block_scales,
                        self.topk_indices_buffer[tokens],
                        indexer.token_requests[tokens],
                        nvfp4.group_ids[first:end],
                        core_table,
                        nvfp4.decode_offsets[: end - first],
                        max_capacity=nvfp4.decode_region,
                        group_base=first,
                        lengths=kept[tokens],
                        **convert,
                    )
                    attend(tokens, fp8_rows, *nvfp4.bmm_scales)
            else:
                # Each row its own group: only its kept keys are converted.
                assert dcp.row_offsets is not None
                per_launch = min(len(dcp.row_offsets), tokens_per_launch)
                for start in range(0, rows, per_launch):
                    tokens = slice(start, min(start + per_launch, rows))
                    _compact_nvfp4(
                        kv,
                        nvfp4.block_scales,
                        self.topk_indices_buffer[tokens],
                        nvfp4.group_ids[tokens],
                        indexer.token_requests[tokens],
                        core_table,
                        dcp.row_offsets[: tokens.stop - start],
                        max_capacity=top_k,
                        group_base=start,
                        lengths=kept[tokens],
                        **convert,
                    )
                    attend(tokens, fp8_rows, *nvfp4.bmm_scales)
        # A row that keeps none of its Top-K here has an undefined output and
        # LSE: an LSE of -inf weighs it 0 in the merge, which then skips it.
        lse.masked_fill_(kept[:, None] == 0, float("-inf"))
        merged = dcp.comm.combine(out, lse)
        output[:rows].view(rows, -1).copy_(merged.view(rows, -1))


@dataclass
class _Nvfp4Scratch:
    """A forward's NVFP4 block scales and BMM scales, and its conversion's
    buffers (SdsaAttentionImpl.forward): FP8 [K | V] rows `converted`, of
    which `zero_row` stays zero, the compaction's scratch and bitmap, group
    ids, and `decode_groups` decode requests' region offsets, `decode_region`
    rows apart."""

    block_scales: tuple[torch.Tensor, torch.Tensor]
    bmm_scales: tuple[float, float]
    converted: torch.Tensor
    compact_scratch: torch.Tensor
    bitmap: torch.Tensor
    group_ids: torch.Tensor
    decode_offsets: torch.Tensor
    decode_groups: int
    decode_region: int
    zero_row: int


@dataclass
class _DcpBuffers:
    """The SDSA layers' DCP collectives and buffers (SdsaAttentionImpl)."""

    comm: SdsaDcpComm
    partial: torch.Tensor  # [rows, W * H, D] BF16 partial outputs
    lse: torch.Tensor  # [rows, W * H] FP32 base-2 LSEs
    counters: torch.Tensor  # trtllm-gen's split-KV semaphores, all heads
    gather: torch.Tensor | None  # the prefill gather's buffer (sdsa/dcp.py)
    row_offsets: torch.Tensor | None  # NVFP4: one-row groups' region offsets
