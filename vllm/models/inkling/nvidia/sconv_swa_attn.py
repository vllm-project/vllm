# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Inkling short-conv state managed as a sliding-window KV cache.

Each decoder layer owns one `InklingConvState` (an `AttentionLayerBase`) that
emits a single sliding-window KV cache for the layer's 4 sconv streams (K, V,
attn-output, mlp-output), packed head-major into one block:

    H = num_kv_heads (per-rank), N = block_size = sconv_kernel_size,
    D = head_dim(K) + head_dim(V) + hidden/H(attn) + hidden/H(mlp)

`D` is TP-invariant; per rank we store `H/TP` heads of width `D`. The conv
reads/writes this cache out-of-band via a custom backend; the (smaller) conv page
is padded up to the uniform attention page by `unify_kv_cache_spec_page_size`.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, ClassVar

import torch
from torch import nn

from vllm.config import VllmConfig, get_current_vllm_config
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadata,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.v1.core.single_type_kv_cache_manager import SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheLayerConfig
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.utils import AttentionGroup

from .ops.sconv import sconv_dedicated_metadata, sconv_seq_metadata

# Stream order within the per-head packed D (== contiguous sub-ranges).
_K, _V, _ATTN, _MLP = 0, 1, 2, 3


@dataclass
class InklingSconvMetadata(AttentionMetadata):
    block_table: torch.Tensor  # [num_reqs, max_blocks] physical blocks per req
    slot_mapping: torch.Tensor  # [T] int64 flat slot of each token (-1 => skip)
    seq_idx: torch.Tensor  # [T] int32 token -> batch request
    query_start: torch.Tensor  # [T] int32 first x-row of each token's request
    inline_write: bool = True
    query_start_loc: torch.Tensor | None = None
    max_reqs_bound: int = 0


class InklingSconvMetadataBuilder(AttentionMetadataBuilder[InklingSconvMetadata]):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        assert isinstance(kv_cache_spec, AttentionSpec)
        # Persistent per-token buffers for CUDA graph capture.
        max_num_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.seq_idx_buffer = torch.empty(
            max_num_tokens, dtype=torch.int32, device=device
        )
        self.query_start_buffer = torch.empty(
            max_num_tokens, dtype=torch.int32, device=device
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> InklingSconvMetadata:
        num_reqs = common_attn_metadata.num_reqs
        num_actual_tokens = int(common_attn_metadata.query_start_loc_cpu[-1])
        num_padded_tokens = common_attn_metadata.slot_mapping.shape[0]
        assert num_padded_tokens >= num_actual_tokens

        # Per-token seq_idx (owning request) and query_start (first x-row of
        # that request; the fused kernel uses it to tell same-forward taps,
        # read from x, from pre-forward taps, read from cache) in one launch.
        sconv_seq_metadata(
            common_attn_metadata.query_start_loc,
            num_reqs,
            num_actual_tokens,
            self.seq_idx_buffer,
            self.query_start_buffer,
            num_padded_tokens,
        )

        return InklingSconvMetadata(
            block_table=common_attn_metadata.block_table_tensor,
            slot_mapping=common_attn_metadata.slot_mapping[:num_padded_tokens],
            seq_idx=self.seq_idx_buffer[:num_padded_tokens],
            query_start=self.query_start_buffer[:num_padded_tokens],
        )


class InklingSconvBackend(AttentionBackend):
    """Custom dummy backend for the sconv sliding-window cache management."""

    @staticmethod
    def get_name() -> str:
        return "INKLING_SCONV_SWA"

    @staticmethod
    def get_impl_cls():
        raise NotImplementedError(
            "InklingSconvBackend has no attention impl; the conv runs out-of-band."
        )

    @staticmethod
    def get_builder_cls() -> type[InklingSconvMetadataBuilder]:
        return InklingSconvMetadataBuilder


class InklingConvState(nn.Module, AttentionLayerBase):
    """Per-decoder-layer owner emitting one sliding-window conv-state spec."""

    def __init__(
        self,
        *,
        num_kv_heads: int,
        head_dim: int,
        hidden_size: int,
        kernel_size: int,
        prefix: str,
        replicate_hidden: bool = False,
        dedicated_pool: bool = False,
    ) -> None:
        super().__init__()
        self.prefix = prefix
        # Bound to the manager-allocated paged cache by bind_kv_cache (or to a
        # dedicated ring pool by InklingConvModelState); placeholder until then.
        self.kv_cache = torch.tensor([])
        tp_size = get_tensor_model_parallel_world_size()
        # Guardrails for the conv-state layout below; only these are exercised.
        # tp_size <= num_kv_heads keeps >=1 whole KV head per rank (no
        # replication/clamping).
        assert tp_size <= num_kv_heads, (
            f"sconv SWA cache supports tp_size <= num_kv_heads ({num_kv_heads}), "
            f"got {tp_size}"
        )
        # By default the attn-/mlp-output sconv streams are hidden-sharded:
        # each rank owns its H/tp chunk (the sublayer outputs are
        # reduce-scattered / all-gathered around the conv), so D is
        # TP-invariant. With ``replicate_hidden``, each rank spreads the full
        # hidden width over its local heads, so D grows with TP.
        self.num_kv_heads = num_kv_heads // tp_size
        hidden_per_head = hidden_size // (
            self.num_kv_heads if replicate_hidden else num_kv_heads
        )
        vllm_config = get_current_vllm_config()
        self._dtype = vllm_config.model_config.dtype
        assert self._dtype == torch.bfloat16, (
            f"sconv SWA cache supports bfloat16 only, got {self._dtype}"
        )
        # When prefix caching and speculative decoding are disabled on TP=1,
        # detach ShortConv from the Hybrid KV Cache Manager into a dedicated
        # fixed-size BF16 ring pool managed by InklingConvModelState. Speculative
        # verification needs >W un-aliased slots to roll back rejected drafts,
        # so it stays on SlidingWindowManager.
        parallel_config = vllm_config.parallel_config
        self.use_dedicated_pool = bool(
            dedicated_pool
            and not vllm_config.cache_config.enable_prefix_caching
            and tp_size == 1
            and parallel_config.pipeline_parallel_size == 1
            and vllm_config.speculative_config is None
            and vllm_config.kv_transfer_config is None
            and not parallel_config.enable_dbo
            and parallel_config.prefill_context_parallel_size == 1
            and parallel_config.decode_context_parallel_size == 1
        )
        raw_head_size = 2 * head_dim + 2 * hidden_per_head
        self.head_size = (
            raw_head_size
            if self.use_dedicated_pool
            else 1 << (raw_head_size - 1).bit_length()
        )
        self.sliding_window = kernel_size
        self.block_size = kernel_size
        # Per-head D-sub-range (offset, width) for each stream. Streams share
        # the cache; each writes/reads its own width across all H heads.
        self.stream_ranges: tuple[tuple[int, int], ...] = (
            (0, head_dim),  # _K
            (head_dim, head_dim),  # _V
            (2 * head_dim, hidden_per_head),  # _ATTN
            (2 * head_dim + hidden_per_head, hidden_per_head),  # _MLP
        )
        if not self.use_dedicated_pool:
            # Register in the forward context so the runner enumerates this
            # owner as an attention-like layer (get_kv_cache_config /
            # get_attn_backend).
            compilation_config = vllm_config.compilation_config
            if prefix in compilation_config.static_forward_context:
                raise ValueError(f"Duplicate layer name: {prefix}")
            compilation_config.static_forward_context[prefix] = self

    def forward(self): ...

    @property
    def cache_block_size(self) -> int:
        """Return the block size used by cache metadata and physical indexing."""
        if self.kv_cache.numel() > 0:
            return self.kv_cache.shape[2]
        return self.block_size

    def get_attn_backend(self) -> type[AttentionBackend]:
        return InklingSconvBackend

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        spec = AttentionSpec(
            block_size=self.block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_size,
            head_size_v=0,  # all 4 streams packed into head_size
            dtype=self._dtype,
        )
        # One launch writes the current tokens' conv inputs and reads the
        # earlier ones (see `ops/sconv.py`): no hits on blocks other requests
        # fill in the same step.
        return SlidingWindowManager.layer_config(
            spec, sliding_window=self.sliding_window, same_step_hits=False
        )


class InklingConvModelState(DefaultModelState):
    """ModelState managing Inkling's dedicated BF16 ShortConv ring pool.

    Allocated during model-state initialization (before KV cache memory
    profiling) so the Hybrid KV Cache Manager automatically accounts for the
    dedicated pool footprint while forming groups purely over Attention layers.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        seen_ids: set[int] = set()
        self._sconv_owners: list[InklingConvState] = []
        for m in model.modules():
            cands = [m] if isinstance(m, InklingConvState) else []
            # Loop passes > 0 live in a plain tuple (layer.conv_states).
            extra = getattr(m, "conv_states", None)
            if isinstance(extra, (tuple, list, nn.ModuleList)):
                cands.extend(c for c in extra if isinstance(c, InklingConvState))
            for owner in cands:
                if owner.use_dedicated_pool and id(owner) not in seen_ids:
                    seen_ids.add(id(owner))
                    self._sconv_owners.append(owner)
        self._sconv_pools: list[torch.Tensor] = []
        self._sconv_bindings: list[tuple[InklingConvState, torch.Tensor]] = []
        self._sconv_block_size: int = 4
        if not self._sconv_owners:
            return

        block_sizes = {o.block_size for o in self._sconv_owners}
        assert len(block_sizes) == 1, (
            f"Dedicated ShortConv pool expects uniform kernel_size, got {block_sizes}"
        )
        self._sconv_block_size = next(iter(block_sizes))

        # Group layers with matching per-layer geometry into contiguous pools.
        # Slot 0 is reserved as a scratch/padding sink for prefill & CUDA graph
        # capture; active requests occupy slots [1, max_num_reqs].
        grouped: dict[
            tuple[int, int, int, torch.dtype], list[InklingConvState]
        ] = {}
        for owner in self._sconv_owners:
            key = (
                owner.num_kv_heads,
                owner.block_size,
                owner.head_size,
                owner._dtype,
            )
            grouped.setdefault(key, []).append(owner)

        for (num_heads, blk_sz, head_sz, dtype), owners in grouped.items():
            pool = torch.zeros(
                (len(owners), self.max_num_reqs + 1, num_heads, blk_sz, head_sz),
                dtype=dtype,
                device=device,
            )
            self._sconv_pools.append(pool)
            for idx, owner in enumerate(owners):
                view = pool[idx]
                owner.kv_cache = view
                self._sconv_bindings.append((owner, view))

        # Persistent fixed-address GPU buffers for CUDA graph capture & replay.
        comp_cfg = vllm_config.compilation_config
        max_capture = max(
            comp_cfg.max_cudagraph_capture_size or 0,
            max(comp_cfg.cudagraph_capture_sizes or [0]),
            max(comp_cfg.prefill_cudagraph_capture_token_sizes or [0]),
            max(comp_cfg.decode_cudagraph_capture_request_sizes or [0]),
        )
        max_buf = max(self.max_num_tokens, self.max_num_reqs + 16, max_capture)
        self._sconv_block_table = torch.zeros(
            (self.max_num_reqs, 1), dtype=torch.int32, device=device
        )
        self._sconv_query_start_loc = torch.zeros(
            self.max_num_reqs + 1, dtype=torch.int32, device=device
        )
        self._sconv_slot_mapping = torch.full(
            (max_buf,), -1, dtype=torch.int64, device=device
        )
        self._sconv_seq_idx = torch.zeros(
            max_buf, dtype=torch.int32, device=device
        )
        self._sconv_query_start = torch.zeros(
            max_buf, dtype=torch.int32, device=device
        )

    def get_additional_cg_support(self) -> tuple[AttentionCGSupport, str | None]:
        if self._sconv_owners:
            return AttentionCGSupport.UNIFORM_BATCH, InklingSconvBackend.get_name()
        return super().get_additional_cg_support()

    def initialize_kv_cache(
        self, kv_cache_config: KVCacheConfig, block_tables: BlockTables
    ) -> None:
        super().initialize_kv_cache(kv_cache_config, block_tables)
        # Re-bind dedicated pool views in case cudagraph memory profiling's
        # teardown cleared `owner.kv_cache` on submodule-registered owners.
        for pool in self._sconv_pools:
            pool.zero_()
        for owner, view in self._sconv_bindings:
            owner.kv_cache = view

    def capture_inner_cudagraphs(
        self,
        input_buffers: InputBuffers,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        super().capture_inner_cudagraphs(
            input_buffers, block_tables, attn_groups, kv_cache_config, stream
        )
        if self._sconv_pools:
            ctx = torch.cuda.stream(stream) if stream is not None else nullcontext()
            with ctx:
                for pool in self._sconv_pools:
                    pool.zero_()

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    ) -> dict[str, Any]:
        attn_metadata = super().prepare_attn(
            input_batch=input_batch,
            cudagraph_mode=cudagraph_mode,
            block_tables=block_tables,
            slot_mappings=slot_mappings,
            attn_groups=attn_groups,
            kv_cache_config=kv_cache_config,
            for_capture=for_capture,
            ubatch_idx=ubatch_idx,
            model_specific_attn_metadata=model_specific_attn_metadata,
        )
        if not self._sconv_owners:
            return attn_metadata

        num_actual_reqs = input_batch.num_reqs
        num_actual_tokens = input_batch.num_tokens
        # Both FULL and PIECEWISE graphs execute in-graph ShortConv layers over
        # `num_tokens_after_padding` rows, so padded rows must always get slot=-1.
        num_padded_tokens = input_batch.num_tokens_after_padding
        max_reqs_bound = min(
            max(num_padded_tokens, num_actual_reqs, 1), self.max_num_reqs
        )
        num_reqs_padded = max(input_batch.num_reqs_after_padding, max_reqs_bound)

        max_query_len = input_batch.max_query_len
        if max_query_len is None:
            max_query_len = (
                int(input_batch.num_scheduled_tokens.max())
                if num_actual_reqs > 0
                else 1
            )

        cfg_cg_mode = self.vllm_config.compilation_config.cudagraph_mode
        has_mixed_cg = (
            cfg_cg_mode is not None
            and cfg_cg_mode.mixed_mode() != CUDAGraphMode.NONE
        )
        if has_mixed_cg:
            # Token-keyed mixed graphs (PIECEWISE or FULL) capture on a dummy
            # batch (1 token/req when T <= max_num_seqs) and replay on prefills
            # with max_query_len > 1. Keep inline_write=False on all token-keyed
            # paths so capture and replay execute the identical persistent-buffer
            # sconv_commit_tail sequence, while separate FULL decode graphs stay
            # single-launch inline.
            assert cfg_cg_mode is not None
            separate_decode_full = (
                cfg_cg_mode.separate_routine()
                and cfg_cg_mode.decode_mode() == CUDAGraphMode.FULL
            )
            inline_write = (
                separate_decode_full
                and (for_capture or cudagraph_mode == CUDAGraphMode.FULL)
                and max_query_len == 1
            )
        else:
            inline_write = max_query_len == 1

        if for_capture:
            if not torch.cuda.is_current_stream_capturing():
                self._sconv_block_table[:num_reqs_padded].fill_(0)
                if not inline_write:
                    self._sconv_query_start_loc[: max_reqs_bound + 1].fill_(0)
                self._sconv_slot_mapping[:num_padded_tokens].fill_(-1)
                self._sconv_seq_idx[:num_padded_tokens].fill_(0)
                self._sconv_query_start[:num_padded_tokens].fill_(0)
        else:
            attn_slot_mapping = (
                slot_mappings[0] if slot_mappings.numel() > 0 else None
            )
            sconv_dedicated_metadata(
                input_batch.query_start_loc[: num_actual_reqs + 1],
                input_batch.idx_mapping[:num_actual_reqs],
                input_batch.positions[:num_padded_tokens],
                self._sconv_block_table.view(-1),
                self._sconv_slot_mapping,
                self._sconv_seq_idx,
                self._sconv_query_start,
                num_actual_reqs,
                num_actual_tokens,
                num_padded_tokens,
                block_size=self._sconv_block_size,
                inline_write=inline_write,
                qsl_out=None if inline_write else self._sconv_query_start_loc,
                num_reqs_padded=num_reqs_padded,
                attn_slot_mapping=attn_slot_mapping,
            )

        sconv_md = InklingSconvMetadata(
            block_table=self._sconv_block_table[:num_reqs_padded],
            slot_mapping=self._sconv_slot_mapping[:num_padded_tokens],
            seq_idx=self._sconv_seq_idx[:num_padded_tokens],
            query_start=self._sconv_query_start[:num_padded_tokens],
            inline_write=inline_write,
            query_start_loc=(
                None
                if inline_write
                else self._sconv_query_start_loc[: max_reqs_bound + 1]
            ),
            max_reqs_bound=0 if inline_write else max_reqs_bound,
        )
        for owner in self._sconv_owners:
            attn_metadata[owner.prefix] = sconv_md
        return attn_metadata
