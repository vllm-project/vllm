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

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate
from typing import ClassVar

import torch
from torch import nn

from vllm.config import VllmConfig, get_current_vllm_config
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadata,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    SlidingWindowManager,
    SparseSlidingWindowManager,
)
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheLayerConfig

from .ops.sconv import sconv_seq_metadata

# Stream order within the per-head packed D (== contiguous sub-ranges).
_K, _V, _ATTN, _MLP = 0, 1, 2, 3


@dataclass
class InklingSconvMetadata(AttentionMetadata):
    block_table: torch.Tensor  # [num_reqs, max_blocks] physical blocks per req
    slot_mapping: torch.Tensor  # [T] int64 flat slot of each token (-1 => skip)
    seq_idx: torch.Tensor  # [T] int32 token -> batch request
    query_start: torch.Tensor  # [T] int32 first x-row of each token's request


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


class PagedConvState(nn.Module, AttentionLayerBase):
    """Short-conv inputs of one decoder layer, kept as a sliding-window KV cache.

    `stream_widths` are the per-head channels of each conv stream, packed in
    order along `D`.
    """

    def __init__(
        self,
        *,
        num_kv_heads: int,
        stream_widths: Sequence[int],
        kernel_size: int,
        prefix: str,
        sparse_history: bool = False,
    ) -> None:
        super().__init__()
        self.prefix = prefix
        self.sparse_history = sparse_history
        # Bound to the manager-allocated paged cache by bind_kv_cache; a
        # placeholder until then. Read out-of-band by InklingShortConv.
        self.kv_cache = torch.tensor([])
        self.num_kv_heads = num_kv_heads
        # Padded to a power of two so every layer's conv page is the same size.
        # The page unifier may still scale the logical conv block size up to
        # match a larger attention page; index the bound cache with its runtime
        # token dim (``cache_block_size``), not this kernel window size.
        self.head_size = 1 << (sum(stream_widths) - 1).bit_length()
        self.sliding_window = kernel_size
        self.block_size = kernel_size
        # Per-head D-sub-range (offset, width) for each stream. Streams share
        # the cache; each writes/reads its own width across all H heads.
        self.stream_ranges: tuple[tuple[int, int], ...] = tuple(
            zip(accumulate(stream_widths, initial=0), stream_widths)
        )
        vllm_config = get_current_vllm_config()
        self._dtype = vllm_config.model_config.dtype
        assert self._dtype == torch.bfloat16, (
            f"sconv SWA cache supports bfloat16 only, got {self._dtype}"
        )
        # Register in the forward context so the runner enumerates this owner as
        # an attention-like layer (get_kv_cache_config / get_attn_backend).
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

    def get_metadata(self) -> InklingSconvMetadata | None:
        """This step's metadata, or None before the cache is bound (profiling)."""
        attn_metadata = get_forward_context().attn_metadata
        if not isinstance(attn_metadata, dict) or self.kv_cache.numel() == 0:
            return None
        metadata = attn_metadata.get(self.prefix)
        assert metadata is None or isinstance(metadata, InklingSconvMetadata)
        return metadata

    def get_attn_backend(self) -> type[AttentionBackend]:
        return InklingSconvBackend

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        spec = AttentionSpec(
            block_size=self.block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_size,
            head_size_v=0,  # all streams packed into head_size
            dtype=self._dtype,
        )
        # One launch writes the current tokens' conv inputs and reads the
        # earlier ones (see `ops/sconv.py`): no hits on blocks other requests
        # fill in the same step.
        # Connectors read the retention interval even with prefix caching off,
        # and a later microbatch can read conv rows from inside the same step.
        if (
            self.sparse_history
            and vllm_config.cache_config.prefix_cache_retention_interval == 0
            and not vllm_config.parallel_config.use_ubatching
        ):
            return SparseSlidingWindowManager.layer_config(
                spec,
                sliding_window=self.sliding_window,
                same_step_hits=False,
                num_speculative_tokens=vllm_config.num_speculative_tokens,
                max_in_flight_steps=vllm_config.max_concurrent_batches,
                num_lookahead_tokens=vllm_config.num_lookahead_tokens,
            )
        return SlidingWindowManager.layer_config(
            spec, sliding_window=self.sliding_window, same_step_hits=False
        )


class InklingConvState(PagedConvState):
    """Conv state of an Inkling layer's K, V, attn-output and mlp-output streams."""

    def __init__(
        self,
        *,
        num_kv_heads: int,
        head_dim: int,
        hidden_size: int,
        kernel_size: int,
        prefix: str,
        replicate_hidden: bool = False,
        sparse_history: bool = False,
    ) -> None:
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
        local_kv_heads = num_kv_heads // tp_size
        hidden_per_head = hidden_size // (
            local_kv_heads if replicate_hidden else num_kv_heads
        )
        super().__init__(
            num_kv_heads=local_kv_heads,
            stream_widths=(head_dim, head_dim, hidden_per_head, hidden_per_head),
            kernel_size=kernel_size,
            prefix=prefix,
            sparse_history=sparse_history,
        )
