# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Backend for GatedDeltaNet attention."""

import math
from dataclasses import dataclass, replace
from typing import Literal

import torch

from vllm import envs
from vllm._aiter_ops import rocm_aiter_ops
from vllm.config import VllmConfig
from vllm.model_executor.layers.mamba.abstract import (
    get_kv_cache_checkpoint_alignment,
    get_mamba_num_speculative_blocks,
    get_mamba_prefill_checkpoint_grid,
)
from vllm.model_executor.layers.mamba.checkpoint import (
    MambaPrefillCheckpointBuilder,
    MambaPrefillCheckpointMetadata,
)
from vllm.model_executor.layers.mamba.kda_checkpoint import (
    FLASHINFER_KDA_CHECKPOINT_ALIGNMENT,
)
from vllm.model_executor.layers.mamba.ops.ssu_dispatch import (
    get_replayssm_align_block_size,
)
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
    max_decode_query_len,
)
from vllm.v1.attention.backends.utils import (
    NULL_BLOCK_ID,
    compute_causal_conv1d_metadata,
    mamba_get_block_table_tensor,
    split_decodes_and_prefills,
)
from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec

# FlashInfer's GDN prefill emits states every N tokens, N a multiple of its
# 64-token chunk, so checkpoint offsets must be multiples of 64.
FLASHINFER_GDN_CHECKPOINT_ALIGNMENT = 64


def _has_gdn_prefill_conv() -> bool:
    return hasattr(torch.ops._C, "gdn_prefill_conv")


def _supports_mixed_full_cuda_graph(vllm_config: VllmConfig) -> bool:
    """Whether this GDN configuration can run a token-keyed FULL graph.

    The graph keeps the non-spec prefill and spec verify routines side by side
    over disjoint compact token partitions. This requires FlashInfer's
    device-indexed prefill kernel and the fused prefill convolution.
    """
    if (
        not current_platform.is_cuda()
        or vllm_config.cache_config.use_replayssm
        or envs.VLLM_BATCH_INVARIANT
        or not _has_gdn_prefill_conv()
    ):
        return False

    text_config = vllm_config.model_config.hf_text_config
    if (
        vllm_config.model_config.dtype != torch.bfloat16
        or getattr(text_config, "hidden_act", None) not in ("silu", "swish")
        or getattr(text_config, "linear_key_head_dim", None) != 128
        or getattr(text_config, "linear_value_head_dim", None) != 128
        or getattr(text_config, "linear_conv_kernel_dim", None) != 4
    ):
        return False

    if getattr(vllm_config.cache_config, "enable_prefix_caching", False):
        alignment = get_kv_cache_checkpoint_alignment(vllm_config)
        if (
            alignment is not None
            and alignment % FLASHINFER_GDN_CHECKPOINT_ALIGNMENT != 0
        ):
            return False

    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        _resolve_gdn_prefill_backend,
    )

    _, backend = _resolve_gdn_prefill_backend(vllm_config)
    return backend == "flashinfer"


def plan_flashinfer_checkpoints(
    offsets: list[int],
    query_lens: list[int],
    *,
    always_return_slots: bool = False,
) -> tuple[int, list[int], list[int], list[int] | None]:
    """Lay out internal checkpoints as FlashInfer prefill kernels emit them.

    The interval (gcd of the offsets) can emit states no row uses; `slots`
    skips writing them. Slots rule out GDN's CP route, so they are returned
    only when needed unless `always_return_slots` is set.

    Args:
        offsets: Checkpoint offset into each checkpoint row's query, 0 for
            none. The last `len(query_lens)` rows are the prefill kernel's.
        query_lens: Query length of each sequence the prefill kernel runs.
        always_return_slots: Always return `slots` even when every emitted
            state is used (required by FlashInfer's CuTe DSL KDA kernel).

    Returns:
        `(every_n_tokens, cu_starts, rows, slots)`: the interval, cumulative
        per-sequence counts of emitted states, each checkpoint row's buffer
        row, and each emitted state's buffer row (-1: skipped), or None when
        every emitted state is used and `always_return_slots` is False.

    """
    every_n_tokens = math.gcd(*offsets)
    cu_starts = [0]
    for query_len in query_lens:
        cu_starts.append(cu_starts[-1] + query_len // every_n_tokens)
    first = len(offsets) - len(query_lens)
    rows = [0] * len(offsets)
    slots = [-1] * cu_starts[-1]
    num_used = 0
    for i, offset in enumerate(offsets[first:]):
        if offset:
            slots[cu_starts[i] + offset // every_n_tokens - 1] = num_used
            rows[first + i] = num_used
            num_used += 1
    return (
        every_n_tokens,
        cu_starts,
        rows,
        slots if always_return_slots or -1 in slots else None,
    )


@dataclass(slots=True)
class GDNFlashInferCheckpointPlan:
    every_n_tokens: int
    num_checkpoints: int
    cu_starts: torch.Tensor
    # Per checkpoint row, its state's row in the buffer.
    rows: torch.Tensor
    # Per emitted state, its buffer row or -1 (skipped).
    slots: torch.Tensor | None


def build_flashinfer_kda_checkpoint_plan(
    checkpoint: MambaPrefillCheckpointMetadata,
    device: torch.device,
) -> GDNFlashInferCheckpointPlan:
    """Build the FlashInfer CuTe DSL KDA checkpoint plan for all non-spec rows.

    CuTe DSL KDA requires int64 `checkpoint_cu_starts` and non-None int32
    `checkpoint_state_indices` to use completed-boundary (`floor(seq_len / N)`)
    indexing excluding the initial state.
    """
    assert checkpoint.offsets is not None and checkpoint.query_lens is not None
    every_n_tokens, cu_starts, rows, slots = plan_flashinfer_checkpoints(
        checkpoint.offsets, checkpoint.query_lens, always_return_slots=True
    )
    assert slots is not None
    rows_and_slots = async_tensor_h2d(rows + slots, device, torch.int32)
    return GDNFlashInferCheckpointPlan(
        every_n_tokens=every_n_tokens,
        num_checkpoints=sum(1 for offset in checkpoint.offsets if offset),
        cu_starts=async_tensor_h2d(cu_starts, device, torch.int64),
        rows=rows_and_slots[: len(rows)],
        slots=rows_and_slots[len(rows) :],
    )


class GDNAttentionBackend(AttentionBackend):
    @staticmethod
    def get_name() -> str:
        return "GDN_ATTN"

    @staticmethod
    def get_builder_cls() -> type["GDNAttentionMetadataBuilder"]:
        return GDNAttentionMetadataBuilder

    @classmethod
    def is_ssm(cls) -> bool:
        return True

    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        return True


@dataclass
class GDNAttentionMetadata:
    num_prefills: int
    num_prefill_tokens: int
    num_decodes: int
    num_decode_tokens: int
    num_spec_decodes: int
    num_spec_decode_tokens: int
    num_actual_tokens: int

    # Token-keyed FULL graph metadata. Both routines are always captured and
    # consume disjoint slices of a compact token permutation.
    is_mixed_full_cudagraph: bool = False
    mixed_query_start_loc: torch.Tensor | None = None
    mixed_non_spec_query_start_loc: torch.Tensor | None = None
    mixed_spec_query_start_loc: torch.Tensor | None = None
    mixed_non_spec_state_indices: torch.Tensor | None = None
    mixed_spec_conv_state_indices: torch.Tensor | None = None
    mixed_spec_state_indices: torch.Tensor | None = None
    mixed_spec_sequence_masks: torch.Tensor | None = None
    mixed_spec_query_len: int = 0
    mixed_token_perm: torch.Tensor | None = None
    mixed_token_inv_perm: torch.Tensor | None = None
    mixed_token_spec_masks: torch.Tensor | None = None
    mixed_token_valid_masks: torch.Tensor | None = None

    checkpoint: MambaPrefillCheckpointMetadata | None = None
    flashinfer_checkpoint_plan: GDNFlashInferCheckpointPlan | None = None
    # Per checkpoint row, the 64-token chunk its checkpoint starts (-1: none),
    # for AITER's fused FlyDSL prefill.
    aiter_checkpoint_chunk_indices: torch.Tensor | None = None
    has_initial_state: torch.Tensor | None = None
    # Batch invariance: the conv metadata covers the prefills only, and decodes
    # take the decode conv kernel, as in a decode-only step.
    convolve_decodes_separately: bool = False

    spec_query_start_loc: torch.Tensor | None = None  # shape: [num_spec_decodes + 1,]
    non_spec_query_start_loc: torch.Tensor | None = (
        None  # shape: [batch - num_spec_decodes + 1,]
    )

    spec_state_indices_tensor: torch.Tensor | None = None  # shape: [batch, num_spec]
    non_spec_state_indices_tensor: torch.Tensor | None = (
        None  # shape: [batch - num_spec_decodes,]
    )
    spec_sequence_masks: torch.Tensor | None = None  # shape: [batch,]
    spec_sequence_masks_cpu: torch.Tensor | None = None  # shape: [batch,]
    spec_token_indx: torch.Tensor | None = None
    non_spec_token_indx: torch.Tensor | None = None

    num_accepted_tokens: torch.Tensor | None = None  # shape: [batch,]
    uniform_spec_sequence_length: int | None = None  # None for ragged batches
    # Mixed spec + prefill batch whose spec rows are all in front: spec tokens
    # are `[:num_spec_decode_tokens]` and non-spec tokens follow, so layers can
    # slice instead of gathering by spec_token_indx/non_spec_token_indx.
    is_spec_prefix_contiguous: bool = False

    # ReplaySSM standard decode: per-row ring cursor and flush flag. The first
    # layer of each cache group fills them on the GPU from per-slot ring
    # counters (see plan_replayssm_decode); prefix caching also reads the rows'
    # sequence lengths. None unless use_replayssm is enabled.
    write_pos_d: torch.Tensor | None = None
    is_flush_d: torch.Tensor | None = None
    replayssm_seq_lens_d: torch.Tensor | None = None
    replayssm_align_block_size: int = 0

    # Pre-computed FLA chunk metadata (avoids GPU->CPU sync in prepare_chunk_indices)
    chunk_indices: torch.Tensor | None = None
    chunk_offsets: torch.Tensor | None = None
    # Chunk-kernel inputs for prefill
    prefill_query_start_loc: torch.Tensor | None = None
    prefill_state_indices: torch.Tensor | None = None
    prefill_has_initial_state: torch.Tensor | None = None
    aiter_prefill_metadata: object | None = None

    # The following attributes are for triton implementation of causal_conv1d
    nums_dict: dict | None = None
    batch_ptr: torch.Tensor | None = None
    # Host token counts of the non-spec sequences (ROCm prefill steps only), for
    # convolution kernels that take their layout on the host.
    non_spec_query_lens_cpu: list[int] | None = None
    token_chunk_offset_ptr: torch.Tensor | None = None


class GDNAttentionMetadataBuilder(AttentionMetadataBuilder[GDNAttentionMetadata]):
    kv_cache_spec: MambaSpec
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH

    @classmethod
    def get_cudagraph_support(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec: KVCacheSpec,
    ) -> AttentionCGSupport:
        del kv_cache_spec
        if cls is GDNAttentionMetadataBuilder and _supports_mixed_full_cuda_graph(
            vllm_config
        ):
            return AttentionCGSupport.ALWAYS
        return cls._cudagraph_support

    @classmethod
    def get_varlen_cudagraph_max_query_len(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec: KVCacheSpec,
    ) -> int | None:
        del kv_cache_spec
        return max_decode_query_len(vllm_config)

    reorder_batch_threshold: int = 1

    def __init__(
        self,
        kv_cache_spec: MambaSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.num_speculative_blocks = get_mamba_num_speculative_blocks(vllm_config)
        self.checkpoint_alignment = get_kv_cache_checkpoint_alignment(vllm_config)
        self.compilation_config = vllm_config.compilation_config
        self.speculative_config = vllm_config.speculative_config
        self._adaptive_verification = bool(
            self.speculative_config
            and self.speculative_config.enable_adaptive_verification
        )
        self.checkpoint_builder = MambaPrefillCheckpointBuilder(
            vllm_config, self.checkpoint_alignment
        )
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            _resolve_gdn_prefill_backend,
        )

        self.gdn_prefill_backend: Literal[
            "triton", "flashinfer", "cutedsl", "aiter_flydsl", "sycl", "hip"
        ]
        _, self.gdn_prefill_backend = _resolve_gdn_prefill_backend(vllm_config)
        self._check_chunk_metadata_override(type(self), self.gdn_prefill_backend)
        checkpoint_alignment = self.checkpoint_alignment
        additional_config = vllm_config.additional_config
        self.plan_flashinfer_kda_checkpoints = (
            isinstance(additional_config, dict)
            and additional_config.get("kda_prefill_backend") == "flashinfer"
            and checkpoint_alignment is not None
            and checkpoint_alignment % FLASHINFER_KDA_CHECKPOINT_ALIGNMENT == 0
        )
        self.plan_flashinfer_checkpoints = (
            not self.plan_flashinfer_kda_checkpoints
            and self.gdn_prefill_backend == "flashinfer"
            and checkpoint_alignment is not None
            and checkpoint_alignment % FLASHINFER_GDN_CHECKPOINT_ALIGNMENT == 0
        )

        if self.speculative_config:
            assert self.speculative_config.num_speculative_tokens is not None
            self.num_spec: int = vllm_config.num_spec_tokens_for_verification
        else:
            self.num_spec = 0
        self.use_spec_decode: bool = self.num_spec > 0
        self._init_reorder_batch_threshold(1, self.use_spec_decode)

        self.use_full_cuda_graph: bool = (
            self.compilation_config.cudagraph_mode.has_full_cudagraphs()
        )
        # update_block_table() keeps the source group's batch-level FULL graph
        # buffers, which is safe because the runner reuses metadata at capture.
        self.supports_update_block_table = (
            device.type in ("cuda", "xpu")
            # Not isinstance: KDA's RecoverSSM/checkpoint metadata is per group.
            and type(self) is GDNAttentionMetadataBuilder
        )
        if self.supports_update_block_table:
            # Opts into MRV2's aligned-index precompute.
            self.mamba_aligned_state_indices: torch.Tensor | None = None

        self.decode_cudagraph_max_bs: int = (
            self.vllm_config.scheduler_config.max_num_seqs * (self.num_spec + 1)
        )
        if self.compilation_config.max_cudagraph_capture_size is not None:
            self.decode_cudagraph_max_bs = min(
                self.decode_cudagraph_max_bs,
                self.compilation_config.max_cudagraph_capture_size,
            )

        self.spec_state_indices_tensor: torch.Tensor = torch.empty(
            (self.decode_cudagraph_max_bs, self.num_spec + 1),
            dtype=torch.int32,
            device=device,
        )
        self.non_spec_state_indices_tensor: torch.Tensor = torch.empty(
            (self.decode_cudagraph_max_bs,),
            dtype=torch.int32,
            device=device,
        )
        self.spec_sequence_masks: torch.Tensor = torch.empty(
            (self.decode_cudagraph_max_bs,),
            dtype=torch.bool,
            device=device,
        )
        self.spec_token_indx: torch.Tensor = torch.empty(
            (self.decode_cudagraph_max_bs * (self.num_spec + 1),),
            dtype=torch.int32,
            device=device,
        )
        self.non_spec_token_indx: torch.Tensor = torch.empty(
            (self.decode_cudagraph_max_bs * (self.num_spec + 1),),
            dtype=torch.int32,
            device=device,
        )
        self.spec_query_start_loc: torch.Tensor = torch.empty(
            (self.decode_cudagraph_max_bs + 1,),
            dtype=torch.int32,
            device=device,
        )
        self.non_spec_query_start_loc: torch.Tensor = torch.empty(
            (self.decode_cudagraph_max_bs + 1,),
            dtype=torch.int32,
            device=device,
        )
        self.num_accepted_tokens: torch.Tensor = torch.empty(
            (self.decode_cudagraph_max_bs,),
            dtype=torch.int32,
            device=device,
        )

        self.supports_mixed_full_graph = _supports_mixed_full_cuda_graph(vllm_config)
        if self.supports_mixed_full_graph:
            max_reqs = self.decode_cudagraph_max_bs
            max_tokens = self.vllm_config.scheduler_config.max_num_batched_tokens
            self.full_graph_max_tokens = max_tokens
            self.full_graph_query_start_loc: torch.Tensor = torch.empty(
                (max_reqs + 1,), dtype=torch.int32, device=device
            )
            self.full_graph_non_spec_query_start_loc: torch.Tensor = torch.empty(
                (max_reqs + 1,), dtype=torch.int32, device=device
            )
            self.full_graph_spec_query_start_loc: torch.Tensor = torch.empty(
                (max_reqs + 1,), dtype=torch.int32, device=device
            )
            self.full_graph_non_spec_state_indices: torch.Tensor = torch.empty(
                (max_reqs,), dtype=torch.int32, device=device
            )
            self.full_graph_spec_conv_state_indices: torch.Tensor = torch.empty(
                (max_reqs,), dtype=torch.int32, device=device
            )
            self.full_graph_spec_state_indices: torch.Tensor = torch.empty(
                (max_reqs, self.num_spec + 1),
                dtype=torch.int32,
                device=device,
            )
            self.full_graph_num_accepted_tokens: torch.Tensor = torch.empty(
                (max_reqs,), dtype=torch.int32, device=device
            )
            self.full_graph_spec_sequence_masks: torch.Tensor = torch.empty(
                (max_reqs,), dtype=torch.bool, device=device
            )
            self.full_graph_has_initial_state: torch.Tensor = torch.empty(
                (max_reqs,), dtype=torch.bool, device=device
            )
            self.full_graph_token_perm: torch.Tensor = torch.empty(
                (max_tokens,), dtype=torch.int64, device=device
            )
            self.full_graph_token_inv_perm: torch.Tensor = torch.empty(
                (max_tokens,), dtype=torch.int64, device=device
            )
            self.full_graph_token_spec_masks: torch.Tensor = torch.empty(
                (max_tokens,), dtype=torch.bool, device=device
            )
            self.full_graph_token_valid_masks: torch.Tensor = torch.empty(
                (max_tokens,), dtype=torch.bool, device=device
            )
            self.full_graph_checkpoint_offsets: torch.Tensor | None = None
            self.full_graph_checkpoint_state_indices: torch.Tensor | None = None
            self.full_graph_checkpoint_cu_starts: torch.Tensor | None = None
            self.full_graph_checkpoint_rows: torch.Tensor | None = None
            self.full_graph_checkpoint_slots: torch.Tensor | None = None
            self.full_graph_checkpoint_emitted_capacity = 0
            self.full_graph_checkpoint_capacity = 0
            if self.plan_flashinfer_checkpoints:
                checkpoint_grid = get_mamba_prefill_checkpoint_grid(vllm_config)
                self.full_graph_checkpoint_capacity = cdiv(max_tokens, checkpoint_grid)
                emitted_capacity = max_tokens // self.checkpoint_alignment
                self.full_graph_checkpoint_emitted_capacity = emitted_capacity
                self.full_graph_checkpoint_offsets = torch.empty(
                    (max_reqs,), dtype=torch.int32, device=device
                )
                self.full_graph_checkpoint_state_indices = torch.empty(
                    (max_reqs,), dtype=torch.int32, device=device
                )
                self.full_graph_checkpoint_cu_starts = torch.empty(
                    (max_reqs + 1,), dtype=torch.int64, device=device
                )
                self.full_graph_checkpoint_rows = torch.empty(
                    (max_reqs,), dtype=torch.int32, device=device
                )
                # The trailing per-row sentinel slots let padding/no-checkpoint
                # rows scatter without boolean indexing or a shared write.
                self.full_graph_checkpoint_slots = torch.empty(
                    (emitted_capacity + max_reqs,),
                    dtype=torch.int32,
                    device=device,
                )
                self.full_graph_checkpoint_slots.fill_(-1)

        self.use_replayssm: bool = (
            vllm_config.cache_config.use_replayssm
            and not vllm_config.cache_config.use_kda_recoverssm
        )
        self.replayssm_buffer_len: int | None = (
            vllm_config.cache_config.replayssm_buffer_len
            if self.use_replayssm
            else None
        )
        if self.use_replayssm:
            # Filled on the GPU each step by plan_replayssm_decode; persistent
            # so full CUDA graphs keep reading the same addresses.
            replayssm_max_bs = max(
                self.decode_cudagraph_max_bs,
                self.vllm_config.scheduler_config.max_num_seqs,
            )
            self.decode_write_pos_d: torch.Tensor = torch.zeros(
                (replayssm_max_bs,), dtype=torch.int32, device=device
            )
            self.decode_is_flush_d: torch.Tensor = torch.zeros(
                (replayssm_max_bs,), dtype=torch.int8, device=device
            )

    @staticmethod
    def _check_chunk_metadata_override(
        builder_cls: type["GDNAttentionMetadataBuilder"], backend: str
    ) -> None:
        """Reject a subclass whose chunk metadata the AITER path would skip.

        AITER brings its own varlen prefill metadata and never calls
        `_build_chunk_metadata`, so a builder that overrides it would lose
        that override without a word. No in-tree subclass can get here --
        `_resolve_gdn_prefill_backend` only selects this backend for models
        with 128-dim GDN key and value heads, which the KDA builders are not --
        but a future one should be told rather than quietly ignored.
        """
        if backend != "aiter_flydsl":
            return
        if (
            builder_cls._build_chunk_metadata
            is GDNAttentionMetadataBuilder._build_chunk_metadata
        ):
            return
        raise RuntimeError(
            f"{builder_cls.__name__} builds its own FLA chunk metadata, which "
            "the 'aiter_flydsl' GDN prefill backend does not use. Select a "
            "different gdn_prefill_backend for this model."
        )

    def _build_chunk_metadata(
        self,
        prefill_query_start_loc: torch.Tensor,
        prefill_query_start_loc_cpu: torch.Tensor,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE

        if self.gdn_prefill_backend == "cutedsl":
            from vllm.model_executor.layers.mamba.ops.gdn_chunk_cutedsl import (
                prepare_metadata_cutedsl,
            )

            assert prefill_query_start_loc is not None
            assert prefill_query_start_loc_cpu is not None
            total_tokens = int(prefill_query_start_loc_cpu[-1].item())
            return prepare_metadata_cutedsl(
                prefill_query_start_loc,
                total_tokens,
                FLA_CHUNK_SIZE,
            )

        # Only prefill batches use FLA chunk ops.
        # Pre-compute on CPU and async-copy to GPU to avoid
        # GPU→CPU sync (.tolist()) in prepare_chunk_indices.
        from vllm.third_party.flash_linear_attention.ops.index import (
            prepare_chunk_indices,
            prepare_chunk_offsets,
        )

        assert prefill_query_start_loc_cpu is not None
        return (
            async_tensor_h2d(
                prepare_chunk_indices(prefill_query_start_loc_cpu, FLA_CHUNK_SIZE),
                device=device,
            ),
            async_tensor_h2d(
                prepare_chunk_offsets(prefill_query_start_loc_cpu, FLA_CHUNK_SIZE),
                device=device,
            ),
        )

    def _stage_mixed_full_graph_inputs(
        self,
        m: CommonAttentionMetadata,
        block_table_tensor: torch.Tensor,
        num_decode_draft_tokens_cpu: torch.Tensor | None,
        num_accepted_tokens: torch.Tensor | None,
    ) -> None:
        """Refresh the buffers embedded in token-keyed FULL graphs."""
        assert self.supports_mixed_full_graph
        num_reqs = m.num_reqs
        assert num_reqs <= self.decode_cudagraph_max_bs
        num_tokens = m.num_actual_tokens
        assert num_tokens <= self.full_graph_max_tokens

        query_start_loc = self.full_graph_query_start_loc[: num_reqs + 1]
        query_start_loc.copy_(m.query_start_loc[: num_reqs + 1], non_blocking=True)
        query_lens = query_start_loc[1:] - query_start_loc[:-1]
        row_valid = m.seq_lens[:num_reqs] > 0

        spec_mask = self.full_graph_spec_sequence_masks[:num_reqs]
        if (
            self.use_spec_decode
            and num_decode_draft_tokens_cpu is not None
            and num_decode_draft_tokens_cpu.numel() >= num_reqs
        ):
            spec_mask.copy_(
                num_decode_draft_tokens_cpu[:num_reqs] >= 0,
                non_blocking=True,
            )
            spec_mask.logical_and_(row_valid)
        else:
            spec_mask.zero_()

        non_spec_mask = row_valid & ~spec_mask
        spec_lens = torch.where(spec_mask, query_lens, 0)
        non_spec_lens = torch.where(non_spec_mask, query_lens, 0)

        non_spec_qsl = self.full_graph_non_spec_query_start_loc[: num_reqs + 1]
        non_spec_qsl[0].zero_()
        torch.cumsum(non_spec_lens, dim=0, out=non_spec_qsl[1:])
        non_spec_tokens = non_spec_qsl[-1]

        spec_qsl = self.full_graph_spec_query_start_loc[: num_reqs + 1]
        spec_qsl[0].copy_(non_spec_tokens)
        torch.cumsum(spec_lens, dim=0, out=spec_qsl[1:])
        spec_qsl[1:].add_(non_spec_tokens)

        non_spec_state_indices = self.full_graph_non_spec_state_indices[:num_reqs]
        non_spec_state_indices.copy_(
            torch.where(
                non_spec_mask,
                block_table_tensor[:num_reqs, 0],
                NULL_BLOCK_ID,
            ),
            non_blocking=True,
        )
        spec_conv_state_indices = self.full_graph_spec_conv_state_indices[:num_reqs]
        spec_conv_state_indices.copy_(
            torch.where(
                spec_mask,
                block_table_tensor[:num_reqs, 0],
                NULL_BLOCK_ID,
            ),
            non_blocking=True,
        )

        spec_state_indices = self.full_graph_spec_state_indices[:num_reqs]
        assert block_table_tensor.shape[1] >= self.num_spec + 1
        spec_state_indices.copy_(
            torch.where(
                spec_mask[:, None],
                block_table_tensor[:num_reqs, : self.num_spec + 1],
                NULL_BLOCK_ID,
            ),
            non_blocking=True,
        )

        accepted = self.full_graph_num_accepted_tokens[:num_reqs]
        if num_accepted_tokens is not None:
            accepted.copy_(num_accepted_tokens[:num_reqs], non_blocking=True)
        else:
            accepted.fill_(1)
        accepted.copy_(
            torch.where(spec_mask, accepted, 1),
            non_blocking=True,
        )

        has_initial_state = self.full_graph_has_initial_state[:num_reqs]
        has_initial_state.copy_(
            m.compute_num_computed_tokens()[:num_reqs] > 0, non_blocking=True
        )
        has_initial_state.logical_and_(row_valid)

        token_pos = torch.arange(
            num_tokens, dtype=torch.int64, device=query_lens.device
        )
        true_tokens = query_start_loc[-1]
        req_ids = torch.searchsorted(query_start_loc[1:], token_pos, right=True)
        req_ids.clamp_(max=num_reqs - 1)
        token_in_queries = token_pos < true_tokens
        token_valid = token_in_queries & row_valid[req_ids]
        token_spec = token_valid & spec_mask[req_ids]
        token_group = torch.where(
            token_spec,
            1,
            torch.where(token_valid, 0, 2),
        )
        perm = torch.argsort(token_group, stable=True)
        inv_perm = torch.argsort(perm)
        self.full_graph_token_perm[:num_tokens].copy_(perm)
        self.full_graph_token_inv_perm[:num_tokens].copy_(inv_perm)
        self.full_graph_token_spec_masks[:num_tokens].copy_(token_spec[perm])
        self.full_graph_token_valid_masks[:num_tokens].copy_(token_valid[perm])

        if not self.plan_flashinfer_checkpoints:
            return
        assert self.full_graph_checkpoint_offsets is not None
        assert self.full_graph_checkpoint_state_indices is not None
        assert self.full_graph_checkpoint_cu_starts is not None
        assert self.full_graph_checkpoint_slots is not None

        offsets = [0] * num_reqs
        checkpoint_states = [NULL_BLOCK_ID] * num_reqs
        spec_mask_cpu = (
            num_decode_draft_tokens_cpu[:num_reqs] >= 0
            if self.use_spec_decode and num_decode_draft_tokens_cpu is not None
            else torch.zeros(num_reqs, dtype=torch.bool)
        )
        row_valid_cpu = (
            m.seq_lens_cpu_upper_bound[:num_reqs] > 0
            if m.seq_lens_cpu_upper_bound is not None
            else torch.ones(num_reqs, dtype=torch.bool)
        )
        for row, (offset, state_index) in (m.mamba_prefill_checkpoints or {}).items():
            if (
                row < num_reqs
                and offset > 0
                and bool(row_valid_cpu[row])
                and not bool(spec_mask_cpu[row])
            ):
                offsets[row] = offset
                checkpoint_states[row] = state_index
        offset_buf = self.full_graph_checkpoint_offsets[:num_reqs]
        state_buf = self.full_graph_checkpoint_state_indices[:num_reqs]
        offset_buf.copy_(
            torch.tensor(offsets, dtype=torch.int32, device=offset_buf.device),
            non_blocking=True,
        )
        state_buf.copy_(
            torch.tensor(checkpoint_states, dtype=torch.int32, device=state_buf.device),
            non_blocking=True,
        )

        alignment = self.checkpoint_alignment
        cu_starts = self.full_graph_checkpoint_cu_starts[: num_reqs + 1]
        cu_starts[0].zero_()
        torch.cumsum(
            (non_spec_lens // alignment).to(torch.int64),
            dim=0,
            out=cu_starts[1:],
        )

        slots = self.full_graph_checkpoint_slots
        slots.fill_(-1)
        has_checkpoint = offset_buf > 0
        used_idx = torch.cumsum(has_checkpoint.to(torch.int32), dim=0) - 1
        rows = self.full_graph_checkpoint_rows[:num_reqs]
        rows.copy_(torch.where(has_checkpoint, used_idx, 0))
        valid_slots = cu_starts[:-1] + offset_buf.to(torch.int64) // alignment - 1
        sentinel_slots = self.full_graph_checkpoint_emitted_capacity + torch.arange(
            num_reqs, dtype=torch.int64, device=slots.device
        )
        scatter_slots = torch.where(has_checkpoint, valid_slots, sentinel_slots)
        slots.scatter_(
            0,
            scatter_slots,
            torch.where(has_checkpoint, used_idx, -1).to(torch.int32),
        )

    def _build_mixed_full_graph_metadata(
        self,
        m: CommonAttentionMetadata,
        block_table_tensor: torch.Tensor,
        num_decode_draft_tokens_cpu: torch.Tensor | None,
        num_accepted_tokens: torch.Tensor | None,
    ) -> GDNAttentionMetadata:
        """Capture both routines over a dynamically partitioned compact batch."""
        self._stage_mixed_full_graph_inputs(
            m,
            block_table_tensor,
            num_decode_draft_tokens_cpu,
            num_accepted_tokens,
        )
        num_reqs = m.num_reqs
        query_start_loc = self.full_graph_query_start_loc[: num_reqs + 1]
        non_spec_qsl = self.full_graph_non_spec_query_start_loc[: num_reqs + 1]
        spec_qsl = self.full_graph_spec_query_start_loc[: num_reqs + 1]
        non_spec_state_indices = self.full_graph_non_spec_state_indices[:num_reqs]
        spec_conv_state_indices = self.full_graph_spec_conv_state_indices[:num_reqs]
        spec_state_indices = self.full_graph_spec_state_indices[:num_reqs]
        has_initial_state = self.full_graph_has_initial_state[:num_reqs]
        num_accepted = self.full_graph_num_accepted_tokens[:num_reqs]
        spec_mask = self.full_graph_spec_sequence_masks[:num_reqs]
        num_tokens = m.num_actual_tokens

        checkpoint: MambaPrefillCheckpointMetadata | None = None
        plan: GDNFlashInferCheckpointPlan | None = None
        if self.plan_flashinfer_checkpoints:
            assert self.full_graph_checkpoint_offsets is not None
            assert self.full_graph_checkpoint_state_indices is not None
            assert self.full_graph_checkpoint_cu_starts is not None
            assert self.full_graph_checkpoint_rows is not None
            assert self.full_graph_checkpoint_slots is not None
            checkpoint = MambaPrefillCheckpointMetadata(
                self.full_graph_checkpoint_offsets[:num_reqs],
                self.full_graph_checkpoint_state_indices[:num_reqs],
            )
            plan = GDNFlashInferCheckpointPlan(
                every_n_tokens=self.checkpoint_alignment,
                num_checkpoints=self.full_graph_checkpoint_capacity,
                cu_starts=self.full_graph_checkpoint_cu_starts[: num_reqs + 1],
                rows=self.full_graph_checkpoint_rows[:num_reqs],
                slots=self.full_graph_checkpoint_slots,
            )

        return GDNAttentionMetadata(
            num_prefills=num_reqs,
            num_prefill_tokens=m.num_actual_tokens,
            num_decodes=0,
            num_decode_tokens=0,
            num_spec_decodes=0,
            num_spec_decode_tokens=0,
            num_actual_tokens=num_tokens,
            is_mixed_full_cudagraph=True,
            mixed_query_start_loc=query_start_loc,
            mixed_non_spec_query_start_loc=non_spec_qsl,
            mixed_spec_query_start_loc=spec_qsl,
            mixed_non_spec_state_indices=non_spec_state_indices,
            mixed_spec_conv_state_indices=spec_conv_state_indices,
            mixed_spec_state_indices=spec_state_indices,
            mixed_spec_sequence_masks=spec_mask,
            mixed_spec_query_len=self.num_spec + 1,
            mixed_token_perm=self.full_graph_token_perm[:num_tokens],
            mixed_token_inv_perm=self.full_graph_token_inv_perm[:num_tokens],
            mixed_token_spec_masks=self.full_graph_token_spec_masks[:num_tokens],
            mixed_token_valid_masks=self.full_graph_token_valid_masks[:num_tokens],
            checkpoint=checkpoint,
            flashinfer_checkpoint_plan=plan,
            has_initial_state=has_initial_state,
            non_spec_query_start_loc=non_spec_qsl,
            non_spec_state_indices_tensor=non_spec_state_indices,
            spec_query_start_loc=spec_qsl,
            spec_state_indices_tensor=spec_state_indices,
            num_accepted_tokens=num_accepted,
            spec_sequence_masks=spec_mask,
            prefill_query_start_loc=non_spec_qsl,
            prefill_state_indices=non_spec_state_indices,
            prefill_has_initial_state=has_initial_state,
        )

    def build(  # type: ignore[override]
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        num_accepted_tokens: torch.Tensor | None = None,
        num_decode_draft_tokens_cpu: torch.Tensor | None = None,
        fast_build: bool = False,
    ) -> GDNAttentionMetadata:
        m = common_attn_metadata

        query_start_loc = m.query_start_loc
        query_start_loc_cpu = m.query_start_loc_cpu
        nums_dict, batch_ptr, token_chunk_offset_ptr = None, None, None
        non_spec_query_lens_host: list[int] | None = None
        aligned_state_indices = getattr(self, "mamba_aligned_state_indices", None)
        if aligned_state_indices is not None:
            block_table_tensor = aligned_state_indices[: m.num_reqs]
        else:
            block_table_tensor = mamba_get_block_table_tensor(
                m.block_table_tensor,
                m.seq_lens,
                self.kv_cache_spec,
                self.vllm_config.cache_config.enable_prefix_caching,
                self.num_speculative_blocks,
            )

        if self.supports_mixed_full_graph and m.is_mixed_full_cudagraph:
            return self._build_mixed_full_graph_metadata(
                m,
                block_table_tensor,
                num_decode_draft_tokens_cpu,
                num_accepted_tokens,
            )

        uniform_spec_sequence_length = None
        is_spec_prefix_contiguous = False
        spec_sequence_masks_cpu: torch.Tensor | None = None
        if not self.use_spec_decode or num_decode_draft_tokens_cpu is None:
            spec_sequence_masks = None
            num_spec_decodes = 0
        else:
            spec_sequence_masks_cpu = num_decode_draft_tokens_cpu >= 0
            num_spec_decodes = spec_sequence_masks_cpu.sum().item()
            # A batch whose rows all drafted nothing still has to run the
            # speculative path: that is the only path that applies each row's
            # accepted-token offset to the recurrent state.
            if num_spec_decodes == 0:
                num_spec_decodes = 0
                spec_sequence_masks = None
                spec_sequence_masks_cpu = None
            else:
                spec_sequence_masks = async_tensor_h2d(
                    spec_sequence_masks_cpu, device=query_start_loc.device
                )

        if spec_sequence_masks is None:
            # V2 already excludes prefills from full decode graphs via
            # has_prefill. Classify first chunks as prefills to mask recycled
            # state; resumed one-token chunks can still use the decode kernels.
            assert m.seq_lens_cpu_upper_bound is not None
            query_lens_cpu = query_start_loc_cpu.diff()
            no_prior_state = (query_lens_cpu > 0) & (
                m.seq_lens_cpu_upper_bound <= query_lens_cpu
            )
            # Capture batches also have seq_len == query_len, but are not
            # prefills.
            if m.is_prefilling is not None:
                no_prior_state &= m.is_prefilling
            else:
                no_prior_state = torch.zeros_like(no_prior_state)
            num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
                split_decodes_and_prefills(
                    m.replace(is_prefilling=no_prior_state),
                    decode_threshold=1,
                    treat_short_extends_as_decodes=False,
                )
            )
            # Exclude trailing padding from both prefill counts.
            if num_prefills:
                num_prefills -= int((query_lens_cpu[num_decodes:] == 0).sum())
                num_prefill_tokens = (
                    int(query_start_loc_cpu[num_decodes + num_prefills])
                    - num_decode_tokens
                )
            num_spec_decode_tokens = 0
            spec_token_indx = None
            non_spec_token_indx = None
            spec_state_indices_tensor = None
            non_spec_state_indices_tensor = block_table_tensor[:, 0]
            spec_query_start_loc = None
            non_spec_query_start_loc = query_start_loc
            non_spec_query_start_loc_cpu = query_start_loc_cpu
            num_accepted_tokens = None
        else:
            assert spec_sequence_masks_cpu is not None
            non_spec_sequence_masks_cpu = ~spec_sequence_masks_cpu
            query_lens_cpu = query_start_loc_cpu[1:] - query_start_loc_cpu[:-1]
            spec_query_lens_cpu = query_lens_cpu[spec_sequence_masks_cpu]
            if spec_query_lens_cpu.numel() > 0 and not self._adaptive_verification:
                first_spec_sequence_length = int(spec_query_lens_cpu[0])
                if first_spec_sequence_length > 0 and bool(
                    torch.all(spec_query_lens_cpu == first_spec_sequence_length)
                ):
                    uniform_spec_sequence_length = first_spec_sequence_length

            # Use CPU tensors to avoid CPU-GPU sync
            non_spec_query_lens_cpu = query_lens_cpu[non_spec_sequence_masks_cpu]
            num_decodes = (non_spec_query_lens_cpu == 1).sum().item()
            # Exclude zero-length padded sequences from prefill count.
            num_zero_len = (non_spec_query_lens_cpu == 0).sum().item()
            num_prefills = non_spec_query_lens_cpu.size(0) - num_decodes - num_zero_len
            num_decode_tokens = num_decodes
            num_prefill_tokens = (
                non_spec_query_lens_cpu.sum().item() - num_decode_tokens
            )
            num_spec_decode_tokens = (
                query_lens_cpu.sum().item() - num_prefill_tokens - num_decode_tokens
            )

            # num_decodes and num_spec_decodes are mutually exclusive.
            # Reclassify non-spec decodes as prefills when spec decodes
            # exist — the prefill kernel handles 1-token sequences with
            # initial state correctly, producing identical results.
            if num_decodes > 0 and num_spec_decodes > 0:
                num_prefills += num_decodes
                num_prefill_tokens += num_decode_tokens
                num_decodes = 0
                num_decode_tokens = 0

            if num_prefills == 0 and num_decodes == 0:
                spec_token_size = min(
                    num_spec_decodes * (self.num_spec + 1),
                    query_start_loc_cpu[-1].item(),
                )
                spec_token_indx = torch.arange(
                    spec_token_size,
                    dtype=torch.int32,
                    device=query_start_loc.device,
                )
                non_spec_token_indx = torch.empty(
                    0, dtype=torch.int32, device=query_start_loc.device
                )
                # Padded sequences trail the spec decodes, so slice them off
                # rather than gather with the host mask (an H2D copy + a kernel).
                spec_state_indices_tensor = block_table_tensor[
                    :num_spec_decodes, : self.num_spec + 1
                ]
                non_spec_state_indices_tensor = None
                # Padded sequences are always at the back, so the first
                # num_spec_decodes + 1 entries of query_start_loc already
                # contain the correct cumulative token counts.
                spec_query_start_loc = query_start_loc[: num_spec_decodes + 1]
                non_spec_query_start_loc = None
                non_spec_query_start_loc_cpu = None
            elif bool(spec_sequence_masks_cpu[:num_spec_decodes].all()):
                # Spec rows lead the batch: slice instead of repeat_interleave/argsort.
                # Keep token index views populated for other GDNAttentionMetadata
                # consumers (KDA, Kimi, CPU/XPU) that still gather by index.
                is_spec_prefix_contiguous = True
                token_indx = torch.arange(
                    int(query_start_loc_cpu[-1]),
                    dtype=torch.int64,
                    device=query_start_loc.device,
                )
                spec_token_indx = token_indx[:num_spec_decode_tokens]
                non_spec_token_indx = token_indx[num_spec_decode_tokens:]
                # Contiguous like the masked gather: the CUDA MTP kernel
                # requires it.
                spec_state_indices_tensor = block_table_tensor[
                    :num_spec_decodes, : self.num_spec + 1
                ].contiguous()
                non_spec_state_indices_tensor = block_table_tensor[num_spec_decodes:, 0]
                spec_query_start_loc = query_start_loc[: num_spec_decodes + 1]
                non_spec_query_start_loc = (
                    query_start_loc[num_spec_decodes:] - num_spec_decode_tokens
                )
                non_spec_query_start_loc_cpu = (
                    query_start_loc_cpu[num_spec_decodes:] - num_spec_decode_tokens
                )
            else:
                query_lens = query_start_loc[1:] - query_start_loc[:-1]
                spec_token_masks = torch.repeat_interleave(
                    spec_sequence_masks,
                    query_lens,
                    output_size=query_start_loc_cpu[-1].item(),
                )
                index = torch.argsort(spec_token_masks, stable=True)
                num_non_spec_tokens = num_prefill_tokens + num_decode_tokens
                non_spec_token_indx = index[:num_non_spec_tokens]
                spec_token_indx = index[num_non_spec_tokens:]

                spec_state_indices_tensor = block_table_tensor[
                    spec_sequence_masks_cpu, : self.num_spec + 1
                ]
                non_spec_state_indices_tensor = block_table_tensor[
                    non_spec_sequence_masks_cpu, 0
                ]

                spec_query_start_loc = torch.zeros(
                    num_spec_decodes + 1,
                    dtype=torch.int32,
                    device=query_start_loc.device,
                )
                torch.cumsum(
                    query_lens[spec_sequence_masks_cpu],
                    dim=0,
                    out=spec_query_start_loc[1:],
                )
                non_spec_query_start_loc = torch.zeros(
                    query_lens.size(0) - num_spec_decodes + 1,
                    dtype=torch.int32,
                    device=query_start_loc.device,
                )
                torch.cumsum(
                    query_lens[non_spec_sequence_masks_cpu],
                    dim=0,
                    out=non_spec_query_start_loc[1:],
                )
                non_spec_query_start_loc_cpu = torch.zeros(
                    query_lens_cpu.size(0) - num_spec_decodes + 1,
                    dtype=torch.int32,
                )
                torch.cumsum(
                    query_lens_cpu[non_spec_sequence_masks_cpu],
                    dim=0,
                    out=non_spec_query_start_loc_cpu[1:],
                )

            assert num_accepted_tokens is not None
            if (num_prefills == 0 and num_decodes == 0) or is_spec_prefix_contiguous:
                num_accepted_tokens = num_accepted_tokens[:num_spec_decodes]
            else:
                num_accepted_tokens = num_accepted_tokens[spec_sequence_masks_cpu]

        chunk_indices: torch.Tensor | None = None
        chunk_offsets: torch.Tensor | None = None
        prefill_query_start_loc: torch.Tensor | None = None
        prefill_state_indices: torch.Tensor | None = None
        prefill_has_initial_state: torch.Tensor | None = None
        aiter_prefill_metadata: object | None = None
        if num_prefills > 0:
            # In a mixed non-spec batch, decodes are peeled off to the recurrent
            # kernel (decode-first front slice), so build chunk metadata from the
            # rebased prefill-only cu_seqlens; otherwise use the full non-spec one.
            # _forward_core keys off the same condition, so they agree.
            if spec_sequence_masks is None and num_decodes > 0:
                assert non_spec_query_start_loc is not None
                assert non_spec_query_start_loc_cpu is not None
                assert non_spec_state_indices_tensor is not None
                prefill_query_start_loc = (
                    non_spec_query_start_loc[num_decodes:] - num_decode_tokens
                )
                prefill_query_start_loc_cpu = (
                    non_spec_query_start_loc_cpu[num_decodes:] - num_decode_tokens
                )
                prefill_state_indices = non_spec_state_indices_tensor[num_decodes:]
            else:
                prefill_query_start_loc = non_spec_query_start_loc
                prefill_query_start_loc_cpu = non_spec_query_start_loc_cpu
                prefill_state_indices = non_spec_state_indices_tensor

            if self.gdn_prefill_backend == "aiter_flydsl":
                # AITER carries its own reusable varlen metadata and has no use
                # for FLA's chunk indices, so it replaces them rather than
                # extending what _build_chunk_metadata returns.
                assert prefill_query_start_loc_cpu is not None
                aiter_prefill_metadata = (
                    rocm_aiter_ops.build_gdn_flydsl_prefill_metadata(
                        torch.diff(prefill_query_start_loc_cpu).tolist(),
                        cu_seqlens=prefill_query_start_loc,
                    )
                )
            elif self.gdn_prefill_backend != "flashinfer":
                # FlashInfer's chunk kernel consumes cu_seqlens directly and
                # never reads chunk_indices/chunk_offsets, so skip the FLA
                # metadata (CPU compute + H2D copies) entirely.
                chunk_indices, chunk_offsets = self._build_chunk_metadata(
                    prefill_query_start_loc,
                    prefill_query_start_loc_cpu,
                    query_start_loc.device,
                )

        convolve_decodes_separately = (
            envs.VLLM_BATCH_INVARIANT
            and spec_sequence_masks is None
            and num_prefills > 0
            and num_decodes > 0
        )
        if num_prefills > 0:
            context_lens_tensor = m.compute_num_computed_tokens()
            has_initial_state = context_lens_tensor > 0
            if is_spec_prefix_contiguous:
                has_initial_state = has_initial_state[num_spec_decodes:]
            elif spec_sequence_masks_cpu is not None:
                has_initial_state = has_initial_state[~spec_sequence_masks_cpu]
            assert non_spec_query_start_loc_cpu is not None
            nums_dict, batch_ptr, token_chunk_offset_ptr = (
                compute_causal_conv1d_metadata(
                    prefill_query_start_loc_cpu
                    if convolve_decodes_separately
                    else non_spec_query_start_loc_cpu,
                    device=query_start_loc.device,
                )
            )
            if current_platform.is_rocm():  # AITER FlyDSL prefill convolution
                non_spec_query_lens_host = torch.diff(
                    non_spec_query_start_loc_cpu
                ).tolist()
            if spec_sequence_masks is None and num_decodes > 0:
                prefill_has_initial_state = has_initial_state[num_decodes:]
            else:
                prefill_has_initial_state = has_initial_state
        else:
            has_initial_state = None

        checkpoint: MambaPrefillCheckpointMetadata | None = None
        aiter_checkpoint_chunk_indices: torch.Tensor | None = None
        if num_prefills > 0:
            if is_spec_prefix_contiguous:
                request_rows = list(range(num_spec_decodes, m.num_reqs))
            elif spec_sequence_masks_cpu is not None:
                request_rows = (~spec_sequence_masks_cpu).nonzero().flatten().tolist()
            else:
                request_rows = list(range(m.num_reqs))
            checkpoint = self.checkpoint_builder.build(m, request_rows)
            if checkpoint is not None and self.gdn_prefill_backend == "aiter_flydsl":
                # The fused FlyDSL prefill stores checkpoints at chunk starts;
                # the staged FlyDSL kernels cannot, so without the fused
                # kernel this step runs the Triton/FLA prefill, which needs
                # FLA's chunk metadata.
                chunk_indices, chunk_offsets = self._build_chunk_metadata(
                    prefill_query_start_loc,
                    prefill_query_start_loc_cpu,
                    query_start_loc.device,
                )
                from vllm.third_party.flash_linear_attention.ops.utils import (
                    FLA_CHUNK_SIZE,
                )

                assert checkpoint.offsets is not None
                aiter_checkpoint_chunk_indices = async_tensor_h2d(
                    [offset // FLA_CHUNK_SIZE or -1 for offset in checkpoint.offsets],
                    query_start_loc.device,
                    torch.int32,
                )

        flashinfer_checkpoint_plan: GDNFlashInferCheckpointPlan | None = None
        if checkpoint is not None and self.plan_flashinfer_kda_checkpoints:
            flashinfer_checkpoint_plan = build_flashinfer_kda_checkpoint_plan(
                checkpoint, query_start_loc.device
            )
        elif checkpoint is not None and self.plan_flashinfer_checkpoints:
            assert checkpoint.offsets is not None
            assert checkpoint.query_lens is not None
            # The prefill kernel runs the trailing checkpoint rows.
            num_prefill_rows = prefill_query_start_loc_cpu.shape[0] - 1
            every_n_tokens, cu_starts, rows, slots = plan_flashinfer_checkpoints(
                checkpoint.offsets, checkpoint.query_lens[-num_prefill_rows:]
            )
            plan = async_tensor_h2d(
                cu_starts + rows + (slots or []), query_start_loc.device, torch.int64
            )
            slots_start = len(cu_starts) + len(rows)
            flashinfer_checkpoint_plan = GDNFlashInferCheckpointPlan(
                every_n_tokens=every_n_tokens,
                num_checkpoints=sum(1 for offset in checkpoint.offsets if offset),
                cu_starts=plan[: len(cu_starts)],
                rows=plan[len(cu_starts) : slots_start],
                slots=None if slots is None else plan[slots_start:],
            )

        # Function code counted on either presency non-spec decode or spec decode,
        # but not both.
        assert not (num_decodes > 0 and num_spec_decodes > 0), (
            f"num_decodes: {num_decodes}, num_spec_decodes: {num_spec_decodes}"
        )

        write_pos_d = None
        is_flush_d = None
        replayssm_seq_lens_d = None
        replayssm_align_block_size = 0
        if self.use_replayssm and spec_sequence_masks is None and num_decodes > 0:
            # All rows: a padded full-CUDA-graph batch plans its NULL_BLOCK_ID
            # rows as no-ops.
            write_pos_d = self.decode_write_pos_d[: m.num_reqs]
            is_flush_d = self.decode_is_flush_d[: m.num_reqs]
            cache_config = self.vllm_config.cache_config
            if cache_config.enable_prefix_caching:
                replayssm_seq_lens_d = m.seq_lens[: m.num_reqs]
                replayssm_align_block_size = get_replayssm_align_block_size(
                    cache_config, self.kv_cache_spec.block_size
                )

        # Prepare per-request tensors for cudagraph. m.num_actual_tokens is
        # token-padded for FULL graph replay, but the GDN state/query/accepted
        # metadata below is indexed by request.
        batch_size = m.num_reqs

        if self._stage_spec_decode(
            num_prefills, num_decodes, num_spec_decodes, num_spec_decode_tokens
        ):
            assert spec_sequence_masks is not None
            self.spec_state_indices_tensor[:num_spec_decodes].copy_(
                spec_state_indices_tensor, non_blocking=True
            )
            spec_state_indices_tensor = self.spec_state_indices_tensor[:batch_size]
            spec_state_indices_tensor[num_spec_decodes:].fill_(NULL_BLOCK_ID)

            self.spec_sequence_masks[:num_spec_decodes].copy_(
                spec_sequence_masks[:num_spec_decodes], non_blocking=True
            )
            spec_sequence_masks = self.spec_sequence_masks[:batch_size]
            spec_sequence_masks[num_spec_decodes:].fill_(False)

            assert non_spec_token_indx is not None and spec_token_indx is not None
            self.non_spec_token_indx[: non_spec_token_indx.size(0)].copy_(
                non_spec_token_indx, non_blocking=True
            )
            non_spec_token_indx = self.non_spec_token_indx[
                : non_spec_token_indx.size(0)
            ]

            self.spec_token_indx[: spec_token_indx.size(0)].copy_(
                spec_token_indx, non_blocking=True
            )
            spec_token_indx = self.spec_token_indx[: spec_token_indx.size(0)]

            self.spec_query_start_loc[: num_spec_decodes + 1].copy_(
                spec_query_start_loc, non_blocking=True
            )
            spec_num_query_tokens = spec_query_start_loc[-1]  # type: ignore[index]
            spec_query_start_loc = self.spec_query_start_loc[: batch_size + 1]
            spec_query_start_loc[num_spec_decodes + 1 :].fill_(spec_num_query_tokens)

            self.num_accepted_tokens[:num_spec_decodes].copy_(
                num_accepted_tokens, non_blocking=True
            )
            num_accepted_tokens = self.num_accepted_tokens[:batch_size]
            num_accepted_tokens[num_spec_decodes:].fill_(1)

        if self._stage_decode(num_prefills, num_decodes, num_spec_decodes):
            self.non_spec_state_indices_tensor[:num_decodes].copy_(
                non_spec_state_indices_tensor, non_blocking=True
            )
            non_spec_state_indices_tensor = self.non_spec_state_indices_tensor[
                :batch_size
            ]
            non_spec_state_indices_tensor[num_decodes:].fill_(NULL_BLOCK_ID)

            self.non_spec_query_start_loc[: num_decodes + 1].copy_(
                non_spec_query_start_loc, non_blocking=True
            )
            non_spec_num_query_tokens = non_spec_query_start_loc[-1]  # type: ignore[index]
            non_spec_query_start_loc = self.non_spec_query_start_loc[: batch_size + 1]
            non_spec_query_start_loc[num_decodes + 1 :].fill_(non_spec_num_query_tokens)

        attn_metadata = GDNAttentionMetadata(
            num_prefills=num_prefills,
            num_prefill_tokens=num_prefill_tokens,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            num_spec_decodes=num_spec_decodes,
            num_spec_decode_tokens=num_spec_decode_tokens,
            num_actual_tokens=m.num_actual_tokens,
            checkpoint=checkpoint,
            flashinfer_checkpoint_plan=flashinfer_checkpoint_plan,
            aiter_checkpoint_chunk_indices=aiter_checkpoint_chunk_indices,
            has_initial_state=has_initial_state,
            convolve_decodes_separately=convolve_decodes_separately,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
            prefill_query_start_loc=prefill_query_start_loc,
            prefill_state_indices=prefill_state_indices,
            prefill_has_initial_state=prefill_has_initial_state,
            aiter_prefill_metadata=aiter_prefill_metadata,
            spec_query_start_loc=spec_query_start_loc,
            non_spec_query_start_loc=non_spec_query_start_loc,
            spec_state_indices_tensor=spec_state_indices_tensor,
            non_spec_state_indices_tensor=non_spec_state_indices_tensor,
            spec_sequence_masks=spec_sequence_masks,
            spec_sequence_masks_cpu=spec_sequence_masks_cpu,
            spec_token_indx=spec_token_indx,
            non_spec_token_indx=non_spec_token_indx,
            num_accepted_tokens=num_accepted_tokens,
            uniform_spec_sequence_length=uniform_spec_sequence_length,
            is_spec_prefix_contiguous=is_spec_prefix_contiguous,
            write_pos_d=write_pos_d,
            is_flush_d=is_flush_d,
            replayssm_seq_lens_d=replayssm_seq_lens_d,
            replayssm_align_block_size=replayssm_align_block_size,
            nums_dict=nums_dict,
            non_spec_query_lens_cpu=non_spec_query_lens_host,
            batch_ptr=batch_ptr,
            token_chunk_offset_ptr=token_chunk_offset_ptr,
        )
        return attn_metadata

    def _stage_spec_decode(
        self,
        num_prefills: int,
        num_decodes: int,
        num_spec_decodes: int,
        num_spec_decode_tokens: int,
    ) -> bool:
        """Whether spec-decode metadata goes into the FULL cudagraph buffers."""
        return (
            self.use_full_cuda_graph
            and num_prefills == 0
            and num_decodes == 0
            and num_spec_decodes <= self.decode_cudagraph_max_bs
            and num_spec_decode_tokens <= self.decode_cudagraph_max_bs
        )

    def _stage_decode(
        self, num_prefills: int, num_decodes: int, num_spec_decodes: int
    ) -> bool:
        """Whether decode metadata goes into the FULL cudagraph buffers."""
        return (
            self.use_full_cuda_graph
            and num_prefills == 0
            and num_spec_decodes == 0
            and num_decodes <= self.decode_cudagraph_max_bs
        )

    def update_block_table(
        self,
        metadata: GDNAttentionMetadata,
        blk_table: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> GDNAttentionMetadata:
        """Re-gather this group's state indices. The other fields are
        batch-level and stay shared with `metadata`."""
        m = metadata
        assert m.checkpoint is None
        if self.vllm_config.cache_config.enable_prefix_caching:
            assert self.mamba_aligned_state_indices is not None
            blk_table = self.mamba_aligned_state_indices
        masks = m.spec_sequence_masks_cpu
        spec_indices = non_spec_indices = prefill_indices = None
        if masks is None:
            non_spec_indices = blk_table[:, 0]
            if m.num_prefills > 0:
                prefill_indices = non_spec_indices[m.num_decodes :]
        elif m.num_prefills == 0:
            # Same as build(): padded sequences trail the spec decodes.
            spec_indices = blk_table[: m.num_spec_decodes, : self.num_spec + 1]
        elif m.is_spec_prefix_contiguous:
            spec_indices = blk_table[
                : m.num_spec_decodes, : self.num_spec + 1
            ].contiguous()
            non_spec_indices = prefill_indices = blk_table[m.num_spec_decodes :, 0]
        else:
            spec_indices = blk_table[masks, : self.num_spec + 1]
            non_spec_indices = prefill_indices = blk_table[~masks, 0]

        if self._stage_spec_decode(
            m.num_prefills, m.num_decodes, m.num_spec_decodes, m.num_spec_decode_tokens
        ):
            assert m.spec_state_indices_tensor is not None
            batch_size = m.spec_state_indices_tensor.shape[0]
            self.spec_state_indices_tensor[: m.num_spec_decodes].copy_(
                spec_indices, non_blocking=True
            )
            spec_indices = self.spec_state_indices_tensor[:batch_size]
            spec_indices[m.num_spec_decodes :].fill_(NULL_BLOCK_ID)

        if self._stage_decode(m.num_prefills, m.num_decodes, m.num_spec_decodes):
            assert m.non_spec_state_indices_tensor is not None
            batch_size = m.non_spec_state_indices_tensor.shape[0]
            self.non_spec_state_indices_tensor[: m.num_decodes].copy_(
                non_spec_indices, non_blocking=True
            )
            non_spec_indices = self.non_spec_state_indices_tensor[:batch_size]
            non_spec_indices[m.num_decodes :].fill_(NULL_BLOCK_ID)

        return replace(
            m,
            spec_state_indices_tensor=spec_indices,
            non_spec_state_indices_tensor=non_spec_indices,
            prefill_state_indices=prefill_indices,
        )

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ):
        """This method builds the metadata for full cudagraph capture."""
        m = common_attn_metadata

        if self.supports_mixed_full_graph and m.is_mixed_full_cudagraph:
            aligned_state_indices = getattr(self, "mamba_aligned_state_indices", None)
            block_table_tensor = (
                aligned_state_indices[: m.num_reqs]
                if aligned_state_indices is not None
                else mamba_get_block_table_tensor(
                    m.block_table_tensor,
                    m.seq_lens,
                    self.kv_cache_spec,
                    self.vllm_config.cache_config.enable_prefix_caching,
                    self.num_speculative_blocks,
                )
            )
            return self._build_mixed_full_graph_metadata(
                m,
                block_table_tensor,
                None,
                None,
            )

        assert (
            m.num_reqs <= self.decode_cudagraph_max_bs
            and m.num_actual_tokens <= self.decode_cudagraph_max_bs
        ), (
            f"GDN only supports decode-only full CUDAGraph capture. "
            f"Make sure batch size ({m.num_reqs}) <= "
            f"cudagraph capture sizes ({self.decode_cudagraph_max_bs}), "
            f"and number of tokens ({m.num_actual_tokens}) <= "
            f"cudagraph capture sizes ({self.decode_cudagraph_max_bs})."
        )

        num_accepted_tokens = torch.diff(m.query_start_loc)
        num_decode_draft_tokens_cpu = torch.diff(m.query_start_loc_cpu).sub_(1)
        assert num_decode_draft_tokens_cpu.shape == num_accepted_tokens.shape

        return self.build(0, m, num_accepted_tokens, num_decode_draft_tokens_cpu)
