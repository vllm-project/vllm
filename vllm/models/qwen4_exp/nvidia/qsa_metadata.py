# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention metadata for the NVIDIA QSA owner."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import ClassVar, cast

import torch

from vllm.config import VllmConfig
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.backend import (
    AttentionCGSupport,
    AttentionMetadata,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.kv_cache_interface import AttentionSpec
from vllm.v1.worker.workspace import current_workspace_manager

from .ops.qsa_flashinfer import (
    GROUP_SIZE,
    get_workspace_size,
    is_flashinfer_qsa_supported,
)
from .ops.qsa_nvfp4 import (
    QSAPrimTSMetadata,
    build_qsa_nvfp4_primts_metadata,
    qsa_nvfp4_max_workspace_size,
)
from .qsa_indexer import QSAPrefillThresholds, auto_qsa_prefill_min_rows


@dataclass(frozen=True)
class QSAPagedRows:
    """The query rows of one QSA attention call and where their output goes.

    `block_indices` holds each row's selected compressed block IDs (-1
    padded, valid entries first), `positions` its query position, and
    `token_to_req` its block-table row.
    """

    query: torch.Tensor
    block_indices: torch.Tensor
    positions: torch.Tensor
    token_to_req: torch.Tensor
    output: torch.Tensor
    output_gate: torch.Tensor

    def __getitem__(self, rows: slice) -> QSAPagedRows:
        return QSAPagedRows(
            self.query[rows],
            self.block_indices[rows],
            self.positions[rows],
            self.token_to_req[rows],
            self.output[rows],
            self.output_gate[rows],
        )


@dataclass
class Qwen4ExpQSAFlashInferPrefillMetadata:
    """FlashInfer inputs for the prefill rows."""

    # [num_prefills]
    seq_lens: torch.Tensor
    # Offsets of the routes over the prefill rows.
    qo_indptr: torch.Tensor
    block_size: int
    max_seq_len_kv: int
    # The largest step's, so the caching allocator reuses one block.
    workspace_size: int


@dataclass
class Qwen4ExpQSANvidiaMetadata(AttentionMetadata):
    num_actual_tokens: int
    max_query_len: int
    block_table: torch.Tensor
    slot_mapping: torch.Tensor
    # Decode requests lead the batch.
    num_decodes: int
    num_decode_tokens: int
    flashinfer_prefill: Qwen4ExpQSAFlashInferPrefillMetadata | None
    nvfp4_primts: QSAPrimTSMetadata | None = None
    seq_lens: torch.Tensor | None = None
    max_seq_len: int = 0
    auto_shard_prefill: bool = False


def can_auto_shard_prefill(
    cm: CommonAttentionMetadata,
    num_decodes: int,
    num_prefills: int,
    min_rows: QSAPrefillThresholds,
) -> bool:
    """Estimate when the prefill work can amortize both TP exchanges."""
    if not num_prefills or cm.max_seq_len < min_rows.min_context:
        return False
    floor = min_rows.short_context
    num_reqs = num_decodes + num_prefills
    if num_reqs == 1:
        if cm.max_seq_len >= 65536:
            return cm.num_actual_tokens >= min_rows.long_context
        # A cached prefix reduces the number of low-work initial rows.
        if cm.max_seq_len - cm.num_actual_tokens >= 1536:
            return cm.num_actual_tokens >= min_rows.regular
        return cm.num_actual_tokens >= floor

    lengths = cm.seq_lens_cpu_upper_bound
    if lengths is None or lengths.device.type != "cpu" or len(lengths) < num_reqs:
        return False
    starts = cm.query_start_loc_cpu[: num_reqs + 1].tolist()
    # Variable verification widths can give the two kernels different splits.
    if num_decodes > 1:
        width = starts[1] - starts[0]
        if any(starts[i + 1] - starts[i] != width for i in range(1, num_decodes)):
            return False
    total = starts[num_reqs] - starts[num_decodes]
    if total < min_rows.regular:
        return False
    # A long decode must not lower the cost threshold for an arriving prefill.
    contexts = lengths[num_decodes:num_reqs].tolist()
    if num_decodes:
        if num_prefills > 1:
            if total < 6144:
                return False
        else:
            context = contexts[0]
            if context - total < 2048:
                minimum = floor + (512 if num_decodes > 7 else 256)
            elif context >= 65536 and num_decodes <= 7:
                minimum = min_rows.long_during_decode
            else:
                minimum = min(floor, min_rows.long_during_decode + 384)
            return total >= minimum

    shortest = min(contexts)
    if shortest >= 8192:
        return shortest >= 65536 or 2 * total >= floor + min_rows.regular
    if total < floor:
        return False
    if shortest >= 2048:
        return True
    # Every row pays for the exchange, including those with almost no keys.
    useful = saturated = extended = work = 0
    for i, length in enumerate(contexts, num_decodes):
        if length < min_rows.min_context:
            continue
        rows = starts[i + 1] - starts[i]
        useful += rows
        if length >= 2048:
            saturated += rows
            if length >= 4096:
                extended += rows
        else:
            work += rows * length

    if total > 3 * useful + extended:
        if num_decodes or extended < 3072 or total > 5 * extended:
            return False
        warm = sum(
            starts[i + 1] - starts[i]
            for i, length in enumerate(contexts, num_decodes)
            if length >= 65536
        )
        if warm < 3072 or total > 5 * warm:
            return False
    if total > useful:
        # Short rows pay for both exchanges, with little scoring work to save.
        required = floor + 512 if total > 2 * useful else 0
        if min_rows.mixed_floor and not num_decodes:
            required = max(required, min_rows.mixed_floor)
        if useful < required and max(contexts) < required:
            return False
    work += saturated * 2048
    # A long prefix can offset the exchange for a mixed batch. Leave
    # headroom above the 2,048-row crossover for short-context groups.
    return (
        extended >= 2304
        or saturated >= max(2304, min_rows.long_context - 256)
        or (useful >= floor + 384 and work >= floor * 1280)
        or (5 * useful >= 6 * floor and work >= min(floor, 3072) * 1024)
    )


class Qwen4ExpQSANvidiaMetadataBuilder(
    AttentionMetadataBuilder[Qwen4ExpQSANvidiaMetadata]
):
    """Order decodes first; prefill rows run FlashInfer where supported."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    supports_update_block_table = True
    supports_draft_decode_metadata_update = True

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)
        text_config = vllm_config.model_config.hf_text_config
        self.block_size = text_config.indexer_compress_ratio
        self.block_topk = block_topk = text_config.indexer_budget // self.block_size
        num_heads = vllm_config.model_config.get_num_attention_heads(
            vllm_config.parallel_config
        )
        self.auto_prefill_min_rows = (
            auto_qsa_prefill_min_rows(vllm_config, text_config)
            if kv_cache_spec.dtype == torch.bfloat16
            else None
        )
        self.is_nvfp4 = kv_cache_spec.kv_quant_mode.is_nvfp4
        self.use_flashinfer = not self.is_nvfp4 and is_flashinfer_qsa_supported(
            kv_cache_spec.dtype,
            self.block_size,
            block_topk,
            kv_cache_spec.head_size,
            num_heads,
            kv_cache_spec.num_kv_heads,
        )
        if not self.use_flashinfer and not self.is_nvfp4:
            return
        page_size = kv_cache_spec.block_size
        self.max_seq_len_kv = (
            cdiv(vllm_config.model_config.max_model_len, page_size) * page_size
        )
        scheduler_config = vllm_config.scheduler_config
        self.num_heads = num_heads
        self.max_decode_query_len = 1 + vllm_config.num_speculative_tokens
        if self.is_nvfp4:
            if not current_platform.is_device_capability_family(100):
                return
            # Eager plans are bounded separately from CUDA Graph-owned plans.
            num_layers = len(self.layer_names)
            self.eager_plan_limit = 2 * num_layers
            self.prefill_plan_limit = 4 * num_layers
            max_bytes = qsa_nvfp4_max_workspace_size(
                scheduler_config.max_num_batched_tokens,
                scheduler_config.max_num_seqs,
                self.max_decode_query_len,
                vllm_config.compilation_config.cudagraph_capture_sizes or [],
                num_heads,
                kv_cache_spec.num_kv_heads,
                kv_cache_spec.head_size,
                page_size,
                self.max_seq_len_kv,
                block_topk,
                self.block_size,
                device,
            )
            self._primts_ws_bytes = max_bytes
            current_workspace_manager().get_persistent(
                "qsa_nvfp4_primts_workspace",
                (max_bytes,),
                torch.uint8,
                zero_init=True,
            )
            return
        self.workspace_size = get_workspace_size(
            scheduler_config.max_num_batched_tokens,
            scheduler_config.max_num_seqs,
            num_heads,
            kv_cache_spec.num_kv_heads,
            kv_cache_spec.head_size,
            page_size,
            self.max_seq_len_kv,
            self.block_size,
            block_topk,
            kv_cache_spec.dtype,
            device,
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> Qwen4ExpQSANvidiaMetadata:
        cm = common_attn_metadata
        # Exact under adaptive verification, which trims drafts only on device.
        num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
            split_decodes_and_prefills(
                cm, decode_threshold=self.reorder_batch_threshold or 1
            )
        )
        metadata = Qwen4ExpQSANvidiaMetadata(
            num_actual_tokens=cm.num_actual_tokens,
            max_query_len=cm.max_query_len,
            block_table=cm.block_table_tensor,
            slot_mapping=cm.slot_mapping,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            flashinfer_prefill=None,
            auto_shard_prefill=(
                self.auto_prefill_min_rows is not None
                and num_prefill_tokens >= self.auto_prefill_min_rows.long_context
                and can_auto_shard_prefill(
                    cm, num_decodes, num_prefills, self.auto_prefill_min_rows
                )
            ),
            seq_lens=cm.seq_lens[: cm.num_reqs],
            max_seq_len=cm.max_seq_len,
        )
        if self.is_nvfp4 and cm.num_actual_tokens:
            spec = cast(AttentionSpec, self.kv_cache_spec)
            is_prefill = cm.max_query_len > self.max_decode_query_len
            # SM100 runs PrimTS; SM80-90 use FlashInfer's default paged kernel
            # and SM11x-12x the Triton split-K kernel.
            if not current_platform.is_device_capability_family(100):
                return metadata
            metadata.nvfp4_primts = build_qsa_nvfp4_primts_metadata(
                cm.query_start_loc_cpu[: cm.num_reqs + 1].tolist(),
                self.num_heads,
                spec.num_kv_heads,
                spec.head_size,
                spec.block_size,
                min(
                    cm.block_table_tensor.shape[1] * spec.block_size,
                    self.max_seq_len_kv,
                ),
                self.block_topk,
                self.block_size,
                self.device,
                is_prefill,
                self.eager_plan_limit,
                self.prefill_plan_limit,
                num_tokens=cm.num_actual_tokens,
                cache_group=tuple(self.layer_names),
                workspace_buffer=current_workspace_manager().get_persistent(
                    "qsa_nvfp4_primts_workspace",
                    (self._primts_ws_bytes,),
                    torch.uint8,
                    zero_init=True,
                ),
            )
            return metadata
        if not self.use_flashinfer or fast_build or num_prefills == 0:
            return metadata
        query_start_loc = cm.query_start_loc_cpu[num_decodes : cm.num_reqs + 1]
        from flashinfer.attention.prims_ts import make_q_token_kv_block_sparse_qo_indptr

        qo_indptr = make_q_token_kv_block_sparse_qo_indptr(
            query_start_loc - num_decode_tokens,
            num_prefill_tokens,
            group_size=GROUP_SIZE,
            device="cpu",
        )
        # A fresh pinned tensor per step: async scheduling builds the next step
        # while this copy may still be in flight.
        qo_indptr = qo_indptr.pin_memory().to(self.device, non_blocking=True)
        return replace(
            metadata,
            flashinfer_prefill=Qwen4ExpQSAFlashInferPrefillMetadata(
                seq_lens=cm.seq_lens[num_decodes : cm.num_reqs],
                qo_indptr=qo_indptr,
                block_size=self.block_size,
                max_seq_len_kv=self.max_seq_len_kv,
                workspace_size=self.workspace_size,
            ),
        )

    def update_block_table(
        self,
        metadata: Qwen4ExpQSANvidiaMetadata,
        blk_table: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> Qwen4ExpQSANvidiaMetadata:
        return replace(metadata, block_table=blk_table, slot_mapping=slot_mapping)

    def update_draft_decode_metadata(self, metadata: Qwen4ExpQSANvidiaMetadata) -> None:
        """Decode batch bounds stay fixed and addresses reference runner buffers."""
