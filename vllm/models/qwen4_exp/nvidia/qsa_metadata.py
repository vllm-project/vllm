# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Attention metadata for the NVIDIA QSA owner."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import ClassVar, cast

import torch

from vllm.config import VllmConfig
from vllm.platforms import current_platform
from vllm.triton_utils import HAS_TRITON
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
    is_mixed_full_cudagraph: bool = False


class Qwen4ExpQSANvidiaMetadataBuilder(
    AttentionMetadataBuilder[Qwen4ExpQSANvidiaMetadata]
):
    """Order decodes first; prefill rows run FlashInfer where supported."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    supports_update_block_table = True
    supports_draft_decode_metadata_update = True

    @classmethod
    def get_cudagraph_support(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec: AttentionSpec,
    ) -> AttentionCGSupport:
        if (
            current_platform.is_cuda()
            and HAS_TRITON
            and not kv_cache_spec.kv_quant_mode.is_nvfp4
        ):
            return AttentionCGSupport.ALWAYS
        return super().get_cudagraph_support(vllm_config, kv_cache_spec)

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
        if cm.is_mixed_full_cudagraph:
            query_lens_cpu = cm.query_start_loc_cpu[1:] - cm.query_start_loc_cpu[:-1]
            num_decodes = num_decode_tokens = 0
            num_prefills = int((query_lens_cpu > 0).sum())
            num_prefill_tokens = int(cm.query_start_loc_cpu[-1])
        else:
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
            seq_lens=cm.seq_lens[: cm.num_reqs],
            is_mixed_full_cudagraph=cm.is_mixed_full_cudagraph,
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
        if (
            not self.use_flashinfer
            or fast_build
            or num_prefills == 0
            or cm.is_mixed_full_cudagraph
        ):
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

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> Qwen4ExpQSANvidiaMetadata:
        if common_attn_metadata.is_mixed_full_cudagraph:
            return self.build(0, common_attn_metadata, fast_build=True)
        return super().build_for_cudagraph_capture(common_attn_metadata)

    def update_block_table(
        self,
        metadata: Qwen4ExpQSANvidiaMetadata,
        blk_table: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> Qwen4ExpQSANvidiaMetadata:
        return replace(metadata, block_table=blk_table, slot_mapping=slot_mapping)

    def update_draft_decode_metadata(self, metadata: Qwen4ExpQSANvidiaMetadata) -> None:
        """Decode batch bounds stay fixed and addresses reference runner buffers."""
