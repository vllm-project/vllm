# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVIDIA QSA owner."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import ClassVar, cast

import torch
from torch import nn
from transformers import Qwen4ExpTextConfig

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import (
    CacheConfig,
    ModelConfig,
    VllmConfig,
    get_current_vllm_config_or_none,
)
from vllm.config.cache import CacheDType
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention.attention import (
    set_default_quant_scales,
)
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from vllm.model_executor.layers.mamba.abstract import (
    get_mamba_prefill_checkpoint_alignment,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import MRotaryEmbedding, get_rope
from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
from vllm.model_executor.models.qwen3_vl import mrope_positions_factor
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    WeightsMapper,
)
from vllm.platforms import current_platform
from vllm.triton_utils import triton
from vllm.utils.math_utils import cdiv
from vllm.utils.torch_utils import (
    get_dtype_size,
    kv_cache_dtype_str_to_dtype,
    nvfp4_kv_cache_full_dim,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImplBase,
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayerConfig,
    SparseCacheRole,
    get_kv_quant_mode,
)
from vllm.v1.worker.workspace import current_workspace_manager

from ..common.qsa_indexer import QSAIndexerMetadata, qsa_kv_cache_dtype
from . import model
from .ops.qsa_flashinfer import (
    GROUP_SIZE,
    _zero_partial_tail_kernel,
    get_workspace_size,
    is_flashinfer_qsa_supported,
    qsa_sparse_paged_prefill,
)
from .ops.qsa_indexer import _TOPK_WORKSPACE_BYTES
from .ops.qsa_nvfp4 import (
    QSAPrimTSMetadata,
    build_qsa_nvfp4_primts_metadata,
    qsa_nvfp4_max_workspace_size,
    qsa_nvfp4_paged_attention,
    qsa_nvfp4_primts_attention,
    qsa_nvfp4_uses_flashinfer_writer,
    qsa_store_nvfp4_cache,
    qsa_store_nvfp4_cache_flashinfer,
)
from .ops.qsa_nvfp4_triton import qsa_nvfp4_triton
from .qsa_hisparse import (
    Qwen4ExpQSAHiSparseMetadata,
    Qwen4ExpQSAHiSparseMetadataBuilder,
    build_qsa_hisparse_index_group,
    run_hisparse_qsa_attention,
)
from .qsa_indexer import QSA_INDEXER_KV_DTYPES, QSAIndexer

# Main KV cache dtypes stored as packed NVFP4 rows. They share one cache layout
# and reader, and differ only in the block scale choice on write.
QSA_NVFP4_KV_CACHE_DTYPES = ("nvfp4", "nvfp4_4over6")


class Qwen4ExpQSAQKVIndexerLinear(MergedColumnParallelLinear):
    """Pack sharded Q/gate, K, V and replicated indexer Q/K in one GEMM."""

    def __init__(
        self,
        qkv_proj: QKVParallelLinear,
        index_size: int,
        quant_config: QuantizationConfig | None,
    ) -> None:
        self.num_kv_head_replicas = qkv_proj.num_kv_head_replicas
        super().__init__(
            input_size=qkv_proj.input_size,
            output_sizes=[*qkv_proj.output_sizes, index_size * qkv_proj.tp_size],
            bias=False,
            params_dtype=qkv_proj.params_dtype,
            quant_config=quant_config,
            prefix=qkv_proj.prefix,
        )

    def _load_shard(
        self,
        loader: Callable[..., None],
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: int | tuple[int, ...] | None,
    ) -> None:
        tp_rank = self.tp_rank
        param_tp_rank = getattr(param, "tp_rank", None)
        if loaded_shard_id == 3:
            shard_rank = 0
        elif loaded_shard_id in (1, 2):
            shard_rank = tp_rank // self.num_kv_head_replicas
        else:
            shard_rank = tp_rank
        self.tp_rank = shard_rank
        if param_tp_rank is not None:
            param.tp_rank = shard_rank
        try:
            loader(param, loaded_weight, loaded_shard_id)
        finally:
            self.tp_rank = tp_rank
            if param_tp_rank is not None:
                param.tp_rank = param_tp_rank

    def weight_loader(self, param, loaded_weight, loaded_shard_id=None) -> None:
        self._load_shard(super().weight_loader, param, loaded_weight, loaded_shard_id)

    def weight_loader_v2(self, param, loaded_weight, loaded_shard_id=None) -> None:
        self._load_shard(
            super().weight_loader_v2, param, loaded_weight, loaded_shard_id
        )

    def load_weights(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[str]:
        def remap_shards():
            for name, weight in weights:
                shard_id = getattr(weight, "shard_id", None)
                if isinstance(shard_id, str):
                    weight = weight.detach()
                    weight.shard_id = {"q": 0, "k": 1, "v": 2}[shard_id]
                yield name, weight

        return super().load_weights(remap_shards())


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
        block_topk = text_config.indexer_budget // self.block_size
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
        self.block_topk = block_topk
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
            seq_lens=cm.seq_lens[: cm.num_reqs],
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


class Qwen4ExpQSABackend(AttentionBackend):
    """Full-attention backend used by the merged QSA owner."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    # fp8/fp8_e4m3: e4m3 bytes in a uint8 cache, written by reshape_and_cache
    # with the layer's per-tensor scales and dequantized on load inside the QSA
    # Triton kernel.
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "nvfp4",
        "nvfp4_4over6",
    ]

    # The owner writes K/V before calling the sparse attention implementation.
    forward_includes_kv_cache_update: bool = False

    @staticmethod
    def get_name() -> str:
        return "QWEN4_EXP_QSA_TRITON"

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        # QSA consumes manager pages directly and does not use FA4 paged attention.
        return [MultipleOf(16)]

    @staticmethod
    def get_impl_cls() -> type[Qwen4ExpQSAImpl]:
        return Qwen4ExpQSAImpl

    @staticmethod
    def get_builder_cls() -> type[AttentionMetadataBuilder]:
        return Qwen4ExpQSANvidiaMetadataBuilder

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_kv_connector(cls) -> bool:
        return False

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        """NVFP4 packs each head's K and V into one cell of packed fp4 data
        plus fp8 block scales."""
        if spec.state_content_bytes is not None or not spec.kv_quant_mode.is_nvfp4:
            return spec
        cell = nvfp4_kv_cache_full_dim(spec.head_size) * get_dtype_size(spec.dtype)
        return replace(spec, state_content_bytes=2 * cell)


class Qwen4ExpQSAHiSparseBackend(Qwen4ExpQSABackend):
    @staticmethod
    def get_builder_cls() -> type[Qwen4ExpQSAHiSparseMetadataBuilder]:
        return Qwen4ExpQSAHiSparseMetadataBuilder


class Qwen4ExpQSAImpl(
    AttentionImplBase[Qwen4ExpQSANvidiaMetadata | Qwen4ExpQSAHiSparseMetadata]
):
    """Run paged sparse GQA with the QSA Triton kernel, or FlashInfer for
    prefill rows on Blackwell."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        kv_cache_dtype: str,
        index_group: HiSparseMLAIndexGroup | None = None,
    ) -> None:
        if self.dcp_world_size != 1:
            raise NotImplementedError(
                "Qwen4Exp QSA does not support decode context parallelism"
            )
        if kv_cache_dtype not in (
            "auto",
            "bfloat16",
            "fp8",
            "fp8_e4m3",
            *QSA_NVFP4_KV_CACHE_DTYPES,
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA requires a BF16, FP8-e4m3 or NVFP4 main KV cache"
            )
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.is_nvfp4 = kv_cache_dtype in QSA_NVFP4_KV_CACHE_DTYPES
        self.flashinfer_writer = self.is_nvfp4 and qsa_nvfp4_uses_flashinfer_writer()
        # 4over6 changes only the scale choice on write, which the FlashInfer
        # writer implements. The Triton writer always uses `amax / 6`.
        self.nvfp4_4over6 = kv_cache_dtype == "nvfp4_4over6"
        if self.nvfp4_4over6 and not self.flashinfer_writer:
            raise NotImplementedError(
                "QSA nvfp4_4over6 requires SM80-SM90, where FlashInfer writes "
                "the NVFP4 cache"
            )
        if self.is_nvfp4:
            if head_size != 256:
                raise NotImplementedError("QSA NVFP4 requires head_dim=256")
            cap = current_platform.get_device_capability()
            if cap is None or cap < (8, 0) or cap.major > 12:
                raise NotImplementedError(f"QSA NVFP4 is not supported on {cap}")
        self.cache_head_size = (
            nvfp4_kv_cache_full_dim(head_size) if self.is_nvfp4 else head_size
        )
        self.index_group = index_group
        if self.is_nvfp4 and index_group is not None:
            raise NotImplementedError("QSA NVFP4 does not support HiSparse")

    def kv_view(self, rows: torch.Tensor) -> torch.Tensor:
        """View `[blocks, block_size, row_width]` rows as this impl's KV cache."""
        return rows.unflatten(-1, (self.num_kv_heads, 2 * self.head_size)).transpose(
            1, 2
        )

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """Scatter K/V using the same layout and scales as the fused writer."""
        cache_head_size = self.cache_head_size
        key_cache, value_cache = kv_cache.transpose(1, 2).split(cache_head_size, dim=-1)
        if self.flashinfer_writer:
            qsa_store_nvfp4_cache_flashinfer(
                key_cache,
                value_cache,
                slot_mapping,
                key,
                value,
                layer._nvfp4_unit_scale,
                self.nvfp4_4over6,
            )
            return
        if self.is_nvfp4:
            qsa_store_nvfp4_cache(key_cache, slot_mapping, key)
            qsa_store_nvfp4_cache(value_cache, slot_mapping, value)
            return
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

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: Qwen4ExpQSANvidiaMetadata | Qwen4ExpQSAHiSparseMetadata,
        output: torch.Tensor,
        *,
        token_to_req: torch.Tensor,
        use_prefill_config: bool,
        output_gate: torch.Tensor,
        block_indices: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Run sparse attention over the owner's indexer-selected K/V rows."""
        num_tokens = attn_metadata.num_actual_tokens
        # No zero fill: the kernel writes every actual row (empty selections
        # included), and padding rows only feed row-wise ops, never sampled
        # outputs — same contract as the other attention backends.
        if num_tokens == 0:
            return output

        block_indices = block_indices[:num_tokens]
        positions = positions[:num_tokens]
        query = query[:num_tokens]
        token_to_req = token_to_req[:num_tokens]
        out = output[:num_tokens]
        output_gate = output_gate[:num_tokens]
        if self.is_nvfp4:
            nvidia_metadata = cast(Qwen4ExpQSANvidiaMetadata, attn_metadata)
            key_cache, value_cache = kv_cache.transpose(1, 2).split(
                self.cache_head_size, dim=-1
            )
            if current_platform.has_device_capability(110):
                qsa_nvfp4_triton(
                    query,
                    key_cache,
                    value_cache,
                    block_indices,
                    attn_metadata.block_table,
                    token_to_req,
                    positions,
                    layer.indexer.compress_ratio,
                    out,
                    output_gate,
                )
                return output
            primts_meta = nvidia_metadata.nvfp4_primts
            if primts_meta is not None:
                assert nvidia_metadata.seq_lens is not None
                # Clear K/V together using the written extent, not an MTP
                # reused position.
                _zero_partial_tail_kernel[(nvidia_metadata.seq_lens.numel(),)](
                    kv_cache,
                    attn_metadata.block_table,
                    nvidia_metadata.seq_lens,
                    kv_cache.stride(0),
                    kv_cache.stride(1),
                    kv_cache.stride(2),
                    attn_metadata.block_table.stride(0),
                    PAGE_SIZE=kv_cache.shape[2],
                    NUM_KV_HEADS=kv_cache.shape[1],
                    ROW=kv_cache.shape[-1],
                    ROW_BLOCK=triton.next_power_of_2(kv_cache.shape[-1]),
                    KV_BLOCK=layer.indexer.compress_ratio,
                    launch_pdl=current_platform.is_arch_support_pdl(),
                )
                qsa_nvfp4_primts_attention(
                    query,
                    key_cache,
                    value_cache,
                    block_indices,
                    attn_metadata.block_table,
                    token_to_req,
                    positions,
                    primts_meta,
                    layer.indexer.compress_ratio,
                    use_prefill_config,
                    out,
                    output_gate,
                    force_single_query=layer.indexer.skip_topk,
                )
                return output
            qsa_nvfp4_paged_attention(
                query,
                key_cache,
                value_cache,
                block_indices,
                attn_metadata.block_table,
                token_to_req,
                positions,
                layer.indexer.compress_ratio,
                use_prefill_config,
                out,
                output_gate,
            )
            return output
        if self.index_group is None:
            nvidia_metadata = cast(Qwen4ExpQSANvidiaMetadata, attn_metadata)
            num_decode_tokens = nvidia_metadata.num_decode_tokens
            self.attend(
                layer,
                query[:num_decode_tokens],
                kv_cache,
                block_indices[:num_decode_tokens],
                nvidia_metadata.block_table,
                token_to_req[:num_decode_tokens],
                False,
                out[:num_decode_tokens],
                output_gate[:num_decode_tokens],
                positions=positions[:num_decode_tokens],
            )
            if num_decode_tokens == num_tokens:
                return output
            prefill_rows = slice(num_decode_tokens, num_tokens)
            flashinfer_prefill = nvidia_metadata.flashinfer_prefill
            if flashinfer_prefill is None:
                self.attend(
                    layer,
                    query[prefill_rows],
                    kv_cache,
                    block_indices[prefill_rows],
                    nvidia_metadata.block_table,
                    token_to_req[prefill_rows],
                    True,
                    out[prefill_rows],
                    output_gate[prefill_rows],
                    positions=positions[prefill_rows],
                )
            else:
                k_scale = v_scale = 1.0
                if self.kv_cache_dtype in ("fp8", "fp8_e4m3"):
                    k_scale = cast(float, layer._k_scale_float)
                    v_scale = cast(float, layer._v_scale_float)
                qsa_sparse_paged_prefill(
                    query[prefill_rows],
                    kv_cache,
                    nvidia_metadata.block_table,
                    nvidia_metadata.num_decodes,
                    flashinfer_prefill.seq_lens,
                    block_indices[prefill_rows],
                    token_to_req[prefill_rows],
                    positions[prefill_rows],
                    flashinfer_prefill.qo_indptr,
                    flashinfer_prefill.block_size,
                    flashinfer_prefill.max_seq_len_kv,
                    flashinfer_prefill.workspace_size,
                    self.scale,
                    output_gate[prefill_rows],
                    out[prefill_rows],
                    k_scale=k_scale,
                    v_scale=v_scale,
                )
            return output

        run_hisparse_qsa_attention(
            self,
            self.index_group,
            layer,
            query,
            block_indices,
            positions,
            cast(Qwen4ExpQSAHiSparseMetadata, attn_metadata),
            token_to_req,
            use_prefill_config,
            out,
            output_gate,
            self.kv_view,
        )
        return output

    def attend(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        selected_indices: torch.Tensor,
        block_table: torch.Tensor,
        token_to_req: torch.Tensor,
        use_prefill_config: bool,
        output: torch.Tensor,
        output_gate: torch.Tensor,
        positions: torch.Tensor | None = None,
        valid_counts: torch.Tensor | None = None,
    ) -> None:
        if query.shape[0] == 0:
            return
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        k_scale = v_scale = None
        if self.kv_cache_dtype in ("fp8", "fp8_e4m3"):
            # The cache is allocated as uint8; on sm_89+ reinterpret the e4m3
            # bytes (same itemsize, so shape and strides are preserved). Below
            # sm_89 the kernel byte-decodes the raw uint8 storage instead.
            if current_platform.has_device_capability(89):
                key_cache = key_cache.view(torch.float8_e4m3fn)
                value_cache = value_cache.view(torch.float8_e4m3fn)
            # Host-side per-tensor dequant scales (Python floats), as used by
            # other host-scale backends; folded into the kernel's scales.
            k_scale = layer._k_scale_float
            v_scale = layer._v_scale_float
        if query.dtype != layer.q_dtype or key_cache.dtype not in (
            torch.bfloat16,
            torch.float8_e4m3fn,
            torch.uint8,
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA requires BF16 Q and K/V, or FP8-e4m3 Q and K/V"
            )

        from .ops.qsa import qsa_sparse_paged_attention

        qsa_sparse_paged_attention(
            query,
            key_cache,
            value_cache,
            selected_indices,
            block_table,
            token_to_req,
            use_prefill_config,
            output,
            k_scale=k_scale,
            v_scale=v_scale,
            output_gate=output_gate,
            positions=positions,
            compress_ratio=layer.indexer.compress_ratio if valid_counts is None else 0,
            valid_counts=valid_counts,
        )


class Qwen4ExpQSAAttention(Qwen3NextAttention, AttentionLayerBase):
    """Merged Qwen full-attention owner with a QSA indexer branch."""

    supports_dcp = False

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: Qwen4ExpTextConfig,
        layer_id: int,
        topk_indices_buffer: torch.Tensor,
        quant_config: QuantizationConfig | None = None,
        reduce_results: bool = True,
        prefix: str = "",
    ) -> None:
        nn.Module.__init__(self)
        cache_config = vllm_config.cache_config
        model_config = vllm_config.model_config
        if cache_config is None:
            raise ValueError("Qwen4Exp QSA requires a paged KV cache")
        if model_config.dtype != torch.bfloat16:
            raise NotImplementedError("Qwen4Exp QSA currently requires BF16")
        if cache_config.cache_dtype not in (
            "auto",
            "bfloat16",
            "fp8",
            "fp8_e4m3",
            *QSA_NVFP4_KV_CACHE_DTYPES,
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA requires a BF16, FP8-e4m3 or NVFP4 main KV cache"
            )
        if getattr(quant_config, "kv_cache_scheme", None) is not None:
            raise NotImplementedError("Qwen4Exp QSA does not support KV quantization")
        parallel_config = vllm_config.parallel_config
        if (
            parallel_config.prefill_context_parallel_size > 1
            or parallel_config.decode_context_parallel_size > 1
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA does not support context parallelism"
            )
        if not getattr(config, "is_causal", True):
            raise NotImplementedError("Qwen4Exp QSA requires causal decoder attention")

        self.config = config
        self.hidden_size = int(config.hidden_size)
        tp_size = get_tensor_model_parallel_world_size()
        self.total_num_heads = int(config.num_attention_heads)
        if self.total_num_heads % tp_size:
            raise ValueError("QSA attention heads must be divisible by TP size")
        self.num_heads = self.total_num_heads // tp_size
        # Decode/verify batches have at most 1 + num_spec query tokens per
        # request; use_prefill_config (max_query_len > this) steers the
        # config table. Shorter batches take the decode profile — harmless,
        # the difference is tile-shape tuning, not correctness.
        self._max_decode_query_len = 1 + vllm_config.num_speculative_tokens
        self.total_num_kv_heads = int(config.num_key_value_heads)
        if self.total_num_kv_heads >= tp_size:
            if self.total_num_kv_heads % tp_size:
                raise ValueError("QSA KV heads must be divisible by TP size")
        elif tp_size % self.total_num_kv_heads:
            raise ValueError("TP size must be divisible by replicated QSA KV heads")
        self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)
        self.head_dim = int(config.head_dim or self.hidden_size // self.total_num_heads)
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim**-0.5
        # Qwen4Exp full-attention checkpoints always pack a sigmoid output
        # gate next to Q, even when an inherited config default says otherwise.
        self.attn_output_gate = True

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads * (1 + self.attn_output_gate),
            self.total_num_kv_heads,
            bias=False,
            quant_config=model.without_modelopt_fp4(quant_config),
            prefix=f"{prefix}.qkv_proj",
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            self.hidden_size,
            bias=False,
            reduce_results=reduce_results,
            quant_config=quant_config,
            prefix=f"{prefix}.o_proj",
        )
        self.rotary_emb = get_rope(
            head_size=self.head_dim,
            max_position=config.max_position_embeddings,
            rope_parameters=config.rope_parameters,
            mrope_positions_factor=mrope_positions_factor(vllm_config),
        )
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        mrope_section = getattr(self.rotary_emb, "mrope_section", None)
        supports_mrope = bool(
            type(self.rotary_emb) is MRotaryEmbedding
            and mrope_section
            and len(mrope_section) == 3
            and sum(mrope_section) == self.rotary_emb.rotary_dim // 2
            and getattr(self.rotary_emb, "mrope_interleaved", False)
        )
        supports_dtype = getattr(self.rotary_emb, "dtype", None) in (
            torch.float16,
            torch.bfloat16,
        )
        self.use_fused_qk_norm_rope_gate = (
            self.attn_output_gate
            and getattr(self.rotary_emb, "is_neox_style", False)
            and current_platform.is_cuda()
            and supports_dtype
            and (not mrope_section or supports_mrope)
        )

        self.layer_name = f"{prefix}.attn"
        self.attn_type = AttentionType.DECODER
        self.kv_cache_dtype = qsa_kv_cache_dtype(cache_config, prefix)
        self.kv_cache_torch_dtype = kv_cache_dtype_str_to_dtype(
            self.kv_cache_dtype, model_config
        )
        # uint8 storage must hold e4m3 or nvfp4 bytes (not, e.g., fp8_e5m2).
        if self.kv_cache_torch_dtype not in (torch.bfloat16, torch.uint8) or (
            self.kv_cache_torch_dtype == torch.uint8
            and self.kv_cache_dtype
            not in ("fp8", "fp8_e4m3", *QSA_NVFP4_KV_CACHE_DTYPES)
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA requires BF16, FP8-e4m3, or NVFP4 (uint8) cache storage"
            )
        self.kv_sharing_target_layer_name = None
        self.kv_cache = torch.tensor([])
        set_default_quant_scales(self, register_buffer=True)
        if self.kv_cache_dtype in QSA_NVFP4_KV_CACHE_DTYPES:
            # The FlashInfer cache write and read both use unit global scales.
            # The write gets its own buffer: `_k_scale`/`_v_scale` are loadable
            # from a checkpoint's serialized cache scales (see
            # `_remap_qsa_cache_scale_name`), and the reader ignores them.
            self.register_buffer(
                "_nvfp4_unit_scale",
                torch.ones((), dtype=torch.float32),
                persistent=False,
            )

        index_group = build_qsa_hisparse_index_group(
            vllm_config,
            config.indexer_budget // config.indexer_compress_ratio,
            config.indexer_compress_ratio,
            row_width=self.num_kv_heads * 2 * self.head_dim,
            kv_cache_dtype=self.kv_cache_dtype,
            device=topk_indices_buffer.device,
        )
        self.index_group = index_group
        self.hisparse_cache = index_group.cache(0) if index_group else None
        self.attn_backend = (
            Qwen4ExpQSAHiSparseBackend if index_group else Qwen4ExpQSABackend
        )
        self.impl: Qwen4ExpQSAImpl = Qwen4ExpQSAImpl(  # type: ignore[assignment]
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
            self.kv_cache_dtype,
            index_group=index_group,
        )
        self.indexer = QSAIndexer(
            vllm_config=vllm_config,
            config=config,
            layer_id=layer_id,
            rotary_emb=self.rotary_emb,
            quant_config=quant_config,
            prefix=f"{prefix}.indexer",
        )
        self.block_topk = self.indexer.token_topk // self.indexer.compress_ratio
        # An FP8 cache takes FP8 Q with unit scale; BF16 and NVFP4 keep BF16 Q.
        self.q_dtype = (
            torch.float8_e4m3fn
            if self.kv_cache_dtype in ("fp8", "fp8_e4m3")
            else torch.bfloat16
        )
        self.flashinfer_qsa_supported = (
            index_group is None
            and not self.impl.is_nvfp4
            and is_flashinfer_qsa_supported(
                self.kv_cache_torch_dtype,
                self.indexer.compress_ratio,
                self.block_topk,
                self.head_dim,
                self.num_heads,
                self.num_kv_heads,
            )
        )
        # When the fusion conditions below hold, one launch does the indexer
        # prepare, the main QK-norm/RoPE/gate and the main K/V cache write (see
        # QSAIndexer.forward); otherwise each takes its separate kernel. The
        # fused writer receives an fp8 pointer, which Triton cannot lower below
        # sm_89. Where FlashInfer reads an NVFP4 cache it also writes it, with a
        # CUDA kernel: the fused launch then stages BF16 K|V rows instead of
        # writing the cache and FlashInfer's writer quantizes them afterwards
        # (see _run_qsa). That path has no Triton fp8 store, so NVFP4 does not
        # depend on the sm_89 condition.
        fused_main_write = (
            self.impl.is_nvfp4
            or self.kv_cache_torch_dtype != torch.uint8
            or current_platform.has_device_capability(89)
        )
        self.use_fused_qsa_prepare = (
            self.use_fused_qk_norm_rope_gate
            and self.indexer.use_fused_pre_indexer
            and fused_main_write
        )
        # Without a quant config here (BF16, or ModelOpt FP4, which keeps
        # attention in BF16) the fused layer is unquantized. Otherwise the
        # indexer shares the q/k/v GEMM only if it uses the same quant method.
        fused_quant_config = model.without_modelopt_fp4(quant_config)
        projection_method = type(self.qkv_proj.quant_method)
        self.fuse_indexer_projection = vllm_config.lora_config is None and (
            fused_quant_config is None
            or projection_method is type(self.indexer.index_qk_proj.quant_method)
        )
        if self.fuse_indexer_projection:
            self.index_qk_size = self.indexer.index_qk_proj.output_size
            self.qkv_proj = Qwen4ExpQSAQKVIndexerLinear(
                self.qkv_proj,
                self.index_qk_size,
                fused_quant_config,
            )
            del self.indexer.index_qk_proj

        # Shared across QSA layers (and with the MTP draft): each row's
        # selected compressed block IDs.
        self.topk_indices_buffer = topk_indices_buffer
        # MTP draft layers only: the query position each top-k row was selected
        # at, so skip_topk steps reuse step 0's open-group tail with its blocks.
        # None elsewhere: attention reads the batch's logical positions.
        self.topk_positions_buffer: torch.Tensor | None = None

        static_context = vllm_config.compilation_config.static_forward_context
        if self.layer_name in static_context:
            raise ValueError(f"Duplicate layer name: {self.layer_name}")
        static_context[self.layer_name] = self

    def process_weights_after_loading(self) -> None:
        self._k_scale_float = self._k_scale.item()
        self._v_scale_float = self._v_scale.item()

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        mapper = None
        if self.fuse_indexer_projection:
            mapper = WeightsMapper(
                orig_to_new_stacked={
                    "indexer.index_qk_proj.": ("qkv_proj.", 3),
                }
            )
        return AutoWeightsLoader(self).load_weights(weights, mapper=mapper)

    def get_attn_backend(self) -> type[AttentionBackend]:
        return self.attn_backend

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        spec = self.attn_backend.customize_spec(
            AttentionSpec(
                block_size=vllm_config.cache_config.block_size,
                num_kv_heads=self.num_kv_heads,
                head_size=self.head_dim,
                head_size_v=self.head_dim,
                dtype=self.kv_cache_torch_dtype,
                kv_quant_mode=get_kv_quant_mode(self.kv_cache_dtype),
                cache_role=SparseCacheRole.SPARSE,
                topk_buffer_width=self.indexer.output_width,
                is_index_group_leader=True,
            )
        )
        return FullAttentionManager.layer_config(spec)

    @eager_break_during_capture
    def _run_qsa(
        self,
        projected_qk: torch.Tensor,
        positions: torch.Tensor,
        query: torch.Tensor | None,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        output: torch.Tensor,
        output_gate: torch.Tensor | None,
        qkv: torch.Tensor,
    ) -> None:
        # query/key/value/output_gate are None when the fused prepare runs
        # inside the indexer launch.
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            # Profiling/dummy run: the indexer allocates its selection scratch
            # on demand, so touch its peak here for the memory profiler (as
            # sparse_attn_indexer does): the prefill logits budget or the
            # worst-case decode logits [decode tokens, compressed columns],
            # plus the top-k workspace.
            logits_bytes = envs.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB * 1024 * 1024
            cfg = get_current_vllm_config_or_none()
            if cfg is not None:
                spec = cfg.speculative_config
                num_spec = spec.num_speculative_tokens if spec is not None else 0
                decode_tokens = min(
                    cfg.scheduler_config.max_num_seqs * (num_spec + 1),
                    cfg.scheduler_config.max_num_batched_tokens,
                )
                block_size = cfg.cache_config.block_size
                columns = cdiv(cfg.model_config.max_model_len, block_size) * cdiv(
                    block_size, self.indexer.compress_ratio
                )
                logits_bytes = max(logits_bytes, decode_tokens * columns * 4)
                if self.use_fused_qsa_prepare and self.impl.flashinfer_writer:
                    # BF16 K|V staging rows of the fused prepare.
                    logits_bytes += (
                        cfg.scheduler_config.max_num_batched_tokens
                        * self.num_kv_heads
                        * 2
                        * self.head_dim
                        * 2
                    )
                if self.flashinfer_qsa_supported:
                    logits_bytes += get_workspace_size(
                        cfg.scheduler_config.max_num_batched_tokens,
                        cfg.scheduler_config.max_num_seqs,
                        self.num_heads,
                        self.num_kv_heads,
                        self.head_dim,
                        block_size,
                        cdiv(cfg.model_config.max_model_len, block_size) * block_size,
                        self.indexer.compress_ratio,
                        self.block_topk,
                        self.kv_cache_torch_dtype,
                        output.device,
                    )
            _ = torch.empty(
                logits_bytes + _TOPK_WORKSPACE_BYTES,
                dtype=torch.uint8,
                device=output.device,
            )
            output.zero_()
            return
        main_metadata = cast(
            Qwen4ExpQSANvidiaMetadata | Qwen4ExpQSAHiSparseMetadata,
            metadata[self.layer_name],
        )
        if self.kv_cache.numel() == 0:
            raise RuntimeError("QSA main K/V cache is not bound")

        num_tokens = main_metadata.num_actual_tokens
        indexer_metadata = cast(
            QSAIndexerMetadata,
            metadata[self.indexer.raw_key_cache.prefix],
        )
        main_kv_cache = self.kv_cache
        slot_mapping = main_metadata.slot_mapping
        if self.index_group is not None:
            self.index_group.prepare_for_batch(0, main_metadata)
            device_view, slot_mapping, _ = self.index_group.cache(0).write_target(
                num_tokens, slot_mapping.shape[0]
            )
            main_kv_cache = self.impl.kv_view(device_view)
        # The fused prepare cannot quantize NVFP4 rows with FlashInfer's CUDA
        # writer, so it stages BF16 K|V rows that the writer consumes below.
        main_stage = None
        if self.use_fused_qsa_prepare and self.impl.flashinfer_writer:
            main_stage = torch.empty(
                num_tokens,
                self.num_kv_heads,
                2 * self.head_dim,
                dtype=torch.bfloat16,
                device=qkv.device,
            )
        selected, main_outputs = self.indexer(
            projected_qk,
            positions,
            self.topk_indices_buffer[:num_tokens],
            attn=self,
            qkv=qkv,
            slot_mapping=slot_mapping,
            main_kv_cache=main_kv_cache,
            main_stage=main_stage,
        )
        if selected.shape != (num_tokens, self.indexer.block_topk):
            raise RuntimeError("QSA indexer returned an invalid selection shape")
        positions_buffer = self.topk_positions_buffer
        if positions_buffer is None:
            selected_positions = indexer_metadata.logical_positions[:num_tokens]
        else:
            if not self.indexer.skip_topk:
                positions_buffer[:num_tokens].copy_(
                    indexer_metadata.logical_positions[:num_tokens]
                )
            selected_positions = positions_buffer[:num_tokens]
        if main_stage is not None:
            self.impl.do_kv_cache_update(
                self,
                main_stage[..., : self.head_dim],
                main_stage[..., self.head_dim :],
                main_kv_cache,
                slot_mapping[:num_tokens],
            )
        if main_outputs is None:
            assert key is not None and value is not None
            num_rows = slot_mapping.shape[0]
            self.impl.do_kv_cache_update(
                self, key[:num_rows], value[:num_rows], main_kv_cache, slot_mapping
            )
            assert query is not None
            if query.dtype != self.q_dtype:
                # Unit scale, as in qsa_prepare.
                query = query[:num_tokens].to(self.q_dtype)
        else:
            query, output_gate = main_outputs
        if self.index_group is not None:
            self.index_group.cache(0).finish_kv_update()
        assert query is not None and output_gate is not None
        self.impl.forward(
            self,
            query,
            self.kv_cache,
            main_metadata,
            output,
            token_to_req=indexer_metadata.token_to_req,
            use_prefill_config=main_metadata.max_query_len > self._max_decode_query_len,
            output_gate=output_gate,
            block_indices=selected,
            positions=selected_positions,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        if self.fuse_indexer_projection:
            qkv, projected_qk = qkv.split(
                [2 * self.q_size + 2 * self.kv_size, self.index_qk_size], dim=-1
            )
        else:
            projected_qk, _ = self.indexer.index_qk_proj(hidden_states)
        num_tokens = hidden_states.shape[0]
        if not self.use_fused_qsa_prepare:
            q, k, v, gate = self._project_qkv_gate(qkv, positions)
            assert gate is not None
            query = q.view(num_tokens, self.num_heads, self.head_dim)
            key = k.view(num_tokens, self.num_kv_heads, self.head_dim)
            value = v.view(num_tokens, self.num_kv_heads, self.head_dim)
        else:
            # Norm/RoPE/gate and the K/V cache write happen inside _run_qsa.
            query = key = value = gate = None
        attn_output = qkv.new_empty(num_tokens, self.num_heads, self.head_dim)
        self._run_qsa(
            projected_qk,
            positions,
            query,
            key,
            value,
            attn_output,
            gate,
            qkv,
        )
        flat_output = attn_output.view(num_tokens, -1)
        output, _ = self.o_proj(flat_output)
        return output


def qsa_packed_hybrid_block_size(
    vllm_config: VllmConfig,
    attn_page_size_1_token: int,
    mamba_page_size: int,
    alignment: int,
) -> int | None:
    """`get_packed_hybrid_block_size`: the smallest block, in the platform's
    generic steps, whose row still fits as many GDN states as the generic
    size, or None without both QSA and GDN layers, with a user-set block size,
    or when those steps do not cover `alignment`.

    A block-outer row holds every QSA layer's main and compressed-key pages,
    and the GDN states split into groups of as many as the row fits. The
    generic size fits one state in an `attn_page_size_1_token` page, which is
    the indexer backend's page rather than the row, so the row can hold a
    non-whole number of states and every GDN group then leaves the rest
    unused. The generic size is taken in the platform's steps, which include
    `cache_config.block_size`, and shrinking the row to the states of the
    generic number of groups keeps that number of groups.
    """
    model_config = vllm_config.model_config
    cache_config = vllm_config.cache_config
    hf_config = model_config.hf_text_config
    if getattr(hf_config, "indexer_n_heads", None) is None:
        return None
    # A pipeline stage's pool rows hold only that stage's layers, so the
    # whole-model row below does not size them. HiSparse moves the main cache
    # out of the device row and aligns the blocks itself. A --block-size the
    # user set keeps the platform's own sizing, and so does a KV transfer: a
    # peer whose cache groups differ may need the same physical block size.
    if (
        vllm_config.parallel_config.pipeline_parallel_size > 1
        or vllm_config.attention_config.hisparse_config is not None
        or cache_config.user_specified_block_size
        or vllm_config.kv_transfer_config is not None
    ):
        return None
    layer_types = list(hf_config.layer_types)
    num_gdn = layer_types.count("linear_attention")
    qsa_ids = [i for i, t in enumerate(layer_types) if t != "linear_attention"]
    if not (num_gdn and qsa_ids):
        return None

    indexer_dtype = QSA_INDEXER_KV_DTYPES[
        vllm_config.attention_config.resolve_indexer_kv_dtype("bf16")
    ]

    def qsa_bytes(
        layer_model_config: ModelConfig, layer_cache_config: CacheConfig, layer_idx: int
    ) -> int | None:
        # One token of the main and compressed-key pages the QSA layer at
        # `layer_idx` builds, or None when a compressed key does not split
        # evenly over the tokens it covers. The layer requires a block size
        # divisible by the compression ratio, so the compressed page is then
        # exact.
        layer_hf_config = layer_model_config.hf_text_config
        kv_cache_dtype = qsa_kv_cache_dtype(
            layer_cache_config, f"layers.{layer_idx}.self_attn"
        )
        main = Qwen4ExpQSABackend.customize_spec(
            AttentionSpec(
                block_size=1,
                num_kv_heads=layer_model_config.get_num_kv_heads(
                    vllm_config.parallel_config
                ),
                head_size=int(
                    layer_hf_config.head_dim
                    or layer_hf_config.hidden_size
                    // layer_hf_config.num_attention_heads
                ),
                dtype=kv_cache_dtype_str_to_dtype(kv_cache_dtype, layer_model_config),
                kv_quant_mode=get_kv_quant_mode(kv_cache_dtype),
            )
        ).page_size_bytes
        key_bytes = int(layer_hf_config.indexer_head_dim) * get_dtype_size(
            indexer_dtype
        )
        compress_ratio = int(layer_hf_config.indexer_compress_ratio)
        if key_bytes % compress_ratio:
            return None
        return main + key_bytes // compress_ratio

    layer_bytes = [qsa_bytes(model_config, cache_config, i) for i in qsa_ids]
    spec_config = vllm_config.speculative_config
    if spec_config is not None and spec_config.method == "mtp":
        # The MTP layers share the row. They are built from the draft model
        # config, numbered after the target layers, with the draft KV cache
        # dtype (see `Qwen4ExpMultiTokenPredictor` and `load_eagle_model`).
        draft_model_config = spec_config.draft_model_config
        draft_hf_config = draft_model_config.hf_text_config
        if getattr(draft_hf_config, "indexer_n_heads", None) is None:
            return None
        draft_cache_config = copy.copy(cache_config)
        if spec_config.kv_cache_dtype is not None:
            draft_cache_config.cache_dtype = spec_config.kv_cache_dtype
        start = draft_hf_config.num_hidden_layers
        layer_bytes += [
            qsa_bytes(draft_model_config, draft_cache_config, start + i)
            for i in range(getattr(draft_hf_config, "mtp_num_hidden_layers", 1))
        ]
    if None in layer_bytes:
        return None
    row = sum(cast(list[int], layer_bytes))
    # The platform's block size, when not set by the user, is one every
    # attention backend supports, so it covers each backend's smallest kernel
    # block. The platform's generic size then steps by it and the prefill
    # checkpoint alignment alone; the guard below holds when the backends'
    # alignment also divides that step.
    checkpoint_alignment = 1
    if cache_config.enable_prefix_caching:
        checkpoint_alignment = get_mamba_prefill_checkpoint_alignment(vllm_config) or 1
    step = math.lcm(cache_config.block_size, checkpoint_alignment)
    if math.lcm(alignment, step) != step:
        return None
    generic = step * cdiv(mamba_page_size, step * attn_page_size_1_token)
    states_per_row = max(generic * row // mamba_page_size, 1)
    states = cdiv(num_gdn, cdiv(num_gdn, states_per_row))
    return step * cdiv(states * mamba_page_size, step * row)


__all__ = [
    "QSAIndexer",
    "Qwen4ExpQSAAttention",
    "Qwen4ExpQSABackend",
    "Qwen4ExpQSAImpl",
]
