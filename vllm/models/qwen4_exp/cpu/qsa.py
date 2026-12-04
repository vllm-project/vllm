# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU QSA owner with portable sparse-attention Triton kernels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, cast

import torch
from torch import nn
from transformers import Qwen4ExpTextConfig

from vllm import _cpu_ops as cpu_ops
from vllm import envs
from vllm.config import VllmConfig
from vllm.config.cache import CacheDType
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention.attention import (
    set_default_quant_scales,
)
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.layernorm import GemmaRMSNorm
from vllm.model_executor.layers.linear import QKVParallelLinear, RowParallelLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.rotary_embedding import get_rope
from vllm.model_executor.models.qwen3_next import Qwen3NextAttention
from vllm.model_executor.models.qwen3_vl import mrope_positions_factor
from vllm.platforms import current_platform
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
    kv_cache_dtype_str_to_dtype,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionImplBase,
    AttentionType,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayerConfig,
    KVCacheLayout,
    KVCacheSpec,
    get_kv_quant_mode,
)

from ..common.qsa import Qwen4ExpQSAMetadata, Qwen4ExpQSAMetadataBuilder
from ..common.qsa_indexer import QSAIndexerMetadata, qsa_kv_cache_dtype
from .qsa_indexer import QSAIndexer


def _without_modelopt_fp4(
    quant_config: QuantizationConfig | None,
) -> QuantizationConfig | None:
    if quant_config is not None and quant_config.get_name() == "modelopt_fp4":
        return None
    return quant_config


_AMX_SUPPORTED_HEAD_SIZES = frozenset({32, 64, 96, 128, 160, 192, 224, 256, 512})


def _can_use_amx_qsa(head_size: int, block_size: int | None = None) -> bool:
    if head_size not in _AMX_SUPPORTED_HEAD_SIZES:
        return False
    if block_size is not None and (block_size <= 0 or block_size % 32 != 0):
        return False
    return torch.cpu._is_amx_tile_supported() and hasattr(
        torch.ops._C, "qsa_sparse_attention_cpu"
    )


def _split_amx_kv_cache(kv_cache: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    num_blocks, num_kv_heads, block_size, _ = kv_cache.size()
    return kv_cache.view(num_blocks, num_kv_heads, block_size * 2, -1).chunk(2, dim=2)


@dataclass
class Qwen4ExpQSACPUMetadata(Qwen4ExpQSAMetadata):
    max_seq_len: int = 0
    seq_lens: torch.Tensor | None = None
    query_start_loc: torch.Tensor | None = None
    scheduler_metadata: torch.Tensor | None = None


class Qwen4ExpQSACPUMetadataBuilder(Qwen4ExpQSAMetadataBuilder):
    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.num_kv_heads = kv_cache_spec.num_kv_heads
        self.num_heads = vllm_config.model_config.get_num_attention_heads(
            vllm_config.parallel_config
        )
        self.head_dim = kv_cache_spec.head_size
        self.block_size = kv_cache_spec.block_size
        self.dtype = vllm_config.model_config.dtype
        self.kv_cache_dtype = vllm_config.cache_config.cache_dtype
        self.token_topk = int(
            getattr(vllm_config.model_config.hf_text_config, "indexer_budget", 2048)
        )
        self.use_amx_qsa = _can_use_amx_qsa(self.head_dim, self.block_size)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> Qwen4ExpQSACPUMetadata:
        del common_prefix_len, fast_build
        scheduler_metadata = None
        if (
            self.use_amx_qsa
            and common_attn_metadata.num_actual_tokens > 0
            and common_attn_metadata.max_seq_len <= self.token_topk
        ):
            scheduler_metadata = cpu_ops.cpu_attn_get_scheduler_metadata(
                num_reqs=common_attn_metadata.num_reqs,
                num_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                seq_lens=common_attn_metadata.seq_lens,
                dtype=self.dtype,
                query_start_loc=common_attn_metadata.query_start_loc,
                causal=True,
                sliding_window_size=-1,
                isa="amx",
                enable_kv_split=envs.VLLM_CPU_ATTN_SPLIT_KV,
                dynamic_causal=None,
                kv_cache_dtype=self.kv_cache_dtype,
            )
        return Qwen4ExpQSACPUMetadata(
            num_actual_tokens=common_attn_metadata.num_actual_tokens,
            max_query_len=common_attn_metadata.max_query_len,
            block_table=common_attn_metadata.block_table_tensor,
            slot_mapping=common_attn_metadata.slot_mapping,
            max_seq_len=common_attn_metadata.max_seq_len,
            seq_lens=common_attn_metadata.seq_lens,
            query_start_loc=common_attn_metadata.query_start_loc,
            scheduler_metadata=scheduler_metadata,
        )


class Qwen4ExpQSACPUAttentionBackend(AttentionBackend):
    """Metadata and kernel contract for CPU QSA."""

    forward_includes_kv_cache_update: bool = False
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["auto", "bfloat16"]

    @staticmethod
    def get_name() -> str:
        return "QWEN4_EXP_QSA_TRITON_CPU"

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[int | MultipleOf]:
        return [MultipleOf(32)]

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (KVCacheLayout.BLHNC, KVCacheLayout.LBHNC)

    @staticmethod
    def get_impl_cls() -> type[Qwen4ExpQSACPUAttentionImpl]:
        return Qwen4ExpQSACPUAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[Qwen4ExpQSACPUMetadataBuilder]:
        return Qwen4ExpQSACPUMetadataBuilder

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_kv_connector(cls) -> bool:
        return False


class Qwen4ExpQSACPUAttentionImpl(AttentionImplBase[Qwen4ExpQSAMetadata]):
    """Update a CPU QSA cache and dispatch dense AMX, sparse AMX, or Triton."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        num_kv_heads: int,
        kv_cache_dtype: str = "auto",
    ) -> None:
        if self.dcp_world_size != 1:
            raise NotImplementedError(
                "Qwen4Exp QSA does not support decode context parallelism"
            )
        if kv_cache_dtype not in ("auto", "bfloat16"):
            raise NotImplementedError("Qwen4Exp QSA requires a BF16 main KV cache")
        self.num_heads = num_heads
        self.head_size = head_size
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.scale = head_size**-0.5
        self._amx_capable = _can_use_amx_qsa(head_size)

    def use_amx(self, kv_cache: torch.Tensor) -> bool:
        return (
            self._amx_capable
            and kv_cache.ndim == 4
            and kv_cache.shape[2] > 0
            and kv_cache.shape[2] % 32 == 0
            and kv_cache.stride(3) == 1
            and kv_cache.stride(2) == 2 * self.head_size
        )

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        del layer
        num_slots = slot_mapping.shape[0]
        if num_slots == 0:
            return
        if key.shape[0] < num_slots or value.shape[0] < num_slots:
            raise ValueError(
                "QSA K/V rows must cover slot_mapping: "
                f"got key={key.shape[0]}, value={value.shape[0]}, slots={num_slots}"
            )
        if self.use_amx(kv_cache):
            key_cache, value_cache = _split_amx_kv_cache(kv_cache)
            slots = (
                slot_mapping
                if slot_mapping.dtype == torch.int64 and slot_mapping.is_contiguous()
                else slot_mapping.to(torch.int64).contiguous()
            )
            cpu_ops.cpu_attn_reshape_and_cache(
                key[:num_slots],
                value[:num_slots],
                key_cache,
                value_cache,
                slots,
                "amx",
                kv_cache_dtype=self.kv_cache_dtype,
            )
            return
        valid = slot_mapping >= 0
        if not torch.any(valid):
            return
        slots = slot_mapping[valid].long()
        block_size = kv_cache.shape[2]
        blocks = slots // block_size
        offsets = slots % block_size
        kv_cache[blocks, :, offsets, : self.head_size] = key[:num_slots][valid]
        kv_cache[blocks, :, offsets, self.head_size :] = value[:num_slots][valid]

    def forward_dense(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: Qwen4ExpQSACPUMetadata,
        output: torch.Tensor,
    ) -> torch.Tensor:
        del layer
        num_tokens = attn_metadata.num_actual_tokens
        if num_tokens < output.shape[0]:
            output[num_tokens:].zero_()
        if num_tokens == 0:
            return output
        assert attn_metadata.query_start_loc is not None
        assert attn_metadata.seq_lens is not None
        assert attn_metadata.scheduler_metadata is not None
        key_cache, value_cache = _split_amx_kv_cache(kv_cache)
        cpu_ops.cpu_attention_with_kv_cache(
            query=query[:num_tokens],
            key_cache=key_cache,
            value_cache=value_cache,
            output=output[:num_tokens],
            query_start_loc=attn_metadata.query_start_loc,
            seq_lens=attn_metadata.seq_lens,
            scale=self.scale,
            causal=True,
            alibi_slopes=None,
            sliding_window=-1,
            block_table=attn_metadata.block_table,
            softcap=0.0,
            scheduler_metadata=attn_metadata.scheduler_metadata,
            s_aux=None,
            dynamic_causal=None,
            kv_cache_dtype=self.kv_cache_dtype,
        )
        return output

    def forward_sparse_amx(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: Qwen4ExpQSAMetadata,
        output: torch.Tensor,
        *,
        block_indices: torch.Tensor,
        token_to_req: torch.Tensor,
        query_positions: torch.Tensor,
        seq_lens: torch.Tensor,
        compress_ratio: int,
    ) -> torch.Tensor:
        del layer
        num_tokens = attn_metadata.num_actual_tokens
        if num_tokens < output.shape[0]:
            output[num_tokens:].zero_()
        if num_tokens == 0:
            return output
        key_cache, value_cache = _split_amx_kv_cache(kv_cache)
        cpu_ops.qsa_sparse_attention_cpu(
            query=query[:num_tokens],
            key_cache=key_cache,
            value_cache=value_cache,
            block_indices=block_indices[:num_tokens],
            block_table=attn_metadata.block_table,
            token_to_req=token_to_req[:num_tokens],
            query_positions=query_positions[:num_tokens],
            seq_lens=seq_lens,
            compress_ratio=compress_ratio,
            scale=self.scale,
            output=output[:num_tokens],
        )
        return output

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: Qwen4ExpQSAMetadata,
        output: torch.Tensor,
        *,
        token_to_req: torch.Tensor,
    ) -> torch.Tensor:
        num_tokens = attn_metadata.num_actual_tokens
        output.zero_()
        if num_tokens == 0:
            return output
        topk_buffer = getattr(layer, "topk_indices_buffer", None)
        if topk_buffer is None:
            raise RuntimeError("QSA owner did not provide its top-k buffer")
        key_cache, value_cache = kv_cache.split(self.head_size, dim=-1)

        from .ops.qsa import qsa_sparse_paged_attention

        qsa_sparse_paged_attention(
            query[:num_tokens],
            key_cache.transpose(1, 2),
            value_cache.transpose(1, 2),
            topk_buffer[:num_tokens],
            attn_metadata.block_table,
            token_to_req[:num_tokens],
            output[:num_tokens],
        )
        return output


# TODO(refactor): Hoist the shared QSA owner lifecycle once attention metadata
# and cache-layout handling are supplied by backend-local hooks.
class Qwen4ExpQSAAttention(Qwen3NextAttention, AttentionLayerBase):
    """Merged Qwen full-attention owner with a CPU QSA side branch."""

    supports_dcp = False

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        config: Qwen4ExpTextConfig,
        layer_id: int,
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
        cache_dtype = (
            qsa_kv_cache_dtype(cache_config, prefix)
            if cache_config.kv_cache_dtype_skip_layers
            else cache_config.cache_dtype
        )
        if cache_dtype not in ("auto", "bfloat16"):
            raise NotImplementedError("Qwen4Exp QSA requires a BF16 main KV cache")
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
        self.attn_output_gate = True

        self.qkv_proj = QKVParallelLinear(
            self.hidden_size,
            self.head_dim,
            self.total_num_heads * (1 + self.attn_output_gate),
            self.total_num_kv_heads,
            bias=False,
            quant_config=_without_modelopt_fp4(quant_config),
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
        self.use_fused_qk_norm_rope_gate = False

        self.layer_name = f"{prefix}.attn"
        self.attn_type = AttentionType.DECODER
        self.kv_cache_dtype = cache_dtype
        self.kv_cache_torch_dtype = kv_cache_dtype_str_to_dtype(
            self.kv_cache_dtype, model_config
        )
        self.kv_sharing_target_layer_name = None
        self.kv_cache = torch.tensor([])
        set_default_quant_scales(self, register_buffer=True)

        self.attn_backend: type[AttentionBackend] = Qwen4ExpQSACPUAttentionBackend
        self.impl: Qwen4ExpQSACPUAttentionImpl = Qwen4ExpQSACPUAttentionImpl(  # type: ignore[assignment]
            self.num_heads,
            self.head_dim,
            self.num_kv_heads,
            self.kv_cache_dtype,
        )
        self.indexer = QSAIndexer(
            vllm_config=vllm_config,
            config=config,
            layer_id=layer_id,
            rotary_emb=self.rotary_emb,
            quant_config=quant_config,
            prefix=f"{prefix}.indexer",
        )
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        self.register_buffer(
            "topk_indices_buffer",
            torch.empty(
                max_tokens,
                self.indexer.output_width,
                dtype=torch.int32,
            ),
            persistent=False,
        )

        static_context = vllm_config.compilation_config.static_forward_context
        if self.layer_name in static_context:
            raise ValueError(f"Duplicate layer name: {self.layer_name}")
        static_context[self.layer_name] = self

    def get_attn_backend(self) -> type[AttentionBackend]:
        return self.attn_backend

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        spec = AttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            head_size_v=self.head_dim,
            dtype=self.kv_cache_torch_dtype,
            kv_quant_mode=get_kv_quant_mode(self.kv_cache_dtype),
        )
        return FullAttentionManager.layer_config(spec)

    def _run_qsa(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        output: torch.Tensor,
    ) -> None:
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            output.zero_()
            return
        main_metadata = cast(Qwen4ExpQSAMetadata, metadata[self.layer_name])
        if self.kv_cache.numel() == 0:
            raise RuntimeError("QSA main K/V cache is not bound")

        num_tokens = main_metadata.num_actual_tokens
        if num_tokens == 0:
            output.zero_()
            return
        side_metadata = cast(
            QSAIndexerMetadata,
            metadata[self.indexer.raw_key_cache.prefix],
        )
        if side_metadata.num_actual_tokens != num_tokens:
            raise RuntimeError("QSA main and side metadata token counts disagree")
        if self.impl.use_amx(self.kv_cache) and isinstance(
            main_metadata, Qwen4ExpQSACPUMetadata
        ):
            updated = self.indexer.update_caches(hidden_states, positions)
            self.impl.do_kv_cache_update(
                self,
                key[:num_tokens],
                value[:num_tokens],
                self.kv_cache,
                main_metadata.slot_mapping[:num_tokens],
            )
            if (
                main_metadata.scheduler_metadata is not None
                and main_metadata.max_seq_len <= self.indexer.token_topk
            ):
                self.impl.forward_dense(
                    self,
                    query,
                    self.kv_cache,
                    main_metadata,
                    output,
                )
            else:
                if updated is None:
                    output.zero_()
                    return
                q_raw, compressed_metadata = updated
                block_topk = self.indexer.token_topk // self.indexer.compress_ratio
                block_indices = self.indexer.select_blocks(
                    q_raw,
                    positions,
                    compressed_metadata,
                    out_blocks=self.topk_indices_buffer[:num_tokens, :block_topk],
                )
                self.impl.forward_sparse_amx(
                    self,
                    query,
                    self.kv_cache,
                    main_metadata,
                    output,
                    block_indices=block_indices,
                    token_to_req=compressed_metadata.token_to_req,
                    query_positions=compressed_metadata.logical_positions,
                    seq_lens=compressed_metadata.seq_lens,
                    compress_ratio=self.indexer.compress_ratio,
                )
            return
        selected = self.indexer(
            hidden_states,
            positions,
            self.topk_indices_buffer[:num_tokens],
        )
        if selected.shape != (num_tokens, self.indexer.output_width):
            raise RuntimeError("QSA indexer returned an invalid selection shape")
        self.impl.do_kv_cache_update(
            self,
            key[:num_tokens],
            value[:num_tokens],
            self.kv_cache,
            main_metadata.slot_mapping[:num_tokens],
        )
        self.impl.forward(
            self,
            query,
            self.kv_cache,
            main_metadata,
            output,
            token_to_req=side_metadata.token_to_req,
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv, _ = self.qkv_proj(hidden_states)
        q, k, v, gate = self._project_qkv_gate(qkv, positions)
        num_tokens = hidden_states.shape[0]
        query = q.view(num_tokens, self.num_heads, self.head_dim)
        key = k.view(num_tokens, self.num_kv_heads, self.head_dim)
        value = v.view(num_tokens, self.num_kv_heads, self.head_dim)
        attn_output = torch.empty_like(query)
        encoded_layer_name = _encode_layer_name(self.layer_name)
        if current_platform.opaque_attention_op():
            torch.ops.vllm.qwen4_exp_cpu_qsa_with_output(
                hidden_states,
                positions,
                query,
                key,
                value,
                attn_output,
                encoded_layer_name,
            )
        else:
            qwen4_exp_cpu_qsa_with_output(
                hidden_states,
                positions,
                query,
                key,
                value,
                attn_output,
                encoded_layer_name,
            )
        flat_output = attn_output.view(num_tokens, -1)
        if gate is not None:
            flat_output = flat_output * torch.sigmoid(gate)
        output, _ = self.o_proj(flat_output)
        return output


def qwen4_exp_cpu_qsa_with_output(
    hidden_states: torch.Tensor,
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    """Run the complete CPU QSA state/update/attend transaction."""
    layer_name = _resolve_layer_name(layer_name)
    layer = get_forward_context().no_compile_layers[layer_name]
    if not isinstance(layer, Qwen4ExpQSAAttention):
        raise TypeError(f"{layer_name} is not a Qwen4Exp QSA owner")
    layer._run_qsa(
        hidden_states,
        positions,
        query,
        key,
        value,
        output,
    )


direct_register_custom_op(
    op_name="qwen4_exp_cpu_qsa_with_output",
    op_func=qwen4_exp_cpu_qsa_with_output,
    mutates_args=["output"],
    dispatch_key="CPU",
)


__all__ = [
    "QSAIndexer",
    "Qwen4ExpQSAAttention",
    "Qwen4ExpQSACPUAttentionBackend",
    "Qwen4ExpQSACPUAttentionImpl",
    "qwen4_exp_cpu_qsa_with_output",
]
