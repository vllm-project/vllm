# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""NVIDIA QSA owner."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import ClassVar, cast

import torch
from torch import nn
from transformers import Qwen4ExpTextConfig

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import VllmConfig, get_current_vllm_config_or_none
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
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import (
    kv_cache_dtype_str_to_dtype,
    nvfp4_kv_cache_full_dim,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionImplBase,
    AttentionMetadataBuilder,
    AttentionType,
    MultipleOf,
)
from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayerConfig,
    SparseCacheRole,
    get_kv_quant_mode,
)

from ..common.qsa_indexer import QSAIndexerMetadata, qsa_kv_cache_dtype
from . import model
from .ops.qsa import max_qsa_splitk_partial_rows, reserve_qsa_splitk_partials
from .ops.qsa_flashinfer import (
    _zero_partial_tail_kernel,
    get_workspace_size,
    is_flashinfer_qsa_supported,
    qsa_sparse_paged_prefill,
)
from .ops.qsa_indexer import _TOPK_WORKSPACE_BYTES
from .ops.qsa_nvfp4 import (
    qsa_nvfp4_paged_attention,
    qsa_nvfp4_primts_attention,
    qsa_store_nvfp4_cache,
)
from .ops.qsa_nvfp4_triton import max_nvfp4_splitk_partial_rows, qsa_nvfp4_triton
from .qsa_hisparse import (
    Qwen4ExpQSAHiSparseMetadata,
    Qwen4ExpQSAHiSparseMetadataBuilder,
    build_qsa_hisparse_index_group,
    run_hisparse_qsa_attention,
)
from .qsa_indexer import QSAIndexer
from .qsa_metadata import (
    QSAPagedRows,
    Qwen4ExpQSANvidiaMetadata,
    Qwen4ExpQSANvidiaMetadataBuilder,
)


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


_OCTAVE_CACHE_DTYPES: tuple[CacheDType, ...] = (
    "octave_k3v4",
    "octave_k3v3",
    "octave_k3v3_compact",
)
# Octave main cache: rows per octave_decode_sparse call (bounds the split
# workspace). The KV split count targets one CTA per SM (the 64-token decode
# kernel runs one block per SM; a second wave doubles the time), at most 32
# splits.
_OCTAVE_SPARSE_ROWS_PER_CALL = 4096
_OCTAVE_SPARSE_MAX_SPLITS = 32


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
        # Octave packed slots (CUDA_OCTAVE kernels).
        *_OCTAVE_CACHE_DTYPES,
    ]

    # The owner writes K/V before calling the sparse attention implementation.
    forward_includes_kv_cache_update: bool = False

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        if not spec.kv_quant_mode.is_octave:
            return spec
        from vllm.v1.attention.backends.cuda_octave_attn import (
            CudaOctaveAttentionBackend,
        )

        return CudaOctaveAttentionBackend.customize_spec(spec)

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
        self.is_octave = kv_cache_dtype in _OCTAVE_CACHE_DTYPES
        if not self.is_octave and kv_cache_dtype not in (
            "auto",
            "bfloat16",
            "fp8",
            "fp8_e4m3",
            "nvfp4",
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA requires a BF16, FP8-e4m3, NVFP4 or Octave main KV cache"
            )
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.is_nvfp4 = kv_cache_dtype == "nvfp4"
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
        if self.is_octave:
            self._init_octave(index_group)

    def _init_octave(self, index_group) -> None:
        """Octave main cache: CUDA_OCTAVE store + sparse decode kernels."""
        from vllm.config import get_current_vllm_config
        from vllm.v1.attention.ops import cuda_octave as co
        from vllm.v1.attention.ops import rocm_octave as sq

        if index_group is not None:
            raise NotImplementedError(
                "QSA with an Octave cache does not support HiSparse"
            )
        rope_dim = sq.rope_dim_from_hf_config(
            get_current_vllm_config().model_config.hf_text_config, self.head_size
        )
        co.check_platform(self.head_size, rope_dim)
        sq.register_rope_dim(self.head_size, rope_dim)
        self.octave_fmt = sq.OctaveFormat.from_cache_dtype(
            self.kv_cache_dtype, self.head_size, rope_dim
        )
        self.octave_ops = co.load_ops()
        co.check_slot_bytes(self.octave_fmt, self.kv_cache_dtype)
        self._octave_signs: torch.Tensor | None = None
        co.log_once(
            f"qsa:{self.kv_cache_dtype}",
            "Qwen4Exp QSA main KV: %s, %d B per (token, KV head) slot, "
            "store=octave_cache_store, attention=octave_decode_sparse over the "
            "indexer-selected tokens (selection resolved in the kernel, output "
            "gate fused into the split merge)",
            self.kv_cache_dtype,
            self.octave_fmt.slot_bytes,
        )

    def _octave_sign_bits(self, device: torch.device) -> torch.Tensor:
        from vllm.v1.attention.ops import rocm_octave as sq

        if self._octave_signs is None or self._octave_signs.device != device:
            self._octave_signs = sq.sign_bits(self.head_size).to(device)
        return self._octave_signs

    @property
    def use_nvfp4_triton(self) -> bool:
        """NVFP4 attends with Triton on SM11x-12x."""
        return self.is_nvfp4 and current_platform.has_device_capability(110)

    def max_splitk_partial_rows(
        self, max_rows: int, block_topk: int, compress_ratio: int
    ) -> int:
        """Largest num_splits * num_rows of FP32 split-K partials any kernel
        this impl dispatches to can request for up to `max_rows` rows."""
        if self.is_octave:
            # octave_decode_sparse keeps its own split buffer, not the workspace.
            return 0
        if self.is_nvfp4:
            # PrimTS and FlashInfer keep no split-K partials.
            if not self.use_nvfp4_triton:
                return 0
            return max_nvfp4_splitk_partial_rows(
                max_rows,
                num_kv_heads=self.num_kv_heads,
                block_topk=block_topk,
                compress_ratio=compress_ratio,
            )
        return max_qsa_splitk_partial_rows(
            max_rows,
            num_kv_heads=self.num_kv_heads,
            block_topk=block_topk,
            compress_ratio=compress_ratio,
            is_fp8=self.kv_cache_dtype in ("fp8", "fp8_e4m3"),
        )

    def kv_view(self, rows: torch.Tensor) -> torch.Tensor:
        """View `[blocks, block_size, row_width]` rows as this impl's KV cache."""
        return rows.unflatten(
            -1, (self.num_kv_heads, 2 * self.cache_head_size)
        ).transpose(1, 2)

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        """Scatter K/V using the same layout and scales as the fused writer."""
        if self.is_octave:
            n = slot_mapping.shape[0]
            if n == 0:
                return
            signs = self._octave_sign_bits(key.device)
            self.octave_ops.octave_cache_store(
                key[:n].view(n, self.num_kv_heads, self.head_size),
                value[:n].view(n, self.num_kv_heads, self.head_size),
                kv_cache,
                slot_mapping,
                signs,
                signs,
                self.octave_fmt.kernel_code,
            )
            return
        cache_head_size = self.cache_head_size
        key_cache, value_cache = kv_cache.transpose(1, 2).split(cache_head_size, dim=-1)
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
        rows = QSAPagedRows(
            query[:num_tokens],
            block_indices[:num_tokens],
            positions[:num_tokens],
            token_to_req[:num_tokens],
            output[:num_tokens],
            output_gate[:num_tokens],
        )
        if self.index_group is not None:
            run_hisparse_qsa_attention(
                self,
                self.index_group,
                layer,
                rows,
                cast(Qwen4ExpQSAHiSparseMetadata, attn_metadata),
                use_prefill_config,
            )
            return output
        self.attend_paged(
            layer,
            rows,
            kv_cache,
            attn_metadata,
            use_prefill_config=use_prefill_config,
        )
        return output

    def _octave_attend(
        self,
        compress_ratio: int,
        rows: QSAPagedRows,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
    ) -> None:
        """Sparse attention over the Octave cache: the kernel maps each
        selection column of `qsa_selected_tokens` (block_indices row, position,
        block-table row of token_to_req) to its physical slot and reads it
        packed; no index or K/V buffer is materialized. The output gate is
        applied in the split merge."""
        if rows.positions is None:
            raise NotImplementedError("Octave QSA needs per-row query positions")
        if kv_cache.stride(3) != 1:
            raise NotImplementedError(
                f"Octave QSA cannot read the main KV cache strides {kv_cache.stride()}"
            )
        query = rows.query
        device = query.device
        num_rows = query.shape[0]
        q = query.view(num_rows, self.num_heads, self.head_size)
        o = rows.output.view(num_rows, self.num_heads, self.head_size)
        signs = self._octave_sign_bits(device)
        block_ids = rows.block_indices
        ids = block_ids if block_ids.dtype == torch.int32 else block_ids.to(torch.int32)
        if ids.stride(-1) != 1:
            ids = ids.contiguous()
        # The kernel reads int32 or int64 positions (no cast per layer and step).
        positions = rows.positions
        pos = (
            positions
            if positions.dtype in (torch.int32, torch.int64)
            and positions.is_contiguous()
            else positions.to(torch.int32)
        )
        req = rows.token_to_req.to(torch.int32)
        bt = (
            block_table
            if block_table.dtype == torch.int32
            else block_table.to(torch.int32)
        )
        hkv = kv_cache.shape[1]
        sms = num_compute_units(
            device.index
            if device.index is not None
            else torch.accelerator.current_device_index()
        )
        gate = rows.output_gate.view(num_rows, self.num_heads, self.head_size)
        for r0 in range(0, num_rows, _OCTAVE_SPARSE_ROWS_PER_CALL):
            r1 = min(num_rows, r0 + _OCTAVE_SPARSE_ROWS_PER_CALL)
            n = r1 - r0
            # one CTA per (query token, KV head, split): split long selections
            # when there are few query tokens (decode / verify)
            splits = max(
                1,
                min(_OCTAVE_SPARSE_MAX_SPLITS, sms // max(1, n * hkv)),
            )
            mid_o = torch.empty(
                (n, self.num_heads, splits, self.head_size + 2),
                dtype=torch.float32,
                device=device,
            )
            self.octave_ops.octave_decode_sparse(
                o[r0:r1],
                q[r0:r1],
                kv_cache,
                ids[r0:r1],
                pos[r0:r1],
                req[r0:r1],
                bt,
                mid_o,
                signs,
                signs,
                self.scale,
                splits,
                self.octave_fmt.kernel_code,
                compress_ratio,
                1,
                gate[r0:r1],
            )

    def attend_paged(
        self,
        layer: torch.nn.Module,
        rows: QSAPagedRows,
        kv_cache: torch.Tensor,
        metadata: Qwen4ExpQSANvidiaMetadata,
        *,
        use_prefill_config: bool,
        block_table: torch.Tensor | None = None,
    ) -> None:
        """Attend `rows` over one paged K/V cache with the platform's kernel.

        Each row reads its selected blocks through
        `block_table[rows.token_to_req]` (`metadata.block_table` by default),
        whose rows `metadata.seq_lens` describes; decode rows come first.
        """
        if block_table is None:
            block_table = metadata.block_table
        compress_ratio = layer.indexer.compress_ratio
        if self.is_octave:
            self._octave_attend(compress_ratio, rows, kv_cache, block_table)
            return
        if self.is_nvfp4:
            key_cache, value_cache = kv_cache.transpose(1, 2).split(
                self.cache_head_size, dim=-1
            )
            if self.use_nvfp4_triton:
                qsa_nvfp4_triton(
                    rows.query,
                    key_cache,
                    value_cache,
                    rows.block_indices,
                    block_table,
                    rows.token_to_req,
                    rows.positions,
                    compress_ratio,
                    rows.output,
                    rows.output_gate,
                )
                return
            primts_meta = metadata.nvfp4_primts
            if primts_meta is not None:
                seq_lens = metadata.seq_lens
                assert seq_lens is not None
                # Clear K/V together using the written extent, not an MTP
                # reused position.
                _zero_partial_tail_kernel[(seq_lens.numel(),)](
                    kv_cache,
                    block_table,
                    seq_lens,
                    kv_cache.stride(0),
                    kv_cache.stride(1),
                    kv_cache.stride(2),
                    block_table.stride(0),
                    PAGE_SIZE=kv_cache.shape[2],
                    NUM_KV_HEADS=kv_cache.shape[1],
                    ROW=kv_cache.shape[-1],
                    ROW_BLOCK=triton.next_power_of_2(kv_cache.shape[-1]),
                    KV_BLOCK=compress_ratio,
                    launch_pdl=current_platform.is_arch_support_pdl(),
                )
                qsa_nvfp4_primts_attention(
                    rows.query,
                    key_cache,
                    value_cache,
                    rows.block_indices,
                    block_table,
                    rows.token_to_req,
                    rows.positions,
                    primts_meta,
                    compress_ratio,
                    use_prefill_config,
                    rows.output,
                    rows.output_gate,
                    force_single_query=layer.indexer.skip_topk,
                )
                return
            qsa_nvfp4_paged_attention(
                rows.query,
                key_cache,
                value_cache,
                rows.block_indices,
                block_table,
                rows.token_to_req,
                rows.positions,
                compress_ratio,
                use_prefill_config,
                rows.output,
                rows.output_gate,
            )
            return
        num_decode_tokens = metadata.num_decode_tokens
        self._attend_split_k(
            layer, rows[:num_decode_tokens], kv_cache, block_table, False
        )
        if num_decode_tokens == rows.query.shape[0]:
            return
        prefill = rows[num_decode_tokens:]
        flashinfer_prefill = metadata.flashinfer_prefill
        if flashinfer_prefill is None:
            self._attend_split_k(layer, prefill, kv_cache, block_table, True)
            return
        k_scale = v_scale = 1.0
        if self.kv_cache_dtype in ("fp8", "fp8_e4m3"):
            k_scale = cast(float, layer._k_scale_float)
            v_scale = cast(float, layer._v_scale_float)
        qsa_sparse_paged_prefill(
            prefill.query,
            kv_cache,
            block_table,
            metadata.num_decodes,
            flashinfer_prefill.seq_lens,
            prefill.block_indices,
            prefill.token_to_req,
            prefill.positions,
            flashinfer_prefill.qo_indptr,
            flashinfer_prefill.block_size,
            flashinfer_prefill.max_seq_len_kv,
            flashinfer_prefill.workspace_size,
            self.scale,
            prefill.output_gate,
            prefill.output,
            k_scale=k_scale,
            v_scale=v_scale,
        )

    def _attend_split_k(
        self,
        layer: torch.nn.Module,
        rows: QSAPagedRows,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        use_prefill_config: bool,
    ) -> None:
        if rows.query.shape[0] == 0:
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
        if rows.query.dtype != layer.q_dtype or key_cache.dtype not in (
            torch.bfloat16,
            torch.float8_e4m3fn,
            torch.uint8,
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA requires BF16 Q and K/V, or FP8-e4m3 Q and K/V"
            )

        from .ops.qsa import qsa_sparse_paged_attention

        qsa_sparse_paged_attention(
            rows.query,
            key_cache,
            value_cache,
            rows.block_indices,
            block_table,
            rows.token_to_req,
            use_prefill_config,
            rows.output,
            k_scale=k_scale,
            v_scale=v_scale,
            output_gate=rows.output_gate,
            positions=rows.positions,
            compress_ratio=layer.indexer.compress_ratio,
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
            "nvfp4",
            *_OCTAVE_CACHE_DTYPES,
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA requires a BF16, FP8-e4m3, NVFP4 or Octave main KV cache"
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
        # uint8 storage must hold e4m3, nvfp4 or Octave bytes (not fp8_e5m2).
        if self.kv_cache_torch_dtype not in (torch.bfloat16, torch.uint8) or (
            self.kv_cache_torch_dtype == torch.uint8
            and self.kv_cache_dtype
            not in ("fp8", "fp8_e4m3", "nvfp4", *_OCTAVE_CACHE_DTYPES)
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA requires BF16, FP8-e4m3, NVFP4 or Octave (uint8) cache "
                "storage"
            )
        self.kv_sharing_target_layer_name = None
        self.kv_cache = torch.tensor([])
        set_default_quant_scales(self, register_buffer=True)

        index_group = build_qsa_hisparse_index_group(
            vllm_config,
            config.indexer_budget // config.indexer_compress_ratio,
            config.indexer_compress_ratio,
            row_width=self.num_kv_heads
            * 2
            * (
                nvfp4_kv_cache_full_dim(self.head_dim)
                if self.kv_cache_dtype == "nvfp4"
                else self.head_dim
            ),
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
            not self.impl.is_nvfp4
            and not self.impl.is_octave
            and is_flashinfer_qsa_supported(
                self.kv_cache_torch_dtype,
                self.indexer.compress_ratio,
                self.block_topk,
                self.head_dim,
                self.num_heads,
                self.num_kv_heads,
            )
        )
        # One launch does the indexer prepare, the main QK-norm/RoPE/gate and
        # the main K/V cache write (see QSAIndexer.forward); otherwise all of
        # them take the separate kernels. FP8 caches need Triton fp8 support.
        self.use_fused_qsa_prepare = (
            not self.impl.is_octave
            and self.use_fused_qk_norm_rope_gate
            and self.indexer.use_fused_pre_indexer
            and (
                self.kv_cache_dtype not in ("fp8", "fp8_e4m3")
                or current_platform.supports_fp8()
            )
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
        compress_ratio = self.indexer.compress_ratio
        # HiSparse keeps whole compressed blocks resident: the hot slab's
        # blocks must split into compress_ratio-row units.
        unit_bytes = (
            compress_ratio
            * self.num_kv_heads
            * 2
            * self.impl.cache_head_size
            * self.kv_cache_torch_dtype.itemsize
        )
        spec = AttentionSpec(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            head_size_v=self.head_dim,
            dtype=self.kv_cache_torch_dtype,
            kv_quant_mode=get_kv_quant_mode(self.kv_cache_dtype),
            cache_role=SparseCacheRole.SPARSE,
            topk_buffer_width=(self.block_topk + 1) * compress_ratio,
            is_index_group_leader=True,
            state_content_bytes=(
                2 * self.impl.cache_head_size
                if self.impl.is_nvfp4
                else self.impl.octave_fmt.slot_bytes
                if self.impl.is_octave
                else None
            ),
            block_stride_alignment=unit_bytes if self.index_group else None,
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
                # Claim the largest split-K partials before the workspace is
                # locked, so the profiler counts them and runtime never grows it.
                reserve_qsa_splitk_partials(
                    self.impl.max_splitk_partial_rows(
                        cfg.scheduler_config.max_num_batched_tokens,
                        self.indexer.block_topk,
                        self.indexer.compress_ratio,
                    ),
                    self.num_heads,
                    self.head_dim,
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
        selected, main_outputs = self.indexer(
            projected_qk,
            positions,
            self.topk_indices_buffer[:num_tokens],
            attn=self,
            qkv=qkv,
            slot_mapping=slot_mapping,
            main_kv_cache=main_kv_cache,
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


__all__ = [
    "QSAIndexer",
    "Qwen4ExpQSAAttention",
    "Qwen4ExpQSABackend",
    "Qwen4ExpQSAImpl",
]
