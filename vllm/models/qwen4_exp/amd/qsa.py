# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""AMD ROCm QSA owner with Triton and native Octave HIP kernels."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, cast

import torch
from torch import nn
from transformers import Qwen4ExpTextConfig

from vllm import _custom_ops as ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import VllmConfig, get_current_vllm_config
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
    canonicalize_singleton_dim_strides,
    kv_cache_dtype_str_to_dtype,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionImplBase,
    AttentionType,
    MultipleOf,
    max_decode_query_len,
)
from vllm.v1.attention.backends.rocm_octave_attn import _on_rdna4
from vllm.v1.attention.ops import rocm_octave
from vllm.v1.attention.ops.triton_unified_attention import unified_attention
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayerConfig,
    get_kv_quant_mode,
)
from vllm.v1.worker.workspace import (
    current_workspace_manager,
    is_workspace_manager_initialized,
)

if TYPE_CHECKING:
    from vllm.v1.attention.ops.rocm_octave_rdna4.hip import HipOctave

from ..common.qsa import Qwen4ExpQSAMetadata, Qwen4ExpQSAMetadataBuilder
from ..common.qsa_indexer import QSAIndexerMetadata, qsa_kv_cache_dtype
from . import model
from .qsa_indexer import QSAIndexer


def _on_rdna4_device() -> bool:
    """Whether this worker's GPU is RDNA4 (gfx1200 or gfx1201)."""
    if not current_platform.is_rocm():
        return False
    arch = torch.cuda.get_device_properties(
        torch.accelerator.current_device_index()
    ).gcnArchName
    return arch.split(":")[0] in ("gfx1200", "gfx1201")


def _rdna4_sparse_wmma_geometry(
    head_size: int, rope_dim: int, num_heads: int, num_kv_heads: int
) -> bool:
    return (
        (head_size, rope_dim) == (256, 64)
        and num_heads % num_kv_heads == 0
        and 8 <= num_heads // num_kv_heads <= 16
    )


def _rdna4_sparse_splits(num_q: int, max_splits: int) -> int:
    """Trade split parallelism for fewer merges as the query grid grows."""
    if num_q <= 2:
        limit = 64
    elif num_q <= 8:
        limit = 32
    elif num_q <= 16:
        limit = 8
    elif num_q <= 32:
        limit = 4
    elif num_q <= 256:
        limit = 2
    else:
        limit = 1
    return max(1, min(limit, max_splits))


def _octave_mid_o_capacity(vllm_config: VllmConfig, *, wmma: bool = False) -> int:
    """Query rows times splits the Octave split-KV partials hold: every split
    up to the cudagraph capture size, and one split per row of a full chunk."""
    if wmma:
        # The largest split grid above is 256 queries × two partials.
        # Larger query batches write directly to the output.
        return 512
    capture = vllm_config.compilation_config.max_cudagraph_capture_size or 4
    return max(
        capture * vllm_config.attention_config.tq_max_kv_splits_for_cuda_graph,
        2 * vllm_config.scheduler_config.max_num_batched_tokens,
    )


# Exact window of the Octave QSA cache: fp16 shadow tables (entries, powers of
# two) of every stored token and of each sequence's leading positions; the
# kernels keep the last 64 and the first 4 selected positions exact.
_OCTAVE_WINDOW_ENTRIES = 16384
_OCTAVE_SINK_ENTRIES = 2048


class Qwen4ExpROCmQSAMetadataBuilder(Qwen4ExpQSAMetadataBuilder):
    """Reserve the Octave workspace for ROCm QSA."""

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        # Layers run one after another, so they share one set of Octave
        # split-KV partials; reserve it before the workspace is locked.
        if kv_cache_spec.kv_quant_mode.is_octave and is_workspace_manager_initialized():
            num_heads = vllm_config.model_config.get_num_attention_heads(
                vllm_config.parallel_config
            )
            rdna4 = _on_rdna4()
            wmma = rdna4 and _rdna4_sparse_wmma_geometry(
                kv_cache_spec.head_size,
                rocm_octave.registered_rope_dim(kv_cache_spec.head_size),
                num_heads,
                kv_cache_spec.num_kv_heads,
            )
            numel = (
                _octave_mid_o_capacity(vllm_config, wmma=wmma)
                * num_heads
                * (kv_cache_spec.head_size + 2)
            )
            if rdna4:
                output_shape = (
                    vllm_config.scheduler_config.max_num_batched_tokens,
                    num_heads,
                    kv_cache_spec.head_size,
                )
                current_workspace_manager().get_simultaneous(
                    ((numel,), torch.float32), (output_shape, torch.float32)
                )
            else:
                current_workspace_manager().get_simultaneous(((numel,), torch.float32))


_OCTAVE_CACHE_DTYPES: tuple[CacheDType, ...] = (
    "octave_k3v4",
    "octave_k3v3",
    "octave_k3v3_compact",
)
_QSA_DTYPES = (torch.bfloat16, torch.float16)
_QSA_CACHE_DTYPES: tuple[CacheDType, ...] = (
    "auto",
    "bfloat16",
    "float16",
    "fp8",
    "fp8_e4m3",
    *_OCTAVE_CACHE_DTYPES,
)


class Qwen4ExpQSABackend(AttentionBackend):
    """Full-attention backend used by the merged QSA owner.

    With an Octave `kv_cache_dtype` the main K/V cache holds one packed
    Octave slot per (token, KV head) and sparse attention runs the Octave
    sparse decode kernel over the selected positions.
    """

    supported_dtypes: ClassVar[list[torch.dtype]] = list(_QSA_DTYPES)
    # fp8/fp8_e4m3: uint8 storage read by the QSA Triton kernel.
    # octave_*: packed slots handled by the Octave kernels.
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = list(_QSA_CACHE_DTYPES)
    # The owner writes K/V before calling the sparse attention implementation.
    forward_includes_kv_cache_update: bool = False

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        from vllm.v1.attention.backends.rocm_octave_attn import (
            RocmOctaveAttentionBackend,
        )

        return RocmOctaveAttentionBackend.customize_spec(spec)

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
    def get_builder_cls() -> type[Qwen4ExpROCmQSAMetadataBuilder]:
        return Qwen4ExpROCmQSAMetadataBuilder

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_kv_connector(cls) -> bool:
        # Whole-block restore through a KV connector (UMBPStoreConnector)
        # matches the GPU prefix cache; see test_gsm8k_offloading.py.
        return True


class Qwen4ExpQSAImpl(AttentionImplBase[Qwen4ExpQSAMetadata]):
    """Run paged sparse GQA with Triton or native Octave HIP kernels."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        kv_cache_dtype: str,
        model_dtype: torch.dtype | None = None,
    ) -> None:
        """Initialize QSA state and preserve the optional Octave cache path."""
        if self.dcp_world_size != 1:
            raise NotImplementedError(
                "Qwen4Exp QSA does not support decode context parallelism"
            )
        if kv_cache_dtype not in _QSA_CACHE_DTYPES:
            raise NotImplementedError(
                "Qwen4Exp QSA requires a BF16, FP8-e4m3, or Octave main KV cache"
            )
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.octave_fmt: rocm_octave.OctaveFormat | None = None
        self._octave_rdna4: HipOctave | None = None
        self._octave_wmma = False
        # RDNA4 with a BF16 model and K/V cache: prefill steps that select every
        # key run causal attention (forward_dense). unified_attention stores
        # each token's heads from one program only for power-of-two head groups.
        group = num_heads // num_kv_heads
        self.dense_prefill = (
            model_dtype == torch.bfloat16
            and kv_cache_dtype in ("auto", "bfloat16")
            and group * num_kv_heads == num_heads
            and group > 0
            and group & (group - 1) == 0
            and _on_rdna4_device()
        )
        if self.kv_cache_dtype in _OCTAVE_CACHE_DTYPES:
            rope_dim = rocm_octave.registered_rope_dim(self.head_size)
            if _on_rdna4():
                from vllm.v1.attention.ops.rocm_octave_rdna4.hip import (
                    get_geometry_engine,
                )

                arch = torch.cuda.get_device_properties(
                    torch.accelerator.current_device_index()
                ).gcnArchName.split(":")[0]
                self._octave_rdna4 = get_geometry_engine(self.head_size, rope_dim, arch)
                self._octave_wmma = _rdna4_sparse_wmma_geometry(
                    self.head_size, rope_dim, self.num_heads, self.num_kv_heads
                )
                self.octave_fmt = self._octave_rdna4.layout(self.kv_cache_dtype)
            else:
                self.octave_fmt = rocm_octave.OctaveFormat.from_cache_dtype(
                    self.kv_cache_dtype, self.head_size, rope_dim
                )
            self._octave_signs: torch.Tensor | None = None
            self._octave_mid_o: torch.Tensor | None = None
            self._octave_output: torch.Tensor | None = None
            vllm_config = get_current_vllm_config()
            self._octave_max_tokens = (
                vllm_config.scheduler_config.max_num_batched_tokens
            )
            self._octave_splits = (
                vllm_config.attention_config.tq_max_kv_splits_for_cuda_graph
            )
            self._octave_capacity = _octave_mid_o_capacity(
                vllm_config, wmma=self._octave_wmma
            )
            self._octave_positions: torch.Tensor | None = None
            device = torch.device("cuda", torch.accelerator.current_device_index())
            dtype = vllm_config.model_config.dtype
            row = (self.num_kv_heads, 2 * self.head_size)

            def table(entries: int) -> tuple[torch.Tensor, ...]:
                return (
                    torch.zeros((entries, *row), dtype=dtype, device=device),
                    torch.full((entries,), -1, dtype=torch.int32, device=device),
                    torch.zeros(entries, dtype=torch.int32, device=device),
                )

            self._wtab, self._wtags, self._wlocks = table(_OCTAVE_WINDOW_ENTRIES)
            self._stab, self._stags, self._slocks = table(_OCTAVE_SINK_ENTRIES)

    def _octave_sign_bits(self, device: torch.device) -> torch.Tensor:
        assert self.octave_fmt is not None
        if self._octave_signs is None or self._octave_signs.device != device:
            self._octave_signs = rocm_octave.sign_bits(self.octave_fmt.head_size).to(
                device
            )
        return self._octave_signs

    def _octave_buffers(
        self, num_q: int, device: torch.device
    ) -> tuple[torch.Tensor | None, int, torch.Tensor | None]:
        """Use stable shared workspace for split partials and FP32 output."""
        capacity = self._octave_capacity
        splits = (
            _rdna4_sparse_splits(num_q, self._octave_splits)
            if self._octave_wmma
            else max(2, min(self._octave_splits, capacity // max(num_q, 1)))
        )
        row = self.head_size + 2
        numel = capacity * self.num_heads * row
        output = None
        if is_workspace_manager_initialized() and self._octave_rdna4 is not None:
            buf, output = current_workspace_manager().get_simultaneous(
                ((numel,), torch.float32),
                ((num_q, self.num_heads, self.head_size), torch.float32),
            )
        elif is_workspace_manager_initialized():
            (buf,) = current_workspace_manager().get_simultaneous(
                ((numel,), torch.float32)
            )
        else:
            if self._octave_mid_o is None:
                self._octave_mid_o = torch.empty(
                    numel, dtype=torch.float32, device=device
                )
            buf = self._octave_mid_o
            if self._octave_rdna4 is not None:
                if self._octave_output is None:
                    self._octave_output = torch.empty(
                        self._octave_max_tokens,
                        self.num_heads,
                        self.head_size,
                        dtype=torch.float32,
                        device=device,
                    )
                output = self._octave_output[:num_q]
        mid_o = (
            buf[: num_q * self.num_heads * splits * row].view(
                num_q, self.num_heads, splits, row
            )
            if splits > 1
            else None
        )
        return mid_o, splits, output

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        *,
        positions: torch.Tensor | None = None,
    ) -> None:
        """Store BF16 K/V directly or use the existing Octave cache writer."""
        if self.octave_fmt is None:
            key_cache, value_cache = kv_cache.transpose(1, 2).split(
                self.head_size, dim=-1
            )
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
            return
        n = slot_mapping.shape[0]
        if n == 0:
            return
        if positions is not None:
            self._octave_positions = positions[:n].to(torch.int32)
        signs = self._octave_sign_bits(key.device)
        if self._octave_rdna4 is not None:
            self._octave_rdna4.store(
                key[:n], value[:n], kv_cache, slot_mapping, signs, self.kv_cache_dtype
            )
            window_store = self._octave_rdna4.window_store
        else:
            torch.ops._C.octave_cache_store(
                key[:n],
                value[:n],
                kv_cache,
                slot_mapping,
                signs,
                signs,
                self.octave_fmt.kernel_code,
            )
            window_store = torch.ops._C.octave_window_store
        assert self._octave_positions is not None
        window_store(
            key[:n],
            value[:n],
            slot_mapping,
            self._octave_positions[:n],
            self._wtab,
            self._wtags,
            self._wlocks,
            self._stab,
            self._stags,
            self._slocks,
        )

    def kv_cache_views(
        self, kv_cache: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """K and V of a bf16 or fp8 cache as `[pages, page_size, kv_heads,
        head_size]` views: the two halves of each token's K|V record."""
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_size, dim=-1)
        key_cache = canonicalize_singleton_dim_strides(key_cache)
        value_cache = canonicalize_singleton_dim_strides(value_cache)
        if self.kv_cache_dtype in ("fp8", "fp8_e4m3"):
            assert key_cache.dtype == torch.uint8, (
                "fp8 KV cache must be uint8 storage; a config mismatch would "
                "silently double the view's shape"
            )
            fp8_dtype = current_platform.fp8_dtype()
            key_cache = key_cache.view(fp8_dtype)
            value_cache = value_cache.view(fp8_dtype)
        return key_cache, value_cache

    def forward_dense(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        output: torch.Tensor,
        *,
        block_table: torch.Tensor,
        query_start_loc: torch.Tensor,
        max_query_len: int,
        seq_lens: torch.Tensor,
        max_seq_len: int,
    ) -> torch.Tensor:
        """`forward` for a step in which every row selects all keys at or
        before it: causal attention over each row's whole prefix."""
        key_cache, value_cache = self.kv_cache_views(kv_cache)
        scales = (seq_lens.shape[0], key_cache.shape[2])
        unified_attention(
            q=query,
            k=key_cache,
            v=value_cache,
            out=output,
            cu_seqlens_q=query_start_loc,
            max_seqlen_q=max_query_len,
            seqused_k=seq_lens,
            max_seqlen_k=max_seq_len,
            softmax_scale=self.scale,
            causal=True,
            window_size=(-1, -1),
            block_table=block_table,
            softcap=0,
            q_descale=None,
            k_descale=layer._k_scale.expand(scales),
            v_descale=layer._v_scale.expand(scales),
        )
        return output

    def warmup_dense(self, layer: torch.nn.Module, block_table: torch.Tensor) -> None:
        """Compile `forward_dense` before serving. `unified_attention` picks its
        launch by the longest query (at most 64 rows, or more), and Triton
        specializes integers equal to 1 or divisible by 16: here the number of
        sequences and the row stride of the runner's `block_table`."""
        seq_counts = [n for n in (1, 2, 16) if n <= block_table.shape[0]]
        for rows in (16, 128):
            for seqs in seq_counts:
                query = layer.kv_cache.new_zeros(
                    rows * seqs, self.num_heads, self.head_size
                )
                starts = rows * torch.arange(
                    seqs + 1, dtype=torch.int32, device=query.device
                )
                self.forward_dense(
                    layer,
                    query,
                    layer.kv_cache,
                    torch.empty_like(query),
                    block_table=block_table[:seqs],
                    query_start_loc=starts,
                    max_query_len=rows,
                    seq_lens=starts.diff(),
                    max_seq_len=rows,
                )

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
        """Run sparse attention over the owner's indexer-selected K/V rows."""
        num_tokens = attn_metadata.num_actual_tokens
        output.zero_()
        if num_tokens == 0:
            return output

        topk_buffer = getattr(layer, "topk_indices_buffer", None)
        if topk_buffer is None:
            raise RuntimeError("QSA owner did not provide its top-k buffer")
        logical_indices = topk_buffer[:num_tokens]
        token_to_req = token_to_req[:num_tokens]
        if self.octave_fmt is not None:
            assert self._octave_positions is not None
            signs = self._octave_sign_bits(query.device)
            mid_o, splits, fp32_output = self._octave_buffers(num_tokens, query.device)
            if self._octave_rdna4 is not None:
                assert fp32_output is not None
                self._octave_rdna4.decode_sparse(
                    query[:num_tokens],
                    kv_cache,
                    attn_metadata.block_table,
                    token_to_req,
                    logical_indices,
                    signs,
                    self.kv_cache_dtype,
                    positions=self._octave_positions[:num_tokens],
                    wtab=self._wtab,
                    wtags=self._wtags,
                    stab=self._stab,
                    stags=self._stags,
                    scale=self.scale,
                    splits=splits,
                    out=fp32_output,
                    scratch=mid_o,
                )
                output[:num_tokens].copy_(fp32_output)
                return output
            assert mid_o is not None
            torch.ops._C.octave_decode_sparse(
                output[:num_tokens],
                query[:num_tokens],
                kv_cache,
                attn_metadata.block_table,
                token_to_req,
                logical_indices,
                mid_o,
                signs,
                signs,
                self.scale,
                splits,
                self.octave_fmt.kernel_code,
                self._octave_positions[:num_tokens],
                self._wtab,
                self._wtags,
                self._stab,
                self._stags,
            )
            return output
        key_cache, value_cache = self.kv_cache_views(kv_cache)
        if query.dtype not in _QSA_DTYPES:
            raise NotImplementedError("Qwen4Exp QSA requires BF16 or FP16 queries")
        if key_cache.dtype not in _QSA_DTYPES and (
            layer._k_scale_float != 1.0 or layer._v_scale_float != 1.0
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA with an FP8 KV cache requires unit scales on "
                "the AMD path (the NVIDIA port's host-side dequant fold is "
                "not yet ported here). Use bf16 KV caches or unit scales."
            )

        from .ops.qsa import qsa_sparse_paged_attention

        qsa_sparse_paged_attention(
            query[:num_tokens],
            key_cache,
            value_cache,
            logical_indices,
            attn_metadata.block_table,
            token_to_req,
            output[:num_tokens],
        )
        return output


class Qwen4ExpQSAAttention(Qwen3NextAttention, AttentionLayerBase):
    """Merged Qwen full-attention owner with a QSA indexer branch."""

    supports_dcp = False
    # Set on MTP layers: later draft steps may reuse the indices step 0 wrote.
    reuses_topk_indices = False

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
        if model_config.dtype not in _QSA_DTYPES:
            raise NotImplementedError("Qwen4Exp QSA requires BF16 or FP16")
        cache_dtype = qsa_kv_cache_dtype(cache_config, prefix)
        if cache_dtype not in _QSA_CACHE_DTYPES:
            raise NotImplementedError(
                "Qwen4Exp QSA requires a BF16, FP8-e4m3, or Octave main KV cache"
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

        mm_config = model_config.multimodal_config
        text_only = mm_config is None or mm_config.language_model_only
        self.use_fused_qk_norm_rope_gate = (
            self.attn_output_gate
            and getattr(self.rotary_emb, "is_neox_style", False)
            and current_platform.is_cuda()
            and text_only
        )

        self.layer_name = f"{prefix}.attn"
        self.attn_type = AttentionType.DECODER
        self.kv_cache_dtype = cache_dtype
        self.kv_cache_torch_dtype = kv_cache_dtype_str_to_dtype(
            self.kv_cache_dtype, model_config
        )
        if (
            self.kv_cache_dtype not in _QSA_CACHE_DTYPES
            and self.kv_cache_torch_dtype not in _QSA_DTYPES
        ):
            raise NotImplementedError(
                "Qwen4Exp QSA requires a BF16, FP16, FP8-e4m3, or Octave main KV cache"
            )
        self.kv_sharing_target_layer_name = None
        self.kv_cache = torch.tensor([])
        set_default_quant_scales(self, register_buffer=True)

        self.attn_backend = Qwen4ExpQSABackend
        self.impl: Qwen4ExpQSAImpl = Qwen4ExpQSAImpl(  # type: ignore[assignment]
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
            self.kv_cache_dtype,
            model_dtype=model_config.dtype,
        )
        self.indexer = QSAIndexer(
            vllm_config=vllm_config,
            config=config,
            layer_id=layer_id,
            rotary_emb=self.rotary_emb,
            quant_config=quant_config,
            prefix=f"{prefix}.indexer",
        )
        # The fused prepare writes bf16 or platform-fp8 K/V; an Octave cache
        # is packed by do_kv_cache_update instead.
        self.use_fused_qsa_prepare = (
            self.attn_output_gate
            and self.indexer.use_fused_pre_indexer
            and self.head_dim & (self.head_dim - 1) == 0
            and self.kv_cache_dtype not in _OCTAVE_CACHE_DTYPES
        )
        self.max_decode_query_len = max_decode_query_len(vllm_config)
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

    def process_weights_after_loading(self) -> None:
        self._k_scale_float = self._k_scale.item()
        self._v_scale_float = self._v_scale.item()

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

    @eager_break_during_capture
    def _run_qsa(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        query: torch.Tensor | None,
        key: torch.Tensor | None,
        value: torch.Tensor | None,
        output: torch.Tensor,
        qkv: torch.Tensor | None = None,
        gate: torch.Tensor | None = None,
    ) -> None:
        # query/key/value are None when the fused prepare runs inside the
        # indexer launch, which then writes the gate into ``gate``.
        metadata = get_forward_context().attn_metadata
        if isinstance(metadata, list):
            metadata = metadata[0]
        if not isinstance(metadata, dict):
            output.zero_()
            if gate is not None:
                gate.zero_()
            return
        main_metadata = cast(Qwen4ExpQSAMetadata, metadata[self.layer_name])
        if self.kv_cache.numel() == 0:
            raise RuntimeError("QSA main K/V cache is not bound")

        num_tokens = main_metadata.num_actual_tokens
        indexer_metadata = cast(
            QSAIndexerMetadata,
            metadata[self.indexer.raw_key_cache.prefix],
        )
        # A row sees min(position + 1, seq_len) // ratio complete groups; up to
        # output_width tokens top-k keeps all of them, so every row selects
        # all keys at or before it. Only steps with a query longer than any
        # decode or verify request take this path: FULL CUDA graphs capture
        # decode steps only, which take the sparse path, and piecewise graphs
        # rerun this method on every replay, so the choice follows each step.
        dense = (
            self.impl.dense_prefill
            and indexer_metadata.max_query_len > self.max_decode_query_len
            and indexer_metadata.max_seq_len <= self.indexer.output_width
        )
        selected, main_outputs = self.indexer(
            hidden_states,
            positions,
            self.topk_indices_buffer[:num_tokens],
            attn=self,
            qkv=qkv,
            slot_mapping=main_metadata.slot_mapping,
            gate_out=gate,
            skip_scoring=dense and not self.reuses_topk_indices,
        )
        if selected.shape != (
            num_tokens,
            self.indexer.output_width,
        ):
            raise RuntimeError("QSA indexer returned an invalid selection shape")
        impl = self.impl
        if main_outputs is None:
            assert key is not None and value is not None
            # Shadow rows use the same logical positions as the selected KV
            # indices. Multimodal RoPE coordinates can differ from them.
            impl.do_kv_cache_update(
                self,
                key,
                value,
                self.kv_cache,
                main_metadata.slot_mapping,
                positions=indexer_metadata.logical_positions,
            )
        else:
            query, _ = main_outputs
            # The gate is applied to every row outside this op; padded rows
            # must stay finite so they keep the zero output forward gives.
            assert gate is not None
            gate[num_tokens:].zero_()
        assert query is not None
        if dense:
            output[num_tokens:].zero_()
            impl.forward_dense(
                self,
                query[:num_tokens],
                self.kv_cache,
                output[:num_tokens],
                block_table=main_metadata.block_table,
                query_start_loc=indexer_metadata.query_start_loc,
                max_query_len=indexer_metadata.max_query_len,
                seq_lens=indexer_metadata.seq_lens,
                max_seq_len=indexer_metadata.max_seq_len,
            )
            return
        impl.forward(
            self,
            query,
            self.kv_cache,
            main_metadata,
            output,
            token_to_req=indexer_metadata.token_to_req,
        )

    def attend_gated(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The fused-prepare path up to the output gate: (attention output, gate
        logits), both [tokens, heads * head_dim]; forward applies
        o_proj(output * sigmoid(gate))."""
        assert self.use_fused_qsa_prepare
        qkv, _ = self.qkv_proj(hidden_states)
        num_tokens = hidden_states.shape[0]
        # Norm/RoPE/gate and the K/V cache write happen inside the QSA run.
        attn_output = qkv.new_empty(num_tokens, self.num_heads, self.head_dim)
        gate = torch.empty_like(attn_output)
        self._run_qsa(
            hidden_states,
            positions,
            None,
            None,
            None,
            attn_output,
            qkv=qkv,
            gate=gate,
        )
        return attn_output.view(num_tokens, -1), gate.view(num_tokens, -1)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        if self.use_fused_qsa_prepare:
            flat_output, gate = self.attend_gated(positions, hidden_states)
            output, _ = self.o_proj(flat_output * torch.sigmoid(gate))
            return output
        qkv, _ = self.qkv_proj(hidden_states)
        num_tokens = hidden_states.shape[0]

        q, k, v, gate = self._project_qkv_gate(qkv, positions)
        query = q.view(num_tokens, self.num_heads, self.head_dim)
        key = k.view(num_tokens, self.num_kv_heads, self.head_dim)
        value = v.view(num_tokens, self.num_kv_heads, self.head_dim)
        attn_output = torch.empty_like(query)
        self._run_qsa(hidden_states, positions, query, key, value, attn_output)
        flat_output = attn_output.view(num_tokens, -1)
        if gate is not None:
            flat_output = flat_output * torch.sigmoid(gate)
        output, _ = self.o_proj(flat_output)
        return output


__all__ = [
    "QSAIndexer",
    "Qwen4ExpQSAAttention",
    "Qwen4ExpQSABackend",
    "Qwen4ExpQSAImpl",
]
