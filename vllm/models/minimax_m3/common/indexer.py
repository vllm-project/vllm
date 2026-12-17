# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""MiniMax M3 lightning indexer: side cache, metadata, and impl.

The indexer scores KV blocks with the index heads and selects the top-k blocks
(plus fixed init/local blocks) that the main block-sparse attention
(`sparse_attention.py`) then attends to. It owns its own side cache
(`MiniMaxM3IndexerCache`, one index-key vector per token), metadata, and
metadata builder, mirroring how DeepSeek V4 keeps the indexer separate from the
main attention.

`MiniMaxM3Indexer` is the `nn.Module` the attention layer holds (like
`DeepseekV4Indexer`); it picks a kernel impl in `__init__` (via
`select_indexer_impl_cls`) and delegates `forward` to it.
"""

from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import nn

from vllm.config import CacheConfig, VllmConfig, get_current_vllm_config
from vllm.config.attention import IndexerKVDType
from vllm.config.cache import CacheDType
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.platforms import current_platform
from vllm.utils.math_utils import cdiv, round_up

if current_platform.is_rocm():
    from vllm.models.minimax_m3.amd.ops.index_topk import (
        minimax_m3_index_decode,
        minimax_m3_index_score,
        minimax_m3_index_topk,
    )
else:
    from vllm.models.minimax_m3.common.ops.index_topk import (
        minimax_m3_index_decode,
        minimax_m3_index_score,
        minimax_m3_index_topk,
    )

from vllm.models.minimax_m3.common.varlen_decode import (
    VarlenDecodeBuilderMixin,
    build_decode_query_layout,
    make_token_to_req_buffer,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionMetadata,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.utils import split_decodes_and_prefills
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayerConfig,
    MLAAttentionSpec,
    SparseCacheRole,
)

logger = init_logger(__name__)


class MiniMaxM3IndexerBackend(AttentionBackend):
    """Indexer side-cache backend (key-only)."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16, torch.float16]
    # bf16 today; mirrors the main backend to keep spec validation permissive.
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "fp8_e5m2",
    ]

    @staticmethod
    def get_name() -> str:
        return "MINIMAX_M3_SPARSE_INDEXER"

    @staticmethod
    def get_impl_cls() -> type["MiniMaxM3IndexerImpl"]:
        # Concrete impl chosen by select_indexer_impl_cls; base for introspection.
        return MiniMaxM3IndexerImpl

    @staticmethod
    def get_builder_cls() -> type["MiniMaxM3IndexerMetadataBuilder"]:
        return MiniMaxM3IndexerTritonMetadataBuilder

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [128]

    @classmethod
    def supports_device_cpu_query_lens_mismatch(cls) -> bool:
        # Only builders with ragged decode kernels read per-request query
        # lengths from the device; the others assume uniform rows.
        return (
            super().supports_device_cpu_query_lens_mismatch()
            and cls.get_builder_cls().supports_varlen_decode()
        )

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [128]

    @classmethod
    def is_sparse(cls) -> bool:
        return True


class MiniMaxM3IndexerCache(nn.Module, AttentionLayerBase):
    """Side KV cache for the indexer's per-token index keys (key-only).

    Registers itself in the static forward context so the KV-cache manager
    allocates it (like `DeepseekV32IndexerCache`).
    """

    def __init__(
        self,
        head_dim: int,
        prefix: str,
        cache_config: CacheConfig | None = None,
        indexer_kv_dtype: IndexerKVDType | str = "bf16",
        backend_cls: type[AttentionBackend] = MiniMaxM3IndexerBackend,
    ) -> None:
        super().__init__()
        # Per-token storage width in elements of ``dtype``.
        self.head_size = head_dim
        if indexer_kv_dtype in ("fp8", "fp8_e4m3"):
            cache_dtype = query_dtype = current_platform.fp8_dtype()
        elif indexer_kv_dtype == "bf16":
            cache_dtype = query_dtype = torch.bfloat16
        elif indexer_kv_dtype == "nvfp4":
            # Packed NVFP4 pages scored by the MSA Q8KV4 indexer with e4m3 Q.
            cache_dtype, query_dtype = torch.uint8, torch.float8_e4m3fn
            self.head_size = head_dim // 2 + head_dim // 16
        else:
            raise NotImplementedError(
                f"indexer_kv_dtype={indexer_kv_dtype!r} is not supported by the "
                "MiniMax M3 indexer cache (only 'bf16', 'fp8'/'fp8_e4m3' or "
                "'nvfp4')."
            )
        self.kv_cache = torch.tensor([])
        self.head_dim = head_dim
        self.indexer_kv_dtype = indexer_kv_dtype
        # TP ranks that split the pages (`AttentionSpec.owned_block_world`),
        # set by an impl that scores only its rank's blocks.
        self.owned_block_world = 1
        self._owned_block_stride = 0
        # Side-cache storage dtype: bf16, e4m3 for the fp8 score path, or uint8
        # for packed NVFP4.
        self.dtype = cache_dtype
        # Index-query dtype the fused qk-norm/rope kernel emits.
        self.query_dtype = query_dtype
        self.prefix = prefix
        self.cache_config = cache_config
        # Impl-chosen backend -> each impl gets its own builder (get_attn_backend).
        self.backend_cls = backend_cls
        compilation_config = get_current_vllm_config().compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        if self.owned_block_world > 1:
            kv_cache = self._owned_pages(kv_cache)
        # [B, H=1, N, C] -> [B, N, C]
        self.kv_cache = kv_cache.squeeze(1)

    def _owned_pages(self, kv_cache: torch.Tensor) -> torch.Tensor:
        """The layer's allocation, `[B, 1, N, C / world]` with padded pages,
        as this rank's whole pages, `[slots, 1, N, C]` (block `b` at slot
        `b // world`)."""
        num_blocks, _, block_size, _ = kv_cache.shape
        stride = kv_cache.stride(0) * kv_cache.element_size()
        if stride != self._owned_block_stride:
            raise ValueError(
                f"{self.prefix}: a block-owned index cache needs its pages back "
                f"to back (block stride {self._owned_block_stride}B, got "
                f"{stride}B), which needs a layer-major KV cache layout such as "
                "LBNHC or LBHNC."
            )
        row = self.head_size * self.dtype.itemsize
        page = block_size * row
        # Below the blocks of one max-length request (the memory profiling
        # run's pool) a rank's last page may not fit; serving pools hold more.
        slots = min(
            cdiv(num_blocks, self.owned_block_world), num_blocks * stride // page
        )
        return torch.as_strided(
            kv_cache,
            (slots, 1, block_size, row),
            (page, page, row, 1),
            kv_cache.storage_offset(),
        )

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        block_size = vllm_config.cache_config.block_size
        world = self.owned_block_world
        row = self.head_size * self.dtype.itemsize
        owned = {}
        if world > 1:
            # A rank's last page can need up to (world - 1) / world of a page
            # beyond its share, so a pool of one max-length request's blocks
            # pads each page by its part of that.
            min_blocks = cdiv(vllm_config.model_config.max_model_len, block_size)
            pad = cdiv(block_size * row * (world - 1), world * min_blocks)
            self._owned_block_stride = block_size * row // world + round_up(pad, 16)
            owned = dict(
                state_content_bytes=row // world,
                page_size_padded=self._owned_block_stride,
                owned_block_world=world,
            )
        # Key-only: MLAAttentionSpec budgets one vector/token (not 2x for K+V).
        spec = MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=self.head_size,
            dtype=self.dtype,
            cache_role=SparseCacheRole.INDEXER,
            **owned,
        )
        return FullAttentionManager.layer_config(spec)

    def forward(self) -> None: ...

    def get_attn_backend(self) -> type[AttentionBackend]:
        return self.backend_cls


@dataclass(slots=True)
class MiniMaxM3IndexerPrefillMetadata:
    """Per-prefill index-scoring state."""

    cu_seqlens_q: torch.Tensor  # [num_prefills + 1] int32, rebased to 0
    seq_lens: torch.Tensor  # [num_prefills] int32, total KV lengths
    context_lens: torch.Tensor  # [num_prefills] int32 (cached/context tokens)
    block_table: torch.Tensor
    max_query_len: int
    max_seq_len: int


@dataclass(slots=True)
class MiniMaxM3IndexerDecodeMetadata:
    """Per-decode state (cudagraph-safe). `decode_query_len` is the uniform
    per-request query length (1, or 1 + num_speculative_tokens); it is 0 for
    a ragged batch, whose query lengths come from `query_start_loc`."""

    seq_lens: torch.Tensor  # [num_decodes] int32
    block_table: torch.Tensor
    max_seq_len: int
    decode_query_len: int
    max_decode_query_len: int
    query_start_loc: torch.Tensor | None = None
    token_to_req_indices: torch.Tensor | None = None


@dataclass
class MiniMaxM3IndexerMetadata(AttentionMetadata):
    """Indexer metadata, split into prefill and decode sub-metadata."""

    seq_lens: torch.Tensor
    max_seq_len: int
    slot_mapping: torch.Tensor

    num_actual_tokens: int  # total query tokens (decode-first batch)

    # Split counts; identical to the main metadata's (same reorder threshold).
    num_decodes: int
    num_decode_tokens: int
    num_prefills: int
    num_prefill_tokens: int

    prefill: MiniMaxM3IndexerPrefillMetadata | None = None
    decode: MiniMaxM3IndexerDecodeMetadata | None = None


class MiniMaxM3IndexerMetadataBuilder(
    VarlenDecodeBuilderMixin, AttentionMetadataBuilder[MiniMaxM3IndexerMetadata]
):
    """Abstract base: shared setup only. The Triton and MSA builders are
    parallel subclasses that each own their full `build` (no shared code)."""

    # Full cudagraphs for uniform decode batches (incl. spec-decode verify).
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    # Raised to 1 + num_speculative_tokens by _init_reorder_batch_threshold when
    # spec decode is on; matches the main builder so the splits agree.
    reorder_batch_threshold: int = 1

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        hf_config = vllm_config.model_config.hf_config
        text_config = getattr(hf_config, "text_config", hf_config)
        # Index-query head count from model config (cache spec has 1 vec/token).
        total_index_heads = text_config.index_n_heads
        tp_size = get_tensor_model_parallel_world_size()
        if total_index_heads >= tp_size:
            assert total_index_heads % tp_size == 0
        else:
            assert tp_size % total_index_heads == 0
        self.num_index_heads = max(1, total_index_heads // tp_size)
        self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)
        assert self.reorder_batch_threshold is not None
        self.max_decode_query_len = self.reorder_batch_threshold

        # Stable context-length buffer for decode cudagraph replays.
        self.context_len_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            dtype=torch.int32,
            device=device,
        )
        # Stable per-token causal page-count buffer for decode cudagraph replays
        # (consumed by the MSA top-k path's sparse_topk_select num_valid_pages).
        self.num_valid_pages_buffer = torch.empty(
            vllm_config.scheduler_config.max_num_batched_tokens,
            dtype=torch.int32,
            device=device,
        )
        self.varlen_decode = self._use_varlen_decode(vllm_config)
        self.token_to_req_buffer = make_token_to_req_buffer(
            vllm_config, device, self.varlen_decode
        )


class MiniMaxM3IndexerTritonMetadataBuilder(MiniMaxM3IndexerMetadataBuilder):
    """Triton indexer metadata: no SM100 fmha_sm100 plan."""

    @classmethod
    def supports_varlen_decode(cls) -> bool:
        return current_platform.is_rocm()

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> MiniMaxM3IndexerMetadata:
        num_reqs = common_attn_metadata.num_reqs
        num_tokens = common_attn_metadata.num_actual_tokens
        query_start_loc = common_attn_metadata.query_start_loc
        seq_lens = common_attn_metadata.seq_lens
        block_table = common_attn_metadata.block_table_tensor

        num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
            split_decodes_and_prefills(
                common_attn_metadata,
                decode_threshold=self.reorder_batch_threshold,
                require_uniform=not self.varlen_decode,
            )
        )
        assert num_decodes + num_prefills == num_reqs
        assert num_decode_tokens + num_prefill_tokens == num_tokens

        # Decode-first batch: context lengths into the stable cudagraph buffer.
        context_lens = self.context_len_buffer[:num_reqs]
        context_lens.copy_(
            common_attn_metadata.compute_num_computed_tokens(), non_blocking=True
        )

        prefill_metadata: MiniMaxM3IndexerPrefillMetadata | None = None
        if num_prefills > 0:
            prefill_metadata = MiniMaxM3IndexerPrefillMetadata(
                cu_seqlens_q=(query_start_loc[num_decodes:] - num_decode_tokens).to(
                    torch.int32
                ),
                seq_lens=seq_lens[num_decodes:],
                context_lens=context_lens[num_decodes:],
                block_table=block_table[num_decodes:],
                max_query_len=common_attn_metadata.max_query_len,
                max_seq_len=common_attn_metadata.max_seq_len,
            )

        decode_metadata: MiniMaxM3IndexerDecodeMetadata | None = None
        if num_decodes > 0:
            decode_query_len, decode_qsl, token_to_req = build_decode_query_layout(
                common_attn_metadata,
                query_start_loc,
                num_decodes,
                num_decode_tokens,
                self.token_to_req_buffer,
                self.varlen_decode,
            )
            decode_metadata = MiniMaxM3IndexerDecodeMetadata(
                seq_lens=seq_lens[:num_decodes],
                block_table=block_table[:num_decodes],
                max_seq_len=common_attn_metadata.max_seq_len,
                decode_query_len=decode_query_len,
                max_decode_query_len=self.max_decode_query_len,
                query_start_loc=decode_qsl,
                token_to_req_indices=token_to_req,
            )

        return MiniMaxM3IndexerMetadata(
            seq_lens=seq_lens,
            max_seq_len=common_attn_metadata.max_seq_len,
            slot_mapping=common_attn_metadata.slot_mapping,
            num_actual_tokens=num_tokens,
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            num_prefills=num_prefills,
            num_prefill_tokens=num_prefill_tokens,
            prefill=prefill_metadata,
            decode=decode_metadata,
        )


class MiniMaxM3IndexerImpl(nn.Module):
    """Abstract base for the indexer kernel impls.

    Each impl owns its side cache and reports its backend via
    `indexer_backend_cls` (so each gets its own builder). The Triton and MSA
    subclasses each own a full `forward` returning `(decode_topk,
    prefill_topk)` -- no shared forward code.
    """

    # Set by each impl so the side cache reports the matching backend + builder.
    indexer_backend_cls: ClassVar[type[AttentionBackend]] = MiniMaxM3IndexerBackend

    def __init__(
        self,
        *,
        num_kv_heads: int,
        scale: float,
        topk_blocks: int,
        sparse_block_size: int,
        num_index_heads: int,
        index_head_dim: int,
        prefix: str,
        init_blocks: int = 0,
        local_blocks: int = 0,
        score_type: str = "max",
        cache_config: CacheConfig | None = None,
        indexer_kv_dtype: IndexerKVDType | str = "bf16",
        topk_indices_buffer: torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.num_kv_heads = num_kv_heads
        self.scale = scale
        self.topk_blocks = topk_blocks
        self.block_size = sparse_block_size
        self.init_blocks = init_blocks
        self.local_blocks = local_blocks
        self.score_type = score_type
        self.num_index_heads = num_index_heads
        self.index_head_dim = index_head_dim
        self.indexer_kv_dtype = indexer_kv_dtype
        # Shared, stable-address top-k output buffer (set by the model for the
        # cudagraph-safe MSA impl); None -> impl allocates fresh (eager).
        self.topk_indices_buffer = topk_indices_buffer
        topk_completion_counter = None
        if current_platform.is_rocm() and topk_indices_buffer is not None:
            topk_completion_counter = torch.zeros(
                topk_indices_buffer.shape[:2],
                dtype=torch.int32,
                device=topk_indices_buffer.device,
            )
        self.register_buffer(
            "topk_completion_counter",
            topk_completion_counter,
            persistent=False,
        )
        # Owns the side cache (registers itself in the static forward context).
        self.index_cache = MiniMaxM3IndexerCache(
            head_dim=index_head_dim,
            prefix=f"{prefix}.index_cache",
            cache_config=cache_config,
            indexer_kv_dtype=indexer_kv_dtype,
            backend_cls=type(self).indexer_backend_cls,
        )

    def reserve_workspace(self) -> None:
        """Reserve the workspace-manager scratch `forward` needs; called from
        the memory-profiling run, which skips `forward`."""
        return

    def forward(
        self,
        index_query: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Return `(decode_topk, prefill_topk)`; implemented per kernel impl."""
        raise NotImplementedError


class MiniMaxM3IndexerTritonImpl(MiniMaxM3IndexerImpl):
    """Triton indexer score + top-k for both prefill and decode."""

    def forward(
        self,
        index_query: torch.Tensor,
        *,
        attention_block_table: torch.Tensor | None = None,
        sparse_block_table_out: torch.Tensor | None = None,
        sparse_context_lens_out: torch.Tensor | None = None,
        block_page_stride: int | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        attn_metadata = get_forward_context().attn_metadata
        if not isinstance(attn_metadata, dict):
            return None, None  # profiling run; caches unbound
        index_md = attn_metadata[self.index_cache.prefix]
        assert isinstance(index_md, MiniMaxM3IndexerMetadata)
        num_tokens = index_md.num_actual_tokens
        nd = index_md.num_decode_tokens
        iq = index_query[:num_tokens].view(
            -1, self.num_index_heads, self.index_head_dim
        )
        kv = self.index_cache.kv_cache

        # Both sides write into the single shared persistent topk_indices_buffer
        # (decode at [:, :nd], prefill at [:, nd:]) and return views into it; the
        # kernels' out= writes out[:, :total_q]. None -> allocate fresh.
        buf = self.topk_indices_buffer
        buf_htk = (
            buf if buf is None or current_platform.is_rocm() else buf.transpose(0, 1)
        )
        decode_topk: torch.Tensor | None = None
        prefill_topk: torch.Tensor | None = None
        if index_md.num_decodes > 0:
            d = index_md.decode
            assert d is not None
            fused_sparse_kwargs = {}
            if attention_block_table is not None:
                fused_sparse_kwargs = {
                    "attention_block_table": attention_block_table,
                    "sparse_block_table_out": sparse_block_table_out,
                    "sparse_context_lens_out": sparse_context_lens_out,
                    "block_page_stride": block_page_stride,
                }
            decode_backend_kwargs = {}
            if current_platform.is_rocm():
                decode_backend_kwargs["completion_counter"] = (
                    self.topk_completion_counter
                )
            decode_topk = minimax_m3_index_decode(
                iq[:nd],
                kv,
                d.block_table,
                d.seq_lens,
                d.max_seq_len,
                self.topk_blocks,
                self.init_blocks,
                self.local_blocks,
                self.num_kv_heads,
                d.decode_query_len,
                d.max_decode_query_len,
                out=buf_htk,
                **fused_sparse_kwargs,
                **decode_backend_kwargs,
                **(
                    {}
                    if d.query_start_loc is None
                    else {
                        "query_start_loc": d.query_start_loc,
                        "token_to_req_indices": d.token_to_req_indices,
                    }
                ),
            )
        if index_md.num_prefills > 0:
            p = index_md.prefill
            assert p is not None
            score = minimax_m3_index_score(
                iq[nd:],
                kv,
                p.block_table,
                p.cu_seqlens_q,
                p.seq_lens,
                p.context_lens,
                p.max_query_len,
                p.max_seq_len,
                self.num_kv_heads,
            )
            prefill_topk = minimax_m3_index_topk(
                score,
                p.cu_seqlens_q,
                p.context_lens,
                p.max_query_len,
                self.topk_blocks,
                self.init_blocks,
                self.local_blocks,
                out=buf_htk[:, nd:, :] if buf_htk is not None else None,
            )
        return decode_topk, prefill_topk


def select_indexer_impl_cls(
    *,
    topk_blocks: int,
    indexer_kv_dtype: IndexerKVDType | str = "bf16",
    use_flashinfer_msa: bool = False,
) -> type[MiniMaxM3IndexerImpl]:
    """Pick the indexer impl off the platform, top-k count, and cache dtype.

    On Blackwell (SM100) with `topk_blocks == 16` (the only width fmha_sm100's
    `sparse_topk_select` kernel supports), the fmha_sm100 score + top-k path is
    used for both bf16 and fp8 index caches. An nvfp4 index cache uses the MSA
    Q8KV4/Q8KV8 paged indexers (SM100/SM103/SM107 only). On SM90 and SM120/SM121, the
    flashinfer.msa_ops impl is used when the caller passes the
    `minimax_m3_use_flashinfer_msa` verdict. Everything else falls back to
    the Triton indexer, with fp8 restricted to CUDA platforms that advertise fp8
    support and to ROCm gfx942 (MI300-series, CDNA3). gfx950 (MI350-series)
    takes the fp8 path through the AITER indexer instead, so this fallback
    stays bf16-only there.
    """
    if get_current_vllm_config().attention_config.minimax_m3_indexer_cp:
        # AttentionConfig already rejects non-bf16 index caches; platform and
        # TP size are only known here.
        tp_size = get_tensor_model_parallel_world_size()
        if not current_platform.is_rocm() or tp_size < 2:
            raise ValueError(
                "attention_config.minimax_m3_indexer_cp requires ROCm with "
                f"tensor_parallel_size > 1 (got tensor_parallel_size={tp_size})"
            )
        if indexer_kv_dtype != "bf16":
            raise ValueError(
                "attention_config.minimax_m3_indexer_cp requires a bf16 index "
                f"cache, got indexer_kv_dtype={indexer_kv_dtype!r}"
            )
        # The CP impl reuses the Triton builder, which emits ragged decode
        # metadata under adaptive verification; CP decode scores uniform rows.
        spec_config = get_current_vllm_config().speculative_config
        if spec_config is not None and spec_config.enable_adaptive_verification:
            raise ValueError(
                "attention_config.minimax_m3_indexer_cp does not support adaptive "
                "verification. Pass enable_adaptive_verification=false in the "
                "speculative config, or disable minimax_m3_indexer_cp."
            )
        from vllm.models.minimax_m3.amd.indexer_context_parallel import (
            MiniMaxM3IndexerTritonCPImpl,
        )

        logger.info_once(
            "MiniMax M3 indexer: selected Triton CP (context-parallel, ROCm) "
            "[topk_blocks=%d, tp=%d]",
            topk_blocks,
            tp_size,
        )
        return MiniMaxM3IndexerTritonCPImpl
    if indexer_kv_dtype == "mxfp4":
        raise NotImplementedError(
            "indexer_kv_dtype='mxfp4' is not supported by the MiniMax M3 indexer."
        )
    is_cuda = current_platform.is_cuda()
    is_fp8 = indexer_kv_dtype in ("fp8", "fp8_e4m3")
    if is_fp8:
        if current_platform.is_rocm():
            from vllm.platforms.rocm import on_gfx942

            fp8_ok = on_gfx942()
        else:
            fp8_ok = is_cuda and current_platform.supports_fp8()
        if not fp8_ok:
            raise NotImplementedError(
                f"indexer_kv_dtype={indexer_kv_dtype!r} requires CUDA fp8 "
                "support or ROCm gfx942 for the Triton indexer. ROCm gfx950 "
                "supports fp8 through the AITER MSA indexer."
            )
    is_sm100 = is_cuda and current_platform.is_device_capability_family(100)
    if indexer_kv_dtype == "nvfp4":
        if not (
            is_cuda
            and (
                current_platform.is_device_capability(100)
                or current_platform.is_device_capability(103)
                or current_platform.is_device_capability(107)
            )
        ):
            raise NotImplementedError(
                "indexer_kv_dtype='nvfp4' requires an SM100, SM103 or SM107 GPU."
            )
        from vllm.models.minimax_m3.nvidia.indexer_nvfp4 import (
            MiniMaxM3IndexerNvfp4Impl,
        )

        logger.info_once(
            "MiniMax M3 indexer: selected NVFP4 (MSA Q8KV4 decode, Q8KV8 prefill) "
            "[topk_blocks=%d]",
            topk_blocks,
        )
        return MiniMaxM3IndexerNvfp4Impl
    use_msa = (
        is_sm100
        and topk_blocks == 16
        and indexer_kv_dtype in ("bf16", "fp8", "fp8_e4m3")
    )
    if use_msa:
        # Lazy import so AMD / non-SM100 never import fmha_sm100.
        from vllm.models.minimax_m3.nvidia.indexer_msa import (
            MiniMaxM3IndexerMSAImpl,
        )

        logger.info_once(
            "MiniMax M3 indexer: selected MSA (fmha_sm100 score + top-k) "
            "[topk_blocks=%d, indexer_kv_dtype=%s]",
            topk_blocks,
            indexer_kv_dtype,
        )
        return MiniMaxM3IndexerMSAImpl
    if use_flashinfer_msa:
        # Lazy import so unsupported / flashinfer-less setups never import it.
        from vllm.models.minimax_m3.nvidia.indexer_flashinfer import (
            MiniMaxM3IndexerFlashInferImpl,
        )

        logger.info_once(
            "MiniMax M3 indexer: selected FlashInfer MSA (proxy score + top-k) "
            "[topk_blocks=%d, indexer_kv_dtype=%s]",
            topk_blocks,
            indexer_kv_dtype,
        )
        return MiniMaxM3IndexerFlashInferImpl
    if indexer_kv_dtype not in ("bf16", "fp8", "fp8_e4m3"):
        raise NotImplementedError(
            f"indexer_kv_dtype={indexer_kv_dtype!r} is not supported by the "
            "Triton indexer impl."
        )
    logger.info_once(
        "MiniMax M3 indexer: selected Triton (no fmha_sm100) "
        "[topk_blocks=%d, indexer_kv_dtype=%s, sm100=%s]",
        topk_blocks,
        indexer_kv_dtype,
        is_sm100,
    )
    return MiniMaxM3IndexerTritonImpl


class MiniMaxM3Indexer(nn.Module):
    """Indexer module held by the attention layer (like `DeepseekV4Indexer`).

    Picks the kernel impl in `__init__` (`select_indexer_impl_cls`) and
    delegates `forward`; exposes the impl's side cache via `index_cache`.
    """

    def __init__(
        self,
        *,
        num_kv_heads: int,
        scale: float,
        topk_blocks: int,
        sparse_block_size: int,
        num_index_heads: int,
        index_head_dim: int,
        prefix: str,
        init_blocks: int = 0,
        local_blocks: int = 0,
        score_type: str = "max",
        cache_config: CacheConfig | None = None,
        indexer_kv_dtype: IndexerKVDType | str = "bf16",
        topk_indices_buffer: torch.Tensor | None = None,
        use_flashinfer_msa: bool = False,
    ) -> None:
        super().__init__()
        impl_cls = select_indexer_impl_cls(
            topk_blocks=topk_blocks,
            indexer_kv_dtype=indexer_kv_dtype,
            use_flashinfer_msa=use_flashinfer_msa,
        )
        self.impl = impl_cls(
            num_kv_heads=num_kv_heads,
            scale=scale,
            topk_blocks=topk_blocks,
            sparse_block_size=sparse_block_size,
            num_index_heads=num_index_heads,
            index_head_dim=index_head_dim,
            prefix=prefix,
            init_blocks=init_blocks,
            local_blocks=local_blocks,
            score_type=score_type,
            cache_config=cache_config,
            indexer_kv_dtype=indexer_kv_dtype,
            topk_indices_buffer=topk_indices_buffer,
        )

    @property
    def index_cache(self) -> MiniMaxM3IndexerCache:
        return self.impl.index_cache

    @property
    def num_index_heads(self) -> int:
        return self.impl.num_index_heads

    def reserve_workspace(self) -> None:
        self.impl.reserve_workspace()

    def forward(
        self,
        index_query: torch.Tensor,
        *,
        attention_block_table: torch.Tensor | None = None,
        sparse_block_table_out: torch.Tensor | None = None,
        sparse_context_lens_out: torch.Tensor | None = None,
        block_page_stride: int | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if attention_block_table is None and all(
            arg is None
            for arg in (
                sparse_block_table_out,
                sparse_context_lens_out,
                block_page_stride,
            )
        ):
            return self.impl(index_query)
        if attention_block_table is None or any(
            arg is None
            for arg in (
                sparse_block_table_out,
                sparse_context_lens_out,
                block_page_stride,
            )
        ):
            raise ValueError(
                "MiniMax-M3 fused decode sparse-table arguments must be "
                "provided together"
            )
        if not current_platform.is_rocm() or not isinstance(
            self.impl, MiniMaxM3IndexerTritonImpl
        ):
            raise ValueError(
                "MiniMax-M3 fused decode sparse-table construction is ROCm-only"
            )
        return self.impl(
            index_query,
            attention_block_table=attention_block_table,
            sparse_block_table_out=sparse_block_table_out,
            sparse_context_lens_out=sparse_context_lens_out,
            block_page_stride=block_page_stride,
        )
