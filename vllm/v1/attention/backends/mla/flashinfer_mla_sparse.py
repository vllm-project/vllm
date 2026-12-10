# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer sparse MLA attention backend."""

import bisect
import functools
import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Protocol

import torch

from vllm import envs
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.config.cache import CacheDType
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    SparseMLACommonImpl,
    SparseMLACommonMetadata,
    SparseMLACommonMetadataBuilder,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.triton_utils import tl, triton
from vllm.utils.flashinfer import (
    has_flashinfer_prims_ts_sparse_mla,
    prims_ts_sparse_mla_format_error,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionLayer,
    AttentionType,
    MLAAttentionImpl,
    MultipleOf,
    max_decode_query_len,
)
from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup
from vllm.v1.attention.backends.mla.sparse_utils import (
    align_blocks_to_rows,
    flat_kv_row_view,
    prepare_sparse_mla_safe_lengths,
)
from vllm.v1.attention.ops.metadata import compute_token_to_req_indices
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec, is_quantized_kv_cache
from vllm.v1.specialized_backend.slots import (
    FLASHINFER_MLA_SPARSE_PREFILL,
    FLASHINFER_MLA_SPARSE_PREFILL_KV_INSERT,
)

if TYPE_CHECKING:
    from vllm.model_executor.models.deepseek_v2 import Indexer


class _PrefillSparseMla(Protocol):
    """A layer's binding of the `register_prefill_impl` slot: a prefill sparse
    MLA kernel for calls of `covers(rows)` query rows. Both forwards return the
    latent [T, H, L] (no LSE) or None for inputs they do not take."""

    min_rows: int

    def covers(self, num_rows: int) -> bool: ...

    def forward_logical(
        self,
        q: torch.Tensor,
        kv_rows: torch.Tensor,
        topk_indices: torch.Tensor,
        req_ids: torch.Tensor,
        block_table: torch.Tensor,
        block_size: int,
        block_stride_rows: int,
        scale: float,
        out_scale: float,
    ) -> torch.Tensor | None: ...

    def forward_physical(
        self,
        q: torch.Tensor,
        kv_rows: torch.Tensor,
        slots: torch.Tensor,
        lengths: torch.Tensor,
        scale: float,
        out_scale: float,
    ) -> torch.Tensor | None: ...


logger = init_logger(__name__)

# CUDA's gridDim.z limit; trtllm-gen MLA decode launches one z-slice per request.
_TRTLLM_GEN_MAX_REQUESTS = 65535


class _FlashInferMLASparseBackendBase(AttentionBackend):
    """Common metadata for concrete FlashInfer sparse MLA backends."""

    # Registration points for a selected specialized backend
    # (vllm/v1/specialized_backend/slots.py). Empty: the stock prefill path.
    @staticmethod
    def register_prefill_impl(impl: Callable[..., Any], *, owner: str) -> None:
        """Install a sparse-MLA prefill attention implementation. Each layer
        calls `impl(layer_impl, vllm_config)` once at construction; it returns
        None for a layer it does not cover (the stock path runs the layer), else
        the layer's binding, kept as `FlashInferMLASparseImpl.prefill_sparse_mla`
        (see `_PrefillSparseMla`)."""
        FLASHINFER_MLA_SPARSE_PREFILL.register(impl, owner=owner)

    @staticmethod
    def register_prefill_kv_insert(impl: Callable[..., Any], *, owner: str) -> None:
        """Install the KV-cache insert of prefill chunks; it returns None for
        chunks it does not cover (the stock insert runs them)."""
        FLASHINFER_MLA_SPARSE_PREFILL_KV_INSERT.register(impl, owner=owner)

    @classmethod
    def supports_hisparse(cls) -> bool:
        return True

    @classmethod
    def warmup(cls, worker: Any) -> None:
        """Load the trtllm-gen cubins of the launch shapes this process's layers
        registered (`flashinfer_sparse_mla_cubin_warmup`); nothing otherwise."""
        warm_trtllm_gen_cubins(getattr(worker, "device", None))

    @staticmethod
    def get_name() -> str:
        return "FLASHINFER_MLA_SPARSE"

    @staticmethod
    def get_builder_cls() -> type["FlashInferMLASparseMetadataBuilder"]:
        return FlashInferMLASparseMetadataBuilder

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        # 576 = 512 NoPE + 64 RoPE (with-rope layout); 512 = 512 NoPE only
        # (no-rope layout, qk_rope_head_dim == 0). Both share D_V = 512 and are
        # served by the TRTLLM-GEN sparse MLA kernel.
        return [512, 576]

    @classmethod
    def is_mla(cls) -> bool:
        return True

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        # The kernels read the rows as pages of their kernel block size.
        (page,) = cls.get_supported_kernel_block_sizes(spec)
        assert isinstance(page, MultipleOf)
        return align_blocks_to_rows(spec, page.base)


class FlashInferMLASparseTRTLLMBackend(_FlashInferMLASparseBackendBase):
    """FlashInfer sparse MLA backend using the TRTLLM-gen launcher."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.float16, torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "float16",
        "bfloat16",
        "fp8",
        "fp8_e4m3",
        "nvfp4_ds_mla",  # prims_ts kernel only
    ]

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [MultipleOf(32)]

    @staticmethod
    def get_impl_cls() -> type[MLAAttentionImpl]:
        return FlashInferMLASparseImpl

    @staticmethod
    def get_builder_cls() -> type["FlashInferMLASparseTRTLLMMetadataBuilder"]:
        return FlashInferMLASparseTRTLLMMetadataBuilder

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major == 10

    @classmethod
    def supports_combination(
        cls,
        head_size: int,
        dtype: torch.dtype,
        kv_cache_dtype: CacheDType | None,
        block_size: int | None,
        use_mla: bool,
        has_sink: bool,
        use_sparse: bool,
        use_mm_prefix: bool,
        device_capability: DeviceCapability,
    ) -> str | None:
        from vllm.config import get_current_vllm_config

        vllm_config = get_current_vllm_config()
        parallel_config = vllm_config.parallel_config
        if (
            parallel_config.prefill_context_parallel_size > 1
            and parallel_config.decode_context_parallel_size > 1
        ):
            return (
                f"{cls.get_name()} does not support combined PCP+DCP; "
                "use FLASHMLA_SPARSE, which gathers each DCP KV shard before "
                "running the rank-local PCP prefill queries"
            )
        if kv_cache_dtype == "fp8_ds_mla":
            return f"{cls.get_name()} SM10 does not support fp8_ds_mla kv-cache dtype"
        if kv_cache_dtype == "nvfp4_ds_mla":
            if vllm_config.kernel_config.flashinfer_sparse_mla_kernel == "trtllm":
                return (
                    f"{cls.get_name()} reads nvfp4_ds_mla only with the prims_ts "
                    "kernel (kernel_config.flashinfer_sparse_mla_kernel=trtllm)"
                )
            if not has_flashinfer_prims_ts_sparse_mla():
                return (
                    f"{cls.get_name()} reads nvfp4_ds_mla with FlashInfer's "
                    "prims_ts sparse MLA decode, which the installed FlashInfer "
                    "lacks (needs a build with flashinfer-ai/flashinfer#7410)"
                )

        # FlashInfer MLA sparse SM10 kernel requires qk_nope_head_dim in [128, 192].
        if vllm_config.model_config is not None:
            hf_text_config = vllm_config.model_config.hf_text_config
            qk_nope_head_dim = hf_text_config.qk_nope_head_dim
            qk_rope_head_dim = hf_text_config.qk_rope_head_dim
            kv_lora_rank = hf_text_config.kv_lora_rank
            if qk_rope_head_dim == 0:
                # Native no-rope MLA: FlashInfer only ships the one shape
                # (nope_mla_dimensions in flashinfer.mla._core).
                if qk_nope_head_dim != 256 or kv_lora_rank != 512:
                    return (
                        "FlashInfer native no-rope MLA requires "
                        "qk_nope_head_dim=256 and kv_lora_rank=512, but got "
                        f"qk_nope_head_dim={qk_nope_head_dim}, "
                        f"kv_lora_rank={kv_lora_rank}"
                    )
            elif qk_nope_head_dim not in [128, 192]:
                return (
                    "FlashInfer MLA Sparse kernel requires qk_nope_head_dim "
                    f"in [128, 192], but got {qk_nope_head_dim}"
                )
            # Check for index_topk which indicates sparse model
            if not hasattr(hf_text_config, "index_topk"):
                return "FlashInfer MLA Sparse requires model with index_topk config"
        return None


class FlashInferMLASparseSM120Backend(_FlashInferMLASparseBackendBase):
    """FlashInfer sparse MLA backend for SM120."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "fp8",
        "fp8_e4m3",
        "fp8_ds_mla",
    ]

    @staticmethod
    def get_name() -> str:
        return "FLASHINFER_MLA_SPARSE_SM120"

    @classmethod
    def supports_hisparse(cls) -> bool:
        return False

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        return [MultipleOf(64)]

    @staticmethod
    def get_impl_cls() -> type[MLAAttentionImpl]:
        from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 import (
            FlashInferMLASparseSM120Impl,
        )

        return FlashInferMLASparseSM120Impl

    @staticmethod
    def get_builder_cls() -> type["FlashInferMLASparseSM120MetadataBuilder"]:
        return FlashInferMLASparseSM120MetadataBuilder

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major == 12

    @classmethod
    def supports_combination(
        cls,
        head_size: int,
        dtype: torch.dtype,
        kv_cache_dtype: CacheDType | None,
        block_size: int | None,
        use_mla: bool,
        has_sink: bool,
        use_sparse: bool,
        use_mm_prefix: bool,
        device_capability: DeviceCapability,
    ) -> str | None:
        from vllm.config import get_current_vllm_config
        from vllm.utils.flashinfer import has_flashinfer_sparse_mla_sm120

        if not has_flashinfer_sparse_mla_sm120():
            return (
                "FLASHINFER_MLA_SPARSE_SM120 requires FlashInfer's "
                "sparse MLA decode API"
            )
        if dtype != torch.bfloat16:
            return "dtype not supported"
        if kv_cache_dtype not in (
            None,
            "auto",
            "fp8",
            "fp8_e4m3",
            "fp8_ds_mla",
        ):
            return "kv_cache_dtype not supported"
        vllm_config = get_current_vllm_config()
        if vllm_config.model_config is not None:
            hf_text_config = vllm_config.model_config.hf_text_config
            index_topk = getattr(hf_text_config, "index_topk", None)
            if index_topk is None:
                return (
                    "FLASHINFER_MLA_SPARSE_SM120 requires a model with "
                    "index_topk config"
                )
            if int(index_topk) != 2048:
                return (
                    "FLASHINFER_MLA_SPARSE_SM120 requires index_topk=2048; "
                    f"got {index_topk}"
                )
        return None


@dataclass
class FlashInferMLASparseMetadata(SparseMLACommonMetadata):
    """Attention metadata for FlashInfer MLA Sparse backend."""


class FlashInferMLASparseMetadataBuilder(
    SparseMLACommonMetadataBuilder[FlashInferMLASparseMetadata]
):
    """Builder for FlashInfer MLA Sparse attention metadata."""

    metadata_cls = FlashInferMLASparseMetadata
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

        num_q_heads = vllm_config.model_config.get_num_attention_heads(
            vllm_config.parallel_config
        )
        threshold = {8: 128, 16: 128, 32: 128, 64: 256, 128: 1024}.get(
            num_q_heads, 1024
        )
        self._init_reorder_batch_threshold(
            threshold,
            supports_spec_as_decode=True,
            supports_dcp_with_varlen=True,
        )


class FlashInferMLASparseSM120MetadataBuilder(FlashInferMLASparseMetadataBuilder):
    """Metadata builder for the SM120 sparse MLA kernel."""

    @classmethod
    def get_varlen_cudagraph_max_query_len(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec: KVCacheSpec,
    ) -> int | None:
        # The SM120 impl runs each query token as its own one-token request, and
        # its per-token request ids come from the device query_start_loc, so
        # variable query lengths per request are graph-safe.
        return max_decode_query_len(vllm_config)


class FlashInferMLASparseTRTLLMMetadataBuilder(FlashInferMLASparseMetadataBuilder):
    """Metadata builder for the SM100 TRT-LLM sparse MLA kernel."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH

    @classmethod
    def get_varlen_cudagraph_max_query_len(
        cls,
        vllm_config: VllmConfig,
        kv_cache_spec: KVCacheSpec,
    ) -> int | None:
        # Decode uses device request boundaries; prefill metadata is not graph-safe.
        return max_decode_query_len(vllm_config)

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self.supports_draft_decode_metadata_update = (
            self.dcp_world_size == 1
            and self.pcp_world_size == 1
            and vllm_config.attention_config.hisparse_config is None
        )

        # trtllm-gen's buffers are baked into CUDA graphs, so they reach their
        # final size before the first forward/capture (no lazy regrow): under
        # DCP the workspace holds the softmax-stats slab, and the multi-CTA KV
        # counters cover every launch. The layers' memory-profile pass
        # (FlashInferMLASparseImpl.reserve_workspace) already allocated them,
        # so the KV cache was sized with them; this is a no-op then. The
        # prims_ts kernel owns its own (small) plan workspaces.
        kv_cache_dtype = (
            getattr(kv_cache_spec, "cache_dtype_str", None)
            or vllm_config.cache_config.cache_dtype
        )
        if not use_prims_ts(vllm_config, kv_cache_dtype):
            reserve_trtllm_gen_buffers(
                vllm_config,
                device,
                self.dcp_world_size,
                dcp_shardq_v2=self.dcp_shardq is not None
                and _shardq_v2_selected(vllm_config),
            )

    def update_draft_decode_metadata(
        self, metadata: FlashInferMLASparseMetadata
    ) -> None:
        num_tokens = metadata.num_decode_tokens
        if num_tokens:
            compute_token_to_req_indices(
                metadata.query_start_loc,
                metadata.req_id_per_token,
                num_tokens,
                num_tokens,
            )


# Global workspace buffer (lazily initialized)
_fi_sparse_workspace: torch.Tensor | None = None
# Shared trtllm-gen multi-CTA KV counters (see _reserve_kv_counters).
_fi_sparse_kv_counters: torch.Tensor | None = None

# trtllm-gen carves a softmax-stats slab from the workspace whenever LSE is
# requested (FlashInfer csrc/trtllm_fmha_kernel_launcher.cu, unchanged from
# v0.6.14 through current main):
#   sizeof(float2) * num_qo_heads * batch_size * round_up(max_q_len, 256)
#   + 1 MiB guard
# forward_mqa always passes q_len == 1, so each (head, token) pair costs
# round_up(1, 256) == 256 slots.
_TRTLLM_GEN_SOFTMAX_STAT_BYTES = 8  # sizeof(float2)
_TRTLLM_GEN_SOFTMAX_SLOTS_PER_TOKEN = 256  # round_up(q_len=1, 256)
_TRTLLM_GEN_SOFTMAX_GUARD_BYTES = 1024 * 1024

# Keep in sync with the VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE default in
# vllm/envs.py.
_DEFAULT_WORKSPACE_BUFFER_SIZE = 394 * 1024 * 1024


def trtllm_gen_query_heads(num_heads: int) -> int:
    """Query heads the trtllm-gen MLA decode runs: it takes no head count strictly
    between 64 and 128 (e.g. 96 gathered under DCP8 at 12 heads per rank), so
    those are zero-padded to 128."""
    return 128 if 64 < num_heads < 128 else num_heads


def compute_trtllm_sparse_mla_workspace_bytes(
    base_workspace_bytes: int,
    dcp_world_size: int,
    num_heads_per_rank: int,
    max_num_batched_tokens: int,
) -> int:
    """Workspace bytes needed by the trtllm-gen sparse MLA decode kernel.

    Under DCP the query is all-gathered across the DCP group in the head dim
    and the kernel is asked for LSE, so trtllm-gen carves the softmax-stats
    slab described above from the workspace before its (batch-independent)
    counter and scratch regions. `base_workspace_bytes` must stay available
    for those regions, so the slab is added on top of it (see #50781).

    Without DCP no LSE is requested, no slab is carved, and the base size is
    returned unchanged. A launch covers at most `_TRTLLM_GEN_MAX_REQUESTS`
    tokens, and launches run in order on one stream, so larger batches reuse
    the same slab.
    """
    if dcp_world_size <= 1:
        return base_workspace_bytes
    softmax_bytes = (
        _TRTLLM_GEN_SOFTMAX_STAT_BYTES
        * trtllm_gen_query_heads(num_heads_per_rank * dcp_world_size)
        * min(max_num_batched_tokens, _TRTLLM_GEN_MAX_REQUESTS)
        * _TRTLLM_GEN_SOFTMAX_SLOTS_PER_TOKEN
        + _TRTLLM_GEN_SOFTMAX_GUARD_BYTES
    )
    return base_workspace_bytes + softmax_bytes


def _required_workspace_bytes(
    dcp_world_size: int,
    num_heads_per_rank: int,
    max_num_batched_tokens: int,
) -> int:
    """Resolve the workspace size, honoring an explicit env override."""
    computed = compute_trtllm_sparse_mla_workspace_bytes(
        _DEFAULT_WORKSPACE_BUFFER_SIZE,
        dcp_world_size,
        num_heads_per_rank,
        max_num_batched_tokens,
    )
    if not envs.is_set("VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE"):
        return computed
    env_bytes = envs.VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE
    if env_bytes < computed:
        logger.warning_once(
            "VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE=%d is below the %d bytes "
            "computed for the sparse MLA workspace with dcp_world_size=%d, "
            "%d heads/rank and max_num_batched_tokens=%d. Respecting the "
            "override, but the trtllm-gen kernel may crash with a workspace "
            "overflow; set VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE=%d or unset "
            "it to use the computed size.",
            env_bytes,
            computed,
            dcp_world_size,
            num_heads_per_rank,
            max_num_batched_tokens,
            computed,
        )
    return env_bytes


def _get_workspace_buffer(
    device: torch.device, min_bytes: int | None = None
) -> torch.Tensor:
    global _fi_sparse_workspace
    required = (
        min_bytes
        if min_bytes is not None
        else envs.VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE
    )
    if _fi_sparse_workspace is None or _fi_sparse_workspace.numel() < required:
        # FlashInfer's CuteDSL MLA-decode tactic requires an int8 workspace;
        # the trtllm-gen path views it as uint8, so int8 is safe for all backends.
        _fi_sparse_workspace = torch.zeros(
            required,
            dtype=torch.int8,
            device=device,
        )
    return _fi_sparse_workspace


# prims_ts: FlashInfer's task-scheduled sparse MLA decode
# (flashinfer.attention.prims_ts.BatchSparseMLADecodePagedTSWrapper), an
# experimental API. Each query row attends its own int32 storage-row indices,
# so it serves decode, MTP verify and sparse prefill rows alike.
_PRIMS_TS_FORMATS = {
    # D576 per-tensor E4M3 rows (NoPE + RoPE); the tensor descale is folded into
    # the softmax and output scales.
    "fp8": "native",
    "fp8_e4m3": "native",
    # Byte-identical to vLLM's nvfp4_ds_mla (352 B: E2M1 NoPE, unscaled E4M3
    # RoPE, E4M3 block scales).
    "nvfp4_ds_mla": "nvfp4.fp8rope",
}
# Rows per prims_ts call. Bounds the query/output of long prefill steps.
_PRIMS_TS_MAX_ROWS = 4096


def use_prims_ts(vllm_config: VllmConfig, kv_cache_dtype: str) -> bool:
    """Whether FLASHINFER_MLA_SPARSE runs this model's sparse MLA on prims_ts.

    "auto" uses prims_ts under DCP when it can run (faster than trtllm-gen
    for per-tensor fp8 prefill and decode on SM100 there) and trtllm-gen
    otherwise, including TP-only (DCP 1). "trtllm" keeps trtllm-gen for
    per-tensor fp8. nvfp4_ds_mla (no trtllm-gen kernel) always uses prims_ts.
    Raises if prims_ts is required but cannot run."""
    kernel = vllm_config.kernel_config.flashinfer_sparse_mla_kernel
    required = kv_cache_dtype == "nvfp4_ds_mla" or kernel == "prims_ts"
    if not required and (
        kernel == "trtllm"
        or vllm_config.parallel_config.decode_context_parallel_size <= 1
    ):
        return False
    reason = _prims_ts_unsupported_reason(vllm_config, kv_cache_dtype)
    if not required:
        return reason is None
    if reason is not None:
        raise ValueError(
            f"FLASHINFER_MLA_SPARSE cannot run the prims_ts kernel: {reason}"
        )
    return True


def _prims_ts_row_buckets(vllm_config: VllmConfig) -> tuple[int, ...]:
    """Row capacities to plan: every CUDA graph size (graph replays keep the
    schedule FlashInfer picks for their exact row count) and the powers of two
    up to the largest call, which serve every other row count."""
    max_rows = min(
        vllm_config.scheduler_config.max_num_batched_tokens, _PRIMS_TS_MAX_ROWS
    )
    sizes = {1 << i for i in range(max_rows.bit_length())} | {max_rows}
    graph_sizes = vllm_config.compilation_config.cudagraph_capture_sizes or ()
    sizes.update(s for s in graph_sizes if s <= max_rows)
    return tuple(sorted(sizes))


def _prims_ts_unsupported_reason(
    vllm_config: VllmConfig, kv_cache_dtype: str
) -> str | None:
    if kv_cache_dtype not in _PRIMS_TS_FORMATS:
        return f"kv-cache dtype {kv_cache_dtype!r} (needs fp8 or nvfp4_ds_mla)"
    text_config = vllm_config.model_config.hf_text_config
    dims = (text_config.kv_lora_rank, text_config.qk_rope_head_dim)
    if dims != (512, 64):
        return f"(kv_lora_rank, qk_rope_head_dim) {dims} (needs (512, 64))"
    if vllm_config.attention_config.hisparse_config is not None:
        return "HiSparse"
    if vllm_config.parallel_config.use_ubatching:
        # The shared plans and workspace serve one stream at a time.
        return "micro-batching (DBO / ubatching)"
    if not current_platform.is_device_capability_family(100):
        return "this GPU (needs SM100 / SM103)"
    if not has_flashinfer_prims_ts_sparse_mla():
        return (
            "the installed FlashInfer has no prims_ts sparse MLA decode "
            "(BatchSparseMLADecodePagedTSWrapper)"
        )
    return prims_ts_sparse_mla_format_error(_PRIMS_TS_FORMATS[kv_cache_dtype])


class _PrimsTSPlans:
    """Planned prims_ts wrappers, shared by all layers.

    A plan fixes FlashInfer's schedule (chosen from its row capacity) and
    compiles that schedule's kernel on first use, which takes seconds. So every
    row capacity of a geometry is planned at once, at startup (from the profile
    run's `reserve_workspace`), and a call runs on the smallest capacity that
    holds its rows: no planning or compilation happens while serving, and the
    plan count stays fixed. Each plan is a packed-query plan of `capacity`
    one-token requests, so its schedule is the one FlashInfer picks for
    `capacity` decode rows; a call with fewer rows passes the matching
    offsets (`qo_indptr` = [0, 1, ..., rows, ..., rows]).

    The sparse MLA layers run one at a time on one stream, so every plan shares
    one workspace. A geometry that needs more workspace replaces it; plans keep
    the buffer they were planned with, so graphs captured with them stay valid.
    """

    def __init__(self) -> None:
        self._plans: dict[tuple, dict[int, tuple[object, torch.Tensor]]] = {}
        self._workspace: torch.Tensor | None = None

    def get(
        self,
        device: torch.device,
        buckets: tuple[int, ...],
        heads: int,
        kv_cache_format: str,
        max_topk: int,
        return_lse: bool,
    ) -> dict[int, tuple[object, torch.Tensor]]:
        """{capacity: (wrapper, qo_indptr of a full call)} for one geometry."""
        key = (device, buckets, heads, kv_cache_format, max_topk, return_lse)
        plans = self._plans.get(key)
        if plans is not None:
            return plans
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "prims_ts sparse MLA was not planned before CUDA graph capture"
            )
        from flashinfer.attention.prims_ts import (
            BatchSparseMLADecodePagedTSWrapper,
            get_prims_ts_sparse_mla_decode_workspace_size,
        )

        kwargs = dict(
            max_topk=max_topk,
            max_q_len=1,
            packed_query=True,
            q_dtype=torch.float8_e4m3fn,
            qk_rope_head_dim=64,
            kv_cache_format=kv_cache_format,
            return_lse=return_lse,
        )
        size = max(
            get_prims_ts_sparse_mla_decode_workspace_size(device, rows, heads, **kwargs)
            for rows in buckets
        )
        if self._workspace is None or self._workspace.numel() < size:
            self._workspace = torch.empty(size, dtype=torch.uint8, device=device)
        plans = {}
        for rows in buckets:
            plan = BatchSparseMLADecodePagedTSWrapper(self._workspace)
            plan.plan(device, rows, heads, **kwargs)
            qo_indptr = torch.arange(rows + 1, dtype=torch.int32, device=device)
            plans[rows] = (plan, qo_indptr)
        self._plans[key] = plans
        return plans


_prims_ts_plans = _PrimsTSPlans()


@functools.cache
def _kv_counter_bytes(num_rows: int, num_heads: int, device: torch.device) -> int:
    from flashinfer.utils import (
        get_device_sm_count,
        get_trtllm_gen_multi_ctas_kv_counter_bytes,
    )

    return get_trtllm_gen_multi_ctas_kv_counter_bytes(
        num_rows, num_heads, get_device_sm_count(device)
    )


def _reserve_kv_counters(device: torch.device, num_rows: int, num_heads: int) -> None:
    """Allocates the zeroed trtllm-gen multi-CTA KV counters for launches of up
    to `num_rows` x `num_heads`, before CUDA graph capture. The kernel
    resets them after each launch, so all layers share them, as they share the
    workspace. Without them FlashInfer zero-allocates counters on every call."""
    global _fi_sparse_kv_counters
    nbytes = _kv_counter_bytes(num_rows, num_heads, device)
    if _fi_sparse_kv_counters is None or _fi_sparse_kv_counters.nbytes < nbytes:
        _fi_sparse_kv_counters = torch.zeros(nbytes, dtype=torch.uint8, device=device)


def trtllm_gen_lse_rows_capacity(workspace_bytes: int, padded_heads: int) -> int:
    """Rows of `padded_heads` query heads whose softmax stats a workspace of
    `workspace_bytes` holds (the inverse of
    `compute_trtllm_sparse_mla_workspace_bytes`)."""
    slab = workspace_bytes - _DEFAULT_WORKSPACE_BUFFER_SIZE
    slab -= _TRTLLM_GEN_SOFTMAX_GUARD_BYTES
    per_row = (
        _TRTLLM_GEN_SOFTMAX_STAT_BYTES
        * padded_heads
        * _TRTLLM_GEN_SOFTMAX_SLOTS_PER_TOKEN
    )
    return max(slab, 0) // per_row


def trtllm_gen_lse_launch_rows(num_rows: int, max_launch_rows: int) -> int:
    """Rows per launch of `num_rows` rows in launches of at most
    `max_launch_rows`: one launch when they fit, else the fewest launches,
    balanced (the last within one row per launch of the others), so there is
    no small tail launch that trtllm-gen would run with another tactic."""
    assert max_launch_rows > 0, max_launch_rows
    if num_rows <= max_launch_rows:
        return max(num_rows, 1)
    launches = -(-num_rows // max_launch_rows)
    return -(-num_rows // launches)


def _shardq_v2_selected(vllm_config: VllmConfig) -> bool:
    return vllm_config.attention_config.dcp_prefill_layout == "shardq_v2"


# The fewest rows the softmax-stats slab of a decode-only instance holds (see
# trtllm_gen_lse_slab_rows): a step past the slab launches in balanced row
# chunks of about half the slab or more (over 480 rows here). At 128 padded
# heads that is over 960 CTAs (2-CTA tiles), past any SM count, so every chunk
# gets the same trtllm-gen tactic as the whole step's single launch (FlashInfer's
# sparse MLA heuristics change the KV split and 2-CTA choices only while rows x
# CTAs per row is below the SM count), and each row's output and LSE are bit for
# bit the single launch's.
_TRTLLM_GEN_LSE_MIN_SLAB_ROWS = 1024


def dcp_path_max_rows(vllm_config: VllmConfig, dcp_shardq_v2: bool) -> int | None:
    """Most rows of one DCP-path MQA pass, or None when unbounded (the stock
    default). Under ShardQ v2 (`dcp_shardq_v2`: its planner runs this layer
    group's steps) the DCP path keeps a ShardQ step's leading decode rows and
    the steps the planner leaves on it (few prefill tokens, padded steps), all
    within `dcp_fallback_max_tokens`, plus dense-MHA steps, whose MQA rows
    (the MLA builder's decode rows, up to max_num_seqs x 1024 at Kimi K3.1's
    heads per rank) MLAAttention runs in row chunks of this many rows. With
    `dcp_path_row_bound` on a decode-only instance: the DCP workspace's tokens
    (`dcp_path_rows_bound`)."""
    from vllm.v1.attention.ops.dcp import dcp_path_rows_bound

    max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
    if dcp_shardq_v2:
        from vllm.v1.attention.ops.dcp_shardq.context import dcp_fallback_max_tokens

        return min(max_tokens, dcp_fallback_max_tokens(vllm_config))
    bound = dcp_path_rows_bound(vllm_config)
    return None if bound is None else min(max_tokens, bound)


def trtllm_gen_lse_slab_rows(vllm_config: VllmConfig, dcp_shardq_v2: bool) -> int:
    """Rows the DCP softmax-stats slab of the shared trtllm-gen workspace holds:
    max_num_batched_tokens (stock), or, with the DCP path's rows bounded
    (`dcp_path_max_rows`), that bound (at least `_TRTLLM_GEN_LSE_MIN_SLAB_ROWS`
    on a decode-only instance, whose CUDA graphs and eager decode steps launch
    at most the DCP workspace's rows). `_forward_mqa_kernel` launches the LSE
    rows of a larger pass in balanced chunks that fit the slab; rows are
    independent."""
    max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
    rows = dcp_path_max_rows(vllm_config, dcp_shardq_v2)
    if rows is None:
        return max_tokens
    if not dcp_shardq_v2:
        rows = max(rows, _TRTLLM_GEN_LSE_MIN_SLAB_ROWS)
    return min(max_tokens, rows)


def reserve_trtllm_gen_buffers(
    vllm_config: VllmConfig,
    device: torch.device,
    dcp_world_size: int,
    dcp_shardq_v2: bool = False,
) -> None:
    """Allocate the shared trtllm-gen workspace and multi-CTA KV counters at
    their final size (both sized from the configuration).

    Called by the layers' memory-profile pass, before the KV cache is sized
    (the profile run skips attention), and again, as a no-op, by the metadata
    builders, which only exist once the KV cache does. Without the first call
    the DCP softmax-stats slab (8 B x padded heads x 256 slots per row, about
    8 GiB per rank at 128 padded heads and 32K tokens) is allocated outside
    the KV budget. The slab holds `trtllm_gen_lse_slab_rows` rows."""
    num_q_heads = vllm_config.model_config.get_num_attention_heads(
        vllm_config.parallel_config
    )
    max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
    if dcp_world_size > 1:
        required = _required_workspace_bytes(
            dcp_world_size,
            num_q_heads,
            trtllm_gen_lse_slab_rows(vllm_config, dcp_shardq_v2),
        )
        if _fi_sparse_workspace is not None and _fi_sparse_workspace.numel() < required:
            logger.warning_once(
                "The trtllm-gen sparse MLA workspace grows from %d to %d bytes "
                "after the memory profile; the KV cache was sized without the "
                "difference.",
                _fi_sparse_workspace.numel(),
                required,
            )
        _get_workspace_buffer(device, required)
    _reserve_kv_counters(
        device, max_tokens, trtllm_gen_query_heads(num_q_heads * dcp_world_size)
    )


def _kv_counters(num_rows: int, num_heads: int) -> dict[str, torch.Tensor]:
    """`multi_ctas_kv_counter_buffer` for one launch when the reserved
    counters cover it; otherwise FlashInfer allocates its own."""
    counters = _fi_sparse_kv_counters
    if counters is None:
        return {}
    if counters.nbytes < _kv_counter_bytes(num_rows, num_heads, counters.device):
        return {}
    return {"multi_ctas_kv_counter_buffer": counters}


def _sm107_specialized_selected(vllm_config: VllmConfig) -> bool:
    from vllm.v1.specialized_backend.selection import (
        SM107_SPECIALIZED,
        selected_backends,
    )

    return SM107_SPECIALIZED in selected_backends(vllm_config).values()


def cubin_warmup_enabled(vllm_config: VllmConfig) -> bool:
    """`KernelConfig.flashinfer_sparse_mla_cubin_warmup`, None resolved: on only
    with a `sm107_specialized` backend selected and max_num_seqs > 1."""
    value = vllm_config.kernel_config.flashinfer_sparse_mla_cubin_warmup
    if value is None:
        return (
            _sm107_specialized_selected(vllm_config)
            and vllm_config.scheduler_config.max_num_seqs > 1
        )
    return bool(value)


@dataclass(frozen=True)
class TrtllmGenCubinShape:
    """One trtllm-gen sparse MLA launch shape, all but its row count.

    FlashInfer picks each `trtllm_batch_decode_with_kv_cache_mla` launch's
    kernel on the host from the launch shape: with the heads, the top-k
    capacity, the SM count and the workspace fixed, from its row count (a
    multi-CTA KV split while rows x CTAs leave SMs idle, its reduction, the Q
    tile and swap-AB form, 2-CTA MMA). It loads that kernel's cubin on first
    use, so a row count the dummy runs never launched loads one inside a step.
    """

    # Query heads the kernel runs (trtllm_gen_query_heads of the real heads).
    num_heads: int
    dtype: torch.dtype
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    # Width of the physical top-k rows (max_seq_len and sparse_mla_top_k).
    topk_capacity: int
    # Native no-rope MLA passes per-row top-k lengths.
    topk_lens: bool
    # With softmax stats (DCP path) or without.
    lse: bool = True


# Shape -> most rows to warm (every count 1..max). Filled by the layers (and by
# a selected specialized backend through register_trtllm_gen_cubin_warmup),
# consumed once by warm_trtllm_gen_cubins.
_trtllm_gen_cubin_warmups: dict[TrtllmGenCubinShape, int] = {}
_trtllm_gen_cubins_warmed: dict[TrtllmGenCubinShape, int] = {}


def register_trtllm_gen_cubin_warmup(shape: TrtllmGenCubinShape, max_rows: int) -> None:
    """Warm the cubins of `shape`'s launches of every row count up to
    `max_rows` at start-up (`_FlashInferMLASparseBackendBase.warmup`)."""
    if max_rows > 0:
        _trtllm_gen_cubin_warmups[shape] = max(
            max_rows, _trtllm_gen_cubin_warmups.get(shape, 0)
        )


def warm_trtllm_gen_cubins(device: torch.device | None = None) -> int:
    """One launch of every registered shape at every row count not yet warmed,
    on dummy inputs (one valid KV row per query row: the kernel choice depends
    on the launch shape, not on the values), through the shared workspace and
    KV counters. LSE launches stop at the workspace's softmax-stats slab:
    `_forward_mqa_kernel` never launches more rows than it holds. Returns the
    number of launches."""
    if not _trtllm_gen_cubin_warmups:
        return 0
    from flashinfer.decode import trtllm_batch_decode_with_kv_cache_mla

    if device is None:
        device = torch.device(
            current_platform.device_type, torch.accelerator.current_device_index()
        )
    workspace = _get_workspace_buffer(device)
    launches = 0
    start_time = time.perf_counter()
    for shape, max_rows in list(_trtllm_gen_cubin_warmups.items()):
        capacity = _TRTLLM_GEN_MAX_REQUESTS
        if shape.lse:
            slab_rows = trtllm_gen_lse_rows_capacity(workspace.numel(), shape.num_heads)
            capacity = min(capacity, slab_rows)
        first = _trtllm_gen_cubins_warmed.get(shape, 0) + 1
        last = min(max_rows, capacity)
        if last < first:
            continue
        head_dim = shape.kv_lora_rank + shape.qk_rope_head_dim
        # One 64-row KV page; every query row attends its first row.
        kv_cache = torch.zeros((1, 1, 64, head_dim), dtype=shape.dtype, device=device)
        query = torch.zeros(
            (last, 1, shape.num_heads, head_dim), dtype=shape.dtype, device=device
        )
        block_tables = torch.zeros(
            (last, 1, shape.topk_capacity), dtype=torch.int32, device=device
        )
        seq_lens = torch.ones(last, dtype=torch.int32, device=device)
        out = torch.empty(
            (last, 1, shape.num_heads, shape.kv_lora_rank),
            dtype=torch.bfloat16,
            device=device,
        )
        lse = (
            torch.empty((last, shape.num_heads), dtype=torch.float32, device=device)
            if shape.lse
            else None
        )
        for num_rows in range(first, last + 1):
            extra_kwargs = _kv_counters(num_rows, shape.num_heads)
            if shape.topk_lens:
                extra_kwargs["sparse_mla_top_k_lens"] = seq_lens[:num_rows]
            if lse is not None:
                extra_kwargs["lse"] = lse[:num_rows]
            trtllm_batch_decode_with_kv_cache_mla(
                query=query[:num_rows],
                kv_cache=kv_cache,
                workspace_buffer=workspace,
                qk_nope_head_dim=shape.qk_nope_head_dim,
                kv_lora_rank=shape.kv_lora_rank,
                qk_rope_head_dim=shape.qk_rope_head_dim,
                block_tables=block_tables[:num_rows],
                seq_lens=seq_lens[:num_rows],
                max_seq_len=shape.topk_capacity,
                out=out[:num_rows],
                bmm1_scale=1.0,
                bmm2_scale=1.0,
                sparse_mla_top_k=shape.topk_capacity,
                return_lse=lse is not None,
                **extra_kwargs,
            )
            launches += 1
        _trtllm_gen_cubins_warmed[shape] = last
        torch.accelerator.synchronize()
        del query, block_tables, seq_lens, out, lse, kv_cache
    if launches:
        logger.info(
            "Warmed FlashInfer trtllm-gen sparse MLA cubins: %d launches in %.1f s",
            launches,
            time.perf_counter() - start_time,
        )
    return launches


@triton.jit
def _pad_query_heads_kernel(
    src_ptr,
    dst_ptr,
    src_row_stride,
    row_words,
    padded_row_words,
    BLOCK: tl.constexpr,
):
    """One query row of 8-byte words, zero-extended to the padded heads."""
    row = tl.program_id(0).to(tl.int64)
    words = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(
        src_ptr + row * src_row_stride + words, mask=words < row_words, other=0
    )
    tl.store(
        dst_ptr + row * padded_row_words + words, value, mask=words < padded_row_words
    )


def _joined_query(q: torch.Tensor | tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
    """The MQA query [T, H, L + R] of `q` (a (latent, RoPE) pair is concatenated;
    a NoPE pair's contiguous latent is used as is)."""
    if not isinstance(q, tuple):
        return q
    ql_nope, q_pe = q
    if q_pe.shape[-1] == 0 and ql_nope.is_contiguous():
        return ql_nope
    return torch.cat(q, dim=-1)


def _pad_query_heads(query: torch.Tensor, heads: int) -> torch.Tensor:
    """`query` [T, H, D] in a new contiguous [T, `heads`, D] buffer whose
    extra heads are zero (the head count a decode kernel runs), in one kernel."""
    num_tokens, num_heads, dim = query.shape
    padded = query.new_empty((num_tokens, heads, dim))
    element_size = query.element_size()
    if (
        query.stride(2) != 1
        or query.stride(1) != dim
        or query.stride(0) * element_size % 8
        or dim * element_size % 8
        or query.data_ptr() % 8
    ):
        padded[:, num_heads:].zero_()
        padded[:, :num_heads].copy_(query)
        return padded
    if num_tokens:
        padded_row_words = heads * dim * element_size // 8
        block = 1024
        _pad_query_heads_kernel[(num_tokens, triton.cdiv(padded_row_words, block))](
            query.view(torch.int64),
            padded.view(torch.int64),
            query.stride(0) * element_size // 8,
            num_heads * dim * element_size // 8,
            padded_row_words,
            BLOCK=block,
        )
    return padded


@triton.jit
def _finish_dcp_partials_kernel(
    out_ptr,
    lse_ptr,
    counts_ptr,
    heads,
    out_row_stride,
    lse_row_stride,
    HEAD_DIM: tl.constexpr,
    HEADS_BLOCK: tl.constexpr,
    OUT_BLOCK: tl.constexpr,
):
    """One row of a trtllm-gen DCP partial: without top-k entries (count 0) its
    output is zeroed and its LSE set to -inf; other rows are not touched."""
    row = tl.program_id(0).to(tl.int64)
    if tl.load(counts_ptr + row) == 0:
        head = tl.arange(0, HEADS_BLOCK)
        lse_row = lse_ptr + row * lse_row_stride
        tl.store(lse_row + head, float("-inf"), mask=head < heads)
        out_row = out_ptr + row * out_row_stride
        zeros = tl.zeros([OUT_BLOCK], dtype=out_ptr.dtype.element_ty)
        for start in range(0, heads * HEAD_DIM, OUT_BLOCK):
            item = start + tl.arange(0, OUT_BLOCK)
            tl.store(out_row + item, zeros, mask=item < heads * HEAD_DIM)


def _finish_dcp_partials(
    out: torch.Tensor, lse: torch.Tensor, counts: torch.Tensor
) -> None:
    """In place, for trtllm-gen's DCP partials `out` [T, H, D] and `lse`
    [T, H] (views of its head-padded buffers): rows without top-k entries
    (`counts` 0; the DCP index conversion compacts a row's valid entries to
    its front and counts them, so these are the rows whose entries are all -1)
    get output 0 and LSE -inf, the empty-shard identity of the DCP combine. One
    small kernel that writes only the empty rows."""
    num_tokens, heads, head_dim = out.shape
    assert out.stride(2) == 1 and out.stride(1) == head_dim and lse.stride(1) == 1
    assert counts.shape == (num_tokens,) and counts.is_contiguous()
    if num_tokens == 0:
        return
    if not out.is_cuda:
        empty = counts == 0
        out.masked_fill_(empty[:, None, None], 0.0)
        lse.masked_fill_(empty[:, None], float("-inf"))
        return
    _finish_dcp_partials_kernel[(num_tokens,)](
        out,
        lse,
        counts,
        heads,
        out.stride(0),
        lse.stride(0),
        HEAD_DIM=head_dim,
        HEADS_BLOCK=triton.next_power_of_2(heads),
        OUT_BLOCK=4096,
    )


class FlashInferMLASparseImpl(SparseMLACommonImpl[FlashInferMLASparseMetadata]):
    """FlashInfer MLA Sparse implementation.

    Uses the TRT-LLM MLA kernel with sparse_mla_top_k parameter for
    sparse attention computation.
    """

    # forward_mqa below only takes prefill-sized calls of a bound prefill sparse
    # MLA; every DCP decode call goes to SparseMLACommonImpl.forward_mqa, which
    # reads `dcp_local_topk_counts` (the Kimi K3 DCP top-k exchange checks this).
    dcp_decode_reads_topk_counts: ClassVar[bool] = True

    use_prims_ts: bool = False

    can_return_lse_for_decode: bool = True
    supports_dcp: bool = True
    # Spec verify rows under DCP at any interleave: the sparse decode applies no
    # positional mask of its own (an all-sentinel row is the merge identity), so a
    # verify row's causality is its top-k list alone, which the indexer bounds per
    # row: `_indexer_decode_metadata_kernel` gives row j of a request its own
    # causal length `S - q + j + 1`, localized with `_dcp_local_seq_len(..,
    # interleave)`; a rank stores its tokens in global order, so the local
    # positions below that length are exactly its tokens of the causal prefix
    # (`dcp_interleave.local_len`). The global ids of every top-k merge (stock
    # pack, DcpExchange, the #63 merge) and the slot filter map with the same
    # interleave. (FlashMLA sparse declares the same.)
    supports_mtp_with_cp_non_trivial_interleave_size: bool = True
    lse_base_on_e: bool = False
    supports_shardq: ClassVar[bool] = True
    supports_dcp_shardq: ClassVar[bool] = True
    supports_dcp_shardq_v2: ClassVar[bool] = True
    # fp8 query quantization is required when using fp8 kv_cache,
    # as the TRTLLM-GEN sparse MLA kernel requires matching dtypes
    # for query and kv_cache (mixed bf16+fp8 is not supported).
    supports_quant_query_input: bool = True
    # The layer's binding of a selected specialized backend's prefill sparse
    # MLA (`register_prefill_impl`), set in __init__; None: the stock kernels.
    # Subclasses with their own MQA kernel opt out.
    supports_prefill_sparse_mla: ClassVar[bool] = True
    prefill_sparse_mla: "_PrefillSparseMla | None" = None

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        alibi_slopes: list[float] | None,
        sliding_window: int | None,
        kv_cache_dtype: str,
        logits_soft_cap: float | None,
        attn_type: str,
        kv_sharing_target_layer_name: str | None,
        # MLA Specific Arguments
        topk_indices_buffer: torch.Tensor | None = None,
        indexer: "Indexer | None" = None,
        **mla_args,
    ) -> None:
        unsupported_features = [alibi_slopes, sliding_window, logits_soft_cap]
        if any(unsupported_features):
            raise NotImplementedError(
                "FlashInferMLASparseImpl does not support one of the following: "
                "alibi_slopes, sliding_window, logits_soft_cap"
            )

        if attn_type != AttentionType.DECODER:
            raise NotImplementedError(
                "Encoder self-attention and "
                "encoder/decoder cross-attention "
                "are not implemented for "
                "FlashInferMLASparseImpl"
            )

        super().__init__(
            num_heads,
            head_size,
            scale,
            num_kv_heads,
            alibi_slopes,
            sliding_window,
            kv_cache_dtype,
            logits_soft_cap,
            attn_type,
            kv_sharing_target_layer_name,
            indexer=indexer,
            topk_indices_buffer=topk_indices_buffer,
            **mla_args,
        )

        self._workspace_buffer: torch.Tensor | None = None
        self.bmm1_scale: float | None = None
        self.bmm2_scale: float | None = None

        # Native no-rope MLA additionally requires a per-query-token active
        # top-k length tensor.
        self.is_nope_mla = self.qk_rope_head_dim == 0

        # The layer quantizes the query with its static per-tensor q_scale (a
        # dynamic scale cannot reach the kernel's host-scalar softmax scale in a
        # CUDA graph) before the DCP query all-gather.
        vllm_config = get_current_vllm_config()
        self.use_prims_ts = use_prims_ts(vllm_config, kv_cache_dtype)
        # Query heads that callers besides this layer's decode run prims_ts at
        # (e.g. a q mailbox padded to the 2-CTA heads); reserve_workspace plans
        # them with the layer's own.
        self.prims_ts_extra_heads: set[int] = set()
        if self.use_prims_ts:
            # prims_ts returns natural-log LSE; (0, -inf) for rows without
            # entries, the DCP merge identity.
            self.lse_base_on_e = True
            self.prims_ts_format = _PRIMS_TS_FORMATS[kv_cache_dtype]
            self.prims_ts_buckets = _prims_ts_row_buckets(vllm_config)

        # A selected specialized backend's prefill sparse MLA
        # (`register_prefill_impl`) binds the layers it covers; None (the
        # default, and every layer it declines) keeps the stock kernels.
        self.prefill_sparse_mla = None
        bind_prefill = FLASHINFER_MLA_SPARSE_PREFILL.get()
        if bind_prefill is not None and self.supports_prefill_sparse_mla:
            self.prefill_sparse_mla = bind_prefill(self, vllm_config)

        # The DCP path's row bound (dcp_path_row_bound, ShardQ v2): the layer
        # runs steps with more MQA rows in row chunks of this many rows, and
        # the memory profile claims one chunk's working set.
        self.dcp_shardq_v2 = (
            self.dcp_world_size > 1
            and self.use_shardq
            and _shardq_v2_selected(vllm_config)
        )
        self.dcp_path_max_rows: int | None = None
        if self.dcp_world_size > 1 and not self.use_prims_ts:
            self.dcp_path_max_rows = dcp_path_max_rows(vllm_config, self.dcp_shardq_v2)

        # DCP ShardQ (trtllm-gen): the DCP path keeps a step's leading decode
        # rows and the steps the planner leaves on it, in launches of any row
        # count up to the step's tokens (the DCP path's row bound, if any),
        # while the dummy runs launch a few row counts only. Warm the cubin of
        # every row count at start-up.
        if (
            self.dcp_world_size > 1
            and self.use_shardq
            and not self.use_prims_ts
            and self.topk_indices_buffer is not None
            and current_platform.is_device_capability_family(100)
            and cubin_warmup_enabled(vllm_config)
        ):
            register_trtllm_gen_cubin_warmup(
                TrtllmGenCubinShape(
                    num_heads=trtllm_gen_query_heads(
                        self.num_heads * self.dcp_world_size
                    ),
                    dtype=(
                        current_platform.fp8_dtype()
                        if is_quantized_kv_cache(kv_cache_dtype)
                        else vllm_config.model_config.dtype
                    ),
                    kv_lora_rank=self.kv_lora_rank,
                    qk_nope_head_dim=self.qk_nope_head_dim,
                    qk_rope_head_dim=self.qk_rope_head_dim,
                    topk_capacity=self.topk_indices_buffer.shape[1],
                    topk_lens=self.is_nope_mla,
                ),
                self.dcp_path_max_rows
                or vllm_config.scheduler_config.max_num_batched_tokens,
            )

        # With a prefill sparse MLA bound, calls below its row threshold (short
        # uncached suffixes, chunk tails) keep the trtllm-gen kernel without
        # softmax stats at every row count up to it; warm those cubins too.
        psm = self.prefill_sparse_mla
        if (
            psm is not None
            and not self.use_prims_ts
            and self.topk_indices_buffer is not None
            and current_platform.is_device_capability_family(100)
            and cubin_warmup_enabled(vllm_config)
        ):
            register_trtllm_gen_cubin_warmup(
                TrtllmGenCubinShape(
                    num_heads=trtllm_gen_query_heads(self.num_heads),
                    dtype=(
                        current_platform.fp8_dtype()
                        if is_quantized_kv_cache(kv_cache_dtype)
                        else vllm_config.model_config.dtype
                    ),
                    kv_lora_rank=self.kv_lora_rank,
                    qk_nope_head_dim=self.qk_nope_head_dim,
                    qk_rope_head_dim=self.qk_rope_head_dim,
                    topk_capacity=self.topk_indices_buffer.shape[1],
                    topk_lens=self.is_nope_mla,
                    lse=False,
                ),
                psm.min_rows - 1,
            )

    def do_kv_cache_update(
        self,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        kv_cache_dtype: str,
        k_scale: torch.Tensor,
        skip_scale: bool = False,
    ) -> None:
        # A selected specialized backend's KV insert (`register_prefill_kv_insert`)
        # takes the rows it covers; the stock insert runs the rest (and always
        # when the slot is empty, the default).
        insert = FLASHINFER_MLA_SPARSE_PREFILL_KV_INSERT.get()
        if insert is not None and insert(
            self,
            kv_c_normed,
            k_pe,
            kv_cache,
            slot_mapping,
            kv_cache_dtype,
            skip_scale,
        ):
            return
        super().do_kv_cache_update(
            kv_c_normed,
            k_pe,
            kv_cache,
            slot_mapping,
            kv_cache_dtype,
            k_scale,
            skip_scale,
        )

    def _prepare_mqa_kernel(
        self,
        layer: AttentionLayer,
        device: torch.device,
    ) -> None:
        if self._workspace_buffer is None:
            self._workspace_buffer = _get_workspace_buffer(device)

        if self.bmm1_scale is None:
            self.bmm1_scale = self.scale
            if is_quantized_kv_cache(self.kv_cache_dtype):
                self.bmm1_scale *= layer._q_scale_float * layer._k_scale_float
        if self.bmm2_scale is None:
            self.bmm2_scale = 1.0
            if is_quantized_kv_cache(self.kv_cache_dtype):
                self.bmm2_scale *= layer._k_scale_float

    def _decode_query_heads(self, num_heads: int) -> int:
        """Query heads the decode kernel runs for `num_heads` real heads."""
        if self.use_prims_ts:
            return num_heads
        return trtllm_gen_query_heads(num_heads)

    def shardq_query_heads(self, num_heads: int) -> int:
        return self._decode_query_heads(num_heads)

    def _runs_prefill_sparse_mla(self, num_rows: int) -> bool:
        psm = self.prefill_sparse_mla
        return psm is not None and psm.covers(num_rows)

    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: FlashInferMLASparseMetadata,
        layer: AttentionLayer,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # Prefill-sized calls of a bound prefill sparse MLA take the indexer's
        # request-relative top-k (its gather does the block-table remap).
        out = self._forward_prefill_sparse_mla_logical(
            q, kv_c_and_k_pe_cache, attn_metadata, layer
        )
        if out is not None:
            return out, None
        return super().forward_mqa(q, kv_c_and_k_pe_cache, attn_metadata, layer)

    def _forward_prefill_sparse_mla_logical(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: FlashInferMLASparseMetadata,
        layer: AttentionLayer,
    ) -> torch.Tensor | None:
        psm = self.prefill_sparse_mla
        if psm is None:
            return None
        num_tokens = q[0].shape[0] if isinstance(q, tuple) else q.shape[0]
        block_size = attn_metadata.block_size
        if (
            not psm.covers(num_tokens)
            or self.need_to_return_lse_for_decode
            or self.topk_indices_buffer is None
            or attn_metadata.topk_start != 0
            or attn_metadata.kv_gathered
            or getattr(attn_metadata, "dcp_context", None) is not None
            or isinstance(self.index_group, HiSparseMLAIndexGroup)
            or block_size & (block_size - 1)
        ):
            return None
        query = _joined_query(q)
        self._prepare_mqa_kernel(layer, query.device)
        assert self.bmm1_scale is not None and self.bmm2_scale is not None
        kv_rows, block_stride_rows = flat_kv_row_view(
            kv_c_and_k_pe_cache.view(query.dtype), block_size
        )
        out = psm.forward_logical(
            query,
            kv_rows,
            self.topk_indices_buffer[:num_tokens],
            attn_metadata.req_id_per_token[:num_tokens],
            attn_metadata.block_table,
            block_size,
            block_stride_rows,
            self.bmm1_scale,
            self.bmm2_scale,
        )
        return out

    def _get_prims_ts_plans(self, device: torch.device, heads: int, max_topk: int):
        return _prims_ts_plans.get(
            device,
            self.prims_ts_buckets,
            heads,
            self.prims_ts_format,
            max_topk,
            self.need_to_return_lse_for_decode,
        )

    def reserve_workspace(self) -> None:
        if not self.use_prims_ts:
            self._reserve_trtllm_gen()
            return
        heads = self.num_heads * self.dcp_world_size
        # ShardQ steps attend their token slice with every TP rank's heads.
        shardq_heads = self.num_heads * get_tensor_model_parallel_world_size()
        # Plan (and compile) every row capacity before serving starts.
        if self.topk_indices_buffer is not None:
            planned = {heads, shardq_heads} if self.use_shardq else {heads}
            for num_heads in planned | self.prims_ts_extra_heads:
                self._get_prims_ts_plans(
                    torch.device(
                        current_platform.device_type,
                        torch.accelerator.current_device_index(),
                    ),
                    num_heads,
                    self.topk_indices_buffer.shape[1],
                )
        # Claim the transient peak of one long prefill step in the profile run:
        # one chunk's query, output and LSE, and, for a step of
        # several chunks, the step output.
        # A ShardQ step attends only this rank's token slice, with every head.
        vllm_config = get_current_vllm_config()
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        steps = [(max_tokens, heads)]
        if self.use_shardq:
            # A rank owns at most two chunks of ceil(n / (2 * world)) per
            # request (allocate_shardq_buffers).
            max_reqs = vllm_config.scheduler_config.max_num_seqs
            world = get_tensor_model_parallel_world_size()
            rank_tokens = min(max_tokens, -(-max_tokens // world) + 2 * max_reqs)
            steps.append((rank_tokens, shardq_heads))
        peak = max(self._prims_ts_peak_bytes(*step) for step in steps)
        _ = torch.empty(peak, dtype=torch.uint8, device=current_platform.device_type)

    def _reserve_trtllm_gen(self) -> None:
        """The trtllm-gen path's share of the memory profile run, which skips
        attention:

        * persistent: the shared workspace (under DCP with its softmax-stats
          slab for max_num_batched_tokens rows) and the multi-CTA KV counters,
          at their final size. Otherwise they come with the metadata builders,
          after the KV cache was sized;
        * transient: the attention working set of one full step: the layer's
          token-major query (model dtype, then its FP8 quantization) and the
          kernel's output and physical top-k, plus, on the DCP path, the
          gathered and head-padded query and the LSE; the larger of a ShardQ
          token slice (every head) and a full step.
        """
        vllm_config = get_current_vllm_config()
        device = torch.device(
            current_platform.device_type, torch.accelerator.current_device_index()
        )
        reserve_trtllm_gen_buffers(
            vllm_config, device, self.dcp_world_size, self.dcp_shardq_v2
        )

        scheduler_config = vllm_config.scheduler_config
        max_tokens = scheduler_config.max_num_batched_tokens
        qk_dim = self.kv_lora_rank + self.qk_rope_head_dim
        model_itemsize = vllm_config.model_config.dtype.itemsize
        fp8_query = is_quantized_kv_cache(self.kv_cache_dtype)
        q_itemsize = 1 if fp8_query else model_itemsize
        topk = (
            self.topk_indices_buffer.shape[1]
            if self.topk_indices_buffer is not None
            else 0
        )
        layer_query = (
            max_tokens * self.num_heads * qk_dim * (model_itemsize + int(fp8_query))
        )

        def kernel_bytes(rows: int, heads: int, dcp_path: bool) -> int:
            padded = trtllm_gen_query_heads(heads)
            # bf16 output and int32 physical top-k of every row.
            per_row = padded * self.kv_lora_rank * 2 + topk * 4
            if dcp_path:
                # The all-gathered query, its head-padded copy and the LSE.
                per_row += (heads + padded) * qk_dim * q_itemsize + padded * 4
            elif padded != heads:
                per_row += padded * qk_dim * q_itemsize
            return rows * per_row

        steps = []
        if self.use_shardq:
            # A rank owns at most two chunks of ceil(n / (2 * world)) per
            # request (allocate_shardq_buffers); shard_q hands the kernel its
            # head-padded slice (no copy).
            world = get_tensor_model_parallel_world_size()
            max_reqs = scheduler_config.max_num_seqs
            rows = min(max_tokens, -(-max_tokens // world) + 2 * max_reqs)
            padded = trtllm_gen_query_heads(self.num_heads * world)
            per_row = padded * self.kv_lora_rank * 2 + topk * 4
            if self.dcp_shardq_v2:
                # ShardQ v2's 16-bit exchange: W_UK's latent query (bf16, every
                # head), its FP8 head-padded quantization and W_UV's value.
                all_heads = self.num_heads * world
                per_row += all_heads * (self.kv_lora_rank + self.v_head_dim) * 2
                per_row += padded * qk_dim
            steps.append(rows * per_row)
        if self.dcp_world_size > 1:
            # The DCP path's rows: a bounded pass runs larger steps in row
            # chunks of that many rows (dcp_path_max_rows).
            steps.append(
                kernel_bytes(
                    self.dcp_path_max_rows or max_tokens,
                    self.num_heads * self.dcp_world_size,
                    True,
                )
            )
        else:
            steps.append(kernel_bytes(max_tokens, self.num_heads, False))
        _ = torch.empty(layer_query + max(steps), dtype=torch.uint8, device=device)

    def _prims_ts_peak_bytes(self, num_tokens: int, heads: int) -> int:
        rows = min(num_tokens, self.prims_ts_buckets[-1])
        peak = rows * heads * (self.kv_lora_rank + self.qk_rope_head_dim + 1024 + 4)
        if num_tokens > rows:
            peak += num_tokens * heads * self.kv_lora_rank * 2
        return peak

    def _forward_prims_ts(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        valid_counts: torch.Tensor,
        layer: AttentionLayer,
        block_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Sparse MLA of every row of `q` [T, H, 576] (E4M3, quantized by the
        layer with `q_scale`) over its `valid_counts` leading physical rows
        of `topk_indices` (-1 entries are masked)."""
        assert q.dtype == torch.float8_e4m3fn, q.dtype
        num_tokens, heads, _ = q.shape
        # Storage rows; the backend aligns block strides to whole rows.
        is_fp8 = self.prims_ts_format == "native"
        rows, _ = flat_kv_row_view(
            kv_cache.view(torch.float8_e4m3fn if is_fp8 else torch.uint8), block_size
        )
        kv_descale = layer._k_scale_float if is_fp8 else 1.0
        softmax_scale = self.scale * layer._q_scale_float * kv_descale
        buckets = self.prims_ts_buckets
        out = q.new_empty((num_tokens, heads, self.kv_lora_rank), dtype=torch.bfloat16)
        lse = (
            q.new_empty((num_tokens, heads), dtype=torch.float32)
            if self.need_to_return_lse_for_decode
            else None
        )
        plans = self._get_prims_ts_plans(q.device, heads, topk_indices.shape[1])
        for start in range(0, num_tokens, buckets[-1]):
            end = min(num_tokens, start + buckets[-1])
            n = end - start
            capacity = buckets[bisect.bisect_left(buckets, n)]
            plan, qo_indptr = plans[capacity]
            if n < capacity:
                qo_indptr = qo_indptr.clamp(max=n)
            plan.run(
                q[start:end],
                rows,
                topk_indices[start:end],
                valid_counts[start:end],
                qo_indptr=qo_indptr,
                softmax_scale=softmax_scale,
                output_scale=kv_descale,
                out=out[start:end],
                lse=None if lse is None else lse[start:end],
                validate=False,
            )
        return out, lse

    def autotune_hisparse_decode(self, layer: AttentionLayer) -> None:
        """Autotune the largest legal HiSparse decode batch."""
        assert isinstance(self.index_group, HiSparseMLAIndexGroup)
        cache = self.index_group.cache(self.index_group_index)
        assert self.topk_indices_buffer is not None

        runtime = cache.runtime
        kv_cache = runtime.hot.attention_cache
        num_tokens = runtime.max_num_reqs
        topk_tokens = self.topk_indices_buffer.shape[1]

        q_dtype = (
            current_platform.fp8_dtype()
            if is_quantized_kv_cache(self.kv_cache_dtype)
            else kv_cache.dtype
        )
        q = torch.zeros(
            (
                num_tokens,
                self.num_heads,
                self.kv_lora_rank + self.qk_rope_head_dim,
            ),
            dtype=q_dtype,
            device=kv_cache.device,
        )
        topk_indices = (
            torch.arange(
                topk_tokens,
                dtype=torch.int32,
                device=kv_cache.device,
            )
            .expand(num_tokens, -1)
            .contiguous()
        )
        seq_lens = torch.full(
            (num_tokens,),
            topk_tokens,
            dtype=torch.int32,
            device=kv_cache.device,
        )
        self._forward_mqa_kernel(
            q,
            kv_cache,
            topk_indices,
            seq_lens,
            layer=layer,
            block_size=runtime.hot.block_size,
            is_decode=True,
        )

    def _forward_mqa_kernel(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        *,
        layer: AttentionLayer,
        block_size: int,
        is_decode: bool,
        return_lse: bool | None = None,
        empty_rows: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """`return_lse` None: `need_to_return_lse_for_decode` (ShardQ v2's
        token slices pass False: their output goes straight back to the head
        owners, without a combine).

        `empty_rows` False (trtllm-gen with LSE): rows without top-k entries
        keep whatever the decode left in their output and LSE; the caller's DCP
        combine drops them by their per-row counts itself (`_finish_dcp_partials`
        is not launched)."""
        want_lse = (
            self.need_to_return_lse_for_decode if return_lse is None else return_lse
        )
        q = _joined_query(q)

        if self.use_prims_ts:
            # prims_ts plans fix whether they return LSE.
            return self._forward_prims_ts(
                q, kv_cache, topk_indices, seq_lens, layer, block_size
            )

        self._prepare_mqa_kernel(layer, q.device)
        assert self._workspace_buffer is not None
        assert self.bmm1_scale is not None
        assert self.bmm2_scale is not None

        kv_rows, _ = flat_kv_row_view(kv_cache.view(q.dtype), block_size)
        if not want_lse and self._runs_prefill_sparse_mla(q.shape[0]):
            # A bound prefill sparse MLA on physical slots (flat rows of
            # kv_rows, block stride included).
            assert self.prefill_sparse_mla is not None
            out = self.prefill_sparse_mla.forward_physical(
                q, kv_rows, topk_indices, seq_lens, self.bmm1_scale, self.bmm2_scale
            )
            if out is not None:
                return out, None

        from flashinfer.decode import trtllm_batch_decode_with_kv_cache_mla

        # Top-k indices address flat rows, so pages need not follow blocks and
        # the kernel reads rows past the last whole page.
        page_rows = math.gcd(block_size, 64)
        kv_cache = kv_rows[: kv_rows.shape[0] // page_rows * page_rows].view(
            -1, page_rows, kv_rows.shape[-1]
        )

        num_heads = q.shape[1]
        padded_heads = trtllm_gen_query_heads(num_heads)
        if padded_heads != num_heads:
            q = _pad_query_heads(q, padded_heads)

        # Single-token sparse decode. trtllm-gen requires the q_len_per_request
        # dim, but the sparse attention mask is fully per-token (each query token
        # carries its own top-k index row), so unsqueeze is sufficient and
        # correct. The MTP/multi-token q_len grouping is a perf-only layout and is
        # deferred until MTP is validated end-to-end for this backend.
        query = q.unsqueeze(1)
        block_tables = topk_indices.unsqueeze(1)

        # page_table width = topk buffer width, which kpool widens past
        # index_topk (topk_tokens) and rounds up to a multiple of 128. The
        # kernel treats sparse_mla_top_k as the page-table *capacity* and bounds
        # the active per-query length by ``seq_lens`` (the compacted valid
        # count), so the -1 padding slots past seq_lens are never attended to.
        # Use the actual buffer width instead of the fixed topk_tokens, which
        # mismatches the page_table when index_kpool > 1.
        sparse_topk_capacity = topk_indices.shape[1]

        needs_empty_query_guard = want_lse or isinstance(
            self.index_group, HiSparseMLAIndexGroup
        )
        topk_lens = None
        if self.is_nope_mla:
            # Resident TP queries have nonempty selections. Preserve empty-query
            # handling for DCP's local selections and host-backed HiSparse.
            topk_lens = seq_lens
            if needs_empty_query_guard:
                topk_lens = prepare_sparse_mla_safe_lengths(topk_indices, seq_lens)

        num_tokens = q.shape[0]
        out = q.new_empty(
            (num_tokens, padded_heads, self.kv_lora_rank), dtype=torch.bfloat16
        )
        lse = None
        # One trtllm-gen request per token, and requests map to gridDim.z: a
        # launch over more than 65535 tokens fails without raising and leaves
        # ``out`` unwritten (flashinfer-ai/flashinfer#3125). Launch row chunks.
        launch_rows = _TRTLLM_GEN_MAX_REQUESTS
        if want_lse:
            # trtllm-gen carves each launch's softmax stats from the workspace
            # unchecked, so a launch must fit the workspace's softmax-stats
            # slab. Launches run in order on one stream, so each reuses the
            # slab; rows are independent.
            capacity = trtllm_gen_lse_rows_capacity(
                self._workspace_buffer.numel(), padded_heads
            )
            if capacity == 0:
                raise RuntimeError(
                    f"trtllm-gen sparse MLA: a launch of {padded_heads} heads "
                    "asks for LSE, but the workspace has no softmax-stats slab "
                    "(it was not sized for DCP). Running it would overwrite "
                    "the workspace's other regions."
                )
            # Balanced launches: no small tail launch on another tactic.
            launch_rows = trtllm_gen_lse_launch_rows(
                num_tokens, min(launch_rows, capacity)
            )
            lse = q.new_empty((num_tokens, padded_heads), dtype=torch.float32)

        for start in range(0, num_tokens, launch_rows):
            end = min(start + launch_rows, num_tokens)
            extra_kwargs = _kv_counters(end - start, padded_heads)
            if topk_lens is not None:
                extra_kwargs["sparse_mla_top_k_lens"] = topk_lens[start:end]
            if lse is not None:
                extra_kwargs["lse"] = lse[start:end]
            trtllm_batch_decode_with_kv_cache_mla(
                query=query[start:end],
                kv_cache=kv_cache.unsqueeze(1),
                workspace_buffer=self._workspace_buffer,
                qk_nope_head_dim=self.qk_nope_head_dim,
                kv_lora_rank=self.kv_lora_rank,
                qk_rope_head_dim=self.qk_rope_head_dim,
                block_tables=block_tables[start:end],
                seq_lens=seq_lens[start:end],
                max_seq_len=sparse_topk_capacity,
                out=out[start:end].unsqueeze(1),
                bmm1_scale=self.bmm1_scale,
                bmm2_scale=self.bmm2_scale,
                sparse_mla_top_k=sparse_topk_capacity,
                return_lse=lse is not None,
                **extra_kwargs,
            )
        out = out[:, :num_heads]
        if lse is not None:
            lse = lse[:, :num_heads]
        if self.is_nope_mla and needs_empty_query_guard:
            empty_queries = seq_lens == 0
            if lse is not None:
                # DCP combine already suppresses outputs with zero LSE weight.
                lse.masked_fill_(empty_queries[:, None], float("-inf"))
            else:
                out.masked_fill_(empty_queries[:, None, None], 0.0)
        elif lse is not None and empty_rows:
            _finish_dcp_partials(out, lse, seq_lens)
        return out, lse
