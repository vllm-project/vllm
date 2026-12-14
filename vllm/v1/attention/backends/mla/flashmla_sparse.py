# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, ClassVar

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from vllm import _custom_ops as ops
from vllm.config import VllmConfig, get_current_vllm_config
from vllm.config.cache import CacheDType
from vllm.distributed.parallel_state import get_dcp_group
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    SparseMLACommonImpl,
    SparseMLACommonMetadata,
    SparseMLACommonMetadataBuilder,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.utils.math_utils import round_up
from vllm.utils.platform_utils import num_compute_units
from vllm.utils.torch_utils import (
    async_tensor_h2d,
    current_stream,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionLayer,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup
from vllm.v1.attention.backends.mla.sparse_utils import (
    align_blocks_to_rows,
    flat_kv_row_view,
    gathered_prefill_shards,
    neutralize_dcp_empty_rows_,
    triton_convert_req_index_to_global_index,
    triton_filter_and_convert_dcp_index,
)
from vllm.v1.attention.backends.utils import (
    get_dcp_local_seq_lens,
    reshape_attn_output_for_spec_decode,
    reshape_query_for_spec_decode,
    split_prefill_chunks,
)
from vllm.v1.attention.ops.cp_common import scheduled_step
from vllm.v1.attention.ops.flashmla import (
    FlashMLASchedMeta,
    flash_mla_sparse_fwd,
    flash_mla_with_kvcache,
    get_mla_metadata,
)
from vllm.v1.attention.ops.kv_ce_overlap import (
    DCPPrefillStep,
    dcp_shard_rows,
    get_kv_ce_overlap,
)
from vllm.v1.attention.ops.shardq import shardq_rank_tokens
from vllm.v1.kv_cache_interface import AttentionSpec, KVQuantMode, is_quantized_kv_cache
from vllm.v1.worker.workspace import current_workspace_manager

if TYPE_CHECKING:
    from vllm.model_executor.models.deepseek_v2 import Indexer

logger = init_logger(__name__)

# For FP8 sparse attention we have two implementations:
# 1. Mixed batch mode: use the FP8 decode kernel for both prefill and decode this is
#    done by treating all tokens as single batch.
# 2. Separate prefill and decode mode: use the BF16 prefill kernel for prefill
#    (upconverting the FP8 cache to BF16 then calling the prefill kernel) and using
#    the FP8 decode kernel for decode.
# Currently we use #1 when the number of heads per rank is low (i.e. TP) since the BF16
# prefill kernel requires padding the number of heads to 128 while the decode does not
# so when the per-rank head count is below MIN_HEADS_FOR_BF16_PREFILL we use the mixed
# batch mode (#1).
MIN_HEADS_FOR_BF16_PREFILL = 32

# Mixed batch mode runs prefill steps through the decode kernel, whose transient
# memory grows with the token count; longer steps run in chunks of this many
# tokens (about 1/4 the transient memory of one call at 32k tokens, for a
# small slowdown).
FP8_MIXED_BATCH_CHUNK_TOKENS = 8192


def fp8_mixed_batch_chunk_tokens(num_heads: int) -> int:
    """Tokens per mixed-batch kernel call. FP8_MIXED_BATCH_CHUNK_TOKENS is
    for 64 padded heads; ShardQ calls attend every head (up to 128 padded), so
    they take proportionally fewer tokens at the same transient memory."""
    padded_heads = FlashMLASparseImpl._compute_fp8_decode_padded_heads(num_heads)
    return max(1, FP8_MIXED_BATCH_CHUNK_TOKENS * 64 // padded_heads)


# The fp8 sparse decode kernel runs 64 or 128 query heads.
FP8_SPARSE_DECODE_MAX_HEADS = 128


def use_fp8_mixed_batch(
    num_heads: int, use_hisparse: bool, pcp_dcp_kv_gather: bool
) -> bool:
    return (
        num_heads < MIN_HEADS_FOR_BF16_PREFILL
        and not use_hisparse
        and not pcp_dcp_kv_gather
    )


# Under DCP each rank owns ~1/dcp of the top-k slots. From this many tokens on,
# compacting them to the row front and bounding the kernel with `topk_length`
# saves more than the per-call tile-scheduler rebuild it requires (the shared
# schedule is only valid for one `topk_length`).
MIN_TOKENS_FOR_DCP_TOPK_LENGTH = 32

"""
NOTE: FlashMLA Sparse uses an fp8 cache with the following format

For DeepSeek V3.2, in the "FP8 with scale" format, each token's KV cache is 656
Bytes, structured as:
-   **First 512 bytes:** The "quantized NoPE" part, containing 512
    `float8_e4m3` values.
-   **Next 16 bytes:** Scale factors, containing 4 `float32` values.
    The first `float32` is the scale for the first 128 `float8_e4m3` values,
    the second for the next 128, and so on.
-   **Last 128 bytes:** The "RoPE" part, containing 64 `bfloat16` values. This
    part is not quantized for accuracy.

For DeepSeek V4, in the "FP8 with scale" format, each token's KV cache is 584
Bytes, structured as:
-   **First 448 bytes:** The "quantized NoPE" part, containing 448
    `float8_e4m3` values.
-   **Next 128 bytes:** The "RoPE" part, containing 64 `bfloat16` values. This
    part is not quantized for accuracy.
-   **Last 8 bytes:** Scale factors, containing 7 `ue8m0` values + 1B pad.
    The first `ue8m0` is the scale for the first 64 `float8_e4m3` values,
    the second for the next 64, and so on.

For DeepSeek V4.1, each token's KV cache is 528 Bytes, structured as:
-   **First 512 bytes:** all 512 dims as `float8_e4m3`. Unlike V4 the 64 RoPE
    dims are quantized too, so there is no `bfloat16` part.
-   **Last 16 bytes:** Scale factors, containing 16 `ue8m0` values, one per 32
    consecutive `float8_e4m3` values (i.e. MXFP8).

The V4 record is not laid out token-by-token within a page: a page holds all
its data rows first and all its scale rows after, so a page is
`block_size * bytes_per_token` bytes rounded up to the decode kernel's 576 B
TMA stride. The V4.1 records are interleaved: each token's scales directly
follow its own data, and the decode kernel's TMA stride is the record width.

In the "nvfp4_ds_mla" format (SM100 only, DeepSeek V3.2 geometry), each
token's KV cache is 352 Bytes, structured as:
-   **First 256 bytes:** 512 `e2m1` NoPE values packed 2/byte (low nibble =
    even element).
-   **Next 64 bytes:** 64 `float8_e4m3` RoPE values. These carry no scale
    factor: `e4m3`'s 4 exponent bits span the RoPE magnitude range unaided.
-   **Last 32 bytes:** 32 `float8_e4m3` NoPE scale factors, one per 16
    elements, stored permuted (an 8x4 -> 4x8 transpose: the scale for element
    block `s` lives at byte `8 * (s & 3) + (s >> 2)`) so that the 8 scales one
    FlashMLA dequant thread needs are contiguous. See the layout comment in
    `csrc/cache_kernels.cu`.

"""

# Quantized DS-MLA cache formats served by the FP8/NVFP4 sparse decode kernel
# path (as opposed to the plain bf16 cache). FlashMLA infers which of these the
# cache holds from its bytes-per-token, so nothing else needs to be passed down.
QUANTIZED_DS_MLA_CACHE_FORMATS: frozenset[str] = frozenset(
    {"fp8_ds_mla", "nvfp4_ds_mla"}
)

# RoPE dims in an fp8_ds_mla row (the bf16 tail of the 656B layout).
FP8_DS_MLA_ROPE_DIM = 64


def _fp8_kv_pages(
    kv_cache: torch.Tensor, block_size: int
) -> tuple[torch.Tensor, int | None]:
    """The cache as the fp8 kernel's 64-token pages, and the block stride in
    rows when a block spans several pages."""
    if block_size == 64:
        return kv_cache, None
    rows, block_stride_rows = flat_kv_row_view(kv_cache, block_size)
    return rows.view(-1, 64, rows.shape[-1]), block_stride_rows


class FlashMLASparseBackend(AttentionBackend):
    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = [
        "auto",
        "bfloat16",
        "fp8_ds_mla",
        "fp8",  # alias for fp8_ds_mla
        "nvfp4_ds_mla",  # NVFP4 NoPE + FP8 RoPE (SM100 only)
    ]

    @classmethod
    def supports_hisparse(cls) -> bool:
        return True

    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec=None) -> list[int | MultipleOf]:
        if (
            isinstance(kv_cache_spec, AttentionSpec)
            and kv_cache_spec.kv_quant_mode != KVQuantMode.NONE
            and current_platform.is_device_capability_family(100)
        ):
            return [64]
        return [MultipleOf(64)]

    @classmethod
    def customize_spec(cls, spec: AttentionSpec) -> AttentionSpec:
        # Off SM100 the quantized kernel reads 64-token pages, only needed
        # when blocks span several.
        if spec.kv_quant_mode != KVQuantMode.NONE and (
            not current_platform.is_device_capability_family(100)
        ):
            return replace(spec, block_stride_alignment=MultipleOf(64))
        return align_blocks_to_rows(spec)

    @staticmethod
    def get_name() -> str:
        return "FLASHMLA_SPARSE"

    @staticmethod
    def get_builder_cls() -> type["FlashMLASparseMetadataBuilder"]:
        return FlashMLASparseMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type["FlashMLASparseImpl"]:
        return FlashMLASparseImpl

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        # DeepSeek V3.2: 512 NoPE + 64 RoPE = 576; GLM5Next NoPE: 512.
        return [576, 512]

    @classmethod
    def is_mla(cls) -> bool:
        return True

    @classmethod
    def is_sparse(cls) -> bool:
        return True

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.major in [9, 10]

    @classmethod
    def supports_combination(
        cls,
        head_size: int,
        dtype: torch.dtype,
        kv_cache_dtype: "CacheDType | None",
        block_size: int | None,
        use_mla: bool,
        has_sink: bool,
        use_sparse: bool,
        use_mm_prefix: bool,
        device_capability: DeviceCapability,
    ) -> str | None:
        if head_size == 512:
            # GLM5Next NoPE (qk_rope_head_dim == 0, kv_lora_rank == 512) has
            # head_size 512 and is served here on SM90, either by the direct
            # 512-wide bf16 cache or by the 576 fp8_ds_mla layout with a zero
            # RoPE slot (see FlashMLASparseImpl.q_head_size). Plain fp8,
            # SM100, and rope-carrying 512 models must fall through to
            # FlashInfer/TRITON.
            if (
                kv_cache_dtype in (None, "auto", "bfloat16", "float16", "fp8_ds_mla")
                and device_capability.major == 9
            ):
                # NoPE-512 is only correct for rope-free models.
                # Precedent for reading hf_text_config in supports_combination:
                # flashinfer_mla_sparse.py.
                from vllm.config import get_current_vllm_config

                vllm_config = get_current_vllm_config()
                if vllm_config.model_config is not None:
                    hf_text_config = vllm_config.model_config.hf_text_config
                    if getattr(hf_text_config, "qk_rope_head_dim", 64) != 0:
                        return (
                            "FLASHMLA_SPARSE supports head_size 512 only for "
                            "rope-free (NoPE) models"
                        )
            else:
                return (
                    "FLASHMLA_SPARSE supports head_size 512 only with bf16 or "
                    "fp8_ds_mla kv-cache on SM90 (NoPE), got "
                    f"kv_cache_dtype={kv_cache_dtype}, "
                    f"capability={device_capability}"
                )
        if kv_cache_dtype == "nvfp4_ds_mla" and device_capability.major != 10:
            return (
                f"FLASHMLA_SPARSE only supports the {kv_cache_dtype} kv-cache "
                "dtype on SM100 (Blackwell)"
            )
        return None


@dataclass
class FlashMLASparseMetadata(SparseMLACommonMetadata):
    @dataclass(slots=True)
    class FP8KernelMetadata:
        scheduler_metadata: FlashMLASchedMeta
        dummy_block_table: torch.Tensor
        cache_lens: torch.Tensor
        # Mixed-batch chunks, keyed by chunk length; shared across layers.
        chunk_scheduler_metadata: dict[int, FlashMLASchedMeta] = field(
            default_factory=dict
        )

    @dataclass(slots=True)
    class FP8SeparatePrefillDecode:
        @dataclass(slots=True)
        class Decode:
            seq_lens: torch.Tensor
            kernel_metadata: "FlashMLASparseMetadata.FP8KernelMetadata"
            decode_query_len: int  # needed for reshape in spec decode

        @dataclass(slots=True)
        class Prefill:
            # Request ID for each token: -1 for decode tokens, request index
            # (0, 1, 2, ...) for prefill tokens.
            # Shape: [num_actual_tokens]
            request_ids: torch.Tensor

            # Workspace start offsets for all prefill requests
            # Shape: [num_prefill_reqs], adjusted in-place per chunk to be
            # 0-indexed within each chunk. Used to map prefill tokens to workspace
            # offsets in convert_logical_index_to_physical_index
            workspace_starts: torch.Tensor

            @dataclass(slots=True)
            class Chunk:
                """Metadata for a chunk of prefill requests.

                Prefill requests may be chunked to fit within the fixed workspace size.
                """

                tokens_slice: slice
                block_table: torch.Tensor
                req_start_idx: int
                workspace_starts: torch.Tensor
                chunk_tot_seqlen: int
                seq_lens: torch.Tensor | None = None
                # PCP+DCP, one request: tokens computed before this step.
                context_start: int | None = None

            chunks: list[Chunk]

        num_prefills: int = 0
        num_decodes: int = 0
        num_prefill_tokens: int = 0
        num_decode_tokens: int = 0

        decode: Decode | None = None
        prefill: Prefill | None = None

        is_shardq_local: bool = False

    fp8_extra_metadata: FP8SeparatePrefillDecode | FP8KernelMetadata | None = None
    fp8_use_mixed_batch: bool = False


def _kv_ce_overlap_metadata(layer_name: str) -> "FlashMLASparseMetadata | None":
    """The metadata another layer of this step will attend with, when it has
    prefill metadata the DCP KV prefetch can use."""
    attn_metadata = get_forward_context().attn_metadata
    if not isinstance(attn_metadata, dict):
        return None
    metadata = attn_metadata.get(layer_name)
    if (
        not isinstance(metadata, FlashMLASparseMetadata)
        or metadata.shardq is not None
        or not isinstance(
            metadata.fp8_extra_metadata, FlashMLASparseMetadata.FP8SeparatePrefillDecode
        )
        or metadata.fp8_extra_metadata.prefill is None
    ):
        return None
    return metadata


def _kv_ce_overlap_prefill(
    layer_name: str,
) -> "FlashMLASparseMetadata.FP8SeparatePrefillDecode.Prefill | None":
    """The prefill metadata another layer of this step will attend with, for the
    DCP KV prefetch."""
    metadata = _kv_ce_overlap_metadata(layer_name)
    if metadata is None:
        return None
    fp8_metadata = metadata.fp8_extra_metadata
    assert isinstance(fp8_metadata, FlashMLASparseMetadata.FP8SeparatePrefillDecode)
    return fp8_metadata.prefill


def _pcp_dcp_prefill_step() -> tuple[DCPPrefillStep | None, bool]:
    """Derive the generic DCPPrefillStep from the active PCPManager."""
    from vllm.v1.worker.gpu.pcp_manager import active_pcp_manager

    scheduled = scheduled_step()
    manager = active_pcp_manager()
    if manager is None or not scheduled:
        return None, scheduled
    request = manager.split_prefill_request
    if request is None:
        return None, scheduled
    start, end = request
    restore = manager.hidden_restore_idx
    if restore is None:
        raise RuntimeError(
            "DCP KV prefetch: the PCP layout has no restore index for a "
            f"request scheduled for {end - start}."
        )
    return DCPPrefillStep(start, end, restore), scheduled


def get_prefill_workspace_size(vllm_config: VllmConfig) -> int:
    # Memory usage: factor * max_model_len * 576 * 2 bytes
    #   Example: DeepSeek-V3.2 with max_model_len=163840 and the default factor ->
    #            5 * 163840 * 576 * 2 = ~900 MB
    # This fits nicely below the typical MoE workspace size of >2GB so this is "free"
    factor = vllm_config.attention_config.sparse_mla_prefill_workspace_factor
    assert factor is not None
    return vllm_config.model_config.max_model_len * factor


def _resolve_decode_rows(
    query_start_loc_cpu: torch.Tensor,
    num_reqs: int,
    num_decodes: int,
    num_decode_tokens: int,
) -> tuple[int, int, int]:
    """Return (active_num_decodes, num_decode_tokens, decode_query_len).

    PCP decode sharding leaves a rank that owns no decode request with only
    its zero-token collective placeholder row, which the local batch pads to
    another rank token count (FULL-cudagraph replay reports that padded count
    as num_actual_tokens). Such a batch has no real query token: every row has
    length zero and num_decode_tokens counts padding only, so it must not
    produce decode metadata.
    """
    if num_decodes == 0:
        assert num_decode_tokens == 0, num_decode_tokens
        return 0, 0, 0
    decode_query_len = int(query_start_loc_cpu[1] - query_start_loc_cpu[0])
    if decode_query_len == 0:
        # The PCP manager only emits a zero-length row as the batch sole
        # placeholder (it skips zero-length chunks), so a zero-length first
        # row means the whole batch has no real query token. Keep the assert
        # to document the invariant.
        real_num_tokens = int(query_start_loc_cpu[num_reqs])
        assert real_num_tokens == 0, (
            "a zero-length first row is only valid as the batch's sole PCP "
            f"collective placeholder, got {real_num_tokens} real token(s)"
        )
        return 0, 0, 0
    assert num_decode_tokens % decode_query_len == 0, num_decode_tokens
    return num_decode_tokens // decode_query_len, num_decode_tokens, decode_query_len


def _localize_prefill_chunks(
    query_start_loc_cpu: torch.Tensor,
    num_decodes: int,
    chunks: list["FlashMLASparseMetadata.FP8SeparatePrefillDecode.Prefill.Chunk"],
    local_ids: np.ndarray,
) -> tuple[np.ndarray, list[tuple[int, int, int]]]:
    """Per-token prefill request ids of a ShardQ rank's tokens, and the
    `(chunk index, start, stop)` of each full-batch chunk holding some of them."""
    bounds = query_start_loc_cpu[num_decodes:].numpy()
    bounds = bounds - bounds[0]
    request_ids = np.searchsorted(bounds[1:], local_ids, side="right").astype(np.int32)

    ranges = []
    for index, chunk in enumerate(chunks):
        start = int(np.searchsorted(request_ids, chunk.req_start_idx, side="left"))
        end = int(
            np.searchsorted(
                request_ids,
                chunk.req_start_idx + len(chunk.block_table),
                side="left",
            )
        )
        if end != start:
            ranges.append((index, start, end))

    covered = sum(end - start for _, start, end in ranges)
    assert covered == len(local_ids), (
        "ShardQ prefill chunks must cover every local token: "
        f"covered {covered}, local {len(local_ids)}"
    )
    return request_ids, ranges


class FlashMLASparseMetadataBuilder(
    SparseMLACommonMetadataBuilder[FlashMLASparseMetadata]
):
    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.UNIFORM_BATCH
    require_uniform_decodes: ClassVar[bool] = True
    metadata_cls = FlashMLASparseMetadata

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        cache_config = vllm_config.cache_config
        parallel_config = vllm_config.parallel_config

        num_q_heads = self.model_config.get_num_attention_heads(parallel_config)
        if current_platform.is_device_capability_family(100):
            threshold = {8: 128, 16: 128, 32: 128, 64: 256, 128: 1024}.get(
                num_q_heads, 1024
            )
        else:
            threshold = {16: 128, 32: 128, 64: 256, 128: 256}.get(num_q_heads, 256)
        # Varlen decodes are safe under DCP: causality comes from the
        # indexer's top-k indices, not from the kernel metadata.
        self._init_reorder_batch_threshold(
            threshold,
            supports_spec_as_decode=True,
            supports_dcp_with_varlen=(parallel_config.cp_kv_cache_interleave_size == 1),
        )

        self.num_heads = self.model_config.get_num_attention_heads(parallel_config)

        self.use_fp8_kv_cache = (
            cache_config.cache_dtype in QUANTIZED_DS_MLA_CACHE_FORMATS
        )
        max_num_seqs = vllm_config.scheduler_config.max_num_seqs
        # Shape: [max_num_seqs], all elements = topk_tokens (constant for full-CG)
        self.topk_tokens_tensor = torch.full(
            (max_num_seqs,), self.topk_tokens, device=device, dtype=torch.int32
        )
        # Shape: [max_num_seqs], all elements = max_model_len
        self.max_model_len_tensor = torch.full(
            (max_num_seqs,),
            self.model_config.max_model_len,
            device=device,
            dtype=torch.int32,
        )
        # this is ignored by `flash_mla_with_kvcache` if indices not None
        self.dummy_block_table = torch.empty(
            (max_num_seqs, 1), dtype=torch.int32, device=self.device
        )

        # PCP+DCP attends prefill rows over the DCP-gathered KV, which only the
        # separate prefill/decode path can do.
        self.pcp_dcp_kv_gather = self.use_pcp and self.dcp_world_size > 1
        layer = vllm_config.compilation_config.static_forward_context[layer_names[0]]
        self.fp8_use_mixed_batch = layer.impl.fp8_use_mixed_batch

        if self.pcp_dcp_kv_gather and cache_config.cache_dtype != "fp8_ds_mla":
            raise NotImplementedError(
                "PCP+DCP sparse prefill gathers the KV through the fp8_ds_mla "
                f"upconvert; got a {cache_config.cache_dtype} cache"
            )
        # The bf16 kernel returns the LSE for every token and pads the
        # DCP-gathered heads itself, so only fp8 caches are restricted.
        if parallel_config.decode_context_parallel_size > 1 and self.use_fp8_kv_cache:
            if not self.fp8_use_mixed_batch and not self.pcp_dcp_kv_gather:
                raise NotImplementedError(
                    "DCP for FlashMLA sparse is only supported on the "
                    "mixed-batch fp8 path (num_heads < "
                    f"{MIN_HEADS_FOR_BF16_PREFILL}); the separate "
                    "prefill/decode path returns the LSE for decode tokens "
                    "only, while the DCP merge needs it for every token"
                )
            # The fp8 kernel runs on the DCP-gathered query heads: it pads them
            # to 64 or 128 at run time and FlashMLA builds its scheduler
            # metadata on the first call, so only its head limit applies.
            if self.use_pcp:
                gathered_num_heads = (
                    self.num_heads * parallel_config.tensor_parallel_size
                    if self.dcp_world_size > self.pcp_world_size
                    else self.num_heads
                )
            else:
                gathered_num_heads = (
                    self.num_heads * parallel_config.decode_context_parallel_size
                )
            if gathered_num_heads > FP8_SPARSE_DECODE_MAX_HEADS:
                raise NotImplementedError(
                    "DCP for FlashMLA sparse gathers "
                    f"{gathered_num_heads} query heads ({self.num_heads} per "
                    "rank); the fp8 sparse decode kernel runs at most "
                    f"{FP8_SPARSE_DECODE_MAX_HEADS}"
                )

    def _build_fp8_mixed_decode_prefill(
        self,
    ) -> FlashMLASparseMetadata.FP8KernelMetadata:
        """Build FP8 metadata treating MQA tokens as one batch.

        The scheduler initializes lazily from the runtime query shape, which may
        be the full batch or only decodes when prefills use dense MHA. This avoids
        the BF16 prefill kernel's head-padding overhead at high TP.
        """
        scheduler_metadata, _ = get_mla_metadata()
        return FlashMLASparseMetadata.FP8KernelMetadata(
            scheduler_metadata=scheduler_metadata,
            cache_lens=self.max_model_len_tensor[:1],
            dummy_block_table=self.dummy_block_table[:1],
        )

    def _build_fp8_separate_prefill_decode(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        metadata: FlashMLASparseMetadata,
    ) -> "FlashMLASparseMetadata.FP8SeparatePrefillDecode":
        num_tokens = common_attn_metadata.num_actual_tokens

        (num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens) = (
            metadata.num_decodes,
            metadata.num_prefills,
            metadata.num_decode_tokens,
            num_tokens - metadata.num_decode_tokens,
        )

        FP8Meta = FlashMLASparseMetadata.FP8SeparatePrefillDecode
        # PCP decode sharding can leave a rank with only its collective-padding
        # row when the global decode batch is smaller than the PCP world size.
        # The row has no actual query tokens and must not be interpreted as a
        # zero-length decode request by the sparse FP8 metadata builder.
        if num_tokens == 0:
            return FP8Meta()

        (
            active_num_decodes,
            num_decode_tokens,
            decode_query_len,
        ) = _resolve_decode_rows(
            common_attn_metadata.query_start_loc_cpu,
            common_attn_metadata.num_reqs,
            num_decodes,
            num_decode_tokens,
        )

        fp8_metadata = FP8Meta(
            num_decodes=active_num_decodes,
            num_prefills=num_prefills,
            num_decode_tokens=num_decode_tokens,
            num_prefill_tokens=num_prefill_tokens,
        )

        # Extract prefill sequence lengths (context + query, not just query)
        # Decode requests come first in the batch, prefill requests follow
        prefill_request_id = None
        prefill_workspace_starts = None
        prefill_chunks = None

        # For pure decode batches, prefill_request_id will be None
        # For mixed batches, it will have -1 for decode and request_id for prefill
        if num_prefills > 0:
            # Upper bound is exact for prefill rows (the `[num_decodes:]`
            # slice below), so no D2H sync is needed.
            seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
            assert seq_lens_cpu is not None
            query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu

            prefill_seq_lens_cpu = seq_lens_cpu[num_decodes:]
            # Chunk prefill requests to fit within workspace size
            max_prefill_buffer_size = get_prefill_workspace_size(self.vllm_config)
            # Workspace rows per entry, and the prefill rows each entry covers.
            workspace_rows = prefill_seq_lens_cpu
            row_bounds = np.arange(num_prefills + 1)
            prefill_block_table = common_attn_metadata.block_table_tensor[num_decodes:]
            prefill_seq_lens = common_attn_metadata.seq_lens[num_decodes:]
            context_starts = None
            if self.pcp_dcp_kv_gather:
                context_starts = common_attn_metadata.dcp_request_context_starts_cpu
                # One entry per request, holding this rank's KV shard: the
                # all-gather of every rank's shard is the whole context.
                # A dummy batch bypasses the PCP manager: one row per request,
                # so the row's own extent is the request's.
                row_req_idx = common_attn_metadata.req_idx
                if row_req_idx is None:
                    row_req_idx = np.arange(common_attn_metadata.num_reqs)
                shard_rows_cpu = common_attn_metadata.dcp_local_seq_lens_cpu_upper_bound
                if shard_rows_cpu is None:
                    shard_rows_cpu = get_dcp_local_seq_lens(
                        seq_lens_cpu,
                        self.dcp_world_size,
                        0,
                        self.cp_kv_cache_interleave_size,
                    )
                row_bounds, rows_per_rank = gathered_prefill_shards(
                    row_req_idx[num_decodes:], shard_rows_cpu[num_decodes:].numpy()
                )
                workspace_rows = torch.from_numpy(rows_per_rank.astype(np.int32))
                max_prefill_buffer_size //= self.dcp_world_size
                entry_rows = async_tensor_h2d(row_bounds[:-1], device=self.device)
                prefill_block_table = prefill_block_table.index_select(0, entry_rows)
                prefill_seq_lens = prefill_seq_lens.index_select(0, entry_rows)
            num_entries = len(workspace_rows)

            # Build prefill_request_id: -1 for decode, request index for
            # prefill. This enables a single
            # convert_logical_index_to_physical_index call for all tokens
            prefill_request_id = torch.full(
                (num_tokens,), -1, dtype=torch.int32, device=self.device
            )
            # Map prefill tokens to their request IDs (0, 1, 2, ...)
            for req_idx in range(num_entries):
                # Get query token range for this prefill request
                req_query_start = query_start_loc_cpu[
                    num_decodes + int(row_bounds[req_idx])
                ]
                req_query_end = query_start_loc_cpu[
                    num_decodes + int(row_bounds[req_idx + 1])
                ]
                prefill_request_id[req_query_start:req_query_end] = req_idx

            # will be adjusted by chunk loop
            prefill_workspace_starts_cpu = torch.zeros(
                num_entries, dtype=torch.int32, pin_memory=True
            )
            prefill_workspace_starts_cpu[1:] = torch.cumsum(workspace_rows[:-1], dim=0)
            # populated by non-blocking copy after prefill_workspace_starts_cpu is
            # updated by each chunk
            prefill_workspace_starts = torch.empty(
                num_entries, dtype=torch.int32, device=self.device
            )

            chunk_bounds = split_prefill_chunks(workspace_rows, max_prefill_buffer_size)

            prefill_chunks = []
            for chunk_start, chunk_end in chunk_bounds:
                # Adjust workspace_starts in-place per chunk to be
                # 0-indexed within each chunk
                # Example: seq_lens=[10,15,20,5], chunks=[[0,2],[2,4]]
                #   Initial: workspace_starts=[0,10,25,45]
                #   After:   workspace_starts=[0,10,0,20]
                #           (chunk 0 starts at 0, chunk 1 starts at 0)
                offset = prefill_workspace_starts_cpu[chunk_start].item()
                prefill_workspace_starts_cpu[chunk_start:chunk_end] -= offset

                chunk_tot_seqlen = workspace_rows[chunk_start:chunk_end].sum()
                token_start = query_start_loc_cpu[
                    num_decodes + int(row_bounds[chunk_start])
                ].item()
                token_end = query_start_loc_cpu[
                    num_decodes + int(row_bounds[chunk_end])
                ].item()
                tokens_slice = slice(token_start, token_end)

                # Create chunk view of gpu tensor
                chunk_workspace_starts = prefill_workspace_starts[chunk_start:chunk_end]
                chunk_block_table = prefill_block_table[chunk_start:chunk_end]
                chunk_seq_lens = prefill_seq_lens[chunk_start:chunk_end]
                context_start = None
                if context_starts is not None and chunk_end - chunk_start == 1:
                    first_row = num_decodes + int(row_bounds[chunk_start])
                    context_start = int(context_starts[first_row])

                prefill_chunks.append(
                    FP8Meta.Prefill.Chunk(
                        tokens_slice=tokens_slice,
                        block_table=chunk_block_table,
                        req_start_idx=chunk_start,
                        workspace_starts=chunk_workspace_starts,
                        chunk_tot_seqlen=chunk_tot_seqlen,
                        seq_lens=chunk_seq_lens,
                        context_start=context_start,
                    )
                )

            prefill_workspace_starts.copy_(
                prefill_workspace_starts_cpu, non_blocking=True
            )

            fp8_metadata.prefill = FP8Meta.Prefill(
                request_ids=prefill_request_id,
                workspace_starts=prefill_workspace_starts,
                chunks=prefill_chunks,
            )

        if active_num_decodes > 0:
            if self.pcp_dcp_kv_gather:
                # Decode rows take the mixed-batch kernel call, which returns
                # the LSE the DCP merge needs.
                kernel_meta = self._build_fp8_mixed_decode_prefill()
            else:
                # Use padded head count since that's what the kernel will see
                scheduler_metadata, _ = get_mla_metadata()

                kernel_meta = FlashMLASparseMetadata.FP8KernelMetadata(
                    scheduler_metadata=scheduler_metadata,
                    dummy_block_table=self.dummy_block_table[:active_num_decodes],
                    cache_lens=self.max_model_len_tensor[:active_num_decodes],
                )
            fp8_metadata.decode = FP8Meta.Decode(
                seq_lens=common_attn_metadata.seq_lens[:active_num_decodes],
                kernel_metadata=kernel_meta,
                decode_query_len=decode_query_len,
            )

        return fp8_metadata

    def _build_fp8_separate_prefill_decode_local(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        metadata: FlashMLASparseMetadata,
    ) -> "FlashMLASparseMetadata.FP8SeparatePrefillDecode":
        """Narrow the separate prefill metadata to a ShardQ rank's tokens,
        keeping the full batch's chunks."""
        assert not self.pcp_dcp_kv_gather
        full = metadata.fp8_extra_metadata
        assert isinstance(full, FlashMLASparseMetadata.FP8SeparatePrefillDecode)
        prefill = full.prefill
        assert prefill is not None
        assert metadata.shardq is not None
        local_ids = metadata.shardq.local_token_ids_cpu
        assert local_ids is not None

        local_request_ids, chunk_ranges = _localize_prefill_chunks(
            common_attn_metadata.query_start_loc_cpu,
            metadata.num_decodes,
            prefill.chunks,
            local_ids,
        )
        chunks = [
            replace(prefill.chunks[index], tokens_slice=slice(start, end))
            for index, start, end in chunk_ranges
        ]

        FP8Meta = FlashMLASparseMetadata.FP8SeparatePrefillDecode
        return FP8Meta(
            num_prefills=full.num_prefills,
            num_prefill_tokens=len(local_ids),
            prefill=FP8Meta.Prefill(
                request_ids=async_tensor_h2d(local_request_ids, device=self.device),
                workspace_starts=prefill.workspace_starts,
                chunks=chunks,
            ),
            is_shardq_local=True,
        )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> FlashMLASparseMetadata:
        metadata = super().build(common_prefix_len, common_attn_metadata, fast_build)

        metadata.fp8_use_mixed_batch = self.fp8_use_mixed_batch
        if self.use_fp8_kv_cache:
            if self.fp8_use_mixed_batch:
                metadata.fp8_extra_metadata = self._build_fp8_mixed_decode_prefill()
            else:
                metadata.fp8_extra_metadata = self._build_fp8_separate_prefill_decode(
                    common_attn_metadata, metadata
                )
        if metadata.shardq is not None:
            # ShardQ's tokens run in their own kernel call, with all heads, so
            # they need their own metadata.
            shardq_metadata = metadata.shardq.attn_metadata
            assert isinstance(shardq_metadata, FlashMLASparseMetadata)
            shardq_metadata.fp8_use_mixed_batch = self.fp8_use_mixed_batch
            shardq_metadata.fp8_extra_metadata = (
                self._build_fp8_mixed_decode_prefill()
                if self.fp8_use_mixed_batch
                else self._build_fp8_separate_prefill_decode_local(
                    common_attn_metadata, metadata
                )
            )

        return metadata


class FlashMLASparseImpl(SparseMLACommonImpl[FlashMLASparseMetadata]):
    supports_shardq: ClassVar[bool] = True
    can_return_lse_for_decode: bool = True
    supports_dcp: bool = True
    supports_mtp_with_cp_non_trivial_interleave_size: bool = True

    @staticmethod
    def _compute_fp8_decode_padded_heads(num_heads: int) -> int:
        # FP8 decode kernel only supports h_q = 64 or 128
        # Compute padded head count for decode
        return 64 if num_heads <= 64 else 128

    def _compute_fp8_mixed_batch(
        self, num_heads: int, vllm_config: VllmConfig, sliding_window: int | None
    ) -> bool:
        """Return this layer's fp8 mixed-batch decision. The metadata builder
        reads the result. `sliding_window` is only read by model overrides."""
        return use_fp8_mixed_batch(
            num_heads,
            vllm_config.attention_config.hisparse_config is not None,
            self.pcp_dcp_kv_gather,
        )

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
        self.softmax_scale = scale
        # Keep padded workspaces for kernels without small-head support.
        self.prefill_padding = 64
        self._sm_count = num_compute_units(torch.accelerator.current_device_index())
        # The SM90 sparse decode kernel asserts `topk_length == nullptr` for the
        # V3.2 cache layout ("V3.2 does not support dynamic topk length").
        self.fp8_supports_topk_length = current_platform.is_device_capability_family(
            100
        )

        # The kernels read queries as wide as the cache rows. A NoPE model on
        # fp8_ds_mla keeps the DeepSeek 576 layout: the cache writer zero-fills
        # the RoPE slot and forward_mqa zero-pads q_pe to match (q_pe . 0 = 0).
        self.q_head_size = head_size
        if kv_cache_dtype == "fp8_ds_mla" and self.qk_rope_head_dim == 0:
            self.q_head_size = self.kv_lora_rank + FP8_DS_MLA_ROPE_DIM
            # Dense-MHA prefill would gather the cache into a
            # kv_lora_rank-wide workspace, too narrow for the 576 rows.
            self.supports_dense_mha_prefill = False

        self.use_shardq = (
            self.use_shardq
            and kv_cache_dtype in QUANTIZED_DS_MLA_CACHE_FORMATS
            and num_heads < MIN_HEADS_FOR_BF16_PREFILL
        )

        vllm_config = get_current_vllm_config()
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        q_concat_heads = num_heads
        if not is_quantized_kv_cache(kv_cache_dtype):
            q_concat_heads = (
                (num_heads + self.prefill_padding - 1)
                // self.prefill_padding
                * self.prefill_padding
            )
        q_concat_shape = (max_tokens, q_concat_heads, self.q_head_size)
        if is_quantized_kv_cache(kv_cache_dtype):
            assert kv_cache_dtype in QUANTIZED_DS_MLA_CACHE_FORMATS, (
                "FlashMLA Sparse Attention backend only supports the "
                f"{sorted(QUANTIZED_DS_MLA_CACHE_FORMATS)} quantized kv-cache "
                f"dtypes, got {kv_cache_dtype}"
            )

        self.pcp_dcp_kv_gather = False
        self.fp8_use_mixed_batch = False
        self.kv_ce_overlap = None
        self.workspace_specs: list[tuple[tuple[int, ...], torch.dtype]] = [
            (q_concat_shape, torch.bfloat16)
        ]
        if kv_cache_dtype in QUANTIZED_DS_MLA_CACHE_FORMATS:
            assert vllm_config is not None and vllm_config.model_config is not None
            parallel_config = vllm_config.parallel_config
            self.pcp_dcp_kv_gather = (
                parallel_config.prefill_context_parallel_size > 1
                and parallel_config.decode_context_parallel_size > 1
            )
            self.fp8_use_mixed_batch = self._compute_fp8_mixed_batch(
                num_heads, vllm_config, sliding_window
            )
        if kv_cache_dtype in QUANTIZED_DS_MLA_CACHE_FORMATS and (
            not self.fp8_use_mixed_batch
        ):
            # Reserve the BF16 prefill workspace during initialization. Mixed
            # batch mode attends straight from the fp8 cache and never uses it.
            prefill_workspace_size = get_prefill_workspace_size(vllm_config)
            shard_rows = prefill_workspace_size
            if self.pcp_dcp_kv_gather:
                # PCP+DCP upconverts this rank's KV shard, then all-gathers the
                # shards into a workspace of the full prefill size.
                shard_rows //= parallel_config.decode_context_parallel_size
            self.prefill_workspace_shape = (shard_rows, self.q_head_size)
            gathered_rows = prefill_workspace_size
            if parallel_config.dcp_kv_prefetch:
                if self.pcp_dcp_kv_gather:
                    if kv_cache_dtype == "fp8_ds_mla":
                        # Post-attention start reuses one gathered context
                        # region sized for a single max-length request.
                        max_single_shard = dcp_shard_rows(
                            vllm_config.model_config.max_model_len,
                            parallel_config.decode_context_parallel_size,
                            0,
                            parallel_config.cp_kv_cache_interleave_size,
                        )
                        overlap_gathered_rows = min(
                            gathered_rows,
                            parallel_config.decode_context_parallel_size
                            * max_single_shard,
                        )
                        self.kv_ce_overlap = get_kv_ce_overlap(
                            get_dcp_group(),
                            torch.device(
                                "cuda", torch.accelerator.current_device_index()
                            ),
                            shard_rows,
                            overlap_gathered_rows,
                            self.q_head_size,
                            parallel_config.num_ubatches,
                            vllm_config.cache_config.block_size,
                            vllm_config.scheduler_config.max_num_batched_tokens,
                        )
                    if self.kv_ce_overlap is None:
                        logger.warning_once(
                            "dcp_kv_prefetch needs the fp8_ds_mla KV cache, "
                            "symmetric memory across the DCP group and a single "
                            "micro-batch; using the serial KV all-gather."
                        )
                elif self.dcp_world_size > 1:
                    logger.info_once(
                        "dcp_kv_prefetch: TP+DCP sparse attention attends local "
                        "KV shards without a DCP KV gather; leaving it inactive."
                    )
            if self.kv_ce_overlap is not None:
                # Overlap owns the shard buffer and a single-request gathered
                # region; keep the shared gathered workspace only when
                # multi-request serial chunks can exceed that single region.
                shard_rows = 1
                if self.kv_ce_overlap.gathered_capacity >= gathered_rows:
                    gathered_rows = 1
            self.workspace_specs.append(
                ((shard_rows, self.q_head_size), torch.bfloat16)
            )
            if self.pcp_dcp_kv_gather:
                self.workspace_specs.append(
                    ((gathered_rows, self.q_head_size), torch.bfloat16)
                )
            prefill_query_heads = num_heads
            if self.pcp_dcp_kv_gather and self.dcp_world_size > self.pcp_world_size:
                prefill_query_heads *= parallel_config.tensor_parallel_size
            padded_head_rows = max_tokens * round_up(
                prefill_query_heads, self.prefill_padding
            )
            if self.use_shardq and not self.fp8_use_mixed_batch:
                padded_head_rows = max(
                    padded_head_rows,
                    shardq_rank_tokens(vllm_config, max_tokens)
                    * round_up(
                        num_heads * parallel_config.tensor_parallel_size,
                        self.prefill_padding,
                    ),
                )
            self.workspace_specs.extend(
                (shape, torch.bfloat16)
                for shape in (
                    (padded_head_rows * self.q_head_size,),
                    (padded_head_rows * self.kv_lora_rank,),
                    (max_tokens, prefill_query_heads, self.kv_lora_rank),
                )
            )
        # Reserve capacity without retaining views that prevent old storage
        # from being released when another layer grows the shared workspace.
        current_workspace_manager().get_simultaneous(*self.workspace_specs)

        # Transient peak of one mixed-batch kernel call, claimed in the profile
        # run (which returns before attention). flash_mla_with_kvcache sizes
        # its split-KV accumulators by b + num_sm_parts splits.
        self.mixed_batch_profile_bytes = 0
        if self.fp8_use_mixed_batch:
            self.mixed_batch_profile_bytes = self._mixed_batch_peak_bytes(
                max_tokens, num_heads
            )
            if self.use_shardq:
                # A ShardQ call attends this rank's token slice with all heads.
                tp_size = vllm_config.parallel_config.tensor_parallel_size
                self.mixed_batch_profile_bytes = max(
                    self.mixed_batch_profile_bytes,
                    self._mixed_batch_peak_bytes(
                        shardq_rank_tokens(vllm_config, max_tokens),
                        num_heads * tp_size,
                    ),
                )

    def _mixed_batch_peak_bytes(self, num_tokens: int, num_heads: int) -> int:
        heads = self._compute_fp8_decode_padded_heads(num_heads)
        chunk = min(num_tokens, fp8_mixed_batch_chunk_tokens(num_heads))
        num_splits = 1 + max(1, num_compute_units() // chunk)
        per_token = (
            heads * self.q_head_size * 2  # head-padded Q
            + heads * 512 * 2  # output
            + heads * 4  # LSE
            + num_splits * heads * (512 + 1) * 4  # o_accum, lse_accum
        )
        peak = chunk * per_token
        if num_tokens > chunk:
            # The chunked path's assembled output.
            peak += num_tokens * num_heads * 512 * 2
        return peak

    def reserve_workspace(self) -> None:
        if self.mixed_batch_profile_bytes > 0:
            _ = torch.empty(
                self.mixed_batch_profile_bytes,
                dtype=torch.uint8,
                device=current_platform.device_type,
            )

    def _forward_bf16_kv(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        attn_metadata: FlashMLASparseMetadata,
        actual_num_heads: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        index_group = self.index_group
        if isinstance(index_group, HiSparseMLAIndexGroup):
            cache = index_group.cache(self.index_group_index)
        else:
            cache = None
        block_table = attn_metadata.block_table
        # req_id_per_token covers the whole batch; slice it to the MQA tokens
        # (q may exclude prefill tokens routed to dense MHA).
        req_id_per_token = attn_metadata.req_id_per_token[: topk_indices.shape[0]]
        decode_out: torch.Tensor | None = None
        if cache is not None:
            assert isinstance(index_group, HiSparseMLAIndexGroup)
            num_decode_tokens = attn_metadata.num_decode_tokens
            if num_decode_tokens < q.shape[0] and cache.all_context_pages_on_device:
                physical_topk, lengths = index_group.convert_logical_to_physical_topk(
                    self.index_group_index,
                    topk_indices,
                    attn_metadata,
                    block_stride_rows=None,
                    return_valid_counts=True,
                )
                return self._bf16_flash_mla_kernel(
                    q,
                    index_group.physical_kv_cache(self.index_group_index),
                    physical_topk,
                    lengths,
                    actual_num_heads,
                )
            if num_decode_tokens > 0:
                decode_topk, decode_lengths = (
                    index_group.convert_logical_to_physical_topk(
                        self.index_group_index,
                        topk_indices[:num_decode_tokens],
                        attn_metadata,
                        block_stride_rows=None,
                        return_valid_counts=True,
                    )
                )
                decode_out, _ = self._bf16_flash_mla_kernel(
                    q[:num_decode_tokens],
                    index_group.physical_kv_cache(self.index_group_index),
                    decode_topk,
                    decode_lengths,
                    actual_num_heads,
                )
                if num_decode_tokens == q.shape[0]:
                    return decode_out, None
                q = q[num_decode_tokens:]
                topk_indices = topk_indices[num_decode_tokens:]
            kv_c_and_k_pe_cache, block_table, req_id_per_token = (
                index_group.stage_prefill_rows(
                    self.index_group_index, kv_c_and_k_pe_cache, attn_metadata
                )
            )
        # Convert per-request indices to global slots (decode) or workspace offsets.
        kv_rows, block_stride_rows = flat_kv_row_view(
            kv_c_and_k_pe_cache, attn_metadata.block_size
        )
        decode_only = (
            attn_metadata.num_decode_tokens
            == attn_metadata.num_actual_tokens
            == topk_indices.shape[0]
        )
        uses_host_cache = isinstance(index_group, HiSparseMLAIndexGroup)
        if self.dcp_world_size > 1:
            # The indexer emits global token ids; keep this rank's shard and
            # pack its local slots to the front of each row for topk_length.
            topk_indices, topk_length = triton_filter_and_convert_dcp_index(
                req_id_per_token,
                block_table,
                topk_indices,
                dcp_size=self.dcp_world_size,
                dcp_rank=self.dcp_rank,
                cp_kv_cache_interleave_size=attn_metadata.cp_kv_cache_interleave_size,
                BLOCK_SIZE=attn_metadata.block_size,
                BLOCK_STRIDE_ROWS=block_stride_rows,
                NUM_TOPK_TOKENS=topk_indices.shape[1],
                return_valid_counts=True,
            )
        elif not uses_host_cache and decode_only:
            topk_indices, topk_length = self._convert_logical_to_physical_topk(
                topk_indices,
                attn_metadata,
                block_stride_rows=block_stride_rows,
                return_valid_counts=True,
            )
        else:
            topk_indices, topk_length = triton_convert_req_index_to_global_index(
                req_id_per_token,
                block_table,
                topk_indices,
                BLOCK_SIZE=attn_metadata.block_size,
                BLOCK_STRIDE_ROWS=block_stride_rows,
                NUM_TOPK_TOKENS=topk_indices.shape[1],
                return_valid_counts=True,
            )

        attn_out, lse = self._bf16_flash_mla_kernel(
            q,
            kv_rows,
            topk_indices,
            topk_length,
            actual_num_heads,
        )
        if self.need_to_return_lse_for_decode:
            # The kernel returns (0, +inf) for rows where this rank owns none
            # of the selected tokens; (0, -inf) is the identity element of the
            # cross-rank LSE merge, so it drops this rank from those rows.
            lse.masked_fill_((topk_length == 0).view(-1, 1), float("-inf"))
            # The head-padding slice leaves `attn_out` non-contiguous, and the
            # DCP combines (reduce_scatter, direct A2A) need packed heads.
            return attn_out.contiguous(), lse
        if decode_out is None:
            return attn_out, lse
        return torch.cat([decode_out, attn_out], dim=0), None

    def _gather_prefill_chunk(
        self,
        chunk: "FlashMLASparseMetadata.FP8SeparatePrefillDecode.Prefill.Chunk",
        shard: torch.Tensor,
        topk_indices: torch.Tensor,
        attn_metadata: FlashMLASparseMetadata,
        prefill_meta: "FlashMLASparseMetadata.FP8SeparatePrefillDecode.Prefill",
        joined_kv: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """All-gather this rank's upconverted KV shard so the chunk's rows attend
        the whole context, and map their top-k onto the rank-major result.

        `joined_kv` is the context the KV prefetch already gathered.
        """
        shard_rows = int(chunk.chunk_tot_seqlen)
        gathered_kv = joined_kv
        if gathered_kv is None:
            if (
                self.kv_ce_overlap is not None
                and self.dcp_world_size * shard_rows
                <= self.kv_ce_overlap.gathered_capacity
            ):
                gathered_kv = self.kv_ce_overlap.serial_region(chunk)
            else:
                _, _, gathered_kv_workspace, *_ = (
                    current_workspace_manager().get_simultaneous(*self.workspace_specs)
                )
                gathered_kv = gathered_kv_workspace[: self.dcp_world_size * shard_rows]
            dist.all_gather_into_tensor(
                gathered_kv, shard, group=get_dcp_group().device_group
            )

        topk_indices, topk_length = self._convert_prefill_topk(
            chunk, topk_indices, attn_metadata, prefill_meta
        )
        return gathered_kv, topk_indices, topk_length

    def _convert_prefill_topk(
        self,
        chunk: "FlashMLASparseMetadata.FP8SeparatePrefillDecode.Prefill.Chunk",
        topk_indices: torch.Tensor,
        attn_metadata: FlashMLASparseMetadata,
        prefill_meta: "FlashMLASparseMetadata.FP8SeparatePrefillDecode.Prefill",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map a PCP+DCP chunk's top-k onto its rank-major gathered context."""
        tokens = chunk.tokens_slice
        return triton_convert_req_index_to_global_index(
            attn_metadata.req_id_per_token[tokens],
            attn_metadata.block_table,
            topk_indices,
            BLOCK_SIZE=attn_metadata.block_size,
            NUM_TOPK_TOKENS=topk_indices.shape[1],
            HAS_PREFILL_WORKSPACE=True,
            prefill_workspace_request_ids=prefill_meta.request_ids[tokens],
            prefill_workspace_starts=prefill_meta.workspace_starts,
            prefill_workspace_rank_stride=int(chunk.chunk_tot_seqlen),
            dcp_size=self.dcp_world_size,
            dcp_rank=self.dcp_rank,
            cp_kv_cache_interleave_size=attn_metadata.cp_kv_cache_interleave_size,
            return_valid_counts=True,
        )

    def _forward_fp8_kv_separate_prefill_decode(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        attn_metadata: FlashMLASparseMetadata,
        layer: AttentionLayer | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """The lse covers the decode rows and is only returned under PCP+DCP."""
        fp8_metadata = attn_metadata.fp8_extra_metadata
        assert isinstance(fp8_metadata, FlashMLASparseMetadata.FP8SeparatePrefillDecode)
        num_decodes = fp8_metadata.num_decodes
        num_mqa_tokens = q.shape[0]
        if fp8_metadata.num_decode_tokens == 0 and fp8_metadata.num_prefill_tokens == 0:
            # Padding-only batch: this PCP rank owns no token this step, and
            # the padded row outputs are discarded by the caller. Key this on
            # the token counts (not the row counts) so inconsistent metadata
            # fails the asserts below instead of silently zeroing real rows.
            assert num_decodes == 0
            # PCP decode sharding is disabled under DCP, so a padding-only
            # rank only exists in PCP-only configs and never reaches the DCP
            # merge collective. Mirror the empty-LSE shape of the regular
            # no-decode fallback (q.shape[1], not self.num_heads).
            assert not self.pcp_dcp_kv_gather
            lse = None
            if self.need_to_return_lse_for_decode:
                lse = q.new_empty((0, q.shape[1]), dtype=torch.float32)
            attn_out = q.new_zeros(
                (num_mqa_tokens, self.num_heads, self.kv_lora_rank),
                dtype=torch.bfloat16,
            )
            return attn_out, lse
        num_decode_tokens = fp8_metadata.num_decode_tokens
        # Derived from the metadata decode-token count on purpose: a
        # padding-only batch reports zero decode tokens even though q still
        # carries padded rows, so it must report zero prefill tokens too.
        num_prefill_tokens = num_mqa_tokens - num_decode_tokens
        assert num_prefill_tokens in (0, fp8_metadata.num_prefill_tokens), (
            "FP8 sparse MLA expects either the decode subset or the full batch"
        )

        decode_topk: torch.Tensor | None = None
        index_group = self.index_group
        uses_host_cache = isinstance(index_group, HiSparseMLAIndexGroup)
        if uses_host_cache and self.kv_ce_overlap is not None:
            raise ValueError("dcp_kv_prefetch does not support HiSparse.")
        if uses_host_cache and num_decode_tokens > 0:
            decode_topk = topk_indices[:num_decode_tokens]

        prefill_ready = None
        if num_prefill_tokens > 0 and uses_host_cache:
            assert fp8_metadata.prefill is not None
            first_chunk = fp8_metadata.prefill.chunks[0]
            assert isinstance(index_group, HiSparseMLAIndexGroup)
            _, prefill_bf16_workspace, *_ = (
                current_workspace_manager().get_simultaneous(*self.workspace_specs)
            )
            prefill_ready = index_group.gather_fp8_prefill(
                self.index_group_index,
                kv_c_and_k_pe_cache,
                prefill_bf16_workspace[: first_chunk.chunk_tot_seqlen],
                first_chunk.block_table,
                first_chunk.workspace_starts,
                len(first_chunk.block_table),
                attn_metadata,
                first_chunk.req_start_idx,
            )

        prefill_request_ids = None
        prefill_workspace_starts = None
        has_prefill_workspace = False
        if num_prefill_tokens > 0:
            assert fp8_metadata.prefill is not None
            prefill_request_ids = fp8_metadata.prefill.request_ids
            prefill_workspace_starts = fp8_metadata.prefill.workspace_starts
            has_prefill_workspace = True

        # Convert per-request indices to global slots (decode) or workspace
        # offsets (prefill).
        # For FP8 cache: prefill uses workspace mapping (upconverted to BF16)
        # For BF16 cache: always use global cache slots (no workspace)
        # prefill_workspace_starts has been adjusted in-place per chunk so
        # prefill indices automatically come out chunk-local
        # Under PCP+DCP the decode rows are converted by the mixed-batch call
        # and the prefill rows per chunk, against the gathered workspace.
        lse: torch.Tensor | None = None
        topk_length: torch.Tensor | None = None
        kv_pages, block_stride_rows = _fp8_kv_pages(
            kv_c_and_k_pe_cache, attn_metadata.block_size
        )
        if self.pcp_dcp_kv_gather:
            pass
        elif num_prefill_tokens == 0 and not uses_host_cache:
            topk_indices, topk_length = self._convert_logical_to_physical_topk(
                topk_indices,
                attn_metadata,
                block_stride_rows=block_stride_rows,
                return_valid_counts=True,
            )
        elif num_prefill_tokens > 0:
            topk_indices, topk_length = triton_convert_req_index_to_global_index(
                attn_metadata.req_id_per_token[: topk_indices.shape[0]],
                attn_metadata.block_table,
                topk_indices,
                BLOCK_SIZE=attn_metadata.block_size,
                BLOCK_STRIDE_ROWS=block_stride_rows,
                NUM_TOPK_TOKENS=topk_indices.shape[1],
                HAS_PREFILL_WORKSPACE=has_prefill_workspace,
                prefill_workspace_request_ids=prefill_request_ids,
                prefill_workspace_starts=prefill_workspace_starts,
                return_valid_counts=True,
            )

        fp8_metadata = attn_metadata.fp8_extra_metadata
        assert isinstance(fp8_metadata, FlashMLASparseMetadata.FP8SeparatePrefillDecode)

        def _fp8_decode(
            q: torch.Tensor,
            topk_indices: torch.Tensor,
        ) -> torch.Tensor:
            assert fp8_metadata.decode is not None
            if self.pcp_dcp_kv_gather:
                # Attend this rank's KV shard; the LSE feeds the DCP merge.
                nonlocal lse
                out, lse = self._forward_fp8_kv_mixed_batch(
                    q,
                    kv_c_and_k_pe_cache,
                    topk_indices,
                    attn_metadata,
                    kernel_metadata=fp8_metadata.decode.kernel_metadata,
                )
                return out
            if uses_host_cache:
                return self._host_backed_fp8_decode(
                    q,
                    topk_indices,
                    attn_metadata,
                    fp8_metadata.decode.kernel_metadata,
                    num_decodes,
                )
            # Reshape q: (num_decode_tokens, num_heads, head_dim)
            #         -> (num_decodes, seq_len, num_heads, head_dim)
            q = reshape_query_for_spec_decode(q, num_decodes)
            seq_len = q.shape[1]
            # Reshape topk_indices: (num_decode_tokens, topk)
            #                    -> (num_decodes, seq_len, topk)
            topk_indices = topk_indices.view(num_decodes, seq_len, -1)
            attn_out, _ = self._fp8_flash_mla_kernel(
                q=q,
                kv_c_and_k_pe_cache=kv_pages,
                topk_indices=topk_indices,
                kernel_metadata=fp8_metadata.decode.kernel_metadata,
            )
            # Reshape output: (num_decodes, seq_len, num_heads, head_dim_v)
            #              -> (num_decode_tokens, num_heads, head_dim_v)
            return reshape_attn_output_for_spec_decode(attn_out)

        # Pure decode: direct call without allocation
        if num_decode_tokens > 0 and num_prefill_tokens == 0:
            assert fp8_metadata.decode is not None
            attn_out = _fp8_decode(
                q, decode_topk if decode_topk is not None else topk_indices
            )
        else:
            _, prefill_bf16_workspace, *_, padded_out, compact_out = (
                current_workspace_manager().get_simultaneous(*self.workspace_specs)
            )
            padded_heads = round_up(q.shape[1], self.prefill_padding)
            padded_out = padded_out[
                : num_mqa_tokens * padded_heads * self.kv_lora_rank
            ].view(num_mqa_tokens, padded_heads, self.kv_lora_rank)
            if fp8_metadata.is_shardq_local:
                attn_out = padded_out[:, : q.shape[1]]
            else:
                attn_out = compact_out[:num_mqa_tokens]

            if num_decode_tokens > 0:
                attn_out[:num_decode_tokens] = _fp8_decode(
                    q[:num_decode_tokens],
                    decode_topk
                    if decode_topk is not None
                    else topk_indices[:num_decode_tokens],
                )

            assert fp8_metadata.prefill is not None
            overlap = self.kv_ce_overlap
            step_scheduled = False
            if overlap is not None:
                assert layer is not None
                step_info, step_scheduled = _pcp_dcp_prefill_step()
                overlap.begin_layer(
                    layer,
                    get_forward_context(),
                    _kv_ce_overlap_prefill,
                    num_decode_tokens,
                    attn_metadata.cp_kv_cache_interleave_size,
                    step_info,
                )
            for chunk_index, chunk in enumerate(fp8_metadata.prefill.chunks):
                chunk_workspace = prefill_bf16_workspace[: chunk.chunk_tot_seqlen]
                joined_kv = None
                if overlap is not None:
                    chunk_workspace = overlap.shard_view(chunk.chunk_tot_seqlen)
                    joined_kv = overlap.join(chunk, scheduled=step_scheduled)
                if uses_host_cache and chunk_index > 0:
                    assert isinstance(index_group, HiSparseMLAIndexGroup)
                    prefill_ready = index_group.gather_fp8_prefill(
                        self.index_group_index,
                        kv_c_and_k_pe_cache,
                        chunk_workspace,
                        chunk.block_table,
                        chunk.workspace_starts,
                        len(chunk.block_table),
                        attn_metadata,
                        chunk.req_start_idx,
                    )
                if joined_kv is not None:
                    # The KV prefetch already holds the gathered context.
                    pass
                elif uses_host_cache:
                    assert prefill_ready is not None
                    current_stream().wait_event(prefill_ready)
                elif self.kv_cache_dtype == "fp8_ds_mla":
                    ops.cp_gather_and_upconvert_fp8_kv_cache(
                        kv_c_and_k_pe_cache,
                        chunk_workspace,
                        chunk.block_table,
                        chunk.workspace_starts,
                        len(chunk.block_table),
                    )
                else:
                    ops.cp_gather_and_upconvert_nvfp4_kv_cache(
                        kv_c_and_k_pe_cache.view(torch.uint8),
                        chunk_workspace,
                        chunk.block_table,
                        chunk.workspace_starts,
                        len(chunk.block_table),
                    )

                chunk_q = q[chunk.tokens_slice]
                if self.pcp_dcp_kv_gather:
                    chunk_workspace, chunk_topk_indices_workspace, chunk_topk_length = (
                        self._gather_prefill_chunk(
                            chunk,
                            chunk_workspace,
                            topk_indices[chunk.tokens_slice],
                            attn_metadata,
                            fp8_metadata.prefill,
                            joined_kv,
                        )
                    )
                else:
                    chunk_topk_indices_workspace = topk_indices[chunk.tokens_slice]
                    assert topk_length is not None
                    chunk_topk_length = topk_length[chunk.tokens_slice]

                chunk_out, chunk_lse = self._bf16_flash_mla_kernel(
                    chunk_q,
                    chunk_workspace,
                    chunk_topk_indices_workspace,
                    chunk_topk_length,
                    out=padded_out[chunk.tokens_slice],
                )
                if overlap is not None:
                    # Start the next layer after attention so the single
                    # gathered context region can be reused safely while
                    # overlapping o_proj, MoE, and the next layer's projections.
                    overlap.start_next()
                attn_out[chunk.tokens_slice].copy_(chunk_out)
                del chunk_out, chunk_lse

        if self.pcp_dcp_kv_gather and lse is None:
            # No decode rows: the DCP merge still expects an LSE, of no rows.
            lse = q.new_empty((0, q.shape[1]), dtype=torch.float32)
        return attn_out, lse

    def _forward_fp8_kv_mixed_batch(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        attn_metadata: FlashMLASparseMetadata,
        kernel_metadata: "FlashMLASparseMetadata.FP8KernelMetadata | None" = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Mixed batch FP8 forward path that treats all tokens as one batch.

        This is equivalent to main branch's approach and avoids the BF16
        prefill kernel which has head padding overhead when num_heads is small.
        Used when use_mixed_batch is True.

        The lse is only returned when DCP needs it, otherwise None.
        """
        fp8_metadata = kernel_metadata or attn_metadata.fp8_extra_metadata
        assert isinstance(fp8_metadata, FlashMLASparseMetadata.FP8KernelMetadata)

        block_table = attn_metadata.block_table
        # req_id_per_token covers the whole batch; slice it to the MQA tokens
        # (q may exclude prefill tokens routed to dense MHA).
        req_id_per_token = attn_metadata.req_id_per_token[: topk_indices.shape[0]]
        kv_pages, block_stride_rows = _fp8_kv_pages(
            kv_c_and_k_pe_cache, attn_metadata.block_size
        )
        topk_length: torch.Tensor | None = None
        if self.dcp_world_size > 1:
            # The indexer emits global token ids; keep this rank's shard and
            # convert to local slots. Without compaction the fp8 kernel masks
            # the scattered -1s natively. req_id is sliced to topk_indices rows
            # (the converter grids from req_id).
            use_topk_length = (
                self.fp8_supports_topk_length
                and topk_indices.shape[0] >= MIN_TOKENS_FOR_DCP_TOPK_LENGTH
            )
            converted = triton_filter_and_convert_dcp_index(
                req_id_per_token,
                block_table,
                topk_indices,
                dcp_size=self.dcp_world_size,
                dcp_rank=self.dcp_rank,
                cp_kv_cache_interleave_size=attn_metadata.cp_kv_cache_interleave_size,
                BLOCK_SIZE=attn_metadata.block_size,
                BLOCK_STRIDE_ROWS=block_stride_rows,
                NUM_TOPK_TOKENS=topk_indices.shape[1],
                compact_valid_to_front=use_topk_length,
                return_valid_counts=use_topk_length,
            )
            if use_topk_length:
                topk_indices, valid_counts = converted
                # The mixed batch packs every token into batch 0, so one length
                # covers all rows. It stays on device: no host sync.
                topk_length = valid_counts.max().to(torch.int32).view(1)
            else:
                topk_indices = converted
        else:
            # Convert per-request indices to global slots (decode) or workspace
            # offsets (prefill).
            decode_only = (
                attn_metadata.num_decode_tokens
                == attn_metadata.num_actual_tokens
                == topk_indices.shape[0]
            )
            if decode_only:
                topk_indices = self._convert_logical_to_physical_topk(
                    topk_indices,
                    attn_metadata,
                    block_stride_rows=block_stride_rows,
                    return_valid_counts=False,
                )
            else:
                topk_indices = triton_convert_req_index_to_global_index(
                    req_id_per_token,
                    block_table,
                    topk_indices,
                    BLOCK_SIZE=attn_metadata.block_size,
                    BLOCK_STRIDE_ROWS=block_stride_rows,
                    NUM_TOPK_TOKENS=topk_indices.shape[1],
                )

        num_tokens = q.shape[0]
        chunk_tokens = fp8_mixed_batch_chunk_tokens(q.shape[1])
        if num_tokens <= chunk_tokens:
            _attn_out, _lse = self._fp8_flash_mla_kernel(
                q=q.unsqueeze(0),  # add batch_dim: (T, H, D) -> (1, T, H, D)
                kv_c_and_k_pe_cache=kv_pages,
                topk_indices=topk_indices.unsqueeze(0),  # (T, topk) -> (1, T, topk)
                kernel_metadata=fp8_metadata,
                topk_length=topk_length,
            )
            # Output is (1, T, H, D_v), squeeze back to (T, H, D_v)
            out = _attn_out.squeeze(0)
            if _lse is not None:
                _lse = _lse.squeeze(0)
        else:
            # The kernel's head-padded Q, output and split-KV accumulators grow
            # with the token count (~400 KB per token at 64 padded heads), so
            # long prefill steps run in chunks. Tokens attend independently
            # (sparse indices), so chunking does not change the result.
            out = q.new_empty((num_tokens, q.shape[1], 512))
            _lse = q.new_empty((q.shape[1], num_tokens), dtype=torch.float32)
            chunk_metas = fp8_metadata.chunk_scheduler_metadata
            for start in range(0, num_tokens, chunk_tokens):
                end = min(num_tokens, start + chunk_tokens)
                # A scheduler metadata is reusable only for one query shape.
                if (sched := chunk_metas.get(end - start)) is None:
                    sched = chunk_metas[end - start] = get_mla_metadata()[0]
                chunk_out, chunk_lse = self._fp8_flash_mla_kernel(
                    q=q[start:end].unsqueeze(0),
                    kv_c_and_k_pe_cache=kv_pages,
                    topk_indices=topk_indices[start:end].unsqueeze(0),
                    kernel_metadata=replace(fp8_metadata, scheduler_metadata=sched),
                    topk_length=topk_length,
                )
                out[start:end] = chunk_out[0]
                _lse[:, start:end] = chunk_lse[0]
                del chunk_out, chunk_lse

        if not self.need_to_return_lse_for_decode:
            return out, None

        # Kernel LSE is (H, T); the DCP merge consumes (T, H).
        lse = _lse.transpose(0, 1)
        # Rows where this rank owns none of the selected tokens have undefined
        # out/lse; (0, -inf) drops this rank from their cross-rank LSE merge.
        neutralize_dcp_empty_rows_(out, lse, topk_indices)
        # The head-padding slice above can leave `out` non-contiguous, and the
        # DCP combines (reduce_scatter, direct A2A) need packed heads.
        return out.contiguous(), lse

    def _fp8_flash_mla_kernel(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        kernel_metadata: FlashMLASparseMetadata.FP8KernelMetadata,
        topk_length: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # q shape: (batch, seq_len, num_heads, head_dim)
        actual_num_heads = q.size(2)
        padded_num_heads = self._compute_fp8_decode_padded_heads(actual_num_heads)

        # Pad query if needed (kernel only supports h_q = 64 or 128)
        if actual_num_heads < padded_num_heads:
            logger.warning_once(
                f"Padding num_heads from {actual_num_heads} to "
                f"{padded_num_heads} for FP8 sparse decode kernel"
            )
            q_padded = q.new_zeros((q.size(0), q.size(1), padded_num_heads, q.size(3)))
            q_padded[:, :, :actual_num_heads, :] = q
            q = q_padded

        out, lse = flash_mla_with_kvcache(
            q=q,
            k_cache=kv_c_and_k_pe_cache.view(torch.uint8).unsqueeze(-2),
            block_table=kernel_metadata.dummy_block_table,
            head_dim_v=512,
            cache_seqlens=kernel_metadata.cache_lens,
            # The shared schedule is only valid without `topk_length`; a fresh
            # one is rebuilt from this call's length.
            tile_scheduler_metadata=(
                kernel_metadata.scheduler_metadata
                if topk_length is None
                else get_mla_metadata()[0]
            ),
            is_fp8_kvcache=True,
            indices=topk_indices,
            softmax_scale=self.softmax_scale,
            topk_length=topk_length,
        )

        # Slice output and lse back to actual head count if we padded
        if actual_num_heads < padded_num_heads:
            out = out[:, :, :actual_num_heads, :]
            lse = lse[:, :actual_num_heads, :]

        return out, lse

    def _host_backed_fp8_decode(
        self,
        q: torch.Tensor,
        topk_indices: torch.Tensor,
        attn_metadata: FlashMLASparseMetadata,
        kernel_metadata: FlashMLASparseMetadata.FP8KernelMetadata,
        num_decodes: int,
    ) -> torch.Tensor:
        assert isinstance(self.index_group, HiSparseMLAIndexGroup)
        physical_topk = self.index_group.convert_logical_to_physical_topk(
            self.index_group_index,
            topk_indices,
            attn_metadata,
            block_stride_rows=None,
            return_valid_counts=False,
        )
        assert isinstance(physical_topk, torch.Tensor)
        q = reshape_query_for_spec_decode(q, num_decodes)
        physical_topk = physical_topk.view(num_decodes, q.shape[1], -1)
        hot_cache = self.index_group.physical_kv_cache(self.index_group_index)
        hot_rows, _ = flat_kv_row_view(hot_cache, hot_cache.shape[1])
        output, _ = self._fp8_flash_mla_kernel(
            q=q,
            kv_c_and_k_pe_cache=hot_rows.unsqueeze(1),
            topk_indices=physical_topk,
            kernel_metadata=kernel_metadata,
        )
        return reshape_attn_output_for_spec_decode(output)

    def _should_use_bf16_small_head_kernel(
        self, num_tokens: int, actual_num_heads: int
    ) -> bool:
        if not current_platform.is_device_capability_family(90):
            return False
        if actual_num_heads not in (8, 16, 32):
            return False

        # Each query launches one CTA. These empirical token-per-SM cutoffs
        # favor padding for small batches; 32 heads use a higher cutoff.
        # They are performance heuristics, not correctness requirements.
        min_tokens_per_sm = 2 if actual_num_heads == 32 else 1
        return num_tokens > self._sm_count * min_tokens_per_sm

    def _bf16_flash_mla_kernel(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        topk_indices: torch.Tensor,
        topk_length: torch.Tensor | None = None,
        actual_num_heads: int | None = None,
        out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        num_tokens = q.shape[0]
        if kv_c_and_k_pe_cache.dim() == 3:
            kv_c_and_k_pe_cache, _ = flat_kv_row_view(
                kv_c_and_k_pe_cache, kv_c_and_k_pe_cache.shape[1]
            )
        kv_c_and_k_pe_cache = kv_c_and_k_pe_cache.view(
            -1, 1, kv_c_and_k_pe_cache.shape[-1]
        )

        # DCP can all-gather heads before this call.
        if actual_num_heads is None:
            actual_num_heads = q.shape[1]
        padded_num_heads = (
            (actual_num_heads + self.prefill_padding - 1)
            // self.prefill_padding
            * self.prefill_padding
        )
        if self._should_use_bf16_small_head_kernel(num_tokens, actual_num_heads):
            q = q[:, :actual_num_heads]
            if out is not None:
                out = out[:, :actual_num_heads]
        elif q.shape[1] < padded_num_heads:
            logger.warning_once(
                f"Padding num_heads from {actual_num_heads} to "
                f"{padded_num_heads} for BF16 sparse prefill kernel"
            )
            if out is None:
                q_padded = q.new_empty((q.shape[0], padded_num_heads, q.shape[2]))
            else:
                *_, q_padded, _, _ = current_workspace_manager().get_simultaneous(
                    *self.workspace_specs
                )
                q_padded = q_padded[: num_tokens * padded_num_heads * q.shape[2]].view(
                    num_tokens, padded_num_heads, q.shape[2]
                )
                q_padded[:, actual_num_heads:].zero_()
            q_padded[:, :actual_num_heads, :] = q
            q = q_padded

        topk_indices = topk_indices.view(num_tokens, 1, -1)
        output, _, lse = flash_mla_sparse_fwd(
            q,
            kv_c_and_k_pe_cache,
            topk_indices,
            self.softmax_scale,
            topk_length=topk_length,
            out=out,
        )

        output = output[:, :actual_num_heads, :]
        lse = lse[:, :actual_num_heads]
        return output, lse

    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: FlashMLASparseMetadata,
        layer: AttentionLayer,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # NOTE(lucas): for the sparse FlashMLA kernels the kernels want to use
        # MQA 576/512 approach for both prefill and decode

        # Concatenate q if it's a tuple (ql_nope, q_pe)
        actual_num_heads = self.num_heads
        if isinstance(q, tuple):
            ql_nope, q_pe = q
            q_concat_buffer, *_ = current_workspace_manager().get_simultaneous(
                *self.workspace_specs
            )
            q = q_concat_buffer[: ql_nope.shape[0]]
            if q_pe.size(-1) == 0:
                # NoPE (GLM5Next): concat_mla_q requires rope_dim == 64,
                # copy directly into the head-padded buffer instead.
                q[:, : ql_nope.shape[1], : self.kv_lora_rank].copy_(ql_nope)
                if self.q_head_size > self.kv_lora_rank:
                    q[..., self.kv_lora_rank :].zero_()
            else:
                ops.concat_mla_q(ql_nope, q_pe, q)
        else:
            actual_num_heads = q.shape[1]
            if q.shape[-1] < self.q_head_size:
                # DCP gathers the unpadded NoPE query.
                q = F.pad(q, (0, self.q_head_size - q.shape[-1]))

        num_actual_toks = q.shape[0]

        # Get topk indices
        assert self.topk_indices_buffer is not None
        topk_start = attn_metadata.topk_start
        topk_indices = self.topk_indices_buffer[
            topk_start : topk_start + num_actual_toks
        ]

        use_fp8_cache = self.kv_cache_dtype in QUANTIZED_DS_MLA_CACHE_FORMATS

        lse: torch.Tensor | None = None

        if not use_fp8_cache:
            attn_out, bf16_lse = self._forward_bf16_kv(
                q,
                kv_c_and_k_pe_cache,
                topk_indices,
                attn_metadata,
                actual_num_heads,
            )
            if self.need_to_return_lse_for_decode:
                lse = bf16_lse
        elif attn_metadata.fp8_use_mixed_batch:
            attn_out, lse = self._forward_fp8_kv_mixed_batch(
                q, kv_c_and_k_pe_cache, topk_indices, attn_metadata
            )
        else:
            attn_out, lse = self._forward_fp8_kv_separate_prefill_decode(
                q, kv_c_and_k_pe_cache, topk_indices, attn_metadata, layer
            )

        return attn_out, lse
