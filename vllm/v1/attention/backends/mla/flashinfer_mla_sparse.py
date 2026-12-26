# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""FlashInfer sparse MLA attention backend."""

import bisect
import functools
import math
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import torch

from vllm import envs
from vllm.config import ParallelGroup, VllmConfig, get_current_vllm_config
from vllm.config.cache import CacheDType
from vllm.distributed.parallel_state import get_pcp_group
from vllm.logger import init_logger
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    SparseMLACommonImpl,
    SparseMLACommonMetadata,
    SparseMLACommonMetadataBuilder,
)
from vllm.model_executor.warmup.cutedsl_warmup import (
    CuTeDSLCompileUnit,
    register_cutedsl_warmup_provider,
)
from vllm.platforms import current_platform
from vllm.platforms.interface import DeviceCapability
from vllm.triton_utils import tl, triton
from vllm.utils.flashinfer import (
    has_flashinfer_prims_ts_sparse_mla,
    prims_ts_sparse_mla_format_error,
)
from vllm.utils.torch_utils import async_tensor_h2d
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionLayer,
    AttentionType,
    MLAAttentionImpl,
    MultipleOf,
    max_decode_query_len,
)
from vllm.v1.attention.backends.mla.flashmla_sparse import SparseMLABank
from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup
from vllm.v1.attention.backends.mla.sparse_utils import (
    align_blocks_to_rows,
    flat_kv_row_view,
    prepare_sparse_mla_safe_lengths,
    supports_sparse_mla_bi,
    triton_convert_req_index_to_global_index,
)
from vllm.v1.attention.backends.utils import split_prefill_chunks
from vllm.v1.attention.ops.metadata import compute_token_to_req_indices
from vllm.v1.attention.ops.nvfp4_kv_gather import (
    triton_gather_nvfp4_to_e4m3,
    triton_remap_nvfp4_flat_topk,
    triton_zero_empty_rows,
)
from vllm.v1.attention.ops.shardq import shardq_rank_tokens
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec, is_quantized_kv_cache
from vllm.v1.worker.workspace import current_workspace_manager

if TYPE_CHECKING:
    from vllm.model_executor.models.deepseek_v2 import Indexer
    from vllm.v1.attention.backends.utils import CommonAttentionMetadata

logger = init_logger(__name__)

# CUDA's gridDim.z limit; trtllm-gen MLA decode launches one z-slice per request.
_TRTLLM_GEN_MAX_REQUESTS = 65535


class _FlashInferMLASparseBackendBase(AttentionBackend):
    """Common metadata for concrete FlashInfer sparse MLA backends."""

    @classmethod
    def supports_hisparse(cls) -> bool:
        return True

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
    def supports_batch_invariance(cls) -> bool:
        return cls is FlashInferMLASparseTRTLLMBackend and supports_sparse_mla_bi()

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
        if envs.VLLM_BATCH_INVARIANT:
            if cls is not FlashInferMLASparseTRTLLMBackend:
                return f"{cls.get_name()} does not support VLLM_BATCH_INVARIANT=1"
            if not cls.supports_batch_invariance():
                return (
                    f"{cls.get_name()}: VLLM_BATCH_INVARIANT=1 needs FlashInfer >= "
                    "0.7.7 on SM100/103/107, DCP=PCP=1, auto/off attn PCP, no HiSparse"
                )
            if vllm_config.kernel_config.flashinfer_sparse_mla_kernel != "auto":
                return (
                    "VLLM_BATCH_INVARIANT=1 needs flashinfer_sparse_mla_kernel='auto'"
                )
            if vllm_config.kernel_config.sparse_indexer_topk_backend != "auto":
                return "VLLM_BATCH_INVARIANT=1 needs sparse_indexer_topk_backend='auto'"
            caches = (None, "auto", "bfloat16", "fp8", "fp8_e4m3")
            if dtype != torch.bfloat16 or kv_cache_dtype not in caches:
                return "VLLM_BATCH_INVARIANT=1 needs BF16 dtype and BF16/FP8 KV"
            if head_size not in (512, 576) or has_sink or use_mm_prefix:
                return "VLLM_BATCH_INVARIANT=1 needs D512/D576, no sink/MM prefix"
            if (model := vllm_config.model_config) is not None:
                dims = model.hf_text_config
                if dims.kv_lora_rank != 512 or dims.qk_rope_head_dim not in (0, 64):
                    return "VLLM_BATCH_INVARIANT=1 needs rank=512, rope_dim in (0, 64)"
                if model.get_num_attention_heads(parallel_config) > 128:
                    return "VLLM_BATCH_INVARIANT=1 supports at most 128 heads/rank"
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


@dataclass(frozen=True)
class NVFP4PrefillChunk:
    """One request-group slice for NVFP4->e4m3 FA4 sparse prefill."""

    tokens_slice: slice
    ws_starts: torch.Tensor
    seq_lens: torch.Tensor
    req_offset: int
    total_kv: int
    gather_ws_starts: torch.Tensor | None = None
    gather_req_ids: torch.Tensor | None = None
    tok_starts: torch.Tensor | None = None
    gather_tok_starts: torch.Tensor | None = None


def _nvfp4_fa4_chunk_max_kv(vllm_config: VllmConfig) -> int:
    max_len = vllm_config.model_config.max_model_len
    # Hold up to 4 max-length requests (capped at 512K tokens = ~295 MiB in the
    # shared WorkspaceManager) so multi-request long-prefix batches run in one
    # gather + FA4 launch without chunk splitting or DtoD copies.
    return max(max_len, min(max_len * 4, 524_288))


def _nvfp4_window_size(vllm_config: VllmConfig) -> int | None:
    if vllm_config.model_config is None:
        return None
    hf_cfg = vllm_config.model_config.hf_text_config
    win = getattr(hf_cfg, "loop_swa_window", None)
    if win is not None and int(win) > 0 and int(win) % 128 == 0:
        return int(win)
    return None


def _supports_nvfp4_fa4_prefill(
    vllm_config: VllmConfig,
    kv_cache_dtype: str,
    *,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    num_heads: int,
) -> bool:
    parallel = vllm_config.parallel_config
    return (
        use_prims_ts(vllm_config, kv_cache_dtype)
        and vllm_config.kernel_config.flashinfer_sparse_mla_kernel != "prims_ts"
        and kv_cache_dtype == "nvfp4_ds_mla"
        and parallel.decode_context_parallel_size == 1
        and vllm_config.attention_config.hisparse_config is None
        and kv_lora_rank == 512
        and qk_rope_head_dim == 64
        and num_heads <= 64
        and current_platform.is_device_capability_family(100)
    )


def _token_slice_for_rows(
    q_loc_np: np.ndarray,
    req_offset: int,
    r0: int,
    r1: int,
    q_base: int,
    local_token_ids: np.ndarray | None,
    shardq_decode_tokens: int,
) -> slice:
    if local_token_ids is None:
        t0 = int(q_loc_np[req_offset + r0]) - q_base
        t1 = int(q_loc_np[req_offset + r1]) - q_base
    else:
        g0 = int(q_loc_np[req_offset + r0]) - shardq_decode_tokens
        g1 = int(q_loc_np[req_offset + r1]) - shardq_decode_tokens
        t0 = int(np.searchsorted(local_token_ids, g0, side="left"))
        t1 = int(np.searchsorted(local_token_ids, g1, side="left"))
    return slice(t0, t1)


def _build_nvfp4_prefill_chunks(
    seq_lens_cpu: torch.Tensor,
    query_start_loc_cpu: torch.Tensor,
    req_offset: int,
    max_kv: int,
    device: torch.device,
    *,
    req_idx: np.ndarray | None = None,
    local_token_ids: np.ndarray | None = None,
    shardq_decode_tokens: int = 0,
) -> tuple[NVFP4PrefillChunk, ...] | None:
    """Pack prefill requests `[req_offset, num_reqs)` into `<= max_kv` chunks
    with CPU-precomputed query slices and async H2D transfers.

    When `req_idx` is provided (e.g. PCP zig-zag splitting), adjacent rows with
    the same physical request id share one gathered KV cache slice so the
    request's KV is gathered once instead of once per PCP half-chunk.
    """
    prefill_lens = seq_lens_cpu[req_offset:].to(torch.int32)
    n_pre = prefill_lens.numel()
    if n_pre == 0 or int(prefill_lens.max().item()) > max_kv:
        return None

    q_loc_np = query_start_loc_cpu.numpy()
    q_base = int(q_loc_np[req_offset])
    lens_np = prefill_lens.numpy()

    groups: list[tuple[int, int, int, int]] = []  # (r0, r1, rep_row, max_len)
    if req_idx is not None and len(req_idx) >= req_offset + n_pre:
        pre_req_idx = req_idx[req_offset : req_offset + n_pre]
        i = 0
        while i < n_pre:
            j = i + 1
            rid = pre_req_idx[i]
            while j < n_pre and pre_req_idx[j] == rid:
                j += 1
            sub = lens_np[i:j]
            rep_rel = int(np.argmax(sub))
            groups.append((i, j, i + rep_rel, int(sub[rep_rel])))
            i = j
    else:
        for i in range(n_pre):
            groups.append((i, i + 1, i, int(lens_np[i])))

    deduped = len(groups) < n_pre
    group_lens = torch.tensor([g[3] for g in groups], dtype=torch.int32)
    chunk_bounds = split_prefill_chunks(group_lens, max_kv)

    row_ws_starts_cpu = torch.zeros(n_pre, dtype=torch.int32)
    gather_ws_list: list[int] = []
    gather_req_list: list[int] = []
    chunk_meta: list[tuple[int, int, int, int, slice, int]] = []

    for g0, g1 in chunk_bounds:
        r0 = groups[g0][0]
        r1 = groups[g1 - 1][1]
        tok_slice = _token_slice_for_rows(
            q_loc_np, req_offset, r0, r1, q_base, local_token_ids, shardq_decode_tokens
        )
        if tok_slice.start == tok_slice.stop:
            continue
        gs0 = len(gather_ws_list)
        total_kv = 0
        for gi in range(g0, g1):
            gr0, gr1, rep_row, glen = groups[gi]
            row_ws_starts_cpu[gr0:gr1] = total_kv
            if glen > 0:
                gather_ws_list.append(total_kv)
                gather_req_list.append(req_offset + rep_row)
                total_kv += glen
        gs1 = len(gather_ws_list)
        if total_kv <= 0:
            continue
        chunk_meta.append((r0, r1, gs0, gs1, tok_slice, total_kv))

    if not chunk_meta:
        return None

    ws_starts_gpu = async_tensor_h2d(
        row_ws_starts_cpu, device=device, dtype=torch.int32
    )
    seq_lens_gpu = async_tensor_h2d(prefill_lens, device=device, dtype=torch.int32)
    has_zero_len = len(gather_ws_list) < n_pre
    if deduped or has_zero_len:
        gather_ws_gpu = async_tensor_h2d(
            torch.tensor(gather_ws_list, dtype=torch.int32),
            device=device,
            dtype=torch.int32,
        )
        gather_req_gpu = async_tensor_h2d(
            torch.tensor(gather_req_list, dtype=torch.int32),
            device=device,
            dtype=torch.int32,
        )
    else:
        gather_ws_gpu = None
        gather_req_gpu = None

    return tuple(
        NVFP4PrefillChunk(
            tokens_slice=tok_slice,
            ws_starts=ws_starts_gpu[r0:r1],
            seq_lens=seq_lens_gpu[r0:r1],
            req_offset=req_offset + r0,
            total_kv=total_kv,
            gather_ws_starts=(
                gather_ws_gpu[gs0:gs1] if gather_ws_gpu is not None else None
            ),
            gather_req_ids=(
                gather_req_gpu[gs0:gs1] if gather_req_gpu is not None else None
            ),
        )
        for r0, r1, gs0, gs1, tok_slice, total_kv in chunk_meta
    )


def _build_nvfp4_window_chunks(
    seq_lens_cpu: torch.Tensor,
    query_start_loc_cpu: torch.Tensor,
    req_offset: int,
    window_size: int,
    max_kv: int,
    device: torch.device,
    *,
    local_token_ids: np.ndarray | None = None,
    shardq_decode_tokens: int = 0,
) -> tuple[NVFP4PrefillChunk, ...] | None:
    """Pack only the trailing `[seq_end - q_len - (window_size - 1), seq_end)`
    window spans per prefill row for later-cycle dual-bank FA4 prefill."""
    prefill_lens = seq_lens_cpu[req_offset:].to(torch.int32)
    n_pre = prefill_lens.numel()
    if n_pre == 0 or window_size <= 0:
        return None

    q_loc_np = query_start_loc_cpu.numpy()
    q_base = int(q_loc_np[req_offset])
    lens_np = prefill_lens.numpy()
    q_lens_np = (
        q_loc_np[req_offset + 1 : req_offset + n_pre + 1]
        - (q_loc_np[req_offset : req_offset + n_pre])
    )

    tok_starts_np = np.zeros(n_pre, dtype=np.int32)
    spans_np = np.zeros(n_pre, dtype=np.int32)
    for i in range(n_pre):
        ql = int(q_lens_np[i])
        sl = int(lens_np[i])
        if ql > 0 and sl > 0:
            ws = max(0, sl - ql - (window_size - 1))
            tok_starts_np[i] = ws
            spans_np[i] = sl - ws

    if int(spans_np.max()) <= 0 or int(spans_np.max()) > max_kv:
        return None

    spans_cpu = torch.from_numpy(spans_np)
    chunk_bounds = split_prefill_chunks(spans_cpu, max_kv)

    row_ws_starts_cpu = torch.zeros(n_pre, dtype=torch.int32)
    gather_ws_list: list[int] = []
    gather_req_list: list[int] = []
    gather_tok_list: list[int] = []
    chunk_meta: list[tuple[int, int, int, int, slice, int]] = []

    for r0, r1 in chunk_bounds:
        tok_slice = _token_slice_for_rows(
            q_loc_np, req_offset, r0, r1, q_base, local_token_ids, shardq_decode_tokens
        )
        if tok_slice.start == tok_slice.stop:
            continue
        gs0 = len(gather_ws_list)
        total_kv = 0
        for i in range(r0, r1):
            row_ws_starts_cpu[i] = total_kv
            sp = int(spans_np[i])
            if sp > 0:
                gather_ws_list.append(total_kv)
                gather_req_list.append(req_offset + i)
                gather_tok_list.append(int(tok_starts_np[i]))
                total_kv += sp
        gs1 = len(gather_ws_list)
        if total_kv <= 0:
            continue
        chunk_meta.append((r0, r1, gs0, gs1, tok_slice, total_kv))

    if not chunk_meta:
        return None

    ws_starts_gpu = async_tensor_h2d(
        row_ws_starts_cpu, device=device, dtype=torch.int32
    )
    seq_lens_gpu = async_tensor_h2d(prefill_lens, device=device, dtype=torch.int32)
    tok_starts_gpu = async_tensor_h2d(
        torch.from_numpy(tok_starts_np), device=device, dtype=torch.int32
    )
    gather_ws_gpu = async_tensor_h2d(
        torch.tensor(gather_ws_list, dtype=torch.int32),
        device=device,
        dtype=torch.int32,
    )
    gather_req_gpu = async_tensor_h2d(
        torch.tensor(gather_req_list, dtype=torch.int32),
        device=device,
        dtype=torch.int32,
    )
    gather_tok_gpu = async_tensor_h2d(
        torch.tensor(gather_tok_list, dtype=torch.int32),
        device=device,
        dtype=torch.int32,
    )

    return tuple(
        NVFP4PrefillChunk(
            tokens_slice=tok_slice,
            ws_starts=ws_starts_gpu[r0:r1],
            seq_lens=seq_lens_gpu[r0:r1],
            req_offset=req_offset + r0,
            total_kv=total_kv,
            gather_ws_starts=gather_ws_gpu[gs0:gs1],
            gather_req_ids=gather_req_gpu[gs0:gs1],
            tok_starts=tok_starts_gpu[r0:r1],
            gather_tok_starts=gather_tok_gpu[gs0:gs1],
        )
        for r0, r1, gs0, gs1, tok_slice, total_kv in chunk_meta
    )


@dataclass
class FlashInferMLASparseMetadata(SparseMLACommonMetadata):
    """Attention metadata for FlashInfer MLA Sparse backend."""

    nvfp4_prefill_chunks: tuple[NVFP4PrefillChunk, ...] | None = None
    nvfp4_window_chunks: tuple[NVFP4PrefillChunk, ...] | None = None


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
        # final size here, before the first forward/capture (no lazy regrow):
        # under DCP the workspace holds the softmax-stats slab, and the
        # multi-CTA KV counters cover every launch. The prims_ts kernel owns its
        # own (small) plan workspaces.
        kv_cache_dtype = (
            getattr(kv_cache_spec, "cache_dtype_str", None)
            or vllm_config.cache_config.cache_dtype
        )
        hf_cfg = vllm_config.model_config.hf_text_config
        self._use_nvfp4_fa4_prefill = _supports_nvfp4_fa4_prefill(
            vllm_config,
            kv_cache_dtype,
            kv_lora_rank=getattr(hf_cfg, "kv_lora_rank", 0),
            qk_rope_head_dim=getattr(hf_cfg, "qk_rope_head_dim", 0),
            num_heads=vllm_config.model_config.get_num_attention_heads(
                vllm_config.parallel_config
            ),
        )
        self._nvfp4_chunk_max_kv = _nvfp4_fa4_chunk_max_kv(vllm_config)
        self._nvfp4_window_size = _nvfp4_window_size(vllm_config)
        if not envs.VLLM_BATCH_INVARIANT and not use_prims_ts(
            vllm_config, kv_cache_dtype
        ):
            num_q_heads = vllm_config.model_config.get_num_attention_heads(
                vllm_config.parallel_config
            )
            max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
            if self.dcp_world_size > 1:
                _get_workspace_buffer(
                    device,
                    _required_workspace_bytes(
                        self.dcp_world_size, num_q_heads, max_tokens
                    ),
                )
            _reserve_kv_counters(
                device,
                max_tokens,
                trtllm_gen_query_heads(num_q_heads * self.dcp_world_size),
            )

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: "CommonAttentionMetadata",
        fast_build: bool = False,
    ) -> FlashInferMLASparseMetadata:
        metadata = super().build(
            common_prefix_len=common_prefix_len,
            common_attn_metadata=common_attn_metadata,
            fast_build=fast_build,
        )
        if self._use_nvfp4_fa4_prefill:
            seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
            if seq_lens_cpu is not None:
                q_loc_cpu = common_attn_metadata.query_start_loc_cpu
                req_idx = common_attn_metadata.req_idx
                if metadata.num_prefills > 0:
                    metadata.nvfp4_prefill_chunks = _build_nvfp4_prefill_chunks(
                        seq_lens_cpu,
                        q_loc_cpu,
                        metadata.num_decodes,
                        self._nvfp4_chunk_max_kv,
                        self.device,
                        req_idx=req_idx,
                    )
                    if self._nvfp4_window_size is not None:
                        metadata.nvfp4_window_chunks = _build_nvfp4_window_chunks(
                            seq_lens_cpu,
                            q_loc_cpu,
                            metadata.num_decodes,
                            self._nvfp4_window_size,
                            self._nvfp4_chunk_max_kv,
                            self.device,
                        )
                if metadata.shardq is not None and isinstance(
                    sq_meta := metadata.shardq.attn_metadata,
                    FlashInferMLASparseMetadata,
                ):
                    sq = metadata.shardq
                    sq_req_off = int(
                        np.searchsorted(
                            q_loc_cpu.numpy(), sq.num_decode_tokens, side="left"
                        )
                    )
                    sq_meta.nvfp4_prefill_chunks = _build_nvfp4_prefill_chunks(
                        seq_lens_cpu,
                        q_loc_cpu,
                        sq_req_off,
                        self._nvfp4_chunk_max_kv,
                        self.device,
                        req_idx=req_idx,
                        local_token_ids=sq.local_token_ids_cpu,
                        shardq_decode_tokens=sq.num_decode_tokens,
                    )
                    if self._nvfp4_window_size is not None:
                        sq_meta.nvfp4_window_chunks = _build_nvfp4_window_chunks(
                            seq_lens_cpu,
                            q_loc_cpu,
                            sq_req_off,
                            self._nvfp4_window_size,
                            self._nvfp4_chunk_max_kv,
                            self.device,
                            local_token_ids=sq.local_token_ids_cpu,
                            shardq_decode_tokens=sq.num_decode_tokens,
                        )
        return metadata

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
    if envs.VLLM_BATCH_INVARIANT:
        if kernel != "auto":
            raise ValueError("VLLM_BATCH_INVARIANT=1 requires auto kernel")
        if kv_cache_dtype == "nvfp4_ds_mla":
            raise ValueError("VLLM_BATCH_INVARIANT=1 rejects nvfp4_ds_mla KV")
        return False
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


def _kv_counters(num_rows: int, num_heads: int) -> dict[str, torch.Tensor]:
    """`multi_ctas_kv_counter_buffer` for one launch when the reserved
    counters cover it; otherwise FlashInfer allocates its own."""
    counters = _fi_sparse_kv_counters
    if counters is None:
        return {}
    if counters.nbytes < _kv_counter_bytes(num_rows, num_heads, counters.device):
        return {}
    return {"multi_ctas_kv_counter_buffer": counters}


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


def _fa4_fp8_sparse_prefill(
    ql_nope: torch.Tensor,
    q_pe: torch.Tensor,
    kv_cache: torch.Tensor,
    physical_topk: torch.Tensor,
    block_size: int | None,
    softmax_scale: float,
    q_scale: torch.Tensor,
    k_scale: torch.Tensor,
    *,
    return_lse: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run FA4 1CTA FP8 sparse MLA prefill (H <= 64, SM100) over uniform
    fp8_e4m3 KV (paged or flat 2D). Returns `(out [Q, H, 512], lse [Q, H])`."""
    from vllm.vllm_flash_attn.cute.interface import _flash_attn_fwd

    assert ql_nope.dtype == torch.float8_e4m3fn and q_pe.dtype == torch.float8_e4m3fn
    if kv_cache.ndim == 2:
        kv_rows = kv_cache.view(torch.float8_e4m3fn)
    else:
        assert block_size is not None
        kv_rows, _ = flat_kv_row_view(kv_cache.view(torch.float8_e4m3fn), block_size)
    q_descale = q_scale.view(1, 1)
    kv_descale = k_scale.view(1, 1)
    out, lse, *_ = _flash_attn_fwd(
        q=q_pe.unsqueeze(0),
        k=kv_rows[:, 512:].unsqueeze(0).unsqueeze(2),
        v=kv_rows[:, :512].unsqueeze(0).unsqueeze(2),
        qv=ql_nope.unsqueeze(0),
        softmax_scale=softmax_scale,
        causal=False,
        gather_kv_indices=physical_topk.unsqueeze(0),
        q_descale=q_descale,
        k_descale=kv_descale,
        v_descale=kv_descale,
        return_lse=return_lse,
    )
    return out.squeeze(0), None if lse is None else lse.squeeze(0)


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

    use_prims_ts: bool = False

    can_return_lse_for_decode: bool = True
    supports_dcp: bool = True
    lse_base_on_e: bool = False
    supports_shardq: ClassVar[bool] = True
    supports_dcp_shardq: ClassVar[bool] = True
    # fp8 query quantization is required when using fp8 kv_cache,
    # as the TRTLLM-GEN sparse MLA kernel requires matching dtypes
    # for query and kv_cache (mixed bf16+fp8 is not supported).
    supports_quant_query_input: bool = True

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
        self._sparse_bank_widths: list[int] = []
        self._supports_nvfp4_fa4_prefill = _supports_nvfp4_fa4_prefill(
            vllm_config,
            kv_cache_dtype,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            num_heads=self.num_heads,
        )
        self._block_size: int = vllm_config.cache_config.block_size or 64
        self._nvfp4_window_size: int | None = _nvfp4_window_size(vllm_config)
        self._nvfp4_one_scale: torch.Tensor | None = (
            torch.ones((1,), dtype=torch.float32, device=current_platform.device_type)
            if self._supports_nvfp4_fa4_prefill
            else None
        )
        if self._supports_nvfp4_fa4_prefill or self._can_use_fa4_fp8_prefill(
            self.num_heads, 128
        ):
            register_cutedsl_warmup_provider(self)
        if envs.VLLM_BATCH_INVARIANT:
            self.supports_dense_mha_prefill = False
            self.use_shardq = False
            self.lse_base_on_e = True
        elif self.use_prims_ts:
            # prims_ts returns natural-log LSE; (0, -inf) for rows without
            # entries, the DCP merge identity.
            self.lse_base_on_e = True
            self.prims_ts_format = _PRIMS_TS_FORMATS[kv_cache_dtype]
            self.prims_ts_buckets = _prims_ts_row_buckets(vllm_config)

    def _prepare_mqa_kernel(
        self,
        layer: AttentionLayer,
        device: torch.device,
    ) -> None:
        if not envs.VLLM_BATCH_INVARIANT and self._workspace_buffer is None:
            self._workspace_buffer = _get_workspace_buffer(device)

        if self.bmm1_scale is None:
            self.bmm1_scale = self.scale
            if is_quantized_kv_cache(self.kv_cache_dtype):
                self.bmm1_scale *= layer._q_scale_float * layer._k_scale_float
        if self.bmm2_scale is None:
            self.bmm2_scale = 1.0
            if is_quantized_kv_cache(self.kv_cache_dtype):
                self.bmm2_scale *= layer._k_scale_float

    def _get_prims_ts_plans(
        self,
        device: torch.device,
        heads: int,
        max_topk: int,
        *,
        return_lse: bool | None = None,
    ):
        return _prims_ts_plans.get(
            device,
            self.prims_ts_buckets,
            heads,
            self.prims_ts_format,
            max_topk,
            self.need_to_return_lse_for_decode if return_lse is None else return_lse,
        )

    def prepare_sparse_bank(self, topk_width: int) -> SparseMLABank:
        """Prepare an explicit sparse bank for `forward_sparse_bank`.

        Mirrors `FlashMLASparseImpl.prepare_sparse_bank`: records `topk_width`
        so `reserve_workspace` pre-plans `(topk_width, return_lse=True)` before
        CUDA graph capture.
        """
        if topk_width not in self._sparse_bank_widths:
            self._sparse_bank_widths.append(topk_width)
        return SparseMLABank(topk_width=topk_width)

    def _forward_bi(
        self,
        q: torch.Tensor,
        kv_rows: torch.Tensor,
        indices: torch.Tensor,
        lens: torch.Tensor,
        bmm1_scale: float | None = None,
        bmm2_scale: float | None = None,
        *,
        need_lse: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        from flashinfer.batch_invariant.mla import plan

        if not kv_rows.is_contiguous() or kv_rows.data_ptr() % 16 != 0:
            raise ValueError("kv_rows must be contiguous and 16-byte aligned")
        if q.data_ptr() % 16:
            q = q.clone(memory_format=torch.contiguous_format)
        # Host float self.scale keeps plan key aligned with reserve_workspace warmup.
        mla = plan(
            q.device,
            q.shape[1],
            q_dtype=q.dtype,
            qk_rope_head_dim=self.qk_rope_head_dim,
            softmax_scale=self.scale,
        )
        out = q.new_empty((*q.shape[:2], self.kv_lora_rank), dtype=torch.bfloat16)
        lse = q.new_empty(q.shape[:2], dtype=torch.float32) if need_lse else None
        for start in range(0, q.size(0), _TRTLLM_GEN_MAX_REQUESTS):
            rows = slice(start, start + _TRTLLM_GEN_MAX_REQUESTS)
            # Remap packs live entries before -1 padding, so validate=False is safe.
            mla.run(
                q[rows].contiguous(),
                kv_rows,
                indices[rows].contiguous(),
                lens[rows].contiguous(),
                out=out[rows],
                lse=None if lse is None else lse[rows],
                softmax_scale=bmm1_scale,
                output_scale=bmm2_scale,
                validate=False,
            )
        return out, lse

    def reserve_workspace(self) -> None:
        if envs.VLLM_BATCH_INVARIANT:
            # Warm FlashInfer's plan and exact row buffers before graph capture.
            cfg = get_current_vllm_config()
            lim = _TRTLLM_GEN_MAX_REQUESTS
            sizes = (
                *(cfg.compilation_config.cudagraph_capture_sizes or ()),
                cfg.scheduler_config.max_num_batched_tokens,
            )
            chunks = {min(lim, n - i) for n in sizes if n > 0 for i in range(0, n, lim)}
            if not chunks:
                return
            dim = self.kv_lora_rank + self.qk_rope_head_dim
            dtype = (
                current_platform.fp8_dtype()
                if is_quantized_kv_cache(self.kv_cache_dtype)
                else torch.bfloat16
            )
            idx_dev = torch.accelerator.current_device_index()
            dev = torch.device(current_platform.device_type, idx_dev)
            q = torch.zeros((max(chunks), self.num_heads, dim), device=dev, dtype=dtype)
            kv = q.new_zeros((1, dim))
            idx = q.new_zeros((max(chunks), 1), dtype=torch.int32)
            need_lse = bool(
                self._sparse_bank_widths or self.need_to_return_lse_for_decode
            )
            for n in sorted(chunks, reverse=True):
                self._forward_bi(q[:n], kv, idx[:n], idx[:n, 0], need_lse=need_lse)
            return
        if not self.use_prims_ts:
            return
        heads = self.num_heads * self.dcp_world_size
        # ShardQ uses all heads in the attention group for this rank's tokens.
        attention_pcp_size = get_pcp_group(ParallelGroup.ATTENTION).world_size
        shardq_heads = self.num_heads * attention_pcp_size
        # Plan (and compile) every row capacity before serving starts.
        device = torch.device(
            current_platform.device_type,
            torch.accelerator.current_device_index(),
        )
        if self.topk_indices_buffer is not None:
            for num_heads in {heads, shardq_heads} if self.use_shardq else {heads}:
                self._get_prims_ts_plans(
                    device,
                    num_heads,
                    self.topk_indices_buffer.shape[1],
                )
        for topk_width in self._sparse_bank_widths:
            self._get_prims_ts_plans(device, heads, topk_width, return_lse=True)
        vllm_config = get_current_vllm_config()
        if self._supports_nvfp4_fa4_prefill:
            # Reserve one max_model_len FP8 gather slab in the shared
            # WorkspaceManager before KV cache sizing and lock().
            max_kv = _nvfp4_fa4_chunk_max_kv(vllm_config)
            kv_dim = self.kv_lora_rank + self.qk_rope_head_dim
            current_workspace_manager().get_simultaneous(
                ((max_kv, kv_dim), torch.float8_e4m3fn)
            )
        # Claim the transient peak of one long prefill step in the profile run:
        # one chunk's query, output and LSE, and, for a step of
        # several chunks, the step output.
        max_tokens = vllm_config.scheduler_config.max_num_batched_tokens
        steps = [(max_tokens, heads)]
        if self.use_shardq:
            rank_tokens = shardq_rank_tokens(
                vllm_config, max_tokens, attention_pcp_size
            )
            steps.append((rank_tokens, shardq_heads))
        peak = max(self._prims_ts_peak_bytes(*step) for step in steps)
        _ = torch.empty(peak, dtype=torch.uint8, device=current_platform.device_type)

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
        *,
        return_lse: bool | None = None,
        kv_layer: AttentionLayer | None = None,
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
        scale_kv_layer = layer if kv_layer is None else kv_layer
        kv_descale = scale_kv_layer._k_scale_float if is_fp8 else 1.0
        softmax_scale = self.scale * layer._q_scale_float * kv_descale
        need_lse = (
            self.need_to_return_lse_for_decode if return_lse is None else return_lse
        )
        buckets = self.prims_ts_buckets
        out = q.new_empty((num_tokens, heads, self.kv_lora_rank), dtype=torch.bfloat16)
        lse = (
            q.new_empty((num_tokens, heads), dtype=torch.float32) if need_lse else None
        )
        plans = self._get_prims_ts_plans(
            q.device, heads, topk_indices.shape[1], return_lse=need_lse
        )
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

    @staticmethod
    def _compile_nvfp4_gather_unit(
        block_size: int, topk_widths: tuple[int, ...]
    ) -> None:
        device = current_platform.device_type
        src_c = torch.zeros((2, block_size, 352), dtype=torch.uint8, device=device)
        dst = torch.empty((block_size, 576), dtype=torch.float8_e4m3fn, device=device)
        bt = torch.zeros((1, 2), dtype=torch.int32, device=device)
        ws_starts = torch.zeros((1,), dtype=torch.int32, device=device)
        req_ids = torch.zeros((1,), dtype=torch.int32, device=device)
        tok_starts = torch.zeros((1,), dtype=torch.int32, device=device)
        seq_lens = torch.ones((1,), dtype=torch.int32, device=device)
        triton_gather_nvfp4_to_e4m3(src_c, dst, bt, ws_starts, 1)
        triton_gather_nvfp4_to_e4m3(
            src_c, dst, bt, ws_starts, 1, gather_req_ids=req_ids
        )
        triton_gather_nvfp4_to_e4m3(
            src_c, dst, bt, ws_starts, 1, gather_req_ids=req_ids, tok_starts=tok_starts
        )
        out = torch.empty((1, 1, 512), dtype=torch.bfloat16, device=device)
        for w in topk_widths:
            topk = torch.zeros((1, w), dtype=torch.int32, device=device)
            _, has_valid = triton_remap_nvfp4_flat_topk(
                topk, req_ids, ws_starts, seq_lens, 0
            )
            triton_remap_nvfp4_flat_topk(
                topk, req_ids, ws_starts, seq_lens, 0, tok_starts=tok_starts
            )
            triton_zero_empty_rows(out, has_valid)

    def _compile_fa4_fp8_sparse_unit(
        self, heads: int, topk_width: int, return_lse: bool, q_len: int
    ) -> None:
        device = current_platform.device_type
        q_nope = torch.zeros(
            (q_len, heads, 512), dtype=torch.float8_e4m3fn, device=device
        )
        q_pe = torch.zeros((q_len, heads, 64), dtype=torch.float8_e4m3fn, device=device)
        kv = torch.zeros((topk_width, 576), dtype=torch.float8_e4m3fn, device=device)
        idx = torch.zeros((q_len, topk_width), dtype=torch.int32, device=device)
        one = torch.ones((1, 1), dtype=torch.float32, device=device)
        _fa4_fp8_sparse_prefill(
            q_nope,
            q_pe,
            kv,
            idx,
            None,
            self.scale,
            one,
            one,
            return_lse=return_lse,
        )

    def get_cutedsl_warmup_compile_units(self) -> tuple[CuTeDSLCompileUnit, ...]:
        units: list[CuTeDSLCompileUnit] = []
        targets: set[tuple[int, bool]] = set()
        if self.topk_indices_buffer is not None:
            w = self.topk_indices_buffer.shape[1]
            if w % 128 == 0:
                targets.add((w, self.need_to_return_lse_for_decode))
        for w in self._sparse_bank_widths:
            if w % 128 == 0:
                targets.add((w, True))

        if self._supports_nvfp4_fa4_prefill:
            bs = self._block_size
            topk_widths = tuple(sorted({w for w, _ in targets}))
            units.append(
                CuTeDSLCompileUnit(
                    name="triton_gather_nvfp4_to_e4m3",
                    key=("triton_gather_nvfp4_to_e4m3", bs, topk_widths),
                    compile=functools.partial(
                        self._compile_nvfp4_gather_unit, bs, topk_widths
                    ),
                )
            )

        heads_base = self.num_heads * self.dcp_world_size
        head_set = {heads_base}
        if self.use_shardq:
            head_set.add(
                self.num_heads * get_pcp_group(ParallelGroup.ATTENTION).world_size
            )
        eligible_heads = sorted(h for h in head_set if h <= 64)

        # Warm both s_ahead=False (q_len*heads < 512) and s_ahead=True (>= 512).
        for heads in eligible_heads:
            for width, ret_lse in sorted(targets):
                for q_len in (1, 512):
                    units.append(
                        CuTeDSLCompileUnit(
                            name="fa4_fp8_sparse_prefill",
                            key=(
                                "fa4_fp8_sparse_prefill",
                                heads,
                                width,
                                ret_lse,
                                q_len,
                            ),
                            compile=functools.partial(
                                self._compile_fa4_fp8_sparse_unit,
                                heads,
                                width,
                                ret_lse,
                                q_len,
                            ),
                        )
                    )
        return tuple(units)

    def _can_use_nvfp4_fa4_prefill(
        self,
        attn_metadata: FlashInferMLASparseMetadata,
        heads: int,
        topk_width: int,
    ) -> bool:
        return (
            self._supports_nvfp4_fa4_prefill
            and bool(attn_metadata.nvfp4_prefill_chunks)
            and heads <= 64
            and topk_width % 128 == 0
        )

    def _forward_nvfp4_fa4_chunk(
        self,
        chunk: NVFP4PrefillChunk,
        q_chunk: torch.Tensor,
        src_u8: torch.Tensor,
        logical_topk_chunk: torch.Tensor,
        req_ids_chunk: torch.Tensor,
        block_table: torch.Tensor,
        layer: AttentionLayer,
        *,
        return_lse: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        kv_dim = self.kv_lora_rank + self.qk_rope_head_dim
        kv_e4m3 = current_workspace_manager().get_simultaneous(
            ((chunk.total_kv, kv_dim), torch.float8_e4m3fn)
        )[0]
        if chunk.gather_req_ids is not None:
            gather_ws = (
                chunk.gather_ws_starts
                if chunk.gather_ws_starts is not None
                else chunk.ws_starts
            )
            triton_gather_nvfp4_to_e4m3(
                src_u8,
                kv_e4m3,
                block_table,
                gather_ws,
                chunk.gather_req_ids.shape[0],
                gather_req_ids=chunk.gather_req_ids,
                tok_starts=chunk.gather_tok_starts,
            )
        else:
            num_reqs = chunk.ws_starts.shape[0]
            triton_gather_nvfp4_to_e4m3(
                src_u8,
                kv_e4m3,
                block_table[chunk.req_offset : chunk.req_offset + num_reqs],
                chunk.ws_starts,
                num_reqs,
                tok_starts=chunk.gather_tok_starts,
            )

        flat_topk, has_valid = triton_remap_nvfp4_flat_topk(
            logical_topk_chunk,
            req_ids_chunk,
            chunk.ws_starts,
            chunk.seq_lens,
            chunk.req_offset,
            tok_starts=chunk.tok_starts,
        )

        assert self._nvfp4_one_scale is not None
        rank = self.kv_lora_rank
        out, lse = _fa4_fp8_sparse_prefill(
            q_chunk[:, :, :rank],
            q_chunk[:, :, rank:],
            kv_e4m3,
            flat_topk,
            None,
            self.scale,
            layer._q_scale,
            self._nvfp4_one_scale,
            return_lse=return_lse,
        )
        if lse is not None:
            _finish_dcp_partials(out, lse, has_valid)
        else:
            triton_zero_empty_rows(out, has_valid)
        return out, lse

    def _forward_nvfp4_fa4_prefill(
        self,
        q_pre: torch.Tensor,
        kv_cache: torch.Tensor,
        logical_topk_pre: torch.Tensor,
        req_ids_pre: torch.Tensor,
        attn_metadata: FlashInferMLASparseMetadata,
        layer: AttentionLayer,
        *,
        return_lse: bool,
        chunks: tuple[NVFP4PrefillChunk, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        active_chunks = attn_metadata.nvfp4_prefill_chunks if chunks is None else chunks
        assert active_chunks
        src_u8 = kv_cache.view(torch.uint8)
        if src_u8.ndim == 4 and src_u8.shape[1] == 1:
            src_u8 = src_u8.squeeze(1)
        if len(active_chunks) == 1 and active_chunks[0].tokens_slice == slice(
            0, q_pre.shape[0]
        ):
            return self._forward_nvfp4_fa4_chunk(
                active_chunks[0],
                q_pre,
                src_u8,
                logical_topk_pre,
                req_ids_pre,
                attn_metadata.block_table,
                layer,
                return_lse=return_lse,
            )

        heads, rank = q_pre.shape[1], self.kv_lora_rank
        covered = 0
        for chunk in active_chunks:
            if chunk.tokens_slice.start != covered:
                covered = -1
                break
            covered = chunk.tokens_slice.stop
        if covered == q_pre.shape[0]:
            out = torch.empty(
                (q_pre.shape[0], heads, rank), dtype=torch.bfloat16, device=q_pre.device
            )
            lse = (
                torch.empty(
                    (q_pre.shape[0], heads), dtype=torch.float32, device=q_pre.device
                )
                if return_lse
                else None
            )
        else:
            out = torch.zeros(
                (q_pre.shape[0], heads, rank), dtype=torch.bfloat16, device=q_pre.device
            )
            lse = (
                torch.full(
                    (q_pre.shape[0], heads),
                    float("-inf"),
                    dtype=torch.float32,
                    device=q_pre.device,
                )
                if return_lse
                else None
            )
        for chunk in active_chunks:
            sl = chunk.tokens_slice
            c_out, c_lse = self._forward_nvfp4_fa4_chunk(
                chunk,
                q_pre[sl],
                src_u8,
                logical_topk_pre[sl],
                req_ids_pre[sl],
                attn_metadata.block_table,
                layer,
                return_lse=return_lse,
            )
            out[sl] = c_out
            if lse is not None and c_lse is not None:
                lse[sl] = c_lse
        return out, lse

    def _forward_nvfp4_mixed(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        logical_topk: torch.Tensor,
        req_ids: torch.Tensor,
        attn_metadata: FlashInferMLASparseMetadata,
        layer: AttentionLayer,
        decode: int,
        *,
        return_lse: bool,
        kv_layer: AttentionLayer | None = None,
        chunks: tuple[NVFP4PrefillChunk, ...] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if decode == 0:
            return self._forward_nvfp4_fa4_prefill(
                q,
                kv_cache,
                logical_topk,
                req_ids,
                attn_metadata,
                layer,
                return_lse=return_lse,
                chunks=chunks,
            )
        _, block_stride_rows = flat_kv_row_view(
            kv_cache.view(torch.uint8), attn_metadata.block_size
        )
        phys_dec, vc_dec = triton_convert_req_index_to_global_index(
            req_ids[:decode],
            attn_metadata.block_table,
            logical_topk[:decode],
            BLOCK_SIZE=attn_metadata.block_size,
            BLOCK_STRIDE_ROWS=block_stride_rows,
            NUM_TOPK_TOKENS=logical_topk.shape[1],
            return_valid_counts=True,
        )
        dec_out, dec_lse = self._forward_prims_ts(
            q[:decode],
            kv_cache,
            phys_dec,
            vc_dec,
            layer,
            attn_metadata.block_size,
            return_lse=return_lse,
            kv_layer=kv_layer,
        )
        if dec_lse is not None:
            _finish_dcp_partials(dec_out, dec_lse, vc_dec)
        pre_out, pre_lse = self._forward_nvfp4_fa4_prefill(
            q[decode:],
            kv_cache,
            logical_topk[decode:],
            req_ids[decode:],
            attn_metadata,
            layer,
            return_lse=return_lse,
            chunks=chunks,
        )
        out = torch.cat([dec_out, pre_out], dim=0)
        lse = (
            torch.cat([dec_lse, pre_lse], dim=0)
            if dec_lse is not None and pre_lse is not None
            else None
        )
        return out, lse

    def _can_use_fa4_fp8_prefill(self, heads: int, topk_width: int) -> bool:
        return (
            not envs.VLLM_BATCH_INVARIANT
            and self.kv_cache_dtype in ("fp8", "fp8_e4m3")
            and not self.use_prims_ts
            and not self.is_nope_mla
            and self.dcp_world_size == 1
            and self.kv_lora_rank == 512
            and self.qk_rope_head_dim == 64
            and heads <= 64
            and topk_width % 128 == 0
            and current_platform.is_device_capability_family(100)
        )

    def _forward_trtllm_bank(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        physical_topk: torch.Tensor,
        valid_counts: torch.Tensor,
        layer: AttentionLayer,
        block_size: int,
        *,
        is_decode: bool,
        return_lse: bool,
        kv_layer: AttentionLayer | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run TRTLLM-Gen FP8 sparse MLA, chunked by padded head count when
        returning natural-log LSE so workspace stays within the 394 MiB default."""
        num_tokens, heads = q.shape[0], q.shape[1]
        lse_scale = 1.0 if self.lse_base_on_e else math.log(2.0)
        # TRTLLM-Gen needs 2048 B/token/padded-head + 1 MiB when returning LSE.
        max_lse_tokens = min(
            2048, (384 << 20) // (2048 * trtllm_gen_query_heads(heads))
        )
        chunk = max(1, max_lse_tokens) if return_lse else num_tokens
        if num_tokens <= chunk:
            out, sub_lse = self._forward_mqa_kernel(
                q,
                kv_cache,
                physical_topk,
                valid_counts,
                layer=layer,
                block_size=block_size,
                is_decode=is_decode,
                return_lse=return_lse,
                kv_layer=kv_layer,
            )
            if not return_lse:
                return out, None
            assert sub_lse is not None
            return out, sub_lse if lse_scale == 1.0 else sub_lse * lse_scale

        out = q.new_empty((num_tokens, heads, self.kv_lora_rank), dtype=torch.bfloat16)
        lse = torch.empty((num_tokens, heads), dtype=torch.float32, device=q.device)
        for off in range(0, num_tokens, chunk):
            end = min(off + chunk, num_tokens)
            sub_out, sub_lse = self._forward_mqa_kernel(
                q[off:end],
                kv_cache,
                physical_topk[off:end],
                valid_counts[off:end],
                layer=layer,
                block_size=block_size,
                is_decode=is_decode,
                return_lse=True,
                kv_layer=kv_layer,
            )
            assert sub_lse is not None
            out[off:end] = sub_out
            lse[off:end] = sub_lse * lse_scale
        return out, lse

    def _forward_fp8_sparse(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        physical_topk: torch.Tensor,
        valid_counts: torch.Tensor,
        layer: AttentionLayer,
        block_size: int,
        num_decode_tokens: int,
        *,
        return_lse: bool,
        kv_layer: AttentionLayer | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Dispatch uniform fp8_e4m3 sparse MLA: TRTLLM-Gen for decode tokens
        and FA4 1CTA FP8 (when supported) for prefill tokens."""
        num_tokens, heads = q.shape[0], q.shape[1]
        rank = self.kv_lora_rank
        decode = min(num_decode_tokens, num_tokens)
        use_fa4 = q.dtype == torch.float8_e4m3fn and self._can_use_fa4_fp8_prefill(
            heads, physical_topk.shape[1]
        )
        scale_kv_layer = layer if kv_layer is None else kv_layer

        def run_prefill(
            q_s: torch.Tensor, phys_s: torch.Tensor, vc_s: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor | None]:
            if use_fa4:
                return _fa4_fp8_sparse_prefill(
                    q_s[:, :, :rank],
                    q_s[:, :, rank:],
                    kv_cache,
                    phys_s,
                    block_size,
                    self.scale,
                    layer._q_scale,
                    scale_kv_layer._k_scale,
                    return_lse=return_lse,
                )
            return self._forward_trtllm_bank(
                q_s,
                kv_cache,
                phys_s,
                vc_s,
                layer,
                block_size,
                is_decode=False,
                return_lse=return_lse,
                kv_layer=kv_layer,
            )

        if decode == num_tokens:
            return self._forward_trtllm_bank(
                q,
                kv_cache,
                physical_topk,
                valid_counts,
                layer,
                block_size,
                is_decode=True,
                return_lse=return_lse,
                kv_layer=kv_layer,
            )
        if decode == 0:
            return run_prefill(q, physical_topk, valid_counts)

        dec_out, dec_lse = self._forward_trtllm_bank(
            q[:decode],
            kv_cache,
            physical_topk[:decode],
            valid_counts[:decode],
            layer,
            block_size,
            is_decode=True,
            return_lse=return_lse,
            kv_layer=kv_layer,
        )
        pre_out, pre_lse = run_prefill(
            q[decode:], physical_topk[decode:], valid_counts[decode:]
        )
        out = torch.cat([dec_out, pre_out], dim=0)
        lse = (
            torch.cat([dec_lse, pre_lse], dim=0)
            if dec_lse is not None and pre_lse is not None
            else None
        )
        return out, lse

    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: FlashInferMLASparseMetadata,
        layer: AttentionLayer,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        assert self.topk_indices_buffer is not None
        num_tokens = q[0].shape[0] if isinstance(q, tuple) else q.shape[0]
        heads = q[0].shape[1] if isinstance(q, tuple) else q.shape[1]
        topk_width = self.topk_indices_buffer.shape[1]
        decode = min(attn_metadata.num_decode_tokens, num_tokens)
        q_dtype = q[0].dtype if isinstance(q, tuple) else q.dtype
        if (
            decode < num_tokens
            and q_dtype == torch.float8_e4m3fn
            and not isinstance(self.index_group, HiSparseMLAIndexGroup)
            and self._can_use_nvfp4_fa4_prefill(attn_metadata, heads, topk_width)
        ):
            q_cat = torch.cat(q, dim=-1) if isinstance(q, tuple) else q
            topk_start = attn_metadata.topk_start
            topk = self.topk_indices_buffer[topk_start : topk_start + num_tokens]
            req_ids = attn_metadata.req_id_per_token[:num_tokens]
            return self._forward_nvfp4_mixed(
                q_cat,
                kv_c_and_k_pe_cache,
                topk,
                req_ids,
                attn_metadata,
                layer,
                decode,
                return_lse=self.need_to_return_lse_for_decode,
            )

        if (
            attn_metadata.num_decode_tokens >= num_tokens
            or isinstance(self.index_group, HiSparseMLAIndexGroup)
            or not self._can_use_fa4_fp8_prefill(heads, topk_width)
        ):
            return super().forward_mqa(q, kv_c_and_k_pe_cache, attn_metadata, layer)

        if isinstance(q, tuple):
            q = torch.cat(q, dim=-1)
        if q.dtype != torch.float8_e4m3fn:
            return super().forward_mqa(q, kv_c_and_k_pe_cache, attn_metadata, layer)

        topk_start = attn_metadata.topk_start
        topk = self.topk_indices_buffer[topk_start : topk_start + num_tokens]
        block_size = attn_metadata.block_size
        _, block_stride_rows = flat_kv_row_view(
            kv_c_and_k_pe_cache.view(torch.float8_e4m3fn), block_size
        )
        if topk_start or self.group_conversion_decode_only or self.index_group is None:
            physical_topk, valid_counts = triton_convert_req_index_to_global_index(
                attn_metadata.req_id_per_token[:num_tokens],
                attn_metadata.block_table,
                topk,
                BLOCK_SIZE=block_size,
                BLOCK_STRIDE_ROWS=block_stride_rows,
                NUM_TOPK_TOKENS=topk_width,
                return_valid_counts=True,
            )
        else:
            physical_topk, valid_counts = self._convert_logical_to_physical_topk(
                topk,
                attn_metadata,
                block_stride_rows=block_stride_rows,
                return_valid_counts=True,
            )
        return self._forward_fp8_sparse(
            q,
            kv_c_and_k_pe_cache,
            physical_topk,
            valid_counts,
            layer,
            block_size,
            attn_metadata.num_decode_tokens,
            return_lse=self.need_to_return_lse_for_decode,
        )

    def forward_sparse_bank(
        self,
        bank: SparseMLABank,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        logical_topk: torch.Tensor,
        attn_metadata: FlashInferMLASparseMetadata,
        *,
        via_index_group: bool,
        layer: AttentionLayer,
        kv_layer: AttentionLayer | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Attend one explicit `(kv_cache, logical_topk)` bank.

        Mirrors `FlashMLASparseImpl.forward_sparse_bank`: converts logical
        indices into physical rows + valid counts, runs `prims_ts` / NVFP4->e4m3
        FA4 (`nvfp4_ds_mla`) or TRTLLM-Gen + FA4 1CTA FP8 (`fp8_e4m3`) with
        natural-log LSE, and masks all-`-1` rows to `(out=0, lse=-inf)`.
        """
        topk_width = logical_topk.shape[-1]
        assert topk_width == bank.topk_width, (
            f"bank built for top-k width {bank.topk_width}, got {topk_width}"
        )
        assert q.dtype == torch.float8_e4m3fn, q.dtype
        num_actual = logical_topk.shape[0]
        decode = min(attn_metadata.num_decode_tokens, num_actual)
        # For later-cycle window banks, gather only the trailing window spans
        # (matching SWA retention) so FA4 1CTA FP8 runs instead of
        # falling back to prims_ts.
        is_window_bank = kv_layer is None and (
            getattr(layer, "sliding_window", None) is not None
            or hasattr(layer, "loop_window_offsets")
        )
        nvfp4_chunks = (
            attn_metadata.nvfp4_window_chunks
            if (is_window_bank and topk_width == self._nvfp4_window_size)
            else (None if is_window_bank else attn_metadata.nvfp4_prefill_chunks)
        )
        if (
            decode < num_actual
            and nvfp4_chunks
            and self._supports_nvfp4_fa4_prefill
            and q.shape[1] <= 64
            and topk_width % 128 == 0
        ):
            out, lse = self._forward_nvfp4_mixed(
                q,
                kv_cache,
                logical_topk,
                attn_metadata.req_id_per_token[:num_actual],
                attn_metadata,
                layer,
                decode,
                return_lse=True,
                kv_layer=kv_layer,
                chunks=nvfp4_chunks,
            )
            assert lse is not None
            return out, lse

        is_fp8 = (not self.use_prims_ts) or self.prims_ts_format == "native"
        block_size = attn_metadata.block_size
        _, block_stride_rows = flat_kv_row_view(
            kv_cache.view(torch.float8_e4m3fn if is_fp8 else torch.uint8),
            block_size,
        )
        decode_only = (
            attn_metadata.num_decode_tokens
            == attn_metadata.num_actual_tokens
            == num_actual
        )
        if via_index_group and decode_only:
            physical, valid_counts = self._convert_logical_to_physical_topk(
                logical_topk,
                attn_metadata,
                block_stride_rows=block_stride_rows,
                return_valid_counts=True,
            )
        else:
            physical, valid_counts = triton_convert_req_index_to_global_index(
                attn_metadata.req_id_per_token[:num_actual],
                attn_metadata.block_table,
                logical_topk,
                BLOCK_SIZE=block_size,
                BLOCK_STRIDE_ROWS=block_stride_rows,
                NUM_TOPK_TOKENS=topk_width,
                return_valid_counts=True,
            )

        if self.use_prims_ts:
            out, lse = self._forward_prims_ts(
                q,
                kv_cache,
                physical,
                valid_counts,
                layer,
                block_size,
                return_lse=True,
                kv_layer=kv_layer,
            )
        else:
            out, lse = self._forward_fp8_sparse(
                q,
                kv_cache,
                physical,
                valid_counts,
                layer,
                block_size,
                attn_metadata.num_decode_tokens,
                return_lse=True,
                kv_layer=kv_layer,
            )
        assert lse is not None
        # Rows without top-k entries: output 0, LSE -inf (writes only those
        # rows; a masked_fill over the [T, H, D] output took ~0.75 ms at 10K
        # tokens).
        _finish_dcp_partials(out, lse, valid_counts)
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
        valid_counts: torch.Tensor,
        *,
        layer: AttentionLayer,
        block_size: int,
        is_decode: bool,
        return_lse: bool | None = None,
        kv_layer: AttentionLayer | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        seq_lens = valid_counts
        if isinstance(q, tuple):
            ql_nope, q_pe = q
            if q_pe.shape[-1] == 0 and ql_nope.is_contiguous():
                q = ql_nope
            else:
                q = torch.cat(q, dim=-1)

        if self.use_prims_ts:
            return self._forward_prims_ts(
                q,
                kv_cache,
                topk_indices,
                seq_lens,
                layer,
                block_size,
                return_lse=return_lse,
                kv_layer=kv_layer,
            )

        self._prepare_mqa_kernel(layer, q.device)
        assert self.bmm1_scale is not None
        assert self.bmm2_scale is not None
        bmm1_scale = self.bmm1_scale
        bmm2_scale = self.bmm2_scale
        if (
            kv_layer is not None
            and kv_layer is not layer
            and is_quantized_kv_cache(self.kv_cache_dtype)
        ):
            k_scale = kv_layer._k_scale_float
            bmm1_scale = self.scale * layer._q_scale_float * k_scale
            bmm2_scale = k_scale

        from flashinfer.decode import trtllm_batch_decode_with_kv_cache_mla

        kv_rows, _ = flat_kv_row_view(kv_cache.view(q.dtype), block_size)
        need_lse = (
            self.need_to_return_lse_for_decode if return_lse is None else return_lse
        )
        if envs.VLLM_BATCH_INVARIANT:
            return self._forward_bi(
                q,
                kv_rows,
                topk_indices,
                seq_lens,
                bmm1_scale,
                bmm2_scale,
                need_lse=need_lse,
            )
        assert self._workspace_buffer is not None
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

        needs_empty_query_guard = need_lse or isinstance(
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
        if need_lse:
            lse = q.new_empty((num_tokens, padded_heads), dtype=torch.float32)

        # trtllm-gen is the only runner for sparse_mla_top_k > 0 (tactic -1).
        # Skip FlashInfer autotuning when returning LSE so the autotuner does
        # not synthesize batch buckets up to 8192 that overflow the chunked
        # 394 MiB workspace (e.g. GLM-Loop later-cycle two-bank merge).
        skip_autotune_ctx: AbstractContextManager[Any] = nullcontext()
        if lse is not None:
            from flashinfer.autotuner import AutoTuner, autotune

            if AutoTuner.get().is_tuning_mode:
                skip_autotune_ctx = autotune(
                    tune_mode=False, skip_ops={"trtllm_batch_decode_mla"}
                )

        # One trtllm-gen request per token, and requests map to gridDim.z: a
        # launch over more than 65535 tokens fails without raising and leaves
        # ``out`` unwritten (flashinfer-ai/flashinfer#3125). Launch row chunks.
        with skip_autotune_ctx:
            for start in range(0, num_tokens, _TRTLLM_GEN_MAX_REQUESTS):
                end = min(start + _TRTLLM_GEN_MAX_REQUESTS, num_tokens)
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
                    bmm1_scale=bmm1_scale,
                    bmm2_scale=bmm2_scale,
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
        elif lse is not None:
            _finish_dcp_partials(out, lse, seq_lens)
        return out, lse
