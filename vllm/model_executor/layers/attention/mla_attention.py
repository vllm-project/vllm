# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""# MLA Common Components

This file implements common components for MLA implementations.

First we define:

Sq      as Q sequence length
Skv     as KV sequence length

MLA has two possible ways of computing, a data-movement friendly approach and a
compute friendly approach. We generally want to use the compute friendly
approach for "prefill" (i.e. the ratio Sq / Skv is relatively large, often near
1) and the data-movement friendly approach for "decode" (i.e. the ratio
Sq / Skv is small, often near 0).

NOTE what we deem small and large is currently determined by if it is labelled
prefill or decode by the scheduler, but this is something we should probably
tune.

Main reference: DeepseekV2 paper, and FlashInfer Implementation
(https://arxiv.org/abs/2405.04434 and https://github.com/flashinfer-ai/flashinfer/pull/551).

Deepseek's MLA attention works the following way:
* Use a single latent vector to represent the per-token entry of the KV cache.
* For decode (i.e. the memory friendly approach) the attention "simulates" a
multi-head attention, while the compute is similar to multi-query attention.

Below is an example of both paths assuming batch size = 1

## More Extent Definitions:

C           Context length, `Skv - Sq`
H           hidden size
N           number of attention heads
Lq          latent dimension for Q              1536 in DSV3
Lkv         latent dimension for K/V            512 in DSV3
P           nope dimension, no rope.            128 in DSV3
R           rope dimension, goes through rope.  64 in DSV3
V           V head dim.                         128 in DSV3

## Vector/Matrix Definitions

h_t         hidden states (input to attention)  shape [Sq, H]
q_c         latent/compressed Q                 shape [Sq, Lq]
q_nope      uncompressed Q (no-rope)            shape [Sq, N, P]
q_pe        uncompressed Q (rope)               shape [Sq, N, R]
kv_c        latent/compressed KV                shape [Skv, Lkv]
k_pe        decoupled k position embeddings     shape [Skv, R]
new_kv_c    new kv_c from current iter          shape [Sq, Lkv]
new_k_pe    new k_pe from current iter          shape [Sq, R]
cache_kv_c  cached k_c from previous iters      shape [C, Lkv]
cache_k_pe  cached k_pe from previous iters     shape [C, R]
W_DQ        project h_t to q_c                  shape [H, Lq]
W_UQ        project q_c to q_nope               shape [Lq, N * P]
W_QR        project q_c to q_pe                 shape [Lq, N * R]
W_DKV       project h_t to kv_c                 shape [H, Lkv]
W_UK        project kv_c to k_nope              shape [Lkv, N, P]
W_KR        project h_t to k_pe                 shape [H, R]
W_UV        project kv_c to v                   shape [Lkv, N, V]
W_O         project v to h_t                    shape [N * V, H]


## Compute Friendly Approach (i.e. "forward_mha"):

q_c      = h_t @ W_DQ
q_nope   = (q_c @ W_UQ).view(Sq, N, P)
q_pe     = RoPE(q_c @ W_QR).view(Sq, N, R)
new_kv_c = h_t @ W_DKV
new_k_pe = RoPE(h_t @ W_KR)
kv_c     = torch.cat([new_kv_c, cache_kv_c], dim=0)
k_pe     = torch.cat([new_k_pe, cache_k_pe], dim=0)
k_nope   = (kv_c @ W_UK.view(Lkv, N * P)).view(Skv, N, P)
v        = (kv_c @ W_UV.view(Lkv, N * V)).view(Skv, N, V)

// MHA with QK headdim = P + R
//           V headdim = V
//      sdpa_o shape [Sq, N, V]
sdpa_o = scaled_dot_product_attention(
    torch.cat([q_nope, q_pe], dim=-1),
    torch.cat([k_nope, k_pe.unsqueeze(1).expand(-1, N, -1)], dim=-1),
    v
)
return sdpa_o @ W_O

NOTE: in the actual code,
    `kv_b_proj` is [W_UK; W_UV] concatenated per head
    `q_b_proj` is [W_UQ; W_QR] concatenated per head
    `out_proj` is W_O


## Data-Movement Friendly Approach (i.e. "forward_mqa"):

Runtime
q_c      = h_t @ W_DQ
q_nope   = (q_c @ W_UQ).view(-1, N, P)
ql_nope  = einsum("snh,lnh->snl", q_nope, W_UK)
q_pe     = RoPE(q_c @ W_QR).view(Sq, N, R)
new_kv_c = h_t @ W_DKV
new_k_pe = RoPE(h_t @ W_KR)
kv_c     = torch.cat([new_kv_c, cache_kv_c], dim=0)
k_pe     = torch.cat([new_k_pe, cache_k_pe], dim=0)

// MQA with QK headdim = Lkv + R
//           V headdim = Lkv
//      sdpa_o shape [Sq, N, Lkv]
// NOTE: this is less compute-friendly since Lkv > P
//       but is more data-movement friendly since its MQA vs MHA
sdpa_o = scaled_dot_product_attention(
    torch.cat([ql_nope, q_pe], dim=-1),
    torch.cat([kv_c, k_pe], dim=-1),
    kv_c
)

o = einsum("snl,lnv->snv", sdpa_o.reshape(-1, N, Lkv), W_UV)
return o.view(-1, N * V) @ W_O


## Chunked Prefill

For chunked prefill we want to use the compute friendly algorithm. We are
assuming sufficiently large Sq / Skv ratio, in the future may want to switch to
the data-movement friendly approach if the chunk (i.e. `Sq`) is small.

However, the compute-friendly approach can potentially run out of memory if Skv
is large due to: `k_nope = (kv_c @ W_UK).view(Skv, N, P)`

To mitigate this, we chunk the computation of attention with respect to the
current context (i.e. `cache_kv_c` and `cache_k_pe`) so that we can used a
fixed workspace size.

The chunked prefill approach is as follows:

W          Workspace rows, i.e. the context rows we may gather at once,
           used to bound the memory usage

The context is scheduled per request: requests are packed in order, splitting
the next request on an aligned boundary when needed to fill `W`.
So a chunk covers a contiguous run of prefills and only ever the tokens and
context rows of those prefills — attention, up-projection and merging are
charged only to the requests it covers, and no chunk contains an empty context
span. See `plan_mla_context_chunks`.

Only a chunk's first request can be a continuation, so accumulation performs at
most one request-slice merge and one bulk write per chunk.

q_c        = h_t @ W_DQ
q_nope     = (q_c @ W_UQ).view(Sq, N, P)
q_pe       = RoPE(q_c @ W_QR).view(Sq, N, R)
new_kv_c   = h_t @ W_DKV
new_k_pe   = RoPE(h_t @ W_KR)
new_k_nope = (new_kv_c @ W_UK.view(Lkv, N * P)).view(Sq, N, P)
new_v      = (new_kv_c @ W_UV.view(Lkv, N * V)).view(Sq, N, V)

// MHA between queries and new KV
//     with QK headdim = P + R
//           V headdim = V
//    curr_o   shape [Sq, N, V]
//    curr_lse shape [N, Sq], this is just order FA returns
curr_o, curr_lse = scaled_dot_product_attention(
    torch.cat([q_nope, q_pe], dim=-1),
    torch.cat([new_k_nope, new_k_pe.unsqueeze(1).expand(-1, N, -1)], dim=-1),
    new_v,
    causal=True,
    return_softmax_lse=True
)

// Compute attention with the already existing context. Shown for a single
// request; with a batch, a chunk covers a run of requests and both `q` and the
// gathered context below are sliced to that run.
for chunk_idx in range(cdiv(C, W)):
    chunk_start  = chunk_idx * W
    chunk_end    = min(chunk_start + W, C)
    Sc           = chunk_end - chunk_start
    cache_kv_c_chunk   = cache_kv_c[chunk_start:chunk_end]
    cache_k_pe_chunk   = cache_k_pe[chunk_start:chunk_end]
    cache_k_nope_chunk = (cache_kv_c_chunk @ W_UK).view(-1, N, P)
    cache_v_chunk      = (cache_kv_c_chunk @ W_UV).view(-1, N, V)

    chunk_o, chunk_lse = scaled_dot_product_attention(
        torch.cat([q_nope, q_pe], dim=-1),
        torch.cat([cache_k_nope_chunk,
                   cache_k_pe_chunk.unsqueeze(1).expand(-1, N, -1)],
                   dim=-1),
        cache_v_chunk,
        causal=False,
        return_softmax_lse=True
    )

    curr_o, curr_lse = merge_attn_states(
        suffix_output=curr_o,
        suffix_lse=curr_lse,
        prefix_output=chunk_o,
        prefix_lse=chunk_lse,
    )

return curr_o @ W_O
"""

import functools
import itertools
import math
import os
from abc import abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum
from math import lcm
from typing import TYPE_CHECKING, Any, ClassVar, Generic, TypeVar, cast

import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

import vllm.envs as envs
from vllm import _cpu_ops as cpu_ops
from vllm import _custom_ops as ops
from vllm._aiter_ops import rocm_aiter_ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import (
    CacheConfig,
    ModelConfig,
    VllmConfig,
    get_current_vllm_config,
)
from vllm.config.cache import CacheDType
from vllm.distributed.parallel_state import (
    get_dcp_group,
    get_pcp_group,
    get_tp_group,
    is_global_first_rank,
)
from vllm.forward_context import (
    ForwardContext,
    get_forward_context,
    in_piecewise_cudagraph,
)
from vllm.logger import init_logger
from vllm.model_executor.custom_op import CustomOp
from vllm.model_executor.layers.attention.attention import (
    _init_kv_cache_quant,
    get_attention_context,
    set_default_quant_scales,
    should_load_quant_weights,
)
from vllm.model_executor.layers.attention.kv_transfer_utils import (
    maybe_transfer_kv_layer,
)
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
)
from vllm.model_executor.layers.quantization import (
    QuantizationConfig,
    resolve_quant_method,
)
from vllm.model_executor.layers.quantization.input_quant_fp8 import QuantFP8
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    GroupShape,
    QuantKey,
    get_and_maybe_dequant_weights,
    get_fp8_min_max,
    kFp8Dynamic64Sym,
    kFp8Dynamic128Sym,
    kFp8StaticTensorSym,
    kNvfp4Dynamic,
)
from vllm.model_executor.utils import replace_parameter
from vllm.platforms import current_platform
from vllm.transformers_utils.deepseek_v4_utils import get_compress_ratios
from vllm.utils.flashinfer import has_flashinfer
from vllm.utils.math_utils import cdiv, round_down, round_up
from vllm.utils.torch_utils import (
    PIN_MEMORY,
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    async_tensor_h2d,
    direct_register_custom_op,
    get_dtype_size,
    kv_cache_dtype_str_to_dtype,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionLayer,
    AttentionMetadata,
    AttentionMetadataBuilder,
    AttentionType,
    CommonAttentionMetadata,
    MLAAttentionImpl,
)
from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup
from vllm.v1.attention.backends.mla.prefill import (
    MLAPrefillBackend,
    get_mla_prefill_backend,
)
from vllm.v1.attention.backends.mla.sparse_utils import SparseMLAPrefillRoute
from vllm.v1.attention.backends.utils import (
    PAD_SLOT_ID,
    get_dcp_local_seq_lens,
    get_num_attention_heads_from_layers,
    split_decodes_and_prefills,
)
from vllm.v1.attention.ops.dcp import MLADCPManager
from vllm.v1.attention.ops.merge_attn_states import merge_attn_states
from vllm.v1.attention.ops.mxfp4_mla import row_bytes as mxfp4_row_bytes
from vllm.v1.attention.ops.pcp import (
    finalize_mla_pcp_decode,
    maybe_gather_mla_latent_cache_inputs,
)
from vllm.v1.attention.ops.shardq import (
    ShardQMetadata,
    allocate_shardq_buffers,
    shard_q,
    unshard_out,
)
from vllm.v1.attention.selector import get_attn_backend
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    DS_MLA_STATE_CONTENT_BYTES,
    AttentionSpec,
    KVCacheLayerConfig,
    KVQuantMode,
    MLAAttentionSpec,
    SparseCacheRole,
    get_kv_quant_mode,
    is_quantized_kv_cache,
)
from vllm.v1.specialized_backend.slots import MLA_FUSED_UK_QUERY

if TYPE_CHECKING:
    from vllm.v1.attention.backends.mla.index_group import (
        SparseMLAIndexGroupBuilder,
    )
    from vllm.v1.attention.ops.dcp_shardq.context import DcpShardQContext

logger = init_logger(__name__)

_FP8_DTYPE = current_platform.fp8_dtype()


def _detect_output_quant_key(
    output: torch.Tensor,
    output_scale: torch.Tensor | None,
    output_block_scale: torch.Tensor | None,
    output_dim: int,
) -> QuantKey | None:
    """Detect the output quantization key from fusion pass parameters.

    Returns the appropriate QuantKey, or None if no quantization is needed.
    Detection is based on output dtype and which scale tensors are present.
    """
    if output_scale is None and output_block_scale is None:
        return None
    if output_block_scale is not None:
        if output.dtype == _FP8_DTYPE:
            # Per-group FP8 uses block scales only, not a separate output_scale
            assert output_scale is None
            # Infer group size from scale shape
            num_groups = output_block_scale.shape[-1]
            group_size = output_dim // num_groups
            if group_size == 128:
                return kFp8Dynamic128Sym
            elif group_size == 64:
                return kFp8Dynamic64Sym
            else:
                raise ValueError(
                    f"Unsupported group FP8 group_size={group_size} "
                    f"(output_dim={output_dim}, num_groups={num_groups}). "
                    f"Only group_size 128 and 64 are supported."
                )
        # output_scale None implies MXFP4, not supported
        assert output_scale is not None
        return kNvfp4Dynamic
    return kFp8StaticTensorSym


def _canonicalize_sparse_mla_kv_cache_dtype(
    attn_backend: type[AttentionBackend],
    kv_cache_dtype: CacheDType | str,
) -> CacheDType | str:
    backend_name = attn_backend.get_name()
    if backend_name == "FLASHMLA_SPARSE" and is_quantized_kv_cache(kv_cache_dtype):
        # The NVFP4 DS-MLA format is used as-is; any other quantized dtype
        # (fp8, fp8_e4m3, ...) is served via the fp8_ds_mla format.
        if kv_cache_dtype == "nvfp4_ds_mla":
            return kv_cache_dtype
        return "fp8_ds_mla"
    if backend_name == "FLASHINFER_MLA_SPARSE_SM120" and kv_cache_dtype in (
        "auto",
        "fp8",
        "fp8_e4m3",
    ):
        return "fp8_ds_mla"
    return kv_cache_dtype


def _get_kv_b_proj_input_dtype(
    kv_b_proj: ColumnParallelLinear, use_fp8_prefill: bool
) -> torch.dtype | None:
    weight = getattr(kv_b_proj, "weight", None)
    weight_dtype = weight.dtype if weight is not None else kv_b_proj.params_dtype
    if weight_dtype == torch.int32:
        return kv_b_proj.params_dtype
    if weight_dtype == torch.uint8:
        return None
    if weight_dtype == current_platform.fp8_dtype():
        from vllm.model_executor.layers.quantization.modelopt import (
            ModelOptLinearMethod,
        )
        from vllm.model_executor.layers.quantization.utils.quant_utils import (
            kFp8Static128BlockSym,
        )

        quant_method = getattr(kv_b_proj, "quant_method", None)
        # FP8_PB_WO dynamically quantizes BF16/FP16 inputs in the linear method.
        if (
            isinstance(quant_method, ModelOptLinearMethod)
            and quant_method.spec.weight is kFp8Static128BlockSym
        ):
            return quant_method.input_dtype
        if not use_fp8_prefill:
            return None
    return weight_dtype


def split_kv_b_proj(
    kv_b_proj: nn.Module,
    out_dtype: torch.dtype,
    kv_lora_rank: int,
    num_heads: int,
    qk_nope_head_dim: int,
    v_head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize `kv_b_proj` and return `W_UK [L,N,P]`, `W_UV [L,N,V]`."""
    weight = get_and_maybe_dequant_weights(kv_b_proj, out_dtype=out_dtype).T
    assert weight.shape == (
        kv_lora_rank,
        num_heads * (qk_nope_head_dim + v_head_dim),
    ), f"kv_b_proj weight {tuple(weight.shape)} vs {kv_lora_rank=} {num_heads=}"
    weight = weight.view(kv_lora_rank, num_heads, qk_nope_head_dim + v_head_dim)
    return weight.split([qk_nope_head_dim, v_head_dim], dim=-1)


class MLAAttention(nn.Module, AttentionLayerBase):
    """Multi-Head Latent Attention layer.

    NOTE: Please read the comment at the top of the file before trying to
    understand this class

    This class takes query, and compressed key/value tensors as input.
    The class does the following:

    1. Store the input key and value tensors in the KV cache.
    2. Perform (multi-head/multi-query/grouped-query) attention.
    3. Return the output tensor.
    """

    supports_dense_mha_prefill: ClassVar[bool] = True
    # PCP+DCP is validated per model; subclasses opt in.
    supports_pcp_dcp: ClassVar[bool] = False
    # Sparse MLA PCP CUDA graphs (dcp == 1) are validated per model; subclasses opt in.
    supports_sparse_pcp_cudagraph: bool = False
    # Models using a compatible paged sparse backend may opt in.
    supports_fp8_ds_mla_sliding_window: ClassVar[bool] = False

    @staticmethod
    def register_fused_uk_query(impl: Callable[..., Any], *, owner: str) -> None:
        """Registration point for a selected specialized backend
        (vllm/v1/specialized_backend/slots.py): a fused W_UK + RoPE (+ query
        quantize) projection, called as `impl(attn_impl, q, W_UK_T, q_scale)`
        with the unsplit MQA query [T, H, P + R] of an FP8-cache layer; it
        returns the FP8 query [T, H, L + R], or None for calls it does not cover
        (the stock projection runs them). Empty by default."""
        MLA_FUSED_UK_QUERY.register(impl, owner=owner)

    def __init__(
        self,
        num_heads: int,
        scale: float,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        v_head_dim: int,
        q_lora_rank: int | None,
        kv_lora_rank: int,
        kv_b_proj: ColumnParallelLinear,
        dcp_q_replicate: bool = False,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        attn_backend: type[AttentionBackend] | None = None,
        use_sparse: bool = False,
        indexer: object | None = None,
        topk_indices_buffer: torch.Tensor | None = None,
        index_group_builder: "SparseMLAIndexGroupBuilder | None" = None,
        non_causal_multi_token_decode: bool = False,
        shardq_eligible: bool = False,
        sliding_window: int | None = None,
        prefill_backend_cls: type[MLAPrefillBackend] | None = None,
        kv_sharing_target_layer_name: str | None = None,
        writes_shared_kv_cache: bool = False,
        **extra_impl_args,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.scale = scale
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.q_lora_rank = q_lora_rank
        self.kv_lora_rank = kv_lora_rank
        self.kv_b_proj = kv_b_proj
        self.dcp_q_replicate = dcp_q_replicate
        self.W_UK_T_dcp_qrep: torch.Tensor | None = None
        self.W_UV_dcp: torch.Tensor | None = None
        # ShardQ v2 (dcp_prefill_layout="shardq_v2"): every TP rank's heads of
        # W_UK_T [H, P, L] and W_UV [H, L, V], when its steps exchange the
        # 16-bit query before W_UK and the value output after W_UV
        # (forward_mqa_shardq_proj).
        self.W_UK_T_shardq: torch.Tensor | None = None
        self.W_UV_shardq: torch.Tensor | None = None
        # The slot mapping update_kv_cache left for forward_impl's fused write
        # of a ShardQ v2 step's new MLA rows (_shardq_fused_kv_insert).
        self._shardq_local_slots: torch.Tensor | None = None
        self.head_size = kv_lora_rank + qk_rope_head_dim
        self.layer_name = prefix
        self.kv_sharing_target_layer_name = kv_sharing_target_layer_name
        self.writes_shared_kv_cache = writes_shared_kv_cache
        self.indexer = indexer
        self.non_causal_multi_token_decode = non_causal_multi_token_decode
        self.sliding_window = sliding_window
        self.num_kv_heads = 1
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim

        if cache_config is not None:
            kv_cache_dtype: CacheDType | str = cache_config.cache_dtype
        else:
            kv_cache_dtype = "auto"
        self.quant_config = quant_config

        if cache_config is not None and cache_config.kv_cache_dtype_skip_layers:
            from vllm.model_executor.models.utils import extract_layer_index

            layer_idx = extract_layer_index(prefix)
            if str(layer_idx) in cache_config.kv_cache_dtype_skip_layers:
                kv_cache_dtype = "auto"
            logger.debug(
                "Layer %s: kv_cache_dtype=%s",
                prefix,
                kv_cache_dtype,
            )

        requested_kv_cache_dtype = kv_cache_dtype
        self._check_sliding_window_kv_cache_dtype(kv_cache_dtype, kv_cache_dtype)
        dtype = torch.get_default_dtype()
        self.act_dtype = dtype
        if attn_backend is not None:
            assert attn_backend.is_mla(), (
                f"MLAAttention: attn_backend must be an MLA backend, "
                f"got {attn_backend.get_name()} instead"
            )
            self.attn_backend = attn_backend
        else:
            self.attn_backend = get_attn_backend(
                self.head_size,
                dtype,
                kv_cache_dtype,
                use_mla=True,
                use_sparse=use_sparse,
                num_heads=self.num_heads,
                has_sliding_window=sliding_window is not None,
            )

        normalized_kv_cache_dtype = _canonicalize_sparse_mla_kv_cache_dtype(
            self.attn_backend, kv_cache_dtype
        )
        # Sparse backends may serve fp8 / fp8_e4m3 / auto as fp8_ds_mla.
        self._check_sliding_window_kv_cache_dtype(
            requested_kv_cache_dtype, normalized_kv_cache_dtype
        )
        if normalized_kv_cache_dtype != kv_cache_dtype:
            if cache_config is not None:
                cache_config.cache_dtype = normalized_kv_cache_dtype
            kv_cache_dtype = normalized_kv_cache_dtype
            logger.info_once(
                "Using %s KV cache format for %s backend.",
                kv_cache_dtype,
                self.attn_backend.get_name(),
            )

        if (
            self.attn_backend.get_name() == "FLASHINFER_MLA_SPARSE"
            and kv_cache_dtype != "fp8_ds_mla"
            and is_quantized_kv_cache(kv_cache_dtype)
        ):
            logger.info_once(
                "Using standard fp8 KV cache format. To use DeepSeek's fp8_ds_mla "
                "KV cache format, please set `--attention-backend FLASHMLA_SPARSE`"
            )

        # Initialize KV cache quantization attributes
        self.kv_cache_dtype = kv_cache_dtype
        _init_kv_cache_quant(self, quant_config, prefix)

        if (
            cache_config is not None
            and cache_config.enable_prefix_caching
            and envs.VLLM_BATCH_INVARIANT
            and (
                self.attn_backend.get_name() == "TRITON_MLA"
                or self.attn_backend.get_name() == "FLASHINFER"
            )
        ):
            model_config = get_current_vllm_config().model_config
            if model_config is not None and model_config.is_hybrid:
                raise ValueError(
                    "Prefix caching with batch invariance is not supported for "
                    "TRITON_MLA / FLASHINFER in hybrid Mamba models; pass "
                    "--no-enable-prefix-caching."
                )
            logger.warning_once(
                "Disabling prefix caching for TRITON_MLA / FLASHINFER "
                "with batch invariance, as it is not yet supported.",
            )
            cache_config.enable_prefix_caching = False

        # Sparse MLA reads top-k indices from a shared buffer. Pass it
        # explicitly so backbone "skip" layers (indexer=None) still find it.
        self.topk_buffer_width = (
            topk_indices_buffer.shape[-1] if topk_indices_buffer is not None else None
        )
        if use_sparse:
            extra_impl_args["topk_indices_buffer"] = topk_indices_buffer
            if index_group_builder is not None:
                extra_impl_args["index_group_builder"] = index_group_builder

        impl_cls = cast(type[MLAAttentionImpl], self.attn_backend.get_impl_cls())
        impl = impl_cls(
            num_heads=self.num_heads,
            head_size=self.head_size,
            scale=self.scale,
            num_kv_heads=1,
            alibi_slopes=None,
            sliding_window=sliding_window,
            kv_cache_dtype=self.kv_cache_dtype,
            logits_soft_cap=None,
            attn_type=AttentionType.DECODER,
            kv_sharing_target_layer_name=kv_sharing_target_layer_name,
            # MLA Args
            q_lora_rank=self.q_lora_rank,
            kv_lora_rank=self.kv_lora_rank,
            qk_nope_head_dim=self.qk_nope_head_dim,
            qk_rope_head_dim=self.qk_rope_head_dim,
            qk_head_dim=self.qk_nope_head_dim + self.qk_rope_head_dim,
            v_head_dim=self.v_head_dim,
            kv_b_proj=kv_b_proj,
            indexer=indexer,
            **extra_impl_args,
        )
        self.impl = impl  # type: ignore[assignment]
        # ShardQ (see vllm.v1.attention.ops.shardq), if the impl supports it.
        self.use_shardq = shardq_eligible and getattr(impl, "use_shardq", False)
        # Indexer cache bytes per token, for DCP ShardQ (0: no indexer).
        self.shardq_index_entry_bytes = 0
        if self.use_shardq:
            vllm_config = get_current_vllm_config()
            dtype = vllm_config.model_config.dtype
            fp8_query = (
                is_quantized_kv_cache(self.kv_cache_dtype)
                and self.impl.supports_quant_query_input
            )
            allocate_shardq_buffers(
                vllm_config,
                self.num_heads,
                self.kv_lora_rank + self.qk_rope_head_dim,
                self.kv_lora_rank,
                current_platform.fp8_dtype() if fp8_query else dtype,
                dtype,
            )
            # The indexer follows the split (skip-topk layers have none).
            indexer_op = getattr(indexer, "indexer_op", None)
            if indexer_op is not None:
                indexer_op.k_cache.use_shardq = True
                # Under DCP the indexer gathers this layer's context too.
                indexer_op.k_cache.shardq_layer_name = self.layer_name
                self.shardq_index_entry_bytes = indexer_op.k_cache.head_dim
        index_group = getattr(impl, "index_group", None)
        self.hisparse_cache = (
            index_group.cache(cast(Any, impl).index_group_index)
            if isinstance(index_group, HiSparseMLAIndexGroup)
            else None
        )
        # A dense impl would silently ignore the top-k indices.
        if use_sparse and not self.impl.is_sparse:
            raise RuntimeError(
                f"{prefix}: sparse (DSA) attention layer requires a sparse "
                f"attention backend, but got {self.attn_backend.get_name()}. "
                "Serving with it would silently run full attention."
            )
        self.q_pad_num_heads = getattr(self.impl, "q_pad_num_heads", None)
        self.is_amx_bmm_enabled = getattr(self.impl, "uses_amx_bmm", False)
        # AMX reads kv_b_proj's weight directly and never calls it live; the
        # reference CPU MLA backend calls it but isn't perf-critical. Skip
        # the packed-kernel dispatch either way.
        kv_b_proj._cpu_skip_gemm_dispatch = True
        # Selects the LoRA wrapper that adds adapters to the absorbed BMMs.
        kv_b_proj.is_mla_kv_b_proj = True
        self.use_direct_call = not current_platform.opaque_attention_op()

        vllm_config = get_current_vllm_config()
        parallel_config = vllm_config.parallel_config
        self.use_pcp = parallel_config.prefill_context_parallel_size > 1
        self.pcp_shard_decode_requests = parallel_config.pcp_shard_decode_requests
        compilation_config = vllm_config.compilation_config
        if prefix in compilation_config.static_forward_context:
            raise ValueError(f"Duplicate layer name: {prefix}")
        compilation_config.static_forward_context[prefix] = self

        self.prefill_backend: MLAPrefillBackend | None
        if self.impl.is_sparse and not (
            self.impl.supports_dense_mha_prefill and self.supports_dense_mha_prefill
        ):
            logger.warning_once(
                "Sparse MLA layer has no dense-MHA prefill path; using the top-k "
                "MQA path only."
            )
            self.prefill_backend = None
        else:
            try:
                prefill_backend_cls = prefill_backend_cls or get_mla_prefill_backend(
                    vllm_config
                )
            except ValueError:
                if (
                    not self.impl.is_sparse
                    or vllm_config.attention_config.mla_prefill_backend is not None
                ):
                    raise
                logger.warning_once(
                    "No MLA prefill backend supports this model; sparse MLA will "
                    "use the top-k MQA path only (no dense-MHA prefill)."
                )
                self.prefill_backend = None
            else:
                self.prefill_backend = prefill_backend_cls(
                    num_heads=self.num_heads,
                    scale=self.scale,
                    kv_lora_rank=self.kv_lora_rank,
                    qk_nope_head_dim=self.qk_nope_head_dim,
                    qk_rope_head_dim=self.qk_rope_head_dim,
                    v_head_dim=self.v_head_dim,
                    vllm_config=vllm_config,
                )

        self.kv_cache = torch.tensor([])

        self.use_sparse = use_sparse

        if vllm_config.kernel_config.enable_jit_warmup:
            backend_name = self.attn_backend.get_name()
            if backend_name in (
                "FLASHMLA_SPARSE",
                "FLASHINFER_MLA_SPARSE",
                "FLASHINFER_MLA_SPARSE_SM120",
                "FLASH_ATTN_MLA_SPARSE_FA4",
                "DEEPSEEK_V32_INDEXER",
                "ROCM_AITER_MLA_SPARSE",
            ):
                from vllm.v1.attention.backends.mla.compressor_utils import (
                    _COMPRESSED_SLOT_MAPPING_KERNEL,
                )
                from vllm.v1.attention.backends.mla.indexer import (
                    _BUILD_PREFILL_CHUNK_METADATA_KERNEL,
                    _PREPARE_UNIFORM_DECODE_KERNEL,
                )

                _COMPRESSED_SLOT_MAPPING_KERNEL.register_warmup()
                _PREPARE_UNIFORM_DECODE_KERNEL.register_warmup()
                _BUILD_PREFILL_CHUNK_METADATA_KERNEL.register_warmup()

                if backend_name != "DEEPSEEK_V32_INDEXER":
                    from vllm.v1.attention.backends.mla.sparse_swa import (
                        _COMPUTE_PREFILL_METADATA_KERNEL,
                    )

                    _COMPUTE_PREFILL_METADATA_KERNEL.register_warmup()

        if self.use_pcp and self.impl.dcp_world_size > 1 and not self.supports_pcp_dcp:
            raise NotImplementedError(
                f"{type(self).__name__} does not support PCP+DCP."
            )
        # MHA prefill attends over the layer's own new latent KV, which a
        # read-only KV-sharing layer lacks, and the MHA/MQA split must match
        # across layers (FlashMLA's FP8 scheduler metadata is shared per batch).
        if (
            not self.writes_kv_cache
            and self.impl.is_sparse
            and not vllm_config.attention_config.sparse_mla_force_mqa
        ):
            raise ValueError(
                "Sparse MLA KV sharing requires "
                "attention_config.sparse_mla_force_mqa=True."
            )
        self.dcp_manager: MLADCPManager | None = None
        if self.impl.dcp_world_size > 1:
            query_dtype = (
                current_platform.fp8_dtype()
                if is_quantized_kv_cache(self.kv_cache_dtype)
                and self.kv_cache_dtype != "fp8_ds_mla"
                and self.impl.supports_quant_query_input
                else dtype
            )
            self.dcp_manager = MLADCPManager(
                vllm_config=vllm_config,
                device=next(kv_b_proj.parameters()).device,
                num_heads=self.num_heads,
                query_head_dim=self.kv_lora_rank + self.qk_rope_head_dim,
                output_head_dim=self.kv_lora_rank,
                query_dtype=query_dtype,
                output_dtype=dtype,
                padded_num_heads=self.q_pad_num_heads,
                is_lse_base_on_e=self.impl.lse_base_on_e,
                use_pcp=self.use_pcp,
            )

        # TODO(ROCm): both BMM kernels re-quantize kv_b_proj online, ignoring
        # the precision the checkpoint asked for, so they now default to off.
        # Turning them back on needs long-context accuracy validation, and the
        # per-layer decision belongs in --quantization-config.targets rather
        # than in this layer.
        self.is_aiter_triton_fp8_bmm_enabled = rocm_aiter_ops.is_fp8bmm_enabled()

        # If kv_b_proj_weight is unquantized, quantize it to mxfp4 if supported
        self.is_aiter_triton_fp4_bmm_enabled = (
            rocm_aiter_ops.is_fp4bmm_enabled()
            and hasattr(self.kv_b_proj, "weight")
            and self.kv_b_proj.weight.dtype == torch.bfloat16
        )
        self.is_aiter_triton_bf16_bmm_enabled = rocm_aiter_ops.is_mla_enabled()
        # Replaces the bf16 W_UK bmm, the q concat + fp8 quant and the head
        # padding, so only the torch.bmm path qualifies.
        self.is_aiter_fused_decode_query_enabled = (
            rocm_aiter_ops.is_mla_enabled()
            and not self.is_aiter_triton_fp8_bmm_enabled
            and not self.is_aiter_triton_fp4_bmm_enabled
            and not self.is_amx_bmm_enabled
            and self.q_pad_num_heads is None
            and is_quantized_kv_cache(self.kv_cache_dtype)
            and getattr(self.impl, "supports_quant_query_input", False)
            and self.impl.dcp_world_size == 1
            and rocm_aiter_ops.is_fused_bf16_bmm_cat_quant_pad_mla_tuned(
                self.num_heads, self.kv_lora_rank, self.qk_nope_head_dim
            )
        )

        # Attributes for forward_impl method
        self._vllm_config = get_current_vllm_config()
        self._chunked_prefill_workspace_size: int | None = None
        self._decode_concat_quant_fp8_op = _DecodeConcatQuantFP8(
            static=True,
            group_shape=GroupShape.PER_TENSOR,
            compile_native=True,
        )
        self._quant_fp8_op = QuantFP8(
            static=True,
            group_shape=GroupShape.PER_TENSOR,
            compile_native=True,
        )
        # Matches the graph quant replaced by fusion; writes into the output.
        self._aiter_output_quant = (
            self._quant_fp8_op.use_aiter and self._quant_fp8_op.enabled()
        )

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        # [B, H=1, N, C] -> [B, N, C]
        self.kv_cache = kv_cache.squeeze(1)
        if (
            self._vllm_config.kernel_config.enable_jit_warmup
            and self.kv_cache.numel() > 0
        ):
            from vllm.v1.attention.backends.mla.triton_mla import TritonMLAImpl

            if isinstance(self.impl, TritonMLAImpl):
                self.impl.register_decode_warmup(self.kv_cache, self.kv_cache_dtype)
        if (
            self._vllm_config.kernel_config.enable_jit_warmup
            and self._uses_flat_kv_cache()
        ):
            from vllm.v1.attention.backends.mla.sparse_utils import (
                _CONVERT_REQ_INDEX_TO_GLOBAL_INDEX_KERNEL,
            )

            row_width = self.kv_cache.shape[-1]
            assert self.kv_cache.stride(0) % row_width == 0
            _CONVERT_REQ_INDEX_TO_GLOBAL_INDEX_KERNEL.register_warmup(
                self._vllm_config,
                block_stride_rows=self.kv_cache.stride(0) // row_width,
            )

    def _check_sliding_window_kv_cache_dtype(
        self, requested: CacheDType | str, served: CacheDType | str
    ) -> None:
        if self.sliding_window is None:
            return
        if served == "nvfp4_ds_mla" or (
            served == "fp8_ds_mla" and not self.supports_fp8_ds_mla_sliding_window
        ):
            alias = "" if served == requested else f" (served as {served})"
            raise ValueError(
                "Sliding-window MLA does not support "
                f"kv_cache_dtype={requested}{alias}."
            )

    def _uses_flat_kv_cache(self) -> bool:
        backend = self.attn_backend.get_name()
        return backend in ("FLASHINFER_MLA_SPARSE", "FLASH_ATTN_MLA_SPARSE_FA4") or (
            backend == "FLASHMLA_SPARSE"
            and self.kv_cache_dtype not in ("fp8_ds_mla", "nvfp4_ds_mla")
        )

    @property
    def writes_kv_cache(self) -> bool:
        return self.kv_sharing_target_layer_name is None or self.writes_shared_kv_cache

    @property
    def chunked_prefill_workspace_size(self) -> int:
        if self._chunked_prefill_workspace_size is None:
            self._chunked_prefill_workspace_size = (
                MLACommonMetadataBuilder.determine_chunked_prefill_workspace_size(
                    self._vllm_config
                )
            )
        return self._chunked_prefill_workspace_size

    def update_kv_cache(
        self,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor | None,
        attn_metadata: "MLACommonMetadata | None",
        kv_cache_dtype: str,
        k_scale: torch.Tensor,
    ) -> None:
        cache = self.hisparse_cache
        if slot_mapping is None or (cache is not None and cache.dummy_batch):
            return
        if (
            not torch.cuda.is_current_stream_capturing()
            and self._shardq_fused_kv_insert(
                kv_c_normed, k_pe, kv_cache, attn_metadata
            )
            is not None
        ):
            # forward_impl writes the local and workspace rows in one kernel,
            # with this slot mapping. Only when this write runs eagerly: a
            # captured graph would replay the capture batch's decision for
            # every later step, including steps without a ShardQ context, whose
            # rows nothing else writes.
            self._shardq_local_slots = slot_mapping
            return
        if self.use_pcp and in_piecewise_cudagraph():
            kv_c_normed, k_pe, slot_mapping = self._gather_pcp_cache_inputs(
                kv_c_normed, k_pe, slot_mapping
            )
        else:
            kv_c_normed, k_pe, slot_mapping = maybe_gather_mla_latent_cache_inputs(
                kv_c_normed,
                k_pe,
                slot_mapping,
                attn_metadata.num_decode_tokens if attn_metadata is not None else None,
                self.use_pcp,
                pcp_shard_decode_requests=self.pcp_shard_decode_requests,
            )
        assert slot_mapping is not None
        if cache is not None:
            kv_cache, slot_mapping, num_rows = cache.write_target(
                kv_c_normed.shape[0], slot_mapping.numel()
            )
            kv_c_normed = kv_c_normed[:num_rows]
            k_pe = k_pe[:num_rows]
        self.impl.do_kv_cache_update(  # type: ignore[attr-defined]
            kv_c_normed,
            k_pe,
            kv_cache,
            slot_mapping,
            kv_cache_dtype,
            k_scale,
            kv_cache_dtype in ("fp8", "fp8_e4m3", "fp8_e5m2")
            and self._k_scale_float == 1.0,
        )

    def _gather_pcp_cache_inputs(
        self, kv_c_normed: torch.Tensor, k_pe: torch.Tensor, slot_mapping: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Gather into fixed-size buffers padded with PAD_SLOT_ID, so the cache
        write stays in the piecewise graph while the gather, which depends on
        the step's decode/prefill split, runs eagerly."""
        num_rows = get_pcp_group().world_size * kv_c_normed.shape[0]
        out = (
            kv_c_normed.new_empty((num_rows, *kv_c_normed.shape[1:])),
            k_pe.new_empty((num_rows, *k_pe.shape[1:])),
            slot_mapping.new_empty(num_rows),
        )
        self._gather_pcp_cache_inputs_into(kv_c_normed, k_pe, slot_mapping, *out)
        return out

    @eager_break_during_capture
    def _gather_pcp_cache_inputs_into(
        self,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        slot_mapping: torch.Tensor,
        out_kv_c_normed: torch.Tensor,
        out_k_pe: torch.Tensor,
        out_slot_mapping: torch.Tensor,
    ) -> None:
        attn_metadata = get_attention_context(self.layer_name)[0]
        if attn_metadata is None:
            out_slot_mapping.fill_(PAD_SLOT_ID)
            return
        kv_c_normed, k_pe, slot_mapping = maybe_gather_mla_latent_cache_inputs(
            kv_c_normed,
            k_pe,
            slot_mapping,
            attn_metadata.num_decode_tokens,
            self.use_pcp,
            pcp_shard_decode_requests=self.pcp_shard_decode_requests,
        )
        num_rows = slot_mapping.shape[0]
        out_kv_c_normed[:num_rows].copy_(kv_c_normed)
        out_k_pe[:num_rows].copy_(k_pe)
        out_slot_mapping[:num_rows].copy_(slot_mapping)
        out_slot_mapping[num_rows:].fill_(PAD_SLOT_ID)

    def prepare_kv_cache_update(
        self, attn_metadata: "MLACommonMetadata | None"
    ) -> None:
        cache = self.hisparse_cache
        if cache is not None and cache.runtime.is_group_leader:
            cache.prepare_group_for_batch(attn_metadata)

    def forward(
        self,
        q: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        output_shape: torch.Size | None = None,
        q_dcp_replicated: torch.Tensor | None = None,
        mqa_q_prepared: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.use_direct_call:
            forward_context: ForwardContext = get_forward_context()
            attn_metadata_raw = forward_context.attn_metadata
            attn_metadata: MLACommonMetadata
            if isinstance(attn_metadata_raw, dict):
                attn_metadata = attn_metadata_raw[self.layer_name]  # type: ignore[assignment]
            elif isinstance(attn_metadata_raw, list):
                # list[dict[str, AttentionMetadata]]: used in speculative decoding
                # where [0] is the base-model (non-speculative) metadata dict.
                attn_metadata = attn_metadata_raw[0][self.layer_name]  # type: ignore[assignment]
            else:
                attn_metadata = attn_metadata_raw
            self_kv_cache = self.kv_cache
            slot_mapping = forward_context.slot_mapping

            assert isinstance(slot_mapping, dict), (
                f"Expected slot_mapping to be a dict, got {type(slot_mapping)}. "
            )
            layer_slot_mapping = slot_mapping.get(self.layer_name)
            if mqa_q_prepared is None:
                self.prepare_kv_cache_update(attn_metadata)
            if self.writes_kv_cache and mqa_q_prepared is None:
                self.update_kv_cache(
                    kv_c_normed,
                    k_pe,
                    self_kv_cache,
                    layer_slot_mapping,
                    attn_metadata,
                    self.kv_cache_dtype,
                    self._k_scale,
                )
            if self.hisparse_cache is not None:
                self.hisparse_cache.finish_kv_update()
            output = torch.empty(output_shape, dtype=q.dtype, device=q.device)
            self.forward_impl(
                q,
                kv_c_normed,
                k_pe,
                self_kv_cache,
                attn_metadata,
                output=output,
                q_dcp_replicated=q_dcp_replicated,
                mqa_q_prepared=mqa_q_prepared,
            )
            return output
        else:
            encoded = _encode_layer_name(self.layer_name)
            kv_cache_dummy_dep = None
            if self.writes_kv_cache and mqa_q_prepared is None:
                kv_cache_dummy_dep = torch.ops.vllm.unified_mla_kv_cache_update(
                    kv_c_normed,
                    k_pe,
                    encoded,
                    self.kv_cache_dtype,
                    self._k_scale,
                )
            output = torch.empty(output_shape, dtype=q.dtype, device=q.device)
            torch.ops.vllm.unified_mla_attention_with_output(
                q,
                kv_c_normed,
                k_pe,
                output,
                encoded,
                kv_cache_dummy_dep=kv_cache_dummy_dep,
                q_dcp_replicated=q_dcp_replicated,
                mqa_q_prepared=mqa_q_prepared,
            )
            return output

    def forward_impl(
        self,
        q: torch.Tensor,
        k_c_normed: torch.Tensor,  # key in unified attn
        k_pe: torch.Tensor,  # value in unified attn
        kv_cache: torch.Tensor,
        attn_metadata: "MLACommonMetadata",
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
        quant_group_size: int | None = None,
        quant_scale_ue8m0: bool | None = None,
        quant_col_major: bool | None = None,
        quant_tma_aligned: bool | None = None,
        q_dcp_replicated: torch.Tensor | None = None,
        mqa_q_prepared: torch.Tensor | None = None,
    ) -> torch.Tensor:
        assert output is not None, "Output tensor must be provided."

        quant_key = _detect_output_quant_key(
            output, output_scale, output_block_scale, self.num_heads * self.v_head_dim
        )
        if quant_key is not None:
            # The fusion pass has allocated output with quantized dtype
            # (FP8 or uint8 for FP4). We can't write into it directly,
            # so we swap in a temp buffer for computation, then quantize
            # into the real output at the end.
            # NOTE(carlyou): this is temporary until kernels support fp8 output
            quant_output = output
            output = torch.empty(
                output.shape[0],
                self.num_heads * self.v_head_dim,
                dtype=q.dtype,
                device=output.device,
            )

        if attn_metadata is None:
            # During the profile run try to simulate to worse case output size
            # for `self.kv_b_proj(kv_c_normed)` in `_compute_prefill_context`
            # since this can be large
            _ = torch.empty(
                (
                    self.chunked_prefill_workspace_size,
                    self.num_heads,
                    self.qk_nope_head_dim + self.v_head_dim,
                ),
                device=k_c_normed.device,
                dtype=k_c_normed.dtype,
            )
            self.impl.reserve_workspace()
            if self.use_shardq and self.impl.dcp_world_size > 1:
                from vllm.v1.attention.ops.dcp_shardq.context import (
                    reserve_dcp_shardq,
                )

                reserve_dcp_shardq(self, k_c_normed.device)
                if self.W_UK_T_shardq is not None:
                    from vllm.v1.attention.ops.shardq import (
                        reserve_shard_rows_buffers,
                    )

                    scheduler_config = self._vllm_config.scheduler_config
                    reserve_shard_rows_buffers(
                        scheduler_config.max_num_batched_tokens,
                        scheduler_config.max_num_seqs,
                        self.num_heads,
                        self.qk_nope_head_dim + self.qk_rope_head_dim,
                        self.v_head_dim,
                        k_c_normed.dtype,
                        k_c_normed.device,
                    )
            elif (
                self.dcp_manager is not None
                and self.dcp_manager.use_a2a
                and self._warm_dcp_fallback_in_profile()
            ):
                # Without ShardQ (e.g. a disaggregated decode instance) every
                # step keeps the DCP path; a step beyond the direct workspaces
                # takes the NCCL fallback. Warm the collectives and every Triton
                # variant of the largest step the DCP path can take (its row
                # bound, if any: a bounded pass never leaves the direct
                # workspaces) here instead of in the serving loop.
                from vllm.v1.attention.ops.dcp_shardq.context import (
                    warm_up_dcp_fallback,
                )

                max_tokens = self._vllm_config.scheduler_config.max_num_batched_tokens
                row_cap = getattr(self.impl, "dcp_path_max_rows", None)
                warm_up_dcp_fallback(
                    self.dcp_manager,
                    min(max_tokens, row_cap) if row_cap else max_tokens,
                )

            # The zero fill is required when used with DP + EP
            # to ensure all ranks within a DP group compute the
            # same expert outputs.
            if quant_key is not None:
                return quant_output.fill_(0)
            return output.fill_(0)

        fp8_attention = is_quantized_kv_cache(self.kv_cache_dtype)

        num_actual_toks = attn_metadata.num_actual_tokens
        if self.use_pcp and self.impl.dcp_world_size > 1 and quant_key is not None:
            raise NotImplementedError(
                "MRV2 MLA PCP+DCP does not support fused output quantization yet."
            )

        # Inputs and outputs may be padded for CUDA graphs
        output_padded = output
        output = output[:num_actual_toks, ...]
        q = q[:num_actual_toks, ...]
        if q_dcp_replicated is not None:
            q_dcp_replicated = q_dcp_replicated[:num_actual_toks, ...]
        k_c_normed = k_c_normed[:num_actual_toks, ...]
        k_pe = k_pe[:num_actual_toks, ...]

        if fp8_attention and self.kv_cache_dtype not in (
            # Opaque per-token byte formats stay as raw uint8
            "fp8_ds_mla",
            "nvfp4_ds_mla",
        ):
            kv_cache = kv_cache.view(current_platform.fp8_dtype())

        assert (
            attn_metadata.num_decodes is not None
            and attn_metadata.num_prefills is not None
            and attn_metadata.num_decode_tokens is not None
        )
        num_mqa_tokens = attn_metadata.num_decode_tokens
        num_mha_tokens = q.size(0) - num_mqa_tokens
        use_mha = True

        if self.impl.is_sparse and num_mha_tokens > 0:
            use_mha = self._use_sparse_mha(attn_metadata)
            if not use_mha:
                num_mqa_tokens = q.size(0)
                num_mha_tokens = 0

        shardq = getattr(attn_metadata, "shardq", None)
        gathered_context = None if shardq is None else shardq.gathered_context
        if gathered_context is not None:
            # A DCP ShardQ step's prefill tokens attend a gathered copy of
            # their context, which still lacks the step's new tokens; every
            # rank writes all of them.
            num_dcp_decode_tokens = gathered_context.num_decode_tokens

            def write_new_tokens(lo: int, hi: int) -> None:
                # Prefill tokens [lo, hi) (relative to the first one) into the
                # workspace, which must hold their request group.
                first = num_dcp_decode_tokens
                self.impl.do_kv_cache_update(  # type: ignore[attr-defined]
                    k_c_normed[first + lo : first + hi],
                    k_pe[first + lo : first + hi],
                    gathered_context.mla_view(kv_cache),
                    gathered_context.mla_slot_mapping[lo:hi],
                    self.kv_cache_dtype,
                    self._k_scale,
                )

            if (
                self._shardq_fused_kv_insert(k_c_normed, k_pe, kv_cache, attn_metadata)
                is not None
            ):
                # ShardQ v2: the local cache rows (update_kv_cache skipped them
                # when it ran eagerly) and the workspace rows of the new tokens,
                # in one kernel (the local rows again, bitwise the same, after a
                # captured update_kv_cache).
                from vllm.v1.attention.ops.dcp_shardq.kv_insert import (
                    shardq_kv_insert,
                )

                local_slots = self._shardq_local_slots
                self._shardq_local_slots = None
                if local_slots is None:
                    local_slots = attn_metadata.slot_mapping
                local_slots = local_slots[: min(local_slots.numel(), num_actual_toks)]
                shardq_kv_insert(
                    k_c_normed[: local_slots.numel()],
                    k_pe[: local_slots.numel()],
                    self._k_scale,
                    kv_cache.view(current_platform.fp8_dtype()),
                    local_slots,
                    gathered_context.mla_view(kv_cache).view(
                        current_platform.fp8_dtype()
                    ),
                    gathered_context.mla_slot_mapping,
                    num_dcp_decode_tokens,
                )
                gathered_context.write_new_tokens = None
            elif gathered_context.num_groups == 1:
                write_new_tokens(0, int(gathered_context.mla_slot_mapping.shape[0]))
                gathered_context.write_new_tokens = None
            else:
                # ShardQ v2, several request groups: each group's tokens land
                # while the attention holds it.
                gathered_context.write_new_tokens = write_new_tokens

        mha_use_quant_output = (
            quant_key is not None
            and self.prefill_backend is not None
            and self.prefill_backend.supports_quant_output(quant_key)
            and attn_metadata is not None
            and attn_metadata.prefill is not None
            and (
                not self.impl.is_sparse
                or attn_metadata.prefill.route  # type: ignore[attr-defined]
                is SparseMLAPrefillRoute.DENSE_MHA
            )
            and attn_metadata.prefill.chunked_context is None
            and self.impl.dcp_world_size <= 1
        )

        if num_mha_tokens > 0:
            if mha_use_quant_output:
                mha_output = quant_output
                mha_output_scale = output_scale
            else:
                mha_output = output
                mha_output_scale = None

            self.impl.forward_mha(  # type: ignore[attr-defined]
                q[num_mqa_tokens:],
                k_c_normed[num_mqa_tokens:],
                k_pe[num_mqa_tokens:],
                kv_cache,
                attn_metadata,
                self._k_scale,
                output=mha_output[num_mqa_tokens:num_actual_toks],
                output_scale=mha_output_scale,
            )

        shardq_proj = (
            num_mqa_tokens > 0
            and num_mha_tokens == 0
            and gathered_context is not None
            and gathered_context.split is not None
            and self.W_UK_T_shardq is not None
            and self.W_UV_shardq is not None
            and mqa_q_prepared is None
        )
        if shardq_proj:
            assert gathered_context is not None
            # ShardQ v2: the prefill rows exchange the 16-bit query before W_UK
            # and the value output after W_UV (forward_mqa_shardq_proj); the
            # step's leading decode rows keep the DCP path.
            nd = gathered_context.num_decode_tokens
            value = self.impl.forward_mqa_shardq_proj(  # type: ignore[attr-defined]
                q[nd:num_mqa_tokens],
                self.W_UK_T_shardq,
                self.W_UV_shardq,
                self._q_scale,
                kv_cache,
                attn_metadata,
                self,
            )
            output[nd:num_mqa_tokens].view(value.shape).copy_(value)
            if nd:
                decode_q = self._prepare_mqa_query(
                    q[:nd], qrep_decode=False, gather_query=False
                )
                if isinstance(decode_q, tuple):
                    decode_q = torch.cat(decode_q, dim=-1)
                decode_out = self._forward_dcp_decode(
                    decode_q, kv_cache, attn_metadata, gathered_context
                )
                self._v_up_proj(decode_out, out=output[:nd])
        elif (
            num_mqa_tokens > 0
            and (
                row_cap := self._dcp_mqa_row_cap(
                    shardq, num_mqa_tokens, q_dcp_replicated, mqa_q_prepared
                )
            )
            is not None
        ):
            # The DCP path's rows are bounded (dcp_path_row_bound / ShardQ v2):
            # run this step's MQA in row chunks of that many rows, end to end.
            self._dcp_mqa_in_row_chunks(
                q[:num_mqa_tokens],
                kv_cache,
                attn_metadata,
                output[:num_mqa_tokens],
                row_cap,
                decode_rows_only=use_mha,
            )
        elif num_mqa_tokens > 0:
            has_mla_lora = hasattr(self.kv_b_proj, "apply_mla_absorbed_kv_b_lora")
            use_fused_v_up_proj = (
                self.W_UV_dcp is not None
                and not has_mla_lora
                and gathered_context is None
            )
            mqa_output_slice = output[:num_mqa_tokens]
            if mqa_q_prepared is not None:
                mqa_q = mqa_q_prepared[:num_mqa_tokens]
            elif q_dcp_replicated is not None and gathered_context is None:
                mqa_q = self._prepare_mqa_query(
                    q_dcp_replicated[:num_mqa_tokens], qrep_decode=True
                )
            else:
                # A DCP ShardQ step exchanges the local heads' query (shard_q)
                # instead of gathering it.
                mqa_q = self._prepare_mqa_query(
                    q[:num_mqa_tokens],
                    qrep_decode=False,
                    fused_q_heads=self._fused_decode_query_heads(attn_metadata),
                    gather_query=gathered_context is None,
                )
            mqa_metadata = attn_metadata
            mqa_kv_cache = kv_cache
            if shardq is not None:
                decode_q, mqa_q = shard_q(mqa_q, shardq)
                decode_out = None
                if decode_q.shape[0] and gathered_context is not None:
                    # Decode tokens keep the DCP path.
                    decode_out = self._forward_dcp_decode(
                        decode_q, kv_cache, attn_metadata, gathered_context
                    )
                elif decode_q.shape[0]:
                    # Decode tokens attend head-sharded.
                    decode_out, _ = self.impl.forward_mqa(  # type: ignore[attr-defined]
                        decode_q, kv_cache, attn_metadata, self
                    )
                mqa_metadata = shardq.attn_metadata
                if gathered_context is not None:
                    mqa_kv_cache = gathered_context.mla_view(kv_cache)

            # call decode attn
            if not self.impl.is_sparse:
                assert attn_metadata.decode is not None
            attn_out, lse = self.impl.forward_mqa(  # type: ignore[attr-defined]
                mqa_q, mqa_kv_cache, mqa_metadata, self
            )
            if shardq is not None:
                attn_out = unshard_out(attn_out, shardq, decode_out)

            # correct dcp attn_out with lse.
            if self.impl.dcp_world_size > 1 and gathered_context is None:
                assert lse is not None
                assert self.dcp_manager is not None
                decode_metadata = attn_metadata.decode
                if not use_mha and not self.use_pcp:
                    seq_lens = cast(torch.Tensor, attn_metadata.seq_lens)  # type: ignore[attr-defined]
                    query_start_loc = attn_metadata.query_start_loc
                else:
                    seq_lens = (
                        decode_metadata.seq_lens
                        if decode_metadata is not None
                        else cast(torch.Tensor, attn_metadata.seq_lens)[  # type: ignore[attr-defined]
                            : attn_metadata.num_decodes
                        ]
                    )
                    query_start_loc = attn_metadata.query_start_loc[
                        : attn_metadata.num_decodes + 1
                    ]
                # Under PCP+DCP the prefill rows attended over the gathered KV,
                # so only the decode rows carry an LSE and take part in the merge.
                num_merge_rows = lse.shape[0]
                if use_fused_v_up_proj:
                    assert self.dcp_manager.v_up_proj_combine is not None
                    self.dcp_manager.v_up_proj_combine(
                        attn_out,
                        lse,
                        self.W_UV_dcp,
                        mqa_output_slice,
                        seq_lens=seq_lens,
                        query_start_loc=query_start_loc,
                    )
                elif num_merge_rows == attn_out.shape[0]:
                    attn_out = self.dcp_manager.combine(
                        attn_out,
                        lse,
                        seq_lens=seq_lens,
                        query_start_loc=query_start_loc,
                    )
                elif num_merge_rows > 0:
                    attn_out[:num_merge_rows] = self.dcp_manager.combine(
                        attn_out[:num_merge_rows],
                        lse,
                        seq_lens=seq_lens,
                        query_start_loc=query_start_loc,
                    )
                if self.use_pcp:
                    attn_out = finalize_mla_pcp_decode(attn_out, self.num_heads)

            # v_up projection, unless the DCP merge already applied it
            if not use_fused_v_up_proj:
                self._v_up_proj(attn_out, out=mqa_output_slice)

        if quant_key is not None:
            quant_idx = num_mqa_tokens if mha_use_quant_output else num_actual_toks
            if quant_idx == 0:
                return quant_output
            actual = output[:quant_idx]
            if quant_key == kNvfp4Dynamic:
                # NVFP4: two FP4 values packed into one uint8
                assert output_block_scale is not None
                fp4_data, fp4_scales = ops.scaled_fp4_quant(actual, output_scale)
                quant_output[:quant_idx].copy_(fp4_data)
                output_block_scale[: fp4_scales.shape[0]].copy_(fp4_scales)
            elif quant_key in (kFp8Dynamic128Sym, kFp8Dynamic64Sym):
                # Per-group FP8
                assert output_block_scale is not None
                assert quant_group_size is not None, (
                    "Group FP8 output quant requested but "
                    "quant_group_size not passed through custom op"
                )
                fp8_min, fp8_max = get_fp8_min_max()
                torch.ops._C.per_token_group_fp8_quant(
                    actual,
                    quant_output[:quant_idx],
                    output_block_scale[:quant_idx],
                    quant_group_size,
                    1e-10,  # eps
                    fp8_min,
                    fp8_max,
                    quant_scale_ue8m0,
                    quant_col_major,
                    quant_tma_aligned,
                )
            elif quant_key == kFp8StaticTensorSym:
                # Static FP8 quantization
                if self._aiter_output_quant:
                    torch.ops.vllm.rocm_aiter_per_tensor_quant(
                        quant_output[:quant_idx], actual, output_scale, False
                    )
                else:
                    fp8_data, _ = self._quant_fp8_op(actual, output_scale)
                    quant_output[:quant_idx].copy_(fp8_data)
            else:
                raise ValueError(f"Unsupported quant_key: {quant_key}")
            return quant_output

        if self.use_pcp and output_padded.shape[0] > num_actual_toks:
            output_padded[num_actual_toks:].zero_()
        return output_padded

    def _dcp_mqa_row_cap(
        self,
        shardq: Any,
        num_mqa_tokens: int,
        q_dcp_replicated: torch.Tensor | None,
        mqa_q_prepared: torch.Tensor | None,
    ) -> int | None:
        """Rows per chunk when this step's DCP-path MQA runs in row chunks, else
        None. A backend whose memory profile claims the DCP path's working set
        (the gathered and head-padded query, the partial output and LSE, the
        combine) for a bounded number of rows (`dcp_path_max_rows`) gets steps
        with more MQA rows in chunks of that many rows: under ShardQ v2 the
        dense-MHA steps' MQA rows (the MLA builder's decode rows), on a
        bounded decode-only instance its rare larger steps."""
        row_cap = getattr(self.impl, "dcp_path_max_rows", None)
        if (
            row_cap is None
            or num_mqa_tokens <= row_cap
            or shardq is not None
            or self.impl.dcp_world_size <= 1
            or self.use_pcp
            or q_dcp_replicated is not None
            or mqa_q_prepared is not None
            or self.W_UV_dcp is not None
            or self.hisparse_cache is not None
            or self.dcp_manager is None
            or self.dcp_manager.query_gather is None
        ):
            return None
        return row_cap

    def _dcp_mqa_in_row_chunks(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: "MLACommonMetadata",
        output: torch.Tensor,
        row_cap: int,
        *,
        decode_rows_only: bool,
    ) -> None:
        """The DCP path's MQA of `output`'s rows (the step's leading rows) in
        chunks of at most `row_cap` rows, each end to end: W_UK and the query
        gather, the DCP-local partial and LSE, the combine and W_UV into its
        rows of `output`. Rows are independent and each chunk runs the same
        kernels on its rows, so the output equals the whole-step pass; the
        working set is one chunk's."""
        assert self.dcp_manager is not None
        step_seq_lens = cast(torch.Tensor, getattr(attn_metadata, "seq_lens", None))
        if decode_rows_only:
            num_decodes = attn_metadata.num_decodes
            decode_metadata = attn_metadata.decode
            seq_lens = (
                decode_metadata.seq_lens
                if decode_metadata is not None
                else step_seq_lens[:num_decodes]
            )
            query_start_loc = attn_metadata.query_start_loc[: num_decodes + 1]
        else:
            seq_lens = step_seq_lens
            query_start_loc = attn_metadata.query_start_loc
        num_rows = output.shape[0]
        num_decode_tokens = attn_metadata.num_decode_tokens
        topk_start = getattr(attn_metadata, "topk_start", 0)
        req_id_per_token = getattr(attn_metadata, "req_id_per_token", None)
        for start in range(0, num_rows, row_cap):
            end = min(start + row_cap, num_rows)
            # W_UK, the FP8 query and the DCP query gather of the chunk's rows.
            mqa_q = self._prepare_mqa_query(q[start:end], qrep_decode=False)
            chunk_metadata = attn_metadata
            if req_id_per_token is not None:
                # The chunk's rows: their requests and top-k rows.
                chunk_metadata = replace(
                    attn_metadata,  # type: ignore[type-var]
                    req_id_per_token=req_id_per_token[start:],
                    topk_start=topk_start + start,
                    num_decode_tokens=max(0, num_decode_tokens - start),
                )
            out, lse = self.impl.forward_mqa(  # type: ignore[attr-defined]
                mqa_q, kv_cache, chunk_metadata, self
            )
            assert lse is not None
            # The chunk's rows keep their requests: request boundaries are
            # shifted to the chunk and clamped to its rows, which keeps each
            # row's request (and the rows past the last request) as before.
            out = self.dcp_manager.combine(
                out,
                lse,
                seq_lens=seq_lens,
                query_start_loc=(query_start_loc - start).clamp_(0, end - start),
            )
            self._v_up_proj(out, out=output[start:end])

    def _shardq_proj_capable(self) -> bool:
        """Whether ShardQ v2 steps exchange the 16-bit query before W_UK and
        the value output after W_UV (forward_mqa_shardq_proj): ShardQ v2 under
        DCP on an impl that supports it, plain W_UK / W_UV, a per-tensor FP8
        cache with an FP8 query, no query head padding of the layer's own, no
        PCP, HiSparse or DCP query replication."""
        if not self.use_shardq:
            return False
        attention_config = self._vllm_config.attention_config
        return (
            attention_config.dcp_prefill_layout == "shardq_v2"
            and self.impl.dcp_world_size > 1
            and get_tp_group().world_size > 1
            and bool(getattr(self.impl, "supports_dcp_shardq_v2", False))
            and self.kv_cache_dtype in ("fp8", "fp8_e4m3")
            and bool(getattr(self.impl, "supports_quant_query_input", False))
            and self.q_pad_num_heads is None
            and not self.use_pcp
            and self.hisparse_cache is None
            and not self.dcp_q_replicate
            and not self.is_aiter_triton_fp4_bmm_enabled
            and not self.is_aiter_triton_fp8_bmm_enabled
            and not getattr(self, "is_amx_bmm_enabled", False)
        )

    def _shardq_fused_kv_insert(
        self,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: "MLACommonMetadata | None",
    ) -> "DcpShardQContext | None":
        """The gathered context of a ShardQ v2 step of one request group whose
        new tokens' MLA rows forward_impl writes into the local cache and the
        workspace with one kernel (shardq_kv_insert; bitwise as two
        concat_and_cache_mla writes), else None."""
        if (
            not self.use_shardq
            or attn_metadata is None
            or self.hisparse_cache is not None
            or self.use_pcp
            or self.kv_cache_dtype not in ("fp8", "fp8_e4m3")
            or kv_cache.numel() == 0
        ):
            return None
        shardq = getattr(attn_metadata, "shardq", None)
        context = getattr(shardq, "gathered_context", None)
        if context is None or context.split is None or context.num_groups != 1:
            return None
        from vllm.v1.attention.ops.dcp_shardq.kv_insert import (
            shardq_kv_insert_supported,
        )

        cache = kv_cache.view(current_platform.fp8_dtype())
        if not shardq_kv_insert_supported(
            kv_c_normed, k_pe.reshape(k_pe.shape[0], -1), cache
        ):
            return None
        return context

    def _warm_dcp_fallback_in_profile(self) -> bool:
        """Whether the memory profile warms the DCP path's NCCL fallback and
        its Triton variants on a layer without DCP ShardQ: with the serving
        shape warmup (KernelConfig.serving_shape_warmup), with the DCP path's
        rows bounded (it then warms only that bound), or under ShardQ v2."""
        vllm_config = self._vllm_config
        attention_config = vllm_config.attention_config
        return (
            vllm_config.kernel_config.serving_shape_warmup
            or attention_config.dcp_path_row_bound
            or attention_config.dcp_prefill_layout == "shardq_v2"
        )

    def _forward_dcp_decode(
        self,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: "MLACommonMetadata",
        gathered_context: "DcpShardQContext",
    ) -> torch.Tensor:
        """The attention output of a DCP ShardQ step's leading decode tokens
        (head-sharded query) on the DCP path: query gather, the DCP-local
        partials, LSE combine."""
        assert self.dcp_manager is not None
        assert self.dcp_manager.query_gather is not None
        num_decodes = gathered_context.num_decodes
        out, lse = self.impl.forward_mqa(  # type: ignore[attr-defined]
            self.dcp_manager.query_gather(q), kv_cache, attn_metadata, self
        )
        assert lse is not None
        return self.dcp_manager.combine(
            out,
            lse,
            seq_lens=attn_metadata.seq_lens[:num_decodes],  # type: ignore[attr-defined]
            query_start_loc=attn_metadata.query_start_loc[: num_decodes + 1],
        )

    def prepare_mqa_query(
        self, q: torch.Tensor, kv_c_normed: torch.Tensor, k_pe: torch.Tensor
    ) -> torch.Tensor | None:
        """Write the KV cache, then absorb, concat (and DCP-gather) the MQA
        query of all tokens ahead of `forward`, so this can overlap independent
        work such as the indexer. `forward` given the result skips its KV-cache
        write and attends with the leading rows, as MQA tokens come first.
        Only the symmetric-memory gather is moved: an NCCL gather could race
        concurrent collectives on the same communicator."""
        attn_metadata = get_attention_context(self.layer_name)[0]
        if self.use_pcp or self.hisparse_cache is not None or attn_metadata is None:
            return None
        if self.impl.dcp_world_size > 1:
            assert self.dcp_manager is not None
            if q.shape[0] > self.dcp_manager.direct_query_gather_max_tokens:
                return None
            # DCP ShardQ steps do not gather the query.
            if getattr(attn_metadata, "dcp_gathered_context", None) is not None:
                return None
        if self.writes_kv_cache:
            torch.ops.vllm.unified_mla_kv_cache_update(
                kv_c_normed,
                k_pe,
                _encode_layer_name(self.layer_name),
                self.kv_cache_dtype,
                self._k_scale,
            )
        mqa_q = self._prepare_mqa_query(
            q,
            qrep_decode=False,
            fused_q_heads=self._fused_decode_query_heads(attn_metadata),
        )
        # Concat here rather than into the backend's shared workspace.
        return torch.cat(mqa_q, dim=-1) if isinstance(mqa_q, tuple) else mqa_q

    def _fused_decode_query_heads(self, attn_metadata: Any) -> int | None:
        # The impl picks the decode path per batch, so this stays per step.
        # The fused query kernel cannot add kv_b_proj adapters.
        if not self.is_aiter_fused_decode_query_enabled or hasattr(
            self.kv_b_proj, "apply_mla_absorbed_kv_b_lora"
        ):
            return None
        return self.impl.decode_query_padded_num_heads(attn_metadata)  # type: ignore[attr-defined]

    def _prepare_mqa_query(
        self,
        mqa_q: torch.Tensor,
        qrep_decode: bool,
        fused_q_heads: int | None = None,
        gather_query: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """Absorb the MQA query (and, with `gather_query`, DCP-gather it)."""
        fp8_attention = is_quantized_kv_cache(self.kv_cache_dtype)
        mqa_q_nope, mqa_q_pe = mqa_q.split(
            [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
        )

        # Convert from (B, N, P) to (N, B, P)
        mqa_q_nope = mqa_q_nope.transpose(0, 1)

        if self.q_pad_num_heads is not None:
            B, N, L = mqa_q_pe.shape
            mqa_pe_padded = mqa_q_pe.new_empty((B, self.q_pad_num_heads, L))
            mqa_pe_padded.resize_((B, N, L))
            mqa_pe_padded.copy_(mqa_q_pe)
            mqa_q_pe = mqa_pe_padded

        # A selected specialized backend may write the FP8 query (W_UK
        # absorption, RoPE concat and static quant) in one pass from the
        # unsplit query (`register_fused_uk_query`); None runs the passes below.
        uk_query = MLA_FUSED_UK_QUERY.get()
        uk_query_fp8 = (
            uk_query(self.impl, mqa_q, self.W_UK_T, self._q_scale)
            if uk_query is not None
            and fused_q_heads is None
            and not qrep_decode
            and fp8_attention
            and self.impl.supports_quant_query_input
            and self.q_pad_num_heads is None
            and mqa_q_pe.shape[-1] > 0
            and getattr(self.kv_b_proj, "apply_mla_absorbed_kv_b_lora", None) is None
            else None
        )

        if uk_query_fp8 is not None:
            mqa_q = uk_query_fp8
        elif fused_q_heads is not None:
            mqa_q = rocm_aiter_ops.fused_bf16_bmm_cat_quant_pad_mla(
                mqa_q_nope, self.W_UK_T, mqa_q_pe, self._q_scale, fused_q_heads
            )
        elif self.is_aiter_triton_fp4_bmm_enabled:
            mqa_ql_nope = rocm_aiter_ops.batched_gemm_a16wfp4(
                mqa_q_nope,
                self.W_K,
                self.W_K_scale,
                transpose_bm=True,
                prequant=True,
                y_scale=self._q_scale if fp8_attention else None,
            )
        elif self.is_aiter_triton_fp8_bmm_enabled:
            # Multiply+Transpose (N, B, P)x(N, P, L)->(N, B, L)->(B, N, L)
            mqa_ql_nope = rocm_aiter_ops.triton_fp8_bmm(
                mqa_q_nope,
                self.W_K,
                self.W_K_scale,
                group_size=128,
                transpose_bm=True,
            )
        elif self.is_amx_bmm_enabled:
            # bmm_cpu computes out[n] = mat1[n] @ mat2[n]^T against
            # AMXMLAImpl's own (N, L, P) packed W_UK -- same as prefill.
            N, B, P = mqa_q_nope.shape
            L = self.kv_lora_rank
            mqa_ql_nope = mqa_q_nope.new_empty((N, B, L))
            cpu_ops.bmm_cpu(
                mqa_ql_nope,
                mqa_q_nope,
                self.impl._w_uk_packed,  # type: ignore[attr-defined]
                True,
                self.impl._w_scale,  # type: ignore[attr-defined]
            )
            mqa_ql_nope = mqa_ql_nope.transpose(0, 1)
        else:
            # Pads the head_dim if necessary (for the underlying kernel)
            N, B, P = mqa_q_nope.shape
            W_UK_T = self.W_UK_T_dcp_qrep if qrep_decode else self.W_UK_T
            assert W_UK_T is not None
            _, _, L = W_UK_T.shape

            if self.q_pad_num_heads is not None:
                mqa_ql_nope = mqa_q_nope.new_empty((self.q_pad_num_heads, B, L))
                mqa_ql_nope.resize_((N, B, L))
                # Multiply (N, B, P) x (N, P, L) -> (N, B, L)
                torch.bmm(mqa_q_nope, W_UK_T, out=mqa_ql_nope)
                # Convert from (N, B, L) to (B, N, L)
                mqa_ql_nope = mqa_ql_nope.transpose(0, 1)
            elif (
                fp8_attention
                and self.impl.supports_quant_query_input
                and mqa_q_pe.shape[-1] > 0
            ):
                # Concatenate in place: the bmm writes the NoPE columns of
                # the token-major (B, N, L + R) query and the RoPE part is
                # copied beside it, so the FP8 query op quantizes one
                # contiguous tensor instead of concatenating first (that
                # concat is ~1 ms per layer of a 32k-token prefill).
                R = mqa_q_pe.shape[-1]
                mqa_q_cat = mqa_q_nope.new_empty((B, N, L + R))
                torch.bmm(mqa_q_nope, W_UK_T, out=mqa_q_cat[..., :L].transpose(0, 1))
                mqa_q_cat[..., L:].copy_(mqa_q_pe)
                mqa_ql_nope, mqa_q_pe = mqa_q_cat, mqa_q_pe[..., :0]
            else:
                # Write the (N, B, L) bmm result straight into a
                # token-major (B, N, L) buffer so the MQA query is already
                # contiguous; a NoPE model (qk_rope_head_dim == 0) then
                # needs no concat at all.
                mqa_ql_nope = mqa_q_nope.new_empty((B, N, L))
                torch.bmm(mqa_q_nope, W_UK_T, out=mqa_ql_nope.transpose(0, 1))

        if fused_q_heads is None and uk_query_fp8 is None:
            self._apply_lora_projection(
                mqa_q_nope, mqa_ql_nope[..., : self.kv_lora_rank], is_query=True
            )
            if fp8_attention and self.impl.supports_quant_query_input:
                assert mqa_ql_nope.shape[0] == mqa_q_pe.shape[0]
                assert mqa_ql_nope.shape[1] == mqa_q_pe.shape[1]
                mqa_q = self._decode_concat_quant_fp8_op(
                    mqa_ql_nope, mqa_q_pe, self._q_scale
                )
            else:
                mqa_q = (mqa_ql_nope, mqa_q_pe)
        if not gather_query:
            return mqa_q
        # concatenate nope + pe -> (B, N, L + P) (fp8 op above may have fused)
        if self.impl.dcp_world_size > 1:
            assert self.dcp_manager is not None
            if self.use_pcp:
                if self.impl.dcp_world_size > self.impl.pcp_world_size:
                    if isinstance(mqa_q, tuple):
                        mqa_q = torch.cat(mqa_q, dim=-1)
                    mqa_q = get_tp_group().all_gather(mqa_q, dim=1)
            else:
                if isinstance(mqa_q, tuple):
                    # concatenate mqa_ql_nope and mqa_q_pe -> (B, N, L + P)
                    mqa_q = torch.cat(mqa_q, dim=-1)
                if not qrep_decode:
                    assert self.dcp_manager.query_gather is not None
                    mqa_q = self.dcp_manager.query_gather(mqa_q)
        return mqa_q

    def _use_sparse_mha(self, attn_metadata: "MLACommonMetadata") -> bool:
        prefill = attn_metadata.prefill
        return (
            prefill is not None
            and prefill.route is not SparseMLAPrefillRoute.SPARSE_MQA  # type: ignore[attr-defined]
        )

    def process_weights_after_loading(self) -> None:
        act_dtype = self.act_dtype
        # Let per-backend impls do their own weight packing first (no-op
        # unless overridden), mirroring Attention.process_weights_after_loading.
        self.impl.process_weights_after_loading(act_dtype)

        if self.is_amx_bmm_enabled:
            # AMXMLAImpl already packed its own W_UK/W_UV above, for both
            # prefill and decode. Release the now-unused raw weight.
            replace_parameter(
                self.kv_b_proj, "weight", self.kv_b_proj.weight.new_empty(0)
            )
            return

        if self.dcp_q_replicate:
            # qrep wired here: validate unsupported decode backends once.
            assert self.q_pad_num_heads in (None, self.num_heads), (
                "DCP query replication is unsupported on head-padding MLA "
                "backends (q_pad_num_heads)."
            )
            if (
                self.is_aiter_triton_fp4_bmm_enabled
                or self.is_aiter_triton_fp8_bmm_enabled
            ):
                raise NotImplementedError(
                    "DCP query replication is not implemented for the aiter "
                    "FP4/FP8 MLA BMM paths."
                )

        W_UK, W_UV = split_kv_b_proj(
            self.kv_b_proj,
            act_dtype,
            self.kv_lora_rank,
            self.num_heads,
            self.qk_nope_head_dim,
            self.v_head_dim,
        )

        # If kv_b_proj_weight is unquantized, quantize it to mxfp4 if supported
        if self.is_aiter_triton_fp4_bmm_enabled:
            from vllm.model_executor.layers.quantization.quark.utils import (
                quark_quantize_weight_to_mxfp4,
            )

            W_K, W_K_scale = quark_quantize_weight_to_mxfp4(W_UK)
            W_V, W_V_scale = quark_quantize_weight_to_mxfp4(W_UV.permute(1, 2, 0))
            # Copy in place on reload so captured CUDA graphs stay valid.
            # Convert W_K from (L, N, P) to (N, L, P).
            for name, tensor in (
                ("W_K", W_K.transpose(0, 1)),
                ("W_K_scale", W_K_scale.transpose(0, 1)),
                ("W_V", W_V),
                ("W_V_scale", W_V_scale),
            ):
                replace_parameter(self, name, tensor)
        elif self.is_aiter_triton_fp8_bmm_enabled:
            W_K = W_UK.transpose(0, 1)  # 16 512 128
            W_V = W_UV.permute(1, 2, 0)  # 16 128 512
            W_K, W_K_scale = dynamic_per_batched_tensor_quant(
                W_K, dtype=current_platform.fp8_dtype()
            )
            W_V, W_V_scale = dynamic_per_batched_tensor_quant(
                W_V, dtype=current_platform.fp8_dtype()
            )
            # Copy in place on reload so captured CUDA graphs stay valid.
            for name, tensor in (
                ("W_K", W_K),
                ("W_K_scale", W_K_scale),
                ("W_V", W_V),
                ("W_V_scale", W_V_scale),
            ):
                replace_parameter(self, name, tensor)

            # The kernel operates on non-padded inputs. Hence, pre-compiling
            # triton kernel to avoid runtime compilation for unseen batch sizes
            # Pre-compile for batch sizes 1 to 1024 to cover most use-cases.
            # On DS-R1, this step adds roughly 50s to the model loading time.
            max_batch_size = 1024  # [ToDo] Find the optimal upper limit
            pre_compilation_list = list(range(1, max_batch_size + 1))
            if is_global_first_rank():
                pre_compilation_list = tqdm(
                    pre_compilation_list,
                    desc="[Aiter Triton] Pre-compiling fp8 BMM kernel",
                    total=max_batch_size,
                )

            for m in pre_compilation_list:
                x = torch.empty(
                    (self.W_K.shape[0], m, self.W_K.shape[2]),
                    dtype=torch.bfloat16,
                    device=self.W_K.device,
                )
                rocm_aiter_ops.triton_fp8_bmm(
                    x, self.W_K, self.W_K_scale, group_size=128, transpose_bm=True
                )

                x = torch.empty(
                    (self.W_V.shape[0], m, self.W_V.shape[2]),
                    dtype=torch.bfloat16,
                    device=self.W_V.device,
                )
                rocm_aiter_ops.triton_fp8_bmm(
                    x, self.W_V, self.W_V_scale, group_size=128, transpose_bm=True
                )
        elif self._shardq_proj_capable():
            # ShardQ v2 steps run W_UK and W_UV on token rows with every head
            # (forward_mqa_shardq_proj): gather all TP ranks' heads, in the
            # exchange's head order (rank-major), and keep this rank's heads as
            # views of them.
            tp = get_tp_group()
            w_uk_t = tp.all_gather(W_UK.permute(1, 2, 0).contiguous(), dim=0)
            w_uv = tp.all_gather(W_UV.transpose(0, 1).contiguous(), dim=0)
            heads = slice(
                tp.rank_in_group * self.num_heads,
                (tp.rank_in_group + 1) * self.num_heads,
            )
            replace_parameter(self, "W_UK_T_shardq", w_uk_t)
            replace_parameter(self, "W_UV_shardq", w_uv)
            if os.environ.get("K31_SHARDQ_UV_LATENT") == "1":
                # Aggregated engines also run the specialized decode, which reads
                # the kv_b_proj.T views (latent-contiguous W_UV), as without ShardQ.
                replace_parameter(self, "W_UV", W_UV.transpose(0, 1))
                replace_parameter(self, "W_UK_T", W_UK.permute(1, 2, 0))
            else:
                replace_parameter(self, "W_UV", self.W_UV_shardq[heads])
                replace_parameter(self, "W_UK_T", self.W_UK_T_shardq[heads])
        else:
            # Convert from (L, N, V) to (N, L, V)
            replace_parameter(self, "W_UV", W_UV.transpose(0, 1))
            # Convert from (L, N, P) to (N, P, L)
            replace_parameter(self, "W_UK_T", W_UK.permute(1, 2, 0))
            if self.dcp_q_replicate:
                replace_parameter(
                    self,
                    "W_UK_T_dcp_qrep",
                    get_dcp_group().all_gather(self.W_UK_T.contiguous(), dim=0),
                )
            if (
                self.dcp_manager is not None
                and self.dcp_manager.v_up_proj_combine is not None
            ):
                replace_parameter(
                    self,
                    "W_UV_dcp",
                    get_dcp_group().all_gather(self.W_UV.contiguous(), dim=0),
                )

        # If we should not load quant weights, we initialize the scales to 1.0
        # as the default value. See [Note: Register q/k/v/prob scales in state dict]
        # for more details.
        quant_method = (
            resolve_quant_method(self.quant_config, self, prefix=self.layer_name)
            if self.quant_config
            else None
        )
        if not should_load_quant_weights(quant_method):
            set_default_quant_scales(self, register_buffer=False)

    def get_attn_backend(self) -> type[AttentionBackend]:
        return self.attn_backend

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        kv_cache_dtype = kv_cache_dtype_str_to_dtype(
            self.kv_cache_dtype, vllm_config.model_config
        )
        common_kwargs = dict(
            block_size=vllm_config.cache_config.block_size,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=self.head_size,
            dtype=kv_cache_dtype,
            cache_dtype_str=self.kv_cache_dtype,
            kv_quant_mode=get_kv_quant_mode(self.kv_cache_dtype),
            # ds_mla layouts pack NoPE + RoPE + scales into one opaque per-token
            # blob, so the size is not derivable from head_size.
            state_content_bytes=(
                mxfp4_row_bytes(self.head_size)
                if self.kv_cache_dtype == "mxfp4_mla"
                else cast(MLAAttentionImpl, self.impl).get_fp8_ds_mla_row_bytes()
                if self.kv_cache_dtype == "fp8_ds_mla"
                else DS_MLA_STATE_CONTENT_BYTES.get(self.kv_cache_dtype)
            ),
        )
        if self.sliding_window is not None:
            return SlidingWindowManager.layer_config(
                MLAAttentionSpec(**common_kwargs), sliding_window=self.sliding_window
            )
        spec = MLAAttentionSpec(
            **common_kwargs,
            cache_role=(
                SparseCacheRole.SPARSE if self.topk_buffer_width is not None else None
            ),
            topk_buffer_width=self.topk_buffer_width,
            is_index_group_leader=self.indexer is not None,
        )
        return FullAttentionManager.layer_config(spec)

    def _apply_lora_projection(
        self, x: torch.Tensor, out: torch.Tensor, *, is_query: bool
    ) -> None:
        """Add kv_b_proj adapters to the absorbed, head-major MLA projection."""
        apply_lora = getattr(self.kv_b_proj, "apply_mla_absorbed_kv_b_lora", None)
        if apply_lora is not None:
            apply_lora(
                x,
                out,
                qk_nope_head_dim=self.qk_nope_head_dim,
                is_query=is_query,
                gather_dcp=is_query and self.dcp_q_replicate,
            )

    def _v_up_proj(self, x: torch.Tensor, out: torch.Tensor):
        # Convert from (B, N, L) to (N, B, L)
        x = x.view(-1, self.num_heads, self.kv_lora_rank).transpose(0, 1)
        lora_input = x
        out = out.view(-1, self.num_heads, self.v_head_dim)
        if self.is_aiter_triton_fp4_bmm_enabled:
            out = rocm_aiter_ops.batched_gemm_a16wfp4(
                x,
                self.W_V,
                self.W_V_scale,
                out,
                transpose_bm=True,
                prequant=True,
                y_scale=None,
            )
            x = out.view(-1, self.num_heads * self.v_head_dim)
        elif self.is_aiter_triton_fp8_bmm_enabled:
            # Multiply + Transpose (N, B, L) x (N, L, V)->(N, B, V)->(B, N, V)
            x = rocm_aiter_ops.triton_fp8_bmm(
                x, self.W_V, self.W_V_scale, group_size=128, transpose_bm=True, YQ=out
            )
        elif (
            self.is_aiter_triton_bf16_bmm_enabled
            and rocm_aiter_ops.is_triton_bf16_bmm_tuned(
                x.shape[0], x.shape[1], self.v_head_dim, self.kv_lora_rank
            )
        ):
            # Same product as the torch.bmm fallback; the kernel takes W as (N, V, L).
            rocm_aiter_ops.triton_bf16_bmm(
                x, self.W_UV.transpose(1, 2), out.transpose(0, 1)
            )
        elif self.is_amx_bmm_enabled:
            # bmm_cpu computes out[n] = mat1[n] @ mat2[n]^T against
            # AMXMLAImpl's own (N, V, L) packed W_UV -- same as prefill.
            cpu_ops.bmm_cpu(
                out.transpose(0, 1),
                x,
                self.impl._w_uv_packed,  # type: ignore[attr-defined]
                True,
                self.impl._w_scale,  # type: ignore[attr-defined]
            )
        else:
            # Multiply + Transpose (N, B, L) x (N, L, V)->(N, B, V)->(B, N, V)
            torch.bmm(x, self.W_UV, out=out.transpose(0, 1))

        self._apply_lora_projection(lora_input, out, is_query=False)


def unified_mla_kv_cache_update(
    kv_c_normed: torch.Tensor,
    k_pe: torch.Tensor,
    layer_name: LayerNameType,
    kv_cache_dtype: str,
    k_scale: torch.Tensor,
) -> torch.Tensor:
    """Returns a dummy that is passed to unified_attention to signal a side effect and
    the data dependency between them to ensure torch.compile preserves ordering.
    """
    layer_name = _resolve_layer_name(layer_name)
    attn_metadata, attn_layer, kv_cache, layer_slot_mapping = get_attention_context(
        layer_name
    )
    attn_layer.prepare_kv_cache_update(attn_metadata)
    if layer_slot_mapping is not None:
        attn_layer.update_kv_cache(
            kv_c_normed,
            k_pe,
            kv_cache,
            layer_slot_mapping,
            attn_metadata,
            kv_cache_dtype,
            k_scale,
        )

    return torch.empty(0, device=kv_c_normed.device, dtype=kv_c_normed.dtype)


def unified_mla_kv_cache_update_fake(
    kv_c_normed: torch.Tensor,
    k_pe: torch.Tensor,
    layer_name: LayerNameType,
    kv_cache_dtype: str,
    k_scale: torch.Tensor,
) -> torch.Tensor:
    return torch.empty(0, device=kv_c_normed.device, dtype=kv_c_normed.dtype)


direct_register_custom_op(
    op_name="unified_mla_kv_cache_update",
    op_func=unified_mla_kv_cache_update,
    fake_impl=unified_mla_kv_cache_update_fake,
)


@eager_break_during_capture
@maybe_transfer_kv_layer
def unified_mla_attention_with_output(
    q: torch.Tensor,
    kv_c_normed: torch.Tensor,
    k_pe: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerNameType,
    output_scale: torch.Tensor | None = None,
    output_block_scale: torch.Tensor | None = None,
    kv_cache_dummy_dep: torch.Tensor | None = None,
    quant_group_size: int | None = None,
    quant_scale_ue8m0: bool | None = None,
    quant_col_major: bool | None = None,
    quant_tma_aligned: bool | None = None,
    q_dcp_replicated: torch.Tensor | None = None,
    mqa_q_prepared: torch.Tensor | None = None,
) -> None:
    # kv_cache_dummy_dep is not used but accepting it creates a data dependency
    # that ensures torch.compile preserves ordering between KV cache update and
    # attention forward.
    del kv_cache_dummy_dep
    layer_name = _resolve_layer_name(layer_name)
    attn_metadata, layer, kv_cache, _ = get_attention_context(layer_name)
    if not layer.writes_kv_cache:
        # Read-only KV-sharing layers skip unified_mla_kv_cache_update, which
        # prepares the HiSparse cache for this batch.
        layer.prepare_kv_cache_update(attn_metadata)
    if layer.hisparse_cache is not None:
        layer.hisparse_cache.finish_kv_update()
    layer.forward_impl(
        q,
        kv_c_normed,
        k_pe,
        kv_cache,
        attn_metadata,
        output=output,
        output_scale=output_scale,
        output_block_scale=output_block_scale,
        quant_group_size=quant_group_size,
        quant_scale_ue8m0=quant_scale_ue8m0,
        quant_col_major=quant_col_major,
        quant_tma_aligned=quant_tma_aligned,
        q_dcp_replicated=q_dcp_replicated,
        mqa_q_prepared=mqa_q_prepared,
    )


direct_register_custom_op(
    op_name="unified_mla_attention_with_output",
    op_func=unified_mla_attention_with_output,
    mutates_args=["output", "output_block_scale"],
    dispatch_key=current_platform.dispatch_key,
    tags=(torch.Tag.flexible_layout,),
)


class QueryLenSupport(Enum):
    """Defines the level of query length support for an attention backend's
    decode pipeline.

    - SINGLE_ONLY: Decode pipeline only supports single-token queries
                   (query_len=1)
    - UNIFORM: Decode pipeline supports uniform multi-token queries
               (all requests must have same query_len > 1)
    - VARLEN: Decode pipeline supports variable-length queries
              (mixed query lengths in same batch)
    """

    SINGLE_ONLY = "single_only"
    UNIFORM = "uniform"
    VARLEN = "varlen"


def dynamic_per_batched_tensor_quant(
    x: torch.Tensor, dtype: torch.dtype = torch.float8_e4m3fn
):
    DTYPE_MAX = torch.finfo(dtype).max
    min_val, max_val = x.aminmax()
    amax = torch.maximum(min_val.abs(), max_val.abs()).clamp(min=1e-10)
    scale = DTYPE_MAX / amax
    x_scl_sat = (x * scale).clamp(min=-DTYPE_MAX, max=DTYPE_MAX)
    return x_scl_sat.to(dtype).contiguous(), scale.float().reciprocal()


@CustomOp.register(
    "mla_decode_concat_quant_fp8",
    dynamic_arg_dims={"decode_ql_nope": 0, "decode_q_pe": 0},
)
class _DecodeConcatQuantFP8(QuantFP8):
    """QuantFP8 variant that concatenates decode_ql_nope and decode_q_pe before
    quantization. When disabled, forward_native is compiled via torch.compile,
    fusing cat/reshape/quant/view together.
    """

    def _make_forward(quant_fn):  # noqa: N805
        """Factory to create forward methods that concat before quantization."""

        def forward(
            self,
            decode_ql_nope: torch.Tensor,
            decode_q_pe: torch.Tensor,
            scale: torch.Tensor,
            scale_ub: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if decode_q_pe.shape[-1] == 0 and decode_ql_nope.is_contiguous():
                decode_q0 = decode_ql_nope
            else:
                decode_q0 = torch.cat((decode_ql_nope, decode_q_pe), dim=-1)
            decode_q_flat = decode_q0.reshape(decode_q0.shape[0], -1)
            decode_q, _ = quant_fn(self, decode_q_flat, scale, scale_ub)
            return decode_q.view(decode_q0.shape)

        return forward

    forward_native = _make_forward(QuantFP8.forward_native)  # type: ignore[arg-type]
    forward_cuda = _make_forward(QuantFP8.forward_cuda)  # type: ignore[arg-type]
    forward_hip = _make_forward(QuantFP8.forward_hip)  # type: ignore[arg-type]


class MLACommonBackend(AttentionBackend):
    @classmethod
    def customize_spec(cls, spec: "AttentionSpec") -> "AttentionSpec":
        """Per-token-head modes pack an inline fp32 scale pair after the
        latent data (single-sided: `head_size_v == 0` for MLA)."""
        spec = super().customize_spec(spec)
        mode = spec.kv_quant_mode
        if spec.state_content_bytes is not None or not mode.is_per_token_head:
            return spec
        head_size = spec.head_size
        if mode == KVQuantMode.INT4_PER_TOKEN_HEAD:
            head_size //= 2
        scale_bytes = get_dtype_size(torch.float32)
        content = head_size * get_dtype_size(spec.dtype) + 2 * scale_bytes
        return replace(spec, state_content_bytes=content)

    @staticmethod
    def get_name() -> str:
        return "TRITON_MLA"

    @staticmethod
    def get_builder_cls() -> type["MLACommonMetadataBuilder"]:
        return MLACommonMetadataBuilder

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [320, 512, 576]

    @classmethod
    def is_mla(cls) -> bool:
        return True


@dataclass
class MLACommonPrefillMetadata:
    """Prefill Specific Metadata"""

    @dataclass(slots=True)
    class ContextChunk:
        """One workspace-sized slice of paged context for a run of prefills."""

        index: int
        request_slice: slice
        token_slice: slice
        continuation_token_end: int
        is_continuation: bool
        num_context_tokens: int
        query_start_loc: torch.Tensor
        max_query_len: int
        cu_seq_lens: torch.Tensor
        starts: torch.Tensor
        max_seq_len: int
        seq_lens: torch.Tensor
        token_to_seq: torch.Tensor
        all_rows_active: bool

        # for mla DCP
        padded_local_seq_lens: list[int] | None = None
        local_context_lens_allranks: list[list[int]] | None = None
        padded_local_cu_seq_lens: torch.Tensor | None = None
        padded_local_token_to_seq: torch.Tensor | None = None
        num_local_context_tokens: int = 0
        local_starts: list[int] | None = None

        @property
        def num_requests(self) -> int:
            return self.request_slice.stop - self.request_slice.start

    @dataclass(slots=True)
    class ChunkedContextMetadata:
        context_lens: torch.Tensor
        workspace: torch.Tensor
        chunks: "list[MLACommonPrefillMetadata.ContextChunk]"
        context_lens_list: list[int]
        empty_token_slices: list[slice]
        dcp_manager: MLADCPManager | None = None

    block_table: torch.Tensor
    query_start_loc: torch.Tensor
    max_query_len: int
    chunked_context: ChunkedContextMetadata | None = None
    q_data_type: torch.dtype | None = None
    output_dtype: torch.dtype | None = None
    prefill_backend: MLAPrefillBackend | None = None
    query_lens_cpu: torch.Tensor | None = None
    topk_mask_workspace: torch.Tensor | None = None


@dataclass
class MLACommonDecodeMetadata:
    block_table: torch.Tensor
    seq_lens: torch.Tensor
    dcp_tot_seq_lens: torch.Tensor | None


D = TypeVar("D", bound=MLACommonDecodeMetadata)


@dataclass
class MLACommonMetadata(AttentionMetadata, Generic[D]):
    """Metadata for MLACommon.

    NOTE: Please read the comment at the top of the file before trying to
    understand this class
    """

    # NOTE(sang): Definition of context_len, query_len, and seq_len.
    # |---------- N-1 iteration --------|
    # |---------------- N iteration ---------------------|
    # |- tokenA -|......................|-- newTokens ---|
    # |---------- context_len ----------|
    # |-------------------- seq_len ---------------------|
    #                                   |-- query_len ---|

    num_reqs: int
    max_query_len: int
    max_seq_len: int

    num_actual_tokens: int  # Number of tokens excluding padding.
    query_start_loc: torch.Tensor
    slot_mapping: torch.Tensor

    # New for MLA (compared to FlashAttention)
    # For handling prefill decode split
    num_decodes: int
    num_decode_tokens: int
    num_prefills: int

    causal: bool = True

    # The dimension of the attention heads
    head_dim: int | None = None

    prefill: MLACommonPrefillMetadata | None = None
    decode: D | None = None
    # Set on token-sharded TP prefill steps (see vllm.v1.attention.ops.shardq).
    shardq: ShardQMetadata | None = None

    @property
    def dcp_gathered_context(self) -> "DcpShardQContext | None":
        """The gathered context of a DCP ShardQ step, or None."""
        return None if self.shardq is None else self.shardq.gathered_context

    def __post_init__(self):
        if self.head_dim is not None and not MLACommonBackend.supports_head_size(
            self.head_dim
        ):
            raise ValueError(f"Head dimension {self.head_dim} is not supported by MLA.")


M = TypeVar("M", bound=MLACommonMetadata)
A = TypeVar("A", bound=AttentionMetadata)


@dataclass(slots=True)
class MLADims:
    q_lora_rank: int | None
    kv_lora_rank: int
    qk_nope_head_dim: int
    qk_rope_head_dim: int
    v_head_dim: int


def get_mla_dims(model_config: ModelConfig) -> MLADims:
    hf_text_config = model_config.hf_text_config

    # Check if this is a DeepseekV4 config (uses unified head_dim + rope_head_dim)
    if get_compress_ratios(hf_text_config):
        # DeepseekV4 style config: unified head_dim with rope_head_dim
        head_dim = hf_text_config.head_dim
        rope_head_dim = hf_text_config.qk_rope_head_dim
        return MLADims(
            q_lora_rank=hf_text_config.q_lora_rank,
            kv_lora_rank=head_dim,
            qk_nope_head_dim=head_dim - rope_head_dim,
            qk_rope_head_dim=rope_head_dim,
            v_head_dim=head_dim,
        )

    # DeepseekV2/V3 style config
    return MLADims(
        q_lora_rank=getattr(hf_text_config, "q_lora_rank", None),
        kv_lora_rank=hf_text_config.kv_lora_rank,
        qk_nope_head_dim=hf_text_config.qk_nope_head_dim,
        qk_rope_head_dim=hf_text_config.qk_rope_head_dim,
        v_head_dim=hf_text_config.v_head_dim,
    )


@functools.cache
def backend_supports_prefill_query_quantization() -> bool:
    """Check if the selected MLA prefill backend supports query quantization.

    Currently supported backends:
    - FlashInfer
    - TRT-LLM Ragged

    Not supported:
    - FlashAttention (FA3/FA4)
    - Non-GB200 devices (FP8 prefill requires device capability 100)
    """
    # FP8 prefill query quantization requires GB200 (device capability 100)
    # for the necessary FP8 kernels at the moment.
    if not current_platform.is_device_capability_family(100):
        return False

    from vllm.config import get_current_vllm_config
    from vllm.v1.attention.backends.mla.prefill import get_mla_prefill_backend

    vllm_config = get_current_vllm_config()
    backend_cls = get_mla_prefill_backend(vllm_config)
    return backend_cls.get_name() in (
        "FLASHINFER",
        "TRTLLM_RAGGED",
        "TOKENSPEED_MLA",
    )


@dataclass(slots=True)
class _ContextChunkPlan:
    """Request-space layout of one context chunk, before tensors are built."""

    request_start: int
    request_end: int
    # Per-request context offset and row count, in request order.
    starts: list[int]
    seq_lens: list[int]
    is_continuation: bool


def plan_mla_context_chunks(
    context_lens: list[int],
    row_budget: int,
    max_context_chunk: int,
    split_alignment: int,
    padded_rows: Callable[[int], int],
) -> list[_ContextChunkPlan]:
    """Pack per-request contexts into workspace-sized chunks."""
    assert max_context_chunk > 0
    assert split_alignment > 0

    def aligned_split_len(start: int, remaining: int, available: int) -> int:
        max_split = min(
            max_context_chunk,
            round_down(remaining - 1, split_alignment),
        )
        low, high = 0, max_split // split_alignment
        while low < high:
            mid = (low + high + 1) // 2
            length = mid * split_alignment
            rows = padded_rows(start + length) - padded_rows(start)
            if rows <= available:
                low = mid
            else:
                high = mid - 1
        return low * split_alignment

    plans: list[_ContextChunkPlan] = []
    num_requests = len(context_lens)
    request = 0
    start = 0
    while request < num_requests:
        context_len = context_lens[request]
        if context_len == 0:
            assert start == 0
            request += 1
            continue

        request_start = request
        starts: list[int] = []
        seq_lens: list[int] = []
        rows = 0
        while request < num_requests and context_lens[request] > 0:
            remaining = context_lens[request] - start
            request_rows = padded_rows(start + remaining) - padded_rows(start)
            if rows + request_rows > row_budget:
                split_len = aligned_split_len(start, remaining, row_budget - rows)
                if split_len > 0:
                    starts.append(start)
                    seq_lens.append(split_len)
                    rows += padded_rows(start + split_len) - padded_rows(start)
                    start += split_len
                break
            rows += request_rows
            starts.append(start)
            seq_lens.append(remaining)
            request += 1
            start = 0
        assert seq_lens
        plans.append(
            _ContextChunkPlan(
                request_start=request_start,
                request_end=request_start + len(seq_lens),
                starts=starts,
                seq_lens=seq_lens,
                is_continuation=starts[0] > 0,
            )
        )
    return plans


def align_mla_chunked_context_workspace_size(
    vllm_config: VllmConfig,
    workspace_size: int,
) -> int:
    parallel_config = vllm_config.parallel_config
    alignment = vllm_config.cache_config.block_size
    if parallel_config.decode_context_parallel_size > 1:
        alignment = lcm(
            alignment,
            parallel_config.decode_context_parallel_size
            * parallel_config.cp_kv_cache_interleave_size,
        )
    return round_up(max(workspace_size, alignment), alignment)


def build_mla_chunked_context_metadata(
    *,
    context_lens_cpu: torch.Tensor,
    prefill_query_start_loc_cpu: torch.Tensor,
    chunked_prefill_workspace: torch.Tensor,
    chunked_prefill_workspace_size: int,
    block_size: int,
    align_chunk_to_block: bool,
    device: torch.device,
    dcp_world_size: int,
    dcp_local_block_size: int,
    dcp_virtual_block_size: int,
    dcp_manager: MLADCPManager | None = None,
    align_indptr: bool = False,
) -> "MLACommonPrefillMetadata.ChunkedContextMetadata | None":
    """Build chunked-context metadata for an MLA prefill.

    Shared by dense and sparse builders. Packs the prefill contexts into a flat
    list of workspace-sized per-request chunks and, under DCP, plans the
    per-rank interleaved local chunks the all-gather reduction consumes.

    Args:
        context_lens_cpu: Per-prefill context length (seq_len - query_len).
        prefill_query_start_loc_cpu: Prefill query cumulative offsets (0-based).
        chunked_prefill_workspace: Scratch buffer the context gather writes to.
        chunked_prefill_workspace_size: Row capacity of the workspace.
        block_size: KV cache page size for chunk-start alignment.
        align_chunk_to_block: Round the chunk size down to `block_size`.
        device: Target device for the returned tensors.
        dcp_world_size: Decode-context-parallel world size (1 if disabled).
        dcp_local_block_size: Per-rank interleave block size for DCP.
        dcp_virtual_block_size: `dcp_local_block_size * dcp_world_size`.
        dcp_manager: Shared MLA DCP collective manager.
        align_indptr: Align packed int32 indptr slices to 16 bytes for CuTe DSL.

    Returns:
        The chunked-context metadata, or None when no prefill has any context.

    """
    # NOTE: it is recommended you read the `Chunked Prefill` section in the
    # comment at the top of the file before trying to understand this code.
    context_lens = context_lens_cpu.tolist()
    if max(context_lens, default=0) <= 0:
        return None

    # The `gather_and_maybe_dequant_cache` kernel cannot handle chunk starts
    # that are not aligned to block_size, so a split request advances in
    # block-aligned steps.
    chunk_alignment = block_size if align_chunk_to_block else 1
    if dcp_world_size > 1:
        # Each rank gathers only its own shard, so a chunk's workspace cost is
        # 1/dcp_world_size of its context rows, rounded up to the interleave
        # block size. Sub-chunks are additionally aligned to the virtual block
        # size so that every rank's local start stays interleave-aligned.
        row_budget = chunked_prefill_workspace_size // dcp_world_size
        chunk_alignment = math.lcm(chunk_alignment, dcp_virtual_block_size)

        def padded_rows(rows: int) -> int:
            return cdiv(rows, dcp_virtual_block_size) * dcp_local_block_size
    else:
        row_budget = chunked_prefill_workspace_size

        def padded_rows(rows: int) -> int:
            return rows

    max_context_chunk = round_down(chunked_prefill_workspace_size, chunk_alignment)
    assert max_context_chunk > 0, (
        f"chunked prefill workspace ({chunked_prefill_workspace_size} rows) is "
        f"smaller than the context chunk alignment ({chunk_alignment} rows)"
    )

    plans = plan_mla_context_chunks(
        context_lens,
        row_budget,
        max_context_chunk,
        chunk_alignment,
        padded_rows,
    )

    query_start_loc = prefill_query_start_loc_cpu.tolist()
    empty_token_slices = [
        slice(query_start_loc[i], query_start_loc[i + 1])
        for i, context_len in enumerate(context_lens)
        if context_len == 0
    ]

    use_dcp = dcp_world_size > 1
    local_context_lens_allranks = (
        get_dcp_local_seq_lens(
            context_lens_cpu, dcp_world_size, None, dcp_local_block_size
        ).tolist()
        if use_dcp
        else None
    )

    # Concatenate the per-chunk fields so each one costs a single
    # host-to-device transfer, and remember where every chunk's slice lands.
    starts_flat: list[int] = []
    seq_lens_flat: list[int] = []
    cu_seq_lens_flat: list[int] = []
    cu_seqlens_q_flat: list[int] = []
    token_to_seq_parts: list[np.ndarray] = []
    padded_local_cu_seq_lens_flat: list[int] = []
    padded_local_token_to_seq_parts: list[np.ndarray] = []
    local_starts_per_chunk: list[list[int]] = []
    local_seq_lens_per_chunk: list[list[int]] = []
    layouts: list[tuple[slice, slice, slice, slice]] = []

    request_offset = boundary_offset = token_offset = local_token_offset = 0
    for plan in plans:
        num_requests = len(plan.seq_lens)
        num_tokens = sum(plan.seq_lens)
        num_local_tokens = num_tokens

        if align_indptr:
            # CuTe DSL requires 16-byte-aligned int32 indptrs.
            padding = -boundary_offset % 4
            cu_seq_lens_flat.extend([0] * padding)
            cu_seqlens_q_flat.extend([0] * padding)
            if use_dcp:
                padded_local_cu_seq_lens_flat.extend([0] * padding)
            boundary_offset += padding

        seq_lens_flat.extend(plan.seq_lens)
        cu_seq_lens_flat.extend(itertools.accumulate(plan.seq_lens, initial=0))
        query_base = query_start_loc[plan.request_start]
        cu_seqlens_q_flat.extend(
            query_start_loc[request] - query_base
            for request in range(plan.request_start, plan.request_end + 1)
        )
        token_to_seq_parts.append(
            np.repeat(np.arange(num_requests, dtype=np.int32), plan.seq_lens)
        )

        if use_dcp:
            # A request's local rows are its context rows sharded across ranks
            # and rounded up to the interleave block size, so the local start of
            # a continuation is the padded row count of the context before it.
            local_starts = [padded_rows(start) for start in plan.starts]
            local_seq_lens = [
                padded_rows(start + length) - local_start
                for start, length, local_start in zip(
                    plan.starts, plan.seq_lens, local_starts
                )
            ]
            local_starts_per_chunk.append(local_starts)
            local_seq_lens_per_chunk.append(local_seq_lens)
            padded_local_cu_seq_lens_flat.extend(
                itertools.accumulate(local_seq_lens, initial=0)
            )
            padded_local_token_to_seq_parts.append(
                np.repeat(np.arange(num_requests, dtype=np.int32), local_seq_lens)
            )
            num_local_tokens = sum(local_seq_lens)
            # The gather takes per-rank local offsets under DCP.
            starts_flat.extend(local_starts)
        else:
            starts_flat.extend(plan.starts)
        assert num_local_tokens <= row_budget

        layouts.append(
            (
                slice(request_offset, request_offset + num_requests),
                slice(boundary_offset, boundary_offset + num_requests + 1),
                slice(token_offset, token_offset + num_tokens),
                slice(local_token_offset, local_token_offset + num_local_tokens),
            )
        )
        request_offset += num_requests
        boundary_offset += num_requests + 1
        token_offset += num_tokens
        local_token_offset += num_local_tokens

    seq_lens_cpu = torch.tensor(
        seq_lens_flat, dtype=torch.int32, device="cpu", pin_memory=PIN_MEMORY
    )
    starts_and_context_lens = async_tensor_h2d(
        starts_flat + context_lens, device=device, dtype=torch.int32
    )
    starts = starts_and_context_lens[: len(starts_flat)]
    context_lens_gpu = starts_and_context_lens[len(starts_flat) :]
    cu_seq_lens = async_tensor_h2d(cu_seq_lens_flat, device=device, dtype=torch.int32)
    cu_seqlens_q = async_tensor_h2d(cu_seqlens_q_flat, device=device, dtype=torch.int32)
    token_to_seq = async_tensor_h2d(
        np.concatenate(token_to_seq_parts), device=device, dtype=torch.int32
    )
    if use_dcp:
        padded_local_cu_seq_lens = async_tensor_h2d(
            padded_local_cu_seq_lens_flat, device=device, dtype=torch.int32
        )
        padded_local_token_to_seq = async_tensor_h2d(
            np.concatenate(padded_local_token_to_seq_parts),
            device=device,
            dtype=torch.int32,
        )

    chunks: list[MLACommonPrefillMetadata.ContextChunk] = []
    for index, (plan, layout) in enumerate(zip(plans, layouts)):
        request_slice, boundary_slice, token_slice, local_token_slice = layout
        query_lens = [
            query_start_loc[request + 1] - query_start_loc[request]
            for request in range(plan.request_start, plan.request_end)
        ]
        chunk = MLACommonPrefillMetadata.ContextChunk(
            index=index,
            request_slice=slice(plan.request_start, plan.request_end),
            token_slice=slice(
                query_start_loc[plan.request_start], query_start_loc[plan.request_end]
            ),
            continuation_token_end=query_start_loc[plan.request_start + 1],
            is_continuation=plan.is_continuation,
            num_context_tokens=token_slice.stop - token_slice.start,
            query_start_loc=cu_seqlens_q[boundary_slice],
            max_query_len=max(query_lens),
            cu_seq_lens=cu_seq_lens[boundary_slice],
            starts=starts[request_slice],
            max_seq_len=max(plan.seq_lens),
            seq_lens=seq_lens_cpu[request_slice],
            token_to_seq=token_to_seq[token_slice],
            all_rows_active=all(length > 0 for length in query_lens)
            and all(length > 0 for length in plan.seq_lens),
            num_local_context_tokens=local_token_slice.stop - local_token_slice.start,
        )
        if use_dcp:
            assert local_context_lens_allranks is not None
            chunk.padded_local_seq_lens = local_seq_lens_per_chunk[index]
            chunk.local_context_lens_allranks = local_context_lens_allranks[
                plan.request_start : plan.request_end
            ]
            chunk.padded_local_cu_seq_lens = padded_local_cu_seq_lens[boundary_slice]
            chunk.padded_local_token_to_seq = padded_local_token_to_seq[
                local_token_slice
            ]
            chunk.local_starts = local_starts_per_chunk[index]
        chunks.append(chunk)

    return MLACommonPrefillMetadata.ChunkedContextMetadata(
        context_lens=context_lens_gpu,
        workspace=chunked_prefill_workspace,
        chunks=chunks,
        context_lens_list=context_lens,
        empty_token_slices=empty_token_slices,
        dcp_manager=dcp_manager,
    )


class MLACommonMetadataBuilder(AttentionMetadataBuilder[M]):
    """NOTE: Please read the comment at the top of the file before trying to
    understand this class
    """

    kv_cache_spec: AttentionSpec

    # Defines the level of query length support for this backend.
    # - SINGLE_ONLY: Only single-token queries (no spec decode support)
    # - UNIFORM: Supports uniform multi-token queries (spec decode with uniform lengths)
    # - VARLEN: Supports variable-length queries (spec decode with mixed lengths)
    # If set to UNIFORM or VARLEN, this will increase `reorder_batch_threshold` when
    # speculative decoding is enabled.
    query_len_support: ClassVar[QueryLenSupport] = QueryLenSupport.SINGLE_ONLY

    # Whether this builder can flatten a non-causal query block into decode rows.
    supports_non_causal_multi_token_decode: ClassVar[bool] = False

    # Whether can support non-causal multi-token decode with DCP KV cache.
    supports_non_causal_multi_token_dcp: ClassVar[bool] = False

    # The threshold for reordering the batch into decode and prefill requests.
    # If > 1, the batch will be reordered such that requests with
    # query length <= threshold are classified as decode requests.
    # Use `query_len_support` (above) to set this automatically
    # when speculative decoding is enabled.
    reorder_batch_threshold: int = 1

    def _validate_dspark_dcp_support(self, supports_dcp_with_varlen: bool) -> None:
        speculative_config = getattr(self.vllm_config, "speculative_config", None)
        parallel_config = self.vllm_config.parallel_config
        if (
            speculative_config is None
            or getattr(speculative_config, "method", None) != "dspark"
            or parallel_config.decode_context_parallel_size <= 1
            or not self.kv_cache_spec.dcp_sharded
        ):
            return

        if self.non_causal_multi_token_decode:
            supported = self.supports_non_causal_multi_token_dcp
            query_mode = "non-causal draft"
        else:
            supported = supports_dcp_with_varlen
            query_mode = "causal multi-token"

        if not supported:
            raise ValueError(
                f"{type(self).__name__} does not support {query_mode} MLA "
                "attention for DSpark with decode context parallelism. Select "
                "a backend with explicit DSpark DCP support or set "
                "decode_context_parallel_size=1."
            )

    @staticmethod
    def determine_chunked_prefill_workspace_size(vllm_config: VllmConfig) -> int:
        scheduler_config = vllm_config.scheduler_config
        cache_config = vllm_config.cache_config
        model_config = vllm_config.model_config

        chunked_prefill_workspace_size = min(
            # Try for 8 full length request or at least 4 pages per-request
            max(
                8 * model_config.max_model_len,
                4 * scheduler_config.max_num_seqs * cache_config.block_size,
            ),
            # For long-context models try not to over-allocate limiting
            # kv-cache space, limiting it to 64k tokens,
            # which would result in the workspace being:
            #   2*(576)*(64*1024) = 144mb
            # (assuming 576 MLA head dim, and fp16)
            # which would result in up-projected context being
            #   2*(192*128)*(64*1024) = 3gb
            # (assuming 192 QK head dim, 128 heads, and fp16)
            64 * 1024,
        )

        return align_mla_chunked_context_workspace_size(
            vllm_config,
            chunked_prefill_workspace_size,
        )

    @staticmethod
    def determine_prefill_query_data_type(
        vllm_config: VllmConfig,
        model_dtype: torch.dtype,
    ) -> torch.dtype:
        """Determine the query data type for prefill queries.
        Return FP8 dtype if cache is FP8 and prefill query quantization
        is enabled, else model dtype.
        """
        use_fp8 = (
            is_quantized_kv_cache(vllm_config.cache_config.cache_dtype)
            and vllm_config.attention_config.use_prefill_query_quantization
            and backend_supports_prefill_query_quantization()
        )

        if use_fp8:
            fp8_dtype = current_platform.fp8_dtype()
            logger.info_once("FP8 prefill attention enabled: query data type is FP8")
            return fp8_dtype
        elif vllm_config.attention_config.use_prefill_query_quantization:
            logger.info_once(
                "Unable to perform FP8 prefill attention when"
                " use_prefill_query_quantization is enabled. Please"
                " ensure that --kv-cache-dtype is set to fp8 and your prefill"
                " backend is compatible with FP8 attention.",
            )
            return model_dtype
        elif (
            is_quantized_kv_cache(vllm_config.cache_config.cache_dtype)
            and backend_supports_prefill_query_quantization()
        ):
            logger.warning_once(
                "FP8 KV cache is enabled but prefill queries are not "
                "quantized to FP8. For long-context workloads (ISL >= 4K), "
                "enabling FP8 prefill attention can significantly optimize "
                "prefill latency. To enable, add: "
                '--attention-config \'{"use_prefill_query_quantization"'
                ": true}'",
            )

        return model_dtype

    def __init__(
        self,
        kv_cache_spec: AttentionSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
        metadata_cls: type[M] | None = None,
        supports_dcp_with_varlen: bool = False,
    ):
        self.metadata_cls = (
            metadata_cls if metadata_cls is not None else MLACommonMetadata
        )
        self.kv_cache_spec = kv_cache_spec
        self.model_config = vllm_config.model_config
        parallel_config = vllm_config.parallel_config
        self.compilation_config = vllm_config.compilation_config
        self.vllm_config = vllm_config
        self.device = device
        self.use_pcp = parallel_config.prefill_context_parallel_size > 1
        # Per builder: a KV group can mix target and draft layers.
        ctx = self.compilation_config.static_forward_context
        self.non_causal_multi_token_decode = any(
            getattr(ctx[name], "non_causal_multi_token_decode", False)
            for name in layer_names
        )
        self._validate_dspark_dcp_support(supports_dcp_with_varlen)

        # A draft cache group can have a different head count from the target.
        self.num_heads = get_num_attention_heads_from_layers(
            vllm_config, layer_names
        ) or self.model_config.get_num_attention_heads(parallel_config)
        # Hybrid MLA models may use different latent dimensions per KV group.
        layer = self.compilation_config.static_forward_context[layer_names[0]]
        self.mla_dims = MLADims(
            q_lora_rank=layer.q_lora_rank,
            kv_lora_rank=layer.kv_lora_rank,
            qk_nope_head_dim=layer.qk_nope_head_dim,
            qk_rope_head_dim=layer.qk_rope_head_dim,
            v_head_dim=layer.v_head_dim,
        )
        self.aot_schedule = current_platform.is_cuda()

        self.kv_cache_spec = kv_cache_spec
        self.q_data_type = self.determine_prefill_query_data_type(
            vllm_config, self.model_config.dtype
        )
        attention_layer = self.compilation_config.static_forward_context[layer_names[0]]

        try:
            # A replicated cache (e.g. a DCP=1 draft under a DCP target) sees no DCP.
            self.dcp_world_size = (
                get_dcp_group().world_size if kv_cache_spec.dcp_sharded else 1
            )
        except AssertionError:
            # DCP might not be initialized in testing
            self.dcp_world_size = 1
        self.dcp_local_block_size = parallel_config.cp_kv_cache_interleave_size
        self.dcp_virtual_block_size = self.dcp_local_block_size * self.dcp_world_size
        self.cp_kv_cache_interleave_size = parallel_config.cp_kv_cache_interleave_size

        self.page_size = self.kv_cache_spec.block_size

        self.chunked_prefill_workspace_size = (
            self.determine_chunked_prefill_workspace_size(vllm_config)
        )

        use_packed_fp8_cache = vllm_config.cache_config.cache_dtype == "fp8_ds_mla"
        self.dcp_manager: MLADCPManager | None = None
        if self.dcp_world_size > 1:
            # Note(hc): The local kvcache is incomplete when DCP is triggered,
            # an additional kvcache allgather across the DCP group is therefore
            # required, so the workspace has to be enlarged by 1/DCP relative
            # to the original TP allocation.
            assert self.chunked_prefill_workspace_size % self.dcp_world_size == 0
            self.chunked_prefill_workspace = torch.empty(
                (
                    self.chunked_prefill_workspace_size
                    + self.chunked_prefill_workspace_size // self.dcp_world_size,
                    self.mla_dims.kv_lora_rank + self.mla_dims.qk_rope_head_dim,
                ),
                dtype=torch.bfloat16
                if use_packed_fp8_cache
                else self.model_config.dtype,
                device=device,
            )
            self.dcp_manager = getattr(attention_layer, "dcp_manager", None)
            assert isinstance(self.dcp_manager, MLADCPManager)
            self.dcp_manager.init_kv_gather(
                self.chunked_prefill_workspace,
                self.chunked_prefill_workspace_size,
            )
        else:
            self.chunked_prefill_workspace = torch.empty(
                (
                    self.chunked_prefill_workspace_size,
                    self.mla_dims.kv_lora_rank + self.mla_dims.qk_rope_head_dim,
                ),
                dtype=torch.bfloat16 if use_packed_fp8_cache else self.q_data_type,
                device=device,
            )

        # Metadata builders are created per ubatch when DBO is enabled. MLA
        # prefill backends keep the prepared metadata on the backend object, so
        # each builder needs its own backend instance to avoid cross-ubatch races.
        self._prefill_backend = attention_layer.prefill_backend.clone()

        supports_spec_decode = self.query_len_support != QueryLenSupport.SINGLE_ONLY
        self._init_reorder_batch_threshold(
            self.reorder_batch_threshold,
            supports_spec_decode,
            supports_dcp_with_varlen
            or (
                self.non_causal_multi_token_decode
                and self.supports_non_causal_multi_token_dcp
            ),
        )

        if self.query_len_support == QueryLenSupport.SINGLE_ONLY:
            assert self.reorder_batch_threshold == 1, (
                f"reorder_batch_threshold must be 1 when query_len_support is "
                f"SINGLE_ONLY, got {self.reorder_batch_threshold}"
            )

    def _build_decode(
        self,
        block_table_tensor: torch.Tensor,
        seq_lens_device: torch.Tensor,
        max_seq_len: int,
        query_start_loc_cpu: torch.Tensor,
        query_start_loc_device: torch.Tensor,
        num_decode_tokens: int,
        max_query_len: int,
        dcp_tot_seq_lens_device: torch.Tensor | None,
    ) -> MLACommonDecodeMetadata:
        return MLACommonDecodeMetadata(
            block_table=block_table_tensor,
            seq_lens=seq_lens_device,
            dcp_tot_seq_lens=dcp_tot_seq_lens_device,
        )

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> M:
        """This method builds the metadata for full cudagraph capture.
        Currently, only decode is supported for full cudagraphs with MLA.
        """
        m = common_attn_metadata
        assert m.num_reqs <= (m.num_actual_tokens * self.reorder_batch_threshold), (
            "MLA only supports decode-only full CUDAGraph capture. "
            "Make sure all cudagraph capture sizes <= max_num_seq."
        )

        assert m.max_query_len <= self.reorder_batch_threshold  # decode only

        return self.build(0, m)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> M:
        num_reqs = common_attn_metadata.num_reqs
        num_tokens = common_attn_metadata.num_actual_tokens
        max_query_len = common_attn_metadata.max_query_len
        max_seq_len = common_attn_metadata.max_seq_len

        # Note(simon): be careful about the CPU <> GPU memory movement in this
        # function. We should avoid GPU -> CPU sync as much as possible because
        # it blocks on all previous kernels.
        device = self.device
        block_table_tensor = common_attn_metadata.block_table_tensor
        slot_mapping = common_attn_metadata.slot_mapping

        query_start_loc = common_attn_metadata.query_start_loc
        query_start_loc_cpu = common_attn_metadata.query_start_loc_cpu
        seq_lens = common_attn_metadata.seq_lens
        dcp_local_seq_lens = common_attn_metadata.dcp_local_seq_lens

        non_causal_decode = common_attn_metadata.causal is False
        if non_causal_decode:
            if not (
                self.supports_non_causal_multi_token_decode
                and self.non_causal_multi_token_decode
            ):
                raise ValueError(
                    "Non-causal multi-token MLA requires an explicitly supported "
                    "attention group."
                )
            # query_start_loc_cpu is host-side and holds one entry per
            # request, so this check costs more in tensor dispatch than in
            # the work it does. Read it out once and validate on Python ints:
            # the block runs on every build, between decode steps.
            qsl = query_start_loc_cpu.tolist()
            query_lens = [qsl[i + 1] - qsl[i] for i in range(len(qsl) - 1)]
            num_active_reqs = 0
            for qlen in query_lens:
                if qlen > 0:
                    num_active_reqs += 1
            uniform_active_queries = num_active_reqs > 0 and all(
                qlen == query_lens[0] for qlen in query_lens[:num_active_reqs]
            )
            trailing_graph_padding = all(
                qlen == 0 for qlen in query_lens[num_active_reqs:]
            )
            if not (uniform_active_queries and trailing_graph_padding):
                raise ValueError(
                    "Non-causal MLA requires a uniform query block; got query "
                    f"lengths {query_lens}."
                )
            # Use exact GPU sequence lengths instead of the prefill path's CPU
            # context-length upper bounds.
            num_decodes = num_reqs
            num_prefills = 0
            num_decode_tokens = num_tokens
            num_prefill_tokens = 0
        else:
            num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens = (
                split_decodes_and_prefills(
                    common_attn_metadata,
                    decode_threshold=self.reorder_batch_threshold,
                    require_uniform=(self.query_len_support != QueryLenSupport.VARLEN),
                    treat_short_extends_as_decodes=not self.use_pcp,
                )
            )

        assert num_decodes + num_prefills == num_reqs
        assert num_decode_tokens + num_prefill_tokens == num_tokens

        prefill_metadata = None
        if num_prefills > 0:
            reqs_start = num_decodes  # prefill_start

            # Upper bound is exact for prefill rows (no D2H sync).
            seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
            assert seq_lens_cpu is not None
            prefill_query_lens_cpu = (
                query_start_loc_cpu[reqs_start + 1 : num_reqs + 1]
                - query_start_loc_cpu[reqs_start:num_reqs]
            )
            context_lens_cpu = torch.empty(
                num_prefills, dtype=seq_lens_cpu.dtype, pin_memory=PIN_MEMORY
            )
            torch.subtract(
                seq_lens_cpu[reqs_start:num_reqs],
                prefill_query_lens_cpu,
                out=context_lens_cpu,
            )
            prefill_query_start_loc = (
                query_start_loc[reqs_start:] - query_start_loc[reqs_start]
            )
            prefill_query_start_loc_cpu = (
                query_start_loc_cpu[reqs_start:] - query_start_loc_cpu[reqs_start]
            )

            align_indptr = False
            if (
                self._prefill_backend.get_name() == "TRTLLM_RAGGED"
                and self.vllm_config.attention_config.trtllm_ragged_backend
                == "cute-dsl"
            ):
                align_indptr = True

            chunked_context_metadata = build_mla_chunked_context_metadata(
                context_lens_cpu=context_lens_cpu,
                prefill_query_start_loc_cpu=prefill_query_start_loc_cpu,
                chunked_prefill_workspace=self.chunked_prefill_workspace,
                chunked_prefill_workspace_size=self.chunked_prefill_workspace_size,
                block_size=self.page_size,
                align_chunk_to_block=True,
                device=device,
                dcp_world_size=self.dcp_world_size,
                dcp_local_block_size=self.dcp_local_block_size,
                dcp_virtual_block_size=self.dcp_virtual_block_size,
                dcp_manager=self.dcp_manager,
                align_indptr=align_indptr,
            )

            prefill_metadata = MLACommonPrefillMetadata(
                block_table=block_table_tensor[reqs_start:, ...],
                query_start_loc=prefill_query_start_loc,
                max_query_len=max_query_len,
                chunked_context=chunked_context_metadata,
                output_dtype=self.model_config.dtype,
                q_data_type=self.q_data_type,
                prefill_backend=self._prefill_backend,
                query_lens_cpu=prefill_query_lens_cpu,
            )

            self._prefill_backend.prepare_metadata(prefill_metadata)

        decode_metadata = None
        if num_decodes > 0:
            dcp_tot_seq_lens_device = None
            if self.dcp_world_size > 1:
                dcp_tot_seq_lens_device = seq_lens[:num_decodes]
                seq_lens = dcp_local_seq_lens

                # After DCP distribution, the maximum number of tokens for any rank is
                # ceil(L / (N * I)) * I, where L is max_seq_len, N is dcp_world_size,
                # and I is cp_kv_cache_interleave_size.
                # This eliminates GPU->CPU sync while minimizing workspace
                # over-allocation.
                num_partitions = self.dcp_world_size * self.cp_kv_cache_interleave_size
                max_seq_len = (
                    (max_seq_len + num_partitions - 1) // num_partitions
                ) * self.cp_kv_cache_interleave_size

            decode_metadata = self._build_decode(
                block_table_tensor=block_table_tensor[:num_decodes, ...],
                seq_lens_device=seq_lens[:num_decodes],
                max_seq_len=max_seq_len,
                query_start_loc_cpu=query_start_loc_cpu[: num_decodes + 1],
                query_start_loc_device=query_start_loc[: num_decodes + 1],
                num_decode_tokens=num_decode_tokens,
                max_query_len=min(
                    common_attn_metadata.max_query_len, self.reorder_batch_threshold
                ),
                dcp_tot_seq_lens_device=dcp_tot_seq_lens_device,
            )

        attn_metadata = self.metadata_cls(
            num_reqs=common_attn_metadata.num_reqs,
            max_query_len=common_attn_metadata.max_query_len,
            max_seq_len=max_seq_len,
            num_actual_tokens=num_tokens,
            query_start_loc=query_start_loc,
            slot_mapping=slot_mapping,
            head_dim=self.model_config.get_head_size(),
            # MLACommonMetadata Chunk prefill specific
            num_decodes=num_decodes,
            num_decode_tokens=num_decode_tokens,
            num_prefills=num_prefills,
            causal=not non_causal_decode,
            prefill=prefill_metadata,
            decode=decode_metadata,
        )

        return attn_metadata  # type: ignore[return-value]


def reorg_kvcache(
    allgatered_kv_c_normed: torch.Tensor,
    allgatered_k_pe: torch.Tensor,
    padded_local_chunk_seq_lens_lst: list[int],
    local_context_lens_allranks: list[list[int]],
    local_starts: list[int],
    sum_seq_len: int,
    max_seq_len: int,
    toks: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reorg and unpad kvcache after cp local gather to tp layout for attn kernel.
    e.g.
    allgatered_kv_c_normed = [T0_0, T0_1, T0_2, T0_3, T1_0, T1_1, ...,
                              T0_4, T0_5, pad, pad, T1_2, pad, ...]
    -> reorganized_kv_c_normed = [T0_0, T0_1, T0_2, T0_3, T0_4, T0_5,
                                  T1_0, T1_1, T1_2, ...]

    Args:
        allgatered_kv_c_normed: all-gathered, padded latent KV cache.
        allgatered_k_pe: all-gathered, padded RoPE key cache.
        padded_local_chunk_seq_lens_lst: local chunk context lengths
            under current CP rank.
        local_context_lens_allranks: local context lengths on each CP rank.
        local_starts: per-request local offset into the context this chunk
            starts at.
        sum_seq_len: the sum of cp_chunk_seq_lens_lst.
        max_seq_len: the max value of cp_chunk_seq_lens_lst.
        toks: the number of tokens for local gather cache.

    """
    kv_c_segments = []
    k_pe_segments = []
    src_token_idx = 0
    max_seq_len_check = 0
    for padded_local_chunk_seq_len, local_context_lens, local_start in zip(
        padded_local_chunk_seq_lens_lst, local_context_lens_allranks, local_starts
    ):
        cur_seq_len = 0
        for rank, local_context_len in enumerate(local_context_lens):
            # Note(qcs): We split the context into multiple chunks,
            # depending on the size of the workspace.
            # local_context in dcp0:   |-----------------|
            # local_context in dcp1:   |--------------|
            # n*padded_local_chunk:    |-----|-----|-----|
            # local_chunk_len in dcp1: |-----|-----|--|
            # so we need update the last chunk length in dcp1.
            local_chunk_len = min(
                max(0, local_context_len - local_start),
                padded_local_chunk_seq_len,
            )
            if local_chunk_len != 0:
                kv_c_segment = allgatered_kv_c_normed[
                    rank * toks + src_token_idx : rank * toks
                    + src_token_idx
                    + local_chunk_len
                ]
                k_pe_segment = allgatered_k_pe[
                    rank * toks + src_token_idx : rank * toks
                    + src_token_idx
                    + local_chunk_len
                ]
                kv_c_segments.append(kv_c_segment)
                k_pe_segments.append(k_pe_segment)
                cur_seq_len += local_chunk_len
        max_seq_len_check = max(max_seq_len_check, cur_seq_len)
        src_token_idx += padded_local_chunk_seq_len
    reorganized_kv_c_normed = torch.cat(kv_c_segments, dim=0)
    reorganized_k_pe = torch.cat(k_pe_segments, dim=0)
    assert reorganized_kv_c_normed.shape[0] == sum_seq_len
    assert reorganized_k_pe.shape[0] == sum_seq_len
    assert max_seq_len_check == max_seq_len
    return reorganized_kv_c_normed, reorganized_k_pe


def neutralize_empty_context_partials(
    chunked_context: "MLACommonPrefillMetadata.ChunkedContextMetadata",
    output: torch.Tensor,
    output_lse: torch.Tensor,
) -> None:
    """Neutralize the partial of every prefill that no chunk covers.

    A prefill without context is never gathered, so nothing would write its rows;
    a zero output with an `-inf` lse carries no weight into the final merge
    against the suffix partial.
    """
    for token_slice in chunked_context.empty_token_slices:
        output[token_slice].zero_()
        output_lse[:, token_slice].fill_(float("-inf"))


def init_mla_context_partial(
    chunked_context: "MLACommonPrefillMetadata.ChunkedContextMetadata",
    attn_output: torch.Tensor,
    attn_softmax_lse: torch.Tensor,
    num_tokens: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate the running context partial over all prefill tokens.

    Laid out like the chunk partials so the final whole-batch merge against the
    suffix partial sees matching head strides. Callers whose backend honors an
    `out` tensor already know that layout and can allocate directly, pairing it
    with `neutralize_empty_context_partials`.
    """
    output = torch.empty(
        (num_tokens, *attn_output.shape[1:]),
        dtype=attn_output.dtype,
        device=attn_output.device,
    )
    output_lse = torch.empty(
        (attn_softmax_lse.shape[0], num_tokens),
        dtype=attn_softmax_lse.dtype,
        device=attn_softmax_lse.device,
    )
    neutralize_empty_context_partials(chunked_context, output, output_lse)
    return output, output_lse


def accumulate_mla_context_chunk(
    chunk: "MLACommonPrefillMetadata.ContextChunk",
    attn_output: torch.Tensor,
    attn_softmax_lse: torch.Tensor,
    output: torch.Tensor,
    output_lse: torch.Tensor,
    output_written: bool = False,
) -> None:
    """Fold one chunk's partial into the running context partial.

    Only the first request may be a continuation; its tokens are merged and the
    remaining token range is initialized.

    Args:
        chunk: The context chunk being folded in.
        attn_output: The chunk's attention output.
        attn_softmax_lse: The chunk's log-sum-exp values.
        output: Running context partial, updated in place.
        output_lse: Running log-sum-exp, updated in place.
        output_written: The chunk's attention output already landed in
            `output[chunk.token_slice]` because the backend was handed it as
            `out`, leaving only the lse to fold. Invalid for a continuation
            chunk, whose leading tokens must be merged rather than overwritten.

    """
    token_start = chunk.token_slice.start
    token_end = chunk.token_slice.stop
    init_start = token_start
    if chunk.is_continuation:
        assert not output_written, (
            "a continuation chunk must not write over the partial it merges with"
        )
        init_start = chunk.continuation_token_end
        num_merged = init_start - token_start
        merge_attn_states(
            output=output[token_start:init_start],
            output_lse=output_lse[:, token_start:init_start],
            prefix_output=output[token_start:init_start],
            # merge_attn_states may overwrite a head's lse before all of that
            # head's threads have read it, so the lse cannot merge in place.
            prefix_lse=output_lse[:, token_start:init_start].clone(),
            suffix_output=attn_output[:num_merged],
            suffix_lse=attn_softmax_lse[:, :num_merged],
        )
    if init_start < token_end:
        written = init_start - token_start
        if not output_written:
            output[init_start:token_end].copy_(attn_output[written:])
        output_lse[:, init_start:token_end].copy_(attn_softmax_lse[:, written:])


class MLACommonBaseImpl(MLAAttentionImpl[A], Generic[A]):
    """Shared MLA base providing dense-MHA prefill (via the selected
    MLAPrefillBackend) for both dense and sparse impls; subclasses add decode
    (`forward_mqa`).
    """

    _use_flashinfer_concat_mla_k: bool

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        scale: float,
        num_kv_heads: int,
        kv_cache_dtype: str,
        kv_lora_rank: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        qk_head_dim: int,
        v_head_dim: int,
        kv_b_proj: ColumnParallelLinear,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.scale = float(scale)
        self.num_kv_heads = num_kv_heads
        self.kv_cache_dtype = kv_cache_dtype
        self.kv_lora_rank = kv_lora_rank
        self.qk_nope_head_dim = qk_nope_head_dim
        self.qk_rope_head_dim = qk_rope_head_dim
        self.qk_head_dim = qk_head_dim
        self.v_head_dim = v_head_dim
        self.kv_b_proj = kv_b_proj

    def _concat_k_nope_k_pe(
        self, k_nope: torch.Tensor, k_pe: torch.Tensor
    ) -> torch.Tensor:
        """Efficiently concatenate k_nope and k_pe tensors along the last dimension.

        This function avoids the performance penalty of torch.cat with expanded
        non-contiguous tensors by pre-allocating the output and using direct copies.

        Args:
            k_nope: Tensor of shape [..., nope_dim]
            k_pe: Tensor to broadcast and concatenate, typically shape [..., 1, pe_dim]
                or [..., pe_dim]

        Returns:
            Tensor of shape [..., nope_dim + pe_dim]

        """
        if k_pe.shape[-1] == 0:
            # NoPE MLA: nothing to append, so no copy either.
            return k_nope

        k = torch.empty(
            (*k_nope.shape[:-1], k_nope.shape[-1] + k_pe.shape[-1]),
            dtype=k_nope.dtype,
            device=k_nope.device,
        )

        if self._use_flashinfer_concat_mla_k:
            torch.ops.vllm.flashinfer_concat_mla_k(k, k_nope, k_pe)
        else:
            # Fallback: Direct copies with efficient broadcasting
            k[..., : k_nope.shape[-1]] = k_nope
            k[..., k_nope.shape[-1] :] = k_pe
        return k

    def _compute_prefill_context(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: MLACommonMetadata,
        k_scale: torch.Tensor,
    ):
        assert attn_metadata.prefill is not None
        prefill_metadata = attn_metadata.prefill
        assert prefill_metadata.prefill_backend is not None
        chunked_context = prefill_metadata.chunked_context
        assert chunked_context is not None

        use_fp8_prefill = prefill_metadata.q_data_type == current_platform.fp8_dtype()
        kv_b_proj_input_dtype = _get_kv_b_proj_input_dtype(
            self.kv_b_proj, use_fp8_prefill
        )
        workspace = chunked_context.workspace

        if use_fp8_prefill:
            q = q.to(prefill_metadata.q_data_type)

        output = None
        output_lse = None
        for chunk in chunked_context.chunks:
            toks = chunk.num_context_tokens
            chunk_block_table = prefill_metadata.block_table[chunk.request_slice]
            if self.kv_cache_dtype == "fp8_ds_mla":
                ops.cp_gather_and_upconvert_fp8_kv_cache(
                    src_cache=kv_c_and_k_pe_cache,
                    dst=workspace[:toks],
                    block_table=chunk_block_table,
                    workspace_starts=chunk.cu_seq_lens,
                    batch_size=chunk.num_requests,
                    seq_starts=chunk.starts,
                )
            elif self.kv_cache_dtype == "nvfp4_ds_mla":
                ops.cp_gather_and_upconvert_nvfp4_kv_cache(
                    src_cache=kv_c_and_k_pe_cache,
                    dst=workspace[:toks],
                    block_table=chunk_block_table,
                    workspace_starts=chunk.cu_seq_lens,
                    batch_size=chunk.num_requests,
                    seq_starts=chunk.starts,
                )
            elif current_platform.is_cpu():
                assert not is_quantized_kv_cache(self.kv_cache_dtype), (
                    "CPU MLA context gather fallback only supports "
                    f"non-quantized KV cache, got {self.kv_cache_dtype}"
                )
                cpu_ops.gather_mla_context_cache_cpu(
                    src_cache=kv_c_and_k_pe_cache,
                    dst=workspace[:toks],
                    block_table=chunk_block_table,
                    starts=chunk.starts,
                    cu_seq_lens=chunk.cu_seq_lens,
                )
            elif not use_fp8_prefill:
                ops.gather_and_maybe_dequant_cache(
                    src_cache=kv_c_and_k_pe_cache,
                    dst=workspace,
                    block_table=chunk_block_table,
                    cu_seq_lens=chunk.cu_seq_lens,
                    token_to_seq=chunk.token_to_seq,
                    num_tokens=toks,
                    kv_cache_dtype=self.kv_cache_dtype,
                    scale=k_scale,
                    seq_starts=chunk.starts,
                )
            else:
                # FP8 path: gather cache without dequantization
                ops.cp_gather_cache(
                    src_cache=kv_c_and_k_pe_cache,
                    dst=workspace[:toks],
                    block_table=chunk_block_table,
                    cu_seq_lens=chunk.cu_seq_lens,
                    batch_size=chunk.num_requests,
                    seq_starts=chunk.starts,
                )

            # Extract kv_c_normed from workspace
            kv_c_normed = workspace[:toks][..., : self.kv_lora_rank]
            if kv_b_proj_input_dtype is not None:
                kv_c_normed = kv_c_normed.to(kv_b_proj_input_dtype)

            k_pe = workspace[:toks][..., self.kv_lora_rank :].unsqueeze(1)
            kv_nope = self.kv_b_proj(kv_c_normed)[0].view(
                -1, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
            )

            # To Do: Use epilogue of kv_b_proj to generate fp8 kv_nope.
            if use_fp8_prefill:
                kv_nope = kv_nope.to(prefill_metadata.q_data_type)
                k_pe = k_pe.to(prefill_metadata.q_data_type)
            k_nope, v = kv_nope.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)

            k = self._concat_k_nope_k_pe(k_nope, k_pe)

            attn_output, attn_softmax_lse = (
                prefill_metadata.prefill_backend.run_prefill_context_chunk(
                    chunk=chunk,
                    q=q[chunk.token_slice],
                    k=k,
                    v=v,
                )
            )

            if output is None:
                if (
                    len(chunked_context.chunks) == 1
                    and not chunked_context.empty_token_slices
                ):
                    return attn_output, attn_softmax_lse
                output, output_lse = init_mla_context_partial(
                    chunked_context,
                    attn_output,
                    attn_softmax_lse,
                    num_tokens=q.shape[0],
                )
            accumulate_mla_context_chunk(
                chunk, attn_output, attn_softmax_lse, output, output_lse
            )

        return output, output_lse

    def _context_parallel_compute_prefill_context(
        self,
        q: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: MLACommonMetadata,
        k_scale: torch.Tensor,
        dcp_world_size: int,
        fused_mla_kv_concat_fn: Callable[
            [torch.Tensor, torch.Tensor, bool], tuple[torch.Tensor, torch.Tensor]
        ]
        | None = None,
    ):
        # fused_mla_kv_concat_fn(kv_nope, k_pe, use_fp8_prefill) -> (k, v) replaces
        # the per-chunk cast + split + concat below with one fused kernel.
        assert attn_metadata.prefill is not None
        prefill_metadata = attn_metadata.prefill
        assert prefill_metadata.prefill_backend is not None
        chunked_context = prefill_metadata.chunked_context
        assert chunked_context is not None

        use_fp8_prefill = prefill_metadata.q_data_type == current_platform.fp8_dtype()
        kv_b_proj_input_dtype = _get_kv_b_proj_input_dtype(
            self.kv_b_proj, use_fp8_prefill
        )
        output = None
        output_lse = None
        workspace = chunked_context.workspace

        for chunk in chunked_context.chunks:
            assert chunk.padded_local_seq_lens is not None
            assert chunk.local_context_lens_allranks is not None
            assert chunk.padded_local_cu_seq_lens is not None
            assert chunk.padded_local_token_to_seq is not None
            assert chunk.local_starts is not None

            toks = chunk.num_local_context_tokens
            padded_local_cu_seq_lens = chunk.padded_local_cu_seq_lens
            block_table = prefill_metadata.block_table[chunk.request_slice]
            if self.kv_cache_dtype == "fp8_ds_mla":
                ops.cp_gather_and_upconvert_fp8_kv_cache(
                    src_cache=kv_c_and_k_pe_cache,
                    dst=workspace[:toks],
                    block_table=block_table,
                    workspace_starts=padded_local_cu_seq_lens,
                    batch_size=chunk.num_requests,
                    seq_starts=chunk.starts,
                )
            elif self.kv_cache_dtype == "nvfp4_ds_mla":
                ops.cp_gather_and_upconvert_nvfp4_kv_cache(
                    src_cache=kv_c_and_k_pe_cache,
                    dst=workspace[:toks],
                    block_table=block_table,
                    workspace_starts=padded_local_cu_seq_lens,
                    batch_size=chunk.num_requests,
                    seq_starts=chunk.starts,
                )
            elif is_quantized_kv_cache(self.kv_cache_dtype):
                assert k_scale is not None
                ops.gather_and_maybe_dequant_cache(
                    src_cache=kv_c_and_k_pe_cache,
                    dst=workspace,
                    block_table=block_table,
                    cu_seq_lens=padded_local_cu_seq_lens,
                    token_to_seq=chunk.padded_local_token_to_seq,
                    num_tokens=toks,
                    kv_cache_dtype=self.kv_cache_dtype,
                    scale=k_scale,
                    seq_starts=chunk.starts,
                )
            else:
                ops.cp_gather_cache(
                    src_cache=kv_c_and_k_pe_cache,
                    dst=workspace[:toks],
                    block_table=block_table,
                    cu_seq_lens=padded_local_cu_seq_lens,
                    batch_size=chunk.num_requests,
                    seq_starts=chunk.starts,
                )
            # workspace
            # |------- N tokens --------|--------- N*dcp_size tokens ----------|
            # |<- use for local_gather ->|<--------- use for allgather -------->|
            allgather_offset = workspace.shape[0] // (dcp_world_size + 1)
            assert allgather_offset * (dcp_world_size + 1) == workspace.shape[0]
            assert toks <= allgather_offset
            local_gathered_kvcache = workspace[:toks]
            cur_allgather_workspace = workspace[
                allgather_offset : allgather_offset * (1 + dcp_world_size)
            ]
            assert toks * dcp_world_size <= cur_allgather_workspace.shape[0]
            cur_allgather_kvcache = cur_allgather_workspace[: toks * dcp_world_size]
            dcp_manager = cast(MLADCPManager, chunked_context.dcp_manager)
            dcp_manager.kv_gather(cur_allgather_kvcache, local_gathered_kvcache)
            assert (
                cur_allgather_kvcache.shape[-1]
                == self.kv_lora_rank + self.qk_rope_head_dim
            )
            allgatered_kv_c_normed, allgatered_k_pe = cur_allgather_kvcache.unsqueeze(
                1
            ).split([self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)

            kv_c_normed, k_pe = reorg_kvcache(
                allgatered_kv_c_normed,
                allgatered_k_pe,
                padded_local_chunk_seq_lens_lst=chunk.padded_local_seq_lens,
                local_context_lens_allranks=chunk.local_context_lens_allranks,
                local_starts=chunk.local_starts,
                sum_seq_len=chunk.num_context_tokens,
                max_seq_len=chunk.max_seq_len,
                toks=toks,
            )
            if kv_b_proj_input_dtype is not None:
                kv_c_normed = kv_c_normed.to(kv_b_proj_input_dtype)

            kv_nope = self.kv_b_proj(kv_c_normed)[0].view(
                -1, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
            )
            if fused_mla_kv_concat_fn is not None:
                k, v = fused_mla_kv_concat_fn(kv_nope, k_pe, use_fp8_prefill)
            else:
                if use_fp8_prefill:
                    kv_nope = kv_nope.to(prefill_metadata.q_data_type)
                    k_pe = k_pe.to(prefill_metadata.q_data_type)
                k_nope, v = kv_nope.split(
                    [self.qk_nope_head_dim, self.v_head_dim], dim=-1
                )
                k = self._concat_k_nope_k_pe(k_nope, k_pe)

            attn_output, attn_softmax_lse = (
                prefill_metadata.prefill_backend.run_prefill_context_chunk(
                    chunk=chunk,
                    q=q[chunk.token_slice],
                    k=k,
                    v=v,
                )
            )

            if output is None:
                if (
                    len(chunked_context.chunks) == 1
                    and not chunked_context.empty_token_slices
                ):
                    return attn_output, attn_softmax_lse
                output, output_lse = init_mla_context_partial(
                    chunked_context,
                    attn_output,
                    attn_softmax_lse,
                    num_tokens=q.shape[0],
                )
            accumulate_mla_context_chunk(
                chunk, attn_output, attn_softmax_lse, output, output_lse
            )

        return output, output_lse

    def forward_mha(  # type: ignore[override]
        self,
        q: torch.Tensor,
        kv_c_normed: torch.Tensor,
        k_pe: torch.Tensor,
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: MLACommonMetadata,
        k_scale: torch.Tensor,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
    ) -> None:
        assert attn_metadata.prefill is not None
        prefill_metadata = attn_metadata.prefill
        assert prefill_metadata.prefill_backend is not None
        use_fp8_prefill = prefill_metadata.q_data_type == current_platform.fp8_dtype()

        # Convert q to FP8 if FP8 prefill attention is enabled
        if use_fp8_prefill:
            q = q.to(prefill_metadata.q_data_type)

        has_context = prefill_metadata.chunked_context is not None
        assert output_scale is None or not has_context, (
            "Fused FP8 output is only wired for the non-chunked-context path"
        )

        kv_nope = self.kv_b_proj(kv_c_normed)[0].view(
            -1, self.num_heads, self.qk_nope_head_dim + self.v_head_dim
        )
        k_nope, v = kv_nope.split([self.qk_nope_head_dim, self.v_head_dim], dim=-1)
        k = self._concat_k_nope_k_pe(k_nope, k_pe)

        if use_fp8_prefill:
            k = k.to(prefill_metadata.q_data_type)
            v = v.to(prefill_metadata.q_data_type)

        output_prefill = prefill_metadata.prefill_backend.run_prefill_new_tokens(
            q=q,
            k=k,
            v=v,
            return_softmax_lse=has_context,
            out=(
                output.view(-1, self.num_heads, self.v_head_dim)
                if output_scale is not None
                else None
            ),
            output_scale=output_scale,
        )

        if has_context:
            assert prefill_metadata.chunked_context is not None
            suffix_output, suffix_lse = output_prefill
            if self.dcp_world_size > 1:
                context_output, context_lse = (
                    self._context_parallel_compute_prefill_context(
                        q,
                        kv_c_and_k_pe_cache,
                        attn_metadata,
                        k_scale=k_scale,
                        dcp_world_size=self.dcp_world_size,
                    )
                )
            else:
                context_output, context_lse = self._compute_prefill_context(
                    q, kv_c_and_k_pe_cache, attn_metadata, k_scale
                )

            context_output = context_output[..., : self.v_head_dim]
            suffix_output = suffix_output[..., : self.v_head_dim]

            output = output.view(-1, self.num_heads, self.v_head_dim)
            merge_attn_states(
                output=output,
                prefix_output=context_output,
                prefix_lse=context_lse,
                suffix_output=suffix_output,
                suffix_lse=suffix_lse,
            )
        elif output_scale is None:
            # With output_scale set, backend already wrote into `output` in place.
            assert isinstance(output_prefill, torch.Tensor)
            output_prefill = output_prefill[..., : self.v_head_dim]
            output_prefill = output_prefill.flatten(start_dim=-2)
            output.copy_(output_prefill)


class MLACommonImpl(MLACommonBaseImpl[M], Generic[M]):
    """NOTE: Please read the comment at the top of the file before trying to
    understand this class
    """

    def fused_output_quant_supported(self, quant_key):
        return quant_key in (
            kFp8StaticTensorSym,
            kNvfp4Dynamic,
            kFp8Dynamic128Sym,
            kFp8Dynamic64Sym,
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
        q_lora_rank: int | None,
        kv_lora_rank: int,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
        qk_head_dim: int,
        v_head_dim: int,
        kv_b_proj: ColumnParallelLinear,
        # DSV3.2 MLA Specific Arguments
        indexer: object | None = None,
        q_pad_num_heads: int | None = None,
    ) -> None:
        if kv_sharing_target_layer_name is not None:
            raise NotImplementedError(
                "KV sharing is only supported by sparse MLA backends"
            )

        super().__init__(
            num_heads,
            head_size,
            scale,
            num_kv_heads,
            kv_cache_dtype,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            qk_head_dim,
            v_head_dim,
            kv_b_proj,
        )
        self.q_lora_rank = q_lora_rank
        self.indexer = indexer
        self.q_pad_num_heads = q_pad_num_heads
        self.supports_quant_query_input = True
        self.is_aiter_triton_fp8_bmm_enabled = rocm_aiter_ops.is_fp8bmm_enabled()

        # Use flashinfer's optimized concat_mla_k kernel when available.
        # The kernel is optimized for DeepSeek V3 dimensions:
        # num_heads=128, nope_dim=128, rope_dim=64
        self._use_flashinfer_concat_mla_k = (
            has_flashinfer()
            and (self.num_heads == 128)
            and (self.qk_nope_head_dim == 128)
            and (self.qk_rope_head_dim == 64)
        )

        parallel_config = get_current_vllm_config().parallel_config
        # Avoid requiring an initialized DCP group in tests.
        self.dcp_world_size: int = parallel_config.decode_context_parallel_size

    @abstractmethod
    def forward_mqa(
        self,
        q: torch.Tensor | tuple[torch.Tensor, torch.Tensor],
        kv_c_and_k_pe_cache: torch.Tensor,
        attn_metadata: M,
        layer: AttentionLayer,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        raise NotImplementedError
