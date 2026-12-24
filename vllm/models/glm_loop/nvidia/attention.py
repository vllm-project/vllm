# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Later-cycle GLM-5.4 attention.

A later-cycle slot attends two KV banks within one softmax: the paired
cycle-0 slot's KV at the cycle-0 Top-K, and its own KV over the causal window
`[pos - loop_swa_window + 1, pos]`. Each bank is one
`FlashMLASparseImpl.forward_sparse_bank` call; the latent outputs are
LSE-merged before `W_UV`. Tokens present in both banks are counted in both
as required by the trained architecture. Decode-only batches on the
`fp8_ds_mla` cache instead attend both banks in one `sparse_decode` call.
"""

import functools
import inspect
from collections.abc import Callable
from copy import copy
from dataclasses import replace
from typing import Any, ClassVar, cast

import torch

import vllm.envs as envs
from vllm import _custom_ops as ops
from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import CUDAGraphMode, VllmConfig, get_current_vllm_config
from vllm.distributed.parallel_state import get_pcp_group, get_tp_group
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.kernels.linear.mxfp8.flashinfer import (
    FlashInferCutedslMxfp8LinearKernel,
    FlashInferCutlassMxfp8LinearKernel,
)
from vllm.model_executor.kernels.linear.scaled_mm.deep_gemm import (
    DeepGemmFp8BlockScaledMMKernel,
)
from vllm.model_executor.layers.attention.attention import get_attention_context
from vllm.model_executor.layers.attention.sparse_mla_attention import (
    SparseMLACommonImpl,
    SparseMLACommonMetadata,
)
from vllm.model_executor.layers.fusion.quant_activation import (
    QuantizedActivation,
    get_input_quant_key,
)
from vllm.model_executor.layers.indexer_topk import set_cooperative_override
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.quantization.fp8 import Fp8LinearMethod
from vllm.model_executor.layers.quantization.utils.mxfp8_utils import (
    mxfp8_e4m3_quantize,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.model_executor.layers.rotary_embedding.mrope import build_glm_mrope_axis_map
from vllm.model_executor.layers.sparse_attn_indexer import (
    init_indexer_wk_weights_proj,
    sparse_attn_indexer,
)
from vllm.models.deepseek_v32.attention import DeepseekV32Attention, DeepseekV32Indexer
from vllm.models.deepseek_v32.common.kernels import fused_q
from vllm.models.deepseek_v32.nvidia.ops.fused_q_cutedsl import (
    is_fused_q_cutedsl_supported,
)
from vllm.models.glm_loop.common.ops.kernels import (
    _pcp_comm_stream,
    _side_stream,
    fused_q_into,
    merge_banks,
    norm_rope_quant,
    pack_union,
)
from vllm.platforms import current_platform
from vllm.triton_utils import triton
from vllm.utils.deep_gemm import mqa_logits_use_mx_scales
from vllm.utils.math_utils import round_up
from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
    FlashInferMLASparseImpl,
)
from vllm.v1.attention.backends.mla.flashmla_sparse import (
    MIN_HEADS_FOR_BF16_PREFILL,
    QUANTIZED_DS_MLA_CACHE_FORMATS,
    FlashMLASparseImpl,
    FlashMLASparseMetadata,
    SparseMLABank,
)
from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup
from vllm.v1.attention.backends.mla.indexer import DeepseekV32IndexerMetadata
from vllm.v1.attention.backends.mla.sparse_utils import (
    flat_kv_row_view,
    triton_convert_req_index_to_global_index,
)
from vllm.v1.attention.ops.flashmla import (
    flash_mla_sparse_fwd,
    flashmla_supports_fp32_kv_scales,
)
from vllm.v1.attention.ops.merge_attn_states import merge_attn_states
from vllm.v1.attention.ops.pcp import (
    finalize_mla_pcp_decode,
    maybe_gather_indexer_k,
    maybe_gather_mla_latent_cache_inputs,
)
from vllm.v1.kv_cache_interface import KVCacheLayerConfig
from vllm.v1.worker.gpu.generic_kvp import get_generic_kvp
from vllm.v1.worker.workspace import current_workspace_manager

from .ops import gemv, head_mma, ll_mxfp8, uv_quant
from .ops.indexer_topk import decode_topk
from .ops.sparse_decode import BLOCK as DECODE_BLOCK
from .ops.sparse_decode import HEADS as DECODE_HEADS
from .ops.sparse_decode import sparse_decode
from .specialized_decode import sparse_mla, uk_mqa
from .specialized_decode.config import decode_opt

logger = init_logger(__name__)


@functools.cache
def _bf16_decode_topk_override():
    """FP32 rows on `decode_topk`; BF16 rows (the paged MQA logits) of up to
    8 rows on `decode_topk_dispatch`, which picks per row on the device
    between the BF16 top-k and cooperative_topk's body; either falls back to
    `cooperative_topk`."""
    from .ops import decode_topk_bf16

    decode_topk_bf16.precompile()
    logger.info("GLM Loop indexer: BF16 decode top-k dispatch (glm_loop_decode_topk)")

    def override(logits, row_ends, out, k) -> bool:
        if logits.dtype == torch.bfloat16:
            return decode_topk_bf16.decode_topk_dispatch(logits, row_ends, out, k)
        return decode_topk(logits, row_ends, out, k)

    return override


def _decode_topk_override(vllm_config: VllmConfig):
    """The indexer's decode top-k tried in place of `cooperative_topk`."""
    if decode_opt(vllm_config, "glm_loop_decode_topk"):
        return _bf16_decode_topk_override()
    return decode_topk


# Rows `_indexer_chain_forward` covers (past `sparse_mla.DISPATCH_SPARSE_ROWS` the
# stock attention kernel, `forward_mqa` or `_sparse_decode`).
_CHAIN_MAX_ROWS = 128

_SparseBank = tuple[torch.Tensor, torch.Tensor, FlashMLASparseMetadata, bool, str]

# At two splits the fused decode kernel uses the most shared memory per key.
_MAX_CONTINUOUS_BANK_KEYS = 2560


def _prequantized_kernel(layer: torch.nn.Module) -> Any:
    """The layer's DeepGEMM kernel if it takes packed-UE8M0 FP8 input as is."""
    kernel = getattr(getattr(layer, "quant_method", None), "fp8_linear", None)
    if (
        current_platform.is_device_capability_family(100)
        and isinstance(kernel, DeepGemmFp8BlockScaledMMKernel)
        and kernel.is_deep_gemm_supported
        and kernel.use_deep_gemm_e8m0
        and kernel.apply_input_quant
        and getattr(layer, "bias", None) is None
    ):
        return kernel
    return None


_MXFP8_INPUT_KERNELS = (
    FlashInferCutedslMxfp8LinearKernel,
    FlashInferCutlassMxfp8LinearKernel,
)


def _mxfp8_input_kernel(layer: torch.nn.Module) -> Any:
    """The FlashInfer kernel if the layer accepts its swizzled MXFP8 input."""
    kernel = getattr(getattr(layer, "quant_method", None), "kernel", None)
    if (
        isinstance(kernel, _MXFP8_INPUT_KERNELS)
        and get_input_quant_key(layer) == kMxfp8Dynamic
        and getattr(layer, "bias", None) is None
    ):
        return kernel
    return None


def _sparse_decode_applies(
    impl: FlashMLASparseImpl, md: FlashMLASparseMetadata
) -> bool:
    return md.num_decode_tokens == md.num_actual_tokens and _sparse_decode_supported(
        impl
    )


def _sparse_decode_supported(impl: FlashMLASparseImpl) -> bool:
    """Fewer heads than one kernel tile (TP8) are zero-padded to it."""
    return (
        (impl.num_heads % DECODE_HEADS == 0 or impl.num_heads < DECODE_HEADS)
        and impl.kv_cache_dtype == "fp8_ds_mla"
        and impl.kv_lora_rank == 512
        and impl.dcp_world_size == 1
        and impl.index_group is not None
        and not isinstance(impl.index_group, HiSparseMLAIndexGroup)
        and current_platform.is_device_capability_family(100)
    )


# With every head on one rank `sparse_decode` attends four 16-head tiles per
# token; past this many tokens FlashMLA on each bank plus their LSE merge is
# faster (GB300, 64 heads: 223 vs 83 us at 128 tokens; steps tie at 32).
_TWO_BANK_SPARSE_DECODE_MAX_TOKENS = 32

# `sparse_decode` CTAs per token under VLLM_BATCH_INVARIANT, where the split
# (and so the order the splits are summed in) must not follow the batch size.
_BATCH_INVARIANT_DECODE_SPLITS = 8
# Bound the temporary absorbed query and latent on long, unsharded prefills.
_BATCH_INVARIANT_ATTENTION_CHUNK = 256


def _two_bank_sparse_decode(
    num_heads: int, tokens: int, rows_mode: bool, *, flashmla_decode: bool = True
) -> bool:
    """Whether a later cycle's two banks attend as one `sparse_decode` call;
    without `flashmla_decode` (FlashMLA cannot read the cache scales) always."""
    return (
        not flashmla_decode
        or rows_mode
        or num_heads < 4 * DECODE_HEADS
        or tokens <= _TWO_BANK_SPARSE_DECODE_MAX_TOKENS
        or envs.VLLM_BATCH_INVARIANT
    )


def _sparse_decode(
    impl: FlashMLASparseImpl,
    q: torch.Tensor,
    md: FlashMLASparseMetadata,
    banks: list[_SparseBank],
    shards: Any = None,
    *,
    kv_scale_is_pow2: bool = True,
) -> torch.Tensor | None:
    """The latent attention output of a decode-only batch over the
    concatenated keys of `banks` (`(kv_cache, logical_topk, metadata,
    via_index_group, kv_layer_name)`) as one softmax, or None where
    `sparse_decode` does not apply. `q` and the output may be head-padded to
    one kernel tile (`[tokens, tile, kv_lora_rank]`, real heads first).

    With TP-owned KV in row mode (`shards`), each bank reads only the rows
    its owner rank sends; otherwise the kernel maps each bank's logical
    indices through its block table."""
    if not (q.shape[-1] == 576 and _sparse_decode_applies(impl, md)):
        return None
    out, _ = _run_sparse_attention(
        impl, q[: md.num_actual_tokens], banks, shards, kv_scale_is_pow2
    )
    return out


def _run_sparse_attention(
    impl: FlashMLASparseImpl,
    q: torch.Tensor,
    banks: list[_SparseBank],
    shards: Any,
    kv_scale_is_pow2: bool,
    *,
    row_start: int = 0,
    scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokens = q.shape[0]
    rows_mode = shards is not None and shards.row_mode
    assert not rows_mode or row_start == 0
    token_rows = slice(row_start, row_start + tokens)
    physical: list[tuple] = []
    for kv_cache, logical_topk, bank_md, via_index_group, kv_layer in banks:
        rows, block_stride_rows = flat_kv_row_view(kv_cache, bank_md.block_size)
        if not rows_mode:
            # The kernel maps the logical indices through the block table as
            # it loads them (no conversion launch).
            mapping = (
                bank_md.req_id_per_token[token_rows],
                bank_md.block_table,
                bank_md.block_size,
                block_stride_rows,
            )
            physical.append((rows, logical_topk[token_rows], mapping))
            continue
        if via_index_group:
            indices = impl._convert_logical_to_physical_topk(
                logical_topk,
                bank_md,
                block_stride_rows=block_stride_rows,
                return_valid_counts=False,
            )
        else:
            indices = triton_convert_req_index_to_global_index(
                bank_md.req_id_per_token[:tokens],
                bank_md.block_table,
                logical_topk,
                BLOCK_SIZE=bank_md.block_size,
                BLOCK_STRIDE_ROWS=block_stride_rows,
                NUM_TOPK_TOKENS=logical_topk.shape[-1],
            )
        indices = cast(torch.Tensor, indices)
        rows, indices = shards.rows(kv_layer, rows, indices)
        physical.append((rows, indices))
    heads = impl.num_heads
    tile = max(heads, DECODE_HEADS)
    live = heads if heads == DECODE_HEADS // 2 else None
    if live is None and q.shape[1] < tile:
        padded = q.new_zeros(tokens, tile, q.shape[2])
        padded[:, : q.shape[1]] = q
        q = padded
    out = q.new_empty((tokens, tile, impl.kv_lora_rank), dtype=torch.bfloat16)
    lse = torch.empty((tokens, tile), dtype=torch.float32, device=q.device)
    fixed = envs.VLLM_BATCH_INVARIANT
    sparse_decode(
        q[:, : live or tile],
        physical,
        impl.softmax_scale if scale is None else scale,
        out,
        lse,
        splits=_BATCH_INVARIANT_DECODE_SPLITS if fixed else None,
        live_heads=live,
        parts=1 if fixed else None,
        kv_scale_is_pow2=kv_scale_is_pow2,
    )
    return out, lse


def _continuous_fp8_bank(
    impl: FlashMLASparseImpl,
    q: torch.Tensor,
    kv_cache: torch.Tensor,
    logical_topk: torch.Tensor,
    md: FlashMLASparseMetadata,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Native FP8 FlashMLA on SM100 converts the scales to UE8M0.
    return _run_sparse_attention(
        impl, q, [(kv_cache, logical_topk, md, False, "")], None, False
    )


def _apply_prequantized(
    layer: torch.nn.Module, kernel: Any, x: torch.Tensor, x_scale: torch.Tensor
) -> torch.Tensor:
    params = kernel._get_layer_params(layer)
    return kernel.apply_block_scaled_mm(
        A=x, B=params.weight, As=x_scale, Bs=params.block_scale
    )


class GlmLoopStepCache:
    """Values every attention slot of one forward pass derives identically.

    Keyed on the forward context, which is fresh for each forward and each
    CUDA graph capture, so a FULL graph captures the first slot's computation
    and later slots read it, while eager breaks recompute it every step.
    """

    def __init__(self, query_buffer: torch.Tensor | None = None) -> None:
        self._context: object | None = None
        self._values: dict[str, Any] = {}
        # [rows, padded heads, kv_lora + rope] MLA query every slot assembles
        # in place. Zero-initialized; the padding heads are never written.
        self.query_buffer = query_buffer

    def get(self, key: str, compute: Callable[[], Any]) -> Any:
        context = get_forward_context()
        if self._context is not context:
            self._context = context
            self._values = {}
        if key not in self._values:
            self._values[key] = compute()
        return self._values[key]


# row_group_mask splits a packed query tile's heads in four groups: four
# 16-head tokens share a 64-head tile, or two 64-head tokens the 128-head one.
_PACKED_HEADS = {16: 64, 64: 128}


@functools.cache
def _packed_prefill_supported() -> bool:
    """Whether this FlashMLA build's sparse prefill takes `row_group_mask`
    (packed tiles); builds without it attend one token per tile."""
    try:
        params = inspect.signature(flash_mla_sparse_fwd).parameters
    except (TypeError, ValueError):
        return False
    return "row_group_mask" in params


# Up to this many tokens the indexer's [wk; weights_proj] BF16 projection runs
# as the low-latency BF16 GEMM: 1.9 / 2.8 us at 4 / 32 tokens on GB300 against
# cuBLAS's 4.4 / 4.5 plus its split-K reduce, same products, BF16 out.
_LL_BF16_MAX_TOKENS = 64


def _indexer_projection(linear: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
    if (
        x.shape[0] <= _LL_BF16_MAX_TOKENS
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and current_platform.has_device_capability(90)
        and not envs.VLLM_BATCH_INVARIANT
    ):
        from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import ll_bf16_gemm

        return ll_bf16_gemm(x, linear.weight, torch.bfloat16)
    return linear(x)[0]


# Narrower banks (the 128-row sliding window) stay unpaired: the union of two
# windows pads to the rows the tokens read apart, and the 128-head kernel
# then runs slower.
_PAIR_MIN_TOPK = 256

# Above this context length, adjacent tokens' top-k sets diverge enough that
# 64->128 union bitmap compaction + wider union runs slower than head64.
_PAIR_128_MAX_SEQ_LEN = 49152


class _Bf16Prefill:
    """One step's prefill rows, attended by the BF16 sparse prefill kernel over
    their requests' KV dequantized into the prefill workspace.

    The FP8 decode kernel dequantizes every selected KV row once per query
    token; the prefill kernel reads each BF16 row once per tile of tokens. At
    16 heads both pad to 64, and their outputs and LSEs are identical.
    """

    def __init__(
        self,
        impl: FlashMLASparseImpl,
        md: FlashMLASparseMetadata,
        rows: int,
        sliding_window: int | None = None,
        replicated: bool = False,
    ):
        first, prefills = md.num_decodes, md.num_prefills
        assert md.seq_lens is not None
        self.decode_tokens = md.num_decode_tokens
        self.replicated = replicated
        # The gather sizes the last request by the workspace rows it is given.
        lengths = md.seq_lens[first : first + prefills]
        self.seq_starts = None
        if sliding_window is not None:
            assert md.query_start_loc is not None
            query_lens = (
                md.query_start_loc[first + 1 : first + prefills + 1]
                - (md.query_start_loc[first : first + prefills])
            )
            self.seq_starts = (
                (lengths - query_lens - sliding_window + 1).clamp_min(0).int()
            )
            lengths = lengths - self.seq_starts
        self.rows = rows
        self.starts = torch.zeros(
            prefills, dtype=torch.int32, device=md.seq_lens.device
        )
        self.starts[1:] = lengths[:-1].cumsum(0)
        self.index_starts = (
            self.starts if self.seq_starts is None else self.starts - self.seq_starts
        )
        self.block_table = md.block_table[first : first + prefills]
        # A copy: past an odd decode count the slice is misaligned, which
        # Triton compiles as another kernel mid-serving.
        self.req_ids = md.req_id_per_token[
            md.num_decode_tokens : md.num_actual_tokens
        ].clone()
        self.request_ids = self.req_ids - first
        packed = (
            None
            if (replicated and impl.dcp_world_size > 1)
            else _PACKED_HEADS.get(impl.num_heads)
        )
        if not _packed_prefill_supported():
            packed = None
        padded_heads = impl._compute_fp8_decode_padded_heads(impl.num_heads)
        # 64-head tokens pair up on SM100 in the two-CTA 128-head kernel up to
        # _PAIR_128_MAX_SEQ_LEN; past that, unpacked head64 avoids bitmap scan
        # overhead and wider unions. Packed tokens attend the union of their
        # top-k, so a token's sums depend on the rows it is packed with, which
        # another request may own.
        if (
            packed != padded_heads
            and not (
                packed == 128
                and current_platform.is_device_capability_family(100)
                and md.prefill_max_seq_len <= _PAIR_128_MAX_SEQ_LEN
            )
        ) or envs.VLLM_BATCH_INVARIANT:
            packed = None
        self.group = packed // impl.num_heads if packed else 1
        self.pack = self.group > 1
        self._unions: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    @staticmethod
    def plan(
        impl: FlashMLASparseImpl,
        md: FlashMLASparseMetadata,
        sliding_window: int | None = None,
        replicated: bool = False,
    ) -> "_Bf16Prefill | None":
        # Set only when the impl reserved a BF16 prefill workspace: without one
        # (a BF16 cache, or FP8 mixed-batch mode) prefill attends straight
        # from the cache.
        workspace = getattr(impl, "prefill_workspace_shape", None)
        if (
            md.num_prefills == 0
            or md.prefill_max_seq_len == 0
            or workspace is None
            or (impl.dcp_world_size > 1 and not replicated)
        ):
            return None
        rows = md.prefill_total_seq_len
        if sliding_window is not None:
            # Each request keeps its last query_len + window - 1 tokens.
            assert md.prefill is not None
            seq_lens, query_lens = md.prefill_seq_lens_cpu, md.prefill.query_lens_cpu
            assert seq_lens is not None and query_lens is not None
            rows = int(
                torch.minimum(
                    seq_lens,
                    query_lens + sliding_window - 1,
                ).sum()
            )
        max_rows = (
            impl.workspace_specs[2][0][0]
            if (replicated and impl.pcp_dcp_kv_gather)
            else workspace[0]
        )
        if rows > max_rows:
            return None
        return _Bf16Prefill(impl, md, rows, sliding_window, replicated=replicated)

    def invalidate(self, logical_topk: torch.Tensor) -> None:
        """Drops the packed union of a top-k buffer its indexer rewrote."""
        self._unions.pop(logical_topk.data_ptr(), None)

    def _workspace_indices(
        self, logical_topk: torch.Tensor, md: FlashMLASparseMetadata
    ) -> torch.Tensor:
        """Prefill rows' top-k as workspace rows, -1 lanes kept in place."""
        return cast(
            torch.Tensor,
            triton_convert_req_index_to_global_index(
                self.req_ids,
                md.block_table,
                logical_topk[self.decode_tokens :],
                BLOCK_SIZE=md.block_size,
                NUM_TOPK_TOKENS=logical_topk.shape[-1],
                HAS_PREFILL_WORKSPACE=True,
                prefill_workspace_request_ids=self.request_ids,
                prefill_workspace_starts=self.index_starts,
            ),
        )

    def _packed_union(
        self, logical_topk: torch.Tensor, md: FlashMLASparseMetadata
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Every slot reading the same buffer in a step shares one union.
        key = logical_topk.data_ptr()
        if key not in self._unions:
            self._unions[key] = pack_union(
                self._workspace_indices(logical_topk, md),
                self.group,
                block=64 if self.group == 4 else 128,
                rows=self.rows,
            )
        return self._unions[key]

    def attend(
        self,
        impl: FlashMLASparseImpl,
        bank: SparseMLABank,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        logical_topk: torch.Tensor,
        md: FlashMLASparseMetadata,
        via_index_group: bool,
        *,
        kv_scale_is_pow2: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """`FlashMLASparseImpl.forward_sparse_bank` of a batch with
        prefill rows, over the real heads of the head-padded `q`:
        `([tokens, heads, kv_lora_rank], [tokens, heads])`.

        With 16 real heads, four consecutive prefill tokens share one 64-row
        query tile over the union of their top-k rows; a per-token mask keeps
        each row to its own indices. Neighbouring tokens' top-k overlap, so
        the union is little wider than one row's, and the padded heads'
        compute becomes three more tokens'. With 64 heads, two tokens share
        the 128-head two-CTA tile, which runs at a higher tensor-core
        utilization; banks narrower than `_PAIR_MIN_TOPK` stay unpaired.
        """
        tokens = q.shape[0]
        heads = (
            q.shape[1]
            if (self.replicated and impl.dcp_world_size > 1)
            else impl.num_heads
        )
        decode = self.decode_tokens
        prefill = tokens - decode
        group = self.group
        if group == 2 and logical_topk.shape[-1] < _PAIR_MIN_TOPK:
            group = 1
        pack = group > 1
        groups = triton.cdiv(prefill, group)
        rows = decode + groups * group
        out = q.new_empty((rows, heads, impl.kv_lora_rank))
        lse = torch.empty((rows, heads), dtype=torch.float32, device=q.device)
        if decode and not kv_scale_is_pow2:
            decode_out, decode_lse = _continuous_fp8_bank(
                impl, q[:decode], kv_cache, logical_topk[:decode], md
            )
            out[:decode] = decode_out[:, :heads]
            lse[:decode] = decode_lse[:, :heads]
        elif decode:
            decode_q = q[:decode]
            padded_heads = impl._compute_fp8_decode_padded_heads(heads)
            if q.shape[1] == heads and heads < padded_heads:
                decode_q = q.new_zeros((decode, padded_heads, q.shape[-1]))
                decode_q[:, :heads] = q[:decode]
            decode_out, decode_lse = impl.forward_sparse_bank(
                bank,
                decode_q,
                kv_cache,
                logical_topk[:decode],
                md,
                via_index_group=via_index_group,
            )
            out[:decode] = decode_out[:, :heads]
            lse[:decode] = decode_lse[:, :heads]
        workspaces = current_workspace_manager().get_simultaneous(*impl.workspace_specs)
        workspace = (
            workspaces[2]
            if (self.replicated and impl.pcp_dcp_kv_gather)
            else workspaces[1]
        )
        workspace = workspace[: self.rows]
        gather_upconvert = (
            ops.cp_gather_and_upconvert_nvfp4_kv_cache
            if impl.kv_cache_dtype == "nvfp4_ds_mla"
            else ops.cp_gather_and_upconvert_fp8_kv_cache
        )
        gather_upconvert(
            kv_cache,
            workspace,
            self.block_table,
            self.starts,
            self.block_table.shape[0],
            seq_starts=self.seq_starts,
        )
        if not pack:
            # Uncompacted, so the kernel visits the KV in the FP8 kernel's
            # order: the two agree bit for bit.
            prefill_q = q[decode:]
            # The kernel takes multiples of 64 heads (e.g. 32 at TP2).
            padded_heads = round_up(q.shape[1], impl.prefill_padding)
            if padded_heads != q.shape[1]:
                prefill_q = q.new_zeros((prefill, padded_heads, q.shape[-1]))
                prefill_q[:, : q.shape[1]] = q[decode:]
            direct = padded_heads == heads
            prefill_out = (
                out[decode:]
                if direct
                else q.new_empty((prefill, padded_heads, impl.kv_lora_rank))
            )
            _, _, prefill_lse = flash_mla_sparse_fwd(
                prefill_q,
                workspace.unsqueeze(1),
                self._workspace_indices(logical_topk, md).unsqueeze(1),
                impl.softmax_scale,
                out=prefill_out,
            )
            if not direct:
                out[decode:] = prefill_out[:, :heads]
            lse[decode:] = prefill_lse[:, :heads]
            return out, lse
        union, mask, length = self._packed_union(logical_topk, md)
        if q.shape[1] == heads:
            # Real heads only (eager prefill): the full groups are a view; a
            # trailing partial group is copied into one zero-padded tile.
            full = prefill // group
            parts = []
            if full:
                parts.append((q[decode : decode + full * group], slice(0, full)))
            if full < groups:
                tail = q.new_zeros((group, heads, q.shape[-1]))
                tail[: prefill - full * group] = q[decode + full * group :]
                parts.append((tail, slice(full, groups)))
        else:
            packed_q = q.new_empty((groups * group, heads, q.shape[-1]))
            packed_q[:prefill] = q[decode:, :heads]
            packed_q[prefill:].zero_()
            parts = [(packed_q, slice(0, groups))]
        for part_q, part in parts:
            first = decode + part.start * group
            last = decode + part.stop * group
            _, _, part_lse = flash_mla_sparse_fwd(
                part_q.view(-1, group * heads, part_q.shape[-1]),
                workspace.unsqueeze(1),
                union[part].unsqueeze(1),
                impl.softmax_scale,
                topk_length=length[part],
                out=out[first:last].view(-1, group * heads, impl.kv_lora_rank),
                row_group_mask=mask[part],
            )
            lse[first:last] = part_lse.view(-1, heads)
        return out[:tokens], lse[:tokens]


_stock_sparse_indexer_and_attn = cast(
    Any, DeepseekV32Attention._sparse_indexer_and_attn
).__wrapped__


_HEAD_WEIGHTS = ("W_UK_T", "W_UV")

_SHARED_PROJECTIONS = (
    "fused_qkv_a_proj",
    "q_a_layernorm",
    "q_b_proj",
    "kv_a_layernorm",
    "kv_b_proj",
    "o_proj",
)


class GlmLoopIndexer(DeepseekV32Indexer):
    # The WK layout depends on the enclosing attention layer's prologue.
    defer_k_projections = True

    def init_k_projections(
        self,
        vllm_config: VllmConfig,
        hidden_size: int,
        *,
        fused_prologue: bool,
    ) -> None:
        self.separate_wk = (
            fused_prologue
            and vllm_config.weight_transfer_config is None
            and current_platform.is_device_capability_family(100)
            and vllm_config.parallel_config.tensor_parallel_size == 1
            and self._init_separate_projections(hidden_size, vllm_config.quant_config)
        )
        if not self.separate_wk:
            init_indexer_wk_weights_proj(
                self, hidden_size, vllm_config.quant_config, self.prefix
            )

    def _init_separate_projections(
        self, hidden_size: int, quant_config: QuantizationConfig | None
    ) -> bool:
        wk = ReplicatedLinear(
            hidden_size,
            self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=f"{self.prefix}.wk",
            return_bias=False,
        )
        method = wk.quant_method
        flashinfer_wk = _mxfp8_input_kernel(wk) is not None
        if not flashinfer_wk and (
            not isinstance(method, Fp8LinearMethod)
            or method.weight_block_size != [1, 32]
            or getattr(wk, "quantizes_on_load", False)
            or wk.weight.dtype != torch.float8_e4m3fn
            or _prequantized_kernel(wk) is None
        ):
            return False
        self.wk = wk
        self.weights_proj = ReplicatedLinear(
            hidden_size,
            self.n_head,
            bias=False,
            prefix=f"{self.prefix}.weights_proj",
            params_dtype=torch.bfloat16,
        )
        logger.info_once(
            "GLM Loop indexer: separate MXFP8 WK on %s and BF16-to-FP32 gate",
            "FlashInfer" if flashinfer_wk else "DeepGEMM",
        )
        return True

    def process_weights_after_loading(self) -> None:
        if not self.separate_wk:
            super().process_weights_after_loading()

    def project_keys_and_gates(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.separate_wk:
            kw = _indexer_projection(self.wk_weights_proj, x)
            return kw[:, : self.head_dim], kw[:, self.head_dim :]

        k = cast(torch.Tensor, self.wk(x))
        if envs.VLLM_BATCH_INVARIANT:
            from vllm.model_executor.determinism.batch_invariant import (
                mm_dtype_batch_invariant,
            )

            # Keep the FP32 gate and the same dot-product order for every row.
            return k, mm_dtype_batch_invariant(
                x, self.weights_proj.weight.T, torch.float32
            )

        from vllm.third_party import deep_gemm

        gate = x.new_empty((x.shape[0], self.n_head), dtype=torch.float32)
        deep_gemm.bf16_gemm_nt(x, self.weights_proj.weight, gate)
        return k, gate


class GlmLoopAttention(DeepseekV32Attention):
    indexer_cls = GlmLoopIndexer
    indexer: GlmLoopIndexer | None
    supports_shardq: ClassVar[bool] = False

    def __init__(self, *, config, **kwargs):
        if len(config.indexer_types) != config.num_hidden_layers:
            config = copy(config)
            config.indexer_types = [
                "full" if kind == "F" else "shared"
                for kind in config.index_topk_pattern
            ]
        super().__init__(config=config, **kwargs)
        # Always use the absorbed sparse-MQA formulation across every layer and
        # batch length (matching SGLang's loop_force_mla) so the indexer never
        # skips Top-K scoring on short pure-prefill batches.
        self._dense_mha_metadata_layer_name = ""
        vllm_config = get_current_vllm_config()
        sparse_mla._later[0] = bool(
            decode_opt(vllm_config, "glm_loop_prologue_later_cycle")
        )
        sparse_mla._fp8w[0] = bool(decode_opt(vllm_config, "glm_loop_prologue_fp8w"))
        self._mla_prologue = (
            gemv.add_plan(self, lambda: sparse_mla.Prologue.build(self))
            if sparse_mla.enabled(get_current_vllm_config())
            and getattr(self, "indexer", None) is None
            else None
        )
        if sparse_mla.enabled(get_current_vllm_config()) and (
            hasattr(self.impl, "_forward_mqa_kernel")
            or self.kv_cache_dtype == "nvfp4_ds_mla"
        ):
            sparse_mla.install(self.impl)
        # `uk_mqa` in place of the stock W_UK bmm: with the FP8 MQA query in one
        # kernel (also in place of `fused_q`'s MQA half; `max_rows("uk_mqa")`),
        # or into the BF16 head-padded query (`max_rows("uk_mqa_absorb")`).
        self._uk_mqa = (
            gemv.add_plan(
                self,
                lambda: uk_mqa.UkMqa.build(
                    self,
                    fp8_query=self._fp8_query
                    and isinstance(self.impl, FlashInferMLASparseImpl),
                    absorbs=self._padded_query,
                ),
            )
            if sparse_mla.enabled(get_current_vllm_config())
            and not self.use_pcp
            and not envs.VLLM_BATCH_INVARIANT
            else None
        )
        # Decode steps of a layer with its own indexer on one critical path
        # (`_indexer_chain_forward`); additional_config glm_loop_indexer_chain.
        self._indexer_chain = (
            sparse_mla.indexer_chain_enabled(get_current_vllm_config())
            and sparse_mla.enabled(get_current_vllm_config())
            and getattr(self, "indexer", None) is not None
            and isinstance(self.impl, (FlashInferMLASparseImpl, FlashMLASparseImpl))
        )
        # W_UV written as o_proj's low-latency MXFP8 operand
        # (`_uv_into_o_proj`), with the same flag.
        self._uv_mx = sparse_mla.indexer_chain_enabled(
            get_current_vllm_config()
        ) and current_platform.is_device_capability_family(100)
        if self._indexer_chain:
            sparse_mla.prepare_logical()
            # Zero MQA RoPE input of `fused_q`'s indexer-only call (its MQA
            # half is discarded), and that half's output on the BF16 query path.
            for name in ("_indexer_chain_q_pe", "_indexer_chain_rope_out"):
                self.register_buffer(
                    name,
                    torch.zeros(
                        (_CHAIN_MAX_ROWS, 4, self.qk_rope_head_dim),
                        dtype=torch.bfloat16,
                        device=self.rotary_emb.cos_sin_cache.device,
                    ),
                    persistent=False,
                )
        # FP8 MLA KV stores each 128-value group's `amax / 448` where the GLM
        # writer and sparse decoder support it.
        self._kv_scale_is_pow2 = not (
            self.kv_cache_dtype == "fp8_ds_mla"
            and self._continuous_kv_scale_supported(config)
        )
        if self.kv_cache_dtype == "fp8_ds_mla" and self._kv_scale_is_pow2:
            logger.warning_once(
                "GLM Loop FP8 KV: continuous scales need SM100, FlashMLA sparse "
                "with FP32 KV scale support and sparse_mla_force_mqa, TP1/PP1 "
                "without context parallelism, HiSparse or KV transfer, the fused "
                "prologue, and at most 65535 batched tokens; using power-of-two "
                "scales instead."
            )
        # FlashMLA's FP8 decode applies continuous scales as stored, rounding
        # the dequantized keys to BF16 (0.3% more attention error against the
        # unquantized cache than `sparse_decode`, which keeps the reference's
        # bits; additional_config glm_loop_reference_decode selects it).
        extra = self._vllm_config.additional_config
        self._flashmla_decode = self._kv_scale_is_pow2 or not (
            isinstance(extra, dict) and extra.get("glm_loop_reference_decode", False)
        )
        if not self._kv_scale_is_pow2:
            cast(FlashMLASparseImpl, self.impl).fp32_kv_scales = True
        # fused_qkv_a, q_b and wq_b on the low-latency MXFP8 GEMM at up to 128 rows
        # (`ll_mxfp8.PROJECTION_TACTICS`).
        ll_mxfp8.enable_projections(self._vllm_config)
        self.loop_step_cache: GlmLoopStepCache | None = None
        self._q_c_kernels: tuple[Any, Any] | None = None
        self._mxfp8_prologue = False
        self._batch_invariant_sparse = False
        if isinstance(self.impl, FlashInferMLASparseImpl):
            assert self.impl.use_prims_ts or self.kv_cache_dtype in (
                "fp8",
                "fp8_e4m3",
            ), (
                "GlmLoop FLASHINFER_MLA_SPARSE requires nvfp4_ds_mla (prims_ts) "
                "or fp8_e4m3"
            )
            assert self.impl.dcp_world_size == 1
        if self.indexer is not None:
            self.indexer.init_k_projections(
                self._vllm_config,
                config.hidden_size,
                fused_prologue=self._get_prologue_kernels() is not None,
            )
        self._padded_query = False
        self._graph_only_query = False
        self._prefill_bank: SparseMLABank | None = None
        self._pairs_prefill = False
        sections = config.rope_parameters.get("mrope_section")
        if sections is not None:
            if config.position_embedding_type == "mrope-interleave":
                axes = build_glm_mrope_axis_map(sections)
            else:
                axes = [
                    axis for axis, count in enumerate(sections) for _ in range(count)
                ]
            self.register_buffer(
                "loop_mrope_axes",
                torch.tensor(axes * 2, device=self.rotary_emb.cos_sin_cache.device),
                persistent=False,
            )

    def _continuous_kv_scale_supported(self, config) -> bool:
        # The fused prologue also excludes PCP and HiSparse.
        parallel = self._vllm_config.parallel_config
        return (
            isinstance(self.impl, FlashMLASparseImpl)
            and flashmla_supports_fp32_kv_scales
            and current_platform.is_device_capability_family(100)
            and self._vllm_config.attention_config.sparse_mla_force_mqa
            and parallel.tensor_parallel_size == 1
            and parallel.pipeline_parallel_size == 1
            and parallel.decode_context_parallel_size == 1
            and not self._fp8_query
            and self._vllm_config.kv_transfer_config is None
            and self._vllm_config.scheduler_config.max_num_batched_tokens <= 65535
            and self.kv_lora_rank == 512
            and self.qk_rope_head_dim == 64
            and (
                self.num_local_heads < DECODE_HEADS
                or self.num_local_heads % DECODE_HEADS == 0
            )
            and 0 < config.index_topk <= _MAX_CONTINUOUS_BANK_KEYS
            and config.index_topk % DECODE_BLOCK == 0
            and self._get_prologue_kernels() is not None
        )

    def _get_prologue_kernels(self) -> tuple[Any, Any] | None:
        q_b = _prequantized_kernel(self.q_b_proj)
        has_indexer = self.indexer is not None and not self.skip_topk
        indexer = cast(GlmLoopIndexer, self.indexer)
        wq_b = _prequantized_kernel(indexer.wq_b) if has_indexer else None
        if (
            q_b is None
            and self.kv_cache_dtype == "fp8_ds_mla"
            and not self.use_pcp
            and self._vllm_config.parallel_config.decode_context_parallel_size == 1
        ):
            q_b = _mxfp8_input_kernel(self.q_b_proj)
            wq_b = _mxfp8_input_kernel(indexer.wq_b) if has_indexer else None
        assert self.q_lora_rank is not None
        if (
            self.kv_cache_dtype in ("fp8_ds_mla", "nvfp4_ds_mla", "fp8", "fp8_e4m3")
            and self.hisparse_cache is None
            and self.q_lora_rank % 512 == 0
            and q_b is not None
            and (wq_b is not None or not has_indexer)
        ):
            return q_b, wq_b
        return None

    def init_fused_prologue(self) -> None:
        """Take FP8 `q_c` from the prologue when both consumers accept it."""
        self._q_c_kernels = self._get_prologue_kernels()
        self._mxfp8_prologue = self._q_c_kernels is not None and isinstance(
            self._q_c_kernels[0], _MXFP8_INPUT_KERNELS
        )
        self._batch_invariant_sparse = (
            envs.VLLM_BATCH_INVARIANT
            and not self._kv_scale_is_pow2
            and self._q_c_kernels is not None
        )
        has_indexer = self.indexer is not None and not self.skip_topk
        indexer = cast(GlmLoopIndexer, self.indexer)
        if self._q_c_kernels is not None:
            gemv.use(self.fused_qkv_a_proj, "linear")
            gemv.use(self.o_proj, "linear")
            gemv.use(self.q_b_proj, "prequant")
            if self._q_c_kernels[1] is not None:
                gemv.use(indexer.wq_b, "prequant")
        if has_indexer and current_platform.is_device_capability_family(100):
            set_cooperative_override(_decode_topk_override(self._vllm_config))
        if isinstance(self.impl, FlashInferMLASparseImpl):
            return
        # Everything below configures FlashMLA head-padding and paired prefill.
        impl = cast(FlashMLASparseImpl, self.impl)
        buffer = (
            None
            if self.loop_step_cache is None
            else (self.loop_step_cache.query_buffer)
        )
        q_pe = torch.empty(
            (1, self.num_local_heads, self.qk_rope_head_dim), dtype=torch.bfloat16
        )
        index_q = (
            torch.empty((1, indexer.n_head, indexer.head_dim)).bfloat16()
            if has_indexer
            else None
        )
        self._padded_query = (
            self._q_c_kernels is not None
            and buffer is not None
            and not self._fp8_query
            and getattr(impl, "dcp_world_size", 1) == 1
            and buffer.shape[1] == impl._compute_fp8_decode_padded_heads(impl.num_heads)
            and is_fused_q_cutedsl_supported(
                q_pe, index_q, q_pe, has_indexer=has_indexer, quantize_mqa=False
            )
        )
        # With enough real heads the stock path needs no padding, so only
        # graph-captured decode assembles the query in place (no concat).
        self._graph_only_query = impl.num_heads >= impl.prefill_padding
        # 64 heads: eager prefill rows pair up in the 128-head kernel.
        self._pairs_prefill = (
            _PACKED_HEADS.get(impl.num_heads) == 128
            and _packed_prefill_supported()
            and current_platform.is_device_capability_family(100)
            and not self._fp8_query
            and not self._batch_invariant_sparse
        )
        if impl.topk_indices_buffer is not None and (
            self._pairs_prefill or (self._padded_query and not self._graph_only_query)
        ):
            self._prefill_bank = impl.prepare_sparse_bank(
                impl.topk_indices_buffer.shape[-1]
            )

    def _bf16_prefill(
        self,
        md: FlashMLASparseMetadata,
        sliding_window: int | None = None,
        replicated: bool = False,
    ) -> _Bf16Prefill | None:
        impl = cast(FlashMLASparseImpl, self.impl)
        if self.loop_step_cache is None:
            return _Bf16Prefill.plan(impl, md, sliding_window, replicated=replicated)
        return self.loop_step_cache.get(
            f"bf16_prefill:{md.block_table.data_ptr()}:{sliding_window}:{replicated}",
            lambda: _Bf16Prefill.plan(impl, md, sliding_window, replicated=replicated),
        )

    def forward(  # type: ignore[override]
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """DeepseekV32Attention.forward with the q_c quant fused upstream.

        Both `q_b_proj` and the indexer's `wq_b` consume one quantization of
        the normalized `q_c`, in their kernels' common format.
        """
        shards = getattr(self, "loop_kv_shards", None)
        if shards is not None:
            shards.before_layer(self.layer_name)
        if self._q_c_kernels is None:
            # The parent forward includes the output projection's TP collective.
            if shards is not None:
                shards.finish_attention()
            return super().forward(positions, hidden_states)
        q_b_kernel, wq_b_kernel = self._q_c_kernels
        rope_positions, rope_cache, indexer_rope_cache = self._get_rope_inputs(
            positions
        )
        if (
            self._indexer_chain
            and wq_b_kernel is not None
            and not self.skip_topk
            and shards is None
        ):
            out = self._indexer_chain_forward(
                hidden_states,
                rope_positions,
                rope_cache,
                indexer_rope_cache,
                q_b_kernel,
                wq_b_kernel,
            )
            if out is not None:
                return out
        qkv_lora = gemv.linear(self.fused_qkv_a_proj, hidden_states)
        # Passing index K to the fused prologue clears the shared Top-K buffer.
        indexer = (
            self.indexer if wq_b_kernel is not None and not self.skip_topk else None
        )
        if indexer is not None:
            index_k, index_weights = indexer.project_keys_and_gates(hidden_states)
        else:
            index_k = index_weights = None
        q_c, kv_c, k_pe = qkv_lora.split(
            [self.q_lora_rank, self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )

        num_tokens = qkv_lora.shape[0]
        output = torch.empty(
            (num_tokens, self.num_local_heads * self.v_head_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        forward_context = get_forward_context()
        layer_attn_metadata, _, _, _ = get_attention_context(self.layer_name)
        self.impl.prepare_for_batch(layer_attn_metadata)
        # The invariant path absorbs W_UK in row chunks after the indexer.
        prepare_mqa_query = (
            not self._batch_invariant_sparse
            and self._should_prepare_mqa_query(
                layer_attn_metadata, forward_context.cudagraph_runtime_mode
            )
        )
        slot_mapping = forward_context.slot_mapping
        assert isinstance(slot_mapping, dict)
        if forward_context.attn_metadata is None or self.use_pcp:
            mla_kv_cache = mla_slot = indexer_k_cache = indexer_slot = None
        else:
            mla_kv_cache = self.kv_cache
            mla_slot = slot_mapping.get(self.layer_name)
            indexer_k_cache = indexer.k_cache.kv_cache if indexer else None
            indexer_slot = slot_mapping.get(indexer.k_cache.prefix) if indexer else None

        pro_plan = self._mla_prologue.plan if self._mla_prologue is not None else None
        if (
            pro_plan is not None
            and indexer is None
            and shards is None
            and not self.use_pcp
            and mla_kv_cache is not None
            and mla_slot is not None
            and layer_attn_metadata is not None
            and getattr(layer_attn_metadata, "num_prefills", 1) == 0
            and 1 <= num_tokens <= sparse_mla.DISPATCH_PROLOGUE_ROWS[0]
            and self._fp8_query
            and self._kv_scale_is_pow2
            and not self._batch_invariant_sparse
            and qkv_lora.dtype == torch.bfloat16
            and qkv_lora.stride(-1) == 1
            and sparse_mla.Prologue.kv_rows_ok(mla_kv_cache)
        ):
            fi = self.impl if isinstance(self.impl, FlashInferMLASparseImpl) else None
            if fi is None:
                mqa = pro_plan.run(
                    self, qkv_lora, rope_positions, rope_cache, mla_kv_cache, mla_slot
                )
                if self._paired_batch(layer_attn_metadata) or not self._mqa_and_values(
                    mqa, output
                ):
                    self._sparse_indexer_and_attn(
                        positions,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        mqa,
                        output,
                    )
                return gemv.linear(self.o_proj, output)

        if self.use_pcp:
            # Pack kv_c and k_pe into one contiguous buffer so PCP gathers them
            # in a single collective without copying.
            kv_kpe_out = torch.empty(
                (num_tokens, self.kv_lora_rank + self.qk_rope_head_dim),
                dtype=kv_c.dtype,
                device=kv_c.device,
            )
            kv_c_out = kv_kpe_out[:, : self.kv_lora_rank]
            k_pe_out = kv_kpe_out[:, self.kv_lora_rank :]
            index_k_out = torch.empty_like(index_k) if index_k is not None else None
        else:
            kv_kpe_out = None
            kv_c_out = torch.empty_like(kv_c)
            k_pe_out = torch.empty_like(k_pe)
            index_k_out = None
        # q_c as the low-latency GEMM's MXFP8 operand when q_b and wq_b run it.
        q_c_mx = (
            ll_mxfp8.MX_INPUTS[0]
            and num_tokens <= ll_mxfp8.MX_INPUT_ROWS
            and not self._mxfp8_prologue
            and not envs.VLLM_BATCH_INVARIANT
            and all(
                (mx := gemv.mx_plan(linear)) is not None and mx.handles(num_tokens)
                for linear in (
                    self.q_b_proj,
                    *((indexer.wq_b,) if indexer is not None else ()),
                )
            )
        )

        def norm_rope(part: str) -> tuple[torch.Tensor, torch.Tensor]:
            return norm_rope_quant(
                rope_positions,
                q_c,
                self.q_a_layernorm.weight,
                self.q_a_layernorm.variance_epsilon,
                kv_c,
                self.kv_a_layernorm.weight,
                self.kv_a_layernorm.variance_epsilon,
                k_pe,
                rope_cache,
                self.topk_indices_buffer,
                kv_c_out,
                k_pe_out,
                mla_kv_cache,
                mla_slot,
                index_k=index_k,
                index_k_layer_norm_w=indexer.k_norm.weight if indexer else None,
                index_k_layer_norm_bias=indexer.k_norm.bias if indexer else None,
                index_k_layer_norm_eps=indexer.k_norm.eps if indexer else 1e-6,
                index_k_rope_cos_sin_cache=indexer_rope_cache if indexer else None,
                indexer_k_cache=indexer_k_cache,
                indexer_slot_mapping=indexer_slot,
                indexer_cache_shuffled=(
                    indexer.k_cache.uses_shuffled_layout if indexer else False
                ),
                index_rope_interleave=self._index_rope_interleave,
                mla_kv_cache_dtype=self.kv_cache_dtype,
                mla_k_scale=self._k_scale,
                part=part,
                index_k_out=index_k_out,
                kv_scale_is_pow2=self._kv_scale_is_pow2,
                q_bf16=self._mxfp8_prologue,
                q_mx=q_c_mx,
            )

        # The KV half (norms, RoPE, cache writes) overlaps q_b on a side
        # stream; the sparse attention joins it.
        main = torch.cuda.current_stream()
        side = _side_stream(hidden_states.device)
        side.wait_stream(main)
        with torch.cuda.stream(side):
            norm_rope("kv")

        query = (
            self._query_buffer(
                num_tokens, layer_attn_metadata, forward_context.cudagraph_runtime_mode
            )
            if prepare_mqa_query
            else None
        )
        absorb_late = (
            query is None
            and prepare_mqa_query
            and self._paired_batch(layer_attn_metadata)
        )
        # Overlap PCP KV/indexer all-gathers on a dedicated comm stream behind
        # q_b_proj + wq_b + W_UK. Every PCP rank must make the exact same
        # decision (using only rank-uniform config/shape checks) and issue
        # collectives in the same order (indexer K then MLA latent) even when
        # dual-chunk load balancing gives ranks different max seq lens (so one
        # rank runs dense MHA while another runs sparse attention).
        if isinstance(self.impl, FlashInferMLASparseImpl):
            can_pregather = (
                isinstance(self, GlmLoopLaterCycleAttention) or not self.impl.use_shardq
            )
        else:
            impl = cast(FlashMLASparseImpl, self.impl)
            q_buf = cast(GlmLoopStepCache, self.loop_step_cache).query_buffer
            can_pregather = isinstance(self, GlmLoopLaterCycleAttention) or (
                self._padded_query
                and not self._fp8_query
                and (
                    self.num_local_heads >= impl.prefill_padding
                    or (q_buf is not None and num_tokens <= q_buf.shape[0])
                )
            )
        pcp_comm: torch.cuda.Stream | None = None
        pregathered_kv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        pregathered_index_k: tuple[torch.Tensor, torch.Tensor] | None = None
        if (
            self.use_pcp
            and can_pregather
            and isinstance(forward_context.attn_metadata, dict)
            and layer_attn_metadata is not None
            and forward_context.cudagraph_runtime_mode == CUDAGraphMode.NONE
            and not torch.cuda.is_current_stream_capturing()
        ):
            pcp_mla_slot = slot_mapping.get(self.layer_name)
            if pcp_mla_slot is not None:
                assert kv_kpe_out is not None
                pcp_comm = _pcp_comm_stream(hidden_states.device)
                pcp_comm.wait_stream(side)
                with torch.cuda.stream(pcp_comm):
                    if indexer is not None and index_k_out is not None:
                        idx_md = forward_context.attn_metadata.get(
                            indexer.k_cache.prefix
                        )
                        if idx_md is not None:
                            assert isinstance(idx_md, DeepseekV32IndexerMetadata)
                            idx_slot_m = idx_md.slot_mapping
                            k_local = index_k_out
                            n_tok = idx_slot_m.shape[0]
                            if n_tok > k_local.shape[0]:
                                n_tok //= get_pcp_group().world_size
                            k_local = k_local[:n_tok]
                            k_local.record_stream(pcp_comm)
                            g_ik, g_islot = maybe_gather_indexer_k(
                                k_local,
                                idx_slot_m,
                                idx_md.num_decode_tokens,
                                True,
                                pcp_shard_decode_requests=(
                                    self.pcp_shard_decode_requests
                                ),
                            )
                            g_ik.record_stream(main)
                            g_islot.record_stream(main)
                            pregathered_index_k = (g_ik, g_islot)
                    kv_kpe_out.record_stream(pcp_comm)
                    g_kv, g_kpe, g_slot = maybe_gather_mla_latent_cache_inputs(
                        kv_c_out,
                        k_pe_out.unsqueeze(1),
                        pcp_mla_slot,
                        layer_attn_metadata.num_decode_tokens,
                        True,
                        pcp_shard_decode_requests=self.pcp_shard_decode_requests,
                    )
                    assert g_slot is not None
                    g_kv.record_stream(main)
                    g_kpe.record_stream(main)
                    g_slot.record_stream(main)
                    pregathered_kv = (g_kv, g_kpe, g_slot)

        q_c_out, q_scale = norm_rope("q")

        if self._mxfp8_prologue:
            codes, scales = mxfp8_e4m3_quantize(q_c_out, is_sf_swizzled_layout=True)
            q_mx = QuantizedActivation(
                codes, scales, q_c_out.dtype, q_c_out.shape, kMxfp8Dynamic
            )
            q = self.q_b_proj(q_mx)[0]
            index_q = indexer.wq_b(q_mx)[0] if indexer is not None else None
        else:
            q = gemv.prequant_linear(self.q_b_proj, q_b_kernel, q_c_out, q_scale)
            index_q = (
                gemv.prequant_linear(indexer.wq_b, wq_b_kernel, q_c_out, q_scale)
                if indexer is not None
                else None
            )
        q = q.view(-1, self.num_local_heads, self.qk_head_dim)
        q_nope, q_pe = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        if index_q is not None:
            assert indexer is not None
            index_q = index_q.view(-1, indexer.n_head, indexer.head_dim)

        if query is not None:
            # Assemble [W_UK q_nope | RoPE(q_pe)] in the head-padded query the
            # sparse kernels read, so no attention call concatenates or pads.
            heads, rank = self.num_local_heads, self.kv_lora_rank
            # The query's RoPE half and the indexer query (`fused_q_into`)
            # need only q_b and wq_b, so they overlap W_UK on the side stream.
            side.wait_stream(main)
            with torch.cuda.stream(side):
                index_q_fp8, index_weights_out = fused_q_into(
                    rope_positions,
                    q_pe,
                    rope_cache,
                    query[:, :heads, rank:],
                    index_q,
                    indexer_rope_cache if indexer else None,
                    index_weights,
                    indexer.softmax_scale * indexer.n_head**-0.5 if indexer else 0.0,
                    self._index_rope_interleave,
                )
            for produced in (index_q_fp8, index_weights_out):
                if produced is not None:
                    produced.record_stream(main)
            fp8_heads = self._fp8_heads()
            if envs.VLLM_BATCH_INVARIANT:
                # Eager batches absorb W_UK with the same bmm.
                torch.bmm(
                    q_nope.transpose(0, 1),
                    self.W_UK_T,
                    out=query[:, :heads, :rank].transpose(0, 1),
                )
            elif fp8_heads is not None and head_mma.supported(q_nope):
                head_mma.uk(fp8_heads, q_nope, query[:, :heads, :rank])
            elif self._head_weights() and gemv.head_matmul_supported(
                q_nope, self.W_UK_T
            ):
                gemv.head_matmul(q_nope, self.W_UK_T, query[:, :heads, :rank])
            elif not self._uk_mqa_absorb(q_nope, query[:, :heads, :rank]):
                torch.bmm(
                    q_nope.transpose(0, 1),
                    self.W_UK_T,
                    out=query[:, :heads, :rank].transpose(0, 1),
                )
            main.wait_stream(side)
            if pcp_comm is not None:
                main.wait_stream(pcp_comm)
            self._sparse_indexer_and_attn(
                positions,
                q_c_out,
                q_nope,
                q_pe,
                index_q_fp8,
                index_k_out,
                index_weights_out,
                kv_c_out,
                k_pe_out,
                query,
                None,
                output,
                pregathered_kv=pregathered_kv,
                pregathered_index_k=pregathered_index_k,
                kv_kpe=kv_kpe_out,
            )
            if shards is not None:
                shards.finish_attention()
            return gemv.linear(self.o_proj, output)

        # A paired prefill absorbs W_UK straight into the concatenated query
        # once the indexer is done with the shared workspace.
        rope_into: Callable[[torch.Tensor], None] | None = None
        if absorb_late:

            def rope_into(tail: torch.Tensor) -> None:
                rows = tail.shape[0]
                fused_q_into(
                    rope_positions[:rows],
                    q_pe[:rows],
                    rope_cache,
                    tail,
                    None,
                    None,
                    None,
                    0.0,
                    self._index_rope_interleave,
                )

        uk_plan = (
            self._uk_mqa_plan(q, rope_cache)
            if prepare_mqa_query and not absorb_late
            else None
        )
        if uk_plan is not None:
            if indexer is not None:
                # The indexer query: `fused_q`'s indexer half (its MQA half, a
                # BF16 RoPE of q_pe, is discarded), beside the MQA query.
                side.wait_stream(main)
                with torch.cuda.stream(side):
                    index_q_fp8, index_weights_out, _ = fused_q(
                        rope_positions,
                        q_pe,
                        rope_cache,
                        index_q,
                        indexer_rope_cache,
                        q_pe,
                        self._q_scale,
                        index_weights,
                        indexer.softmax_scale,
                        indexer.n_head**-0.5,
                        has_indexer=True,
                        index_rope_interleave=self._index_rope_interleave,
                        quantize_mqa=False,
                    )
                for produced in (index_q_fp8, index_weights_out):
                    produced.record_stream(main)
            else:
                index_q_fp8 = index_weights_out = None
            mqa_q = self._uk_mqa_query(uk_plan, q, rope_positions, rope_cache)
            # The FP8 query holds q_nope @ W_UK; attention reads only it.
            ql_nope = q_nope
        elif prepare_mqa_query and not absorb_late:
            ql_nope = torch.bmm(q_nope.transpose(0, 1), self.W_UK_T).transpose(0, 1)
        else:
            ql_nope = q_nope

        if uk_plan is None and absorb_late and indexer is None:
            # Nothing to rope before the indexer: q_pe goes into the query later.
            index_q_fp8 = index_weights_out = None
            mqa_q = q_pe
        elif uk_plan is None:
            index_q_fp8, index_weights_out, mqa_q = fused_q(
                rope_positions,
                q_pe,
                rope_cache,
                index_q,
                indexer_rope_cache if indexer else None,
                ql_nope,
                self._q_scale,
                index_weights,
                indexer.softmax_scale if indexer else 0.0,
                indexer.n_head**-0.5 if indexer else 0.0,
                has_indexer=indexer is not None,
                index_rope_interleave=self._index_rope_interleave,
                quantize_mqa=self._fp8_query and prepare_mqa_query,
            )

        main.wait_stream(side)
        if pcp_comm is not None:
            main.wait_stream(pcp_comm)
        self._sparse_indexer_and_attn(
            positions,
            q_c_out,
            q_nope,
            q_pe,
            index_q_fp8,
            index_k_out,
            index_weights_out,
            kv_c_out,
            k_pe_out,
            ql_nope,
            mqa_q,
            output,
            rope_into=rope_into,
            pregathered_kv=pregathered_kv,
            pregathered_index_k=pregathered_index_k,
            kv_kpe=kv_kpe_out,
        )
        if shards is not None:
            shards.finish_attention()
        return gemv.linear(self.o_proj, output)

    def _uk_mqa_plan(
        self, q: torch.Tensor, rope_cache: torch.Tensor
    ) -> uk_mqa.UkMqa | None:
        """The `uk_mqa` plan where it covers this step's q_b output `q`
        [rows, heads, 256]."""
        plan = self._uk_mqa.plan if self._uk_mqa is not None else None
        if plan is None or not plan.covers(q, self.W_UK_T, rope_cache):
            return None
        return plan

    def _uk_mqa_query(
        self,
        plan: uk_mqa.UkMqa,
        q: torch.Tensor,
        rope_positions: torch.Tensor,
        rope_cache: torch.Tensor,
    ) -> torch.Tensor:
        """The FP8 MQA query of `q`, bit for bit the stock bmm + `fused_q`'s."""
        return plan.run(q, self.W_UK_T, rope_positions, rope_cache, self._q_scale)

    def _uk_mqa_absorb(self, q_nope: torch.Tensor, out: torch.Tensor) -> bool:
        """`W_UK` into the BF16 query slice `out` with `uk_mqa`, bit for bit the
        stock `torch.bmm`; False (nothing launched) where it does not apply."""
        plan = self._uk_mqa.plan if self._uk_mqa is not None else None
        if plan is None or not plan.absorb_covers(q_nope, self.W_UK_T, out):
            return False
        uk_mqa.absorb(q_nope, self.W_UK_T, out)
        return True

    def _indexer_chain_applies(self, md: Any, num_tokens: int) -> bool:
        """Whether `_indexer_chain_forward` covers this step: a decode-only
        step of 1-128 rows with power-of-two KV scales, no context parallelism
        or KV connector, on the FlashInfer FP8 query or the
        FlashMLA BF16 head-padded query (e.g. NVFP4 KV)."""
        forward_context = get_forward_context()
        if (
            md is None
            or not isinstance(forward_context.attn_metadata, dict)
            or self.use_pcp
            or self.dcp_manager is not None
            or self._mxfp8_prologue
            or not self._kv_scale_is_pow2
            or self._batch_invariant_sparse
            or envs.VLLM_BATCH_INVARIANT
            or not sparse_mla.ENABLED[0]
            or getattr(md, "num_prefills", 1) != 0
            or not 1 <= num_tokens <= _CHAIN_MAX_ROWS
            or not 1 <= md.num_actual_tokens <= num_tokens
            or md.num_decode_tokens != md.num_actual_tokens
            or get_generic_kvp() is not None
            or self.hisparse_cache is not None
            # Its side-stream work is joined by later slots of the same graph;
            # a piecewise (breakable) graph ends segments in between.
            or forward_context.cudagraph_runtime_mode == CUDAGraphMode.PIECEWISE
        ):
            return False
        if self._fp8_query:
            if self._padded_query or not isinstance(self.impl, FlashInferMLASparseImpl):
                return False
        elif not self._padded_query_chain(md, num_tokens):
            return False
        indexer = cast(GlmLoopIndexer, self.indexer)
        idx_md = forward_context.attn_metadata.get(indexer.k_cache.prefix)
        slot_mapping = forward_context.slot_mapping
        return (
            isinstance(idx_md, DeepseekV32IndexerMetadata)
            and idx_md.prefill is None
            and isinstance(slot_mapping, dict)
            and slot_mapping.get(self.layer_name) is not None
            and slot_mapping.get(indexer.k_cache.prefix) is not None
            and not indexer.k_cache.uses_shuffled_layout
            and self.topk_indices_buffer is not None
            and indexer.topk_tokens == sparse_mla.TOPK
        )

    def _padded_query_chain(self, md: Any, num_tokens: int) -> bool:
        """Whether the stock decode step assembles a BF16 head-padded query in
        the step cache's buffer and attends it on FlashMLA sparse (with
        `_sparse_decode` or `forward_mqa`), the query the chain then builds."""
        mode = get_forward_context().cudagraph_runtime_mode
        return (
            self._padded_query
            and isinstance(self.impl, FlashMLASparseImpl)
            and self._should_prepare_mqa_query(md, mode)
            and not self._paired_batch(md)
            and self._bf16_prefill(md) is None
            and self._query_buffer(num_tokens, md, mode) is not None
        )

    def _indexer_chain_logical(self, md: Any, kv_cache: torch.Tensor) -> bool:
        """Whether this step's sparse MLA runs `sparse_mla.decode_logical`:
        where the stock step dispatches `sparse_mla`'s kernel (up to
        `DISPATCH_SPARSE_ROWS` rows) and converts its Top-K through the index
        group. Elsewhere the step calls the stock `forward_mqa`."""
        rows = md.num_actual_tokens
        return (
            rows <= sparse_mla.DISPATCH_SPARSE_ROWS[0]
            and self.num_local_heads == sparse_mla.HEADS
            and self.kv_lora_rank + self.qk_rope_head_dim == sparse_mla.QK_DIM
            and sparse_mla.logical_covered(
                self.impl,
                kv_cache,
                cast(torch.Tensor, self.topk_indices_buffer),
                md,
                rows,
            )
            and sparse_mla.group_conversion(self.impl, md, rows) is not None
        )

    def _indexer_chain_forward(
        self,
        hidden_states: torch.Tensor,
        rope_positions: torch.Tensor,
        rope_cache: torch.Tensor,
        indexer_rope_cache: torch.Tensor,
        q_b_kernel: Any,
        wq_b_kernel: Any,
    ) -> torch.Tensor | None:
        """The decode step of a layer with its own indexer: the stock step's
        kernels, values and cache writes, rearranged around one critical path:

            main: q_a / kv_a -> q_c quant + Top-K reset -> wq_b -> indexer
                  query RoPE / quant -> logits -> Top-K -> sparse MLA over the
                  logical Top-K -> W_UV -> o_proj
            side: index key / gates (beside q_a / kv_a) -> index-K and MLA
                  cache rows -> q_b -> W_UK -> MQA query RoPE / quant

        Where the stock step runs `sparse_mla`'s sparse kernel, this one maps
        the logical Top-K through the block table in its index load (the same
        cache rows as the physical ids), and the index group's physical ids
        for its shared layers are converted on the group's stream after it,
        joined by those layers' own waits; elsewhere the stock `forward_mqa`
        converts and attends. None (nothing launched) where the stock step
        must run."""
        num_tokens = hidden_states.shape[0]
        md, _, kv_cache, _ = get_attention_context(self.layer_name)
        if not self._indexer_chain_applies(md, num_tokens):
            return None
        logical = self._fp8_query and self._indexer_chain_logical(md, kv_cache)
        indexer = cast(GlmLoopIndexer, self.indexer)
        impl = cast(FlashInferMLASparseImpl, self.impl)
        slot_mapping = cast(dict, get_forward_context().slot_mapping)
        mla_slot = slot_mapping[self.layer_name]
        indexer_slot = slot_mapping[indexer.k_cache.prefix]
        topk_buffer = cast(torch.Tensor, self.topk_indices_buffer)
        num_actual = md.num_actual_tokens
        impl.prepare_for_batch(md)

        main = torch.cuda.current_stream()
        side = _side_stream(hidden_states.device)
        # Index key and gates (from BF16 x) beside q_a / kv_a.
        side.wait_stream(main)
        with torch.cuda.stream(side):
            index_k, index_weights = indexer.project_keys_and_gates(hidden_states)
        qkv_lora = gemv.linear(self.fused_qkv_a_proj, hidden_states)
        q_c, kv_c, k_pe = qkv_lora.split(
            [self.q_lora_rank, self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )
        kv_c_out = torch.empty_like(kv_c)
        k_pe_out = torch.empty_like(k_pe)
        q_c_mx = (
            ll_mxfp8.MX_INPUTS[0]
            and num_tokens <= ll_mxfp8.MX_INPUT_ROWS
            and all(
                (mx := gemv.mx_plan(linear)) is not None and mx.handles(num_tokens)
                for linear in (self.q_b_proj, indexer.wq_b)
            )
        )

        def norm_rope(part: str) -> tuple[torch.Tensor, torch.Tensor]:
            return norm_rope_quant(
                rope_positions,
                q_c,
                self.q_a_layernorm.weight,
                self.q_a_layernorm.variance_epsilon,
                kv_c,
                self.kv_a_layernorm.weight,
                self.kv_a_layernorm.variance_epsilon,
                k_pe,
                rope_cache,
                topk_buffer,
                kv_c_out,
                k_pe_out,
                kv_cache,
                mla_slot,
                index_k=index_k,
                index_k_layer_norm_w=indexer.k_norm.weight,
                index_k_layer_norm_bias=indexer.k_norm.bias,
                index_k_layer_norm_eps=indexer.k_norm.eps,
                index_k_rope_cos_sin_cache=indexer_rope_cache,
                indexer_k_cache=indexer.k_cache.kv_cache,
                indexer_slot_mapping=indexer_slot,
                indexer_cache_shuffled=False,
                index_rope_interleave=self._index_rope_interleave,
                mla_kv_cache_dtype=self.kv_cache_dtype,
                mla_k_scale=self._k_scale,
                part=part,
                kv_scale_is_pow2=self._kv_scale_is_pow2,
                q_bf16=False,
                q_mx=q_c_mx,
            )

        # Index-K and MLA cache rows (side); q_c quant and the Top-K reset
        # (main; its programs read no index key).
        side.wait_stream(main)
        with torch.cuda.stream(side):
            norm_rope("kv")
            rows_ready = torch.cuda.Event()
            rows_ready.record(side)
        q_c_out, q_scale = norm_rope("q")
        # The BF16 head-padded query (FlashMLA sparse), else the FP8 one.
        padded = not self._fp8_query
        heads, rank = self.num_local_heads, self.kv_lora_rank
        # The MQA query (side), as the stock step computes it.
        side.wait_stream(main)
        with torch.cuda.stream(side):
            q = gemv.prequant_linear(self.q_b_proj, q_b_kernel, q_c_out, q_scale)
            q = q.view(-1, self.num_local_heads, self.qk_head_dim)
            q_nope, q_pe = q.split(
                [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1
            )
            if padded:
                mqa_q = cast(
                    torch.Tensor,
                    self._query_buffer(
                        num_tokens, md, get_forward_context().cudagraph_runtime_mode
                    ),
                )
                fused_q_into(
                    rope_positions,
                    q_pe,
                    rope_cache,
                    mqa_q[:, :heads, rank:],
                    None,
                    None,
                    None,
                    0.0,
                    self._index_rope_interleave,
                )
                self._absorb_uk(q_nope, mqa_q[:, :heads, :rank])
            elif (uk_plan := self._uk_mqa_plan(q, rope_cache)) is not None:
                mqa_q = self._uk_mqa_query(uk_plan, q, rope_positions, rope_cache)
            else:
                ql_nope = torch.bmm(q_nope.transpose(0, 1), self.W_UK_T).transpose(0, 1)
                _, _, mqa_q = fused_q(
                    rope_positions,
                    q_pe,
                    rope_cache,
                    None,
                    None,
                    ql_nope,
                    self._q_scale,
                    None,
                    0.0,
                    0.0,
                    has_indexer=False,
                    index_rope_interleave=self._index_rope_interleave,
                    quantize_mqa=True,
                )
            query_ready = torch.cuda.Event()
            query_ready.record(side)
        # The indexer query (main): `fused_q`'s indexer half, beside a
        # discarded 4-head MQA RoPE.
        index_q = gemv.prequant_linear(indexer.wq_b, wq_b_kernel, q_c_out, q_scale)
        index_q = index_q.view(-1, indexer.n_head, indexer.head_dim)
        main.wait_event(rows_ready)
        dummy = self._indexer_chain_q_pe[:num_tokens]
        if padded:
            # The stock step's `fused_q_into` (same weights scale), its MQA
            # RoPE half on the zero dummy.
            index_q_fp8, index_weights_out = fused_q_into(
                rope_positions,
                dummy,
                rope_cache,
                self._indexer_chain_rope_out[:num_tokens],
                index_q,
                indexer_rope_cache,
                index_weights,
                indexer.softmax_scale * indexer.n_head**-0.5,
                self._index_rope_interleave,
            )
            assert index_q_fp8 is not None and index_weights_out is not None
        else:
            index_q_fp8, index_weights_out, _ = fused_q(
                rope_positions,
                dummy,
                rope_cache,
                index_q,
                indexer_rope_cache,
                dummy,
                self._q_scale,
                index_weights,
                indexer.softmax_scale,
                indexer.n_head**-0.5,
                has_indexer=True,
                index_rope_interleave=self._index_rope_interleave,
                quantize_mqa=False,
            )
        # Allocated on one stream, used on the other.
        for produced in (index_k, index_weights):
            produced.record_stream(main)
        if not padded:
            mqa_q.record_stream(main)
        for produced in (qkv_lora, kv_c_out, k_pe_out, q_c_out, q_scale):
            produced.record_stream(side)
        # Logits and Top-K (main), as the stock step runs them.
        sparse_attn_indexer(
            q_c_out,
            indexer.k_cache.prefix,
            indexer.k_cache.kv_cache,
            index_q_fp8,
            None,
            None,
            index_weights_out,
            indexer.quant_block_size,
            indexer.scale_fmt,
            indexer.topk_tokens,
            indexer.head_dim,
            indexer.max_model_len,
            indexer.max_total_seq_len,
            topk_buffer,
            skip_k_cache_insert=True,
            use_pcp=False,
            pcp_shard_decode_requests=False,
            dense_mha_metadata_layer_name=self._dense_mha_metadata_layer_name,
            dcp_rank=0,
            dcp_world_size=1,
            cp_kv_cache_interleave_size=(
                self._vllm_config.parallel_config.cp_kv_cache_interleave_size
            ),
            skip_topk_buffer_clear=True,
            topk_backend=indexer.indexer_op.topk_backend,
            logits_dtype=indexer.indexer_op.logits_dtype,
        )
        impl.record_logical_topk_ready()
        topk = topk_buffer[:num_actual]
        if self._fp8_kv_needs_view:
            kv_cache = kv_cache.view(current_platform.fp8_dtype())
        main.wait_event(query_ready)
        if padded:
            # FlashMLA sparse over the head-padded query, as the stock step
            # (`_sparse_indexer_and_attn`) attends a decode-only batch.
            flashmla = cast(FlashMLASparseImpl, self.impl)
            decoded = (
                None
                if self._flashmla_decode
                and self._graph_only_query
                and not self._rows_mode()
                else _sparse_decode(
                    flashmla,
                    mqa_q,
                    cast(FlashMLASparseMetadata, md),
                    [
                        (
                            kv_cache,
                            cast(torch.Tensor, flashmla.topk_indices_buffer)[
                                :num_actual
                            ],
                            md,
                            True,
                            self.layer_name,
                        )
                    ],
                    getattr(self, "loop_kv_shards", None),
                    kv_scale_is_pow2=self._kv_scale_is_pow2,
                )
            )
            if decoded is None:
                decoded, _ = flashmla.forward_mqa(
                    mqa_q[:num_actual], kv_cache, md, self
                )
            output = torch.empty(
                (num_tokens, self.num_local_heads * self.v_head_dim),
                dtype=hidden_states.dtype,
                device=hidden_states.device,
            )
            self._project_values(decoded, output, num_actual)
            return gemv.linear(self.o_proj, output)
        group = None
        if logical:
            attn_out = sparse_mla.decode_logical(
                impl, self, mqa_q[:num_actual], kv_cache, topk, md
            )
            assert attn_out is not None
            # The shared layers' physical ids, converted after this layer's
            # sparse kernel (beside W_UV and o_proj, not competing with it).
            group = sparse_mla.group_conversion(impl, md, num_actual)
            assert group is not None
            attended = torch.Event()
            attended.record(main)
            _, block_stride_rows = flat_kv_row_view(
                kv_cache.view(torch.float8_e4m3fn), md.block_size
            )
            sparse_mla.convert_group_topk(group, topk, md, block_stride_rows, attended)
        else:
            attn_out, group = self._nvfp4_one_bank(mqa_q, kv_cache, topk, md)
            if attn_out is None:
                with sparse_mla.single_bank():
                    attn_out, _ = impl.forward_mqa(
                        mqa_q[:num_actual], kv_cache, md, self
                    )
        output = torch.empty(
            (num_tokens, self.num_local_heads * self.v_head_dim),
            dtype=hidden_states.dtype,
            device=hidden_states.device,
        )
        # W_UV as the stock step runs it (the same bits as o_proj's operand).
        heads = self.num_local_heads
        # `sparse_decode`'s latent is head-padded at 8 heads.
        latent = attn_out.view(num_actual, -1, self.kv_lora_rank)[:, :heads]
        if not self._uv_into_o_proj(latent, output):
            torch.bmm(
                latent.transpose(0, 1),
                self.W_UV,
                out=output[:num_actual]
                .view(num_actual, heads, self.v_head_dim)
                .transpose(0, 1),
            )
        out = gemv.linear(self.o_proj, output)
        if group is not None and group.num_layers <= 1:
            # No shared layer of this group waits on the conversion: join it.
            main.wait_event(group.physical_topk_ready)
        return out

    @eager_break_during_capture
    def _mqa_and_values(self, mqa: torch.Tensor, output: torch.Tensor) -> bool:
        """The one-bank decode attention of a fused-prologue step and its `W_UV`
        on the head MMA (which can hand `o_proj` its FP8 codes), in place of the
        stock step's `torch.bmm`. False where the stock step must run (a KV
        connector): it then runs `_sparse_indexer_and_attn`."""
        attn_metadata, _, kv_cache, _ = get_attention_context(self.layer_name)
        if attn_metadata is None or get_generic_kvp() is not None:
            return False
        self.impl.record_logical_topk_ready()  # type: ignore[attr-defined]
        num_actual = attn_metadata.num_actual_tokens
        if num_actual == 0:
            output.zero_()
            return True
        if self._fp8_kv_needs_view:
            kv_cache = kv_cache.view(current_platform.fp8_dtype())
        attn_out, _ = self.impl.forward_mqa(  # type: ignore[attr-defined]
            mqa[:num_actual], kv_cache, attn_metadata, self
        )
        self._project_values(attn_out, output, num_actual)
        return True

    def _rows_mode(self) -> bool:
        shards = getattr(self, "loop_kv_shards", None)
        return shards is not None and shards.row_mode

    def row_transfer_ready(self, md: Any) -> bool:
        """Whether this layer attends a step's batch through `sparse_decode`
        over a head-padded query, so TP-owned KV can arrive as rows."""
        buffer = (
            None
            if self.loop_step_cache is None
            else (self.loop_step_cache.query_buffer)
        )
        return (
            self._q_c_kernels is not None
            and self._padded_query
            and buffer is not None
            and 0 < md.num_actual_tokens <= buffer.shape[0]
            and _sparse_decode_applies(cast(FlashMLASparseImpl, self.impl), md)
        )

    def row_transfer_width(self) -> int:
        """KV rows each token reads per step across this layer's banks."""
        topk = cast(FlashMLASparseImpl, self.impl).topk_indices_buffer
        assert topk is not None
        return topk.shape[-1]

    def _paired_batch(self, md: Any) -> bool:
        return (
            self._pairs_prefill
            and md is not None
            and not self._use_sparse_mha(md)
            and self._bf16_prefill(cast(FlashMLASparseMetadata, md)) is not None
        )

    def _absorbed_mqa_query(
        self,
        impl: FlashMLASparseImpl,
        q_nope: torch.Tensor,
        rope_into: Callable[[torch.Tensor], None],
    ) -> torch.Tensor:
        """`_concat_mqa_query` of `q_nope @ W_UK`, with the product and
        the RoPE'd `q_pe` (from `rope_into`) written into the query."""
        q_concat_buffer, *_ = current_workspace_manager().get_simultaneous(
            *impl.workspace_specs
        )
        q = q_concat_buffer[: q_nope.shape[0]]
        rank = self.kv_lora_rank
        torch.bmm(
            q_nope.transpose(0, 1), self.W_UK_T, out=q[..., :rank].transpose(0, 1)
        )
        rope_into(q[..., rank:])
        return q

    @staticmethod
    def _concat_mqa_query(
        impl: FlashMLASparseImpl, ql_nope: torch.Tensor, q_pe: torch.Tensor
    ) -> torch.Tensor:
        q_concat_buffer, *_ = current_workspace_manager().get_simultaneous(
            *impl.workspace_specs
        )
        q = q_concat_buffer[: ql_nope.shape[0]]
        ops.concat_mla_q(ql_nope, q_pe, q)
        return q

    def _query_buffer(
        self, num_tokens: int, md: Any, runtime_mode: CUDAGraphMode
    ) -> torch.Tensor | None:
        """Where the MLA query is assembled: the head-padded buffer, or, for
        an eager batch whose heads need no padding (or prefill rows are packed),
        just the real heads, eliminating `concat_mla_q`."""
        if not self._padded_query:
            return None
        is_eager = (
            md is not None
            and runtime_mode == CUDAGraphMode.NONE
            and not torch.cuda.is_current_stream_capturing()
        )
        impl = cast(FlashMLASparseImpl, self.impl)
        if is_eager and (
            self.num_local_heads >= impl.prefill_padding
            or (
                (prefill := self._bf16_prefill(cast(FlashMLASparseMetadata, md)))
                is not None
                and prefill.pack
            )
        ):
            return torch.empty(
                (
                    num_tokens,
                    self.num_local_heads,
                    impl.q_head_size,
                ),
                dtype=torch.bfloat16,
                device=self.W_UK_T.device,
            )
        if self._graph_only_query and not (
            runtime_mode == CUDAGraphMode.FULL
            or torch.cuda.is_current_stream_capturing()
            or self._rows_mode()
        ):
            return None
        buffer = cast(GlmLoopStepCache, self.loop_step_cache).query_buffer
        assert buffer is not None
        return buffer[:num_tokens] if num_tokens <= buffer.shape[0] else None

    def _use_sparse_mha(self, attn_metadata: Any) -> bool:
        # Always run absorbed sparse MQA (no dense/masked MHA prefill shortcut).
        return False

    @eager_break_during_capture
    def _sparse_indexer_and_attn(
        self,
        positions: torch.Tensor,
        q_c: torch.Tensor,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        index_q_fp8: torch.Tensor | None,
        index_k: torch.Tensor | None,
        index_weights_out: torch.Tensor | None,
        kv_c: torch.Tensor | None,
        k_pe: torch.Tensor | None,
        ql_nope: torch.Tensor,
        mqa_q: torch.Tensor | None,
        output: torch.Tensor,
        rope_into: Callable[[torch.Tensor], None] | None = None,
        pregathered_kv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        pregathered_index_k: tuple[torch.Tensor, torch.Tensor] | None = None,
        kv_kpe: torch.Tensor | None = None,
    ) -> None:
        """`mqa_q is None`: `ql_nope` is the full head-padded MLA query.
        With `rope_into`, `ql_nope` is still `q_nope` (before `W_UK`)
        and `rope_into` writes the RoPE'd `q_pe` into a query slice."""
        args = (positions, q_c, q_nope, q_pe, index_q_fp8, index_k, index_weights_out)
        attn_metadata, _, kv_cache, layer_slot_mapping = get_attention_context(
            self.layer_name
        )
        flashinfer = (
            self.impl if isinstance(self.impl, FlashInferMLASparseImpl) else None
        )
        if attn_metadata is None and flashinfer is not None:
            # GlmLoop bypasses MLAAttention.forward during profile_run, so
            # pre-plan prims_ts / NVFP4 workspaces here before CUDA graph capture.
            flashinfer.reserve_workspace()
        paired = mqa_q is not None and self._paired_batch(attn_metadata)
        assert paired or rope_into is None
        use_flashinfer_direct = flashinfer is not None and not flashinfer.use_shardq
        if (
            mqa_q is not None
            and not paired
            and pregathered_kv is None
            and self._kv_scale_is_pow2
            and not use_flashinfer_direct
        ):
            if sparse_mla.ENABLED[0] and flashinfer is not None:
                sparse_mla.install(flashinfer)
                with sparse_mla.single_bank():
                    _stock_sparse_indexer_and_attn(
                        self, *args, kv_c, k_pe, ql_nope, mqa_q, output
                    )
                return
            _stock_sparse_indexer_and_attn(
                self, *args, kv_c, k_pe, ql_nope, mqa_q, output
            )
            return

        self._run_indexer(
            q_c,
            index_q_fp8,
            index_k,
            index_weights_out,
            pregathered_index_k=pregathered_index_k,
        )
        common_impl = cast(SparseMLACommonImpl[Any], self.impl)
        common_impl.record_logical_topk_ready()
        generic_kvp = get_generic_kvp()
        if generic_kvp is not None:
            generic_kvp.acquire(self.layer_name)
        if attn_metadata is None:
            output.zero_()
            if generic_kvp is not None:
                generic_kvp.release(self.layer_name)
            return
        common_impl.prepare_for_batch(attn_metadata)
        if self.use_pcp:
            if pregathered_kv is not None:
                kv_for_cache, kpe_for_cache, cache_slot_mapping = pregathered_kv
            else:
                if kv_kpe is not None:
                    kv_src = kv_kpe[:, : self.kv_lora_rank]
                    kpe_src = kv_kpe[:, self.kv_lora_rank :]
                else:
                    assert kv_c is not None and k_pe is not None
                    kv_src, kpe_src = kv_c, k_pe
                kv_for_cache, kpe_for_cache, cache_slot_mapping = (
                    maybe_gather_mla_latent_cache_inputs(
                        kv_src,
                        kpe_src.unsqueeze(1),
                        layer_slot_mapping,
                        attn_metadata.num_decode_tokens,
                        True,
                        pcp_shard_decode_requests=self.pcp_shard_decode_requests,
                    )
                )
            common_impl.do_kv_cache_update(
                kv_for_cache,
                kpe_for_cache,
                kv_cache,
                cache_slot_mapping,
                self.kv_cache_dtype,
                self._k_scale,
                self._k_scale_float == 1.0
                and self.kv_cache_dtype in ("fp8", "fp8_e4m3", "fp8_e5m2"),
            )
        num_actual = attn_metadata.num_actual_tokens
        if num_actual == 0:
            output.zero_()
            if generic_kvp is not None:
                generic_kvp.release(self.layer_name)
            return
        if flashinfer is not None:
            assert mqa_q is not None and mqa_q.dtype == torch.float8_e4m3fn, (
                None if mqa_q is None else mqa_q.dtype
            )
            attn_out, group = self._nvfp4_one_bank(
                mqa_q,
                kv_cache,
                cast(torch.Tensor, flashinfer.topk_indices_buffer)[:num_actual],
                attn_metadata,
            )
            if attn_out is None and sparse_mla.ENABLED[0]:
                sparse_mla.install(flashinfer)
                with sparse_mla.single_bank():
                    attn_out, _ = flashinfer.forward_mqa(
                        mqa_q[:num_actual], kv_cache, attn_metadata, self
                    )
            elif attn_out is None:
                attn_out, _ = flashinfer.forward_mqa(
                    mqa_q[:num_actual], kv_cache, attn_metadata, self
                )
            self._project_values(attn_out, output, num_actual)
            if group is not None and group.num_layers <= 1:
                torch.cuda.current_stream().wait_event(group.physical_topk_ready)
            if self.use_pcp and num_actual < output.shape[0]:
                output[num_actual:].zero_()
            if generic_kvp is not None:
                generic_kvp.release(self.layer_name)
            return
        impl = cast(FlashMLASparseImpl, self.impl)
        attn_metadata = cast(FlashMLASparseMetadata, attn_metadata)
        assert impl.topk_indices_buffer is not None
        if self._batch_invariant_sparse:
            assert mqa_q is not None
            self._attend_invariant_rows(
                impl,
                q_nope,
                mqa_q,
                [
                    (
                        kv_cache,
                        impl.topk_indices_buffer,
                        attn_metadata,
                        True,
                        self.layer_name,
                    )
                ],
                output,
                num_actual,
            )
            return
        if rope_into is not None:
            ql_nope = self._absorbed_mqa_query(impl, ql_nope[:num_actual], rope_into)
        elif mqa_q is not None:
            ql_nope = self._concat_mqa_query(
                impl, ql_nope[:num_actual], mqa_q[:num_actual]
            )
        # FlashMLA beats sparse_decode on one bank with all heads.
        decoded = (
            None
            if self._flashmla_decode
            and self._graph_only_query
            and not self._rows_mode()
            else _sparse_decode(
                impl,
                ql_nope,
                attn_metadata,
                [
                    (
                        kv_cache,
                        impl.topk_indices_buffer[:num_actual],
                        attn_metadata,
                        True,
                        self.layer_name,
                    )
                ],
                getattr(self, "loop_kv_shards", None),
                kv_scale_is_pow2=self._kv_scale_is_pow2,
            )
        )
        if decoded is not None:
            self._project_values(decoded, output, num_actual)
            if self.use_pcp and num_actual < output.shape[0]:
                output[num_actual:].zero_()
            if generic_kvp is not None:
                generic_kvp.release(self.layer_name)
            return
        # Keep query preparation and DSA dispatch the same; only switch the
        # kernel that consumes the already computed Top-K.
        prefill = self._bf16_prefill(attn_metadata)
        if prefill is not None and self._prefill_bank is not None:
            assert impl.topk_indices_buffer is not None
            if self.indexer is not None and not self.skip_topk:
                prefill.invalidate(impl.topk_indices_buffer)
            attn_out, _ = prefill.attend(
                impl,
                self._prefill_bank,
                ql_nope[:num_actual],
                kv_cache,
                impl.topk_indices_buffer[:num_actual],
                attn_metadata,
                via_index_group=True,
                kv_scale_is_pow2=self._kv_scale_is_pow2,
            )
        elif not self._kv_scale_is_pow2 and not (
            self._flashmla_decode and attn_metadata.num_prefills == 0
        ):
            attn_out, _ = _continuous_fp8_bank(
                impl,
                ql_nope[:num_actual],
                kv_cache,
                impl.topk_indices_buffer[:num_actual],
                attn_metadata,
            )
        else:
            attn_out, _ = impl.forward_mqa(
                ql_nope[:num_actual], kv_cache, attn_metadata, self
            )
        self._project_values(attn_out, output, num_actual)
        if self.use_pcp and num_actual < output.shape[0]:
            output[num_actual:].zero_()
        if generic_kvp is not None:
            generic_kvp.release(self.layer_name)

    def _attend_invariant_rows(
        self,
        impl: FlashMLASparseImpl,
        q_nope: torch.Tensor,
        rotated_q_pe: torch.Tensor,
        banks: list[_SparseBank],
        output: torch.Tensor,
        num_actual: int,
    ) -> None:
        """Use one reduction order per row, independent of the MLA batch split."""
        rank = self.kv_lora_rank
        for start in range(0, num_actual, _BATCH_INVARIANT_ATTENTION_CHUNK):
            count = min(num_actual - start, _BATCH_INVARIANT_ATTENTION_CHUNK)
            rows = slice(start, start + count)
            q = q_nope.new_empty((count, impl.num_heads, impl.q_head_size))
            torch.bmm(
                q_nope[rows].transpose(0, 1),
                self.W_UK_T,
                out=q[..., :rank].transpose(0, 1),
            )
            q[..., rank:].copy_(rotated_q_pe[rows])
            latent, _ = _run_sparse_attention(
                impl, q, banks, None, self._kv_scale_is_pow2, row_start=start
            )
            self._project_values(latent, output[rows], count)

    def _run_indexer(
        self,
        q_c: torch.Tensor,
        index_q_fp8: torch.Tensor | None,
        index_k: torch.Tensor | None,
        index_weights_out: torch.Tensor | None,
        pregathered_index_k: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> None:
        if self.indexer is None or self.skip_topk:
            return
        assert index_q_fp8 is not None and index_weights_out is not None
        skip_insert = not self.use_pcp
        k_arg = index_k if self.use_pcp else None
        if pregathered_index_k is not None:
            if (generic_kvp := get_generic_kvp()) is not None:
                generic_kvp.acquire(self.indexer.k_cache.prefix)
            g_ik, g_islot = pregathered_index_k
            assert self.indexer.scale_fmt is not None
            ops.indexer_k_quant_and_cache(
                g_ik,
                self.indexer.k_cache.kv_cache,
                g_islot,
                self.indexer.quant_block_size,
                "mxfp8" if mqa_logits_use_mx_scales() else self.indexer.scale_fmt,
            )
            skip_insert = True
            k_arg = None
        parallel_config = self._vllm_config.parallel_config
        sparse_attn_indexer(
            q_c,
            self.indexer.k_cache.prefix,
            self.indexer.k_cache.kv_cache,
            index_q_fp8,
            None,
            k_arg,
            index_weights_out,
            self.indexer.quant_block_size,
            self.indexer.scale_fmt,
            self.indexer.topk_tokens,
            self.indexer.head_dim,
            self.indexer.max_model_len,
            self.indexer.max_total_seq_len,
            self.topk_indices_buffer,
            skip_k_cache_insert=skip_insert,
            use_pcp=self.use_pcp,
            pcp_shard_decode_requests=self.pcp_shard_decode_requests,
            dense_mha_metadata_layer_name=self._dense_mha_metadata_layer_name,
            dcp_rank=(
                self.dcp_manager.group.rank_in_group
                if self.dcp_manager is not None
                else 0
            ),
            dcp_world_size=parallel_config.decode_context_parallel_size,
            cp_kv_cache_interleave_size=parallel_config.cp_kv_cache_interleave_size,
            skip_topk_buffer_clear=True,
            topk_backend=self.indexer.indexer_op.topk_backend,
            logits_dtype=self.indexer.indexer_op.logits_dtype,
        )

    def _absorb_uk(self, q_nope: torch.Tensor, out: torch.Tensor) -> None:
        """`W_UK` into the query slice `out` with the stock decode step's
        kernel choice (not batch-invariant)."""
        fp8_heads = self._fp8_heads()
        if fp8_heads is not None and head_mma.supported(q_nope):
            head_mma.uk(fp8_heads, q_nope, out)
        elif self._head_weights() and gemv.head_matmul_supported(q_nope, self.W_UK_T):
            gemv.head_matmul(q_nope, self.W_UK_T, out)
        elif not self._uk_mqa_absorb(q_nope, out):
            torch.bmm(q_nope.transpose(0, 1), self.W_UK_T, out=out.transpose(0, 1))

    def _nvfp4_banks(
        self, q: torch.Tensor, banks: list[_SparseBank], num_actual: int
    ) -> torch.Tensor | None:
        """The latent of one softmax over the `nvfp4_ds_mla` `banks` of a
        decode-only step with `sparse_decode` on the FP8 query, at 16 heads per
        rank or 8 (TP8, read unpadded), or None. FlashInfer's prims_ts splits
        two banks in two calls and a merge, and takes 2.2x as long at 8 heads; one
        bank at 16 heads stays on it (9.6 vs 11 us at 16 rows)."""
        impl = cast(FlashInferMLASparseImpl, self.impl)
        heads = impl.num_heads
        if not (
            self.kv_cache_dtype == "nvfp4_ds_mla"
            and (
                heads == DECODE_HEADS // 2
                or (len(banks) == 2 and heads % DECODE_HEADS == 0)
            )
            and impl.kv_lora_rank == 512
            and q.dtype == torch.float8_e4m3fn
            and q.shape[-1] == 576
            and all(md.num_decode_tokens == num_actual for _, _, md, _, _ in banks)
            and getattr(self, "loop_kv_shards", None) is None
            and current_platform.is_device_capability_family(100)
            and not envs.VLLM_BATCH_INVARIANT
        ):
            return None
        scale = impl.scale * self._q_scale_float * self._k_scale_float
        out, _ = _run_sparse_attention(
            cast(Any, impl), q[:num_actual], banks, None, True, scale=scale
        )
        return out

    def _nvfp4_one_bank(
        self, q: torch.Tensor, kv_cache: torch.Tensor, topk: torch.Tensor, md: Any
    ) -> tuple[torch.Tensor | None, Any]:
        """`_nvfp4_banks` over the layer's own bank on the logical Top-K. An
        index leader also runs the group's physical Top-K conversion (which
        FlashInfer's `forward_mqa` would run, for shared layers still on it),
        or returns `(None, None)` where that cannot be scheduled here. Returns
        the latent and the group, which the caller joins if no shared layer
        waits on it."""
        num_actual = topk.shape[0]
        if getattr(md, "topk_start", 0):
            return None, None
        if getattr(self.impl, "index_group_index", 0):
            # A shared layer: the leader's logical Top-K, mapped in the kernel.
            out = self._nvfp4_banks(
                q, [(kv_cache, topk, md, True, self.layer_name)], num_actual
            )
            group = cast(Any, self.impl).index_group
            ready = getattr(group, "physical_topk_ready", None)
            if (
                out is not None
                and ready is not None
                and num_actual <= group.physical_topk_indices.shape[0]
            ):
                # Joins the leader's conversion as the stock shared layer does.
                # Above the group's workspace rows, no step records it.
                torch.cuda.current_stream().wait_event(ready)
            return out, None
        group = sparse_mla.group_conversion(self.impl, md, num_actual)
        if group is None and getattr(self.impl, "index_group", None) is not None:
            return None, None
        out = self._nvfp4_banks(
            q, [(kv_cache, topk, md, True, self.layer_name)], num_actual
        )
        if out is None or group is None:
            return out, None
        attended = torch.Event()
        attended.record(torch.cuda.current_stream())
        _, block_stride_rows = flat_kv_row_view(
            kv_cache.view(torch.uint8), md.block_size
        )
        sparse_mla.convert_group_topk(group, topk, md, block_stride_rows, attended)
        return out, group

    def _project_values(
        self, attn_out: torch.Tensor, output: torch.Tensor, num_actual: int
    ) -> None:
        """`W_UV` over the real heads of a possibly head-padded latent."""
        heads = self.num_local_heads
        x = attn_out[:num_actual, :heads]
        if envs.VLLM_BATCH_INVARIANT:
            # The kernels below are picked by the token count.
            out = output[:num_actual].view(num_actual, heads, self.v_head_dim)
            torch.bmm(x.transpose(0, 1), self.W_UV, out=out.transpose(0, 1))
            return
        fp8_heads = self._fp8_heads()
        rows = output.shape[0]
        mma_values = fp8_heads is not None and head_mma.supported(x)
        if (
            mma_values
            and self._hands_codes_to_o_proj()
            and rows > gemv.Fp8Gemv.MAX_TOKENS
            and (not getattr(self, "use_pcp", False) or num_actual == rows)
            and _prequantized_kernel(self.o_proj) is not None
        ):
            # o_proj (its MMA GEMV or DeepGEMM) takes the FP8 output as is.
            # At decode sizes the head MMA is faster than `_fused_values`'
            # tcgen05 GEMM (2.2 vs 6.8 us at 4 tokens on GB300), same bits.
            assert fp8_heads is not None
            gemv.set_prequantized(output, *head_mma.uv_quant(fp8_heads, x, rows))
            return
        if self._uv_into_deepgemm(x, output, num_actual):
            return
        if self._fused_values(x, output):
            return
        out = output[:num_actual].view(num_actual, heads, self.v_head_dim)
        if mma_values:
            assert fp8_heads is not None
            head_mma.uv(fp8_heads, x, out)
            return
        w_uv = cast(torch.Tensor, self.W_UV)
        # At two tokens the per-head GEMV is slower than cuBLAS for W_UV.
        if (
            num_actual == 1
            and self._head_weights()
            and gemv.head_matmul_supported(x, w_uv)
        ):
            gemv.head_matmul(x, w_uv, out)
        elif not self._uv_into_o_proj(x, output):
            torch.bmm(x.transpose(0, 1), w_uv, out=out.transpose(0, 1))

    def _uv_into_o_proj(self, x: torch.Tensor, output: torch.Tensor) -> bool:
        """`torch.bmm(x, W_UV)` into `output` as `head_mma.uv_mx` (the same
        bits) that also writes `o_proj`'s low-latency MXFP8 operand (the codes
        and scales the GEMM's quantize kernel would make) and hands it to the
        next `gemv.linear` of `output` (`o_proj`), which then skips that
        kernel. False (nothing launched) where `o_proj` would not take it."""
        if not self._uv_mx or envs.VLLM_BATCH_INVARIANT:
            return False
        rows = output.shape[0]
        mx = gemv.mx_plan(self.o_proj)
        if (
            mx is None
            or not mx.handles(rows)
            or not self._hands_codes_to_o_proj()
            or output.dim() != 2
            or output.dtype != torch.bfloat16
            or not output.is_contiguous()
            or not self._head_weights()
            or output.shape[1] != x.shape[1] * self.W_UV.shape[2]
            or not head_mma.uv_mx_supported(x, self.W_UV, rows)
        ):
            return False
        codes, scales = head_mma.uv_mx(
            self._uv_bf16_weights(), x, self.W_UV.shape[2], rows, output
        )
        gemv.set_prequantized(output, codes, scales, mx=True)
        return True

    def _uv_into_deepgemm(
        self, x: torch.Tensor, output: torch.Tensor, num_actual: int
    ) -> bool:
        """Past the low-latency GEMM's rows (33-128), `W_UV` as `head_mma.uv_dg`
        into `o_proj`'s DeepGEMM operand: the codes and scales `uv_quant`
        (`_fused_values`) or `torch.bmm` plus DeepGEMM's quantize make, in
        fewer us. False (nothing launched) where it does not apply."""
        if not self._uv_mx or envs.VLLM_BATCH_INVARIANT:
            return False
        rows = output.shape[0]
        mx = gemv.mx_plan(self.o_proj)
        if (
            (mx is not None and mx.handles(rows))
            or not self._hands_codes_to_o_proj()
            or (getattr(self, "use_pcp", False) and num_actual != rows)
            or _prequantized_kernel(self.o_proj) is None
            or output.dim() != 2
            or output.dtype != torch.bfloat16
            or not output.is_contiguous()
            or not self._head_weights()
            or output.shape[1] != x.shape[1] * self.W_UV.shape[2]
            or not head_mma.uv_dg_supported(x, self.W_UV, rows)
        ):
            return False
        codes, scales = head_mma.uv_dg(
            self._uv_bf16_weights(), x, self.W_UV.shape[2], rows
        )
        gemv.set_prequantized(output, codes, scales)
        return True

    def _uv_bf16_weights(self) -> torch.Tensor:
        """`W_UV` packed for `head_mma.uv_mx` (shared by the layers sharing
        `kv_b_proj`); built after weight loading, outside graph capture."""
        cache = self.kv_b_proj.__dict__
        packed = cache.get("_glm_loop_uv_bf16")
        if packed is None:
            assert not torch.cuda.is_current_stream_capturing()
            packed = cache["_glm_loop_uv_bf16"] = head_mma.pack_uv_bf16(self.W_UV)
        return packed

    def _hands_codes_to_o_proj(self) -> bool:
        """Whether `W_UV` may hand `o_proj` its FP8 codes instead of writing
        `output`. Only when `forward` runs `o_proj` through `gemv.linear`,
        which takes them: the stock forward (e.g. on a BF16 cache) calls
        `o_proj` directly. Not in a piecewise graph: attention runs there as
        an eager segment, and the captured `o_proj` after it replays reading
        the buffer it saw at capture."""
        if self._q_c_kernels is None:
            return False
        mode = get_forward_context().cudagraph_runtime_mode
        return mode != CUDAGraphMode.PIECEWISE

    def _fused_values(
        self,
        x: torch.Tensor,
        output: torch.Tensor,
        b: torch.Tensor | None = None,
        x_lse: torch.Tensor | None = None,
        b_lse: torch.Tensor | None = None,
    ) -> bool:
        """`W_UV` of a prefill latent (or of the LSE merge of banks `x` and
        `b`) quantized for `o_proj` in one kernel; the codes go to
        `o_proj` through `gemv.set_prequantized`. False if it does not
        apply.

        Nor where `o_proj` runs the low-latency MXFP8 GEMM (decode rows,
        `ll_mxfp8.MX_INPUTS`): there the BF16 `bmm` (after `merge_banks` for
        two banks) and the GEMM's own quantize are faster than this GEMM,
        which then hands it DeepGEMM codes to re-lay out. GB300 chain, us per
        layer at 4 / 32 rows (W_UV through o_proj, cold weights): one bank
        14.1 / 15.3 -> 8.2 / 9.7, two banks 16.4 / 17.5 -> 11.0 / 12.8."""
        o_proj = gemv.mx_plan(self.o_proj)
        if (
            envs.VLLM_BATCH_INVARIANT
            or x.shape[0] <= gemv.Fp8Gemv.MAX_TOKENS
            or (
                ll_mxfp8.MX_INPUTS[0]
                and o_proj is not None
                and o_proj.handles(x.shape[0])
            )
            or not self._hands_codes_to_o_proj()
            or x.shape[0] != output.shape[0]
            or _prequantized_kernel(self.o_proj) is None
            or not self._head_weights()
            or not uv_quant.supported(x, cast(torch.Tensor, self.W_UV))
        ):
            return False
        codes, scales = uv_quant.uv_quant(
            x, cast(torch.Tensor, self.W_UV), b, x_lse, b_lse
        )
        gemv.set_prequantized(output, codes, scales)
        return True

    def process_weights_after_loading(self) -> None:
        # On an update the stock step rebinds `W_UK_T`/`W_UV` to new strided
        # views: copy them into the settled storages graphs read, kept on self.
        settled = self.__dict__.get("_glm_loop_settled_heads")
        super().process_weights_after_loading()
        if settled is not None:
            for name, storage in settled.items():
                storage.copy_(getattr(self, name))
            for name, storage in settled.items():
                weight = getattr(self, name)
                if isinstance(weight, torch.nn.Parameter):
                    weight.data = storage
                else:
                    setattr(self, name, storage)
        # Rebinding `W_UK_T`/`W_UV` frees the views a captured graph reads,
        # so settle them before any capture.
        cache = self.kv_b_proj.__dict__
        held = cache.pop("_glm_loop_fp8_heads", None)
        try:
            new = self._fp8_heads()
        finally:
            if held:  # kept for the next update, even if this one fails
                cache["_glm_loop_fp8_heads"] = held
        if held:
            # Layers sharing `kv_b_proj` share its FP8 head weights, which
            # captured graphs read: refill them in place.
            if new is None:
                raise RuntimeError(
                    "GLM Loop: the updated kv_b_proj no longer gives the FP8 "
                    "head weights captured CUDA graphs read"
                )
            held.refill(new)
        if settled is None and self._head_weights():
            self.__dict__["_glm_loop_settled_heads"] = {
                name: getattr(self, name).data for name in _HEAD_WEIGHTS
            }
        # `head_mma.uv_mx`'s packed W_UV, which captured graphs read: refill.
        packed = cache.get("_glm_loop_uv_bf16")
        if packed is not None and self._head_weights():
            packed.copy_(head_mma.pack_uv_bf16(self.W_UV))

    def _fp8_heads(self) -> head_mma.HeadWeights | None:
        """`W_UK` and `W_UV` on `kv_b_proj`'s FP8 weight (shared by the
        layers sharing `kv_b_proj`) where its dequantization is the stock
        BF16 weights; built after weight loading."""
        cache = self.kv_b_proj.__dict__
        weights = cache.get("_glm_loop_fp8_heads")
        if weights is None:
            weights = cache["_glm_loop_fp8_heads"] = self._build_fp8_heads() or False
        return cast(head_mma.HeadWeights | None, weights or None)

    def _build_fp8_heads(self) -> head_mma.HeadWeights | None:
        params = gemv._deep_gemm_weight(self.kv_b_proj)
        heads, nope, v = self.num_local_heads, self.qk_nope_head_dim, self.v_head_dim
        if not self._head_weights() or params is None:
            return None
        weight, scale = params
        n, k = weight.shape
        if (n, k) != (heads * (nope + v), self.kv_lora_rank) or nope % 64 or v % 64:
            return None
        scale = gemv.block_scales(scale, n, k)
        dequant = weight.float() * scale.repeat_interleave(128, 0)[
            :n
        ].repeat_interleave(128, 1)
        dequant = dequant.bfloat16().view(heads, nope + v, k)
        if not (
            torch.equal(dequant[:, :nope], self.W_UK_T)
            and torch.equal(dequant[:, nope:].transpose(1, 2), self.W_UV)
        ):
            logger.warning_once("kv_b_proj does not dequantize to W_UK/W_UV")
            return None
        return head_mma.HeadWeights(weight, scale, heads, nope, v)

    def _head_weights(self) -> bool:
        """Whether `W_UK_T` and `W_UV` are contiguous `[heads, k, n]`, as
        the per-head GEMV reads them. They start as strided views of the
        dequantized `kv_b_proj`; the first call (after weight loading)
        replaces both with contiguous copies, which frees that tensor."""
        if self.W_UK_T.is_contiguous() and self.W_UV.is_contiguous():
            return True
        assert not torch.cuda.is_current_stream_capturing()
        # Both are views of one tensor: copy both before rebinding either (not
        # replace_parameter, which may write into the shared storage).
        copies = {name: getattr(self, name).contiguous() for name in _HEAD_WEIGHTS}
        for name, packed in copies.items():
            weight = getattr(self, name)
            if isinstance(weight, torch.nn.Parameter):
                weight.data = packed
            else:
                setattr(self, name, packed)
        return True

    def _get_rope_inputs(
        self, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if positions.ndim == 1:
            return super()._get_rope_inputs(positions)
        if self.loop_step_cache is None:
            return self._mrope_inputs(positions)
        return self.loop_step_cache.get("mrope", lambda: self._mrope_inputs(positions))

    def _mrope_inputs(
        self, positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # The fused DSA kernels index one cos/sin row per token. Select the
        # temporal/height/width sections first, preserving their fused writes.
        cache = self.rotary_emb.cos_sin_cache[positions]
        axes = self.loop_mrope_axes[None, None, :].expand(1, positions.shape[-1], -1)
        cache = cache.gather(0, axes).squeeze(0)
        rows = torch.arange(positions.shape[-1], device=positions.device)
        return rows, cache, cache


class GlmLoopLaterCycleAttention(GlmLoopAttention):
    loop_source_layer_name: str
    loop_window_offsets: torch.Tensor
    loop_prefix_bank: SparseMLABank
    loop_window_bank: SparseMLABank

    def share_glm_loop_source(self, source: DeepseekV32Attention, window: int) -> None:
        """Adopt `source`'s MLA projections and read its KV as the prefix bank.

        This layer keeps its own MLA attention state (layer name, KV cache,
        index-group membership); only the weight-holding projections are shared.
        """
        for name in _SHARED_PROJECTIONS:
            setattr(self, name, getattr(source, name))
        # MLAAttention hands kv_b_proj to its impl at construction time.
        cast(SparseMLACommonImpl[Any], self.impl).kv_b_proj = source.kv_b_proj
        self.bind_glm_loop_source(source.layer_name, window)

    def bind_glm_loop_source(self, source_layer_name: str, window: int) -> None:
        """Read the KV cache registered as `source_layer_name` as the prefix
        bank: the paired cycle-0 slot's, or its pipeline replica."""
        topk_indices_buffer = self.topk_indices_buffer
        assert topk_indices_buffer is not None

        self.loop_source_layer_name = source_layer_name
        from vllm.models.glm_loop.common.kv_config import GlmLoopKVCacheOptions

        if GlmLoopKVCacheOptions.from_vllm_config(self._vllm_config).swa:
            self.sliding_window = window
        # Descending offsets [0, -1, ..., -(window-1)] place valid tokens at
        # the front and -1 masks at the tail when pos < window-1, matching
        # prims_ts's valid-prefix layout (attention is order-invariant).
        self.register_buffer(
            "loop_window_offsets",
            torch.arange(
                0,
                -window,
                -1,
                dtype=torch.int32,
                device=topk_indices_buffer.device,
            ),
            persistent=False,
        )
        if not self._kv_scale_is_pow2 and (
            window % DECODE_BLOCK != 0
            or topk_indices_buffer.shape[-1] + window > _MAX_CONTINUOUS_BANK_KEYS
        ):
            # Keep the two-bank decode kernel within SM100 shared memory.
            raise ValueError(
                "GLM Loop continuous FP8 KV scales require Top-K + window <= 2560 "
                "and a window divisible by 64."
            )
        # One bank per top-k width; see SparseMLABank.
        impl = cast(FlashMLASparseImpl | FlashInferMLASparseImpl, self.impl)
        self.loop_prefix_bank = impl.prepare_sparse_bank(topk_indices_buffer.shape[-1])
        self.loop_window_bank = impl.prepare_sparse_bank(window)
        # Decode steps on the FlashInfer fp8_e4m3 cache or FlashMLA's nvfp4_ds_mla
        # cache: both banks in one kernel (`glm_loop_fused_banks`).
        nvfp4 = (
            isinstance(impl, FlashMLASparseImpl)
            and self.kv_cache_dtype == "nvfp4_ds_mla"
        )
        self._fused_banks = (
            sparse_mla.fused_banks_enabled(self._vllm_config)
            and (
                nvfp4
                or (
                    isinstance(impl, FlashInferMLASparseImpl)
                    and not impl.use_prims_ts
                    and self.kv_cache_dtype in ("fp8", "fp8_e4m3")
                )
            )
            and impl.num_heads == sparse_mla.HEADS
            and topk_indices_buffer.shape[-1] == sparse_mla.TOPK
            and sparse_mla.prepare_banks(window, nvfp4)
        )

    def get_kv_cache_config(self, vllm_config) -> KVCacheLayerConfig:
        config = super().get_kv_cache_config(vllm_config)
        parallel = vllm_config.parallel_config
        if self.sliding_window is not None and (
            parallel.prefill_context_parallel_size > 1
            or parallel.decode_context_parallel_size > 1
        ):
            # Keep the small later-cycle SWA cache replicated so
            # SlidingWindowManager works under PCP and DCP while full-attention
            # cycle-0 layers stay DCP-sharded.
            config = replace(config, spec=replace(config.spec, dcp_sharded=False))
        return config

    def row_transfer_width(self) -> int:
        return super().row_transfer_width() + self.loop_window_offsets.numel()

    @staticmethod
    def _merge_rank0_window(
        dcp_rank: int,
        prefix_out: torch.Tensor,
        prefix_lse: torch.Tensor,
        window_out: torch.Tensor,
        window_lse: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Include the replicated window bank on DCP rank 0 before the
        cross-rank LSE combine so the window is counted once globally."""
        if dcp_rank != 0:
            return prefix_out.contiguous(), prefix_lse.contiguous()
        tokens, heads = prefix_lse.shape
        merged_out = torch.empty_like(prefix_out)
        merged_lse_ht = torch.empty(
            (heads, tokens), dtype=torch.float32, device=prefix_out.device
        )
        merge_attn_states(
            merged_out,
            prefix_out.contiguous(),
            prefix_lse.transpose(0, 1).contiguous(),
            window_out.contiguous(),
            window_lse.transpose(0, 1).contiguous(),
            output_lse=merged_lse_ht,
        )
        return merged_out, merged_lse_ht.transpose(0, 1).contiguous()

    def _attend_dcp_banks(
        self,
        impl: FlashMLASparseImpl,
        q: torch.Tensor,
        source_kv_cache: torch.Tensor,
        source_metadata: FlashMLASparseMetadata,
        kv_cache: torch.Tensor,
        attn_metadata: FlashMLASparseMetadata,
        num_actual: int,
    ) -> torch.Tensor:
        """Attend the DCP-sharded prefix bank and replicated window bank."""
        assert impl.topk_indices_buffer is not None
        assert self.dcp_manager is not None
        topk = impl.topk_indices_buffer[:num_actual]
        window_indices = self._step_window_indices(attn_metadata)

        if self.use_pcp:
            if impl.dcp_world_size > impl.pcp_world_size:
                q = get_tp_group().all_gather(q, dim=1)
            prefix_out, prefix_lse = impl._forward_fp8_kv_separate_prefill_decode(
                q,
                source_kv_cache,
                topk,
                source_metadata,
                return_all_lse=True,
            )
            assert prefix_lse is not None
            heads = q.shape[1]
            window = self.loop_window_offsets.numel()
            win_prefill = (
                self._bf16_prefill(attn_metadata, window, replicated=True)
                if heads >= MIN_HEADS_FOR_BF16_PREFILL
                else None
            )
            win_fn = (
                impl.forward_sparse_bank
                if win_prefill is None
                else functools.partial(win_prefill.attend, impl)
            )
            window_out, window_lse = win_fn(
                self.loop_window_bank,
                q,
                kv_cache,
                window_indices,
                attn_metadata,
                via_index_group=False,
            )
            num_decode = attn_metadata.num_decode_tokens
            if num_decode == 0:
                attn_out = merge_banks(
                    prefix_out[:num_actual, :heads],
                    prefix_lse[:num_actual, :heads],
                    window_out[:num_actual, :heads],
                    window_lse[:num_actual, :heads],
                )
                return finalize_mla_pcp_decode(attn_out, self.num_heads)
            dec_out, dec_lse = self._merge_rank0_window(
                impl.dcp_rank,
                prefix_out[:num_decode, :heads],
                prefix_lse[:num_decode, :heads],
                window_out[:num_decode, :heads],
                window_lse[:num_decode, :heads],
            )
            dec_merged = self.dcp_manager.combine(
                dec_out, dec_lse, seq_lens=None, query_start_loc=None
            )
            dec_merged = finalize_mla_pcp_decode(dec_merged, self.num_heads)
            if num_decode == num_actual:
                return dec_merged
            pref_merged = merge_banks(
                prefix_out[num_decode:num_actual, :heads],
                prefix_lse[num_decode:num_actual, :heads],
                window_out[num_decode:num_actual, :heads],
                window_lse[num_decode:num_actual, :heads],
            )
            pref_merged = finalize_mla_pcp_decode(pref_merged, self.num_heads)
            return torch.cat([dec_merged, pref_merged], dim=0)

        # DCP-only (PCP == 1, DCP > 1): gather Q heads over DCP, attend this
        # rank's prefix shard plus the replicated window on rank 0, then combine.
        assert self.dcp_manager.query_gather is not None
        q = self.dcp_manager.query_gather(q)
        heads = q.shape[1]
        if impl.kv_cache_dtype in QUANTIZED_DS_MLA_CACHE_FORMATS:
            prefix_out, prefix_lse = impl._forward_fp8_kv_mixed_batch(
                q, source_kv_cache, topk, source_metadata
            )
        else:
            prefix_out, prefix_lse = impl._forward_bf16_kv(
                q, source_kv_cache, topk, source_metadata, heads
            )
        assert prefix_lse is not None
        window_out, window_lse = impl.forward_sparse_bank(
            self.loop_window_bank,
            q,
            kv_cache,
            window_indices,
            attn_metadata,
            via_index_group=False,
        )
        merged_out, merged_lse = self._merge_rank0_window(
            impl.dcp_rank,
            prefix_out[:num_actual, :heads],
            prefix_lse[:num_actual, :heads],
            window_out[:num_actual, :heads],
            window_lse[:num_actual, :heads],
        )
        return self.dcp_manager.combine(
            merged_out, merged_lse, seq_lens=None, query_start_loc=None
        )

    @eager_break_during_capture
    def _mqa_and_values(self, mqa: torch.Tensor, output: torch.Tensor) -> bool:
        """A later-cycle slot attends two banks (its source's top-k prefix and its
        own window) in `_later_cycle_attn`, never the cycle-0 one-bank decode:
        after the fused prologue (cache rows written, FP8 query in `mqa`) the
        caller runs `_sparse_indexer_and_attn` with that query."""
        return False

    @eager_break_during_capture
    def _sparse_indexer_and_attn(
        self,
        positions: torch.Tensor,
        q_c: torch.Tensor,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        index_q_fp8: torch.Tensor | None,
        index_k: torch.Tensor | None,
        index_weights_out: torch.Tensor | None,
        kv_c: torch.Tensor | None,
        k_pe: torch.Tensor | None,
        ql_nope: torch.Tensor,
        mqa_q: torch.Tensor | None,
        output: torch.Tensor,
        rope_into: Callable[[torch.Tensor], None] | None = None,
        pregathered_kv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        pregathered_index_k: tuple[torch.Tensor, torch.Tensor] | None = None,
        kv_kpe: torch.Tensor | None = None,
    ) -> None:
        # DCP gather: wait for this layer's gathered KV cache and release it
        # after the last access, which persists its writes.
        generic_kvp = get_generic_kvp()
        if generic_kvp is not None:
            generic_kvp.acquire(self.layer_name)
        num_actual = self._later_cycle_attn(
            positions,
            q_c,
            q_nope,
            q_pe,
            index_q_fp8,
            index_k,
            index_weights_out,
            kv_c,
            k_pe,
            ql_nope,
            mqa_q,
            output,
            rope_into,
            generic_kvp,
            pregathered_kv,
            kv_kpe,
        )
        if self.use_pcp and num_actual is not None and num_actual < output.shape[0]:
            output[num_actual:].zero_()
        if generic_kvp is not None:
            generic_kvp.release(self.layer_name)

    def _later_cycle_attn(
        self,
        positions: torch.Tensor,
        q_c: torch.Tensor,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        index_q_fp8: torch.Tensor | None,
        index_k: torch.Tensor | None,
        index_weights_out: torch.Tensor | None,
        kv_c: torch.Tensor | None,
        k_pe: torch.Tensor | None,
        ql_nope: torch.Tensor,
        mqa_q: torch.Tensor | None,
        output: torch.Tensor,
        rope_into: Callable[[torch.Tensor], None] | None = None,
        generic_kvp: Any = None,
        pregathered_kv: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        kv_kpe: torch.Tensor | None = None,
    ) -> int | None:
        common_impl = cast(SparseMLACommonImpl[Any], self.impl)
        common_impl.record_logical_topk_ready()
        attn_metadata, _, kv_cache, layer_slot_mapping = get_attention_context(
            self.layer_name
        )
        if attn_metadata is None:
            if isinstance(self.impl, FlashInferMLASparseImpl):
                # GlmLoop bypasses MLAAttention.forward during profile_run, so
                # pre-plan prims_ts / NVFP4 workspaces before CUDA graph capture.
                self.impl.reserve_workspace()
            output.zero_()
            return None
        common_impl.prepare_for_batch(attn_metadata)
        if self.use_pcp:
            # The prologue skipped the cache write: every rank writes the
            # whole step's window KV, gathered over PCP.
            if pregathered_kv is not None:
                kv_for_cache, kpe_for_cache, cache_slot_mapping = pregathered_kv
            else:
                if kv_kpe is not None:
                    kv_src = kv_kpe[:, : self.kv_lora_rank]
                    kpe_src = kv_kpe[:, self.kv_lora_rank :]
                else:
                    assert kv_c is not None and k_pe is not None
                    kv_src, kpe_src = kv_c, k_pe
                kv_for_cache, kpe_for_cache, cache_slot_mapping = (
                    maybe_gather_mla_latent_cache_inputs(
                        kv_src,
                        kpe_src.unsqueeze(1),
                        layer_slot_mapping,
                        attn_metadata.num_decode_tokens,
                        True,
                        pcp_shard_decode_requests=self.pcp_shard_decode_requests,
                    )
                )
            common_impl.do_kv_cache_update(
                kv_for_cache,
                kpe_for_cache,
                kv_cache,
                cache_slot_mapping,
                self.kv_cache_dtype,
                self._k_scale,
                self._k_scale_float == 1.0
                and self.kv_cache_dtype in ("fp8", "fp8_e4m3", "fp8_e5m2"),
            )
        num_actual = attn_metadata.num_actual_tokens
        if num_actual == 0:
            output.zero_()
            return None

        source_metadata, source_layer, source_kv_cache, _ = get_attention_context(
            self.loop_source_layer_name
        )
        if generic_kvp is not None and self.layer_name in generic_kvp.anchor_caches:
            # The gathered anchor, shaped [B, 1, N, C] like unbound MLA caches.
            source_kv_cache = generic_kvp.anchor_caches[self.layer_name].squeeze(1)
        shards = getattr(self, "loop_kv_shards", None)
        if shards is not None:
            source_kv_cache = shards.prefix_cache(
                self.loop_source_layer_name, self.layer_name
            )

        if isinstance(self.impl, FlashInferMLASparseImpl):
            assert rope_into is None and mqa_q is not None
            assert mqa_q.dtype == torch.float8_e4m3fn, mqa_q.dtype
            assert self.impl.topk_indices_buffer is not None
            q = mqa_q[:num_actual]
            topk = self.impl.topk_indices_buffer[:num_actual]
            window_ids = self._step_window_indices(attn_metadata)

            def two_banks():
                prefix = cast(Any, self.impl).forward_sparse_bank(
                    self.loop_prefix_bank,
                    q,
                    source_kv_cache,
                    topk,
                    source_metadata,
                    via_index_group=False,
                    layer=self,
                    kv_layer=source_layer,
                )
                window = cast(Any, self.impl).forward_sparse_bank(
                    self.loop_window_bank,
                    q,
                    kv_cache,
                    window_ids,
                    attn_metadata,
                    via_index_group=False,
                    layer=self,
                )
                return prefix + window

            latent = (
                sparse_mla.decode_banks(
                    self.impl,
                    self,
                    q,
                    source_kv_cache,
                    source_metadata,
                    topk,
                    source_layer,
                    kv_cache,
                    attn_metadata,
                    window_ids,
                )
                if getattr(self, "_fused_banks", False)
                and attn_metadata.num_decode_tokens == num_actual
                and source_metadata.num_decode_tokens == num_actual
                else None
            )
            if latent is None:
                latent = self._nvfp4_banks(
                    q,
                    [
                        (source_kv_cache, topk, source_metadata, False,
                         self.loop_source_layer_name),
                        (kv_cache, window_ids, attn_metadata, False, self.layer_name),
                    ],
                    num_actual,
                )  # fmt: skip
            if latent is not None:
                # One softmax over both banks; W_UV by the head MMA, which hands
                # o_proj its FP8 codes where it can.
                self._project_values(latent, output, num_actual)
                return num_actual
            prefix_out, prefix_lse, window_out, window_lse = two_banks()
            self._merge_and_project_banks(
                prefix_out, prefix_lse, window_out, window_lse, output, num_actual
            )
            return num_actual

        impl = cast(FlashMLASparseImpl, self.impl)
        attn_metadata = cast(FlashMLASparseMetadata, attn_metadata)
        source_metadata = cast(FlashMLASparseMetadata, source_metadata)
        if self._batch_invariant_sparse:
            q = None
        elif mqa_q is None:
            q = ql_nope[:num_actual]
        elif rope_into is not None:
            q = self._absorbed_mqa_query(impl, ql_nope[:num_actual], rope_into)
        else:
            q = self._concat_mqa_query(impl, ql_nope[:num_actual], mqa_q[:num_actual])

        assert impl.topk_indices_buffer is not None
        if impl.dcp_world_size > 1:
            attn_out = self._attend_dcp_banks(
                impl,
                q,
                source_kv_cache,
                source_metadata,
                kv_cache,
                attn_metadata,
                num_actual,
            )
            self._project_values(attn_out, output, num_actual)
            return num_actual
        use_two_bank_decode = _two_bank_sparse_decode(
            impl.num_heads,
            num_actual,
            shards is not None and shards.row_mode,
            flashmla_decode=self._flashmla_decode,
        )
        banks = [
            (
                source_kv_cache,
                impl.topk_indices_buffer[:num_actual],
                source_metadata,
                False,
                self.loop_source_layer_name,
            ),
            (
                kv_cache,
                self._step_window_indices(attn_metadata),
                attn_metadata,
                False,
                self.layer_name,
            ),
        ]
        if q is None:
            assert mqa_q is not None
            self._attend_invariant_rows(impl, q_nope, mqa_q, banks, output, num_actual)
            return num_actual
        decoded = (
            _sparse_decode(
                impl,
                q,
                attn_metadata,
                banks,
                shards,
                kv_scale_is_pow2=self._kv_scale_is_pow2,
            )
            if use_two_bank_decode
            else None
        )
        if decoded is not None:
            self._project_values(decoded, output, num_actual)
            return num_actual
        latent = (
            sparse_mla.decode_banks(
                impl,
                self,
                q,
                source_kv_cache,
                source_metadata,
                impl.topk_indices_buffer[:num_actual],
                None,
                kv_cache,
                attn_metadata,
                self._step_window_indices(attn_metadata),
            )
            if getattr(self, "_fused_banks", False)
            and not (shards is not None and shards.row_mode)
            and attn_metadata.num_decode_tokens == num_actual
            and source_metadata.num_decode_tokens == num_actual
            else None
        )
        if latent is not None:
            # One softmax over both banks (the nvfp4_ds_mla cache).
            self._project_values(latent, output, num_actual)
            return num_actual

        # The prefill kernel takes the head-padded query, or at least
        # impl.prefill_padding real heads as they are.
        def attend(bank, cache, topk, md, window=None):
            prefill = (
                self._bf16_prefill(md, window)
                if (mqa_q is None or impl.num_heads >= impl.prefill_padding)
                else None
            )
            if prefill is not None:
                return prefill.attend(
                    impl,
                    bank,
                    q,
                    cache,
                    topk,
                    md,
                    via_index_group=False,
                    kv_scale_is_pow2=self._kv_scale_is_pow2,
                )
            if not self._kv_scale_is_pow2 and not (
                self._flashmla_decode and md.num_prefills == 0
            ):
                return _continuous_fp8_bank(impl, q, cache, topk, md)
            return impl.forward_sparse_bank(
                bank, q, cache, topk, md, via_index_group=False
            )

        prefix_out, prefix_lse = attend(
            self.loop_prefix_bank,
            source_kv_cache,
            impl.topk_indices_buffer[:num_actual],
            source_metadata,
        )
        # The window bank only attends the trailing loop_window_offsets tokens
        # even when loop_kv_cache_swa is disabled (self.sliding_window is None).
        window_out, window_lse = attend(
            self.loop_window_bank,
            kv_cache,
            self._step_window_indices(attn_metadata),
            attn_metadata,
            self.loop_window_offsets.numel(),
        )

        decodes = attn_metadata.num_decode_tokens
        if (
            envs.VLLM_BATCH_INVARIANT
            and decodes
            and q.shape[-1] == 576
            and _sparse_decode_supported(impl)
        ):
            heads = self.num_local_heads
            attn_out = merge_banks(
                prefix_out[:, :heads],
                prefix_lse[:, :heads],
                window_out[:, :heads],
                window_lse[:, :heads],
            )
            # Decode rows as a decode-only batch attends them: both banks in
            # one softmax rather than merged.
            decode_out, _ = _run_sparse_attention(
                impl, q[:decodes], banks, shards, self._kv_scale_is_pow2
            )
            attn_out[:decodes] = decode_out[:, :heads]
            self._project_values(attn_out, output, num_actual)
            return num_actual

        self._merge_and_project_banks(
            prefix_out, prefix_lse, window_out, window_lse, output, num_actual
        )
        return num_actual

    def _merge_and_project_banks(
        self,
        prefix_out: torch.Tensor,
        prefix_lse: torch.Tensor,
        window_out: torch.Tensor,
        window_lse: torch.Tensor,
        output: torch.Tensor,
        num_actual: int,
    ) -> None:
        # A head-padded query leaves padded heads in both banks' outputs.
        heads = self.num_local_heads
        if self._fused_values(
            prefix_out[:num_actual, :heads],
            output,
            window_out[:num_actual, :heads],
            prefix_lse[:num_actual, :heads],
            window_lse[:num_actual, :heads],
        ):
            return
        attn_out = merge_banks(
            prefix_out[:, :heads],
            prefix_lse[:, :heads],
            window_out[:, :heads],
            window_lse[:, :heads],
        )
        self._project_values(attn_out, output, num_actual)

    def _step_window_indices(self, metadata: SparseMLACommonMetadata) -> torch.Tensor:
        """Window indices are the same for every later-cycle slot of a step."""

        def compute() -> torch.Tensor:
            return self._window_indices(self._sequence_positions(metadata))

        if self.loop_step_cache is None:
            return compute()
        return self.loop_step_cache.get("window", compute)

    def _window_indices(self, positions: torch.Tensor) -> torch.Tensor:
        """Causal sliding window as per-request token positions, -1 masked."""
        window = positions.to(torch.int32).unsqueeze(1) + self.loop_window_offsets
        return torch.where(window >= 0, window, -1)

    @staticmethod
    def _sequence_positions(metadata: SparseMLACommonMetadata) -> torch.Tensor:
        """KV positions differ from MRoPE coordinates after an image."""
        assert metadata.req_id_per_token is not None
        assert metadata.query_start_loc is not None
        assert metadata.seq_lens is not None
        rows = metadata.req_id_per_token[: metadata.num_actual_tokens].long()
        ends = metadata.query_start_loc[rows + 1]
        offsets = torch.arange(rows.numel(), device=rows.device)
        return metadata.seq_lens[rows] - ends + offsets
