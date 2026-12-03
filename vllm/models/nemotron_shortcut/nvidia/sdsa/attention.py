# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import dataclasses
from collections.abc import Iterable
from dataclasses import fields, replace
from typing import Any, cast

import torch
from torch import nn

from vllm.compilation.breakable_cudagraph import eager_break_during_capture
from vllm.config import (
    CacheConfig,
    CompilationMode,
    VllmConfig,
    get_current_vllm_config,
)
from vllm.distributed import get_tp_group
from vllm.distributed.parallel_state import get_dcp_world_size_and_rank
from vllm.forward_context import get_forward_context
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache
from vllm.models.common.ops.sequence_parallel import sp_all_gather
from vllm.models.nemotron_shortcut.nvidia.sdsa.backend import (
    SDSA_CORE_HEAD_SIZE,
    SdsaAttentionBackend,
    SdsaAttentionImpl,
    SdsaHiSparseAttentionBackend,
    SdsaIndexerBackend,
    SdsaIndexerMetadata,
    SdsaPagesMetadata,
    dcp_gather_page_bytes,
)
from vllm.models.nemotron_shortcut.nvidia.sdsa.dcp import (
    MAX_EXCHANGE_ROWS,
    RADIX_BINS,
    gather_prefill_pages,
    get_sdsa_dcp_comm,
    prefill_gather_buffer,
    prefill_gather_capacity,
    select_dcp,
)
from vllm.models.nemotron_shortcut.nvidia.sdsa.flashinfer_ops import check_requirements
from vllm.models.nemotron_shortcut.nvidia.sdsa.nvfp4_rows import nvfp4_row_layout
from vllm.models.nemotron_shortcut.nvidia.sdsa.prefill import (
    INDEXER_FORMATS,
    PAGE,
    PANEL_ROWS,
    SdsaConfig,
    SdsaTiles,
    _arena_layout,
    _rows,
    _top_k,
    indexer_pages,
    reserve,
    union_columns,
    union_group,
    write_index_qk,
)
from vllm.models.nemotron_shortcut.nvidia.sdsa.sdsa_cache import (
    SDSA_CORE_SUFFIX,
    SDSA_INDEXER_CACHE_SUFFIX,
    SDSA_INDEXER_SUFFIX,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv, round_up
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.v1.attention.backend import AttentionBackend
from vllm.v1.kv_cache_interface import (
    KVCacheLayerConfig,
    KVCacheSpec,
    MLAAttentionSpec,
    SparseCacheRole,
    is_quantized_kv_cache,
)
from vllm.v1.worker.workspace import current_workspace_manager

E4M3 = torch.float8_e4m3fn
# DCP's decode Top-K launch shapes compiled in this process (SdsaAttention).
_DCP_TOP_K_COMPILED: set[tuple] = set()


@triton.jit(do_not_specialize_on_alignment=["dense_lens", "fused_lens"])
def _include_mtp_draft_token(
    topk_indices,
    dense_lens,
    fused_lens,
    ROW_STRIDE: tl.constexpr,
    ROWS_PER_REQUEST: tl.constexpr,
    TOP_K: tl.constexpr,
):
    """Insert each row's causal input position into int32 `[rows, K]` logical keys.

    Fill -1 slots first, otherwise replace the oldest selected logical position.
    """
    row = tl.program_id(0).to(tl.int64)
    request = row // ROWS_PER_REQUEST
    length = tl.full((), 0, tl.int32)
    if dense_lens is not None:
        length += tl.load(dense_lens + request)
    if fused_lens is not None:
        length += tl.load(fused_lens + request)
    position = length - ROWS_PER_REQUEST + row % ROWS_PER_REQUEST
    if position >= 0:
        indices = topk_indices + row * ROW_STRIDE
        keys = tl.load(indices + tl.arange(0, TOP_K))
        present = tl.sum((keys == position).to(tl.int32), 0) > 0
        if not present:
            # -1 slots precede every valid logical position in the reduction.
            slot = tl.argmin(keys, 0, tie_break_left=True)
            tl.store(indices + slot, position)


@dataclasses.dataclass(frozen=True, kw_only=True)
class SelfAddressedMLASpec(MLAAttentionSpec):
    """An MLA-style cache written at slots that already address its kernel blocks:
    under HiSparse its blocks are packed with other layers' pages, so the worker
    splits them into kernel blocks and maps the slots to match."""

    @property
    def uses_slot_mapping(self) -> bool:
        return False

    @classmethod
    def from_spec(cls, spec: KVCacheSpec) -> "SelfAddressedMLASpec":
        return cls(**{f.name: getattr(spec, f.name) for f in fields(spec) if f.init})


class SdsaIndexerCache(DeepseekV32IndexerCache):
    """The indexer's key cache, a key's value and scale bytes per key. It shares the
    core's KV cache group, but has its own pages in each block row, so its own
    block table and slots (`SdsaPagesMetadata`).
    Each PAGE-key page holds its keys, then their scales (`indexer_pages`).
    This class is vLLM's indexer key cache (DeepseekV32IndexerCache). Thus vLLM
    sizes, allocates and binds it as it does there. It holds the layer's
    SdsaConfig, which the indexer's metadata builder reads."""

    def __init__(
        self, sdsa_config: SdsaConfig, prefix: str, cache_config: CacheConfig
    ) -> None:
        key_bytes = sum(INDEXER_FORMATS[sdsa_config.indexer_dtype][1:])
        super().__init__(key_bytes, torch.uint8, prefix, cache_config)
        self.sdsa_config = sdsa_config

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        layer_config = super().get_kv_cache_config(vllm_config)
        if vllm_config.attention_config.hisparse_config is None:
            return layer_config
        return replace(
            layer_config, spec=SelfAddressedMLASpec.from_spec(layer_config.spec)
        )

    def get_attn_backend(self) -> type[AttentionBackend]:
        return SdsaIndexerBackend


# The indexer's custom op. Under VLLM_COMPILE it is a Dynamo splitting op: the
# core reads the selections through its impl, so nothing in one Inductor graph
# orders the core after the indexer; only a split does (a default splitting op).
SDSA_INDEXER_OP = "vllm::nemotron_shortcut_sdsa_indexer"
# The dense decode selector scores a rank's decode rows in chunks whose scores
# fit this budget: one FP32 row of max_model_len scores per decode row of every
# request a step can hold would take GiBs at long max_model_len.
_DECODE_SCORE_BYTES = 2 << 30
# When it is the only decode selector, its chunks also hold at most this many
# requests: its score buffer is part of the workspace the KV cache is sized
# around, and larger chunks gain little.
_DECODE_CHUNK_REQUESTS = 160


def decode_chunks(count: int, per: int) -> list[tuple[int, int]]:
    """[begin, end) ranges of `count` (at least one) decode requests in even
    chunks of at most `per`, the first ones one longer when they do not divide.

    >>> decode_chunks(7, 3)
    [(0, 3), (3, 5), (5, 7)]
    """
    chunks = cdiv(count, per)
    size, extra = divmod(count, chunks)
    ranges, begin = [], 0
    for chunk in range(chunks):
        end = begin + size + (chunk < extra)
        ranges.append((begin, end))
        begin = end
    return ranges


@eager_break_during_capture
def nemotron_shortcut_sdsa_indexer(
    query: torch.Tensor | None,
    key: torch.Tensor | None,
    topk_indices: torch.Tensor,
    valid_counts: torch.Tensor,
    prefill_topk: torch.Tensor | None,
    layer_name: LayerNameType,
    hidden_states: torch.Tensor | None = None,
) -> None:
    layer = get_forward_context().no_compile_layers[_resolve_layer_name(layer_name)]
    if layer.skip_topk:
        if layer.sdsa_config.mtp_include_draft_tokens:
            attn_metadata = get_forward_context().attn_metadata
            if attn_metadata is not None:
                assert isinstance(attn_metadata, dict)
                metadata = attn_metadata[layer.indexer_cache.prefix]
                assert isinstance(metadata, SdsaIndexerMetadata)
                rows = min(
                    metadata.num_actual_tokens,
                    metadata.num_decodes * metadata.decode_rows,
                )
                if rows:
                    _include_mtp_draft_token[(rows,)](
                        topk_indices,
                        metadata.dense_lens,
                        metadata.fused_lens,
                        topk_indices.stride(0),
                        metadata.decode_rows,
                        topk_indices.shape[1],
                    )
        return
    # TODO: Move indexer projections outside the custom op while preserving
    # runtime skipping when compile guards are disabled.
    if hidden_states is not None:
        assert layer.indexer_projections is not None
        q_proj, k_proj = layer.indexer_projections
        query, _ = q_proj(hidden_states)
        key, _ = k_proj(hidden_states)
    assert query is not None and key is not None
    layer.select(query, key)
    if layer.index_group is not None:
        # The selections are ready for the group's row conversion. Recorded here,
        # in the op, so Dynamo does not trace the event into the compiled graph.
        layer.index_group.set_logical_topk_ready(0)


def nemotron_shortcut_sdsa_indexer_fake(
    query: torch.Tensor | None,
    key: torch.Tensor | None,
    topk_indices: torch.Tensor,
    valid_counts: torch.Tensor,
    prefill_topk: torch.Tensor | None,
    layer_name: LayerNameType,
    hidden_states: torch.Tensor | None = None,
) -> None:
    return


direct_register_custom_op(
    op_name="nemotron_shortcut_sdsa_indexer",
    op_func=nemotron_shortcut_sdsa_indexer,
    mutates_args=["topk_indices", "valid_counts", "prefill_topk"],
    fake_impl=nemotron_shortcut_sdsa_indexer_fake,
)


def _split_at_indexer(vllm_config) -> None:
    """Refuse a compilation config that does not split at the indexer op: an
    Inductor graph partition, stock torch.compile, or splitting_ops without
    the op (one full graph) cannot order the core after the indexer."""
    compilation = vllm_config.compilation_config
    if compilation.mode == CompilationMode.NONE:
        return
    splitting_ops = compilation.splitting_ops
    if (
        compilation.mode != CompilationMode.VLLM_COMPILE
        or compilation.use_inductor_graph_partition
        or SDSA_INDEXER_OP not in (splitting_ops or [])
    ):
        raise NotImplementedError(
            f"SDSA needs {SDSA_INDEXER_OP} as a Dynamo splitting op: use "
            "VLLM_COMPILE without Inductor graph partition and with the default "
            "splitting_ops, or enforce eager mode"
        )


@dataclasses.dataclass(frozen=True)
class SdsaBuffers:
    """The selection buffer that the SDSA layers of a model share: each query
    row's Top-K slots (`topk_indices`). They are zeroed: trtllm-gen loads the
    slots past a prefill union's size in its last key tile (masked), so they
    must never point outside the KV cache."""

    topk_indices: torch.Tensor


def allocate_sdsa_buffers(vllm_config: VllmConfig, top_k: int) -> SdsaBuffers:
    """The buffers of a model's SDSA layers, for K = `top_k`. The union core's
    groups are the largest. A request's last group may be partial, hence the
    extra rows, as are the last TP rank's decode rows (`select`), 1 + k per
    request with k drafts."""
    model_config = vllm_config.model_config
    scheduler = vllm_config.scheduler_config
    group = union_group(
        model_config.get_num_attention_heads(vllm_config.parallel_config)
    )
    max_tokens = scheduler.max_num_batched_tokens
    decode_rows = 1 + vllm_config.num_speculative_tokens
    spare = (get_tp_group().world_size - 1) * decode_rows
    rows = max_tokens + (group - 1) * scheduler.max_num_seqs + spare
    device = current_platform.device_type
    return SdsaBuffers(
        topk_indices=torch.zeros(rows, top_k, dtype=torch.int32, device=device),
    )


class SdsaCoreAttention(Attention):
    """The core's attention layer. Under HiSparse its K/V are a sparse source:
    the layer leads its own index group, since every layer selects its own
    keys."""

    hisparse_top_k: int | None = None

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig | None:
        config = super().get_kv_cache_config(vllm_config)
        if config is None or vllm_config.attention_config.hisparse_config is None:
            return config
        spec = dataclasses.replace(
            config.spec,
            cache_role=SparseCacheRole.SPARSE,
            max_tp_shards=1,
            topk_buffer_width=self.hisparse_top_k,
            is_index_group_leader=True,
        )
        return dataclasses.replace(config, spec=spec)


class SdsaAttention(nn.Module):
    """The indexer selects each query's Top-K keys into `topk_indices`, an
    int32 buffer of `top_k`-slot rows shared by all SDSA layers: a decode token's
    as key positions, prefill tokens' as their groups' unions of core cache
    slots (SdsaPrefillPlan.run); the core attends to them."""

    topk_indices: torch.Tensor

    def __init__(
        self,
        *,
        num_heads: int,
        sdsa_config: SdsaConfig,
        buffers: SdsaBuffers,
        cache_config: CacheConfig,
        scale: float | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if sdsa_config.indexer_dtype not in INDEXER_FORMATS:
            raise ValueError(
                "SdsaAttention needs the k cache dtype, nvfp4 or bf16, got "
                f"{sdsa_config.indexer_dtype!r}"
            )
        self.sdsa_config = sdsa_config
        top_k = sdsa_config.top_k
        check_requirements()
        vllm_config = get_current_vllm_config()
        _split_at_indexer(vllm_config)
        scheduler = vllm_config.scheduler_config
        max_tokens = scheduler.max_num_batched_tokens
        self.max_model_len = vllm_config.model_config.max_model_len
        self.group = union_group(num_heads)
        self.columns = union_columns(self.group, top_k, self.max_model_len)
        tp = get_tp_group().world_size
        self.decode_rows = 1 + vllm_config.num_speculative_tokens
        self.register_buffer("topk_indices", buffers.topk_indices, persistent=False)
        self.register_buffer("prefill_topk_indices", None, persistent=False)
        self.skip_topk = False
        self.indexer_projections: tuple[nn.Module, nn.Module] | None = None
        self.register_buffer(
            "valid_counts",
            torch.empty(max_tokens, dtype=torch.int32),
            persistent=False,
        )
        # A chunk of a TP rank's decode score rows, each padded to a multiple of
        # 4 floats because gvr_2 loads them as float4: whole requests' rows, at
        # most _DECODE_SCORE_BYTES and at most the rank's rows of a step (with
        # the dense decode selector alone, _DECODE_CHUNK_REQUESTS requests').
        width = round_up(self.max_model_len, 4)
        requests = cdiv(scheduler.max_num_seqs, tp)
        self.dense_decode_only = sdsa_config.fused("decode") is False
        if self.dense_decode_only:
            requests = min(requests, _DECODE_CHUNK_REQUESTS)
        rows = requests * self.decode_rows
        chunk = min(rows, _DECODE_SCORE_BYTES // (4 * width))
        chunk = max(self.decode_rows, chunk - chunk % self.decode_rows)
        self.decode_scores = ((chunk, width), torch.float32)
        # Decode context parallelism (sdsa/dcp.py): every rank scores every
        # decode row over its keys, a W-th of each request's, within the same
        # budget (select_dcp takes the rows a panel of whole groups at a time).
        self.dcp_world, _ = get_dcp_world_size_and_rank(
            vllm_config.parallel_config.decode_context_parallel_size > 1
        )
        if self.dcp_world > 1:
            from vllm.v1.attention.ops.dcp import get_dcp_workspace_max_num_tokens

            width = round_up(cdiv(self.max_model_len, self.dcp_world), 4)
            rows = min(
                scheduler.max_num_seqs * self.decode_rows,
                _DECODE_SCORE_BYTES // (4 * width),
                MAX_EXCHANGE_ROWS,
            )
            self.decode_scores = ((max(self.decode_rows, rows), width), torch.float32)
            self.dcp_comm_args = (
                get_dcp_workspace_max_num_tokens(vllm_config),
                num_heads,
                SDSA_CORE_HEAD_SIZE,
            )
            self.dcp_gather_page_bytes = dcp_gather_page_bytes(
                vllm_config.cache_config.cache_dtype
            )
            self.dcp_gather_capacity = prefill_gather_capacity(
                self.max_model_len, self.dcp_gather_page_bytes, self.dcp_world
            )
        self.layer_name = f"{prefix}{SDSA_INDEXER_SUFFIX}"
        context = vllm_config.compilation_config.static_forward_context
        if self.layer_name in context:
            raise ValueError(f"Duplicate layer name: {self.layer_name}")
        context[self.layer_name] = self
        # A rank's decode requests (their tokens, when flattened) are rows 0, 1,
        # 2, ... of its block table slice.
        self.register_buffer(
            "decode_requests",
            torch.arange(scheduler.max_num_seqs * self.decode_rows, dtype=torch.int32),
            persistent=False,
        )
        # The core is built before the indexer cache: vLLM sizes a hybrid
        # model's attention pages with the first attention backend it finds,
        # which must be the core's (NVFP4 K/V pack its pages), not the indexer's.
        indexer_cache_name = f"{prefix}{SDSA_INDEXER_CACHE_SUFFIX}"
        hisparse = vllm_config.attention_config.hisparse_config is not None
        index_group = None
        if hisparse:
            # Every layer selects its own keys, so each leads an index group of
            # its own. Its cache handle holds the layer's resident and hot caches.
            from vllm.v1.attention.backends.mla.index_group import (
                SparseMLAIndexGroupBuilder,
                get_sparse_mla_index_group_max_rows,
            )

            index_group, _ = SparseMLAIndexGroupBuilder(
                buffers.topk_indices, get_sparse_mla_index_group_max_rows(vllm_config)
            ).register_layer(
                True,
                vllm_config,
                # An NVFP4 token is one 288-byte row (nvfp4_rows.py); FP8 and
                # BF16 rows are [K | V] elements.
                row_width=(
                    nvfp4_row_layout(SDSA_CORE_HEAD_SIZE).row_bytes
                    if cache_config.cache_dtype == "nvfp4"
                    else 2 * SDSA_CORE_HEAD_SIZE
                ),
                kv_cache_dtype=cache_config.cache_dtype,
            )
        self.core = SdsaCoreAttention(
            num_heads,
            SDSA_CORE_HEAD_SIZE,
            scale if scale is not None else SDSA_CORE_HEAD_SIZE**-0.5,
            num_kv_heads=1,
            cache_config=cache_config,
            quant_config=quant_config,
            prefix=f"{prefix}{SDSA_CORE_SUFFIX}",
            attn_backend=(
                SdsaHiSparseAttentionBackend if hisparse else SdsaAttentionBackend
            ),
            topk_indices_buffer=self.topk_indices,
            valid_counts_buffer=self.valid_counts,
            indexer_name=indexer_cache_name,
            sdsa_config=sdsa_config,
            index_group=index_group,
        )
        self.index_group = index_group
        self.core.hisparse_cache = (
            index_group.cache(0) if index_group is not None else None
        )
        self.core.hisparse_top_k = top_k
        # Calibrated KV cache scales keep FP32 precision; the model's default
        # dtype would round them as they load.
        for name in ("q_scale", "k_scale", "v_scale", "prob_scale"):
            scale_param = getattr(self.core, name, None)
            if isinstance(scale_param, torch.Tensor):
                scale_param.data = scale_param.data.float()
        self.indexer_cache = SdsaIndexerCache(
            sdsa_config, indexer_cache_name, cache_config
        )

    def enable_mtp_index_sharing(self) -> None:
        """Keep logical selections separate from the prefill core's unions."""
        self.prefill_topk_indices = self.topk_indices
        rows = (
            len(self.valid_counts) + (get_tp_group().world_size - 1) * self.decode_rows
        )
        self.topk_indices = torch.zeros_like(self.topk_indices[:rows])
        cast(SdsaAttentionImpl, self.core.impl).topk_indices_buffer = self.topk_indices

    def compact_topk_indices(self, token_indices: torch.Tensor) -> None:
        assert self.prefill_topk_indices is not None
        self.topk_indices[: len(token_indices)] = self.topk_indices[token_indices]

    def forward(
        self,
        indexer_query: torch.Tensor | None,
        indexer_key: torch.Tensor | None,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        hidden_states: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if query.shape[0] == 0:
            return torch.empty_like(query)
        torch.ops.vllm.nemotron_shortcut_sdsa_indexer(
            indexer_query,
            indexer_key,
            self.topk_indices,
            self.valid_counts,
            self.prefill_topk_indices,
            _encode_layer_name(self.layer_name),
            hidden_states,
        )
        input_shape = query.shape
        output = self.core(query.reshape(input_shape[0], -1), key, value)
        return output.view(input_shape)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load the KV cache scales into the core attention, which holds the KV
        cache; vLLM's loader names them after this module (`attn.k_scale`).
        Scales the core lacks are skipped. Without a checkpoint query scale, a
        quantized cache quantizes the query with the key scale. The loader may
        hand the scales over in several calls, in any order, so the query scale
        follows the key scale only while it is still unset (negative): a
        checkpoint query scale loaded before or after replaces it."""
        params = dict(self.core.named_parameters())
        loaded = set()
        for name, weight in weights:
            if name in params:
                param = params[name]
                getattr(param, "weight_loader", default_weight_loader)(param, weight)
                loaded.add(f"core.{name}")
            elif not name.endswith("_scale"):
                raise ValueError(f"SdsaAttention has no parameter {name!r}")
        q_scale, k_scale = params.get("q_scale"), params.get("k_scale")
        if (
            is_quantized_kv_cache(self.core.kv_cache_dtype)
            and q_scale is not None
            and k_scale is not None
            and "core.q_scale" not in loaded
            and q_scale.item() < 0 < k_scale.item()
        ):
            q_scale.data.copy_(k_scale.data)
        return loaded

    def select(self, query: torch.Tensor, key: torch.Tensor) -> None:
        """Cache the key and write the query rows in the keys' format, then
        select every row's Top-K keys: the decode rows', as key positions, then
        the prefill rows', as their groups' unions. The profiling run instead
        reserves the scratch memory and gvr_2's tables."""
        from flashinfer.sdsa import indexer_scores, quantize_write_index_qk_nvfp4
        from flashinfer.topk_varlen.kernels.gvr2_topk_host import workspace_bytes

        manager = current_workspace_manager()
        # gvr_2's Top-K scratch, shared by all layers. It is zeroed once and
        # every call leaves it zeroed. It is requested on every call, including
        # the profiling run, because the workspace manager is locked after
        # profiling and then refuses resources it has not seen. It is int32, the
        # type gvr_2 reads, because a byte buffer would be re-viewed on every call.
        topk_workspace = manager.get_persistent(
            "sdsa_topk_workspace",
            (workspace_bytes() // 4,),
            torch.int32,
            zero_init=True,
        )
        attn_metadata = get_forward_context().attn_metadata
        gather_buffer = None
        if self.dcp_world > 1:  # the prefill gather's, counted when profiling
            gather_buffer = prefill_gather_buffer(
                self.dcp_gather_capacity, self.dcp_gather_page_bytes, self.dcp_world
            )
        if attn_metadata is None and self.dcp_world > 1:
            # DCP: every decode row its own Top-K length, in panels of up to the
            # scratch's rows: the Top-K for every row count, compiled now.
            scores, top = self._dcp_scratch()[:2]
            key = (scores.shape, top.shape)
            if key not in _DCP_TOP_K_COMPILED:
                lengths = self.decode_requests.new_zeros(len(scores))
                for count in range(1, len(scores) + 1):
                    _top_k(scores[:count], lengths[:count], top[:count], topk_workspace)
                _DCP_TOP_K_COMPILED.add(key)
        elif attn_metadata is None:
            # The decode Top-K for every decode row count, compiled now (see
            # reserve): one row per request, and 1 + k.
            (rows, _), _ = self.decode_scores
            scores, top = manager.get_simultaneous(
                self.decode_scores, ((rows, self.sdsa_config.top_k), torch.int32)
            )
            for rows in {1, self.decode_rows}:
                for count in range(1, len(scores) // rows + 1):
                    lengths = self.decode_requests.new_zeros(count)
                    out = top[: count * rows]
                    _top_k(scores[: len(out)], lengths, out, topk_workspace, rows)
        if attn_metadata is None:
            # Without the fused decode selector only prefill requests, at most
            # max_num_seqs a step, take the arena's samples.
            max_requests = len(self.decode_requests)
            if self.dense_decode_only:
                max_requests //= self.decode_rows
            reserve(
                max_requests,
                len(self.valid_counts),
                self.max_model_len,
                topk_workspace,
                self.sdsa_config,
            )
            return
        assert isinstance(attn_metadata, dict)
        metadata = attn_metadata[self.indexer_cache.prefix]
        assert isinstance(metadata, SdsaIndexerMetadata)
        # The indexer cache and the core share one KV cache group, but each has
        # its own pages, so its own block table and kernel-page slots.
        block_table = metadata.block_table
        num_decodes, rows_per_decode = metadata.num_decodes, metadata.decode_rows
        num_decode_rows, prefill = num_decodes * rows_per_decode, metadata.prefill

        # Cache the step's keys, and write its query tokens to their query rows
        # in the keys' format. NVFP4's scales share the keys' pages and table.
        key_cache, key_scales = indexer_pages(
            self.indexer_cache.kv_cache, self.sdsa_config.indexer_dtype
        )
        num_keys = metadata.num_actual_tokens
        slots = metadata.slot_mapping[:num_keys]  # this cache's own
        query_slots = metadata.query_slots  # the query tokens' rows
        query = query[: len(query_slots)]
        num_query_rows = num_decode_rows
        if metadata.dcp_rounds is not None:  # DCP: each gather round's tiles
            num_query_rows += sum(len(r.plan.query_rows) for r in metadata.dcp_rounds)
        elif prefill is not None:
            num_query_rows += len(prefill.query_rows)
        # Prefill tiles' padding rows hold no query; zeroed, their scores are 0.
        new_rows = key.new_empty if prefill is None else key.new_zeros
        if key_scales is None:  # BF16, as it is
            packed_query = new_rows(num_query_rows, key_cache.shape[2])
            write_index_qk(
                key[:num_keys],
                slots,
                key_cache.flatten(0, 1),
                query,
                query_slots,
                packed_query,
            )
            query_scales = None
        else:
            packed_query = new_rows(
                num_query_rows, key_cache.shape[2], dtype=torch.uint8
            )
            query_scales = new_rows(num_query_rows, key_scales.shape[2], dtype=E4M3)
            quantize_write_index_qk_nvfp4(
                key[:num_keys],
                slots,
                query,
                query_slots,
                key_cache=key_cache,
                key_scales=key_scales,
                packed_query=packed_query,
                query_scales=query_scales,
            )

        if self.dcp_world > 1:
            self._select_dcp(
                metadata,
                packed_query,
                query_scales,
                key_cache,
                key_scales,
                topk_workspace,
                gather_buffer,
            )
            return
        if num_decodes:
            # Decode request i owns rows i * n .. i * n + n - 1 (n = 1 + k). The
            # indexer has one head, so the TP ranks split its requests instead
            # (sequence parallel): each takes `share`, selects their rows' exact
            # Top-K as key positions (none for a request of length 0), and
            # the ranks all-gather the rows with the one-shot custom all-gather
            # of sequence-parallel layers (NCCL where it does not apply), as
            # float32 words: it takes only float dtypes. Its MNNVL kernel turns
            # the word 0x80000000 into 0; the rows hold key positions and -1,
            # never that word. A request of length 0 for a selector is another's.
            tp = get_tp_group()
            share = cdiv(num_decodes, tp.world_size)
            first = tp.rank_in_group * share
            mine = slice(first, min(first + share, num_decodes))
            rows = slice(first * rows_per_decode, mine.stop * rows_per_decode)
            out = self.topk_indices[rows]
            count = mine.stop - first
            if count > 0 and metadata.dense_lens is not None:
                # Score and select whole requests' rows, in even chunks (a
                # row's scores do not depend on its chunk).
                buffer = manager.get_simultaneous(self.decode_scores)[0]
                per_chunk = max(1, len(buffer) // rows_per_decode)
                for begin, end in decode_chunks(count, per_chunk):
                    requests = slice(first + begin, first + end)
                    chunk = slice(
                        rows.start + begin * rows_per_decode,
                        rows.start + end * rows_per_decode,
                    )
                    scores = buffer[: chunk.stop - chunk.start]
                    lengths = metadata.dense_lens[requests]
                    indexer_scores(
                        packed_query[chunk],
                        key_cache,
                        block_table[requests],
                        lengths,
                        requests=self.decode_requests[: end - begin],
                        scores=scores,
                        query_scales=_rows(query_scales, chunk),
                        key_scales=key_scales,
                    )
                    _top_k(
                        scores,
                        lengths,
                        self.topk_indices[chunk],
                        topk_workspace,
                        rows_per_decode,
                    )
            if count > 0 and metadata.fused_lens is not None:
                query_rows = packed_query[rows], _rows(query_scales, rows)
                keys = key_cache, key_scales
                self._fused_decode(
                    metadata, mine, *query_rows, *keys, out, topk_workspace
                )
            if tp.world_size > 1:  # the last rank's tail is padding
                own = self.topk_indices[
                    first * rows_per_decode : (first + share) * rows_per_decode
                ]
                gathered = sp_all_gather(own.view(torch.float32))[:num_decode_rows]
                self.topk_indices[:num_decode_rows] = gathered.view(torch.int32)
        if prefill is not None:
            # The core's own pages (block-outer: its kernel pages' ids).
            core = attn_metadata[self.core.layer_name]
            assert isinstance(core, SdsaPagesMetadata)
            prefill_topk = self.prefill_topk_indices
            prefill.run(
                packed_query[num_decode_rows:],
                _rows(query_scales, slice(num_decode_rows, None)),
                key_cache,
                key_scales,
                out=(prefill_topk if prefill_topk is not None else self.topk_indices)[
                    num_decode_rows:
                ],
                valid_counts=self.valid_counts,
                topk_workspace=topk_workspace,
                core_table=core.block_table,
                # An NVFP4 core converts by key position; HiSparse's rows by row id.
                keep_positions=self.core.kv_cache_dtype == "nvfp4"
                and self.core.hisparse_cache is None,
                logical_topk=(
                    self.topk_indices[num_decode_rows:]
                    if prefill_topk is not None
                    else None
                ),
                core_block_table=self._hisparse_core_pages(
                    attn_metadata, prefill.block_table.shape[1]
                ),
            )

    def _select_dcp(
        self,
        metadata: SdsaIndexerMetadata,
        packed_query: torch.Tensor,
        query_scales: torch.Tensor | None,
        key_cache: torch.Tensor,
        key_scales: torch.Tensor | None,
        topk_workspace: torch.Tensor,
        gather_buffer: torch.Tensor | None,
    ) -> None:
        """Decode context parallelism (sdsa/dcp.py). The prefill rows take
        TP's selection, a gather round at a time, over its requests' keys
        gathered into TP's paging; each round's unions follow the decode rows'
        and the earlier rounds' unions, its union sizes and mask rows its first
        token's. Each decode row then keeps its share of its exact global
        Top-K: its local key positions at the front of its Top-K row (-1 after
        them) and their number in the valid counts, which the core reads."""
        assert metadata.dcp_row_lens is not None
        assert metadata.dcp_group_requests is not None
        assert metadata.dense_lens is not None
        comm = get_sdsa_dcp_comm(*self.dcp_comm_args, packed_query.device)
        num_decode_rows = metadata.num_decodes * metadata.decode_rows
        if metadata.dcp_rounds is not None:
            assert gather_buffer is not None
            _, key_bytes, scale_bytes = INDEXER_FORMATS[self.sdsa_config.indexer_dtype]
            cache = self.indexer_cache.kv_cache.view(torch.uint8)
            cache = cache.view(-1, PAGE * (key_bytes + scale_bytes))
            union_row = num_decode_rows
            for round_ in metadata.dcp_rounds:
                pages = gather_prefill_pages(
                    comm,
                    cache,
                    round_.gather,
                    gather_buffer,
                    (key_bytes, scale_bytes) if scale_bytes else None,
                )
                keys, scales = indexer_pages(pages, self.sdsa_config.indexer_dtype)
                plan = round_.plan
                start = num_decode_rows + round_.first_row
                rows = slice(start, start + len(plan.query_rows))
                first = num_decode_rows + round_.first_token
                plan.run(
                    packed_query[rows],
                    _rows(query_scales, rows),
                    keys,
                    scales,
                    out=self.topk_indices[union_row:],
                    valid_counts=self.valid_counts[first:],
                    topk_workspace=topk_workspace,
                    core_table=plan.block_table,  # both caches paged alike
                    keep_positions=self.core.kv_cache_dtype == "nvfp4",
                )
                union_row += cdiv(plan.unions.numel(), self.sdsa_config.top_k)
        if num_decode_rows == 0:
            return
        scores, local_top, keys, hist, state = self._dcp_scratch()
        select_dcp(
            comm=comm,
            packed_query=packed_query,
            query_scales=query_scales,
            key_cache=key_cache,
            key_scales=key_scales,
            block_table=metadata.block_table,
            group_lengths=metadata.dense_lens,
            group_requests=metadata.dcp_group_requests,
            rows_per_group=metadata.decode_rows,
            row_lengths=metadata.dcp_row_lens,
            scores=scores,
            local_top=local_top,
            keys=keys,
            hist=hist,
            state=state,
            out=self.topk_indices[:num_decode_rows],
            counts=self.valid_counts[:num_decode_rows],
            topk_workspace=topk_workspace,
        )

    def _dcp_scratch(self) -> list[torch.Tensor]:
        """DCP's selection scratch (select_dcp): a panel's local scores, local
        Top-K, its order keys, a radix round's histograms and the radix state."""
        (rows, _), _ = self.decode_scores
        top_k = self.sdsa_config.top_k
        return current_workspace_manager().get_simultaneous(
            self.decode_scores,
            ((rows, top_k), torch.int32),
            ((rows, top_k), torch.int32),
            ((rows, RADIX_BINS), torch.float16),
            ((rows, 2), torch.int32),
        )

    def _hisparse_core_pages(
        self, attn_metadata: dict, num_pages: int
    ) -> torch.Tensor | None:
        """Under HiSparse, the prefill requests' pages of PAGE rows of the core's
        K/V, in the resident cache's rows (None without HiSparse). Only a step
        whose context is all resident reads the resident cache for prefill."""
        cache = self.core.hisparse_cache
        if cache is None:
            return None
        metadata = attn_metadata[self.core.layer_name]
        if not cache.all_context_pages_on_device:
            return self._stage_core_pages(metadata, num_pages, cache.block_table.device)
        view, state_rows = cache.view, cache.runtime.request_state_indices
        assert view is not None and state_rows is not None
        assert view.block_size % PAGE == 0 and view.attention_block_stride % PAGE == 0
        pages_per_block = view.block_size // PAGE
        rows_per_block = view.attention_block_stride
        # The residency table is by request state row and resident block.
        resident = cache.block_table[
            state_rows[metadata.num_decodes : metadata.num_reqs].clamp(min=0)
        ]
        page = torch.arange(num_pages, device=resident.device)
        block = (page // pages_per_block).clamp(max=resident.shape[1] - 1)
        return (
            resident[:, block] * (rows_per_block // PAGE) + page % pages_per_block
        ).to(torch.int32)

    def _stage_core_pages(
        self, metadata: Any, num_pages: int, device: torch.device
    ) -> torch.Tensor:
        """The prefill requests' PAGE-row pages in the cache the core stages from
        the host source (SdsaAttentionImpl.forward), in that cache's rows."""
        plan = metadata.prefill_staging
        assert plan is not None and plan.block_size % PAGE == 0
        pages_per_block = plan.block_size // PAGE
        page = torch.arange(num_pages, device=device)
        block = (page // pages_per_block).clamp(max=plan.block_table.shape[1] - 1)
        return (
            plan.block_table[:, block] * pages_per_block + page % pages_per_block
        ).to(torch.int32)

    def _fused_decode(
        self,
        metadata: SdsaIndexerMetadata,
        mine: slice,
        query: torch.Tensor,
        query_scales: torch.Tensor | None,
        key_cache: torch.Tensor,
        key_scales: torch.Tensor | None,
        out: torch.Tensor,
        workspace: torch.Tensor,
    ) -> None:
        """The fused selector on decode requests `mine` (query: their rows), one
        128-row tile each, into the rows of `out` of the requests it routes."""
        manager = current_workspace_manager()
        count, rows = mine.stop - mine.start, metadata.decode_rows
        fused_lens = metadata.fused_lens
        assert fused_lens is not None  # the caller routes requests here
        tiles = SdsaTiles(
            self.decode_requests[:count],
            metadata.fused_ends[128 * mine.start : 128 * mine.stop],
            fused_lens[mine],
            metadata.block_table[mine],
            max_context=self.max_model_len,
            sample_offsets=metadata.sample_offsets,
        )
        tiled = []  # the query rows and scales in their requests' tiles
        for x in query, query_scales:
            if x is not None:
                tile = x.new_zeros(count, 128, x.shape[1])
                tile[:, :rows] = x.view(count, rows, -1)
                x = tile.flatten(0, 1)
            tiled.append(x)
        query_tiles, scale_tiles = tiled
        assert query_tiles is not None
        panel = PANEL_ROWS // 128
        # The arena holds one panel's requests (one tile each) at a time.
        layout = _arena_layout(
            min(count, panel),
            tiles.sample_capacity,
            128 * min(count, panel),
            self.sdsa_config,
            False,
        )
        arena = manager.get_simultaneous(*layout)
        for begin in range(0, count, panel):
            end = min(begin + panel, count)
            tile_rows = slice(128 * begin, 128 * end)
            samples = tiles.gather_sample(
                key_cache, key_scales, arena[0], arena[1], slice(begin, end)
            )
            keys = tiles.select(
                begin,
                end,
                query_tiles[tile_rows],
                _rows(scale_tiles, tile_rows),
                key_cache,
                key_scales,
                samples,
                arena[2:-1],
                workspace,
                self.sdsa_config,
                first_request=begin,
            )
            keys = keys.view(end - begin, 128, self.sdsa_config.top_k)[:, :rows]
            requests = out.view(count, rows, self.sdsa_config.top_k)[begin:end]
            if metadata.dense_lens is not None:  # only the requests routed here
                routed = fused_lens[mine][begin:end] > 0
                keys = torch.where(routed[:, None, None], keys, requests)
            requests.copy_(keys)
