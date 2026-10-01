# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import functools
import math
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import (
    TYPE_CHECKING,
    Any,
    Protocol,
    TypeVar,
    cast,
)

import numpy as np
import torch
from typing_extensions import runtime_checkable

from vllm.config import CacheConfig, VllmConfig, get_layers_from_vllm_config
from vllm.config.cache import _layout_from_name
from vllm.config.compilation import CUDAGraphMode
from vllm.triton_utils import tl, triton
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.utils.math_utils import cdiv, round_down
from vllm.utils.torch_utils import PIN_MEMORY, async_tensor_h2d, np_to_pinned_tensor
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayerConfig,
    KVCacheLayout,
    KVCacheSpec,
    MambaSpec,
    get_kv_quant_mode,
)

if TYPE_CHECKING:
    pass

import vllm.envs as envs
from vllm.distributed.kv_transfer.kv_connector.utils import (
    get_kv_connector_cache_layout,
)
from vllm.logger import init_logger
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.multimodal.inputs import MultiModalFeatureSpec
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    CommonAttentionMetadata,
    subclass_attention_backend_with_overrides,
)

logger = init_logger(__name__)

PAD_SLOT_ID = -1
NULL_BLOCK_ID = 0


ImplT = TypeVar("ImplT", bound=AttentionImpl)


def find_attention_impl_variant(
    impl: AttentionImpl, impl_cls: type[ImplT]
) -> ImplT | None:
    for variant in impl.get_impl_variants():
        if isinstance(variant, impl_cls):
            return cast(ImplT, variant)
    return None


_LN_2 = math.log(2.0)


def log2_lse_to_ln(lse: torch.Tensor) -> torch.Tensor:
    """Convert a base-2 log-sum-exp tensor to natural-log units."""
    return lse * _LN_2


def compute_mm_prefix_ranges(
    mm_features_per_req: Sequence[Sequence[MultiModalFeatureSpec]],
    sliding_window: int | None = None,
    clamp_sliding_window: bool = False,
    span_pad: int = 0,
) -> dict[int, list[tuple[int, int]]]:
    """Per-request PrefixLM bidirectional ranges for image/video tokens."""
    req_doc_ranges: dict[int, list[tuple[int, int]]] = {}
    for req_idx, mm_features in enumerate(mm_features_per_req):
        image_doc_ranges = []
        for mm_feature in mm_features:
            if mm_feature.modality not in ("image", "video"):
                continue
            pos_info = mm_feature.mm_position
            if span_pad:
                start = round_down(pos_info.offset, span_pad) + span_pad - 1
                feature_ranges = [(start, pos_info.offset + pos_info.length - 1)]
            else:
                feature_ranges = pos_info.extract_embeds_range()
            for r in feature_ranges:
                if (
                    not clamp_sliding_window
                    and sliding_window is not None
                    and (r[1] - r[0] + 1) > sliding_window
                ):
                    continue
                image_doc_ranges.append(r)
        req_doc_ranges[req_idx] = image_doc_ranges
    return req_doc_ranges


def compute_mm_prefix_range_tensor(
    mm_prefix_range: dict[int, list[tuple[int, int]]] | None,
    num_seqs: int,
    device: torch.device,
) -> torch.Tensor | None:
    """Convert mm_prefix_range dict to padded tensor for Triton kernel.

    Returns shape: (num_seqs, max_ranges, 2) with 0-padding for empty ranges.
    Empty ranges have start==end==0, which kernel skips via is_valid check.
    """
    if mm_prefix_range is None:
        return None

    range_lists = [
        mm_prefix_range.get(i, [(0, 0)]) or [(0, 0)] for i in range(num_seqs)
    ]

    if all(r == [(0, 0)] for r in range_lists):
        return None

    max_ranges = max(len(r) for r in range_lists)
    padded = []
    for r in range_lists:
        padded_r = list(r) + [(0, 0)] * (max_ranges - len(r))
        padded.append(padded_r)
    padded = async_tensor_h2d(padded, dtype=torch.int32, device=device)
    return padded.view(num_seqs, max_ranges, 2)


def fill_mm_prefix_query_ranges(
    out: np.ndarray,
    mm_prefix_range: dict[int, list[tuple[int, int]]] | None,
    query_start_loc_cpu: torch.Tensor,
    seq_lens_cpu: torch.Tensor,
) -> int:
    """Map each scheduled query token to the mm_prefix range containing it.

    Writes into `out`, a caller-owned `(max_num_batched_tokens, 2)` int32
    staging buffer, and returns the number of rows written (0 if no range
    covers any scheduled query token, in which case `out` is untouched and
    the caller should skip the mask_mod entirely). Row `i` holds the absolute
    `[start, end]` bounds of the bidirectional range that query token `i`
    belongs to, or `(-1, -1)` when it is outside every range.

    mm_prefix ranges never overlap, so "query and key share a range" is
    equivalent to "the key lies inside the query's own range". The kernel
    therefore needs no key-side lookup, and this metadata is sized by scheduled
    query tokens rather than by context length -- bounded by
    `max_num_batched_tokens` instead of `num_seqs * max_seq_len`.

    Ranges are absolute prompt positions and may extend past the tokens
    scheduled so far under chunked prefill; the portion outside the current
    chunk is simply not recorded. Degenerate ranges (`start >= end`) are
    skipped to match the Triton path's `start < end` validity check.

    `seq_lens_cpu` only needs to be exact for prefill rows, since mm_prefix
    ranges cover prompt tokens: an over-estimate on a decode row shifts that
    row's query position further past every range, which still matches nothing.
    """
    if mm_prefix_range is None:
        return 0

    query_start_loc = query_start_loc_cpu.numpy()
    num_actual_tokens = int(query_start_loc[-1])
    if num_actual_tokens <= 0:
        return 0
    assert num_actual_tokens <= out.shape[0], (
        f"mm_prefix staging buffer holds {out.shape[0]} tokens, got {num_actual_tokens}"
    )

    # Resolve every span before touching `out`, so batches whose ranges all
    # fall outside the scheduled tokens skip the fill entirely.
    spans: list[tuple[int, int, int, int]] = []
    for req_idx, req_ranges in mm_prefix_range.items():
        if not req_ranges:
            continue
        token_start = int(query_start_loc[req_idx])
        query_len = int(query_start_loc[req_idx + 1]) - token_start
        if query_len <= 0:
            continue
        # Absolute position of this request's first scheduled query token.
        context_len = int(seq_lens_cpu[req_idx]) - query_len
        for start, end in req_ranges:
            if start >= end:
                continue
            first = max(start - context_len, 0)
            last = min(end - context_len, query_len - 1)
            if first > last:
                continue
            spans.append((token_start + first, token_start + last + 1, start, end))

    if not spans:
        return 0

    out[:num_actual_tokens] = -1
    for row_start, row_end, start, end in spans:
        out[row_start:row_end] = (start, end)
    return num_actual_tokens


def build_doc_range_segments(
    common_attn_metadata: CommonAttentionMetadata,
) -> CommonAttentionMetadata | None:
    """Split scheduled queries into dense block rows and causal gaps."""
    ranges = common_attn_metadata.mm_req_doc_ranges
    if not ranges or not any(ranges.values()):
        return None

    offsets = common_attn_metadata.query_start_loc_cpu.numpy()
    # The CPU bound is exact for the prefill rows that carry ranges.
    seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
    assert seq_lens_cpu is not None
    bounds = seq_lens_cpu.numpy()
    segments: dict[int, tuple[int, bool]] = {}
    has_block = False
    for req in range(common_attn_metadata.num_reqs):
        first, stop = int(offsets[req]), int(offsets[req + 1])
        if first == stop:
            continue
        segments[first] = (req, False)
        context = int(bounds[req]) - (stop - first)
        for start, end in ranges.get(req, ()):
            left = first + max(0, start - context)
            right = min(stop, first + end + 1 - context)
            if start >= end or left >= right:
                continue
            has_block = True
            segments[left] = (req, True)
            if right < stop:
                segments.setdefault(right, (req, False))
    if not has_block:
        return None

    # Disjoint ranges can arrive out of order. Stable int32 sort uses radix sort.
    starts = np.sort(np.fromiter(segments, np.int32), kind="stable")
    owners, in_block = zip(*(segments[pos] for pos in starts))
    seg_req = np.asarray(owners, dtype=np.int32)
    seg_start_loc = np.append(starts, np.int32(offsets[common_attn_metadata.num_reqs]))
    seg_end = seg_start_loc[1:]
    query_lens = seg_end - starts
    later_tokens = offsets[seg_req + 1].astype(np.int32) - seg_end
    seg_seq_lens_cpu = torch.from_numpy(bounds[seg_req] - later_tokens)
    # A single query sees the same keys either way, so it can share a dense launch.
    causal = ~np.asarray(in_block) & (query_lens > 1)

    device = common_attn_metadata.block_table_tensor.device
    seg_req_gpu = async_tensor_h2d(seg_req, device)
    seg_start_loc_cpu = torch.from_numpy(seg_start_loc)
    return CommonAttentionMetadata(
        query_start_loc=async_tensor_h2d(seg_start_loc_cpu, device),
        query_start_loc_cpu=seg_start_loc_cpu,
        seq_lens=common_attn_metadata.seq_lens.index_select(0, seg_req_gpu)
        - async_tensor_h2d(later_tokens, device),
        num_reqs=len(seg_req),
        num_actual_tokens=common_attn_metadata.num_actual_tokens,
        max_query_len=int(query_lens.max()),
        max_seq_len=int(seg_seq_lens_cpu.max()),
        block_table_tensor=common_attn_metadata.block_table_tensor.index_select(
            0, seg_req_gpu
        ),
        slot_mapping=common_attn_metadata.slot_mapping,
        causal=(
            async_tensor_h2d(causal.astype(np.int32), device) if causal.any() else False
        ),
        seq_lens_cpu_upper_bound=seg_seq_lens_cpu,
    )


_FLASHINFER_LAYOUT_NAMES = {
    "LBNHC": "NHD",
    "LBHNC": "HND",
    "BLHNC": "HND",
    "BLNHC": "NHD",
    "BHLNC": "HND",
}


def get_flashinfer_layout_string(layout: KVCacheLayout) -> str:
    """Return the layout name in FlashInfer's convention (NHD/HND)."""
    assert layout.name in _FLASHINFER_LAYOUT_NAMES, (
        f"KV cache layout {layout.name} has no FlashInfer equivalent; FlashInfer "
        "rejects it in supported_kv_cache_layouts"
    )
    return _FLASHINFER_LAYOUT_NAMES[layout.name]


# Preference order when no backend declares a supported set; LBNHC (NHD)
# first to match main's default.
_DEFAULT_LAYOUT_PREFERENCE = (
    KVCacheLayout.LBNHC,
    KVCacheLayout.LBHNC,
    KVCacheLayout.BLNHC,
    KVCacheLayout.BLHNC,
    KVCacheLayout.BHLNC,
    KVCacheLayout.LHBNC,
)


def get_flashinfer_kv_cache_layouts() -> tuple[KVCacheLayout, ...]:
    """The default preference, minus layouts FlashInfer has no name for."""
    return tuple(
        layout
        for layout in _DEFAULT_LAYOUT_PREFERENCE
        if layout.name in _FLASHINFER_LAYOUT_NAMES
    )


def _layout_names(layouts: Iterable[KVCacheLayout]) -> list[str]:
    return [layout.name for layout in layouts]


def get_supported_kv_cache_layouts(
    backends: Iterable[type[AttentionBackend]],
) -> list[KVCacheLayout]:
    """Layouts every one of the worker's backends supports, most preferred first.

    Every backend declares the layouts its kernels support, most preferred first
    (`supported_kv_cache_layouts`), or None when any layout works; workers where
    nothing declares follow the default preference. Identical declarations keep
    their order; otherwise the layout the most backends put first wins, ties
    keeping the enum order. An empty intersection is a hard error.
    """
    return _merge_supported_layouts(
        [
            layouts
            for backend in backends
            if (layouts := backend.supported_kv_cache_layouts()) is not None
        ]
        or [_DEFAULT_LAYOUT_PREFERENCE]
    )


def _merge_supported_layouts(
    supported_layouts_lists: Sequence[Sequence[KVCacheLayout]],
) -> list[KVCacheLayout]:
    """Layouts in every supported set, merged as in
    `get_supported_kv_cache_layouts`."""
    first = supported_layouts_lists[0]
    if all(layouts == first for layouts in supported_layouts_lists[1:]):
        return list(first)

    priorities: dict[KVCacheLayout, int] = defaultdict(int)
    for preferred_layout, *_ in supported_layouts_lists:
        priorities[preferred_layout] += 1
    supported_layouts = set.intersection(*map(set, supported_layouts_lists))
    candidates = sorted(
        (layout for layout in KVCacheLayout if layout in supported_layouts),
        key=lambda layout: priorities[layout],
        reverse=True,
    )
    if not candidates:
        raise ValueError(
            "No KV cache layout satisfies every supported set: "
            f"{list(map(_layout_names, supported_layouts_lists))}."
        )
    return candidates


def record_kv_cache_layout(cache_config: CacheConfig, layout_name: str) -> None:
    """Adopt a layout resolved elsewhere (the engine core) in this process."""
    layout = _layout_from_name(layout_name)
    existing = cache_config.kv_cache_layout
    if existing is not None and existing != layout.name:
        raise ValueError(
            f"KV cache layout is already resolved to {existing}; "
            f"cannot change it to {layout.name}."
        )
    cache_config.kv_cache_layout = layout.name


def resolve_kv_cache_layout(
    vllm_config: VllmConfig,
    supported_layouts: list[list[str]],
    layer_configs: Iterable[KVCacheLayerConfig] | None = None,
) -> KVCacheLayout:
    """Resolve one KV cache layout for the whole model.

    Runs once in the engine core. Every worker reports the layouts its backends
    support, most preferred first (`get_supported_kv_cache_layouts`). Pipeline
    stages hold different layers, so their lists may differ; the candidates are
    the layouts every worker supports, and the layout the most workers put first
    wins. Workers whose backends declare nothing do not vote. Specs mixing HNC
    shapes narrow the candidates to block-compact layouts. An explicit
    `VLLM_KV_CACHE_LAYOUT` must be one of the candidates or resolution fails,
    with the legacy `NHD`/`HND` names as aliases for `LBNHC`/`LBHNC`; the
    connector's preference is used when compatible and dropped with a warning
    otherwise. A layout already present on `cache_config` wins outright, and
    the result is recorded there (see `CacheConfig.kv_cache_layout`); it
    reaches workers through the `set_kv_cache_layout` RPC and
    `KVCacheConfig.kv_cache_layout`.
    """
    cache_config = vllm_config.cache_config
    if cache_config.kv_cache_layout is not None:
        return cache_config.get_resolved_kv_cache_layout()

    assert supported_layouts and all(supported_layouts), (
        "No worker reported supported KV cache layouts."
    )
    reported = [
        tuple(_layout_from_name(name) for name in names) for names in supported_layouts
    ]
    # Workers where no backend declares a set report the default preference;
    # like undeclared backends of one worker, they don't vote.
    candidates = _merge_supported_layouts(
        [layouts for layouts in reported if layouts != _DEFAULT_LAYOUT_PREFERENCE]
        or reported
    )

    # A block-compact layout means the block is densely packed in memory, so any mix of
    # specs can re-interpret HNC with different sizes as long as the total number of
    # bytes is the same. If not block-compact, each spec must agree on HNC to alias
    # the same page (this aliasing is done by the Hybrid Memory Allocator, HMA).
    # Specs without per-layer views lay out their own raw backing tensor.
    layer_configs = tuple(lc for lc in layer_configs or () if lc.spec.has_layer_views)
    kv_cache_specs = [lc.spec for lc in layer_configs]
    hnc_shapes = {
        (spec.num_heads, spec.num_states, spec.page_size_bytes)
        for spec in kv_cache_specs
    }
    if len(hnc_shapes) > 1:
        candidates = [m for m in candidates if m.is_block_compact]
        if not candidates:
            raise ValueError(
                "Specs with mixed HNC shapes need a block-compact layout, but "
                f"none is in every supported set: {supported_layouts}."
            )

    # Self-addressed per-request rings (e.g. the kpool tail) are replicated
    # state like Mamba and don't need a separate draft group.
    dcp_sharding = {
        lc.spec.dcp_sharded
        for lc in layer_configs
        if isinstance(lc.spec, AttentionSpec)
        and lc.manager_cls.uses_slot_mapping
        and lc.spec.uses_slot_mapping
    }
    page_sizes = {spec.page_size_bytes for spec in kv_cache_specs}
    is_hybrid = any(isinstance(spec, MambaSpec) for spec in kv_cache_specs)
    if len(dcp_sharding) > 1 and len(page_sizes) > 1 and not is_hybrid:
        # Sharded target and replicated draft caches need independent groups.
        # Block-outer layouts can pack those groups without equalizing pages.
        # Targets with linear-attention layers (MambaSpec: Mamba, KDA, GDN) are
        # not narrowed to block-outer layouts: they keep a layer-compact layout,
        # and page unification pads the draft's smaller pages up to the target's.
        # Their state pages force large blocks (1536 tokens for Kimi-K3 at TP8)
        # that packed attention caches cannot split into kernel blocks, and NIXL
        # cannot transfer packed rows that hold the state.
        candidates = [layout for layout in candidates if layout.is_block_outermost]
        if not candidates:
            raise ValueError(
                "DCP with a replicated draft and mixed KV page sizes requires "
                f"a block-outer KV cache layout; supported sets: {supported_layouts}."
            )

    # An extensible KV cache commits one contiguous run per layer only under a
    # block-compact layout, which KV connectors need to register its memory.
    if (
        cache_config.enable_extensible_kv_cache
        and vllm_config.kv_transfer_config is not None
    ):
        candidates = [m for m in candidates if m.is_block_compact]
        if not candidates:
            raise ValueError(
                "KV connectors with the extensible KV cache need a block-compact "
                f"layout, but none is in every supported set: {supported_layouts}."
            )

    if (requested := envs.VLLM_KV_CACHE_LAYOUT) is not None:
        layout = _layout_from_name(requested)
        if layout not in candidates:
            raise ValueError(
                f"VLLM_KV_CACHE_LAYOUT={requested} does not satisfy every "
                f"supported set; valid layouts: {_layout_names(candidates)}."
            )
    elif (connector := get_kv_connector_cache_layout(vllm_config)) is not None:
        layout = _layout_from_name(connector)
        if layout not in candidates:
            logger.warning_once(
                f"KV connector cache layout {connector} does not satisfy every "
                f"supported set; valid layouts: {_layout_names(candidates)}. "
                f"Using {candidates[0].name} instead."
            )
            layout = candidates[0]
    else:
        layout = candidates[0]

    logger.info_once("Using %s KV cache layout.", layout.name)
    cache_config.kv_cache_layout = layout.name
    return layout


@dataclass(slots=True)
class PerLayerParameters:
    """Currently, FlashInfer backend only support models in which all layers share
    the same values for the following hyperparameters. Should not be used for
    trtllm-gen backend since it supports different values for the following
    hyperparameters.
    """

    window_left: int
    logits_soft_cap: float | None
    sm_scale: float
    has_sinks: bool = False
    # has same params for all layers
    has_same_window_lefts: bool | None = field(default=None, compare=False)
    has_same_all_params: bool | None = field(default=None, compare=False)


def get_per_layer_parameters(
    vllm_config: VllmConfig, layer_names: list[str], cls_: type["AttentionImpl"]
) -> dict[str, PerLayerParameters]:
    """Scan layers in `layer_names` and determine some hyperparameters
    to use during `plan`.
    """
    layers = get_layers_from_vllm_config(
        vllm_config,
        AttentionLayerBase,  # type: ignore[type-abstract]
        layer_names,
    )
    per_layer_params: dict[str, PerLayerParameters] = {}

    for key, layer in layers.items():
        impl = find_attention_impl_variant(layer.impl, cls_)
        assert impl is not None

        # Infer hyperparameters from the attention layer
        window_size = getattr(impl, "sliding_window", None)
        window_left = window_size[0] if window_size is not None else -1
        logits_soft_cap = getattr(impl, "logits_soft_cap", None)
        sm_scale = impl.scale
        has_sinks = getattr(impl, "sinks", None) is not None

        per_layer_params[key] = PerLayerParameters(
            window_left, logits_soft_cap, sm_scale, has_sinks
        )

    return per_layer_params


def _kv_cache_read_encoding(cache_dtype: str | None) -> str | None:
    # NVFP4 scale-search variants only differ in the store kernel.
    if cache_dtype == "fp8":
        return "fp8_e4m3"
    if cache_dtype is not None and get_kv_quant_mode(cache_dtype).is_nvfp4:
        return "nvfp4"
    return cache_dtype


def get_kv_cache_dtype_from_layers(
    vllm_config: VllmConfig, layer_names: list[str]
) -> str | None:
    """Resolve the KV read encoding shared by an attention group.

    Attention groups are split by spec, which separates quantization modes but
    not encodings that share a storage layout (e.g. fp8_e4m3 vs fp8_e5m2).
    Those must not be mixed within one group.
    """
    layers = get_layers_from_vllm_config(
        vllm_config,
        AttentionLayerBase,  # type: ignore[type-abstract]
        layer_names,
    )
    cache_dtypes = {
        _kv_cache_read_encoding(getattr(layer, "kv_cache_dtype", None))
        for layer in layers.values()
    }
    if not cache_dtypes:
        return None
    if len(cache_dtypes) != 1:
        raise ValueError(
            "All layers in one attention group must share the same KV cache "
            f"dtype; got {cache_dtypes} for {layer_names}."
        )
    return cache_dtypes.pop()


def get_num_attention_heads_from_layers(
    vllm_config: VllmConfig, layer_names: list[str]
) -> int | None:
    """Per-TP-rank `num_heads` shared by the named Attention layers.

    Use in metadata builders whose plan-time allocations depend on the
    head count: the model-wide `get_num_attention_heads()` is wrong
    for models with non-uniform per-layer head counts. All layers in
    one attention group must agree on `num_heads`; this is asserted.
    Returns `None` when no matching Attention layer is found.
    """
    attn_layers = get_layers_from_vllm_config(
        vllm_config,
        AttentionLayerBase,  # type: ignore[type-abstract]
        layer_names,
    )
    if not attn_layers:
        return None
    heads = {
        cast(Any, getattr(layer, "impl", layer)).num_heads
        for layer in attn_layers.values()
    }
    assert len(heads) == 1, (
        f"All layers in one attention group must share num_heads; "
        f"got {heads} for {layer_names}."
    )
    return heads.pop()


def infer_global_hyperparameters(
    per_layer_params: dict[str, PerLayerParameters],
) -> PerLayerParameters:
    """Currently, FlashInfer backend other than trtllm-gen
    only support models in which all layers share
    the same values for the following hyperparameters:
    - `window_left`
    - `logits_soft_cap`
    - `sm_scale`

    So this function asserts that all layers share the same values for these
    hyperparameters and returns the global values.
    """
    assert len(per_layer_params) > 0, "No attention layers found in the model."

    param_sets = list(per_layer_params.values())
    global_params = param_sets[0]

    global_params.has_same_window_lefts = all(
        params.window_left == global_params.window_left for params in param_sets
    )
    global_params.has_same_all_params = all(
        params == global_params for params in param_sets
    )

    return global_params


#
# Take in `query_start_loc_np` and `seq_lens_np` and break the sequences into
# local attention blocks, where each block is passed to the attention kernel
# as an independent local ("virtual") batch item.
#
# For example, if are performing a chunked prefill a batch of 3 sequences:
#   q_seqlens  = [4, 10, 5]
#   kv_seqlens = [6, 17, 9]
# Then normally for regular attention we would compute with an attention mask
#  for batch idx 0 (q_seqlens = 4, kv_seqlens = 6) like:
#   batch idx: 0 (q_seqlens = 4, kv_seqlens = 6)
#        k_toks >   0 1 2 3 4 5
#        q_toks v  _____________
#               0 | 1 1 1
#               1 | 1 1 1 1
#               2 | 1 1 1 1 1
#               3 | 1 1 1 1 1 1
#
# for local attention (with attn_chunk_size = 4) we would compute with an
#  attention mask like:
#   batch idx: 0  (q_seqlens = 4, kv_seqlens = 6, attn_chunk_size = 4)
#        k_toks >   0 1 2 3 4 5
#        q_toks v  _____________
#               0 | 1 1 1
#               1 | 1 1 1 1
#               2 |         1
#               3 |         1 1
#
# We can simulate this mask using standard flash-attention by breaking the
#  sequences into local ("virtual") batches, where each local batch item is a
#  local attention block, so in this case batch idx 0 would be broken up into:
#
#   local-batch idx: 0 (q_seqlens = 2, kv_seqlens = 4)  (batch 0)
#        k_toks >   0 1 2 3
#        q_toks v  _____________
#               0 | 1 1 1
#               1 | 1 1 1 1
#   local-batch idx: 1 (q_seqlens = 2, kv_seqlens = 2) (batch 0)
#        k_toks >   4 5
#        q_toks v  _____________
#               2 | 1
#               3 | 1 1
#
# e.g. if we have:
#   attn_chunk_size = 4
#   query_start_loc_np = [0, 4, 14, 19] (q_seqlens = [4, 10, 5])
# Then this function would return:
#                           __b0__  ______b1______  __b2__ < orig batch indices
#   q_seqlens_local    = [   2,  2,  1,  4,  4,  1,  4,  1]
#   cu_seqlens_q_local = [0, 4,  6, 10, 14, 18, 19, 23, 24]
#   seqlens_k_local    = [   4,  2,  4,  4,  4,  1,  4,  1]
#   block_table_local  : shape[local_virtual_batches, pages_per_local_batch]
def make_local_attention_virtual_batches(
    attn_chunk_size: int,
    common_attn_metadata: CommonAttentionMetadata,
    block_size: int = 0,
) -> tuple[CommonAttentionMetadata, Callable[[torch.Tensor], torch.Tensor]]:
    query_start_loc_np = common_attn_metadata.query_start_loc_cpu.numpy()
    with gpu_sync_allowed():
        # TODO see https://github.com/vllm-project/vllm/pull/31852
        seq_lens_np = common_attn_metadata.seq_lens.cpu().numpy()
    block_table = common_attn_metadata.block_table_tensor
    device = common_attn_metadata.query_start_loc.device

    q_seqlens = query_start_loc_np[1:] - query_start_loc_np[:-1]
    actual_batch_size = seq_lens_np.shape[0]

    # Handle if we are starting in the middle of a local attention block,
    #  we assume q_seqlens > 0 (for all elements), for each batch idx we compute
    #  the number of tokens that are not in the first local attention block and
    #  then we can simply use a cdiv for the rest.
    # For example if we have:
    #   attn_chunk_size = 4
    #   q_seqlens = [4, 10, 5]
    #   k_seqlens = [6, 17, 9]
    # Then we would get:
    #   new_tokens_in_first_block = [2, 1, 4]
    #   local_blocks = [2, 4, 2]
    q_tokens_in_first_block = np.minimum(
        attn_chunk_size - ((seq_lens_np - q_seqlens) % attn_chunk_size), q_seqlens
    ).astype(np.int32)
    tokens_in_last_block = attn_chunk_size + (seq_lens_np % -attn_chunk_size)
    local_blocks = 1 + cdiv(q_seqlens - q_tokens_in_first_block, attn_chunk_size)

    # Once we know the number of local blocks we can compute the request spans
    #  for each batch idx, we can figure out the number of "virtual" requests we
    #  have to make,
    # For the above example we would get:
    #   seqlens_q_local = [2, 2, 1, 4, 4, 1, 4, 1]
    #
    # First Get batched arange. (E.g., [2, 4, 2] -> [0, 1, 0, 1, 2, 3, 0, 1])
    #   (TODO: make a utility to share this code with _prepare_inputs)
    # arange step 1. [2, 4, 2] -> [2, 6, 8]
    cu_num_blocks = np.cumsum(local_blocks)
    virtual_batches = cu_num_blocks[-1]
    # arange step 2. [2, 6, 8] -> [0, 0, 2, 2, 2, 2, 6, 6]
    block_offsets = np.repeat(cu_num_blocks - local_blocks, local_blocks)
    # arange step 3. [0, 1, 0, 1, 2, 3, 0, 1]
    arange = np.arange(virtual_batches, dtype=np.int32) - block_offsets
    # also compute reverse arange (i.e. [1, 0, 3, 2, 1, 0, 1, 0])
    rarange = np.repeat(local_blocks, local_blocks) - arange - 1
    # Then we can compute the seqlens_q_local, handling the fact that the
    #  first and last blocks could be partial
    seqlens_q_local = np.repeat(q_seqlens - q_tokens_in_first_block, local_blocks)
    # set the first block since this may be a partial block
    seqlens_q_local[arange == 0] = q_tokens_in_first_block
    # set the remaining blocks
    seqlens_q_local[arange > 0] = np.minimum(
        seqlens_q_local - attn_chunk_size * (arange - 1), attn_chunk_size
    )[arange > 0]

    # convert from q_seqlens to cu_seqlens_q
    cu_seqlens_q_local = np.empty(virtual_batches + 1, dtype=np.int32)
    np.cumsum(seqlens_q_local, out=cu_seqlens_q_local[1:])
    cu_seqlens_q_local[0] = 0

    # compute the seqlens_k_local,
    #  basically a full local attention block for all but the last block in each
    #  batch
    # For our example this will be:
    #   seqlens_k_local = [4, 2, 4, 4, 4, 1, 4, 1]
    seqlens_k_local = np.full(cu_num_blocks[-1], attn_chunk_size, dtype=np.int32)
    seqlens_k_local[cu_num_blocks - 1] = tokens_in_last_block
    k_seqstarts_absolute = np.repeat(seq_lens_np, local_blocks) - (
        rarange * attn_chunk_size + np.repeat(tokens_in_last_block, local_blocks)
    )
    # For the example the local attention blocks start at:
    #                           _b0_  _____b1_____  _b2_
    #   k_seqstarts_absolute = [0, 4, 4, 8, 12, 16, 4, 8]
    block_starts = k_seqstarts_absolute // block_size
    assert attn_chunk_size % block_size == 0, (
        f"attn_chunk_size {attn_chunk_size} is not divisible by block_size {block_size}"
    )
    pages_per_local_batch = attn_chunk_size // block_size

    # Create a block_table for the local attention blocks
    # For out example if we have a block-table like (assuming block_size=2):
    #   block_table = [
    #     [ 0,  1,  2,  3,  4,  5,  6,  7,  8,  9],  < batch 0
    #     [10, 11, 12, 13, 14, 15, 16, 17, 18, 19],  < batch 1
    #     [20, 21, 22, 23, 24, 25, 26, 27, 28, 29],  < batch 2
    #   ]
    # Then for the local batches we would want a block-table like
    #   block_table_local = [
    #     [  0,  1 ], < local-batch 0, (batch 0, starting from k[0])
    #     [  2,  3 ], < local-batch 1, (batch 0, starting from k[4])
    #     [ 12, 13 ], < local-batch 2, (batch 1, starting from k[4])
    #     [ 14, 15 ], < local-batch 3, (batch 1, starting from k[8])
    #     [ 16, 17 ], < local-batch 4, (batch 1, starting from k[12])
    #     [ 18, 19 ], < local-batch 5, (batch 1, starting from k[16])
    #     [ 22, 23 ], < local-batch 6, (batch 2, starting from k[4])
    #     [ 24, 25 ], < local-batch 7, (batch 2, starting from k[8])
    #   ]
    block_indices = block_starts[:, None] + np.arange(
        pages_per_local_batch, dtype=np.int32
    )
    block_indices = block_indices.reshape(-1).clip(max=block_table.shape[1] - 1)
    batch_indices = np.repeat(
        np.arange(actual_batch_size, dtype=np.int32),
        local_blocks * pages_per_local_batch,
    )

    # NOTE: https://github.com/pytorch/pytorch/pull/160256 causes performance
    # regression when using numpy arrays (batch and block indices) to index into
    # torch tensor (block_table). As a workaround, convert numpy arrays to torch
    # tensor first, which recovers perf.
    # Upload the index tensors to the block_table's device up-front so that the
    # fancy indexing below doesn't implicitly force a synchronous H2D copy.
    batch_indices_torch = async_tensor_h2d(batch_indices, device=device)
    block_indices_torch = async_tensor_h2d(block_indices, device=device)

    # Save as a lambda so we can return this for update_block_table
    make_block_table = lambda block_table: block_table[
        batch_indices_torch, block_indices_torch
    ].view(virtual_batches, -1)
    block_table_local = make_block_table(block_table)

    query_start_loc_cpu = torch.from_numpy(cu_seqlens_q_local)
    seq_lens_cpu = torch.from_numpy(seqlens_k_local)
    max_seq_len = int(seq_lens_cpu.max())

    return CommonAttentionMetadata(
        query_start_loc_cpu=query_start_loc_cpu,
        query_start_loc=async_tensor_h2d(query_start_loc_cpu, device=device),
        seq_lens=async_tensor_h2d(seq_lens_cpu, device=device),
        num_reqs=len(seq_lens_cpu),
        num_actual_tokens=common_attn_metadata.num_actual_tokens,
        max_query_len=seqlens_q_local.max(),
        max_seq_len=max_seq_len,
        block_table_tensor=block_table_local,
        slot_mapping=common_attn_metadata.slot_mapping,
        causal=True,
        seq_lens_cpu_upper_bound=seq_lens_cpu,
    ), make_block_table


def make_kv_sharing_fast_prefill_common_attn_metadata(
    common_attn_metadata: CommonAttentionMetadata,
) -> CommonAttentionMetadata:
    if common_attn_metadata.max_query_len == 1:
        # All requests are decode (assume 1 token for now)
        # Skip computing fast prefill path
        return common_attn_metadata

    if (
        common_attn_metadata.logits_indices_padded is None
        or common_attn_metadata.num_logits_indices is None
    ):
        # Fast prefill not armed for this step (e.g. cudagraph capture, or a
        # pure-decode step): run the KV-sharing layers on the full batch.
        return common_attn_metadata

    logits_indices_padded = common_attn_metadata.logits_indices_padded
    num_logits_indices = common_attn_metadata.num_logits_indices
    # Get rid of CUDAGraph padding, if any
    logits_indices = logits_indices_padded[:num_logits_indices]
    num_reqs = common_attn_metadata.num_reqs
    query_start_loc = common_attn_metadata.query_start_loc
    # Example inputs
    # num_reqs: 3
    # generation_indices:  [14, 18, 19, 27]
    # query_start_loc: [0, 15, 20, 28]
    # seq_lens:        [41, 31, 40]

    # When there are zero logits, all requests have 0 query tokens.
    # When each request samples a single token, query_start_loc is a unit-step range.
    decode_max_query_len: int
    if num_logits_indices == 0:
        decode_query_start_loc = torch.zeros(
            num_reqs + 1, device=query_start_loc.device, dtype=query_start_loc.dtype
        )
        decode_query_start_loc_cpu = torch.zeros(
            num_reqs + 1, device="cpu", dtype=query_start_loc.dtype
        )
        decode_max_query_len = 0
        total_num_decode_tokens = 0
    elif (
        common_attn_metadata.max_logits_per_req == 1 and num_logits_indices == num_reqs
    ):
        decode_query_start_loc = torch.arange(
            0, num_reqs + 1, device=query_start_loc.device, dtype=query_start_loc.dtype
        )
        decode_query_start_loc_cpu = torch.arange(
            0, num_reqs + 1, device="cpu", dtype=query_start_loc.dtype
        )
        decode_max_query_len = 1
        total_num_decode_tokens = num_reqs
    elif (
        common_attn_metadata.cu_num_logits_np is not None
        and len(common_attn_metadata.cu_num_logits_np) >= num_reqs + 1
    ):
        # Host cumulative logit offsets are known without a GPU sync (except
        # adaptive verification, which passes cu_num_logits_np=None).
        cu_np = np.ascontiguousarray(
            common_attn_metadata.cu_num_logits_np[: num_reqs + 1]
        )
        decode_query_start_loc_cpu = torch.from_numpy(cu_np).to(
            dtype=query_start_loc.dtype
        )
        if query_start_loc.device.type == "cpu":
            decode_query_start_loc = decode_query_start_loc_cpu
        else:
            decode_query_start_loc = async_tensor_h2d(
                cu_np, device=query_start_loc.device, dtype=query_start_loc.dtype
            )
        total_num_decode_tokens = num_logits_indices
        assert common_attn_metadata.max_logits_per_req is not None
        decode_max_query_len = common_attn_metadata.max_logits_per_req
    else:
        # Multiple decode indices per request (e.g. speculative decode)
        # Find how many decode indices belong to each request.
        # Avoid `torch.bincount` here — on CUDA it forces a sync to determine
        # the output size. `scatter_add_` into a preallocated buffer stays async.
        request_ids = torch.bucketize(logits_indices, query_start_loc[1:], right=True)

        num_decode_tokens = torch.zeros(
            num_reqs, dtype=request_ids.dtype, device=request_ids.device
        )
        num_decode_tokens.scatter_add_(
            0, request_ids.to(num_decode_tokens.dtype), torch.ones_like(request_ids)
        )

        decode_query_start_loc = torch.empty(
            num_reqs + 1, device=query_start_loc.device, dtype=query_start_loc.dtype
        )

        decode_query_start_loc[:1].fill_(0)  # Avoid sync from scalar assignment.
        decode_query_start_loc[1:] = torch.cumsum(num_decode_tokens, dim=0)

        total_num_decode_tokens = num_logits_indices
        assert common_attn_metadata.max_logits_per_req is not None
        decode_max_query_len = common_attn_metadata.max_logits_per_req
        # TODO fix this sync
        with gpu_sync_allowed():
            decode_query_start_loc_cpu = decode_query_start_loc.cpu()

    common_attn_metadata = CommonAttentionMetadata(
        query_start_loc=decode_query_start_loc,
        query_start_loc_cpu=decode_query_start_loc_cpu,
        seq_lens=common_attn_metadata.seq_lens,
        num_reqs=num_reqs,
        num_actual_tokens=total_num_decode_tokens,
        max_query_len=decode_max_query_len,
        max_seq_len=common_attn_metadata.max_seq_len,
        block_table_tensor=common_attn_metadata.block_table_tensor,
        slot_mapping=common_attn_metadata.slot_mapping,
        causal=common_attn_metadata.causal,
        logits_cg_mode=common_attn_metadata.logits_cg_mode,
        encoder_seq_lens=common_attn_metadata.encoder_seq_lens,
        encoder_seq_lens_cpu=common_attn_metadata.encoder_seq_lens_cpu,
        dcp_local_seq_lens=common_attn_metadata.dcp_local_seq_lens,
        dcp_local_seq_lens_cpu_upper_bound=(
            common_attn_metadata.dcp_local_seq_lens_cpu_upper_bound
        ),
        positions=(
            common_attn_metadata.positions[logits_indices]
            if common_attn_metadata.positions is not None
            else None
        ),
        is_prefilling=common_attn_metadata.is_prefilling,
        seq_lens_cpu_upper_bound=common_attn_metadata.seq_lens_cpu_upper_bound,
        req_idx=common_attn_metadata.req_idx,
        mm_req_doc_ranges=None,
        rswa_prefix_lens=common_attn_metadata.rswa_prefix_lens,
    )
    return common_attn_metadata


def split_decodes_prefills_and_extends(
    common_attn_metadata: CommonAttentionMetadata,
    decode_threshold: int = 1,
) -> tuple[int, int, int, int, int, int]:
    """Splits a batch whose decodes lead into decodes, extends and prefills.

    Decodes are the leading run under decode_threshold, prefills the trailing
    run with no computed context, extends everything in between. MRV2 does not
    order the latter two, so extends may contain context-less requests; the
    extend path handles them.

    Args:
        common_attn_metadata: CommonAttentionMetadata object containing the
            batch metadata.
        decode_threshold: The maximum query length to be considered a decode.

    Returns:
        num_decodes: The number of decode requests.
        num_extends: The number of extend requests.
        num_prefills: The number of prefill requests.
        num_decode_tokens: The number of tokens in the decode requests.
        num_extend_tokens: The number of tokens in the extend requests.
        num_prefill_tokens: The number of tokens in the prefill requests.

    """
    max_query_len = common_attn_metadata.max_query_len
    num_reqs = common_attn_metadata.num_reqs
    num_tokens = common_attn_metadata.num_actual_tokens
    query_start_loc = common_attn_metadata.query_start_loc_cpu

    if max_query_len <= decode_threshold:
        return num_reqs, 0, 0, num_tokens, 0, 0

    # The bound only ever overstates, so seq_len > query_len still means context.
    assert common_attn_metadata.seq_lens_cpu_upper_bound is not None
    seq_lens = common_attn_metadata.seq_lens_cpu_upper_bound

    query_lens = query_start_loc[1 : num_reqs + 1] - query_start_loc[:num_reqs]
    is_decode = query_lens <= decode_threshold
    # max_query_len can overstate, so argmin below would report 0 decodes here.
    if bool(is_decode.all()):
        return num_reqs, 0, 0, num_tokens, 0, 0

    # Only the leading run: MRV1 places short new prompts at the end.
    num_decodes = int(is_decode.int().argmin().item())

    has_context = seq_lens[num_decodes:num_reqs] > query_lens[num_decodes:]
    if bool(has_context.any()):
        last_with_context = len(has_context) - 1
        last_with_context -= int(has_context.flip(0).int().argmax().item())
        first_prefill = num_decodes + last_with_context + 1
    else:
        first_prefill = num_decodes

    num_extends = first_prefill - num_decodes
    num_prefills = num_reqs - first_prefill
    num_decode_tokens = int(query_start_loc[num_decodes].item())
    num_prefill_tokens = num_tokens - int(query_start_loc[first_prefill].item())
    num_extend_tokens = num_tokens - num_decode_tokens - num_prefill_tokens
    return (
        num_decodes,
        num_extends,
        num_prefills,
        num_decode_tokens,
        num_extend_tokens,
        num_prefill_tokens,
    )


def split_decodes_and_prefills(
    common_attn_metadata: CommonAttentionMetadata,
    decode_threshold: int = 1,
    require_uniform: bool = False,
    treat_short_extends_as_decodes: bool = True,
) -> tuple[int, int, int, int]:
    """Assuming a reordered batch, finds the boundary between prefill and decode
    requests.

    The batch is expected to be ordered as:
        decode → short_extend → long_extend → prefill

    Args:
        common_attn_metadata: CommonAttentionMetadata object containing the
            batch metadata.
        decode_threshold: The maximum query length to be considered a decode.
        require_uniform: If True, requires that all decode requests have the
            same query length. When set, some queries may be considered prefills
            even if they are <= decode_threshold, in order to ensure uniformity.
        treat_short_extends_as_decodes: If True (default), short extends
            (query_len <= threshold but still prefilling) are counted as
            decodes. If False, they are counted as prefills.

    Returns:
        num_decodes: The number of decode requests.
        num_prefills: The number of prefill requests.
        num_decode_tokens: The number of tokens in the decode requests.
        num_prefill_tokens: The number of tokens in the prefill requests.

    """
    max_query_len = common_attn_metadata.max_query_len
    num_reqs = common_attn_metadata.num_reqs
    num_tokens = common_attn_metadata.num_actual_tokens
    query_start_loc = common_attn_metadata.query_start_loc_cpu

    if (
        max_query_len <= decode_threshold
        and (not require_uniform or decode_threshold <= 1)
        and treat_short_extends_as_decodes
    ):
        return num_reqs, 0, num_tokens, 0

    query_lens = query_start_loc[1:] - query_start_loc[:-1]
    if query_lens[0].item() > decode_threshold:
        # first request is not decode, so no decode requests
        return 0, num_reqs, 0, num_tokens

    if require_uniform:
        # check if we are in a padded uniform batch; this is used for full-CGs, some
        # requests may have a query length of 0 but since they are padding its fine
        # to treat them as decodes (ensures num_decodes matches the captured size)
        if treat_short_extends_as_decodes and torch.all(
            (query_lens == query_lens[0]) | (query_lens == 0)
        ):
            return num_reqs, 0, num_tokens, 0  # all decodes
        is_prefill = (query_lens != query_lens[0]) & (query_lens != 0)
    else:
        is_prefill = query_lens > decode_threshold

    if not treat_short_extends_as_decodes:
        assert common_attn_metadata.is_prefilling is not None
        is_prefill |= common_attn_metadata.is_prefilling

    if not torch.any(is_prefill):
        return num_reqs, 0, num_tokens, 0

    first_prefill = is_prefill.int().argmax(dim=-1).item()
    num_decodes = first_prefill
    num_prefills = num_reqs - num_decodes
    num_decode_tokens = query_start_loc[first_prefill].item()
    num_prefill_tokens = num_tokens - num_decode_tokens
    return (num_decodes, num_prefills, num_decode_tokens, num_prefill_tokens)


def split_prefill_chunks(
    seq_lens_cpu: torch.Tensor, workspace_size: int, request_offset: int = 0
) -> list[tuple[int, int]]:
    """Split the prefill requests into chunks such that the total sequence length
    of each chunk is less than or equal to the workspace size.

    Args:
        seq_lens_cpu: The sequence lengths of the prefill requests on CPU.
        workspace_size: The maximum workspace size (in tokens) per chunk.
        request_offset: The offset to add to the request indices.

    Returns:
        A list of tuples of (reqs_start, reqs_end) representing chunk boundaries.

    """
    chunk_bounds = []
    i, n = 0, len(seq_lens_cpu)
    assert torch.all(seq_lens_cpu <= workspace_size).item()

    while i < n:
        start, chunk_total = i, 0
        while i < n and (chunk_total + (s := seq_lens_cpu[i].item())) <= workspace_size:
            chunk_total += s
            i += 1
        chunk_bounds.append((start + request_offset, i + request_offset))
    return chunk_bounds


def set_triton_ptr_range(region: torch.Tensor, *views: torch.Tensor) -> None:
    """Bound the bytes Triton kernels may access through `views`.

    Triton's AMD backend uses 32-bit buffer addressing only for pointer
    arguments within 2 GiB. It checks `ptr_range()` first and otherwise the
    size of the whole storage, so views into one large allocation (such as a
    layer of the KV cache) lose it. Each view gets the distance from its
    `data_ptr()` to the end of `region`; kernels must not access past it.
    """
    if region.numel() == 0:
        return
    last = sum((n - 1) * stride for n, stride in zip(region.shape, region.stride()))
    region_end = region.data_ptr() + (last + 1) * region.element_size()
    for view in views:
        view.ptr_range = functools.partial(int, region_end - view.data_ptr())


def reshape_query_for_spec_decode(query: torch.Tensor, batch_size: int) -> torch.Tensor:
    """Reshapes the query tensor for the specified batch size, so that
    it has shape (batch_size, seq_len, num_heads, head_dim).
    """
    assert query.dim() == 3, f"query must be 3D, got {query.dim()}D"
    total_tokens = query.shape[0]
    num_heads = query.shape[1]
    head_dim = query.shape[2]
    assert total_tokens % batch_size == 0, (
        f"{total_tokens=} is not divisible by {batch_size=}"
    )
    seq_len = total_tokens // batch_size
    return query.view(batch_size, seq_len, num_heads, head_dim)


def reshape_attn_output_for_spec_decode(attn_output: torch.Tensor) -> torch.Tensor:
    """Reshapes the attention output tensor, so that
    the batch_size and seq_len dimensions are combined.
    """
    if attn_output.dim() == 3:
        # Already in the correct shape
        return attn_output
    assert attn_output.dim() == 4, f"attn_output must be 4D, got {attn_output.dim()}D"
    total_tokens = attn_output.shape[0] * attn_output.shape[1]
    return attn_output.view(total_tokens, attn_output.shape[2], attn_output.shape[3])


@runtime_checkable
class KVSharingFastPrefillMetadata(Protocol):
    logits_indices_padded: torch.Tensor | None = None
    num_logits_indices: int | None = None
    logits_cg_mode: CUDAGraphMode | None = None


@dataclass
class _EmptyFastPrefillAttentionMetadata(
    AttentionMetadata, KVSharingFastPrefillMetadata
):
    logits_indices_padded: torch.Tensor | None = None
    num_logits_indices: int | None = 0
    logits_cg_mode: CUDAGraphMode | None = CUDAGraphMode.NONE


def _compact_zero_logit_reqs(
    fast_meta: CommonAttentionMetadata,
) -> CommonAttentionMetadata:
    """Drop requests with 0 query tokens so attention backends never inspect
    unassigned block-table rows for empty queries."""
    q_lens_cpu = fast_meta.query_start_loc_cpu[1:] - fast_meta.query_start_loc_cpu[:-1]
    if q_lens_cpu.numel() == 0 or int(q_lens_cpu.min().item()) > 0:
        return fast_meta

    keep_cpu = q_lens_cpu > 0
    idx_cpu = torch.nonzero(keep_cpu, as_tuple=False).squeeze(-1)
    idx_np = idx_cpu.numpy()
    num_active_reqs = int(idx_cpu.numel())
    active_q_lens_cpu = q_lens_cpu[idx_cpu]
    active_qsl_cpu = torch.empty(
        num_active_reqs + 1,
        dtype=fast_meta.query_start_loc_cpu.dtype,
        device="cpu",
    )
    active_qsl_cpu[0] = 0
    torch.cumsum(active_q_lens_cpu, dim=0, out=active_qsl_cpu[1:])

    device = fast_meta.query_start_loc.device
    if device.type == "cpu":
        active_qsl_gpu = active_qsl_cpu
        idx_gpu = idx_cpu
    else:
        active_qsl_gpu = async_tensor_h2d(
            active_qsl_cpu.numpy(),
            device=device,
            dtype=active_qsl_cpu.dtype,
        )
        idx_gpu = async_tensor_h2d(
            idx_cpu,
            device=device,
            dtype=torch.int64,
        )

    def _slice_device(t: torch.Tensor | None) -> torch.Tensor | None:
        if t is None:
            return None
        return t[idx_cpu if t.device.type == "cpu" else idx_gpu]

    causal = fast_meta.causal
    if (
        isinstance(causal, torch.Tensor)
        and causal.ndim >= 1
        and causal.shape[0] >= fast_meta.num_reqs
    ):
        causal = causal[idx_cpu if causal.device.type == "cpu" else idx_gpu]

    return replace(
        fast_meta,
        query_start_loc=active_qsl_gpu,
        query_start_loc_cpu=active_qsl_cpu,
        seq_lens=fast_meta.seq_lens[idx_gpu],
        num_reqs=num_active_reqs,
        block_table_tensor=fast_meta.block_table_tensor[idx_gpu],
        causal=causal,
        encoder_seq_lens=_slice_device(fast_meta.encoder_seq_lens),
        encoder_seq_lens_cpu=(
            fast_meta.encoder_seq_lens_cpu[idx_np]
            if fast_meta.encoder_seq_lens_cpu is not None
            else None
        ),
        dcp_local_seq_lens=_slice_device(fast_meta.dcp_local_seq_lens),
        dcp_local_seq_lens_cpu_upper_bound=(
            fast_meta.dcp_local_seq_lens_cpu_upper_bound[idx_cpu]
            if fast_meta.dcp_local_seq_lens_cpu_upper_bound is not None
            else None
        ),
        is_prefilling=_slice_device(fast_meta.is_prefilling),
        seq_lens_cpu_upper_bound=(
            fast_meta.seq_lens_cpu_upper_bound[idx_cpu]
            if fast_meta.seq_lens_cpu_upper_bound is not None
            else None
        ),
        req_idx=(fast_meta.req_idx[idx_np] if fast_meta.req_idx is not None else None),
        rswa_prefix_lens=_slice_device(fast_meta.rswa_prefix_lens),
        _num_computed_tokens_cache=None,
        _token_to_req_indices_cache=None,
    )


@functools.lru_cache
def _get_fast_prefill_metadata_cls(metadata_cls: type) -> type:
    assert is_dataclass(metadata_cls)
    field_names = tuple(f.name for f in fields(metadata_cls))

    class KVSharingFastPrefillAttentionMetadata(
        metadata_cls,  # type: ignore
        KVSharingFastPrefillMetadata,
    ):
        def __init__(self, metadata, common_attn_metadata):
            for name in field_names:
                setattr(self, name, getattr(metadata, name))
            self.logits_indices_padded = common_attn_metadata.logits_indices_padded
            self.num_logits_indices = common_attn_metadata.num_logits_indices
            self.logits_cg_mode = common_attn_metadata.logits_cg_mode
            self._attention_backend_variant = getattr(
                metadata, "_attention_backend_variant", 0
            )

    return KVSharingFastPrefillAttentionMetadata


@functools.lru_cache
def create_fast_prefill_custom_backend(
    prefix: str,
    underlying_attn_backend: type[AttentionBackend],
) -> type[AttentionBackend]:
    underlying_builder = underlying_attn_backend.get_builder_cls()

    class FastPrefillAttentionBuilder(underlying_builder):
        def build(
            self,
            common_prefix_len: int,
            common_attn_metadata: CommonAttentionMetadata,
            fast_build: bool = False,
        ) -> AttentionMetadata:
            if (
                common_attn_metadata.logits_indices_padded is not None
                and common_attn_metadata.num_logits_indices == 0
            ):
                return _EmptyFastPrefillAttentionMetadata(
                    logits_indices_padded=common_attn_metadata.logits_indices_padded,
                    num_logits_indices=0,
                    logits_cg_mode=common_attn_metadata.logits_cg_mode,
                )
            new_common_attn_metadata = (
                make_kv_sharing_fast_prefill_common_attn_metadata(common_attn_metadata)
            )
            if (
                common_attn_metadata.logits_indices_padded is not None
                and (common_attn_metadata.num_logits_indices or 0) > 0
            ):
                new_common_attn_metadata = _compact_zero_logit_reqs(
                    new_common_attn_metadata
                )
            metadata = super().build(
                common_prefix_len, new_common_attn_metadata, fast_build
            )
            wrapper_cls = _get_fast_prefill_metadata_cls(metadata.__class__)
            return wrapper_cls(metadata, common_attn_metadata)

    attn_backend = subclass_attention_backend_with_overrides(
        name_prefix=prefix,
        attention_backend_cls=underlying_attn_backend,
        overrides={
            "get_builder_cls": lambda: FastPrefillAttentionBuilder,
            "_underlying_attn_backend": underlying_attn_backend,
        },
    )

    return attn_backend


def compute_causal_conv1d_metadata(
    query_start_loc_p_cpu: torch.Tensor, *, device: torch.device
) -> tuple[dict[int, dict[str, Any]], torch.Tensor, torch.Tensor]:
    # Needed for causal_conv1d. Use the CPU query_start_loc to avoid DtoH sync.
    assert query_start_loc_p_cpu.device.type == "cpu"
    seqlens = query_start_loc_p_cpu.diff()
    nums_dict: dict[int, dict[str, Any]] = {}
    batch_ptr = None
    token_chunk_offset_ptr = None
    for BLOCK_M in [8]:  # cover all BLOCK_M values
        nums = -(-seqlens // BLOCK_M)
        nums_dict[BLOCK_M] = {}
        nums_dict[BLOCK_M]["nums"] = nums
        nums_dict[BLOCK_M]["tot"] = nums.sum().item()
        mlist = np_to_pinned_tensor(np.repeat(np.arange(len(nums)), nums))
        nums_dict[BLOCK_M]["mlist"] = mlist
        mlist_len = len(nums_dict[BLOCK_M]["mlist"])
        nums_dict[BLOCK_M]["mlist_len"] = mlist_len
        MAX_NUM_PROGRAMS = max(1024, mlist_len) * 2
        offsetlist = []
        for num in nums:
            offsetlist.extend(range(num))
        offsetlist = torch.tensor(offsetlist, dtype=torch.int32, pin_memory=PIN_MEMORY)
        nums_dict[BLOCK_M]["offsetlist"] = offsetlist

        if batch_ptr is None:
            # Update default value after class definition
            batch_ptr = torch.full(
                (MAX_NUM_PROGRAMS,), PAD_SLOT_ID, dtype=torch.int32, device=device
            )
            token_chunk_offset_ptr = torch.full(
                (MAX_NUM_PROGRAMS,), PAD_SLOT_ID, dtype=torch.int32, device=device
            )
        else:
            if batch_ptr.nelement() < MAX_NUM_PROGRAMS:
                batch_ptr.resize_(MAX_NUM_PROGRAMS).fill_(PAD_SLOT_ID)
                assert token_chunk_offset_ptr is not None
                token_chunk_offset_ptr.resize_(MAX_NUM_PROGRAMS).fill_(PAD_SLOT_ID)

        assert batch_ptr is not None
        batch_ptr[0:mlist_len].copy_(mlist, non_blocking=True)
        assert token_chunk_offset_ptr is not None
        token_chunk_offset_ptr[0:mlist_len].copy_(offsetlist, non_blocking=True)
        nums_dict[BLOCK_M]["batch_ptr"] = batch_ptr
        nums_dict[BLOCK_M]["token_chunk_offset_ptr"] = token_chunk_offset_ptr

    return nums_dict, batch_ptr, token_chunk_offset_ptr


def get_dcp_local_seq_lens(
    seq_lens: torch.Tensor,
    dcp_size: int = 1,
    dcp_rank: int | torch.Tensor | None = None,
    cp_kv_cache_interleave_size: int = 1,
) -> torch.Tensor:
    """While using dcp, kv_cache size stored on each rank may be different,
    use this function to calculate split decode seq_lens of each dcp rank.
    Only consider dcp now, we can extend the case of cp based on this.
    """
    seq_lens_i32 = seq_lens.to(torch.int32)
    rank_offsets: int | torch.Tensor
    if dcp_rank is None:
        rank_offsets = torch.arange(
            dcp_size,
            dtype=torch.int32,
            device=seq_lens.device,
        ).view(
            *((1,) * seq_lens_i32.dim()),
            dcp_size,
        )
        seq_lens_tiled = seq_lens_i32.unsqueeze(-1)
    elif isinstance(dcp_rank, torch.Tensor):
        assert dcp_rank.dtype == torch.int32
        assert dcp_rank.device == seq_lens.device
        assert dcp_rank.numel() == 1
        rank_offsets = dcp_rank
        seq_lens_tiled = seq_lens_i32
    else:
        # Use the Python scalar directly to avoid a synchronizing H2D copy.
        rank_offsets = dcp_rank
        seq_lens_tiled = seq_lens_i32
    base = (
        seq_lens_tiled
        // cp_kv_cache_interleave_size
        // dcp_size
        * cp_kv_cache_interleave_size
    )
    remainder = seq_lens_tiled - base * dcp_size
    remainder = torch.clip(
        remainder - rank_offsets * cp_kv_cache_interleave_size,
        0,
        cp_kv_cache_interleave_size,
    )
    dcp_local_seq_lens = base + remainder
    return dcp_local_seq_lens


@triton.jit
def dcp_local_to_global_index(local, dcp_rank, dcp_size, cp_kv_cache_interleave_size):
    """Global position of a KV slot held locally by `dcp_rank`.

    Describes the same interleaving as `get_dcp_local_seq_lens` and must
    stay consistent with it.
    """
    return (
        local // cp_kv_cache_interleave_size * (dcp_size * cp_kv_cache_interleave_size)
        + dcp_rank * cp_kv_cache_interleave_size
        + local % cp_kv_cache_interleave_size
    )


@triton.jit(
    do_not_specialize_on_alignment=["out_ptr", "block_table_ptr", "seq_lens_ptr"]
)
def _mamba_align_block_table_kernel(
    out_ptr,
    block_table_ptr,
    block_table_stride_0: tl.int64,
    block_table_stride_1,
    seq_lens_ptr,
    seq_lens_stride,
    block_size,
    n_out,
    BLOCK: tl.constexpr,
):
    """Gather the last `n_out` block-table entries of each request.

    One program per request. This replaces a five-statement PyTorch expression
    that expanded to seven kernels over a `(num_reqs,)` tensor -- one element
    in a single-request decode -- so almost all of its cost was launch
    overhead rather than work.

    Both block-table strides are passed explicitly. The expression this replaces
    was `torch.gather(block_table, 1, ...)`, which honours any layout, and
    this is a shared utility -- `gdn_attn`, `mamba_attn`, `short_conv_attn`
    and `linear_attn` all call it -- so assuming a column stride of 1 would
    silently read the wrong slots for a caller holding a non-contiguous view.
    `kimi_k3/nvidia/kda_metadata.py` passes both strides for the same reason.

    Two annotations above are load-bearing and easy to drop by accident:

    `block_table_stride_0: tl.int64`
        Without it `req_idx * block_table_stride_0` is computed in i32 --
        `program_id` is i32 and Triton specializes a stride below 2^31 to
        i32 -- so the product wraps once a row offset reaches 2^31 elements
        (a 4096 x 625000 table faults from row 3436 on MI355X).
        `torch.gather`, which this replaces, indexes in 64-bit and has no
        such limit, so narrowing it would be a regression.
        `mamba_utils.py:43` annotates its row stride the same way.

    `do_not_specialize_on_alignment` on the three pointers
        Triton puts pointer alignment in the specialization key. A view of
        `seq_lens` or `block_table_tensor` starting at a request index that
        is not a multiple of 4 is differently aligned, so a fresh variant
        JIT-compiles mid-step -- 25-28 ms cold, ~1.5 ms warm, and an error under
        `jit_monitor_mode=error`. The torch expression this replaced never
        compiled anything, so that recompile would be a regression introduced
        by this change.
    """
    req_idx = tl.program_id(0)
    seq_len = tl.load(seq_lens_ptr + req_idx * seq_lens_stride)
    # A zero-length request in a CUDA graph has an invalid block table; clamp
    # to 0 so it reads a valid row, exactly as the previous clamp_ did.
    start = tl.maximum((seq_len - 1) // block_size, 0)
    offs = tl.arange(0, BLOCK)
    mask = offs < n_out
    vals = tl.load(
        block_table_ptr
        + req_idx * block_table_stride_0
        + (start + offs) * block_table_stride_1,
        mask=mask,
        other=0,
    )
    # `out` is freshly allocated by the caller and therefore contiguous, so its
    # row stride is exactly n_out.
    tl.store(out_ptr + req_idx * n_out + offs, vals, mask=mask)


def get_attn_type_from_layers(vllm_config: VllmConfig, layer_names: list[str]) -> str:
    """The `AttentionType` shared by the given attention layers."""
    from vllm.model_executor.layers.attention import Attention

    attn_types = {
        layer.attn_type
        for layer in get_layers_from_vllm_config(
            vllm_config, Attention, layer_names
        ).values()
    }
    assert len(attn_types) == 1, f"Mixed attention types in a group: {attn_types}"
    return attn_types.pop()


def mamba_get_block_table_tensor(
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    kv_cache_spec: KVCacheSpec,
    enable_prefix_caching: bool,
    num_speculative_blocks: int,
) -> torch.Tensor:
    """Get the block table tensor for mamba kernels from the input
    common_attn_metadata.block_table_tensor.

    - Without prefix caching: input and output (#requests,
      1 + num_speculative_blocks).

    - With prefix caching: input (#requests, cdiv(max_model_len, block_size));
      output (#requests, 1 + num_speculative_blocks), which are the last
      1 + num_speculative_blocks of each request.
    """
    if not enable_prefix_caching:
        return block_table
    else:
        assert isinstance(kv_cache_spec, MambaSpec)
        # The arithmetic here is trivial -- a divide, a clamp, an arange, an
        # add, a cast and a gather -- but as PyTorch ops it was seven kernel
        # launches over a (num_reqs,) tensor, which holds a single element in a
        # one-request decode. One Triton kernel does the same work in one
        # launch. Zero-length requests in a CUDA graph still clamp to row 0.
        num_reqs = block_table.shape[0]
        n_out = 1 + num_speculative_blocks
        # The expression this replaced took its row count from `seq_lens` (a
        # `torch.gather` whose index tensor is built from it), so a mismatch
        # raised and a cross-device pair raised. Taking `num_reqs` from
        # `block_table` instead silently changed all of that: with 4 block-table
        # rows and 2 `seq_lens`, the old code returned 2 correct rows and the new
        # kernel returns 4, two of them read from memory past the end of
        # `seq_lens`; a pinned-CPU `seq_lens` with a GPU `block_table` used to
        # raise and would now be read zero-copy from host memory.
        #
        # No in-tree caller does any of that today, but this helper is shared by
        # gdn_attn, mamba_attn, short_conv_attn and linear_attn. Both are host
        # metadata, so this costs no synchronisation, and it keeps the CPU
        # branch below and the GPU kernel agreeing on the same inputs.
        assert seq_lens.shape[0] == num_reqs, (
            f"seq_lens has {seq_lens.shape[0]} rows, block_table has {num_reqs}"
        )
        assert seq_lens.device == block_table.device, (
            f"seq_lens is on {seq_lens.device}, block_table on {block_table.device}"
        )
        if not block_table.is_cuda:
            # Triton runs on the accelerator only, and this helper IS called
            # with CPU tensors: the GDN and linear-attention metadata builders
            # are unit-tested on CPU (`DEVICE = torch.device("cpu")`). The
            # expression this replaced was plain torch and handled that, so
            # keep it for the CPU path rather than narrowing the contract.
            # kimi_k3/nvidia/kda_metadata.py asserts `is_cuda` instead; a
            # shared utility cannot, because its callers legitimately pass CPU.
            start_indices = (seq_lens - 1) // kv_cache_spec.block_size
            start_indices = start_indices.clamp(min=0)
            offsets = torch.arange(n_out, device=block_table.device, dtype=torch.int32)
            return torch.gather(
                block_table, 1, (start_indices.unsqueeze(1) + offsets).to(torch.int64)
            )
        out = block_table.new_empty((num_reqs, n_out))
        if num_reqs == 0:
            return out
        _mamba_align_block_table_kernel[(num_reqs,)](
            out,
            block_table,
            block_table.stride(0),
            block_table.stride(1),
            seq_lens,
            seq_lens.stride(0),
            kv_cache_spec.block_size,
            n_out,
            BLOCK=triton.next_power_of_2(n_out),
        )
        return out
