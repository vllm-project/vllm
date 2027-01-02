# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch

import vllm.envs as envs
from vllm.config import (
    VllmConfig,
    get_layers_from_vllm_config,
)
from vllm.config.compilation import CUDAGraphMode
from vllm.logger import init_logger
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.v1.attention.backend import (
    AttentionCGSupport,
    CommonAttentionMetadata,
)
from vllm.v1.hisparse.binding import (
    init_hisparse_kv_cache,
    resolve_hisparse_specs,
)
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheLayerConfig,
    KVCacheSpec,
    KVCacheViews,
    MambaSpec,
)
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.ubatch_utils import get_num_ubatches
from vllm.v1.worker.utils import (
    AttentionGroup,
    add_kv_sharing_layers_to_kv_cache_groups,
    allocate_kv_cache,
    bind_kv_cache_to_layers,
    customize_layer_config,
    groups_with_metadata_builders,
    map_kv_caches_to_kernel_blocks,
    prepare_kernel_block_sizes,
)

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.block_table import BlockTables
    from vllm.v1.worker.gpu.cudagraph_utils import (
        BatchExecutionDescriptor,
        CudaGraphManager,
    )
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

logger = init_logger(__name__)


@dataclass(frozen=True, slots=True)
class AttentionCGSupportInfo:
    min_cg_support: AttentionCGSupport = AttentionCGSupport.ALWAYS
    min_cg_attn_backend: str | None = None

    def narrow(
        self, support: AttentionCGSupport, backend: str | None
    ) -> "AttentionCGSupportInfo":
        """Return an info tightened by `support` if it is more restrictive.

        Lets attention groups built outside `init_attn_backend` (e.g.
        encoder-only layers) contribute to the runner's cudagraph decision.
        """
        if support.value < self.min_cg_support.value:
            return AttentionCGSupportInfo(support, backend)
        return self


@dataclass(frozen=True, slots=True)
class FastPrefillBatchMetadata:
    """Per-step inputs for the KV-sharing fast prefill path."""

    logits_indices_padded: torch.Tensor
    num_logits_indices: int
    max_logits_per_req: int


class FastPrefillHelper:
    """Decides per step whether to arm the KV-sharing fast prefill path, and
    stages the logits indices it runs on.
    """

    def __init__(self, cudagraph_manager: "CudaGraphManager", max_num_tokens: int):
        self.max_num_tokens = max_num_tokens
        self.cudagraph_manager = cudagraph_manager
        self.logits_indices_buf = torch.zeros(
            max_num_tokens, dtype=torch.int32, device=cudagraph_manager.device
        )

    def prepare(
        self,
        logits_indices: torch.Tensor,
        num_reqs: int,
        cu_num_logits_np: np.ndarray,
        has_prefill: bool,
        batch_desc: "BatchExecutionDescriptor",
        num_active_loras: int = 0,
    ) -> FastPrefillBatchMetadata | None:
        if (
            not has_prefill
            or batch_desc.cg_mode == CUDAGraphMode.FULL
            or batch_desc.num_ubatches > 1
            # LoRA metadata describes the full batch, not the logits-only batch.
            or num_active_loras > 0
        ):
            return None
        buf = self.logits_indices_buf
        num_logits = logits_indices.shape[0]
        assert num_logits > 0
        buf[:num_logits].copy_(logits_indices)
        # There might be leftover indices in buf[num_logits:] from previous
        # iterations. Broadcast the scalar GPU-side to keep them valid.
        buf[num_logits:] = logits_indices[-1]
        # Pad so the model's KV-sharing layers run their reduced (logits-only)
        # batch at a captured piecewise cudagraph size. Pre-capture, or with
        # cudagraphs off, dispatch returns the unpadded count.
        desc = self.cudagraph_manager.dispatch(
            num_reqs=num_reqs,
            num_tokens=num_logits,
            uniform_token_count=None,
            num_active_loras=num_active_loras,
        )
        num_logits_padded = min(desc.num_tokens, self.max_num_tokens)
        return FastPrefillBatchMetadata(
            logits_indices_padded=buf[:num_logits_padded],
            num_logits_indices=num_logits,
            # Largest per-request logits count, known on the host.
            max_logits_per_req=int(np.diff(cu_num_logits_np).max()),
        )


def get_kv_cache_layer_configs(
    vllm_config: VllmConfig,
) -> dict[str, KVCacheLayerConfig]:
    layer_configs: dict[str, KVCacheLayerConfig] = {}
    layer_type = cast(type[Any], AttentionLayerBase)
    attn_layers = get_layers_from_vllm_config(vllm_config, layer_type)
    parallel_config = vllm_config.parallel_config
    use_dcp = parallel_config.max_dcp_size > 1
    for layer_name, attn_module in attn_layers.items():
        if attn_module.kv_sharing_target_layer_name:
            # This layer will use KV cache of the sharing target layer.
            continue
        # Skip modules that don't need KV cache (eg encoder-only attention)
        if layer_config := attn_module.get_kv_cache_config(vllm_config):
            layer_config = customize_layer_config(
                attn_module.get_attn_backend(), layer_config, layer_name
            )
            group_config = parallel_config.for_group(attn_module.parallel_group)
            if use_dcp and group_config.decode_context_parallel_size == 1:
                spec = replace(layer_config.spec, dcp_sharded=False)
                layer_config = replace(layer_config, spec=spec)
            if attn_module.is_draft_layer:
                layer_config = replace(layer_config, is_draft=True)
            layer_configs[layer_name] = layer_config
    if vllm_config.attention_config.hisparse_config is not None:
        layer_configs = resolve_hisparse_specs(vllm_config, layer_configs, attn_layers)
    return layer_configs


def warn_if_kv_cache_dtype_recipe_unused(vllm_config: VllmConfig) -> None:
    """KV cache dtype recipes assume interleaved full-attention and
    sliding-window layers; otherwise one of the two dtypes goes unused."""
    cache_config = vllm_config.cache_config
    if cache_config.sliding_window_cache_dtype is None:
        return
    attn_layers = get_layers_from_vllm_config(vllm_config, Attention)
    is_sliding = [layer.sliding_window is not None for layer in attn_layers.values()]
    if any(is_sliding) and not all(is_sliding):
        return
    layout, dtype = (
        ("only sliding-window", cache_config.sliding_window_cache_dtype)
        if any(is_sliding)
        else ("no sliding-window", cache_config.cache_dtype)
    )
    logger.warning_once(
        "The KV cache dtype recipe targets models that interleave "
        "full-attention and sliding-window layers, but this model has %s "
        "attention layers. Use --kv-cache-dtype %s instead.",
        layout,
        dtype,
    )


def get_shared_kv_cache_layers(vllm_config: VllmConfig) -> dict[str, str]:
    layer_type = cast(type[Any], AttentionLayerBase)
    attn_layers = get_layers_from_vllm_config(vllm_config, layer_type)
    return {
        layer_name: kv_tgt_layer
        for layer_name, attn_module in attn_layers.items()
        if (kv_tgt_layer := getattr(attn_module, "kv_sharing_target_layer_name", None))
    }


def get_kv_sharing_fast_prefill_eligible_layers(
    vllm_config: VllmConfig, draft_layer_names: set[str] | None = None
) -> set[str]:
    """Trailing run of KV-sharing layers, eligible for fast prefill.

    In You Only Cache Once (https://arxiv.org/abs/2405.05254) or other similar
    KV sharing setups, only the layers that generate KV caches are involved in
    the prefill phase, enabling prefill to early exit. Layers are registered in
    execution order, so the eligible layers are the contiguous suffix of
    KV-sharing layers.

    Speculator draft layers register after the target model's layers (and may
    themselves share KV), so they are excluded from the walk.
    """
    if not vllm_config.cache_config.kv_sharing_fast_prefill:
        return set()
    shared_kv_cache_layers = get_shared_kv_cache_layers(vllm_config)
    if not shared_kv_cache_layers:
        return set()
    eligible_layers: set[str] = set()
    attn_layers = get_layers_from_vllm_config(vllm_config, Attention)
    for layer_name in reversed(attn_layers):
        if draft_layer_names is not None and layer_name in draft_layer_names:
            continue
        if layer_name not in shared_kv_cache_layers:
            break
        eligible_layers.add(layer_name)
    return eligible_layers


def check_spec_tree_support(
    attn_groups: list[list[AttentionGroup]],
    draft_layer_names: set[str],
) -> None:
    """Fail closed for a speculator that drafts trees: every target layer's
    backend, recurrent ones included, must verify them. Draft layers verify
    nothing, even when they share a KV cache group with target layers."""
    unsupported = sorted(
        {
            group.backend.get_name()
            for groups in attn_groups
            for group in groups
            if not group.backend.supports_spec_tree_verify
            and not draft_layer_names.issuperset(group.layer_names)
        }
    )
    if unsupported:
        raise ValueError(
            "The speculator drafts trees, but the target attention backend(s) "
            f"{', '.join(unsupported)} do not verify them."
        )


def init_attn_backend(
    kv_cache_config: KVCacheConfig,
    vllm_config: VllmConfig,
    device: torch.device,
    active_layer_names: set[str] | None = None,
    draft_layer_names: set[str] | None = None,
    kernel_block_sizes: list[int] | None = None,
    no_attn_metadata_layer_names: Collection[str] = (),
) -> tuple[list[list[AttentionGroup]], AttentionCGSupportInfo, list[int]]:
    # Phase 1: discover attention groups for each kv cache group.
    attn_groups: list[list[AttentionGroup]] = []

    # Add KV-sharing layers to their target's kv cache group so they are
    # discovered alongside the target layer in Phase 1 below.
    shared_kv_cache_layers = get_shared_kv_cache_layers(vllm_config)
    add_kv_sharing_layers_to_kv_cache_groups(
        shared_kv_cache_layers, kv_cache_config.kv_cache_groups
    )
    fast_prefill_eligible_layers = get_kv_sharing_fast_prefill_eligible_layers(
        vllm_config, draft_layer_names
    )

    # Phase 1: discover attention groups for each kv cache group.
    for kv_cache_group_id, kv_cache_group_spec in enumerate(
        kv_cache_config.kv_cache_groups
    ):
        layer_names = kv_cache_group_spec.layer_names
        if not all(
            spec.has_layer_views for spec in kv_cache_group_spec.kv_cache_specs.values()
        ):
            attn_groups.append([])
            continue
        if active_layer_names is not None:
            layer_names = list(active_layer_names.intersection(layer_names))

        layer_type = cast(type[Any], AttentionLayerBase)
        attn_layers = get_layers_from_vllm_config(vllm_config, layer_type, layer_names)

        group_map: dict[tuple[tuple[str, str], KVCacheSpec, int], AttentionGroup] = {}
        group_order: list[tuple[tuple[str, str], KVCacheSpec, int]] = []

        for layer_name in layer_names:
            attn_backend = attn_layers[layer_name].get_attn_backend()
            if (
                envs.VLLM_BATCH_INVARIANT
                and not attn_backend.supports_batch_invariance()
            ):
                raise RuntimeError(
                    "VLLM batch_invariant mode is not supported for "
                    f"{attn_backend.get_name()}."
                )
            if layer_name in fast_prefill_eligible_layers:
                attn_backend = attn_backend.get_fast_prefill_backend_cls()

            layer_kv_cache_spec = kv_cache_group_spec.kv_cache_specs[layer_name]

            # Split on per-rank num_heads_q so layers with different Q-head
            # counts (e.g. a spec-decode draft head and its target) get separate
            # metadata builders.
            num_heads_q = getattr(attn_layers[layer_name], "num_heads", 0)
            key = (attn_backend.full_cls_name(), layer_kv_cache_spec, num_heads_q)
            if key not in group_map:
                group_map[key] = AttentionGroup(
                    attn_backend, [layer_name], layer_kv_cache_spec, kv_cache_group_id
                )
                group_order.append(key)
            else:
                group_map[key].layer_names.append(layer_name)

        attn_groups.append([group_map[key] for key in group_order])

    # Phase 2: pick a kernel block size per kv cache group that is supported
    # by all backends within that group.
    if kernel_block_sizes is None:
        kernel_block_sizes = prepare_kernel_block_sizes(kv_cache_config, attn_groups)

    # Phase 3: create metadata builders and determine cudagraph support.
    attn_backend_workspace: torch.Tensor | None = None
    for kv_cache_group_id, groups in enumerate(attn_groups):
        kernel_block_size: int | None = None
        if kv_cache_group_id < len(kernel_block_sizes):
            kernel_block_size = kernel_block_sizes[kv_cache_group_id]
        for group in groups:
            group.create_metadata_builders(
                vllm_config=vllm_config,
                device=device,
                kernel_block_size=kernel_block_size,
                kv_cache_group=kv_cache_config.kv_cache_groups[kv_cache_group_id],
                # Microbatches build attention metadata concurrently, and some
                # builders keep the prepared metadata on themselves (MLA stores
                # it on the prefill backend), so each ubatch needs its own.
                # Layers in no_attn_metadata_layer_names get none and keep their
                # kernel-block layout.
                num_metadata_builders=(
                    0
                    if set(group.layer_names).issubset(no_attn_metadata_layer_names)
                    else get_num_ubatches(vllm_config.parallel_config)
                ),
            )
            # The microbatches' builders share the workspace: they all issue
            # attention on the one compute stream the threads hand off, so the
            # buffer is written serially, as it already is across steps.
            for builder in group.metadata_builders:
                if attn_backend_workspace is None:
                    if hasattr(builder, "_get_workspace_buffer"):
                        attn_backend_workspace = builder._get_workspace_buffer()
                elif hasattr(builder, "set_workspace_buffer"):
                    builder.set_workspace_buffer(attn_backend_workspace)
    attn_cg_support_info = get_attn_cg_support(attn_groups, vllm_config)
    return attn_groups, attn_cg_support_info, kernel_block_sizes


def get_attn_cg_support(
    attn_groups: list[list[AttentionGroup]],
    vllm_config: VllmConfig,
    checked_layer_names: set[str] | None = None,
) -> AttentionCGSupportInfo:
    """Return the weakest CUDA graph support among the checked layers."""
    min_cg_support = AttentionCGSupport.ALWAYS
    min_cg_attn_backend = None
    for groups in attn_groups:
        for group in groups_with_metadata_builders(groups):
            if checked_layer_names is not None and checked_layer_names.isdisjoint(
                group.layer_names
            ):
                continue
            builder = group.get_metadata_builder(0)
            cg_support = builder.get_cudagraph_support(
                vllm_config,
                group.kv_cache_spec,
            )
            if cg_support.value < min_cg_support.value:
                min_cg_support = cg_support
                min_cg_attn_backend = group.backend.__name__
    return AttentionCGSupportInfo(
        min_cg_support=min_cg_support,
        min_cg_attn_backend=min_cg_attn_backend,
    )


def get_query_lens_mismatch_unsupported_backend(
    attn_groups: list[list[AttentionGroup]],
    checked_layer_names: set[str] | None = None,
) -> str | None:
    """Name the first backend needing the CPU query lengths to be exact, if any.

    The attention selector already excludes these when adaptive verification is
    enabled, but models that hard-wire their backend never consult it. See
    AttentionBackend.supports_device_cpu_query_lens_mismatch().
    """
    for groups in attn_groups:
        for group in groups:
            if checked_layer_names is not None and checked_layer_names.isdisjoint(
                group.layer_names
            ):
                continue
            if not group.backend.supports_device_cpu_query_lens_mismatch():
                return group.backend.__name__
    return None


def get_varlen_cudagraph_unsupported_backend(
    attn_groups: list[list[AttentionGroup]],
    vllm_config: VllmConfig,
    max_query_len: int,
    checked_layer_names: set[str] | None = None,
) -> tuple[str, int | None] | None:
    """Name the first backend whose FULL cudagraphs cannot replay decode batches
    of 1 to max_query_len tokens per request, with its bound, if any.

    ALWAYS builders replay any batch; the others need a bound of at least
    max_query_len. See AttentionMetadataBuilder.get_varlen_cudagraph_max_query_len().
    """
    for groups in attn_groups:
        for group in groups_with_metadata_builders(groups):
            if checked_layer_names is not None and checked_layer_names.isdisjoint(
                group.layer_names
            ):
                continue
            builder = group.get_metadata_builder(0)
            spec = group.kv_cache_spec
            support = builder.get_cudagraph_support(vllm_config, spec)
            if support == AttentionCGSupport.ALWAYS:
                continue
            bound = (
                # NEVER means never, whatever an inherited override says.
                None
                if support == AttentionCGSupport.NEVER
                else builder.get_varlen_cudagraph_max_query_len(vllm_config, spec)
            )
            if bound is None or bound < max_query_len:
                return group.backend.__name__, bound
    return None


def init_kv_cache(
    forward_context: dict[str, Any],
    kv_cache_config: KVCacheConfig,
    device: torch.device,
    kernel_block_sizes: list[int],
    vllm_config: VllmConfig,
    kv_cache_allocation_context: AbstractContextManager | None = None,
    *,
    block_tables: "BlockTables | None" = None,
    attn_groups: Iterable[AttentionGroup] = (),
    allocate: Callable[[int], torch.Tensor] | None = None,
) -> KVCacheViews:
    allocation_context = kv_cache_allocation_context or nullcontext()
    with allocation_context:
        if vllm_config.attention_config.hisparse_config is not None:
            assert block_tables is not None
            kv_caches = init_hisparse_kv_cache(
                kv_cache_config,
                device,
                kernel_block_sizes,
                vllm_config,
                forward_context,
                block_tables,
                allocate=allocate,
            )
        else:
            kv_caches = allocate_kv_cache(
                kv_cache_config,
                device,
                vllm_config.cache_config.get_resolved_kv_cache_layout(),
                kernel_block_sizes,
                allocate=allocate,
            )
    bind_kv_caches(
        kv_caches, forward_context, kv_cache_config, vllm_config, attn_groups
    )
    return kv_caches


def bind_kv_caches(
    kv_caches: dict[str, torch.Tensor],
    forward_context: dict[str, Any],
    kv_cache_config: KVCacheConfig,
    vllm_config: VllmConfig,
    attn_groups: Iterable[AttentionGroup] = (),
) -> dict[str, Any]:
    """Bind per-layer KV cache views to the attention layers."""
    for layer_name, target in get_shared_kv_cache_layers(vllm_config).items():
        kv_caches[layer_name] = kv_caches[target]
    bindable_caches = map_kv_caches_to_kernel_blocks(
        {name: cache for name, cache in kv_caches.items() if name in forward_context},
        attn_groups,
    )
    bind_kv_cache_to_layers(bindable_caches, forward_context)
    return kv_caches


def _can_use_default_kv_cache_layout(runner: "GPUModelRunner") -> bool:
    """Whether a packed KV cache could instead use the default LBNHC layout."""
    from vllm.v1.kv_cache_layout import KVCacheLayout

    layout_name = runner.cache_config.kv_cache_layout
    if layout_name is None:
        return False
    layout = KVCacheLayout[layout_name]
    if not layout.is_block_outermost:
        return False

    config = runner.kv_cache_config
    groups = config.global_kv_cache_groups or config.kv_cache_groups
    specs = [spec for group in groups for spec in group.kv_cache_specs.values()]
    # Mixed page sizes and layers that lay out their own pages can require a
    # packed layout.
    if len({spec.page_size_bytes for spec in specs}) != 1 or any(
        not spec.has_layer_views for spec in specs
    ):
        return False
    speculator_groups = (
        getattr(getattr(runner, "speculator", None), "attn_groups", None) or []
    )
    for attention_groups in [*runner.attn_groups, *speculator_groups]:
        for group in attention_groups:
            backend = getattr(group, "backend", None)
            if backend is not None:
                supported = backend.supported_kv_cache_layouts()
                if supported is not None and KVCacheLayout.LBNHC not in supported:
                    return False
    return True


def warn_if_xqa_nvfp4_kv_cache_overflows(
    runner: "GPUModelRunner",
    kv_caches_dict: Mapping[str, torch.Tensor],
    reserved_views: Mapping[str, torch.Tensor] | None = None,
) -> None:
    """Check the final KV cache allocation for XQA NVFP4 offset overflow."""
    all_groups = [
        *runner.attn_groups,
        *(getattr(getattr(runner, "speculator", None), "attn_groups", None) or []),
    ]
    for groups in all_groups:
        for group in groups:
            builders = group.metadata_builders
            if not builders:
                continue
            builder = builders[0]
            if not (
                getattr(builder, "use_xqa", False)
                and getattr(builder, "is_kvcache_nvfp4", False)
            ):
                continue
            head_size = getattr(builder, "head_dim", 0) or getattr(
                group.kv_cache_spec, "head_size", 0
            )
            if not head_size:
                continue
            from vllm.v1.attention.backends.flashinfer import (
                warn_if_xqa_nvfp4_kv_pool_overflows_32bit,
                xqa_nvfp4_max_safe_blocks,
            )

            for layer_name in group.layer_names:
                kv_cache = kv_caches_dict.get(layer_name)
                if kv_cache is None or kv_cache.ndim < 1:
                    continue
                num_blocks = int(kv_cache.shape[0])
                block_stride_bytes = int(kv_cache.stride(0) * kv_cache.element_size())
                if reserved_views is not None:
                    extensible = runner.extensible_kv_cache
                    assert extensible is not None
                    reserved = reserved_views.get(layer_name, kv_cache)
                    # Host-resident caches have an independent pool size.
                    host_views = [
                        reserved_views[name]
                        for tensor in runner.kv_cache_config.kv_cache_tensors
                        if tensor.host_resident
                        for name in tensor.layers
                        if name in reserved_views
                    ]
                    if not any(reserved is view for view in host_views):
                        # Some layouts keep views over the reserved capacity.
                        blocks_per_page = max(
                            1, int(reserved.shape[0]) // extensible.capacity_blocks
                        )
                        num_blocks = extensible.num_committed_blocks * blocks_per_page
                max_safe_blocks = xqa_nvfp4_max_safe_blocks(
                    block_stride_bytes, int(head_size)
                )
                warn_if_xqa_nvfp4_kv_pool_overflows_32bit(
                    num_blocks=num_blocks,
                    block_stride_bytes=block_stride_bytes,
                    head_size=int(head_size),
                    suggest_default_layout=(
                        max_safe_blocks is not None
                        and num_blocks > max_safe_blocks
                        and _can_use_default_kv_cache_layout(runner)
                    ),
                )
                break


def build_slot_mappings_by_layer(
    slot_mappings: torch.Tensor, kv_cache_config: KVCacheConfig
) -> dict[str, torch.Tensor]:
    slot_mappings_by_layer: dict[str, torch.Tensor] = {}
    kv_cache_groups = kv_cache_config.kv_cache_groups
    for slot_mapping, kv_cache_group in zip(slot_mappings, kv_cache_groups):
        for layer_name in kv_cache_group.layer_names:
            slot_mappings_by_layer[layer_name] = slot_mapping
    return slot_mappings_by_layer


def build_attn_metadata(
    attn_groups: list[list[AttentionGroup]],
    num_reqs: int,
    num_tokens: int,
    query_start_loc_gpu: torch.Tensor,
    query_start_loc_cpu: torch.Tensor,
    max_query_len: int,
    seq_lens: torch.Tensor,
    max_seq_len: int,
    block_tables: Sequence[torch.Tensor],
    slot_mappings: torch.Tensor,
    kv_cache_config: KVCacheConfig,
    seq_lens_cpu_upper_bound: torch.Tensor | None = None,
    dcp_local_seq_lens: torch.Tensor | None = None,
    dcp_local_seq_lens_cpu_upper_bound: torch.Tensor | None = None,
    positions: torch.Tensor | None = None,
    is_prefilling: torch.Tensor | None = None,
    mm_req_doc_ranges: dict[int, list[tuple[int, int]]] | None = None,
    model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    for_cudagraph_capture: bool = False,
    causal: bool | torch.Tensor | Mapping[int, bool] = True,
    rswa_prefix_lens: torch.Tensor | None = None,
    ubatch_idx: int = 0,
    fast_prefill: FastPrefillBatchMetadata | None = None,
    req_idx: np.ndarray | None = None,
    spec_tree_parents: torch.Tensor | None = None,
    pcp_partitioned: bool = False,
) -> dict[str, Any]:
    seq_lens = seq_lens[:num_reqs]
    if rswa_prefix_lens is not None and rswa_prefix_lens.shape[0] < num_reqs:
        # FULL graphs include inactive padded requests. Their prompt lengths
        # must be zero, just like the padded sequence lengths and slot mapping.
        rswa_prefix_lens = torch.nn.functional.pad(
            rswa_prefix_lens, (0, num_reqs - rswa_prefix_lens.shape[0])
        )
    if dcp_local_seq_lens is not None:
        dcp_local_seq_lens = dcp_local_seq_lens[:num_reqs]
    if dcp_local_seq_lens_cpu_upper_bound is not None:
        dcp_local_seq_lens_cpu_upper_bound = dcp_local_seq_lens_cpu_upper_bound[
            :num_reqs
        ]
    if seq_lens_cpu_upper_bound is not None:
        seq_lens_cpu_upper_bound = seq_lens_cpu_upper_bound[:num_reqs]

    attn_metadata: dict[str, Any] = {}
    token_to_req_indices: torch.Tensor | None = None
    # Mamba groups with the same spec and builder differ only in their state
    # indices (when no detached prefill checkpoints are attached), so later
    # groups re-gather those from the first group's metadata. Also at capture,
    # so FULL graphs share the batch-level buffers.
    cached_metadata: dict[tuple[KVCacheSpec, type], Any] = {}
    num_kv_cache_groups = len(kv_cache_config.kv_cache_groups)
    for i in range(num_kv_cache_groups):
        groups = groups_with_metadata_builders(attn_groups[i])
        if not groups:
            continue
        block_table = block_tables[i]
        slot_mapping = slot_mappings[i]
        # Per-group causal for hybrid drafters (mixed SWA/full attention).
        group_causal = (
            causal if isinstance(causal, (bool, torch.Tensor)) else causal.get(i, True)
        )

        common_attn_metadata_extra_kwargs = (
            model_specific_attn_metadata.get_extra_common_attn_kwargs(i, num_reqs)
            if model_specific_attn_metadata is not None
            else {}
        )
        # Model-specific metadata (e.g. Mamba hybrid) may supply its own
        # padding-aware is_prefilling, which takes precedence over the default.
        group_is_prefilling = common_attn_metadata_extra_kwargs.pop(
            "is_prefilling", is_prefilling
        )
        if fast_prefill is not None:
            common_attn_metadata_extra_kwargs.update(
                logits_indices_padded=fast_prefill.logits_indices_padded,
                num_logits_indices=fast_prefill.num_logits_indices,
                max_logits_per_req=fast_prefill.max_logits_per_req,
            )
        common_attn_metadata = CommonAttentionMetadata(
            query_start_loc=query_start_loc_gpu,
            query_start_loc_cpu=query_start_loc_cpu,
            seq_lens=seq_lens,
            seq_lens_cpu_upper_bound=seq_lens_cpu_upper_bound,
            max_seq_len=max_seq_len,
            num_reqs=num_reqs,
            num_actual_tokens=num_tokens,
            max_query_len=max_query_len,
            block_table_tensor=block_table,
            slot_mapping=slot_mapping,
            causal=group_causal,
            pcp_partitioned=pcp_partitioned,
            dcp_local_seq_lens=dcp_local_seq_lens,
            dcp_local_seq_lens_cpu_upper_bound=dcp_local_seq_lens_cpu_upper_bound,
            positions=positions,
            is_prefilling=group_is_prefilling,
            mm_req_doc_ranges=mm_req_doc_ranges,
            rswa_prefix_lens=rswa_prefix_lens,
            req_idx=req_idx,
            _token_to_req_indices_cache=token_to_req_indices,
            spec_tree_parents=spec_tree_parents,
            **common_attn_metadata_extra_kwargs,
        )

        for attn_group in groups:
            attn_metadata_builder = attn_group.get_metadata_builder(ubatch_idx)
            reuse_key = None
            if (
                attn_metadata_builder.supports_update_block_table
                and isinstance(attn_group.kv_cache_spec, MambaSpec)
                and common_attn_metadata.mamba_prefill_checkpoints is None
            ):
                reuse_key = (attn_group.kv_cache_spec, type(attn_metadata_builder))
            if reuse_key in cached_metadata:
                metadata = attn_metadata_builder.update_block_table(
                    cached_metadata[reuse_key], block_table, slot_mapping
                )
            elif for_cudagraph_capture:
                metadata = attn_group.build_metadata_for_cudagraph_capture(
                    common_attn_metadata, ubatch_idx
                )
            else:
                attn_metadata_extra_kwargs = (
                    model_specific_attn_metadata.get_extra_attn_kwargs(
                        attn_metadata_builder,
                        num_reqs,
                    )
                    if model_specific_attn_metadata is not None
                    else {}
                )
                metadata = attn_group.build_metadata(
                    common_attn_metadata, ubatch_idx, **attn_metadata_extra_kwargs
                )
            if reuse_key is not None and reuse_key not in cached_metadata:
                cached_metadata[reuse_key] = metadata
            for layer_name in attn_group.layer_names:
                attn_metadata[layer_name] = metadata
        token_to_req_indices = common_attn_metadata._token_to_req_indices_cache
    return attn_metadata
