# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Translate vLLM KV cache metadata for native offloading backends."""

from typing import TYPE_CHECKING

import torch

from vllm.utils.math_utils import cdiv, round_up
from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
from vllm.v1.core.kv_cache_planning import kv_cache_groups_tp_replicas
from vllm.v1.core.kv_cache_utils import (
    is_mamba_group,
    resolve_dcp_kv_block_size,
    resolve_kv_cache_block_sizes,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    ChunkedLocalAttentionManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheGroupRole,
    KVCacheSpec,
    KVQuantMode,
    MambaSpec,
    MLAAttentionSpec,
)
from vllm.v1.kv_offload.config import (
    OffloadingCacheConfig,
    OffloadingConfig,
    OffloadingGroupConfig,
    OffloadingModelConfig,
    OffloadingParallelConfig,
)

if TYPE_CHECKING:
    from transformers import FalconH1Config

    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroup


def get_offloading_group_ids(kv_cache_config: "KVCacheConfig") -> tuple[int, ...]:
    if kv_cache_config.hisparse_host_num_blocks is None:
        return kv_cache_config.prefix_cacheable_group_ids
    return tuple(
        group_id
        for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
        if group.role is KVCacheGroupRole.HISPARSE_INDEXER
    )


def _mamba2_file_format(config: "VllmConfig", cache: "KVCacheConfig") -> str | None:
    """Certify Falcon's overlaid attention and replicated-group Mamba2 pages."""
    from transformers import FalconH1Config

    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    hf = config.model_config.hf_text_config
    p = config.parallel_config
    tp = p.tensor_parallel_size
    if (
        not isinstance(hf, FalconH1Config)
        or tp not in (1, 2)
        or p.data_parallel_size != 1
        or p.nnodes_within_dp != 1
        or config.cache_config.kv_cache_layout != "LBNHC"
        or not is_conv_state_dim_first()
        or config.speculative_config is not None
        or config.cache_config.use_replayssm
        or not config.cache_config.enable_prefix_caching
        or config.model_config.quantization is not None
        or cache.num_blocks <= 0
        or len(cache.kv_cache_groups) != 2
        or len(cache.kv_cache_tensors) != 2
        or cache.prefix_cacheable_group_ids != (0, 1)
    ):
        return None
    return _replicated_bc_layout(hf, cache, tp)


def _replicated_bc_layout(
    hf: "FalconH1Config", cache: "KVCacheConfig", tp: int
) -> str | None:
    from vllm.model_executor.layers.mamba.mamba_utils import MambaStateShapeCalculator

    heads, dim, state = hf.mamba_n_heads, hf.mamba_d_head, hf.mamba_d_state
    rows, kv_heads = hf.mamba_d_conv - 1, hf.num_key_value_heads
    if hf.mamba_n_groups != 1 or heads % tp or kv_heads % tp:
        return None
    layers = len(cache.kv_cache_groups[0].layer_names)
    attention = recurrent = None
    for group, allocation in zip(cache.kv_cache_groups, cache.kv_cache_tensors):
        specs = group.distinct_specs
        if (
            group.role is not KVCacheGroupRole.DEFAULT
            or group.host_resident
            or len(specs) != 1
        ):
            return None
        spec = specs[0]
        page = spec.page_size_bytes
        # Both groups overlay the same sequence of layer-major transfer regions.
        if (
            allocation.layers != group.layer_names
            or len(allocation.layers) != layers
            or allocation.offset != 0
            or allocation.block_stride != page
            or allocation.layer_stride != cache.num_blocks * page
            or allocation.size != layers * allocation.layer_stride
        ):
            return None
        if type(spec) is AttentionSpec and issubclass(
            group.manager_cls, FullAttentionManager
        ):
            if (
                spec.num_heads != kv_heads // tp
                or spec.num_kv_heads != spec.num_heads
                or spec.head_size != hf.head_dim
                or spec.head_size_v != spec.head_size
                or spec.dtype != torch.bfloat16
                or spec.kv_quant_mode is not KVQuantMode.NONE
                or spec.tokens_per_state != 1
                or spec.page_size_bytes
                != spec.block_size * spec.num_heads * hf.head_dim * 4
            ):
                return None
            attention = spec
        elif isinstance(spec, MambaSpec) and isinstance(
            group.manager_config.params, MambaManager.Params
        ):
            shapes = MambaStateShapeCalculator.mamba2_state_shape(
                tp_world_size=tp,
                intermediate_size=heads * dim,
                n_groups=hf.mamba_n_groups,
                num_heads=heads,
                head_dim=dim,
                state_size=state,
                conv_kernel=hf.mamba_d_conv,
            )
            if (
                spec.mamba_type != MambaAttentionBackendEnum.MAMBA2
                or spec.tp_replicated
                or spec.shapes != shapes
                or spec.dtypes != (torch.bfloat16, torch.float32)
            ):
                return None
            recurrent = spec
            alignment = group.manager_config.params.prefill_checkpoint_alignment
        else:
            return None
    if (
        attention is None
        or recurrent is None
        or attention.page_size_bytes != recurrent.page_size_bytes
    ):
        return None
    # The FS tier copies whole rows. Include its TP-independent segment width
    # as well as the state geometry in the persisted format identity.
    width = attention.page_size_bytes * tp
    return (
        f"mamba2-bc1-ds-v1/{heads}x{dim}x{state}/c{rows}/kv{kv_heads}x{hf.head_dim}"
        f"/w{width}/checkpoint{alignment}"
    )


def get_sliding_window_size_in_chunks(
    kv_cache_group: "KVCacheGroup", tokens_per_chunk: int
) -> int | None:
    config = kv_cache_group.manager_config
    if isinstance(config.params, SlidingWindowManager.Params):
        assert config.params.sliding_window > 0
        return max(
            cdiv(config.params.sliding_window, tokens_per_chunk),
            cdiv(
                config.params.sliding_window - 1 + config.params.extra_retained_tokens,
                tokens_per_chunk,
            ),
        )

    if isinstance(config.params, ChunkedLocalAttentionManager.Params):
        # Attention never reaches back past one chunk
        assert config.params.attention_chunk_size > 0
        return cdiv(config.params.attention_chunk_size, tokens_per_chunk)

    if is_mamba_group(kv_cache_group):
        # Mamba depends on a single state
        return 1

    assert issubclass(kv_cache_group.manager_cls, FullAttentionManager)
    return None


def build_offloading_config(
    vllm_config: "VllmConfig",
    kv_cache_config: "KVCacheConfig",
) -> OffloadingConfig:
    """Translate vLLM configuration into the native offloading boundary."""
    kv_transfer_config = vllm_config.kv_transfer_config
    assert kv_transfer_config is not None
    extra_config = kv_transfer_config.kv_connector_extra_config
    assert kv_transfer_config.engine_id is not None
    engine_id = kv_transfer_config.engine_id

    parallel_config = vllm_config.parallel_config
    selected_groups = tuple(
        (group_id, kv_cache_config.kv_cache_groups[group_id])
        for group_id in get_offloading_group_ids(kv_cache_config)
    )
    if not selected_groups:
        raise ValueError("KV offloading found no eligible cache groups.")

    group_tokens_per_block = tuple(
        resolve_dcp_kv_block_size(group, parallel_config.decode_context_parallel_size)
        for _, group in selected_groups
    )
    _, tokens_per_hash = resolve_kv_cache_block_sizes(kv_cache_config, vllm_config)
    for tokens_per_block in group_tokens_per_block:
        assert tokens_per_block % tokens_per_hash == 0, (
            f"tokens_per_block={tokens_per_block} not divisible by "
            f"tokens_per_hash={tokens_per_hash}. "
            f"Hybrid models (e.g. Mamba+Attention) need "
            f"--enable-prefix-caching to align block sizes."
        )

    blocks_per_chunk = 1
    blocks_per_chunk_config = extra_config.get("blocks_per_chunk")
    tokens_per_chunk = extra_config.get("block_size")

    if blocks_per_chunk_config is not None and tokens_per_chunk is not None:
        raise ValueError(
            "Specify only one of 'block_size' or 'blocks_per_chunk' "
            "in kv_connector_extra_config."
        )

    if blocks_per_chunk_config is not None:
        blocks_per_chunk = int(blocks_per_chunk_config)

        if blocks_per_chunk <= 0:
            raise ValueError("'blocks_per_chunk' must be greater than 0.")

    elif tokens_per_chunk is not None:
        tokens_per_chunk_int = int(tokens_per_chunk)

        unique_tokens_per_block = set(group_tokens_per_block)

        assert len(unique_tokens_per_block) == 1, (
            "If 'block_size' is specified in kv_connector_extra_config, "
            "there must be at least one KV cache group, "
            "and all groups must have the same block size."
        )

        tokens_per_block = unique_tokens_per_block.pop()
        if tokens_per_chunk_int % tokens_per_block == 0:
            blocks_per_chunk = tokens_per_chunk_int // tokens_per_block
        else:
            raise ValueError(
                f"'block_size'={tokens_per_chunk_int} in kv_connector_extra_config "
                f"must be a multiple of the GPU KV cache block size "
                f"({tokens_per_block} tokens). Use "
                f"{round_up(tokens_per_chunk_int, tokens_per_block)} instead, or set "
                f"'blocks_per_chunk' to express the chunk size in blocks."
            )

    groups = tuple(
        OffloadingGroupConfig(
            group_id=group_id,
            tokens_per_block=tokens_per_block,
            layer_names=tuple(group.layer_names),
            sliding_window_size_in_chunks=get_sliding_window_size_in_chunks(
                group, tokens_per_block * blocks_per_chunk
            ),
        )
        for (group_id, group), tokens_per_block in zip(
            selected_groups, group_tokens_per_block
        )
    )

    worker_kv_bytes_per_block = 0
    kv_tp_replicas = kv_cache_config.kv_tp_replicas
    if (
        kv_cache_config.hisparse_host_num_blocks is None
        and kv_cache_config.num_blocks > 0
        and kv_cache_config.kv_cache_tensors
    ):
        # Scratch filtering must preserve the scheduler/worker allocation stride.
        # Every KVCacheTensor describes placement within the same backing allocation,
        # so its size is the total, not a per-tensor share.
        total_gpu_kv_bytes = kv_cache_config.kv_cache_tensors[0].size
        worker_kv_bytes_per_block = total_gpu_kv_bytes // kv_cache_config.num_blocks
        # The scheduler and every worker size CPU chunks by the pipeline stage
        # with the largest blocks, so their chunk counts and row layouts match.
        worker_kv_bytes_per_block = max(
            (stage.bytes_per_block for stage in kv_cache_config.pipeline_stages),
            default=worker_kv_bytes_per_block,
        )
    elif kv_cache_config.num_blocks > 0:
        worker_kv_bytes_per_block = sum(
            group.page_size_bytes for _, group in selected_groups
        )
        kv_tp_replicas = kv_cache_groups_tp_replicas(
            [group for _, group in selected_groups],
            parallel_config.tensor_parallel_size,
            parallel_config.decode_context_parallel_size,
        )
    replicated_layout = (
        vllm_config.model_config.use_mla
        and kv_tp_replicas == parallel_config.tensor_parallel_size
        and worker_kv_bytes_per_block > 0
        # The offloaded KV must be replicated across the entire TP group.
        and parallel_config.pipeline_parallel_size == 1
        and parallel_config.prefill_context_parallel_size == 1
        and parallel_config.decode_context_parallel_size == 1
        and parallel_config.world_size == parallel_config.tensor_parallel_size
        and parallel_config.distributed_executor_backend == "mp"
        and parallel_config.local_world_size > 1
    )

    canonical_layout = bool(extra_config.get("canonical_layout", False))

    # Only canonical pages can be parallelism-invariant: they are
    # topology-free, so every config whose mappings derive portable, group by
    # group, qualifies; certification happens per layer at registration and
    # create_worker fails closed on this flag.
    is_parallelism_agnostic = False
    mamba2_format = None
    canonical_kv_replicas = 1
    if canonical_layout:
        tp_size = parallel_config.tensor_parallel_size
        total_kv_heads = vllm_config.model_config.get_total_num_kv_heads()

        def spec_certifiable(group: "KVCacheGroup", spec: KVCacheSpec) -> bool:
            """Conservative static mirror of _layer_mapping's per-layer checks."""
            if not isinstance(spec, AttentionSpec):
                return False
            if spec.kv_quant_mode.is_per_token_head:
                return False
            if type(spec) is MLAAttentionSpec and issubclass(
                group.manager_cls, FullAttentionManager
            ):
                return (
                    spec.tokens_per_state == 1
                    and spec.real_page_size_bytes % spec.block_size == 0
                )
            if isinstance(spec, MLAAttentionSpec):
                return False
            if not (
                issubclass(group.manager_cls, FullAttentionManager)
                or issubclass(group.manager_cls, SlidingWindowManager)
            ):
                return False
            return (
                total_kv_heads % tp_size == 0 or tp_size % total_kv_heads == 0
            ) and spec.num_kv_heads == max(1, total_kv_heads // tp_size)

        # Certify per layer, as the mapping derivation does.
        layer_specs = [
            (group, spec)
            for group in kv_cache_config.kv_cache_groups
            for spec in group.kv_cache_specs.values()
        ]
        if (
            parallel_config.decode_context_parallel_size == 1
            and parallel_config.prefill_context_parallel_size == 1
            and parallel_config.world_size == tp_size
        ):
            tiers = extra_config.get("secondary_tiers", [])
            if layer_specs and all(spec_certifiable(g, s) for g, s in layer_specs):
                is_parallelism_agnostic = True
            elif (
                extra_config.get("spec_name") == "TieringOffloadingSpec"
                and isinstance(tiers, list)
                and tiers
                and all(isinstance(t, dict) and t.get("type") == "fs" for t in tiers)
            ):
                mamba2_format = _mamba2_file_format(vllm_config, kv_cache_config)
                is_parallelism_agnostic = mamba2_format is not None

        if is_parallelism_agnostic and all(
            not isinstance(spec, MLAAttentionSpec)
            for _, group in selected_groups
            for spec in group.kv_cache_specs.values()
        ):
            canonical_kv_replicas = max(1, tp_size // total_kv_heads)
        replicated_layout = (
            is_parallelism_agnostic
            and all(
                type(spec) is MLAAttentionSpec
                for _, group in selected_groups
                for spec in group.kv_cache_specs.values()
            )
            and parallel_config.nnodes_within_dp == 1
            and (
                parallel_config.world_size == 1
                or parallel_config.distributed_executor_backend == "mp"
            )
        )

    kv_events_config = vllm_config.kv_events_config
    cache_dtype = (
        vllm_config.model_config.dtype
        if vllm_config.cache_config.cache_dtype == "auto"
        else vllm_config.cache_config.cache_dtype
    )

    return OffloadingConfig(
        groups=groups,
        worker_kv_bytes_per_block=worker_kv_bytes_per_block,
        enable_kv_cache_events=(
            kv_events_config is not None and kv_events_config.enable_kv_cache_events
        ),
        extra_config=extra_config,
        engine_id=engine_id,
        model=OffloadingModelConfig(
            name=vllm_config.model_config.model,
            dtype=str(cache_dtype).removeprefix("torch."),
            max_model_len=vllm_config.model_config.max_model_len,
        ),
        cache=OffloadingCacheConfig(
            tokens_per_hash=tokens_per_hash,
            blocks_per_chunk=blocks_per_chunk,
        ),
        parallel=OffloadingParallelConfig(
            rank=parallel_config.rank,
            world_size=parallel_config.world_size,
            local_world_size=parallel_config.local_world_size,
            tp_size=parallel_config.tensor_parallel_size,
            pp_size=parallel_config.pipeline_parallel_size,
            pcp_size=parallel_config.prefill_context_parallel_size,
            dcp_size=parallel_config.decode_context_parallel_size,
            data_parallel_index=parallel_config.data_parallel_index,
            data_parallel_size=parallel_config.data_parallel_size,
            data_parallel_rank_local=parallel_config.data_parallel_rank_local,
            is_parallelism_agnostic=is_parallelism_agnostic,
        ),
        replicated_layout=replicated_layout,
        canonical_layout=canonical_layout,
        canonical_kv_replicas=canonical_kv_replicas,
        mamba2_format=mamba2_format,
        kv_cache_layout=vllm_config.cache_config.kv_cache_layout,
    )
